import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ProcRunProbe,
  RUN_INDEX_KEY,
  RUN_INDEX_MAX,
  RunIndex,
  RunReaper,
  Session,
  StoreWorkerRegistry,
  ToolRegistry,
  decideReap,
  hidesPids,
  recordApproval,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type LlmResponse,
  type ReapDecision,
  type RunOwner,
  type RunProbe,
  type WorkerRegistry,
} from '../src/index.js';

// G-391.5: the run reaper, the reference's shape (sandbox g391-5-READY). Every
// clock is injected and nothing sleeps: the worker's clock and the reaper's
// are separate. The worker is host-a; the reaper is host-b unless a test says
// otherwise. No network, every store in memory, nothing real probed or killed.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const T0 = 1_800_000_000;
const LATE = T0 + 300 + 31;
const WORKER_START = 'linux:6b0c1f3e-1111-4222-8333-944455556666:pid:[4026531836]:777';

class Store extends MemorySessionStore {
  /**
   * Fired once, AFTER the next read of a key ending `:ephemeral` and before
   * that read is returned: whatever the hook does lands between a reader's
   * read and its write, so the reader holds a stale copy.
   */
  onRead: (() => Promise<void>) | null = null;
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  /**
   * The next lock on this key is granted at once, as a store whose locks
   * expire grants it once the holder's ttl has run out: a dead worker's
   * session lock does not keep the reaper out for ever.
   */
  lapsed: string | null = null;
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds?: number, waitSeconds?: number): Promise<T> {
    if (this.lapsed === key) { this.lapsed = null; return await callback(); }
    return super.withLock(key, callback, ttlSeconds, waitSeconds);
  }
  override async get(key: string): Promise<JsonObject | null> {
    const value = await super.get(key);
    const hook = key.endsWith(':ephemeral') ? this.onRead : null;
    if (hook !== null) { this.onRead = null; await hook(); }
    return value;
  }
}

const registryOf = (verdict: 'live' | 'expired' | 'gone' | 'unknown'): WorkerRegistry => ({
  beat: async () => {},
  verdict: async () => verdict,
});
const probeOf = (table: Record<number, string>, identity = WORKER_START): RunProbe =>
  new ProcRunProbe((pid) => table[pid] ?? null, () => identity);

class Rig {
  workerNow = T0;
  readonly queue: LlmResponse[] = [];
  readonly durable = new Store('durable');
  readonly ephemeral = new Store('volatile');
  readonly events = new HarnessEvents();
  readonly seen: HarnessEvent[] = [];
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;
  ran = { search: 0, weather: 0 };
  during: (() => Promise<void>) | null = null;
  requests = 0;

  constructor(installationId: string | null = 'inst-a', gated: string[] = []) {
    const modes = new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'Chat.', tools: ['search', 'weather'], max_steps: 8, requires_approval: gated } } });
    const tools = new ToolRegistry()
      .register({ name: 'search', handle: async () => { this.ran.search += 1; const hook = this.during; this.during = null; if (hook !== null) await hook(); return 'Found it'; } })
      .register({ name: 'weather', handle: async () => { this.ran.weather += 1; return 'Sunny'; } });
    this.events.listen((event) => { if (['run.reaped', 'run.suspect', 'run.cancelled', 'run.finished', 'run.failed', 'run.index_overflowed'].includes(event.type)) this.seen.push(event); });
    this.runtime = new AgentRuntime({
      modes, tools, events: this.events,
      client: async () => { this.requests += 1; return this.queue.shift() ?? { text: 'Done.', finishReason: 'stop' }; },
    });
    const durable = this.durable, ephemeral = this.ephemeral;
    this.harness = new PrismHarness({
      drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime: this.runtime,
      runs: { installationId, workerId: 'worker-1', now: () => this.workerNow, process: { host: 'host-a', pid: 4242, processStartedAt: WORKER_START } },
    });
  }

  session(): Session {
    return this.harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
  }

  reaper(at: number, registry: WorkerRegistry = registryOf('unknown'), host = 'host-b', probe: RunProbe = probeOf({}), installationId: string | null = 'inst-a'): RunReaper {
    return new RunReaper({ ephemeral: this.ephemeral, durable: this.durable, installationId, now: () => at, probe, registry, host, skewMargin: 30, events: this.events });
  }

  calls(...names: string[]): LlmResponse {
    return { text: '', finishReason: 'tool_calls', toolCalls: names.map((name, index) => ({ id: `c${index + 1}`, name, arguments: { q: 'x' } })) };
  }

  /** A worker that began a run and was killed: beginRun is the real writer of the record. */
  async crashed(): Promise<string> {
    const runId = `run_${'a'.repeat(24)}`;
    await this.session().beginRun(runId, 'chat', 'openai', 'gpt-4o', undefined, undefined, false, {}, 300);
    return runId;
  }

  types(): string[] { return this.seen.map((event) => event.type); }
}

const verdicts = (decisions: ReapDecision[]): string[] => decisions.map((d) => d.verdict + (d.reason === null ? '' : `:${d.reason}`));
const code = (error: { code?: string }): string => error.code ?? 'threw';

describe('G-391.5 the run reaper', () => {
  it('records the owner of every run it begins, and indexes it only on an installation that reaps', async () => {
    const r = new Rig();
    let seen: [JsonObject, Record<string, unknown>] | null = null;
    r.during = async () => { seen = [(await r.session().run())!.owner as JsonObject, await RunIndex.all(r.durable)]; };
    r.queue.push(r.calls('search'), { text: 'Done.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'go');

    const [owner, index] = seen!;
    expect(owner).toMatchObject({ installation_id: 'inst-a', host: 'host-a', pid: 4242, process_started_at: WORKER_START, worker_id: 'worker-1', lease_until: T0 + 300 });
    expect(owner.lease_id).toMatch(/^[0-9a-f]{32}$/);
    expect(Object.keys(index)).toEqual([r.session().key()]);
    expect(await RunIndex.all(r.durable)).toEqual({});

    const off = new Rig(null);
    await off.crashed();
    expect(await RunIndex.all(off.durable)).toEqual({});
    expect(await off.reaper(LATE, registryOf('expired'), 'host-b', probeOf({}), null).sweep()).toEqual([]);
    expect((await off.session().run())!.status).toBe('running');
  });

  for (const [verdict, expected] of [['expired', 'reaped:host_expired'], ['gone', 'reaped:worker_gone'], ['live', 'suspect:host_live'], ['unknown', 'suspect:host_unknown']] as const) {
    it(`another host's dead-worker run, registry ${verdict}: ${expected}`, async () => {
      const r = new Rig();
      const runId = await r.crashed();
      expect(verdicts(await r.reaper(LATE, registryOf(verdict)).sweep())).toEqual([expected]);
      const run = (await r.session().run())!;
      if (expected.startsWith('reaped')) {
        expect({ status: run.status, failure: run.failure, reason: (run.reaped as JsonObject).reason }).toEqual({ status: 'failed', failure: 'reaped', reason: expected.split(':')[1] });
        expect(r.types()).toEqual(['run.reaped']);
        expect(r.seen[0]).toMatchObject({ runId, reason: expected.split(':')[1] });
        expect(await RunIndex.all(r.durable)).toEqual({});
      } else {
        expect(run.status).toBe('running');
        expect(r.types()).toEqual(['run.suspect']);
        expect(Object.keys(await RunIndex.all(r.durable))).toEqual([r.session().key()]);
      }
    });
  }

  for (const [label, table, expected] of [
    ['pid reused by another process', { 4242: '999' }, 'reaped:process_gone'],
    ['no such pid', {}, 'reaped:process_gone'],
    ['owner still running', { 4242: '777' }, 'suspect:process_alive'],
  ] as const) {
    it(`same host, ${label}: ${expected}`, async () => {
      const r = new Rig();
      await r.crashed();
      expect(verdicts(await r.reaper(LATE, registryOf('expired'), 'host-a', probeOf(table)).sweep())).toEqual([expected]);
    });
  }

  it('answers the identity questions of the process probe exactly', () => {
    const owner = (start: string | null): RunOwner => ({ installation_id: 'inst-a', host: 'host-a', pid: 4242, process_started_at: start, worker_id: null, lease_id: 'a'.repeat(32), lease_until: T0 });
    const boot = '6b0c1f3e-1111-4222-8333-944455556666';
    expect(probeOf({ 4242: '777' }).status(owner(WORKER_START))).toBe('alive');
    expect(probeOf({ 4242: '778' }).status(owner(WORKER_START))).toBe('gone');
    expect(probeOf({}).status(owner(WORKER_START))).toBe('gone');
    expect(probeOf({ 4242: '777' }, 'linux:00000000-0000-4000-8000-000000000000:pid:[4026531836]:1').status(owner(WORKER_START))).toBe('gone');
    expect(probeOf({}, `linux:${boot}:pid:[4026532999]:1`).status(owner(WORKER_START))).toBe('unknown');
    expect(probeOf({}).status(owner(null))).toBe('unknown');
    expect(new ProcRunProbe(() => null, () => null).status(owner(WORKER_START))).toBe('unknown');
    expect(probeOf({}).status(owner('darwin:something'))).toBe('unknown');
  });

  it('never reads a pid hidden from it as a dead one: a /proc mounted with hidepid answers unknown', () => {
    const owner: RunOwner = { installation_id: 'inst-a', host: 'host-a', pid: 4242, process_started_at: WORKER_START, worker_id: null, lease_id: 'a'.repeat(32), lease_until: T0 };
    // Another user's live worker is invisible under hidepid: that is not a death signal.
    expect(new ProcRunProbe(() => null, () => WORKER_START, () => true).status(owner)).toBe('unknown');
    // A reboot is still read from the boot id, which hidepid does not hide.
    expect(new ProcRunProbe(() => null, () => 'linux:00000000-0000-4000-8000-000000000000:pid:[4026531836]:1', () => true).status(owner)).toBe('gone');

    const line = (point: string, type: string, options: string): string => `22 26 0:21 / ${point} rw,nosuid,nodev,noexec,relatime shared:12 - ${type} ${type} ${options}`;
    expect(hidesPids(line('/proc', 'proc', 'rw'))).toBe(false);
    expect(hidesPids(line('/proc', 'proc', 'rw,hidepid=0'))).toBe(false);
    expect(hidesPids(line('/proc', 'proc', 'rw,hidepid=off'))).toBe(false);
    expect(hidesPids(line('/proc', 'proc', 'rw,hidepid=2'))).toBe(true);
    expect(hidesPids(line('/proc', 'proc', 'rw,hidepid=invisible'))).toBe(true);
    expect(hidesPids(line('/proc', 'proc', 'rw,hidepid=1'))).toBe(true);
    // The last mount on /proc is the one a read sees.
    expect(hidesPids(`${line('/proc', 'proc', 'rw')}\n${line('/proc', 'proc', 'rw,hidepid=2')}`)).toBe(true);
    // Another file system, or another mount point, never decides it; no /proc mount at all is unknown, so hidden.
    expect(hidesPids(`${line('/proc', 'proc', 'rw')}\n${line('/proc/sys', 'proc', 'rw,hidepid=2')}`)).toBe(false);
    expect(hidesPids(line('/srv/proc', 'proc', 'rw'))).toBe(true);
    expect(hidesPids('')).toBe(true);
    expect(hidesPids('garbage\n- proc proc')).toBe(true);
  });

  it('never touches another installation’s run, or a run whose owner could not have been written', async () => {
    const other = new Rig('inst-other');
    await other.crashed();
    expect(verdicts(await other.reaper(LATE, registryOf('expired')).sweep())).toEqual(['not_ours']);
    expect((await other.session().run())!.status).toBe('running');

    const r = new Rig();
    await r.crashed();
    const key = `${r.session().key()}:ephemeral`;
    const state = (await r.ephemeral.get(key))!;
    await r.ephemeral.put(key, { ...state, run: { ...(state.run as JsonObject), owner: { installation_id: 'inst-a', host: 'host-a', pid: '4242', lease_id: 'x', lease_until: 0 } } });
    expect(verdicts(await r.reaper(LATE, registryOf('expired')).sweep())).toEqual(['not_ours']);
    expect(r.seen).toEqual([]);
  });

  it('allows for clock skew, and never reaps a slow but live run: its real result is accepted', async () => {
    const r = new Rig();
    const seen: string[][] = [];
    r.during = async () => {
      seen.push(verdicts(await r.reaper(T0 - 3600, registryOf('expired')).sweep()));
      seen.push(verdicts(await r.reaper(T0 + 330, registryOf('expired')).sweep()));
      for (const minute of [1, 2, 3]) {
        r.workerNow = T0 + 1200 + 60 * minute;
        seen.push(verdicts(await r.reaper(r.workerNow, registryOf('live')).sweep()));
      }
    };
    r.queue.push(r.calls('search'), { text: 'All done.', finishReason: 'stop' });
    const response = await r.runtime.send(r.session(), 'go');

    expect(seen).toEqual([['live'], ['live'], ['suspect:host_live'], ['suspect:host_live'], ['suspect:host_live']]);
    expect(response.finishReason).toBe('stop');
    expect((await r.session().run())!.status).toBe('completed');
    expect(r.types()).toEqual(['run.suspect', 'run.suspect', 'run.suspect', 'run.finished']);
  });

  it('a worker that wakes after it was reaped never overwrites the reaper’s end', async () => {
    const r = new Rig();
    let reaped: string[] = [];
    r.during = async () => {
      // The worker's turn holds the session lock; a dead worker's lapses.
      r.ephemeral.lapsed = r.session().key();
      reaped = verdicts(await r.reaper(LATE, registryOf('expired')).sweep());
    };
    r.queue.push(r.calls('search'), { text: 'Never kept.', finishReason: 'stop' });
    const outcome = await r.runtime.send(r.session(), 'go').then((response) => response.finishReason, code);

    expect(reaped).toEqual(['reaped:host_expired']);
    expect(outcome).toBe('session_lock_lost');
    const run = (await r.session().run())!;
    expect({ status: run.status, failure: run.failure }).toEqual({ status: 'failed', failure: 'reaped' });
    expect(r.types()).toEqual(['run.reaped']);
    // The fence (round 18's lease key) has a new token.
    expect((await r.ephemeral.get(`${r.session().key()}:lease`))?.token).toMatch(/^[0-9a-f]{32}$/);
  });

  it('a worker ending its run while the reaper sweeps ends it exactly once: never a double end', async () => {
    const r = new Rig();
    const runId = await r.crashed();
    const session = r.session();
    let sweep: Promise<ReapDecision[]> | null = null;
    // The reaper sweeps between the worker's read of its run and its write.
    // Only microtask turns pass: a reaper that is not kept out finishes in them.
    r.ephemeral.onRead = async () => {
      sweep = r.reaper(LATE, registryOf('expired')).sweep();
      for (let turn = 0; turn < 500; turn += 1) await Promise.resolve();
    };
    let outcome = 'completed';
    try { await session.completeRun(runId, 'stop'); } catch (error) { outcome = code(error as { code?: string }); }
    const decisions = await (sweep as unknown as Promise<ReapDecision[]>);

    const run = (await r.session().run())!;
    // One end, written once: the worker's, and the reaper finds nothing left to end.
    expect({ outcome, status: run.status, reaped: run.reaped ?? null }).toEqual({ outcome: 'completed', status: 'completed', reaped: null });
    expect(verdicts(decisions)).toEqual(['gone']);
    expect(r.types()).toEqual([]);
  });

  it('races a resume safely: a resume holding the session is never reaped under it', async () => {
    const r = new Rig();
    const runId = await r.crashed();
    let inside: string[] = [];
    await r.session().lock(async () => { inside = verdicts(await r.reaper(LATE, registryOf('expired')).sweep()); }, 30, 0);
    expect(inside).toEqual(['held:host_expired']);
    expect((await r.session().run())!.status).toBe('running');

    expect(verdicts(await r.reaper(LATE, registryOf('expired')).sweep())).toEqual(['reaped:host_expired']);
    r.queue.push({ text: 'Fresh turn.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'again');
    const run = (await r.session().run())!;
    expect(run.status).toBe('completed');
    expect(run.id).not.toBe(runId);
    expect(await r.reaper(LATE, registryOf('expired')).sweep()).toEqual([]);
  });

  it('is not fooled by a host row claiming a heartbeat or a lease', async () => {
    const r = new Rig();
    const seen: string[][] = [];
    r.during = async () => {
      const run = (await r.session().run())!;
      await r.session().thread().record([{ type: 'user', content: JSON.stringify({ owner: { ...(run.owner as JsonObject), lease_until: 0, host: 'host-b' }, heartbeat: 0, reaped: true }) }], run.id);
      seen.push(verdicts(await r.reaper(T0 + 10, registryOf('expired')).sweep()));
      seen.push(verdicts(await r.reaper(LATE, registryOf('live')).sweep()));
    };
    r.queue.push(r.calls('search'), { text: 'All done.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'go');
    expect(seen).toEqual([['live'], ['suspect:host_live']]);
    expect((await r.session().run())!.status).toBe('completed');
  });

  it('never reaps a run parked on a person, and its approval still needs a decision', async () => {
    const r = new Rig('inst-a', ['weather']);
    r.queue.push(r.calls('weather'));
    const parked = await r.runtime.send(r.session(), 'go');
    const approval = parked.pendingApprovals[0]!.id;
    // A parked run in this port stays `running`.
    expect((await r.session().run())!.status).toBe('running');

    expect(verdicts(await r.reaper(LATE, registryOf('expired')).sweep())).toEqual(['parked']);
    expect(r.ran.weather).toBe(0);
    expect((await r.session().run())!.status).toBe('running');

    await recordApproval(r.session(), approval, true);
    r.queue.push({ text: 'Sunny it is.', finishReason: 'stop' });
    await r.runtime.send(r.session(), '');
    expect(r.ran.weather).toBe(1);
  });

  it('reaps a named agent’s run through the same fence and the same rules', async () => {
    const r = new Rig();
    const agentSession = (): Session => r.harness.forAgent('scout').for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
    const runId = `run_${'b'.repeat(24)}`;
    await agentSession().beginRun(runId, 'chat', 'openai', 'gpt-4o', undefined, undefined, false, {}, 300);

    expect(verdicts(await r.reaper(LATE, registryOf('live')).sweep())).toEqual(['suspect:host_live']);
    expect(verdicts(await r.reaper(LATE, registryOf('expired')).sweep())).toEqual(['reaped:host_expired']);
    const run = (await agentSession().run())!;
    expect([run.status, run.failure]).toEqual(['failed', 'reaped']);
    expect(r.types()).toEqual(['run.suspect', 'run.reaped']);
    expect(r.seen[1]).toMatchObject({ harnessAgent: 'scout' });
  });

  it('reaps a run on a session built over its own stores, with a reaper over those stores, and the default reaper never drops it', async () => {
    const r = new Rig();
    const durable = new Store('durable'), ephemeral = new Store('volatile');
    const theirs = new PrismHarness({
      drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime: r.runtime,
      runs: { installationId: 'inst-a', now: () => T0, process: { host: 'host-a', pid: 4242, processStartedAt: WORKER_START } },
    });
    const session = (): Session => theirs.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
    await session().beginRun(`run_${'c'.repeat(24)}`, 'chat', 'openai', 'gpt-4o', undefined, undefined, false, {}, 300);

    expect(verdicts(await r.reaper(LATE, registryOf('expired')).sweep())).toEqual([]);
    const reaper = new RunReaper({ ephemeral, durable, installationId: 'inst-a', now: () => LATE, probe: probeOf({}), registry: registryOf('expired'), host: 'host-b', skewMargin: 30, events: r.events });
    expect(verdicts(await reaper.sweep())).toEqual(['reaped:host_expired']);
    expect((await session().run())!.status).toBe('failed');
  });

  it('never overflows the run index silently: a sweep announces once how many runs were dropped unreaped', async () => {
    const r = new Rig();
    const full: JsonObject = {};
    for (let i = 0; i < RUN_INDEX_MAX; i += 1) full[`filler:${i}`] = { run: `run_filler_${i}`, thread: null, agent: null };
    await r.durable.put(RUN_INDEX_KEY, full);
    // One more run crosses the cap: the oldest entry is dropped, and counted.
    const runId = await r.crashed();
    const reaper = r.reaper(LATE, registryOf('expired'));

    await reaper.sweep({ dryRun: true });
    expect(r.seen).toEqual([]);

    const decisions = await reaper.sweep();
    expect(r.seen.filter((event) => event.type === 'run.index_overflowed')).toEqual([{ type: 'run.index_overflowed', sessionKey: RUN_INDEX_KEY, dropped: 1, max: RUN_INDEX_MAX }]);
    // The newest run is the one kept, and it is still reaped.
    expect(verdicts(decisions)).toContain('reaped:host_expired');
    expect((await r.session().run())!).toMatchObject({ id: runId, status: 'failed' });

    // Announced once: the next sweep has nothing new to say.
    r.seen.length = 0;
    await reaper.sweep();
    expect(r.seen.filter((event) => event.type === 'run.index_overflowed')).toEqual([]);
  });

  it('logs a run it could not index under one stable key, at warning, with no error text', async () => {
    const r = new Rig();
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const durable = new (class extends Store {
      override async withLock<T>(key: string, callback: () => T | Promise<T>, ttl?: number, wait?: number): Promise<T> {
        if (key === RUN_INDEX_KEY) throw new RangeError('secret-looking detail sk-live-123');
        return super.withLock(key, callback, ttl, wait);
      }
    })('durable');
    const ephemeral = new Store('volatile');
    const theirs = new PrismHarness({
      drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime: r.runtime,
      runs: { installationId: 'inst-a', now: () => T0, process: { host: 'host-a', pid: 4242, processStartedAt: WORKER_START } },
    });
    const session = theirs.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
    const runId = `run_${'d'.repeat(24)}`;
    // The run still begins: the index is a candidate list, never the run's state.
    await session.beginRun(runId, 'chat', 'openai', 'gpt-4o', undefined, undefined, false, {}, 300);

    expect((await session.run())!.status).toBe('running');
    expect(warn.mock.calls).toEqual([['prism-harness.run_index_write_failed', { session_key: session.key(), run_id: runId, error: 'RangeError' }]]);
  });

  it('ends a dead run whose cancel was requested as cancelled, never as failed', async () => {
    const r = new Rig();
    const runId = await r.crashed();
    // The G-285 flag, in its shape (written by cancel()).
    await r.durable.put(`${r.session().key()}:cancel`, { runs: { [runId]: '2027-01-01T00:00:00+00:00' } });
    expect(verdicts(await r.reaper(LATE, registryOf('expired')).sweep())).toEqual(['reaped:host_expired']);
    const run = (await r.session().run())!;
    expect({ status: run.status, failure: run.failure, ended_as: run.ended_as }).toEqual({ status: 'cancelled', failure: 'cancelled', ended_as: 'reaped' });
    expect(r.types()).toEqual(['run.cancelled']);
  });

  it('lists without acting on a dry run, and writes its heartbeat only when it acts', async () => {
    const r = new Rig();
    await r.crashed();
    const reaper = r.reaper(LATE, registryOf('expired'));
    expect(verdicts(await reaper.sweep({ dryRun: true }))).toEqual(['reapable:host_expired']);
    expect((await r.session().run())!.status).toBe('running');
    expect(r.seen).toEqual([]);
    expect(await reaper.heartbeat()).toBeNull();
    await reaper.sweep();
    expect(await reaper.heartbeat()).toEqual({ at: LATE });
  });

  it('reads a host as expired only once the store has let its heartbeat lapse, and beats from the harness', async () => {
    const r = new Rig();
    const registry = new StoreWorkerRegistry(r.durable, 90);
    const owner: RunOwner = { installation_id: 'inst-a', host: 'host-a', pid: 4242, process_started_at: null, worker_id: null, lease_id: 'a'.repeat(32), lease_until: T0 };
    expect(await registry.verdict(owner)).toBe('unknown');
    await r.harness.beatWorkers('host-a');
    expect(await registry.verdict(owner)).toBe('live');
    expect(await registry.verdict({ ...owner, installation_id: 'inst-b' })).toBe('unknown');
    // What the store's TTL does when the heartbeat lapses.
    await r.durable.forget(`${StoreWorkerRegistry.key('inst-a', 'host-a')}:live`);
    expect(await registry.verdict(owner)).toBe('expired');
    await expect(new Rig(null).harness.beatWorkers('host-a')).rejects.toThrow(/run reaper is off/);
  });

  describe('the shared decision corpus', () => {
    const base = { installation_id: 'inst-a', host: 'host-a', pid: 4242, process_started_at: null, worker_id: null, lease_id: 'ab'.repeat(16), lease_until: 1_800_000_300 };
    const rows: [string, Record<string, unknown>, [string, string | null]][] = [
      ['R1', { registry: 'expired' }, ['dead', 'host_expired']],
      ['R2', { registry: 'gone' }, ['dead', 'worker_gone']],
      ['R3', { registry: 'live' }, ['suspect', 'host_live']],
      ['R4', { registry: 'unknown' }, ['suspect', 'host_unknown']],
      ['R5', { host: 'host-a', probe: 'gone' }, ['dead', 'process_gone']],
      ['R6', { host: 'host-a', probe: 'alive' }, ['suspect', 'process_alive']],
      ['R7', { host: 'host-a', probe: 'unknown' }, ['suspect', 'process_unknown']],
      ['R8', { now: 1_800_000_330, registry: 'expired' }, ['live', null]],
      ['R9', { now: 1_799_996_400, registry: 'expired' }, ['live', null]],
      ['R10', { owner: { installation_id: 'inst-other' }, registry: 'expired' }, ['not_ours', null]],
      ['R11', { installation: null, registry: 'expired' }, ['not_ours', null]],
      ['R12', { owner: { pid: '4242' }, registry: 'expired' }, ['not_ours', null]],
      ['R13', { parked: true, registry: 'expired' }, ['parked', null]],
      ['R14', { status: 'completed', registry: 'expired' }, ['gone', null]],
      ['R15', { indexed: `run_${'1'.repeat(24)}`, registry: 'expired' }, ['gone', null]],
    ];
    for (const [name, row, expected] of rows) {
      it(name, async () => {
        const id = `run_${'0'.repeat(24)}`;
        const run = { id, status: (row.status as string | undefined) ?? 'running', owner: { ...base, ...(row.owner as JsonObject | undefined) } } as JsonObject;
        const probe: RunProbe = { status: () => (row.probe as 'alive' | 'gone' | 'unknown' | undefined) ?? 'unknown' };
        expect(await decideReap(run, (row.indexed as string | undefined) ?? id, 'installation' in row ? row.installation as string | null : 'inst-a',
          (row.host as string | undefined) ?? 'host-b', (row.now as number | undefined) ?? 1_800_000_331, 30, (row.parked as boolean | undefined) ?? false,
          probe, registryOf((row.registry as 'live' | 'expired' | 'gone' | 'unknown' | undefined) ?? 'unknown'))).toEqual(expected);
      });
    }
  });
});
