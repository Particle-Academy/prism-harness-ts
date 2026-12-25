import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ProcRunProbe,
  RunReaper,
  ToolRegistry,
  decideReap,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// A run's liveness is judged from its renewed run lease, never from a field
// that is not renewed: a run that keeps renewing for longer than one ttl is
// still held to a resume by another worker; and after the lease is released
// or bumped, a renewal brings nothing back and extends nothing. The run
// reaper judges the same: the owner a run records is extended with each
// renewal of its lease, only while that lease is the run's own and unexpired,
// and only on a running record of that run. Offline; the clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const TTL = 60;

class Store extends MemorySessionStore {
  beforePut: ((key: string) => Promise<void>) | null = null;
  /** Runs once, before the next lock taken on `key`, outside it. */
  beforeLock: { key: string; run: () => Promise<void> } | null = null;
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async put(key: string, payload: JsonObject, ttlSeconds: number | null = null): Promise<void> {
    if (this.beforePut !== null) await this.beforePut(key);
    return super.put(key, payload, ttlSeconds);
  }
  /**
   * Runs once, after a read of `state` that directly follows a read of
   * `lease` in this store (the reaper's second look at the run, as it bumps
   * the lease), with the value already read.
   */
  afterLeaseThenState: { lease: string; state: string; run: () => Promise<void> } | null = null;
  /** Called when a lock is asked for while another holder has it. */
  onContended: ((key: string) => void) | null = null;
  #last = '';
  readonly #held = new Set<string>();
  /** Forget the reads and locks seen so far. */
  resetTrace(): void { this.#last = ''; }
  override async get(key: string): Promise<JsonObject | null> {
    const previous = this.#last;
    this.#last = `get:${key}`;
    const value = await super.get(key);
    const hook = this.afterLeaseThenState;
    if (hook !== null && key === hook.state && previous === `get:${hook.lease}`) { this.afterLeaseThenState = null; await hook.run(); }
    return value;
  }
  override async withLock<T>(key: string, callback: () => Promise<T>, ttl?: number, wait?: number): Promise<T> {
    this.#last = `lock:${key}`;
    const hook = this.beforeLock !== null && this.beforeLock.key === key ? this.beforeLock : null;
    if (hook !== null) { this.beforeLock = null; await hook.run(); }
    if (this.#held.has(key)) this.onContended?.(key);
    return super.withLock(key, async () => {
      this.#held.add(key);
      try { return await callback(); } finally { this.#held.delete(key); }
    }, ttl, wait);
  }
}

function rig() {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  const during: (() => Promise<void>)[] = [];
  const make = (client: (request: LlmRequest) => Promise<LlmResponse>) => new AgentRuntime({
    clock: () => clock.now,
    config: { lock_ttl: TTL, lock_wait: 0 },
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['step'], max_steps: 10 } } }),
    tools: new ToolRegistry().register({ name: 'step', handle: async () => { await during.shift()?.(); return 'stepped'; } }),
    client,
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('liveness');
  const leaseKey = `${session().key()}:lease`;
  const lease = async (): Promise<string> => JSON.stringify(await ephemeral.get(leaseKey));
  return { clock, ephemeral, make, session, leaseKey, lease, during };
}

const codeOf = (error: unknown): string | undefined => (error as { code?: string } | null)?.code;
const settle = (promise: Promise<unknown>): Promise<string> => promise.then(() => 'ok', (error: unknown) => codeOf(error) ?? String(error));
async function drain<T>(gen: AsyncGenerator<unknown, T, undefined>): Promise<T> { for (;;) { const n = await gen.next(); if (n.done) return n.value; } }
const toolStep = (id: string): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: [{ id, name: 'step', arguments: {} }] });

describe('liveness is judged from the renewed run lease', () => {
  it('a run renewing for longer than one ttl is still held: a resume by another worker is refused run_live, and the run completes', async () => {
    const w = rig();
    let calls = 0;
    const a = w.make(async () => {
      w.clock.now += 40;
      calls += 1;
      return calls < 4 ? toolStep(`s${calls}`) : { text: 'done', finishReason: 'stop' };
    });
    const b = w.make(async () => ({ text: 'B', finishReason: 'stop' }));
    const taken = w.clock.now;
    const seen: string[] = [];
    // During A's third tool call, more than one ttl after A took its lease.
    w.during.push(async () => {}, async () => {}, async () => {
      expect(w.clock.now - taken).toBeGreaterThan(TTL);
      seen.push(await settle(b.send(w.session(), '')));
      seen.push(await settle(drain(b.streamDecision(w.session(), [{ approvalId: 'apr_none', approved: true }]))));
    });

    const response = await a.send(w.session(), 'go');

    expect(seen).toEqual(['run_live', 'run_live']);
    expect(response.text).toBe('done');
    expect((await w.session().run())?.status).toBe('completed');
  });

  it('after a release, a renewal is refused and recreates nothing', async () => {
    const w = rig();
    const session = w.session();
    const now = w.clock.now;
    const token = await session.takeRunLease('run_a', TTL, now, false, () => w.clock.now);
    await session.releaseRunLease('run_a', token);
    const released = await w.lease();

    expect(await settle(session.renewRunLease('run_a', token, TTL, now + 1))).toBe('session_lock_lost');
    expect(await w.lease()).toBe(released);
    expect(await session.holdsRunLease(token, 'run_a', now + 1)).toBe(false);
  });

  it('after a reap (the lease bumped to a new token), a renewal is refused and extends nothing', async () => {
    const w = rig();
    const session = w.session();
    const now = w.clock.now;
    const token = await session.takeRunLease('run_a', TTL, now, false, () => w.clock.now);
    await w.ephemeral.withLock(`${w.leaseKey}-lock`, async () => { await w.ephemeral.put(w.leaseKey, { token: 'r'.repeat(32) }); });
    const reaped = await w.lease();

    expect(await settle(session.renewRunLease('run_a', token, TTL, now + 1))).toBe('session_lock_lost');
    expect(await w.lease()).toBe(reaped);
    expect(await session.holdsRunLease(token, 'run_a', now + 1)).toBe(false);
  });
});

const WORKER_START = 'linux:6b0c1f3e-1111-4222-8333-944455556666:pid:[4026531836]:777';
const SKEW = 30;

function reaping() {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  const during: (() => Promise<void>)[] = [];
  let calls = 0;
  const runtime = new AgentRuntime({
    clock: () => clock.now,
    config: { lock_ttl: TTL, lock_wait: 0 },
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['step'], max_steps: 10 } } }),
    tools: new ToolRegistry().register({ name: 'step', handle: async () => { await during.shift()?.(); return 'stepped'; } }),
    client: async () => {
      clock.now += 40;
      calls += 1;
      return calls < 4 ? toolStep(`s${calls}`) : { text: 'done', finishReason: 'stop' };
    },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const harness = new PrismHarness({
    drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime,
    runs: { installationId: 'inst-a', workerId: 'worker-1', now: () => clock.now, process: { host: 'host-a', pid: 4242, processStartedAt: WORKER_START } },
  });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('liveness') as unknown as Session;
  // Another host, whose registry reads the worker as expired: the run is
  // judged live only by its lease.
  const reaper = (ahead = 0) => new RunReaper({
    ephemeral, durable, installationId: 'inst-a', now: () => clock.now + ahead, host: 'host-b', skewMargin: SKEW,
    probe: new ProcRunProbe(() => null, () => WORKER_START),
    registry: { beat: async () => {}, verdict: async () => 'expired' },
  });
  const stateKey = `${session().key()}:ephemeral`;
  const leaseKey = `${session().key()}:lease`;
  return { clock, ephemeral, durable, runtime, session, reaper, during, stateKey, leaseKey };
}

describe('the run reaper judges liveness from the renewed run lease', () => {
  it('a run renewing for longer than one ttl and the skew is live to decide() and to the reaper, and is not reaped', async () => {
    const w = reaping();
    const taken = w.clock.now;
    const seen: string[] = [];
    let ownerUntil = 0;
    let decided = '';
    // During the run's third tool call, more than one ttl plus the skew
    // after the run began.
    w.during.push(async () => {}, async () => {}, async () => {
      expect(w.clock.now - taken).toBeGreaterThan(TTL + SKEW);
      const run = (await w.session().run()) as unknown as JsonObject;
      ownerUntil = (run.owner as JsonObject).lease_until as number;
      [decided] = await decideReap(run, run.id as string, 'inst-a', 'host-b', w.clock.now, SKEW, false,
        new ProcRunProbe(() => null, () => WORKER_START), { beat: async () => {}, verdict: async () => 'expired' });
      seen.push(...(await w.reaper().sweep({ dryRun: true })).map((d) => d.verdict));
      seen.push(...(await w.reaper().sweep()).map((d) => d.verdict));
    });

    const response = await w.runtime.send(w.session(), 'go');

    expect(ownerUntil).toBeGreaterThan(w.clock.now - 40);
    expect(decided).toBe('live');
    expect(seen).toEqual(['live', 'live']);
    expect(response.text).toBe('done');
    expect((await w.session().run())?.status).toBe('completed');
  });

  it('the owner is extended on the clock the owner was written with, never shortened, and keeps its lease id', async () => {
    const w = reaping();
    const session = w.session();
    const token = await session.takeRunLease('run_a', TTL, w.clock.now, false, () => w.clock.now);
    await session.beginRun('run_a', 'm', 'openai', 'gpt-5', undefined, undefined, false, {}, TTL);
    const before = ((await w.ephemeral.get(w.stateKey))!.run as JsonObject).owner as JsonObject;

    w.clock.now += 50;
    await session.renewRunLease('run_a', token, TTL, w.clock.now);
    const after = ((await w.ephemeral.get(w.stateKey))!.run as JsonObject).owner as JsonObject;

    expect(after).toEqual({ ...before, lease_until: w.clock.now + TTL });
    // A shorter renewal leaves the later expiry in place.
    await session.renewRunLease('run_a', token, 1, w.clock.now);
    expect((((await w.ephemeral.get(w.stateKey))!.run as JsonObject).owner as JsonObject).lease_until).toBe(w.clock.now + TTL);
  });

  it('a renewal during another write of the run state waits for it: both land', async () => {
    const w = reaping();
    const session = w.session();
    const token = await session.takeRunLease('run_a', TTL, w.clock.now, false, () => w.clock.now);
    await session.beginRun('run_a', 'm', 'openai', 'gpt-5', undefined, undefined, false, {}, TTL);
    w.clock.now += 50;
    // A host's write of the run state has read it and is about to write it
    // when the run renews.
    let renewing: Promise<void> | null = null;
    w.ephemeral.beforePut = async (key) => {
      if (key !== w.stateKey || renewing !== null) return;
      renewing = session.renewRunLease('run_a', token, TTL, w.clock.now);
      await new Promise((resolve) => setTimeout(resolve, 25));
    };

    await w.session().usingMode('other');
    await renewing;
    w.ephemeral.beforePut = null;

    const state = (await w.ephemeral.get(w.stateKey))!;
    expect(state.mode).toBe('other');
    expect(((state.run as JsonObject).owner as JsonObject).lease_until).toBe(w.clock.now + TTL);
  });

  for (const ending of ['released', 'reaped (the lease bumped to a new token)'] as const) {
    it(`after the lease is ${ending}, a renewal is refused and the run record is unchanged`, async () => {
      const w = reaping();
      const session = w.session();
      const now = w.clock.now;
      const token = await session.takeRunLease('run_a', TTL, now, false, () => w.clock.now);
      await session.beginRun('run_a', 'm', 'openai', 'gpt-5', undefined, undefined, false, {}, TTL);
      if (ending === 'released') await session.releaseRunLease('run_a', token);
      else await w.ephemeral.withLock(`${w.leaseKey}-lock`, async () => { await w.ephemeral.put(w.leaseKey, { token: 'r'.repeat(32) }); });
      const state = JSON.stringify(await w.ephemeral.get(w.stateKey));
      const lease = JSON.stringify(await w.ephemeral.get(w.leaseKey));

      expect(await settle(session.renewRunLease('run_a', token, TTL, now + 1))).toBe('session_lock_lost');
      expect(JSON.stringify(await w.ephemeral.get(w.stateKey))).toBe(state);
      expect(JSON.stringify(await w.ephemeral.get(w.leaseKey))).toBe(lease);
    });
  }

  it('after the lease lapses, a renewal is refused and the run record is unchanged', async () => {
    const w = reaping();
    const session = w.session();
    const token = await session.takeRunLease('run_a', TTL, w.clock.now, false, () => w.clock.now);
    await session.beginRun('run_a', 'm', 'openai', 'gpt-5', undefined, undefined, false, {}, TTL);
    const state = JSON.stringify(await w.ephemeral.get(w.stateKey));

    w.clock.now += TTL + 1;
    expect(await settle(session.renewRunLease('run_a', token, TTL, w.clock.now))).toBe('session_lock_lost');
    expect(JSON.stringify(await w.ephemeral.get(w.stateKey))).toBe(state);
  });

  it('a renewal updates only a running record of its own run: it creates none, and leaves another run or an ended run as it is', async () => {
    const w = reaping();
    const session = w.session();
    const token = await session.takeRunLease('run_a', TTL, w.clock.now, false, () => w.clock.now);

    // No run record: none is created.
    await session.renewRunLease('run_a', token, TTL, w.clock.now + 1);
    expect(await w.ephemeral.get(w.stateKey)).toBeNull();

    // Another run's record, and an ended record of this run, stay as they are.
    for (const run of [
      { id: 'run_other', status: 'running', owner: { lease_until: 1 } },
      { id: 'run_a', status: 'completed', owner: { lease_until: 1 } },
      { id: 'run_a', status: 'running' },
    ]) {
      await w.ephemeral.put(w.stateKey, { run });
      const state = JSON.stringify(await w.ephemeral.get(w.stateKey));
      await session.renewRunLease('run_a', token, TTL, w.clock.now + 2);
      expect(JSON.stringify(await w.ephemeral.get(w.stateKey))).toBe(state);
    }
  });
});

describe('the run reaper judges the lease end again under its locks', () => {
  it('a renewal that lands after the reaper judged the run dead, before it took its locks, keeps the run live: nothing is reaped, nothing is written', async () => {
    const w = reaping();
    const session = w.session();
    const token = await session.takeRunLease('run_a', TTL, w.clock.now, false, () => w.clock.now);
    await session.beginRun('run_a', 'm', 'openai', 'gpt-5', undefined, undefined, false, {}, TTL);
    w.clock.now += 10;
    // The reaper's clock runs 85 s ahead of the owner's: before the renewal
    // the run is past its lease end and the skew; after it, within them.
    const renewed: string[] = [];
    w.ephemeral.beforeLock = { key: session.key(), run: async () => { renewed.push(await settle(session.renewRunLease('run_a', token, TTL, w.clock.now))); } };

    const decisions = await w.reaper(85).sweep();

    expect(renewed).toEqual(['ok']);
    expect(decisions.map((d) => d.verdict)).toEqual(['live']);
    const run = (await w.ephemeral.get(w.stateKey))!.run as JsonObject;
    expect(run.status).toBe('running');
    expect((run.owner as JsonObject).lease_until).toBe(w.clock.now + TTL);
    expect(await session.holdsRunLease(token, 'run_a', w.clock.now)).toBe(true);
    expect(await settle(session.renewRunLease('run_a', token, TTL, w.clock.now))).toBe('ok');
  });

  it('a run is never reaped after a renewal of its lease has landed: a renewal racing the reap is refused once the run is reaped', async () => {
    const w = reaping();
    const session = w.session();
    const token = await session.takeRunLease('run_a', TTL, w.clock.now, false, () => w.clock.now);
    await session.beginRun('run_a', 'm', 'openai', 'gpt-5', undefined, undefined, false, {}, TTL);
    w.clock.now += 10;
    // The reaper's clock runs 85 s ahead of the owner's: before a renewal
    // the run is past its lease end and the skew; after it, within them.
    // The renewal starts once the reaper has read the run as dead, the second
    // time, and before it changes anything.
    let renewing = null as Promise<string> | null;
    w.ephemeral.afterLeaseThenState = { lease: w.leaseKey, state: w.stateKey, run: async () => {
      const contended = new Promise<void>((resolve) => { w.ephemeral.onContended = (key) => { if (key === `${w.leaseKey}-lock`) resolve(); }; });
      renewing = settle(session.renewRunLease('run_a', token, TTL, w.clock.now));
      // Either the renewal has landed, or it is waiting for the lease's lock.
      await Promise.race([renewing, contended]);
    } };
    w.ephemeral.resetTrace();

    const decisions = await w.reaper(85).sweep();
    const renewed = await renewing;
    w.ephemeral.onContended = null;

    expect(renewing).not.toBeNull();
    expect(decisions.map((d) => d.verdict)).toEqual(['reaped']);
    expect(renewed).toBe('session_lock_lost');
    expect(((await w.ephemeral.get(w.stateKey))!.run as JsonObject).status).toBe('failed');
    expect(await session.holdsRunLease(token, 'run_a', w.clock.now)).toBe(false);
  });

  it('control: the same reaper with no renewal reaps the run, and a late renewal brings nothing back', async () => {
    const w = reaping();
    const session = w.session();
    const token = await session.takeRunLease('run_a', TTL, w.clock.now, false, () => w.clock.now);
    await session.beginRun('run_a', 'm', 'openai', 'gpt-5', undefined, undefined, false, {}, TTL);
    w.clock.now += 10;

    expect((await w.reaper(85).sweep()).map((d) => d.verdict)).toEqual(['reaped']);
    expect(await settle(session.renewRunLease('run_a', token, TTL, w.clock.now))).toBe('session_lock_lost');
    expect(((await w.ephemeral.get(w.stateKey))!.run as JsonObject).status).toBe('failed');
  });

  it('a run that renewed and then stalled is live up to its renewed lease end and the skew, reaped one second later, and a late renewal revives nothing', async () => {
    const w = reaping();
    const session = w.session();
    const token = await session.takeRunLease('run_a', TTL, w.clock.now, false, () => w.clock.now);
    await session.beginRun('run_a', 'm', 'openai', 'gpt-5', undefined, undefined, false, {}, TTL);
    for (let i = 0; i < 5; i += 1) {
      w.clock.now += TTL - 1;
      await session.renewRunLease('run_a', token, TTL, w.clock.now);
    }
    w.clock.now += TTL + SKEW;
    expect((await w.reaper().sweep()).map((d) => d.verdict)).toEqual(['live']);

    w.clock.now += 1;
    expect((await w.reaper().sweep()).map((d) => d.verdict)).toEqual(['reaped']);
    const ended = JSON.stringify(await w.ephemeral.get(w.stateKey));
    expect(await settle(session.renewRunLease('run_a', token, TTL, w.clock.now))).toBe('session_lock_lost');
    expect(JSON.stringify(await w.ephemeral.get(w.stateKey))).toBe(ended);
    expect(((await w.ephemeral.get(w.stateKey))!.run as JsonObject).status).toBe('failed');
  });
});
