import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ProcRunProbe,
  RunReaper,
  ToolRegistry,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type LlmResponse,
  type ReapDecision,
  type Session,
  type WorkerRegistry,
} from '../src/index.js';

// G-391.6 rebase checklist item 4 (G-391.5 reaper x R18 lease): the run
// reaper changes the run lease's token, so it must change every copy of it a
// conditioned write checks (`<sessionKey>:lease-mirror` in the thread's store),
// and it must change them THROUGH THE FENCE (putIfLease / appendLogIfLease),
// never with a plain put. Red until the rebase lands that.
//
// Two separate in-memory stores: the lease record is in the ephemeral one (the
// lock store), so the thread's store keeps the mirror. Every clock injected,
// nothing sleeps, no network.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const T0 = 1_800_000_000;
const LATE = T0 + 300 + 31;
const WORKER_START = 'linux:6b0c1f3e-1111-4222-8333-944455556666:pid:[4026531836]:777';
const B = 'b'.repeat(32);
type Hook = (() => Promise<void>) | null;

/** Runs `onStateWrite` once, INSIDE the next write of a `:ephemeral` key (put or putIfLease). */
class Store extends MemorySessionStore {
  onStateWrite: Hook = null;
  /** Runs once, after the next read of a `:ephemeral` key made while this store's lock on that session is held. */
  onLockedStateRead: Hook = null;
  readonly #held = new Set<string>();
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  async #fire(key: string): Promise<void> {
    const hook = key.endsWith(':ephemeral') ? this.onStateWrite : null;
    if (hook !== null) { this.onStateWrite = null; await hook(); }
  }
  /**
   * The next lock on this key is granted at once, as a store whose locks
   * expire grants it once the holder's ttl has run out: a dead worker's
   * session lock does not keep the reaper out for ever.
   */
  lapsed: string | null = null;
  override async withLock<T>(key: string, callback: () => Promise<T>, ttl?: number, wait?: number): Promise<T> {
    if (this.lapsed === key) { this.lapsed = null; return await callback(); }
    return super.withLock(key, async () => {
      this.#held.add(key);
      try { return await callback(); } finally { this.#held.delete(key); }
    }, ttl, wait);
  }
  override async get(key: string): Promise<JsonObject | null> {
    const value = await super.get(key);
    const hook = key.endsWith(':ephemeral') && this.#held.has(key.slice(0, -':ephemeral'.length)) ? this.onLockedStateRead : null;
    if (hook !== null) { this.onLockedStateRead = null; await hook(); }
    return value;
  }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    await this.#fire(key);
    return super.put(key, payload, ttl);
  }
  override async putIfLease(...args: Parameters<MemorySessionStore['putIfLease']>): Promise<boolean> {
    await this.#fire(args[0]);
    return super.putIfLease(...args);
  }
}

const expired: WorkerRegistry = { beat: async () => {}, verdict: async () => 'expired' };

class Rig {
  readonly queue: LlmResponse[] = [];
  readonly durable = new Store('durable');
  readonly ephemeral = new Store('volatile');
  readonly events = new HarnessEvents();
  readonly seen: HarnessEvent[] = [];
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;
  during: (() => Promise<void>) | null = null;

  constructor() {
    const modes = new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'Chat.', tools: ['search'], max_steps: 8 } } });
    const tools = new ToolRegistry().register({ name: 'search', handle: async () => {
      const hook = this.during; this.during = null; if (hook !== null) await hook(); return 'Found it';
    } });
    this.events.listen((event) => { if (event.type === 'run.reaped') this.seen.push(event); });
    this.runtime = new AgentRuntime({ modes, tools, events: this.events, client: async () => this.queue.shift() ?? { text: 'Done.', finishReason: 'stop' } });
    const durable = this.durable, ephemeral = this.ephemeral;
    this.harness = new PrismHarness({
      drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime: this.runtime,
      runs: { installationId: 'inst-a', workerId: 'worker-1', now: () => T0, process: { host: 'host-a', pid: 4242, processStartedAt: WORKER_START } },
    });
  }

  session(): Session { return this.harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session; }

  reaper(): RunReaper {
    return new RunReaper({ ephemeral: this.ephemeral, durable: this.durable, installationId: 'inst-a', now: () => LATE,
      probe: new ProcRunProbe(() => null, () => WORKER_START), registry: expired, host: 'host-b', skewMargin: 30, events: this.events });
  }

  async token(store: MemorySessionStore, suffix: 'lease' | 'lease-mirror'): Promise<unknown> {
    return (await store.get(`${this.session().key()}:${suffix}`))?.token ?? null;
  }
}

const verdicts = (decisions: ReapDecision[]): string[] => decisions.map((d) => d.verdict + (d.reason === null ? '' : `:${d.reason}`));
const code = (error: { code?: string }): string => error.code ?? 'threw';

async function results(session: Session, id: string): Promise<string[]> {
  return (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : []))
    .filter((entry) => entry.tool_call_id === id).map((entry) => String(entry.result));
}

describe('G-391.6 checklist item 4: the run reaper bumps the R18 lease mirror through the fence', () => {
  it('a reap of a lease-expired run bumps the thread store\'s lease mirror, so the reaped run\'s own row never lands', async () => {
    const r = new Rig();
    let reaped: string[] = [];
    // The worker is reaped while its tool runs; its result row is its next own write.
    r.during = async () => {
      // The worker's turn holds the session lock; a dead worker's lapses.
      r.ephemeral.lapsed = r.session().key();
      reaped = verdicts(await r.reaper().sweep());
    };
    r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'search', arguments: { q: 'x' } }] }, { text: 'Never kept.', finishReason: 'stop' });
    const outcome = await r.runtime.send(r.session(), 'go').then((response) => response.finishReason, code);

    expect(reaped).toEqual(['reaped:host_expired']);
    expect(outcome).toBe('session_lock_lost');
    const lease = await r.token(r.ephemeral, 'lease');
    expect(lease).toMatch(/^[0-9a-f]{32}$/);
    // Every copy a conditioned write checks names the reaper's token.
    expect(await r.token(r.durable, 'lease-mirror')).toBe(lease);
    // So nothing the reaped run wrote after its reap is in the thread.
    expect(await results(r.session(), 'c1')).toEqual([]);
    expect(r.seen.map((event) => event.type)).toEqual(['run.reaped']);
  });

  it('a stale reaper whose lease was taken over inside its own write writes nothing', async () => {
    const r = new Rig();
    const runId = `run_${'a'.repeat(24)}`;
    await r.session().beginRun(runId, 'chat', 'openai', 'gpt-4o', undefined, undefined, false, {}, 300);
    const key = r.session().key();
    // Inside the reaper's write of the run's end, another holder takes the
    // lease, as takeRunLease writes it: the record and the thread store's mirror.
    r.ephemeral.onStateWrite = async () => {
      const current = (await r.ephemeral.get(`${key}:lease`)) ?? {};
      await r.ephemeral.put(`${key}:lease`, { ...current, token: B });
      await r.durable.put(`${key}:lease-mirror`, { token: B });
    };

    const decisions = verdicts(await r.reaper().sweep());

    const run = (await r.session().run())!;
    // The run is not ended under the new holder, and its lease is untouched.
    expect({ status: run.status, reaped: run.reaped ?? null }).toEqual({ status: 'running', reaped: null });
    expect(await r.token(r.ephemeral, 'lease')).toBe(B);
    expect(await r.token(r.durable, 'lease')).toBeNull();
    expect(await r.token(r.durable, 'lease-mirror')).toBe(B);
    expect(decisions).not.toContain('reaped:host_expired');
    expect(r.seen).toEqual([]);
  });

  it('a reaper that stalls after reading the run never takes, nor ends, a lease another holder took meanwhile', async () => {
    const r = new Rig();
    const runId = `run_${'a'.repeat(24)}`;
    await r.session().beginRun(runId, 'chat', 'openai', 'gpt-4o', undefined, undefined, false, {}, 300);
    const key = r.session().key();
    // The reaper's lock lapses while it is stalled after reading the run
    // under it, and another holder takes the lease before it resumes.
    r.ephemeral.onLockedStateRead = async () => {
      const current = (await r.ephemeral.get(`${key}:lease`)) ?? {};
      await r.ephemeral.put(`${key}:lease`, { ...current, token: B });
      await r.durable.put(`${key}:lease-mirror`, { token: B });
    };

    const decisions = verdicts(await r.reaper().sweep());

    const run = (await r.session().run())!;
    expect({ status: run.status, reaped: run.reaped ?? null }).toEqual({ status: 'running', reaped: null });
    expect(await r.token(r.ephemeral, 'lease')).toBe(B);
    expect(await r.token(r.durable, 'lease-mirror')).toBe(B);
    expect(decisions).toEqual(['held:host_expired']);
    expect(r.seen).toEqual([]);
  });
});
