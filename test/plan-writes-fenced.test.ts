import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  Plans,
  PrismHarness,
  RunContext,
  recordApproval,
  ToolRegistry,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type LlmResponse,
  type ModeConfig,
  type Session,
} from '../src/index.js';

// A run's plan writes land only while it still holds its session lease: the
// plan record and the live-plans index, written by the model's plan tools,
// by the plan context at the start of a turn and by the plan's bookkeeping
// when a turn parks or ends. A run that lost its lease writes nothing and is
// refused session_lock_lost; it never overwrites the plan of the run that
// took over. A host's own plan writes are never fenced. Offline; every store
// is in memory; the clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const TTL = 5;

interface Hook { match: (key: string) => boolean; skip: number; run: (key: string) => Promise<void> }

/** A memory store whose withLock runs a one-shot hook BEFORE taking a matching key's lock. */
class Store extends MemorySessionStore {
  readonly hooks: Hook[] = [];
  readonly locked: string[] = [];
  /** One-shot hooks run AFTER a read of a matching key, before the value is returned. */
  readonly afterRead: Hook[] = [];
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  hook(match: (key: string) => boolean, run: (key: string) => Promise<void>, skip = 0): void { this.hooks.push({ match, skip, run }); }
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds = 10, waitSeconds = 5): Promise<T> {
    this.locked.push(key);
    const index = this.hooks.findIndex((hook) => hook.match(key));
    if (index !== -1) {
      const hook = this.hooks[index]!;
      if (hook.skip > 0) hook.skip -= 1;
      else { this.hooks.splice(index, 1); await hook.run(key); }
    }
    return super.withLock(key, callback, ttlSeconds, waitSeconds);
  }
  override async get(key: string): Promise<JsonObject | null> {
    const value = await super.get(key);
    const index = this.afterRead.findIndex((hook) => hook.match(key));
    if (index !== -1) {
      const hook = this.afterRead[index]!;
      if (hook.skip > 0) hook.skip -= 1;
      else { this.afterRead.splice(index, 1); await hook.run(key); }
    }
    return value;
  }
}

const steps = (count: number): JsonObject[] => Array.from({ length: count }, (_, i) => ({ title: `Step ${i + 1}`, instruction: `Do part ${i + 1}.`, owner: 'agent' }));
const draft = (): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'p1', name: 'plan_draft', arguments: { goal: 'Plan the trip', steps: steps(2) } }] });

function rig() {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  const queue: LlmResponse[] = [];
  /** Runs before each model call, in the run's own process. */
  const model: { before: (() => void) | null } = { before: null };
  const modes = new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'Plan.', tools: [], plans: true, max_steps: 6 } as ModeConfig } });
  const make = () => {
    const events: HarnessEvent[] = [];
    const bus = new HarnessEvents();
    bus.listen((event) => { events.push(event); });
    const plans = new Plans({ modes, config: { enabled: true }, events: bus });
    const runtime = new AgentRuntime({
      clock: () => clock.now,
      config: { lock_ttl: TTL, lock_wait: 0 },
      events: bus,
      modes,
      tools: new ToolRegistry(),
      client: async () => { model.before?.(); return queue.shift() ?? { text: 'done', finishReason: 'stop' }; },
    } as ConstructorParameters<typeof AgentRuntime>[0]);
    const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime, plans });
    const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat');
    return { runtime, session, events, plans };
  };
  const a = make();
  const key = `${a.session().key()}:plan`;
  /** Another worker takes the session: the lease lapses and it takes a lease of its own. */
  const takeover = async (): Promise<void> => {
    clock.now += TTL + 5;
    await make().session().takeRunLease('run_b', TTL, clock.now, false, () => clock.now);
  };
  return { clock, ephemeral, durable, queue, a, make, key, takeover, model };
}

const bytes = async (store: Store, key: string): Promise<string> => JSON.stringify(await store.get(key));
const outcome = (promise: Promise<unknown>): Promise<string> => promise.then(() => 'ok', (error: unknown) => (error as { code?: string }).code ?? String(error));

const INDEX = 'prism-harness:plans:live';

describe('a run that lost its lease writes no plan', () => {
  it("the model's plan tool, as its call is decided: no proposal is recorded, and the run is refused", async () => {
    const w = rig();
    w.queue.push(draft());
    let left = '';
    w.durable.hook((k) => k === w.key, async () => { await w.takeover(); left = await bytes(w.durable, w.key); });

    expect(await outcome(w.a.runtime.send(w.a.session(), 'Plan the trip'))).toBe('session_lock_lost');
    expect(left).toBe('null');
    expect(await bytes(w.durable, w.key)).toBe(left);
    expect(w.a.events.map((event) => event.type)).not.toContain('plan.updated');
  });

  it('the live-plans index: a run that lost its lease after its plan write leaves the index as it was', async () => {
    const w = rig();
    w.queue.push(draft());
    let left = '';
    w.durable.hook((k) => k === INDEX, async () => { await w.takeover(); left = await bytes(w.durable, INDEX); });

    expect(await outcome(w.a.runtime.send(w.a.session(), 'Plan the trip'))).toBe('session_lock_lost');
    expect(await bytes(w.durable, INDEX)).toBe(left);
  });

  it('the plan bookkeeping as a turn parks: the approvals it staged are not bound by a run that lost its lease', async () => {
    const w = rig();
    w.queue.push(draft());
    let left = '';
    w.durable.hook((k) => k === w.key, async () => { await w.takeover(); left = await bytes(w.durable, w.key); }, 1);

    expect(await outcome(w.a.runtime.send(w.a.session(), 'Plan the trip'))).toBe('session_lock_lost');
    expect(left).toContain('Plan the trip');
    expect(await bytes(w.durable, w.key)).toBe(left);
  });

  it('the plan context at the start of a turn: a superseding message from a run that lost its lease rejects nothing', async () => {
    const w = rig();
    w.queue.push(draft());
    await w.a.runtime.send(w.a.session(), 'Plan the trip');
    let left = '';
    w.durable.hook((k) => k === w.key, async () => { await w.takeover(); left = await bytes(w.durable, w.key); });

    expect(await outcome(w.a.runtime.send(w.a.session(), 'Something else'))).toBe('session_lock_lost');
    expect(left).toContain('Plan the trip');
    expect(left).not.toContain('rejected');
    expect(await bytes(w.durable, w.key)).toBe(left);
  });

  it("the model's plan tool as its approved call runs: the plan is not activated by a run that lost its lease", async () => {
    const w = rig();
    w.queue.push(draft());
    const first = await w.a.runtime.send(w.a.session(), 'Plan the trip');
    await recordApproval(w.a.session(), first.pendingApprovals[0]!.id, true);
    let left = '';
    w.durable.hook((k) => k === w.key, async () => { await w.takeover(); left = await bytes(w.durable, w.key); });

    expect(await outcome(w.a.runtime.send(w.a.session(), ''))).toBe('session_lock_lost');
    expect(left).not.toContain('"status":"active"');
    expect(await bytes(w.durable, w.key)).toBe(left);
  });

  it("control: a host's own plan write is never fenced, and a run holding its lease writes its plan", async () => {
    const w = rig();
    w.queue.push(draft());
    const first = await w.a.runtime.send(w.a.session(), 'Plan the trip');
    expect(first.finishReason).toBe('awaiting_approval');
    expect(await bytes(w.durable, w.key)).toContain('Plan the trip');
    // The host cancels the plan from its own session object while another worker holds the lease.
    await w.takeover();
    const handle = await w.a.session().plan();
    await handle.cancel(RunContext.metadata(null, 'user:ada'));
    expect(await bytes(w.durable, w.key)).toContain('cancelled');
  });
});

describe('a run\'s plan write is fenced by the lease of the run writing it', () => {
  /** Arms `run` for the first read of the plan once the model has asked for the plan tool. */
  const onPlanToolRead = (w: ReturnType<typeof rig>, run: () => Promise<void>): void => {
    w.model.before = () => {
      w.model.before = null;
      w.durable.afterRead.push({ match: (k) => k === w.key, skip: 0, run });
    };
  };

  it('a run that holds its own lease writes its plan, whatever another run on the session holds', async () => {
    const w = rig();
    w.queue.push(draft());
    const session = w.a.session();
    // Another run on the session, its lease not held.
    onPlanToolRead(w, async () => { await session.takeRunLease('run_sibling', 1, w.clock.now - 10, false, () => w.clock.now); });

    const response = await w.a.runtime.send(session, 'Plan the trip');

    expect(response.finishReason).toBe('awaiting_approval');
    expect(await bytes(w.durable, w.key)).toContain('Plan the trip');
    expect(await bytes(w.durable, INDEX)).toContain(session.key());
  });

  it('a run that no longer holds its own lease writes no plan, whatever another run on the session holds', async () => {
    const w = rig();
    w.queue.push(draft());
    const session = w.a.session();
    // The run's own lease lapses; another run on the session holds one.
    onPlanToolRead(w, async () => {
      w.clock.now += TTL + 5;
      await session.takeRunLease('run_sibling', TTL, w.clock.now, false, () => w.clock.now);
    });

    expect(await outcome(w.a.runtime.send(session, 'Plan the trip'))).toBe('session_lock_lost');
    expect(await bytes(w.durable, w.key)).toBe('null');
    expect(await bytes(w.durable, INDEX)).toBe('null');
    expect(w.a.events.map((event) => event.type)).not.toContain('plan.updated');
  });
});
