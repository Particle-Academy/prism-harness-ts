import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type Session,
} from '../src/index.js';
import { writeAsRun } from '../src/lease-write.js';

// More of a run's own writes, each probed where the run makes it: the run
// state beginRun writes, a fenced write whose own lease lapses while it waits
// for its ancestors' lease locks (a stored value and a thread row), a fenced
// forget whose lease is retaken just before it, and the rows of a person's
// message a run delivers at a step boundary, with the inbox that message
// came from.
// Offline; every store is in memory; the clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const TTL = 60;

class Store extends MemorySessionStore {
  beforeLock: ((key: string) => Promise<void>) | null = null;
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds = 10, waitSeconds = 5): Promise<T> {
    if (this.beforeLock !== null) await this.beforeLock(key);
    return super.withLock(key, callback, ttlSeconds, waitSeconds);
  }
}

const codeOf = (error: unknown): string | undefined => (error as { code?: string } | null)?.code;
const toolStep = (id: string): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: [{ id, name: 'step', arguments: {} }] });

function single() {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  const runtime = new AgentRuntime({
    clock: () => clock.now,
    config: { lock_ttl: TTL, lock_wait: 0 },
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: [], max_steps: 4 } } }),
    tools: new ToolRegistry(),
    client: async () => ({ text: 'done', finishReason: 'stop' }),
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('lease');
  const key = session().key();
  return { clock, ephemeral, durable, runtime, session, key, leaseKey: `${key}:lease` };
}

describe('the run state beginRun writes', () => {
  it('a lease that lapses before the write writes no running run', async () => {
    const w = single();
    let armed = false, lapsed = false;
    // After the run-tree entry, the next lock on the state is beginRun's run-state write.
    w.durable.beforeLock = async (key) => { if (key === `${w.key}:run-trees`) armed = true; };
    w.ephemeral.beforeLock = async (key) => {
      if (!armed || lapsed || key !== `${w.key}:ephemeral`) return;
      lapsed = true;
      w.clock.now += TTL + 1;
    };

    const failure = await w.runtime.send(w.session(), 'go').then(() => null, (error: unknown) => error);

    expect(lapsed).toBe(true);
    expect(codeOf(failure)).toBe('session_lock_lost');
    expect(((await w.ephemeral.get(`${w.key}:ephemeral`))?.run as JsonObject | undefined)?.status).not.toBe('running');
  });

  it("a lease another worker took before the write leaves that worker's run in the slot", async () => {
    const w = single();
    let armed = false, retaken = false;
    w.durable.beforeLock = async (key) => { if (key === `${w.key}:run-trees`) armed = true; };
    w.ephemeral.beforeLock = async (key) => {
      if (!armed || retaken || key !== `${w.key}:ephemeral`) return;
      retaken = true;
      w.clock.now += TTL + 1;
      await w.ephemeral.withLock(`${w.leaseKey}-lock`, async () => {
        await w.ephemeral.put(w.leaseKey, { token: 'b'.repeat(32), until: w.clock.now + TTL, runs: { run_b: w.clock.now + TTL } });
      });
      await w.ephemeral.put(`${w.key}:ephemeral`, { run: { id: 'run_b', status: 'running' } });
    };

    const failure = await w.runtime.send(w.session(), 'go').then(() => null, (error: unknown) => error);

    expect(retaken).toBe(true);
    expect(codeOf(failure)).toBe('session_lock_lost');
    expect(((await w.ephemeral.get(`${w.key}:ephemeral`))?.run as JsonObject | undefined)?.id).toBe('run_b');
  });
});

describe('a fenced write that waits for its ancestors\' lease locks', () => {
  it('is refused when its own lease lapses while it waits', async () => {
    const w = single();
    const clock = () => w.clock.now;
    const parent = new PrismHarness({ drivers: { e: () => w.ephemeral, d: () => w.durable }, stores: { ephemeral: 'e', durable: 'd' } })
      .for({ type: 'User', id: 1 }).session('parent');
    const child = w.session();
    await parent.takeRunLease('run_p', 600, w.clock.now, false, clock);
    await child.takeRunLease('run_c', TTL, w.clock.now, false, clock, parent.runFence('run_p'));
    const fence = child.runFence('run_c')!;
    // The child's lease lapses while the write waits on its parent's lease lock.
    w.ephemeral.beforeLock = async (key) => { if (key === `${parent.key()}:lease-lock`) w.clock.now += TTL + 1; };

    const outcome = await writeAsRun(w.durable, 'probe:key', { x: 1 }, fence).then(() => 'written', (error: unknown) => codeOf(error));
    w.ephemeral.beforeLock = null;

    expect(outcome).toBe('session_lock_lost');
    expect(await w.durable.get('probe:key')).toBeNull();
  });
});

describe('a fenced forget', () => {
  it('is refused when its own lease is retaken just before the forget takes the lease lock: the key stays', async () => {
    const w = single();
    const clock = () => w.clock.now;
    const session = w.session();
    await session.takeRunLease('run_a', TTL, w.clock.now, false, clock);
    const fence = session.runFence('run_a')!;
    await w.ephemeral.put('probe:key', { x: 1 });
    // The run's own entry is judged held first; another worker then retakes
    // the lease just before the forget takes the lease record's lock.
    let retaken = false;
    w.ephemeral.beforeLock = async (key) => {
      if (retaken || key !== `${w.leaseKey}-lock`) return;
      retaken = true;
      await w.ephemeral.put(w.leaseKey, { token: 'b'.repeat(32), until: w.clock.now + TTL, runs: { run_b: w.clock.now + TTL } });
    };

    const outcome = await writeAsRun(w.ephemeral, 'probe:key', 'forget', fence).then(() => 'forgotten', (error: unknown) => codeOf(error));
    w.ephemeral.beforeLock = null;

    expect(retaken).toBe(true);
    expect(outcome).toBe('session_lock_lost');
    expect(await w.ephemeral.get('probe:key')).toEqual({ x: 1 });
  });
});

describe("a person's message a child run delivers at a step boundary", () => {
  function nested() {
    const clock = { now: 1_800_000_000 };
    const ephemeral = new Store('volatile');
    const durable = new Store('durable');
    const modes = new ModeRegistry({
      default: 'chat',
      modes: {
        chat: { system_prompt: 'Parent.', tools: ['research'], max_steps: 6, subagents: { research: { mode: 'research' } } } as ModeConfig,
        research: { system_prompt: 'Child.', tools: ['step'], max_steps: 6 } as ModeConfig,
      },
    });
    const tools = new ToolRegistry();
    let childRequests = 0;
    const holder: { onStep: (() => Promise<void>) | null } = { onStep: null };
    tools.register({ name: 'step', handle: async () => { await holder.onStep?.(); return 'stepped'; } });
    const runtime: AgentRuntime = new AgentRuntime({
      clock: () => clock.now,
      config: { lock_ttl: TTL, lock_wait: 0 },
      modes,
      tools,
      client: async (request: LlmRequest): Promise<LlmResponse> => {
        if (JSON.stringify(request).includes('Child.')) {
          childRequests += 1;
          return childRequests === 1 ? toolStep('c1') : { text: 'child done', finishReason: 'stop' };
        }
        return JSON.stringify(request).includes('"d1"')
          ? { text: 'parent done', finishReason: 'stop' }
          : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'd1', name: 'research', arguments: { task: 'dig' } }] };
      },
    } as ConstructorParameters<typeof AgentRuntime>[0]);
    const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
    const session = (scope = 'chat') => harness.for({ type: 'User', id: 1 }).session(scope);
    tools.register(new SubagentRunner(harness, runtime).tool(modes.resolve('chat').subagents.research!, session(), RunContext.root('host', new RunBudget(100)), 'host_run'));
    const parentKey = session().key();
    const childScope = 'chat::sub::research';
    const childKey = session(childScope).key();
    return { clock, ephemeral, durable, runtime, session, parentKey, childScope, childKey, holder, childRequests: () => childRequests };
  }

  for (const lost of ['the parent\'s lease is retaken', 'the child\'s own lease lapses'] as const) {
    it(`${lost} just before delivery: no row of the message is written, and the inbox keeps it`, async () => {
      const w = nested();
      let queued = '';
      let inbox = '';
      let rows = '';
      // During the child's tool call, a person's message is queued for the child's run.
      w.holder.onStep = async () => {
        const child = w.session(w.childScope);
        const run = await child.run();
        queued = await child.inject(run!.id, 'also check the tides');
      };
      // The delivery takes the child's cancel lock with the inbox non-empty:
      // the lease is lost right there, after the tool's result row.
      w.ephemeral.beforeLock = async (key) => {
        if (key !== `${w.childKey}:cancel-lock` || queued !== 'queued' || inbox !== '') return;
        const stored = await w.durable.get(`${w.childKey}:inject`);
        if (stored === null) return;
        inbox = JSON.stringify(stored);
        rows = JSON.stringify(await w.durable.get(`${w.childKey}:thread`));
        if (lost === 'the parent\'s lease is retaken') {
          await w.ephemeral.withLock(`${w.parentKey}:lease-lock`, async () => {
            await w.ephemeral.put(`${w.parentKey}:lease`, { token: 'b'.repeat(32), until: w.clock.now + TTL, runs: { run_b: w.clock.now + TTL } });
          });
        } else {
          w.clock.now += TTL + 1;
        }
      };

      const failure = await w.runtime.send(w.session(), 'go').then(() => null, (error: unknown) => error);

      expect(queued).toBe('queued');
      expect(inbox).toContain('also check the tides');
      expect(codeOf(failure)).toBe('session_lock_lost');
      expect(w.childRequests()).toBe(1);
      expect(JSON.stringify(await w.durable.get(`${w.childKey}:thread`))).toBe(rows);
      expect(rows).not.toContain('also check the tides');
      // The message stays queued for whoever holds the session now.
      expect(JSON.stringify(await w.durable.get(`${w.childKey}:inject`))).toBe(inbox);
    });
  }

  it("a child's row write whose own lease lapses while it waits for its parent's lease lock writes no row", async () => {
    const w = nested();
    let lapsed = false;
    // While the child's first thread-row write waits for the parent's lease
    // lock (the lock taken from the thread's write, after that write has
    // judged the child's lease held), the parent's worker renews the
    // parent's lease and the child's own lease lapses.
    w.ephemeral.beforeLock = async (key) => {
      if (lapsed || key !== `${w.parentKey}:lease-lock`) return;
      if (!(new Error().stack ?? '').replace(/[\\]/g, '/').includes('/src/thread.ts')) return;
      lapsed = true;
      const parent = (await w.ephemeral.get(`${w.parentKey}:lease`))!;
      const runs = Object.fromEntries(Object.entries(parent.runs as Record<string, number>).map(([run, until]) => [run, until + 1000]));
      await w.ephemeral.put(`${w.parentKey}:lease`, { ...parent, until: (parent.until as number) + 1000, runs });
      w.clock.now += TTL + 1;
    };

    const failure = await w.runtime.send(w.session(), 'go').then(() => null, (error: unknown) => error);

    expect(lapsed).toBe(true);
    // The child wrote nothing and asked nothing; its parent, still held,
    // gets the child's failure as that call's result and finishes.
    expect(failure).toBeNull();
    expect(w.childRequests()).toBe(0);
    const stored = await w.durable.get(`${w.childKey}:thread`);
    expect(Array.isArray(stored?.messages) ? stored.messages.length : 0).toBe(0);
    expect(JSON.stringify(await w.durable.get(`${w.parentKey}:thread`))).toContain('did not run: it failed (HarnessError session_lock_lost)');
  });
});
