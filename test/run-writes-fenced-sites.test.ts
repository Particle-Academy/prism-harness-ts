import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolAuthorizer,
  ToolRegistry,
  StoreTaskSource,
  agentCompletionTool,
  type AgentTask,
  type AgentTaskSource,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type TaskOutcome,
  type Session,
  type SessionStore,
} from '../src/index.js';

// Every durable write a run makes on its own behalf lands only while the run
// still holds its session lease. One probe per write site: worker A is about
// to make the write; before it commits, A's lease is lost to a takeover (the
// clock passes the lease ttl and worker B takes the session); A writes
// nothing, is refused session_lock_lost, and announces nothing for it. The
// seam is the store: a hook runs before A's write takes the key's lock.
// Offline; every store is in memory; the clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const TTL = 5;

interface Hook { match: (key: string) => boolean; skip: number; run: (key: string) => Promise<void> }

/** A memory store whose withLock runs a one-shot hook BEFORE taking a matching key's lock. */
class Store extends MemorySessionStore {
  readonly hooks: Hook[] = [];
  /** One-shot hooks run before a putIfLease on a matching key. */
  readonly beforeConditioned: Hook[] = [];
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  hook(match: (key: string) => boolean, run: (key: string) => Promise<void>, skip = 0): void { this.hooks.push({ match, skip, run }); }
  /** One-shot hooks run before a put on a matching key. */
  readonly beforePut: Hook[] = [];
  /** Called when a lock is asked for while another holder has it. */
  onContended: ((key: string) => void) | null = null;
  readonly #held = new Set<string>();
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds = 10, waitSeconds = 5): Promise<T> {
    await fire(this.hooks, key);
    if (this.#held.has(key)) this.onContended?.(key);
    return super.withLock(key, async () => {
      this.#held.add(key);
      try { return await callback(); } finally { this.#held.delete(key); }
    }, ttlSeconds, waitSeconds);
  }
  override async put(key: string, payload: JsonObject, ttlSeconds: number | null = null): Promise<void> {
    await fire(this.beforePut, key);
    return super.put(key, payload, ttlSeconds);
  }
  override async putIfLease(key: string, payload: JsonObject, leaseKey: string, token: string, ttlSeconds: number | null = null): Promise<boolean> {
    await fire(this.beforeConditioned, key);
    return super.putIfLease(key, payload, leaseKey, token, ttlSeconds);
  }
}

async function fire(hooks: Hook[], key: string): Promise<void> {
  const index = hooks.findIndex((hook) => hook.match(key));
  if (index === -1) return;
  const hook = hooks[index]!;
  if (hook.skip > 0) { hook.skip -= 1; return; }
  hooks.splice(index, 1);
  await hook.run(key);
}

type Client = (name: string, request: LlmRequest) => Promise<LlmResponse>;

interface Worker { runtime: AgentRuntime; harness: PrismHarness; session: (scope?: string) => Session; events: HarnessEvent[] }

const CHILD_SCOPE = 'chat::sub::research';

/** Two workers (two runtimes, two harnesses) on one session's stores, sharing one clock. */
function rig(client: Client, childTools: string[] = []) {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  const modes = new ModeRegistry({
    default: 'chat',
    modes: {
      chat: { system_prompt: 'Parent.', tools: ['research', 'complete_task'], max_steps: 6, subagents: { research: { mode: 'research' } } } as ModeConfig,
      research: { system_prompt: 'Child.', tools: childTools, max_steps: 4 } as ModeConfig,
    },
  });
  const make = (name: string): Worker => {
    const events: HarnessEvent[] = [];
    const bus = new HarnessEvents();
    bus.listen((event) => { events.push(event); });
    const tools = new ToolRegistry();
    const authorizer = new ToolAuthorizer({ enabled: true });
    const runtime = new AgentRuntime({
      clock: () => clock.now,
      config: { lock_ttl: TTL, lock_wait: 0 },
      events: bus,
      modes,
      tools,
      authorizer,
      client: (request: LlmRequest) => client(name, request),
    } as ConstructorParameters<typeof AgentRuntime>[0]);
    const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
    const session = (scope = 'chat') => harness.for({ type: 'User', id: 1 }).session(scope);
    registries.set(runtime, tools);
    tools.register(new SubagentRunner(harness, runtime).tool(modes.resolve('chat').subagents.research!, session(), RunContext.root('host', new RunBudget(100)), 'host_run'));
    return { runtime, harness, session, events };
  };
  return { clock, ephemeral, durable, make, authorizer: () => new ToolAuthorizer({ enabled: true }) };
}

const isTreeKey = (key: string): boolean => key.includes(':run-tree:') && !key.endsWith(':cancelled');
const bytes = async (store: Store, key: string): Promise<string> => JSON.stringify(await store.get(key));
const codeOf = (error: unknown): string | undefined => (error as { code?: string } | null)?.code;
const outcome = (promise: Promise<unknown>): Promise<string> => promise.then(() => 'ok', (error: unknown) => codeOf(error) ?? String(error));
const isParent = (request: LlmRequest): boolean => JSON.stringify(request).includes('Parent.');
const delegate: LlmResponse = { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'd1', name: 'research', arguments: { task: 'dig' } }] };
const types = (worker: Worker, sessionKey?: string): string[] => worker.events
  .filter((event) => sessionKey === undefined || (event as { sessionKey?: string }).sessionKey === sessionKey).map((event) => event.type);

/** B takes the session and finishes a turn of its own. */
async function takeover(w: ReturnType<typeof rig>, b: Worker, scope = 'chat'): Promise<void> {
  w.clock.now += TTL + 5;
  await b.runtime.send(b.session(scope), 'from B');
}

describe('the run-tree membership write in beginRun', () => {
  it('a run that lost its lease before the write writes no run-tree entry, is refused, and announces no start', async () => {
    let b: Worker | null = null;
    const w = rig(async () => ({ text: 'done', finishReason: 'stop' }));
    const a = w.make('A');
    b = w.make('B');
    const key = `${a.session().key()}:run-trees`;
    let leftByB = '';
    w.durable.hook((k) => k === key, async () => {
      await takeover(w, b!);
      leftByB = await bytes(w.durable, key);
    });

    expect(await outcome(a.runtime.send(a.session(), 'from A'))).toBe('session_lock_lost');
    expect(leftByB).not.toBe('null');
    expect(await bytes(w.durable, key)).toBe(leftByB);
    expect(types(a)).not.toContain('run.started');
    expect(types(a)).not.toContain('run.failed');
  });

  it('control: with the lease held the entry lands', async () => {
    const w = rig(async () => ({ text: 'done', finishReason: 'stop' }));
    const a = w.make('A');
    const response = await a.runtime.send(a.session(), 'from A');
    const stored = await w.durable.get(`${a.session().key()}:run-trees`);
    expect(Object.keys((stored?.runs ?? {}) as JsonObject)).toContain(response.runId);
  });
});

describe('a child start written by the parent run, fenced by the parent\'s lease', () => {
  it('rememberChildStart: a parent that lost its lease writes no child binding or mode, and the child never starts', async () => {
    let b: Worker | null = null;
    const w = rig(async (_name, request) => isParent(request)
      ? (JSON.stringify(request).includes('"d1"') ? { text: 'parent done', finishReason: 'stop' } : delegate)
      : { text: 'child done', finishReason: 'stop' });
    const a = w.make('A');
    b = w.make('B');
    const childKey = a.session(CHILD_SCOPE).key();
    let leftDurable = '', leftEphemeral = '';
    w.durable.hook((k) => k === `${childKey}:durable`, async () => {
      await takeover(w, b!);
      leftDurable = await bytes(w.durable, `${childKey}:durable`);
      leftEphemeral = await bytes(w.ephemeral, `${childKey}:ephemeral`);
    });

    expect(await outcome(a.runtime.send(a.session(), 'from A'))).toBe('session_lock_lost');
    expect(await bytes(w.durable, `${childKey}:durable`)).toBe(leftDurable);
    expect(await bytes(w.ephemeral, `${childKey}:ephemeral`)).toBe(leftEphemeral);
    expect(types(a, childKey)).not.toContain('run.started');
    expect(types(a, a.session().key())).not.toContain('run.failed');
    expect(types(a, a.session().key())).not.toContain('run.finished');
  });

  it('control: with the parent\'s lease held the child binding lands', async () => {
    const w = rig(async (_name, request) => isParent(request)
      ? (JSON.stringify(request).includes('"d1"') ? { text: 'parent done', finishReason: 'stop' } : delegate)
      : { text: 'child done', finishReason: 'stop' });
    const a = w.make('A');
    await a.runtime.send(a.session(), 'from A');
    const stored = await w.durable.get(`${a.session(CHILD_SCOPE).key()}:durable`);
    expect(stored?.child_binding).toBeDefined();
    expect(stored?.child_provisional).toBeUndefined();
  });

  it('confirmChildStart: a parent that lost its lease leaves the start\'s provisional marks as they are', async () => {
    let b: Worker | null = null;
    const w = rig(async (_name, request) => isParent(request)
      ? (JSON.stringify(request).includes('"d1"') ? { text: 'parent done', finishReason: 'stop' } : delegate)
      : { text: 'child done', finishReason: 'stop' });
    const a = w.make('A');
    b = w.make('B');
    const childKey = a.session(CHILD_SCOPE).key();
    let leftByB = '';
    // The second lock on the child's record is the confirmation, after its task row.
    w.durable.hook((k) => k === `${childKey}:durable`, async () => {
      await takeover(w, b!);
      leftByB = await bytes(w.durable, `${childKey}:durable`);
    }, 1);

    expect(await outcome(a.runtime.send(a.session(), 'from A'))).toBe('session_lock_lost');
    expect(leftByB).toContain('child_provisional');
    // What the confirmation writes (the provisional marks) is as B left it.
    // The child's own later settle is the child run's write, under its own
    // lease, so the record is compared on the marks alone.
    const marks = (text: string) => { const stored = JSON.parse(text) as JsonObject; return JSON.stringify([stored.child_provisional, stored.child_confirmed_refs ?? null]); };
    expect(marks(await bytes(w.durable, `${childKey}:durable`))).toBe(marks(leftByB));
  });

  it('undoChildStart: a parent that lost its lease does not undo the start; its records stay provisional', async () => {
    let b: Worker | null = null;
    const w = rig(async (_name, request) => isParent(request)
      ? (JSON.stringify(request).includes('"d1"') ? { text: 'parent done', finishReason: 'stop' } : delegate)
      : { text: 'child done', finishReason: 'stop' });
    const a = w.make('A');
    b = w.make('B');
    const childKey = a.session(CHILD_SCOPE).key();
    // The child's lease cannot be taken: its start fails before its task row and is undone.
    w.ephemeral.hook((k) => k === `${childKey}:lease-lock`, async () => { throw new Error('lease store down'); });
    let leftByB = '';
    w.durable.hook((k) => k === `${childKey}:durable`, async () => {
      await takeover(w, b!);
      leftByB = await bytes(w.durable, `${childKey}:durable`);
    }, 1);

    expect(await outcome(a.runtime.send(a.session(), 'from A'))).toBe('session_lock_lost');
    expect(leftByB).toContain('child_provisional');
    expect(await bytes(w.durable, `${childKey}:durable`)).toBe(leftByB);
    expect(types(a, childKey)).not.toContain('run.started');
  });

  it('undoChildStart: the refusal is session_lock_lost and keeps the child\'s own start failure as its cause', async () => {
    let b: Worker | null = null;
    const w = rig(async (_name, request) => isParent(request)
      ? (JSON.stringify(request).includes('"d1"') ? { text: 'parent done', finishReason: 'stop' } : delegate)
      : { text: 'child done', finishReason: 'stop' });
    const a = w.make('A');
    b = w.make('B');
    const childKey = a.session(CHILD_SCOPE).key();
    const startFailure = new Error('lease store down');
    w.ephemeral.hook((k) => k === `${childKey}:lease-lock`, async () => { throw startFailure; });
    w.durable.hook((k) => k === `${childKey}:durable`, async () => { await takeover(w, b!); }, 1);

    const thrown = await a.runtime.send(a.session(), 'from A').then(() => null, (error: unknown) => error);
    expect(codeOf(thrown)).toBe('session_lock_lost');
    expect((thrown as { cause?: unknown }).cause).toBe(startFailure);
  });
});

describe('budget: refunds are fenced by the spending run\'s lease, debits are not', () => {
  const twoStep = () => async (_name: string, request: LlmRequest): Promise<LlmResponse> => isParent(request)
    ? (JSON.stringify(request).includes('"d1"') ? { text: 'parent done', finishReason: 'stop' } : delegate)
    : { text: 'child done', finishReason: 'stop' };

  it('a stale run-tree settle after a takeover leaves the tree ledger bytes unchanged', async () => {
    let b: Worker | null = null;
    let armed = false;
    let treeKey = '', leftByB = '';
    const w = rig(async (name, request) => {
      if (name === 'A' && !armed && isParent(request) && JSON.stringify(request).includes('"d1"')) {
        armed = true;
        // The parent's last step: its next tree-ledger write is the settle at its end.
        w.durable.hook(isTreeKey, async (key) => {
          await takeover(w, b!);
          treeKey = key;
          leftByB = await bytes(w.durable, key);
        });
      }
      return twoStep()(name, request);
    });
    const a = w.make('A');
    b = w.make('B');

    await outcome(a.runtime.send(a.session(), 'from A'));
    expect(treeKey).not.toBe('');
    expect(leftByB).toContain('holds');
    expect(await bytes(w.durable, treeKey)).toBe(leftByB);
  });

  it('a stale debit after a takeover still lands', async () => {
    let b: Worker | null = null;
    const w = rig(twoStep());
    const a = w.make('A');
    b = w.make('B');
    let treeKey = '';
    let tree: JsonObject | null = null;
    w.durable.hook(isTreeKey, async (key) => { treeKey = key; await takeover(w, b!); });
    // Read right after the debit, before anything after it could settle it.
    w.durable.hook((k) => k === `${a.session(CHILD_SCOPE).key()}:durable`, async () => { tree = await w.durable.get(treeKey); });
    await outcome(a.runtime.send(a.session(), 'from A'));
    const aRun = (a.events.find((event) => event.type === 'run.started') as { runId: string }).runId;
    expect(treeKey).toBe(`${a.session().key()}:run-tree:${aRun}`);
    expect(tree).not.toBeNull();
    expect(Object.keys(((tree as JsonObject | null)?.holds ?? {}) as JsonObject)).toContain(aRun);
  });

  it('a stale delegation settle after a takeover leaves the child\'s step count bytes unchanged', async () => {
    const w = rig(twoStep());
    const a = w.make('A');
    const b = w.make('B');
    await a.runtime.send(a.session(), 'start the child');
    const childKey = a.session(CHILD_SCOPE).key();
    let leftByB = '';
    // A turn on the child the runner did not start claims (a debit) and settles (a refund) at its end.
    w.durable.hook((k) => k === `${childKey}:durable`, async () => {
      w.clock.now += TTL + 5;
      const other = b.session(CHILD_SCOPE);
      await other.takeRunLease('run_b', TTL, w.clock.now, false);
      await w.durable.withLock(`${childKey}:durable`, async () => {
        await w.durable.put(`${childKey}:durable`, { ...((await w.durable.get(`${childKey}:durable`)) ?? {}), written_by: 'B' });
      });
      leftByB = await bytes(w.durable, `${childKey}:durable`);
    }, 1);

    const response = await a.runtime.send(a.session(CHILD_SCOPE), 'more');
    expect(response.text).toBe('child done');
    expect(leftByB).toContain('written_by');
    expect(await bytes(w.durable, `${childKey}:durable`)).toBe(leftByB);
  });
});

describe('the model\'s task tool', () => {
  it('a run that lost its lease closes no task, is refused, and announces no end', async () => {
    let b: Worker | null = null;
    const w = rig(async (name) => name === 'A'
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 't1', name: 'complete_task', arguments: { outcome: 'done' } }] }
      : { text: 'B done', finishReason: 'stop' });
    const a = w.make('A');
    b = w.make('B');
    const source = a.session().tasks();
    await source.add('do it');
    const task = (await source.claim('w-1'))!;
    const key = `${a.session().key()}:tasks`;
    let leftByB = '';
    w.durable.hook((k) => k === key, async () => {
      await takeover(w, b!);
      leftByB = await bytes(w.durable, key);
    });
    toolsOf(a).registerFactory('complete_task', agentCompletionTool({ source: a.session().tasks(), task, worker: 'w-1', authorizer: w.authorizer() }));

    expect(await outcome(a.runtime.send(a.session(), 'from A'))).toBe('session_lock_lost');
    expect(leftByB).toContain('claimed');
    expect(await bytes(w.durable, key)).toBe(leftByB);
    expect(types(a)).not.toContain('run.finished');
    expect(types(a)).not.toContain('run.failed');
  });

  it('control: with the lease held the task closes', async () => {
    let calls = 0;
    const w = rig(async () => (calls++ === 0
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 't1', name: 'complete_task', arguments: { outcome: 'done' } }] }
      : { text: 'closed', finishReason: 'stop' }));
    const a = w.make('A');
    const source = a.session().tasks();
    await source.add('do it');
    const task = (await source.claim('w-1'))!;
    toolsOf(a).registerFactory('complete_task', agentCompletionTool({ source, task, worker: 'w-1', authorizer: w.authorizer() }));
    await a.runtime.send(a.session(), 'from A');
    expect((await source.find(task.id()))?.state()).toBe('done');
  });
});

describe('the model\'s task tool, against a task source of the host\'s own', () => {
  /** A source of the host's own kind, over the session's task store; `beforeRelease` runs once, after the tool's own read of the task. */
  function own(store: StoreTaskSource, seen: { released: number }, afterFind?: () => Promise<void>): AgentTaskSource {
    let once = afterFind;
    return {
      claim: (worker: string, leaseSeconds?: number) => store.claim(worker, leaseSeconds),
      find: async (id: string) => {
        const found = await store.find(id);
        const run = once;
        once = undefined;
        if (run !== undefined) await run();
        return found;
      },
      release: async (task: AgentTask, worker: string, outcome: TaskOutcome) => { seen.released += 1; await store.release(task, worker, outcome); },
    } as unknown as AgentTaskSource;
  }

  it('a run that lost its lease after the tool read the task never calls the source\'s release: the task stays claimed', async () => {
    const w = rig(async (name) => name === 'A'
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 't1', name: 'complete_task', arguments: { outcome: 'done' } }] }
      : { text: 'B done', finishReason: 'stop' });
    const a = w.make('A');
    const b = w.make('B');
    const store = a.session().tasks();
    await store.add('do it');
    const task = (await store.claim('w-1'))!;
    const seen = { released: 0 };
    toolsOf(a).registerFactory('complete_task', agentCompletionTool({ source: own(store, seen, () => takeover(w, b)), task, worker: 'w-1', authorizer: w.authorizer() }));

    expect(await outcome(a.runtime.send(a.session(), 'from A'))).toBe('session_lock_lost');
    expect(seen.released).toBe(0);
    expect((await store.find(task.id()))?.state()).toBe('claimed');
  });

  it('a subagent child whose parent\'s lease was retaken after the tool read the task, its own lease still held, never calls the source\'s release: the task stays claimed', async () => {
    let parentCalls = 0;
    const w = rig(async (name, request) => {
      if (name === 'B') return { text: 'B done', finishReason: 'stop' };
      if (isParent(request)) return parentCalls++ === 0 ? delegate : { text: 'parent done', finishReason: 'stop' };
      return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 't1', name: 'complete_task', arguments: { outcome: 'done' } }] };
    }, ['complete_task']);
    const a = w.make('A');
    const store = a.session().tasks();
    await store.add('do it');
    const task = (await store.claim('w-1'))!;
    const seen = { released: 0 };
    // Another worker retakes the PARENT's lease, as a takeover does (under
    // its lease lock); the clock does not move, so the child's own lease holds.
    const parentLease = `${a.session().key()}:lease`;
    const retake = async (): Promise<void> => {
      await w.ephemeral.withLock(`${parentLease}-lock`, async () => {
        await w.ephemeral.put(parentLease, { token: 'b'.repeat(32), until: w.clock.now + TTL, runs: { run_b: w.clock.now + TTL } });
      });
    };
    toolsOf(a).registerFactory('complete_task', agentCompletionTool({ source: own(store, seen, retake), task, worker: 'w-1', authorizer: w.authorizer() }));

    expect(await outcome(a.runtime.send(a.session(), 'from A'))).toBe('session_lock_lost');
    expect(seen.released).toBe(0);
    expect((await store.find(task.id()))?.state()).toBe('claimed');
  });

  it('the source\'s release runs under the run\'s lease lock: a retake started inside it waits until it has returned', async () => {
    let calls = 0;
    const w = rig(async () => (calls++ === 0
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 't1', name: 'complete_task', arguments: { outcome: 'done' } }] }
      : { text: 'after', finishReason: 'stop' }));
    const a = w.make('A');
    const store = a.session().tasks();
    await store.add('do it');
    const task = (await store.claim('w-1'))!;
    const leaseKey = `${a.session().key()}:lease`;
    let retaken = false;
    let retakenDuringRelease: boolean | null = null;
    let retaking: Promise<void> | null = null;
    const source = {
      claim: (worker: string, leaseSeconds?: number) => store.claim(worker, leaseSeconds),
      find: (id: string) => store.find(id),
      release: async (t: AgentTask, worker: string, outcome: TaskOutcome) => {
        // Another worker starts a retake of this run's lease, as a takeover
        // does (under the lease lock), while the release is in flight.
        retaking = w.ephemeral.withLock(`${leaseKey}-lock`, async () => {
          await w.ephemeral.put(leaseKey, { token: 'b'.repeat(32), until: w.clock.now + TTL, runs: { run_b: w.clock.now + TTL } });
        }).then(() => { retaken = true; });
        await new Promise((resolve) => setTimeout(resolve, 50));
        retakenDuringRelease = retaken;
        await store.release(t, worker, outcome);
      },
    } as unknown as AgentTaskSource;
    toolsOf(a).registerFactory('complete_task', agentCompletionTool({ source, task, worker: 'w-1', authorizer: w.authorizer() }));

    await outcome(a.runtime.send(a.session(), 'from A'));
    await retaking;
    expect(retakenDuringRelease).toBe(false);
    expect(retaken).toBe(true);
    expect((await store.find(task.id()))?.state()).toBe('done');
  });

  it('a subagent child\'s release of a host source runs under its parent\'s lease lock too: a retake of the parent started inside it waits until it has returned', async () => {
    let parentCalls = 0;
    const w = rig(async (name, request) => {
      if (isParent(request)) return parentCalls++ === 0 ? delegate : { text: 'parent done', finishReason: 'stop' };
      return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 't1', name: 'complete_task', arguments: { outcome: 'done' } }] };
    }, ['complete_task']);
    const a = w.make('A');
    const store = a.session().tasks();
    await store.add('do it');
    const task = (await store.claim('w-1'))!;
    const parentLease = `${a.session().key()}:lease`;
    let retaken = false;
    let retakenDuringRelease: boolean | null = null;
    let retaking: Promise<void> | null = null;
    const source = {
      claim: (worker: string, leaseSeconds?: number) => store.claim(worker, leaseSeconds),
      find: (id: string) => store.find(id),
      release: async (t: AgentTask, worker: string, outcome: TaskOutcome) => {
        // Another worker starts a retake of the PARENT's lease, as a takeover
        // does (under its lease lock), while the child's release is in flight.
        retaking = w.ephemeral.withLock(`${parentLease}-lock`, async () => {
          await w.ephemeral.put(parentLease, { token: 'b'.repeat(32), until: w.clock.now + TTL, runs: { run_b: w.clock.now + TTL } });
        }).then(() => { retaken = true; });
        await new Promise((resolve) => setTimeout(resolve, 50));
        retakenDuringRelease = retaken;
        await store.release(t, worker, outcome);
      },
    } as unknown as AgentTaskSource;
    toolsOf(a).registerFactory('complete_task', agentCompletionTool({ source, task, worker: 'w-1', authorizer: w.authorizer() }));

    await outcome(a.runtime.send(a.session(), 'from A'));
    await retaking;
    expect(retakenDuringRelease).toBe(false);
    expect(retaken).toBe(true);
    expect((await store.find(task.id()))?.state()).toBe('done');
  });

  it('control: with the lease held the source\'s release closes the task once', async () => {
    let calls = 0;
    const w = rig(async () => (calls++ === 0
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 't1', name: 'complete_task', arguments: { outcome: 'done' } }] }
      : { text: 'closed', finishReason: 'stop' }));
    const a = w.make('A');
    const store = a.session().tasks();
    await store.add('do it');
    const task = (await store.claim('w-1'))!;
    const seen = { released: 0 };
    toolsOf(a).registerFactory('complete_task', agentCompletionTool({ source: own(store, seen), task, worker: 'w-1', authorizer: w.authorizer() }));
    await a.runtime.send(a.session(), 'from A');
    expect(seen.released).toBe(1);
    expect((await store.find(task.id()))?.state()).toBe('done');
  });

  it('a subclass of the store source that overrides release() is asked, and its refusal closes nothing', async () => {
    let calls = 0;
    const w = rig(async () => (calls++ === 0
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 't1', name: 'complete_task', arguments: { outcome: 'done' } }] }
      : { text: 'after', finishReason: 'stop' }));
    const a = w.make('A');
    const base = a.session().tasks();
    await base.add('do it');
    const task = (await base.claim('w-1'))!;
    let asked = 0;
    class Audited extends StoreTaskSource {
      override async release(): Promise<void> { asked += 1; throw new Error('The host refuses this release.'); }
    }
    const audited = Object.setPrototypeOf(base, Audited.prototype) as StoreTaskSource;
    toolsOf(a).registerFactory('complete_task', agentCompletionTool({ source: audited, task, worker: 'w-1', authorizer: w.authorizer() }));
    await outcome(a.runtime.send(a.session(), 'from A'));
    expect(asked).toBe(1);
    expect((await base.find(task.id()))?.state()).toBe('claimed');
  });
});

describe('the model\'s task tool, against a task store of the host\'s own', () => {
  const complete: LlmResponse = { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 't1', name: 'complete_task', arguments: { outcome: 'done' } }] };

  /** A durable store with only the required methods. */
  const bare = (inner: Store): SessionStore => ({
    durability: () => 'durable',
    get: (key) => inner.get(key),
    put: (key, payload, ttl) => inner.put(key, payload, ttl),
    forget: (key) => inner.forget(key),
    withLock: (key, callback, ttl, wait) => inner.withLock(key, callback, ttl, wait),
  });

  for (const kind of ['plain', 'minimal'] as const) {
    it(`a task store of the host's own (${kind}): a task is closed only while the run holds its lease, and a retake waits for the close`, async () => {
      vi.spyOn(console, 'warn').mockImplementation(() => {});
      let calls = 0;
      const w = rig(async () => (calls++ === 0 ? complete : { text: 'after', finishReason: 'stop' }));
      const a = w.make('A');
      const inner = new Store('durable');
      const source = new StoreTaskSource(kind === 'plain' ? inner : bare(inner), 'host:tasks');
      await source.add('do it');
      const task = (await source.claim('w-1'))!;
      const leaseKey = `${a.session().key()}:lease`;
      let retaken = false;
      let retaking: Promise<void> | null = null;
      let retakenBeforeClose: boolean | null = null;
      inner.beforePut.push({ match: (k) => k === 'host:tasks', skip: 0, run: async () => {
        // Another worker retakes this run's lease, as a takeover does.
        const contended = new Promise<void>((resolve) => { w.ephemeral.onContended = (k) => { if (k === `${leaseKey}-lock`) resolve(); }; });
        retaking = w.ephemeral.withLock(`${leaseKey}-lock`, async () => {
          await w.ephemeral.put(leaseKey, { token: 'b'.repeat(32), until: w.clock.now + TTL, runs: { run_b: w.clock.now + TTL } });
        }).then(() => { retaken = true; });
        await Promise.race([retaking, contended]);
        retakenBeforeClose = retaken;
      } });
      toolsOf(a).registerFactory('complete_task', agentCompletionTool({ source, task, worker: 'w-1', authorizer: w.authorizer() }));

      await outcome(a.runtime.send(a.session(), 'from A'));
      await retaking;
      w.ephemeral.onContended = null;
      expect(retakenBeforeClose).toBe(false);
      expect(retaken).toBe(true);
      expect((await source.find(task.id()))?.state()).toBe('done');
    });
  }

  it('a sibling run that needs the lease while a host source\'s release outlasts the lock wait is refused session_locked within that wait, and the release still lands', async () => {
    let calls = 0;
    const w = rig(async (name) => (name === 'B' ? { text: 'B done', finishReason: 'stop' } : calls++ === 0 ? complete : { text: 'after', finishReason: 'stop' }));
    const a = w.make('A');
    const b = w.make('B');
    const store = a.session().tasks();
    await store.add('do it');
    const task = (await store.claim('w-1'))!;
    let sibling = '';
    let waited = -1;
    const source = {
      claim: (worker: string, leaseSeconds?: number) => store.claim(worker, leaseSeconds),
      find: (id: string) => store.find(id),
      release: async (t: AgentTask, worker: string, ended: TaskOutcome) => {
        // A second run on the same session starts while the release is in flight.
        const started = Date.now();
        sibling = await outcome(b.runtime.send(b.session(), 'from B'));
        waited = Date.now() - started;
        await store.release(t, worker, ended);
      },
    } as unknown as AgentTaskSource;
    toolsOf(a).registerFactory('complete_task', agentCompletionTool({ source, task, worker: 'w-1', authorizer: w.authorizer() }));

    expect(await outcome(a.runtime.send(a.session(), 'from A'))).toBe('ok');
    expect(sibling).toBe('session_locked');
    expect(waited).toBeGreaterThanOrEqual(4000);
    expect(waited).toBeLessThan(10_000);
    expect((await store.find(task.id()))?.state()).toBe('done');
  }, 30_000);
});

describe('Session.forget() against a run\'s fenced state write', () => {
  it('a host forget that lands while a run is writing its state is not undone by that write', async () => {
    const w = rig(async () => ({ text: 'done', finishReason: 'stop' }));
    const a = w.make('A');
    const host = a.session();
    await host.usingModel('m-host');
    const key = `${host.key()}:ephemeral`;
    let forgotten: Promise<unknown> | null = null;
    // Inside the run's first state write (its state already read, under the
    // state key's lock): the host drops the ephemeral half.
    w.ephemeral.beforeConditioned.push({ match: (k) => k === key, skip: 0, run: async () => {
      forgotten = a.session().forget();
      await new Promise((resolve) => setTimeout(resolve, 30));
    } });

    await a.runtime.send(a.session(), 'from A');
    await forgotten;
    // The forget wins: the model the host set before it is gone for good.
    expect((await w.ephemeral.get(key))?.model).toBeUndefined();
  });
});

/** The tool registry a worker's runtime was built with. */
function toolsOf(worker: Worker): ToolRegistry {
  return registries.get(worker.runtime)!;
}

const registries = new WeakMap<AgentRuntime, ToolRegistry>();
