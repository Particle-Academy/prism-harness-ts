import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PlanBudget,
  Plans,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolRegistry,
  recordApproval,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type Session,
} from '../src/index.js';

// One probe for each of a run's own writes not pinned elsewhere: each fails
// if that one write is made without the run's lease. A child start's put-back,
// confirmation mode and undo (its step settle and its mode), the refunds of a
// start's holds (run tree and plan), a plan step turn's settle, the plan
// context's refusal, the renewal before an approved call, and a plan tool's
// refusal returned as its result. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const TTL = 60;

type LockHook = (key: string) => Promise<boolean>;

/** A memory store whose withLock first offers the key to each hook; a hook that returns true is used up. */
class Store extends MemorySessionStore {
  readonly hooks: LockHook[] = [];
  readonly written = new Set<string>();
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async put(key: string, payload: JsonObject, ttlSeconds: number | null = null): Promise<void> {
    this.written.add(key);
    await super.put(key, payload, ttlSeconds);
  }
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds = 10, waitSeconds = 5): Promise<T> {
    for (const hook of [...this.hooks]) {
      if (await hook(key)) this.hooks.splice(this.hooks.indexOf(hook), 1);
    }
    return super.withLock(key, callback, ttlSeconds, waitSeconds);
  }
}

const codeOf = (error: unknown): string | undefined => (error as { code?: string } | null)?.code;
const settle = (promise: Promise<unknown>): Promise<string> => promise.then(() => 'ok', (error: unknown) => codeOf(error) ?? String(error));
const bytes = async (store: MemorySessionStore, key: string): Promise<string> => JSON.stringify(await store.get(key));

/** Another worker takes `sessionKey`'s lease: a new token and its own entry, under the lease lock. */
async function retake(stores: MemorySessionStore[], sessionKey: string, now: number): Promise<void> {
  const key = `${sessionKey}:lease`;
  for (const store of stores) {
    if ((await store.get(key)) === null) continue;
    await store.withLock(`${key}-lock`, async () => {
      await store.put(key, { token: 'b'.repeat(32), until: now + 600, runs: { run_b: now + 600 } });
    });
  }
}

function nested(script?: (request: LlmRequest, parentCalls: number) => LlmResponse, ask = false) {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  const modes = new ModeRegistry({
    default: 'chat',
    modes: {
      chat: { system_prompt: 'Parent.', tools: ask ? ['research', 'ask'] : ['research'], requires_approval: ask ? ['ask'] : [], max_steps: 8, subagents: { research: { mode: 'research' } } } as ModeConfig,
      research: { system_prompt: 'Child.', tools: [], max_steps: 4 } as ModeConfig,
    },
  });
  const tools = new ToolRegistry().register({ name: 'ask', handle: () => 'asked' });
  let parentCalls = 0;
  let childRequests = 0;
  const runtime: AgentRuntime = new AgentRuntime({
    clock: () => clock.now,
    config: { lock_ttl: TTL, lock_wait: 0 },
    modes,
    tools,
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      if (JSON.stringify(request).includes('Child.')) {
        childRequests += 1;
        return { text: 'child done', finishReason: 'stop' };
      }
      parentCalls += 1;
      if (script !== undefined) return script(request, parentCalls);
      return JSON.stringify(request).includes('"d1"')
        ? { text: 'parent done', finishReason: 'stop' }
        : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'd1', name: 'research', arguments: { task: 'dig' } }] };
    },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const session = (scope = 'chat') => harness.for({ type: 'User', id: 1 }).session(scope);
  tools.register(new SubagentRunner(harness, runtime).tool(modes.resolve('chat').subagents.research!, session(), RunContext.root('host', new RunBudget(100)), 'host_run'));
  const parentKey = session().key();
  const childKey = session('chat::sub::research').key();
  return {
    clock, ephemeral, durable, runtime, session, parentKey, childKey,
    retakeParent: () => retake([ephemeral, durable], parentKey, clock.now),
    childRequests: () => childRequests,
    /** The child's lease cannot be taken: its start fails before its task row and is undone. */
    failChildStart: () => { ephemeral.hooks.push(async (key) => { if (key === `${childKey}:lease-lock`) throw new Error('lease store down'); return false; }); },
    treeKeys: () => [...durable.written].filter((key) => key.includes(':run-tree:') && !key.endsWith(':cancelled')),
  };
}

const childState = async (w: ReturnType<typeof nested>): Promise<JsonObject> => (await w.ephemeral.get(`${w.childKey}:ephemeral`)) ?? {};
const childRecord = async (w: ReturnType<typeof nested>): Promise<JsonObject | null> => w.durable.get(`${w.childKey}:durable`);

describe("a child start's writes, made by the parent run", () => {
  it("rememberChildStart's put-back: a parent that lost its lease as the mode is written leaves the start's records provisional", async () => {
    const w = nested();
    let retaken = false;
    w.ephemeral.hooks.push(async (key) => {
      if (key !== `${w.childKey}:ephemeral` || !JSON.stringify(await childRecord(w)).includes('child_provisional')) return false;
      retaken = true;
      await w.retakeParent();
      return true;
    });

    expect(await settle(w.runtime.send(w.session(), 'go'))).toBe('session_lock_lost');
    expect(retaken).toBe(true);
    // The put-back was refused too: the records stay as the start wrote them, provisional.
    expect(JSON.stringify(await childRecord(w))).toContain('child_provisional');
    expect((await childState(w)).mode).toBeUndefined();
    expect(w.childRequests()).toBe(0);
  });

  it("confirmChildStart's mode: a parent that lost its lease after confirming the records leaves the mode provisional", async () => {
    const w = nested();
    let retaken = false;
    w.ephemeral.hooks.push(async (key) => {
      if (key !== `${w.childKey}:ephemeral`) return false;
      const record = await childRecord(w);
      if (record === null || Object.hasOwn(record, 'child_provisional') || (await childState(w)).mode_provisional === undefined) return false;
      retaken = true;
      await w.retakeParent();
      return true;
    });

    expect(await settle(w.runtime.send(w.session(), 'go'))).toBe('session_lock_lost');
    expect(retaken).toBe(true);
    expect((await childState(w)).mode_provisional).toBeDefined();
  });

  it("undoChildStart's step settle: a parent that lost its lease leaves the start's hold on the child's count", async () => {
    const w = nested();
    w.failChildStart();
    let steps = '';
    let seen = 0;
    w.durable.hooks.push(async (key) => {
      if (key !== `${w.childKey}:durable`) return false;
      seen += 1;
      if (seen < 2) return false;
      // The undo's lock: another worker changed the records meanwhile, so
      // the undo settles the start's hold instead of restoring; the parent's
      // lease is retaken.
      const stored = (await childRecord(w))!;
      await w.durable.put(`${w.childKey}:durable`, { ...stored, child_depth: 7 });
      steps = JSON.stringify(stored.child_steps);
      await w.retakeParent();
      return true;
    });

    expect(await settle(w.runtime.send(w.session(), 'go'))).toBe('session_lock_lost');
    expect(steps).toContain('holds');
    expect(steps).not.toBe(JSON.stringify({ steps: 0, holds: {}, charged: {} }));
    expect(JSON.stringify((await childRecord(w))?.child_steps)).toBe(steps);
  });

  it("undoChildStart's mode: a parent that lost its lease after restoring the records leaves the start's mode", async () => {
    const w = nested();
    w.failChildStart();
    let retaken = false;
    w.ephemeral.hooks.push(async (key) => {
      if (key !== `${w.childKey}:ephemeral` || (await childRecord(w)) !== null || (await childState(w)).mode_provisional === undefined) return false;
      retaken = true;
      await w.retakeParent();
      return true;
    });

    expect(await settle(w.runtime.send(w.session(), 'go'))).toBe('session_lock_lost');
    expect(retaken).toBe(true);
    expect((await childState(w)).mode).toBe('research');
    expect((await childState(w)).mode_provisional).toBeDefined();
  });
});

describe("the refunds of a failed start's holds, fenced by the parent's lease", () => {
  it('a run-tree record the start opened is not removed by a parent that lost its lease', async () => {
    const w = nested();
    w.failChildStart();
    let seen = 0;
    const left = new Map<string, string>();
    w.durable.hooks.push(async (key) => {
      if (key !== `${w.childKey}:durable`) return false;
      seen += 1;
      if (seen < 2) return false;
      await w.retakeParent();
      for (const tree of w.treeKeys()) left.set(tree, await bytes(w.durable, tree));
      return true;
    });

    expect(await settle(w.runtime.send(w.session(), 'go'))).toBe('session_lock_lost');
    expect(left.size).toBe(1);
    for (const [tree, stored] of left) {
      expect(stored).not.toBe('null');
      expect(await bytes(w.durable, tree)).toBe(stored);
    }
  });

  it("a run-tree hold on a record that was already open is not settled by a parent that lost its lease", async () => {
    const w = nested();
    w.failChildStart();
    // Another run of the same tree opened its record just before this
    // start holds on it, so the start's release settles its hold.
    w.durable.hooks.push(async (key) => {
      if (!key.includes(':run-tree:') || key.includes(':cancelled')) return false;
      const run = key.slice(key.indexOf(':run-tree:') + ':run-tree:'.length);
      await w.durable.put(key, PlanBudget.open(run, { mode: 'shared', max_steps: 100, max_cost_micros: null }) as unknown as JsonObject);
      return true;
    });
    const left = new Map<string, string>();
    let seen = 0;
    w.durable.hooks.push(async (key) => {
      if (key !== `${w.childKey}:durable`) return false;
      seen += 1;
      if (seen < 2) return false;
      await w.retakeParent();
      for (const tree of w.treeKeys()) left.set(tree, await bytes(w.durable, tree));
      return true;
    });

    expect(await settle(w.runtime.send(w.session(), 'go'))).toBe('session_lock_lost');

    expect(w.childRequests()).toBe(0);
    expect(left.size).toBe(1);
    for (const [tree, stored] of left) {
      expect(Object.keys((JSON.parse(stored) as { holds: JsonObject }).holds)).toHaveLength(1);
      expect(await bytes(w.durable, tree)).toBe(stored);
    }
  });
});

describe('the approved call of a resumed step', () => {
  it('renews the lease before it starts: a call whose start waits 30 s, 40 s into the resumed turn, still runs', async () => {
    const clock = { now: 1_800_000_000 };
    const ephemeral = new Store('volatile');
    const durable = new Store('durable');
    const ran: string[] = [];
    let calls = 0;
    const runtime = new AgentRuntime({
      clock: () => clock.now,
      config: { lock_ttl: TTL, lock_wait: 0 },
      modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['slow'], requires_approval: ['slow'], max_steps: 6 } } }),
      tools: new ToolRegistry().register({ name: 'slow', handle: async () => { ran.push('slow'); return 'slow done'; } }),
      client: async () => {
        calls += 1;
        return calls === 1
          ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 's1', name: 'slow', arguments: { n: 1 } }] }
          : { text: 'done', finishReason: 'stop' };
      },
    } as ConstructorParameters<typeof AgentRuntime>[0]);
    const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
      .for({ type: 'User', id: 1 }).session('approved');
    const key = session().key();

    const parked = await runtime.send(session(), 'go');
    await recordApproval(session(), parked.pendingApprovals[0]!.id, true);
    // The resumed turn: 40 s pass as it writes its run state, after its
    // lease was taken; the call's start then waits 30 s for the thread.
    let began = false;
    ephemeral.hooks.push(async (lock) => { if (lock !== `${key}:ephemeral`) return false; clock.now += 40; began = true; return true; });
    durable.hooks.push(async (lock) => { if (!began || lock !== `${key}:thread`) return false; clock.now += 30; return true; });
    const resumed = await runtime.send(session(), '');

    expect(ran).toEqual(['slow']);
    expect(resumed.text).toBe('done');
  });
});

describe('plan writes', () => {
  const draft = (): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'p1', name: 'plan_draft', arguments: { goal: 'Plan the trip', steps: [{ title: 'Step 1', instruction: 'Do it.', owner: 'agent' }, { title: 'Step 2', instruction: 'Do more.', owner: 'agent' }] } }] });

  function planRig() {
    const clock = { now: 1_800_000_000 };
    const ephemeral = new Store('volatile');
    const durable = new Store('durable');
    const queue: LlmResponse[] = [];
    let requests = 0;
    const modes = new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'Plan.', tools: [], plans: true, max_steps: 6 } as ModeConfig } });
    const events: HarnessEvent[] = [];
    const bus = new HarnessEvents();
    bus.listen((event) => { events.push(event); });
    const plans = new Plans({ modes, config: { enabled: true }, events: bus });
    const runtime = new AgentRuntime({
      clock: () => clock.now,
      config: { lock_ttl: 5, lock_wait: 0 },
      events: bus,
      modes,
      tools: new ToolRegistry(),
      client: async () => { requests += 1; return queue.shift() ?? { text: 'done', finishReason: 'stop' }; },
    } as ConstructorParameters<typeof AgentRuntime>[0]);
    const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime, plans });
    const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat');
    const takeover = async (): Promise<void> => {
      clock.now += 10;
      const other = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, plans: new Plans({ modes, config: { enabled: true } }) });
      await other.for({ type: 'User', id: 1 }).session('chat').takeRunLease('run_b', 5, clock.now, false, () => clock.now);
    };
    return { clock, ephemeral, durable, queue, runtime, session, key: `${session().key()}:plan`, takeover, requests: () => requests };
  }

  it('the plan context at the start of a turn: the refusal is the lease loss, never reported as a plan failure, and no model request is made', async () => {
    const w = planRig();
    w.queue.push(draft());
    await w.runtime.send(w.session(), 'Plan the trip');
    const before = w.requests();
    w.durable.hooks.push(async (key) => { if (key !== w.key) return false; await w.takeover(); return true; });
    const warnings: string[] = [];
    vi.spyOn(process, 'emitWarning').mockImplementation(((warning: string | Error) => { warnings.push(String(warning)); }) as typeof process.emitWarning);

    expect(await settle(w.runtime.send(w.session(), 'Something else'))).toBe('session_lock_lost');
    expect(w.requests()).toBe(before);
    expect(warnings.filter((warning) => warning.includes('A plan update failed'))).toEqual([]);
  });

  it("a plan tool's refusal is the call's result: the step stream carries it for that call", async () => {
    const w = planRig();
    w.queue.push(draft());
    const first = await w.runtime.send(w.session(), 'Plan the trip');
    await recordApproval(w.session(), first.pendingApprovals[0]!.id, true);
    // The approved plan_draft call runs on resume; its activation write meets a lost lease.
    w.durable.hooks.push(async (key) => { if (key !== w.key) return false; await w.takeover(); return true; });
    const steps: unknown[] = [];

    const outcome = await settle((async () => { for await (const step of w.runtime.streamSteps(w.session(), '')) steps.push(step); })());

    expect(outcome).toBe('session_lock_lost');
    const results = steps.filter((step) => JSON.stringify(step).includes('"tool_result"') && JSON.stringify(step).includes('p1'));
    expect(results).toHaveLength(1);
    expect(JSON.stringify(results[0])).toContain('session_lock_lost');
  });
});

describe('plan budget refunds, fenced by the spending run\'s lease', () => {
  function sharedRig() {
    const ephemeral = new Store('volatile');
    const durable = new Store('durable');
    const queue: LlmResponse[] = [];
    let call = 0;
    const holder: { onLookup: (() => Promise<void>) | null; onResponse: ((left: number) => Promise<void>) | null } = { onLookup: null, onResponse: null };
    const modes = new ModeRegistry({
      default: 'chat',
      modes: {
        chat: { system_prompt: 'You plan.', tools: ['lookup', 'research'], plans: true, subagents: { research: { mode: 'research', max_steps: 8 } } } as ModeConfig,
        research: { system_prompt: 'You research.', tools: [], max_steps: 8 } as ModeConfig,
      },
    });
    const tools = new ToolRegistry().register({ name: 'lookup', handle: async () => { await holder.onLookup?.(); return 'Found'; } });
    const plans = new Plans({ modes, config: { enabled: true, budget: { mode: 'shared', max_steps: 20 } } });
    const runtime = new AgentRuntime({
      modes,
      tools,
      client: async () => {
        await holder.onResponse?.(queue.length);
        const next = queue.shift();
        if (next === undefined) throw new Error('The scripted model has no response left.');
        return next;
      },
    });
    const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime, plans });
    const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat');
    tools.register(new SubagentRunner(harness, runtime).tool(modes.resolve('chat').subagents.research!, session(), RunContext.root('host', new RunBudget(100)), 'host_run'));
    const calls = (list: [string, JsonObject][]): void => {
      queue.push({ text: '', finishReason: 'tool_calls', toolCalls: list.map(([name, args]) => ({ id: `call_${++call}`, name, arguments: args })) });
    };
    const text = (value: string): void => { queue.push({ text: value, finishReason: 'stop' }); };
    const active = async (): Promise<void> => {
      calls([['plan_draft', { goal: 'Plan the trip', steps: [{ title: 'Step 1', instruction: 'Do it.', owner: 'agent' }] }]]);
      const pending = (await runtime.send(session(), 'Plan the trip')).pendingApprovals[0]!;
      text('Plan approved.');
      await recordApproval(session(), pending.id, true);
      await runtime.send(session(), '');
    };
    const key = session().key();
    const childKey = harness.for({ type: 'User', id: 1 }).session('chat::sub::research').key();
    return {
      ephemeral, durable, queue, runtime, session, calls, text, active, holder, key, childKey, budgetKey: `${key}:plan-budget`,
      retakeParent: () => retake([ephemeral, durable], key, Math.floor(Date.now() / 1000)),
    };
  }

  it("a plan step turn's settle: a run that lost its lease leaves the plan budget as it was", async () => {
    const r = sharedRig();
    await r.active();
    let left = '';
    // At the step turn's last response, the next write of the plan budget is
    // its settle as the turn ends; the lease is retaken right there.
    r.holder.onResponse = async (queued) => {
      if (queued !== 1) return;
      r.holder.onResponse = null;
      r.durable.hooks.push(async (key) => {
        if (key !== `${r.budgetKey}-lock` && key !== r.budgetKey) return false;
        await r.retakeParent();
        left = await bytes(r.durable, r.budgetKey);
        return true;
      });
    };
    r.calls([['plan_complete_step', { summary: 'done' }]]);
    r.text('Step done.');

    await settle((await r.session().plan()).advance());

    expect(left).toContain('holds');
    expect(await bytes(r.durable, r.budgetKey)).toBe(left);
  });

  it("a failed child start in a shared plan step: a parent that lost its lease leaves the plan budget as it was", async () => {
    const r = sharedRig();
    await r.active();
    let left = '';
    // The first start of the child runs; the second is charged to the plan
    // budget it was saved with, fails, and the parent's lease is retaken as
    // it is undone.
    r.holder.onResponse = async (queued) => {
      if (queued !== 2) return;
      r.holder.onResponse = null;
      for (const store of [r.ephemeral, r.durable]) {
        store.hooks.push(async (key) => { if (key === `${r.childKey}:lease-lock`) throw new Error('lease store down'); return false; });
      }
      let seen = 0;
      r.durable.hooks.push(async (key) => {
        if (key !== `${r.childKey}:durable`) return false;
        seen += 1;
        if (seen < 2) return false;
        await r.retakeParent();
        left = await bytes(r.durable, r.budgetKey);
        return true;
      });
    };
    r.calls([['research', { task: 'Find it.' }]]);
    r.text('Child answer.');
    r.calls([['research', { task: 'Find more.' }]]);
    r.text('Step done.');

    await settle((await r.session().plan()).advance());

    expect(left).toContain('holds');
    expect(await bytes(r.durable, r.budgetKey)).toBe(left);
  });
});
