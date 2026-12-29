import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordDecisions,
  type Durability, type JsonObject, type LlmRequest, type LlmResponse, type Session } from '../src/index.js';
import type { ChildRefs, ChildStart } from '../src/session.js';
import { recordingInRun } from '../src/thread.js';

// G-472 review BLOCK (R18 TS #118 at fff4947), from the independent review
// probes: F1 (a concurrent resume of the same parked run; the fence keyed by
// run AND lease token), F2 (run state written only while the lease holds),
// F5 (a child start's mode writes decided inside the write).
// Oracle: what the stores hold and what the fake client received. Offline.
const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });
const TTL = 5;

class ExpiringStore extends MemorySessionStore {
  #held = new Map<string, { until: number; token: number }>();
  #next = 0;
  writes: string[] = [];
  afterPut: ((key: string, payload: JsonObject) => Promise<void>) | null = null;
  beforePut: ((key: string, payload: JsonObject) => Promise<void>) | null = null;
  beforeLock: ((key: string) => Promise<void>) | null = null;
  onGet: ((key: string) => Promise<void>) | null = null;
  override async get(key: string): Promise<JsonObject | null> {
    const hook = this.onGet;
    if (hook !== null) await hook(key);
    return super.get(key);
  }
  constructor(private readonly clock: { now: number }, private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    this.writes.push(`put ${key}`);
    if (this.beforePut) await this.beforePut(key, payload);
    await super.put(key, payload, ttl);
    if (this.afterPut) await this.afterPut(key, payload);
  }
  override async forget(key: string): Promise<void> { this.writes.push(`forget ${key}`); return super.forget(key); }
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds = 10, waitSeconds = 5): Promise<T> {
    if (this.beforeLock) await this.beforeLock(key);
    const deadline = Date.now() + Math.min(waitSeconds, 2) * 1000;
    for (;;) {
      const current = this.#held.get(key);
      if (current === undefined || current.until <= this.clock.now) break;
      if (Date.now() >= deadline) throw Object.assign(new Error('locked (test driver)'), { code: 'session_locked' });
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    const token = ++this.#next;
    this.#held.set(key, { until: this.clock.now + ttlSeconds, token });
    try { return await callback(); } finally { if (this.#held.get(key)?.token === token) this.#held.delete(key); }
  }
}

function rig(gated: string[] = []) {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new ExpiringStore(clock, 'volatile');
  const durable = new ExpiringStore(clock, 'durable');
  const ran: string[] = [];
  const during = new Map<string, () => Promise<void>>();
  const make = (name: string) => {
    const queue: (LlmResponse | (() => Promise<LlmResponse>))[] = [];
    const requests: LlmRequest[] = [];
    const tool = (t: string) => ({ name: t, handle: async (args: JsonObject) => {
      ran.push(`${name}:${t}:${String(args.n)}`);
      const hook = during.get(`${t}:${String(args.n)}`); during.delete(`${t}:${String(args.n)}`);
      if (hook) await hook();
      return `${t}:${String(args.n)}`;
    } });
    const runtime = new AgentRuntime({
      clock: () => clock.now,
      config: { lock_ttl: TTL, lock_wait: 0 },
      modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['slow', 'quick'], max_steps: 8, requires_approval: gated } } }),
      tools: new ToolRegistry().register(tool('slow')).register(tool('quick')),
      client: async (request: LlmRequest) => {
        requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
        const next = queue.shift();
        if (typeof next === 'function') return next();
        return next ?? { text: `${name} done`, finishReason: 'stop' };
      },
    } as ConstructorParameters<typeof AgentRuntime>[0]);
    const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
      .for({ type: 'User', id: 1 }).session('probe') as unknown as Session;
    return { runtime, session, queue, requests };
  };
  return { a: make('A'), b: make('B'), clock, ephemeral, durable, ran, during };
}
const code = (p: Promise<unknown>): Promise<string> => p.then(() => 'ok', (e: unknown) => String((e as { code?: string }).code ?? (e as Error).message));
const rows = async (s: Session): Promise<JsonObject[]> => (await s.thread().messages()).map(({ message }) => message);
const outcomes = async (s: Session, id: string): Promise<string[]> => (await rows(s)).flatMap((r) => (r.type === 'tool_result' ? r.tool_results as JsonObject[] : [])).filter((e) => e.tool_call_id === id).map((e) => String(e.result));
async function drain<T>(gen: AsyncGenerator<unknown, T, undefined>): Promise<T> { for (;;) { const n = await gen.next(); if (n.done) return n.value; } }

describe('G-472 review F2: a run that lost its lease writes no run state', () => {
  it('L1: the lease is lost during the model call and the provider then fails: A writes no failure over B\'s run record', async () => {
    const w = rig();
    let bRun = '';
    w.a.queue.push(async () => {
      w.clock.now += 60;
      bRun = (await w.b.runtime.send(w.b.session(), 'from B')).runId;
      throw new Error('provider down (scripted)');
    });
    // The failed end A would write is refused for the lost lease, and that
    // refusal is what A's caller gets, as on the cancel path: a run that lost
    // its lease announces nothing and writes nothing (it was the provider's
    // error before the end write asserted the lease).
    expect(await code(w.a.runtime.send(w.a.session(), 'go'))).toBe('session_lock_lost');
    const run = await w.b.session().run();
    expect(run?.id).toBe(bRun);
    expect(run?.status).toBe('completed');
  });

  it('L2: the lease is taken over right after A\'s final row lands: A\'s completeRun writes nothing over B\'s run record', async () => {
    const w = rig();
    let bRun = '';
    let fired = false;
    w.durable.afterPut = async (key, payload) => {
      if (fired || !key.endsWith(':thread') || !JSON.stringify(payload).includes('A done')) return;
      fired = true;
      w.durable.afterPut = null;
      w.clock.now += 60;
      bRun = (await w.b.runtime.send(w.b.session(), 'from B')).runId;
    };
    await code(w.a.runtime.send(w.a.session(), 'go'));
    expect(fired).toBe(true);
    const run = await w.b.session().run();
    expect(run?.id).toBe(bRun);
    expect(run?.status).toBe('completed');
  });
});

describe('G-472 review F1: one parked run, two workers resuming it', () => {
  it('R2: a streamDecision resume of the SAME parked run on another worker, while A\'s is live, is refused run_live and writes nothing', async () => {
    const w = rig(['slow']);
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'slow', arguments: { n: 1 } }, { id: 'c2', name: 'slow', arguments: { n: 2 } }] });
    const parked = await w.a.runtime.send(w.a.session(), 'go');
    const [apr1, apr2] = parked.pendingApprovals.map((p) => p.id);
    let bumped = false;
    w.durable.afterPut = async (key, payload) => {
      if (!bumped && key.endsWith(':thread') && JSON.stringify(payload).includes('harness_started')) { bumped = true; w.clock.now += 3; }
    };
    let b = '';
    let writes: string[] = ['not measured'];
    w.b.queue.push({ text: 'B continues', finishReason: 'stop' });
    w.during.set('slow:1', async () => {
      w.clock.now += 3;
      const e0 = w.ephemeral.writes.length, d0 = w.durable.writes.length;
      b = await code(drain(w.b.runtime.streamDecision(w.b.session(), [{ approvalId: apr2!, approved: true }])));
      writes = [...w.ephemeral.writes.slice(e0), ...w.durable.writes.slice(d0)];
    });
    await code(drain(w.a.runtime.streamDecision(w.a.session(), [{ approvalId: apr1!, approved: true }])));
    expect(b).toBe('run_live');
    expect(writes).toEqual([]);
    expect(w.ran).toEqual(['A:slow:1']);
  });

  it('a run\'s own row with no fence for the lease this Session took is refused, and nothing is stored', async () => {
    const w = rig();
    const session = w.a.session();
    const before = (await session.thread().messages()).length;
    const outcome = await code(recordingInRun('run_unfenced', () => session.thread().record([{ type: 'assistant', content: 'Not ours.', tool_calls: [], tool_approval_requests: [] }], 'run_unfenced')));
    expect(outcome).toBe('session_lock_lost');
    expect((await session.thread().messages()).length).toBe(before);
  });
});

describe('G-472 review F5: a child start\'s mode writes are decided inside the write', () => {
  const refs = { tree: null, plan_ledger: null } as unknown as ChildRefs;

  it('keeps as a provisional mode\'s prior the mode another worker set just before the start\'s write', async () => {
    const w = rig();
    const start = w.a.session();
    await start.usingMode('chat');
    let fired = false;
    w.durable.beforeLock = async (key) => {
      if (fired || !key.endsWith(':mode')) return;
      fired = true;
      await w.b.session().usingMode('safe');
    };
    const result = await start.rememberChildStart(null, 1, 0, { runId: 'run_1', steps: 0, at: w.clock.now }, 60, refs, 'wide');
    w.durable.beforeLock = null;
    expect(fired).toBe(true);
    expect(typeof result).toBe('object');
    const state = await w.b.session().state();
    expect(state.mode).toBe('wide');
    expect(state.mode_provisional).toEqual({ run: 'run_1', prior: 'safe' });
  });

  it('an undone start puts the mode back only while the slot is still its own: a mode another worker set just before the undo is kept', async () => {
    const w = rig();
    const start = w.a.session();
    await start.usingMode('chat');
    const committed = await start.rememberChildStart(null, 1, 0, { runId: 'run_1', steps: 0, at: w.clock.now }, 60, refs, 'wide');
    expect(typeof committed).toBe('object');
    let fired = false;
    w.durable.beforeLock = async (key) => {
      if (fired || !key.endsWith(':mode')) return;
      fired = true;
      await w.b.session().usingMode('safe');
    };
    await start.undoChildStart(committed as ChildStart, w.clock.now, 60);
    w.durable.beforeLock = null;
    expect(fired).toBe(true);
    expect((await w.b.session().state()).mode).toBe('safe');
  });
});

describe('G-472 (PHP review shape 2): a decision is judged on the rows as they are when it is written', () => {
  it('a denial given while another worker records an approval is stored behind it, and the call does not run', async () => {
    const w = rig(['slow']);
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'slow', arguments: { n: 1 } }] });
    const parked = await w.a.runtime.send(w.a.session(), 'go');
    const approval = parked.pendingApprovals[0]!.id;
    const thread = `${w.a.session().key()}:thread`;
    let fired = false;
    // Inside A's decision, before it writes: B records the other decision,
    // whole. A decision takes no session lock; it is judged and written in one
    // step under the thread's lock, so A's no is judged with B's yes stored.
    w.durable.onGet = async (key) => {
      if (fired || key !== thread) return;
      fired = true;
      w.durable.onGet = null;
      w.clock.now += 3600;
      await recordDecisions(w.b.session(), [{ approvalId: approval, approved: true }]);
    };
    const a = await code(recordDecisions(w.a.session(), [{ approvalId: approval, approved: false }]));
    expect(fired).toBe(true);
    expect(a).toBe('ok');
    const decisions = (await rows(w.b.session())).flatMap((row) => (row.type === 'tool_result' ? row.tool_approval_responses as JsonObject[] : []))
      .filter((response) => response.approval_id === approval);
    expect(decisions.map((response) => response.approved)).toEqual([true, false]);
    await w.a.runtime.send(w.a.session(), '');
    expect(w.ran).toEqual([]);
  });

  it('denial wins under a valid lock: an approval and then a denial before the call runs revokes it, and the call never runs', async () => {
    const w = rig(['slow']);
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'slow', arguments: { n: 1 } }] });
    const parked = await w.a.runtime.send(w.a.session(), 'go');
    const approval = parked.pendingApprovals[0]!.id;
    await recordDecisions(w.a.session(), [{ approvalId: approval, approved: true }]);
    await recordDecisions(w.b.session(), [{ approvalId: approval, approved: false }]);
    await w.a.runtime.send(w.a.session(), '');
    expect(w.ran).toEqual([]);
  });
});

describe('G-472 (coordinator ruling, identical name in every language): a lapsed resumer', () => {
  const pairs: [boolean, boolean][] = [[true, true], [true, false], [false, true]];
  for (const path of ['decide', 'streamDecision'] as const) {
    for (const [first, second] of pairs) {
      it(`writes no decision for a resumer whose lease lapsed after its pending check, while another worker decided and ran (${path}, ${first ? 'approve' : 'deny'} then ${second ? 'approve' : 'deny'})`, async () => {
        const w = rig(['slow']);
        w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'slow', arguments: { n: 1 } }] });
        const parked = await w.a.runtime.send(w.a.session(), 'go');
        const approval = parked.pendingApprovals[0]!.id;
        const thread = `${w.a.session().key()}:thread`;
        // Fired as A's decision write takes the thread lock, after its first
        // check: it is judged again there, on what B has stored meanwhile.
        let fired = false;
        w.durable.beforeLock = async (key) => {
          if (fired || key !== thread) return;
          fired = true;
          w.durable.beforeLock = null;
          w.clock.now += 3600;
          await w.b.runtime.decide(w.b.session(), approval, second);
          await w.b.runtime.send(w.b.session(), '');
        };
        const decided = path === 'decide'
          ? w.a.runtime.decide(w.a.session(), approval, first)
          : drain(w.a.runtime.streamDecision(w.a.session(), [{ approvalId: approval, approved: first }]));
        // The same yes again is no error. The stream then goes on under the id
        // of the run that asked, and B has answered that step already: a run
        // cannot begin again under an id a stored step names (run_id_taken).
        const same = path === 'decide' ? 'ok' : 'run_id_taken';
        expect(await code(decided)).toBe(first === second ? same : 'approval_not_pending');
        expect(fired).toBe(true);
        // A decision row is a result row that answers no call (the decision
        // path writes it); the resume's own result row repeats the response.
        const decisions = (await rows(w.b.session()))
          .filter((row) => row.type === 'tool_result' && (row.tool_results as JsonObject[]).length === 0)
          .flatMap((row) => row.tool_approval_responses as JsonObject[])
          .filter((response) => response.approval_id === approval);
        expect(decisions.map((response) => response.approved)).toEqual([second]);
        expect(w.ran).toEqual(second ? ['B:slow:1'] : []);
      });
    }
  }
});
