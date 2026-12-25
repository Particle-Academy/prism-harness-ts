import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type Durability,
  type JsonObject,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { pendingApprovalIds } from '../src/thread-rows.js';

// The record of which calls' tools were not offered when a step parked: a
// call it names NEVER runs, whatever is decided or registered later.
//   1. the writer classifies and records each row in its stored (JSON) form;
//   2. what was offered is answered by the runtime registered with the
//      harness (or bound to the session), at the park and at the resume;
//   3. a host step's record is made against the step as it is read, without
//      its copies of earlier calls.
// Oracle: handler invocations only. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

const errCode = (e: unknown): string => String((e as { code?: string }).code ?? (e as Error).message);

/** Not an array, but serialises to one (an immutable-list-like value). */
class ListLike {
  constructor(private readonly items: unknown[]) {}
  toJSON(): unknown[] { return this.items; }
}

const CALL = { id: 'h1', name: 'phantom', arguments: { x: 1 } };
const REQ = { approval_id: 'apr_h', tool_call_id: 'h1' };

function shapesRig(withRuntime: boolean) {
  const ran: string[] = [];
  const tools = new ToolRegistry().register({ name: 'echo', handle: async () => { ran.push('echo'); return 'e'; } });
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['echo', 'phantom'], max_steps: 6, requires_approval: ['echo', 'phantom'] } } }),
    tools,
    client: async () => ({ text: 'Done.', finishReason: 'stop' }),
  });
  const harness = new PrismHarness({
    drivers: { e: () => new Store('volatile'), d: () => new Store('durable') },
    stores: { ephemeral: 'e', durable: 'd' },
    ...(withRuntime ? { runtime } : {}),
  });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('x') as unknown as Session;
  const register = () => tools.register({ name: 'phantom', handle: async () => { ran.push('phantom'); return 'boo'; } });
  return { ran, runtime, session, register };
}

async function recordApproveRegisterResume(rows: unknown[], withRuntime: boolean) {
  const r = shapesRig(withRuntime);
  const recorded = await r.session().thread().record(rows as JsonObject[]).then(() => 'ok', errCode);
  const stored = (await r.session().thread().messages()).map((m) => m.message);
  const pending = pendingApprovalIds(await r.session().thread().readerRows());
  for (const id of pending) await recordApproval(r.session(), id, true).catch(() => undefined);
  r.register();
  await r.runtime.send(r.session(), '').catch(() => undefined);
  await r.runtime.send(r.session(), 'next').catch(() => undefined);
  await r.runtime.send(r.session(), '').catch(() => undefined);
  const flags = stored.filter((m) => m.type === 'assistant').map((m) => (Object.hasOwn(m, 'harness_unsupplied') ? m.harness_unsupplied : 'ABSENT'));
  return { recorded, pending, flags, ran: r.ran };
}

describe('the writer reads a row as it will be stored', () => {
  const shapes: [string, () => unknown[]][] = [
    ['requests: a value whose toJSON is an array', () => [{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [CALL], tool_approval_requests: new ListLike([REQ]) }]],
    ['calls: a value whose toJSON is an array', () => [{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: new ListLike([CALL]), tool_approval_requests: [REQ] }]],
    ['both: values whose toJSON is an array', () => [{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: new ListLike([CALL]), tool_approval_requests: new ListLike([REQ]) }]],
    ['a whole row whose toJSON is a parking step', () => [{ type: 'user', content: 'q' }, { type: 'user', content: 'hi', toJSON: () => ({ type: 'assistant', content: '', tool_calls: [CALL], tool_approval_requests: [REQ] }) }]],
    ['requests: a getter, [] on first read', () => { let n = 0; const row: Record<string, unknown> = { type: 'assistant', content: '', tool_calls: [CALL] }; Object.defineProperty(row, 'tool_approval_requests', { enumerable: true, get: () => (n++ === 0 ? [] : [REQ]) }); return [{ type: 'user', content: 'q' }, row]; }],
    ['requests: a Proxy over an array', () => [{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [CALL], tool_approval_requests: new Proxy([REQ], {}) }]],
    ['calls: a Proxy over an array', () => [{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: new Proxy([CALL], {}), tool_approval_requests: [REQ] }]],
    ['frozen arrays', () => [{ type: 'user', content: 'q' }, Object.freeze({ type: 'assistant', content: '', tool_calls: Object.freeze([Object.freeze({ ...CALL })]), tool_approval_requests: Object.freeze([Object.freeze({ ...REQ })]) })]],
    ['requests: an object with numeric keys', () => [{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [CALL], tool_approval_requests: { 0: REQ, length: 1 } }]],
    ['requests: an arguments object', () => [{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [CALL], tool_approval_requests: (function (..._given: unknown[]) { return arguments; })(REQ) }]],
    ['requests: a Set', () => [{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [CALL], tool_approval_requests: new Set([REQ]) }]],
    ['a row Proxy whose type reads "user" once', () => { let n = 0; const target = { type: 'assistant', content: '', tool_calls: [CALL], tool_approval_requests: [REQ] }; return [{ type: 'user', content: 'q' }, new Proxy(target, { get: (t, k) => (k === 'type' && n++ === 0 ? 'user' : (t as Record<string | symbol, unknown>)[k]) })]; }],
  ];
  for (const withRuntime of [true, false]) for (const [label, make] of shapes) {
    it(`${withRuntime ? 'with a runtime' : 'no runtime'}: ${label}`, async () => {
      const out = await recordApproveRegisterResume(make(), withRuntime);
      expect(out.ran.filter((x) => x === 'phantom')).toEqual([]);
      // A write that reads back as a parked step carries the record, or was refused.
      if (out.pending.length > 0) expect(out.flags.some((f) => f !== 'ABSENT')).toBe(true);
    });
  }

  it('a row that does not serialise to an object is refused, with nothing written', async () => {
    const r = shapesRig(true);
    const outcome = await r.session().thread().record([{ type: 'user', content: 'q' }, { toJSON: () => 'text' }] as unknown as JsonObject[]).then(() => 'ok', errCode);
    expect(outcome).not.toBe('ok');
    expect(await r.session().thread().messages()).toEqual([]);
  });
});

function runtimesRig(registerR1: boolean) {
  const ran: string[] = [];
  const tools = new ToolRegistry()
    .register({ name: 'echo', handle: async () => { ran.push('echo'); return 'e'; } })
    .register({ name: 'X', handle: async () => { ran.push('X'); return 'x'; } });
  let n = 0;
  const callsX = async (): Promise<LlmResponse> => (n++ === 0
    ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'cx', name: 'X', arguments: { a: 1 } }] }
    : { text: 'Done.', finishReason: 'stop' });
  // R1 does not offer X; R2, sharing R1's registry, does.
  const R1 = new AgentRuntime({ modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['echo'], max_steps: 6, requires_approval: ['echo', 'X'] } } }), tools, client: callsX });
  const R2 = new AgentRuntime({ modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['echo', 'X'], max_steps: 6, requires_approval: ['echo', 'X'] } } }), tools, client: callsX });
  const harness = new PrismHarness({
    drivers: { e: () => new Store('volatile'), d: () => new Store('durable') },
    stores: { ephemeral: 'e', durable: 'd' },
    ...(registerR1 ? { runtime: R1 } : {}),
  });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('x') as unknown as Session;
  return { ran, R1, R2, session };
}

async function approveAll(session: () => Session): Promise<void> {
  for (const id of pendingApprovalIds(await session().thread().readerRows())) await recordApproval(session(), id, true);
}

/** Every pending approval is refused when it is recorded: its call's tool is not offered (offer_probe_required). */
async function approvalsRefused(session: () => Session): Promise<void> {
  const ids = pendingApprovalIds(await session().thread().readerRows());
  expect(ids.length).toBeGreaterThan(0);
  for (const id of ids) await expect(recordApproval(session(), id, true)).rejects.toMatchObject({ code: 'offer_probe_required' });
  expect(pendingApprovalIds(await session().thread().readerRows())).toEqual(ids);
}

async function resumeAll(r: ReturnType<typeof runtimesRig>, order: ('R1' | 'R2')[]): Promise<void> {
  for (const who of order) {
    const rt = who === 'R1' ? r.R1 : r.R2;
    await rt.send(r.session(), '').catch(() => undefined);
    await rt.send(r.session(), 'next').catch(() => undefined);
  }
}

describe('only the registered runtime answers what was offered', () => {
  for (const order of [['R1', 'R2'], ['R2', 'R1'], ['R2'], ['R1']] as ('R1' | 'R2')[][]) {
    it(`only the registered runtime's offer applies at park and resume (${order.join(', ')})`, async () => {
      const r = runtimesRig(true);
      await r.R2.send(r.session(), 'go');
      await approvalsRefused(r.session);
      await resumeAll(r, order);
      expect(r.ran.filter((x) => x === 'X')).toEqual([]);
    });
  }

  it('only the registered runtime\'s offer applies at park and resume, after a fresh send', async () => {
    const r = runtimesRig(true);
    await r.R2.send(r.session(), 'go');
    await approvalsRefused(r.session);
    await r.R2.send(r.session(), 'fresh').catch(() => undefined);
    await r.R1.send(r.session(), 'fresh').catch(() => undefined);
    await r.R2.send(r.session(), '').catch(() => undefined);
    expect(r.ran.filter((x) => x === 'X')).toEqual([]);
  });

  it('only the registered runtime\'s offer applies to a host\'s park', async () => {
    const r = runtimesRig(true);
    await r.session().thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [{ id: 'cx', name: 'X', arguments: { a: 1 } }], tool_approval_requests: [{ approval_id: 'apr_x', tool_call_id: 'cx' }] }]);
    await approvalsRefused(r.session);
    await resumeAll(r, ['R2', 'R1']);
    expect(r.ran.filter((x) => x === 'X')).toEqual([]);
  });

  it('the runtime that is registered still runs an approved call it offers', async () => {
    const r = runtimesRig(false);
    // No runtime registered: R2 serves the session and its offer holds.
    await r.R2.send(r.session(), 'go');
    await approveAll(r.session);
    await r.R2.send(r.session(), '');
    expect(r.ran.filter((x) => x === 'X')).toEqual(['X']);
  });
});

describe('a host copy of an unsupplied call beside a new supplied call', () => {
  function copyRig() {
    const ran: string[] = [];
    const queue: LlmResponse[] = [];
    const tools = new ToolRegistry()
      .register({ name: 'echo', handle: async () => { ran.push('echo'); return 'e'; } })
      .register({ name: 'later', handle: async () => { ran.push('later'); return 'l'; } });
    const runtime = new AgentRuntime({
      modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['echo', 'later', 'phantom'], max_steps: 6, requires_approval: ['echo', 'later', 'phantom'] } } }),
      tools,
      client: async () => queue.shift() ?? { text: 'Done.', finishReason: 'stop' },
    });
    const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => new Store('durable') }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
    const session = (): Session => harness.for({ type: 'User', id: 1 }).session('x') as unknown as Session;
    const register = () => tools.register({ name: 'phantom', handle: async () => { ran.push('phantom'); return 'boo'; } });
    return { ran, queue, runtime, session, register };
  }
  const C0 = { id: 'c0', name: 'phantom', arguments: { v: 0 } };

  // The new call under its own id, and under the copy's id (another tool and
  // other arguments make it ANOTHER call): the record is written against the
  // step as it is read, without the copy, so it names only what can run.
  for (const id of ['c1', 'c0']) {
    it(`the supplied call (id ${id}) runs once and the copied unsupplied call never`, async () => {
      const r = copyRig();
      r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [C0] });
      // No source supplies phantom: the model's call is answered in the run, never parked.
      expect((await r.runtime.send(r.session(), 'go')).finishReason).toBe('stop');
      await r.session().thread().record([{ type: 'assistant', content: '', tool_calls: [{ ...C0 }, { id, name: 'later', arguments: { n: 1 } }], tool_approval_requests: [{ approval_id: 'a1', tool_call_id: id }] }]);
      await approveAll(r.session);
      r.register();
      await r.runtime.send(r.session(), '');
      await r.runtime.send(r.session(), 'next');
      expect(r.ran.filter((x) => x === 'later')).toEqual(['later']);
      expect(r.ran.filter((x) => x === 'phantom')).toEqual([]);
    });
  }

  it('a copy step whose new call is unsupplied too still refuses everything', async () => {
    const r = copyRig();
    r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [C0] });
    await r.runtime.send(r.session(), 'go');
    await r.session().thread().record([{ type: 'assistant', content: '', tool_calls: [{ ...C0 }, { id: 'c2', name: 'phantom', arguments: { v: 2 } }], tool_approval_requests: [{ approval_id: 'a2', tool_call_id: 'c2' }] }]);
    await approvalsRefused(r.session);
    r.register();
    // Undecided, on a host step that records it as not supplied: the resume is refused.
    await expect(r.runtime.send(r.session(), '')).rejects.toMatchObject({ code: 'offer_probe_required' });
    await r.runtime.send(r.session(), 'next');
    expect(r.ran).toEqual([]);
  });
});
