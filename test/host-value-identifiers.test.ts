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
  type Session,
} from '../src/index.js';

// An identifier a host value carries (a tool call's id, name and result id;
// an approval request's approval_id and tool_call_id; a tool result's
// tool_call_id; a decision's approval id) must be a primitive string. An
// object standing in for one (a toJSON() that says "c1" and a toString()
// that says "c2"; a String object) is refused with inconsistent_host_value
// before anything runs or is written, even though its JSON form is a string.
// Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Mem extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

const lie = (json: string, str: string): unknown => ({ toJSON: () => json, toString: () => str, valueOf: () => str, [Symbol.toPrimitive]: () => str });
// eslint-disable-next-line no-new-wrappers
const boxed = (value: string): unknown => new String(value);

let counter = 0;
function rig(call: Record<string, unknown>, gated: boolean) {
  const ran: string[] = [];
  let turn = 0;
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['free'], max_steps: 4, ...(gated ? { requires_approval: ['free'] } : {}) } } }),
    tools: new ToolRegistry().register({ name: 'free', handle: async () => { ran.push('free'); return 'f'; } }),
    client: (async () => (turn++ === 0
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'free', arguments: { a: 1 }, ...call }] }
      : { text: 'Done.', finishReason: 'stop' })) as never,
  });
  const harness = new PrismHarness({ drivers: { e: () => new Mem('volatile'), d: () => new Mem('durable') }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  counter += 1;
  const id = `ids-${counter}`;
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session(id) as unknown as Session;
  return { runtime, session, ran };
}

const clientShapes: [string, Record<string, unknown>][] = [
  ['an id object (toJSON "c1", toString "c2")', { id: lie('c1', 'c2') }],
  ['a String object id', { id: boxed('c1') }],
  ['a name object (toJSON "free", toString "other")', { name: lie('free', 'other') }],
  ['a String object name', { name: boxed('free') }],
  ['a resultId object', { resultId: lie('r1', 'r2') }],
];

describe("a model client's tool call identifier that is not a primitive string", () => {
  for (const gated of [false, true]) {
    for (const [label, call] of clientShapes) {
      it(`is refused, nothing runs or is written: ${label}, ${gated ? 'gated' : 'ungated'}`, async () => {
        const r = rig(call, gated);
        await expect(r.runtime.send(r.session(), 'go')).rejects.toMatchObject({ code: 'inconsistent_host_value' });
        expect(r.ran).toEqual([]);
        const stored = (await r.session().thread().messages()).map((entry) => entry.message);
        expect(stored.some((row) => row.type === 'assistant')).toBe(false);
      });
    }
  }

  it('control: primitive strings run', async () => {
    const r = rig({ resultId: 'r1' }, false);
    await r.runtime.send(r.session(), 'go');
    expect(r.ran).toEqual(['free']);
  });
});

const assistant = (call: Record<string, unknown>, request: Record<string, unknown> = {}): JsonObject => ({
  type: 'assistant', content: '', additional_content: {},
  tool_calls: [{ id: 'c1', name: 'free', arguments: {}, result_id: null, reasoning_id: null, ...call }],
  tool_approval_requests: [{ approval_id: 'apr_1', tool_call_id: 'c1', arguments_format: 1, ...request }],
}) as JsonObject;

const rowShapes: [string, () => JsonObject][] = [
  ['a tool call id object', () => assistant({ id: lie('c1', 'c2') })],
  ['a tool call name String object', () => assistant({ name: boxed('free') })],
  ['a tool call result_id object', () => assistant({ result_id: lie('r1', 'r2') })],
  ['an approval_id object', () => assistant({}, { approval_id: lie('apr_1', 'apr_2') })],
  ['a request tool_call_id String object', () => assistant({}, { tool_call_id: boxed('c1') })],
  ['a tool result tool_call_id object', () => ({ type: 'tool_result', tool_results: [{ tool_call_id: lie('c1', 'c2'), tool_name: 'free', args: {}, result: 'x', tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [] }) as JsonObject],
  ['a decision approval_id String object', () => ({ type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: boxed('apr_1'), approved: true, reason: null }] }) as JsonObject],
];

describe('a recorded row identifier that is not a primitive string', () => {
  for (const [label, row] of rowShapes) {
    it(`is refused with inconsistent_host_value, and nothing is written: ${label}`, async () => {
      const r = rig({}, true);
      await r.session().thread().record([{ type: 'user', content: 'before' }]);
      const before = await r.session().thread().messages();
      await expect(r.session().thread().record([row()])).rejects.toMatchObject({ code: 'inconsistent_host_value' });
      expect(await r.session().thread().messages()).toEqual(before);
    });
  }
});

describe('a decision approval id that is not a primitive string', () => {
  it('is refused with inconsistent_host_value, and nothing runs', async () => {
    const r = rig({}, true);
    const first = await r.runtime.send(r.session(), 'go');
    const [pending] = first.pendingApprovals ?? [];
    expect(pending).toBeDefined();
    await expect(recordApproval(r.session(), boxed(pending!.id) as string, true)).rejects.toMatchObject({ code: 'inconsistent_host_value' });
    await r.runtime.send(r.session(), '').catch(() => undefined);
    expect(r.ran).toEqual([]);
  });
});
