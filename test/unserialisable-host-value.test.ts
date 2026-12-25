import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';

// A value a host records that cannot be stored as JSON (a BigInt, a cycle, a
// toJSON() that throws) is refused with unserialisable_value and the same
// text in every language, and nothing is written. A tool handler's return is
// read only through the one serialisation the harness takes of it: what is
// stored and what is sent are that text, whatever the value does on a later
// read. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const UNSERIALISABLE = 'A value in this message cannot be stored as JSON, so the message was not recorded.';

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

let counter = 0;
function session() {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  counter += 1;
  return harness.for({ type: 'User', id: 1 }).session(`unserialisable-${counter}`);
}

const cyclic = (): JsonObject => { const value: Record<string, unknown> = { a: 1 }; value.self = value; return value as JsonObject; };
const throwing = (): JsonObject => ({ toJSON: () => { throw new Error('no form'); } }) as unknown as JsonObject;

const shapes: [string, () => JsonObject][] = [
  ['a BigInt in a user row', () => ({ type: 'user', content: 'hi', additional_content: { n: 10n } }) as unknown as JsonObject],
  ['a cycle in a user row', () => ({ type: 'user', content: 'hi', additional_content: cyclic() })],
  ['a toJSON() that throws, on the row', () => Object.assign(throwing(), { type: 'user', content: 'hi' })],
  ['a BigInt as a tool result', () => ({ type: 'tool_result', tool_results: [{ tool_call_id: 'c1', tool_name: 'echo', args: {}, result: 1n, tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [] }) as unknown as JsonObject],
  ['a cycle as a tool result', () => ({ type: 'tool_result', tool_results: [{ tool_call_id: 'c1', tool_name: 'echo', args: {}, result: cyclic(), tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [] })],
];

describe('a host-recorded value with no JSON form', () => {
  for (const [label, row] of shapes) {
    it(`is refused with unserialisable_value, and nothing is written: ${label}`, async () => {
      const s = session();
      await s.thread().record([{ type: 'user', content: 'before' }]);
      const before = await s.thread().messages();

      await expect(s.thread().record([{ type: 'user', content: 'with it' }, row()])).rejects.toMatchObject({
        code: 'unserialisable_value',
        message: UNSERIALISABLE,
      });

      expect(await s.thread().messages()).toEqual(before);
    });
  }

  for (const [label, row] of [
    ['a row whose toJSON() returns a string', () => ({ type: 'user', content: 'hi', toJSON: () => 'a row' })],
    ['a row whose toJSON() returns a list', () => ({ type: 'user', content: 'hi', toJSON: () => [1] })],
  ] as unknown as [string, () => JsonObject][]) {
    it(`a row that is not a JSON object once serialised is refused with a TypeError, and nothing is written: ${label}`, async () => {
      const s = session();
      await s.thread().record([{ type: 'user', content: 'before' }]);
      const before = await s.thread().messages();

      await expect(s.thread().record([{ type: 'user', content: 'with it' }, row()])).rejects.toBeInstanceOf(TypeError);

      expect(await s.thread().messages()).toEqual(before);
    });
  }

  it('control: the same rows with plain values are recorded', async () => {
    const s = session();
    await s.thread().record([{ type: 'user', content: 'hi', additional_content: { n: 10 } }]);
    expect((await s.thread().messages()).map((entry) => entry.message.content)).toEqual(['hi']);
  });
});

describe('a tool handler return', () => {
  it('is stored and sent as the one serialisation taken of it, whatever a later read returns', async () => {
    let reads = 0;
    // Each read of `value` returns another number; toJSON is the only read
    // the harness may make, and it makes it once.
    const shifty = { get value() { reads += 1; return reads; }, toJSON() { return { value: this.value }; } };
    const requests: LlmRequest[] = [];
    let turn = 0;
    const agent = new AgentRuntime({
      modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'x', tools: ['probe'], max_steps: 4 } } }),
      tools: new ToolRegistry().register({ name: 'probe', handle: () => shifty }),
      client: async (request): Promise<LlmResponse> => {
        requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
        turn += 1;
        return turn === 1
          ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'probe', arguments: {} }] }
          : { text: 'done', finishReason: 'stop' };
      },
    });
    const s = session();

    await agent.send(s, 'go');

    expect(reads).toBe(1);
    const stored = (await s.thread().messages()).map((entry) => entry.message)
      .filter((row) => row.type === 'tool_result')
      .flatMap((row) => row.tool_results as JsonObject[])
      .filter((entry) => entry.tool_call_id === 'c1');
    expect(stored.map((entry) => entry.result)).toEqual(['{"value":1}']);
    expect(JSON.stringify(requests.at(-1))).toContain(JSON.stringify('{"value":1}'));
  });
});
