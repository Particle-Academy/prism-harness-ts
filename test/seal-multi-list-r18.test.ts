import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MemorySessionStore, PrismHarness, type Durability, type JsonObject, type Session } from '../src/index.js';

// G-472 / G-494 / G-503 (round 18, from the Python port's review): one call
// carried in several lists (output_items plus content_blocks and tool_calls,
// or a streamed block beside its final one) leaves raw text in NO item: once
// every call naming an identity is taken, an item takes the first of them.
// IDENTITY BEATS THE LABEL for a refused call: an item in those three lists
// whose call_id or id equals its id or its result id (crossed too; a usable
// call is owned only uncrossed) is sealed whatever its type says; on a call item every argument
// field is sealed. A custom tool item naming no refused call and a null field
// are kept as written; under any other key, only an object naming a refused
// call is sealed. Offline.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const RAW = 'RAWSECRET{"city": "Par';
const USABLE = '{"city":   "Paris"}';
const FREE = 'printf "%s"   {"city":   "Par';

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

async function stored(calls: JsonObject[], content: JsonObject): Promise<JsonObject> {
  const durable = new Store('durable');
  const session = (): Session => new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('multi') as unknown as Session;
  await session().thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: calls, additional_content: content, tool_approval_requests: [] }]);
  const step = (await session().thread().messages()).map(({ message }) => message).find((message) => message.type === 'assistant')!;
  return step.additional_content as JsonObject;
}

const call = (id: string, resultId: string | null, args: unknown): JsonObject => ({ id, result_id: resultId, name: 'echo', arguments: args as JsonObject });

describe('one call in several lists, and identity before the label (G-472, G-494, G-503)', () => {
  it('a refused call carried in all three lists leaves raw text in none of them', async () => {
    const content = await stored([call('fc_1', 'call_1', RAW)], {
      output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW }],
      content_blocks: [{ type: 'tool_use', id: 'fc_1', name: 'echo', input: RAW }],
      tool_calls: [{ id: 'fc_1', type: 'function', function: { name: 'echo', arguments: RAW } }],
    });
    expect(content).toEqual({
      output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: ']' }],
      content_blocks: [{ type: 'tool_use', id: 'fc_1', name: 'echo', input: ']' }],
      tool_calls: [{ id: 'fc_1', type: 'function', function: { name: 'echo', arguments: ']' } }],
    });
  });

  it('two blocks sharing an id (a streamed block and its final one): a refused call seals both, a usable one stores what ran in both', async () => {
    const content = await stored([call('t1', null, RAW), call('t2', null, USABLE)], { content_blocks: [
      { type: 'tool_use', id: 't1', name: 'echo', partial_json: RAW },
      { type: 'tool_use', id: 't1', name: 'echo', input: RAW },
      { type: 'tool_use', id: 't2', name: 'echo', partial_json: USABLE },
      { type: 'tool_use', id: 't2', name: 'echo', input: { city: 'Paris' } },
    ] });
    expect(content.content_blocks).toEqual([
      { type: 'tool_use', id: 't1', name: 'echo', partial_json: ']' },
      { type: 'tool_use', id: 't1', name: 'echo', input: ']' },
      { type: 'tool_use', id: 't2', name: 'echo', partial_json: '{"city":"Paris"}' },
      { type: 'tool_use', id: 't2', name: 'echo', input: { city: 'Paris' } },
    ]);
  });

  it('an item naming a refused call is sealed whatever its label (case-varied, unknown, a custom tool\'s, not text); a custom tool item naming no call is kept', async () => {
    const content = await stored([call('c1', 'call_c1', RAW)], { output_items: [
      { type: 'Function_Call', id: 'c1', arguments: RAW },
      { type: 'mystery', call_id: 'call_c1', input: RAW },
      { type: 'custom_tool_call', call_id: 'call_c1', name: 'shell', input: RAW },
      { type: 7, id: 'c1', arguments: RAW, function: { arguments: RAW } },
      { type: 'custom_tool_call', id: 'ctc_9', call_id: 'call_9', name: 'shell', input: FREE },
    ] });
    expect(content.output_items).toEqual([
      { type: 'Function_Call', id: 'c1', arguments: ']' },
      { type: 'mystery', call_id: 'call_c1', input: ']' },
      { type: 'custom_tool_call', call_id: 'call_c1', name: 'shell', input: ']' },
      { type: 7, id: 'c1', arguments: ']', function: { arguments: ']' } },
      { type: 'custom_tool_call', id: 'ctc_9', call_id: 'call_9', name: 'shell', input: FREE },
    ]);
  });

  it('a call item has every argument field sealed (arguments, input, partial_json, function.arguments); a null field is skipped', async () => {
    const content = await stored([call('c1', 'call_c1', RAW), call('c2', null, USABLE)], {
      output_items: [{ type: 'function_call', id: 'c1', call_id: 'call_c1', arguments: RAW, input: RAW, partial_json: RAW, function: { arguments: RAW } }],
      content_blocks: [{ type: 'tool_use', id: 'c2', input: null, partial_json: USABLE, arguments: `${USABLE} ` }],
    });
    expect(content.output_items).toEqual([{ type: 'function_call', id: 'c1', call_id: 'call_c1', arguments: ']', input: ']', partial_json: ']', function: { arguments: ']' } }]);
    expect(content.content_blocks).toEqual([{ type: 'tool_use', id: 'c2', input: null, partial_json: '{"city":"Paris"}', arguments: '{"city":"Paris"}' }]);
  });

  it('a refused call is sealed under EITHER of its identities, crossed too, whatever the label; only the three lists are read', async () => {
    // G-503 (Py review): any item whose call_id or id equals a refused call's
    // id or result id is sealed. (This row first pinned the crossed items as
    // kept; a crossed name still names the refused call, so they are sealed.)
    const content = await stored([call('x1', 'r1', RAW)], {
      output_items: [
        { type: 'mystery', id: 'r1', input: FREE },
        { type: 'mystery', call_id: 'x1', input: FREE },
      ],
      other_items: [{ type: 'function_call', id: 'x1', call_id: 'r1', arguments: FREE }],
    });
    expect(content).toEqual({
      output_items: [{ type: 'mystery', id: 'r1', input: ']' }, { type: 'mystery', call_id: 'x1', input: ']' }],
      other_items: [{ type: 'function_call', id: 'x1', call_id: 'r1', arguments: FREE }],
    });
  });

  it('the three crossed call-item shapes naming a refused call are sealed: a tool_use and a function entry whose id is its result id, a function_call whose call_id is its id', async () => {
    const content = await stored([call('x1', 'r1', RAW)], {
      content_blocks: [{ type: 'tool_use', id: 'r1', name: 'echo', input: { city: 'Paris' } }],
      tool_calls: [{ id: 'r1', type: 'function', function: { name: 'echo', arguments: USABLE } }],
      output_items: [{ type: 'function_call', id: 'fc_other', call_id: 'x1', name: 'echo', arguments: USABLE }],
    });
    expect(content).toEqual({
      content_blocks: [{ type: 'tool_use', id: 'r1', name: 'echo', input: ']' }],
      tool_calls: [{ id: 'r1', type: 'function', function: { name: 'echo', arguments: ']' } }],
      output_items: [{ type: 'function_call', id: 'fc_other', call_id: 'x1', name: 'echo', arguments: ']' }],
    });
  });

  it('a usable call is never owned through a crossed identity: an item naming it crossed is sealed on its own value', async () => {
    const content = await stored([call('x1', 'r1', USABLE)], {
      output_items: [{ type: 'function_call', id: 'fc_other', call_id: 'x1', name: 'echo', arguments: '{"a":   2}' }],
      content_blocks: [{ type: 'tool_use', id: 'r1', name: 'echo', input: '{"b":   3}' }],
    });
    expect(content).toEqual({
      output_items: [{ type: 'function_call', id: 'fc_other', call_id: 'x1', name: 'echo', arguments: '{"a":2}' }],
      content_blocks: [{ type: 'tool_use', id: 'r1', name: 'echo', input: '{"b":3}' }],
    });
  });

  it('the boundary: under any other key a host puts in additional_content (a raw provider response), an object naming a refused call is sealed and everything else is stored byte for byte', async () => {
    const rawResponse = { output: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', arguments: RAW, raw_text: RAW }], usage: { total: 3 } };
    const note = { text: `quoted: ${RAW}` };
    const content = await stored([call('fc_1', 'call_1', RAW)], {
      output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW }],
      raw_response: rawResponse,
      note,
    });
    expect(content).toEqual({
      output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: ']' }],
      raw_response: { output: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', arguments: ']' }], usage: { total: 3 } },
      note,
    });
  });
});
