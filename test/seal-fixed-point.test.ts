import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { storedAsRun } from '../src/thread-rows.js';

// Sealing a step (storedAsRun: each call as it runs, its provider items
// sealed) is a FIXED POINT: sealing its own output again changes nothing. So
// the row stored is the row checked, however many times a path seals it, and
// a call is refused or usable the same way at the receipt, in the stored row
// and on every later read. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

const V = { id: 'v', name: 'echo', arguments: { a: 1 } };
const M = { id: 'm', name: 'echo', arguments: '{bad' };

const shapes: [string, JsonObject][] = [
  ['crossed: a function_call with the id of a refused call m and the call_id of a usable call v', {
    type: 'assistant', content: '', tool_calls: [V, M], tool_approval_requests: [],
    additional_content: { output_items: [{ type: 'function_call', id: 'm', call_id: 'v', name: 'echo', arguments: '{"a":1}' }] },
  }],
  ['crossed both ways, with result ids', {
    type: 'assistant', content: '', tool_approval_requests: [],
    tool_calls: [{ ...V, result_id: 'rv' }, { ...M, result_id: 'rm' }],
    additional_content: { output_items: [
      { type: 'function_call', id: 'm', call_id: 'rv', name: 'echo', arguments: '{"a":1}' },
      { type: 'function_call', id: 'v', call_id: 'rm', name: 'echo', arguments: '{bad' },
    ] },
  }],
  ['an item of another type naming both calls', {
    type: 'assistant', content: '', tool_calls: [V, M], tool_approval_requests: [],
    additional_content: { content_blocks: [{ type: 'mystery', id: 'm', call_id: 'v', input: '{"a":1}' }] },
  }],
  ['mirror: a function_call with the id of the usable call v and the call_id of a refused call m', {
    type: 'assistant', content: '', tool_calls: [V, M], tool_approval_requests: [],
    additional_content: { output_items: [{ type: 'function_call', id: 'v', call_id: 'm', name: 'echo', arguments: '{"a":1}' }] },
  }],
  ['a chain v-m-w: R grows over two iterations', {
    type: 'assistant', content: '', tool_approval_requests: [],
    tool_calls: [{ id: 'w', name: 'echo', arguments: { c: 3 } }, V, M],
    additional_content: { output_items: [
      // Listed first, so the first pass over the items adds nothing: w is
      // reached only once v is refused.
      { type: 'function_call', id: 'v', call_id: 'w', name: 'echo', arguments: '{"c":3}' },
      { type: 'function_call', id: 'm', call_id: 'v', name: 'echo', arguments: '{"a":1}' },
    ] },
  }],
  ['an item with no argument fields naming both calls', {
    type: 'assistant', content: '', tool_calls: [V, M], tool_approval_requests: [],
    additional_content: { output_items: [{ type: 'function_call', id: 'm', call_id: 'v', name: 'echo' }] },
  }],
  ['a usable call alone with an uncrossed item', {
    type: 'assistant', content: '', tool_calls: [{ ...V, result_id: 'rv' }], tool_approval_requests: [],
    additional_content: { output_items: [{ type: 'function_call', id: 'fc', call_id: 'rv', name: 'echo', arguments: '{"a":   1}' }] },
  }],
];

describe('sealing is a fixed point', () => {
  for (const [label, row] of shapes) {
    it(label, () => {
      const once = storedAsRun(structuredClone(row));
      expect(storedAsRun(structuredClone(once))).toEqual(once);
    });
  }
});

const refusedIds = (row: JsonObject): string[] => (row.tool_calls as JsonObject[])
  .filter((call) => call.arguments_malformed === true).map((call) => String(call.id)).sort();

describe('the crossed-item closure', () => {
  const expected: [string, string[]][] = [
    ['crossed: a function_call with the id of a refused call m and the call_id of a usable call v', ['m', 'v']],
    ['crossed both ways, with result ids', ['m', 'v']],
    ['an item of another type naming both calls', ['m', 'v']],
    ['mirror: a function_call with the id of the usable call v and the call_id of a refused call m', ['m', 'v']],
    ['a chain v-m-w: R grows over two iterations', ['m', 'v', 'w']],
    ['an item with no argument fields naming both calls', ['m', 'v']],
    ['a usable call alone with an uncrossed item', []],
  ];
  for (const [label, refused] of expected) {
    it(`${label}: refuses ${refused.length === 0 ? 'nothing' : refused.join(', ')}`, () => {
      const row = shapes.find(([name]) => name === label)![1];
      expect(refusedIds(storedAsRun(structuredClone(row)))).toEqual(refused);
    });
  }
});

/** A small seeded generator (mulberry32), so a failing case replays. */
function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffled<T>(items: readonly T[], next: () => number): T[] {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) { const j = Math.floor(next() * (i + 1)); [out[i], out[j]] = [out[j]!, out[i]!]; }
  return out;
}

/** A step of 1-4 calls (unique ids, some with result ids, some refused) and 0-5 items crossing their identities. */
function generated(next: () => number): JsonObject {
  const pick = <T>(list: readonly T[]): T => list[Math.floor(next() * list.length)]!;
  const count = 1 + Math.floor(next() * 4);
  const calls: JsonObject[] = [];
  for (let k = 0; k < count; k++) {
    calls.push({ id: `c${k}`, name: 'echo', arguments: next() < 0.3 ? '{bad' : { id: `c${k}` }, ...(next() < 0.5 ? { result_id: `r${k}` } : {}) });
  }
  const names = [...calls.flatMap((call) => [String(call.id), ...(typeof call.result_id === 'string' ? [call.result_id] : [])]), 'other'];
  const lists: Record<string, JsonObject[]> = { output_items: [], content_blocks: [] };
  const items = Math.floor(next() * 6);
  for (let i = 0; i < items; i++) {
    const item: JsonObject = { type: pick(['function_call', 'tool_use', 'function', 'mystery']) };
    if (next() < 0.8) item.id = pick(names);
    if (next() < 0.6) item.call_id = pick(names);
    const field = pick(['arguments', 'input', 'none']);
    if (field !== 'none') item[field] = next() < 0.3 ? '{bad' : '{"x":1}';
    lists[pick(['output_items', 'content_blocks'])]!.push(item);
  }
  return { type: 'assistant', content: '', tool_calls: calls, tool_approval_requests: [], additional_content: lists };
}

describe('seeded properties of the seal', () => {
  for (let seed = 1; seed <= 300; seed++) {
    it(`seed ${seed}: P1 fixed point and P4 order independence`, () => {
      const next = random(seed);
      const row = generated(next);
      const once = storedAsRun(structuredClone(row));
      // P1: sealing its own output changes nothing, byte for byte.
      expect(JSON.stringify(storedAsRun(structuredClone(once)))).toBe(JSON.stringify(once));
      // P4: shuffling the calls and the items does not change which calls are refused.
      const content = row.additional_content as Record<string, JsonObject[]>;
      const reordered: JsonObject = {
        ...row,
        tool_calls: shuffled(row.tool_calls as JsonObject[], next),
        additional_content: { output_items: shuffled(content.output_items!, next), content_blocks: shuffled(content.content_blocks!, next) },
      };
      expect(refusedIds(storedAsRun(structuredClone(reordered)))).toEqual(refusedIds(once));
    });
  }

  for (let seed = 1; seed <= 25; seed++) {
    it(`seed ${seed}: P2 a call runs only when its stored record is usable, with exactly the stored arguments`, async () => {
      const row = generated(random(1000 + seed));
      const ran: string[] = [];
      let n = 0;
      const runtime = new AgentRuntime({
        modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['echo'], max_steps: 3 } } }),
        tools: new ToolRegistry().register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(JSON.stringify(args)); return 'ok'; } }),
        client: async (): Promise<LlmResponse> => (n++ > 0 ? { text: 'Done.', finishReason: 'stop' } : {
          text: '', finishReason: 'tool_calls',
          toolCalls: (row.tool_calls as JsonObject[]).map((call) => ({ id: String(call.id), name: 'echo', arguments: call.arguments as JsonObject, ...(typeof call.result_id === 'string' ? { resultId: call.result_id } : {}) })),
          additionalContent: row.additional_content as JsonObject,
        }),
      });
      const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => new Store('durable') }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
      const session = harness.for({ type: 'User', id: 1 }).session(`p2-${seed}`) as unknown as Session;
      await runtime.send(session, 'go');
      const step = (await session.thread().messages()).map((m) => m.message).find((m) => m.type === 'assistant' && Array.isArray(m.tool_calls) && m.tool_calls.length > 0)!;
      const usable = (step.tool_calls as JsonObject[]).filter((call) => call.arguments_malformed !== true).map((call) => JSON.stringify(call.arguments));
      expect([...ran].sort()).toEqual([...usable].sort());
    });
  }
});

describe('a crossed item: what the runtime decides is what is stored', () => {
  it('the usable call that shares a crossed item with a refused call runs exactly when its stored record is usable', async () => {
    const ran: string[] = [];
    let n = 0;
    const runtime = new AgentRuntime({
      modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['echo'], max_steps: 4 } } }),
      tools: new ToolRegistry().register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(JSON.stringify(args)); return 'ok'; } }),
      client: async (): Promise<LlmResponse> => (n++ > 0 ? { text: 'Done.', finishReason: 'stop' } : {
        text: '', finishReason: 'tool_calls',
        toolCalls: [{ id: 'v', name: 'echo', arguments: { a: 1 } }, { id: 'm', name: 'echo', arguments: '{bad' as unknown as JsonObject }],
        additionalContent: { output_items: [{ type: 'function_call', id: 'm', call_id: 'v', name: 'echo', arguments: '{"a":1}' }] },
      }),
    });
    const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => new Store('durable') }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
    const session = harness.for({ type: 'User', id: 1 }).session('s') as unknown as Session;
    await runtime.send(session, 'go');
    const step = (await session.thread().messages()).map((m) => m.message).find((m) => m.type === 'assistant' && Array.isArray(m.tool_calls) && m.tool_calls.length > 0)!;
    // The stored step is already a fixed point.
    expect(storedAsRun(structuredClone(step))).toEqual(step);
    const v = (step.tool_calls as JsonObject[]).find((call) => call.id === 'v')!;
    expect(ran.length).toBe(v.arguments_malformed === true ? 0 : 1);
  });
});
