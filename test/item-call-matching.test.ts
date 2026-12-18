import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type JsonObject,
  type LlmResponse,
  type LlmToolCall,
} from '../src/index.js';

// A replayed provider item (an Anthropic tool_use block, a Responses
// function_call item) holds a call only when it carries that call's id (a
// Responses item: its call_id), its tool name and its arguments. No item is
// tied to a call by its position. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const RAW = '{"city": "Par';

let counter = 0;
function rig(steps: LlmResponse[]) {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  counter += 1;
  const session = harness.for({ type: 'User', id: 1 }).session(`items-${counter}`);
  const ran: JsonObject[] = [];
  const requests: JsonObject[][] = [];
  const queue = [...steps];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'W.', tools: ['weather', 'forecast'], max_steps: 6 } } }),
    tools: new ToolRegistry()
      .register({ name: 'weather', handle: (args: JsonObject) => { ran.push(args); return `weather ${String(args.city)}`; } })
      .register({ name: 'forecast', handle: (args: JsonObject) => { ran.push(args); return `forecast ${String(args.city)}`; } }),
    client: async (request): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request.messages)) as JsonObject[]);
      return queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
    },
  });
  return { session, agent, ran, requests };
}

const stored = async (r: ReturnType<typeof rig>): Promise<JsonObject[]> => (await r.session.thread().messages()).map((entry) => entry.message);

/** Each replayed item on the wire states the tool and arguments of the call sent under its id (a Responses item: its call_id). */
function expectItemsWithTheirCalls(messages: readonly JsonObject[]): void {
  for (const row of messages) {
    if (row.type !== 'assistant' || !Array.isArray(row.tool_calls)) continue;
    const calls = row.tool_calls as JsonObject[];
    const additional = (row.additional_content ?? {}) as JsonObject;
    for (const block of (additional.content_blocks ?? []) as JsonObject[]) {
      if (block.type !== 'tool_use') continue;
      const own = calls.filter((call) => call.id === block.id);
      expect(own, `block ${String(block.id)}`).toHaveLength(1);
      expect([block.name, block.input]).toEqual([own[0]!.name, own[0]!.arguments]);
    }
    for (const item of (additional.output_items ?? []) as JsonObject[]) {
      if (item.type !== 'function_call') continue;
      const own = calls.filter((call) => call.id === item.id);
      expect(own, `item ${String(item.id)}`).toHaveLength(1);
      expect(item.call_id, `item ${String(item.id)}'s call_id`).toBe(own[0]!.result_id ?? own[0]!.id);
      expect(item.name).toBe(own[0]!.name);
      const args = item.arguments === ']' ? ']' : JSON.parse(item.arguments as string);
      expect(args).toEqual(own[0]!.arguments);
    }
  }
}

describe('one model turn, two calls under one provider id, one of them with arguments that do not decode', () => {
  const turns: [string, () => LlmResponse][] = [
    ['Anthropic content_blocks', () => ({
      text: '', finishReason: 'tool_calls',
      toolCalls: [{ id: 'm1', name: 'weather', arguments: { city: 'Paris' } }, { id: 'm1', name: 'weather', arguments: RAW as unknown as JsonObject }],
      additionalContent: { content_blocks: [{ type: 'tool_use', id: 'm1', name: 'weather', input: { city: 'Paris' } }, { type: 'tool_use', id: 'm1', name: 'weather', input: RAW }] },
    })],
    ['Responses output_items', () => ({
      text: '', finishReason: 'tool_calls',
      toolCalls: [{ id: 'fc_1', name: 'weather', arguments: { city: 'Paris' }, resultId: 'm1' }, { id: 'fc_2', name: 'weather', arguments: RAW as unknown as JsonObject, resultId: 'm1' }],
      additionalContent: { output_items: [
        { type: 'function_call', id: 'fc_1', call_id: 'm1', name: 'weather', arguments: '{"city":"Paris"}', status: 'completed' },
        { type: 'function_call', id: 'fc_2', call_id: 'm1', name: 'weather', arguments: RAW, status: 'completed' },
      ] },
    })],
  ];

  for (const [title, turn] of turns) {
    it(`${title}: only the malformed call is sealed; the valid call keeps its arguments, as does its item`, async () => {
      const r = rig([turn()]);
      await r.agent.send(r.session, 'Paris?');
      const step = (await stored(r)).find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).length > 0)!;
      const calls = step.tool_calls as JsonObject[];
      expect(calls.map((call) => [call.arguments, call.arguments_malformed === true])).toEqual([[{ city: 'Paris' }, false], [']', true]]);
      const additional = step.additional_content as JsonObject;
      const items = (additional.content_blocks ?? additional.output_items) as JsonObject[];
      expect(items.map((item) => item.input ?? item.arguments)).toEqual(title.startsWith('Anthropic') ? [{ city: 'Paris' }, ']'] : ['{"city":"Paris"}', ']']);
      expect(JSON.stringify(await stored(r))).not.toContain(RAW);
      expect(r.ran.every((args) => args.city === 'Paris')).toBe(true);
      for (const request of r.requests) expectItemsWithTheirCalls(request);
    });
  }
});

describe('a Responses call with no call_id of its own, renamed on the wire', () => {
  it('its function_call item is sent with the call\u2019s wire id as both its id and its call_id', async () => {
    const turn = (city: string): LlmResponse => ({
      text: '', finishReason: 'tool_calls',
      toolCalls: [{ id: 'c1', name: 'weather', arguments: { city } }],
      additionalContent: { output_items: [{ type: 'function_call', id: 'c1', call_id: 'c1', name: 'weather', arguments: JSON.stringify({ city }), status: 'completed' }] },
    });
    const r = rig([turn('Paris'), turn('Rome')]);
    await r.agent.send(r.session, 'Paris, then Rome?');
    const last = r.requests.at(-1)!;
    const items = last.filter((row) => row.type === 'assistant').flatMap((row) => (((row.additional_content ?? {}) as JsonObject).output_items ?? []) as JsonObject[]);
    expect(items.map((item) => [item.id, item.call_id])).toEqual([['c1', 'c1'], ['c1_1', 'c1_1']]);
    expectItemsWithTheirCalls(last);
  });
});

describe('an item holds a call only by its id, tool name and arguments, never by position', () => {
  const host = (calls: [string, string, string][], blocks: JsonObject[]): JsonObject => ({
    type: 'assistant', content: '',
    tool_calls: calls.map(([id, name, city]) => ({ id, name, arguments: { city }, result_id: null, reasoning_id: null, reasoning_summary: null })),
    additional_content: { content_blocks: blocks }, tool_approval_requests: [],
  });
  const answers = (entries: [string, string, string][]): JsonObject => ({ type: 'tool_result', tool_results: entries.map(([id, name, city]) => ({ tool_call_id: id, tool_name: name, args: { city }, result: `${name} ${city}`, tool_call_result_id: null, artifacts: [] })), tool_approval_responses: [] });
  const block = (id: string, name: string | null, city: string): JsonObject => ({ type: 'tool_use', id, ...(name === null ? {} : { name }), input: { city } });

  it('same-id calls whose blocks are stored in the other order: each block keeps its own arguments and is sent with the call it states', async () => {
    const r = rig([]);
    const calls: [string, string, string][] = [['c1', 'weather', 'Paris'], ['c1', 'weather', 'Rome']];
    await r.session.thread().record([{ type: 'user', content: 'Paris and Rome?' }, host(calls, [block('c1', 'weather', 'Rome'), block('c1', 'weather', 'Paris')]), answers(calls)]);
    const row = (await stored(r)).find((entry) => entry.type === 'assistant')!;
    expect(((row.additional_content as JsonObject).content_blocks as JsonObject[]).map((entry) => entry.input)).toEqual([{ city: 'Rome' }, { city: 'Paris' }]);
    await r.agent.send(r.session, 'next');
    const sent = r.requests[0]!.find((entry) => entry.type === 'assistant')!;
    expect(((sent.additional_content as JsonObject).content_blocks as JsonObject[]).map((entry) => [entry.id, entry.input])).toEqual([['c1_1', { city: 'Rome' }], ['c1', { city: 'Paris' }]]);
    expectItemsWithTheirCalls(r.requests[0]!);
  });

  it('a stored block that holds no call, under the id of a call of its row: the request is refused and nothing is sent', async () => {
    const r = rig([]);
    await r.session.thread().record([{ type: 'user', content: 'Paris?' }, host([['c1', 'weather', 'Paris']], [block('c1', 'weather', 'Paris'), block('c1', 'weather', 'Rome')]), answers([['c1', 'weather', 'Paris']])]);
    await expect(r.agent.send(r.session, 'next')).rejects.toMatchObject({ code: 'duplicate_tool_call_id' });
    expect(r.requests).toEqual([]);
    const row = (await stored(r)).find((entry) => entry.type === 'assistant')!;
    expect(((row.additional_content as JsonObject).content_blocks as JsonObject[]).map((entry) => entry.input)).toEqual([{ city: 'Paris' }, { city: 'Rome' }]);
  });

  // A block with no tool name differs from its call's name, as another name does.
  for (const [title, name, code] of [['no tool name', null, 'unreplayable_stored_content'], ['another tool name', 'forecast', 'unreplayable_stored_content']] as const) {
    it(`a block with ${title} does not hold the named call with its id: the next request is refused (${code})`, async () => {
      const r = rig([{
        text: '', finishReason: 'tool_calls',
        toolCalls: [{ id: 'c1', name: 'weather', arguments: { city: 'Paris' } } as LlmToolCall],
        additionalContent: { content_blocks: [block('c1', name, 'Paris')] },
      }]);
      await expect(r.agent.send(r.session, 'Paris?')).rejects.toMatchObject({ code });
      expect(r.requests).toHaveLength(1);
    });
  }
});

describe('a stored item under a call\u2019s id that does not hold it: the tool name decides first, and nothing is sent', () => {
  const host = (blocks: JsonObject[], items: JsonObject[] = []): JsonObject => ({
    type: 'assistant', content: '',
    tool_calls: [{ id: 'c1', name: 'weather', arguments: { city: 'Paris' }, result_id: null, reasoning_id: null, reasoning_summary: null }],
    additional_content: { ...(blocks.length === 0 ? {} : { content_blocks: blocks }), ...(items.length === 0 ? {} : { output_items: items }) },
    tool_approval_requests: [],
  });
  const answer: JsonObject = { type: 'tool_result', tool_results: [{ tool_call_id: 'c1', tool_name: 'weather', args: { city: 'Paris' }, result: 'weather Paris', tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [] };
  const cases: [string, JsonObject, string][] = [
    ['another tool name, the same arguments', { type: 'tool_use', id: 'c1', name: 'forecast', input: { city: 'Paris' } }, 'unreplayable_stored_content'],
    ['the same tool name, other arguments', { type: 'tool_use', id: 'c1', name: 'weather', input: { city: 'Rome' } }, 'duplicate_tool_call_id'],
    ['another tool name and other arguments', { type: 'tool_use', id: 'c1', name: 'forecast', input: { city: 'Rome' } }, 'unreplayable_stored_content'],
    ['a Responses item: another tool name, the same arguments', { type: 'function_call', id: 'c1', call_id: 'c1', name: 'forecast', arguments: '{"city":"Paris"}' }, 'unreplayable_stored_content'],
    ['a Responses item: the same tool name, other arguments', { type: 'function_call', id: 'c1', call_id: 'c1', name: 'weather', arguments: '{"city":"Rome"}' }, 'duplicate_tool_call_id'],
    // A missing or non-string tool name differs from the call's, whatever the arguments.
    ['no tool name, the same arguments', { type: 'tool_use', id: 'c1', input: { city: 'Paris' } }, 'unreplayable_stored_content'],
    ['no tool name, other arguments', { type: 'tool_use', id: 'c1', input: { city: 'Rome' } }, 'unreplayable_stored_content'],
    ['a tool name that is not text', { type: 'tool_use', id: 'c1', name: 7, input: { city: 'Paris' } }, 'unreplayable_stored_content'],
    ['a Responses item: no tool name, the same arguments', { type: 'function_call', id: 'c1', call_id: 'c1', arguments: '{"city":"Paris"}' }, 'unreplayable_stored_content'],
    ['a Responses item: a tool name that is not text', { type: 'function_call', id: 'c1', call_id: 'c1', name: null, arguments: '{"city":"Rome"}' }, 'unreplayable_stored_content'],
  ];

  for (const [title, item, code] of cases) {
    it(`${title}: ${code}`, async () => {
      const r = rig([]);
      const row = item.type === 'tool_use' ? host([item]) : host([], [item]);
      await r.session.thread().record([{ type: 'user', content: 'Paris?' }, row, answer]);
      await expect(r.agent.send(r.session, 'next')).rejects.toMatchObject({ code });
      expect(r.requests).toEqual([]);
    });
  }

  it('a model turn whose block names another tool than its call: the next request is refused unreplayable_stored_content', async () => {
    const r = rig([{
      text: '', finishReason: 'tool_calls',
      toolCalls: [{ id: 'c1', name: 'weather', arguments: { city: 'Paris' } } as LlmToolCall],
      additionalContent: { content_blocks: [{ type: 'tool_use', id: 'c1', name: 'forecast', input: { city: 'Paris' } }] },
    }]);
    await expect(r.agent.send(r.session, 'Paris?')).rejects.toMatchObject({ code: 'unreplayable_stored_content' });
    expect(r.requests).toHaveLength(1);
  });
});
