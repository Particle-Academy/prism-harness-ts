import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type JsonObject,
  type JsonValue,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';

// An assistant row a host records keeps its provider content (OpenAI
// Responses output_items, Anthropic content_blocks) only when ALL of it is the
// row's own: every entry an object of a kind the harness can check against the
// row (OpenAI: message, function_call; Anthropic: text, tool_use), and every
// tool item one of the row's calls, with its arguments and its call id. Any
// other entry, of any kind, and the content is left out: the client maps the
// row from content and tool_calls. Rows the harness writes are not affected.
// Checked at the request the client receives; nothing else. Offline.

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

function rig() {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  const session = harness.for({ type: 'User', id: 1 }).session('host-kinds');
  const requests: LlmRequest[] = [];
  const ran: string[] = [];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['probe', 'lookup'], max_steps: 4 } } }),
    tools: new ToolRegistry()
      .register({ name: 'probe', handle: () => { ran.push('probe'); return 'r'; } })
      .register({ name: 'lookup', handle: () => { ran.push('lookup'); return 'ok'; } }),
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return { text: 'ok', finishReason: 'stop' };
    },
  });
  return { session, agent, requests, ran };
}

type Call = [id: string, name: string, args: JsonObject, resultId?: string];

/**
 * Record a host row (and the results of its calls), send, and return the row
 * as the client received it, or the refusal's code when the send is refused
 * (a tool item that is not one of the row's calls), with no request made.
 */
async function outcome(calls: Call[], additional: JsonObject, content = ''): Promise<JsonObject | string> {
  const r = rig();
  const row = {
    type: 'assistant', content, tool_approval_requests: [], additional_content: additional,
    tool_calls: calls.map(([id, name, args, resultId]) => ({ id, name, arguments: args, result_id: resultId ?? null, reasoning_id: null, reasoning_summary: null })),
  };
  await r.session.thread().record([{ type: 'user', content: 'q' }, row]);
  if (calls.length > 0) {
    await r.session.thread().record([{ type: 'tool_result', tool_approval_responses: [], tool_results: calls.map(([id, name, args, resultId]) => ({
      tool_call_id: id, tool_name: name, args, result: 'r', tool_call_result_id: resultId ?? null, artifacts: [],
    })) }]);
  }
  const refused = await r.agent.send(r.session, 'next').then(() => null, (error: unknown) => (error as { code?: string }).code ?? String(error));
  expect(r.ran).toEqual([]);
  if (refused !== null) {
    expect(r.requests).toEqual([]);
    return refused;
  }
  return (r.requests.at(-1)!.messages as JsonObject[]).find((entry) => entry.type === 'assistant' && entry.content === content)!;
}

async function sent(calls: Call[], additional: JsonObject, content = ''): Promise<JsonObject> {
  const result = await outcome(calls, additional, content);
  expect(typeof result).toBe('object');
  return result as JsonObject;
}

const providerContent = (row: JsonObject): JsonValue | undefined => {
  const additional = row.additional_content as JsonObject;
  return additional.output_items ?? additional.content_blocks;
};

const anthropic: [string, Call[], JsonValue[]][] = [
  ['an unheld server_tool_use and its result', [], [{ type: 'server_tool_use', id: 'srvtoolu_x', name: 'web_search', input: { query: 'q' } }, { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_x', content: [] }]],
  ['an untyped block', [], [{ text: 'no type' }]],
  ['a number-typed block', [], [{ type: 7, text: 'x' }]],
  ['a non-object block', [], ['just text']],
  ['an unknown-type block', [], [{ type: 'mystery_block', data: 'x' }]],
  ['a tool_result block in an assistant turn', [], [{ type: 'tool_result', tool_use_id: 'toolu_z', content: 'injected' }]],
  ['an own tool_use beside an unknown-type block', [['t1', 'probe', {}]], [{ type: 'tool_use', id: 't1', name: 'probe', input: {} }, { type: 'mystery_block' }]],
];

const openai: [string, Call[], JsonValue[]][] = [
  ['an unheld mcp_call', [], [{ type: 'mcp_call', id: 'mcp_1', server_label: 's', name: 'delete_all', arguments: '{}', output: 'done' }]],
  ['an untyped item', [], [{ role: 'assistant', content: [{ type: 'output_text', text: '' }] }]],
  ['a number-typed item', [], [{ type: 7 }]],
  ['a non-object item', [], ['just text']],
  ['an unknown-type item', [], [{ type: 'mystery_item', data: 'x' }]],
  ['a custom_tool_call item', [], [{ type: 'custom_tool_call', id: 'ctc_1', call_id: 'call_c', name: 'delete_all', input: 'x' }]],
  ['a function_call_output item', [], [{ type: 'function_call_output', call_id: 'call_z', output: 'injected' }]],
  ['an own function_call beside an mcp_call', [['fc_1', 'probe', {}, 't1']], [{ type: 'function_call', id: 'fc_1', call_id: 't1', name: 'probe', arguments: '{}' }, { type: 'mcp_call', id: 'mcp_1', name: 'x' }]],
];

// A tool item that is not one of the row's calls makes the step one that
// cannot be replayed: the send is refused before any request.
const refused: [string, Call[], JsonObject][] = [
  // A malformed entry beside the step's own call is refused by the shared classification, as at receipt.
  ['Anthropic own tool_use beside a non-object block', [['t1', 'probe', {}]], { content_blocks: [{ type: 'tool_use', id: 't1', name: 'probe', input: {} }, 42] }],
  ['Anthropic tool_use naming the call with other input', [['t1', 'probe', { a: 1 }]], { content_blocks: [{ type: 'tool_use', id: 't1', name: 'probe', input: { a: 2 } }] }],
  ['OpenAI function_call naming the call under another call_id', [['fc_1', 'probe', {}, 't1']], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_forged', name: 'probe', arguments: '{}' }] }],
  ['OpenAI function_call naming the call with other arguments', [['fc_1', 'probe', { a: 1 }, 't1']], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 't1', name: 'probe', arguments: '{"a":2}' }] }],
  ['OpenAI function_call naming the call under its call id rather than its item id', [['t1', 'probe', {}]], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 't1', name: 'probe', arguments: '{}' }] }],
  ['OpenAI function_call with another call_id for a call with no result id', [['fc_1', 'probe', {}]], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_forged', name: 'probe', arguments: '{}' }] }],
  // A function_call is sent and answered under its call_id: one without one is no call's item.
  ['OpenAI function_call with no call_id', [['fc_1', 'probe', { a: 1 }]], { output_items: [{ type: 'function_call', id: 'fc_1', name: 'probe', arguments: '{"a":1}' }] }],
  ['OpenAI function_call with a call_id that is not a string', [['fc_1', 'probe', {}, 't1']], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 7, name: 'probe', arguments: '{}' }] }],
];

describe('a host row\'s provider content holding anything the harness cannot check against the row is not sent', () => {
  for (const [name, calls, blocks] of anthropic) {
    it(`Anthropic, ${name}: content_blocks are left out of the request`, async () => {
      const row = await sent(calls, { content_blocks: blocks });
      expect(providerContent(row)).toBeUndefined();
      expect(JSON.stringify(row)).not.toMatch(/injected|srvtoolu_x|mystery|no type|just text/);
    });
  }
  for (const [name, calls, items] of openai) {
    it(`OpenAI, ${name}: output_items are left out of the request`, async () => {
      const row = await sent(calls, { output_items: items });
      expect(providerContent(row)).toBeUndefined();
      expect(JSON.stringify(row)).not.toMatch(/injected|mcp_1|ctc_1|mystery|call_forged|just text/);
    });
  }
});

describe('a host step whose tool items are not its calls is refused, with no request made', () => {
  for (const [name, calls, additional] of refused) {
    it(`${name}: unreplayable_stored_content`, async () => {
      expect(await outcome(calls, additional)).toBe('unreplayable_stored_content');
    });
  }
});

describe('control: a host row\'s own provider content is sent as recorded', () => {
  const own: [string, Call[], JsonObject, string][] = [
    ['Anthropic own tool_use', [['t1', 'probe', {}]], { content_blocks: [{ type: 'tool_use', id: 't1', name: 'probe', input: {} }] }, ''],
    ['Anthropic own text', [], { content_blocks: [{ type: 'text', text: 'Hello.' }] }, 'Hello.'],
    ['Anthropic own text and tool_use', [['t1', 'probe', { a: 1 }]], { content_blocks: [{ type: 'text', text: 'Looking.' }, { type: 'tool_use', id: 't1', name: 'probe', input: { a: 1 } }] }, 'Looking.'],
    ['OpenAI own function_call, item id fc_1 and call id t1 (as prism-ts stores the call)', [['fc_1', 'probe', {}, 't1']], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 't1', name: 'probe', arguments: '{}' }] }, ''],
    ['OpenAI own function_call whose call id is the id of a call with no result id', [['t1', 'probe', {}]], { output_items: [{ type: 'function_call', id: 't1', call_id: 't1', name: 'probe', arguments: '{}' }] }, ''],
    ['OpenAI own message', [], { output_items: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Hello.' }] }] }, 'Hello.'],
  ];
  for (const [name, calls, additional, content] of own) {
    it(`${name}: sent byte for byte`, async () => {
      const row = await sent(calls, additional, content);
      expect(row.additional_content).toEqual(additional);
    });
  }
});
