import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type LlmToolCall,
  type Session,
} from '../src/index.js';

// A response whose tool calls repeat an id within the step (an id, the empty
// id included, or a non-null resultId) is refused when the harness receives
// it: before anything of the step is stored and before any tool runs, gated or
// not. The checks read only what was stored (every byte a store was handed)
// and what ran. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

/** A durable store that keeps every payload it was handed, as bytes. */
class Recording extends MemorySessionStore {
  readonly writes: string[] = [];
  override durability(): 'durable' { return 'durable'; }
  override async put(key: string, payload: JsonObject, ttl: number | null = null): Promise<void> {
    this.writes.push(JSON.stringify(payload));
    await super.put(key, payload, ttl);
  }
}

const modes = new ModeRegistry({
  default: 'guarded',
  modes: { guarded: { system_prompt: 'Careful.', tools: ['echo', 'free'], max_steps: 6, requires_approval: ['echo'] } },
});

interface Rig {
  session: Session;
  agent: AgentRuntime;
  store: Recording;
  requests: LlmRequest[];
  ran: string[];
}

function rig(replies: LlmResponse[]): Rig {
  const store = new Recording();
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), durable: () => store },
    stores: { ephemeral: 'memory', durable: 'durable' },
  });
  const session = harness.for({ type: 'User', id: 1 }).session('receipt');
  const ran: string[] = [];
  const tools = new ToolRegistry()
    .register({ name: 'echo', handle: (args: JsonObject) => { ran.push(`echo:${String(args.n)}`); return 'ok'; } })
    .register({ name: 'free', handle: (args: JsonObject) => { ran.push(`free:${String(args.n)}`); return 'free ok'; } });
  const requests: LlmRequest[] = [];
  const client = async (request: LlmRequest): Promise<LlmResponse> => {
    requests.push(request);
    return replies[requests.length - 1] ?? { text: 'done', finishReason: 'stop' };
  };

  return { session, agent: new AgentRuntime({ client, modes, tools }), store, requests, ran };
}

const call = (name: string, id: string, n: number, resultId?: string): LlmToolCall =>
  ({ id, name, arguments: { n }, ...(resultId === undefined ? {} : { resultId }) });
const step = (calls: LlmToolCall[]): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: calls });

async function refusal(work: Promise<unknown>): Promise<unknown> {
  try { await work; } catch (error) { return error; }
  return null;
}

/** Every stored row in the thread, from the bytes the store holds now. */
function storedRows(store: Recording): JsonObject[] {
  const last = store.writes.filter((bytes) => bytes.includes('"messages"')).at(-1);
  if (last === undefined) return [];
  const messages = (JSON.parse(last) as { messages?: JsonObject[] }).messages ?? [];
  return messages.map((entry) => entry.message as JsonObject);
}

const repeated: [string, LlmToolCall[]][] = [
  ['two gated calls sharing an id', [call('echo', 'c1', 1), call('echo', 'c1', 2)]],
  ['two gated calls sharing the empty id', [call('echo', '', 1), call('echo', '', 2)]],
  ['two ungated calls sharing the empty id', [call('free', '', 1), call('free', '', 2)]],
  ['an ungated and a gated call sharing an id', [call('free', 'dup', 1), call('echo', 'dup', 2)]],
  ['two ungated calls sharing an id', [call('free', 'dup', 1), call('free', 'dup', 2)]],
  ['two calls sharing a result id under distinct ids', [call('free', 'fc_1', 1, 'call_1'), call('echo', 'fc_2', 2, 'call_1')]],
  ['two calls sharing an id under distinct result ids', [call('free', 'fc_1', 1, 'call_1'), call('free', 'fc_1', 2, 'call_2')]],
  // A result pairs with its call by result id, or by id when it has none: two
  // calls whose pairing keys are equal share one result.
  ["one call's result id equal to another call's id, the other with no result id", [call('free', 'x', 1, 'y'), call('echo', 'y', 2)]],
];

describe('a response whose calls repeat an id is refused at receipt', () => {
  const entries: [string, (r: Rig) => Promise<unknown>][] = [
    ['send', (r) => r.agent.send(r.session, 'Weather?')],
    ['sendStructured', (r) => r.agent.sendStructured(r.session, 'Weather?', { type: 'object' })],
    ['streamSteps', async (r) => { const stream = r.agent.streamSteps(r.session, 'Weather?'); for (;;) { if ((await stream.next()).done === true) return; } }],
  ];

  for (const [entry, start] of entries) {
    for (const [name, calls] of repeated) {
      it(`${entry}, ${name}: duplicate_tool_call_id, no tool runs, no step or result is stored, and the next send works`, async () => {
        const r = rig([step(calls)]);

        const error = await refusal(start(r));
        expect(error).toBeInstanceOf(HarnessError);
        expect((error as HarnessError).code).toBe('duplicate_tool_call_id');
        expect(r.ran).toEqual([]);

        // Stored bytes: no assistant row, no tool result row, ever written.
        for (const bytes of r.store.writes) {
          expect(bytes).not.toContain('"type":"assistant"');
          expect(bytes).not.toContain('"type":"tool_result"');
        }
        expect(storedRows(r.store).map((row) => row.type)).toEqual(['user']);

        const next = await r.agent.send(r.session, 'Again?');
        expect(next.finishReason).toBe('stop');
        expect(next.text).toBe('done');
        const sent = JSON.stringify(r.requests.at(-1)!.messages);
        expect(sent).not.toContain('tool_calls":[{');
        expect(sent).toContain('Again?');
        expect(r.ran).toEqual([]);
      });
    }
  }

  it('a later step of the turn that repeats an id is refused: the earlier step stays, nothing of the later one is stored', async () => {
    const r = rig([step([call('free', 'a1', 1)]), step([call('free', 'b1', 2), call('free', 'b1', 3)])]);

    const error = await refusal(r.agent.send(r.session, 'Go'));
    expect((error as HarnessError).code).toBe('duplicate_tool_call_id');
    expect(r.ran).toEqual(['free:1']);
    const rows = storedRows(r.store);
    expect(rows.map((row) => row.type)).toEqual(['user', 'assistant', 'tool_result']);
    expect(JSON.stringify(rows)).not.toContain('"b1"');
  });
});

describe('control: distinct ids are received as before', () => {
  it('distinct ids and distinct result ids run and are stored', async () => {
    const r = rig([step([call('free', 'fc_1', 1, 'call_1'), call('free', 'fc_2', 2, 'call_2')])]);
    const done = await r.agent.send(r.session, 'Go');
    expect(done.finishReason).toBe('stop');
    expect(r.ran).toEqual(['free:1', 'free:2']);
  });

  it("one call's id equal to another call's result id is not a repeat", async () => {
    const r = rig([step([call('free', 'x', 1, 'y'), call('free', 'y', 2, 'z')])]);
    const done = await r.agent.send(r.session, 'Go');
    expect(done.finishReason).toBe('stop');
    expect(r.ran).toEqual(['free:1', 'free:2']);
  });

  it('two calls with a null result id and distinct ids are not a repeat', async () => {
    const r = rig([step([call('free', 'p', 1), call('free', 'q', 2)])]);
    expect((await r.agent.send(r.session, 'Go')).finishReason).toBe('stop');
    expect(r.ran).toEqual(['free:1', 'free:2']);
  });
});

describe('a response whose provider content names other calls than its tool calls is refused at receipt', () => {
  const contents: [string, JsonObject][] = [
    ['OpenAI output_items naming another call', { output_items: [{ type: 'function_call', id: 'fc_other', call_id: 'call_x', name: 'free', arguments: '{"n":1}' }] }],
    ['Anthropic content_blocks naming another call', { content_blocks: [{ type: 'tool_use', id: 'toolu_other', name: 'free', input: { n: 1 } }] }],
    ['OpenAI output_items naming a call id of the step under another tool name', { output_items: [{ type: 'function_call', id: 'f1', call_id: 'c1', name: 'echo', arguments: '{"n":1}' }] }],
    ['Anthropic content_blocks naming a call id of the step under another tool name', { content_blocks: [{ type: 'tool_use', id: 'f1', name: 'echo', input: { n: 1 } }] }],
    ['OpenAI output_items naming a call with other arguments', { output_items: [{ type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: '{"n":9}' }] }],
    ['Anthropic content_blocks naming a call with other input', { content_blocks: [{ type: 'tool_use', id: 'f1', name: 'free', input: { n: 9 } }] }],
    ['OpenAI output_items naming a call under another call_id', { output_items: [{ type: 'function_call', id: 'f1', call_id: 'c_other', name: 'free', arguments: '{"n":1}' }] }],
    ['OpenAI output_items naming one of its calls twice', { output_items: [{ type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: '{"n":1}' }, { type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: '{"n":1}' }] }],
    // A client built on prism-ts sends blocks from the last fallback block on as stored, tool_use included.
    ['Anthropic content_blocks naming another call after a fallback block', { content_blocks: [{ type: 'fallback' }, { type: 'tool_use', id: 'toolu_other', name: 'free', input: { n: 1 } }] }],
    ['Anthropic content_blocks naming another call before a fallback block', { content_blocks: [{ type: 'tool_use', id: 'toolu_other', name: 'free', input: { n: 1 } }, { type: 'fallback' }, { type: 'text', text: 'x' }] }],
    // A result, or a tool item no call of the step stands for, inside the assistant turn.
    ...([
      ['a function_call_output', { type: 'function_call_output', call_id: 'c1', output: 'ok' }],
      ['a custom_tool_call', { type: 'custom_tool_call', id: 'ct_1', call_id: 'c1', name: 'free', input: '1' }],
      ['a custom_tool_call_output', { type: 'custom_tool_call_output', call_id: 'c1', output: 'ok' }],
      ['a computer_call', { type: 'computer_call', id: 'cu_1', call_id: 'c1', action: { type: 'click' } }],
      ['a computer_call_output', { type: 'computer_call_output', call_id: 'c1', output: {} }],
      ['a local_shell_call', { type: 'local_shell_call', id: 'ls_1', call_id: 'c1', action: { type: 'exec' } }],
      ['a local_shell_call_output', { type: 'local_shell_call_output', id: 'ls_1', output: 'x' }],
      ['an mcp_approval_response', { type: 'mcp_approval_response', approval_request_id: 'm1', approve: true }],
    ] as [string, JsonObject][]).map(([kind, item]): [string, JsonObject] => [`OpenAI output_items holding ${kind} beside the step's own items`, { output_items: [
      { type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: '{"n":1}' }, item,
    ] }]),
    ['Anthropic content_blocks holding a tool_result beside the step\'s own block', { content_blocks: [{ type: 'tool_use', id: 'f1', name: 'free', input: { n: 1 } }, { type: 'tool_result', tool_use_id: 'f1', content: 'ok' }] }],
  ];
  for (const [name, additionalContent] of contents) {
    it(`${name}: unreplayable_stored_content, no tool runs, nothing of the step is stored, and the next send works`, async () => {
      const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [call('free', 'f1', 1, 'c1'), call('echo', 'f2', 2, 'c2')], additionalContent }]);
      const error = await refusal(r.agent.send(r.session, 'Weather?'));
      expect((error as HarnessError).code).toBe('unreplayable_stored_content');
      expect(r.ran).toEqual([]);
      for (const bytes of r.store.writes) {
        expect(bytes).not.toContain('"type":"assistant"');
        expect(bytes).not.toContain('"type":"tool_result"');
      }
      const next = await r.agent.send(r.session, 'Again?');
      expect(next.finishReason).toBe('stop');
      expect(JSON.stringify(r.requests.at(-1)!.messages)).not.toContain('other');
    });
  }

  it('control: items the provider ran itself, and their results, beside the step\'s own items are received and run as before', async () => {
    for (const additionalContent of [
      { output_items: [
        { type: 'web_search_call', id: 'ws_1', status: 'completed' }, { type: 'file_search_call', id: 'fs_1' }, { type: 'code_interpreter_call', id: 'ci_1' },
        { type: 'image_generation_call', id: 'ig_1' }, { type: 'mcp_call', id: 'mc_1' }, { type: 'mcp_list_tools', id: 'ml_1' },
        { type: 'reasoning', id: 'rs_1', summary: [] }, { type: 'message', id: 'msg_1', content: [] },
        { type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: '{"n":1}' },
      ] },
      { content_blocks: [
        { type: 'thinking', thinking: 't', signature: 's' }, { type: 'server_tool_use', id: 'srv_1', name: 'web_search', input: {} },
        { type: 'web_search_tool_result', tool_use_id: 'srv_1', content: [] }, { type: 'text', text: 'x' },
        { type: 'tool_use', id: 'f1', name: 'free', input: { n: 1 } },
      ] },
    ]) {
      const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [call('free', 'f1', 1, 'c1')], additionalContent }]);
      expect((await r.agent.send(r.session, 'Go')).finishReason).toBe('stop');
      expect(r.ran).toEqual(['free:1']);
    }
  });

  it('control: provider content naming exactly the tool calls is received, run and stored as before', async () => {
    const additionalContent = { output_items: [
      { type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: '{"n":1}' },
      { type: 'function_call', id: 'f2', call_id: 'c2', name: 'free', arguments: '{"n":2}' },
    ] };
    const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [call('free', 'f1', 1, 'c1'), call('free', 'f2', 2, 'c2')], additionalContent }]);
    expect((await r.agent.send(r.session, 'Go')).finishReason).toBe('stop');
    expect(r.ran).toEqual(['free:1', 'free:2']);
    const step = (r.requests.at(-1)!.messages as JsonObject[]).find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && row.tool_calls.length > 0)!;
    expect(step.additional_content).toEqual(additionalContent);
  });
});

describe('a received item is checked against the call as it will be recorded', () => {
  it('two calls with no result id whose items swap call ids: refused, nothing runs', async () => {
    const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [call('free', 'a', 1), call('free', 'b', 2)], additionalContent: { output_items: [
      { type: 'function_call', id: 'a', call_id: 'b', name: 'free', arguments: '{"n":1}' },
      { type: 'function_call', id: 'b', call_id: 'a', name: 'free', arguments: '{"n":2}' },
    ] } }]);
    expect(((await refusal(r.agent.send(r.session, 'Go'))) as HarnessError).code).toBe('unreplayable_stored_content');
    expect(r.ran).toEqual([]);
  });

  for (const [name, entry] of [
    ['with no call_id', { type: 'function_call', id: 'f1', name: 'free', arguments: '{"n":1}' }],
    ['with an empty call_id', { type: 'function_call', id: 'f1', call_id: '', name: 'free', arguments: '{"n":1}' }],
    ['with a call_id that is not a string', { type: 'function_call', id: 'f1', call_id: 7, name: 'free', arguments: '{"n":1}' }],
  ] as [string, JsonObject][]) {
    it(`an item ${name}, for a call with or without a result id: refused, nothing runs`, async () => {
      for (const resultId of ['c1', undefined]) {
        const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [call('free', 'f1', 1, resultId)], additionalContent: { output_items: [entry] } }]);
        expect(((await refusal(r.agent.send(r.session, 'Go'))) as HarnessError).code).toBe('unreplayable_stored_content');
        expect(r.ran).toEqual([]);
      }
    });
  }

  it('control: items whose call ids are the ids of calls with no result id are received', async () => {
    const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [call('free', 'a', 1), call('free', 'b', 2)], additionalContent: { output_items: [
      { type: 'function_call', id: 'a', call_id: 'a', name: 'free', arguments: '{"n":1}' },
      { type: 'function_call', id: 'b', call_id: 'b', name: 'free', arguments: '{"n":2}' },
    ] } }]);
    expect((await r.agent.send(r.session, 'Go')).finishReason).toBe('stop');
    expect(r.ran).toEqual(['free:1', 'free:2']);
  });

  it('a call whose arguments cannot be read, with an item carrying the same text: refused at receipt, nothing runs, the next send works', async () => {
    const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'f1', name: 'free', arguments: 'not json', resultId: 'c1' } as unknown as LlmToolCall], additionalContent: { output_items: [
      { type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: 'not json' },
    ] } }]);
    expect(((await refusal(r.agent.send(r.session, 'Go'))) as HarnessError).code).toBe('unreplayable_stored_content');
    expect(r.ran).toEqual([]);
    expect((await r.agent.send(r.session, 'Again?')).finishReason).toBe('stop');
  });
});

describe('an item whose arguments the harness reads as none matches a call with none', () => {
  for (const [name, item, args] of [
    ['OpenAI function_call with arguments ""', { type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: '' }, {}],
    ['OpenAI function_call with arguments "{}" for a call given ""', { type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: '{}' }, ''],
    ['Anthropic tool_use with input {} for a call given ""', { type: 'tool_use', id: 'f1', name: 'free', input: {} }, ''],
  ] as [string, JsonObject, JsonObject | string][]) {
    it(`${name}: received, run and sent as stored`, async () => {
      const key = item.type === 'tool_use' ? 'content_blocks' : 'output_items';
      const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'f1', name: 'free', arguments: args, resultId: 'c1' } as LlmToolCall], additionalContent: { [key]: [item] } }]);
      expect((await r.agent.send(r.session, 'Go')).finishReason).toBe('stop');
      expect(r.ran).toHaveLength(1);
    });
  }
});

describe('provider content stored without its tool items, as prism-ts stores it, is received and sent as before', () => {
  // prism-ts keeps a turn's message and reasoning items and leaves its tool
  // items out (they are rebuilt from the calls), so content that names no
  // call, or only some of the calls, is the step's own.
  const shapes: [string, JsonObject][] = [
    ['OpenAI output_items with reasoning and a message, no function_call', { output_items: [{ type: 'reasoning', id: 'rs_1', summary: [] }, { type: 'message', id: 'msg_1', role: 'assistant', content: [{ type: 'output_text', text: 'Looking.' }] }] }],
    ['OpenAI output_items holding one call of two', { output_items: [{ type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: '{"n":1}' }] }],
    ['OpenAI output_items holding both calls, arguments in another key order and spacing', { output_items: [{ type: 'function_call', id: 'f2', call_id: 'c2', name: 'free', arguments: '{ "n" : 2 }' }, { type: 'function_call', id: 'f1', call_id: 'c1', name: 'free', arguments: '{"n":1}' }] }],
    ['Anthropic content_blocks holding one call with its own input', { content_blocks: [{ type: 'text', text: 'Looking.' }, { type: 'tool_use', id: 'f1', name: 'free', input: { n: 1 } }] }],
    ['Anthropic content_blocks with thinking and text, no tool_use', { content_blocks: [{ type: 'thinking', thinking: 'hm', signature: 's' }, { type: 'text', text: 'Looking.' }], thinking: 'hm', thinking_signature: 's' }],
  ];
  for (const [name, additionalContent] of shapes) {
    it(`${name}: the calls run, and the next request sends the content as stored`, async () => {
      const r = rig([{ text: 'Looking.', finishReason: 'tool_calls', toolCalls: [call('free', 'f1', 1, 'c1'), call('free', 'f2', 2, 'c2')], additionalContent }]);
      expect((await r.agent.send(r.session, 'Go')).finishReason).toBe('stop');
      expect(r.ran).toEqual(['free:1', 'free:2']);
      const step = (r.requests.at(-1)!.messages as JsonObject[]).find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && row.tool_calls.length > 0)!;
      expect(step.additional_content).toEqual(additionalContent);
      // And on the send after that, from the stored rows.
      await r.agent.send(r.session, 'Again');
      const again = (r.requests.at(-1)!.messages as JsonObject[]).find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && row.tool_calls.length > 0)!;
      expect(again.additional_content).toEqual(additionalContent);
    });
  }
});
