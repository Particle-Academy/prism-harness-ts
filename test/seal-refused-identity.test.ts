import { existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type JsonValue,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// An item that names a refused call is stored with its identity keys and the
// one argument field its exact type carries. The identity keys (type, id,
// call_id, name, status, tool_use_id: the keys core reads to replay or pair a
// stored entry) are written out here by hand (an oracle on the stored bytes,
// not a copy of the rule): every one of them is kept as given; `input` on a
// tool_use, server_tool_use or mcp_tool_use and `arguments` on a
// function_call are the STRING "]" (never an object); every other key is
// dropped at every depth. A row stored that way is then
// sent again through the real prism-ts request maps (Anthropic, OpenAI
// Responses, OpenAI chat completions, Mistral), which must not refuse it.
// Offline: no request leaves the process.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const RAW = 'RAWSECRET{"city": "Par';
const MARK = 'RAWSECRET';

/** The identity keys an item naming a refused call keeps, as given. */
const IDENTITY_KEYS = ['type', 'id', 'call_id', 'name', 'status', 'tool_use_id'] as const;

class Recording extends MemorySessionStore {
  readonly kept: string[] = [];
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    this.kept.push(`${key} ${JSON.stringify(payload)}`);
    return super.put(key, payload, ttl);
  }
}

function harness() {
  const durable = new Recording('durable');
  const ephemeral = new Recording('volatile');
  const h = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } });
  const session = (): Session => h.for({ type: 'User', id: 1 }).session('identity') as unknown as Session;
  return { session, held: () => [...durable.kept, ...ephemeral.kept] };
}

/** A host row recorded through thread().record, read back, and every byte stored. */
async function recorded(calls: JsonObject[], content: JsonObject): Promise<{ row: JsonObject; held: string[] }> {
  const { session, held } = harness();
  await session().thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: calls, additional_content: content, tool_approval_requests: [] }]);
  const row = (await session().thread().messages()).map(({ message }) => message).find((message) => message.type === 'assistant')!;
  return { row, held: held() };
}

const call = (id: string, resultId: string | null, args: unknown, name = 'echo'): JsonObject => ({ id, result_id: resultId, name, arguments: args as JsonObject });
const withMark = (held: readonly string[]): string[] => held.filter((entry) => entry.includes(MARK));

describe('an item naming a refused call keeps only its identity and its sealed arguments', () => {
  for (const key of IDENTITY_KEYS) {
    it(`the identity key ${key} is kept as given in the stored form`, async () => {
      const value = key === 'id' ? 'fc_1' : `kept-${key}`;
      const { row, held } = await recorded([call('fc_1', 'call_1', RAW)], {
        output_items: [{ id: 'fc_1', [key]: value, input: RAW, raw_text: RAW, meta: { note: RAW } }],
      });
      expect((row.additional_content as JsonObject).output_items).toEqual([{ id: 'fc_1', [key]: value }]);
      expect(withMark(held)).toEqual([]);
    });
  }

  it('every identity key at once is kept; a key off the list (a provider-specific id such as toolUseId) is dropped', async () => {
    const { row, held } = await recorded([call('fc_1', 'call_1', RAW), call('tu_1', null, RAW)], {
      output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', status: 'completed', tool_use_id: 'fc_1', toolUseId: 'fc_1', arguments: RAW, raw_text: RAW }],
      content_blocks: [{ toolUse: { toolUseId: 'tu_1', name: 'echo', input: { city: RAW }, raw_text: RAW } }],
    });
    expect(row.additional_content).toEqual({
      output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', status: 'completed', tool_use_id: 'fc_1', arguments: ']' }],
      content_blocks: [{ toolUse: { name: 'echo' } }],
    });
    expect(withMark(held)).toEqual([]);
  });

  it('every other key is dropped at every depth, raw_text included, in the lists and under any other key', async () => {
    const { row, held } = await recorded([call('fc_1', 'call_1', RAW)], {
      output_items: [{
        type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW,
        raw_text: RAW, cache: RAW, index: 0, strict: true, empty: null,
        meta: { input: RAW, deeper: [{ raw_text: RAW }, RAW] },
        nested: { id: 'w', arguments: RAW, raw_text: RAW },
        function: { name: 'echo', arguments: RAW, strict: true, raw_text: RAW },
      }],
      tool_calls: [{ id: 'fc_1', type: 'function', index: 0, function: { name: 'echo', arguments: RAW, strict: true }, raw_text: RAW }],
      content_blocks: [{ type: 'tool_use', id: 'call_1', name: 'echo', input: { city: RAW }, cache_control: { type: 'ephemeral' }, raw_text: RAW }],
      raw_response: { id: 'resp_1', output: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', arguments: RAW, raw_text: RAW, meta: { x: RAW } }] },
      message: { type: 'message', content: [{ type: 'function', id: 'fc_1', function: { name: 'echo', arguments: RAW, strict: true }, raw_text: RAW }] },
    });
    expect(row.additional_content).toEqual({
      output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: ']' }],
      tool_calls: [{ id: 'fc_1', type: 'function' }],
      content_blocks: [{ type: 'tool_use', id: 'call_1', name: 'echo', input: ']' }],
      raw_response: { id: 'resp_1', output: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', arguments: ']' }] },
      message: { type: 'message', content: [{ type: 'function', id: 'fc_1' }] },
    });
    expect(row.tool_calls).toMatchObject([{ id: 'fc_1', arguments: ']', arguments_malformed: true }]);
    expect(withMark(held)).toEqual([]);
  });

  it('an object naming a refused call and a usable one refuses both, so the row seals to itself', async () => {
    const first = await recorded([call('fc_1', 'call_1', RAW), call('fc_2', 'call_2', { x: 1 }, 'ping')], {
      output_items: [
        { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW },
        { type: 'function_call', id: 'fc_2', call_id: 'call_2', name: 'ping', arguments: '{"x":1}', related: { call: 'call_1' } },
      ],
    });
    const content = first.row.additional_content as JsonObject;
    expect(content.output_items).toEqual([
      { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: ']' },
      { type: 'function_call', id: 'fc_2', call_id: 'call_2', name: 'ping', arguments: ']' },
    ]);
    expect(first.row.tool_calls).toMatchObject([
      { id: 'fc_1', arguments: ']', arguments_malformed: true },
      { id: 'fc_2', arguments: ']', arguments_malformed: true },
    ]);
    const again = await recorded(first.row.tool_calls as JsonObject[], content);
    expect(again.row.additional_content).toEqual(content);
    expect(again.row.tool_calls).toEqual(first.row.tool_calls);
  });

  it('the type is matched exactly: a relabelled Function_Call naming a refused call keeps its identity keys only, no argument field (stored bytes)', async () => {
    const raw = 'RAW-TEXT not json {';
    const { row, held } = await recorded([{ id: 'fc_1', name: 'clock', arguments: raw as unknown as JsonObject, result_id: 'call_1' }], {
      output_items: [
        { id: 'fc_1', type: 'Function_Call', status: 'completed', call_id: 'call_1', name: 'clock', arguments: raw, input: raw },
        { id: 'ctc_other', type: 'custom_tool_call', call_id: 'call_other', name: 'grammar', input: 'free text kept { [ as written' },
      ],
    });
    expect(JSON.stringify(row.additional_content)).toBe('{"output_items":[{"id":"fc_1","type":"Function_Call","status":"completed","call_id":"call_1","name":"clock"},{"id":"ctc_other","type":"custom_tool_call","call_id":"call_other","name":"grammar","input":"free text kept { [ as written"}]}');
    expect(held.filter((entry) => entry.includes('RAW-TEXT'))).toEqual([]);
  });

  it('a row whose calls all run is stored exactly as written, identity-like keys and all', async () => {
    const content = { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: '{"x":1}', raw_text: 'kept', meta: { note: 'kept' } }] };
    const { row } = await recorded([call('fc_1', 'call_1', { x: 1 })], content);
    expect(row.additional_content).toEqual(content);
  });
});

// prism-ts, read from its source: PRISM_TS_ROOT, or the sibling checkout of
// the workspace this repository sits in. CI checks it out at a pinned commit.
const here = dirname(fileURLToPath(import.meta.url));
const coreRoot = process.env.PRISM_TS_ROOT ?? resolve(here, '../../prism-ts');

type Core = {
  messageFromObject: (object: JsonObject) => { type: string };
  anthropic: (messages: readonly unknown[]) => JsonValue[];
  responses: (messages: readonly unknown[], system: readonly unknown[]) => JsonValue[];
  chat: (messages: readonly unknown[], system: readonly unknown[]) => JsonObject[];
  mistral: (messages: readonly unknown[], system: readonly unknown[]) => JsonObject[];
};

async function core(): Promise<Core> {
  if (!existsSync(resolve(coreRoot, 'src/index.ts'))) throw new Error(`prism-ts source not found at ${coreRoot}; set PRISM_TS_ROOT.`);
  const load = async (path: string): Promise<Record<string, unknown>> => import(pathToFileURL(resolve(coreRoot, path)).href) as Promise<Record<string, unknown>>;
  const [messages, anthropic, responses, chat, mistral] = await Promise.all([
    load('src/value-objects/messages/index.ts'),
    load('src/providers/anthropic/maps/message-map.ts'),
    load('src/providers/openai/maps/message-map.ts'),
    load('src/providers/openai/chat-completions/maps.ts'),
    load('src/providers/mistral/maps/message-map.ts'),
  ]);
  return {
    messageFromObject: messages.messageFromObject as Core['messageFromObject'],
    anthropic: anthropic.mapMessages as Core['anthropic'],
    responses: responses.mapMessages as Core['responses'],
    chat: chat.mapChatMessages as Core['chat'],
    mistral: mistral.mapMessages as Core['mistral'],
  };
}

/** A refused call as each provider returned it, with keys beyond its identity, and as it is stored. */
const CHAT_RETURNED = { id: 'call_1', type: 'function', index: 0, function: { name: 'echo', arguments: RAW, strict: true }, raw_text: RAW };
const CHAT_STORED = { id: 'call_1', type: 'function' };
const REPLAYED: Record<string, { list: string; resultId: string | null; id: string; returned: JsonObject; stored: JsonObject; send: (c: Core, messages: unknown[], system: unknown[]) => JsonValue }> = {
  anthropic: {
    list: 'content_blocks', id: 'toolu_1', resultId: null,
    returned: { type: 'tool_use', id: 'toolu_1', name: 'echo', input: RAW, cache: RAW, raw_text: RAW },
    stored: { type: 'tool_use', id: 'toolu_1', name: 'echo', input: ']' },
    send: (c, messages) => c.anthropic(messages),
  },
  'openai responses': {
    list: 'output_items', id: 'fc_1', resultId: 'call_1',
    returned: { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', status: 'completed', arguments: RAW, raw_text: RAW },
    stored: { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', status: 'completed', arguments: ']' },
    send: (c, messages, system) => c.responses(messages, system),
  },
  'openai chat completions': {
    list: 'tool_calls', id: 'call_1', resultId: null, returned: CHAT_RETURNED, stored: CHAT_STORED,
    send: (c, messages, system) => c.chat(messages, system),
  },
  mistral: {
    list: 'tool_calls', id: 'call_1', resultId: null, returned: CHAT_RETURNED, stored: CHAT_STORED,
    send: (c, messages, system) => c.mistral(messages, system),
  },
};

describe('a sealed row is sent again through core under its own id', () => {
  for (const [provider, shape] of Object.entries(REPLAYED)) {
    it(`${provider}: core maps the stored row without refusing it, under the call's own id, and none of its raw text`, async () => {
      const c = await core();
      const queue: LlmResponse[] = [
        { text: '', finishReason: 'tool_calls', toolCalls: [{ id: shape.id, resultId: shape.resultId, name: 'echo', arguments: RAW as unknown as JsonObject }], additionalContent: { [shape.list]: [shape.returned] } },
        { text: 'Done.', finishReason: 'stop' },
      ];
      const requests: JsonObject[][] = [];
      const ran: JsonObject[] = [];
      const tools = new ToolRegistry().register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(args); return 'ok'; } }, 'seal-test');
      const runtime = new AgentRuntime({
        modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['echo'], max_steps: 4, requires_approval: [] } } }),
        tools,
        client: async (request: { messages: readonly JsonObject[] }) => {
          requests.push(JSON.parse(JSON.stringify(request.messages)) as JsonObject[]);
          return queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
        },
      } as ConstructorParameters<typeof AgentRuntime>[0]);
      const { session, held } = harness();
      await runtime.send(session(), 'go');
      expect(ran).toEqual([]);

      const step = (await session().thread().messages()).map(({ message }) => message).find((message) => message.type === 'assistant' && Array.isArray(message.tool_calls) && message.tool_calls.length > 0)!;
      expect((step.additional_content as JsonObject)[shape.list]).toEqual([shape.stored]);
      expect(withMark(held())).toEqual([]);

      const sent = requests[1]!;
      expect(JSON.stringify(sent)).not.toContain(MARK);
      const messages = sent.map((row) => c.messageFromObject(row));
      const body = shape.send(c, messages.filter((m) => m.type !== 'system'), messages.filter((m) => m.type === 'system'));
      const text = JSON.stringify(body);
      expect(text).toContain(JSON.stringify(shape.id));
      expect(text).not.toContain(MARK);
    });
  }

  // A call refused with the one beside it (an item of it names the refused
  // call) carries real, readable arguments; they must never reach the wire.
  const SECRET = 'SECRETCITY';
  const BESIDE: Record<string, { list: string; first: JsonObject; second: JsonObject }> = {
    anthropic: { list: 'content_blocks', first: { type: 'tool_use', id: 'toolu_1', name: 'echo', input: RAW }, second: { type: 'tool_use', id: 'toolu_2', name: 'echo', input: { city: SECRET }, related: 'toolu_1' } },
    'openai responses': { list: 'output_items', first: { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW }, second: { type: 'function_call', id: 'fc_2', call_id: 'call_2', name: 'echo', arguments: `{"city":"${SECRET}"}`, related: 'call_1' } },
    'openai chat completions': { list: 'tool_calls', first: { id: 'call_1', type: 'function', function: { name: 'echo', arguments: RAW } }, second: { id: 'call_2', type: 'function', function: { name: 'echo', arguments: `{"city":"${SECRET}"}` }, related: 'call_1' } },
    mistral: { list: 'tool_calls', first: { id: 'call_1', type: 'function', function: { name: 'echo', arguments: RAW } }, second: { id: 'call_2', type: 'function', function: { name: 'echo', arguments: `{"city":"${SECRET}"}` }, related: 'call_1' } },
  };
  for (const [provider, shape] of Object.entries(BESIDE)) {
    it(`${provider}: a call refused beside it never sends its real arguments`, async () => {
      const c = await core();
      const first = shape.list === 'output_items' ? { id: 'fc_1', resultId: 'call_1' } : { id: String(shape.first.id), resultId: null };
      const second = shape.list === 'output_items' ? { id: 'fc_2', resultId: 'call_2' } : { id: String(shape.second.id), resultId: null };
      const queue: LlmResponse[] = [
        { text: '', finishReason: 'tool_calls', toolCalls: [
          { ...first, name: 'echo', arguments: RAW as unknown as JsonObject },
          { ...second, name: 'echo', arguments: { city: SECRET } },
        ], additionalContent: { [shape.list]: [shape.first, shape.second] } },
        { text: 'Done.', finishReason: 'stop' },
      ];
      const requests: JsonObject[][] = [];
      const ran: JsonObject[] = [];
      const tools = new ToolRegistry().register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(args); return 'ok'; } }, 'seal-test');
      const runtime = new AgentRuntime({
        modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['echo'], max_steps: 4, requires_approval: [] } } }),
        tools,
        client: async (request: { messages: readonly JsonObject[] }) => {
          requests.push(JSON.parse(JSON.stringify(request.messages)) as JsonObject[]);
          return queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
        },
      } as ConstructorParameters<typeof AgentRuntime>[0]);
      const { session, held } = harness();
      await runtime.send(session(), 'go');
      expect(ran).toEqual([]);
      const step = (await session().thread().messages()).map(({ message }) => message).find((message) => message.type === 'assistant' && Array.isArray(message.tool_calls) && message.tool_calls.length > 0)!;
      expect(step.tool_calls).toMatchObject([{ id: first.id, arguments: ']', arguments_malformed: true }, { id: second.id, name: 'echo', arguments: ']', arguments_malformed: true }]);
      expect(held().filter((entry) => entry.includes(SECRET) || entry.includes(MARK))).toEqual([]);

      const sent = requests[1]!;
      const messages = sent.map((row) => c.messageFromObject(row));
      const send = REPLAYED[provider]!.send;
      const text = JSON.stringify(send(c, messages.filter((m) => m.type !== 'system'), messages.filter((m) => m.type === 'system')));
      expect(text).toContain(JSON.stringify(second.id));
      expect(text).not.toContain(SECRET);
      expect(text).not.toContain(MARK);
    });
  }
});

// A store that keeps every payload it is handed as the very object, read
// only at the end: what a store that holds live values would persist.
class LiveStore extends MemorySessionStore {
  readonly payloads: JsonObject[] = [];
  override durability(): Durability { return 'durable'; }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    this.payloads.push(payload);
    return super.put(key, payload, ttl);
  }
}

async function runOnce(toolCalls: LlmResponse['toolCalls'], additionalContent: JsonObject): Promise<{ step: JsonObject; requests: JsonObject[][]; persisted: () => string; ran: JsonObject[] }> {
  const live = new LiveStore();
  const ephemeral = new LiveStore();
  const h = new PrismHarness({ drivers: { e: () => ephemeral, d: () => live }, stores: { ephemeral: 'e', durable: 'd' } });
  const session = (): Session => h.for({ type: 'User', id: 1 }).session('live') as unknown as Session;
  const queue: LlmResponse[] = [{ text: '', finishReason: 'tool_calls', toolCalls, additionalContent }, { text: 'Done.', finishReason: 'stop' }];
  const requests: JsonObject[][] = [];
  const ran: JsonObject[] = [];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['echo'], max_steps: 4, requires_approval: [] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(args); return 'ok'; } }, 'seal-test'),
    client: async (request: { messages: readonly JsonObject[] }) => {
      requests.push(JSON.parse(JSON.stringify(request.messages)) as JsonObject[]);
      return queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
    },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  await runtime.send(session(), 'go');
  const step = (await session().thread().messages()).map(({ message }) => message).find((message) => message.type === 'assistant' && Array.isArray(message.tool_calls) && message.tool_calls.length > 0)!;
  return { step, requests, ran, persisted: () => JSON.stringify([...live.payloads, ...ephemeral.payloads]) };
}

describe('an identity key is kept only as text', () => {
  it('an object or array under an identity key is dropped, with everything nested in it, and an item whose name is not text is not stored (stored bytes)', async () => {
    let deep: JsonValue = { raw: RAW };
    for (let k = 0; k < 600; k++) deep = { n: deep };
    const { row, held } = await recorded([call('toolu_1', null, RAW), call('fc_1', 'call_1', RAW)], {
      content_blocks: [
        { type: 'tool_use', id: 'toolu_1', name: 'echo', status: { raw: RAW, input: RAW }, input: RAW },
        { type: { inner: RAW }, id: 'toolu_1' },
        { type: 'tool_use', id: ['toolu_1', RAW], input: RAW },
      ],
      output_items: [
        { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: { inner: RAW }, arguments: RAW },
        { type: 'note', id: 'zz', status: deep },
      ],
    });
    expect(JSON.stringify(row.additional_content)).toBe('{"content_blocks":[{"type":"tool_use","id":"toolu_1","name":"echo","input":"]"},{"id":"toolu_1"},{"type":"tool_use","input":"]"}],"output_items":[{"type":"note","id":"zz"}]}');
    expect(withMark(held)).toEqual([]);
  });

  it('a refused call\'s server tool use is not stored, nor its paired result, and the next request is accepted', async () => {
    const c = await core();
    const { step, requests, persisted, ran } = await runOnce(
      [{ id: 'toolu_1', name: 'echo', arguments: RAW as unknown as JsonObject }],
      { content_blocks: [
        { type: 'server_tool_use', id: 'toolu_1', name: 'echo', status: { raw: RAW }, input: RAW },
        { type: 'web_search_tool_result', tool_use_id: 'toolu_1', content: RAW },
      ] },
    );
    expect(ran).toEqual([]);
    expect((step.additional_content as JsonObject).content_blocks).toEqual([]);
    expect(persisted()).not.toContain(MARK);
    const sent = requests[1]!;
    expect(JSON.stringify(sent)).not.toContain(MARK);
    const messages = sent.map((row) => c.messageFromObject(row));
    const body = c.anthropic(messages.filter((m) => m.type !== 'system'));
    expect(unpaired('anthropic', body)).toEqual([]);
    expect(JSON.stringify(body)).not.toContain(MARK);
  });
});

/** Every call, block or result in a mapped body that is left without its pair. */
function unpaired(provider: string, body: JsonValue): string[] {
  const out: string[] = [];
  const entries = (Array.isArray(body) ? body : []).filter((entry): entry is JsonObject => typeof entry === 'object' && entry !== null && !Array.isArray(entry));
  const blocksOf = (entry: JsonObject | undefined): JsonObject[] => (Array.isArray(entry?.content) ? (entry.content as JsonValue[]).filter((block): block is JsonObject => typeof block === 'object' && block !== null && !Array.isArray(block)) : []);
  if (provider === 'anthropic') {
    entries.forEach((entry, at) => {
      const blocks = blocksOf(entry);
      if (entry.role === 'assistant') {
        const server = blocks.filter((block) => block.type === 'server_tool_use' || block.type === 'mcp_tool_use').map((block) => block.id);
        const results = blocks.filter((block) => typeof block.type === 'string' && block.type.endsWith('_tool_result')).map((block) => block.tool_use_id);
        for (const id of server) if (!results.includes(id)) out.push(`server block ${String(id)}`);
        for (const id of results) if (!server.includes(id)) out.push(`server result ${String(id)}`);
        const answered = blocksOf(entries[at + 1]).filter((block) => block.type === 'tool_result').map((block) => block.tool_use_id);
        for (const block of blocks) if (block.type === 'tool_use' && !answered.includes(block.id!)) out.push(`tool_use ${String(block.id)}`);
      }
      if (entry.role === 'user') {
        const asked = blocksOf(entries[at - 1]).filter((block) => block.type === 'tool_use').map((block) => block.id);
        for (const block of blocks) if (block.type === 'tool_result' && !asked.includes(block.tool_use_id!)) out.push(`tool_result ${String(block.tool_use_id)}`);
      }
    });
  } else if (provider === 'openai responses') {
    const calls = entries.filter((entry) => entry.type === 'function_call').map((entry) => entry.call_id);
    const outputs = entries.filter((entry) => entry.type === 'function_call_output').map((entry) => entry.call_id);
    for (const id of calls) if (!outputs.includes(id)) out.push(`function_call ${String(id)}`);
    for (const id of outputs) if (!calls.includes(id)) out.push(`function_call_output ${String(id)}`);
  } else {
    const calls = entries.flatMap((entry) => (Array.isArray(entry.tool_calls) ? (entry.tool_calls as JsonObject[]).map((call) => call.id) : []));
    const results = entries.filter((entry) => entry.role === 'tool').map((entry) => entry.tool_call_id);
    for (const id of calls) if (!results.includes(id)) out.push(`tool call ${String(id)}`);
    for (const id of results) if (!calls.includes(id)) out.push(`tool message ${String(id)}`);
  }
  return out;
}

describe('a refused call\'s server tool block, and an item naming it whose name is not text, are not stored, nor their paired results', () => {
  it('stored bytes: only what names no refused call is kept', async () => {
    const { row, held } = await recorded([call('toolu_1', 'toolu_1', RAW), call('mcpu_1', 'mcpu_1', RAW), call('toolu_3', 'toolu_3', RAW)], {
      content_blocks: [
        { type: 'server_tool_use', id: 'toolu_1', name: 'clock', input: RAW },
        { type: 'web_search_tool_result', tool_use_id: 'toolu_1', content: 'r1' },
        { type: 'mcp_tool_use', id: 'mcpu_1', name: 'clock', server_name: 'srv', input: RAW },
        { type: 'mcp_tool_result', tool_use_id: 'mcpu_1', content: 'r2' },
        { type: 'tool_use', id: 'toolu_3', name: { n: RAW }, input: RAW },
        { type: 'text', text: 'kept' },
      ],
    });
    expect(JSON.stringify(row.additional_content)).toBe('{"content_blocks":[{"type":"text","text":"kept"}]}');
    expect(withMark(held)).toEqual([]);
  });

  it('stored bytes: an identity key is kept only as text (the shared row)', async () => {
    const raw = 'RAW-TEXT not json {';
    const { row } = await recorded([{ id: 'fc_1', name: 'clock', arguments: raw as unknown as JsonObject, result_id: 'call_1' }], {
      output_items: [
        { id: 'fc_1', type: 'function_call', status: { note: raw }, call_id: 'call_1', name: 'clock', arguments: raw, tool_use_id: [raw] },
        { id: 'it_2', type: { kind: raw }, call_id: 'call_1', name: 'clock', input: raw },
      ],
    });
    expect(JSON.stringify(row.additional_content)).toBe('{"output_items":[{"id":"fc_1","type":"function_call","call_id":"call_1","name":"clock","arguments":"]"},{"id":"it_2","call_id":"call_1","name":"clock"}]}');
  });

  const DROPPED: Record<string, { calls: LlmResponse['toolCalls']; content: JsonObject; send: (c: Core, messages: unknown[], system: unknown[]) => JsonValue }> = {
    anthropic: {
      calls: [
        { id: 'toolu_1', name: 'echo', arguments: RAW as unknown as JsonObject },
        { id: 'mcpu_1', name: 'echo', arguments: RAW as unknown as JsonObject },
        { id: 'toolu_3', name: 'echo', arguments: RAW as unknown as JsonObject },
      ],
      content: { content_blocks: [
        { type: 'server_tool_use', id: 'toolu_1', name: 'echo', input: RAW },
        { type: 'web_search_tool_result', tool_use_id: 'toolu_1', content: RAW },
        { type: 'mcp_tool_use', id: 'mcpu_1', name: 'echo', server_name: 'srv', input: RAW },
        { type: 'mcp_tool_result', tool_use_id: 'mcpu_1', content: RAW },
        { type: 'tool_use', id: 'toolu_3', name: { n: RAW }, input: RAW },
        { type: 'text', text: 'kept' },
      ] },
      send: (c, messages) => c.anthropic(messages),
    },
    'openai responses': {
      calls: [{ id: 'fc_1', resultId: 'call_1', name: 'echo', arguments: RAW as unknown as JsonObject }],
      content: { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: { n: RAW }, arguments: RAW }] },
      send: (c, messages, system) => c.responses(messages, system),
    },
    'openai chat completions': {
      calls: [{ id: 'call_1', name: 'echo', arguments: RAW as unknown as JsonObject }],
      content: { tool_calls: [{ id: 'call_1', type: 'function', name: { n: RAW }, function: { name: 'echo', arguments: RAW } }] },
      send: (c, messages, system) => c.chat(messages, system),
    },
    mistral: {
      calls: [{ id: 'call_1', name: 'echo', arguments: RAW as unknown as JsonObject }],
      content: { tool_calls: [{ id: 'call_1', type: 'function', name: { n: RAW }, function: { name: 'echo', arguments: RAW } }] },
      send: (c, messages, system) => c.mistral(messages, system),
    },
  };
  for (const [provider, shape] of Object.entries(DROPPED)) {
    it(`${provider}: the next request is accepted by core, with nothing left unpaired and no raw argument text`, async () => {
      const c = await core();
      const { requests, persisted, ran } = await runOnce(shape.calls, shape.content);
      expect(ran).toEqual([]);
      expect(persisted()).not.toContain(MARK);
      const sent = requests[1]!;
      expect(JSON.stringify(sent)).not.toContain(MARK);
      const messages = sent.map((row) => c.messageFromObject(row));
      const body = shape.send(c, messages.filter((m) => m.type !== 'system'), messages.filter((m) => m.type === 'system'));
      expect(unpaired(provider, body)).toEqual([]);
      expect(JSON.stringify(body)).not.toContain(MARK);
    });
  }
});

describe('the seal judges the JSON form that is stored, read once', () => {
  it('a toJSON under another key that names the refused call is sealed as what it serialises to', async () => {
    const { step, persisted } = await runOnce(
      [{ id: 'fc_1', resultId: 'call_1', name: 'echo', arguments: RAW as unknown as JsonObject }],
      {
        output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW }],
        extra: { note: 'x', toJSON: () => ({ type: 'function_call', call_id: 'call_1', arguments: RAW }) } as unknown as JsonObject,
      },
    );
    expect((step.additional_content as JsonObject).extra).toEqual({ type: 'function_call', call_id: 'call_1', arguments: ']' });
    expect(persisted()).not.toContain(MARK);
  });

  it('a class instance with only private fields and a toJSON is sealed as what it serialises to', async () => {
    class Hidden {
      readonly #text: string;
      constructor(text: string) { this.#text = text; }
      toJSON(): JsonObject { return { type: 'message', ref: 'call_1', text: this.#text }; }
    }
    const { step, persisted } = await runOnce(
      [{ id: 'fc_1', resultId: 'call_1', name: 'echo', arguments: RAW as unknown as JsonObject }],
      { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW }], extra: new Hidden(RAW) as unknown as JsonObject },
    );
    expect((step.additional_content as JsonObject).extra).toEqual({ type: 'message' });
    expect(persisted()).not.toContain(MARK);
  });

  it('a getter is read once: what it said then is what is judged and what is stored', async () => {
    let reads = 0;
    const extra = { type: 'message', text: RAW } as JsonObject;
    Object.defineProperty(extra, 'ref', { enumerable: true, get: () => (reads++ === 0 ? 'nothing' : 'call_1') });
    const { step, persisted } = await runOnce(
      [{ id: 'fc_1', resultId: 'call_1', name: 'echo', arguments: RAW as unknown as JsonObject }],
      { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW }], extra },
    );
    expect(reads).toBe(1);
    expect(JSON.stringify((step.additional_content as JsonObject).extra)).toBe(JSON.stringify({ type: 'message', text: RAW, ref: 'nothing' }));
    expect(persisted()).not.toContain('"ref":"call_1"');
  });

  it('a value that cannot be serialised is refused before anything is stored', async () => {
    const cyclic: JsonObject = { type: 'message' };
    (cyclic as Record<string, unknown>).self = cyclic;
    await expect(runOnce([{ id: 'fc_1', resultId: 'call_1', name: 'echo', arguments: {} }], { extra: cyclic })).rejects.toThrow();
  });
});

describe('a host row is judged and stored as its JSON form, read once', () => {
  async function stored(message: unknown): Promise<{ row: JsonObject; held: string[] }> {
    const { session, held } = harness();
    await session().thread().record([{ type: 'user', content: 'q' }, message as JsonObject]);
    const row = (await session().thread().messages()).map(({ message: m }) => m).find((m) => m.type === 'assistant')!;
    return { row, held: held() };
  }
  const assistant = (calls: unknown, content: unknown = {}): JsonObject => ({ type: 'assistant', content: '', tool_calls: calls as JsonObject[], additional_content: content as JsonObject, tool_approval_requests: [] });

  it('a call row with its own toJSON is stored as what it serialises to, sealed', async () => {
    const row = { id: 'fc_1', result_id: 'call_1', name: 'echo', arguments: {}, toJSON: () => ({ id: 'fc_1', result_id: 'call_1', name: 'echo', arguments: RAW }) };
    const { row: got, held } = await stored(assistant([row]));
    expect(got.tool_calls).toMatchObject([{ id: 'fc_1', arguments: ']', arguments_malformed: true }]);
    expect(withMark(held)).toEqual([]);
  });

  it('a message with its own toJSON is stored as what it serialises to, sealed', async () => {
    const message = { ...assistant([{ id: 'fc_1', result_id: 'call_1', name: 'echo', arguments: {} }]), toJSON: () => assistant([{ id: 'fc_1', result_id: 'call_1', name: 'echo', arguments: RAW }]) };
    const { row, held } = await stored(message);
    expect(row.tool_calls).toMatchObject([{ id: 'fc_1', arguments: ']', arguments_malformed: true }]);
    expect(withMark(held)).toEqual([]);
  });

  it('a tool_calls list that answers differently on a later read is read once', async () => {
    const refused = { id: 'fc_1', result_id: 'call_1', name: 'echo', arguments: RAW };
    let reads = 0;
    const calls = new Proxy([refused], { get: (target, key, receiver) => (key === '0' ? (reads++ < 2 ? refused : RAW) : Reflect.get(target, key, receiver)) });
    const { row, held } = await stored(assistant(calls));
    expect(withMark(held)).toEqual([]);
    for (const entry of row.tool_calls as JsonValue[]) expect(JSON.stringify(entry)).not.toContain(MARK);
  });

  it('a getter on a call\'s arguments is read once: what it said then is judged and stored', async () => {
    let reads = 0;
    const row = { id: 'fc_1', result_id: 'call_1', name: 'echo' } as JsonObject;
    Object.defineProperty(row, 'arguments', { enumerable: true, get: () => (reads++ === 0 ? {} : RAW) });
    const { row: got, held } = await stored(assistant([row]));
    const [entry] = got.tool_calls as JsonObject[];
    expect(entry!.arguments).not.toBeNull();
    expect(entry!.arguments === ']').toBe(entry!.arguments_malformed === true);
    expect(withMark(held)).toEqual([]);
  });

  it('a non-object additional_content is not stored', async () => {
    const { row, held } = await stored(assistant([{ id: 'fc_1', result_id: 'call_1', name: 'echo', arguments: RAW }], [{ type: 'function_call', call_id: 'call_1', arguments: RAW }]));
    const content = row.additional_content;
    expect(content === undefined || (typeof content === 'object' && content !== null && !Array.isArray(content))).toBe(true);
    expect(withMark(held)).toEqual([]);
  });

  it('a refused call row keeps only its own keys: any other key on it is not stored', async () => {
    const { row, held } = await stored(assistant([{ id: 'fc_1', result_id: 'call_1', name: 'echo', arguments: RAW, raw: RAW, extra: { note: RAW } }]));
    expect(JSON.stringify(row.tool_calls)).toBe('[{"id":"fc_1","name":"echo","arguments":"]","arguments_malformed":true,"result_id":"call_1"}]');
    expect(withMark(held)).toEqual([]);
  });
});

describe('a refused server or MCP tool use beside a client call is never sent back', () => {
  const SIBLING: Record<string, { calls: LlmResponse['toolCalls']; content: JsonObject; server: string; send: (c: Core, messages: unknown[], system: unknown[]) => JsonValue; provider: string }> = {
    'anthropic server_tool_use': {
      calls: [{ id: 'toolu_c', name: 'echo', arguments: { x: 1 } }, { id: 'srvtoolu_1', name: 'web_search', arguments: RAW as unknown as JsonObject }],
      content: { content_blocks: [{ type: 'tool_use', id: 'toolu_c', name: 'echo', input: { x: 1 } }, { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: RAW }] },
      server: 'srvtoolu_1', provider: 'anthropic', send: (c, messages) => c.anthropic(messages),
    },
    'anthropic mcp_tool_use': {
      calls: [{ id: 'toolu_c', name: 'echo', arguments: { x: 1 } }, { id: 'mcptoolu_1', name: 'lookup', arguments: RAW as unknown as JsonObject }],
      content: { content_blocks: [{ type: 'tool_use', id: 'toolu_c', name: 'echo', input: { x: 1 } }, { type: 'mcp_tool_use', id: 'mcptoolu_1', name: 'lookup', server_name: 'srv', input: RAW }] },
      server: 'mcptoolu_1', provider: 'anthropic', send: (c, messages) => c.anthropic(messages),
    },
    'openai responses': {
      calls: [{ id: 'fc_c', resultId: 'call_c', name: 'echo', arguments: { x: 1 } }, { id: 'srvtoolu_1', resultId: 'srvtoolu_1', name: 'web_search', arguments: RAW as unknown as JsonObject }],
      content: { output_items: [{ type: 'function_call', id: 'fc_c', call_id: 'call_c', name: 'echo', arguments: '{"x":1}' }, { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: RAW }] },
      server: 'srvtoolu_1', provider: 'openai responses', send: (c, messages, system) => c.responses(messages, system),
    },
  };
  for (const [name, shape] of Object.entries(SIBLING)) {
    it(`${name}: the client call and its result are sent; the server call and any answer for it are not; the thread keeps it refused`, async () => {
      const c = await core();
      const { step, requests, persisted, ran } = await runOnce(shape.calls, shape.content);
      expect(ran).toEqual([{ x: 1 }]);
      // The stored record keeps the server call, refused.
      expect((step.tool_calls as JsonObject[]).find((entry) => entry.id === shape.server)).toMatchObject({ arguments: ']', arguments_malformed: true });
      expect(persisted()).not.toContain(MARK);
      expect(persisted()).not.toMatch(/\\?"input\\?":\[/);
      const sent = requests[1]!;
      const text = JSON.stringify(sent);
      expect(text).not.toContain(MARK);
      expect(text).not.toContain(shape.server);
      expect(text).not.toContain('"input":[');
      const messages = sent.map((row) => c.messageFromObject(row));
      const body = shape.send(c, messages.filter((m) => m.type !== 'system'), messages.filter((m) => m.type === 'system'));
      const wire = JSON.stringify(body);
      expect(wire).not.toContain(shape.server);
      expect(wire).not.toContain('Not run');
      expect(wire).not.toContain('"input":[');
      expect(wire).not.toContain(MARK);
      expect(wire).toContain(shape.calls![0]!.id);
      expect(unpaired(shape.provider, body)).toEqual([]);
    });
  }
});

describe('the provider-tool mark is honoured only as the harness writes it', async () => {
  const rows = await import('../src/thread-rows.js');
  const MARK_KEY = 'harness_provider_tool';
  const server = (mark: Record<string, unknown> | null): JsonObject => {
    const own = { id: 'srvtoolu_1', name: 'web_search', arguments: ']', arguments_malformed: true, result_id: null, reasoning_id: null, reasoning_summary: null };
    return (mark === null ? own : { ...own, ...mark }) as unknown as JsonObject;
  };
  const thread = (call: JsonObject, harness: boolean, args: JsonObject = { x: 1 }): JsonObject[] => {
    const own = harness ? { harness: true } : {};
    return [
      { type: 'user', content: 'go' },
      { type: 'assistant', content: '', tool_calls: [{ id: 'toolu_c', name: 'echo', arguments: { x: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null }, call], additional_content: {}, tool_approval_requests: [], ...own },
      { type: 'tool_result', tool_results: [
        { tool_call_id: 'toolu_c', tool_name: 'echo', args, result: 'ok', tool_call_result_id: null, artifacts: [] },
        { tool_call_id: 'srvtoolu_1', tool_name: 'web_search', args: {}, result: 'Not run: the arguments for web_search are not a JSON object.', tool_call_result_id: null, artifacts: [] },
      ], tool_approval_responses: [], ...own },
    ];
  };
  const view = (input: JsonObject[]): string => JSON.stringify(rows.requestView(input));
  const PROVIDERS: [string, (c: Core, messages: unknown[], system: unknown[]) => JsonValue][] = [
    ['anthropic', (c, messages) => c.anthropic(messages)],
    ['openai responses', (c, messages, system) => c.responses(messages, system)],
    ['openai chat completions', (c, messages, system) => c.chat(messages, system)],
    ['mistral', (c, messages, system) => c.mistral(messages, system)],
  ];
  const wire = (c: Core, send: (c: Core, messages: unknown[], system: unknown[]) => JsonValue, input: JsonObject[]): JsonValue => {
    const messages = (rows.requestView(input)).map((row) => c.messageFromObject(row));
    return send(c, messages.filter((m) => m.type !== 'system'), messages.filter((m) => m.type === 'system'));
  };

  for (const [provider, send] of PROVIDERS) {
    it(`${provider}: a marked call on a harness row, and every result answering it, are absent from the request`, async () => {
      const c = await core();
      const input = thread(server({ [MARK_KEY]: true }), true);
      expect(view(input)).not.toContain('srvtoolu_1');
      const body = wire(c, send, input);
      expect(JSON.stringify(body)).not.toContain('srvtoolu_1');
      expect(JSON.stringify(body)).toContain('toolu_c');
      expect(unpaired(provider, body)).toEqual([]);
    });
  }

  it('a host row carrying the mark changes nothing', () => {
    expect(view(thread(server({ [MARK_KEY]: true }), false))).toBe(view(thread(server(null), false)));
  });

  for (const value of ['true', 1] as const) {
    it(`a mark of ${JSON.stringify(value)} is not honoured`, () => {
      expect(view(thread(server({ [MARK_KEY]: value }), true))).toBe(view(thread(server(null), true)));
    });
  }

  it('an inherited mark is not honoured', () => {
    const inherited = Object.assign(Object.create({ [MARK_KEY]: true }) as JsonObject, server(null));
    expect(view(thread(inherited, true))).toBe(view(thread(server(null), true)));
  });

  it('a result entry\'s args are never sent and decide nothing', async () => {
    const c = await core();
    const plain = thread(server(null), true);
    const changed = thread(server(null), true, { evil: RAW, x: 2 });
    for (const [, send] of PROVIDERS) expect(JSON.stringify(wire(c, send, changed))).toBe(JSON.stringify(wire(c, send, plain)));
    expect(JSON.stringify(rows.stepAnswers(changed, 1))).toBe(JSON.stringify(rows.stepAnswers(plain, 1)));
    expect(rows.pendingApprovalIds(changed)).toEqual(rows.pendingApprovalIds(plain));
    expect([...rows.standingDecisions(changed)]).toEqual([...rows.standingDecisions(plain)]);
  });
});
