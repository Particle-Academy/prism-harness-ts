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
  it('an object or array under an identity key is dropped, with everything nested in it (stored bytes)', async () => {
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
    expect(JSON.stringify(row.additional_content)).toBe('{"content_blocks":[{"type":"tool_use","id":"toolu_1","name":"echo","input":"]"},{"id":"toolu_1"},{"type":"tool_use","input":"]"}],"output_items":[{"type":"function_call","id":"fc_1","call_id":"call_1","arguments":"]"},{"type":"note","id":"zz"}]}');
    expect(withMark(held)).toEqual([]);
  });

  it('anthropic: an object under status on a refused server tool use never reaches the wire', async () => {
    const c = await core();
    const { step, requests, persisted, ran } = await runOnce(
      [{ id: 'toolu_1', name: 'echo', arguments: RAW as unknown as JsonObject }],
      { content_blocks: [
        { type: 'server_tool_use', id: 'toolu_1', name: 'echo', status: { raw: RAW }, input: RAW },
        { type: 'web_search_tool_result', tool_use_id: 'toolu_1' },
      ] },
    );
    expect(ran).toEqual([]);
    expect((step.additional_content as JsonObject).content_blocks).toEqual([
      { type: 'server_tool_use', id: 'toolu_1', name: 'echo', input: ']' },
      { type: 'web_search_tool_result', tool_use_id: 'toolu_1' },
    ]);
    expect(persisted()).not.toContain(MARK);
    const sent = requests[1]!;
    expect(JSON.stringify(sent)).not.toContain(MARK);
    const messages = sent.map((row) => c.messageFromObject(row));
    let body = '';
    try { body = JSON.stringify(c.anthropic(messages.filter((m) => m.type !== 'system'))); } catch { body = ''; }
    expect(body).not.toContain(MARK);
  });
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
