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

// An item that names a refused call is stored with its identity keys and its
// argument fields only. The identity keys (type, id, call_id, name, status,
// tool_use_id: the keys core reads to replay or pair a stored entry) are
// written out here by hand (an oracle on the stored bytes, not a copy of the
// rule): every one of them is
// kept as given, each argument field is the STRING "]" (never an object), and
// every other key is dropped at every depth. A row stored that way is then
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
      expect((row.additional_content as JsonObject).output_items).toEqual([{ id: 'fc_1', [key]: value, input: ']' }]);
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
      content_blocks: [{ toolUse: { name: 'echo', input: ']' } }],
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
      output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: ']', function: { name: 'echo', arguments: ']' } }],
      tool_calls: [{ id: 'fc_1', type: 'function', function: { name: 'echo', arguments: ']' } }],
      content_blocks: [{ type: 'tool_use', id: 'call_1', name: 'echo', input: ']' }],
      raw_response: { id: 'resp_1', output: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', arguments: ']' }] },
      message: { type: 'message', content: [{ type: 'function', id: 'fc_1', function: { name: 'echo', arguments: ']' } }] },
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
const CHAT_STORED = { id: 'call_1', type: 'function', function: { name: 'echo', arguments: ']' } };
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
});
