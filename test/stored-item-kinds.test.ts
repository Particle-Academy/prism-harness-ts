import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type JsonObject,
  type JsonValue,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';

// The one classification of stored provider content every Prism core and
// harness shares: this package's stored-item-kinds.json, a byte-identical copy
// of the canonical file. Every kind's example and every vector is received as a
// provider's reply through the public API. The assertions read only the
// refusal code, what ran, the bytes the store was handed and what the next
// request hands the client. Offline; every store is in memory.

/** The sha256 of the canonical file; every copy must have these bytes. */
const CANONICAL_SHA256 = 'c729ac8f4df4fd48eecbace63155ca07b1718660746055e943760a2ecd7d2d40';
/** The first published classification, which folded keys by Unicode compatibility form; never this copy. */
const SUPERSEDED_SHA256 = 'f25e752e4ce283c0d38fe2d0b4e44f1e45fd3ee488f780e3be0052778418cf60';
const bytes = readFileSync(new URL('../stored-item-kinds.json', import.meta.url));

type Provider = 'anthropic' | 'openai_responses';
interface Kind { kind: string; class: string; when?: string; with?: JsonValue[]; example: JsonValue }
interface Vector { provider: Provider; item: JsonValue; expected: string }
interface Classification { classes: string[]; providers: Record<Provider, { field: string; kinds: Kind[] }>; vectors: Vector[] }
const classification = JSON.parse(bytes.toString('utf8')) as Classification;
const ACCEPTED = ['replayed', 'provider_run_replayed', 'provider_run_not_sent'];

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Recording extends MemorySessionStore {
  readonly writes: string[] = [];
  override durability(): 'durable' { return 'durable'; }
  override async put(key: string, payload: JsonObject, ttl: number | null = null): Promise<void> {
    this.writes.push(JSON.stringify(payload));
    await super.put(key, payload, ttl);
  }
}

// The tool names the file's examples and vectors call (values are never folded, so a name may be any text).
const TOOL_NAMES = ['lookup', 'b\u00fasqueda'];
const modes = new ModeRegistry({ default: 'open', modes: { open: { system_prompt: 'Go.', tools: TOOL_NAMES, max_steps: 4 } } });

function rig(replies: LlmResponse[]): { send: (text: string) => Promise<unknown>; store: Recording; requests: LlmRequest[]; ran: string[] } {
  const store = new Recording();
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => store }, stores: { ephemeral: 'memory', durable: 'durable' } });
  const session = harness.for({ type: 'User', id: 1 }).session('kinds');
  const ran: string[] = [];
  const tools = new ToolRegistry();
  for (const name of TOOL_NAMES) tools.register({ name, handle: (args: JsonObject) => { ran.push(JSON.stringify(args)); return 'ok'; } });
  const requests: LlmRequest[] = [];
  const client = async (request: LlmRequest): Promise<LlmResponse> => {
    requests.push(request);
    return replies[requests.length - 1] ?? { text: 'done', finishReason: 'stop' };
  };
  const agent = new AgentRuntime({ client, modes, tools });
  return { send: (text) => agent.send(session, text), store, requests, ran };
}

const isObject = (value: JsonValue): value is JsonObject => typeof value === 'object' && value !== null && !Array.isArray(value);

/** A reply storing `entries`, with the one tool call an entry may be (a tool_use or a function_call) as its call. */
function reply(provider: Provider, entries: JsonValue[]): LlmResponse {
  const field = classification.providers[provider].field;
  const own = entries.find((entry): entry is JsonObject => isObject(entry) && (entry.type === 'tool_use' || entry.type === 'function_call'));
  const additionalContent = { [field]: entries } as JsonObject;
  if (own === undefined) return { text: '', finishReason: 'stop', additionalContent };
  const args = (own.type === 'tool_use' ? own.input : JSON.parse(String(own.arguments))) as JsonObject;
  return { text: '', finishReason: 'tool_calls', additionalContent, toolCalls: [{
    id: String(own.id), name: String(own.name), arguments: args, ...(own.type === 'function_call' ? { resultId: String(own.call_id) } : {}),
  }] };
}

/** The stored assistant rows' provider content, from the bytes the store holds now. */
function storedContent(store: Recording, field: string): JsonValue[][] {
  const last = store.writes.filter((written) => written.includes('"messages"')).at(-1);
  if (last === undefined) return [];
  const messages = (JSON.parse(last) as { messages?: JsonObject[] }).messages ?? [];
  return messages.map((entry) => entry.message as JsonObject)
    .filter((message) => message.type === 'assistant' && isObject(message.additional_content ?? null))
    .map((message) => (message.additional_content as JsonObject)[field])
    .filter((content): content is JsonValue[] => Array.isArray(content));
}

async function expectClass(provider: Provider, item: JsonValue, expected: string, alongside: JsonValue[] = []): Promise<void> {
  const field = classification.providers[provider].field;
  const entries = [...alongside, item];
  const r = rig([reply(provider, entries)]);
  const outcome = await r.send('Go').then(() => null, (error: unknown) => error);
  if (ACCEPTED.includes(expected)) {
    expect(outcome).toBeNull();
    expect(storedContent(r.store, field)).toContainEqual(entries);
    // The next request hands the client the stored content as it was stored.
    await r.send('Again');
    expect(JSON.stringify(r.requests.at(-1)!.messages)).toContain(JSON.stringify(entries));
  } else {
    expect(outcome).toBeInstanceOf(HarnessError);
    expect((outcome as HarnessError).code).toBe('unreplayable_stored_content');
    expect(r.ran).toEqual([]);
    for (const written of r.store.writes) expect(written).not.toContain('"type":"assistant"');
    // The thread goes on, and nothing of the refused reply reaches the client.
    await r.send('Again');
    expect(JSON.stringify(r.requests.at(-1)!.messages)).not.toContain(JSON.stringify(item));
  }
}

describe('the shared stored-item classification', () => {
  it('this copy has the canonical bytes', () => {
    expect(createHash('sha256').update(bytes).digest('hex')).toBe(CANONICAL_SHA256);
    expect(createHash('sha256').update(bytes).digest('hex')).not.toBe(SUPERSEDED_SHA256);
  });

  it('names only its own classes', () => {
    for (const provider of Object.values(classification.providers)) for (const kind of provider.kinds) expect(classification.classes).toContain(kind.class);
    for (const vector of classification.vectors) expect(classification.classes).toContain(vector.expected);
  });

  for (const provider of ['anthropic', 'openai_responses'] as const) {
    it.each(classification.providers[provider].kinds.map((kind) => [`${kind.kind}${kind.when === undefined ? '' : ` (${kind.when})`}`, kind] as const))(`${provider}: %s, received from a provider, is handled as its class`, async (_label, kind) => {
      await expectClass(provider, kind.example, kind.class, kind.with ?? []);
    });
  }

  it.each(classification.vectors.map((vector, index) => [index, vector.provider, JSON.stringify(vector.item), vector] as const))('vector %i (%s) %s, received from a provider, is handled as its expected class', async (_index, provider, _item, vector) => {
    await expectClass(provider, vector.item, vector.expected);
  });
});

// Cases beside the shared file's own vectors, each pinning one rule of the
// file where a looser reading would pass every vector: keys outside printable
// ASCII are refused, a provider-run shell call needs a call id, and
// `execution` is compared exactly.
describe('the shared classification, read exactly', () => {
  const container = { type: 'container_reference', container_id: 'cntr_1' };
  it.each([
    ['anthropic', { type: 'later_answer', '\uFF54\uFF4F\uFF4F\uFF4C_\uFF55\uFF53\uFF45_\uFF49\uFF44': 'toolu_1', content: 'r' }, 'malformed_refused'],
    ['anthropic', { type: 'later_invocation', '\uFF49\uFF44': 'x_1', name: 'lookup' }, 'malformed_refused'],
    // Nested, where the entry's own keys are not read as malformed: outside printable ASCII is tool-shaped.
    ['anthropic', { type: 'later_wrapper', content: [{ '\uFF49\uFF44': 'x_1', name: 'lookup' }] }, 'unknown_refused'],
    ['anthropic', { type: 'later_wrapper', content: [{ label: 'caf\u00e9' }] }, 'replayed'],
    ['openai_responses', { type: 'shell_call', id: 'sh_3', call_id: '', environment: container, action: { commands: ['ls'] } }, 'client_refused'],
    ['openai_responses', { type: 'shell_call', id: 'sh_4', environment: container, action: { commands: ['ls'] } }, 'client_refused'],
    ['openai_responses', { type: 'tool_search_call', id: 'ts_1', execution: 'Server' }, 'client_refused'],
    ['openai_responses', { type: 'tool_search_call', id: 'ts_2', execution: ' server' }, 'client_refused'],
    ['openai_responses', { type: 'tool_search_call', id: 'ts_3', execution: 'server' }, 'provider_run_not_sent'],
  ] as [Provider, JsonValue, string][])('%s %j is handled as %s', async (provider, item, expected) => {
    await expectClass(provider, item, expected);
  });
});
