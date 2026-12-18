import { mkdtemp, readFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  FileSessionStore,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmResponse,
  type Session,
  type SessionStore,
} from '../src/index.js';

// G-472 / G-494 (round 18): a step's provider-native items are sealed by item
// TYPE and IDENTITY, never by matching values. Only a call item (a Responses
// function_call, an Anthropic tool_use, a Chat Completions `function` entry,
// and a nested function.arguments on any of them) holds its call's stored
// form: JSON text where the field is text, the object where it is an object,
// "]" when the call is refused. An item is tied to its call the way its
// provider ties them (a Responses item by call_id, then id; a block or a Chat
// entry by id); an item no call claims is sealed on its own value. Every other
// item, and every unrelated {}, is kept byte for byte. The reference's
// UnusableArguments::sealed(), spelled the same. Checked in every store
// configuration (memory, file, a custom store without the lease-conditioned
// methods, an agent session's indexed store) and in the next request. Offline.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

// Raw text no canonical encoding produces.
const USABLE = '{"city":   "Paris"}';
const REFUSED = 'RAWSECRET{"city": "Par';
const RAW_MARKS = [':   ', 'RAWSECRET'];

class Recording extends MemorySessionStore {
  readonly kept: string[] = [];
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    this.kept.push(`${key} ${JSON.stringify(payload)}`);
    return super.put(key, payload, ttl);
  }
}

async function filesUnder(directory: string): Promise<string[]> {
  const out: string[] = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name);
    if (entry.isDirectory()) out.push(...await filesUnder(path));
    else out.push(`${entry.name} ${await readFile(path, 'utf8')}`);
  }
  return out;
}

type Config = { store: SessionStore; agent: boolean; held: () => Promise<string[]>; done: () => Promise<void> };
const configs: [string, () => Promise<Config>][] = [
  ['memory store', async () => { const store = new Recording('durable'); return { store, agent: false, held: async () => store.kept, done: async () => {} }; }],
  ['file store', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'prism-seal-'));
    return { store: new FileSessionStore(directory), agent: false, held: () => filesUnder(directory), done: async () => { await rm(directory, { recursive: true, force: true }); } };
  }],
  ['custom store without the lease-conditioned methods', async () => {
    const inner = new Recording('durable');
    const store: SessionStore = {
      get: (key) => inner.get(key),
      put: (key, payload, ttl) => inner.put(key, payload, ttl),
      forget: (key) => inner.forget(key),
      withLock: (key, callback, ttl, wait) => inner.withLock(key, callback, ttl, wait),
      durability: () => 'durable',
    };
    return { store, agent: false, held: async () => inner.kept, done: async () => {} };
  }],
  ['an agent session\'s indexed store', async () => { const store = new Recording('durable'); return { store, agent: true, held: async () => store.kept, done: async () => {} }; }],
];

const MODE = { system_prompt: 'S.', tools: ['echo', 'ping'], max_steps: 4, requires_approval: [] };

function rig(config: Config) {
  const ephemeral = new Recording('volatile');
  const ran: [string, JsonObject][] = [];
  const queue: LlmResponse[] = [];
  const requests: JsonObject[][] = [];
  const modes = new ModeRegistry({ default: 'm', modes: { m: MODE } });
  const tools = new ToolRegistry();
  for (const [modeView, toolView] of [[modes, tools], [modes.forAgent('support'), tools.forAgent('support')]] as const) {
    if (modeView !== modes) modeView.register('m', MODE, 'seal-test');
    toolView
      .register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(['echo', args]); return 'ok'; } }, 'seal-test')
      .register({ name: 'ping', handle: async (args: JsonObject) => { ran.push(['ping', args]); return 'pong'; } }, 'seal-test');
  }
  const runtime = new AgentRuntime({
    modes,
    tools,
    client: async (request: { messages: readonly JsonObject[] }) => {
      requests.push(JSON.parse(JSON.stringify(request.messages)) as JsonObject[]);
      return queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
    },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => config.store }, stores: { ephemeral: 'e', durable: 'd' } });
  const session = (): Session => (config.agent ? harness.forAgent('support') : harness)
    .for({ type: 'User', id: 1 }).session('seal') as unknown as Session;
  return { runtime, session, queue, ran, ephemeral, requests };
}

/** The first assistant step's stored row. */
const storedStep = async (session: Session): Promise<JsonObject> => (await session.thread().messages())
  .map(({ message }) => message).find((message) => message.type === 'assistant' && Array.isArray(message.tool_calls) && message.tool_calls.length > 0)!;

/** The step as the next request carries it. */
const sentStep = (requests: JsonObject[][]): JsonObject => requests[1]!
  .find((message) => message.type === 'assistant' && Array.isArray(message.tool_calls) && message.tool_calls.length > 0)!;

function rawIn(held: readonly string[], marks: readonly string[] = RAW_MARKS): string[] {
  return held.filter((entry) => marks.some((mark) => entry.includes(mark)));
}

/** Every call item's argument fields: JSON text of an object, an object, or the marker. Nothing else is valid to send back. */
function callFieldsValid(step: JsonObject): boolean {
  const content = step.additional_content as JsonObject;
  const fields: unknown[] = [];
  for (const list of ['output_items', 'content_blocks', 'tool_calls']) {
    for (const item of (content[list] as JsonObject[] | undefined) ?? []) {
      if (item.type === 'function_call') fields.push(item.arguments);
      if (item.type === 'tool_use') fields.push(item.input, ...('partial_json' in item ? [item.partial_json] : []));
      if (typeof item.function === 'object' && item.function !== null) fields.push((item.function as JsonObject).arguments);
    }
  }
  return fields.every((field) => {
    if (field === ']') return true;
    if (typeof field === 'string') { try { const v: unknown = JSON.parse(field); return typeof v === 'object' && v !== null && !Array.isArray(v); } catch { return false; } }
    return typeof field === 'object' && field !== null && !Array.isArray(field);
  });
}

async function step(make: () => Promise<Config>, response: LlmResponse, check: (r: ReturnType<typeof rig>, stored: JsonObject, held: string[]) => void | Promise<void>): Promise<void> {
  const config = await make();
  try {
    const r = rig(config);
    r.queue.push(response);
    await r.runtime.send(r.session(), 'go');
    await check(r, await storedStep(r.session()), [...await config.held(), ...r.ephemeral.kept]);
  } finally {
    await config.done();
  }
}

describe('provider items are sealed by item type and identity, never by value (G-472, G-494)', () => {
  for (const [name, make] of configs) {
    it(`${name}: a refused call beside a no-arguments call: the sibling's {} stays {} in the store and in the next request, which is valid; an unrelated {} is unchanged`, async () => {
      await step(make, {
        text: '', finishReason: 'tool_calls',
        toolCalls: [{ id: 't1', name: 'echo', arguments: REFUSED as unknown as JsonObject }, { id: 't2', name: 'ping', arguments: {} }],
        additionalContent: {
          content_blocks: [
            { type: 'tool_use', id: 't1', name: 'echo', input: REFUSED },
            { type: 'tool_use', id: 't2', name: 'ping', input: {} },
            { type: 'text', text: '', citations: {} },
          ],
          meta: { cache: {} },
        },
      }, (r, stored, held) => {
        expect(r.ran).toEqual([['ping', {}]]);
        const content = stored.additional_content as JsonObject;
        expect(content.content_blocks).toEqual([
          { type: 'tool_use', id: 't1', name: 'echo', input: ']' },
          { type: 'tool_use', id: 't2', name: 'ping', input: {} },
          { type: 'text', text: '', citations: {} },
        ]);
        expect(content.meta).toEqual({ cache: {} });
        expect(stored.tool_calls).toMatchObject([{ id: 't1', arguments: ']', arguments_malformed: true }, { id: 't2', arguments: {} }]);
        const sent = sentStep(r.requests);
        expect((sent.additional_content as JsonObject).content_blocks).toEqual(content.content_blocks);
        expect((sent.additional_content as JsonObject).meta).toEqual({ cache: {} });
        expect(callFieldsValid(sent)).toBe(true);
        expect(rawIn(held)).toEqual([]);
      });
    });

    it(`${name}: a Chat Completions entry's nested function.arguments holds its call's stored form: usable as canonical JSON text, refused as "]" (and the call never runs)`, async () => {
      await step(make, {
        text: '', finishReason: 'tool_calls',
        toolCalls: [{ id: 'm1', name: 'echo', arguments: USABLE as unknown as JsonObject }, { id: 'm2', name: 'echo', arguments: {} }],
        additionalContent: { tool_calls: [
          { id: 'm1', type: 'function', function: { name: 'echo', arguments: USABLE } },
          // The entry is what the call is read from: refused here, refused.
          { id: 'm2', type: 'function', function: { name: 'echo', arguments: REFUSED } },
        ] },
      }, (r, stored, held) => {
        expect(r.ran).toEqual([['echo', { city: 'Paris' }]]);
        expect((stored.additional_content as JsonObject).tool_calls).toEqual([
          { id: 'm1', type: 'function', function: { name: 'echo', arguments: '{"city":"Paris"}' } },
          { id: 'm2', type: 'function', function: { name: 'echo', arguments: ']' } },
        ]);
        expect(stored.tool_calls).toMatchObject([{ id: 'm1', arguments: { city: 'Paris' } }, { id: 'm2', arguments: ']', arguments_malformed: true }]);
        expect(callFieldsValid(sentStep(r.requests))).toBe(true);
        expect(rawIn(held)).toEqual([]);
      });
    });

    it(`${name}: a Responses item is tied by call_id when its id differs from the call's, and a nested function.arguments it carries is sealed with it`, async () => {
      await step(make, {
        text: '', finishReason: 'tool_calls',
        toolCalls: [{ id: 'fc_1', resultId: 'call_1', name: 'echo', arguments: { city: 'Paris' } }],
        additionalContent: { output_items: [
          { type: 'function_call', id: 'fc_other', call_id: 'call_1', name: 'echo', arguments: `${USABLE} `, function: { name: 'echo', arguments: `${REFUSED}` } },
        ] },
      }, (r, stored, held) => {
        // The nested copy decides nothing on a function_call: the call runs.
        expect(r.ran).toEqual([['echo', { city: 'Paris' }]]);
        expect((stored.additional_content as JsonObject).output_items).toEqual([
          { type: 'function_call', id: 'fc_other', call_id: 'call_1', name: 'echo', arguments: '{"city":"Paris"}', function: { name: 'echo', arguments: '{"city":"Paris"}' } },
        ]);
        expect(callFieldsValid(sentStep(r.requests))).toBe(true);
        expect(rawIn(held)).toEqual([]);
      });
    });

    it(`${name}: an Anthropic block whose id no call carries is sealed on its own value, a streamed partial_json fragment included`, async () => {
      await step(make, {
        text: '', finishReason: 'tool_calls',
        toolCalls: [{ id: 'toolu_1', name: 'echo', arguments: { city: 'Paris' } }],
        additionalContent: { content_blocks: [
          { type: 'tool_use', id: 'toolu_1', name: 'echo', input: { city: 'Paris' } },
          { type: 'tool_use', id: 'toolu_x', name: 'echo', input: USABLE, partial_json: REFUSED.slice(0, 15) },
          { type: 'tool_use', id: 'toolu_y', name: 'echo', input: { city: 'Rome' }, partial_json: USABLE },
        ] },
      }, (r, stored, held) => {
        expect(r.ran).toEqual([['echo', { city: 'Paris' }]]);
        expect((stored.additional_content as JsonObject).content_blocks).toEqual([
          { type: 'tool_use', id: 'toolu_1', name: 'echo', input: { city: 'Paris' } },
          { type: 'tool_use', id: 'toolu_x', name: 'echo', input: '{"city":"Paris"}', partial_json: ']' },
          { type: 'tool_use', id: 'toolu_y', name: 'echo', input: { city: 'Rome' }, partial_json: '{"city":"Paris"}' },
        ]);
        expect(rawIn(held)).toEqual([]);
      });
    });

    it(`${name}: a custom tool's free-text input round-trips byte for byte beside a refused function_call that is sealed`, async () => {
      const freeText = 'printf "%s"   {"city":   "Par';
      await step(make, {
        text: '', finishReason: 'tool_calls',
        toolCalls: [{ id: 'fc_1', resultId: 'call_1', name: 'echo', arguments: REFUSED as unknown as JsonObject }],
        additionalContent: { output_items: [
          { type: 'custom_tool_call', id: 'ctc_1', call_id: 'call_c', name: 'shell', input: freeText },
          { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: REFUSED },
          { type: 'reasoning', id: 'rs_1', summary: [], content: {} },
        ] },
      }, (r, stored, held) => {
        expect(r.ran).toEqual([]);
        expect((stored.additional_content as JsonObject).output_items).toEqual([
          { type: 'custom_tool_call', id: 'ctc_1', call_id: 'call_c', name: 'shell', input: freeText },
          { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: ']' },
          { type: 'reasoning', id: 'rs_1', summary: [], content: {} },
        ]);
        expect(((sentStep(r.requests).additional_content as JsonObject).output_items as JsonObject[])[0]).toEqual({ type: 'custom_tool_call', id: 'ctc_1', call_id: 'call_c', name: 'shell', input: freeText });
        expect(rawIn(held, ['RAWSECRET'])).toEqual([]);
      });
    });
  }
});
