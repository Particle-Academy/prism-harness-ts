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

// A refused call's provider items are sealed IN FULL, through the real store
// path: every argument field (`arguments`, `input`, `partial_json`, `args`,
// `parameters`) at any depth inside an item that names the refused call is
// "]" — a nested item inside it, a nested `function.arguments`, an argument
// field kept under another key — and the item is otherwise stored exactly as
// written, nothing added. An item that names it from inside a wrapper is found
// and sealed the same way, in each of the three item lists. Items naming no
// refused call are kept byte for byte. Checked in the stored rows, the rows
// read back, and the next request. Offline.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const RAW = 'RAWSECRET{"city": "Par';
const MARK = 'RAWSECRET';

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

type Config = { store: SessionStore; held: () => Promise<string[]>; done: () => Promise<void> };
const configs: [string, () => Promise<Config>][] = [
  ['memory store', async () => { const store = new Recording('durable'); return { store, held: async () => store.kept, done: async () => {} }; }],
  ['file store', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'prism-seal-full-'));
    return { store: new FileSessionStore(directory), held: () => filesUnder(directory), done: async () => { await rm(directory, { recursive: true, force: true }); } };
  }],
];

const MODE = { system_prompt: 'S.', tools: ['echo', 'ping'], max_steps: 4, requires_approval: [] };

function rig(config: Config) {
  const ephemeral = new Recording('volatile');
  const ran: [string, JsonObject][] = [];
  const queue: LlmResponse[] = [];
  const requests: JsonObject[][] = [];
  const modes = new ModeRegistry({ default: 'm', modes: { m: MODE } });
  const tools = new ToolRegistry();
  tools
    .register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(['echo', args]); return 'ok'; } }, 'seal-test')
    .register({ name: 'ping', handle: async (args: JsonObject) => { ran.push(['ping', args]); return 'pong'; } }, 'seal-test');
  const runtime = new AgentRuntime({
    modes,
    tools,
    client: async (request: { messages: readonly JsonObject[] }) => {
      requests.push(JSON.parse(JSON.stringify(request.messages)) as JsonObject[]);
      return queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
    },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => config.store }, stores: { ephemeral: 'e', durable: 'd' } });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('seal') as unknown as Session;
  return { runtime, session, queue, ran, ephemeral, requests };
}

const storedStep = async (session: Session): Promise<JsonObject> => (await session.thread().messages())
  .map(({ message }) => message).find((message) => message.type === 'assistant' && Array.isArray(message.tool_calls) && message.tool_calls.length > 0)!;

const sentStep = (requests: JsonObject[][]): JsonObject => requests[1]!
  .find((message) => message.type === 'assistant' && Array.isArray(message.tool_calls) && message.tool_calls.length > 0)!;

async function step(make: () => Promise<Config>, response: LlmResponse, check: (stored: JsonObject, sent: JsonObject, held: string[], ran: [string, JsonObject][]) => void): Promise<void> {
  const config = await make();
  try {
    const r = rig(config);
    r.queue.push(response);
    await r.runtime.send(r.session(), 'go');
    const held = [...await config.held(), ...r.ephemeral.kept];
    check(await storedStep(r.session()), sentStep(r.requests), held, r.ran);
  } finally {
    await config.done();
  }
}

const withMark = (held: readonly string[]): string[] => held.filter((entry) => entry.includes(MARK));

describe('a refused call\'s provider items are sealed in full', () => {
  for (const [name, make] of configs) {
    it(`${name}: nested items, a nested function.arguments and argument fields under other keys of the refused item are all "]"; nothing is added; siblings are kept`, async () => {
      const usableItem = { type: 'function_call', id: 'fc_2', call_id: 'call_2', name: 'ping', arguments: '{"x":1}', metadata: { input: 'kept-ping' } };
      const reasoning = { type: 'reasoning', id: 'rs_1', summary: [], meta: { input: 'unrelated', args: 'unrelated' } };
      await step(make, {
        text: '', finishReason: 'tool_calls',
        toolCalls: [
          { id: 'fc_1', resultId: 'call_1', name: 'echo', arguments: RAW as unknown as JsonObject },
          { id: 'fc_2', resultId: 'call_2', name: 'ping', arguments: { x: 1 } },
        ],
        additionalContent: { output_items: [
          {
            type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW,
            extra: { id: 'w', arguments: RAW },
            metadata: { input: RAW, note: 'kept' },
            steps: [{ args: RAW, label: 'a' }, [{ parameters: { deep: RAW } }]],
            function: { name: 'echo', arguments: RAW },
          },
          usableItem,
          reasoning,
        ] },
      }, (stored, sent, held, ran) => {
        expect(ran).toEqual([['ping', { x: 1 }]]);
        const expected = [
          {
            type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: ']',
            extra: { id: 'w', arguments: ']' },
            metadata: { input: ']', note: 'kept' },
            steps: [{ args: ']', label: 'a' }, [{ parameters: ']' }]],
            function: { name: 'echo', arguments: ']' },
          },
          usableItem,
          reasoning,
        ];
        expect((stored.additional_content as JsonObject).output_items).toEqual(expected);
        expect((sent.additional_content as JsonObject).output_items).toEqual(expected);
        expect(stored.tool_calls).toMatchObject([{ id: 'fc_1', arguments: ']', arguments_malformed: true }, { id: 'fc_2', arguments: { x: 1 } }]);
        expect(withMark(held)).toEqual([]);
      });
    });

    it(`${name}: a refused call's item inside a wrapper is found and sealed, at any depth of lists; a wrapper around a usable call's item is kept`, async () => {
      const usableWrapper = { type: 'wrapper', id: 'blk2', content: [{ type: 'tool_use', id: 'toolu_2', name: 'ping', input: { x: 1 } }], note: { input: 'keep' } };
      await step(make, {
        text: '', finishReason: 'tool_calls',
        toolCalls: [
          { id: 'toolu_1', name: 'echo', arguments: RAW as unknown as JsonObject },
          { id: 'toolu_2', name: 'ping', arguments: { x: 1 } },
        ],
        additionalContent: { content_blocks: [
          { type: 'wrapper', id: 'blk', content: [{ type: 'tool_use', id: 'toolu_1', name: 'echo', input: RAW, partial_json: RAW }] },
          usableWrapper,
          { type: 'group', id: 'g', items: [[{ type: 'wrapper', inner: { type: 'tool_use', id: 'toolu_1', input: { secret: RAW } } }]] },
        ] },
      }, (stored, sent, held, ran) => {
        expect(ran).toEqual([['ping', { x: 1 }]]);
        const expected = [
          { type: 'wrapper', id: 'blk', content: [{ type: 'tool_use', id: 'toolu_1', name: 'echo', input: ']', partial_json: ']' }] },
          usableWrapper,
          { type: 'group', id: 'g', items: [[{ type: 'wrapper', inner: { type: 'tool_use', id: 'toolu_1', input: ']' } }]] },
        ];
        expect((stored.additional_content as JsonObject).content_blocks).toEqual(expected);
        expect((sent.additional_content as JsonObject).content_blocks).toEqual(expected);
        expect(withMark(held)).toEqual([]);
      });
    });

    it(`${name}: an item naming the refused call by a nested link is sealed; items naming no refused call, and keys outside the three lists, are kept`, async () => {
      const accepted = { id: 'x2', type: 'preview', ref: { call_id: 'call_2' }, arguments: '{"y": 2}' };
      await step(make, {
        text: '', finishReason: 'tool_calls',
        toolCalls: [
          { id: 'fc_1', resultId: 'call_1', name: 'echo', arguments: RAW as unknown as JsonObject },
          { id: 'fc_2', resultId: 'call_2', name: 'ping', arguments: { y: 2 } },
        ],
        additionalContent: {
          output_items: [
            { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW },
            { type: 'note', id: 'n1', meta: { tool_use_id: 'call_1' }, input: RAW },
            { id: 'x1', type: 'preview', ref: { call_id: 'call_1' }, arguments: RAW },
            accepted,
          ],
          notes: 'call_1',
        },
      }, (stored, sent, held) => {
        for (const content of [stored.additional_content as JsonObject, sent.additional_content as JsonObject]) {
          expect(content.output_items).toEqual([
            { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: ']' },
            { type: 'note', id: 'n1', meta: { tool_use_id: 'call_1' }, input: ']' },
            { id: 'x1', type: 'preview', ref: { call_id: 'call_1' }, arguments: ']' },
            accepted,
          ]);
          expect(content.notes).toBe('call_1');
        }
        expect(withMark(held)).toEqual([]);
      });
    });

    it(`${name}: a refused item nested past the depth limit is sealed without overflowing the stack`, async () => {
      let deep: JsonObject = { input: RAW };
      for (let k = 0; k < 2000; k++) deep = { n: deep };
      await step(make, {
        text: '', finishReason: 'tool_calls',
        toolCalls: [{ id: 'fc_1', resultId: 'call_1', name: 'echo', arguments: RAW as unknown as JsonObject }],
        additionalContent: { output_items: [
          { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: RAW, extra: deep },
        ] },
      }, (stored, sent, held, ran) => {
        expect(ran).toEqual([]);
        for (const content of [stored.additional_content as JsonObject, sent.additional_content as JsonObject]) {
          const item = (content.output_items as JsonObject[])[0]!;
          expect(item).toMatchObject({ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: ']' });
          expect(JSON.stringify(item)).not.toContain(MARK);
        }
        expect(withMark(held)).toEqual([]);
      });
    });
  }
});
