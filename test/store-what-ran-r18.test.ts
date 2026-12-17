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

// G-472 / thr-0056 (round 18, "store what ran"): a call is stored as what
// runs, at WRITE time, whoever writes it: a usable call as its decoded
// object ("", null, [], {} and "0" as {}), a refused one as "]" with
// arguments_malformed. The model's or the host's raw argument text is never
// persisted: not in the call, not in a provider item kept for the replay
// (Responses output_items, Anthropic content_blocks), not in a result entry.
// The oracle is the raw text itself, scanned in everything every store holds
// (a memory store's writes, a file store's files). Offline.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

// Raw text no canonical encoding produces: three spaces after a colon.
const USABLE = '{"city":   "Paris"}';
const HOST_USABLE = '{"q":   7}';
const REFUSED = 'RAWSECRET{"q": 1';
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

type Durable = { store: SessionStore; held: () => Promise<string[]>; done: () => Promise<void> };
const durables: [string, () => Promise<Durable>][] = [
  ['memory store', async () => { const store = new Recording('durable'); return { store, held: async () => store.kept, done: async () => {} }; }],
  ['file store', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'prism-what-ran-'));
    return { store: new FileSessionStore(directory), held: () => filesUnder(directory), done: async () => { await rm(directory, { recursive: true, force: true }); } };
  }],
];

function rig(durable: SessionStore) {
  const ephemeral = new Recording('volatile');
  const ran: JsonObject[] = [];
  const queue: LlmResponse[] = [];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['echo'], max_steps: 4, requires_approval: [] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(args); return 'ok'; } }),
    client: async () => queue.shift() ?? { text: 'Done.', finishReason: 'stop' },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('what-ran') as unknown as Session;
  return { runtime, session, queue, ran, ephemeral };
}

const storedCalls = async (session: Session): Promise<JsonObject[]> => (await session.thread().messages())
  .flatMap(({ message }) => (message.type === 'assistant' && Array.isArray(message.tool_calls) ? message.tool_calls as JsonObject[] : []));

function rawIn(held: readonly string[]): string[] {
  return held.filter((entry) => RAW_MARKS.some((mark) => entry.includes(mark)));
}

describe('a call is stored as what ran, at write time, and no raw argument text is persisted (thr-0056)', () => {
  for (const [name, make] of durables) {
    it(`${name}: a runtime call whose arguments are a usable string: stored and run as the decoded object; its provider items hold no raw text`, async () => {
      const { store, held, done } = await make();
      try {
        const r = rig(store);
        r.queue.push({
          text: '', finishReason: 'tool_calls',
          toolCalls: [{ id: 'm1', name: 'echo', arguments: USABLE as unknown as JsonObject }, { id: 'm2', name: 'echo', arguments: USABLE as unknown as JsonObject }],
          additionalContent: {
            output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'm1', name: 'echo', arguments: USABLE }],
            content_blocks: [{ type: 'tool_use', id: 'm2', name: 'echo', input: USABLE }],
          },
        });
        await r.runtime.send(r.session(), 'go');
        expect(r.ran).toEqual([{ city: 'Paris' }, { city: 'Paris' }]);
        expect((await storedCalls(r.session())).map((call) => call.arguments)).toEqual([{ city: 'Paris' }, { city: 'Paris' }]);
        expect(rawIn([...await held(), ...r.ephemeral.kept])).toEqual([]);
      } finally {
        await done();
      }
    });

    it(`${name}: a host row is stored as what would run: a usable string decoded, a refused one as "]" with arguments_malformed, its provider items and result args without raw text`, async () => {
      const { store, held, done } = await make();
      try {
        const r = rig(store);
        await r.session().thread().record([
          { type: 'user', content: 'q' },
          {
            type: 'assistant', content: '',
            tool_calls: [{ id: 'h1', name: 'echo', arguments: HOST_USABLE }, { id: 'h2', name: 'echo', arguments: REFUSED }],
            additional_content: { output_items: [
              { type: 'function_call', id: 'fc_h1', call_id: 'h1', name: 'echo', arguments: HOST_USABLE },
              { type: 'function_call', id: 'fc_h2', call_id: 'h2', name: 'echo', arguments: REFUSED },
            ] },
            tool_approval_requests: [],
          },
          { type: 'tool_result', tool_results: [
            { tool_call_id: 'h1', tool_name: 'echo', args: HOST_USABLE, result: 'host ran it', tool_call_result_id: null, artifacts: [] },
            { tool_call_id: 'h2', tool_name: 'echo', args: REFUSED, result: 'host refused it', tool_call_result_id: null, artifacts: [] },
          ], tool_approval_responses: [] } as unknown as JsonObject,
        ]);
        const calls = await storedCalls(r.session());
        expect(calls[0]).toMatchObject({ id: 'h1', arguments: { q: 7 } });
        expect(calls[0]).not.toHaveProperty('arguments_malformed');
        expect(calls[1]).toMatchObject({ id: 'h2', arguments: ']', arguments_malformed: true });
        expect(rawIn(await held())).toEqual([]);
      } finally {
        await done();
      }
    });

    it(`${name}: every empty form ("", null, [], {}, "0") is stored and run as {}`, async () => {
      const { store, done } = await make();
      try {
        const r = rig(store);
        const forms: unknown[] = ['', null, [], {}, '0', 'null', '[]', '{}'];
        r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: forms.map((form, at) => ({ id: `e${at}`, name: 'echo', arguments: form as JsonObject })) });
        await r.runtime.send(r.session(), 'go');
        await r.session().thread().record([
          { type: 'assistant', content: '', tool_calls: forms.map((form, at) => ({ id: `x${at}`, name: 'echo', arguments: form as JsonObject })), tool_approval_requests: [] },
        ]);
        expect(r.ran).toEqual(forms.map(() => ({})));
        expect((await storedCalls(r.session())).map((call) => call.arguments)).toEqual([...forms, ...forms].map(() => ({})));
      } finally {
        await done();
      }
    });
  }
});
