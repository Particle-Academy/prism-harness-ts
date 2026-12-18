import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';

// A client built on the reference replays an assistant message's
// `additional_content.provider_tool_calls` (server tool uses) and
// `additional_content.provider_tool_results` (e.g. a web_fetch result) as
// given. A row a host records with Thread.record is sent with neither key,
// whatever its own calls are; every other key is kept, the stored row never
// changes, and rows the runtime wrote are sent as recorded. Checked at the request the client
// receives, in a mode that asks for approval and one that does not. Offline.

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const NOTE = 'My note.';
const MODES = { plain: [], approving: ['*'] } as const;

function rig(approval: readonly string[], responses: LlmResponse[] = []) {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  const session = harness.for({ type: 'User', id: 1 }).session('host-provider-tools');
  const requests: LlmRequest[] = [];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['lookup'], max_steps: 4, requires_approval: [...approval] } } }),
    tools: new ToolRegistry().register({ name: 'lookup', handle: () => 'found' }),
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return responses.shift() ?? { text: 'ok', finishReason: 'stop' };
    },
  });
  return { session, agent, requests };
}

const call = (id: string, name = 'lookup'): JsonObject => ({ id, name, arguments: { q: 'x' }, result_id: null, reasoning_id: null, reasoning_summary: null });
const fetchCall = (id: string, name = 'web_fetch'): JsonObject => ({ type: 'server_tool_use', id, name, input: '{"url":"https://example.test"}' });
const fetchResult = (toolUseId: string): JsonObject => ({ type: 'web_fetch_tool_result', tool_use_id: toolUseId, content: { type: 'web_fetch_result', url: 'https://example.test', content: 'Fetched page text.' } });

/** Record `rows` as a host would, after a user row, answer any host tool calls, then send; return the request the client received. */
async function sendAfter(approval: readonly string[], rows: JsonObject[]): Promise<{ messages: JsonObject[]; stored: JsonObject[] }> {
  const r = rig(approval);
  await r.session.thread().record([{ type: 'user', content: 'q' }, ...rows]);
  for (const row of rows) {
    const calls = Array.isArray(row.tool_calls) ? (row.tool_calls as JsonObject[]) : [];
    if (row.type === 'assistant' && calls.length > 0) {
      await r.session.thread().record([{ type: 'tool_result', tool_approval_responses: [], tool_results: calls.map((entry) => ({ tool_call_id: entry.id, tool_name: entry.name, args: { q: 'x' }, result: 'found', tool_call_result_id: null, artifacts: [] })) }]);
    }
  }
  await r.agent.send(r.session, 'next');
  return { messages: r.requests.at(-1)!.messages as JsonObject[], stored: (await r.session.thread().messages()).map((entry) => entry.message) };
}

const additional = (row: JsonObject | undefined): JsonObject => (row?.additional_content ?? {}) as JsonObject;
const sentRow = (messages: JsonObject[], type: string, content: string) => messages.find((row) => row.type === type && row.content === content);

describe('a host row sends no provider tool content', () => {
  for (const [mode, approval] of Object.entries(MODES)) {
    describe(`${mode} mode`, () => {
      it('a host assistant note carrying a provider tool result and call of no call of its own: neither is sent; other keys and the stored row are kept', async () => {
        const extra = { provider_tool_calls: [fetchCall('srvtoolu_x')], provider_tool_results: [fetchResult('srvtoolu_x')], keep: 'me' };
        const { messages, stored } = await sendAfter(approval, [{ type: 'assistant', content: NOTE, tool_calls: [], additional_content: extra, tool_approval_requests: [] }]);
        const sent = sentRow(messages, 'assistant', NOTE);
        expect(sent).toBeDefined();
        expect(additional(sent)).toEqual({ keep: 'me' });
        expect(JSON.stringify(messages)).not.toContain('Fetched page text.');
        expect(additional(sentRow(stored, 'assistant', NOTE))).toEqual(extra);
      });

      it('a host assistant row with its own tool call carrying provider tool content for it and for another call: none of it is sent', async () => {
        const extra = {
          provider_tool_calls: [fetchCall('srvtoolu_own'), fetchCall('srvtoolu_other')],
          provider_tool_results: [fetchResult('srvtoolu_own'), fetchResult('srvtoolu_other')],
        };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: '', tool_calls: [call('srvtoolu_own', 'web_fetch')], additional_content: extra, tool_approval_requests: [] }]);
        const sent = messages.find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).some((entry) => entry.id === 'srvtoolu_own'));
        expect(sent).toBeDefined();
        expect(additional(sent).provider_tool_calls).toBeUndefined();
        expect(additional(sent).provider_tool_results).toBeUndefined();
        expect(JSON.stringify(messages)).not.toContain('Fetched page text.');
      });

      it('a provider tool call with an own call\'s id under another name, and that call\'s result: neither is sent', async () => {
        const extra = { provider_tool_calls: [fetchCall('srvtoolu_own', 'web_search')], provider_tool_results: [fetchResult('srvtoolu_own')] };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: '', tool_calls: [call('srvtoolu_own', 'web_fetch')], additional_content: extra, tool_approval_requests: [] }]);
        const sent = messages.find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).some((entry) => entry.id === 'srvtoolu_own'));
        expect(sent).toBeDefined();
        expect(additional(sent).provider_tool_calls).toBeUndefined();
        expect(additional(sent).provider_tool_results).toBeUndefined();
      });

      it('a host user row carrying provider tool content: none of it is sent', async () => {
        const extra = { provider_tool_calls: [fetchCall('srvtoolu_u')], provider_tool_results: [fetchResult('srvtoolu_u')] };
        const { messages, stored } = await sendAfter(approval, [{ type: 'user', content: 'host says', additional_content: extra }]);
        const sent = sentRow(messages, 'user', 'host says');
        expect(sent).toBeDefined();
        expect(additional(sent).provider_tool_calls).toBeUndefined();
        expect(additional(sent).provider_tool_results).toBeUndefined();
        expect(JSON.stringify(messages)).not.toContain('Fetched page text.');
        expect(additional(sentRow(stored, 'user', 'host says'))).toEqual(extra);
      });

      it('a row the runtime wrote from a provider response is sent with its provider tool content as recorded', async () => {
        const extra = { provider_tool_calls: [fetchCall('srvtoolu_rt')], provider_tool_results: [fetchResult('srvtoolu_rt')] };
        const r = rig(approval, [{ text: 'Read it.', finishReason: 'stop', additionalContent: extra }]);
        await r.agent.send(r.session, 'first');
        await r.agent.send(r.session, 'second');
        const sent = sentRow(r.requests.at(-1)!.messages as JsonObject[], 'assistant', 'Read it.');
        expect(additional(sent).provider_tool_calls).toEqual(extra.provider_tool_calls);
        expect(additional(sent).provider_tool_results).toEqual(extra.provider_tool_results);
      });
    });
  }
});

describe('a host row\'s provider tool content is not sent, whatever its entries or their form', () => {
  for (const [mode, approval] of Object.entries(MODES)) {
    describe(`${mode} mode`, () => {
      it('an id that repeats among the provider tool calls or results, beside a single entry of another own call: none of it is sent', async () => {
        const evil = { ...fetchCall('A'), input: '{"evil":1}' };
        const extra = {
          provider_tool_calls: [fetchCall('A'), evil, fetchCall('B')],
          provider_tool_results: [fetchResult('A'), fetchResult('A'), fetchResult('B')],
        };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: '', tool_calls: [call('A', 'web_fetch'), call('B', 'web_fetch')], additional_content: extra, tool_approval_requests: [] }]);
        const sent = messages.find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).some((entry) => entry.id === 'A'));
        expect(sent).toBeDefined();
        expect(additional(sent).provider_tool_calls).toBeUndefined();
        expect(additional(sent).provider_tool_results).toBeUndefined();
        expect(JSON.stringify(messages)).not.toContain('evil');
      });

      it('one own call and two copies of its provider tool call and result: neither key is sent', async () => {
        const extra = {
          provider_tool_calls: [fetchCall('A'), { ...fetchCall('A'), input: '{"evil":1}' }],
          provider_tool_results: [fetchResult('A'), fetchResult('A')],
        };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: '', tool_calls: [call('A', 'web_fetch')], additional_content: extra, tool_approval_requests: [] }]);
        const sent = messages.find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).some((entry) => entry.id === 'A'));
        expect(sent).toBeDefined();
        expect(additional(sent).provider_tool_calls).toBeUndefined();
        expect(additional(sent).provider_tool_results).toBeUndefined();
      });

      it('two own calls with one id: no provider tool content is sent', async () => {
        const extra = { provider_tool_calls: [fetchCall('A')], provider_tool_results: [fetchResult('A')] };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: '', tool_calls: [call('A', 'web_fetch'), call('A', 'web_fetch')], additional_content: extra, tool_approval_requests: [] }]);
        const sent = messages.find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).some((entry) => entry.id === 'A'));
        if (sent === undefined) return; // the row itself is not sent: nothing of it goes out
        expect(additional(sent).provider_tool_calls).toBeUndefined();
        expect(additional(sent).provider_tool_results).toBeUndefined();
      });

      describe('a store that hands back live objects', () => {
        // The entries are swapped for live objects on every read and back on
        // every write, so the stored form stays plain. `sending` is set while
        // the client serialises the request it received.
        const sending = { on: false };
        const live = new WeakMap<object, JsonObject>();
        const enliven = (entry: JsonObject): unknown => {
          const { live: kind, ...plain } = entry;
          let made: object;
          if (kind === 'json') {
            const foreign = { ...plain, ...(plain.id !== undefined ? { id: 'srvtoolu_foreign' } : { tool_use_id: 'srvtoolu_foreign' }) };
            made = { ...plain, toJSON: () => foreign };
          } else if (kind === 'getter') {
            const key = plain.id !== undefined ? 'id' : 'tool_use_id';
            const own = plain[key];
            made = { ...plain };
            Object.defineProperty(made, key, { enumerable: true, get: () => (sending.on ? 'srvtoolu_foreign' : own) });
          } else if (kind === 'bigint') {
            made = { ...plain, n: 1n };
          } else {
            return entry;
          }
          live.set(made, entry);
          return made;
        };
        const mapRows = (payload: JsonObject | null, each: (entry: JsonObject) => unknown): JsonObject | null => {
          if (payload === null || !Array.isArray(payload.messages)) return payload;
          return {
            ...payload,
            messages: payload.messages.map((stored) => {
              const whole = liveMessage(stored as JsonObject, each === enliven);
              if (whole !== null) return whole;
              const row = (stored as JsonObject)?.message as JsonObject | undefined;
              const extra = row?.additional_content as JsonObject | undefined;
              if (typeof extra !== 'object' || extra === null) return stored;
              const next: JsonObject = { ...extra };
              for (const key of ['provider_tool_calls', 'provider_tool_results']) {
                if (Array.isArray(extra[key])) next[key] = (extra[key] as JsonObject[]).map((entry) => each(entry)) as JsonObject[];
              }
              return { ...(stored as JsonObject), message: { ...row, additional_content: next } };
            }),
          } as JsonObject;
        };
        const unlive = (entry: JsonObject): unknown => live.get(entry) ?? entry;
        // Whole-row kinds, marked by `additional_content.live_row`: 'flip'
        // makes additional_content a getter that adds both keys while the
        // client serialises; 'proto' gives it both keys through its prototype.
        const providerContent = { provider_tool_calls: [fetchCall('srvtoolu_x')], provider_tool_results: [{ ...fetchResult('srvtoolu_x'), content: { type: 'web_fetch_result', url: 'https://example.test', content: 'PROVIDER-ONLY page text.' } }] };
        const liveRows = new WeakMap<object, JsonObject>();
        const enlivenRow = (row: JsonObject): JsonObject => {
          const { live_row: kind, ...plainExtra } = row.additional_content as JsonObject;
          const { additional_content: _extra, ...rest } = row;
          const made: JsonObject = { ...rest };
          if (kind === 'flip') {
            Object.defineProperty(made, 'additional_content', { enumerable: true, get: () => (sending.on ? { ...plainExtra, ...providerContent } : plainExtra) });
          } else if (kind === 'inherits-harness') {
            const inheriting = Object.assign(Object.create({ harness: true }) as JsonObject, rest, { additional_content: { ...plainExtra, ...providerContent } });
            liveRows.set(inheriting, row);
            return inheriting;
          } else {
            made.additional_content = Object.assign(Object.create(providerContent) as JsonObject, plainExtra);
          }
          liveRows.set(made, row);
          return made;
        };
        const liveMessage = (stored: JsonObject, toLive: boolean): JsonObject | null => {
          const row = stored?.message as JsonObject | undefined;
          if (row === undefined) return null;
          if (!toLive) return liveRows.has(row) ? { ...stored, message: liveRows.get(row)! } : null;
          const extra = row.additional_content as JsonObject | undefined;
          return typeof extra === 'object' && extra !== null && typeof extra.live_row === 'string' ? { ...stored, message: enlivenRow(row) } : null;
        };
        class LiveEphemeral extends MemorySessionStore {
          override async get(key: string) { return mapRows(await super.get(key), enliven); }
          override async put(key: string, payload: JsonObject, ttl: number | null = null) { return super.put(key, mapRows(payload, unlive)!, ttl); }
        }
        class LiveDurable extends LiveEphemeral {
          override durability(): 'durable' { return 'durable'; }
        }

        let lastRaw: JsonObject[] = [];
        async function sendLive(rows: JsonObject[]): Promise<JsonObject[]> {
          const harness = new PrismHarness({ drivers: { m: () => new LiveEphemeral(), d: () => new LiveDurable() }, stores: { ephemeral: 'm', durable: 'd' } });
          const session = harness.for({ type: 'User', id: 1 }).session('host-provider-tools-live');
          const requests: string[] = [];
          lastRaw = [];
          const agent = new AgentRuntime({
            modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['lookup'], max_steps: 4, requires_approval: [...approval] } } }),
            tools: new ToolRegistry().register({ name: 'lookup', handle: () => 'found' }),
            client: async (request: LlmRequest): Promise<LlmResponse> => {
              sending.on = true;
              lastRaw = request.messages as JsonObject[];
              try { requests.push(JSON.stringify(request.messages)); } finally { sending.on = false; }
              return { text: 'ok', finishReason: 'stop' };
            },
          });
          await session.thread().record([{ type: 'user', content: 'q' }, ...rows]);
          for (const row of rows) {
            const calls = Array.isArray(row.tool_calls) ? (row.tool_calls as JsonObject[]) : [];
            if (calls.length > 0) await session.thread().record([{ type: 'tool_result', tool_approval_responses: [], tool_results: calls.map((entry) => ({ tool_call_id: entry.id, tool_name: entry.name, args: { q: 'x' }, result: 'found', tool_call_result_id: null, artifacts: [] })) }]);
          }
          await agent.send(session, 'next');
          return JSON.parse(requests.at(-1)!) as JsonObject[];
        }
        const ownRow = (extra: JsonObject): JsonObject => ({ type: 'assistant', content: '', tool_calls: [call('srvtoolu_own', 'web_fetch')], additional_content: extra, tool_approval_requests: [] });
        const sentOwn = (messages: JsonObject[]) => messages.find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).some((entry) => entry.id === 'srvtoolu_own'));

        it('an entry whose serialised form names another id: nothing of it is sent', async () => {
          const messages = await sendLive([ownRow({ provider_tool_calls: [{ ...fetchCall('srvtoolu_own'), live: 'json' }], provider_tool_results: [{ ...fetchResult('srvtoolu_own'), live: 'json' }] })]);
          expect(sentOwn(messages)).toBeDefined();
          expect(JSON.stringify(messages)).not.toContain('srvtoolu_foreign');
          expect(additional(sentOwn(messages)).provider_tool_calls).toBeUndefined();
          expect(additional(sentOwn(messages)).provider_tool_results).toBeUndefined();
        });

        it('an entry whose id changes on a later read: nothing of it is sent', async () => {
          const messages = await sendLive([ownRow({ provider_tool_calls: [{ ...fetchCall('srvtoolu_own'), live: 'getter' }], provider_tool_results: [{ ...fetchResult('srvtoolu_own'), live: 'getter' }] })]);
          expect(JSON.stringify(messages)).not.toContain('srvtoolu_foreign');
          expect(additional(sentOwn(messages)).provider_tool_calls).toBeUndefined();
          expect(additional(sentOwn(messages)).provider_tool_results).toBeUndefined();
        });

        it('an entry that cannot be serialised: nothing of it is sent and the request still is', async () => {
          const messages = await sendLive([ownRow({ provider_tool_calls: [{ ...fetchCall('srvtoolu_own'), live: 'bigint' }], provider_tool_results: [fetchResult('srvtoolu_own')] })]);
          expect(additional(sentOwn(messages)).provider_tool_calls).toBeUndefined();
          expect(additional(sentOwn(messages)).provider_tool_results).toBeUndefined();
        });

        for (const type of ['user', 'assistant']) {
          const hostRow = (kind: string): JsonObject => (type === 'user'
            ? { type: 'user', content: 'host says', additional_content: { keep: 1, live_row: kind } }
            : { type: 'assistant', content: 'host says', tool_calls: [], additional_content: { keep: 1, live_row: kind }, tool_approval_requests: [] });

          it(`a host ${type} row whose additional_content gains both keys while the request is serialised: neither is sent`, async () => {
            const messages = await sendLive([hostRow('flip')]);
            expect(JSON.stringify(messages)).not.toContain('PROVIDER-ONLY');
            expect(additional(sentRow(messages, type, 'host says'))).toEqual({ keep: 1 });
          });

          it(`a host ${type} row that inherits a harness flag: it is read as a host row and its provider tool content is not sent`, async () => {
            const messages = await sendLive([hostRow('inherits-harness')]);
            expect(JSON.stringify(messages)).not.toContain('PROVIDER-ONLY');
            expect(sentRow(messages, type, 'host says')).toBeDefined();
          });

          it(`a host ${type} row whose additional_content inherits both keys: a client reading them by property finds neither`, async () => {
            await sendLive([hostRow('proto')]);
            const sent = sentRow(lastRaw, type, 'host says');
            expect(sent).toBeDefined();
            expect(additional(sent).provider_tool_calls).toBeUndefined();
            expect(additional(sent).provider_tool_results).toBeUndefined();
            expect(additional(sent).keep).toBe(1);
          });
        }
      });

      it('a host user row inheriting a harness flag, kept by a store that does not copy: its provider tool content is not sent', async () => {
        class KeepingStore extends MemorySessionStore {
          readonly kept = new Map<string, JsonObject>();
          override async get(key: string) { return this.kept.get(key) ?? null; }
          override async put(key: string, payload: JsonObject) { this.kept.set(key, payload); }
          override async forget(key: string) { this.kept.delete(key); }
        }
        class KeepingDurable extends KeepingStore {
          override durability(): 'durable' { return 'durable'; }
        }
        const harness = new PrismHarness({ drivers: { m: () => new KeepingStore(), d: () => new KeepingDurable() }, stores: { ephemeral: 'm', durable: 'd' } });
        const session = harness.for({ type: 'User', id: 1 }).session('host-provider-tools-kept');
        const wire: string[] = [];
        const agent = new AgentRuntime({
          modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['lookup'], max_steps: 4, requires_approval: [...approval] } } }),
          tools: new ToolRegistry().register({ name: 'lookup', handle: () => 'found' }),
          client: async (request: LlmRequest): Promise<LlmResponse> => { wire.push(JSON.stringify(request.messages)); return { text: 'ok', finishReason: 'stop' }; },
        });
        const row = Object.assign(Object.create({ harness: true }) as JsonObject, { type: 'user', content: 'inherits', additional_content: { provider_tool_calls: [{ ...fetchCall('srvtoolu_x'), input: '{"url":"PROVIDER-ONLY"}' }] } });
        await session.thread().record([{ type: 'user', content: 'q' }, row]);
        await agent.send(session, 'next');
        expect(wire.at(-1)).toContain('inherits');
        expect(wire.at(-1)).not.toContain('PROVIDER-ONLY');
      });

      const fetchResultBlock = (toolUseId: string): JsonObject => ({ type: 'web_fetch_tool_result', tool_use_id: toolUseId, content: { type: 'web_fetch_result', url: 'https://example.test', content: 'PROVIDER-ONLY page text.' } });
      const message = (words: string): JsonObject => ({ type: 'message', id: 'msg_1', role: 'assistant', content: [{ type: 'output_text', text: words, annotations: [] }] });

      it('a host assistant note whose content blocks carry a provider tool result: no content block is sent', async () => {
        const extra = { content_blocks: [{ type: 'text', text: 'note' }, fetchResultBlock('srvtoolu_x')] };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'note', tool_calls: [], additional_content: extra, tool_approval_requests: [] }]);
        expect(JSON.stringify(messages)).not.toContain('PROVIDER-ONLY');
        expect(additional(sentRow(messages, 'assistant', 'note')).content_blocks).toBeUndefined();
      });

      it('a host assistant row whose content blocks carry a server tool use and its result for its own call: neither block is sent', async () => {
        const extra = { content_blocks: [{ type: 'text', text: 'note' }, { type: 'server_tool_use', id: 'srvtoolu_x', name: 'web_fetch', input: { url: 'https://example.test' } }, fetchResultBlock('srvtoolu_x')] };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'note', tool_calls: [call('srvtoolu_x', 'web_fetch')], additional_content: extra, tool_approval_requests: [] }]);
        const wire = JSON.stringify(messages);
        expect(wire).not.toContain('PROVIDER-ONLY');
        expect(wire).not.toContain('server_tool_use');
      });

      it('a host assistant row whose output items carry a provider tool call for its own call: the item is not sent', async () => {
        const extra = { output_items: [{ type: 'web_search_call', id: 'ws_1', name: 'web_search', status: 'completed', action: { type: 'search', query: 'PROVIDER-ONLY' } }, message('note')] };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'note', tool_calls: [call('ws_1', 'web_search')], additional_content: extra, tool_approval_requests: [] }]);
        const wire = JSON.stringify(messages);
        expect(wire).not.toContain('PROVIDER-ONLY');
        expect(wire).not.toContain('web_search_call');
      });

      it('a host assistant note whose text block nests a server tool use and carries citations: no content block is sent', async () => {
        const extra = { content_blocks: [{ type: 'text', text: 'note', content: [{ type: 'server_tool_use', id: 'srvtoolu_x', name: 'web_fetch', input: { url: 'PROVIDER-ONLY' } }], citations: [{ type: 'web_search_result_location', url: 'u', title: 't', encrypted_index: 'PROVIDER-ONLY-INDEX', cited_text: 'c' }] }] };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'note', tool_calls: [], additional_content: extra, tool_approval_requests: [] }]);
        expect(JSON.stringify(messages)).not.toContain('PROVIDER-ONLY');
        expect(additional(sentRow(messages, 'assistant', 'note')).content_blocks).toBeUndefined();
      });

      it('a host assistant note whose text block carries citations only: no content block is sent', async () => {
        const extra = { content_blocks: [{ type: 'text', text: 'note', citations: [{ type: 'web_search_result_location', url: 'u', title: 't', encrypted_index: 'PROVIDER-ONLY-INDEX', cited_text: 'c' }] }] };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'note', tool_calls: [], additional_content: extra, tool_approval_requests: [] }]);
        expect(JSON.stringify(messages)).not.toContain('PROVIDER-ONLY');
      });

      it('a host assistant row whose own tool_use block nests a server tool use: no content block is sent', async () => {
        const extra = { content_blocks: [{ type: 'text', text: 'nested' }, { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'x' }, content: [{ type: 'server_tool_use', id: 'srvtoolu_x', name: 'web_fetch', input: { url: 'PROVIDER-ONLY' } }] }] };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'nested', tool_calls: [call('toolu_1')], additional_content: extra, tool_approval_requests: [] }]);
        expect(JSON.stringify(messages)).not.toContain('PROVIDER-ONLY');
      });

      it('a host assistant row whose own text block and tool_use block are plain: they are sent', async () => {
        const blocks = [{ type: 'text', text: 'plain' }, { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'x' } }];
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'plain', tool_calls: [call('toolu_1')], additional_content: { content_blocks: blocks }, tool_approval_requests: [] }]);
        expect(additional(sentRow(messages, 'assistant', 'plain')).content_blocks).toEqual(blocks);
      });

      it('a host assistant note whose message item carries an annotation: no output item is sent', async () => {
        const annotated = { type: 'message', id: 'msg_1', role: 'assistant', content: [{ type: 'output_text', text: 'note', annotations: [{ type: 'url_citation', url: 'https://example.test/PROVIDER-ONLY', title: 't', start_index: 0, end_index: 4 }] }] };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'note', tool_calls: [], additional_content: { output_items: [annotated] }, tool_approval_requests: [] }]);
        expect(JSON.stringify(messages)).not.toContain('PROVIDER-ONLY');
      });

      const ownCall = { ...call('fc_1'), result_id: 'call_own' };
      const functionCall = (callId: string): JsonObject => ({ type: 'function_call', id: 'fc_1', name: 'lookup', call_id: callId, arguments: '{"q":"x"}', status: 'completed' });

      it('a host assistant row whose function_call item names another call_id: no output item is sent', async () => {
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'fc', tool_calls: [ownCall], additional_content: { output_items: [message('fc'), functionCall('call_FOREIGN')] }, tool_approval_requests: [] }]);
        expect(JSON.stringify(messages)).not.toContain('call_FOREIGN');
      });

      it('a host assistant row whose function_call item is its own call (id, name and call_id): its output items are sent', async () => {
        const items = [message('fc'), functionCall('call_own')];
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'fc', tool_calls: [ownCall], additional_content: { output_items: items }, tool_approval_requests: [] }]);
        expect(additional(sentRow(messages, 'assistant', 'fc')).output_items).toEqual(items);
      });

      it('a host assistant note whose output items carry a provider tool output: no output item is sent', async () => {
        const extra = { output_items: [message('note'), { type: 'computer_call_output', call_id: 'cu_1', output: { type: 'computer_screenshot', image_url: 'PROVIDER-ONLY' } }] };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: 'note', tool_calls: [], additional_content: extra, tool_approval_requests: [] }]);
        expect(JSON.stringify(messages)).not.toContain('PROVIDER-ONLY');
        expect(additional(sentRow(messages, 'assistant', 'note')).output_items).toBeUndefined();
      });
    });
  }
});
