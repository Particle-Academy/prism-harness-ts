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
// given. A row a host records with Thread.record is sent with those entries
// only when they belong to that row's own calls: a provider tool call whose id
// and name match one of the row's tool calls, a provider tool result whose
// tool_use_id is one of the row's tool call ids. Every other entry is left
// out of what the client receives; the stored row never changes, and rows the
// runtime wrote are sent as recorded. Checked at the request the client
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

describe('a host row sends only the provider tool content that belongs to its own calls', () => {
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

      it('a host assistant row with its own tool call carrying another call\'s provider tool result: only the entries of its own call are sent', async () => {
        const extra = {
          provider_tool_calls: [fetchCall('srvtoolu_own'), fetchCall('srvtoolu_other'), fetchCall('srvtoolu_own', 'web_search')],
          provider_tool_results: [fetchResult('srvtoolu_own'), fetchResult('srvtoolu_other')],
        };
        const { messages } = await sendAfter(approval, [{ type: 'assistant', content: '', tool_calls: [call('srvtoolu_own', 'web_fetch')], additional_content: extra, tool_approval_requests: [] }]);
        const sent = messages.find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).some((entry) => entry.id === 'srvtoolu_own'));
        expect(sent).toBeDefined();
        expect(additional(sent).provider_tool_calls).toEqual([fetchCall('srvtoolu_own')]);
        expect(additional(sent).provider_tool_results).toEqual([fetchResult('srvtoolu_own')]);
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
