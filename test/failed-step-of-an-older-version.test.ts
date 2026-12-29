import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest, LlmResponse } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry } from '../src/index.js';

/** A conversation whose last step failed, as 0.11.3 stored it, continued by this version. Judged by the stored rows, the next request and what ran. */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const call = { id: 'c1', name: 'pay', arguments: { to: 'ALICE' }, result_id: null, reasoning_id: null, reasoning_summary: null };
/** The thread of 0.11.3 after a reply with the call `c1` that ended with `finish`, written by hand from its source. */
const stored = (finish: string): JsonObject[] => [
  { position: 1, run_id: 'run_1', recorded_at: '2026-12-01T09:00:00.000Z', harness: true, message: { type: 'user', content: 'go' } },
  { position: 2, run_id: 'run_1', recorded_at: '2026-12-01T09:00:00.000Z', harness: true, message: { type: 'assistant', content: 'partial', tool_calls: [call], additional_content: {}, tool_approval_requests: [] } },
  { position: 3, run_id: 'run_1', recorded_at: '2026-12-01T09:00:00.000Z', harness: true, message: { type: 'tool_result', tool_results: [{ tool_call_id: 'c1', tool_name: 'pay', args: { to: 'ALICE' }, result: `Not run: model step failed (${finish}).`, tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [], harness_answers_step: { position: 2 } } },
];

function app(asks: boolean, replies: LlmResponse[] = []) {
  const durable = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(structuredClone({ ...request, tools: [] })); return replies.shift() ?? { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry().register({ name: 'pay', handle: (args: JsonObject) => { ran.push(String(args.to)); return 'paid'; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 6, requires_approval: asks ? ['pay'] : [] } } }),
  });
  return { durable, session, agent, ran, requests };
}

describe.each([['a tool that asks', true], ['a tool that asks nobody', false]])('a failed step with a call to %s', (_tool, asks) => {
  for (const finish of ['error', 'unknown'] as const) {
    it(`is stored in the rows below (${finish})`, async () => {
      const r = app(asks, [{ text: 'partial', finishReason: finish, toolCalls: [{ id: 'c1', name: 'pay', arguments: { to: 'ALICE' } }] }]);
      await expect(r.agent.send(r.session, 'go')).rejects.toMatchObject({ code: 'model_step_failed' });
      const rows = (await r.session.thread().messages()).map(({ position, harness, message }) => ({ position, harness, message }));
      expect(rows).toEqual(stored(finish).map(({ position, harness, message }) => ({ position, harness, message })));
    });

    it.each([['a new message', 'and now?'], ['an empty send', '']])(`its call does not run and the model reads that once (${finish}), after %s`, async (_name, prompt) => {
      const r = app(asks);
      await r.durable.put(`${r.session.key()}:thread`, { messages: stored(finish) });
      const answer = await r.agent.send(r.session, prompt);
      const results = r.requests[0]!.messages.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((entry) => [entry.tool_call_id, entry.result]);
      expect({ ran: r.ran, waits: answer.pendingApprovals.length, text: answer.text, requests: r.requests.length, results })
        .toEqual({ ran: [], waits: 0, text: 'done', requests: 1, results: [['c1', `Not run: model step failed (${finish}).`]] });
    });
  }
});
