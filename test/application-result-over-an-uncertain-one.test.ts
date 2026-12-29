import { expect, it } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, type JsonObject } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';
import { answeringStep } from '../src/thread-rows.js';

// Offline. Judged at what ran and at what the model reads.
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

it('the harness stored that a call may have run, and the application then records its result: the model reads the result, and the call does not run', async () => {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('uncertain');
  const ran: string[] = [];
  const requests: JsonObject[][] = [];
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(structuredClone(request.messages) as JsonObject[]); return { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry().register({ name: 'pay', handle: () => { ran.push('pay'); return 'PAID AGAIN'; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 6, requires_approval: ['pay'] } } }),
  });
  const result = (text: string): JsonObject => ({ type: 'tool_result', tool_approval_responses: [], tool_results: [{ tool_call_id: 'c', tool_name: 'pay', args: { n: 1 }, result: text, tool_call_result_id: null, artifacts: [] }] });
  const read = (): unknown[] => requests.at(-1)!.flatMap((row) => (row.tool_results ?? []) as JsonObject[]).map((entry) => entry.result);
  await session.thread().record([{ type: 'user', content: 'go' }], 'an earlier run', HARNESS_RECORDING);
  const [step] = await session.thread().record([{
    type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['pay'],
    tool_calls: [{ id: 'c', name: 'pay', arguments: { n: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null }],
    tool_approval_requests: [{ approval_id: 'apr_1', tool_call_id: 'c', arguments_format: 1 }],
  }], 'an earlier run', HARNESS_RECORDING);
  await session.thread().record([answeringStep(result('Tool call was interrupted, it may have run'), step!.position)], 'an earlier run', HARNESS_RECORDING);
  await agent.send(session, 'next');
  expect(read()).toEqual(['Tool call was interrupted, it may have run']);
  await session.thread().record([result('PAID, SAYS THE APPLICATION')]);
  for (const prompt of ['', 'again']) {
    await agent.send(session, prompt);
    expect(read()).toEqual(['PAID, SAYS THE APPLICATION']);
  }
  expect(ran).toEqual([]);
});
