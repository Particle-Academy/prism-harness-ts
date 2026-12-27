import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest, LlmToolCall } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';

/**
 * The application records results while a step runs. Judged by what ran, by the stored results in their
 * order and by what the model reads in the next request: one result for each call.
 */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

type Call = readonly [id: string, tool: 'weather' | 'pay', city: string];
const REPEATED = 'Tool call was not run because another call in this step has the same id';

/** `recorded`: the results the application records, in one row while the first call runs; with `each`, one while each call runs. A person has to approve `pay`, and says yes. */
async function step(calls: readonly Call[], recorded: readonly (readonly [id: string, city: string])[], streamed = false, each = false) {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const handle = async ({ city }: JsonObject): Promise<string> => {
    const nr = ran.push(String(city));
    const results = recorded.map(([id, place], at) => ({ tool_call_id: id, tool_name: 'weather', args: { city: place }, result: `app ${at + 1}`, tool_call_result_id: null, artifacts: [] }));
    const now = each ? results.slice(nr - 1, nr) : nr === 1 ? results : [];
    if (now.length > 0) await session.thread().record([{ type: 'tool_result', tool_approval_responses: [], tool_results: now }]);
    return `run ${nr}`;
  };
  const runtime = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length > 1 ? { text: 'done', finishReason: 'stop' }
        : { text: '', finishReason: 'tool_calls', toolCalls: calls.map(([id, name, city]): LlmToolCall => ({ id, name, arguments: { city } })) };
    },
    tools: new ToolRegistry().register({ name: 'weather', handle }).register({ name: 'pay', handle }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['weather', 'pay'], max_steps: 6, requires_approval: ['pay'] } } }),
  });
  const go = async () => {
    if (!streamed) return await runtime.send(session, 'go');
    const run = runtime.streamSteps(session, 'go');
    for (;;) { const next = await run.next(); if (next.done === true) return next.value; }
  };
  const { pendingApprovals } = await go();
  for (const { id } of pendingApprovals) await recordApproval(session, id, true);
  if (pendingApprovals.length > 0) await runtime.send(session, '');
  const results = (rows: readonly JsonObject[]): unknown[] => rows.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((one) => one.result);
  return { ran, asked: pendingApprovals.length, stored: results((await session.thread().messages()).map(({ message }) => message)), read: results(requests.at(-1)!.messages as unknown as JsonObject[]) };
}

describe('two calls without an id, and results the application records while they run', () => {
  it.each([['send()', false], ['streamSteps()', true]] as const)('through %s, the same arguments, one result: both calls run, and the model reads the result of each', async (_way, streamed) => {
    expect(await step([['', 'weather', 'Rome'], ['', 'weather', 'Rome']], [['', 'Rome']], streamed)).toEqual({ ran: ['Rome', 'Rome'], asked: 0, stored: ['app 1', 'run 1', 'run 2'], read: ['run 1', 'run 2'] });
  });

  it('a result with arguments that fit neither: both calls run, and it stands in place of the result of the first', async () => {
    expect(await step([['', 'weather', 'Paris'], ['', 'weather', 'Rome']], [['', 'Roma']])).toEqual({ ran: ['Paris', 'Rome'], asked: 0, stored: ['app 1', 'run 2'], read: ['app 1', 'run 2'] });
  });

  it('the same arguments, a result for each while the first runs: the second call does not run, and the model reads one result for each', async () => {
    expect(await step([['', 'weather', 'Rome'], ['', 'weather', 'Rome']], [['', 'Rome'], ['', 'Rome']])).toEqual({ ran: ['Rome'], asked: 0, stored: ['app 1', 'app 2', 'run 1'], read: ['run 1', 'app 2'] });
  });

  it.each([['send()', false], ['streamSteps()', true]] as const)('through %s, the same arguments, a result for each while it runs: both calls run, and the model reads the result of each', async (_way, streamed) => {
    expect(await step([['', 'weather', 'Rome'], ['', 'weather', 'Rome']], [['', 'Rome'], ['', 'Rome']], streamed, true)).toEqual({ ran: ['Rome', 'Rome'], asked: 0, stored: ['app 1', 'app 2', 'run 1', 'run 2'], read: ['run 1', 'run 2'] });
  });

  it('other arguments, a result for each: the second call does not run, and both results stand', async () => {
    expect(await step([['', 'weather', 'Paris'], ['', 'weather', 'Rome']], [['', 'Paris'], ['', 'Rome']])).toEqual({ ran: ['Paris'], asked: 0, stored: ['app 1', 'app 2'], read: ['app 1', 'app 2'] });
  });

  it('other arguments, a result for the second only: it does not run', async () => {
    expect(await step([['', 'weather', 'Paris'], ['', 'weather', 'Rome']], [['', 'Rome']])).toEqual({ ran: ['Paris'], asked: 0, stored: ['app 1', 'run 1'], read: ['run 1', 'app 1'] });
  });

  it('beside a call that waits for a person: that one does not run on a yes, and the model reads the result of each', async () => {
    expect(await step([['', 'weather', 'Rome'], ['', 'weather', 'Rome'], ['', 'pay', 'Oslo']], [['', 'Rome']]))
      .toEqual({ ran: ['Rome', 'Rome'], asked: 1, stored: ['app 1', 'run 1', 'run 2', 'run 1', 'run 2', REPEATED], read: ['run 1', 'run 2', REPEATED] });
  });

  it('beside a call that waits for a person, a result for each while it runs: that one does not run on a yes, and the model reads the result of each', async () => {
    expect(await step([['', 'weather', 'Rome'], ['', 'weather', 'Rome'], ['', 'pay', 'Oslo']], [['', 'Rome'], ['', 'Rome']], false, true))
      .toEqual({ ran: ['Rome', 'Rome'], asked: 1, stored: ['app 1', 'app 2', 'run 1', 'run 2', 'run 1', 'run 2', REPEATED], read: ['run 1', 'run 2', REPEATED] });
  });
});

describe('calls whose ids tell them apart', () => {
  it.each([['an id for one of them', 'c1', ''], ['an id for each', 'c1', 'c2']])('%s, a result for the second: it does not run, and the result stands', async (_what, first, second) => {
    expect(await step([[first, 'weather', 'Rome'], [second, 'weather', 'Rome']], [[second, 'Rome']])).toEqual({ ran: ['Rome'], asked: 0, stored: ['app 1', 'run 1'], read: ['app 1', 'run 1'] });
  });

  it('an id for each, a result for the call that runs: it stands, and no other outcome is stored for that call', async () => {
    expect(await step([['c1', 'weather', 'Rome'], ['c2', 'weather', 'Rome']], [['c1', 'Rome']])).toEqual({ ran: ['Rome', 'Rome'], asked: 0, stored: ['app 1', 'run 2'], read: ['app 1', 'run 2'] });
  });
});
