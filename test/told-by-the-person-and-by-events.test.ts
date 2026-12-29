import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  recordDecisions,
  type JsonObject,
  type LlmToolCall,
} from '../src/index.js';

// Two sentences of the README, judged by the requests the client receives, by
// what ran, and by every event and step the application is given. Offline.

const MAY_HAVE_RUN = 'Tool call was interrupted, it may have run';

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

function app(replies: LlmToolCall[][] = []) {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('told');
  const requests: JsonObject[][] = [];
  const events: string[] = [];
  const ran: string[] = [];
  const bus = new HarnessEvents();
  bus.listen((event) => { events.push(JSON.stringify(event)); });
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S', tools: ['pay'], max_steps: 6, requires_approval: ['pay'] } } }),
    tools: new ToolRegistry().register({ name: 'pay', handle: (args: JsonObject) => { ran.push(String(args.to)); return 'paid'; } }),
    client: async (request) => {
      requests.push(structuredClone(request.messages) as JsonObject[]);
      const toolCalls = replies.shift();
      return toolCalls === undefined ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls };
    },
    events: bus,
    stepEvents: true,
  });
  const results = (): unknown[] => requests.at(-1)!.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((entry) => entry.result);
  return { session, agent, events, ran, requests, results };
}

const step = (id: string, approval: string | null): JsonObject => ({
  type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['pay'],
  tool_calls: [{ id, name: 'pay', arguments: { to: id }, result_id: null, reasoning_id: null, reasoning_summary: null }],
  tool_approval_requests: approval === null ? [] : [{ approval_id: approval, tool_call_id: id, arguments_format: 1 }],
});

describe('a call with an approval without the mark of the harness, which may have run already', () => {
  it('is denied now with a reason: the model reads that the call may have run, and that reason', async () => {
    const r = app();
    await r.session.thread().record([{ type: 'user', content: 'go' }, step('c1', 'a1'), { type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'a1', approved: true, reason: null }] }], 'run_old');
    await recordDecisions(r.session, [{ approvalId: 'a1', approved: false, reason: 'do not pay again' }]);
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      expect(r.results()).toEqual([`${MAY_HAVE_RUN}. do not pay again`]);
    }
    expect(r.ran).toEqual([]);
  });
});

describe('a step that waits for an approval and is replaced', () => {
  it.each<[string, JsonObject[]]>([
    ['by a later step with calls', [step('later', null), { type: 'tool_result', tool_results: [{ tool_call_id: 'later', tool_name: 'pay', args: { to: 'later' }, result: 'done by the app', tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [] }]],
    ['by a message', [{ type: 'user', content: 'never mind' }]],
  ])('%s: the approval is closed, and no event says so', async (_how, rows) => {
    const r = app([[{ id: 'waiting', name: 'pay', arguments: { to: 'ROME' } }]]);
    const [pending] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    r.events.length = 0;
    await r.session.thread().record(rows);
    expect(r.events).toEqual([]);
    await expect(recordApproval(r.session, pending!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    const steps: string[] = [];
    for await (const one of r.agent.streamSteps(r.session, 'next')) steps.push(JSON.stringify(one));
    expect(r.requests).toHaveLength(2);
    expect(steps.length).toBeGreaterThan(0);
    expect(r.events.length).toBeGreaterThan(0);
    expect([...steps, ...r.events].filter((one) => one.includes('waiting') || one.includes(pending!.id))).toEqual([]);
    expect(r.ran).toEqual([]);
  });
});
