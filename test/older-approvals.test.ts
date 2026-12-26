import { describe, expect, it } from 'vitest';
import type { JsonObject, JsonValue, LlmToolCall, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, recordDecisions, ToolRegistry } from '../src/index.js';

/**
 * Approvals in rows without the harness's mark, as 0.11.2 and older stored
 * them. Those versions wrote nothing when a call started, so an approved call
 * without a result may have run already. Judged by what ran, by the rows and
 * by what the next request says.
 */
class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

const MAY_HAVE_RUN = 'Tool call was interrupted, it may have run';

function app(replies: LlmToolCall[][] = []) {
  const store = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('older');
  const ran: JsonValue[] = [];
  const requests: JsonObject[][] = [];
  const offers: string[][] = [];
  const agent = new AgentRuntime({
    client: async (request) => {
      requests.push(structuredClone(request.messages) as JsonObject[]);
      offers.push(request.tools.map((tool) => tool.name));
      const toolCalls = replies.shift();
      return toolCalls === undefined ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls };
    },
    tools: new ToolRegistry()
      .register({ name: 'pay', description: 'Pay.', handle: (args: JsonObject) => { ran.push(args.to ?? null); return `paid ${String(args.to)}`; } })
      .register({ name: 'look', description: 'Look.', handle: () => 'looked' }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay', 'look'], max_steps: 8, requires_approval: ['pay'] } } }),
  });
  const told = (id: string): JsonValue[] => (requests.at(-1) ?? []).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === id).map((entry) => entry.result!);
  const stored = async (id: string): Promise<JsonValue[]> => (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === id).map((entry) => entry.result!);
  return { session, agent, ran, offers, told, stored };
}

const call = (id: string, to: string): JsonObject => ({ id, name: 'pay', arguments: { to }, result_id: null, reasoning_id: null, reasoning_summary: null });
const asked = (...ids: string[]): JsonObject[] => [{ type: 'user', content: 'go' }, {
  type: 'assistant', content: '', tool_calls: ids.map((id) => call(id, id.toUpperCase())), additional_content: {}, harness_tool_names: ['pay'],
  tool_approval_requests: ids.map((id) => ({ approval_id: `apr_${id}`, tool_call_id: id, arguments_format: 1 })),
}];
const answer = (id: string, approved: boolean, reason: string | null = null): JsonObject => ({ type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: `apr_${id}`, approved, reason }] });
const record = async (session: Session, ...rows: JsonObject[]): Promise<void> => { await session.thread().record(rows, 'run_old'); };

describe('an approval without the mark of the harness, for a call without a result', () => {
  it('runs nothing, stores nothing for the call, and the model reads that it may have run, in every send', async () => {
    const { session, agent, ran, told, stored } = app();
    await record(session, ...asked('c1'), answer('c1', true));
    for (const prompt of ['', '', 'next']) {
      await agent.send(session, prompt);
      expect(ran).toEqual([]);
      expect(told('c1')).toEqual([MAY_HAVE_RUN]);
    }
    expect(await stored('c1')).toEqual([]);
  });

  it('tells the application once', async () => {
    const { session, agent } = app();
    await record(session, ...asked('c1'), answer('c1', true));
    const seen: JsonValue[] = [];
    for (let send = 0; send < 3; send += 1) for await (const one of agent.streamSteps(session, '')) if (one.type === 'tool_result') seen.push([one.toolCallId, one.ok ? one.result : one.error.message]);
    expect(seen).toEqual([['c1', MAY_HAVE_RUN]]);
  });

  it('an approval given again for the same call does not run it', async () => {
    const { session, agent, ran, told } = app();
    await record(session, ...asked('c1'), answer('c1', true));
    await recordApproval(session, 'apr_c1', true);
    await agent.send(session, '');
    expect(ran).toEqual([]);
    expect(told('c1')).toEqual([MAY_HAVE_RUN]);
  });

  it('the model calls again: the person is asked anew, and the new call runs after an approval of its own', async () => {
    const { session, agent, ran, offers } = app([[{ id: 'c9', name: 'pay', arguments: { to: 'AGAIN' } }]]);
    await record(session, ...asked('c1'), answer('c1', true));
    const waiting = await agent.send(session, '');
    expect(ran).toEqual([]);
    expect(waiting.finishReason).toBe('awaiting_approval');
    // The turn goes on with the tools the paused step was offered, not with more.
    expect(offers).toEqual([['pay']]);
    await recordApproval(session, waiting.pendingApprovals[0]!.id, true);
    for (const prompt of ['', 'next']) await agent.send(session, prompt);
    expect(ran).toEqual(['AGAIN']);
  });

  it('beside a call approved now: that one runs, the other does not', async () => {
    const { session, agent, ran, told } = app();
    await record(session, ...asked('c1', 'c2'), answer('c1', true));
    await recordApproval(session, 'apr_c2', true);
    for (const prompt of ['', 'next']) {
      await agent.send(session, prompt);
      expect(ran).toEqual(['C2']);
      expect(told('c1')).toEqual([MAY_HAVE_RUN]);
      expect(told('c2')).toEqual(['paid C2']);
    }
  });

  it('a denial given now is recorded, and the model reads that the call may have run, and the reason', async () => {
    const { session, agent, ran, told } = app();
    await record(session, ...asked('c1'), answer('c1', true));
    await recordDecisions(session, [{ approvalId: 'apr_c1', approved: false, reason: 'not this one' }]);
    await agent.send(session, '');
    expect(ran).toEqual([]);
    expect(told('c1')).toEqual([`${MAY_HAVE_RUN}. not this one`]);
  });
});

describe('what stays as it is in rows an earlier version stored', () => {
  it('a question nobody answered yet: an approval given now runs the call', async () => {
    const { session, agent, ran, told } = app();
    await record(session, ...asked('c1'));
    await recordApproval(session, 'apr_c1', true);
    for (const prompt of ['', 'next']) await agent.send(session, prompt);
    expect(ran).toEqual(['C1']);
    expect(told('c1')).toEqual(['paid C1']);
  });

  it('a denial keeps its reason', async () => {
    const { session, agent, ran, told } = app();
    await record(session, ...asked('c1'), answer('c1', false, 'too much'));
    await agent.send(session, '');
    expect(ran).toEqual([]);
    expect(told('c1')).toEqual(['too much']);
  });

  it('a call that has its result keeps it', async () => {
    const { session, agent, ran, told } = app();
    await record(session, ...asked('c1'), { ...answer('c1', true), tool_results: [{ tool_call_id: 'c1', tool_name: 'pay', args: { to: 'C1' }, result: 'paid before', tool_call_result_id: null, artifacts: [] }] });
    await agent.send(session, '');
    expect(ran).toEqual([]);
    expect(told('c1')).toEqual(['paid before']);
  });
});
