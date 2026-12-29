import { describe, expect, it } from 'vitest';
import type { JsonObject, JsonValue, LlmToolCall } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';
import { toolResultEntry, toolResultRow } from '../src/thread-rows.js';
import { storedStep } from './support/stored-step.js';

/** Calls that do not run, and what is kept of the person's answer. Judged by what ran, by the stored rows and by what the next request says. */
class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

const MAY_HAVE_RUN = 'Tool call was interrupted, it may have run';
const REPLACED = 'Tool call was not run because a later step replaced it';
const REPEATED = 'Tool call was not run because another call in this step has the same id';

function app(replies: LlmToolCall[][] = [], tools = ['pay']) {
  const store = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('unrun');
  const ran: JsonValue[] = [];
  const requests: JsonObject[][] = [];
  const agent = new AgentRuntime({
    client: async (request) => {
      requests.push(structuredClone(request.messages) as JsonObject[]);
      const toolCalls = replies.shift();
      return toolCalls === undefined ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls };
    },
    tools: new ToolRegistry().register({ name: 'pay', description: 'Pay.', handle: (args: JsonObject) => { ran.push(args.to ?? null); return `paid ${String(args.to)}`; } })
      .register({ name: 'look', description: 'Look.', handle: (args: JsonObject) => { ran.push(args.to ?? null); return `seen ${String(args.to)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools, max_steps: 8, requires_approval: ['pay'] } } }),
  });
  const rows = async (): Promise<JsonObject[]> => (await session.thread().messages()).map(({ message }) => message);
  const told = (): JsonValue[] => (requests.at(-1) ?? []).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((entry) => entry.result!);
  /** The results that stand directly after each step of the last request. */
  const byStep = (): JsonValue[][] => (requests.at(-1) ?? []).flatMap((row, at, all) => (row.type === 'assistant' && (row.tool_calls as JsonObject[]).length > 0
    ? [(all[at + 1]?.type === 'tool_result' ? all[at + 1]!.tool_results as JsonObject[] : []).map((entry) => entry.result!)] : []));
  /** Every answer of the person in the stored rows, in order. */
  const answers = async (): Promise<JsonValue[]> => (await rows()).flatMap((row) => (row.type === 'tool_result' ? (row.tool_approval_responses as JsonObject[] | undefined) ?? [] : [])).map((entry) => [entry.approval_id!, entry.approved!, entry.reason ?? null]);
  return { session, agent, ran, requests, rows, told, byStep, answers };
}

const pay = (id: string, to: string): LlmToolCall => ({ id, name: 'pay', arguments: { to } });

/** A step with one call and its question, as this version stores it. */
const asked = (args: JsonValue): JsonObject[] => [{ type: 'user', content: 'go' }, {
  type: 'assistant', content: '', tool_calls: [{ id: 'c1', name: 'pay', arguments: args, result_id: null, reasoning_id: null, reasoning_summary: null }], additional_content: {},
  tool_approval_requests: [{ approval_id: 'o1', tool_call_id: 'c1', arguments_format: 1 }], harness_tool_names: ['pay'],
}];

/** Two steps this version stored, each with one call under the id `c1`: the first to `name`, the second to `pay`, which waits under `a2`. */
const twoSteps = (name: string, approval: string | null): JsonObject[] => [{ type: 'user', content: 'go' }, ...([[name, 'ALICE', approval], ['pay', 'BOB', 'a2']] as const).map(([tool, to, id]) => ({
  type: 'assistant', content: '', tool_calls: [{ id: 'c1', name: tool, arguments: { to }, result_id: null, reasoning_id: null, reasoning_summary: null }], additional_content: {},
  tool_approval_requests: id === null ? [] : [{ approval_id: id, tool_call_id: 'c1', arguments_format: 1 }], harness_tool_names: ['pay', 'look'],
}))];

describe('calls that do not run', () => {
  it('a yes to each of two calls with one id is stored as it was given, also beside the outcome, and neither call runs: the model reads why', async () => {
    const { session, agent, ran, told, answers } = app();
    const { pendingApprovals } = await storedStep(session, [pay('same', 'ALICE'), pay('same', 'BOB')], ['pay']);
    for (const { id } of pendingApprovals) await recordApproval(session, id, true);
    const both = pendingApprovals.map(({ id }) => [id, true, null]);
    expect(await answers()).toEqual(both);
    await agent.send(session, '');
    expect(ran).toEqual([]);
    expect(await answers()).toEqual([...both, ...both]);
    expect(told()).toEqual([REPEATED, REPEATED]);
  });

  it('a call whose stored result says it may have run: a no and a yes after it are both refused, nothing is stored for them, and the call does not run', async () => {
    const { session, agent, ran, rows, told, answers } = app();
    await session.thread().record([...asked({ to: 'ALICE' }), toolResultRow([toolResultEntry(pay('c1', 'ALICE'), MAY_HAVE_RUN)])]);
    await expect(recordApproval(session, 'o1', false, 'not this one')).rejects.toMatchObject({ code: 'approval_not_pending' });
    await expect(recordApproval(session, 'o1', true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    expect(await answers()).toEqual([]);
    expect(await rows()).toHaveLength(3);
    await agent.send(session, '');
    expect(ran).toEqual([]);
    expect(told()).toEqual([MAY_HAVE_RUN]);
  });

  it('a call to the name of a tool with a space added is a call to no tool: the run ends, nobody is asked and nothing runs', async () => {
    const { session, agent, ran, requests, rows } = app([[{ ...pay('c1', 'ALICE'), name: 'pay ' }]]);
    await expect(agent.send(session, 'go')).rejects.toMatchObject({ code: 'tool_not_available' });
    expect(ran).toEqual([]);
    expect(requests).toHaveLength(1);
    expect((await rows()).filter((row) => row.type === 'assistant').map((row) => row.tool_approval_requests)).toEqual([[]]);
  });

  it('a no with a reason for a call whose stored arguments cannot be read: the call does not run, and the model reads the reason', async () => {
    const { session, agent, ran, told, answers } = app();
    await session.thread().record(asked('{"to": "ALICE"'), 'an earlier run', HARNESS_RECORDING);
    await recordApproval(session, 'o1', false, 'not this one');
    expect(await answers()).toEqual([['o1', false, 'not this one']]);
    await agent.send(session, '');
    expect(ran).toEqual([]);
    expect(told()).toEqual(['not this one']);
  });

  // Documented limit: the application's late result counts for the call of the newest step under that id.
  it('an approved call, then the late result of an earlier call with the same id and tool: the run ends as usual, the approved call does not run, and the model reads that result as its own', async () => {
    const { session, agent, ran, requests, byStep, answers } = app([], ['pay', 'look']);
    await session.thread().record(twoSteps('pay', 'a1'), 'an earlier run', HARNESS_RECORDING);
    await recordApproval(session, 'a2', true);
    expect(await answers()).toEqual([['a2', true, null]]);
    await session.thread().record([toolResultRow([toolResultEntry(pay('c1', 'ALICE'), 'ALICE was paid')])]);
    expect(await agent.send(session, '')).toMatchObject({ text: 'done', finishReason: 'stop', toolCalls: [], pendingApprovals: [] });
    expect(ran).toEqual([]);
    expect(requests).toHaveLength(1);
    expect(byStep()).toEqual([[REPLACED], ['ALICE was paid']]);
  });

  it('an approved call, then the late result of an earlier call of another tool with the same id: the run ends as usual, the approved call does not run, and the model reads that it was not run', async () => {
    const { session, agent, ran, requests, byStep, answers } = app([], ['pay', 'look']);
    await session.thread().record(twoSteps('look', null), 'an earlier run', HARNESS_RECORDING);
    await recordApproval(session, 'a2', true);
    expect(await answers()).toEqual([['a2', true, null]]);
    await session.thread().record([toolResultRow([toolResultEntry({ ...pay('c1', 'ALICE'), name: 'look' }, 'ALICE was seen')])]);
    expect(await agent.send(session, '')).toMatchObject({ text: 'done', finishReason: 'stop', toolCalls: [], pendingApprovals: [] });
    expect(ran).toEqual([]);
    expect(requests).toHaveLength(1);
    expect(byStep()).toEqual([['ALICE was seen'], [REPLACED]]);
  });
});
