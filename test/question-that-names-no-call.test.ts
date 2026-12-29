import { describe, expect, it } from 'vitest';
import type { ApprovalDecision, JsonObject } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, recordDecisions, ToolRegistry } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';

/** A step with a question `q1` about a call it does not have, beside the call `c2` with its own question `q2`. Judged by the answer to the caller, the stored decisions and what ran. */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

/** With `older`: those rows instead, recorded as an application records them. */
async function app(older?: JsonObject[]) {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  const agent = new AgentRuntime({
    client: async () => ({ text: 'done', finishReason: 'stop' }),
    tools: new ToolRegistry().register({ name: 'pay', handle: (args: JsonObject) => { ran.push(String(args.to)); return 'paid'; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 6, requires_approval: ['pay'] } } }),
  });
  if (older !== undefined) await session.thread().record(older);
  else await session.thread().record([{ type: 'user', content: 'go' }, {
    type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['pay'],
    tool_calls: [{ id: 'c2', name: 'pay', arguments: { to: 'BOB' }, result_id: null, reasoning_id: null, reasoning_summary: null }],
    tool_approval_requests: [{ approval_id: 'q1', tool_call_id: 'c1', arguments_format: 1 }, { approval_id: 'q2', tool_call_id: 'c2', arguments_format: 1 }],
  }], 'run_1', HARNESS_RECORDING);
  /** Every stored decision, in order, as "q1 yes". */
  const stored = async (): Promise<string[]> => (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? (message.tool_approval_responses as JsonObject[] | undefined) ?? [] : []))
    .map((entry) => `${String(entry.approval_id)} ${entry.approved === true ? 'yes' : 'no'}`);
  return { session, agent, ran, stored };
}

type App = Awaited<ReturnType<typeof app>>;
type Way = (r: App, list: ApprovalDecision[]) => Promise<void>;
const LISTS: [string, Way][] = [
  ['recordDecisions()', async (r, list) => await recordDecisions(r.session, list)],
  ['streamDecision()', async (r, list) => { for await (const _step of r.agent.streamDecision(r.session, list)) { /* read to the end */ } }],
];
const WAYS: [string, Way][] = [['recordApproval()', async (r, list) => { for (const { approvalId, approved } of list) await recordApproval(r.session, approvalId, approved); }], ...LISTS];
/** What the caller is told: "accepted", or the code of the error. */
const told = async (act: Promise<void>): Promise<unknown> => await act.then(() => 'accepted', (error: { code?: unknown }) => error.code ?? error);

it.each(WAYS)('through %s, an approval of a question that names no call of its step is refused and not stored', async (_name, way) => {
  const r = await app();
  const answer = await told(way(r, [{ approvalId: 'q1', approved: true }]));
  expect({ answer, stored: await r.stored(), ran: r.ran }).toEqual({ answer: 'approval_not_pending', stored: [], ran: [] });
});

it.each(LISTS)('through %s, a list with such an approval stores no approval, and the other one is stored when it is sent again and does not run its call', async (_name, way) => {
  const r = await app();
  const answer = await told(way(r, [{ approvalId: 'q2', approved: true }, { approvalId: 'q1', approved: true }]));
  const before = await r.stored();
  await recordApproval(r.session, 'q2', true);
  await r.agent.send(r.session, '');
  expect({ answer, before, ran: r.ran }).toEqual({ answer: 'approval_not_pending', before: [], ran: [] });
});

describe('controls', () => {
  it('a denial of such a question is stored and stops the calls that wait', async () => {
    const r = await app();
    const answer = await told(recordApproval(r.session, 'q1', false));
    await recordApproval(r.session, 'q2', true);
    const stored = await r.stored();
    await r.agent.send(r.session, '');
    expect({ answer, stored, ran: r.ran }).toEqual({ answer: 'accepted', stored: ['q1 no', 'q2 yes'], ran: [] });
  });

  it('the approval of the call that is there does not run it', async () => {
    const r = await app();
    await recordApproval(r.session, 'q2', true);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([]);
  });
});

it('control: a question in a row of its own, about a call that is there, in a chat without the mark of the harness: the approval is accepted and runs it', async () => {
  const r = await app([
    { type: 'user', content: 'go' },
    { type: 'assistant', content: '', tool_calls: [{ id: 'c2', name: 'pay', arguments: { to: 'BOB' } }], additional_content: {} },
    { type: 'tool_approval_request', approvals: [{ id: 'c2', tool: 'pay', arguments: { to: 'BOB' } }] },
  ]);
  const answer = await told(recordApproval(r.session, 'c2', true));
  const stored = await r.stored();
  await r.agent.send(r.session, '');
  await r.agent.send(r.session, '');
  expect({ answer, stored, ran: r.ran }).toEqual({ answer: 'accepted', stored: ['c2 yes'], ran: ['BOB'] });
});
