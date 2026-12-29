import { describe, expect, it } from 'vitest';
import type { ApprovalDecision, JsonObject } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, recordDecisions, ToolRegistry } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';

/** An approval of a call whose result the application recorded. Judged by the answer to the caller, the stored decisions and what ran. */
class Durable extends MemorySessionStore {
  /** Called once, just before the next write to the thread. */
  before: (() => Promise<void>) | null = null;
  override durability(): 'durable' { return 'durable'; }
  override async withLock<T>(key: string, callback: () => Promise<T>, ttl?: number, wait?: number): Promise<T> {
    const now = this.before;
    if (now !== null && key.endsWith(':thread')) { this.before = null; await now(); }
    return await super.withLock(key, callback, ttl, wait);
  }
}

const user: JsonObject = { type: 'user', content: 'go' };
const step = (...calls: [string, string, string][]): JsonObject => ({
  type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['pay'],
  tool_calls: calls.map(([id, to]) => ({ id, name: 'pay', arguments: { to }, result_id: null, reasoning_id: null, reasoning_summary: null })),
  tool_approval_requests: calls.map(([id, , approval]) => ({ approval_id: approval, tool_call_id: id, arguments_format: 1 })),
});
const result = (id: string, to: string): JsonObject => ({
  type: 'tool_result', tool_approval_responses: [], tool_results: [{ tool_call_id: id, tool_name: 'pay', args: { to }, result: 'paid by the application', tool_call_result_id: null, artifacts: [] }],
});
const yes = (approvalId: string): ApprovalDecision => ({ approvalId, approved: true });

function app() {
  const store = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  const agent = new AgentRuntime({
    client: async () => ({ text: 'done', finishReason: 'stop' }),
    tools: new ToolRegistry().register({ name: 'pay', handle: (args: JsonObject) => { ran.push(String(args.to)); return `paid ${String(args.to)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 6, requires_approval: ['pay'] } } }),
  });
  /** Every decision in the thread, in order, as "a1 yes". */
  const stored = async (): Promise<string[]> => (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? (message.tool_approval_responses as JsonObject[] | undefined) ?? [] : []))
    .map((entry) => `${String(entry.approval_id)} ${entry.approved === true ? 'yes' : 'no'}`);
  /** Rows of a step the harness recorded, then rows the application recorded. */
  const waits = async (...rows: JsonObject[]): Promise<void> => { await session.thread().record(rows, 'run_1', HARNESS_RECORDING); };
  const records = async (...rows: JsonObject[]): Promise<void> => { await session.thread().record(rows); };
  return { store, session, agent, ran, stored, waits, records };
}

type App = ReturnType<typeof app>;
const WAYS: [string, (r: App, list: ApprovalDecision[]) => Promise<void>][] = [
  ['recordApproval()', async (r, list) => { for (const { approvalId } of list) await recordApproval(r.session, approvalId, true); }],
  ['recordDecisions()', async (r, list) => await recordDecisions(r.session, list)],
  ['streamDecision()', async (r, list) => { for await (const _step of r.agent.streamDecision(r.session, list)) { /* read to the end */ } }],
];
/** What the caller is told: "accepted", or the code of the error. */
const told = async (act: Promise<void>): Promise<unknown> => await act.then(() => 'accepted', (error: { code?: unknown }) => error.code ?? error);

describe.each(WAYS)('through %s', (_name, way) => {
  it('a first approval of a call whose result the application recorded is refused, not stored, and runs nothing', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    await r.records(result('c1', 'ALICE'));
    const answer = await told(way(r, [yes('a1')]));
    await r.agent.send(r.session, '');
    expect({ answer, stored: await r.stored(), ran: r.ran }).toEqual({ answer: 'approval_not_pending', stored: [], ran: [] });
  });

  it('the same approval given again after its call ran is accepted, stores nothing more and runs nothing more', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    await recordApproval(r.session, 'a1', true);
    await r.agent.send(r.session, '');
    const before = await r.stored();
    const answer = await told(way(r, [yes('a1')]));
    await r.agent.send(r.session, '');
    expect({ answer, more: (await r.stored()).length - before.length, ran: r.ran }).toEqual({ answer: 'accepted', more: 0, ran: ['ALICE'] });
  });
});

describe('an approval and a result the application records', () => {
  it('the result is stored just before the approval would be: the approval is refused and not stored', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    r.store.before = async () => { await r.records(result('c1', 'ALICE')); };
    const answer = await told(recordApproval(r.session, 'a1', true));
    await r.agent.send(r.session, '');
    expect({ answer, stored: await r.stored(), ran: r.ran }).toEqual({ answer: 'approval_not_pending', stored: [], ran: [] });
  });

  it('in a list, the other approval is not stored either, and counts when it is sent again', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1'], ['c2', 'BOB', 'a2']));
    await r.records(result('c1', 'ALICE'));
    const answer = await told(recordDecisions(r.session, [yes('a2'), yes('a1')]));
    expect({ answer, stored: await r.stored(), ran: [...r.ran] }).toEqual({ answer: 'approval_not_pending', stored: [], ran: [] });
    await recordDecisions(r.session, [yes('a2')]);
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual(['BOB']);
  });

  it('a result recorded for an earlier step with the same call id and arguments, before the later step: the approval is accepted and its call runs', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    await r.records(result('c1', 'ALICE'));
    await r.waits(step(['c1', 'ALICE', 'a2']));
    const answer = await told(recordApproval(r.session, 'a2', true));
    for (const prompt of ['', 'next']) await r.agent.send(r.session, prompt);
    expect({ answer, ran: r.ran }).toEqual({ answer: 'accepted', ran: ['ALICE'] });
  });

  it('a result meant for an earlier step, recorded only after a later step with the same call id: it counts for the later call, so its approval is refused, not stored, and runs nothing', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']), step(['c1', 'ALICE', 'a2']));
    await r.records(result('c1', 'ALICE'));
    const answer = await told(recordApproval(r.session, 'a2', true));
    await r.agent.send(r.session, '');
    expect({ answer, stored: await r.stored(), ran: r.ran }).toEqual({ answer: 'approval_not_pending', stored: [], ran: [] });
  });

  it('the approval was stored before the result: given again, it is accepted, stores nothing more and runs nothing', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    await recordApproval(r.session, 'a1', true);
    await r.records(result('c1', 'ALICE'));
    const answer = await told(recordApproval(r.session, 'a1', true));
    expect({ answer, stored: await r.stored() }).toEqual({ answer: 'accepted', stored: ['a1 yes'] });
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([]);
  });
});
