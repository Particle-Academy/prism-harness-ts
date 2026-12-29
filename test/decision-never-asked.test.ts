import { describe, expect, it } from 'vitest';
import type { ApprovalDecision, JsonObject, LlmToolCall } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, recordDecisions, ToolRegistry } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';

/** A decision for an approval id no step asks under. Judged by the answer to the caller, the stored decisions and what ran. */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const user: JsonObject = { type: 'user', content: 'go' };
const step = (...calls: [string, string, string | number][]): JsonObject => ({
  type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['pay'],
  tool_calls: calls.map(([id, to]) => ({ id, name: 'pay', arguments: { to }, result_id: null, reasoning_id: null, reasoning_summary: null })),
  tool_approval_requests: calls.map(([id, , approval]) => ({ approval_id: approval, tool_call_id: id, arguments_format: 1 })),
});
const UNCLEAR = 'Not run: a question or an answer stored for this step cannot be read, so it is not clear whether this call may run.';
const yes = (approvalId: string): ApprovalDecision => ({ approvalId, approved: true });
const no = (approvalId: string): ApprovalDecision => ({ approvalId, approved: false, reason: 'not this one' });

function app() {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  const read: string[] = [];
  /** The calls the model asks for in its next replies. */
  const replies: LlmToolCall[][] = [];
  const agent = new AgentRuntime({
    client: async (request) => {
      read.push(JSON.stringify(request.messages));
      const toolCalls = replies.shift();
      return toolCalls === undefined ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls };
    },
    tools: new ToolRegistry().register({ name: 'pay', handle: (args: JsonObject) => { ran.push(String(args.to)); return `paid ${String(args.to)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 6, requires_approval: ['pay'] } } }),
  });
  /** Every decision in the thread, in order, as "a1 yes". */
  const stored = async (): Promise<string[]> => (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? (message.tool_approval_responses as JsonObject[] | undefined) ?? [] : []))
    .map((entry) => `${String(entry.approval_id)} ${entry.approved === true ? 'yes' : 'no'}`);
  /** Rows as the harness records them. */
  const waits = async (...rows: JsonObject[]): Promise<void> => { await session.thread().record(rows, 'run_1', HARNESS_RECORDING); };
  return { session, agent, ran, read, replies, stored, waits };
}

type App = ReturnType<typeof app>;
type Way = (r: App, list: ApprovalDecision[]) => Promise<void>;
const LISTS: [string, Way][] = [
  ['recordDecisions()', async (r, list) => await recordDecisions(r.session, list)],
  ['streamDecision()', async (r, list) => { for await (const _step of r.agent.streamDecision(r.session, list)) { /* read to the end */ } }],
];
const WAYS: [string, Way][] = [
  ['recordApproval()', async (r, list) => { for (const { approvalId, approved, reason } of list) await recordApproval(r.session, approvalId, approved, reason ?? null); }],
  ...LISTS,
];
/** What the caller is told: "accepted", or the code of the error. */
const told = async (act: Promise<void>): Promise<unknown> => await act.then(() => 'accepted', (error: { code?: unknown }) => error.code ?? error);

describe.each(WAYS)('through %s', (_name, way) => {
  it.each([['approval', yes('a1')], ['denial', no('a1')]])('an %s of an id nobody asked under is refused and not stored, and the approval given after the question runs the call', async (_what, early) => {
    const r = app();
    const first = await told(way(r, [early]));
    const before = await r.stored();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    const second = await told(way(r, [yes('a1')]));
    await r.agent.send(r.session, '');
    expect({ first, before, second, ran: r.ran }).toEqual({ first: 'approval_not_pending', before: [], second: 'accepted', ran: ['ALICE'] });
  });
});

describe.each(LISTS)('a list with an id nobody asked under, through %s', (_name, way) => {
  it('stores no approval of the list, and the approval counts when it is sent again', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    const answer = await told(way(r, [yes('a1'), yes('other')]));
    const before = await r.stored();
    const ranBefore = [...r.ran];
    const again = await told(way(r, [yes('a1')]));
    await r.agent.send(r.session, '');
    expect({ answer, before, ranBefore, again, ran: r.ran }).toEqual({ answer: 'approval_not_pending', before: [], ranBefore: [], again: 'accepted', ran: ['ALICE'] });
  });

  it('stores its denials that are in time', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1'], ['c2', 'BOB', 'a2']));
    const answer = await told(way(r, [yes('a1'), no('a2'), yes('other')]));
    expect({ answer, stored: await r.stored(), ran: r.ran }).toEqual({ answer: 'approval_not_pending', stored: ['a2 no'], ran: [] });
  });

  it.each([['a space', ' '], ['a character that shows nothing', String.fromCodePoint(0x200B)]])('a denial whose id is only %s is stored with the approval beside it, in any order, and stops the call: the model reads that it is not clear', async (_what, id) => {
    const both = [{ approval_id: id, approved: false, reason: 'not this one' }, { approval_id: 'a1', approved: true, reason: null }];
    for (const list of [[no(id), yes('a1')], [yes('a1'), no(id)]]) {
      const r = app();
      await r.waits(user, step(['c1', 'ALICE', 'a1']));
      const answer = await told(way(r, list));
      await r.agent.send(r.session, '');
      // The decisions as they were given, then the row of the outcome: it names its step and repeats the decisions, as in 0.11.3.
      const rows = (await r.session.thread().messages()).filter(({ message }) => message.type === 'tool_result')
        .map(({ message, harness }) => ({ harness, step: message.harness_answers_step, results: (message.tool_results as JsonObject[]).map((one) => one.result), decisions: message.tool_approval_responses as JsonObject[] }));
      const stored = rows.filter(({ results }) => results.length === 0).flatMap(({ decisions }) => decisions);
      expect({ answer, stored, outcome: rows.filter(({ results }) => results.length > 0), ran: r.ran, unclear: r.read.at(-1)!.includes(UNCLEAR) }).toEqual({
        answer: 'accepted', stored: both, outcome: [{ harness: true, step: { position: 2 }, results: [UNCLEAR], decisions: both }], ran: [], unclear: true,
      });
    }
  });

  it('a denial whose id is only a space stopped the call: a call the model asks for in a later step runs after an approval of its own', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    r.replies.push([{ id: 'c2', name: 'pay', arguments: { to: 'BOB' } }]);
    const question = async (): Promise<string | undefined> => (await r.session.thread().messages()).flatMap(({ message }) => (message.tool_approval_requests ?? []) as JsonObject[]).filter((one) => one.tool_call_id === 'c2').map((one) => String(one.approval_id))[0];
    const first = await told(way(r, [no(' '), yes('a1')]));
    // streamDecision() has gone on to the next reply already.
    if (await question() === undefined) await r.agent.send(r.session, '');
    const ranBefore = [...r.ran];
    const second = await told(way(r, [yes((await question())!)]));
    await r.agent.send(r.session, '');
    expect({ first, ranBefore, second, ran: r.ran, read: r.read.at(-1)!.includes('paid BOB') }).toEqual({ first: 'accepted', ranBefore: [], second: 'accepted', ran: ['BOB'], read: true });
  });
});

describe('a denial whose id has a space more than the question', () => {
  it.each(WAYS)('through %s, after the approval: that call does not run and the model reads the reason, the other call runs', async (_name, way) => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1'], ['c2', 'BOB', 'a2']));
    await recordApproval(r.session, 'a1', true);
    await recordApproval(r.session, 'a2', true);
    const answer = await told(way(r, [no('a1 ')]));
    await r.agent.send(r.session, '');
    expect({ answer, ran: r.ran, told: r.read.at(-1)!.includes('not this one') }).toEqual({ answer: 'accepted', ran: ['BOB'], told: true });
  });

  it.each(LISTS)('through %s, in one list with the approval of the question: the denial counts', async (_name, way) => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    const answer = await told(way(r, [yes('a1'), no('a1 ')]));
    await r.agent.send(r.session, '');
    expect({ answer, ran: r.ran, told: r.read.at(-1)!.includes('not this one') }).toEqual({ answer: 'accepted', ran: [], told: true });
  });

  it('written with thread().record() after the approval: the call does not run, and the model reads that it is not clear', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    await recordApproval(r.session, 'a1', true);
    await r.session.thread().record([{ type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'a1 ', approved: false, reason: null }] }]);
    await r.agent.send(r.session, '');
    expect({ ran: r.ran, unclear: r.read.at(-1)!.includes(UNCLEAR) }).toEqual({ ran: [], unclear: true });
  });

  it('after the call ran: it is refused and not stored', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    await recordApproval(r.session, 'a1', true);
    await r.agent.send(r.session, '');
    const before = await r.stored();
    const answer = await told(recordApproval(r.session, 'a1 ', false));
    expect({ answer, more: (await r.stored()).length - before.length, ran: r.ran }).toEqual({ answer: 'approval_not_pending', more: 0, ran: ['ALICE'] });
  });
});

describe('an id that was asked under keeps its answer', () => {
  it('the same denial again, after the model read it, is accepted and stores nothing more', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    await recordApproval(r.session, 'a1', false, 'not this one');
    await r.agent.send(r.session, '');
    const before = await r.stored();
    const answer = await told(recordApproval(r.session, 'a1', false, 'not this one'));
    expect({ answer, more: (await r.stored()).length - before.length, ran: r.ran }).toEqual({ answer: 'accepted', more: 0, ran: [] });
  });

  it('an approval of a replaced step is refused as before', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']), step(['c2', 'BOB', 'a2']));
    const answer = await told(recordApproval(r.session, 'a1', true));
    expect({ answer, stored: await r.stored() }).toEqual({ answer: 'approval_not_pending', stored: [] });
  });

  it('a question stored under a number is answered with its text', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 7]));
    const answer = await told(recordApproval(r.session, '7', true));
    expect({ answer, stored: await r.stored() }).toEqual({ answer: 'accepted', stored: ['7 yes'] });
  });

  it('a question of 0.3.0 without the step it belongs to can still be answered', async () => {
    const r = app();
    await r.session.thread().record([user, { type: 'tool_approval_request', approvals: [{ id: 'c1', name: 'pay', arguments: { to: 'ALICE' } }] }]);
    const answer = await told(recordApproval(r.session, 'c1', true));
    expect({ answer, stored: await r.stored() }).toEqual({ answer: 'accepted', stored: ['c1 yes'] });
  });

  it('a decision for a step the application removed is refused, unless a decision for it is still stored', async () => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    await r.session.thread().clear();
    const removed = await told(recordApproval(r.session, 'a1', true));
    await r.waits(user, { type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'a2', approved: false, reason: null }] });
    const kept = await told(recordApproval(r.session, 'a2', false));
    expect({ removed, kept, stored: await r.stored() }).toEqual({ removed: 'approval_not_pending', kept: 'accepted', stored: ['a2 no'] });
  });

  it.each([['a space at the end', 'a1 '], ['a space at the start', ' a1'], ['a character that shows nothing at the end', 'a1' + String.fromCodePoint(0x200B)]])('an id with %s: a denial under it is stored for the question and stands, an approval under it is refused', async (_what, id) => {
    const r = app();
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    const answers = [await told(recordApproval(r.session, id, false, 'not this one')), await told(recordApproval(r.session, id, true))];
    const before = await r.stored();
    const late = await told(recordApproval(r.session, 'a1', true));
    await r.agent.send(r.session, '');
    expect({ answers, before, late, ran: r.ran }).toEqual({ answers: ['accepted', 'approval_not_pending'], before: ['a1 no'], late: 'approval_not_pending', ran: [] });
  });

  it.each([['a space', ' '], ['a character that shows nothing', String.fromCodePoint(0x200B)]])('a denial whose id is only %s is stored and stops the step, given before or after the approval of the call; an approval under that id is refused', async (_what, id) => {
    for (const yesFirst of [false, true]) {
      const r = app();
      await r.waits(user, step(['c1', 'ALICE', 'a1']));
      const answer = await told(recordApproval(r.session, id, true));
      if (yesFirst) await recordApproval(r.session, 'a1', true);
      const denial = await told(recordApproval(r.session, id, false));
      if (!yesFirst) await recordApproval(r.session, 'a1', true);
      await r.agent.send(r.session, '');
      expect({ yesFirst, answer, denial, ran: r.ran }).toEqual({ yesFirst, answer: 'approval_not_pending', denial: 'accepted', ran: [] });
    }
  });

  it.each([['a space', ' '], ['a character that shows nothing', String.fromCodePoint(0x200B)]])('a denial whose id is only %s stops each of two steps it is given for, whatever way it is given', async (_what, id) => {
    for (const [, way] of WAYS) {
      const r = app();
      for (const waiting of [step(['c1', 'ALICE', 'a1']), step(['c2', 'BOB', 'a2'])]) {
        await r.waits(user, waiting);
        const denial = await told(way(r, [no(id)]));
        await told(recordApproval(r.session, String((waiting.tool_approval_requests as JsonObject[])[0]!.approval_id), true));
        await r.agent.send(r.session, '');
        expect({ denial, ran: r.ran }).toEqual({ denial: 'accepted', ran: [] });
      }
    }
  });
});

describe('a decision stored before its question', () => {
  /** A decision for `a1`, and only then the step that asks under `a1`. */
  const decidedFirst = async (approved: boolean): Promise<App> => {
    const r = app();
    await r.waits({ type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'a1', approved, reason: null }] });
    await r.waits(user, step(['c1', 'ALICE', 'a1']));
    return r;
  };

  it('an approval does not stand in the way of the one given after the question: the call runs', async () => {
    const r = await decidedFirst(true);
    await recordApproval(r.session, 'a1', true);
    const stored = await r.stored();
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');
    expect({ stored, ran: r.ran }).toEqual({ stored: ['a1 yes', 'a1 yes'], ran: ['ALICE'] });
  });

  it('an approval alone runs nothing', async () => {
    const r = await decidedFirst(true);
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([]);
  });

  it('after an approval, a denial given after the question stops the call, and the model reads its reason', async () => {
    const r = await decidedFirst(true);
    await recordApproval(r.session, 'a1', false, 'not this one');
    await r.agent.send(r.session, '');
    expect({ ran: r.ran, told: r.read.at(-1)!.includes('not this one') }).toEqual({ ran: [], told: true });
  });

  it('a denial still stops the call', async () => {
    const r = await decidedFirst(false);
    const answer = await told(recordApproval(r.session, 'a1', true));
    await r.agent.send(r.session, '');
    expect({ answer, ran: r.ran }).toEqual({ answer: 'approval_not_pending', ran: [] });
  });
});
