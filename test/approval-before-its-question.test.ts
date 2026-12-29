import { describe, expect, it } from 'vitest';
import type { JsonObject, JsonValue } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';

/**
 * A decision stored before its question. The first step has the calls `a` (ALICE) and `b` (BOB). The
 * second one has the call `r` (CAROL) and its question `apr_r`, and the application stores it while `b`
 * runs, so the outcome of the first step lands behind it. Judged by what ran, by the stored decisions
 * and by what the model reads. Offline.
 */
class Durable extends MemorySessionStore {
  /** How often the thread was written to. */
  writes = 0;
  override durability(): 'durable' { return 'durable'; }
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttl?: number, wait?: number): Promise<T> {
    // Guards against a step that is resolved again and again, without end, because one reader counts a
    // stored decision and another does not. No timeout ends that: nothing in it ever waits.
    if (key.endsWith(':thread') && (this.writes += 1) > 100) throw new Error('The same step was resolved again and again: more than 100 writes to one thread.');
    return await super.withLock(key, callback, ttl, wait);
  }
}

const NO_ANSWER = 'No approval response provided';
const MAY_HAVE_RUN = 'Tool call was interrupted, it may have run';

type Decision = [approvalId: string, approved: boolean, reason?: string];
type Entry = [message: JsonObject, harness: boolean];

const user: JsonObject = { type: 'user', content: 'go' };
const step = (calls: [id: string, to: string][], questions: [approvalId: string, callId: string][]): JsonObject => ({
  type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['pay'],
  tool_calls: calls.map(([id, to]) => ({ id, name: 'pay', arguments: { to }, result_id: null, reasoning_id: null, reasoning_summary: null })),
  tool_approval_requests: questions.map(([approvalId, callId]) => ({ approval_id: approvalId, tool_call_id: callId, arguments_format: 1 })),
});
/** The step without the list of its tools. */
const withoutTools = (row: JsonObject): JsonObject => Object.fromEntries(Object.entries(row).filter(([key]) => key !== 'harness_tool_names'));
/** A question in a row of its own: its approval id is the id of the call. */
const asks = (id: string): JsonObject => ({ type: 'tool_approval_request', approvals: [{ id }] });
const outcome = (results: [id: string, to: string, text: string][], decisions: Decision[]): JsonObject => ({
  type: 'tool_result',
  tool_results: results.map(([id, to, text]) => ({ tool_call_id: id, tool_name: 'pay', args: { to }, result: text, tool_call_result_id: null, artifacts: [] })),
  tool_approval_responses: decisions.map(([approvalId, approved, reason]) => ({ approval_id: approvalId, approved, reason: reason ?? null })),
});
const started = (call: string, approvalId: string, position: number): JsonObject => ({
  ...outcome([], []), harness_started: { tool_call_id: call, tool_name: 'pay', approval_id: approvalId }, harness_answers_step: { position },
});
const first = step([['a', 'ALICE'], ['b', 'BOB']], [['apr_a', 'a'], ['apr_b', 'b']]);
const second = step([['r', 'CAROL']], [['apr_r', 'r']]);
const DECIDED: Decision[] = [['apr_a', false, 'not Alice'], ['apr_b', true]];

function app(maxSteps = 1) {
  const store = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  const requests: JsonObject[][] = [];
  /** The tools each request offers the model. */
  const offers: string[][] = [];
  const hooks: { whileBobRuns?: () => Promise<void> } = {};
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(structuredClone(request.messages) as JsonObject[]); offers.push(request.tools.map(({ name }) => name)); return { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry().register({ name: 'pay', handle: async (args: JsonObject) => {
      ran.push(String(args.to));
      if (args.to === 'BOB') await hooks.whileBobRuns?.();
      return `paid ${String(args.to)}`;
    } }),
    // With one step, a run that resumes the chat answers its calls and is then stopped by its step limit.
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: maxSteps, requires_approval: ['pay'] } } }),
  });
  const rows = async (): Promise<JsonObject[]> => (await session.thread().messages()).map(({ message }) => message);
  /** Every stored answer to a question, in order, with whether it stands beside a result. */
  const answers = async (approvalId: string): Promise<string[]> => (await rows()).filter((row) => row.type === 'tool_result').flatMap((row) => (row.tool_approval_responses as JsonObject[])
    .filter((one) => one.approval_id === approvalId).map((one) => `${one.approved === true ? 'yes' : 'no'}${(row.tool_results as JsonValue[]).length > 0 ? ' beside a result' : ''}`));
  /** What the last request says of a call. */
  const read = (id: string): JsonValue[] => requests.at(-1)!.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((one) => one.tool_call_id === id).map((one) => one.result!);
  /** The rows an application records. */
  const records = async (...messages: JsonObject[]): Promise<void> => { await session.thread().record(messages); };
  /** A chat that holds these rows. */
  const holds = async (entries: Entry[]): Promise<void> => {
    await store.put(`${session.key()}:thread`, { messages: entries.map(([message, harness], at) => ({
      position: at + 1, message, run_id: harness ? 'run_1' : null, recorded_at: '2026-12-01T09:00:00.000Z', ...(harness ? { harness: true } : {}),
    })) as unknown as JsonValue[] });
  };
  const resume = async (): Promise<void> => { await agent.send(session, ''); };
  /** The same as `resume()`, read as a stream of steps. */
  const streams = async (): Promise<void> => { for await (const _step of agent.streamSteps(session, '')) { /* read to the end */ } };
  /** A new message: the model is asked, and reads what became of every call. */
  const next = async (): Promise<void> => { await agent.send(session, 'And now?'); };
  return { session, ran, offers, hooks, answers, read, records, holds, resume, streams, next };
}

type App = ReturnType<typeof app>;

/** The first step is approved for `b`, with a decision about `apr_r` stored already, and `b` runs. */
async function bobRuns(r: App, whileBobRuns: () => Promise<void>, early = true): Promise<void> {
  await r.session.thread().record([user, first], 'run_1', HARNESS_RECORDING);
  for (const [approvalId, approved, reason] of DECIDED) await recordApproval(r.session, approvalId, approved, reason ?? null);
  if (early) await r.records(outcome([], [['apr_r', true]]));
  r.hooks.whileBobRuns = whileBobRuns;
  await r.resume();
  expect(r.ran).toEqual(['BOB']);
}

/** The same chat as stored rows, each decision also in the row of the first step's outcome. */
const left = (early: Decision[], asked = second): Entry[] => [
  [user, true], [first, true], [outcome([], DECIDED), true], [outcome([], early), false], [started('b', 'apr_b', 2), true], [asked, false],
  [{ ...outcome([['a', 'ALICE', 'not Alice'], ['b', 'BOB', 'paid BOB']], [...DECIDED, ...early]), harness_answers_step: { position: 2 } }, true],
];

describe('an approval stored before its question does not start the call', () => {
  it('nobody approves after the question', async () => {
    const r = app();
    await bobRuns(r, async () => { await r.records(second); });
    await r.next();
    expect({ ran: r.ran, stored: await r.answers('apr_r'), read: r.read('r') }).toEqual({ ran: ['BOB'], stored: ['yes'], read: [MAY_HAVE_RUN] });
  });

  it('nobody approves after the question, and the outcome of the first step does not repeat it', async () => {
    const r = app();
    const entries = left([['apr_r', true]]);
    entries[6] = left([])[6]!;
    await r.holds(entries);
    await r.next();
    expect({ ran: r.ran, read: r.read('r') }).toEqual({ ran: [], read: [MAY_HAVE_RUN] });
  });

  it('the step with the question does not say which tools it had: the run ends there, and the model is not asked again', async () => {
    const r = app(8);
    await expect(bobRuns(r, async () => { await r.records(withoutTools(second)); })).rejects.toMatchObject({ code: 'parked_elsewhere' });
    expect({ ran: r.ran, offers: r.offers }).toEqual({ ran: ['BOB'], offers: [] });
  });
});

describe('an approval given after the question starts the call', () => {
  it.each(['while the first call still runs', 'after the run'])('given %s', async (when) => {
    const r = app();
    const approve = async (): Promise<void> => { await recordApproval(r.session, 'apr_r', true); };
    await bobRuns(r, async () => { await r.records(second); if (when !== 'after the run') await approve(); });
    if (when === 'after the run') await approve();
    const stored = await r.answers('apr_r');
    await r.resume();
    await r.resume();
    await r.next();
    expect({ stored, ran: r.ran, read: r.read('r') }).toEqual({ stored: ['yes', 'yes'], ran: ['BOB', 'CAROL'], read: ['paid CAROL'] });
  });
});

describe('a denial stored before its question still stops the call', () => {
  it('stored while the first call runs, before the step that asks: a later approval does not start the call', async () => {
    const r = app();
    await bobRuns(r, async () => { await r.records(outcome([], [['apr_r', false, 'not Carol']]), second); }, false);
    await expect(recordApproval(r.session, 'apr_r', true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await r.resume();
    await r.next();
    expect({ ran: r.ran, stored: await r.answers('apr_r') }).toEqual({ ran: ['BOB'], stored: ['no'] });
  });

  it('repeated in the row of another step: a later approval does not start the call, and the model reads the reason', async () => {
    const r = app();
    await r.holds(left([['apr_r', false, 'not Carol']]));
    await expect(recordApproval(r.session, 'apr_r', true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await r.next();
    expect({ ran: r.ran, read: r.read('r') }).toEqual({ ran: [], read: ['not Carol'] });
  });
});

describe('an approval repeated in the row of another step does not start the call', () => {
  it('nobody approves after the question', async () => {
    const r = app();
    await r.holds(left([['apr_r', true]]));
    await r.streams();
    await r.next();
    expect({ ran: r.ran, read: r.read('r') }).toEqual({ ran: [], read: [NO_ANSWER] });
  });

  // A store can hold a row whose mark was lost: nothing in it says which step it belongs to.
  it('nobody approves after the question, and the row of the outcome has no mark', async () => {
    const r = app();
    const entries = left([['apr_r', true]]);
    delete entries.at(-1)![0].harness_answers_step;
    await r.holds(entries);
    await r.next();
    expect({ ran: r.ran, read: r.read('r') }).toEqual({ ran: [], read: [MAY_HAVE_RUN] });
  });

  it('an approval given after the question is stored and starts the call', async () => {
    const r = app();
    await r.holds(left([['apr_r', true]]));
    await recordApproval(r.session, 'apr_r', true);
    const stored = await r.answers('apr_r');
    await r.resume();
    await r.resume();
    await r.next();
    expect({ stored, ran: r.ran, read: r.read('r') }).toEqual({ stored: ['yes', 'yes beside a result', 'yes'], ran: ['CAROL'], read: ['paid CAROL'] });
  });

  it('an approval in a row of the harness without a mark and without a result starts the call', async () => {
    const r = app();
    await r.holds([...left([['apr_r', true]]), [outcome([], [['apr_r', true]]), true]]);
    await r.resume();
    await r.resume();
    await r.next();
    expect({ ran: r.ran, read: r.read('r') }).toEqual({ ran: ['CAROL'], read: ['paid CAROL'] });
  });

  it('an approval given after the question and repeated beside the outcome of another call of the step starts the call', async () => {
    const r = app();
    const both: Decision[] = [['apr_b', true], ['apr_r', true]];
    await r.holds([
      [user, true], [step([['b', 'BOB'], ['r', 'CAROL']], [['apr_b', 'b'], ['apr_r', 'r']]), true], [outcome([], both), true], [started('b', 'apr_b', 2), true],
      [{ ...outcome([['b', 'BOB', 'paid BOB']], both), harness_answers_step: { position: 2 } }, true],
    ]);
    await r.resume();
    await r.next();
    expect({ ran: r.ran, read: [r.read('b'), r.read('r')] }).toEqual({ ran: ['CAROL'], read: [['paid BOB'], ['paid CAROL']] });
  });

  it('a denial given after the question is stored and stops the call', async () => {
    const r = app();
    await r.holds(left([['apr_r', true]]));
    await recordApproval(r.session, 'apr_r', false, 'not Carol');
    await r.next();
    expect({ ran: r.ran, read: r.read('r') }).toEqual({ ran: [], read: ['not Carol'] });
  });

  it.each<[string, Entry, string]>([
    ['has started', [started('r', 'apr_r', 6), true], MAY_HAVE_RUN],
    ['has a result of the application and no start', [outcome([['r', 'CAROL', 'paid by the application']], []), false], 'paid by the application'],
    ['has a stored text that nobody answered', [{ ...outcome([['r', 'CAROL', NO_ANSWER]], []), harness_answers_step: { position: 6 } }, true], NO_ANSWER],
  ])('a denial that comes when the call %s is refused as too late', async (_what, entry, text) => {
    const r = app();
    await r.holds([...left([['apr_r', true]]), entry]);
    await expect(recordApproval(r.session, 'apr_r', false, 'not Carol')).rejects.toMatchObject({ code: 'approval_not_pending' });
    const stored = await r.answers('apr_r');
    await r.next();
    expect({ stored, ran: r.ran, read: r.read('r') }).toEqual({ stored: ['yes', 'yes beside a result'], ran: [], read: [text] });
  });

  it('a question about a call of an earlier step holds the waiting call until it is answered after it was asked', async () => {
    const r = app();
    await r.holds(left([['apr_x', true]], step([['r', 'CAROL']], [['apr_r', 'r'], ['apr_x', 'a']])));
    await recordApproval(r.session, 'apr_r', true);
    await r.resume();
    const before = [...r.ran];
    // recordApproval() refuses an approval of a question that names no call of its step, so the application stores the answer.
    await r.records(outcome([], [['apr_x', true]]));
    await r.resume();
    await r.resume();
    expect({ before, ran: r.ran }).toEqual({ before: [], ran: ['CAROL'] });
  });

  it('the question has the approval id of an earlier one: a further approval is refused, and the call does not start', async () => {
    const r = app();
    await r.holds(left([], step([['r', 'CAROL']], [['apr_b', 'r']])));
    await expect(recordApproval(r.session, 'apr_b', true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await r.next();
    expect({ ran: r.ran, read: r.read('r') }).toEqual({ ran: [], read: [MAY_HAVE_RUN] });
  });

  it('the step asks two questions, and only the other one is approved after it was asked: only that call starts', async () => {
    const r = app();
    await r.holds(left([['apr_r', true]], step([['r', 'CAROL'], ['s', 'DAVE']], [['apr_r', 'r'], ['apr_s', 's']])));
    await recordApproval(r.session, 'apr_s', true);
    await r.resume();
    await r.resume();
    await r.next();
    expect({ ran: r.ran, read: [r.read('r'), r.read('s')] }).toEqual({ ran: ['DAVE'], read: [[NO_ANSWER], ['paid DAVE']] });
  });
});

describe('a question in a row of its own, for a call of a step the application stored', () => {
  const asked = (early: Entry): Entry[] => [[user, true], [withoutTools(step([['r', 'CAROL']], [])), false], early, [asks('r'), false]];

  it.each<[string, Entry, string]>([
    ['by the harness', [outcome([], [['r', true]]), true], MAY_HAVE_RUN],
    ['by the application, in a list', [outcome([], [['r', true]]), false], MAY_HAVE_RUN],
    ['by the application, on a row itself', [{ type: 'tool_approval_response', approval_id: 'r', approved: true, reason: null }, false], MAY_HAVE_RUN],
  ])('an approval stored before that row %s does not start the call', async (_who, early, text) => {
    const r = app();
    await r.holds(asked(early));
    await r.next();
    expect({ ran: r.ran, read: r.read('r') }).toEqual({ ran: [], read: [text] });
  });

  it('an approval given after that row is stored and starts the call', async () => {
    const r = app();
    await r.holds(asked([outcome([], [['r', true]]), true]));
    await recordApproval(r.session, 'r', true);
    const stored = await r.answers('r');
    await r.resume();
    await r.resume();
    await r.next();
    expect({ stored, ran: r.ran, read: r.read('r') }).toEqual({ stored: ['yes', 'yes'], ran: ['CAROL'], read: ['paid CAROL'] });
  });

  it('an approval stored before that row and repeated behind it, beside the outcome of another call of the step, does not start the call', async () => {
    const r = app();
    await r.holds([
      [user, true], [step([['b', 'BOB'], ['r', 'CAROL']], [['apr_b', 'b']]), false], [outcome([], [['apr_b', true]]), true], [outcome([], [['r', true]]), true],
      [started('b', 'apr_b', 2), true], [asks('r'), false], [{ ...outcome([['b', 'BOB', 'paid BOB']], [['apr_b', true], ['r', true]]), harness_answers_step: { position: 2 } }, true],
    ]);
    await r.next();
    expect({ ran: r.ran, read: [r.read('b'), r.read('r')] }).toEqual({ ran: [], read: [['paid BOB'], [MAY_HAVE_RUN]] });
  });
});

describe('a question in a row of its own, for a call of a step the harness stored', () => {
  const yes = outcome([], [['r', true]]);
  const asked = (before: Entry[] = [], after: Entry[] = []): Entry[] => [[user, true], [withoutTools(step([['r', 'CAROL']], [])), true], ...before, [asks('r'), false], ...after];

  it.each<[string, Entry[]]>([
    ['nobody answers', asked()],
    ['an approval stands before that row', asked([[yes, true]])],
    ['an approval stands behind that row', asked([], [[yes, true]])],
    ['the application stored an approval behind that row', asked([], [[yes, false]])],
  ])('%s: the call does not start, and the model reads that it may have run', async (_what, entries) => {
    const r = app();
    await r.holds(entries);
    await r.resume();
    await r.next();
    expect({ ran: r.ran, read: r.read('r') }).toEqual({ ran: [], read: [MAY_HAVE_RUN] });
  });

  it.each<[string, Entry[], string[]]>([['nothing', asked(), []], ['an approval', asked([], [[yes, true]]), ['yes']]])('with %s behind that row, an approval is refused with the reason and not stored', async (_what, entries, stored) => {
    const r = app();
    await r.holds(entries);
    await expect(recordApproval(r.session, 'r', true)).rejects.toMatchObject({ code: 'approval_not_pending', message: expect.stringContaining('its call may already have run') });
    await r.next();
    expect({ ran: r.ran, stored: await r.answers('r') }).toEqual({ ran: [], stored });
  });

  it('a denial is stored, and the model reads that the call may have run and the reason', async () => {
    const r = app();
    await r.holds(asked());
    await recordApproval(r.session, 'r', false, 'not Carol');
    await r.next();
    expect({ ran: r.ran, stored: await r.answers('r'), read: r.read('r') }).toEqual({ ran: [], stored: ['no'], read: [`${MAY_HAVE_RUN}. not Carol`] });
  });

  it('a result the application stores behind that row is what the model reads', async () => {
    const r = app();
    await r.holds(asked());
    await r.records(outcome([['r', 'CAROL', 'paid by the application']], []));
    await r.next();
    expect({ ran: r.ran, read: r.read('r') }).toEqual({ ran: [], read: ['paid by the application'] });
  });

  it('another call of the step starts on its own approval', async () => {
    const r = app();
    await r.holds([[user, true], [step([['b', 'BOB'], ['r', 'CAROL']], [['apr_b', 'b']]), true], [asks('r'), false]]);
    await recordApproval(r.session, 'apr_b', true);
    await r.resume();
    await r.next();
    expect({ ran: r.ran, read: [r.read('b'), r.read('r')] }).toEqual({ ran: ['BOB'], read: [['paid BOB'], [MAY_HAVE_RUN]] });
  });
});

describe('the call that ran keeps its approval and its result, and does not start again', () => {
  it('in a chat that ran here', async () => {
    const r = app();
    await bobRuns(r, async () => { await r.records(second); });
    await r.resume();
    await r.next();
    expect({ ran: r.ran, stored: await r.answers('apr_b'), read: [r.read('a'), r.read('b')] }).toEqual({ ran: ['BOB'], stored: ['yes', 'yes beside a result'], read: [['not Alice'], ['paid BOB']] });
  });

  it('in a chat stored as rows, with the decisions repeated beside the outcome', async () => {
    const r = app();
    await r.holds(left([['apr_r', true]]));
    await r.resume();
    await r.next();
    expect({ ran: r.ran, stored: await r.answers('apr_b'), read: [r.read('a'), r.read('b')] }).toEqual({ ran: [], stored: ['yes', 'yes beside a result'], read: [['not Alice'], ['paid BOB']] });
  });
});
