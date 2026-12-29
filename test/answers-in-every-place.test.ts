import { describe, expect, it } from 'vitest';
import type { JsonObject, JsonValue, LlmToolCall } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';

/** One stored answer or result more beside the approval of a call, in every place a row can hold one. Judged by what ran and by what the model is sent. */
const UNREADABLE = 'Not run: a question or an answer stored for this step cannot be read, so it is not clear whether this call may run.';
const MAY_HAVE_RUN = 'Tool call was interrupted, it may have run';
class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

type StoredEntry = { position: number; message: JsonObject; harness?: boolean };

function app() {
  const store = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('places');
  const ran: JsonValue[] = [];
  const requests: JsonObject[][] = [];
  const replies: LlmToolCall[][] = [];
  const agent = new AgentRuntime({
    client: async ({ messages }) => {
      requests.push(structuredClone(messages) as JsonObject[]);
      const toolCalls = replies.shift();
      return toolCalls === undefined ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls };
    },
    tools: new ToolRegistry().register({ name: 'pay', description: 'Pay.', handle: (args: JsonObject) => { ran.push(args.to ?? null); return `paid ${String(args.to)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 9, requires_approval: ['pay'] } } }),
  });
  /** The model asks for a payment under each id; the ids of the questions. */
  const asks = async (...calls: [id: string, to: string][]): Promise<string[]> => {
    replies.push(calls.map(([id, to]) => ({ id, name: 'pay', arguments: { to } })));
    return (await agent.send(session, 'Pay.')).pendingApprovals.map(({ id }) => id);
  };
  const record = async (...rows: JsonObject[]): Promise<void> => { await session.thread().record(rows); };
  const key = `${session.key()}:thread`;
  const edit = async (change: (rows: StoredEntry[]) => StoredEntry[]): Promise<void> => { const kept = await store.get(key) as unknown as { messages: StoredEntry[] }; await store.put(key, { ...kept, messages: change(kept.messages) } as unknown as JsonObject); };
  /** What the last request says of each call of the newest step. */
  const told = (): string[] => {
    const rows = requests.at(-1)!;
    const at = rows.reduce((last, row, index) => (row.type === 'assistant' && ((row.tool_calls ?? []) as JsonObject[]).length > 0 ? index : last), -1);
    const results = rows[at + 1]?.type === 'tool_result' ? rows[at + 1]!.tool_results as JsonObject[] : [];
    return (rows[at]!.tool_calls as JsonObject[]).map((call) => results.filter((one) => one.tool_call_id === call.id).map((one) => String(one.result)).join(' AND '));
  };
  /** An empty send, then a new message. */
  const carryOn = async (): Promise<{ ran: JsonValue[]; told: string[] }> => { await agent.send(session, ''); await agent.send(session, 'next'); return { ran, told: told() }; };
  return { session, agent, asks, record, edit, carryOn };
}

const RESULT_ROW = { type: 'tool_result', tool_results: [], tool_approval_responses: [] };
const listed = (entry: JsonObject): JsonObject => ({ tool_approval_responses: [entry] });
/** The places of an answer. Those of the step's own row are written where it is stored. */
const PLACES: Record<string, (entry: JsonObject) => JsonObject> = {
  'the list of a result row': (entry) => ({ ...RESULT_ROW, ...listed(entry) }),
  'a result row itself': (entry) => ({ ...RESULT_ROW, ...entry }),
  'a system row itself': (entry) => ({ type: 'system', content: 'A note.', ...entry }),
  'the list of a system row': (entry) => ({ type: 'system', content: 'A note.', ...listed(entry) }),
  'an answer row itself': (entry) => ({ type: 'tool_approval_response', ...entry }),
  'the list of an answer row': (entry) => ({ type: 'tool_approval_response', approval_id: 'another', approved: true, ...listed(entry) }),
  'a question row itself': (entry) => ({ type: 'tool_approval_request', approvals: [], ...entry }),
  'the list of a question row': (entry) => ({ type: 'tool_approval_request', approvals: [], ...listed(entry) }),
  'the row of the step itself': (entry) => entry,
  'the list of the row of the step': listed,
  'the list of a row with the mark of a start': (entry) => ({ ...RESULT_ROW, ...listed(entry), harness_started: { tool_call_id: 'c7', tool_name: 'pay', approval_id: 'q7' } }),
  'the list of a row with the mark of a replaced step': (entry) => ({ ...RESULT_ROW, ...listed(entry), harness_replaced_step: { position: 1 } }),
  'a row of an unknown type itself': (entry) => ({ type: 'note', ...entry }),
  'the list of a row of an unknown type': (entry) => ({ type: 'note', ...listed(entry) }),
};
const IDS: Record<string, (question: string, earlier: string) => JsonObject> = {
  'the id of the question': (question) => ({ approval_id: question }), 'the id of the call': () => ({ approval_id: 'c1' }), 'an id nobody asked under': () => ({ approval_id: 'zz' }),
  'an empty id': () => ({ approval_id: '' }), 'an id that is a space': () => ({ approval_id: ' ' }), 'no id': () => ({}), "an earlier step's question": (_question, earlier) => ({ approval_id: earlier }),
};
const VALUES: [string, JsonObject][] = [['true', { approved: true }], ['false', { approved: false }], ["'false'", { approved: 'false' }], ['0', { approved: 0 }], ['null', { approved: null }], ['missing', {}], ['1', { approved: 1 }], ["'true'", { approved: 'true' }], ['an empty text', { approved: '' }], ['an object', { approved: {} }]];

/** What the approved call reads in the end. It runs exactly where that is its own result. */
function wanted(place: string, id: string, value: string): string {
  const itself = place.endsWith('itself');
  if (place === 'the list of a row of an unknown type') return UNREADABLE;
  if (place === 'a row of an unknown type itself') return value === 'true' || value === 'missing' ? 'paid ALICE' : UNREADABLE;
  if (value === 'true') {
    return id === 'no id' && !itself ? UNREADABLE : 'paid ALICE';
  }
  if (id === "an earlier step's question" || (itself && place !== 'an answer row itself' && (value === 'missing' || id === 'no id'))) return 'paid ALICE';
  return id === 'the id of the question' || id === 'the id of the call' ? 'NOT THIS ONE' : UNREADABLE;
}

/** Whether the row holds a no to the question itself, where an answer is read: a yes after it is refused. */
const refuses = (place: string, id: string, value: string, when: string): boolean => when === 'before' && value !== 'true' && id === 'the id of the question'
  && (place === 'the list of a result row' || place === 'an answer row itself');

describe('one stored answer more, with any value, before or after the approval', () => {
  it.each(Object.keys(PLACES).flatMap((place) => Object.keys(IDS).map((id) => [place, id] as const)))('in %s, under %s: only true stops nothing', async (place, id) => {
    const seen: string[] = [];
    const right: string[] = [];
    for (const [value, given] of VALUES) for (const when of place.includes('of the step') ? ['before'] : ['before', 'after']) {
      const r = app();
      let earlier = '';
      if (id === "an earlier step's question") { [earlier] = await r.asks(['c0', 'EARLY']) as [string]; await recordApproval(r.session, earlier, true); await r.agent.send(r.session, ''); }
      const [question] = await r.asks(['c1', 'ALICE']);
      const row = PLACES[place]!({ ...IDS[id]!(question!, earlier), ...given, reason: 'NOT THIS ONE' });
      const store = async (): Promise<void> => place.includes('of the step')
        ? r.edit((rows) => rows.map((kept) => ((kept.message.tool_calls as JsonObject[] | undefined)?.some((call) => call.id === 'c1') ? { ...kept, message: { ...kept.message, ...row } } : kept)))
        : r.record(row);
      if (when === 'before') await store();
      const answer = await recordApproval(r.session, question!, true).then(() => 'accepted', (error: { code?: unknown }) => String(error.code));
      if (when === 'after') await store();
      const { ran, told } = await r.carryOn();
      const times = ran.filter((one) => one === 'ALICE').length;
      seen.push(`${value}, ${when}: ${answer}, ran ${times}, reads ${told.join()}`);
      right.push(`${value}, ${when}: ${refuses(place, id, value, when) ? 'approval_not_pending' : 'accepted'}, ran ${wanted(place, id, value) === 'paid ALICE' ? 1 : 0}, reads ${wanted(place, id, value)}`);
    }
    expect(seen).toEqual(right);
  });
});

describe('one stored result more, after the approvals of two calls', () => {
  const done = { name: 'pay', result: 'FROM THE APP' };
  const good = { tool_call_id: 'c2', tool_name: 'pay', args: { to: 'BOB' }, result: 'FROM THE APP', tool_call_result_id: null, artifacts: [] };
  const NEITHER = { ran: [], told: [MAY_HAVE_RUN, MAY_HAVE_RUN] };
  const SECOND = { ran: ['BOB'], told: [MAY_HAVE_RUN, 'paid BOB'] };
  const BOTH = { ran: ['ALICE', 'BOB'], told: ['paid ALICE', 'paid BOB'] };
  it.each<[string, JsonObject, { ran: string[]; told: string[] }]>([
    ['a result row itself, without a call id', { type: 'tool_result', ...done }, NEITHER],
    ['a result row itself, with an empty call id', { type: 'tool_result', ...done, tool_call_id: '' }, NEITHER],
    ['a result row itself, with the call id', { type: 'tool_result', ...done, tool_call_id: 'c1' }, { ran: ['BOB'], told: ['FROM THE APP', 'paid BOB'] }],
    ['a result row itself beside an empty list, without a call id', { type: 'tool_result', ...done, tool_results: [] }, NEITHER],
    ['a result row itself beside an empty list, with the call id', { type: 'tool_result', ...done, tool_call_id: 'c1', tool_results: [] }, SECOND],
    ['a result row itself beside a result for the other call, without a call id', { type: 'tool_result', ...done, tool_results: [good] }, { ran: [], told: [MAY_HAVE_RUN, 'FROM THE APP'] }],
    ['a result row itself beside a result for the other call, null and without a call id', { type: 'tool_result', result: null, tool_results: [good] }, { ran: ['ALICE'], told: ['paid ALICE', 'FROM THE APP'] }],
    ['a row of an unknown type itself, with the call id', { type: 'outcome', ...done, tool_call_id: 'c1' }, SECOND],
    ['a row of an unknown type itself, without a call id', { type: 'outcome', ...done }, BOTH],
    ['the list of a row of an unknown type, without call ids', { type: 'outcome', tool_results: [{ title: 'one' }, { title: 'two', result: 'found' }] }, BOTH],
    ['a result row that holds only an answer', { type: 'tool_result', approval_id: 'another', approved: true }, BOTH],
  ])('%s', async (_what, row, right) => {
    const r = app();
    for (const id of await r.asks(['c1', 'ALICE'], ['c2', 'BOB'])) await recordApproval(r.session, id, true);
    await r.record(row);
    expect(await r.carryOn()).toEqual(right);
  });
});

describe('a result without a call id, stored behind a later step', () => {
  /** An approved call without an id, then a later step with calls under these ids, each with a question of its own. */
  const later = async (...ids: [string, string]): Promise<ReturnType<typeof app>> => {
    const r = app();
    const [question] = await r.asks(['', 'ALICE']);
    await recordApproval(r.session, question!, true);
    await r.record({
      type: 'assistant', content: '', additional_content: {},
      tool_calls: ids.map((id, at) => ({ id, name: 'pay', arguments: { to: ['BOB', 'CAROL'][at]! } })),
      tool_approval_requests: ids.map((id, at) => ({ approval_id: ['q1', 'q2'][at]!, tool_call_id: id, arguments_format: 1 })),
    });
    return r;
  };
  const result: JsonObject = { ...RESULT_ROW, tool_results: [{ tool_call_id: '', tool_name: 'pay', args: { to: 'ALICE' }, result: 'FROM THE APP', tool_call_result_id: null, artifacts: [] }] };

  it('can be the result of any call there: a denial that comes after it is refused, and none of them runs', async () => {
    const r = await later('c2', 'c2');
    await r.record(result);
    await expect(recordApproval(r.session, 'q2', false, 'NO')).rejects.toMatchObject({ code: 'approval_not_pending' });
    // Both calls have the same id, so both answers stand under it.
    const both = `${MAY_HAVE_RUN} AND ${MAY_HAVE_RUN}`;
    expect(await r.carryOn()).toEqual({ ran: [], told: [both, both] });
  });

  it('is not the result of a call denied before it: that one reads its denial, and the approved one does not run', async () => {
    const r = await later('c2', 'c3');
    await recordApproval(r.session, 'q1', true);
    await recordApproval(r.session, 'q2', false, 'NO');
    await r.record(result);
    expect(await r.carryOn()).toEqual({ ran: [], told: [MAY_HAVE_RUN, 'NO'] });
  });
});

describe('a stored start', () => {
  const start = (call: string, question: string): StoredEntry => ({ position: 3, harness: true, message: { ...RESULT_ROW, harness_started: { tool_call_id: call, tool_name: 'pay', approval_id: question }, harness_answers_step: { position: 2 } } });
  it.each([['of the first call', 'c1', ['BOB'], [MAY_HAVE_RUN, 'paid BOB']], ['that names the second call under the question of the first', 'c2', [], [MAY_HAVE_RUN, MAY_HAVE_RUN]]] as const)('%s: no call it can be of runs again', async (_what, call, ran, told) => {
    const r = app();
    const [first, second] = await r.asks(['c1', 'ALICE'], ['c2', 'BOB']);
    await recordApproval(r.session, first!, true);
    await recordApproval(r.session, second!, true);
    await r.edit((rows) => [...rows, { ...start(call, first!), position: rows.length + 1 }]);
    expect(await r.carryOn()).toEqual({ ran, told });
  });
});

describe('an approval the application stored itself, in a step the harness recorded', () => {
  const row = (question: string, approved = true): JsonObject => ({ ...RESULT_ROW, ...listed({ approval_id: question, approved, reason: approved ? null : 'NO' }) });
  const answerRow = (question: string): JsonObject => ({ type: 'tool_approval_response', approval_id: question, approved: true, reason: null });
  const start = (question: string): StoredEntry => ({ position: 4, harness: true, message: { ...RESULT_ROW, harness_started: { tool_call_id: 'c1', tool_name: 'pay', approval_id: question }, harness_answers_step: { position: 2 } } });
  const RUNS = { ran: ['ALICE'], told: ['paid ALICE'] };
  const said = (text: string): { ran: string[]; told: string[] } => ({ ran: [], told: [text] });
  it.each<[string, (r: ReturnType<typeof app>, question: string) => Promise<unknown>, { ran: string[]; told: string[] }]>([
    ['alone, in a result row: the call runs', (r, q) => r.record(row(q)), RUNS],
    ['alone, in an answer row: the call runs', (r, q) => r.record(answerRow(q)), RUNS],
    ['twice: one run', (r, q) => r.record(row(q), row(q)), RUNS],
    ['stored again after the call ran: no second run', async (r, q) => { await r.record(row(q)); await r.agent.send(r.session, ''); await r.record(row(q)); }, RUNS],
    ['behind a denial: the denial is read', async (r, q) => { await recordApproval(r.session, q, false, 'NO'); await r.record(row(q)); }, said('NO')],
    ['before a denial: the denial is read', async (r, q) => { await r.record(row(q)); await recordApproval(r.session, q, false, 'NO'); }, said('NO')],
    ['before a stored start: may have run', async (r, q) => { await r.record(row(q)); await r.edit((rows) => [...rows, start(q)]); }, said(MAY_HAVE_RUN)],
    ['before a message: a later step replaced it', (r, q) => r.record(row(q), { type: 'user', content: 'Never mind.' }), said('Tool call was not run because a later step replaced it')],
  ])('%s', async (_what, store, right) => {
    const r = app();
    const [question] = await r.asks(['c1', 'ALICE']);
    await store(r, question!);
    expect(await r.carryOn()).toEqual(right);
  });
});

describe('which answer is read', () => {
  it.each([['the function first', true], ['the row first', false]] as const)('two denials of one call, %s: the first one is read', async (_what, ours) => {
    const r = app();
    const [question] = await r.asks(['c1', 'ALICE']);
    const row = (reason: string): JsonObject => ({ type: 'system', content: 'A note.', approval_id: question!, approved: false, reason });
    if (!ours) await r.record(row('FIRST'));
    await recordApproval(r.session, question!, false, ours ? 'FIRST' : 'SECOND');
    if (ours) await r.record(row('SECOND'));
    expect(await r.carryOn()).toEqual({ ran: [], told: ['FIRST'] });
  });

  it('a call nobody approved, beside an approved one, in a replaced step: only the approved one may have run', async () => {
    const r = app();
    const replaced = 'Tool call was not run because a later step replaced it';
    const calls = [['c1', 'ALICE'], ['c2', 'BOB']].map(([id, to]) => ({ id: id!, name: 'pay', arguments: { to: to! } }));
    await r.record({ type: 'user', content: 'go' }, { type: 'assistant', content: '', tool_calls: calls, additional_content: {}, tool_approval_requests: calls.map(({ id }) => ({ approval_id: `q_${id}`, tool_call_id: id, arguments_format: 1 })) },
      { ...RESULT_ROW, tool_approval_responses: [{ approval_id: 'q_c1', approved: true, reason: null }] }, { type: 'user', content: 'Never mind.' });
    // What 0.11.3 stored for both calls.
    await r.edit((rows) => [...rows, { position: rows.length + 1, harness: true, message: { ...RESULT_ROW, tool_results: calls.map((call) => ({ tool_call_id: call.id, tool_name: call.name, args: call.arguments, result: replaced, tool_call_result_id: null, artifacts: [] })), harness_replaced_step: { position: 2 } } }]);
    expect(await r.carryOn()).toEqual({ ran: [], told: [MAY_HAVE_RUN, replaced] });
  });
});
