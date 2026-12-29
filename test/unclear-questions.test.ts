import { describe, expect, it } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordApproval, type JsonObject, type JsonValue, type LlmRequest } from '../src/index.js';

// Stored steps with a question that fits no call exactly, or with two for one
// call. Judged at what ran, what is stored and what the model is sent. Offline.

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const UNCLEAR = 'Not run: this call has more than one question, so it is not clear which answer belongs to it.';
const UNREADABLE = 'Not run: a question or an answer stored for this step cannot be read, so it is not clear whether this call may run.';
const REASON = 'NOT THIS ONE';
const OTHER = 'NOR THAT ONE';
const HIDDEN = '\u200b';
type Answer = 'yes' | 'no' | 'a reason' | 'another reason' | null;

const call = (id: string, to: string): JsonObject => ({ id, name: 'pay', arguments: { to }, result_id: null, reasoning_id: null, reasoning_summary: null });
// Ids of the harness's form in a step it recorded, of an application's own in any other.
const approval = (at: number, marked = true): string => (marked ? `apr_${String(at + 1).repeat(32)}` : `order-${at + 1}`);

/** One stored step with `calls` and a question for each of `ids` (under `approvals`), the answers given in order, then two sends. `before`: an earlier step asked under the first of them, and is answered. */
async function told(calls: JsonObject[], ids: string[], answers: Answer[], { marked = true, asks = true, approvals = ids.map((_id, at) => approval(at, marked)), before = false } = {}) {
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const durable = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('questions');
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry().register({ name: 'pay', handle: (args) => { ran.push(String(args.to)); return `paid ${String(args.to)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 8, requires_approval: asks ? ['pay'] : [] } } }),
  });
  const rows: JsonObject[] = [
    { type: 'user', content: 'go' },
    ...(before ? [
      { type: 'assistant', content: '', tool_calls: [call('c0', 'CAROL')], additional_content: {}, tool_approval_requests: [{ approval_id: approvals[0]!, tool_call_id: 'c0', arguments_format: 1 }], harness_tool_names: ['pay'] },
      { type: 'tool_result', tool_results: [{ tool_call_id: 'c0', tool_name: 'pay', args: { to: 'CAROL' }, result: 'paid CAROL', tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [{ approval_id: approvals[0]!, approved: true, reason: null }] },
    ] : []),
    { type: 'assistant', content: '', tool_calls: calls, additional_content: {}, tool_approval_requests: ids.map((id, at) => ({ approval_id: approvals[at]!, tool_call_id: id, arguments_format: 1 })), harness_tool_names: ['pay'] },
  ];
  await durable.put(`${session.key()}:thread`, { messages: rows.map((message, at) => ({ position: at + 1, message, recorded_at: '2026-01-01T00:00:00.000Z', run_id: marked ? 'run_1' : null, ...(marked ? { harness: true } : {}) })) as unknown as JsonValue[] });
  const refused: Answer[] = [];
  for (const [at, answer] of answers.entries()) {
    if (answer === null) continue;
    await recordApproval(session, approvals[at]!, answer === 'yes', answer === 'a reason' ? REASON : answer === 'another reason' ? OTHER : null).catch(() => { refused.push(answer); });
  }
  const read: JsonValue[][] = [];
  for (const prompt of ['', 'next']) {
    await agent.send(session, prompt);
    const messages = requests.at(-1)!.messages as unknown as JsonObject[];
    const at = messages.findIndex((row) => row.type === 'assistant' && (row.tool_calls as JsonObject[] | undefined)?.[0]?.id === calls[0]!.id);
    const results = messages[at + 1]!.tool_results as JsonObject[];
    // One answer for each call, by its id: a stored one can stand before one made with the request.
    expect(results).toHaveLength(calls.length);
    read.push(calls.map(({ id }) => results.find((one) => one.tool_call_id === id)!.result!));
  }
  expect(read[1]).toEqual(read[0]);
  const stored = (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_approval_responses as JsonObject[] : []));
  const noes = new Set(stored.filter((one) => one.approved === false).map((one) => one.approval_id));
  return { ran, read: read[0]!, noes: [...noes].sort(), refused };
}

/** The approvals the person said no to. */
const denied = (answers: Answer[]): string[] => answers.flatMap((answer, at) => (answer !== null && answer !== 'yes' ? [approval(at)] : []));

const ANSWERS: [string, Answer[], string][] = [
  ['yes, then no', ['yes', 'no'], UNCLEAR],
  ['no, then yes', ['no', 'yes'], UNCLEAR],
  ['yes twice', ['yes', 'yes'], UNCLEAR],
  ['no twice', ['no', 'no'], UNCLEAR],
  ['yes, then no with a reason', ['yes', 'a reason'], REASON],
  ['no with a reason, then yes', ['a reason', 'yes'], REASON],
  ['no with a reason, then no with another', ['a reason', 'another reason'], `${REASON}; ${OTHER}`],
  ['no with a reason, twice the same', ['a reason', 'a reason'], REASON],
  ['yes to the first only', ['yes', null], UNCLEAR],
  ['yes to the second only', [null, 'yes'], UNCLEAR],
];
const PAIRS: [string, string, string, string][] = [
  ['no id, an empty text and a space', '', '', ' '],
  ['no id, a space and an empty text', '', ' ', ''],
  ['no id, an empty text and an unseen character', '', '', HIDDEN],
  ['no id, an unseen character and an empty text', '', HIDDEN, ''],
  ['an id, the id and the id with a space', 'c1', 'c1', 'c1 '],
  ['an id, the id with a space and the id', 'c1', 'c1 ', 'c1'],
  ['an id, the id and the id after an unseen character', 'c1', 'c1', `${HIDDEN}c1`],
  ['an id, the id with an unseen character and the id', 'c1', `c1${HIDDEN}`, 'c1'],
  ['an id, the same id twice', 'c1', 'c1', 'c1'],
];

describe('one call and two questions', () => {
  it.each(PAIRS.flatMap(([label, id, first, second]) => ANSWERS.map(([said, answers, text]) => [label, said, [id, first, second], answers, text] as const)))('%s, %s: it does not run, every no is stored, and the model reads why', async (_label, _said, [id, first, second], answers, text) => {
    const seen = await told([call(id, 'ALICE')], [first, second], answers);
    expect(seen).toMatchObject({ ran: [], read: [text], noes: denied(answers) });
    expect(seen.refused.filter((answer) => answer !== 'yes')).toEqual([]);
  });

  it.each(PAIRS.flatMap((pair) => [true, false].map((asks) => [pair[0], asks ? 'asks about' : 'lets run', pair, asks] as const)))('%s, on a step without the mark whose tool the mode %s: the model reads that it may have run', async (_label, _mode, [, id, first, second], asks) => {
    const seen = await told([call(id, 'ALICE')], [first, second], ['yes', 'no'], { marked: false, asks });
    expect(seen).toMatchObject({ ran: [], read: [expect.stringMatching(/, it may have run$/)], noes: [approval(1, false)] });
  });
});

describe('one call and one question that only looks like its own', () => {
  it.each([['no id and a space', '', ' '], ['an id and the id with a space', 'c1', 'c1 ']] as const)('%s: no answer runs it, and a no is what the model reads', async (_label, id, question) => {
    expect(await told([call(id, 'ALICE')], [question], ['yes'])).toMatchObject({ ran: [], read: ['No approval response provided'] });
    expect(await told([call(id, 'ALICE')], [question], ['no'])).toMatchObject({ ran: [], read: ['User denied tool execution'], noes: [approval(0)] });
    expect(await told([call(id, 'ALICE')], [question], ['a reason'])).toMatchObject({ ran: [], read: [REASON], noes: [approval(0)] });
  });
});

describe('what the question could not mean', () => {
  it.each([['c1', 'c1 '], ['', ' ']])('beside a call "%s" with such a question, a call with its own id and its own yes runs', async (id, stray) => {
    expect(await told([call(id, 'ALICE'), call('c2', 'BOB')], [id, stray, 'c2'], ['yes', 'no', 'yes'])).toMatchObject({ ran: ['BOB'], read: [UNCLEAR, 'paid BOB'], noes: [approval(1)] });
  });

  it.each([['c1', 'c1'], ['', '']])('beside a call "%s" with two questions of the same id, a call with its own id and its own yes runs', async (id, again) => {
    expect(await told([call(id, 'ALICE'), call('c2', 'BOB')], [id, again, 'c2'], ['yes', 'no', 'yes'])).toMatchObject({ ran: ['BOB'], read: [UNCLEAR, 'paid BOB'], noes: [approval(1)] });
  });

  it.each([['c1', 'c2'], ['123', '124'], ['', 'c2']].flatMap(([id, own]) => [true, false].map((marked) => [id!, own!, marked ? 'with' : 'without', marked] as const)))('two questions for a call "%s", and a call "%s" with one of its own, on a step %s the mark: the second follows its own answer', async (id, own, _step, marked) => {
    const first = marked ? UNCLEAR : expect.stringMatching(/, it may have run$/);
    const step = [call(id, 'ALICE'), call(own, 'BOB')];
    expect(await told(step, [id, id, own], ['yes', 'yes', 'yes'], { marked })).toMatchObject({ ran: ['BOB'], read: [first, 'paid BOB'], noes: [] });
    expect(await told(step, [id, own, id], ['yes', 'yes', 'no'], { marked })).toMatchObject({ ran: ['BOB'], read: [first, 'paid BOB'], noes: [approval(2, marked)] });
    expect(await told(step, [id, id, own], ['yes', 'yes', 'a reason'], { marked })).toMatchObject({ ran: [], read: [first, 'NOT THIS ONE'], noes: [approval(2, marked)] });
  });

  it('beside it, a call nobody was asked about: neither runs, and the model reads a result for both', async () => {
    const NOT_ASKED = expect.stringMatching(/, it may have run$|^No approval response provided$/);
    expect(await told([call('c1', 'ALICE'), call('c2', 'BOB')], ['c1', 'c1'], ['yes', 'yes'])).toMatchObject({ ran: [], read: [UNCLEAR, NOT_ASKED] });
    for (const asks of [true, false]) expect(await told([call('c1', 'ALICE'), call('c2', 'BOB')], ['c1', 'c1'], ['yes', 'yes'], { marked: false, asks })).toMatchObject({ ran: [], read: [expect.stringMatching(/, it may have run$/), NOT_ASKED] });
  });

  it('on a step without the mark, a call with its own id and its own yes still runs', async () => {
    expect(await told([call('c1', 'ALICE'), call('c2', 'BOB')], ['c1', 'c1 ', 'c2'], ['yes', 'no', 'yes'], { marked: false })).toMatchObject({ ran: ['BOB'], read: [expect.stringMatching(/, it may have run$/), 'paid BOB'], noes: [approval(1, false)] });
  });

  it('on a step without the mark, asked under ids of the form the harness makes, a call with its own id and its own yes still runs', async () => {
    expect(await told([call('c1', 'ALICE'), call('c2', 'BOB')], ['c1', 'c1 ', 'c2'], ['yes', 'no', 'yes'], { marked: false, approvals: [0, 1, 2].map((at) => approval(at)) }))
      .toMatchObject({ ran: ['BOB'], read: [expect.stringMatching(/, it may have run$/), 'paid BOB'], noes: [approval(1)] });
  });

  it.each([['with', true], ['without', false]] as const)('on a step %s the mark, one of its two questions was asked by an earlier step: the call does not run', async (_step, marked) => {
    expect(await told([call('c1', 'ALICE')], ['c1', 'c1'], [null, 'yes'], { marked, before: true })).toMatchObject({ ran: [], read: [marked ? UNCLEAR : expect.stringMatching(/, it may have run$/)], noes: [] });
  });

  it.each([['with', true], ['without', false]] as const)('on a step %s the mark, two questions under one approval id: no call of the step runs', async (_step, marked) => {
    const SAME = 'Tool call was not run because another call in this step has the same id';
    const [one, other] = [approval(0, marked), approval(1, marked)];
    expect(await told([call('c1', 'ALICE'), call('c2', 'BOB')], ['c1', 'c1', 'c2'], ['yes', null, 'yes'], { marked, approvals: [one, one, other] })).toMatchObject({ ran: [], read: [SAME, SAME], noes: [] });
  });

  it.each([['with', true], ['without', false]] as const)('on a step %s the mark, one call without an id and two questions under one approval id: it does not run', async (_step, marked) => {
    const SAME = 'Tool call was not run because another call in this step has the same id';
    const one = approval(0, marked);
    expect(await told([call('', 'ALICE')], ['', ''], ['yes', null], { marked, approvals: [one, one] })).toMatchObject({ ran: [], read: [SAME], noes: [] });
  });

  it('a question with an id that looks like no call\'s: the approved call does not run', async () => {
    expect(await told([call('c1', 'ALICE')], ['c1', 'zz'], ['yes', 'no'])).toMatchObject({ ran: [], read: [UNREADABLE] });
  });

  it.each([['', ' '], ['c1', 'c1 ']])('two calls "%s" and "%s", each with its own exact question: each reads its own answer', async (first, second) => {
    expect(await told([call(first, 'ALICE'), call(second, 'BOB')], [first, second], ['yes', 'yes'])).toMatchObject({ ran: ['ALICE', 'BOB'], read: ['paid ALICE', 'paid BOB'] });
    expect(await told([call(first, 'ALICE'), call(second, 'BOB')], [first, second], ['no', 'yes'])).toMatchObject({ ran: ['BOB'], read: ['User denied tool execution', 'paid BOB'], noes: [approval(0)] });
  });

  it('two calls without an id, each with its own exact question, and a third that fits neither: neither runs', async () => {
    expect(await told([call('', 'ALICE'), call(' ', 'BOB')], ['', ' ', HIDDEN], ['yes', 'yes', 'no'])).toMatchObject({ ran: [], read: [UNCLEAR, UNCLEAR], noes: [approval(2)] });
  });
});

describe.each([['asks about', true], ['lets run', false]] as const)('a reason the person gave, on a step without the mark whose tool the mode %s', (_mode, asks) => {
  it.each([...PAIRS.map(([label, id, first, second]) => [label, id, [first, second], ['yes', 'a reason']] as const), ['an id, only the id with a space', 'c1', ['c1 '], ['a reason']] as const])('%s: the model reads the reason, which does not say that the call did not run', async (_label, id, ids, answers) => {
    const seen = await told([call(id, 'ALICE')], [...ids], [...answers], { marked: false, asks });
    expect(seen).toMatchObject({ ran: [], read: ['NOT THIS ONE'], noes: [approval(ids.length - 1, false)] });
  });
});

describe('the characters ignored at the ends of an id', () => {
  // First and last of each range, the same list in every language.
  const RANGES: [number, number][] = [
    [0x0000, 0x0020], [0x007F, 0x00A0], [0x1680, 0x1680], [0x2000, 0x200A], [0x2028, 0x2028], [0x2029, 0x2029],
    [0x202F, 0x202F], [0x205F, 0x205F], [0x3000, 0x3000], [0x00AD, 0x00AD], [0x034F, 0x034F], [0x061C, 0x061C],
    [0x115F, 0x115F], [0x1160, 0x1160], [0x17B4, 0x17B4], [0x17B5, 0x17B5], [0x180B, 0x180F], [0x200B, 0x200F],
    [0x202A, 0x202E], [0x2060, 0x206F], [0x3164, 0x3164], [0xFE00, 0xFE0F], [0xFEFF, 0xFEFF], [0xFFA0, 0xFFA0],
    [0xFFF0, 0xFFF8], [0x1BCA0, 0x1BCA3], [0x1D173, 0x1D17A], [0xE0000, 0xE0FFF], [0x2800, 0x2800], [0x1D159, 0x1D159],
  ];
  const name = (point: number): string => `U+${point.toString(16).toUpperCase().padStart(4, '0')}`;
  it.each([...new Set(RANGES.flat())].map((point) => [name(point), String.fromCodePoint(point)] as const))('%s before or after an id: the call does not run', async (_name, one) => {
    for (const question of [`c1${one}`, `${one}c1`]) expect(await told([call('c1', 'ALICE')], ['c1', question], ['yes', 'no'])).toMatchObject({ ran: [], read: [UNCLEAR], noes: [approval(1)] });
    expect(await told([call('', 'ALICE')], ['', one], ['yes', 'no'])).toMatchObject({ ran: [], read: [UNCLEAR], noes: [approval(1)] });
  });

  // The neighbours of the ranges.
  const OUTSIDE = [...new Set(RANGES.flatMap(([first, last]) => [first - 1, last + 1]))].filter((point) => point >= 0 && !RANGES.some(([first, last]) => point >= first && point <= last));
  it.each(OUTSIDE.map((point) => [name(point), `c1${String.fromCodePoint(point)}`] as const))('%s is not one of them: the id is another one, so the question names no call, and the call does not run', async (_name, question) => {
    expect(await told([call('c1', 'ALICE')], ['c1', question], ['yes', 'no'])).toMatchObject({ ran: [], read: [UNREADABLE] });
  });

  it.each([['in the middle', 'c\u200b1'], ['another letter case', 'C1']])('%s: the id is another one, so the question names no call, and the call does not run', async (_name, question) => {
    expect(await told([call('c1', 'ALICE')], ['c1', question], ['yes', 'no'])).toMatchObject({ ran: [], read: [UNREADABLE] });
  });
});
