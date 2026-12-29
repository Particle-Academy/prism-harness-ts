import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest, LlmToolCall } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';

// Calls with two ids, questions about no call, and a yes that comes after a message. Judged at what ran and what the model is sent. Offline.

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const DENIED = 'User denied tool execution';
const NOT_ASKED = 'No approval response provided';
const NOT_CLEAR = 'Not run: a question or an answer stored for this step cannot be read, so it is not clear whether this call may run.';
const TWO_QUESTIONS = 'Not run: this call has more than one question, so it is not clear which answer belongs to it.';
const UNCERTAIN = 'Tool call was interrupted, it may have run';

/** `pay` needs a person's yes, `look` does not. `on.failing`: how many of the next requests fail. `on.running`: what happens while the next call runs. */
function app() {
  const on: { failing: number; running: (() => Promise<unknown>) | null } = { failing: 0, running: null };
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  /** The calls the model asks for in its next replies. */
  const replies: LlmToolCall[][] = [];
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const run = async (args: JsonObject): Promise<string> => {
    ran.push(String(args.to));
    const running = on.running;
    on.running = null;
    await running?.();
    return `paid ${String(args.to)}`;
  };
  const agent = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      if (on.failing > 0) { on.failing -= 1; throw new Error('The provider is down.'); }
      const toolCalls = replies.shift();
      return toolCalls === undefined ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls };
    },
    tools: new ToolRegistry().register({ name: 'pay', handle: run }).register({ name: 'look', handle: run }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay', 'look'], max_steps: 8, requires_approval: ['pay'] } } }),
  });
  /** What the last request says of each of these calls. */
  const read = (...ids: string[]): unknown[] => {
    const results = (requests.at(-1)!.messages as unknown as JsonObject[]).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : []));
    return ids.flatMap((id) => results.filter((one) => one.tool_call_id === id).map((one) => one.result!));
  };
  return { session, agent, on, ran, replies, read };
}

const call = (id: string, to: string, name = 'pay', second: string | null = null): JsonObject => ({ id, name, arguments: { to }, result_id: second, reasoning_id: null, reasoning_summary: null });
/** A step, with a question under each approval id about the call id beside it. */
const step = (calls: JsonObject[], asked: [approval: string, id: string][]): JsonObject => ({
  type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['pay', 'look'], tool_calls: calls,
  tool_approval_requests: asked.map(([approval, id]) => ({ approval_id: approval, tool_call_id: id, arguments_format: 1 })),
});
/** A step of the harness in which it asked nobody: it stores the names of its tools only when it asks. */
const unasked = (calls: JsonObject[]): JsonObject => Object.fromEntries(Object.entries(step(calls, [])).filter(([key]) => key !== 'harness_tool_names'));
const answer = (id: string, approved: boolean): JsonObject => ({ type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: id, approved, reason: null }] });
const no = (id: string): JsonObject => answer(id, false);
const yes = (id: string): JsonObject => answer(id, true);
/** A question in a row of its own, as 0.3.0 stored it: its approval id is the id of the call. */
const asks = (...ids: string[]): JsonObject => ({ type: 'tool_approval_request', approvals: ids.map((id) => ({ id })) });
const result = (id: string, second: string | null): JsonObject => ({ type: 'tool_result', tool_results: [{ tool_call_id: id, tool_name: 'pay', args: {}, result: 'stored', tool_call_result_id: second, artifacts: [] }], tool_approval_responses: [] });
/** What the caller is told: "accepted", or the code of the error. */
const told = async (act: Promise<void>): Promise<unknown> => await act.then(() => 'accepted', (error: { code?: unknown }) => error.code ?? error);

/** A call: its own id, its second id, whom it pays. */
type Call = [id: string, second: string | null, to: string];

/** One recorded step with `calls`, a question for each of them and the `others`, `before` it the rows of an earlier step; a yes to every question about a call, then `rows` as an application records them, then two sends. */
async function seen(calls: Call[], { others = [], rows = [], before = [] }: { others?: string[]; rows?: JsonObject[]; before?: JsonObject[] }) {
  const { session, agent, ran, read } = app();
  await session.thread().record([{ type: 'user', content: 'go' }, ...before,
    step(calls.map(([id, second, to]) => call(id, to, 'pay', second)), [...calls.map(([id]) => id), ...others].map((id, at) => [`q${at + 1}`, id]))], 'run_1', HARNESS_RECORDING);
  for (const at of calls.keys()) await recordApproval(session, `q${at + 1}`, true);
  if (rows.length > 0) await session.thread().record(rows);
  const reads: unknown[][] = [];
  for (const prompt of ['', 'next']) {
    await agent.send(session, prompt);
    reads.push(read(...calls.map(([id]) => id)));
  }
  expect(reads[1]).toEqual(reads[0]);
  return { ran, read: reads[0]! };
}

describe('a stored denial under an id of a call', () => {
  it('that is the second id of one call and the own id of another stops both', async () => {
    expect(await seen([['fc_1', 'call_1', 'ALICE'], ['call_1', 'call_7', 'BOB']], { rows: [no('call_1')] })).toEqual({ ran: [], read: [NOT_CLEAR, DENIED] });
  });

  it('that is the second id of two calls stops both', async () => {
    expect(await seen([['fc_1', 'call_1', 'ALICE'], ['fc_2', 'call_1', 'BOB']], { rows: [no('call_1')] })).toEqual({ ran: [], read: [NOT_CLEAR, NOT_CLEAR] });
  });

  it.each([['the own id', 'fc_1', DENIED], ['the second id', 'call_1', NOT_CLEAR]])('that is %s of one call only leaves the other call alone', async (_which, id, text) => {
    expect(await seen([['fc_1', 'call_1', 'ALICE'], ['fc_2', 'call_2', 'BOB']], { rows: [no(id)] })).toEqual({ ran: ['BOB'], read: [text, 'paid BOB'] });
  });

  it('that is the second id of a call and has a reason stops the call, and the model does not read the reason', async () => {
    const denial: JsonObject = { type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'call_1', approved: false, reason: 'Too dear.' }] };
    expect(await seen([['fc_1', 'call_1', 'ALICE']], { rows: [denial] })).toEqual({ ran: [], read: [NOT_CLEAR] });
  });

  it('given to a second question about a call, under its second id, leaves the other call alone', async () => {
    expect(await seen([['fc_1', 'call_1', 'ALICE'], ['fc_2', 'call_2', 'BOB']], { others: ['call_1'], rows: [no('q3')] })).toEqual({ ran: ['BOB'], read: [TWO_QUESTIONS, 'paid BOB'] });
  });
});

describe('a stored denial and a question stored only after it, under the same id', () => {
  it('the second id of one call and the own id of another: both stay stopped', async () => {
    expect(await seen([['fc_1', 'call_1', 'ALICE'], ['call_1', 'call_7', 'BOB']], { rows: [no('call_1'), asks('call_1')] })).toEqual({ ran: [], read: [NOT_CLEAR, TWO_QUESTIONS] });
  });

  it('an id that only looks like one of a call, the question after a message, in a step the application recorded: an approval given then starts nothing', async () => {
    const { session, agent, ran } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, step([call('c1', 'ALICE'), call('c2', 'BOB')], [['q1', 'c1']]), no('c2 ')]);
    await agent.send(session, 'go on');
    await session.thread().record([asks('c2 ')]);
    await told(recordApproval(session, 'q1', true));
    await agent.send(session, '');
    expect(ran).toEqual([]);
  });
});

describe('a stored result with two ids', () => {
  it('that name two calls stops them, and a third call one of the ids could mean', async () => {
    expect(await seen([['fc_1', 'call_1', 'ALICE'], ['fc_2', 'call_2', 'BOB'], ['fc_3', 'fc_1', 'CAROL']], { rows: [result('fc_1', 'call_2')] })).toEqual({ ran: [], read: [UNCERTAIN, UNCERTAIN, UNCERTAIN] });
  });

  it('that name one call leaves the other call alone', async () => {
    expect(await seen([['fc_1', 'call_1', 'ALICE'], ['fc_2', 'call_2', 'BOB']], { rows: [result('fc_1', 'call_1')] })).toEqual({ ran: ['BOB'], read: ['stored', 'paid BOB'] });
  });

  it('that name one call stops another call with the same second id', async () => {
    expect(await seen([['fc_1', 'call_1', 'ALICE'], ['fc_2', 'call_1', 'BOB']], { rows: [result('fc_1', 'call_1')] })).toEqual({ ran: [], read: ['stored', UNCERTAIN] });
  });
});

describe('a stored result with one id', () => {
  it.each<[string, string, unknown]>([
    ['the second id of an approved call: the call does not run and the model reads the result once', 'call_1', { ran: [], read: ['stored'] }],
    ['an id of no call: the approved call runs and reads its own outcome', 'call_9', { ran: ['ALICE'], read: ['paid ALICE'] }],
  ])('that is %s', async (_which, id, wanted) => {
    expect(await seen([['fc_1', 'call_1', 'ALICE']], { rows: [result(id, null)] })).toEqual(wanted);
  });
});

describe('a stored result of which only the second id fits', () => {
  type Pair = [id: string, second: string];
  const READ = 'FROM THE APP';
  const late = (id: string, second: string | null, args: JsonObject = {}, text = READ): JsonObject => ({ type: 'tool_result', tool_results: [{ tool_call_id: id, tool_name: 'pay', args, result: text, tool_call_result_id: second, artifacts: [] }], tool_approval_responses: [] });
  /** An earlier call that ran, a later one with an approval, and `stored` before it runs, while it runs or after it ran. Then two sends. */
  async function sent(earlier: Pair, later: Pair, stored: JsonObject, when: 'before' | 'while' | 'after') {
    const { session, agent, on, ran, read } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, step([call(earlier[0], 'CAROL', 'pay', earlier[1])], []), result(...earlier),
      step([call(later[0], 'ALICE', 'pay', later[1])], [['q1', later[0]]])], 'run_1', HARNESS_RECORDING);
    await recordApproval(session, 'q1', true);
    if (when === 'before') await session.thread().record([stored]);
    if (when === 'while') on.running = async () => await session.thread().record([stored]);
    if (when === 'after') {
      await agent.send(session, '');
      await session.thread().record([stored]);
    }
    const reads: unknown[][] = [];
    for (const prompt of ['', 'next']) {
      await agent.send(session, prompt);
      reads.push(read(earlier[0], later[0]));
    }
    expect(reads[1]).toEqual(reads[0]);
    return { ran, read: reads[0]! };
  }

  describe.each<[string, Pair, Pair]>([
    ['the own id of an earlier call and the second id of a later one', ['call_1', 'call_9'], ['fc_2', 'call_1']],
    ['the own id of a later call and the second id of an earlier one', ['fc_1', 'call_1'], ['call_1', 'call_9']],
    ['the second id of an earlier call and of a later one', ['fc_1', 'call_1'], ['fc_2', 'call_1']],
    ['the second id of a later call only', ['c0', 'call_9'], ['fc_2', 'call_1']],
  ])('%s', (_which, earlier, later) => {
    it.each([['an empty id', ''], ['the id of no call', 'mine']].flatMap(([what, id]) => (['while', 'after'] as const).map((when) => [what!, when, id!] as const)))('beside %s, stored %s the later call ran: both keep what their tools gave', async (_what, when, id) => {
      expect(await sent(earlier, later, late(id, 'call_1'), when)).toEqual({ ran: ['ALICE'], read: ['stored', 'paid ALICE'] });
    });
  });

  it.each(['while', 'after'] as const)('in the place of the call id, stored %s the call ran: the call keeps what its tool gave', async (when) => {
    expect(await sent(['c0', 'call_9'], ['fc_2', 'call_1'], late('call_1', null), when)).toEqual({ ran: ['ALICE'], read: ['stored', 'paid ALICE'] });
  });

  describe('stored before the run that answers another call, which repeats results in a row of its own', () => {
    /** The harness records `rows`, the last of them a step with `q1`; the application stores `stored`; `q1` is answered or not; then two sends. */
    async function repeated(rows: JsonObject[], stored: JsonObject[], approved: boolean | null, ids: string[]) {
      const { session, agent, ran, read } = app();
      await session.thread().record([{ type: 'user', content: 'go' }, ...rows], 'run_1', HARNESS_RECORDING);
      if (stored.length > 0) await session.thread().record(stored);
      if (approved !== null) await recordApproval(session, 'q1', approved);
      await agent.send(session, '');
      const first = read(...ids);
      const own = (await session.thread().messages()).filter(({ harness, message }) => harness === true && message.type === 'tool_result').at(-1)!;
      await agent.send(session, 'next');
      expect(read(...ids)).toEqual(first);
      return { session, agent, ran, read: first, readNow: () => read(...ids), repeats: (own.message.tool_results as JsonObject[]).map((one) => one.result) };
    }
    const ANSWERS: [string, boolean | null, string][] = [['approved', true, 'paid ALICE'], ['denied', false, DENIED], ['not answered', null, NOT_ASKED]];
    const ACROSS = [unasked([call('c0', 'CAROL', 'pay', 'call_9')]), late('c0', 'call_9', { to: 'CAROL' }, 'gave CAROL'), step([call('fc_2', 'ALICE', 'pay', 'call_1')], [['q1', 'fc_2']])];
    const INSIDE = [step([call('c0', 'CAROL', 'pay', 'call_9'), call('fc_2', 'ALICE', 'pay', 'call_1')], [['q1', 'fc_2']]), late('c0', 'call_9', { to: 'CAROL' }, 'gave CAROL')];

    describe.each([['of a call of an earlier step', ACROSS], ['of a call of the same step', INSIDE]])('%s that ran', (_where, rows) => {
      it.each(ANSWERS)('the other call %s: the call keeps what its tool gave', async (_what, approved, text) => {
        const { ran, read } = await repeated(rows, [late('mine', 'call_9')], approved, ['c0', 'fc_2']);
        expect({ ran, read }).toEqual({ ran: approved === true ? ['ALICE'] : [], read: ['gave CAROL', text] });
      });
    });

    it('under the own id of a call of an earlier step that ran: the call keeps what its tool gave', async () => {
      const { ran, read } = await repeated(ACROSS, [late('c0', null)], true, ['c0', 'fc_2']);
      expect({ ran, read }).toEqual({ ran: ['ALICE'], read: ['gave CAROL', 'paid ALICE'] });
    });

    it('with the arguments of an earlier call whose own id a call of this step has too, which ran: each keeps what its tool gave', async () => {
      const rows = [unasked([call('c0', 'CAROL')]), late('c0', null, { to: 'CAROL' }, 'gave CAROL'),
        step([call('c0', 'BOB'), call('fc_2', 'ALICE')], [['q1', 'fc_2']]), late('c0', null, { to: 'BOB' }, 'gave BOB')];
      const { ran, read } = await repeated(rows, [late('c0', null, { to: 'CAROL' })], true, ['c0', 'fc_2']);
      expect({ ran, read }).toEqual({ ran: ['ALICE'], read: ['gave CAROL', 'gave BOB', 'paid ALICE'] });
    });

    it('of a call without an outcome, and a newer one after that run: the model reads the newer one', async () => {
      const rows = [step([call('c0', 'CAROL', 'pay', 'call_9'), call('fc_2', 'ALICE', 'pay', 'call_1')], [['q0', 'c0'], ['q1', 'fc_2']])];
      const { session, agent, ran, read, readNow } = await repeated(rows, [late('mine', 'call_9')], true, ['c0', 'fc_2']);
      await session.thread().record([late('mine', 'call_9', {}, 'NEWER')]);
      await agent.send(session, 'and now');
      expect({ ran, read, now: readNow() }).toEqual({ ran: ['ALICE'], read: [READ, 'paid ALICE'], now: ['NEWER', 'paid ALICE'] });
    });

    it('control, under the own id of a call of the step without an outcome: the run repeats it', async () => {
      const rows = [step([call('c0', 'CAROL', 'pay', 'call_9'), call('fc_2', 'ALICE', 'pay', 'call_1')], [['q0', 'c0'], ['q1', 'fc_2']])];
      const { ran, read, repeats } = await repeated(rows, [late('c0', null)], true, ['c0', 'fc_2']);
      expect({ ran, read, repeats }).toEqual({ ran: ['ALICE'], read: [READ, 'paid ALICE'], repeats: [READ, 'paid ALICE'] });
    });

    it('control, nothing stored by the application: the run repeats what the harness stored for the step', async () => {
      const { ran, read, repeats } = await repeated(INSIDE, [], true, ['c0', 'fc_2']);
      expect({ ran, read, repeats }).toEqual({ ran: ['ALICE'], read: ['gave CAROL', 'paid ALICE'], repeats: ['gave CAROL', 'paid ALICE'] });
    });
  });

  it.each<[string, JsonObject]>([['its arguments', { to: 'ALICE' }], ['no arguments', {}]])('of a call that ran beside two calls without an id, with %s: the call keeps what its tool gave', async (_what, args) => {
    const { session, agent, ran, read } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, unasked([call('', 'BOB'), call('', 'CAROL'), call('fc_3', 'ALICE', 'pay', 'call_3')]),
      late('', null, { to: 'BOB' }, 'gave BOB'), late('', null, { to: 'CAROL' }, 'gave CAROL'), late('fc_3', 'call_3', { to: 'ALICE' }, 'gave ALICE')], 'run_1', HARNESS_RECORDING);
    await session.thread().record([late('mine', 'call_3', args)]);
    for (const prompt of ['', 'next']) {
      await agent.send(session, prompt);
      expect({ ran, read: read('fc_3') }).toEqual({ ran: [], read: ['gave ALICE'] });
    }
  });

  it.each([['an empty id', ''], ['the id of no call', 'mine']])('beside %s, the own id of an earlier call and the second id of a later one that waits: the later one does not run, and neither reads the result', async (_what, id) => {
    expect(await sent(['call_1', 'call_9'], ['fc_2', 'call_1'], late(id, 'call_1'), 'before')).toEqual({ ran: [], read: ['stored', UNCERTAIN] });
  });

  it.each([['an empty id', '', 'call_1'], ['the id of no call', 'mine', 'call_1'], ['nothing, in the place of the call id', 'call_1', null]])('control, beside %s, of a call without an outcome: the call does not run and reads the result once', async (_what, id, second) => {
    expect(await sent(['c0', 'call_9'], ['fc_2', 'call_1'], late(id, second), 'before')).toEqual({ ran: [], read: ['stored', READ] });
  });

  it.each(['while', 'after'] as const)('control, a result under the own id of the call, stored %s it ran: the model reads that result', async (when) => {
    expect(await sent(['c0', 'call_9'], ['fc_2', 'call_1'], late('fc_2', null), when)).toEqual({ ran: ['ALICE'], read: ['stored', READ] });
  });
});

it('a result stored before the step of its call does not count: the approved call runs once and reads its own outcome', async () => {
  const { session, agent, ran, read } = app();
  await session.thread().record([{ type: 'user', content: 'go' }, result('c1', null)]);
  await session.thread().record([step([call('c1', 'ALICE')], [['q1', 'c1']])], 'run_1', HARNESS_RECORDING);
  await recordApproval(session, 'q1', true);
  for (const prompt of ['', 'next']) await agent.send(session, prompt);
  expect({ ran, read: read('c1') }).toEqual({ ran: ['ALICE'], read: ['paid ALICE'] });
});

describe('a stored question about no call of its step', () => {
  const HELD = { ran: [], read: [NOT_CLEAR] };
  const RUNS = { ran: ['ALICE'], read: ['paid ALICE'] };

  it.each([['one', ['zz']], ['two', ['zz', 'yy']], ['two under one id', ['zz', 'zz']]])('%s: the approved call does not run', async (_how, others) => {
    expect(await seen([['c1', null, 'ALICE']], { others })).toEqual(HELD);
  });

  it.each([['one', ['zz']], ['two', ['zz', 'yy']]])('%s, in a row of its own behind the step: the approved call does not run', async (_how, ids) => {
    expect(await seen([['c1', null, 'ALICE']], { rows: [asks(...ids)] })).toEqual(HELD);
  });

  it.each([['an approval', yes('q2')], ['a denial', no('q2')]])('with %s stored for it: the approved call does not run either', async (_what, row) => {
    expect(await seen([['c1', null, 'ALICE']], { others: ['zz'], rows: [row] })).toEqual(HELD);
  });

  it('none: the approved call runs', async () => {
    expect(await seen([['c1', null, 'ALICE']], {})).toEqual(RUNS);
  });

  it('stored before the step: the approved call runs', async () => {
    expect(await seen([['c1', null, 'ALICE']], { before: [step([call('c0', 'CAROL')], []), result('c0', null), asks('zz')] })).toEqual(RUNS);
  });

  describe('that names a call of an earlier step', () => {
    const before = [step([call('c0', 'CAROL')], []), result('c0', null)];

    it('and is open: the approved call does not run', async () => {
      expect(await seen([['c1', null, 'ALICE']], { before, rows: [asks('c0')] })).toEqual(HELD);
    });

    it.each([['an approval', yes('c0')], ['a denial', no('c0')]])('and has %s: the approved call runs', async (_what, row) => {
      expect(await seen([['c1', null, 'ALICE']], { before, rows: [asks('c0'), row] })).toEqual(RUNS);
    });

    it.each<[string, JsonObject[], unknown]>([
      ['open: the approved call does not run', [], HELD], ['approved: the approved call runs', [yes('q2')], RUNS], ['denied: the approved call runs', [no('q2')], RUNS],
    ])('in the newest step itself and %s', async (_what, rows, wanted) => {
      expect(await seen([['c1', null, 'ALICE']], { before, others: ['c0'], rows })).toEqual(wanted);
    });

    it('stored before the newest step: the approved call runs', async () => {
      expect(await seen([['c1', null, 'ALICE']], { before: [...before, asks('c0')] })).toEqual(RUNS);
    });

    it('and is answered only after a message, in a step the application recorded: an approval given then starts nothing', async () => {
      const { session, agent, ran } = app();
      await session.thread().record([{ type: 'user', content: 'go' }, ...before, step([call('c1', 'ALICE'), call('c2', 'BOB')], [['q1', 'c1']]), asks('c0')]);
      await agent.send(session, 'go on');
      await session.thread().record([yes('c0')]);
      await told(recordApproval(session, 'q1', true));
      await agent.send(session, '');
      expect(ran).toEqual([]);
    });

    it('denied before that question was stored, which comes and is answered only after a message, in a step the application recorded: an approval given then starts nothing', async () => {
      const { session, agent, ran } = app();
      await session.thread().record([{ type: 'user', content: 'go' }, ...before, step([call('c1', 'ALICE'), call('c2', 'BOB')], [['q1', 'c1']]), no('c0')]);
      await agent.send(session, 'go on');
      await session.thread().record([asks('c0'), yes('c0')]);
      await told(recordApproval(session, 'q1', true));
      await agent.send(session, '');
      expect(ran).toEqual([]);
    });

    it('and is answered before any message, in a step the application recorded: the call runs once on its own approval', async () => {
      const { session, agent, ran } = app();
      await session.thread().record([{ type: 'user', content: 'go' }, ...before, step([call('c1', 'ALICE')], [['q1', 'c1']]), asks('c0'), yes('c0')]);
      await recordApproval(session, 'q1', true);
      for (const prompt of ['go on', '']) await agent.send(session, prompt);
      expect(ran).toEqual(['ALICE']);
    });

    it('and is answered after two requests to the model that failed, in a step the application recorded: the call runs once on its own approval', async () => {
      const { session, agent, on, ran } = app();
      await session.thread().record([{ type: 'user', content: 'go' }, ...before, step([call('c1', 'ALICE')], [['q1', 'c1']]), asks('c0')]);
      on.failing = 2;
      for (let request = 0; request < 2; request += 1) await expect(agent.send(session, '')).rejects.toThrow('The provider is down.');
      await session.thread().record([yes('c0')]);
      await recordApproval(session, 'q1', true);
      for (let request = 0; request < 2; request += 1) await agent.send(session, '');
      expect(ran).toEqual(['ALICE']);
    });

    it('stored with a step the application records while a call runs: the run stops there, and the call of that step runs on its own approval', async () => {
      const { session, agent, on, ran } = app();
      await session.thread().record([{ type: 'user', content: 'go' }, ...before, step([call('c1', 'ALICE')], [['q1', 'c1']])], 'run_1', HARNESS_RECORDING);
      await recordApproval(session, 'q1', true);
      on.running = async () => await session.thread().record([step([call('c2', 'BOB')], [['q2', 'c2']]), asks('c0')]);
      await expect(agent.send(session, '')).rejects.toMatchObject({ code: 'parked_elsewhere' });
      await session.thread().record([yes('c0')]);
      const late = await told(recordApproval(session, 'q2', true));
      const ranBefore = [...ran];
      for (let request = 0; request < 2; request += 1) await agent.send(session, '');
      expect({ late, ranBefore, ran }).toEqual({ late: 'accepted', ranBefore: ['ALICE'], ran: ['ALICE', 'BOB'] });
    });
  });

  it('holds the call for this turn only: the model asks again, and the new call runs on its own approval', async () => {
    const { session, agent, ran, replies } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, step([call('c1', 'ALICE')], [['q1', 'c1'], ['q2', 'zz']])], 'run_1', HARNESS_RECORDING);
    await recordApproval(session, 'q1', true);
    replies.push([{ id: 'c5', name: 'pay', arguments: { to: 'BOB' } }]);
    const { pendingApprovals } = await agent.send(session, '');
    const ranBefore = [...ran];
    for (const { id } of pendingApprovals) await recordApproval(session, id, true);
    await agent.send(session, '');
    expect({ asked: pendingApprovals.length, ranBefore, ran }).toEqual({ asked: 1, ranBefore: [], ran: ['BOB'] });
  });
});

describe('a step the application recorded', () => {
  const first = step([call('c0', 'CAROL')], [['q0', 'c0']]);
  const both = (name: string): JsonObject => step([call('c1', 'ALICE', name), call('c2', 'BOB')], [['q1', 'c1'], ['q2', 'c2']]);

  it.each<[string, JsonObject[], string, unknown[]]>([
    ['behind another open one, its tool needs nobody now, after a message', [first, step([call('c1', 'ALICE', 'look')], [['q1', 'c1']])], 'go on', [UNCERTAIN]],
    ['with two calls, the tool of the first needs nobody now, after a message', [both('look')], 'go on', [UNCERTAIN, NOT_ASKED]],
    ['with two calls, the tool of the first needs nobody now, after an answer of the model', [both('look')], '', [UNCERTAIN, NOT_ASKED]],
    ['behind another open one, its tool needs a person, after a message', [first, step([call('c1', 'ALICE')], [['q1', 'c1']])], 'go on', [NOT_ASKED]],
  ])('%s: a late approval is refused and starts nothing', async (_what, rows, prompt, texts) => {
    const { session, agent, ran, read } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, ...rows]);
    await agent.send(session, prompt);
    const late = await told(recordApproval(session, 'q1', true));
    await agent.send(session, '');
    expect({ late, ran, read: read('c1', 'c2') }).toEqual({ late: 'approval_not_pending', ran: [], read: texts });
  });

  /** An approved call runs in a turn with `prompt`, and the application records a step with a question while it does. */
  async function recordedMeanwhile(prompt: string) {
    const r = app();
    await r.session.thread().record([{ type: 'user', content: 'go' }, step([call('c1', 'ALICE')], [['q1', 'c1']])], 'run_1', HARNESS_RECORDING);
    await recordApproval(r.session, 'q1', true);
    r.on.running = async () => await r.session.thread().record([step([call('c2', 'BOB')], [['q2', 'c2']])]);
    const turn = await told(r.agent.send(r.session, prompt).then(() => undefined));
    return { ...r, turn, ranBefore: [...r.ran], late: await told(recordApproval(r.session, 'q2', true)) };
  }

  it('while an approved call runs, in a turn without a message: the turn stops there, and the later call runs on its own approval', async () => {
    const { session, agent, turn, ran, ranBefore, late, read } = await recordedMeanwhile('');
    expect({ turn, ranBefore, late }).toEqual({ turn: 'parked_elsewhere', ranBefore: ['ALICE'], late: 'accepted' });
    for (let request = 0; request < 2; request += 1) {
      await agent.send(session, '');
      expect({ ran, read: read('c2') }).toEqual({ ran: ['ALICE', 'BOB'], read: ['paid BOB'] });
    }
  });

  it('while an approved call runs, in a turn with a message: the message replaces it, and a later approval is refused', async () => {
    const { session, agent, turn, ran, late, read } = await recordedMeanwhile('and then tell me');
    expect({ turn, late }).toEqual({ turn: 'accepted', late: 'approval_not_pending' });
    for (let request = 0; request < 2; request += 1) {
      await agent.send(session, '');
      expect({ ran, read: read('c2') }).toEqual({ ran: ['ALICE'], read: [NOT_ASKED] });
    }
  });

  it('the same approval given again after its call ran is accepted and starts nothing', async () => {
    const { session, agent, ran } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, step([call('c1', 'ALICE')], [['q1', 'c1']])]);
    await recordApproval(session, 'q1', true);
    await agent.send(session, '');
    const again = await told(recordApproval(session, 'q1', true));
    await agent.send(session, '');
    expect({ again, ran }).toEqual({ again: 'accepted', ran: ['ALICE'] });
  });

  it('with two calls, both approved before a message: each runs once', async () => {
    const { session, agent, ran, read } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, both('pay')]);
    for (const id of ['q1', 'q2']) await recordApproval(session, id, true);
    await agent.send(session, 'and then tell me');
    await agent.send(session, '');
    expect({ ran, read: read('c1', 'c2') }).toEqual({ ran: ['ALICE', 'BOB'], read: ['paid ALICE', 'paid BOB'] });
  });
});

describe('the outcome of an earlier call, stored behind a step whose call has its id and tool', () => {
  const ANSWERS: [string, boolean | null, string][] = [['approved', true, 'paid DAVE'], ['denied', false, DENIED], ['not answered', null, NOT_ASKED]];
  const gave = (text: string, args: JsonObject): JsonObject => ({ type: 'tool_result', tool_results: [{ tool_call_id: 'c1', tool_name: 'look', args, result: text, tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [] });

  describe.each<[string, JsonObject[], boolean, string]>([
    ['the application stored that call with a result', [gave('FROM THE APP', {})], false, 'FROM THE APP'],
    ['the harness stored that call with its own outcome', [gave('paid CAROL', { to: 'CAROL' })], true, 'paid CAROL'],
    ['that call has no result', [], false, UNCERTAIN],
  ])('%s', (_what, stored, harness, wanted) => {
    it.each(ANSWERS)('another call of the later step is %s: each reads its own', async (_answer, approved, text) => {
      const { session, agent, on, ran, replies, read } = app();
      replies.push([{ id: 'c1', name: 'look', arguments: { to: 'ALICE' } }, { id: 'c2', name: 'pay', arguments: { to: 'BOB' } }]);
      on.running = async () => await session.thread().record([step([call('c1', 'CAROL', 'look'), call('c5', 'DAVE')], [['q5', 'c5']]), ...stored], 'run_2', harness ? HARNESS_RECORDING : undefined);
      await agent.send(session, 'go');
      if (approved !== null) await recordApproval(session, 'q5', approved);
      for (const prompt of ['', 'next']) {
        await agent.send(session, prompt);
        expect({ ran, read: read('c1', 'c5') }).toEqual({ ran: approved === true ? ['ALICE', 'DAVE'] : ['ALICE'], read: ['paid ALICE', wanted, text] });
      }
    });
  });

  it('control, an outcome the harness stored for the step that is answered: the run repeats it', async () => {
    const { session, agent, ran, replies, read } = app();
    replies.push([{ id: 'c1', name: 'look', arguments: { to: 'ALICE' } }, { id: 'c2', name: 'pay', arguments: { to: 'BOB' } }]);
    const { pendingApprovals } = await agent.send(session, 'go');
    await recordApproval(session, pendingApprovals[0]!.id, true);
    await agent.send(session, '');
    const own = (await session.thread().messages()).filter(({ harness, message }) => harness === true && message.type === 'tool_result').at(-1)!;
    expect((own.message.tool_results as JsonObject[]).map((one) => one.result)).toEqual(['paid ALICE', 'paid BOB']);
    for (const prompt of ['next', 'more']) {
      await agent.send(session, prompt);
      expect({ ran, read: read('c1', 'c2') }).toEqual({ ran: ['ALICE', 'BOB'], read: ['paid ALICE', 'paid BOB'] });
    }
  });
});
