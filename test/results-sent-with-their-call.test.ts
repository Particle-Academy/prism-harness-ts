import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  toolResultEntry,
  toolResultRow,
  type JsonObject,
  type JsonValue,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';

// Every request holds each result once, directly after the step whose call it
// is for, and no result without its call: a provider refuses any other. Judged
// at the requests the client receives; the stored rows are read only to show
// that nothing was taken out of them. Offline.

const REPLACED = 'Tool call was not run because a later step replaced it';
const MAY_HAVE_RUN = 'Tool call was interrupted, it may have run';
const APP = 'from the app';

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

/** A step with one call, to `pay` unless it says otherwise, waiting for an answer where it names an approval. */
const step = (id: string, to: string, approval: string | null, name = 'pay', args: JsonObject = { to }): JsonObject => ({
  type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['pay', 'look'],
  tool_calls: [{ id, name, arguments: args, result_id: null, reasoning_id: null, reasoning_summary: null }],
  tool_approval_requests: approval === null ? [] : [{ approval_id: approval, tool_call_id: id, arguments_format: 1 }],
});
const result = (id: string, to: string, text = APP, name = 'pay', args: JsonObject = { to }): JsonObject => toolResultRow([toolResultEntry({ id, name, arguments: args }, text)]);
const user = (content: string): JsonObject => ({ type: 'user', content });

function app(replies: LlmResponse[] = []) {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('placed');
  const requests: LlmRequest[] = [];
  const ran: string[] = [];
  let during: (() => Promise<void>) | null = null;
  const handle = async (args: JsonObject): Promise<string> => { ran.push(String(args.to)); const now = during; during = null; await now?.(); return `paid ${String(args.to)}`; };
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S', tools: ['pay', 'look'], max_steps: 6, requires_approval: ['pay'] } } }),
    tools: new ToolRegistry().register({ name: 'pay', handle }).register({ name: 'look', handle }),
    client: async (request) => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return replies.shift() ?? { text: 'done', finishReason: 'stop' }; },
  });
  return {
    session, ran, requests,
    send: async (prompt = '') => await agent.send(session, prompt),
    /** What the harness itself recorded. */
    waits: async (...rows: JsonObject[]) => { await session.thread().record(rows, null, HARNESS_RECORDING); },
    records: async (...rows: JsonObject[]) => { await session.thread().record(rows); },
    whileItRuns: (act: () => Promise<void>) => { during = act; },
    stored: async (): Promise<unknown[]> => (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : [])).map((entry) => entry.result),
  };
}

/** Every step of the request with the results directly after it, and the results that stand anywhere else. */
function read(request: LlmRequest): { steps: [string[], [unknown, unknown][]][]; alone: unknown[] } {
  const rows = request.messages as JsonObject[];
  const steps: [string[], [unknown, unknown][]][] = [];
  const alone: unknown[] = [];
  rows.forEach((row, at) => {
    if (row.type === 'assistant' && (row.tool_calls as JsonObject[]).length > 0) {
      const next = rows[at + 1];
      steps.push([(row.tool_calls as JsonObject[]).map((call) => String(call.id)), (next?.type === 'tool_result' ? next.tool_results as JsonObject[] : []).map((entry) => [entry.tool_call_id, entry.result])]);
    }
    const before = rows[at - 1];
    if (row.type === 'tool_result' && !(before?.type === 'assistant' && (before.tool_calls as JsonObject[]).length > 0)) alone.push(...(row.tool_results as JsonObject[]).map((entry) => entry.result));
  });
  return { steps, alone };
}

describe('a result the app records after a later step with calls', () => {
  for (const [name, told] of [['once the harness has stored that the call was replaced', true], ['before the harness has stored anything for the call', false]] as const) {
    it(`${name}: it goes out with its own call, once`, async () => {
      const r = app();
      await r.waits(user('go'), step('c1', 'ALICE', 'a1'));
      await r.records(step('c2', 'BOB', null), result('c2', 'BOB', 'BOB is done'));
      if (told) {
        await r.send();
        expect(await r.stored()).toContain(REPLACED);
      }
      await r.records(result('c1', 'ALICE'));
      for (const prompt of ['', 'next']) {
        await r.send(prompt);
        expect(read(r.requests.at(-1)!)).toEqual({ steps: [[['c1'], [['c1', APP]]], [['c2'], [['c2', 'BOB is done']]]], alone: [] });
      }
      expect(r.ran).toEqual([]);
    });
  }

  it('that reuses the id and has no result yet: it counts for the later call, as before', async () => {
    const r = app();
    await r.waits(user('go'), step('c1', 'ALICE', 'a1'), step('c1', 'BOB', 'a2'));
    await r.records(result('c1', 'ALICE'));
    await r.send();
    expect(read(r.requests.at(-1)!)).toEqual({ steps: [[['c1'], [['c1', REPLACED]]], [['c1'], [['c1', APP]]]], alone: [] });
    expect(r.ran).toEqual([]);
  });
});

describe('the result of a call that ran while the app recorded a step with calls', () => {
  for (const later of ['c2', 'c1']) {
    const id = later === 'c1' ? ' under the same id' : '';
    it(`an approved call, and a step${id}: each result goes out with its own call, once`, async () => {
      const r = app();
      await r.waits(user('go'), step('c1', 'ALICE', 'a1'));
      await recordApproval(r.session, 'a1', true);
      r.whileItRuns(async () => { await r.records(step(later, 'BOB', null), result(later, 'BOB', 'BOB is done')); });
      for (const prompt of ['', 'next']) {
        await r.send(prompt);
        expect(read(r.requests.at(-1)!)).toEqual({ steps: [[['c1'], [['c1', 'paid ALICE']]], [[later], [[later, 'BOB is done']]]], alone: [] });
      }
      expect(r.ran).toEqual(['ALICE']);
    });

    it(`a call that needs nobody, and a step${id}: each result goes out with its own call, once`, async () => {
      const r = app([{ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'look', arguments: { to: 'ALICE' } }] }]);
      r.whileItRuns(async () => { await r.records(step(later, 'BOB', null), result(later, 'BOB', 'BOB is done')); });
      for (const prompt of ['go', 'next']) {
        await r.send(prompt);
        expect(read(r.requests.at(-1)!)).toEqual({ steps: [[['c1'], [['c1', 'paid ALICE']]], [[later], [[later, 'BOB is done']]]], alone: [] });
      }
      expect(r.ran).toEqual(['ALICE']);
    });
  }
});

describe('the decision stored beside such a result', () => {
  it('goes out with the step it was made for, not with the step the app recorded meanwhile', async () => {
    const r = app();
    await r.waits(user('go'), step('c1', 'ALICE', 'a1'));
    await recordApproval(r.session, 'a1', true);
    r.whileItRuns(async () => { await r.records(step('c2', 'BOB', null), result('c2', 'BOB', 'BOB is done')); });
    await r.send();
    const rows = r.requests.at(-1)!.messages as JsonObject[];
    const decided = rows.flatMap((row, at) => (row.type === 'assistant' && (row.tool_calls as JsonObject[]).length > 0
      ? [((rows[at + 1]?.tool_approval_responses ?? []) as JsonObject[]).map((one) => [one.approval_id, one.approved])] : []));
    expect(decided).toEqual([[['a1', true]], []]);
    expect(r.ran).toEqual(['ALICE']);
  });
});

describe('a late result for an earlier call, where a later call of another tool has the same id', () => {
  it.each<[string, JsonObject, JsonObject]>([
    ['other arguments', { to: 'PARIS' }, { to: 'ROME' }],
    ['no arguments in either', {}, {}],
  ])('%s: it goes out with the earlier call, and the later call keeps what its tool returned', async (_what, look, pay) => {
    const r = app();
    await r.waits(user('go'), step('call_0', '', null, 'look', look), step('call_0', '', 'a2', 'pay', pay));
    await recordApproval(r.session, 'a2', true);
    await r.send();
    await r.records(result('call_0', '', APP, 'look', look));
    for (const prompt of ['', 'next']) {
      await r.send(prompt);
      expect(read(r.requests.at(-1)!)).toEqual({ steps: [[['call_0'], [['call_0', APP]]], [['call_0'], [['call_0', `paid ${String(pay.to)}`]]]], alone: [] });
    }
    expect(r.ran).toEqual([String(pay.to)]);
  });

  it('the later call still waits: it does not run and is not sent that result', async () => {
    const r = app();
    await r.waits(user('go'), step('call_0', 'PARIS', null, 'look'), step('call_0', 'ROME', 'a2'));
    await r.records(result('call_0', 'PARIS', APP, 'look'));
    await r.send();
    const { steps, alone } = read(r.requests.at(-1)!);
    expect(steps).toEqual([[['call_0'], [['call_0', APP]]], [['call_0'], [['call_0', expect.any(String)]]]]);
    expect(steps[1]![1][0]![1]).not.toBe(APP);
    expect(alone).toEqual([]);
    expect(r.ran).toEqual([]);
  });
});

describe('a result without a call', () => {
  it.each<[string, JsonObject[]]>([
    ['after a step', [user('go'), step('c1', 'ALICE', null), result('c1', 'ALICE', 'ALICE is done'), result('gone', 'EVE')]],
    ['beside a result that has one', [user('go'), step('c1', 'ALICE', null), toolResultRow([toolResultEntry({ id: 'gone', name: 'pay', arguments: {} }, APP), toolResultEntry({ id: 'c1', name: 'pay', arguments: { to: 'ALICE' } }, 'ALICE is done')])]],
    ['before any step', [user('go'), result('gone', 'EVE'), step('c1', 'ALICE', null), result('c1', 'ALICE', 'ALICE is done')]],
  ])('%s: it stays stored and is not sent', async (_where, rows) => {
    const r = app();
    await r.records(...rows);
    await r.send('next');
    expect(read(r.requests.at(-1)!)).toEqual({ steps: [[['c1'], [['c1', 'ALICE is done']]]], alone: [] });
    expect(JSON.stringify(r.requests)).not.toContain(APP);
    expect((await r.stored()).sort()).toEqual(['ALICE is done', APP]);
  });
});

describe('a result the app records with other arguments, or another tool, than the call', () => {
  it.each([
    ['other arguments', result('c1', 'someone else')],
    ['another tool', result('c1', 'ALICE', APP, 'look')],
  ] as const)('%s, for a call a message replaced: the call has one result, that of the app', async (_what, row) => {
    const r = app();
    await r.waits(user('go'), step('c1', 'ALICE', 'a1'));
    await r.records(user('Never mind.'));
    await r.send();
    expect(await r.stored()).toEqual([REPLACED]);
    await r.records(row);
    await r.send();
    expect(read(r.requests.at(-1)!)).toEqual({ steps: [[['c1'], [['c1', APP]]]], alone: [] });
  });

  it('a late one for an earlier call under the same id: the later call keeps the result it has', async () => {
    const r = app();
    await r.waits(user('go'), step('call_0', 'PARIS', 'a1'));
    await recordApproval(r.session, 'a1', true);
    await r.send();
    await r.waits(step('call_0', 'ROME', 'a2'));
    await recordApproval(r.session, 'a2', true);
    await r.send();
    await r.records(result('call_0', 'PARIS', 'late, for PARIS'));
    for (const prompt of ['', 'next']) {
      await r.send(prompt);
      expect(read(r.requests.at(-1)!)).toEqual({ steps: [[['call_0'], [['call_0', 'paid PARIS']]], [['call_0'], [['call_0', 'paid ROME']]]], alone: [] });
    }
    expect(r.ran).toEqual(['PARIS', 'ROME']);
    expect(await r.stored()).toContain('late, for PARIS');
  });
});

describe('a late result where an earlier and a later step have a call with the same id and tool', () => {
  const NONE = 'no arguments', ALICE: JsonObject = { to: 'ALICE' }, BOB: JsonObject = { to: 'BOB' };
  type Rig = ReturnType<typeof app>;
  /** A step with a call c1 to pay that a person is asked about. */
  const asks = (args: JsonValue, approval: string): JsonObject => ({
    ...step('c1', '', approval),
    tool_calls: [{ id: 'c1', name: 'pay', arguments: args, result_id: null, reasoning_id: null, reasoning_summary: null }],
  });
  /** The application's result for c1, in the form of 0.3.0 where it holds no arguments. */
  const late = (args: JsonObject | typeof NONE): JsonObject => (typeof args === 'string' ? { type: 'tool_result', tool_call_id: 'c1', name: 'pay', result: APP } : result('c1', '', APP, 'pay', args));
  const another = [step('c9', 'EVE', null, 'look'), result('c9', 'EVE', 'EVE is done', 'look')];
  /** The later call gets its yes and runs. */
  const laterRuns = async (r: Rig, args: JsonObject = BOB): Promise<void> => {
    await r.waits(asks(args, 'a2'));
    await recordApproval(r.session, 'a2', true);
    await r.send();
  };
  /** What ran, and what the model reads of every call, in two requests from here on. */
  const reads = async (r: Rig): Promise<unknown[]> => {
    const seen: unknown[] = [];
    for (const prompt of ['', 'next']) {
      await r.send(prompt);
      const { steps, alone } = read(r.requests.at(-1)!);
      seen.push({ ran: [...r.ran], texts: steps.map(([, results]) => results.map(([, text]) => text)), alone });
    }
    return seen;
  };
  const twice = (ran: string[], ...texts: string[]): unknown[] => { const one = { ran, texts: texts.map((text) => [text]), alone: [] }; return [one, one]; };

  it.each<[string, JsonValue]>([['has none', {}], ['has some that cannot be read', '{"to":']])('without arguments, and the earlier call %s: the earlier call reads that it may have run, the later one what its tool returned', async (_what, args) => {
    const r = app();
    await r.records(user('go'), asks(args, 'a1'));
    await laterRuns(r);
    await r.records(late(NONE));
    expect(await reads(r)).toEqual(twice(['BOB'], MAY_HAVE_RUN, 'paid BOB'));
  });

  it('with the arguments of the earlier call: it goes out with that call', async () => {
    const r = app();
    await r.records(user('go'), asks(ALICE, 'a1'));
    await laterRuns(r);
    await r.records(late(ALICE));
    expect(await reads(r)).toEqual(twice(['BOB'], APP, 'paid BOB'));
  });

  it('with the arguments of the earlier call, which a person refused: that call reads the refusal', async () => {
    const r = app();
    await r.records(user('go'), asks(ALICE, 'a1'));
    await recordApproval(r.session, 'a1', false, 'NO');
    await laterRuns(r);
    await r.records(late(ALICE));
    expect(await reads(r)).toEqual(twice(['BOB'], 'NO', 'paid BOB'));
  });

  it('with the arguments of an earlier call the application recorded twice: the copy is no call of its own, and the call reads it', async () => {
    const r = app();
    await r.records(user('go'), asks(ALICE, 'a1'), asks(ALICE, 'a3'));
    await laterRuns(r);
    await r.records(late(ALICE));
    expect(await reads(r)).toEqual(twice(['BOB'], APP, 'paid BOB'));
  });

  it('the application recorded a second call with other arguments: its yes is taken, it runs once, and each call reads its own result', async () => {
    const r = app();
    await r.records(user('go'), asks(ALICE, 'a1'), asks({ to: 'CAROL' }, 'a3'));
    await recordApproval(r.session, 'a3', true);
    await r.send();
    await r.records(late(ALICE));
    expect(await reads(r)).toEqual(twice(['CAROL'], APP, 'paid CAROL'));
  });

  it('stored before the later step: the earlier call reads it, also without arguments', async () => {
    const r = app();
    await r.records(user('go'), asks({}, 'a1'), late(NONE));
    await laterRuns(r);
    expect(await reads(r)).toEqual(twice(['BOB'], APP, 'paid BOB'));
  });

  it('behind one more step, and both calls have its arguments: neither reads it', async () => {
    const r = app();
    await r.records(user('go'), asks(ALICE, 'a1'));
    await r.waits(asks(ALICE, 'a2'));
    await r.records(...another, late(ALICE));
    expect(await reads(r)).toEqual(twice([], MAY_HAVE_RUN, REPLACED, 'EVE is done'));
  });

  it.each<[string, JsonObject | typeof NONE]>([['with the arguments of the earlier call', ALICE], ['with the arguments of neither', { to: 'CAROL' }], ['without arguments', NONE]])('behind one more step, %s: the later call does not read it', async (_what, args) => {
    const r = app();
    await r.records(user('go'), asks(ALICE, 'a1'), asks(BOB, 'a2'), ...another, late(args));
    expect(await reads(r)).toEqual(twice([], MAY_HAVE_RUN, MAY_HAVE_RUN, 'EVE is done'));
  });

  it('behind one more step, with the arguments of the later call alone: it goes out with that call', async () => {
    const r = app();
    await r.records(user('go'), asks(ALICE, 'a1'), asks(BOB, 'a2'), ...another, late(BOB));
    expect(await reads(r)).toEqual(twice([], MAY_HAVE_RUN, APP, 'EVE is done'));
  });

  it.each([['directly behind it', []], ['behind steps with other ids', another]])('an id used once, a tool without parameters and a result without arguments, %s: the call reads it', async (_where, between) => {
    const r = app();
    await r.waits(user('go'), step('c1', '', null, 'look', {}));
    await r.records(...between, { ...late(NONE), name: 'look' });
    expect(await reads(r)).toEqual(twice([], APP, ...(between.length > 0 ? ['EVE is done'] : [])));
  });
});
