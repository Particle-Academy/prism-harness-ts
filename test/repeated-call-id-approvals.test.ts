import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  Plans,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type LlmToolCall,
  type ModeConfig,
  type Session,
} from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';
import { answeringStep, ARGUMENTS_AS_SENT, assistantRow, toolResultEntry, toolResultRow } from '../src/thread-rows.js';
import { storedStep } from './support/stored-step.js';

class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

// G-392: each call in a step is decided by its OWN approval request, never by
// a map keyed by tool call id. A step whose calls (or whose approval requests)
// repeat a tool call id cannot be paired safely, so every gated call in it is
// denied and does not run, whatever was decided. Offline; every store is in
// memory.

const REPEATED = 'Tool call was not run because another call in this step has the same id';
const MAY_HAVE_RUN = 'Tool call was interrupted, it may have run';

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const modes = new ModeRegistry({
  default: 'guarded',
  modes: {
    guarded: { system_prompt: 'Careful.', tools: ['echo', 'free'], max_steps: 6, requires_approval: ['echo'] },
    strict: { system_prompt: 'Careful.', tools: ['echo', 'free'], max_steps: 6, requires_approval: ['echo', 'free'] },
  },
});

interface Rig {
  session: Session;
  agent: AgentRuntime;
  requests: LlmRequest[];
  /** The `n` argument of every echo that ran, in order. */
  ran: number[];
  free: () => number;
}

function rig(calls: LlmToolCall[]): Rig {
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemory() },
    stores: { ephemeral: 'memory', durable: 'durable' },
  });
  const session = harness.for({ type: 'User', id: 1 }).session('repeated');
  const ran: number[] = [];
  let free = 0;
  const tools = new ToolRegistry()
    .register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return 'ok'; } })
    .register({ name: 'free', handle: () => { free += 1; return 'free ok'; } });
  const requests: LlmRequest[] = [];
  const client = async (request: LlmRequest): Promise<LlmResponse> => {
    requests.push(request);

    return requests.length === 1 && calls.length > 0
      ? { text: '', finishReason: 'tool_calls', toolCalls: calls }
      : { text: 'done', finishReason: 'stop' };
  };

  return { session, agent: new AgentRuntime({ client, modes, tools }), requests, ran, free: () => free };
}

const echo = (id: string, n: number): LlmToolCall => ({ id, name: 'echo', arguments: { n } });

async function rows(session: Session): Promise<JsonObject[]> {
  return (await session.thread().messages()).map((entry) => entry.message);
}

/** The result entries of the resolution row: the last tool result row. */
async function resolved(session: Session): Promise<JsonObject[]> {
  const results = (await rows(session)).filter((row) => row.type === 'tool_result' && (row.tool_results as JsonObject[]).length > 0);

  return (results.at(-1)?.tool_results ?? []) as JsonObject[];
}

describe('G-392: a step with a repeated tool call id runs none of its gated calls', () => {
  const orders: [string, boolean, boolean][] = [
    ['deny call 1, approve call 2', false, true],
    ['approve call 1, deny call 2', true, false],
    ['approve both', true, true],
  ];

  for (const [name, first, second] of orders) {
    it(`${name}: neither runs, and each gets its own denial`, async () => {
      const r = rig([]);
      const parked = await storedStep(r.session, [echo('weather', 1), echo('weather', 2)], ['echo', 'free']);
      expect(parked.pendingApprovals).toHaveLength(2);
      const [one, two] = parked.pendingApprovals;
      expect(one!.id).not.toBe(two!.id);

      await recordApproval(r.session, one!.id, first, first ? undefined : 'no');
      await recordApproval(r.session, two!.id, second, second ? undefined : 'no');
      await r.agent.send(r.session, '');

      expect(r.ran).toEqual([]);
      const entries = await resolved(r.session);
      expect(entries.map((entry) => [entry.tool_call_id, (entry.args as JsonObject).n, entry.result])).toEqual([
        ['weather', 1, REPEATED],
        ['weather', 2, REPEATED],
      ]);
    });
  }

  it('no later decision or resume revives a call denied for a repeated id', async () => {
    const r = rig([]);
    const parked = await storedStep(r.session, [echo('weather', 1), echo('weather', 2)], ['echo', 'free']);
    const [one, two] = parked.pendingApprovals;
    await recordApproval(r.session, one!.id, false, 'no');
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([]);

    // The second approval was never answered; answering it now, and resuming
    // again, still runs nothing.
    await expect(recordApproval(r.session, two!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([]);
    const denials = (await rows(r.session)).filter((row) => row.type === 'tool_result')
      .flatMap((row) => row.tool_results as JsonObject[]).filter((entry) => entry.result === REPEATED);
    expect(denials).toHaveLength(2);
  });

  it('empty ids count as repeated', async () => {
    const r = rig([echo('', 1), echo('', 2)]);
    const parked = await r.agent.send(r.session, 'go');
    for (const approval of parked.pendingApprovals) await recordApproval(r.session, approval.id, true);
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([]);
    expect((await resolved(r.session)).map((entry) => entry.result)).toEqual([REPEATED, REPEATED]);
  });

  it('an ungated call sharing the id ran when the step was taken and does not run again; the gated calls do not run', async () => {
    const r = rig([]);
    const parked = await storedStep(r.session, [{ id: 'dup', name: 'free', arguments: {} }, echo('dup', 1), echo('dup', 2)], ['echo', 'free'], { free: 'free ok' });
    expect(parked.pendingApprovals).toHaveLength(2);
    for (const approval of parked.pendingApprovals) await recordApproval(r.session, approval.id, true);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([]);
    expect(r.free()).toBe(0);
    const denials = (await rows(r.session)).filter((row) => row.type === 'tool_result')
      .flatMap((row) => row.tool_results as JsonObject[]).filter((entry) => entry.result === REPEATED);
    expect(denials.map((entry) => (entry.args as JsonObject).n)).toEqual([1, 2]);
  });

  it('two approval requests for one call stop that call, and nothing is stored for it in a step an application recorded (rows as stored)', async () => {
    const r = rig([]);
    // A step whose two requests both name the first call, as a row written by
    // another writer could hold it.
    await r.session.thread().record([
      { type: 'user', content: 'go' },
      {
        ...assistantRow('', [echo('c1', 1), echo('c2', 2)], {}, [
          { approval_id: 'apr_1', tool_call_id: 'c1', arguments_format: ARGUMENTS_AS_SENT },
          { approval_id: 'apr_2', tool_call_id: 'c1', arguments_format: ARGUMENTS_AS_SENT },
        ]),
        harness_tool_names: ['echo', 'free'],
      },
    ]);

    await recordApproval(r.session, 'apr_1', true);
    await recordApproval(r.session, 'apr_2', true);
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([]);
    expect((await resolved(r.session)).map((entry) => [entry.tool_call_id, entry.result])).toEqual([['c2', 'No approval response provided']]);
    const sent = r.requests.at(-1)!.messages as unknown as JsonObject[];
    const answers = sent[sent.findIndex((row) => row.type === 'assistant') + 1]!.tool_results as JsonObject[];
    expect(answers).toHaveLength(2);
    expect(Object.fromEntries(answers.map((entry) => [entry.tool_call_id, entry.result]))).toEqual({ c1: MAY_HAVE_RUN, c2: 'No approval response provided' });
  });
});

describe('G-392 control: unique ids are decided per call, by their own approval', () => {
  it('deny call 1, approve call 2: only call 2 runs, and call 1 carries the denial', async () => {
    const r = rig([echo('c1', 1), echo('c2', 2)]);
    const [one, two] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    await recordApproval(r.session, one!.id, false, 'no');
    await recordApproval(r.session, two!.id, true);
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([2]);
    expect((await resolved(r.session)).map((entry) => [entry.tool_call_id, entry.result])).toEqual([['c1', 'no'], ['c2', 'ok']]);
  });

  it('approve call 1, deny call 2: only call 1 runs', async () => {
    const r = rig([echo('c1', 1), echo('c2', 2)]);
    const [one, two] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    await recordApproval(r.session, one!.id, true);
    await recordApproval(r.session, two!.id, false, 'no');
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([1]);
    expect((await resolved(r.session)).map((entry) => [entry.tool_call_id, entry.result])).toEqual([['c1', 'ok'], ['c2', 'no']]);
  });
});

// Chat Completions and Mistral are sent a result with its call id and its text
// alone. Where two calls of a step share an id, only the order says which call
// a result is of: it is the order of the calls.
describe('the results of a step whose calls share an id go out in the order of its calls', () => {
  const free = (id: string): LlmToolCall => ({ id, name: 'free', arguments: {} });
  const ORDERS: [string, (id: string) => LlmToolCall[]][] = [
    ['the refused call first', (id) => [echo(id, 1), free(id)]],
    ['the call that ran first', (id) => [free(id), echo(id, 1)]],
    ['the call that ran between two refused ones', (id) => [echo(id, 1), free(id), echo(id, 2)]],
  ];
  /** One result as each format is sent it (the maps of prism 0.13.2, which this package does not depend on). */
  const FORMATS = {
    'Chat Completions': (id: unknown, content: unknown): string => JSON.stringify({ role: 'tool', tool_call_id: id, content }),
    Mistral: (id: unknown, content: unknown): string => JSON.stringify({ role: 'tool', content, tool_call_id: id }),
  };
  /** What the last request holds directly after its first step. */
  const sent = (r: Rig): JsonObject => {
    const messages = r.requests.at(-1)!.messages as unknown as JsonObject[];
    return messages[messages.findIndex((row) => row.type === 'assistant') + 1]!;
  };
  const inOrder = (r: Rig, calls: LlmToolCall[]): void => {
    const results = sent(r).tool_results as JsonObject[];
    for (const format of Object.values(FORMATS)) {
      expect(results.map((one) => format(one.tool_call_id, one.result)))
        .toEqual(calls.map(({ id, name }) => format(id, name === 'free' ? 'free ok' : REPEATED)));
    }
  };

  it.each(ORDERS)('one id, in a step stored before, %s', async (_order, of) => {
    const calls = of('dup');
    const r = rig([]);
    const { pendingApprovals } = await storedStep(r.session, calls, ['echo', 'free'], { free: 'free ok' });
    for (const { id } of pendingApprovals) await recordApproval(r.session, id, false, 'no');
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      inOrder(r, calls);
    }
    expect((await resolved(r.session)).map((entry) => entry.tool_name)).toEqual(['free', ...calls.filter(({ name }) => name !== 'free').map(({ name }) => name)]);
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it.each(ORDERS)('one id, where the outcomes were stored in another order too, %s', async (_order, of) => {
    const calls = of('dup');
    const r = rig([]);
    const { pendingApprovals } = await storedStep(r.session, calls, ['echo', 'free'], { free: 'free ok' });
    const step = (await r.session.thread().messages()).find(({ message }) => message.type === 'assistant')!;
    const entries = [...calls].sort((a, b) => b.name.localeCompare(a.name)).map((call) => toolResultEntry(call, call.name === 'free' ? 'free ok' : REPEATED));
    const noes = pendingApprovals.map(({ id }) => ({ approval_id: id, approved: false, reason: 'no' }));
    await r.session.thread().record([answeringStep(toolResultRow(entries, noes), step.position)], 'an earlier run', HARNESS_RECORDING);
    await r.agent.send(r.session, 'next');
    inOrder(r, calls);
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it.each(ORDERS)('no id, in a new reply, %s', async (_order, of) => {
    const calls = of('');
    const r = rig(calls);
    for (const { id } of (await r.agent.send(r.session, 'go')).pendingApprovals) await recordApproval(r.session, id, false, 'no');
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      inOrder(r, calls);
    }
    expect([r.ran, r.free()]).toEqual([[], 1]);
  });

  type Entry = ReturnType<typeof toolResultEntry>;
  const given = (call: LlmToolCall, args: JsonObject, result: string): Entry => toolResultEntry({ ...call, arguments: args }, result);
  /** The step goes out with exactly these entries, whole and in this order: none more, none less, none changed. */
  const goesOut = (r: Rig, entries: Entry[]): void => {
    expect(sent(r).tool_results).toEqual(entries);
    for (const format of Object.values(FORMATS)) {
      expect((sent(r).tool_results as JsonObject[]).map((one) => format(one.tool_call_id, one.result))).toEqual(entries.map((one) => format(one.tool_call_id, one.result)));
    }
  };
  /** A step of version 0.11.3 with the results as given, those of the application (`before`) first, and a no to each echo. That version stored the arguments a tool had changed. Not `marked`: as 0.11.2 stored it. */
  const older = async (r: Rig, calls: LlmToolCall[], results: Entry[], before: Entry[] = [], marked = true): Promise<void> => {
    const origin: typeof HARNESS_RECORDING | undefined = marked ? HARNESS_RECORDING : undefined;
    const asked = calls.filter(({ name }) => name === 'echo').map(({ id }, at) => ({ approval_id: `apr_old_${at + 1}`, tool_call_id: id, arguments_format: ARGUMENTS_AS_SENT }) as const);
    const row = { ...assistantRow('', calls, {}, asked), harness_tool_names: ['echo', 'free'] } as unknown as JsonObject;
    await r.session.thread().record([{ type: 'user', content: 'go' }], 'an earlier run', origin);
    const [step] = await r.session.thread().record([row], 'an earlier run', origin);
    if (before.length > 0) await r.session.thread().record([toolResultRow(before)]);
    await r.session.thread().record([marked ? answeringStep(toolResultRow(results), step!.position) : toolResultRow(results)], 'an earlier run', origin);
    for (const { approval_id } of asked) await recordApproval(r.session, approval_id, false, 'no');
  };

  it("one result and one call left under the id: the application's result with other arguments is read at its call", async () => {
    const r = rig([]);
    await storedStep(r.session, [echo('dup', 1), free('dup')], ['echo', 'free'], { free: 'free ok' });
    await r.session.thread().record([toolResultRow([given(echo('dup', 1), { n: 9 }, 'from the app')])]);
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      goesOut(r, [given(echo('dup', 1), { n: 9 }, 'from the app'), given(free('dup'), {}, 'free ok')]);
    }
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it('one result and one call left under the id: a result 0.11.3 stored with the arguments its tool had changed is read at its call', async () => {
    const r = rig([]);
    await older(r, [echo('dup', 1), free('dup')], [given(free('dup'), { seen: true }, 'free ok')]);
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      goesOut(r, [given(echo('dup', 1), { n: 1 }, REPEATED), given(free('dup'), { seen: true }, 'free ok')]);
    }
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it('two results left for one call: the first is read at it, the other behind all the calls', async () => {
    const r = rig([]);
    await storedStep(r.session, [echo('dup', 1), free('dup')], ['echo', 'free'], { free: 'free ok' });
    await r.session.thread().record([toolResultRow([given(echo('dup', 1), { n: 8 }, 'app 1'), given(echo('dup', 1), { n: 9 }, 'app 2')])]);
    await r.agent.send(r.session, 'next');
    goesOut(r, [given(echo('dup', 1), { n: 8 }, 'app 1'), given(free('dup'), {}, 'free ok'), given(echo('dup', 1), { n: 9 }, 'app 2')]);
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  const [refused, first, second] = [echo('dup', 1), { ...free('dup'), arguments: { a: 1 } }, { ...free('dup'), arguments: { a: 2 } }] as const;
  const refusal = given(refused, { n: 1 }, REPEATED);
  /** The refusal as it is stored: that the call did not run, and the question it was refused under. No model reads either. */
  const notRun = (entry: Entry): unknown => ({ ...entry, not_run: 'repeated_call_id', approval_id: 'apr_old_1' });
  const THREE: [string, LlmToolCall[]][] = [
    ['the refused call first', [refused, first, second]],
    ['the refused call between them', [first, refused, second]],
    ['the refused call last', [first, second, refused]],
  ];
  const CHANGED: [string, JsonObject, JsonObject][] = [
    ['both of them', { seen: 1 }, { seen: 2 }],
    ['the first of them', { seen: 1 }, { a: 2 }],
    ['the second of them', { a: 1 }, { seen: 2 }],
  ];
  it.each(THREE.flatMap(([order, calls]) => CHANGED.map(([which, one, other]) => [order, which, calls, one, other] as const)))('two calls of one tool ran under the id, %s, 0.11.3 stored changed arguments for %s: no output is read at the refused call', async (_order, _which, calls, one, other) => {
    const r = rig([]);
    const [gave1, gave2] = [given(first, one, 'free 1'), given(second, other, 'free 2')];
    const entries = calls.map((call) => (call === refused ? refusal : call === first ? gave1 : gave2));
    await older(r, calls, [gave1, gave2]);
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      goesOut(r, entries);
    }
    expect(await resolved(r.session)).toEqual([gave1, gave2, notRun(refusal)]);
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it.each(THREE.flatMap(([order, calls]) => ['free', 'another'].map((tool) => [order, tool, calls] as const)))("%s, and one more result of the application, for the tool '%s', with arguments of no call: it goes out behind all the calls", async (_order, tool, calls) => {
    const r = rig([]);
    const [gave1, gave2, more] = [given(first, { a: 1 }, 'free 1'), given(second, { a: 2 }, 'free 2'), given({ ...free('dup'), name: tool }, { n: 9 }, 'one more')];
    await older(r, calls, [gave1, gave2]);
    await r.agent.send(r.session, '');
    await r.session.thread().record([toolResultRow([more])]);
    await r.agent.send(r.session, 'next');
    goesOut(r, [...calls.map((call) => (call === refused ? refusal : call === first ? gave1 : gave2)), more]);
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  const UNAUTHORIZED = 'Not run: this call to free is not authorized.';
  it.each<[string, JsonObject, string, JsonObject, string]>([
    ['the first ran, with the arguments of the second in the end, and a policy refused the second', { a: 2 }, 'free 1', { a: 2 }, UNAUTHORIZED],
    ['a policy refused the first, and the second ran, with the arguments of the first in the end', { a: 1 }, UNAUTHORIZED, { a: 1 }, 'free 2'],
    ['both ran, the first with the arguments of the second in the end', { a: 2 }, 'free 1', { a: 2 }, 'free 2'],
    ['both ran, the second with the arguments of the first in the end', { a: 1 }, 'free 1', { a: 1 }, 'free 2'],
    ['both ran, the first with the arguments of the second in the end, the second with those of no call', { a: 2 }, 'free 1', { a: 3 }, 'free 2'],
    ['both ran, the first with the arguments of no call in the end, the second with those of the first', { a: 3 }, 'free 1', { a: 1 }, 'free 2'],
  ])('two calls of one tool under the id in an older step, %s: each result is read at its own call', async (_which, one, text, other, otherText) => {
    const r = rig([]);
    const [gave1, gave2] = [given(first, one, text), given(second, other, otherText)];
    await older(r, [first, refused, second], [gave1, gave2]);
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      goesOut(r, [gave1, refusal, gave2]);
    }
    expect(await resolved(r.session)).toEqual([gave1, gave2, notRun(refusal)]);
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it("a result of the application with arguments of no call, stored before the output of that tool: the two are read in the order they were stored", async () => {
    const r = rig([]);
    const [app, gave] = [given(first, { n: 9 }, 'from the app'), given(first, { a: 1 }, 'free 1')];
    await older(r, [first, refused, second], [gave], [app]);
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      goesOut(r, [app, refusal, gave]);
    }
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it.each<[string, JsonObject, string, JsonObject, string]>([
    ['the first ran, with the arguments of the second in the end, and a policy refused the second', { a: 2 }, 'free 1', { a: 2 }, UNAUTHORIZED],
    ['a policy refused the first, and the second ran, with the arguments of the first in the end', { a: 1 }, UNAUTHORIZED, { a: 1 }, 'free 2'],
  ])('two calls of one tool under the id in a step of 0.11.2, whose rows have no mark of the harness, %s: each result is read at its own call', async (_which, one, text, other, otherText) => {
    const r = rig([]);
    const [gave1, gave2] = [given(first, one, text), given(second, other, otherText)];
    await older(r, [first, refused, second], [gave1, gave2], [], false);
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      goesOut(r, [gave1, refusal, gave2]);
    }
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it('0.11.3 has answered the step too, and stored the earlier results again before the refusal: each result is read at its own call', async () => {
    const r = rig([]);
    const [gave1, gave2] = [given(first, { a: 2 }, 'free 1'), given(second, { a: 2 }, 'free 2')];
    await older(r, [refused, first, second], [gave1, gave2]);
    const step = (await r.session.thread().messages()).find(({ message }) => message.type === 'assistant')!;
    const no = { approval_id: 'apr_old_1', approved: false, reason: 'no' };
    await r.session.thread().record([answeringStep(toolResultRow([gave1, gave2, refusal], [no]), step.position)], 'an earlier run', HARNESS_RECORDING);
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      goesOut(r, [refusal, gave1, gave2]);
    }
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it('the mode asks about the free calls too since they ran: each output is read at its own call, and the text that is one too many behind all the calls', async () => {
    const r = rig([]);
    const calls = [1, 2, 1].map((a) => ({ ...free('dup'), arguments: { a } }));
    const gave = [2, 2, 1].map((a, at) => given(free('dup'), { a }, `free ${at + 1}`));
    const extra = given(free('dup'), { a: 1 }, REPEATED);
    await older(r, [...calls, refused], gave);
    await r.session.usingMode('strict');
    await r.agent.send(r.session, '');
    goesOut(r, [...gave, refusal, extra]);
    expect(await resolved(r.session)).toEqual([...gave, notRun(extra), notRun(refusal)]);
    await r.agent.send(r.session, 'next');
    goesOut(r, [...gave, refusal, extra]);
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it('a call with an id of its own beside two that share one: the three results are read in the order of the calls', async () => {
    const r = rig([]);
    const [own, shared] = [given(free('c3'), {}, 'free 1'), given(free('dup'), {}, 'free 2')];
    await older(r, [refused, free('c3'), free('dup')], [own, shared]);
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      goesOut(r, [refusal, own, shared]);
    }
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  const interrupted = (call: LlmToolCall): Entry => toolResultEntry(call, MAY_HAVE_RUN);
  const ran = given(free('dup'), {}, 'free ok');
  it.each<[string, LlmToolCall[], Entry[]]>([
    ['the call without a result first', [refused, free('dup')], [interrupted(refused), ran]],
    ['two equal calls and one result, another call before them', [refused, free('dup'), free('dup')], [interrupted(refused), ran, interrupted(free('dup'))]],
    ['two equal calls and one result, another call between them', [free('dup'), refused, free('dup')], [ran, interrupted(refused), interrupted(free('dup'))]],
  ])("a step of the application that a message replaced, one id, one result, %s: the text made for a call without a result is read at that call", async (_which, calls, entries) => {
    const r = rig([]);
    await r.session.thread().record([{ type: 'user', content: 'go' }, assistantRow('', calls)]);
    await r.session.thread().record([toolResultRow([ran])]);
    await r.session.thread().record([{ type: 'user', content: 'next' }]);
    await r.agent.send(r.session, '');
    goesOut(r, entries);
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  const REPLACED = 'Tool call was not run because a later step replaced it';
  it.each<[string, LlmToolCall[]]>([
    ['the call that ran first', [free('dup'), refused]],
    ['the call that waited first', [refused, free('dup')]],
  ])('a message replaced a waiting step before any answer, one id, %s: each result is read at its own call', async (_order, calls) => {
    const r = rig([]);
    await storedStep(r.session, calls, ['echo', 'free'], { free: 'free ok' });
    await r.session.thread().record([{ type: 'user', content: 'next' }]);
    await r.agent.send(r.session, '');
    goesOut(r, calls.map((call) => (call === refused ? given(refused, { n: 1 }, REPLACED) : ran)));
    expect([r.ran, r.free()]).toEqual([[], 0]);
  });

  it('control: with an id for each call, the bytes stay as they were, in the order the results were stored', async () => {
    const r = rig([echo('c1', 1), free('c2')]);
    const [asked] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    await recordApproval(r.session, asked!.id, false, 'no');
    await r.agent.send(r.session, '');
    const bytes = '{"type":"tool_result","tool_results":['
      + '{"tool_call_id":"c2","tool_name":"free","args":{},"result":"free ok","tool_call_result_id":null,"artifacts":[]},'
      + '{"tool_call_id":"c1","tool_name":"echo","args":{"n":1},"result":"no","tool_call_result_id":null,"artifacts":[]}],'
      + `"tool_approval_responses":[{"approval_id":"${asked!.id}","approved":false,"reason":"no"}]`;
    expect(JSON.stringify(sent(r))).toBe(`${bytes}}`);
    expect(JSON.stringify((await rows(r.session)).filter((row) => row.type === 'tool_result').at(-1))).toBe(`${bytes},"harness_answers_step":{"position":2}}`);
    expect([r.ran, r.free()]).toEqual([[], 1]);
  });
});

// ---------------------------------------------------------------------------
// The start path, and the plan: a runner start that ends a parked child's
// calls marks each with its OWN approval.
// ---------------------------------------------------------------------------

class StartRig {
  readonly queue: LlmResponse[] = [];
  readonly durable = new DurableMemory();
  readonly ephemeral = new MemorySessionStore();
  readonly ran: number[] = [];
  readonly events = new HarnessEvents();
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;
  readonly modes: ModeRegistry;

  constructor(private readonly id: (index: number) => string) {
    this.modes = new ModeRegistry({
      default: 'lead',
      modes: {
        lead: { system_prompt: 'Lead.', tools: ['echo'], max_steps: 8, requires_approval: ['echo'], subagents: { a: { mode: 'work', max_steps: 8 } } } as ModeConfig,
        work: { system_prompt: 'Work.', tools: ['echo'], max_steps: 8, requires_approval: ['echo'], plans: true } as ModeConfig,
      },
    });
    const registry = new ToolRegistry().register({ name: 'echo', handle: (args: JsonObject) => { this.ran.push(Number(args.n)); return 'ok'; } });
    this.runtime = new AgentRuntime({
      modes: this.modes, tools: registry, events: this.events,
      client: async () => this.queue.shift() ?? { text: 'Done.', finishReason: 'stop' },
    });
    const durable = this.durable, ephemeral = this.ephemeral;
    this.harness = new PrismHarness({
      drivers: { ephemeral: () => ephemeral, durable: () => durable },
      stores: { ephemeral: 'ephemeral', durable: 'durable' },
      runtime: this.runtime,
      plans: new Plans({ modes: this.modes, config: { enabled: true }, events: this.events }),
    });
  }

  session(): Session {
    return this.harness.for({ type: 'User', id: 1 }).session('chat');
  }

  child(): Session {
    return this.harness.for({ type: 'User', id: 1 }).session('chat::sub::a');
  }

  calls(calls: [string, JsonObject][]): void {
    this.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: calls.map(([name, args], index) => ({ id: this.id(index), name, arguments: args })) });
  }

  async run(task: string): Promise<{ outcome: string }> {
    return new SubagentRunner(this.harness, this.runtime).run(this.modes.resolve('lead').subagents.a!, this.session(), RunContext.root('root', new RunBudget(8)), 'root', task);
  }

  async rows(): Promise<JsonObject[]> {
    return (await this.child().thread().messages()).map((entry) => entry.message);
  }

  async step(): Promise<Record<string, any>> {
    return (((await (await this.child().plan()).current())?.toJSON() ?? {}) as Record<string, any>).steps[0];
  }

  /** A child plan step held on two gated echo calls; both approved. Their approval ids. */
  async heldOnTwo(): Promise<string[]> {
    await this.session().usingMode('lead');
    this.calls([['plan_draft', { goal: 'Do the work', steps: [{ title: 'Step 1', instruction: 'Echo twice.', owner: 'agent' }] }]]);
    await this.run('Plan it');
    const draft = (await this.rows()).flatMap((row) => (row.tool_approval_requests ?? []) as JsonObject[]).pop()!;
    await recordApproval(this.child(), draft.approval_id as string, true);
    this.queue.push({ text: 'Plan approved.', finishReason: 'stop' });
    await this.runtime.send(this.child(), '');
    this.calls([['echo', { n: 1 }], ['echo', { n: 2 }]]);
    await (await this.child().plan()).advance();
    const step = await this.step();
    expect(step.state).toBe('held');
    const ids = step.approvalIds as string[];
    expect(ids).toHaveLength(2);
    for (const id of ids) await recordApproval(this.child(), id, true);

    return ids;
  }

  /** Nobody can act on the child any more, so a re-delegation ends its calls. */
  async endByStart(): Promise<void> {
    const key = `${this.child().key()}:durable`;
    await this.durable.put(key, { ...((await this.durable.get(key)) ?? {}), child_depth: 1_000 });
    this.queue.length = 0;
    this.queue.push({ text: 'Child done.', finishReason: 'stop' });
    expect((await this.run('New task')).outcome).toBe('completed');
  }
}

describe('G-392: ended entries carry their own approval id', () => {
  it('two calls without an id in a step a start ends: each ended entry names its own approval', async () => {
    const r = new StartRig(() => '');
    const ids = await r.heldOnTwo();
    await r.endByStart();

    expect(r.ran).toEqual([]);
    // The row-level mark (G-387 round 12, the reference's shape): each call's own approval, in call order.
    const ended = (await r.rows()).filter((row) => row.type === 'tool_result' && Object.hasOwn(row, 'harness_ended_by_start'))
      .flatMap((row) => (row.harness_ended_by_start as { approval_ids: string[] }).approval_ids);
    expect(ended).toEqual(ids);
    const step = await r.step();
    // Both decisions were recorded as given; the step never counted them
    // approved, before the start or after it.
    for (const id of ids) expect(step.approvedIds).not.toContain(id);
    expect(storedDecisionsOf(await r.rows(), ids)).toEqual(ids.map(() => [true, null]));
  });

  it('unique ids in a step a start ends: each ended entry names its own approval (control)', async () => {
    const r = new StartRig((index) => `call_${index + 1}`);
    const ids = await r.heldOnTwo();
    await r.endByStart();

    expect(r.ran).toEqual([]);
    // The row-level mark (G-387 round 12, the reference's shape): each call's own approval, in call order.
    const ended = (await r.rows()).filter((row) => row.type === 'tool_result' && Object.hasOwn(row, 'harness_ended_by_start'))
      .flatMap((row) => (row.harness_ended_by_start as { approval_ids: string[] }).approval_ids);
    expect(ended).toEqual(ids);
  });

  it('a plan step held on two calls without an id, both approved and resumed: nothing runs, and the plan never reads them as approved work', async () => {
    const r = new StartRig(() => '');
    const ids = await r.heldOnTwo();
    await r.runtime.send(r.child(), '');

    expect(r.ran).toEqual([]);
    const step = await r.step();
    for (const id of ids) expect(step.approvedIds).not.toContain(id);
  });
});

/** The first stored decision for each id, as [approved, reason]. */
function storedDecisionsOf(rows: JsonObject[], ids: string[]): [unknown, unknown][] {
  const answers = rows.filter((row) => row.type === 'tool_result').flatMap((row) => (row.tool_approval_responses ?? []) as JsonObject[]);
  return ids.map((id) => { const answer = answers.find((entry) => entry.approval_id === id); return [answer?.approved, answer?.reason]; });
}
