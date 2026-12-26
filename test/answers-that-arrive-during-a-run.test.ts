import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  ToolRegistry,
  recordApproval,
  recordDecisions,
  type JsonObject,
  type JsonValue,
  type LlmResponse,
  type RunStep,
} from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';

// What the model reads of a call that waits for a person, and when it runs.
// Judged by what ran, the requests the client receives, the stored rows and
// the run steps. Offline.

const MAY_HAVE_RUN = 'Tool call was interrupted, it may have run';
const NO_ANSWER = 'No approval response provided';
const DENIED = 'User denied tool execution';
const UNCLEAR = 'Not run: this call has more than one question, so it is not clear which answer belongs to it.';
const NOT_AN_OBJECT = (tool: string): string => `Not run: the arguments for ${tool} are not a JSON object.`;
const WAYS = ['send', 'stream'] as const;
type Way = typeof WAYS[number];

/** A durable store that does something once, right before the next change of a thread. */
class Durable extends MemorySessionStore {
  before: (() => Promise<void>) | null = null;
  override durability(): 'durable' { return 'durable'; }
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttl?: number, wait?: number): Promise<T> {
    const act = key.endsWith(':thread') ? this.before : null;
    if (act !== null) { this.before = null; await act(); }
    return super.withLock(key, callback, ttl, wait);
  }
}

function app(replies: LlmResponse[] = []) {
  const store = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('answers');
  const ran: JsonValue[] = [];
  const requests: JsonObject[][] = [];
  const steps: RunStep[] = [];
  const hooks: { running?: (to: JsonValue) => Promise<void>; asked?: () => Promise<void> } = {};
  const tools = new ToolRegistry();
  // The mode asks a person about `pay`, and nobody about `look`.
  for (const name of ['pay', 'look']) tools.register({ name, handle: async (args: JsonObject) => { ran.push(args.to ?? null); await hooks.running?.(args.to ?? null); return `${name}: ${String(args.to)}`; } });
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(structuredClone(request.messages) as JsonObject[]); await hooks.asked?.(); return replies.shift() ?? { text: 'done', finishReason: 'stop' }; },
    tools,
    modes: new ModeRegistry({ default: 'all', modes: { all: { system_prompt: 'S', tools: ['pay', 'look'], max_steps: 8, requires_approval: ['pay'] }, less: { system_prompt: 'S', tools: ['look'], max_steps: 8 } } }),
  });
  const turn = async (way: Way, prompt: string, context?: RunContext): Promise<void> => {
    if (way === 'send') { await agent.send(session, prompt, undefined, context); return; }
    for await (const step of agent.streamSteps(session, prompt, undefined, context)) steps.push(step);
  };
  const results = (rows: readonly JsonObject[], id: string): JsonValue[] => rows.flatMap((row) => (row.type === 'tool_result' ? (row.tool_results ?? []) as JsonObject[] : [])).filter((entry) => entry.tool_call_id === id).map((entry) => entry.result!);
  const stored = async (): Promise<JsonObject[]> => (await session.thread().messages()).map((entry) => entry.message);
  return { store, session, agent, ran, requests, steps, hooks, turn, read: (id: string) => results(requests.at(-1) ?? [], id), kept: async (id: string) => results(await stored(), id), stored };
}

type App = ReturnType<typeof app>;
const call = (id: string, to: string, name = 'pay', args: JsonValue = { to }): JsonObject => ({ id, name, arguments: args, result_id: null, reasoning_id: null, reasoning_summary: null });
const step = (calls: JsonObject[], asked: string[] = calls.map((one) => String(one.id))): JsonObject => ({
  type: 'assistant', content: '', tool_calls: calls, additional_content: {}, harness_tool_names: ['pay', 'look'],
  tool_approval_requests: asked.map((id) => ({ approval_id: `q_${id.trim()}`, tool_call_id: id, arguments_format: 1 })),
});
const result = (id: string, name: string, args: JsonObject, text: string): JsonObject => ({ type: 'tool_result', tool_results: [{ tool_call_id: id, tool_name: name, args, result: text, tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [] });
/** Rows of a step the harness recorded. */
const byHarness = async (r: App, ...rows: JsonObject[]): Promise<void> => { await r.session.thread().record([{ type: 'user', content: 'go' }], 'run_1', HARNESS_RECORDING); await r.session.thread().record(rows, 'run_1', HARNESS_RECORDING); };
/** Rows the application recorded. */
const byApp = async (r: App, ...rows: JsonObject[]): Promise<void> => { await r.session.thread().record([{ type: 'user', content: 'go' }, ...rows]); };
const denyWithNothing = (r: App, id: string): Promise<void> => recordDecisions(r.session, [{ approvalId: id, approved: false, reason: '' }]);

describe('a denial whose reason is an empty text reads as one without a reason', () => {
  it('given before the run', async () => {
    const r = app();
    await byHarness(r, step([call('c1', 'A')]));
    await denyWithNothing(r, 'q_c1');
    await r.turn('send', '');
    expect([r.ran, r.read('c1')]).toEqual([[], [DENIED]]);
  });

  it('given with streamDecision()', async () => {
    const r = app();
    await byHarness(r, step([call('c1', 'A')]));
    for await (const one of r.agent.streamDecision(r.session, [{ approvalId: 'q_c1', approved: false, reason: '' }])) r.steps.push(one);
    expect([r.ran, r.read('c1')]).toEqual([[], [DENIED]]);
  });

  it('given while another call of the step runs, after an approval', async () => {
    const r = app();
    await byHarness(r, step([call('c1', 'A'), call('c2', 'B')]));
    await recordDecisions(r.session, ['q_c1', 'q_c2'].map((approvalId) => ({ approvalId, approved: true })));
    r.hooks.running = async () => { await denyWithNothing(r, 'q_c2'); };
    await r.turn('send', '');
    expect([r.ran, r.read('c1'), r.read('c2')]).toEqual([['A'], ['pay: A'], [DENIED]]);
  });

  it('given to a question whose call id has a space more than the call', async () => {
    const r = app();
    await byHarness(r, step([call('c1', 'A')], ['c1 ']));
    await denyWithNothing(r, 'q_c1');
    await r.turn('send', '');
    expect([r.ran, r.read('c1')]).toEqual([[], [DENIED]]);
  });

  it('given to one of two questions about the same call: the model reads that the answers are not clear', async () => {
    const r = app();
    const asked = step([call('c1', 'A')]);
    asked.tool_approval_requests = ['q_1', 'q_2'].map((id) => ({ approval_id: id, tool_call_id: 'c1', arguments_format: 1 }));
    await byHarness(r, asked);
    await recordApproval(r.session, 'q_1', true);
    await denyWithNothing(r, 'q_2');
    await r.turn('send', '');
    expect([r.ran, r.read('c1')]).toEqual([[], [UNCLEAR]]);
  });

  it('given after an approval that an earlier version recorded', async () => {
    const r = app();
    await byHarness(r, step([call('c1', 'A')]));
    await r.session.thread().record([{ type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'q_c1', approved: true, reason: null }] }]);
    await denyWithNothing(r, 'q_c1');
    await r.turn('send', '');
    expect([r.ran, r.read('c1')]).toEqual([[], [DENIED]]);
  });

  it('given for a step the application recorded, which a message then replaces: the model reads the denial', async () => {
    const r = app();
    await byApp(r, step([call('c1', 'A')]));
    await denyWithNothing(r, 'q_c1');
    await r.session.thread().record([{ type: 'user', content: 'something else' }]);
    await r.turn('send', '');
    expect([r.ran, r.read('c1')]).toEqual([[], [DENIED]]);
  });
});

describe('an approved call whose stored arguments are not an object does not run', () => {
  it('in a step the application recorded, for a tool nobody is asked about: the model reads that it may have run', async () => {
    const r = app();
    await byApp(r, step([call('c1', '', 'look', '{"to":')]));
    await recordApproval(r.session, 'q_c1', true);
    await r.turn('send', '');
    expect([r.ran, r.read('c1')]).toEqual([[], [MAY_HAVE_RUN]]);
  });

  it('in a step the application recorded, for a tool a person is asked about: the model reads why', async () => {
    const r = app();
    await byApp(r, step([call('c1', '', 'pay', '{"to":')]));
    await recordApproval(r.session, 'q_c1', true);
    await r.turn('send', '');
    expect([r.ran, r.read('c1')]).toEqual([[], [NOT_AN_OBJECT('pay')]]);
  });

  it('in a step the harness recorded: the model reads why', async () => {
    const r = app();
    await byHarness(r, step([call('c1', '', 'look', '{"to":')]));
    await recordApproval(r.session, 'q_c1', true);
    await r.turn('send', '');
    expect([r.ran, r.read('c1')]).toEqual([[], [NOT_AN_OBJECT('look')]]);
  });
});

describe('a call that was asked about and never answered', () => {
  it.each([
    ['in a step the application recorded, for a tool nobody is asked about now: the model reads that it may have run', false, 'look', MAY_HAVE_RUN],
    ['in a step the application recorded, for a tool a person is asked about: the model reads that nobody answered', false, 'pay', NO_ANSWER],
    ['in a step the harness recorded: the model reads that nobody answered', true, 'look', NO_ANSWER],
  ])('%s', async (_how, harness, tool, text) => {
    const r = app();
    await (harness ? byHarness : byApp)(r, step([call('c1', 'A', tool)]));
    await r.turn('send', '');
    expect([r.ran, r.read('c1')]).toEqual([[], [text]]);
  });
});

describe('two calls wait, one is approved, and the answer to the other arrives during the run', () => {
  const waiting = async (): Promise<App> => {
    const r = app();
    await byHarness(r, step([call('c1', 'A'), call('c2', 'B')]));
    await recordApproval(r.session, 'q_c1', true);
    return r;
  };
  const yes = (r: App): Promise<void> => recordApproval(r.session, 'q_c2', true);
  /** Does it right before the outcomes of the step are written. */
  const beforeTheWrite = (r: App, act: () => Promise<void>): void => { r.hooks.running = async (to) => { if (to === 'A') r.store.before = act; }; };
  const answers = async (r: App): Promise<JsonValue[]> => (await r.stored()).flatMap((row) => (row.tool_approval_responses ?? []) as JsonObject[]).filter((entry) => entry.approval_id === 'q_c2').map((entry) => entry.approved!);

  it.each(WAYS)('%s: an approval while the first call runs: the second call runs, also with a later send', async (way) => {
    const r = await waiting();
    r.hooks.running = async (to) => { if (to === 'A') await yes(r); };
    await r.turn(way, '');
    expect([r.ran, r.read('c1'), r.read('c2')]).toEqual([['A', 'B'], ['pay: A'], ['pay: B']]);
    for (const prompt of ['', 'next']) await r.turn(way, prompt);
    expect([r.ran, r.read('c2')]).toEqual([['A', 'B'], ['pay: B']]);
  });

  it.each(WAYS)('%s: an approval right before the outcomes are written: the second call runs, also with a later send', async (way) => {
    const r = await waiting();
    beforeTheWrite(r, () => yes(r));
    await r.turn(way, '');
    expect([r.ran, r.read('c1'), r.read('c2')]).toEqual([['A', 'B'], ['pay: A'], ['pay: B']]);
    for (const prompt of ['', 'next']) await r.turn(way, prompt);
    expect([r.ran, r.read('c2')]).toEqual([['A', 'B'], ['pay: B']]);
  });

  it.each(WAYS)('%s: an approval after the outcomes are written is refused with an error, and the call does not run', async (way) => {
    const r = await waiting();
    const errors: unknown[] = [];
    r.hooks.asked = async () => { delete r.hooks.asked; await yes(r).then(() => errors.push(null), (error: { code?: unknown }) => errors.push(error.code)); };
    await r.turn(way, '');
    expect(errors).toEqual(['approval_not_pending']);
    await r.turn(way, 'next');
    expect([r.ran, r.read('c2'), await answers(r)]).toEqual([['A'], [NO_ANSWER], []]);
  });

  it.each(WAYS)('%s: a denial after the outcomes are written is refused with an error, and is not recorded', async (way) => {
    const r = await waiting();
    const errors: unknown[] = [];
    r.hooks.asked = async () => { delete r.hooks.asked; await recordApproval(r.session, 'q_c2', false, 'not this one').then(() => errors.push(null), (error: { code?: unknown }) => errors.push(error.code)); };
    await r.turn(way, '');
    expect(errors).toEqual(['approval_not_pending']);
    await r.turn(way, 'next');
    expect([r.ran, r.read('c2'), await answers(r)]).toEqual([['A'], [NO_ANSWER], []]);
  });

  it.each(WAYS)('%s: a denial right before the outcomes are written: the call does not run, and the model reads its reason', async (way) => {
    const r = await waiting();
    beforeTheWrite(r, () => recordApproval(r.session, 'q_c2', false, 'not this one'));
    await r.turn(way, '');
    expect([r.ran, r.read('c1'), r.read('c2')]).toEqual([['A'], ['pay: A'], ['not this one']]);
    await r.turn(way, 'next');
    expect([r.ran, r.read('c2')]).toEqual([['A'], ['not this one']]);
  });

  it.each(WAYS)('%s: an approval and a denial together right before the outcomes are written: the denial counts', async (way) => {
    const r = await waiting();
    beforeTheWrite(r, () => recordDecisions(r.session, [{ approvalId: 'q_c2', approved: true }, { approvalId: 'q_c2', approved: false, reason: 'not this one' }]));
    await r.turn(way, '');
    expect([r.ran, r.read('c2')]).toEqual([['A'], ['not this one']]);
    await r.turn(way, 'next');
    expect([r.ran, r.read('c2')]).toEqual([['A'], ['not this one']]);
  });

  it.each(WAYS)('%s: an approval right before the outcomes are written, in a run that was cancelled: nothing more runs, the approval stays, and a later run starts the call', async (way) => {
    const r = await waiting();
    const context = RunContext.root('root', new RunBudget(6));
    beforeTheWrite(r, async () => { context.ledger.cancel('enough'); await yes(r); });
    await r.turn(way, '', context);
    expect([r.ran, r.requests.length, await r.kept('c1'), await r.kept('c2'), await answers(r)]).toEqual([['A'], 0, ['pay: A'], [], [true]]);
    await r.turn(way, '');
    expect([r.ran, r.read('c2')]).toEqual([['A', 'B'], ['pay: B']]);
    await r.turn(way, 'next');
    expect(r.ran).toEqual(['A', 'B']);
  });

  it.each(WAYS)('%s: an approval right before the outcomes are written, after a switch to a mode without the tool: the call does not run', async (way) => {
    const r = await waiting();
    beforeTheWrite(r, async () => { await r.session.usingMode('less'); await yes(r); });
    await r.turn(way, '');
    expect([r.ran, r.read('c1'), r.read('c2')]).toEqual([['A'], ['pay: A'], ['Not run: pay is not available to this run.']]);
    await r.turn(way, 'next');
    expect(r.ran).toEqual(['A']);
  });

  it.each(WAYS)('%s: the store fails at the start of a third call after the first call ran and the second was approved: the application gets the error, the result of the first call and the approval stay stored, and a later run starts the other two', async (way) => {
    const r = app();
    await byHarness(r, step([call('c1', 'A'), call('c2', 'B'), call('c3', 'C')]));
    for (const id of ['q_c1', 'q_c3']) await recordApproval(r.session, id, true);
    r.hooks.running = async (to) => {
      if (to !== 'A') return;
      await yes(r);
      r.store.before = async () => { throw new Error('store failure'); };
    };
    await expect(r.turn(way, '')).rejects.toThrow('store failure');
    expect([r.ran, r.requests.length, await r.kept('c2'), await answers(r)]).toEqual([['A'], 0, [], [true]]);
    for (const prompt of ['', 'next']) {
      await r.turn(way, prompt);
      expect([r.ran, r.read('c1'), r.read('c2'), r.read('c3')]).toEqual([['A', 'B', 'C'], ['pay: A'], ['pay: B'], ['pay: C']]);
    }
  });

  it('the run steps report one outcome for each call, the one the model reads', async () => {
    const r = await waiting();
    beforeTheWrite(r, () => yes(r));
    await r.turn('stream', '');
    expect(r.steps.flatMap((one) => (one.type === 'tool_result' ? [[one.toolCallId, one.ok ? one.result : one.error.message]] : []))).toEqual([['c1', 'pay: A'], ['c2', 'pay: B']]);
  });
});

describe('an approved call under an id that an earlier step used too', () => {
  it.each([
    ['whose arguments were not an object: it runs on its own arguments', '{"to":'],
    ['with other arguments: it runs on its own arguments', { to: 'EARLIER' }],
  ])('%s', async (_what, earlier) => {
    const r = app();
    await byApp(r, step([call('c1', '', 'pay', earlier)], []), result('c1', 'pay', {}, 'by the application'));
    await r.session.thread().record([step([call('c1', 'A')])], 'run_1', HARNESS_RECORDING);
    await recordApproval(r.session, 'q_c1', true);
    for (const prompt of ['', 'next']) await r.turn('send', prompt);
    expect([r.ran, r.read('c1').at(-1)]).toEqual([['A'], 'pay: A']);
  });
});

describe('a reply that ended at the length limit', () => {
  const reply = (tool: string, last: boolean): LlmResponse => ({
    text: '', finishReason: 'length',
    // What prism gives for the last call of such a reply when no arguments arrived for it.
    toolCalls: [{ id: 'c1', name: tool, arguments: { to: 'A' } }, ...(last ? [{ id: 'c2', name: tool, arguments: ']' as unknown as JsonObject }] : [])],
  });

  it.each([['its complete call', false], ['its complete call, beside a last one without arguments, which does not run', true]])('for a tool nobody is asked about: %s runs', async (_what, last) => {
    const r = app([reply('look', last)]);
    await r.turn('send', 'go');
    expect([r.ran, r.read('c1'), r.read('c2')]).toEqual([['A'], ['look: A'], last ? [NOT_AN_OBJECT('look')] : []]);
    await r.turn('send', 'next');
    expect([r.ran, r.requests.length]).toEqual([['A'], 3]);
  });

  it.each([['its complete call', false], ['only its complete call, not the last one without arguments', true]])('for a tool a person is asked about: %s is asked about, and runs on a yes', async (_what, last) => {
    const r = app([reply('pay', last)]);
    const { pendingApprovals } = await r.agent.send(r.session, 'go');
    expect([r.ran, pendingApprovals.map((one) => one.toolCallId)]).toEqual([[], ['c1']]);
    await recordApproval(r.session, pendingApprovals[0]!.id, true);
    await r.turn('send', '');
    expect([r.ran, r.read('c1'), r.read('c2')]).toEqual([['A'], ['pay: A'], last ? [NOT_AN_OBJECT('pay')] : []]);
    await r.turn('send', 'next');
    expect(r.ran).toEqual(['A']);
  });
});
