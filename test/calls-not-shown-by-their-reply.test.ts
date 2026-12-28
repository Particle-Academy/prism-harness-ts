import { describe, expect, it } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordApproval, type JsonObject, type LlmRequest, type LlmResponse, type RunStep } from '../src/index.js';

// A reply whose content does not show a call as the application's: the call
// does not run and nobody is asked about it, whether its tool needs an approval
// or not. One the content shows runs, or asks. Judged by what ran, by the
// stored questions, and by what the model and the application are told. Offline.

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const NOT_SHOWN = 'Not run: it is not clear that this call to pay is for this application to run. Call the tool again if it is still needed.';
const TEXT: JsonObject = { type: 'text', text: 'hi' };
const FALLBACK: JsonObject = { type: 'fallback' };
const use = (id: string, to: string): JsonObject => ({ type: 'tool_use', id, name: 'pay', input: { to } });

/** A reply that calls pay for each [id, to], with `blocks` as its content. */
const reply = (calls: [string, string][], blocks: JsonObject[] | null): LlmResponse => ({
  text: 'hi', finishReason: 'tool_calls', toolCalls: calls.map(([id, to]) => ({ id, name: 'pay', arguments: { to } })),
  ...(blocks === null ? {} : { additionalContent: { content_blocks: blocks, stop_reason: 'tool_use' } }),
});

function rig(asks: boolean, ...replies: LlmResponse[]) {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('shown');
  const ran: string[] = [];
  const requests: LlmRequest['messages'][] = [];
  const steps: RunStep[] = [];
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(structuredClone(request.messages)); return replies.shift() ?? { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry().register({ name: 'pay', handle: (args) => { ran.push(String(args.to)); return `paid ${String(args.to)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 8, requires_approval: asks ? ['pay'] : [] } } }),
  });
  const turn = async (prompt: string): Promise<void> => { for await (const step of agent.streamSteps(session, prompt)) steps.push(step); };
  /** The approval id and the call id of every stored question. */
  const questions = async (): Promise<[string, string][]> => (await session.thread().messages())
    .flatMap(({ message }) => (message.type === 'assistant' ? message.tool_approval_requests as JsonObject[] : [])).map((one) => [String(one.approval_id), String(one.tool_call_id)]);
  /** What the last request says of each call. */
  const read = (): Record<string, unknown> => Object.fromEntries((requests.at(-1) as unknown as JsonObject[])
    .flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((one) => [String(one.tool_call_id), one.result]));
  const told = () => steps.filter((step) => step.type === 'tool_result');
  return { session, ran, requests, turn, questions, read, told };
}

describe('a call the content of its reply does not show', () => {
  it.each<[string, boolean, [string, string], JsonObject[] | null]>([
    ['needs no approval', false, ['toolu_1', 'ALICE'], [TEXT, FALLBACK, TEXT]],
    ['needs an approval', true, ['toolu_1', 'ALICE'], [TEXT, FALLBACK, TEXT]],
    ['needs an approval, and the content shows another call only', true, ['toolu_1', 'ALICE'], [FALLBACK, use('toolu_9', 'CAROL')]],
    ['needs an approval, and has the id of a tool the provider runs', true, ['srvtoolu_1', 'ALICE'], null],
  ])('it %s: it does not run and nobody is asked, also when the model calls again the same way', async (_what, asks, [id, to], blocks) => {
    const r = rig(asks, reply([[id, to]], blocks), reply([[`${id}b`, to]], blocks));
    await r.turn('go');
    expect({ ran: r.ran, questions: await r.questions(), requests: r.requests.length }).toEqual({ ran: [], questions: [], requests: 3 });
    expect(r.read()).toEqual({ [id]: NOT_SHOWN, [`${id}b`]: NOT_SHOWN });
    expect(r.told()).toMatchObject([id, `${id}b`].map((toolCallId) => ({ toolCallId, ok: false, refused: true, error: { code: 'tool_not_available', message: NOT_SHOWN } })));
  });

  it('beside one it shows, both need an approval: only the shown one is asked about, and only that one runs', async () => {
    const r = rig(true, reply([['toolu_1', 'ALICE'], ['toolu_2', 'BOB']], [FALLBACK, use('toolu_2', 'BOB')]));
    await r.turn('go');
    const questions = await r.questions();
    expect({ ran: r.ran, asked: questions.map(([, call]) => call) }).toEqual({ ran: [], asked: ['toolu_2'] });
    await recordApproval(r.session, questions[0]![0], true);
    for (const prompt of ['', 'next']) {
      await r.turn(prompt);
      expect(r.ran).toEqual(['BOB']);
      expect(r.read()).toEqual({ toolu_1: NOT_SHOWN, toolu_2: 'paid BOB' });
    }
  });
});

describe('a call the content of its reply shows', () => {
  const shown = (): LlmResponse => reply([['toolu_1', 'ALICE']], [TEXT, FALLBACK, TEXT, use('toolu_1', 'ALICE')]);

  it('needs no approval: it runs', async () => {
    const r = rig(false, shown());
    for (const prompt of ['go', 'next']) await r.turn(prompt);
    expect({ ran: r.ran, questions: await r.questions(), read: r.read() }).toEqual({ ran: ['ALICE'], questions: [], read: { toolu_1: 'paid ALICE' } });
  });

  it('needs an approval: it is asked about, and runs after the yes', async () => {
    const r = rig(true, shown());
    await r.turn('go');
    const questions = await r.questions();
    expect({ ran: r.ran, asked: questions.map(([, call]) => call) }).toEqual({ ran: [], asked: ['toolu_1'] });
    await recordApproval(r.session, questions[0]![0], true);
    for (const prompt of ['', 'next']) await r.turn(prompt);
    expect({ ran: r.ran, read: r.read() }).toEqual({ ran: ['ALICE'], read: { toolu_1: 'paid ALICE' } });
  });
});

// The type says an id is text; nothing checks what a client hands back.
describe('a call without an id, or with a number as its id', () => {
  const odd = (id: number | undefined, finishReason: string, placed: boolean): LlmResponse => {
    const own = id === undefined ? {} : { id };
    return { text: 'hi', finishReason, toolCalls: [{ ...own, name: 'pay', arguments: { to: 'ALICE' } }],
      ...(placed ? { additionalContent: { content_blocks: [TEXT, FALLBACK, { type: 'tool_use', ...own, name: 'pay', input: { to: 'ALICE' } }] } } : {}) } as unknown as LlmResponse;
  };
  const CALLS: [string, number | undefined, string, boolean][] = [
    ['no id', undefined, '', false], ['the id 7', 7, '7', false],
    ['no id, shown by its content', undefined, '', true], ['the id 7, shown by its content', 7, '7', true],
  ];

  it.each(CALLS)('%s, needs no approval: it runs', async (_what, id, read, placed) => {
    const r = rig(false, odd(id, 'tool_calls', placed));
    for (const prompt of ['go', 'next']) await r.turn(prompt);
    expect({ ran: r.ran, questions: await r.questions(), read: r.read() }).toEqual({ ran: ['ALICE'], questions: [], read: { [read]: 'paid ALICE' } });
  });

  it.each(CALLS)('%s, needs an approval: it is asked about, and runs after the yes', async (_what, id, read, placed) => {
    const r = rig(true, odd(id, 'tool_calls', placed));
    await r.turn('go');
    const questions = await r.questions();
    expect({ ran: r.ran, questions: questions.length }).toEqual({ ran: [], questions: 1 });
    await recordApproval(r.session, questions[0]![0], true);
    for (const prompt of ['', 'next']) await r.turn(prompt);
    expect({ ran: r.ran, read: r.read() }).toEqual({ ran: ['ALICE'], read: { [read]: 'paid ALICE' } });
  });

  it('no id, in a reply that failed: the run ends with model_step_failed, and the reply and what became of the call are stored', async () => {
    const r = rig(true, odd(undefined, 'error', false));
    await expect(r.turn('go')).rejects.toMatchObject({ code: 'model_step_failed' });
    const rows = (await r.session.thread().messages()).map(({ message }) => message);
    const results = rows.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : []));
    expect({ ran: r.ran, questions: await r.questions(), types: rows.map(({ type }) => type), text: rows[1]?.content, results: results.map(({ result }) => result) })
      .toEqual({ ran: [], questions: [], types: ['user', 'assistant', 'tool_result'], text: 'hi', results: ['Not run: model step failed (error).'] });
  });
});
