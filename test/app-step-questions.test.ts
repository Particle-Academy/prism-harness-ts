import { describe, expect, it } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordApproval, type JsonObject, type LlmRequest } from '../src/index.js';

// A step the application recorded, with a call of which it is not clear which
// question asks about it. The application may have run it, so no result is
// stored for it: every request is made with its answer, until the application
// records a result. Judged at what ran, what is stored and what the model is
// sent. Offline.

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const MAY_HAVE_RUN = 'Tool call was interrupted, it may have run';
const LATER_STEP = 'a later step replaced it';
const REASON = 'NOT THIS ONE';
const DONE = 'paid by the application';

const call = (id: string, name: string, args: JsonObject): JsonObject => ({ id, name, arguments: args, result_id: null, reasoning_id: null, reasoning_summary: null });
const result = (id: string, name: string, args: JsonObject, text: string): JsonObject => ({ type: 'tool_result', tool_results: [{ tool_call_id: id, tool_name: name, args, result: text, tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [] });
const step = (calls: JsonObject[], questions: string[]): JsonObject => ({ type: 'assistant', content: '', tool_calls: calls, additional_content: {}, tool_approval_requests: questions.map((id, at) => ({ approval_id: `order-${at + 1}`, tool_call_id: id, arguments_format: 1 })), harness_tool_names: ['pay'] });
const list = (row: JsonObject | undefined, key: string): JsonObject[] => (Array.isArray(row?.[key]) ? row[key] as JsonObject[] : []);

/** A chat whose application recorded one call `c1` with `questions`, the last of them answered with a no and any before it with a yes. */
async function chat(asks: boolean, questions: string[], reason: string | null) {
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const durable = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('app-step');
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry().register({ name: 'pay', handle: (args) => { ran.push(String(args.to)); return 'paid'; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 8, requires_approval: asks ? ['pay'] : [] } } }),
  });
  await session.thread().record([{ type: 'user', content: 'go' }, step([call('c1', 'pay', { to: 'ALICE' })], questions)]);
  for (const at of questions.keys()) {
    const last = at === questions.length - 1;
    await recordApproval(session, `order-${at + 1}`, !last, last ? reason : null);
  }
  const rows = async (): Promise<JsonObject[]> => (await session.thread().messages()).map(({ message }) => message);
  return {
    ran,
    record: async (...more: JsonObject[]) => { await session.thread().record(more); },
    send: async (prompt: string) => await agent.send(session, prompt),
    /** What each request says of `c1`, directly after its step. */
    told: () => requests.map(({ messages }) => {
      const sent = messages as unknown as JsonObject[];
      const at = sent.findIndex((row) => list(row, 'tool_calls').some(({ id }) => id === 'c1'));
      return list(sent[at + 1], 'tool_results').filter((one) => one.tool_call_id === 'c1').map((one) => one.result);
    }),
    /** Every result stored for `c1`. */
    results: async () => (await rows()).flatMap((row) => list(row, 'tool_results')).filter((one) => one.tool_call_id === 'c1').map((one) => one.result),
    noes: async () => (await rows()).flatMap((row) => list(row, 'tool_approval_responses')).filter((one) => one.approved === false).map((one) => JSON.stringify([one.approval_id, one.reason])),
    questions: async () => (await rows()).flatMap((row) => list(row, 'tool_approval_requests')).length,
    text: async () => JSON.stringify([await rows(), requests]),
  };
}

const KINDS = ([['two questions of its own', ['c1', 'c1']], ['one question that only looks like its own', ['c1 ']]] as [string, string[]][])
  .flatMap(([kind, questions]) => [true, false].flatMap((asks) => [null, REASON].map((reason) => [kind, asks ? 'asks about the tool' : 'asks nobody', reason === null ? 'a no' : 'a no with a reason', questions, asks, reason] as const)));

describe.each(KINDS)('a call an application recorded with %s, in a mode that %s, answered with %s', (_kind, _mode, _no, questions, asks, reason) => {
  const SAID = reason ?? MAY_HAVE_RUN;
  const GOES_ON = { text: 'done', finishReason: 'stop', toolCalls: [] };
  const start = async () => await chat(asks, questions, reason);

  it('does not run, on this send and the next two', async () => {
    const c = await start();
    for (const prompt of ['', 'next', 'and then']) await c.send(prompt);
    expect(c.ran).toEqual([]);
  });

  it('the no and its reason are stored, and no result for the call', async () => {
    const c = await start();
    for (const prompt of ['', 'next', 'and then']) await c.send(prompt);
    expect(await c.noes()).toEqual([JSON.stringify([`order-${questions.length}`, reason])]);
    expect(await c.results()).toEqual([]);
  });

  it('every request answers it once, with the reason or that it may have run', async () => {
    const c = await start();
    for (const prompt of ['', 'next', 'and then']) await c.send(prompt);
    expect(c.told()).toEqual([[SAID], [SAID], [SAID]]);
  });

  it('the chat goes on, and nobody is asked again', async () => {
    const c = await start();
    for (const prompt of ['', 'next', 'and then']) expect(await c.send(prompt)).toMatchObject(GOES_ON);
    expect(await c.questions()).toBe(questions.length);
  });

  it('a result the application records later is its one answer in every request', async () => {
    const c = await start();
    await c.send('');
    await c.record(result('c1', 'pay', { to: 'ALICE' }, DONE));
    for (const prompt of ['', 'next', 'and then']) expect(await c.send(prompt)).toMatchObject(GOES_ON);
    expect(c.told()).toEqual([[SAID], [DONE], [DONE], [DONE]]);
    expect(await c.results()).toEqual([DONE]);
    expect(c.ran).toEqual([]);
    expect(await c.questions()).toBe(questions.length);
  });

  it.each([['before the first send', false], ['after a send', true]] as [string, boolean][])('a later step recorded %s changes none of it', async (_when, sent) => {
    const c = await start();
    if (sent) await c.send('');
    await c.record(step([call('c9', 'look', {})], []), result('c9', 'look', {}, 'seen'));
    for (const prompt of ['', 'next']) await c.send(prompt);
    expect(c.told()).toEqual(Array.from({ length: sent ? 3 : 2 }, () => [SAID]));
    expect(await c.results()).toEqual([]);
    expect(await c.text()).not.toContain(LATER_STEP);
    expect(c.ran).toEqual([]);
    expect(await c.questions()).toBe(questions.length);
  });
});
