import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { JsonObject, LlmRequest, LlmResponse, LlmToolCall, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';

// The tools of a turn with a new message, sent while a step waits for a person: those the waiting step was offered, as
// far as the mode has them. Judged by what each request offers, by who is asked and by what ran. Offline.
class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

beforeEach(() => { vi.spyOn(console, 'warn').mockImplementation(() => {}); });

const ALL = ['ask', 'look', 'pay', 'write'];
const calls = (...names: string[]): LlmToolCall[] => names.map((name, at) => ({ id: `${name}_${at}`, name, arguments: {} }));

function app() {
  const store = new Durable(), memory = new MemorySessionStore();
  const ran: string[] = [];
  const offers: string[][] = [];
  const replies: LlmToolCall[][] = [];
  const tools = new ToolRegistry();
  for (const name of ALL) tools.register({ name, handle: () => { ran.push(name); return `${name} done`; } });
  const runtime = new AgentRuntime({
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      offers.push(request.tools.map(({ name }) => name).sort());
      const toolCalls = replies.shift();
      return toolCalls === undefined ? { text: '{}', finishReason: 'stop', structured: {} } : { text: '', finishReason: 'tool_calls', toolCalls };
    },
    tools,
    modes: new ModeRegistry({ default: 'all', modes: {
      all: { system_prompt: 'S', tools: ALL, max_steps: 8, requires_approval: ['ask', 'pay'] },
      less: { system_prompt: 'S', tools: ['look', 'write'], max_steps: 8 },
    } }),
  });
  const session = (): Session => new PrismHarness({ drivers: { m: () => memory, d: () => store }, stores: { ephemeral: 'm', durable: 'd' }, runtime }).for({ type: 'User', id: 1 }).session('chat');
  return { runtime, session, ran, offers, replies };
}
type App = ReturnType<typeof app>;

/** One turn, by each way an app drives one: how many calls wait after it, or the code it is refused with. */
const code = (error: unknown): string => String((error as { code?: string }).code ?? error);
const WAYS: [string, (r: App, prompt: string, names?: string[]) => Promise<number | string>][] = [
  ['send', async (r, prompt, names) => await r.runtime.send(r.session(), prompt, names).then((response) => response.pendingApprovals.length, code)],
  ['sendStructured', async (r, prompt, names) => await r.runtime.sendStructured(r.session(), prompt, { type: 'object' }, names).then((response) => response.pendingApprovals.length, code)],
  ['stream', async (r, prompt, names) => {
    const steps = r.runtime.streamSteps(r.session(), prompt, names);
    try { for (;;) { const next = await steps.next(); if (next.done === true) return next.value.pendingApprovals.length; } } catch (error) { return code(error); }
  }],
];

/** A step that waits for a yes to `ask`, offered `ask` and `look` only. */
async function waiting(): Promise<{ r: App; approval: string }> {
  const r = app();
  r.replies.push(calls('ask'));
  const [pending] = (await r.runtime.send(r.session(), 'go', ['ask', 'look'])).pendingApprovals;
  expect(r.offers).toEqual([['ask', 'look']]);
  return { r, approval: pending!.id };
}

/** A step the application stored, without a list of the harness: calls to `ask` and `pay`, both with a question. */
async function unlisted(answers: Partial<Record<'ask' | 'pay', boolean>>, list: JsonObject = {}): Promise<App> {
  const r = app();
  await r.session().thread().record([{ type: 'user', content: 'go' }, {
    type: 'assistant', content: '', additional_content: {}, tool_calls: calls('ask', 'pay').map((call) => ({ ...call })) as unknown as JsonObject[],
    tool_approval_requests: [{ approval_id: 'q_ask', tool_call_id: 'ask_0', arguments_format: 1 }, { approval_id: 'q_pay', tool_call_id: 'pay_1', arguments_format: 1 }], ...list,
  }]);
  for (const [name, approved] of Object.entries(answers)) await recordApproval(r.session(), `q_${name}`, approved);
  return r;
}

describe.each(WAYS)('a new message while a step waits (%s)', (_way, turn) => {
  it('a tool that asks nobody and is not in the list of the step is not offered: a call to it is refused and does not run', async () => {
    const { r } = await waiting();
    r.replies.push(calls('write'));
    expect(await turn(r, 'next')).toBe('tool_not_available');
    expect(r.offers.at(-1)).toEqual(['ask', 'look']);
    expect(r.ran).toEqual([]);
  });

  it('a tool that needs a person and is not in the list of the step is not offered: a call to it does not run, also after a yes', async () => {
    const { r } = await waiting();
    r.replies.push(calls('pay'));
    expect(await turn(r, 'next')).toBe(1);
    expect(r.offers.at(-1)).toEqual(['ask', 'look']);
    const rows = async (): Promise<JsonObject[]> => (await r.session().thread().messages()).map(({ message }) => message);
    const [question] = (await rows()).at(-1)!.tool_approval_requests as JsonObject[];
    await recordApproval(r.session(), question!.approval_id as string, true);
    expect(await turn(r, '')).toBe(0);
    const results = (await rows()).flatMap((row) => (row.tool_results ?? []) as JsonObject[]).filter((entry) => entry.tool_call_id === 'pay_0');
    expect(results.map((entry) => entry.result)).toEqual(['Tool call was not run because its tool is not offered']);
    expect(await turn(r, 'and then')).toBe(0);
    expect(r.ran).toEqual([]);
  });

  it('a tool of the step\'s list runs, and one that needs a person is asked about anew', async () => {
    const { r } = await waiting();
    r.replies.push(calls('look', 'ask'));
    expect(await turn(r, 'next')).toBe(1);
    expect(r.ran).toEqual(['look']);
  });

  it('a list of the caller that is wider than the step\'s adds nothing, and one that is narrower counts', async () => {
    for (const [names, offered] of [[ALL, ['ask', 'look']], [['*'], ['ask', 'look']], [['look', 'write'], ['look']], [[], []]] as const) {
      const { r } = await waiting();
      expect(await turn(r, 'next', [...names])).toBe(0);
      expect(r.offers.at(-1)).toEqual(offered);
    }
  });

  it('of the step\'s list, only what the mode has now is offered', async () => {
    const { r } = await waiting();
    await r.session().usingMode('less');
    expect(await turn(r, 'next')).toBe(0);
    expect(r.offers.at(-1)).toEqual(['look']);
  });

  it('an approved call is carried out first, and the turn keeps the step\'s list', async () => {
    const { r, approval } = await waiting();
    await recordApproval(r.session(), approval, true);
    r.replies.push(calls('write'));
    expect(await turn(r, 'next')).toBe('tool_not_available');
    expect(r.offers.at(-1)).toEqual(['ask', 'look']);
    expect(r.ran).toEqual(['ask']);
  });

  it('the turn after that one has every tool of the mode again', async () => {
    const { r } = await waiting();
    await turn(r, 'next');
    r.replies.push(calls('write'));
    expect(await turn(r, 'and then')).toBe(0);
    expect(r.offers.slice(1)).toEqual([['ask', 'look'], ALL, ALL]);
    expect(r.ran).toEqual(['write']);
  });

  it('no step waits: nothing is cut', async () => {
    const r = app();
    expect(await turn(r, 'go', ['look'])).toBe(0);
    r.replies.push(calls('write'));
    expect(await turn(r, 'next')).toBe(0);
    expect(r.offers).toEqual([['look'], ALL, ALL]);
    expect(r.ran).toEqual(['write']);
  });

  it('the step was answered and its turn has ended: nothing is cut', async () => {
    const { r, approval } = await waiting();
    await recordApproval(r.session(), approval, true);
    expect(await turn(r, '')).toBe(0);
    expect(await turn(r, 'next')).toBe(0);
    expect(r.offers.slice(1)).toEqual([['ask', 'look'], ALL]);
    expect(r.ran).toEqual(['ask']);
  });
});

describe.each(WAYS)('a new message while a step without a list of the harness waits (%s)', (_way, turn) => {
  it.each<[string, Partial<Record<'ask' | 'pay', boolean>>, string[]]>([
    ['one call was approved, the other has no answer', { ask: true }, ['ask']],
    ['one call was approved, the other denied', { ask: true, pay: false }, ['ask']],
    ['both were approved', { ask: true, pay: true }, ['ask', 'pay']],
    ['nothing was approved', {}, []],
    ['one was denied', { pay: false }, []],
  ])('%s: only the approved tools are offered, and the next turn has every tool of the mode', async (_what, answers, approved) => {
    const r = await unlisted(answers);
    expect(await turn(r, 'next')).toBe(0);
    expect(await turn(r, 'and then')).toBe(0);
    expect(r.offers).toEqual([approved, ALL]);
    expect(r.ran).toEqual(approved);
  });

  it('a list the application wrote itself adds nothing', async () => {
    const r = await unlisted({ ask: true }, { harness_tool_names: ALL });
    r.replies.push(calls('write'));
    expect(await turn(r, 'next')).toBe('tool_not_available');
    expect(r.offers).toEqual([['ask']]);
    expect(r.ran).toEqual(['ask']);
  });

  it('control: an empty message goes on with every tool the step asked about', async () => {
    const r = await unlisted({ ask: true, pay: false });
    expect(await turn(r, '')).toBe(0);
    expect(r.offers).toEqual([['ask', 'pay']]);
    expect(r.ran).toEqual(['ask']);
  });
});
