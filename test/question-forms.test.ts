import { describe, expect, it } from 'vitest';
import type { JsonObject, JsonValue, LlmToolCall, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, recordDecisions, ToolRegistry } from '../src/index.js';

/** Two questions about one call, in every form a chat can hold them in. Judged by what ran and by what the next request says. */
class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

function app(options: { asks?: boolean; replies?: { toolCalls: LlmToolCall[]; additionalContent?: JsonObject }[] } = {}) {
  const store = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('forms');
  const ran: JsonValue[] = [];
  const requests: JsonObject[][] = [];
  const replies = [...(options.replies ?? [])];
  const agent = new AgentRuntime({
    client: async (request) => {
      requests.push(structuredClone(request.messages) as JsonObject[]);
      const reply = replies.shift();
      return reply === undefined ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', ...reply };
    },
    tools: new ToolRegistry().register({ name: 'pay', description: 'Pay.', handle: (args: JsonObject) => { ran.push(args.to ?? null); return `paid ${String(args.to)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 8, requires_approval: options.asks === false ? [] : ['pay'] } } }),
  });
  const told = (id: string): JsonValue[] => (requests.at(-1) ?? []).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === id).map((entry) => entry.result!);
  return { session, agent, ran, told };
}

const call = (id: JsonValue, to: string): JsonObject => ({ id, name: 'pay', arguments: { to }, result_id: null, reasoning_id: null, reasoning_summary: null });
const step = (calls: JsonObject[], questions: JsonObject[]): JsonObject => ({ type: 'assistant', content: '', tool_calls: calls, additional_content: {}, tool_approval_requests: questions, harness_tool_names: ['pay'] });
const FORMS: Record<string, { id: JsonValue; row?: true }> = { number: { id: 5 }, text: { id: '5' }, padded: { id: '5 ' }, 'own row': { id: '5', row: true } };
const NAMES = Object.keys(FORMS);

/** The chat of one step whose call is asked about by `asked`, beside a second call with a question of its own. */
function chat(id: JsonValue, asked: string[]): JsonObject[] {
  const questions = asked.flatMap((name, at) => (FORMS[name]!.row ? [] : [{ approval_id: `o${at}`, tool_call_id: FORMS[name]!.id, arguments_format: 1 } as JsonObject]));
  return [{ type: 'user', content: 'go' }, step([call(id, 'ALICE'), call('c2', 'BOB')], [...questions, { approval_id: 'oc2', tool_call_id: 'c2', arguments_format: 1 }]),
    ...asked.filter((name) => FORMS[name]!.row).map((name): JsonObject => ({ type: 'tool_approval_request', approvals: [{ id: FORMS[name]!.id }] }))];
}
const approval = (name: string, at: number): string => (FORMS[name]!.row ? '5' : `o${at}`);

describe('questions about one call, in different forms', () => {
  for (const id of ['5', 5]) for (const first of NAMES) for (const second of NAMES) {
    it(`a call ${JSON.stringify(id)} asked about as ${first} and as ${second} runs on no pair of answers`, async () => {
      for (const answers of [[false, true], [true, false], [true, true], [false, false]]) {
        const { session, agent, ran, told } = app();
        await session.thread().record(chat(id, [first, second]));
        await recordApproval(session, approval(first, 0), answers[0]!);
        // Two questions under one approval id are one: a yes after its no is refused.
        const late = approval(first, 0) === approval(second, 1) && !answers[0]! && answers[1]!;
        const answer = await recordApproval(session, approval(second, 1), answers[1]!).then(() => 'accepted', (error: { code?: unknown }) => error.code);
        expect(answer).toBe(late ? 'approval_not_pending' : 'accepted');
        await recordApproval(session, 'oc2', true);
        await agent.send(session, '');
        expect(ran).not.toContain('ALICE');
        expect(told('5')).toHaveLength(1);
        expect(told('5')[0]).not.toContain('paid');
      }
    });
  }

  it.each(['number', 'text', 'own row'])('one question in the form %s runs the call on a yes, and not on a no', async (name) => {
    for (const id of ['5', 5]) for (const yes of [true, false]) {
      const { session, agent, ran } = app();
      await session.thread().record(chat(id, [name]));
      await recordApproval(session, approval(name, 0), yes);
      await agent.send(session, '');
      expect(ran).toEqual(yes ? ['ALICE'] : []);
    }
  });

  it('tells the application once of a call of its own step that two questions ask about', async () => {
    const { session, agent, ran, told } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, step([call('c1', 'ALICE'), call('c2', 'BOB')], [{ approval_id: 'o1', tool_call_id: 'c1' }, { approval_id: 'o2', tool_call_id: 'c1' }, { approval_id: 'oc2', tool_call_id: 'c2' }])]);
    await recordApproval(session, 'o1', true);
    await recordApproval(session, 'o2', true);
    await recordApproval(session, 'oc2', true);
    const seen: JsonValue[] = [];
    for (let send = 0; send < 3; send += 1) for await (const one of agent.streamSteps(session, '')) if (one.type === 'tool_result' && one.toolCallId === 'c1') seen.push([one.toolCallId, one.ok ? one.result : one.error.message]);
    expect(ran).toEqual(['BOB']);
    expect(seen).toEqual([['c1', told('c1')[0]!]]);
  });
});

describe('a call id used again', () => {
  it.each([['other arguments', 'BOB'], ['the same arguments', 'ALICE']])('a new call under the id of one that ran, with %s, asks again and runs only on its own yes', async (_what, to) => {
    for (const yes of [true, false]) {
      const reply = (whom: string) => ({ toolCalls: [{ id: 'c1', name: 'pay', arguments: { to: whom } }] });
      const { session, agent, ran } = app({ replies: [reply('ALICE'), reply(to)] });
      const first = (await agent.send(session, 'go')).pendingApprovals;
      await recordApproval(session, first[0]!.id, true);
      const second = (await agent.send(session, '')).pendingApprovals;
      expect(second).toHaveLength(1);
      expect(second[0]!.id).not.toBe(first[0]!.id);
      expect(ran).toEqual(['ALICE']);
      await expect(recordApproval(session, first[0]!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
      if (yes) await recordApproval(session, second[0]!.id, true);
      await agent.send(session, '');
      expect(ran).toEqual(yes ? ['ALICE', to] : ['ALICE']);
    }
  });

  it('two calls under one empty id run on no answer', async () => {
    const { session, agent, ran } = app({ replies: [{ toolCalls: [{ id: '', name: 'pay', arguments: { to: 'ALICE' } }, { id: '', name: 'pay', arguments: { to: 'BOB' } }] }] });
    for (const { id } of (await agent.send(session, 'go')).pendingApprovals) await recordApproval(session, id, true);
    await agent.send(session, '');
    expect(ran).toEqual([]);
  });
});

describe('a call nobody is asked about', () => {
  it.each([
    ['is a tool the provider ran', 'srvtoolu_1', []],
    ['is not placed by the content of its reply', 'toolu_1', [{ type: 'tool_use', id: 'toolu_1', name: 'pay', input: { to: 'ALICE' } }, { type: 'fallback' }]],
  ])('does not run when it %s', async (_what, id, content_blocks) => {
    const { session, agent, ran, told } = app({ asks: false, replies: [{ toolCalls: [{ id, name: 'pay', arguments: { to: 'ALICE' } }], additionalContent: { content_blocks } }] });
    await agent.send(session, 'go');
    expect(ran).toEqual([]);
    expect(told(id)).toHaveLength(1);
  });

  it('runs when its reply shows it as the application\'s', async () => {
    const { session, agent, ran } = app({ asks: false, replies: [{ toolCalls: [{ id: 'toolu_1', name: 'pay', arguments: { to: 'ALICE' } }], additionalContent: { content_blocks: [{ type: 'fallback' }, { type: 'tool_use', id: 'toolu_1', name: 'pay', input: { to: 'ALICE' } }] } }] });
    await agent.send(session, 'go');
    expect(ran).toEqual(['ALICE']);
  });
});

describe('a question without an id', () => {
  it('stops every call of a step in which every call has an id', async () => {
    for (const second of [{ approval_id: 'o2' }, { approval_id: 'o2', tool_call_id: '' }] as JsonObject[]) {
      const { session, agent, ran } = app();
      await session.thread().record([{ type: 'user', content: 'go' }, step([call('c1', 'ALICE'), call('c2', 'BOB')], [{ approval_id: 'o1', tool_call_id: 'c1' }, second, { approval_id: 'o3', tool_call_id: 'c2' }])]);
      for (const id of ['o1', 'o2', 'o3']) await recordApproval(session, id, true);
      await agent.send(session, '');
      expect(ran).toEqual([]);
    }
  });
});

describe('an approval id used again', () => {
  const old = (id: JsonValue): JsonObject[] => [step([call('7', 'ALICE')], []), { type: 'tool_approval_request', approvals: [{ id }] }];
  const own = (id: JsonValue): JsonObject[] => [step([call('a1', 'ALICE')], [{ approval_id: id, tool_call_id: 'a1' }])];
  const fresh = [step([call('b1', 'BOB')], [{ approval_id: '7', tool_call_id: 'b1' }])];

  it.each([['the same text', own('7')], ['a number', own(7)], ['an older row', old('7')], ['an older row with a number', old(7)]])('a yes does not run a new call when an earlier step asked under it as %s', async (_form, earlier) => {
    const { session, agent, ran } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, ...earlier, ...fresh]);
    await expect(recordApproval(session, '7', true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await agent.send(session, '');
    expect(ran).toEqual([]);
  });

  it('a question of an older row that nothing else asked under its id can still be answered', async () => {
    for (const yes of [true, false]) {
      const { session, agent, ran } = app();
      await session.thread().record([{ type: 'user', content: 'go' }, ...old('7')]);
      await recordApproval(session, '7', yes);
      await agent.send(session, '');
      expect(ran).toEqual(yes ? ['ALICE'] : []);
    }
  });
});

describe('an answer that is neither true nor false', () => {
  const VALUES: unknown[] = ['yes', 'false', 'no', '', 1, '1', 'true', 0, null, undefined, [], {}];
  const ways: Record<string, (agent: AgentRuntime, session: Session, value: unknown) => Promise<void>> = {
    recordApproval: async (_agent, session, value) => await recordApproval(session, 'o1', value as boolean),
    recordDecisions: async (_agent, session, value) => await recordDecisions(session, [{ approvalId: 'o1', approved: value as boolean }]),
    streamDecision: async (agent, session, value) => { for await (const _step of agent.streamDecision(session, [{ approvalId: 'o1', approved: value as boolean }])) { /* read to the end */ } },
  };
  const waiting = [{ type: 'user', content: 'go' }, step([call('c1', 'ALICE')], [{ approval_id: 'o1', tool_call_id: 'c1', arguments_format: 1 }])];

  for (const [way, answer] of Object.entries(ways)) for (const value of [false, ...VALUES]) {
    const said = value === undefined ? 'undefined' : JSON.stringify(value);
    it(`${said} through ${way} is a no, also after a yes`, async () => {
      for (const yesFirst of [false, true]) {
        const { session, agent, ran, told } = app();
        await session.thread().record(waiting);
        if (yesFirst) await recordApproval(session, 'o1', true);
        await answer(agent, session, value);
        await agent.send(session, '');
        expect(ran).toEqual([]);
        if (way !== 'streamDecision') expect(told('c1')).toEqual(['User denied tool execution']);
      }
    });
    it(`${said} through ${way} after the call ran is refused`, async () => {
      const { session, agent, ran } = app();
      await session.thread().record(waiting);
      await recordApproval(session, 'o1', true);
      await agent.send(session, '');
      await expect(answer(agent, session, value)).rejects.toMatchObject({ code: 'approval_not_pending' });
      await agent.send(session, '');
      expect(ran).toEqual(['ALICE']);
    });
  }
});
