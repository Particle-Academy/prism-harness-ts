import { describe, expect, it } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry, type JsonObject, type JsonValue, type LlmRequest, type LlmToolCall } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';

// Approval ids of 2^53 and more. Stored as a number, such an id loses its last digits, so it can be the same id as another question's. Judged at what ran and what the model is sent. Offline.

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const LONG = '12345678901234567890';
const NEXT = '12345678901234567891';
/** Both of them as a number, and what a store writes for it. */
const NUMBER = Number(LONG);
const ROUNDED = String(NUMBER);

const DENIED = 'User denied tool execution';
const NOT_ASKED = 'No approval response provided';
const NOT_CLEAR = 'Not run: a question or an answer stored for this step cannot be read, so it is not clear whether this call may run.';
const REFUSED = 'approval_not_pending';

const call = (id: string, to: string): JsonObject => ({ id, name: 'pay', arguments: { to }, result_id: null, reasoning_id: null, reasoning_summary: null });
/** A step with one call for each of these approval ids: `c1` pays ALICE, `c2` BOB, `c3` DORA. */
const step = (...approvals: JsonValue[]): JsonObject => ({
  type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['pay'], tool_calls: approvals.map((_id, at) => call(`c${at + 1}`, ['ALICE', 'BOB', 'DORA'][at]!)),
  tool_approval_requests: approvals.map((id, at) => ({ approval_id: id, tool_call_id: `c${at + 1}`, arguments_format: 1 })),
});
/** An earlier step, whose question nobody answers. */
const earlier = (approval: JsonValue): JsonObject => ({ ...step(approval), tool_calls: [call('c0', 'CAROL')], tool_approval_requests: [{ approval_id: approval, tool_call_id: 'c0', arguments_format: 1 }] });

/** A chat with these steps, recorded by the harness. */
async function chat(...steps: JsonObject[]) {
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  /** The calls the model asks for in its next replies. */
  const replies: LlmToolCall[][] = [];
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const agent = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      const toolCalls = replies.shift();
      return toolCalls === undefined ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls };
    },
    tools: new ToolRegistry().register({ name: 'pay', handle: (args) => { ran.push(String(args.to)); return `paid ${String(args.to)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 8, requires_approval: ['pay'] } } }),
  });
  await session.thread().record([{ type: 'user', content: 'go' }, ...steps], 'run_1', HARNESS_RECORDING);
  /** Gives an answer: "accepted", or the code of the error. */
  const answer = async (id: string, approved: boolean, reason: string | null = null): Promise<unknown> => await recordApproval(session, id, approved, reason).then(() => 'accepted', (error: { code?: unknown }) => error.code ?? error);
  /** What the last request says of each of these calls. */
  const read = (...ids: string[]): unknown[] => {
    const results = (requests.at(-1)!.messages as unknown as JsonObject[]).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : []));
    return ids.flatMap((id) => results.filter((one) => one.tool_call_id === id).map((one) => one.result!));
  };
  /** Two sends; the second changes nothing. */
  const goOn = async (...ids: string[]): Promise<{ ran: string[]; read: unknown[] }> => {
    await agent.send(session, '');
    const first = read(...ids);
    await agent.send(session, 'next');
    expect(read(...ids)).toEqual(first);
    return { ran, read: first };
  };
  return { session, agent, ran, replies, answer, read, goOn };
}

describe('an approval that may have been meant for an earlier question', () => {
  it.each<[string, JsonValue, JsonValue, string]>([
    ['the earlier id is stored as a number', NUMBER, LONG, LONG],
    ['the new id is stored as a number', LONG, NUMBER, ROUNDED],
  ])('%s: the new call does not run', async (_which, old, fresh, given) => {
    const c = await chat(earlier(old), step(fresh));
    expect(await c.answer(given, true)).toBe('accepted');
    expect(await c.goOn('c1')).toEqual({ ran: [], read: [NOT_CLEAR] });
  });

  it('holds the call for this turn only: the model asks again, and the new call runs on its own approval', async () => {
    const c = await chat(earlier(NUMBER), step(LONG));
    await c.answer(LONG, true);
    c.replies.push([{ id: 'c9', name: 'pay', arguments: { to: 'AGAIN' } }]);
    const { pendingApprovals } = await c.agent.send(c.session, '');
    expect(pendingApprovals).toHaveLength(1);
    expect(await c.answer(pendingApprovals[0]!.id, true)).toBe('accepted');
    expect(await c.goOn('c1', 'c9')).toEqual({ ran: ['AGAIN'], read: [NOT_CLEAR, 'paid AGAIN'] });
  });

  it('a denial of the new question is read with its reason', async () => {
    const c = await chat(earlier(NUMBER), step(LONG));
    expect(await c.answer(LONG, false, 'NOT THERE')).toBe('accepted');
    expect(await c.goOn('c1')).toEqual({ ran: [], read: ['NOT THERE'] });
  });

  it('without an answer the new call reads that there was none', async () => {
    const c = await chat(earlier(NUMBER), step(LONG));
    expect(await c.goOn('c1')).toEqual({ ran: [], read: [NOT_ASKED] });
  });

  it('two long ids stored as text stay two: the new call runs on its own approval', async () => {
    const c = await chat(earlier(LONG), step(NEXT));
    await c.answer(NEXT, true);
    expect(await c.goOn('c1')).toEqual({ ran: ['ALICE'], read: ['paid ALICE'] });
  });

  it('an id stored as text that equals the other as a number stays another one too', async () => {
    const c = await chat(earlier(ROUNDED), step(LONG));
    await c.answer(LONG, true);
    expect(await c.goOn('c1')).toEqual({ ran: ['ALICE'], read: ['paid ALICE'] });
  });

  it('a number below 2^53 keeps its digits: the call with the next id runs', async () => {
    const c = await chat(earlier(Number.MAX_SAFE_INTEGER), step('9007199254740992'));
    await c.answer('9007199254740992', true);
    expect(await c.goOn('c1')).toEqual({ ran: ['ALICE'], read: ['paid ALICE'] });
  });
});

describe('two questions of one step whose ids can be the same', () => {
  it.each<[string, string, string[]]>([['with all digits', LONG, [NOT_CLEAR, NOT_ASKED, 'paid DORA']], ['as the number reads', ROUNDED, [NOT_ASKED, NOT_CLEAR, 'paid DORA']]])('an approval %s runs neither call, and a third call runs on its own', async (_how, given, read) => {
    const c = await chat(step(LONG, NUMBER, 'q3'));
    expect(await c.answer(given, true)).toBe('accepted');
    await c.answer('q3', true);
    expect(await c.goOn('c1', 'c2', 'c3')).toEqual({ ran: ['DORA'], read });
  });

  it('an approval of each runs neither call', async () => {
    const c = await chat(step(LONG, NUMBER, 'q3'));
    for (const id of [LONG, ROUNDED, 'q3']) await c.answer(id, true);
    expect(await c.goOn('c1', 'c2', 'c3')).toEqual({ ran: ['DORA'], read: [NOT_CLEAR, NOT_CLEAR, 'paid DORA'] });
  });

  it('two long ids stored as text: each call runs on its own approval', async () => {
    const c = await chat(step(LONG, NEXT));
    for (const id of [LONG, NEXT]) await c.answer(id, true);
    expect(await c.goOn('c1', 'c2')).toEqual({ ran: ['ALICE', 'BOB'], read: ['paid ALICE', 'paid BOB'] });
  });
});

describe('one question with a long id', () => {
  it('stored as a number: its call runs once on its own approval', async () => {
    const c = await chat(step(NUMBER));
    expect(await c.answer(ROUNDED, true)).toBe('accepted');
    expect(await c.goOn('c1')).toEqual({ ran: ['ALICE'], read: ['paid ALICE'] });
  });

  it('stored as a number: an approval with all digits is refused and starts nothing', async () => {
    const c = await chat(step(NUMBER));
    expect(await c.answer(LONG, true)).toBe(REFUSED);
    expect(await c.goOn('c1')).toEqual({ ran: [], read: [NOT_ASKED] });
  });

  it.each<[string, JsonValue, string, string]>([['stored as a number, with all digits', NUMBER, ROUNDED, LONG], ['stored as text, as the number reads', LONG, LONG, ROUNDED]])('%s: a denial counts, before the approval and after it', async (_how, stored, yes, no) => {
    for (const answers of [[[yes, true], [no, false]], [[no, false], [yes, true]]] as [string, boolean][][]) {
      const c = await chat(step(stored));
      for (const [at, [id, approved]] of answers.entries()) expect(await c.answer(id, approved)).toBe(at === 1 && approved ? REFUSED : 'accepted');
      expect(await c.goOn('c1')).toEqual({ ran: [], read: [DENIED] });
    }
  });

  it('a denial with all digits is refused once the call ran', async () => {
    const c = await chat(step(NUMBER));
    await c.answer(ROUNDED, true);
    await c.goOn('c1');
    expect(await c.answer(LONG, false)).toBe(REFUSED);
    expect(c.ran).toEqual(['ALICE']);
  });

  it('stored as text: a denial under another long id is refused, and the approved call runs', async () => {
    const c = await chat(step(LONG));
    await c.answer(LONG, true);
    expect(await c.answer(NEXT, false)).toBe(REFUSED);
    expect(await c.goOn('c1')).toEqual({ ran: ['ALICE'], read: ['paid ALICE'] });
  });
});

it('a denial that could mean two questions counts for both', async () => {
  const c = await chat(step(LONG, NEXT, 'q3'));
  for (const id of [LONG, NEXT, 'q3']) await c.answer(id, true);
  expect(await c.answer(ROUNDED, false)).toBe('accepted');
  expect(await c.goOn('c1', 'c2', 'c3')).toEqual({ ran: ['DORA'], read: [DENIED, DENIED, 'paid DORA'] });
});

it('a denial that could mean two questions, after the call of one ran, is refused and still stops the other call', async () => {
  const c = await chat(step(LONG));
  await c.answer(LONG, true);
  await c.goOn('c1');
  await c.session.thread().record([{ ...step(NEXT), tool_calls: [call('c2', 'BOB')], tool_approval_requests: [{ approval_id: NEXT, tool_call_id: 'c2', arguments_format: 1 }] }], 'run_2', HARNESS_RECORDING);
  await c.answer(NEXT, true);
  expect(await c.answer(ROUNDED, false)).toBe(REFUSED);
  expect(await c.goOn('c1', 'c2')).toEqual({ ran: ['ALICE'], read: ['paid ALICE', DENIED] });
});
