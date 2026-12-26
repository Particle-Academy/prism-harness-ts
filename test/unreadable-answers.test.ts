import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { JsonObject, JsonValue, LlmResponse, Session, SessionStore } from '../src/index.js';
import { AgentRuntime, FileSessionStore, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';

/** An answer nobody can read may be a no: no call of its step runs. Judged by what ran, by the stored entries and by what the model is sent. */
const UNREADABLE = 'Not run: a question or an answer stored for this step cannot be read, so it is not clear whether this call may run.';
const NO = { approval_id: 'apr', approved: false };
/** A character that shows nothing. */
const HIDDEN = String.fromCodePoint(0x200B);
class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

function app(store: SessionStore = new Durable()) {
  const session: Session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('unreadable');
  const ran: string[] = [];
  const requests: JsonObject[][] = [];
  const replies: LlmResponse[] = [];
  const hooks: { during: () => Promise<void> } = { during: async () => {} };
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(structuredClone(request.messages) as JsonObject[]); return replies.shift() ?? { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry().register({ name: 'weather', description: 'd', handle: async (args: JsonObject) => { ran.push(String(args.city)); await hooks.during(); return `Sunny in ${String(args.city)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['weather'], max_steps: 9, requires_approval: ['weather'] } } }),
  });
  /** The model calls weather for each city. The approval id of each call. */
  const asked = async (...cities: string[]): Promise<string[]> => {
    replies.push({ text: '', finishReason: 'tool_calls', toolCalls: cities.map((city) => ({ id: `call_${city}`, name: 'weather', arguments: { city } })) });
    return (await agent.send(session, 'Weather?')).pendingApprovals.map(({ id }) => id);
  };
  /** The model calls weather for each city, and every call gets a yes. */
  const approved = async (...cities: string[]): Promise<void> => { for (const id of await asked(...cities)) await recordApproval(session, id, true); };
  const key = `${session.key()}:thread`;
  const entries = async (): Promise<JsonValue[]> => ((await store.get(key))?.messages ?? []) as JsonValue[];
  const insert = async (at: number, entry: JsonValue): Promise<void> => { const now = await entries(); await store.put(key, { messages: [...now.slice(0, at), entry, ...now.slice(at)] }); };
  const results = (rows: readonly JsonObject[]): unknown[] => rows.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((entry) => entry.result);
  const stored = async (): Promise<unknown[]> => results((await session.thread().messages()).map(({ message }) => message));
  return { agent, session, store, ran, requests, hooks, asked, approved, entries, insert, stored, results };
}

describe('an answer that cannot be read', () => {
  it.each<[string, JsonObject]>([
    ['a row of an unknown type with a list of answers', { type: 'tool_approval_responses', tool_approval_responses: [NO] }],
    ['a row of an unknown type with its answers in an object', { type: 'tool_results', tool_approval_responses: { 0: NO } }],
    ['a row of an unknown type with one no', { type: 'answer', ...NO }],
    ['a row of an unknown type with one no and no approval id', { type: 'answer', approved: false }],
    ['a row of an unknown type with an answer that is null and no approval id', { type: 'answer', approved: null }],
    ['a row of an unknown type with one answer that is text', { type: 'answer', approval_id: 'apr', approved: 'true' }],
    ['an entry that is no object in a list of answers', { type: 'tool_result', tool_results: [], tool_approval_responses: ['no'] }],
    ['a list of answers that is an object', { type: 'tool_result', tool_results: [], tool_approval_responses: { 0: NO } }],
    ['an answer without an approval id', { type: 'tool_result', tool_results: [], tool_approval_responses: [{ approved: false }] }],
    ['an answer whose approval id is an object', { type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: {}, approved: false }] }],
    ['an answer in the form of 0.3.0 whose approval id is true', { type: 'tool_approval_response', approval_id: true, approved: false }],
    ['a no in the form of 0.3.0 without an id', { type: 'tool_approval_response', approved: false }],
    ['a no in the form of 0.3.0 whose id is null', { type: 'tool_approval_response', approval_id: null, approved: false }],
    ['a no in the form of 0.3.0 whose id is empty', { type: 'tool_approval_response', approval_id: '', approved: false }],
    ['a no in the form of 0.3.0 whose id shows nothing', { type: 'tool_approval_response', approval_id: HIDDEN, approved: false }],
    ['a question in the form of 0.3.0 whose id is an object', { type: 'tool_approval_request', approvals: [{ id: {} }] }],
    ['an answer to a question with a number', { type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 7, approved: false }] }],
  ])('%s: the approved calls of the step do not run', async (_what, row) => {
    const r = app();
    await r.approved('Paris', 'Rome');
    await r.session.thread().record([row]);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');
    expect({ ran: r.ran, stored: await r.stored(), read: r.results(r.requests.at(-1)!) }).toEqual({ ran: [], stored: [UNREADABLE, UNREADABLE], read: [UNREADABLE, UNREADABLE] });
  });

  it.each<[string, JsonObject]>([
    ['without an approval id', { tool_call_id: 'c2', arguments_format: 1 }], ['about a call id that is an object', { approval_id: 'o2', tool_call_id: {}, arguments_format: 1 }],
  ])('a question %s in the step itself: the approved call beside it does not run', async (_what, question) => {
    const r = app();
    const call = (id: string, city: string): JsonObject => ({ id, name: 'weather', arguments: { city }, result_id: null, reasoning_id: null, reasoning_summary: null });
    await r.session.thread().record([{ type: 'user', content: 'Weather?' }, { type: 'assistant', content: '', tool_calls: [call('c1', 'Paris'), call('c2', 'Rome')], additional_content: {},
      tool_approval_requests: [{ approval_id: 'o1', tool_call_id: 'c1', arguments_format: 1 }, question], harness_tool_names: ['weather'] }]);
    await recordApproval(r.session, 'o1', true);
    await r.agent.send(r.session, '');
    const read = r.requests.at(-1)!.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === 'c1').map((entry) => entry.result);
    expect({ ran: r.ran, read }).toEqual({ ran: [], read: ['Tool call was interrupted, it may have run'] });
  });

  const NOTHING = [['is empty', ''], ['is only spaces', '   '], ['shows nothing', HIDDEN]] as const;
  const PLACES = [['before', 'the same row'], ['before', 'a row of its own'], ['after', 'the same row'], ['after', 'a row of its own']] as const;
  it.each(NOTHING.flatMap(([what, id]) => PLACES.map(([order, where]) => [what, order, where, id] as const)))('a no whose id %s, %s the yes for the call, in %s: the call does not run', async (_what, order, where, id) => {
    const r = app();
    const [question] = await r.asked('Paris');
    const answers = [{ approval_id: id, approved: false, reason: null }, { approval_id: question!, approved: true, reason: null }];
    if (order === 'after') answers.reverse();
    const row = (responses: typeof answers): JsonObject => ({ type: 'tool_result', tool_results: [], tool_approval_responses: responses });
    await r.session.thread().record(where === 'the same row' ? [row(answers)] : answers.map((one) => row([one])), 'run_x', HARNESS_RECORDING);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');
    expect({ ran: r.ran, stored: await r.stored(), read: r.results(r.requests.at(-1)!) }).toEqual({ ran: [], stored: [UNREADABLE], read: [UNREADABLE] });
  });

  it('control: a no for another question of the step stops only the call it is about', async () => {
    const r = app();
    const [paris, rome] = await r.asked('Paris', 'Rome');
    await recordApproval(r.session, rome!, false, 'NOT THERE');
    await recordApproval(r.session, paris!, true);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');
    expect({ ran: r.ran, read: r.results(r.requests.at(-1)!) }).toEqual({ ran: ['Paris'], read: ['Sunny in Paris', 'NOT THERE'] });
  });

  it('rows of 0.3.0, a call without an id that got a no with a reason, beside a call that gets a yes now: none runs, and the model reads the reason', async () => {
    const r = app();
    const call = (id: string, city: string): JsonObject => ({ id, name: 'weather', arguments: { city } });
    await r.session.thread().record([{ type: 'user', content: 'Weather?' }, { type: 'assistant', content: '', tool_calls: [call('', 'Paris'), call('c2', 'Rome')] },
      { type: 'tool_approval_request', approvals: [call('', 'Paris'), call('c2', 'Rome')] }, { type: 'tool_approval_response', approved: false, reason: 'NOT THERE' }]);
    await recordApproval(r.session, 'c2', true);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');
    const read = Object.fromEntries(r.requests.at(-1)!.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((entry) => [entry.tool_call_id, entry.result]));
    expect({ ran: r.ran, read }).toEqual({ ran: [], read: { '': 'NOT THERE', c2: 'Tool call was interrupted, it may have run' } });
  });

  it('it comes while the first call runs: the second does not start', async () => {
    const r = app();
    await r.approved('Paris', 'Rome');
    r.hooks.during = async () => { await r.session.thread().record([{ type: 'answer', ...NO }]); };
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual(['Paris']);
  });

  it.each<[string, JsonObject]>([
    ['a note', { type: 'note', text: 'called back' }],
    ['a note with an empty list of answers', { type: 'note', tool_approval_responses: [] }],
    ['a copy of a yes', { type: 'log', approval_id: 'apr', approved: true }],
    ['a copy of a yes without an approval id', { type: 'log', approved: true }],
    ['a note with an approval id and no answer', { type: 'note', approval_id: 'apr' }],
    ['a system row', { type: 'system', content: 'Be careful.' }],
    ['a yes in the form of 0.3.0 without an id', { type: 'tool_approval_response', approved: true }],
    ['a yes whose id is empty', { type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: '', approved: true }] }],
  ])('control: %s stops nothing', async (_what, row) => {
    const r = app();
    await r.approved('Paris');
    await r.session.thread().record([row]);
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual(['Paris']);
  });
});

describe('an entry of the stored thread that is no object', () => {
  const RAN = { ran: ['Paris'], stored: ['Sunny in Paris'], read: ['Sunny in Paris'] };
  const NOT_RUN = { ran: [], stored: [UNREADABLE], read: [UNREADABLE] };
  // After the yes the lost entry can have been the start or the result of the call.
  const UNCERTAIN = { ran: [], stored: [], read: ['Tool call was interrupted, it may have run'] };
  it.each<[string, number, JsonValue, { ran: string[]; stored: string[]; read: string[] }]>([
    ['text, before the step', 1, 'lost', RAN], ['text, before the yes', 2, 'lost', NOT_RUN], ['text, at the end', 3, 'lost', UNCERTAIN], ['a list, at the end', 3, [NO], UNCERTAIN], ['a number, at the end', 3, 7, UNCERTAIN], ['null, at the end', 3, null, UNCERTAIN],
  ])('%s: it stays stored, is not sent, and stops the call it may answer', async (_what, at, entry, wanted) => {
    const r = app();
    await r.approved('Paris');
    expect(await r.entries()).toHaveLength(3);
    await r.insert(at, entry);
    expect((await r.session.thread().messages())[at]).toEqual({ position: 0, message: { type: 'harness_unreadable' }, runId: null, recordedAt: '' });
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');
    expect({ ran: r.ran, stored: await r.stored(), read: r.results(r.requests.at(-1)!) }).toEqual(wanted);
    expect(r.requests.slice(1).map((rows) => rows.map(({ type }) => type).slice(0, 3))).toEqual([['user', 'assistant', 'tool_result'], ['user', 'assistant', 'tool_result']]);
    expect(r.requests.flat().every((row) => ['user', 'assistant', 'tool_result'].includes(String(row.type)))).toBe(true);
    const now = await r.entries();
    expect(now[at]).toEqual(entry);
    const positions = now.filter((_one, place) => place !== at).map((one) => (one as JsonObject).position);
    expect(positions).toEqual(positions.map((_position, place) => place + 1));
  });

  it('it took the place of a row: the next row gets a position of its own', async () => {
    const r = app();
    await r.session.thread().record([1, 2, 3, 4].map((n) => ({ type: 'user', content: `${n}` })));
    const now = await r.entries();
    await r.store.put(`${r.session.key()}:thread`, { messages: [now[0]!, 'lost', now[2]!, now[3]!] });
    expect((await r.session.thread().record([{ type: 'user', content: '5' }])).map(({ position }) => position)).toEqual([5]);
    expect((await r.session.thread().messages()).map(({ position }) => position)).toEqual([1, 0, 3, 4, 5]);
  });

  it('a chat that moves to a log keeps it, and the call does not run', async () => {
    const folder = await mkdtemp(join(tmpdir(), 'unreadable-'));
    try {
      const memory = app();
      await memory.approved('Paris');
      await memory.insert(3, 'lost');
      const r = app(new FileSessionStore(folder));
      await r.store.put(`${r.session.key()}:thread`, { messages: await memory.entries() });
      await r.agent.send(r.session, '');
      const rows = await r.session.thread().messages();
      expect({ ran: r.ran, kept: rows[3]!.message, stored: await r.stored() }).toEqual({ ran: [], kept: { type: 'harness_unreadable', entry: 'lost' }, stored: [] });
      expect(new Set(rows.filter(({ position }) => position !== 0).map(({ position }) => position)).size).toBe(rows.length - 1);
    } finally {
      await rm(folder, { recursive: true, force: true });
    }
  });
});
