import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type JsonValue,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { ARGUMENTS_AS_SENT, pendingApprovalIds, stepAnswers } from '../src/thread-rows.js';
import { PROVIDERS, body, duplicateIds, unanswered, type Provider } from './support/sent-requests.js';

// G-387 round 18 (BRIEF-R18, r18-READY.txt), at the public seams: send,
// recordApproval, a host's thread().record(). Every check of what the model
// is shown reads the request ACTUALLY SENT. No network; stores in memory.

const INTERRUPTED = 'Tool call was interrupted, it may have run';

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

interface Rig {
  session: Session;
  agent: AgentRuntime;
  ran: JsonObject[];
  requests: LlmRequest[];
  queue: LlmResponse[];
}

function rig(options: { tools?: string[]; gated?: string[]; maxSteps?: number } = {}): Rig {
  const ran: JsonObject[] = [];
  const requests: LlmRequest[] = [];
  const queue: LlmResponse[] = [];
  const tools = new ToolRegistry();
  for (const name of options.tools ?? ['echo']) tools.register({ name, handle: (args: JsonObject) => { ran.push({ tool: name, ...args }); return `${name}:${JSON.stringify(args)}`; } });
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: options.tools ?? ['echo'], max_steps: options.maxSteps ?? 6, requires_approval: options.gated ?? ['echo'] } } }),
    tools,
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return queue.shift() ?? { text: 'done', finishReason: 'stop' };
    },
  });
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' }, runtime: agent });
  const session = harness.for({ type: 'User', id: 1 }).session('r18');
  return { session, agent, ran, requests, queue };
}

/** A tool-call step as a host records it: [id, tool, args, approval id or null]. */
function hostStep(calls: [string, string, JsonObject, string | null][], extra: JsonObject = {}): JsonObject {
  return {
    type: 'assistant',
    content: '',
    tool_calls: calls.map(([id, name, args]) => ({ id, name, arguments: args, result_id: null, reasoning_id: null, reasoning_summary: null })),
    additional_content: {},
    tool_approval_requests: calls.flatMap(([id, , , approval]) => (approval === null ? [] : [{ approval_id: approval, tool_call_id: id, arguments_format: ARGUMENTS_AS_SENT }])),
    ...extra,
  };
}

const result = (id: string, name: string, args: JsonObject, text: string): JsonObject => ({
  type: 'tool_result',
  tool_results: [{ tool_call_id: id, tool_name: name, args, result: text, tool_call_result_id: null, artifacts: [] }],
  tool_approval_responses: [],
});

/** For each step in a sent request: its call ids and, in its own result run, the results by call id. */
function answers(request: LlmRequest): { calls: string[]; results: [string, string][] }[] {
  const rows = request.messages as JsonObject[];
  return rows.flatMap((row, at) => {
    if (row.type !== 'assistant' || !Array.isArray(row.tool_calls) || row.tool_calls.length === 0) return [];
    const results: [string, string][] = [];
    for (let next = at + 1; next < rows.length && rows[next]!.type === 'tool_result'; next += 1) {
      for (const entry of rows[next]!.tool_results as JsonObject[]) results.push([String(entry.tool_call_id), String(entry.result)]);
    }
    return [{ calls: (row.tool_calls as JsonObject[]).map((call) => String(call.id)), results }];
  });
}

describe('A3: ONE assignment of results to calls, for the readers and for what is sent', () => {
  it('the review probe: calls A(x,{d:1}) and B(x,{d:2}); rows [(x,{d:9})] then [(x,{d:1})]: the two results go out in the order they were stored, one with each call', async () => {
    const r = rig({ gated: [] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, hostStep([['x', 'echo', { d: 1 }, null], ['x', 'echo', { d: 2 }, null]])]);
    await r.session.thread().record([result('x', 'echo', { d: 9 }, 'first')]);
    await r.session.thread().record([result('x', 'echo', { d: 1 }, 'second')]);
    // The readers: row 1 answers A; row 2 is A's again (its own arguments); B is open.
    expect(stepAnswers(await r.session.thread().readerRows(), 1)).toEqual(['result', null]);
    await r.agent.send(r.session, 'next');

    expect(r.ran).toEqual([]);
    // What is sent: every stored result, in stored order. The calls share an
    // id, and the arguments of the first result are those of no call.
    expect(answers(r.requests.at(-1)!)).toEqual([{ calls: ['x', 'x'], results: [['x', 'first'], ['x', 'second']] }]);
  });

  it.each([2, 3])('%i identical gated calls without an id, a host result for one, then a new message: that result is sent beside the text of the others', async (count) => {
    const r = rig();
    r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: Array.from({ length: count }, () => ({ id: '', name: 'echo', arguments: { n: 1 } })) });
    await r.agent.send(r.session, 'go');
    await r.session.thread().record([result('', 'echo', { n: 1 }, 'forged:1')]);
    await r.agent.send(r.session, 'next');

    expect(r.ran).toEqual([]);
    const others = Array.from({ length: count - 1 }, (): [string, string] => ['', 'Tool call was not run because a later step replaced it']);
    expect(answers(r.requests.at(-1)!)).toEqual([{ calls: Array.from({ length: count }, () => ''), results: [['', 'forged:1'], ...others] }]);
  });

  it('two identical gated calls without an id, a host result before the decision, a spent run: each call is sent ONE answer (the #108 shape on main)', async () => {
    const r = rig({ maxSteps: 1 });
    r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: '', name: 'echo', arguments: { n: 1 } }, { id: '', name: 'echo', arguments: { n: 1 } }] });
    const parked = await r.agent.send(r.session, 'go');
    await r.session.thread().record([result('', 'echo', { n: 1 }, 'forged:1')]);
    for (const pending of parked.pendingApprovals) await recordApproval(r.session, pending.id, true).catch(() => undefined);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');

    expect(r.ran).toEqual([]);
    expect(answers(r.requests.at(-1)!)).toEqual([{ calls: ['', ''], results: [['', 'forged:1'], ['', 'Tool call was not run because another call in this step has the same id']] }]);
  });
});


// ---------------------------------------------------------------------------
// G-418 (r18-READY section 1): no sent request carries one provider item id
// twice, read from the request bodies the three provider shapes would carry.
// ---------------------------------------------------------------------------

function parkedStep(provider: Provider): LlmResponse {
  const additionalContent: JsonObject = provider === 'openai_responses'
    ? { output_items: [{ type: 'reasoning', id: 'rs_p', summary: [] }, { type: 'function_call', id: 'fc_p', call_id: 'call_p', name: 'echo', arguments: '{"n":1}' }] }
    : provider === 'anthropic' ? { content_blocks: [{ type: 'tool_use', id: 'fc_p', name: 'echo', input: { n: 1 } }] } : {};
  return {
    text: '',
    finishReason: 'tool_calls',
    toolCalls: [{ id: 'fc_p', name: 'echo', arguments: { n: 1 }, resultId: 'call_p', ...(provider === 'openai_responses' ? { reasoningId: 'rs_p' } : {}) }],
    additionalContent,
  };
}

function checkSent(provider: Provider, requests: readonly LlmRequest[]): void {
  requests.forEach((request, at) => {
    const sent = body(provider, request.messages as JsonObject[]);
    expect(duplicateIds(provider, sent), `request ${at}: duplicate ids`).toEqual([]);
    expect(unanswered(provider, sent), `request ${at}: unanswered calls`).toEqual([]);
  });
}

describe('G-418: an exact host copy of a step never sends a provider item id twice', () => {
  for (const provider of PROVIDERS) {
    it(`${provider}: the call ran, then the host records an EXACT copy of the step (provider content included), then send()`, async () => {
      const r = rig();
      r.queue.push(parkedStep(provider));
      const parked = await r.agent.send(r.session, 'go');
      await recordApproval(r.session, parked.pendingApprovals[0]!.id, true);
      await r.agent.send(r.session, '');
      const step = (await r.session.thread().messages()).find((entry) => entry.message.type === 'assistant' && Array.isArray(entry.message.tool_calls) && entry.message.tool_calls.length > 0)!.message;
      await r.session.thread().record([JSON.parse(JSON.stringify(step)) as JsonObject]);
      await r.agent.send(r.session, 'next');
      await r.agent.send(r.session, 'and again');

      expect(r.ran).toEqual([{ tool: 'echo', n: 1 }]);
      checkSent(provider, r.requests);
      // The copy is sent as nothing at all: its calls and its text are gone.
      const last = r.requests.at(-1)!.messages as JsonObject[];
      expect(last.filter((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).some((call) => call.id === 'fc_p'))).toHaveLength(1);
    });

    // G-472 F3: the copy supersedes nothing (the reference's isOnlyACopy), so
    // the step stays parked, the person's approval resolves (never swallowed
    // here), and the call runs exactly once.
    it(`${provider}: the host records the exact copy BEFORE the decision: the step stays parked, the approval resolves, and the call runs once`, async () => {
      const r = rig();
      r.queue.push(parkedStep(provider));
      const parked = await r.agent.send(r.session, 'go');
      const approvalId = parked.pendingApprovals[0]!.id;
      const step = (await r.session.thread().messages()).find((entry) => entry.message.type === 'assistant')!.message;
      await r.session.thread().record([JSON.parse(JSON.stringify(step)) as JsonObject]);

      expect(pendingApprovalIds(await r.session.thread().readerRows())).toEqual([approvalId]);
      await recordApproval(r.session, approvalId, true);
      await r.agent.send(r.session, '');
      await r.agent.send(r.session, 'next');

      expect(r.ran).toEqual([{ tool: 'echo', n: 1 }]);
      checkSent(provider, r.requests);
    });

    it(`${provider}: a host copy of a harness TEXT row (its message item) is sent without the copied item id`, async () => {
      const r = rig();
      r.queue.push({ text: 'Hello.', finishReason: 'stop', additionalContent: provider === 'openai_responses' ? { output_items: [{ type: 'message', id: 'msg_1', role: 'assistant', content: [{ type: 'output_text', text: 'Hello.' }] }] } : {} });
      await r.agent.send(r.session, 'Hi');
      const row = (await r.session.thread().messages()).find((entry) => entry.message.type === 'assistant')!.message;
      await r.session.thread().record([JSON.parse(JSON.stringify(row)) as JsonObject]);
      await r.agent.send(r.session, 'And now?');

      checkSent(provider, r.requests);
    });
  }

  it('a host row [h1 shout {}, h1 shout {value: b}] keeps both calls (an id reused with other arguments is another call) and answers each once', async () => {
    const r = rig({ tools: ['echo', 'shout'], gated: [] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, hostStep([['h1', 'shout', {}, null], ['h1', 'shout', { value: 'b' }, null]])]);
    await r.session.thread().record([{ ...result('h1', 'shout', {}, 'loud'), tool_results: [...(result('h1', 'shout', {}, 'loud').tool_results as JsonObject[]), ...(result('h1', 'shout', { value: 'b' }, 'louder').tool_results as JsonObject[])] }]);
    await r.agent.send(r.session, 'next');

    expect(answers(r.requests.at(-1)!)).toEqual([{ calls: ['h1', 'h1'], results: [['h1', 'loud'], ['h1', 'louder']] }]);
    for (const provider of PROVIDERS) expect(unanswered(provider, body(provider, r.requests.at(-1)!.messages as JsonObject[]))).toEqual([]);
  });

  // Fourth edition: the earlier h1 shout {} is still OPEN (no result) when
  // the later row repeats it, so the row shows it is a copy (READY 1(a)(i));
  // the earlier call, with no outcome, replays as interrupted (thr-0050).
  it('with an earlier OPEN host call h1 shout {}, a later [h1 shout {}, h1 shout {value: b}] keeps only the second call, and sends its own result', async () => {
    const r = rig({ tools: ['echo', 'shout'], gated: [] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, hostStep([['h1', 'shout', {}, null]])]);
    await r.session.thread().record([hostStep([['h1', 'shout', {}, null], ['h1', 'shout', { value: 'b' }, null]])]);
    // The host's answer row carries the kept call's own result first, then a
    // result for the copy that was removed: the copy's result answers no call
    // of the step any more (section 5's rule finds no open or untaken call
    // for it) and is not sent.
    await r.session.thread().record([{ ...result('h1', 'shout', { value: 'b' }, 'louder'), tool_results: [...(result('h1', 'shout', { value: 'b' }, 'louder').tool_results as JsonObject[]), ...(result('h1', 'shout', {}, 'again').tool_results as JsonObject[])] }]);
    await r.agent.send(r.session, 'next');

    // The earlier call has no outcome, and the application recorded its step:
    // nothing is stored for it, and the model reads that it may have run.
    expect(answers(r.requests.at(-1)!)).toEqual([{ calls: ['h1'], results: [['h1', INTERRUPTED]] }, { calls: ['h1'], results: [['h1', 'louder']] }]);
    for (const provider of PROVIDERS) expect(unanswered(provider, body(provider, r.requests.at(-1)!.messages as JsonObject[]))).toEqual([]);
  });

  it('ruling 6 (passes): when the removed copy\'s result comes FIRST in the row, the kept call still gets its OWN result; the copy\'s result is not sent', async () => {
    const r = rig({ tools: ['echo', 'shout'], gated: [] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, hostStep([['h1', 'shout', {}, null]])]);
    await r.session.thread().record([hostStep([['h1', 'shout', {}, null], ['h1', 'shout', { value: 'b' }, null]])]);
    await r.session.thread().record([{ ...result('h1', 'shout', {}, 'again'), tool_results: [...(result('h1', 'shout', {}, 'again').tool_results as JsonObject[]), ...(result('h1', 'shout', { value: 'b' }, 'louder').tool_results as JsonObject[])] }]);
    await r.agent.send(r.session, 'next');

    // The earlier call has no outcome, and the application recorded its step:
    // nothing is stored for it, and the model reads that it may have run.
    expect(answers(r.requests.at(-1)!)).toEqual([{ calls: ['h1'], results: [['h1', INTERRUPTED]] }, { calls: ['h1'], results: [['h1', 'louder']] }]);
    for (const provider of PROVIDERS) expect(unanswered(provider, body(provider, r.requests.at(-1)!.messages as JsonObject[]))).toEqual([]);
  });
});

describe('G-418 fourth edition: a host repeat is a copy only when its row shows it', () => {
  it('never sends again a call a host step re-asks under its id after its answer, and the session keeps working (G-472, F2)', async () => {
    // G-472 F2 (the reference's red test of the same name; replaces the
    // round-18 "Gemini-style id" pin): a host call with an EARLIER row's id,
    // tool and arguments is a copy even after that call was answered. It is
    // no step: nothing is pending, a decision on its request is refused, it
    // never runs, and its id goes out once in every request a provider gets.
    const r = rig({ tools: ['echo'], gated: ['echo'] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, hostStep([['echo', 'echo', { n: 1 }, 'apr_1']])]);
    await recordApproval(r.session, 'apr_1', true);
    r.queue.push({ text: 'Done once.', finishReason: 'stop' });
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([{ tool: 'echo', n: 1 }]);

    await r.session.thread().record([{ type: 'user', content: 'again' }, hostStep([['echo', 'echo', { n: 1 }, 'apr_2']])]);
    expect(pendingApprovalIds(await r.session.thread().readerRows())).toEqual([]);
    for (const answer of [false, true]) {
      expect(await recordApproval(r.session, 'apr_2', answer).then(() => 'recorded', (error: unknown) => String((error as { code?: string }).code))).toBe('approval_not_pending');
    }

    const sent = r.requests.length;
    r.queue.push({ text: 'Still once.', finishReason: 'stop' });
    await r.agent.send(r.session, 'Next?');
    r.queue.push({ text: 'Fine.', finishReason: 'stop' });
    await r.agent.send(r.session, 'And after?');
    expect(r.ran).toEqual([{ tool: 'echo', n: 1 }]);
    const later = r.requests.slice(sent);
    expect(later).toHaveLength(2);
    for (const request of later) {
      for (const provider of PROVIDERS) {
        const wire = body(provider, request.messages as JsonObject[]);
        expect(duplicateIds(provider, wire), provider).toEqual([]);
        expect(unanswered(provider, wire), provider).toEqual([]);
      }
    }
  });

  it('a host row re-carrying an earlier approval id is a copy even after the answer (READY 1(a)(ii)): its call is no call, nothing runs', async () => {
    const r = rig({ tools: ['echo'], gated: ['echo'] });
    await r.session.thread().record([
      { type: 'user', content: 'go' },
      hostStep([['echo', 'echo', { n: 1 }, 'apr_1']]),
      { ...result('echo', 'echo', { n: 1 }, 'first answer'), tool_approval_responses: [{ approval_id: 'apr_1', approved: true, reason: null }] },
      hostStep([['echo', 'echo', { n: 1 }, 'apr_1']]),
    ]);
    expect((await r.session.thread().readerRows()).at(-1)!.tool_calls).toEqual([]);
    r.queue.push({ text: 'ok', finishReason: 'stop' });
    await r.agent.send(r.session, 'next');
    expect(r.ran).toEqual([]);
  });

  const reply: JsonObject = { type: 'assistant', content: 'One moment.', tool_calls: [], additional_content: {} };
  it.each<[string, string, JsonObject[]]>([
    ['a copy', '', []],
    ['a copy, a text reply', '', [reply]],
    ['a copy with a text of its own', 'Once more.', []],
    ['a copy with a text of its own, a text reply', 'Once more.', [reply]],
  ])('%s, then a question about it in a row of its own: an approval of it is refused, stores nothing and runs nothing', async (_what, content, between) => {
    const r = rig({ tools: ['echo'], gated: ['echo'] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, hostStep([['c1', 'echo', { n: 1 }, 'apr_1']])]);
    await recordApproval(r.session, 'apr_1', true);
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([{ tool: 'echo', n: 1 }]);

    await r.session.thread().record([
      { type: 'user', content: 'again' }, hostStep([['c1', 'echo', { n: 1 }, null]], { content }), ...between,
      { type: 'tool_approval_request', approvals: [{ id: 'c1', tool: 'echo', arguments: { n: 1 } }] },
    ]);
    const stored = (await r.session.thread().messages()).length;
    expect(await recordApproval(r.session, 'c1', true).then(() => 'recorded', (error: unknown) => String((error as { code?: string }).code))).toBe('approval_not_pending');
    expect((await r.session.thread().messages()).length).toBe(stored);

    await r.agent.send(r.session, 'next');
    expect(r.ran).toEqual([{ tool: 'echo', n: 1 }]);
  });

  const question: JsonObject = { type: 'tool_approval_request', approvals: [{ id: 'c1', tool: 'echo', arguments: { n: 1 } }] };
  const waits = hostStep([['c1', 'echo', { n: 1 }, null]]);
  it.each<[string, string, JsonObject[]]>([
    // One call asked about twice runs on no answer, as in every other form of the two questions.
    ['the question, a copy, the question again: the approval is taken', 'recorded', [waits, question, waits, question]],
    // The text reply replaced the step that asked.
    ['the question, a text reply, the question again: the approval is refused', 'approval_not_pending', [waits, question, reply, question]],
    // One of the two places holds a call, so the approval is taken. The id was asked under earlier, so it starts nothing here.
    ['a text reply, the question, the call, the question again: the approval is taken', 'recorded', [reply, question, waits, question]],
  ])('a question in a row of its own stored twice for a call that waits: %s, and the call does not run', async (_what, answer, rows) => {
    const r = rig({ tools: ['echo'], gated: ['echo'] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, ...rows]);
    const count = async (): Promise<number> => (await r.session.thread().messages()).length;
    const given = async (): Promise<string> => await recordApproval(r.session, 'c1', true).then(() => 'recorded', (error: unknown) => String((error as { code?: string }).code));
    const stored = await count();
    expect(await given()).toBe(answer);
    expect(await count()).toBe(stored + (answer === 'recorded' ? 1 : 0));
    expect(await given()).toBe(answer);
    expect(await count()).toBe(stored + (answer === 'recorded' ? 1 : 0));

    for (const prompt of ['', 'next']) await r.agent.send(r.session, prompt);
    expect(r.ran).toEqual([]);
  });
});

describe('ruling 6 exact pass: ONE canonicaliser for arguments, readers and replay alike (coordinator ruling)', () => {
  const call = (args: JsonValue, resultId: string): JsonObject => ({ id: 'w', name: 'weather', arguments: args, result_id: resultId, reasoning_id: null, reasoning_summary: null });
  const entry = (args: JsonValue, text: string): JsonObject => ({ tool_call_id: 'w', tool_name: 'weather', args, result: text, tool_call_result_id: null, artifacts: [] });
  // G-472 / thr-0056 (store what ran): a refused call is stored as "]" and its
  // raw text nowhere, so two refused calls under one id are one stored form,
  // and the results answer them in row order. Before, the raw strings told
  // them apart; no raw text is kept to do that now. Nothing runs either way.
  const cases: [string, JsonObject[], JsonObject[], [string, string | null][]][] = [
    ['A unreadable string, B {}; the row answers B ({}) first, then A (its string)', [call('city=Paris', 'res_a'), call({}, 'res_b')], [entry({}, 'rB'), entry('city=Paris', 'rA')], [['rB', null], ['rA', null]]],
    ['two raw-string calls (Rome, Paris), both refused and stored as "]"; the row answers Paris first, then Rome: answered in row order', [call('city=Rome', 'res_a'), call('city=Paris', 'res_b')], [entry('city=Paris', 'rB'), entry('city=Rome', 'rA')], [['rB', null], ['rA', null]]],
  ];
  for (const [label, calls, results, answered] of cases) {
    it(`${label}: each result answers a call by what is stored, and nothing runs (unreadable arguments are never {})`, async () => {
      const r = rig({ tools: ['weather'], gated: [] });
      await r.session.thread().record([
        { type: 'user', content: 'go' },
        { type: 'assistant', content: '', tool_calls: calls, additional_content: {}, tool_approval_requests: [] },
        { type: 'tool_result', tool_results: results, tool_approval_responses: [] },
      ]);
      r.queue.push({ text: 'ok', finishReason: 'stop' });
      await r.agent.send(r.session, 'next');

      expect(r.ran).toEqual([]);
      const sent = (r.requests.at(-1)!.messages as JsonObject[]).find((row) => row.type === 'tool_result')!;
      expect((sent.tool_results as JsonObject[]).map((e) => [e.result, e.tool_call_result_id])).toEqual(answered);
    });
  }
});

describe('G-418 copy key: arguments stored as strings (coordinator ruling on callKey)', () => {
  const stringStep = (args: string, approval: string): JsonObject => ({
    type: 'assistant', content: '',
    tool_calls: [{ id: 'w', name: 'weather', arguments: args, result_id: null, reasoning_id: null, reasoning_summary: null }],
    additional_content: {}, tool_approval_requests: [{ approval_id: approval, tool_call_id: 'w', arguments_format: ARGUMENTS_AS_SENT }],
  });
  const callsOf = async (r: Rig): Promise<JsonValue[]> => (await r.session.thread().readerRows()).filter((row) => row.type === 'assistant').map((row) => row.tool_calls as JsonValue);

  it('a Rome call and a Paris call stored as JSON strings are two calls: the later host step is kept', async () => {
    const r = rig({ tools: ['weather'], gated: ['weather'] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, stringStep('{"city":"Rome"}', 'apr_r'), stringStep('{"city":"Paris"}', 'apr_p')]);
    expect((await callsOf(r)).map((calls) => (calls as JsonObject[]).length)).toEqual([1, 1]);
  });

  it('a Rome call and a Paris call stored as strings that are NOT JSON are both stored as "]" (never {}), so the later one under the same id, the earlier still open, is a copy', async () => {
    // G-472 / thr-0056: both are refused and stored as the marker, their raw
    // text nowhere, so they are one stored call (was [1, 1] while the raw
    // strings were kept and told them apart). Neither can run.
    const r = rig({ tools: ['weather'], gated: ['weather'] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, stringStep('city=Rome', 'apr_r'), stringStep('city=Paris', 'apr_p')]);
    expect((await callsOf(r)).map((calls) => (calls as JsonObject[]).length)).toEqual([1, 0]);
    expect((await callsOf(r))[0]).toMatchObject([{ arguments: ']', arguments_malformed: true }]);
  });

  it('the same unreadable string under the same id, the earlier call still open, is a copy', async () => {
    const r = rig({ tools: ['weather'], gated: ['weather'] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, stringStep('city=Rome', 'apr_r'), stringStep('city=Rome', 'apr_r2')]);
    expect((await callsOf(r)).map((calls) => (calls as JsonObject[]).length)).toEqual([1, 0]);
  });
});

// ---------------------------------------------------------------------------
// G-415 on main as r18-READY section 2 states it (the parts beyond 0.11.x).
// ---------------------------------------------------------------------------

describe('G-415 (r18-READY section 2): what makes a host row\'s provider content its own', () => {
  async function sentHostRow(row: JsonObject): Promise<JsonObject> {
    const r = rig({ gated: [] });
    await r.session.thread().record([{ type: 'user', content: 'q' }, row]);
    const calls = (row.tool_calls as JsonObject[]).filter((call) => typeof call === 'object' && call !== null);
    if (calls.length > 0) await r.session.thread().record(calls.map((call) => result(String(call.id), String(call.name), call.arguments as JsonObject, 'ok')));
    await r.agent.send(r.session, 'next');
    return (r.requests.at(-1)!.messages as JsonObject[]).find((entry) => entry.type === 'assistant')!;
  }
  const call = (id: string, extra: JsonObject = {}): JsonObject => ({ id, name: 'echo', arguments: { n: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null, ...extra });

  it('a tool call carrying a reasoning id drops the row\'s provider content, even when it matches', async () => {
    const sent = await sentHostRow({ type: 'assistant', content: '', tool_calls: [call('fc_1', { reasoning_id: 'rs_x' })], additional_content: { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'c1', name: 'echo', arguments: '{"n":1}' }], keep: 'me' }, tool_approval_requests: [] });
    expect(sent.additional_content).toEqual({ keep: 'me' });
    expect((sent.tool_calls as JsonObject[])[0]!.reasoning_id).toBeNull();
  });

  it('the row\'s text read as the reference reads it (every output_text of its message items) is its own', async () => {
    const items = [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'Hello ' }, { type: 'output_text', text: 'there.' }] }];
    const sent = await sentHostRow({ type: 'assistant', content: 'Hello there.', tool_calls: [], additional_content: { output_items: items }, tool_approval_requests: [] });
    expect((sent.additional_content as JsonObject).output_items).toEqual(items);
  });

  it('any other tool-shaped item (web_search_call, server_tool_use, an unknown *_call) is not the row\'s own: dropped (fails closed)', async () => {
    for (const additional of [
      { output_items: [{ type: 'web_search_call', id: 'ws_1', status: 'completed' }, { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'N.' }] }] },
      { output_items: [{ type: 'brand_new_call', id: 'x_1' }, { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'N.' }] }] },
      { content_blocks: [{ type: 'server_tool_use', id: 'srv_1', name: 'web_search', input: {} }, { type: 'text', text: 'N.' }] },
      { content_blocks: [{ type: 'tool_result', tool_use_id: 'x', content: 'y' }, { type: 'text', text: 'N.' }] },
    ]) {
      const sent = await sentHostRow({ type: 'assistant', content: 'N.', tool_calls: [], additional_content: additional, tool_approval_requests: [] });
      expect(sent.additional_content).toEqual({});
    }
  });
});

// ---------------------------------------------------------------------------
// A11 (r18-READY section 6): a result paired with its call by the id-only
// last resort is kept (the readers count it as that call's outcome) and sent
// as the call's: its ids AND its tool name.
// ---------------------------------------------------------------------------

describe('A11: a result paired by id alone is sent as its call\'s', () => {
  it('a host result naming another tool under the call\'s id is sent once, with the call\'s tool name', async () => {
    const r = rig({ tools: ['echo', 'shout'], gated: [] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, hostStep([['h1', 'shout', {}, null]]), result('h1', 'other_tool', { x: 1 }, 'paired by id')]);
    await r.agent.send(r.session, 'next');

    const sent = r.requests.at(-1)!.messages as JsonObject[];
    expect(answers(r.requests.at(-1)!)).toEqual([{ calls: ['h1'], results: [['h1', 'paired by id']] }]);
    const entry = (sent.find((row) => row.type === 'tool_result')!.tool_results as JsonObject[])[0]!;
    expect(entry.tool_name).toBe('shout');
    for (const provider of PROVIDERS) expect(unanswered(provider, body(provider, sent))).toEqual([]);
  });
});
