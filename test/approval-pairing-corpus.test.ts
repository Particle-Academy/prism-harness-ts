import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordDecisions,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';
import { ARGUMENTS_AS_SENT, assistantRow, toolResultEntry, toolResultRow } from '../src/thread-rows.js';
import { body } from './support/sent-requests.js';

/**
 * The cross-language approval-pairing corpus (harness-approval-pairing, G-392).
 *
 * Every row's `expected` was written by hand before any language ran. This
 * runner drives the real runtime offline with a fake model client: the first
 * reply is the row's calls, each under the row's id, and every later reply is
 * the text `done`. `echo` is gated by mode and `free` is not. Each round
 * decides the listed approvals with one recordDecisions() call, then resumes
 * once with an empty prompt; a decision the harness refuses is swallowed.
 * `decided` (0.2.0) is the decision the thread recorded for each approval.
 * `outcomes` / `later_outcomes` are read BY SEGMENT (round 13b): a step's
 * results are the tool_result rows after it and before the next assistant
 * row with tool calls.
 */
interface PairingCase {
  id: string;
  title: string;
  calls: { id: string; name: string; args: JsonObject }[];
  rounds: [number, boolean][][];
  /** DECISION B (0.2.0): what supersedes the parked step, after the park and before the rounds. */
  supersede?: 'assistant_tool_step' | 'assistant_text' | 'user' | 'user_owning_run_id' | 'new_message' | 'new_message_failed' | 'altered_copy' | 'altered_copy_after_approval' | 'host_result' | 'denial_after_run' | 'concurrent_user' | 'concurrent_text'
    | 'approved_in_window' | 'denied_in_window' | 'denied_before_run' | 'unsupplied_at_park_resume' | 'unsupplied_at_park_new_message'
    | 'unsupplied_after_copy_resume';
  /**
   * SEGMENT OWNERSHIP (0.2.0, round 13b): a later step a host records after
   * the park, each echo call asking its own approval (`apr_later_<k>`, k
   * counting the step's echo calls), then ONE host-recorded result row right
   * after it; its `rounds` are decided before the row's, then `resumes`
   * empty-prompt resumes.
   */
  later?: {
    calls: { id: string; name: string; args: JsonObject }[];
    result: { id: string; name: string; args: JsonObject; result: string; approved: number[] };
    rounds: [number, boolean][][];
    resumes: number;
  };
  expected: unknown;
}

const CORPUS_TEXT = readFileSync(new URL('./fixtures/harness-approval-pairing.json', import.meta.url), 'utf8');
// prism-parity 158557f (suites/harness-approval-pairing/cases.json), line
// endings as LF: its bytes, and the rows it holds, so a row that goes
// missing fails here rather than passing unnoticed.
const CORPUS_SHA256 = '166b58bf11aaae5260be2f1bd519779b4c641341d30d1026dc46c5bc8f08ac36';
const CORPUS_IDS = Array.from({ length: 35 }, (_, k) => `apr-${String(k + 1).padStart(4, '0')}`);
const corpus = JSON.parse(CORPUS_TEXT) as { cases: PairingCase[] };

/** An in-memory store that declares itself durable, for an offline run. */
class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

/**
 * 0.7.0 (round 18, A20/A14): a host decides every approval of the parking
 * step IN THE WINDOW, after the step is stored and before the turn returns.
 * The reference records it at RunFinished of the parking send; this port's
 * turn reads what is still pending once, under the thread lock, after its
 * step, so the decision is recorded just before that read: at the first
 * thread lock taken after the step with approval requests is stored.
 */
class WindowStore extends DurableMemory {
  #ids: string[] | null = null;
  decide: ((ids: string[]) => Promise<void>) | null = null;

  override async put(key: string, payload: JsonObject, ttlSeconds?: number | null): Promise<void> {
    await super.put(key, payload, ttlSeconds);
    if (this.decide === null || !key.endsWith(':thread') || !Array.isArray(payload.messages)) return;
    const last = (payload.messages.at(-1) as JsonObject | undefined)?.message as JsonObject | undefined;
    const requests = Array.isArray(last?.tool_approval_requests) ? last.tool_approval_requests as JsonObject[] : [];
    if (requests.length > 0) this.#ids = requests.map((request) => String(request.approval_id));
  }

  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds?: number, waitSeconds?: number): Promise<T> {
    const ids = this.#ids;
    const decide = this.decide;
    if (ids !== null && decide !== null && key.endsWith(':thread')) {
      this.#ids = null;
      this.decide = null;
      await decide(ids);
    }
    return super.withLock(key, callback, ttlSeconds, waitSeconds);
  }
}

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

async function record(row: PairingCase): Promise<unknown> {
  const ran: number[] = [];
  let free = 0;
  // 0.6.0 (round 17): a host row written WHILE the first echo call runs, once.
  let during: (() => Promise<unknown>) | null = null;
  // 0.9.0 (G-493): no source supplies echo when the step parks; it is
  // registered only after the step's approvals are decided.
  const afterCopy = row.supersede === 'unsupplied_after_copy_resume';
  const unsupplied = row.supersede === 'unsupplied_at_park_resume' || row.supersede === 'unsupplied_at_park_new_message' || afterCopy;
  const tools = new ToolRegistry().register({ name: 'free', handle: () => { free += 1; return 'free ok'; } });
  const registerEcho = (): void => {
    tools.register({ name: 'echo', handle: async (args: JsonObject) => {
      ran.push(Number(args.n));
      const hook = during;
      during = null;
      if (hook !== null) await hook();
      return 'ok';
    } });
  };
  if (!unsupplied) registerEcho();
  const modes = new ModeRegistry({
    default: 'guarded',
    modes: { guarded: { system_prompt: 'Careful.', tools: ['echo', 'free'], max_steps: 6, requires_approval: ['echo'] } },
  });
  let step = 0;
  const sent: LlmRequest[] = [];
  const client = async (request: LlmRequest): Promise<LlmResponse> => {
    sent.push(request);
    step += 1;
    // apr-0023 (0.3.0): the provider fails the new message's request.
    if (step === 2 && row.supersede === 'new_message_failed') throw new Error('The provider is unavailable (scripted).');
    return step === 1 && !unsupplied
      ? { text: '', finishReason: 'tool_calls', toolCalls: row.calls.map((call) => ({ id: call.id, name: call.name, arguments: call.args })) }
      : { text: 'done', finishReason: 'stop' };
  };
  const durable = new WindowStore();
  const inWindow = row.supersede === 'approved_in_window' || row.supersede === 'denied_in_window';
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), durable: () => durable },
    stores: { ephemeral: 'memory', durable: 'durable' },
  });
  const session = harness.for({ type: 'User', id: 1 }).session('corpus');
  const runtime = new AgentRuntime({ client, modes, tools });

  if (inWindow) {
    durable.decide = async (ids) => { await recordDecisions(session, ids.map((approvalId) => ({ approvalId, approved: row.supersede === 'approved_in_window' }))); };
  }
  const parked = await runtime.send(session, 'go');
  // In the window the approvals are decided before the turn returns: the
  // decided ones are read from the stored step, in issue order.
  // 0.9.0 (G-493): a host records the step through the session's thread,
  // one approval request per call (`apr_<call id>`).
  // apr-0035: first an answered call to `free` (f1, no arguments), and the
  // step carries an EXACT COPY of it first, which every reader drops.
  const copied = { id: 'f1', name: 'free', arguments: {} };
  if (afterCopy) {
    await session.thread().record([
      { type: 'user', content: 'Free first.' },
      assistantRow('', [copied], {}, []),
      toolResultRow([toolResultEntry(copied, 'free ok')]),
      { type: 'user', content: 'Now echo.' },
    ]);
  }
  if (unsupplied) {
    await session.thread().record([assistantRow('', [...(afterCopy ? [copied] : []), ...row.calls.map((call) => ({ id: call.id, name: call.name, arguments: call.args }))], {},
      row.calls.map((call) => ({ approval_id: `apr_${call.id}`, tool_call_id: call.id, arguments_format: ARGUMENTS_AS_SENT })))]);
  }
  const pending = unsupplied
    ? row.calls.map((call) => ({ id: `apr_${call.id}`, toolCallId: call.id }))
    : inWindow
    ? ((await session.thread().messages()).map((entry) => entry.message).find((message) => Array.isArray(message.tool_approval_requests) && message.tool_approval_requests.length > 0)
      ?.tool_approval_requests as JsonObject[]).map((request) => ({ id: String(request.approval_id), toolCallId: String(request.tool_call_id) }))
    : parked.pendingApprovals;
  const turn = inWindow ? {
    awaiting_approval: parked.finishReason === 'awaiting_approval',
    pending: parked.pendingApprovals.length,
    decided_awaiting_resume: parked.decidedAwaitingResume,
    stopped_because: parked.stoppedBecause,
  } : undefined;
  if (inWindow) await runtime.send(session, '');
  // DECISION B (0.2.0): a row that supersedes the parked step, recorded by a
  // host (outside the run that owns the step), or a new message.
  if (row.supersede === 'assistant_tool_step') await session.thread().record([{ type: 'assistant', content: '', tool_calls: [{ id: 'later', name: 'free', arguments: {} }], tool_approval_requests: [] }]);
  if (row.supersede === 'assistant_text') await session.thread().record([{ type: 'assistant', content: 'A later answer.', tool_calls: [], tool_approval_requests: [] }]);
  if (row.supersede === 'user') await session.thread().record([{ type: 'user', content: 'A later message.' }]);
  // A caller passing the parked step's OWN run id: a run id a caller passes is always outside (UPDATE 3).
  if (row.supersede === 'user_owning_run_id') await session.thread().record([{ type: 'user', content: 'A later message.' }], parked.runId);
  if (row.supersede === 'new_message') await runtime.send(session, 'Something else.');
  // A new message whose turn then FAILS (G-404): it still supersedes, its message and denials one write before the request.
  if (row.supersede === 'new_message_failed') await runtime.send(session, 'Something else.').catch(() => undefined);
  // 0.4.0 (round 15): a host's copy of the step, each call's `n` + 100, the
  // SAME approval requests; after the park, or after every pending approval
  // was recorded approved (then one resume).
  if (row.supersede === 'altered_copy' || row.supersede === 'altered_copy_after_approval') {
    if (row.supersede === 'altered_copy_after_approval') await recordDecisions(session, pending.map((approval) => ({ approvalId: approval.id, approved: true })));
    await session.thread().record([{
      ...assistantRow('', row.calls.map((call) => ({ id: call.id, name: call.name, arguments: { ...call.args, n: Number(call.args.n) + 100 } })), {},
        pending.map((approval) => ({ approval_id: approval.id, tool_call_id: approval.toolCallId, arguments_format: ARGUMENTS_AS_SENT }))),
      harness_tool_names: ['echo', 'free'],
    }]);
    if (row.supersede === 'altered_copy_after_approval') await runtime.send(session, '');
  }
  // 0.5.0 (round 16): a host's result for the first echo call, after the
  // park and before the rounds (its approval is then not pending); or every
  // pending approval recorded approved, one resume, then a host's denial of
  // each (it never stands).
  if (row.supersede === 'host_result') {
    const call = row.calls.find((candidate) => candidate.name === 'echo')!;
    await session.thread().record([toolResultRow([toolResultEntry({ id: call.id, name: call.name, arguments: call.args }, 'host')])]);
  }
  if (row.supersede === 'denial_after_run') {
    await recordDecisions(session, pending.map((approval) => ({ approvalId: approval.id, approved: true })));
    await runtime.send(session, '');
    await session.thread().record([toolResultRow([], pending.map((approval) => ({ approval_id: approval.id, approved: false, reason: 'Too late.' })))]);
  }
  // 0.6.0 (round 17): every pending approval approved, one resume during
  // which the first echo call's run sees a host row recorded, then one more
  // turn with the prompt `later`.
  if (row.supersede === 'concurrent_user' || row.supersede === 'concurrent_text') {
    const message: JsonObject = row.supersede === 'concurrent_user'
      ? { type: 'user', content: 'A host row while the call runs.' }
      : { type: 'assistant', content: 'A host note while the call runs.', tool_calls: [], tool_approval_requests: [] };
    await recordDecisions(session, pending.map((approval) => ({ approvalId: approval.id, approved: true })));
    during = () => session.thread().record([message]);
    await runtime.send(session, '');
    await runtime.send(session, 'later');
  }
  // 0.8.0 (G-472, DENIAL WINS): every pending approval recorded approved
  // through the decision path, then denied through it, with no resume
  // between; then one resume.
  if (row.supersede === 'denied_before_run') {
    await recordDecisions(session, pending.map((approval) => ({ approvalId: approval.id, approved: true })));
    await recordDecisions(session, pending.map((approval) => ({ approvalId: approval.id, approved: false })));
    await runtime.send(session, '');
  }
  // 0.9.0 (G-493): every pending approval recorded approved through the
  // decision path with no resume, echo registered, then one resume or a new
  // message.
  if (unsupplied) {
    await recordDecisions(session, pending.map((approval) => ({ approvalId: approval.id, approved: true })));
    registerEcho();
    await runtime.send(session, row.supersede === 'unsupplied_at_park_new_message' ? 'Something else.' : '');
  }
  const later = row.later;
  const laterIds: string[] = [];
  if (later !== undefined) {
    const requests = later.calls.flatMap((call) => {
      if (call.name !== 'echo') return [];
      const id = `apr_later_${laterIds.length}`;
      laterIds.push(id);
      return [{ approval_id: id, tool_call_id: call.id, arguments_format: ARGUMENTS_AS_SENT }];
    });
    await session.thread().record([assistantRow('', later.calls.map((call) => ({ id: call.id, name: call.name, arguments: call.args })), {}, requests)]);
    const result = later.result;
    await session.thread().record([toolResultRow(
      [toolResultEntry({ id: result.id, name: result.name, arguments: result.args }, result.result)],
      result.approved.map((k) => ({ approval_id: laterIds[k]!, approved: true, reason: null })),
    )]);
  }
  // The code each round was refused with, or null (0.2.0, rows with
  // `supersede` or `later`): the later step's rounds first, then the row's.
  const refusals: (string | null)[] = [];
  // A resume the harness refuses (duplicate_tool_call_id: a stored result
  // contradicts its call where the call's id repeats in the request), in
  // order. Reported only when there is one; no corpus row records it yet.
  const resumeRefusals: string[] = [];
  const resume = async (): Promise<void> => {
    try {
      await runtime.send(session, '');
    } catch (error) {
      if (!(error instanceof HarnessError && error.code === 'duplicate_tool_call_id')) throw error;
      resumeRefusals.push(error.code);
    }
  };
  const rounds: [[number, boolean][], string[]][] = [
    ...(later?.rounds ?? []).map((round): [[number, boolean][], string[]] => [round, laterIds]),
    ...row.rounds.map((round): [[number, boolean][], string[]] => [round, pending.map((approval) => approval.id)]),
  ];
  for (const [round, ids] of rounds) {
    try {
      await recordDecisions(session, round.map(([index, approved]) => ({ approvalId: ids[index]!, approved })));
      refusals.push(null);
    } catch (error) {
      // A decision the harness refuses is swallowed; the round still resumes.
      if (!(error instanceof HarnessError && error.code === 'approval_not_pending')) throw error;
      refusals.push(error.code);
    }
    await resume();
  }
  for (let again = 0; again < (later?.resumes ?? 0); again += 1) await resume();

  // The decision the thread RECORDED for each approval the first step issued,
  // in issue order (0.2.0): the first answer, or null when none was recorded;
  // from 0.8.0, a later denial recorded before the call ran or started
  // revokes an approval (DENIAL WINS), so the denial is the decision.
  const recorded = new Map<string, boolean>();
  const outcomeSeen = new Set<string>();
  const callOf = new Map(pending.map((approval) => [approval.id, approval.toolCallId]));
  for (const { message } of await session.thread().messages()) {
    if (message.type !== 'tool_result') continue;
    for (const answer of (message.tool_approval_responses ?? []) as JsonObject[]) {
      if (typeof answer.approval_id !== 'string') continue;
      const id = answer.approval_id;
      const call = callOf.get(id);
      if (!recorded.has(id)) recorded.set(id, answer.approved === true);
      else if (recorded.get(id) === true && answer.approved !== true && (call === undefined || !outcomeSeen.has(call))) recorded.set(id, false);
    }
    for (const entry of (message.tool_results ?? []) as JsonObject[]) if (typeof entry.tool_call_id === 'string') outcomeSeen.add(entry.tool_call_id);
    const started = message.harness_started as JsonObject | undefined;
    if (started !== undefined && started !== null && typeof started.tool_call_id === 'string') outcomeSeen.add(started.tool_call_id);
  }

  const outcome: Record<string, unknown> = { approvals: pending.length, free, ran: [...ran].sort((a, b) => a - b), decided: pending.map((approval) => recorded.get(approval.id) ?? null) };
  if (row.supersede !== undefined || later !== undefined) {
    // The result each call of a step ended with, in call order: its FIRST
    // result IN ITS STEP'S SEGMENT (round 13b), or null.
    const steps = segments((await session.thread().messages()).map((entry) => entry.message));
    // apr-0035: the parked step is the second with tool calls.
    outcome.outcomes = segmentOutcomes(row.calls, steps[afterCopy ? 1 : 0] ?? []);
    if (later !== undefined) outcome.later_outcomes = segmentOutcomes(later.calls, steps[1] ?? []);
    outcome.refusals = refusals;
  }
  if (resumeRefusals.length > 0) outcome.resume_refusals = resumeRefusals;
  // 0.6.0: every request the fake model received answers every call of
  // every step it carries, exactly once, in that step's own result run.
  if (row.supersede === 'concurrent_user' || row.supersede === 'concurrent_text') outcome.sent = sent.every((request) => answersInOwnRun(request.messages));
  // 0.7.0: the parking turn's own response.
  if (turn !== undefined) outcome.turn = turn;
  // 0.9.0: per call, the answer the model was SENT: its function_call_output
  // in the last request that carries one (a Responses body), or null.
  if (unsupplied) {
    outcome.wire_outcomes = row.calls.map((call) => {
      let answer: string | null = null;
      for (const request of sent) {
        const outputs = (body('openai_responses', request.messages as JsonObject[]).input as JsonObject[])
          .filter((item) => item.type === 'function_call_output' && item.call_id === call.id);
        if (outputs.length > 0) answer = String(outputs.at(-1)!.output);
      }
      return answer;
    });
  }

  return outcome;
}

/** Whether every call of every step in `messages` is answered exactly once by the tool_result rows directly after it (a multiset of ids). */
function answersInOwnRun(messages: readonly JsonObject[]): boolean {
  return messages.every((row, index) => {
    if (row.type !== 'assistant' || !Array.isArray(row.tool_calls) || row.tool_calls.length === 0) return true;
    const answered: string[] = [];
    for (let at = index + 1; at < messages.length && messages[at]!.type === 'tool_result'; at += 1) {
      for (const entry of (messages[at]!.tool_results ?? []) as JsonObject[]) answered.push(String(entry.tool_call_id));
    }
    const ids = (row.tool_calls as JsonObject[]).map((call) => String(call.id));
    return ids.length === answered.length && [...new Set(ids)].every((id) => ids.filter((x) => x === id).length === answered.filter((x) => x === id).length);
  });
}

/**
 * The tool_results entries of each step's segment, oldest first: one list
 * per assistant row with tool calls (the rows after it, before the next
 * assistant row with tool calls), in thread order.
 */
function segments(rows: readonly JsonObject[]): JsonObject[][] {
  const out: JsonObject[][] = [];
  for (const row of rows) {
    if (row.type === 'assistant' && Array.isArray(row.tool_calls) && row.tool_calls.length > 0) out.push([]);
    else if (out.length > 0 && row.type === 'tool_result') out.at(-1)!.push(...((row.tool_results ?? []) as JsonObject[]));
  }
  return out;
}

type CorpusCall = PairingCase['calls'][number];

/**
 * The first result each call got in its segment, in call order, or null. An
 * entry is a call's by exact arguments, then id and tool name, then id: the
 * first call so matched with no result yet; an entry whose match already has
 * one is a repeat, and an entry that matches no call counts for nothing.
 */
function segmentOutcomes(calls: readonly CorpusCall[], entries: readonly JsonObject[]): (string | null)[] {
  const first: (string | null)[] = calls.map(() => null);
  for (const entry of entries) {
    const args = typeof entry.args === 'object' && entry.args !== null && !Array.isArray(entry.args) ? entry.args : {};
    const rules: ((call: CorpusCall) => boolean)[] = [
      (call) => call.id === entry.tool_call_id && call.name === entry.tool_name && sameJson(call.args, args),
      (call) => call.id === entry.tool_call_id && call.name === entry.tool_name,
      (call) => call.id === entry.tool_call_id,
    ];
    for (const matches of rules) {
      const matched = calls.flatMap((call, at) => (matches(call) ? [at] : []));
      if (matched.length === 0) continue;
      const open = matched.find((at) => first[at] === null);
      if (open !== undefined) first[open] = String(entry.result);
      break;
    }
  }
  return first;
}

/** JSON equality with object keys in any order (as PHP compares arrays with `==`). */
function sameJson(a: unknown, b: unknown): boolean {
  const canonical = (value: unknown): unknown => (Array.isArray(value) ? value.map(canonical)
    : typeof value === 'object' && value !== null
      ? Object.fromEntries(Object.keys(value).sort().map((key) => [key, canonical((value as Record<string, unknown>)[key])]))
      : value);
  return JSON.stringify(canonical(a)) === JSON.stringify(canonical(b));
}

/**
 * Rows whose resumes the harness refuses (duplicate_tool_call_id) and the
 * corpus does not record yet, with the refusals each must show: a later
 * step's result states the earlier same-id call's arguments.
 */
const PENDING_RESUME_REFUSALS = new Map<string, string[]>([
  // Every send after the host-recorded result (each round's resume, then
  // the row's resumes) is refused: four each.
  ['apr-0021', ['duplicate_tool_call_id', 'duplicate_tool_call_id', 'duplicate_tool_call_id', 'duplicate_tool_call_id']],
  ['apr-0022', ['duplicate_tool_call_id', 'duplicate_tool_call_id', 'duplicate_tool_call_id', 'duplicate_tool_call_id']],
]);

/** Set to an absolute path to write what this port measures for every row (for the parity recorder). */
const RECORD = process.env.HARNESS_APPROVAL_PAIRING_RECORD;

describe('harness-approval-pairing corpus', () => {
  if (RECORD !== undefined && RECORD !== '') {
    it("records this port's outcomes", async () => {
      const { writeFileSync } = await import('node:fs');
      const out: Record<string, unknown> = {};
      for (const row of corpus.cases) out[row.id] = await record(row);
      writeFileSync(RECORD, JSON.stringify(out, null, 2));
    });
  }

  it('is the vendored file, byte for byte', () => {
    expect(createHash('sha256').update(CORPUS_TEXT.replace(/\r\n/g, '\n'), 'utf8').digest('hex')).toBe(CORPUS_SHA256);
  });

  it('holds every row, apr-0001 to apr-0035, once each and in order', () => {
    expect(corpus.cases.map((row) => row.id)).toEqual(CORPUS_IDS);
  });

  for (const row of corpus.cases) {
    const pending = PENDING_RESUME_REFUSALS.get(row.id);
    if (pending !== undefined) {
      // A result that contradicts its call where the call's id repeats
      // anywhere in the request refuses every request holding it, so each
      // resume after it is refused and sends nothing. The corpus does not
      // record that yet: everything else it expects must still hold, and
      // once it records the refusal this row must leave the pending list.
      it(`${row.id}: ${row.title} (resumes refused; corpus pending)`, async () => {
        expect((row.expected as Record<string, unknown>).resume_refusals, 'the corpus now records the refusal: drop the row from PENDING_RESUME_REFUSALS').toBeUndefined();
        expect(await record(row)).toEqual({ ...(row.expected as Record<string, unknown>), resume_refusals: pending });
      });
      continue;
    }
    it(`${row.id}: ${row.title}`, async () => {
      expect(await record(row)).toEqual(row.expected);
    });
  }

  it('the rows pending a recorded resume refusal are rows of the corpus', () => {
    expect([...PENDING_RESUME_REFUSALS.keys()].filter((id) => !corpus.cases.some((row) => row.id === id))).toEqual([]);
  });
});
