import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { AgentRuntime, HarnessError, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, assistantRow, threadView, toolResultRow, type JsonObject, type LlmResponse } from '../src/index.js';
import { answeringStep, endedByStart, endedByStartRow, newResults, pairStepApprovals, pendingApprovalIds, requestView, standingDecisions, startedRow, stepAnswers, storedAsRun, unusableCallRecord, withBoundRequests } from '../src/thread-rows.js';
import { usableArguments } from '../src/tool-arguments.js';
import { readerRows } from '../src/thread.js';

/**
 * The cross-language thread-rows corpus from `prism-parity`.
 *
 * The rows this port stores for a run, and what it replays them as. A PHP app
 * and a TypeScript agent can share a session; if the rows differed, one would
 * resume the other's approval against the wrong call, or replay a conversation
 * a provider refuses.
 */
interface RowsCase {
  id: string;
  input?: JsonObject & { write: 'assistant' | 'tool_result' | 'ended_by_start' | 'started' | 'answer' | 'model_call' };
  fold?: JsonObject[];
  /** A PLACE case (0.5.1): rows as stored (`harness: true` on a row the harness wrote), placed then folded as the replay sends them. */
  place?: JsonObject[];
  /** A READ case (0.4.0): what the harness reads from `stored` rows for each id in `approvals`. */
  read?: 'approval_states' | 'call_outcomes' | 'approval_reads';
  stored?: JsonObject[];
  /** call_outcomes (0.6.0): the thread position of the step read. */
  step?: number;
  approvals?: string[];
  /**
   * An IN-RUN case (0.10.0): a run whose model takes `model_steps` (each a
   * step of tool calls, then a stop); each call's result is
   * `tool_results[city]`. `request` records the messages of that 1-based
   * model request; `observe: stored_ids` records the stored call ids and
   * approval request call ids instead. `approval_required` gates tools.
   */
  in_run?: { prompt: string; model_steps: { tool_calls: JsonObject[] }[]; tool_results: Record<string, string>; request?: number; approval_required?: string[]; observe?: 'request' | 'stored_ids' };
  rows: { php: string; ts: string; py: string | null };
  agrees: boolean;
}

const CORPUS_TEXT = readFileSync(new URL('./fixtures/harness-thread-rows.json', import.meta.url), 'utf8');
// prism-parity fbbc168 (suites/harness-thread-rows/cases.json), line endings as LF.
const CORPUS_SHA256 = '47c14566f4a6026da6954042e1ed17fcef8b7adac1d5e2d5d6a49a1c0dd9e92b';
const corpus = JSON.parse(CORPUS_TEXT) as {
  cases: RowsCase[];
};

/**
 * Corpus rows as the harness's readers take them (0.6.0, ONE TRUST SIGNAL):
 * a row carrying `"harness": true` is one the runtime wrote; any other row
 * is a host's, its marks read as absent (readerRows). A `run_id` key is read
 * as nothing.
 */
function asStored(rows: readonly JsonObject[]): JsonObject[] {
  return readerRows(rows.map((row) => {
    const { harness, run_id: _runId, ...message } = row;
    return { message, harness: harness === true };
  }));
}

/** The same conversion prism-parity's recorder makes. */
function rowsFor(testCase: RowsCase): JsonObject[] | boolean[] {
  if (testCase.fold !== undefined) return threadView(testCase.fold);

  // Round 15: the rows as stored, placed (started rows dropped, a marked row
  // moved to its own step, interrupted / replaced results given, standing
  // decisions, void requests) and then folded: what the runtime sends.
  // Round 18: what the runtime SENDS (requestView: the placed rows with each
  // host row's provider content reduced to its own, G-415, and no provider
  // item id sent twice, G-418), the reference's ThreadView placement.
  if (testCase.place !== undefined) return requestView(asStored(testCase.place));

  if (testCase.read === 'approval_states') {
    // Which approvals a runner start ended (G-387 round 13), by the harness's
    // own reader over the rows as stored: one entry per id, in order.
    const ended = endedByStart(asStored(testCase.stored ?? []));
    return (testCase.approvals ?? []).map((id) => ({ approval_id: id, ended_by_start: ended.has(id) }));
  }

  if (testCase.read === 'call_outcomes') {
    // 0.6.0: which calls of the step at `step` have an outcome (a result, or a started row).
    return stepAnswers(asStored(testCase.stored ?? []), (testCase.step ?? 0) - 1).map((answer) => answer !== null);
  }

  if (testCase.read === 'approval_reads') {
    // 0.6.0: per approval, whether it is pending and the decision that stands (null: none).
    const stored = asStored(testCase.stored ?? []);
    const pending = new Set(pendingApprovalIds(stored));
    const standing = standingDecisions(stored);
    return (testCase.approvals ?? []).map((id) => ({ approval_id: id, pending: pending.has(id), decision: standing.get(id)?.approved ?? null }));
  }

  if (testCase.input?.write === 'answer') {
    // 0.6.0: the answer row a resolution writes: only the results its step
    // does not hold yet, and the mark when one is kept (the runtime's build).
    const answer = testCase.input as JsonObject;
    const stored = asStored(answer.stored as JsonObject[]);
    const position = answer.position as number;
    const own = newResults(stored, position - 1, answer.results as JsonObject[]);
    const decisions = answer.decisions as JsonObject[];
    if (own.length === 0 && decisions.length === 0) return [];
    const row = toolResultRow(own as never, decisions as never) as unknown as JsonObject;
    return [own.length === 0 ? row : answeringStep(row, position)];
  }

  const input = testCase.input as unknown as Record<string, never>;

  if (testCase.input?.write === 'model_call') {
    // 0.9.0 (G-472): a model call as the thread STORES it (what ran: the
    // object core runs it with, or the marker, flagged), with its OpenAI
    // function_call item carrying the raw text as the provider sent it; then
    // core's own decision: whether it runs, and with what.
    // As the runtime records it: the call as core decoded it ({} when
    // refused), a refused call marked, the row then stored as what ran.
    const usable = usableArguments(input.arguments);
    const row = assistantRow('', [{ id: input.id, name: input.tool, arguments: usable ?? {}, resultId: input.result_id }], {
      output_items: [{ id: input.id, type: 'function_call', status: 'completed', arguments: input.arguments, call_id: input.result_id, name: input.tool }],
    });
    if (usable === null) row.tool_calls = row.tool_calls.map(unusableCallRecord);
    return [storedAsRun(row as unknown as JsonObject), { runs: usable !== null, runs_with: usable }];
  }

  if (testCase.input?.write === 'ended_by_start') {
    // The row a runner start writes when it ends the calls its child was
    // parked on (G-387): the harness's own builder, each call paired with
    // its OWN approval request by position (G-392), as the runtime pairs them.
    const calls = input.tool_calls as JsonObject[];
    const requests = input.approval_requests as JsonObject[];
    return [
      endedByStartRow(
        calls.map((call) => ({ id: call.id as string, name: call.name as string, arguments: call.arguments as JsonObject, resultId: (call.result_id as string | undefined) ?? null })),
        pairStepApprovals(calls, requests).approvalIds,
      ) as unknown as JsonObject,
    ];
  }

  if (testCase.input?.write === 'started') {
    // The write-ahead started row (round 15), the harness's own builder.
    return [startedRow({ id: input.tool_call_id as string, name: input.tool_name as string }, input.approval_id as string, input.position as number)];
  }

  if (testCase.input?.write === 'assistant') {
    // `bind`: the requests as Thread.record() stores them, each bound to its own call (round 15).
    const bind = (row: JsonObject): JsonObject => (testCase.input?.bind === true ? withBoundRequests(row) : row);
    const calls = input.tool_calls as JsonObject[];
    const row = assistantRow(
      input.content,
      calls.map((call) => ({
        id: call.id as string,
        name: call.name as string,
        arguments: (typeof call.arguments === 'string' ? {} : call.arguments) as JsonObject,
        resultId: (call.result_id as string | undefined) ?? null,
        reasoningId: (call.reasoning_id as string | undefined) ?? null,
        reasoningSummary: (call.reasoning_summary as JsonObject[] | undefined) ?? null,
      })),
      input.additional_content,
      input.approval_requests,
    ) as unknown as JsonObject;
    // 0.9.0 (G-503): a host call's arguments may be its raw text, passed
    // through; the row is then the step as Thread.record() STORES it.
    row.tool_calls = (row.tool_calls as JsonObject[]).map((call, at) => (typeof calls[at]!.arguments === 'string' ? { ...call, arguments: calls[at]!.arguments! } : call));
    return [bind(storedAsRun(row))];
  }

  return [
    toolResultRow(
      (input.results as JsonObject[]).map((result) => ({
        tool_call_id: result.tool_call_id as string,
        tool_name: result.tool_name as string,
        args: result.args as JsonObject,
        result: result.result as string,
        tool_call_result_id: (result.tool_call_result_id as string | undefined) ?? null,
        artifacts: [],
      })),
      input.decisions,
    ),
  ];
}

class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

let runs = 0;

/** An in-run case, run through the public runtime: its output is a model request or the ids as stored. */
async function inRun(spec: NonNullable<RowsCase['in_run']>): Promise<unknown> {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new DurableMemory() }, stores: { ephemeral: 'm', durable: 'd' } });
  runs += 1;
  const session = harness.for({ type: 'User', id: 1 }).session(`in-run-${runs}`);
  const names = [...new Set(spec.model_steps.flatMap((step) => step.tool_calls.map((call) => call.name as string)))];
  const tools = new ToolRegistry();
  for (const name of names) tools.register({ name, handle: (args: JsonObject) => spec.tool_results[String(args.city)] ?? '' });
  const requests: JsonObject[][] = [];
  const steps = [...spec.model_steps];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'Corpus.', tools: names, max_steps: steps.length + 2, requires_approval: spec.approval_required ?? [] } } }),
    tools,
    client: async (request): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request.messages)) as JsonObject[]);
      const step = steps.shift();
      if (step === undefined) return { text: 'Done.', finishReason: 'stop' };
      return {
        text: '',
        finishReason: 'tool_calls',
        toolCalls: step.tool_calls.map((call) => ({ id: call.id as string, name: call.name as string, arguments: call.arguments as JsonObject, resultId: (call.result_id as string | null | undefined) ?? null })),
      };
    },
  });
  await runtime.send(session, spec.prompt);
  if (spec.observe === 'stored_ids') {
    const stored = (await session.thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'assistant');
    return {
      call_ids: stored.flatMap((row) => (Array.isArray(row.tool_calls) ? (row.tool_calls as JsonObject[]).map((call) => call.id) : [])),
      approval_tool_call_ids: stored.flatMap((row) => (Array.isArray(row.tool_approval_requests) ? (row.tool_approval_requests as JsonObject[]).map((request) => request.tool_call_id) : [])),
    };
  }
  return requests[(spec.request ?? 1) - 1];
}

/** What this port produces for a case: an in-run case runs; every other case is read from rows. */
async function outputFor(testCase: RowsCase): Promise<unknown> {
  // A refused value is recorded as {"refused":"<code>"} (the harness's own
  // refusal code, never its message): no row value is ever a JSON object.
  try {
    return await (testCase.in_run !== undefined ? inRun(testCase.in_run) : rowsFor(testCase));
  } catch (error) {
    if (error instanceof HarnessError) return { refused: error.code };
    throw error;
  }
}

/** Set to an absolute path to write what this port produces for every row (for the parity recorder). */
const RECORD = process.env.HARNESS_THREAD_ROWS_RECORD;

/** Rows the Python port has not recorded yet (in_run); TypeScript and PHP must still agree on them. */
const PENDING_PY = ['thr-0078', 'thr-0079'];

describe('harness-thread-rows corpus', () => {
  if (RECORD !== undefined && RECORD !== '') {
    it("records this port's rows", async () => {
      const { writeFileSync } = await import('node:fs');
      const recorded: [string, string][] = [];
      for (const testCase of corpus.cases) recorded.push([testCase.id, JSON.stringify(await outputFor(testCase))]);
      writeFileSync(RECORD, JSON.stringify(Object.fromEntries(recorded), null, 2));
    });
  }

  it('is the vendored file, byte for byte', () => {
    expect(createHash('sha256').update(CORPUS_TEXT.replace(/\r\n/g, '\n'), 'utf8').digest('hex')).toBe(CORPUS_SHA256);
  });

  it('is the whole suite, not a subset someone trimmed to green', () => {
    // 0.8.0 (round 18): thr-0042..thr-0053 added, thr-0020 changed (G-418); 5th edition: thr-0054..thr-0056;
    // 0.9.0: thr-0057..thr-0065 (G-472, a model call stored as what ran); thr-0066..thr-0069 (G-503).
    // 0.10.0: thr-0070..thr-0080 (wire ids), thr-0018/0024/0049/0050/0052/0054/0055 changed (wire ids).
    expect(corpus.cases).toHaveLength(80);
  });

  it.each(corpus.cases.map((testCase) => [testCase.id, testCase] as const))('%s stores and replays the rows the corpus records for this port', async (_id, testCase) => {
    expect(JSON.stringify(await outputFor(testCase))).toBe(testCase.rows.ts);
  });

  it('agrees with the reference and the Python port on every row', () => {
    // Every row is recorded in all three languages (0.9.0 included): none may
    // be missing but the rows the Python port has not recorded yet, which
    // must leave PENDING_PY once it does.
    expect(corpus.cases.filter((testCase) => testCase.rows.ts === null).map((testCase) => testCase.id)).toEqual([]);
    expect(corpus.cases.filter((testCase) => testCase.rows.py === null).map((testCase) => testCase.id)).toEqual(PENDING_PY);
    for (const testCase of corpus.cases) {
      if (PENDING_PY.includes(testCase.id)) {
        expect(testCase.rows.ts, testCase.id).toBe(testCase.rows.php);
        continue;
      }
      expect([testCase.rows.ts, testCase.rows.py], testCase.id).toEqual([testCase.rows.php, testCase.rows.php]);
      expect(testCase.agrees, testCase.id).toBe(true);
    }
  });
});
