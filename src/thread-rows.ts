import type { JsonObject, JsonValue } from './json.js';
import { usableArguments } from './tool-arguments.js';
import { storedEntriesAccepted } from './stored-item-kinds.js';

/**
 * The rows a run writes to a thread, in the shape the PHP reference stores.
 *
 * prism-harness stores Prism's own messages: an assistant turn carries its tool
 * calls (arguments and provider ids included), its provider state and its
 * approval requests; a tool result turn carries every result of a step and any
 * approval decisions. These builders write exactly that, with the row's `type`
 * beside it, so a thread written here reads the same as one written there.
 * prism-parity's `harness-thread-rows` corpus pins it.
 */

// Type aliases rather than interfaces: an alias is assignable to JsonObject's
// index signature, and an interface is not.

export type ToolCallRow = {
  id: string;
  name: string;
  arguments: JsonObject;
  result_id: string | null;
  reasoning_id: string | null;
  reasoning_summary: JsonValue[] | null;
};

export type ToolResultEntry = {
  tool_call_id: string;
  tool_name: string;
  args: JsonObject;
  result: string;
  tool_call_result_id: string | null;
  artifacts: JsonValue[];
};

export type ApprovalRequestEntry = {
  approval_id: string;
  tool_call_id: string;
  /** Present when the call's arguments were stored as the model sent them. */
  arguments_format?: number;
};

/**
 * The marker on an approval request whose call was stored exactly as the model
 * sent it. 0.11.0 stored a call whose arguments were a bare number or boolean
 * as `{}`, the same as a real call with no arguments, and 0.11.1 and earlier
 * wrote no marker; such an approval expires instead of running.
 */
export const ARGUMENTS_AS_SENT = 1;

export type ApprovalDecisionEntry = {
  approval_id: string;
  approved: boolean;
  reason: string | null;
};

export type AssistantRow = {
  type: 'assistant';
  content: string;
  tool_calls: ToolCallRow[];
  additional_content: JsonObject;
  tool_approval_requests: ApprovalRequestEntry[];
};

export type ToolResultRow = {
  type: 'tool_result';
  tool_results: ToolResultEntry[];
  tool_approval_responses: ApprovalDecisionEntry[];
};

export interface ToolCallInput {
  id: string;
  name: string;
  arguments: JsonObject;
  resultId?: string | null;
  reasoningId?: string | null;
  reasoningSummary?: readonly JsonValue[] | null;
}

export function assistantRow(
  content: string,
  toolCalls: readonly ToolCallInput[],
  additionalContent: Readonly<JsonObject> = {},
  approvalRequests: readonly ApprovalRequestEntry[] = [],
): AssistantRow {
  return {
    type: 'assistant',
    content,
    tool_calls: toolCalls.map((call) => ({
      id: call.id,
      name: call.name,
      arguments: { ...call.arguments },
      result_id: call.resultId ?? null,
      reasoning_id: call.reasoningId ?? null,
      reasoning_summary: call.reasoningSummary ? [...call.reasoningSummary] : null,
    })),
    additional_content: { ...additionalContent },
    tool_approval_requests: approvalRequests.map((request) => ({ ...request })),
  };
}

export function toolResultEntry(call: ToolCallInput, result: string): ToolResultEntry {
  return {
    tool_call_id: call.id,
    tool_name: call.name,
    args: { ...call.arguments },
    result,
    tool_call_result_id: call.resultId ?? null,
    artifacts: [],
  };
}

export function toolResultRow(
  results: readonly ToolResultEntry[],
  decisions: readonly ApprovalDecisionEntry[] = [],
): ToolResultRow {
  return {
    type: 'tool_result',
    tool_results: results.map((entry) => ({ ...entry })),
    tool_approval_responses: decisions.map((decision) => ({ ...decision })),
  };
}

/**
 * The thread as the model is shown it: rows written by 0.3.0 and earlier read
 * in today's shape, and consecutive tool result rows folded into one.
 *
 * An approval leaves several tool result rows in a row: the results of the
 * calls a stopped step did run, the decisions, and the results written when the
 * run resumes. Rows are never rewritten, so all of them stay stored; shown to a
 * provider separately, a tool output would go twice. Folded, a result is keyed
 * by its tool call id and a decision by its approval id, and a later one
 * replaces an earlier one in the earlier one's position.
 */
export function threadView(rows: readonly JsonObject[]): JsonObject[] {
  const view: JsonObject[] = [];
  // Where the newest tool-call step sits in the view: its results are shown
  // DIRECTLY after it (G-412), also when a row of another kind (a user row, an
  // assistant text row a host wrote while a call ran) was stored between the
  // step and a result. A provider refuses a tool call with no result straight
  // after it, on every later request; the other row is shown after the results.
  let step = -1;

  for (const row of rows) {
    const normalised = normalise(row, view);

    if (normalised === null) continue;

    const previous = view.at(-1);

    if (normalised.type === 'tool_result' && step !== -1) {
      const at = step + 1;
      if (view[at]?.type === 'tool_result') view[at] = fold(view[at] as ToolResultRow, normalised as ToolResultRow);
      else view.splice(at, 0, normalised);
    } else if (normalised.type === 'tool_result' && previous?.type === 'tool_result') {
      view[view.length - 1] = fold(previous as ToolResultRow, normalised as ToolResultRow);
    } else {
      view.push(normalised);
      if (isToolCallStep(normalised)) step = view.length - 1;
    }
  }

  return onceEach(view);
}

/**
 * Each result of a step EXACTLY ONCE in its step's segment (G-405), across
 * result rows that are not consecutive (a host row, a new message between
 * them): a later occurrence of the same result (resultKey, occurrence by
 * occurrence) replaces the earlier one in its position and is not shown
 * again. A result row left with nothing to show is dropped.
 */
function onceEach(view: JsonObject[]): JsonObject[] {
  let shown = new Map<string, { row: number; entry: number }[]>();
  const removed = new Set<string>();
  view.forEach((row, at) => {
    if (isToolCallStep(row)) { shown = new Map(); return; }
    if (row.type !== 'tool_result') return;
    const results = (row as ToolResultRow).tool_results;
    const here = new Map<string, number>();
    results.forEach((entry, index) => {
      const key = resultKey(entry);
      const occurrence = here.get(key) ?? 0;
      here.set(key, occurrence + 1);
      const earlier = shown.get(key) ?? [];
      const target = earlier[occurrence];
      if (target === undefined) {
        earlier.push({ row: at, entry: index });
        shown.set(key, earlier);
        return;
      }
      // The same result again: it replaces the one already shown.
      (view[target.row] as ToolResultRow).tool_results[target.entry] = entry;
      removed.add(`${at}:${index}`);
    });
  });
  if (removed.size === 0) return view;
  return view.flatMap((row, at) => {
    if (row.type !== 'tool_result') return [row];
    const result = row as ToolResultRow;
    const kept = result.tool_results.filter((_entry, index) => !removed.has(`${at}:${index}`));
    if (kept.length === result.tool_results.length) return [row];
    if (kept.length === 0 && result.tool_approval_responses.length === 0) return [];
    return [toolResultRow(kept, result.tool_approval_responses)];
  });
}

/** Stored approval authority, kept separate from the provider replay view. */
export function approvalToolScope(rows: readonly JsonObject[]): { names: string[]; legacy: boolean } | null {
  const decisions = new Map<string, boolean>();
  for (const row of threadView(rows).reverse()) {
    if (row.type === 'tool_result') {
      for (const response of list(row.tool_approval_responses)) {
        if (typeof response.approval_id === 'string' && !decisions.has(response.approval_id)) decisions.set(response.approval_id, response.approved === true);
      }
      continue;
    }
    if (row.type === 'user') return null;
    if (row.type !== 'assistant') continue;
    const requests = list(row.tool_approval_requests);
    if (requests.length === 0) return null;
    const ids = new Set(requests.map(request => request.approval_id));
    const stored = [...rows].reverse().find(candidate => candidate.type === 'assistant'
      && list(candidate.tool_approval_requests).length === requests.length
      && list(candidate.tool_approval_requests).every(request => ids.has(request.approval_id)));
    const scope = stored?.harness_tool_names;
    if (Array.isArray(scope) && scope.every((name): name is string => typeof name === 'string' && name !== '' && name !== '*')) {
      return {names: [...new Set(scope)], legacy: false};
    }
    // A step that repeats a call id approves nothing (G-392).
    if (repeatsCallIds(list(row.tool_calls), requests)) return {names: [], legacy: true};
    const approvedCalls = new Set(requests.filter(request => typeof request.approval_id === 'string' && decisions.get(request.approval_id) === true)
      .map(request => request.tool_call_id));
    const names = list(row.tool_calls).filter(call => approvedCalls.has(call.id) && typeof call.name === 'string' && call.name !== '' && call.name !== '*')
      .map(call => call.name as string);
    return {names: [...new Set(names)], legacy: true};
  }
  return null;
}

/**
 * The model steps the run paused at the transcript tail has already taken, or
 * null when nothing at the tail is waiting on an approval.
 *
 * A run that pauses for a person and is resumed is the SAME run, so its step
 * limit continues rather than starting again. Counted from the stored rows
 * (one assistant row per model step since the turn's user row), so the count
 * survives a reload, a different worker and a deploy, with no extra state.
 */
/**
 * The model steps the turn at the transcript tail has taken so far, since
 * the turn's last user row, whether the turn is paused, finished or ran out of
 * steps: each assistant row the harness recorded (one per model step), and
 * each tool-call step another writer recorded. An assistant text row a host
 * recorded is not a model step. An empty send continues that turn, so it
 * starts from this count and never reopens the turn's budget.
 *
 * @internal
 */
export function turnStepsSoFar(rows: readonly StoredRow[]): number {
  let steps = 0;
  for (let index = rows.length - 1; index >= 0; index -= 1) {
    const { message, harness } = rows[index]!;
    if (message.type === 'user') break;
    if (message.type === 'assistant' && (harness === true || isToolCallStep(message))) steps += 1;
  }
  return steps;
}

export function approvalRunSteps(rows: readonly JsonObject[]): number | null {
  if (approvalToolScope(rows) === null) return null;
  let steps = 0;
  for (let index = rows.length - 1; index >= 0; index -= 1) {
    const type = rows[index]!.type;
    if (type === 'user') break;
    if (type === 'assistant') steps += 1;
  }
  return steps;
}

/**
 * The ids of stored calls whose arguments cannot be used. Read from the rows as
 * written, because the thread view has already replaced such arguments with
 * none, and an approved call must not run on an empty set nobody sent.
 */
export function unusableStoredCalls(rows: readonly JsonObject[]): Set<string> {
  const unusable = new Set<string>();

  for (const row of rows) {
    if (row.type !== 'assistant') continue;
    for (const call of list(row.tool_calls)) {
      if (usableArguments(call.arguments) === null) unusable.add(text(call.id));
    }
  }

  return unusable;
}

/**
 * The ids of the calls in one assistant turn whose approval expires rather
 * than runs: a request for the call has no marker, and the call is stored as
 * no arguments, which is also how 0.11.0 stored a call whose arguments were a
 * bare number or boolean.
 *
 * Read from the one turn being resumed, never the whole thread: providers that
 * number calls per response reuse ids, and an older turn's request must not
 * decide a newer one. Pass the turn as the thread view gives it; a call whose
 * stored arguments cannot be used is refused before this is asked.
 */
export function ambiguousCalls(assistant: AssistantRow): Set<string> {
  const unmarked = new Set(assistant.tool_approval_requests
    .filter(request => request.arguments_format !== ARGUMENTS_AS_SENT)
    .map(request => request.tool_call_id));

  return new Set(assistant.tool_calls
    .filter(call => unmarked.has(call.id) && Object.keys(call.arguments).length === 0)
    .map(call => call.id));
}

function normalise(row: JsonObject, view: JsonObject[]): JsonObject | null {
  switch (row.type) {
    case 'assistant':
      return assistantRow(
        typeof row.content === 'string' ? row.content : '',
        list(row.tool_calls).map((call) => ({
          id: text(call.id),
          name: text(call.name),
          arguments: usableArguments(call.arguments) ?? {},
          resultId: nullableText(call.result_id),
          reasoningId: nullableText(call.reasoning_id),
          reasoningSummary: Array.isArray(call.reasoning_summary) ? call.reasoning_summary : null,
        })),
        isObject(row.additional_content) ? row.additional_content : {},
        list(row.tool_approval_requests).map((request) => ({
          approval_id: text(request.approval_id),
          tool_call_id: text(request.tool_call_id),
          ...(request.arguments_format === ARGUMENTS_AS_SENT ? { arguments_format: ARGUMENTS_AS_SENT } : {}),
        })),
      );

    case 'tool_result':
      // The answer to a replaced step is stored after the step that replaced
      // it: never shown as that step's results (G-397).
      if (isReplacedStepRow(row) || isStartedRow(row)) return null;
      if (Array.isArray(row.tool_results) || Array.isArray(row.tool_approval_responses)) {
        return toolResultRow(
          list(row.tool_results).map((entry) => ({
            tool_call_id: text(entry.tool_call_id),
            tool_name: text(entry.tool_name),
            args: isObject(entry.args) ? entry.args : {},
            result: text(entry.result),
            tool_call_result_id: nullableText(entry.tool_call_result_id),
            artifacts: Array.isArray(entry.artifacts) ? entry.artifacts : [],
          })),
          list(row.tool_approval_responses).map(decision),
        );
      }

      // 0.3.0 and earlier: one row per call, with no arguments on it.
      return toolResultRow([
        {
          tool_call_id: text(row.tool_call_id),
          tool_name: text(row.name),
          args: {},
          result: text(row.result),
          tool_call_result_id: null,
          artifacts: [],
        },
      ]);

    case 'tool_approval_request': {
      // 0.3.0 and earlier kept the request in its own row, keyed by the CALL id.
      // It belongs to the assistant turn before it.
      const assistant = [...view].reverse().find((candidate) => candidate.type === 'assistant') as AssistantRow | undefined;

      for (const approval of list(row.approvals)) {
        assistant?.tool_approval_requests.push({ approval_id: text(approval.id), tool_call_id: text(approval.id) });
      }

      return null;
    }

    case 'tool_approval_response':
      return toolResultRow([], [decision(row)]);

    default:
      return row;
  }
}

/**
 * Which result an entry is, for folding (G-402): its call id and tool name,
 * each length-prefixed, and its arguments as canonical JSON. Two calls that
 * share an id but not their arguments are two results.
 */
function resultKey(entry: ToolResultEntry): string {
  return `${entry.tool_call_id.length}:${entry.tool_call_id}${entry.tool_name.length}:${entry.tool_name}${canonicalJson(entry.args)}`;
}

function fold(earlier: ToolResultRow, later: ToolResultRow): ToolResultRow {
  // A later result replaces only the same result, occurrence by occurrence:
  // the k-th with a key in the later row replaces the k-th with that key so
  // far, in its position; any other is added after.
  const results = [...earlier.tool_results];
  const keys = results.map(resultKey);
  const seen = new Map<string, number>();
  for (const entry of later.tool_results) {
    const key = resultKey(entry);
    const occurrence = seen.get(key) ?? 0;
    seen.set(key, occurrence + 1);
    let at = -1;
    for (let index = 0, found = 0; index < keys.length; index += 1) {
      if (keys[index] !== key) continue;
      if (found === occurrence) { at = index; break; }
      found += 1;
    }
    if (at === -1) { results.push(entry); keys.push(key); } else results[at] = entry;
  }
  const decisions = new Map<string, ApprovalDecisionEntry>();
  for (const entry of [...earlier.tool_approval_responses, ...later.tool_approval_responses]) decisions.set(entry.approval_id, entry);

  return toolResultRow(results, [...decisions.values()]);
}

function decision(value: JsonObject): ApprovalDecisionEntry {
  return { approval_id: text(value.approval_id), approved: value.approved === true, reason: nullableText(value.reason) };
}

/**
 * The result a gated call gets when its step repeats a tool call id (G-392):
 * not run, whatever was decided.
 *
 * @internal
 */
export const REPEATED_CALL_ID_RESULT = 'Tool call was not run because another call in this step has the same id';

/**
 * Whether one assistant step repeats a tool call id, among its calls (an
 * empty id is an id like any other), a non-null result id among its calls
 * (the id a provider pairs results by), a pairing key among its calls (a
 * call's result id, or its id when it has none: one call's result id equal to
 * another's id leaves them one result between them), or a tool call id among
 * its approval requests, or
 * whose approval requests repeat an APPROVAL id. A decision reaches a call
 * through the approval id and the call id its request names, so such a step
 * cannot say which call a decision belongs to (G-392, G-397).
 *
 * @internal
 */
export function repeatsCallIds(calls: readonly JsonObject[], requests: readonly JsonObject[]): boolean {
  const ids = calls.map((call) => text(call.id));
  const resultIds = calls.flatMap((call) => (typeof call.result_id === 'string' ? [call.result_id] : []));
  const keys = calls.map((call) => (typeof call.result_id === 'string' ? call.result_id : text(call.id)));
  const asked = requests.map((request) => text(request.tool_call_id));
  const approvals = requests.map((request) => text(request.approval_id));

  return new Set(ids).size !== ids.length || new Set(resultIds).size !== resultIds.length || new Set(keys).size !== keys.length
    || new Set(asked).size !== asked.length || new Set(approvals).size !== approvals.length;
}

/**
 * The result each gated call of a parked step gets when a later tool-call
 * step follows it before the parked step was answered (G-397): not run,
 * whatever was decided for it.
 *
 * @internal
 */
export const REPLACED_STEP_RESULT = 'Tool call was not run because a later step replaced it';

/**
 * The key of the mark on the row that answers a replaced step's calls:
 * `{position}`, the thread position of the step it answers. The row is
 * stored after the later step, so it is kept out of the replay view and out
 * of the later step's results: its entries name the replaced step's calls,
 * whose ids the later step may reuse.
 *
 * @internal
 */
export const REPLACED_STEP_KEY = 'harness_replaced_step';

/**
 * The key of the mark on every result row the harness writes for a step's
 * calls: `{position}`, the 1-based thread position of the step it answers, an
 * integer (G-407). Stored last, after `tool_approval_responses`:
 * `{"type":"tool_result","tool_results":[...],"tool_approval_responses":[...],
 * "harness_answers_step":{"position":2}}`. Such a row answers that step
 * wherever it lands: a tool-call step another writer records while a call
 * runs never takes the call's result. Honoured only on rows the harness
 * recorded, and only for a result whose id and tool name a call of an
 * earlier tool-call step at that position has; otherwise the result is its
 * segment's. Kept out of the replay view, which rebuilds rows from their
 * known keys.
 *
 * @internal
 */
export const ANSWERS_STEP_KEY = 'harness_answers_step';

/** `row` marked as answering the step at `position` (unchanged when it is unknown). @internal */
export function answeringStep<T extends JsonObject | ToolResultRow>(row: T, position: number | undefined): T {
  return position === undefined ? row : { ...row, [ANSWERS_STEP_KEY]: { position } } as T;
}

/**
 * The step a stored row's mark says it answers, read as the outcome readers
 * read it: only on a row the harness recorded, only when it names an earlier
 * tool-call step (`steps`, by position), and only when every result on it
 * has the id and tool name of a call of that step; otherwise none, and the
 * row answers its segment's step.
 */
function trustedAnsweredStep(row: StoredRow, steps: StepIdentities): number | undefined {
  if (row.harness !== true) return undefined;
  const named = answeredStep(row.message);
  if (named === undefined || named >= row.position) return undefined;
  const identities = steps.of(named);
  if (identities === undefined) return undefined;
  const entries = isReplacedStepRow(row.message) ? list(row.message.tool_results)
    : threadView([row.message]).filter((view) => view.type === 'tool_result').flatMap((view) => list(view.tool_results));
  return entries.every((entry) => identities.has(JSON.stringify([text(entry.tool_call_id), text(entry.tool_name)]))) ? named : undefined;
}

/** The tool-call steps read so far, by position, each with its calls' ids and names, built once per step when first asked. */
class StepIdentities {
  readonly #steps = new Map<number, JsonObject>();
  readonly #identities = new Map<number, Set<string>>();

  add(position: number, step: JsonObject): void {
    this.#steps.set(position, step);
    // A step added again is read afresh.
    this.#identities.delete(position);
  }

  of(position: number): Set<string> | undefined {
    const step = this.#steps.get(position);
    if (step === undefined) return undefined;
    let identities = this.#identities.get(position);
    if (identities === undefined) {
      identities = new Set(list(step.tool_calls).map((call) => JSON.stringify([text(call.id), text(call.name)])));
      this.#identities.set(position, identities);
    }
    return identities;
  }
}

/** The step position a harness result row names, if it names one. */
function answeredStep(row: JsonObject): number | undefined {
  const mark = row[ANSWERS_STEP_KEY] ?? (isReplacedStepRow(row) ? row[REPLACED_STEP_KEY] : undefined);
  return isObject(mark) && typeof mark.position === 'number' ? mark.position : undefined;
}

/**
 * G-410: the result a started call with no result reads: it may have run, and
 * it is never run again.
 *
 * @internal
 */
export const INTERRUPTED_RESULT = 'Tool call was interrupted, it may have run';

/** G-410: an approved call that was no longer open when the resolver came to start it. @internal */
export const NOT_OPEN_RESULT = 'Not run: this call is not the one that was approved, or it is no longer open.';

/**
 * G-410: the key of the started row the harness records BEFORE it runs one
 * approved call: `{tool_call_id, tool_name, approval_id}`, followed by the
 * row's `harness_answers_step {position}`. The shared bytes (harness-thread-rows
 * thr-0022): {"type":"tool_result","tool_results":[],"tool_approval_responses":[],
 * "harness_started":{"tool_call_id":"call_paris","tool_name":"weather","approval_id":"apr_1"},
 * "harness_answers_step":{"position":2}}. Kept out of the replay view.
 *
 * @internal
 */
export const STARTED_KEY = 'harness_started';

/** The started row for `call` of the step at `position`, run under `approvalId`. @internal */
export function startedRow(call: { id: string; name: string }, approvalId: string, position: number): JsonObject {
  return {
    ...toolResultRow([]),
    [STARTED_KEY]: { tool_call_id: call.id, tool_name: call.name, approval_id: approvalId },
    [ANSWERS_STEP_KEY]: { position },
  };
}

/** Whether a stored row carries a started mark. @internal */
export function isStartedRow(row: JsonObject): boolean {
  return row.type === 'tool_result' && isObject(row[STARTED_KEY]);
}

/**
 * The positions, in the step at `index`, of the calls a started row names:
 * only a row the harness recorded, naming this step by position, and a call
 * of it with the started row's id and tool name (the first such call not
 * already named, occurrence by occurrence). Any other started mark is read as
 * absent.
 *
 * @internal
 */
export function startedCalls(messages: readonly StoredRow[], index: number): Set<number> {
  const position = messages[index]?.position;
  const calls = list(messages[index]?.message.tool_calls);
  const started = new Set<number>();
  for (const { message, harness } of messages.slice(index + 1)) {
    if (harness !== true || !isStartedRow(message)) continue;
    const answers = message[ANSWERS_STEP_KEY];
    if (!isObject(answers) || answers.position !== position) continue;
    const mark = message[STARTED_KEY] as JsonObject;
    const at = calls.findIndex((call, place) => !started.has(place) && text(call.id) === text(mark.tool_call_id) && text(call.name) === text(mark.tool_name));
    if (at !== -1) started.add(at);
  }
  return started;
}

/**
 * For each call of the step at `index` that a started row names, the decision
 * its approval had when the call started (G-411): the last one in the replay
 * view of the rows between the step and the started row. A decision written
 * after a call started never becomes the decision recorded beside its outcome.
 * Read by the same rule as `startedCalls()`.
 *
 * @internal
 */
export function startedDecisions(messages: readonly StoredRow[], index: number): Map<string, ApprovalDecisionEntry> {
  const position = messages[index]?.position;
  const calls = list(messages[index]?.message.tool_calls);
  const named = new Set<number>();
  const standing = new Map<string, ApprovalDecisionEntry>();
  for (let at = index + 1; at < messages.length; at += 1) {
    const { message, harness } = messages[at]!;
    if (harness !== true || !isStartedRow(message)) continue;
    const answers = message[ANSWERS_STEP_KEY];
    if (!isObject(answers) || answers.position !== position) continue;
    const mark = message[STARTED_KEY] as JsonObject;
    const place = calls.findIndex((call, where) => !named.has(where) && text(call.id) === text(mark.tool_call_id) && text(call.name) === text(mark.tool_name));
    if (place === -1) continue;
    named.add(place);
    const approvalId = text(mark.approval_id);
    let found: ApprovalDecisionEntry | undefined;
    for (const row of threadView(messages.slice(index + 1, at).map((entry) => entry.message))) {
      if (row.type !== 'tool_result') continue;
      for (const entry of list(row.tool_approval_responses)) if (text(entry.approval_id) === approvalId) found = decision(entry);
    }
    if (found !== undefined && !standing.has(approvalId)) standing.set(approvalId, found);
  }
  return standing;
}

/**
 * The stored rows in the order the model is shown them (G-412), each host
 * assistant row without provider content that is not its own (G-415,
 * `withoutHostToolItems`): the answer the
 * harness recorded for a replaced step (G-397) is moved to directly after the
 * step it names, without its mark, so that step's calls are answered where
 * they were made. Only a mark the harness recorded, naming an EARLIER
 * tool-call step by position, is moved; any other stays where it is stored
 * and is not shown. `threadView()` then puts every result directly after its
 * own step.
 *
 * @internal
 */
export function replayRows(messages: readonly StoredRow[]): JsonObject[] {
  const steps = new Map<number, number>();
  const after = new Map<number, JsonObject[]>();
  const moved = new Set<number>();
  messages.forEach(({ position, message, harness }, index) => {
    if (isToolCallStep(message)) { steps.set(position, index); return; }
    if (harness !== true || !isReplacedStepRow(message)) return;
    const step = steps.get((message[REPLACED_STEP_KEY] as JsonObject).position as number);
    if (step === undefined) return;
    const plain: JsonObject = { ...message };
    delete plain[REPLACED_STEP_KEY];
    after.set(step, [...(after.get(step) ?? []), plain]);
    moved.add(index);
  });
  return messages.flatMap(({ message, harness }, index) => (moved.has(index) ? [] : [withoutHostToolItems(message, harness), ...(after.get(index) ?? [])]));
}

/**
 * `row` as the model is sent it (G-415). A client built on prism-ts replays an
 * assistant message's provider-native content as given: OpenAI Responses
 * `additional_content.output_items` and Anthropic
 * `additional_content.content_blocks` (from a 'fallback' block on, every
 * block). Content a host copied from another step could send a tool call with
 * no result, replace the row's own text, or send a reasoning item twice.
 *
 * So an assistant row a host recorded (not the harness) keeps its provider
 * content ONLY when it is that row's own: every entry is an object of a kind
 * that can be checked against the row (OpenAI Responses: message and
 * function_call items; Anthropic: text and tool_use blocks), its tool items
 * are the row's tool calls exactly (each item one call, by id, name and
 * arguments, and an item's call id the call's pairing key), its text is the
 * row's content,
 * read as prism-ts reads it, its content_blocks hold no 'fallback' block
 * (prism-ts sends a different set of blocks from one on), and it carries no
 * reasoning (OpenAI reasoning
 * items; Anthropic thinking, thinking_signature, thinking_blocks, or
 * thinking and redacted_thinking blocks), which cannot be checked. Otherwise
 * all of those keys are dropped and the client maps the row from `content`
 * and `tool_calls`. A host row's tool calls are always sent without a
 * reasoning id or summary, for the same reason. Every other key is
 * kept, rows the harness wrote are returned as they are, and the stored row is
 * unchanged.
 */
function withoutHostToolItems(row: JsonObject, harness: true | undefined): JsonObject {
  if (harness === true || row.type !== 'assistant') return row;
  return withoutCallReasoning(withoutForeignContent(row));
}

/**
 * A host row's tool calls without a reasoning id or summary (G-415). A client
 * rebuilds a reasoning item from those fields when a row carries no provider
 * content, and reasoning on a host row cannot be checked. Every other field of
 * a call is kept; entries that are not objects are left as they are.
 */
function withoutCallReasoning(row: JsonObject): JsonObject {
  if (!Array.isArray(row.tool_calls)) return row;
  const carries = (call: JsonValue): boolean => isObject(call)
    && ((call.reasoning_id !== undefined && call.reasoning_id !== null) || (call.reasoning_summary !== undefined && call.reasoning_summary !== null));
  if (!row.tool_calls.some(carries)) return row;
  return { ...row, tool_calls: row.tool_calls.map((call) => (carries(call) ? { ...(call as JsonObject), reasoning_id: null, reasoning_summary: null } : call)) };
}

/** A host row without provider content that is not its own (see `withoutHostToolItems`). */
function withoutForeignContent(row: JsonObject): JsonObject {
  if (!isObject(row.additional_content)) return row;
  const additional = row.additional_content;
  const calls = list(row.tool_calls);
  const content = typeof row.content === 'string' ? row.content : '';
  const outputItems = additional.output_items;
  const contentBlocks = additional.content_blocks;
  // Every entry an object of a kind checked here; anything else (untyped,
  // unknown, a server or hosted tool, a result in an assistant turn) cannot be
  // checked against the row, so none of the content is the host's own.
  const only = (entries: JsonValue[], kinds: readonly string[]): boolean => entries.every((entry) => isObject(entry) && typeof entry.type === 'string' && kinds.includes(entry.type));
  const openaiOwn = !Array.isArray(outputItems) || (
    only(outputItems, ['message', 'function_call', 'reasoning'])
    && itemsAreCalls(outputItems.filter(isObject).filter((item) => item.type === 'function_call'), calls, 'arguments', true)
    && openaiText(outputItems) === content);
  // A fallback block is not a kind checked here: prism-ts sends a different
  // set of blocks from one on, so blocks that hold one are never the host's
  // own content to send.
  const anthropicOwn = !Array.isArray(contentBlocks) || (
    only(contentBlocks, ['text', 'tool_use', 'thinking', 'redacted_thinking'])
    && itemsAreCalls(contentBlocks.filter(isObject).filter((block) => block.type === 'tool_use'), calls, 'input', true)
    && contentBlocks.filter(isObject).filter((block) => block.type === 'text').map((block) => (typeof block.text === 'string' ? block.text : '')).join('') === content);
  // Reasoning cannot be checked against the row, so a host row carrying any
  // is never the host's own content to send.
  const reasoning = REASONING_KEYS.some((key) => additional[key] !== undefined && additional[key] !== null)
    || (Array.isArray(outputItems) && outputItems.some((item) => isObject(item) && item.type === 'reasoning'))
    || (Array.isArray(contentBlocks) && contentBlocks.some((block) => isObject(block) && (block.type === 'thinking' || block.type === 'redacted_thinking')));
  if (openaiOwn && anthropicOwn && !reasoning) return row;
  const kept: JsonObject = { ...additional };
  for (const key of PROVIDER_CONTENT_KEYS) delete kept[key];
  return { ...row, additional_content: kept };
}

/** Anthropic's reasoning keys on an assistant row's additional_content. */
const REASONING_KEYS = ['thinking', 'thinking_signature', 'thinking_blocks'] as const;

/** What a prism client replays from an assistant row as given: left out together (G-415). */
const PROVIDER_CONTENT_KEYS = ['output_items', 'content_blocks', ...REASONING_KEYS] as const;

/**
 * Whether every tool item is one of `calls`, each call standing for one item
 * at most: the same id and name, the same arguments where the item carries
 * them (both read as the harness reads arguments, compared canonically), and
 * an item's call id, where it carries one, the call's pairing key (its result
 * id, or its id when it has none); a function_call item must carry one. With
 * `exact`, the items must also be ALL the calls.
 */
function itemsAreCalls(items: readonly JsonObject[], calls: readonly JsonObject[], argumentsKey: 'arguments' | 'input', exact: boolean): boolean {
  if (exact && items.length !== calls.length) return false;
  // An item's arguments are its call's as the harness records them (a call
  // whose arguments cannot be read is recorded with none), both read as the
  // harness reads arguments; an item whose arguments cannot be read is never
  // the call's.
  const recorded = calls.map((call) => canonicalJson(usableArguments(call.arguments) ?? {}));
  // Calls indexed by the fields an item carries (id and name, and arguments
  // and call id where it carries them), each list in call order with a cursor
  // past the calls already taken: each item takes the first call it matches
  // that no earlier item took, and the cost grows with the step, not with the
  // step squared, however many calls share an id.
  const indexes = new Map<string, Map<string, { places: number[]; at: number }>>();
  const keyOf = (id: string, name: string, args: string | null, callId: string | null): string => JSON.stringify([id, name, args, callId]);
  const index = (withArguments: boolean, withCallId: boolean): Map<string, { places: number[]; at: number }> => {
    const shape = `${withArguments}:${withCallId}`;
    let built = indexes.get(shape);
    if (built === undefined) {
      built = new Map();
      calls.forEach((call, place) => {
        const key = keyOf(text(call.id), text(call.name), withArguments ? recorded[place]! : null, withCallId ? pairingKey(call) : null);
        const entry = built!.get(key);
        if (entry === undefined) built!.set(key, { places: [place], at: 0 }); else entry.places.push(place);
      });
      indexes.set(shape, built);
    }
    return built;
  };
  const used = new Set<number>();
  return items.every((item) => {
    const itemArguments = Object.hasOwn(item, argumentsKey) ? usableArguments(item[argumentsKey]) : undefined;
    if (itemArguments === null) return false;
    // A function_call is sent and answered under its call_id: one without a
    // call id that is a non-empty string is no call's item. A tool_use block's
    // call id is checked where it carries one.
    if (argumentsKey === 'arguments' && (typeof item.call_id !== 'string' || item.call_id === '')) return false;
    const callId = typeof item.call_id === 'string' ? item.call_id : null;
    const entry = index(itemArguments !== undefined, callId !== null)
      .get(keyOf(text(item.id), text(item.name), itemArguments === undefined ? null : canonicalJson(itemArguments), callId));
    if (entry === undefined) return false;
    while (entry.at < entry.places.length && used.has(entry.places[entry.at]!)) entry.at++;
    if (entry.at === entry.places.length) return false;
    used.add(entry.places[entry.at]!);
    entry.at++;
    return true;
  });
}

/** A call's pairing key: its result id, or its id when it has none. */
function pairingKey(call: JsonObject): string {
  return typeof call.result_id === 'string' ? call.result_id : text(call.id);
}

/** An OpenAI reply's text as prism-ts reads it: the first content part of the last output item. */
function openaiText(items: readonly JsonValue[]): string {
  const last = items.filter(isObject).at(-1);
  const first = Array.isArray(last?.content) ? last.content[0] : undefined;
  return isObject(first) && typeof first.text === 'string' ? first.text : '';
}

/**
 * What the model is sent (G-412): the replay view of `replayRows()`, with
 * every call that no result directly after its step answers given ONE result.
 * By the time a request is made every call the run can answer has its stored
 * outcome; one still without a result is a call no resolution answers, and a
 * provider refuses a request with a tool call that is not answered in the
 * very next message. Nothing is stored (G-414): a result that lands later is
 * the call's one outcome.
 *
 * - A call that may have run, because a started row names it or because it
 *   needs nobody (`gated` false), reads `INTERRUPTED_RESULT`, and its
 *   approval reads as the decision it started under (G-411).
 * - Any other call, a gated call that never started, reads
 *   `REPLACED_STEP_RESULT`.
 *
 * Results pair with calls by id and tool name, in order.
 *
 * @internal
 */
export function requestView(messages: readonly StoredRow[], gated: (name: string) => boolean): JsonObject[] {
  const view = threadView(replayRows(messages));
  // The stored index of each tool-call step, in order: the view keeps every
  // tool-call step, in the same order (G-408).
  const storedSteps = messages.flatMap(({ message }, index) => (isToolCallStep(message) ? [index] : []));
  let ordinal = -1;
  const out: JsonObject[] = [];
  view.forEach((row, at) => {
    // A step's result row is written out with the step, below.
    if (at > 0 && isToolCallStep(view[at - 1]) && row.type === 'tool_result') return;
    out.push(row);
    if (!isToolCallStep(row)) return;
    ordinal += 1;
    const storedStep = storedSteps[ordinal];
    const started = storedStep === undefined ? new Set<number>() : startedCalls(messages, storedStep);
    const next = view[at + 1]?.type === 'tool_result' ? view[at + 1] as ToolResultRow : undefined;
    const held = new Map<string, number>();
    for (const entry of next?.tool_results ?? []) held.set(ownerKey(entry.tool_call_id, entry.tool_name), (held.get(ownerKey(entry.tool_call_id, entry.tool_name)) ?? 0) + 1);
    const missing: ToolResultEntry[] = [];
    let interrupted = false;
    (row as AssistantRow).tool_calls.forEach((call, place) => {
      const key = ownerKey(call.id, call.name);
      const count = held.get(key) ?? 0;
      if (count > 0) { held.set(key, count - 1); return; }
      const mayHaveRun = started.has(place) || !gated(call.name);
      interrupted ||= started.has(place);
      missing.push(toolResultEntry({ id: call.id, name: call.name, arguments: call.arguments, resultId: call.result_id }, mayHaveRun ? INTERRUPTED_RESULT : REPLACED_STEP_RESULT));
    });
    // A started call's approval reads as the decision it started under, not
    // one written after it started (G-411).
    const standing = interrupted && storedStep !== undefined ? startedDecisions(messages, storedStep) : new Map<string, ApprovalDecisionEntry>();
    const decisions = (next?.tool_approval_responses ?? []).map((entry) => standing.get(entry.approval_id) ?? entry);
    if (next !== undefined) out.push(missing.length === 0 ? next : toolResultRow([...next.tool_results, ...missing], decisions));
    else if (missing.length > 0) out.push(toolResultRow(missing, [...standing.values()]));
  });
  return out;
}

function ownerKey(id: string, name: string): string {
  return `${id.length}:${id}${name.length}:${name}`;
}

/** Whether a stored row is the answer to a replaced step (G-397). @internal */
export function isReplacedStepRow(row: JsonObject): boolean {
  const mark = row[REPLACED_STEP_KEY];
  return row.type === 'tool_result' && isObject(mark) && typeof mark.position === 'number';
}

/**
 * THE rule for which rows are tool-call steps, for every reader (G-408): an
 * assistant row with at least one tool call that is an object. A row whose
 * tool_calls hold no objects (strings, numbers, null, arrays) is an assistant
 * row without tool calls.
 *
 * @internal
 */
export function isToolCallStep(row: JsonObject | undefined): boolean {
  return row !== undefined && row.type === 'assistant' && list(row.tool_calls).length > 0;
}

/** A stored thread row and the run that recorded it. @internal */
export type StoredRow = { position: number; message: JsonObject; runId: string | null; harness?: true };

/**
 * The index of the row that SUPERSEDES the tool-call step at `index` of the
 * stored rows (G-397), or -1 while it is not superseded:
 *
 * - any later assistant row WITH tool calls, always;
 * - a later assistant row without tool calls, or a user row, recorded
 *   OUTSIDE the runs that own the step: the run the harness recorded it in
 *   and the runs the harness recorded its results in. Rows the runtime
 *   writes inside those runs (a resume's answer, a structured turn's
 *   document) never supersede; a row recorded through the public
 *   Thread.record does, whatever run id it was given.
 *
 * Rows of any other kind (a system row, a tool result row) never supersede.
 * This only decides how a step's open calls are labelled and whether a late
 * decision is accepted: what can run is decided by the one step selector.
 *
 * @internal
 */
export function supersededAt(rows: readonly StoredRow[], index: number): number {
  // Only rows the harness itself recorded name a run that owns the step: a
  // run id given through the public Thread.record counts as outside.
  const inside = (row: StoredRow | undefined): string | null => (row?.harness === true && typeof row.runId === 'string' ? row.runId : null);
  const owners = new Set<string>();
  const own = inside(rows[index]);
  if (own !== null) owners.add(own);
  for (let at = index + 1; at < rows.length; at += 1) {
    const row = rows[at]!;
    const { message } = row;
    const run = inside(row);
    if (isToolCallStep(message)) return at;
    if (message.type === 'tool_result' && run !== null && list(message.tool_results).length > 0) owners.add(run);
    if ((message.type === 'user' || message.type === 'assistant') && (run === null || !owners.has(run))) return at;
  }
  return -1;
}

/**
 * Which call every stored result belongs to, as the calls each tool-call step
 * has an outcome for (by the step's index in `rows`, then the call's
 * position in it). ABSOLUTE SEGMENT OWNERSHIP (G-397): a result answers only
 * a call of the step whose segment holds its row (after that step, before
 * the next tool-call step); the rows a replaced step is answered with answer
 * the step their mark names. Inside that step, by exact id, name and parsed
 * arguments (usableArguments, keys in a fixed order), then id and name, then
 * id, each the first call still without a result. A result an earlier row of
 * that segment already holds (a copy) answers nothing new, and neither does a
 * further result for a call that has one. A result never answers a call of
 * another step.
 *
 * @internal
 */
export function resultOwners(messages: readonly StoredRow[]): Map<number, Set<number>> {
  const owned = new Map<number, Set<number>>();
  const seen = new Map<number, Set<string>>();
  const byPosition = new Map<number, number>();
  let segment = -1;
  const args = (value: JsonValue | undefined): string => canonicalJson(usableArguments(value) ?? {});
  // Each step's calls indexed once, so a result finds its call without a scan.
  const indexes = new Map<number, CallIndex>();
  const indexOf = (step: number): CallIndex => {
    let index = indexes.get(step);
    if (index === undefined) { index = new CallIndex(list(messages[step]!.message.tool_calls), args); indexes.set(step, index); }
    return index;
  };
  for (const [index, { position, message: row, harness }] of messages.entries()) {
    if (isToolCallStep(row)) {
      segment = index;
      owned.set(index, new Set());
      seen.set(index, new Set());
      byPosition.set(position, index);
      continue;
    }
    if (segment === -1) continue;
    const replaced = isReplacedStepRow(row);
    // A harness row answers the step it names (G-407); any other row, the step
    // whose segment holds it.
    // Only a mark the harness itself recorded is honoured.
    // It must name an EARLIER tool-call step (one already read) holding a call
    // with the result's id and tool name; otherwise the result is its
    // segment's, which fails closed: that call is answered.
    const named = harness === true ? answeredStep(row) : undefined;
    const step = named === undefined ? undefined : byPosition.get(named);
    // Each row read on its own: folding rows would merge results sharing an id.
    const entries = replaced ? list(row.tool_results)
      : threadView([row]).filter((view) => view.type === 'tool_result').flatMap((view) => list(view.tool_results));
    const added = new Map<number, string[]>();
    for (const entry of entries) {
      const id = text(entry.tool_call_id), name = text(entry.tool_name), recorded = args(entry.args);
      const target = step !== undefined && indexOf(step).has('identity', [id, name]) ? step : segment;
      const index = indexOf(target);
      const mine = owned.get(target)!;
      const prints = seen.get(target)!;
      const print = canonicalJson([id, name, recorded, text(entry.result)]);
      if (prints.has(print)) continue;
      const pending = added.get(target);
      if (pending === undefined) added.set(target, [print]); else pending.push(print);
      const exact = [id, name, recorded];
      // A repeat of a call every exact match of which already has a result answers nothing new.
      if (index.has('exact', exact) && index.firstFree('exact', exact, mine) === -1) continue;
      let at = index.firstFree('exact', exact, mine);
      if (at === -1) at = index.firstFree('identity', [id, name], mine);
      if (at === -1) at = index.firstFree('id', [id], mine);
      if (at !== -1) mine.add(at);
    }
    for (const [target, prints] of added) for (const print of prints) seen.get(target)!.add(print);
  }
  return owned;
}

/**
 * A step's calls by exact id, name and arguments; by id and name; and by id,
 * each list in call order with a cursor past the calls already answered: the
 * first call still without a result is found without scanning the step.
 */
class CallIndex {
  readonly #lists = new Map<string, { places: number[]; at: number }>();

  constructor(calls: readonly JsonObject[], args: (value: JsonValue | undefined) => string) {
    calls.forEach((call, place) => {
      const id = text(call.id), name = text(call.name);
      for (const key of [CallIndex.key('exact', [id, name, args(call.arguments)]), CallIndex.key('identity', [id, name]), CallIndex.key('id', [id])]) {
        const entry = this.#lists.get(key);
        if (entry === undefined) this.#lists.set(key, { places: [place], at: 0 }); else entry.places.push(place);
      }
    });
  }

  static key(kind: 'exact' | 'identity' | 'id', fields: string[]): string {
    return JSON.stringify([kind, ...fields]);
  }

  has(kind: 'exact' | 'identity' | 'id', fields: string[]): boolean {
    return this.#lists.has(CallIndex.key(kind, fields));
  }

  /** The first call of the list with no result in `answered`, or -1. `answered` only grows. */
  firstFree(kind: 'exact' | 'identity' | 'id', fields: string[], answered: ReadonlySet<number>): number {
    const entry = this.#lists.get(CallIndex.key(kind, fields));
    if (entry === undefined) return -1;
    while (entry.at < entry.places.length && answered.has(entry.places[entry.at]!)) entry.at++;
    return entry.at < entry.places.length ? entry.places[entry.at]! : -1;
  }
}

/**
 * Every tool-call step that was SUPERSEDED (G-397) and still has gated calls
 * with no outcome anywhere (resultOwners), by the step's thread position,
 * with those calls. A step is superseded as supersededAt() says. A replaced
 * denial is never given to a call that already has an outcome, so it is
 * given once.
 *
 * `gated` says which calls needed approval; an ungated call counts only when
 * a request names its id and no gated call shares that id.
 *
 * @internal
 */
export function replacedStepCalls(
  messages: readonly StoredRow[],
  gated: (name: string) => boolean,
): { position: number; calls: JsonObject[] }[] {
  const rows = messages.map(({ message }) => message);
  const owners = resultOwners(messages);
  const replaced: { position: number; calls: JsonObject[] }[] = [];
  for (const [index, step] of rows.entries()) {
    if (!isToolCallStep(step)) continue;
    if (supersededAt(messages, index) === -1) continue;
    const done = owners.get(index)!;
    const calls = list(step.tool_calls);
    const requested = new Set(list(step.tool_approval_requests).map((request) => text(request.tool_call_id)));
    // A started call with no result may have run: it is never denied as
    // replaced, and nothing is stored for it (G-414). The request the model
    // is sent answers it as interrupted until a result lands.
    const started = startedCalls(messages, index);
    const open = calls.map((call, at) => ({ call, at })).filter(({ call, at }) => !done.has(at) && !started.has(at) && (gated(text(call.name))
      || (requested.has(text(call.id)) && !calls.some((other) => other.id === call.id && gated(text(other.name))))));
    if (open.length > 0) replaced.push({ position: messages[index]!.position, calls: open.map(({ call }) => call) });
  }

  return replaced;
}

/**
 * Whether a decision for `approvalId` can no longer be acted on because the
 * step that asked for it was superseded (G-397): a decision recorded after
 * the superseding row never runs anything, so it is refused.
 *
 * @internal
 */
export function approvalSuperseded(messages: readonly StoredRow[], approvalId: string): boolean {
  return messages.some(({ message }, index) => message.type === 'assistant'
    && list(message.tool_approval_requests).some((request) => request.approval_id === approvalId)
    && supersededAt(messages, index) !== -1);
}

/** JSON with object keys sorted, so equal values compare equal. */
function canonicalJson(value: JsonValue): string {
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(',')}]`;
  if (isObject(value)) return `{${Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${canonicalJson(value[key]!)}`).join(',')}}`;
  return JSON.stringify(value);
}

function list(value: JsonValue | undefined): JsonObject[] {
  return Array.isArray(value) ? value.filter(isObject) : [];
}

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function text(value: JsonValue | undefined): string {
  return typeof value === 'string' ? value : value === undefined || value === null ? '' : JSON.stringify(value);
}

function nullableText(value: JsonValue | undefined): string | null {
  return typeof value === 'string' ? value : null;
}

// -- Recovery of steps that cannot be replayed -------------------------------

/** The payload key of the mark a recovery row carries: `{reason, recovered_at, position}`. @internal */
export const UNREPLAYABLE_KEY = 'unreplayable';
/** The payload key of the code a recovery row's denials carry: `{code}`. @internal */
export const RECOVERY_DENIAL_KEY = 'recovery_denial';
/** The payload key saying the harness wrote a recovery row. @internal */
export const HARNESS_ROW_KEY = 'harness';
/** The code on a recovery row and on every not-run result and denial it holds. @internal */
export const RECOVERED_CODE = 'recovered_unreplayable';
/** Keys only the recovery writer may store on a row. @internal */
export const RECOVERY_ONLY_KEYS = [UNREPLAYABLE_KEY, RECOVERY_DENIAL_KEY] as const;
/** The code on a recovery answer for a call that may have run (a started call, or one no request names, with no result). @internal */
export const PRIOR_RUN_UNCONFIRMED_CODE = 'prior_run_unconfirmed';

/** Why a stored step cannot be replayed, and the text each of its open calls is answered with. @internal */
export const RECOVERED_REASONS = {
  repeated_call_id: 'Tool call was not run because its step cannot be replayed: two of its calls shared an id',
  stored_content_mismatch: 'Tool call was not run because its step cannot be replayed: its stored content does not match its calls',
} as const;

export type UnreplayableReason = keyof typeof RECOVERED_REASONS;

/**
 * Why the stored tool-call step `row` cannot be replayed, or null when it can.
 *
 * - `repeated_call_id`: its calls repeat an id or a non-null result id, or its
 *   approval requests repeat a tool call id or an approval id (`repeatsCallIds`).
 * - `stored_content_mismatch`: its stored provider content (OpenAI Responses
 *   `output_items` function calls, Anthropic `content_blocks` tool_use
 *   blocks) names other calls than the step's own, by id and name.
 *
 * @internal
 */
export function unreplayableReason(row: JsonObject, harness?: true): UnreplayableReason | null {
  // An assistant row the harness wrote with no tool calls is judged by its
  // stored content too: a tool item in it is one no call of the row is. A
  // host's row like that has the content left out instead (`replayRows`).
  if (!isToolCallStep(row)) return row.type === 'assistant' && harness === true && storedContentMismatch(row) ? 'stored_content_mismatch' : null;
  if (repeatsCallIds(list(row.tool_calls), list(row.tool_approval_requests))) return 'repeated_call_id';
  return storedContentMismatch(row) ? 'stored_content_mismatch' : null;
}

/**
 * Whether an assistant row's provider content names a call that is not one of
 * its tool calls: a function_call item (OpenAI Responses `output_items`) or a
 * tool_use block (Anthropic `content_blocks`) that no call of the row is, by
 * id and name, with equal arguments where the item carries them (canonical
 * comparison) and the same call id where both carry one, each call standing
 * for one item at most. Content that leaves
 * calls out is the row's own: prism-ts stores it without its tool items and
 * rebuilds them from the calls. Every tool_use block is judged, wherever it
 * sits: a client built on prism-ts sends the blocks from the last fallback
 * block on as stored. Arguments are read as the harness reads a call's.
 * Before any of that, every entry is classified by the shared stored-item
 * classification (stored-item-kinds.ts): an entry of a refused class is never
 * the step's own.
 *
 * @internal
 */
export function storedContentMismatch(row: JsonObject): boolean {
  if (!isObject(row.additional_content)) return false;
  const calls = list(row.tool_calls);
  const items = row.additional_content.output_items;
  const blocks = row.additional_content.content_blocks;
  // Every entry is classified by the shared stored-item classification: a
  // call or result the client runs or answers, user content, a kind the
  // classification refuses and a malformed entry are never the step's own.
  if (Array.isArray(items) && !storedEntriesAccepted('openai_responses', items)) return true;
  if (Array.isArray(blocks) && !storedEntriesAccepted('anthropic', blocks)) return true;
  if (Array.isArray(items) && !itemsAreCalls(items.filter(isObject).filter((item) => item.type === 'function_call'), calls, 'arguments', false)) return true;
  return Array.isArray(blocks) && !itemsAreCalls(blocks.filter(isObject).filter((block) => block.type === 'tool_use'), calls, 'input', false);
}

/**
 * Whether a stored row is (or claims to be) a recovery row: a tool_result row
 * carrying a recovery key, never replayed as a result. A row of any other type
 * carrying one is an ordinary row of its type, read as every reader reads it:
 * left out, it would stop superseding the step before it.
 *
 * @internal
 */
export function isRecoveryRow(row: JsonObject): boolean {
  return row.type === 'tool_result'
    && (Object.hasOwn(row, UNREPLAYABLE_KEY) || Object.hasOwn(row, RECOVERY_DENIAL_KEY) || Object.hasOwn(row, HARNESS_ROW_KEY));
}

/** A recovery row read and not honoured: its own position, and the position it claims (null when it claims none). @internal */
export type IgnoredRecoveryRow = { position: number; claimed: number | null };

/**
 * The steps recovery has marked, by thread position, the positions of the
 * recovery rows honoured, and the recovery rows read and not honoured. A row
 * is honoured only when the harness recorded it (the entry's origin AND the
 * payload's `harness: true`), it is a tool_result row, its
 * `unreplayable.position` equals its `harness_answers_step.position`, that
 * position holds an EARLIER tool-call step the checks above flag, and no
 * earlier row was honoured for that position. Every other recovery row is
 * ignored: its recovery keys are never trusted, and it is read as the
 * ordinary row it is (a host may have written it with keys of its own), so a
 * denial or a result on it stands as on any other row.
 *
 * @internal
 */
export function recoveryMarks(messages: readonly StoredRow[]): { marked: Map<number, UnreplayableReason>; honoured: Set<number>; ignored: IgnoredRecoveryRow[] } {
  const steps = new Map<number, StoredRow>();
  const marked = new Map<number, UnreplayableReason>();
  const honoured = new Set<number>();
  const ignored: IgnoredRecoveryRow[] = [];
  for (const row of messages) {
    const { position, message, harness } = row;
    if (message.type === 'assistant') { steps.set(position, row); continue; }
    if (!isRecoveryRow(message)) continue;
    const mark = message[UNREPLAYABLE_KEY];
    const claimed = isObject(mark) && Number.isSafeInteger(mark.position) ? mark.position as number : null;
    const answers = message[ANSWERS_STEP_KEY];
    const step = claimed === null ? undefined : steps.get(claimed);
    const reason = step === undefined ? null : unreplayableReason(step.message, step.harness);
    const honours = harness === true && message[HARNESS_ROW_KEY] === true && message.type === 'tool_result'
      && claimed !== null && isObject(answers) && answers.position === claimed
      && reason !== null && !marked.has(claimed);
    if (honours) { marked.set(claimed, reason); honoured.add(position); }
    else ignored.push({ position, claimed });
  }
  return { marked, honoured, ignored };
}

/**
 * The stored rows every reader works from: without each marked step, without
 * every row that answers it (its segment's result rows, and any row a mark
 * names it in), and without each honoured recovery row. Nothing of a marked
 * step is ever sent again, run, or paired with a later call. A recovery row
 * not honoured is kept: it is read as the ordinary row it is.
 *
 * @internal
 */
export function replayableRows<T extends StoredRow>(messages: readonly T[]): { rows: T[]; marked: Map<number, UnreplayableReason>; ignored: IgnoredRecoveryRow[] } {
  const { marked, honoured, ignored } = recoveryMarks(messages);
  if (marked.size === 0) return { rows: [...messages], marked, ignored };
  const rows: T[] = [];
  const steps = new StepIdentities();
  let segment: number | null = null;
  for (const row of messages) {
    const { position, message } = row;
    if (isToolCallStep(message)) { segment = position; steps.add(position, message); }
    else if (message.type !== 'tool_result') segment = null;
    if (honoured.has(position)) continue;
    if (message.type === 'assistant' && marked.has(position)) continue;
    if (message.type === 'tool_result') {
      const named = trustedAnsweredStep(row, steps);
      if (named !== undefined ? marked.has(named) : segment !== null && marked.has(segment)) continue;
    }
    rows.push(row);
  }
  return { rows, marked, ignored };
}

/**
 * The approval ids no decision may reach after recovery: every marked step's
 * requests, and each approval recovery denied when it ended an older step
 * (a harness-recorded replaced-step row carrying the denial). @internal
 */
export function markedApprovalIds(messages: readonly StoredRow[]): Set<string> {
  const { marked } = recoveryMarks(messages);
  const ids = new Set<string>();
  const steps = new Map<number, JsonObject>();
  for (const { position, message, harness } of messages) {
    if (isToolCallStep(message)) steps.set(position, message);
    if (harness === true && message.type === 'tool_result' && Object.hasOwn(message, REPLACED_STEP_KEY)) {
      // Only approvals the step it ends asked for.
      const mark = message[REPLACED_STEP_KEY];
      const step = isObject(mark) && typeof mark.position === 'number' && mark.position < position ? steps.get(mark.position) : undefined;
      const asked = new Set(list(step?.tool_approval_requests).map((request) => text(request.approval_id)));
      for (const response of list(message.tool_approval_responses)) {
        if (response.approved === false && asked.has(text(response.approval_id))) ids.add(text(response.approval_id));
      }
    }
    if (!isToolCallStep(message) || !marked.has(position)) continue;
    for (const request of list(message.tool_approval_requests)) ids.add(text(request.approval_id));
  }
  return ids;
}

/** The approval ids the harness's started rows for the step at `index` name. */
function startedApprovalIds(messages: readonly StoredRow[], index: number): string[] {
  const position = messages[index]?.position;
  return messages.slice(index + 1).flatMap(({ message, harness }) => {
    if (harness !== true || !isStartedRow(message)) return [];
    const answers = message[ANSWERS_STEP_KEY];
    return isObject(answers) && answers.position === position ? [text((message[STARTED_KEY] as JsonObject).approval_id)] : [];
  });
}

/** One step recovery marks, and what it writes for it. @internal */
export type RecoveryPlan = { position: number; callIds: string[]; rows: JsonObject[] };

/**
 * What recovering `messages` writes, step by step, in thread order: for each
 * tool-call step the checks flag that no honoured row marks yet, first the
 * replaced denial of every older step only it superseded (`replaced`, the
 * same rows a resume writes), then its one recovery row.
 *
 * The recovery row answers, as not run, each call of the step that has no
 * result, was asked about, and never started (a started call may have run),
 * and closes each approval request naming such a call as a denial. Every
 * entry carries the code, and so does the row.
 *
 * @internal
 */
export function recoveryPlan(messages: readonly StoredRow[], recoveredAt: string): RecoveryPlan[] {
  const { marked, honoured } = recoveryMarks(messages);
  const owners = resultOwners(messages);
  const plans: RecoveryPlan[] = [];
  const olderRows = endedOlderStepRows(messages, owners, honoured);
  for (const [index, { position, message, harness }] of messages.entries()) {
    const reason = unreplayableReason(message, harness);
    if (reason === null || marked.has(position)) continue;
    const calls = list(message.tool_calls);
    const requests = list(message.tool_approval_requests);
    const asked = askedPlaces(calls, requests);
    const done = owners.get(index) ?? new Set<number>();
    const started = startedCalls(messages, index);
    // A call with no result that may have run (started, or not known to have
    // been asked of a person) reads interrupted; one asked of a person that
    // never started is not run.
    const unanswered = calls.map((call, at) => ({ call, at })).filter(({ at }) => !done.has(at));
    const mayHaveRun = (at: number): boolean => started.has(at) || !asked.has(at);
    const open = unanswered.filter(({ at }) => !mayHaveRun(at)).map(({ call }) => call);
    const openIds = new Set(open.map((call) => text(call.id)));
    const denied = new Set<string>();
    // A started call's own approval stands: it is the decision the call started under.
    const startedApprovals = new Set(startedApprovalIds(messages, index));
    const responses = requests.filter((request) => openIds.has(text(request.tool_call_id)) && !startedApprovals.has(text(request.approval_id))
      && !denied.has(text(request.approval_id)) && denied.add(text(request.approval_id)));
    const REASON = RECOVERED_REASONS[reason];
    plans.push({
      position,
      callIds: calls.map((call) => (typeof call.result_id === 'string' ? call.result_id : text(call.id))),
      // The older step's row goes before the first recovery row written.
      rows: [...(plans.length === 0 ? olderRows : []), {
        type: 'tool_result',
        tool_results: unanswered.map(({ call, at }) => ({
          ...toolResultEntry({ id: text(call.id), name: text(call.name), arguments: usableArguments(call.arguments) ?? {}, resultId: typeof call.result_id === 'string' ? call.result_id : null },
            mayHaveRun(at) ? INTERRUPTED_RESULT : REASON),
          code: mayHaveRun(at) ? PRIOR_RUN_UNCONFIRMED_CODE : RECOVERED_CODE,
        })),
        tool_approval_responses: responses.map((request) => ({ approval_id: text(request.approval_id), approved: false, reason: REASON, code: RECOVERED_CODE })),
        [ANSWERS_STEP_KEY]: { position },
        [RECOVERY_DENIAL_KEY]: { code: RECOVERED_CODE },
        [UNREPLAYABLE_KEY]: { reason, recovered_at: recoveredAt, position },
        [HARNESS_ROW_KEY]: true,
      }],
    });
  }
  return plans;
}

/**
 * The row ending the parked step that only flagged steps superseded, or none.
 *
 * The flagged steps (every step the checks flag, marked already or not) are
 * left out of everything once recovery has run. A step that asked for
 * approval, that a flagged step superseded, and that nothing else supersedes
 * once every flagged step is left out, would read as pending again: its
 * approvals could be decided and its calls run. So each of its calls without
 * a result is ended, in one row marked with the step it answers: a call that
 * may have run (a started row names it, or no approval request names it)
 * reads interrupted with prior_run_unconfirmed, and any other reads replaced,
 * its approval denied in the same row, so no later decision reaches it.
 * Written once: afterwards every call of it has a result.
 */
function endedOlderStepRows(messages: readonly StoredRow[], owners: Map<number, Set<number>>, honoured: ReadonlySet<number>): JsonObject[] {
  const flagged = new Set(messages.flatMap(({ position, message, harness }) => (unreplayableReason(message, harness) === null ? [] : [position])));
  if (flagged.size === 0) return [];
  // Supersession read as every reader reads it: without the recovery rows,
  // and then, as readers read it once recovery has run, without every flagged
  // step and every row answering one.
  const view = messages.filter(({ position }) => !honoured.has(position));
  const without = withoutSteps(view, flagged);
  const inView = new Map(view.map((row, at) => [row, at]));
  const inWithout = new Map(without.map((row, at) => [row, at]));
  return messages.flatMap((row, at) => {
    const step = row.message;
    if (flagged.has(row.position) || !isToolCallStep(step) || list(step.tool_approval_requests).length === 0) return [];
    const viewAt = inView.get(row);
    const withoutAt = inWithout.get(row);
    if (viewAt === undefined || withoutAt === undefined) return [];
    const by = supersededAt(view, viewAt);
    if (by === -1 || !flagged.has(view[by]!.position) || supersededAt(without, withoutAt) !== -1) return [];
    const done = owners.get(at) ?? new Set<number>();
    const started = startedCalls(messages, at);
    const requests = list(step.tool_approval_requests);
    const asked = askedPlaces(list(step.tool_calls), requests);
    const open = list(step.tool_calls).map((call, place) => ({ call, place })).filter(({ place }) => !done.has(place));
    if (open.length === 0) return [];
    const mayHaveRun = (place: number): boolean => started.has(place) || !asked.has(place);
    // The approvals of the calls ended as replaced are denied: a started
    // call's approval stands, as the decision it started under.
    const replaced = new Set(open.filter(({ place }) => !mayHaveRun(place)).map(({ call }) => text(call.id)));
    const startedApprovals = new Set(startedApprovalIds(messages, at));
    const denied = new Set<string>();
    const denials = requests.filter((request) => replaced.has(text(request.tool_call_id)) && !startedApprovals.has(text(request.approval_id))
      && !denied.has(text(request.approval_id)) && denied.add(text(request.approval_id)))
      .map((request) => ({ approval_id: text(request.approval_id), approved: false, reason: REPLACED_STEP_RESULT }));
    return [{
      ...toolResultRow(open.map(({ call, place }) => {
        const entry = toolResultEntry({
          id: text(call.id), name: text(call.name), arguments: usableArguments(call.arguments) ?? {},
          resultId: typeof call.result_id === 'string' ? call.result_id : null,
        }, mayHaveRun(place) ? INTERRUPTED_RESULT : REPLACED_STEP_RESULT);
        return mayHaveRun(place) ? { ...entry, code: PRIOR_RUN_UNCONFIRMED_CODE } as ToolResultEntry : entry;
      }), denials),
      [REPLACED_STEP_KEY]: { position: row.position },
    } as JsonObject];
  });
}

/**
 * The places of a step's calls known to have been asked of a person: a call
 * whose id an approval request names, where the requests naming that id are
 * at least as many as the calls carrying it. Where fewer requests name an id
 * than calls carry it, which of those calls was asked cannot be told, so none
 * of them is known to have been.
 */
function askedPlaces(calls: readonly JsonObject[], requests: readonly JsonObject[]): Set<number> {
  const named = new Map<string, number>();
  for (const request of requests) named.set(text(request.tool_call_id), (named.get(text(request.tool_call_id)) ?? 0) + 1);
  const carried = new Map<string, number>();
  for (const call of calls) carried.set(text(call.id), (carried.get(text(call.id)) ?? 0) + 1);
  const places = new Set<number>();
  calls.forEach((call, place) => {
    const id = text(call.id);
    if ((named.get(id) ?? 0) > 0 && (named.get(id) ?? 0) >= (carried.get(id) ?? 0)) places.add(place);
  });
  return places;
}

/**
 * `rows` without the assistant rows at `positions` and every row answering
 * one: its segment's result rows, and any row whose mark names it. The same
 * rows `replayableRows` leaves out for marked steps.
 */
function withoutSteps<T extends StoredRow>(rows: readonly T[], positions: ReadonlySet<number>): T[] {
  const kept: T[] = [];
  const steps = new StepIdentities();
  let segment: number | null = null;
  for (const row of rows) {
    const { position, message } = row;
    if (isToolCallStep(message)) { segment = position; steps.add(position, message); }
    else if (message.type !== 'tool_result') segment = null;
    if (message.type === 'assistant' && positions.has(position)) continue;
    if (message.type === 'tool_result') {
      const named = trustedAnsweredStep(row, steps);
      if (named !== undefined ? positions.has(named) : segment !== null && positions.has(segment)) continue;
    }
    kept.push(row);
  }
  return kept;
}

/**
 * The rows answering replaced steps' open calls, each with the replaced
 * denial, one row per step, marked with the step it answers.
 *
 * @internal
 */
export function replacedStepRows(steps: readonly { position: number; calls: JsonObject[] }[]): JsonObject[] {
  return steps.map(({ position, calls }) => ({
    ...toolResultRow(calls.map((call) => toolResultEntry(
      {
        id: typeof call.id === 'string' ? call.id : '',
        name: typeof call.name === 'string' ? call.name : '',
        // Parsed, as every result records its call's arguments.
        arguments: usableArguments(call.arguments) ?? {},
        resultId: typeof call.result_id === 'string' ? call.result_id : null,
      },
      REPLACED_STEP_RESULT,
    ))),
    [REPLACED_STEP_KEY]: { position },
  }) as JsonObject);
}
