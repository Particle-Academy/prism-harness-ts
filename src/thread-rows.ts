import type { JsonObject, JsonValue } from './json.js';
import { notShownByContent } from './older-step-calls.js';
import { usableArguments } from './tool-arguments.js';
import { callsMeant, losesDigits, questionsApart, secondQuestions, showsNothing, text, unclearQuestions } from './unclear-questions.js';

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
    // The stored row of this very step: the newest assistant row, as in the view.
    const stored = [...rows].reverse().find(candidate => candidate.type === 'assistant');
    const own = list(stored?.tool_approval_requests);
    const scope = own.length === requests.length && own.every(request => ids.has(request.approval_id)) ? stored?.harness_tool_names : undefined;
    if (Array.isArray(scope) && scope.every((name): name is string => typeof name === 'string' && name !== '' && name !== '*')) {
      return {names: [...new Set(scope)], legacy: false};
    }
    // A step that repeats a call id approves nothing (G-392).
    if (repeatsCallIds(list(row.tool_calls), questionsApart(requests))) return {names: [], legacy: true};
    const approvedCalls = new Set(requests.filter(request => typeof request.approval_id === 'string' && decisions.get(request.approval_id) === true)
      .map(request => request.tool_call_id));
    const unclear = unclearQuestions(list(row.tool_calls), requests);
    const names = list(row.tool_calls).filter((call, place) => !unclear.has(place) && approvedCalls.has(call.id) && typeof call.name === 'string' && call.name !== '' && call.name !== '*')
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

    case 'tool_result': {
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
          answersRead(row),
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
    }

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
      return toolResultRow([], answersRead(row));

    // No client can send an entry that is no object.
    case UNREADABLE_ENTRY:
      return null;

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

/**
 * The results of one step as the model is sent them: in the order of its
 * `calls` where two of them share an id. A provider can be sent a result with
 * its call id alone, and then only the order shows which call it is of. The
 * stored rows keep their order. `made`: the place of each result that was made
 * for a call here. Any other is of the first call left with its id, tool and
 * arguments. When one result fits no call left by its arguments, no result
 * with that id and tool is placed by its arguments: they take the calls left
 * with that id and tool in the order they were stored, never one of another
 * tool; where none is left, they go behind all the calls. No entry is added,
 * left out or changed.
 *
 * Accepted: where the changed arguments an older version stored are the
 * arguments of the calls in another order, each result fits a call, and the
 * results are read in that order.
 */
function inCallOrder(
  calls: readonly ToolCallRow[],
  results: readonly ToolResultEntry[],
  made: ReadonlyMap<ToolResultEntry, number>,
): readonly ToolResultEntry[] {
  if (new Set(calls.map(({ id }) => id)).size === calls.length) return results;
  const keys = calls.map((call) => resultKey(toolResultEntry(call, '')));
  const taken = new Set(made.values());
  const placed = results.map((entry) => {
    const own = resultKey(entry);
    const at = made.get(entry) ?? keys.findIndex((key, place) => !taken.has(place) && key === own);
    taken.add(at);
    return { entry, at };
  });
  // An application may have stored other arguments than its call has, and so did 0.11.3 and older where a tool changed its own: even to those of another call.
  const keyOf = (entry: ToolResultEntry): string => ownerKey(entry.tool_call_id, entry.tool_name);
  const unsure = new Set(placed.filter(({ at }) => at === -1).map(({ entry }) => keyOf(entry)));
  const loose = placed.filter(({ entry }) => !made.has(entry) && unsure.has(keyOf(entry)));
  for (const { at } of loose) taken.delete(at);
  for (const one of loose) {
    const at = calls.findIndex((call, place) => !taken.has(place) && ownerKey(call.id, call.name) === keyOf(one.entry));
    taken.add(at);
    one.at = at === -1 ? calls.length : at;
  }
  return placed.sort((a, b) => a.at - b.at).map(({ entry }) => entry);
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
 * empty id is an id like any other) or among its approval requests, or
 * whose approval requests repeat an APPROVAL id. A decision reaches a call
 * through the approval id and the call id its request names, so such a step
 * cannot say which call a decision belongs to (G-392, G-397).
 *
 * @internal
 */
export function repeatsCallIds(calls: readonly JsonObject[], requests: readonly JsonObject[]): boolean {
  const ids = calls.map((call) => text(call.id));
  const asked = requests.map((request) => text(request.tool_call_id));
  const approvals = requests.map((request) => text(request.approval_id));

  return new Set(ids).size !== ids.length || new Set(asked).size !== asked.length || new Set(approvals).size !== approvals.length;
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

/** The step position a harness result row names, if it names one. */
function answeredStep(row: JsonObject): number | undefined {
  const mark = row[ANSWERS_STEP_KEY] ?? (isReplacedStepRow(row) ? row[REPLACED_STEP_KEY] : undefined);
  return isObject(mark) && typeof mark.position === 'number' ? mark.position : undefined;
}

/**
 * The stored rows without each yes that is no answer to its question. A yes in a
 * row before the first one that asks under its id was given before anybody asked.
 * A row of the harness that names its step, or holds a result, only repeats the
 * decisions stored when that step was resolved: each of them stands in a row of
 * its own too, and counts there or not at all. A person's decision is stored
 * without a mark and without a result. A yes under an id nobody asks under stays,
 * and so does every no. Every reader that acts on a yes reads these rows. Nothing
 * stored is changed.
 *
 * @internal
 */
export function withOwnYeses<T extends StoredRow>(messages: readonly T[]): T[] {
  const asked = new Map([...once(messages, questionsAsked)].reverse().map(({ approvalId, row }): [string, number] => [approvalId, row]));
  return messages.map((entry, index) => {
    const { message, harness } = entry;
    const repeats = harness === true && (answeredStep(message) !== undefined || list(message.tool_results).length > 0);
    const counts = (one: JsonObject): boolean => one.approved !== true || (repeats ? !asked.has(text(one.approval_id)) : index >= (asked.get(text(one.approval_id)) ?? 0));
    // The form of 0.3.0: the row itself is the answer.
    if (message.type === 'tool_approval_response') return counts(message) ? entry : { ...entry, message: toolResultRow([]) };
    const { tool_approval_responses: answers } = message;
    if (!Array.isArray(answers)) return entry;
    const left = answers.filter((one) => !isObject(one) || counts(one));
    return left.length === answers.length ? entry : { ...entry, message: { ...message, tool_approval_responses: left } };
  });
}

/**
 * G-410: what the model reads of a call that may have run and has no result. A
 * call whose start is stored is not started again.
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

/** The rows after the step at `index` and before the next tool-call step. */
function ownRows(messages: readonly StoredRow[], index: number): readonly StoredRow[] {
  let next = index + 1;
  while (next < messages.length && !isToolCallStep(messages[next]!.message)) next += 1;
  return messages.slice(index + 1, next);
}

/** What was read from a list of rows, by that list. Never used behind an `await`: a row can have changed by then. */
const readings = new WeakMap<readonly StoredRow[], Map<unknown, unknown>>();

/** What `read` makes of `messages`, read once for all its steps. */
function once<T>(messages: readonly StoredRow[], read: (messages: readonly StoredRow[]) => T): T {
  const kept = readings.get(messages) ?? new Map<unknown, unknown>();
  if (kept.size === 0) queueMicrotask(() => readings.delete(messages));
  if (!kept.has(read)) readings.set(messages, kept.set(read, read(messages)));
  return kept.get(read) as T;
}

/** A call of a stored step, by the index of the step and its place in it. */
type NamedCall = { step: number; place: number; call: JsonObject };

/** The calls a stored row may hold a result of, without saying which of them it is for. Set by `withOwnIds()`. */
const heldBy = new WeakMap<JsonObject, readonly NamedCall[]>();

/** The results `withOwnIds()` reads for a call that their call id does not name: only its second id fits. */
const bySecondId = new WeakSet<JsonObject>();

/** The results a stored row holds. In the form of 0.3.0 the row itself is one. */
const resultsIn = (message: JsonObject): JsonObject[] => (Array.isArray(message.tool_results) ? list(message.tool_results) : [message]);

/**
 * The stored rows, with each result the application recorded under a call's
 * second id (`result_id`) read as that call's result: the entry names the call
 * by its own ids. THE rule for which call a result names, for the run, for the
 * request and for what is recorded: every reader of results reads these rows.
 *
 * - A call's own id goes first. A second id beside it that is not the call's
 *   is read as the call's own.
 * - The two ids of a result name two different calls, or its id could mean two
 *   calls of one step: it is no result of either, and none of them starts.
 * - Only the second id of a result fits, and it is the own id of an earlier call
 *   and the second id of one of the step: the same.
 * - Any other call of the step that one of the two ids could mean does not
 *   start either.
 * - Several steps have a call with that id: the call of the step the result
 *   stands behind, unless its arguments fit one earlier call alone. Then it is
 *   that call's, and the later call does not start.
 * - An id that is no call's changes nothing.
 *
 * A result in a form nobody can read, in a row of a type the harness does not
 * know, or in a row with a copied `harness_started`, stops the calls it names.
 * Nothing stored is changed, and no row the harness recorded is read anew.
 *
 * @internal
 */
export function withOwnIds<T extends StoredRow>(messages: readonly T[]): T[] {
  const own = new Map<string, NamedCall[]>();
  const second = new Map<string, NamedCall[]>();
  const add = (to: Map<string, NamedCall[]>, id: string, one: NamedCall): void => { to.set(id, [...(to.get(id) ?? []), one]); };
  let segment = -1;
  return messages.map((entry, index) => {
    const { message, harness } = entry;
    if (isToolCallStep(message)) {
      segment = index;
      list(message.tool_calls).forEach((call, place) => {
        const one = { step: index, place, call };
        add(own, text(call.id), one);
        if (typeof call.result_id === 'string' && call.result_id !== '') add(second, call.result_id, one);
      });
      return entry;
    }
    if (segment === -1 || harness === true || OTHER_ROWS.has(text(message.type))) return entry;

    const held: NamedCall[] = [];
    const here = ({ step }: NamedCall): boolean => step === segment;
    const named = (one: JsonObject): { id: string; other: string; byOwn: NamedCall[]; byId: NamedCall[]; byOther: NamedCall[]; inThisStep: NamedCall[] } => {
      const id = text(one.tool_call_id);
      const other = nullableText(one.tool_call_result_id) ?? '';
      // No id is the id of a call only behind a step that has a call without one.
      const byOwn = (own.get(id) ?? []).filter((call) => id !== '' || here(call));
      const bySecond = second.get(id) ?? [];
      const byOther = other === '' ? [] : [...new Set([...(own.get(other) ?? []), ...(second.get(other) ?? [])])];
      return { id, other, byOwn, byId: byOwn.length > 0 ? byOwn : bySecond, byOther, inThisStep: [...byOwn, ...bySecond, ...byOther].filter(here) };
    };
    /** The result under its call's own ids, or nothing where it is not clear which call it is for. */
    const read = (one: JsonObject): JsonObject[] => {
      const { id, other, byOwn, byId, byOther, inThisStep } = named(one);
      const both = byId.filter((call) => byOther.includes(call));
      if (byId.length > 0 && byOther.length > 0 && both.length === 0) { held.push(...byId, ...byOther, ...inThisStep); return []; }
      // Only its second id fits, and that is the own id of an earlier call and the second id of one of this step.
      if (byId.length === 0 && own.has(other) && !own.get(other)!.some(here) && byOther.some(here)) {
        held.push(...byOther, ...(id === '' ? [...own.values()].flat().filter(here) : []));
        return [];
      }
      if (byOwn.length > 0) {
        held.push(...inThisStep.filter((call) => !byOwn.includes(call)));
        if (other === '' || byOwn.some(({ call }) => (nullableText(call.result_id) ?? text(call.id)) === other)) return [one];
        return [{ ...one, tool_call_result_id: byOwn.length === 1 ? nullableText(byOwn[0]!.call.result_id) : null }];
      }
      const found = both.length > 0 ? both : byId.length > 0 ? byId : byOther;
      if (found.length === 0) return [one];
      const inStep = found.filter(here);
      const args = canonicalJson(usableArguments(one.args) ?? {});
      const fitting = args === '{}' ? [] : found.filter(({ call }) => canonicalJson(usableArguments(call.arguments) ?? {}) === args);
      const target = fitting.length === 1 && !here(fitting[0]!) ? fitting[0] : inStep.length === 1 ? inStep[0] : found.length === 1 ? found[0] : undefined;
      // Two calls of the step under one own id: the result cannot name one of them.
      if (target === undefined || own.get(text(target.call.id))!.some((call) => call !== target && call.step === target.step)) { held.push(...found, ...inThisStep); return []; }
      held.push(...inThisStep.filter((call) => call !== target));
      // A result without a call id stops the other calls of its step, as before.
      if (id === '') held.push(...[...own.values()].flat().filter((call) => here(call) && call !== target));
      const read = { ...one, tool_call_id: text(target.call.id), tool_call_result_id: nullableText(target.call.result_id) };
      bySecondId.add(read);
      return [read];
    };

    const known = message.type === 'tool_result';
    const { tool_results: results, result } = message;
    const unread: JsonObject[] = Array.isArray(results) ? (known ? [] : results.filter(isObject)) : isObject(results) ? [results] : [];
    let row = message;
    if (known && Array.isArray(results)) {
      const entries = results.flatMap((one): JsonValue[] => (isObject(one) ? read(one) : [one]));
      if (entries.length !== results.length || entries.some((one, at) => one !== results[at])) row = { ...message, tool_results: entries };
    }
    // The form of 0.3.0: the row itself is the result.
    if (known && !Array.isArray(results) && !Array.isArray(message.tool_approval_responses)) row = read(message)[0] ?? { ...message, tool_results: results ?? [] };
    else if (result !== undefined && !(result === null && Array.isArray(results))) unread.push(message);
    for (const one of unread) {
      const { byOwn, inThisStep } = named(one);
      held.push(...inThisStep.filter((call) => !byOwn.includes(call)));
    }
    // The harness's own mark, copied into a row of the application: no view shows a result in it.
    if (isStartedRow(message)) for (const one of [...list(results), ...(result === undefined ? [] : [message])]) held.push(...named(one).inThisStep);
    if (held.length > 0) heldBy.set(row = row === message ? { ...row } : row, held);
    return row === message ? entry : { ...entry, message: row };
  });
}

/** The calls `withOwnIds()` found a result for that may be of another call too, by the index of their step. */
function heldCalls(messages: readonly StoredRow[]): Map<number, number[]> {
  const held = new Map<number, number[]>();
  for (const { message } of messages) for (const { step, place } of heldBy.get(message) ?? []) held.set(step, [...(held.get(step) ?? []), place]);
  return held;
}

/**
 * The positions, in the step at `index`, of the calls that may have run and
 * are never started: those with a stored start (`startsOf`), and those with a
 * stored result nobody can read (`unreadableResults`), unless a person refused
 * the call and it has no start.
 *
 * @internal
 */
export function startedCalls(messages: readonly StoredRow[], index: number): Set<number> {
  const started = startsOf(messages, index);
  const unreadable = unreadableResults(messages, index);
  if (unreadable.size === 0) return started;
  const refused = refusedCalls(messages, index);
  return new Set([...started, ...[...unreadable].filter((place) => !refused.has(place))]);
}

/**
 * The calls of the step at `index` for which a row before the next step may
 * hold a result nobody can read: a list of results that is no list, an entry
 * that is no object, or one without a call id where every call has one. Only
 * the call it names; where it names none, it can be the result of any. In a row
 * of a type the harness does not know, any result that names a call. A `result`
 * on the row itself counts in the same way where the view does not read it. So
 * does a result of which it is not clear which call it is for (`withOwnIds`).
 */
function unreadableResults(messages: readonly StoredRow[], index: number): Set<number> {
  const ids = list(messages[index]?.message.tool_calls).map((call) => text(call.id));
  return new Set(ownRows(messages, index).flatMap(({ message }) => {
    const known = message.type === 'tool_result';
    if (!known && OTHER_ROWS.has(text(message.type))) return [];
    const placesOf = (id: string): number[] => ids.flatMap((one, place) => (id === '' || one === id ? [place] : []));
    const { tool_results: results, tool_approval_responses: answers } = message;
    // The row's own result counts as an entry of a list does, unless the view reads it: it does where the row has neither list. `null` beside a list is no result.
    const viewed = known && !Array.isArray(results) && !Array.isArray(answers);
    const lone = text(message.tool_call_id);
    const none = message.result === undefined || (message.result === null && Array.isArray(results));
    const itself = none || (lone === '' ? !known || ids.includes('') : viewed) ? [] : placesOf(lone);
    if (results === undefined || results === null || results === '' || (typeof results === 'object' && Object.keys(results).length === 0)) return itself;
    return [...itself, ...(Array.isArray(results) ? results : [results]).flatMap((entry) => {
      const id = isObject(entry) ? text(entry.tool_call_id) : '';
      return (known ? Array.isArray(results) && isObject(entry) && (id !== '' || ids.includes('')) : id === '') ? [] : placesOf(id);
    })];
  }).concat(once(messages, heldCalls).get(index) ?? []));
}

/**
 * The positions, in the step at `index`, of the calls a started row names:
 * only a row the harness recorded, naming this step by position, and a call
 * of it with the started row's id and tool name (the first such call not
 * already named, occurrence by occurrence). A start that fits no step, or
 * stands in a row of another type, counts for the calls it stands behind:
 * those with its call id or its approval, or every one of them where it names
 * neither.
 */
function startsOf(messages: readonly StoredRow[], index: number): Set<number> {
  const calls = list(messages[index]?.message.tool_calls);
  const started = new Set<number>();
  for (const { at: row, mark } of once(messages, startMarks).get(messages[index]?.position) ?? []) {
    if (row <= index) continue;
    const at = calls.findIndex((call, place) => !started.has(place) && text(call.id) === text(mark.tool_call_id) && text(call.name) === text(mark.tool_name));
    if (at !== -1) started.add(at);
  }
  for (const { message, harness } of ownRows(messages, index)) {
    if (harness !== true || message[STARTED_KEY] === undefined || (isStartedRow(message) && fitsAStep(messages, message))) continue;
    const mark = message[STARTED_KEY];
    const [id, approval] = isObject(mark) ? [text(mark.tool_call_id), text(mark.approval_id)] : ['', ''];
    const asked = list(messages[index]!.message.tool_approval_requests).filter((request) => approval !== '' && text(request.approval_id) === approval).map((request) => text(request.tool_call_id));
    calls.forEach((call, place) => { if ((id === '' && approval === '') || (id !== '' && text(call.id) === id) || asked.includes(text(call.id))) started.add(place); });
  }
  return started;
}

/** The stored starts, by the position of the step each names. */
function startMarks(messages: readonly StoredRow[]): Map<JsonValue | undefined, { at: number; mark: JsonObject }[]> {
  const found = new Map<JsonValue | undefined, { at: number; mark: JsonObject }[]>();
  for (const [at, { message, harness }] of messages.entries()) {
    const answers = message[ANSWERS_STEP_KEY];
    if (harness === true && isStartedRow(message) && isObject(answers)) found.set(answers.position, [...(found.get(answers.position) ?? []), { at, mark: message[STARTED_KEY] as JsonObject }]);
  }
  return found;
}

/** Whether a stored start names a step by its position, a call of it by id and tool, and a question of it about that call. */
function fitsAStep(messages: readonly StoredRow[], row: JsonObject): boolean {
  const { [STARTED_KEY]: mark, [ANSWERS_STEP_KEY]: answers } = row;
  if (!isObject(mark) || !isObject(answers)) return false;
  const step = messages.findIndex(({ position, message }) => position === answers.position && isToolCallStep(message));
  const calls = list(messages[step]?.message.tool_calls);
  return once(messages, questionsAsked).some((question) => question.step === step && question.approvalId === text(mark.approval_id)
    && callsMeant(calls, question.callId).some((place) => text(calls[place]!.id) === text(mark.tool_call_id) && text(calls[place]!.name) === text(mark.tool_name)));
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

/** A tool-call step of the replay view: its row, the rows shown with it, and every result placed there, as stored. */
interface ReplayStep {
  /** Its place among the stored rows. */
  index: number;
  row: JsonObject;
  calls: JsonObject[];
  /** The ids of its calls, and their ids with their tool names. */
  ids: Set<string>;
  keys: Set<string>;
  /** Answers to a replaced step, the rows of the step's own segment, and results stored after a later step. */
  rows: [ToolResultRow[], JsonObject[], ToolResultRow[]];
  results: { row: ToolResultRow; at: number; zone: number; app: boolean; from: number; second: boolean }[];
}

/**
 * The stored rows in the order the model is shown them (G-412), each host
 * assistant row without provider content that is not its own (G-415,
 * `withoutHostToolItems`), and each result with the call it is for:
 *
 * - One the harness recorded goes with the step its mark names, where that step
 *   has a call with its id and tool name (the rule of `resultOwners()`).
 * - Any other goes with the newest step before it that has a call with its id
 *   and tool name. Where several steps have one and a further step stands
 *   between, it goes with the only call that has its arguments, when that call
 *   may have run, nobody refused it and it has no result yet, else with none.
 *   Where no step has one, it goes with the step whose segment holds it, if a
 *   call there has its id.
 * - One that fits no call is left out: a provider refuses a result without its
 *   call, on every later request.
 *
 * In a step that does not repeat an id, a call is shown ONE result. That is the
 * newest the application recorded with the call's arguments. One it recorded
 * with other arguments counts where the call has no result of the harness, or
 * where no earlier step has a call with that id and tool name: a server can
 * number the calls of every turn from the same id, and a late result for an
 * earlier turn is not the later call's. Otherwise it is the newest result of
 * the harness. A result the application recorded after a person refused the call,
 * which never started, is not shown (`refusedCalls`). Nor is one it recorded after
 * a later step for a call whose own outcome the harness has stored, nor one that only
 * the call's second id names where the harness has stored what its tool gave. `late` gets
 * the results that landed with a later call under the same id, which keeps its
 * own, and whose arguments are those of one earlier call alone: by the index
 * of that step and the call's id. One without arguments fits none of them.
 *
 * Nothing stored is changed. `threadView()` then puts every result directly
 * after its own step.
 *
 * @internal
 */
export function replayRows(messages: readonly StoredRow[], late = new Map<number, Map<string, string>>()): JsonObject[] {
  const before: JsonObject[] = [];
  const steps: ReplayStep[] = [];
  const byPosition = new Map<number, ReplayStep>();
  /** The steps that have a call with an id and tool name, in order. */
  const holding = new Map<string, ReplayStep[]>();
  const keyOf = (call: JsonObject): string => ownerKey(text(call.id), text(call.name));
  const add = <K, V>(map: Map<K, V[]>, key: K, value: V): void => { const held = map.get(key); if (held === undefined) map.set(key, [value]); else held.push(value); };
  const print = (value: JsonValue | undefined): string => canonicalJson(usableArguments(value) ?? {});
  /** Those of `among` whose call with this id and tool has these arguments. None without arguments: they fit no call more than another. */
  const fitting = (among: ReplayStep[], key: string, args: JsonObject): ReplayStep[] => (print(args) === '{}' ? [] : among.filter(({ calls }) => calls.some((call) => keyOf(call) === key && print(call.arguments) === print(args))));

  for (const [index, { position, message, harness }] of messages.entries()) {
    if (isToolCallStep(message)) {
      const calls = list(message.tool_calls);
      const step: ReplayStep = { index, row: withoutHostToolItems(message, harness), calls, ids: new Set(calls.map((call) => text(call.id))), keys: new Set(calls.map(keyOf)), rows: [[], [], []], results: [] };
      steps.push(step);
      byPosition.set(position, step);
      for (const key of step.keys) add(holding, key, step);
      continue;
    }
    const segment = steps.at(-1);
    if (message.type !== 'tool_result' || isStartedRow(message)) { (segment?.rows[1] ?? before).push(withoutHostToolItems(message, harness)); continue; }

    const replaced = isReplacedStepRow(message);
    const mark = harness === true ? answeredStep(message) : undefined;
    const named = mark === undefined ? undefined : byPosition.get(mark);
    // The answer to a replaced step is shown with that step only, and only where the harness recorded it.
    if (replaced && named === undefined) continue;
    const plain: JsonObject = { ...message };
    delete plain[REPLACED_STEP_KEY];
    const { tool_results: results, tool_approval_responses: decisions } = threadView([plain])[0] as ToolResultRow;
    const second = new Set(results.filter((_entry, at) => bySecondId.has(resultsIn(message)[at]!)));

    const placed = new Map<ReplayStep, ToolResultEntry[]>();
    for (const entry of results) {
      const key = ownerKey(entry.tool_call_id, entry.tool_name);
      const holders = holding.get(key) ?? [];
      // Behind a further step, a result of the application can be of any call with its id and tool: it is shown where it fits one of them alone.
      const unsure = harness !== true && holders.length > 1 && holders.at(-1) !== segment && fitting(holders, key, entry.args).length !== 1;
      const target = named?.keys.has(key) === true ? named
        : replaced || unsure ? undefined
          : holders.at(-1) ?? (segment?.ids.has(entry.tool_call_id) === true ? segment : undefined);
      if (target !== undefined) add(placed, target, entry);
    }
    // The decisions stay with the step the row names, or where they are stored.
    const home = named ?? segment;
    if (home === undefined) { if (decisions.length > 0) before.push(toolResultRow([], decisions)); }
    else if (!placed.has(home) && (decisions.length > 0 || results.length === 0)) placed.set(home, []);
    for (const [step, entries] of placed) {
      const row = toolResultRow(entries, step === home ? decisions : []);
      const zone = replaced ? 0 : step === segment ? 1 : 2;
      step.rows[zone]!.push(row);
      entries.forEach((entry, at) => { step.results.push({ row, at, zone, app: harness !== true, from: index, second: second.has(entry) }); });
    }
  }

  const dropped = new Set<ToolResultEntry>();
  const entryOf = ({ row, at }: ReplayStep['results'][number]): ToolResultEntry => row.tool_results[at]!;
  /** What a tool gave stays: the results that only the second id of the call names, where the harness has stored an outcome. */
  const passedOver = (found: ReplayStep['results']): ReplayStep['results'] => (found.some((one) => !one.app && isOutcome(entryOf(one).result)) ? found.filter((one) => one.second) : []);
  for (const step of steps) {
    const given = new Map<string, ReplayStep['results']>();
    for (const one of step.results) add(given, entryOf(one).tool_call_id, one);
    if (repeatsCallIds(step.calls, [])) {
      for (const found of given.values()) for (const one of passedOver(found)) dropped.add(entryOf(one));
      continue;
    }
    let refused: Map<number, Refusal> | undefined;
    for (const [place, call] of step.calls.entries()) {
      const found = given.get(text(call.id));
      if (found === undefined) continue;
      const no = found.some((one) => one.app || NOT_RUN.test(entryOf(one).result)) ? (refused ??= refusedCalls(messages, step.index)).get(place) : undefined;
      const refusedBefore = no === undefined ? [] : found.filter((one) => one.app && one.from > no.at);
      // An earlier version could repeat such a result in a row of its own.
      const over = new Set(refusedBefore.length === 0 ? [] : found.filter((one) => refusedBefore.includes(one) || (!one.app && entryOf(one).result !== no!.read
        && refusedBefore.some((other) => entryOf(other).result === entryOf(one).result && print(entryOf(other).args) === print(entryOf(one).args)))));
      const behind = found.filter((one) => one.app && one.zone === 2);
      if (behind.length > 0 && found.some((one) => !one.app && !NO_OUTCOME.test(entryOf(one).result) && !found.some((other) => other.app && other.from < one.from && entryOf(other).result === entryOf(one).result))
        && (startsOf(messages, step.index).has(place) || neededNobody(messages, step.index, step.row, place))) for (const one of behind) over.add(one);
      // It fits an earlier call with this id and tool, not this one.
      for (const one of behind) if (holding.get(keyOf(call))![0] !== step && print(entryOf(one).args) !== print(call.arguments)) over.add(one);
      for (const one of passedOver(found)) over.add(one);
      for (const one of over) dropped.add(entryOf(one));
      const all = found.filter((one) => !over.has(one));
      if (all.length === 0) continue;
      const app = all.filter((one) => one.app);
      const own = all.filter((one) => !one.app);
      const exact = all.length === 1 ? [] : app.filter((one) => print(entryOf(one).args) === print(call.arguments));
      const ofHarness = own.filter(({ zone }) => zone !== 0).at(-1) ?? own.at(-1);
      const other = ofHarness === undefined || holding.get(keyOf(call))![0] === step ? app.at(-1) : undefined;
      const pick = (exact.at(-1) ?? other ?? ofHarness)!;
      const shown = { ...entryOf(pick), tool_name: text(call.name) };
      // The refusal is read instead of any text that says the call did not run. A tool nobody is asked about can have given such a text itself.
      if (!pick.app && NOT_RUN.test(shown.result) && no !== undefined && !neededNobody(messages, step.index, step.row, place)) shown.result = no.read;
      // 0.11.3 stored this text also where nothing shows whether the call had started.
      else if (!pick.app && shown.result === REPLACED_STEP_RESULT && messages[step.index]!.harness !== true && !neverApproved(messages, step.index, place)) shown.result = unstoredTexts(messages, step.index, stepAt(messages, step.index)).get(place) ?? shown.result;
      const same = holding.get(keyOf(call))!;
      for (const one of pick.app ? [] : found.filter((each) => each.app && print(entryOf(each).args) !== print(call.arguments))) {
        const [meant, ...others] = fitting(same.slice(0, same.indexOf(step)), keyOf(call), entryOf(one).args);
        if (meant !== undefined && others.length === 0 && !repeatsCallIds(meant.calls, [])) late.set(meant.index, (late.get(meant.index) ?? new Map<string, string>()).set(text(call.id), entryOf(one).result));
      }
      // In the place of the first of them, as `fold()` keeps it.
      const [first] = [...all].sort((a, b) => a.zone - b.zone);
      for (const one of all) if (one !== first) dropped.add(entryOf(one));
      first!.row.tool_results[first!.at] = shown;
    }
  }

  const kept = (row: JsonObject): JsonObject[] => {
    const results = row.type === 'tool_result' && !isStartedRow(row) ? (row as ToolResultRow).tool_results : [];
    const left = results.filter((entry) => !dropped.has(entry));
    if (left.length === results.length) return [row];
    return left.length === 0 && (row as ToolResultRow).tool_approval_responses.length === 0 ? [] : [toolResultRow(left, (row as ToolResultRow).tool_approval_responses)];
  };
  return [...before, ...steps.flatMap(({ row, rows }) => [row, ...rows.flat().flatMap(kept)])];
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
 * content ONLY when it is that row's own: its tool items are the row's tool
 * calls exactly (id and name, as a multiset), its text is the row's content,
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
  // A step with a call its content does not place after the last fallback block
  // can only be sent without that content (`notShownByContent`).
  if (harness === true && row.type === 'assistant' && isObject(row.additional_content) && list(row.tool_calls).some((call) => notShownByContent(row.additional_content, { id: text(call.id), name: text(call.name) }))) {
    const kept: JsonObject = { ...row.additional_content };
    for (const key of PROVIDER_CONTENT_KEYS) delete kept[key];
    return { ...row, additional_content: kept };
  }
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
  const own = callPrints(list(row.tool_calls).map((call) => [text(call.id), text(call.name)]));
  const content = typeof row.content === 'string' ? row.content : '';
  const outputItems = additional.output_items;
  const contentBlocks = additional.content_blocks;
  const openaiOwn = !Array.isArray(outputItems) || (
    !outputItems.some((item) => isObject(item) && item.type === 'function_call_output')
    && callPrints(outputItems.filter(isObject).filter((item) => item.type === 'function_call').map((item) => [text(item.id), text(item.name)])) === own
    && openaiText(outputItems) === content);
  // A fallback block changes which blocks prism-ts sends (from the last one
  // on, every block; before it, no tool_use), so blocks that hold one are not
  // judged: they are never the host's own content to send.
  const anthropicOwn = !Array.isArray(contentBlocks) || (
    !contentBlocks.some((block) => isObject(block) && block.type === 'fallback')
    && callPrints(contentBlocks.filter(isObject).filter((block) => block.type === 'tool_use').map((block) => [text(block.id), text(block.name)])) === own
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

/** A multiset of (id, name) pairs, as one comparable string. */
function callPrints(pairs: [string, string][]): string {
  return pairs.map(([id, name]) => `${id.length}:${id}${name.length}:${name}`).sort().join('|');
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
 *   needs nobody (`gated` false) or did not when its step was recorded
 *   (`neededNobody`), reads `INTERRUPTED_RESULT`, and its
 *   approval reads as the decision it started under (G-411).
 * - So does a call nothing is stored for because it may have run
 *   (`unstoredTexts`), unless the person gave a reason: then it reads that.
 * - Any other call, a gated call that never started, reads
 *   `REPLACED_STEP_RESULT`.
 *
 * Results pair with calls by id and tool name, in order.
 *
 * @internal
 */
export function requestView(messages: readonly StoredRow[], gated: (name: string) => boolean): JsonObject[] {
  const late = new Map<number, Map<string, string>>();
  const view = threadView(replayRows(messages, late));
  // The stored index of each tool-call step, in order: the view keeps every
  // tool-call step, in the same order (G-408).
  const storedSteps = messages.flatMap(({ message }, index) => (isToolCallStep(message) ? [index] : []));
  let passed: Map<number, Map<number, string>> | undefined;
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
    // Read only where a call has no result: it looks at every later row.
    let texts: Map<number, string> | undefined;
    const unstored = (place: number): string | undefined => (storedStep === undefined ? undefined : (texts ??= unstoredTexts(messages, storedStep, row)).get(place));
    const next = view[at + 1]?.type === 'tool_result' ? view[at + 1] as ToolResultRow : undefined;
    const held = new Map<string, number>();
    for (const entry of next?.tool_results ?? []) held.set(ownerKey(entry.tool_call_id, entry.tool_name), (held.get(ownerKey(entry.tool_call_id, entry.tool_name)) ?? 0) + 1);
    const missing = new Map<ToolResultEntry, number>();
    let interrupted = false;
    (row as AssistantRow).tool_calls.forEach((call, place) => {
      const key = ownerKey(call.id, call.name);
      const count = held.get(key) ?? 0;
      if (count > 0) { held.set(key, count - 1); return; }
      const mayHaveRun = started.has(place) || !gated(call.name) || (storedStep !== undefined && neededNobody(messages, storedStep, row, place));
      interrupted ||= started.has(place);
      const refusal = started.has(place) || storedStep === undefined ? undefined : (passed ??= ownersOf(messages).passed).get(storedStep)?.get(place);
      // A result that landed with a later call: only for a call that may have run, and that nobody refused.
      const given = storedStep === undefined ? undefined : late.get(storedStep)?.get(call.id);
      const own = given === undefined || refusal !== undefined || !(mayHaveRun || unstored(place) !== undefined) || refusedCalls(messages, storedStep!).has(place) ? undefined : given;
      missing.set(toolResultEntry({ id: call.id, name: call.name, arguments: call.arguments, resultId: call.result_id }, refusal ?? own ?? (started.has(place) ? undefined : unstored(place)) ?? (mayHaveRun ? INTERRUPTED_RESULT : REPLACED_STEP_RESULT)), place);
    });
    // A started call's approval reads as the decision it started under, not
    // one written after it started (G-411).
    const standing = interrupted && storedStep !== undefined ? startedDecisions(messages, storedStep) : new Map<string, ApprovalDecisionEntry>();
    const decisions = (next?.tool_approval_responses ?? []).map((entry) => standing.get(entry.approval_id) ?? entry);
    if (next !== undefined) out.push(toolResultRow(inCallOrder((row as AssistantRow).tool_calls, [...next.tool_results, ...missing.keys()], missing), decisions));
    else if (missing.size > 0) out.push(toolResultRow([...missing.keys()], [...standing.values()]));
  });
  return out;
}

/**
 * Whether the harness recorded the step at `index` and asked nobody about its
 * call at `place`: the call needed nobody then, so it may have run, whatever the
 * mode the session has now says about its tool.
 *
 * The harness writes `harness_tool_names` only when it asks. So the only call of
 * a step with that field was asked about, also when its question cannot be read;
 * without a yes after it, it never ran.
 *
 * @internal
 */
export function neededNobody(messages: readonly StoredRow[], index: number, step: JsonObject, place: number): boolean {
  const { message, harness } = messages[index]!;
  const calls = list(step.tool_calls);
  if (harness !== true || list(step.tool_approval_requests).some((request) => callsMeant(calls, text(request.tool_call_id)).includes(place))) return false;
  return calls.length > 1 || !Array.isArray(message.harness_tool_names) || ownRows(messages, index).some(({ message: row }) => threadView([row])
    .some((one) => one.type === 'tool_result' && (one as ToolResultRow).tool_approval_responses.some(({ approved }) => approved)));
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

/** What the model reads of a call that several questions of its step ask about, or could, where no reason was given. @internal */
export const ASKED_MORE_THAN_ONCE = 'Not run: this call has more than one question, so it is not clear which answer belongs to it.';

/** What the model reads of a call whose step has an answer stored after it that nobody can read. @internal */
export const UNREADABLE_ANSWER = 'Not run: a question or an answer stored for this step cannot be read, so it is not clear whether this call may run.';

/** The type a stored entry that is no object is shown with. It may have been an answer. @internal */
export const UNREADABLE_ENTRY = 'harness_unreadable';

/** The row types that hold no result. */
const OTHER_ROWS = new Set(['user', 'assistant', 'system', 'tool_approval_request', 'tool_approval_response', UNREADABLE_ENTRY]);

/**
 * Whether each question or answer in a stored list says in `key` which one it
 * is, as text or a number. Nothing at all is a list without any. In the rows
 * of 0.3.0 and earlier the id may be missing.
 */
function allReadable(value: JsonValue | undefined, key: string, mayLackIt = false): boolean {
  if (value === undefined || value === null || value === '' || (typeof value === 'object' && Object.keys(value).length === 0)) return true;
  return Array.isArray(value) && value.every((item) => isObject(item)
    && (typeof item[key] === 'string' || typeof item[key] === 'number' || (mayLackIt && (item[key] ?? null) === null)));
}

/** An answer in a stored row. `read`: the harness acts on it as a yes or a no to its question. `unclear`: nobody can tell which question it is about, and it may be a no. */
type StoredAnswer = { answer: ApprovalDecisionEntry; read: boolean; unclear: boolean };

/**
 * Every answer in a stored row, for every reader: the entries of its list of
 * answers, and the row itself where it is one. Only `true` is a yes, and only an
 * answer that is `read` counts as one; anything else is a no wherever it stands.
 *
 * A row itself is an answer in the form of 0.3.0, and where it has both an
 * approval id and `approved`; one of them alone is the application's own field.
 * In a row of a type the harness does not know, `approved` is enough, and every
 * answer but a `true` on the row itself is unclear.
 */
function answersIn(row: JsonObject): readonly StoredAnswer[] {
  const { type, approval_id: ownId, approved: own, tool_approval_responses: given } = row;
  if (given === undefined && own === undefined && type !== 'tool_approval_response' && type !== UNREADABLE_ENTRY) return [];
  const known = type === 'tool_result' || OTHER_ROWS.has(text(type));
  const answerRow = type === 'tool_approval_response';
  const read = (entry: JsonObject, inList: boolean): StoredAnswer => {
    const answer = decision(entry);
    const { approval_id: id } = entry;
    const named = typeof id === 'string' || typeof id === 'number' || (!inList && (id ?? null) === null);
    return {
      answer,
      read: inList ? type === 'tool_result' && !isReplacedStepRow(row) && !isStartedRow(row) : answerRow,
      unclear: known ? (!named && (inList || answerRow)) || (!answer.approved && showsNothing(answer.approval_id)) : inList || !answer.approved,
    };
  };
  const lost: StoredAnswer = { answer: decision({}), read: false, unclear: true };
  const listed = Array.isArray(given) ? given.map((entry) => (isObject(entry) ? read(entry, true) : lost)) : allReadable(given, '') ? [] : [lost];
  return [...(type === UNREADABLE_ENTRY ? [lost] : answerRow || (own !== undefined && (!known || ownId !== undefined)) ? [read(row, false)] : []), ...listed];
}

/** The answers of a row the harness acts on. */
function answersRead(row: JsonObject): ApprovalDecisionEntry[] {
  return answersIn(row).flatMap(({ answer, read }) => (read ? [answer] : []));
}

/** The answers of each stored row, by its index. */
function answersByRow(messages: readonly StoredRow[]): (readonly StoredAnswer[])[] {
  return messages.map(({ message }) => answersIn(message));
}

/** Whether a stored row holds a question that does not say which one it is, or which call it is about. */
function holdsUnreadableQuestion({ type, tool_approval_requests: questions, approvals }: JsonObject): boolean {
  if (type === 'tool_approval_request') return !allReadable(approvals, 'id', true);
  return type === 'assistant' && (!allReadable(questions, 'approval_id') || !list(questions).every((one) => (one.tool_call_id ?? null) === null || allReadable([one], 'tool_call_id')));
}

/**
 * Every question the stored rows ask, its approval id as text and whether it is
 * stored as a number (`numbered`), with the index
 * of the assistant row it belongs to, that of the row it stands in and the call
 * it names: that row's own, and those of a 0.3.0 row, which belong to the
 * assistant row before it.
 */
function questionsAsked(messages: readonly StoredRow[]): { step: number; row: number; approvalId: string; numbered: boolean; callId: string }[] {
  let step = -1;
  return messages.flatMap(({ message }, index) => {
    if (message.type === 'assistant') {
      step = index;
      return list(message.tool_approval_requests).map((request) => ({ step, row: index, approvalId: text(request.approval_id), numbered: typeof request.approval_id === 'number', callId: text(request.tool_call_id) }));
    }
    return message.type === 'tool_approval_request' && step !== -1 ? list(message.approvals).map((approval) => ({ step, row: index, approvalId: text(approval.id), numbered: typeof approval.id === 'number', callId: text(approval.id) })) : [];
  });
}

/** The approval ids the steps before the row at `index` asked for. @internal */
export function askedEarlier(messages: readonly StoredRow[], index: number): { has(approvalId: string): boolean } {
  const first = once(messages, firstAsked);
  return { has: (approvalId) => (first.get(approvalId) ?? Infinity) < index };
}

/** The first step that asked under each approval id. */
function firstAsked(messages: readonly StoredRow[]): Map<string, number> {
  return new Map([...once(messages, questionsAsked)].reverse().map(({ step, approvalId }) => [approvalId, step]));
}

/** The tool-call step at `index` as its calls are run from it: the view keeps every such step, in order (G-408). @internal */
export function stepAt(messages: readonly StoredRow[], index: number): JsonObject {
  return once(messages, viewedSteps).get(index)!;
}

/** Every tool-call step of the replay view, by the index of its stored row. */
function viewedSteps(messages: readonly StoredRow[]): Map<number, JsonObject> {
  const view = threadView(messages.map(({ message }) => message)).filter((row) => isToolCallStep(row));
  return new Map(messages.flatMap(({ message }, at) => (isToolCallStep(message) ? [at] : [])).map((at, nth) => [at, view[nth]!]));
}

/**
 * What the model reads of each call of the step at `index` of which it is not
 * clear which question asks about it, by its place: the reasons the person gave,
 * in the order of the questions, or why it has no answer. None in a step that
 * repeats ids, for questions an earlier step asked first, or for one question
 * without a no.
 *
 * `step` is that step as `threadView()` gives it, the one its calls are run
 * from: its ids are text, and the questions of 0.3.0 rows are among its own.
 *
 * @internal
 */
export function unclearTexts(messages: readonly StoredRow[], index: number, step: JsonObject): Map<number, string> {
  return new Map([...withheldCalls(messages, index, step)].map(([place, { read }]) => [place, read]));
}

/**
 * The calls of a step the harness recorded that only a question in a row of its
 * own asks about, by their place. The harness stores its questions in the step, so
 * it asked nobody about such a call: it may have run, and no start is stored for a
 * call that needed no approval.
 */
function askedInARowOnly(messages: readonly StoredRow[], index: number, step: JsonObject): Set<number> {
  const { message, harness } = messages[index]!;
  if (harness !== true || list(step.tool_approval_requests).length === list(message.tool_approval_requests).length) return new Set();
  const calls = list(step.tool_calls);
  const meant = (questions: JsonValue | undefined): number[] => list(questions).flatMap((question) => callsMeant(calls, text(question.tool_call_id)));
  const inStep = meant(message.tool_approval_requests);
  return new Set(meant(step.tool_approval_requests).filter((place) => !inStep.includes(place)));
}

/**
 * The calls of the step at `index` that no answer lets run, by their place:
 * those `unclearTexts` describes, those with an approval where neither its row
 * nor the step has the harness's mark or that may be for another question
 * (`approvedForAnother`), those only a question in a row of its own asks about in
 * a step of the harness (`askedInARowOnly`), those a question names in a step with an
 * answer that cannot be read, and every call of a replaced step without that mark. Version
 * 0.11.2 and older, and applications, write such rows and no started row, so
 * the call may have run already. `stored` is false where it may: nothing is
 * recorded for it.
 */
function withheldCalls(messages: readonly StoredRow[], index: number, step: JsonObject): Map<number, { read: string; stored: boolean }> {
  const { harness } = messages[index]!;
  const calls = list(step.tool_calls);
  const requests = list(step.tool_approval_requests);
  // The step alone first: the rest of the chat is read only where a question of it is unclear.
  const unclear = unclearQuestions(calls, requests);
  const older = requests.length === 0 ? new Set<string>() : new Set([...approvedWithoutMark(messages, index), ...approvedForAnother(messages, index)]);
  const replaced = harness !== true && supersededAt(messages, index) !== -1;
  const added = askedInARowOnly(messages, index, step);
  const { stray, bySecondId, forAny } = strayNoes(messages, index, step);
  const unreadable = forAny || asksAboutNoCall(messages, index, step) || [messages[index]!, ...ownRows(messages, index)].some(({ message }) => holdsUnreadableQuestion(message));
  if (unclear.size === 0 && older.size === 0 && !replaced && added.size === 0 && !unreadable && stray.size === 0 && bySecondId.size === 0) return new Map();
  if (repeatsCallIds(calls, questionsApart(requests))) return new Map((replaced ? [...calls.keys()] : [...added]).map((place) => [place, { read: INTERRUPTED_RESULT, stored: false }]));
  const askedBefore = askedEarlier(messages, index);
  const noes = new Map<string, { at: number; reason: string | null }>();
  // The first no stands (G-401).
  for (const { at, answer } of answersAfter(messages, index)) if (!answer.approved && !noes.has(answer.approval_id)) noes.set(answer.approval_id, { at, reason: answer.reason });
  const doubtful = startUnknown(messages, index, step);
  const refused = replaced ? refusedCalls(messages, index) : new Map<number, Refusal>();
  // An entry that is no object, after a yes, can have been the start or the result of the call.
  const lost = index + 1 + ownRows(messages, index).map(({ message }) => message.type).lastIndexOf(UNREADABLE_ENTRY);
  const beforeLost = new Set(answersAfter(messages, index).flatMap(({ at, answer }) => (answer.approved && at < lost ? [answer.approval_id] : [])));
  const withheld = new Map([...unclear].flatMap(([place, questions]): [number, { read: string; stored: boolean }][] => {
    const asked = questions.map((question) => text(requests[question]!.approval_id));
    if (asked.every((id) => askedBefore.has(id))) return [];
    const said = asked.filter((id) => noes.has(id));
    const reasons = [...new Set(said.flatMap((id) => noes.get(id)!.reason || []))];
    const read = questions.length > 1 ? ASKED_MORE_THAN_ONCE : said.length > 0 ? DENIED_RESULT : null;
    const stored = harness === true;
    return read === null ? [] : [[place, { read: reasons.length > 0 ? reasons.join('; ') : stored ? read : INTERRUPTED_RESULT, stored }]];
  }));
  // Nothing shows whether such a call ran: the model reads that, followed by the reason of a no.
  for (const place of added) {
    const no = requests.filter((request) => !askedBefore.has(text(request.approval_id)) && callsMeant(calls, text(request.tool_call_id)).includes(place))
      .flatMap((request) => noes.get(text(request.approval_id)) ?? [])[0] ?? stray.get(place);
    withheld.set(place, { read: withReason(no?.reason ?? null), stored: false });
  }
  for (const [place, found] of stray) {
    if (withheld.has(place)) continue;
    // The first no stands, wherever each of them is stored.
    const { at, reason } = requests.filter((request) => !askedBefore.has(text(request.approval_id)) && callsMeant(calls, text(request.tool_call_id)).includes(place))
      .flatMap((request) => noes.get(text(request.approval_id)) ?? []).reduce((first, no) => (no.at <= first.at ? no : first), found);
    withheld.set(place, doubtful(place, at) ? { read: withReason(reason), stored: false } : { read: reason || (replaced && !refused.has(place) ? INTERRUPTED_RESULT : DENIED_RESULT), stored: !replaced });
  }
  for (const request of requests) {
    const approvalId = text(request.approval_id);
    const no = noes.get(approvalId);
    // A no under a call's second id is about that call alone.
    const anyCall = unreadable || older.has(approvalId);
    if (askedBefore.has(approvalId) || (no === undefined && !anyCall && bySecondId.size === 0)) continue;
    // A denial recorded since is the call's answer, as for any other call, unless nothing shows whether the call had started.
    if (no !== undefined) {
      for (const place of callsMeant(calls, text(request.tool_call_id))) if (!withheld.has(place) && doubtful(place, no.at)) withheld.set(place, { read: withReason(no.reason), stored: false });
      continue;
    }
    const stored = harness === true && !beforeLost.has(approvalId);
    for (const place of callsMeant(calls, text(request.tool_call_id))) if ((anyCall || bySecondId.has(place)) && !withheld.has(place)) withheld.set(place, { read: stored ? UNREADABLE_ANSWER : INTERRUPTED_RESULT, stored });
  }
  if (replaced) {
    for (const place of calls.keys()) {
      if (withheld.has(place)) continue;
      // What the person said, where a no without a yes before it shows that the call did not start; else the reason, where there is one.
      const reasons = requests.filter((request) => !askedBefore.has(text(request.approval_id)) && callsMeant(calls, text(request.tool_call_id)).includes(place))
        .flatMap((request) => noes.get(text(request.approval_id))?.reason || []);
      withheld.set(place, { read: reasons.length > 0 ? [...new Set(reasons)].join('; ') : refused.get(place)?.read ?? INTERRUPTED_RESULT, stored: false });
    }
  }
  return withheld;
}

/**
 * Whether a question stored in the newest step or after it names no call of
 * that step, so that it may be about any call that waits, whatever is answered
 * to it. Not one that names a call by its second id, not one whose approval id
 * an earlier step asked first, and not one about a call of an earlier step that
 * was answered: that one is clear. An answer stored after the chat has gone on
 * behind the step comes too late for that: the model has read by then that the
 * call may have run. A question before the newest step holds nothing.
 */
function asksAboutNoCall(messages: readonly StoredRow[], index: number, step: JsonObject): boolean {
  if (index + ownRows(messages, index).length !== messages.length - 1) return false;
  const calls = list(step.tool_calls);
  const names = (call: JsonObject, id: string): boolean => text(call.id) === id || call.result_id === id;
  const asked = once(messages, questionsAsked).filter(({ step: at, callId }) => at >= index && callsMeant(calls, callId).length === 0 && !calls.some((call) => names(call, callId)));
  if (asked.length === 0) return false;
  const askedBefore = askedEarlier(messages, index);
  const answers = answersAfter(withOwnYeses(messages), index);
  const inTime = (at: number): boolean => !messages.slice(index + 1, at).some(({ message }) => message.type === 'user' || message.type === 'assistant');
  const earlier = messages.slice(0, index).flatMap(({ message }) => (isToolCallStep(message) ? list(message.tool_calls) : []));
  return asked.some(({ row, approvalId, callId }) => !askedBefore.has(approvalId)
    && !(earlier.some((call) => names(call, callId)) && answers.some(({ at, answer }) => at > row && answer.approval_id === approvalId && inTime(at))));
}

/** What the model reads of a call a person refused without a reason. @internal */
export const DENIED_RESULT = 'User denied tool execution';

/** The texts the harness stores for a call that did not run, other than a refusal. */
const NOT_RUN = /^(Not run: |Tool call was not run |No approval response provided$)/;

/** The texts the harness stores for a call that did not run, or may have: no outcome of the call. */
const NO_OUTCOME = new RegExp(`^(Not run: |Tool call was |${DENIED_RESULT}$|No approval response provided$)`);

/** Whether a stored result is an outcome of its call: not one of those texts. @internal */
export const isOutcome = (result: string): boolean => !NO_OUTCOME.test(result);

/**
 * The noes in the row of the step at `index` and in those before the next step
 * that the harness does not act on as the answer to their question. `stray` has
 * the first of each call, by its place: one under its question's id that is not
 * read where it stands, or one under the id of the call. An id an earlier step
 * asked under names no call here. `bySecondId`: the calls one names by their
 * second id, also where another call has it as its own. `forAny`: one may be
 * about any call of the step. It is unclear, or its id names no question that
 * stood there when it was stored, no call of the step and no answer from before
 * the step. A question stored later changes none of it: the model may have read
 * by then that the call may have run. A no to a question about no call of the
 * step is not looked at here (`asksAboutNoCall`).
 */
function strayNoes(messages: readonly StoredRow[], index: number, step: JsonObject): { stray: Map<number, { at: number; reason: string | null }>; bySecondId: Set<number>; forAny: boolean } {
  const stray = new Map<number, { at: number; reason: string | null }>();
  const bySecondId = new Set<number>();
  const calls = list(step.tool_calls);
  const requests = list(step.tool_approval_requests);
  let forAny = false;
  once(messages, answersByRow).slice(index, index + 1 + ownRows(messages, index).length).forEach((answers, offset) => {
    for (const { answer: { approval_id: id, approved, reason }, read, unclear } of answers) {
      forAny ||= unclear;
      if (unclear || approved) continue;
      const known = once(messages, questionsAsked).some((question) => question.approvalId === id && question.step <= index && question.row <= index + offset);
      const asked = known ? requests.filter((request) => text(request.approval_id) === id) : [];
      const first = once(messages, firstAsked).get(id);
      if (asked.length === 0 && first !== undefined && first < index) continue;
      const places = asked.length > 0 ? asked.flatMap((request) => callsMeant(calls, text(request.tool_call_id))) : calls.flatMap((call, place) => (text(call.id) === id ? [place] : []));
      const second = asked.length > 0 ? [] : calls.flatMap((call, place) => (call.result_id === id && text(call.id) !== id ? [place] : []));
      for (const place of second) bySecondId.add(place);
      if (places.length === 0 && second.length === 0) forAny ||= !known && !once(messages, everyAnswer).some((one) => one.at < index && one.answer.approval_id === id);
      if (asked.length === 0 || !read) for (const place of places) if (!stray.has(place)) stray.set(place, { at: index + offset, reason });
    }
  });
  return { stray, bySecondId, forAny };
}

/** Every answer after the step at `index`, with the place of its row. */
function answersAfter(messages: readonly StoredRow[], index: number): { at: number; answer: ApprovalDecisionEntry }[] {
  const all = once(messages, everyAnswer);
  let from = 0;
  while (from < all.length && all[from]!.at <= index) from += 1;
  return all.slice(from);
}

/** Every answer in the chat, each row read on its own, with the place of its row. */
function everyAnswer(messages: readonly StoredRow[]): { at: number; answer: ApprovalDecisionEntry }[] {
  return once(messages, answersByRow).flatMap((answers, at) => answers.flatMap(({ answer, read }) => (read ? [{ at, answer }] : [])));
}

/** What the model reads of a call that may have run before a person refused it. */
function withReason(reason: string | null): string {
  return reason === null || showsNothing(reason) ? INTERRUPTED_RESULT : `${INTERRUPTED_RESULT}. ${reason}`;
}

/**
 * Whether nothing shows if the call at `place` of the step at `index` had
 * started when the no at `at` came: a yes stood before that no, and neither the
 * step nor the row of that yes carries the harness's mark, so no start was
 * recorded; or the harness itself had stored that the call may have run; or only a
 * question in a row of its own asks about the call of a step of the harness.
 */
function startUnknown(messages: readonly StoredRow[], index: number, step: JsonObject): (place: number, at: number) => boolean {
  const calls = list(step.tool_calls);
  const yeses = messages[index]!.harness === true ? [] : answersAfter(messages, index).filter(({ at, answer }) => answer.approved && messages[at]!.harness !== true);
  const added = askedInARowOnly(messages, index, step);
  return (place, at) => added.has(place) || list(step.tool_approval_requests).some((request) => callsMeant(calls, text(request.tool_call_id)).includes(place) && yeses.some((yes) => yes.at < at && yes.answer.approval_id === text(request.approval_id)))
    || ownRows(messages, index).slice(0, Math.max(0, at - index - 1)).some(({ message, harness }) => harness === true && message.type === 'tool_result'
      && list(message.tool_results).some((entry) => entry.result === INTERRUPTED_RESULT && text(entry.tool_call_id) === text(calls[place]?.id)));
}

/** A person's no to one call: the place of its row, and what the model reads of the call. @internal */
export type Refusal = { at: number; read: string };

/**
 * The calls of the step at `index` that a person refused and that have no
 * start, by their place. A result the application records after that no is not
 * the call's: the model reads the refusal, and the row stays as it is. Not a
 * call of which it is not clear which question asks about it, or whether it had
 * started (`startUnknown`), and none in a step that repeats ids.
 *
 * @internal
 */
export function refusedCalls(messages: readonly StoredRow[], index: number): Map<number, Refusal> {
  const refused = new Map<number, Refusal>();
  // Looked at first: most chats hold no answer but a yes.
  if (!once(messages, answersByRow).slice(index).some((answers) => answers.some(({ answer }) => !answer.approved))) return refused;
  const noes = answersAfter(messages, index).filter(({ answer }) => !answer.approved);
  const step = stepAt(messages, index);
  const { stray } = strayNoes(messages, index, step);
  if (noes.length === 0 && stray.size === 0) return refused;
  const calls = list(step.tool_calls);
  const requests = list(step.tool_approval_requests);
  if (repeatsCallIds(calls, questionsApart(requests))) return refused;
  const unclear = unclearQuestions(calls, requests);
  const started = startsOf(messages, index);
  const askedBefore = askedEarlier(messages, index);
  const doubtful = startUnknown(messages, index, step);
  const add = (place: number, at: number, reason: string | null): void => {
    if (!unclear.has(place) && !started.has(place) && !doubtful(place, at) && (refused.get(place)?.at ?? Infinity) > at) refused.set(place, { at, read: reason || DENIED_RESULT });
  };
  for (const { at, answer } of noes) {
    if (askedBefore.has(answer.approval_id)) continue;
    for (const request of requests) if (text(request.approval_id) === answer.approval_id) for (const place of callsMeant(calls, text(request.tool_call_id))) add(place, at, answer.reason);
  }
  for (const [place, { at, reason }] of stray) add(place, at, reason);
  return refused;
}

/** Whether a question asks about the call at `place` of the step at `index`, and no row of the step holds a yes to it, or a question or an answer nobody can read. */
function neverApproved(messages: readonly StoredRow[], index: number, place: number): boolean {
  const { tool_calls: calls, tool_approval_requests: questions } = stepAt(messages, index);
  const asked = list(questions).filter((question) => callsMeant(list(calls), text(question.tool_call_id)).includes(place)).map((question) => text(question.approval_id));
  return asked.length > 0 && ![messages[index]!, ...ownRows(messages, index)].some(({ message }) => holdsUnreadableQuestion(message)
    || answersIn(message).some(({ answer, unclear }) => unclear || (answer.approved && asked.includes(answer.approval_id))));
}

/**
 * The approvals after the step at `index` with a yes in a row that does not
 * carry the harness's mark: none where the step carries it. The version that
 * brought the mark also stores a started row before each approved call, so
 * there a call without one has not started, whoever stored the yes. That holds
 * only where no version older than the mark worked on the step: such a version
 * starts an approved call without a started row.
 */
function approvedWithoutMark(messages: readonly StoredRow[], index: number): Set<string> {
  if (messages[index]!.harness === true) return new Set();
  return new Set(answersAfter(messages, index).flatMap(({ at, answer }) => (answer.approved && messages[at]!.harness !== true ? [answer.approval_id] : [])));
}

/**
 * The approvals after the step at `index` with a yes that may have been meant for
 * another question, of the same step or an earlier one: one of the two ids was
 * stored as a number, which can have lost its last digits (`losesDigits`). Two
 * ids stored as text are two, however close they are.
 */
function approvedForAnother(messages: readonly StoredRow[], index: number): string[] {
  const asked = once(messages, questionsAsked).filter(({ step }) => step <= index);
  if (!asked.some(({ numbered }) => numbered)) return [];
  const same = asked.filter(({ step }) => step === index).filter((one) => asked.some((other) => (one.numbered || other.numbered) && losesDigits(one.approvalId, other.approvalId)));
  return answersAfter(messages, index).flatMap(({ answer }) => (answer.approved && same.some(({ approvalId }) => approvalId === answer.approval_id) ? [answer.approval_id] : []));
}

/**
 * What the model reads of each call of the step at `index` that does not run
 * and may have run already: one of a step the application or an earlier version
 * recorded, or one behind whose yes a row was lost. Nothing is stored for it: every
 * request is made with its text, until a result is recorded.
 *
 * @internal
 */
export function unstoredTexts(messages: readonly StoredRow[], index: number, step: JsonObject): Map<number, string> {
  return new Map([...withheldCalls(messages, index, step)].flatMap(([place, { read, stored }]) => (stored ? [] : [[place, read]])));
}

/**
 * The calls of the newest step for which nothing is stored (`unstoredTexts`),
 * with what the model reads of each, for the application to be told of.
 *
 * @internal
 */
export function unstoredCalls(messages: readonly StoredRow[]): { position: number; calls: { at: number; id: string; result: string }[] } {
  const none = { position: 0, calls: [] };
  let index = messages.length - 1;
  while (index >= 0 && !isToolCallStep(messages[index]!.message)) index -= 1;
  if (index === -1 || supersededAt(messages, index) !== -1) return none;
  const step = stepAt(messages, index);
  const texts = unstoredTexts(messages, index, step);
  if (texts.size === 0) return none;
  const done = resultOwners(messages).get(index);
  const started = startedCalls(messages, index);
  return { position: messages[index]!.position, calls: list(step.tool_calls).flatMap((call, at) => (texts.has(at) && done?.has(at) !== true && !started.has(at) ? [{ at, id: text(call.id), result: texts.get(at)! }] : [])) };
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
 * No call of a superseded step starts, also when the step is superseded while
 * an earlier call of it runs. A call that has started is not stopped.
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
 * another step. One the application recorded after a person refused the call,
 * which never started, answers nothing (`refusedCalls`).
 *
 * @internal
 */
export function resultOwners(messages: readonly StoredRow[]): Map<number, Set<number>> {
  return ownersOf(messages).owned;
}

/** `passed`: the refused calls such a result was recorded for and that have no other, with what the model reads of each. */
function ownersOf(messages: readonly StoredRow[]): { owned: Map<number, Set<number>>; passed: Map<number, Map<number, string>> } {
  const owned = new Map<number, Set<number>>();
  const passed = new Map<number, Map<number, string>>();
  const refusals = new Map<number, Map<number, Refusal>>();
  const over = new Map<string, string>();
  const seen = new Map<number, Set<string>>();
  const byPosition = new Map<number, number>();
  let segment = -1;
  const args = (value: JsonValue | undefined): string => canonicalJson(usableArguments(value) ?? {});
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
      const target = step !== undefined && list(messages[step]!.message.tool_calls).some((call) => text(call.id) === id && text(call.name) === name) ? step : segment;
      const calls = list(messages[target]!.message.tool_calls);
      const mine = owned.get(target)!;
      const prints = seen.get(target)!;
      const print = canonicalJson([id, name, recorded, text(entry.result)]);
      if (prints.has(print)) continue;
      // An earlier version could repeat such a result in a row of its own.
      const said = harness === true ? over.get(`${target} ${print}`) : undefined;
      if (said !== undefined && said !== text(entry.result)) continue;
      const exact = (call: JsonObject): boolean => text(call.id) === id && text(call.name) === name && args(call.arguments) === recorded;
      const count = (): void => { added.set(target, [...(added.get(target) ?? []), print]); };
      if (calls.some((call, at) => exact(call) && mine.has(at)) && !calls.some((call, at) => exact(call) && !mine.has(at))) { count(); continue; }
      let at = calls.findIndex((call, position) => exact(call) && !mine.has(position));
      if (at === -1) at = calls.findIndex((call, position) => text(call.id) === id && text(call.name) === name && !mine.has(position));
      if (at === -1) at = calls.findIndex((call, position) => text(call.id) === id && !mine.has(position));
      if (at !== -1 && harness !== true) {
        if (!refusals.has(target)) refusals.set(target, refusedCalls(messages, target));
        const no = refusals.get(target)!.get(at);
        if (no !== undefined && no.at < index) {
          over.set(`${target} ${print}`, no.read);
          passed.set(target, (passed.get(target) ?? new Map<number, string>()).set(at, no.read));
          continue;
        }
      }
      count();
      if (at !== -1) mine.add(at);
    }
    for (const [target, prints] of added) for (const print of prints) seen.get(target)!.add(print);
  }
  return { owned, passed };
}

/**
 * The rows from the step at `index` on, for what the run that answers the step
 * repeats in a row of its own. Only what is certainly of a call of this step is
 * among them, because a copy carries the mark of this step:
 *
 * - a row the harness recorded gives its results only where it names this step
 *   or none: the outcome of an earlier call can land behind a later step;
 * - a result of the application is given only where its call id and tool name a
 *   call of the step and the harness has stored no outcome for that call: a copy
 *   does not show any more which call the result named.
 *
 * Every row stays stored and is read itself.
 *
 * @internal
 */
export function repeatableRows(messages: readonly StoredRow[], index: number): JsonObject[] {
  const { position, message: step } = messages[index]!;
  const later = messages.slice(index + 1);
  /** Whether a row the harness recorded behind the step is about this step. */
  const ofThisStep = (row: JsonObject): boolean => (answeredStep(row) ?? position) === position;
  const open = new Set(list(step.tool_calls).map((call) => ownerKey(text(call.id), text(call.name))));
  for (const { message, harness } of later) {
    if (harness !== true || message.type !== 'tool_result' || isReplacedStepRow(message) || isStartedRow(message) || !ofThisStep(message)) continue;
    for (const one of list(message.tool_results)) if (isOutcome(text(one.result))) open.delete(ownerKey(text(one.tool_call_id), text(one.tool_name)));
  }
  return [step, ...later.map(({ message, harness }) => {
    if (message.type !== 'tool_result') return message;
    if (harness === true) return ofThisStep(message) ? message : { ...message, tool_results: [] };
    const left = resultsIn(message).filter((one) => !bySecondId.has(one) && open.has(ownerKey(text(one.tool_call_id), text(one === message ? one.name : one.tool_name))));
    return left.length === resultsIn(message).length ? message : { ...message, tool_results: left };
  })];
}

/**
 * The calls of the step at `index` that have a result the application stored,
 * by their place. A row the harness recorded is not one: another worker can
 * have recorded that a call did not run while the call was running here. With
 * `ran`, for a call whose tool gave an outcome, a result that only the second
 * id of the call names is not one either.
 *
 * @internal
 */
export function applicationResults(messages: readonly StoredRow[], index: number, ran = false): Set<number> {
  return resultOwners(messages.map((entry) => {
    const { harness, message } = entry;
    if (harness === true) return Array.isArray(message.tool_results) ? { ...entry, message: { ...message, tool_results: [] } } : entry;
    const left = ran ? resultsIn(message).filter((one) => !bySecondId.has(one)) : [];
    return ran && left.length < resultsIn(message).length ? { ...entry, message: { ...message, tool_results: left } } : entry;
  })).get(index) ?? new Set();
}

/**
 * The calls of the step at `index` whose own outcome is left out, because the
 * application stored a result for them. A call that has its id, tool and
 * arguments in common with another one keeps its own: nothing tells which of
 * them a result is for, and such results in two rows are read as one.
 *
 * @internal
 */
export function standingResults(messages: readonly StoredRow[], index: number, ran: boolean): Set<number> {
  const given = applicationResults(messages, index, ran);
  const prints = given.size === 0 ? [] : list(messages[index]!.message.tool_calls).map((call) => canonicalJson([text(call.id), text(call.name), canonicalJson(usableArguments(call.arguments) ?? {})]));
  return new Set([...given].filter((at) => prints.indexOf(prints[at]!) === prints.lastIndexOf(prints[at]!)));
}

/**
 * The result the application stored for the call at `at` of the step at
 * `index`, or undefined when it stored none. Only for a step that does not
 * repeat a call id.
 *
 * @internal
 */
export function applicationResult(messages: readonly StoredRow[], index: number, at: number): string | undefined {
  return applicationResults(messages, index).has(at) ? newestResult(messages.map((entry) => (entry.harness === true ? null : entry)), messages[index]!, index, at) : undefined;
}

/**
 * The same for a result anyone stored, the harness included.
 *
 * @internal
 */
export function storedResult(messages: readonly StoredRow[], index: number, at: number): string | undefined {
  if (resultOwners(messages).get(index)?.has(at) !== true) return undefined;
  const no = refusedCalls(messages, index).get(at);
  return newestResult(messages.map((entry, place) => (no !== undefined && entry.harness !== true && place > no.at ? null : entry)), messages[index]!, index, at);
}

function newestResult(rows: readonly (StoredRow | null)[], step: StoredRow, index: number, at: number): string | undefined {
  const id = text(list(step.message.tool_calls)[at]?.id);
  return rows.slice(index + 1).filter((entry) => entry !== null).flatMap(({ message }) => threadView([message]))
    .flatMap((row) => (row.type === 'tool_result' ? (row as ToolResultRow).tool_results : []))
    .filter((entry) => entry.tool_call_id === id).at(-1)?.result;
}

/**
 * Every tool-call step that was SUPERSEDED (G-397) and still has gated calls
 * with no outcome anywhere (resultOwners), by the step's thread position,
 * with those calls. A step is superseded as supersededAt() says. A replaced
 * denial is never given to a call that already has an outcome, so it is
 * given once. `texts` is what is stored for each: the refusal, where a person
 * refused the call.
 *
 * `gated` says which calls need approval now, and `neededNobody` which of them
 * did not when their step was recorded; an ungated call counts only when a
 * request names its id and no gated call shares that id.
 *
 * @internal
 */
export function replacedStepCalls(
  messages: readonly StoredRow[],
  gated: (name: string) => boolean,
): { position: number; calls: JsonObject[]; texts: string[] }[] {
  const rows = messages.map(({ message }) => message);
  const owners = resultOwners(messages);
  const replaced: { position: number; calls: JsonObject[]; texts: string[] }[] = [];
  // Each step as its calls are run from it: the view keeps every tool-call step, in order (G-408).
  const steps = threadView(rows).filter((row) => isToolCallStep(row));
  let ordinal = -1;
  for (const [index, row] of rows.entries()) {
    if (!isToolCallStep(row)) continue;
    ordinal += 1;
    const step = steps[ordinal]!;
    if (supersededAt(messages, index) === -1) continue;
    const done = owners.get(index)!;
    const calls = list(step.tool_calls);
    if (calls.every((_call, at) => done.has(at))) continue;
    const requested = new Set(list(step.tool_approval_requests).map((request) => text(request.tool_call_id)));
    // A started call with no result may have run, and so may any call of a
    // step the application recorded: it is never denied as replaced, and
    // nothing is stored for it (G-414). The request the model is sent answers
    // it as interrupted until a result lands.
    const started = startedCalls(messages, index);
    const unstored = unstoredTexts(messages, index, step);
    const open = calls.map((call, at) => ({ call, at })).filter(({ call, at }) => !done.has(at) && !started.has(at) && !unstored.has(at) && ((gated(text(call.name)) && !neededNobody(messages, index, step, at))
      || (requested.has(text(call.id)) && !calls.some((other) => other.id === call.id && gated(text(other.name))))));
    if (open.length === 0) continue;
    const refused = refusedCalls(messages, index);
    replaced.push({ position: messages[index]!.position, calls: open.map(({ call }) => call), texts: open.map(({ at }) => refused.get(at)?.read ?? REPLACED_STEP_RESULT) });
  }

  return replaced;
}

/** Every approval id a stored row asks under, with the index of the first such row, in whatever step and whether or not the model is still sent that step. @internal */
export function askedUnder(messages: readonly StoredRow[]): Map<string, number> {
  const questions = messages.flatMap(({ message }, index) => (message.type === 'assistant' ? list(message.tool_approval_requests).map((request): [string, number] => [text(request.approval_id), index])
    : message.type === 'tool_approval_request' ? list(message.approvals).map((approval): [string, number] => [text(approval.id), index]) : []));
  return new Map(questions.reverse());
}

/**
 * Whether a decision for `approvalId` can no longer be acted on because the
 * step that asked for it was superseded (G-397): a decision recorded after
 * the superseding row never runs anything, so it is refused.
 *
 * @internal
 */
export function approvalSuperseded(messages: readonly StoredRow[], approvalId: string): boolean {
  return questionsAsked(messages).some((question) => question.approvalId === approvalId && supersededAt(messages, question.step) !== -1);
}

/** Each step that asks under `approvalId`, with the places of all the calls its questions under that id could mean. */
function meantBy(messages: readonly StoredRow[], approvalId: string): { step: number; view: JsonObject; places: number[] }[] {
  const steps = [...new Set(questionsAsked(messages).flatMap((question) => (question.approvalId === approvalId && isToolCallStep(messages[question.step]!.message) ? [question.step] : [])))];
  return steps.map((step) => {
    const view = stepAt(messages, step);
    const calls = list(view.tool_calls);
    const requests = list(view.tool_approval_requests);
    const bySecondId = secondQuestions(calls, requests);
    const places = requests.flatMap((request, at) => (text(request.approval_id) === approvalId ? bySecondId.get(at) ?? callsMeant(calls, text(request.tool_call_id)) : []));
    return { step, view, places: [...new Set(places)] };
  });
}

/** The approval ids the started rows of the step at `index` name. */
function startedUnder(messages: readonly StoredRow[], index: number): Set<string> {
  const position = messages[index]!.position;
  return new Set(messages.slice(index + 1).flatMap(({ message, harness }) => {
    const answers = message[ANSWERS_STEP_KEY];
    return harness === true && isStartedRow(message) && isObject(answers) && answers.position === position ? [text((message[STARTED_KEY] as JsonObject).approval_id)] : [];
  }));
}

/**
 * Whether a no to `approvalId` comes too late to stop anything: a started row
 * names the question, or another question about the same calls; or every call
 * the question could mean has started or has a result.
 *
 * @internal
 */
export function noComesTooLate(messages: readonly StoredRow[], approvalId: string): boolean {
  return meantBy(messages, approvalId).some(({ step, view, places }) => {
    const under = startedUnder(messages, step);
    if (under.has(approvalId)) return true;
    if (places.length === 0) return false;
    const calls = list(view.tool_calls);
    const sameCalls = list(view.tool_approval_requests).some((request) => {
      if (!under.has(text(request.approval_id))) return false;
      const others = callsMeant(calls, text(request.tool_call_id));
      return places.every((place) => others.includes(place));
    });
    const started = startedCalls(messages, step);
    const done = resultOwners(messages).get(step);
    return sameCalls || places.every((place) => started.has(place) || done?.has(place) === true);
  });
}

/**
 * Whether in one of the steps `approvalId` was asked in, every call it could mean
 * already has a result, one the harness stored or one the application recorded
 * for its step, or it names no call of that step, so that a first yes to it runs
 * nothing.
 *
 * @internal
 */
export function answeredWithout(messages: readonly StoredRow[], approvalId: string): boolean {
  const done = resultOwners(messages);
  return meantBy(messages, approvalId).some(({ step, places }) => places.every((place) => done.get(step)?.has(place) === true));
}

/**
 * Whether a question under `approvalId` stands in a row of its own and is the only
 * one about a call of a step the harness recorded, and the call has no result: it
 * may have run, so a yes does not start it.
 *
 * @internal
 */
export function mayHaveRunUnasked(messages: readonly StoredRow[], approvalId: string): boolean {
  const done = resultOwners(messages);
  return meantBy(messages, approvalId).some(({ step, view, places }) => {
    const added = askedInARowOnly(messages, step, view);
    return places.some((place) => added.has(place) && done.get(step)?.has(place) !== true);
  });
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

function nullableText(value: JsonValue | undefined): string | null {
  return typeof value === 'string' ? value : null;
}
