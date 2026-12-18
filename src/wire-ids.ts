import { createHash } from 'node:crypto';
import { HarnessError } from './errors.js';
import type { JsonObject, JsonValue } from './json.js';

/**
 * Wire ids (harness-thread-rows 0.10.0; the shared vectors in prism-parity
 * tools/harness-wire-ids): the request view sends every call under an id no
 * earlier row of the request used, so a provider that requires unique tool
 * call ids accepts every request of the session.
 *
 * One USED set per request, filled oldest row first with every id the
 * request emits: call ids, result ids, Responses item ids and call ids. The
 * first occurrence of an id is sent as stored. A later call whose id is in
 * USED is sent under the first candidate not in USED, for n = 1, 2, 3, ...:
 * `<id>_<n>` when the id is entirely in [A-Za-z0-9_-] and the candidate is at
 * most 64 characters; otherwise `<p>_<h>` (see candidate()). A call whose
 * result id equals its id keeps the two equal; a Responses item id and call
 * id are each renamed by the same rule, so the item id keeps its `fc_`
 * prefix. Each result is sent with its call's wire ids: same-id results
 * answer that id's calls of the turn in order, and one whose own tool name
 * or arguments are not its in-order call's is refused, never re-paired. That
 * check covers the whole request: wherever a call's id (or its result id)
 * is carried by more than one call of the request, in another turn as well
 * as in its own, its result is compared with it; only a call whose ids
 * appear once in the request leaves its result uncompared. A result pairs only with the
 * calls of the latest turn: a run of assistant rows with tool calls that only
 * a tool-result row ends (an assistant message between two of them does not;
 * the shared Responses vectors' rule). A result naming no call of its turn is sent under its own
 * id unless an earlier row used it. An ambiguous pairing (a turn's id with
 * fewer or more results than calls, or a result naming an earlier turn's
 * call) is refused with `duplicate_tool_call_id`, before anything is sent.
 *
 * Provider content replayed from storage follows its call: a `tool_use`
 * block, and a Responses `function_call` item (its id and call_id), is sent
 * under the wire ids of the call it carries; an approval request names its
 * call's wire id.
 *
 * Only the request changes. The rows given are never modified (a row that
 * changes is a new object), the rows as stored keep the original ids, and an
 * approval stays bound to the stored call. A wire id depends only on earlier
 * rows, so request k is sent again unchanged inside request k+1.
 *
 * @internal
 */
export function withWireIds(rows: readonly JsonObject[]): JsonObject[] {
  const repeated = repeatedCallIds(rows);
  const used = new Set<string>();
  const claim = (id: string): string => {
    if (!used.has(id)) {
      used.add(id);
      return id;
    }
    for (let n = 1; ; n += 1) {
      const next = candidate(id, n);
      if (!used.has(next)) {
        used.add(next);
        return next;
      }
    }
  };

  let turn: TurnCall[] = [];
  let taken = new Map<string, number>();
  // Whether a tool-result row has ended the current turn.
  let ended = true;
  const closeTurn = (): void => {
    for (const [id, count] of taken) {
      const calls = turn.filter((call) => call.id === id).length;
      if (count > 0 && count < calls) throw HarnessError.duplicateToolCallId();
    }
  };

  const out = rows.map((row): JsonObject => {
    if (row.type === 'assistant') {
      const calls = Array.isArray(row.tool_calls) ? row.tool_calls : [];
      const named = calls.filter((call): call is JsonObject => isObject(call) && typeof call.id === 'string');
      if (named.length === 0) return row;
      if (ended) {
        closeTurn();
        turn = [];
        taken = new Map();
        ended = false;
      }

      const own: TurnCall[] = [];
      const sentCalls = calls.map((call): JsonValue => {
        if (!isObject(call) || typeof call.id !== 'string') return call;
        const wire = claim(call.id);
        const resultId = typeof call.result_id === 'string' ? call.result_id : null;
        const wireResult = resultId === null ? null : resultId === call.id ? wire : claim(resultId);
        own.push({ id: call.id, resultId, wire, wireResult, name: typeof call.name === 'string' ? call.name : null, argumentsKey: call.arguments_malformed === true ? null : canonicalKey(call.arguments), repeats: repeated.ids.has(call.id) || (resultId !== null && repeated.resultIds.has(resultId)) });
        if (wire === call.id && wireResult === resultId) return call;
        return { ...call, id: wire, ...(resultId === null ? {} : { result_id: wireResult }) };
      });
      turn.push(...own);

      const changed = own.some((call) => call.wire !== call.id || call.wireResult !== call.resultId);
      if (!changed) return row;
      const next: JsonObject = { ...row, tool_calls: sentCalls };
      if (Array.isArray(row.tool_approval_requests)) {
        next.tool_approval_requests = row.tool_approval_requests.map((request) => {
          if (!isObject(request) || typeof request.tool_call_id !== 'string') return request;
          const call = own.find((candidate) => candidate.id === request.tool_call_id);
          return call === undefined || call.wire === call.id ? request : { ...request, tool_call_id: call.wire };
        });
      }
      if (isObject(row.additional_content)) next.additional_content = withReplayedIds(row.additional_content, own);
      return next;
    }

    if (row.type === 'tool_result' && Array.isArray(row.tool_results)) {
      ended = true;
      let changed = false;
      const results = row.tool_results.map((result): JsonValue => {
        if (!isObject(result) || typeof result.tool_call_id !== 'string') return result;
        const id = result.tool_call_id;
        const calls = turn.filter((call) => call.id === id);
        if (calls.length === 0) {
          // A result naming no call of its turn: its own id, unless an
          // earlier row used it (a late result: ambiguous).
          if (used.has(id)) throw HarnessError.duplicateToolCallId();
          used.add(id);
          if (typeof result.tool_call_result_id === 'string' && result.tool_call_result_id !== id) used.add(result.tool_call_result_id);
          return result;
        }
        const index = taken.get(id) ?? 0;
        if (index >= calls.length) throw HarnessError.duplicateToolCallId();
        taken.set(id, index + 1);
        const call = calls[index]!;
        // Same-id results answer that id's calls in order and are never
        // re-paired by what they carry: one whose own tool name or arguments
        // are not its in-order call's is ambiguous, whether the id repeats in
        // its turn or anywhere else in the request.
        if ((calls.length > 1 || call.repeats) && contradicts(call, result)) throw HarnessError.duplicateToolCallId();
        const resultId = result.tool_call_result_id;
        const wireResult = typeof resultId === 'string' && resultId === call.resultId ? call.wireResult : resultId;
        if (call.wire === id && wireResult === resultId) return result;
        changed = true;
        return { ...result, tool_call_id: call.wire, tool_call_result_id: wireResult ?? null };
      });
      return changed ? { ...row, tool_results: results } : row;
    }

    return row;
  });
  closeTurn();
  return out;
}

/**
 * Refuses (`duplicate_tool_call_id`) rows holding a result that contradicts
 * the call it answers where that call's id repeats, in its step or anywhere
 * else in the request: the refusal withWireIds() would make whatever results
 * are still to be written. Checked on rows whose last step may still wait on
 * results, so nothing is counted and nothing is paired by position: a
 * result goes to the only call of its step with its id, or, where the id
 * repeats in the step, to the next call with its id and tool name (a result
 * with no tool name is left unchecked here).
 *
 * @internal
 */
export function assertNoContradiction(rows: readonly JsonObject[]): void {
  const repeated = repeatedCallIds(rows);
  let calls: (TurnCall & { taken: boolean })[] = [];
  for (const row of rows) {
    if (row.type === 'assistant' && Array.isArray(row.tool_calls)) {
      const named = row.tool_calls.filter((call): call is JsonObject => isObject(call) && typeof call.id === 'string');
      if (named.length === 0) continue;
      calls = named.map((call) => {
        const resultId = typeof call.result_id === 'string' ? call.result_id : null;
        return { id: call.id as string, resultId, wire: '', wireResult: null, name: typeof call.name === 'string' ? call.name : null, argumentsKey: call.arguments_malformed === true ? null : canonicalKey(call.arguments), repeats: repeated.ids.has(call.id as string) || (resultId !== null && repeated.resultIds.has(resultId)), taken: false };
      });
      continue;
    }
    if (row.type !== 'tool_result' || !Array.isArray(row.tool_results)) continue;
    for (const result of row.tool_results) {
      if (!isObject(result) || typeof result.tool_call_id !== 'string') continue;
      const withId = calls.filter((call) => call.id === result.tool_call_id);
      if (withId.length === 0) continue;
      let call: (typeof calls)[number] | undefined;
      if (withId.length === 1) call = withId[0];
      else if (typeof result.tool_name === 'string' && result.tool_name !== '') call = withId.find((candidate) => !candidate.taken && candidate.name === result.tool_name);
      if (call === undefined) continue;
      call.taken = true;
      if ((withId.length > 1 || call.repeats) && contradicts(call, result)) throw HarnessError.duplicateToolCallId();
    }
  }
}

interface TurnCall {
  id: string;
  resultId: string | null;
  wire: string;
  wireResult: string | null;
  /** The call's tool name, or null when it has none. */
  name: string | null;
  /** The call's arguments in canonical JSON, or null when they are not a map (or are recorded as unusable). */
  argumentsKey: string | null;
  /** Whether another call of the request carries its id, or its result id. */
  repeats: boolean;
}

/**
 * The ids, and apart from them the result ids, more than one tool call of the
 * request carries, by the ids as stored.
 */
function repeatedCallIds(rows: readonly JsonObject[]): { ids: Set<string>; resultIds: Set<string> } {
  const seen = { ids: new Set<string>(), resultIds: new Set<string>() };
  const repeated = { ids: new Set<string>(), resultIds: new Set<string>() };
  const count = (kind: 'ids' | 'resultIds', id: string): void => {
    if (seen[kind].has(id)) repeated[kind].add(id);
    seen[kind].add(id);
  };
  for (const row of rows) {
    if (row.type !== 'assistant' || !Array.isArray(row.tool_calls)) continue;
    for (const call of row.tool_calls) {
      if (!isObject(call) || typeof call.id !== 'string') continue;
      count('ids', call.id);
      if (typeof call.result_id === 'string') count('resultIds', call.result_id);
    }
  }
  return repeated;
}

/**
 * Whether a result names a different tool, or carries different arguments,
 * than the call it is paired with. A result whose arguments are absent or
 * empty (a 0.3.0 row, which reads as `{}`, included) makes no claim through
 * them.
 */
function contradicts(call: TurnCall, result: JsonObject): boolean {
  if (call.name !== null && typeof result.tool_name === 'string' && result.tool_name !== call.name) return true;
  if (!isObject(result.args) || Object.keys(result.args).length === 0) return false;
  return call.argumentsKey !== null && canonicalKey(result.args) !== call.argumentsKey;
}

/** A map in canonical JSON (keys sorted at every depth), or null for anything else. */
function canonicalKey(value: JsonValue | undefined): string | null {
  return isObject(value) ? JSON.stringify(sortedKeys(value)) : null;
}

function sortedKeys(value: JsonValue): JsonValue {
  if (Array.isArray(value)) return value.map(sortedKeys);
  if (!isObject(value)) return value;
  return Object.fromEntries(Object.keys(value).sort().map((key) => [key, sortedKeys(value[key]!)]));
}

/** The wire alphabet. */
const ALPHABET = /^[A-Za-z0-9_-]+$/;
const OUTSIDE = /[^A-Za-z0-9_-]/g;

/**
 * The n-th candidate for a repeated id: `<id>_<n>` when the id is entirely in
 * [A-Za-z0-9_-] and that is at most 64 characters; otherwise `<p>_<h>`, where
 * `<h>` is the first 16 lowercase hex characters of SHA-256 over the UTF-8
 * bytes of the id, U+000A and decimal n, and `<p>` is the id with every
 * character outside [A-Za-z0-9_-] removed, cut to its first 47 characters,
 * or `id` when nothing is left.
 */
function candidate(id: string, n: number): string {
  const plain = `${id}_${n}`;
  if (ALPHABET.test(id) && plain.length <= 64) return plain;
  const hash = createHash('sha256').update(`${id}\n${n}`, 'utf8').digest('hex').slice(0, 16);
  const prefix = id.replace(OUTSIDE, '').slice(0, 47);
  return `${prefix === '' ? 'id' : prefix}_${hash}`;
}

/**
 * Provider content replayed with a row, each tool call it carries named by
 * that call's wire ids: the n-th `tool_use` block with an id answers the
 * n-th call with that id; a `function_call` item likewise, by its id, with
 * its call_id renamed as its call's result id.
 */
function withReplayedIds(additional: JsonObject, calls: readonly TurnCall[]): JsonObject {
  const rename = (list: JsonValue | undefined, type: string): JsonValue | undefined => {
    if (!Array.isArray(list)) return list;
    const seen = new Map<string, number>();
    return list.map((item) => {
      if (!isObject(item) || item.type !== type || typeof item.id !== 'string') return item;
      const index = seen.get(item.id) ?? 0;
      seen.set(item.id, index + 1);
      const call = calls.filter((candidate) => candidate.id === item.id)[index];
      if (call === undefined) return item;
      const next: JsonObject = { ...item, id: call.wire };
      if (type === 'function_call' && typeof item.call_id === 'string' && item.call_id === call.resultId) next.call_id = call.wireResult;
      return next;
    });
  };
  const next: JsonObject = { ...additional };
  if (Array.isArray(additional.content_blocks)) next.content_blocks = rename(additional.content_blocks, 'tool_use')!;
  if (Array.isArray(additional.output_items)) next.output_items = rename(additional.output_items, 'function_call')!;
  return next;
}

function isObject(value: unknown): value is JsonObject {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
