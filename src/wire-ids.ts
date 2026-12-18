import { createHash } from 'node:crypto';
import { HarnessError } from './errors.js';
import type { JsonObject, JsonValue } from './json.js';
import { heldCalls, sharesIdentity, type ItemCall } from './item-calls.js';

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
 * under the wire ids of the call it holds (replayedItems(): by the call's
 * identity, tool name and arguments, never by position); an approval
 * request names its call's wire id. Content holding no call under the id of
 * a call of its row is refused (assertItemsHoldTheirCalls()); other content
 * holding no call of its row is named as a call is, a result naming it
 * answers it, and it counts when finding the ids that repeat in the
 * request, with its own name and arguments.
 *
 * Only the request changes. The rows given are never modified (a row that
 * changes is a new object), the rows as stored keep the original ids, and an
 * approval stays bound to the stored call. A wire id depends only on earlier
 * rows, so request k is sent again unchanged inside request k+1.
 *
 * @internal
 */
export function withWireIds(rows: readonly JsonObject[], options: StoredNames = {}): JsonObject[] {
  assertItemsHoldTheirCalls(rows);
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
      const items = replayedItems(row, named);
      const stored = items.unheld;
      if (named.length === 0 && stored.length === 0) return row;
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
        own.push({ id: call.id, resultId, wire, wireResult, name: typeof call.name === 'string' ? call.name : null, argumentsKey: call.arguments_malformed === true ? null : canonicalKey(call.arguments), repeats: repeatsIn(repeated, call.id, resultId) });
        if (wire === call.id && wireResult === resultId) return call;
        return { ...call, id: wire, ...(resultId === null ? {} : { result_id: wireResult }) };
      });
      // Stored provider content holding no call is named as a call is, and
      // a result naming it answers it.
      const held = stored.map((entry): TurnCall => {
        const wire = claim(entry.id);
        const wireResult = entry.resultId === null ? null : entry.resultId === entry.id ? wire : claim(entry.resultId);
        return { id: entry.id, resultId: entry.resultId, wire, wireResult, name: entry.name, argumentsKey: entry.argumentsKey, repeats: repeatsIn(repeated, entry.id, entry.resultId) };
      });
      turn.push(...own, ...held);

      const changed = [...own, ...held].some((call) => call.wire !== call.id || call.wireResult !== call.resultId);
      if (!changed) return row;
      const next: JsonObject = Array.isArray(row.tool_calls) ? { ...row, tool_calls: sentCalls } : { ...row };
      if (Array.isArray(row.tool_approval_requests)) {
        next.tool_approval_requests = row.tool_approval_requests.map((request) => {
          if (!isObject(request) || typeof request.tool_call_id !== 'string') return request;
          const call = own.find((candidate) => candidate.id === request.tool_call_id);
          return call === undefined || call.wire === call.id ? request : { ...request, tool_call_id: call.wire };
        });
      }
      if (isObject(row.additional_content)) next.additional_content = withStoredIds(withReplayedIds(row.additional_content, items.held, own), stored, held);
      return next;
    }

    if (row.type === 'tool_result' && Array.isArray(row.tool_results)) {
      ended = true;
      let changed = false;
      const names = options.storedNames?.(row);
      const results = row.tool_results.map((result, k): JsonValue => {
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
        if ((calls.length > 1 || call.repeats) && contradicts(call, result, names?.[k])) throw HarnessError.duplicateToolCallId();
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
export function assertNoContradiction(rows: readonly JsonObject[], options: StoredNames = {}): void {
  assertItemsHoldTheirCalls(rows);
  const repeated = repeatedCallIds(rows);
  let calls: (TurnCall & { taken: boolean })[] = [];
  for (const row of rows) {
    if (row.type === 'assistant') {
      const named = (Array.isArray(row.tool_calls) ? row.tool_calls : []).filter((call): call is JsonObject => isObject(call) && typeof call.id === 'string');
      const items = replayedItems(row, named);
      const stored = items.unheld;
      if (named.length === 0 && stored.length === 0) continue;
      calls = [
        ...named.map((call) => {
          const resultId = typeof call.result_id === 'string' ? call.result_id : null;
          return { id: call.id as string, resultId, wire: '', wireResult: null, name: typeof call.name === 'string' ? call.name : null, argumentsKey: call.arguments_malformed === true ? null : canonicalKey(call.arguments), repeats: repeatsIn(repeated, call.id as string, resultId), taken: false };
        }),
        ...stored.map((entry) => ({ id: entry.id, resultId: entry.resultId, wire: '', wireResult: null, name: entry.name, argumentsKey: entry.argumentsKey, repeats: repeatsIn(repeated, entry.id, entry.resultId), taken: false })),
      ];
      continue;
    }
    if (row.type !== 'tool_result' || !Array.isArray(row.tool_results)) continue;
    const names = options.storedNames?.(row);
    for (const [k, result] of row.tool_results.entries()) {
      if (!isObject(result) || typeof result.tool_call_id !== 'string') continue;
      const withId = calls.filter((call) => call.id === result.tool_call_id);
      if (withId.length === 0) continue;
      let call: (typeof calls)[number] | undefined;
      if (withId.length === 1) call = withId[0];
      else if (typeof result.tool_name === 'string' && result.tool_name !== '') call = withId.find((candidate) => !candidate.taken && candidate.name === result.tool_name);
      if (call === undefined) continue;
      call.taken = true;
      if ((withId.length > 1 || call.repeats) && contradicts(call, result, names?.[k])) throw HarnessError.duplicateToolCallId();
    }
  }
}

/**
 * Refuses the rows when an assistant row replays a provider item holding no
 * call of the row under the id of one of its calls (replayedItems()), before
 * anything else is checked and before any of a host row's provider content
 * is left out of the request, so such an item is refused, never sent and
 * never dropped. The tool name decides first: an item naming another tool
 * than every call of its row with its id (or no tool name, or one that is
 * not text, where that call's arguments are readable) is
 * `unreplayable_stored_content`, whatever its arguments; one naming that
 * call's tool with other arguments is `duplicate_tool_call_id`.
 *
 * @internal
 */
export function assertItemsHoldTheirCalls(rows: readonly JsonObject[]): void {
  let duplicate = false;
  for (const row of rows) {
    if (row.type !== 'assistant') continue;
    const named = (Array.isArray(row.tool_calls) ? row.tool_calls : []).filter((call): call is JsonObject => isObject(call) && typeof call.id === 'string');
    const refused = replayedItems(row, named).refused;
    if (refused === 'unreplayable') throw HarnessError.unreplayableStoredContent();
    if (refused === 'duplicate') duplicate = true;
  }
  if (duplicate) throw HarnessError.duplicateToolCallId();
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
 * The ids, and apart from them the call_ids (a call's own id when it has no
 * call_id), more than one tool call of the request carries, by the ids as
 * stored.
 */
function repeatedCallIds(rows: readonly JsonObject[]): { ids: Set<string>; resultIds: Set<string> } {
  const seen = { ids: new Set<string>(), resultIds: new Set<string>() };
  const repeated = { ids: new Set<string>(), resultIds: new Set<string>() };
  const count = (kind: 'ids' | 'resultIds', id: string): void => {
    if (seen[kind].has(id)) repeated[kind].add(id);
    seen[kind].add(id);
  };
  for (const row of rows) {
    if (row.type !== 'assistant') continue;
    const calls = (Array.isArray(row.tool_calls) ? row.tool_calls : []).filter((call): call is JsonObject => isObject(call) && typeof call.id === 'string');
    for (const call of calls) {
      count('ids', call.id as string);
      // A call with no call_id is sent under its own id as its call_id.
      count('resultIds', typeof call.result_id === 'string' ? call.result_id : call.id as string);
    }
    // Stored provider content holding no call counts by its id and call_id.
    for (const entry of replayedItems(row, calls).unheld) {
      count('ids', entry.id);
      count('resultIds', entry.resultId ?? entry.id);
    }
  }
  return repeated;
}

/**
 * Each tool-result row's results' tool names as they were STORED, in result
 * order, where the rows given carry another (the readers name a result by
 * the call it answers). Absent: the names the results carry.
 */
interface StoredNames {
  storedNames?: (row: JsonObject) => readonly string[] | undefined;
}

/**
 * Whether a call's id, or its call_id (its own id when it has none), is
 * carried by more than one call of the request.
 */
function repeatsIn(repeated: { ids: Set<string>; resultIds: Set<string> }, id: string, resultId: string | null): boolean {
  return repeated.ids.has(id) || repeated.resultIds.has(resultId ?? id);
}

/** A replayed `tool_use` block or `function_call` item that holds no call of its row. */
interface StoredEntry {
  list: 'content_blocks' | 'output_items';
  /** Its position in that list. */
  at: number;
  id: string;
  /** A Responses item's call_id, or null. */
  resultId: string | null;
  name: string | null;
  argumentsKey: string | null;
}

/** The call each replayed item of a row holds, by its list, position and the call's index in the row. */
interface HeldItem {
  list: 'content_blocks' | 'output_items';
  at: number;
  call: number;
}

/**
 * The provider content a row replays (`tool_use` blocks, `function_call`
 * items with an id), each item matched to the call of the row it holds: one
 * carrying that call's identity, tool name and arguments (heldCalls()),
 * never by its position. `unheld` lists the items holding no call.
 * `refused` says how the row is refused when one of those carries the id of
 * a call of its row (assertItemsHoldTheirCalls()): 'unreplayable' when such
 * an item names a tool no call of the row with its id has (no name, or one
 * that is not text, differs from a call whose arguments are readable),
 * else 'duplicate' (the call's tool with other arguments).
 */
function replayedItems(row: JsonObject, calls: readonly JsonObject[]): { held: HeldItem[]; unheld: StoredEntry[]; refused: 'unreplayable' | 'duplicate' | null } {
  const out = { held: [] as HeldItem[], unheld: [] as StoredEntry[], refused: null as 'unreplayable' | 'duplicate' | null };
  if (!isObject(row.additional_content)) return out;
  const matched: ItemCall[] = calls.map((call) => ({
    id: call.id as string,
    result_id: typeof call.result_id === 'string' ? call.result_id : null,
    name: typeof call.name === 'string' ? call.name : null,
    arguments: call.arguments,
    arguments_malformed: call.arguments_malformed,
  }));
  for (const [list, type] of [['content_blocks', 'tool_use'], ['output_items', 'function_call']] as const) {
    const items = row.additional_content[list];
    if (!Array.isArray(items)) continue;
    const at = items.flatMap((item, k) => (isObject(item) && item.type === type && typeof item.id === 'string' && item.id !== '' ? [k] : []));
    const holders = heldCalls(at.map((k) => items[k] as JsonObject), matched);
    at.forEach((k, n) => {
      const item = items[k] as JsonObject;
      const call = holders[n] ?? null;
      if (call !== null) {
        out.held.push({ list, at: k, call });
        return;
      }
      const sharing = matched.filter((candidate) => sharesIdentity(item, candidate));
      if (sharing.length > 0) {
        // The tool name decides first. A missing or non-text name differs
        // from a call whose arguments are readable, as another name does.
        const name = typeof item.name === 'string' && item.name !== '' ? item.name : null;
        const differs = (candidate: ItemCall): boolean => (name === null ? candidate.arguments_malformed !== true : candidate.name !== name);
        if (sharing.every(differs)) out.refused = 'unreplayable';
        else out.refused ??= 'duplicate';
      }
      const input = type === 'tool_use' ? item.input : parsedArguments(item.arguments);
      out.unheld.push({ list, at: k, id: item.id as string, resultId: type === 'function_call' && typeof item.call_id === 'string' && item.call_id !== '' ? item.call_id : null, name: typeof item.name === 'string' ? item.name : null, argumentsKey: canonicalKey(input) });
    });
  }
  return out;
}

/** A Responses item's arguments (a JSON text) read as a map, or undefined. */
function parsedArguments(value: JsonValue | undefined): JsonValue | undefined {
  if (isObject(value)) return value;
  if (typeof value !== 'string') return undefined;
  try {
    return JSON.parse(value) as JsonValue;
  } catch {
    return undefined;
  }
}

/** The stored content holding no call, named by its wire ids. */
function withStoredIds(additional: JsonObject, stored: readonly StoredEntry[], held: readonly TurnCall[]): JsonObject {
  if (stored.length === 0) return additional;
  const next: JsonObject = { ...additional };
  stored.forEach((entry, k) => {
    const call = held[k]!;
    if (call.wire === entry.id && call.wireResult === entry.resultId) return;
    const list = [...(next[entry.list] as JsonValue[])];
    const item = list[entry.at] as JsonObject;
    list[entry.at] = { ...item, id: call.wire, ...(entry.resultId === null ? {} : { call_id: call.wireResult }) };
    next[entry.list] = list;
  });
  return next;
}

/**
 * Whether a result names a different tool, or carries different arguments,
 * than the call it is paired with. A result whose arguments are absent or
 * empty (a 0.3.0 row, which reads as `{}`, included) makes no claim through
 * them.
 */
function contradicts(call: TurnCall, result: JsonObject, storedName?: string): boolean {
  // The name the result was STORED with, where the readers gave it its
  // call's name; an empty name makes no claim, as an absent one.
  const name = storedName ?? result.tool_name;
  if (call.name !== null && typeof name === 'string' && name !== '' && name !== call.name) return true;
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
 * Provider content replayed with a row, each item holding a call (replayedItems())
 * named by that call's wire ids: a `tool_use` block's id, a `function_call`
 * item's id and call_id (its call's wire result id, or its wire id when the
 * call has no result id of its own).
 */
function withReplayedIds(additional: JsonObject, held: readonly HeldItem[], calls: readonly TurnCall[]): JsonObject {
  const next: JsonObject = { ...additional };
  for (const { list, at, call: k } of held) {
    const call = calls[k]!;
    const items = [...(next[list] as JsonValue[])];
    const item = items[at] as JsonObject;
    const renamed: JsonObject = { ...item, id: call.wire };
    if (list === 'output_items' && typeof item.call_id === 'string' && item.call_id !== '') renamed.call_id = call.wireResult ?? call.wire;
    items[at] = renamed;
    next[list] = items;
  }
  return next;
}

function isObject(value: unknown): value is JsonObject {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
