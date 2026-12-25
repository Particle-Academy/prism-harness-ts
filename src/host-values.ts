import { HarnessError } from './errors.js';
import type { JsonObject, JsonValue } from './json.js';
import { isJsonObject, jsonForm } from './json.js';

/**
 * Host values against their own JSON form (the boundary rule, json.ts).
 *
 * A value the harness is handed is read ONCE for the fields it uses, and its
 * JSON form (the form a store, a provider or another language reads) is taken
 * once. When the two disagree on any field the harness reads, the value is
 * refused with `inconsistent_host_value` before anything is recorded, run or
 * evented. The kinds, and the text, are the same in every language: tool
 * call, approval request, tool result, decision. Fields the harness does not read are never compared, so a value
 * that carries extra data of its own is accepted.
 *
 * @internal
 */

/** A thread row's lists of value objects, each with the fields the harness reads. */
const ROW_LISTS: readonly (readonly [key: string, kind: string, fields: readonly string[]])[] = [
  ['tool_calls', 'tool call', ['id', 'name', 'arguments', 'result_id', 'reasoning_id']],
  ['tool_approval_requests', 'approval request', ['approval_id', 'tool_call_id', 'arguments_format']],
  ['tool_results', 'tool result', ['tool_call_id', 'tool_name', 'result', 'args', 'tool_call_result_id']],
  // An approval response is a decision as stored: the same kind (the text
  // is the same in every language).
  ['tool_approval_responses', 'decision', ['approval_id', 'approved', 'reason']],
];

/** The fields of a model client's tool call the harness reads. */
const CALL_FIELDS: readonly string[] = ['id', 'name', 'arguments', 'resultId', 'reasoningId'];

/** The fields of a decision the harness reads. */
export const DECISION_FIELDS: readonly string[] = ['approvalId', 'approved', 'reason'];

/**
 * Whether a field as read agrees with the same field of the JSON form: the
 * two serialise to the same text. The form was taken from the same value by
 * the same serialiser, so an honest value always agrees, key order included;
 * a value that serialises differently each time it is asked does not, and is
 * refused. Compared as one string each, never element by element, so a long
 * argument list costs two serialisations and nothing per element.
 */
function agrees(read: unknown, form: JsonValue | undefined): boolean {
  let text: string | undefined;
  try {
    text = JSON.stringify(read);
  } catch {
    return false;
  }
  return text === JSON.stringify(form);
}

/** Each of `fields`, read once from `value`. */
export function readFields(value: object, fields: readonly string[]): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const field of fields) out[field] = (value as Record<string, unknown>)[field];
  return out;
}

/**
 * The identifier fields of every kind, in either spelling: every field a
 * stored row is matched or keyed by, an id or a name. One that is
 * present (neither null nor undefined) must be a primitive string: an object
 * standing in for one (a String object, or a value whose toJSON() and
 * toString() say different things) is refused even when its JSON form is a
 * string, so one value never has two spellings; a Symbol (which has no JSON
 * form, so it would read as absent), a number and a boolean are refused too.
 */
const IDENTIFIERS: ReadonlySet<string> = new Set([
  'id', 'name', 'resultId', 'result_id', 'reasoningId', 'reasoning_id',
  'approval_id', 'approvalId', 'tool_call_id', 'tool_call_result_id', 'tool_name', 'toolName',
]);

/**
 * Refuse `read` (fields read once) when it disagrees with `form` on any of
 * them, or when an identifier field that is present is not a primitive string.
 */
export function assertAgrees(kind: string, read: Record<string, unknown>, form: JsonValue | undefined): void {
  if (!isJsonObject(form)) throw HarnessError.inconsistentHostValue(kind);
  for (const [field, value] of Object.entries(read)) {
    if (IDENTIFIERS.has(field) && value !== null && value !== undefined && typeof value !== 'string') {
      throw HarnessError.inconsistentHostValue(kind);
    }
    if (!agrees(value, form[field])) throw HarnessError.inconsistentHostValue(kind);
  }
}

/**
 * The value objects of a thread row checked against the row's JSON form
 * `form` (already taken once): each tool call, approval request, tool result
 * and approval response the row holds as a list, item by item. The row
 * itself is never compared: only its JSON form is classified and stored
 * (Thread.record), so no other reading of it reaches a check. A list whose
 * in-memory value is not a list of the same length as its JSON form is
 * likewise read only as that form. Throws inconsistent_host_value on the
 * first disagreement.
 */
export function assertRowAgrees(row: unknown, form: JsonObject): void {
  if (row === null || typeof row !== 'object') return;
  for (const [key, kind, fields] of ROW_LISTS) {
    const list = (row as Record<string, unknown>)[key];
    const formed = form[key];
    if (!Array.isArray(list) || !Array.isArray(formed)) continue;
    const items: unknown[] = Array.from(list as unknown[]);
    if (items.length !== formed.length) continue;
    items.forEach((item, index) => {
      if (item !== null && typeof item === 'object' && !Array.isArray(item)) {
        assertAgrees(kind, readFields(item, fields), formed[index]);
      }
    });
  }
}

/**
 * Every identifier in a row's STORED form (`form`, the JSON form taken once):
 * each list of ROW_LISTS the form holds, item by item, whatever the
 * in-memory row looked like (a list whose toJSON() is another list, a row
 * whose toJSON() is another row). An identifier present and not null that
 * is not a string is refused with inconsistent_host_value, so one check
 * covers what is stored.
 */
export function assertStoredIdentifiers(form: JsonObject): void {
  for (const [key, kind, fields] of ROW_LISTS) {
    const formed = form[key];
    if (!Array.isArray(formed)) continue;
    for (const item of formed) {
      if (!isJsonObject(item)) continue;
      for (const field of fields) {
        if (!IDENTIFIERS.has(field)) continue;
        const value = item[field];
        if (value !== null && value !== undefined && typeof value !== 'string') throw HarnessError.inconsistentHostValue(kind);
      }
    }
  }
}

/**
 * A model client's tool call: its fields read once, checked against the
 * call's JSON form (fail closed). A call with no JSON form is refused, with
 * ONE exception: a plain call (no toJSON) whose only field with no JSON form
 * is its ARGUMENTS. Those are unusable arguments, recorded as such and never
 * run (tool-arguments.ts), so the call is checked against its JSON form
 * with them left out, and every other field must still agree.
 */
export function readToolCall(call: object): Record<string, unknown> {
  const read = readFields(call, CALL_FIELDS);
  let form: JsonValue | undefined;
  try {
    form = jsonForm(call);
  } catch {
    if (typeof (call as { toJSON?: unknown }).toJSON === 'function') throw HarnessError.inconsistentHostValue('tool call');
    let argumentsHaveForm = true;
    try {
      jsonForm(read.arguments);
    } catch {
      argumentsHaveForm = false;
    }
    if (argumentsHaveForm) throw HarnessError.inconsistentHostValue('tool call');
    let rest: JsonValue | undefined;
    try {
      rest = jsonForm({ ...call, arguments: null });
    } catch {
      throw HarnessError.inconsistentHostValue('tool call');
    }
    const { arguments: _unusable, ...others } = read;
    assertAgrees('tool call', others, rest);
    return read;
  }
  assertAgrees('tool call', read, form);
  return read;
}
