import type { JsonObject, JsonValue } from './json.js';
import { usableArguments } from './tool-arguments.js';
import { canonicalJson } from './tool-policy.js';

/** A call as an item is matched to it: its ids, its tool name and its arguments. */
export interface ItemCall {
  id: string;
  result_id: string | null;
  name: string | null;
  arguments: unknown;
  /** A call recorded as refused: its arguments are compared as the refused record. */
  arguments_malformed?: unknown;
}

/** The provider item types that carry a call, and the fields their arguments are read from. */
const CALL_FIELDS: Readonly<Record<string, readonly string[]>> = {
  function_call: ['arguments'],
  tool_use: ['input', 'partial_json'],
  function: [],
};

function isObject(value: unknown): value is JsonObject {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/**
 * Arguments as they are compared, in the form they are stored: a usable map
 * by its canonical JSON (absent, "", null, [] and "0" read as {}); arguments
 * core refuses as the one record they are all stored as
 * (UNUSABLE_ARGUMENTS_RECORD), so a refused call and the item it arrived in
 * match before sealing and after it.
 */
export function argumentsMatchKey(value: unknown): string {
  const usable = usableArguments(value);
  if (usable === null) return 'unusable';
  try {
    return `map:${canonicalJson(usable)}`;
  } catch {
    return 'unusable';
  }
}

/** The argument fields an item states its call's arguments in (a Chat entry: `function.arguments`). */
function statedArguments(item: JsonObject): unknown[] {
  const type = item.type as string;
  if (type === 'function') return isObject(item.function) && Object.hasOwn(item.function, 'arguments') ? [item.function.arguments] : [undefined];
  const fields = (CALL_FIELDS[type] ?? []).filter((field) => Object.hasOwn(item, field) && item[field] !== null);
  return fields.length === 0 ? [undefined] : fields.map((field) => item[field]);
}

/** The tool name an item states (a Chat entry: `function.name`), or null. */
function statedName(item: JsonObject): string | null {
  const name = item.type === 'function' && isObject(item.function) ? item.function.name : item.name;
  return typeof name === 'string' && name !== '' ? name : null;
}

/**
 * Whether an item carries a call's identity: a Responses `function_call` its
 * call_id (the call's result id, or its own id when it has none), or its id
 * when it carries no call_id; any other item its id.
 */
function sameIdentity(item: JsonObject, call: ItemCall): boolean {
  if (item.type === 'function_call' && typeof item.call_id === 'string' && item.call_id !== '') return item.call_id === (call.result_id ?? call.id);
  return typeof item.id === 'string' && item.id !== '' && item.id === call.id;
}

/**
 * Whether an item carries a call's id under either of its own: its `id` equal
 * to the call's id, or (a Responses `function_call`) its call_id equal to the
 * call's result id, or to its own id when it has none.
 */
export function sharesIdentity(item: JsonObject, call: ItemCall): boolean {
  if (typeof item.id === 'string' && item.id !== '' && item.id === call.id) return true;
  return item.type === 'function_call' && typeof item.call_id === 'string' && item.call_id !== '' && item.call_id === (call.result_id ?? call.id);
}

/** Whether `item` is a provider item that carries a call (a `tool_use` block, a `function_call` item, a Chat `function` entry). */
export function isCallItem(item: JsonValue | undefined): item is JsonObject {
  return isObject(item) && typeof item.type === 'string' && Object.hasOwn(CALL_FIELDS, item.type);
}

/**
 * The call each item holds, by index into `calls`, or null for an item that
 * holds none. An item holds a call only when it carries the call's identity,
 * its tool name and its arguments (one of its argument fields equal to the
 * call's arguments, compared by argumentsMatchKey()). It is never tied to a
 * call by its position. Calls that agree on all three are the same record:
 * each item takes the first of them no earlier item took, and once all are
 * taken, the first.
 */
export function heldCalls(items: readonly JsonObject[], calls: readonly ItemCall[]): (number | null)[] {
  const keys = calls.map((call) => (call.arguments_malformed === true ? 'unusable' : argumentsMatchKey(call.arguments)));
  const taken = new Set<number>();
  return items.map((item) => {
    const name = statedName(item);
    const stated = statedArguments(item).map(argumentsMatchKey);
    const candidates = calls.flatMap((call, k) => (sameIdentity(item, call) && name !== null && name === call.name && stated.includes(keys[k]!) ? [k] : []));
    if (candidates.length === 0) return null;
    const free = candidates.find((k) => !taken.has(k));
    const chosen = free ?? candidates[0]!;
    taken.add(chosen);
    return chosen;
  });
}
