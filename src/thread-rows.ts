import type { JsonObject, JsonValue } from './json.js';
import { createHash } from 'node:crypto';
import { UNUSABLE_ARGUMENTS_RECORD, phpArgumentsJson, usableArguments } from './tool-arguments.js';
import { canonicalJson } from './tool-policy.js';
import { HarnessError } from './errors.js';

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
  /**
   * Set (true) only in the views (threadView(), the request view) on a call
   * whose stored arguments could not be used; `arguments` is then the RAW
   * stored value, not an object. An LlmClient must refuse such a call rather
   * than send it (prism-ts: malformed_tool_call_arguments).
   */
  arguments_malformed?: true;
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
  /** The call this approval was asked for (round 15, CALL_BINDING_KEY): its LAST key. */
  harness_call?: { tool_name: string; args_digest: string };
};

/**
 * The key of the binding on every approval request the runtime writes when
 * a step parks (round 15, the reference's shape): `{tool_name, args_digest}`,
 * the request's LAST key; `args_digest` is `sha256:` and the hex sha256 of
 * the call's arguments as canonical JSON (callArgsDigest). A call runs only
 * when its id (the request's pairing), its tool name and that digest all
 * match its request's; otherwise it is denied. A request stored before
 * bindings were kept has none, and binds to its own step's call paired by
 * position (the request is its FIRST asker's, so that call is the one the
 * person was shown).
 *
 * @internal
 */
export const CALL_BINDING_KEY = 'harness_call';

/** The digest a binding holds for a call's arguments, as stored (a JSON string decoded first). @internal */
export function callArgsDigest(args: JsonValue | undefined): string {
  return `sha256:${createHash('sha256').update(canonicalJson(usableArguments(args) ?? {}), 'utf8').digest('hex')}`;
}

/**
 * The outcome of an approved call the resolver may not start (round 15, the
 * reference's text): its request does not bind it (item 7), or it is no
 * longer open. Written only for a call that has no outcome yet.
 *
 * @internal
 */
/** A paused call whose tool is not offered to the resume (G-472 E2; the reference's Thread::NOT_OFFERED_RESULT). @internal */
export const NOT_OFFERED_RESULT = 'Tool call was not run because its tool is not offered';

export const UNBOUND_APPROVAL_RESULT = 'Not run: this call is not the one that was approved, or it is no longer open.';

/** `request` bound to `call` (CALL_BINDING_KEY last). @internal */
export function boundRequest(request: ApprovalRequestEntry, call: { name: string; arguments: JsonValue | undefined }): ApprovalRequestEntry {
  const { harness_call: _old, ...rest } = request;
  return { ...rest, harness_call: { tool_name: call.name, args_digest: callArgsDigest(call.arguments) } };
}

/**
 * `row` (an assistant step) with every approval request bound to its OWN
 * call (CALL_BINDING_KEY last): the first call with the request's
 * tool_call_id not already taken by an earlier request of the step. A
 * request with no call of its own is left unbound. Thread.record() writes it
 * on every stored step with requests, a host's or the runtime's (round 15).
 *
 * @internal
 */
export function withBoundRequests(row: JsonObject): JsonObject {
  const calls = stepCalls(row);
  const requests = row.tool_approval_requests;
  if (calls.length === 0 || !Array.isArray(requests) || requests.length === 0) return row;
  const taken = new Set<number>();
  const bound = requests.map((request) => {
    if (!isObject(request)) return request;
    const at = calls.findIndex((call, index) => !taken.has(index) && text(call.id) === text(request.tool_call_id));
    if (at === -1) return request;
    taken.add(at);
    const call = calls[at]!;
    const { [CALL_BINDING_KEY]: _old, ...rest } = request;
    return { ...rest, [CALL_BINDING_KEY]: { tool_name: text(call.name), args_digest: callArgsDigest(call.arguments) } };
  });
  return { ...row, tool_approval_requests: bound };
}

/** Whether `request` may decide `call`: its binding names the call's tool and arguments digest; a request with none binds by position. @internal */
export function bindsCall(request: JsonObject | undefined, call: JsonObject): boolean {
  if (request === undefined || !Object.hasOwn(request, CALL_BINDING_KEY)) return true;
  const binding = request[CALL_BINDING_KEY];
  return isObject(binding) && binding.tool_name === call.name && binding.args_digest === callArgsDigest(call.arguments);
}

/**
 * The marker on an approval request whose call was stored exactly as the model
 * sent it. 0.11.0 and earlier stored a call whose arguments were a bare number
 * or boolean as `{}`, the same as a real call with no arguments, and wrote no
 * marker; such an approval expires instead of running.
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

/**
 * Set (true) by the harness on a refused call's row when the call was a
 * provider's own server or MCP tool use, whose item is not stored: the row
 * keeps the call refused, and it is never sent back to a provider, as a call
 * or as an answer (requestView).
 */
export const PROVIDER_TOOL_KEY = 'harness_provider_tool';

/** The keys a refused call's row keeps besides its id, name, arguments and flag: the row's own shape, and the harness's own flag. */
const CALL_ROW_KEYS = ['result_id', 'reasoning_id', 'reasoning_summary', PROVIDER_TOOL_KEY] as const;

/**
 * A call whose arguments are unusable, as it is recorded and viewed (round 18,
 * thr-0055): UNUSABLE_ARGUMENTS_RECORD in place of its arguments, flagged
 * `arguments_malformed: true`, with its result and reasoning ids in place.
 * Any other key on it is not kept. @internal
 */
export function unusableCallRecord(call: ToolCallRow): ToolCallRow {
  const out: Record<string, unknown> = { id: call.id, name: call.name, arguments: UNUSABLE_ARGUMENTS_RECORD, arguments_malformed: true };
  for (const key of Object.keys(call)) {
    if (!(CALL_ROW_KEYS as readonly string[]).includes(key)) continue;
    const value = (call as Record<string, unknown>)[key];
    // The harness's own flag is kept only as it writes it.
    if (key !== PROVIDER_TOOL_KEY || value === true) out[key] = value;
  }
  return out as unknown as ToolCallRow;
}

/**
 * The item types that carry a call the harness runs (G-494), and the
 * top-level fields its arguments are read from (the fields that DECIDE the
 * call). A nested `function.arguments` is read too, on every one of them.
 */
const CALL_ITEMS: Readonly<Record<string, readonly string[]>> = {
  function_call: ['arguments'],
  tool_use: ['input', 'partial_json'],
  function: [],
};

/** Every top-level field an item can carry a call's arguments in (G-503). */
const ARGUMENT_FIELDS = ['arguments', 'input', 'partial_json'] as const;

/** The provider-native lists of a row's additional content. */
const ITEM_LISTS = ['output_items', 'content_blocks', 'tool_calls'] as const;

/** A call as sealing reads it: its ids and the arguments it arrived with. */
type SealCall = { id: string; result_id: string | null; arguments: unknown; arguments_malformed?: unknown };

/**
 * An assistant row's calls and provider-native content as STORED (G-472,
 * thr-0056; G-494, G-503), the reference's UnusableArguments::sealed()
 * spelled the same: what ran, never the model's text, and never decided by
 * matching values. Call items are read from the three item lists
 * (`output_items`, `content_blocks`, `tool_calls`); an object naming a
 * refused call is sealed under any key of the content (sealedInFull()), and
 * every call it names is refused with it (closeRefused()).
 *
 * A CALL ITEM (a Responses `function_call`, an Anthropic `tool_use`, a Chat
 * Completions `function` entry) is tied to its call the way its provider ties
 * them: a Responses item by `call_id` (the call's result id), then `id`; a
 * block or a Chat entry by `id`; when calls repeat an identity, the first one
 * no earlier item took, and once every such call is taken, the first of them
 * (so one call carried in several lists, or a streamed block beside its final
 * one, is sealed in each). Every argument field it carries (`arguments`,
 * `input`, `partial_json`, a nested `function.arguments`; a null field is
 * skipped) holds its call's stored form in the form the provider carries it:
 * the reference core's argumentsAsJson() text where the field is text, the
 * object where it is an object, UNUSABLE_ARGUMENTS_RECORD when the call is
 * refused. An item no call claims is sealed field by field on its own value.
 *
 * IDENTITY BEATS THE LABEL for a refused call (G-503): ANY item (a call
 * item, or one with a case-varied or unknown label, a custom tool's item, a
 * label that is not text) whose `call_id` or `id` equals a refused call's id
 * or result id (crossed too) has every argument field sealed with the
 * marker. A usable call is owned only uncrossed. Any other item (a custom tool's free-text `input` naming no refused
 * call, any unrelated `{}`) is kept exactly as written.
 *
 * A call is refused when its own arguments are unusable, when it is already
 * flagged, or when a call item names it and carries refused arguments in a
 * field its call is read from (a nested `function.arguments` decides only on
 * a `function` entry). `refused` lists those calls by index.
 * @internal
 */
export function sealedCalls<T extends SealCall>(calls: readonly T[], content: JsonObject | null): { refused: Set<number>; content: JsonObject | null; providerTools: Set<number> } {
  const providerTools = new Set<number>();
  const refused = new Set<number>();
  calls.forEach((call, k) => { if (call.arguments_malformed === true || usableArguments(call.arguments) === null) refused.add(k); });
  if (content === null) return { refused, content, providerTools };
  // The calls an item names under EITHER identity (G-503, crossed too: its
  // call_id or id equal to a call's id or result id). Only refusal reads it;
  // a usable call is owned only uncrossed (itemOwner).
  const named = (item: JsonObject): number[] => {
    const names = [item.call_id, item.id].filter((name): name is string => typeof name === 'string' && name !== '');
    return calls.flatMap((call, k) => (names.some((name) => name === call.id || name === call.result_id) ? [k] : []));
  };
  const claimed = new Set<number>();
  const slots: { list: string; at: number; path: string[]; owner: number | null; value: JsonValue; usable: JsonObject | null; names: number[] }[] = [];
  const others: { list: string; at: number; item: JsonObject }[] = [];
  for (const list of ITEM_LISTS) {
    const items = content[list];
    if (!Array.isArray(items)) continue;
    items.forEach((item, at) => {
      if (!isObject(item)) return;
      if (typeof item.type !== 'string' || !Object.hasOwn(CALL_ITEMS, item.type)) { others.push({ list, at, item }); return; }
      const type = item.type;
      const owner = itemOwner(item, type, calls, claimed);
      const names = named(item);
      const fields: [string[], JsonValue, boolean][] = [];
      for (const field of ARGUMENT_FIELDS) {
        if (Object.hasOwn(item, field) && item[field] !== null) fields.push([[field], item[field]!, CALL_ITEMS[type]!.includes(field)]);
      }
      if (isObject(item.function) && Object.hasOwn(item.function, 'arguments') && item.function.arguments !== null) {
        // A Chat Completions entry's call is read from here; on any other
        // item it is a copy, never what decides the call.
        fields.push([['function', 'arguments'], item.function.arguments!, type === 'function']);
      }
      for (const [path, value, decides] of fields) {
        const usable = usableArguments(value);
        if (decides && usable === null) {
          if (owner !== null) refused.add(owner);
          for (const k of names) refused.add(k);
        }
        slots.push({ list, at, path, owner, value, usable, names });
      }
    });
  }
  // Every call named beside a refused one, anywhere in the content, is refused with it.
  closeRefused(calls, content, refused);
  // Identity beats the label for a refused call (G-503).
  for (const { list, at, item } of others) {
    const names = named(item);
    if (!names.some((k) => refused.has(k))) continue;
    for (const field of ARGUMENT_FIELDS) {
      if (Object.hasOwn(item, field) && item[field] !== null) slots.push({ list, at, path: [field], owner: null, value: item[field]!, usable: null, names });
    }
    if (isObject(item.function) && Object.hasOwn(item.function, 'arguments') && item.function.arguments !== null) {
      slots.push({ list, at, path: ['function', 'arguments'], owner: null, value: item.function.arguments!, usable: null, names });
    }
  }
  if (slots.length === 0) return { refused, content: sealedInFull(content, calls, refused, providerTools), providerTools };

  const out: JsonObject = { ...content };
  for (const list of ITEM_LISTS) if (Array.isArray(content[list])) out[list] = [...(content[list] as JsonValue[])];
  for (const { list, at, path, owner, value, usable, names } of slots) {
    const given: unknown = owner !== null ? calls[owner]!.arguments : value;
    const source = owner !== null ? usableArguments(given) : usable;
    // An item naming a refused call under either identity is sealed (G-503).
    const form: JsonValue = (owner !== null && refused.has(owner)) || names.some((k) => refused.has(k)) || source === null
      ? UNUSABLE_ARGUMENTS_RECORD
      // What ran, in the form the provider carries it.
      : typeof value === 'string' ? phpArgumentsJson(given) ?? UNUSABLE_ARGUMENTS_RECORD : source;
    const items = out[list] as JsonValue[];
    const item = items[at] as JsonObject;
    items[at] = path.length === 1 ? { ...item, [path[0]!]: form } : { ...item, function: { ...(item.function as JsonObject), arguments: form } };
  }
  return { refused, content: sealedInFull(out, calls, refused, providerTools), providerTools };
}

/**
 * Every field an item can carry arguments in, at any depth, as the shared
 * thread-rows contract reads a refused call's items.
 */
const SEALED_FIELDS: ReadonlySet<string> = new Set(['arguments', 'input', 'partial_json', 'args', 'parameters']);

/**
 * The keys an item naming a refused call keeps as given: the keys core reads
 * to replay a stored entry or pair it with its call or result. Every other key
 * of such an item is dropped.
 */
const IDENTITY_KEYS: ReadonlySet<string> = new Set(['type', 'id', 'call_id', 'name', 'status', 'tool_use_id']);

/** The keys an object's own identity is read from when judging whether it is an item of its own. */
const OWN_ID_KEYS = ['id', 'toolUseId'] as const;

/**
 * The deepest nesting walked when sealing, the same ceiling as the PHP
 * reference's JSON encoder. A value nested deeper inside content that holds a
 * refused call is sealed whole rather than walked.
 */
const SEAL_DEPTH = 512;

/** An object with an id of its own and an argument field: an item, judged by itself. */
function isOwnItem(value: JsonObject): boolean {
  if (!OWN_ID_KEYS.some((key) => Object.hasOwn(value, key))) return false;
  for (const key of SEALED_FIELDS) if (Object.hasOwn(value, key)) return true;
  return isObject(value.function) && [...SEALED_FIELDS].some((key) => Object.hasOwn(value.function as JsonObject, key));
}

/**
 * Every text an object could name a call by: any string in it outside its
 * argument fields (and a nested function's arguments), at any depth, not
 * looking into a nested item of its own. `deep` when the walk reached the
 * depth ceiling, so what lies past it is unknown.
 */
function linksOf(value: JsonObject, depth: number): { texts: string[]; deep: boolean } {
  const texts: string[] = [];
  let deep = false;
  const walk = (inner: JsonValue | undefined, at: number): void => {
    if (typeof inner === 'string') { texts.push(inner); return; }
    if (!Array.isArray(inner) && !isObject(inner)) return;
    if (at >= SEAL_DEPTH) { deep = true; return; }
    if (Array.isArray(inner)) { for (const entry of inner) walk(entry, at + 1); return; }
    if (!isOwnItem(inner)) for (const entry of Object.values(inner)) walk(entry, at + 1);
  };
  for (const [key, inner] of Object.entries(value)) {
    if (SEALED_FIELDS.has(key)) continue;
    if (key === 'function' && isObject(inner)) {
      for (const [name, entry] of Object.entries(inner)) if (name !== 'arguments') walk(entry, depth + 2);
      continue;
    }
    walk(inner, depth + 1);
  }
  return { texts, deep };
}

/** Every object in a value, at any depth below the ceiling, nested items included, with its depth. */
function objectsIn(value: JsonValue, depth: number): { object: JsonObject; depth: number }[] {
  const out: { object: JsonObject; depth: number }[] = [];
  const stack: [JsonValue, number][] = [[value, depth]];
  while (stack.length > 0) {
    const [current, at] = stack.pop()!;
    if (at >= SEAL_DEPTH) continue;
    if (Array.isArray(current)) for (const entry of current) stack.push([entry, at + 1]);
    else if (isObject(current)) {
      out.push({ object: current, depth: at });
      for (const entry of Object.values(current)) stack.push([entry!, at + 1]);
    }
  }
  return out;
}

/**
 * The one argument field kept on a refused call's item, as the marker, by
 * the item's type matched exactly: `input` on an Anthropic tool_use block,
 * `arguments` on a Responses function_call item. An item of any other type
 * keeps no argument field.
 */
const SEALED_FIELD_OF: ReadonlyMap<string, string> = new Map([
  ['tool_use', 'input'],
  ['function_call', 'arguments'],
]);

/**
 * The item types, matched exactly, that are not stored at all when they name
 * a refused call: a server or MCP tool use, which the provider replays only
 * beside its result. Their paired result is left out with them.
 */
const DROPPED_TYPES: ReadonlySet<string> = new Set(['server_tool_use', 'mcp_tool_use']);

/** What sealValue() returns for a value that is not stored at all. */
const DROP: unique symbol = Symbol('not stored');

/**
 * Whether an object naming a refused call is left out whole rather than
 * stored sealed: a server or MCP tool use, or an item whose `name` is not
 * text (it could not be paired with its call by name).
 */
function leftOut(value: JsonObject): boolean {
  if (typeof value.type === 'string' && DROPPED_TYPES.has(value.type)) return true;
  return Object.hasOwn(value, 'name') && typeof value.name !== 'string';
}

/**
 * An object naming a refused call as it is stored: its identity keys
 * (IDENTITY_KEYS) as given when their value is text (an object, array or any
 * other value under one is dropped, with everything in it), the argument field its exact type carries
 * (SEALED_FIELD_OF) as UNUSABLE_ARGUMENTS_RECORD, and nothing else, at any
 * depth. Keys keep their written order.
 */
function sealedForm(value: JsonObject): JsonObject {
  const sealedField = typeof value.type === 'string' ? SEALED_FIELD_OF.get(value.type) : undefined;
  const out: JsonObject = {};
  for (const [key, inner] of Object.entries(value)) {
    if (IDENTITY_KEYS.has(key)) { if (typeof inner === 'string') out[key] = inner; }
    else if (key === sealedField) out[key] = UNUSABLE_ARGUMENTS_RECORD;
  }
  return out;
}

/** Whether a sealed form is the object it was made from, key for key. */
function sameForm(form: JsonObject, value: JsonObject): boolean {
  const keys = Object.keys(value);
  return Object.keys(form).length === keys.length && keys.every((key) => form[key] === value[key]);
}

/**
 * A value with every object in it, at any depth, that names a refused call
 * stored in its sealed form (sealedForm()), or left out (DROP) when it is a
 * server or MCP tool use or its name is not text; the ids of what is left
 * out are added to `dropped`. An object naming none is walked for one that
 * does (a call item inside a wrapper) and otherwise kept. A value past the
 * depth ceiling is sealed whole. Unchanged values keep their identity.
 */
function sealValue(value: JsonValue, identities: ReadonlySet<string>, depth: number, dropped: Set<string>, server: Set<string>): JsonValue | typeof DROP {
  if (Array.isArray(value)) {
    if (depth >= SEAL_DEPTH) return UNUSABLE_ARGUMENTS_RECORD;
    let changed = false;
    const out: JsonValue[] = [];
    for (const entry of value) {
      const next = sealValue(entry, identities, depth + 1, dropped, server);
      if (next !== entry) changed = true;
      if (next !== DROP) out.push(next);
    }
    return changed ? out : value;
  }
  if (!isObject(value)) return value;
  if (depth >= SEAL_DEPTH) return UNUSABLE_ARGUMENTS_RECORD;
  const { texts, deep } = linksOf(value, depth);
  if (deep || texts.some((name) => identities.has(name))) {
    if (leftOut(value)) {
      if (typeof value.id === 'string' && value.id !== '') {
        dropped.add(value.id);
        if (typeof value.type === 'string' && DROPPED_TYPES.has(value.type)) server.add(value.id);
      }
      return DROP;
    }
    const form = sealedForm(value);
    return sameForm(form, value) ? value : form;
  }
  let changed = false;
  const out: JsonObject = {};
  for (const [key, inner] of Object.entries(value)) {
    const next = sealValue(inner!, identities, depth + 1, dropped, server);
    if (next !== inner) changed = true;
    if (next !== DROP) out[key] = next;
  }
  return changed ? out : value;
}

/**
 * A value with every object whose `tool_use_id` is one of `ids` left out
 * (DROP), at any depth below the ceiling: the results paired with a block
 * that is not stored.
 */
function withoutPaired(value: JsonValue, ids: ReadonlySet<string>, depth: number): JsonValue | typeof DROP {
  if (depth >= SEAL_DEPTH) return value;
  if (Array.isArray(value)) {
    let changed = false;
    const out: JsonValue[] = [];
    for (const entry of value) {
      const next = withoutPaired(entry, ids, depth + 1);
      if (next !== entry) changed = true;
      if (next !== DROP) out.push(next);
    }
    return changed ? out : value;
  }
  if (!isObject(value)) return value;
  if (typeof value.tool_use_id === 'string' && ids.has(value.tool_use_id)) return DROP;
  let changed = false;
  const out: JsonObject = {};
  for (const [key, inner] of Object.entries(value)) {
    const next = withoutPaired(inner!, ids, depth + 1);
    if (next !== inner) changed = true;
    if (next !== DROP) out[key] = next;
  }
  return changed ? out : value;
}

/** The ids and result ids of the refused calls. */
function refusedIdentities(calls: readonly SealCall[], refused: ReadonlySet<number>): Set<string> {
  const identities = new Set<string>();
  refused.forEach((k) => {
    for (const name of [calls[k]?.id, calls[k]?.result_id]) if (typeof name === 'string' && name !== '') identities.add(name);
  });
  return identities;
}

/**
 * The refused calls closed over every object of the content, at any depth and
 * under any key (fail closed): an object that names a refused call is stored
 * sealed whole, so every call it names is refused with it, until nothing
 * changes. An object whose walk reaches the depth ceiling is sealed whenever
 * any call is refused, so it refuses every call it names then. So sealing a
 * sealed row changes nothing, whatever the order of items or calls.
 */
function closeRefused(calls: readonly SealCall[], content: JsonObject, refused: Set<number>): void {
  if (refused.size === 0) return;
  const naming = Object.values(content).flatMap((value) => objectsIn(value!, 1)).map(({ object, depth }) => {
    const { texts, deep } = linksOf(object, depth);
    const names = new Set(texts);
    const named = calls.flatMap((call, k) => ((names.has(call.id) && call.id !== '') || (call.result_id !== null && call.result_id !== '' && names.has(call.result_id)) ? [k] : []));
    return { named, deep };
  }).filter(({ named }) => named.length > 0);
  let grown = true;
  while (grown) {
    grown = false;
    for (const { named, deep } of naming) {
      if ((deep || named.some((k) => refused.has(k))) && named.some((k) => !refused.has(k))) {
        for (const k of named) refused.add(k);
        grown = true;
      }
    }
  }
}

/**
 * The content with every object in it, under any key and at any depth, that
 * names a refused call (by its id or result id) stored in its sealed form,
 * or left out together with the results paired with it. A key whose whole
 * value is left out is not stored.
 */
function sealedInFull(content: JsonObject, calls: readonly SealCall[], refused: ReadonlySet<number>, providerTools: Set<number>): JsonObject {
  const identities = refusedIdentities(calls, refused);
  if (identities.size === 0) return content;
  const dropped = new Set<string>();
  const server = new Set<string>();
  let changed = false;
  let out: JsonObject = {};
  for (const [key, value] of Object.entries(content)) {
    const next = sealValue(value!, identities, 1, dropped, server);
    if (next !== value) changed = true;
    if (next !== DROP) out[key] = next;
  }
  // The refused calls whose server or MCP tool use was left out.
  refused.forEach((k) => { if ([calls[k]?.id, calls[k]?.result_id].some((name) => typeof name === 'string' && server.has(name))) providerTools.add(k); });
  if (dropped.size > 0) {
    const paired: JsonObject = {};
    for (const [key, value] of Object.entries(out)) {
      const next = withoutPaired(value!, dropped, 1);
      if (next !== value) changed = true;
      if (next !== DROP) paired[key] = next;
    }
    out = paired;
  }
  return changed ? out : content;
}

/**
 * The call an item belongs to, tied the way its provider ties them: a
 * Responses item by `call_id` (the call's result id), then by `id`; an
 * Anthropic block or a Chat Completions entry by `id`. When calls repeat an
 * identity, each item takes the first such call no earlier item took.
 */
function itemOwner(item: JsonObject, type: string, calls: readonly SealCall[], claimed: Set<number>): number | null {
  const keys: [string, (call: SealCall) => string | null][] = type === 'function_call'
    ? [['call_id', (call) => call.result_id], ['id', (call) => call.id]]
    : [['id', (call) => call.id]];
  for (const [field, of] of keys) {
    const name = item[field];
    if (typeof name !== 'string' || name === '') continue;
    let first: number | null = null;
    for (let k = 0; k < calls.length; k++) {
      if (of(calls[k]!) !== name) continue;
      first ??= k;
      if (!claimed.has(k)) { claimed.add(k); return k; }
    }
    if (first !== null) return first;
  }
  return null;
}

/**
 * Provider state as the JSON form it is stored in, taken once: the same
 * round trip a store makes, so what is judged is exactly what is stored. A
 * value that cannot be serialised throws here, before anything is stored.
 * @internal
 */
export function jsonForm(value: unknown): JsonValue | undefined {
  if (value === undefined) return undefined;
  const text = JSON.stringify({ value });
  return (JSON.parse(text) as { value?: JsonValue }).value;
}

/**
 * A row as the JSON form it is stored in, taken once (a toJSON, a getter, a
 * proxy or a class instance anywhere in it is what it serialises to, never
 * re-read). An assistant row's additional_content that is not an object is
 * not stored.
 */
function storedForm(given: JsonObject): JsonObject {
  const form = jsonForm(given);
  if (!isObject(form)) throw HarnessError.unmappableContent('a message to store does not serialise to a JSON object');
  if (form.type === 'assistant' && Object.hasOwn(form, 'additional_content') && !isObject(form.additional_content)) delete form.additional_content;
  return form;
}

/**
 * A row as it is STORED (G-472, thr-0056: store what ran), whoever writes it:
 * each call's arguments as what it runs with, its decoded object ("", null,
 * [], {} and "0" as {}), or UNUSABLE_ARGUMENTS_RECORD flagged
 * `arguments_malformed` when it is refused; its provider items sealed by
 * sealedCalls(); each result entry's `args` as what ran. No raw argument text
 * is persisted.
 * @internal
 */
export function storedAsRun(given: JsonObject): JsonObject {
  // Judged, sealed and stored as one JSON form, read once.
  const message = storedForm(given);
  if (message.type === 'assistant') {
    const rows = Array.isArray(message.tool_calls) ? message.tool_calls : [];
    const content = isObject(message.additional_content) ? message.additional_content : null;
    if (!rows.some(isObject) && content === null) return message;
    const calls = rows.map((call) => (isObject(call)
      ? { id: text(call.id), result_id: typeof call.result_id === 'string' ? call.result_id : null, arguments: call.arguments, arguments_malformed: call.arguments_malformed }
      : { id: '', result_id: null, arguments: {} }));
    const sealed = sealedCalls(calls, content);
    const next: JsonObject = { ...message };
    if (Array.isArray(message.tool_calls)) {
      next.tool_calls = rows.map((call, k) => {
        if (!isObject(call)) return call;
        if (sealed.refused.has(k)) {
          const record = unusableCallRecord(call as unknown as ToolCallRow) as unknown as JsonObject;
          return sealed.providerTools.has(k) ? { ...record, [PROVIDER_TOOL_KEY]: true } : record;
        }
        return { ...call, arguments: usableArguments(call.arguments)! };
      });
    }
    if (content !== null) next.additional_content = sealed.content;
    return next;
  }
  if (message.type === 'tool_result' && Array.isArray(message.tool_results) && message.tool_results.some((entry) => isObject(entry) && Object.hasOwn(entry, 'args'))) {
    return {
      ...message,
      tool_results: message.tool_results.map((entry) => (isObject(entry) && Object.hasOwn(entry, 'args') ? { ...entry, args: usableArguments(entry.args) ?? {} } : entry)),
    };
  }
  return message;
}

export function toolResultEntry(call: ToolCallInput, result: string): ToolResultEntry {
  return {
    tool_call_id: call.id,
    tool_name: call.name,
    // The call's arguments as a JSON object, or {} when they are not one (a
    // malformed call's recorded "]" included; G-472 F4): the representation
    // every other result path writes, and the reference's and the Python
    // port's (withoutMalformedArguments / usable_arguments(...) or {}).
    args: usableArguments(call.arguments) ?? {},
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
 * by its call id, tool name and canonical arguments, occurrence by occurrence
 * (G-403, the reference's fold), never by call id alone, and a decision by its
 * approval id; a later one replaces an earlier one in the earlier one's
 * position.
 *
 * EACH RESULT ONCE, IN ITS OWN SEGMENT (BRIEF-R14 item 5, the reference's
 * rule, pinned by thr-0017): a step's segment is every row after it up to
 * the next assistant row with tool calls, and its result rows need not be
 * consecutive. A resolution recorded after a row of another kind (a host's
 * system row) carries the step's earlier results again. A later run of the
 * segment therefore leaves out every result (same key, same occurrence) and
 * decision an earlier run of it already replayed; the first one stands where
 * it was. A run left with nothing is not replayed at all (a run that was
 * empty to begin with is replayed as before).
 *
 * This is the REPLAY view, pinned by the harness-thread-rows corpus. What a
 * decision means for running a call is read from the stored rows instead, by
 * `turnDecisions()`, where the first answer to an approval is the answer.
 */
export function threadView(rows: readonly JsonObject[]): JsonObject[] {
  const view: JsonObject[] = [];
  // The consecutive tool result rows not yet replayed, and what the current
  // segment has replayed: by result key, how many; by approval id.
  let run: ToolResultRow[] = [];
  let replayed = new Map<string, number>();
  let decided = new Set<string>();
  // The step whose segment this is, and which of its calls the segment
  // answered (round 17): each call once.
  let step: AssistantRow | null = null;
  let sent = new Set<number>();
  // Which of the step's calls an earlier result row of the segment answered
  // (round 18, A3: the readers' assignment, assignRow()).
  let answered: boolean[] = [];
  // Each decision as it STANDS (round 16, item 10; the reference's fold): a
  // decision recorded after its call's outcome is never shown.
  const standing = standingDecisions(rows);
  const flush = (): void => {
    if (run.length === 0) return;
    const merged = step === null
      ? unreplayed(run.reduce((earlier, later) => fold(earlier, later)), replayed, decided)
      : answeringRows(run, step, answered, sent, decided);
    if (merged !== null) view.push(merged);
    run = [];
  };

  for (const row of rows) {
    const normalised = normalise(row, view);

    if (normalised === null) continue;

    if (normalised.type === 'tool_result') {
      const result = normalised as ToolResultRow;
      result.tool_approval_responses = result.tool_approval_responses.flatMap((entry) => {
        const stands = standing.get(entry.approval_id);
        return stands === undefined ? [] : [{ approval_id: stands.approval_id, approved: stands.approved, reason: stands.reason }];
      });
      run.push(result);
      continue;
    }

    flush();
    if (normalised.type === 'assistant' && list(normalised.tool_calls).length > 0) {
      // A new step: a new segment.
      replayed = new Map();
      decided = new Set();
      step = normalised as AssistantRow;
      sent = new Set();
      answered = step.tool_calls.map(() => false);
    }
    view.push(normalised);
  }
  flush();

  return view;
}

/**
 * What a provider is sent (round 15): the stored rows PLACED (placedRows),
 * then folded (threadView). The runtime's replay; the reference's
 * Thread::placedRows() then its fold, pinned by the corpus `place` rows.
 *
 * @internal
 */
function replayView$(rows: readonly JsonObject[], synthesise = true): JsonObject[] {
  return threadView(placedRows(rows, synthesise));
}

/**
 * A host row withoutCopiedCalls() reads as no row (onlyACopy): never sent.
 * Applied to what is sent only (requestView), never to replayView, whose
 * rows the resolution maps back to the stored rows by assistant ordinal.
 */
function isNoRow(row: JsonObject): boolean {
  return row.type === 'assistant' && row.harness !== true && onlyACopy(row);
}

/**
 * The model steps the turn at the transcript tail has taken so far (G-409,
 * carried from 0.11.x #95), since the turn's last user row, whether the turn
 * is paused, finished or ran out of steps: each assistant row the runtime
 * recorded (one per model step) and each tool-call step another writer
 * recorded. An assistant text row a host recorded is not a model step. An
 * empty send continues that turn, so it starts from this count.
 *
 * @internal
 */
export function turnSteps(rows: readonly JsonObject[]): number {
  let steps = 0;
  for (let index = rows.length - 1; index >= 0; index -= 1) {
    const row = rows[index]!;
    if (row.type === 'user') break;
    if (row.type === 'assistant' && (row.harness === true || isToolStep(row))) steps += 1;
  }
  return steps;
}

/**
 * What the runtime SENDS a provider (G-415, carried from 0.11.x #103, #105,
 * #106 and #107): replayView(), with each assistant row a host recorded (not
 * the runtime: `harness` is not true on its reader row) stripped of provider
 * content that is not its own (withoutHostToolItems). Rows the runtime wrote
 * are sent byte for byte as stored; the stored rows never change.
 *
 * @internal
 */
function requestView$(rows: readonly JsonObject[]): JsonObject[] {
  return threadView(withoutRepeatedItemIds(withoutProviderToolCalls(placedRows(rows)).filter((row) => !isNoRow(row)).map((row) => (row.harness === true || row.type !== 'assistant' ? row : withoutHostToolItems(row)))));
}

/**
 * Whether a call on a row is flagged as a provider's own server or MCP tool
 * use: only on a row the harness wrote, only as its own key, only as true.
 */
function isProviderToolCall(row: JsonObject, call: JsonValue): boolean {
  return row.harness === true && isObject(call) && Object.hasOwn(call, PROVIDER_TOOL_KEY) && call[PROVIDER_TOOL_KEY] === true;
}

/**
 * The placed rows without any call the harness flagged as a provider's own
 * server or MCP tool use (isProviderToolCall()), nor any result answering one:
 * such a call is never sent back as a client call, and no answer is sent for
 * it. A result row left with no result is not sent, nor an assistant row left
 * with no call, no text and no provider items.
 */
function withoutProviderToolCalls(rows: readonly JsonObject[]): JsonObject[] {
  const ids = new Set<string>();
  for (const row of rows) {
    if (row.type !== 'assistant' || !Array.isArray(row.tool_calls)) continue;
    for (const call of row.tool_calls) {
      if (!isProviderToolCall(row, call)) continue;
      for (const name of [(call as JsonObject).id, (call as JsonObject).result_id]) if (typeof name === 'string' && name !== '') ids.add(name);
    }
  }
  if (ids.size === 0) return [...rows];
  const out: JsonObject[] = [];
  for (const row of rows) {
    if (row.type === 'assistant' && Array.isArray(row.tool_calls)) {
      const calls = row.tool_calls.filter((call) => !isProviderToolCall(row, call));
      if (calls.length === row.tool_calls.length) { out.push(row); continue; }
      const additional = isObject(row.additional_content) ? row.additional_content : {};
      const items = ITEM_LISTS.some((list) => Array.isArray(additional[list]) && (additional[list] as JsonValue[]).length > 0);
      if (calls.length === 0 && (typeof row.content !== 'string' || row.content === '') && !items) continue;
      out.push({ ...row, tool_calls: calls });
      continue;
    }
    if (row.type === 'tool_result' && Array.isArray(row.tool_results)) {
      const results = row.tool_results.filter((entry) => !(isObject(entry) && ((typeof entry.tool_call_id === 'string' && ids.has(entry.tool_call_id)) || (typeof entry.tool_call_result_id === 'string' && ids.has(entry.tool_call_result_id)))));
      if (results.length === row.tool_results.length) { out.push(row); continue; }
      if (results.length === 0) continue;
      out.push({ ...row, tool_results: results });
      continue;
    }
    out.push(row);
  }
  return out;
}

/**
 * G-418, replay level (round 18, r18-READY section 1 (b)), the last pass
 * over the PLACED rows, in sent order: a host assistant row whose provider
 * content carries an item id (contentItemIds()) a row the runtime wrote, or
 * an earlier host row, already carries loses output_items and
 * content_blocks (a host copy of a text row: its message item is sent
 * once); a host row then left with no call and no text is not sent. Rows
 * the runtime wrote are never changed. (An exact host copy of a CALL is
 * already gone, at the reader level: withoutCopiedCalls().)
 */
function withoutRepeatedItemIds(rows: readonly JsonObject[]): JsonObject[] {
  const seen = new Set<string>();
  for (const row of rows) if (row.harness === true && row.type === 'assistant') for (const id of providerItemIds(row)) seen.add(id);
  const out: JsonObject[] = [];
  for (const row of rows) {
    if (row.harness === true || row.type !== 'assistant') { out.push(row); continue; }
    let next = row;
    const additional = isObject(row.additional_content) ? row.additional_content : null;
    if (additional !== null && contentItemIds(additional).some((id) => seen.has(id))) {
      const { output_items: _items, content_blocks: _blocks, ...rest } = additional;
      next = { ...row, additional_content: rest };
    }
    for (const id of providerItemIds(next)) seen.add(id);
    // Nothing of its own left: no tool_calls entry at all (a non-object
    // entry counts, as the reference's ofHostRows() counts it) and no text.
    if ((!Array.isArray(next.tool_calls) || next.tool_calls.length === 0) && (typeof next.content !== 'string' || next.content === '')) continue;
    out.push(next);
  }
  return out;
}

/** Reader rows withoutCopiedCalls() left with no call: no step and no segment boundary. */
const COPY_EMPTIED = new WeakSet<JsonObject>();
/** Of those, the rows that re-carry an earlier row's approval or provider item ids: no row, text included. */
const COPY_OF_ROW = new WeakSet<JsonObject>();

/** A row's approval ids as the reference reads them: each scalar approval_id, as a string. */
function askedApprovalIds(row: JsonObject): string[] {
  const ids: string[] = [];
  if (!Array.isArray(row.tool_approval_requests)) return ids;
  for (const request of row.tool_approval_requests) {
    if (!isObject(request)) continue;
    const id = request.approval_id;
    if (typeof id === 'string') ids.push(id);
    else if (typeof id === 'number') ids.push(String(id));
    else if (typeof id === 'boolean') ids.push(id ? '1' : '');
  }
  return ids;
}

/** PHP's trim(): the characters it strips from both ends. */
function phpTrim(text: string): string {
  return text.replace(/^[ \t\n\r\0\x0B]+|[ \t\n\r\0\x0B]+$/g, '');
}


/**
 * G-418, reader level (round 18, sixth edition, G-472 F2; the reference's
 * ProviderItems::withoutCopiedCalls(), applied before EVERY reader and the
 * replay). A HOST assistant row's tool call is a COPY, and no call at all,
 * when an EARLIER row (the runtime's or a host's) carries a call with the same
 * non-empty id, tool name and canonical arguments (a JSON-string arguments
 * value decoded first), whether that earlier call is still open or was
 * answered: sent again, its id would appear twice, and a provider that
 * requires unique ids refuses every later request of the session. A reused id
 * under another tool or with other arguments is ANOTHER call (G-392). Two
 * identical calls in ONE row are both calls. A copied call is removed from the
 * row's tool_calls (the list shape stays), with every approval request that
 * names it and no kept call; a row that lost a call loses its output_items
 * and content_blocks, and a row left with no tool_calls entry at all and no
 * text is no row (COPY_EMPTIED). Rows the runtime wrote are never changed.
 *
 * @internal
 */
export function withoutCopiedCalls(rows: readonly JsonObject[]): JsonObject[] {
  // No host row holds a call with an id: nothing can be a copy, and no
  // argument is digested (a long argument list is read once, not twice).
  if (!rows.some((row) => row.harness !== true && row.type === 'assistant' && Array.isArray(row.tool_calls)
    && row.tool_calls.some((call) => isObject(call) && nonEmpty(call.id) !== null))) return [...rows];
  const carried = new Set<string>();
  // Approval ids and provider item ids earlier rows with a tool_calls list
  // carry (the reference's $askedIds / $itemIds).
  const askedIds = new Set<string>();
  const itemIds = new Set<string>();
  let changed = false;
  const out = rows.map((row) => {
    if (row.type !== 'assistant' || !Array.isArray(row.tool_calls)) return row;
    const asked = askedApprovalIds(row);
    const items = isObject(row.additional_content) ? contentItemIds(row.additional_content) : [];
    const copiesState = asked.some((id) => askedIds.has(id)) || items.some((id) => itemIds.has(id));
    for (const id of asked) askedIds.add(id);
    for (const id of items) itemIds.add(id);
    const removed: string[] = [];
    const kept: JsonValue[] = [];
    const own: string[] = [];
    for (const call of row.tool_calls) {
      const k = isObject(call) ? copyKey(call) : null;
      if (row.harness !== true && k !== null && carried.has(k)) { removed.push(text((call as JsonObject).id)); continue; }
      if (k !== null) own.push(k);
      kept.push(call);
    }
    for (const k of own) carried.add(k);
    if (removed.length === 0) return row;
    changed = true;
    const keptIds = new Set(kept.filter(isObject).map((call) => text(call.id)));
    const next: JsonObject = { ...row, tool_calls: kept };
    // No entry at all left (the reference's `$kept === []`): a non-object
    // entry the row kept is still an entry, so a row that mixed them with a
    // copy reads as an assistant row without calls, and ends the step before it.
    if (kept.length === 0) {
      COPY_EMPTIED.add(next);
      // Text too, when the row re-carries an earlier row's approval or
      // provider item ids: it is a copy of that whole row.
      if (copiesState) COPY_OF_ROW.add(next);
    }
    if (Array.isArray(row.tool_approval_requests)) {
      next.tool_approval_requests = row.tool_approval_requests.filter((request) => !isObject(request)
        || typeof request.tool_call_id !== 'string' || !removed.includes(request.tool_call_id) || keptIds.has(request.tool_call_id));
    }
    if (isObject(row.additional_content)) {
      const { output_items: _items, content_blocks: _blocks, ...rest } = row.additional_content;
      next.additional_content = rest;
    }
    return next;
  });
  return changed ? out : [...rows];
}

/**
 * The arguments part of a copy key (round 18, coordinator ruling on callKey;
 * G-472, thr-0065): a call is keyed as WHAT RAN, the object core runs it
 * with ("", "0", "null", null, [] and {} all as {}), so a host {} copy of a
 * call an earlier build stored with its raw "0" or "null" is a copy. A call
 * core refuses is keyed by a marker and its stored value, never as {} (two
 * refused calls stored with different raw text are different calls; stored
 * as "]", they are one).
 */
function argumentsKey(value: JsonValue | undefined): string {
  const usable = usableArguments(value);
  if (usable !== null) return sortedJson(usable);
  return `\u0000raw:${JSON.stringify(value)}`;
}

/** A call's identity as a copy is judged (the reference's callKey()): null for no non-empty string id. */
function copyKey(call: JsonObject): string | null {
  if (typeof call.id !== 'string' || call.id === '') return null;
  const id = call.id;
  const name = typeof call.name === 'string' ? call.name : '';
  return `${id.length}:${id}|${name.length}:${name}|${argumentsKey(call.arguments)}`;
}

/** Every provider item id an assistant row would send (r18-READY section 1): non-empty strings only. */
function providerItemIds(row: JsonObject): string[] {
  const ids: string[] = [];
  for (const call of stepCalls(row)) for (const key of ['id', 'result_id', 'reasoning_id'] as const) { const id = nonEmpty(call[key]); if (id !== null) ids.push(id); }
  if (isObject(row.additional_content)) ids.push(...contentItemIds(row.additional_content));
  return ids;
}

/** The ids of an assistant row's provider content: output_items ids (and function_call call_ids), content_blocks ids. */
function contentItemIds(additional: JsonObject): string[] {
  const ids: string[] = [];
  for (const item of list(additional.output_items)) {
    const id = nonEmpty(item.id);
    if (id !== null) ids.push(id);
    const callId = typeof item.type === 'string' && item.type.endsWith('_call') ? nonEmpty(item.call_id) : null;
    if (callId !== null) ids.push(callId);
  }
  for (const block of list(additional.content_blocks)) { const id = nonEmpty(block.id); if (id !== null) ids.push(id); }
  return ids;
}

function nonEmpty(value: JsonValue | undefined): string | null {
  return typeof value === 'string' && value !== '' ? value : null;
}

/**
 * `row` as the model is sent it (G-415). A client built on prism-ts replays an
 * assistant message's provider-native content as given: OpenAI Responses
 * `additional_content.output_items` and Anthropic
 * `additional_content.content_blocks` (from a 'fallback' block on, every
 * block). Content a host copied from another step could send a tool call with
 * no result, replace the row's own text, or send a reasoning item twice.
 *
 * So an assistant row a host recorded keeps its provider content ONLY when it
 * is that row's own: its tool items are the row's tool calls exactly (id and
 * name, as a multiset; calls by the one step rule, stepCalls()), its text is
 * the row's content, read as prism-ts reads it, its content_blocks hold no
 * 'fallback' block (prism-ts sends a different set of blocks from one on),
 * and it carries no reasoning (OpenAI reasoning items; Anthropic thinking,
 * thinking_signature, thinking_blocks, or thinking and redacted_thinking
 * blocks), which cannot be checked. Otherwise all of those keys are dropped
 * and the client maps the row from `content` and `tool_calls`. A host row's
 * tool calls are always sent without a reasoning id or summary, for the same
 * reason. Every other key is kept.
 */
function withoutHostToolItems(row: JsonObject): JsonObject {
  return withoutCallReasoning(withoutForeignContent(row));
}

/** A host row's tool calls without a reasoning id or summary (G-415); entries that are not objects are left as they are. */
function withoutCallReasoning(row: JsonObject): JsonObject {
  if (!Array.isArray(row.tool_calls)) return row;
  const carries = (call: JsonValue): boolean => isObject(call)
    && ((call.reasoning_id !== undefined && call.reasoning_id !== null) || (call.reasoning_summary !== undefined && call.reasoning_summary !== null));
  if (!row.tool_calls.some(carries)) return row;
  return { ...row, tool_calls: row.tool_calls.map((call) => (carries(call) ? { ...(call as JsonObject), reasoning_id: null, reasoning_summary: null } : call)) };
}

/** A host row without provider content that is not its own (see withoutHostToolItems). */
function withoutForeignContent(row: JsonObject): JsonObject {
  if (!isObject(row.additional_content)) return row;
  const additional = row.additional_content;
  const own = callPrints(stepCalls(row).map((call) => [text(call.id), text(call.name)]));
  const content = typeof row.content === 'string' ? row.content : '';
  const outputItems = additional.output_items;
  const contentBlocks = additional.content_blocks;
  const openaiOwn = !Array.isArray(outputItems) || (
    !outputItems.some((item) => isObject(item) && item.type === 'function_call_output')
    // Every tool-shaped item counts (round 18 ruling): each `*_call` item
    // but function_call_output, so an item no call of the row matches
    // (web_search_call, an unknown kind) fails closed.
    && callPrints(outputItems.filter(isObject).filter((item) => typeof item.type === 'string' && item.type.endsWith('_call')).map((item) => [text(item.id), text(item.name)])) === own
    && (openaiText(outputItems) === content || openaiMessageText(outputItems) === content));
  // A fallback block changes which blocks prism-ts sends (from the last one
  // on, every block; before it, no tool_use), so blocks that hold one are
  // never judged the host's own content to send.
  const anthropicOwn = !Array.isArray(contentBlocks) || (
    !contentBlocks.some((block) => isObject(block) && (block.type === 'fallback' || block.type === 'tool_result'))
    // Every `*tool_use` block counts (server_tool_use, mcp_tool_use, ...).
    && callPrints(contentBlocks.filter(isObject).filter((block) => typeof block.type === 'string' && block.type.endsWith('tool_use')).map((block) => [text(block.id), text(block.name)])) === own
    && contentBlocks.filter(isObject).filter((block) => block.type === 'text').map((block) => (typeof block.text === 'string' ? block.text : '')).join('') === content);
  // Reasoning cannot be checked against the row: a host row carrying any is
  // never sent with its provider content.
  const reasoning = REASONING_KEYS.some((key) => additional[key] !== undefined && additional[key] !== null)
    || (Array.isArray(outputItems) && outputItems.some((item) => isObject(item) && item.type === 'reasoning'))
    || (Array.isArray(contentBlocks) && contentBlocks.some((block) => isObject(block) && (block.type === 'thinking' || block.type === 'redacted_thinking')))
    // Round 18 (r18-READY section 2.1): a tool call carrying a reasoning id.
    || stepCalls(row).some((call) => call.reasoning_id !== undefined && call.reasoning_id !== null);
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

/** An OpenAI reply's text as the reference reads it (r18-READY 2.2): the output_text parts of its message items, concatenated. */
function openaiMessageText(items: readonly JsonValue[]): string {
  return items.filter(isObject).filter((item) => item.type === 'message').flatMap((item) => list(item.content))
    .filter((part) => part.type === 'output_text' && typeof part.text === 'string').map((part) => part.text as string).join('');
}

/** An OpenAI reply's text as prism-ts reads it: the first content part of the last output item. */
function openaiText(items: readonly JsonValue[]): string {
  const last = items.filter(isObject).at(-1);
  const first = Array.isArray(last?.content) ? last.content[0] : undefined;
  return isObject(first) && typeof first.text === 'string' ? first.text : '';
}

/**
 * The stored rows as the replay places them (round 15, the reference's
 * Thread::placedRows): in the order replayOrder() gives; every decision
 * entry rewritten to the decision that STANDS for its approval
 * (standingDecisions(): the one that stood when its call was resolved,
 * never one recorded after its call had an outcome, which is left out,
 * round 16); and a step's
 * request that repeats an approval id an EARLIER step asked for dropped (it
 * asks for nothing, G-408 / #92).
 *
 * @internal
 */
function placedRows$(rows: readonly JsonObject[], synthesise = true): JsonObject[] {
  const standing = standingDecisions(rows);
  const asked = new Set<string>();
  return replayOrder(rows, synthesise).map((row) => {
    if (isToolStep(row) && Array.isArray(row.tool_approval_requests)) {
      const own = row.tool_approval_requests.filter((request) => !isObject(request) || !asked.has(text(request.approval_id)));
      for (const request of stepRequests(row)) asked.add(text(request.approval_id));
      return own.length === row.tool_approval_requests.length ? row : { ...row, tool_approval_requests: own };
    }
    if (row.type === 'tool_result' && Array.isArray(row.tool_approval_responses)) {
      // A decision that never stood (recorded once its call had an outcome)
      // is never shown (round 16, item 10).
      const answers = row.tool_approval_responses.flatMap((answer): JsonValue[] => (!isObject(answer) ? [answer] : standing.has(text(answer.approval_id)) ? [standing.get(text(answer.approval_id))!] : []));
      return { ...row, tool_approval_responses: answers as JsonValue[] };
    }
    if (row.type === 'tool_approval_response') {
      const stands = standing.get(text(row.approval_id));
      return stands === undefined ? row : { ...row, approved: stands.approved, reason: stands.reason };
    }
    return row;
  });
}

/**
 * The rows in the order the replay shows them (G-387 rounds 15 to 17, the
 * reference's Thread::placedRows):
 *
 * - EACH STEP IS ANSWERED DIRECTLY AFTER ITSELF (round 17): every
 *   tool_result row that belongs to it (its honoured mark names it,
 *   markedOwner(), or its segment holds it) is replayed right after the
 *   step, oldest first, PAST any user, assistant text, system or other row
 *   written in between (a person, a host or the tool itself writing while
 *   its call ran); those rows follow its results, in their stored order. So
 *   every request answers every call of every step it carries in that
 *   step's own result run, as every provider requires;
 * - a harness STARTED row is never replayed;
 * - a started call with no result its step owns gets ONE result,
 *   INTERRUPTED_RESULT, and a step that is no longer paused answers each
 *   call with no outcome (replaced or interrupted), after the step's own
 *   results.
 */
function replayOrder(rows: readonly JsonObject[], synthesise = true): readonly JsonObject[] {
  const paused = pausedStepIndex(rows);
  // What each step's replay is given (round 15): its started calls with no
  // result read INTERRUPTED; a step that is NOT the paused one, a requested
  // call of which has no outcome (a thread an older version wrote, item 9),
  // reads REPLACED; and ANY other call of such a step with no stored result
  // reads INTERRUPTED (round 16, item 3: an ungated call whose result never
  // landed), so a provider request answers every call. One row per step, in
  // call order.
  const synthesised = new Map<number, JsonObject>();
  for (const [index, row] of rows.entries()) {
    if (!synthesise || !isToolStep(row)) continue;
    const requests = ownRequests(rows, index);
    const answers = stepAnswers(rows, index);
    if (!answers.includes(null) && !answers.includes('started')) continue;
    const calls = stepCalls(row);
    const requested = pairStepApprovals(calls, requests, (_call, position) => answers[position] === null).approvalIds;
    // The paused step's calls with no started row and no result get nothing:
    // a resume answers them (or they are a host's own client-run calls).
    const entries = answers.flatMap((answer, position) => {
      const result = answer === 'started' ? INTERRUPTED_RESULT
        : answer !== null || index === paused ? null
          : requested[position] !== undefined ? SUPERSEDED_RESULT : INTERRUPTED_RESULT;
      if (result === null) return [];
      const call = calls[position]!;
      return [{
        tool_call_id: text(call.id),
        tool_name: text(call.name),
        args: usableArguments(call.arguments) ?? {},
        result,
        tool_call_result_id: nullableText(call.result_id),
        artifacts: [],
      }];
    });
    if (entries.length > 0) synthesised.set(index, toolResultRow(entries) as unknown as JsonObject);
  }
  // Each step's result rows, in stored order (round 17): every row that
  // answers it, wherever it was stored.
  const answersOf = rowIndex(rows).answers;
  const owned = new Map<number, JsonObject[]>();
  for (const [index, row] of rows.entries()) {
    const owner = answersOf[index];
    if (owner === null || owner === undefined || (row.harness === true && isStartedRow(row))) continue;
    owned.set(owner, [...(owned.get(owner) ?? []), row]);
  }
  const out: JsonObject[] = [];
  for (const [index, row] of rows.entries()) {
    if (row.harness === true && isStartedRow(row)) continue;
    // A result row is replayed with the step it answers, never where it sits.
    if (answersOf[index] !== null && answersOf[index] !== undefined) continue;
    out.push(row);
    if (!isToolStep(row)) continue;
    // Directly after the step: its results, then what is synthesised for
    // its calls with none; every other row follows, in stored order.
    out.push(...(owned.get(index) ?? []));
    const extra = synthesised.get(index);
    if (extra !== undefined) out.push(extra);
  }

  return out;
}

/**
 * One run of consecutive result rows of a step's segment, as it is SENT
 * (G-387 rounds 17 and 18): ONE row holding, for each call, the FIRST result
 * that answers it, with THAT call's ids (its id and its result id, so a
 * result stored without the provider's call id is never sent with a null
 * one), and the decisions the segment has not shown yet.
 *
 * Which call a result answers is the READERS' assignment (round 18, A3;
 * assignRow(), the reference's CallPairing::answered()), row by row in
 * stored order, carried across the segment's rows: a result whose call an
 * earlier row already answered (a later same-key result, decision 7), or
 * that answers no call of its step (a result naming a call the step does
 * not have), is never sent; it stays stored, and is no other step's outcome.
 * A run that held results and is left with none, and no decision, is not
 * sent; a run that held none is sent as folded.
 */
function answeringRows(run: readonly ToolResultRow[], step: AssistantRow, answered: boolean[], sent: Set<number>, decided: Set<string>): ToolResultRow | null {
  const calls = step.tool_calls as unknown as JsonObject[];
  // The canonical key of each call's arguments AS STORED (argumentsKey(): the
  // readers' key), not of the replayed form, which reads unreadable
  // arguments as {}: one canonicaliser for the readers and what is sent.
  const args = STORED_ARGUMENT_KEYS.get(step) ?? step.tool_calls.map((call) => argumentsKey(call.arguments as JsonValue));
  const results: ToolResultEntry[] = [];
  const decisions = new Map<string, ApprovalDecisionEntry>();
  let held = false;
  for (const row of run) {
    if (row.tool_results.length > 0) held = true;
    const positions = assignRow(calls, args, row.tool_results as unknown as JsonObject[], answered);
    row.tool_results.forEach((entry, index) => {
      const at = positions[index]!;
      if (at === -1) return;
      answered[at] = true;
      if (sent.has(at)) return;
      sent.add(at);
      const call = step.tool_calls[at]!;
      // Sent with the call's ids AND its tool name (round 18, A11): a result
      // the id-only last resort paired is that call's, for the readers and
      // for a provider that pairs by name.
      results.push(entry.tool_call_id === call.id && entry.tool_call_result_id === call.result_id && entry.tool_name === call.name ? entry
        : { ...entry, tool_call_id: call.id, tool_name: call.name, tool_call_result_id: call.result_id });
    });
    for (const entry of row.tool_approval_responses) {
      if (decided.has(entry.approval_id)) continue;
      decisions.set(entry.approval_id, entry);
    }
  }
  for (const id of decisions.keys()) decided.add(id);
  if (held && results.length === 0 && decisions.size === 0) return null;

  return toolResultRow(results, [...decisions.values()]);
}

/**
 * A later row's result is matched to the SAME result (resultKey), occurrence
 * by occurrence: the k-th with a key in the later row meets the k-th with that
 * key so far, and the earlier one stands (decision 7); any other is added
 * after (TS 0.11.x #83).
 */
function fold(earlier: ToolResultRow, later: ToolResultRow): ToolResultRow {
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
    // DECISION 7 (round 17, the reference's fold): of two results with one
    // key the FIRST stands, in its position (the one every outcome reader
    // counts); a later same-key result is left out of what is sent.
    if (at === -1) { results.push(entry); keys.push(key); }
  }
  const decisions = new Map<string, ApprovalDecisionEntry>();
  for (const entry of [...earlier.tool_approval_responses, ...later.tool_approval_responses]) decisions.set(entry.approval_id, entry);

  return toolResultRow(results, [...decisions.values()]);
}

/**
 * `row` without what its segment already replayed, or null when that leaves
 * nothing of a row that held something. Records what it replays now.
 */
function unreplayed(row: ToolResultRow, replayed: Map<string, number>, decided: Set<string>): ToolResultRow | null {
  if (row.tool_results.length === 0 && row.tool_approval_responses.length === 0) return row;
  const seen = new Map<string, number>();
  const results: ToolResultEntry[] = [];
  for (const entry of row.tool_results) {
    const key = resultKey(entry);
    seen.set(key, (seen.get(key) ?? 0) + 1);
    if (seen.get(key)! > (replayed.get(key) ?? 0)) results.push(entry);
  }
  for (const [key, count] of seen) replayed.set(key, Math.max(replayed.get(key) ?? 0, count));
  const decisions: ApprovalDecisionEntry[] = [];
  for (const entry of row.tool_approval_responses) {
    if (decided.has(entry.approval_id)) continue;
    decided.add(entry.approval_id);
    decisions.push(entry);
  }
  if (results.length === row.tool_results.length && decisions.length === row.tool_approval_responses.length) return row;

  return results.length === 0 && decisions.length === 0 ? null : toolResultRow(results, decisions);
}

/**
 * Which result an entry is, for folding (G-403, as the reference and TS
 * 0.11.x fold): its call id and tool name, each length-prefixed, and its
 * arguments as canonical JSON. Two calls that share an id but not their tool
 * or their arguments are two results.
 */
function resultKey(entry: ToolResultEntry): string {
  const known = KEYS.get(entry);
  if (known !== undefined) return known;
  const key = `${entry.tool_call_id.length}:${entry.tool_call_id}${entry.tool_name.length}:${entry.tool_name}${sortedJson(entry.args)}`;
  KEYS.set(entry, key);

  return key;
}

/** Each entry's key, computed once: arguments can be large, and a fold asks more than once. */
const KEYS = new WeakMap<ToolResultEntry, string>();

/**
 * JSON with every object's keys in sorted order (UTF-16 code units, as
 * canonical JSON sorts them), by the engine's own serialiser: the same
 * equality as canonical JSON for stored arguments, in one pass and without
 * an intermediate string per element (a call's arguments may be very large).
 */
function sortedJson(value: unknown): string {
  return JSON.stringify(value, (_key, item: unknown) => (typeof item === 'object' && item !== null && !Array.isArray(item)
    ? Object.fromEntries(Object.keys(item).sort().map((key) => [key, (item as Record<string, unknown>)[key]]))
    : item)) ?? 'null';
}

/**
 * Whether a stored row is a TOOL-CALL STEP (G-408, the reference's rule and
 * TS 0.11.x #92's): an assistant row whose `tool_calls` is a JSON ARRAY
 * holding AT LEAST ONE OBJECT; its calls are exactly those objects, in order
 * (stepCalls). Anything else (a JSON string, a number, null, a JSON object,
 * an array of strings, an array of JSON-string calls) is not a step for ANY
 * reader: not the paused step's calls, not a request row, not a mark's
 * target, and it replays as an assistant text row with no tool calls. The
 * ONE rule every reader takes the calls and the requests by.
 *
 * @internal
 */
export function isToolStep(row: JsonObject | undefined): boolean {
  return row?.type === 'assistant' && list(row.tool_calls).length > 0;
}

/** The calls of a tool-call step (isToolStep): its object calls, in order; none for any other row. @internal */
export function stepCalls(row: JsonObject | undefined): JsonObject[] {
  return isToolStep(row) ? list(row!.tool_calls) : [];
}

/** The approval requests of a tool-call step (isToolStep); none for any other row. @internal */
export function stepRequests(row: JsonObject | undefined): JsonObject[] {
  return isToolStep(row) ? list(row!.tool_approval_requests) : [];
}

/**
 * The approval ids an EARLIER tool-call step than `index` asked for: an
 * approval belongs ONLY to the step that first asked for it (G-408, TS
 * 0.11.x #92), so a later row repeating its id (a copy a host recorded,
 * keeping the old request beside a new call) asks for nothing.
 *
 * @internal
 */
function askedBefore$(rows: readonly JsonObject[], index: number): Set<string> {
  const asked = new Set<string>();
  for (const [id, step] of rowIndex(rows).firstAsker) if (step < index) asked.add(id);
  return asked;
}

/**
 * The approval requests the tool-call step at `index` OWNS: its own
 * requests (stepRequests) less any an earlier step already asked for
 * (askedBefore). Every reader of a step's requests takes them from here.
 *
 * @internal
 */
function ownRequests$(rows: readonly JsonObject[], index: number): JsonObject[] {
  const requests = stepRequests(rows[index]);
  if (requests.length === 0) return requests;
  const first = rowIndex(rows).firstAsker;
  return requests.filter((request) => typeof request.approval_id !== 'string' || (first.get(request.approval_id) ?? index) >= index);
}

/**
 * The key of the mark on every tool_result row the runtime writes that
 * carries tool results, and on its started rows (G-387 round 15, the
 * reference's shape): `{position}`, the 1-based thread position of the step
 * those results answer, the LAST key of the row. Such a row answers that step
 * wherever it lands (a tool-call step another writer records while a call
 * runs never takes the call's result). Honoured only on a row the harness
 * wrote (the reader view carries `harness: true` for it, see readerRows) and
 * only when it names an EARLIER tool-call step holding a call with the same
 * id and tool name as every result in the row; otherwise the row is its
 * segment's, which fails closed. Never replayed.
 *
 * @internal
 */
export const ANSWERS_STEP_KEY = 'harness_answers_step';

/**
 * The key of a STARTED row (G-387 round 15, option (i)): written by the
 * resolver under the private in-run token immediately BEFORE it runs one
 * approved call, in the call's own segment:
 * `{"type":"tool_result","tool_results":[],"tool_approval_responses":[],
 * "harness_started":{"tool_call_id","tool_name","approval_id"},
 * "harness_answers_step":{"position"}}`. A call with a started row and no
 * result is ANSWERED IN PROGRESS: a superseding write gives it no replaced
 * denial, it is not pending, and it never runs again. One that never gets a
 * result reads INTERRUPTED_RESULT. No TTL. Never replayed.
 *
 * @internal
 */
export const STARTED_KEY = 'harness_started';

/**
 * The outcome of an approved call whose start the decision that stands
 * refused: a denial recorded while it had no outcome (G-401, denial wins).
 * The reference's Thread::START_DENIED text (round 17).
 * @internal
 */
export const START_DENIED_RESULT = 'Not run: this call was denied before it started.';

/**
 * The outcome of an UNGATED call whose started row could not be written
 * (round 17, TS run20 F3b): the batch never ran, so the call did not run.
 * TS only: the reference runs such calls inside its model step.
 * @internal
 */
export const UNSTARTED_RESULT = 'Not run: the harness could not record that this call was starting.';

/**
 * The calls of the paused step (pausedStepIndex) that need nobody's
 * approval and have NO outcome: no result, no started row, no request of
 * their own (round 17). A step a host recorded can hold such a call; one
 * whose started row could not be written too. By position.
 *
 * @internal
 */
function unansweredUngatedCalls$(rows: readonly JsonObject[], needsApproval: (name: string) => boolean): number[] {
  const step = pausedStepIndex(rows);
  if (step === null || !isToolStep(rows[step])) return [];
  const answers = stepAnswers(rows, step);
  if (!answers.includes(null)) return [];
  const calls = stepCalls(rows[step]);
  const requested = pairStepApprovals(calls, ownRequests(rows, step), (_call, position) => answers[position] === null).approvalIds;
  return calls.flatMap((call, position) => (answers[position] === null && requested[position] === undefined && !needsApproval(text(call.name)) ? [position] : []));
}

/** The interrupted answer for a stored call (the replay's, as stored). @internal */
/**
 * The key on a step's row naming its calls whose tool no source supplied when
 * the step parked (G-493; the reference's Thread::UNSUPPLIED_AT_PARK): each
 * by IDENTITY, `{ tool_call_id, approval_id? }` (the approval its request
 * asks, when it has one), never by position, since a reader's view of the
 * step drops a host's copied calls and a position would shift onto another
 * call. Written only by Thread.record(), with the park row, from the
 * harness's own reading of the offer, never from anything the writer passed:
 * a call it names never runs, whatever is decided or registered later. A step
 * stored without it (an earlier build) is read as E2 reads it, by the offer
 * at the resume. @internal
 */
export const UNSUPPLIED_AT_PARK_KEY = 'harness_unsupplied';

/**
 * A park the runtime wrote carries a fresh random mark under this key, and
 * the parking run's durable record carries the same one (the reference's
 * Thread::PARK_MARK). A step stored with UNSUPPLIED_AT_PARK_KEY but no mark
 * was written by this build or later and lost it: it is never read as
 * legacy. Written only by Thread.record(), into the runtime's own park row;
 * a host's row never carries it. @internal
 */
export const PARK_MARK_KEY = 'harness_park_mark';

/**
 * The digest of a step's offer record: its UNSUPPLIED_AT_PARK_KEY and
 * harness_tool_names values, each null when absent, as the JSON array
 * `[unsupplied, tool_names]` with every object's keys sorted by byte order,
 * no whitespace, slashes and non-ASCII unescaped; SHA-256, lowercase hex. The
 * same in every port (the reference's Thread::offerDigest). Kept in the
 * parking run's record beside the mark, so a stored step whose offer was
 * edited after it parked is refused. @internal
 */
export function offerDigest(message: JsonObject): string {
  const unsupplied = Object.hasOwn(message, UNSUPPLIED_AT_PARK_KEY) ? message[UNSUPPLIED_AT_PARK_KEY]! : null;
  const names = Object.hasOwn(message, 'harness_tool_names') ? message.harness_tool_names! : null;
  const json = offerJson([unsupplied, names]);
  // A record that cannot be encoded matches no recorded digest (the
  // reference's json_encode failure).
  return json === null ? '' : createHash('sha256').update(json).digest('hex');
}

/**
 * JSON as the reference encodes it for the offer digest: every object's keys
 * sorted by UTF-8 byte order, list order kept, an empty object as `[]` (a
 * decoded PHP array), slashes and non-ASCII unescaped but U+2028 and U+2029
 * escaped; null when a string is not valid Unicode (a lone surrogate).
 */
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

function offerJson(value: JsonValue): string | null {
  if (Array.isArray(value)) {
    const items = value.map(offerJson);
    return items.includes(null) ? null : `[${items.join(',')}]`;
  }
  if (value !== null && typeof value === 'object') {
    const keys = Object.keys(value).sort((a, b) => Buffer.compare(Buffer.from(a, 'utf8'), Buffer.from(b, 'utf8')));
    if (keys.length === 0) return '[]';
    const parts: string[] = [];
    for (const key of keys) {
      const name = offerJson(key);
      const item = offerJson(value[key]!);
      if (name === null || item === null) return null;
      parts.push(`${name}:${item}`);
    }
    return `{${parts.join(',')}}`;
  }
  if (typeof value === 'string') {
    if (LONE_SURROGATE.test(value)) return null;
    return JSON.stringify(value).replaceAll('\u2028', '\\u2028').replaceAll('\u2029', '\\u2029');
  }
  return JSON.stringify(value);
}

/**
 * Whether a call of `row` (its id, and the approval it is paired with when it
 * has one) had no tool supplied when the step parked (G-493): never for a
 * row stored without the flag; named by the flag (by call id, and by approval
 * id when both sides carry one); and always for a flag that is not a list of
 * such names (fail closed). @internal
 */
export function unsuppliedAtPark(row: JsonObject | undefined): (callId: string, approvalId?: string) => boolean {
  if (row === undefined || !Object.hasOwn(row, UNSUPPLIED_AT_PARK_KEY)) return () => false;
  const flag = row[UNSUPPLIED_AT_PARK_KEY];
  const named = (entry: JsonValue): entry is JsonObject => isObject(entry) && typeof entry.tool_call_id === 'string'
    && (!Object.hasOwn(entry, 'approval_id') || typeof entry.approval_id === 'string');
  if (!Array.isArray(flag) || !flag.every(named)) return () => true;
  const names = flag as JsonObject[];
  return (callId, approvalId) => names.some((entry) => entry.tool_call_id === callId
    && (typeof entry.approval_id !== 'string' || approvalId === undefined || entry.approval_id === approvalId));
}

/**
 * The flag a parking step stores (G-493): each call whose tool `served` does
 * not hold, by its id and the approval its request asks (paired as the
 * readers pair them: the first request naming its id no earlier call took).
 * @internal
 */
export function unsuppliedNames(message: JsonObject, served: ReadonlySet<string>): JsonObject[] {
  const calls = Array.isArray(message.tool_calls) ? message.tool_calls : [];
  const requests = (Array.isArray(message.tool_approval_requests) ? message.tool_approval_requests : []).filter(isObject);
  const taken = new Set<number>();
  const out: JsonObject[] = [];
  for (const call of calls) {
    // An entry that is not an object is no call: nothing runs for it, so it is never named.
    if (!isObject(call)) continue;
    const id = text(call.id);
    const at = requests.findIndex((request, index) => !taken.has(index) && text(request.tool_call_id) === id);
    if (at !== -1) taken.add(at);
    if (typeof call.name === 'string' && call.name !== '' && served.has(call.name)) continue;
    const approval = at === -1 ? undefined : requests[at]!.approval_id;
    out.push(typeof approval === 'string' ? { tool_call_id: id, approval_id: approval } : { tool_call_id: id });
  }
  return out;
}

/** The answer to a paused call whose tool is not offered (G-472 E2, G-493). @internal */
export function notOfferedEntry(call: JsonObject): ToolResultEntry {
  return { ...interruptedEntry(call), result: NOT_OFFERED_RESULT };
}

export function interruptedEntry(call: JsonObject): ToolResultEntry {
  return {
    tool_call_id: text(call.id),
    tool_name: text(call.name),
    args: usableArguments(call.arguments) ?? {},
    result: INTERRUPTED_RESULT,
    tool_call_result_id: nullableText(call.result_id),
    artifacts: [],
  };
}

/** The outcome of a started call that never got a result (no final period; the reference's text). @internal */
export const INTERRUPTED_RESULT = 'Tool call was interrupted, it may have run';

/**
 * The started row for `call` of the step at `position`, run under
 * `approvalId` (STARTED_KEY); null for a call that needs nobody's approval
 * (round 16: an UNGATED call gets its started row too, before its batch
 * runs, so a result that never lands reads interrupted, never "not run").
 * @internal
 */
export function startedRow(call: { id: string; name: string }, approvalId: string | null, position: number): JsonObject {
  return {
    type: 'tool_result',
    tool_results: [],
    tool_approval_responses: [],
    [STARTED_KEY]: { tool_call_id: call.id, tool_name: call.name, approval_id: approvalId },
    [ANSWERS_STEP_KEY]: { position },
  };
}

/** `row` marked as answering the step at `position` (ANSWERS_STEP_KEY), the mark its last key. @internal */
export function answeringStep<T extends JsonObject | ToolResultRow>(row: T, position: number): T {
  const { [ANSWERS_STEP_KEY]: _old, ...rest } = row as JsonObject;

  return { ...rest, [ANSWERS_STEP_KEY]: { position } } as unknown as T;
}

/** Whether `row` is a started row (by its shape alone; markedOwner decides whether it is honoured). @internal */
export function isStartedRow(row: JsonObject): boolean {
  const mark = row[STARTED_KEY];

  return row.type === 'tool_result' && isObject(mark) && typeof mark.tool_call_id === 'string' && typeof mark.tool_name === 'string';
}

/**
 * The index in `rows` of the step a harness row's honoured mark names, or
 * undefined (no mark, a host row, or a mark that fails validation: then the
 * row is its segment's). `rows` is the whole thread in order, so the row at
 * index i is at thread position i + 1 (Thread assigns positions so).
 *
 * @internal
 */
/** markedOwner() of every row, in one pass (for a caller that reads it row by row). @internal */
function markedOwners$(rows: readonly JsonObject[]): readonly (number | undefined)[] {
  return rowIndex(rows).owners;
}

function markedOwner$(rows: readonly JsonObject[], index: number): number | undefined {
  return rowIndex(rows).owners[index];
}

/** markedOwner(), computed (rowIndex() keeps it). */
function ownerOf(rows: readonly JsonObject[], row: JsonObject, index: number): number | undefined {
  if (row.type !== 'tool_result' || row.harness !== true) return undefined;
  const mark = row[ANSWERS_STEP_KEY];
  if (!isObject(mark) || typeof mark.position !== 'number' || !Number.isSafeInteger(mark.position)) return undefined;
  const step = mark.position - 1;
  if (step < 0 || step >= index || !isToolStep(rows[step])) return undefined;
  const calls = stepCalls(rows[step]);
  const named = isStartedRow(row) ? [row[STARTED_KEY] as JsonObject] : list(row.tool_results);
  const known = (entry: JsonObject): boolean => calls.some((call) => text(call.id) === text(entry.tool_call_id) && text(call.name) === text(entry.tool_name));

  return named.every(known) ? step : undefined;
}

/**
 * What each call of the tool-call step at `index` has (G-387 round 15):
 * `result` (a result its step owns), `started` (a started row its step owns
 * and no result: answered in progress, or interrupted once no run is
 * resolving it), or null (open). A row's owner is the step its honoured
 * mark names (markedOwner); any other row is the segment's that holds it:
 * the rows after the step up to the next assistant row (G-399). A row owned
 * by another step counts for nothing where it sits. Results pair BY
 * POSITION (round 13), never by tool call id: each result with the FIRST
 * call without an outcome that has its id, its tool name and its arguments;
 * then its id and name; then its id (a started call last: it is still open
 * to its own result).
 *
 * @internal
 */
function stepAnswers$(rows: readonly JsonObject[], index: number): Answer[] {
  const known = rowIndex(rows).steps.get(index);
  return known === undefined ? stepCalls(rows[index]).map(() => null) : [...known.has];
}

type Answer = 'result' | 'started' | null;

/** One tool-call step's answers as the index's pass reads them, row by row (stepAnswers' rule). */
class StepAnswers {
  readonly calls: JsonObject[];
  readonly has: Answer[];
  readonly #args: string[];

  constructor(row: JsonObject) {
    this.calls = stepCalls(row);
    this.has = this.calls.map(() => null);
    this.#args = this.calls.map((call) => argumentsKey(call.arguments));
  }

  /** Apply one row the step owns; `honoured`: its mark named this step. */
  feed(row: JsonObject, honoured: boolean): void {
    const { calls, has } = this;
    if (honoured && isStartedRow(row)) {
      const started = row[STARTED_KEY] as JsonObject;
      const call = calls.findIndex((candidate, position) => has[position] === null && text(candidate.id) === text(started.tool_call_id) && text(candidate.name) === text(started.tool_name));
      if (call !== -1) has[call] = 'started';
      return;
    }
    const entries = Array.isArray(row.tool_results) ? list(row.tool_results)
      : Object.hasOwn(row, 'tool_call_id') ? [{ tool_call_id: row.tool_call_id ?? null, tool_name: row.name ?? null }] : [];
    // ONE ASSIGNMENT (round 18, A3; the reference's CallPairing::answered()):
    // the same rule the replay sends by (assignRow()). A result that answers
    // a call an earlier row already answered is a repeat: no new outcome.
    const answered = has.map((answer) => answer === 'result');
    for (const position of assignRow(calls, this.#args, entries, answered)) {
      if (position !== -1) has[position] = 'result';
    }
  }
}

/**
 * The call each result of ONE result row answers (G-387 round 18, A3 and
 * ruling 6: ONE assignment for the readers and for what is sent; the
 * reference's CallPairing::assignRow()), in PASSES over the whole row,
 * strictest first. Pass 1 (args), for each result that carries an
 * arguments map, in row order: the first call with its id, tool name and
 * arguments among the calls no EARLIER row answered and this row has not
 * taken, else the first such call this row has not taken (a call an earlier
 * row answered: a repeated result). Pass 2 (tool), for each result still
 * unassigned, in row order: the same search by id and tool name. Pass 3
 * (id): the same search by id. So a result's exact call is never taken first
 * by another result's looser match. -1: no pass assigns it (no call).
 *
 * `args`: each call's arguments as compared (JSON of its usable
 * arguments); `answered`: which calls an earlier row answered.
 *
 * @internal
 */
export function assignRow(calls: readonly JsonObject[], args: readonly string[], entries: readonly JsonObject[], answered: readonly boolean[]): number[] {
  const taken = new Set<number>();
  const assigned = entries.map(() => -1);
  const pass = (test: (entry: JsonObject, call: JsonObject, position: number) => boolean, applies: (entry: JsonObject) => boolean = () => true): void => {
    entries.forEach((entry, index) => {
      if (assigned[index] !== -1 || !applies(entry)) return;
      const find = (open: boolean): number => calls.findIndex((call, position) => !taken.has(position)
        && (!open || !answered[position]) && text(call.id) === text(entry.tool_call_id) && test(entry, call, position));
      let at = find(true);
      if (at === -1) at = find(false);
      if (at !== -1) { taken.add(at); assigned[index] = at; }
    });
  };
  pass((entry, call, position) => text(call.name) === text(entry.tool_name) && args[position] === resultArgumentsKey(entry), (entry) => resultArgumentsKey(entry) !== null);
  pass((entry, call) => text(call.name) === text(entry.tool_name));
  pass(() => true);
  return assigned;
}

/**
 * Everything the readers need from one stored thread, read in ONE pass
 * (BRIEF-R16 item 7): no reader walks the thread once per step, per
 * approval or per row. Kept per rows array (rowIndex), so every reader of
 * one read of the thread shares it.
 */
interface RowIndex {
  /** markedOwner() of each row. */
  owners: (number | undefined)[];
  /**
   * The step each tool_result row ANSWERS (round 17): the one its honoured
   * mark names, else the step whose segment holds it (stepAnswers' rule);
   * null for any other row, a row before every step, and a 0.11.x
   * replaced-step answer (it names an earlier step and is never replayed).
   */
  answers: (number | null)[];
  /** The tool-call step that FIRST asked for each approval id (G-408): askedBefore()'s rule. */
  firstAsker: Map<string, number>;
  /** Each tool-call step's answers (stepAnswers()). */
  steps: Map<number, StepAnswers>;
  /** The approvals each harness mark names within its own request's turn (markedApprovals()). */
  marked: Map<string, Set<string>>;
  /**
   * The decision that STANDS for each approval (round 16, BRIEF-R16 items 1
   * and 10) and the row it was recorded in: the first decision recorded
   * while its call had NO outcome (no started row, no result), except that
   * a later denial recorded while it still had none revokes an approval
   * (prevails(), G-401). A decision recorded once its call has an outcome is
   * never the answer, whoever wrote it.
   */
  standing: Map<string, { entry: ApprovalDecisionEntry; at: number }>;
}

/**
 * The indexes built during ONE top-level reader call (round 17, Py run21
 * I1): every exported reader runs inside reading(), and the cache is dropped
 * when the outermost one returns. Inside one call every reader of a rows
 * array shares one pass; across calls nothing is kept, so a caller that
 * edits its array between two calls (even in place, at the same length)
 * is never answered from a stale index.
 *
 * THE READERS MUST STAY SYNCHRONOUS (round 18, A12). The cache is module
 * state scoped by a depth counter, not by an async context: a reader that
 * awaited inside reading() would let another caller's reader run in the gap,
 * share (or drop) this call's indexes, and answer from an index built for a
 * rows array that one of them has since edited. Make a reader async only
 * after moving this cache to an AsyncLocalStorage scope.
 */
let INDEXES = new WeakMap<readonly JsonObject[], RowIndex>();
let DEPTH = 0;

/** Run `body` as (part of) one reader call: the index cache lives until the outermost call returns. */
function reading<R>(body: () => R): R {
  DEPTH += 1;
  try {
    return body();
  } finally {
    DEPTH -= 1;
    if (DEPTH === 0) INDEXES = new WeakMap();
  }
}

/** The one-pass index of `rows` (RowIndex), built once per rows array per reader call. */
function rowIndex(rows: readonly JsonObject[]): RowIndex {
  const known = INDEXES.get(rows);
  if (known !== undefined) return known;
  const index = buildIndex(rows);
  if (DEPTH > 0) INDEXES.set(rows, index);
  return index;
}

function buildIndex(rows: readonly JsonObject[]): RowIndex {
  const owners: (number | undefined)[] = [];
  const answers: (number | null)[] = [];
  const firstAsker = new Map<string, number>();
  // The requests markedApprovals() reads: the first assistant row asking with a call id.
  const markAsker = new Map<string, number>();
  const steps = new Map<number, StepAnswers>();
  const marked = new Map<string, Set<string>>([[ENDED_BY_START_KEY, new Set()], [SUPERSEDED_KEY, new Set()]]);
  const standing = new Map<string, { entry: ApprovalDecisionEntry; at: number }>();
  // Each step's own requests (firstAsker's), to pair a decision with its call.
  const ownOf = new Map<number, JsonObject[]>();
  let segment: number | null = null;
  let lastAssistant = -1;

  // Each step's pairing of its requests with its calls, fixed at the first
  // decision its rows carry: a request prefers a call that had no result
  // before that decision (the resolver's and the replay's pairing).
  const pairing = new Map<number, (string | undefined)[]>();
  // `row` holds this decision; `target` the step the row belongs to (its
  // segment's, or the one its honoured mark names).
  const decide = (answer: JsonObject, at: number, target: number | null): void => {
    const entry = decision(answer);
    const step = firstAsker.get(entry.approval_id);
    if (step !== undefined) {
      // Only the rows of the approval's OWN step decide it.
      if (target !== step) return;
      const state = steps.get(step)!;
      if (!pairing.has(step)) {
        // PREFERS such a call; a request no such call takes pairs as stored.
        const requests = ownOf.get(step) ?? [];
        const preferred = pairStepApprovals(state.calls, requests, (_call, position) => state.has[position] === null).approvalIds;
        const anyCall = pairStepApprovals(state.calls, requests).approvalIds;
        for (const id of anyCall) if (id !== undefined && !preferred.includes(id) && preferred[anyCall.indexOf(id)] === undefined) preferred[anyCall.indexOf(id)] = id;
        pairing.set(step, preferred);
      }
      // Counted only while the call its request was issued for has no
      // outcome (no result, no started row) in the rows before this one; an
      // approval that pairs with no call of its step counts always.
      const position = pairing.get(step)!.indexOf(entry.approval_id);
      if (position !== -1 && state.has[position] !== null) return;
    }
    if (prevails(standing.get(entry.approval_id)?.entry, entry.approved)) standing.set(entry.approval_id, { entry, at });
  };

  for (const [at, row] of rows.entries()) {
    const owner = ownerOf(rows, row, at);
    owners.push(owner);
    answers.push(row.type === 'tool_result' && !isReplacedStepRow(row) ? owner ?? segment : null);
    if (row.type === 'assistant') {
      lastAssistant = at;
      // A host step whose every call was an exact copy (G-418) is no step,
      // and no boundary either: its results belong to the step before it
      // (r18-READY section 1 (a); the reference's owners()).
      if (!isToolStep(row)) { if (!COPY_EMPTIED.has(row)) segment = null; continue; }
      segment = at;
      steps.set(at, new StepAnswers(row));
      const own: JsonObject[] = [];
      for (const request of stepRequests(row)) {
        const id = request.approval_id;
        if (typeof id !== 'string') { own.push(request); continue; }
        if (!firstAsker.has(id)) firstAsker.set(id, at);
        if (firstAsker.get(id) === at) own.push(request);
        if (typeof request.tool_call_id === 'string' && !markAsker.has(id)) markAsker.set(id, at);
      }
      ownOf.set(at, own);
      continue;
    }
    if (row.type === 'tool_approval_response') { decide(row, at, segment); continue; }
    if (row.type !== 'tool_result') continue;
    // The row's decisions first, against what the calls had BEFORE it.
    for (const answer of list(row.tool_approval_responses)) decide(answer, at, owner ?? segment);
    for (const [key, set] of marked) {
      const mark = row[key];
      if (!isObject(mark) || !Array.isArray(mark.approval_ids)) continue;
      for (const id of mark.approval_ids) if (typeof id === 'string' && markAsker.get(id) === lastAssistant) set.add(id);
    }
    // A 0.11.x replaced-step answer is an EARLIER step's (it names that
    // step's position): never this step's results.
    if (isReplacedStepRow(row)) continue;
    const target = owner ?? segment;
    if (target !== null) steps.get(target)?.feed(row, owner !== undefined);
  }

  return { owners, answers, firstAsker, steps, marked, standing };
}

/**
 * THE step a decision applies to (G-397): the index of the assistant row the
 * run paused at the transcript tail, or null when a user row comes after the
 * last assistant row (a new turn ended every approval). The ONE selector:
 * the repeated-id guard, the resolver, the decision checks and the plan
 * readers all take the step from here, so a row recorded after the park (an
 * assistant row, a user row, a system or tool row) can never make one of
 * them read a different step from another. A step whose row asked nothing
 * has nothing to decide: each reader checks the requests on THIS row.
 *
 * @internal
 */
function pausedStepIndex$(rows: readonly JsonObject[]): number | null {
  for (let index = rows.length - 1; index >= 0; index -= 1) {
    const row = rows[index]!;
    if (row.type === 'user') return null;
    // A host row that was only a copy is no row (G-418; G-472 F3): never the
    // paused step, so the step it copied stays the one being decided.
    if (row.type === 'assistant' && !onlyACopy(row)) return index;
  }

  return null;
}

/**
 * A reader row withoutCopiedCalls() left with no call and either no text (as
 * PHP's trim() reads it) or a re-carried approval or provider item id: read
 * as no row. @internal
 */
export function onlyACopy(row: JsonObject): boolean {
  return COPY_EMPTIED.has(row) && (COPY_OF_ROW.has(row) || typeof row.content !== 'string' || phpTrim(row.content) === '');
}

/**
 * The decisions recorded for the turn being resumed (the paused step,
 * pausedStepIndex()), by approval id, read from the stored rows.
 *
 * An approval has ONE answer, the one that STANDS (standingDecisions()):
 * the first one recorded while its call had no outcome, except that a later
 * DENIAL, recorded while the call still had none (no started row, no
 * result), revokes an approval (prevails(), G-401). Any other decision for
 * the same id (two reviewers, a retry racing the original, a row written by
 * hand, one recorded after the call started or ran) is never the one that
 * counts, here, in the plan's reading of the thread or in the replay, so
 * what ran and what the thread says was decided cannot disagree.
 */
function turnDecisions$(rows: readonly JsonObject[]): Map<string, ApprovalDecisionEntry> {
  const decisions = new Map<string, ApprovalDecisionEntry>();
  // The paused step (G-397): no decision applies to any other.
  const step = pausedStepIndex(rows);
  if (step === null || !isToolStep(rows[step])) return decisions;
  for (const [id, { entry, at }] of rowIndex(rows).standing) if (at > step) decisions.set(id, entry);

  return decisions;
}

/**
 * The decision that STANDS for every approval in the thread (round 16): see
 * turnDecisions(). One pass, shared by every reader (rowIndex).
 *
 * @internal
 */
function standingDecisions$(rows: readonly JsonObject[]): Map<string, ApprovalDecisionEntry> {
  return new Map([...rowIndex(rows).standing].map(([id, { entry }]) => [id, entry]));
}

/**
 * Whether a decision recorded after `earlier` is the answer (G-401, DECIDED:
 * denial wins): the FIRST answer stands,
 * except that a later DENIAL revokes an earlier approval of a call that has
 * not started (the decision path accepts it only then, revocableApprovalIds).
 * An approval never overrides anything.
 *
 * @internal
 */
export function prevails(earlier: { approved: boolean } | boolean | undefined, approved: boolean): boolean {
  if (earlier === undefined) return true;
  const was = typeof earlier === 'boolean' ? earlier : earlier.approved;
  return was && !approved;
}

/**
 * The approval ids a person APPROVED whose call has not started (no started
 * row, no result): a denial may still revoke each (G-401, decided: denial
 * wins). Nothing else may be decided again.
 *
 * @internal
 */
function revocableApprovalIds$(rows: readonly JsonObject[]): string[] {
  const decisions = turnDecisions(rows);
  return unresolvedApprovalIds(rows).filter((id) => decisions.get(id)?.approved === true);
}

/** Stored approval authority, kept separate from the provider replay view. */
function approvalToolScope$(rows: readonly JsonObject[]): { names: string[]; legacy: boolean; requested: string[] } | null {
  // The paused step (G-397), as stored, and the same row in the view (which
  // folds a 0.3.0 request row into the assistant row before it).
  const step = pausedStepIndex(rows);
  if (step === null || !isToolStep(rows[step])) return null;
  const ordinal = rows.slice(0, step + 1).filter((candidate) => candidate.type === 'assistant').length;
  const row = threadView(rows).filter((candidate) => candidate.type === 'assistant')[ordinal - 1];
  if (row === undefined) return null;
  const asked = askedBefore(rows, step);
  const requests = list(row.tool_approval_requests).filter((request) => typeof request.approval_id !== 'string' || !asked.has(request.approval_id));
  if (requests.length === 0) return null;
  // The tools of EVERY call the step's requests were issued for, approved or
  // not (round 18, A2: gated for the whole run that resolves the step).
  const requestedCalls = new Set(requests.map(request => request.tool_call_id));
  const requested = [...new Set(list(row.tool_calls).filter(call => requestedCalls.has(call.id) && typeof call.name === 'string' && call.name !== '' && call.name !== '*')
    .map(call => call.name as string))];
  const stored = rows[step]!;
  const scope = stored.harness_tool_names;
  if (Array.isArray(scope) && scope.every((name): name is string => typeof name === 'string' && name !== '' && name !== '*')) {
    return {names: [...new Set(scope)], legacy: false, requested};
  }
  // A step that repeats a call id approves nothing (G-392).
  if (pairStepApprovals(list(row.tool_calls), requests).repeated) return {names: [], legacy: true, requested: []};
  // No trusted offer (a host's step, or one an older worker wrote; round 17,
  // the reference's rule): the requested tools, so the resolution answers
  // each request (a denial, or no response) and no request is left with a
  // call unanswered. A call still runs only on its own approval.
  return {names: requested, legacy: true, requested};
}

/**
 * The approval ids the run paused at the transcript tail is still waiting on:
 * issued by the last assistant step and not yet answered (G-354).
 *
 * Read from the stored rows, newest first. A user turn, or an assistant step
 * that asked nothing, ends the scope: nothing before it is pending. An id
 * answered once is no longer pending, and neither is one a harness mark
 * answered (a replaced step's denial, a start's ended row).
 */
function pendingApprovalIds$(rows: readonly JsonObject[]): string[] {
  // The paused step (G-397); its answers are read from the rows after it.
  const step = pausedStepIndex(rows);
  if (step === null) return [];
  // An approval a harness mark answered is not pending (G-404, BRIEF-R14):
  // a replaced step's denial or a start's ended row, each read within its
  // own request's turn, as every other reader reads them.
  const answered = new Set<string>([...supersededApprovals(rows), ...endedByStart(rows)]);
  for (const later of rows.slice(step + 1)) {
    if (later.type !== 'tool_result') continue;
    for (const response of list(later.tool_approval_responses)) {
      if (typeof response.approval_id === 'string') answered.add(response.approval_id);
    }
  }
  // Nor is one whose call already has an OUTCOME (round 16, TS run19 F2): a
  // result its step owns, or a started row. By the SAME pairing as
  // unresolvedApprovalIds() and the replay, so the two never disagree.
  const open = new Set(unresolvedApprovalIds(rows));
  const pending = ownRequests(rows, step)
    .map(request => request.approval_id)
    .filter((id): id is string => typeof id === 'string' && id !== '' && !answered.has(id) && open.has(id));

  return [...new Set(pending)];
}

/**
 * The approval ids the run paused at the transcript tail asked for whose
 * call has no result yet, pending OR decided (G-387 round 10): a resume would
 * act on each of them. Read newest first, as pendingApprovalIds() is; a user
 * turn ends the scope.
 */
function unresolvedApprovalIds$(rows: readonly JsonObject[]): string[] {
  // The paused step (G-397); its results are read from the rows after it.
  const step = pausedStepIndex(rows);
  if (step === null) return [];
  const row = rows[step]!;
  const requests = ownRequests(rows, step);
  const ids = (entries: JsonObject[]): string[] => [...new Set(entries
    .map((request) => request.approval_id)
    .filter((id): id is string => typeof id === 'string' && id !== ''))];

  // A step that repeats a call id: a result by id cannot say whose it is
  // (G-392), so every request is unresolved until the step is settled.
  if (pairStepApprovals(stepCalls(row), requests).repeated) return repeatedStepSettled(rows, step) ? [] : ids(requests);

  // By position, from the rows the step OWNS (round 15): a result its
  // honoured mark sends elsewhere is not this step's, and a started call is
  // answered in progress (a resume never acts on it again).
  const calls = stepCalls(row);
  const answered = stepResultsByPosition(rows, step);
  const open = (id: string): boolean => calls.some((call, position) => !answered[position] && text(call.id) === id);

  return ids(requests.filter((request) => typeof request.tool_call_id !== 'string' || open(request.tool_call_id)));
}

/**
 * The result a runner start's task row records for each call its child was
 * parked on (G-387 round 9): not run, whatever decision is recorded on it.
 * One fixed text in all three languages (round 12: the reference's), so a
 * thread reads the same whichever language wrote it. The text is for the
 * model; the harness recognises such a row only by its mark
 * (ENDED_BY_START_KEY), never by these words.
 *
 * @internal
 */
export function endedByStartResult(): string {
  return 'Not run: the delegation this call was proposed under ended.';
}

/**
 * The key of the mark a runner start puts on the result row it ends its
 * child's parked calls with (G-387 rounds 11-12): `{approval_ids: [...]}`,
 * the approvals those calls were asked under, in call order. The PHP
 * reference's shape and placement: a top-level key of the row, AFTER
 * `tool_approval_responses`, beside (never inside) the results. Only the
 * harness writes it: a tool returns a `result` string and nothing else of
 * the row, and the replay view rebuilds rows from their known keys, so the
 * model never sees it either. Pinned by harness-thread-rows thr-0014.
 *
 * @internal
 */
export const ENDED_BY_START_KEY = 'harness_ended_by_start';

export type EndedByStartRow = ToolResultRow & { harness_ended_by_start: { approval_ids: string[] } };

/**
 * The row a runner start records with its task row when it ends `calls`,
 * the calls of its child's parked step that have no result (G-387): each
 * with the one fixed result, never run, and the row marked with the
 * approvals they were asked under (`approvalIds`, one per call, undefined
 * for a call asked under none), in call order, each once.
 *
 * @internal Written by the runtime; the harness-thread-rows corpus drives it.
 */
export function endedByStartRow(calls: readonly ToolCallInput[], approvalIds: readonly (string | undefined)[]): EndedByStartRow {
  const approvals: string[] = [];
  for (const id of approvalIds) if (typeof id === 'string' && !approvals.includes(id)) approvals.push(id);

  return {
    ...toolResultRow(calls.map((call) => toolResultEntry(call, endedByStartResult()))),
    [ENDED_BY_START_KEY]: { approval_ids: approvals },
  };
}

/**
 * The key of the mark on the row that denies a superseded step's calls
 * (DECISION B, G-387 round 13): `{approval_ids: [...]}`, the approvals of the
 * denied calls in call order, the LAST key of the row, as the ended mark is.
 * Only the harness writes it (Thread.record()). The PHP reference's key.
 *
 * @internal
 */
export const SUPERSEDED_KEY = 'harness_superseded';

/** The result each open call of a superseded step is given; the same in every language (DECISION B). @internal */
export const SUPERSEDED_RESULT = 'Tool call was not run because a later step replaced it';

/**
 * Whether `message` supersedes the paused step (DECISION B, refined): any
 * assistant row WITH tool calls, always; an assistant text row or a user row
 * only when it is recorded OUTSIDE the run that owns the step.
 *
 * @internal
 */
export function supersedes(message: JsonObject, outside: boolean): boolean {
  if (isToolStep(message)) return true;

  return outside && (message.type === 'assistant' || message.type === 'user');
}

/**
 * The row that denies the paused step's open calls when it is superseded
 * (DECISION B), or null when nothing is paused or nothing of it is open.
 * `alsoResults` are result rows about to be recorded before the superseding
 * row (in the same batch). A call is open when no result is paired with it
 * by position: a call that ran has one, so the rest were waiting on a person.
 * Each open call gets ONE result, SUPERSEDED_RESULT, in call order; the row
 * is marked with the approvals they were asked under.
 *
 * @internal Written by Thread.record(); the harness-approval-pairing corpus pins it.
 */
function supersededRow$(rows: readonly JsonObject[], alsoResults: readonly JsonObject[] = []): (ToolResultRow & { harness_superseded: { approval_ids: string[] } }) | null {
  const step = pausedStepIndex(rows);
  if (step === null) return null;
  const calls = stepCalls(rows[step]);
  if (calls.length === 0) return null;
  const answered = stepResultsByPosition([...rows, ...alsoResults], step);
  const open = calls.map((_call, position) => position).filter((position) => !answered[position]);
  if (open.length === 0) return null;
  const paired = pairStepApprovals(calls, ownRequests(rows, step), (_call, position) => !answered[position]).approvalIds;
  const approvals: string[] = [];
  for (const position of open) {
    const id = paired[position];
    if (typeof id === 'string' && !approvals.includes(id)) approvals.push(id);
  }

  return {
    ...toolResultRow(open.map((position) => {
      const call = calls[position]!;
      return {
        tool_call_id: text(call.id),
        tool_name: text(call.name),
        args: usableArguments(call.arguments) ?? {},
        result: SUPERSEDED_RESULT,
        tool_call_result_id: nullableText(call.result_id),
        artifacts: [],
      };
    })),
    [SUPERSEDED_KEY]: { approval_ids: approvals },
  };
}

/**
 * The key of the mark the 0.11.x release line puts on the row that answers
 * a REPLACED step's calls: `{position}`, the thread position of the step it
 * answers, stored AFTER the later step. Main writes its own rows with
 * SUPERSEDED_KEY, before the superseding row; it READS both, so a thread a
 * 0.11.x harness wrote resumes with every call answered once. It also writes
 * this shape for an older step a 0.11.x thread left superseded and
 * unanswered (answerReplacedSteps), where only an after-the-fact row fits.
 *
 * @internal
 */
export const REPLACED_STEP_KEY = 'harness_replaced_step';

/**
 * The approval ids of the calls a 0.11.x-shape replaced-step answer denied
 * (REPLACED_STEP_KEY): each request of the step it names (the row at index
 * position - 1 of the whole thread) whose call the row answers. Never acted
 * on, so never approved work.
 *
 * @internal
 */
function replacedStepApprovals$(rows: readonly JsonObject[]): Set<string> {
  const out = new Set<string>();
  for (const row of rows) {
    if (!isReplacedStepRow(row)) continue;
    const step = ((row[REPLACED_STEP_KEY] as JsonObject).position as number) - 1;
    if (!Number.isSafeInteger(step) || step < 0 || !isToolStep(rows[step])) continue;
    const answered = new Set(list(row.tool_results).map((entry) => text(entry.tool_call_id)));
    for (const request of ownRequests(rows, step)) {
      if (typeof request.approval_id === 'string' && answered.has(text(request.tool_call_id))) out.add(request.approval_id);
    }
  }
  return out;
}

/** Whether a stored row answers a replaced step (the 0.11.x shape). @internal */
export function isReplacedStepRow(row: JsonObject): boolean {
  const mark = row[REPLACED_STEP_KEY];
  return row.type === 'tool_result' && isObject(mark) && typeof mark.position === 'number';
}

/** A stored row with its thread position and the run that recorded it. @internal */
export type PositionedRow = { position: number; message: JsonObject; runId: string | null };

/**
 * Every tool-call step BEFORE the paused one that a later row superseded
 * (by the same rule as Thread.record: a later assistant row with tool calls,
 * or an assistant or user row outside the runs that own it) and that still
 * has a gated call with no answer: no result of its own before the
 * superseding row, no harness_superseded denial, no replaced-step answer
 * naming its position. Such a step exists only in a thread an older
 * harness wrote; each is answered once, with one replaced-step row.
 *
 * @internal
 */
function unansweredReplacedSteps$(rows: readonly PositionedRow[], gated: (name: string) => boolean): { position: number; calls: JsonObject[] }[] {
  const messages = rows.map((row) => row.message);
  const paused = pausedStepIndex(messages);
  const answeredAt = new Set(messages.filter((row) => isReplacedStepRow(row)).map((row) => (row[REPLACED_STEP_KEY] as JsonObject).position as number));
  const out: { position: number; calls: JsonObject[] }[] = [];
  for (const [index, step] of messages.entries()) {
    if (index === paused || !isToolStep(step)) continue;
    if (answeredAt.has(rows[index]!.position)) continue;
    // ONE TRUST SIGNAL (round 16): only rows the runtime wrote make a run an
    // owner (a reader row the harness wrote carries `harness: true`).
    const owners = new Set<string>();
    if (rows[index]!.runId !== null && step.harness === true) owners.add(rows[index]!.runId!);
    let end = -1;
    for (let at = index + 1; at < rows.length; at += 1) {
      const { message, runId } = rows[at]!;
      if (isToolStep(message)) { end = at; break; }
      // A result row a harness mark gives to another step is not this one's (round 15).
      const owner = markedOwner(messages, at);
      if (message.type === 'tool_result' && message.harness === true && runId !== null && list(message.tool_results).length > 0 && (owner === undefined || owner === index)) owners.add(runId);
      if ((message.type === 'user' || message.type === 'assistant') && (runId === null || !owners.has(runId))) { end = at; break; }
    }
    if (end === -1) continue;
    // Its own results: its segment's, and any a harness row names it for
    // (round 15), read over the whole thread (positions from 1).
    const answered = stepResultsByPosition(messages, index);
    const calls = stepCalls(step);
    const open = calls.filter((call, at) => !answered[at] && gated(text(call.name)));
    if (open.length > 0) out.push({ position: rows[index]!.position, calls: open });
  }

  return out;
}

/** The 0.11.x replaced-step answer row, byte for byte as that line writes it. @internal */
export function replacedStepRow(position: number, calls: readonly JsonObject[]): JsonObject {
  return {
    ...toolResultRow(calls.map((call) => toolResultEntry({
      id: typeof call.id === 'string' ? call.id : '',
      name: typeof call.name === 'string' ? call.name : '',
      arguments: isObject(call.arguments) ? call.arguments : {},
      resultId: typeof call.result_id === 'string' ? call.result_id : null,
    }, SUPERSEDED_RESULT))),
    [REPLACED_STEP_KEY]: { position },
  } as JsonObject;
}

/**
 * The approval ids a later step superseded with their call open (DECISION
 * B): read by the same rule as endedByStart(), from the harness's own mark.
 *
 * @internal
 */
function supersededApprovals$(rows: readonly JsonObject[]): Set<string> {
  return markedApprovals(rows, SUPERSEDED_KEY);
}

/**
 * The approval ids whose call a runner start's task row ended as not run
 * (G-387 round 10): their decision, if any, was never acted on, so it reads
 * as ended, never as approved.
 *
 * The rule (round 13, the same in every language): for each approval, its
 * request row; the approval is ended when ANY result row after that row and
 * before the next assistant row carries the mark and the mark names this
 * approval. Not only the first row carrying its call id (round 12): in a
 * step whose calls share an id, an ungated call's result, or the immediate
 * result of a call with unusable arguments, carries that id too, unmarked,
 * and must not hide the start's mark. Only the harness writes the mark, so
 * this is no looser. Never by the result text (a tool can return any text),
 * and never by tool_call id across the thread (providers reuse call ids: one
 * per function name, or numbered per response). Pinned by the
 * harness-thread-rows corpus.
 *
 * @internal
 */
function endedByStart$(rows: readonly JsonObject[]): Set<string> {
  return markedApprovals(rows, ENDED_BY_START_KEY);
}

/** The approvals a harness mark under `key` names, each within its own request's turn (the endedByStart() rule). */
function markedApprovals(rows: readonly JsonObject[], key: string): Set<string> {
  // The step that FIRST asked for an approval owns it (G-408); read in the
  // index's one pass (rowIndex).
  return new Set(rowIndex(rows).marked.get(key));
}

/**
 * Every approval id the run paused at the transcript tail asked for, answered
 * or not; empty when the tail is a user turn or an assistant step that asked
 * nothing. A turn with no new message continues exactly these calls (G-366).
 */
function pausedApprovalIds$(rows: readonly JsonObject[]): string[] {
  const step = pausedStepIndex(rows);
  if (step === null) return [];

  return [...new Set(ownRequests(rows, step)
    .map(request => request.approval_id)
    .filter((id): id is string => typeof id === 'string' && id !== ''))];
}

/**
 * The model steps the session's own rows show the run paused at the
 * transcript tail has taken, or null when nothing at the tail is waiting on
 * an approval: one assistant row per model step since the turn's user row.
 *
 * NOT the run's step count (G-387): a subagent child's steps are on the
 * child's rows, never here. That count is `harness_steps_used` on the row the
 * run parked on. This is the floor a resume never counts below, and what a
 * row written before that field existed is counted by.
 */
function approvalRunSteps$(rows: readonly JsonObject[]): number | null {
  if (approvalToolScope(rows) === null) return null;
  let steps = 0;
  for (let index = rows.length - 1; index >= 0; index -= 1) {
    const type = rows[index]!.type;
    if (type === 'user') break;
    if (type === 'assistant') steps += 1;
  }
  return steps;
}

/** What a named agent had spent in its run tree when the run paused for a person. */
export type PausedAgentSpend = { cost_usd: number; unmetered_runs: number };

/** A subagent child run's model binding, as stored on the row it paused on. */
export type PausedBinding = {
  session: { provider: string | null; model: string | null };
  declared: { provider: string | null; model: string | null };
  parent_mode: { provider: string | null; model: string | null };
};

/**
 * What the run paused at the transcript tail carries into its resume, or null
 * when nothing at the tail is waiting on an approval: its named agent's spend
 * (`harness_agent_spend`) and, for a subagent's child run, the provider and
 * model binding it ran under (`harness_binding`). Both are written on the
 * assistant row that asked for the approvals.
 *
 * A spend that is present but malformed is read as one call that reported no
 * cost, so a spend ceiling refuses (`budget_unpriced`) rather than starting
 * again from nothing. A malformed binding is read as none. A row written
 * before these fields existed carries neither.
 */
function pausedRunState$(rows: readonly JsonObject[]): {
  agentSpend: PausedAgentSpend | null;
  binding: PausedBinding | null;
  tree: { session: string; run: string } | null;
  planLedger: { session: string; plan: string } | null;
  /**
   * The steps the parked run had used, its subagent children's included
   * (`harness_steps_used`, G-387): null on a row written before the field
   * existed, `invalid` when it is present and not a non-negative safe
   * integer (the resume then fails closed).
   */
  stepsUsed: number | null | 'invalid';
} | null {
  if (approvalToolScope(rows) === null) return null;
  const step = pausedStepIndex(rows);
  if (step === null) return null;
  const paused = rows[step]!;

  let agentSpend: PausedAgentSpend | null = null;
  if (paused.harness_agent_spend !== undefined) {
    const spend = paused.harness_agent_spend;
    const cost = isObject(spend) ? spend.cost_usd : undefined;
    const unmetered = isObject(spend) ? spend.unmetered_runs : undefined;
    agentSpend = typeof cost === 'number' && Number.isFinite(cost) && cost >= 0
      && typeof unmetered === 'number' && Number.isSafeInteger(unmetered) && unmetered >= 0
      ? { cost_usd: cost, unmetered_runs: unmetered }
      : { cost_usd: 0, unmetered_runs: 1 };
  }

  return {
    agentSpend,
    binding: storedBinding(paused.harness_binding),
    tree: storedPair(paused.harness_tree, 'session', 'run') as { session: string; run: string } | null,
    planLedger: storedPair(paused.harness_plan_ledger, 'session', 'plan') as { session: string; plan: string } | null,
    stepsUsed: !Object.hasOwn(paused, 'harness_steps_used') ? null
      : (typeof paused.harness_steps_used === 'number' && Number.isSafeInteger(paused.harness_steps_used) && paused.harness_steps_used >= 0 ? paused.harness_steps_used : 'invalid'),
  };
}

/** A subagent child's run tree or shared plan budget reference, as stored on the row it paused on; null when absent or malformed. */
function storedPair(value: JsonValue | undefined, first: string, second: string): Record<string, string> | null {
  if (!isObject(value)) return null;
  const a = value[first], b = value[second];

  return typeof a === 'string' && a !== '' && typeof b === 'string' && b !== '' ? { [first]: a, [second]: b } : null;
}

/** A stored model binding (`{session, declared, parent_mode}`), or null when absent or malformed. @internal */
export function storedBinding(value: JsonValue | undefined): PausedBinding | null {
  if (!isObject(value)) return null;
  const choice = (entry: JsonValue | undefined): { provider: string | null; model: string | null } | null => {
    if (!isObject(entry)) return null;
    const valid = (field: JsonValue | undefined): field is string | null => field === null || (typeof field === 'string' && field !== '');
    return valid(entry.provider) && valid(entry.model) ? { provider: entry.provider, model: entry.model } : null;
  };
  const session = choice(value.session), declared = choice(value.declared), parentMode = choice(value.parent_mode);

  return session === null || declared === null || parentMode === null ? null : { session, declared, parent_mode: parentMode };
}

/**
 * The ids of stored calls whose arguments cannot be used. Read from the rows as
 * written, because the thread view has already replaced such arguments with
 * none, and an approved call must not run on an empty set nobody sent.
 *
 * Read from the one turn being resumed, the paused step (pausedStepIndex),
 * never the whole thread: providers that number calls per response reuse
 * ids, and an older turn's call must not decide a newer one.
 */
function unusableStoredCalls$(rows: readonly JsonObject[]): Set<string> {
  const unusable = new Set<string>();
  // The paused step (G-397), never another turn's.
  const step = pausedStepIndex(rows);
  const turn = step === null ? undefined : rows[step];

  for (const call of list(turn?.tool_calls)) {
    if (usableArguments(call.arguments) === null) unusable.add(text(call.id));
  }

  return unusable;
}

/**
 * The ids of the calls in one assistant turn whose approval expires rather
 * than runs: a request for the call has no marker, and the call is stored as
 * no arguments, which is also how 0.11.0 and earlier stored a call whose
 * arguments were a bare number or boolean.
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

/**
 * The result a call gets when its step repeats a tool call id (G-392): not
 * run, whatever was decided. The harness recognises such an entry only by
 * its mark (REPEATED_CALL_ID under NOT_RUN_KEY), never by this text.
 *
 * @internal
 */
export const REPEATED_CALL_ID_RESULT = 'Tool call was not run because another call in this step has the same id';
/** @internal */
export const REPEATED_CALL_ID = 'repeated_call_id';
/**
 * The key of the per-entry mark on a call denied because its step repeats
 * a call id (G-392), beside `approval_id`. Not the ended-by-start mark,
 * which is the row-level ENDED_BY_START_KEY (G-387 round 12).
 *
 * @internal
 */
export const NOT_RUN_KEY = 'not_run';

/** Every call counts as gated: the pairing when the caller cannot tell (a stored row read alone). */
const EVERY_CALL = (): boolean => true;

/**
 * Each call of one assistant step paired with its OWN approval request, by
 * position (G-392), and whether the step repeats a tool call id.
 *
 * Requests are written in call order, one per gated call, so the n-th request
 * belongs to the next unpaired call it names. Never a map keyed by call id:
 * providers repeat ids within one response (Gemini names a call by its
 * function), and one key would let one approval decide two calls.
 *
 * `gated`, when given, says which calls needed approval: a request is paired
 * with such a call first.
 *
 * `repeated` is true when a call id repeats among the step's calls (an empty
 * id is an id like any other) or among its requests, or an approval id
 * repeats among its requests. Such a step cannot be
 * paired safely, and none of its gated calls may run.
 *
 * @internal
 */
export function pairStepApprovals(
  calls: readonly JsonObject[],
  requests: readonly JsonObject[],
  gated: (call: JsonObject, position: number) => boolean = EVERY_CALL,
): { approvalIds: (string | undefined)[]; repeated: boolean } {
  const ids = calls.map((call) => text(call.id));
  const asked = requests.map((request) => text(request.tool_call_id));
  const approvalIds: (string | undefined)[] = ids.map(() => undefined);
  let cursor = 0;
  for (const [index, request] of requests.entries()) {
    const want = asked[index]!;
    // A call that needs approval first, so an ungated call sharing the id is
    // not taken for the gated one; then any call that names it.
    const free = (position: number, id: string): boolean => approvalIds[position] === undefined && id === want;
    let at = ids.findIndex((id, position) => position >= cursor && free(position, id) && gated(calls[position]!, position));
    if (at === -1) at = ids.findIndex((id, position) => free(position, id) && gated(calls[position]!, position));
    // A request pairs only with a GATED call (round 13): when the caller says
    // which calls are gated, an ungated call never takes an approval.
    if (at === -1 && gated === EVERY_CALL) at = ids.findIndex((id, position) => position >= cursor && free(position, id));
    if (at === -1 && gated === EVERY_CALL) at = ids.findIndex((id, position) => free(position, id));
    if (at === -1) continue;
    approvalIds[at] = text(request.approval_id);
    cursor = at + 1;
  }

  // A repeated APPROVAL id across requests (two calls' requests carrying
  // one approval id) cannot say which call a decision belongs to either: the
  // step fails closed like one that repeats a call id (G-397, round 13).
  const approvals = requests.map((request) => text(request.approval_id));
  return { approvalIds, repeated: new Set(ids).size !== ids.length || new Set(asked).size !== asked.length || new Set(approvals).size !== approvals.length };
}

/**
 * The entries of `entries` that are NEW for the step at `index` (round 15:
 * exactly one stored outcome per call): by the fold's key (call id, tool
 * name, canonical arguments), an entry is new only beyond the most any one
 * row the step OWNS (stepAnswers' rule) holds of that key.
 *
 * @internal
 */
/** The fold's key of a stored result entry, read defensively: call id, tool name, canonical arguments. */
function foldKey(entry: JsonObject): string {
  return sortedJson([text(entry.tool_call_id), text(entry.tool_name), isObject(entry.args) ? entry.args : {}]);
}

function newResults$<T extends JsonObject | ToolResultEntry>(rows: readonly JsonObject[], index: number, entries: readonly T[]): T[] {
  const most = new Map<string, number>();
  let inSegment = true;
  for (let at = index + 1; at < rows.length; at += 1) {
    const row = rows[at]!;
    if (row.type === 'assistant') inSegment = false;
    if (row.type !== 'tool_result' || isReplacedStepRow(row)) continue;
    const owner = markedOwner(rows, at);
    if (owner === undefined ? !inSegment : owner !== index) continue;
    const here = new Map<string, number>();
    for (const entry of list(row.tool_results)) {
      const key = foldKey(entry);
      here.set(key, (here.get(key) ?? 0) + 1);
    }
    for (const [key, count] of here) most.set(key, Math.max(most.get(key) ?? 0, count));
  }
  const seen = new Map<string, number>();
  return entries.filter((entry) => {
    const key = foldKey(entry as JsonObject);
    seen.set(key, (seen.get(key) ?? 0) + 1);
    return seen.get(key)! > (most.get(key) ?? 0);
  });
}

/**
 * Which calls of the stored assistant step at `index` are answered: a result
 * its step owns, or a started row (answered in progress). stepAnswers()
 * says which.
 *
 * @internal
 */
function stepResultsByPosition$(rows: readonly JsonObject[], index: number): boolean[] {
  return stepAnswers(rows, index).map((answer) => answer !== null);
}

/**
 * Whether the step the run paused at the transcript tail (the last assistant
 * row, unless a user row comes after it) repeats a call id, among its calls
 * or its approval requests (G-392). Every decision recorded for such a step
 * is recorded as a denial (round 13, as the PHP reference records it).
 *
 * @internal
 */
function pausedStepRepeatsCallIds$(rows: readonly JsonObject[]): boolean {
  const step = pausedStepIndex(rows);

  return step !== null && pairStepApprovals(stepCalls(rows[step]), ownRequests(rows, step)).repeated;
}

/**
 * True when the step at `index` (an assistant row of `rows`, as stored) that
 * repeats a call id has had its gated calls answered: the harness wrote its
 * not-run entries for them (G-392), a runner start ended them, or (a step a
 * resolved before this check existed) every call already has a result.
 *
 * @internal
 */
function repeatedStepSettled$(rows: readonly JsonObject[], index: number): boolean {
  const calls = stepCalls(rows[index]).map((call) => text(call.id));
  const counts = new Map<string, number>();
  for (const row of rows.slice(index + 1)) {
    if (row.type !== 'tool_result' || isReplacedStepRow(row)) continue;
    const entries = list(row.tool_results);
    if (isObject(row[ENDED_BY_START_KEY]) || isObject(row[SUPERSEDED_KEY]) || entries.some((entry) => entry[NOT_RUN_KEY] === REPEATED_CALL_ID)) return true;
    const here = new Map<string, number>();
    for (const entry of entries) here.set(text(entry.tool_call_id), (here.get(text(entry.tool_call_id)) ?? 0) + 1);
    for (const [id, count] of here) counts.set(id, Math.max(counts.get(id) ?? 0, count));
  }
  const needed = new Map<string, number>();
  for (const id of calls) needed.set(id, (needed.get(id) ?? 0) + 1);

  // Or every call has an outcome by the outcome reader's pairing (round 16:
  // the same reading as unresolvedApprovalIds() and the replay).
  return calls.length > 0 && ([...needed].every(([id, count]) => (counts.get(id) ?? 0) >= count) || stepAnswers(rows, index).every((answer) => answer !== null));
}

/**
 * The approval ids whose call the harness denied because its step repeats a
 * tool call id (G-392): never approved work, whatever was decided. Only for
 * the approval the mark names, asked for by a request row before it for the
 * same call id, as for endedByStart().
 *
 * @internal
 */
function repeatedIdDenials$(rows: readonly JsonObject[]): Set<string> {
  const asked = new Map<string, string>();
  const denied = new Set<string>();
  for (const row of rows) {
    if (row.type === 'assistant') {
      for (const request of stepRequests(row)) {
        if (typeof request.approval_id === 'string' && typeof request.tool_call_id === 'string' && !asked.has(request.approval_id)) asked.set(request.approval_id, request.tool_call_id);
      }
      continue;
    }
    if (row.type !== 'tool_result') continue;
    for (const result of list(row.tool_results)) {
      const approval = result.approval_id;
      if (result[NOT_RUN_KEY] === REPEATED_CALL_ID && typeof approval === 'string'
        && asked.has(approval) && asked.get(approval) === result.tool_call_id) denied.add(approval);
    }
  }

  return denied;
}

/**
 * A result entry's arguments key for assignRow()'s exact pass: argumentsKey()
 * of its arguments AS STORED (coordinator ruling: one canonicaliser; a string
 * that decodes to JSON is that value, any other scalar its marked raw value),
 * null when it carries none (the result then skips the exact pass). A replayed entry carries its stored
 * form's key (normalise() reads non-map arguments as {}): one canonicaliser
 * for the readers and what is sent.
 */
function resultArgumentsKey(entry: JsonObject): string | null {
  if (STORED_RESULT_KEYS.has(entry)) return STORED_RESULT_KEYS.get(entry)!;
  return entry.args === undefined || entry.args === null ? null : argumentsKey(entry.args);
}

const STORED_RESULT_KEYS = new WeakMap<object, string | null>();

/** Each normalised step's argument keys as STORED (argumentsKey()), for the replay's assignment. */
const STORED_ARGUMENT_KEYS = new WeakMap<object, string[]>();

function normalise(row: JsonObject, view: JsonObject[]): JsonObject | null {
  switch (row.type) {
    case 'assistant': {
      const requests = stepRequests(row);
      const keys = stepCalls(row).map((call) => argumentsKey(call.arguments));
      const normalised = assistantRow(
        typeof row.content === 'string' ? row.content : '',
        stepCalls(row).map((call) => ({
          id: text(call.id),
          name: text(call.name),
          arguments: usableArguments(call.arguments) ?? {},
          resultId: nullableText(call.result_id),
          reasoningId: nullableText(call.reasoning_id),
          reasoningSummary: Array.isArray(call.reasoning_summary) ? call.reasoning_summary : null,
        })),
        isObject(row.additional_content) ? row.additional_content : {},
        requests.map((request) => ({
          approval_id: text(request.approval_id),
          tool_call_id: text(request.tool_call_id),
          ...(request.arguments_format === ARGUMENTS_AS_SENT ? { arguments_format: ARGUMENTS_AS_SENT } : {}),
        })),
      );
      // A call whose stored arguments are not usable (malformed_tool_call_arguments)
      // is viewed as the reference records it (round 18, thr-0055): the marker
      // UNUSABLE_ARGUMENTS_RECORD flagged `arguments_malformed: true`, never the
      // raw text and never a made-up {}. A client never sends the marker: prism-ts
      // refuses an unanswered one and sends an answered one with no arguments.
      const stored = stepCalls(row);
      if (stored.some((call) => usableArguments(call.arguments) === null)) {
        normalised.tool_calls = normalised.tool_calls.map((call, at) => (usableArguments(stored[at]!.arguments) === null ? unusableCallRecord(call) : call));
      }
      STORED_ARGUMENT_KEYS.set(normalised, keys);
      return normalised;
    }

    case 'tool_result':
      // A 0.11.x replaced-step answer is stored after the step that replaced
      // the step it answers: never shown as that later step's results.
      if (isReplacedStepRow(row)) return null;
      if (Array.isArray(row.tool_results) || Array.isArray(row.tool_approval_responses)) {
        const stored = list(row.tool_results);
        const normalised = toolResultRow(
          stored.map((entry) => ({
            tool_call_id: text(entry.tool_call_id),
            tool_name: text(entry.tool_name),
            args: isObject(entry.args) ? entry.args : {},
            result: text(entry.result),
            tool_call_result_id: nullableText(entry.tool_call_result_id),
            artifacts: Array.isArray(entry.artifacts) ? entry.artifacts : [],
          })),
          list(row.tool_approval_responses).map(decision),
        );
        normalised.tool_results.forEach((entry, index) => STORED_RESULT_KEYS.set(entry, resultArgumentsKey(stored[index]!)));
        return normalised;
      }

      // 0.3.0 and earlier: one row per call, with no arguments on it.
      {
        const legacy = toolResultRow([
          {
            tool_call_id: text(row.tool_call_id),
            tool_name: text(row.name),
            args: {},
            result: text(row.result),
            tool_call_result_id: null,
            artifacts: [],
          },
        ]);
        // Stored with no arguments: no exact pass, as the readers read it.
        STORED_RESULT_KEYS.set(legacy.tool_results[0]!, null);
        return legacy;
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
      return toolResultRow([], [decision(row)]);

    default: {
      // The reader view's trust flag (readerRows) is never sent anywhere.
      if (!Object.hasOwn(row, 'harness')) return row;
      const { harness: _harness, ...rest } = row;
      return rest;
    }
  }
}

function decision(value: JsonObject): ApprovalDecisionEntry {
  return { approval_id: text(value.approval_id), approved: value.approved === true, reason: nullableText(value.reason) };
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

// Every exported reader runs as one reader call (reading(), round 17).
export const replayView = ((...args: Parameters<typeof replayView$>) => reading(() => (replayView$ as (...a: unknown[]) => unknown)(...args))) as typeof replayView$;
export const requestView = ((...args: Parameters<typeof requestView$>) => reading(() => (requestView$ as (...a: unknown[]) => unknown)(...args))) as typeof requestView$;
export const placedRows = ((...args: Parameters<typeof placedRows$>) => reading(() => (placedRows$ as (...a: unknown[]) => unknown)(...args))) as typeof placedRows$;
export const askedBefore = ((...args: Parameters<typeof askedBefore$>) => reading(() => (askedBefore$ as (...a: unknown[]) => unknown)(...args))) as typeof askedBefore$;
export const ownRequests = ((...args: Parameters<typeof ownRequests$>) => reading(() => (ownRequests$ as (...a: unknown[]) => unknown)(...args))) as typeof ownRequests$;
export const unansweredUngatedCalls = ((...args: Parameters<typeof unansweredUngatedCalls$>) => reading(() => (unansweredUngatedCalls$ as (...a: unknown[]) => unknown)(...args))) as typeof unansweredUngatedCalls$;
export const markedOwner = ((...args: Parameters<typeof markedOwner$>) => reading(() => (markedOwner$ as (...a: unknown[]) => unknown)(...args))) as typeof markedOwner$;
export const stepAnswers = ((...args: Parameters<typeof stepAnswers$>) => reading(() => (stepAnswers$ as (...a: unknown[]) => unknown)(...args))) as typeof stepAnswers$;
export const pausedStepIndex = ((...args: Parameters<typeof pausedStepIndex$>) => reading(() => (pausedStepIndex$ as (...a: unknown[]) => unknown)(...args))) as typeof pausedStepIndex$;
export const turnDecisions = ((...args: Parameters<typeof turnDecisions$>) => reading(() => (turnDecisions$ as (...a: unknown[]) => unknown)(...args))) as typeof turnDecisions$;
export const standingDecisions = ((...args: Parameters<typeof standingDecisions$>) => reading(() => (standingDecisions$ as (...a: unknown[]) => unknown)(...args))) as typeof standingDecisions$;
export const revocableApprovalIds = ((...args: Parameters<typeof revocableApprovalIds$>) => reading(() => (revocableApprovalIds$ as (...a: unknown[]) => unknown)(...args))) as typeof revocableApprovalIds$;
export const approvalToolScope = ((...args: Parameters<typeof approvalToolScope$>) => reading(() => (approvalToolScope$ as (...a: unknown[]) => unknown)(...args))) as typeof approvalToolScope$;
export const pendingApprovalIds = ((...args: Parameters<typeof pendingApprovalIds$>) => reading(() => (pendingApprovalIds$ as (...a: unknown[]) => unknown)(...args))) as typeof pendingApprovalIds$;
export const unresolvedApprovalIds = ((...args: Parameters<typeof unresolvedApprovalIds$>) => reading(() => (unresolvedApprovalIds$ as (...a: unknown[]) => unknown)(...args))) as typeof unresolvedApprovalIds$;
export const supersededRow = ((...args: Parameters<typeof supersededRow$>) => reading(() => (supersededRow$ as (...a: unknown[]) => unknown)(...args))) as typeof supersededRow$;
export const replacedStepApprovals = ((...args: Parameters<typeof replacedStepApprovals$>) => reading(() => (replacedStepApprovals$ as (...a: unknown[]) => unknown)(...args))) as typeof replacedStepApprovals$;
export const unansweredReplacedSteps = ((...args: Parameters<typeof unansweredReplacedSteps$>) => reading(() => (unansweredReplacedSteps$ as (...a: unknown[]) => unknown)(...args))) as typeof unansweredReplacedSteps$;
export const supersededApprovals = ((...args: Parameters<typeof supersededApprovals$>) => reading(() => (supersededApprovals$ as (...a: unknown[]) => unknown)(...args))) as typeof supersededApprovals$;
export const endedByStart = ((...args: Parameters<typeof endedByStart$>) => reading(() => (endedByStart$ as (...a: unknown[]) => unknown)(...args))) as typeof endedByStart$;
export const pausedApprovalIds = ((...args: Parameters<typeof pausedApprovalIds$>) => reading(() => (pausedApprovalIds$ as (...a: unknown[]) => unknown)(...args))) as typeof pausedApprovalIds$;
export const approvalRunSteps = ((...args: Parameters<typeof approvalRunSteps$>) => reading(() => (approvalRunSteps$ as (...a: unknown[]) => unknown)(...args))) as typeof approvalRunSteps$;
export const pausedRunState = ((...args: Parameters<typeof pausedRunState$>) => reading(() => (pausedRunState$ as (...a: unknown[]) => unknown)(...args))) as typeof pausedRunState$;
export const unusableStoredCalls = ((...args: Parameters<typeof unusableStoredCalls$>) => reading(() => (unusableStoredCalls$ as (...a: unknown[]) => unknown)(...args))) as typeof unusableStoredCalls$;
export const newResults = ((...args: Parameters<typeof newResults$>) => reading(() => (newResults$ as (...a: unknown[]) => unknown)(...args))) as typeof newResults$;
export const stepResultsByPosition = ((...args: Parameters<typeof stepResultsByPosition$>) => reading(() => (stepResultsByPosition$ as (...a: unknown[]) => unknown)(...args))) as typeof stepResultsByPosition$;
export const pausedStepRepeatsCallIds = ((...args: Parameters<typeof pausedStepRepeatsCallIds$>) => reading(() => (pausedStepRepeatsCallIds$ as (...a: unknown[]) => unknown)(...args))) as typeof pausedStepRepeatsCallIds$;
export const repeatedStepSettled = ((...args: Parameters<typeof repeatedStepSettled$>) => reading(() => (repeatedStepSettled$ as (...a: unknown[]) => unknown)(...args))) as typeof repeatedStepSettled$;
export const repeatedIdDenials = ((...args: Parameters<typeof repeatedIdDenials$>) => reading(() => (repeatedIdDenials$ as (...a: unknown[]) => unknown)(...args))) as typeof repeatedIdDenials$;
export const markedOwners = ((...args: Parameters<typeof markedOwners$>) => reading(() => markedOwners$(...args))) as typeof markedOwners$;
