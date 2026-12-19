import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import type { JsonObject, JsonValue } from './json.js';

/**
 * The one classification of the provider content a host may store from an
 * assistant turn, shared by every Prism core and harness: the package's
 * `stored-item-kinds.json`, read once and checked against the bytes this
 * release was built with. A copy that is missing, changed or unreadable
 * classifies every entry as refused, so stored content is never sent on a
 * classification this release did not ship.
 *
 * The file names each kind's class. Where a kind's class depends on the entry
 * (its `when`), the condition is the code below, keyed by the exact `when`
 * text; a `when` this release does not know makes the file unusable, as a
 * changed file does.
 *
 * @internal
 */

/** The sha256 of the classification this release reads. */
export const STORED_ITEM_KINDS_SHA256 = 'c729ac8f4df4fd48eecbace63155ca07b1718660746055e943760a2ecd7d2d40';

export type StoredProvider = 'anthropic' | 'openai_responses';

/** The classes a stored entry may have; only the first three may be stored and replayed. */
export type StoredItemClass =
  | 'replayed' | 'provider_run_replayed' | 'provider_run_not_sent'
  | 'client_refused' | 'user_turn_only' | 'unknown_refused' | 'malformed_refused';

const ACCEPTED: ReadonlySet<string> = new Set(['replayed', 'provider_run_replayed', 'provider_run_not_sent']);
const CLASSES: ReadonlySet<string> = new Set([...ACCEPTED, 'client_refused', 'user_turn_only', 'unknown_refused', 'malformed_refused']);

/** Whether an entry of `kind` may be stored with its turn. */
export function isAcceptedClass(kind: StoredItemClass): boolean {
  return ACCEPTED.has(kind);
}

/** A condition on an entry, with the other entries of its turn. */
type Condition = (entry: JsonObject, turn: Turn) => boolean;

const nonEmpty = (value: JsonValue | undefined): value is string => typeof value === 'string' && value !== '';
const providerRunShell = (entry: JsonValue): boolean => isObject(entry) && entry.type === 'shell_call'
  && isObject(entry.environment) && entry.environment.type === 'container_reference' && nonEmpty(entry.call_id);

/** A turn's stored entries, with what a condition reads of the whole turn, read once. */
interface Turn { entries: readonly JsonValue[]; shellIds: Set<string> | null }

/** The call ids of a turn's provider-run shell calls. */
function providerRunShellIds(turn: Turn): Set<string> {
  turn.shellIds ??= new Set(turn.entries.filter(providerRunShell).map((entry) => (entry as JsonObject).call_id as string));
  return turn.shellIds;
}

/**
 * Every `when` the file may give, by its exact text. A tool call the turn
 * holds (tool_use, function_call) is accepted here as a kind; whether it is
 * one of the turn's calls is the pairing check of the caller.
 */
const CONDITIONS: Readonly<Record<string, Condition>> = {
  'it is one of its turn\'s tool calls: the same id, name and input (keys in any order; an empty list input reads as {})': () => true,
  'it holds one of its turn\'s tool calls': () => true,
  'its role, when present, is assistant': (entry) => !Object.hasOwn(entry, 'role') || entry.role === 'assistant',
  'its role is present and is not assistant': (entry) => Object.hasOwn(entry, 'role') && entry.role !== 'assistant',
  'execution is server': (entry) => entry.execution === 'server',
  'execution is not server': (entry) => entry.execution !== 'server',
  'environment.type is container_reference and call_id is a non-empty string': (entry) => providerRunShell(entry),
  'a provider-run shell_call of the same call_id is in the same turn': (entry, turn) => nonEmpty(entry.call_id)
    && providerRunShellIds(turn).has(entry.call_id),
  // Only ever paired with a `when` above: the entries of its kind no other condition took.
  otherwise: () => true,
};

interface Kind { kind: string; class: StoredItemClass; when: Condition | null }
interface AnthropicUnknown { keysAny: string[]; keysTogether: string[][]; stems: string[] }
interface Malformed { structuralKeys: ReadonlySet<string>; typePattern: RegExp | null }
interface Rules {
  anthropic: { kinds: Kind[]; malformed: Malformed; unknown: AnthropicUnknown };
  openai_responses: { kinds: Kind[]; malformed: Malformed };
}

let loaded: Rules | null | undefined;

/** The classification, or null when this package's copy cannot be used. */
function rules(): Rules | null {
  if (loaded !== undefined) return loaded;
  try {
    const bytes = readFileSync(new URL('../stored-item-kinds.json', import.meta.url));
    if (createHash('sha256').update(bytes).digest('hex') !== STORED_ITEM_KINDS_SHA256) return (loaded = null);
    loaded = parse(JSON.parse(bytes.toString('utf8')) as JsonValue);
  } catch {
    loaded = null;
  }
  return loaded;
}

function parse(document: JsonValue): Rules | null {
  if (!isObject(document) || !isObject(document.providers)) return null;
  // The folds and the printable range are fixed here; the file must name the
  // ones applied, so a copy that defines them otherwise is not used.
  if (!isObject(document.folds) || Object.keys(document.folds).sort().join('|') !== 'ascii_lowercase|remove characters outside a-z and 0-9') return null;
  if (!isObject(document.printable_ascii) || document.printable_ascii.from !== 'U+0020' || document.printable_ascii.to !== 'U+007E') return null;
  const anthropic = document.providers.anthropic;
  const openai = document.providers.openai_responses;
  if (!isObject(anthropic) || !isObject(openai)) return null;
  const anthropicKinds = kindsOf(anthropic.kinds);
  const openaiKinds = kindsOf(openai.kinds);
  if (anthropicKinds === null || openaiKinds === null) return null;

  const unknown = anthropic.unknown;
  if (!isObject(unknown) || !isObject(unknown.decision)) return null;
  if (unknown.decision.tool_shaped !== 'unknown_refused' || unknown.decision.otherwise !== 'replayed' || unknown.any_depth !== true
    || unknown.non_ascii_is_tool_shaped !== true) return null;
  if (!sameStrings(unknown.key_fold, ['ascii_lowercase']) || !sameStrings(unknown.type_key_fold, ['ascii_lowercase'])
    || unknown.type_key !== 'type' || !sameStrings(unknown.type_fold, ['ascii_lowercase', 'remove characters outside a-z and 0-9'])) return null;
  const keysAny = strings(unknown.keys_any);
  const stems = strings(unknown.type_stems);
  const keysTogether = Array.isArray(unknown.keys_together) ? unknown.keys_together.map(strings) : null;
  if (keysAny === null || stems === null || keysTogether === null || keysTogether.some((group) => group === null)) return null;
  const anthropicMalformed = malformedOf(anthropic.malformed, true);

  const openaiUnknown = openai.unknown;
  if (!isObject(openaiUnknown) || !isObject(openaiUnknown.decision) || openaiUnknown.decision.any !== 'unknown_refused'
    || !Array.isArray(openaiUnknown.patterns) || openaiUnknown.patterns.length !== 0) return null;
  const openaiMalformed = malformedOf(openai.malformed, false);
  if (anthropicMalformed === null || openaiMalformed === null) return null;

  return {
    anthropic: { kinds: anthropicKinds, malformed: anthropicMalformed, unknown: { keysAny, keysTogether: keysTogether as string[][], stems } },
    openai_responses: { kinds: openaiKinds, malformed: openaiMalformed },
  };
}

function malformedOf(value: JsonValue | undefined, withPattern: boolean): Malformed | null {
  if (!isObject(value) || value.type_key !== 'type' || !sameStrings(value.key_fold, ['ascii_lowercase'])
    || value.keys_and_type_printable_ascii !== true || value.applies_to_every_entry !== true) return null;
  const structural = strings(value.structural_keys);
  if (structural === null) return null;
  if (withPattern !== (value.type_pattern !== undefined)) return null;
  if (withPattern && typeof value.type_pattern !== 'string') return null;
  return { structuralKeys: new Set(structural), typePattern: withPattern ? new RegExp(value.type_pattern as string) : null };
}

function kindsOf(value: JsonValue | undefined): Kind[] | null {
  if (!Array.isArray(value)) return null;
  const kinds: Kind[] = [];
  for (const entry of value) {
    if (!isObject(entry) || typeof entry.kind !== 'string' || typeof entry.class !== 'string' || !CLASSES.has(entry.class)) return null;
    let when: Condition | null = null;
    if (entry.when !== undefined) {
      if (typeof entry.when !== 'string' || !Object.hasOwn(CONDITIONS, entry.when)) return null;
      when = CONDITIONS[entry.when]!;
    }
    kinds.push({ kind: entry.kind, class: entry.class as StoredItemClass, when });
  }
  return kinds;
}

/** The class of each stored entry of one assistant turn, in order. Refused classes send nothing. */
export function classifyStoredEntries(provider: StoredProvider, entries: readonly JsonValue[]): StoredItemClass[] {
  const classification = rules();
  const turn: Turn = { entries, shellIds: null };
  return entries.map((entry) => (classification === null ? 'malformed_refused' : classifyEntry(classification, provider, entry, turn)));
}

/** Whether every stored entry of one assistant turn may be stored with it. */
export function storedEntriesAccepted(provider: StoredProvider, entries: readonly JsonValue[]): boolean {
  return classifyStoredEntries(provider, entries).every(isAcceptedClass);
}

function classifyEntry(classification: Rules, provider: StoredProvider, entry: JsonValue, turn: Turn): StoredItemClass {
  const malformed = classification[provider].malformed;
  if (!isObject(entry) || !Object.hasOwn(entry, 'type') || typeof entry.type !== 'string') return 'malformed_refused';
  const type = entry.type;
  if (!printable(type) || keysMalformed(entry, malformed.structuralKeys)) return 'malformed_refused';
  if (malformed.typePattern !== null && !malformed.typePattern.test(type)) return 'malformed_refused';

  const kinds = classification[provider].kinds.filter((kind) => kind.kind === type);
  // The entries of a kind are read in the file's order; `otherwise` takes
  // what no earlier condition of that kind took.
  for (const kind of kinds) if (kind.when === null || kind.when(entry, turn)) return kind.class;
  if (kinds.length > 0 || provider === 'openai_responses') return 'unknown_refused';
  return toolShaped(entry, classification.anthropic.unknown) ? 'unknown_refused' : 'replayed';
}

/**
 * Whether the entry's own keys make it malformed: a key holding a character
 * outside printable ASCII, two keys that fold alike, or a key that folds to a
 * structural key without being spelled so. Keys inside its values are not read here.
 */
function keysMalformed(entry: JsonObject, structuralKeys: ReadonlySet<string>): boolean {
  const seen = new Set<string>();
  for (const key of Object.keys(entry)) {
    if (!printable(key)) return true;
    const form = fold(key);
    if (seen.has(form) || (structuralKeys.has(form) && key !== form)) return true;
    seen.add(form);
  }
  return false;
}

/** Whether every character of `value` is printable ASCII (U+0020..U+007E). */
function printable(value: string): boolean {
  return /^[\x20-\x7E]*$/.test(value);
}

/** Whether an entry, or any object at any depth inside it, could carry a client call or result. */
function toolShaped(entry: JsonObject, unknown: AnthropicUnknown): boolean {
  const pending: JsonValue[] = [entry];
  while (pending.length > 0) {
    const value = pending.pop()!;
    if (Array.isArray(value)) {
      for (const member of value) pending.push(member);
      continue;
    }
    if (!isObject(value)) continue;
    const keys = new Set<string>();
    for (const [key, member] of Object.entries(value)) {
      // A key, or a type that is a string, outside printable ASCII could name
      // a call or result in a form not compared here: it is tool-shaped.
      if (!printable(key)) return true;
      const form = fold(key);
      keys.add(form);
      if (form === 'type' && typeof member === 'string') {
        if (!printable(member)) return true;
        const folded = fold(member).replace(/[^a-z0-9]/g, '');
        if (unknown.stems.some((stem) => folded.includes(stem))) return true;
      }
      if (member !== undefined) pending.push(member);
    }
    if (unknown.keysAny.some((key) => keys.has(key))) return true;
    if (unknown.keysTogether.some((group) => group.every((key) => keys.has(key)))) return true;
  }
  return false;
}

/** ASCII lower case only: A-Z become a-z and every other character is unchanged. */
function fold(value: string): string {
  return value.replace(/[A-Z]/g, (letter) => letter.toLowerCase());
}

function strings(value: JsonValue | undefined): string[] | null {
  return Array.isArray(value) && value.every((member) => typeof member === 'string') ? value as string[] : null;
}

function sameStrings(value: JsonValue | undefined, expected: readonly string[]): boolean {
  const found = strings(value);
  return found !== null && found.length === expected.length && found.every((member, at) => member === expected[at]);
}

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
