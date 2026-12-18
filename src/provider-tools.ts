import { HarnessError } from './errors.js';
import type { JsonObject, JsonValue } from './json.js';
import type { HostMark } from './prompt-cache.js';

/**
 * Provider tools (tools the provider runs itself, such as Anthropic's
 * `web_fetch`) on a mode, and a run's narrowing of them.
 *
 *  - OFF unless a mode declares them. The harness has no default provider
 *    tool, no version of its own and no list of known types: the mode's
 *    declaration is the only allow-list, and its `type` reaches the client as
 *    declared, for prism-ts and the provider to accept or refuse.
 *  - A declaration is copied to plain data ONCE, when the mode is built. A
 *    host's object is read then and never held, so nothing the host changes
 *    later reaches a request, and every check reads the copy.
 *  - A tool is identified by its `name`, or by its `type` when it has none,
 *    compared exactly. No trimming and no case folding: a near miss is a
 *    different tool, and refused.
 *  - A run names the tools it keeps, nothing more. It cannot pass a
 *    declaration, so it cannot add a tool, change a type or widen an option.
 */
export interface ProviderToolDeclaration {
  readonly type: string;
  readonly name: string | null;
  readonly options: JsonObject;
}

const KEYS = new Set(['type', 'name', 'options']);
const MAX_DEPTH = 32;

/** The same two refusals, in the same words, in every language. */
export const providerToolUndeclared = (name: string): HarnessError => new HarnessError('provider_tool_undeclared',
  `The provider tool [${shownName(name)}] is not declared by this mode. A run may narrow its mode's provider tools, never add one.`);

/** The most characters of a refused name the message repeats. */
export const SHOWN_NAME_LIMIT = 128;

/**
 * The name as the message repeats it. The host chose it, so it is capped at
 * 128 characters (code points, not UTF-16 units), then every C0 and C1
 * control, DEL, line and paragraph separator, bidi control and BOM, and any
 * lone surrogate, is written as `\uXXXX` (lowercase hex): a name can neither
 * forge a log line nor reorder the text around it. The same rule, in the
 * same order, in every language.
 */
function shownName(name: string): string {
  return Array.from(name).slice(0, SHOWN_NAME_LIMIT).join('').replace(
    /[\u0000-\u001f\u007f-\u009f\u061c\u200e\u200f\u2028-\u202e\u2066-\u2069\ufeff]|[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]/g,
    (char) => `\\u${char.charCodeAt(0).toString(16).padStart(4, '0')}`,
  );
}
const malformedOverride = (): HarnessError => new HarnessError('provider_tool_undeclared',
  'A run names the provider tools it keeps as a list of declared tool names.');

/** A mode's declared provider tools, as plain data. A malformed declaration is refused, never ignored. */
export function normaliseProviderTools(mode: string, declared: unknown): ProviderToolDeclaration[] {
  const malformed = (): HarnessError => new HarnessError('mode_malformed',
    `Harness mode [${mode}] declares a malformed provider_tools list: each entry is a type, an optional name and options as a map of plain data.`);
  if (declared === undefined || declared === null) return [];
  if (!Array.isArray(declared)) throw malformed();

  const tools: ProviderToolDeclaration[] = [];
  const seen = new Set<string>();
  for (const entry of declared as unknown[]) {
    if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) throw malformed();
    if (Object.keys(entry).some((key) => !KEYS.has(key))) throw malformed();
    const { type, name = null, options = {} } = entry as { type?: unknown; name?: unknown; options?: unknown };
    if (typeof type !== 'string' || type === '' || (name !== null && (typeof name !== 'string' || name === ''))
      || !isPlainMap(options)
      // The options are spread over `type` and `name`: either key would send
      // a tool other than the one the allow-list matched.
      || Object.prototype.hasOwnProperty.call(options, 'type') || Object.prototype.hasOwnProperty.call(options, 'name')) {
      throw malformed();
    }
    const tool: ProviderToolDeclaration = { type, name, options: plain(options, 0, malformed) as JsonObject };
    const identity = providerToolIdentity(tool);
    if (seen.has(identity)) {
      throw new HarnessError('mode_malformed', `Harness mode [${mode}] declares the provider tool [${identity}] twice.`);
    }
    seen.add(identity);
    tools.push(tool);
  }

  return tools;
}

export function providerToolIdentity(tool: ProviderToolDeclaration): string {
  return tool.name ?? tool.type;
}

/** A run's override, checked at entry: a list of nonempty names, or null for all the mode declares. */
export function requestedProviderTools(names: unknown): string[] | null {
  if (names === null || names === undefined) return null;
  if (!Array.isArray(names) || !names.every((name) => typeof name === 'string' && name !== '')) throw malformedOverride();

  return [...names] as string[];
}

/**
 * The provider tools a run in this mode sends: the mode's, narrowed by the
 * run's names. Each name must be one the mode declares. Fresh copies, in the
 * mode's order, each sent once.
 */
export function providerToolsForRun(declared: readonly ProviderToolDeclaration[], requested: readonly string[] | null): ProviderToolDeclaration[] {
  let kept = declared;
  if (requested !== null) {
    const identities = declared.map(providerToolIdentity);
    for (const name of requested) if (!identities.includes(name)) throw providerToolUndeclared(name);
    kept = declared.filter((tool) => requested.includes(providerToolIdentity(tool)));
  }

  return kept.map((tool) => structuredClone(tool));
}

/**
 * The provider tools a subagent's run sends: its own, kept only where the
 * run that started it sent the SAME tool: the same type, the same name (or
 * both unnamed) and options deep-equal to the parent's (key order aside).
 * Sharing a name is not enough: a tool of another type, or one with other
 * options, under a name the parent kept is a different tool. `kept` is null
 * only for a session no run started (the runtime decides when); then it
 * bounds nothing. Never refused: what the parent did not send is simply not
 * sent, like every other bound miss.
 */
export function providerToolsWithin(tools: readonly ProviderToolDeclaration[], kept: readonly ProviderToolDeclaration[] | null): ProviderToolDeclaration[] {
  return kept === null ? [...tools] : tools.filter((tool) => kept.some((parent) => sameProviderTool(parent, tool)));
}

/** Whether two declarations are the same tool: type, name and options all equal. */
export function sameProviderTool(a: ProviderToolDeclaration, b: ProviderToolDeclaration): boolean {
  return a.type === b.type && a.name === b.name && sameJson(a.options, b.options);
}

/**
 * A stored bound as the runtime reads it: the declarations the starting run
 * sent. Absent or null reads as null (no bound) only where `bounded` is
 * false, a session the runner never started; for a runner child it reads as
 * none at all, so a record saved without one fails closed. A value that does
 * not read as a list of declarations is none at all, too.
 */
export function storedProviderToolBound(value: unknown, bounded: boolean): ProviderToolDeclaration[] | null {
  if (value === undefined || value === null) return bounded ? [] : null;
  if (!Array.isArray(value)) return [];
  try {
    return normaliseProviderTools('stored', value);
  } catch {
    return [];
  }
}

/**
 * The cache marks the provider tools carry: a `cache_control` map in a
 * tool's options is a mark the client sends, at the tools level, ahead of
 * every other. Counted against the four like any host mark.
 */
export function providerToolMarks(tools: readonly ProviderToolDeclaration[]): HostMark[] {
  const marks: HostMark[] = [];
  for (const tool of tools) {
    const control = tool.options.cache_control;
    if (typeof control === 'object' && control !== null && !Array.isArray(control)) {
      marks.push({ at: 'tools', ttl: (control as JsonObject).ttl === '1h' ? '1h' : '5m' });
    }
  }

  return marks;
}

function sameJson(a: JsonValue, b: JsonValue): boolean {
  if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return a === b;
  if (Array.isArray(a) || Array.isArray(b)) {
    return Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((child, index) => sameJson(child, b[index]!));
  }
  const keys = Object.keys(a);

  return keys.length === Object.keys(b).length
    && keys.every((key) => Object.prototype.hasOwnProperty.call(b, key) && sameJson(a[key]!, b[key]!));
}

function isPlainMap(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value) as unknown;

  return prototype === Object.prototype || prototype === null;
}

/**
 * A copy holding only plain data: strings, finite numbers, booleans, null,
 * arrays and plain maps of them. Anything else (a class instance, a function,
 * a bigint, undefined) is refused rather than read later.
 */
function plain(value: unknown, depth: number, malformed: () => HarnessError): JsonValue {
  if (depth > MAX_DEPTH) throw malformed();
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value;
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw malformed();

    return value;
  }
  if (Array.isArray(value)) {
    if (Object.getPrototypeOf(value) !== Array.prototype) throw malformed();

    return Array.from(value, (child: unknown) => plain(child, depth + 1, malformed));
  }
  if (isPlainMap(value)) {
    const copy: JsonObject = {};
    for (const [key, child] of Object.entries(value)) {
      // Assigning `__proto__` would set the copy's prototype instead of a
      // key: an inherited `cache_control` or `name` nobody sees on the wire.
      if (key === '__proto__') throw malformed();
      copy[key] = plain(child, depth + 1, malformed);
    }

    return copy;
  }

  throw malformed();
}
