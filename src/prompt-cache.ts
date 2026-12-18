import { createHash } from 'node:crypto';
import { HarnessError } from './errors.js';
import type { JsonObject, JsonValue } from './json.js';
import type { ProviderDroppedMark } from './events.js';

/**
 * Prompt caching through the harness (G-391.2), as INTENT.
 *
 * The PHP reference decides these shapes (sandbox/g387/g391-2-READY.txt); this
 * port produces the same layout from the same inputs, byte for byte. This
 * package has no provider dependency, so the harness does not write cache
 * hints itself: it hands the layout to the model client on `LlmRequest.layout`
 * and the client maps it (prism-ts cannot write hints yet).
 */

export type CacheTtl = '5m' | '1h';
export type SystemCache = 'off' | CacheTtl;
export type ConversationCache = 'off' | 'on';
export type CacheKeyPolicy = 'off' | 'auto';

const SYSTEM: readonly SystemCache[] = ['off', '5m', '1h'];
const CONVERSATION: readonly ConversationCache[] = ['off', 'on'];
const KEY: readonly CacheKeyPolicy[] = ['off', 'auto'];
const MALFORMED = 'A cache policy is system off|5m|1h, conversation off|on, key off|auto.';

/**
 * What a run may cache at the provider. Default `5m` / `on` / `auto`; a mode
 * flagged `sensitive` defaults `conversation` to `off`. A run may NARROW its
 * mode's policy and never widen it (`cache_policy_widened`).
 */
export class CachePolicy {
  readonly system: SystemCache;
  readonly conversation: ConversationCache;
  readonly key: CacheKeyPolicy;

  constructor(system: SystemCache = '5m', conversation: ConversationCache = 'on', key: CacheKeyPolicy = 'auto') {
    if (!SYSTEM.includes(system) || !CONVERSATION.includes(conversation) || !KEY.includes(key)) {
      throw new HarnessError('mode_malformed', MALFORMED);
    }
    this.system = system;
    this.conversation = conversation;
    this.key = key;
    Object.freeze(this);
  }

  static defaults(sensitive = false): CachePolicy {
    return new CachePolicy('5m', sensitive ? 'off' : 'on', 'auto');
  }

  static off(): CachePolicy {
    return new CachePolicy('off', 'off', 'off');
  }

  /** A declared policy over the defaults. Unknown keys and values are refused, never ignored. */
  static fromConfig(declared: unknown, sensitive = false): CachePolicy {
    if (typeof declared !== 'object' || declared === null || Array.isArray(declared)) throw new HarnessError('mode_malformed', MALFORMED);
    const record = declared as Record<string, unknown>;
    for (const key of Object.keys(record)) {
      if (key !== 'system' && key !== 'conversation' && key !== 'key') throw new HarnessError('mode_malformed', MALFORMED);
    }
    const defaults = CachePolicy.defaults(sensitive);
    const system = record.system ?? defaults.system;
    const conversation = record.conversation ?? defaults.conversation;
    const key = record.key ?? defaults.key;
    if (typeof system !== 'string' || typeof conversation !== 'string' || typeof key !== 'string') throw new HarnessError('mode_malformed', MALFORMED);
    // A sensitive conversation is never written to the provider's cache:
    // declaring it on is refused, not quietly honoured.
    if (sensitive && conversation !== 'off') throw new HarnessError('mode_malformed', 'A sensitive mode may not cache its conversation.');

    return new CachePolicy(system as SystemCache, conversation as ConversationCache, key as CacheKeyPolicy);
  }

  /** This policy narrowed by a run's request; a request wider on any axis is refused. */
  narrowedBy(requested: CachePolicy | null): CachePolicy {
    if (requested === null) return this;
    if (SYSTEM.indexOf(requested.system) > SYSTEM.indexOf(this.system)
      || CONVERSATION.indexOf(requested.conversation) > CONVERSATION.indexOf(this.conversation)
      || KEY.indexOf(requested.key) > KEY.indexOf(this.key)) {
      throw new HarnessError('cache_policy_widened', "A run may narrow its mode's cache policy, never widen it.");
    }

    return requested;
  }

  toArray(): { system: SystemCache; conversation: ConversationCache; key: CacheKeyPolicy } {
    return { system: this.system, conversation: this.conversation, key: this.key };
  }
}

export interface HostMark { at: 'tools' | 'messages' | 'last' | 'auto'; ttl: CacheTtl }
export interface DroppedMark { mark: 'system' | 'conversation'; reason: 'budget' | 'ttl_order' | 'host_automatic' | 'verified_budget' }
export interface SystemBlock { text: string; stable: boolean; cacheTtl: CacheTtl | null }
export interface ContextEntry { text: string; stable: boolean }

/** The layout handed to the model client, the same JSON the reference's `PromptLayout::toArray()` returns. */
export interface PromptLayoutShape {
  cache: { system: SystemCache; conversation: ConversationCache; key: CacheKeyPolicy };
  contextPosition: 'conversation' | 'system_block' | 'system_prompt';
  systemBlocks: SystemBlock[];
  contextMessages: Array<{ role: 'system'; content: string }>;
  conversationMark: boolean;
  promptCacheKey: string | null;
  prefixDigest: string;
  dropped: DroppedMark[];
}

/** Anthropic's four, and which providers the harness marks. */
export const CACHE_MARK_LIMIT = 4;
const MARK_PROVIDERS = ['anthropic'];
const CONVERSATION_PROVIDERS = ['mistral', 'openai'];
const KEY_PROVIDERS = ['mistral', 'openai'];

const rank = (ttl: CacheTtl): number => (ttl === '1h' ? 2 : 1);

/**
 * Where the harness may put its own breakpoints given the host's: B1 on
 * system block #1, B2 as Anthropic's automatic mark. The host's marks count
 * first; the harness drops its OWN, conversation before system, and never
 * a host's. See the reference's `CacheBreakpoints::plan()`.
 */
export function planBreakpoints(provider: string, policy: CachePolicy, host: readonly HostMark[], hasSystemBlock: boolean): { system: CacheTtl | null; conversation: boolean; dropped: DroppedMark[] } {
  const dropped: DroppedMark[] = [];
  if (!MARK_PROVIDERS.includes(provider)) return { system: null, conversation: false, dropped: [] };
  let system: CacheTtl | null = policy.system !== 'off' && hasSystemBlock ? policy.system : null;
  let conversation = policy.conversation === 'on';

  if (conversation) {
    for (const mark of host) {
      if (mark.at === 'auto') {
        conversation = false;
        dropped.push({ mark: 'conversation', reason: 'host_automatic' });
        break;
      }
      if (mark.at === 'last' && mark.ttl !== '5m') {
        conversation = false;
        dropped.push({ mark: 'conversation', reason: 'ttl_order' });
        break;
      }
    }
  }
  if (system !== null) {
    for (const mark of host) {
      const before = mark.at === 'tools';
      if ((before && rank(mark.ttl) < rank(system)) || (!before && rank(mark.ttl) > rank(system))) {
        system = null;
        dropped.push({ mark: 'system', reason: 'ttl_order' });
        break;
      }
    }
  }
  let own = (system !== null ? 1 : 0) + (conversation ? 1 : 0);
  if (host.length + own > CACHE_MARK_LIMIT && conversation) {
    conversation = false;
    own--;
    dropped.push({ mark: 'conversation', reason: 'budget' });
  }
  if (host.length + own > CACHE_MARK_LIMIT && system !== null) {
    system = null;
    dropped.push({ mark: 'system', reason: 'budget' });
  }

  return { system, conversation, dropped };
}

/**
 * The marks a mode's provider options already ask for: `tool_result_cache_type`
 * (counted whether or not the request holds a tool result, so the count never
 * falls short of the wire) and a top-level `cache_control`. This port has no
 * request objects and no provider mapping: it cannot see a mark the client or
 * a custom provider adds only inside its own mapping, and the client that
 * builds the body must count any such mark against the same four. Replayed
 * provider content carries none (withoutReplayedCacheMarks).
 */
export function hostMarksFromOptions(options: Readonly<JsonObject>): HostMark[] {
  const marks: HostMark[] = [];
  const toolResult = options.tool_result_cache_type;
  if (typeof toolResult === 'string' && toolResult !== '') marks.push({ at: 'messages', ttl: '5m' });
  const automatic: unknown = options.cache_control;
  if (isHostMark(automatic)) marks.push({ at: 'auto', ttl: ttlOf(automatic) === '1h' ? '1h' : '5m' });

  return marks;
}

/**
 * Whether a host's `cache_control` option holds a mark, read by its shape and
 * never by its value type: a plain object with any key, a Map with any entry,
 * and any other object (a class instance or a wrapper, whatever it exposes),
 * since a client that serialises it may send a mark. A list or a scalar holds
 * none.
 */
function isHostMark(value: unknown): value is object {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  if (value instanceof Map) return value.size > 0;
  const prototype: unknown = Object.getPrototypeOf(value);
  if (prototype === Object.prototype || prototype === null) return Object.keys(value).length > 0;
  return true;
}

/** A mark's `ttl`, read from a Map entry or an own data property: never through a getter. */
function ttlOf(mark: object): unknown {
  if (mark instanceof Map) return mark.get('ttl');
  return Object.getOwnPropertyDescriptor(mark, 'ttl')?.value;
}

/**
 * A sensitive mode's context and conversation never sit before a cache mark.
 * The harness places none after the mode prompt (its conversation mark is
 * off), so a host's mark after it would cache them: refused with
 * `cache_policy_widened`. Read from the request's shape for every provider,
 * never from the provider's name: a provider registered under any name may
 * send the mark.
 */
export function refuseSensitiveMarks(_providerName: string, sensitive: boolean, host: readonly HostMark[]): void {
  if (!sensitive) return;
  if (host.some((mark) => mark.at !== 'tools')) {
    throw new HarnessError('cache_policy_widened', "A sensitive mode's context and conversation may not sit before a cache mark; remove the host's cache marks after the system prompt from this mode.");
  }
}

// ASCII only, as PHP 8's strtolower(): toLowerCase() would fold the Kelvin
// sign to 'k' and hash a different key than the reference.
const asciiLower = (text: string): string => text.replace(/[A-Z]/g, (char) => char.toLowerCase());

/** PHP trim()'s default set, spelled out so the three languages skip the same contexts. */
const PHP_TRIM = new Set([' ', '\t', '\n', '\r', '\0', '\x0B']);
const blank = (text: string): boolean => [...text].every((char) => PHP_TRIM.has(char));

/**
 * Length-prefixed fields, not JSON, so the three languages hash the same bytes
 * without agreeing on a JSON escaper.
 */
function fields(values: readonly string[]): Buffer {
  return Buffer.concat(values.flatMap((value) => {
    const bytes = Buffer.from(value, 'utf8');
    return [Buffer.from(`${bytes.length}:`, 'utf8'), bytes];
  }));
}

/**
 * The prompt-cache key, sent to the provider as `prompt_cache_key`. Built only
 * from what every participant of the mode shares: provider, model, the tool
 * NAMES in order and the mode prompt. Never a session, participant, actor,
 * agent, thread, tenant or secret, and never Stable context (a host may
 * declare per-user text Stable). See the reference's `PromptLayout::keyFor()`.
 */
export function promptCacheKey(provider: string, model: string, base: string, toolNames: readonly string[], policy: CachePolicy): string | null {
  if (policy.key !== 'auto' || !KEY_PROVIDERS.includes(provider)) return null;
  const hash = createHash('sha256').update(fields(['prism-harness/prompt-cache-key/v1', provider, model, String(toolNames.length), ...toolNames, base])).digest('hex');

  return `phk1_${hash.slice(0, 32)}`;
}

/** The digest of the cached prefix up to B1. Local only: never sent, never text. */
export function prefixDigest(provider: string, model: string, toolNames: readonly string[], first: string): string {
  return createHash('sha256').update(fields(['prism-harness/prompt-prefix/v1', provider, model, String(toolNames.length), ...toolNames, first])).digest('hex');
}

/**
 * How one run's request is laid out for the provider's prompt cache.
 *
 * Volatile context is NEVER trailing user text: a system message after the
 * newest user message (`conversation`, OpenAI and Mistral) or a separate
 * system block after the cached one (`system_block`, Anthropic until its core
 * takes a system message in `messages`). `system_prompt` is the opt-back.
 */
export function buildPromptLayout(
  providerName: string,
  model: string,
  base: string,
  contexts: readonly ContextEntry[],
  policy: CachePolicy,
  toolNames: readonly string[],
  hostMarks: readonly HostMark[],
  position: 'conversation' | 'system_prompt',
  newUserTurn: boolean,
  sensitive = false,
): PromptLayoutShape {
  const provider = asciiLower(providerName);
  // A sensitive conversation is never cached, however the policy was built (a
  // mode constructed directly skips the declaration check).
  if (sensitive && policy.conversation !== 'off') policy = new CachePolicy(policy.system, 'off', policy.key);
  const stable: string[] = [];
  const volatile: string[] = [];
  const all = base === '' ? [] : [base];
  for (const context of contexts) {
    if (blank(context.text)) continue;
    all.push(context.text);
    // Stable only by an explicit `true`, and never in a sensitive mode:
    // Stable text joins block #1, under the system mark.
    ((context.stable as unknown) === true && !sensitive ? stable : volatile).push(context.text);
  }
  refuseSensitiveMarks(provider, sensitive, hostMarks);
  const key = promptCacheKey(provider, model, base, toolNames, policy);

  if (position === 'system_prompt') {
    const text = all.join('\n\n');
    const marked = volatile.length === 0;
    const plan = planBreakpoints(provider, policy, hostMarks, text !== '' && marked);

    return {
      cache: policy.toArray(),
      contextPosition: 'system_prompt',
      systemBlocks: text === '' ? [] : [{ text, stable: marked, cacheTtl: plan.system }],
      contextMessages: [],
      conversationMark: plan.conversation,
      promptCacheKey: key,
      prefixDigest: prefixDigest(provider, model, toolNames, marked ? text : ''),
      dropped: plan.dropped,
    };
  }

  const first = [...(base === '' ? [] : [base]), ...stable].join('\n\n');
  const placement = CONVERSATION_PROVIDERS.includes(provider) && newUserTurn ? 'conversation' : 'system_block';
  const plan = planBreakpoints(provider, policy, hostMarks, first !== '');
  const systemBlocks: SystemBlock[] = first === '' ? [] : [{ text: first, stable: true, cacheTtl: plan.system }];
  const joined = volatile.join('\n\n');
  const contextMessages: Array<{ role: 'system'; content: string }> = [];
  if (joined !== '') {
    if (placement === 'conversation') contextMessages.push({ role: 'system', content: joined });
    else systemBlocks.push({ text: joined, stable: false, cacheTtl: null });
  }

  return {
    cache: policy.toArray(),
    contextPosition: placement,
    systemBlocks,
    contextMessages,
    conversationMark: plan.conversation,
    promptCacheKey: key,
    prefixDigest: prefixDigest(provider, model, toolNames, first),
    dropped: plan.dropped,
  };
}

/**
 * Where a client inserts `contextMessages` in `messages`: right after the
 * LAST user message, only for the `conversation` position. Null otherwise.
 */
export function contextIndex(layout: PromptLayoutShape, messages: readonly JsonObject[]): number | null {
  if (layout.contextPosition !== 'conversation' || layout.contextMessages.length === 0) return null;
  for (let index = messages.length - 1; index >= 0; index--) {
    if (messages[index]?.type === 'user') return index + 1;
  }

  return null;
}

/**
 * The stored provider lists a row replays to the provider: Anthropic's
 * content and thinking blocks, provider-tool results, and provider-tool calls
 * (a server tool's use and its result, each an entry whose `data` is the raw
 * block).
 */
const REPLAYED_PROVIDER_LISTS = ['content_blocks', 'thinking_blocks', 'provider_tool_results', 'provider_tool_calls'] as const;

/**
 * A stored row without the cache marks of the provider content it replays. A
 * provider's own answer never needs a mark, and one kept there is sent back
 * on every later request: a mark nobody placed, counted by no reader, that
 * can take a request past the provider's limit or put a sensitive mode's
 * conversation before a cache mark. Applied when a row is written and
 * whenever one is read, so rows stored earlier are cleaned too.
 *
 * Removed: each block's own `cache_control`; every one at any depth in a
 * block's `content` (a list or an object); every one anywhere in a tool
 * result (a block carrying `tool_use_id`, or whose type is `tool_result` or
 * ends in `_tool_result`) and in every `provider_tool_results` entry,
 * whatever it is called; and the same in a list of blocks nested in either
 * list. Every `provider_tool_calls` entry is cleaned the same way as a
 * `provider_tool_results` entry: every mark at any depth, its `data` and
 * every other field alike. The key in any ASCII case is a mark (a decoder that ignores case
 * reads `Cache_Control` as one). Nothing else changes, byte for byte: a tool
 * call's `input` (a `*_use` block's) is replayed exactly as the call ran
 * wherever it sits, a thinking block keeps the signature its provider made
 * over it, data outside a block's content (a citation) is kept, and an
 * object left with no keys is still an object. The row is returned as it is
 * when there is nothing to remove.
 *
 * Walked with a stack of its own, never by recursion: a stored row nested
 * deeper than the call stack is read like any other.
 *
 * @throws TypeError when the content refers to itself (it could not be stored).
 */
export function withoutReplayedCacheMarks(message: JsonObject): JsonObject {
  const content = message.additional_content;
  if (!isBlock(content)) return message;
  let changed: JsonObject | null = null;
  for (const list of REPLAYED_PROVIDER_LISTS) {
    const value = content[list];
    if (!Array.isArray(value)) continue;
    // Every provider_tool_results entry is a provider's tool result, whatever it is called,
    // and every provider_tool_calls entry is the provider's own, its data and every other field.
    const cleaned = unmarked(value, list === 'content_blocks' || list === 'thinking_blocks' ? 'block' : 'deep');
    if (cleaned === value) continue;
    changed ??= { ...content };
    changed[list] = cleaned;
  }
  return changed === null ? message : { ...message, additional_content: changed };
}

const isBlock = (value: unknown): value is JsonObject => typeof value === 'object' && value !== null && !Array.isArray(value);
const isContainer = (value: unknown): value is JsonObject | JsonValue[] => typeof value === 'object' && value !== null;

/**
 * Whether `key` is the mark key in any ASCII case (`Cache_Control` too): a
 * decoder that matches keys without regard to case reads any of them as the
 * mark, so each is removed where the mark is, as the core removes it. A-Z
 * alone is lowered; a key holding anything else is data.
 */
function isMarkKey(key: string): boolean {
  if (key.length !== 13) return false;
  let lowered = '';
  for (let at = 0; at < key.length; at += 1) {
    const code = key.charCodeAt(at);
    lowered += String.fromCharCode(code >= 0x41 && code <= 0x5a ? code + 0x20 : code);
  }
  return lowered === 'cache_control';
}

/** A tool call (a `*_use` block): its `input` is kept as the call ran. */
const isToolCall = (block: JsonObject): boolean => typeof block.type === 'string' && block.type.endsWith('_use');

/** A tool result, whatever its type is called: it answers a call, or is typed as a result. */
const isToolResult = (block: JsonObject): boolean => Object.hasOwn(block, 'tool_use_id')
  || (typeof block.type === 'string' && (block.type === 'tool_result' || block.type.endsWith('_tool_result')));

/**
 * How a value is cleaned: `deep` removes every mark at any depth (a tool
 * call's `input` kept); `block` is a replayed block, which loses its own mark
 * and every one in its `content`, and is cleaned `deep` when it is a tool
 * result; a list in either way has each entry cleaned the same way.
 */
type Way = 'deep' | 'block';

interface Frame {
  readonly source: JsonObject | JsonValue[];
  readonly entries: ReadonlyArray<readonly [string, JsonValue]>;
  readonly way: Way;
  /** Where this value sits in its parent. */
  readonly key: string;
  /** A `block`-way object that is not a tool result: only its own mark and its `content` are cleaned. */
  readonly onlyContent: boolean;
  readonly keepInput: boolean;
  readonly kept: Array<readonly [string, JsonValue]>;
  at: number;
  changed: boolean;
}

function frameOf(source: JsonObject | JsonValue[], way: Way, key: string): Frame {
  const entries: Array<readonly [string, JsonValue]> = Array.isArray(source)
    ? source.map((value, index) => [String(index), value] as const)
    : Object.entries(source) as Array<readonly [string, JsonValue]>;
  const object = !Array.isArray(source);
  const resolved: Way = object && way === 'block' && isToolResult(source) ? 'deep' : way;
  return {
    source, entries, way: resolved, key,
    onlyContent: object && resolved === 'block',
    keepInput: object && isToolCall(source),
    kept: [], at: 0, changed: false,
  };
}

function rebuilt(frame: Frame): JsonValue {
  if (Array.isArray(frame.source)) return frame.kept.map(([, value]) => value);
  const out: JsonObject = {};
  // Defined, not assigned: a key named `__proto__` stays a key.
  for (const [key, value] of frame.kept) Object.defineProperty(out, key, { value, enumerable: true, writable: true, configurable: true });
  return out;
}

/** `value` cleaned the `way` given; the same value when nothing is removed. */
function unmarked(value: JsonValue, way: Way): JsonValue {
  if (!isContainer(value)) return value;
  const onPath = new Set<object>([value]);
  const stack: Frame[] = [frameOf(value, way, '')];
  for (;;) {
    const frame = stack[stack.length - 1]!;
    if (frame.at < frame.entries.length) {
      const [key, child] = frame.entries[frame.at]!;
      frame.at += 1;
      const object = !Array.isArray(frame.source);
      if (object && isMarkKey(key)) {
        frame.changed = true;
        continue;
      }
      // Kept as it is: a tool call's input, and what a plain block holds outside its content.
      const descend = isContainer(child) && !(frame.keepInput && key === 'input') && !(frame.onlyContent && key !== 'content');
      if (!descend) {
        frame.kept.push([key, child]);
        continue;
      }
      if (onPath.has(child)) throw new TypeError('Replayed provider content refers to itself.');
      onPath.add(child);
      // A plain block's content is cleaned deep; a list keeps its way, as does a deep value.
      stack.push(frameOf(child, frame.onlyContent ? 'deep' : frame.way, key));
      continue;
    }
    stack.pop();
    onPath.delete(frame.source);
    const result = frame.changed ? rebuilt(frame) : frame.source;
    const parent = stack[stack.length - 1];
    if (parent === undefined) return result;
    if (result !== frame.source) parent.changed = true;
    parent.kept.push([frame.key, result]);
  }
}

/**
 * What core reports it dropped from a request (prism-ts's `CacheMarkReport`
 * list), as the event carries it: each mark with core's keys only, in core's
 * order for its kind (`{origin, reason, type, id, step}` for a mark from tool
 * output, `{origin, location, reason, step}` for a breakpoint), so nothing
 * else a client passes on, tool output included, reaches a listener.
 *
 * Codes only, as the reference does: `type`, `id` and `location` come from a
 * replayed row, so each is kept only when it is a code (letters, digits,
 * `_ . : -`, 1 to 128 of them) and is null otherwise; a mark whose `origin`
 * or `reason` is not a code, or whose `step` is not a whole number of at
 * least 0, is left out. A missing `step` is 0, as core delivers it. Never
 * throws: it runs inside core's send, where a throw would stop the request.
 */
export function providerDroppedMarks(dropped: unknown): ProviderDroppedMark[] {
  const marks: ProviderDroppedMark[] = [];
  if (!Array.isArray(dropped)) return marks;
  for (const entry of dropped as unknown[]) {
    try {
      const mark = providerDroppedMark(entry);
      if (mark !== null) marks.push(mark);
    } catch {
      // A value whose reads throw is not core's mark.
    }
  }
  return marks;
}

function providerDroppedMark(entry: unknown): ProviderDroppedMark | null {
  if (typeof entry !== 'object' || entry === null || Array.isArray(entry)) return null;
  const read = (key: string): unknown => (Object.hasOwn(entry, key) ? (entry as Record<string, unknown>)[key] : undefined);
  const code = (key: string): string | null => dropCode(read(key));
  const given = read('step');
  const step = given === undefined ? 0 : (Number.isSafeInteger(given) && (given as number) >= 0 ? given as number : null);
  const origin = code('origin'), reason = code('reason');
  if (origin === null || reason === null || step === null) return null;
  if (origin === 'tool_output') return { origin, reason, type: code('type'), id: code('id'), step };
  return { origin, location: code('location'), reason, step };
}

const DROP_CODE = /^[A-Za-z0-9_.:-]{1,128}$/;

/** `value` when it is a code (as a block type or a tool call id is), otherwise null. */
function dropCode(value: unknown): string | null {
  return typeof value === 'string' && DROP_CODE.test(value) ? value : null;
}
