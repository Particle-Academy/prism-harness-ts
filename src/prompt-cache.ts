import { createHash } from 'node:crypto';
import { HarnessError } from './errors.js';
import type { JsonObject, JsonValue } from './json.js';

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
export interface DroppedMark { mark: 'system' | 'conversation'; reason: string }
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
  const automatic = options.cache_control;
  if (typeof automatic === 'object' && automatic !== null && !Array.isArray(automatic) && Object.keys(automatic).length > 0) {
    marks.push({ at: 'auto', ttl: (automatic as JsonObject).ttl === '1h' ? '1h' : '5m' });
  }

  return marks;
}

/**
 * A sensitive mode's context and conversation never sit before a cache mark.
 * The harness places none after the mode prompt (its conversation mark is
 * off), so a host's mark after it would cache them: refused with
 * `cache_policy_widened`. Only providers the harness marks.
 */
export function refuseSensitiveMarks(providerName: string, sensitive: boolean, host: readonly HostMark[]): void {
  if (!sensitive || !MARK_PROVIDERS.includes(asciiLower(providerName))) return;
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
 * (a server tool's use AND its result block, each kept as an entry whose
 * `data` is the raw block).
 */
const REPLAYED_PROVIDER_LISTS = ['content_blocks', 'thinking_blocks', 'provider_tool_results', 'provider_tool_calls'] as const;

/**
 * A stored row without the STRUCTURAL cache marks of the provider content it
 * replays. A provider's own answer never needs a mark, and one kept there is
 * sent back on every later request: a mark nobody placed, counted by no
 * reader, that can take a request past the provider's limit or put a
 * sensitive mode's conversation before a cache mark. Applied when a row is
 * written and whenever one is read, so rows stored earlier are cleaned too.
 *
 * Removed: a block's own `cache_control`, and every one inside a result's
 * `content` at any depth (a provider-tool result, a `tool_result`, any entry
 * of `provider_tool_results`, whatever its type is called; a block whose
 * `content` is a list, or whose type ends in `_tool_result`, is a result).
 * A provider-tool call entry's `data` block is read the same way. Tool
 * output is the provider's data, never the caller's mark. Nothing else is
 * touched: a tool call's `input` is what the model sent and what ran, and an
 * argument named `cache_control` there is kept byte for byte, as is every
 * other field (a thinking `signature` included). The row is returned as it
 * is when there is nothing to remove.
 */
export function withoutReplayedCacheMarks(message: JsonObject): JsonObject {
  const content = message.additional_content;
  if (typeof content !== 'object' || content === null || Array.isArray(content)) return message;
  let changed: JsonObject | null = null;
  for (const list of REPLAYED_PROVIDER_LISTS) {
    const value = (content as JsonObject)[list];
    if (!Array.isArray(value)) continue;
    const unmarked = value.map(list === 'provider_tool_calls' ? unmarkedCall : unmarkedBlock);
    if (unmarked.every((entry, at) => entry === value[at])) continue;
    changed ??= { ...(content as JsonObject) };
    changed[list] = unmarked;
  }
  return changed === null ? message : { ...message, additional_content: changed };
}

const isBlock = (value: unknown): value is JsonObject => typeof value === 'object' && value !== null && !Array.isArray(value);
const hasOwnMark = (block: JsonObject): boolean => Object.prototype.hasOwnProperty.call(block, 'cache_control');
/**
 * A result: a block whose `content` is a list of blocks, or whose type ends
 * in `_tool_result` (a `web_fetch_tool_result` holds one object). A tool call
 * keeps its arguments in `input`, which is never read here.
 */
const isToolResultBlock = (block: JsonObject): boolean =>
  Array.isArray(block.content) || (typeof block.type === 'string' && block.type.endsWith('_tool_result'));

function withoutOwnMark(block: JsonObject): JsonObject {
  if (!hasOwnMark(block)) return block;
  const { cache_control: _mark, ...rest } = block;
  return rest;
}

/** Every mark inside tool output, at any depth. The same value back when there is none. */
function withoutMarksDeep(value: JsonValue): JsonValue {
  if (Array.isArray(value)) {
    const mapped = value.map(withoutMarksDeep);
    return mapped.every((entry, at) => entry === value[at]) ? value : mapped;
  }
  if (!isBlock(value)) return value;
  let changed = hasOwnMark(value);
  const copy: JsonObject = {};
  for (const [key, child] of Object.entries(value)) {
    if (key === 'cache_control' || child === undefined) continue;
    const mapped = withoutMarksDeep(child);
    if (mapped !== child) changed = true;
    copy[key] = mapped;
  }
  return changed ? copy : value;
}

function unmarkedBlock(value: JsonValue): JsonValue {
  if (!isBlock(value)) return value;
  const block = withoutOwnMark(value);
  if (!isToolResultBlock(block) || block.content === undefined) return block;
  const content = withoutMarksDeep(block.content);
  return content === block.content ? block : { ...block, content };
}

/** A provider-tool call entry: its own mark, and its `data` block read as any other. */
function unmarkedCall(value: JsonValue): JsonValue {
  if (!isBlock(value)) return value;
  const entry = withoutOwnMark(value);
  if (!isBlock(entry.data)) return entry;
  const data = unmarkedBlock(entry.data);
  return data === entry.data ? entry : { ...entry, data };
}
