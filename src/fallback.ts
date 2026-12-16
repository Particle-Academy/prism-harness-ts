import { HarnessError } from './errors.js';
import type { JsonObject, JsonValue } from './json.js';
import { isJsonObject } from './json.js';

/**
 * G-391.6 B: sequential provider fallback, explicit lists only.
 *
 * The shape is the PHP reference's (prism-harness `Fallback\*`), byte for
 * byte where it is wire, event or config shape. What differs is structural:
 * this runtime calls a host `LlmClient` rather than a provider, so a binding
 * reaches the client as `LlmRequest.provider` / `model`, and the host client
 * resolves that provider's own credentials. A key never follows a hop.
 */

/** The identifier rule, spelled identically in all three languages. No trim, no case fold. */
export const FALLBACK_IDENTIFIER = /^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$/;

/** The most bindings one mode may list. */
export const MAX_FALLBACK_BINDINGS = 8;

/** Where an assistant step records the binding that answered it. Read by no provider map. */
export const ANSWERED_BY = 'harness_answered_by';

/** The keys of an assistant step's additional_content that are the harness's own, kept on every copy. */
const OWN_KEYS: readonly string[] = [ANSWERED_BY, 'structured'];

export type FallbackReason = 'rate_limited' | 'overloaded' | 'server_error' | 'connection' | 'stalled';

/**
 * One provider/model a run may be answered by. Compared EXACTLY, field by
 * field: a near-miss name is a different binding, and a different binding is
 * one the host did not list (the shape of G-36).
 *
 * `account` names the rate-limit window the binding draws on. It never
 * selects credentials, and it is never sent to the client.
 */
export class FallbackBinding {
  readonly provider: string;
  readonly model: string;
  readonly account: string | null;

  constructor(provider: string, model: string, account: string | null = null) {
    for (const [field, value] of [['provider', provider], ['model', model], ['account', account]] as const) {
      if (field === 'account' && value === null) continue;
      if (typeof value !== 'string' || !FALLBACK_IDENTIFIER.test(value)) {
        throw new TypeError(`A fallback binding declares a malformed ${field}.`);
      }
    }
    this.provider = provider;
    this.model = model;
    this.account = account;
    Object.freeze(this);
  }

  equals(other: FallbackBinding): boolean {
    return this.provider === other.provider && this.model === other.model && this.account === other.account;
  }

  /** The limit windows this binding draws on: per account and provider. */
  windowKey(): string {
    return `${this.account ?? ''}\n${this.provider}`;
  }

  /** The wire form: account always present. */
  toJSON(): { provider: string; model: string; account: string | null } {
    return { provider: this.provider, model: this.model, account: this.account };
  }

  /** A declared or stored binding, read strictly; null when it is not one. */
  static fromJson(value: unknown): FallbackBinding | null {
    if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
    if (Object.getPrototypeOf(value) !== Object.prototype && Object.getPrototypeOf(value) !== null) return null;
    const keys = Object.keys(value);
    if (keys.some((key) => key !== 'provider' && key !== 'model' && key !== 'account')) return null;
    const { provider, model, account } = value as Record<string, unknown>;
    if (typeof provider !== 'string' || typeof model !== 'string') return null;
    if (account !== undefined && account !== null && typeof account !== 'string') return null;
    try {
      return new FallbackBinding(provider, model, (account as string | null | undefined) ?? null);
    } catch {
      return null;
    }
  }
}

/**
 * A mode's (or a run's) `fallback` declaration, read strictly. Refused, never
 * ignored, when malformed: a list that quietly read as empty would leave a mode
 * its author believes is protected with no fallback at all.
 *
 * @throws TypeError naming `fallback`
 */
export function parseFallback(declared: unknown, label: string): FallbackBinding[] {
  const list = declared ?? [];
  const message = `${label} declares a malformed fallback list: expected a list of up to ${MAX_FALLBACK_BINDINGS} {provider, model, account?} entries, no duplicates.`;
  if (!Array.isArray(list) || list.length > MAX_FALLBACK_BINDINGS) throw new TypeError(message);
  const bindings: FallbackBinding[] = [];
  for (const entry of list) {
    const binding = FallbackBinding.fromJson(entry);
    if (binding === null || bindings.some((seen) => seen.equals(binding))) throw new TypeError(message);
    bindings.push(binding);
  }

  return bindings;
}

/**
 * The run's chain: the mode's bindings, in the MODE's order, that the run's
 * list also names. Null keeps the mode's list; an empty list turns fallback
 * off. A run-listed binding the mode lacks is never called. The primary is
 * never in the chain.
 */
export function narrowedChain(mode: readonly FallbackBinding[], run: readonly FallbackBinding[] | null, primary: FallbackBinding): FallbackBinding[] {
  return mode.filter((binding) => !binding.equals(primary) && (run === null || run.some((allowed) => allowed.equals(binding))));
}

/**
 * An availability failure a host client throws (G-391.6): the one kind of
 * failure a run may fall back on. Exported so a client can say so exactly;
 * the classifier ALSO reads a numeric `status` / `statusCode` property (an
 * HTTP client's own error) by the same status rule.
 */
export class ProviderUnavailable extends Error {
  readonly kind: Exclude<FallbackReason, 'stalled'>;
  readonly status: number | null;
  /** Seconds the provider asked to wait (a 429's retry-after), when it said. */
  readonly retryAfter: number | null;
  /** The windows the failure reported (a 429's headers or body). */
  readonly rateLimits: readonly RateLimitWindow[];

  constructor(kind: Exclude<FallbackReason, 'stalled'>, options: { status?: number | null; retryAfter?: number | null; rateLimits?: readonly RateLimitWindow[]; message?: string; cause?: unknown } = {}) {
    if (kind !== 'rate_limited' && kind !== 'overloaded' && kind !== 'server_error' && kind !== 'connection') {
      throw new TypeError('A ProviderUnavailable kind is rate_limited, overloaded, server_error or connection.');
    }
    super(options.message ?? `The provider is unavailable (${kind}).`, options.cause === undefined ? undefined : { cause: options.cause });
    this.name = 'ProviderUnavailable';
    this.kind = kind;
    this.status = options.status ?? null;
    this.retryAfter = options.retryAfter ?? null;
    this.rateLimits = options.rateLimits ?? [];
  }
}

/** How far down a `cause` chain the classifier reads. */
const DEPTH = 8;

/** Node / undici codes that mean the connection failed before any answer (never a timeout). */
const CONNECTION_CODES: ReadonlySet<string> = new Set([
  'ECONNREFUSED', 'ECONNRESET', 'ENOTFOUND', 'EAI_AGAIN', 'EPIPE', 'EHOSTUNREACH', 'ENETUNREACH', 'ENETDOWN', 'EHOSTDOWN',
  'UND_ERR_SOCKET', 'UND_ERR_CLOSED',
]);

/** Codes, names and texts that mean a deadline ran out: never a trigger (G-430 composes). */
const DEADLINE_CODES: ReadonlySet<string> = new Set(['step_deadline_exceeded', 'stream_deadline_exceeded', 'ETIMEDOUT', 'ESOCKETTIMEDOUT', 'UND_ERR_CONNECT_TIMEOUT', 'UND_ERR_HEADERS_TIMEOUT', 'UND_ERR_BODY_TIMEOUT']);
const DEADLINE_NAMES: ReadonlySet<string> = new Set(['AbortError', 'TimeoutError']);
const TIMEOUT_TEXT = /\bcURL error 28\b|timed out/i;

/** The one status rule, the same in every language. */
export function statusReason(status: number): FallbackReason | null {
  if (status === 429) return 'rate_limited';
  if (status === 529) return 'overloaded';
  if (status >= 500 && status <= 599) return 'server_error';

  return null;
}

/**
 * Whether a failed client call is an AVAILABILITY failure, and which one;
 * null when it is not (G-391.6 B4). Walks the error and its `cause`s, depth
 * at most 8.
 *
 * NEVER a trigger, anywhere in the chain: a refusal (`code ===
 * 'response_refused'`), any HarnessError (budget, cancel, lock, parked
 * elsewhere), or a deadline (`step_deadline_exceeded`,
 * `stream_deadline_exceeded`, an AbortError / TimeoutError, a timeout
 * code, or a connection failure whose text says it timed out: the call may
 * have reached the provider and may still bill). Failing over on a refusal
 * would make fallback a way around a provider's safety decision.
 *
 * Otherwise the first own reason found: a `ProviderUnavailable`'s kind; a
 * numeric `status` / `statusCode` (429 rate_limited, 529 overloaded, other
 * 5xx server_error); a Node connection code. Everything else, every 4xx
 * included, is null.
 */
export function classifyAvailability(failure: unknown): FallbackReason | null {
  let reason: FallbackReason | null = null;
  let at: unknown = failure;
  for (let depth = 0; at !== null && at !== undefined && depth < DEPTH; depth += 1) {
    if (typeof at !== 'object') break;
    if (never(at)) return null;
    reason ??= own(at);
    at = read(at, 'cause');
  }

  return reason;
}

/** The retry-after (seconds) and windows a failure carries, from the first carrier in its chain. */
export function rateLimitDetails(failure: unknown): { retryAfter: number | null; rateLimits: RateLimitWindow[] } {
  let at: unknown = failure;
  for (let depth = 0; at !== null && at !== undefined && typeof at === 'object' && depth < DEPTH; depth += 1) {
    const retry = read(at, 'retryAfter');
    const limits = read(at, 'rateLimits');
    if ((typeof retry === 'number' && Number.isFinite(retry) && retry > 0) || Array.isArray(limits)) {
      return { retryAfter: typeof retry === 'number' && Number.isFinite(retry) && retry > 0 ? Math.ceil(retry) : null, rateLimits: windowsFrom(limits) };
    }
    at = read(at, 'cause');
  }

  return { retryAfter: null, rateLimits: [] };
}

/** A property read that cannot throw (a getter a host error carries). */
function read(value: object, key: string): unknown {
  try {
    return (value as Record<string, unknown>)[key];
  } catch {
    return undefined;
  }
}

function never(at: object): boolean {
  if (at instanceof HarnessError) return true;
  const code = read(at, 'code');
  if (code === 'response_refused') return true;
  if (typeof code === 'string' && DEADLINE_CODES.has(code)) return true;
  const name = read(at, 'name');
  if (typeof name === 'string' && DEADLINE_NAMES.has(name)) return true;
  if (connectionFailure(at)) {
    const message = read(at, 'message');
    if (typeof message === 'string' && TIMEOUT_TEXT.test(message)) return true;
  }

  return false;
}

function connectionFailure(at: object): boolean {
  if (at instanceof ProviderUnavailable) return at.kind === 'connection';
  const code = read(at, 'code');

  return typeof code === 'string' && CONNECTION_CODES.has(code);
}

function own(at: object): FallbackReason | null {
  if (at instanceof ProviderUnavailable) return at.kind;
  for (const key of ['status', 'statusCode']) {
    const status = read(at, key);
    if (typeof status === 'number' && Number.isInteger(status)) return statusReason(status);
  }
  if (connectionFailure(at)) return 'connection';

  return null;
}

/**
 * One rate-limit window a provider reported. `resetsAt` is unix seconds,
 * null when the provider did not say.
 */
export interface RateLimitWindow {
  name: string;
  limit: number | null;
  remaining: number | null;
  resetsAt: number | null;
}

function windowsFrom(value: unknown): RateLimitWindow[] {
  if (!Array.isArray(value)) return [];
  const number = (entry: unknown): number | null => (typeof entry === 'number' && Number.isFinite(entry) ? entry : null);

  return value.flatMap((entry: unknown) => {
    if (typeof entry !== 'object' || entry === null) return [];
    const name = read(entry, 'name');
    if (typeof name !== 'string' || name === '') return [];

    return [{ name, limit: number(read(entry, 'limit')), remaining: number(read(entry, 'remaining')), resetsAt: number(read(entry, 'resetsAt')) }];
  });
}

/**
 * What this runtime has READ about each (account, provider)'s rate-limit
 * windows, fed from responses and 429s. The binding's headroom is its
 * TIGHTEST known window: one known window at zero makes it exhausted until
 * that window resets.
 *
 * A WINDOW NEVER READ IS UNKNOWN, NEVER FULL (Tynn #1070). A window whose
 * reset has passed is forgotten, and reads unknown again. The clock is
 * injected (unix seconds).
 */
export class LimitWindows {
  /** The window a 429 with no readable windows records. */
  static readonly RETRY_AFTER = 'retry_after';

  /** How long a 429 that names no reset holds its window, in seconds. */
  static readonly DEFAULT_RETRY_SECONDS = 60;

  readonly #windows = new Map<string, Map<string, { limit: number | null; remaining: number | null; resetsAt: number | null }>>();
  readonly #clock: () => number;

  constructor(clock: () => number = () => Math.floor(Date.now() / 1000)) {
    this.#clock = clock;
  }

  now(): number {
    return Math.floor(this.#clock());
  }

  /**
   * Whose windows these are: the binding's account label, its provider, and
   * the base URL that provider is configured with (null: none known). Two
   * tenants on one provider name with different endpoints never share a
   * window; two on one endpoint share one unless the host sets `account`.
   */
  static keyOf(binding: FallbackBinding, baseUrl: string | null): string {
    return `${binding.windowKey()}\n${baseUrl ?? ''}`;
  }

  /** Record windows read from a response or a 429 (`limited`: the binding is full now, whatever the windows say). */
  observe(binding: FallbackBinding, limits: readonly RateLimitWindow[], limited = false, retryAfter: number | null = null, baseUrl: string | null = null): void {
    const key = LimitWindows.keyOf(binding, baseUrl);
    const now = this.now();
    const windows = this.#windows.get(key) ?? new Map();
    let empty = false;
    for (const limit of windowsFrom(limits)) {
      const remaining = limit.remaining === null ? null : Math.max(0, limit.remaining);
      // A window read EMPTY that never says when it resets holds for the
      // default retry time, then is read again: never forever.
      const resetsAt = limit.resetsAt === null && remaining !== null && remaining <= 0 ? now + LimitWindows.DEFAULT_RETRY_SECONDS : limit.resetsAt;
      windows.set(limit.name, { limit: limit.limit, remaining, resetsAt });
      empty ||= remaining !== null && remaining <= 0;
    }
    if (limited && !empty) {
      windows.set(LimitWindows.RETRY_AFTER, {
        limit: null,
        remaining: 0,
        resetsAt: now + (retryAfter !== null && retryAfter > 0 ? retryAfter : LimitWindows.DEFAULT_RETRY_SECONDS),
      });
    }
    if (windows.size > 0) this.#windows.set(key, windows);
  }

  /** `unknown`, `available` or `exhausted`. */
  state(binding: FallbackBinding, baseUrl: string | null = null): 'unknown' | 'available' | 'exhausted' {
    const windows = this.#windows.get(LimitWindows.keyOf(binding, baseUrl));
    if (windows === undefined) return 'unknown';
    const now = this.now();
    let known = false;
    for (const [name, window] of [...windows]) {
      if (window.resetsAt !== null && window.resetsAt <= now) {
        windows.delete(name);
        continue;
      }
      if (window.remaining === null) continue;
      if (window.remaining <= 0) return 'exhausted';
      known = true;
    }

    return known ? 'available' : 'unknown';
  }

  /** Forget everything read. */
  flush(): void {
    this.#windows.clear();
  }
}

/** Waits between attempts. Injected, so a test never sleeps. */
export interface FallbackTimer {
  wait(milliseconds: number): Promise<void>;
}

export const sleepingTimer: FallbackTimer = {
  wait: (milliseconds) => new Promise((resolve) => { setTimeout(resolve, milliseconds); }),
};

/**
 * The price a binding must have before a run with a chain makes its first
 * call (G-391.6 B3), as the reference validates it: finite, non-negative
 * `inputPerMTok` and `outputPerMTok`; optional cache rates likewise; an
 * optional positive `multiplier`; optional ascending `tiers`; `billing`
 * `reported-complete` or `reported-or-tokens` (OpenRouter: complete only).
 *
 * @throws HarnessError budget_unpriced
 */
export function assertPriced(pricing: unknown, binding: FallbackBinding): void {
  const unpriced = (): HarnessError => new HarnessError('budget_unpriced', 'The capped provider/model needs finite, non-negative input and output prices.');
  const byProvider = isJsonObject(pricing as JsonValue) ? (pricing as JsonObject)[binding.provider] : undefined;
  const price = byProvider !== undefined && isJsonObject(byProvider) && Object.hasOwn(byProvider, binding.model) ? byProvider[binding.model] : undefined;
  if (price === undefined || !isJsonObject(price)) throw unpriced();
  const rate = (value: JsonValue | undefined, optional: boolean): boolean => (optional && (value === undefined || value === null))
    || (typeof value === 'number' && Number.isFinite(value) && value >= 0);
  const rates = (entry: JsonObject): boolean => rate(entry.inputPerMTok, false) && rate(entry.outputPerMTok, false)
    && rate(entry.cacheWritePerMTok, true) && rate(entry.cacheReadPerMTok, true);
  if (!rates(price)) throw unpriced();
  const openrouter = binding.provider.toLowerCase() === 'openrouter';
  const billing = price.billing ?? (openrouter ? 'reported-complete' : 'reported-or-tokens');
  if ((billing !== 'reported-complete' && billing !== 'reported-or-tokens') || (openrouter && billing !== 'reported-complete')) throw unpriced();
  const multiplier = price.multiplier ?? 1;
  if (typeof multiplier !== 'number' || !Number.isFinite(multiplier) || multiplier <= 0) throw unpriced();
  const tiers = price.tiers ?? [];
  if (!Array.isArray(tiers)) throw unpriced();
  let previous = -1;
  for (const tier of tiers) {
    if (!isJsonObject(tier) || typeof tier.aboveInputTokens !== 'number' || !Number.isSafeInteger(tier.aboveInputTokens) || tier.aboveInputTokens <= previous || !rates(tier)) throw unpriced();
    previous = tier.aboveInputTokens;
  }
}

/** The binding an assistant row names as its answerer, when it names a well-formed one. */
export function answeredBy(row: JsonObject): FallbackBinding | null {
  const content = row.additional_content;

  return isJsonObject(content) ? FallbackBinding.fromJson(content[ANSWERED_BY]) : null;
}

/**
 * The conversation as `target` may receive it (G-415's own-content rule).
 *
 * An assistant row goes unchanged iff it was answered by `target`, or it
 * names no answerer and `target` is the primary. Otherwise a COPY is sent:
 * the same text, calls (id, name, arguments, result id; the reasoning id and
 * summary dropped) and approval requests (never dropped), its
 * additional_content reduced to the harness's own keys, its provider
 * options dropped. Copies are request-only: the thread keeps the original.
 */
export function portableRows(rows: readonly JsonObject[], target: FallbackBinding | null, primary: FallbackBinding | null): JsonObject[] {
  // The calls of the step last stripped: their results' provider ids go too.
  let foreign = new Set<string>();

  return rows.map((row) => {
    if (row.type === 'tool_result') {
      if (foreign.size === 0 || !Array.isArray(row.tool_results)) return row;
      return {
        ...row,
        tool_results: row.tool_results.map((entry) => (isJsonObject(entry) && typeof entry.tool_call_id === 'string' && foreign.has(entry.tool_call_id)
          ? { ...entry, tool_call_result_id: null } : entry)),
      };
    }
    if (row.type !== 'assistant') return row;
    foreign = new Set();
    const answered = answeredBy(row);
    // An unmarked step is the primary's; a binding that is not an
    // identifier (no chain) owns only unmarked steps. A mark that cannot be
    // read names nobody, so the step is nobody's to receive.
    const marked = isJsonObject(row.additional_content) && Object.hasOwn(row.additional_content, ANSWERED_BY);
    const own = answered === null
      ? !marked && (target === null || primary === null || target.equals(primary))
      : (target !== null && target.equals(answered));
    if (own) return row;
    const copy: JsonObject = { ...row };
    if (Array.isArray(row.tool_calls)) {
      copy.tool_calls = row.tool_calls.map((call) => {
        if (!isJsonObject(call)) return call;
        if (typeof call.id === 'string') foreign.add(call.id);
        return { ...call, result_id: null, reasoning_id: null, reasoning_summary: null };
      });
    }
    const content = isJsonObject(row.additional_content) ? row.additional_content : {};
    copy.additional_content = Object.fromEntries(Object.entries(content).filter(([key]) => OWN_KEYS.includes(key)));
    delete copy.provider_options;

    return copy;
  });
}

/** The binding a provider/model pair names, or null when either is not an identifier. */
export function bindingOf(provider: string, model: string): FallbackBinding | null {
  try {
    return new FallbackBinding(provider, model);
  } catch {
    return null;
  }
}

/**
 * Whether the conversation carries a provider file id (a user row's media,
 * or a tool result's artifact): content not portable without a re-upload.
 */
export function carriesProviderFiles(rows: readonly JsonObject[]): boolean {
  const fileId = (part: JsonValue): boolean => isJsonObject(part) && typeof part.file_id === 'string' && part.file_id !== '';
  for (const row of rows) {
    if (row.type === 'user' && Array.isArray(row.additional_content) && row.additional_content.some(fileId)) return true;
    if (row.type === 'tool_result' && Array.isArray(row.tool_results)) {
      for (const result of row.tool_results) {
        if (isJsonObject(result) && Array.isArray(result.artifacts) && result.artifacts.some(fileId)) return true;
      }
    }
  }

  return false;
}
