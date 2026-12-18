import { HarnessError } from './errors.js';

/**
 * The media input cost bound (G-391.1), as a pure function.
 *
 * Every provider bills a document by the page and audio or video by the
 * second, never by the bytes it was sent as, so neither the 1-byte-1-token
 * rule nor a byte heuristic bounds them. Each part is reserved at the SMALLEST
 * of the upper bounds that can be justified, and the call is then capped by
 * the model's context window, which every provider enforces by rejecting the
 * request unbilled:
 *
 *     units(part)  = min(inspector units, ceil(bytes / minBytesPerSecond), provider cap)
 *     tokens(part) = units x perUnitTokens, else contextWindowTokens, else REFUSED
 *     input        = min(baseTokens + sum(tokens), contextWindowTokens)
 *
 * A host count (countPolicy 'provider') can only LOWER a part's bound. A
 * context window is not a bound when the request carries server tools.
 *
 * The same function, with the same inputs, outputs and refusal codes, as the
 * PHP reference's `MediaInputBound::compute`, pinned by the
 * `harness-media-bound` corpus recorded from it.
 *
 * JavaScript has no int/float split, so "an integer" here means a finite
 * number with an integral value; booleans, strings and bigints are refused
 * wherever PHP would refuse a non-number.
 */

/** 2^53 - 1: every product and sum saturates here, as in the PHP reference. */
export const MAX_TOKENS = 9007199254740991;

/** The margin a host count is raised by before it may lower a bound. */
export const DEFAULT_COUNT_MARGIN = 0.25;

export type MediaKind = 'document' | 'audio' | 'video';
export type MediaTransport = 'inline' | 'file_id' | 'url' | 'text';

/**
 * One media part as the bound sees it. `bytes` is the decoded byte length for
 * inline and text parts, null otherwise. Every field is checked at run time.
 */
export interface MediaPart {
  kind: MediaKind;
  transport: MediaTransport;
  bytes: number | null;
  media?: unknown;
}

/** What a host inspector reports for one part: pages for a document, seconds for audio and video. */
export interface MediaUnits {
  pages?: number | null;
  seconds?: number | null;
}

export type MediaBoundSource = 'inspector' | 'bytes' | 'provider_cap' | 'context_window' | 'counted';
export type MediaBoundDiagnostic = 'media_inspector_failed' | 'input_counter_failed' | 'input_window_bound';

export interface MediaInputBoundOptions {
  provider: string;
  baseTokens: number;
  serverTools?: boolean;
  /** Returns MediaUnits or null, synchronously; anything else (a promise included), or a throw, is ignored with `media_inspector_failed`. */
  inspector?: (part: MediaPart) => unknown;
  /** Returns a token count or null, synchronously; anything else (a promise included), or a throw, is ignored with `input_counter_failed`. */
  counter?: (part: MediaPart) => unknown;
}

/** The bound one media part was reserved at, and which source justified it. Content-free. */
export class MediaPartBound {
  constructor(
    readonly kind: MediaKind,
    readonly source: MediaBoundSource,
    readonly units: number | null,
    readonly tokens: number,
    readonly usd: number,
  ) {}

  toJSON(): { kind: MediaKind; source: MediaBoundSource; units: number | null; tokens: number; usd: number } {
    return { kind: this.kind, source: this.source, units: this.units, tokens: this.tokens, usd: this.usd };
  }
}

/** The result of `mediaInputBound`. */
export class MediaBound {
  constructor(
    readonly inputTokens: number,
    readonly mediaTokens: number,
    readonly mediaUsd: number,
    readonly parts: readonly MediaPartBound[],
    readonly diagnostics: readonly MediaBoundDiagnostic[],
  ) {}

  toJSON(): {
    inputTokens: number;
    mediaTokens: number;
    mediaUsd: number;
    parts: ReturnType<MediaPartBound['toJSON']>[];
    diagnostics: MediaBoundDiagnostic[];
  } {
    return {
      inputTokens: this.inputTokens,
      mediaTokens: this.mediaTokens,
      mediaUsd: this.mediaUsd,
      parts: this.parts.map((part) => part.toJSON()),
      diagnostics: [...this.diagnostics],
    };
  }
}

const KINDS: readonly string[] = ['document', 'audio', 'video'];
const TRANSPORTS: readonly string[] = ['inline', 'file_id', 'url', 'text'];

const UNIT_TOKEN_KEYS = { document: 'documentPageTokenBound', audio: 'audioSecondTokenBound', video: 'videoSecondTokenBound' } as const;
const CAP_KEYS = { document: 'maxDocumentPagesPerRequest', audio: 'maxAudioSecondsPerRequest', video: 'maxVideoSecondsPerRequest' } as const;
/** No default: a hostile audio file can sit below any byte rate, so the host opts in. */
const BYTE_KEYS: Partial<Record<MediaKind, IntKey>> = { audio: 'audioMinBytesPerSecond', video: 'videoMinBytesPerSecond' };
const USD_KEYS: Partial<Record<MediaKind, UsdKey>> = { document: 'documentPerPageUsd', audio: 'audioInputPerMinuteUsd' };

const INT_KEYS = [
  'documentPageTokenBound', 'audioSecondTokenBound', 'videoSecondTokenBound',
  'maxDocumentPagesPerRequest', 'maxAudioSecondsPerRequest', 'maxVideoSecondsPerRequest',
  'audioMinBytesPerSecond', 'videoMinBytesPerSecond', 'contextWindowTokens',
] as const;
type IntKey = (typeof INT_KEYS)[number];
type UsdKey = 'documentPerPageUsd' | 'audioInputPerMinuteUsd';

/** Media a provider does not accept at all: refused before any request, not reported as a budget problem. */
const UNSUPPORTED: Readonly<Record<string, readonly MediaKind[]>> = { anthropic: ['audio', 'video'] };

interface Config {
  ints: Record<IntKey, number | null>;
  usd: Record<UsdKey, number | null>;
  countPolicy: 'structural' | 'provider';
  countMargin: number;
}

function refuse(code: 'budget_input_unbounded' | 'media_unsupported'): never {
  throw HarnessError.mediaBound(code);
}

/** A finite number with an integral value: never a boolean, string or bigint. */
function isInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

/** ASCII-only, as PHP's strtolower: a Unicode lowercasing would match names PHP does not. */
function asciiLower(value: string): string {
  return value.replace(/[A-Z]/g, (letter) => String.fromCharCode(letter.charCodeAt(0) + 32));
}

/** ceil(a / b) for non-negative integers, exact below 2^53 (no rounding in the division). */
function ceilDiv(a: number, b: number): number {
  const remainder = a % b;
  return (a - remainder) / b + (remainder > 0 ? 1 : 0);
}

function multiply(units: number, perUnit: number): number {
  if (units === 0 || perUnit === 0) return 0;
  return units > Math.floor(MAX_TOKENS / perUnit) ? MAX_TOKENS : units * perUnit;
}

function add(left: number, right: number): number {
  return left + right > MAX_TOKENS ? MAX_TOKENS : left + right;
}

function has(price: object, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(price, key);
}

/** Present-but-invalid keys refuse rather than being ignored: a typo in a bound is reported on the first call. */
function config(price: Record<string, unknown>): Config {
  const ints = {} as Record<IntKey, number | null>;
  for (const key of INT_KEYS) {
    if (!has(price, key)) {
      ints[key] = null;
      continue;
    }
    const value = price[key];
    if (!isInteger(value) || value < 1 || value > MAX_TOKENS) refuse('budget_input_unbounded');
    ints[key] = value;
  }
  const usd = { documentPerPageUsd: null, audioInputPerMinuteUsd: null } as Record<UsdKey, number | null>;
  for (const key of ['documentPerPageUsd', 'audioInputPerMinuteUsd'] as const) {
    if (!has(price, key)) continue;
    const value = price[key];
    if (!isFiniteNumber(value) || value < 0) refuse('budget_input_unbounded');
    usd[key] = value;
  }
  // As PHP's `??`: a null policy or margin is an absent one.
  const policy = price['countPolicy'] ?? 'structural';
  if (policy !== 'structural' && policy !== 'provider') refuse('budget_input_unbounded');
  const margin = price['countMargin'] ?? DEFAULT_COUNT_MARGIN;
  if (!isFiniteNumber(margin) || margin < 0) refuse('budget_input_unbounded');

  return { ints, usd, countPolicy: policy, countMargin: margin };
}

/** A reported page or second count: finite and positive, rounded UP, saturated. */
function positiveUnits(value: unknown): number | null {
  if (!isFiniteNumber(value) || value <= 0) return null;
  const units = Math.ceil(value);
  return units >= MAX_TOKENS ? MAX_TOKENS : units;
}

/**
 * A promise-like answer from a synchronous hook. It is never awaited, so a
 * no-op handler is attached: a rejection must not surface as unhandled.
 */
function isThenable(value: unknown): boolean {
  if ((typeof value !== 'object' && typeof value !== 'function') || value === null) return false;
  const then = (value as { then?: unknown }).then;
  if (typeof then !== 'function') return false;
  try {
    then.call(value, undefined, () => undefined);
  } catch {
    // A broken thenable is still not a count.
  }
  return true;
}

/** A count for a request holding a part is never zero: zero is a broken counter, not a free part. */
function count(value: unknown): number | null {
  return isInteger(value) && value >= 1 && value <= MAX_TOKENS ? value : null;
}

/**
 * Unknown kinds or transports are unbounded; known media a provider cannot
 * take at all is `media_unsupported`. Checked before any configuration.
 */
function assertSupported(parts: readonly MediaPart[], provider: string): void {
  const unsupported: readonly string[] = UNSUPPORTED[asciiLower(provider)] ?? [];
  for (const part of parts as readonly MediaPart[]) {
    if (typeof part !== 'object' || part === null || !KINDS.includes(part.kind) || !TRANSPORTS.includes(part.transport)) {
      refuse('budget_input_unbounded');
    }
    if (unsupported.includes(part.kind)) refuse('media_unsupported');
  }
}

/**
 * The input token bound, media token bound and media USD one capped call
 * reserves.
 *
 * @throws HarnessError `budget_input_unbounded` when a part (or the call) has
 *   no justified upper bound or the price entry is invalid;
 *   `media_unsupported` when the provider does not accept the media at all.
 */
export function mediaInputBound(
  parts: readonly MediaPart[],
  price: Record<string, unknown>,
  options: MediaInputBoundOptions,
): MediaBound {
  const { provider, baseTokens, inspector, counter } = options;
  const serverTools = options.serverTools === true;
  if (!isInteger(baseTokens) || baseTokens < 0) refuse('budget_input_unbounded');
  if (!Array.isArray(parts) || typeof provider !== 'string') refuse('budget_input_unbounded');
  assertSupported(parts, provider);
  if (typeof price !== 'object' || price === null) refuse('budget_input_unbounded');
  const settings = config(price);
  const window = serverTools ? null : settings.ints.contextWindowTokens;
  const diagnostics: MediaBoundDiagnostic[] = [];
  const bounds: MediaPartBound[] = [];
  let mediaTokens = 0;
  let mediaUsd = 0;

  for (const part of parts as readonly MediaPart[]) {
    const kind = part.kind;
    let units: number | null = null;
    let tokens: number | null = null;
    let source: MediaBoundSource | null = null;
    if (part.transport === 'text') {
      if (kind !== 'document' || !isInteger(part.bytes) || part.bytes < 0) refuse('budget_input_unbounded');
      // Text is text: the 1-byte-1-token rule bounds it, as everywhere else.
      tokens = Math.min(part.bytes, MAX_TOKENS);
      source = 'bytes';
    } else {
      const candidates: [number, MediaBoundSource][] = [];
      if (inspector !== undefined && inspector !== null) {
        // Every read of what the inspector returned is inside the try: a
        // throwing getter is a failed inspector, never an escaping error.
        let measured: number | null = null;
        let failed = false;
        try {
          const reported = inspector(part);
          if (isThenable(reported)) {
            // An answer that has not arrived measures nothing.
            failed = true;
          } else if (typeof reported === 'object' && reported !== null && !Array.isArray(reported)) {
            const value = (reported as MediaUnits)[kind === 'document' ? 'pages' : 'seconds'];
            if (value !== null && value !== undefined) {
              measured = positiveUnits(value);
              if (measured === null) failed = true;
            }
          } else if (reported !== null) {
            failed = true;
          }
        } catch {
          failed = true;
        }
        if (failed) diagnostics.push('media_inspector_failed');
        else if (measured !== null) candidates.push([measured, 'inspector']);
      }
      const byteKey = BYTE_KEYS[kind];
      const rate = byteKey === undefined ? null : settings.ints[byteKey];
      if (rate !== null && part.transport === 'inline' && isInteger(part.bytes) && part.bytes >= 0) {
        // Never zero: a provider may still bill a part we measured as empty.
        const fromBytes = Math.max(1, ceilDiv(part.bytes, rate));
        candidates.push([fromBytes >= MAX_TOKENS ? MAX_TOKENS : fromBytes, 'bytes']);
      }
      const cap = settings.ints[CAP_KEYS[kind]];
      if (cap !== null) candidates.push([cap, 'provider_cap']);
      for (const [candidateUnits, candidateSource] of candidates) {
        if (units === null || candidateUnits < units) {
          units = candidateUnits;
          source = candidateSource;
        }
      }
      const perUnit = settings.ints[UNIT_TOKEN_KEYS[kind]];
      if (units !== null && perUnit !== null) tokens = multiply(units, perUnit);
      else source = null;
    }
    if (tokens === null) {
      if (window === null) refuse('budget_input_unbounded');
      tokens = window;
      source = 'context_window';
    }

    let usd = 0;
    const usdKey = USD_KEYS[kind];
    const usdRate = usdKey === undefined ? null : settings.usd[usdKey];
    if (usdRate !== null) {
      // Billed per unit: a window or a count bounds tokens, never pages or minutes.
      if (units === null || part.transport === 'text') refuse('budget_input_unbounded');
      const billed = kind === 'audio' ? ceilDiv(units, 60) : units;
      usd = billed * usdRate;
    }

    if (settings.countPolicy === 'provider' && counter !== undefined && counter !== null && !serverTools) {
      let counted: number | null;
      try {
        const answer = counter(part);
        counted = isThenable(answer) ? null : count(answer);
      } catch {
        counted = null;
      }
      if (counted === null) {
        diagnostics.push('input_counter_failed');
      } else {
        let margined = Math.ceil(counted * (1 + settings.countMargin));
        margined = margined >= MAX_TOKENS ? MAX_TOKENS : margined;
        if (margined < tokens) {
          tokens = margined;
          source = 'counted';
        }
      }
    }

    bounds.push(new MediaPartBound(kind, source as MediaBoundSource, units, tokens, usd));
    mediaTokens = add(mediaTokens, tokens);
    mediaUsd += usd;
  }

  let input = add(baseTokens, mediaTokens);
  if (window !== null && input > window) {
    input = window;
    diagnostics.push('input_window_bound');
  }

  return new MediaBound(input, mediaTokens, mediaUsd, bounds, [...new Set(diagnostics)]);
}
