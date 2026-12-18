import type { JsonObject, JsonValue } from './json.js';

/**
 * A blank end_turn (G-391.3): a model step that ended cleanly with nothing in
 * it. No text a person can see, no tool call, no document. Before this, the
 * run completed as `stop` with an empty answer, recorded as success.
 *
 * THE COUNT IS BOUNDED, AND EVERY ATTEMPT IS A REAL STEP. A model (or a prompt
 * written to make it) that always answers blank must not spin: a continuation
 * is only taken while the run's budget has room (steps, time and cost), it goes
 * through the same gates as any step (cancel first), and the mode's limit is at most
 * `MAX`. A run that runs out ends EMPTY: visible, never success.
 *
 * THE CONTINUATION TEXT IS A CONSTANT FROM CONFIG. It is never built from model
 * output, tool output or the person's input, so it cannot carry an injection.
 *
 * Ported from the PHP reference's Support/BlankTurns; the shapes are its own.
 */
export const BlankTurns = {
  /** Why a continuation was sent; stored on its row and on the event. */
  REASON: 'blank_end_turn',

  /** Anthropic's documented last-resort continuation. */
  DEFAULT_TEXT: 'Please continue.',

  DEFAULT_LIMIT: 1,

  /** The hard ceiling: no mode, and no run, may ask for more. */
  MAX: 3,

  /**
   * The codepoints that do not make text visible, and only these: ASCII
   * whitespace (U+0009..U+000D, U+0020), NO-BREAK SPACE, ZERO WIDTH SPACE,
   * ZERO WIDTH NON-JOINER, ZERO WIDTH JOINER, WORD JOINER and the BOM.
   *
   * Spelled out, and spelled identically in all three harnesses, never a
   * language's own trim() (the G-36 lesson): each trim() strips a different
   * set (JavaScript's strips U+3000 and U+2028 too), so three ports would
   * disagree on what "blank" is. Anything not listed here is content.
   */
  INVISIBLE: Object.freeze([0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0xA0, 0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF]) as readonly number[],

  /**
   * What a blank turn is SENT as (G-391.3, measured 2026-12-16): one
   * assistant message holding this text and nothing else (no tool calls, no
   * additional content, no thinking). Never stored, never configurable: the
   * thread keeps the blank turn as it was, flagged `harness_blank`.
   */
  PLACEHOLDER: '(no reply)',

  /** Row keys, written only by the runtime (thread.ts ROW_MARKS). */
  ROW_BLANK: 'harness_blank',
  ROW_ORIGIN: 'harness_origin',
  ROW_REASON: 'harness_reason',

  /**
   * Whether `text` holds nothing but codepoints of `INVISIBLE`. A string that
   * is not well-formed (a lone surrogate, this language's form of text that is
   * not UTF-8) is content, never empty.
   */
  visiblyEmpty(text: string): boolean {
    if (typeof text !== 'string') return false;
    for (const character of text) {
      const codepoint = character.codePointAt(0)!;
      if (codepoint >= 0xD800 && codepoint <= 0xDFFF) return false;
      if (!BlankTurns.INVISIBLE.includes(codepoint)) return false;
    }

    return true;
  },

  /**
   * Whether a step was blank: it ended cleanly (`stop`, Anthropic's
   * `end_turn`), with no client or provider tool call, no visible text and,
   * when a document was asked for, no document. A step holding only thinking
   * is blank. A length stop, a refusal and a pause never are: each is
   * reported as what it is.
   *
   * @param structured undefined when no document was asked for
   */
  isBlank(finishReason: string, text: string, toolCalls: readonly unknown[], additionalContent: Readonly<JsonObject> | undefined = undefined, structured: JsonValue | null | undefined = undefined): boolean {
    if (finishReason !== 'stop' || toolCalls.length > 0) return false;
    if (!nothing(additionalContent?.provider_tool_calls) || !nothing(additionalContent?.provider_tool_results)) return false;
    if (structured !== undefined && !nothing(structured)) return false;

    return BlankTurns.visiblyEmpty(text);
  },

  /**
   * The mode's limit, lowered (never raised) by what the run asked for.
   *
   * @throws RangeError when the run asks for more than the mode allows
   */
  limitFor(mode: number, requested: number | null): number {
    if (requested === null) return mode;
    if (requested > mode) {
      throw new RangeError(`A run may lower blank_continuations, never raise it: it asked for ${requested} and its mode allows ${mode}.`);
    }

    return requested;
  },

  /** A whole number from 0 to MAX, never a boolean, a string or a fraction. */
  isLimit(value: unknown): value is number {
    return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= BlankTurns.MAX;
  },
} as const;

/** Absent, null, or an empty list or map: the reference's `?? [] === []`. */
function nothing(value: JsonValue | null | undefined): boolean {
  if (value === undefined || value === null) return true;
  if (Array.isArray(value)) return value.length === 0;

  return typeof value === 'object' && Object.keys(value).length === 0;
}

/** A provider's own stop reason: a short token, or nothing. */
const TOKEN = /^[A-Za-z0-9_.:-]{1,64}$/;

/**
 * How a run ended, in the fields every harness reports the same way (G-391.3).
 *
 * `stopReason` is the normalised provider truth: `end_turn`, `max_tokens`,
 * `max_turn_requests` or `refusal`; a failed step carries none (null).
 * `outcome` says what the host must do with it: `completed`, `empty` (a blank
 * end_turn the bounded continuations did not recover; the person got
 * nothing), `awaiting_approval`, `max_steps`, `max_tokens`, `refusal` or
 * `failed`.
 *
 * Pure. The finish strings are the client's, mapped onto the reference's
 * FinishReason enum: `content-filter`/`content_filter`, `tool-calls`/
 * `tool_calls`, and anything unknown reads as Other.
 */
export const RunOutcome = {
  COMPLETED: 'completed',
  EMPTY: 'empty',
  AWAITING_APPROVAL: 'awaiting_approval',
  /**
   * The turn holds a call to a tool that outlasts it: the run resumes when
   * that call completes. Never `completed`, `empty` or `max_steps`.
   */
  AWAITING_TOOL: 'awaiting_tool',
  /** A run its host or a person cancelled: never `max_steps`, a budget nobody spent. */
  CANCELLED: 'cancelled',
  MAX_STEPS: 'max_steps',
  MAX_TOKENS: 'max_tokens',
  REFUSAL: 'refusal',
  FAILED: 'failed',

  isError(finishReason: string): boolean {
    const kind = finishKind(finishReason);
    return kind === 'error' || kind === 'unknown';
  },

  stopReason(finishReason: string, awaitingApproval: boolean, empty: boolean, awaitingTool = false): string | null {
    if (empty) return 'end_turn';
    // The turn ended on a call that outlasts it: a held step, never a step
    // limit reached with work left.
    if (awaitingTool && !RunOutcome.isError(finishReason)) return 'end_turn';
    switch (finishKind(finishReason)) {
      case 'stop': return 'end_turn';
      case 'length': return 'max_tokens';
      case 'refusal':
      case 'content_filter': return 'refusal';
      // Stopped with calls: for a person (the turn ended on them), or on its
      // step limit with work left.
      case 'tool_calls':
      case 'pause': return awaitingApproval ? 'end_turn' : 'max_turn_requests';
      default: return null;
    }
  },

  outcome(finishReason: string, awaitingApproval: boolean, empty: boolean, awaitingTool = false): string {
    if (empty) return RunOutcome.EMPTY;
    // Before approval, as the reference reports it: a turn holding a pending
    // call is not yet waiting on anyone's approval.
    if (awaitingTool && !RunOutcome.isError(finishReason)) return RunOutcome.AWAITING_TOOL;
    if (awaitingApproval) return RunOutcome.AWAITING_APPROVAL;
    switch (finishKind(finishReason)) {
      case 'length': return RunOutcome.MAX_TOKENS;
      case 'refusal':
      case 'content_filter': return RunOutcome.REFUSAL;
      case 'tool_calls':
      case 'pause': return RunOutcome.MAX_STEPS;
      case 'error':
      case 'unknown': return RunOutcome.FAILED;
      default: return RunOutcome.COMPLETED;
    }
  },

  /**
   * The legacy finish string (the response's and run.finished's
   * `finishReason`, the run row): an empty run reads `empty`, NEVER `stop`,
   * so a host that tests for `stop` does not take a blank answer for success.
   */
  legacyFinish(finishReason: string, empty: boolean): string {
    return empty ? RunOutcome.EMPTY : finishReason;
  },

  /**
   * The provider's own stop reason, read from its raw response, or null.
   * Only a short token is read (letters, digits, `_ . : -`, at most 64): it
   * reaches events and screens, so anything else a provider or a proxy put
   * there (prose, a URL, a trailing newline) is not passed on.
   *
   * The runtime's client contract (LlmResponse) carries no raw response, so a
   * run reports null; this is for a host that holds one.
   */
  providerStopReason(raw: Readonly<JsonObject> | null | undefined): string | null {
    if (raw === null || raw === undefined || typeof raw !== 'object' || Array.isArray(raw)) return null;
    const first = (value: JsonValue | undefined): JsonValue | undefined => (Array.isArray(value) ? value[0] : undefined);
    const field = (value: JsonValue | undefined, key: string): JsonValue | undefined =>
      (value !== null && typeof value === 'object' && !Array.isArray(value) ? value[key] : undefined);
    const candidates = [
      raw.stop_reason, // Anthropic
      field(first(raw.choices), 'finish_reason'), // OpenAI chat, Mistral, OpenRouter
      field(first(raw.candidates), 'finishReason'), // Gemini
      field(raw.incomplete_details, 'reason'), // OpenAI responses, incomplete
      raw.status, // OpenAI responses
    ];
    for (const candidate of candidates) {
      if (typeof candidate === 'string' && TOKEN.test(candidate)) return candidate;
    }

    return null;
  },

  /**
   * The outcome of a run this port ends by its own finish string: a
   * `budget_exhausted` stop whose code is `cancelled` is `cancelled` (it wins
   * over an empty end); any other budget stop is `max_steps`; a turn parked on a
   * person (`awaiting_approval`) is awaiting approval; a turn held on a tool
   * that outlasts it (`awaiting_tool`) is awaiting that tool, whatever else
   * its step asked; a turn whose step was
   * replaced or parked elsewhere (DECISION 8) stopped with calls left, as the
   * reference reports it. Any other string is the model's finish.
   *
   * @internal Used by the runtime.
   */
  ofRun(finishReason: string, empty: boolean, stopCode: string | null = null): { outcome: string; stopReason: string | null; isError: boolean } {
    switch (finishReason) {
      case 'budget_exhausted':
        if (stopCode === RunOutcome.CANCELLED) return { outcome: RunOutcome.CANCELLED, stopReason: RunOutcome.CANCELLED, isError: false };
        return { outcome: RunOutcome.MAX_STEPS, stopReason: 'max_turn_requests', isError: false };
      case 'awaiting_approval':
        return { outcome: RunOutcome.AWAITING_APPROVAL, stopReason: 'end_turn', isError: false };
      case 'awaiting_tool':
        return { outcome: RunOutcome.AWAITING_TOOL, stopReason: 'end_turn', isError: false };
      case 'replaced':
      case 'parked_elsewhere':
        return { outcome: RunOutcome.outcome('tool_calls', false, empty), stopReason: RunOutcome.stopReason('tool_calls', false, empty), isError: false };
      default:
        return { outcome: RunOutcome.outcome(finishReason, false, empty), stopReason: RunOutcome.stopReason(finishReason, false, empty), isError: !empty && RunOutcome.isError(finishReason) };
    }
  },
} as const;

type FinishKind = 'stop' | 'length' | 'content_filter' | 'tool_calls' | 'pause' | 'refusal' | 'error' | 'unknown' | 'other';

function finishKind(finishReason: string): FinishKind {
  switch (finishReason) {
    case 'stop': return 'stop';
    case 'length': return 'length';
    case 'content-filter':
    case 'content_filter': return 'content_filter';
    case 'tool-calls':
    case 'tool_calls': return 'tool_calls';
    case 'pause': return 'pause';
    case 'refusal': return 'refusal';
    case 'error': return 'error';
    case 'unknown': return 'unknown';
    default: return 'other';
  }
}
