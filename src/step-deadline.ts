import type { RunContext } from './subagents.js';

/** The shortest step deadline accepted, in seconds: the PHP reference's (prism core's) own. */
export const STEP_DEADLINE_MINIMUM_SECONDS = 0.001;

/** The longest step deadline accepted, in seconds (one day). */
export const STEP_DEADLINE_MAXIMUM_SECONDS = 86400;

/**
 * A configured or requested step deadline (G-430): null or undefined is unset;
 * a finite number from 0.001 to 86400 is itself. Anything else is refused,
 * zero included: a step cannot turn its deadline off. Numbers only; a string
 * is refused rather than parsed.
 */
export function stepDeadlineSeconds(value: unknown, source: string): number | null {
  if (value === undefined || value === null) return null;
  const message = `A step_deadline (${source}) must be a number of seconds from 0.001 to 86400; zero, negative, non-finite and other values are refused.`;
  if (typeof value !== 'number') throw new TypeError(message);
  if (!Number.isFinite(value) || value < STEP_DEADLINE_MINIMUM_SECONDS || value > STEP_DEADLINE_MAXIMUM_SECONDS) throw new RangeError(message);

  return value;
}

/** One model step's deadline, and which limit set it. */
export interface StepDeadline {
  readonly seconds: number;
  /** `step`: the step's own requested deadline. `run`: the run tree's remaining `maxSeconds`. */
  readonly bound: 'step' | 'run';
}

/**
 * The deadline of the run's next step: the requested one held to the time the
 * run tree has left, the time left alone when none was asked for, null when
 * there is neither. Never longer than a day.
 */
export function stepDeadlineFor(requested: number | null, run: RunContext): StepDeadline | null {
  const remaining = run.budget.maxSeconds === null
    ? null
    : Math.max(STEP_DEADLINE_MINIMUM_SECONDS, run.budget.maxSeconds - run.ledger.elapsedSeconds());
  const seconds = requested === null ? remaining : (remaining === null ? requested : Math.min(requested, remaining));
  if (seconds === null) return null;
  // Decided after the one-day cap: a step the cap bound is the step's own limit, not the run's.
  const capped = Math.min(seconds, STEP_DEADLINE_MAXIMUM_SECONDS);

  return { seconds: capped, bound: remaining !== null && capped === remaining ? 'run' : 'step' };
}

/**
 * The cost an answer reports, on time or late, when it is a finite number;
 * anything else (NaN, Infinity, a bigint, a string, a getter that throws) is
 * no cost at all: charged as unmetered, never 0.
 */
export function finiteCostOf(answer: unknown): number | null {
  try {
    const cost: unknown = typeof answer === 'object' && answer !== null ? (answer as { costUsd?: unknown }).costUsd : null;

    return typeof cost === 'number' && Number.isFinite(cost) ? cost : null;
  } catch {
    return null;
  }
}

/** The text a client that streams had received when its step was stopped, if its rejection says. */
export function partialTextOf(failure: unknown): string | null {
  if (typeof failure !== 'object' || failure === null) return null;
  try {
    const text: unknown = (failure as { partialText?: unknown }).partialText;

    return typeof text === 'string' && text !== '' ? text : null;
  } catch {
    return null;
  }
}

/** How far along `cause` a deadline failure is looked for. */
export const CAUSE_DEPTH = 8;

/**
 * Whether a client's rejection says the step was stopped by its deadline: the
 * step's own abort reason, an error named `TimeoutError` or `AbortError`
 * (prism-ts's request timeout and an aborted fetch are), or one carrying
 * `partialText` (a streaming client giving up), itself or along its `cause`
 * chain. Anything else (a 401, a refused request) is the client's own failure,
 * whenever it came, and is never relabelled as the deadline.
 */
export function isDeadlineFailure(failure: unknown, reason: unknown): boolean {
  let seen: unknown = failure;
  for (let depth = 0; depth < CAUSE_DEPTH; depth++) {
    if (typeof seen !== 'object' || seen === null) return false;
    if (seen === reason) return true;
    try {
      const name: unknown = (seen as { name?: unknown }).name;
      if (name === 'TimeoutError' || name === 'AbortError') return true;
      if (typeof (seen as { partialText?: unknown }).partialText === 'string') return true;
      seen = (seen as { cause?: unknown }).cause;
    } catch {
      return false;
    }
  }

  return false;
}

/**
 * A client answered after its step's deadline had passed: refused, never
 * returned. Only the cost it reported is kept, to charge it; the answer
 * itself (text, tool calls) is dropped here, so it cannot travel on as the
 * cause of the error the run ends with.
 */
const LATE_ANSWERS = new WeakSet<object>();

/**
 * Whether `failure` is a LateStepAnswer this module built: by identity, so a
 * Proxy or a forged object (whose prototype trap could throw or lie to
 * `instanceof`) is never one.
 */
export function isLateStepAnswer(failure: unknown): failure is LateStepAnswer {
  return typeof failure === 'object' && failure !== null && LATE_ANSWERS.has(failure);
}

export class LateStepAnswer extends Error {
  readonly costUsd: number | null;

  constructor(answer: unknown) {
    super('The model step answered after its deadline.');
    this.name = 'LateStepAnswer';
    this.costUsd = finiteCostOf(answer);
    LATE_ANSWERS.add(this);
  }
}
