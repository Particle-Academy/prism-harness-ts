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

/** The text a client that streams had received when its step was stopped, if its rejection says. */
export function partialTextOf(failure: unknown): string | null {
  if (typeof failure !== 'object' || failure === null) return null;
  const text: unknown = (failure as { partialText?: unknown }).partialText;

  return typeof text === 'string' && text !== '' ? text : null;
}
