import { AsyncLocalStorage } from 'node:async_hooks';
import type { SessionStore } from './stores/session-store.js';
import type { JsonObject, JsonValue } from './json.js';

/**
 * The plan steps a turn works for, and whether their plan still lets a call
 * start. A question a person is asked while a plan's step is worked on is
 * stored with that step. When the plan is cancelled, replaced or gone, the calls
 * the step asked for and that did not start never run, whatever was decided
 * about them. A plan that is done stops none: its last step can report that it is
 * finished while a call it asked for still waits.
 */

/** On an assistant row the harness wrote: the plan steps its questions were asked for. @internal */
export const ASKED_FOR_PLAN_KEY = 'harness_asked_for_plan';

/** What a call reads that did not start before its plan was cancelled. @internal */
export const PLAN_CANCELLED = 'Not run: the plan this call was proposed under was cancelled.';

/** What such a call reads when another plan, or none, stands in its plan's place. @internal */
export const PLAN_GONE = 'Not run: the plan this call was proposed under is no longer active.';

/** The statuses of a plan that is still worked on. @internal */
export const LIVE_PLAN: readonly string[] = ['proposed', 'active', 'waiting', 'blocked'];

/** A step of a plan, and the session the plan is of. @internal */
export interface PlanStepRef { readonly session: string; readonly plan: string; readonly step: string }

export type PlanStop = typeof PLAN_CANCELLED | typeof PLAN_GONE;

/** Where the plan of a session is stored. @internal */
export function planKey(sessionKey: string): string {
  return `${sessionKey}:plan`;
}

/** The step `advance()` claimed, for the one turn it runs. One for the module, entered only by `advance()`. */
const claims = new AsyncLocalStorage<{ readonly step: PlanStepRef; taken: boolean }>();

/** Run `body`, whose first turn on the step's session works for this step. @internal */
export function advancing<T>(claim: { readonly step: PlanStepRef; taken: boolean }, body: () => T): T {
  return claims.run(claim, body);
}

/** The step `advance()` claimed on this session, for the turn that begins now and for no other. @internal */
export function takeClaimedStep(sessionKey: string): PlanStepRef[] {
  const claim = claims.getStore();
  if (claim === undefined || claim.taken || claim.step.session !== sessionKey) return [];
  claim.taken = true;
  return [claim.step];
}

/** Stored plan steps, without any that does not name its session, plan and step. @internal */
export function planStepsIn(value: JsonValue | undefined): PlanStepRef[] {
  return (Array.isArray(value) ? value : []).flatMap((one) => {
    if (typeof one !== 'object' || one === null || Array.isArray(one)) return [];
    const { session, plan, step } = one;
    return typeof session === 'string' && typeof plan === 'string' && typeof step === 'string' ? [{ session, plan, step }] : [];
  });
}

/**
 * The plan steps the newest question was asked for, for a turn that goes on
 * without a new message. `rows` are as the harness reads them: one the
 * application stored names none. @internal
 */
export function resumedSteps(rows: readonly JsonObject[]): PlanStepRef[] {
  for (const row of [...rows].reverse()) {
    if (row.type === 'user') return [];
    if (row.type === 'assistant' && Array.isArray(row.tool_approval_requests) && row.tool_approval_requests.length > 0) return planStepsIn(row[ASKED_FOR_PLAN_KEY]);
  }
  return [];
}

/** What the plan of this step is now; undefined when it is not the one stored. */
async function statusOf(store: SessionStore, { session, plan: id }: PlanStepRef): Promise<unknown> {
  const plan = (await store.get(planKey(session)))?.plan;
  return typeof plan === 'object' && plan !== null && !Array.isArray(plan) && plan.id === id ? plan.status : undefined;
}

/** Those of `steps` whose plan is live. @internal */
export async function liveSteps(store: SessionStore, steps: readonly PlanStepRef[]): Promise<PlanStepRef[]> {
  const live: PlanStepRef[] = [];
  for (const step of steps) if (LIVE_PLAN.includes(await statusOf(store, step) as string)) live.push(step);
  return live;
}

/** Those of `steps` whose plan was neither cancelled nor replaced. @internal */
export async function standingSteps(store: SessionStore, steps: readonly PlanStepRef[]): Promise<PlanStepRef[]> {
  const standing: PlanStepRef[] = [];
  for (const step of steps) if (await stepStopped(store, step) === null) standing.push(step);
  return standing;
}

async function stepStopped(store: SessionStore, step: PlanStepRef): Promise<PlanStop | null> {
  const status = await statusOf(store, step);
  if (status === 'cancelled') return PLAN_CANCELLED;
  return status === 'done' || LIVE_PLAN.includes(status as string) ? null : PLAN_GONE;
}

/**
 * What a call of `row`, an assistant row the harness wrote, reads that did not
 * start, when the plan it was asked for was cancelled or replaced, or is gone;
 * null when it may start. An error of the store is thrown: it neither starts a
 * call nor ends one. @internal
 */
export async function planStopped(store: SessionStore, row: JsonObject): Promise<PlanStop | null> {
  if (!Object.hasOwn(row, ASKED_FOR_PLAN_KEY)) return null;
  const steps = planStepsIn(row[ASKED_FOR_PLAN_KEY]);
  if (steps.length === 0) return PLAN_GONE;
  for (const step of steps) {
    const stop = await stepStopped(store, step);
    if (stop !== null) return stop;
  }
  return null;
}
