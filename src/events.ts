import { failureName } from './failures.js';
import type { JsonObject } from './json.js';
import type { DroppedMark } from './prompt-cache.js';
import type { RunStep } from './steps.js';

/**
 * What happened during a run, for anything that wants to watch.
 *
 * A plain discriminated union and a synchronous listener list rather than an
 * event bus: this package has no framework to hang one off, and a consumer that
 * wants queues or broadcasting already has somewhere better to put them. The
 * point is that the harness EMITS at the right moments, not that it owns the
 * delivery mechanism.
 *
 * NO PROMPTS, NO TOOL ARGUMENTS, and that boundary is the same one
 * `Session.completeRun()` holds: tool NAMES are what an operator needs to audit
 * a guardrail and are not PII, while arguments are — `prism-opentelemetry`
 * already carries those behind an opt-in capture gate with a length cap, and
 * emitting them here ungated would quietly undo that decision for anyone who
 * installed both.
 *
 * The one exception is `run.stepped`, which carries a run step whole and is
 * therefore OFF unless the runtime is built with `stepEvents: true`.
 */
export type HarnessEvent =
  | RunStarted
  | RunResumed
  | RunFinished
  | RunFailed
  | RunReaped
  | RunSuspect
  | RunIndexOverflowed
  | RunCancelRequested
  | RunCancelled
  | RunStepped
  | ToolAutoAllowed
  | ToolApprovalAsked
  | ToolApproved
  | ToolDenied
  | ToolApprovalExpired
  | PlanUpdated
  | PlanBudgetExhausted
  | CacheMarksDropped
  | ProviderCacheMarksDropped
  | ToolsActivated
  | RunInputInjected;

/**
 * One decision about a call to a tool that needs approval (G-326).
 *
 * Carries the arguments' DIGEST, never the arguments or the result: the sha256
 * of their RFC 8785 canonical JSON, so the same call digests identically in
 * every language. `policyRevision` is the revision of the host policy in force
 * when the decision was made.
 */
export interface ToolDecisionEvent {
  runId: string;
  sessionKey: string;
  policyRevision: string;
  server: string | null;
  tool: string;
  argsDigest: string;
  decidedBy: 'policy' | 'person';
  harnessAgent: string | null;
}

/** The host policy let the call run without asking. */
export interface ToolAutoAllowed extends ToolDecisionEvent {
  type: 'tool_auto_allowed';
}

/** The call is waiting on a person. */
export interface ToolApprovalAsked extends ToolDecisionEvent {
  type: 'tool_approval_asked';
}

/** A person approved the call; it runs now. */
export interface ToolApproved extends ToolDecisionEvent {
  type: 'tool_approved';
}

/**
 * The call does not run: a person denied it or never answered
 * (`decidedBy: person`), or the host revoked the policy that had let it run
 * before it started (`decidedBy: policy`).
 */
export interface ToolDenied extends ToolDecisionEvent {
  type: 'tool_denied';
}

/**
 * A person approved the call, but the approval was stored by 0.11.0 or earlier
 * without a marker, on a call stored as no arguments, which cannot be told
 * apart from a garbled call. The call does not run and the model is told to
 * call again. `argsDigest` is the digest of no arguments.
 */
export interface ToolApprovalExpired extends ToolDecisionEvent {
  type: 'tool_approval_expired';
}

/**
 * The named agent a run belongs to (G-321 E), on every event of a named
 * agent's run and ABSENT for the legacy namespace, so a legacy event is the
 * same object it always was.
 *
 * Its own name on purpose: it is the harness agent id, unrelated to the
 * presence `agentId` agent-integrations uses, and the harness never maps one
 * onto the other.
 */
export interface HarnessAgentTag {
  harnessAgent?: string;
}

export interface RunStarted extends HarnessAgentTag {
  type: 'run.started';
  runId: string;
  sessionKey: string;
  mode: string;
  provider: string;
  model: string;
  /** The root of the tree this run belongs to; equal to `runId` for a root run. */
  rootRunId: string;
  depth: number;
  at: string;
}

/**
 * A run parked for approval continued under its own id (G-284).
 *
 * Emitted INSTEAD of a second `run.started`: the run started once, and an
 * application counting starts would otherwise see two runs where there is one.
 * The run still ends with exactly one `run.finished` or `run.failed`. The same
 * fields as `run.started`.
 */
export interface RunResumed extends Omit<RunStarted, 'type'> {
  type: 'run.resumed';
}

/**
 * A run produced a step (G-282 A).
 *
 * OPT-IN: emitted only when the runtime was built with `stepEvents: true`. A
 * step carries tool arguments, tool results and model text — exactly what the
 * rest of these events leave out — so an app that forwards every event must
 * ask for it. `streamSteps()` and `streamDecision()` yield steps either way.
 * Observation only: a listener that throws is isolated, as for every event.
 */
export interface RunStepped extends HarnessAgentTag {
  type: 'run.stepped';
  runId: string;
  sessionKey: string;
  parentRunId: string | null;
  rootRunId: string;
  step: RunStep;
}

export interface RunFinished extends HarnessAgentTag {
  type: 'run.finished';
  runId: string;
  sessionKey: string;
  finishReason: string;
  /** NAMES only, in call order. */
  toolCalls: readonly string[];
  steps: number;
  costUsd: number | null;
  at: string;
  /** Injected messages (G-391.4) still undelivered when the run ended; the next turn opens with them. */
  injectionsCarried: number;
}

/**
 * The run reaper ended a `running` run whose worker is provably dead
 * (G-391.5). Terminal, INSTEAD of `run.failed`: the record reads status
 * `failed`, failure `reaped`. `reason`: `process_gone`, `host_expired` or
 * `worker_gone`.
 */
export interface RunReaped extends HarnessAgentTag {
  type: 'run.reaped';
  sessionKey: string;
  runId: string;
  parentRunId: string | null;
  rootRunId: string | null;
  turnId: string | null;
  reason: string;
}

/**
 * A `running` run's lease has ended with NO positive death signal (G-391.5):
 * reported, never ended. `reason`: `process_alive`, `process_unknown`,
 * `host_live` or `host_unknown`.
 */
export interface RunSuspect extends Omit<RunReaped, 'type'> {
  type: 'run.suspect';
}

/**
 * The run reaper's index was full (G-391.5): `dropped` running runs were pushed
 * out of it since the last sweep that said so, and the reaper will never look
 * at them. Emitted once per sweep that finds any, so the cap is never silent.
 * `max` is the index's cap (5000). Not a run's event: no run lineage.
 * `sessionKey` is the index's own record key (`prism-harness:runs:running`),
 * so every event in the union still carries a `sessionKey`.
 */
export interface RunIndexOverflowed {
  type: 'run.index_overflowed';
  sessionKey: string;
  dropped: number;
  max: number;
}

/**
 * A run ended cancelled (G-285's shape). The reaper emits it, instead of
 * `run.reaped`, for a dead run whose cancel had been requested.
 */
export interface RunFailed extends HarnessAgentTag {
  type: 'run.failed';
  runId: string;
  sessionKey: string;
  /**
   * Why it failed, as the harness describes it: a fixed text with the
   * error's class name and harness code, never the exception's message
   * (this package has no content-capture setting), or a structured run's
   * error code.
   */
  failure: string;
  steps: number;
  at: string;
}

/**
 * A person asked for a run to stop, and the flag is now durable (G-285).
 *
 * Emitted by `Session.cancel()` the moment the flag is written, in the process
 * that wrote it, once, and always BEFORE the run's `run.cancelled`. The run
 * may be executing in another process: it stops at its next step or tool, and
 * that process emits `run.cancelled`. A tool call already running is not
 * interrupted. The tags are the ones the run recorded when it began.
 */
export interface RunCancelRequested extends HarnessAgentTag {
  type: 'run.cancel_requested';
  runId: string;
  sessionKey: string;
  parentRunId: string | null;
  rootRunId: string | null;
  /** The ACP turn the run serves, when it serves one. */
  turnId: string | null;
  /** `running`: the run stops at its next check. `parked`: it was waiting on a person and is now settled. */
  state: 'running' | 'parked';
  at: string;
}

/**
 * A run ended because a person cancelled it, or the run tree it belongs to
 * (G-285). Terminal: the run never resumes, and any approval it was waiting
 * on reads as settled-cancelled.
 *
 * Emitted INSTEAD of `run.finished` or `run.failed`, never beside them, and
 * after its `run.cancel_requested`. A run parked on a person is settled by
 * `Session.cancel()`, which emits both.
 */
export interface RunCancelled extends HarnessAgentTag {
  type: 'run.cancelled';
  runId: string;
  sessionKey: string;
  parentRunId: string | null;
  rootRunId: string | null;
  turnId: string | null;
  at: string;
}

/**
 * A plan was written (G-360): drafted, decided, settled, answered, resumed,
 * cancelled or swept, inside a run or outside one.
 *
 * COUNTS AND IDS ONLY, and a fixed size, so it fits a broadcast payload cap
 * with room to spare. A client that sees a new revision fetches the plan from
 * the host (`PlanHandle.current()`). No title, instruction, note, question or
 * answer travels here. `runId` is the run that made the write, or '' for a
 * host call made outside a run.
 */
export interface PlanUpdated extends HarnessAgentTag {
  type: 'plan.updated';
  sessionKey: string;
  runId: string;
  planId: string;
  revision: number;
  status: string;
  holdingApprovalId: string | null;
  counts: { total: number; todo: number; running: number; held: number; waiting: number; done: number; failed: number; skipped: number };
}

/**
 * A plan stopped because its shared budget is spent (G-366). Emitted once,
 * when `advance()` blocks the plan for it; `resume()` refuses such a plan.
 * Counts only; no plan text.
 */
export interface PlanBudgetExhausted extends HarnessAgentTag {
  type: 'plan.budget_exhausted';
  sessionKey: string;
  planId: string;
  /** Always `plan_budget_exhausted`, the code all three languages use. */
  code: 'plan_budget_exhausted';
  /** Which limit: `steps`, `cost` or `cost_unmetered`. */
  limit: string;
  steps: number;
  costUsd: number;
  at: string;
}

/**
 * The harness left out one or both of its OWN cache breakpoints for a run, so
 * the request stays within the provider's rules instead of being refused.
 * Emitted once per run that drops at least one, when the run's layout is laid
 * out, and never for a run that drops none. A host's own marks are never
 * dropped, so they never appear here.
 *
 * CODES ONLY, never prompt text. `mark` is `system` (the breakpoint on the
 * first system block) or `conversation` (the moving mark); `reason` is
 * `budget` (the host's marks fill the provider's limit), `ttl_order` (a
 * longer TTL would follow a shorter one), `host_automatic` (the host already
 * set the moving mark) or `verified_budget` (the built request still held more
 * than the limit). The same list the request's `layout.dropped` carries.
 */
export interface CacheMarksDropped extends HarnessAgentTag {
  type: 'cache.marks_dropped';
  sessionKey: string;
  runId: string;
  provider: string;
  model: string;
  dropped: DroppedMark[];
}

/**
 * A mark from a tool's output, which is data and never a breakpoint: core
 * removed it before the request was sent. `type` is the result block's type
 * (`tool_result`, or a replayed block's type), `id` its tool call id; each
 * is null when the row held something that is not a code.
 */
export interface ProviderToolOutputMark {
  origin: 'tool_output';
  reason: string;
  type: string | null;
  id: string | null;
  step: number;
}

/** A breakpoint core gave up to fit the provider's rules (`location` is where the request held it, or null when that is not a code). */
export interface ProviderBreakpointMark {
  origin: string;
  location: string | null;
  reason: string;
  step: number;
}

/** One mark core dropped, with the keys core gives it, in core's order. */
export type ProviderDroppedMark = ProviderToolOutputMark | ProviderBreakpointMark;

/**
 * Prism core left cache marks out of a request it was about to send for a
 * run: marks in tool output, and breakpoints a provider's budget gave up.
 * Core's report, passed on as core gives it, once per report: once per
 * request that dropped anything, and never with an empty list.
 *
 * The harness has no provider dependency, so the report reaches it through
 * the model client: `LlmRequest.onCacheMarksDropped`, which a client built on
 * prism-ts hands to `withOnCacheMarksDropped()`. Each mark carries only
 * core's keys, so it never holds tool output, whatever a client passes.
 * Codes only: a type, id or location that is not one is null, and a mark
 * whose origin or reason is not one is left out. `step` is the request within
 * the provider call (0 for its first); the event's `step` is the lowest of its
 * marks'.
 *
 * Observation only: a listener that throws is reported, as for every event,
 * and the request is still sent.
 */
export interface ProviderCacheMarksDropped extends HarnessAgentTag {
  type: 'provider.cache_marks_dropped';
  sessionKey: string;
  runId: string;
  provider: string;
  model: string;
  step: number;
  marks: readonly ProviderDroppedMark[];
}

/**
 * A skill the run read brought tools into its offer mid-turn (G-391.4).
 *
 * Only ever tools the run was authorised to offer when it started: the
 * skill's declared tools that went through the same resolution, approval
 * gating and authorisation as the rest of the offer, and were held back
 * until the skill was read. Emitted when the next provider request offers
 * them. Names only, in declared order.
 */
export interface ToolsActivated extends HarnessAgentTag {
  type: 'tools.activated';
  sessionKey: string;
  runId: string;
  skill: string;
  names: readonly string[];
  parentRunId: string | null;
  rootRunId: string;
}

/**
 * A person's message, injected while the run was working, was delivered to
 * the model at a step boundary (G-391.4).
 *
 * Emitted once per message, AFTER the message is recorded in the thread and
 * before the provider request that carries it. It names the step the message
 * followed and nothing else: never the text, which is the person's content
 * and is in the thread for anyone allowed to read it.
 */
export interface RunInputInjected extends HarnessAgentTag {
  type: 'run.input_injected';
  sessionKey: string;
  runId: string;
  /** The number of model steps the run had taken when the message was delivered. */
  step: number;
  parentRunId: string | null;
  rootRunId: string;
}

export type HarnessListener = (event: HarnessEvent) => void;

export class HarnessEvents {
  readonly #listeners: HarnessListener[] = [];

  /** Returns an unsubscribe function, so a caller can stop listening. */
  listen(listener: HarnessListener): () => void {
    this.#listeners.push(listener);

    return () => {
      const index = this.#listeners.indexOf(listener);
      if (index >= 0) this.#listeners.splice(index, 1);
    };
  }

  /**
   * Deliver an event to every listener.
   *
   * A THROWING LISTENER MUST NOT BREAK THE RUN. Telemetry that takes down the
   * thing it observes is worse than no telemetry, and a listener is by
   * definition somebody else's code. Failures are collected and reported after
   * every listener has had its turn.
   */
  emit(event: HarnessEvent): void {
    const failures: unknown[] = [];

    for (const listener of [...this.#listeners]) {
      try {
        listener(event);
      } catch (error) {
        failures.push(error);
      }
    }

    // Reported by the named-class rule (G-387 round 12): never String() of
    // what was thrown, which itself throws for a value with no prototype or
    // a throwing toString, and would carry the listener's own text. Nothing
    // here may throw, so emit() never breaks the run it reports on.
    if (failures.length > 0 && typeof process !== 'undefined') {
      for (const failure of failures) {
        try {
          process.emitWarning(`A prism-harness event listener threw while handling [${event.type}]: ${failureName(failure)}.`);
        } catch {
          // A host's warning handler that throws is the host's; the run goes on.
        }
      }
    }
  }

  /** For a consumer that wants to persist or forward the event as data. */
  static toObject(event: HarnessEvent): JsonObject {
    return { ...event } as unknown as JsonObject;
  }
}
