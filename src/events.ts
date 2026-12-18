import { failureName } from './failures.js';
import type { JsonObject } from './json.js';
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
  | RunFellBack
  | RunFallbackSkipped
  | RunAwaitingTool
  | RunPendingToolSettled
  | RunHeldToolsCancelled
  | RunResumeLeftForHost
  | RunContinued
  | ToolAutoAllowed
  | ToolApprovalAsked
  | ToolApproved
  | ToolDenied
  | ToolApprovalExpired
  | PlanUpdated
  | PlanBudgetExhausted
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
  /**
   * True only on a `step_finish` whose model step ended cleanly with nothing
   * in it: no visible text, no tool call (G-391.3). On the event, never in
   * the step: the RunStep wire contract (g282.1) is unchanged.
   */
  blank: boolean;
}

/**
 * A run asked the model again after a blank end_turn (G-391.3): one per
 * continuation, before it is sent. It carries NO text, the model's or the
 * continuation's; `attempt` of `max` says how far the bounded loop has gone.
 * Observation only: a listener that throws never stops the run.
 */
export interface RunContinued extends HarnessAgentTag {
  type: 'run.continued';
  runId: string;
  sessionKey: string;
  /** Always `blank_end_turn`. */
  reason: string;
  attempt: number;
  max: number;
  parentRunId: string | null;
  rootRunId: string;
  at: string;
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
  /**
   * What the host must do with the run (G-391.3): `completed`, `empty`,
   * `awaiting_approval`, `max_steps`, `max_tokens`, `refusal`.
   * `finishReason` reads `empty` on an empty run, never `stop`.
   */
  outcome: string;
  /** Normalised provider truth: end_turn, max_tokens, max_turn_requests, refusal; or null. */
  stopReason: string | null;
  /** The provider's own stop reason, a short token, or null. */
  providerStopReason: string | null;
  /** Blank end_turn continuations the run took. */
  blankContinuations: number;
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

/** One provider/model binding on the wire: never a credential. */
export interface FallbackBindingWire {
  provider: string;
  model: string;
  account: string | null;
}

/**
 * A step's call failed on an availability failure and the step is being
 * tried on the next binding the host listed.
 *
 * `reason` is `rate_limited`, `overloaded`, `server_error`, `connection` or
 * `stalled` (reserved; nothing produces it yet). A switch loses
 * the provider's prompt cache: `cacheLost` says so. `primaryMayStillBill` is
 * true only for `stalled`, so a ledger counts both calls.
 */
export interface RunFellBack extends HarnessAgentTag {
  type: 'run.fell_back';
  sessionKey: string;
  runId: string;
  parentRunId: string | null;
  rootRunId: string;
  from: FallbackBindingWire;
  to: FallbackBindingWire;
  reason: 'rate_limited' | 'overloaded' | 'server_error' | 'connection' | 'stalled';
  primaryMayStillBill: boolean;
  cacheLost: true;
  at: string;
}

/**
 * A listed binding was passed over for a step:
 * `non_portable_content` (the conversation carries a provider file id, and
 * nothing is re-uploaded) or `limit_exhausted` (a window read for its account
 * and provider is empty and not yet reset).
 */
export interface RunFallbackSkipped extends HarnessAgentTag {
  type: 'run.fallback_skipped';
  sessionKey: string;
  runId: string;
  parentRunId: string | null;
  rootRunId: string;
  binding: FallbackBindingWire;
  reason: 'non_portable_content' | 'limit_exhausted';
  at: string;
}

/**
 * A run's step started a tool that outlasts the turn, and the run is waiting
 * for it. Its run status is `awaiting_tool`; `run.finished` is NOT
 * emitted. The ids of the pending calls and the latest deadline (unix
 * seconds); never a capability, never a hash.
 */
export interface RunAwaitingTool extends HarnessAgentTag {
  type: 'run.awaiting_tool';
  sessionKey: string;
  runId: string;
  parentRunId: string | null;
  rootRunId: string;
  toolCallIds: readonly string[];
  deadlineAt: number;
  at: string;
}

/**
 * A held call settled and its result is recorded: once per held
 * call, when the step that held it is recorded and every durable decision
 * about it (the step, a cancel, the run's end, the resume) is made.
 *
 * `completedBy` is WHO COMPLETED IT, a trust property: the actor the host
 * named on the completing call (`Session.completeTool()` or
 * `expirePendingTools()` with `RunContext.metadata(null, actor)`), or `host`
 * when it named none, and for calls a cancel settled or a request found
 * expired. Never a value the model, the tool's output, the job or the turn
 * that went pending asserted. `status` is `done`, `expired` or `cancelled`.
 */
export interface RunPendingToolSettled extends HarnessAgentTag {
  type: 'run.pending_tool_settled';
  sessionKey: string;
  runId: string;
  parentRunId: string | null;
  rootRunId: string | null;
  turnId: string | null;
  toolCallId: string | null;
  toolName: string;
  status: 'done' | 'expired' | 'cancelled';
  completedBy: string;
  at: string;
}

/**
 * A run that had ALREADY ENDED (failed or completed) while its step was held
 * had its held tools cancelled: their calls are settled and
 * `session.run()` reads `held_cancelled: true` (its own durable key, never
 * the run row). The run's own status and end stand,
 * so this is never `run.cancelled`. Closes `run.cancel_requested`
 * (`ended_holding`). `toolCallIds`: the calls the cancel settled (those still
 * pending when it came).
 */
export interface RunHeldToolsCancelled extends HarnessAgentTag {
  type: 'run.held_tools_cancelled';
  sessionKey: string;
  runId: string;
  parentRunId: string | null;
  rootRunId: string | null;
  turnId: string | null;
  toolCallIds: readonly string[];
  at: string;
}

/**
 * Every held call of a waiting run settled, but its resume could not run
 * (most often: the session lock was not free within `lock_wait`). The run's
 * status stays `awaiting_tool` and nothing resumes it on its own: the host
 * continues it with an empty-prompt send. `reason` names the failure by its
 * class (and a harness error's code), never its message.
 */
export interface RunResumeLeftForHost extends HarnessAgentTag {
  type: 'run.resume_left_for_host';
  sessionKey: string;
  runId: string;
  turnId: string | null;
  reason: string;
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
  /**
   * `running`: the run stops at its next check. `parked`: it was waiting on a
   * person and is now settled. `awaiting_tool`: it was waiting on
   * tools that outlast its turn; its pending calls settle as interrupted and
   * `run.cancelled` follows them. `ended_holding`: it had already ended
   * (failed or completed) with its step still held; only its held tools are
   * cancelled, and `run.held_tools_cancelled` closes it, never `run.cancelled`.
   */
  state: 'running' | 'parked' | 'awaiting_tool' | 'ended_holding';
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
