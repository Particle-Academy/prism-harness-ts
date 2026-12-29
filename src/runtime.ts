import { AsyncLocalStorage } from 'node:async_hooks';
import { randomUUID } from 'node:crypto';
import { validateAgent } from './address.js';
import type { JsonObject, JsonValue } from './json.js';
import { clone, isJsonObject } from './json.js';
import { HARNESS_RECORDING, fenceRun, recordingInRun, withThreadSnapshots } from './thread.js';
import type { Clock } from './store-task-source.js';
import type { Thread, ThreadMessage } from './thread.js';
import {
  assistantRow,
  approvalToolScope, approvalRunSteps, pausedRunState, turnDecisions,
  turnSteps,
  toolResultEntry,
  toolResultRow,
  type ApprovalDecisionEntry,
  type ApprovalRequestEntry,
  type AssistantRow,
  type ToolResultEntry,
  type ToolResultRow,
  unusableStoredCalls,
  ambiguousCalls,
  pendingApprovalIds,
  unresolvedApprovalIds,
  endedByStartRow,
  indexAt,
  pairStepApprovals,
  positionAt,
  repeatedStepSettled,
  stepResultsByPosition,
  pausedStepIndex,
  REPEATED_CALL_ID,
  NOT_RUN_KEY,
  REPEATED_CALL_ID_RESULT,
  REPLACED_STEP_KEY,
  ARGUMENTS_AS_SENT,
  answeringStep,
  isToolStep,
  askedBefore,
  bindsCall,
  stepCalls,
  unusableCallRecord,
  sealedCalls,
  storedAsRun,
  type ToolCallRow,
  UNBOUND_APPROVAL_RESULT,
  NOT_OFFERED_RESULT,
  notOfferedEntry,
  unsuppliedAtPark,
  ownRequests,
  stepResultsByPosition as answeredCalls,
  stepAnswers,
  startedRow,
  isStartedRow,
  ANSWERS_STEP_KEY,
  STARTED_KEY,
  UNSTARTED_RESULT,
  START_DENIED_RESULT,
  unansweredUngatedCalls,
  interruptedEntry,
  PARK_MARK_KEY,
  UNSUPPLIED_AT_PARK_KEY,
  offerDigest,
} from './thread-rows.js';
import {
  ASKED_MORE_THAN_ONCE,
  CANCELLED_RESULT,
  DENIED_RESULT,
  INTERRUPTED_RESULT,
  NOT_OPEN_RESULT,
  REPLACED_STEP_RESULT,
  answeredWithout,
  applicationResult,
  applicationResults,
  approvalSuperseded,
  approvalToolScope as approvedScope,
  askedEarlier,
  ofTheApplication,
  shownAResult,
  askedUnder,
  isOutcome,
  mayHaveRunUnasked,
  neededNobody,
  noComesTooLate,
  refusedCalls,
  repeatableRows,
  repeatsCallIds,
  replacedStepCalls,
  requestView,
  resultOwners,
  standingResults,
  startedCalls,
  startedDecisions,
  stepAt,
  storedResult,
  supersededAt,
  threadView,
  unclearTexts,
  unstoredCalls,
  unstoredTexts,
  unusableStoredCalls as storedArgumentsRefused,
  withOwnYeses,
} from './stored-outcomes.js';
import { approvalExpires, expiredApproval, notForTheApp } from './older-step-calls.js';
import { looksLike, losesDigits, questionsApart, showsNothing, text as idText } from './unclear-questions.js';
import { refusedBeforeGenerating } from './failed-request.js';
import { markStartedCalls, startedCallsLine, type StartedCall } from './started-calls.js';
import { usableArguments } from './tool-arguments.js';
import { admitAttachments } from './attachments.js';
import { HarnessError } from './errors.js';
import { errorCode, failureName, runFailure } from './failures.js';
import type { HarnessEvent, HarnessEvents, ToolDecisionEvent } from './events.js';
import { ToolPolicy, argsDigest } from './tool-policy.js';
import type { AgentMode, ModeRegistry } from './modes.js';
import { inOwnTurnScope, type ChildRefs, type RunState, type Session } from './session.js';
import { underAncestors, type RunWriteFence } from './lease-write.js';
import { schemaName, schemaProblems } from './structured.js';
import { MAX_DEPTH, RunBudget, RunContext, RunLedger, bindingRoute, type ModelBinding, type RunStop, type Subagent } from './subagents.js';
import { RunTrees, type RunTreeRef, type TreeMembership } from './run-trees.js';
import { RunStarts, StartRefused, type StartMark } from './run-starts.js';
import { RunBudgets, type AllowanceFacts } from './run-budgets.js';
import { PLAN_BUDGET_EXHAUSTED, type RunContextKind } from './plans/budget.js';
import { ASKED_FOR_PLAN_KEY, PLAN_CANCELLED, PLAN_GONE, liveSteps, planKey, planStepsIn, planStopped, resumedSteps, standingSteps, takeClaimedStep, type PlanStepRef, type PlanStop } from './plan-steps.js';
import { ASKED_SUBAGENTS_KEY, askedSubagents, sameSubagent, subagentIn, wasAskedAbout } from './asked-subagents.js';
import { behindPolicies, refusedBeforeStart, subagentOf, type HarnessTool, type ResolvedTool, type ToolAuthorizer, type ToolRegistry } from './tools.js';
import { settleWithRefusalScope } from './refusals.js';
import { RunStepTagger, StepChannel, type RunStep, type ToolCallOutcome } from './steps.js';
import { planApprovalGate } from './plans/tools.js';
import { inRunTool, type SkillRegistry } from './skills.js';
import { ToolOffer } from './tool-offer.js';
import { InjectedInput, type InjectionConfig } from './injected-input.js';

/**
 * What the runtime needs from a model, and NOTHING MORE.
 *
 * An INTERFACE rather than a dependency on `prism-ts`. The loop below — steps,
 * budgets, approvals, thread recording, events — is the part worth porting, and
 * none of it needs to know how a request reaches a provider. Keeping the seam
 * here also means this package stays at zero dependencies and a consumer can
 * drive it with `prism-ts`, with their own client, or with a fake in a test.
 *
 * The reference couples these because Prism is already a dependency there.
 */
export interface LlmRequest {
  /** Optional ceiling the model client must pass to its provider request. */
  maxOutputTokens?: number;
  systemPrompt: string;
  /** The conversation so far, serialized — oldest first. */
  messages: readonly JsonObject[];
  tools: readonly HarnessTool[];
  provider: string;
  model: string;
  /**
   * The mode's `provider_options`, unchanged. A client passes them to its
   * provider call (for prism-ts, `withProviderOptions()`); the harness does not
   * interpret them.
   */
  providerOptions: Readonly<JsonObject>;
  /**
   * The JSON Schema a structured turn asks the answer to satisfy.
   *
   * Absent on an ordinary turn. A client passes it to its provider's structured
   * mode (for prism-ts, `Prism.structured().withSchema()`) and returns what it
   * parsed as `structured`; the harness checks that against this same schema
   * before the caller sees it.
   */
  schema?: Readonly<JsonObject>;
}

export interface LlmToolCall {
  id: string;
  name: string;
  arguments: JsonObject;
  /**
   * The ids a provider keys the call's result and reasoning by, when they differ
   * from `id`. OpenAI's Responses API answers a `function_call` by its `call_id`,
   * and replays the reasoning item it came from by id. Recorded on the call, as
   * prism's ToolCall stores them, so the next request can send them back.
   */
  resultId?: string | null;
  reasoningId?: string | null;
  reasoningSummary?: readonly JsonValue[] | null;
}

export interface LlmResponse {
  text: string;
  toolCalls?: readonly LlmToolCall[];
  /** `stop`, `tool_calls`, `length`, … — the provider's own reason, passed through. */
  finishReason: string;
  /** Null when the provider does not report one. NOT zero — see `RunLedger.recordCost`. */
  costUsd?: number | null;
  /**
   * What the provider needs sent back with this turn on the next request, such
   * as Anthropic's `thinking` and `thinking_signature`. Recorded with the
   * assistant turn as `additional_content`, the key prism's AssistantMessage
   * uses, so a client built on prism-ts can pass `response.additionalContent`
   * straight through and read it back from `messages`.
   */
  additionalContent?: Readonly<JsonObject>;
  /**
   * The document a structured turn parsed out of `text`.
   *
   * Null when the text held none — an apology in prose, a truncated answer, a
   * fence that never closed. The harness tells that case apart from a document
   * with the wrong shape, because the caller's next move differs.
   */
  structured?: JsonValue | null;
}

export type LlmClient = (request: LlmRequest) => Promise<LlmResponse>;

export interface AgentResponse {
  runId: string;
  text: string;
  steps: number;
  /** NAMES only, in call order. */
  toolCalls: readonly string[];
  finishReason: string;
  /** Set when the run stopped because a tool needs a human. */
  pendingApprovals: readonly PendingApproval[];
  /** Set when the run stopped because the tree ran out of budget, or was cancelled. */
  stoppedBecause: string | null;
  /**
   * How many injected messages (G-391.4) were still undelivered when the run
   * ended: the turn finished before a step boundary took them. They are not
   * lost: the session's next turn opens with them.
   */
  injectionsCarried: number;
  /**
   * True when the step this turn parked on is still the paused step but
   * every approval it asked for was decided before the turn returned
   * (decision 8 as amended; round 18, A20; the reference's
   * decidedAwaitingResume): nothing is left to decide, and a resume (a send
   * with an empty prompt) acts on the decisions. `finishReason` is then
   * `awaiting_approval` with an EMPTY `pendingApprovals`: resume, and do not
   * wait for approvals to appear. False otherwise.
   */
  decidedAwaitingResume: boolean;
}

/**
 * One structured run's result: the document, and the text it was read from.
 *
 * BOTH, not one. `structured` is what the caller asked for, and `text` is what
 * the model actually sent — which is also exactly what the thread stored, so a
 * transcript and a parse can be compared rather than trusted.
 */
export interface StructuredAgentResponse extends AgentResponse {
  /**
   * Checked against the schema before it got here; a run that could not
   * produce one threw. `null` when the run stopped before any document: it
   * parked on approval (`finishReason` `awaiting_approval`, with
   * `pendingApprovals`) or was stopped by a budget. Resume it with
   * `sendStructured(session, '', schema)` once the approvals are answered.
   * A parked run is `null` even when its step's text held a document (some
   * providers keep text beside tool calls): nothing unvalidated is ever
   * returned here (G-405).
   */
  structured: JsonValue;
}

export interface PendingApproval {
  /** The APPROVAL id: what `recordApproval()` answers. Not the tool call id. */
  id: string;
  toolCallId: string;
  tool: string;
  arguments: JsonObject;
}

export interface AgentRuntimeOptions {
  /** Explicit true retains strict behavior. Explicit false now requires migration to the widening opt-out. */
  narrowRequestedTools?: boolean;
  /** Permit caller names to replace a LEGACY session's mode list. Named agents remain strict; authorizers still apply. */
  allowLegacyToolListWidening?: boolean;
  config?: RuntimeConfig;
  agents?: Record<string, RuntimeConfig>;
  client: LlmClient;
  modes: ModeRegistry;
  tools: ToolRegistry;
  authorizer?: ToolAuthorizer;
  events?: HarnessEvents;
  /**
   * Emit every run step as a `run.stepped` event. OFF BY DEFAULT: a step
   * carries tool arguments, tool results and model text, and an app that
   * records or forwards every event would otherwise capture them the moment it
   * upgraded. `streamSteps()` and `streamDecision()` yield steps either way.
   */
  stepEvents?: boolean;
  /**
   * Which approval-gated tools run without asking a person (G-326). Owned by
   * the HOST: passed per launch and replaced with `setToolPolicy()`. Never
   * sent to the model and never reachable from a tool. Defaults to
   * `ToolPolicy.none()`: everything that needs approval asks.
   */
  toolPolicy?: ToolPolicy;
  /**
   * Where the modes' skills are read from (G-391.4). With it, a mode that
   * names skills gets each skill's SKILL.md in its system prompt and a
   * `skill_read` tool for the files they reference, offered through the same
   * pipeline as every other tool; the tools a skill declares are held back
   * until the run reads it. Without it, skills are not wired (as before).
   */
  skills?: SkillRegistry;
  /**
   * A person's message injected into a running run with `Session.inject()`
   * (G-391.4). `max_pending` (default 5, hard maximum 20), `max_bytes`
   * (default 16384, hard maximum 65536) and `on_turn_end`: `next_turn` (the
   * default: the next turn opens with what the turn did not deliver) or
   * `continue` (the run takes one more step for it, through every gate, once
   * per run).
   */
  injection?: InjectionConfig;
  /**
   * Whole Unix seconds, for the run lease (G-387 round 18): a turn's lease
   * lasts `lock_ttl` seconds from when it was taken or last renewed (before
   * every model step and every tool call). Defaults to the system clock.
   */
  clock?: Clock;
}

/**
 * A response's tool calls as a LIST, in order (round 18, N1). A client may
 * key them from 1, as a core does when a reasoning item comes first: a sparse
 * array, or a JSON object {"1": call, "2": call}. Either is read as the list
 * of its calls in key order, and an entry that is no object is no call.
 * Anything else that is not a list holds no calls: the reply itself is kept.
 */
function responseToolCalls(value: unknown): LlmToolCall[] {
  if (value === undefined || value === null) return [];
  if (Array.isArray(value)) return (value as unknown[]).filter((call): call is LlmToolCall => typeof call === 'object' && call !== null);
  if (typeof value === 'object' && Object.getPrototypeOf(value) === Object.prototype) {
    const keys = Object.keys(value);
    if (keys.every((key) => /^(0|[1-9][0-9]{0,8})$/.test(key))) {
      return keys.map(Number).sort((a, b) => a - b).map((key) => (value as Record<string, LlmToolCall>)[String(key)]!).filter((call) => typeof call === 'object' && call !== null);
    }
  }
  return [];
}

/** The tools of the calls a person approved in the step that waits last, whatever list the step names. */
function approvedToolNames(messages: readonly ThreadMessage[]): string[] {
  return approvedScope(withOwnYeses(messages).map(({ message: { harness_tool_names: _list, ...message } }): JsonObject => message))?.names ?? [];
}

/** The system clock in whole Unix seconds (the run lease's default clock). */
export const systemSeconds: Clock = () => Math.floor(Date.now() / 1000);

/** One human decision on a pending approval. `approvalId` is `PendingApproval.id`. */
export interface ApprovalDecision {
  approvalId: string;
  approved: boolean;
  reason?: string | null;
}

/** What the step paths thread through a turn. */
interface Stepping {
  /** Absent for a send() that only takes the session lock (a resumed root). */
  tagger?: RunStepTagger;
  /** The id to run under, when the step path has already claimed one. */
  runId?: string;
  /** True when that id is a parked run's own, continued. */
  resuming?: boolean;
  /** True when the caller already holds the session lock for the whole turn. */
  locked?: boolean;
  /** True when this turn should mix `plan_updated` steps in itself (G-360); a decision stream watches before its decision steps. */
  watchPlan?: boolean;
}

/** A call every policy let through: the tool to run, and its own copy of the arguments (null when they are no object). */
interface Ready {
  tool: HarnessTool;
  args: JsonObject | null;
}

/**
 * What the model reads of a call that this run does not start: `otherwise`,
 * but that it may have run where its step has no mark of the harness and the
 * mode asks nobody about it. (Where its approval has no mark either it does
 * not get here, see `unstoredTexts`.)
 */
function notStartedText(messages: readonly { harness?: true }[], step: number, gated: boolean, otherwise: string): string {
  return messages[step]?.harness !== true && !gated ? INTERRUPTED_RESULT : otherwise;
}

/** What the model reads of a call that has not started when its step is replaced: a step without the harness's mark may have run before. */
function replacedText(messages: readonly { harness?: true }[], step: number): string {
  return messages[step]?.harness === true ? REPLACED_STEP_RESULT : INTERRUPTED_RESULT;
}

/**
 * What a call of a running step was answered with since the step was stored, or null while it is still to run. `told` is
 * what the reader of the steps hears of it, or null for nothing. The rows are read once and are gone when this returns:
 * they hold the arguments of every stored call, and the call that runs next needs that room.
 */
async function answeredMeanwhile(thread: Thread, position: number, runId: string, at: number): Promise<{ told: string | null; outcome: ToolCallOutcome } | null> {
  const { rows, messages } = await thread.settledRead();
  const index = messages.findIndex((entry) => entry.position === position && entry.runId === runId && isToolStep(entry.message));
  // The thread was cleared while an earlier call ran: the step is gone, and nothing more of it runs.
  if (index === -1) return { told: NOT_OPEN_RESULT, outcome: REFUSED_CALL };
  // A result the application stored for the call while an earlier one ran is its outcome: it does not run.
  const stored = applicationResult(messages, index, at);
  if (stored !== undefined) return { told: stored, outcome: { ok: true } };
  if (stepAnswers(rows, indexAt(rows, position))[at] === 'result') return { told: null, outcome: REFUSED_CALL };
  // One stored in a form nobody can read: the call may have run, and nothing is stored for it.
  return startedCalls(withoutOwnStarts(messages, position), index).has(at) ? { told: INTERRUPTED_RESULT, outcome: REFUSED_CALL } : null;
}

/** A copy of a call's arguments, as JSON holds them, or null where it cannot be made: the call then does not run. */
function copiedArguments(value: JsonObject | null): JsonObject | null {
  try {
    const copy: unknown = clone(value as JsonObject);
    return isJsonObject(copy) ? copy : null;
  } catch {
    return null;
  }
}

/** The result of a call whose tool ran and handed back something JSON cannot hold. */
const UNWRITABLE_RESULT = 'The tool ran, but its result could not be written as JSON, so it is not shown. Running it again may repeat what it did.';

/** What a tool handed back, as the text the model is sent (nothing is `null`), or undefined where JSON cannot hold it. */
function writtenResult(result: unknown): string | undefined {
  if (typeof result === 'string') return result;
  try {
    // A function, a symbol, or a toJSON that gives undefined writes nothing at all.
    return JSON.stringify(result ?? null) as string | undefined;
  } catch {
    return undefined;
  }
}

const notAnObject = (tool: string): string => `Not run: the arguments for ${tool} are not a JSON object.`;

const notAvailable = (tool: string): string => `Not run: ${tool} is not available to this run.`;

const notAuthorized = (tool: string): string => `Not run: this call to ${tool} is not authorized.`;

/** What the model reads of a call that was not started because its run was stopped by its host or out of time. */
const RUN_STOPPED = 'Not run: this run was stopped before this call was started. Call the tool again if it is still needed.';

/** What the model reads of a call that needed nobody when its step began and needs a person now. */
const needsApprovalNow = (tool: string): string => `Not run: ${tool} now needs a person's approval. Call the tool again if it is still needed, and the person will be asked.`;

/** Whether a mode lists the tool. */
const listed = (mode: AgentMode, tool: string): boolean => mode.tools.includes('*') || mode.tools.includes(tool);

/** Whether the mode the session has now has the tool; a run offers what it was given while it is still its own `mode`. */
const inMode = (current: AgentMode, mode: AgentMode, tool: string): boolean => current === mode || listed(current, tool);

/**
 * The decision that stands for an approval, given the one that stood before
 * (G-401): a DENIAL is final. Once a denial is recorded it stands; an
 * approval stands only while there is no denial.
 */
function standingDecision<T extends { approved: boolean }>(previous: T | undefined, next: T): T {
  if (previous !== undefined && !previous.approved) return previous;
  if (!next.approved) return next;
  return previous ?? next;
}

/** A tool call's result as recorded, and how it ended. */
interface Invoked {
  entry: ToolResultEntry;
  outcome: ToolCallOutcome;
  /** A linked child's approved call the policy now refuses: the run fails with it. */
  revoked?: HarnessError;
}

/**
 * The result of each call of a step after a linked child's refused approved
 * call: not run, because the child's run ended at that refusal. One
 * fixed text in every language.
 */
const CHILD_RUN_REVOKED_RESULT = 'Not run: an earlier call in this step was refused by the tool authorization policy, and the subagent run ended.';

/** What an approved call reads when the run it was approved in cannot be accounted for. */
const UNACCOUNTED_APPROVAL_RESULT = 'Not run: the run this call was approved in cannot be accounted for.';

const REFUSED_CALL: ToolCallOutcome = { ok: false, code: 'tool_call_refused', refused: true };

/**
 * What a tool call a person's cancel stopped records instead of running
 * (G-285). The same words in every port (the reference's
 * CancelGuardedTool::REFUSAL). The harness never reads a result back to
 * decide a cancel: a tool returning these words is just a tool's text.
 */
export const CANCELLED_TOOL_RESULT = CANCELLED_RESULT;

export interface RuntimeConfig {
  provider?: string | null;
  model?: string | null;
  max_steps_ceiling?: number | null;
  max_output_tokens_per_call?: number | null;
  lock_ttl?: number;
  lock_wait?: number;
  /**
   * The most a named agent may spend, in USD, within one run TREE (G-321 E).
   *
   * Evaluated against the tree's own ledger, so it narrows the tree's spend and
   * never opens a second account. Per tree only: a per-day window is not
   * implemented. A provider that reports no cost cannot be held to it, so an
   * agent with a ceiling fails closed (`budget_unpriced`) once one does.
   */
  spend_ceiling?: number | null;
}

export interface EffectiveTool {
  name: string;
  owner: string;
  source: string;
}

/**
 * The loop: prompt in, turns out, everything recorded.
 *
 * Three properties matter more than the mechanics.
 *
 * **Every step is checked against the budget BEFORE it is taken**, not after.
 * Checking afterwards means the step that broke the limit has already been
 * paid for, which makes a budget a report rather than a control.
 *
 * **An approval stops the run and is written to the THREAD**, not held in
 * memory. That is what makes it survive: the approval a person grants this
 * morning is a durable row, so the worker that resumes tonight — a different
 * process, possibly after a deploy — reads the same answer.
 *
 * **A tool that needs approval and has none DOES NOT RUN.** Failing closed is
 * the only safe direction: an unanswered approval that executed anyway is
 * exactly the outcome the whole mechanism exists to prevent.
 */
/** How long resolving approvals may hold the session lock: long enough for a tool to run. */
const RESOLUTION_LOCK_SECONDS = 300;

/** How long a second worker waits for that lock before giving up without running anything. */
const RESOLUTION_WAIT_SECONDS = 30;

export class AgentRuntime {
  /** The plan steps each running turn works for, by run id; no entry for a turn that works for none. */
  readonly #planSteps = new Map<string, readonly PlanStepRef[]>();
  /** A subagent child run's tree and plan budget references, by run id, while it runs. */
  readonly #childRefs = new Map<string, { tree: RunTreeRef | null; planLedger: { session: string; plan: string } | null }>();
  /** Each running run's hold release (#turnIn), so #finish releases BEFORE run.finished (round 13). */
  readonly #releases = new Map<string, () => Promise<void>>();
  readonly #client: LlmClient;

  readonly #modes: ModeRegistry;

  readonly #tools: ToolRegistry;

  readonly #authorizer?: ToolAuthorizer;

  readonly #events?: HarnessEvents;
  /** The contexts whose run began and ended with an error: its own end was announced. */
  readonly #reported = new WeakSet<RunContext>();
  readonly #config: RuntimeConfig;
  readonly #agents: Record<string, RuntimeConfig>;
  readonly #narrowRequestedTools: boolean;
  readonly #stepEvents: boolean;
  readonly #skills?: SkillRegistry;
  readonly #injection: InjectionConfig;
  #toolPolicy: ToolPolicy;
  readonly #clock: Clock;
  /** Each live turn's lease renewal, by run id (G-387 round 18). */
  readonly #leases = new Map<string, () => Promise<void>>();
  /** Each live turn's lease condition, by run id: what a person's delivered row is written under. */
  readonly #leaseConditions = new Map<string, { key: string; token: string }>();
  /**
   * The tools a resumed run must gate whatever its mode says (round 18, A2),
   * by run id: `person` (the resumed step had no trusted offer) need a
   * person's recorded approval, which neither the mode nor the host
   * ToolPolicy waives; `ordinary` (a trusted offer) are gated as the mode
   * gates, the ToolPolicy shortcut included.
   */
  readonly #resumeGates = new Map<string, { person: ReadonlySet<string>; ordinary: ReadonlySet<string> }>();

  /** The turns of this runtime that run now (`enclosingTurns`), by run id. */
  readonly #enclosing = new Map<string, EnclosingTurn>();

  constructor(options: AgentRuntimeOptions) {
    if (options.stepEvents !== undefined && typeof options.stepEvents !== 'boolean') throw new TypeError('stepEvents must be a boolean');
    this.#stepEvents = options.stepEvents === true;
    if (options.narrowRequestedTools !== undefined && typeof options.narrowRequestedTools !== 'boolean') throw new TypeError('narrowRequestedTools must be a boolean');
    if (options.allowLegacyToolListWidening !== undefined && typeof options.allowLegacyToolListWidening !== 'boolean') throw new TypeError('allowLegacyToolListWidening must be a boolean');
    if (options.narrowRequestedTools === false) throw new TypeError('narrowRequestedTools: false is no longer supported. Remove it; use allowLegacyToolListWidening: true only to explicitly permit legacy tool-list widening.');
    if (options.narrowRequestedTools === true && options.allowLegacyToolListWidening === true) throw new TypeError('narrowRequestedTools: true conflicts with allowLegacyToolListWidening: true.');
    this.#narrowRequestedTools = options.allowLegacyToolListWidening !== true;
    this.#client = options.client;
    this.#clock = options.clock ?? systemSeconds;
    this.#modes = options.modes;
    this.#tools = options.tools;
    this.#authorizer = options.authorizer;
    this.#events = options.events;
    this.#skills = options.skills;
    this.#injection = { ...options.injection };
    this.#config = { ...options.config };
    this.#agents = Object.fromEntries(Object.entries(options.agents ?? {}).map(([agent, config]) => {
      validateAgent(agent); validateRuntimeConfig(config); return [agent, { ...config }];
    }));
    validateRuntimeConfig(this.#config);
    this.#toolPolicy = this.#admitPolicy(options.toolPolicy ?? ToolPolicy.none());
  }

  /**
   * Deliver an event on this runtime's listeners.
   *
   * @internal Used by `Session.cancel()`, which announces a cancel in the
   * process that wrote it (G-285).
   */
  announce(event: HarnessEvent): void {
    this.#events?.emit(event);
  }

  /** `run.cancelled`, with the run's tags, INSTEAD of `run.finished` or `run.failed` (G-285). */
  #announceCancelled(session: Session, runId: string, run: RunContext, turnId: string | null): void {
    this.#events?.emit({
      type: 'run.cancelled',
      runId,
      sessionKey: session.key(),
      parentRunId: run.parentRunId,
      rootRunId: run.rootRunId,
      turnId,
      at: new Date().toISOString(),
      ...(session.agent === null ? {} : { harnessAgent: session.agent }),
    });
  }

  /** @internal The injection settings (G-391.4), read by `Session.inject()`. */
  injectionConfig(): InjectionConfig {
    return this.#injection;
  }

  /** The host tool policy in force. */
  get toolPolicy(): ToolPolicy {
    return this.#toolPolicy;
  }

  /**
   * Replace the host tool policy (G-326).
   *
   * Applies from the next tool call. A call already waiting on a person keeps
   * waiting: a policy that would now allow it does not run it. A call the old
   * policy allowed that has not started yet is refused, not run, when the new
   * policy no longer allows it, so a revoke takes effect at once.
   *
   * Validated against the registered tools' declarations: a policy naming a
   * tool that declares `destructive` is refused and the old policy stays.
   *
   * @throws HarnessError `tool_policy_refused`
   */
  setToolPolicy(policy: ToolPolicy): void {
    this.#toolPolicy = this.#admitPolicy(policy);
  }

  #admitPolicy(policy: ToolPolicy): ToolPolicy {
    if (!(policy instanceof ToolPolicy)) throw new TypeError('toolPolicy must be a ToolPolicy.');

    return ToolPolicy.fromJson(policy.toJSON(), this.#tools.declarations());
  }

  #toolDecision(
    type: 'tool_auto_allowed' | 'tool_approval_asked' | 'tool_approved' | 'tool_denied' | 'tool_approval_expired',
    session: Session,
    runId: string,
    call: { id: string; name: string; arguments: unknown },
    tool: HarnessTool | undefined,
    decidedBy: ToolDecisionEvent['decidedBy'],
  ): void {
    this.#events?.emit({
      type,
      runId,
      sessionKey: session.key(),
      policyRevision: this.#toolPolicy.revision,
      server: tool?.server ?? null,
      tool: call.name,
      argsDigest: argsDigest(call.arguments),
      decidedBy,
      harnessAgent: session.agent,
    });
  }

  #setting<K extends keyof RuntimeConfig>(session: Session, key: K): RuntimeConfig[K] {
    const options = session.agent === null ? undefined : this.#agents[session.agent];
    return options && Object.hasOwn(options, key) ? options[key] : this.#config[key];
  }

  /**
   * The run under the agent's output ceiling. Its STEP ceiling,
   * max_steps_ceiling, is never applied here: it is one input of the run's
   * step allowance (RunBudgets.allowance, G-387), absolute on the run's
   * whole count under every context.
   */
  #boundedRun(session: Session, run: RunContext): RunContext {
    const output = this.#setting(session, 'max_output_tokens_per_call'), budget = run.budget;
    if (output == null) return run;
    return run.withBudget(new RunBudget(
      budget.maxSteps, budget.maxCostUsd, budget.maxSeconds,
      Math.min(budget.maxOutputTokensPerCall ?? output, output),
    ));
  }

  /**
   * What a run's step allowance is computed from (RunBudgets.allowance,
   * G-387), as it begins. `resumed` is the state of the parked run this turn
   * resumes, null for a turn that resumes nothing; `linked` says the session
   * is a subagent child (saved run tree references or a binding, on the
   * session or on its parked row). Returns the facts, and whether the turn
   * holds part of its delegation's step budget (settled when it ends).
   *
   * - A subagent child's ceiling is the runner's grant, saved when the
   *   runner started it: the delegation's budget for its whole life, until
   *   the runner starts it again. Every turn the runner did not start claims
   *   from it in one locked write (Session.claimChildSteps), so two turns on
   *   one child never both spend the same remainder. A linked session with
   *   no usable saved ceiling, or no usable count, fails closed.
   * - What a runner or host context has left is that context's own budget;
   *   a budget that is not a finite number has nothing left.
   * - The steps used are the most of: the delegation's count (live holds
   *   included), what the parked run wrote on the row it parked on
   *   (`harness_steps_used`, its children's steps included) and the model
   *   steps its own rows show. A malformed row count fails closed, as does
   *   a missing one on a child.
   */
  async #allowanceFacts(session: Session, runId: string, mode: AgentMode, kind: RunContextKind, execution: RunContext | undefined, resumed: ReturnType<typeof pausedRunState>, rows: readonly JsonObject[], linked: boolean, holdTtl: number, continues = false): Promise<{ facts: AllowanceFacts; claimed: boolean; readSteps: number | null }> {
    const max: unknown = execution?.budget.maxSteps;
    // The context's steps as `contextLeft` is read from them: the run is
    // narrowed from THIS count, so a step spent on the context after the
    // read is counted against it (G-387 round 8).
    const readSteps = execution == null ? null : execution.ledger.steps;
    const saved = kind === 'runner' ? null : await session.childCeiling();
    const facts: AllowanceFacts = {
      kind,
      modeSteps: mode.maxSteps,
      savedCeiling: saved === 'invalid' || (saved === null && linked) ? 0 : saved,
      contextLeft: execution == null || readSteps === null ? null : (typeof max === 'number' && Number.isFinite(max) ? Math.max(0, max - readSteps) : 0),
      stepsCeiling: this.#setting(session, 'max_steps_ceiling') ?? null,
      used: 0,
      treeLeft: null,
      planLeft: null,
      took: 0,
    };
    if (kind === 'runner') return { facts, claimed: false, readSteps };
    const closed = (base: AllowanceFacts): AllowanceFacts => {
      const ceiling = RunBudgets.allowance({ ...base, used: 0 }).ceiling;

      return { ...base, savedCeiling: ceiling, used: ceiling };
    };
    // A session that saved a child's ceiling was written by a version that
    // also writes the row count: an absent one there is not a legacy row.
    const rowClosed = resumed !== null && (resumed.stepsUsed === 'invalid' || (resumed.stepsUsed === null && facts.savedCeiling !== null));
    // Steps read from the rows can be the application's own: they count against the ceiling, never above it.
    const fromRows = (steps: number): number => (continues ? Math.min(steps, RunBudgets.allowance({ ...facts, used: 0 }).ceiling) : steps);
    const rowUsed = resumed === null || rowClosed ? 0 : Math.max(resumed.stepsUsed === 'invalid' ? 0 : resumed.stepsUsed ?? 0, fromRows(approvalRunSteps(rows) ?? 0));
    // G-409 (carried from 0.11.x #95): an empty send with no run context
    // CONTINUES the turn at the transcript tail, paused or not, so it starts
    // from the model steps that turn has taken (turnSteps(), capped at the
    // ceiling): no number of empty sends takes a turn past its step budget.
    const turnUsed = continues ? fromRows(turnSteps(rows)) : 0;
    if (facts.savedCeiling === null) return { facts: rowClosed ? closed(facts) : { ...facts, used: Math.max(rowUsed, turnUsed) }, claimed: false, readSteps };

    let claimedFacts: AllowanceFacts = closed(facts);
    await session.claimChildSteps(runId, Math.floor(Date.now() / 1000), holdTtl, (count) => {
      claimedFacts = count === null || rowClosed ? closed(facts) : { ...facts, used: Math.max(count, rowUsed) };

      return RunBudgets.allowance(claimedFacts).own_left;
    });

    return { facts: claimedFacts, claimed: true, readSteps };
  }

  /**
   * A runner start (G-387 round 7): READ every fact the start is decided
   * by, ask RunStarts.gate() once, and only on start commit, in order:
   * (a) the tree hold (and a plan hold, when one applies) in a conditional
   * locked write, refused if a race since the read shrank it; (b) the
   * child's records (binding, depth, ceiling with its count started again,
   * run tree and plan refs) in ONE locked write that re-checks a live turn
   * on the child, refused if a resume claimed it since; a refusal there
   * releases (a). Nothing before the gate writes: a refusal leaves every
   * record as it was. A read that fails throws, so the start is framed as
   * failed with nothing written. The run itself (c) begins in #turn.
   *
   * `host` is the context the subagent tool was wired with, when the child
   * runs in a parent turn's context instead: its cancel, time, steps and
   * cost stop the start too.
   */
  async #startRunner(session: Session, runId: string, prompt: string, mode: AgentMode, run: RunContext, membership: TreeMembership, context: RunContext, start: StartMark, runnerBinding: ModelBinding | null, savedRefs: ChildRefs, holdTtl: number): Promise<RunnerStart> {
    const host = start.host;
    // The lease of the run whose turn is starting this child: every write
    // the start makes (the child's records and mode, its undo, and the
    // refunds of its holds) is that run's, fenced by it. Its debits are not.
    const fence = start.fence;
    const plans = session.planService();
    const now = Math.floor(Date.now() / 1000);
    // -- read: nothing is written before the gate ------------------------------
    const { facts, readSteps } = await this.#allowanceFacts(session, runId, mode, 'runner', run, null, [], false, holdTtl);
    const own = RunBudgets.allowance(facts);
    const contexts = host === null || host === run || host === context ? [run] : [run, host];
    // A limit that is not a finite number counts as spent (G-387 round 8).
    const timeSpent = (c: RunContext): boolean => c.budget.maxSeconds !== null
      && !(Number.isFinite(c.budget.maxSeconds) && c.ledger.elapsedSeconds() < c.budget.maxSeconds);
    let stepsLeft = own.own_left;
    // NaN (a host budget that is not a number) reaches the gate as no steps.
    if (host !== null && contexts.length > 1) stepsLeft = Math.min(stepsLeft, Math.max(0, host.budget.maxSteps - host.ledger.steps));
    const ceiling = session.agent === null ? null : (this.#agents[session.agent]?.spend_ceiling ?? null);
    const agentSpent = session.agent !== null && ceiling !== null && run.ledger.agentCostUsd(session.agent) >= ceiling;
    const agentUnmetered = session.agent !== null && ceiling !== null && run.ledger.agentUnmeteredRuns(session.agent) > 0;
    const costSpent = agentSpent || contexts.some((c) => c.budget.maxCostUsd !== null && !(Number.isFinite(c.budget.maxCostUsd) && c.ledger.costUsd < c.budget.maxCostUsd));
    const unenforceable = agentUnmetered || contexts.some((c) => c.budget.maxCostUsd !== null && c.ledger.unmeteredRuns > 0);
    // A person's cancel of any run the contexts watch (G-285), read now:
    // the gate's `cancelled` fact below then sees it.
    for (const c of contexts) await c.ledger.cancelRequested();
    const busy = await session.childTurnLive(now, holdTtl);
    const rows = (await session.thread().readerRows());
    const pending = await pendingState(session, rows);
    const tree = await RunTrees.startGrant(session, membership);
    const wanted = Math.min(own.own_left, tree?.steps ?? Number.POSITIVE_INFINITY);
    const planLeft = plans === null ? null : await plans.startGrant(session, runId, run, context, prompt, wanted);
    const gate = RunStarts.gate({
      task: prompt,
      tooDeep: run.tooDeep() || context.tooDeep(),
      cancelled: contexts.some((c) => c.ledger.cancelled),
      timeSpent: contexts.some(timeSpent),
      stepsLeft,
      cost: costSpent ? 'spent' : unenforceable ? 'unenforceable' : 'ok',
      childBusy: busy,
      childPending: pending,
      treeLeft: tree?.steps ?? null,
      planLeft,
    });
    if ('refused' in gate) throw new StartRefused(gate.refused, gate.outcome);

    // -- commit (a): the tree hold, then a plan hold ---------------------------
    let treeHold: { opened: boolean } | null = null;
    if (tree !== null) {
      const held = await RunTrees.holdStart(session, tree.request, tree.steps, runId);
      if (held === 'refused') throw new StartRefused('tree', 'exhausted');
      treeHold = held;
    }
    let released = false;
    const release = async (): Promise<void> => {
      if (released) return;
      released = true;
      if (tree !== null && treeHold !== null) await RunTrees.releaseStart(session, tree.request, treeHold, runId, fence);
      await plans?.release(session, runId, fence);
    };
    try {
      let planned: { run: RunContext; planLeft: number | null } = { run, planLeft: null };
      if (plans !== null && planLeft !== null) {
        planned = await plans.planTurn(session, runId, run, context, prompt, wanted);
        if ((planned.planLeft ?? 0) < planLeft) throw new StartRefused('plan', 'exhausted');
      }
      // -- commit (b): the child's records and its mode, in one write ---------
      // It re-checks, under the child's lock, a turn holding its count and an
      // approval a person could answer that parked since the read (round 8).
      const refs = RunTrees.keptRefs(membership, membership.spends === null ? null : plans?.ledgerOf(membership.spends) ?? null,
        savedRefs.tree, savedRefs.planLedger, await RunTrees.treeCancelled(session, savedRefs.tree));
      // Read before this start's own records replace the child's: what the child
      // was started under says whether an answer to it still counts.
      let answers = false;
      const committed = await session.rememberChildStart(runnerBinding, membership.depth, own.ceiling,
        { runId, steps: own.own_left, at: now }, holdTtl, refs, start.mode,
        async () => {
          const now = await session.thread().readerRows();
          const waits = await pendingState(session, now);
          answers = waits === 'none' && unresolvedApprovalIds(now).length > 0 && await decisionsAnswerable(session);

          return waits === 'answerable';
        }, fence, start.planSteps);
      if (committed === 'busy') throw new StartRefused('child_busy', 'denied');
      if (committed === 'waiting') throw new StartRefused('child_waiting', 'denied');
      const steps = run.ledger.steps, cost = run.ledger.costUsd, unmetered = run.ledger.unmeteredRuns;
      let undone = false;
      // A start that fails before its task row is recorded is undone: the
      // child's records and mode go back (compare-and-restore), its count
      // hold with them, and the holds of (a) are released while nothing has
      // been spent under them (else they settle what was, as any run's do).
      const undo = async (): Promise<void> => {
        if (undone) return;
        undone = true;
        try {
          await session.undoChildStart(committed, Math.floor(Date.now() / 1000), holdTtl, fence);
        } finally {
          if (run.ledger.steps === steps && run.ledger.costUsd === cost && run.ledger.unmeteredRuns === unmetered) await release();
        }
      };

      return { run: planned.run, facts, readSteps: readSteps ?? run.ledger.steps, treeLeft: tree?.steps ?? null, planLeft: planned.planLeft, refs, recorded: runnerBinding !== null, answers, undo };
    } catch (error) {
      await release();
      throw error;
    }
  }

  /** The mode a session's next run resolves to, as the runtime would resolve it. */
  async modeOf(session: Session): Promise<AgentMode> {
    return this.#modes.forAgent(session.agent).resolve(await session.mode());
  }

  /**
   * The provider and model a run ACTUALLY requests, field by field (G-321 E).
   *
   * Root run: session override > mode > agent default > global.
   * Subagent child (a context carrying a binding): the parent's session
   * override only when the subagent asked to inherit it > the subagent
   * declaration > the child's mode > the parent's mode (same agent only) >
   * the child agent's default > global. The child session's own override
   * slot is not read for a child: the runner owns that address.
   */
  async #choose(session: Session, mode: AgentMode, binding: ModelBinding | null, key: 'provider' | 'model'): Promise<string> {
    const configured = this.#setting(session, key) ?? null;
    const chosen = binding === null
      ? (await session[key]()) ?? mode[key] ?? configured
      : binding.session[key] ?? binding.declared[key] ?? mode[key] ?? binding.parentMode[key] ?? configured;

    return chosen ?? 'unknown';
  }

  /**
   * How long a run tree hold for this session's turns lasts before it is
   * charged in full: the agent's `lock_ttl`, as the turn itself holds it.
   *
   * @internal Read by the decision writer.
   */
  holdTtl(session: Session): number {
    return this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS;
  }

  /**
   * Which of `names` are in this session's offer now (G-493): what a step's
   * park write records for each of its calls. Read as a resume reads it (a
   * listed tool no source supplies is not offered), the plan tools included;
   * an offer that cannot be read serves nothing (fail closed).
   * @internal Asked by the thread the session hands out, as it parks a step.
   */
  async offersNow(session: Session, names: readonly string[]): Promise<Set<string>> {
    try {
      const mode = this.#modes.forAgent(session.agent).resolve(await session.mode());
      const plans = session.planService();
      const planTools = plans === null ? [] : await plans.tools(session, mode.name);
      const offered = new Set((await this.#offer(session, mode, undefined, planTools, true)).tools.map((tool) => tool.name));
      return new Set(names.filter((name) => offered.has(name)));
    } catch {
      return new Set();
    }
  }

  /** Inspect the offer without a run/handler or logical mutation; reads may purge expired entries. */
  async effectiveTools(session: Session, modeName?: string): Promise<EffectiveTool[]> {
    const mode = this.#modes.forAgent(session.agent).resolve(modeName ?? await session.mode());
    return (await this.#offer(session, mode)).descriptors;
  }

  async #offer(session: Session, mode: AgentMode, requested?: readonly string[], planTools: readonly HarnessTool[] = [], resume = false): Promise<{ tools: HarnessTool[]; descriptors: EffectiveTool[] }> {
    return session.resolveReadOnly(mode.name, async view => {
      const names = session.agent !== null || this.#narrowRequestedTools ? narrowedTools(mode.tools, requested) : (requested ?? mode.tools);
      // G-391.4: the mode's skill reader, offered like any other tool.
      const reader = this.#reader(session, mode, names);
      const detailed = await this.#resolveForTurn(reader === null ? names : names.filter((name) => name !== 'skill_read'), view, resume, mode.tools);
      const tools = this.#withoutOtherSubagents(mode, new Map([...detailed].map(([name, entry]) => [name, entry.tool])));
      const owners = new Map<string, { owner: string; source: string }>([...detailed.values()].map(entry => [entry.tool.name, { owner: entry.owner, source: entry.source }]));
      if (reader !== null) {
        tools.set(reader.name, reader);
        owners.set(reader.name, { owner: 'harness', source: 'builtin' });
      }
      // G-360: the plan tools, built for the live session; never during inspection.
      for (const tool of planTools) {
        tools.set(tool.name, tool);
        owners.set(tool.name, { owner: 'harness.plans', source: 'builtin' });
      }
      if (view.agent !== null && tools.has('complete_task')) {
        const authorizer = this.#authorizer?.forAgent(view.agent);
        if (!authorizer?.enabled || !authorizer.hasCallPolicy()) throw new HarnessError('unsafe_authorization_configuration', 'Named task completion requires enabled authorization and an explicit call policy.');
      }
      const offered = this.#authorizer ? await this.#authorizer.allowed(view, tools) : [...tools.values()];
      const descriptors = offered.map(tool => ({ name: tool.name, owner: owners.get(tool.name)!.owner, source: owners.get(tool.name)!.source }));
      return { tools: offered, descriptors };
    });
  }

  /**
   * Deliver the session's injected messages (G-391.4): recorded in the thread
   * as the PERSON'S rows first (never harness-written, so no trust the harness
   * gives its own rows reaches them), then removed from the inbox, then
   * announced. The request is built from the thread, so it carries them after
   * the step's tool results. A crash before the record leaves them in the
   * inbox; nothing is lost. EFFECTIVELY ONCE: each row carries its inbox
   * entry's random id, and a delivery skips (and clears) an entry the thread
   * already holds, so a crash between the record and the inbox write never
   * delivers twice.
   *
   * Never while a step on the session waits on a person: a user row would
   * replace that step, and chat must never stand in for a decision. True when
   * anything was recorded.
   */
  async #deliver(session: Session, runId: string, run: RunContext): Promise<boolean> {
    // A cheap read first: no lock at a boundary with nothing queued.
    if ((await session.pendingInjections()).length === 0) return false;
    const step = run.ledger.steps;
    const lease = this.#leaseConditions.get(runId);
    if (lease === undefined) throw HarnessError.sessionLockLost();
    const delivered = await session.deliverInjections(async (fresh) => {
      if (pendingApprovalIds(await session.thread().readerRows()).length > 0) return false;
      // Outside recordingInRun: the row carries this run's id, never the
      // harness's trust flag. Conditioned on the run's lease all the same: a
      // run that lost it writes nothing (session_lock_lost), and the inbox
      // keeps the message, since it is cleared only after this returns true.
      await session.thread().record(fresh.map((entry): JsonObject => ({
        type: 'user',
        content: entry.text,
        [InjectedInput.ROW_KEY]: { id: entry.id, origin: 'person', injected_at: entry.injected_at, after_step: step },
      })), runId, { fence: lease });

      return true;
    });
    for (const _entry of delivered) {
      this.#events?.emit({
        type: 'run.input_injected',
        sessionKey: session.key(),
        runId,
        step,
        parentRunId: run.parentRunId,
        rootRunId: run.rootRunId,
        ...(session.agent === null ? {} : { harnessAgent: session.agent }),
      });
    }

    return delivered.length > 0;
  }

  /** Whether a finished turn takes one more step for injected input (G-391.4): only under `continue`, with input waiting and nothing waiting on a person. */
  async #moreInput(session: Session): Promise<boolean> {
    if (!InjectedInput.continuesOnTurnEnd(this.#injection)) return false;
    if ((await session.pendingInjections()).length === 0) return false;

    return pendingApprovalIds(await session.thread().readerRows()).length === 0;
  }

  /** By mode skill, the tools its SKILL.md declares (G-391.4); none without a skill registry. */
  #declared(mode: AgentMode): Map<string, string[]> {
    const declared = new Map<string, string[]>();
    if (this.#skills === undefined) return declared;
    for (const skill of mode.skills) declared.set(skill, this.#skills.declaredTools(skill));

    return declared;
  }

  /**
   * Bring the tools of the skills this run read since the last boundary into
   * its offer (G-391.4), one `tools.activated` per skill. Returns what the
   * next request offers.
   */
  #activate(session: Session, runId: string, run: RunContext, toolOffer: ToolOffer, offered: readonly HarnessTool[]): readonly HarnessTool[] {
    const activated = toolOffer.apply();
    if (activated.size === 0) return offered;
    for (const [skill, names] of activated) {
      this.#events?.emit({
        type: 'tools.activated',
        sessionKey: session.key(),
        runId,
        skill,
        names,
        parentRunId: run.parentRunId,
        rootRunId: run.rootRunId,
        ...(session.agent === null ? {} : { harnessAgent: session.agent }),
      });
    }

    return toolOffer.current();
  }

  /**
   * The `skill_read` tool this offer carries, or null (G-391.4), as the
   * reference wires it: a session with no agent gets it whenever its mode
   * names skills; a named agent's mode must list `skill_read` among its tools,
   * and the caller's narrowing applies. Either way it reads only the skills of
   * the mode the session has when it is called.
   */
  #reader(session: Session, mode: AgentMode, names: readonly string[]): HarnessTool | null {
    if (this.#skills === undefined) return null;
    if (session.agent === null ? mode.skills.length === 0 : !(mode.tools.includes('skill_read') && names.includes('skill_read'))) return null;

    return this.#skills.readerTool(async () => (await this.#currentMode(session, mode)).skills);
  }

  /**
   * Run a turn.
   *
   * An EMPTY prompt is meaningful and not an error: it is how a run resumes
   * after an approval, because the conversation already contains the request,
   * the decision, and everything before them. A new prompt there would be a
   * second instruction competing with the one the tool call came from.
   */
  async send(
    session: Session,
    prompt: string,
    toolNames?: readonly string[],
    context?: RunContext,
    additionalContent: readonly unknown[] = [],
  ): Promise<AgentResponse> {
    return await this.#resumeLocked(session, prompt, context, (live, stepping) =>
      this.#turn(live, prompt, toolNames, context, additionalContent, undefined, stepping));
  }

  /**
   * A turn that resumes a parked root (an empty prompt, no run tree handed
   * in, and a run tree the parked run began in) runs under the session lock,
   * as a decision stream does: two resumes of one parked root never overlap,
   * so the second is held to the tree record the first opened (G-381). Any
   * other turn runs as before.
   */
  async #resumeLocked<T>(session: Session, prompt: string, context: RunContext | undefined, turn: (live: Session, stepping: Stepping | undefined) => Promise<T>): Promise<T> {
    const observer = this.#observerStepping(context);
    // The same test the turn uses for a bare context: none (null included) or metadata only.
    const kind = RunTrees.contextKind(context);
    if (prompt !== '' || (kind !== 'none' && kind !== 'metadata')) return turn(session, observer);

    // One read of the thread (round 18, A10): the turn's snapshot starts
    // here, so an unlocked resume's turn reuses the read that decided it needs
    // no lock instead of reading the whole thread again. Taking the session
    // lock ends the snapshot (Session.lock), so a locked turn reads afresh.
    return withThreadSnapshots(async () => ((await session.resumedRunTree()) === null
      ? turn(session, observer)
      : this.#holdingTurnLock(session, (live) => turn(live, { ...observer, locked: true }))));
  }

  /**
   * The same run as `send()`, delivered as tagged run steps (G-282 A).
   *
   * Same arguments, same run: the same mode, tools, budget, approvals, thread
   * rows and run events. What the caller receives is the run's steps as they
   * happen — `step_start`, `thinking`, `text`, `tool_call`, `tool_result`,
   * `approval_request`, `error`, `step_finish` — each tagged with the run it
   * belongs to and numbered from 1 with no gaps. The generator's RETURN value
   * is the run's `AgentResponse`, for a caller that wants `pendingApprovals`.
   *
   * Lazy: nothing runs until the first step is read. Once started, the run
   * goes to its end whether or not anyone keeps reading — abandoning the loop
   * does not cancel it (that is G-285), and it still closes the run and
   * releases its lock. A run that throws rethrows here after every step it
   * produced has been yielded.
   *
   * HOLDS THE SESSION LOCK FOR THE WHOLE TURN, taken before anything else —
   * before a run exists and before any provider call — and released when the
   * turn ends on every path. A stream started while another holder has the
   * lock waits `lock_wait` seconds and then fails with `session_locked`,
   * having called nothing and recorded nothing.
   */
  async *streamSteps(
    session: Session,
    prompt: string,
    toolNames?: readonly string[],
    context?: RunContext,
    additionalContent: readonly unknown[] = [],
  ): AsyncGenerator<RunStep, AgentResponse, undefined> {
    const channel = new StepChannel();
    const tagger = this.#tagger(context, channel, 0);

    return yield* channel.drain(async () => {
      await this.#refuseOwnMessage(session, prompt, context);

      return await this.#holdingTurnLock(session, (live) =>
        this.#turn(live, prompt, toolNames, context, additionalContent, undefined, { tagger, locked: true, watchPlan: true }));
    });
  }

  /**
   * Answer pending approvals and continue the run AS IT HAPPENS (G-284).
   *
   * The list is checked when this is called, so a malformed one is refused
   * before anything is recorded. Everything else happens when the stream
   * starts. The DENIALS are written to the thread first, before the stream waits
   * for the session: a turn that is running looks again before it starts each
   * call, so a denied call does not start meanwhile. The approvals are written
   * UNDER THE SESSION LOCK held for the whole turn, by the same code as
   * `recordApproval()`, before this turn runs any tool or calls any provider;
   * one `decision_recorded` step is yielded per decision; a denial that counts
   * for several questions gives one for each, under the id of the question; then
   * the run continues as `streamSteps()` does. A stream dropped after it started
   * has still recorded every decision, and streaming it again records nothing
   * new. A decision for an id the run never issued is refused with
   * `approval_not_pending`, before any provider is called (G-354). A stream that
   * cannot take the lock fails with `session_locked` and records no approval;
   * its denials stand.
   *
   * When the session still knows the run that parked, the continuation runs
   * under that run's id, its `seq` continues where that run's stream ended,
   * and it emits `run.resumed` rather than a second `run.started`. The `actor`
   * on a decision step is the RunContext's — the application's own statement
   * of who decided — never anything from the model or the request.
   *
   * Authorize before calling: who may answer an approval is the application's
   * decision, as for `recordApproval()`.
   */
  streamDecision(
    session: Session,
    decisions: readonly ApprovalDecision[],
    context?: RunContext,
  ): AsyncGenerator<RunStep, AgentResponse, undefined> {
    return this.#continueSteps(session, assertDecisions(decisions), context);
  }

  /**
   * Record a person's decision, as `recordApproval()` does. It does not wait
   * for the session: a turn that is running reads the decisions again before it
   * starts each call. Nothing runs until the next `send()`. Authorize before
   * calling.
   */
  async decide(session: Session, approvalId: string, approved: boolean, reason: string | null = null): Promise<void> {
    await writeDecisions(session, assertDecisions([{ approvalId, approved, reason }]));
  }

  async *#continueSteps(
    session: Session,
    decisions: readonly ApprovalDecision[],
    context: RunContext | undefined,
  ): AsyncGenerator<RunStep, AgentResponse, undefined> {
    const channel = new StepChannel();

    // A plan the decisions wrote is noted (G-360): this stream opens with it
    // even when the decision ended it, or the reader would never learn that a
    // draft was rejected.
    let decidedPlan = false;
    const writing = async <T>(live: Session, write: () => Promise<T>): Promise<T> => {
      const capture = live.planService()?.watch(live.key(), () => { decidedPlan = true; }) ?? (() => {});
      try {
        return await write();
      } finally {
        capture();
      }
    };

    return yield* channel.drain(async () => {
      // A denial does not wait for the session: the turn that holds it could start the call meanwhile.
      if (decisions.some((decision) => !decision.approved)) await writing(session, () => writeDecisions(session, decisions, context, { only: 'denials' }));

      return await this.#holdingTurnLock(session, async (live) => {
        // Read inside the lock, so the run it names cannot change underneath.
        const parked = await this.#parkedRun(live);

        // DURABLE FIRST, through the one writer every decision path uses, and
        // before any tool or provider call. A resume another run on the session
        // is still live for is refused (run_live) BEFORE its approvals are
        // recorded (G-472 F1).
        await live.refuseWhileRunLive(this.#clock());
        const stands = await writing(live, () => writeDecisions(live, decisions, context, { locked: true }));

        const tagger = this.#tagger(context, channel, parked?.lastSeq ?? 0);
        const execution = executionContext(context);
        const runId = parked?.id ?? randomUUID();
        tagger.bind(live.key(), runId, execution?.parentRunId ?? null, execution?.rootRunId ?? runId);
        const unwatch = await this.#watchPlan(live, tagger, decidedPlan);

        try {
          for (const decision of stands) {
            // The decision that stands for the approval (G-401).
            // From the APP's run context, never from the model or the request.
            tagger.decision(decision.approvalId, decision.approved, decision.reason ?? null, context?.actor ?? null);
          }

          // An EMPTY prompt: the thread already holds the request, the decisions
          // and everything before them, and the turn resolves approvals from it
          // before any model call.
          return await this.#turn(live, '', undefined, context, [], undefined, { tagger, runId, resuming: parked !== null, locked: true });
        } finally {
          unwatch();
        }
      });
    });
  }

  /**
   * Mix `plan_updated` steps into this stream when the host turned them on
   * (G-360, contract g282.3): the plans config's `events.run_steps`, and plans
   * on for this session. Off by default: the stream then stays g282.1.
   */
  async #watchPlan(session: Session, tagger: RunStepTagger, written = false): Promise<() => void> {
    const plans = session.planService();
    if (plans === null) return () => {};
    try {
      if (!(await plans.enabledFor(session)) || !plans.limits().runSteps) return () => {};
    } catch {
      return () => {};
    }
    const initial = await plans.load(session);
    tagger.plans(() => initial, written);

    return plans.watch(session.key(), (plan) => tagger.planUpdated(plan));
  }

  /**
   * One streamed turn under the session lock, released in `finally` by the
   * store on every path — including a turn that throws, and a stream whose
   * reader stopped early (the turn still runs to its end, then releases).
   */
  async #holdingTurnLock<T>(session: Session, turn: (live: Session) => Promise<T>): Promise<T> {
    return await this.#holding(session, turn);
  }

  /**
   * `callback` under the session lock with this session's agent's
   * `lock_ttl` / `lock_wait`.
   */
  async #holding<T>(session: Session, callback: (live: Session) => Promise<T>): Promise<T> {
    const ttl = this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS;
    const wait = this.#setting(session, 'lock_wait') ?? RESOLUTION_WAIT_SECONDS;
    return await session.lock(
      callback,
      ttl,
      wait,
    );
  }

  /**
   * The run that parked on the pending approvals, when the session still knows
   * it: the current run, if it recorded the last tool-calling turn and that
   * turn is waiting on approvals. A parked run in this port stays `running`
   * (send() returns `awaiting_approval` without closing it), so status alone
   * cannot say; the thread row's own run id can.
   */
  async #parkedRun(session: Session): Promise<{ id: string; lastSeq: number } | null> {
    const run = await session.run();

    if (run === null || run.status === 'failed' || run.status === 'cancelled') return null;

    const entries = await session.thread().messages();
    // The paused step (G-397), by the one selector.
    const step = pausedStepIndex(entries.map((entry) => entry.message));
    if (step === null) return null;
    const entry = entries[step]!;
    const message = entry.message;
    // A step only by the one rule (G-408): a non-empty list of call objects.
    if (!isToolStep(message) || ownRequests(entries.map((candidate) => candidate.message), step).length === 0 || entry.runId !== run.id) return null;
    const seq = run.last_seq;

    return { id: run.id, lastSeq: typeof seq === 'number' && Number.isSafeInteger(seq) && seq >= 0 ? seq : 0 };
  }

  #tagger(context: RunContext | undefined, channel: StepChannel | null, seq: number): RunStepTagger {
    return new RunStepTagger(
      context?.turnId ?? null,
      channel === null ? null : (step) => channel.push(step),
      this.#stepEvents ? (this.#events ?? null) : null,
      seq,
    );
  }

  /** send()'s steps exist only to be emitted, so only when that was opted into. */
  #observerStepping(context: RunContext | undefined): Stepping | undefined {
    return this.#stepEvents && this.#events !== undefined ? { tagger: this.#tagger(context, null, 0) } : undefined;
  }

  /**
   * A turn whose answer is a document.
   *
   * The same run as `send()` — same mode, same tools, same budget, same events,
   * same approvals — with a schema the answer has to satisfy. The schema
   * travels on the request for the client to hand its provider, and what comes
   * back is checked against it here before the caller sees it.
   *
   * WHAT THE THREAD KEEPS IS THE TEXT, with the parsed document beside it as
   * `structured` in the assistant row's `additional_content`. Never instead of
   * it: a later turn replays this conversation as messages, and a transcript
   * that reads differently because of the SHAPE of the request that produced it
   * is a difference nothing reports.
   *
   * A FAILED DOCUMENT IS STILL RECORDED, and then thrown. The exchange
   * happened, and a thread that omits the answer it did not like cannot explain
   * the retry sitting next to it. The run is marked failed and `run.failed` is
   * emitted, as for any other failure.
   *
   * @throws HarnessError `structured_unreadable` or `structured_schema_violation`
   */
  async sendStructured(
    session: Session,
    prompt: string,
    schema: Readonly<JsonObject>,
    toolNames?: readonly string[],
    context?: RunContext,
    additionalContent: readonly unknown[] = [],
  ): Promise<StructuredAgentResponse> {
    const response = await this.#resumeLocked(session, prompt, context, (live, stepping) =>
      this.#turn(live, prompt, toolNames, context, additionalContent, schema, stepping));

    // A run that ended with a document carries it (#loop, checked against the
    // schema). One that stopped before any document (parked on approval, or
    // stopped by a budget) returns the same shape with `structured: null`,
    // its pending approvals beside it: never a missing field.
    if (Object.hasOwn(response, 'structured')) return response as StructuredAgentResponse;
    const shaped: StructuredAgentResponse = { ...response, structured: null };
    const stop = STOPS.get(response);
    if (stop !== undefined) STOPS.set(shaped, stop);

    return shaped;
  }

  /**
   * Refuse, before anything is stored, a new message that a tool sends to the
   * session its own run is on while an approved call of that run is running,
   * or while a call of it still has a stored yes to be carried out: the
   * message would have to wait for the very run it is sent from.
   */
  async #refuseOwnMessage(session: Session, prompt: string, context: RunContext | undefined): Promise<void> {
    if (prompt === '' || RunTrees.contextKind(context) === 'runner') return;
    let within = false;
    for (let turn = enclosingTurns.getStore(); turn !== undefined; turn = turn.outer) {
      if (turn.runtime !== this || !turn.live || turn.sessionKey !== session.key()) continue;
      if (turn.approved > 0) throw HarnessError.sessionLocked(session.key(), 0);
      within = true;
    }
    if (within && await this.#approvedCallWaits(session, await this.modeOf(session))) throw HarnessError.sessionLocked(session.key(), 0);
  }

  /** Whether the paused step has a call a person said yes to that may still start: not started, not answered, not ended by a Stop. */
  async #approvedCallWaits(session: Session, mode: AgentMode): Promise<boolean> {
    const work = await this.#unresolved(session, mode);
    if (work === null || work.repeated) return false;
    for (const [offset, at] of work.indices.entries()) {
      const approvalId = work.approvalIds[offset];
      if (approvalId === undefined || work.decisions.get(approvalId)?.approved !== true) continue;
      if (work.refusedAlso.has(at) || work.unclear.has(at) || work.unsupplied.has(at) || work.unbound.has(at)) continue;
      if (!(await session.approvalCancelled(approvalId))) return true;
    }

    return false;
  }

  /**
   * Carry out approved calls beside a new message on what the run that asked
   * for them had left: a subagent such a call starts spends from the steps of
   * that run, from its run tree and from its plan's shared budget, held and
   * settled as a turn without a message does. The turn with the message keeps
   * its own budget. A cancel of either is one of both: what a call reads as
   * the running turn is this one, and a cancel through it stops the turn
   * before the next approved call and before the next model step. What the
   * asking run has spent stops nothing of the turn.
   *
   * `pays`: the turn serves the plan's step itself and holds the plan's budget
   * already. No second hold is taken: the subagent has the steps the asking
   * run had left, never more than the turn has, and what it spends is charged
   * to the turn, so to the plan once.
   */
  async #asTheRunThatAsked<T>(session: Session, mode: AgentMode, pays: boolean, turn: { runId: string; run: RunContext; fence: RunWriteFence | null; renew: (() => Promise<void>) | null }, paused: ReturnType<typeof pausedRunState>, stored: readonly JsonObject[], ttl: number, work: () => Promise<T>): Promise<T> {
    const asker = RunTrees.askedIn(turn.runId);
    const plans = session.planService();
    const membership = RunTrees.membershipOf(session, asker, undefined, null, await session.childDepth(), await session.resumedRunTree());
    let asking = this.#boundedRun(session, new RunContext(RunLedger.start(turn.runId), new RunBudget(mode.maxSteps), null, 0, {}, turn.run.binding));
    if (asking.depth !== membership.depth) asking = asking.atDepth(membership.depth);
    asking.ledger.cancelledWith(turn.run.ledger);
    if (session.agent !== null && paused?.agentSpend != null) {
      asking.ledger.carryAgentSpend(session.agent, paused.agentSpend.cost_usd, paused.agentSpend.unmetered_runs);
    }
    RunTrees.enter(session, asker, membership, asking);
    const shared = pays && plans !== null ? plans.spendsFrom(asker, turn.runId) : null;
    let before = { steps: 0, cost: 0, unmetered: 0 };
    try {
      const { facts } = await this.#allowanceFacts(session, asker, mode, 'none', undefined, paused, stored, false, ttl, true);
      asking.ledger.recordSteps(facts.used);
      const startSteps = asking.ledger.steps;
      before = { steps: startSteps, cost: asking.ledger.costUsd, unmetered: asking.ledger.unmeteredRuns };
      if (pays) {
        const cost = turn.run.ledger.remainingCost(turn.run.budget);
        asking = asking.withBudget(new RunBudget(asking.budget.maxSteps, cost === null ? null : before.cost + cost, asking.budget.maxSeconds, asking.budget.maxOutputTokensPerCall));
      }
      const own = RunBudgets.allowance(facts);
      const held = await RunTrees.holdTree(session, asker, asking, membership, ttl, own.own_left);
      const planned = pays ? { run: held.run, planLeft: Math.max(0, turn.run.budget.maxSteps - turn.run.ledger.steps) }
        : plans === null ? { run: held.run, planLeft: null }
        : await plans.planTurn(session, asker, held.run, undefined, '', Math.min(own.own_left, held.treeLeft ?? Number.POSITIVE_INFINITY));
      const granted: AllowanceFacts = { ...facts, treeLeft: held.treeLeft, planLeft: planned.planLeft };
      const { budget } = planned.run;
      asking = planned.run.withBudget(new RunBudget(startSteps + RunBudgets.allowance(granted).allowance, budget.maxCostUsd, budget.maxSeconds, budget.maxOutputTokensPerCall));
      RunTrees.allowed(asker, granted, startSteps, asking);

      return await activeTurns.run({ sessionKey: session.key(), ...turn, run: asking, member: asker, planSteps: [] }, work);
    } finally {
      if (pays) {
        const { ledger } = asking;
        turn.run.ledger.recordSteps(ledger.steps - before.steps);
        if (ledger.costUsd > before.cost) turn.run.ledger.recordCost(ledger.costUsd - before.cost);
        for (let left = ledger.unmeteredRuns - before.unmetered; left > 0; left--) turn.run.ledger.recordCost(null);
      }
      // Neither throws: each reports its own failure.
      if (shared !== null) shared();
      else if (plans !== null) await plans.settleRun(session, asker, turn.fence);
      await RunTrees.finished(session, asker, turn.fence);
    }
  }

  async #turn(
    session: Session,
    prompt: string,
    toolNames?: readonly string[],
    context?: RunContext,
    additionalContent: readonly unknown[] = [],
    schema?: Readonly<JsonObject>,
    stepping?: Stepping,
  ): Promise<AgentResponse> {
    // Every turn has a scope of its own (round 11): a runner start's view of
    // its own records reaches no other turn, nested or not.
    // One read of the thread serves every reader before the turn's first
    // write (BRIEF-R16 item 7, withThreadSnapshots).
    return inOwnTurnScope(() => withThreadSnapshots(() => this.#turnIn(session, prompt, toolNames, context, additionalContent, schema, stepping)));
  }

  async #turnIn(
    session: Session,
    prompt: string,
    toolNames?: readonly string[],
    context?: RunContext,
    additionalContent: readonly unknown[] = [],
    schema?: Readonly<JsonObject>,
    stepping?: Stepping,
  ): Promise<AgentResponse> {
    // A session this runtime serves can ask it what is offered (G-493).
    session.servedBy(this);
    // Refused before a run exists: a bad attachment is a mistake in the call,
    // and it should not cost a run, events or budget.
    const attachments = admitAttachments(prompt, additionalContent);
    await this.#refuseOwnMessage(session, prompt, context);
    // A cancelled run never resumes (G-285): refused before it begins, with
    // nothing written and no provider called.
    if (await session.resumesCancelledRun(prompt)) throw HarnessError.runCancelled();
    // The run an empty-prompt turn continues, read before this run begins
    // (G-285): a cancel written for it while this turn waited on the session
    // lock must stop this turn too. Null for a new prompt.
    let before = prompt === '' ? await session.run() : null;
    const resumedFrom = before?.id ?? null;
    // A runner start runs in the mode the runner names; it is written on the
    // child only once the start has committed (G-387 round 7).
    const start = context != null && RunTrees.contextKind(context) === 'runner' ? RunStarts.startOf(context) : null;
    const mode = this.#modes.forAgent(session.agent).resolve(start?.mode ?? await session.mode());
    // A turnId/actor-only context is METADATA: the run takes exactly the path
    // and budget it would take with no context at all.
    const execution = executionContext(context);
    // A resume with no run tree handed in continues the run that paused: the
    // agent's spend so far and, for a subagent's child run, the binding it ran
    // under, both stored on the row that asked (G-321 E). Without them a child
    // resumed outside the runner would resolve its model like a root run, and
    // any pause would restart a spend ceiling at nothing.
    //
    // Any turn on a subagent child the runner did not start (that resume, a
    // new message, or a run context the host built) continues the run tree
    // and the shared plan budget the child was started under (G-366): kept on
    // the session, or on the paused row for a child paused before that.
    const contextKind = RunTrees.contextKind(context);
    const tail = contextKind === 'runner'
      ? null
      : pausedRunState((await session.thread().readerRows()));
    const paused = prompt === '' && execution == null ? tail : null;
    const keptRefs = await session.childRefs();
    const savedRefs: ChildRefs = keptRefs ?? { tree: tail?.tree ?? null, planLedger: tail?.planLedger ?? null };
    // The binding: from the runner's own context when the runner starts the child,
    // even under a run tree the host built (RunTrees.bindingContextKind);
    // otherwise the one SAVED with the child session, which a context
    // the host supplies never replaces. A child paused before the binding was
    // saved there carries it on its paused row. A session the runner started
    // as a child (it has saved run tree references) with no binding anywhere
    // is refused rather than run on the root rules, which would send the
    // child's conversation to a provider nobody chose for it.
    // A host context on a session that was never a child keeps the binding it
    // states for this turn; it is never saved. The rule is bindingRoute(),
    // the one the harness-plans corpus pins in every language.
    // A child whose records a runner start left provisional (no task row,
    // G-387 round 9) has NO binding: not its saved one, and not one its
    // paused row carries, so it is refused below.
    const legacyBinding = tail?.binding == null || await session.childStartUnconfirmed() ? null
      : { session: tail.binding.session, declared: tail.binding.declared, parentMode: tail.binding.parent_mode };
    const savedBinding = (await session.childBinding()) ?? legacyBinding;
    const route = bindingRoute(RunTrees.bindingContextKind(execution), execution?.binding != null, savedBinding !== null, keptRefs !== null);
    if (route.binding === 'refused') throw HarnessError.childBindingMissing();
    const planSteps = await this.#planStepsFor(session, prompt, start, keptRefs !== null);
    const runnerBinding = route.binding === 'runner' ? execution?.binding ?? null : null;
    const binding = route.binding === 'saved' ? savedBinding
      : (route.binding === 'runner' || route.binding === 'host' ? execution?.binding ?? null : null);
    const provider = await this.#choose(session, mode, binding, 'provider');
    const model = await this.#choose(session, mode, binding, 'model');
    const runId = stepping?.runId ?? randomUUID();
    const tag = session.agent === null ? {} : { harnessAgent: session.agent };
    // G-381: which run tree this run belongs to, its budget route and its
    // depth, decided ONCE here and recorded; every consumer below reads that
    // record and nothing else. A child the runner starts takes its parent
    // run's tree, one level deeper; a turn the runner did not start continues
    // the tree its session saved, at least as deep as the runner started it; a
    // host context is in the host's tree whatever run ids it states.
    // A root turn resuming its parked run stays in the tree that run began in.
    const resumedTree = prompt === '' && (contextKind === 'none' || contextKind === 'metadata') ? await session.resumedRunTree() : null;
    const membership = RunTrees.membershipOf(session, runId, context, savedRefs, await session.childDepth(), resumedTree);
    let run = this.#boundedRun(session, execution === null || execution === undefined
      ? new RunContext(RunLedger.start(runId), new RunBudget(mode.maxSteps), null, 0, {}, binding)
      : (execution.binding === binding ? execution : execution.withBinding(binding)));
    if (run.depth !== membership.depth) run = run.atDepth(membership.depth);
    if (session.agent !== null && paused?.agentSpend != null) {
      run.ledger.carryAgentSpend(session.agent, paused.agentSpend.cost_usd, paused.agentSpend.unmetered_runs);
    }
    const thread = session.thread();
    const steps = stepping?.tagger;

    const holdTtl = this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS;
    // G-387 round 7: a runner start reads every stop condition, asks ONE
    // gate, and commits its tree hold (a) and the child's records (b) before
    // its run begins (c). A refusal, from the gate or a commit race, has
    // written nothing. Once committed, a later stop only stops model steps.
    const started = start === null ? null
      : await this.#startRunner(session, runId, prompt, mode, run, membership, context!, start, runnerBinding, savedRefs, holdTtl);
    if (started === null && run.tooDeep()) {
      throw HarnessError.runNotPermitted(
        `This run is nested ${run.depth} deep, at or past the ceiling. Nobody debugs a tree that deep, ` +
          'and a configuration that produced one is a mistake worth reporting rather than executing.',
      );
    }
    if (started !== null) run = started.run;

    steps?.bind(session.key(), runId, run.parentRunId, run.rootRunId, session.agent);
    let unwatchPlan: () => void = () => {};
    // The run lease (G-414, G-387 round 18 A1/A10), taken before the run
    // begins: a resume while another run on this session still holds an
    // unexpired lease is refused here (run_live), having written nothing.
    // Every row the run writes as its own is fenced by it (fenceRun), and it
    // is renewed before every model step and every tool call.
    let lease: string | null = null;
    // The run's own fence (its session and token), kept past the lease's
    // release for nothing: the holds are settled before it (below).
    let runFence: RunWriteFence | null = null;
    let renewLease: (() => Promise<void>) | null = null;
    let unfence: () => void = () => {};
    const endLease = async (): Promise<void> => {
      unfence();
      this.#leases.delete(runId);
      this.#leaseConditions.delete(runId);
      const held = lease;
      lease = null;
      if (held !== null) {
        try {
          await session.releaseRunLease(runId, held);
        } catch {
          // Housekeeping: an entry left behind lapses on its own.
        }
      }
    };
    try {
      // Inside this try (round 13): a start that committed (b) and fails
      // here, before its run began, ends its own view and is undone too.
      const clock = this.#clock;
      // A runner start's child lease is nested under the lease of the run
      // that started it (and so on to the root).
      const parentFence = start?.fence ?? null;
      const taken = await session.takeRunLease(runId, holdTtl, clock(), prompt === '' && started === null, clock, parentFence,
        // A subagent's session is refused by its run tree first.
        prompt !== '' && started === null && !session.scope.includes('::sub::'));
      lease = taken;
      const ownFence: RunWriteFence = { session, token: taken, runId, clock, parent: parentFence };
      runFence = ownFence;
      // The fence asserts the run's own entry is unexpired on the runtime's
      // clock, as the lease was written with it, just before every
      // conditioned write; the store's conditioned write catches a takeover.
      unfence = fenceRun(runId, async () => { if (!(await session.holdsRunLease(taken, runId, clock()))) throw HarnessError.sessionLockLost(); }, session.runLeaseCondition(taken),
        parentFence === null ? undefined : (work) => underAncestors(ownFence, work));
      // A run renews bottom-up: its own lease first, then the run that
      // started it, then that run's parent, to the root. Each link is the
      // same conditional renewal. A parent waiting on a child keeps its
      // session, and a refusal anywhere stops the chain there with
      // session_lock_lost: no lease above it is renewed, and the child stops.
      const ancestors = start?.renew ?? null;
      const own = async (): Promise<void> => { await session.renewRunLease(runId, taken, holdTtl, clock()); };
      // What a child of this run calls: this run's own renewal, then its ancestors'.
      const renew = async (): Promise<void> => {
        await own();
        if (ancestors !== null) await ancestors();
      };
      renewLease = renew;
      this.#leases.set(runId, renew);
      this.#leaseConditions.set(runId, session.runLeaseCondition(taken));
      // The durable copy of the mode is brought up to a short-lived one it does not have.
      if (started === null) await session.keepMode();
      if (steps !== undefined && stepping?.watchPlan === true) unwatchPlan = await this.#watchPlan(session, steps);
      // A runner start wrote the child's mode with its records (b).
      // A runner start's run is provisional until its task row (round 9).
      // The run a waiting step may have been asked in, before this one takes its place.
      if (prompt !== '' && (start !== null || tail !== null)) before = await session.run();
      await session.beginRun(runId, mode.name, provider, model, membership.tree, membership.depth, started !== null,
        { parentRunId: run.parentRunId, rootRunId: run.rootRunId, turnId: context?.turnId ?? null, answers: started?.answers === true },
        this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS);
    } catch (error) {
      // The run never began: a runner start is undone (its child records,
      // mode and holds), and it fails as before.
      unwatchPlan();
      await endLease();
      session.endChildStartView(runId);
      // An undo the parent's lease refuses reports the lease loss, which
      // matters most to the caller, with the start's own failure as its cause.
      try {
        await started?.undo();
      } catch (undoFailure) {
        if (HarnessError.isLeaseLost(undoFailure)) throw HarnessError.sessionLockLost(error);
        throw undoFailure;
      }
      throw error;
    }
    // A turn that holds part of its delegation's step budget (G-387): the
    // hold is replaced by what the run took when it ends, parks or fails.
    let delegation: { session: Session; startSteps: number } | null = null;
    // A runner start is undone by any failure before its task row is recorded.
    let taskRecorded = false;
    // The run's holds (its tree's and its delegation's), released ONCE: on
    // the failure path BEFORE run.failed is emitted (G-387 round 12), so a
    // listener never observes, or races, a hold about to be released.
    let holdsReleased = false;
    const releaseHolds = async (): Promise<void> => {
      if (holdsReleased) return;
      holdsReleased = true;
      // A root run that holds part of a run tree's budget settles it.
      // Refunds, fenced by this run's own lease: a run that lost it lands neither.
      await RunTrees.finished(session, runId, runFence);
      if (delegation !== null) await settleDelegation(delegation.session, runId, run.ledger.steps - delegation.startSteps, this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS, runFence);
    };
    // On success too (round 13): #finish releases before run.finished, so
    // no listener observes a hold of a run that has already ended.
    this.#releases.set(runId, releaseHolds);
    // G-285: this run watches its durable cancel flag on its tree's ledger,
    // and the flag of the run it continues, for as long as it runs here.
    /** The calls whose tool was entered, or whose start is stored, for the error that ends the turn. */
    const startedTools: StartedCall[] = [];
    const unwatchCancel = run.ledger.watchCancel(async () => await session.cancelRequestedFor(runId)
      || (resumedFrom !== null && resumedFrom !== runId && await session.cancelRequestedFor(resumedFrom)));
    try {
      // A turn continuing a run tree a person cancelled never runs (G-285):
      // the person stopped the whole tree, this run included. A root
      // resuming its parked run is in that run's tree too. Settled on the
      // reference's behaviour (ruling 2026-12-16): the run BEGINS, so the
      // attempt is on record, makes no provider call and records nothing in
      // the thread, and the catch below closes it `cancelled` with its own
      // run.cancelled (the request was announced by the cancelling process).
      if (typeof membership.tree === 'object' && (membership.route === 'continue' || (membership.route === 'open' && resumedTree !== null))
        && await RunTrees.treeCancelled(session, membership.tree)) {
        throw HarnessError.runCancelled();
      }
      // Inside the run's try (G-387 round 12): whatever this emit throws (a
      // host's own HarnessEvents may throw anything) fails the run, releases
      // its holds and emits the terminal event, like any other failure.
      this.#events?.emit({
        // A parked run continued under its own id has already STARTED once; a
        // second run.started for it would read as a new run.
        type: stepping?.resuming === true ? 'run.resumed' : 'run.started',
        runId,
        sessionKey: session.key(),
        mode: mode.name,
        provider,
        model,
        rootRunId: run.rootRunId,
        depth: run.depth,
        at: new Date().toISOString(),
        ...tag,
      });
      // Recorded before any tool can run, so a child this run starts finds it.
      RunTrees.enter(session, runId, membership, run);
      // G-360: the plan, in the system prompt of this turn and never in the
      // thread, read after the run begins and before any model call. A turn
      // with a new user message ends every pending approval, so the plan is
      // reconciled as if nothing were pending before it is rendered.
      const plans = session.planService();
      const planContext = plans === null ? '' : await plans.context(session, prompt);
      // G-391.4: each of the mode's skills, as the reference loads them.
      const modePrompt = this.#skills === undefined ? mode.systemPrompt : this.#skills.augmentPrompt(mode.systemPrompt, mode.skills);
      const systemPrompt = planContext.trim() === '' ? modePrompt
        : (modePrompt === '' ? planContext : `${modePrompt}\n\n${planContext}`);
      // The plan tools, when the host and this mode turned plans on. They gate
      // themselves, so the mode's approval list and the host policy never
      // wrap them; the authorizer still filters them like any other tool.
      const planTools = plans === null ? [] : await plans.tools(session, mode.name);
      let offered: HarnessTool[];
      // A resume (an empty prompt, not a runner start): a listed tool no source
      // supplies counts as not supplied (G-472 E2, #resolveForTurn).
      const resuming = prompt === '' && started === null;
      if (session.agent === null && !this.#narrowRequestedTools) {
        const names = toolNames ?? mode.tools;
        const reader = this.#reader(session, mode, names);
        const resolved = this.#withoutOtherSubagents(mode, new Map([...(await this.#resolveForTurn(reader === null ? names : names.filter((name) => name !== 'skill_read'), session, resuming, mode.tools))].map(([name, entry]) => [name, entry.tool])));
        if (reader !== null) resolved.set(reader.name, reader);
        for (const tool of planTools) resolved.set(tool.name, tool);
        offered = this.#authorizer ? await this.#authorizer.allowed(session, resolved) : [...resolved.values()];
      } else offered = (await this.#offer(session, mode, toolNames, planTools, resuming)).tools;
      const stored = (await thread.readerRows());
      const scope = approvalToolScope(stored);
      // A NEW prompt on a parked session under a context that was cancelled
      // or whose time is spent is refused: it would act on none of the parked
      // turn's decisions, and its user row would end that turn, so they would
      // never be acted on. (On a session with nothing parked it stops as
      // before.) Not for a runner start: its one gate refused a cancelled or
      // timed-out start before anything was written, and once it committed a
      // later stop only stops its model steps (G-387 round 7).
      if (started === null && prompt !== '' && scope !== null && (run.ledger.cancelled || (run.budget.maxSeconds !== null && run.ledger.elapsedSeconds() >= run.budget.maxSeconds))) {
        throw HarnessError.runNotPermitted('This run may not start: its run context was cancelled or has no time left.');
      }
      // G-387: how many model steps this run may take is decided ONCE, here,
      // beside its membership, and recorded with it (RunTrees.allowed); the
      // run is narrowed to it once, and every consumer reads that record or
      // that budget. A turn resuming a parked run continues the count the
      // parked run wrote (its children's steps included), never below the
      // steps its own rows show; a runner start is a new run.
      // A subagent child: saved references or a saved binding, or a parked
      // row that names a run tree, or names a binding on a child's address (a
      // root under a host-supplied binding writes one on its row too).
      // Any address the runner builds (`::sub::`) is a child's, whatever else
      // is saved: a child a released version parked saved no child fields at
      // all, and with no saved ceiling it fails closed.
      const linked = session.scope.includes('::sub::') || (await session.childBinding()) !== null
        || (await session.childRefs()) !== null || tail?.tree != null;
      const { facts, claimed, readSteps } = started !== null ? { facts: started.facts, claimed: false, readSteps: started.readSteps }
        : await this.#allowanceFacts(session, runId, mode, contextKind, execution, prompt === '' ? tail : null, stored, linked, holdTtl, prompt === '' && execution == null);
      // A turn with no run context continues the count on its own ledger.
      if (execution == null) run.ledger.recordSteps(facts.used);
      const startSteps = run.ledger.steps;
      // The count its context's remainder was read at (G-387 round 8): a
      // step spent on a shared context since is counted, never re-added.
      const narrowBase = execution == null || readSteps === null ? startSteps : Math.min(readSteps, startSteps);
      if (claimed) delegation = { session, startSteps };
      const own = RunBudgets.allowance(facts);
      // A root run opens a tree; any turn on a child session the runner did
      // not start continues the run tree it was started in, holding what it
      // may spend of it (G-366).
      const held = started !== null ? { run, treeLeft: started.treeLeft }
        : await RunTrees.holdTree(session, runId, run, membership, holdTtl, own.own_left);
      run = held.run;
      if (planSteps.length > 0) this.#planSteps.set(runId, planSteps);
      // What a subagent child carries into every later turn the runner does
      // not start: the run tree it belongs to and the shared plan budget that
      // tree spends from, kept on the session and on the row it pauses on.
      if (run.binding !== null) {
        // Only the runner's own context writes them: a context the host
        // supplies never replaces the tree or the binding the child saved.
        // Under a run tree the host built there is no durable tree to name:
        // the references the child saved before are kept, never replaced
        // with nothing, so a later turn the runner does not start still
        // continues the tree it last had rather than a fresh root budget.
        // The plan ledger is the one of the run the child spends from
        // (membership.spends), not of the root its ledger names: a grandchild
        // of a child resumed under a host context keeps the child's.
        // A runner start wrote them when it committed (#startRunner).
        const refs: ChildRefs = started !== null ? started.refs
          : { tree: typeof membership.tree === 'object' ? membership.tree : null, planLedger: savedRefs.planLedger };
        this.#childRefs.set(runId, refs);
        if (started?.recorded === true) delegation = { session, startSteps };
      }
      // G-366: a turn serving a plan step with a shared budget holds what the
      // plan has left of the steps its own and its tree's allowance leave it.
      const planned = started !== null ? { run, planLeft: started.planLeft } : plans === null ? { run, planLeft: null }
        : await plans.planTurn(session, runId, run, context, prompt, Math.min(own.own_left, held.treeLeft ?? Number.POSITIVE_INFINITY));
      run = planned.run;
      const allowance = RunBudgets.allowance({ ...facts, treeLeft: held.treeLeft, planLeft: planned.planLeft });
      // Narrowed ONCE: the loop's step gate, a subagent's pre-check and every
      // hold it takes read this budget. A host or runner context can only
      // lower what it offered, never raise it.
      run = run.withBudget(new RunBudget(narrowBase + allowance.allowance, run.budget.maxCostUsd, run.budget.maxSeconds, run.budget.maxOutputTokensPerCall));
      RunTrees.allowed(runId, { ...facts, treeLeft: held.treeLeft, planLeft: planned.planLeft }, startSteps, run);
      // A call a person said yes to is carried out before the message is taken.
      // A subagent that is called again carries out every answer it was given, a no included, before its task.
      const answers = started?.answers === true;
      const carries = answers || (started === null && prompt !== '' && await this.#approvedCallWaits(session, mode));
      // A NEW prompt that carries no decision out: with no step to take it is
      // refused before anything is recorded. A turn left no step still acts on
      // its decisions, without a model step.
      // A runner start that committed is never refused here: its loop's
      // step gate stops it, with its task recorded.
      if (started === null && prompt !== '' && !carries && allowance.acts_without_step) {
        const planIsZero = allowance.plan_left === 0 && allowance.own_left > 0 && allowance.tree_left !== 0;
        throw planIsZero
          ? new HarnessError(PLAN_BUDGET_EXHAUSTED, 'This plan step may not proceed (plan_budget_exhausted): the shared plan budget has nothing left for it.')
          : HarnessError.runNotPermitted('This run may not start: its step budget has nothing left (its own ceiling, its run tree or a cost budget is spent).');
      }
      // A new message supersedes the paused step (below), and its turn keeps
      // the tools that step was offered: of a step without the harness's list,
      // the tools of its approved calls. What is carried out beside the message
      // is held to the scope of a resume.
      const beside = started === null && prompt !== '';
      // The reader this run's own pipeline put in the offer (G-391.4): a
      // session with no agent gets it from its mode's skills, not its tools.
      const ownReader = session.agent === null && this.#reader(session, mode, []) !== null;
      const inScope = (tools: readonly HarnessTool[], names = scope?.names): HarnessTool[] => (names === undefined ? [...tools] : tools.filter(tool => names.includes(tool.name)
        && (mode.tools.includes('*') || mode.tools.includes(tool.name) || planApprovalGate(tool) !== null
          || (ownReader && tool.name === 'skill_read'))));
      const gates = scope === null ? null : scope.legacy
        ? { person: new Set(scope.requested), ordinary: new Set<string>() }
        : { person: new Set<string>(), ordinary: new Set(scope.requested) };
      const carryOffer = new ToolOffer();
      const carried = carries ? carryOffer.settle(inScope(offered), this.#declared(mode), true) : [];
      if (scope !== null) {
        // A2 (round 18): every tool the resumed step's requests name (approved,
        // denied or unanswered) is gated for this whole run, the resolution
        // and the continuation alike: PERSON-gated when the step had no
        // trusted offer (a host's step, or an older worker's), so a denied
        // tool is never called again without a new person's approval; gated
        // as the mode gates under a trusted offer, so a person-gated call it
        // parked (in a step whose offer may leave the tool ungated) is
        // resolved and continued under a gate.
        if (started === null && prompt === '' && gates !== null) this.#resumeGates.set(runId, gates);
        if (scope.legacy) console.warn(`Pending approval has no valid stored tool scope; offering ${beside ? 'approved requests' : 'the requested tools'} only.`);
        offered = inScope(offered, beside && scope.legacy ? approvedToolNames(await thread.messages()).filter((name) => scope.names.includes(name)) : scope.names);
      }
      // G-391.4: the tools the mode's skills declare are held back from the
      // resolved offer until a skill_read of the skill succeeds in this run.
      const toolOffer = new ToolOffer();
      offered = toolOffer.settle(offered, this.#declared(mode), scope !== null && !beside);
      const called: string[] = [];

      // The tools this turn calls run inside it: a subagent tool reads the
      // turn's own run context from here (see activeTurn()). That includes a
      // call a person approved, run below before the model is called again:
      // outside this scope an approved subagent would run in no tree, at the
      // depth and on the budget of the context the host wired its tool with.
      const turn = run;
      const enclosing: EnclosingTurn = { runtime: this, sessionKey: session.key(), live: true, approved: 0, outer: enclosingTurns.getStore() };
      this.#enclosing.set(runId, enclosing);
      return await enclosingTurns.run(enclosing, () => activeTurns.run({ sessionKey: session.key(), runId, run: turn, fence: runFence, renew: renewLease, member: runId, planSteps }, async () => {
        // A RESUME (an empty prompt) acts on the decisions recorded since the
        // run stopped, before any model call, so the results land after the
        // calls they answer. A new message does the same first where a call a
        // person said yes to can still start; it then supersedes what is left
        // of the step (DECISION B, below). Never in a run tree that was
        // cancelled, nor under a context whose time is spent: an approved
        // call does not run after its tree was stopped or its time ran out
        // (the loop then stops the run before any model step), and the
        // decisions are left recorded for a later resume that can act.
        //
        // A RUNNER START acts on them only when every question of the child
        // was answered, and could be, as it began (`answers`). A question
        // nobody can answer any more, and a decision recorded on one since, are
        // not this delegation's to act on: its task row ends each call that is
        // still open as not run, in the same write as the task.
        const outOfTime = turn.budget.maxSeconds !== null && turn.ledger.elapsedSeconds() >= turn.budget.maxSeconds;
        // What a person's Stop ended is said first, whatever turn this is.
        await this.#endCancelledCalls(session, mode, runId);
        let ended = started !== null && !answers ? await this.#endApprovals(session, mode, runId, steps) : null;
        // A NEW message supersedes the paused step (DECISION B, G-387 round
        // 13): each of its calls that is still open is denied, and no later
        // decision is accepted for it. The denial is written in the SAME
        // write as the user row (below; G-404), never before it on its own.
        // A thread an older harness wrote may hold an earlier step it left
        // superseded and unanswered: answered once, first (0.11.x shape).
        if (started === null) await this.#answerReplacedSteps(session, mode, runId);
        // Nothing is stored for a call of an application's step that may have
        // run, so the application is told here, once for each call.
        if (started === null && steps !== undefined) await this.#tellUnstored(session, steps, stepping?.locked === true || prompt !== '');
        // Set where an approved call was left waiting because the run was stopped.
        const left = { open: false };
        // The rows this turn goes on from: what is written behind them, a newer step waiting on a person included, stops it.
        let history = stored.length;
        const cancelRequested = (): Promise<boolean> => turn.ledger.cancelRequested();
        if (started === null && prompt === '' && !(await cancelRequested()) && !turn.ledger.cancelled && !outOfTime) offered = await this.#resolveApprovals(session, mode, offered, runId, turn, called, startedTools, scope?.legacy === true, left, steps, stepping?.locked === true, toolNames, toolOffer, before);
        // Beside a new message: the calls a person said yes to run first, each
        // once, and the message is stored behind their results. Where the turn
        // is stopped before one of them starts, its yes stays stored and the
        // message is not taken: stored behind the call, it would close it.
        if (carries) {
          if (await cancelRequested() || turn.ledger.cancelled || outOfTime) left.open = true;
          else {
            if (gates !== null) this.#resumeGates.set(runId, gates);
            const carry = (): Promise<HarnessTool[]> => this.#resolveApprovals(session, mode, carried, runId, turn, called, startedTools, false, left, steps, stepping?.locked === true, toolNames, carryOffer, before);
            const borrows = !linked && (contextKind === 'none' || contextKind === 'metadata');
            try {
              await (borrows ? this.#asTheRunThatAsked(session, mode, planned.planLeft !== null, { runId, run: turn, fence: runFence, renew: renewLease }, tail, stored, holdTtl, carry) : carry());
            } finally {
              this.#resumeGates.delete(runId);
            }
          }
          if (answers) {
            if (left.open) {
              // Stopped before it carried an answer out: its task would end the call, so
              // it is not stored, and the answer stays, except where a person stopped it.
              if (await cancelRequested()) await session.stopAnswers(runId);
              throw turn.ledger.cancelled ? new StartRefused('cancelled', 'cancelled') : new StartRefused('time', 'exhausted');
            }
            ended = await this.#endApprovals(session, mode, runId, steps);
          }
        }

        if (prompt !== '' && !left.open) {
          // With attachments, the shape prism-ts's UserMessage.toObject() writes:
          // the media parts, then the turn's own text as a trailing text part,
          // which fromObject() strips back off. Without them, unchanged.
          const message: JsonObject =
            attachments.length === 0
              ? { type: 'user', content: prompt }
              : { type: 'user', content: prompt, additional_content: [...attachments, { text: prompt }], additional_attributes: {} };

          // A new message's user row carries the paused step's replaced
          // denial in the same write (supersede, G-404), decided inside the
          // thread lock, where every decision's pending check is too. It
          // never waits on the session lock (round 15): a call a resolution
          // is running has its started row, so the denial leaves it out, and
          // a new message from inside a running tool never stalls on its own
          // run's lock. While another live run is running a call a person
          // approved, the message is refused and nothing of it is stored.
          const written = await recordingInRun(runId, () => thread.record([...(ended?.rows ?? []), message], runId, started === null
            ? { supersede: true, guard: async (_rows, messages) => await session.refuseBesideApprovedCall(messages(), runId, this.#clock()) } : {}));
          // A step recorded while the approved calls ran is behind this turn now: the message closed what was open of it.
          if (carries) history = indexAt(await thread.readerRows(), written.at(-1)!.position);
          // Recorded the moment its row is (round 11), before any event: a
          // listener that throws or re-enters never sees a recorded task as
          // unrecorded, and a start whose task row exists is never undone.
          taskRecorded = true;
          // Only once those rows are stored (round 10): a write that failed
          // reports no denial that was never recorded.
          ended?.announce();
        }
        taskRecorded = true;
        // The task row CONFIRMS a runner start's records (round 9); clearing
        // their provisional marks is housekeeping only, and its failure
        // changes nothing.
        if (started !== null) {
          try {
            await session.confirmChildStart(runId, start?.fence ?? null);
          } catch {
            // The task row is the authority; the marks read as confirmed.
          }
        }

        return this.#loop(session, mode, turn, runId, provider, model, offered, called, startedTools, systemPrompt, schema, steps, history, toolOffer);
      }));
    } catch (error) {
      // THE MODEL'S OWN WORDS DO NOT BELONG IN A RUN ROW OR AN EVENT. A schema
      // violation names the values that missed, so its message carries pieces
      // of the document — and an event carrying those would put model output in
      // every listener's telemetry, which is the same reason tool arguments are
      // names-only here. The document is already in the thread, in full, where
      // it is read deliberately rather than shipped by default. An error that
      // holds one records its CODE.
      //
      // NOR ANY EXCEPTION'S OWN WORDS (G-387 round 8): this harness has no
      // content-capture setting, so the run row, run state and event carry
      // a fixed description with the class name and harness code only; the
      // exception itself still reaches the caller.
      //
      // Cleanup FIRST, and nothing read from the error before it (round 9).
      // A runner start that never recorded its task row is provisional: its
      // records already read as absent, so the undo is housekeeping only and
      // its failure changes nothing; its holds expire.
      // What was started stands on the error the caller gets, whatever ends the run.
      const line = startedCallsLine(startedTools);
      markStartedCalls(error, line);
      // Its end is announced below, or was refused with its lease: no second event tells of it.
      if (context !== undefined) this.#reported.add(context);
      // The start's own view ends first (round 11): from here its Session
      // reads its records by the provisional rule, as every other reader.
      session.endChildStartView(runId);
      if (started !== null && !taskRecorded) {
        try {
          await started.undo();
        } catch {
          // Housekeeping only; the failure below is the run's.
        }
      }
      // G-285: a person's cancel ends the run `cancelled`, with run.cancelled
      // INSTEAD of run.failed, never beside it.
      // The code read guarded (round 9): a getter that throws is no cancel.
      // And the code alone is no cancel: host code (a tool, a provider client)
      // can throw the same refusal. Only a cancel this run really reads, its
      // durable flag (or its tree's) or its own ledger, ends it cancelled.
      if (cancelCodeOf(error) && await cancelReallyRequested(session, runId, run)) {
        // A run whose session lease another worker took (G-414) lands no
        // cancelled end (the fenced write refuses it) and announces none.
        // The caller gets the lease loss, as the reference's failRunOn.
        let leaseLost: unknown = null;
        try {
          if (!(await session.runWasCancelled(runId))) await session.cancelRun(runId);
        } catch (failure) {
          if (HarnessError.isLeaseLost(failure)) leaseLost = failure;
          // Otherwise the event is still emitted and the error still reaches the caller.
        }
        try {
          await releaseHolds();
        } catch {
          // Each settle reports its own failure; the event is still emitted.
        }
        if (leaseLost !== null) throw leaseLost;
        this.#announceCancelled(session, runId, run, context?.turnId ?? null);

        throw error;
      }
      const failure = documentCode(error) ?? runFailure(error);
      // A run that lost its session lease (G-414; or the run reaper ended it,
      // G-391.5) writes no end and announces none: no ordinary failure
      // cleanup, as the reference's SessionLockLost::afterRejectedWrite.
      // By identity, never by code: only the harness's own lease loss skips
      // the cleanup; a host's error with that code fails the run as any other.
      const lost = HarnessError.isLeaseLost(error);

      // A failed end the fence refuses (the lease was lost after the error)
      // is the same lease loss: nothing is announced, and the caller gets it,
      // as on the cancel path above.
      let endLost: unknown = null;
      try {
        if (!lost) await session.failRun(runId, failure);
      } catch (refusal) {
        if (HarnessError.isLeaseLost(refusal)) endLost = refusal;
        // Otherwise the event is still emitted and the error still reaches the caller.
      }
      if (endLost !== null) {
        try {
          await releaseHolds();
        } catch {
          // Each settle reports its own failure.
        }
        throw endLost;
      }
      // A cancel set before the run's end turned it cancelled (G-285): its
      // end is announced as one, never as run.failed.
      // Not for a run that lost its lease: it announces nothing at all.
      let cancelled = false;
      try {
        cancelled = !lost && await session.runWasCancelled(runId);
      } catch {
        // Unknown: announced as the failure it was.
      }
      // Released BEFORE the event (round 12): settling never throws (it
      // reports by class name), and the finally does not settle again.
      try {
        await releaseHolds();
      } catch {
        // Each settle reports its own failure; the event is still emitted.
      }
      if (cancelled) {
        this.#announceCancelled(session, runId, run, context?.turnId ?? null);

        throw error;
      }
      if (!lost) {
        this.#emitFailure(run, session, runId, failure, line);
      }

      throw error;
    } finally {
      unwatchCancel();
      this.#resumeGates.delete(runId);
      // A message sent later by something this turn started is no longer its own.
      const enclosing = this.#enclosing.get(runId);
      if (enclosing !== undefined) enclosing.live = false;
      this.#enclosing.delete(runId);
      // While the lease is still held (G-472 W2b F2): the sequence is the
      // run's own state, written only while the run still holds its lease.
      if (steps !== undefined) await rememberSeq(session, runId, steps);
      // Settled while the lease is still held (a parked run's holds settle
      // here): a refund is fenced by it, and one made after its release
      // would be refused. Settling never throws.
      try {
        await releaseHolds();
      } catch {
        // Each settle reports its own failure.
      }
      await endLease();
      session.endChildStartView(runId);
      unwatchPlan();
      this.#childRefs.delete(runId);
      this.#planSteps.delete(runId);
      this.#releases.delete(runId);
    }
  }

  /** The app reads a subagent's error on `run.failed`, also when the subagent's own run did not begin. @internal */
  reportFailure(context: RunContext, session: Session, runId: string, error: unknown): void {
    if (!this.#reported.has(context)) this.#emitFailure(context, session, runId, documentCode(error) ?? runFailure(error), null);
  }

  #emitFailure(run: RunContext, session: Session, runId: string, failure: string, startedToolCalls: string | null): void {
    this.#events?.emit({
      type: 'run.failed',
      runId,
      sessionKey: session.key(),
      failure,
      ...(startedToolCalls === null ? {} : { startedToolCalls }),
      steps: run.ledger.steps,
      at: new Date().toISOString(),
      ...(session.agent === null ? {} : { harnessAgent: session.agent }),
    });
  }

  /** Tell the reader of the steps of each call of the paused step nothing is stored for, once for each call. */
  async #tellUnstored(session: Session, steps: RunStepTagger, inPlace: boolean): Promise<void> {
    if (unstoredCalls(await session.thread().read()).calls.length === 0) return;
    // Under the session lock, so that a result recorded meanwhile is seen.
    const tell = async (live: Session): Promise<void> => {
      const messages = await live.thread().read();
      const { position, calls } = unstoredCalls(messages);
      const recordedAt = messages.find((entry) => entry.position === position)?.recordedAt ?? '';
      const told = calls.length === 0 ? [] : await live.tellingOnce({ position, recordedAt }, calls);
      for (const { at, id, result } of calls) if (told.includes(at)) steps.toolResult(id, result, { ok: false, code: 'approval_denied', refused: true });
    };
    if (inPlace) await tell(session);
    else await this.#holding(session, tell);
  }

  async #loop(
    session: Session,
    mode: AgentMode,
    run: RunContext,
    runId: string,
    provider: string,
    model: string,
    initialOffer: readonly HarnessTool[],
    called: string[],
    startedTools: StartedCall[],
    systemPrompt: string,
    schema?: Readonly<JsonObject>,
    steps?: RunStepTagger,
    history = Number.POSITIVE_INFINITY,
    toolOffer?: ToolOffer,
  ): Promise<AgentResponse> {
    const thread = session.thread();
    // What the next request offers: the run's resolved offer, less the tools
    // its mode's skills hold back until read (G-391.4).
    let held: readonly HarnessTool[] = initialOffer;
    // The tools a step was no longer offered: a mode switched back brings none of them back.
    const withdrawn = new Set<string>();
    // Whether this run took its one extra step for late input (G-391.4).
    let continued = false;
    let text = '';
    let finishReason = 'stop';

    for (;;) {
      // G-285: a person's cancel, from this process or another, is read
      // before every model step (one step per provider request), and wins
      // over any budget stop.
      if (await run.ledger.cancelRequested()) throw HarnessError.runCancelled();

      // BEFORE the step, never after. Checking afterwards means the step that
      // broke the limit has already been paid for.
      const exhausted = run.ledger.exhaustion(run.budget);

      if (exhausted !== null) {
        return await this.#finish(session, runId, called, 'budget_exhausted', text, run, exhausted);
      }

      // A named agent's ceiling, on the same root ledger: refused before the
      // call, and only this agent is refused (G-321 E).
      const ceiling = session.agent === null ? null : (this.#agents[session.agent]?.spend_ceiling ?? null);
      if (session.agent !== null && ceiling !== null) run.ledger.assertAgentCeiling(session.agent, ceiling);

      // A NESTED PARK (round 16, item 3; the reference's rule): a NEWER step
      // than this run's history, written by anyone but this run (a tool's
      // own send on this session, another run, a host), waits on approval.
      // This run takes no further model step: it never sends a request whose
      // last step has unanswered calls, and never writes a row after that
      // step, so it never replaces it. What it ran is already recorded.
      //
      // Round 18 (Lane C A16/A18): "waits" counts every UNRESOLVED approval
      // (pending, or decided and not yet started: a person's approval is
      // never voided as replaced), and any OPEN call of the newest step (a
      // host step with an ungated call and no request): this run's next step
      // would replace it.
      const sent = await thread.readerRows();
      const pausedAt = pausedStepIndex(sent);
      if (pausedAt !== null && pausedAt >= history && isToolStep(sent[pausedAt]) && unresolvedApprovalIds(sent).length > 0) throw HarnessError.parkedElsewhere();
      let newest = -1;
      for (let at = sent.length - 1; at >= history; at -= 1) if (isToolStep(sent[at])) { newest = at; break; }
      if (newest !== -1 && answeredCalls(sent, newest).some((answered) => answered === false)) throw HarnessError.parkedElsewhere();

      // Renewed before every model step (round 18): a run that lost its
      // lease takes no further step, and delivers nothing.
      await this.#leases.get(runId)?.();
      // THE STEP BOUNDARY (G-391.4): after the step's tool results, right
      // before the request. A skill this run read brings its held-back tools
      // in; nothing outside the run's resolved offer can.
      if (toolOffer !== undefined) held = this.#activate(session, runId, run, toolOffer, held);
      // Then a person's injected messages, recorded as theirs before the
      // request that carries them. Not on a structured turn: its entries
      // wait for the next text turn.
      const delivered = schema === undefined && await this.#deliver(session, runId, run);
      // Proved again after a delivery and before the request: a run that
      // lost its lease meanwhile sends nothing.
      if (delivered) await this.#leases.get(runId)?.();
      const request = await thread.read();
      // The mode the session has now, and the newest pause, bound the offer of every step.
      const allowed = await this.#stillOffered(session, held.filter(({ name }) => !withdrawn.has(name)), mode, await this.#currentMode(session, mode), delivered ? await thread.readerRows() : sent);
      for (const { name } of held) if (!allowed.some((tool) => tool.name === name)) withdrawn.add(name);
      const offered: readonly HarnessTool[] = allowed;

      steps?.stepStart();
      const asking: LlmRequest = {
        systemPrompt,
        // Every result directly after its own step, a replaced step's too (G-412). G-415: a host row is sent
        // without provider content not its own.
        messages: requestView(request, (name) => mode.needsApproval(name)),
        tools: offered,
        provider,
        model,
        providerOptions: mode.providerOptions,
        ...(run.budget.maxOutputTokensPerCall === null ? {} : { maxOutputTokens: run.budget.maxOutputTokensPerCall }),
        ...(schema === undefined ? {} : { schema }),
      };
      let response: LlmResponse;
      try {
        response = await this.#client(asking);
      } catch (error) {
        // The request may have been answered, and paid for, before it failed: its cost is unknown, not zero.
        if (!refusedBeforeGenerating(error)) run.ledger.recordCost(null, session.agent);
        throw error;
      }

      run.ledger.recordSteps(1);
      run.ledger.recordCost(response.costUsd ?? null, session.agent);
      const received = responseToolCalls(response.toolCalls);
      if (response.finishReason !== 'error' && response.finishReason !== 'unknown') {
        // Two calls under one id: no result and no approval could say whose it is. Nothing of the reply is stored, and
        // none of its calls runs. A reply that failed runs nothing either way.
        const ids = received.map((call) => idText(call.id)).filter((id) => id !== '');
        if (new Set(ids).size !== ids.length) {
          steps?.error('duplicate_tool_call_id');
          throw HarnessError.duplicateToolCallId();
        }
        // A call without a name can be no tool's: the whole reply is refused too, before any of its calls runs.
        if (received.some((call) => showsNothing(idText(call.name)))) {
          steps?.error('tool_not_available');
          throw HarnessError.toolNotAvailable('', offered.map(({ name }) => name));
        }
      }
      text = response.text;
      finishReason = response.finishReason;

      // A client can hand back arguments it could not parse. Such a call is
      // recorded with none, asks nobody and runs nothing: the model is told.
      const unusable = new Set<LlmToolCall>();
      // A call is refused, too, when the provider item it is read from carries
      // arguments core refuses (G-494): the stored row says so, so it never runs.
      const refusedByItems = sealedCalls(
        received.map((call) => ({ id: call.id, result_id: call.resultId ?? null, arguments: call.arguments as unknown })),
        isJsonObject(response.additionalContent) ? response.additionalContent as JsonObject : null,
      ).refused;
      const toolCalls = received.map((call, at) => {
        // The run's own object: what the client does to its reply later changes nothing here. Arguments given as text are read into one.
        const read = refusedByItems.has(at) ? null : usableArguments(call.arguments);
        const usable = read === call.arguments ? copiedArguments(read) : read;
        if (usable !== null) return { ...call, arguments: usable };
        const recorded: LlmToolCall = { ...call, arguments: {} };
        unusable.add(recorded);
        return recorded;
      });
      if (steps !== undefined) {
        // Provider state names reasoning `thinking` (Anthropic, as prism-ts
        // records it); the client returns a whole response, so each is one delta.
        const thinking = response.additionalContent?.thinking;
        if (typeof thinking === 'string' && thinking !== '') steps.thinking(thinking);
        if (response.text !== '') steps.text(response.text);
      }
      const failedFinish = finishReason === 'error' || finishReason === 'unknown' ? finishReason : null;
      const answering = schema !== undefined && toolCalls.length === 0;
      const metadata: JsonObject | undefined = answering
        ? { ...(response.additionalContent ?? {}), structured: response.structured ?? null }
        : (response.additionalContent as JsonObject | undefined);
      // The calls the reply does not show as the application's to run, decided once: nobody is asked about them, and none runs.
      const unasked = assistantRow(response.text, toolCalls, metadata, []);
      const notShown = new Set(failedFinish === null ? toolCalls.filter((call) => approvalExpires(unasked, call)) : []);
      // The mode can have been switched while the model was answering: the one the session has now says whether a person is
      // asked. Where it cannot be read, no call that needs nobody runs, below.
      const current = await this.#currentMode(session, mode).catch(() => mode);
      const has = await this.#modeNowHas(session, mode, current).catch(() => () => false);
      // The host policy is read per call, never cached for the run, so a
      // replacement applies from the next call (G-326).
      const autoAllowed = new Set<LlmToolCall>();
      const gated: LlmToolCall[] = [];
      for (const call of failedFinish === null ? toolCalls : []) {
        if (unusable.has(call) || notShown.has(call)) continue;
        const tool = offered.find((candidate) => candidate.name === call.name);
        // A plan tool gates itself (G-360), in place of the mode's list and
        // the host policy: neither can ask about it or let it through.
        const own = planApprovalGate(tool);
        if (own !== null) {
          // The mode has no plans now: nobody is asked, nothing is recorded, and it does not run, below.
          if (!has(tool!)) continue;
          // The host's call policy first: a call it forbids records nothing,
          // asks no one, and is refused by the authorizer when it runs.
          const authorized = this.#authorizer === undefined || tool === undefined
            ? true : await this.#authorizer.allowsCall(session, tool, call.arguments);
          if (await own(call.arguments, authorized)) gated.push(call);
          continue;
        }
        // A tool the mode has no longer: nobody is asked, and it does not run, below.
        if (tool === undefined ? !inMode(current, mode, call.name) : !has(tool)) continue;
        const resumeGate = this.#resumeGates.get(runId);
        const personGated = resumeGate?.person.has(call.name) === true;
        if (!personGated && resumeGate?.ordinary.has(call.name) !== true && !current.needsApproval(call.name)) continue;
        if (!personGated && tool !== undefined && this.#toolPolicy.allows(tool)) {
          autoAllowed.add(call);
          continue;
        }
        gated.push(call);
      }
      // Thread.record() binds each request to the exact call the person is
      // shown (round 15): its tool and the digest of its arguments.
      const requests: ApprovalRequestEntry[] = gated.map((call) => ({
        approval_id: `apr_${randomUUID().replaceAll('-', '')}`,
        tool_call_id: call.id,
        arguments_format: ARGUMENTS_AS_SENT,
      }));

      // The next step's request is built from this row, so it keeps what a
      // provider needs sent back: each call's arguments and provider ids, the
      // turn's provider state, and the approvals it is waiting on (G-58).
      const row: JsonObject = assistantRow(response.text, toolCalls, metadata, requests);
      // A call whose arguments the client could not use is recorded as the
      // reference records it (round 18, thr-0055): the marker, flagged; the raw
      // text the model sent is never stored, and the record never runs.
      if (unusable.size > 0) {
        row.tool_calls = (row.tool_calls as ToolCallRow[]).map((call, at) => (unusable.has(toolCalls[at]!) ? unusableCallRecord(call) : call));
      }
      // Nor in the provider-native items kept for the replay (G-472,
      // thr-0056; G-494): each call item holds what its call runs with.
      Object.assign(row, storedAsRun(row));
      if (requests.length > 0) {
        row.harness_tool_names = offered.map(tool => tool.name);
        // What each question is about: a yes starts nothing else.
        row[ASKED_SUBAGENTS_KEY] = askedSubagents(gated.map(({ name }) => name), (name) => this.#subagentUnder(session, current, offered.find((tool) => tool.name === name) ?? name));
        // The plan steps these questions are asked for: once their plan is
        // cancelled or replaced, no answer to them starts a call.
        const asksFor = this.#planSteps.get(runId) ?? [];
        if (asksFor.length > 0) row[ASKED_FOR_PLAN_KEY] = asksFor.map((step) => ({ ...step }));
        // The steps this run has used, its children's included, which its
        // resume continues from; and what it has left of its allowance, plan
        // narrowing included, which nothing reads to decide a budget (G-387).
        const allowance = RunTrees.allowanceOf(runId);
        if (allowance !== null) {
          row.harness_steps_used = allowance.used_at_park;
          row.harness_steps_left = allowance.left_at_park;
        }
        // What the resume continues from (pausedRunState): the agent's spend
        // so far, and a subagent child's model binding.
        if (session.agent !== null) {
          row.harness_agent_spend = {
            cost_usd: run.ledger.agentCostUsd(session.agent),
            unmetered_runs: run.ledger.agentUnmeteredRuns(session.agent),
          };
        }
        if (run.binding !== null) {
          row.harness_binding = {
            session: { ...run.binding.session },
            declared: { ...run.binding.declared },
            parent_mode: { ...run.binding.parentMode },
          };
          const refs = this.#childRefs.get(runId);
          // Only for a run in a tree it did not open (a child the runner
          // started, or a turn continuing a saved tree): read back, a tree a
          // root opened would be continued as a saved tree that has no record.
          const member = RunTrees.memberOf(runId);
          const tree = member?.tree;
          if (member !== null && member.route !== 'open' && tree !== undefined && typeof tree === 'object') {
            row.harness_tree = { session: tree.session, run: tree.run };
          }
          if (refs?.planLedger != null) row.harness_plan_ledger = { ...refs.planLedger };
        }
      }
      // The runtime's OWN step by identity (round 18, Lane C A16): record()
      // may write a replaced denial BEFORE it (a step another writer
      // recorded during the model request is superseded by this one), so the
      // step is the last row appended, the one assistant row of the write.
      const recordedStep = (await recordingInRun(runId, () => thread.record([row], runId, { offered: offered.map((tool) => tool.name) }))).filter((entry) => entry.message.type === 'assistant').at(-1);
      // A park this write made carries a fresh mark: the run's durable record
      // carries the same one, and the digest of the offer it stored, so a
      // record recreated or rewritten without them never resumes that step's
      // approvals. Taken from the write itself, never read back from the
      // thread, and never from a caller.
      await session.rememberParkMark(runId);
      // Every result row the harness writes for this step names it (round
      // 15): a tool-call step another writer records while a call runs never
      // takes the call's result.
      const forStep = <T extends JsonObject | ToolResultRow>(resultRow: T): T => (recordedStep === undefined ? resultRow : answeringStep(resultRow, recordedStep.position));

      if (failedFinish !== null) {
        // The code travels; nothing the provider said does.
        steps?.error('model_step_failed');
        // Complete the transcript with refusals, never approval requests, so a
        // later resume cannot dispatch calls from this failed response.
        if (toolCalls.length > 0) {
          await recordingInRun(runId, () => thread.record([forStep(toolResultRow(toolCalls.map(call =>
            toolResultEntry(call, `Not run: model step failed (${failedFinish}).`))))], runId));
        }
        throw HarnessError.modelStepFailed(failedFinish);
      }

      // G-391.4 `continue`: a finished turn takes ONE more step for input
      // that arrived after its last boundary, through every gate.
      // The cancel is read FIRST (G-285): a cancelled run never takes the continue step.
      if (toolCalls.length === 0 && schema === undefined && !continued && finishReason === 'stop'
        && !(await run.ledger.cancelRequested()) && run.ledger.exhaustion(run.budget) === null && await this.#moreInput(session)) {
        continued = true;
        steps?.stepFinish(response.text);
        continue;
      }

      if (toolCalls.length === 0) {
        steps?.stepFinish(response.text);
        if (schema !== undefined) {
          // Recorded first, then checked: the exchange happened either way, and
          // a failure here fails the run through the caller's catch.
          this.#assertDocument(schema, response);
        }

        const finished = await this.#finish(session, runId, called, finishReason, text, run, null);

        if (schema === undefined) return finished;

        const structured: StructuredAgentResponse = { ...finished, structured: response.structured as JsonValue };

        return structured;
      }

      // The calls that need nobody run now, as in the reference, and their
      // results are recorded even when the step then stops for a person.
      // Each with its position among the step's calls.
      const results: { entry: ToolResultEntry; at: number; started: boolean }[] = [];
      const positionOf = (call: LlmToolCall): number => toolCalls.indexOf(call);

      for (const call of toolCalls) steps?.toolCall(call.id, call.name, call.arguments);

      for (const call of gated) this.#toolDecision('tool_approval_asked', session, runId, call, offered.find((tool) => tool.name === call.name), 'person');

      // WRITE-AHEAD for the UNGATED batch too (round 16, item 3): each call
      // that may run now gets its started row, in one write under the
      // private in-run token, before any of them runs. A results write that
      // then fails leaves each reading interrupted ("it may have run"):
      // never "not run", never run again, and a superseding write answers it
      // as in progress.
      //
      // GUARDED (round 17, Py run21 F2): built inside the thread lock, only
      // for the calls still OPEN on their step. A row a listener or a host
      // wrote since the step (a user row, a text row) replaced the step and
      // denied its open calls: such a call keeps that ONE outcome and never
      // runs. And when the write fails (TS run20 F3b), nothing of the batch
      // has run: each call is answered "not run" (best effort), so it never
      // reads as a call with no outcome.
      const ungated = toolCalls.filter((candidate) => !gated.includes(candidate) && !unusable.has(candidate) && !notShown.has(candidate));
      let runnable = new Set<LlmToolCall>(ungated);
      if (ungated.length > 0 && recordedStep !== undefined) {
        const open: LlmToolCall[] = [];
        try {
          await recordingInRun(runId, () => thread.record([toolResultRow([])], runId, {
            build: (rows) => {
              const answered = answeredCalls(rows, indexAt(rows, recordedStep.position));
              open.length = 0;
              for (const call of ungated) if (answered[positionOf(call)] === false) open.push(call);
              return open.map((call) => startedRow(call, null, recordedStep.position));
            },
          }));
        } catch (error) {
          try {
            await recordingInRun(runId, () => thread.record([toolResultRow([])], runId, {
              build: (rows) => {
                const answered = answeredCalls(rows, indexAt(rows, recordedStep.position));
                const entries = ungated.filter((call) => answered[positionOf(call)] === false).map((call) => toolResultEntry(call, UNSTARTED_RESULT));
                return entries.length === 0 ? [] : [forStep(toolResultRow(entries))];
              },
            }));
          } catch {
            // The store is failing: the first failure is the run's.
          }
          throw error;
        }
        runnable = new Set(open);
      }

      const calledHere = toolCalls.filter((candidate) => !gated.includes(candidate));
      // The events of the calls that do not run, by their place. A listener hears of one once its outcome is stored.
      const untold = new Map<number, () => void>();
      const recordAndTell = async (): Promise<void> => {
        const stored = await this.#recordOutcomes(session, runId, recordedStep?.position, results);
        for (const [at, tell] of untold) if (stored.has(at)) tell();
      };
      try {
        for (const call of calledHere) {
          const at = positionOf(call);
          /** The call does not run: what the reader of the steps is told, and what is stored. */
          const answer = (result: string, outcome: ToolCallOutcome, started = false): void => {
            const entry = toolResultEntry(call, result);
            steps?.toolResult(call.id, entry.result, outcome);
            results.push({ entry, at, started });
          };
          if (unusable.has(call)) { answer(notAnObject(call.name), { ok: false, code: 'tool_failed', refused: false }); continue; }
          // The reply does not show that the call is the application's to run: as for an approval, it does not run.
          if (notShown.has(call)) { answer(notForTheApp(call.name), { ok: false, code: 'tool_not_available', refused: true }); continue; }
          // Answered since the step (replaced): its one outcome stands, and it never runs.
          if (!runnable.has(call)) continue;
          // Checked again before EACH call (round 18, Lane C A19), read under
          // the thread lock: a row written while an earlier call of the batch
          // ran may have answered this one, and the first outcome stands. Its
          // started row is then answered by that row: the call never runs.
          if (recordedStep !== undefined) {
            const answered = await answeredMeanwhile(thread, recordedStep.position, runId, at);
            if (answered !== null) {
              if (answered.told !== null) steps?.toolResult(call.id, answered.told, answered.outcome);
              continue;
            }
          }
          // An earlier call of the step, or another worker, can have stopped the run, switched the mode or withdrawn the
          // permission since the model was asked. G-285: the person's cancel is read immediately before each call, and once
          // more after the policies were asked. A call already running is never interrupted.
          const stopped = async (): Promise<'cancelled' | 'stopped' | null> => (await run.ledger.cancelRequested() ? 'cancelled' : run.ledger.stopped(run.budget) ? 'stopped' : null);
          const now = await stopped() ?? (offered.some((tool) => tool.name === call.name) ? await this.#allowedNow(session, runId, mode, offered, call.name) : 'run');
          const admitted = now === 'run' ? await this.#admitted(session, runId, mode, offered, call) : now;
          // A call that is not authorized ends the run with its own error, also where a cancel cannot be read.
          const ready = await stopped().catch((error: unknown) => { if (admitted === 'not authorized') return null; throw error; }) ?? admitted;
          if (ready === 'cancelled') { answer(CANCELLED_TOOL_RESULT, REFUSED_CALL, true); continue; }
          if (ready === 'stopped') { answer(RUN_STOPPED, REFUSED_CALL, true); continue; }
          if (ready === 'gone') { answer(notAvailable(call.name), { ok: false, code: 'tool_not_available', refused: true }, true); continue; }
          const tool = offered.find((candidate) => candidate.name === call.name);
          // Checked again at the moment it would run: a revoke since the step
          // began refuses it rather than letting the old answer stand.
          if (autoAllowed.has(call) && (tool === undefined || !this.#toolPolicy.allows(tool))) {
            untold.set(at, () => this.#toolDecision('tool_denied', session, runId, call, tool, 'policy'));
            answer('Not run: this call needs approval, and the tool policy no longer allows it.', REFUSED_CALL, true);
            continue;
          }
          if (ready === 'ask') { answer(needsApprovalNow(call.name), REFUSED_CALL, true); continue; }
          if (ready === 'not authorized') throw HarnessError.callNotAuthorized(call.name);
          if (autoAllowed.has(call)) this.#toolDecision('tool_auto_allowed', session, runId, call, tool, 'policy');
          called.push(call.name);
          run.ledger.recordCall();
          if (ready.args !== null) startedTools.push({ name: call.name, id: idText(call.id) });
          const invoked = await this.#invoke(ready, call, toolOffer);
          steps?.toolResult(call.id, invoked.entry.result, invoked.outcome);
          results.push({ entry: invoked.entry, at, started: true });
        }
      } catch (error) {
        // The calls before this one are done: their results are kept. This error ends the run, also when they cannot be stored.
        await recordAndTell().catch(() => {});
        throw error;
      }

      // Built in the thread lock: every call keeps exactly one outcome.
      await recordAndTell();

      // After the results, as core yields them: the calls that ran, then the
      // ones waiting on a person.
      for (const request of requests) steps?.approvalRequest(request.approval_id, request.tool_call_id);
      steps?.stepFinish(response.text);

      // What is STILL pending, read again after the batch (round 17, TS
      // run20 F3a, Py run21 F2; DECISION 8, the reference's shape). A row
      // written since the step (a person's message, a host, a tool's own
      // send) may have replaced it: its approvals are then no longer pending
      // and are never listed. When its step is no longer the paused one, the
      // turn is not awaiting approval: it ends "replaced" (nothing waits) or
      // "parked_elsewhere" (a newer step's approvals wait; that step is never
      // replaced), with no pending approvals and no further model step.
      let waiting = requests;
      if (requests.length > 0) {
        const after = await thread.settledReaderRows();
        const pending = pendingApprovalIds(after);
        // Decided by its step, never by what is undecided (decision 8 as
        // amended; round-17 review TS F1): a decision recorded meanwhile
        // leaves the step paused, its call waiting for the next resume, so
        // the turn stays awaiting approval (listing what is still undecided).
        // A newer step "waits" while ANY of its approvals is unresolved
        // (round 18, Lane C A15: pending, or decided and not yet started).
        const pausedNow = pausedStepIndex(after);
        if (pausedNow === null || positionAt(after, pausedNow) !== recordedStep?.position) {
          const stopped = unresolvedApprovalIds(after).length > 0 ? 'parked_elsewhere' : 'replaced';
          return await this.#finish(session, runId, called, stopped, text, run, stopped, false);
        }
        const own = new Set(pending);
        waiting = requests.filter((request) => own.has(request.approval_id));
      }

      if (requests.length > 0) {
        // G-285: a run a person cancelled does not park; it ends cancelled.
        // Parking is noted under the cancel lock, so a cancel racing it
        // either sees a parked run (and settles it) or is seen here.
        if (await run.ledger.cancelRequested() || !(await session.parkRun(runId))) throw HarnessError.runCancelled();

        // G-360: the run stops here for a person; a plan binds the approvals
        // this turn staged, as it does when a run finishes.
        await session.planService()?.afterTurn(session);

        // FAILS CLOSED. The gated calls have not run, and the requests are in
        // the thread, so a different process can resume after a person answers.
        return {
          runId,
          text,
          steps: run.ledger.steps,
          toolCalls: called,
          finishReason: 'awaiting_approval',
          pendingApprovals: gated.flatMap((call, index) => (waiting.includes(requests[index]!) ? [{
            id: requests[index]!.approval_id,
            toolCallId: call.id,
            tool: call.name,
            arguments: clone(call.arguments),
          }] : [])),
          stoppedBecause: null,
          injectionsCarried: (await session.pendingInjections()).length,
          // Still paused (checked above), nothing undecided: decided, waiting for a resume.
          decidedAwaitingResume: waiting.length === 0,
        };
      }
    }
  }

  /**
   * The session's mode now, read from its stores; `mode` itself, the one the run began in, while it is still that one.
   * After `forget()` the run keeps its mode: the default counts from the next run. A stored mode that cannot be read, or
   * is not configured, is an error: neither the mode the run began in nor the default takes its place.
   */
  async #currentMode(session: Session, mode: AgentMode): Promise<AgentMode> {
    const now = await session.mode();
    return now === null || now === mode.name ? mode : this.#modes.forAgent(session.agent).resolve(now);
  }

  /**
   * Of the tools offered, those that the session's mode now (`current`) and the newest pause of the thread have. Never
   * one more.
   */
  async #stillOffered(session: Session, offered: readonly HarnessTool[], mode: AgentMode, current: AgentMode, rows: readonly JsonObject[]): Promise<HarnessTool[]> {
    const scope = approvalToolScope(rows);
    const has = await this.#modeNowHas(session, mode, current);
    return offered.filter((tool) => has(tool) && (scope === null || scope.names.includes(tool.name)));
  }

  /**
   * Which tools of the run the session's mode now has. A plan tool, the skill reader and a declared subagent come with a
   * mode, and a `*` in its list names none of them: each counts only while the mode now has it itself, a subagent with
   * the very declaration its tool runs. A subagent tool that neither mode declares is a tool like any other.
   */
  async #modeNowHas(session: Session, mode: AgentMode, current: AgentMode): Promise<(tool: HarnessTool) => boolean> {
    if (current === mode) return () => true;
    const comes = new Map<string, boolean>();
    const plans = session.planService();
    if (plans !== null) {
      const now = (await plans.tools(session, current.name)).map(({ name }) => name);
      for (const { name } of await plans.tools(session, mode.name)) comes.set(name, now.includes(name));
    }
    if (this.#reader(session, mode, mode.tools) !== null) comes.set('skill_read', this.#reader(session, current, current.tools) !== null);
    return (tool) => {
      const come = comes.get(tool.name);
      if (come !== undefined) return come;
      if (!listed(current, tool.name)) return false;
      const [before, now] = [subagentIn(mode, tool.name), subagentIn(current, tool.name)];
      return (before === undefined && now === undefined) || sameSubagent(subagentOf(tool) ?? before, now);
    };
  }

  /**
   * The subagent the mode has under the name of a tool, or undefined for none: a plan tool, the skill reader and a
   * registered tool are none, and neither is a subagent the mode of a named agent declares and does not list.
   */
  #subagentUnder(session: Session, mode: AgentMode, tool: HarnessTool | string): Subagent | undefined {
    const name = typeof tool === 'string' ? tool : tool.name;
    if (typeof tool !== 'string' && planApprovalGate(tool) !== null) return undefined;
    if (name === 'skill_read' && this.#reader(session, mode, mode.tools) !== null) return undefined;
    return session.agent !== null && !listed(mode, name) ? undefined : subagentIn(mode, name);
  }

  /**
   * The tools without those of a subagent the mode declares otherwise: a subagent comes with the mode, and its tool counts
   * only for the same whole declaration. One the mode does not declare is a tool like any other.
   */
  #withoutOtherSubagents(mode: AgentMode, tools: Map<string, HarnessTool>): Map<string, HarnessTool> {
    return new Map([...tools].filter(([, tool]) => {
      const [runs, declared] = [subagentOf(tool), subagentIn(mode, tool.name)];
      return runs === null || declared === undefined || sameSubagent(runs, declared);
    }));
  }

  /**
   * Whether a call to the tool asks a person in the mode the session has now. A plan tool gates itself. A tool the
   * resumed step had no trusted offer for needs a person whatever the mode or the host policy says.
   */
  #asksNow(runId: string, current: AgentMode, tool: HarnessTool): boolean {
    if (planApprovalGate(tool) !== null) return false;
    const gate = this.#resumeGates.get(runId);
    if (gate?.person.has(tool.name) === true) return true;
    return (gate?.ordinary.has(tool.name) === true || current.needsApproval(tool.name)) && !this.#toolPolicy.allows(tool);
  }

  /**
   * Read right before a call runs: whether its tool is still one of the run's
   * and may still be offered ('gone' when not, or when that cannot be read), and whether the mode now
   * asks a person about it ('ask'). What the offer policy throws ends the run.
   */
  async #allowedNow(session: Session, runId: string, mode: AgentMode, offered: readonly HarnessTool[], tool: string): Promise<'run' | 'ask' | 'gone'> {
    const now = await this.#inModeNow(session, mode, offered, tool);
    if (now === null) return 'gone';
    const { current, held } = now;
    // The permission can have been withdrawn since the run began.
    const authorizer = this.#authorizer;
    if (authorizer !== undefined) {
      // Asked with the kind of session the offer was decided with: read-only for a named agent or a narrowed list.
      const ask = async (asked: Session): Promise<boolean> => await authorizer.stillOffers(asked, held);
      const legacy = session.agent === null && !this.#narrowRequestedTools;
      if (!(legacy ? await ask(session) : await session.resolveReadOnly(current.name, ask))) return 'gone';
    }
    return this.#asksNow(runId, current, held) ? 'ask' : 'run';
  }

  /** The mode the session has now, and the tool of the run while that mode and the newest pause have it; null when not, or when that cannot be read. */
  async #inModeNow(session: Session, mode: AgentMode, offered: readonly HarnessTool[], tool: string, rows?: readonly JsonObject[]): Promise<{ current: AgentMode; held: HarnessTool } | null> {
    try {
      const current = await this.#currentMode(session, mode);
      const held = (await this.#stillOffered(session, offered, mode, current, rows ?? await session.thread().readerRows())).find(({ name }) => name === tool);
      return held === undefined ? null : { current, held };
    } catch {
      return null;
    }
  }

  /**
   * Asks every policy the call still has to pass, before it runs: what one throws ends the run. The mode can have been
   * switched while a policy was asked, so it is read once more after the last one: here, or, for an `approved` call, in
   * the step that stores its start. Returns the tool to run with its arguments, or why it does not run: its tool is
   * 'gone', a policy said no, or the mode now asks a person.
   */
  async #admitted(session: Session, runId: string, mode: AgentMode, offered: readonly HarnessTool[], call: LlmToolCall, approved = false): Promise<Ready | 'ask' | 'gone' | 'not authorized'> {
    const tool = offered.find((candidate) => candidate.name === call.name);

    if (tool === undefined) {
      throw HarnessError.toolNotAvailable(
        call.name,
        offered.map((candidate) => candidate.name),
      );
    }

    // Its own copy of the arguments: what the tool does to them changes no stored row. Each policy gets a further copy.
    const args = copiedArguments(call.arguments);
    if (args === null) return { tool, args };
    const behind = await behindPolicies(tool, args, this.#authorizer);
    if (typeof behind === 'string') return behind === 'not offered' ? 'gone' : behind;
    // Nothing was asked: nothing can have changed since the mode was read.
    if (!approved && (behind !== tool || this.#authorizer !== undefined)) {
      const now = await this.#inModeNow(session, mode, offered, call.name);
      if (now === null) return 'gone';
      if (this.#asksNow(runId, now.current, now.held)) return 'ask';
    }
    return { tool: behind, args };
  }

  /**
   * Record the outcomes of a step's calls, each with its place in the step, in
   * one row that names the step: a step recorded while a call runs never takes
   * the call's result (G-407). A result the application stored for a call
   * stands: no outcome is recorded beside it. A `started` call's outcome is
   * recorded otherwise; any other only while the call still has none (a
   * superseding write may have denied it since).
   */
  async #recordOutcomes(session: Session, runId: string, position: number | undefined, outcomes: readonly { at: number; entry: ToolResultEntry; started: boolean }[]): Promise<ReadonlySet<number>> {
    let recorded = new Set<number>();
    if (outcomes.length === 0 || position === undefined) return recorded;
    await recordingInRun(runId, () => session.thread().record([toolResultRow([])], runId, {
      build: (rows, stored) => {
        const messages = stored();
        const index = messages.findIndex((entry) => entry.position === position);
        const [standing, stands] = [standingResults(messages, index, true), standingResults(messages, index, false)];
        const answered = answeredCalls(rows, indexAt(rows, position));
        const entries = outcomes.filter(({ at, entry, started }) => !(isOutcome(entry.result) ? standing : stands).has(at) && (started || answered[at] !== true));
        recorded = new Set(entries.map(({ at }) => at));
        return entries.length === 0 ? [] : [answeringStep(toolResultRow(entries.map(({ entry }) => entry)), position)];
      },
    }));
    return recorded;
  }

  /**
   * Act on the decisions recorded for the last turn that stopped for a person.
   *
   * The model is NOT asked again. Asked again, a provider issues the call
   * afresh under a new id, and a decision recorded against the old one never
   * matches. The calls that stopped the run are answered where they are:
   *
   * - approved: run, once;
   * - denied: the reason, as the result the model sees;
   * - no decision: refused, "No approval response provided", or that it may have
   *   run (`notStartedText`). Record every decision before resuming.
   *
   * A call that already has a result is done and never runs again, whatever
   * its decision says. The results are recorded as one tool result row holding
   * every result and decision for the turn, as the reference writes it. A
   * result the application stores for a call meanwhile stands: no outcome is
   * recorded beside it.
   */
  /**
   * The rows a runner start's task row ends its child's pending calls with
   * (G-387 round 9): each one NOT RUN, whatever decision is recorded on it.
   * Nothing is invoked; the rows are written with the task row, in one write.
   */
  async #endApprovals(session: Session, mode: AgentMode, runId: string, steps?: RunStepTagger): Promise<{ rows: JsonObject[]; announce: () => void }> {
    const work = await this.#unresolved(session, mode);
    if (work === null) return { rows: [], announce: () => {} };
    const inputs = work.calls.map((call) => ({ id: call.id, name: call.name, arguments: work.ambiguous.has(call.id) ? {} : call.arguments, resultId: call.result_id }));
    // ONE row, in the reference's shape (round 12): the ended calls, each
    // with the one fixed result, and the row marked with the approvals they
    // were asked under, each call's OWN approval, paired by position (G-392).
    // A tool controls only its `result` string, and the replay view and
    // every builder rebuild rows from their known keys, so no tool result,
    // argument or model output can produce the mark.
    const row = endedByStartRow(inputs, inputs.map((_input, index) => work.approvalIds[index]));

    return {
      // It answers the paused step's calls, and names that step (round 15).
      rows: [answeringStep(row as unknown as JsonObject, work.position)],
      // The events and run steps for them, emitted by the caller only once
      // the rows are recorded with the task row (G-387 round 10).
      announce: () => {
        inputs.forEach((input, index) => {
          this.#toolDecision('tool_denied', session, runId, input, undefined, 'policy');
          steps?.toolResult(input.id, row.tool_results[index]!.result, { ok: false, code: 'approval_denied', refused: true });
        });
      },
    };
  }

  /**
   * The tools a turn's names resolve to. A tool the MODE lists that no source
   * supplies counts as not supplied instead of refusing the turn (G-472 E2;
   * G-493, the reference's offer): it is simply not offered, so a paused call
   * that names it is answered "not offered" at a resume, a new message
   * supersedes its step, and a tool registered under that name later never
   * revives it. On a resume any unsupplied name counts so. A name the caller
   * adds that the mode does not list still refuses the turn
   * (tool_not_available), as before.
   */
  async #resolveForTurn(names: readonly string[], session: Session, resume: boolean, listed: readonly string[]): Promise<Map<string, ResolvedTool>> {
    let resolved: Map<string, ResolvedTool>;
    try {
      resolved = await this.#tools.resolveDetailed(names, session);
    } catch (error) {
      if (!(error instanceof HarnessError) || error.code !== 'tool_not_available') throw error;
      const supplied = new Map<string, ResolvedTool>();
      for (const name of names) {
        try {
          for (const [key, tool] of await this.#tools.resolveDetailed([name], session)) supplied.set(key, tool);
        } catch (missing) {
          if (!(missing instanceof HarnessError) || missing.code !== 'tool_not_available' || !(resume || listed.includes(name))) throw missing;
        }
      }
      return supplied;
    }
    // The root registry leaves out a name nothing supplies (an agent
    // namespace refuses it, above): a name the caller added that the mode
    // does not list is refused here, as before.
    if (!resume && !names.includes('*')) {
      const refused = names.find((name) => !resolved.has(name) && !listed.includes(name));
      if (refused !== undefined) throw HarnessError.toolNotAvailable(refused, [...new Set([...this.#tools.names(), ...resolved.keys()])].sort());
    }
    return resolved;
  }

  async #resolveApprovals(
    session: Session,
    mode: AgentMode,
    offered: HarnessTool[],
    runId: string,
    run: RunContext,
    called: string[],
    startedTools: StartedCall[],
    legacyDiagnosticEmitted: boolean,
    /** Set where an approved call was left waiting because the run was stopped. */
    left: { open: boolean },
    steps?: RunStepTagger,
    alreadyLocked = false,
    requested?: readonly string[],
    toolOffer?: ToolOffer,
    /** The run the session had before this one. */
    before: RunState | null = null,
  ): Promise<HarnessTool[]> {
    // A read without the lock first: nearly every send() has nothing to resolve
    // and should not wait on the session lock to find that out.
    const ungatedOpen = async (live: Session): Promise<boolean> => {
      const rows = await live.thread().readerRows();
      return unansweredUngatedCalls(rows, (name) => mode.needsApproval(name)).length > 0 && ungatedAnswers(rows, mode, await live.thread().read()).length > 0;
    };
    if ((await this.#unresolved(session, mode)) === null && !(await ungatedOpen(session))) return offered;

    // Then under the session lock, reading again inside it. Two workers resuming
    // the same session at once would otherwise both find the approved call with
    // no result, and both run it. The second now waits, finds the result the
    // first recorded, and runs nothing. If it cannot get the lock it throws
    // SessionLocked, and nothing runs. A streamed turn already holds that lock
    // for the whole turn, and the lock is not reentrant, so it resolves in place.
    // `seen`: how many rows the pass before this one read, where one sent the turn here again.
    const resolve = async (live: Session, seen = -1): Promise<HarnessTool[]> => {
      const work = await this.#unresolved(live, mode);

      if (work === null) {
        // Nothing gated to resolve, but the paused step has an UNGATED call
        // with no outcome (round 17): answered interrupted, once.
        await recordingInRun(runId, () => live.thread().record([toolResultRow([])], runId, { build: (rows, stored) => ungatedAnswers(rows, mode, stored()) }));
        return offered;
      }

      // Nothing was stored since that pass, so this one would come to the same: the turn ends instead of starting over.
      if (work.read <= seen) throw HarnessError.runNotPermitted('This run may not go on: nothing was stored since it last looked, and the stored rows still do not say whether a waiting call was answered. That call was not started.');

      // Work can change while waiting. Its calls, decisions AND scope must
      // come from the same locked snapshot, and bound the continuation too.
      if (work.scope?.legacy && !legacyDiagnosticEmitted) console.warn('Pending approval has no valid stored tool scope; offering the requested tools only.');
      const bounded = offered.filter(tool => work.scope?.names.includes(tool.name) === true);
      // The run's offer is bounded the same way (G-391.4): no tool a skill
      // activates later can be one this scope left out.
      toolOffer?.restrict((name) => work.scope?.names.includes(name) === true);

      // WRITE-AHEAD (G-387 round 15, option (i)): each approved call gets its
      // STARTED row, under the private in-run token, before it runs, and
      // only while it is still open on its step (checked in the thread lock
      // with the write). A superseding write from then on (a host's row,
      // another run's new message, a tool writing to its own session) treats
      // the call as answered in progress: it is never denied and the write is
      // never refused. The real result row names the step and pairs to the
      // call wherever it lands. A call whose result never lands reads
      // interrupted and never runs again. No claim, no ttl.
      const thread = live.thread();
      const { position } = work;
      const resolved: { entry: ToolResultEntry; at: number }[] = [];
      // The calls this run marked as started, by their place: their outcome is this run's to record.
      const mine = new Set<number>();
      // The calls that did not start because the step was replaced since this run began to answer it, by their place.
      const replacedSince = new Set<number>();
      // The calls nobody had answered when this run looked, by their place, with what the model reads of them.
      const unanswered = new Map<number, ToolResultEntry>();
      // The events of the calls that do not run, by their place. A listener hears of one once its outcome is stored.
      const untold = new Map<number, () => void>();
      let storedHere = new Set<number>();
      // An answer to one of them was stored since: the step is resolved again.
      let answeredSince = false;
      // What ended the run at one of the calls: thrown once the outcomes of the calls before it are recorded.
      let failure: { error: unknown } | undefined;
      // A linked CHILD, by its durable link and never by a run context (a
      // host resuming a parked child supplies none): its tools are a grant
      // from the parent, and a refusal withdraws it.
      const child = await live.isLinkedChild();
      let revoked: HarnessError | null = null;
      // The run that asked: the run that recorded the step. Only a step the
      // runtime wrote names its run (the reference's Thread::stepRunId): a run
      // id a host wrote is never a trust signal, so a host's step or a legacy
      // child's resumes as before.
      const asking = (await thread.messages()).find((entry) => entry.position === position);
      const stepEntry = asking?.harness === true ? asking : undefined;
      // Whether the step asked about what `now` has under the tool's name. Of a step the application recorded that is not
      // known. A row that names a run and does not say that the harness wrote it is taken as one without the declaration.
      const askedAbout = (name: string, now: AgentMode): boolean => {
        if (asking === undefined || ofTheApplication(asking)) return true;
        const { [ASKED_SUBAGENTS_KEY]: _claimed, ...unsaid } = asking.message;
        return wasAskedAbout(stepEntry === undefined ? unsaid : asking.message, name, this.#subagentUnder(live, now, bounded.find((tool) => tool.name === name) ?? name), {
          runId: asking.runId, before, mode: mode.name, declaredSomewhere: this.#modes.forAgent(live.agent).declaresSubagent(name),
        });
      };
      const asked = stepEntry?.runId ?? null;
      // The step's park mark, read only from a row the runtime wrote. A step
      // stamped by this build (UNSUPPLIED_AT_PARK_KEY or a mark) is never
      // legacy: its mark must match the asking run's record. A mark with no
      // stamp, or a stamp that is not the one the parking write stored, is a
      // tampered step: refused (offer_probe_required), never read as legacy.
      const stored = stepEntry?.message;
      const stepMark = stored === undefined ? null : {
        mark: typeof stored[PARK_MARK_KEY] === 'string' && stored[PARK_MARK_KEY] !== '' ? stored[PARK_MARK_KEY] as string : null,
        stamped: Object.hasOwn(stored, UNSUPPLIED_AT_PARK_KEY) || Object.hasOwn(stored, PARK_MARK_KEY),
      };
      if (stored !== undefined && Object.hasOwn(stored, PARK_MARK_KEY) && !Object.hasOwn(stored, UNSUPPLIED_AT_PARK_KEY)) {
        throw HarnessError.offerUnverifiable();
      }
      if (stored !== undefined && asked !== null && stepMark?.mark != null) {
        const parked = await live.parkRecord(asked);
        if (parked !== null && parked.mark === stepMark.mark && parked.offer !== offerDigest(stored)) throw HarnessError.offerUnverifiable();
      }
      let resolving = false;

      try {
        for (const [offset, call] of work.calls.entries()) {
          const input = { id: call.id, name: call.name, arguments: call.arguments, resultId: call.result_id };
          // The call's OWN approval, paired by position (G-392).
          const approvalId = work.approvalIds[offset];
          const at = work.indices[offset]!;
          const decision = approvalId === undefined ? undefined : work.decisions.get(approvalId);
          // A call may start only where BOTH readings of the stored rows say so.
          const approved = decision?.approved === true && approvalId !== undefined;
          const declared = bounded.find((tool) => tool.name === call.name);
          // Read for each call: a plan can be cancelled while one runs. Where that cannot be read, the call neither starts nor gets an outcome.
          const planEnded = stepEntry === undefined || decision?.approved === false ? null : await planStopped(live.planStore(), stepEntry.message);
          const otherwise = async (text: string): Promise<string> => notStartedText(await thread.messages(), work.stepIndex, mode.needsApproval(call.name), text);
          /** The call does not run: what the model and the reader of the steps are told, and what is stored. */
          const answer = (entry: ToolResultEntry, outcome: ToolCallOutcome): void => {
            steps?.toolResult(call.id, entry.result, outcome);
            resolved.push({ entry, at });
          };
          const tellOnceStored = (type: 'tool_denied' | 'tool_approval_expired', about: LlmToolCall, decidedBy: 'policy' | 'person'): void => {
            untold.set(at, () => this.#toolDecision(type, live, runId, about, declared, decidedBy));
          };
          const denied: ToolCallOutcome = { ok: false, code: 'approval_denied', refused: true };
          const unavailable: ToolCallOutcome = { ok: false, code: 'tool_not_available', refused: true };

          if (work.unclear.has(at)) {
            // Which answer is for the call cannot be told: it does not run, and a reason the person gave is what the model reads.
            tellOnceStored('tool_denied', input, 'policy');
            answer(toolResultEntry(input, work.unclear.get(at)!), denied);
          } else if (work.repeated) {
            // The step repeats a call id, so no decision can be told apart from
            // another (G-392): none of its gated calls runs, whatever was
            // decided. Marked, so the step reads settled and no later decision
            // or resume revives it, and the plan never reads it as approved.
            tellOnceStored('tool_denied', input, 'policy');
            const entry = { ...toolResultEntry(input, REPEATED_CALL_ID_RESULT), [NOT_RUN_KEY]: REPEATED_CALL_ID, ...(approvalId === undefined ? {} : { approval_id: approvalId }) };
            answer(entry, denied);
          } else if (work.unsupplied.has(at) || ((listed(mode, call.name) || !this.#tools.names().includes(call.name)) && !offered.some((tool) => tool.name === call.name) && (requested === undefined || requested.includes(call.name)))) {
            // A call whose tool no source supplied when its step parked (G-493)
            // is answered the same way, whatever was decided or registered since.
            // NOT OFFERED (G-472 E2, the reference's rule): a tool the mode lists
            // but no source supplies to this session, or the authorizer does not
            // offer. Answered once, here, whatever was decided, and never run: a
            // tool registered under that name later does not revive it. (A tool
            // the caller left out of THIS turn's names is supplied, only not
            // requested, and one the mode does not list is not of this run: an
            // approved call to either is answered below.)
            tellOnceStored('tool_denied', input, 'policy');
            answer(toolResultEntry(input, NOT_OFFERED_RESULT), unavailable);
          } else if (planEnded !== null) {
            // The plan it was asked for was cancelled or replaced: no answer starts it any more.
            tellOnceStored('tool_denied', input, 'policy');
            answer(toolResultEntry(input, planEnded), denied);
          } else if (approved && work.step.tool_approval_requests.filter((request) => request.tool_call_id === call.id).length > 1) {
            // The last guard, on the very step the calls are run from: a call two questions name never runs, whatever was found unclear.
            tellOnceStored('tool_denied', input, 'policy');
            answer(toolResultEntry(input, ASKED_MORE_THAN_ONCE), denied);
          } else if (approved && work.unbound.has(at)) {
            // Approved for ANOTHER call (round 15): its request is bound to a
            // tool and arguments this call does not have. Denied, fail-closed.
            tellOnceStored('tool_denied', input, 'policy');
            answer(toolResultEntry(input, UNBOUND_APPROVAL_RESULT), denied);
          } else if (approved && (work.unusable.has(call.id) || copiedArguments(call.arguments) === null)) {
            // Recorded without arguments, as the thread view gives such a call.
            answer(toolResultEntry({ ...input, arguments: {} }, await otherwise(notAnObject(call.name))), { ok: false, code: 'tool_failed', refused: false });
          } else if (approved && (work.ambiguous.has(call.id) || approvalExpires(work.step as unknown as JsonObject, call))) {
            // Stored by 0.11.1 or earlier, which wrote no marker; 0.11.0 stored
            // a bare number or boolean as no arguments. Not run, and recorded
            // without arguments. Or the stored step does not show that the call
            // is the application's to run. The model is told to call again, and
            // a new call is a new approval for the person.
            const shown = work.ambiguous.has(call.id) ? { ...input, arguments: {} } : input;
            const entry = toolResultEntry(shown, await otherwise(expiredApproval(call.name)));
            tellOnceStored('tool_approval_expired', shown, 'policy');
            answer(entry, denied);
          } else if (approved && work.refusedAlso.has(at)) {
            // The other reading of the rows has no yes for this call: it does not run.
            const no = work.refusedAlso.get(at)!;
            tellOnceStored('tool_denied', input, no === null ? 'policy' : 'person');
            answer(toolResultEntry(input, no === null ? NOT_OPEN_RESULT : no.reason || DENIED_RESULT), denied);
          } else if (approved && revoked !== null) {
            // The child's run ends at the refused call: no later
            // approved call of the step runs, now or on a later resume, and each
            // is answered so none stays open to be resumed. A call the person
            // denied keeps that denial, and its one event, as the person's:
            // only a call that would otherwise run is answered here.
            tellOnceStored('tool_denied', input, 'policy');
            answer(toolResultEntry(input, CHILD_RUN_REVOKED_RESULT), REFUSED_CALL);
          } else if (approved && await this.#stoppedByPerson(live, runId, approvalId)) {
            // G-285: an approved call is still a call, and a cancel that landed
            // since the turn began refuses it before it starts. Not run.
            answer(toolResultEntry(input, CANCELLED_TOOL_RESULT), REFUSED_CALL);
          } else if (approved) {
            // G-410: started only while the call is still open, read again now:
            // no result, no started row, its approval still standing and its step
            // not replaced.
            const open = this.#stillOpen(await thread.read(), work.stepIndex, at, approvalId);
            // The run was stopped by its host, or its time is over: this call and those after it keep waiting, their
            // approvals stored, for a run that may go on.
            // So does a cancel on the ledger of the run's context: it stops this run only.
            left.open = open && (await run.ledger.cancelRequested() || run.ledger.stopped(run.budget));
            if (left.open) break;
            // An approval whose run cannot be accounted for never runs: the
            // harness marked its step, and the run's record is lost, trimmed or
            // edited. It is answered, with no tool_denied (the reference's). A
            // run that took the step up and failed, or was stopped by its host,
            // before the call started takes nothing from the person's yes.
            if (open && asked !== null && stepMark !== null && asked !== runId && !resolving && await live.approvalsUnaccounted(asked, stepMark)) {
              answer(toolResultEntry(input, UNACCOUNTED_APPROVAL_RESULT), denied);
              continue;
            }
            // The yes was given for another declaration of the subagent, or for another tool of this name.
            if (open && !askedAbout(call.name, mode)) {
              tellOnceStored('tool_denied', input, 'policy');
              answer(toolResultEntry(input, NOT_OFFERED_RESULT), unavailable);
              continue;
            }
            // The policies are asked first, outside the thread's lock, and only about a call that could start: where one
            // throws, the approval stands and no start is recorded. The person's yes stands under a new mode too, but the
            // tool has to be one of it.
            const ready = !open ? null : await this.#allowedNow(live, runId, mode, bounded, call.name) === 'gone' ? 'gone' : await this.#admitted(live, runId, mode, bounded, input, true);
            if (ready === 'not authorized') {
              tellOnceStored('tool_denied', input, 'policy');
              answer(toolResultEntry(input, notAuthorized(call.name)), REFUSED_CALL);
              // In a linked child the refusal withdraws the parent's grant: the run ends with it.
              if (child) revoked = HarnessError.callNotAuthorized(call.name);
              continue;
            }
            if (ready === 'ask' || ready === 'gone') {
              answer(toolResultEntry(input, notAvailable(call.name)), unavailable);
              continue;
            }
            // Renewed before an approved call starts (its started row included).
            await this.#leases.get(runId)?.();
            if (ready !== null && asked !== null && asked !== runId && !resolving) {
              // This run takes the step's approvals up, durably, before it
              // runs one of them: a run that lost its lease runs none.
              await live.rememberResolving(runId, asked);
              resolving = true;
            }
            const start = ready === null ? 'closed' : await this.#start(live, runId, run, mode, bounded, work, at, input, approvalId, stepEntry?.message ?? null, (now) => askedAbout(call.name, now));
            if (start === 'stopped') { left.open = true; break; }
            if (start === 'cancelled') { answer(toolResultEntry(input, CANCELLED_TOOL_RESULT), REFUSED_CALL); continue; }
            if (start === 'gone') { answer(toolResultEntry(input, notAvailable(call.name)), unavailable); continue; }
            if (start === PLAN_CANCELLED || start === PLAN_GONE) {
              tellOnceStored('tool_denied', input, 'policy');
              answer(toolResultEntry(input, start), denied);
              continue;
            }
            if (start === 'closed') {
              const messages = await thread.read();
              // A no given since the first look is why: the model reads the person's reason, as for any other no. A no
              // written straight into the thread, without a reason, says that it came before the start.
              const no = this.#deniedSince(messages, work.stepIndex, at, approvalId);
              if (no !== undefined) {
                work.decisions.set(approvalId, no.entry);
                tellOnceStored('tool_denied', input, 'person');
              }
              // A result the application stored since is the call's outcome. A call another worker has started since may
              // have run, and one it answered without a start did not: that worker records the outcome, nothing is
              // recorded here.
              const result = applicationResult(messages, work.stepIndex, at);
              const elsewhere = startedCalls(messages, work.stepIndex).has(at) ? INTERRUPTED_RESULT : storedResult(messages, work.stepIndex, at);
              const replaced = result === undefined && elsewhere === undefined && no === undefined && supersededAt(messages, work.stepIndex) !== -1;
              if (replaced) replacedSince.add(at);
              const why = replaced ? replacedText(messages, work.stepIndex) : NOT_OPEN_RESULT;
              const read = result ?? elsewhere ?? (no === undefined ? refusedCalls(messages, work.stepIndex).get(at)?.read ?? why
                : no.entry.reason || (no.own ? DENIED_RESULT : START_DENIED_RESULT));
              answer(toolResultEntry(input, read), result === undefined ? denied : { ok: true });
              continue;
            }
            mine.add(at);
            const go = ready as Ready;
            if (go.args !== null) startedTools.push({ name: call.name, id: idText(call.id) });
            this.#toolDecision('tool_approved', live, runId, input, declared, 'person');
            called.push(call.name);
            run.ledger.recordCall();
            const enclosing = this.#enclosing.get(runId);
            if (enclosing !== undefined) enclosing.approved += 1;
            let invoked: Invoked;
            try {
              // A subagent it starts works for the plan steps this call was asked for.
              const current = activeTurns.getStore();
              const runs = (): Promise<Invoked> => this.#runApproved(go, input, child, toolOffer);
              invoked = await (current === undefined ? runs() : activeTurns.run({ ...current, planSteps: planStepsIn(stepEntry?.message[ASKED_FOR_PLAN_KEY]) }, runs));
            } finally {
              if (enclosing !== undefined) enclosing.approved -= 1;
            }
            answer(invoked.entry, invoked.outcome);
            if (invoked.revoked !== undefined) revoked = invoked.revoked;
          } else {
            // Denied, or never answered: either way not approved, and refused.
            tellOnceStored('tool_denied', input, 'person');
            const entry = toolResultEntry(input, decision === undefined ? await otherwise('No approval response provided') : (decision.reason || DENIED_RESULT));
            // Told once it is recorded: an answer can still arrive until then.
            if (decision !== undefined) answer(entry, denied);
            else {
              unanswered.set(at, entry);
              resolved.push({ entry, at });
            }
          }
        }
      } catch (error) {
        failure = { error };
      }

      // ONE row with the step's results, read once more where nothing can be
      // stored in between. A result the application stored for a call stands:
      // no outcome is recorded beside it. A call another worker started or
      // answered is that worker's to record. The outcome of a call started here
      // is recorded also when another worker recorded meanwhile that it did not
      // run: the later result is the one that is read.
      await recordingInRun(runId, () => thread.record([toolResultRow([])], runId, {
        build: (rows, storedNow) => {
          const messages = storedNow();
          // A yes or a no stored since for a call nobody had answered is not lost: nothing is recorded for the call here.
          // Read by the rule the decisions were read by, or an answer that decides nothing here would open the call again each time.
          const given = new Set(answersThatCount(messages, work.stepIndex, work.asksFirst).map(({ approval_id }) => approval_id));
          const reopened = new Set([...unanswered.keys()].filter((at) => {
            const question = work.approvalIds[work.indices.indexOf(at)];
            return question !== undefined && given.has(question);
          }));
          for (const at of reopened) unanswered.delete(at);
          answeredSince = reopened.size > 0;
          const application = applicationResults(messages, work.stepIndex, true);
          const answered = resultOwners(messages).get(work.stepIndex);
          const started = startedCalls(messages, work.stepIndex);
          const open = resolved.filter(({ at }) => !reopened.has(at) && (mine.has(at) ? !application.has(at) : answered?.has(at) !== true && !started.has(at)));
          const fresh = open.filter(({ at }) => !replacedSince.has(at));
          // Stored as every other answer to a replaced step is; nothing where the call may have run before.
          const late = replacedText(messages, work.stepIndex) === INTERRUPTED_RESULT ? [] : open.filter(({ at }) => replacedSince.has(at));
          storedHere = new Set([...fresh, ...late].map(({ at }) => at));
          // The paused step's UNGATED calls with no outcome (round 17, the
          // reference's rule): nothing here ran them, and a host may run its
          // own: each is answered interrupted, so the next request answers
          // every call.
          const index = indexAt(rows, position);
          // Nothing is stored for one of an application's step, which may have run, nor for one with a result of its own.
          const shown = shownAResult(messages, work.stepIndex);
          const ungated = failure !== undefined || pausedStepIndex(rows) !== index || ofTheApplication(messages[work.stepIndex]) ? [] : unansweredUngatedCalls(rows, (name) => mode.needsApproval(name)).filter((at) => answered?.has(at) !== true && !shown.has(at)).map((at) => interruptedEntry(stepCalls(rows[index])[at]!));
          // Nor is an earlier result repeated after a newer one for the same call.
          const newer = new Set(messages.slice(work.read).flatMap(({ message }) => threadView([message]))
            .flatMap((row) => (row.type === 'tool_result' ? (row as ToolResultRow).tool_results : [])).map(({ tool_call_id }) => tool_call_id));
          const earlier = work.results.filter(({ tool_call_id }) => !newer.has(tool_call_id));
          // The decisions as they STAND now (round 16), never a copy read before a revocation landed.
          const standing = turnDecisions(rows);
          const decisions = [...work.decisions].map(([id, entry]) => standing.get(id) ?? entry);
          return [
            ...(late.length === 0 ? [] : [{ ...toolResultRow(late.map(({ entry }) => entry)), [REPLACED_STEP_KEY]: { position } } as JsonObject]),
            ...(fresh.length + ungated.length === 0 ? [] : [answeringStep(toolResultRow([...earlier, ...fresh.map(({ entry }) => entry), ...ungated], decisions), position)]),
          ];
        },
        // What ended the run at a call is the error to report, also when the outcomes before it cannot be stored.
      })).catch((error: unknown) => { throw failure === undefined ? error : failure.error; });
      for (const [at, tell] of untold) if (storedHere.has(at)) tell();
      for (const { tool_call_id, result } of unanswered.values()) steps?.toolResult(tool_call_id, result, { ok: false, code: 'approval_denied', refused: true });
      if (failure !== undefined) throw failure.error;
      // Thrown only once the step's outcomes are recorded: the calls
      // that ran keep their results, and nothing is left open. The run fails
      // here, before any further provider request.
      if (revoked !== null) throw revoked;
      // Read, bounded and run like any other: the mode, the limits and a cancel are looked at again. It ends, because
      // every further pass needs a row that was not there before.
      if (answeredSince) return await resolve(live, work.read);
      return bounded;
    };

    if (alreadyLocked) return await resolve(session);

    return await this.#holding(session, resolve);
  }

  /**
   * Record the STARTED row for the call at `at` of the step at `position`
   * (round 15), only while everything that lets it start still holds, all of
   * it read in the thread lock with the write: both readings of the stored
   * rows have the call open and its approval STANDING (a denial recorded by any
   * channel before this row revoked it, round 16), the session's mode has the
   * tool the question was about, and the run was not stopped. A person's Stop is asked last: on this
   * run, on the run that asked, and on one that began to carry the answers
   * out; then the plan the step that asked (`asking`) worked for. Anything else
   * writes nothing, and the call does not run.
   */
  async #start(session: Session, runId: string, run: RunContext, mode: AgentMode, offered: readonly HarnessTool[], work: { position: number; stepIndex: number }, at: number, call: LlmToolCall, approvalId: string, asking: JsonObject | null, askedAbout: (now: AgentMode) => boolean): Promise<'started' | 'closed' | 'gone' | 'cancelled' | 'stopped' | PlanStop> {
    const { position, stepIndex } = work;
    let why: 'started' | 'closed' | 'gone' | 'cancelled' | 'stopped' | PlanStop = 'closed';
    const store = () => recordingInRun(runId, () => session.thread().record([toolResultRow([])], runId, {
      build: async (rows, stored) => {
        why = 'closed';
        if (!this.#stillOpen(stored(), stepIndex, at, approvalId)) return [];
        if (answeredCalls(rows, indexAt(rows, position))[at] !== false || turnDecisions(rows).get(approvalId)?.approved !== true) return [];
        // The mode can have been switched while the policies were asked.
        const now = await this.#inModeNow(session, mode, offered, call.name, rows);
        why = now === null || !askedAbout(now.current) ? 'gone'
          : await run.ledger.cancelRequested() || run.ledger.stopped(run.budget) ? 'stopped' : 'started';
        // Asked last: a person's Stop that landed since, on this run or on what the approval was asked for.
        if (why !== 'gone' && await this.#stoppedByPerson(session, runId, approvalId)) why = 'cancelled';
        // And the plan the approval was asked for, which can have been cancelled or replaced.
        if (why === 'started' && asking !== null) why = await planStopped(session.planStore(), asking) ?? why;
        return why === 'started' ? [startedRow(call, approvalId, position)] : [];
      },
    }));
    // Under the lock every write of such a plan takes, so that a plan is not cancelled between the look at it and this row.
    // The order is always plan, thread, lease: nothing that holds a thread's lock or a lease's takes a plan's. It is held
    // long enough for the waits on the locks inside it.
    const plans = [...new Set(planStepsIn(asking?.[ASKED_FOR_PLAN_KEY]).map((step) => planKey(step.session)))].sort();
    await plans.reduceRight<() => Promise<unknown>>((inner, key) => () => session.planStore().withLock(key, inner, 30, 5), store)();
    return why;
  }

  /** Whether a person's Stop keeps the call of this approval from starting. A cancel on the ledger of a run context is not one. */
  async #stoppedByPerson(session: Session, runId: string, approvalId: string): Promise<boolean> {
    return await session.cancelRequestedFor(runId) || await session.approvalCancelled(approvalId);
  }

  /**
   * End the open calls of the paused step that a person's Stop kept from
   * starting, before the turn reads the conversation: the model reads
   * CANCELLED_RESULT for them, once. Left to the outcomes that say so: a call
   * whose start is stored or that may have run, and one a person refused.
   */
  async #endCancelledCalls(session: Session, mode: AgentMode, runId: string): Promise<void> {
    const work = await this.#unresolved(session, mode);
    if (work === null) return;
    const ended: { at: number; approvalId: string; entry: ToolResultEntry }[] = [];
    for (const [offset, call] of work.calls.entries()) {
      const at = work.indices[offset]!;
      const approvalId = work.approvalIds[offset];
      if (approvalId === undefined || work.unclear.has(at) || work.decisions.get(approvalId)?.approved === false || work.refusedAlso.get(at)?.approved === false) continue;
      if (!(await session.approvalCancelled(approvalId))) continue;
      const usable = !work.unusable.has(call.id) && copiedArguments(call.arguments) !== null;
      ended.push({ at, approvalId, entry: toolResultEntry({ id: call.id, name: call.name, arguments: usable ? call.arguments : {}, resultId: call.result_id }, CANCELLED_TOOL_RESULT) });
    }
    if (ended.length === 0) return;
    await recordingInRun(runId, () => session.thread().record([toolResultRow([])], runId, {
      build: (_rows, stored) => this.#endingRows(stored(), work, ended).rows,
    }));
  }

  /** The row that ends those of `ended` that are still open on the rows as they are, and which those are. */
  #endingRows<T extends { at: number; approvalId: string; entry: ToolResultEntry }>(messages: readonly ThreadMessage[], work: { position: number; stepIndex: number }, ended: readonly T[]): { rows: JsonObject[]; open: T[] } {
    if (supersededAt(messages, work.stepIndex) !== -1) return { rows: [], open: [] };
    const closed = new Set([...resultOwners(messages).get(work.stepIndex) ?? [], ...startedCalls(messages, work.stepIndex)]);
    const open = ended.filter(({ at, approvalId }) => !closed.has(at) && this.#deniedSince(messages, work.stepIndex, at, approvalId) === undefined);
    return { rows: open.length === 0 ? [] : [answeringStep(toolResultRow(open.map(({ entry }) => entry)), work.position)], open };
  }

  /**
   * Store what the waiting calls of the newest step read, when the plan they
   * were asked for was cancelled: they never start. A call that started, or that a
   * person refused, keeps what is true of it. Where this cannot be stored, the
   * next turn does it before it reads the conversation.
   *
   * @internal Called when a host cancels a plan.
   */
  async endCallsOfStoppedPlan(session: Session): Promise<void> {
    await inOwnTurnScope(async () => {
      const work = await this.#unresolved(session, await this.modeOf(session));
      if (work === null || work.repeated) return;
      const thread = session.thread();
      const asking = (await thread.messages()).find((entry) => entry.position === work.position);
      const said = asking?.harness === true ? await planStopped(session.planStore(), asking.message) : null;
      if (said === null) return;
      const ended: { at: number; approvalId: string; entry: ToolResultEntry; call: LlmToolCall }[] = [];
      for (const [offset, stored] of work.calls.entries()) {
        const at = work.indices[offset]!;
        const approvalId = work.approvalIds[offset];
        if (approvalId === undefined || work.unclear.has(at) || work.decisions.get(approvalId)?.approved === false || work.refusedAlso.get(at)?.approved === false) continue;
        const usable = !work.unusable.has(stored.id) && copiedArguments(stored.arguments) !== null;
        const call = { id: stored.id, name: stored.name, arguments: usable ? stored.arguments : {}, resultId: stored.result_id };
        ended.push({ at, approvalId, call, entry: toolResultEntry(call, said) });
      }
      if (ended.length === 0) return;
      const run = (await session.run())?.id ?? null;
      let told: typeof ended = [];
      await thread.record([toolResultRow([])], run, {
        origin: HARNESS_RECORDING,
        build: (_rows, stored) => {
          const { rows, open } = this.#endingRows(stored(), work, ended);
          told = open;
          return rows;
        },
      });
      for (const { call } of told) this.#toolDecision('tool_denied', session, run ?? '', call, undefined, 'policy');
    });
  }

  /**
   * The plan steps the turn that begins works for: the one `advance()` claimed
   * for it, those its paused questions were asked for when it brings no new
   * message, and those of the turn that starts this subagent. A turn on a
   * subagent that the runner did not start works for the steps the subagent was
   * started for while their plan is live. An ordinary turn works for none, and so
   * does one that begins after the plan was cancelled: what it asks is asked with
   * that known.
   */
  async #planStepsFor(session: Session, prompt: string, runner: StartMark | null, child: boolean): Promise<readonly PlanStepRef[]> {
    const steps = takeClaimedStep(session.key());
    if (runner !== null) return runner.planSteps;
    const store = session.planStore();
    if (prompt === '') steps.push(...await standingSteps(store, resumedSteps(await session.thread().readerRows())));
    if (child) steps.push(...await liveSteps(store, await session.childPlanSteps()));
    const named = (step: PlanStepRef): string => JSON.stringify([step.session, step.plan, step.step]);
    return steps.filter((step, at) => steps.findIndex((other) => named(other) === named(step)) === at);
  }

  /**
   * Answer, once, every earlier step a thread written by an older harness
   * left superseded with a gated call unanswered (`replacedStepCalls`): one
   * replaced-step row each, in the 0.11.x shape, with the reason of a person who
   * refused the call. Read again under the lock of the write, so two turns
   * never answer one step twice.
   */
  async #answerReplacedSteps(session: Session, mode: AgentMode, runId: string): Promise<void> {
    const answers = (messages: readonly ThreadMessage[]): JsonObject[] => replacedStepCalls(messages, (name) => mode.needsApproval(name)).map(({ position, calls, texts }) => ({
      ...toolResultRow(calls.map((call, nth) => toolResultEntry(
        {
          id: typeof call.id === 'string' ? call.id : '',
          name: typeof call.name === 'string' ? call.name : '',
          // Parsed, as every result records its call's arguments.
          arguments: usableArguments(call.arguments) ?? {},
          resultId: typeof call.result_id === 'string' ? call.result_id : null,
        },
        texts[nth]!,
      ))),
      [REPLACED_STEP_KEY]: { position },
    }) as JsonObject);
    if (answers(await session.thread().read()).length === 0) return;
    await recordingInRun(runId, () => session.thread().record([toolResultRow([])], runId, { build: (_rows, stored) => answers(stored()) }));
  }

  /**
   * The gated calls of the last tool-calling turn that have no result yet, with
   * what is needed to answer them, or null when there are none.
   *
   * TWO READINGS (`stored-outcomes.ts` and `thread-rows.ts`). The first says
   * which calls are open, what a person answered and what the model reads. The
   * second is asked about each of them too: a call for which it has no standing
   * yes is in `refusedAlso`, and does not run.
   */
  async #unresolved(session: Session, mode: AgentMode): Promise<{
    /** The step as the replay view holds it: every check of an approval reads this one, and the calls run from it. */
    step: AssistantRow;
    calls: AssistantRow['tool_calls'];
    /** Every result recorded after the step, as the replay view holds them (each occurrence). */
    results: ToolResultEntry[];
    decisions: Map<string, ApprovalDecisionEntry>;
    /** The approval ids this step was the first to ask under: a yes to any other is not for one of its calls. */
    asksFirst: ReadonlySet<string>;
    /** Each call's own approval id, by position in `calls` (G-392). */
    approvalIds: (string | undefined)[];
    /** The step repeats a tool call id: none of its gated calls may run (G-392). */
    repeated: boolean;
    /** What the model reads of each call of which it is not clear which question asks about it, by its step position. */
    unclear: Map<number, string>;
    /** The calls the second reading has no yes for, by their place: its no, or null where the call is not open there. */
    refusedAlso: Map<number, ApprovalDecisionEntry | null>;
    /** How many rows the thread held when it was read. */
    read: number;
    scope: ReturnType<typeof approvalToolScope>;
    unusable: Set<string>;
    ambiguous: Set<string>;
    /** The step's place among the rows, and its thread position: its started rows and its result row name it (round 15). */
    stepIndex: number;
    position: number;
    /** Each call's index among the step's calls, by position in `calls`. */
    indices: number[];
    /** Indices (among the step's calls) of calls whose approval is bound to another call (round 15). */
    unbound: Set<number>;
    /** Indices (among the step's calls) of calls whose tool no source supplied when the step parked (G-493). */
    unsupplied: Set<number>;
  } | null> {
    const messages = await session.thread().read();
    // ONE step selection (G-408): the newest stored row that is a tool-call
    // step by the one rule, and the same step in the replay view.
    let stored = messages.length - 1;
    while (stored >= 0 && !isToolStep(messages[stored]!.message)) stored -= 1;
    if (stored === -1) return null;
    // A superseded step is never resolved here: it is answered as replaced
    // (G-397), and nothing of it runs.
    if (supersededAt(messages, stored) !== -1) return null;
    const view = stepAt(messages, stored);
    if (view === undefined) return null;
    const assistant = view as unknown as AssistantRow;
    const { position } = messages[stored]!;
    // EVERY result and decision recorded after the step, not only the first
    // run of result rows: a row of another kind between them (a note, a
    // system row) must not hide a result and let its call run again
    // (G-397, G-399). A later entry for an id replaces an earlier one.
    // What the run repeats beside the outcomes it stores, each as the replay view holds it, never folded by call id alone (G-402).
    const results = threadView(repeatableRows(messages, stored)).flatMap((row) => (row.type === 'tool_result' ? (row as ToolResultRow).tool_results : []));
    // An approval belongs to the step that first asked for it: a later row
    // repeating its id (a copy a host recorded) asks for nothing, so one
    // decision never decides a call of another step (G-408).
    const before = askedEarlier(messages, stored);
    const own = assistant.tool_approval_requests.filter((request) => !before.has(request.approval_id));
    const byCall = new Map(own.map((request) => [request.tool_call_id, request.approval_id]));
    // A yes to any other question is not kept: it would be repeated beside the outcomes, behind the step that asks it.
    const asksFirst = new Set(own.map(({ approval_id }) => approval_id));

    // Read before any decision is used: a map keyed by a repeated call id
    // would hand one approval to every call carrying it (G-392).
    const repeated = repeatsCallIds(assistant.tool_calls as unknown as JsonObject[], questionsApart(assistant.tool_approval_requests as unknown as JsonObject[]));

    // A DENIAL is final (G-401), as when it was written: any denial recorded
    // for an approval decides it, from a racing writer or a row recorded before
    // the rule too. Read row by row, as stored: the replay view folds rows.
    const decisions = new Map<string, ApprovalDecisionEntry>();
    for (const entry of answersThatCount(messages, stored, asksFirst)) decisions.set(entry.approval_id, standingDecision(decisions.get(entry.approval_id), entry));
    // A started call keeps the decision it started under: a decision written
    // after it started (straight into the thread) is not recorded beside its
    // outcome (G-411).
    for (const [approvalId, entry] of startedDecisions(messages, stored)) if (decisions.has(approvalId)) decisions.set(approvalId, entry);
    // Which of its calls already has an outcome: each result belongs to one
    // call, matched by id and the arguments it records, in the segment it sits
    // in or an earlier step's, never by id alone (G-392, G-397).
    const done = resultOwners(messages).get(stored) ?? new Set<number>();
    // A call a started row names with no result may have run, and is never
    // run again (G-410). It is not answered here: nothing is stored for it,
    // so a result that lands later (the call still running in another
    // worker) is its one outcome. The request the model is sent answers it
    // as interrupted until then (G-414, requestView).
    const started = startedCalls(messages, stored);
    // The calls of which it is not clear which question asks about them, and those an earlier version may have
    // started: none runs. Where one may have run, nothing is stored for it, as for a started call.
    const unclear = unclearTexts(messages, stored, view);
    const unstored = unstoredTexts(messages, stored, view);
    // A call that needed nobody when its step was recorded may have run: a mode switched since does not make it one that waits.
    const asks = (name: string, at: number): boolean => mode.needsApproval(name) && !neededNobody(messages, stored, view, at);

    // THE SECOND READING, of the same step: the rows as the runtime's own
    // marks have them. Each call is paired with its OWN request by position,
    // never by a map keyed by call id (G-392), and a request pairs only with a
    // call that has no result of its own.
    const rows = await session.thread().readerRows();
    const paused = pausedStepIndex(rows);
    const same = paused !== null && isToolStep(rows[paused]) && positionAt(rows, paused) === position ? paused : null;
    const answeredAt = same === null ? [] : stepResultsByPosition(rows, same);
    const asked = same === null ? null : askedBefore(rows, same);
    const pairing = same === null ? { repeated: false, approvalIds: [] as (string | undefined)[] }
      : pairStepApprovals(assistant.tool_calls, assistant.tool_approval_requests.filter((request) => !asked!.has(request.approval_id)), (_call, place) => !answeredAt[place]);
    const settled = same !== null && pairing.repeated && repeatedStepSettled(rows, same);
    const standing = turnDecisions(rows);
    // Where calls share an id, only the pairing by position tells their questions apart.
    const approvalOf = (id: string, at: number): string | undefined => (repeated ? pairing.approvalIds[at] : undefined) ?? byCall.get(id) ?? pairing.approvalIds[at];

    const open = assistant.tool_calls.map((call, at) => ({ call, at })).filter(({ call, at }) => !done.has(at) && !started.has(at) && !unstored.has(at) && !settled && (repeated
      ? asks(call.name, at)
      : byCall.has(call.id) || unclear.has(at) || asks(call.name, at)));
    if (open.length === 0) return null;
    const calls = open.map(({ call }) => call);
    const indices = open.map(({ at }) => at);
    const approvalIds = open.map(({ call, at }) => approvalOf(call.id, at));
    const refusedAlso = new Map<number, ApprovalDecisionEntry | null>();
    for (const { call, at } of open) {
      const approvalId = approvalOf(call.id, at);
      if (approvalId === undefined) continue;
      const decision = standing.get(approvalId);
      if (same === null || answeredAt[at] !== false || pairing.approvalIds[at] !== approvalId || decision === undefined) refusedAlso.set(at, null);
      else if (!decision.approved) refusedAlso.set(at, decision);
    }
    // Each approval's request as STORED (the view keeps only known keys): its
    // binding to the call it was asked for (round 15).
    const storedRequests = new Map((same === null ? [] : ownRequests(rows, same)).map((request) => [request.approval_id as string, request]));
    const storedCalls = stepCalls(rows[same ?? -1]);
    // A call its approval was not asked for (another tool or other
    // arguments under the request's call id) is never run on it.
    const unbound = new Set(open.filter(({ call, at }) => {
      const approvalId = approvalOf(call.id, at);
      return approvalId !== undefined && storedCalls[at] !== undefined && storedRequests.has(approvalId) && !bindsCall(storedRequests.get(approvalId), storedCalls[at]!);
    }).map(({ at }) => at));
    const unsupplied = unsuppliedAtPark(rows[same ?? -1]);
    // A result recorded for a refused call is not repeated beside the refusal.
    const others = repeated ? results : results.filter(({ tool_call_id }) => !calls.some(({ id }) => id === tool_call_id));

    return {
      step: assistant, calls, results: others, decisions, asksFirst, approvalIds, repeated: repeated || pairing.repeated, unclear, refusedAlso, read: messages.length,
      scope: approvalToolScope(rows), unusable: new Set([...storedArgumentsRefused([messages[stored]!.message]), ...unusableStoredCalls(rows)]), ambiguous: ambiguousCalls(assistant),
      stepIndex: stored, position, indices, unbound,
      // By identity, never by position: the view drops a host's copied calls (G-493).
      unsupplied: new Set(open.filter(({ call, at }) => unsupplied(call.id, approvalOf(call.id, at))).map(({ at }) => at)),
    };
  }

  /**
   * Whether the call at `at` of the step at `stepIndex` is still open in the
   * thread as it is now (G-410): no result of its own, no started row, its step
   * not replaced, still clear which question asks about it, and its approval's
   * decision still an approval.
   */
  #stillOpen(messages: readonly ThreadMessage[], stepIndex: number, at: number, approvalId: string): boolean {
    if (supersededAt(messages, stepIndex) !== -1) return false;
    if (resultOwners(messages).get(stepIndex)?.has(at) === true || startedCalls(messages, stepIndex).has(at)) return false;
    const step = stepAt(messages, stepIndex);
    if (step === undefined || unclearTexts(messages, stepIndex, step).has(at)) return false;
    let approved = false;
    let seen = false;
    for (const row of withOwnYeses(messages).slice(stepIndex + 1).flatMap((entry) => threadView([entry.message]))) {
      if (row.type !== 'tool_result') continue;
      // The decision that stands (G-401): a denial is final.
      for (const entry of (row as ToolResultRow).tool_approval_responses) {
        if (entry.approval_id !== approvalId) continue;
        approved = seen ? approved && entry.approved : entry.approved;
        seen = true;
      }
    }
    return approved;
  }

  /** The first no recorded for the approval of a call that has neither started nor a result, and whether the harness recorded it. */
  #deniedSince(messages: readonly ThreadMessage[], stepIndex: number, at: number, approvalId: string): { entry: ApprovalDecisionEntry; own: boolean } | undefined {
    if (resultOwners(messages).get(stepIndex)?.has(at) === true || startedCalls(messages, stepIndex).has(at)) return undefined;
    return messages.slice(stepIndex + 1).flatMap(({ message, harness }) => threadView([message])
      .flatMap((row) => (row.type === 'tool_result' ? (row as ToolResultRow).tool_approval_responses : []).map((entry) => ({ entry, own: harness === true }))))
      .find(({ entry }) => entry.approval_id === approvalId && !entry.approved);
  }

  /**
   * Run a call a person approved, or record why it could not run.
   *
   * Recorded rather than thrown: its start is stored, so a refusal that only
   * shows when the tool runs is the call's one result.
   *
   * In a linked CHILD (`child`) a refusal also ends the run: the
   * refusal is recorded the same way, and handed back as `revoked` for the
   * caller to throw once the step's outcomes are written. The parent granted
   * the child its tools; the refusal withdraws that grant, and is not a
   * per-call decision the child's model may route around. A top-level run is
   * unchanged.
   */
  async #runApproved(ready: Ready, call: LlmToolCall, child: boolean, toolOffer?: ToolOffer): Promise<Invoked> {
    try {
      return await this.#invoke(ready, call, toolOffer);
    } catch (error) {
      if (error instanceof HarnessError && error.code === 'call_not_authorized') {
        const entry = toolResultEntry(call, notAuthorized(call.name));
        return child ? { entry, outcome: REFUSED_CALL, revoked: error } : { entry, outcome: REFUSED_CALL };
      }

      throw error;
    }
  }

  async #invoke({ tool, args }: Ready, call: LlmToolCall, toolOffer?: ToolOffer): Promise<Invoked> {
    if (args === null) {
      return { entry: toolResultEntry(call, notAnObject(call.name)), outcome: { ok: false, code: 'tool_failed', refused: false } };
    }

    // Renewed before every tool call (round 18): a run that lost its lease
    // runs no further tool.
    const active = activeTurns.getStore();
    if (active !== undefined) await this.#leases.get(active.runId)?.();

    // Each call gets its own refusal cell: a gate inside the tool (a subagent
    // the tree would not run, a refused task completion) says so there, and
    // nothing another call, run or session does can reach it.
    // While it runs, a successful skill_read inside it is this run's (G-391.4).
    const skillRead = toolOffer === undefined ? null : (skill: string): void => { toolOffer.read(skill); };
    const settled = await settleWithRefusalScope(async () => await inRunTool(skillRead, async () => await tool.handle(args)));

    if (settled.ok) {
      const result = writtenResult(settled.value);

      // The tool ran: its call has a result whatever it handed back.
      return {
        entry: toolResultEntry(call, result ?? UNWRITABLE_RESULT),
        outcome: settled.refused ? REFUSED_CALL : settled.failed || result === undefined ? { ok: false, code: 'tool_failed', refused: false } : { ok: true },
      };
    }

    const error = settled.error;

    // A failed tool is a RESULT, not a crashed run: the model can often
    // recover, and losing the whole turn to one bad call is worse. A refused
    // call is different and is left to propagate — see `authorizedTool`. Only
    // a call refused before its handler started is one: a handler that raised
    // the same error may have done work, and its call failed.
    if (refusedBeforeStart(error, tool, settled.started)) throw error;
    // A subagent start refused because this run lost its lease ends the run
    // with that error, and with the child's own failure as its cause. Any
    // other tool's refusal (a plan tool's included) is the call's result.
    if (HarnessError.endsCallingRun(error)) throw error;

    return {
      entry: toolResultEntry(call, `The tool failed: ${toolFailureText(error)}`),
      outcome: settled.refused ? REFUSED_CALL : { ok: false, code: 'tool_failed', refused: false },
    };
  }

  /**
   * Refuse a document the caller cannot use, naming which of the two it is.
   *
   * Text holding no document at all and a document with the wrong shape are
   * separate codes because the next move differs: the first is a prompting or
   * budget problem, the second a schema one.
   */
  #assertDocument(schema: Readonly<JsonObject>, response: LlmResponse): void {
    if (response.structured === undefined || response.structured === null) {
      throw HarnessError.structuredUnreadable(response.text);
    }

    const problems = schemaProblems(schema as JsonObject, response.structured, schemaName(schema));

    if (problems.length > 0) {
      throw HarnessError.structuredSchemaViolation(response.text, problems);
    }
  }

  async #finish(
    session: Session,
    runId: string,
    called: readonly string[],
    finishReason: string,
    text: string,
    run: RunContext,
    stoppedBecause: string | null,
    /** False when `stoppedBecause` is not a budget stop (DECISION 8: replaced / parked_elsewhere). */
    budgetStop = true,
  ): Promise<AgentResponse> {
    await session.completeRun(runId, finishReason, called);
    // G-285: a cancel set before the run's end (its last step included)
    // turned it cancelled, under the cancel lock: the caller's catch
    // announces run.cancelled instead of run.finished. Its answer is kept.
    if (await session.runWasCancelled(runId)) throw HarnessError.runCancelled();
    // Released BEFORE the event, as on the failure path (round 13): settling
    // never throws (each settle reports its own failure by class name).
    try {
      await this.#releases.get(runId)?.();
    } catch {
      // The hold stays and only over-charges until it expires.
    }
    const stop = stoppedBecause === null || !budgetStop ? null : run.ledger.stopCode(run.budget);
    // Injected messages the turn ended before delivering (G-391.4): still in
    // the inbox, and the next turn opens with them.
    const carried = (await session.pendingInjections()).length;
    this.#events?.emit({
      type: 'run.finished',
      runId,
      sessionKey: session.key(),
      finishReason,
      toolCalls: called,
      steps: run.ledger.steps,
      costUsd: run.ledger.unmeteredRuns > 0 ? null : run.ledger.costUsd,
      at: new Date().toISOString(),
      injectionsCarried: carried,
      ...(session.agent === null ? {} : { harnessAgent: session.agent }),
    });

    const response: AgentResponse = {
      runId,
      text,
      steps: run.ledger.steps,
      toolCalls: called,
      finishReason,
      pendingApprovals: [],
      stoppedBecause,
      injectionsCarried: carried,
      decidedAwaitingResume: false,
    };
    if (stop !== null) STOPS.set(response, stop);

    return response;
  }
}

/**
 * Answer a pending approval, durably.
 *
 * The decision is RECORDED IN THE THREAD, not held anywhere else. Who may
 * approve is the APPLICATION's decision, not this package's: the session is
 * already scoped to a participant, so nobody can answer another participant's
 * approval through it, but "this user may approve THIS action" is a question
 * only the host can answer. Authorize before calling.
 *
 * Nothing runs until the next `send()`, which acts on every decision recorded
 * by then and refuses any pending call still without one. With several pending,
 * record them all first.
 *
 * `approvalId` is `PendingApproval.id`, not the tool call id.
 */
function validateRuntimeConfig(config: RuntimeConfig): void {
  for (const key of ['provider', 'model'] as const) {
    const value = config[key];
    if (value !== undefined && value !== null && (typeof value !== 'string' || value === '')) throw new TypeError('Agent provider/model defaults must be nonempty strings or null.');
  }
  for (const key of ['max_steps_ceiling', 'max_output_tokens_per_call'] as const) {
    const value = config[key];
    if (value !== undefined && value !== null && (!Number.isSafeInteger(value) || value < 1)) throw new TypeError('Agent step/output ceilings must be positive integers or null.');
  }
  for (const key of ['lock_ttl', 'lock_wait'] as const) {
    const value = config[key];
    if (value !== undefined && (!Number.isSafeInteger(value) || value < (key === 'lock_ttl' ? 1 : 0))) throw new TypeError('Agent lock settings must be whole seconds with positive TTL and nonnegative wait.');
  }
  const ceiling: unknown = config.spend_ceiling;
  if (ceiling !== undefined && ceiling !== null && (typeof ceiling !== 'number' || !Number.isFinite(ceiling) || ceiling <= 0)) {
    throw new TypeError('Agent spend_ceiling must be a positive finite number of USD or null.');
  }
}

/** A runner start that committed its holds and the child's records (#startRunner). */
interface RunnerStart {
  run: RunContext;
  facts: AllowanceFacts;
  treeLeft: number | null;
  planLeft: number | null;
  refs: ChildRefs;
  /** The context's steps when the start's facts were read: the run is narrowed from it. */
  readSteps: number;
  /** Whether the child's records (and its count's hold) were written. */
  recorded: boolean;
  /** Whether a person has answered every question the child waited on, and nothing has carried the answers out: this start does, before its task. */
  answers: boolean;
  /** Undo a start that failed before its task row: its child records, mode and holds. */
  undo: () => Promise<void>;
}

function narrowedTools(ceiling: readonly string[], requested?: readonly string[]): readonly string[] {
  if (requested === undefined || requested.includes('*')) return ceiling;
  if (ceiling.includes('*')) return requested;
  const refused = requested.find(name => !ceiling.includes(name));
  if (refused !== undefined) throw HarnessError.toolNotAvailable(refused, ceiling);
  return requested;
}

export async function recordApproval(
  session: Session,
  approvalId: string,
  approved: boolean,
  reason: string | null = null,
): Promise<void> {
  if (typeof approvalId !== 'string') throw HarnessError.decisionsNotRecorded([{ approvalId: typeof approvalId, why: 'never asked' }], [], []);
  // Only true is a yes: a request can carry anything here, and what is not a yes is a no.
  await writeDecisions(session, [{ approvalId, approved: approved === true, reason }]);
}

/**
 * Answer SEVERAL pending approvals durably, as one row, before resuming once.
 *
 * The same writer as `recordApproval()` and `streamDecision()`. A run that
 * stopped on more than one call needs every answer before it resumes, because
 * a call with no decision is refused when it does.
 */
export async function recordDecisions(session: Session, decisions: readonly ApprovalDecision[]): Promise<void> {
  await writeDecisions(session, assertDecisions(decisions));
}

/**
 * A denial under an id nobody asked under, as a denial of each question whose
 * id differs from it only by spaces or characters that show nothing at the
 * ends, or by the last digits a number of 2^53 or more loses when it is stored as
 * one. Any other decision stays as it is: an approval needs the exact id.
 */
function questionsDenied(decision: ApprovalDecision, asked: ReadonlyMap<string, number>): ApprovalDecision[] {
  if (decision.approved || asked.has(decision.approvalId) || showsNothing(decision.approvalId)) return [decision];
  const meant = [...asked.keys()].filter((id) => looksLike(id, decision.approvalId) || losesDigits(id, decision.approvalId));
  return meant.length === 0 ? [decision] : meant.map((approvalId) => ({ ...decision, approvalId }));
}

/**
 * The answers behind the step at `index` that count for its calls, in the order
 * they were stored: every no, and a yes only to a question the step was the
 * first to ask (`asksFirst`).
 */
function answersThatCount(messages: readonly ThreadMessage[], index: number, asksFirst: ReadonlySet<string>): ApprovalDecisionEntry[] {
  return withOwnYeses(messages).slice(index + 1).flatMap(({ message }) => threadView([message]))
    .flatMap((row) => (row.type === 'tool_result' ? (row as ToolResultRow).tool_approval_responses : []))
    .filter((entry) => !entry.approved || asksFirst.has(entry.approval_id));
}

type RefusedDecision = Parameters<typeof HarnessError.decisionsNotRecorded>[0][number];

/** What a list of decisions comes to on the rows as they are: what is refused, what would be stored, and what stands. */
interface WeighedDecisions {
  given: readonly ApprovalDecision[];
  refused: RefusedDecision[];
  denials: ApprovalDecision[];
  approvals: ApprovalDecision[];
  standing: Map<string, ApprovalDecision>;
}

function weigh(messages: readonly ThreadMessage[], decisions: readonly ApprovalDecision[], only?: 'denials'): WeighedDecisions {
  const standing = new Map<string, ApprovalDecision>();
  const refused: RefusedDecision[] = [];
  const denials: ApprovalDecision[] = [];
  const approvals: ApprovalDecision[] = [];
  const asked = askedUnder(messages);
  const given = decisions.flatMap((decision) => questionsDenied(decision, asked));
  // Denials first: in one list a denial wins over an approval of the same question, in any order.
  const ordered = [...given.filter((decision) => !decision.approved), ...given.filter((decision) => decision.approved)];
  const newest = messages.reduce((last, { message }, index) => (isToolStep(message) ? index : last), -1);
  for (const [index, { message }] of withOwnYeses(messages).entries()) {
    for (const row of threadView([message])) {
      if (row.type !== 'tool_result') continue;
      for (const response of (row as ToolResultRow).tool_approval_responses) {
        // An approval stored before its question answered nothing: it is no repeat of the one given now.
        // Nor is a denial whose id shows nothing, stored for an earlier step, one of the newest step.
        if (index < (response.approved ? asked.get(response.approval_id) ?? 0 : showsNothing(response.approval_id) ? newest : 0)) continue;
        standing.set(response.approval_id, standingDecision(standing.get(response.approval_id), { approvalId: response.approval_id, approved: response.approved, reason: response.reason }));
      }
    }
  }
  const stored = new Map(standing);
  // The denials of this very list may be stored already: an approval beside one of them loses to it, and is no late one.
  const deniedHere = new Set(given.filter((decision) => !decision.approved).map((decision) => decision.approvalId));
  for (const decision of ordered) {
    const { approvalId, approved } = decision;
    const previous = standing.get(approvalId);
    if (refused.some((one) => one.approvalId === approvalId) || (!approved && previous?.approved === false)) continue;
    // A denial whose id shows nothing is stored: it stops the whole step.
    const why = previous === undefined && !asked.has(approvalId) && (approved || !showsNothing(approvalId)) ? 'never asked' as const : approvalSuperseded(messages, approvalId) ? 'replaced' as const
      : approved && stored.get(approvalId)?.approved === false && !deniedHere.has(approvalId) ? 'denied' as const
        : !approved && noComesTooLate(messages, approvalId) ? 'too late' as const
          : approved && previous === undefined && answeredWithout(messages, approvalId) ? 'answered' as const
            : approved && mayHaveRunUnasked(messages, approvalId) ? 'may have run' as const : null;
    if (why !== null) { refused.push({ approvalId, why }); continue; }
    const next = standingDecision(previous, decision);
    if (next === previous) continue;
    (approved ? approvals : denials).push(decision);
    if (!approved || only === undefined) standing.set(approvalId, next);
  }

  return { given, refused, denials, approvals, standing };
}

/**
 * Where decisions are made durable, for every path that takes them.
 *
 * Returns, for each decision given and in its order, the decision that
 * STANDS for its approval (G-401) once these are recorded, and for a denial that
 * counts for several questions one for each of them: a denial is final.
 * A decision is written only when it changes what stands: a first decision,
 * or a denial after an approval (a person can revoke an approval before the
 * call starts). A repeat records nothing.
 *
 * Read, decided and written under ONE lock of the thread, the lock a started
 * row is written under too: a denial is either there before its call starts,
 * and the call does not start, or it is refused. It does not wait for the
 * session's lock. A caller that holds that lock says so (`locked`), and its
 * write then lands only while no later holder has taken a fence of its own.
 *
 * Refused, with `approval_not_pending`: a decision for an id no stored step asks
 * under and no stored decision names, but not a denial whose id shows nothing or looks
 * like the id of a question (`questionsDenied`); a decision for a step that was replaced
 * (G-397), an approval after a stored denial, a denial that comes too late, a first
 * approval of a call that already has a result, an approval of a call that may have run
 * without one (`mayHaveRunUnasked`). A denial that is recorded already never is. When one
 * decision of a list is refused, no approval of the list is recorded; its
 * denials that are in time are recorded FIRST, and only then the caller is told.
 *
 * Refused with nothing written: any decision on a cancelled run (G-285), an
 * approval of a call whose plan was cancelled or replaced, and one
 * the turn that resumes it could not act on (`assertActionable`, the plan's budget).
 *
 * With `only` 'denials' the approvals are checked and left for a second call.
 */
async function writeDecisions(session: Session, decisions: readonly ApprovalDecision[], context?: RunContext, options: { only?: 'denials'; locked?: boolean } = {}): Promise<ApprovalDecision[]> {
  // A decision is never inside a runner start's own view (round 11).
  return inOwnTurnScope(() => writeDecisionsIn(session, decisions, context, options));
}

async function writeDecisionsIn(session: Session, decisions: readonly ApprovalDecision[], context: RunContext | undefined, { only, locked }: { only?: 'denials'; locked?: boolean }): Promise<ApprovalDecision[]> {
  const thread = session.thread();
  // Taken under the session lock, before anything is read (G-472): the
  // decision row lands only while no later holder of the lock has taken a
  // fence of its own, so a holder whose lock lapsed writes nothing.
  const fence = locked === true ? await session.takeWriteFence() : undefined;
  const rows = await thread.readerRows();
  // On a step that repeats an id every decision is stored as it was given. None
  // of its gated calls runs all the same (`#resolveApprovals`), and no plan reads
  // a yes there as approved work (`approvalDecisions`).
  const first = weigh(await thread.read(), decisions, only);
  const taken = first.given.filter((decision) => !first.refused.some((one) => one.approvalId === decision.approvalId));
  // Settled-cancelled, never pending: a cancelled run never resumes (G-285).
  // Every decision on it, a denial included, is refused with nothing written.
  const refuseCancelled = async (): Promise<void> => {
    for (const { approvalId } of taken) if (await session.approvalCancelled(approvalId)) throw HarnessError.approvalCancelled(approvalId);
  };
  // Nor does a yes start a call whose plan was cancelled or replaced. A no is taken: it says why.
  const refuseStoppedPlan = async (): Promise<void> => {
    for (const { approvalId, approved } of taken) if (approved && await session.approvalPlanStopped(approvalId)) throw HarnessError.approvalOfStoppedPlan(approvalId);
  };
  await refuseCancelled();
  await refuseStoppedPlan();
  if (first.denials.length + first.approvals.length > 0) {
    // No budget, steps or cost, refuses a decision (G-387): acting on an
    // approved call makes no provider call, so the resume runs it and takes no
    // model step. A decision the resuming turn could not act on at all is
    // refused here, with nothing written; so is a plan step handed a run tree
    // of its own.
    await assertActionable(session, rows, context, first.approvals.length === 0);
    await session.planService()?.assertDecisionsFunded(session, [...first.denials, ...first.approvals].map((decision) => decision.approvalId), context);
  }

  const run = await session.run();
  let weighed = first;
  const written = await thread.record([toolResultRow([])], run?.id ?? null, {
    origin: HARNESS_RECORDING,
    ...(fence === undefined ? {} : { fence }),
    build: async (_rows, stored) => {
      weighed = weigh(stored(), decisions, only);
      // Asked again beside the write: a cancel can have landed since.
      await refuseCancelled();
      await refuseStoppedPlan();
      const fresh = [...weighed.denials, ...(weighed.refused.length > 0 || only !== undefined ? [] : weighed.approvals)];

      return fresh.length === 0 ? [] : [toolResultRow([], fresh.map((decision) => ({
        approval_id: decision.approvalId,
        approved: decision.approved,
        reason: decision.reason ?? null,
      })))];
    },
  });

  // A plan held on one of these approvals reads the decision from the thread,
  // before the run resumes (G-360).
  if (written.length > 0) await session.planService()?.decided(session);

  const { given, refused, approvals, standing } = weighed;
  if (refused.length > 0) {
    const ids = (some: readonly ApprovalDecision[]): string[] => [...new Set(some.map((decision) => decision.approvalId))];
    const denied = given.filter((decision) => !decision.approved && !refused.some((one) => one.approvalId === decision.approvalId));
    throw HarnessError.decisionsNotRecorded(refused, ids(approvals), ids(denied));
  }

  return given.map((decision) => standing.get(decision.approvalId) ?? decision);
}

/**
 * Refuse a decision the turn that resumes it could not act on, with the
 * checks that turn runs, before anything is recorded (G-387): a subagent
 * child whose binding is missing, a run nested too deep, and a supplied run
 * context whose ledger was cancelled or (for a batch with an approval in it)
 * whose time is spent. A recorded
 * decision no turn can act on would be an approval accepted and never run.
 * (This port has no per-run tool-call limit to check.)
 *
 * @throws HarnessError `child_binding_missing` or `run_not_permitted`
 */
/**
 * True when a person could still answer the approvals `session` is parked on:
 * a decision on them, with no run context, would be accepted (G-387). The
 * subagent runner reads it before it starts a parked child again.
 *
 * @internal Read by SubagentRunner.
 */
export async function decisionsAnswerable(session: Session): Promise<boolean> {
  // ONLY the known reasons nobody could answer make an approval unanswerable
  // (G-387 round 8). Any read that fails throws, so the start that asked is
  // refused (failed) rather than ending an approval a person could answer.
  const rows = await session.thread().readerRows();
  if (await actionability(session, rows, undefined) !== null) return false;
  // Nor can a question whose plan was cancelled or replaced: no yes starts its call.
  const paused = pausedStepIndex(rows);

  return paused === null || await planStopped(session.planStore(), rows[paused]!) === null;
}

/**
 * A parked child's open questions, as the start gate and (b)'s locked re-check
 * read them: while a person can still answer one, the start is refused
 * `child_waiting`. Once all are answered nothing waits: the start carries the
 * answers out itself, so a model that delegates again never ends a call a
 * person decided.
 */
async function pendingState(session: Session, rows: readonly JsonObject[]): Promise<'none' | 'answerable' | 'unanswerable'> {
  if (pendingApprovalIds(rows).length === 0) return 'none';

  return await decisionsAnswerable(session) ? 'answerable' : 'unanswerable';
}

async function assertActionable(session: Session, rows: readonly JsonObject[], context: RunContext | undefined, onlyDenials = false): Promise<void> {
  const refusal = await actionability(session, rows, context, onlyDenials);
  if (refusal === null) return;
  if (refusal.reason === 'binding') throw HarnessError.childBindingMissing();
  if (refusal.reason === 'depth') throw HarnessError.runNotPermitted(`This decision may not be recorded: its run would be nested ${refusal.depth} deep, at or past the ceiling.`);
  if (refusal.reason === 'cancelled') throw HarnessError.runNotPermitted('This decision may not be recorded: the run tree it would resume in was cancelled.');
  throw HarnessError.runNotPermitted('This decision may not be recorded: the run it would resume in has no time left.');
}

/**
 * Why the turn that resumes `rows`' decisions could not act on them, or null
 * when it could: one of the KNOWN reasons only (no binding, too deep, a
 * cancelled tree, no time left). A read that fails is not a reason: it throws.
 */
async function actionability(session: Session, rows: readonly JsonObject[], context: RunContext | undefined, onlyDenials = false): Promise<{ reason: 'binding' | 'depth' | 'cancelled' | 'time'; depth: number } | null> {
  const execution = executionContext(context);
  const tail = RunTrees.contextKind(context) === 'runner' ? null : pausedRunState(rows);
  // A provisional child record (G-387 round 9) has no binding, its paused
  // row's included: a decision on it is refused.
  const savedBinding = (await session.childBinding()) ?? (await session.childStartUnconfirmed() ? null : tail?.binding ?? null);
  const saved = await session.childRefs();
  const route = bindingRoute(RunTrees.bindingContextKind(execution), execution?.binding != null, savedBinding !== null, saved !== null);
  if (route.binding === 'refused') return { reason: 'binding', depth: 0 };
  const membership = RunTrees.membershipOf(session, 'decision', context, saved ?? { tree: tail?.tree ?? null, planLedger: null }, await session.childDepth());
  if (membership.depth >= MAX_DEPTH) return { reason: 'depth', depth: membership.depth };
  if (execution === undefined) return null;
  // A person's cancel of a run the context watches is read first (G-285).
  await execution.ledger.cancelRequested();
  if (execution.ledger.cancelled) return { reason: 'cancelled', depth: membership.depth };
  // Acting on a denial runs nothing, so a batch of denials only is not
  // refused for a spent time limit; a cancelled context still refuses it,
  // and a batch with an approval in it keeps the check.
  const seconds = execution.budget.maxSeconds;
  if (!onlyDenials && seconds !== null && execution.ledger.elapsedSeconds() >= seconds) return { reason: 'time', depth: membership.depth };

  return null;
}

/** What a response stopped on, by code, for the subagent runner (never the host's cancel words). */
const STOPS = new WeakMap<AgentResponse, RunStop>();

/**
 * The fixed code of the stop a run's response reports (RunLedger.stopCode),
 * or null when it did not stop on one.
 *
 * @internal Read by SubagentRunner.
 */
export function stopCodeOf(response: AgentResponse): RunStop | null {
  return STOPS.get(response) ?? null;
}

/**
 * What the model is told a tool's failure was: its message, as before (a
 * tool result goes to the model by design, so it can recover), by a
 * conversion that cannot throw (G-387 round 12). A value String() cannot
 * convert, or a throwing message getter, reads as its class by the
 * named-class rule; it never turns a tool's failure into a broken run.
 */
function toolFailureText(error: unknown): string {
  // A lock refusal's text names the session's internal key: the model is
  // told only that the tool could not get the session (round 15, Py run19 F2).
  if (error instanceof HarnessError && error.code === 'session_locked') return 'session_locked';
  try {
    const text: unknown = error instanceof Error ? error.message : String(error);
    return typeof text === 'string' ? text : failureName(error);
  } catch {
    return failureName(error);
  }
}

/** A structured run's failure records its CODE (it holds the model's document), guarded; else null. */
function documentCode(error: unknown): string | null {
  try {
    return error instanceof HarnessError && error.document !== undefined ? errorCode(error) ?? 'error' : null;
  } catch {
    return null;
  }
}

/**
 * Runtime guards: a decision arrives from an app's request handling, not from a typed caller.
 * Only `approved: true` is a yes; any other value is a no, never an answer that is lost.
 */
function assertDecisions(decisions: unknown): ApprovalDecision[] {
  if (!Array.isArray(decisions) || decisions.length === 0) {
    throw new TypeError('A decision list needs at least one decision.');
  }

  return decisions.map((decision: unknown) => {
    const candidate = decision as Partial<ApprovalDecision> | null;
    if (candidate === null || typeof candidate !== 'object'
      || typeof candidate.approvalId !== 'string' || candidate.approvalId === ''
      || (candidate.reason !== undefined && candidate.reason !== null && typeof candidate.reason !== 'string')) {
      throw new TypeError('A decision is { approvalId: nonempty string, approved: boolean, reason?: string | null }.');
    }

    return { approvalId: candidate.approvalId, approved: candidate.approved === true, reason: candidate.reason ?? null };
  });
}

/** The turn whose tools are running, for the code those tools call. */
const activeTurns = new AsyncLocalStorage<{ sessionKey: string; runId: string; run: RunContext; fence: RunWriteFence | null; renew: (() => Promise<void>) | null; member: string; planSteps: readonly PlanStepRef[] }>();

/**
 * The turns the code running now is inside of, innermost first, of every runtime.
 * One for the module, never one for each runtime: on a Node without
 * AsyncContextFrame each one that was entered costs on every promise from then on.
 */
const enclosingTurns = new AsyncLocalStorage<EnclosingTurn>();

/** A turn of `runtime` whose tools are running, and the turn it was started from. `approved`: how many approved calls it runs now. */
interface EnclosingTurn { readonly runtime: AgentRuntime; readonly sessionKey: string; live: boolean; approved: number; readonly outer: EnclosingTurn | undefined }

/**
 * The run id and run context of the turn running on this session whose tool
 * is executing now, or null outside one. A subagent the turn delegates to
 * spends from this context's ledger, so from whatever the turn spends from:
 * the run tree and, for a plan step, the plan's shared budget. `member` is the
 * run whose place in the run tree a child takes: this run, or the run that
 * asked for an approved call carried out beside a new message. `planSteps` are
 * the plan steps the child is started for.
 *
 * @internal Read by SubagentRunner.
 */
export function activeTurn(sessionKey: string): { runId: string; run: RunContext; fence: RunWriteFence | null; renew: (() => Promise<void>) | null; member: string; planSteps: readonly PlanStepRef[] } | null {
  const turn = activeTurns.getStore();

  return turn === undefined || turn.sessionKey !== sessionKey ? null : { runId: turn.runId, run: turn.run, fence: turn.fence, renew: turn.renew, member: turn.member, planSteps: turn.planSteps };
}

/**
 * Whether `error` is the harness's own lease loss AND the turn whose tool is
 * executing now no longer holds its lease: the run itself lost its session.
 * A lease loss of some other run (a child's own) is not. @internal
 */
export async function turnLostItsLease(error: unknown): Promise<boolean> {
  if (!HarnessError.isLeaseLost(error)) return false;
  const fence = activeTurns.getStore()?.fence ?? null;
  if (fence === null) return false;
  try {
    return !(await fence.session.holdsRunLease(fence.token, fence.runId, fence.clock()));
  } catch {
    return false;
  }
}

/**
 * The lease of the turn whose tool is executing now, or null outside one: a
 * tool that writes durable state as the run (the model's task tool) is
 * fenced by it. @internal
 */
export function activeRunFence(): RunWriteFence | null {
  return activeTurns.getStore()?.fence ?? null;
}

/** The context a run EXECUTES under: a metadata-only context states no run tree. */
function executionContext(context: RunContext | undefined): RunContext | undefined {
  return context?.metadataOnly === true ? undefined : context;
}

/**
 * Replace a turn's hold on its delegation's step budget with what it took.
 * Isolated: a failed write leaves the hold, which is charged in full once
 * the lock TTL has passed, so a crash can only over-charge the delegation.
 */
async function settleDelegation(session: Session, runId: string, took: number, ttl: number, fence: RunWriteFence | null): Promise<void> {
  // Tried twice (round 13): one failed read at the end of a completed run
  // must not leave its delegation over-charged, which would refuse the
  // child's next turn. A settle is idempotent (a hold settled once is gone,
  // and a hold already charged in full is corrected to what was taken), so
  // a second try can never charge twice.
  for (let attempt = 1; ; attempt += 1) {
    try {
      await session.settleChildSteps(runId, took, Math.floor(Date.now() / 1000), ttl, fence);
      return;
    } catch (error) {
      // A settle the lease refused wrote nothing and will be refused again:
      // a stale refund simply does not land (the hold expires, an over-charge).
      if (HarnessError.isLeaseLost(error)) return;
      if (attempt >= 2) {
        process.emitWarning(`A delegation step budget update failed: ${failureName(error)}.`);
        return;
      }
    }
  }
}

/**
 * Where this run's step sequence ended, so a resumed run continues it.
 *
 * Last, and isolated: the run is already closed out, and failing to note a
 * sequence number must not turn a finished run into a failed one.
 */
async function rememberSeq(session: Session, runId: string, steps: RunStepTagger): Promise<void> {
  if (steps.seq === 0) return;

  try {
    await session.rememberStepSeq(runId, steps.seq);
  } catch (error) {
    // The class by the named-class rule, never the error's own words (round 11).
    process.emitWarning(`prism-harness could not record the step sequence of run [${runId}]: ${failureName(error)}.`);
  }
}

/**
 * The rows without the starts this run wrote for the calls that need nobody of
 * the step at `position`: with them each call would read as one that may have run.
 */
function withoutOwnStarts(messages: readonly ThreadMessage[], position: number): readonly ThreadMessage[] {
  return messages.filter(({ message, harness }) => {
    if (harness !== true || !isStartedRow(message)) return true;
    const [mark, step] = [message[STARTED_KEY] as JsonObject, message[ANSWERS_STEP_KEY]];
    return mark.approval_id !== null || !isJsonObject(step) || step.position !== position;
  });
}

/**
 * The row answering the paused step's UNGATED calls that have no outcome
 * (round 17): each interrupted, the row naming its step; none when there are
 * none. A call of a step the application recorded may have run in the
 * application: nothing is stored for it, so its result can still land. Nor for
 * a call the model is shown a result for.
 */
function ungatedAnswers(rows: readonly JsonObject[], mode: AgentMode, messages: readonly ThreadMessage[]): JsonObject[] {
  const step = pausedStepIndex(rows);
  if (step === null) return [];
  const calls = stepCalls(rows[step]);
  // A call whose tool no source supplied when its step parked (G-493) is not offered.
  const unsupplied = unsuppliedAtPark(rows[step]);
  const index = messages.findIndex(({ position }) => position === positionAt(rows, step));
  const answered = resultOwners(messages).get(index);
  const shown = shownAResult(messages, index);
  const absent = (at: number): boolean => unsupplied(typeof calls[at]!.id === 'string' ? calls[at]!.id as string : '');
  const open = unansweredUngatedCalls(rows, (name) => mode.needsApproval(name)).filter((at) => !ofTheApplication(messages[index]) || absent(at))
    .filter((at) => answered?.has(at) !== true && !shown.has(at));
  if (open.length === 0) return [];
  return [answeringStep(toolResultRow(open.map((at) => (absent(at) ? notOfferedEntry(calls[at]!) : interruptedEntry(calls[at]!)))) as unknown as JsonObject, positionAt(rows, step))];
}

/** Whether an error is the harness's own run_cancelled, read guarded: a code getter that throws, or an object whose prototype read throws, is not a cancel. */
function cancelCodeOf(error: unknown): boolean {
  try {
    return error instanceof HarnessError && error.code === 'run_cancelled';
  } catch {
    return false;
  }
}

/** Whether this run reads a real cancel: its durable flag or its tree's, or its own ledger. A failed read is no cancel. */
async function cancelReallyRequested(session: Session, runId: string, run: RunContext): Promise<boolean> {
  try {
    return await session.cancelRequestedFor(runId) || await run.ledger.cancelRequested();
  } catch {
    return false;
  }
}
