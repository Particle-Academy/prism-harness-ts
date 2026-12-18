import { AsyncLocalStorage } from 'node:async_hooks';
import { randomUUID } from 'node:crypto';
import { validateAgent } from './address.js';
import type { JsonObject, JsonValue } from './json.js';
import { isJsonObject } from './json.js';
import { fenceRun, recordingInRun, withThreadSnapshots } from './thread.js';
import type { Clock } from './store-task-source.js';
import type { Thread, ThreadMessage } from './thread.js';
import {
  assistantRow,
  approvalToolScope, approvalRunSteps, pausedRunState, turnDecisions,
  threadView,
  replayView,
  requestView,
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
  pairStepApprovals,
  repeatedStepSettled,
  stepResultsByPosition,
  pausedStepRepeatsCallIds,
  pausedStepIndex,
  replacedStepRow,
  unansweredReplacedSteps,
  REPEATED_CALL_ID,
  NOT_RUN_KEY,
  REPEATED_CALL_ID_RESULT,
  ARGUMENTS_AS_SENT,
  answeringStep,
  isToolStep,
  askedBefore,
  bindsCall,
  newResults,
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
  revocableApprovalIds,
  stepResultsByPosition as answeredCalls,
  stepAnswers,
  startedRow,
  UNSTARTED_RESULT,
  START_DENIED_RESULT,
  unansweredUngatedCalls,
  interruptedEntry,
  stepRequests,
} from './thread-rows.js';
import {
  EXPIRED_TEXT,
  CANCELLED_TEXT,
  HOST_ACTOR,
  CANCEL_REFUSED,
  NOT_HERE,
  NOT_STARTED,
  PENDING_TEXT,
  PendingTool,
  callFor,
  capabilityHash,
  deadlineOf,
  issueCapability,
  outputText,
  pendingRefusal,
  recordCalls,
  settled as callSettled,
  wellFormedCapability,
  type AwaitingTool,
  type CompleteOutcome,
} from './pending-tools.js';
import { usableArguments } from './tool-arguments.js';
import { claimsOfThisTurn, trackingClaims } from './store-task-source.js';
import { admitAttachments } from './attachments.js';
import { HarnessError } from './errors.js';
import { errorCode, failureName, runFailure } from './failures.js';
import type { HarnessEvent, HarnessEvents, ToolDecisionEvent } from './events.js';
import { ToolPolicy, argsDigest } from './tool-policy.js';
import type { AgentMode, ModeRegistry } from './modes.js';
import { inOwnTurnScope, type ChildRefs, type Session } from './session.js';
import { underAncestors, type RunWriteFence } from './lease-write.js';
import { schemaName, schemaProblems } from './structured.js';
import { MAX_DEPTH, RunBudget, RunContext, RunLedger, bindingRoute, type ModelBinding, type RunStop } from './subagents.js';
import { RunTrees, type RunTreeRef, type TreeMembership } from './run-trees.js';
import { RunStarts, StartRefused } from './run-starts.js';
import { RunBudgets, type AllowanceFacts } from './run-budgets.js';
import { PLAN_BUDGET_EXHAUSTED, type RunContextKind } from './plans/budget.js';
import type { HarnessTool, ResolvedTool, ToolAuthorizer, ToolRegistry } from './tools.js';
import { settleWithRefusalScope } from './refusals.js';
import { RunStepTagger, StepChannel, type RunStep, type ToolCallOutcome } from './steps.js';
import { planApprovalGate } from './plans/tools.js';
import {
  ANSWERED_BY,
  FallbackBinding,
  LimitWindows,
  assertPriced,
  carriesProviderFiles,
  classifyAvailability,
  narrowedChain,
  bindingOf,
  portableRows,
  rateLimitDetails,
  sleepingTimer,
  type FallbackTimer,
  type RateLimitWindow,
} from './fallback.js';
import { inRunTool, type SkillRegistry } from './skills.js';
import { ToolOffer } from './tool-offer.js';
import { InjectedInput, type InjectionConfig } from './injected-input.js';
import { BlankTurns, RunOutcome } from './blank-turns.js';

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
  /**
   * The rate-limit windows the provider reported with this response,
   * read into the runtime's `LimitWindows` for the binding that
   * answered. Optional; a client that cannot read them sends none, and an
   * unread window is unknown, never full.
   */
  rateLimits?: readonly RateLimitWindow[];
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
   * The calls the run waits on when it stopped because a tool outlasts its
   * turn (`finishReason` `awaiting_tool`); empty otherwise. Never a
   * capability, never a hash.
   */
  awaitingTool: readonly AwaitingTool[];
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
  /**
   * What the host must do with the run (G-391.3): `completed`, `empty`,
   * `awaiting_approval`, `max_steps`, `max_tokens`, `refusal` or `failed`.
   * A host MUST read this (or `empty`): an empty run's text is empty and it
   * is not success.
   */
  outcome: string;
  /** Normalised provider truth: `end_turn`, `max_tokens`, `max_turn_requests`, `refusal`; null when there is none. */
  stopReason: string | null;
  /**
   * The provider's own stop reason, a short token, or null. Always null from
   * this runtime: the LlmClient contract carries no raw provider response.
   */
  providerStopReason: string | null;
  /** Blank end_turn continuations the run took (G-391.3). */
  blankContinuations: number;
  /**
   * The run ended EMPTY (G-391.3): its last step was a blank end_turn and the
   * bounded continuations did not recover it. `finishReason` then reads
   * `empty`, never `stop`.
   */
  empty: boolean;
  /** True only for a run whose model step failed; an empty run is not an error. */
  isError: boolean;
}

/** A run's blank end_turn settings (G-391.3), decided once before it begins. */
interface BlankSettings {
  limit: number;
  text: string;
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
   * Waits between fallback attempts, `fallback_backoff_ms` each.
   * Defaults to a real timer; inject one in tests so nothing sleeps.
   */
  fallbackTimer?: FallbackTimer;
  /**
   * What this runtime has read about each (account, provider)'s rate-limit
   * windows. One per runtime by default; share one between runtimes
   * of one process to share what they read.
   */
  limitWindows?: LimitWindows;
  /**
   * The base URL each provider is configured with, when the host's client
   * knows it: rate-limit windows are kept per account AND per
   * endpoint, so two tenants of one provider name never share one. Null or
   * absent: the provider name alone.
   */
  providerBaseUrl?: (provider: string) => string | null;
  /**
   * The clock pending tools' deadlines and task holds read, in
   * unix seconds. Defaults to the system clock.
   */
  now?: () => number;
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
 * of its calls in key order; anything else that is not a list is refused
 * before anything is stored, never stored as a map.
 */
function responseToolCalls(value: unknown): LlmToolCall[] {
  if (value === undefined || value === null) return [];
  if (Array.isArray(value)) return (value as (LlmToolCall | undefined)[]).filter((call): call is LlmToolCall => call !== undefined);
  if (typeof value === 'object' && Object.getPrototypeOf(value) === Object.prototype) {
    const keys = Object.keys(value);
    if (keys.every((key) => /^(0|[1-9][0-9]{0,8})$/.test(key))) {
      return keys.map(Number).sort((a, b) => a - b).map((key) => (value as Record<string, LlmToolCall>)[String(key)]!).filter((call) => call !== undefined);
    }
  }
  throw new TypeError('The model client returned tool calls that are not a list.');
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
  /**
   * The held run this turn resumes after its tools settled: checked again in
   * the same locks as the run lease the turn takes, which no new message may
   * join while the turn runs.
   */
  afterTool?: ResumeTarget;
}

/** A resume after settled tools whose run moved on: refused, nothing written. */
class StaleResume extends Error {}

/** A tool call's result as recorded, and how it ended. */
interface Invoked {
  entry: ToolResultEntry;
  outcome: ToolCallOutcome;
  /** The call went pending: its result is not recorded until it settles. */
  pending?: true;
}

/** Where an ungated call runs inside a model step: the only place a tool may go pending. */
interface InStep {
  session: Session;
  runId: string;
  parentRunId: string | null;
  /** The run's ledger: a pending tool never starts once it is cancelled. */
  ledger: RunLedger;
  opened: { nonce: string; call: LlmToolCall; deadlineAt: number; handle: string | null }[];
}

const REFUSED_CALL: ToolCallOutcome = { ok: false, code: 'tool_call_refused', refused: true };

/**
 * What a tool call a person's cancel stopped records instead of running
 * (G-285). The same words in every port (the reference's
 * CancelGuardedTool::REFUSAL). The harness never reads a result back to
 * decide a cancel: a tool returning these words is just a tool's text.
 */
export const CANCELLED_TOOL_RESULT = 'Not run: the run was cancelled.';

/** A started row's check refused: the call is no longer open on its step. */
const NOT_OPEN = Symbol('not open');

function approvalExpired(tool: string): string {
  return `Not run: the approval for ${tool} was recorded by an earlier version and has expired. `
    + 'Call the tool again if it is still needed, and the person will be asked to approve it again.';
}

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
  /**
   * One cap per model step for retries and fallbacks together: a
   * step makes at most `1 + step_retries` calls.
   * Whole, non-negative. Default 2.
   */
  step_retries?: number;
  /** Milliseconds waited between a step's attempts, through the fallback timer. Whole, non-negative. Default 0. */
  fallback_backoff_ms?: number;
  /**
   * Trusted, host-supplied prices by provider then model:
   * `{ inputPerMTok, outputPerMTok, cacheWritePerMTok?, cacheReadPerMTok?, multiplier?, tiers?, billing? }`,
   * the PHP reference's price shape. When a run's fallback chain is
   * not empty, EVERY binding (the primary too) must have a valid price here
   * before the first call, or the run is refused `budget_unpriced`. Not used
   * for anything else: this runtime charges what the client reports.
   */
  pricing?: Record<string, Record<string, unknown>> | null;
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
  /** A subagent child run's tree and plan budget references, by run id, while it runs. */
  readonly #childRefs = new Map<string, { tree: RunTreeRef | null; planLedger: { session: string; plan: string } | null }>();
  /** Each running run's hold release (#turnIn), so #finish releases BEFORE run.finished (round 13). */
  readonly #releases = new Map<string, () => Promise<void>>();
  /** The actor and turn id each live run was started with, metadata-only contexts included (stored for its resume). */
  readonly #runMetadata = new Map<string, { actor: string | null; turnId: string | null }>();
  readonly #client: LlmClient;

  readonly #modes: ModeRegistry;

  readonly #tools: ToolRegistry;

  readonly #authorizer?: ToolAuthorizer;

  readonly #events?: HarnessEvents;
  readonly #config: RuntimeConfig;
  readonly #agents: Record<string, RuntimeConfig>;
  readonly #narrowRequestedTools: boolean;
  readonly #stepEvents: boolean;
  readonly #skills?: SkillRegistry;
  readonly #injection: InjectionConfig;
  #toolPolicy: ToolPolicy;
  readonly #fallbackTimer: FallbackTimer;
  readonly #limitWindows: LimitWindows;
  readonly #providerBaseUrl: ((provider: string) => string | null) | null;
  readonly #now: () => number;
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
    if (options.fallbackTimer !== undefined && (typeof options.fallbackTimer !== 'object' || options.fallbackTimer === null || typeof options.fallbackTimer.wait !== 'function')) {
      throw new TypeError('fallbackTimer must have a wait(milliseconds) method.');
    }
    if (options.limitWindows !== undefined && !(options.limitWindows instanceof LimitWindows)) throw new TypeError('limitWindows must be a LimitWindows.');
    this.#fallbackTimer = options.fallbackTimer ?? sleepingTimer;
    this.#limitWindows = options.limitWindows ?? new LimitWindows();
    if (options.providerBaseUrl !== undefined && typeof options.providerBaseUrl !== 'function') throw new TypeError('providerBaseUrl must be a function of the provider name.');
    this.#providerBaseUrl = options.providerBaseUrl ?? null;
    if (options.now !== undefined && typeof options.now !== 'function') throw new TypeError('now must be a function returning unix seconds.');
    this.#now = options.now ?? (() => Date.now() / 1000);
  }

  /** @internal The clock pending tools read, whole unix seconds. */
  pendingNow(): number {
    return Math.floor(this.#now());
  }

  /** @internal The clock run leases are written and judged on, whole unix seconds. */
  leaseNow(): number {
    return this.#clock();
  }

  /**
   * Complete a pending call; see `Session.completeTool()`.
   * Under the session lock. When every call of the held step has settled,
   * its results are written (attributed to the run that went pending), its
   * held tasks return to their workers, the record is removed, and the turn
   * resumes (#resumeAfterTool) unless the step also asked a person, who then
   * answers as usual.
   *
   * @internal Called by `Session.completeTool()`, which alone decides the
   * actor: a non-empty name the host supplied, or null (the host's).
   */
  async completeTool(session: Session, capability: string, output: unknown, actor: string | null = null): Promise<CompleteOutcome> {
    // The format first, before any read.
    if (!wellFormedCapability(capability)) return 'unknown';
    const text = outputText(output);
    const result = await this.#pendingLocked(session, (live) => live.changePendingTools<{ outcome: CompleteOutcome; resume: Resumption | null }>(async (record) => {
      // A cancelled run's settled record: its run is ended first, if a
      // settle before this one could not end it.
      if (record !== null) await endCancelledWaiting(live, record);
      const index = record === null ? null : callFor(record, capability);
      if (record === null || index === null) return { record: undefined, value: { outcome: 'unknown' as CompleteOutcome, resume: null } };
      const calls = recordCalls(record);
      const call = calls[index]!;
      if (callSettled(call)) return { record: undefined, value: { outcome: 'already_done' as CompleteOutcome, resume: null } };
      // Still starting (its run has not held the step): no such call yet.
      if (call.status !== 'pending') return { record: undefined, value: { outcome: 'unknown' as CompleteOutcome, resume: null } };
      const now = this.pendingNow();
      const cancelled = await callsCancelled(live, record);
      let outcome: CompleteOutcome;
      // Whether this completion's call settled by expiry, or this request
      // found another call expired: the turn then resumes as nobody.
      let expiredHere = false;
      if (cancelled) {
        // A cancelled run's calls end cancelled: a late output is never recorded.
        outcome = 'already_done';
      } else if (deadlineOf(call) <= now) {
        // A completion after the deadline completed nothing: its output is
        // dropped, and the expired call is the host's.
        call.status = 'expired';
        call.output = EXPIRED_TEXT;
        call.completed_by = HOST_ACTOR;
        outcome = 'expired';
        expiredHere = true;
      } else {
        call.status = 'done';
        call.output = text;
        // The completing call's actor, stamped here and only here.
        call.completed_by = actor ?? HOST_ACTOR;
        outcome = 'ok';
      }
      // Every other call that is due settles too: cancelled, or past its deadline.
      if (dueCalls(record, now, cancelled) > 0 && !cancelled) expiredHere = true;
      const settledNow = await settleIfDone(live, record, () => this.pendingNow(), this.pendingCancelled(live));

      return { record: settledNow.record, value: { outcome, resume: settledNow.resume === null ? null : { target: settledNow.resume, actor: expiredHere ? null : actor } } };
    }));
    if (result.resume !== null) await this.#resumeAfterTool(session, result.resume.target, result.resume.actor);

    return result.outcome;
  }

  /**
   * Settle every pending call past its deadline as expired; see
   * `Session.expirePendingTools()`. Each call it expires is attributed to
   * `actor` (the host's when null), and a turn that resumes runs as it.
   *
   * @internal Called by `Session.expirePendingTools()`, which alone decides the actor.
   */
  async expirePendingTools(session: Session, actor: string | null = null): Promise<number> {
    const result = await this.#pendingLocked(session, (live) => live.changePendingTools<{ count: number; resume: Resumption | null }>(async (record) => {
      if (record === null) return { record: undefined, value: { count: 0, resume: null } };
      if (record.cancelled === true) {
        await endCancelledWaiting(live, record);

        return { record: undefined, value: { count: 0, resume: null } };
      }
      const cancelled = await callsCancelled(live, record);
      const count = dueCalls(record, this.pendingNow(), cancelled, actor ?? HOST_ACTOR);
      if (count === 0) return { record: undefined, value: { count, resume: null } };
      const settledNow = await settleIfDone(live, record, () => this.pendingNow(), this.pendingCancelled(live));

      return { record: settledNow.record, value: { count, resume: settledNow.resume === null ? null : { target: settledNow.resume, actor } } };
    }));
    if (result.resume !== null) await this.#resumeAfterTool(session, result.resume.target, result.resume.actor);

    return result.count;
  }

  /**
   * Settle the pending calls of run `runId`, which a person cancelled while
   * it waited on them, under the session lock: each settles
   * with the interrupted text, the step is recorded, held tasks go back and
   * the run ends `cancelled`. It never resumes. A busy session throws
   * `session_locked`; the cancel flag is durable, so the next completion,
   * expiry or request settles them first.
   *
   * @internal Called by `Session.cancel()`.
   */
  async settleCancelledTools(session: Session, runId: string): Promise<void> {
    await this.#pendingLocked(session, (live) => live.changePendingTools(async (record) => {
      if (record === null || record.run_id !== runId) return { record: undefined, value: null };
      if (record.cancelled === true) {
        await endCancelledWaiting(live, record);

        return { record: undefined, value: null };
      }
      const cancelled = await callsCancelled(live, record);
      if (dueCalls(record, this.pendingNow(), cancelled) === 0 && !recordCalls(record).every(callSettled)) return { record: undefined, value: null };
      const settledNow = await settleIfDone(live, record, () => this.pendingNow(), this.pendingCancelled(live));

      return { record: settledNow.record, value: null };
    }));
  }

  /**
   * Cancel the held tools of a run that ENDED while its step was held.
   * Decided under the session lock, then the
   * pending-tools lock, in that order, re-reading both: a completion or a
   * new turn that came first wins, and nothing is written and nothing
   * emitted. Otherwise the calls are settled in the same lock; once the step
   * is written, `run.cancel_requested` (`ended_holding`) is emitted, the mark
   * is written and `run.held_tools_cancelled` closes the pair. A settle that
   * fails emits nothing and leaves no mark; thread rows it wrote before
   * failing may stay, and a retry is safe (a call already answered in the
   * step is not answered again). A busy session throws `session_locked`
   * with nothing written: cancel again.
   *
   * @internal Called by `Session.cancel()`.
   */
  async cancelHeldTools(session: Session, runId: string): Promise<boolean> {
    return await this.#pendingLocked(session, async (live) => {
      // As stored, never the cancel mask: an ended run's status stands.
      const status = await live.runStatus(runId);
      if ((status !== 'failed' && status !== 'completed') || await live.cancelRequestedFor(runId)) return false;

      return live.changePendingTools<boolean>(async (record) => {
        // The record's own flags say whether its tools were cancelled already:
        // they change with the settle, atomically, so a settle that failed
        // half-way can be cancelled again (the mark alone would refuse it).
        if (record === null || record.cancelled === true || record.cancel_requested === true || record.run_id !== runId
          || typeof record.step_position !== 'number' || recordCalls(record).every(callSettled)) return { record: undefined, value: false };
        record.cancel_requested = true;
        dueCalls(record, this.pendingNow(), true);
        // The mark and both events come only once the step is written: a
        // settle that fails leaves no mark, no flag and no unpaired event.
        const settledNow = await settleIfDone(live, record, () => this.pendingNow(), this.pendingCancelled(live), () => {
          this.#events?.emit({
            type: 'run.cancel_requested', sessionKey: live.key(), ...cancelTag(record, runId), state: 'ended_holding', at: new Date().toISOString(),
            ...(live.agent === null ? {} : { harnessAgent: live.agent }),
          });
        });

        return { record: settledNow.record, value: true };
      });
    });
  }

  /** @internal Emits `run.held_tools_cancelled` when an ended run's held calls are settled. */
  pendingCancelled(session: Session): CancelledListener {
    return (tag, toolCallIds) => {
      this.#events?.emit({
        type: 'run.held_tools_cancelled', sessionKey: session.key(), ...tag, toolCallIds: [...toolCallIds], at: new Date().toISOString(),
        ...(session.agent === null ? {} : { harnessAgent: session.agent }),
      });
    };
  }

  /**
   * Run `work` as the held run `runId`'s own writes (under the
   * run lease): the settle of its held step, outside any turn of
   * its own, writes its step's results and its end under a run lease taken
   * for it here, fenced as a turn's own writes are, and released after. In
   * the run's own turn, its turn's lease already holds.
   *
   * @internal
   */
  async asHeldRun<T>(session: Session, runId: string, work: () => Promise<T>): Promise<T> {
    if (session.holdsLeaseFor(runId)) return work();
    const ttl = this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS;
    const clock = this.#clock;
    const token = await session.takeRunLease(runId, ttl, clock(), false, clock);
    const unfence = fenceRun(runId, async () => { if (!(await session.holdsRunLease(token, runId, clock()))) throw HarnessError.sessionLockLost(); }, session.runLeaseCondition(token));
    try {
      return await work();
    } finally {
      unfence();
      await session.releaseRunLease(runId, token);
    }
  }

  /**
   * A completion or an expiry under the session lock with this agent's
   * `lock_ttl` and NO wait: one that meets the run's own step
   * holding the lock gets `session_locked` and is sent again.
   */
  async #pendingLocked<T>(session: Session, callback: (live: Session) => Promise<T>): Promise<T> {
    const ttl = this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS;
    return await session.lock(
      (live) => heldLocks.run([...(heldLocks.getStore() ?? []), { key: session.key(), ttl, wait: 0 }], () => callback(live)),
      ttl,
      0,
    );
  }

  /**
   * The turn a settled step resumes: an empty-prompt turn with that
   * path's own events, under the context the held run had: the same tool
   * offer (narrowing and authorization again on top), the same caps, with
   * what it had already spent counted against them, the same turn id and
   * fallback narrowing. It runs as `actor`: the actor that settled the last
   * call, or nobody; never the actor of the turn that went pending. Only a
   * run whose context was stored whole is resumed here; any other is left
   * for the host. Not when the run that went pending no longer is the
   * session's run awaiting its tool (as stored), nor when it was cancelled.
   * A failure is reported (class name only) and swallowed: the completion
   * stays recorded and its outcome is returned.
   *
   * Under the session lock with this agent's `lock_ttl` / `lock_wait`, as
   * every other resume: the run's status and cancel flag are read again
   * inside it, and a turn that takes the lock meanwhile runs after it.
   */
  async #resumeAfterTool(session: Session, target: ResumeTarget, actor: string | null): Promise<void> {
    try {
      await this.#holding(session, async (live) => {
        // Decided again under the session lock, as stored: run() reports a
        // requested cancel as cancelled.
        if (await live.runStatus(target.runId) !== 'awaiting_tool' || await live.cancelRequestedFor(target.runId)) return;
        await this.#resumeTurn(live, target, actor);
      });
    } catch (error) {
      // The run moved on after the check above: nothing was written. If it
      // still waits on its tools, as stored, the host is told.
      if (error instanceof StaleResume) {
        await this.#announceResumeLeft(session, target, error);
        return;
      }
      try {
        process.emitWarning(`prism-harness could not resume a turn after its pending tool settled: ${failureName(error)}.`);
      } catch {
        // A host's warning handler that throws is the host's.
      }
      await this.#announceResumeLeft(session, target, error);
    }
  }

  /**
   * After a resume that failed: when the run still waits on its tools, as
   * stored and not cancelled, nothing will resume it but the host, and
   * `run.resume_left_for_host` says so. Never throws.
   */
  async #announceResumeLeft(session: Session, target: ResumeTarget, error: unknown): Promise<void> {
    try {
      if (await session.runStatus(target.runId) !== 'awaiting_tool' || await session.cancelRequestedFor(target.runId)) return;
      this.#events?.emit({
        type: 'run.resume_left_for_host', sessionKey: session.key(), runId: target.runId, turnId: target.resume.turnId,
        reason: failureName(error), at: new Date().toISOString(),
        ...(session.agent === null ? {} : { harnessAgent: session.agent }),
      });
    } catch {
      // Reporting only: the run stays waiting for the host either way.
    }
  }

  /** The resumed turn itself, run by #resumeAfterTool under the session lock. */
  async #resumeTurn(session: Session, target: ResumeTarget, actor: string | null): Promise<void> {
    const runId = randomUUID();
    const stored = target.resume;
    const ledger = new RunLedger(runId, stored.startedAt);
    ledger.recordSteps(stored.stepsUsed);
    ledger.recordCost(stored.costUsd);
    for (let unmetered = 0; unmetered < stored.unmeteredRuns; unmetered += 1) ledger.recordCost(null);
    if (session.agent !== null && stored.agentSpend !== null) ledger.carryAgentSpend(session.agent, stored.agentSpend.cost_usd, stored.agentSpend.unmetered_runs);
    let context = new RunContext(ledger, new RunBudget(stored.maxSteps, stored.maxCostUsd, stored.maxSeconds, stored.maxOutputTokensPerCall),
      null, 0, { actor, turnId: stored.turnId });
    if (stored.fallback !== null) context = context.withFallback(stored.fallback);
    await this.#turn(session, '', stored.tools, context, [], undefined, { ...this.#observerStepping(context), runId, locked: true, afterTool: target });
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
    const rowUsed = resumed === null || rowClosed ? 0 : Math.max(resumed.stepsUsed === 'invalid' ? 0 : resumed.stepsUsed ?? 0, approvalRunSteps(rows) ?? 0);
    // G-409 (carried from 0.11.x #95): an empty send with no run context
    // CONTINUES the turn at the transcript tail, paused or not, so it starts
    // from the model steps that turn has taken (turnSteps(), capped at the
    // ceiling): no number of empty sends takes a turn past its step budget.
    const turnUsed = continues ? Math.min(turnSteps(rows), RunBudgets.allowance({ ...facts, used: 0 }).ceiling) : 0;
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
  async #startRunner(session: Session, runId: string, prompt: string, mode: AgentMode, run: RunContext, membership: TreeMembership, context: RunContext, start: { mode: string | null; host: RunContext | null; fence: RunWriteFence | null }, runnerBinding: ModelBinding | null, savedRefs: ChildRefs, holdTtl: number): Promise<RunnerStart> {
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
      const committed = await session.rememberChildStart(runnerBinding, membership.depth, own.ceiling,
        { runId, steps: own.own_left, at: now }, holdTtl, refs, start.mode,
        async () => (await pendingState(session, (await session.thread().readerRows()))) === 'answerable', fence);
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

      return { run: planned.run, facts, readSteps: readSteps ?? run.ledger.steps, treeLeft: tree?.steps ?? null, planLeft: planned.planLeft, refs, recorded: runnerBinding !== null, undo };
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
      const reader = this.#reader(view.agent, mode, names);
      const detailed = await this.#resolveForTurn(reader === null ? names : names.filter((name) => name !== 'skill_read'), view, resume, mode.tools);
      const tools = new Map([...detailed].map(([name, entry]) => [name, entry.tool]));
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
   * and the caller's narrowing applies. Either way it reads only the mode's
   * own skills.
   */
  #reader(agent: string | null, mode: AgentMode, names: readonly string[]): HarnessTool | null {
    if (this.#skills === undefined) return null;
    if (agent === null ? mode.skills.length === 0 : !(mode.tools.includes('skill_read') && names.includes('skill_read'))) return null;

    return this.#skills.readerTool(mode.skills);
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

    return yield* channel.drain(() => this.#holdingTurnLock(session, (live) =>
      this.#turn(live, prompt, toolNames, context, additionalContent, undefined, { tagger, locked: true, watchPlan: true })));
  }

  /**
   * Answer pending approvals and continue the run AS IT HAPPENS (G-284).
   *
   * The list is checked when this is called, so a malformed one is refused
   * before anything is recorded. Everything else happens when the stream
   * starts, UNDER THE SESSION LOCK held for the whole turn: the decisions are
   * written to the thread by the same code as `recordApproval()`, before any
   * tool runs or any provider is called; one `decision_recorded` step is
   * yielded per decision; then the run continues as `streamSteps()` does. A
   * stream dropped after it started has still recorded every decision, and
   * streaming the same decision again is refused with `approval_not_pending`,
   * since that approval is no longer pending. A decision for an id the run
   * never issued is refused the same way, inside the lock, before anything is
   * recorded or sent (G-354). A stream that cannot take the lock fails with
   * `session_locked` and records nothing.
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
   * Record a person's decision, as `recordApproval()` does, under the session
   * lock with this session's agent's `lock_ttl` / `lock_wait`.
   *
   * `recordApproval()` and `recordDecisions()` take the same lock with fixed
   * values (300 s / 30 s). The lock is not re-entrant: a caller already holding
   * it is refused with `session_locked` once the wait runs out, and nothing is
   * recorded. Nothing runs until the next `send()`. Authorize before calling.
   */
  async decide(session: Session, approvalId: string, approved: boolean, reason: string | null = null): Promise<void> {
    await writeDecisionsLocked(
      session,
      assertDecisions([{ approvalId, approved, reason }]),
      this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS,
      this.#setting(session, 'lock_wait') ?? RESOLUTION_WAIT_SECONDS,
    );
  }

  async *#continueSteps(
    session: Session,
    decisions: readonly ApprovalDecision[],
    context: RunContext | undefined,
  ): AsyncGenerator<RunStep, AgentResponse, undefined> {
    const channel = new StepChannel();

    return yield* channel.drain(() => this.#holdingTurnLock(session, async (live) => {
      // Read inside the lock, so the run it names cannot change underneath.
      const parked = await this.#parkedRun(live);

      // DURABLE FIRST, through the one writer every decision path uses, and
      // before any tool or provider call. A plan the decisions wrote is noted
      // (G-360): this stream opens with it even when the decision ended it, or
      // the reader would never learn that a draft was rejected.
      let decidedPlan = false;
      const capture = live.planService()?.watch(live.key(), () => { decidedPlan = true; }) ?? (() => {});
      try {
        // A resume another run on the session is still live for is refused
        // (run_live) BEFORE its decisions are recorded (G-472 F1).
        await live.refuseWhileRunLive(this.#clock());
        await writeDecisions(live, decisions, context);
      } finally {
        capture();
      }

      const tagger = this.#tagger(context, channel, parked?.lastSeq ?? 0);
      const execution = executionContext(context);
      const runId = parked?.id ?? randomUUID();
      tagger.bind(live.key(), runId, execution?.parentRunId ?? null, execution?.rootRunId ?? runId);
      const unwatch = await this.#watchPlan(live, tagger, decidedPlan);

      try {
        // Each decision AS GIVEN, as the PHP reference streams it; what the
        // thread recorded (a repeated-id step's as denials) is in its rows.
        for (const decision of decisions) {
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
    }));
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
   * `lock_ttl` / `lock_wait`, noting (heldLocks) that this turn holds it and
   * with which settings: a decision a tool records on its own session while
   * the lock is held waits the CONFIGURED lock_wait, never a fixed one
   * (round 16, item 6).
   */
  async #holding<T>(session: Session, callback: (live: Session) => Promise<T>): Promise<T> {
    const ttl = this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS;
    const wait = this.#setting(session, 'lock_wait') ?? RESOLUTION_WAIT_SECONDS;
    return await session.lock(
      (live) => heldLocks.run([...(heldLocks.getStore() ?? []), { key: session.key(), ttl, wait }], () => callback(live)),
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
    // The claims this turn's own tools make are its own.
    return trackingClaims(() => inOwnTurnScope(() => withThreadSnapshots(() => this.#turnIn(session, prompt, toolNames, context, additionalContent, schema, stepping))));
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
    // A cancelled run never resumes (G-285): refused before it begins, with
    // nothing written and no provider called.
    if (await session.resumesCancelledRun(prompt)) throw HarnessError.runCancelled();
    // The run an empty-prompt turn continues, read before this run begins
    // (G-285): a cancel written for it while this turn waited on the session
    // lock must stop this turn too. Null for a new prompt.
    const resumedFrom = prompt === '' ? (await session.run())?.id ?? null : null;
    // No turn while the last one waits on a tool, before any run
    // row. Calls whose deadlines have all passed settle as expired first.
    await assertNotAwaitingTool(session, () => this.pendingNow(), () => this.leaseNow(), this.pendingCancelled(session));
    // A runner start runs in the mode the runner names; it is written on the
    // child only once the start has committed (G-387 round 7).
    const start = context != null && RunTrees.contextKind(context) === 'runner' ? RunStarts.startOf(context) : null;
    const mode = this.#modes.forAgent(session.agent).resolve(start?.mode ?? await session.mode());
    // G-391.3: the mode's blank end_turn limit, lowered (never raised) by
    // what the session asked for. A run asking for more is refused here,
    // before a run exists and before any request.
    const blank: BlankSettings = { limit: BlankTurns.limitFor(mode.blankContinuations, await session.blankContinuations()), text: mode.continuationText };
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
    const savedRefs: ChildRefs = (await session.childRefs()) ?? { tree: tail?.tree ?? null, planLedger: tail?.planLedger ?? null };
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
    const route = bindingRoute(RunTrees.bindingContextKind(execution), execution?.binding != null, savedBinding !== null, (await session.childRefs()) !== null);
    if (route.binding === 'refused') throw HarnessError.childBindingMissing();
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
      const afterTool = stepping?.afterTool;
      const taken = await session.takeRunLease(runId, holdTtl, clock(), prompt === '' && started === null, clock, parentFence,
        afterTool === undefined ? null : { guard: () => stillResumable(session, afterTool) });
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
      if (steps !== undefined && stepping?.watchPlan === true) unwatchPlan = await this.#watchPlan(session, steps);
      // A runner start wrote the child's mode with its records (b).
      // A runner start's run is provisional until its task row (round 9).
      await session.beginRun(runId, mode.name, provider, model, membership.tree, membership.depth, started !== null,
        { parentRunId: run.parentRunId, rootRunId: run.rootRunId, turnId: context?.turnId ?? null },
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
    this.#runMetadata.set(runId, { actor: run.actor ?? context?.actor ?? null, turnId: run.turnId ?? context?.turnId ?? null });
    // G-285: this run watches its durable cancel flag on its tree's ledger,
    // and the flag of the run it continues, for as long as it runs here.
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
        const reader = this.#reader(session.agent, mode, names);
        const resolved = new Map([...(await this.#resolveForTurn(reader === null ? names : names.filter((name) => name !== 'skill_read'), session, resuming, mode.tools))].map(([name, entry]) => [name, entry.tool]));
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
      // A NEW prompt resumes no recorded decisions: with no step to take it
      // is refused before anything is recorded. Only a resume (an empty
      // prompt) left no step acts on its decisions without a model step.
      // A runner start that committed is never refused here: its loop's
      // step gate stops it, with its task recorded.
      if (started === null && prompt !== '' && allowance.acts_without_step) {
        const planIsZero = allowance.plan_left === 0 && allowance.own_left > 0 && allowance.tree_left !== 0;
        throw planIsZero
          ? new HarnessError(PLAN_BUDGET_EXHAUSTED, 'This plan step may not proceed (plan_budget_exhausted): the shared plan budget has nothing left for it.')
          : HarnessError.runNotPermitted('This run may not start: its step budget has nothing left (its own ceiling, its run tree or a cost budget is spent).');
      }
      // A new message supersedes the paused step (below): its approved scope
      // does not narrow the new turn's tools.
      const scoped = scope !== null && !(started === null && prompt !== '');
      // The reader this run's own pipeline put in the offer (G-391.4): a
      // session with no agent gets it from its mode's skills, not its tools.
      const ownReader = session.agent === null && this.#reader(null, mode, []) !== null;
      if (scoped) {
        // A2 (round 18): every tool the resumed step's requests name (approved,
        // denied or unanswered) is gated for this whole run, the resolution
        // and the continuation alike: PERSON-gated when the step had no
        // trusted offer (a host's step, or an older worker's), so a denied
        // tool is never called again without a new person's approval; gated
        // as the mode gates under a trusted offer, so a person-gated call it
        // parked (in a step whose offer may leave the tool ungated) is
        // resolved and continued under a gate.
        if (started === null && prompt === '') {
          this.#resumeGates.set(runId, scope.legacy
            ? { person: new Set(scope.requested), ordinary: new Set() }
            : { person: new Set(), ordinary: new Set(scope.requested) });
        }
        if (scope.legacy) console.warn('Pending approval has no valid stored tool scope; offering the requested tools only.');
        offered = offered.filter(tool => scope.names.includes(tool.name)
          && (mode.tools.includes('*') || mode.tools.includes(tool.name) || planApprovalGate(tool) !== null
            || (ownReader && tool.name === 'skill_read')));
      }
      // G-391.4: the tools the mode's skills declare are held back from the
      // resolved offer until a skill_read of the skill succeeds in this run.
      const toolOffer = new ToolOffer();
      offered = toolOffer.settle(offered, this.#declared(mode), scoped);
      const called: string[] = [];

      // The tools this turn calls run inside it: a subagent tool reads the
      // turn's own run context from here (see activeTurn()). That includes a
      // call a person approved, run below before the model is called again:
      // outside this scope an approved subagent would run in no tree, at the
      // depth and on the budget of the context the host wired its tool with.
      const turn = run;
      return await activeTurns.run({ sessionKey: session.key(), runId, run: turn, fence: runFence, renew: renewLease }, async () => {
        // A RESUME (an empty prompt) acts on the decisions recorded since the
        // run stopped, before any model call, so the results land after the
        // calls they answer. A new prompt supersedes the step instead
        // (DECISION B, below). Never in a run tree that was
        // cancelled, nor under a context whose time is spent: an approved
        // call does not run after its tree was stopped or its time ran out
        // (the loop then stops the run before any model step), and the
        // decisions are left recorded for a later resume that can act.
        //
        // A RUNNER START acts on none of them (G-387 round 9): its gate only
        // lets it start onto approvals nobody could answer, and a decision
        // recorded on one since (or while an earlier binding was alive) is
        // not this delegation's to act on. Its task row ends them: each
        // pending call is recorded as not run, in the same write as the task.
        const outOfTime = turn.budget.maxSeconds !== null && turn.ledger.elapsedSeconds() >= turn.budget.maxSeconds;
        const ended = started !== null ? await this.#endApprovals(session, mode, runId, steps) : null;
        // A NEW message supersedes the paused step (DECISION B, G-387 round
        // 13, as the PHP reference does): each of its open calls is denied,
        // whatever was decided on it, so nothing from it runs and no later
        // decision is accepted for it. The denial is written in the SAME
        // write as the user row (below; G-404), never before it on its own.
        // Only a resume (an empty prompt) acts on recorded decisions.
        // A thread an older harness wrote may hold an earlier step it left
        // superseded and unanswered: answered once, first (0.11.x shape).
        if (started === null) await this.#answerReplacedSteps(session, mode, runId, stepping?.locked === true);
        const cancelRequested = (): Promise<boolean> => turn.ledger.cancelRequested();
        if (started === null && prompt === '' && !(await cancelRequested()) && !turn.ledger.cancelled && !outOfTime) offered = await this.#resolveApprovals(session, mode, offered, runId, called, scope?.legacy === true, cancelRequested, steps, stepping?.locked === true, toolNames, toolOffer);

        if (prompt !== '') {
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
          // run's lock.
          await recordingInRun(runId, () => thread.record([...(ended?.rows ?? []), message], runId, started === null ? { supersede: true } : {}));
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

        return this.#loop(session, mode, turn, runId, provider, model, offered, called, systemPrompt, blank, schema, steps, stored.length, context?.fallback ?? null, toolOffer);
      });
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
        this.#events?.emit({
          type: 'run.failed',
          runId,
          sessionKey: session.key(),
          failure,
          steps: run.ledger.steps,
          at: new Date().toISOString(),
          ...tag,
        });
      }

      throw error;
    } finally {
      unwatchCancel();
      this.#resumeGates.delete(runId);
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
      this.#releases.delete(runId);
      this.#runMetadata.delete(runId);
    }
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
    systemPrompt: string,
    blank: BlankSettings,
    schema?: Readonly<JsonObject>,
    steps?: RunStepTagger,
    history = Number.POSITIVE_INFINITY,
    runFallback: readonly FallbackBinding[] | null = null,
    toolOffer?: ToolOffer,
  ): Promise<AgentResponse> {
    const thread = session.thread();
    // What the next request offers: the run's resolved offer, less the tools
    // its mode's skills hold back until read (G-391.4).
    let offered: readonly HarnessTool[] = initialOffer;
    // Whether this run took its one extra step for late input (G-391.4).
    let continued = false;
    let text = '';
    let finishReason = 'stop';
    // Its sequential fallback, priced before the first call.
    const plan = this.#fallbackPlan(session, mode, provider, model, runFallback);
    // Blank end_turn continuations this run has taken (G-391.3).
    let blankContinued = 0;

    for (;;) {
      // G-285: a person's cancel, from this process or another, is read
      // before every model step (one step per provider request), and wins
      // over any budget stop.
      if (await run.ledger.cancelRequested()) throw HarnessError.runCancelled();

      // BEFORE the step, never after. Checking afterwards means the step that
      // broke the limit has already been paid for.
      const exhausted = run.ledger.exhaustion(run.budget);

      if (exhausted !== null) {
        return await this.#finish(session, runId, called, 'budget_exhausted', text, run, exhausted, true, { continued: blankContinued, empty: false });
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
      if (parkedSince(sent, history)) throw HarnessError.parkedElsewhere();

      // Renewed before every model step (round 18): a run that lost its
      // lease takes no further step, and delivers nothing.
      await this.#leases.get(runId)?.();
      // THE STEP BOUNDARY (G-391.4): after the step's tool results, right
      // before the request. A skill this run read brings its held-back tools
      // in; nothing outside the run's resolved offer can.
      if (toolOffer !== undefined) offered = this.#activate(session, runId, run, toolOffer, offered);
      // Then a person's injected messages, recorded as theirs before the
      // request that carries them. Not on a structured turn: its entries
      // wait for the next text turn.
      const delivered = schema === undefined && await this.#deliver(session, runId, run);
      // Proved again after a delivery and before the request: a run that
      // lost its lease meanwhile sends nothing.
      if (delivered) await this.#leases.get(runId)?.();
      const request = delivered ? await thread.readerRows() : sent;

      steps?.stepStart();
      // One attempt at a time. A plan with an empty chain changes
      // nothing: one call, its failure thrown as before.
      const attempted: FallbackBinding[] = [];
      const ownBinding = bindingOf(provider, model);
      let rows = request;
      let response: LlmResponse;
      for (;;) {
        const binding = plan?.current ?? null;
        if (binding !== null) attempted.push(binding);
        const replay = requestView(rows);
        // Whoever answers this attempt: another binding's own content never
        // travels to it, with or without a chain: a mark names the step's answerer.
        const target = binding ?? ownBinding;
        try {
          response = await this.#client({
            systemPrompt,
            // The conversation as this binding may receive it: another
            // binding's own content never travels.
            messages: portableRows(replay, target, plan?.primary ?? ownBinding),
            tools: offered,
            provider: binding?.provider ?? provider,
            model: binding?.model ?? model,
            // A provider's options go only to that provider.
            providerOptions: plan === null || binding!.provider === plan.primary.provider ? mode.providerOptions : {},
            ...(run.budget.maxOutputTokensPerCall === null ? {} : { maxOutputTokens: run.budget.maxOutputTokensPerCall }),
            ...(schema === undefined ? {} : { schema }),
          });
        } catch (failure) {
          if (plan === null) throw failure;
          // Every attempt is a model step to the ledger: a fallback never
          // resets a step or cost budget. A failed call is charged what the
          // client says it cost (`costUsd` on the error), nothing otherwise.
          run.ledger.recordSteps(1);
          const spent = failedCost(failure);
          if (spent !== null) run.ledger.recordCost(spent, session.agent);
          if (await this.#fallBack(session, runId, run, plan, failure, attempted, rows) === null) throw failure;
          // The next attempt is admitted like the first: a newer step parked
          // on the session stops it, and so does the agent's ceiling.
          rows = await thread.readerRows();
          const parkedAt = pausedStepIndex(rows);
          if (parkedAt !== null && parkedAt >= history && isToolStep(rows[parkedAt]) && pendingApprovalIds(rows).length > 0) throw HarnessError.parkedElsewhere();
          if (session.agent !== null && ceiling !== null) run.ledger.assertAgentCeiling(session.agent, ceiling);
          // Renewed before every attempt, as before every model step: a run
          // that lost its lease makes no further attempt.
          await this.#leases.get(runId)?.();
          continue;
        }
        if (plan !== null) {
          plan.current = binding!;
          this.#limitWindows.observe(binding!, response.rateLimits ?? [], false, null, this.#baseUrl(binding!.provider));
        }
        break;
      }

      run.ledger.recordSteps(1);
      run.ledger.recordCost(response.costUsd ?? null, session.agent);
      // Which binding answered the step, on the row, only when the run has a
      // chain: rows are unchanged for everyone not using fallback. A mark the
      // client sent itself is never kept.
      const answered = plan === null ? null : attempted.at(-1)!;
      if (response.additionalContent !== undefined && Object.hasOwn(response.additionalContent, ANSWERED_BY)) {
        const { [ANSWERED_BY]: _forged, ...rest } = response.additionalContent;
        response = { ...response, additionalContent: rest };
      }
      if (answered !== null) response = { ...response, additionalContent: { ...(response.additionalContent ?? {}), [ANSWERED_BY]: answered.toJSON() } };
      text = response.text;
      finishReason = response.finishReason;

      // A client can hand back arguments it could not parse. Such a call is
      // recorded with none, asks nobody and runs nothing: the model is told.
      const unusable = new Set<LlmToolCall>();
      // A call is refused, too, when the provider item it is read from carries
      // arguments core refuses (G-494): the stored row says so, so it never runs.
      const received = responseToolCalls(response.toolCalls);
      const refusedByItems = sealedCalls(
        received.map((call) => ({ id: call.id, result_id: call.resultId ?? null, arguments: call.arguments as unknown })),
        isJsonObject(response.additionalContent) ? response.additionalContent as JsonObject : null,
      ).refused;
      const toolCalls = received.map((call, at) => {
        const usable = refusedByItems.has(at) ? null : usableArguments(call.arguments);
        if (usable !== null) return usable === call.arguments ? call : { ...call, arguments: usable };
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
      // The host policy is read per call, never cached for the run, so a
      // replacement applies from the next call (G-326).
      const autoAllowed = new Set<LlmToolCall>();
      const gated: LlmToolCall[] = [];
      for (const call of failedFinish === null ? toolCalls : []) {
        if (unusable.has(call)) continue;
        const tool = offered.find((candidate) => candidate.name === call.name);
        // A plan tool gates itself (G-360), in place of the mode's list and
        // the host policy: neither can ask about it or let it through.
        const own = planApprovalGate(tool);
        if (own !== null) {
          // The host's call policy first: a call it forbids records nothing,
          // asks no one, and is refused by the authorizer when it runs.
          const authorized = this.#authorizer === undefined || tool === undefined
            ? true : await this.#authorizer.allowsCall(session, tool, call.arguments);
          if (await own(call.arguments, authorized)) gated.push(call);
          continue;
        }
        const resumeGate = this.#resumeGates.get(runId);
        const personGated = resumeGate?.person.has(call.name) === true;
        if (!personGated && resumeGate?.ordinary.has(call.name) !== true && !mode.needsApproval(call.name)) continue;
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
      const answering = schema !== undefined && toolCalls.length === 0;
      const metadata: JsonObject | undefined = answering
        ? { ...(response.additionalContent ?? {}), structured: response.structured ?? null }
        : (response.additionalContent as JsonObject | undefined);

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
      // G-391.3: a step that ended cleanly with nothing in it. Kept, and
      // flagged beside the message for audit, in the runtime's own write:
      // thread.ts honours the mark only on a row the runtime wrote.
      const blankStep = failedFinish === null && BlankTurns.isBlank(finishReason, response.text, toolCalls, response.additionalContent,
        schema === undefined ? undefined : (response.structured ?? null));
      if (blankStep) row[BlankTurns.ROW_BLANK] = true;
      if (requests.length > 0) {
        row.harness_tool_names = offered.map(tool => tool.name);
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
        steps?.stepFinish(response.text, blankStep);
        continue;
      }

      if (toolCalls.length === 0) {
        steps?.stepFinish(response.text, blankStep);
        if (blankStep) {
          // G-285: a cancel wins over a continuation. Then the bound, then
          // every budget (steps, time, cost): every continuation is a real step.
          // Cancel FIRST, before the bound and the step budget: the run ends
          // as a cancelled run ends at any step boundary today (the pre-step
          // gate's stop), never as a plain `empty`, and takes no continuation.
          if (await this.#cancelWaiting(run)) {
            const finished = await this.#finish(session, runId, called, 'budget_exhausted', text, run, run.ledger.exhaustion(run.budget), true, { continued: blankContinued, empty: false });

            return schema === undefined ? finished : { ...finished, structured: null } as StructuredAgentResponse;
          }
          // Every budget, not only steps (as the late-input step reads it): a
          // run with no time or money left writes no continuation it would
          // never send.
          if (blankContinued < blank.limit && run.ledger.exhaustion(run.budget) === null) {
            // The text is the mode's constant, never anything from the turn.
            const continuation: JsonObject = {
              type: 'user',
              content: blank.text,
              [BlankTurns.ROW_ORIGIN]: 'harness',
              [BlankTurns.ROW_REASON]: BlankTurns.REASON,
            };
            // Written only while the blank row is still the thread's LAST row,
            // decided inside the thread lock. A row another writer recorded
            // since (a host, a tool's own send, another run) is never followed
            // by the harness's own user row, which would supersede a step it
            // parked and deny its calls: nothing is written.
            const blankAt = recordedStep?.position;
            const written = await recordingInRun(runId, () => thread.record([continuation], runId, {
              build: (stored) => (blankAt !== undefined && stored.length === blankAt ? [continuation] : []),
            }));
            if (written.length > 0) {
              blankContinued += 1;
              this.#announceContinued(session, runId, run, blankContinued, blank.limit);
              // The next step passes every pre-step gate (cancel, steps, time, cost).
              continue;
            }
            // Nothing written: the model is NOT asked again, so a writer that
            // lands a row after every blank step never takes the run past
            // 1 + limit requests for blank answers. A newer step waiting on
            // approval stops the run as the pre-step gate stops it; anything
            // else ends it EMPTY below.
            if (parkedSince(await thread.readerRows(), history)) throw HarnessError.parkedElsewhere();
          }
          // EMPTY: never a clean stop, and for a structured turn no document
          // and no schema check on the blank text.
          const finished = await this.#finish(session, runId, called, RunOutcome.legacyFinish(finishReason, true), text, run, null, true, { continued: blankContinued, empty: true });

          return schema === undefined ? finished : { ...finished, structured: null } as StructuredAgentResponse;
        }
        if (schema !== undefined) {
          // Recorded first, then checked: the exchange happened either way, and
          // a failure here fails the run through the caller's catch.
          this.#assertDocument(schema, response);
        }

        const finished = await this.#finish(session, runId, called, finishReason, text, run, null, true, { continued: blankContinued, empty: false });

        if (schema === undefined) return finished;

        const structured: StructuredAgentResponse = { ...finished, structured: response.structured as JsonValue };

        return structured;
      }

      // The calls that need nobody run now, as in the reference, and their
      // results are recorded even when the step then stops for a person.
      // Each with its position among the step's calls.
      const results: { entry: ToolResultEntry; at: number; started: boolean }[] = [];
      const positionOf = (call: LlmToolCall): number => toolCalls.indexOf(call);
      const stepIndex = recordedStep === undefined ? -1 : recordedStep.position - 1;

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
      const ungated = toolCalls.filter((candidate) => !gated.includes(candidate) && !unusable.has(candidate));
      // The calls of this step that went pending.
      const inStep: InStep = { session, runId, parentRunId: run.parentRunId, ledger: run.ledger, opened: [] };
      let runnable = new Set<LlmToolCall>(ungated);
      if (ungated.length > 0 && recordedStep !== undefined) {
        const open: LlmToolCall[] = [];
        try {
          await recordingInRun(runId, () => thread.record([toolResultRow([])], runId, {
            build: (rows) => {
              const answered = answeredCalls(rows, stepIndex);
              open.length = 0;
              for (const call of ungated) if (answered[positionOf(call)] === false) open.push(call);
              return open.map((call) => startedRow(call, null, recordedStep.position));
            },
          }));
        } catch (error) {
          try {
            await recordingInRun(runId, () => thread.record([toolResultRow([])], runId, {
              build: (rows) => {
                const answered = answeredCalls(rows, stepIndex);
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

      for (const call of toolCalls.filter((candidate) => !gated.includes(candidate))) {
        const at = positionOf(call);
        if (unusable.has(call)) {
          const entry = toolResultEntry(call, `Not run: the arguments for ${call.name} are not a JSON object.`);
          steps?.toolResult(call.id, entry.result, { ok: false, code: 'tool_failed', refused: false });
          results.push({ entry, at, started: false });
          continue;
        }
        // Answered since the step (replaced): its one outcome stands, and it never runs.
        if (!runnable.has(call)) continue;
        // Checked again before EACH call (round 18, Lane C A19), read under
        // the thread lock: a row written while an earlier call of the batch
        // ran may have answered this one, and the first outcome stands. Its
        // started row is then answered by that row: the call never runs.
        if (stepIndex !== -1 && stepAnswers(await thread.settledReaderRows(), stepIndex)[at] === 'result') continue;
        // G-285: read immediately before each call, so a cancel during one
        // call refuses the next one in the same step. A call already running
        // is never interrupted. Its started row is written, so its outcome
        // is this refusal, recorded with the step's results.
        if (await run.ledger.cancelRequested()) {
          const entry = toolResultEntry(call, CANCELLED_TOOL_RESULT);
          steps?.toolResult(call.id, entry.result, REFUSED_CALL);
          results.push({ entry, at, started: true });
          continue;
        }
        if (autoAllowed.has(call)) {
          // Checked again at the moment it would run: a revoke since the step
          // began refuses it rather than letting the old answer stand.
          const tool = offered.find((candidate) => candidate.name === call.name);
          if (tool === undefined || !this.#toolPolicy.allows(tool)) {
            this.#toolDecision('tool_denied', session, runId, call, tool, 'policy');
            const entry = toolResultEntry(call, 'Not run: this call needs approval, and the tool policy no longer allows it.');
            steps?.toolResult(call.id, entry.result, REFUSED_CALL);
            results.push({ entry, at, started: true });
            continue;
          }
          this.#toolDecision('tool_auto_allowed', session, runId, call, tool, 'policy');
        }
        called.push(call.name);
        const invoked = await this.#invoke(offered, call, inStep, toolOffer);
        steps?.toolResult(call.id, invoked.entry.result, invoked.outcome);
        // A pending call's result is recorded when it settles, never now.
        if (invoked.pending !== true) results.push({ entry: invoked.entry, at, started: true });
      }

      if (results.length > 0) {
        // Built in the thread lock: a started call's result always, any
        // other call's outcome only while it still has none (a superseding
        // write may have denied it since), so every call keeps exactly one.
        await recordingInRun(runId, () => thread.record([toolResultRow([])], runId, {
          build: (rows) => {
            const answered = stepIndex === -1 ? [] : answeredCalls(rows, stepIndex);
            const own = results.filter(({ at, started }) => started || answered[at] !== true).map(({ entry }) => entry);
            return own.length === 0 ? [] : [forStep(toolResultRow(own))];
          },
        }));
      }

      // After the results, as core yields them: the calls that ran, then the
      // ones waiting on a person.
      for (const request of requests) steps?.approvalRequest(request.approval_id, request.tool_call_id);
      steps?.stepFinish(response.text);

      // A call went pending. The run holds its step and takes no
      // further model step, unless every such call already settled.
      if (inStep.opened.length > 0) {
        const awaiting = await this.#holdStep(session, runId, run, recordedStep?.position ?? 0, inStep, called, text, offered, schema !== undefined, blankContinued);
        if (awaiting !== null) return awaiting;
      }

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
        if (pausedStepIndex(after) !== stepIndex) {
          const stopped = unresolvedApprovalIds(after).length > 0 ? 'parked_elsewhere' : 'replaced';
          return await this.#finish(session, runId, called, stopped, text, run, stopped, false, { continued: blankContinued, empty: false });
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
          ...RunOutcome.ofRun('awaiting_approval', false),
          providerStopReason: null,
          blankContinuations: blankContinued,
          empty: false,
          pendingApprovals: gated.flatMap((call, index) => (waiting.includes(requests[index]!) ? [{
            id: requests[index]!.approval_id,
            toolCallId: call.id,
            tool: call.name,
            arguments: call.arguments,
          }] : [])),
          stoppedBecause: null,
          awaitingTool: [],
          injectionsCarried: (await session.pendingInjections()).length,
          // Still paused (checked above), nothing undecided: decided, waiting for a resume.
          decidedAwaitingResume: waiting.length === 0,
        };
      }
    }
  }

  /**
   * What a resume needs to run as the held run would have, or null
   * when that cannot be stored faithfully and the resume is the host's: a
   * structured turn (its schema is the caller's), a subagent child or any run
   * below the root (its parent decides), a run under a model binding, a
   * run tree reference or a plan's shared budget, or a run already cancelled.
   */
  #resumeContext(runId: string, run: RunContext, offered: readonly HarnessTool[], structured: boolean, agent: string | null): JsonObject | null {
    if (structured || run.parentRunId !== null || run.depth !== 0 || run.binding !== null || this.#childRefs.has(runId) || run.ledger.cancelled) return null;
    const allowance = RunTrees.allowanceOf(runId);
    if (allowance !== null && allowance.plan_left !== null) return null;
    const ledger = run.ledger;
    return {
      tools: offered.map((tool) => tool.name),
      max_steps: run.budget.maxSteps,
      max_cost_usd: run.budget.maxCostUsd,
      max_seconds: run.budget.maxSeconds,
      max_output_tokens_per_call: run.budget.maxOutputTokensPerCall,
      steps_used: ledger.steps,
      cost_usd: ledger.costUsd,
      unmetered_runs: ledger.unmeteredRuns,
      started_at: Math.floor(Date.now() - ledger.elapsedSeconds() * 1000),
      // Who the turn ran as, for the host to read: never read back, a resumed
      // turn runs as whoever settled its last call.
      actor: this.#runMetadata.get(runId)?.actor ?? run.actor,
      turn_id: this.#runMetadata.get(runId)?.turnId ?? run.turnId,
      fallback: run.fallback === null ? null : run.fallback.map((binding) => binding.toJSON()),
      agent_spend: agent === null ? null : { cost_usd: ledger.agentCostUsd(agent), unmetered_runs: ledger.agentUnmeteredRuns(agent) },
    };
  }

  /**
   * Hold a step whose calls went pending: each call is now
   * `pending` with its tool call id; the session's live claims become
   * `held`; the run's status is `awaiting_tool` and `run.awaiting_tool` is
   * emitted (never `run.finished`). Null when every call already settled
   * (completed while the step ran): its results are written and the step
   * goes on as any other.
   */
  async #holdStep(session: Session, runId: string, run: RunContext, position: number, inStep: InStep, called: readonly string[], text: string, offered: readonly HarnessTool[], structured: boolean, blankContinuations = 0): Promise<AgentResponse | null> {
    const resume = this.#resumeContext(runId, run, offered, structured, session.agent);
    const awaiting = await session.changePendingTools(async (record) => {
      if (record === null || record.run_id !== runId) return { record: undefined, value: [] as AwaitingTool[] };
      const calls = recordCalls(record);
      for (const opened of inStep.opened) {
        const entry = calls.find((call) => call.id === opened.nonce);
        if (entry === undefined) continue;
        entry.tool_call_id = opened.call.id;
        if (entry.status === 'starting') entry.status = 'pending';
      }
      record.step_position = position;
      record.resume = resume;
      if (calls.every(callSettled) && !(await callsCancelled(session, record))) {
        await settleRecord(session, record, () => this.pendingNow());
        return { record: null, value: [] as AwaitingTool[] };
      }
      const waiting = calls.filter((call) => !callSettled(call) && typeof call.tool_call_id === 'string').map((call) => ({
        toolCallId: call.tool_call_id as string,
        toolName: typeof call.tool_name === 'string' ? call.tool_name : '',
        deadlineAt: deadlineOf(call),
        handle: typeof call.handle === 'string' ? call.handle : null,
      }));

      return { record, value: waiting };
    }, runId);
    if (awaiting.length === 0) return null;
    const deadlineAt = Math.min(...awaiting.map((call) => call.deadlineAt));
    // The claims THIS run made on the session's own list wait with it:
    // never reclaimed, never lease-expired, until the latest of its pending
    // calls' deadlines. A claim anyone else holds is not this run's to hold.
    // The run's own write, fenced by its lease: a run that lost it holds
    // nothing, and its claims run out with their own lease.
    const holdFence = session.runFence(runId);
    if (holdFence === null) throw HarnessError.sessionLockLost();
    await session.tasks({ now: () => this.pendingNow() }).holdClaimed(runId, awaiting[0]!.toolCallId, Math.max(...awaiting.map((call) => call.deadlineAt)), claimsOfThisTurn(), holdFence);
    await session.awaitTool(runId, called);
    // Cancelled while its step ran (the durable cancel of a running run): the
    // cancel lock turned its end `cancelled`. Its calls settle now, as
    // cancelled, and it never resumes; the caller's catch announces
    // run.cancelled instead of run.awaiting_tool, as for any cancelled end.
    if (await session.runWasCancelled(runId)) {
      await session.changePendingTools(async (record) => {
        if (record === null || record.run_id !== runId || record.cancelled === true) return { record: undefined, value: null };
        dueCalls(record, this.pendingNow(), await callsCancelled(session, record));
        const settledNow = await settleIfDone(session, record, () => this.pendingNow(), this.pendingCancelled(session));

        return { record: settledNow.record, value: null };
      });
      throw HarnessError.runCancelled();
    }
    try {
      await this.#releases.get(runId)?.();
    } catch {
      // The hold stays and only over-charges until it expires.
    }
    this.#events?.emit({
      type: 'run.awaiting_tool',
      sessionKey: session.key(),
      runId,
      parentRunId: run.parentRunId,
      rootRunId: run.rootRunId,
      toolCallIds: awaiting.map((call) => call.toolCallId),
      deadlineAt,
      at: new Date().toISOString(),
      ...(session.agent === null ? {} : { harnessAgent: session.agent }),
    });
    return {
      runId,
      text,
      steps: run.ledger.steps,
      toolCalls: called,
      finishReason: 'awaiting_tool',
      ...RunOutcome.ofRun('awaiting_tool', false),
      providerStopReason: null,
      blankContinuations,
      empty: false,
      pendingApprovals: [],
      stoppedBecause: null,
      awaitingTool: awaiting,
      injectionsCarried: (await session.pendingInjections()).length,
      decidedAwaitingResume: false,
    };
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
   * - no decision: refused, "No approval response provided". Record every
   *   decision before resuming.
   *
   * A call that already has a result is done and never runs again, whatever
   * its decision says. The results are recorded as one tool result row holding
   * every result and decision for the turn, as the reference writes it.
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
    called: string[],
    legacyDiagnosticEmitted: boolean,
    cancelRequested: () => Promise<boolean>,
    steps?: RunStepTagger,
    alreadyLocked = false,
    requested?: readonly string[],
    toolOffer?: ToolOffer,
  ): Promise<HarnessTool[]> {
    // A read without the lock first: nearly every send() has nothing to resolve
    // and should not wait on the session lock to find that out.
    const ungatedOpen = async (live: Session): Promise<boolean> => unansweredUngatedCalls(await live.thread().readerRows(), (name) => mode.needsApproval(name)).length > 0;
    if ((await this.#unresolved(session, mode)) === null && !(await ungatedOpen(session))) return offered;

    // Then under the session lock, reading again inside it. Two workers resuming
    // the same session at once would otherwise both find the approved call with
    // no result, and both run it. The second now waits, finds the result the
    // first recorded, and runs nothing. If it cannot get the lock it throws
    // SessionLocked, and nothing runs. A streamed turn already holds that lock
    // for the whole turn, and the lock is not reentrant, so it resolves in place.
    const resolve = async (live: Session): Promise<HarnessTool[]> => {
      const work = await this.#unresolved(live, mode);

      if (work === null) {
        // Nothing gated to resolve, but the paused step has an UNGATED call
        // with no outcome (round 17): answered interrupted, once.
        await recordingInRun(runId, () => live.thread().record([toolResultRow([])], runId, { build: (rows) => ungatedAnswers(rows, mode) }));
        return offered;
      }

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
      const resolved: { entry: ToolResultEntry; at: number; started: boolean }[] = [];

      for (const [index, call] of work.calls.entries()) {
        const input = { id: call.id, name: call.name, arguments: call.arguments, resultId: call.result_id };
        // The call's OWN approval, paired by position (G-392).
        const approvalId = work.approvalIds[index];
        const decision = approvalId === undefined ? undefined : work.decisions.get(approvalId);
        const at = work.indices[index]!;

        const declared = bounded.find((tool) => tool.name === call.name);
        if (work.repeated) {
          // The step repeats a call id, so no decision can be told apart from
          // another (G-392): none of its gated calls runs, whatever was
          // decided. Marked, so the step reads settled and no later decision
          // or resume revives it, and the plan never reads it as approved.
          this.#toolDecision('tool_denied', live, runId, input, declared, 'policy');
          const entry = { ...toolResultEntry(input, REPEATED_CALL_ID_RESULT), [NOT_RUN_KEY]: REPEATED_CALL_ID, ...(approvalId === undefined ? {} : { approval_id: approvalId }) };
          steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
          resolved.push({ entry, at, started: false });
        } else if (work.unsupplied.has(at) || (!offered.some((tool) => tool.name === call.name) && (requested === undefined || requested.includes(call.name)))) {
          // A call whose tool no source supplied when its step parked (G-493)
          // is answered the same way, whatever was decided or registered since.
          // NOT OFFERED (G-472 E2, the reference's rule): a tool the mode lists
          // but no source supplies to this session, or the authorizer does not
          // offer. Answered once, here, whatever was decided, and never run: a
          // tool registered under that name later does not revive it. (A tool
          // the caller left out of THIS turn's names is supplied, only not
          // requested: an approved call to it is answered as before.)
          this.#toolDecision('tool_denied', live, runId, input, declared, 'policy');
          const entry = toolResultEntry(input, NOT_OFFERED_RESULT);
          steps?.toolResult(call.id, entry.result, { ok: false, code: 'tool_not_available', refused: true });
          resolved.push({ entry, at, started: false });
        } else if (decision?.approved === true && work.unbound.has(at)) {
          // Approved for ANOTHER call (round 15): its request is bound to a
          // tool and arguments this call does not have. Denied, fail-closed.
          this.#toolDecision('tool_denied', live, runId, input, declared, 'policy');
          const entry = toolResultEntry(input, UNBOUND_APPROVAL_RESULT);
          steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
          resolved.push({ entry, at, started: false });
        } else if (decision?.approved === true && work.unusable.has(call.id)) {
          const entry = toolResultEntry(input, `Not run: the arguments for ${call.name} are not a JSON object.`);
          steps?.toolResult(call.id, entry.result, { ok: false, code: 'tool_failed', refused: false });
          resolved.push({ entry, at, started: false });
        } else if (decision?.approved === true && work.ambiguous.has(call.id)) {
          // Stored by 0.11.0 or earlier, which wrote no marker and stored a
          // bare number or boolean as no arguments. Not run, and recorded
          // without arguments; the model is told to call again, and a new
          // call is a new approval for the person.
          const entry = toolResultEntry({ ...input, arguments: {} }, approvalExpired(call.name));
          this.#toolDecision('tool_approval_expired', live, runId, { ...input, arguments: {} }, declared, 'policy');
          steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
          resolved.push({ entry, at, started: false });
        } else if (decision?.approved === true && approvalId !== undefined && await cancelRequested()) {
          // G-285: an approved call is still a call, and a cancel that landed
          // since the turn began refuses it before it starts. Not run.
          const entry = toolResultEntry(input, CANCELLED_TOOL_RESULT);
          steps?.toolResult(call.id, entry.result, REFUSED_CALL);
          resolved.push({ entry, at, started: false });
        } else if (decision?.approved === true && approvalId !== undefined) {
          // The started row, written only while the call is still open on its
          // step: a call a superseding write already answered (it was denied
          // as replaced while an earlier call ran) never runs.
          // Renewed before an approved call starts (its started row included).
          await this.#leases.get(runId)?.();
          const start = await this.#start(thread, runId, work.position, at, input, approvalId);
          if (start === 'answered') continue;
          if (start !== true) {
            // Revoked before it started (a denial recorded since the read,
            // G-401: denial wins): not run, and that denial is its one
            // outcome, said precisely (round 17, Py run21 I3; the
            // reference's START_DENIED text).
            this.#toolDecision('tool_denied', live, runId, input, declared, 'person');
            const entry = toolResultEntry(input, START_DENIED_RESULT);
            steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
            resolved.push({ entry, at, started: false });
            continue;
          }
          this.#toolDecision('tool_approved', live, runId, input, declared, 'person');
          called.push(call.name);
          const invoked = await this.#runApproved(bounded, input, toolOffer);
          steps?.toolResult(call.id, invoked.entry.result, invoked.outcome);
          resolved.push({ entry: invoked.entry, at, started: true });
        } else {
          // Denied, or never answered: either way not approved, and refused.
          this.#toolDecision('tool_denied', live, runId, input, declared, 'person');
          const entry = toolResultEntry(input, decision === undefined ? 'No approval response provided' : (decision.reason ?? 'User denied tool execution'));
          steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
          resolved.push({ entry, at, started: false });
        }
      }

      // ONE row with the step's results, built inside the thread lock: a
      // started call's result always, any other call's outcome only while
      // that call still has none (a superseding write may have denied it
      // since it was read), so every call keeps exactly one. It names the
      // step it answers.
      const stepIndex = work.position - 1;
      await recordingInRun(runId, () => thread.record([toolResultRow([])], runId, {
        build: (rows) => {
          const answered = answeredCalls(rows, stepIndex);
          // Only what the step does not hold yet (round 15): never a copy of
          // an earlier result of the step.
          // The step's results so far come first, so an outcome sharing a
          // key with one of them (an identical duplicate call) is counted
          // beyond it, occurrence by occurrence, as the fold counts.
          // And the paused step's UNGATED calls with no outcome (round 17,
          // the reference's rule): nothing here ran them, and a host may run
          // its own: each is answered interrupted, so the next request
          // answers every call.
          const ungatedOwn = pausedStepIndex(rows) !== stepIndex ? [] : unansweredUngatedCalls(rows, (name) => mode.needsApproval(name)).map((at) => interruptedEntry(stepCalls(rows[stepIndex])[at]!));
          const own = newResults(rows, stepIndex, [...work.results, ...resolved.filter(({ at, started }) => started || !answered[at]).map(({ entry }) => entry), ...ungatedOwn]);
          // The decisions as they STAND now (round 16), never a copy read
          // before a revocation landed.
          const decisions = turnDecisions(rows);
          // A row left with no results and no decisions is not written.
          if (own.length === 0 && decisions.size === 0) return [];

          const row = toolResultRow(own, [...decisions.values()]);
          // A row that carries results names the step it answers.
          return [own.length === 0 ? row : answeringStep(row, work.position)];
        },
      }));
      return bounded;
    };

    if (alreadyLocked) return await resolve(session);

    return await this.#holding(session, resolve);
  }

  /**
   * Record the STARTED row for the call at `at` of the step at `position`
   * (round 15), only while that call is still open on its step: checked in
   * the thread lock with the write. False, with nothing written, when a
   * superseding write answered it since it was read: then it must not run.
   */
  async #start(thread: Thread, runId: string, position: number, at: number, call: LlmToolCall, approvalId: string): Promise<true | 'answered' | ApprovalDecisionEntry> {
    let revoked: ApprovalDecisionEntry | null = null;
    try {
      await recordingInRun(runId, () => thread.record([startedRow(call, approvalId, position)], runId, {
        guard: (rows) => {
          if (answeredCalls(rows, position - 1)[at] !== false) throw NOT_OPEN;
          // The approval must still STAND (round 16, TS run19 F1): a denial
          // recorded by any channel before this row revoked it, and then the
          // call does not run; that denial is its one outcome.
          const standing = turnDecisions(rows).get(approvalId);
          if (standing?.approved !== true) {
            revoked = standing ?? { approval_id: approvalId, approved: false, reason: null };
            throw NOT_OPEN;
          }
        },
      }));
      return true;
    } catch (error) {
      if (error === NOT_OPEN) return revoked ?? 'answered';
      throw error;
    }
  }

  /**
   * Answer, once, every earlier step a thread written by an older harness
   * left superseded with a gated call unanswered (unansweredReplacedSteps):
   * one replaced-step row each, in the 0.11.x shape, read again under the
   * session lock so two turns never answer one step twice.
   */
  async #answerReplacedSteps(session: Session, mode: AgentMode, runId: string, alreadyLocked: boolean): Promise<void> {
    const pending = async (live: Session): Promise<JsonObject[]> => {
      const entries: ThreadMessage[] = await live.thread().messages();
      const rows = await live.thread().readerRows();
      return unansweredReplacedSteps(
        entries.map((entry, index) => ({ position: entry.position, message: rows[index] ?? entry.message, runId: entry.runId })),
        (name) => mode.needsApproval(name),
      ).map(({ position, calls }) => replacedStepRow(position, calls));
    };
    if ((await pending(session)).length === 0) return;
    const answer = async (live: Session): Promise<void> => {
      const rows = await pending(live);
      if (rows.length > 0) await recordingInRun(runId, () => live.thread().record(rows, runId));
    };
    if (alreadyLocked) return await answer(session);
    await this.#holding(session, answer);
  }

  /**
   * The gated calls of the last tool-calling turn that have no result yet, with
   * what is needed to answer them, or null when there are none.
   */
  async #unresolved(session: Session, mode: AgentMode): Promise<{
    calls: AssistantRow['tool_calls'];
    /** Every result of the step's segment, as the replay view holds them: each occurrence, never one per call id (G-403). */
    results: ToolResultEntry[];
    decisions: Map<string, ApprovalDecisionEntry>;
    /** Each call's own approval id, by position in `calls` (G-392). */
    approvalIds: (string | undefined)[];
    /** The step repeats a tool call id: none of its gated calls may run (G-392). */
    repeated: boolean;
    scope: ReturnType<typeof approvalToolScope>;
    unusable: Set<string>;
    ambiguous: Set<string>;
    /** The step's thread position: its started rows and its result row name it (round 15). */
    position: number;
    /** Each call's index among the step's calls, by position in `calls`. */
    indices: number[];
    /** Indices (among the step's calls) of calls whose approval is bound to another call (round 15). */
    unbound: Set<number>;
    /** Indices (among the step's calls) of calls whose tool no source supplied when the step parked (G-493). */
    unsupplied: Set<number>;
  } | null> {
    // The rows as the readers take them: only the harness's own marks count.
    const rows = await session.thread().readerRows();
    // THE paused step (G-397): the one selector every decision reader uses,
    // and a step only by the one rule (G-408).
    const stored = pausedStepIndex(rows);
    if (stored === null || !isToolStep(rows[stored])) return null;
    // As placed, WITHOUT the replay's synthesised answers (an interrupted or
    // replaced result for a call with none stored): only stored results are
    // carried into the resolution row.
    const view = replayView(rows, false);
    // The same row in the replay view (which folds a 0.3.0 request row into it).
    const ordinal = rows.slice(0, stored + 1).filter((row) => row.type === 'assistant').length;
    const index = view.findIndex((row, at) => row.type === 'assistant' && view.slice(0, at + 1).filter((candidate) => candidate.type === 'assistant').length === ordinal);
    if (index === -1) return null;

    const assistant = view[index] as AssistantRow;
    // Every result row of the step's own turn (G-399), not only the first run
    // of them: what is carried into the resolution row.
    const next = view.findIndex((row, at) => at > index && row.type === 'assistant');
    // Each result as the replay view holds it, never folded by call id alone (G-403).
    const results = view.slice(index + 1, next === -1 ? undefined : next)
      .filter((row): row is ToolResultRow => row.type === 'tool_result')
      .flatMap((row) => row.tool_results);
    // From the stored rows, not the replay view: the FIRST answer to an
    // approval is the answer, as the plan reads it too.
    const decisions = turnDecisions(rows);
    // Each call paired with its OWN request by position, never by a map keyed
    // by call id, where the last request for a repeated id would decide every
    // call carrying it (G-392).
    // Results pair with calls BY POSITION (round 13), never by id: in a step
    // whose calls share an id, an ungated call's result (or the immediate
    // result of a call with unusable arguments) must not make the gated call
    // look finished, nor take its approval.
    const answeredAt = stepResultsByPosition(rows, stored);
    // A request pairs only with a call that has no result of its own: the
    // calls the step ran at once (ungated, or with unusable arguments) never
    // take an approval. (Not the mode's list: a plan tool gates itself.)
    // Only the requests this step OWNS: an approval an earlier step asked for
    // is that step's, never a copy's (G-408, TS 0.11.x #92).
    const asked = askedBefore(rows, stored);
    const requests = assistant.tool_approval_requests.filter((request) => !asked.has(request.approval_id));
    const pairing = pairStepApprovals(assistant.tool_calls, requests, (_call, position) => !answeredAt[position]);
    // Each approval's request as STORED (the view keeps only known keys): its
    // binding to the call it was asked for (round 15).
    const storedRequests = new Map(ownRequests(rows, stored).map((request) => [request.approval_id as string, request]));
    const storedCalls = stepCalls(rows[stored]);
    // A step that repeats a call id: its gated calls are open until the
    // harness settled the step.
    const settled = pairing.repeated && repeatedStepSettled(rows, stored);
    const unsupplied = unsuppliedAtPark(rows[stored]);

    // A call that has a result is DONE, whatever its decision says. A call that
    // needs nobody is not this method's to run.
    const open = assistant.tool_calls
      .map((call, index) => ({ call, approvalId: pairing.approvalIds[index], index }))
      .filter(({ call, approvalId, index }) => (approvalId !== undefined || mode.needsApproval(call.name))
        && !answeredAt[index] && !settled);
    const calls = open.map(({ call }) => call);
    const approvalIds = open.map(({ approvalId }) => approvalId);
    const indices = open.map(({ index }) => index);
    // A call its approval was not asked for (another tool or other
    // arguments under the request's call id) is never run on it.
    const unbound = new Set(open.filter(({ approvalId, index }) => approvalId !== undefined && storedCalls[index] !== undefined
      && !bindsCall(storedRequests.get(approvalId), storedCalls[index]!)).map(({ index }) => index));

    // The row at index i is at thread position i + 1 (Thread assigns them so).
    return calls.length === 0 ? null : { calls, results, decisions, approvalIds, repeated: pairing.repeated, scope: approvalToolScope(rows), unusable: unusableStoredCalls(rows), ambiguous: ambiguousCalls(assistant), position: stored + 1, indices, unbound,
      // By identity, never by position: the view drops a host's copied calls (G-493).
      unsupplied: new Set(open.filter(({ call, approvalId }) => unsupplied(call.id, approvalId)).map(({ index }) => index)) };
  }

  /**
   * Run a call a person approved, or record why it could not run.
   *
   * Recorded rather than thrown. Resolution runs at the start of every send(),
   * so a call that throws here, because its tool is no longer offered to this
   * run or the authorizer now refuses it, would throw again on every later
   * send(), and the session could never move on. The approval stands, but the
   * call does not run.
   */
  async #runApproved(offered: readonly HarnessTool[], call: LlmToolCall, toolOffer?: ToolOffer): Promise<Invoked> {
    if (!offered.some((tool) => tool.name === call.name)) {
      return {
        entry: toolResultEntry(call, `Not run: ${call.name} is not available to this run.`),
        outcome: { ok: false, code: 'tool_not_available', refused: true },
      };
    }

    try {
      return await this.#invoke(offered, call, null, toolOffer);
    } catch (error) {
      if (error instanceof HarnessError && error.code === 'call_not_authorized') {
        return { entry: toolResultEntry(call, `Not run: this call to ${call.name} is not authorized.`), outcome: REFUSED_CALL };
      }

      throw error;
    }
  }

  async #invoke(offered: readonly HarnessTool[], call: LlmToolCall, inStep: InStep | null = null, toolOffer?: ToolOffer): Promise<Invoked> {
    const tool = offered.find((candidate) => candidate.name === call.name);

    if (tool === undefined) {
      throw HarnessError.toolNotAvailable(
        call.name,
        offered.map((candidate) => candidate.name),
      );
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
    const settled = await settleWithRefusalScope(async () => await inRunTool(skillRead, async () => await tool.handle(call.arguments)));

    if (settled.ok) {
      const result = settled.value;
      if (result instanceof PendingTool) return await this.#goPending(result, call, inStep);

      return {
        entry: toolResultEntry(call, typeof result === 'string' ? result : JSON.stringify(result ?? null)),
        outcome: settled.refused ? REFUSED_CALL : { ok: true },
      };
    }

    const error = settled.error;

    // A failed tool is a RESULT, not a crashed run: the model can often
    // recover, and losing the whole turn to one bad call is worse. A refused
    // call is different and is left to propagate — see `authorizedTool`.
    if (error instanceof HarnessError && error.code === 'call_not_authorized') throw error;
    // A subagent start refused because this run lost its lease ends the run
    // with that error, and with the child's own failure as its cause. Any
    // other tool's refusal (a plan tool's included) is the call's result.
    if (HarnessError.endsCallingRun(error)) throw error;

    return {
      entry: toolResultEntry(call, `The tool failed: ${toolFailureText(error)}`),
      outcome: settled.refused ? REFUSED_CALL : { ok: false, code: 'tool_failed', refused: false },
    };
  }

  /** A provider's configured base URL, for its limit windows; null when the host names none (or its resolver fails). */
  #baseUrl(provider: string): string | null {
    if (this.#providerBaseUrl === null) return null;
    try {
      const url: unknown = this.#providerBaseUrl(provider);
      return typeof url === 'string' && url !== '' ? url : null;
    } catch {
      return null;
    }
  }

  /**
   * The run's sequential fallback, or null when its chain is empty
   * (a plan with no chain changes nothing at all). Every binding, the primary
   * too, is priced BEFORE the first call: an unpriced one refuses the run
   * (`budget_unpriced`) at start, never at failover.
   */
  #fallbackPlan(session: Session, mode: AgentMode, provider: string, model: string, runFallback: readonly FallbackBinding[] | null): FallbackPlan | null {
    if (mode.fallback.length === 0) return null;
    // The primary is a binding too, held to the same identifier rule.
    let primary: FallbackBinding;
    try {
      primary = new FallbackBinding(provider, model);
    } catch {
      throw new HarnessError('mode_malformed', `Harness mode [${mode.name}] declares a fallback list, but the run's own provider/model is not a fallback identifier.`);
    }
    const chain = narrowedChain(mode.fallback, runFallback, primary);
    if (chain.length === 0) return null;
    const pricing = this.#setting(session, 'pricing') ?? null;
    for (const binding of [primary, ...chain]) assertPriced(pricing, binding);

    return {
      primary,
      chain,
      current: primary,
      retries: this.#setting(session, 'step_retries') ?? 2,
      // Capped: a misconfigured backoff never parks a run for minutes.
      backoffMs: Math.min(this.#setting(session, 'fallback_backoff_ms') ?? 0, MAX_FALLBACK_BACKOFF_MS),
    };
  }

  /**
   * After a step's attempt failed: the binding to try next (the plan already
   * on it), or null when the step must fail with the original failure. Falls
   * back only when the failure is an availability failure, the step has
   * attempts left (one call plus `step_retries`), the run is not cancelled
   * and has budget left, and a listed binding remains that this step has not
   * tried, that is portable for this conversation and not known to be out of
   * limit. (No tool can have started during an attempt: this runtime runs a
   * step's tools after the client returns. A streamed step yields nothing to
   * the host before its client call returns.)
   */
  async #fallBack(session: Session, runId: string, run: RunContext, plan: FallbackPlan, failure: unknown, attempted: readonly FallbackBinding[], rows: readonly JsonObject[]): Promise<FallbackBinding | null> {
    const reason = classifyAvailability(failure);
    const failed = attempted.at(-1) ?? plan.current;
    // A 429 marks the failed binding's window full before candidates are read.
    if (reason === 'rate_limited') {
      const details = rateLimitDetails(failure);
      this.#limitWindows.observe(failed, details.rateLimits, true, details.retryAfter, this.#baseUrl(failed.provider));
    }
    // A person's cancel, from this process or another (the durable flag), is
    // read before every new attempt.
    if (reason === null || attempted.length > plan.retries || await run.ledger.cancelRequested() || run.ledger.cancelled || run.ledger.exhaustion(run.budget) !== null) return null;
    const tag = { sessionKey: session.key(), runId, parentRunId: run.parentRunId, rootRunId: run.rootRunId, ...(session.agent === null ? {} : { harnessAgent: session.agent }) };
    const files = carriesProviderFiles(rows);
    for (const candidate of [plan.primary, ...plan.chain]) {
      if (attempted.some((done) => done.equals(candidate))) continue;
      if (files && (candidate.provider !== plan.primary.provider || candidate.account !== plan.primary.account)) {
        this.#events?.emit({ type: 'run.fallback_skipped', ...tag, binding: candidate.toJSON(), reason: 'non_portable_content', at: new Date().toISOString() });
        continue;
      }
      if (this.#limitWindows.state(candidate, this.#baseUrl(candidate.provider)) === 'exhausted') {
        this.#events?.emit({ type: 'run.fallback_skipped', ...tag, binding: candidate.toJSON(), reason: 'limit_exhausted', at: new Date().toISOString() });
        continue;
      }
      this.#events?.emit({
        type: 'run.fell_back', ...tag, from: failed.toJSON(), to: candidate.toJSON(), reason,
        primaryMayStillBill: reason === 'stalled', cacheLost: true, at: new Date().toISOString(),
      });
      if (plan.backoffMs > 0) await this.#fallbackTimer.wait(plan.backoffMs);
      // And again after the wait: a cancel during it makes no further attempt.
      if (await run.ledger.cancelRequested() || run.ledger.cancelled) return null;
      plan.current = candidate;

      return candidate;
    }

    return null;
  }

  /**
   * A tool returned `pendingTool()`. Only an ungated call the
   * runtime runs inside a model step may go pending. The call is recorded
   * durably (`starting`, the capability's HASH only) BEFORE `start` runs; a
   * start that throws drops it, and its error is never read (it may carry the
   * capability). The raw capability lives in this frame and `start`'s
   * argument only.
   */
  async #goPending(pending: PendingTool, call: LlmToolCall, inStep: InStep | null): Promise<Invoked> {
    const refused = (text: string): Invoked => ({ entry: toolResultEntry(call, text), outcome: REFUSED_CALL });
    if (inStep === null) return refused(NOT_HERE);
    // Cancelled before this call's tool ran: it never starts.
    if (inStep.ledger.cancelled) return refused(CANCEL_REFUSED);
    const refusal = pendingRefusal(pending);
    if (refusal !== null) return refused(refusal);
    const { session, runId } = inStep;
    const deadlineAt = this.pendingNow() + (pending.deadlineSeconds as number);
    const handle = pending.handle as string | null;
    let { capability, nonce } = issueCapability();
    const entry: JsonObject = {
      id: nonce,
      hash: capabilityHash(capability),
      tool_call_id: null,
      tool_name: call.name,
      deadline_at: deadlineAt,
      handle,
      status: 'starting',
      output: null,
    };
    // DURABLE BEFORE THE JOB STARTS, and only while this run holds its
    // lease: a run another worker took over records nothing and starts nothing.
    const opened = await session.changePendingTools<boolean | 'cancelled'>(async (record) => {
      // A cancelled run's record (hashes only) gives way to a new pending call.
      const live = record !== null && record.cancelled === true ? null : record;
      if (live !== null && live.run_id !== runId) return { record: undefined, value: false };
      // Cancelled since the handler returned: nothing is written.
      if (inStep.ledger.cancelled) return { record: undefined, value: 'cancelled' as const };
      // The lease the record was opened under: until its step is held, the
      // record stands only while its run still holds that lease.
      const next: JsonObject = live ?? { run_id: runId, parent_run_id: inStep.parentRunId, root_run_id: inStep.ledger.rootRunId, lease_token: session.runFence(runId)?.token ?? null, held: [], calls: [] };
      next.calls = [...recordCalls(next), entry];

      return { record: next, value: true };
    }, runId);
    if (opened !== true) {
      capability = '';
      return refused(opened === 'cancelled' ? CANCEL_REFUSED : NOT_HERE);
    }
    const drop = (): Promise<null> => session.changePendingTools(async (record) => {
      if (record === null) return { record: undefined, value: null };
      const calls = recordCalls(record).filter((stored) => stored.id !== nonce);
      return { record: calls.length === 0 ? null : { ...record, calls }, value: null };
    });
    // And once more right before the job starts: a cancel since the write
    // drops the entry, and the job never starts.
    if (inStep.ledger.cancelled) {
      capability = '';
      await drop();
      return refused(CANCEL_REFUSED);
    }
    try {
      await pending.startWith(capability);
    } catch {
      // The error is never read: its text may carry the capability.
      await drop();

      // The start may have dispatched before it threw: it may have run.
      return { entry: toolResultEntry(call, NOT_STARTED), outcome: { ok: false, code: 'tool_failed', refused: false } };
    } finally {
      capability = '';
    }
    inStep.opened.push({ nonce, call, deadlineAt, handle });

    return { entry: toolResultEntry(call, PENDING_TEXT), outcome: { ok: true }, pending: true };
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

  /**
   * Whether a cancel is waiting for this run, read before a blank end_turn
   * continuation (G-391.3): the run tree's ledger, and a person's durable
   * cancel from this process or another (G-285), through the ledger's own
   * cancelRequested() read.
   */
  async #cancelWaiting(run: RunContext): Promise<boolean> {
    return run.ledger.cancelled || await run.ledger.cancelRequested();
  }

  /**
   * `run.continued` (G-391.3), before the continuation is sent. No text of any
   * kind. Observation only: whatever a host's own HarnessEvents throws is
   * reported by class name and the run carries on.
   */
  #announceContinued(session: Session, runId: string, run: RunContext, attempt: number, max: number): void {
    try {
      this.#events?.emit({
        type: 'run.continued',
        runId,
        sessionKey: session.key(),
        reason: BlankTurns.REASON,
        attempt,
        max,
        parentRunId: run.parentRunId,
        rootRunId: run.rootRunId,
        at: new Date().toISOString(),
        ...(session.agent === null ? {} : { harnessAgent: session.agent }),
      });
    } catch (failure) {
      try {
        process.emitWarning(`A prism-harness event listener threw while handling [run.continued]: ${failureName(failure)}.`);
      } catch {
        // A host's warning handler that throws is the host's; the run goes on.
      }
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
    /** G-391.3: continuations taken, and whether the run ended empty. */
    blank: { continued: number; empty: boolean } = { continued: 0, empty: false },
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
    const reported = RunOutcome.ofRun(finishReason, blank.empty, stop);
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
      outcome: reported.outcome,
      stopReason: reported.stopReason,
      // The LlmClient contract carries no raw provider response to read it from.
      providerStopReason: null,
      blankContinuations: blank.continued,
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
      awaitingTool: [],
      outcome: reported.outcome,
      stopReason: reported.stopReason,
      providerStopReason: null,
      blankContinuations: blank.continued,
      empty: blank.empty,
      isError: reported.isError,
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
  for (const key of ['step_retries', 'fallback_backoff_ms'] as const) {
    const value: unknown = config[key];
    if (value !== undefined && (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0)) throw new TypeError(`Agent ${key} must be a whole, non-negative number.`);
  }
  const pricing: unknown = config.pricing;
  if (pricing !== undefined && pricing !== null && (typeof pricing !== 'object' || Array.isArray(pricing))) throw new TypeError('Agent pricing must be a map of provider to model to price, or null.');
  const ceiling: unknown = config.spend_ceiling;
  if (ceiling !== undefined && ceiling !== null && (typeof ceiling !== 'number' || !Number.isFinite(ceiling) || ceiling <= 0)) {
    throw new TypeError('Agent spend_ceiling must be a positive finite number of USD or null.');
  }
}

/**
 * Refuse a turn or a decision while the session's last turn waits on a tool:
 * `awaiting_tool` while any call is unsettled with its deadline
 * ahead. When every unsettled call's deadline has passed, they settle as
 * expired first (their step's results written, held tasks returned) and the
 * caller proceeds: its own turn is the continuation.
 *
 * A record whose step was never held, and whose run no longer holds the
 * lease it was opened under (taken over, or run out), waits on nothing: that
 * run can never hold the step, so the record is dropped and the caller
 * proceeds. Judged under the record's lock, which the run's own hold also
 * takes, so a run still holding its lease keeps its record.
 */
async function assertNotAwaitingTool(session: Session, now: () => number, leaseNow: () => number, cancelled?: CancelledListener): Promise<void> {
  if ((await session.pendingToolRecord()) === null) return;
  const refused = await session.changePendingTools(async (record): Promise<{ record: JsonObject | null | undefined; value: 'refused' | null }> => {
    if (record === null) return { record: undefined, value: null };
    // A cancelled run's record answered late completions until now: nothing
    // waits on it, and the next request drops it, once its run is
    // ended, if a settle before this one could not end it.
    if (record.cancelled === true) {
      await endCancelledWaiting(session, record);

      return { record: null, value: null };
    }
    if (await neverHeldAndDead(session, record, leaseNow())) return { record: null, value: null };
    const due = dueCalls(record, now(), await callsCancelled(session, record));
    // Anything still pending refuses; what settled is saved.
    if (!recordCalls(record).every(callSettled)) return { record: due > 0 ? record : undefined, value: 'refused' as const };
    // A record whose step was never held (its run ended inside the step)
    // has no results to write: its calls read as interrupted.
    if (typeof record.step_position !== 'number') {
      if (typeof record.run_id === 'string') await session.tasks({ now }).releaseHeld(record.run_id);
      return { record: null, value: null };
    }
    // Settled WITHOUT a resume: this request is the continuation.
    return { record: (await settleIfDone(session, record, now, cancelled)).record, value: null };
  });
  if (refused === 'refused') throw HarnessError.awaitingTool();
}

/**
 * Whether a pending record was opened by a run that never held its step and
 * no longer holds the lease it opened the record under. Such a run's own
 * writes are all refused from here on (a lapsed or replaced lease is never
 * held again), so its step is never held and its calls never complete. A
 * record without the lease it was opened under is not judged here.
 */
async function neverHeldAndDead(session: Session, record: JsonObject, now: number): Promise<boolean> {
  if (typeof record.step_position === 'number' || typeof record.run_id !== 'string' || typeof record.lease_token !== 'string') return false;

  return !(await session.holdsRunLease(record.lease_token, record.run_id, now));
}

/** The longest wait between two fallback attempts. */
const MAX_FALLBACK_BACKOFF_MS = 5000;

/** Told when an ended run's held calls, its held tools cancelled, are settled. */
type CancelledListener = (tag: CancelTag, toolCallIds: readonly string[]) => void;

/** A settled step's resume, and the actor it resumes as (null: nobody). */
interface Resumption {
  target: ResumeTarget;
  actor: string | null;
}

/**
 * Whether a held record's calls settle as cancelled: its run was cancelled
 * (the durable cancel, its own or its run tree's), or, for a run that had
 * already ended, its held tools were (the record's own flag, set with the
 * settle under the session lock).
 */
async function callsCancelled(session: Session, record: JsonObject): Promise<boolean> {
  if (record.cancel_requested === true) return true;

  return typeof record.run_id === 'string' && await session.cancelRequestedFor(record.run_id);
}

interface CancelTag {
  runId: string;
  parentRunId: string | null;
  rootRunId: string | null;
  turnId: string | null;
}

/** The ids a cancel event names, from the held record (never a hash or a capability). */
function cancelTag(record: JsonObject, runId: string): CancelTag {
  const resume = isJsonObject(record.resume) ? record.resume : null;
  return {
    runId,
    parentRunId: typeof record.parent_run_id === 'string' ? record.parent_run_id : null,
    rootRunId: typeof record.root_run_id === 'string' ? record.root_run_id : null,
    turnId: resume !== null && typeof resume.turn_id === 'string' ? resume.turn_id : null,
  };
}

/** What a settled record resumes: the run, and the context it is resumed under. */
interface ResumeTarget {
  runId: string;
  resume: StoredResume;
}

interface StoredResume {
  tools: string[];
  maxSteps: number;
  maxCostUsd: number | null;
  maxSeconds: number | null;
  maxOutputTokensPerCall: number | null;
  stepsUsed: number;
  costUsd: number;
  unmeteredRuns: number;
  startedAt: number;
  turnId: string | null;
  fallback: FallbackBinding[] | null;
  agentSpend: { cost_usd: number; unmetered_runs: number } | null;
}

/**
 * Settle what is due: every unsettled call of a cancelled run as
 * cancelled, otherwise every unsettled call past its deadline as expired.
 * The number settled. Each call it settles is stamped with who settled it:
 * `expirer` for an expiry on an explicit expiry call, the host otherwise.
 */
function dueCalls(record: JsonObject, now: number, cancelled: boolean, expirer: string = HOST_ACTOR): number {
  let count = 0;
  for (const call of recordCalls(record)) {
    if (callSettled(call)) continue;
    if (cancelled) {
      call.status = 'cancelled';
      call.output = CANCELLED_TEXT;
      call.completed_by = HOST_ACTOR;
    } else if (deadlineOf(call) <= now) {
      call.status = 'expired';
      call.output = EXPIRED_TEXT;
      call.completed_by = expirer;
    } else {
      continue;
    }
    count += 1;
  }

  return count;
}

/**
 * When every call of a held record has settled: write the step, return held
 * tasks, and say what follows. A cancelled run ends `cancelled` and keeps a
 * record of its calls' hashes only, so a late completion reads
 * `already_done`; it never resumes. Otherwise the record goes, and the run
 * resumes when its step asked no person and its context was stored whole.
 */
/**
 * Whether the held run `target` may still be resumed, read in the locks its
 * resumed turn takes its run lease in: it is the session's run, still
 * awaiting its tools as stored and not cancelled; no pending call is left;
 * the last step in the thread, and every row after it, is one the harness
 * wrote for that run, with no message after it and no approval open.
 * Otherwise StaleResume, with nothing written.
 */
async function stillResumable(session: Session, target: ResumeTarget): Promise<void> {
  if (await session.runStatus(target.runId) !== 'awaiting_tool' || await session.cancelRequestedFor(target.runId)) throw new StaleResume();
  if (await session.pendingToolRecord() !== null) throw new StaleResume();
  const { rows, runIds } = await session.thread().heldRows();
  let last = -1;
  for (let at = rows.length - 1; at >= 0; at -= 1) if (rows[at]!.type === 'assistant') { last = at; break; }
  // Owned by the held run through rows the harness wrote only: a run id on a
  // host's row is no evidence of anything, and any host row after the step
  // means the session moved on.
  const own = (at: number): boolean => rows[at]!.harness === true && runIds[at] === target.runId;
  if (last === -1 || !own(last)) throw new StaleResume();
  for (let at = last + 1; at < rows.length; at += 1) if (!own(at) || rows[at]!.type === 'user') throw new StaleResume();
  if (pendingApprovalIds(rows).length > 0 || unresolvedApprovalIds(rows).length > 0) throw new StaleResume();
}

async function settleIfDone(session: Session, record: JsonObject, now: () => number, cancelled?: CancelledListener, opened?: () => void): Promise<{ record: JsonObject | null; resume: ResumeTarget | null }> {
  if (!recordCalls(record).every(callSettled) || typeof record.step_position !== 'number') return { record, resume: null };
  const runtime = session.planRuntime();
  const runId = typeof record.run_id === 'string' ? record.run_id : null;
  const settle = () => settleHeldStep(session, record, now, cancelled, opened);

  return runtime === null || runId === null ? settle() : runtime.asHeldRun(session, runId, settle);
}

/** settleIfDone() once every call has settled, under the held run's lease. */
async function settleHeldStep(session: Session, record: JsonObject, now: () => number, cancelled?: CancelledListener, opened?: () => void): Promise<{ record: JsonObject | null; resume: ResumeTarget | null }> {
  const resumes = await settleRecord(session, record, now);
  const runId = typeof record.run_id === 'string' ? record.run_id : null;
  // The held tools of a run that had already ended (its own flag), or the
  // run itself (the durable cancel, its own or its run tree's).
  const heldCancel = record.cancel_requested === true;
  const runCancel = !heldCancel && runId !== null && await session.cancelRequestedFor(runId);
  if (runId === null || (!heldCancel && !runCancel)) {
    await announceSettled(session, record, runId);

    return { record: null, resume: resumes ? resumeTarget(record) : null };
  }
  const closed = cancelledRecord(record);
  if (runCancel) {
    // A run cancelled while it waited ends `cancelled`, and never resumes.
    // The STORED status: run() already reports a requested cancel as
    // cancelled, so it never reads awaiting_tool here.
    if (await session.runStatus(runId) !== 'awaiting_tool') {
      await announceSettled(session, record, runId);

      return { record: closed, resume: null };
    }
    // The calls are settled: their record is stored before the run's end,
    // so an end refused (another holder has the cancel lock) leaves them
    // settled and cancelled, and the next completion, expiry or request
    // ends the run (endCancelledWaiting). A run tree's cancel announced
    // nothing for this run, so its end is announced here, once: the claim
    // is taken with the end, under the cancel lock. Its settled calls are
    // announced whatever happens to the end, and run.cancelled, last,
    // whenever this settle took the claim.
    await session.putPendingToolRecord(closed);
    let claimed: boolean | null = null;
    let tag = cancelTag(record, runId);
    try {
      claimed = await session.closeCancelledAwaiting(runId);
      if (claimed !== null) {
        tag = await endTag(session, record, runId);
        await session.afterCancelledAwaiting(runId);
      }
    } finally {
      try {
        await announceSettled(session, record, runId);
      } finally {
        if (claimed === true) announceRunCancelled(session, tag);
      }
    }

    return { record: closed, resume: null };
  } else {
    // A run that had already ended (failed, completed) while holding: its
    // end stands, and was announced. What is cancelled is its HELD TOOLS:
    // a mark in its own durable key (never the run row, never its status),
    // never run.cancelled.
    const status = await session.runStatus(runId);
    if (status === 'failed' || status === 'completed') await session.markHeldCancelled(runId);
    // The calls the cancel settled (those still pending when it came).
    const ids = recordCalls(record).filter((call) => call.status === 'cancelled').map((call) => call.tool_call_id).filter((id): id is string => typeof id === 'string');
    // A cancel that opens here is announced only now that the step and the
    // mark are written, then the settled calls, then it is closed.
    opened?.();
    await announceSettled(session, record, runId);
    cancelled?.(cancelTag(record, runId), ids);
  }

  return { record: closed, resume: null };
}

/**
 * What a cancelled run's held record becomes once its calls settle: their
 * hashes only, so a late completion reads `already_done`.
 */
function cancelledRecord(record: JsonObject): JsonObject {
  return {
    run_id: record.run_id ?? null,
    cancelled: true,
    held: [],
    calls: recordCalls(record).map((call) => ({ id: call.id ?? null, hash: call.hash ?? null, status: 'cancelled' })),
  };
}

/**
 * A cancelled waiting run whose calls were settled but whose end was not
 * written: its settle was refused while another holder had the cancel
 * lock. Whoever next finds its settled, cancelled record (a completion, an
 * expiry, a request) ends it here, under the session lock and as the run's
 * own fenced write, and announces its one `run.cancelled` if it claims it.
 * A run already ended, or never cancelled, is left alone and announced by
 * no one.
 */
async function endCancelledWaiting(session: Session, record: JsonObject): Promise<void> {
  const runId = record.run_id;
  if (record.cancelled !== true || typeof runId !== 'string' || await session.runStatus(runId) !== 'awaiting_tool') return;
  const end = async (): Promise<void> => {
    const claimed = await session.closeCancelledAwaiting(runId);
    if (claimed === null) return;
    // The tags as the end left them, read before anything after it can fail.
    const tag = await endTag(session, record, runId);
    try {
      await session.afterCancelledAwaiting(runId);
    } finally {
      // The claim is taken: announced whatever the steps after the end throw.
      if (claimed) announceRunCancelled(session, tag);
    }
  };
  const runtime = session.planRuntime();

  await (runtime === null ? end() : runtime.asHeldRun(session, runId, end));
}

/** The tags of run `runId` as its stored run says, or as its held record does. */
async function endTag(session: Session, record: JsonObject, runId: string): Promise<CancelTag> {
  const run = await session.run();
  const fallback = cancelTag(record, runId);
  if (run === null || run.id !== runId) return fallback;
  const tag = (value: JsonValue | undefined, otherwise: string | null): string | null => (typeof value === 'string' ? value : otherwise);

  return {
    runId,
    parentRunId: tag(run.parent_run_id, fallback.parentRunId),
    rootRunId: tag(run.root_run_id, fallback.rootRunId),
    turnId: tag(run.turn_id, fallback.turnId),
  };
}

/** `run.cancelled` for a waiting run whose end this settle claimed. */
function announceRunCancelled(session: Session, tag: CancelTag): void {
  session.planRuntime()?.announce({
    type: 'run.cancelled',
    sessionKey: session.key(),
    ...tag,
    at: new Date().toISOString(),
    ...(session.agent === null ? {} : { harnessAgent: session.agent }),
  });
}

/**
 * `run.pending_tool_settled`, once per held call, once its step is recorded
 * and every durable decision about it is made. `completedBy` is the stamp
 * the harness wrote on the call when it settled (the actor the host named on
 * the completing call, or the host); nothing else is read as an actor.
 */
async function announceSettled(session: Session, record: JsonObject, runId: string | null): Promise<void> {
  const runtime = session.planRuntime();
  if (runtime === null || runId === null) return;
  const run = await session.run();
  const own = run !== null && run.id === runId;
  const fallback = cancelTag(record, runId);
  const tag = (key: 'parent_run_id' | 'root_run_id' | 'turn_id', otherwise: string | null): string | null => (own && typeof run[key] === 'string' ? run[key] as string : otherwise);
  for (const call of recordCalls(record)) {
    if (call.status !== 'done' && call.status !== 'expired' && call.status !== 'cancelled') continue;
    const by = call.completed_by;
    runtime.announce({
      type: 'run.pending_tool_settled',
      sessionKey: session.key(),
      runId,
      parentRunId: tag('parent_run_id', fallback.parentRunId),
      rootRunId: tag('root_run_id', fallback.rootRunId),
      turnId: tag('turn_id', fallback.turnId),
      toolCallId: typeof call.tool_call_id === 'string' ? call.tool_call_id : null,
      toolName: typeof call.tool_name === 'string' ? call.tool_name : '',
      status: call.status,
      completedBy: typeof by === 'string' && by !== '' ? by : HOST_ACTOR,
      at: new Date().toISOString(),
      ...(session.agent === null ? {} : { harnessAgent: session.agent }),
    });
  }
}

/** The run a settled record resumes, with its stored context: never a child run, and never one whose context was not stored whole. */
function resumeTarget(record: JsonObject): ResumeTarget | null {
  if (typeof record.run_id !== 'string' || (record.parent_run_id !== null && record.parent_run_id !== undefined)) return null;
  const resume = storedResume(record.resume);

  return resume === null ? null : { runId: record.run_id, resume };
}

/** A stored resume context, read strictly: anything malformed is no resume at all (the host's). */
function storedResume(value: JsonValue | undefined): StoredResume | null {
  if (!isJsonObject(value)) return null;
  const count = (entry: JsonValue | undefined): entry is number => typeof entry === 'number' && Number.isSafeInteger(entry) && entry >= 0;
  const money = (entry: JsonValue | undefined): entry is number => typeof entry === 'number' && Number.isFinite(entry) && entry >= 0;
  const text = (entry: JsonValue | undefined): entry is string | null => entry === null || (typeof entry === 'string' && entry !== '');
  // An `actor` stored here is never read: a resumed turn runs as whoever
  // settled its last call, never as anything the record says.
  const { tools, max_steps, max_cost_usd, max_seconds, max_output_tokens_per_call, steps_used, cost_usd, unmetered_runs, started_at, turn_id, fallback, agent_spend } = value;
  if (!Array.isArray(tools) || !tools.every((name) => typeof name === 'string')) return null;
  if (!count(max_steps) || !count(steps_used) || !money(cost_usd) || !count(unmetered_runs) || unmetered_runs > 10_000 || !count(started_at)) return null;
  if ((max_cost_usd !== null && !money(max_cost_usd)) || (max_seconds !== null && !money(max_seconds))) return null;
  if (max_output_tokens_per_call !== null && !(count(max_output_tokens_per_call) && max_output_tokens_per_call > 0)) return null;
  if (!text(turn_id)) return null;
  let bindings: FallbackBinding[] | null = null;
  if (fallback !== null) {
    if (!Array.isArray(fallback)) return null;
    bindings = [];
    for (const entry of fallback) {
      const binding = FallbackBinding.fromJson(entry);
      if (binding === null) return null;
      bindings.push(binding);
    }
  }
  let agentSpend: StoredResume['agentSpend'] = null;
  if (agent_spend !== null) {
    if (!isJsonObject(agent_spend) || !money(agent_spend.cost_usd) || !count(agent_spend.unmetered_runs)) return null;
    agentSpend = { cost_usd: agent_spend.cost_usd, unmetered_runs: agent_spend.unmetered_runs };
  }

  return {
    tools: tools as string[], maxSteps: max_steps, maxCostUsd: max_cost_usd as number | null, maxSeconds: max_seconds as number | null,
    maxOutputTokensPerCall: max_output_tokens_per_call as number | null, stepsUsed: steps_used, costUsd: cost_usd, unmeteredRuns: unmetered_runs,
    startedAt: started_at, turnId: turn_id as string | null, fallback: bindings, agentSpend,
  };
}

/**
 * Write a settled held step's results: each pending call's
 * output (or the deadline error), attributed to the run that went pending,
 * as the harness's own row answering its step; only for a call still open
 * on that step. Then the run's held tasks go back to their workers. Call it
 * under the record's lock; the caller removes the record. True when the turn
 * resumes: the step asked no person.
 */
async function settleRecord(session: Session, record: JsonObject, now: () => number): Promise<boolean> {
  const runId = typeof record.run_id === 'string' ? record.run_id : null;
  const position = typeof record.step_position === 'number' ? record.step_position : 0;
  const pending = recordCalls(record);
  let resume = true;
  if (runId !== null && position > 0) {
    const thread = session.thread();
    await recordingInRun(runId, () => thread.record([toolResultRow([])], runId, {
      build: (rows) => {
        const index = position - 1;
        const step = rows[index];
        if (!isToolStep(step)) return [];
        resume = stepRequests(step).length === 0;
        const calls = stepCalls(step);
        const answers = stepAnswers(rows, index);
        const used = new Set<number>();
        const entries: ToolResultEntry[] = [];
        for (const entry of pending) {
          if (typeof entry.tool_call_id !== 'string') continue;
          const at = calls.findIndex((call, position) => !used.has(position) && call.id === entry.tool_call_id && (answers[position] === null || answers[position] === 'started'));
          if (at < 0) continue;
          used.add(at);
          const call = calls[at]!;
          entries.push(toolResultEntry({
            id: String(call.id),
            name: String(call.name),
            arguments: usableArguments(call.arguments) ?? {},
            resultId: typeof call.result_id === 'string' ? call.result_id : null,
          }, entry.status === 'expired' ? EXPIRED_TEXT : (typeof entry.output === 'string' ? entry.output : EXPIRED_TEXT)));
        }

        return entries.length === 0 ? [] : [answeringStep(toolResultRow(entries), position)];
      },
    }));
  }
  if (runId !== null) await session.tasks({ now }).releaseHeld(runId);

  return resume;
}

/** One run's sequential fallback: sticky on the binding that last answered. */
interface FallbackPlan {
  readonly primary: FallbackBinding;
  readonly chain: readonly FallbackBinding[];
  current: FallbackBinding;
  readonly retries: number;
  readonly backoffMs: number;
}

/** What a failed client call says it cost, when it says (a finite, non-negative `costUsd`). */
function failedCost(failure: unknown): number | null {
  try {
    const cost: unknown = typeof failure === 'object' && failure !== null ? (failure as { costUsd?: unknown }).costUsd : undefined;
    return typeof cost === 'number' && Number.isFinite(cost) && cost >= 0 ? cost : null;
  } catch {
    return null;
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
  await writeDecisionsLocked(session, [{ approvalId, approved, reason }]);
}

/**
 * Answer SEVERAL pending approvals durably, as one row, before resuming once.
 *
 * The same writer as `recordApproval()` and `streamDecision()`. A run that
 * stopped on more than one call needs every answer before it resumes, because
 * a call with no decision is refused when it does.
 */
export async function recordDecisions(session: Session, decisions: readonly ApprovalDecision[]): Promise<void> {
  await writeDecisionsLocked(session, assertDecisions(decisions));
}

/**
 * The pending check and the write under the session lock, so two decisions
 * for one id cannot both pass the check: the second waits, finds the id
 * answered, and is refused with `approval_not_pending`. A caller that cannot
 * get the lock gets `session_locked` and nothing is recorded.
 * `streamDecision()` already holds this lock for its whole turn.
 */
async function writeDecisionsLocked(
  session: Session,
  decisions: readonly ApprovalDecision[],
  ttlSeconds?: number,
  waitSeconds?: number,
): Promise<void> {
  // Inside a turn that holds THIS session's lock (a tool deciding on its own
  // session while its turn resolves): the agent's configured settings, never
  // the fixed defaults (round 16, item 6). The refusal names no session.
  const held = (heldLocks.getStore() ?? []).find((lock) => lock.key === session.key());
  await session.lock(async (live) => { await writeDecisions(live, decisions); },
    ttlSeconds ?? held?.ttl ?? RESOLUTION_LOCK_SECONDS, waitSeconds ?? held?.wait ?? RESOLUTION_WAIT_SECONDS);
}

/** The session locks the current turn holds, with the settings it took each with (#holding). */
const heldLocks = new AsyncLocalStorage<readonly { key: string; ttl: number; wait: number }[]>();

/**
 * Where decisions are made durable, for every path that takes them.
 *
 * Every decision must name an approval the session is waiting on (G-354). An
 * id the run never issued, an id already answered, or the same id twice in one
 * batch refuses the WHOLE batch with `approval_not_pending`, before anything
 * is written and so before any tool or provider call.
 *
 * Call it holding the session lock: the check and the write are one step.
 */
async function writeDecisions(session: Session, decisions: readonly ApprovalDecision[], context?: RunContext): Promise<ApprovalDecision[]> {
  // A decision is never inside a runner start's own view (round 11).
  return inOwnTurnScope(() => writeDecisionsIn(session, decisions, context));
}

/**
 * Every decision names a pending approval, each once, or the whole batch is
 * refused `approval_not_pending`. A DENIAL may also revoke an approval whose
 * call has not started (G-401, decided: denial wins; revocableApprovalIds);
 * an approval never overrides a decision.
 */
function assertPending(rows: readonly JsonObject[], given: readonly ApprovalDecision[]): void {
  const pending = new Set(pendingApprovalIds(rows));
  const revocable = new Set(revocableApprovalIds(rows));
  for (const decision of given) {
    if (pending.delete(decision.approvalId)) continue;
    if (!decision.approved && revocable.delete(decision.approvalId)) continue;
    throw HarnessError.approvalNotPending(decision.approvalId);
  }
}

/** Writes the decisions and returns them as RECORDED (a repeated-id step's as denials). */
async function writeDecisionsIn(session: Session, given: readonly ApprovalDecision[], context?: RunContext): Promise<ApprovalDecision[]> {
  // Taken under the session lock, before anything is read (G-472): the
  // decision row lands only while no later holder of the lock has taken a
  // fence of its own, so a holder whose lock lapsed writes nothing.
  const fence = await session.takeWriteFence();
  // No decision while the turn waits on a tool, before anything is written.
  const runtime = session.planRuntime();
  await assertNotAwaitingTool(session, () => runtime?.pendingNow() ?? Math.floor(Date.now() / 1000), () => runtime?.leaseNow() ?? Math.floor(Date.now() / 1000), runtime?.pendingCancelled(session));
  const rows = (await session.thread().readerRows());
  assertPending(rows, given);
  // Settled-cancelled, never pending: a cancelled run never resumes (G-285).
  // Every decision on it, a denial included, is refused with nothing written.
  for (const decision of given) {
    if (await session.approvalCancelled(decision.approvalId)) throw HarnessError.approvalCancelled(decision.approvalId);
  }
  // A step whose call ids repeat runs none of its gated calls (G-392), so
  // every decision on it is RECORDED as a denial with that reason (round
  // 13, as the PHP reference records it): what the thread says was decided
  // is what was acted on, and no reader can take it for approved work.
  const decisions: ApprovalDecision[] = pausedStepRepeatsCallIds(rows)
    ? given.map((decision) => ({ approvalId: decision.approvalId, approved: false, reason: REPEATED_CALL_ID_RESULT }))
    : [...given];
  // No budget, steps or cost, refuses a decision (G-387): acting on an
  // approved call makes no provider call, so the resume runs it and takes no
  // model step. A decision the resuming turn could not act on at all is
  // refused here, with nothing written; so is a plan step handed a run tree
  // of its own.
  await assertActionable(session, rows, context, decisions.every((decision) => !decision.approved));
  await session.planService()?.assertDecisionsFunded(session, decisions.map((decision) => decision.approvalId), context);

  const run = await session.run();

  // The pending check AGAIN inside the thread lock, against every stored row
  // (G-404): any write that superseded the step since the read above (a
  // host's row, a new message) refuses the whole batch, nothing written.
  await session.thread().record([toolResultRow([], decisions.map((decision) => ({
    approval_id: decision.approvalId,
    approved: decision.approved,
    reason: decision.reason ?? null,
  })))], run?.id ?? null, { guard: (now) => assertPending(now, given), fence });

  // A plan held on one of these approvals reads the decision from the thread,
  // before the run resumes (G-360).
  await session.planService()?.decided(session);

  return decisions;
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
  return await actionability(session, (await session.thread().readerRows()), undefined) === null;
}

/**
 * A parked child's approvals, as the start gate and (b)'s locked re-check
 * read them. A decision a person recorded that no resume has acted on yet
 * counts as an approval a person can answer (G-387 round 10): a runner start
 * would end its call as not run, so a model re-delegating could void a
 * person's decision. While a resume could still act on it, the start is
 * refused `child_waiting`, exactly as for an undecided one.
 */
async function pendingState(session: Session, rows: readonly JsonObject[]): Promise<'none' | 'answerable' | 'unanswerable'> {
  if (pendingApprovalIds(rows).length === 0 && unresolvedApprovalIds(rows).length === 0) return 'none';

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

/** Runtime guards: a decision arrives from an app's request handling, not from a typed caller. */
function assertDecisions(decisions: unknown): ApprovalDecision[] {
  if (!Array.isArray(decisions) || decisions.length === 0) {
    throw new TypeError('A decision list needs at least one decision.');
  }

  return decisions.map((decision: unknown) => {
    const candidate = decision as Partial<ApprovalDecision> | null;
    if (candidate === null || typeof candidate !== 'object'
      || typeof candidate.approvalId !== 'string' || candidate.approvalId === ''
      || typeof candidate.approved !== 'boolean'
      || (candidate.reason !== undefined && candidate.reason !== null && typeof candidate.reason !== 'string')) {
      throw new TypeError('A decision is { approvalId: nonempty string, approved: boolean, reason?: string | null }.');
    }

    return { approvalId: candidate.approvalId, approved: candidate.approved, reason: candidate.reason ?? null };
  });
}

/** The turn whose tools are running, for the code those tools call. */
const activeTurns = new AsyncLocalStorage<{ sessionKey: string; runId: string; run: RunContext; fence: RunWriteFence | null; renew: (() => Promise<void>) | null }>();

/**
 * The run id and run context of the turn running on this session whose tool
 * is executing now, or null outside one. A subagent the turn delegates to
 * spends from this context's ledger, so from whatever the turn spends from:
 * the run tree and, for a plan step, the plan's shared budget.
 *
 * @internal Read by SubagentRunner.
 */
export function activeTurn(sessionKey: string): { runId: string; run: RunContext; fence: RunWriteFence | null; renew: (() => Promise<void>) | null } | null {
  const turn = activeTurns.getStore();

  return turn === undefined || turn.sessionKey !== sessionKey ? null : { runId: turn.runId, run: turn.run, fence: turn.fence, renew: turn.renew };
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

function list(value: JsonValue | undefined): JsonObject[] {
  return Array.isArray(value) ? value.filter((entry): entry is JsonObject => typeof entry === 'object' && entry !== null && !Array.isArray(entry)) : [];
}

/**
 * The row answering the paused step's UNGATED calls that have no outcome
 * (round 17): each interrupted, the row naming its step; none when there are
 * none.
 */
function ungatedAnswers(rows: readonly JsonObject[], mode: AgentMode): JsonObject[] {
  const step = pausedStepIndex(rows);
  if (step === null) return [];
  const open = unansweredUngatedCalls(rows, (name) => mode.needsApproval(name));
  if (open.length === 0) return [];
  const calls = stepCalls(rows[step]);
  // A call whose tool no source supplied when its step parked (G-493) is not offered.
  const unsupplied = unsuppliedAtPark(rows[step]);
  return [answeringStep(toolResultRow(open.map((at) => (unsupplied(typeof calls[at]!.id === 'string' ? calls[at]!.id as string : '') ? notOfferedEntry(calls[at]!) : interruptedEntry(calls[at]!)))) as unknown as JsonObject, step + 1)];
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

/**
 * Whether a step NEWER than a run's history (`history`, the row index its
 * own rows start at) is parked: it waits on an unresolved approval, or the
 * newest such tool-call step has a call with no result. The run's next model
 * step would replace it, so the run takes none (round 16, item 3; round 18).
 */
function parkedSince(rows: readonly JsonObject[], history: number): boolean {
  const pausedAt = pausedStepIndex(rows);
  if (pausedAt !== null && pausedAt >= history && isToolStep(rows[pausedAt]) && unresolvedApprovalIds(rows).length > 0) return true;
  for (let at = rows.length - 1; at >= history; at -= 1) {
    if (isToolStep(rows[at])) return answeredCalls(rows, at).some((answered) => answered === false);
  }

  return false;
}
