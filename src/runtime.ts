import { createHash, randomUUID } from 'node:crypto';
import { validateAgent } from './address.js';
import { clone, isJsonObject, type JsonObject, type JsonValue } from './json.js';
import {
  assistantRow,
  approvalToolScope, approvalRunSteps,
  threadView,
  toolResultEntry,
  toolResultRow,
  type ApprovalDecisionEntry,
  type ApprovalRequestEntry,
  type AssistantRow,
  type ToolResultEntry,
  type ToolResultRow,
  unusableStoredCalls,
  ambiguousCalls,
  repeatsCallIds,
  REPEATED_CALL_ID_RESULT,
  neededNobody,
  refusedCalls,
  replacedStepCalls,
  supersededAt,
  resultOwners,
  answeredWithout,
  approvalSuperseded,
  askedUnder,
  startedDecisions,
  askedEarlier,
  ASKED_MORE_THAN_ONCE,
  stepAt,
  unclearTexts,
  unstoredCalls,
  unstoredTexts,
  requestView,
  REPLACED_STEP_KEY,
  answeringStep,
  isToolCallStep,
  noComesTooLate,
  startedRow,
  startedCalls,
  applicationResult,
  applicationResults,
  standingResults,
  isOutcome,
  repeatableRows,
  storedResult,
  withOwnYeses,
  mayHaveRunUnasked,
  NOT_OPEN_RESULT,
  turnStepsSoFar,
  INTERRUPTED_RESULT,
  REPLACED_STEP_RESULT,
  ARGUMENTS_AS_SENT,
} from './thread-rows.js';
import { usableArguments } from './tool-arguments.js';
import { refusedBeforeGenerating } from './failed-request.js';
import { HARNESS_RECORDING, type ThreadMessage } from './thread.js';
import { admitAttachments } from './attachments.js';
import { approvalExpires, argsDigest, expiredApproval, notForTheApp } from './older-step-calls.js';
import { looksLike, losesDigits, questionsApart, showsNothing, text as idText } from './unclear-questions.js';
import { HarnessError } from './errors.js';
import type { HarnessEvents } from './events.js';
import type { AgentMode, ModeRegistry } from './modes.js';
import type { Session } from './session.js';
import { schemaName, schemaProblems } from './structured.js';
import { RunBudget, RunContext } from './subagents.js';
import { behindPolicies, refusedBeforeStart, type HarnessTool, type ToolAuthorizer, type ToolRegistry } from './tools.js';
import { settleWithRefusalScope } from './refusals.js';
import { markStartedCalls, startedCallsLine, type StartedCall } from './started-calls.js';
import { RunStepTagger, StepChannel, type RunStep, type ToolCallOutcome } from './steps.js';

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
}

/**
 * One structured run's result: the document, and the text it was read from.
 *
 * BOTH, not one. `structured` is what the caller asked for, and `text` is what
 * the model actually sent — which is also exactly what the thread stored, so a
 * transcript and a parse can be compared rather than trusted.
 */
export interface StructuredAgentResponse extends AgentResponse {
  /** Checked against the schema before it got here; a run that could not produce one threw. */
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
}

/** One human decision on a pending approval. `approvalId` is `PendingApproval.id`. */
export interface ApprovalDecision {
  approvalId: string;
  approved: boolean;
  reason?: string | null;
}

/** What the step paths thread through a turn. */
interface Stepping {
  tagger: RunStepTagger;
  /** The id to run under, when the step path has already claimed one. */
  runId?: string;
  /** True when that id is a parked run's own, continued. */
  resuming?: boolean;
  /** True when the caller already holds the session lock for the whole turn. */
  locked?: boolean;
}

/** A call every policy let through: the tool to run, and its own copy of the arguments (null when they are no object). */
interface Ready {
  tool: HarnessTool;
  args: JsonObject | null;
}

/** A tool call's result as recorded, and how it ended. */
interface Invoked {
  entry: ToolResultEntry;
  outcome: ToolCallOutcome;
}

const REFUSED_CALL: ToolCallOutcome = { ok: false, code: 'tool_call_refused', refused: true };

/** sha256 of the RFC 8785 canonical JSON of no arguments, `{}`. */
const NO_ARGUMENTS_DIGEST = `sha256:${createHash('sha256').update('{}', 'utf8').digest('hex')}`;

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
 * What a run row and a `run.failed` event say about an error.
 *
 * THE MODEL'S OWN WORDS DO NOT BELONG IN EITHER. A schema violation names the
 * values that missed, so its message carries pieces of the document — and an
 * event carrying those would put model output in every listener's telemetry,
 * which is the same reason tool arguments are names-only here. The document is
 * already in the thread, in full, where it is read deliberately rather than
 * shipped by default. An error that holds one records its CODE.
 */
function failureText(error: unknown): string {
  if (error instanceof HarnessError && error.document !== undefined) return error.code;
  return error instanceof Error ? error.message : String(error);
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

/** What the model reads of a call that was not started because its run was cancelled or out of time. */
const RUN_STOPPED = 'Not run: this run was stopped before this call was started. Call the tool again if it is still needed.';

/** What the model reads of a call that needed nobody when its step began and needs a person now. */
const needsApprovalNow = (tool: string): string => `Not run: ${tool} now needs a person's approval. Call the tool again if it is still needed, and the person will be asked.`;

/** Whether the mode the session has now has the tool; a run offers what it was given while it is still its own `mode`. */
const inMode = (current: AgentMode, mode: AgentMode, tool: string): boolean => current === mode || current.tools.includes('*') || current.tools.includes(tool);

/** Of the tools offered, those that the session's mode now (`current`) and the newest pause of the thread have. Never one more. */
function stillOffered(offered: readonly HarnessTool[], mode: AgentMode, current: AgentMode, messages: readonly ThreadMessage[]): readonly HarnessTool[] {
  const scope = approvalToolScope(withOwnYeses(messages).map(({ message }) => message));
  return offered.filter(({ name }) => inMode(current, mode, name) && (scope === null || scope.names.includes(name)));
}

export interface RuntimeConfig {
  provider?: string | null;
  model?: string | null;
  max_steps_ceiling?: number | null;
  max_output_tokens_per_call?: number | null;
  lock_ttl?: number;
  lock_wait?: number;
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
  readonly #client: LlmClient;

  readonly #modes: ModeRegistry;

  readonly #tools: ToolRegistry;

  readonly #authorizer?: ToolAuthorizer;

  readonly #events?: HarnessEvents;
  readonly #config: RuntimeConfig;
  readonly #agents: Record<string, RuntimeConfig>;
  readonly #narrowRequestedTools: boolean;
  readonly #stepEvents: boolean;
  /** The runs whose failure an event has told. */
  readonly #reported = new WeakSet<RunContext>();

  constructor(options: AgentRuntimeOptions) {
    if (options.stepEvents !== undefined && typeof options.stepEvents !== 'boolean') throw new TypeError('stepEvents must be a boolean');
    this.#stepEvents = options.stepEvents === true;
    if (options.narrowRequestedTools !== undefined && typeof options.narrowRequestedTools !== 'boolean') throw new TypeError('narrowRequestedTools must be a boolean');
    if (options.allowLegacyToolListWidening !== undefined && typeof options.allowLegacyToolListWidening !== 'boolean') throw new TypeError('allowLegacyToolListWidening must be a boolean');
    if (options.narrowRequestedTools === false) throw new TypeError('narrowRequestedTools: false is no longer supported. Remove it; use allowLegacyToolListWidening: true only to explicitly permit legacy tool-list widening.');
    if (options.narrowRequestedTools === true && options.allowLegacyToolListWidening === true) throw new TypeError('narrowRequestedTools: true conflicts with allowLegacyToolListWidening: true.');
    this.#narrowRequestedTools = options.allowLegacyToolListWidening !== true;
    this.#client = options.client;
    this.#modes = options.modes;
    this.#tools = options.tools;
    this.#authorizer = options.authorizer;
    this.#events = options.events;
    this.#config = { ...options.config };
    this.#agents = Object.fromEntries(Object.entries(options.agents ?? {}).map(([agent, config]) => {
      validateAgent(agent); validateRuntimeConfig(config); return [agent, { ...config }];
    }));
    validateRuntimeConfig(this.#config);
  }

  #setting<K extends keyof RuntimeConfig>(session: Session, key: K): RuntimeConfig[K] {
    const options = session.agent === null ? undefined : this.#agents[session.agent];
    return options && Object.hasOwn(options, key) ? options[key] : this.#config[key];
  }

  #boundedRun(session: Session, run: RunContext): RunContext {
    const steps = this.#setting(session, 'max_steps_ceiling'), output = this.#setting(session, 'max_output_tokens_per_call'), budget = run.budget;
    if (steps == null && output == null) return run;
    return run.withBudget(new RunBudget(
      steps == null ? budget.maxSteps : Math.min(budget.maxSteps, run.ledger.steps + steps),
      budget.maxCostUsd, budget.maxSeconds,
      output == null ? budget.maxOutputTokensPerCall : Math.min(budget.maxOutputTokensPerCall ?? output, output),
    ));
  }

  /** Inspect the offer without a run/handler or logical mutation; reads may purge expired entries. */
  async effectiveTools(session: Session, modeName?: string): Promise<EffectiveTool[]> {
    const mode = this.#modes.forAgent(session.agent).resolve(modeName ?? await session.mode());
    return (await this.#offer(session, mode)).descriptors;
  }

  async #offer(session: Session, mode: AgentMode, requested?: readonly string[]): Promise<{ tools: HarnessTool[]; descriptors: EffectiveTool[] }> {
    return session.resolveReadOnly(mode.name, async view => {
      const names = session.agent !== null || this.#narrowRequestedTools ? narrowedTools(mode.tools, requested) : (requested ?? mode.tools);
      const detailed = await this.#tools.resolveDetailed(names, view);
      const tools = new Map([...detailed].map(([name, entry]) => [name, entry.tool]));
      if (view.agent !== null && tools.has('complete_task')) {
        const authorizer = this.#authorizer?.forAgent(view.agent);
        if (!authorizer?.enabled || !authorizer.hasCallPolicy()) throw new HarnessError('unsafe_authorization_configuration', 'Named task completion requires enabled authorization and an explicit call policy.');
      }
      const offered = this.#authorizer ? await this.#authorizer.allowed(view, tools) : [...tools.values()];
      const ownership = new Map([...detailed.values()].map(entry => [entry.tool.name, entry]));
      const descriptors = offered.map(tool => ({ name: tool.name, owner: ownership.get(tool.name)!.owner, source: ownership.get(tool.name)!.source }));
      return { tools: offered, descriptors };
    });
  }

  /**
   * Run a turn.
   *
   * An EMPTY prompt is meaningful and not an error: it is how a run resumes
   * after an approval, because the conversation already contains the request,
   * the decision, and everything before them. A new prompt there would be a
   * second instruction competing with the one the tool call came from.
   *
   * A run that was cancelled, or whose time is over, starts no approved call:
   * the approval stays, and a later run acts on it. Such a run does not record
   * its `prompt` either, since a new message would replace the waiting step.
   */
  async send(
    session: Session,
    prompt: string,
    toolNames?: readonly string[],
    context?: RunContext,
    additionalContent: readonly unknown[] = [],
  ): Promise<AgentResponse> {
    return await this.#turn(session, prompt, toolNames, context, additionalContent, undefined, this.#observerStepping(context));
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
      this.#turn(live, prompt, toolNames, context, additionalContent, undefined, { tagger, locked: true })));
  }

  /**
   * Answer pending approvals and continue the run AS IT HAPPENS (G-284).
   *
   * The list is checked when this is called, so a malformed one is refused
   * before anything is recorded. Everything else happens when the stream
   * starts. The DENIALS are written to the thread first, before the stream waits
   * for the session: a send that is running looks again before it starts each
   * call, so a denied call does not start meanwhile. The approvals are written
   * UNDER THE SESSION LOCK held for the whole turn, by the same code as
   * `recordApproval()`, before this turn runs any tool or calls any provider;
   * one `decision_recorded` step is yielded per decision; a denial that counts
   * for several questions gives one for each, under the id of the question; then the run
   * continues as `streamSteps()` does. A
   * stream dropped after it started has still recorded every decision.
   * A stream that cannot take the lock
   * fails with `session_locked` and records no approval; its denials stand.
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

  async *#continueSteps(
    session: Session,
    decisions: readonly ApprovalDecision[],
    context: RunContext | undefined,
  ): AsyncGenerator<RunStep, AgentResponse, undefined> {
    const channel = new StepChannel();

    return yield* channel.drain(async () => {
      // A denial does not wait for the session: the send that holds it could start the call meanwhile.
      if (decisions.some((decision) => !decision.approved)) await writeDecisions(session, decisions, 'denials');

      return await this.#holdingTurnLock(session, async (live) => {
        // Read inside the lock, so the run it names cannot change underneath.
        const parked = await this.#parkedRun(live);

        // DURABLE FIRST, through the one writer every decision path uses, and
        // before any tool or provider call.
        const stands = await writeDecisions(live, decisions);

        const tagger = this.#tagger(context, channel, parked?.lastSeq ?? 0);
        const execution = executionContext(context);
        const runId = parked?.id ?? randomUUID();
        tagger.bind(live.key(), runId, execution?.parentRunId ?? null, execution?.rootRunId ?? runId);

        for (const decision of stands) {
          // From the APP's run context, never from the model or the request.
          // The decision that stands for the approval (G-401).
          tagger.decision(decision.approvalId, decision.approved, decision.reason ?? null, context?.actor ?? null);
        }

        // An EMPTY prompt: the thread already holds the request, the decisions
        // and everything before them, and the turn resolves approvals from it
        // before any model call.
        return await this.#turn(live, '', undefined, context, [], undefined, { tagger, runId, resuming: parked !== null, locked: true });
      });
    });
  }

  /**
   * One streamed turn under the session lock, released in `finally` by the
   * store on every path — including a turn that throws, and a stream whose
   * reader stopped early (the turn still runs to its end, then releases).
   */
  async #holdingTurnLock<T>(session: Session, turn: (live: Session) => Promise<T>): Promise<T> {
    return await session.lock(
      turn,
      this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS,
      this.#setting(session, 'lock_wait') ?? RESOLUTION_WAIT_SECONDS,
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

    if (run === null || run.status === 'failed') return null;

    const entries = await session.thread().messages();

    for (let index = entries.length - 1; index >= 0; index -= 1) {
      const entry = entries[index]!;
      const message = entry.message;

      if (!isToolCallStep(message)) continue;

      const requests = Array.isArray(message.tool_approval_requests) ? message.tool_approval_requests : [];

      if (requests.length === 0 || entry.runId !== run.id) return null;

      const seq = run.last_seq;

      return { id: run.id, lastSeq: typeof seq === 'number' && Number.isSafeInteger(seq) && seq >= 0 ? seq : 0 };
    }

    return null;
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
    const response = await this.#turn(session, prompt, toolNames, context, additionalContent, schema, this.#observerStepping(context));

    // Narrowed by #turn: with a schema it always returns the structured shape.
    return response as StructuredAgentResponse;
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
    // Refused before a run exists: a bad attachment is a mistake in the call,
    // and it should not cost a run, events or budget.
    const attachments = admitAttachments(prompt, additionalContent);
    await session.keepMode();
    const mode = this.#modes.forAgent(session.agent).resolve(await session.mode());
    const provider = (await session.provider()) ?? this.#setting(session, 'provider') ?? 'unknown';
    const model = (await session.model()) ?? this.#setting(session, 'model') ?? 'unknown';
    const runId = stepping?.runId ?? randomUUID();
    // A turnId/actor-only context is METADATA: the run takes exactly the path
    // and budget it would take with no context at all.
    const execution = executionContext(context);
    const run = this.#boundedRun(session, execution ?? RunContext.root(runId, new RunBudget(mode.maxSteps)));
    const thread = session.thread();
    const steps = stepping?.tagger;

    if (run.tooDeep()) {
      throw HarnessError.runNotPermitted(
        `This run is nested ${run.depth} deep, at or past the ceiling. Nobody debugs a tree that deep, ` +
          'and a configuration that produced one is a mistake worth reporting rather than executing.',
      );
    }

    steps?.bind(session.key(), runId, run.parentRunId, run.rootRunId);
    await session.beginRun(runId, mode.name, provider, model);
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
    });

    /** The calls whose tool was entered, or whose start is stored, for the error that ends the turn. */
    const started: StartedCall[] = [];
    try {
      let offered: HarnessTool[];
      if (session.agent === null && !this.#narrowRequestedTools) {
        const resolved = await this.#tools.resolve(toolNames ?? mode.tools, session);
        offered = this.#authorizer ? await this.#authorizer.allowed(session, resolved) : [...resolved.values()];
      } else offered = (await this.#offer(session, mode, toolNames)).tools;
      const storedMessages = await thread.messages();
      const scope = approvalToolScope(withOwnYeses(storedMessages).map(({ message }) => message));
      // A resume continues the paused run's step count; it never opens a new
      // allowance. Only for a root run: a child's steps are already on the
      // tree ledger its caller hands back in.
      // An empty send continues the turn at the tail: it starts from the steps
      // that turn has taken, paused or not, so no number of empty sends takes
      // a turn past its step budget. (Capped at the budget: a host's own
      // tool-call steps count against it, never above it.)
      if (prompt === '' && execution == null) run.ledger.recordSteps(Math.min(turnStepsSoFar(storedMessages), run.budget.maxSteps));
      if (scope !== null) {
        if (scope.legacy) console.warn('Pending approval has no valid stored tool scope; offering approved requests only.');
        offered = offered.filter(tool => scope.names.includes(tool.name)
          && (mode.tools.includes('*') || mode.tools.includes(tool.name)));
      }
      const called: string[] = [];

      // Decisions recorded since the run stopped are acted on FIRST, before a
      // new prompt is recorded, so the results land after the calls they answer
      // rather than after the new turn.
      const left = { open: false };
      offered = await this.#resolveApprovals(session, mode, offered, runId, called, started, scope?.legacy === true, run, left, steps, stepping?.locked === true);

      if (prompt !== '' && !left.open) {
        // With attachments, the shape prism-ts's UserMessage.toObject() writes:
        // the media parts, then the turn's own text as a trailing text part,
        // which fromObject() strips back off. Without them, unchanged.
        const turn: JsonObject =
          attachments.length === 0
            ? { type: 'user', content: prompt }
            : { type: 'user', content: prompt, additional_content: [...attachments, { text: prompt }], additional_attributes: {} };

        await thread.record([turn], runId, HARNESS_RECORDING);
      }

      return await this.#loop(session, mode, run, runId, provider, model, offered, called, started, schema, steps);
    } catch (error) {
      const line = startedCallsLine(started);
      markStartedCalls(error, line);
      // What ended the run is the error to report, also when its record cannot be written.
      await session.failRun(runId, failureText(error)).catch(() => {});
      if (context !== undefined) this.#reported.add(context);
      this.#emitFailure(run, session, runId, error, line);

      throw error;
    } finally {
      if (steps !== undefined) await rememberSeq(session, runId, steps);
    }
  }

  /** The app reads a subagent's error on `run.failed`, also when the subagent's own run did not begin. @internal */
  reportFailure(context: RunContext, session: Session, runId: string, error: unknown): void {
    if (!this.#reported.has(context)) this.#emitFailure(context, session, runId, error);
  }

  #emitFailure(run: RunContext, session: Session, runId: string, error: unknown, startedToolCalls: string | null = null): void {
    this.#events?.emit({
      type: 'run.failed',
      runId,
      sessionKey: session.key(),
      failure: failureText(error),
      ...(startedToolCalls === null ? {} : { startedToolCalls }),
      steps: run.ledger.steps,
      at: new Date().toISOString(),
    });
  }

  async #loop(
    session: Session,
    mode: AgentMode,
    run: RunContext,
    runId: string,
    provider: string,
    model: string,
    offered: readonly HarnessTool[],
    called: string[],
    started: StartedCall[],
    schema?: Readonly<JsonObject>,
    steps?: RunStepTagger,
  ): Promise<AgentResponse> {
    const thread = session.thread();
    let text = '';
    let finishReason = 'stop';

    for (;;) {
      // BEFORE the step, never after. Checking afterwards means the step that
      // broke the limit has already been paid for.
      const exhausted = run.ledger.exhaustion(run.budget);

      if (exhausted !== null) {
        return await this.#finish(session, runId, called, 'budget_exhausted', text, run, exhausted);
      }

      steps?.stepStart();
      const messages = await thread.read();
      offered = stillOffered(offered, mode, await this.#currentMode(session, mode), messages);
      const request: LlmRequest = {
        systemPrompt: mode.systemPrompt,
        // Every result directly after its own step, a replaced step's too (G-412).
        messages: requestView(messages, (name) => mode.needsApproval(name)),
        tools: offered,
        provider,
        model,
        providerOptions: mode.providerOptions,
        ...(run.budget.maxOutputTokensPerCall === null ? {} : { maxOutputTokens: run.budget.maxOutputTokensPerCall }),
        ...(schema === undefined ? {} : { schema }),
      };
      let response: LlmResponse;
      try {
        response = await this.#client(request);
      } catch (error) {
        // The request may have been answered, and paid for, before it failed: its cost is unknown, not zero.
        if (!refusedBeforeGenerating(error)) run.ledger.recordCost(null);
        throw error;
      }

      run.ledger.recordSteps(1);
      run.ledger.recordCost(response.costUsd ?? null);
      // Two calls under one id: no result and no approval could say whose it is. Nothing of the reply is stored, and none of
      // its calls runs. A reply that failed runs nothing either way.
      // An entry that is no object is no call, and what is no list holds none: the reply itself is kept.
      const given = (Array.isArray(response.toolCalls) ? response.toolCalls as readonly LlmToolCall[] : []).filter((call): boolean => typeof call === 'object' && call !== null);
      const ids = given.map((call) => idText(call.id)).filter((id) => id !== '');
      if (new Set(ids).size !== ids.length && response.finishReason !== 'error' && response.finishReason !== 'unknown') {
        steps?.error('duplicate_tool_call_id');
        throw HarnessError.duplicateToolCallId();
      }
      // A call without a name can be no tool's: the whole reply is refused too, before any of its calls runs.
      if (given.some((call) => showsNothing(idText(call.name))) && response.finishReason !== 'error' && response.finishReason !== 'unknown') {
        steps?.error('tool_not_available');
        throw HarnessError.toolNotAvailable('', offered.map(({ name }) => name));
      }
      text = response.text;
      finishReason = response.finishReason;

      // A client can hand back arguments it could not parse. Such a call is
      // recorded with none, asks nobody and runs nothing: the model is told.
      const unusable = new Set<LlmToolCall>();
      const toolCalls = given.map((call) => {
        // The run's own object: what the client does to its reply later changes nothing here. Arguments given as text are read into one.
        const read = usableArguments(call.arguments);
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

      // The next step's request is built from the row recorded here, so it keeps
      // what a provider needs sent back: each call's arguments and provider ids,
      // the turn's provider state, and the approvals it is waiting on (G-58).
      const answering = schema !== undefined && toolCalls.length === 0;
      const metadata: JsonObject | undefined = answering
        ? { ...(response.additionalContent ?? {}), structured: response.structured ?? null }
        : (response.additionalContent as JsonObject | undefined);
      // The calls the reply does not show as the application's to run, decided once: nobody is asked about them, and none runs.
      // A failed reply asks nobody and runs nothing.
      const unasked = assistantRow(response.text, toolCalls, metadata, []);
      // The mode can have been switched while the model was answering: the one the session has now says whether a person is
      // asked. Where it cannot be read, no call that needs nobody runs, below.
      const current = await this.#currentMode(session, mode).catch(() => mode);
      const notShown = new Set(failedFinish === null ? toolCalls.filter((call) => approvalExpires(unasked, call)) : []);
      const gated = failedFinish === null ? toolCalls.filter((call) => !unusable.has(call) && inMode(current, mode, call.name) && current.needsApproval(call.name) && !notShown.has(call)) : [];
      const requests: ApprovalRequestEntry[] = gated.map((call) => ({
        approval_id: `apr_${randomUUID().replaceAll('-', '')}`,
        tool_call_id: call.id,
        arguments_format: ARGUMENTS_AS_SENT,
      }));

      const row: JsonObject = assistantRow(response.text, toolCalls, metadata, requests);
      if (requests.length > 0) row.harness_tool_names = offered.map(tool => tool.name);
      const [recordedStep] = await thread.record([row], runId, HARNESS_RECORDING);

      if (failedFinish !== null) {
        // The code travels; nothing the provider said does.
        steps?.error('model_step_failed');
        // Complete the transcript with refusals, never approval requests, so a
        // later resume cannot dispatch calls from this failed response.
        if (toolCalls.length > 0) {
          await this.#recordOutcomes(session, runId, recordedStep?.position, toolCalls.map((call, at) =>
            ({ at, entry: toolResultEntry(call, `Not run: model step failed (${failedFinish}).`) })));
        }
        throw HarnessError.modelStepFailed(failedFinish);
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
      const results: { at: number; entry: ToolResultEntry }[] = [];

      for (const call of toolCalls) steps?.toolCall(call.id, call.name, call.arguments);

      for (const [at, call] of toolCalls.entries()) {
        if (gated.includes(call)) continue;
        if (unusable.has(call)) {
          const entry = toolResultEntry(call, notAnObject(call.name));
          steps?.toolResult(call.id, entry.result, { ok: false, code: 'tool_failed', refused: false });
          results.push({ at, entry });
          continue;
        }
        // The reply does not show that the call is the application's to run: as for an approval, it does not run.
        if (notShown.has(call)) {
          const entry = toolResultEntry(call, notForTheApp(call.name));
          steps?.toolResult(call.id, entry.result, { ok: false, code: 'tool_not_available', refused: true });
          results.push({ at, entry });
          continue;
        }
        let invoked: Invoked;
        try {
          // A result the application stored for the call while an earlier one ran is its outcome: it does not run.
          const position = recordedStep?.position;
          const rows = results.length === 0 ? [] : await thread.read();
          const index = rows.findIndex((entry) => entry.position === position);
          const stored = applicationResult(rows, index, at);
          if (stored !== undefined) {
            steps?.toolResult(call.id, stored, { ok: true });
            continue;
          }
          // One stored in a form nobody can read: the call may have run, and nothing is stored for it.
          if (index !== -1 && startedCalls(rows, index).has(at)) {
            steps?.toolResult(call.id, INTERRUPTED_RESULT, REFUSED_CALL);
            continue;
          }
          // An earlier call of the step, or another worker, can have switched the mode since the model was asked.
          const now = run.ledger.stopped(run.budget) ? 'stopped'
            : offered.some((tool) => tool.name === call.name) ? await this.#allowedNow(session, mode, offered, call.name) : 'run';
          const admitted = now === 'run' ? await this.#admitted(session, mode, offered, call) : now;
          // The run can have been stopped while the policies were asked.
          const ready = run.ledger.stopped(run.budget) ? 'stopped' : admitted;
          if (ready === 'stopped') {
            const entry = toolResultEntry(call, RUN_STOPPED);
            steps?.toolResult(call.id, entry.result, REFUSED_CALL);
            results.push({ at, entry });
            continue;
          }
          if (ready === 'ask' || ready === 'gone') {
            const entry = toolResultEntry(call, ready === 'ask' ? needsApprovalNow(call.name) : notAvailable(call.name));
            steps?.toolResult(call.id, entry.result, ready === 'ask' ? REFUSED_CALL : { ok: false, code: 'tool_not_available', refused: true });
            results.push({ at, entry });
            continue;
          }
          if (ready === 'not authorized') throw HarnessError.callNotAuthorized(call.name);
          called.push(call.name);
          run.ledger.recordCall();
          if (ready.args !== null) started.push({ name: call.name, id: idText(call.id) });
          invoked = await this.#invoke(ready, call);
        } catch (error) {
          // The calls before this one are done: their results are kept. This error ends the run, also when they cannot be stored.
          await this.#recordOutcomes(session, runId, recordedStep?.position, results).catch(() => {});
          throw error;
        }
        steps?.toolResult(call.id, invoked.entry.result, invoked.outcome);
        results.push({ at, entry: invoked.entry });
      }

      await this.#recordOutcomes(session, runId, recordedStep?.position, results);

      // After the results, as core yields them: the calls that ran, then the
      // ones waiting on a person.
      for (const request of requests) steps?.approvalRequest(request.approval_id, request.tool_call_id);
      steps?.stepFinish(response.text);

      if (requests.length > 0) {
        // FAILS CLOSED. The gated calls have not run, and the requests are in
        // the thread, so a different process can resume after a person answers.
        return {
          runId,
          text,
          steps: run.ledger.steps,
          toolCalls: called,
          finishReason: 'awaiting_approval',
          pendingApprovals: gated.map((call, index) => ({
            id: requests[index]!.approval_id,
            toolCallId: call.id,
            tool: call.name,
            arguments: clone(call.arguments),
          })),
          stoppedBecause: null,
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
   * Read right before a call runs: whether its tool is still one of the run's
   * and may still be offered ('gone' when not, or when that cannot be read), and whether the mode now
   * asks a person about it ('ask'). What the offer policy throws ends the run.
   */
  async #allowedNow(session: Session, mode: AgentMode, offered: readonly HarnessTool[], tool: string): Promise<'run' | 'ask' | 'gone'> {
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
    return current.needsApproval(tool) ? 'ask' : 'run';
  }

  /** The mode the session has now, and the tool of the run while that mode and the newest pause have it; null when not, or when that cannot be read. */
  async #inModeNow(session: Session, mode: AgentMode, offered: readonly HarnessTool[], tool: string, messages?: readonly ThreadMessage[]): Promise<{ current: AgentMode; held: HarnessTool } | null> {
    try {
      const current = await this.#currentMode(session, mode);
      const held = stillOffered(offered, mode, current, messages ?? await session.thread().messages()).find(({ name }) => name === tool);
      return held === undefined ? null : { current, held };
    } catch {
      return null;
    }
  }

  /**
   * Asks every policy the call still has to pass, before it counts as started: what one throws ends the run, and the call
   * has neither a start nor a result. The mode can have been switched while a policy was asked, so it is read once more
   * after the last one: here, or, for an `approved` call, in the step that stores its start. Returns the tool to run with
   * its arguments, or why it does not run: its tool is 'gone', a policy said no, or the mode now asks a person.
   */
  async #admitted(session: Session, mode: AgentMode, offered: readonly HarnessTool[], call: LlmToolCall, approved = false): Promise<Ready | 'ask' | 'gone' | 'not authorized'> {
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
      if (now.current.needsApproval(call.name)) return 'ask';
    }
    return { tool: behind, args };
  }

  /**
   * Record the outcomes of a step's calls, each with its place in the step, in
   * one row that names the step: a step recorded while a call runs never takes
   * the call's result (G-407). A result the application stored for a call
   * stands: no outcome is recorded beside it.
   */
  async #recordOutcomes(session: Session, runId: string, position: number | undefined, outcomes: readonly { at: number; entry: ToolResultEntry }[]): Promise<void> {
    if (outcomes.length === 0) return;
    await session.thread().recordDecided((messages) => {
      const index = messages.findIndex((entry) => entry.position === position);
      const [standing, stands] = [standingResults(messages, index, true), standingResults(messages, index, false)];
      const entries = outcomes.filter(({ at, entry }) => !(isOutcome(entry.result) ? standing : stands).has(at)).map(({ entry }) => entry);
      return entries.length === 0 ? [] : [answeringStep(toolResultRow(entries), position)];
    }, runId, HARNESS_RECORDING);
  }

  /**
   * Act on the decisions recorded for the last turn that stopped for a person.
   *
   * The model is NOT asked again. Asked again, a provider issues the call
   * afresh under a new id, and a decision recorded against the old one never
   * matches. The calls that stopped the run are answered where they are:
   *
   * - approved: run, unless it has a result or a stored start;
   * - denied: the reason, as the result the model sees;
   * - no decision: refused, "No approval response provided", or that it may have
   *   run (`notStartedText`). Record every
   *   decision before resuming.
   *
   * A call that has a result when it is looked at under the lock is not started, whatever
   * its decision says. The results are recorded as one tool result row holding
   * every result and decision for the turn, as the reference writes it. A
   * result the application stores for a call meanwhile stands: no outcome is
   * recorded beside it.
   */
  async #resolveApprovals(
    session: Session,
    mode: AgentMode,
    offered: HarnessTool[],
    runId: string,
    called: string[],
    started: StartedCall[],
    legacyDiagnosticEmitted: boolean,
    run: RunContext,
    /** Set where an approved call was left waiting because the run was stopped. */
    left: { open: boolean },
    steps?: RunStepTagger,
    alreadyLocked = false,
  ): Promise<HarnessTool[]> {
    // Nothing is stored for such a call of an application's step, so the application is told here.
    // Once for each call, and under the session lock, so that a result recorded meanwhile is seen.
    if (steps !== undefined && unstoredCalls(await session.thread().read()).calls.length > 0) {
      const tell = async (live: Session): Promise<void> => {
        const messages = await live.thread().read();
        const { position, calls } = unstoredCalls(messages);
        const recordedAt = messages.find((entry) => entry.position === position)?.recordedAt ?? '';
        const told = calls.length === 0 ? [] : await live.tellingOnce({ position, recordedAt }, calls);
        for (const { at, id, result } of calls) if (told.includes(at)) steps.toolResult(id, result, { ok: false, code: 'approval_denied', refused: true });
      };
      if (alreadyLocked) await tell(session);
      else await session.lock(tell, this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS, this.#setting(session, 'lock_wait') ?? RESOLUTION_WAIT_SECONDS);
    }

    // A read without the lock first: nearly every send() has nothing to resolve
    // and should not wait on the session lock to find that out.
    if ((await this.#unresolved(session, mode)) === null) return offered;

    // Then under the session lock, reading again inside it. Two workers resuming
    // the same session at once would otherwise both find the approved call with
    // no result, and both run it. The second now waits, finds the result the
    // first recorded, and runs nothing. If it cannot get the lock it throws
    // SessionLocked, and nothing runs. A streamed turn already holds that lock
    // for the whole turn, and the lock is not reentrant, so it resolves in place.
    const resolve = async (live: Session): Promise<HarnessTool[]> => {
      const work = await this.#unresolved(live, mode);

      if (work === null) {
        // Nothing to answer in what is read now. A step whose call nothing is stored for still bounds the turn.
        const scope = approvalToolScope(withOwnYeses(await live.thread().messages()).map(({ message }) => message));
        return scope === null ? offered : offered.filter((tool) => scope.names.includes(tool.name));
      }

      // Work can change while waiting. Its calls, decisions AND scope must
      // come from the same locked snapshot, and bound the continuation too.
      if (work.scope?.legacy && !legacyDiagnosticEmitted) console.warn('Pending approval has no valid stored tool scope; offering approved requests only.');
      const bounded = offered.filter(tool => work.scope?.names.includes(tool.name) === true);

      const resolved: ToolResultEntry[] = [];
      // The calls this run marked as started, by their place: their outcome is this run's to record.
      const mine = new Set<number>();
      // The calls that did not start because the step was replaced since this run began to answer it, by their place.
      const replacedSince = new Set<number>();
      // The calls nobody had answered when this run looked, by their place, with what the model reads of them.
      const unanswered = new Map<number, ToolResultEntry>();
      // An answer to one of them was stored since: the step is resolved again.
      let answeredSince = false;
      // What ended the run at one of the calls: thrown once the outcomes of the calls before it are recorded.
      let failure: { error: unknown } | undefined;

      try {
        for (const [offset, call] of work.calls.entries()) {
          const input = { id: call.id, name: call.name, arguments: call.arguments, resultId: call.result_id };
          const approvalId = work.approvalIds.get(call.id);
          const decision = approvalId === undefined ? undefined : work.decisions.get(approvalId);
          const at = work.indices[offset]!;

          if (work.unclear.has(at)) {
            // Which answer is for the call cannot be told: it does not run, and a reason the person gave is what the model reads.
            const entry = toolResultEntry(input, work.unclear.get(at)!);
            steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
            resolved.push(entry);
          } else if (work.repeated) {
            // The step repeats a call id, so no decision can be told apart from
            // another (G-392): none of its gated calls runs, whatever was decided.
            const entry = toolResultEntry(input, REPEATED_CALL_ID_RESULT);
            steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
            resolved.push(entry);
          } else if (decision?.approved === true && work.step.tool_approval_requests.filter((request) => request.tool_call_id === call.id).length > 1) {
            // The last guard, on the very step the calls are run from: a call two questions name never runs, whatever was found unclear.
            const entry = toolResultEntry(input, ASKED_MORE_THAN_ONCE);
            steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
            resolved.push(entry);
          } else if (decision?.approved === true && (work.unusable.has(call.id) || copiedArguments(call.arguments) === null)) {
            // Recorded without arguments, as the thread view gives such a call.
            const entry = toolResultEntry({ ...input, arguments: {} }, notStartedText(await live.thread().messages(), work.stepIndex, mode.needsApproval(call.name), notAnObject(call.name)));
            steps?.toolResult(call.id, entry.result, { ok: false, code: 'tool_failed', refused: false });
            resolved.push(entry);
          } else if (decision?.approved === true && work.ambiguous.has(call.id)) {
            // Stored by 0.11.1 or earlier, which wrote no marker; 0.11.0 stored
            // a bare number or boolean as no arguments. Not run, and recorded
            // without arguments; the model is told to call again, and a new
            // call is a new approval for the person.
            const entry = toolResultEntry({ ...input, arguments: {} }, notStartedText(await live.thread().messages(), work.stepIndex, mode.needsApproval(call.name), expiredApproval(call.name)));
            this.#events?.emit({
              type: 'tool_approval_expired',
              runId,
              sessionKey: live.key(),
              tool: call.name,
              argsDigest: NO_ARGUMENTS_DIGEST,
              decidedBy: 'policy',
            });
            steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
            resolved.push(entry);
          } else if (decision?.approved === true && approvalExpires(work.step as unknown as JsonObject, call)) {
            // The stored step does not show that the call is the application's to
            // run. Not run; a new call is a new approval for the person.
            const entry = toolResultEntry(input, notStartedText(await live.thread().messages(), work.stepIndex, mode.needsApproval(call.name), expiredApproval(call.name)));
            this.#events?.emit({
              type: 'tool_approval_expired',
              runId,
              sessionKey: live.key(),
              tool: call.name,
              argsDigest: argsDigest(call.arguments),
              decidedBy: 'policy',
            });
            steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
            resolved.push(entry);
          } else if (decision?.approved === true) {
            // G-410: started only while the call is still open, read again now:
            // no result, no started row, its approval still standing and its step
            // not replaced. The started row is recorded under the lock of that
            // read, so nothing can land between the two, and BEFORE the tool runs,
            // so a result that is never written can never make it run again.
            const { position } = work;
            // The policies are asked first, outside the thread's lock, and only about a call that could start: where one
            // throws, the approval stands and no start is recorded. The person's yes stands under a new mode too, but the
            // tool has to be one of it.
            const open = this.#stillOpen(await live.thread().read(), work.stepIndex, at, approvalId!);
            left.open = open && run.ledger.stopped(run.budget);
            if (left.open) break;
            const ready = !open ? null : await this.#allowedNow(live, mode, bounded, call.name) === 'gone' ? 'gone' : await this.#admitted(live, mode, bounded, input, true);
            if (ready === 'ask' || ready === 'gone' || ready === 'not authorized') {
              const entry = toolResultEntry(input, ready === 'not authorized' ? notAuthorized(call.name) : notAvailable(call.name));
              steps?.toolResult(call.id, entry.result, ready !== 'not authorized' ? { ok: false, code: 'tool_not_available', refused: true } : REFUSED_CALL);
              resolved.push(entry);
              continue;
            }
            let gone = false;
            const mark = position === undefined || ready === null ? [] : await live.thread().recordDecided(async (messages) => {
              if (!this.#stillOpen(messages, work.stepIndex, at, approvalId!)) return [];
              // The mode can have been switched while the policies were asked.
              gone = await this.#inModeNow(live, mode, bounded, call.name, messages) === null;
              left.open = run.ledger.stopped(run.budget);
              return left.open || gone ? [] : [startedRow(call, approvalId!, position)];
            }, runId, HARNESS_RECORDING);
            // The run was stopped: this call and those after it keep waiting, their approvals stored, for a run that may go on.
            if (left.open) break;
            if (gone) {
              const entry = toolResultEntry(input, notAvailable(call.name));
              steps?.toolResult(call.id, entry.result, { ok: false, code: 'tool_not_available', refused: true });
              resolved.push(entry);
              continue;
            }
            if (mark.length === 0) {
              const messages = await live.thread().read();
              // A no given since the first look is why: the model reads the person's reason, as for any other no.
              const no = this.#deniedSince(messages, work.stepIndex, at, approvalId!);
              if (no !== undefined) work.decisions.set(approvalId!, no);
              // A result the application stored since is the call's outcome. A call another worker has started since may
              // have run, and one it answered without a start did not: that worker records the outcome, nothing is
              // recorded here.
              const result = applicationResult(messages, work.stepIndex, at);
              const elsewhere = startedCalls(messages, work.stepIndex).has(at) ? INTERRUPTED_RESULT : storedResult(messages, work.stepIndex, at);
              const replaced = result === undefined && elsewhere === undefined && no === undefined && supersededAt(messages, work.stepIndex) !== -1;
              if (replaced) replacedSince.add(at);
              const why = replaced ? replacedText(messages, work.stepIndex) : NOT_OPEN_RESULT;
              const entry = toolResultEntry(input, result ?? elsewhere ?? (no === undefined ? refusedCalls(messages, work.stepIndex).get(at)?.read ?? why : no.reason || 'User denied tool execution'));
              steps?.toolResult(call.id, entry.result, result === undefined ? { ok: false, code: 'approval_denied', refused: true } : { ok: true });
              resolved.push(entry);
              continue;
            }
            mine.add(at);
            if (ready!.args !== null) started.push({ name: call.name, id: idText(call.id) });
            called.push(call.name);
            run.ledger.recordCall();
            const invoked = await this.#runApproved(ready!, input);
            steps?.toolResult(call.id, invoked.entry.result, invoked.outcome);
            resolved.push(invoked.entry);
          } else {
            // Denied, or never answered: either way not approved, and refused.
            const entry = toolResultEntry(input, decision === undefined
              ? notStartedText(await live.thread().messages(), work.stepIndex, mode.needsApproval(call.name), 'No approval response provided')
              : (decision.reason || 'User denied tool execution'));
            // Told once it is recorded: an answer can still arrive until then.
            if (decision === undefined) unanswered.set(at, entry);
            else steps?.toolResult(call.id, entry.result, { ok: false, code: 'approval_denied', refused: true });
            resolved.push(entry);
          }
        }
      } catch (error) {
        failure = { error };
      }

      // A replaced step's calls are answered with their own rows, kept out of
      // this step's results (G-397).
      const replacedRows = (messages: readonly ThreadMessage[]) => replacedStepCalls(messages, (name) => mode.needsApproval(name))
        .filter(({ position }) => work.replaced.some((step) => step.position === position)).map(({ position, calls, texts }) => ({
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
      // Read once more where nothing can be stored in between. A result the application stored for a call stands:
      // no outcome is recorded beside it. A call another worker started or answered is that worker's to record. The
      // outcome of a call started here is recorded also when another worker recorded meanwhile that it did not run:
      // the later result is the one that is read. One entry was made for each call, in order.
      await live.thread().recordDecided((messages) => {
        // A yes or a no stored since for a call nobody had answered is not lost: nothing is recorded for the call here.
        const given = new Set(withOwnYeses(messages).slice(work.stepIndex + 1).flatMap(({ message }) => threadView([message]))
          .flatMap((row) => (row.type === 'tool_result' ? (row as ToolResultRow).tool_approval_responses : [])).map(({ approval_id }) => approval_id));
        const reopened = new Set([...unanswered.keys()].filter((at) => {
          const asked = work.approvalIds.get(work.calls[work.indices.indexOf(at)]!.id);
          return asked !== undefined && given.has(asked);
        }));
        for (const at of reopened) unanswered.delete(at);
        answeredSince = reopened.size > 0;
        const application = applicationResults(messages, work.stepIndex, true);
        const answered = resultOwners(messages).get(work.stepIndex);
        const started = startedCalls(messages, work.stepIndex);
        const open = resolved.map((entry, nth) => ({ entry, at: work.indices[nth]! }))
          .filter(({ at }) => !reopened.has(at) && (mine.has(at) ? !application.has(at) : answered?.has(at) !== true && !started.has(at)));
        const fresh = open.filter(({ at }) => !replacedSince.has(at)).map(({ entry }) => entry);
        // Stored as every other answer to a replaced step is; nothing where the call may have run before.
        const late = replacedText(messages, work.stepIndex) === INTERRUPTED_RESULT ? [] : open.filter(({ at }) => replacedSince.has(at)).map(({ entry }) => entry);
        // Nor is an earlier result repeated after a newer one for the same call.
        const newer = new Set(messages.slice(work.read).flatMap(({ message }) => threadView([message]))
          .flatMap((row) => (row.type === 'tool_result' ? (row as ToolResultRow).tool_results : [])).map(({ tool_call_id }) => tool_call_id));
        const earlier = work.results.filter(({ tool_call_id }) => !newer.has(tool_call_id));
        return [
          ...replacedRows(messages),
          ...(late.length === 0 ? [] : [{ ...toolResultRow(late), [REPLACED_STEP_KEY]: { position: work.position! } }]),
          ...(fresh.length === 0 ? [] : [answeringStep(toolResultRow([...earlier, ...fresh], [...work.decisions.values()]), work.position)]),
        ];
      }, runId, HARNESS_RECORDING)
        // What ended the run at a call is the error to report, also when the outcomes before it cannot be stored.
        .catch((error: unknown) => { throw failure === undefined ? error : failure.error; });
      for (const { tool_call_id, result } of unanswered.values()) steps?.toolResult(tool_call_id, result, { ok: false, code: 'approval_denied', refused: true });
      if (failure !== undefined) throw failure.error;
      // Read, bounded and run like any other: the mode, the limits and a cancel are looked at again. It ends, because
      // every further pass needs an answer that was not there before.
      if (answeredSince) return await resolve(live);
      // Only replaced steps were answered: this turn's tools are not narrowed,
      // unless the newest step still holds a call that nothing is stored for.
      return work.calls.length === 0 && work.scope === null ? offered : bounded;
    };

    if (alreadyLocked) return await resolve(session);

    return await session.lock(
      resolve,
      this.#setting(session, 'lock_ttl') ?? RESOLUTION_LOCK_SECONDS,
      this.#setting(session, 'lock_wait') ?? RESOLUTION_WAIT_SECONDS,
    );
  }

  /**
   * The gated calls of the last tool-calling turn that have no result yet, with
   * what is needed to answer them, or null when there are none.
   */
  async #unresolved(session: Session, mode: AgentMode): Promise<{
    /** The step as the replay view holds it: every check of an approval reads this one, and the calls run from it. */
    step: AssistantRow;
    calls: AssistantRow['tool_calls'];
    /** Every result recorded after the step, as the replay view holds them (each occurrence). */
    results: ToolResultEntry[];
    decisions: Map<string, ApprovalDecisionEntry>;
    approvalIds: Map<string, string>;
    /** The step repeats a tool call id: none of its gated calls may run (G-392). */
    repeated: boolean;
    /** What the model reads of each call of which it is not clear which question asks about it, by its step position. */
    unclear: Map<number, string>;
    /** How many rows the thread held when it was read. */
    read: number;
    /** Earlier parked steps a later tool-call step replaced, with their unanswered gated calls (G-397). */
    replaced: { position: number; calls: JsonObject[] }[];
    /** The step's stored index, and the step position of each call in `calls`. */
    stepIndex: number;
    indices: number[];
    /** The thread position of the step resolved here (its result row names it). */
    position: number | undefined;
    scope: ReturnType<typeof approvalToolScope>;
    unusable: Set<string>;
    ambiguous: Set<string>;
  } | null> {
    const messages = await session.thread().read();
    const rows = messages.map((entry) => entry.message);
    const view = threadView(rows);
    const replaced = replacedStepCalls(messages, (name) => mode.needsApproval(name));
    // ONE step selection (G-408): the newest stored row that is a tool-call
    // step by the one rule, and the same step in the replay view (the view
    // keeps every assistant row, in order). The calls answered here, the
    // results counted for them, the replaced check and the position the result
    // row names all come from it.
    let stored = rows.length - 1;
    while (stored >= 0 && !isToolCallStep(rows[stored])) stored -= 1;
    if (stored === -1) return null;
    const ordinal = rows.slice(0, stored).filter((row) => isToolCallStep(row)).length;
    let index = -1;
    for (let at = 0, seen = 0; at < view.length; at += 1) {
      if (!isToolCallStep(view[at])) continue;
      if (seen === ordinal) { index = at; break; }
      seen += 1;
    }
    if (index === -1) return null;

    const assistant = view[index] as AssistantRow;
    // EVERY result and decision recorded after the step, not only the first
    // run of result rows: a row of another kind between them (a note, a
    // system row) must not hide a result and let its call run again
    // (G-397, G-399). A later entry for an id replaces an earlier one.
    // What the run repeats beside the outcomes it stores, each as the replay view holds it, never folded by call id alone (G-402).
    const results = threadView(repeatableRows(messages, stored)).flatMap((row) => (row.type === 'tool_result' ? (row as ToolResultRow).tool_results : []));
    // An approval belongs to the step that first asked for it: a later row
    // repeating its id (a copy a host recorded) asks for nothing, so one
    // decision never decides a call of another step (G-408).
    const askedBefore = askedEarlier(messages, stored);
    const approvalIds = new Map(assistant.tool_approval_requests.filter((request) => !askedBefore.has(request.approval_id))
      .map((request) => [request.tool_call_id, request.approval_id]));
    // A yes to any other question is not kept: it would be repeated beside the outcomes, behind the step that asks it.
    const asksFirst = new Set(assistant.tool_approval_requests.map(({ approval_id }) => approval_id).filter((id) => !askedBefore.has(id)));

    // Read before any decision is used: a map keyed by a repeated call id
    // would hand one approval to every call carrying it (G-392).
    const repeated = repeatsCallIds(assistant.tool_calls as unknown as JsonObject[], questionsApart(assistant.tool_approval_requests as unknown as JsonObject[]));

    // A call that has a result is DONE, whatever its decision says. A call that
    // needs nobody is not this method's to run. In a step that repeats a call
    // id a result by id cannot say whose it is, so its gated calls stay open
    // until there are as many results for the id as calls carrying it.
    // Counted on the rows as stored: the replay view folds results by id.
    // A DENIAL is final (G-401), as when it was written: any denial recorded
    // for an approval decides it, from a racing writer or a row recorded before
    // the rule too. Read row by row, as stored: the replay view folds rows.
    const decisions = new Map<string, ApprovalDecisionEntry>();
    for (const row of withOwnYeses(messages).slice(stored + 1).flatMap(({ message }) => threadView([message]))) {
      if (row.type !== 'tool_result') continue;
      for (const entry of (row as ToolResultRow).tool_approval_responses) {
        if (entry.approved && !asksFirst.has(entry.approval_id)) continue;
        decisions.set(entry.approval_id, standingDecision(decisions.get(entry.approval_id), entry));
      }
    }
    // A started call keeps the decision it started under: a decision written
    // after it started (straight into the thread) is not recorded beside its
    // outcome (G-411).
    for (const [approvalId, entry] of startedDecisions(messages, stored)) if (decisions.has(approvalId)) decisions.set(approvalId, entry);
    // Which of its calls already has an outcome: each result belongs to one
    // call, matched by id and the arguments it records, in the segment it sits
    // in or an earlier step's, never by id alone (G-392, G-397).
    const done = stored >= 0 ? resultOwners(messages).get(stored) ?? new Set<number>() : new Set<number>();
    // A superseded step is never resolved here: it is answered as replaced
    // (G-397), and nothing of it runs.
    // A call a started row names with no result may have run, and is never
    // run again (G-410). It is not answered here: nothing is stored for it,
    // so a result that lands later (the call still running in another
    // worker) is its one outcome. The request the model is sent answers it
    // as interrupted until then (G-414, requestView). A call that needs
    // nobody and that no request names is not this method's either (G-412).
    const started = startedCalls(messages, stored);
    // The calls of which it is not clear which question asks about them, and those an earlier version may have
    // started: none runs. Where one may have run, nothing is stored for it, as for a started call.
    const unclear = unclearTexts(messages, stored, assistant as unknown as JsonObject);
    const unstored = unstoredTexts(messages, stored, assistant as unknown as JsonObject);
    // A call that needed nobody when its step was recorded may have run: a mode switched since does not make it one that waits.
    const asks = (name: string, at: number): boolean => mode.needsApproval(name) && !neededNobody(messages, stored, assistant as unknown as JsonObject, at);
    const open = stored >= 0 && supersededAt(messages, stored) !== -1
      ? []
      : assistant.tool_calls.map((call, at) => ({ call, at })).filter(({ call, at }) => !done.has(at) && !started.has(at) && !unstored.has(at) && (repeated
        ? asks(call.name, at)
        : approvalIds.has(call.id) || unclear.has(at) || asks(call.name, at)));
    const calls = open.map(({ call }) => call);
    // A result recorded for a refused call is not repeated beside the refusal.
    const others = repeated ? results : results.filter(({ tool_call_id }) => !calls.some(({ id }) => id === tool_call_id));
    const indices = open.map(({ at }) => at);

    return calls.length === 0 && replaced.length === 0 ? null : { step: assistant, calls, results: others, decisions, approvalIds, repeated, unclear, read: messages.length, replaced, stepIndex: stored, indices, position: messages[stored]?.position, scope: approvalToolScope(withOwnYeses(messages).map(({ message }) => message)), unusable: unusableStoredCalls([rows[stored]!]), ambiguous: ambiguousCalls(assistant) };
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
    if (unclearTexts(messages, stepIndex, stepAt(messages, stepIndex)).has(at)) return false;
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

  /** The first no recorded for the approval of a call that has neither started nor a result. */
  #deniedSince(messages: readonly ThreadMessage[], stepIndex: number, at: number, approvalId: string): ApprovalDecisionEntry | undefined {
    if (resultOwners(messages).get(stepIndex)?.has(at) === true || startedCalls(messages, stepIndex).has(at)) return undefined;
    return messages.slice(stepIndex + 1).flatMap((entry) => threadView([entry.message]))
      .flatMap((row) => (row.type === 'tool_result' ? (row as ToolResultRow).tool_approval_responses : []))
      .find((entry) => entry.approval_id === approvalId && !entry.approved);
  }

  /**
   * Run a call a person approved, or record why it could not run.
   *
   * Recorded rather than thrown: its start is stored, so a refusal that only
   * shows when the tool runs is the call's one result.
   */
  async #runApproved(ready: Ready, call: LlmToolCall): Promise<Invoked> {
    try {
      return await this.#invoke(ready, call);
    } catch (error) {
      if (error instanceof HarnessError && error.code === 'call_not_authorized') {
        return { entry: toolResultEntry(call, notAuthorized(call.name)), outcome: REFUSED_CALL };
      }

      throw error;
    }
  }

  async #invoke({ tool, args }: Ready, call: LlmToolCall): Promise<Invoked> {
    if (args === null) {
      return { entry: toolResultEntry(call, notAnObject(call.name)), outcome: { ok: false, code: 'tool_failed', refused: false } };
    }

    // Each call gets its own refusal cell: a gate inside the tool (a subagent
    // the tree would not run, a refused task completion) says so there, and
    // nothing another call, run or session does can reach it.
    const settled = await settleWithRefusalScope(async () => await tool.handle(args));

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

    return {
      entry: toolResultEntry(call, `The tool failed: ${error instanceof Error ? error.message : String(error)}`),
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
  ): Promise<AgentResponse> {
    await session.completeRun(runId, finishReason, called);
    this.#events?.emit({
      type: 'run.finished',
      runId,
      sessionKey: session.key(),
      finishReason,
      toolCalls: called,
      steps: run.ledger.steps,
      costUsd: run.ledger.unmeteredRuns > 0 ? null : run.ledger.costUsd,
      at: new Date().toISOString(),
    });

    return {
      runId,
      text,
      steps: run.ledger.steps,
      toolCalls: called,
      finishReason,
      pendingApprovals: [],
      stoppedBecause,
    };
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

/** Where decisions are made durable, for every path that takes them. */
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
 * Returns, for each decision given and in its order, the decision that
 * STANDS for its approval (G-401) once these are recorded, and for a denial that
 * counts for several questions one for each of them: a denial is final.
 * A decision is written only when it changes what stands: a first decision,
 * or a denial after an approval (a person can revoke an approval before the
 * call starts). An approval after a denial, or a repeat, records nothing.
 *
 * Read, decided and written under ONE lock of the thread, the lock a started
 * row is written under too: a denial is either there before its call starts,
 * and the call does not start, or it is refused.
 *
 * Refused, with `approval_not_pending`: a decision for an id no stored step asks
 * under and no stored decision names, but not a denial whose id shows nothing or looks
 * like the id of a question (`questionsDenied`); a decision for a step that was replaced
 * (G-397), a denial that comes too late, a first approval of a call that already
 * has a result, an approval of a call that may have run without one (`mayHaveRunUnasked`).
 * A denial that is recorded already never is. When one
 * decision of a list is refused, no approval of the list is recorded; its
 * denials that are in time are recorded FIRST, and only then the caller is told.
 *
 * With `only` 'denials' the approvals are checked and left for a second call.
 */
async function writeDecisions(session: Session, decisions: readonly ApprovalDecision[], only?: 'denials'): Promise<ApprovalDecision[]> {
  const run = await session.run();
  const standing = new Map<string, ApprovalDecision>();
  const refused: { approvalId: string; why: 'never asked' | 'replaced' | 'too late' | 'answered' | 'may have run' }[] = [];
  const denials: ApprovalDecision[] = [];
  const approvals: ApprovalDecision[] = [];
  let given: readonly ApprovalDecision[] = decisions;

  await session.thread().recordDecided((messages) => {
    const asked = askedUnder(messages);
    given = decisions.flatMap((decision) => questionsDenied(decision, asked));
    // Denials first: in one list a denial wins over an approval of the same question, in any order.
    const ordered = [...given.filter((decision) => !decision.approved), ...given.filter((decision) => decision.approved)];
    const newest = messages.reduce((last, { message }, index) => (isToolCallStep(message) ? index : last), -1);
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
    for (const decision of ordered) {
      const { approvalId, approved } = decision;
      const previous = standing.get(approvalId);
      if (refused.some((one) => one.approvalId === approvalId) || (!approved && previous?.approved === false)) continue;
      // A denial whose id shows nothing is stored: it stops the whole step.
      const why = previous === undefined && !asked.has(approvalId) && (approved || !showsNothing(approvalId)) ? 'never asked' as const : approvalSuperseded(messages, approvalId) ? 'replaced' as const
        : !approved && noComesTooLate(messages, approvalId) ? 'too late' as const
          : approved && previous === undefined && answeredWithout(messages, approvalId) ? 'answered' as const
            : approved && mayHaveRunUnasked(messages, approvalId) ? 'may have run' as const : null;
      if (why !== null) { refused.push({ approvalId, why }); continue; }
      const next = standingDecision(previous, decision);
      if (next === previous) continue;
      (approved ? approvals : denials).push(decision);
      if (!approved || only === undefined) standing.set(approvalId, next);
    }
    const fresh = [...denials, ...(refused.length > 0 || only !== undefined ? [] : approvals)];

    return fresh.length === 0 ? [] : [toolResultRow([], fresh.map((decision) => ({
      approval_id: decision.approvalId,
      approved: decision.approved,
      reason: decision.reason ?? null,
    })))];
  }, run?.id ?? null, HARNESS_RECORDING);

  if (refused.length > 0) {
    const ids = (list: readonly ApprovalDecision[]): string[] => [...new Set(list.map((decision) => decision.approvalId))];
    const denied = given.filter((decision) => !decision.approved && !refused.some((one) => one.approvalId === decision.approvalId));
    throw HarnessError.decisionsNotRecorded(refused, ids(approvals), ids(denied));
  }

  return given.map((decision) => standing.get(decision.approvalId) ?? decision);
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

/** The context a run EXECUTES under: a metadata-only context states no run tree. */
function executionContext(context: RunContext | undefined): RunContext | undefined {
  return context?.metadataOnly === true ? undefined : context;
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
    process.emitWarning(`prism-harness could not record the step sequence of run [${runId}]: ${String(error)}`);
  }
}
