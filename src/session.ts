import { AsyncLocalStorage } from 'node:async_hooks';
import { randomBytes } from 'node:crypto';
import { BlankTurns } from './blank-turns.js';
import { ParticipantRef, SessionAddress } from './address.js';
import { indexedStore, storeLockRank, StoreAddressIndex, underlyingStore } from './address-index.js';
import { writeAsRun, type RunWriteFence } from './lease-write.js';
import type { JsonObject, JsonValue } from './json.js';
import { isJsonObject } from './json.js';
import type { AppendLogStore, SessionStore } from './stores/session-store.js';
import { StoreTaskSource } from './store-task-source.js';
import type { StoreTaskSourceOptions } from './store-task-source.js';
import { HarnessError } from './errors.js';
import { Thread, forgetThreadSnapshot, warnUnconditioned } from './thread.js';
import { endedByStart, pausedApprovalIds, pendingApprovalIds, revocableApprovalIds, standingDecisions, stepRequests, storedBinding, supersededApprovals, unresolvedApprovalIds } from './thread-rows.js';
import type { ThreadMessage } from './thread.js';
import type { HarnessEvent } from './events.js';
import { RunTrees } from './run-trees.js';
import { RunIndex, RunOwners } from './runs.js';
import type { ModelBinding, RunContext } from './subagents.js';
import type { AgentRuntime } from './runtime.js';
import { PlansDisabled } from './plans/refusal.js';
import { InjectedInput, type InjectableMessage } from './injected-input.js';
import type { PlanHandle, Plans } from './plans/plans.js';
import { HOST_ACTOR, pendingView, recordCalls, settled, type CompleteOutcome, type PendingToolView } from './pending-tools.js';

/**
 * Who a session belongs to.
 *
 * A TYPE and an ID, not just an id: one application holds users and teams and
 * bots, and `7` means a different participant in each. The reference gets the
 * same pair from Eloquent's morph class and primary key.
 */
export interface Participant {
  type: string;
  id: string | number;
}

/** A subagent child's run tree and shared plan budget references (G-366). */
export interface ChildRefs {
  tree: { session: string; run: string } | null;
  planLedger: { session: string; plan: string } | null;
}

/** How many recent runs' trees a session keeps durably (G-381), as the reference does. */
const RUN_HISTORY = 20;

export interface RunState extends JsonObject {
  id: string;
  /** `awaiting_tool`: the run's step started a tool that outlasts the turn. */
  status: 'running' | 'completed' | 'failed' | 'awaiting_tool' | 'cancelled';
  mode?: string;
  provider?: string;
  model?: string;
  started_at?: string;
  /** The run tree the run belongs to (G-381): a tree of this runtime, `host` or `none`. */
  tree?: { session: string; run: string } | 'host' | 'none';
  /** The depth the run runs at, decided with its tree. */
  depth?: number;
  /** The last run step `seq` this run emitted, so a resumed stream continues it. */
  last_seq?: number;
  /**
   * The run had already ended (failed or completed) while its
   * step was held, and its held tools were cancelled. Its status stands.
   */
  held_cancelled?: boolean;
  /** The run's tags, so a cancel from another process carries them (G-285). */
  parent_run_id?: string | null;
  root_run_id?: string | null;
  turn_id?: string | null;
  /**
   * When the run stopped on an approval (G-285). A parked run in this port
   * stays `running` (send() returns `awaiting_approval` without closing it);
   * this says no process is executing it.
   */
  parked_at?: string;
  /** What a run a person cancelled would otherwise have ended as (G-285). */
  ended_as?: string;
}

/** The run tags `beginRun()` records (G-285), so a cancel from another process carries them. */
export interface RunTags {
  parentRunId?: string | null;
  rootRunId?: string | null;
  turnId?: string | null;
}

/**
 * What `Session.cancel()` did (G-285). The same wire strings in every port.
 *
 * - `ok`: the cancel flag is set. A running run stops at its next step or
 *   tool; a run parked on a person, or waiting on tools that outlast its
 *   turn, is settled now. A repeat cancel of a run still running is `ok`
 *   too, and announces nothing a second time. For a run that had already
 *   ended with its step still held, `ok` means its held tools were cancelled
 *   (the run keeps its status).
 * - `not-running`: one of this session's runs (the current one, or one of
 *   its last 20) that has ended, or whose cancel was already settled.
 *   Nothing changed.
 * - `no-turn`: this session has no run at all. Nothing changed.
 * - `unsupported`: this session cannot hold a cancel another process can see
 *   (it was built without a runtime, or its lock store cannot lock).
 *   Nothing changed.
 * - `refused`: the id is not one of this session's runs: malformed, padded,
 *   made up, or another session's. Nothing changed.
 */
export type CancelOutcome = 'ok' | 'not-running' | 'no-turn' | 'unsupported' | 'refused';

/**
 * What `Session.inject()` did (G-391.4). The same wire strings in every port.
 *
 * - `queued`: the message is in the session's durable inbox: the run delivers
 *   it at its next step boundary, or the next turn opens with it.
 * - `not-running`: the run is this session's but is not running: it ended,
 *   was cancelled, or is parked on an approval (decide it instead).
 * - `refused`: the run id is not one of this session's runs, or the message is
 *   not plain text within the size cap.
 * - `full`: the inbox already holds as many undelivered messages as it may.
 * - `unsupported`: this session's stores cannot hold an inbox another process
 *   can see.
 *
 * Nothing changed, for every outcome but `queued`.
 */
export type InjectOutcome = 'queued' | 'not-running' | 'refused' | 'full' | 'unsupported';

/** One undelivered injected message (G-391.4), as the inbox keeps it. */
export interface InjectionEntry {
  id: string;
  run_id: string;
  text: string;
  injected_at: string;
}

/** Where an approval stands (G-285). See `Session.approvalStatus()`. */
export type ApprovalStatus = 'pending' | 'approved' | 'denied' | 'cancelled' | 'superseded' | 'unknown';

/**
 * This port's run id: a lowercase RFC 4122 v4 UUID, as `randomUUID()` writes
 * it (the reference's ids are `run_` and 24 hex). Matched against the WHOLE
 * string with nothing trimmed or folded: JavaScript's `$` without the `m`
 * flag does not accept a trailing newline, and every character class here is
 * ASCII, so a padded, upper-cased or look-alike id is refused.
 */
const RUN_ID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;

/**
 * The run that asked for an approval id (G-285): the run id stored with the
 * tool-call step that FIRST asked for it (the G-408 rule), or null when no
 * step issued it. The run id is the thread's own column, written by
 * whoever recorded the step; it only ever names a run to LOOK UP, never one
 * this session may act on (cancel() takes its runs from the run slot and the
 * run history alone).
 */
function approvalRunId(entries: readonly ThreadMessage[], approvalId: string): string | null {
  const issued = entries.find((entry) => stepRequests(entry.message).some((request) => request.approval_id === approvalId));

  return typeof issued?.runId === 'string' && issued.runId !== '' ? issued.runId : null;
}

export interface SessionOptions {
  participant: Participant;
  scope: string;
  ephemeral: SessionStore;
  durable: SessionStore;
  /** How long ephemeral state lives. Null keeps it until forgotten. */
  ttlSeconds?: number | null;
  agent?: string | null;
  actor?: object;
  addressIndex?: StoreAddressIndex;
  maxAddressesPerParticipant?: number | null;
  /** Agent plans (G-360). Off unless given, enabled in its config, and turned on by the session's mode. */
  plans?: Plans;
  /** The runtime a plan's driver runs its turns on (`plan().advance()`). */
  runtime?: AgentRuntime;
  /** Who owns the runs this session begins (G-391.5). Default: no installation id, so nothing is indexed. */
  runOwners?: RunOwners;
}

/**
 * One participant's live runtime, reconstructed per turn.
 *
 * RESOLVED, NEVER HELD. Nothing survives in memory between turns, so a fresh
 * worker resolving the same address has to see the same active mode, the same
 * model and the same conversation as whatever set them. Everything here reads
 * through a store for that reason, rather than being a property that happens to
 * be populated.
 *
 * State is split deliberately:
 *
 *  - mode, model, provider and run bookkeeping are EPHEMERAL. Lose them and the
 *    next turn falls back to a default, which is a shrug.
 *  - the thread and stored capabilities are DURABLE.
 */
export class Session {
  readonly address: SessionAddress;
  readonly actor: object;
  readonly #addressIndex: StoreAddressIndex | undefined;
  readonly #rawDurable: SessionStore;
  readonly #rawEphemeral: SessionStore;
  readonly #lockStore: SessionStore;
  readonly scope: string;

  readonly participant: Participant;

  readonly #ephemeral: SessionStore;

  readonly #durable: SessionStore;

  readonly #ttlSeconds: number | null;

  readonly #plans: Plans | null;
  #runtime: AgentRuntime | null;
  readonly #runOwners: RunOwners;

  #cachedState: JsonObject | null = null;
  #resolutionOnly = false;
  #resolvedMode: string | null = null;
  /**
   * The lease token each run this Session object is running took (G-472 W2b,
   * F1/F2): its thread rows and its run state are written only while the
   * stored lease still holds it.
   */
  readonly #runLeases = new Map<string, { token: string; clock: () => number; parent: RunWriteFence | null }>();
  /**
   * The runner start THIS Session object is running (G-387 round 11), from
   * its commit (b) until its run ends: the start's own reads see what it
   * committed (mode, binding, refs, depth, ceiling, its run), every other
   * Session object on the child keeps the provisional rule until the task
   * row. In memory only: nothing stored can set it, and it dies with the run.
   */
  #ownStart: string | null = null;

  constructor(options: SessionOptions) {
    if (options.participant instanceof ParticipantRef && options.actor === undefined) throw new Error('Typed participants require an explicit authorization actor.');
    const strictIdentity = options.agent != null || options.participant instanceof ParticipantRef;
    this.participant = options.participant instanceof ParticipantRef ? options.participant : (strictIdentity ? Object.freeze({ ...options.participant }) : options.participant);
    this.address = new SessionAddress(this.participant, options.scope, options.agent ?? null);
    this.actor = options.actor ?? this.participant;
    const index = options.addressIndex ?? (this.address.agent !== null || options.participant instanceof ParticipantRef
      ? new StoreAddressIndex(options.durable, options.maxAddressesPerParticipant ?? null) : undefined);
    this.#addressIndex = index;
    this.#rawDurable = options.durable;
    this.#rawEphemeral = options.ephemeral;
    this.scope = options.scope;
    this.#ephemeral = index ? indexedStore(options.ephemeral, index, this.address, 'ephemeral') : options.ephemeral;
    this.#durable = index ? indexedStore(options.durable, index, this.address, 'durable') : options.durable;
    this.#lockStore = index && storeLockRank(options.durable) > storeLockRank(options.ephemeral) ? this.#durable : this.#ephemeral;
    this.#ttlSeconds = options.ttlSeconds ?? null;
    this.#plans = options.plans ?? null;
    this.#runtime = options.runtime ?? null;
    this.#runOwners = options.runOwners ?? new RunOwners();
    for (const key of strictIdentity ? ['address', 'actor', 'participant', 'scope'] : ['address', 'actor']) Object.defineProperty(this, key, { writable: false, configurable: false });
  }

  /**
   * The address this session is resolved by.
   *
   * Participant AND scope, because one participant holds several unrelated
   * conversations at once and they must not collide.
   *
   * The type is HASHED rather than interpolated, and with sha1 truncated to 12
   * characters — byte for byte what the PHP reference produces. A class name
   * contains backslashes there, which make for awkward store keys and leak the
   * application's namespace layout into something visible in tooling. Matching
   * the reference exactly is what lets a PHP app and a TypeScript agent share
   * ONE store and resolve the same session.
   */
  key(): string {
    return this.address.agent === null && !(this.participant instanceof ParticipantRef)
      ? new SessionAddress(this.participant,this.scope).sessionKey() : this.address.sessionKey();
  }

  get agent(): string | null { return this.address.agent; }

  // -- ephemeral half --------------------------------------------------------

  async mode(): Promise<string | null> {
    if (this.#resolvedMode !== null) return this.#resolvedMode;
    return this.#modeIn(await this.state());
  }

  /** The mode `state` holds, read as mode() reads it. */
  async #modeIn(state: JsonObject): Promise<string | null> {
    // A mode a runner start wrote is provisional until its task row (G-387
    // round 9): until then the mode is the one the session had before it.
    if (Object.hasOwn(state, 'mode_provisional')) {
      const mark = state.mode_provisional;
      const confirmed = isJsonObject(mark) && await this.#taskRecorded(mark.run);
      if (!confirmed) {
        const prior = isJsonObject(mark) ? mark.prior : null;
        return typeof prior === 'string' ? prior : null;
      }
    }
    return typeof state.mode === 'string' ? state.mode : null;
  }

  async usingMode(mode: string): Promise<this> {
    this.#assertWritable();
    await this.#changeState((state) => {
      const { mode_provisional: _mark, ...rest } = state;
      return { ...rest, mode };
    });

    return this;
  }

  async model(): Promise<string | null> {
    return this.#readString('model');
  }

  async usingModel(model: string): Promise<this> {
    return this.#write('model', model);
  }

  async provider(): Promise<string | null> {
    return this.#readString('provider');
  }

  async usingProvider(provider: string): Promise<this> {
    return this.#write('provider', provider);
  }

  /**
   * The blank end_turn continuations this session's runs asked for, if they
   * asked (G-391.3). Null: the mode's own limit. A stored value that is not
   * a whole number from 0 to 3 reads as not asked.
   */
  async blankContinuations(): Promise<number | null> {
    const limit = (await this.state()).blank_continuations;

    return BlankTurns.isLimit(limit) ? limit : null;
  }

  /**
   * Ask for fewer blank end_turn continuations than the mode allows (G-391.3).
   * A LOWER bound only: a run that asks for more than its mode allows is
   * refused when it starts, before any request, never given the larger number.
   *
   * @throws RangeError outside 0..3, or for anything but a whole number
   */
  async usingBlankContinuations(limit: number): Promise<this> {
    if (!BlankTurns.isLimit(limit)) throw new RangeError(`blank_continuations must be a whole number from 0 to ${BlankTurns.MAX}.`);

    return this.#write('blank_continuations', limit);
  }

  async state(): Promise<JsonObject> {
    this.#cachedState ??= (await this.#ephemeral.get(this.#ephemeralKey())) ?? {};

    return this.#resolutionOnly ? structuredClone(this.#cachedState) : this.#cachedState;
  }

  /** Drop the ephemeral half. THE CONVERSATION IS UNTOUCHED. */
  async forget(): Promise<this> {
    this.#assertWritable();
    // Under the state key's lock, the lock every state write holds between
    // its read and its write, so a forget and a state write apply one after
    // the other and a forget is never followed by a write of what it removed.
    const name = this.#ephemeralKey();
    await this.#ephemeral.withLock(name, async () => { await this.#ephemeral.forget(name); }, 10, 5);
    this.#cachedState = null;

    return this;
  }

  // -- durable half ----------------------------------------------------------

  /** The stored conversation this session is bound to. */
  thread(): Thread {
    this.#assertWritable();
    return this.#threadOf();
  }

  /**
   * The thread, for a READ this session makes itself (G-387 round 10): the
   * confirmation of a provisional record and the parked runs. A read is
   * allowed in a read-only tool-resolution view, which refuses writes only,
   * so these never go through thread()'s write guard; the Thread is never
   * handed out.
   */
  #threadOf(): Thread {
    const store = this.#addressIndex ? indexedStore(this.#rawDurable, this.#addressIndex, this.address, 'durable', 'thread') : this.#durable;
    // The thread asks this session's offer which tools a step it parks can be
    // served by; a session with no runtime has no offer to ask. The
    // conversation is not cleared under a turn waiting on a tool: its
    // held step belongs to this thread.
    const runtime = this.#runtime;
    return new Thread(store, `${this.key()}:thread`, (runId) => this.#runLeases.get(runId)?.token ?? null,
      runtime === null ? null : (names) => runtime.offersNow(this, names),
      async () => {
        const record = await this.pendingToolRecord();
        if (record !== null && record.cancelled !== true && recordCalls(record).length > 0) throw HarnessError.awaitingTool();
      });
  }

  async findThread(): Promise<Thread | null> {
    const thread = this.thread();
    return await thread.exists() ? thread : null;
  }

  /**
   * The agent task list this session is bound to.
   *
   * The DURABLE half, alongside the thread, for the same reason: a
   * half-finished task list that vanishes on a deploy is indistinguishable from
   * a finished one. A volatile durable slot has already been refused by the
   * store manager before this can be reached, and `StoreTaskSource` refuses one
   * again on its own -- the second check is what makes a source built directly
   * against a store as safe as one reached through here.
   */
  tasks(options: StoreTaskSourceOptions = {}): StoreTaskSource {
    this.#assertWritable();
    const store = this.#addressIndex ? indexedStore(this.#rawDurable, this.#addressIndex, this.address, 'durable', 'tasks') : this.#durable;
    return new StoreTaskSource(store, `${this.key()}:tasks`, options);
  }

  /**
   * This session's agent plan (G-360).
   *
   * Plans are optional and off unless the harness was given a `Plans` whose
   * config sets `enabled: true` AND the session's mode sets `plans: true`.
   *
   * @throws PlansDisabled (`plan.disabled`) when they are off
   */
  async plan(): Promise<PlanHandle> {
    this.#assertWritable();
    if (this.#plans === null) throw new PlansDisabled();

    return this.#plans.handle(this);
  }

  /** @internal The plans service this session was resolved with, or null. */
  planService(): Plans | null {
    return this.#plans;
  }

  /**
   * @internal A runtime serving this session (G-493): a session resolved
   * without one is bound to the first runtime that serves it, so the threads
   * it hands out can ask what is offered. A bound runtime is never replaced.
   */
  servedBy(runtime: AgentRuntime): void {
    this.#runtime ??= runtime;
  }

  /** @internal The runtime this session was resolved with, or null. */
  planRuntime(): AgentRuntime | null {
    return this.#runtime;
  }

  /**
   * Where this session's plan is stored: the durable store, always. A
   * half-finished plan that vanished on a deploy would read as finished.
   *
   * @internal
   */
  planStore(): SessionStore {
    return this.#durable;
  }

  /**
   * Hold the plan driver's lock while the callback runs, so one advance runs at
   * a time per session. A second advance does not wait: it fails at once with
   * `session_locked` and does nothing.
   *
   * @internal
   */
  async holdPlanLock<T>(callback: () => T | Promise<T>, ttlSeconds: number): Promise<T> {
    this.#assertWritable();

    return this.#lockStore.withLock(`${this.key()}:plan-advance`, callback, ttlSeconds, 0);
  }

  /**
   * The run tree and shared plan budget this session was last started under
   * by the subagent runner, as written by the runtime; null for a session the
   * runner never started, or one written before these were kept here. Every
   * turn on the child the runner did not start (an answer, a new message, a
   * host context) continues them rather than starting fresh.
   *
   * @internal Read by the runtime and Plans.
   */
  async childRefs(): Promise<ChildRefs | null> {
    const record = (await this.#durable.get(this.#durableKey())) ?? {};
    // A provisional start with no task row (G-387 round 9): the child's
    // records are absent, but it IS a child, so every turn the runner did
    // not start fails closed (no binding). Its tree and plan ledger read as
    // the ones it was last CONFIRMED with (round 10), kept beside the
    // provisional ones, never as none: keeping a tree or a plan budget only
    // narrows, and reading none would let a later start under the host's
    // tree save none, and the child's later turns open a tree of their own.
    const { refs, confirmed } = await this.#confirmedRefs(record);

    return storedRefs(refs) ?? (confirmed ? null : { tree: null, planLedger: null });
  }

  /**
   * The provider and model binding the subagent runner gave this session's
   * child runs, or null for a session the runner never started (or one
   * started before the binding was kept here).
   *
   * Kept in the DURABLE half, beside the thread and its pending approvals: a
   * child is resumed by a person answering one of those approvals, or sent a
   * new message, long after the ephemeral half may have expired. Every turn
   * on the child the runner does not start resolves its provider and model
   * from this, never from the child's own override slot.
   *
   * @internal Read by the runtime.
   */
  async childBinding(): Promise<ModelBinding | null> {
    const record = await this.#childRecord();
    if (record === 'unconfirmed') return null;
    const binding = storedBinding(record.child_binding);

    return binding === null ? null : { session: binding.session, declared: binding.declared, parentMode: binding.parent_mode };
  }

  /**
   * The depth the subagent runner started this session's child run at, or 0
   * for a session the runner never started. Every later turn on the child
   * runs at least this deep, so a resumed child cannot reset its nesting.
   *
   * @internal Read by the runtime.
   */
  async childDepth(): Promise<number> {
    const record = await this.#childRecord();
    if (record === 'unconfirmed') return 0;
    const depth = record.child_depth;

    return typeof depth === 'number' && Number.isSafeInteger(depth) && depth > 0 ? depth : 0;
  }

  /**
   * The step ceiling the subagent runner gave this session's child run when
   * it last started it (G-387): the least of its declared max_steps, what
   * its parent had left and max_steps_ceiling. Every turn on the child the
   * runner does not start is held to it: it is the delegation's budget for
   * its whole life, until the runner starts it again. Null for a session
   * with none saved; `invalid` for a stored value that is not a
   * non-negative safe integer (the runtime fails closed on it).
   *
   * @internal Read by the runtime.
   */
  async childCeiling(): Promise<number | null | 'invalid'> {
    const record = await this.#childRecord();
    if (record === 'unconfirmed' || !Object.hasOwn(record, 'child_ceiling') || record.child_ceiling === undefined) return null;
    const ceiling = record.child_ceiling;

    return typeof ceiling === 'number' && Number.isSafeInteger(ceiling) && ceiling >= 0 ? ceiling : 'invalid';
  }

  /**
   * True when this child's records were written by a runner start whose
   * task row is not in the thread (G-387 round 9): they read as ABSENT, so
   * every turn the runner does not start, every decision on it and the
   * delegation count fail closed. A garbage mark is never confirmed.
   *
   * @internal Read by the runtime.
   */
  async childStartUnconfirmed(): Promise<boolean> {
    return await this.#childRecord() === 'unconfirmed';
  }

  /**
   * Clear a confirmed start's provisional marks (G-387 round 9), on the
   * child's records and its run state, once its task row is recorded. Pure
   * housekeeping: the task row is the authority, so a mark left behind (this
   * write failing, or a crash before it) reads exactly as a cleared one.
   *
   * @internal Called by the runtime after a runner start's task row.
   */
  async confirmChildStart(runId: string, fence: RunWriteFence | null = null): Promise<void> {
    this.#assertWritable();
    // The confirmed run never inherits an earlier run's held-cancel mark.
    await this.#forgetHeldCancel(runId);
    const name = this.#durableKey();
    // Written by the parent run that started the child, so fenced by the
    // parent's lease (`fence`), the mode and run marks below as well.
    await this.#durable.withLock(name, async () => {
      const stored = await this.#durable.get(name);
      if (stored == null || stored.child_provisional !== runId) return;
      const { child_provisional: _confirmed, child_confirmed_refs: _kept, ...rest } = stored;
      await writeAsRun(this.#durable, name, rest, fence);
    }, 10, 5);
    // Decided from the state the write applies to, under its lock (G-472 W2a
    // F5): a mode or run another worker wrote meanwhile is kept.
    await this.#changeState((state) => {
      const run = state.run;
      const mark = state.mode_provisional;
      const runMarked = isJsonObject(run) && run.id === runId && Object.hasOwn(run, 'provisional');
      const modeMarked = isJsonObject(mark) && mark.run === runId;
      if (!runMarked && !modeMarked) return null;
      const { mode_provisional: _m, run: _r, ...rest } = state;
      const next: JsonObject = { ...rest, ...(modeMarked ? {} : Object.hasOwn(state, 'mode_provisional') ? { mode_provisional: mark! } : {}) };
      if (run !== undefined) {
        if (runMarked) {
          const { provisional: _p, prior: _q, ...kept } = run as JsonObject;
          next.run = kept;
        } else next.run = run;
      }
      return next;
    }, undefined, fence);
  }

  /**
   * The child's durable record as every reader sees it (G-387 round 9):
   * 'unconfirmed' when a runner start marked it `child_provisional` and its
   * task row (the user row recorded under that run id) is not in the thread,
   * or the mark is not a run id; otherwise the record. A record with no mark
   * (a legacy one, or one whose mark was cleared) is confirmed.
   */
  async #childRecord(): Promise<JsonObject | 'unconfirmed'> {
    const record = (await this.#durable.get(this.#durableKey())) ?? {};

    return await this.#confirmed(record) ? record : 'unconfirmed';
  }

  /**
   * The child refs `record` was last CONFIRMED with (G-387 round 10): its
   * own refs when the record is confirmed, else the ones a runner start
   * kept beside its provisional records (`child_confirmed_refs`).
   */
  async #confirmedRefs(record: JsonObject): Promise<{ refs: JsonValue | undefined; confirmed: boolean }> {
    const confirmed = await this.#confirmed(record);

    return { refs: confirmed ? record.child_refs : record.child_confirmed_refs, confirmed };
  }

  /** Whether `record`'s provisional mark, if any, is confirmed by its run's task row. */
  async #confirmed(record: JsonObject): Promise<boolean> {
    if (!Object.hasOwn(record, 'child_provisional')) return true;

    return await this.#taskRecorded(record.child_provisional);
  }

  /**
   * End this object's view of the runner start `runId` (G-387 round 11):
   * from here its reads follow the provisional rule like every other
   * reader's. A no-op for any other run id. Called when the start's run
   * ends, and first thing on its failure path.
   *
   * @internal Called by the runtime.
   */
  endChildStartView(runId: string): void {
    if (this.#ownStart === runId) this.#ownStart = null;
    const scope = turnScopes.getStore();
    if (scope?.start === runId) scope.start = null;
  }

  /**
   * True when `runId` is a run id with a user row recorded under it in this
   * thread, or the runner start this very object is running (round 11).
   */
  async #taskRecorded(runId: JsonValue | undefined): Promise<boolean> {
    if (typeof runId !== 'string' || runId === '') return false;
    // The start's own view: this object, inside the turn that committed it.
    // A decision or another turn, even one entered on this object from
    // inside that run, has a scope of its own and keeps the provisional rule.
    if (runId === this.#ownStart && turnScopes.getStore()?.start === runId) return true;

    return (await this.#threadOf().messages()).some((entry) => entry.runId === runId && entry.message.type === 'user');
  }

  /**
   * @internal Written by the runtime when the subagent runner starts a child
   * run, with the step ceiling it started it under (null keeps none). A
   * ceiling starts the delegation's step count again at 0, with `hold` (the
   * steps the starting run may take) held under its run id, in this one
   * write.
   */
  async rememberChildBinding(binding: ModelBinding, depth = 0, ceiling: number | null = null, hold: { runId: string; steps: number; at: number } | null = null, ttlSeconds = 300): Promise<this> {
    return this.#writeDurable((stored) => {
      const { child_ceiling: _old, child_steps: count, ...rest } = stored;
      // A new delegation never wipes a turn on the child that is still
      // running: its hold would be lost, and its steps counted nowhere. The
      // runner refuses such a delegation first; this refuses the race.
      if (ceiling !== null && hold !== null && hasLiveHold(count, hold.at, ttlSeconds)) {
        throw HarnessError.runNotPermitted('This subagent may not be started again: a turn on it is still running.');
      }
      const holds: JsonObject = hold === null || hold.steps < 1 ? {} : { [hold.runId]: { steps: hold.steps, at: hold.at } };

      return {
        ...rest,
        child_binding: {
          session: { ...binding.session },
          declared: { ...binding.declared },
          parent_mode: { ...binding.parentMode },
        },
        child_depth: Number.isSafeInteger(depth) && depth > 0 ? depth : 0,
        ...(ceiling === null ? {} : {
          child_ceiling: Number.isSafeInteger(ceiling) && ceiling > 0 ? ceiling : 0,
          child_steps: { steps: 0, holds, charged: {} },
        }),
      };
    });
  }

  /**
   * A runner start commits the child's records (G-387 round 7), in ONE
   * locked write: its binding, depth, the ceiling the runner gave it with
   * its count started again at 0 and `hold` held under the starting run's
   * id, the run tree and plan ledger it belongs to, and (round 8) the mode
   * it runs in. Under that lock it re-checks that no turn on the child holds
   * part of its count (a resume that claimed since the start read it:
   * `busy`) and that `waiting` is false (an approval a person could answer
   * parked since: `waiting`); then nothing is written. Otherwise it returns
   * what it wrote and what was there before, for undoChildStart().
   *
   * @internal Written by the runtime when a runner start commits.
   */
  async rememberChildStart(binding: ModelBinding | null, depth: number, ceiling: number, hold: { runId: string; steps: number; at: number }, ttlSeconds: number, refs: ChildRefs, mode: string | null = null, waiting: () => Promise<boolean> = async () => false, fence: RunWriteFence | null = null): Promise<ChildStart | 'busy' | 'waiting'> {
    let result: ChildStart | 'busy' | 'waiting' = 'busy';
    this.#assertWritable();
    const name = this.#durableKey();
    const committed = await this.#durable.withLock(name, async (): Promise<boolean> => {
      const existing = await this.#durable.get(name);
      const stored = existing ?? {};
      if (hasLiveHold(stored.child_steps, hold.at, ttlSeconds)) return false;
      // Under the same lock: an approval a person can answer, parked since
      // the start's gate read the child (round 8), refuses it too.
      if (await waiting()) {
        result = 'waiting';
        return false;
      }
      const holds: JsonObject = hold.steps < 1 ? {} : { [hold.runId]: { steps: hold.steps, at: hold.at } };
      // The refs the child was last CONFIRMED with (round 10): its own when
      // its record is confirmed, else the ones its unconfirmed record kept.
      const confirmedRefs = (await this.#confirmedRefs(stored)).refs;
      const written: JsonObject = binding === null ? {} : {
        child_binding: {
          session: { ...binding.session },
          declared: { ...binding.declared },
          parent_mode: { ...binding.parentMode },
        },
        child_depth: Number.isSafeInteger(depth) && depth > 0 ? depth : 0,
        child_ceiling: Number.isSafeInteger(ceiling) && ceiling > 0 ? ceiling : 0,
        child_steps: { steps: 0, holds, charged: {} },
        child_refs: {
          tree: refs.tree === null ? null : { ...refs.tree },
          plan_ledger: refs.planLedger === null ? null : { ...refs.planLedger },
        },
        // PROVISIONAL (round 9): every reader treats all of the above as
        // absent until this run's task row is in the child's thread. A
        // start that fails before it needs no second write to be safe.
        child_provisional: hold.runId,
        ...(confirmedRefs === undefined ? {} : { child_confirmed_refs: confirmedRefs }),
      };
      const prior: JsonObject = {};
      for (const key of CHILD_START_KEYS) if (Object.hasOwn(stored, key)) prior[key] = stored[key]!;
      // The parent run's own write (`fence`, its lease): a parent that lost
      // its lease writes nothing here, and the start is refused.
      if (binding !== null) await writeAsRun(this.#durable, name, { ...stored, ...written }, fence);
      // The mode the child runs in, in the same step: a start that cannot
      // write it writes nothing at all.
      let priorMode: string | null | undefined;
      if (mode !== null) {
        try {
          // Provisional with the rest (round 9): the mode before it is kept
          // beside it, and read until this run's task row is recorded. That
          // prior is read from the state the write applies to, under its lock
          // (G-472 W2a F5): a mode another worker set before it is the one kept.
          await this.#changeState(async (state) => {
            priorMode = this.#resolvedMode ?? await this.#modeIn(state);
            const { mode_provisional: _old, ...kept } = state;
            return { ...kept, mode, mode_provisional: { run: hold.runId, prior: priorMode } };
          }, undefined, fence);
        } catch (error) {
          // Put back under the same fence: a parent that lost its lease
          // leaves the records provisional, which read as absent.
          if (binding !== null) await writeAsRun(this.#durable, name, existing == null ? 'forget' : stored, fence);
          throw error;
        }
      }
      result = { existed: existing != null, prior, written, mode, priorMode: priorMode ?? null, holdRunId: hold.runId };
      return true;
    }, 10, 5);
    // Committed: this object's own reads, in this turn, now see the start (round 11).
    if (committed) {
      this.#ownStart = hold.runId;
      const scope = turnScopes.getStore();
      if (scope !== undefined) scope.start = hold.runId;
    }

    return result;
  }

  /**
   * Undo a runner start's child write (G-387 round 8) when the start fails
   * before its task row is recorded: in ONE locked write, the child's
   * records go back to what they were before it, but only while they are
   * still exactly what the start wrote (a later writer is never clobbered;
   * then only the start's own hold is settled, at nothing). The mode goes
   * back too, while it is still the one the start wrote.
   *
   * @internal Called by the runtime.
   */
  async undoChildStart(start: ChildStart, now: number, ttlSeconds: number, fence: RunWriteFence | null = null): Promise<void> {
    this.#assertWritable();
    this.endChildStartView(start.holdRunId);
    const name = this.#durableKey();
    let restored = Object.keys(start.written).length === 0;
    if (!restored) {
      await this.#durable.withLock(name, async () => {
        const stored = (await this.#durable.get(name)) ?? {};
        if (!CHILD_START_KEYS.every((key) => canonical(stored[key]) === canonical(start.written[key]))) return;
        const kept: JsonObject = {};
        for (const [key, value] of Object.entries(stored)) if (!CHILD_START_KEYS.includes(key)) kept[key] = value;
        const restoredRecord = { ...kept, ...start.prior };
        // The parent run's own write, fenced by its lease (`fence`).
        await writeAsRun(this.#durable, name, !start.existed && Object.keys(restoredRecord).length === 0 ? 'forget' : restoredRecord, fence);
        restored = true;
      }, 10, 5);
    }
    if (!restored) await this.settleChildSteps(start.holdRunId, 0, now, ttlSeconds, fence);
    if (start.mode !== null && restored) {
      // Only while the slot is still this start's, checked against the state
      // the write applies to, under its lock (G-472 W2a F5).
      await this.#changeState((state) => {
        const mark = state.mode_provisional;
        if (state.mode !== start.mode || !isJsonObject(mark) || mark.run !== start.holdRunId) return null;
        const { mode: _written, mode_provisional: _mark, ...rest } = state;
        return start.priorMode === null ? rest : { ...rest, mode: start.priorMode };
      }, undefined, fence);
    }
  }

  /**
   * Claim, in ONE locked write, what a turn on this child session may spend
   * of its delegation's step budget (G-387). `claim` is handed the steps the
   * delegation has used since the runner last started it, live holds
   * included (an expired hold is charged in full first), or null when that
   * count is missing or malformed, and returns the steps to hold under
   * `runId`. Two turns on one child can therefore never both spend the same
   * remainder.
   *
   * @internal Called by the runtime when a turn the runner did not start begins.
   */
  async claimChildSteps(runId: string, now: number, ttlSeconds: number, claim: (used: number | null) => number): Promise<void> {
    // A provisional start's count is absent (round 9): confirmed by reading
    // its task row before the write, and the mark re-compared inside it (a
    // task row is never removed, so a confirmed mark stays confirmed).
    const before = (await this.#durable.get(this.#durableKey())) ?? {};
    const mark = canonical(before.child_provisional);
    const confirmed = await this.#confirmed(before);
    await this.#writeDurable((stored) => {
      const read = !confirmed || canonical(stored.child_provisional) !== mark ? null : childSteps(stored.child_steps);
      // A run id that already holds (or was charged) is not a new turn: two
      // live turns under one id would overwrite each other's hold. Closed.
      const count = read === null || Object.hasOwn(read.holds, runId) || Object.hasOwn(read.charged, runId) ? null : expired(read, now, ttlSeconds);
      const hold = Math.max(0, Math.trunc(claim(count === null ? null : count.steps + heldSteps(count.holds))));
      // Never repaired: a record that is not a count stays as it is.
      if (count === null) return stored;
      const holds: Record<string, { steps: number; at: number }> = { ...count.holds };
      if (hold > 0) holds[runId] = { steps: hold, at: now };

      return { ...stored, child_steps: { steps: count.steps, holds, charged: count.charged } };
    });
  }

  /**
   * True when a turn on this child session holds part of its delegation's
   * step budget and its hold has not expired: a turn on it is running.
   *
   * @internal Read by the subagent runner before it starts the child again.
   */
  async childTurnLive(now: number, ttlSeconds: number): Promise<boolean> {
    const stored = (await this.#durable.get(this.#durableKey())) ?? {};

    return hasLiveHold(stored.child_steps, now, ttlSeconds);
  }

  /**
   * Replace a turn's charge on its delegation's step budget with the steps it
   * took (G-387): its hold if it is still stored, or the full charge made
   * when another turn found it expired, never both. The run's own entry is
   * looked up BEFORE any other hold is expired, so a turn that outlived the
   * lock TTL is still charged what it took. A charge already gone (a new
   * runner start reset the count) changes nothing, and a record that is not
   * a count is never repaired.
   *
   * A REFUND, so fenced by the lease of the run that spends (`fence`): a
   * run that lost its lease writes nothing and is refused session_lock_lost.
   *
   * @internal Called by the runtime when the turn ends, parks or fails.
   */
  async settleChildSteps(runId: string, took: number, now: number, ttlSeconds: number, fence: RunWriteFence | null = null): Promise<void> {
    await this.#writeDurable((stored) => {
      const read = childSteps(stored.child_steps);
      if (read === null) return stored;
      const actual = Math.max(0, Math.trunc(took));
      let steps = read.steps;
      const holds = { ...read.holds };
      const charged = { ...read.charged };
      if (Object.hasOwn(holds, runId)) {
        delete holds[runId];
        steps += actual;
      } else if (Object.hasOwn(charged, runId)) {
        steps = Math.max(0, steps - charged[runId]!) + actual;
        delete charged[runId];
      } else return stored;
      const count = expired({ steps, holds, charged }, now, ttlSeconds);

      return { ...stored, child_steps: { steps: count.steps, holds: count.holds, charged: count.charged } };
    }, fence);
  }

  /** @internal Written by the runtime when the subagent runner starts a child run. */
  async rememberChildRefs(refs: ChildRefs): Promise<this> {
    return this.#writeDurable((stored) => ({
      ...stored,
      child_refs: {
        tree: refs.tree === null ? null : { ...refs.tree },
        plan_ledger: refs.planLedger === null ? null : { ...refs.planLedger },
      },
    }));
  }

  /**
   * The durable run tree a recent run of this session began in (G-381), or
   * null for a run in the host's tree, in none, or not remembered.
   *
   * @internal Read by the runtime.
   */
  async runTree(runId: string): Promise<{ session: string; run: string } | null> {
    const stored = (await this.#durable.get(this.#runTreesKey())) ?? {};
    const runs = stored.runs;
    const entry = isJsonObject(runs) && Object.hasOwn(runs, runId) ? runs[runId] : undefined;
    // A runner start's entry is absent until its task row (G-387 round 9).
    if (isJsonObject(entry) && Object.hasOwn(entry, 'provisional') && !await this.#taskRecorded(runId)) return null;
    const tree = isJsonObject(entry) ? entry.tree : undefined;
    if (!isJsonObject(tree)) return null;
    const { session, run } = tree;

    return typeof session === 'string' && session !== '' && typeof run === 'string' && run !== '' ? { session, run } : null;
  }

  /**
   * The durable run tree the run that issued this session's paused approvals
   * began in (G-381), so a root resuming that run stays in it, after the
   * ephemeral half has expired too; null when nothing is paused, the run is
   * not remembered, or it was in the host's tree or in none.
   *
   * @internal Read by the runtime.
   */
  async resumedRunTree(): Promise<{ session: string; run: string } | null> {
    for (const runId of await this.#parkedRunIds()) {
      const tree = await this.runTree(runId);
      if (tree !== null) return tree;
    }

    return null;
  }

  /** The runs that issued the approvals the thread is parked on. */
  async #parkedRunIds(): Promise<string[]> {
    const entries = await this.#threadOf().messages();
    const runs: string[] = [];
    for (const approvalId of pausedApprovalIds(entries.map((entry) => entry.message))) {
      // Asked by a tool-call step only, by the one rule (G-408).
      const issued = entries.find((entry) => stepRequests(entry.message).some((request) => request.approval_id === approvalId));
      if (issued?.runId != null && !runs.includes(issued.runId)) runs.push(issued.runId);
    }

    return runs;
  }

  /**
   * Keep a run's tree under its OWN durable key (G-381), so starting a run
   * never rewrites the session's durable record (child refs, binding,
   * capabilities a host may change from another process). Written in
   * beginRun under a store lock on its own key, since send() holds no
   * session lock and two turns may begin on one session at once. The newest
   * RUN_HISTORY runs are kept, by an explicit sequence rather than key
   * order, and a run whose approvals the thread is still parked on is never
   * dropped: a resume that keeps failing must not forget the tree it resumes.
   */
  async #rememberRunTree(id: string, tree: { session: string; run: string } | 'host' | 'none', depth: number, provisional = false): Promise<void> {
    this.#assertWritable();
    // Read before the lock: stale, it can only keep an extra entry or miss
    // pinning a run that parked a moment ago, which has the newest seq.
    const parked = new Set(await this.#parkedRunIds());
    const name = this.#runTreesKey();
    // Under a lock on that key: send() holds no session lock, and two turns
    // beginning together on one session must both be kept.
    await this.#durable.withLock(name, async () => {
      const stored = (await this.#durable.get(name)) ?? {};
      const runs: JsonObject = isJsonObject(stored.runs) ? { ...stored.runs } : {};
      const seq = typeof stored.seq === 'number' && Number.isSafeInteger(stored.seq) ? stored.seq + 1 : 1;
      runs[id] = provisional ? { tree, depth, seq, provisional: true } : { tree, depth, seq };
      const order = Object.keys(runs).map((runId) => {
        const entry = runs[runId];

        return { runId, at: isJsonObject(entry) && typeof entry.seq === 'number' ? entry.seq : 0 };
      }).sort((a, b) => b.at - a.at);
      const kept: JsonObject = {};
      let count = 0;
      for (const { runId } of order) {
        if (count < RUN_HISTORY || parked.has(runId)) {
          kept[runId] = runs[runId]!;
          count += 1;
        }
      }
      // The run's own write, while it still holds the lease it took (taken
      // before it begins); a write with no lease (a host's) is unfenced.
      await writeAsRun(this.#durable, name, { seq, runs: kept }, this.runFence(id));
    }, 10, 5);
  }

  #runTreesKey(): string {
    return `${this.key()}:run-trees`;
  }

  async capability(name: string): Promise<JsonObject | null> {
    const stored = (await this.#durable.get(this.#durableKey())) ?? {};
    const capabilities = isJsonObject(stored.capabilities) ? stored.capabilities : {};
    const capability = capabilities[name];

    return isJsonObject(capability) ? (this.#resolutionOnly ? structuredClone(capability) : capability) : null;
  }

  async usingCapability(name: string, state: JsonObject): Promise<this> {
    return this.#writeCapabilities((capabilities) => ({ ...capabilities, [name]: state }));
  }

  async forgetCapability(name: string): Promise<this> {
    return this.#writeCapabilities(({ [name]: _dropped, ...rest }) => rest);
  }

  // -- runs ------------------------------------------------------------------

  /**
   * The session's current run. A runner start's run is PROVISIONAL until its
   * task row is in the thread (G-387 round 9): until then this is the run
   * the session had before it (`prior`), so a start that failed before its
   * task row leaves the parked or finished run current, with no second write.
   */
  async run(): Promise<RunState | null> {
    const run = await this.#currentRun();
    if (run === null) return null;
    const masked = await this.#withCancel(run);
    // The held-tools cancel of a run that ended is its own durable key, never
    // a write of the run row.
    if ((masked.status === 'failed' || masked.status === 'completed') && await this.heldCancelledFor(masked.id)) {
      return { ...masked, held_cancelled: true };
    }

    return masked;
  }

  /**
   * A run that is not executing (ended, or parked on a person) whose cancel
   * is set reads `cancelled` (G-285): the cancel is durable even though no
   * process wrote it into the run.
   */
  async #withCancel(run: RunState): Promise<RunState> {
    const idle = run.status !== 'running' || typeof run.parked_at === 'string';
    // Why it ended, as for a run a cancel stopped while running (ruling R5).
    if (idle && run.status !== 'cancelled' && await this.cancelRequestedFor(run.id)) return { ...run, status: 'cancelled', failure: 'cancelled' };

    return run;
  }

  /** @internal The current run, read past this instance's cached state. */
  async freshRun(): Promise<RunState | null> {
    this.#cachedState = null;

    return this.run();
  }

  /** The current run by the provisional rule (G-387 round 9), as stored: never the cancel mask. */
  async #currentRun(): Promise<RunState | null> {
    return this.#runIn(await this.state());
  }

  /** The run `state` holds, by the provisional rule, as stored (no cancel mask). */
  async #runIn(state: JsonObject): Promise<RunState | null> {
    const run = state.run;
    if (!isJsonObject(run) || typeof run.id !== 'string') return null;
    if (!Object.hasOwn(run, 'provisional')) return run as RunState;
    if (run.provisional === run.id && await this.#taskRecorded(run.id)) {
      const { provisional: _p, prior: _q, ...confirmed } = run;

      return confirmed as RunState;
    }
    const prior = run.prior;

    return isJsonObject(prior) && typeof prior.id === 'string' && !Object.hasOwn(prior, 'provisional') ? (prior as RunState) : null;
  }

  /**
   * @param tree the run tree the run belongs to, decided once when it begins
   *   (RunTrees.membership): a tree of this runtime, `host` or `none` (G-381)
   * @param depth the depth it runs at, from the same decision
   */
  async beginRun(id: string, mode: string, provider: string, model: string, tree?: { session: string; run: string } | 'host' | 'none', depth?: number, provisional = false, tags: RunTags = {}, leaseSeconds = 300): Promise<this> {
    // Refused before ANY write, the held-cancel key included: a read-only
    // resolution view never deletes a mark.
    this.#assertWritable();
    // A runner start's run (G-387 round 9) is provisional until its task
    // row: it keeps the run the session had, which run() reads until then.
    const prior = provisional ? await this.#currentRun() : null;
    // A reused run id never inherits an earlier run's held-cancel mark. A
    // provisional start's mark is cleared only once the start is confirmed
    // (confirmChildStart): a start that never commits leaves it standing.
    if (!provisional) await this.#forgetHeldCancel(id);
    if (tree !== undefined) await this.#rememberRunTree(id, typeof tree === 'object' ? { session: tree.session, run: tree.run } : tree, depth ?? 0, provisional);
    // The run ids this session issued (G-285), newest last, so cancel() can
    // tell one of its own earlier runs (`not-running`) from an id it never
    // issued (`refused`). Read from the stored state under its lock (G-472
    // W2a), so a history another worker extended meanwhile is kept.
    this.#assertWritable();
    const owner = this.#runOwners.owner(leaseSeconds);
    await this.#changeState((state) => {
      const earlier = Array.isArray(state.run_history) ? state.run_history.filter((entry): entry is string => typeof entry === 'string') : [];
      const history = [...new Set([...earlier.filter((entry) => entry !== id), id])].slice(-RUN_HISTORY);

      return { ...state, run: {
        ...(provisional ? { provisional: id, prior: prior === null ? null : { ...prior } } : {}),
        id,
        status: 'running',
        mode,
        // Who owns the run, and until when (G-391.5): read by the run reaper.
        owner: { ...owner },
        provider,
        model,
        started_at: new Date().toISOString(),
        ...(tree === undefined ? {} : { tree: typeof tree === 'object' ? { session: tree.session, run: tree.run } : tree }),
        ...(depth === undefined ? {} : { depth }),
        // The run's tags, so a cancel from another process carries them.
        parent_run_id: tags.parentRunId ?? null,
        root_run_id: tags.rootRunId ?? null,
        turn_id: tags.turnId ?? null,
      },
      run_history: history };
      // The run's own write: it lands only while the run holds its lease.
    }, id);
    // A candidate for the reaper, only on an installation that reaps.
    if (this.#runOwners.enabled()) await RunIndex.add(this.#rawDurable, this.key(), id, this.agent);

    return this;
  }

  /**
   * Ask this session's run to stop (G-285), from any process.
   *
   * The flag is DURABLE: written to the session's durable store, so a worker
   * running the run sees it at its next check even when the caller is a
   * different process. The run checks it before every model step and before
   * every tool call, and stops at the first check after the flag is set. A
   * tool call already executing is NOT interrupted: it finishes, its result
   * is recorded, and the next step or tool is refused. The run then ends
   * `cancelled`, with `run.cancelled`, and never resumes. Cancelling a run
   * stops the whole run tree it belongs to: its subagents' child runs too,
   * parked ones included.
   *
   * A run parked on a person (undecided approvals, or decisions no resume
   * has acted on yet) is cancelled at once: every approval it is waiting on
   * reads as settled-cancelled (`approvalStatus()`), deciding one is
   * refused, and an empty-prompt turn that would continue it is refused.
   *
   * The id must be this session's run, matched exactly: its current run or
   * one of its last 20. Any other id is `refused`, whatever session it
   * belongs to. Nothing a thread row or a tool result says can set the flag:
   * only this method writes it.
   *
   * WHO MAY CANCEL IS THE APPLICATION'S DECISION, as for approvals: the
   * session is scoped to a participant, but whether this user may stop THIS
   * run is a question only the host can answer. Authorize before calling.
   */
  async cancel(runId: string): Promise<CancelOutcome> {
    this.#assertWritable();
    const runtime = this.#runtime;
    if (runtime === null || this.#lockStore.lockScope?.() === 'unsupported') return 'unsupported';
    if (typeof runId !== 'string' || !RUN_ID.test(runId)) return 'refused';

    const events: HarnessEvent[] = [];
    let awaiting = false;
    let endedHolding = false;
    const outcome = await this.#underCancelLock(async (): Promise<CancelOutcome> => {
      // Read fresh: the run is written by whichever process executes it.
      this.#cachedState = null;
      const state = await this.state();
      const stored = isJsonObject(state.run) && typeof state.run.id === 'string' ? state.run as RunState : null;
      // A runner start still running before its task row (G-387): its own
      // run is the one executing, so it is the one a cancel of its id stops.
      const run = stored !== null && stored.id === runId && Object.hasOwn(stored, 'provisional') && stored.status === 'running'
        ? stored : await this.#currentRun();
      if (run === null) return 'no-turn';
      if (run.id !== runId) {
        const history = Array.isArray(state.run_history) ? state.run_history : [];

        return history.includes(runId) ? 'not-running' : 'refused';
      }
      const tags = {
        runId,
        sessionKey: this.key(),
        parentRunId: typeof run.parent_run_id === 'string' ? run.parent_run_id : null,
        rootRunId: typeof run.root_run_id === 'string' ? run.root_run_id : null,
        turnId: typeof run.turn_id === 'string' ? run.turn_id : null,
        ...(this.agent === null ? {} : { harnessAgent: this.agent }),
      };
      const requested = await this.cancelRequestedFor(runId);
      // A run an earlier build parked (ruling 2026-12-16): that build wrote
      // no parked_at, so its parked run still reads `running`. It is parked,
      // not executing, when it carries none of the tags this build writes at
      // begin, is not live in this process, and its thread ends on approvals
      // it issued. A run of this build always has the tags, so an executing
      // one is never settled here: it stops at its own next check.
      const legacyParked = run.status === 'running' && typeof run.parked_at !== 'string'
        && !Object.hasOwn(run, 'root_run_id') && RunTrees.memberOf(runId) === null
        && await this.#parkedOn(runId);
      if (run.status === 'running' && typeof run.parked_at !== 'string' && !legacyParked) {
        // Twice is harmless: the flag is already set, and the run stops
        // once. Only the first cancel announces it.
        if (!requested) {
          await this.#recordCancel(runId);
          await this.#cancelTreeOf(runId);
          events.push({ type: 'run.cancel_requested', ...tags, state: 'running', at: new Date().toISOString() });
        }

        return 'ok';
      }
      if (run.status === 'awaiting_tool' && !requested) {
        // Waiting on tools that outlast its turn: no process runs
        // it, so it is settled here. Its pending calls end with a fixed text,
        // and it never resumes.
        await this.#recordCancel(runId);
        await this.#cancelTreeOf(runId);
        awaiting = true;
        const at = new Date().toISOString();
        events.push({ type: 'run.cancel_requested', ...tags, state: 'awaiting_tool', at });
        // Its one run.cancelled is announced here: the claim stops the
        // settle that ends it from announcing a second.
        if (await this.#claimCancelAnnouncement(runId)) events.push({ type: 'run.cancelled', ...tags, at });

        return 'ok';
      }
      if (!requested && await this.endedHolding(runId)) {
        // A run that ENDED while its step was held: only its
        // held tools are cancelled, decided again under the SESSION lock
        // (AgentRuntime.cancelHeldTools), where no completion or new turn
        // can interleave. Nothing is written here.
        endedHolding = true;

        return 'not-running';
      }
      if (requested || run.status === 'cancelled' || !(legacyParked || await this.#parkedOn(runId))) return 'not-running';
      // Parked on a person: no process is running it, so it is settled here.
      // Its approvals now read as cancelled and cannot be decided.
      await this.#recordCancel(runId);
      await this.#cancelTreeOf(runId);
      const at = new Date().toISOString();
      // An earlier build's parked run still reads `running` in its slot, so
      // the flag alone would not show it ended: it is closed here, under the
      // cancel lock every slot write of this build takes (ruling R5).
      // Only the slot that holds it: a runner start's provisional run is
      // never overwritten by the run it replaced.
      // A guarded plain put, not a fenced one: a parked run holds no lease,
      // so there is none to assert. It is decided from the slot as stored at
      // the write, under the state lock, and writes nothing unless that slot
      // is still this run's, still running.
      if (legacyParked && stored !== null && stored.id === runId && !Object.hasOwn(stored, 'provisional')) {
        await this.#changeState((now) => {
          const slot = now.run;
          if (!isJsonObject(slot) || slot.id !== runId || Object.hasOwn(slot, 'provisional') || slot.status !== 'running') return null;

          return { ...now, run: { ...slot, status: 'cancelled', failure: 'cancelled', ended_as: 'awaiting_approval', finished_at: at } };
        }, runId);
      }
      events.push({ type: 'run.cancel_requested', ...tags, state: 'parked', at });
      events.push({ type: 'run.cancelled', ...tags, at });

      return 'ok';
    });
    if (endedHolding) return await runtime.cancelHeldTools(this, runId) ? 'ok' : 'not-running';
    if (awaiting) {
      // The request is announced first and the cancellation last. The calls
      // settle in between, under the session lock; while another request
      // holds it, the flag is durable and the next completion, expiry or
      // request settles them as cancelled first.
      const [requestedEvent, ...rest] = events;
      if (requestedEvent !== undefined) runtime.announce(requestedEvent);
      try {
        await runtime.settleCancelledTools(this, runId);
      } catch (error) {
        if (!(error instanceof HarnessError && error.code === 'session_locked')) throw error;
      } finally {
        for (const event of rest) runtime.announce(event);
      }

      return outcome;
    }
    // After the lock, in this process, in order.
    for (const event of events) runtime.announce(event);

    return outcome;
  }

  /**
   * Give this session's running run a person's message, delivered at its
   * next step boundary (G-391.4), from any process.
   *
   * The message is written to a DURABLE, ordered inbox under the same lock a
   * cancel takes, so a worker running the run sees it at its next boundary:
   * after the step's tool results, before the next provider request. It is
   * recorded in the thread as the PERSON'S words, never as a row the harness
   * wrote, before the request that carries it is sent. A message the turn
   * ends before delivering is not lost: the next turn opens with it (or, with
   * `injection.on_turn_end` = `continue`, the run takes one more step for it).
   *
   * CONTENT, NEVER CONTROL. A message changes nothing but what the model
   * reads: the run's mode, tool offer, approvals, tool policy and budgets stay
   * those it started with. "Stop" typed here is text; stopping is `cancel()`.
   * A run parked on an approval is `not-running`: the decision API is the
   * only way past an approval, never chat.
   *
   * A HOST API, NEVER A TOOL. No tool, subagent or model output can reach it,
   * so no prompt-injected model can forge "the person said".
   *
   * WHO MAY INJECT IS THE APPLICATION'S DECISION, as with `cancel()`: the
   * principal that may prompt this session. Authorize before calling.
   */
  async inject(runId: string, message: string | InjectableMessage): Promise<InjectOutcome> {
    this.#assertWritable();
    const runtime = this.#runtime;
    if (runtime === null || this.#lockStore.lockScope?.() === 'unsupported') return 'unsupported';
    if (typeof runId !== 'string' || !RUN_ID.test(runId)) return 'refused';
    const text = InjectedInput.textOf(message, InjectedInput.maxBytes(runtime.injectionConfig()));
    if (text === null) return 'refused';

    return this.#underCancelLock(async (): Promise<InjectOutcome> => {
      // Read fresh: the run is written by whichever process executes it.
      this.#cachedState = null;
      const state = await this.state();
      const run = await this.#currentRun();
      if (run === null || run.id !== runId) {
        // An id this session never issued is refused, whoever's it is.
        const history = Array.isArray(state.run_history) ? state.run_history : [];

        return history.includes(runId) ? 'not-running' : 'refused';
      }
      if (run.status !== 'running' || typeof run.parked_at === 'string' || await this.cancelRequestedFor(runId) || await this.#parkedOn(runId)) return 'not-running';
      const entries = await this.#injectionEntries();
      if (entries.length >= InjectedInput.maxPending(runtime.injectionConfig())) return 'full';
      entries.push({ id: `inj_${randomBytes(12).toString('hex')}`, run_id: runId, text, injected_at: new Date().toISOString() });
      await this.#durable.put(this.#injectKey(), { entries: entries as unknown as JsonValue[] });

      return 'queued';
    });
  }

  /**
   * The undelivered injected messages, oldest first (G-391.4). Read from the
   * durable store every time.
   *
   * @internal Read by the runtime at a step boundary and when a run ends.
   */
  async pendingInjections(): Promise<InjectionEntry[]> {
    return this.#injectionEntries();
  }

  /**
   * Deliver the inbox EFFECTIVELY ONCE (G-391.4), under the cancel lock:
   * entries a delivery already recorded in the thread (a worker died before
   * clearing them) are removed, never delivered again; the rest are handed
   * to `deliver`, which records them, and removed once it returns true.
   * False: not now (they stay queued). Returns what was delivered now.
   *
   * @internal Called by the runtime at a step boundary.
   */
  async deliverInjections(deliver: (fresh: InjectionEntry[]) => Promise<boolean>): Promise<InjectionEntry[]> {
    return this.#underCancelLock(async (): Promise<InjectionEntry[]> => {
      const entries = await this.#injectionEntries();
      if (entries.length === 0) return [];
      const ids = new Set(entries.map((entry) => entry.id));
      // The user rows with a run id that name one of these ids, as
      // alreadyRecorded() reads them.
      const rows = (await this.#threadOf().messages()).flatMap((stored) => {
        const injected = stored.message[InjectedInput.ROW_KEY];
        return stored.message.type === 'user' && stored.runId !== null && isJsonObject(injected) && typeof injected.id === 'string' && ids.has(injected.id)
          ? [{ type: 'user', run_id: stored.runId, payload: stored.message }] : [];
      });
      const recorded = InjectedInput.alreadyRecorded(entries, rows);
      const fresh = entries.filter((entry) => !recorded.includes(entry.id));
      const delivered = fresh.length > 0 && await deliver(fresh);
      // Not fenced by the run's lease, deliberately. A fresh entry is cleared
      // only after `deliver` recorded its row, and that row is the run's own
      // write, fenced by its lease: a run that lost it throws before this
      // line and the inbox keeps the message. An entry whose row is already in
      // the thread is cleared whoever clears it, so it is never delivered
      // twice; clearing it changes nothing any reader sees. The inbox itself
      // is written by the host (inject()), under the cancel lock held here.
      await this.#removeInjections([...recorded, ...(delivered ? fresh.map((entry) => entry.id) : [])]);

      return delivered ? fresh : [];
    });
  }

  /** Remove these ids from the inbox; forget it when empty. Under the cancel lock. */
  async #removeInjections(ids: readonly string[]): Promise<void> {
    if (ids.length === 0) return;
    const kept = (await this.#injectionEntries()).filter((entry) => !ids.includes(entry.id));
    if (kept.length === 0) {
      await this.#durable.forget(this.#injectKey());

      return;
    }
    await this.#durable.put(this.#injectKey(), { entries: kept as unknown as JsonValue[] });
  }

  /** The inbox, malformed entries skipped. */
  async #injectionEntries(): Promise<InjectionEntry[]> {
    const record = await this.#durable.get(this.#injectKey());
    const entries: InjectionEntry[] = [];
    for (const entry of Array.isArray(record?.entries) ? record.entries : []) {
      if (isJsonObject(entry) && typeof entry.id === 'string' && typeof entry.run_id === 'string'
        && typeof entry.text === 'string' && typeof entry.injected_at === 'string') {
        entries.push({ id: entry.id, run_id: entry.run_id, text: entry.text, injected_at: entry.injected_at });
      }
    }

    return entries;
  }

  #injectKey(): string {
    return `${this.key()}:inject`;
  }

  /**
   * Where an approval stands (G-285): `pending`, `approved`, `denied`,
   * `cancelled` (its run was cancelled before anyone decided, or it was
   * approved and never started when its run was cancelled: it never ran and
   * never will), `superseded` (a later turn or a runner start ended it), or
   * `unknown` (this thread never issued it). An approval in a cancelled run
   * never reads `pending`. A read: allowed in a read-only resolution view.
   */
  async approvalStatus(approvalId: string): Promise<ApprovalStatus> {
    if (!(await this.#threadOf().exists())) return 'unknown';
    const entries = await this.#threadOf().messages();
    const runId = approvalRunId(entries, approvalId);
    if (runId === null) return 'unknown';
    const rows = await this.#threadOf().readerRows();
    const decided = standingDecisions(rows).get(approvalId);
    if (decided !== undefined) {
      if (supersededApprovals(rows).has(approvalId) || endedByStart(rows).has(approvalId)) return 'superseded';
      // Approved, never started, in a run a person then cancelled: it never
      // ran and now never will, so it is not `approved`.
      if (decided.approved && revocableApprovalIds(rows).includes(approvalId) && await this.cancelRequestedFor(runId)) return 'cancelled';

      return decided.approved ? 'approved' : 'denied';
    }
    if (await this.cancelRequestedFor(runId)) return 'cancelled';

    return pendingApprovalIds(rows).includes(approvalId) ? 'pending' : 'superseded';
  }

  /**
   * Whether a person cancelled this run (G-285): its id is in this session's
   * durable cancel flag, or the durable run tree it began in is marked
   * cancelled. Read from the stores every time, never cached.
   *
   * @internal Read by the runtime's cancel checks.
   */
  async cancelRequestedFor(runId: string): Promise<boolean> {
    const record = await this.#durable.get(this.#cancelKey());
    const runs = isJsonObject(record?.runs) ? record.runs : {};
    if (Object.hasOwn(runs, runId)) return true;

    // A run of a run tree a person cancelled is cancelled with it, whichever
    // session the cancel was made on: the tree the run began in, and
    // nothing else (G-381).
    return RunTrees.treeCancelled(this, await this.runTree(runId));
  }

  /**
   * Whether an approval id belongs to a run a person cancelled (G-285).
   *
   * @internal Read by the decision writer.
   */
  async approvalCancelled(approvalId: string): Promise<boolean> {
    const runId = approvalRunId(await this.#threadOf().messages(), approvalId);

    return runId !== null && await this.cancelRequestedFor(runId);
  }

  /**
   * Whether an empty-prompt turn would continue a run parked on approvals a
   * person cancelled (G-285). Such a turn is refused: a cancelled run never
   * resumes.
   *
   * @internal
   */
  async resumesCancelledRun(prompt: string): Promise<boolean> {
    if (prompt !== '') return false;
    const entries = await this.#threadOf().messages();
    for (const approvalId of pausedApprovalIds(await this.#threadOf().readerRows())) {
      const runId = approvalRunId(entries, approvalId);
      if (runId !== null && await this.cancelRequestedFor(runId)) return true;
    }
    // ONE rule for every cancelled run (ruling R1', 2026-12-16): an empty
    // prompt continues the current run, and a run a person cancelled, parked
    // or stopped while running, is never continued. Refused before anything
    // begins; a new message is a new turn and runs.
    const current = (await this.run())?.id;

    return typeof current === 'string' && await this.cancelRequestedFor(current);
  }

  /**
   * End a run as cancelled (G-285).
   *
   * @internal Called by the runtime when a cancel stopped the run.
   */
  async cancelRun(id: string): Promise<this> {
    return this.#finishRun(id, 'cancelled', { failure: 'cancelled' });
  }

  /**
   * Whether this run ended cancelled (G-285), read from the run slot as
   * stored (a provisional run that ended is still this run).
   *
   * @internal
   */
  async runWasCancelled(id: string): Promise<boolean> {
    const stored = (await this.state()).run;
    if (!isJsonObject(stored) || stored.id !== id) return false;

    return (await this.#withCancel(stored as RunState)).status === 'cancelled';
  }

  /**
   * Note that this run stopped on a person, under the cancel lock (G-285).
   * False, and the run ended cancelled, when a cancel was already set: a
   * cancel that returned `ok` is never followed by a run left waiting.
   *
   * @internal Called by the runtime as a run parks.
   */
  async parkRun(id: string): Promise<boolean> {
    this.#assertWritable();

    return this.#underCancelLock(async () => {
      // The cancel flag is read under the cancel lock, before the state lock
      // (never the other way round); the slot is read as stored at the write,
      // and written only while the run still holds its lease (G-472 W2b F2).
      const cancelled = await this.cancelRequestedFor(id);
      let parked = true;
      await this.#changeState(async (state) => {
        const current = await this.#runIn(state);
        if (current === null || current.id !== id) return null;
        const at = new Date().toISOString();
        parked = !cancelled;

        return { ...state, run: cancelled
          ? { ...current, status: 'cancelled', failure: 'cancelled', ended_as: 'awaiting_approval', finished_at: at }
          : { ...current, parked_at: at } };
      }, id);

      return parked;
    });
  }

  #cancelKey(): string {
    return `${this.key()}:cancel`;
  }

  /**
   * Whether this run's thread rows end on approvals it is still parked on:
   * ones nobody has decided yet, or decided ones no resume has acted on (the
   * call has no outcome). Both are a run waiting on a person: a cancel
   * settles it, or the next empty-prompt turn would run an approved call of
   * a run the person stopped (G-285 v2).
   */
  async #parkedOn(runId: string): Promise<boolean> {
    const entries = await this.#threadOf().messages();
    const rows = await this.#threadOf().readerRows();

    return [...pendingApprovalIds(rows), ...unresolvedApprovalIds(rows)].some((approvalId) => approvalRunId(entries, approvalId) === runId);
  }

  /**
   * Mark the run tree a cancelled run belongs to, so the other runs of it,
   * parked in other sessions or running in other processes, stop too: the
   * tree it began in (G-381). A run in the host's tree, or in none, marks
   * nothing; only its own flag is set.
   */
  async #cancelTreeOf(runId: string): Promise<void> {
    const tree = await this.runTree(runId);
    if (tree !== null) await RunTrees.cancelTree(this, tree);
  }

  /** `{"runs": {"<runId>": "<iso8601>"}}`, the newest 20 kept in insertion order: the reference's shape. */
  async #recordCancel(runId: string): Promise<void> {
    const record = await this.#durable.get(this.#cancelKey());
    const runs: JsonObject = isJsonObject(record?.runs) ? { ...record.runs } : {};
    delete runs[runId];
    runs[runId] = new Date().toISOString();
    // Bounded: the newest flags are the ones a run or an approval can still ask about.
    await this.#durable.put(this.#cancelKey(), { runs: Object.fromEntries(Object.entries(runs).slice(-RUN_HISTORY)) });
  }

  /**
   * Run a cancel decision, or a run's end, under this session's cancel lock,
   * so a cancel racing a run's last step cannot both return `ok` and leave
   * the run `completed`: whichever takes the lock second sees the other.
   *
   * Its own key (`<sessionKey>:cancel-lock`, 10 s ttl, 10 s wait), never the
   * session lock, which a running run may hold. The order is always session
   * lock, then cancel lock, so they cannot deadlock.
   */
  async #underCancelLock<T>(work: () => Promise<T>): Promise<T> {
    if (this.#lockStore.lockScope?.() === 'unsupported') return work();

    return this.#lockStore.withLock(`${this.key()}:cancel-lock`, work, 10, 10);
  }

  /**
   * @param toolCalls the NAMES of the tools this run invoked, in order.
   *
   * NAMES ONLY, and that boundary is deliberate. "Which tools did this run
   * reach for" is what an operator needs to audit a guardrail, and a tool name
   * is not PII. ARGUMENTS are — `prism-opentelemetry` already carries them
   * behind an opt-in capture gate with a length cap, and recording them a
   * second time here, ungated, would quietly undo that decision for everyone
   * who installed both.
   */
  async completeRun(id: string, finishReason: string, toolCalls: readonly string[] = []): Promise<this> {
    return this.#finishRun(id, 'completed', {
      finish_reason: finishReason,
      tool_calls: [...toolCalls],
    });
  }

  async failRun(id: string, failure: string): Promise<this> {
    return this.#finishRun(id, 'failed', { failure });
  }

  /**
   * The run waits on a tool that outlasts its turn: status
   * `awaiting_tool`. A run that is not the one in flight is left alone, as
   * `completeRun()` does.
   *
   * @internal Written by the runtime.
   */
  async awaitTool(id: string, toolCalls: readonly string[] = []): Promise<this> {
    return this.#finishRun(id, 'awaiting_tool', { finish_reason: 'awaiting_tool', tool_calls: [...toolCalls] });
  }

  /**
   * The held tools of run `id`, which had already ended, were cancelled:
   * its status is unchanged, and `run()` reads
   * `held_cancelled: true` for it. Recorded in its own durable key, keyed by
   * run id (`<sessionKey>:held-cancel`), under that key's lock: never a write
   * of the session's state or the run row, which another worker may have
   * moved on.
   *
   * @internal Written by the runtime.
   */
  async markHeldCancelled(id: string): Promise<this> {
    this.#assertWritable();
    const name = this.#heldCancelKey();
    await this.#durable.withLock(name, async () => {
      const stored = await this.#durable.get(name);
      const runs = isJsonObject(stored?.runs) ? { ...stored.runs } : {};
      delete runs[id];
      runs[id] = new Date().toISOString();
      const kept = Object.keys(runs).slice(-RUN_HISTORY);
      await this.#durable.put(name, { runs: Object.fromEntries(kept.map((key) => [key, runs[key]!])) });
    }, 10, 5);

    return this;
  }

  /** @internal Whether the held tools of run `id`, which had already ended, were cancelled. */
  async heldCancelledFor(id: string): Promise<boolean> {
    const stored = await this.#durable.get(this.#heldCancelKey());

    return isJsonObject(stored?.runs) && Object.hasOwn(stored.runs, id);
  }

  async #forgetHeldCancel(id: string): Promise<void> {
    this.#assertWritable();
    const name = this.#heldCancelKey();
    const peek = await this.#durable.get(name);
    if (!isJsonObject(peek?.runs) || !Object.hasOwn(peek.runs, id)) return;
    await this.#durable.withLock(name, async () => {
      const stored = await this.#durable.get(name);
      if (!isJsonObject(stored?.runs) || !Object.hasOwn(stored.runs, id)) return;
      const runs = { ...stored.runs };
      delete runs[id];
      await this.#durable.put(name, { runs });
    }, 10, 5);
  }

  #heldCancelKey(): string {
    return `${this.key()}:held-cancel`;
  }

  // -- tools that outlast their turn -------------------------------

  /**
   * Complete a pending call with the capability its tool's `start` was
   * handed, and its output (what the model reads as the call's result).
   *
   * `ok`: recorded; once every pending call of the step has settled, the
   * step's results are written and the turn resumes as a new run (unless the
   * step also waits on a person). `already_done`: that call already settled.
   * `expired`: its deadline had passed; its result is the deadline error.
   * `unknown`: no such call on THIS session (malformed, forged, guessed or
   * another session's capability alike); nothing is written.
   *
   * Authorize before calling: whoever holds the capability completes the
   * call. Never log the capability.
   *
   * WHO COMPLETED IT IS THE HOST'S TO SAY: pass `RunContext.metadata(null,
   * actor)` naming the caller you authenticated. The call is attributed to
   * that actor (`run.pending_tool_settled`'s `completedBy`), and a turn that
   * resumes on its own runs as the actor that settled its last call. With no
   * actor the completion is the host's (`host`). Only a metadata context
   * names one: a run's own context names nobody, and neither does `host`.
   * Never the actor of the turn that went pending, and never anything the
   * output, the job or the stored record says.
   */
  async completeTool(capability: string, output: unknown, context?: RunContext): Promise<CompleteOutcome> {
    if (this.#runtime === null) throw HarnessError.noAgentRuntime('complete a pending tool');
    return this.#runtime.completeTool(this, capability, output, completer(context));
  }

  /**
   * Settle every pending call whose deadline has passed as expired (and
   * resume when all have settled). The number settled. Each call it expires
   * is attributed to the actor `context` names, as for `completeTool()`.
   */
  async expirePendingTools(context?: RunContext): Promise<number> {
    if (this.#runtime === null) throw HarnessError.noAgentRuntime('expire pending tools');
    return this.#runtime.expirePendingTools(this, completer(context));
  }

  /** The calls this session's turn is waiting on: never a hash, never a capability. */
  async pendingTools(): Promise<PendingToolView[]> {
    return pendingView(await this.pendingToolRecord());
  }

  /** @internal The pending-tools record, `<sessionKey>:pending-tools` in the durable store. */
  async pendingToolRecord(): Promise<JsonObject | null> {
    return await this.#durable.get(this.#pendingToolsKey());
  }

  /**
   * Change the pending-tools record under its own lock: `change` returns the
   * record to store (null removes it) and a value.
   *
   * `runId`: a write of that run's own, made from inside its turn. The record
   * is stored (or removed) only while the run lease this Session object took
   * for it still holds, and every lease above it, through the same fenced
   * write as the run's other own writes (writeAsRun); otherwise nothing is
   * written and session_lock_lost is thrown. A run another worker took over
   * never records a pending call, nor holds a step.
   *
   * @internal The runtime.
   */
  async changePendingTools<T>(change: (record: JsonObject | null) => Promise<{ record: JsonObject | null | undefined; value: T }>, runId?: string): Promise<T> {
    this.#assertWritable();
    const name = this.#pendingToolsKey();
    const fence = runId === undefined ? null : this.runFence(runId);
    if (runId !== undefined && fence === null) throw HarnessError.sessionLockLost();
    return this.#durable.withLock(name, async () => {
      const before = await this.#durable.get(name);
      const { record, value } = await change(before === null ? null : structuredClone(before));
      // undefined: unchanged.
      if (record === null && before !== null) await writeAsRun(this.#durable, name, 'forget', fence);
      else if (record !== null && record !== undefined) await writeAsRun(this.#durable, name, record, fence);

      return value;
    }, 10, 5);
  }

  /**
   * Store the pending-tools record now, inside a `changePendingTools()`
   * change that is still running: the CALLER holds that record's lock. For
   * a write that must stand even when what follows it in the change throws.
   *
   * @internal The runtime.
   */
  async putPendingToolRecord(record: JsonObject): Promise<void> {
    this.#assertWritable();
    await this.#durable.put(this.#pendingToolsKey(), record);
  }

  #pendingToolsKey(): string {
    return `${this.key()}:pending-tools`;
  }

  /**
   * The status of run `id` in the run slot AS STORED, read fresh, or null
   * when the slot holds another run or none. Never the cancel mask `run()`
   * applies: a decision about whether a waiting run has ended reads this.
   *
   * @internal
   */
  async runStatus(id: string): Promise<string | null> {
    const run = ((await this.#ephemeral.get(this.#ephemeralKey())) ?? {}).run;

    return isJsonObject(run) && run.id === id && typeof run.status === 'string' ? run.status : null;
  }

  /**
   * Whether run `id` ENDED (failed or completed, as stored) while its step
   * is still held on tools that outlast its turn, with neither the run nor
   * its held tools cancelled yet. Read without a lock: the
   * runtime decides again under the session lock.
   *
   * @internal
   */
  async endedHolding(id: string): Promise<boolean> {
    const status = await this.runStatus(id);
    if (status !== 'failed' && status !== 'completed') return false;
    const record = await this.pendingToolRecord();
    if (record === null || record.run_id !== id || record.cancelled === true || record.cancel_requested === true) return false;
    if (!recordCalls(record).some((call) => !settled(call))) return false;

    return !(await this.cancelRequestedFor(id)) && !(await this.heldCancelledFor(id));
  }

  /**
   * The last run step `seq` this run emitted, so a resumed stream continues it.
   * A run that is not the one in flight is left alone, as `completeRun()` does.
   *
   * @internal Written by the runtime after a stepped run closes.
   */
  async rememberStepSeq(id: string, seq: number): Promise<this> {
    if (!Number.isSafeInteger(seq) || seq < 0) throw new TypeError('A step sequence must be a nonnegative integer.');
    this.#assertWritable();
    // Decided from the stored state under its lock, and written only while
    // the run still holds its lease (G-472 W2b F2).
    await this.#changeState(async (state) => {
      const current = await this.#runIn(state);
      if (current === null || current.id !== id) return null;
      return { ...state, run: { ...current, last_seq: seq } };
    }, id);

    return this;
  }

  /**
   * Run something that MUST NOT HAPPEN TWICE.
   *
   * Two workers can hold the same session at the same moment: a queued job
   * finishing a run while the user sends another message is ordinary. Advance a
   * run inside this, not outside it.
   */
  async lock<T>(callback: (session: this) => T | Promise<T>, ttlSeconds = 10, waitSeconds = 5): Promise<T> {
    this.#assertWritable();
    return this.#lockStore.withLock(
      this.key(),
      async () => {
        // Re-read inside the lock. State written by whoever held it before us
        // is otherwise invisible to this instance, and acting on a stale read
        // is the thing the lock exists to prevent. The thread too: the turn's
        // snapshot of it (BRIEF-R16 item 7) ends here.
        this.#cachedState = null;
        forgetThreadSnapshot(`${this.key()}:thread`);

        return callback(this);
      },
      ttlSeconds,
      waitSeconds,
    );
  }

  // -- run lease (G-414, G-387 round 18 A1 and A10) ---------------------------

  /**
   * Take this session's run lease for `runId`, until `now + seconds` (whole
   * Unix seconds on the runtime's clock, `clock`: every later check of this
   * run's lease reads that same clock). @internal
   *
   * The record is `<sessionKey>:lease` in the store the session locks in:
   * `{ token, until, runs: { <runId>: <until> } }`. `token` (32 lowercase hex)
   * is the FENCE: a run proves it still holds the lease by finding the token it
   * took (holdsRunLease). The run reaper (G-391.5) bumps it to `{ token }`, so
   * a reaped run's next own write is refused.
   *
   * While any other run's entry is unexpired the lease is LIVE: a new message
   * joins it (the same token, its own entry), and a resume (`resume`) is
   * refused with run_live, writing nothing. Once every entry has lapsed (or
   * after a reaper's bump) the next run takes a NEW token, so every run still
   * holding the old one finds its writes refused.
   *
   * `exclusive` (a turn resumed after its held tools settled): its `guard`
   * runs inside these locks and refuses by throwing, and while its entry is
   * live no new message joins: it is refused with run_live, writing nothing.
   */
  async takeRunLease(runId: string, seconds: number, now: number, resume: boolean, clock: () => number = systemSeconds, parent: RunWriteFence | null = null,
    exclusive: { guard: () => Promise<void> } | null = null): Promise<string> {
    // Under the THREAD lock too: a run's own write checks its fence inside
    // that lock, so a takeover (a new token) waits for a write already past
    // its fence, and the lease never changes hands in the middle of one.
    const token = await this.thread().withWriteLock(() => this.#withLease(async (record) => {
      // A resume counts its OWN run id too (G-472 F1): an unexpired entry for
      // it is another worker resuming the same parked run right now.
      const live = record === null ? {} : liveRuns(record.runs, now, resume ? null : runId);
      if (resume && Object.keys(live).length > 0) throw HarnessError.runLive();
      // A turn no new message may join holds its entry: refused, nothing written.
      const held = record === null ? [] : record.exclusive.filter((id) => Object.hasOwn(live, id));
      if (held.length > 0) throw HarnessError.runLiveBeside();
      // An exclusive turn's own check, in the same locks as the lease it
      // takes: whatever was written before it is in the thread now, and no
      // new message can begin beside it once its entry is written.
      if (exclusive !== null) await exclusive.guard();
      const token = record !== null && Object.keys(live).length > 0 ? record.token : randomBytes(16).toString('hex');
      await this.#mirrorLease(token);
      return { record: leaseRecord(token, { ...live, [runId]: now + seconds }, exclusive === null ? held : [...held, runId]), value: token };
    }));
    // A subagent child's lease is nested under its parent's (`parent`, the
    // fence of the run that started it): it is held only while every lease
    // above it is too.
    this.#runLeases.set(runId, { token, clock, parent });
    return token;
  }

  /** Whether this Session object holds a run lease it took for `runId`. @internal */
  holdsLeaseFor(runId: string): boolean {
    return this.#runLeases.has(runId);
  }

  /**
   * The lease a run's own rows are conditioned on (G-472 W2b): the key and
   * the token putIfLease / appendLogIfLease must find IN THE THREAD'S STORE.
   * @internal
   */
  runLeaseCondition(token: string): { key: string; token: string } {
    return { key: this.#leaseKeyIn(this.#rawDurable), token };
  }

  /**
   * The key a conditioned write to `store` checks this session's run lease
   * under: the lease record when `store` is the one it is kept in, the
   * `{ token }` mirror when `store` is one takeRunLease mirrors it into (a
   * store with putIfLease or appendLogIfLease), and null when `store`
   * carries neither (another backing, or a store with nothing to check it
   * with). Wrappers are seen through. @internal
   */
  leaseConditionIn(store: SessionStore): string | null {
    const target = underlyingStore(store);
    if (target === underlyingStore(this.#lockRaw())) return this.#leaseKey();
    for (const raw of [this.#rawDurable, this.#rawEphemeral] as (SessionStore & Partial<AppendLogStore>)[]) {
      if (underlyingStore(raw) === target && (raw.putIfLease !== undefined || raw.appendLogIfLease !== undefined)) return this.#leaseKeyIn(raw);
    }
    return null;
  }

  /**
   * The fence for `runId`'s own writes: this session and the lease token
   * this Session object took for it, or null when it took none (a host's
   * write, or a run that has released it). @internal
   */
  runFence(runId: string): RunWriteFence | null {
    const held = this.#runLeases.get(runId);
    return held === undefined ? null : { session: this, token: held.token, runId, clock: held.clock, parent: held.parent };
  }

  /**
   * The fence of the run this Session object is running now: the lease it
   * took most recently and still holds, or null when it holds none (a host's
   * own session object). A write a run makes through this object (its plan,
   * from its plan tools, its plan context and its plan bookkeeping) is fenced
   * by it; a host's write through an object of its own is not. @internal
   */
  heldRunFence(): RunWriteFence | null {
    let last: string | null = null;
    for (const runId of this.#runLeases.keys()) last = runId;
    return last === null ? null : this.runFence(last);
  }

  /** @internal The shared fenced write (lease-write.ts), on Session for its callers. */
  static writeAsRun = writeAsRun;

  /** The store the run lease record itself is kept in, unwrapped. */
  #lockRaw(): SessionStore {
    return this.#lockStore === this.#durable ? this.#rawDurable : this.#rawEphemeral;
  }

  /**
   * Where a conditioned write to `raw` finds the lease: the lease record
   * itself when `raw` is the store it is kept in, otherwise the `{ token }`
   * mirror takeRunLease keeps in `raw` (`<sessionKey>:lease-mirror`). The
   * mirror has a key and a lock of its own, so writing it never waits on the
   * lease's own lock, nor overwrites the record, even when two store
   * objects share one backing.
   */
  #leaseKeyIn(raw: SessionStore): string {
    return raw === this.#lockRaw() ? this.#leaseKey() : `${this.key()}:lease-mirror`;
  }

  /**
   * G-472 W2b: copy the run lease's token into each other store a run's own
   * write is conditioned in (the thread's, for its rows; the ephemeral one,
   * for its run state), so that store's putIfLease / appendLogIfLease checks
   * it in the same atomic step as the write. Written before the lease record
   * itself, with the lease's lock held by the caller, under the mirror's own
   * lock in that store, the lock the built-in stores check it under: a run's
   * write in progress finishes before the token changes. Skipped for a store
   * that holds the real record, or has neither method to read it.
   *
   * Anything else that changes the token must change these copies too: the
   * run reaper (G-391.5) bumps them with the record, or a reaped run's
   * conditioned write still lands.
   */
  async #mirrorLease(token: string): Promise<void> {
    const targets: [SessionStore & Partial<AppendLogStore>, SessionStore][] = [[this.#rawDurable, this.#durable], [this.#rawEphemeral, this.#ephemeral]];
    const done = new Set<SessionStore>([this.#lockRaw()]);
    for (const [raw, store] of targets) {
      if (done.has(raw) || (raw.putIfLease === undefined && raw.appendLogIfLease === undefined)) continue;
      done.add(raw);
      const key = this.#leaseKeyIn(raw);
      await store.withLock(`${key}-lock`, async () => { await store.put(key, { token }); }, 10, 5);
    }
  }

  /**
   * Renew `runId`'s entry to `now + seconds`, as ONE conditional write under
   * the lease's own lock: only while the lease is still the one it took AND
   * its own entry is unexpired at `now`. Otherwise it throws
   * session_lock_lost and writes nothing: a lapsed lease is never brought
   * back, whether or not another worker took it since. `seconds` is the ttl
   * the lease was taken with.
   *
   * On an installation that reaps, the same renewal extends the owner the
   * run recorded (`run.owner.lease_until`, which the run reaper judges
   * liveness from) to `seconds` past the owner's own clock, never shortening
   * it and keeping its lease id: inside the lease's lock, after the check
   * above, and only on a running record of `runId` that carries an owner. It
   * updates that record and never creates one. The run state's lock is taken
   * first, then the lease's, the order every write of the run state takes
   * them in. @internal
   */
  async renewRunLease(runId: string, token: string, seconds: number, now: number): Promise<void> {
    const renew = (): Promise<void> => this.#withLease(async (record) => {
      if (record === null || !ownsUnexpired(record, token, runId, now)) throw HarnessError.sessionLockLost();
      if (this.#runOwners.enabled()) await this.#extendOwner(runId, token, seconds);
      return { record: leaseRecord(token, { ...liveRuns(record.runs, now, runId), [runId]: now + seconds }, record.exclusive), value: undefined };
    });
    if (!this.#runOwners.enabled()) return renew();
    await this.#ephemeral.withLock(this.#ephemeralKey(), renew, 10, 5);
  }

  /**
   * Extend `runId`'s recorded owner, the caller holding the run state's lock
   * and the lease's lock with the lease found to be `token`'s and unexpired.
   * A store whose condition for the lease is its mirror is written
   * conditioned on that mirror; the lease record's own store is written
   * plainly, its lock already held here. Anything other than a running
   * record of `runId` with an owner is left as it is.
   */
  async #extendOwner(runId: string, token: string, seconds: number): Promise<void> {
    const name = this.#ephemeralKey();
    const state = await this.#ephemeral.get(name);
    const run = state !== null && isJsonObject(state.run) ? state.run : null;
    if (run === null || run.id !== runId || run.status !== 'running' || !isJsonObject(run.owner)) return;
    const current = run.owner.lease_until;
    const until = Math.max(typeof current === 'number' ? current : 0, this.#runOwners.leaseUntil(seconds));
    if (until === current) return;
    const next: JsonObject = { ...state, run: { ...run, owner: { ...run.owner, lease_until: until } } };
    const condition = this.leaseConditionIn(this.#ephemeral);
    if (condition !== null && condition !== this.#leaseKey() && this.#ephemeral.putIfLease !== undefined) {
      if (!(await this.#ephemeral.putIfLease(name, next, condition, token, this.#ttlSeconds))) throw HarnessError.sessionLockLost();
    } else {
      await this.#ephemeral.put(name, next, this.#ttlSeconds);
    }
    this.#cachedState = next;
  }

  /**
   * Fence a write made under the session lock (G-472; a decision): a new
   * token at `<sessionKey>:write-fence` in the thread's store, written under
   * that key's own lock. A write conditioned on it (Thread.record()'s `fence`)
   * lands only while no later holder of the lock took a fence of its own, so
   * a holder whose lock lapsed meanwhile writes nothing. @internal
   */
  async takeWriteFence(): Promise<{ key: string; token: string }> {
    this.#assertWritable();
    const key = `${this.key()}:write-fence`;
    const token = randomBytes(16).toString('hex');
    await this.#durable.withLock(`${key}-lock`, async () => { await this.#durable.put(key, { token }); }, 10, 5);
    return { key, token };
  }

  /**
   * Refuse with run_live, having written nothing, while any run on this
   * session still holds an unexpired entry in its lease (G-472 F1): a resume
   * that would be refused must not first record its decisions. @internal
   */
  async refuseWhileRunLive(now: number): Promise<void> {
    const record = parseLease(await this.#lockStore.get(this.#leaseKey()));
    if (record !== null && Object.keys(liveRuns(record.runs, now, null)).length > 0) throw HarnessError.runLive();
  }

  /**
   * Whether `runId` still holds the lease `token` names at `now`: the token
   * is still the stored one AND the run's own entry is unexpired, on the
   * clock the lease was written with. The fence every write a run makes as
   * its own passes just before its conditioned write. A lapsed entry is not
   * held, even when nobody has taken the lease since. @internal
   */
  async holdsRunLease(token: string, runId: string, now: number): Promise<boolean> {
    const record = parseLease(await this.#lockStore.get(this.#leaseKey()));
    if (record === null || !ownsUnexpired(record, token, runId, now)) return false;
    // A nested lease holds only while every lease above it does, each on its
    // own clock.
    const held = this.#runLeases.get(runId);
    const parent = held !== undefined && held.token === token ? held.parent : null;
    return parent === null || await parent.session.holdsRunLease(parent.token, parent.runId, parent.clock());
  }

  /** End `runId`'s entry when the turn ends, if the lease is still the one it took. @internal */
  /**
   * Run `work` under this session's lease lock, the lock every take, renewal,
   * retake and release of the lease is made under, once `runId`'s entry is
   * found to be `token`'s and unexpired on `clock`; else throw
   * session_lock_lost and run nothing. A write `work` makes therefore lands
   * only while that lease is held, with no retake possible in between.
   * @internal
   */
  async holdingRunLease<T>(token: string, runId: string, clock: () => number, work: () => Promise<T>): Promise<T> {
    const key = this.#leaseKey();
    return this.#lockStore.withLock(`${key}-lock`, async () => {
      const record = parseLease(await this.#lockStore.get(key));
      if (record === null || !ownsUnexpired(record, token, runId, clock())) throw HarnessError.sessionLockLost();
      return work();
    }, 10, 5);
  }

  async releaseRunLease(runId: string, token: string): Promise<void> {
    if (this.#runLeases.get(runId)?.token === token) this.#runLeases.delete(runId);
    await this.#withLease(async (record) => {
      if (record === null || record.token !== token || !Object.hasOwn(record.runs, runId)) return { record: null, value: undefined };
      const { [runId]: _ended, ...rest } = record.runs;
      return { record: Object.keys(rest).length === 0 ? 'forget' : leaseRecord(token, rest, record.exclusive), value: undefined };
    });
  }

  #leaseKey(): string {
    return `${this.key()}:lease`;
  }

  /**
   * Read, decide and write the lease record under its own short lock, never
   * the session lock: a resume holds that one across its turn, and renewing
   * from inside it would wait on itself.
   */
  async #withLease<T>(decide: (record: Lease | null) => Promise<{ record: JsonObject | 'forget' | null; value: T }>): Promise<T> {
    const key = this.#leaseKey();
    return this.#lockStore.withLock(`${key}-lock`, async () => {
      const { record, value } = await decide(parseLease(await this.#lockStore.get(key)));
      if (record === 'forget') await this.#lockStore.forget(key);
      else if (record !== null) await this.#lockStore.put(key, record);
      return value;
    }, 10, 5);
  }

  // -- internals -------------------------------------------------------------

  #ephemeralKey(): string {
    return `${this.key()}:ephemeral`;
  }

  #durableKey(): string {
    return `${this.key()}:durable`;
  }

  /** Refuse explicit logical mutations; ordinary get() retains expired-entry cleanup. */
  async resolveReadOnly<T>(mode: string, resolve: (session: Session) => T | Promise<T>): Promise<T> {
    const view = new Session({ participant: this.participant, scope: this.scope, agent: this.agent, actor: this.actor,
      ephemeral: this.#rawEphemeral, durable: this.#rawDurable, addressIndex: this.#addressIndex, ttlSeconds: this.#ttlSeconds });
    view.#resolutionOnly = true; view.#resolvedMode = mode; view.#ownStart = this.#ownStart;
    try { return await resolve(view); }
    finally { view.#resolutionOnly = false; view.#cachedState = null; }
  }

  #assertWritable(): void {
    if (this.#resolutionOnly) throw new Error('Harness tool resolution is read-only.');
  }

  async #readString(key: string): Promise<string | null> {
    const value = (await this.state())[key];

    return typeof value === 'string' ? value : null;
  }

  async #write(key: string, value: JsonValue): Promise<this> {
    this.#assertWritable();
    await this.#changeState((state) => ({ ...state, [key]: value }));

    return this;
  }

  /**
   * Change ONE part of the ephemeral state from what is stored NOW, under the
   * key's lock (G-472 W2a): never from this object's cached copy, so a run's
   * own write (its run state, from beginRun to completeRun) never puts back a
   * model, provider, mode or capability another worker changed meanwhile.
   */
  async #changeState(change: (state: JsonObject) => JsonObject | null | Promise<JsonObject | null>, runId?: string, given: RunWriteFence | null = null): Promise<void> {
    const name = this.#ephemeralKey();
    // `runId`: a write of that run's own state (G-472 W2b F2), made only
    // while the lease this Session object took for it still holds; `given`:
    // another run's write to this state (a parent starting this child),
    // fenced by that run's lease. Null from `change` writes nothing.
    const fence = given ?? (runId === undefined ? null : this.runFence(runId));
    await this.#ephemeral.withLock(name, async () => {
      const next = await change((await this.#ephemeral.get(name)) ?? {});
      if (next === null) {
        // A run's own write that finds nothing to change still asserts its
        // lease: a run that lost it learns so here, and announces nothing,
        // rather than reading the slot another worker now holds as "not mine".
        if (fence !== null && !(await fence.session.holdsRunLease(fence.token, fence.runId, fence.clock()))) throw HarnessError.sessionLockLost();
        return;
      }
      await writeAsRun(this.#ephemeral, name, next, fence, this.#ttlSeconds);
      this.#cachedState = next;
    }, 10, 5);
  }

  async #writeCapabilities(
    mutate: (capabilities: JsonObject) => JsonObject,
  ): Promise<this> {
    return this.#writeDurable((stored) => ({
      ...stored,
      capabilities: mutate(isJsonObject(stored.capabilities) ? stored.capabilities : {}),
    }));
  }

  /**
   * Every read-modify-write of the session's durable record (capabilities
   * the host keeps, a child's binding and refs the runner saves) under one
   * lock on that record's key, so a write from one worker never undoes a
   * write from another: a capability revoked while a parent delegates stays
   * revoked.
   */
  async #writeDurable(change: (stored: JsonObject) => JsonObject, fence: RunWriteFence | null = null): Promise<this> {
    this.#assertWritable();
    const name = this.#durableKey();
    await this.#durable.withLock(name, async () => {
      await writeAsRun(this.#durable, name, change((await this.#durable.get(name)) ?? {}), fence);
    }, 10, 5);

    return this;
  }

  async #finishRun(id: string, status: RunEnd, extra: JsonObject): Promise<this> {
    this.#runToFinish();
    // Under the cancel lock (G-285): a cancel that set the flag before this
    // point ends the run cancelled, even when its last step had already
    // finished, so a cancel that returned `ok` is never followed by a run
    // that reads `completed`. Whichever takes the lock second sees the other.
    // The cancel lock is taken FIRST and the state lock inside it, never the
    // other way round.
    //
    // The run reaper (G-391.5) ends a run under this same cancel lock, so a
    // run is ended exactly once, by its worker or by the reaper, never both.
    const written = await this.#underCancelLock(() => this.#writeRunEnd(id, status, extra));
    if (written) await this.#afterRunEnd(id);

    return this;
  }

  /** What every run end checks before it is written. */
  #runToFinish(): void {
    this.#assertWritable();
  }

  /**
   * Write a run's end; whether it was written. The CALLER holds the cancel
   * lock: `#finishRun()` takes it for this alone, `closeCancelledAwaiting()`
   * for this and its claim together, so neither takes it twice (the cancel
   * lock is not re-entrant).
   *
   * Decided from the STORED state, under its lock, and written only while
   * the run still holds its lease: a run that lost its lease
   * writes nothing, so it never ends the run another worker began, and a
   * cancelled end is no exception.
   */
  async #writeRunEnd(id: string, status: RunEnd, extra: JsonObject): Promise<boolean> {
    const requested = status !== 'cancelled' && await this.cancelRequestedFor(id);
    let written = false;
    await this.#changeState(async (state) => {
      const current = await this.#runIn(state);
      // A run that is not the one in flight does not overwrite it. A late worker
      // reporting on a superseded run would otherwise mark the live one finished.
      if (current !== null && current.id !== id) return null;
      // Nor does a runner start that never recorded its task row: it
      // stays absent, and the run before it stays current.
      if (current === null && isJsonObject(state.run) && state.run.id === id && Object.hasOwn(state.run, 'provisional')) return null;
      // A run the reaper ended is never overwritten: a worker that
      // wakes after it was reaped no longer owns its run.
      if (current !== null && isJsonObject(current.reaped)) throw HarnessError.sessionLockLost();
      const details = requested ? { failure: 'cancelled', ended_as: status } : extra;
      written = true;

      return { ...state, run: { ...(current ?? { id }), ...details, id, status: requested ? 'cancelled' : status, finished_at: new Date().toISOString() } };
    }, id);

    return written;
  }

  /** What follows a run's end, outside the cancel lock. */
  async #afterRunEnd(id: string): Promise<void> {
    // No longer a candidate for the reaper.
    if (this.#runOwners.enabled()) await RunIndex.remove(this.#rawDurable, this.key(), id);

    // G-360: when the run is over, the plan reads the thread it left: the
    // approvals the run staged, and the ones a new message ended.
    await this.#plans?.afterTurn(this);
  }

  /**
   * End run `id`, waiting on tools that outlast its turn, as `cancelled`,
   * when a cancel reached it: its own, or its run tree's.
   *
   * Under the cancel lock, the STORED status moves from `awaiting_tool` to
   * `cancelled` here at most once, and the run's one `run.cancelled` is
   * claimed with it. Whoever settles it (a completion, an expiry, a new
   * request) and however they race, exactly one of them is told to announce
   * it, and none is when its own cancel already did.
   *
   * One acquisition: the status check, the end and the claim are one
   * section, and nothing in it takes the cancel lock again.
   *
   * @internal Called by the runtime when it settles a waiting run's tools.
   * When it returns non-null the caller runs `afterCancelledAwaiting()`
   * next, and announces `run.cancelled` (when told to) whatever that throws.
   *
   * @returns null when nothing was ended; otherwise whether the caller announces `run.cancelled`.
   */
  async closeCancelledAwaiting(runId: string): Promise<boolean | null> {
    this.#runToFinish();

    return this.#underCancelLock(async (): Promise<boolean | null> => {
      if (await this.runStatus(runId) !== 'awaiting_tool' || !(await this.cancelRequestedFor(runId))) return null;
      if (!(await this.#writeRunEnd(runId, 'cancelled', { failure: 'cancelled' }))) return null;

      return this.#claimCancelAnnouncement(runId);
    });
  }

  /**
   * What follows the end `closeCancelledAwaiting()` wrote, outside the
   * cancel lock: the reaper's index and the plan's reconcile. Kept apart so
   * a failure here never costs the run the announcement its claim took.
   *
   * @internal Called by the runtime right after `closeCancelledAwaiting()`.
   */
  async afterCancelledAwaiting(runId: string): Promise<void> {
    await this.#afterRunEnd(runId);
  }

  /**
   * Claim a cancelled run's one `run.cancelled`: true the first time for a
   * run, false ever after. Durable, beside the cancel flags under a key of
   * its own (`<sessionKey>:cancel-announced`, `{"runs": {"<runId>":
   * "<iso8601>"}}`), and bounded like them. Called under the cancel lock.
   */
  async #claimCancelAnnouncement(runId: string): Promise<boolean> {
    const key = `${this.key()}:cancel-announced`;
    const record = await this.#durable.get(key);
    const runs: JsonObject = isJsonObject(record?.runs) ? { ...record.runs } : {};
    if (Object.hasOwn(runs, runId)) return false;
    runs[runId] = new Date().toISOString();
    await this.#durable.put(key, { runs: Object.fromEntries(Object.entries(runs).slice(-RUN_HISTORY)) });

    return true;
  }

}

/** The statuses a run's end writes. */
type RunEnd = 'completed' | 'failed' | 'awaiting_tool' | 'cancelled';

interface ChildCount {
  steps: number;
  holds: Record<string, { steps: number; at: number }>;
  /** The full charge made for each run whose hold expired, until that run settles. */
  charged: Record<string, number>;
}

/** A non-negative safe integer. */
function count(value: JsonValue | undefined): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

/**
 * A delegation's step count as stored, or null when the record, `steps` or
 * `holds` is missing, or any of them, a hold's `steps` or `at`, or a charge,
 * is not a non-negative safe integer: the turn then fails closed. `charged`
 * may be absent (none).
 */
function childSteps(value: JsonValue | undefined): ChildCount | null {
  if (!isJsonObject(value) || !isJsonObject(value.holds) || !count(value.steps)) return null;
  const holds: ChildCount['holds'] = {};
  for (const [id, hold] of Object.entries(value.holds)) {
    if (!isJsonObject(hold) || !count(hold.steps) || !count(hold.at)) return null;
    holds[id] = { steps: hold.steps, at: hold.at };
  }
  const charged: ChildCount['charged'] = {};
  if (value.charged !== undefined) {
    if (!isJsonObject(value.charged)) return null;
    for (const [id, steps] of Object.entries(value.charged)) {
      if (!count(steps)) return null;
      charged[id] = steps;
    }
  }

  return { steps: value.steps, holds, charged };
}

/** The count with every hold older than the TTL charged in full, and its charge kept under its run id. */
function expired(read: ChildCount, now: number, ttlSeconds: number): ChildCount {
  let steps = read.steps;
  const holds: ChildCount['holds'] = {};
  const charged = { ...read.charged };
  for (const [id, hold] of Object.entries(read.holds)) {
    if (now - hold.at >= ttlSeconds) {
      steps += hold.steps;
      charged[id] = (charged[id] ?? 0) + hold.steps;
    } else holds[id] = hold;
  }

  return { steps, holds, charged };
}

/** A stored count with a hold that has not expired. A record that is not a count has none (a runner start may replace it). */
function hasLiveHold(value: JsonValue | undefined, now: number, ttlSeconds: number): boolean {
  const read = childSteps(value);

  return read !== null && Object.values(read.holds).some((hold) => now - hold.at < ttlSeconds);
}

function heldSteps(holds: Record<string, { steps: number }>): number {
  return Object.values(holds).reduce((sum, hold) => sum + hold.steps, 0);
}

/**
 * What a runner start wrote on its child (G-387 round 8), and what was there
 * before, so a start that fails before its task row can put it back.
 *
 * @internal
 */
export interface ChildStart {
  /** Whether the child had a durable record at all before the start. */
  existed: boolean;
  /** The child records before the start, only the keys that were present. */
  prior: JsonObject;
  /** The child records the start wrote ({} when it wrote none). */
  written: JsonObject;
  /** The mode the start wrote, or null when it wrote none. */
  mode: string | null;
  /** The mode before it, or null when none was set. */
  priorMode: string | null;
  /** The run id the start's count hold is under. */
  holdRunId: string;
}

/** The child records a runner start writes in its one locked write. */
const CHILD_START_KEYS: readonly string[] = ['child_binding', 'child_depth', 'child_ceiling', 'child_steps', 'child_refs', 'child_provisional', 'child_confirmed_refs'];

/** Stored child refs as the runtime reads them, or null when the value is not a refs record. */
function storedRefs(refs: JsonValue | undefined): ChildRefs | null {
  if (!isJsonObject(refs)) return null;
  const pair = (value: JsonValue | undefined, first: string, second: string): Record<string, string> | null => {
    if (!isJsonObject(value)) return null;
    const a = value[first], b = value[second];

    return typeof a === 'string' && a !== '' && typeof b === 'string' && b !== '' ? { [first]: a, [second]: b } : null;
  };

  return {
    tree: pair(refs.tree, 'session', 'run') as ChildRefs['tree'],
    planLedger: pair(refs.plan_ledger, 'session', 'plan') as ChildRefs['planLedger'],
  };
}

/** A value as text with its object keys sorted, for comparing stored JSON. */
function canonical(value: JsonValue | undefined): string {
  if (value === undefined) return 'undefined';
  if (Array.isArray(value)) return `[${value.map((entry) => canonical(entry)).join(',')}]`;
  if (isJsonObject(value)) return `{${Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${canonical(value[key])}`).join(',')}}`;

  return JSON.stringify(value);
}

/**
 * The turn (or decision) an async call chain belongs to (G-387 round 11):
 * `start` is the runner start that turn committed, if any. A runner start's
 * own view of its records applies only on its own Session object AND inside
 * its own turn's scope, so host code that reaches that object some other way
 * (a decision, a resume, a new message) reads the provisional records as
 * absent, like every reader outside the start.
 */
const turnScopes = new AsyncLocalStorage<{ start: string | null }>();

/**
 * Run `body` as a turn or a decision of its own: no runner start's view
 * from an enclosing turn reaches it.
 *
 * @internal Called by the runtime for every turn and every decision write.
 */
export function inOwnTurnScope<T>(body: () => T): T {
  return turnScopes.run({ start: null }, body);
}

/** A run lease record as stored (Session.takeRunLease). A reaper's bump has a token and no runs. */
/**
 * `exclusive`: the runs whose entry no new message may join (a turn resumed
 * after its held tools settled): while one is live, a new message is
 * refused with run_live.
 */
interface Lease { token: string; runs: Record<string, number>; exclusive: string[] }

function parseLease(value: JsonObject | null): Lease | null {
  if (value === null || typeof value.token !== 'string') return null;
  const runs: Record<string, number> = {};
  if (isJsonObject(value.runs)) {
    for (const [id, until] of Object.entries(value.runs)) if (typeof until === 'number' && Number.isFinite(until)) runs[id] = until;
  }
  const exclusive = Array.isArray(value.exclusive) ? value.exclusive.filter((id): id is string => typeof id === 'string') : [];
  return { token: value.token, runs, exclusive };
}

/** Every entry but `except`'s that is still unexpired at `now`. */
function liveRuns(runs: Record<string, number>, now: number, except: string | null): Record<string, number> {
  return Object.fromEntries(Object.entries(runs).filter(([id, until]) => id !== except && until > now));
}

/** Whether `record` is still `token`'s lease with `runId`'s own entry unexpired at `now`. */
function ownsUnexpired(record: Lease, token: string, runId: string, now: number): boolean {
  return record.token === token && Object.hasOwn(record.runs, runId) && record.runs[runId]! > now;
}

/** Whole Unix seconds, the clock a lease taken with none is read on. */
function systemSeconds(): number {
  return Math.floor(Date.now() / 1000);
}

function leaseRecord(token: string, runs: Record<string, number>, exclusive: readonly string[] = []): JsonObject {
  // Kept only for a run that still has an entry.
  const kept = [...new Set(exclusive)].filter((id) => Object.hasOwn(runs, id));
  return { token, until: Math.max(...Object.values(runs)), runs, ...(kept.length === 0 ? {} : { exclusive: kept }) };
}

/**
 * The actor a completing call names: only a METADATA context's
 * non-empty actor, never `host` (the reserved value that names nobody), and
 * never a run's own context, which carries the actor of the turn it runs.
 */
function completer(context: RunContext | undefined): string | null {
  if (context === undefined || context === null || context.metadataOnly !== true) return null;
  const actor = context.actor;

  return typeof actor === 'string' && actor !== '' && actor !== HOST_ACTOR ? actor : null;
}
