import { AsyncLocalStorage } from 'node:async_hooks';
import { randomBytes } from 'node:crypto';
import type { JsonObject, JsonValue } from './json.js';
import { isJsonObject } from './json.js';
import { ASKED_SUBAGENTS_KEY } from './asked-subagents.js';
import { ASKED_FOR_PLAN_KEY } from './plan-steps.js';
import { ANSWERS_STEP_KEY, CALL_BINDING_KEY, ENDED_BY_START_KEY, NOT_RUN_KEY, REPLACED_STEP_KEY, STARTED_KEY, SUPERSEDED_KEY, isToolStep, markedOwners, onlyACopy, stepCalls, storedAsRun, UNSUPPLIED_AT_PARK_KEY, PARK_MARK_KEY, offerDigest, unsuppliedNames, pausedStepIndex, positionAt, supersededRow, supersedes, withBoundRequests, withPositions, withoutCopiedCalls } from './thread-rows.js';
import { UNREADABLE_ENTRY, answersWhenReplaced, storedRows } from './stored-outcomes.js';
import { HarnessError } from './errors.js';

/**
 * Rows the harness records about its own calls outside a run of its own: a
 * person's decision, for one. Such a row carries `harness: true` as every row of
 * the harness does; it supersedes nothing and ends no call. Not exported from
 * the package, so no application can pass it.
 *
 * @internal
 */
export const HARNESS_RECORDING: unique symbol = Symbol('prism-harness recording');

/**
 * How the RUNTIME records a row (G-404, BRIEF-R14). @internal Never a host's:
 * `supersede` and `build` are honoured only on the runtime's own in-run
 * record call (the private single-use token, G-406); `guard` only ever
 * refuses a write.
 */
export interface RecordOptions {
  /**
   * The runtime's new message: the batch supersedes the paused step whatever
   * run records it, and the replaced denial is written in the SAME write as
   * the superseding row (never a write of its own before it).
   */
  supersede?: boolean;
  /**
   * Checked inside the thread lock against every stored row (the reader view,
   * readerRows), before anything is written; it throws to refuse the whole
   * batch. How a decision's pending check, or a started row's "the call is
   * still open", is one step with its write, whoever else writes the thread.
   * `stored` gives the same rows as Thread.read() does.
   */
  guard?: (rows: readonly JsonObject[], stored: () => ThreadMessage[]) => void | Promise<void>;
  /**
   * The write lands only while this store's `key` still holds `token`
   * (Session.takeWriteFence(); G-472): a decision whose writer's session lock
   * lapsed, and another writer took it since, writes nothing and throws
   * session_lock_lost. @internal
   */
  fence?: { key: string; token: string };
  /**
   * The tool names the run's turn offered (G-493): which calls of a step
   * this write parks no source supplies. Honoured only on the runtime's own
   * in-run write; any other write asks the session's offer, and with no
   * session to ask, every call of a parking step counts as not supplied.
   * @internal
   */
  offered?: readonly string[];
  /**
   * The batch, built inside the thread lock from every stored row (the
   * reader view): how a resolution records an outcome only for a call that
   * still has none (round 15), whoever wrote since it was read. `stored`
   * gives the same rows as Thread.read() does.
   */
  build?: (rows: readonly JsonObject[], stored: () => ThreadMessage[]) => JsonObject[] | Promise<JsonObject[]>;
  /** The rows are the harness's own, recorded outside a run (HARNESS_RECORDING). @internal */
  origin?: typeof HARNESS_RECORDING;
}
import type { AppendLogStore, SessionStore } from './stores/session-store.js';
import { underlyingStore } from './address-index.js';
import { supportsAppendLog } from './stores/session-store.js';

export interface ThreadMessage {
  /** Position in the conversation, from 1. Assigned by the thread, never by the caller. */
  position: number;
  /** The serialized message — whatever `prism-ts`'s `messageFromObject` can rebuild. */
  message: JsonObject;
  /** The run that produced it, when there was one. */
  runId: string | null;
  /** True when the harness itself recorded the row (never for a row recorded through the public `record()`). */
  harness?: true;
  recordedAt: string;
}

/**
 * The marks only the harness writes (G-387 round 15): honoured only on a row
 * the harness itself recorded under its private in-run token. On any other
 * row they are read exactly as if absent.
 */
const ROW_MARKS: readonly string[] = [ANSWERS_STEP_KEY, STARTED_KEY, ENDED_BY_START_KEY, SUPERSEDED_KEY, REPLACED_STEP_KEY,
  // The step counts a parked run writes on the row it parks on (round 16: the
  // reference's list): on a row the runtime did not write they read as absent.
  'harness_steps_used', 'harness_steps_left',
  // The run state a parked run writes on the row it parks on (round 17, TS
  // run20 F2): read ONLY from a row the runtime wrote. A host step resumes on
  // the session's own binding and tree, with the legacy tool scope, and none
  // of these is carried onto the runtime's next parked row.
  'harness_binding', 'harness_tool_names', ASKED_SUBAGENTS_KEY, ASKED_FOR_PLAN_KEY, 'harness_tree', 'harness_plan_ledger', 'harness_agent_spend',
  // The reference's own marks (0.26.x replaced, its write-ahead journal):
  // never written here, read as absent on any row the runtime did not write.
  'harness_replaced', 'harness_journal'];

/**
 * The rows as every harness reader takes them (G-387 round 15): a row the
 * harness wrote carries `harness: true`; any other row is read without the
 * harness's marks (ROW_MARKS on the row, `not_run` on its results) and
 * without a `harness` key of its own, so a host row can never present one.
 * The whole thread in order: the row at index i is at position i + 1.
 *
 * @internal
 */
export function readerRows(entries: readonly { message: JsonObject; harness?: boolean }[]): JsonObject[] {
  // G-418 / G-472 F2 (round 18): an exact host copy of a call is no call, for every reader.
  return withoutCopiedCalls(entries.map((entry) => readerRow(entry.message, entry.harness === true)));
}

function readerRow(message: JsonObject, harness: boolean): JsonObject {
  if (harness) return { ...message, harness: true };
  const marked = Object.hasOwn(message, 'harness') || ROW_MARKS.some((key) => Object.hasOwn(message, key))
    || (Array.isArray(message.tool_results) && message.tool_results.some((entry) => isJsonObject(entry) && Object.hasOwn(entry, NOT_RUN_KEY)))
    || (Array.isArray(message.tool_approval_requests) && message.tool_approval_requests.some((entry) => isJsonObject(entry) && Object.hasOwn(entry, CALL_BINDING_KEY)));
  if (!marked) return message;
  // Every mark is read as ABSENT (round 16, ONE TRUST SIGNAL), the request
  // binding included: a request on a row the runtime did not write binds to
  // its own step's call by position, the documented rule for a request with
  // none (the binding Thread.record() wrote on it names that same call).
  const without = (key: string) => (entry: JsonValue): JsonValue => {
    if (!isJsonObject(entry) || !Object.hasOwn(entry, key)) return entry;
    const { [key]: _mark, ...rest } = entry;
    return rest;
  };
  const row: JsonObject = {};
  for (const [key, value] of Object.entries(message)) {
    if (key === 'harness' || ROW_MARKS.includes(key)) continue;
    row[key] = key === 'tool_results' && Array.isArray(value) ? value.map(without(NOT_RUN_KEY))
      : key === 'tool_approval_requests' && Array.isArray(value) ? value.map(without(CALL_BINDING_KEY))
        : value as JsonValue;
  }
  return row;
}

/**
 * The stored conversation a session is bound to.
 *
 * DURABLE by construction: it lives in the durable slot, so it is the one thing
 * here a flushed cache cannot take away. The PHP reference keeps it as Eloquent
 * rows for the same reason.
 *
 * ## Position is assigned inside a lock
 *
 * `record()` takes the lock before reading the current length. Two turns
 * landing concurrently would otherwise both read position 4 and both write
 * position 5, and the conversation would silently lose a message — the same
 * race the reference tracks as prism-harness#2. Doing the read and the write
 * inside one lock is the fix, not a retry afterwards.
 */
export class Thread {
  /**
   * @param leaseOf the lease token the Session that made this Thread took for
   *   a run (G-472 F1): a run's own row is fenced by the fence registered for
   *   that run AND that token, never by another worker's. @internal
   */
  constructor(
    private readonly store: SessionStore,
    private readonly key: string,
    private readonly leaseOf: (runId: string) => string | null = () => null,
    private readonly offerProbe: ((names: readonly string[]) => Promise<ReadonlySet<string>>) | null = null,
  ) {}

  /** Existence probe only: never starts a log, migrates data or acquires a lock. */
  async exists(): Promise<boolean> {
    if (supportsAppendLog(this.store) && await this.store.logLength(this.key) !== null) return true;
    return await this.store.get(this.key) !== null;
  }

  async messages(): Promise<ThreadMessage[]> {
    return (await this.#read()).map((entry) => this.#toMessage(entry));
  }

  /**
   * The rows as the harness reads what was stored for each call: each result
   * under the own ids of its call, and no copied call (storedRows()).
   * `messages()` gives them as they are stored.
   *
   * @internal
   */
  async read(): Promise<ThreadMessage[]> {
    return storedRows(await this.messages());
  }

  /**
   * Every stored entry, read ONCE per turn's snapshot (BRIEF-R16 item 7):
   * inside a turn (withThreadSnapshots), the readers before its first write
   * share one read of the thread; any write through a Thread, and taking the
   * session lock, ends it. Outside a turn, a fresh read every time. The
   * thread's own locked reads (record()'s guard and build) never use it.
   */
  async #read(): Promise<JsonValue[]> {
    const snapshot = snapshots.getStore();
    const kept = snapshot?.get(this.key);
    if (kept !== undefined && kept.store === this.store) return kept.entries;
    let entries: JsonValue[] | null = null;
    if (supportsAppendLog(this.store)) entries = await this.store.readLog(this.key);
    entries ??= await this.#stored();
    snapshot?.set(this.key, { store: this.store, entries });
    return entries;
  }

  /** The whole-payload form: every store before the log, and any store without one. An entry that is no object is among them. */
  async #stored(): Promise<JsonValue[]> {
    const stored = await this.store.get(this.key);

    if (stored === null) return [];

    const messages = stored.messages;

    return Array.isArray(messages) ? messages : [];
  }

  /** How many messages the thread holds. */
  async count(): Promise<number> {
    if (supportsAppendLog(this.store)) {
      const length = await this.store.logLength(this.key);
      if (length !== null) return length;
    }

    return (await this.#stored()).length;
  }

  /**
   * Append messages, in order, and return them with their assigned positions.
   *
   * Read-and-write inside ONE lock. See the class docblock.
   *
   * Whoever can write an assistant message with tool calls and approval requests
   * decides what a later approval runs. Never build such a message from client
   * input or from an imported transcript.
   */
  async record(messages: readonly JsonObject[], runId: string | null = null, options: RecordOptions | typeof HARNESS_RECORDING = {}): Promise<ThreadMessage[]> {
    if (messages.length === 0) return [];
    try {
      return await this.#record(messages, runId, options === HARNESS_RECORDING ? { origin: HARNESS_RECORDING } : options);
    } finally {
      // A write ends the turn's snapshot of this thread (item 7), written or not.
      forgetThreadSnapshot(this.key);
    }
  }

  async #record(messages: readonly JsonObject[], runId: string | null, options: RecordOptions): Promise<ThreadMessage[]> {
    const store = this.store;
    // Inside the run that owns a step is only what the RUNTIME records for
    // that run (recordingInRun): a run id a caller passes here proves nothing.
    // The marker is SINGLE-USE (G-406): taken here, synchronously, by the one
    // record call the runtime made inside it, so a write a store hook or a
    // listener makes during that call's window is outside the run. A row
    // written under it is the harness's own (its entry says so), and only
    // such a row's marks are ever honoured (readerRows).
    const token = recording.getStore();
    const inRun = token !== undefined && !token.used && token.runId === runId ? runId : null;
    if (token !== undefined) token.used = true;
    const own = inRun !== null || options.origin === HARNESS_RECORDING;
    // FENCED BY THE RUN LEASE (G-414, round 18 A1): a run's own write first
    // proves, inside the thread lock and before it reads or writes a row,
    // that the run still holds the session lease it took. When it does not
    // (a call outlived lock_ttl and another worker took the session, or the
    // run reaper ended the run), nothing of the write is stored: the fence
    // throws session_lock_lost. A host's write is never fenced.
    // Keyed by the run AND the lease token this worker took for it (G-472
    // F1): one worker's fence never stands in for another's, and a run's own
    // write with no fence for its own token is refused.
    const leased = inRun !== null ? this.leaseOf(inRun) : null;
    const runFence = inRun !== null && leased !== null ? runFences.get(fenceKey(inRun, leased)) : undefined;
    if (inRun !== null && runFence === undefined) throw HarnessError.sessionLockLost();
    // A write its caller fenced (a decision, under the session lock): the
    // same conditioned write, against the fence the caller took.
    const given = options.fence;
    // A fence given for a run this worker fences (a person's message the
    // runtime delivers at a step boundary) gets that run's own checks: its
    // entry unexpired, and every lease above it held.
    const registered = given !== undefined && runId !== null ? runFences.get(fenceKey(runId, given.token)) : undefined;
    const fence: RunFence | undefined = runFence ?? registered ?? (given === undefined ? undefined : {
      lease: given,
      check: async () => { if ((await store.get(given.key))?.token !== given.token) throw HarnessError.sessionLockLost(); },
    });
    // Each write of the run's own rows is CONDITIONED on the lease (G-472
    // W2b): a store with putIfLease / appendLogIfLease checks the token and
    // writes in one atomic step, so a takeover between the fence above and
    // the store call cannot let the write land. A store without the method
    // gets the fence once more just before the call, which leaves that call
    // itself as a window; the host is told once (warnUnconditioned).
    const owned = async (conditioned: ((leaseKey: string, token: string) => Promise<boolean>) | undefined, plain: () => Promise<void>): Promise<void> => {
      if (fence === undefined) return plain();
      // The lease is asserted (its run's entry unexpired, for a run's fence)
      // immediately before the store's conditioned write, which then catches
      // a takeover atomically through the token. A subagent child's write is
      // made while every lease above its own is held (`hold`).
      const write = async (): Promise<void> => {
        await fence.check();
        if (conditioned !== undefined) {
          if (!(await conditioned(fence.lease.key, fence.lease.token))) throw HarnessError.sessionLockLost();
          return;
        }
        warnUnconditioned(store);
        await plain();
      };
      await (fence.hold === undefined ? write() : fence.hold(write));
    };
    const forced = inRun !== null && options.supersede === true;
    const build = own ? options.build : undefined;
    // Which calls of each step this write parks no source supplies now
    // (G-493), decided before the write and stored with it, so the flag
    // lands only with the park row, under the same lease check.
    // Read inside the thread lock, so a write keeps its place in line while
    // the session's offer is asked (a write that parks nothing, or the
    // runtime's own, never waits for it). With no runtime to ask, it is
    // stored as not known.
    const offered = inRun !== null ? options.offered : undefined;
    const written = async (): Promise<readonly JsonObject[]> => {
      if (options.origin === HARNESS_RECORDING) return messages;
      const prepared = this.#withUnsupplied(messages, offered, inRun !== null);
      return prepared instanceof Promise ? await prepared : prepared;
    };
    const guard = options.guard;

    if (supportsAppendLog(store)) {
      return store.withLock(this.key, async () => {
        await fence?.check();
        const length = (await store.logLength(this.key)) ?? (await this.#migrate(store));
        // A supersede needs the stored rows only while a paused step has an
        // open call. Whether one has is kept beside the log (its position,
        // never a copy of a row; written only when it changes), so an append
        // with nothing open never reads the whole log. A guarded or built
        // write reads it all: its check is about every stored row.
        const payload = (await store.get(this.key)) ?? {};
        const kept = keptOpen(payload[OPEN_STEP_KEY]);
        const full = kept === false && guard === undefined && build === undefined ? [] : (await store.readLog(this.key)) ?? [];
        const rows = this.#view(full);
        const stored = (): ThreadMessage[] => storedRows(full.map((entry) => this.#toMessage(entry)));
        await guard?.(rows, stored);
        const batch = build === undefined ? [...await written()] : await build(rows, stored);
        const plan = own && inRun === null ? batch.map((message) => ({ message, own })) : planned(rows, runs(readable(full)), batch, inRun, forced, stored);
        const appended = this.#entries(plan, length, runId, own);
        // Proved AGAIN, with the write itself (G-472 W2b): a store whose
        // locks expire may have let another worker take the session (and the
        // lease) while this write read the log; the write is then refused.
        if (appended.length > 0) {
          const conditioned = store.appendLogIfLease === undefined ? undefined
            : (leaseKey: string, token: string) => store.appendLogIfLease!(this.key, appended, leaseKey, token);
          await owned(conditioned, () => store.appendLog(this.key, appended));
          if (inRun !== null) noteParked(inRun, appended);
        }
        // With nothing open before, an open step can only be one just appended.
        const covered = kept === false ? appended : [...full, ...appended];
        const next = openStep(this.#view(covered), readable(covered));
        if (kept !== next) {
          await store.put(this.key, { ...((await store.get(this.key)) ?? {}), [OPEN_STEP_KEY]: { v: 1, open: next } });
        }

        return appended.map((entry) => this.#toMessage(entry));
      });
    }

    return store.withLock(this.key, async () => {
      await fence?.check();
      const stored = (await store.get(this.key)) ?? {};
      // An entry that is no object is kept as it is. It has no position, and the
      // next row never takes one that is in use.
      const existing = Array.isArray(stored.messages) ? stored.messages : [];
      const objects = existing.filter(isJsonObject);
      const last = objects.reduce((most, { position }) => (Number.isSafeInteger(position) ? Math.max(most, position as number) : most), objects.length);
      const rows = this.#view(existing);
      const read = (): ThreadMessage[] => storedRows(existing.map((entry) => this.#toMessage(entry)));
      await guard?.(rows, read);
      const batch = build === undefined ? [...await written()] : await build(rows, read);

      const plan = own && inRun === null ? batch.map((message) => ({ message, own })) : planned(rows, runs(readable(existing)), batch, inRun, forced, read);
      const appended = this.#entries(plan, last, runId, own);
      if (appended.length === 0) return [];

      // Proved AGAIN, with the write itself (G-472 W2b; see above).
      const payload: JsonObject = { ...stored, messages: [...existing, ...appended] as unknown as JsonValue[] };
      const conditioned = store.putIfLease === undefined ? undefined
        : (leaseKey: string, token: string) => store.putIfLease!(this.key, payload, leaseKey, token);
      await owned(conditioned, () => store.put(this.key, payload));
      if (inRun !== null) noteParked(inRun, appended);

      return appended.map((entry) => this.#toMessage(entry));
    });
  }

  /**
   * Run `callback` holding this thread's write lock, the lock every record()
   * holds: the run lease is taken over under it (Session.takeRunLease), so a
   * takeover and a run's fenced write are one order. @internal
   */
  async withWriteLock<T>(callback: () => Promise<T>): Promise<T> {
    return this.store.withLock(this.key, callback);
  }

  /** Stored entries as the readers take them (readerRows): those that are objects, each at its own position. */
  #view(entries: readonly JsonValue[]): JsonObject[] {
    const objects = readable(entries);
    return withPositions(
      readerRows(objects.map((entry) => ({ message: this.#toMessage(entry).message, harness: entry.harness === true }))),
      objects.map((entry, index) => (typeof entry.position === 'number' && Number.isSafeInteger(entry.position) && entry.position > 0 ? entry.position : index + 1)),
    );
  }

  /**
   * Every stored row as the harness's readers take them (readerRows): what
   * the runtime reads to decide. @internal
   */
  async readerRows(): Promise<JsonObject[]> {
    return this.#view(await this.#read());
  }

  /**
   * Every stored row as the readers take them, read INSIDE the thread lock and
   * never from the turn's snapshot, so a write already queued when it is
   * called (a listener's or a host's, made while the run was stopping) has
   * landed first. DECISION 8: what a parked turn reports as still pending is
   * read this way. @internal
   */
  async settledReaderRows(): Promise<JsonObject[]> {
    return this.#view(await this.#settled());
  }

  /** Both readings, of ONE such read: `rows` as settledReaderRows() gives them, `messages` as read() does. @internal */
  async settledRead(): Promise<{ rows: JsonObject[]; messages: ThreadMessage[] }> {
    const entries = await this.#settled();
    return { rows: this.#view(entries), messages: storedRows(entries.map((entry) => this.#toMessage(entry))) };
  }

  async #settled(): Promise<JsonValue[]> {
    const store = this.store;
    forgetThreadSnapshot(this.key);
    try {
      return await store.withLock(this.key, async () => (supportsAppendLog(store) ? ((await store.readLog(this.key)) ?? (await this.#stored())) : await this.#stored()));
    } finally {
      forgetThreadSnapshot(this.key);
    }
  }

  /**
   * Whether the paused step has a call with no result (a new message would
   * supersede it): read from the open-step fact kept beside a log, else the
   * rows. @internal
   */
  async hasOpenStep(): Promise<boolean> {
    if (supportsAppendLog(this.store)) {
      const kept = keptOpen(((await this.store.get(this.key)) ?? {})[OPEN_STEP_KEY]);
      if (kept === false) return false;
    }

    return supersededRow(await this.readerRows()) !== null;
  }

  /**
   * Forget the conversation.
   *
   * Deliberately separate from `Session.forget()`, which drops only the
   * ephemeral half. Losing a thread is not a cache miss and must never be a
   * side effect of clearing session state.
   */
  async clear(): Promise<void> {
    const store = this.store;
    forgetThreadSnapshot(this.key);

    try {
      await store.withLock(this.key, async () => {
        if (supportsAppendLog(store)) await store.clearLog(this.key);
        const stored = await store.get(this.key);
        if (stored !== null) {
          const { [OPEN_STEP_KEY]: _open, ...rest } = stored;
          await store.put(this.key, { ...rest, messages: [] });
        }
      });
    } finally {
      forgetThreadSnapshot(this.key);
    }
  }

  /**
   * Move a whole-payload thread into the log, once, the first time it grows.
   *
   * The log is written FIRST and the payload emptied after it. A crash between
   * the two leaves both, and the log wins on every read, so nothing is lost
   * and nothing is counted twice. Returns how many entries the log now holds.
   */
  async #migrate(store: SessionStore & AppendLogStore): Promise<number> {
    const existing = await this.#stored();
    // A log holds objects only: any other entry is kept inside one that is read the same.
    await store.appendLog(this.key, existing.map((entry) => (isJsonObject(entry) ? entry : { message: { type: UNREADABLE_ENTRY, entry } })));

    if (existing.length > 0) {
      const stored = (await store.get(this.key)) ?? {};
      await store.put(this.key, { ...stored, messages: [] });
    }

    return existing.length;
  }

  /**
   * The entries to append. `harness`: the batch is the runtime's own in-run
   * write; a replaced denial the thread adds (planned) is always the
   * harness's own. Only such an entry carries `harness: true` (TS 0.11.x's
   * entry shape), and only its marks are read (readerRows).
   */
  /**
   * `messages` with each parking step (an assistant row asking for approval)
   * carrying UNSUPPLIED_AT_PARK_KEY: its calls whose tool this session's
   * offer does not serve now (`offered`, the runtime's own turn, or the
   * session's probe), by identity. With neither, the step is stored without
   * it: not known, and read by the offer when it is answered. The harness's own
   * reading, never the writer's: a flag on any row is dropped.
   */
  #withUnsupplied(messages: readonly JsonObject[], offered: readonly string[] | undefined, own: boolean): JsonObject[] | Promise<JsonObject[]> {
    const parks = (message: JsonObject): boolean => message.type === 'assistant' && Array.isArray(message.tool_approval_requests) && message.tool_approval_requests.length > 0;
    const flagged = (served: ReadonlySet<string> | null): JsonObject[] => messages.map((message) => {
      // The park mark is the harness's own as well: the runtime's own park
      // gets a fresh one, and a mark any writer passed is dropped.
      const { [UNSUPPLIED_AT_PARK_KEY]: _claimed, [PARK_MARK_KEY]: _mark, ...rest } = message;
      if (parks(message) && served !== null) {
        return { ...rest, [UNSUPPLIED_AT_PARK_KEY]: unsuppliedNames(message, served), ...(own ? { [PARK_MARK_KEY]: randomBytes(16).toString('hex') } : {}) };
      }
      return Object.hasOwn(message, UNSUPPLIED_AT_PARK_KEY) || Object.hasOwn(message, PARK_MARK_KEY) ? rest : message;
    });
    if (!messages.some(parks)) return flagged(new Set());
    if (offered !== undefined) return flagged(new Set(offered));
    const probe = this.offerProbe;
    if (probe === null) return flagged(null);
    const names = [...new Set(messages.filter(parks).flatMap((message) => (Array.isArray(message.tool_calls) ? message.tool_calls : [])
      .map((call) => (isJsonObject(call) && typeof call.name === 'string' ? call.name : ''))))];
    return probe(names).then(flagged, () => flagged(new Set()));
  }

  #entries(messages: readonly Planned[], length: number, runId: string | null, harness: boolean): JsonObject[] {
    const recordedAt = new Date().toISOString();

    // Every stored step's approval requests are bound to their own calls
    // (round 15): a host's as well as the runtime's.
    return messages.map(({ message, own }, index) => ({
      position: length + index + 1,
      // Stored as what ran (G-472, thr-0056), whoever wrote it.
      message: withBoundRequests(storedAsRun(message)),
      run_id: runId,
      recorded_at: recordedAt,
      ...(harness || own ? { harness: true } : {}),
    }));
  }

  #toMessage(entry: JsonValue): ThreadMessage {
    if (!isJsonObject(entry)) return { position: 0, message: { type: UNREADABLE_ENTRY }, runId: null, recordedAt: '' };
    const message = entry.message;

    if (!isJsonObject(message)) {
      throw HarnessError.unmappableContent(
        `a stored thread entry has no message object (position ${String(entry.position)})`,
      );
    }

    return {
      position: typeof entry.position === 'number' ? entry.position : 0,
      message,
      runId: typeof entry.run_id === 'string' ? entry.run_id : null,
      recordedAt: typeof entry.recorded_at === 'string' ? entry.recorded_at : '',
      ...(entry.harness === true ? { harness: true as const } : {}),
    };
  }
}

/** The turn's snapshot of each thread it read (Thread.#read), by thread key. */
const snapshots = new AsyncLocalStorage<Map<string, { store: SessionStore; entries: JsonValue[] }>>();

/**
 * Run `body` as one turn (BRIEF-R16 item 7): the thread reads it makes before
 * its first write share one read of each thread. @internal Used by the runtime.
 */
export function withThreadSnapshots<T>(body: () => T): T {
  // A nested turn (a tool's own send) shares its outer turn's snapshot, so a
  // write by either ends it for both.
  return snapshots.run(snapshots.getStore() ?? new Map(), body);
}

/** End the current turn's snapshot of the thread under `key` (a write, a session lock). @internal */
export function forgetThreadSnapshot(key: string): void {
  snapshots.getStore()?.delete(key);
}

/**
 * The run the runtime is recording rows for, set only around its own record()
 * calls (DECISION B): a token the FIRST record() inside it takes (G-406).
 */
const recording = new AsyncLocalStorage<{ runId: string; used: boolean }>();

/**
 * Record rows as the harness's own, inside `runId` (DECISION B): the only way
 * a row counts as written inside the run that owns a paused step. The token
 * is private and single-use: the one record() `record` makes takes it, so
 * anything recorded during that write's window (a store hook, a listener, a
 * callback scheduled from inside it) is outside the run.
 *
 * @internal Called by the runtime around its own record() calls.
 */
export function recordingInRun<T>(runId: string, record: () => T): T {
  return recording.run({ runId, used: false }, record);
}

/**
 * Each live run's lease fence (G-414): `check` throws session_lock_lost when
 * the run no longer holds its lease; `lease` is what a store's putIfLease /
 * appendLogIfLease must find for the run's write to land (G-472 W2b).
 */
interface RunFence {
  check: () => Promise<void>;
  lease: { key: string; token: string };
  /** Runs the check and the write while every lease above the run's is held (a subagent child's). */
  hold?: <T>(work: () => Promise<T>) => Promise<T>;
}

const runFences = new Map<string, RunFence>();

/**
 * The park mark and offer digest the last write the runtime made in each run
 * parked with, as that write made them: filled only by the in-run write that
 * stored the park row, taken (and removed) by Session.rememberParkMark(). No
 * caller supplies either value (the reference's Thread::takeParkedIn).
 */
const parkedIn = new Map<string, { mark: string; offer: string }>();

function noteParked(runId: string, appended: readonly JsonObject[]): void {
  for (const entry of appended) {
    const message = entry.message;
    if (isJsonObject(message) && typeof message[PARK_MARK_KEY] === 'string') {
      parkedIn.set(runId, { mark: message[PARK_MARK_KEY], offer: offerDigest(message) });
    }
  }
}

/** The park the last write in run `runId` made, removed as it is read; null when none. @internal */
export function takeParkedIn(runId: string): { mark: string; offer: string } | null {
  const parked = parkedIn.get(runId) ?? null;
  parkedIn.delete(runId);
  return parked;
}

/**
 * Fence every row `runId` writes as its own (recordingInRun) with `check`,
 * and condition each such write on `lease`, until the returned function is
 * called. @internal Called by the runtime for each turn, with the run lease
 * it took.
 */
export function fenceRun(runId: string, check: () => Promise<void>, lease: { key: string; token: string }, hold?: <T>(work: () => Promise<T>) => Promise<T>): () => void {
  const fence: RunFence = hold === undefined ? { check, lease } : { check, lease, hold };
  const key = fenceKey(runId, lease.token);
  runFences.set(key, fence);
  return () => { if (runFences.get(key) === fence) runFences.delete(key); };
}

function fenceKey(runId: string, token: string): string {
  return JSON.stringify([runId, token]);
}

/** The stores already told their run writes are not lease-conditioned (one warning each). */
const warnedUnconditioned = new WeakSet<SessionStore>();

/** Warn once per store that a run's own write to it is not lease-conditioned (G-472 W2b). @internal */
export function warnUnconditioned(store: SessionStore): void {
  const underlying = underlyingStore(store);
  if (warnedUnconditioned.has(underlying)) return;
  warnedUnconditioned.add(underlying);
  console.warn(`prism-harness: this session store has no putIfLease (appendLogIfLease for an append-log store), so a run's own write is checked against its run lease just before the store call, not in the same step; another worker that takes the session during that call can have the write land anyway. Implement it to close that window (README, "The run lease").`);
}

/** A row to append, and whether the thread itself wrote it (a replaced denial). */
type Planned = { message: JsonObject; own: boolean };

/**
 * The rows to append: `messages`, with the paused step's denials before the
 * first row that supersedes it (DECISION B), in the SAME write (G-404: never
 * a denial written alone, before its superseding row). Superseded by any
 * later assistant row with tool calls; or a later assistant text row or user
 * row recorded outside the runs that own the step (the run that recorded it
 * and every run that recorded one of its results): its run id null, another
 * run, or a run id the caller merely passed (only the runtime's
 * recordingInRun() makes a row the run's own). `forced`: the runtime's new
 * message, outside whatever run records it.
 *
 * NEVER REFUSED (round 15): a call the resolver has started (its started
 * row, and no result) is answered in progress, so the denial leaves it out,
 * and nothing about a running call can refuse a host's or a tool's write.
 * `rows` are every stored row as the readers take them; `runIds` the run
 * that recorded each.
 */
function planned(rows: readonly JsonObject[], runIds: readonly (string | null)[], messages: readonly JsonObject[], inRun: string | null, forced: boolean, stored: () => ThreadMessage[]): Planned[] {
  const plain = messages.map((message) => ({ message, own: false }));
  const at = supersedingAt(rows, runIds, messages, inRun, forced);
  if (at === -1) return plain;
  const before = messages.slice(0, at).filter((message) => message.type === 'tool_result').map((message) => (inRun === null ? message : { ...message, harness: true }));
  // The selector also gives an answer without a tool call: nothing of it is open.
  const step = pausedStepIndex(rows);
  if (step === null || !isToolStep(rows[step])) return plain;
  const denial = supersededRow(rows, before, whenReplaced(stored(), positionAt(rows, step), stepCalls(rows[step])));
  if (denial === null) return plain;

  return [...plain.slice(0, at), { message: denial as unknown as JsonObject, own: true }, ...plain.slice(at)];
}

/**
 * What is stored for each open call of the paused step (`answersWhenReplaced`).
 * Where the stored rows have no such step at its position, whether a call of it
 * ran is not known: nothing is stored for any.
 */
function whenReplaced(messages: readonly ThreadMessage[], position: number, calls: readonly JsonObject[]): ReadonlyMap<number, string | null> {
  const step = messages.find((entry) => entry.position === position)?.message;
  const answers = stepCalls(step).length === calls.length ? answersWhenReplaced(messages, position) : undefined;
  return answers ?? new Map(calls.map((_call, at) => [at, null]));
}

/** The stored entries that hold a row: not one that is no object, nor what a log keeps of one. */
function readable(entries: readonly JsonValue[]): JsonObject[] {
  return entries.filter(isJsonObject).filter((entry) => !(isJsonObject(entry.message) && entry.message.type === UNREADABLE_ENTRY));
}

/** The run that recorded each stored entry. */
function runs(entries: readonly JsonObject[]): (string | null)[] {
  return entries.map((entry) => (typeof entry.run_id === 'string' ? entry.run_id : null));
}

/**
 * The index in `messages` of the first row that supersedes the paused step
 * of `rows`, or -1 (DECISION B, the rule planned() writes the denial by).
 * The paused step, by the one selector (G-397), and the runs that own it:
 * the run that recorded it and every run that recorded one of its results.
 */
function supersedingAt(rows: readonly JsonObject[], runIds: readonly (string | null)[], messages: readonly JsonObject[], inRun: string | null, forced: boolean): number {
  const step = pausedStepIndex(rows);
  const owners = new Set<string>();
  if (step !== null) {
    // ONE TRUST SIGNAL (round 16): only rows the runtime wrote make a run an
    // owner; a run id a host row carries is never evidence of anything.
    const own = rows[step]?.harness === true ? runIds[step] ?? null : null;
    if (own !== null) owners.add(own);
    const markedBy = markedOwners(rows);
    for (const [index, row] of rows.entries()) {
      if (index <= step || row.harness !== true) continue;
      const runId = runIds[index] ?? null;
      // A result row a harness mark gives to an EARLIER step (round 15) is
      // that step's: its run does not own this one.
      const owner = markedBy[index];
      if (owner !== undefined && owner !== step) continue;
      if (row.type === 'tool_result' && runId !== null && Array.isArray(row.tool_results) && row.tool_results.length > 0) owners.add(runId);
    }
  }
  const outside = forced || inRun === null || !owners.has(inRun);

  // A host's exact copy of a step is no row (G-418, round 18; G-472 F3): it
  // supersedes nothing, as every reader reads it (the reference's
  // Thread::isOnlyACopy()).
  return messages.findIndex((message) => !(inRun === null && isOnlyACopy(rows, message)) && supersedes(message, outside));
}

/**
 * Whether `message`, stored now as a host row after `rows`, would be read as
 * no row at all: every call it holds a copy (withoutCopiedCalls) and no text.
 */
function isOnlyACopy(rows: readonly JsonObject[], message: JsonObject): boolean {
  if (message.type !== 'assistant' || !Array.isArray(message.tool_calls) || message.tool_calls.length === 0) return false;
  const candidate = readerRow(message, false);
  const read = withoutCopiedCalls([...rows, candidate]).at(-1);
  return read !== undefined && onlyACopy(read);
}

/** Where an append-log thread keeps whether its paused step has an open call (DECISION B): its position, or false. */
const OPEN_STEP_KEY = 'harness_open_step';

/**
 * The kept open-step fact: the position of the paused step with an open
 * call, `false` for none, or undefined when it is not kept (a thread written
 * before it): then the log is read.
 */
function keptOpen(value: JsonValue | undefined): number | false | undefined {
  if (!isJsonObject(value) || value.v !== 1) return undefined;
  return value.open === false ? false : typeof value.open === 'number' && Number.isSafeInteger(value.open) ? value.open : undefined;
}

/**
 * The position of the paused step while it has a call with no answer (a
 * supersede would deny it), else false. `rows`: entries as the readers take
 * them, the row at index i at position i + 1 of what they cover.
 */
function openStep(rows: readonly JsonObject[], entries: readonly JsonObject[]): number | false {
  const step = pausedStepIndex(rows);
  if (step === null || supersededRow(rows) === null) return false;
  const position = entries[step]?.position;

  return typeof position === 'number' ? position : false;
}
