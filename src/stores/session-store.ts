import type { JsonObject } from '../json.js';

/**
 * Whether a store's contents survive a deploy.
 *
 * This is the distinction the whole state layer turns on. An in-memory map or a
 * Redis used as a cache is the natural home for live session state — and a
 * cache is disposable by definition. Something has to say which of the two a
 * configured store actually is, because the package cannot detect it and
 * guessing wrong loses a half-executed agent action rather than a cheap value.
 */
export type Durability =
  /**
   * Contents may vanish at any time — a flush, an eviction, a deploy.
   *
   * Only safe for state whose loss degrades to a default: the active mode, the
   * selected model, run bookkeeping. Ask again and you get a sensible answer.
   */
  | 'volatile'
  /**
   * Contents survive until deliberately removed.
   *
   * Required for anything whose loss is a correctness failure rather than an
   * inconvenience — a pending tool approval is a half-executed action waiting
   * on a human, and it has to outlive the request, the worker, and a deploy.
   */
  | 'durable';

export function isDurable(durability: Durability): boolean {
  return durability === 'durable';
}

export type LockScope = 'process' | 'host' | 'distributed' | 'unsupported';

/**
 * Where session state lives between turns.
 *
 * A server handles a request and moves on, so a session cannot be an object
 * held in memory the way a single-process agent's is — it has to be
 * reconstructed from a store every time. This is that store.
 *
 * Implementations declare their OWN durability rather than having it inferred.
 * Only the application knows whether its Redis is persistent or a disposable
 * cache, and the difference decides whether losing the contents is a shrug or a
 * lost agent action.
 */
export interface SessionStore {
  /** Required to opt into indexed namespaces; absent declarations are refused there. */
  lockScope?(): LockScope;
  sharingScope?(): LockScope;
  /** Null when nothing is stored. */
  get(key: string): Promise<JsonObject | null>;

  /** `ttlSeconds` of null keeps the payload until it is removed. */
  put(key: string, payload: JsonObject, ttlSeconds?: number | null): Promise<void>;

  forget(key: string): Promise<void>;

  /**
   * Run the callback while holding an EXCLUSIVE lock on the key.
   *
   * Two workers can resolve the same session at the same moment — a queued job
   * finishing a run while the user sends another message is ordinary, not
   * exotic. Whatever must not happen twice goes in here.
   *
   * Returns the callback's value. Throws `HarnessError` code `session_locked`
   * if the lock cannot be acquired within `waitSeconds`, rather than running
   * the callback anyway.
   *
   * The contract every implementation keeps (README "Store lock contract"):
   *  - Inside the lock: every read-decide-write that must not happen twice;
   *    state is read AFTER the lock is acquired.
   *  - NOT reentrant: a `withLock` on the same key from inside its own
   *    callback waits and then fails `session_locked`. It never runs the
   *    inner callback without the lock. Only different keys nest.
   *  - Readers stay synchronous: the thread-row readers (thread-rows.ts) work
   *    on rows already read and never await, the store or anything else,
   *    partway through a read. Their per-call index cache is module state
   *    that lives until the outermost reader returns; an await inside a
   *    reader would let another call's reads share it.
   *  - A custom store is exclusive per key across every process sharing it,
   *    bounds the wait, releases on every exit (a rejection included),
   *    recovers a dead holder's lock (by its `ttlSeconds` expiry, or by
   *    proving the holder dead), releases only its own
   *    hold, and resolves with the callback's value or rejects with its error
   *    unchanged.
   *  - Keys the harness makes up are locked like any other, including keys no
   *    record is stored under: `<sessionKey>:lease-lock` (`<leaseKey>-lock`),
   *    `<sessionKey>:lease-mirror-lock` and `<sessionKey>:write-fence-lock`
   *    among them.
   *  - putIfLease / appendLogIfLease, when offered, check the token and write
   *    as one step: under `<leaseKey>-lock` through this method, or in a
   *    transaction (README "The run lease"). `leaseKey` is the lease record,
   *    its `<sessionKey>:lease-mirror` copy, or a decision's
   *    `<sessionKey>:write-fence`. A run's own writes call them with the
   *    written key's own lock held; the reaper's token swap and end-of-run
   *    write do not. In every case they take `<leaseKey>-lock` and nothing
   *    else.
   *  - Lock order: a key's own lock first, then the lease locks: each
   *    ancestor run's `<leaseKey>-lock`, root first, then the writing run's
   *    own (the lease record's, or its copy's). Taking a lease, the harness
   *    holds `<leaseKey>-lock` while it updates the copy under
   *    `<sessionKey>:lease-mirror-lock`. A key's own lock is never taken while
   *    one of these `-lock` locks is held.
   */
  withLock<T>(
    key: string,
    callback: () => T | Promise<T>,
    ttlSeconds?: number,
    waitSeconds?: number,
  ): Promise<T>;

  /**
   * OPTIONAL (G-472 W2b): put() ONLY while the run still holds its lease, as
   * one atomic step. Read `leaseKey` IN THIS STORE; when it holds an object
   * whose `token` equals `token`, put `payload` at `key` and return true;
   * otherwise write NOTHING and return false (never throw for a lost lease).
   * The check and the write must not be separable: no other writer of
   * `leaseKey` may change it between them (a store with transactions uses
   * one; the built-in stores hold `<leaseKey>-lock`, the lock the harness
   * takes to change that record).
   *
   * The harness calls it for every row a run writes as its own, with the
   * thread key's `withLock` held. A store without it is still supported: the
   * harness then checks the lease just before an ordinary put, which leaves a
   * window inside that one store call (the README's "The run lease").
   */
  putIfLease?(key: string, payload: JsonObject, leaseKey: string, token: string, ttlSeconds?: number | null): Promise<boolean>;

  /**
   * Whether this store's contents survive a deploy.
   *
   * Read by the manager when a slot is resolved: a store that reports itself
   * volatile is refused for durable state instead of silently accepting it.
   */
  durability(): Durability;
}

/**
 * OPTIONAL: an append-only log per key, which a store may offer for threads.
 *
 * A thread only ever grows at the end, and through `get`/`put` every new
 * message costs a read, parse, serialise and rewrite of the WHOLE conversation.
 * That is quadratic over a session: Genie 2 measured a 9 MB thread being
 * rewritten for every chat row. A store that can append says so by
 * implementing this, and `Thread` then writes one line per message. A store
 * that does not keeps working through `get`/`put` exactly as before.
 *
 * Every method is called with the key's `withLock` held by the caller.
 */
export interface AppendLogStore {
  /** Durably append entries in order. One line each; nothing earlier is rewritten. */
  appendLog(key: string, entries: readonly JsonObject[]): Promise<void>;

  /**
   * OPTIONAL (G-472 W2b): appendLog() ONLY while the run still holds its
   * lease, as one atomic step; true when appended, false (nothing appended)
   * when `leaseKey` in this store no longer holds `token`. The same contract
   * as SessionStore.putIfLease.
   */
  appendLogIfLease?(key: string, entries: readonly JsonObject[], leaseKey: string, token: string): Promise<boolean>;

  /**
   * Every complete entry, or null when no log exists for the key.
   *
   * A torn LAST line (a write cut off by a crash) is dropped. A damaged line
   * anywhere else is history that cannot be read, and is refused loudly.
   */
  readLog(key: string): Promise<JsonObject[] | null>;

  /** How many complete entries, or null when no log exists. Need not read them all. */
  logLength(key: string): Promise<number | null>;

  /** Drop every entry; the log then exists and is empty. */
  clearLog(key: string): Promise<void>;
}

export function supportsAppendLog(store: SessionStore): store is SessionStore & AppendLogStore {
  const candidate = store as Partial<AppendLogStore>;

  return typeof candidate.appendLog === 'function' && typeof candidate.readLog === 'function'
    && typeof candidate.logLength === 'function' && typeof candidate.clearLog === 'function';
}
