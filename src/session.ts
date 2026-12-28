import { ParticipantRef, SessionAddress } from './address.js';
import { indexedStore, storeLockRank, StoreAddressIndex } from './address-index.js';
import type { JsonObject, JsonValue } from './json.js';
import { isJsonObject } from './json.js';
import type { SessionStore } from './stores/session-store.js';
import { StoreTaskSource } from './store-task-source.js';
import type { StoreTaskSourceOptions } from './store-task-source.js';
import { Thread } from './thread.js';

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

export interface RunState extends JsonObject {
  id: string;
  status: 'running' | 'completed' | 'failed';
  mode?: string;
  provider?: string;
  model?: string;
  started_at?: string;
  /** The last run step `seq` this run emitted, so a resumed stream continues it. */
  last_seq?: number;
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
 *  - model, provider and run bookkeeping are EPHEMERAL. Lose them and the
 *    next turn falls back to a default, which is a shrug.
 *  - the mode is DURABLE, with a copy in the ephemeral half: it decides which
 *    tools a run has and which of them ask a person.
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

  #resolutionOnly = false;
  #resolvedMode: string | null = null;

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
    // While tools are resolved, the mode they are resolved for; to a policy asked later, the mode of that moment.
    if (this.#resolutionOnly && this.#resolvedMode !== null) return this.#resolvedMode;
    return (await this.#readMode()).mode ?? this.#resolvedMode;
  }

  async usingMode(mode: string): Promise<this> {
    this.#assertWritable();
    // The durable copy first, both under one lock: a turn that starts meanwhile cannot put the old mode back.
    return this.#durable.withLock(this.#modeKey, async () => {
      await this.#durable.put(this.#modeKey, { mode });
      return this.#putState((state) => ({ ...state, mode, mode_kept: mode }));
    });
  }

  /**
   * The one place that says which copy of the mode counts. `mode` and `mode_kept` are written together, right after the
   * durable copy, so a short-lived state in which they agree only repeats that copy, and the durable one counts: another
   * process, with a short-lived store of its own, can have switched it since. `keep` is the short-lived mode where the
   * durable copy has to be brought up to it. The mode is null when none was chosen, or after `forget()`. What is there and
   * names no mode gives an empty name, which is no configured mode, so nothing runs in it.
   */
  async #readMode(): Promise<{ mode: string | null; keep: string | null }> {
    const { mode, mode_kept } = await this.state();
    // 0.11.3 or older switched it: that version writes `mode` alone.
    if (typeof mode === 'string' && mode !== mode_kept) return { mode, keep: mode };
    const kept = await this.#durable.get(this.#modeKey);
    // Not kept although it was written: the entry was lost, or the store does not take its key. `forget()` leaves a mark.
    if (kept === null && typeof mode === 'string') return { mode, keep: mode };
    if (typeof kept?.mode === 'string') return { mode: kept.mode, keep: null };
    const none = (mode === undefined || mode === null || typeof mode === 'string') && (kept === null || (kept.mode === null && kept.forgotten === true));
    return { mode: none ? null : '', keep: null };
  }

  /** At the start of a turn, before the mode is read: brings the durable copy up to a short-lived one it does not have. @internal */
  async keepMode(): Promise<void> {
    if ((await this.#readMode()).keep === null) return;
    await this.#durable.withLock(this.#modeKey, async () => {
      const { keep } = await this.#readMode();
      if (keep === null) return;
      await this.#durable.put(this.#modeKey, { mode: keep });
      await this.#putState((state) => ({ ...state, mode_kept: keep }));
    });
  }

  async model(): Promise<string | null> {
    return this.#readString('model');
  }

  async usingModel(model: string): Promise<this> {
    return this.#changeState((state) => ({ ...state, model }));
  }

  async provider(): Promise<string | null> {
    return this.#readString('provider');
  }

  async usingProvider(provider: string): Promise<this> {
    return this.#changeState((state) => ({ ...state, provider }));
  }

  /** Read from the store every time: another worker, or another object of the same session, can have changed it since. */
  async state(): Promise<JsonObject> {
    const state = (await this.#ephemeral.get(this.#ephemeralKey())) ?? {};

    return this.#resolutionOnly ? structuredClone(state) : state;
  }

  /**
   * Drop the ephemeral half and the mode. THE CONVERSATION IS UNTOUCHED. The entry of the mode stays, as a mark that it was
   * forgotten: another process can still hold the mode, and without the mark it could not tell this from a lost entry.
   */
  async forget(): Promise<this> {
    this.#assertWritable();
    await this.#durable.withLock(this.#modeKey, async () => {
      await this.#durable.put(this.#modeKey, { mode: null, forgotten: true });
      await this.#ephemeral.forget(this.#ephemeralKey());
    });

    return this;
  }

  // -- durable half ----------------------------------------------------------

  /** The stored conversation this session is bound to. */
  thread(): Thread {
    this.#assertWritable();
    const store = this.#addressIndex ? indexedStore(this.#rawDurable, this.#addressIndex, this.address, 'durable', 'thread') : this.#durable;
    return new Thread(store, `${this.key()}:thread`);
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

  /**
   * The places of those of the `calls` of `step` the application has not been
   * told of yet, noted as told from now on. Only the newest step is kept: an
   * earlier one is never told of again. After the thread was cleared another
   * step can have its position, so when it was recorded and the id of each call
   * count too; calls that share an id differ by their place. Call it inside
   * `lock()`.
   *
   * @internal
   */
  async tellingOnce(step: { position: number; recordedAt: string }, calls: readonly { at: number; id: string }[]): Promise<number[]> {
    this.#assertWritable();
    return this.#durable.withLock(this.#durableKey(), async () => {
      const stored = (await this.#durable.get(this.#durableKey())) ?? {};
      const told = isJsonObject(stored.told_calls) && stored.told_calls.position === step.position && stored.told_calls.recorded_at === step.recordedAt
        && Array.isArray(stored.told_calls.calls) ? stored.told_calls.calls : [];
      const key = ({ at, id }: { at: number; id: string }): string => `${at}:${id}`;
      const fresh = calls.filter((call) => !told.includes(key(call)));
      if (fresh.length > 0) await this.#durable.put(this.#durableKey(), { ...stored, told_calls: { position: step.position, recorded_at: step.recordedAt, calls: [...told, ...fresh.map(key)] } });

      return fresh.map(({ at }) => at);
    });
  }

  // -- runs ------------------------------------------------------------------

  async run(): Promise<RunState | null> {
    return runIn(await this.state());
  }

  async beginRun(id: string, mode: string, provider: string, model: string): Promise<this> {
    const run = {
      id,
      status: 'running',
      mode,
      provider,
      model,
      started_at: new Date().toISOString(),
    };
    return this.#changeState((state) => ({ ...state, run }));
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
   * The last run step `seq` this run emitted, so a resumed stream continues it.
   * A run that is not the one in flight is left alone, as `completeRun()` does.
   *
   * @internal Written by the runtime after a stepped run closes.
   */
  async rememberStepSeq(id: string, seq: number): Promise<this> {
    if (!Number.isSafeInteger(seq) || seq < 0) throw new TypeError('A step sequence must be a nonnegative integer.');
    return this.#changeState((state) => {
      const current = runIn(state);
      return current === null || current.id !== id ? null : { ...state, run: { ...current, last_seq: seq } };
    });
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
      async () => callback(this),
      ttlSeconds,
      waitSeconds,
    );
  }

  // -- internals -------------------------------------------------------------

  #ephemeralKey(): string {
    return `${this.key()}:ephemeral`;
  }

  get #modeKey(): string { return `${this.key()}:mode`; }

  #durableKey(): string {
    return `${this.key()}:durable`;
  }

  /** Refuse explicit logical mutations; ordinary get() retains expired-entry cleanup. */
  async resolveReadOnly<T>(mode: string, resolve: (session: Session) => T | Promise<T>): Promise<T> {
    const view = new Session({ participant: this.participant, scope: this.scope, agent: this.agent, actor: this.actor,
      ephemeral: this.#rawEphemeral, durable: this.#rawDurable, addressIndex: this.#addressIndex, ttlSeconds: this.#ttlSeconds });
    view.#resolutionOnly = true; view.#resolvedMode = mode;
    try { return await resolve(view); }
    finally { view.#resolutionOnly = false; }
  }

  #assertWritable(): void {
    if (this.#resolutionOnly) throw new Error('Harness tool resolution is read-only.');
  }

  async #readString(key: string): Promise<string | null> {
    const value = (await this.state())[key];

    return typeof value === 'string' ? value : null;
  }

  /** Every change of the short-lived state is one read and one write under one lock: what another worker chose meanwhile, its mode first of all, is never written over. */
  async #changeState(change: (state: JsonObject) => JsonObject | null): Promise<this> {
    this.#assertWritable();
    return this.#durable.withLock(this.#modeKey, async () => this.#putState(change));
  }

  /** Only for a caller that holds that lock, which cannot be taken twice. Null: nothing is written. */
  async #putState(change: (state: JsonObject) => JsonObject | null): Promise<this> {
    const state = change(await this.state());
    if (state !== null) await this.#ephemeral.put(this.#ephemeralKey(), state, this.#ttlSeconds);

    return this;
  }

  /** One read and one write under one lock, as `tellingOnce()`, which writes the same entry: a capability taken away does not come back. */
  async #writeCapabilities(
    mutate: (capabilities: JsonObject) => JsonObject,
  ): Promise<this> {
    this.#assertWritable();
    return this.#durable.withLock(this.#durableKey(), async () => {
      const stored = (await this.#durable.get(this.#durableKey())) ?? {};
      const capabilities = isJsonObject(stored.capabilities) ? stored.capabilities : {};
      await this.#durable.put(this.#durableKey(), { ...stored, capabilities: mutate(capabilities) });

      return this;
    });
  }

  async #finishRun(id: string, status: 'completed' | 'failed', extra: JsonObject): Promise<this> {
    return this.#changeState((state) => {
      const current = runIn(state);

      // A run that is not the one in flight does not overwrite it. A late worker
      // reporting on a superseded run would otherwise mark the live one finished.
      if (current !== null && current.id !== id) return null;

      return { ...state, run: { ...(current ?? { id }), id, status, finished_at: new Date().toISOString(), ...extra } };
    });
  }
}

function runIn(state: JsonObject): RunState | null {
  return isJsonObject(state.run) && typeof state.run.id === 'string' ? (state.run as RunState) : null;
}
