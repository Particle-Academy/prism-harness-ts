import { createHash, randomBytes } from 'node:crypto';
import { readFileSync, readlinkSync } from 'node:fs';
import { hostname } from 'node:os';
import { HarnessError } from './errors.js';
import type { HarnessEvents } from './events.js';
import { isJsonObject, type JsonObject, type JsonValue } from './json.js';
import type { SessionStore } from './stores/session-store.js';
import type { Clock } from './store-task-source.js';
import { Thread } from './thread.js';
import { pausedApprovalIds, stepRequests } from './thread-rows.js';

/**
 * The run reaper (G-391.5), the reference's shape (sandbox g391-5-READY):
 * a run records its owner when it begins; `RunReaper.sweep()` ends a
 * `running` run only when it is this installation's, not parked on a person,
 * past its lease by more than the skew margin, has a POSITIVE death signal,
 * and its session lock can be taken without waiting. Anything else whose
 * lease has ended is `suspect`: reported, never ended. It settles records
 * only: nothing here signals or kills a process.
 */

export const RUN_INDEX_KEY = 'prism-harness:runs:running';
export const RUN_INDEX_MAX = 5000;
/** `{count}`: entries the cap dropped since a sweep last announced them. */
export const RUN_INDEX_DROPPED_KEY = 'prism-harness:runs:running:dropped';
/**
 * The log key of a run that could not be indexed: such a run is never reaped.
 * `console.warn(key, { session_key, run_id, error })`, `error` the error's
 * name only, never its message. Hosts should alert on it.
 */
export const RUN_INDEX_WRITE_FAILED_LOG = 'prism-harness.run_index_write_failed';
export const REAPER_HEARTBEAT_KEY = 'prism-harness:runs:reaper-heartbeat';
const LEASE_ID = /^[0-9a-f]{32}$/;
const START_IDENTITY = /^linux:([0-9a-f-]{36}):(pid:\[[0-9]{1,20}\]):([0-9]{1,20})$/;

export const systemSeconds: Clock = () => Math.floor(Date.now() / 1000);

/** Who owns a running run, and until when. `leaseUntil` is the worker's clock: a hint, read with the skew margin. */
export interface RunOwner {
  installation_id: string | null;
  host: string;
  pid: number;
  process_started_at: string | null;
  worker_id: string | null;
  lease_id: string;
  lease_until: number;
}

/** The owner a run record holds; null when it holds none, or one this runtime could not have written. */
export function runOwnerFrom(owner: JsonValue | undefined): RunOwner | null {
  if (!isJsonObject(owner)) return null;
  const { installation_id, host, pid, process_started_at, worker_id, lease_id, lease_until } = owner;
  if ((installation_id !== null && installation_id !== undefined && typeof installation_id !== 'string')
    || typeof host !== 'string' || host === ''
    || typeof pid !== 'number' || !Number.isSafeInteger(pid) || pid < 0
    || (process_started_at !== null && process_started_at !== undefined && typeof process_started_at !== 'string')
    || (worker_id !== null && worker_id !== undefined && typeof worker_id !== 'string')
    || typeof lease_id !== 'string' || !LEASE_ID.test(lease_id)
    || typeof lease_until !== 'number' || !Number.isSafeInteger(lease_until)) return null;

  return {
    installation_id: installation_id ?? null, host, pid, process_started_at: process_started_at ?? null,
    worker_id: worker_id ?? null, lease_id, lease_until,
  };
}

/** This process, as a run's owner records it. */
export interface ProcessIdentity {
  host: string;
  pid: number;
  processStartedAt: string | null;
}

export function hostName(): string {
  const name = hostname();
  return name !== '' ? name : 'unknown-host';
}

export function currentProcess(): ProcessIdentity {
  return { host: hostName(), pid: process.pid, processStartedAt: startIdentity(process.pid) };
}

function readTrimmed(path: string): string | null {
  try { return readFileSync(path, 'utf8').trim(); } catch { return null; }
}

/** Field 22 of /proc/<pid>/stat (start ticks since boot); null when the process is not visible. */
export function startTicks(pid: number): string | null {
  const stat = readTrimmed(`/proc/${pid}/stat`);
  if (stat === null) return null;
  // The command name may hold spaces and parentheses: fields follow its LAST ')'.
  const close = stat.lastIndexOf(')');
  if (close < 0) return null;
  const ticks = stat.slice(close + 1).trim().split(/ +/)[19];
  return ticks !== undefined && /^[0-9]{1,20}$/.test(ticks) ? ticks : null;
}

/** `linux:<boot_id>:pid:[<ns>]:<start ticks>` for process `pid`, as this process sees it; null off Linux. */
export function startIdentity(pid: number): string | null {
  if (process.platform !== 'linux' || pid <= 0) return null;
  const boot = readTrimmed('/proc/sys/kernel/random/boot_id');
  let namespace: string | null = null;
  try { namespace = readlinkSync('/proc/self/ns/pid'); } catch { namespace = null; }
  const ticks = startTicks(pid);
  if (boot === null || !/^[0-9a-f-]{36}$/.test(boot.toLowerCase()) || namespace === null || !/^pid:\[[0-9]+\]$/.test(namespace) || ticks === null) return null;
  return `linux:${boot.toLowerCase()}:${namespace}:${ticks}`;
}

/** Builds the owner a beginning run records. */
export class RunOwners {
  readonly #now: Clock;
  readonly #installationId: string | null;
  readonly #workerId: string | null;
  readonly #process: ProcessIdentity | null;

  constructor(options: { now?: Clock; installationId?: string | null; workerId?: string | null; process?: ProcessIdentity } = {}) {
    this.#now = options.now ?? systemSeconds;
    this.#installationId = blankToNull(options.installationId);
    this.#workerId = blankToNull(options.workerId);
    this.#process = options.process ?? null;
  }

  enabled(): boolean { return this.#installationId !== null; }

  installationId(): string | null { return this.#installationId; }

  /** When an owner's lease taken or renewed for `leaseSeconds` now ends, on this clock. */
  leaseUntil(leaseSeconds: number): number {
    return this.#now() + Math.max(1, leaseSeconds);
  }

  owner(leaseSeconds: number): RunOwner {
    const process = this.#process ?? currentProcess();
    return {
      installation_id: this.#installationId,
      host: process.host,
      pid: process.pid,
      process_started_at: process.processStartedAt,
      worker_id: this.#workerId,
      lease_id: randomBytes(16).toString('hex'),
      lease_until: this.leaseUntil(leaseSeconds),
    };
  }
}

function blankToNull(value: string | null | undefined): string | null {
  return typeof value === 'string' && value.trim() !== '' ? value : null;
}

/**
 * Whether a /proc/self/mountinfo text mounts /proc with `hidepid` set to anything
 * but `0` or `off`. The LAST proc mount on exactly `/proc` is the one a read sees.
 * No such mount, or an unreadable text, reads as hidden: what cannot be confirmed
 * visible never yields a death signal.
 */
export function hidesPids(mountinfo: string): boolean {
  let options: string | null = null;
  for (const line of mountinfo.split('\n')) {
    const split = line.indexOf(' - ');
    if (split < 0) continue;
    const before = line.slice(0, split).split(' ');
    const after = line.slice(split + 3).split(' ');
    if (before[4] === '/proc' && after[0] === 'proc' && after[2] !== undefined) options = after[2];
  }
  if (options === null) return true;
  return options.split(',').some((option) => option.startsWith('hidepid=') && !['0', 'off'].includes(option.slice(8)));
}

/** Whether this process's /proc hides other users' processes; true when that cannot be read. */
export function pidsHidden(): boolean {
  let mounts = '';
  try { mounts = readFileSync('/proc/self/mountinfo', 'utf8'); } catch { mounts = ''; }
  return hidesPids(mounts);
}

/** Is a run's owning process still there? Only ever LOOKS. `unknown` never reaps. */
export interface RunProbe {
  status(owner: RunOwner): 'alive' | 'gone' | 'unknown';
}

/**
 * The default probe: /proc on Linux, `unknown` anywhere else. The reads are
 * injectable for tests. A pid this process cannot see is a death signal ONLY
 * when /proc shows it every process: under `hidepid`, another user's live
 * worker is invisible, so its absence answers `unknown`. With an injected
 * `ticksOf` and no `hidden`, the table is taken to show everything.
 */
export class ProcRunProbe implements RunProbe {
  constructor(
    private readonly ticksOf: (pid: number) => string | null = startTicks,
    private readonly identity: () => string | null = () => startIdentity(process.pid),
    private readonly hidden?: () => boolean,
  ) {}

  status(owner: RunOwner): 'alive' | 'gone' | 'unknown' {
    const recorded = owner.process_started_at;
    const mine = this.identity();
    if (recorded === null || mine === null) return 'unknown';
    const theirs = START_IDENTITY.exec(recorded);
    const ours = START_IDENTITY.exec(mine);
    if (theirs === null || ours === null) return 'unknown';
    // Another PID namespace (another container): its pids mean nothing here.
    if (theirs[2] !== ours[2]) return 'unknown';
    // The machine has rebooted since: every process of that boot is gone.
    if (theirs[1] !== ours[1]) return 'gone';
    const ticks = this.ticksOf(owner.pid);
    if (ticks === null) {
      const hidden = this.hidden !== undefined ? this.hidden() : this.ticksOf === startTicks && pidsHidden();
      // Invisible is not gone: /proc hides other users' processes.
      if (hidden) return 'unknown';
    }
    // No such pid, or the pid now names a process that started at another time.
    return ticks === theirs[3] ? 'alive' : 'gone';
  }
}

/** Whether another host, or the worker itself, is known to be gone. Only `expired` and `gone` reap. */
export interface WorkerRegistry {
  beat(installationId: string, host: string): Promise<void>;
  verdict(owner: RunOwner): Promise<'live' | 'expired' | 'gone' | 'unknown'>;
}

/** The default registry, in the durable store: the store expires `:live` by its own clock. */
export class StoreWorkerRegistry implements WorkerRegistry {
  constructor(private readonly store: SessionStore, private readonly ttlSeconds = 90) {}

  static key(installationId: string, host: string): string {
    return `prism-harness:hosts:${createHash('sha256').update(`${installationId}\0${host}`, 'utf8').digest('hex')}`;
  }

  async beat(installationId: string, host: string): Promise<void> {
    const key = StoreWorkerRegistry.key(installationId, host);
    await this.store.put(`${key}:live`, { beat: true }, Math.max(1, this.ttlSeconds));
    if ((await this.store.get(`${key}:seen`)) === null) await this.store.put(`${key}:seen`, { seen: true });
  }

  async verdict(owner: RunOwner): Promise<'live' | 'expired' | 'gone' | 'unknown'> {
    if (owner.installation_id === null) return 'unknown';
    const key = StoreWorkerRegistry.key(owner.installation_id, owner.host);
    if ((await this.store.get(`${key}:live`)) !== null) return 'live';
    return (await this.store.get(`${key}:seen`)) !== null ? 'expired' : 'unknown';
  }
}

export interface RunIndexEntry {
  run: string;
  thread: number | null;
  agent: string | null;
}

/** The sessions with a `running` run: candidates for the reaper, never evidence. */
export const RunIndex = {
  async add(store: SessionStore, sessionKey: string, runId: string, agent: string | null): Promise<void> {
    await changeIndex(store, async (index) => {
      delete index[sessionKey];
      index[sessionKey] = { run: runId, thread: null, agent };
      const keys = Object.keys(index);
      const dropped = keys.length - RUN_INDEX_MAX;
      if (dropped > 0) {
        // Under the index lock, so no drop is ever lost to a race. Never silent:
        // the next sweep announces the count (`run.index_overflowed`).
        await store.put(RUN_INDEX_DROPPED_KEY, { count: (await RunIndex.dropped(store)) + dropped });
        for (const key of keys.slice(0, dropped)) delete index[key];
      }
      return index;
    }, (error) => {
      console.warn(RUN_INDEX_WRITE_FAILED_LOG, { session_key: sessionKey, run_id: runId, error: error instanceof Error ? error.name : 'Error' });
    });
  },

  async remove(store: SessionStore, sessionKey: string, runId: string): Promise<void> {
    await RunIndex.removeMany(store, { [sessionKey]: runId });
  },

  /** Drop each entry while it still names its run: one write for the lot. */
  async removeMany(store: SessionStore, runs: Record<string, string>): Promise<void> {
    if (Object.keys(runs).length === 0) return;
    await changeIndex(store, (index) => {
      for (const [sessionKey, runId] of Object.entries(runs)) {
        const entry = index[sessionKey];
        if (isJsonObject(entry) && entry.run === runId) delete index[sessionKey];
      }
      return index;
    });
  },

  /** How many entries the cap has dropped since they were last taken. */
  async dropped(store: SessionStore): Promise<number> {
    const count = (await store.get(RUN_INDEX_DROPPED_KEY))?.count;
    return typeof count === 'number' && Number.isSafeInteger(count) && count > 0 ? count : 0;
  },

  /** Take (read and reset) the dropped count, under the index lock. 0 when it cannot be read. */
  async takeDropped(store: SessionStore): Promise<number> {
    try {
      return await store.withLock(RUN_INDEX_KEY, async () => {
        const count = await RunIndex.dropped(store);
        if (count > 0) await store.put(RUN_INDEX_DROPPED_KEY, { count: 0 });
        return count;
      }, 10, 5);
    } catch (error) {
      console.error('prism-harness: the run index overflow count could not be read.', error instanceof Error ? error.name : 'Error');
      return 0;
    }
  },

  async all(store: SessionStore): Promise<Record<string, RunIndexEntry>> {
    const index = (await store.get(RUN_INDEX_KEY)) ?? {};
    const entries: Record<string, RunIndexEntry> = {};
    for (const [sessionKey, entry] of Object.entries(index)) {
      if (!isJsonObject(entry) || typeof entry.run !== 'string') continue;
      entries[sessionKey] = {
        run: entry.run,
        thread: typeof entry.thread === 'number' && Number.isSafeInteger(entry.thread) ? entry.thread : null,
        agent: typeof entry.agent === 'string' ? entry.agent : null,
      };
    }
    return entries;
  },
};

/**
 * Change a lease token `from` to `to` at `key`, only while it still reads
 * `from`: through the store's putIfLease when it has one (conditioned on the
 * key itself), else under `<key>-lock`, the lock the harness changes it under.
 */
async function swapToken(store: SessionStore, key: string, from: string, to: string): Promise<boolean> {
  if (store.putIfLease !== undefined) return await store.putIfLease(key, { token: to }, key, from);
  return await store.withLock(`${key}-lock`, async () => {
    const current = await store.get(key);
    if (current === null || current.token !== from) return false;
    await store.put(key, { token: to });
    return true;
  }, 10, 5);
}

async function changeIndex(store: SessionStore, change: (index: JsonObject) => JsonObject | Promise<JsonObject>, failed?: (error: unknown) => void): Promise<void> {
  try {
    await store.withLock(RUN_INDEX_KEY, async () => {
      const index = { ...((await store.get(RUN_INDEX_KEY)) ?? {}) };
      await store.put(RUN_INDEX_KEY, await change(index));
    }, 10, 5);
  } catch (error) {
    // A candidate list, never the run's own state: failing to keep it never
    // fails the run. A run missing from it is simply not reaped.
    if (failed !== undefined) failed(error);
    else console.error('prism-harness: the run index could not be updated.', error instanceof Error ? error.name : 'Error');
  }
}

export type ReapVerdict = 'reaped' | 'reapable' | 'suspect' | 'live' | 'held' | 'parked' | 'not_ours' | 'gone';

export interface ReapDecision {
  sessionKey: string;
  runId: string;
  verdict: ReapVerdict;
  reason: string | null;
}

type Decided = ['gone' | 'not_ours' | 'parked' | 'live', null] | ['dead' | 'suspect', string];

/** Rules a-e of the reference's decision, in its order. Pure but for the probe and registry. */
export async function decide(
  run: JsonObject | null, runId: string, installationId: string | null, localHost: string, now: number, skewMargin: number,
  parked: boolean, probe: RunProbe, registry: WorkerRegistry,
): Promise<Decided> {
  if (run === null || run.id !== runId || run.status !== 'running') return ['gone', null];
  const owner = runOwnerFrom(run.owner);
  if (owner === null || installationId === null || owner.installation_id === null || owner.installation_id !== installationId) return ['not_ours', null];
  if (parked) return ['parked', null];
  if (now <= owner.lease_until + Math.max(0, skewMargin)) return ['live', null];
  if (owner.host === localHost) {
    const status = probe.status(owner);
    return status === 'gone' ? ['dead', 'process_gone'] : ['suspect', status === 'alive' ? 'process_alive' : 'process_unknown'];
  }
  const verdict = await registry.verdict(owner);
  if (verdict === 'expired') return ['dead', 'host_expired'];
  if (verdict === 'gone') return ['dead', 'worker_gone'];
  return ['suspect', verdict === 'live' ? 'host_live' : 'host_unknown'];
}

export interface RunReaperOptions {
  ephemeral: SessionStore;
  durable: SessionStore;
  installationId: string | null;
  now?: Clock;
  probe?: RunProbe;
  registry?: WorkerRegistry;
  host?: string;
  skewMargin?: number;
  ttlSeconds?: number | null;
  events?: HarnessEvents;
}

/**
 * Ends `running` runs whose worker is provably dead. See the module comment
 * for the rules. The fence: the session lock taken without waiting (on the
 * ephemeral store, and on the durable one too when it is another store,
 * since an indexed session may lock there), then the cancel lock, then a
 * re-read of the run under them, then the write, then a new token in
 * `<sessionKey>:lease`, which is the lease a locked turn proves it holds.
 */
export class RunReaper {
  readonly #o: Required<Omit<RunReaperOptions, 'events' | 'ttlSeconds'>> & Pick<RunReaperOptions, 'events'> & { ttlSeconds: number | null };

  constructor(options: RunReaperOptions) {
    this.#o = {
      ...options,
      now: options.now ?? systemSeconds,
      probe: options.probe ?? new ProcRunProbe(),
      registry: options.registry ?? new StoreWorkerRegistry(options.durable),
      host: options.host ?? hostName(),
      skewMargin: options.skewMargin ?? 30,
      ttlSeconds: options.ttlSeconds ?? null,
    };
  }

  enabled(): boolean { return this.#o.installationId !== null; }

  now(): number { return this.#o.now(); }

  async heartbeat(): Promise<{ at: number } | null> {
    const beat = await this.#o.durable.get(REAPER_HEARTBEAT_KEY);
    return beat !== null && typeof beat.at === 'number' && Number.isSafeInteger(beat.at) ? { at: beat.at } : null;
  }

  /** Look at every indexed running run once. With `dryRun`, act on nothing. */
  async sweep(options: { dryRun?: boolean } = {}): Promise<ReapDecision[]> {
    if (!this.enabled()) return [];
    const dryRun = options.dryRun === true;
    const decisions: ReapDecision[] = [];
    const gone: Record<string, string> = {};
    for (const [sessionKey, entry] of Object.entries(await RunIndex.all(this.#o.durable))) {
      try {
        const decision = await this.#consider(sessionKey, entry, dryRun);
        decisions.push(decision);
        if (decision.verdict === 'gone') gone[sessionKey] = entry.run;
      } catch (error) {
        // One session's store error never stops the sweep.
        console.error('prism-harness: the run reaper could not read a session.', error instanceof Error ? error.name : 'Error');
      }
    }
    if (!dryRun) {
      // The runs that ended on their own leave the index in one write.
      await RunIndex.removeMany(this.#o.durable, gone);
      // Never silent: runs the cap dropped are never reaped, so say how many, once.
      const dropped = await RunIndex.takeDropped(this.#o.durable);
      if (dropped > 0) this.#o.events?.emit({ type: 'run.index_overflowed', sessionKey: RUN_INDEX_KEY, dropped, max: RUN_INDEX_MAX });
      await this.#o.durable.put(REAPER_HEARTBEAT_KEY, { at: this.#o.now() });
    }
    return decisions;
  }

  async #consider(sessionKey: string, entry: RunIndexEntry, dryRun: boolean): Promise<ReapDecision> {
    const runId = entry.run;
    const run = await this.#storedRun(sessionKey);
    const owner = runOwnerFrom(run?.owner);
    const parked = owner !== null && this.#o.installationId !== null && owner.installation_id === this.#o.installationId
      && run?.id === runId && run.status === 'running' && await this.#parkedOn(sessionKey, runId);
    const [verdict, reason] = await decide(run, runId, this.#o.installationId, this.#o.host, this.#o.now(), this.#o.skewMargin,
      parked, this.#o.probe, this.#o.registry);
    if (verdict === 'gone') {
      // Removed from the index by the sweep, in one write with the rest.
      return { sessionKey, runId, verdict: 'gone', reason: null };
    }
    if (verdict === 'suspect') {
      if (!dryRun) this.#emit('run.suspect', sessionKey, runId, run, entry.agent, reason);
      return { sessionKey, runId, verdict: 'suspect', reason };
    }
    if (verdict !== 'dead') return { sessionKey, runId, verdict, reason: null };
    if (owner === null) return { sessionKey, runId, verdict: 'not_ours', reason: null };
    if (dryRun) return { sessionKey, runId, verdict: 'reapable', reason };
    return await this.#reap(sessionKey, runId, owner, reason, entry.agent);
  }

  async #reap(sessionKey: string, runId: string, owner: RunOwner, reason: string, agent: string | null): Promise<ReapDecision> {
    const { ephemeral, durable } = this.#o;
    let ended: 'failed' | 'cancelled' | 'gone' = 'gone';
    let finished: JsonObject | null = null;
    let stale = false;
    let live = false;
    // Read before the locks: the lease is bumped below only while it is still
    // this one, so a reaper that stalls past its lock never takes (and then
    // ends the run of) a lease another holder took meanwhile.
    const prior = await this.#leaseToken(sessionKey);
    // The session's cancel lock, in every store it may be kept in: a session
    // takes it where it locks (the durable store for an indexed session whose
    // durable store locks better), and runs and cancels end under it.
    const underCancelLock = async (work: () => Promise<void>): Promise<void> => {
      await ephemeral.withLock(`${sessionKey}:cancel-lock`, async () => {
        if (durable !== ephemeral) await durable.withLock(`${sessionKey}:cancel-lock`, work, 10, 10);
        else await work();
      }, 10, 10);
    };
    const underLocks = async (): Promise<void> => {
      await underCancelLock(async () => {
        const state = (await ephemeral.get(`${sessionKey}:ephemeral`)) ?? {};
        const run = isJsonObject(state.run) ? state.run : null;
        const current = runOwnerFrom(run?.owner);
        if (run === null || run.id !== runId || run.status !== 'running' || current === null || current.lease_id !== owner.lease_id) return;
        const cancelled = await this.#cancelRequested(sessionKey, runId);
        const at = new Date(this.#o.now() * 1000).toISOString().replace('.000Z', '+00:00');
        const ending: JsonObject = {
          ...run,
          status: cancelled ? 'cancelled' : 'failed',
          failure: cancelled ? 'cancelled' : 'reaped',
          ...(cancelled ? { ended_as: 'reaped' } : {}),
          reaped: { reason, at },
          finished_at: at,
        };
        // The fence first: the lease's token, and every copy of it a
        // conditioned write checks, change only while the token read here
        // still holds. Taken over meanwhile: nothing is written.
        // The lease end is judged again under the lease's own lock, where a
        // renewal extends it: a renewal that landed since the run was judged
        // dead keeps it live, and nothing is written.
        const fence = await this.#bumpLease(sessionKey, prior, async () => {
          const now = (await ephemeral.get(`${sessionKey}:ephemeral`)) ?? {};
          const held = isJsonObject(now.run) ? now.run : null;
          const holder = runOwnerFrom(held?.owner);
          return held !== null && held.id === runId && held.status === 'running' && holder !== null && holder.lease_id === owner.lease_id
            && this.#o.now() > holder.lease_until + Math.max(0, this.#o.skewMargin);
        });
        if (fence === 'live') { live = true; return; }
        if (fence === null) { stale = true; return; }
        // The end, conditioned on the new token: a holder that took the lease
        // since keeps its run.
        const payload = { ...state, run: ending };
        const condition = fence.get(ephemeral);
        if (condition !== undefined && ephemeral.putIfLease !== undefined) {
          if (!(await ephemeral.putIfLease(`${sessionKey}:ephemeral`, payload, condition.key, condition.token, this.#o.ttlSeconds))) { stale = true; return; }
        } else {
          await ephemeral.put(`${sessionKey}:ephemeral`, payload, this.#o.ttlSeconds);
        }
        finished = ending;
        ended = cancelled ? 'cancelled' : 'failed';
      });
    };
    try {
      // Never waits: a lease still held is the run's (or a resume's).
      await ephemeral.withLock(sessionKey, async () => {
        if (durable !== ephemeral) await durable.withLock(sessionKey, underLocks, 30, 0);
        else await underLocks();
      }, 30, 0);
    } catch (error) {
      if (error instanceof HarnessError && error.code === 'session_locked') return { sessionKey, runId, verdict: 'held', reason };
      throw error;
    }
    // Renewed since it was judged: the run is live.
    if (live) return { sessionKey, runId, verdict: 'live', reason: null };
    // Another holder took the lease while this reap ran: it is that holder's run.
    if (stale) return { sessionKey, runId, verdict: 'held', reason };
    await RunIndex.remove(durable, sessionKey, runId);
    if (ended === 'gone' || finished === null) return { sessionKey, runId, verdict: 'gone', reason: null };
    this.#emit(ended === 'cancelled' ? 'run.cancelled' : 'run.reaped', sessionKey, runId, finished, agent, reason);
    return { sessionKey, runId, verdict: 'reaped', reason };
  }

  /**
   * Bump the run lease (R18) to a new token through the fence: each copy a
   * conditioned write checks (the `<sessionKey>:lease-mirror` in a store the
   * session does not lock in), then the record itself, each changed only
   * while it still holds the token read here. Returns where each store's
   * conditioned writes now find the new token, or null when another holder
   * took the lease meanwhile (or its record is not one this can read). A
   * session with no lease record gets one with the new token, written only
   * while there is still none, so a holder that takes it after is not ended.
   * `stillDead` is asked under the lease record's lock, where a renewal
   * extends the run's lease end, before anything is changed: 'live' when it
   * says the run is not dead after all, and nothing is written.
   */
  async #bumpLease(sessionKey: string, prior: unknown, stillDead: () => Promise<boolean>): Promise<Map<SessionStore, { key: string; token: string }> | 'live' | null> {
    const { ephemeral, durable } = this.#o;
    const leaseKey = `${sessionKey}:lease`;
    const mirrorKey = `${sessionKey}:lease-mirror`;
    const fenced = new Map<SessionStore, { key: string; token: string }>();
    const lock = await this.#leaseStore(sessionKey);
    const record = await lock.get(leaseKey);
    // Taken over since the reap began: it is the new holder's lease.
    if ((record === null ? null : record.token) !== prior) return null;
    const token = randomBytes(16).toString('hex');
    if (record === null) {
      const created = await lock.withLock(`${leaseKey}-lock`, async () => {
        if ((await lock.get(leaseKey)) !== null) return false;
        await lock.put(leaseKey, { token });
        return true;
      }, 10, 5);
      if (!created) return null;
      fenced.set(lock, { key: leaseKey, token });
      return fenced;
    }
    if (typeof record.token !== 'string') return null;
    const from = record.token;
    // Under the lease record's lock, which every write of the record and
    // every renewal takes: no renewal lands between the judgement and the
    // new token.
    return await lock.withLock(`${leaseKey}-lock`, async () => {
      const current = await lock.get(leaseKey);
      if (current === null || current.token !== from) return null;
      if (!(await stillDead())) return 'live' as const;
      for (const store of new Set([durable, ephemeral])) {
        if (store === lock || (await store.get(mirrorKey)) === null) continue;
        if (!(await swapToken(store, mirrorKey, from, token))) return null;
        fenced.set(store, { key: mirrorKey, token });
      }
      await lock.put(leaseKey, { token });
      fenced.set(lock, { key: leaseKey, token });
      return fenced;
    }, 10, 5);
  }

  /** The store the session's run lease record is kept in: the one holding it, else the ephemeral store. */
  async #leaseStore(sessionKey: string): Promise<SessionStore> {
    const { ephemeral, durable } = this.#o;
    const leaseKey = `${sessionKey}:lease`;
    return (await ephemeral.get(leaseKey)) !== null || durable === ephemeral ? ephemeral
      : (await durable.get(leaseKey)) !== null ? durable : ephemeral;
  }

  /** The run lease's token now, or null when there is no record. */
  async #leaseToken(sessionKey: string): Promise<unknown> {
    const record = await (await this.#leaseStore(sessionKey)).get(`${sessionKey}:lease`);
    return record === null ? null : record.token;
  }

  #emit(type: 'run.reaped' | 'run.suspect' | 'run.cancelled', sessionKey: string, runId: string, run: JsonObject | null, agent: string | null, reason: string): void {
    const tag = (key: string): string | null => (run !== null && typeof run[key] === 'string' ? run[key] as string : null);
    const base = { sessionKey, runId, parentRunId: tag('parent_run_id'), rootRunId: tag('root_run_id'), turnId: tag('turn_id'), ...(agent !== null ? { harnessAgent: agent } : {}) };
    this.#o.events?.emit(type === 'run.cancelled' ? { type, ...base, at: new Date(this.#o.now() * 1000).toISOString() } : { type, ...base, reason });
  }

  async #storedRun(sessionKey: string): Promise<JsonObject | null> {
    const state = await this.#o.ephemeral.get(`${sessionKey}:ephemeral`);
    return state !== null && isJsonObject(state.run) ? state.run : null;
  }

  /** Whether the session's thread is parked on an undecided approval this run asked for (the session's own reader). */
  async #parkedOn(sessionKey: string, runId: string): Promise<boolean> {
    const entries = await new Thread(this.#o.durable, `${sessionKey}:thread`).messages();
    for (const approvalId of pausedApprovalIds(entries.map((entry) => entry.message))) {
      const issued = entries.find((entry) => stepRequests(entry.message).some((request) => request.approval_id === approvalId));
      if (issued?.runId === runId) return true;
    }
    return false;
  }

  /** The G-285 cancel flag as the reference reads it: the session's own, or the run's tree. */
  async #cancelRequested(sessionKey: string, runId: string): Promise<boolean> {
    const { durable } = this.#o;
    const flags = await durable.get(`${sessionKey}:cancel`);
    if (flags !== null && isJsonObject(flags.runs) && Object.hasOwn(flags.runs, runId)) return true;
    const trees = await durable.get(`${sessionKey}:run-trees`);
    const entry = trees !== null && isJsonObject(trees.runs) ? trees.runs[runId] : undefined;
    const tree = isJsonObject(entry) ? entry.tree : undefined;
    return isJsonObject(tree) && typeof tree.session === 'string' && typeof tree.run === 'string'
      && (await durable.get(`${tree.session}:run-tree:${tree.run}:cancelled`)) !== null;
  }
}
