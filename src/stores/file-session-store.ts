import { createHash, randomUUID } from 'node:crypto';
import { mkdirSync } from 'node:fs';
import { mkdir, open, readFile, rename, rm, stat, truncate, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import type { JsonObject } from '../json.js';
import { isJsonObject } from '../json.js';
import { HarnessError } from '../errors.js';
import { withFileOwnerLock, pendingFileOwnerReleases } from './file-owner-lock.js';
import { fileLockIdentityStatus } from './file-lock-identity.js';

/**
 * JSON.parse, keeping the approval marker's number AS WRITTEN.
 *
 * `arguments_format: 1` marks an approval request whose call was stored as the
 * model sent it. JavaScript reads `1.0` as the same number, where the PHP and
 * Python harnesses read it as no marker; a request whose marker is not the
 * exact text `1` keeps that text, a string, so it is not read as the marker
 * here either. Only the requests on thread messages are touched: a key of the
 * same name inside a tool call's arguments is the model's data.
 */
function parseStored(text: string): unknown {
  // Nearly every line holds no request: parse those without a reviver. A key
  // spelled with escapes cannot hide from this, since it then holds a "\u".
  if (!text.includes('arguments_format') && !text.includes('\\u')) return JSON.parse(text);
  const written = new WeakMap<object, string>();
  const value: unknown = JSON.parse(text, function (this: unknown, key: string, parsed: unknown, context?: { source?: string }) {
    if (key === 'arguments_format' && typeof parsed === 'number' && typeof this === 'object' && this !== null && typeof context?.source === 'string') {
      written.set(this, context.source);
    }

    return parsed;
  } as (this: unknown, key: string, value: unknown) => unknown);

  const requests = (message: unknown): void => {
    if (!isJsonObject(message) || !Array.isArray(message.tool_approval_requests)) return;
    for (const request of message.tool_approval_requests) {
      if (!isJsonObject(request)) continue;
      const source = written.get(request);
      if (source !== undefined && source !== String(request.arguments_format)) request.arguments_format = source;
    }
  };
  const entry = (candidate: unknown): void => {
    if (isJsonObject(candidate)) requests(candidate.message);
  };

  if (isJsonObject(value)) {
    entry(value);
    if (Array.isArray(value.messages)) value.messages.forEach(entry);
  }

  return value;
}
import type { FileLockIdentityStatus } from './file-lock-identity.js';
import type { PendingFileLockRelease } from './file-owner-lock.js';
import type { AppendLogStore, Durability, SessionStore } from './session-store.js';
import { matchesLog, readLogIndex, saveLogIndex, scanLog } from './file-session-log.js';
import type { LogIndex } from './file-session-log.js';

/**
 * State on disk, as one JSON file per key. DURABLE, and it says so.
 *
 * The default durable driver for a port with no database and no dependencies.
 * A real deployment points the durable slot at a database instead; this exists
 * so the package WORKS ON INSTALL rather than requiring infrastructure before
 * the first session can be opened — the same reason the PHP reference defaults
 * both slots to `database`.
 *
 * ## Two properties that matter more than speed
 *
 * **Writes are atomic.** A payload is written to a temporary file and renamed
 * over the target, because `rename` is atomic on both POSIX and Windows. A
 * partial write here is a corrupted thread, and a process killed mid-write is
 * ordinary rather than exotic.
 *
 * **The lock is cross-process.** Decision 0022 uses an atomically published
 * owner directory. TTL never proves death. Local filesystems on one host only;
 * SMB/NFS are unsupported. Stop all old workers before upgrading and inspect
 * legacy timestamp lockfiles explicitly. Use a database or Redis across hosts.
 */
export class FileSessionStore implements SessionStore, AppendLogStore {
  readonly #directory: string;

  /**
   * Disposable counts bound to the actual file's size, times and identity.
   * A new instance can reuse the small sidecar; a mismatch streams a recount.
   */
  readonly #logs = new Map<string, LogIndex>();

  constructor(directory: string) {
    this.#directory = directory;
    mkdirSync(directory, { recursive: true });
  }

  durability(): Durability {
    return 'durable';
  }

  /** Local filesystem on one host; SMB/NFS sharing is unsupported. */
  sharingScope(): 'host' { return 'host'; }
  lockScope(): 'host' | 'process' | 'distributed' | 'unsupported' { return 'host'; }

  /** Process discovery snapshot; this observer never starts metadata discovery. */
  identityStatus(): FileLockIdentityStatus { return fileLockIdentityStatus(); }

  async get(key: string): Promise<JsonObject | null> {
    let raw: string;

    try {
      // Node's whole-file helper closes its own handle on both outcomes before
      // resolving; JSON decoding and expiry housekeeping happen after it closes.
      raw = await readFile(this.#pathFor(key), 'utf8');
    } catch (error) {
      if (isMissing(error)) return null;
      throw error;
    }

    let document: unknown;

    try {
      document = parseStored(raw);
    } catch (error) {
      throw HarnessError.unmappableContent('the stored payload is not valid JSON', {
        cause: error,
      });
    }

    if (!isJsonObject(document)) {
      throw HarnessError.unmappableContent('the stored payload is not an object');
    }

    const expiresAt = document.expires_at;

    if (typeof expiresAt === 'number' && expiresAt <= Date.now()) {
      await this.forget(key);

      return null;
    }

    if (isJsonObject(document.payload)) return document.payload;
    // A session's mode decides who is asked about a call: such an entry is not the same as none.
    if (key.endsWith(':mode')) throw HarnessError.unmappableContent('the stored payload is not an object');

    return null;
  }

  async put(key: string, payload: JsonObject, ttlSeconds: number | null = null): Promise<void> {
    const target = this.#pathFor(key);
    // Unique per write: two writes of one key in the same millisecond would
    // otherwise share a temporary file, and the second rename finds it gone.
    const temporary = `${target}.${process.pid}.${randomUUID()}.tmp`;
    const document = JSON.stringify({
      key,
      payload,
      expires_at: ttlSeconds === null ? null : Date.now() + ttlSeconds * 1000,
    });

    await mkdir(this.#directory, { recursive: true });
    await writeFile(temporary, document, 'utf8');

    try {
      // Atomic on both POSIX and Windows. A reader either sees the whole old
      // payload or the whole new one, never half of either.
      await replaceStateFile(temporary, target);
    } catch (error) {
      await rm(temporary, { force: true });
      throw error;
    }
  }

  async forget(key: string): Promise<void> {
    await rm(this.#pathFor(key), { force: true });
    await rm(this.#logPathFor(key), { force: true });
    await rm(this.#logPathFor(key) + '.index.json', { force: true }).catch(() => undefined);
    this.#logs.delete(key);
  }

  /**
   * One JSON document per line, appended through a single write and then
   * synced, so a message that `record()` returned is on disk. Before writing,
   * a TORN tail (a previous write cut off by a crash) is truncated back to the
   * last complete line; appending after it would glue the new line onto the
   * fragment and corrupt both.
   */
  async appendLog(key: string, entries: readonly JsonObject[]): Promise<void> {
    const path = this.#logPathFor(key);
    await mkdir(this.#directory, { recursive: true });
    const before = await this.#repairTail(path);
    const beforeStat = await stat(path).catch((error: unknown) => {
      if (isMissing(error)) return null;
      throw error;
    });
    const data = Buffer.from(entries.map((entry) => `${JSON.stringify(entry)}\n`).join(''));
    const handle = await open(path, 'a');

    try {
      // One write can take only a part, on a full disk for instance: the rest follows, or the error reaches the caller.
      for (let at = 0; at < data.length;) {
        const { bytesWritten } = await handle.write(data, at);
        if (bytesWritten === 0) throw new Error('The thread log could not be written completely.');
        at += bytesWritten;
      }
      await handle.sync();
    } finally {
      await handle.close();
    }

    const known = this.#logs.get(key);
    const previousCount = before === 0 ? 0
      : known !== undefined && beforeStat !== null && matchesLog(known, beforeStat) ? known.count : null;
    if (previousCount !== null) {
      const after = await stat(path);
      if (after.size === before + data.length) {
        await this.#rememberLog(key, { size: after.size, mtimeMs: after.mtimeMs, ctimeMs: after.ctimeMs,
          ino: after.ino, dev: after.dev, count: previousCount + entries.length });
      } else this.#logs.delete(key);
    } else {
      this.#logs.delete(key);
    }
  }

  async readLog(key: string): Promise<JsonObject[] | null> {
    const entries: JsonObject[] = [];
    let index: LogIndex;
    try {
      index = await scanLog(this.#logPathFor(key), (line, number) => {
        let entry: unknown;
        try {
          entry = parseStored(line);
        } catch (error) {
          throw HarnessError.unmappableContent(`line ${number} of the thread log is not valid JSON`, { cause: error });
        }
        if (!isJsonObject(entry)) {
          throw HarnessError.unmappableContent(`line ${number} of the thread log is not an object`);
        }
        entries.push(entry);
      });
    } catch (error) {
      if (isMissing(error)) return null;
      throw error;
    }

    await this.#rememberLog(key, index);
    return entries;
  }

  async logLength(key: string): Promise<number | null> {
    let current;

    try {
      current = await stat(this.#logPathFor(key));
    } catch (error) {
      if (isMissing(error)) return null;
      throw error;
    }

    const known = this.#logs.get(key);
    if (known !== undefined && matchesLog(known, current)) return known.count;
    const disk = await readLogIndex(this.#logPathFor(key), current);
    if (disk !== null) {
      this.#logs.set(key, disk);
      return disk.count;
    }
    try {
      const index = await scanLog(this.#logPathFor(key));
      await this.#rememberLog(key, index);
      return index.count;
    } catch (error) {
      if (isMissing(error)) return null;
      throw error;
    }
  }

  async clearLog(key: string): Promise<void> {
    await mkdir(this.#directory, { recursive: true });
    await writeFile(this.#logPathFor(key), '', 'utf8');
    const current = await stat(this.#logPathFor(key));
    await this.#rememberLog(key, { size: current.size, mtimeMs: current.mtimeMs,
      ctimeMs: current.ctimeMs, ino: current.ino, dev: current.dev, count: 0 });
  }

  async #rememberLog(key: string, index: LogIndex): Promise<void> {
    if (index.size < 0) { this.#logs.delete(key); return; }
    this.#logs.set(key, index);
    await saveLogIndex(this.#logPathFor(key), index);
  }

  /** Cut a torn tail back to the last newline. Returns the file's size afterwards. */
  async #repairTail(path: string): Promise<number> {
    let size: number;

    try {
      size = (await stat(path)).size;
    } catch (error) {
      if (isMissing(error)) return 0;
      throw error;
    }

    if (size === 0) return 0;

    const handle = await open(path, 'r');

    try {
      const last = Buffer.alloc(1);
      await handle.read(last, 0, 1, size - 1);
      if (last[0] === 0x0a) return size;

      // Walk back a chunk at a time: one message can be larger than any chunk.
      const chunk = Buffer.alloc(64 * 1024);
      let end = size;

      while (end > 0) {
        const start = Math.max(0, end - chunk.length);
        const { bytesRead } = await handle.read(chunk, 0, end - start, start);
        const newline = chunk.subarray(0, bytesRead).lastIndexOf(0x0a);

        if (newline !== -1) {
          await handle.close();
          await truncate(path, start + newline + 1);

          return start + newline + 1;
        }

        end = start;
      }

      await handle.close();
      await truncate(path, 0);

      return 0;
    } finally {
      await handle.close().catch(() => undefined);
    }
  }

  /**
   * G-472 W2b: the lease check and the put under `<leaseKey>-lock`, the lock
   * the harness holds to change that lease record, so the token cannot change
   * between them. Nothing is written when it is not the run's.
   */
  async putIfLease(key: string, payload: JsonObject, leaseKey: string, token: string, ttlSeconds: number | null = null): Promise<boolean> {
    return this.#ifLease(leaseKey, token, () => this.put(key, payload, ttlSeconds));
  }

  /** G-472 W2b: appendLog() under the same lease check as putIfLease. */
  async appendLogIfLease(key: string, entries: readonly JsonObject[], leaseKey: string, token: string): Promise<boolean> {
    return this.#ifLease(leaseKey, token, () => this.appendLog(key, entries));
  }

  async #ifLease(leaseKey: string, token: string, write: () => Promise<void>): Promise<boolean> {
    return this.withLock(`${leaseKey}-lock`, async () => {
      const stored = await this.get(leaseKey);
      if (stored === null || stored.token !== token) return false;
      await write();
      return true;
    }, 10, 5);
  }

  async withLock<T>(
    key: string,
    callback: () => T | Promise<T>,
    ttlSeconds = 10,
    waitSeconds = 5,
  ): Promise<T> {
    return withFileOwnerLock(this.#pathFor(key) + '.lock', key, callback, ttlSeconds, waitSeconds);
  }

  /** Pending release diagnostics for this directory; length is the pending count. */
  pendingReleases(): readonly PendingFileLockRelease[] {
    return pendingFileOwnerReleases(this.#directory);
  }

  /**
   * One file per key, named by a digest.
   *
   * A session key contains colons, which are legal on POSIX and not on Windows,
   * and it is long enough to run into path ceilings once a scope is appended.
   * The digest sidesteps both, and the key itself is stored INSIDE the file so
   * the mapping stays inspectable.
   */
  #pathFor(key: string): string {
    return join(this.#directory, `${digestOf(key)}.json`);
  }

  /** The key's append-only log, beside its payload: same digest, `.jsonl`. */
  #logPathFor(key: string): string {
    return join(this.#directory, `${digestOf(key)}.jsonl`);
  }
}

/** A key's file name. Colons are illegal on Windows and keys run long, so it is digested. */
function digestOf(key: string): string {
  return createHash('sha256').update(key).digest('hex').slice(0, 32);
}

function isMissing(error: unknown): boolean {
  return typeof error === 'object' && error !== null && (error as { code?: string }).code === 'ENOENT';
}

/** An open Windows target can block replacement even with delete sharing. */
/** The clock a state-file replace retries by: injectable so its deadline is tested without wall-clock time. @internal */
export type ReplaceClock = { now: () => number; wait: (ms: number) => Promise<unknown> };

const REAL_CLOCK: ReplaceClock = { now: () => performance.now(), wait: (ms) => delay(ms) };

/** The window a Windows replace is retried for, on a sharing violation. @internal */
export const REPLACE_WINDOW_MS = 750;

/** @internal Exported for its deadline test only. */
export async function replaceStateFile(temporary: string, target: string, clock: ReplaceClock = REAL_CLOCK): Promise<void> {
  try {
    await rename(temporary, target);
    return;
  } catch (original) {
    if (process.platform !== 'win32' || !isReplacePermissionError(original)) throw original;
    const deadline = clock.now() + REPLACE_WINDOW_MS;
    while (true) {
      const remaining = deadline - clock.now();
      if (remaining <= 0) throw original;
      // This timer stays referenced: an awaited write must keep the process alive.
      await clock.wait(Math.min(10, remaining));
      if (clock.now() >= deadline) throw original;
      try {
        await rename(temporary, target);
        return;
      } catch (error) {
        if (!isReplacePermissionError(error)) throw error;
      }
    }
  }
}

function isReplacePermissionError(error: unknown): boolean {
  const code = typeof error === 'object' && error !== null ? (error as { code?: string }).code : undefined;
  return code === 'EPERM' || code === 'EACCES';
}
