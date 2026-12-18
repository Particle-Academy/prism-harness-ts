import { createHash, randomBytes, timingSafeEqual } from 'node:crypto';
import type { JsonObject, JsonValue } from './json.js';
import { isJsonObject } from './json.js';
import { INTERRUPTED_RESULT } from './thread-rows.js';

/**
 * G-391.6 A: a tool that outlasts its turn.
 *
 * A tool returns `pendingTool({ start, deadlineSeconds, handle })` instead of
 * a result. The harness records the call durably (only a HASH of its
 * capability), THEN calls `start(capability)` exactly once: that is where the
 * tool starts its outside job and hands it the capability. The run waits
 * (`awaiting_tool`) and the session takes no new turn until the job reports
 * back through `session.completeTool(capability, output)` or the deadline
 * passes.
 *
 * The capability is the ONLY thing that can complete the call: 256 random
 * bits, returned once (as `start`'s argument), stored as its sha256 and
 * compared in constant time. It is never written to an event, a log, the
 * thread, the store, an error or the tool result.
 */

/** What a pending call's tool_result step reads while its job runs. */
export const PENDING_TEXT = 'Pending: this tool is still running; its result will follow when it completes.';
export const NOT_HERE = 'Not run: this tool can go pending only inside a harness model step.';
export const BAD_DEADLINE = "Not run: a pending tool's deadline must be between 1 and 86400 seconds.";
export const BAD_HANDLE = "Not run: a pending tool's handle is malformed.";
/** A start that threw (F4): it may have dispatched before it threw, so it may have run. */
export const NOT_STARTED = INTERRUPTED_RESULT;
export const EXPIRED_TEXT = 'Error: the tool did not complete before its deadline.';
/**
 * A pending call's result when its run was cancelled while it waited (F3):
 * the standard interrupted text. Every held call has STARTED, so it may have
 * run; it never reads "Not run".
 */
export const CANCELLED_TEXT = INTERRUPTED_RESULT;
/** A call a cancel reached before its tool ran: it never starts (READY R2). */
export const CANCEL_REFUSED = 'Not run: the run was cancelled.';

/**
 * Who settled a call when no actor was named (G-391.6 A): a completion
 * without one, a cancel, or an expiry a request found. It names nobody.
 */
export const HOST_ACTOR = 'host';

export const MIN_PENDING_DEADLINE = 1;
export const MAX_PENDING_DEADLINE = 86400;
export const DEFAULT_PENDING_DEADLINE = 3600;

const HANDLE = /^[A-Za-z0-9._:/@+-]{1,128}$/;
const CAPABILITY = /^phc_[0-9a-f]{64}$/;

/** What `session.completeTool()` did. `unknown` covers malformed, forged, guessed and another session's alike. */
export type CompleteOutcome = 'ok' | 'unknown' | 'expired' | 'already_done';

/** A pending call as a host may read it: never a hash, never a capability. */
export interface PendingToolView {
  toolCallId: string | null;
  toolName: string;
  deadlineAt: number;
  handle: string | null;
  status: 'starting' | 'pending' | 'done' | 'expired' | 'cancelled';
}

/** A call a run is waiting on, as `AgentResponse.awaitingTool` lists it. */
export interface AwaitingTool {
  toolCallId: string;
  toolName: string;
  deadlineAt: number;
  handle: string | null;
}

/** The value a tool returns to go pending. Build it with `pendingTool()`. */
export class PendingTool {
  readonly #start: (capability: string) => unknown;
  readonly deadlineSeconds: unknown;
  readonly handle: unknown;

  /** @internal Use `pendingTool()`. */
  constructor(start: (capability: string) => unknown, deadlineSeconds: unknown, handle: unknown) {
    if (typeof start !== 'function') throw new TypeError('A pending tool needs a start(capability) function.');
    this.#start = start;
    this.deadlineSeconds = deadlineSeconds;
    this.handle = handle;
    Object.freeze(this);
  }

  /** @internal Called by the harness, once, after the pending record is durable. */
  async startWith(capability: string): Promise<void> {
    await this.#start(capability);
  }
}

/**
 * Go pending: the tool's job runs outside the turn, up to `deadlineSeconds`
 * (whole seconds, 1..86400, default 3600), and reports back with the
 * capability `start` is handed. `handle` (optional, 1-128 of
 * `[A-Za-z0-9._:/@+-]`) is the host's own label for the job, shown back in
 * `pendingTools()`.
 *
 * Allowed only for a call the runtime runs inside a model step of a run;
 * anywhere else the call is refused and `start` is never called. A tool must
 * start nothing before `start` is called.
 */
export function pendingTool(options: { start: (capability: string) => unknown; deadlineSeconds?: number; handle?: string | null }): PendingTool {
  return new PendingTool(options.start, options.deadlineSeconds ?? DEFAULT_PENDING_DEADLINE, options.handle ?? null);
}

/** The refusal for a malformed deadline or handle, or null when both are well formed. */
export function pendingRefusal(pending: PendingTool): string | null {
  const deadline = pending.deadlineSeconds;
  if (typeof deadline !== 'number' || !Number.isSafeInteger(deadline) || deadline < MIN_PENDING_DEADLINE || deadline > MAX_PENDING_DEADLINE) return BAD_DEADLINE;
  const handle = pending.handle;
  if (handle !== null && (typeof handle !== 'string' || !HANDLE.test(handle))) return BAD_HANDLE;

  return null;
}

/** A fresh capability and the call's nonce. The capability leaves only as `start`'s argument. */
export function issueCapability(): { capability: string; nonce: string } {
  return { capability: `phc_${randomBytes(32).toString('hex')}`, nonce: randomBytes(16).toString('hex') };
}

export function capabilityHash(capability: string): string {
  return createHash('sha256').update(capability, 'utf8').digest('hex');
}

/** Whether `capability` is shaped like one this package issues; anything else is `unknown` before any read. */
export function wellFormedCapability(capability: unknown): capability is string {
  return typeof capability === 'string' && CAPABILITY.test(capability);
}

/** The stored calls of a record. */
export function recordCalls(record: JsonObject | null): JsonObject[] {
  return record !== null && Array.isArray(record.calls) ? record.calls.filter(isJsonObject) : [];
}

/**
 * The index of the call `capability` completes, compared in constant time
 * against every stored hash; null when none matches.
 */
export function callFor(record: JsonObject | null, capability: string): number | null {
  const hash = Buffer.from(capabilityHash(capability), 'hex');
  let found: number | null = null;
  for (const [index, call] of recordCalls(record).entries()) {
    const stored = typeof call.hash === 'string' && /^[0-9a-f]{64}$/.test(call.hash) ? Buffer.from(call.hash, 'hex') : Buffer.alloc(32);
    if (timingSafeEqual(stored, hash) && found === null) found = index;
  }

  return found;
}

export function settled(call: JsonObject): boolean {
  return call.status === 'done' || call.status === 'expired' || call.status === 'cancelled';
}

export function deadlineOf(call: JsonObject): number {
  return typeof call.deadline_at === 'number' && Number.isSafeInteger(call.deadline_at) ? call.deadline_at : 0;
}

/** The view a host may read. */
export function pendingView(record: JsonObject | null): PendingToolView[] {
  // A cancelled run's record (hashes only) lists nothing (READY R2).
  if (record !== null && record.cancelled === true) return [];

  return recordCalls(record).map((call) => ({
    toolCallId: typeof call.tool_call_id === 'string' ? call.tool_call_id : null,
    toolName: typeof call.tool_name === 'string' ? call.tool_name : '',
    deadlineAt: deadlineOf(call),
    handle: typeof call.handle === 'string' ? call.handle : null,
    status: call.status === 'starting' || call.status === 'done' || call.status === 'expired' || call.status === 'cancelled' ? call.status : 'pending',
  }));
}

/** A completion's output as the result text the model reads (as a tool's own return value is). */
export function outputText(output: unknown): string {
  if (typeof output === 'string') return output;
  try {
    return JSON.stringify((output ?? null) as JsonValue) ?? 'null';
  } catch {
    return 'null';
  }
}
