import { HarnessError } from './errors.js';
import type { JsonObject } from './json.js';
import type { Session } from './session.js';
import type { SessionStore } from './stores/session-store.js';
import { warnUnconditioned } from './thread.js';

/**
 * The lease a run's own write is fenced by: the session whose run lease is
 * asserted and the token that run took. For a child start the parent run's
 * session writes it, so the fence names the PARENT's lease.
 *
 * @internal
 */
export interface RunWriteFence {
  session: Session;
  token: string;
  /** The run whose lease entry must be unexpired. */
  runId: string;
  /** The clock that lease was written with. */
  clock: () => number;
  /**
   * The lease this one is nested under: for a subagent child's run, the
   * fence of the run that started it (which carries its own parent, up to
   * the root). Null or absent for a root run.
   */
  parent?: RunWriteFence | null;
}

/**
 * Run `work` while every lease ABOVE `fence` is held: each ancestor's lease
 * lock is taken, root first and down to the run's parent, and inside it that
 * ancestor's entry is checked (its token, unexpired on its clock). A lease is
 * only ever taken, renewed or retaken under that same lock, so no ancestor
 * can change hands between the check and the write `work` makes. A refused
 * ancestor throws session_lock_lost and `work` never runs.
 *
 * The run's own lease is not locked here: its write's conditioned store call
 * checks it in the same step as the write.
 *
 * @internal
 */
export async function underAncestors<T>(fence: RunWriteFence, work: () => Promise<T>): Promise<T> {
  const chain: RunWriteFence[] = [];
  for (let above = fence.parent ?? null; above !== null; above = above.parent ?? null) chain.unshift(above);
  const hold = (index: number): Promise<T> => {
    if (index === chain.length) return work();
    const ancestor = chain[index]!;
    return ancestor.session.holdingRunLease(ancestor.token, ancestor.runId, ancestor.clock, () => hold(index + 1));
  };
  return hold(0);
}

/**
 * Write `key` in `store` as a run's own write, while `fence` still holds its
 * lease; null writes unfenced (a host's write, or a run with no lease). The
 * caller holds `key`'s own lock when the write is a read-modify-write.
 *
 * - A payload goes through the store's putIfLease against the condition key
 *   the fence session keeps in that store (the lease record, or its mirror),
 *   one atomic step.
 * - 'forget' takes `<conditionKey>-lock`, the lock the harness holds to change
 *   that record or mirror, finds the token there and forgets the key under it:
 *   the same atomicity as the built-in putIfLease, with no new store method.
 *   The order is always the key's lock, then the condition's lock; nothing
 *   holding a condition lock waits for a key lock, so the two cannot deadlock.
 * - A store where the fence session keeps neither, or one with no putIfLease
 *   for a payload, is told once (warnUnconditioned), and its ordinary write is
 *   made under the run's own lease lock with the lease found held there
 *   (holdingRunLease): no take, renewal or retake of the lease can land
 *   between the check and the write. The order is still the key's lock, then
 *   every ancestor's lease lock, then the run's own; no new store method.
 *
 * Every fenced write first asserts, on the clock the lease was written with,
 * that the run's own entry is unexpired: a lapsed lease is refused even when
 * no other worker took it. The conditioned write then catches a takeover
 * atomically, through the token.
 *
 * A refused write writes NOTHING and throws session_lock_lost.
 *
 * @internal
 */
export async function writeAsRun(store: SessionStore, key: string, write: JsonObject | 'forget', fence: RunWriteFence | null, ttlSeconds: number | null = null): Promise<void> {
  if (fence === null) {
    if (write === 'forget') await store.forget(key);
    else await store.put(key, write, ttlSeconds);
    return;
  }
  const condition = fence.session.leaseConditionIn(store);
  await underAncestors(fence, async () => {
    // Judged once every lease above it is held, immediately before the
    // conditioned write: a lease that lapsed while the write waited for an
    // ancestor's lock is refused.
    if (!(await fence.session.holdsRunLease(fence.token, fence.runId, fence.clock()))) throw HarnessError.sessionLockLost();
    if (condition !== null && write === 'forget') {
      const forgotten = await store.withLock(`${condition}-lock`, async () => {
        if ((await store.get(condition))?.token !== fence.token) return false;
        await store.forget(key);
        return true;
      }, 10, 5);
      if (!forgotten) throw HarnessError.sessionLockLost();
      return;
    }
    if (condition !== null && write !== 'forget' && store.putIfLease !== undefined) {
      if (!(await store.putIfLease(key, write, condition, fence.token, ttlSeconds))) throw HarnessError.sessionLockLost();
      return;
    }
    warnUnconditioned(store);
    await fence.session.holdingRunLease(fence.token, fence.runId, fence.clock, async () => {
      if (write === 'forget') await store.forget(key);
      else await store.put(key, write, ttlSeconds);
    });
  });
}
