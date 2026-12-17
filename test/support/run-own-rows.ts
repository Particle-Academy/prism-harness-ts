import type { Session } from '../../src/index.js';
import { fenceRun, recordingInRun } from '../../src/thread.js';
import { PARK_MARK_KEY, offerDigest } from '../../src/thread-rows.js';

/**
 * Record rows AS THE RUNTIME DOES for `runId` (recordingInRun), from a test's
 * setup: since G-472 F1 a run's own row is written only under the fence
 * registered for that run and the lease token THIS Session object took for
 * it, so the setup takes the run's lease on `session`, fences it, records,
 * and releases it, as a turn does around its own writes.
 */
export async function recordingInRunLeased<T>(session: Session, runId: string, record: () => Promise<T>): Promise<T> {
  const token = await session.takeRunLease(runId, 3600, Math.floor(Date.now() / 1000), false);
  const unfence = fenceRun(runId, async () => {}, session.runLeaseCondition(token));
  try {
    const result = await recordingInRun(runId, record);
    // As the runtime does after its own park: the parking run's record keeps
    // the step's mark (written only while that run is the live run).
    const parked = (await session.thread().messages()).filter((entry) => entry.runId === runId && typeof entry.message[PARK_MARK_KEY] === 'string').at(-1);
    if (parked !== undefined) await session.rememberParkMark(runId, parked.message[PARK_MARK_KEY] as string, offerDigest(parked.message));
    return result;
  } finally {
    unfence();
    await session.releaseRunLease(runId, token);
  }
}
