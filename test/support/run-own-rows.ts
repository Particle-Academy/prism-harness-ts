import { randomBytes } from 'node:crypto';
import type { JsonObject, Session } from '../../src/index.js';
import { fenceRun, recordingInRun } from '../../src/thread.js';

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
    await session.rememberParkMark(runId);
    return result;
  } finally {
    unfence();
    await session.releaseRunLease(runId, token);
  }
}

/**
 * Record `messages` as the RUNTIME's own park of a fresh run (the run begun,
 * its rows written under its lease with the offer `offered`, its parking row
 * carrying that offer as the runtime stores it, and the run stopped awaiting
 * approval), for a test whose step must have an offer record the harness can
 * verify. A host's own step (`session.thread().record()`) has none, and can
 * only be denied.
 */
export async function parkAsRuntime(session: Session, messages: readonly JsonObject[], offered: readonly string[], runId = `run_${randomBytes(12).toString('hex')}`): Promise<string> {
  await session.beginRun(runId, 'parked', 'synthetic', 'offline', 'none', 0);
  const rows = messages.map((message) => (message.type === 'assistant' && Array.isArray(message.tool_approval_requests) && message.tool_approval_requests.length > 0
    ? { ...message, harness_tool_names: [...offered] } : message));
  await recordingInRunLeased(session, runId, () => session.thread().record(rows, runId, { offered: [...offered] }));
  await session.completeRun(runId, 'awaiting_approval');
  return runId;
}
