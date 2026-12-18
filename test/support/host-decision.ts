import type { Session } from '../../src/index.js';
import { toolResultRow } from '../../src/thread-rows.js';

/**
 * A host's decision recorded from INSIDE a turn on the same session (a tool
 * hook, a store hook): the decision row (a tool_result row carrying only
 * tool_approval_responses), written to the thread directly.
 *
 * The PHP reference's decision writer (Session::recordDecisions, reached from
 * approve() and decide()) appends that same row through the session's thread
 * without taking the session lock, so it can land while a turn runs. It is
 * not the same write in every respect: the reference first refuses a decision
 * that is not pending (approval_not_pending), emits ToolApproved/ToolDenied,
 * and records the row under the session's current run id. This helper does
 * none of that; it records the row with no run id, as a host's own row.
 *
 * The decision path here (recordApproval, recordDecisions, decide) takes the
 * session lock, and every turn that brings a new message holds that lock for
 * its whole turn, so a decision through it from inside the turn is refused
 * session_locked after lock_wait, and one from outside lands only after the
 * turn. These tests are about what the TURN does with a decision that is
 * already in the thread when it looks, so they write the row themselves.
 */
export async function hostDecides(session: Session, approvalId: string, approved: boolean, reason: string | null = null): Promise<void> {
  await session.thread().record([toolResultRow([], [{ approval_id: approvalId, approved, reason }])]);
}
