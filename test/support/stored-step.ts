import type { JsonObject, LlmToolCall, Session } from '../../src/index.js';
import { HARNESS_RECORDING } from '../../src/thread.js';
import { answeringStep, ARGUMENTS_AS_SENT, assistantRow, toolResultEntry, toolResultRow } from '../../src/thread-rows.js';

/**
 * A waiting step as version 0.11.3 stored it, with its questions. A reply with
 * two calls under one id is refused now, so a step like that is only in a
 * thread stored before. `results` holds what the calls that needed nobody gave,
 * by tool name; every other call is asked about.
 */
export async function storedStep(session: Session, calls: readonly LlmToolCall[], tools: string[], results: Record<string, string> = {}): Promise<{ pendingApprovals: { id: string }[] }> {
  const asked = calls.filter((call) => !(call.name in results));
  const requests = asked.map((call, at) => ({ approval_id: `apr_stored_${at + 1}`, tool_call_id: call.id, arguments_format: ARGUMENTS_AS_SENT }) as const);
  const row = { ...assistantRow('', calls, {}, requests), harness_tool_names: tools } as unknown as JsonObject;
  await session.thread().record([{ type: 'user', content: 'go' }], 'an earlier run', HARNESS_RECORDING);
  const [step] = await session.thread().record([row], 'an earlier run', HARNESS_RECORDING);
  const answered = calls.filter((call) => call.name in results).map((call) => toolResultEntry(call, results[call.name]!));
  if (answered.length > 0) await session.thread().record([answeringStep(toolResultRow(answered), step!.position)], 'an earlier run', HARNESS_RECORDING);
  return { pendingApprovals: requests.map((request) => ({ id: request.approval_id })) };
}
