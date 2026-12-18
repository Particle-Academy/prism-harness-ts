import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordDecisions,
  type AgentResponse,
  type ApprovalDecision,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type LlmToolCall,
  type RunStep,
  type Session,
} from '../src/index.js';
import { ARGUMENTS_AS_SENT, assistantRow } from '../src/thread-rows.js';

// An approval runs its own call, and only that call, exactly once. Entered
// where a host enters: send(), the decision writers, streamDecision(). The
// tool handlers count every invocation. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

const NO_RESPONSE = 'No approval response provided';

type Writer = 'recordDecisions' | 'decide' | 'streamDecision';
const WRITERS: Writer[] = ['recordDecisions', 'decide', 'streamDecision'];

interface Rig {
  session: Session;
  agent: AgentRuntime;
  /** Every tool invocation, as `tool:n`. */
  ran: string[];
  /** Requests a provider actually received. */
  delivered: LlmRequest[];
  /** Requests refused before they were sent. */
  refusedRequests: number;
  /** While true, every model request is refused before it is sent. */
  refusing: boolean;
}

function rig(first: LlmToolCall[]): Rig {
  const r: Rig = { session: undefined as unknown as Session, agent: undefined as unknown as AgentRuntime, ran: [], delivered: [], refusedRequests: 0, refusing: false };
  const counting = (name: string) => (args: JsonObject): string => { r.ran.push(`${name}:${String(args.n)}`); return `${name} ran ${String(args.n)}`; };
  r.agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'guarded', modes: { guarded: { system_prompt: 'Careful.', tools: ['echo', 'other'], max_steps: 8, requires_approval: ['echo', 'other'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: counting('echo') }).register({ name: 'other', handle: counting('other') }),
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      // A request-level refusal: the request is rejected before anything
      // reaches a provider, as a client's own pre-send check does.
      if (r.refusing) {
        r.refusedRequests += 1;
        throw new Error('Request refused before it was sent (scripted).');
      }
      r.delivered.push(request);
      return r.delivered.length === 1
        ? { text: '', finishReason: 'tool_calls', toolCalls: first }
        : { text: 'done', finishReason: 'stop' };
    },
  });
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemory() },
    stores: { ephemeral: 'memory', durable: 'durable' },
    runtime: r.agent,
  });
  r.session = harness.for({ type: 'User', id: 1 }).session('own-call-once');
  return r;
}

async function drain(stream: AsyncGenerator<RunStep, AgentResponse, undefined>): Promise<AgentResponse> {
  for (;;) {
    const next = await stream.next();
    if (next.done === true) return next.value;
  }
}

/** Record decisions through one writer; streamDecision also continues the run. */
async function write(r: Rig, how: Writer, decisions: ApprovalDecision[]): Promise<void> {
  if (how === 'streamDecision') {
    await drain(r.agent.streamDecision(r.session, decisions));
    return;
  }
  if (how === 'recordDecisions') await recordDecisions(r.session, decisions);
  else for (const d of decisions) await r.agent.decide(r.session, d.approvalId, d.approved, d.reason ?? null);
}

const code = (error: unknown): unknown => (error as { code?: unknown }).code ?? (error as Error).message;

/** Every recorded result for the call carrying `n` under tool `name`. */
async function outcomes(session: Session, name: string, n: number): Promise<string[]> {
  return (await session.thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'tool_result')
    .flatMap((row) => row.tool_results as JsonObject[])
    .filter((entry) => entry.tool_name === name && (entry.args as JsonObject).n === n)
    .map((entry) => String(entry.result));
}

/** Every tool result one request carried, as `id:result`. */
function resultsIn(request: LlmRequest): string[] {
  return (request.messages as JsonObject[]).filter((row) => row.type === 'tool_result')
    .flatMap((row) => row.tool_results as JsonObject[])
    .map((entry) => `${String(entry.tool_call_id)}:${String(entry.result)}`);
}

describe('an approved call runs once, even when the follow-up request is refused', () => {
  for (const how of WRITERS) {
    it(`(${how}) the refused follow-up sends nothing, and no retry, second resume or re-sent decision runs the call again`, async () => {
      const r = rig([{ id: 'c1', name: 'echo', arguments: { n: 1 } }]);
      const [pending] = (await r.agent.send(r.session, 'go')).pendingApprovals;
      expect(r.ran).toEqual([]);

      // The resume runs the approved call, then its follow-up request is refused.
      r.refusing = true;
      if (how === 'streamDecision') {
        await expect(write(r, how, [{ approvalId: pending!.id, approved: true }])).rejects.toThrow('refused before it was sent');
      } else {
        await write(r, how, [{ approvalId: pending!.id, approved: true }]);
        await expect(r.agent.send(r.session, '')).rejects.toThrow('refused before it was sent');
      }
      expect(r.ran).toEqual(['echo:1']);
      expect(r.delivered).toHaveLength(1);
      expect(r.refusedRequests).toBe(1);

      // A retry, a second (streamed) resume, and the decision sent again on every writer.
      await expect(r.agent.send(r.session, '')).rejects.toThrow('refused before it was sent');
      await expect(drain(r.agent.streamSteps(r.session, ''))).rejects.toThrow('refused before it was sent');
      for (const again of WRITERS) {
        expect(await write(r, again, [{ approvalId: pending!.id, approved: true }]).then(() => 'accepted', code)).toBe('approval_not_pending');
      }
      await expect(r.agent.send(r.session, '')).rejects.toThrow('refused before it was sent');
      expect(r.ran).toEqual(['echo:1']);
      expect(r.delivered).toHaveLength(1);

      // Once requests go through again, the call's one result is sent once and nothing re-runs.
      r.refusing = false;
      const done = await r.agent.send(r.session, '');
      expect(done.finishReason).toBe('stop');
      await r.agent.send(r.session, '');
      expect(r.ran).toEqual(['echo:1']);
      // The resume, then one more empty turn: each carries the one result once.
      expect(r.delivered).toHaveLength(3);
      expect(resultsIn(r.delivered[1]!)).toEqual(['c1:echo ran 1']);
      expect(resultsIn(r.delivered[2]!)).toEqual(['c1:echo ran 1']);
      expect(await outcomes(r.session, 'echo', 1)).toEqual(['echo ran 1']);
    });
  }
});

/** A later kept step, written as a host can, whose single gated call reuses `approvalId`. */
async function laterStep(session: Session, call: LlmToolCall, approvalId: string): Promise<void> {
  await session.thread().record([{
    ...assistantRow('', [call], {}, [{ approval_id: approvalId, tool_call_id: call.id, arguments_format: ARGUMENTS_AS_SENT }]),
    harness_tool_names: ['echo', 'other'],
  }]);
}

const STEP_TWO: [string, LlmToolCall][] = [
  ['the same tool with different args', { id: 'c2', name: 'echo', arguments: { n: 2 } }],
  ['a different tool', { id: 'c2', name: 'other', arguments: { n: 1 } }],
  ['the same args under a new call id', { id: 'c2', name: 'echo', arguments: { n: 1 } }],
  ['the same call id with different args', { id: 'c1', name: 'echo', arguments: { n: 2 } }],
];

describe('an old approval id never authorizes a new call', () => {
  for (const how of WRITERS) {
    for (const approved of [true, false]) {
      for (const [label, call] of STEP_TWO) {
        it(`(${how}, step 1 ${approved ? 'ran' : 'denied'}) ${label}: step 2 never runs on the old decision`, async () => {
          const r = rig([{ id: 'c1', name: 'echo', arguments: { n: 1 } }]);
          const [pending] = (await r.agent.send(r.session, 'go')).pendingApprovals;
          await write(r, how, [{ approvalId: pending!.id, approved }]);
          if (how !== 'streamDecision') await r.agent.send(r.session, '');
          const stepOne = approved ? ['echo:1'] : [];
          expect(r.ran).toEqual(stepOne);

          await laterStep(r.session, call, pending!.id);

          // The old decision is no answer for step 2: sending it again is refused on every writer.
          for (const again of WRITERS) {
            for (const decision of [true, false]) {
              expect(await write(r, again, [{ approvalId: pending!.id, approved: decision }]).then(() => 'accepted', code)).toBe('approval_not_pending');
            }
          }
          expect(r.ran).toEqual(stepOne);

          // Resume, continue, and resume again: step 2's call never runs.
          await r.agent.send(r.session, '');
          await drain(r.agent.streamSteps(r.session, ''));
          await r.agent.send(r.session, '');
          expect(r.ran).toEqual(stepOne);
          // Step 2's call has no outcome but "not answered": never a result of its own.
          const stepTwo = (await r.session.thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'tool_result')
            .flatMap((row) => row.tool_results as JsonObject[])
            .filter((entry) => entry.tool_call_id === call.id && entry.tool_name === call.name && JSON.stringify(entry.args) === JSON.stringify(call.arguments));
          expect(stepTwo.map((entry) => String(entry.result))).toEqual([NO_RESPONSE]);
        });
      }
    }
  }
});
