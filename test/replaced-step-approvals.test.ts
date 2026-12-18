import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  recordDecisions,
  type AgentResponse,
  type ApprovalDecision,
  type JsonObject,
  type LlmResponse,
  type LlmToolCall,
  type RunStep,
  type Session,
} from '../src/index.js';
import { ARGUMENTS_AS_SENT, assistantRow, requestView, threadView, toolResultEntry, toolResultRow } from '../src/thread-rows.js';
import { recordingInRunLeased } from './support/run-own-rows.js';

// G-392 / G-397, two rules for every resolver:
//  - a parked step followed by a later tool-call step is REPLACED: each of its
//    gated calls with no result of its own gets one denial, and a decision for
//    it never runs anything; the later step is decided by its own approvals;
//  - a step whose approval requests repeat an APPROVAL id runs none of its
//    gated calls, and each gets the repeated-id denial.
// Offline; every store is in memory.

const REPLACED = 'Tool call was not run because a later step replaced it';
const REPEATED = 'Tool call was not run because another call in this step has the same id';

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

const modes = new ModeRegistry({
  default: 'guarded',
  modes: { guarded: { system_prompt: 'Careful.', tools: ['echo', 'free'], max_steps: 6, requires_approval: ['echo'] } },
});

interface Rig {
  session: Session;
  agent: AgentRuntime;
  ran: number[];
  requests: number;
}

function rig(calls: LlmToolCall[]): Rig {
  const r: Rig = { session: undefined as unknown as Session, agent: undefined as unknown as AgentRuntime, ran: [], requests: 0 };
  const tools = new ToolRegistry()
    .register({ name: 'echo', handle: (args: JsonObject) => { r.ran.push(Number(args.n)); return `ran:${String(args.n)}`; } })
    .register({ name: 'free', handle: (args: JsonObject) => `free:${String(args.n)}` });
  r.agent = new AgentRuntime({
    modes, tools, client: async (request): Promise<LlmResponse> => {
      r.requests += 1;
      if (r.requests === 1 && calls.length > 0) return { text: '', finishReason: 'tool_calls', toolCalls: calls };
      return request.schema === undefined ? { text: 'done', finishReason: 'stop' } : { text: '{}', finishReason: 'stop', structured: {} };
    },
  });
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemory() },
    stores: { ephemeral: 'memory', durable: 'durable' },
    runtime: r.agent,
  });
  r.session = harness.for({ type: 'User', id: 1 }).session('replaced');
  return r;
}

const echo = (id: string, n: number): LlmToolCall => ({ id, name: 'echo', arguments: { n } });

/** A later tool-call step, recorded onto the thread as another writer can: [call, approval id] pairs. */
async function recordStep(session: Session, calls: [LlmToolCall, string | null][]): Promise<void> {
  await session.thread().record([{
    ...assistantRow('', calls.map(([call]) => call), {}, calls.flatMap(([call, approval]) => (approval === null ? [] : [{
      approval_id: approval, tool_call_id: call.id, arguments_format: ARGUMENTS_AS_SENT,
    }]))),
    harness_tool_names: ['echo', 'free'],
  }]);
}

async function drain(stream: AsyncGenerator<RunStep, AgentResponse, undefined>): Promise<AgentResponse> {
  for (;;) {
    const next = await stream.next();
    if (next.done === true) return next.value;
  }
}

/** How many replaced-step denials name the call carrying `n`. */
async function replacedFor(session: Session, n: number): Promise<number> {
  return (await session.thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'tool_result')
    .flatMap((row) => row.tool_results as JsonObject[]).filter((entry) => (entry.args as JsonObject).n === n && entry.result === REPLACED).length;
}

/** Every distinct result recorded for the call carrying `n`. */
async function outcomesOf(session: Session, n: number): Promise<string[]> {
  const rows = (await session.thread().messages()).map((entry) => entry.message);
  return [...new Set(rows.filter((row) => row.type === 'tool_result')
    .flatMap((row) => row.tool_results as JsonObject[])
    .filter((entry) => (entry.args as JsonObject).n === n)
    .map((entry) => String(entry.result)))];
}

type Decide = 'recordApproval' | 'recordDecisions' | 'streamDecision';

async function decide(r: Rig, how: Decide, decisions: ApprovalDecision[]): Promise<void> {
  if (how === 'streamDecision') {
    await drain(r.agent.streamDecision(r.session, decisions));
    return;
  }
  if (how === 'recordDecisions') await recordDecisions(r.session, decisions);
  else for (const d of decisions) await recordApproval(r.session, d.approvalId, d.approved, d.reason ?? null);
  await r.agent.send(r.session, '');
}

const HOW: Decide[] = ['recordApproval', 'recordDecisions', 'streamDecision'];

describe('G-397: a parked step a later tool-call step replaced', () => {
  for (const how of HOW) {
    it(`(${how}) each of its gated calls is denied once, its approvals run nothing, and the later step is decided by its own`, async () => {
      const r = rig([echo('c1', 1), echo('c2', 2)]);
      const [one, two] = (await r.agent.send(r.session, 'go')).pendingApprovals;
      await recordStep(r.session, [[echo('c3', 3), 'apr_later']]);

      // A decision for the replaced step, recorded after the later step, is
      // refused on every path; the later step's own decision is not.
      await expect(how === 'streamDecision'
        ? drain(r.agent.streamDecision(r.session, [{ approvalId: one!.id, approved: true }, { approvalId: two!.id, approved: true }]))
        : how === 'recordDecisions'
          ? recordDecisions(r.session, [{ approvalId: one!.id, approved: true }, { approvalId: two!.id, approved: true }])
          : recordApproval(r.session, one!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
      await decide(r, how, [{ approvalId: 'apr_later', approved: true }]);
      await expect(recordApproval(r.session, two!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
      await r.agent.send(r.session, '');
      await drain(r.agent.streamSteps(r.session, ''));

      expect(r.ran).toEqual([3]);
      expect(await outcomesOf(r.session, 1)).toEqual([REPLACED]);
      expect(await outcomesOf(r.session, 2)).toEqual([REPLACED]);
      expect(await outcomesOf(r.session, 3)).toEqual(['ran:3']);
    });
  }

  it('a decision recorded BEFORE the later step is accepted, and still runs nothing of the replaced step', async () => {
    const r = rig([echo('c1', 1)]);
    const [only] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    await recordApproval(r.session, only!.id, true);
    await recordStep(r.session, [[echo('c3', 3), 'apr_later']]);
    await recordApproval(r.session, 'apr_later', false);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([]);
    expect(await outcomesOf(r.session, 1)).toEqual([REPLACED]);
    expect(await outcomesOf(r.session, 3)).toEqual(['User denied tool execution']);
  });

  it('the later step reuses the old call ids: the old calls are denied as replaced, the later calls are decided by their own approvals', async () => {
    const r = rig([echo('a', 1), echo('b', 2)]);
    const [one, two] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    await recordStep(r.session, [[echo('a', 3), 'apr_a'], [echo('b', 4), 'apr_b']]);
    // One refused decision refuses the whole batch: nothing is recorded.
    await expect(recordDecisions(r.session, [
      { approvalId: one!.id, approved: true },
      { approvalId: 'apr_b', approved: true },
    ])).rejects.toMatchObject({ code: 'approval_not_pending' });
    await recordDecisions(r.session, [
      { approvalId: 'apr_a', approved: false, reason: 'not this one' },
      { approvalId: 'apr_b', approved: true },
    ]);
    await expect(recordApproval(r.session, two!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([4]);
    expect(await outcomesOf(r.session, 1)).toEqual([REPLACED]);
    expect(await outcomesOf(r.session, 2)).toEqual([REPLACED]);
    expect(await outcomesOf(r.session, 3)).toEqual(['not this one']);
    expect(await outcomesOf(r.session, 4)).toEqual(['ran:4']);
  });

  it('a call of the old step that has its own result keeps it; an ungated call is never denied', async () => {
    const r = rig([{ id: 'f', name: 'free', arguments: { n: 1 } }, echo('e', 2)]);
    const [only] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    await recordStep(r.session, [[echo('x', 3), 'apr_x']]);
    await expect(recordApproval(r.session, only!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await recordDecisions(r.session, [{ approvalId: 'apr_x', approved: false }]);
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([]);
    expect(await outcomesOf(r.session, 1)).toEqual(['free:1']);
    expect(await outcomesOf(r.session, 2)).toEqual([REPLACED]);
    expect(await outcomesOf(r.session, 3)).toEqual(['User denied tool execution']);
  });

  it('the later step needs nobody: the old calls are still denied once', async () => {
    const r = rig([echo('c1', 1)]);
    const [only] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    await recordStep(r.session, [[{ id: 'f', name: 'free', arguments: { n: 9 } }, null]]);
    await r.session.thread().record([toolResultRow([toolResultEntry({ id: 'f', name: 'free', arguments: { n: 9 } }, 'free:9')])]);
    await expect(recordApproval(r.session, only!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([]);
    expect(await outcomesOf(r.session, 1)).toEqual([REPLACED]);
  });

  it('the replaced denials never reach the provider in place of the later step\'s results', async () => {
    const r = rig([echo('a', 1)]);
    const [only] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    await recordStep(r.session, [[echo('a', 3), 'apr_a']]);
    await recordDecisions(r.session, [{ approvalId: 'apr_a', approved: true }]);
    await r.agent.send(r.session, '');

    expect(only).toBeDefined();
    expect(r.ran).toEqual([3]);
    // main (0.12): read from the request the provider is sent (requestView of
    // the reader rows), where each step is answered in its own result run:
    // the later step's 'a' with ran:3, the replaced step's 'a' with its denial.
    const sent = requestView(await r.session.thread().readerRows());
    // Each step's call is answered under the id it is SENT with (G-540: the
    // later step's reused 'a' goes on the wire as a_1).
    const answerFor = (n: number): unknown[] => sent.flatMap((row, at) => {
      const own = row.type === 'assistant' ? (row.tool_calls as JsonObject[]).find((call) => (call.arguments as JsonObject).n === n) : undefined;
      return own === undefined ? [] : (sent[at + 1]?.tool_results as JsonObject[] ?? []).filter((entry) => entry.tool_call_id === own.id).map((entry) => entry.result);
    });
    expect(answerFor(3)).toEqual(['ran:3']);
    expect(answerFor(1)).toEqual([REPLACED]);
    const sentIds = sent.flatMap((row) => (row.type === 'assistant' ? (row.tool_calls as JsonObject[]).map((call) => call.id) : []));
    expect(sentIds).toEqual(['a', 'a_1']);
  });
});

describe('G-397: a result counts once, for the call it names, wherever it sits', () => {
  it("a result in the LATER step's segment naming a call of the parked step answers the later step's call with that id; the parked call is denied as replaced, once", async () => {
    // Absolute segment ownership: a result counts only for calls of the step
    // whose segment holds it. The later call with the same id and name has its
    // result, so it never runs; the parked call has none, so it is replaced.
    const r = rig([echo('a', 1)]);
    await r.agent.send(r.session, 'go');
    await recordStep(r.session, [[echo('a', 3), 'apr_a']]);
    await r.session.thread().record([toolResultRow([toolResultEntry({ id: 'a', name: 'echo', arguments: { n: 1 } }, 'forged:1')])]);
    // main (0.12): the later call has its outcome, so its decision is refused.
    await expect(recordApproval(r.session, 'apr_a', true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    // The result states the earlier call's arguments under an id both steps
    // carry: it contradicts the call it answers, so a request holding it is
    // refused, and nothing is sent.
    const sentBefore = r.requests;
    await expect(r.agent.send(r.session, '')).rejects.toMatchObject({ code: 'duplicate_tool_call_id' });
    await expect(r.agent.send(r.session, '')).rejects.toMatchObject({ code: 'duplicate_tool_call_id' });
    expect(r.requests).toBe(sentBefore);

    expect(r.ran).toEqual([]);
    expect(await replacedFor(r.session, 1)).toBe(1);
    expect(await outcomesOf(r.session, 3)).toEqual([]);
  });

  it("a forged result in the later step's segment naming the later step's call is its only outcome; the parked step is denied as replaced, once", async () => {
    const r = rig([echo('a', 1)]);
    await r.agent.send(r.session, 'go');
    await recordStep(r.session, [[echo('a', 3), 'apr_a'], [echo('b', 4), 'apr_b']]);
    await r.session.thread().record([toolResultRow([toolResultEntry({ id: 'a', name: 'echo', arguments: { n: 3 } }, 'forged:3')])]);
    // main (0.12): apr_a's call has its outcome, so a batch naming it is refused
    // whole; apr_b is decided on its own.
    await expect(recordDecisions(r.session, [{ approvalId: 'apr_a', approved: true }, { approvalId: 'apr_b', approved: true }])).rejects.toMatchObject({ code: 'approval_not_pending' });
    await recordDecisions(r.session, [{ approvalId: 'apr_b', approved: true }]);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([4]);
    expect(await outcomesOf(r.session, 1)).toEqual([REPLACED]);
    expect(await outcomesOf(r.session, 3)).toEqual(['forged:3']);
    expect(await outcomesOf(r.session, 4)).toEqual(['ran:4']);
  });

  it("a forged result in the parked step's segment is its call's only outcome; the step's other gated calls are denied as replaced", async () => {
    const r = rig([echo('a', 1), echo('b', 2)]);
    await r.agent.send(r.session, 'go');
    await r.session.thread().record([toolResultRow([toolResultEntry({ id: 'a', name: 'echo', arguments: { n: 1 } }, 'forged:1')])]);
    await recordStep(r.session, [[echo('c', 3), 'apr_c']]);
    await recordApproval(r.session, 'apr_c', false);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([]);
    expect(await outcomesOf(r.session, 1)).toEqual(['forged:1']);
    expect(await outcomesOf(r.session, 2)).toEqual([REPLACED]);
    expect(await outcomesOf(r.session, 3)).toEqual(['User denied tool execution']);
  });
});

describe("G-397: a step's own results are counted through the end of the thread", () => {
  it('a call that ran under an earlier version, with a host text row before its result, keeps its one outcome after an upgrade', async () => {
    // Rows as an earlier version could leave them: the step and its decision
    // in the run that parked, a host note with no run id, then the resume's
    // result and answer in the run that resumed.
    const r = rig([]);
    await r.session.thread().record([{ type: 'user', content: 'go' }], 'run_1');
    await r.session.thread().record([{ ...assistantRow('', [echo('c1', 1)], {}, [{ approval_id: 'apr_1', tool_call_id: 'c1', arguments_format: ARGUMENTS_AS_SENT }]), harness_tool_names: ['echo', 'free'] }], 'run_1');
    await r.session.thread().record([toolResultRow([], [{ approval_id: 'apr_1', approved: true, reason: null }])], 'run_1');
    await r.session.thread().record([{ type: 'assistant', content: 'A note.', tool_calls: [], tool_approval_requests: [] }]);
    await r.session.thread().record([
      toolResultRow([toolResultEntry({ id: 'c1', name: 'echo', arguments: { n: 1 } }, 'ran:1')], [{ approval_id: 'apr_1', approved: true, reason: null }]),
      { type: 'assistant', content: 'done', tool_calls: [], tool_approval_requests: [] },
    ], 'run_2');
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([]);
    // main (0.12): every row here is a HOST row (ONE trust signal: a run id
    // is not the harness's mark). The host note supersedes the step and ends
    // its segment (G-399), so the host result after it is no call's outcome:
    // the step is answered once, as replaced, and nothing runs. Of what is
    // stored, the readers count that one answer.
    expect(await outcomesOf(r.session, 1)).toEqual([REPLACED, 'ran:1']);
    const sent = requestView(await r.session.thread().readerRows());
    const step = sent.findIndex((row) => row.type === 'assistant' && (row.tool_calls as JsonObject[]).length > 0);
    expect((sent[step + 1]!.tool_results as JsonObject[]).map((entry) => entry.result)).toEqual([REPLACED]);
  });

  it('main (0.12): the same rows as 0.11.x WROTE them (the harness flag on its own rows, the note a host\'s): the call keeps its one outcome, nothing runs, and the request answers it once', async () => {
    const r = rig([]);
    const own = (runId: string, rows: JsonObject[]) => recordingInRunLeased(r.session, runId, () => r.session.thread().record(rows, runId));
    await own('run_1', [{ type: 'user', content: 'go' }]);
    await own('run_1', [{ ...assistantRow('', [echo('c1', 1)], {}, [{ approval_id: 'apr_1', tool_call_id: 'c1', arguments_format: ARGUMENTS_AS_SENT }]), harness_tool_names: ['echo', 'free'] }]);
    await own('run_1', [toolResultRow([], [{ approval_id: 'apr_1', approved: true, reason: null }])]);
    // 0.11.x (G-410, #96) writes a started row before it runs an approved call.
    await own('run_2', [{ type: 'tool_result', tool_results: [], tool_approval_responses: [], harness_started: { tool_call_id: 'c1', tool_name: 'echo', approval_id: 'apr_1' }, harness_answers_step: { position: 2 } }]);
    await r.session.thread().record([{ type: 'assistant', content: 'A note.', tool_calls: [], tool_approval_requests: [] }]);
    await own('run_2', [
      { ...toolResultRow([toolResultEntry({ id: 'c1', name: 'echo', arguments: { n: 1 } }, 'ran:1')], [{ approval_id: 'apr_1', approved: true, reason: null }]), harness_answers_step: { position: 2 } },
      { type: 'assistant', content: 'done', tool_calls: [], tool_approval_requests: [] },
    ]);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');

    expect(r.ran).toEqual([]);
    expect(await outcomesOf(r.session, 1)).toEqual(['ran:1']);
    const sent = requestView(await r.session.thread().readerRows());
    const step = sent.findIndex((row) => row.type === 'assistant' && (row.tool_calls as JsonObject[]).length > 0);
    expect((sent[step + 1]!.tool_results as JsonObject[]).map((entry) => entry.result)).toEqual(['ran:1']);
  });

  it("a result naming a parked call, recorded after a later step that repeats its id, answers the later step's first call with that id; the other gets the repeated-id denial, the parked call the replaced denial", async () => {
    const r = rig([echo('c1', 1)]);
    await r.agent.send(r.session, 'go');
    await recordStep(r.session, [[echo('c1', 3), 'apr_l'], [echo('c1', 4), 'apr_m']]);
    await r.session.thread().record([toolResultRow([toolResultEntry({ id: 'c1', name: 'echo', arguments: { n: 1 } }, 'forged:1')])]);
    await recordDecisions(r.session, [{ approvalId: 'apr_l', approved: true }, { approvalId: 'apr_m', approved: true }]);
    const sent = r.requests;
    const codes: unknown[] = [];
    for (let k = 0; k < 2; k += 1) await r.agent.send(r.session, '').then(() => codes.push(null), (error: { code?: unknown }) => codes.push(error.code));

    expect(r.ran).toEqual([]);
    expect(await replacedFor(r.session, 1)).toBe(1);
    expect(await outcomesOf(r.session, 3)).toEqual([]);
    expect(await outcomesOf(r.session, 4)).toEqual([REPEATED]);
    // G-540: the forged result, which the readers give the later step's
    // first call, carries another call's arguments. Sent in order it would
    // answer that call with another's result, so the request is refused and
    // nothing is sent.
    expect(codes).toEqual(['duplicate_tool_call_id', 'duplicate_tool_call_id']);
    expect(r.requests).toBe(sent);
  });
});

describe('G-397: what supersedes a parked step, and what does not', () => {
  for (const [label, row] of [['a text row', { type: 'assistant', content: 'A note.', tool_calls: [], tool_approval_requests: [] }], ['a user row', { type: 'user', content: 'Something else.' }]] as [string, JsonObject][]) {
    it(`${label} the host records (no run id) supersedes: the calls are denied as replaced, nothing runs, a later decision is refused`, async () => {
      const r = rig([echo('c1', 1), echo('c2', 2)]);
      const [one, two] = (await r.agent.send(r.session, 'go')).pendingApprovals;
      await recordApproval(r.session, one!.id, true);
      await r.session.thread().record([row]);
      await expect(recordApproval(r.session, two!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
      await r.agent.send(r.session, '');
      await r.agent.send(r.session, '');

      expect(r.ran).toEqual([]);
      expect(await outcomesOf(r.session, 1)).toEqual([REPLACED]);
      expect(await outcomesOf(r.session, 2)).toEqual([REPLACED]);
    });

    it(`${label} the host records under ANOTHER run's id supersedes too`, async () => {
      const r = rig([echo('c1', 1)]);
      const [only] = (await r.agent.send(r.session, 'go')).pendingApprovals;
      await r.session.thread().record([row], 'run_someone_else');
      await expect(recordApproval(r.session, only!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
      await r.agent.send(r.session, '');

      expect(r.ran).toEqual([]);
      expect(await outcomesOf(r.session, 1)).toEqual([REPLACED]);
    });
  }

  for (const path of ['send', 'structured', 'streamSteps', 'streamDecision'] as const) {
    it(`the runtime's own answer row after a resume (${path}) does not supersede: the step stays decided, and a later decision is accepted and runs nothing`, async () => {
      const r = rig([echo('c1', 1)]);
      const [only] = (await r.agent.send(r.session, 'go')).pendingApprovals;
      if (path === 'streamDecision') await drain(r.agent.streamDecision(r.session, [{ approvalId: only!.id, approved: true }]));
      else {
        await recordApproval(r.session, only!.id, true);
        if (path === 'send') await r.agent.send(r.session, '');
        else if (path === 'structured') await r.agent.sendStructured(r.session, '', { type: 'object' });
        else await drain(r.agent.streamSteps(r.session, ''));
      }
      // The resume wrote the result and then the model's answer, in its own run.
      const rows = (await r.session.thread().messages()).map((entry) => entry.message);
      expect(rows.at(-1)?.type).toBe('assistant');
      // main (0.12): a decision for a call that already ran is refused.
      await expect(recordApproval(r.session, only!.id, true)).rejects.toMatchObject({ code: 'approval_not_pending' });
      await r.agent.send(r.session, '');

      expect(r.ran).toEqual([1]);
      expect(await outcomesOf(r.session, 1)).toEqual(['ran:1']);
    });
  }

  it("a structured turn's own answer, in the run that parked, does not supersede", async () => {
    const r = rig([echo('c1', 1)]);
    const [only] = (await r.agent.sendStructured(r.session, 'go', { type: 'object' })).pendingApprovals;
    await drain(r.agent.streamDecision(r.session, [{ approvalId: only!.id, approved: true }]));
    expect(r.ran).toEqual([1]);
    expect(await outcomesOf(r.session, 1)).toEqual(['ran:1']);
  });

  for (const [label, row] of [['a text row', { type: 'assistant', content: 'A note.', tool_calls: [], tool_approval_requests: [] }], ['a user row', { type: 'user', content: 'Something else.' }]] as [string, JsonObject][]) {
    it(`${label} recorded through Thread.record under the run id that owns the step is OUTSIDE the run: it supersedes, each gated call is denied as replaced once, and a later decision is refused`, async () => {
      // Only the harness's own recording counts as inside a run; a run id
      // given through the public Thread.record never does.
      const r = rig([echo('c1', 1), echo('c2', 2)]);
      const [one, two] = (await r.agent.send(r.session, 'go')).pendingApprovals;
      const owner = (await r.session.thread().messages()).find((entry) => entry.message.type === 'assistant')!.runId;
      expect(owner).not.toBeNull();
      await r.session.thread().record([row], owner);
      await expect(recordDecisions(r.session, [{ approvalId: one!.id, approved: false, reason: 'no' }, { approvalId: two!.id, approved: true }]))
        .rejects.toMatchObject({ code: 'approval_not_pending' });
      await r.agent.send(r.session, '');
      await r.agent.send(r.session, '');

      expect(r.ran).toEqual([]);
      expect(await outcomesOf(r.session, 1)).toEqual([REPLACED]);
      expect(await outcomesOf(r.session, 2)).toEqual([REPLACED]);
    });
  }
});

describe('G-397: a step whose approval requests repeat an approval id', () => {
  for (const how of HOW) {
    it(`(${how}) runs none of its gated calls, each gets the repeated-id denial`, async () => {
      const r = rig([]);
      await r.session.thread().record([{ type: 'user', content: 'go' }]);
      await recordStep(r.session, [[echo('o1', 1), 'apr_same'], [echo('l1', 2), 'apr_same']]);

      await decide(r, how, [{ approvalId: 'apr_same', approved: true }]);
      await r.agent.send(r.session, '');

      expect(r.ran).toEqual([]);
      expect(await outcomesOf(r.session, 1)).toEqual([REPEATED]);
      expect(await outcomesOf(r.session, 2)).toEqual([REPEATED]);
    });
  }
});

describe('G-398 does not apply to this runtime', () => {
  it('an approved call runs before the provider send, and its result is recorded first: a retry after a failed send runs nothing again', async () => {
    const harness = new PrismHarness({
      drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemory() },
      stores: { ephemeral: 'memory', durable: 'durable' },
    });
    const session = harness.for({ type: 'User', id: 1 }).session('retry');
    const ran: number[] = [];
    let model = 0;
    const agent = new AgentRuntime({
      modes,
      tools: new ToolRegistry().register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return 'ok'; } }).register({ name: 'free', handle: () => 'free' }),
      client: async (): Promise<LlmResponse> => {
        model += 1;
        if (model === 1) return { text: '', finishReason: 'tool_calls', toolCalls: [echo('c1', 1)] };
        if (model <= 3) throw new Error('The provider send failed (scripted).');
        return { text: 'done', finishReason: 'stop' };
      },
    });
    const [only] = (await agent.send(session, 'go')).pendingApprovals;
    await recordApproval(session, only!.id, true);
    await expect(agent.send(session, '')).rejects.toThrow('scripted');
    await expect(agent.send(session, '')).rejects.toThrow('scripted');
    await agent.send(session, '');

    expect(ran).toEqual([1]);
  });
});
