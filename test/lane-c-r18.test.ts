import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolPolicy,
  ToolRegistry,
  recordApproval,
  recordDecisions,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { pendingApprovalIds, unresolvedApprovalIds } from '../src/thread-rows.js';
import { body, unanswered } from './support/sent-requests.js';
import { parkAsRuntime } from './support/run-own-rows.js';

// G-387 round 18, Lane C (BRIEF-R18 A15, A16, A18): the turn's verdict when a
// NEWER step waits, and the runtime's own step read by identity. Ported from
// the Lane C probes (sandbox lanec-ts/probe-r17.test.ts P1, P2) and the
// decided-host-step variant. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

class Rig {
  readonly requests: LlmRequest[] = [];
  readonly queue: LlmResponse[] = [];
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;
  readonly echoed: number[] = [];
  readonly freed: number[] = [];
  during: Record<'echo' | 'free', (() => Promise<void>) | null> = { echo: null, free: null };
  /** Runs inside the model request with this index (0-based), before it answers. */
  duringRequest: Map<number, () => Promise<void>> = new Map();

  constructor() {
    const modes = new ModeRegistry({ default: 'work', modes: { work: { system_prompt: 'Work.', tools: ['echo', 'free'], max_steps: 8, requires_approval: ['echo'] } } });
    const hooked = async (tool: 'echo' | 'free'): Promise<void> => { const hook = this.during[tool]; this.during[tool] = null; if (hook !== null) await hook(); };
    const tools = new ToolRegistry()
      .register({ name: 'echo', handle: async (args: JsonObject) => { this.echoed.push(Number(args.n)); await hooked('echo'); return `ran:${String(args.n)}`; } })
      .register({ name: 'free', handle: async (args: JsonObject) => { this.freed.push(Number(args.n)); await hooked('free'); return `free:${String(args.n)}`; } });
    this.runtime = new AgentRuntime({
      modes, tools,
      client: async (request) => {
        const index = this.requests.length;
        this.requests.push(request);
        await this.duringRequest.get(index)?.();
        return this.queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
      },
    });
    const durable = new Store('durable');
    const ephemeral = new Store('volatile');
    this.harness = new PrismHarness({ drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime: this.runtime });
  }

  session(): Session { return this.harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session; }
  calls(calls: [string, JsonObject, string][]): LlmResponse {
    return { text: '', finishReason: 'tool_calls', toolCalls: calls.map(([name, args, id]) => ({ id, name, arguments: args })) };
  }
  async rows(): Promise<JsonObject[]> { return await this.session().thread().readerRows(); }
  hostStep(id: string, tool: string, n: number, approval: string | null): JsonObject {
    return { type: 'assistant', content: '', tool_calls: [{ id, name: tool, arguments: { n } }], additional_content: {},
      tool_approval_requests: approval === null ? [] : [{ approval_id: approval, tool_call_id: id, arguments_format: 1 }] };
  }
}

const code = (error: unknown): string => (error as { code?: string }).code ?? String(error);

/** Every request the model was sent answers every call it carries (a provider refuses one that does not). */
function everyCallAnswered(r: Rig): void {
  r.requests.forEach((request, at) => expect(unanswered('openai_chat', body('openai_chat', request.messages as JsonObject[])), `request ${at}`).toEqual([]));
}

describe('A15 / A17: the turn\'s verdict when a NEWER step was approved while it ran', () => {
  it('P1: a newer step recorded and approved during the turn: the turn ends parked_elsewhere (something waits), never replaced, and the next resume runs the approved call once', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['free', { n: 1 }, 'u1'], ['echo', { n: 2 }, 'c2']]));
    r.during.free = async () => {
      await parkAsRuntime(r.session(), [r.hostStep('h9', 'echo', 9, 'apr_h9')], ['echo', 'free']);
      await recordApproval(r.session(), 'apr_h9', true);
    };
    const outer = await r.runtime.send(r.session(), 'Go');
    const rows = await r.rows();

    expect(pendingApprovalIds(rows)).toEqual([]);
    expect(unresolvedApprovalIds(rows)).toEqual(['apr_h9']);
    expect(outer.finishReason).toBe('parked_elsewhere');
    expect(outer.pendingApprovals).toEqual([]);

    r.queue.push({ text: 'Done.', finishReason: 'stop' });
    await r.runtime.send(r.session(), '');
    expect(r.echoed).toEqual([9]);
    everyCallAnswered(r);
  });
});

describe('A16 / A18: a newer step with an OPEN call or a DECIDED approval stops the run; the runtime reads its own step by identity', () => {
  for (const gatedToo of [true, false]) {
    it(`P2 (${gatedToo ? 'with' : 'without'} a gated call): a host step with an open UNGATED call written while the outer tool runs: the run takes no further model step`, async () => {
      const r = new Rig();
      r.queue.push(r.calls([['free', { n: 1 }, 'u1']]));
      r.during.free = async () => { await r.session().thread().record([r.hostStep('h1', 'free', 50, null)]); };
      r.queue.push(r.calls(gatedToo ? [['free', { n: 2 }, 'u2'], ['echo', { n: 3 }, 'c3']] : [['free', { n: 2 }, 'u2']]));
      const outcome = await r.runtime.send(r.session(), 'Go').then((response) => response.finishReason, code);

      expect(outcome).toBe('parked_elsewhere');
      expect(r.requests).toHaveLength(1);
      expect(r.freed).toEqual([1]);
      everyCallAnswered(r);
    });
  }

  it('A18: a newer step (another run\'s park) whose request was approved (decided, not started) while the outer tool runs: the run stops, and the person\'s approval is never voided', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['free', { n: 1 }, 'u1']]));
    r.during.free = async () => {
      await parkAsRuntime(r.session(), [r.hostStep('h7', 'echo', 7, 'apr_h7')], ['echo', 'free']);
      await recordApproval(r.session(), 'apr_h7', true);
    };
    r.queue.push(r.calls([['free', { n: 2 }, 'u2']]));
    const outcome = await r.runtime.send(r.session(), 'Go').then((response) => response.finishReason, code);

    expect(outcome).toBe('parked_elsewhere');
    expect(r.requests).toHaveLength(1);
    expect(unresolvedApprovalIds(await r.rows())).toEqual(['apr_h7']);
    r.queue.length = 0; // the step the stopped run never took
    r.queue.push({ text: 'Done.', finishReason: 'stop' });
    await r.runtime.send(r.session(), '');
    expect(r.echoed).toEqual([7]);
    everyCallAnswered(r);
  });

  it('A16: a host step written DURING the model request (after the guard read): the runtime\'s own step is the row it recorded, not the denial written before it; its ungated call runs and is answered', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['free', { n: 1 }, 'u1']]));
    r.duringRequest.set(0, async () => { await r.session().thread().record([r.hostStep('h1', 'free', 50, null)]); });
    r.queue.push({ text: 'Done.', finishReason: 'stop' });
    const outcome = await r.runtime.send(r.session(), 'Go').then((response) => response.finishReason, code);

    expect(r.freed).toEqual([1]);
    expect(outcome).toBe('stop');
    const stored = (await r.session().thread().messages()).map((entry) => entry.message);
    const own = stored.findIndex((row) => row.type === 'assistant' && JSON.stringify(row.tool_calls).includes('"u1"'));
    const results = stored.slice(own + 1).filter((row) => row.type === 'tool_result')
      .flatMap((row) => (row.tool_results as JsonObject[]).filter((entry) => entry.tool_call_id === 'u1').map((entry) => entry.result));
    expect(results).toEqual(['free:1']);
    everyCallAnswered(r);
  });
});

describe('A19: the ungated batch re-checks "still open" before EACH call', () => {
  it('a result a host records for c3 while c1 runs is c3\'s one outcome: c3 never runs, and the model is sent that outcome alone', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['free', { n: 1 }, 'u1'], ['free', { n: 3 }, 'u3']]));
    r.during.free = async () => {
      await r.session().thread().record([{ type: 'tool_result', tool_results: [{ tool_call_id: 'u3', tool_name: 'free', args: { n: 3 }, result: 'host answer', tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [] }]);
    };
    r.queue.push({ text: 'Done.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'Go');

    expect(r.freed).toEqual([1]);
    const sent = r.requests[1]!.messages as JsonObject[];
    const results = sent.filter((row) => row.type === 'tool_result').flatMap((row) => (row.tool_results as JsonObject[]).map((entry) => [entry.tool_call_id, entry.result]));
    // Each call once (in stored order: the host's row was written first).
    expect([...results].sort()).toEqual([['u1', 'free:1'], ['u3', 'host answer']]);
    everyCallAnswered(r);
  });
});

describe('A20: decidedAwaitingResume, the decided-but-not-resumed state (the reference\'s shape)', () => {
  it('every approval of the turn\'s own step decided while the turn ran: awaiting_approval, NO pending approvals, decidedAwaitingResume true; the resume runs the call once', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['free', { n: 1 }, 'u1'], ['echo', { n: 2 }, 'c2']]));
    r.during.free = async () => {
      for (const id of pendingApprovalIds(await r.rows())) await recordApproval(r.session(), id, true);
    };
    const turn = await r.runtime.send(r.session(), 'Go');

    expect(turn.finishReason).toBe('awaiting_approval');
    expect(turn.pendingApprovals).toEqual([]);
    expect(turn.decidedAwaitingResume).toBe(true);
    r.queue.length = 0;
    r.queue.push({ text: 'Done.', finishReason: 'stop' });
    const resumed = await r.runtime.send(r.session(), '');
    expect(r.echoed).toEqual([2]);
    expect(resumed.decidedAwaitingResume).toBe(false);
  });

  it('a turn parked with approvals still undecided: decidedAwaitingResume false', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['echo', { n: 2 }, 'c2']]));
    const turn = await r.runtime.send(r.session(), 'Go');
    expect(turn.finishReason).toBe('awaiting_approval');
    expect(turn.pendingApprovals).toHaveLength(1);
    expect(turn.decidedAwaitingResume).toBe(false);
  });
});

describe('A2: a tool asked about on a step with no trusted offer needs a person for the whole resumed run', () => {
  it('a host step asks about a mode-UNGATED tool; the person denies; the continuation\'s call to it parks for a new approval, and approving runs it once', async () => {
    const r = new Rig();
    await r.session().thread().record([{ type: 'user', content: 'Go' }, r.hostStep('h1', 'free', 1, 'apr_h1')]);
    await recordApproval(r.session(), 'apr_h1', false);
    r.queue.push(r.calls([['free', { n: 2 }, 'f2']]));
    const resumed = await r.runtime.send(r.session(), '');

    expect(r.freed).toEqual([]);
    expect(resumed.finishReason).toBe('awaiting_approval');
    expect(resumed.pendingApprovals.map((approval) => approval.toolCallId)).toEqual(['f2']);
    const rows = await r.rows();
    const denied = rows.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).find((entry) => entry.tool_call_id === 'h1');
    expect(String(denied?.result)).not.toContain('free:');

    await recordApproval(r.session(), resumed.pendingApprovals[0]!.id, true);
    r.queue.push({ text: 'Done.', finishReason: 'stop' });
    const done = await r.runtime.send(r.session(), '');
    expect(done.finishReason).toBe('stop');
    expect(r.freed).toEqual([2]);
    everyCallAnswered(r);
  });

  it('the host ToolPolicy does not waive it: a host step asks about a gated tool the policy allows; the continuation\'s call parks', async () => {
    const r = new Rig();
    r.runtime.setToolPolicy(ToolPolicy.fromJson({ revision: 'r1', allow: [{ tool: 'echo' }, { tool: 'free' }], honor: true }));
    await r.session().thread().record([{ type: 'user', content: 'Go' }, r.hostStep('h1', 'echo', 1, 'apr_h1')]);
    await recordApproval(r.session(), 'apr_h1', false);
    r.queue.push(r.calls([['echo', { n: 2 }, 'e2']]));
    const resumed = await r.runtime.send(r.session(), '');

    expect(r.echoed).toEqual([]);
    expect(resumed.finishReason).toBe('awaiting_approval');
    expect(resumed.pendingApprovals.map((approval) => approval.toolCallId)).toEqual(['e2']);
  });

  it('an approval of a host request is refused; denied, it never runs, and the continuation\'s call to the same tool still parks', async () => {
    const r = new Rig();
    await r.session().thread().record([{ type: 'user', content: 'Go' }, r.hostStep('h1', 'free', 1, 'apr_h1')]);
    await expect(recordApproval(r.session(), 'apr_h1', true)).rejects.toMatchObject({ code: 'offer_probe_required' });
    expect(pendingApprovalIds(await r.rows())).toEqual(['apr_h1']);
    await recordApproval(r.session(), 'apr_h1', false);
    r.queue.push(r.calls([['free', { n: 2 }, 'f2']]));
    const resumed = await r.runtime.send(r.session(), '');

    expect(r.freed).toEqual([]);
    const h1 = (await r.rows()).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === 'h1');
    expect(h1.map((entry) => String(entry.result))).toEqual(['User denied tool execution']);
    expect(resumed.finishReason).toBe('awaiting_approval');
    expect(resumed.pendingApprovals.map((approval) => approval.toolCallId)).toEqual(['f2']);
  });

  it('control: a tool the host step did NOT ask about is not offered to the resumed run (round 17), so it never runs', async () => {
    const r = new Rig();
    await r.session().thread().record([{ type: 'user', content: 'Go' }, r.hostStep('h1', 'echo', 1, 'apr_h1')]);
    await recordApproval(r.session(), 'apr_h1', false);
    r.queue.push(r.calls([['free', { n: 2 }, 'f2']]));
    const outcome = await r.runtime.send(r.session(), '').then((response) => response.finishReason, code);
    // free is in the mode but not in the host step's requests, so it is not
    // offered to the resumed run at all (round 17's requested-tools-only
    // fallback): the call is refused and never runs. (Control: unchanged.)
    expect(r.freed).toEqual([]);
    expect(outcome).toBe('tool_not_available');
  });
});

describe('A6: the still-pending list is read only while the paused step is the step this response parked on', () => {
  it('a host step written while the turn\'s ungated call runs RE-USES the turn\'s approval id: the turn lists nothing, it is no longer its step', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['free', { n: 1 }, 'u1'], ['echo', { n: 2 }, 'c2']]));
    r.during.free = async () => {
      const rows = await r.rows();
      const ours = rows.flatMap((row) => (Array.isArray(row.tool_approval_requests) ? row.tool_approval_requests as JsonObject[] : []))
        .find((request) => request.tool_call_id === 'c2');
      await r.session().thread().record([r.hostStep('h9', 'echo', 9, String(ours?.approval_id))]);
    };
    const outer = await r.runtime.send(r.session(), 'Go');

    expect(outer.finishReason).not.toBe('awaiting_approval');
    expect(outer.pendingApprovals).toEqual([]);
    expect(r.echoed).toEqual([]);
  });
});

describe('A7: parked_elsewhere has two surfaces, RAISED and RETURNED', () => {
  it('RAISED: a newer step found waiting during the run, before its next model step: send() rejects with HarnessError parked_elsewhere', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['free', { n: 1 }, 'u1']]));
    r.during.free = async () => { await r.session().thread().record([r.hostStep('h9', 'echo', 9, 'apr_h9')]); };
    const error = await r.runtime.send(r.session(), 'Go').then(() => null, (failure: unknown) => failure);

    expect(error).toBeInstanceOf(HarnessError);
    expect((error as HarnessError).code).toBe('parked_elsewhere');
    expect(r.requests).toHaveLength(1);
  });

  it('RETURNED: the turn\'s own step stopped waiting while a newer step waits (decision 8): send() resolves with finishReason and stoppedBecause parked_elsewhere, no pending approvals', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['free', { n: 1 }, 'u1'], ['echo', { n: 2 }, 'c2']]));
    r.during.free = async () => { await r.session().thread().record([r.hostStep('h9', 'echo', 9, 'apr_h9')]); };
    const response = await r.runtime.send(r.session(), 'Go');

    expect(response.finishReason).toBe('parked_elsewhere');
    expect(response.stoppedBecause).toBe('parked_elsewhere');
    expect(response.pendingApprovals).toEqual([]);
    expect(response.decidedAwaitingResume).toBe(false);
  });
});

describe('A14: a decision, or a concurrent resume, in the window while the turn\'s ungated call runs', () => {
  async function ownApproval(r: Rig, callId: string): Promise<string> {
    const request = (await r.rows()).flatMap((row) => (Array.isArray(row.tool_approval_requests) ? row.tool_approval_requests as JsonObject[] : []))
      .find((candidate) => candidate.tool_call_id === callId);
    return String(request?.approval_id);
  }
  const outcomes = async (r: Rig, callId: string): Promise<string[]> => (await r.rows())
    .flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : []))
    .filter((entry) => entry.tool_call_id === callId).map((entry) => String(entry.result));

  it('a DENIAL recorded in the window leaves the turn awaiting approval (decided), and the resume records exactly one denial', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['free', { n: 1 }, 'u1'], ['echo', { n: 2 }, 'c2']]));
    r.during.free = async () => { await recordApproval(r.session(), await ownApproval(r, 'c2'), false, 'not now'); };
    const turn = await r.runtime.send(r.session(), 'Go');

    expect(turn.finishReason).toBe('awaiting_approval');
    expect(turn.pendingApprovals).toEqual([]);
    expect(turn.decidedAwaitingResume).toBe(true);

    await r.runtime.send(r.session(), '');
    expect(r.echoed).toEqual([]);
    const denied = await outcomes(r, 'c2');
    expect(denied).toHaveLength(1);
    expect(denied[0]).toContain('not now');
    everyCallAnswered(r);
  });

  it('a concurrent resume in the window is refused run_live while the turn is live; the step stays the turn\'s, and the next resume runs the approved call once', async () => {
    const r = new Rig();
    r.queue.push(r.calls([['free', { n: 1 }, 'u1'], ['echo', { n: 2 }, 'c2']]));
    let concurrent = '';
    r.during.free = async () => {
      await recordApproval(r.session(), await ownApproval(r, 'c2'), true);
      concurrent = await r.runtime.send(r.session(), '').then((response) => response.finishReason, code);
    };
    const turn = await r.runtime.send(r.session(), 'Go');

    expect(concurrent).toBe('run_live');
    expect(r.echoed).toEqual([]);
    expect(turn.finishReason).toBe('awaiting_approval');
    expect(turn.decidedAwaitingResume).toBe(true);

    await r.runtime.send(r.session(), '');
    expect(r.echoed).toEqual([2]);
    expect(await outcomes(r, 'c2')).toEqual(['ran:2']);
    everyCallAnswered(r);
  });
});

describe('A2 (PHP shape, F3): a denied or unanswered tool of a step with no trusted offer', () => {
  for (const echo of ['denied', 'unanswered'] as const) {
    it(`${echo}: its step refuses an approval alone; is offered for its resolution, answered as decided, and the continuation's call to it parks and never runs`, async () => {
      const r = new Rig();
      await r.session().thread().record([{ type: 'user', content: 'Go' }, {
        type: 'assistant', content: '', additional_content: {},
        tool_calls: [{ id: 'h1', name: 'free', arguments: { n: 1 } }, { id: 'h2', name: 'echo', arguments: { n: 2 } }],
        tool_approval_requests: [{ approval_id: 'apr_1', tool_call_id: 'h1', arguments_format: 1 }, { approval_id: 'apr_2', tool_call_id: 'h2', arguments_format: 1 }],
      }]);
      // A step with no offer record the harness can verify: an approval with
      // no denial beside it is refused, nothing recorded; in a batch with a
      // denial it is recorded as a denial, by policy.
      await expect(recordApproval(r.session(), 'apr_2', true)).rejects.toMatchObject({ code: 'offer_probe_required' });
      expect(pendingApprovalIds(await r.rows())).toEqual(['apr_1', 'apr_2']);
      if (echo === 'denied') await recordDecisions(r.session(), [{ approvalId: 'apr_1', approved: false }, { approvalId: 'apr_2', approved: true }]);
      else await recordApproval(r.session(), 'apr_2', false);
      r.queue.push(r.calls([['free', { n: 3 }, 'f3']]));
      const resumed = await r.runtime.send(r.session(), '');

      expect(r.echoed).toEqual([]);
      const h2 = (await r.rows()).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === 'h2');
      expect(h2.map((entry) => String(entry.result))).toEqual([echo === 'denied' ? 'Tool call was not run because its step has no offer record the harness can verify' : 'User denied tool execution']);
      expect(r.freed).toEqual([]);
      expect(r.requests[0]!.tools.map((tool) => tool.name).sort()).toEqual(['echo', 'free']);
      const h1 = (await r.rows()).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === 'h1');
      expect(h1.map((entry) => String(entry.result))).toEqual([echo === 'denied' ? 'User denied tool execution' : 'No approval response provided']);
      expect(resumed.finishReason).toBe('awaiting_approval');
      expect(resumed.pendingApprovals.map((approval) => approval.toolCallId)).toEqual(['f3']);
      everyCallAnswered(r);
    });
  }
});

describe('A9 (decided): the first stored result of a host step\'s ungated call stands; a host records its own result before any resume', () => {
  const sentFor = (request: LlmRequest, id: string): string | undefined => (request.messages as JsonObject[])
    .flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : []))
    .find((entry) => entry.tool_call_id === id)?.result as string | undefined;

  it('a host result recorded BEFORE the resume is the call\'s outcome and is sent (the step denied: a host step can only be denied)', async () => {
    const r = new Rig();
    await r.session().thread().record([{ type: 'user', content: 'Go' },
      { type: 'assistant', content: '', additional_content: {}, tool_calls: [{ id: 'u1', name: 'free', arguments: { n: 1 } }, { id: 'c2', name: 'echo', arguments: { n: 2 } }],
        tool_approval_requests: [{ approval_id: 'apr_h', tool_call_id: 'c2', arguments_format: 1 }] },
      { type: 'tool_result', tool_results: [{ tool_call_id: 'u1', tool_name: 'free', args: { n: 1 }, result: 'free:1 (host)' }] }]);
    // A host's step can only be denied: an approval of it is refused.
    await expect(recordApproval(r.session(), 'apr_h', true)).rejects.toMatchObject({ code: 'offer_probe_required' });
    await recordApproval(r.session(), 'apr_h', false);
    await r.runtime.send(r.session(), '');

    expect(r.freed).toEqual([]);
    expect(sentFor(r.requests.at(-1)!, 'u1')).toBe('free:1 (host)');
    everyCallAnswered(r);
  });

  it('a host result recorded AFTER the resume answered the call interrupted is not sent: the first stored result stands (the step denied: a host step can only be denied)', async () => {
    const r = new Rig();
    await r.session().thread().record([{ type: 'user', content: 'Go' },
      { type: 'assistant', content: '', additional_content: {}, tool_calls: [{ id: 'u1', name: 'free', arguments: { n: 1 } }, { id: 'c2', name: 'echo', arguments: { n: 2 } }],
        tool_approval_requests: [{ approval_id: 'apr_h', tool_call_id: 'c2', arguments_format: 1 }] }]);
    // A host's step can only be denied: an approval of it is refused.
    await expect(recordApproval(r.session(), 'apr_h', true)).rejects.toMatchObject({ code: 'offer_probe_required' });
    await recordApproval(r.session(), 'apr_h', false);
    await r.runtime.send(r.session(), '');
    expect(sentFor(r.requests.at(-1)!, 'u1')).toBe('Tool call was interrupted, it may have run');

    await r.session().thread().record([{ type: 'tool_result', tool_results: [{ tool_call_id: 'u1', tool_name: 'free', args: { n: 1 }, result: 'free:1 (host)' }] }]);
    await r.runtime.send(r.session(), 'Again.');
    expect(r.freed).toEqual([]);
    expect(sentFor(r.requests.at(-1)!, 'u1')).toBe('Tool call was interrupted, it may have run');
    everyCallAnswered(r);
  });
});

describe('thr-0055 tail: the open call of a host step at the tail of the thread', () => {
  const sentFor = (request: LlmRequest, id: string): string | undefined => (request.messages as JsonObject[])
    .flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : []))
    .find((entry) => entry.tool_call_id === id)?.result as string | undefined;
  const hostTail = async (r: Rig): Promise<void> => {
    await r.session().thread().record([{ type: 'user', content: 'Go' },
      { type: 'assistant', content: '', additional_content: {}, tool_calls: [{ id: 'h1', name: 'free', arguments: { n: 7 } }], tool_approval_requests: [] }]);
  };

  for (const [label, prompt, answer] of [
    ['a resume', '', 'Tool call was interrupted, it may have run'],
    ['a new message', 'Next.', 'Tool call was not run because a later step replaced it'],
  ] as const) {
    it(`${label} answers it in every request it sends ("${answer}"), and never runs it`, async () => {
      const r = new Rig();
      await hostTail(r);
      await r.runtime.send(r.session(), prompt);

      expect(r.freed).toEqual([]);
      expect(r.echoed).toEqual([]);
      expect(r.requests.length).toBeGreaterThan(0);
      for (const request of r.requests) expect(sentFor(request, 'h1')).toBe(answer);
      everyCallAnswered(r);
    });
  }
});
