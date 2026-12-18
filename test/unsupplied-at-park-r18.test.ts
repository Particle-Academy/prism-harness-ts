import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  Thread,
  ToolRegistry,
  recordApproval,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
  type SessionStore,
} from '../src/index.js';
import { pendingApprovalIds } from '../src/thread-rows.js';
import { PROVIDERS, body, unanswered } from './support/sent-requests.js';
import { parkAsRuntime } from './support/run-own-rows.js';

// G-493 (round 18, fail closed; the reference's CarryHostStepWithoutOfferTest
// G-493 cases and ReviewRound18Test G-493 (b)): whether each call of a step
// that parks has a tool some source supplies is decided by the HARNESS at the
// park write and stored on that row (`harness_unsupplied`: the identities of
// the calls none supplies), inside the same leased write. A call it lists
// never runs: a resume answers it "not offered" and runs no handler, even once
// a person approved it and the tool was registered before the resume. A new
// message is accepted and supersedes the step. Nothing a host passes (a flag
// it claims, an offer it claims) makes
// such a call runnable. A step stored without the flag (an earlier build)
// keeps E2: read by the offer at the resume. Offline; stores in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const NOT_OFFERED = 'Tool call was not run because its tool is not offered';
const SUPERSEDED = 'Tool call was not run because a later step replaced it';
const FLAG = 'harness_unsupplied';

type Hook = (() => Promise<void>) | null;

class Store extends MemorySessionStore {
  hook: Hook = null;
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async putIfLease(...args: Parameters<MemorySessionStore['putIfLease']>): Promise<boolean> {
    const hook = this.hook; this.hook = null; if (hook !== null) await hook();
    return super.putIfLease(...args);
  }
}

function rig(registered = true) {
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const queue: LlmResponse[] = [];
  let onModel: (() => void) | null = null;
  const tools = new ToolRegistry().register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(`echo:${String(args.n)}`); return 'ok'; } });
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'work', modes: { work: { system_prompt: 'Work.', tools: ['echo', 'phantom'], max_steps: 6, requires_approval: ['echo', 'phantom'] } } }),
    tools,
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      const hook = onModel; onModel = null; hook?.();
      return queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
    },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const durable = new Store('durable');
  const ephemeral = new Store('volatile');
  const harness = new PrismHarness({ drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, ...(registered ? { runtime } : {}) });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
  const registerPhantom = (): void => { tools.register({ name: 'phantom', handle: async (args: JsonObject) => { ran.push(`phantom:${String(args.city)}`); return 'boo'; } }); };
  return { ran, requests, queue, tools, session, runtime, durable, ephemeral, registerPhantom, onModel: (hook: () => void) => { onModel = hook; } };
}

const hostStep = (extra: JsonObject = {}): JsonObject => ({
  type: 'assistant', content: '', additional_content: {},
  tool_calls: [{ id: 'h1', name: 'phantom', arguments: { city: 'Rome' } }],
  tool_approval_requests: [{ approval_id: 'apr_h', tool_call_id: 'h1', arguments_format: 1 }],
  ...extra,
});

async function outcomes(session: Session, id: string): Promise<string[]> {
  return (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : []))
    .filter((entry) => entry.tool_call_id === id).map((entry) => String(entry.result));
}

function everyCallAnswered(requests: readonly LlmRequest[]): void {
  for (const request of requests) for (const provider of PROVIDERS) expect(unanswered(provider, body(provider, request.messages as JsonObject[])), provider).toEqual([]);
}

/** Park a host step asking about `phantom` (listed, no source supplies it), approve it with no resume, then register `phantom`. */
async function unsuppliedPark(r: ReturnType<typeof rig>, write: (step: JsonObject) => Promise<unknown>): Promise<void> {
  await r.session().thread().record([{ type: 'user', content: 'Weather?' }]);
  await write(hostStep());
  await recordApproval(r.session(), 'apr_h', true);
  r.registerPhantom();
}

describe('G-493: a call whose tool no source supplied when its step parked never runs (fail closed)', () => {
  it('the park write records which calls no source supplies by identity (call id and approval id), never by position', async () => {
    const r = rig();
    await r.session().thread().record([{ type: 'user', content: 'Weather?' }, hostStep()]);
    const step = (await r.session().thread().messages()).map(({ message }) => message).find((message) => message.type === 'assistant')!;
    expect(step[FLAG]).toEqual([{ tool_call_id: 'h1', approval_id: 'apr_h' }]);
  });

  it('a parking step recorded with no runtime to ask what is offered is recorded, and can only be denied', async () => {
    for (const write of ['a harness with no runtime registered', 'a thread reached without its session'] as const) {
      const r = rig(false);
      await r.session().thread().record([{ type: 'user', content: 'Weather?' }]);
      const thread = write === 'a harness with no runtime registered' ? r.session().thread() : new Thread(r.durable as SessionStore, `${r.session().key()}:thread`);
      const recorded = await thread.record([hostStep()]).then(() => 'recorded', (error: { code?: string }) => String(error.code));

      expect(recorded, write).toBe('recorded');
      expect(pendingApprovalIds(await r.session().thread().readerRows()), write).toEqual(['apr_h']);
      // A host's step: an approval of it is refused, nothing recorded.
      await expect(recordApproval(r.session(), 'apr_h', true), write).rejects.toMatchObject({ code: 'offer_probe_required' });
      await recordApproval(r.session(), 'apr_h', false);
      r.registerPhantom();
      await r.runtime.send(r.session(), '');
      expect(r.ran, write).toEqual([]);
      expect(await outcomes(r.session(), 'h1'), write).toEqual(['User denied tool execution']);
    }
  });

  it('a session a runtime serves records the flag even when its harness registered none', async () => {
    const r = rig(false);
    const session = r.session();
    await r.runtime.send(session, 'Hi');
    await session.thread().record([hostStep()]);
    const step = (await session.thread().messages()).map(({ message }) => message).find((message) => message.type === 'assistant' && Array.isArray(message.tool_calls) && message.tool_calls.length > 0)!;
    expect(step[FLAG]).toEqual([{ tool_call_id: 'h1', approval_id: 'apr_h' }]);
  });

  it('keyed by identity: a step [an exact copy of an earlier answered call, a later call to an unsupplied tool] never runs the later call once its tool is registered and approved', async () => {
    const r = rig();
    const copy = { id: 'c1', name: 'echo', arguments: { n: 1 } };
    await parkAsRuntime(r.session(), [
      { type: 'user', content: 'Weather?' },
      { type: 'assistant', content: '', additional_content: {}, tool_calls: [copy], tool_approval_requests: [{ approval_id: 'apr_c1', tool_call_id: 'c1', arguments_format: 1 }] },
      { type: 'tool_result', tool_results: [{ tool_call_id: 'c1', tool_name: 'echo', args: { n: 1 }, result: 'ok', tool_call_result_id: null, artifacts: [] }],
        tool_approval_responses: [{ approval_id: 'apr_c1', approved: true, reason: null }] },
      { type: 'assistant', content: '', additional_content: {},
        tool_calls: [copy, { id: 'l1', name: 'phantom', arguments: { city: 'Rome' } }],
        tool_approval_requests: [{ approval_id: 'apr_l', tool_call_id: 'l1', arguments_format: 1 }] },
    ], ['echo']);
    r.registerPhantom();
    await recordApproval(r.session(), 'apr_l', true);
    await r.runtime.send(r.session(), '');

    expect(r.ran).toEqual([]);
    expect(await outcomes(r.session(), 'l1')).toEqual([NOT_OFFERED]);
  });

  for (const then of ['(i) a resume', '(ii) a new message'] as const) {
    it(`case B, ${then}: an approved call whose tool was registered only after its step parked is answered once and never runs`, async () => {
      const r = rig();
      await unsuppliedPark(r, (step) => parkAsRuntime(r.session(), [step], ['echo']));
      const outcome = await r.runtime.send(r.session(), then === '(i) a resume' ? '' : 'Something else.').then((response) => response.finishReason, (error: { code?: string }) => String(error.code));

      expect(outcome).toBe('stop');
      expect(await outcomes(r.session(), 'h1')).toEqual([then === '(i) a resume' ? NOT_OFFERED : SUPERSEDED]);
      expect(r.ran).toEqual([]);
      everyCallAnswered(r.requests);
    });
  }

  it('(a) nothing a host passes makes an unsupplied-at-park call runnable: a claimed flag and a claimed offer; its approval is refused and it can only be denied', async () => {
    const r = rig();
    // The host claims the call was supplied, and claims an offer that names its tool.
    await r.session().thread().record([{ type: 'user', content: 'Weather?' }]);
    await r.session().thread().record([{ ...hostStep(), [FLAG]: [], harness_tool_names: ['echo', 'phantom'], harness: true }]);
    // A host's step: an approval of it is refused, nothing recorded.
    await expect(recordApproval(r.session(), 'apr_h', true)).rejects.toMatchObject({ code: 'offer_probe_required' });
    expect(pendingApprovalIds(await r.session().thread().readerRows())).toEqual(['apr_h']);
    r.registerPhantom();
    await recordApproval(r.session(), 'apr_h', false);
    await r.runtime.send(r.session(), '');

    expect(await outcomes(r.session(), 'h1')).toEqual([NOT_OFFERED]);
    expect(r.ran).toEqual([]);
  });

  it('(a) a host row that parks nothing keeps no flag it claims', async () => {
    const r = rig();
    await r.session().thread().record([{ type: 'user', content: 'Hi', [FLAG]: [] }]);
    const row = (await r.session().thread().messages())[0]!.message;
    expect(Object.hasOwn(row, FLAG)).toBe(false);
  });

  for (const lapses of [false, true]) {
    it(`(b) the flag is written only with the leased park write: ${lapses ? 'a parker whose lease lapses as it writes stores no flag and no pending approval' : 'a held lease stores it, listing no position for a supplied tool'}`, async () => {
      const r = rig();
      r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'e1', name: 'echo', arguments: { n: 1 } }] });
      if (lapses) {
        // Armed when the model answers: the next leased write is the park
        // row, and another worker takes the lease inside it.
        r.onModel(() => {
          r.durable.hook = async () => {
            const leaseKey = `${r.session().key()}:lease`;
            await r.ephemeral.put(leaseKey, { ...((await r.ephemeral.get(leaseKey)) ?? {}), token: 'b'.repeat(32) });
            await r.durable.put(`${r.session().key()}:lease-mirror`, { token: 'b'.repeat(32) });
          };
        });
      }
      const parked = await r.runtime.send(r.session(), 'go').then((response) => response.finishReason, (error: { code?: string }) => String(error.code));
      const flagged = (await r.session().thread().messages()).map(({ message }) => message).filter((message) => Object.hasOwn(message, FLAG));

      expect(parked).toBe(lapses ? 'session_lock_lost' : 'awaiting_approval');
      expect(flagged).toHaveLength(lapses ? 0 : 1);
      if (!lapses) expect(flagged[0]![FLAG]).toEqual([]);
      expect(r.ran).toEqual([]);
    });
  }

  for (const registered of [true, false]) {
    it(`(c) a legacy parked step stored without the flag refuses an approval and can only be denied (${registered ? 'its tool supplied at the resume' : 'its tool not supplied'})`, async () => {
      const r = rig();
      // The thread as an earlier build stored it: no flag on the step.
      await r.durable.put(`${r.session().key()}:thread`, { messages: [
        { position: 1, message: { type: 'user', content: 'Weather?' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
        { position: 2, message: hostStep(), run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
      ] });
      await expect(recordApproval(r.session(), 'apr_h', true)).rejects.toMatchObject({ code: 'offer_probe_required' });
      expect(pendingApprovalIds(await r.session().thread().readerRows())).toEqual(['apr_h']);
      if (registered) r.registerPhantom();
      await expect(r.runtime.send(r.session(), '')).rejects.toMatchObject({ code: 'offer_probe_required' });
      expect(await outcomes(r.session(), 'h1')).toEqual([]);
      await recordApproval(r.session(), 'apr_h', false);
      await r.runtime.send(r.session(), '');

      expect(r.ran).toEqual([]);
      // Denied, it is answered once: by its denial, or "not offered" when no
      // source supplies its tool at the resume (that answer comes first).
      expect(await outcomes(r.session(), 'h1')).toEqual([registered ? 'User denied tool execution' : NOT_OFFERED]);
    });
  }

  it('an entry of tool_calls that is no call (a string, null, a number) is named by no flag: a served call sharing its empty id is not unsupplied', async () => {
    const r = rig();
    await parkAsRuntime(r.session(), [{ type: 'user', content: 'Weather?' }, hostStep({
      tool_calls: ['x', { id: '', name: 'echo', arguments: { n: 1 } }, null, 3, { id: 'h1', name: 'phantom', arguments: { city: 'Rome' } }],
      tool_approval_requests: [{ approval_id: 'apr_e', tool_call_id: '', arguments_format: 1 }, { approval_id: 'apr_h', tool_call_id: 'h1', arguments_format: 1 }],
    })], ['echo']);
    const step = (await r.session().thread().messages()).map(({ message }) => message).find((message) => message.type === 'assistant')!;
    expect(step[FLAG]).toEqual([{ tool_call_id: 'h1', approval_id: 'apr_h' }]);

    // The served call keeps its own decision (here a denial), not "not offered".
    await recordApproval(r.session(), 'apr_e', false, 'not today');
    await recordApproval(r.session(), 'apr_h', true);
    await r.runtime.send(r.session(), '');
    expect(r.ran).toEqual([]);
    const served = await outcomes(r.session(), '');
    expect(served).toHaveLength(1);
    expect(served[0]).toContain('not today');
    expect(await outcomes(r.session(), 'h1')).toEqual([NOT_OFFERED]);
  });

  it('a flag that is not a list of call identities (a position, here) fails closed: its approval is refused, and once denied every call of the step reads unsupplied', async () => {
    const r = rig();
    r.registerPhantom();
    await r.durable.put(`${r.session().key()}:thread`, { messages: [
      { position: 1, message: { type: 'user', content: 'Weather?' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
      { position: 2, message: hostStep({ [FLAG]: [0] }), run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
    ] });
    // A raw row: an approval of it is refused, nothing recorded; it can only be denied.
    await expect(recordApproval(r.session(), 'apr_h', true)).rejects.toMatchObject({ code: 'offer_probe_required' });
    expect(pendingApprovalIds(await r.session().thread().readerRows())).toEqual(['apr_h']);
    await recordApproval(r.session(), 'apr_h', false);
    await r.runtime.send(r.session(), '');

    expect(r.ran).toEqual([]);
    expect(await outcomes(r.session(), 'h1')).toEqual([NOT_OFFERED]);
  });
});
