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
import { PROVIDERS, body, unanswered } from './support/sent-requests.js';

// G-493 (round 18, fail closed; the reference's CarryHostStepWithoutOfferTest
// G-493 cases and ReviewRound18Test G-493 (b)): whether each call of a step
// that parks has a tool some source supplies is decided by the HARNESS at the
// park write and stored on that row (`harness_unsupplied`: the positions of
// the calls none supplies), inside the same leased write. A call it lists
// never runs: a resume answers it "not offered" and runs no handler, even once
// a person approved it and the tool was registered before the resume. A new
// message is accepted and supersedes the step. Nothing a host passes (a flag
// it claims, an offer it claims, a thread reached without its session) makes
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

function rig() {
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
  const harness = new PrismHarness({ drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime });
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
  it('the park write records which calls no source supplies: the host step\'s phantom call, by position', async () => {
    const r = rig();
    await r.session().thread().record([{ type: 'user', content: 'Weather?' }, hostStep()]);
    const step = (await r.session().thread().messages()).map(({ message }) => message).find((message) => message.type === 'assistant')!;
    expect(step[FLAG]).toEqual([0]);
  });

  for (const then of ['(i) a resume', '(ii) a new message'] as const) {
    it(`case B, ${then}: an approved call whose tool was registered only after its step parked is answered once and never runs`, async () => {
      const r = rig();
      await unsuppliedPark(r, (step) => r.session().thread().record([step]));
      const outcome = await r.runtime.send(r.session(), then === '(i) a resume' ? '' : 'Something else.').then((response) => response.finishReason, (error: { code?: string }) => String(error.code));

      expect(outcome).toBe('stop');
      expect(await outcomes(r.session(), 'h1')).toEqual([then === '(i) a resume' ? NOT_OFFERED : SUPERSEDED]);
      expect(r.ran).toEqual([]);
      everyCallAnswered(r.requests);
    });
  }

  for (const write of ['a claimed flag and a claimed offer', 'a thread reached without its session'] as const) {
    it(`(a) nothing a host passes makes an unsupplied-at-park call runnable: ${write}`, async () => {
      const r = rig();
      await unsuppliedPark(r, write === 'a claimed flag and a claimed offer'
        // The host claims the call was supplied, and claims an offer that names its tool.
        ? (step) => r.session().thread().record([{ ...step, [FLAG]: [], harness_tool_names: ['echo', 'phantom'], harness: true }])
        // The host reaches the thread without its session: nothing can tell it was supplied.
        : (step) => new Thread(r.durable as SessionStore, `${r.session().key()}:thread`).record([step]));
      await r.runtime.send(r.session(), '');

      expect(await outcomes(r.session(), 'h1')).toEqual([NOT_OFFERED]);
      expect(r.ran).toEqual([]);
    });
  }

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
    it(`(c) a legacy parked step stored without the flag keeps E2: ${registered ? 'run when its tool is supplied at the resume' : 'not offered when it is not'}`, async () => {
      const r = rig();
      // The thread as an earlier build stored it: no flag on the step.
      await r.durable.put(`${r.session().key()}:thread`, { messages: [
        { position: 1, message: { type: 'user', content: 'Weather?' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
        { position: 2, message: hostStep(), run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
      ] });
      await recordApproval(r.session(), 'apr_h', true);
      if (registered) r.registerPhantom();
      await r.runtime.send(r.session(), '');

      expect(r.ran).toEqual(registered ? ['phantom:Rome'] : []);
      expect(await outcomes(r.session(), 'h1')).toEqual([registered ? 'boo' : NOT_OFFERED]);
    });
  }

  it('a flag that is not a list of positions fails closed: every call of the step reads unsupplied', async () => {
    const r = rig();
    r.registerPhantom();
    await r.durable.put(`${r.session().key()}:thread`, { messages: [
      { position: 1, message: { type: 'user', content: 'Weather?' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
      { position: 2, message: hostStep({ [FLAG]: 'none' }), run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
    ] });
    await recordApproval(r.session(), 'apr_h', true);
    await r.runtime.send(r.session(), '');

    expect(r.ran).toEqual([]);
    expect(await outcomes(r.session(), 'h1')).toEqual([NOT_OFFERED]);
  });
});
