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
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type RunStep,
  type Session,
} from '../src/index.js';

// A turn that brings a new message takes the session lock for the whole turn,
// as a resume of a parked run does: while one holds the session, the other
// waits up to the agent's lock_wait and is then refused session_locked. So a
// new message never runs beside a resume: it is answered once, by its own
// turn, after the resume ends; the approval it parks on is never voided by
// the resume's writes; a cancel of the resumed run reaches that run; and a
// resume that has recorded its decisions is never then refused run_live
// because a new message slipped in. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

/** Runs `hook` once, before the next lock taken on `key`, outside it. */
class HookedMemory extends MemorySessionStore {
  beforeLock: { key: string; run: () => Promise<void> } | null = null;
  /**
   * The next lock on this key is granted at once, as a store whose locks
   * expire grants it once the holder's lock_ttl has run out.
   */
  lapsed: string | null = null;
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttl?: number, wait?: number): Promise<T> {
    const hook = this.beforeLock !== null && this.beforeLock.key === key ? this.beforeLock : null;
    if (hook !== null) { this.beforeLock = null; await hook.run(); }
    if (this.lapsed === key) { this.lapsed = null; return await callback(); }
    return super.withLock(key, callback, ttl, wait);
  }
}

interface Gate { entered: Promise<void>; enter: () => void; released: Promise<void>; release: () => void }
function gate(): Gate {
  let enter!: () => void;
  let release!: () => void;
  const entered = new Promise<void>((resolve) => { enter = resolve; });
  const released = new Promise<void>((resolve) => { release = resolve; });
  return { entered, enter, released, release };
}

const sleep = (ms: number): Promise<void> => new Promise((resolve) => { setTimeout(resolve, ms); });
const codeOf = (error: unknown): string | undefined => (error as { code?: string } | null)?.code;

async function drain(stream: AsyncGenerator<RunStep, AgentResponse, undefined>): Promise<{ steps: RunStep[]; response: AgentResponse }> {
  const steps: RunStep[] = [];
  for (;;) {
    const next = await stream.next();
    if (next.done === true) return { steps, response: next.value };
    steps.push(next.value);
  }
}

const lastUser = (request: LlmRequest): string | null => {
  const users = request.messages.filter((row) => row.type === 'user');
  return users.length === 0 ? null : String(users[users.length - 1]!.content);
};
const mentions = (request: LlmRequest, text: string): boolean => request.messages.some((row) => row.type === 'user' && row.content === text);

type NewPath = 'send' | 'sendStructured' | 'streamSteps';
type ResumePath = 'streamDecision' | 'recordDecisions+send' | 'recordDecisions+streamSteps';
const RESUME_PATHS: ResumePath[] = ['streamDecision', 'recordDecisions+send', 'recordDecisions+streamSteps'];

function rig(lockWait: number, options: { newAsksGated?: boolean } = {}) {
  const ephemeral = new HookedMemory();
  const durable = new DurableMemory();
  const log: string[] = [];
  const requests: LlmRequest[] = [];
  const ran: string[] = [];
  const holds: { resume: Gate | null; fresh: Gate | null } = { resume: null, fresh: null };
  const runtime = new AgentRuntime({
    config: { lock_ttl: 60, lock_wait: lockWait },
    modes: new ModeRegistry({
      default: 'm',
      modes: { m: { system_prompt: 'S.', tools: ['gated', 'free'], max_steps: 6, requires_approval: ['gated'] } },
    }),
    tools: new ToolRegistry()
      .register({ name: 'gated', handle: (args: JsonObject) => { ran.push(`gated:${String(args.n)}`); return `gated ${String(args.n)}`; } })
      .register({ name: 'free', handle: () => { ran.push('free'); return 'free ran'; } }),
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      requests.push(request);
      const user = lastUser(request);
      const last = request.messages[request.messages.length - 1];
      if (user === 'NEW') {
        // The new message's own turn.
        if (last?.type === 'user') {
          log.push('new:model');
          if (holds.fresh !== null) { holds.fresh.enter(); await holds.fresh.released; }
          if (options.newAsksGated === true) return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c2', name: 'gated', arguments: { n: 2 } }] };
          return { text: 'new answer', finishReason: 'stop', structured: { answer: 'new answer' } };
        }
        log.push('new:after-tool');
        return { text: 'new done', finishReason: 'stop', structured: { answer: 'new done' } };
      }
      if (user === 'chat' && last?.type === 'user') return { text: 'hi', finishReason: 'stop' };
      if (last?.type === 'user') {
        log.push('go:model');
        return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'gated', arguments: { n: 1 } }] };
      }
      // The resume, after the approved call ran.
      log.push('resume:model');
      if (holds.resume !== null) { holds.resume.enter(); await holds.resume.released; }
      log.push('resume:answered');
      return { text: 'resumed', finishReason: 'stop', structured: { answer: 'resumed' } };
    },
  });
  const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  // Each call is another worker's own session object for the same address.
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('prompt-lock');

  const sendNew = async (path: NewPath): Promise<AgentResponse> => {
    if (path === 'send') return runtime.send(session(), 'NEW');
    if (path === 'sendStructured') return runtime.sendStructured(session(), 'NEW', { type: 'object' });
    return (await drain(runtime.streamSteps(session(), 'NEW'))).response;
  };
  const resume = async (path: ResumePath, approvalId: string): Promise<{ steps: RunStep[]; response: AgentResponse }> => {
    if (path === 'streamDecision') return drain(runtime.streamDecision(session(), [{ approvalId, approved: true }]));
    await recordDecisions(session(), [{ approvalId, approved: true }]);
    if (path === 'recordDecisions+streamSteps') return drain(runtime.streamSteps(session(), ''));
    return { steps: [], response: await runtime.send(session(), '') };
  };
  const park = async (): Promise<{ runId: string; approvalId: string }> => {
    const response = await runtime.send(session(), 'go');
    expect(response.pendingApprovals).toHaveLength(1);
    return { runId: response.runId, approvalId: response.pendingApprovals[0]!.id };
  };
  const newRequests = (): LlmRequest[] => requests.filter((request) => mentions(request, 'NEW'));

  return { ephemeral, durable, runtime, session, log, requests, ran, holds, sendNew, resume, park, newRequests };
}

describe('a new message waits for the turn that holds its session', () => {
  describe.each<ResumePath>(RESUME_PATHS)('while a resume (%s) is in flight', (resumePath) => {
    it.each<NewPath>(['send', 'sendStructured', 'streamSteps'])('%s("NEW") runs strictly after the resume, answered by one model step', async (newPath) => {
      const r = rig(5);
      const { runId, approvalId } = await r.park();
      r.holds.resume = gate();
      const resumed = r.resume(resumePath, approvalId);
      await r.holds.resume.entered;

      const fresh = r.sendNew(newPath);
      await sleep(60);
      // Nothing of the new message has reached a model while the resume holds the session.
      expect(r.newRequests()).toHaveLength(0);
      expect(r.log).not.toContain('new:model');
      // The run state still names the resume's run, running.
      const during = await r.session().run();
      expect(during?.status).toBe('running');

      r.holds.resume.release();
      const { response: resumedResponse } = await resumed;
      const response = await fresh;

      expect(resumedResponse.text).toBe('resumed');
      expect(during?.id).toBe(resumedResponse.runId);
      // A streamed decision continues the parked run under its own id.
      if (resumePath === 'streamDecision') expect(resumedResponse.runId).toBe(runId);
      expect(response.text).toBe('new answer');
      // One model step answered NEW, after the resume answered.
      expect(r.newRequests()).toHaveLength(1);
      expect(r.log).toEqual(['go:model', 'resume:model', 'resume:answered', 'new:model']);
      expect(r.ran).toEqual(['gated:1']);
      expect(response.runId).not.toBe(resumedResponse.runId);
      expect((await r.session().run())?.status).toBe('completed');
    });
  });

  describe.each<ResumePath>(RESUME_PATHS)('outcomes while a resume (%s) model step is in flight', (resumePath) => {
    const threadBytes = async (r: ReturnType<typeof rig>): Promise<string> => JSON.stringify((await r.session().thread().messages()).map((entry) => entry.message));

    it('(1) a new message waits lock_wait, then is refused session_locked, and nothing of it is written', async () => {
      const r = rig(1);
      const { approvalId } = await r.park();
      r.holds.resume = gate();
      const resumed = r.resume(resumePath, approvalId);
      await r.holds.resume.entered;
      const before = await threadBytes(r);
      const runBefore = JSON.stringify(await r.session().run());

      const started = Date.now();
      const error = await r.runtime.send(r.session(), 'NEW').then(() => null, (failure: unknown) => failure);
      const waited = Date.now() - started;

      expect(codeOf(error)).toBe('session_locked');
      expect(waited).toBeGreaterThanOrEqual(900);
      expect(r.newRequests()).toHaveLength(0);
      expect(await threadBytes(r)).toBe(before);
      expect(JSON.stringify(await r.session().run())).toBe(runBefore);

      r.holds.resume.release();
      expect((await resumed).response.text).toBe('resumed');
      expect(r.ran).toEqual(['gated:1']);
    });

    it('(2) the session lock lapses while the resume\'s run lease is live: a new message is refused run_live, and nothing of it is written', async () => {
      const r = rig(1);
      const { approvalId } = await r.park();
      r.holds.resume = gate();
      const resumed = r.resume(resumePath, approvalId);
      await r.holds.resume.entered;
      const before = await threadBytes(r);
      const runBefore = JSON.stringify(await r.session().run());

      r.ephemeral.lapsed = r.session().key();
      const error = await r.runtime.send(r.session(), 'NEW').then(() => null, (failure: unknown) => failure);

      expect(codeOf(error)).toBe('run_live');
      expect(r.newRequests()).toHaveLength(0);
      expect(await threadBytes(r)).toBe(before);
      expect(JSON.stringify(await r.session().run())).toBe(runBefore);

      r.holds.resume.release();
      expect((await resumed).response.text).toBe('resumed');
      expect(r.ran).toEqual(['gated:1']);
    });
  });

  it('with lock_wait 0, send("NEW") is refused session_locked at once while a resume holds the session, and records nothing', async () => {
    const r = rig(0);
    const { approvalId } = await r.park();
    r.holds.resume = gate();
    const resumed = r.resume('streamDecision', approvalId);
    await r.holds.resume.entered;

    const error = await r.runtime.send(r.session(), 'NEW').then(() => null, (failure: unknown) => failure);
    expect(codeOf(error)).toBe('session_locked');
    expect(r.newRequests()).toHaveLength(0);

    r.holds.resume.release();
    await resumed;
    const rows = (await r.session().thread().messages()).map((entry) => entry.message);
    expect(rows.some((row) => row.type === 'user' && row.content === 'NEW')).toBe(false);
  });

  it('and a resume waits for a new message that holds the session (lock_wait 0: refused session_locked, nothing recorded)', async () => {
    const r = rig(0);
    const { approvalId } = await r.park();
    r.holds.fresh = gate();
    const fresh = r.runtime.send(r.session(), 'NEW').then(() => null, (failure: unknown) => failure);
    await r.holds.fresh.entered;

    const error = await r.resume('streamDecision', approvalId).then(() => null, (failure: unknown) => failure);
    expect(codeOf(error)).toBe('session_locked');
    // The decision was not recorded: the approval is still the person's to answer.
    expect(await r.session().approvalStatus(approvalId)).not.toBe('approved');

    r.holds.fresh.release();
    await fresh;
  });

  it('a new message asking for a gated tool keeps its approval pending across the resume', async () => {
    const r = rig(5, { newAsksGated: true });
    const { approvalId } = await r.park();
    r.holds.resume = gate();
    const resumed = r.resume('streamDecision', approvalId);
    await r.holds.resume.entered;

    const fresh = r.runtime.send(r.session(), 'NEW');
    await sleep(60);
    r.holds.resume.release();
    await resumed;
    const parkedNew = await fresh;

    expect(parkedNew.pendingApprovals).toHaveLength(1);
    const second = parkedNew.pendingApprovals[0]!.id;
    // The person's later answer is still accepted, and the call runs once.
    await recordApproval(r.session(), second, true);
    const done = await r.runtime.send(r.session(), '');

    expect(done.text).toBe('new done');
    expect(r.ran).toEqual(['gated:1', 'gated:2']);
  });

  it('a new message asking for a gated tool keeps a denial stored as the denial', async () => {
    const r = rig(5, { newAsksGated: true });
    const { approvalId } = await r.park();
    r.holds.resume = gate();
    const resumed = r.resume('streamDecision', approvalId);
    await r.holds.resume.entered;

    const fresh = r.runtime.send(r.session(), 'NEW');
    await sleep(60);
    r.holds.resume.release();
    await resumed;
    const second = (await fresh).pendingApprovals[0]!.id;
    await recordApproval(r.session(), second, false, 'no thanks');
    await r.runtime.send(r.session(), '');

    const results = (await r.session().thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'tool_result')
      .flatMap((row) => row.tool_results as JsonObject[]).filter((entry) => entry.tool_call_id === 'c2');
    expect(results.map((entry) => entry.result)).toEqual(['no thanks']);
    expect(r.ran).toEqual(['gated:1']);
  });

  it('a cancel of the resumed run reaches it while a new message waits', async () => {
    const r = rig(5);
    const { runId, approvalId } = await r.park();
    r.holds.resume = gate();
    const resumed = r.resume('streamDecision', approvalId).then(() => null, (failure: unknown) => failure);
    await r.holds.resume.entered;

    const fresh = r.runtime.send(r.session(), 'NEW');
    await sleep(60);

    expect(await r.session().cancel(runId)).toBe('ok');
    r.holds.resume.release();
    expect(codeOf(await resumed)).toBe('run_cancelled');
    const response = await fresh;

    expect(response.text).toBe('new answer');
    expect(r.newRequests()).toHaveLength(1);
  });

  it('an empty-prompt turn with nothing parked (no session lock) in flight: a new message is refused run_live by its live run lease, and never runs beside it', async () => {
    const r = rig(5);
    // A finished first exchange, so the empty turn continues a conversation.
    await r.runtime.send(r.session(), 'chat');
    const before = r.newRequests().length;
    r.holds.resume = gate();
    // The thread ends in an answer: an empty prompt asks the model again, and
    // its request has no user row after the last answer (the 'resume' branch).
    const empty = r.runtime.send(r.session(), '');
    await r.holds.resume.entered;

    const error = await r.runtime.send(r.session(), 'NEW').then(() => null, (failure: unknown) => failure);
    expect(codeOf(error)).toBe('run_live');
    expect(r.newRequests()).toHaveLength(before);

    r.holds.resume.release();
    expect((await empty).text).toBe('resumed');
    const rows = (await r.session().thread().messages()).map((entry) => entry.message);
    expect(rows.some((row) => row.type === 'user' && row.content === 'NEW')).toBe(false);
  });

  it('a new message landing after the decisions are recorded waits: the resume runs to its end, never refused run_live', async () => {
    const r = rig(5);
    const { approvalId } = await r.park();
    r.holds.fresh = gate();
    let fresh: Promise<AgentResponse> | null = null;
    // Armed now: the first lease lock after this is the resume's own, taken
    // after its decisions are recorded.
    r.ephemeral.beforeLock = {
      key: `${r.session().key()}:lease-lock`,
      run: async () => {
        fresh = r.runtime.send(r.session(), 'NEW');
        await Promise.race([r.holds.fresh!.entered, sleep(100)]);
      },
    };

    const outcome = await r.resume('streamDecision', approvalId).then((value) => value, (failure: unknown) => failure);
    r.holds.fresh.release();

    expect(fresh).not.toBeNull();
    expect(codeOf(outcome)).toBeUndefined();
    const { steps, response } = outcome as { steps: RunStep[]; response: AgentResponse };
    expect(steps.filter((step) => step.type === 'decision_recorded')).toHaveLength(1);
    expect(steps.filter((step) => step.type === 'error')).toHaveLength(0);
    expect(response.text).toBe('resumed');
    expect(r.ran).toEqual(['gated:1']);
    expect((await fresh!).text).toBe('new answer');
    expect(r.log).toEqual(['go:model', 'resume:model', 'resume:answered', 'new:model']);
  });
});

describe('from inside a turn that brings a new message, on its own session', () => {
  function inside(during: (session: () => Session, runtime: AgentRuntime) => Promise<string>) {
    const ephemeral = new MemorySessionStore();
    const durable = new DurableMemory();
    const seen: { outcome: string | null; waitedMs: number } = { outcome: null, waitedMs: -1 };
    let step = 0;
    const holder: { runtime: AgentRuntime | null } = { runtime: null };
    const runtime = new AgentRuntime({
      config: { lock_ttl: 60, lock_wait: 1 },
      modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['gated', 'probe'], max_steps: 6, requires_approval: ['gated'] } } }),
      tools: new ToolRegistry()
        .register({ name: 'gated', handle: () => 'gated ran' })
        .register({ name: 'probe', handle: async () => {
          const started = Date.now();
          seen.outcome = await during(session, holder.runtime!);
          seen.waitedMs = Date.now() - started;
          return 'probed';
        } }),
      client: async (request: LlmRequest): Promise<LlmResponse> => {
        step += 1;
        const user = lastUser(request);
        const last = request.messages[request.messages.length - 1];
        if (user === 'go' && last?.type === 'user') return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'gated', arguments: {} }] };
        if (user === 'NEW' && last?.type === 'user') return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `p${step}`, name: 'probe', arguments: {} }] };
        return { text: 'done', finishReason: 'stop' };
      },
    });
    holder.runtime = runtime;
    const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
    const session = (): Session => harness.for({ type: 'User', id: 1 }).session('inside');
    return { runtime, session, seen };
  }

  it('a tool\'s send() on its own session waits lock_wait, then is refused session_locked, and writes nothing', async () => {
    const r = inside(async (session, runtime) => runtime.send(session(), 'from the tool').then(() => 'ran', (error: unknown) => codeOf(error) ?? 'threw'));
    const response = await r.runtime.send(r.session(), 'NEW');

    expect(response.text).toBe('done');
    expect(r.seen.outcome).toBe('session_locked');
    expect(r.seen.waitedMs).toBeGreaterThanOrEqual(900);
    expect(r.seen.waitedMs).toBeLessThan(5000);
    const rows = (await r.session().thread().messages()).map((entry) => entry.message);
    expect(rows.some((row) => row.type === 'user' && row.content === 'from the tool')).toBe(false);
  });

  it('a decision a tool records on its own session waits lock_wait, then is refused session_locked, and records nothing', async () => {
    let approvalId = '';
    const r = inside(async (session) => recordApproval(session(), approvalId, true).then(() => 'recorded', (error: unknown) => codeOf(error) ?? 'threw'));
    const parked = await r.runtime.send(r.session(), 'go');
    approvalId = parked.pendingApprovals[0]!.id;
    const before = (await r.session().thread().messages()).length;

    await r.runtime.send(r.session(), 'NEW');

    expect(r.seen.outcome).toBe('session_locked');
    expect(r.seen.waitedMs).toBeGreaterThanOrEqual(900);
    const rows = (await r.session().thread().messages()).map((entry) => entry.message).slice(before);
    expect(rows.flatMap((row) => (row.tool_approval_responses ?? []) as JsonObject[]).filter((entry) => entry.approval_id === approvalId && entry.approved === true)).toEqual([]);
  });
});
