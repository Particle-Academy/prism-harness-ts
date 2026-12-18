import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// G-387 round 18, A1 (G-414) and A10: a turn holds a RUN LEASE in the
// session's lock store, at "<sessionKey>:lease" (the key the run reaper bumps,
// G-391.5), taken when the run begins and renewed before every model step and
// every tool call on the runtime's injected clock. Every row the runtime
// writes as the run's OWN proves, inside the thread write, that the lease is
// still the one the run took; when it is not, nothing of that write is stored
// and the run fails with session_lock_lost, with no failure cleanup. A resume
// while another run on the session still holds an unexpired lease writes
// nothing and is refused with run_live. Host writes are never fenced.
// Offline; every store is in memory; the clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const TTL = 5;
const INTERRUPTED = 'Tool call was interrupted, it may have run';
const LOST = 'session_lock_lost: the harness run no longer owns the session lock.';

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

/** A host lock store whose locks EXPIRE after ttlSeconds on the test clock, as the interface allows. */
class ExpiringLocks extends Store {
  #held = new Map<string, { until: number; token: number }>();
  #next = 0;
  constructor(private readonly clock: { now: number }) { super('volatile'); }
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds = 10, waitSeconds = 5): Promise<T> {
    // Waits up to waitSeconds of REAL time for a holder to finish (the clock only expires locks).
    const deadline = Date.now() + waitSeconds * 1000;
    for (;;) {
      const current = this.#held.get(key);
      if (current === undefined || current.until <= this.clock.now) break;
      if (Date.now() >= deadline) throw Object.assign(new Error('The session is locked (test driver).'), { code: 'session_locked' });
      await new Promise((resolve) => setTimeout(resolve, 5));
    }
    const token = ++this.#next;
    this.#held.set(key, { until: this.clock.now + ttlSeconds, token });
    try {
      return await callback();
    } finally {
      if (this.#held.get(key)?.token === token) this.#held.delete(key);
    }
  }
}

interface Worker { runtime: AgentRuntime; session: () => Session; requests: LlmRequest[]; queue: LlmResponse[] }

/** Two workers (two runtimes, two Session objects) on one session, sharing the stores and one clock. */
function rig(gated: boolean) {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new ExpiringLocks(clock);
  // A's write of its result row (inside the thread lock, past the fence) runs hooks.onWrite once.
  const durable = new (class extends Store {
    override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
      const hook = hooks.onWrite;
      if (hook !== null && key.endsWith(':thread') && JSON.stringify(payload).includes('"quick"') && JSON.stringify(payload).includes('"tool_results":[{')) {
        hooks.onWrite = null;
        await hook();
      }
      return super.put(key, payload, ttl);
    }
  })('durable');
  const runs: string[] = [];
  const during: Record<string, (() => Promise<void>) | null> = { slow: null, quick: null };
  const hooks: { onRequest: (() => void) | null; onWrite: (() => Promise<void>) | null } = { onRequest: null, onWrite: null };
  const make = (name: string): Worker => {
    const requests: LlmRequest[] = [];
    const queue: LlmResponse[] = [];
    const runtime: AgentRuntime = new AgentRuntime({
      clock: () => clock.now,
      config: { lock_ttl: TTL, lock_wait: 0 },
      modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['slow', 'quick'], max_steps: 6, requires_approval: gated ? ['slow'] : [] } } }),
      tools: new ToolRegistry()
        .register({ name: 'slow', handle: async (args: JsonObject) => {
          runs.push(`${name}:${String(args.n)}`);
          const hook = during.slow;
          during.slow = null;
          if (hook !== null) await hook();
          return `slow:${String(args.n)}`;
        } })
        .register({ name: 'quick', handle: async (args: JsonObject) => {
          runs.push(`${name}:quick:${String(args.n)}`);
          const hook = during.quick;
          during.quick = null;
          if (hook !== null) await hook();
          return 'quick';
        } }),
      client: async (request: LlmRequest): Promise<LlmResponse> => {
        requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
        if (name === 'A') hooks.onRequest?.();
        return queue.shift() ?? { text: `${name} done`, finishReason: 'stop' };
      },
    } as ConstructorParameters<typeof AgentRuntime>[0]);
    const session = () => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
      .for({ type: 'User', id: 1 }).session('lease');
    return { runtime, session, requests, queue };
  };
  return {
    a: make('A'), b: make('B'), runs, clock, ephemeral, hooks,
    during: (hook: () => Promise<void>, tool: 'slow' | 'quick' = 'slow') => { during[tool] = hook; },
  };
}

async function stored(session: Session, id: string): Promise<string[]> {
  return (await session.thread().messages())
    .flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : []))
    .filter((entry) => entry.tool_call_id === id)
    .map((entry) => String(entry.result));
}

/** The tool calls in a request whose step is not followed directly by a result row answering them. */
function unanswered(request: LlmRequest): string[] {
  const rows = request.messages as JsonObject[];
  return rows.flatMap((row, at) => {
    if (row.type !== 'assistant' || !Array.isArray(row.tool_calls) || row.tool_calls.length === 0) return [];
    const next = rows[at + 1];
    const answered = new Set(next?.type === 'tool_result' ? (next.tool_results as JsonObject[]).map((entry) => entry.tool_call_id) : []);
    return (row.tool_calls as JsonObject[]).map((call) => String(call.id)).filter((id) => !answered.has(id));
  });
}

function answerIn(request: LlmRequest, id: string): string | undefined {
  const rows = request.messages as JsonObject[];
  const step = rows.findIndex((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).some((call) => call.id === id));
  const next = rows[step + 1];
  return next?.type === 'tool_result' ? String((next.tool_results as JsonObject[]).find((entry) => entry.tool_call_id === id)?.result) : undefined;
}

async function code(promise: Promise<unknown>): Promise<string> {
  return promise.then(() => 'ok', (error: unknown) => String((error as { code?: string }).code));
}

describe('A1 / G-414: the turn\'s own writes are fenced by the run lease', () => {
  it('the error has the reference\'s code and text', () => {
    const error = HarnessError.sessionLockLost();
    expect(error.code).toBe('session_lock_lost');
    expect(error.message).toBe(LOST);
  });

  it('an approved call outlives the lease and B resumes: A stores nothing more and fails session_lock_lost; the call ran once and reads interrupted, its one outcome', async () => {
    const w = rig(true);
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'slow', arguments: { n: 1 } }] });
    const parked = await w.a.runtime.send(w.a.session(), 'go');
    await recordApproval(w.a.session(), parked.pendingApprovals[0]!.id, true);
    let bOutcome = '';
    w.b.queue.push({ text: 'B saw it', finishReason: 'stop' });
    w.during(async () => {
      w.clock.now += TTL + 5;
      bOutcome = await w.b.runtime.send(w.b.session(), '').then((r) => r.finishReason, (e: unknown) => `err:${String((e as { code?: string }).code)}`);
    });
    const failure = await w.a.runtime.send(w.a.session(), '').then(() => null, (error: unknown) => error as HarnessError);

    expect(failure?.code).toBe('session_lock_lost');
    expect(failure?.message).toBe(LOST);
    expect(bOutcome).toBe('stop');
    expect(w.runs).toEqual(['A:1']);
    // No stored result: the started row is its one outcome, read and sent as interrupted.
    expect(await stored(w.a.session(), 'A1')).toEqual([]);
    expect(answerIn(w.b.requests.at(-1)!, 'A1')).toBe(INTERRUPTED);
    const after = (await w.a.session().thread().messages()).map(({ message }) => message);
    expect(after.at(-1)).toMatchObject({ type: 'assistant', content: 'B saw it' });
    // A later request reads it interrupted too, and every request answers every call.
    w.b.queue.push({ text: 'again', finishReason: 'stop' });
    await w.b.runtime.send(w.b.session(), 'and now?');
    expect(answerIn(w.b.requests.at(-1)!, 'A1')).toBe(INTERRUPTED);
    expect([...w.a.requests, ...w.b.requests].flatMap(unanswered)).toEqual([]);
  });

  it('an ungated call outlives the lease while B sends a new message: A stores no result and no reply after B\'s turn', async () => {
    const w = rig(false);
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'slow', arguments: { n: 1 } }] });
    w.b.queue.push({ text: 'B answer', finishReason: 'stop' });
    let bOutcome = '';
    w.during(async () => {
      w.clock.now += TTL + 5;
      bOutcome = await w.b.runtime.send(w.b.session(), 'from B').then((r) => r.finishReason, (e: unknown) => `err:${String((e as { code?: string }).code)}`);
    });
    expect(await code(w.a.runtime.send(w.a.session(), 'go'))).toBe('session_lock_lost');

    expect(bOutcome).toBe('stop');
    expect(w.runs).toEqual(['A:1']);
    expect(await stored(w.a.session(), 'A1')).toEqual([]);
    const after = (await w.a.session().thread().messages()).map(({ message }) => message);
    expect(after.at(-1)).toMatchObject({ type: 'assistant', content: 'B answer' });
    expect(after.some((row) => row.type === 'assistant' && row.content === 'A done')).toBe(false);
    expect([...w.a.requests, ...w.b.requests].flatMap(unanswered)).toEqual([]);
  });

  it('a run whose lease was bumped (the reaper\'s fence) writes no row and no failure state of its own', async () => {
    const w = rig(false);
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'slow', arguments: { n: 1 } }] });
    w.during(async () => {
      const key = `${w.a.session().key()}:lease`;
      expect((await w.ephemeral.get(key))?.token).toMatch(/^[0-9a-f]{32}$/);
      await w.ephemeral.put(key, { token: 'f'.repeat(32) });
    });
    const before = await w.a.session().run();
    expect(before).toBeNull();
    expect(await code(w.a.runtime.send(w.a.session(), 'go'))).toBe('session_lock_lost');
    expect(await stored(w.a.session(), 'A1')).toEqual([]);
    // No ordinary failure cleanup: the run is not marked failed by the run that lost its lease.
    expect((await w.a.session().run())?.status).toBe('running');
    // The reaper's record is left as it wrote it.
    expect(await w.ephemeral.get(`${w.a.session().key()}:lease`)).toEqual({ token: 'f'.repeat(32) });
  });

  it('a host write is never fenced: the host records while the run\'s lease is lost', async () => {
    const w = rig(false);
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'slow', arguments: { n: 1 } }] });
    w.during(async () => {
      await w.ephemeral.put(`${w.a.session().key()}:lease`, { token: 'e'.repeat(32) });
      await w.a.session().thread().record([{ type: 'user', content: 'host note' }]);
    });
    expect(await code(w.a.runtime.send(w.a.session(), 'go'))).toBe('session_lock_lost');
    const rows = (await w.a.session().thread().messages()).map(({ message }) => message);
    expect(rows.at(-1)).toMatchObject({ type: 'user', content: 'host note' });
  });

  it('a run renewed before every model step and tool call keeps its lease past one TTL in all', async () => {
    const w = rig(false);
    // Three steps, each well inside the TTL, together well past it.
    w.a.queue.push(
      { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'q1', name: 'quick', arguments: { n: 1 } }] },
      { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'q2', name: 'quick', arguments: { n: 2 } }] },
      { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'q3', name: 'quick', arguments: { n: 3 } }] },
    );
    let step = 0;
    // Advance the clock 3 s on every model request; a call to quick on the second step lets B try to resume.
    w.hooks.onRequest = () => { step += 1; w.clock.now += 3; };
    let bOutcome = '';
    w.during(async () => { bOutcome = await code(w.b.runtime.send(w.b.session(), '')); }, 'quick');
    const response = await w.a.runtime.send(w.a.session(), 'go');
    expect(response.finishReason).toBe('stop');
    expect(step).toBe(4);
    expect(w.runs).toEqual(['A:quick:1', 'A:quick:2', 'A:quick:3']);
    expect(await stored(w.a.session(), 'q3')).toEqual(['quick']);
    // Renewed: still live when B tried, though more than one TTL had passed since the run began.
    expect(bOutcome).toBe('run_live');
  });
});

describe('A10: a resume while another run on the session holds an unexpired lease is refused run_live', () => {
  it('a second Session object\'s resume during a live run writes nothing and is refused; the live run ends as it would alone', async () => {
    const w = rig(true);
    // A's step: a gated call (parks) and an ungated quick call whose run resumes
    // the session through B's runtime and a fresh Session object.
    let second = '';
    let rowsDuring = -1;
    let rowsAfterSecond = -1;
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'slow', arguments: { n: 1 } }, { id: 'c2', name: 'quick', arguments: { n: 2 } }] });
    w.during(async () => {
      rowsDuring = (await w.b.session().thread().messages()).length;
      second = await code(w.b.runtime.send(w.b.session(), ''));
      rowsAfterSecond = (await w.b.session().thread().messages()).length;
    }, 'quick');
    const sessionA = w.a.session();
    const outer = await w.a.runtime.send(sessionA, 'go');

    // The live run's turn holds the session lock (a new message takes it for
    // its whole turn), so the resume is refused at the lock, before the lease.
    expect(second).toBe('session_locked');
    expect(rowsAfterSecond).toBe(rowsDuring);
    // The live run parked on its own gated call, undisturbed: c1 was not answered "No approval response provided".
    expect(outer.finishReason).toBe('awaiting_approval');
    expect(outer.pendingApprovals.map((approval) => approval.toolCallId)).toEqual(['c1']);
    expect(await stored(sessionA, 'c1')).toEqual([]);
    expect(await stored(sessionA, 'c2')).toEqual(['quick']);
  });

  it('after the live run\'s lease lapses on the clock, the resume proceeds as before', async () => {
    // A resume with nothing parked takes no session lock: only the live run's lease keeps it out.
    const w = rig(false);
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'slow', arguments: { n: 1 } }] });
    let bOutcome = '';
    w.during(async () => {
      bOutcome = await code(w.b.runtime.send(w.b.session(), ''));
      w.clock.now += TTL + 1;
      bOutcome += `,${await code(w.b.runtime.send(w.b.session(), ''))}`;
    });
    expect(await code(w.a.runtime.send(w.a.session(), 'go'))).toBe('session_lock_lost');
    expect(bOutcome).toBe('run_live,ok');
    expect(w.runs).toEqual(['A:1']);
    expect(await stored(w.a.session(), 'A1')).toEqual([]);
  });

  it('a new message during a live run waits for the turn that holds the session: with lock_wait 0 it is refused session_locked, writing nothing, and the live run ends as it would alone', async () => {
    const w = rig(false);
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'slow', arguments: { n: 1 } }] });
    w.b.queue.push({ text: 'B answer', finishReason: 'stop' });
    let bOutcome = '';
    let rowsDuring = -1;
    let rowsAfter = -1;
    w.during(async () => {
      rowsDuring = (await w.b.session().thread().messages()).length;
      bOutcome = await code(w.b.runtime.send(w.b.session(), 'from B'));
      rowsAfter = (await w.b.session().thread().messages()).length;
    });
    const response = await w.a.runtime.send(w.a.session(), 'go');
    expect(bOutcome).toBe('session_locked');
    expect(rowsAfter).toBe(rowsDuring);
    expect(w.b.requests).toHaveLength(0);
    expect(response.finishReason).toBe('stop');
    expect(await stored(w.a.session(), 'A1')).toEqual(['slow:1']);
  });

  it('a lease ends with the turn that took it: a later resume is not refused', async () => {
    const w = rig(true);
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'slow', arguments: { n: 1 } }] });
    await w.a.runtime.send(w.a.session(), 'go');
    expect(await code(w.b.runtime.send(w.b.session(), ''))).toBe('ok');
  });
});

describe('the fence and a takeover are one order (security review)', () => {
  it('a takeover waits for a run\'s own write already past its fence: the lease never changes hands in the middle of that write', async () => {
    const w = rig(false);
    const key = `${w.a.session().key()}:lease`;
    let during = '';
    // Inside A's result write (thread lock held, fence passed): the lease lapses and B starts a turn.
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'quick', arguments: { n: 1 } }] });
    w.b.queue.push({ text: 'B answer', finishReason: 'stop' });
    let b: Promise<string> | null = null;
    w.hooks.onWrite = async () => {
      const before = (await w.ephemeral.get(key))?.token;
      w.clock.now += TTL + 5;
      b = code(w.b.runtime.send(w.b.session(), 'from B'));
      await new Promise((resolve) => setTimeout(resolve, 50));
      during = (await w.ephemeral.get(key))?.token === before ? 'held' : 'taken';
    };
    const outcome = await code(w.a.runtime.send(w.a.session(), 'go'));
    expect(during).toBe('held');
    expect(await b).toBe('ok');
    // A's result was written inside its lease; its next own write (the reply) finds the lease taken.
    expect(await stored(w.a.session(), 'A1')).toEqual(['quick']);
    expect(outcome).toBe('session_lock_lost');
  });
});

describe('only the harness\'s own lease loss skips failure cleanup (security review)', () => {
  it('a HarnessError coded session_lock_lost from a host listener fails the run as any failure: run state failed, run.failed emitted', async () => {
    const events: string[] = [];
    const ephemeral = new Store('volatile');
    const durable = new Store('durable');
    const runtime = new AgentRuntime({
      config: { lock_ttl: TTL },
      modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: [], max_steps: 2 } } }),
      tools: new ToolRegistry(),
      events: { emit: (event: { type: string }) => {
        events.push(event.type);
        if (event.type === 'run.started') throw new HarnessError('session_lock_lost', 'session_lock_lost: the harness run no longer owns the session lock.');
      } } as never,
      client: async () => ({ text: 'x', finishReason: 'stop' }),
    });
    const session = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
      .for({ type: 'User', id: 1 }).session('host-lost');
    expect(await code(runtime.send(session, 'go'))).toBe('session_lock_lost');
    expect(events).toContain('run.failed');
    const fresh = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
      .for({ type: 'User', id: 1 }).session('host-lost');
    expect((await fresh.run())?.status).toBe('failed');
  });
});
