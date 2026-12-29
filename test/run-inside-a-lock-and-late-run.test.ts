import { describe, expect, it } from 'vitest';
import type { AgentResponse, JsonObject, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';

/** Two runs of one session at the same moment, and a turn started inside `session.lock()`. Judged by the stored run record, what ran, the requests the client receives and the code the caller gets. */
function app() {
  let place: { status: string; act: () => Promise<unknown> } | null = null;
  let later: (() => Promise<unknown>) | null = null;
  let inside = 0;
  /** The locks the end of a run is written under, one inside the other: nothing else runs before the last of them is free. */
  const watched = (key: string): boolean => key.endsWith(':mode') || key.endsWith(':cancel-lock');
  const watching = async <T>(take: (work: () => Promise<T>) => Promise<T>, callback: () => T | Promise<T>): Promise<T> => {
    const result = await take(async () => { inside += 1; try { return await callback(); } finally { inside -= 1; } });
    if (inside > 0) return result;
    const act = later; later = null;
    await act?.();
    return result;
  };
  class Memory extends MemorySessionStore {
    /** Right before a run with that status is written: at once when nobody holds a lock it is written under, else as soon as it is free. */
    override async put(key: string, payload: JsonObject, ttl: number | null = null): Promise<void> {
      if (place !== null && key.endsWith(':ephemeral') && (payload.run as JsonObject | undefined)?.status === place.status) {
        const { act } = place; place = null;
        if (inside > 0) later = act; else await act();
      }
      await super.put(key, payload, ttl);
    }
    override async withLock<T>(key: string, callback: () => T | Promise<T>, ttl?: number, wait?: number): Promise<T> {
      if (!watched(key)) return await super.withLock(key, callback, ttl, wait);
      return await watching<T>(async (work) => await super.withLock(key, work, ttl, wait), callback);
    }
  }
  class Durable extends MemorySessionStore {
    override durability(): 'durable' { return 'durable'; }
    override async withLock<T>(key: string, callback: () => T | Promise<T>, ttl?: number, wait?: number): Promise<T> {
      if (!watched(key)) return await super.withLock(key, callback, ttl, wait);
      return await watching<T>(async (work) => await super.withLock(key, work, ttl, wait), callback);
    }
  }
  const memory = new Memory(), durable = new Durable();
  const open = (): Session => new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  let requests = 0;
  const during: { answer: (() => Promise<unknown>) | null } = { answer: null };
  const agent = new AgentRuntime({
    client: async (request) => {
      requests += 1;
      const act = during.answer; during.answer = null; await act?.();
      const last = request.messages.at(-1) as JsonObject;
      if (last.content === 'fail') throw new Error('the model is down');
      return last.type === 'user' && last.content === 'pay'
        ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'pay', arguments: { to: 'ALICE' } }] }
        : { text: 'done', finishReason: 'stop', structured: {} };
    },
    tools: new ToolRegistry().register({ name: 'pay', handle: (args: JsonObject) => { ran.push(String(args.to)); return 'paid'; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 6, requires_approval: ['pay'] } } }),
    config: { lock_wait: 0 },
  });
  return {
    open, agent, ran, during,
    requests: (): number => requests,
    beside: (status: string, act: () => Promise<unknown>): void => { place = { status, act }; },
  };
}

type App = ReturnType<typeof app>;
const code = async (act: Promise<unknown>): Promise<unknown> => await act.then(() => 'no error', (error: { code?: unknown }) => error.code ?? error);
const drain = async (run: AsyncGenerator<unknown, AgentResponse>): Promise<void> => { while ((await run.next()).done !== true) { /* read to the end */ } };

describe.each([['ends', 'hello', 'completed'], ['ends with an error', 'fail', 'failed']])('an older run %s after a newer one of the same session', (_how, prompt, status) => {
  it.each(['while the model answers the older one', 'right before the older one is recorded as ended'])('the newer one runs %s: the record of the newer one stands', async (moment) => {
    const r = app();
    const newer: AgentResponse[] = [];
    const run = async (): Promise<void> => { newer.push(await r.agent.send(r.open(), 'newer')); };
    if (moment.startsWith('while')) r.during.answer = run; else r.beside(status, run);
    const older = await code(r.agent.send(r.open(), prompt));
    const stored = await r.open().run();
    expect({ failed: older !== 'no error', newer: newer.length, id: stored?.id === newer[0]?.runId, status: stored?.status }).toEqual({ failed: prompt === 'fail', newer: 1, id: true, status: 'completed' });
  });
});

/** Each way to answer the approval of the waiting call and go on with it. */
const ANSWERS: [string, (r: App, session: Session, approval: string) => Promise<unknown>][] = [
  ['recordApproval() and an empty send()', async (r, session, approval) => { await recordApproval(session, approval, true); await r.agent.send(session, ''); }],
  ['recordApproval() and an empty sendStructured()', async (r, session, approval) => { await recordApproval(session, approval, true); await r.agent.sendStructured(session, '', { type: 'object' }); }],
  ['recordApproval() and an empty streamSteps()', async (r, session, approval) => { await recordApproval(session, approval, true); await drain(r.agent.streamSteps(session, '')); }],
  ['streamDecision()', async (r, session, approval) => await drain(r.agent.streamDecision(session, [{ approvalId: approval, approved: true }]))],
];

describe('a turn started inside session.lock()', () => {
  it.each(ANSWERS)('that answers an approval through %s: it ends with session_locked and runs nothing, and the same answer outside the lock runs the call', async (_way, answer) => {
    const r = app();
    const waiting = (await r.agent.send(r.open(), 'pay')).pendingApprovals.map(({ id }) => id);
    const asked = r.requests();
    const within = await r.open().lock(async (live) => await code(answer(r, live, waiting[0]!)));
    const before = { ran: [...r.ran], requests: r.requests() - asked };
    const outside = await code(answer(r, r.open(), waiting[0]!));
    const once = [...r.ran];
    await r.agent.send(r.open(), '');
    expect({ within, before, outside, once, later: r.ran }).toEqual({ within: 'session_locked', before: { ran: [], requests: 0 }, outside: 'no error', once: ['ALICE'], later: ['ALICE'] });
  });

  it('that streams a new message: it ends with session_locked, and the model is not asked and nothing is stored; outside the lock it works', async () => {
    const r = app();
    const within = await r.open().lock(async (live) => await code(drain(r.agent.streamSteps(live, 'hello'))));
    const before = { requests: r.requests(), rows: await r.open().thread().count() };
    const outside = await code(drain(r.agent.streamSteps(r.open(), 'hello')));
    expect({ within, before, outside, rows: await r.open().thread().count() }).toEqual({ within: 'session_locked', before: { requests: 0, rows: 0 }, outside: 'no error', rows: 2 });
  });

  it('control: a new message through send(), where nothing waits for an answer, works inside the lock', async () => {
    const r = app();
    const within = await r.open().lock(async (live) => await code(r.agent.send(live, 'hello')));
    expect({ within, rows: await r.open().thread().count() }).toEqual({ within: 'no error', rows: 2 });
  });
});
