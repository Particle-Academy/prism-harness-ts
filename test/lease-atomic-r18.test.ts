import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// G-472 (PHP round-18 review), W2b and W2a, for the run lease of G-414.
//
// W2b: the lease check and the write it guards are one step. A store's locks
// may EXPIRE (the interface allows it), so another worker can take the thread
// lock, and the lease, while a run is between its fence and its write. The
// write must then be refused, never land behind the other worker's rows.
//
// W2a: renewing or holding the lease writes only the lease record, so a
// model, mode or capability change made meanwhile survives.
// Offline; every store is in memory; the clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const TTL = 5;

/** A store whose locks EXPIRE after ttlSeconds on the test clock; `onThreadRead` runs once, inside the next thread read. */
class ExpiringStore extends MemorySessionStore {
  #held = new Map<string, { until: number; token: number }>();
  #next = 0;
  onThreadRead: (() => Promise<void>) | null = null;
  constructor(private readonly clock: { now: number }, private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async get(key: string): Promise<JsonObject | null> {
    const hook = this.onThreadRead;
    if (hook !== null && key.endsWith(':thread')) { this.onThreadRead = null; await hook(); }
    return super.get(key);
  }
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds = 10, waitSeconds = 5): Promise<T> {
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

function rig() {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new ExpiringStore(clock, 'volatile');
  const durable = new ExpiringStore(clock, 'durable');
  const ran: string[] = [];
  let during: (() => Promise<void>) | null = null;
  const make = (name: string) => {
    const queue: LlmResponse[] = [];
    const runtime: AgentRuntime = new AgentRuntime({
      clock: () => clock.now,
      config: { lock_ttl: TTL, lock_wait: 0 },
      modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['quick'], max_steps: 6 } } }),
      tools: new ToolRegistry().register({ name: 'quick', handle: async () => {
        ran.push(name);
        const hook = during;
        during = null;
        if (hook !== null) await hook();
        return 'quick';
      } }),
      client: async () => queue.shift() ?? { text: `${name} done`, finishReason: 'stop' },
    } as ConstructorParameters<typeof AgentRuntime>[0]);
    const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
      .for({ type: 'User', id: 1 }).session('atomic') as unknown as Session;
    return { runtime, session, queue };
  };
  return { a: make('A'), b: make('B'), clock, durable, ran, during: (hook: () => Promise<void>) => { during = hook; } };
}

async function code(promise: Promise<unknown>): Promise<string> {
  return promise.then(() => 'ok', (error: unknown) => String((error as { code?: string }).code));
}

const rows = async (session: Session): Promise<JsonObject[]> => (await session.thread().messages()).map(({ message }) => message);

describe('W2b: the lease check and the write it guards are one step', () => {
  it('another worker takes the session between a run\'s fence and its write (an expired store lock): the write is refused, and nothing lands behind the other worker\'s rows', async () => {
    const w = rig();
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'quick', arguments: {} }] });
    w.b.queue.push({ text: 'B answer', finishReason: 'stop' });
    let b = '';
    // When A's tool returns, the next thread read is inside A's result write,
    // past its fence: there the clock passes A's lease and the thread lock's
    // ttl, and B runs a whole turn, taking a NEW lease.
    w.during(async () => {
      w.durable.onThreadRead = async () => {
        w.clock.now += 60;
        b = await code(w.b.runtime.send(w.b.session(), 'from B'));
      };
    });

    expect(await code(w.a.runtime.send(w.a.session(), 'go'))).toBe('session_lock_lost');
    expect(b).toBe('ok');
    expect(w.ran).toEqual(['A']);
    const stored = await rows(w.a.session());
    // B's turn is the last thing stored: A's result row never landed after it.
    expect(stored.at(-1)).toMatchObject({ type: 'assistant', content: 'B answer' });
    const results = stored.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === 'A1');
    expect(results.map((entry) => entry.result)).not.toContain('quick');
  });
});

describe('W2a: renewing or holding the lease writes only the lease record', () => {
  it('a model, mode and capability change made by another worker during the run survives every renewal and the run\'s end', async () => {
    const w = rig();
    w.a.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'quick', arguments: {} }] });
    w.during(async () => {
      const other = w.b.session();
      await other.usingModel('changed-model');
      await other.usingProvider('changed-provider');
      await other.usingCapability('changed', { on: true });
    });
    expect(await code(w.a.runtime.send(w.a.session(), 'go'))).toBe('ok');

    const fresh = w.b.session();
    expect(await fresh.model()).toBe('changed-model');
    expect(await fresh.provider()).toBe('changed-provider');
    expect(await fresh.capability('changed')).toEqual({ on: true });
  });
});
