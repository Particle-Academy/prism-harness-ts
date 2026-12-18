import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type Durability,
  type HarnessEvent,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// The session lock is a short mutex: a resumed root holds it across its turn
// for lock_ttl, and a store whose locks expire lets it lapse mid-turn. What
// authorises the run's writes is its run lease. A resumed root whose lock
// lapsed while another worker took the session writes nothing more: its next
// own write is refused session_lock_lost and it announces no end. Offline;
// the clock is a variable and the lock store's locks expire on it.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const TTL = 5;

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

/** A lock store whose locks EXPIRE after ttlSeconds on the test clock, as the interface allows. */
class ExpiringLocks extends Store {
  #held = new Map<string, { until: number; token: number }>();
  #next = 0;
  constructor(private readonly clock: { now: number }) { super('volatile'); }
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

describe('a resumed root whose session lock lapsed mid-turn', () => {
  it('writes nothing more once another worker took the session: refused session_lock_lost, no end announced', async () => {
    const clock = { now: 1_800_000_000 };
    const ephemeral = new ExpiringLocks(clock);
    const durable = new Store('durable');
    const queue: LlmResponse[] = [{ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'g1', name: 'gated', arguments: {} }] }];
    let during: (() => Promise<void>) | null = null;
    const tools = new ToolRegistry().register({ name: 'gated', handle: async () => { const d = during; during = null; await d?.(); return 'ran'; } });
    const make = () => {
      const events: HarnessEvent[] = [];
      const bus = new HarnessEvents();
      bus.listen((event) => { events.push(event); });
      const runtime = new AgentRuntime({
        clock: () => clock.now,
        config: { lock_ttl: TTL, lock_wait: 0 },
        events: bus,
        modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['gated'], requires_approval: ['gated'], max_steps: 4 } } }),
        tools,
        client: async () => queue.shift() ?? { text: 'done', finishReason: 'stop' },
      } as ConstructorParameters<typeof AgentRuntime>[0]);
      const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
        .for({ type: 'User', id: 1 }).session('locked');
      return { runtime, session, events };
    };
    const a = make(), b = make();
    const parked = await a.runtime.send(a.session(), 'go');
    await recordApproval(a.session(), parked.pendingApprovals[0]!.id, true);
    const key = `${a.session().key()}:thread`;
    let left = '';
    let lockTaken = false;
    during = async () => {
      // The resumed turn's session lock and run lease both lapse; another
      // worker takes the session lock (a short mutex) and the session.
      clock.now += TTL + 5;
      await b.session().lock(async () => { lockTaken = true; }, TTL, 0);
      queue.push({ text: 'B done', finishReason: 'stop' });
      await b.runtime.send(b.session(), 'from B');
      left = JSON.stringify(await durable.get(key));
    };

    const failure = await a.runtime.send(a.session(), '').then(() => null, (error: unknown) => error as { code?: string });

    expect(lockTaken).toBe(true);
    expect(failure?.code).toBe('session_lock_lost');
    expect(JSON.stringify(await durable.get(key))).toBe(left);
    expect(a.events.map((event) => event.type)).not.toContain('run.finished');
    expect(a.events.map((event) => event.type)).not.toContain('run.failed');
  });
});
