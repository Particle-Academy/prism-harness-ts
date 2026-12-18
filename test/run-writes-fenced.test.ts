import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type HarnessEvent,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// Durable writes a run makes on its own behalf land only while the run still
// holds its session lease: a worker whose lease another worker took writes
// nothing, is refused with session_lock_lost, and announces nothing.
// Offline; every store is in memory; the clock is a variable.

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

interface Worker { runtime: AgentRuntime; session: () => Session; events: HarnessEvent[] }

/** Two workers (two runtimes, two Session objects) on one session, sharing the stores and one clock. */
function rig(client: (name: string, request: LlmRequest) => Promise<LlmResponse>) {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new ExpiringLocks(clock);
  const durable = new Store('durable');
  const make = (name: string): Worker => {
    const events: HarnessEvent[] = [];
    const bus = new HarnessEvents();
    bus.listen((event) => { events.push(event); });
    const runtime = new AgentRuntime({
      clock: () => clock.now,
      config: { lock_ttl: TTL, lock_wait: 0 },
      events: bus,
      modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: [], max_steps: 4 } } }),
      tools: new ToolRegistry(),
      client: (request: LlmRequest) => client(name, request),
    } as ConstructorParameters<typeof AgentRuntime>[0]);
    const session = () => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
      .for({ type: 'User', id: 1 }).session('fenced');
    return { runtime, session, events };
  };
  return { clock, ephemeral, durable, make };
}

describe('a run that fails after another worker took its lease', () => {
  it('is refused session_lock_lost, writes no failed end over B\'s run, and announces no run.failed', async () => {
    let b: Worker | null = null;
    let leftByB = '';
    const w = rig(async (name) => {
      if (name === 'A') {
        // A's lease lapses and B takes the session and finishes its own turn;
        // then A's provider call fails with an ordinary error.
        w.clock.now += TTL + 5;
        await b!.runtime.send(b!.session(), 'from B');
        leftByB = JSON.stringify(await w.ephemeral.get(`${b!.session().key()}:ephemeral`));
        throw new Error('provider down');
      }
      return { text: 'B done', finishReason: 'stop' };
    });
    const a = w.make('A');
    b = w.make('B');

    const failure = await a.runtime.send(a.session(), 'from A').then(() => null, (error: unknown) => error as { code?: string });

    expect(failure?.code).toBe('session_lock_lost');
    expect(a.events.map((event) => event.type)).not.toContain('run.failed');
    expect(a.events.map((event) => event.type)).not.toContain('run.finished');
    // B's run is the one stored, as B left it.
    const run = (await b.session().run())!;
    expect(run.status).toBe('completed');
    expect(leftByB).not.toBe('');
    expect(JSON.stringify(await w.ephemeral.get(`${a.session().key()}:ephemeral`))).toBe(leftByB);
  });
});
