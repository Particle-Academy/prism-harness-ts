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

// A run's lease is held only while its own entry is unexpired, on the clock
// the lease was written with. It is renewed at every model-step and tool-call
// boundary; a run that stalls past the ttl inside one call has its next own
// write refused, even when no other worker took the session. Offline; the
// clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const TTL = 5;

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

function rig(client: (request: LlmRequest) => Promise<LlmResponse>) {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  const events: HarnessEvent[] = [];
  const bus = new HarnessEvents();
  bus.listen((event) => { events.push(event); });
  const tools = new ToolRegistry().register({ name: 'step', handle: () => 'stepped' });
  const runtime = new AgentRuntime({
    clock: () => clock.now,
    config: { lock_ttl: TTL, lock_wait: 0 },
    events: bus,
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['step'], max_steps: 8 } } }),
    tools,
    client,
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('lease');
  return { clock, ephemeral, durable, runtime, session, events };
}

const codeOf = (error: unknown): string | undefined => (error as { code?: string } | null)?.code;

describe('the run lease expires on its own clock', () => {
  it('(a) a multi-step turn longer than one ttl in total completes: it is renewed at every boundary', async () => {
    let calls = 0;
    const w = rig(async () => {
      w.clock.now += TTL - 1;
      calls += 1;
      return calls < 4
        ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `s${calls}`, name: 'step', arguments: {} }] }
        : { text: 'done', finishReason: 'stop' };
    });

    const response = await w.runtime.send(w.session(), 'go');

    expect(response.text).toBe('done');
    expect(response.finishReason).toBe('stop');
    expect((await w.session().run())?.status).toBe('completed');
  });

  it('(b) a run that stalls past the ttl inside one call, with nobody retaking, has its next own write refused', async () => {
    let calls = 0;
    const w = rig(async () => {
      calls += 1;
      if (calls === 2) w.clock.now += TTL + 1;
      return calls < 3
        ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `s${calls}`, name: 'step', arguments: {} }] }
        : { text: 'done', finishReason: 'stop' };
    });

    const session = w.session();
    const key = session.key();
    const read = async () => ({ thread: JSON.stringify(await w.durable.get(`${key}:thread`)), state: JSON.stringify(await w.ephemeral.get(`${key}:ephemeral`)) });

    const failure = await w.runtime.send(session, 'go').then(() => null, (error: unknown) => error);
    const after = await read();

    expect(codeOf(failure)).toBe('session_lock_lost');
    // The stalled step's assistant row (call s2) was never written.
    expect(after.thread).toContain('"s1"');
    expect(after.thread).not.toContain('"s2"');
    expect(after.state).toContain('"running"');
    expect(w.events.map((event) => event.type)).not.toContain('run.failed');
    expect(w.events.map((event) => event.type)).not.toContain('run.finished');

  });

  it('(c) a renewal after another worker retook the lease is refused, and so is one after a lapse nobody retook', async () => {
    const w = rig(async () => ({ text: 'done', finishReason: 'stop' }));
    const now = w.clock.now;
    const a = w.session();
    const token = await a.takeRunLease('run_a', TTL, now, false, () => w.clock.now);
    // Lapsed, nobody retook: renewing would resurrect it.
    const lapsed = await a.renewRunLease('run_a', token, TTL, now + TTL + 1).then(() => 'renewed', (error: unknown) => codeOf(error));
    expect(lapsed).toBe('session_lock_lost');
    expect(await a.holdsRunLease(token, 'run_a', now + TTL + 1)).toBe(false);

    const c = w.session();
    const token2 = await c.takeRunLease('run_c', TTL, now + 100, false, () => w.clock.now);
    const b = w.session();
    await b.takeRunLease('run_b', TTL, now + 200, false, () => w.clock.now);
    const retaken = await c.renewRunLease('run_c', token2, TTL, now + 201).then(() => 'renewed', (error: unknown) => codeOf(error));
    expect(retaken).toBe('session_lock_lost');
  });
});
