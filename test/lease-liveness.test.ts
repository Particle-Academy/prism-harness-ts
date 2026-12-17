import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// A run's liveness is judged from its renewed run lease, never from a field
// that is not renewed: a run that keeps renewing for longer than one ttl is
// still held to a resume by another worker; and after the lease is released
// or bumped, a renewal brings nothing back and extends nothing. Offline; the
// clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const TTL = 60;

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

function rig() {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  const during: (() => Promise<void>)[] = [];
  const make = (client: (request: LlmRequest) => Promise<LlmResponse>) => new AgentRuntime({
    clock: () => clock.now,
    config: { lock_ttl: TTL, lock_wait: 0 },
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['step'], max_steps: 10 } } }),
    tools: new ToolRegistry().register({ name: 'step', handle: async () => { await during.shift()?.(); return 'stepped'; } }),
    client,
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('liveness');
  const leaseKey = `${session().key()}:lease`;
  const lease = async (): Promise<string> => JSON.stringify(await ephemeral.get(leaseKey));
  return { clock, ephemeral, make, session, leaseKey, lease, during };
}

const codeOf = (error: unknown): string | undefined => (error as { code?: string } | null)?.code;
const settle = (promise: Promise<unknown>): Promise<string> => promise.then(() => 'ok', (error: unknown) => codeOf(error) ?? String(error));
async function drain<T>(gen: AsyncGenerator<unknown, T, undefined>): Promise<T> { for (;;) { const n = await gen.next(); if (n.done) return n.value; } }
const toolStep = (id: string): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: [{ id, name: 'step', arguments: {} }] });

describe('liveness is judged from the renewed run lease', () => {
  it('a run renewing for longer than one ttl is still held: a resume by another worker is refused run_live, and the run completes', async () => {
    const w = rig();
    let calls = 0;
    const a = w.make(async () => {
      w.clock.now += 40;
      calls += 1;
      return calls < 4 ? toolStep(`s${calls}`) : { text: 'done', finishReason: 'stop' };
    });
    const b = w.make(async () => ({ text: 'B', finishReason: 'stop' }));
    const taken = w.clock.now;
    const seen: string[] = [];
    // During A's third tool call, more than one ttl after A took its lease.
    w.during.push(async () => {}, async () => {}, async () => {
      expect(w.clock.now - taken).toBeGreaterThan(TTL);
      seen.push(await settle(b.send(w.session(), '')));
      seen.push(await settle(drain(b.streamDecision(w.session(), [{ approvalId: 'apr_none', approved: true }]))));
    });

    const response = await a.send(w.session(), 'go');

    expect(seen).toEqual(['run_live', 'run_live']);
    expect(response.text).toBe('done');
    expect((await w.session().run())?.status).toBe('completed');
  });

  it('after a release, a renewal is refused and recreates nothing', async () => {
    const w = rig();
    const session = w.session();
    const now = w.clock.now;
    const token = await session.takeRunLease('run_a', TTL, now, false, () => w.clock.now);
    await session.releaseRunLease('run_a', token);
    const released = await w.lease();

    expect(await settle(session.renewRunLease('run_a', token, TTL, now + 1))).toBe('session_lock_lost');
    expect(await w.lease()).toBe(released);
    expect(await session.holdsRunLease(token, 'run_a', now + 1)).toBe(false);
  });

  it('after a reap (the lease bumped to a new token), a renewal is refused and extends nothing', async () => {
    const w = rig();
    const session = w.session();
    const now = w.clock.now;
    const token = await session.takeRunLease('run_a', TTL, now, false, () => w.clock.now);
    await w.ephemeral.withLock(`${w.leaseKey}-lock`, async () => { await w.ephemeral.put(w.leaseKey, { token: 'r'.repeat(32) }); });
    const reaped = await w.lease();

    expect(await settle(session.renewRunLease('run_a', token, TTL, now + 1))).toBe('session_lock_lost');
    expect(await w.lease()).toBe(reaped);
    expect(await session.holdsRunLease(token, 'run_a', now + 1)).toBe(false);
  });
});
