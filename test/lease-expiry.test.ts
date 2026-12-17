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

// How long a run holds its session: its lease entry lives `lock_ttl` seconds
// on the runtime's clock and is renewed before every model step and every
// tool call. A renewal is one conditional write: only while the entry is
// still this run's and unexpired. A single call longer than the ttl is
// refused even when no other worker took the session, and a lapsed or
// retaken lease is never brought back. Offline; the clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const TTL = 60;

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
  const key = session().key();
  const thread = async (): Promise<string> => JSON.stringify(await durable.get(`${key}:thread`));
  const lease = async (): Promise<string> => JSON.stringify(await ephemeral.get(`${key}:lease`));
  return { clock, ephemeral, durable, runtime, session, events, thread, lease };
}

const codeOf = (error: unknown): string | undefined => (error as { code?: string } | null)?.code;
const toolStep = (id: string): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: [{ id, name: 'step', arguments: {} }] });
const types = (events: HarnessEvent[]): string[] => events.map((event) => event.type);

describe('how long a run holds its session', () => {
  for (const path of ['send', 'stream'] as const) {
    it(`(a) two 40-second calls complete (${path}): each is renewed before it starts`, async () => {
      let calls = 0;
      const w = rig(async () => {
        w.clock.now += 40;
        calls += 1;
        return calls === 1 ? toolStep('s1') : { text: 'done', finishReason: 'stop' };
      });

      if (path === 'send') {
        expect((await w.runtime.send(w.session(), 'go')).text).toBe('done');
      } else {
        for await (const _step of w.runtime.streamSteps(w.session(), 'go')) { /* drained */ }
      }

      expect(calls).toBe(2);
      expect((await w.session().run())?.status).toBe('completed');
      expect(types(w.events)).toContain('run.finished');
    });
  }

  it('(b) a single 61-second call is refused: no second model request, no row written, nothing announced', async () => {
    let calls = 0;
    let before = '';
    const w = rig(async () => {
      calls += 1;
      before = await w.thread();
      w.clock.now += TTL + 1;
      return toolStep('s1');
    });

    const failure = await w.runtime.send(w.session(), 'go').then(() => null, (error: unknown) => error);

    expect(codeOf(failure)).toBe('session_lock_lost');
    expect(calls).toBe(1);
    expect(await w.thread()).toBe(before);
    expect(types(w.events)).not.toContain('run.failed');
    expect(types(w.events)).not.toContain('run.finished');
  });

  it('(c) a retake mid-call is refused: no second model request, no row written, the other worker\'s token kept', async () => {
    let calls = 0;
    let before = '', taken = '';
    const w = rig(async () => {
      calls += 1;
      before = await w.thread();
      w.clock.now += TTL + 1;
      await w.session().takeRunLease('run_b', TTL, w.clock.now, false, () => w.clock.now);
      taken = await w.lease();
      return toolStep('s1');
    });

    const failure = await w.runtime.send(w.session(), 'go').then(() => null, (error: unknown) => error);

    expect(codeOf(failure)).toBe('session_lock_lost');
    expect(calls).toBe(1);
    expect(await w.thread()).toBe(before);
    expect(taken).toContain('run_b');
    expect(await w.lease()).toBe(taken);
  });

  it('(d) a direct renew is refused on a lapsed lease and on a retaken one, the lease bytes unchanged', async () => {
    const w = rig(async () => ({ text: 'done', finishReason: 'stop' }));
    const now = w.clock.now;
    const a = w.session();
    const token = await a.takeRunLease('run_a', TTL, now, false, () => w.clock.now);

    const lapsedBefore = await w.lease();
    const lapsed = await a.renewRunLease('run_a', token, TTL, now + TTL + 1).then(() => 'renewed', (error: unknown) => codeOf(error));
    expect(lapsed).toBe('session_lock_lost');
    expect(await w.lease()).toBe(lapsedBefore);
    expect(await a.holdsRunLease(token, 'run_a', now + TTL + 1)).toBe(false);

    await w.session().takeRunLease('run_b', TTL, now + TTL + 2, false, () => w.clock.now);
    const retakenBefore = await w.lease();
    const retaken = await a.renewRunLease('run_a', token, TTL, now + TTL + 3).then(() => 'renewed', (error: unknown) => codeOf(error));
    expect(retaken).toBe('session_lock_lost');
    expect(await w.lease()).toBe(retakenBefore);
  });
});
