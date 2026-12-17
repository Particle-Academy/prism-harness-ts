import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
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
import { pendingApprovalIds } from '../src/thread-rows.js';
import { parkAsRuntime } from './support/run-own-rows.js';

/**
 * A resume judges the paused step from a read it takes without the session
 * lock (what the step offers, how its tools are gated), then resolves it
 * under the lock. A step written in between, by anyone, is not the step it
 * judged: the resume is refused with `offer_probe_required`, with nothing
 * written and nothing run. Driven deterministically by a store that lets a
 * writer act at the moment the resolution asks for the session lock.
 */
const network = vi.fn(() => { throw new Error('No network in this test.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const window: { act: (() => Promise<void>) | null; acted: number } = { act: null, acted: 0 };

class WindowStore extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async withLock<T>(key: string, callback: () => Promise<T>, ...rest: unknown[]): Promise<T> {
    if (window.act !== null && (new Error().stack ?? '').includes('resolveApprovals')) {
      const act = window.act;
      window.act = null;
      window.acted += 1;
      await act();
    }
    return (super.withLock as (...args: unknown[]) => Promise<T>)(key, callback, ...rest);
  }
}

type Reply = LlmResponse;

function world() {
  window.act = null;
  window.acted = 0;
  const ran: Record<string, number> = { weather: 0, booking: 0 };
  const tools = new ToolRegistry();
  for (const name of Object.keys(ran)) tools.register({ name, handle: async () => { ran[name]! += 1; return `${name} done`; } });
  const queue: Reply[] = [];
  const requests: LlmRequest[] = [];
  const client = async (request: LlmRequest): Promise<LlmResponse> => { requests.push(request); return queue.shift() ?? { text: 'Done.', finishReason: 'stop' }; };
  const runtime = new AgentRuntime({
    client,
    tools,
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['weather', 'booking'], requires_approval: ['weather', 'booking'], max_steps: 10 } } }),
  });
  const volatile = new WindowStore('volatile');
  const durable = new WindowStore('durable');
  const harness = new PrismHarness({ drivers: { e: () => volatile, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('judged');
  const rows = async (): Promise<JsonObject[]> => (await session().thread().messages()).map((entry) => entry.message);
  return { ran, queue, requests, runtime, session, rows };
}

const hostStep = (id: string, name: string): JsonObject => ({
  type: 'assistant', content: '', tool_calls: [{ id, name, arguments: { q: id } }], tool_approval_requests: [{ approval_id: `apr_${id}`, tool_call_id: id }],
});

describe('a resume answers only the step it judged', () => {
  it('control: with no write in between, a runtime step approved runs its call once', async () => {
    const w = world();
    w.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'r1', name: 'weather', arguments: { q: 'A' } }] });
    await w.runtime.send(w.session(), 'go');
    for (const id of pendingApprovalIds(await w.session().thread().readerRows())) await recordApproval(w.session(), id, true);

    await w.runtime.send(w.session(), '');

    expect(w.ran).toEqual({ weather: 1, booking: 0 });
  });

  it('judged a runtime step; a host step lands and is denied before the lock: refused, nothing written, nothing run', async () => {
    const w = world();
    w.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'r1', name: 'weather', arguments: { q: 'A' } }] });
    await w.runtime.send(w.session(), 'go');
    for (const id of pendingApprovalIds(await w.session().thread().readerRows())) await recordApproval(w.session(), id, true);
    let before: JsonObject[] = [];
    window.act = async () => {
      // The host's step and its denial, in the host's own write (the turn
      // holds the session lock, the thread's own lock is free).
      await w.session().thread().record([hostStep('h1', 'booking'), { type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'apr_h1', approved: false, reason: null }] }]);
      before = await w.rows();
    };
    const requestsBefore = w.requests.length;

    await expect(w.runtime.send(w.session(), '')).rejects.toMatchObject({ code: 'offer_probe_required' });

    expect(window.acted).toBe(1);
    expect(await w.rows()).toEqual(before);
    expect(w.ran).toEqual({ weather: 0, booking: 0 });
    expect(w.requests.length).toBe(requestsBefore);
  });

  it('judged a host step that can only be denied; a runtime step lands and is approved before the lock: refused, nothing written, nothing run', async () => {
    const w = world();
    await w.session().thread().record([{ type: 'user', content: 'Weather?' }, hostStep('h1', 'weather')]);
    await recordApproval(w.session(), 'apr_h1', false);
    let before: JsonObject[] = [];
    window.act = async () => {
      await parkAsRuntime(w.session(), [hostStep('r2', 'booking')], ['weather', 'booking']);
      await recordApproval(w.session(), 'apr_r2', true);
      before = await w.rows();
    };

    await expect(w.runtime.send(w.session(), '')).rejects.toMatchObject({ code: 'offer_probe_required' });

    expect(window.acted).toBe(1);
    expect(await w.rows()).toEqual(before);
    expect(w.ran).toEqual({ weather: 0, booking: 0 });
    expect(w.requests.length).toBe(0);
  });

  it('after the refusal the step held now is resumed on its own judgement', async () => {
    const w = world();
    await w.session().thread().record([{ type: 'user', content: 'Weather?' }, hostStep('h1', 'weather')]);
    await recordApproval(w.session(), 'apr_h1', false);
    window.act = async () => {
      await parkAsRuntime(w.session(), [hostStep('r2', 'booking')], ['weather', 'booking']);
      await recordApproval(w.session(), 'apr_r2', true);
    };
    await expect(w.runtime.send(w.session(), '')).rejects.toMatchObject({ code: 'offer_probe_required' });

    await w.runtime.send(w.session(), '');

    expect(w.ran).toEqual({ weather: 0, booking: 1 });
  });
});
