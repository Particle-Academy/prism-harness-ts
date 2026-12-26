import { describe, expect, it } from 'vitest';
import type { JsonObject, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolAuthorizer, ToolRegistry } from '../src/index.js';

/**
 * Another worker changes a capability right before the entry that holds them all is written: at once when nobody holds
 * its lock, else as soon as it is free. No waiting. The application's call policy lets a payment run only with the
 * capability `pay`. Judged by what ran and by the capabilities stored.
 */
function app() {
  type Act = () => Promise<unknown>;
  let act: Act | null = null;
  let later: Act | null = null;
  let inside = 0;
  class Durable extends MemorySessionStore {
    override durability(): 'durable' { return 'durable'; }
    override async put(key: string, payload: JsonObject, ttl: number | null = null): Promise<void> {
      if (act !== null && key.endsWith(':durable')) {
        const now = act; act = null;
        if (inside > 0) later = now; else await now();
      }
      await super.put(key, payload, ttl);
    }
    override async withLock<T>(key: string, callback: () => T | Promise<T>, ttl?: number, wait?: number): Promise<T> {
      if (!key.endsWith(':durable')) return await super.withLock(key, callback, ttl, wait);
      const result = await super.withLock(key, async () => { inside += 1; try { return await callback(); } finally { inside -= 1; } }, ttl, wait);
      const now = later; later = null;
      await now?.();
      return result;
    }
  }
  const memory = new MemorySessionStore(), durable = new Durable();
  const open = (): Session => new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  const agent = new AgentRuntime({
    client: async (request) => ((request.messages.at(-1) as JsonObject).content === 'pay' ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c9', name: 'pay', arguments: {} }] } : { text: 'done', finishReason: 'stop' }),
    tools: new ToolRegistry().register({ name: 'pay', handle: () => { ran.push('pay'); return 'paid'; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 6 } } }),
    authorizer: new ToolAuthorizer({ enabled: true, call: async () => await open().capability('pay') !== null }),
  });
  return {
    open, agent, ran,
    beside: (body: () => Promise<unknown>): void => { act = body; },
    /** Whether the change was made beside a write. Where nothing wrote the entry, it is made now. */
    landed: async (): Promise<boolean> => { const now = act; act = null; await now?.(); return now === null; },
    /** The next message asks for a payment. A call that is not authorized ends its run. */
    pay: async (): Promise<string[]> => { await agent.send(open(), 'pay').catch((error: { code?: unknown }) => { if (error.code !== 'call_not_authorized') throw error; }); return ran; },
  };
}

describe('a capability changed while another worker writes the same entry', () => {
  it('taken away while another one is given: it does not come back, and the call does not run', async () => {
    const r = app();
    await r.open().usingCapability('pay', { limit: 5 });
    r.beside(() => r.open().forgetCapability('pay'));
    await r.open().usingCapability('search', { index: 'docs' });
    await r.landed();
    expect({ pay: await r.open().capability('pay'), search: await r.open().capability('search'), ran: await r.pay() }).toEqual({ pay: null, search: { index: 'docs' }, ran: [] });
  });

  it('taken away while a run tells of a call that does not run: it does not come back, and the call does not run', async () => {
    const r = app();
    await r.open().usingCapability('pay', { limit: 5 });
    // A step of the application with one call that two questions ask about: it never runs, and the application is told so.
    await r.open().thread().record([{
      type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['pay'],
      tool_calls: [{ id: 'c1', name: 'pay', arguments: {}, result_id: null, reasoning_id: null, reasoning_summary: null }],
      tool_approval_requests: ['q1', 'q2'].map((id) => ({ approval_id: id, tool_call_id: 'c1', arguments_format: 1 })),
    }]);
    r.beside(() => r.open().forgetCapability('pay'));
    for await (const _step of r.agent.streamSteps(r.open(), '')) { /* read to the end */ }
    const beside = await r.landed();
    expect({ beside, pay: await r.open().capability('pay'), ran: await r.pay() }).toEqual({ beside: true, pay: null, ran: [] });
  });

  it('taken away while another one is taken away: both are gone, and the call does not run', async () => {
    const r = app();
    await r.open().usingCapability('pay', { limit: 5 });
    await r.open().usingCapability('search', { index: 'docs' });
    r.beside(() => r.open().forgetCapability('pay'));
    await r.open().forgetCapability('search');
    await r.landed();
    expect({ pay: await r.open().capability('pay'), search: await r.open().capability('search'), ran: await r.pay() }).toEqual({ pay: null, search: null, ran: [] });
  });

  it('given while another one is given: both are there, and the call runs', async () => {
    const r = app();
    r.beside(() => r.open().usingCapability('pay', { limit: 5 }));
    await r.open().usingCapability('search', { index: 'docs' });
    await r.landed();
    expect({ pay: await r.open().capability('pay'), search: await r.open().capability('search'), ran: await r.pay() }).toEqual({ pay: { limit: 5 }, search: { index: 'docs' }, ran: ['pay'] });
  });

  it('control: given, and nobody changes it: the call runs', async () => {
    const r = app();
    await r.open().usingCapability('pay', { limit: 5 });
    expect({ pay: await r.open().capability('pay'), ran: await r.pay() }).toEqual({ pay: { limit: 5 }, ran: ['pay'] });
  });

  it('control: one after the other: the one taken away is gone, and the call does not run', async () => {
    const r = app();
    await r.open().usingCapability('pay', { limit: 5 });
    await r.open().usingCapability('search', { index: 'docs' });
    await r.open().forgetCapability('pay');
    expect({ pay: await r.open().capability('pay'), ran: await r.pay() }).toEqual({ pay: null, ran: [] });
  });
});
