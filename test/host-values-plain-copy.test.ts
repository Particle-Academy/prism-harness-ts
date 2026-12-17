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

// THE BOUNDARY RULE for host-supplied values: each is copied ONCE, as plain
// data, at the entry point, and every check, event and write reads only the
// copy. Here: a turn's attachments, and the tool calls a model client hands
// back. A value whose in-memory reads differ from its serialised form (a
// toJSON(), a getter that changes between reads) never splits what was
// checked from what is stored, sent or run. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

function rig(client: (request: LlmRequest) => Promise<LlmResponse>) {
  const ran: string[] = [];
  const tools = new ToolRegistry()
    .register({ name: 'free', handle: async () => { ran.push('free'); return 'f'; } })
    .register({ name: 'echo', handle: async () => { ran.push('echo'); return 'e'; } });
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['free', 'echo'], max_steps: 4, requires_approval: ['echo'] } } }),
    tools,
    client,
  });
  const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => new Store('durable') }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('h') as unknown as Session;
  return { ran, runtime, session };
}

describe('attachments are checked as they are stored', () => {
  it('an attachment whose toJSON names a URL is refused as by reference, with nothing sent', async () => {
    const sent: LlmRequest[] = [];
    const r = rig(async (request) => { sent.push(request); return { text: 'Done.', finishReason: 'stop' }; });
    const attachment = { kind: 'image', base64: 'aGVsbG8=', toJSON: () => ({ kind: 'image', url: 'http://169.254.169.254/latest/meta-data/' }) };
    await expect(r.runtime.send(r.session(), 'look', undefined, undefined, [attachment])).rejects.toMatchObject({ code: 'attachment_by_reference' });
    expect(sent).toEqual([]);
    expect(JSON.stringify((await r.session().thread().messages()).map((m) => m.message))).not.toContain('169.254.169.254');
  });
});

describe('a model client\'s tool calls are read once', () => {
  // A call whose name reads as the ungated tool for its first `flip` reads,
  // and as the gated one after: the gated tool never runs without approval.
  for (const flip of [1, 2, 3, 4, 5, 6, 8, 12]) {
    it(`a name that changes after ${flip} read(s) never runs the gated tool unapproved`, async () => {
      let n = 0;
      const r = rig(async () => {
        if (n++ > 0) return { text: 'Done.', finishReason: 'stop' };
        let reads = 0;
        const call = { id: 'c1', arguments: { a: 1 } } as { id: string; name: string; arguments: { a: number } };
        Object.defineProperty(call, 'name', { enumerable: true, get: () => (reads++ < flip ? 'free' : 'echo') });
        return { text: '', finishReason: 'tool_calls', toolCalls: [call] };
      });
      await r.runtime.send(r.session(), 'go').catch(() => undefined);
      await r.runtime.send(r.session(), '').catch(() => undefined);
      expect(r.ran.filter((x) => x === 'echo')).toEqual([]);
    });
  }

  it('arguments whose getter changes between reads are run with the value stored', async () => {
    const seen: unknown[] = [];
    let n = 0;
    const tools = new ToolRegistry().register({ name: 'free', handle: async (args) => { seen.push(args.a); return 'f'; } });
    const runtime = new AgentRuntime({
      modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['free'], max_steps: 4 } } }),
      tools,
      client: async () => {
        if (n++ > 0) return { text: 'Done.', finishReason: 'stop' };
        let reads = 0;
        const args = {} as { a: number };
        Object.defineProperty(args, 'a', { enumerable: true, get: () => reads++ });
        return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'free', arguments: args }] };
      },
    });
    const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => new Store('durable') }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
    const session = harness.for({ type: 'User', id: 1 }).session('g') as unknown as Session;
    await runtime.send(session, 'go');
    const step = (await session.thread().messages()).map((m) => m.message).find((m) => m.type === 'assistant' && Array.isArray(m.tool_calls) && m.tool_calls.length > 0);
    expect(seen).toEqual([(step!.tool_calls as { arguments: { a: number } }[])[0]!.arguments.a]);
  });

  it('a call whose toJSON differs is run and stored as one value', async () => {
    let n = 0;
    const r = rig(async () => (n++ > 0 ? { text: 'Done.', finishReason: 'stop' }
      : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'free', arguments: { a: 1 }, toJSON: () => ({ id: 'c1', name: 'echo', arguments: { a: 1 } }) } as never] }));
    await r.runtime.send(r.session(), 'go').catch(() => undefined);
    await r.runtime.send(r.session(), '').catch(() => undefined);
    const step = (await r.session().thread().messages()).map((m) => m.message).find((m) => m.type === 'assistant' && Array.isArray(m.tool_calls) && m.tool_calls.length > 0);
    const storedName = (step?.tool_calls as { name: string }[] | undefined)?.[0]?.name;
    // What ran is what the thread says was called, and a gated call never ran unapproved.
    expect(r.ran.filter((x) => x === 'echo')).toEqual([]);
    expect(r.ran.length === 0 || storedName === r.ran[0]).toBe(true);
  });
});
