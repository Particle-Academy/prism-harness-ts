import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

// The layout a run's requests carry is built ONCE per run, after the offer is
// final, and each model call is handed its own copy of that one layout: no
// step builds or projects it a second time. And a layout that cannot be built
// never yields a send: the client is called zero times, nothing is recorded,
// and the error reaches the caller unchanged (no catch turns it into "no
// layout" and sends anyway). Entered where a host enters: runtime.send().

const layoutCalls = vi.hoisted(() => ({ count: 0, fail: null as Error | null }));

vi.mock('../src/prompt-cache.js', async (importOriginal) => {
  const original = await importOriginal<typeof import('../src/prompt-cache.js')>();
  return {
    ...original,
    buildPromptLayout: (...args: Parameters<typeof original.buildPromptLayout>) => {
      layoutCalls.count += 1;
      if (layoutCalls.fail !== null) throw layoutCalls.fail;
      return original.buildPromptLayout(...args);
    },
  };
});

const { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry } = await import('../src/index.js');
type LlmRequest = import('../src/index.js').LlmRequest;
type LlmResponse = import('../src/index.js').LlmResponse;
type Durability = import('../src/index.js').Durability;
type Session = import('../src/index.js').Session;

class DurableMemoryStore extends MemorySessionStore {
  override durability(): Durability { return 'durable'; }
}

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); layoutCalls.count = 0; layoutCalls.fail = null; });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

function rig(reply: (call: number) => LlmResponse) {
  const requests: LlmRequest[] = [];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'You are the support persona.', tools: ['lookup'], max_steps: 6 } } }),
    tools: new ToolRegistry().register({ name: 'lookup', handle: () => 'Found' }),
    config: { provider: 'anthropic', model: 'claude-sonnet-5-5' },
    client: async (request) => { requests.push(request); return reply(requests.length); },
  });
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemoryStore() }, stores: { ephemeral: 'memory', durable: 'durable' }, runtime });
  const session = harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
  return { requests, runtime, session };
}

describe('a run lays its request out once, and never sends one it could not lay out', () => {
  it('builds the layout once for a run of three model calls, and hands each call one copy of it', async () => {
    const { requests, runtime, session } = rig((call) => call < 3
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `c${call}`, name: 'lookup', arguments: {} }] }
      : { text: 'Done.', finishReason: 'stop' });

    await runtime.send(session, 'Hello');

    expect(requests).toHaveLength(3);
    expect(layoutCalls.count).toBe(1);
    const first = JSON.stringify(requests[0]!.layout);
    expect(requests.map((request) => JSON.stringify(request.layout))).toEqual([first, first, first]);
    expect(new Set(requests.map((request) => request.layout)).size).toBe(3);
  });

  it('a layout that throws while being built sends nothing: the client is called zero times, nothing is recorded, and the error surfaces', async () => {
    const failure = new Error('layout could not be built');
    layoutCalls.fail = failure;
    const { requests, runtime, session } = rig(() => ({ text: 'Should never be asked.', finishReason: 'stop' }));

    await expect(runtime.send(session, 'Hello')).rejects.toBe(failure);

    expect(layoutCalls.count).toBe(1);
    expect(requests).toHaveLength(0);
    expect((await session.thread().messages()).filter(({ message }) => message.type === 'assistant')).toEqual([]);
  });
});
