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

function rig(reply: (call: number) => LlmResponse, providerOptions: Record<string, unknown> = {}) {
  const requests: LlmRequest[] = [];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'You are the support persona.', tools: ['lookup'], max_steps: 6, provider_options: providerOptions } } } as unknown as ConstructorParameters<typeof ModeRegistry>[0]),
    tools: new ToolRegistry().register({ name: 'lookup', handle: () => 'Found' }),
    config: { provider: 'anthropic', model: 'claude-sonnet-5-5' },
    client: async (request) => { requests.push(request); return reply(requests.length); },
  });
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemoryStore() }, stores: { ephemeral: 'memory', durable: 'durable' }, runtime });
  const session = harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
  return { requests, runtime, session };
}

type Shape = 'send' | 'structured' | 'stream';
const SHAPES: readonly Shape[] = ['send', 'structured', 'stream'];
const SCHEMA = { name: 'answer', type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };

/** One turn through the entry point a host uses for that shape. */
async function run(shape: Shape, runtime: InstanceType<typeof AgentRuntime>, session: Session): Promise<void> {
  if (shape === 'send') { await runtime.send(session, 'Hello'); return; }
  if (shape === 'structured') { await runtime.sendStructured(session, 'Hello', SCHEMA); return; }
  const steps = runtime.streamSteps(session, 'Hello');
  for (let next = await steps.next(); next.done !== true; next = await steps.next()) { /* drain */ }
}

const finalFor = (shape: Shape): LlmResponse => shape === 'structured'
  ? { text: '{"ok":true}', structured: { ok: true }, finishReason: 'stop' }
  : { text: 'Done.', finishReason: 'stop' };

describe('a run lays its request out once, and never sends one it could not lay out', () => {
  it.each(SHAPES)('%s: builds the layout once for a run of three model calls, and hands each call one copy of it', async (shape) => {
    const { requests, runtime, session } = rig((call) => call < 3
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `c${call}`, name: 'lookup', arguments: {} }] }
      : finalFor(shape));

    await run(shape, runtime, session);

    expect(requests).toHaveLength(3);
    expect(layoutCalls.count).toBe(1);
    const first = JSON.stringify(requests[0]!.layout);
    expect(requests.map((request) => JSON.stringify(request.layout))).toEqual([first, first, first]);
    expect(new Set(requests.map((request) => request.layout)).size).toBe(3);
  });

  it.each(SHAPES)('%s: a layout that throws while being built sends nothing: the client is called zero times, nothing is recorded, and the error surfaces', async (shape) => {
    const failure = new Error('layout could not be built');
    layoutCalls.fail = failure;
    const { requests, runtime, session } = rig(() => finalFor(shape));

    await expect(run(shape, runtime, session)).rejects.toBe(failure);

    expect(layoutCalls.count).toBe(1);
    expect(requests).toHaveLength(0);
    expect((await session.thread().messages()).filter(({ message }) => message.type === 'assistant')).toEqual([]);
  });

  it.each(SHAPES)('%s: the host-mark count comes from the request options themselves, with no layout built a second time and nothing projected', async (shape) => {
    // tool_result_cache_type and a top-level cache_control: the two marks the
    // reader can see, both counted; the harness gives up its own moving mark.
    const { requests, runtime, session } = rig((call) => call === 1
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'lookup', arguments: {} }] }
      : finalFor(shape), { tool_result_cache_type: 'ephemeral', cache_control: { type: 'ephemeral' } });

    await run(shape, runtime, session);

    expect(layoutCalls.count).toBe(1);
    expect(requests).toHaveLength(2);
    for (const request of requests) {
      expect(request.layout.conversationMark).toBe(false);
      expect(request.layout.dropped).toEqual([{ mark: 'conversation', reason: 'host_automatic' }]);
    }
  });
});
