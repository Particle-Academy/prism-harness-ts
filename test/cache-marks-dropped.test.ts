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
  type ModeConfig,
  type Session,
} from '../src/index.js';

// When the harness leaves out one of its OWN cache breakpoints, it says so in
// a `cache.marks_dropped` event: once per run (the layout is laid out once per
// run, as the reference does), with codes only, never prompt text. Entered
// where a host enters: runtime.send(), with a fake model client.

class DurableMemoryStore extends MemorySessionStore {
  override durability(): Durability { return 'durable'; }
}

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const PERSONA = 'You are the confidential support persona.';
const PROMPT = 'My secret order number is 4417';

function rig(mode: Partial<ModeConfig> & Record<string, unknown> = {}) {
  const requests: LlmRequest[] = [];
  const seen: HarnessEvent[] = [];
  const events = new HarnessEvents();
  events.listen((event) => seen.push(event));
  // A tool call first, then a stop: two model requests in one run.
  const reply = (call: number): LlmResponse => call % 2 === 1
    ? { text: 'Looking it up.', finishReason: 'tool_calls', toolCalls: [{ id: `c${call}`, name: 'lookup', arguments: {} }] }
    : { text: 'Done.', finishReason: 'stop' };
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: PERSONA, tools: ['lookup'], max_steps: 6, ...mode } as ModeConfig } }),
    tools: new ToolRegistry().register({ name: 'lookup', handle: () => 'Found' }),
    config: { provider: 'anthropic', model: 'claude-sonnet-5-5' },
    events,
    client: async (request) => { requests.push(request); return reply(requests.length); },
  });
  const durable = new DurableMemoryStore();
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => durable }, stores: { ephemeral: 'memory', durable: 'durable' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat');

  return { requests, seen, runtime, session };
}

const dropped = (seen: HarnessEvent[]) => seen.filter((event) => event.type === 'cache.marks_dropped');

describe('cache.marks_dropped', () => {
  it('is emitted once per run, with the codes the layout carries, when the host already set the moving mark', async () => {
    const { requests, seen, runtime, session } = rig({ provider_options: { cache_control: { type: 'ephemeral' } } });
    const s = session();

    await runtime.send(s, PROMPT);

    expect(requests).toHaveLength(2);
    expect(requests[0]!.layout.dropped).toEqual([{ mark: 'conversation', reason: 'host_automatic' }]);
    const events = dropped(seen);
    expect(events).toHaveLength(1);
    const started = seen.find((event) => event.type === 'run.started');
    expect(events[0]).toEqual({
      type: 'cache.marks_dropped',
      sessionKey: s.key(),
      runId: started && 'runId' in started ? started.runId : 'missing',
      provider: 'anthropic',
      model: 'claude-sonnet-5-5',
      dropped: [{ mark: 'conversation', reason: 'host_automatic' }],
    });

    // A second run drops again and says so again: one event per run.
    await runtime.send(s, 'And again');
    expect(dropped(seen)).toHaveLength(2);
  });

  it('carries codes only, never the prompt or the system text', async () => {
    const { seen, runtime, session } = rig({ provider_options: { cache_control: { type: 'ephemeral' } } });

    await runtime.send(session(), PROMPT);

    const payload = JSON.stringify(dropped(seen));
    expect(payload).not.toBe('[]');
    expect(payload).not.toContain('4417');
    expect(payload).not.toContain('secret');
    expect(payload).not.toContain('confidential');
    expect(payload).not.toContain('Looking it up');
  });

  it('is not emitted for a run that drops nothing', async () => {
    const { requests, seen, runtime, session } = rig();

    await runtime.send(session(), PROMPT);

    expect(requests).toHaveLength(2);
    expect(requests[0]!.layout.dropped).toEqual([]);
    expect(requests[0]!.layout.conversationMark).toBe(true);
    expect(dropped(seen)).toEqual([]);
  });

  it('is not emitted on a provider the harness does not mark', async () => {
    const { seen, runtime, session } = rig({ provider: 'openai', model: 'gpt-5', provider_options: { cache_control: { type: 'ephemeral' } } });

    await runtime.send(session(), PROMPT);

    expect(dropped(seen)).toEqual([]);
  });
});
