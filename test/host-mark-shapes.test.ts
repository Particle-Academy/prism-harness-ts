import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type LlmRequest,
  type ModeConfig,
  type Session,
} from '../src/index.js';

// A host's `cache_control` option is read by its shape, whatever value type
// holds it and whatever the provider is called: a class instance or a Map
// holding a mark is seen and counted exactly as a plain object is, by the
// sensitive refusal and by the four-mark count. Entered at a send.

class DurableMemoryStore extends MemorySessionStore {
  override durability(): Durability { return 'durable'; }
}

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class CacheMark {
  constructor(readonly type = 'ephemeral') {}
}

const SHAPES: Record<string, () => unknown> = {
  'a plain object': () => ({ type: 'ephemeral' }),
  'a class instance': () => new CacheMark(),
  'a Map': () => new Map([['type', 'ephemeral']]),
};

function rig(mode: Record<string, unknown>, provider = 'anthropic') {
  const requests: LlmRequest[] = [];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'P', tools: [], max_steps: 2, ...mode } as ModeConfig } }),
    tools: new ToolRegistry(),
    config: { provider, model: 'claude-sonnet-5-5' },
    client: async (request) => { requests.push(request); return { text: 'Done.', finishReason: 'stop' }; },
  });
  const durable = new DurableMemoryStore();
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => durable }, stores: { ephemeral: 'memory', durable: 'durable' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat');
  return { requests, runtime, session };
}

async function code(promise: Promise<unknown>): Promise<string> {
  return promise.then(() => 'ok', (error: unknown) => String((error as { code?: string }).code));
}

describe('a host cache mark is read by its shape', () => {
  for (const [shape, value] of Object.entries(SHAPES)) {
    it(`${shape}: a sensitive mode refuses it before any request`, async () => {
      const { requests, runtime, session } = rig({ sensitive: true, provider_options: { cache_control: value() } });
      expect(await code(runtime.send(session(), 'Hi'))).toBe('cache_policy_widened');
      expect(requests).toHaveLength(0);
    });

    it(`${shape}: it is counted as the host's moving mark`, async () => {
      const { requests, runtime, session } = rig({ provider_options: { cache_control: value() } });
      await runtime.send(session(), 'Hi');
      expect(requests[0]!.layout?.dropped).toEqual([{ mark: 'conversation', reason: 'host_automatic' }]);
    });
  }

  it('the sensitive refusal does not depend on the provider\'s name: a provider registered under a custom name is refused too', async () => {
    const { requests, runtime, session } = rig({ sensitive: true, provider_options: { cache_control: { type: 'ephemeral' } } }, 'my-claude');
    expect(await code(runtime.send(session(), 'Hi'))).toBe('cache_policy_widened');
    expect(requests).toHaveLength(0);
  });
});
