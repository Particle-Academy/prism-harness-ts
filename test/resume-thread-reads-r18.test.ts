import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordApproval, type Durability, type JsonObject } from '../src/index.js';
import { parkAsRuntime } from './support/run-own-rows.js';

// G-387 round 18, A10: a resume with no parked run tree (it holds no session
// lock) reads the whole thread for that decision ONCE, in send(), and its
// turn reuses the answer rather than reading the thread again unlocked.
// Counted at the store, the seam a host's driver sees. Offline.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Durable extends MemorySessionStore {
  reads = 0;
  override durability(): Durability { return 'durable'; }
  override async get(key: string): Promise<JsonObject | null> { if (key.endsWith(':thread')) this.reads += 1; return super.get(key); }
}

it('an unlocked resume reads the stored thread no more often than the turn needs', async () => {
  const durable = new Durable();
  const queue = [{ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'echo', arguments: { n: 1 } }] }];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'w', modes: { w: { tools: ['echo'], max_steps: 3, requires_approval: ['echo'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: () => 'ran' }),
    client: async () => (queue.shift() ?? { text: 'ok', finishReason: 'stop' }) as never,
  });
  const session = () => new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => durable }, stores: { ephemeral: 'm', durable: 'd' }, runtime })
    .for({ type: 'User', id: 1 }).session('reads');
  // A step parked in no run tree, so the resume takes no session lock.
  await parkAsRuntime(session(), [{ type: 'user', content: 'go' }, { type: 'assistant', content: '', tool_calls: [{ id: 'h1', name: 'echo', arguments: { n: 1 } }],
    tool_approval_requests: [{ approval_id: 'apr_h1', tool_call_id: 'h1', arguments_format: 1 }] }], ['echo']);
  await recordApproval(session(), 'apr_h1', true);
  expect(await session().resumedRunTree()).toBeNull();
  durable.reads = 0;
  await runtime.send(session(), '');
  // 7 reads: the decision's read below, the resolution's, the result and
  // step writes, the model step's and the settled re-read. Before round 18
  // the turn read the whole thread once more, unlocked, at its start (8).
  expect(durable.reads).toBe(7);
});
