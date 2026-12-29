import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordDecisions,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type LlmToolCall,
} from '../src/index.js';
import { storedStep } from './support/stored-step.js';

// G-402: the replay a provider is sent keeps every result of a step. Results
// are folded by call id, tool name and arguments, occurrence by occurrence,
// never by call id alone, so two calls that share an id keep a result each.
// Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

describe('G-402: the replay keeps a result for each call that shares an id', () => {
  for (const [label, calls] of [
    ['two gated calls with the same id and different arguments', [{ id: 'c', name: 'echo', arguments: { n: 1 } }, { id: 'c', name: 'echo', arguments: { n: 2 } }]],
    ['an ungated and a gated call with the same id and different arguments', [{ id: 'c', name: 'free', arguments: { n: 1 } }, { id: 'c', name: 'echo', arguments: { n: 2 } }]],
  ] as [string, LlmToolCall[]][]) {
    const resumed = async () => {
      const harness = new PrismHarness({
        drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemory() },
        stores: { ephemeral: 'memory', durable: 'durable' },
      });
      const session = harness.for({ type: 'User', id: 1 }).session('replay');
      const requests: LlmRequest[] = [];
      const ran: string[] = [];
      const agent = new AgentRuntime({
        modes: new ModeRegistry({ default: 'guarded', modes: { guarded: { system_prompt: 'Careful.', tools: ['echo', 'free'], max_steps: 6, requires_approval: ['echo'] } } }),
        tools: new ToolRegistry()
          .register({ name: 'echo', handle: () => { ran.push('echo'); return 'ok'; } })
          .register({ name: 'free', handle: (args: JsonObject) => { ran.push('free'); return `free:${String(args.n)}`; } }),
        client: async (request: LlmRequest): Promise<LlmResponse> => {
          requests.push(request);
          return { text: 'done', finishReason: 'stop' };
        },
      });
      const parked = await storedStep(session, calls, ['echo', 'free'], { free: 'free:1' });
      await recordDecisions(session, parked.pendingApprovals.map((p) => ({ approvalId: p.id, approved: true })));
      await agent.send(session, '');

      return { session, sent: requests.at(-1)!.messages as JsonObject[], ran };
    };
    const results = (rows: readonly JsonObject[]): JsonObject[] => rows.filter((row) => row.type === 'tool_result').flatMap((row) => row.tool_results as JsonObject[]);
    const named = (entries: readonly JsonObject[]): unknown[] => entries.map((entry) => [entry.tool_call_id, entry.tool_name, (entry.args as JsonObject).n]).sort();
    const each = calls.map((call) => [call.id, call.name, (call.arguments as JsonObject).n]).sort();

    it(`${label}: the next request sends one result per call`, async () => {
      expect(named(results((await resumed()).sent))).toEqual(each);
    });

    it(`${label}: the next request sends one result per call, and the stored rows hold one for each, with the result a call had before once more beside them`, async () => {
      const { session, sent, ran } = await resumed();
      const shown = results(sent);
      expect(named(shown)).toEqual(each);
      // The output of the call that needed nobody is still shown.
      for (const call of calls.filter((candidate) => candidate.name === 'free')) {
        expect(shown.some((entry) => entry.result === `free:${String((call.arguments as JsonObject).n)}`)).toBe(true);
      }
      // One stored outcome per call, each occurrence, never one per id. The row that ends a step repeats what its calls had before.
      expect(named(results((await session.thread().messages()).map((entry) => entry.message)))).toEqual([...each, ...each.filter(([, name]) => name === 'free')].sort());
      // Two calls under one id: none that waits runs, and the other is not run again.
      expect(ran).toEqual([]);
    });
  }
});
