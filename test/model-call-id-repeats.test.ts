import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmResponse,
  type LlmToolCall,
} from '../src/index.js';

// A step runs none of its gated calls when two of its calls share the id the
// MODEL answers them by: a Responses call's call_id (its result id), any
// other call's id. Every decision on such a step is stored as a denial.
// Offline; every store is in memory; the model is a fake client.

const REPEATED = 'Tool call was not run because another call in this step has the same id';

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

let counter = 0;
function rig(turn: LlmResponse) {
  const ran: number[] = [];
  let model = 0;
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'guarded', modes: { guarded: { system_prompt: 'Careful.', tools: ['echo'], max_steps: 6, requires_approval: ['echo'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return 'ok'; } }),
    client: async (): Promise<LlmResponse> => (++model === 1 ? turn : { text: 'done', finishReason: 'stop' }),
  });
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' }, runtime: agent });
  counter += 1;
  return { session: harness.for({ type: 'User', id: 1 }).session(`model-ids-${counter}`), agent, ran };
}

const calls = (ids: [string, string | null][]): LlmToolCall[] => ids.map(([id, resultId], at) => ({ id, name: 'echo', arguments: { n: at + 1 }, ...(resultId === null ? {} : { resultId }) }));

const shapes: [string, LlmResponse][] = [
  ['Responses: two function_call items, different item ids, one call_id', {
    text: '', finishReason: 'tool_calls',
    toolCalls: calls([['fc_1', 'call_1'], ['fc_2', 'call_1']]),
    additionalContent: { output_items: [
      { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'echo', arguments: '{"n":1}', status: 'completed' },
      { type: 'function_call', id: 'fc_2', call_id: 'call_1', name: 'echo', arguments: '{"n":2}', status: 'completed' },
    ] },
  }],
  ['Anthropic: two tool_use blocks under one id', {
    text: '', finishReason: 'tool_calls',
    toolCalls: calls([['toolu_1', null], ['toolu_1', null]]),
    additionalContent: { content_blocks: [
      { type: 'tool_use', id: 'toolu_1', name: 'echo', input: { n: 1 } },
      { type: 'tool_use', id: 'toolu_1', name: 'echo', input: { n: 2 } },
    ] },
  }],
  ['Chat Completions: two calls under one id', { text: '', finishReason: 'tool_calls', toolCalls: calls([['call_1', null], ['call_1', null]]) }],
  ['Mistral: two calls under one id', { text: '', finishReason: 'tool_calls', toolCalls: calls([['D681PevKs', null], ['D681PevKs', null]]) }],
];

describe('a step whose calls share the id the model answers them by runs none of its gated calls', () => {
  for (const [title, turn] of shapes) {
    it(`${title}: both approved, resumed: nothing runs, and both decisions are stored as denials`, async () => {
      const r = rig(turn);
      const parked = await r.agent.send(r.session, 'go');
      expect(parked.finishReason).toBe('awaiting_approval');
      expect(parked.pendingApprovals).toHaveLength(2);
      for (const approval of parked.pendingApprovals) await recordApproval(r.session, approval.id, true);
      await r.agent.send(r.session, '');

      expect(r.ran).toEqual([]);
      const stored = (await r.session.thread().messages()).map((entry) => entry.message);
      const decisions = stored.filter((row) => row.type === 'tool_result').flatMap((row) => (row.tool_approval_responses ?? []) as JsonObject[]);
      expect([...new Set(decisions.map((decision) => decision.approval_id))].sort()).toEqual(parked.pendingApprovals.map((approval) => approval.id).sort());
      expect(decisions.every((decision) => decision.approved === false)).toBe(true);
      const results = stored.filter((row) => row.type === 'tool_result').flatMap((row) => row.tool_results as JsonObject[]);
      expect(results.map((entry) => entry.result)).toEqual([REPEATED, REPEATED]);
    });
  }
});
