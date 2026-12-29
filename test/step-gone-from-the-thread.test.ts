import { describe, expect, it } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordApproval, type JsonObject, type LlmResponse } from '../src/index.js';
import { answersWhenReplaced, stepAt, type StoredRow } from '../src/stored-outcomes.js';

// The thread is cleared while a call of a step runs: the calls behind it no
// longer have a step, so none of them starts. Judged at what ran. Offline.

class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

function rig(asks: boolean, meanwhile: JsonObject[]) {
  const durable = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('cleared');
  const ran: string[] = [];
  const replies: LlmResponse[] = [{ text: '', finishReason: 'tool_calls', toolCalls: ['ALICE', 'BOB'].map((to, at) => ({ id: `c${at + 1}`, name: 'pay', arguments: { to } })) }];
  const agent = new AgentRuntime({
    client: async () => replies.shift() ?? { text: 'done', finishReason: 'stop' },
    tools: new ToolRegistry().register({ name: 'pay', handle: async (args) => {
      ran.push(String(args.to));
      await session.thread().clear();
      if (meanwhile.length > 0) await session.thread().record(meanwhile);
      return 'paid';
    } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 8, requires_approval: asks ? ['pay'] : [] } } }),
  });
  return { session, agent, ran };
}

describe('the thread is cleared while the first of two calls runs', () => {
  it.each<[string, boolean, JsonObject[]]>([
    ['calls that need nobody', false, []],
    ['calls that need nobody, and other rows are stored at once', false, [{ type: 'user', content: 'Something else.' }, { type: 'assistant', content: 'An answer.' }]],
    ['approved calls', true, []],
  ])('%s: the second one does not start, now or later', async (_what, asks, meanwhile) => {
    const { session, agent, ran } = rig(asks, meanwhile);
    const { pendingApprovals } = await agent.send(session, 'go');
    for (const { id } of pendingApprovals) await recordApproval(session, id, true);
    for (let turn = 0; turn < 2; turn += 1) await agent.send(session, '');
    expect(ran).toEqual(['ALICE']);
  });
});

it('a row without a tool call, and a place without a row, is no step', () => {
  const rows: StoredRow[] = [{ position: 1, message: { type: 'user', content: 'go' }, runId: null }, { position: 2, message: { type: 'assistant', content: 'An answer.' }, runId: 'run_1', harness: true }];
  expect([stepAt(rows, 1), stepAt(rows, 5), stepAt(rows, -1)]).toEqual([undefined, undefined, undefined]);
  expect([answersWhenReplaced(rows, 2), answersWhenReplaced(rows, 9)]).toEqual([undefined, undefined]);
});
