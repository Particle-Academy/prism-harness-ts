import { describe, expect, it } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, type JsonObject } from '../src/index.js';

// The application is told once of each call of a step it recorded that does not
// run and for which nothing is stored. Judged by the run steps. Offline.

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

function rig() {
  const durable = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('told');
  const ran: string[] = [];
  const agent = new AgentRuntime({
    client: async () => ({ text: 'done', finishReason: 'stop' }),
    tools: new ToolRegistry().register({ name: 'pay', handle: (args) => { ran.push(String(args.to)); return 'paid'; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 8, requires_approval: ['pay'] } } }),
  });
  /** The application records a step with one call that two questions ask about: it never runs. */
  const step = async (id: string): Promise<void> => {
    await session.thread().record([{
      type: 'assistant', content: '', tool_calls: [{ id, name: 'pay', arguments: { to: 'ALICE' }, result_id: null, reasoning_id: null, reasoning_summary: null }], additional_content: {},
      tool_approval_requests: ['q1', 'q2'].map((one) => ({ approval_id: one, tool_call_id: id, arguments_format: 1 })), harness_tool_names: ['pay'],
    } as JsonObject]);
  };
  /** The ids of the calls one run tells the application of. */
  const told = async (): Promise<string[]> => {
    const ids: string[] = [];
    for await (const one of agent.streamSteps(session, '')) if (one.type === 'tool_result') ids.push(one.toolCallId);
    return ids;
  };
  return { session, ran, step, told };
}

/** So that the next step is not recorded in the same millisecond. */
const later = async (): Promise<void> => { await new Promise((resolve) => { setTimeout(resolve, 20); }); };

describe('a call that does not run and for which nothing is stored', () => {
  it('the application is told of it once', async () => {
    const r = rig();
    await r.step('c1');
    expect([await r.told(), await r.told(), r.ran]).toEqual([['c1'], [], []]);
  });

  it.each([['another id', 'c1', 'c2'], ['the same id', 'c1', 'c1'], ['no id, as the first', '', '']])('after the thread was cleared, a call in the same place with %s: the application is told of that one too, once', async (_what, first, second) => {
    const r = rig();
    await r.step(first);
    expect(await r.told()).toEqual([first]);
    await r.session.thread().clear();
    await later();
    await r.step(second);
    expect([await r.told(), await r.told(), r.ran]).toEqual([[second], [], []]);
  });

  it('calls of one step that share an id are told apart by their place', async () => {
    const { session } = rig();
    const step = { position: 1, recordedAt: '2026-01-01T00:00:00.000Z' };
    const [first, second] = [{ at: 0, id: '' }, { at: 1, id: '' }];
    expect([await session.tellingOnce(step, [first]), await session.tellingOnce(step, [first, second]), await session.tellingOnce(step, [first, second])]).toEqual([[0], [1], []]);
  });
});
