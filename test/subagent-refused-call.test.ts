import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolAuthorizer,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type JsonValue,
} from '../src/index.js';

// A subagent's step waits for a person at two calls, both are approved, and the
// application's policy refuses the first one. Judged by what ran and by what
// the subagent's model reads. Offline.

const NOT_AUTHORIZED = 'Not run: this call to pay is not authorized.';
const ENDED = 'Not run: an earlier call in this step was refused by the tool authorization policy, and the subagent run ended.';

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

async function rig() {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  const modes = new ModeRegistry({ default: 'parent', modes: {
    parent: { system_prompt: 'P', tools: ['payer'], max_steps: 8, subagents: { payer: { mode: 'child', max_steps: 8 } } },
    child: { system_prompt: 'C', tools: ['pay'], max_steps: 8, requires_approval: ['pay'] },
  } });
  const parent = harness.for({ type: 'User', id: 1 }).session('support');
  await parent.usingMode('parent');
  const ran: JsonValue[] = [];
  const requests: JsonObject[][] = [];
  const policy = { refuses: true };
  const agent = new AgentRuntime({
    modes,
    authorizer: new ToolAuthorizer({ enabled: true, call: (_session, _tool, args) => !(policy.refuses && args.to === 'A') }),
    tools: new ToolRegistry().register({ name: 'pay', handle: (args: JsonObject) => { ran.push(args.to ?? null); return `pay: ${String(args.to)}`; } }),
    client: async (request) => {
      requests.push(structuredClone(request.messages) as JsonObject[]);
      return requests.length === 1
        ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'pay', arguments: { to: 'A' } }, { id: 'c2', name: 'pay', arguments: { to: 'B' } }] }
        : { text: 'done', finishReason: 'stop' };
    },
  });
  const subagent = modes.resolve('parent').subagents.payer!;
  const tool = new SubagentRunner(harness, agent).tool(subagent, parent, RunContext.root('root', new RunBudget(30)), 'root');
  const child = harness.for(parent.participant).session(subagent.scopeUnder(parent.scope));
  const read = (id: string): JsonValue[] => (requests.at(-1) ?? []).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === id).map((entry) => entry.result!);
  return { agent, child, policy, ran, read, ask: async (task: string) => await tool.handle({ task }) };
}

describe('a subagent with two approved calls, the first refused by the application', () => {
  it('ends its run there: neither call runs, also when the subagent is called again and the policy would allow it', async () => {
    const r = await rig();
    await r.ask('Pay both.');
    const ids = (await r.child.thread().messages()).flatMap(({ message }) => (message.tool_approval_requests ?? []) as JsonObject[]).map((one) => String(one.approval_id));
    expect([r.ran, ids.length]).toEqual([[], 2]);
    for (const id of ids) await recordApproval(r.child, id, true);
    await r.ask('Go on.');
    // The run ended before another request, so the model has read nothing yet.
    expect([r.ran, r.read('c1'), r.read('c2')]).toEqual([[], [], []]);

    r.policy.refuses = false;
    await r.agent.send(r.child, '');
    await r.ask('Try again.');
    await r.agent.send(r.child, 'next');
    expect([r.ran, r.read('c1'), r.read('c2')]).toEqual([[], [NOT_AUTHORIZED], [ENDED]]);
  });
});
