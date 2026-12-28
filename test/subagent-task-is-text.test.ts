import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolRegistry,
  type JsonObject,
  type LlmRequest,
  type RunStep,
} from '../src/index.js';

// A subagent is given the task the call holds, or it does not start. Judged at
// the requests the client receives, the child's stored thread and what the
// parent's model reads. Offline.

const NOT_TEXT = 'The [researcher] subagent did not start: its task has to be text.';

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

async function rig(args: JsonObject = {}) {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  const modes = new ModeRegistry({ default: 'parent', modes: {
    parent: { system_prompt: 'P', tools: ['researcher'], max_steps: 8, subagents: { researcher: { mode: 'child', max_steps: 2 } } },
    child: { system_prompt: 'C', tools: [], max_steps: 2 },
  } });
  const parent = harness.for({ type: 'User', id: 1 }).session('support');
  await parent.usingMode('parent');
  const requests: { parent: LlmRequest[]; child: LlmRequest[] } = { parent: [], child: [] };
  const tools = new ToolRegistry();
  const agent = new AgentRuntime({
    client: async (request) => {
      const of = request.systemPrompt === 'C' ? 'child' : 'parent';
      requests[of].push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      if (of === 'child') return { text: 'The child answered.', finishReason: 'stop' };
      return requests.parent.length === 1 ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c', name: 'researcher', arguments: args }] } : { text: 'done', finishReason: 'stop' };
    },
    modes, tools,
  });
  const subagent = modes.resolve('parent').subagents.researcher!;
  const context = RunContext.root('root', new RunBudget(8));
  const tool = new SubagentRunner(harness, agent).tool(subagent, parent, context, 'root');
  tools.register(tool);
  const child = harness.for(parent.participant).session(subagent.scopeUnder(parent.scope));
  return { agent, parent, tool, requests, childRows: async () => await child.thread().messages() };
}

describe('the task of a call to a subagent', () => {
  it.each([['a number', 5], ['an object', { find: 'x' }], ['a list', ['x']], ['true', true], ['null', null]])('is %s: the subagent does not start, and the text says why', async (_what, task) => {
    const r = await rig();
    expect(await r.tool.handle({ task })).toBe(NOT_TEXT);
    expect(r.requests.child).toEqual([]);
    expect(await r.childRows()).toEqual([]);
  });

  it('is not text, in a run: the parent\'s model reads why, and the step is told as refused', async () => {
    const r = await rig({ task: { find: 'x' } });
    const steps: RunStep[] = [];
    for await (const step of r.agent.streamSteps(r.parent, 'go')) steps.push(step);
    expect(r.requests.child).toEqual([]);
    expect((r.requests.parent.at(-1)!.messages as JsonObject[]).flatMap((row) => (row.tool_results ?? []) as JsonObject[]).map((entry) => entry.result)).toEqual([NOT_TEXT]);
    expect(steps.flatMap((step) => (step.type === 'tool_result' ? [step.ok] : []))).toEqual([false]);
  });

  it('control: is text: the subagent is sent exactly that', async () => {
    const r = await rig();
    expect(await r.tool.handle({ task: 'Find x.' })).toBe('The child answered.');
    expect((r.requests.child[0]!.messages as JsonObject[]).map((row) => row.content)).toEqual(['Find x.']);
  });
});
