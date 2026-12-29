import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  ToolRegistry,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type LlmToolCall,
  type RunStep,
} from '../src/index.js';

// A new reply that gives two of its calls one id is refused: none of its calls
// runs and nothing of it is stored. Judged at the tools that ran, the stored
// rows and the requests the client receives. Offline.

const SCHEMA = { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };
const DONE: LlmResponse = { text: '{"ok":true}', finishReason: 'stop', structured: { ok: true } };
const WAYS = ['send', 'stream', 'structured'] as const;
type Way = typeof WAYS[number];
const call = (id: unknown, name: string, n: number): LlmToolCall => ({ id: id as string, name, arguments: { n } });

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

function rig(calls: LlmToolCall[], reply: Partial<LlmResponse> = {}) {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('one-id');
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const steps: RunStep[] = [];
  const tools = new ToolRegistry();
  for (const name of ['free', 'gated']) tools.register({ name, handle: (args) => { ran.push(`${name} ${String(args.n)}`); return name; } });
  const agent = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length === 1 ? { text: 'Two at once.', finishReason: 'tool_calls', toolCalls: calls, ...reply } : DONE;
    },
    tools,
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['free', 'gated'], max_steps: 6, requires_approval: ['gated'] } } }),
  });
  const turn = async (way: Way, prompt: string, context?: RunContext): Promise<void> => {
    if (way === 'send') await agent.send(session, prompt, undefined, context);
    else if (way === 'structured') await agent.sendStructured(session, prompt, SCHEMA, undefined, context);
    else for await (const step of agent.streamSteps(session, prompt, undefined, context)) steps.push(step);
  };
  const rows = async (): Promise<unknown[]> => (await session.thread().messages()).map(({ message }) => message.type);
  return { ran, requests, steps, turn, rows };
}
const REFUSED = { code: 'duplicate_tool_call_id' };

describe('two calls of a new reply under one id', () => {
  for (const [label, names] of [['both need nobody', ['free', 'free']], ['one waits for a person', ['free', 'gated']], ['both wait for a person', ['gated', 'gated']]] as const) {
    it.each(WAYS)(`${label}, %s: the reply is refused, no call runs, and nothing of it is stored`, async (way) => {
      const r = rig([call('c', names[0], 1), call('c', names[1], 2)]);
      await expect(r.turn(way, 'go')).rejects.toMatchObject(REFUSED);
      expect(r.ran).toEqual([]);
      expect(await r.rows()).toEqual(['user']);
      expect(r.requests).toHaveLength(1);
    });
  }

  it('beside a call with an id of its own: that one does not run either', async () => {
    const r = rig([call('a', 'free', 1), call('c', 'free', 2), call('c', 'free', 3)]);
    await expect(r.turn('send', 'go')).rejects.toMatchObject(REFUSED);
    expect(r.ran).toEqual([]);
  });

  it('the number 7 and the text "7", which are stored as one id: the reply is refused', async () => {
    const r = rig([call(7, 'free', 1), call('7', 'free', 2)]);
    await expect(r.turn('send', 'go')).rejects.toMatchObject(REFUSED);
    expect(r.ran).toEqual([]);
  });

  it('the next message works, and the model reads nothing of the refused reply', async () => {
    const r = rig([call('c', 'free', 1), call('c', 'free', 2)]);
    await expect(r.turn('send', 'go')).rejects.toMatchObject(REFUSED);
    await r.turn('send', 'again');
    expect(r.ran).toEqual([]);
    expect((r.requests.at(-1)!.messages as JsonObject[]).map((row) => row.type)).toEqual(['user', 'user']);
  });

  it('the steps end with an error that names the code, and tell no call and no text of the reply', async () => {
    const r = rig([call('c', 'free', 1), call('c', 'free', 2)]);
    await expect(r.turn('stream', 'go')).rejects.toMatchObject(REFUSED);
    expect(r.steps.map((step) => step.type)).toEqual(['step_start', 'error']);
    expect(JSON.stringify(r.steps.at(-1))).toContain('duplicate_tool_call_id');
  });

  it('the refused reply still counts against the step and the cost budget', async () => {
    const context = RunContext.root('root', new RunBudget(6, 5));
    const r = rig([call('c', 'free', 1), call('c', 'free', 2)], { costUsd: 0.5 });
    await expect(r.turn('send', 'go', context)).rejects.toMatchObject(REFUSED);
    expect([context.ledger.steps, context.ledger.costUsd]).toEqual([1, 0.5]);
  });
});

describe('control: what is not two calls under one id', () => {
  it.each([['no id at all', '', ''], ['an id and the same with a space', 'c', 'c ']])('%s: both calls run', async (_what, first, second) => {
    const r = rig([call(first, 'free', 1), call(second, 'free', 2)]);
    await r.turn('send', 'go');
    expect(r.ran).toEqual(['free 1', 'free 2']);
  });

  it.each(['error', 'unknown'])('a reply that ended as %s keeps its own error, and no call runs', async (finishReason) => {
    const r = rig([call('c', 'free', 1), call('c', 'free', 2)], { finishReason });
    await expect(r.turn('send', 'go')).rejects.toMatchObject({ code: 'model_step_failed' });
    expect(r.ran).toEqual([]);
  });
});
