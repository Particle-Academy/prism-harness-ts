import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest, LlmResponse, LlmToolCall, RunStep } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, RunBudget, RunContext, ToolRegistry } from '../src/index.js';

/** A new reply with a call that has no name is refused as a whole. Judged at the tools that ran, the stored rows, who is asked and the requests the client receives. */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const SCHEMA = { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };
const DONE: LlmResponse = { text: '{"ok":true}', finishReason: 'stop', structured: { ok: true } };
const WAYS = ['send', 'stream', 'structured'] as const;
type Way = typeof WAYS[number];
const call = (id: string, name: unknown): LlmToolCall => ({ id, name: name as string, arguments: { id } });

function rig(calls: LlmToolCall[], reply: Partial<LlmResponse> = {}) {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('no-name');
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const steps: RunStep[] = [];
  const tools = new ToolRegistry();
  for (const name of ['free', 'gated']) tools.register({ name, handle: (args: JsonObject) => { ran.push(String(args.id)); return name; } });
  const agent = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length === 1 ? { text: 'At once.', finishReason: 'tool_calls', toolCalls: calls, ...reply } : DONE;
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
const REFUSED = { code: 'tool_not_available' };

describe('a call without a name in a new reply', () => {
  const REPLIES: [string, LlmToolCall[]][] = [
    ['after a call that needs nobody', [call('a', 'free'), call('b', '')]],
    ['before a call that needs nobody', [call('b', ''), call('a', 'free')]],
    ['after a call that waits for a person', [call('a', 'gated'), call('b', '')]],
    ['alone', [call('b', '')]],
  ];
  for (const [label, calls] of REPLIES) {
    it.each(WAYS)(`${label}, %s: the reply is refused, no call runs, and nothing of it is stored`, async (way) => {
      const r = rig(calls);
      const answer = await r.turn(way, 'go').then(() => 'accepted', (error: { code?: unknown }) => error.code ?? error);
      expect({ answer, ran: r.ran, rows: await r.rows(), requests: r.requests.length }).toEqual({ answer: 'tool_not_available', ran: [], rows: ['user'], requests: 1 });
    });
  }

  it.each([['missing', undefined], ['null', null], ['a space', ' '], ['a character that shows nothing', String.fromCodePoint(0x200B)]])('the name is %s: the same', async (_what, name) => {
    const r = rig([call('a', 'free'), call('b', name)]);
    await expect(r.turn('send', 'go')).rejects.toMatchObject(REFUSED);
    expect({ ran: r.ran, rows: await r.rows() }).toEqual({ ran: [], rows: ['user'] });
  });

  it('the next message works, and the model reads nothing of the refused reply', async () => {
    const r = rig([call('a', 'free'), call('b', '')]);
    await expect(r.turn('send', 'go')).rejects.toMatchObject(REFUSED);
    await r.turn('send', 'again');
    expect({ ran: r.ran, rows: (r.requests.at(-1)!.messages as JsonObject[]).map((row) => row.type) }).toEqual({ ran: [], rows: ['user', 'user'] });
  });

  it('the steps end with an error that names the code, and tell no call and no text of the reply', async () => {
    const r = rig([call('a', 'free'), call('b', '')]);
    await expect(r.turn('stream', 'go')).rejects.toMatchObject(REFUSED);
    expect(r.steps.map((step) => step.type)).toEqual(['step_start', 'error']);
    expect(JSON.stringify(r.steps.at(-1))).toContain('tool_not_available');
  });
});

describe('controls', () => {
  it('the refused reply counts against the step and the cost budget', async () => {
    const context = RunContext.root('root', new RunBudget(6, 5));
    const r = rig([call('a', 'free'), call('b', '')], { costUsd: 0.5 });
    await expect(r.turn('send', 'go', context)).rejects.toMatchObject(REFUSED);
    expect([context.ledger.steps, context.ledger.costUsd]).toEqual([1, 0.5]);
  });

  it.each(['error', 'unknown'])('a reply that ended as %s keeps its own error, and no call runs', async (finishReason) => {
    const r = rig([call('a', 'free'), call('b', '')], { finishReason });
    await expect(r.turn('send', 'go')).rejects.toMatchObject({ code: 'model_step_failed' });
    expect(r.ran).toEqual([]);
  });
});
