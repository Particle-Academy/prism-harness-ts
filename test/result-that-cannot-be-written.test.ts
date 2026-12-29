import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';

// A tool that ran and handed back something JSON cannot hold. The step keeps
// the results of its other calls, the model is told that the tool ran, and no
// later send runs a tool of the step again. Judged at what ran, the stored
// results and the requests the client receives. Offline.

const UNWRITABLE = 'The tool ran, but its result could not be written as JSON, so it is not shown. Running it again may repeat what it did.';

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

function rig(value: () => unknown, gated: boolean) {
  const store = new Durable();
  const memory = new MemorySessionStore();
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const next: LlmResponse[] = [];
  const open = () => new PrismHarness({ drivers: { m: () => memory, d: () => store }, stores: { ephemeral: 'm', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('unwritable');
  const names = ['first', 'middle', 'last'];
  const registry = new ToolRegistry();
  for (const name of names) registry.register({ name, handle: () => { ran.push(name); return name === 'middle' ? value() : name.toUpperCase(); } });
  const agent = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return next.shift() ?? { text: 'done', finishReason: 'stop' };
    },
    tools: registry,
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: names, max_steps: 6, requires_approval: gated ? names : [] } } }),
  });
  const session = open();
  const results = (rows: JsonObject[]): [unknown, unknown][] => rows.filter((row) => row.type === 'tool_result')
    .flatMap((row) => (row.tool_results ?? []) as JsonObject[]).map((entry) => [entry.tool_name, entry.result]);
  const stored = async (): Promise<[unknown, unknown][]> => results((await session.thread().messages()).map((entry) => entry.message));
  const sent = (): [unknown, unknown][] => results(requests.at(-1)!.messages as JsonObject[]);
  /** The model asks for all three tools; a person approves them when they wait. */
  const go = async () => {
    next.push({ text: '', finishReason: 'tool_calls', toolCalls: names.map((name) => ({ id: `c_${name}`, name, arguments: {} })) });
    const { pendingApprovals, ...first } = await agent.send(session, 'go');
    if (!gated) return first;
    expect(ran).toEqual([]);
    for (const pending of pendingApprovals) await recordApproval(session, pending.id, true);
    return agent.send(session, '');
  };
  return { open, agent, ran, stored, sent, go };
}

const itself = (): unknown => { const value: Record<string, unknown> = {}; value.self = value; return value; };
const throwing = (error: unknown) => (): unknown => ({ toJSON: () => { throw error; } });
const shapes: [string, () => unknown][] = [
  ['a BigInt', () => ({ total: 1n })],
  ['an object that contains itself', itself],
  ['an object whose toJSON throws', throwing(new Error('SECRET'))],
  ['a function', () => () => 'x'],
  ['a symbol', () => Symbol('x')],
  ['an object whose toJSON gives undefined', () => ({ toJSON: () => undefined })],
];
const expected = (middle: string): [string, string][] => [['first', 'FIRST'], ['middle', middle], ['last', 'LAST']];

for (const [path, gated] of [['on a first run', false], ['on a resumed run', true]] as const) {
  describe(`a tool's result that cannot be written as JSON, ${path}`, () => {
    it.each(shapes)('%s: each tool runs, the other results are kept, and the model is told the tool ran', async (_name, value) => {
      const r = rig(value, gated);
      const response = await r.go();
      expect(r.ran).toEqual(['first', 'middle', 'last']);
      expect(await r.stored()).toEqual(expected(UNWRITABLE));
      expect(r.sent()).toEqual(expected(UNWRITABLE));
      expect(response.finishReason).toBe('stop');
    });

    it('afterwards, on a session object opened anew: no tool of the step runs again, and the model still has all three results', async () => {
      const r = rig(() => ({ total: 1n }), gated);
      // Whether or not this throws, the next sends must not run a tool again.
      await r.go().catch(() => undefined);
      const session = r.open();
      for (const prompt of ['', 'next']) {
        await r.agent.send(session, prompt);
        expect(r.sent()).toEqual(expected(UNWRITABLE));
      }
      expect(r.ran).toEqual(['first', 'middle', 'last']);
    });
  });
}

describe('what a tool hands back, beside those', () => {
  it('a result whose toJSON throws the refusal of a call, approved: the model is told the tool ran, not that it was refused', async () => {
    const r = rig(throwing(HarnessError.callNotAuthorized('middle')), true);
    await r.go();
    expect(r.ran).toEqual(['first', 'middle', 'last']);
    expect(r.sent()).toEqual(expected(UNWRITABLE));
  });

  it.each([['undefined', undefined], ['null', null]])('%s is still sent as the text null', async (_name, value) => {
    const r = rig(() => value, false);
    await r.go();
    expect(r.ran).toEqual(['first', 'middle', 'last']);
    expect(await r.stored()).toEqual(expected('null'));
    expect(r.sent()).toEqual(expected('null'));
  });
});
