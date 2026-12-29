import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, type Durability, type JsonObject, type LlmResponse } from '../src/index.js';

// G-387 round 18, N1: a client that keys a step's tool calls from 1 (as a
// core does when a reasoning item comes first: a sparse array, or a JSON
// object {"1": call}) still has its step stored, run and replayed as a LIST
// of its calls, in order. A shape that is not a list at all holds no calls: the
// reply's text is stored and returned, and nothing runs. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Durable extends MemorySessionStore { override durability(): Durability { return 'durable'; } }

function rig(calls: unknown, text = '') {
  const ran: number[] = [];
  const sent: JsonObject[][] = [];
  let n = 0;
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'w', modes: { w: { tools: ['echo'], max_steps: 3 } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return `ran:${String(args.n)}`; } }),
    client: async (request) => {
      sent.push(JSON.parse(JSON.stringify(request.messages)) as JsonObject[]);
      return (++n === 1 ? { text, finishReason: 'tool_calls', toolCalls: calls } : { text: 'ok', finishReason: 'stop' }) as unknown as LlmResponse;
    },
  });
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('n1');
  return { runtime, session, ran, sent };
}

const first = { id: 'c1', name: 'echo', arguments: { n: 1 } };
const second = { id: 'c2', name: 'echo', arguments: { n: 2 } };
const sparse: unknown[] = [];
sparse[1] = first;
sparse[2] = second;

for (const [label, calls] of [['a sparse array keyed from 1', sparse], ['an object keyed from "1"', { 1: first, 2: second }]] as const) {
  it(`${label}: the step is stored and sent as a list of its calls, and each call runs once`, async () => {
    const r = rig(calls);
    const response = await r.runtime.send(r.session, 'go');

    expect(response.finishReason).toBe('stop');
    expect(r.ran).toEqual([1, 2]);
    const step = (await r.session.thread().messages()).map(({ message }) => message).find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls));
    expect(Array.isArray(step?.tool_calls)).toBe(true);
    expect((step!.tool_calls as JsonObject[]).map((call) => call.id)).toEqual(['c1', 'c2']);
    const replayed = r.sent.at(-1)!.find((row) => row.type === 'assistant');
    expect((replayed!.tool_calls as JsonObject[]).map((call) => call.id)).toEqual(['c1', 'c2']);
  });
}

/** One turn, by each way an app drives one; what it returns as its text. */
const WAYS: [string, (r: ReturnType<typeof rig>, prompt: string) => Promise<string>][] = [
  ['send', async (r, prompt) => (await r.runtime.send(r.session, prompt)).text],
  ['stream', async (r, prompt) => {
    const steps = r.runtime.streamSteps(r.session, prompt);
    for (;;) { const next = await steps.next(); if (next.done === true) return next.value.text; }
  }],
];

describe.each(WAYS)('a reply whose calls are no plain list (%s)', (_way, turn) => {
  it.each<[string, unknown]>([
    ['an object that holds a call under a name', { first }],
    ['one call and no list around it', first],
    ['an object with a number and a name as keys', { 1: first, more: second }],
    ['a map', new Map([[1, first]])],
    ['a text', 'echo'],
    ['a number', 1],
    ['a truth value', true],
  ])('%s: the text is stored and returned, there are no calls, and nothing runs', async (_what, calls) => {
    const r = rig(calls, 'Here you are.');
    expect(await turn(r, 'go')).toBe('Here you are.');
    expect(r.ran).toEqual([]);
    expect(r.sent).toHaveLength(1);
    const replies = (await r.session.thread().messages()).map(({ message }) => message).filter((row) => row.type === 'assistant');
    expect(replies.map((row) => [row.content, row.tool_calls, row.tool_approval_requests])).toEqual([['Here you are.', [], []]]);

    // The conversation goes on from the stored reply.
    expect(await turn(r, 'next')).toBe('ok');
    expect(r.ran).toEqual([]);
    expect(r.sent.at(-1)!.map((row) => row.content)).toEqual(['go', 'Here you are.', 'next']);
  });

  it('null in the list is no call: the text is stored, and the other calls run once each', async () => {
    const r = rig([null, first, null, second], 'Here you are.');
    expect(await turn(r, 'go')).toBe('ok');
    expect(r.ran).toEqual([1, 2]);
    const step = (await r.session.thread().messages()).map(({ message }) => message).find((row) => row.type === 'assistant')!;
    expect(step.content).toBe('Here you are.');
    expect((step.tool_calls as JsonObject[]).map((call) => call.id)).toEqual(['c1', 'c2']);
  });

  it('null in place of the list: the text is stored and returned, and nothing runs', async () => {
    const r = rig(null, 'Here you are.');
    expect(await turn(r, 'go')).toBe('Here you are.');
    expect(r.ran).toEqual([]);
    expect((await r.session.thread().messages()).map(({ message }) => message.content)).toEqual(['go', 'Here you are.']);
  });
});
