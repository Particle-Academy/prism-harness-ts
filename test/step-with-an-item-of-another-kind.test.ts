import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry } from '../src/index.js';

/** A reply holds a call that needs nobody beside an item of a kind the harness does not know. Judged by what ran, the stored rows and the next request. */
class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

const ITEMS: JsonObject[] = [
  { type: 'later_kind_call', id: 'x_1', call_id: 'x_call_1', input: 'left as it came' },
  { type: 'function_call', id: 'fc_1', call_id: 'c1', name: 'look', arguments: '{"nr":1}' },
];

type Entry = 'send()' | 'sendStructured()' | 'streamSteps()';

function app() {
  const durable = new Durable(), memory = new MemorySessionStore();
  const session = (): Session => new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const ran: number[] = [];
  const requests: LlmRequest[] = [];
  const runtime = new AgentRuntime({
    client: async (request: LlmRequest) => {
      requests.push(request);
      if (requests.length > 1) return { text: 'done', finishReason: 'stop', structured: {} };
      return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'look', arguments: { nr: 1 } }], additionalContent: { output_items: ITEMS } };
    },
    tools: new ToolRegistry().register({ name: 'look', handle: (args: JsonObject) => { ran.push(Number(args.nr)); return `seen ${String(args.nr)}`; } }),
    modes: new ModeRegistry({ default: 'chat', modes: { chat: { tools: ['look'], max_steps: 6 } } }),
  });
  const turns: Record<Entry, (prompt: string) => Promise<unknown>> = {
    'send()': async (prompt) => await runtime.send(session(), prompt),
    'sendStructured()': async (prompt) => await runtime.sendStructured(session(), prompt, { type: 'object' }),
    'streamSteps()': async (prompt) => { const run = runtime.streamSteps(session(), prompt); for (;;) { const next = await run.next(); if (next.done === true) return next.value; } },
  };
  return { session, ran, requests, turns };
}

/** The calls and results of a list of rows, in order. */
const pairs = (rows: readonly JsonObject[]): string[] => rows.flatMap((row) => [
  ...(Array.isArray(row.tool_calls) ? row.tool_calls as JsonObject[] : []).map((call) => `call ${String(call.id)}`),
  ...(Array.isArray(row.tool_results) ? row.tool_results as JsonObject[] : []).map((result) => `result ${String(result.tool_call_id)}: ${String(result.result)}`),
]);

describe('a call beside an item of a kind the harness does not know', () => {
  it.each(['send()', 'sendStructured()', 'streamSteps()'] as const)('through %s: it runs, the step is stored with its items, its call and its result, and the next turn runs nothing again', async (entry) => {
    const r = app();
    await r.turns[entry]('look');
    const rows = (await r.session().thread().messages()).map(({ message }) => message);
    const step = rows.find((row) => Array.isArray(row.tool_calls) && row.tool_calls.length > 0);
    expect({ ran: r.ran, stored: pairs(rows), items: (step?.additional_content as JsonObject | undefined)?.output_items }).toEqual({ ran: [1], stored: ['call c1', 'result c1: seen 1'], items: ITEMS });

    await r.turns[entry]('go on');
    expect({ ran: r.ran, sent: pairs(r.requests.at(-1)!.messages as readonly JsonObject[]) }).toEqual({ ran: [1], sent: ['call c1', 'result c1: seen 1'] });
  });
});
