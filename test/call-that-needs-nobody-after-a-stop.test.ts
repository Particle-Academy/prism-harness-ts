import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, RunBudget, RunContext, ToolAuthorizer, ToolRegistry } from '../src/index.js';

/** A reply holds three calls that need nobody, and the run is stopped before the second one. Judged by what ran, the answer the app gets and what the model reads. Offline. */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const NOT_STARTED = 'Not run: this run was stopped before this call was started. Call the tool again if it is still needed.';
const STOPS = ['the run is cancelled', 'its time is over'] as const;

describe.each(STOPS)('%s', (stop) => {
  it.each([
    ['send()', 'the first call runs'], ['sendStructured()', 'the first call runs'], ['streamSteps()', 'the first call runs'],
    ['send()', 'the offer policy is asked about the second'], ['send()', 'the call policy is asked about the second'],
    ['send()', 'the model answers'], ['streamSteps()', 'the model answers'],
  ])('through %s, while %s: no call that has not started runs, and the model reads that; the result of one that ran stays', async (entry, when) => {
    const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
    const context = RunContext.root('root', new RunBudget(6, null, 60));
    let over = false;
    context.ledger.elapsedSeconds = () => (over ? 61 : 0);
    const halt = (): void => { if (stop === 'its time is over') over = true; else context.ledger.cancel('my own reason'); };
    const ran: string[] = [];
    const requests: LlmRequest[] = [];
    const ask = (policy: string, tool: string): boolean => { if (when === `the ${policy} policy is asked about the second` && tool === 'two' && ran.includes('one')) halt(); return true; };
    const tools = new ToolRegistry();
    for (const name of ['one', 'two', 'three']) tools.register({ name, handle: () => { ran.push(name); if (name === 'one' && when === 'the first call runs') halt(); return `${name} done`; } });
    const runtime = new AgentRuntime({
      client: async (request) => {
        requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
        if (requests.length === 1 && when === 'the model answers') halt();
        return requests.length > 1 ? { text: 'done', finishReason: 'stop', structured: {} }
          : { text: '', finishReason: 'tool_calls', toolCalls: ['one', 'two', 'three'].map((name, at) => ({ id: `c${at + 1}`, name, arguments: {} })) };
      },
      tools, modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['one', 'two', 'three'], max_steps: 6 } } }),
      authorizer: new ToolAuthorizer({ enabled: true, offer: (_session, tool) => ask('offer', tool.name), call: (_session, tool) => ask('call', tool.name) }),
    });
    const send = async (prompt: string, within?: RunContext) => {
      if (entry === 'send()') return await runtime.send(session, prompt, undefined, within);
      if (entry === 'sendStructured()') return await runtime.sendStructured(session, prompt, { type: 'object' }, undefined, within);
      const run = runtime.streamSteps(session, prompt, undefined, within);
      for (;;) { const next = await run.next(); if (next.done === true) return next.value; }
    };
    const first = when === 'the model answers' ? [] : ['one'];
    const { finishReason, toolCalls } = await send('go', context);
    expect({ ran, finishReason, toolCalls, asked: requests.length }).toEqual({ ran: first, finishReason: 'budget_exhausted', toolCalls: first, asked: 1 });
    await send('next');
    const read = (requests.at(-1)!.messages as unknown as JsonObject[]).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((one) => one.result);
    expect({ ran, read }).toEqual({ ran: first, read: [first.length > 0 ? 'one done' : NOT_STARTED, NOT_STARTED, NOT_STARTED] });
  });
});
