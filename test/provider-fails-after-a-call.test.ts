import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry } from '../src/index.js';

/** A call that needs nobody runs in the first step, and the provider fails on the request after it. Judged by what ran and by what the model reads. Offline. */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

describe('control: the provider fails on the request after a call that needs nobody', () => {
  it.each(['send()', 'sendStructured()', 'streamSteps()'])('through %s: the step and the result are stored, and the next message runs nothing again and sends the model the result', async (entry) => {
    const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
    const ran: string[] = [];
    const requests: LlmRequest[] = [];
    const runtime = new AgentRuntime({
      client: async (request) => {
        requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
        if (requests.length === 1) return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'pay', arguments: {} }] };
        if (requests.length === 2) throw new Error('the provider is down');
        return { text: 'done', finishReason: 'stop', structured: {} };
      },
      tools: new ToolRegistry().register({ name: 'pay', handle: () => { ran.push('pay'); return 'paid'; } }),
      modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 6 } } }),
    });
    const send = async (prompt: string): Promise<void> => {
      if (entry === 'send()') await runtime.send(session, prompt);
      else if (entry === 'sendStructured()') await runtime.sendStructured(session, prompt, { type: 'object' });
      else for await (const _step of runtime.streamSteps(session, prompt));
    };
    const results = (rows: readonly JsonObject[]): unknown[] => rows.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((one) => [one.tool_call_id, one.result]);
    await expect(send('go')).rejects.toThrow('the provider is down');
    expect(results((await session.thread().messages()).map(({ message }) => message))).toEqual([['c1', 'paid']]);
    await send('next');
    expect({ ran, read: results(requests.at(-1)!.messages as unknown as JsonObject[]) }).toEqual({ ran: ['pay'], read: [['c1', 'paid']] });
  });
});
