import { readFileSync as realReadFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';

// A copy of the classification that is not the canonical bytes is never
// used: every stored entry is then refused, so a changed file cannot widen
// what is sent. The file read is replaced with a changed copy, and the check
// reads only the refusal code and what ran.

let mutate: ((text: string) => string) | 'missing' | null = null;
vi.mock('node:fs', async (original) => {
  const actual = await original<typeof import('node:fs')>();
  return {
    ...actual,
    readFileSync: (...args: Parameters<typeof actual.readFileSync>) => {
      const target = String(args[0] instanceof URL ? args[0].pathname : args[0]);
      if (mutate !== null && target.endsWith('stored-item-kinds.json')) {
        if (mutate === 'missing') throw Object.assign(new Error('ENOENT'), { code: 'ENOENT' });
        return Buffer.from(mutate(actual.readFileSync(args[0], 'utf8') as string), 'utf8');
      }
      return actual.readFileSync(...args);
    },
  };
});

async function receive(changed: typeof mutate, outputItems: JsonValue[]): Promise<{ code: string | null; ran: number }> {
  mutate = changed;
  vi.resetModules();
  const { AgentRuntime, HarnessError, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry } = await import('../src/index.js');
  class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => new Durable() }, stores: { ephemeral: 'memory', durable: 'durable' } });
  const session = harness.for({ type: 'User', id: 1 }).session('mutation');
  let ran = 0;
  const tools = new ToolRegistry().register({ name: 'lookup', handle: () => { ran++; return 'ok'; } });
  const modes = new ModeRegistry({ default: 'open', modes: { open: { system_prompt: 'Go.', tools: ['lookup'], max_steps: 4 } } });
  let calls = 0;
  const agent = new AgentRuntime({ modes, tools, client: async () => (calls++ === 0
    ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'fc_1', name: 'lookup', arguments: {}, resultId: 'call_1' }], additionalContent: { output_items: outputItems } }
    : { text: 'done', finishReason: 'stop' }) });
  try {
    await agent.send(session, 'Go');
    return { code: null, ran };
  } catch (error) {
    return { code: error instanceof HarnessError ? error.code : `raw:${String(error)}`, ran };
  } finally {
    mutate = null;
  }
}

type JsonValue = import('../src/index.js').JsonValue;
const own = { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{}' };
const providerRun = { type: 'web_search_call', id: 'ws_1', status: 'completed' };
const result = { type: 'function_call_output', call_id: 'call_1', output: 'o' };

describe('a classification copy that is not the canonical bytes', () => {
  it('control: the canonical copy accepts a provider-run item and refuses a result', async () => {
    expect(await receive(null, [own, providerRun])).toEqual({ code: null, ran: 1 });
    expect(await receive(null, [own, result])).toEqual({ code: 'unreplayable_stored_content', ran: 0 });
    expect(realReadFileSync(new URL('../stored-item-kinds.json', import.meta.url)).length).toBeGreaterThan(0);
  });

  it('a copy that would accept a result is not used: the result is still refused', async () => {
    const widened = (text: string): string => text.replace(/("kind": "function_call_output",\s*"class": )"client_refused"/, '$1"replayed"');
    expect(widened(realReadFileSync(new URL('../stored-item-kinds.json', import.meta.url), 'utf8'))).not.toBe(realReadFileSync(new URL('../stored-item-kinds.json', import.meta.url), 'utf8'));
    expect(await receive(widened, [own, result])).toEqual({ code: 'unreplayable_stored_content', ran: 0 });
  });

  it('a copy changed by one byte refuses every stored entry, the provider-run item included', async () => {
    expect(await receive((text) => text.replace('"version": 1', '"version": 2'), [own, providerRun])).toEqual({ code: 'unreplayable_stored_content', ran: 0 });
  });

  it('a missing copy refuses every stored entry', async () => {
    expect(await receive('missing', [own, providerRun])).toEqual({ code: 'unreplayable_stored_content', ran: 0 });
  });
});
