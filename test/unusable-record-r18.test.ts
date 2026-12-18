import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import * as toolArguments from '../src/tool-arguments.js';
import { usableArguments } from '../src/tool-arguments.js';

/**
 * Round 18, thr-0055 (release lead ruling): unusable arguments are RECORDED as
 * the marker "]" with `arguments_malformed: true`, as the reference's core does
 * (ToolCall::UNUSABLE_ARGUMENTS_RECORD). The raw text the model sent is never
 * stored, and a stored record can never become a runnable call: not on a
 * resume, not through an approval, not through the decoder's repair step.
 */
const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const RAW = '{"city": "Paris" SECRET-ish raw text';

class Rig {
  readonly ran: JsonObject[] = [];
  readonly queue: LlmResponse[] = [];
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;
  constructor(gated: boolean) {
    const modes = new ModeRegistry({ default: 'work', modes: { work: { system_prompt: 'Work.', tools: ['weather'], max_steps: 6, requires_approval: gated ? ['weather'] : [] } } });
    const tools = new ToolRegistry().register({ name: 'weather', handle: async (args: JsonObject) => { this.ran.push(args); return 'Sunny'; } });
    this.runtime = new AgentRuntime({ modes, tools, client: async () => this.queue.shift() ?? { text: 'Done.', finishReason: 'stop' } });
    class Store extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }
    const store = new Store();
    this.harness = new PrismHarness({ drivers: { ephemeral: () => store, durable: () => store }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime: this.runtime });
  }
  session(): Session { return this.harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session; }
  async stored(): Promise<JsonObject[]> { return await this.session().thread().readerRows(); }
}

const callsOf = (rows: JsonObject[]): JsonObject[] => rows.filter((row) => row.type === 'assistant').flatMap((row) => (row.tool_calls as JsonObject[] | undefined) ?? []);

describe('the unusable-arguments record', () => {
  it('is one named constant, spelled as the reference spells it', () => {
    expect((toolArguments as Record<string, unknown>).UNUSABLE_ARGUMENTS_RECORD).toBe(']');
  });

  it('can never be read back as arguments, whatever is appended or repaired', () => {
    const record = ']';
    expect(usableArguments(record)).toBeNull();
    // The decoder's one repair step (escaping control characters inside
    // strings) and any appended text: a leading "]" never decodes.
    for (const tail of ['', '{}', '[]', '\n', '\t{"a":1}', ' ', '"x"', '\u0000', '}', ']']) {
      expect(usableArguments(record + tail), JSON.stringify(tail)).toBeNull();
    }
  });

  it('is what the runtime stores for arguments the model sent unusable; the raw text is never stored, and the call never runs', async () => {
    const r = new Rig(false);
    r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'm1', name: 'weather', arguments: RAW as unknown as JsonObject }] });
    await r.runtime.send(r.session(), 'Weather?');

    const stored = await r.stored();
    expect(callsOf(stored).find((call) => call.id === 'm1')).toMatchObject({ arguments: ']', arguments_malformed: true });
    expect(JSON.stringify(stored)).not.toContain('SECRET-ish');
    expect(r.ran).toEqual([]);

    // Read back on a resume and on a new message: still never run.
    await r.runtime.send(r.session(), '');
    await r.runtime.send(r.session(), 'Again.');
    expect(r.ran).toEqual([]);
  });

  it('never runs through an approval: a gated call recorded with the marker, approved, does not run', async () => {
    const r = new Rig(true);
    await r.session().thread().record([{ type: 'user', content: 'Weather?' },
      { type: 'assistant', content: '', additional_content: {}, tool_calls: [{ id: 'h1', name: 'weather', arguments: ']', arguments_malformed: true }],
        tool_approval_requests: [{ approval_id: 'apr_h', tool_call_id: 'h1', arguments_format: 1 }] }]);
    await recordApproval(r.session(), 'apr_h', true).catch(() => undefined);
    await r.runtime.send(r.session(), '').catch(() => undefined);
    expect(r.ran).toEqual([]);
  });
});
