import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordApproval, type JsonObject, type LlmRequest, type LlmResponse } from '../src/index.js';
import { body, PROVIDERS } from './support/sent-requests.js';

// A model's call to a tool its turn did not offer (no source supplies it, the
// mode does not list it, or the turn's own tool list left it out) is answered
// with the tool result "Not run: tool not available.", a fixed text that
// names no tool. It is never parked for a person, never started, never run,
// and the run goes on to the model's next step. An offered call in the same
// step still runs. Entered at send() with a scripted model. Oracle: the
// request bytes each provider map builds from what the model is sent next,
// the stored rows, and which handlers ran. Offline.

const UNOFFERED = 'Not run: tool not available.';

/** Every tool name in play: the fixed text carries none of them. */
const NAMES = ['echo', 'gated', 'outside', 'secret', 'ghost'];

/** case -> [mode tools, the turn's own tool list, the tool the model calls] */
const CASES: Record<string, [string[], string[] | undefined, string]> = {
  'no source supplies it': [['echo', 'gated'], undefined, 'ghost'],
  'registered, the mode does not list it': [['echo', 'gated'], undefined, 'outside'],
  'registered and gated, the mode does not list it': [['echo', 'gated'], undefined, 'secret'],
  'listed and gated, the turn\'s own tool list left it out': [['echo', 'gated'], ['echo'], 'gated'],
  'a wildcard mode, no source supplies it': [['*'], undefined, 'ghost'],
};

/** An in-memory store that declares itself durable, for an offline run. */
class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

function world(modeTools: string[], calls: { id: string; name: string; arguments: JsonObject }[]) {
  const counts: Record<string, number> = {};
  const tools = new ToolRegistry();
  for (const name of ['echo', 'gated', 'outside', 'secret']) tools.register({ name, handle: () => { counts[name] = (counts[name] ?? 0) + 1; return `${name} ok`; } });
  const modes = new ModeRegistry({ default: 'm', modes: { m: { tools: modeTools, requires_approval: ['gated', 'secret'], max_steps: 4 } } });
  const replies: LlmResponse[] = [
    { text: '', finishReason: 'tool_calls', toolCalls: calls },
    { text: 'Done.', finishReason: 'stop' },
  ];
  const requests: LlmRequest[] = [];
  const runtime = new AgentRuntime({ tools, modes, client: async (request) => {
    requests.push(request);
    const reply = replies.shift();
    if (reply === undefined) throw new Error('Unexpected extra model call');
    return reply;
  } });
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemory() }, stores: { ephemeral: 'memory', durable: 'durable' } });
  const session = harness.for({ type: 'User', id: 1 }).session('unoffered');
  return { runtime, session, counts, requests };
}

/** The tool result each provider is sent for `callId` in `request`. */
function sentResults(request: LlmRequest, callId: string): string[] {
  const messages = request.messages as JsonObject[];
  const out: string[] = [];
  for (const provider of PROVIDERS) {
    const sent = body(provider, messages);
    if (provider === 'openai_responses') {
      for (const item of sent.input as JsonObject[]) if (item.type === 'function_call_output' && item.call_id === callId) out.push(String(item.output));
    } else if (provider === 'openai_chat') {
      for (const message of sent.messages as JsonObject[]) if (message.role === 'tool' && message.tool_call_id === callId) out.push(String(message.content));
    } else {
      for (const message of sent.messages as JsonObject[]) {
        if (!Array.isArray(message.content)) continue;
        for (const block of message.content as JsonObject[]) {
          if (block.type === 'tool_result' && block.tool_use_id === callId) out.push(typeof block.content === 'string' ? block.content : JSON.stringify(block.content));
        }
      }
    }
  }
  return out;
}

describe('a call to a tool the turn did not offer is answered, never run', () => {
  for (const [label, [modeTools, turnTools, name]] of Object.entries(CASES)) {
    it(`${label}: answered with the fixed text, never asked about or run, and the run goes on`, async () => {
      const w = world(modeTools, [{ id: 'u1', name, arguments: { q: 1 } }]);
      const result = await w.runtime.send(w.session, 'go', turnTools);

      expect(result.finishReason).toBe('stop');
      expect(result.pendingApprovals).toEqual([]);
      expect(w.counts).toEqual({});
      expect(w.requests).toHaveLength(2);
      // What every provider is sent for the call: the fixed text, once per provider.
      expect(sentResults(w.requests[1]!, 'u1')).toEqual(PROVIDERS.map(() => UNOFFERED));
      for (const tool of NAMES) expect(UNOFFERED).not.toContain(tool);
      // As stored: one result, no approval request, no started row.
      const rows = (await w.session.thread().messages()).map((entry) => entry.message);
      const stored = JSON.stringify(rows);
      expect(rows.flatMap((row) => (Array.isArray(row.tool_approval_requests) ? row.tool_approval_requests : []))).toEqual([]);
      expect(rows.flatMap((row) => ((row.tool_results ?? []) as JsonObject[]).filter((entry) => entry.tool_call_id === 'u1').map((entry) => entry.result))).toEqual([UNOFFERED]);
      expect(stored).not.toContain('harness_started');
    });
  }

  it('an offered call in the same step still runs', async () => {
    const w = world(['echo', 'gated'], [{ id: 'u1', name: 'ghost', arguments: {} }, { id: 'e1', name: 'echo', arguments: { q: 2 } }]);
    const result = await w.runtime.send(w.session, 'go');

    expect(result.finishReason).toBe('stop');
    expect(w.counts).toEqual({ echo: 1 });
    expect(sentResults(w.requests[1]!, 'u1')).toEqual(PROVIDERS.map(() => UNOFFERED));
    expect(sentResults(w.requests[1]!, 'e1')).toEqual(PROVIDERS.map(() => 'echo ok'));
  });

  it('a step that parks records the call its turn did not offer by its call id, its approval id null', async () => {
    const w = world(['echo', 'gated'], [{ id: 'u1', name: 'ghost', arguments: {} }, { id: 'g1', name: 'gated', arguments: { q: 3 } }]);
    const result = await w.runtime.send(w.session, 'go');

    expect(result.pendingApprovals.map((approval) => approval.toolCallId)).toEqual(['g1']);
    const step = (await w.session.thread().messages()).map((entry) => entry.message).find((message) => message.type === 'assistant')!;
    // As stored: the record's bytes, one entry per call no source supplies.
    expect(JSON.stringify(step.harness_unsupplied)).toBe('[{"tool_call_id":"u1","approval_id":null}]');
  });

  it('a host step records a call it asks nothing about, whose tool is not offered, with its approval id null', async () => {
    const w = world(['echo', 'gated'], []);
    w.session.servedBy(w.runtime);
    await w.session.thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [{ id: 'h0', name: 'ghost', arguments: {} }, { id: 'h1', name: 'gated', arguments: {} }], tool_approval_requests: [{ approval_id: 'apr_h1', tool_call_id: 'h1', arguments_format: 1 }] }]);
    const step = (await w.session.thread().messages()).map((entry) => entry.message).find((message) => message.type === 'assistant')!;

    expect(JSON.stringify(step.harness_unsupplied)).toBe('[{"tool_call_id":"h0","approval_id":null}]');
    // Read back by call identity: the served call beside it still runs on its approval.
    await recordApproval(w.session, 'apr_h1', true);
    await w.runtime.send(w.session, '');
    expect(w.counts).toEqual({ gated: 1 });
  });

  it('a later turn replays the answer as stored, never as a call that may have run', async () => {
    const w = world(['echo', 'gated'], [{ id: 'u1', name: 'ghost', arguments: {} }]);
    await w.runtime.send(w.session, 'go');
    const replayed: LlmRequest[] = [];
    const runtime = new AgentRuntime({ tools: new ToolRegistry().register({ name: 'echo', handle: () => 'echo ok' }), modes: new ModeRegistry({ default: 'm', modes: { m: { tools: ['echo'] } } }),
      client: async (request) => { replayed.push(request); return { text: 'Ok.', finishReason: 'stop' }; } });
    await runtime.send(w.session, 'next');

    expect(sentResults(replayed[0]!, 'u1')).toEqual(PROVIDERS.map(() => UNOFFERED));
  });
});
