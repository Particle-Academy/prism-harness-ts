import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, type JsonObject, type LlmRequest, type Session } from '../src/index.js';
import { requestView, threadView } from '../src/thread-rows.js';
import { readerRows } from '../src/thread.js';
import { body, PROVIDERS } from './support/sent-requests.js';

/**
 * Round 18, thr-0055 (release lead ruling): a call whose arguments are not
 * usable is recorded and viewed as the reference's core records it: the marker
 * "]" (UNUSABLE_ARGUMENTS_RECORD), flagged `arguments_malformed: true`. The raw
 * text is never stored or sent, and "]" can never decode, so a record read back
 * never runs. Only "" is {} (thr-0056). It is never sent as
 * it is: a client refuses it before building the request (prism-ts 0.13.0,
 * malformed_tool_call_arguments), which the request oracle here models.
 */
const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const corpus = JSON.parse(readFileSync(new URL('./fixtures/harness-thread-rows.json', import.meta.url), 'utf8')) as {
  cases: Array<{ id: string; place?: JsonObject[] }>;
};

function asStored(rows: readonly JsonObject[]): JsonObject[] {
  return readerRows(rows.map((row) => {
    const { harness, run_id: _runId, ...message } = row;
    return { message, harness: harness === true };
  }));
}

const callsOf = (rows: JsonObject[]): JsonObject[] => rows.filter((row) => row.type === 'assistant').flatMap((row) => row.tool_calls as JsonObject[]);

describe('malformed stored arguments (thr-0055)', () => {
  const place = corpus.cases.find((candidate) => candidate.id === 'thr-0055')!.place!;

  it('the request view carries the marker "]", flagged, never the raw text and never a made-up {}', () => {
    const calls = callsOf(requestView(asStored(place)));
    // The host's identical raw copy is dropped; its different raw value is another call.
    expect(calls.map((call) => call.arguments)).toEqual([']', ']']);
    for (const call of calls) {
      expect(Object.keys(call).slice(0, 4)).toEqual(['id', 'name', 'arguments', 'arguments_malformed']);
      expect(call.arguments_malformed).toBe(true);
    }
  });

  it('the reader view carries the same flag', () => {
    const calls = callsOf(threadView(asStored(place)));
    expect(calls.length).toBeGreaterThan(0);
    expect(calls.every((call) => call.arguments_malformed === true && call.arguments === ']')).toBe(true);
  });

  it('a usable call, and "" (thr-0056), carry no flag', () => {
    const rows = asStored([
      { type: 'user', content: 'Go', harness: true },
      { type: 'assistant', content: '', tool_calls: [{ id: 'a', name: 't', arguments: '' }, { id: 'b', name: 't', arguments: '{"n":1}' }, { id: 'c', name: 't', arguments: { n: 2 } }], tool_approval_requests: [] },
    ]);
    const calls = callsOf(requestView(rows));
    expect(calls.map((call) => call.arguments)).toEqual([{}, { n: 1 }, { n: 2 }]);
    expect(calls.some((call) => 'arguments_malformed' in call)).toBe(false);
  });

  it('a flag a host stored on a usable call is not carried: only the view sets it', () => {
    const rows = asStored([
      { type: 'user', content: 'Go', harness: true },
      { type: 'assistant', content: '', tool_calls: [{ id: 'a', name: 't', arguments: { n: 1 }, arguments_malformed: true }], tool_approval_requests: [] },
    ]);
    const calls = [...callsOf(requestView(rows)), ...callsOf(threadView(rows))];
    expect(calls.some((call) => 'arguments_malformed' in call)).toBe(false);
  });

  it.each(PROVIDERS)('the %s request oracle refuses a flagged call instead of sending it', (provider) => {
    expect(() => body(provider, requestView(asStored(place)))).toThrow('malformed_tool_call_arguments');
  });

  it('a runtime turn hands the client the flag, so a refusing client sends nothing and no tool runs', async () => {
    const ran: string[] = [];
    const sent: LlmRequest[] = [];
    const modes = new ModeRegistry({ default: 'work', modes: { work: { system_prompt: 'Work.', tools: ['weather'], max_steps: 4 } } });
    const tools = new ToolRegistry().register({ name: 'weather', handle: async () => { ran.push('weather'); return 'Sunny'; } });
    const runtime = new AgentRuntime({
      modes, tools,
      client: async (request) => {
        sent.push(request);
        for (const provider of PROVIDERS) body(provider, request.messages as JsonObject[]);
        return { text: 'Done.', finishReason: 'stop' };
      },
    });
    class Store extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }
    const store = new Store();
    const harness = new PrismHarness({ drivers: { ephemeral: () => store, durable: () => store }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime });
    const session = harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
    await session.thread().record([{ type: 'user', content: 'Weather?' },
      { type: 'assistant', content: '', additional_content: {}, tool_calls: [{ id: 'h1', name: 'weather', arguments: 'not json' }], tool_approval_requests: [] }]);

    await expect(runtime.send(session, 'Again.')).rejects.toThrow('malformed_tool_call_arguments');
    expect(sent).toHaveLength(1);
    const flagged = callsOf(sent[0]!.messages as JsonObject[]).find((call) => call.id === 'h1');
    expect(flagged).toMatchObject({ arguments: ']', arguments_malformed: true });
    expect(JSON.stringify(sent[0]!.messages)).not.toContain('not json');
    expect(ran).toEqual([]);
  });
});
