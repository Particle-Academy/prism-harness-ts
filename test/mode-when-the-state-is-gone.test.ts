import { describe, expect, it } from 'vitest';
import type { HarnessTool, JsonObject, LlmRequest, Session } from '../src/index.js';
import { AgentRuntime, HarnessError, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';

/**
 * While a run is going, another worker switches the mode and the session's short-lived state is gone, as when its time ran
 * out. Judged by what ran, by who is asked and by what the model reads. Offline.
 */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const ENTRIES = ['send()', 'sendStructured()', 'streamSteps()'] as const;
type Entry = (typeof ENTRIES)[number];
interface At { memory: MemorySessionStore; durable: Durable; open: () => Session; state: string; mode: string }
const GONE = 'Not run: pay is not available to this run.';
const ASK = "Not run: pay now needs a person's approval. Call the tool again if it is still needed, and the person will be asked.";
/** What is left of the short-lived state: nothing, or what a run wrote anew. */
const LOSSES: [string, (at: At) => Promise<unknown>][] = [
  ['the state is gone', async ({ memory, state }) => await memory.forget(state)],
  ['the state is there again without a mode', async ({ memory, state }) => await memory.put(state, { run: { id: 'another', status: 'running' } })],
];

/** The model asks once for `first` and `pay`. `act` happens once: while `first` runs, or while the model answers. */
async function app(entry: Entry, asks: boolean, when: 'first runs' | 'the model answers', act: (at: At) => Promise<unknown>) {
  const memory = new MemorySessionStore(), durable = new Durable();
  const open = (): Session => new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const at: At = { memory, durable, open, state: `${open().key()}:ephemeral`, mode: `${open().key()}:mode` };
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const names = ['first', 'pay'];
  const tool = (name: string): HarnessTool => ({ name, handle: async () => { ran.push(name); if (name === 'first' && when === 'first runs') await act(at); return `${name} done`; } });
  const mode = (tools: string[], requires_approval: string[]) => ({ system_prompt: 'S', tools, max_steps: 9, requires_approval });
  const runtime = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      if (requests.length > 1) return { text: 'done', finishReason: 'stop', structured: {} };
      if (when === 'the model answers') await act(at);
      return { text: '', finishReason: 'tool_calls', toolCalls: names.map((name, n) => ({ id: `c${n + 1}`, name, arguments: {} })) };
    },
    tools: new ToolRegistry().register(tool('first')).register(tool('pay')),
    modes: new ModeRegistry({ default: 'open', modes: { open: mode(names, []), start: mode(names, asks ? names : []), without: mode(['first'], []), asking: mode(names, names) } }),
  });
  const send = async (prompt: string) => {
    if (entry === 'send()') return await runtime.send(open(), prompt);
    if (entry === 'sendStructured()') return await runtime.sendStructured(open(), prompt, { type: 'object' });
    const run = runtime.streamSteps(open(), prompt);
    for (;;) { const next = await run.next(); if (next.done === true) return next.value; }
  };
  await open().usingMode('start');
  const read = (): unknown => (requests.at(-1)!.messages as unknown as JsonObject[]).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).find((one) => one.tool_call_id === 'c2')?.result;
  /** One message; where the mode asks, both calls are approved and the run goes on. */
  const turn = async (): Promise<{ error: unknown; waits: string[] }> => {
    try {
      let { pendingApprovals } = await send('go');
      if (asks) {
        for (const { id } of pendingApprovals) await recordApproval(open(), id, true);
        ({ pendingApprovals } = await send(''));
      }
      return { error: null, waits: pendingApprovals.map((one) => one.toolCallId) };
    } catch (error) { return { error: error instanceof HarnessError ? error.code : error, waits: [] }; }
  };
  const { error, waits } = await turn();
  return { error, waits, ran, read: read() };
}

describe.each(ENTRIES)('through %s', (entry) => {
  describe.each(LOSSES)('%s after the mode was switched', (_what, lose) => {
    const switched = (to: string) => async (at: At): Promise<void> => { await at.open().usingMode(to); await lose(at); };

    it('a call that needed nobody and now needs a person does not run, and the model reads that', async () => {
      expect(await app(entry, false, 'first runs', switched('asking'))).toEqual({ error: null, waits: [], ran: ['first'], read: ASK });
    });

    it.each([['a call that needs nobody', false], ['an approved call', true]])('%s, whose tool the new mode does not have, does not run, and the model reads that', async (_call, asks) => {
      expect(await app(entry, asks, 'first runs', switched('without'))).toEqual({ error: null, waits: [], ran: ['first'], read: GONE });
    });

    it('while the model answers: the new mode says that a person is asked, and nothing runs', async () => {
      expect(await app(entry, false, 'the model answers', switched('asking'))).toMatchObject({ error: null, waits: ['c1', 'c2'], ran: [] });
    });
  });

  it.each([['a call that needs nobody', false], ['an approved call', true]])('the state is gone and the durable entry of the mode cannot be read: %s does not run, and the run ends with an error', async (_call, asks) => {
    expect(await app(entry, asks, 'first runs', async ({ memory, durable, state, mode }) => { await durable.put(mode, { mode: 7 }); await memory.forget(state); }))
      .toMatchObject({ error: 'mode_not_configured', ran: ['first'] });
  });

  it.each([['a call that needs nobody', false], ['an approved call', true]])('control, %s: forget() during the run leaves the run its mode', async (_call, asks) => {
    expect(await app(entry, asks, 'first runs', async ({ open }) => await open().forget())).toEqual({ error: null, waits: [], ran: ['first', 'pay'], read: 'pay done' });
  });

  it.each([['a call that needs nobody', false], ['an approved call', true]])('control, %s: the state is gone and nobody switched the mode: it runs', async (_call, asks) => {
    expect(await app(entry, asks, 'first runs', async ({ memory, state }) => await memory.forget(state))).toEqual({ error: null, waits: [], ran: ['first', 'pay'], read: 'pay done' });
  });
});
