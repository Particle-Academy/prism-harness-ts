import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry } from '../src/index.js';

/**
 * A call that needed nobody has started, and its result could not be stored. It may have run, whatever mode the session is
 * in by then. Judged by what ran, by who is asked, by what is stored for the call and by what the model reads. Offline.
 */
const MAY = 'Tool call was interrupted, it may have run';
const ENTRIES = ['send()', 'sendStructured()', 'streamSteps()'] as const;
type Entry = (typeof ENTRIES)[number];

class Durable extends MemorySessionStore {
  gone = false;
  override durability(): 'durable' { return 'durable'; }
  override async put(key: string, payload: JsonObject, ttlSeconds?: number | null): Promise<void> {
    if (this.gone) throw new Error('The store is gone.');
    await super.put(key, payload, ttlSeconds);
  }
}

/** Told `go`, the model asks once for `pay`. The store goes away while `pay` runs. */
function app(mode: 'open' | 'asking', entry: Entry = 'send()') {
  const durable = new Durable();
  const memory = new MemorySessionStore();
  const harness = new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } });
  const session = () => harness.for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const modes = { open: { system_prompt: 'S', tools: ['pay'], max_steps: 9, requires_approval: [] }, asking: { system_prompt: 'S', tools: ['pay'], max_steps: 9, requires_approval: ['pay'] } };
  const runtime = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length > 1 ? { text: 'done', finishReason: 'stop', structured: {} }
        : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'pay', arguments: {} }] };
    },
    tools: new ToolRegistry().register({ name: 'pay', handle: () => { ran.push('pay'); durable.gone = true; return 'paid'; } }),
    modes: new ModeRegistry({ default: mode, modes }),
  });
  /** One turn; how many calls wait for a person after it. */
  const turn = async (prompt: string): Promise<number> => {
    if (entry === 'send()') return (await runtime.send(session(), prompt)).pendingApprovals.length;
    if (entry === 'sendStructured()') return (await runtime.sendStructured(session(), prompt, { type: 'object' })).pendingApprovals.length;
    const run = runtime.streamSteps(session(), prompt);
    for (;;) { const next = await run.next(); if (next.done === true) return next.value.pendingApprovals.length; }
  };
  const results = (rows: readonly JsonObject[]): unknown[] => rows.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((one) => one.result);
  /** The turns after it: the step is the newest one at first, and a message has replaced it at the end. */
  const later = async () => {
    const seen = [];
    for (const prompt of ['', 'next', 'more']) {
      const waiting = await turn(prompt);
      seen.push({ ran: [...ran], waiting, stored: results((await session().thread().messages()).map(({ message }) => message)), read: results(requests.at(-1)!.messages as unknown as JsonObject[]) });
    }
    return seen;
  };
  return { durable, session, turn, later };
}

const mayHaveRun = { ran: ['pay'], waiting: 0, stored: [], read: [MAY] };

describe('a call that needed nobody and has no result', () => {
  it.each(ENTRIES)('%s: the mode is switched to one that asks: the model reads that it may have run, nothing else is stored for it, and it does not run again', async (entry) => {
    const r = app('open', entry);
    await expect(r.turn('go')).rejects.toThrow('The store is gone.');
    r.durable.gone = false;
    await r.session().usingMode('asking');
    expect(await r.later()).toEqual([mayHaveRun, mayHaveRun, mayHaveRun]);
  });

  it('control, the mode stays: the same', async () => {
    const r = app('open');
    await expect(r.turn('go')).rejects.toThrow('The store is gone.');
    r.durable.gone = false;
    expect(await r.later()).toEqual([mayHaveRun, mayHaveRun, mayHaveRun]);
  });
});

it('control, a call a person was asked about and nobody answered: it has not run, and that is stored', async () => {
  const r = app('asking');
  expect(await r.turn('go')).toBe(1);
  const notAnswered = { ran: [], waiting: 0, stored: ['No approval response provided'], read: ['No approval response provided'] };
  expect(await r.later()).toEqual([notAnswered, notAnswered, notAnswered]);
});
