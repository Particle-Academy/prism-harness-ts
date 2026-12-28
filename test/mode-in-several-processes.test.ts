import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest, Session } from '../src/index.js';
import { AgentRuntime, HarnessError, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';

/**
 * Processes that share the durable store, each with a short-lived store of its own, and workers of an earlier version on a
 * shared one. Which mode counts is judged by what ran, by who is asked, by what the model reads and by what is stored. Offline.
 */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}
/** Refuses the next write or delete when told to, as when the process stops right before it. */
class Memory extends MemorySessionStore {
  stops = false;
  override async put(key: string, payload: JsonObject, ttl: number | null = null): Promise<void> {
    if (this.stops) { this.stops = false; throw new Error('stopped'); }
    await super.put(key, payload, ttl);
  }
  override async forget(key: string): Promise<void> {
    if (this.stops) { this.stops = false; throw new Error('stopped'); }
    await super.forget(key);
  }
}

const ENTRIES = ['send()', 'sendStructured()', 'streamSteps()'] as const;
type Entry = (typeof ENTRIES)[number];
const GONE = 'Not run: pay is not available to this run.';
const ASK = "Not run: pay now needs a person's approval. Call the tool again if it is still needed, and the person will be asked.";
const MARK = { mode: null, forgotten: true };

/** Told `go`, the model asks once for `first` and `pay`. The default mode is `open`, which asks nobody. */
function world(entry: Entry) {
  const durable = new Durable();
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const during: { act: (() => Promise<unknown>) | null } = { act: null };
  const names = ['first', 'pay'];
  const mode = (tools: string[], requires_approval: string[]) => ({ system_prompt: 'S', tools, max_steps: 9, requires_approval });
  const tools = new ToolRegistry();
  for (const name of names) tools.register({ name, handle: async () => { ran.push(name); const act = during.act; during.act = null; await act?.(); return `${name} done`; } });
  const process = () => {
    const memory = new Memory();
    const open = (): Session => new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
    const runtime = new AgentRuntime({
      client: async (request) => {
        requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
        if ((request.messages.at(-1) as JsonObject).content !== 'go') return { text: 'done', finishReason: 'stop', structured: {} };
        return { text: '', finishReason: 'tool_calls', toolCalls: names.map((name, at) => ({ id: `c${at + 1}`, name, arguments: {} })) };
      },
      tools, modes: new ModeRegistry({ default: 'open', modes: { open: mode(names, []), asking: mode(names, names), without: mode(['first'], []) } }),
    });
    const send = async (prompt: string) => {
      if (entry === 'send()') return await runtime.send(open(), prompt);
      if (entry === 'sendStructured()') return await runtime.sendStructured(open(), prompt, { type: 'object' });
      const run = runtime.streamSteps(open(), prompt);
      for (;;) { const next = await run.next(); if (next.done === true) return next.value; }
    };
    const state = `${open().key()}:ephemeral`;
    return {
      memory, open, state,
      /** As 0.11.3 switches the mode: that field alone, the rest of the state as it was. */
      older: async (to: unknown): Promise<void> => { await memory.put(state, { ...await memory.get(state), mode: to } as JsonObject); },
      /** usingMode() that ends between its two writes. */
      stopped: async (to: string): Promise<void> => { memory.stops = true; await expect(open().usingMode(to)).rejects.toThrow('stopped'); },
      /** One turn: its error, the calls that wait, and what ran in it. */
      turn: async (prompt = 'go') => {
        ran.length = 0;
        try {
          const { pendingApprovals } = await send(prompt);
          return { error: null, waits: pendingApprovals.map((one) => one.toolCallId), ran: [...ran], ids: pendingApprovals.map((one) => one.id) };
        } catch (error) { return { error: error instanceof HarnessError ? error.code : error, waits: [], ran: [...ran], ids: [] }; }
      },
    };
  };
  const key = `${process().open().key()}:mode`;
  return {
    durable, during, process,
    entry: async (): Promise<unknown> => await durable.get(key),
    set: async (entry: JsonObject): Promise<void> => { await durable.put(key, entry); },
    lose: async (): Promise<void> => { await durable.forget(key); },
    /** The mode as a process reads it that has just started. */
    anew: async (): Promise<string | null> => await process().open().mode(),
    read: (): unknown => (requests.at(-1)!.messages as unknown as JsonObject[]).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).find((one) => one.tool_call_id === 'c2')?.result,
  };
}
type World = ReturnType<typeof world>;
type Process = ReturnType<World['process']>;

const ASKED = { error: null, waits: ['c1', 'c2'], ran: [] };
const RAN = { error: null, waits: [], ran: ['first', 'pay'] };
const REFUSED = { error: 'mode_not_configured', waits: [], ran: [] };

/** One turn in the first process, without the ids of its questions. */
async function turn(one: Process): Promise<unknown> {
  const { ids: _ids, ...rest } = await one.turn();
  return rest;
}

/** A turn begins in `open`, or, with both calls approved, in `asking`; `act` happens while `first` runs. */
async function while_(entry: Entry, approved: boolean, act: (w: World, one: Process, two: Process) => Promise<unknown>) {
  const w = world(entry), one = w.process(), two = w.process();
  await one.open().usingMode(approved ? 'asking' : 'open');
  if (approved) for (const id of (await one.turn()).ids) await recordApproval(one.open(), id, true);
  w.during.act = async () => await act(w, one, two);
  const { error, waits, ran } = await one.turn(approved ? '' : 'go');
  return { error, waits, ran, read: w.read() };
}

describe.each(ENTRIES)('through %s', (entry) => {
  describe('before a turn', () => {
    it('another process switched the mode: the switch counts, and the turn does not undo it', async () => {
      const w = world(entry), one = w.process(), two = w.process();
      await one.open().usingMode('open');
      await one.turn('hello');
      await two.open().usingMode('asking');
      expect({ turn: await turn(one), modes: [await one.open().mode(), await two.open().mode(), await w.anew()] }).toEqual({ turn: ASKED, modes: ['asking', 'asking', 'asking'] });
    });

    it('a worker of an earlier version switched the mode: the switch counts, and lasts', async () => {
      const w = world(entry), one = w.process();
      await one.open().usingMode('open');
      await one.older('asking');
      expect({ turn: await turn(one), anew: await w.anew() }).toEqual({ turn: ASKED, anew: 'asking' });
    });

    it('a mode of an earlier version was brought up by a turn, then another process switched it: the switch counts', async () => {
      const w = world(entry), one = w.process();
      await one.older('open');
      await one.turn('hello');
      await w.process().open().usingMode('asking');
      expect(await turn(one)).toEqual(ASKED);
    });

    it('usingMode() stopped between its two writes: the new mode counts', async () => {
      const w = world(entry), one = w.process();
      await one.open().usingMode('open');
      await one.stopped('asking');
      expect(await turn(one)).toEqual(ASKED);
    });

    it('usingMode() that asks for less stops between its two writes: the caller gets the error, the new mode counts, and a mode set again counts', async () => {
      const w = world(entry), one = w.process();
      await one.open().usingMode('asking');
      await one.stopped('open');
      const first = await turn(one);
      await one.open().usingMode('asking');
      expect({ first, again: await turn(one) }).toEqual({ first: RAN, again: ASKED });
    });

    it('forget() stops before it deletes the short-lived state: the caller gets the error, the mode is forgotten, and forget() works again', async () => {
      const w = world(entry), one = w.process();
      await one.open().usingMode('asking');
      one.memory.stops = true;
      await expect(one.open().forget()).rejects.toThrow('stopped');
      const first = await turn(one);
      await one.open().forget();
      expect({ first, entry: await w.entry(), state: await one.memory.get(one.state) }).toEqual({ first: RAN, entry: MARK, state: null });
    });

    it('forget() in another process, while this one still holds a mode: the default mode', async () => {
      const w = world(entry), one = w.process();
      await one.open().usingMode('asking');
      await w.process().open().forget();
      expect({ mode: await one.open().mode(), turn: await turn(one), entry: await w.entry() }).toEqual({ mode: null, turn: RAN, entry: MARK });
    });

    it('forget() on a session no mode was chosen for leaves the mark, and the default mode counts', async () => {
      const w = world(entry), one = w.process();
      await one.open().forget();
      expect({ entry: await w.entry(), turn: await turn(one) }).toEqual({ entry: MARK, turn: RAN });
    });

    it('usingMode() after forget(): the mode chosen last counts in each process', async () => {
      const w = world(entry), one = w.process(), two = w.process();
      await one.open().usingMode('open');
      await two.open().forget();
      await two.open().usingMode('asking');
      expect({ turn: await turn(one), entry: await w.entry() }).toEqual({ turn: ASKED, entry: { mode: 'asking' } });
    });

    it('the durable entry is lost: the mode this process holds counts, and the turn puts the entry back', async () => {
      const w = world(entry), one = w.process();
      await one.open().usingMode('asking');
      await w.lose();
      expect({ turn: await turn(one), entry: await w.entry() }).toEqual({ turn: ASKED, entry: { mode: 'asking' } });
    });

    it('the durable entry is lost while two processes hold different modes: the mode of the first turn is put back, and counts for both', async () => {
      const w = world(entry), one = w.process(), two = w.process();
      await two.open().usingMode('open');
      await one.open().usingMode('asking');
      await w.lose();
      await two.turn('hello');
      expect({ entry: await w.entry(), modes: [await one.open().mode(), await two.open().mode()], turn: await turn(one) }).toEqual({ entry: { mode: 'open' }, modes: ['open', 'open'], turn: RAN });
    });

    it.each<[string, JsonObject]>([['no mode and no mark', { mode: null }], ['a mark and no mode field', { forgotten: true }], ['a mark that says no', { mode: null, forgotten: false }], ['a mode that is no text', { mode: 7 }]])('the durable entry holds %s: the turn is refused, though this process holds a mode', async (_what, damaged) => {
      const w = world(entry), one = w.process();
      await one.open().usingMode('open');
      await w.set(damaged);
      expect(await turn(one)).toEqual(REFUSED);
    });

    it.each<[string, string | null, unknown]>([['no durable entry: the turn is refused', null, REFUSED], ['a durable entry: that one counts', 'asking', ASKED]])('the short-lived mode is no text, with %s', async (_what, chosen, wanted) => {
      const w = world(entry), one = w.process();
      if (chosen !== null) await w.process().open().usingMode(chosen);
      await one.older(7);
      expect(await turn(one)).toEqual(wanted);
    });

    it.each<[string, string[], unknown]>([['a mode that asks nobody', ['open'], RAN], ['a mode that asks', ['asking'], ASKED], ['a switch between two turns', ['open', 'asking'], ASKED]])('control, one process: %s', async (_what, modes, wanted) => {
      const one = world(entry).process();
      for (const to of modes) { await one.open().usingMode(to); await one.turn('hello'); }
      expect(await turn(one)).toEqual(wanted);
    });
  });

  describe('during a run', () => {
    const STOPS = { error: null, waits: [], ran: ['first'], read: ASK };

    it.each<[string, (w: World, one: Process, two: Process) => Promise<unknown>]>([
      ['another process switches the mode', async (_w, _one, two) => await two.open().usingMode('asking')],
      ['a worker of an earlier version switches the mode', async (_w, one) => await one.older('asking')],
      ['usingMode() stops between its two writes', async (_w, one) => await one.stopped('asking')],
      ['another process switches the mode and the short-lived state is lost', async (_w, one, two) => { await two.open().usingMode('asking'); await one.memory.forget(one.state); }],
      ['the mode is switched and its durable entry is lost', async (w, one) => { await one.open().usingMode('asking'); await w.lose(); }],
      ['another process calls forget() and then usingMode()', async (_w, _one, two) => { await two.open().forget(); await two.open().usingMode('asking'); }],
    ])('%s: a call that now needs a person does not run, and the model reads that', async (_what, act) => {
      expect(await while_(entry, false, act)).toEqual(STOPS);
    });

    it.each([['a call that needs nobody', false], ['an approved call', true]])('another process switches to a mode without the tool: %s does not run, and the model reads that', async (_call, approved) => {
      expect(await while_(entry, approved, async (_w, _one, two) => await two.open().usingMode('without'))).toEqual({ ...STOPS, read: GONE });
    });

    it('the durable entry holds no mode and no mark: the next call does not run, and the run ends with an error', async () => {
      expect(await while_(entry, false, async (w) => await w.set({ mode: null }))).toMatchObject({ error: 'mode_not_configured', ran: ['first'] });
    });

    it.each([['a call that needs nobody', false], ['an approved call', true]])('control, %s: forget() in another process leaves the run its mode', async (_call, approved) => {
      expect(await while_(entry, approved, async (_w, _one, two) => await two.open().forget())).toEqual({ ...RAN, read: 'pay done' });
    });

    it('control: the durable entry is lost and nobody switched the mode: the run goes on', async () => {
      expect(await while_(entry, false, async (w) => await w.lose())).toEqual({ ...RAN, read: 'pay done' });
    });
  });
});
