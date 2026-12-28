import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest, LlmResponse, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';

/** The short-lived half of a session is lost, as after a restart with a memory store. Judged by what ran, who is asked, what the model is offered and the errors the caller gets. */
class Durable extends MemorySessionStore {
  /** Once, right before the lock of the stored mode is taken. */
  before: (() => Promise<unknown>) | null = null;
  fails: 'get' | 'put' | null = null;
  override durability(): 'durable' { return 'durable'; }
  #check(kind: 'get' | 'put', key: string): void { if (this.fails === kind && key.endsWith(':mode')) throw new Error(`store ${kind} failure`); }
  override async get(key: string): Promise<JsonObject | null> { this.#check('get', key); return await super.get(key); }
  override async put(key: string, payload: JsonObject, ttl: number | null = null): Promise<void> { this.#check('put', key); await super.put(key, payload, ttl); }
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttl?: number, wait?: number): Promise<T> {
    const act = key.endsWith(':mode') ? this.before : null;
    if (act !== null) { this.before = null; await act(); }
    return await super.withLock(key, callback, ttl, wait);
  }
}

/** A session store that knows only the keys of 0.11.3: what it is given under another key is not kept. */
class OlderKeys extends Durable {
  override async put(key: string, payload: JsonObject, ttl: number | null = null): Promise<void> { if (!key.endsWith(':mode')) await super.put(key, payload, ttl); }
}

const pay = (id: string): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: [{ id, name: 'pay', arguments: { to: id } }] });

/** The default mode has two tools and asks nobody; the mode `careful` has one and asks about it. */
function app(streamed = false, durable: Durable = new Durable()) {
  let ephemeral = new MemorySessionStore();
  const ran: string[] = [];
  const offered: string[][] = [];
  const replies: LlmResponse[] = [];
  let during: (() => Promise<unknown>) | null = null;
  const tools = new ToolRegistry()
    .register({ name: 'pay', handle: (args: JsonObject) => { ran.push(String(args.to)); return 'paid'; } })
    .register({ name: 'look', handle: () => 'seen' });
  const runtime = new AgentRuntime({
    client: async (request: LlmRequest) => {
      offered.push(request.tools.map(({ name }) => name).sort());
      const act = during; during = null; await act?.();
      return replies.shift() ?? { text: 'done', finishReason: 'stop' };
    },
    tools,
    modes: new ModeRegistry({ default: 'open', modes: { open: { system_prompt: 'S', tools: ['pay', 'look'], max_steps: 6 }, careful: { system_prompt: 'S', tools: ['pay'], max_steps: 6, requires_approval: ['pay'] } } }),
  });
  const open = (): Session => new PrismHarness({ drivers: { m: () => ephemeral, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  return {
    durable, ran, offered, replies, open,
    lose: (): void => { ephemeral = new MemorySessionStore(); },
    /** The short-lived half as 0.11.3 wrote it. */
    older: async (mode: string): Promise<void> => { await ephemeral.put(`${open().key()}:ephemeral`, { mode }); },
    refuseEphemeral: (): void => { ephemeral.put = async () => { throw new Error('store put failure'); }; },
    whileItAnswers: (act: () => Promise<unknown>): void => { during = act; },
    /** One turn; the calls it leaves waiting, as pairs of approval id and call id. */
    send: async (prompt: string): Promise<[string, string][]> => {
      const pairs = ({ pendingApprovals }: { pendingApprovals: readonly { id: string; toolCallId: string }[] }): [string, string][] => pendingApprovals.map(({ id, toolCallId }) => [id, toolCallId]);
      if (!streamed) return pairs(await runtime.send(open(), prompt));
      const run = runtime.streamSteps(open(), prompt);
      for (;;) { const next = await run.next(); if (next.done === true) return pairs(next.value); }
    },
  };
}

type App = ReturnType<typeof app>;
/** A new message to which the model answers with a payment: who is asked, what ran and what the model was offered. */
async function next(r: App): Promise<unknown> {
  r.replies.push(pay('next'));
  const waits = (await r.send('pay again')).map(([, call]) => call);
  return { waits, ran: r.ran, offered: r.offered.at(-1) };
}
const ASKED = { waits: ['next'], ran: [], offered: ['pay'] };
const DEFAULT = { waits: [], ran: ['next'], offered: ['look', 'pay'] };

describe.each([['send()', false], ['streamSteps()', true]])('through %s', (_name, streamed) => {
  it('a new message after the loss runs in the mode that was chosen: its tools, and its question', async () => {
    const r = app(streamed);
    await r.open().usingMode('careful');
    await r.send('hello');
    r.lose();
    expect(await next(r)).toEqual(ASKED);
  });

  it('an approved call runs after the loss, and a further call of that run asks as before', async () => {
    const r = app(streamed);
    await r.open().usingMode('careful');
    r.replies.push(pay('first'));
    const [[approval] = ['']] = await r.send('go');
    await recordApproval(r.open(), approval, true);
    r.lose();
    r.replies.push(pay('second'));
    const waits = (await r.send('')).map(([, call]) => call);
    expect({ waits, ran: r.ran }).toEqual({ waits: ['second'], ran: ['first'] });
  });

  it('a mode 0.11.3 stored outlives the loss once a turn has run', async () => {
    const r = app(streamed);
    await r.older('careful');
    await r.send('hello');
    r.lose();
    expect(await next(r)).toEqual(ASKED);
  });

  it('a mode chosen while a run was going outlives the loss', async () => {
    const r = app(streamed);
    await r.open().usingMode('open');
    r.whileItAnswers(async () => await r.open().usingMode('careful'));
    await r.send('hello');
    r.lose();
    expect(await next(r)).toEqual(ASKED);
  });

  it('a mode chosen while a turn starts is not undone by that turn', async () => {
    const r = app(streamed);
    await r.older('open');
    r.durable.before = async () => await r.open().usingMode('careful');
    await r.send('hello');
    const before = await r.open().mode();
    r.lose();
    expect({ before, after: await r.open().mode() }).toEqual({ before: 'careful', after: 'careful' });
  });

  it('a mode the application no longer configures is refused after the loss, and the model is not asked', async () => {
    const r = app(streamed);
    await r.open().usingMode('removed');
    r.lose();
    await expect(r.send('hello')).rejects.toMatchObject({ code: 'mode_not_configured' });
    expect(r.offered).toEqual([]);
  });

  it('when the stored mode cannot be read after the loss, the turn fails and the model is not asked', async () => {
    const r = app(streamed);
    await r.open().usingMode('careful');
    r.lose();
    r.durable.fails = 'get';
    await expect(r.send('hello')).rejects.toThrow('store get failure');
    expect(r.offered).toEqual([]);
  });

  it('a stored mode that is no text is refused after the loss and the model is not asked, until forget()', async () => {
    for (const damaged of [{}, { mode: 5 }, { mode: null }]) {
      const r = app(streamed);
      await r.open().usingMode('careful');
      await r.durable.put(`${r.open().key()}:mode`, damaged);
      r.lose();
      await expect(r.send('hello')).rejects.toMatchObject({ code: 'mode_not_configured' });
      expect(r.offered).toEqual([]);
      await r.open().forget();
      expect(await next(r)).toEqual(DEFAULT);
    }
  });

  it.each([['at once', false], ['and the loss', true]])('control: forget() goes back to the default mode, %s', async (_when, lost) => {
    const r = app(streamed);
    await r.open().usingMode('careful');
    await r.send('hello');
    await r.open().forget();
    if (lost) r.lose();
    expect(await next(r)).toEqual(DEFAULT);
  });

  it('control: a mode 0.11.3 stored and lost before a turn ran is not known: the default mode', async () => {
    const r = app(streamed);
    await r.older('careful');
    r.lose();
    expect(await next(r)).toEqual(DEFAULT);
  });

  it('control: with a store that does not keep the new key, the chosen mode counts while its state is there', async () => {
    const r = app(streamed, new OlderKeys());
    await r.open().usingMode('careful');
    await r.send('hello');
    expect(await next(r)).toEqual(ASKED);
  });
});

describe('a mode of which one copy cannot be written', () => {
  it('the durable one: the caller gets the error, and the mode is not switched', async () => {
    const r = app();
    r.durable.fails = 'put';
    await expect(r.open().usingMode('careful')).rejects.toThrow('store put failure');
    expect(await r.open().mode()).toBeNull();
  });

  it('control, the short-lived one: the caller gets the error', async () => {
    const r = app();
    r.refuseEphemeral();
    await expect(r.open().usingMode('careful')).rejects.toThrow('store put failure');
  });
});
