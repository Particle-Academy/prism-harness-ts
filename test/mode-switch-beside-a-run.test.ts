import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest, Session } from '../src/index.js';
import { AgentRuntime, HarnessError, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, RunBudget, RunContext, ToolAuthorizer, ToolRegistry } from '../src/index.js';

/**
 * Another worker changes the session right before a chosen write: at once when nobody holds the lock of the session's
 * settings, else as soon as it is free. No waiting. Judged by what ran, who is asked, and the mode and the tools of the
 * next turn.
 */
type Act = () => Promise<unknown>;
type Moment = 'answer' | 'tool' | 'offer' | 'call';
type Entry = 'send()' | 'sendStructured()' | 'streamSteps()';

function app({ streamed = false, first = 'open' }: { streamed?: boolean; first?: string } = {}) {
  let place: { at: (state: JsonObject) => boolean; act: Act } | null = null;
  let later: Act | null = null;
  let inside = 0;
  /** Set: the lock of the session's settings is held by another worker and stays so. */
  const lock = { held: false };
  class Memory extends MemorySessionStore {
    override async put(key: string, payload: JsonObject, ttl: number | null = null): Promise<void> {
      if (place !== null && key.endsWith(':ephemeral') && place.at(payload)) {
        const { act } = place; place = null;
        if (inside > 0) later = act; else await act();
      }
      await super.put(key, payload, ttl);
    }
  }
  class Durable extends MemorySessionStore {
    override durability(): 'durable' { return 'durable'; }
    override async withLock<T>(key: string, callback: () => T | Promise<T>, ttl?: number, wait?: number): Promise<T> {
      if (!key.endsWith(':mode')) return await super.withLock(key, callback, ttl, wait);
      if (lock.held) throw HarnessError.sessionLocked(key, 0);
      const result = await super.withLock(key, async () => { inside += 1; try { return await callback(); } finally { inside -= 1; } }, ttl, wait);
      const act = later; later = null;
      await act?.();
      return result;
    }
  }
  const memory = new Memory(), durable = new Durable();
  const open = (): Session => new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  const offered: string[][] = [];
  /** The mode, the model and the provider of each request. */
  const used: { mode: string; model: string; provider: string }[] = [];
  const during: Record<Moment, Act | null> = { answer: null, tool: null, offer: null, call: null };
  const once = async (which: Moment): Promise<void> => { const act = during[which]; during[which] = null; await act?.(); };
  const mode = (name: string, tools: string[], asks: string[] = []) => ({ system_prompt: name, tools, max_steps: 6, requires_approval: asks });
  let calls = 0;
  const runtime = new AgentRuntime({
    /** Asked to pay, the model pays once, if the tool is there. */
    client: async (request: LlmRequest) => {
      const names = request.tools.map(({ name }) => name).sort();
      offered.push(names);
      used.push({ mode: request.systemPrompt, model: request.model, provider: request.provider });
      await once('answer');
      const last = request.messages.at(-1) as JsonObject;
      if (last.content === 'fail') throw new Error('the model is down');
      if (last.type !== 'user' || last.content !== 'pay' || !names.includes('pay')) return { text: 'done', finishReason: 'stop', costUsd: 1, structured: {} };
      calls += 1;
      return { text: '', finishReason: 'tool_calls', costUsd: 1, toolCalls: [{ id: `c${calls}`, name: 'pay', arguments: { nr: `payment ${calls}` } }] };
    },
    tools: new ToolRegistry().register({ name: 'pay', handle: async (args: JsonObject) => { ran.push(String(args.nr)); await once('tool'); return 'paid'; } }).register({ name: 'look', handle: () => 'seen' }).register({ name: 'write', handle: () => 'written' }),
    modes: new ModeRegistry({ default: 'careful', modes: { careful: mode('careful', ['pay', 'look'], ['pay']), open: mode('open', ['pay', 'look']), closed: mode('closed', ['look']), wide: mode('wide', ['pay', 'look', 'write'], ['pay']) } }),
    authorizer: new ToolAuthorizer({ enabled: true, offer: async () => { await once('offer'); return true; }, call: async () => { await once('call'); return true; } }),
  });
  type Response = { pendingApprovals: readonly { id: string; toolCallId: string }[] };
  const waiting = ({ pendingApprovals }: Response): [string, string][] => pendingApprovals.map(({ id, toolCallId }) => [id, toolCallId]);
  const drain = async (run: AsyncGenerator<unknown, Response>): Promise<[string, string][]> => { for (;;) { const next = await run.next(); if (next.done === true) return waiting(next.value); } };
  /** One turn through one entry; the calls that wait, as [approval id, call id]. */
  const turns: Record<Entry, (session: Session, prompt: string, context?: RunContext) => Promise<[string, string][]>> = {
    'send()': async (session, prompt, context) => waiting(await runtime.send(session, prompt, undefined, context)),
    'sendStructured()': async (session, prompt, context) => waiting(await runtime.sendStructured(session, prompt, { type: 'object' }, undefined, context)),
    'streamSteps()': async (session, prompt, context) => await drain(runtime.streamSteps(session, prompt, undefined, context)),
  };
  const send = async (prompt: string, context?: RunContext): Promise<[string, string][]> => await turns[streamed ? 'streamSteps()' : 'send()'](open(), prompt, context);
  /** Approves and goes on in one turn. */
  const decide = async (session: Session, approvalId: string): Promise<[string, string][]> => await drain(runtime.streamDecision(session, [{ approvalId, approved: true }]));
  return {
    open, ran, offered, used, during, lock, send, turns, decide,
    begin: async (): Promise<void> => { await open().usingMode(first); },
    /** Right before the first write for which `at` holds. */
    beside: (at: (state: JsonObject) => boolean, act: Act): void => { place = { at, act }; },
    landed: (): void => { if (place !== null || later !== null) throw new Error('the other worker never came to it'); },
    /** The next turn: which mode it uses, what it is offered, who is asked, and everything that ran. */
    next: async (): Promise<unknown> => {
      const mode_ = await open().mode(), from = offered.length;
      const waits = (await send('pay')).length;
      return { mode: mode_, offered: offered[from], waits, ran: [...ran] };
    },
  };
}

type App = ReturnType<typeof app>;
const status = (wanted: string) => (state: JsonObject): boolean => (state.run as JsonObject | undefined)?.status === wanted;
const ACTS: [string, (r: App) => Promise<unknown>, { mode: string | null; offered: string[]; waits: number }][] = [
  ['a switch to a mode that asks', (r) => r.open().usingMode('careful'), { mode: 'careful', offered: ['look', 'pay'], waits: 1 }],
  ['a switch to a mode without the tool', (r) => r.open().usingMode('closed'), { mode: 'closed', offered: ['look'], waits: 0 }],
  ['forget()', (r) => r.open().forget(), { mode: null, offered: ['look', 'pay'], waits: 1 }],
];

describe.each([['send()', false], ['streamSteps()', true]])('through %s', (_name, streamed) => {
  it.each(ACTS)('%s while a run starts: it stands for that run and the next', async (what, act, wanted) => {
    const r = app({ streamed });
    await r.begin();
    r.beside(status('running'), () => act(r));
    const waits = (await r.send('pay')).length;
    r.landed();
    // A run whose session is forgotten keeps the mode it began in.
    const ran = what === 'forget()' ? ['payment 1'] : [];
    if (what === 'forget()') expect((await r.open().run())?.mode).toBeUndefined();
    expect({ waits, ran: [...r.ran], next: await r.next() }).toEqual({ waits: what === 'forget()' ? 0 : wanted.waits, ran, next: { ...wanted, ran } });
  });

  it.each(ACTS)('%s while a run ends: it stands for the next', async (_what, act, wanted) => {
    const r = app({ streamed });
    await r.begin();
    r.beside(status('completed'), () => act(r));
    await r.send('hello');
    r.landed();
    expect(await r.next()).toEqual({ ...wanted, ran: [] });
  });

  it.each(ACTS)('%s while a run ends with an error: it stands for the next', async (_what, act, wanted) => {
    const r = app({ streamed });
    await r.begin();
    r.beside(status('failed'), () => act(r));
    await expect(r.send('fail')).rejects.toThrow('the model is down');
    r.landed();
    expect(await r.next()).toEqual({ ...wanted, ran: [] });
  });

  it('a switch to a mode without the tool while a resume starts: the approved call does not run', async () => {
    const r = app({ streamed, first: 'careful' });
    await r.begin();
    const [[approval] = ['']] = await r.send('pay');
    await recordApproval(r.open(), approval, true);
    r.beside(status('running'), () => r.open().usingMode('closed'));
    await r.send('');
    r.landed();
    expect({ ran: r.ran, mode: await r.open().mode() }).toEqual({ ran: [], mode: 'closed' });
  });

  it('forget() while the model answers: the run that ends after it stores no mode', async () => {
    const r = app({ streamed });
    await r.begin();
    r.during.answer = () => r.open().forget();
    await r.send('hello');
    expect({ stored: (await r.open().state()).mode, record: (await r.open().run())?.mode, next: await r.next() }).toEqual({ stored: undefined, record: undefined, next: { ...ACTS[2]![2], ran: [] } });
  });

  it.each([['open', 0, ['payment 1', 'payment 2']], ['careful', 1, []]] as const)('control: nobody changes the mode %s: it stands for every turn', async (first, waits, ran) => {
    const r = app({ streamed, first });
    await r.begin();
    const asked = (await r.send('pay')).length;
    expect({ asked, next: await r.next() }).toEqual({ asked: waits, next: { mode: first, offered: ['look', 'pay'], waits, ran } });
  });
});

describe.each(ACTS.slice(0, 2))('%s while another worker sets one more field: both stand', (_what, act, wanted) => {
  it.each(['model', 'provider'] as const)('the %s', async (field) => {
    const r = app();
    await r.begin();
    r.beside((state) => state[field] === 'other', () => act(r));
    await (field === 'model' ? r.open().usingModel('other') : r.open().usingProvider('other'));
    r.landed();
    expect({ set: (await r.open().state())[field], next: await r.next() }).toEqual({ set: 'other', next: { ...wanted, ran: [] } });
  });
});

describe('the mode is switched from inside a run: nothing waits for a lock its own run holds', () => {
  it.each([
    ['a tool', 'tool', 'closed', { waits: 0, ran: ['payment 1'] }, { ...ACTS[1]![2], ran: ['payment 1'] }],
    ['the offer policy', 'offer', 'careful', { waits: 1, ran: [] }, { ...ACTS[0]![2], ran: [] }],
    ['the call policy', 'call', 'careful', { waits: 0, ran: [] }, { ...ACTS[0]![2], ran: [] }],
  ] as const)('by %s of a call that needs nobody', async (_what, moment, to, turn, next) => {
    const r = app();
    await r.begin();
    r.during[moment] = () => r.open().usingMode(to);
    const waits = (await r.send('pay')).length;
    expect({ turn: { waits, ran: [...r.ran] }, next: await r.next() }).toEqual({ turn, next });
  });

  it.each([['tool', ['payment 1']], ['call', []]] as const)('by the %s of an approved call, inside the session lock: the run goes on in the new mode', async (moment, ran) => {
    const r = app({ streamed: true, first: 'careful' });
    await r.begin();
    const [[approval] = ['']] = await r.send('pay');
    await recordApproval(r.open(), approval, true);
    r.during[moment] = () => r.open().usingMode('closed');
    await r.send('');
    expect({ ran: [...r.ran], offered: r.offered.at(-1), next: await r.next() }).toEqual({ ran, offered: ['look'], next: { ...ACTS[1]![2], ran } });
  });
});

describe('one session object kept over several turns, changed by another worker between two of them', () => {
  const ENTRIES: Entry[] = ['send()', 'sendStructured()', 'streamSteps()'];
  const set = async (session: Session, mode: string, nr: string): Promise<unknown> => await (await (await session.usingMode(mode)).usingModel(`model ${nr}`)).usingProvider(`provider ${nr}`);
  const none = { model: 'unknown', provider: 'unknown' }, second = { model: 'model 2', provider: 'provider 2' };

  it.each(ENTRIES)('a switch: the next turn through %s uses the new mode, model and provider', async (entry) => {
    const r = app();
    const kept = r.open();
    await set(kept, 'open', '1');
    await r.turns[entry](kept, 'hello');
    await set(r.open(), 'careful', '2');
    const waits = (await r.turns[entry](kept, 'pay')).length;
    expect({ waits, ran: r.ran, offered: r.offered.at(-1), used: r.used.at(-1) }).toEqual({ waits: 1, ran: [], offered: ['look', 'pay'], used: { mode: 'careful', ...second } });
  });

  it.each(ENTRIES)('forget(): the next turn through %s uses the default mode, model and provider', async (entry) => {
    const r = app();
    const kept = r.open();
    await set(kept, 'open', '1');
    await r.turns[entry](kept, 'hello');
    await r.open().forget();
    const waits = (await r.turns[entry](kept, 'pay')).length;
    expect({ waits, ran: r.ran, offered: r.offered.at(-1), used: r.used.at(-1) }).toEqual({ waits: 1, ran: [], offered: ['look', 'pay'], used: { mode: 'careful', ...none } });
  });

  describe.each([
    ['recordApproval() and an empty send()', async (r: App, kept: Session, approval: string) => { await recordApproval(kept, approval, true); await r.turns['send()'](kept, ''); }],
    ['streamDecision()', async (r: App, kept: Session, approval: string) => { await r.decide(kept, approval); }],
  ] as const)('a turn that answers an approval through %s', (_how, answer) => {
    it.each([
      ['a switch to a mode without the tool: the call does not run', async (r: App) => await set(r.open(), 'closed', '2'), { ran: [], offered: ['look'], used: { mode: 'closed', ...second } }],
      ['forget(): the call runs in the default mode', async (r: App) => await r.open().forget(), { ran: ['payment 1'], offered: ['look', 'pay'], used: { mode: 'careful', ...none } }],
    ] as const)('%s', async (_what, act, wanted) => {
      const r = app();
      const kept = r.open();
      await set(kept, 'wide', '1');
      const [[approval] = ['']] = await r.turns['send()'](kept, 'pay');
      await act(r);
      await answer(r, kept, approval);
      expect({ ran: r.ran, offered: r.offered.at(-1), used: r.used.at(-1) }).toEqual(wanted);
    });
  });
});

describe('the lock of the session\'s settings cannot be had', () => {
  const code = async (run: Promise<unknown>): Promise<unknown> => await run.then(() => 'no error', (error: { code?: unknown }) => error.code);

  it('when a run starts: the caller is told, the model is not asked and nothing is stored', async () => {
    const r = app();
    await r.begin();
    r.lock.held = true;
    expect({ told: await code(r.send('pay')), offered: r.offered, stored: await r.open().thread().count() }).toEqual({ told: 'session_locked', offered: [], stored: 0 });
  });

  it('when a run ends: the caller is told, the result, the answer and the cost are there, and the next turn does not repeat the call', async () => {
    const r = app();
    await r.begin();
    const context = RunContext.root('run', new RunBudget(6));
    r.during.answer = async () => { r.lock.held = true; };
    const told = await code(r.send('pay', context));
    // Without the row that says a call was started, which holds no result.
    const rows = (await r.open().thread().messages()).filter(({ message }) => !('harness_started' in message)).map(({ message }) => (message.type === 'tool_result' ? (message.tool_results as JsonObject[])[0]!.result : message.content));
    r.lock.held = false;
    await r.send('');
    expect({ told, rows, cost: context.ledger.costUsd, ran: r.ran }).toEqual({ told: 'session_locked', rows: ['pay', '', 'paid', 'done'], cost: 2, ran: ['payment 1'] });
  });

  it('when a run ends with an error: that error is the one the caller gets', async () => {
    const r = app();
    await r.begin();
    r.during.answer = async () => { r.lock.held = true; };
    await expect(r.send('fail')).rejects.toThrow('the model is down');
  });
});
