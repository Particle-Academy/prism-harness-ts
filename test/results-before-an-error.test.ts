import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmResponse } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolAuthorizer, ToolRegistry } from '../src/index.js';

/** A step whose later call ends the run with an error keeps the results of the calls before it. Judged by what ran, by the stored rows and by what the model reads. */
const MAY = 'Tool call was interrupted, it may have run';
const UNWRITABLE = 'The tool ran, but its result could not be written as JSON, so it is not shown. Running it again may repeat what it did.';

function app(gated: string[]) {
  class Durable extends MemorySessionStore {
    /** What fails from now on: the next access of one kind, or every read until it is repaired. */
    fails: 'nothing' | 'one read' | 'one write' | 'one lock' | 'every read' = 'nothing';
    failures = 0;
    override durability(): 'durable' { return 'durable'; }
    #fail(kind: 'read' | 'write' | 'lock'): void {
      if (this.fails !== `one ${kind}` && this.fails !== `every ${kind}`) return;
      if (this.fails.startsWith('one')) this.fails = 'nothing';
      this.failures += 1;
      throw new Error(`store failure ${this.failures}`);
    }
    override async get(...args: Parameters<MemorySessionStore['get']>): ReturnType<MemorySessionStore['get']> { this.#fail('read'); return await super.get(...args); }
    override async put(...args: Parameters<MemorySessionStore['put']>): ReturnType<MemorySessionStore['put']> { this.#fail('write'); return await super.put(...args); }
    override async withLock<T>(...args: Parameters<typeof MemorySessionStore.prototype.withLock<T>>): Promise<T> { this.#fail('lock'); return await super.withLock<T>(...args); }
  }
  const store = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('errors');
  const ran: string[] = [];
  /** What happens at the end of a tool, by the city or the name. */
  const after: Record<string, () => void> = {};
  const requests: JsonObject[][] = [];
  const replies: LlmResponse[] = [];
  const tools = new ToolRegistry()
    .register({ name: 'weather', description: 'd', handle: (args: JsonObject) => { ran.push(String(args.city)); after[String(args.city)]?.(); return `Sunny in ${String(args.city)}`; } })
    .register({ name: 'refusing', description: 'd', handle: () => { ran.push('refusing'); return 'ran'; } })
    .register({ name: 'counting', description: 'd', handle: () => { ran.push('counting'); after.counting?.(); return { total: 1n } as unknown as JsonObject; } });
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(structuredClone(request.messages) as JsonObject[]); return replies.shift() ?? { text: 'done', finishReason: 'stop' }; },
    // The policy refuses every call to `refusing`, before the tool starts.
    authorizer: new ToolAuthorizer({ enabled: true, call: (_session, tool) => { if (tool.name === 'refusing') after.refusing?.(); return tool.name !== 'refusing'; } }),
    tools, modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['weather', 'refusing', 'counting'], max_steps: 9, requires_approval: gated } } }),
  });
  const asks = (...names: string[]): void => { replies.push({ text: '', finishReason: 'tool_calls', toolCalls: names.map((name, at) => ({ id: `c${at + 1}`, name, arguments: name === 'weather' ? { city: `city ${at + 1}` } : {} })) }); };
  const results = (rows: readonly JsonObject[]): Record<string, unknown> => Object.fromEntries(rows.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((entry) => [String(entry.tool_call_id), entry.result]));
  const stored = async (): Promise<Record<string, unknown>> => results((await session.thread().messages()).map(({ message }) => message));
  return { agent, store, after, session, ran, requests, asks, stored, read: () => results(requests.at(-1)!) };
}

describe('a call that ends the run with an error, after another call of its step has run', () => {
  it.each([['a tool that is not offered', 'nowhere'], ['a call that is not authorized', 'refusing']])('%s, send and streamSteps: the earlier result is stored and the model reads it', async (_what, second) => {
    for (const stream of [false, true]) {
      const r = app([]);
      r.asks('weather', second, 'weather');
      const go = async (): Promise<void> => { if (stream) for await (const _step of r.agent.streamSteps(r.session, 'go')); else await r.agent.send(r.session, 'go'); };
      await expect(go()).rejects.toThrow(second === 'nowhere' ? /nowhere/ : /refusing/);
      expect(await r.stored()).toEqual({ c1: 'Sunny in city 1' });
      await r.agent.send(r.session, 'next');
      expect(r.read()).toEqual({ c1: 'Sunny in city 1', c2: MAY, c3: MAY });
      expect(r.ran).toEqual(['city 1']);
    }
  });

  it('a result that JSON cannot write, send and streamSteps: the run goes on, each call runs, and the model reads that the tool ran', async () => {
    for (const stream of [false, true]) {
      const r = app([]);
      r.asks('weather', 'counting', 'weather');
      if (stream) for await (const _step of r.agent.streamSteps(r.session, 'go')); else await r.agent.send(r.session, 'go');
      const all = { c1: 'Sunny in city 1', c2: UNWRITABLE, c3: 'Sunny in city 3' };
      expect(await r.stored()).toEqual(all);
      await r.agent.send(r.session, 'next');
      expect(r.read()).toEqual(all);
      expect(r.ran).toEqual(['city 1', 'counting', 'city 3']);
    }
  });

  it('the first call ends the run: nothing is stored', async () => {
    const r = app([]);
    r.asks('nowhere', 'weather');
    await expect(r.agent.send(r.session, 'go')).rejects.toThrow(/nowhere/);
    expect({ ran: r.ran, stored: await r.stored() }).toEqual({ ran: [], stored: {} });
  });

  it('approved calls, a result that JSON cannot write: the run goes on, and each call runs', async () => {
    const r = app(['weather', 'counting']);
    r.asks('weather', 'counting', 'weather');
    for (const { id } of (await r.agent.send(r.session, 'go')).pendingApprovals) await recordApproval(r.session, id, true);
    for (const prompt of ['', '']) {
      await r.agent.send(r.session, prompt);
      expect(r.ran).toEqual(['city 1', 'counting', 'city 3']);
      expect(await r.stored()).toEqual({ c1: 'Sunny in city 1', c2: UNWRITABLE, c3: 'Sunny in city 3' });
      expect(r.read()).toEqual({ c1: 'Sunny in city 1', c2: UNWRITABLE, c3: 'Sunny in city 3' });
    }
  });
});

describe('the store fails after a call of the step has run', () => {
  it('calls that need nobody, the read before the second call fails: the first result is stored, and the model reads it', async () => {
    const r = app([]);
    r.asks('weather', 'weather');
    r.after['city 1'] = () => { r.store.fails = 'one read'; };
    await expect(r.agent.send(r.session, 'go')).rejects.toThrow('store failure 1');
    expect({ ran: r.ran, stored: await r.stored() }).toEqual({ ran: ['city 1'], stored: { c1: 'Sunny in city 1' } });
    await r.agent.send(r.session, 'next');
    expect({ ran: r.ran, read: r.read() }).toEqual({ ran: ['city 1'], read: { c1: 'Sunny in city 1', c2: MAY } });
  });

  it.each(['one write', 'one lock', 'one read'] as const)('approved calls, the start of the second fails at %s: the first result is stored, and the next resume runs only the second', async (fails) => {
    const r = app(['weather']);
    r.asks('weather', 'weather');
    for (const { id } of (await r.agent.send(r.session, 'go')).pendingApprovals) await recordApproval(r.session, id, true);
    r.after['city 1'] = () => { r.store.fails = fails; };
    await expect(r.agent.send(r.session, '')).rejects.toThrow('store failure 1');
    expect({ ran: r.ran, stored: await r.stored() }).toEqual({ ran: ['city 1'], stored: { c1: 'Sunny in city 1' } });
    for (const prompt of ['', 'next']) {
      await r.agent.send(r.session, prompt);
      expect({ ran: r.ran, read: r.read() }).toEqual({ ran: ['city 1', 'city 2'], read: { c1: 'Sunny in city 1', c2: 'Sunny in city 2' } });
    }
  });

  it.each<[string, string[]]>([['calls that need nobody', []], ['approved calls', ['weather']]])('%s, every read fails from then on: the error is the first one', async (_what, gated) => {
    const r = app(gated);
    r.asks('weather', 'weather');
    r.after['city 1'] = () => { r.store.fails = 'every read'; };
    if (gated.length > 0) for (const { id } of (await r.agent.send(r.session, 'go')).pendingApprovals) await recordApproval(r.session, id, true);
    await expect(r.agent.send(r.session, gated.length > 0 ? '' : 'go')).rejects.toThrow('store failure 1');
    expect(r.ran).toEqual(['city 1']);
  });

  it('a call that needs nobody and is not authorized ends the run, and no read works from then on: the error is the one of the call', async () => {
    const r = app([]);
    r.asks('weather', 'refusing');
    r.after.refusing = () => { r.store.fails = 'every read'; };
    await expect(r.agent.send(r.session, 'go')).rejects.toThrow(/refusing/);
  });

  it('an approved call whose result JSON cannot write, and no read works from then on: the error is the one of the store', async () => {
    const r = app(['weather', 'counting']);
    r.asks('weather', 'counting');
    r.after.counting = () => { r.store.fails = 'every read'; };
    for (const { id } of (await r.agent.send(r.session, 'go')).pendingApprovals) await recordApproval(r.session, id, true);
    await expect(r.agent.send(r.session, '')).rejects.toThrow('store failure 1');
    expect(r.ran).toEqual(['city 1', 'counting']);
  });
});
