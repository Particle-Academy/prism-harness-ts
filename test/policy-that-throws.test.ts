import { describe, expect, it } from 'vitest';
import type { HarnessTool, JsonObject, LlmRequest, Session, ToolAuthorizerOptions } from '../src/index.js';
import { AgentRuntime, authorizedTool, HarnessError, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolAuthorizer, ToolRegistry } from '../src/index.js';

/**
 * A step asks for three tools: first, pay, last. A policy cannot answer about
 * `pay`, or its answer has changed since the run began. Judged by what ran, by
 * the error the app gets, by the stored rows and by what the model reads. Offline.
 */
const OWN_WORDS = 'ledger row 4711 is not readable';
const MAY = 'Tool call was interrupted, it may have run';
const ENTRIES = ['send()', 'sendStructured()', 'streamSteps()'] as const;
type Entry = (typeof ENTRIES)[number];
type Which = 'offer' | 'call';
type Answer = (which: Which, tool: string, session: Session) => boolean | Promise<boolean>;

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

/** `guard: 'app'` wraps `pay` with an authorizer of the app's own; the runtime then has none. */
function app({ asks, entry = 'send()', guard = 'runtime', wrap }: { asks: boolean; entry?: Entry; guard?: 'runtime' | 'app'; wrap?: (pay: HarnessTool, session: Session, own: ToolAuthorizer) => HarnessTool }) {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('policy');
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  /** How often a policy was asked about `pay` after `first` ran. */
  const asked: Record<Which, number> = { offer: 0, call: 0 };
  const policy: { answer: Answer } = { answer: () => true };
  const ask = async (which: Which, tool: string, about: Session): Promise<boolean> => {
    if (tool !== 'pay' || !ran.includes('first')) return true;
    asked[which] += 1;
    return await policy.answer(which, tool, about);
  };
  const options: ToolAuthorizerOptions = { enabled: true, offer: async (about, tool) => await ask('offer', tool.name, about), call: async (about, tool) => await ask('call', tool.name, about) };
  const authorizer = new ToolAuthorizer(options);
  const tool = (name: string): HarnessTool => ({ name, handle: () => { ran.push(name); return `${name} done`; } });
  const wrapPay = wrap ?? authorizedTool;
  const tools = new ToolRegistry().register(tool('first')).register(tool('last'))
    .registerFactory('pay', (about) => (guard === 'app' ? wrapPay(tool('pay'), about, authorizer) : tool('pay')));
  const names = ['first', 'pay', 'last'];
  const runtime = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length > 1 ? { text: 'done', finishReason: 'stop', structured: {} }
        : { text: '', finishReason: 'tool_calls', toolCalls: names.map((name, at) => ({ id: `c${at + 1}`, name, arguments: {} })) };
    },
    tools, modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: names, max_steps: 9, requires_approval: asks ? names : [] } } }),
    ...(guard === 'runtime' ? { authorizer } : {}),
  });
  const send = async (prompt: string): Promise<string[]> => {
    if (entry === 'send()') return (await runtime.send(session, prompt)).pendingApprovals.map(({ id }) => id);
    if (entry === 'sendStructured()') return (await runtime.sendStructured(session, prompt, { type: 'object' })).pendingApprovals.map(({ id }) => id);
    const run = runtime.streamSteps(session, prompt);
    for (;;) { const next = await run.next(); if (next.done === true) return next.value.pendingApprovals.map(({ id }) => id); }
  };
  /** One message; where the mode asks, every call is approved. The ids of the approvals. */
  const turn = async (): Promise<string[]> => {
    const waiting = await send('go');
    for (const id of waiting) await recordApproval(session, id, true);
    if (waiting.length > 0) await send('');
    return waiting;
  };
  const results = (rows: readonly JsonObject[]): Record<string, unknown> => Object.fromEntries(rows.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((one) => [String(one.tool_call_id), one.result]));
  const rows = async (): Promise<JsonObject[]> => (await session.thread().messages()).map(({ message }) => message);
  return {
    session, ran, asked, policy, send, turn,
    stored: async () => results(await rows()),
    /** The ids of the approved calls whose start is stored. */
    starts: async (): Promise<unknown[]> => (await rows()).flatMap((row) => Object.values(row)).filter((value): value is JsonObject => typeof value === 'object' && value !== null && 'approval_id' in value && 'tool_name' in value && value.approval_id !== null).map((mark) => mark.tool_call_id),
    read: (): Record<string, unknown> => results(requests.at(-1)!.messages as unknown as JsonObject[]),
    /** Everything the model was sent and everything stored in the thread. */
    held: async (): Promise<string> => JSON.stringify([requests, await rows()]),
  };
}

const thrown = async (act: () => Promise<unknown>): Promise<unknown> => { try { await act(); return 'nothing was thrown'; } catch (error) { return error; } };
const ALL = { c1: 'first done', c2: 'pay done', c3: 'last done' };
const PROBLEMS: [string, Which, () => Error][] = [
  ['the call policy throws an ordinary error', 'call', () => new Error(OWN_WORDS)],
  ['the call policy throws an error of the harness', 'call', () => new HarnessError('session_locked', OWN_WORDS)],
  ['the call policy throws a refusal of its own', 'call', () => new HarnessError('call_not_authorized', OWN_WORDS)],
  ['the offer policy throws', 'offer', () => new Error(OWN_WORDS)],
];

describe.each(ENTRIES)('through %s', (entry) => {
  it.each(PROBLEMS)('an approved call, %s: the run ends with that very error, the approval stands, and a later run starts the call', async (_what, which, make) => {
    const r = app({ asks: true, entry }), problem = make();
    r.policy.answer = (now) => { if (now === which) throw problem; return true; };
    expect(await thrown(r.turn)).toBe(problem);
    expect({ ran: r.ran, stored: await r.stored(), starts: await r.starts() }).toEqual({ ran: ['first'], stored: { c1: 'first done' }, starts: ['c1'] });
    r.policy.answer = () => true;
    for (const prompt of ['', 'next']) {
      await r.send(prompt);
      expect({ ran: r.ran, read: r.read() }).toEqual({ ran: ['first', 'pay', 'last'], read: ALL });
    }
    expect(await r.held()).not.toContain(OWN_WORDS);
  });

  it.each(PROBLEMS)('a call that needs nobody, %s: the run ends with that very error, and neither it nor the call after it runs', async (_what, which, make) => {
    const r = app({ asks: false, entry }), problem = make();
    r.policy.answer = (now) => { if (now === which) throw problem; return true; };
    expect(await thrown(r.turn)).toBe(problem);
    expect({ ran: r.ran, stored: await r.stored() }).toEqual({ ran: ['first'], stored: { c1: 'first done' } });
    r.policy.answer = () => true;
    await r.send('next');
    expect({ ran: r.ran, read: r.read() }).toEqual({ ran: ['first'], read: { c1: 'first done', c2: MAY, c3: MAY } });
    expect(await r.held()).not.toContain(OWN_WORDS);
  });
});

describe('a person can still end an approved call', () => {
  it('whose policy always throws: a no recorded after the yes is what the model reads', async () => {
    const r = app({ asks: true }), problem = new Error(OWN_WORDS);
    r.policy.answer = (which) => { if (which === 'call') throw problem; return true; };
    const ids: string[] = [];
    expect(await thrown(async () => {
      ids.push(...await r.send('go'));
      for (const id of ids) await recordApproval(r.session, id, true);
      await r.send('');
    })).toBe(problem);
    await recordApproval(r.session, ids[1]!, false, 'Not today.');
    await r.send('');
    expect({ ran: r.ran, read: r.read() }).toEqual({ ran: ['first', 'last'], read: { ...ALL, c2: 'Not today.' } });
  });

  it('while its policy is asked: the call does not run, and the model reads the reason', async () => {
    const r = app({ asks: true });
    const ids = await r.send('go');
    for (const id of ids) await recordApproval(r.session, id, true);
    r.policy.answer = async (which) => { if (which === 'call') await recordApproval(r.session, ids[1]!, false, 'Not today.'); return true; };
    await r.send('');
    expect({ ran: r.ran, read: r.read(), starts: await r.starts() }).toEqual({ ran: ['first', 'last'], read: { ...ALL, c2: 'Not today.' }, starts: ['c1', 'c3'] });
  });
});

describe.each([['an approved call', true], ['a call that needs nobody', false]] as const)('%s', (_name, asks) => {
  it.each(['runtime', 'app'] as const)('each policy is asked once about it right before it runs, for a guard of the %s', async (guard) => {
    const r = app({ asks, guard });
    await r.turn();
    // A run that answers an approval asks the offer policy when it starts too, before `first` runs.
    expect({ ran: r.ran, asked: r.asked }).toEqual({ ran: ['first', 'pay', 'last'], asked: { offer: 1, call: 1 } });
  });

  it('a tool the app wrapped with an authorizer of its own, its offer taken away during the run: it does not run, and the model reads that', async () => {
    const r = app({ asks, guard: 'app' });
    r.policy.answer = (which) => which !== 'offer';
    await r.turn();
    expect({ ran: r.ran, read: r.read(), starts: await r.starts() }).toEqual({ ran: ['first', 'last'], read: { ...ALL, c2: 'Not run: pay is not available to this run.' }, starts: asks ? ['c1', 'c3'] : [] });
  });

  it.each(['offer', 'call'] as const)('a tool the app wrapped with an authorizer of its own, whose %s policy throws: the run ends with that very error', async (which) => {
    const r = app({ asks, guard: 'app' }), problem = new Error(OWN_WORDS);
    r.policy.answer = (now) => { if (now === which) throw problem; return true; };
    expect(await thrown(r.turn)).toBe(problem);
    expect({ ran: r.ran, stored: await r.stored(), starts: await r.starts() }).toEqual({ ran: ['first'], stored: { c1: 'first done' }, starts: asks ? ['c1'] : [] });
    r.policy.answer = () => true;
    await r.send(asks ? '' : 'next');
    expect(r.ran).toEqual(asks ? ['first', 'pay', 'last'] : ['first']);
    expect(await r.held()).not.toContain(OWN_WORDS);
  });

  it('a tool wrapped twice, and a copy of a wrapped tool: a policy that throws ends the run, and each wrapping is asked once', async () => {
    const wraps: [number, (pay: HarnessTool, session: Session, own: ToolAuthorizer) => HarnessTool][] = [
      [2, (pay, session, own) => authorizedTool(authorizedTool(pay, session, own), session, own)],
      [1, (pay, session, own) => ({ ...authorizedTool(pay, session, own), description: 'Pays.' })],
    ];
    for (const [times, wrap] of wraps) {
      const r = app({ asks, guard: 'app', wrap });
      await r.turn();
      expect({ ran: r.ran, asked: r.asked }).toEqual({ ran: ['first', 'pay', 'last'], asked: { offer: times, call: times } });
      const s = app({ asks, guard: 'app', wrap }), problem = new Error(OWN_WORDS);
      s.policy.answer = (which) => { if (which === 'call') throw problem; return true; };
      expect(await thrown(s.turn)).toBe(problem);
      expect(s.ran).toEqual(['first']);
    }
  });
});
