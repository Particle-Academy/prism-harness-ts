import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolAuthorizer, ToolRegistry } from '../src/index.js';

/** The policies are asked again right before a call, about the session as it is then. A step asks for two tools; what the first does changes the answer about the second. Judged by what ran and by what the model reads. */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

type Policy = (session: Session, tool: string, firstRan: boolean) => boolean | Promise<boolean>;
interface Options { streamed: boolean; asks?: boolean; agent?: string | null; widening?: boolean; offer?: Policy; call?: Policy; first?: (session: Session) => Promise<unknown> }

function app({ streamed, asks = true, agent = null, widening = false, offer, call, first }: Options) {
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  const open = (): Session => harness.pending({ type: 'User', id: 1 }, agent).session('chat');
  const session = open();
  const tools = new ToolRegistry();
  const mode = () => ({ system_prompt: 'S', tools: ['first', 'pay'], max_steps: 6, requires_approval: asks ? ['first', 'pay'] : [] });
  const modes = new ModeRegistry({ default: 'o', modes: { o: mode(), plan: mode() } });
  const named = tools.forAgent(agent);
  named.register({ name: 'first', handle: async () => { ran.push('first'); await first?.(open()); return 'done first'; } }, 'app.support');
  named.register({ name: 'pay', handle: () => { ran.push('pay'); return 'paid'; } }, 'app.support');
  if (agent !== null) modes.forAgent(agent).register('o', mode(), 'app.support').register('plan', mode(), 'app.support').setDefault('o');
  const runtime = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length > 1 ? { text: 'done', finishReason: 'stop' }
        : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'first', arguments: {} }, { id: 'c2', name: 'pay', arguments: {} }] };
    },
    tools, modes, allowLegacyToolListWidening: widening,
    authorizer: new ToolAuthorizer({
      enabled: true,
      ...(offer === undefined ? {} : { offer: async (asked: Session, tool: { name: string }) => await offer(asked, tool.name, ran.includes('first')) }),
      ...(call === undefined ? {} : { call: async (asked: Session, tool: { name: string }) => await call(asked, tool.name, ran.includes('first')) }),
    }),
  });
  const send = async (prompt: string): Promise<string[]> => {
    if (!streamed) return (await runtime.send(session, prompt)).pendingApprovals.map(({ id }) => id);
    const run = runtime.streamSteps(session, prompt);
    for (;;) { const next = await run.next(); if (next.done === true) return next.value.pendingApprovals.map(({ id }) => id); }
  };
  /** One message; where the mode asks, every call is approved. What ran, and what the last request says of the second call. */
  const turn = async (): Promise<{ ran: string[]; read: unknown }> => {
    const waiting = await send('go');
    for (const id of waiting) await recordApproval(session, id, true);
    if (waiting.length > 0) await send('');
    const read = (requests.at(-1)!.messages as unknown as JsonObject[]).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).find((one) => one.tool_call_id === 'c2')?.result;
    return { ran, read };
  };
  return { ran, send, turn };
}

const NOT_OFFERED = { ran: ['first'], read: 'Not run: pay is not available to this run.' };
const NOT_AUTHORIZED = { ran: ['first'], read: 'Not run: this call to pay is not authorized.' };
const BOTH = { ran: ['first', 'pay'], read: 'paid' };
const WHO: [string, string | null][] = [['a session without an agent', null], ['a named agent', 'support']];

describe.each([['send()', false], ['streamSteps()', true]])('through %s', (_name, streamed) => {
  const withdrawn: Policy = (_session, tool, firstRan) => tool !== 'pay' || !firstRan;
  const throws: Policy = (_session, tool, firstRan) => { if (tool === 'pay' && firstRan) throw new Error('policy failed'); return true; };
  const notInPlan: Policy = async (asked) => (await asked.mode()) !== 'plan';
  const toPlan = async (session: Session): Promise<unknown> => await session.usingMode('plan');
  const counts: Policy = async (asked) => { await asked.usingModel('counted'); return true; };

  it.each(WHO)('an approved call of %s does not run when the offer policy says no since the call before it', async (_who, agent) => {
    expect(await app({ streamed, agent, offer: withdrawn }).turn()).toEqual(NOT_OFFERED);
  });

  it('nor when that policy throws', async () => {
    const r = app({ streamed, offer: throws });
    await expect(r.turn()).rejects.toThrow('policy failed');
    expect(r.ran).toEqual(['first']);
  });

  it('nor does a call that needs no approval', async () => {
    expect(await app({ streamed, asks: false, offer: withdrawn }).turn()).toEqual(NOT_OFFERED);
  });

  it.each(WHO)('for %s, an offer policy that refuses a mode is asked about the mode switched to during the run', async (_who, agent) => {
    expect(await app({ streamed, agent, offer: notInPlan, first: toPlan }).turn()).toEqual(NOT_OFFERED);
  });

  it.each(WHO)('for %s, a call policy that refuses a mode is asked about the mode switched to during the run', async (_who, agent) => {
    expect(await app({ streamed, agent, call: notInPlan, first: toPlan }).turn()).toEqual(NOT_AUTHORIZED);
  });

  it.each(WHO)('control: for %s, both calls run while both policies say yes', async (_who, agent) => {
    expect(await app({ streamed, agent, offer: notInPlan, call: notInPlan }).turn()).toEqual(BOTH);
  });

  it('control: for a session whose tool list may be widened, a policy that writes on the session refuses nothing', async () => {
    expect(await app({ streamed, widening: true, offer: counts }).turn()).toEqual(BOTH);
  });

  it.each(WHO)('control: for %s, such a policy still ends the run at the offer', async (_who, agent) => {
    const r = app({ streamed, agent, offer: counts });
    await expect(r.send('go')).rejects.toThrow('Harness tool resolution is read-only.');
    expect(r.ran).toEqual([]);
  });
});
