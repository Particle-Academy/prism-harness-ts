import { describe, expect, it } from 'vitest';
import type { ApprovalDecision, JsonObject, JsonValue, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, recordDecisions, ToolRegistry } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';
import { startedRow, toolResultEntry, toolResultRow } from '../src/thread-rows.js';

/** Which decisions are refused, what of a list is recorded, and in which order. Judged by the rows, by what ran and by what the next request says. */
class Durable extends MemorySessionStore {
  failing = 0;
  override durability(): 'durable' { return 'durable'; }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    if (this.failing > 0) { this.failing -= 1; throw new Error('The store refused the write.'); }
    await super.put(key, payload, ttl);
  }
}

function app(during: { paying?: (to: JsonValue) => Promise<void> } = {}) {
  const store = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('lists');
  const ran: JsonValue[] = [];
  const requests: JsonObject[][] = [];
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(structuredClone(request.messages) as JsonObject[]); return { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry()
      .register({ name: 'pay', description: 'Pay.', handle: async (args: JsonObject) => { ran.push(args.to ?? null); await during.paying?.(args.to ?? null); return `paid ${String(args.to)}`; } })
      .register({ name: 'look', description: 'Look.', handle: () => { ran.push('LOOKED'); return 'looked'; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay', 'look'], max_steps: 8, requires_approval: ['pay'] } } }),
    config: { lock_wait: 0 },
  });
  const told = (id: string): JsonValue[] => (requests.at(-1) ?? []).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === id).map((entry) => entry.result!);
  /** Every decision in the thread, in order, as "o1 no". */
  const recorded = async (): Promise<string[]> => (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? (message.tool_approval_responses as JsonObject[] | undefined) ?? [] : []))
    .map((entry) => `${String(entry.approval_id)} ${entry.approved === true ? 'yes' : 'no'}`);
  return { session, agent, ran, told, recorded, store };
}

const call = (id: string, to: string, name = 'pay'): JsonObject => ({ id, name, arguments: { to }, result_id: null, reasoning_id: null, reasoning_summary: null });
const ask = (approval: string, id: string): JsonObject => ({ approval_id: approval, tool_call_id: id, arguments_format: 1 });
const step = (calls: JsonObject[], questions: JsonObject[]): JsonObject => ({ type: 'assistant', content: '', tool_calls: calls, additional_content: {}, tool_approval_requests: questions, harness_tool_names: ['pay', 'look'] });
const result = (id: string, to: string, text: string, name = 'pay'): JsonObject => toolResultRow([toolResultEntry({ id, name, arguments: { to } }, text)]);
const three = [{ type: 'user', content: 'go' }, step([call('c1', 'ALICE'), call('c2', 'BOB'), call('c3', 'CAROL')], [ask('o1', 'c1'), ask('o2', 'c2'), ask('o3', 'c3')])];
const one = [{ type: 'user', content: 'go' }, step([call('c1', 'ALICE')], [ask('o1', 'c1')])];
const yes = (approvalId: string): ApprovalDecision => ({ approvalId, approved: true });
const no = (approvalId: string, reason: string | null = null): ApprovalDecision => ({ approvalId, approved: false, reason });
const refused = { code: 'approval_not_pending' };

type Way = (agent: AgentRuntime, session: Session, list: ApprovalDecision[]) => Promise<void>;
const LISTS: Record<string, Way> = {
  recordDecisions: async (_agent, session, list) => await recordDecisions(session, list),
  streamDecision: async (agent, session, list) => { for await (const _step of agent.streamDecision(session, list)) { /* read to the end */ } },
};
const WAYS: Record<string, Way> = {
  recordApproval: async (_agent, session, list) => { for (const entry of list) await recordApproval(session, entry.approvalId, entry.approved, entry.reason ?? null); },
  ...LISTS,
};
/** The step's position, which a started row names. */
const started = async (session: Session, id: string, approval: string): Promise<void> => {
  const asked = (await session.thread().messages()).find(({ message }) => message.type === 'assistant')!;
  await session.thread().record([startedRow({ id, name: 'pay' }, approval, asked.position)], null, HARNESS_RECORDING);
};

describe.each(Object.entries(LISTS))('a list in which one decision is refused, through %s', (_name, way) => {
  it.each([
    ['the refused denial first', [no('o1'), yes('o2'), no('o3', 'not Carol')]],
    ['the refused denial last', [yes('o2'), no('o3', 'not Carol'), no('o1')]],
    ['the approval last', [no('o3', 'not Carol'), no('o1'), yes('o2')]],
  ])('records its denial in time and no approval, %s; the approval counts when it is sent again', async (_what, list) => {
    const { session, agent, ran, told, recorded } = app();
    await session.thread().record([...three, result('c1', 'ALICE', 'paid by the application')]);
    const error = await way(agent, session, list).then(() => null, (thrown: Error) => thrown);
    expect(error).toMatchObject(refused);
    expect(error!.message).toContain('The approval [o1] is no longer pending');
    expect(error!.message).toContain('the approval of [o2]. Send it again.');
    expect(error!.message).toContain('Recorded: the denial of [o3].');
    expect(await recorded()).toEqual(['o3 no']);
    expect(ran).toEqual([]);

    await recordDecisions(session, [yes('o2')]);
    await agent.send(session, '');
    expect(ran).toEqual(['BOB']);
    expect(told('c3')).toEqual(['not Carol']);
    expect(told('c1')).toEqual(['paid by the application']);
  });

  it('a denial and an approval of the same question beside a refused one: the denial is recorded', async () => {
    for (const same of [[yes('o2'), no('o2')], [no('o2'), yes('o2')]]) {
      const { session, agent, ran, recorded } = app();
      await session.thread().record([...three, result('c1', 'ALICE', 'paid by the application')]);
      await expect(way(agent, session, [...same, no('o1')])).rejects.toMatchObject(refused);
      expect(await recorded()).toEqual(['o2 no']);
      await agent.send(session, '');
      expect(ran).toEqual([]);
    }
  });

  it('a denial and an approval of the same question: the denial wins in either order', async () => {
    const denial = { decisions: ['o1 no'], results: [] };
    // The turn that answers the call stores its result with the decision that stands.
    const answer = { decisions: ['o1 no'], results: ['c1: User denied tool execution'] };
    for (const same of [[yes('o1'), no('o1')], [no('o1'), yes('o1')]]) {
      const { session, agent, ran } = app();
      const stored = async () => (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? [{
        decisions: (message.tool_approval_responses as JsonObject[]).map((entry) => `${String(entry.approval_id)} ${entry.approved === true ? 'yes' : 'no'}`),
        results: (message.tool_results as JsonObject[]).map((entry) => `${String(entry.tool_call_id)}: ${String(entry.result)}`),
      }] : []));
      await session.thread().record(one);
      await way(agent, session, same);
      const list = { stored: await stored(), ran: [...ran] };
      await agent.send(session, '');
      // streamDecision goes on into the turn; after recordDecisions the next send does.
      expect({ list, send: { stored: await stored(), ran } }).toEqual({
        list: { stored: way === LISTS.streamDecision ? [denial, answer] : [denial], ran: [] },
        send: { stored: [denial, answer], ran: [] },
      });
    }
  });

  it('a malformed entry throws a TypeError and records nothing', async () => {
    const { session, agent, recorded } = app();
    await session.thread().record(three);
    await expect((async () => await way(agent, session, [no('o1'), { approvalId: '', approved: true }]))()).rejects.toBeInstanceOf(TypeError);
    expect(await recorded()).toEqual([]);
  });

  it('a store that cannot write is reported as it is, never as a refused decision, and the denial can be sent again', async () => {
    const { session, agent, ran, recorded, store } = app();
    await session.thread().record([...three, result('c1', 'ALICE', 'paid by the application')]);
    store.failing = 1;
    await expect(way(agent, session, [no('o1'), no('o2'), yes('o3')])).rejects.toThrow('The store refused the write.');
    expect(await recorded()).toEqual([]);
    await recordDecisions(session, [no('o2')]);
    await agent.send(session, '');
    expect(ran).toEqual([]);
  });
});

describe.each(Object.entries(WAYS))('a decision through %s', (name, way) => {
  it('a denial that is recorded already is accepted again after the call was answered, and nothing is recorded twice', async () => {
    const { session, agent, ran, recorded } = app();
    await session.thread().record(one);
    await recordApproval(session, 'o1', false, 'not Alice');
    await agent.send(session, '');
    await way(agent, session, [no('o1', 'not Alice')]);
    expect(new Set(await recorded())).toEqual(new Set(['o1 no']));
    expect(ran).toEqual([]);
  });

  it('an approval after a recorded denial is refused, records nothing and runs nothing', async () => {
    const { session, agent, ran, told, recorded } = app();
    await session.thread().record(one);
    await recordApproval(session, 'o1', false, 'not Alice');
    await expect(way(agent, session, [yes('o1')])).rejects.toMatchObject(refused);
    expect(await recorded()).toEqual(['o1 no']);
    await agent.send(session, '');
    expect(await recorded()).not.toContain('o1 yes');
    expect(ran).toEqual([]);
    expect(told('c1')).toEqual(['not Alice']);
  });

  it('a first approval of a call the harness answered without one is refused and not recorded', async () => {
    const { session, agent, ran, told, recorded } = app();
    await session.thread().record(one);
    await agent.send(session, '');
    await expect(way(agent, session, [yes('o1')])).rejects.toMatchObject(refused);
    expect(await recorded()).toEqual([]);
    await agent.send(session, '');
    expect(ran).toEqual([]);
    expect(told('c1')).toEqual(['No approval response provided']);
  });

  it('a first approval of a call whose result does not carry the harness\'s mark, as an earlier version stored it, is refused and runs nothing', async () => {
    const { session, agent, ran, told, recorded } = app();
    await session.thread().record([...one, result('c1', 'ALICE', 'No approval response provided')]);
    await expect(way(agent, session, [yes('o1')])).rejects.toMatchObject(refused);
    expect(await recorded()).toEqual([]);
    await agent.send(session, '');
    expect(ran).toEqual([]);
    expect(told('c1')).toEqual(['No approval response provided']);
  });

  it('a denial after the call has started, without a result yet, is refused and not recorded', async () => {
    const { session, agent, ran, recorded } = app();
    await session.thread().record(one);
    await recordApproval(session, 'o1', true);
    await started(session, 'c1', 'o1');
    await expect(way(agent, session, [no('o1')])).rejects.toMatchObject(refused);
    expect(await recorded()).toEqual(['o1 yes']);
    await agent.send(session, '');
    expect(ran).toEqual([]);
  });

  it('a call with two questions that has started under one of them has started for the other too', async () => {
    const { session, agent, ran, recorded } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, step([call('c1', 'ALICE')], [ask('o1', 'c1'), ask('o2', 'c1')])]);
    await started(session, 'c1', 'o1');
    await expect(way(agent, session, [no('o2')])).rejects.toMatchObject(refused);
    expect(await recorded()).toEqual([]);
    await agent.send(session, '');
    expect(ran).toEqual([]);
  });

  it('another call that has started does not make a denial late', async () => {
    const { session, agent, ran, recorded } = app();
    await session.thread().record(three);
    await started(session, 'c1', 'o1');
    await way(agent, session, [no('o2')]);
    expect((await recorded())[0]).toBe('o2 no');
    await agent.send(session, '');
    expect(ran).toEqual([]);
  });

  const free = call('c1', 'FREE', 'look');
  const freeDone = result('c1', 'FREE', 'looked', 'look');
  // [the rows after the approval, whether the call had started, whether the denial comes too late]
  it.each<[string, JsonObject[], boolean, boolean]>([
    ['neither call has a result', [], false, false],
    ['only the call nobody was asked about has its result', [freeDone], false, false],
    ['the asked call has started and the other has its result', [freeDone], true, true],
    ['both calls have results', [freeDone, result('c1', 'ALICE', 'paid')], false, true],
  ])('a denial after an approval, for a call that shares its id with one nobody was asked about: %s', async (_what, after, hasStarted, late) => {
    const { session, agent, ran, recorded } = app();
    await session.thread().record([{ type: 'user', content: 'go' }, step([call('c1', 'ALICE'), free], [ask('o1', 'c1')])]);
    await recordApproval(session, 'o1', true);
    if (after.length > 0) await session.thread().record(after);
    if (hasStarted) await started(session, 'c1', 'o1');
    if (late) await expect(way(agent, session, [no('o1')])).rejects.toMatchObject(refused);
    else await way(agent, session, [no('o1')]);
    expect((await recorded()).includes('o1 no')).toBe(!late);
    await agent.send(session, '');
    expect(ran).toEqual([]);
  });

  it('a denial while the send is running another call stops the call that has not started, and the model reads the reason', async () => {
    let deny: Promise<unknown> | null = null;
    const chat = app({ paying: async (to) => {
      if (to !== 'ALICE') return;
      deny = way(chat.agent, chat.session, [no('o2', 'not Bob')]).then(() => 'accepted', (thrown: { code?: string }) => thrown.code);
      await deny;
    } });
    await chat.session.thread().record(three);
    await recordDecisions(chat.session, [yes('o1'), yes('o2'), yes('o3')]);
    await chat.agent.send(chat.session, '');
    // The stream itself cannot continue: the running send holds the session. Its denial stands all the same.
    expect(await deny).toBe(name === 'streamDecision' ? 'session_locked' : 'accepted');
    expect(chat.ran).toEqual(['ALICE', 'CAROL']);
    expect(chat.told('c2')).toEqual(['not Bob']);
  });
});

describe('streamDecision() while another holder has the session', () => {
  it('records the denials of its list, no approval, and fails with session_locked', async () => {
    const { session, agent, ran, told, recorded } = app();
    await session.thread().record(three);
    await session.lock(async () => {
      await expect(LISTS.streamDecision!(agent, session, [yes('o1'), no('o2', 'not Bob')])).rejects.toMatchObject({ code: 'session_locked' });
    }, 30, 0);
    expect(await recorded()).toEqual(['o2 no']);
    expect(ran).toEqual([]);

    await LISTS.streamDecision!(agent, session, [yes('o1'), no('o2', 'not Bob')]);
    expect(ran).toEqual(['ALICE']);
    expect(told('c2')).toEqual(['not Bob']);
  });
});
