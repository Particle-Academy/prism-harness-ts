import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type JsonValue,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';

// A run that was cancelled, or whose time is over, starts no approved call: the
// approval stays, and the call runs when a run may go on. Judged at the
// tools that ran, the requests the client receives and the stored rows. Offline.

const SCHEMA = { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };
const WAYS = ['send', 'stream', 'structured'] as const;
type Way = typeof WAYS[number];
const DONE: LlmResponse = { text: '{"ok":true}', finishReason: 'stop', structured: { ok: true } };
const asks = (...calls: [string, string, number][]): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: calls.map(([id, name, n]) => ({ id, name, arguments: { n } })) });

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

function rig(replies: LlmResponse[] = [], onCall: (name: string, n: number) => void = () => undefined) {
  const durable = new Durable();
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('stopped');
  const tools = new ToolRegistry();
  // The mode asks a person about `pay` and about nothing else.
  for (const name of ['pay', 'look']) tools.register({ name, handle: (args) => { ran.push(`${name} ${String(args.n)}`); onCall(name, args.n as number); return `${name}: RECORD ${String(args.n)}`; } });
  const agent = new AgentRuntime({
    client: async (request: LlmRequest): Promise<LlmResponse> => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return replies[requests.length - 1] ?? DONE; },
    tools,
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay', 'look'], max_steps: 6, requires_approval: ['pay'] } } }),
  });
  const turn = async (way: Way, prompt: string, context?: RunContext) => {
    if (way === 'send') return await agent.send(session, prompt, undefined, context);
    if (way === 'structured') return await agent.sendStructured(session, prompt, SCHEMA, undefined, context);
    const steps = agent.streamSteps(session, prompt, undefined, context);
    let next = await steps.next();
    while (next.done !== true) next = await steps.next();
    return next.value;
  };
  return { session, agent, ran, requests, turn };
}

type Rig = ReturnType<typeof rig>;
const results = (rows: readonly JsonObject[], id: string): JsonValue[] => rows.filter((row) => row.type === 'tool_result')
  .flatMap((row) => (row.tool_results ?? []) as JsonObject[]).filter((entry) => entry.tool_call_id === id).map((entry) => entry.result!);
const messages = async (r: Rig): Promise<JsonObject[]> => (await r.session.thread().messages()).map((entry) => entry.message);
const sent = (r: Rig, id: string): JsonValue[] => results(r.requests.at(-1)!.messages, id);

describe('two approved calls, and the run is stopped while the first one runs', () => {
  const STOPS: [string, (context: RunContext, stopped: { now: boolean }) => void][] = [
    ['cancelled', (context) => { context.ledger.cancel('enough'); }],
    ['out of time', (_context, stopped) => { stopped.now = true; }],
  ];
  for (const [label, stop] of STOPS) {
    it.each(WAYS)(`${label}, %s: the second call does not run, its approval stays stored, and it runs when a run may go on`, async (way) => {
      const context = RunContext.root('root', new RunBudget(6, null, 60));
      const stopped = { now: false };
      context.ledger.elapsedSeconds = () => (stopped.now ? 61 : 0);
      const r = rig([asks(['c', 'pay', 1], ['d', 'pay', 2])], (_name, n) => { if (n === 1) stop(context, stopped); });
      const { pendingApprovals } = await r.agent.send(r.session, 'go');
      expect(pendingApprovals).toHaveLength(2);
      for (const { id } of pendingApprovals) await recordApproval(r.session, id, true);
      const stoppedRun = await r.turn(way, '', context);
      expect(r.ran).toEqual(['pay 1']);
      expect(stoppedRun.finishReason).toBe('budget_exhausted');
      expect(r.requests).toHaveLength(1);
      expect(results(await messages(r), 'c')).toEqual(['pay: RECORD 1']);
      expect(results(await messages(r), 'd')).toEqual([]);
      const stored = (await messages(r)).flatMap((row) => (row.tool_approval_responses ?? []) as JsonObject[]).filter((entry) => entry.approval_id === pendingApprovals[1]!.id);
      expect(stored.length).toBeGreaterThan(0);
      expect(stored.every((entry) => entry.approved === true)).toBe(true);
      await r.turn(way, '');
      expect(r.ran).toEqual(['pay 1', 'pay 2']);
      expect([sent(r, 'c'), sent(r, 'd')]).toEqual([['pay: RECORD 1'], ['pay: RECORD 2']]);
    });
  }

});

describe('one approved call, and the run is stopped before it begins', () => {
  const said = async (r: Rig): Promise<unknown[]> => (await messages(r)).filter((row) => row.type === 'user').map((row) => row.content);
  for (const [label, prompt] of [['with a new message', 'more'], ['without one', '']] as const) {
    for (const reason of ['cancelled', 'out of time'] as const) {
      it.each(WAYS)(`${reason}, ${label}, %s: no call runs, the approval stays, ${prompt === '' ? '' : 'the message is not stored, '}and the call runs when a run may go on`, async (way) => {
        const context = RunContext.root('root', new RunBudget(6, null, 60));
        if (reason === 'cancelled') context.ledger.cancel('enough');
        else context.ledger.elapsedSeconds = () => 61;
        const r = rig([asks(['c', 'pay', 1])]);
        const { pendingApprovals } = await r.agent.send(r.session, 'go');
        await recordApproval(r.session, pendingApprovals[0]!.id, true);
        if (prompt === '') {
          const stoppedRun = await r.turn(way, prompt, context);
          expect(stoppedRun.finishReason).toBe('budget_exhausted');
          expect(stoppedRun.stoppedBecause).toContain(reason === 'cancelled' ? 'enough' : 'time budget exhausted');
        } else {
          // Refused before it begins: such a run cannot take the message.
          await expect(r.turn(way, prompt, context)).rejects.toMatchObject({ code: 'run_not_permitted' });
        }
        expect(r.ran).toEqual([]);
        expect(r.requests).toHaveLength(1);
        expect(results(await messages(r), 'c')).toEqual([]);
        expect(await said(r)).toEqual(['go']);
        await r.turn(way, '');
        expect(r.ran).toEqual(['pay 1']);
        expect(sent(r, 'c')).toEqual(['pay: RECORD 1']);
      });
    }

    it(`control: no steps left, not cancelled, ${label}: the approved call runs${prompt === '' ? '' : ', and the message is stored'}`, async () => {
      const context = RunContext.root('root', new RunBudget(1));
      context.ledger.recordSteps(1);
      const r = rig([asks(['c', 'pay', 1])]);
      const { pendingApprovals } = await r.agent.send(r.session, 'go');
      await recordApproval(r.session, pendingApprovals[0]!.id, true);
      expect((await r.turn('send', prompt, context)).finishReason).toBe('budget_exhausted');
      expect(r.ran).toEqual(['pay 1']);
      expect(results(await messages(r), 'c')).toEqual(['pay: RECORD 1']);
      expect(await said(r)).toEqual(prompt === '' ? ['go'] : ['go', 'more']);
      expect(r.requests).toHaveLength(1);
    });
  }

  it('cancelled, with a new message, and no approved call waits: the message is stored, as before', async () => {
    const context = RunContext.root('root', new RunBudget(6));
    context.ledger.cancel('enough');
    const r = rig();
    await r.turn('send', 'more', context);
    expect(await said(r)).toEqual(['more']);
    expect(r.requests).toEqual([]);
  });

  it('two calls of one reply that need nobody: a cancel during the first one stops the second call and the next request', async () => {
    const context = RunContext.root('root', new RunBudget(6));
    const r = rig([asks(['c', 'look', 1], ['d', 'look', 2])], (_name, n) => { if (n === 1) context.ledger.cancel('enough'); });
    await r.turn('send', 'go', context);
    expect(r.ran).toEqual(['look 1']);
    expect(r.requests).toHaveLength(1);
  });
});
