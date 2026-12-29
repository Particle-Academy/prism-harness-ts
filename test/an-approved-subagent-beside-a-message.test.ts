import { AsyncLocalStorage } from 'node:async_hooks';
import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  Plans,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type PlansConfig,
  type Session,
} from '../src/index.js';
import { activeTurn } from '../src/runtime.js';

// An approved call carried out beside a new message. A subagent it starts
// spends from the run that asked for it: the steps that run had left, and its
// plan's shared budget. The turn with the message has a budget of its own, and
// a cancel of either stops both. What ran is read first. Offline.

/** Runs what it is given outside every turn, as another request or another worker does. */
const outside = AsyncLocalStorage.snapshot();

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

type Call = [name: string, args: JsonObject];

const RESEARCH: Call = ['research', { task: 'Look it up.' }];
const lookup = (q: string): Call => ['lookup', { q }];
const WEATHER: Call = ['weather', { city: 'Paris' }];

/** `on.lookup`: what the next `lookup` does while it runs. */
function rig(mode: Partial<ModeConfig>, config: PlansConfig | null = null) {
  const queue: LlmResponse[] = [];
  /** What every answer of the model costs. */
  const costUsd = 0.01;
  const requests: LlmRequest[] = [];
  const ran: string[] = [];
  const on: { lookup: (() => Promise<unknown> | void) | null } = { lookup: null };
  const durable = new Durable();
  const ephemeral = new MemorySessionStore();
  const modes = new ModeRegistry({
    default: 'chat',
    modes: {
      chat: {
        system_prompt: 'You are a travel agent.', tools: ['weather', 'lookup', 'research'],
        subagents: { research: { mode: 'research', max_steps: 8 } }, plans: config !== null, ...mode,
      } as ModeConfig,
      research: { system_prompt: 'You research.', tools: ['lookup'], max_steps: 8 } as ModeConfig,
    },
  });
  const tools = new ToolRegistry()
    .register({ name: 'weather', handle: () => { ran.push('weather'); return 'Sunny'; } })
    .register({ name: 'lookup', handle: async () => {
      ran.push('lookup');
      const act = on.lookup;
      on.lookup = null;
      await act?.();
      return 'Found';
    } });
  const plans = config === null ? null : new Plans({ modes, config: { enabled: true, ...config } });
  const runtime = new AgentRuntime({
    modes,
    tools,
    client: async (request) => {
      requests.push(request);
      const next = queue.shift();
      if (next === undefined) throw new Error('The scripted model has no response left.');
      return next;
    },
  });
  const harness = new PrismHarness({
    drivers: { memory: () => ephemeral, durable: () => durable },
    stores: { ephemeral: 'memory', durable: 'durable' },
    runtime,
    ...(plans === null ? {} : { plans }),
  });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat');
  tools.register(new SubagentRunner(harness, runtime).tool(modes.resolve('chat').subagents.research!, session(), RunContext.root('host', new RunBudget(100)), 'host_run'));

  let made = 0;
  const calls = (...asked: Call[]): void => {
    queue.push({ text: '', finishReason: 'tool_calls', costUsd, toolCalls: asked.map(([name, args]) => ({ id: `call_${++made}`, name, arguments: args })) });
  };
  const text = (answer: string): void => { queue.push({ text: answer, finishReason: 'stop', costUsd }); };
  const send = async (prompt: string) => await runtime.send(session(), prompt);
  const rows = async (): Promise<JsonObject[]> => (await session().thread().messages()).map((entry) => entry.message);
  /** Every question stored on the session so far, by its approval id. */
  const asked = async (): Promise<string[]> => (await rows()).flatMap((row) => (row.tool_approval_requests ?? []) as JsonObject[]).map((request) => request.approval_id as string);
  /** What is stored as the outcome of the subagent's call. */
  const outcomes = async (): Promise<string[]> => (await rows()).filter((row) => row.type === 'tool_result')
    .flatMap((row) => row.tool_results as JsonObject[]).filter((entry) => entry.tool_name === 'research').map((entry) => String(entry.result));
  const users = async (): Promise<unknown[]> => (await rows()).filter((row) => row.type === 'user').map((row) => row.content);

  /** `asking` in one reply to "Go", and a yes to each of its questions. */
  const approved = async (...asking: Call[]): Promise<void> => {
    calls(...asking);
    const { pendingApprovals } = await send('Go');
    expect(pendingApprovals).toHaveLength(asking.length);
    for (const { id } of pendingApprovals) await recordApproval(session(), id, true);
    expect(ran).toEqual([]);
  };

  return { queue, requests, ran, on, durable, runtime, session, calls, text, send, asked, outcomes, users, approved };
}

type Rig = ReturnType<typeof rig>;

/** A plan with one shared budget whose step asked for the subagent and got its yes, with one step of that budget used. */
async function planned(maxSteps: number, given: { mode?: Partial<ModeConfig>; maxCostUsd?: number } = {}): Promise<Rig> {
  const r = rig({ requires_approval: ['research'], ...given.mode }, { budget: { mode: 'shared', max_steps: maxSteps, max_cost_usd: given.maxCostUsd ?? null } });
  r.calls(['plan_draft', { goal: 'Plan the trip', steps: [{ title: 'Step 1', instruction: 'Do part 1 of the work.', owner: 'agent' }] }]);
  const plan = (await r.send('Plan the trip')).pendingApprovals[0]!;
  await recordApproval(r.session(), plan.id, true);
  r.text('Plan approved.');
  await r.send('');
  const before = await r.asked();
  r.calls(RESEARCH);
  await (await r.session().plan()).advance();
  const [question, ...more] = (await r.asked()).filter((id) => !before.includes(id));
  expect(more).toEqual([]);
  await recordApproval(r.session(), question!, true);
  expect(r.ran).toEqual([]);
  expect(await used(r)).toBe(1);
  return r;
}

const used = async (r: Rig): Promise<number> => (await (await r.session().plan()).budget())!.steps;
const held = async (r: Rig): Promise<unknown> => (await r.durable.get(`${r.session().key()}:plan-budget`))!.holds;

/** The next lookup cancels the turn it runs in. */
function cancels(r: Rig): void {
  r.on.lookup = () => { activeTurn(r.session().key())!.run.ledger.cancel('stop'); };
}

describe('an approved subagent carried out beside a new message', () => {
  it('spends from the shared budget of the plan whose step asked for it', async () => {
    const r = await planned(10);
    r.calls(lookup('a'));   // the subagent
    r.text('Found it.');    // the subagent
    r.text('Answer.');      // the turn with the message
    const answer = await r.send('Something else.');

    expect(r.ran).toEqual(['lookup']);
    expect(answer.text).toBe('Answer.');
    // The two steps of the subagent, not the one of the message, and nothing is held.
    expect(await used(r)).toBe(3);
    expect(await held(r)).toEqual({});

    r.text('Another answer.');
    await r.send('And now?');
    expect(r.ran).toEqual(['lookup']);
    expect(await used(r)).toBe(3);
    expect(await r.outcomes()).toEqual(['Found it.']);
  });

  it('takes no more than the plan has left', async () => {
    const r = await planned(2);
    r.calls(lookup('a'));   // the subagent: its only step
    r.calls(lookup('b'));   // the turn with the message, on its own budget
    r.text('Answer.');
    const answer = await r.send('Something else.');

    expect(r.ran).toEqual(['lookup', 'lookup']);
    expect(answer.text).toBe('Answer.');
    expect(await used(r)).toBe(2);
    const outcomes = await r.outcomes();
    expect(outcomes).toHaveLength(1);
    expect(outcomes[0]).toMatch(/^The \[research\] subagent stopped early:/);
  });

  it("does not run once the plan's budget is spent, and the message is answered", async () => {
    const r = await planned(1);
    const before = r.requests.length;
    r.text('Answer.');
    const answer = await r.send('Something else.');

    expect(r.ran).toEqual([]);
    // The one model step is that of the message, which is not the plan's.
    expect(r.requests.length - before).toBe(1);
    expect(answer.text).toBe('Answer.');
    expect(await used(r)).toBe(1);
    expect(await r.outcomes()).toEqual(['The [research] subagent did not run: its run has no steps left.']);
  });

  it('takes no more than the run that asked had left, and the message has a budget of its own', async () => {
    const r = rig({ requires_approval: ['research'], max_steps: 3 });
    await r.approved(RESEARCH);
    const before = r.requests.length;
    for (const q of ['a', 'b']) r.calls(lookup(q));   // the subagent: two of the three steps were left
    for (const q of ['c', 'd']) r.calls(lookup(q));   // the message has all three of its own
    r.text('Answer.');
    const answer = await r.send('Something else.');

    expect(r.ran).toEqual(['lookup', 'lookup', 'lookup', 'lookup']);
    expect(r.requests.length - before).toBe(5);
    expect(answer.text).toBe('Answer.');
    const outcomes = await r.outcomes();
    expect(outcomes).toHaveLength(1);
    expect(outcomes[0]).toMatch(/^The \[research\] subagent stopped early:/);
  });

  it('is the only call refused where the run that asked has no step left', async () => {
    const r = rig({ requires_approval: ['research', 'weather'], max_steps: 1 });
    await r.approved(RESEARCH, WEATHER);
    const before = r.requests.length;
    r.text('Answer.');
    const answer = await r.send('Something else.');

    expect(r.ran).toEqual(['weather']);
    expect(await r.outcomes()).toEqual(['The [research] subagent did not run: its run has no steps left.']);
    expect(answer.text).toBe('Answer.');
    expect(r.requests.length - before).toBe(1);
  });
});

describe.each([['advance()', false], ['streamAdvance()', true]])("an approved subagent carried out by the plan's next turn, with %s", (_how, streams) => {
  const advance = async (r: Rig): Promise<string> => {
    const plan = await r.session().plan();
    if (!streams) return (await plan.advance()).status;
    const steps = plan.streamAdvance();
    for (;;) {
      const next = await steps.next();
      if (next.done === true) return next.value.status;
    }
  };
  const cost = async (r: Rig): Promise<number> => (await (await r.session().plan()).budget())!.cost_usd;

  /** One more advance starts no call again, and leaves nothing held. */
  async function nothingMore(r: Rig, ran: string[]): Promise<void> {
    r.text('Nothing to add.');
    await advance(r);
    expect(r.ran).toEqual(ran);
    expect(await r.outcomes()).toHaveLength(1);
    expect(await held(r)).toEqual({});
  }

  it('neither limit is tight: it runs once, and the plan is charged once', async () => {
    const r = await planned(20, { maxCostUsd: 1 });
    const spent = await cost(r);
    r.calls(lookup('a'));   // the subagent
    r.text('Found it.');    // the subagent
    r.text('Step done.');   // the turn of the plan
    expect(await advance(r)).toBe('ran');

    expect(r.ran).toEqual(['lookup']);
    expect(await r.outcomes()).toEqual(['Found it.']);
    expect(await used(r)).toBe(4);
    expect(await cost(r) - spent).toBeCloseTo(0.03, 6);
    expect(await held(r)).toEqual({});
    await nothingMore(r, ['lookup']);
  });

  it('the plan has no more steps than one turn may take: it runs once', async () => {
    const r = await planned(4);
    r.calls(lookup('a'));
    r.text('Found it.');
    r.text('Step done.');
    expect(await advance(r)).toBe('ran');

    expect(r.ran).toEqual(['lookup']);
    expect(await r.outcomes()).toEqual(['Found it.']);
    expect(await used(r)).toBe(4);
    expect(await held(r)).toEqual({});
    await nothingMore(r, ['lookup']);
  });

  it('the plan has a cost limit that is nearly spent: it runs once, and stops there', async () => {
    const r = await planned(20, { maxCostUsd: 0.02 });
    const before = r.requests.length;
    r.calls(lookup('a'));   // the subagent: what was left of the cost
    await advance(r);

    expect(r.ran).toEqual(['lookup']);
    expect(r.requests.length - before).toBe(1);
    const outcomes = await r.outcomes();
    expect(outcomes).toHaveLength(1);
    expect(outcomes[0]).toMatch(/^The \[research\] subagent stopped early: its run's cost budget is spent/);
    expect(await used(r)).toBe(2);
    expect(await cost(r)).toBeCloseTo(0.02, 6);
    expect(await held(r)).toEqual({});
    await nothingMore(r, ['lookup']);
  });

  it('it takes no more steps than the run that asked had left', async () => {
    const r = await planned(20, { mode: { max_steps: 3 } });
    for (const q of ['a', 'b']) r.calls(lookup(q));   // the subagent: two of the three steps were left
    r.text('Step done.');                             // the turn of the plan
    expect(await advance(r)).toBe('ran');

    expect(r.ran).toEqual(['lookup', 'lookup']);
    const outcomes = await r.outcomes();
    expect(outcomes).toHaveLength(1);
    expect(outcomes[0]).toMatch(/^The \[research\] subagent stopped early: its run has no steps left/);
    expect(await used(r)).toBe(4);
    expect(await held(r)).toEqual({});
    await nothingMore(r, ['lookup', 'lookup']);
  });
});

describe('an approved call that cancels the turn it runs in', () => {
  it.each([['without a message', ''], ['beside a new message', 'Something else.']])('%s: the next approved call does not start, and its approval stays', async (_how, prompt) => {
    const r = rig({ requires_approval: ['lookup', 'weather'] });
    await r.approved(lookup('a'), WEATHER);
    cancels(r);
    const before = r.requests.length;
    const stopped = await r.send(prompt);

    expect(r.ran).toEqual(['lookup']);
    expect(stopped.stoppedBecause).toBe('stop');
    expect(r.requests).toHaveLength(before);
    expect(await r.users()).toEqual(['Go']);

    // The other call keeps its yes, for the next turn.
    r.text('Done.');
    await r.send('');
    expect(r.ran).toEqual(['lookup', 'weather']);
  });

  it('beside a new message, with no call behind it: the turn stops before the model', async () => {
    const r = rig({ requires_approval: ['lookup'] });
    await r.approved(lookup('a'));
    cancels(r);
    const before = r.requests.length;
    const stopped = await r.send('Something else.');

    expect(r.ran).toEqual(['lookup']);
    expect(stopped.stoppedBecause).toBe('stop');
    expect(r.requests).toHaveLength(before);
  });
});

describe('a tool that sends a new message to the session its own run is on', () => {
  const code = (error: unknown): unknown => (error as { code?: unknown }).code ?? error;

  it('is refused while its approved call runs, also with streamSteps(), and nothing of the message is stored', async () => {
    const r = rig({ requires_approval: ['lookup'] });
    await r.approved(lookup('a'));
    const seen: unknown[] = [];
    r.on.lookup = async () => {
      const steps = async (): Promise<void> => { for await (const _step of r.runtime.streamSteps(r.session(), 'Inner.')) { /* drained */ } };
      seen.push(await steps().then(() => 'ran', code));
      seen.push(await r.send('Inner.').then(() => 'ran', code));
    };
    r.text('Done.');
    await r.send('');

    expect(seen).toEqual(['session_locked', 'session_locked']);
    expect(r.ran).toEqual(['lookup']);
    expect(await r.users()).toEqual(['Go']);
  });

  it('is refused while another call on the session has a stored yes, and that call runs in the next turn', async () => {
    const r = rig({ requires_approval: ['weather'] });
    const seen: unknown[] = [];
    r.on.lookup = async () => {
      // Another request on the same session: it asks for a call, and the person says yes.
      const { pendingApprovals } = await outside(() => r.send('Other.'));
      for (const { id } of pendingApprovals) await recordApproval(r.session(), id, true);
      seen.push(pendingApprovals.length, await r.send('Inner.').then(() => 'ran', code));
    };
    r.calls(lookup('a'));
    r.calls(WEATHER);
    await expect(r.send('Go')).rejects.toMatchObject({ code: 'parked_elsewhere' });

    expect(seen).toEqual([1, 'session_locked']);
    expect(r.ran).toEqual(['lookup']);
    expect(await r.users()).toEqual(['Go', 'Other.']);

    r.text('Done.');
    await r.send('');
    expect(r.ran).toEqual(['lookup', 'weather']);
  });
});
