import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  Plans,
  PrismHarness,
  RunBudget,
  RunContext,
  SkillRegistry,
  Subagent,
  SubagentRunner,
  ToolAuthorizer,
  ToolRegistry,
  recordApproval,
  type AgentResponse,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type Session,
} from '../src/index.js';

// A subagent, the skill reader and the plan tools come with a mode. Once the
// session's mode is switched during a run, the new mode itself has to have
// them: a `*` in its tools names none of them, a subagent counts only with the
// same whole declaration, and the reader reads the new mode's skills. Judged at
// what ran: the subagent's requests, the plan in the store, the texts read.
// Offline.

const SKILLS = new SkillRegistry(join(fileURLToPath(new URL('.', import.meta.url)), 'fixtures', 'g391-skills'));
const NOTES = { research: SKILLS.read('research', 'NOTES.md'), travel: SKILLS.read('travel', 'NOTES.md') };
const WORKER = { description: 'Does the work.', mode: 'work', max_steps: 4 };
const PLAN: JsonObject = { goal: 'Tidy up.', steps: [{ title: 'Sort', instruction: 'Sort the files.', owner: 'agent' }] };
const gone = (tool: string): string => `Not run: ${tool} is not available to this run.`;

class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

type Agent = 'general' | 'named';
interface Options {
  /** What the first mode asks a person about. */
  asks?: string[];
  /** The subagent's tool comes from a provider, behind an offer policy. */
  wrapped?: boolean;
  /** The declaration the subagent's tool runs, where it is not the first mode's. */
  runs?: Subagent;
  /** A person is asked about each plan. */
  asksAboutPlans?: boolean;
}

/** The first mode has the subagent `worker`, the skill `research` and plans. `flip` switches the session to `second`. */
function rig(agent: Agent, second: ModeConfig, options: Options = {}) {
  const queue: LlmResponse[] = [];
  const requests: LlmRequest[] = [];
  const during: { answer: (() => Promise<unknown>) | null } = { answer: null };
  let work = 0;
  const modes: Record<string, ModeConfig> = {
    first: { system_prompt: 'First.', tools: ['flip', 'worker', 'skill_read'], max_steps: 8, requires_approval: options.asks ?? [], skills: ['research'], plans: true, subagents: { worker: WORKER } },
    second: { system_prompt: 'Second.', max_steps: 8, ...second },
    work: { system_prompt: 'Work.', tools: [], max_steps: 8 },
    other: { system_prompt: 'Work.', tools: [], max_steps: 8 },
  };
  const all = new ModeRegistry(agent === 'general' ? { default: 'first', modes } : { default: 'none', modes: {}, agents: { scout: { owner: 'app', default: 'first', modes } } });
  const own = all.forAgent(agent === 'general' ? null : 'scout');
  const tools = new ToolRegistry();
  const registry = tools.forAgent(agent === 'general' ? null : 'scout');
  const plans = new Plans({ modes: all, config: { enabled: true, require_approval: options.asksAboutPlans === true } });
  const runtime = new AgentRuntime({
    modes: all, tools, skills: SKILLS,
    ...(options.wrapped === true ? { authorizer: new ToolAuthorizer({ enabled: true, offer: () => true }) } : {}),
    client: async (request) => {
      if (request.systemPrompt.startsWith('Work.')) { work += 1; return { text: 'Worked.', finishReason: 'stop' }; }
      requests.push(request);
      const act = during.answer;
      during.answer = null;
      await act?.();
      return queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
    },
  });
  const memory = new MemorySessionStore();
  const durable = new Durable();
  const harness = new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' }, runtime, plans });
  const user = { type: 'User', id: 1 };
  const open = (): Session => (agent === 'general' ? harness.for(user) : harness.forAgent('scout').for(user)).session('chat');
  registry.register({ name: 'flip', handle: async () => { await open().usingMode('second'); return 'switched'; } }, 'app');
  const worker = new SubagentRunner(harness, runtime)
    .tool(options.runs ?? own.resolve('first').subagents.worker!, open(), RunContext.root('host', new RunBudget(100)), 'host_run');
  if (options.wrapped === true) registry.registerProvider(() => [worker], 'app', 'crew');
  else registry.register(worker, 'app');

  const results = async (): Promise<JsonObject[]> => (await open().thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : []));
  return {
    open, during,
    /** One turn whose first reply makes these calls. */
    turn: async (...calls: [string, JsonObject?][]): Promise<AgentResponse> => {
      queue.push({ text: '', finishReason: 'tool_calls', toolCalls: calls.map(([name, args], at) => ({ id: `c${at}`, name, arguments: args ?? {} })) });
      return await runtime.send(open(), 'go');
    },
    /** Carries out what was answered. */
    resume: async (): Promise<AgentResponse> => await runtime.send(open(), ''),
    /** How often the subagent worked, how many plans there are, and the notes that were read. */
    ran: async () => {
      const texts = (await results()).map((entry) => entry.result);
      return {
        worker: work,
        plans: (await plans.load(open())) === null ? 0 : 1,
        research: texts.filter((text) => text === NOTES.research).length,
        travel: texts.filter((text) => text === NOTES.travel).length,
      };
    },
    /** The state of the plan, and null for none. */
    plan: async (): Promise<string | null> => (await plans.load(open()))?.status ?? null,
    /** The outcome of the call at `at`, as it is stored last. */
    outcome: async (at: number): Promise<unknown> => (await results()).filter((entry) => entry.tool_call_id === `c${at}`).at(-1)?.result,
    offers: (): string[][] => requests.map((request) => request.tools.map((tool) => tool.name)),
  };
}

const TASK: [string, JsonObject] = ['worker', { task: 'Work.' }];
const DRAFT: [string, JsonObject] = ['plan_draft', PLAN];
const read = (skill: string): [string, JsonObject] => ['skill_read', { skill, path: 'NOTES.md' }];
const EVERYTHING: [string, JsonObject?][] = [['flip'], TASK, read('research'), DRAFT];

describe.each(['general', 'named'] as const)('the mode is switched by the first call of a step: %s agent', (agent) => {
  const same: ModeConfig = { tools: ['flip', 'worker', 'skill_read'], skills: ['research'], plans: true, subagents: { worker: WORKER } };

  it('the new mode has the same subagent, skill and plans: each call runs once', async () => {
    const r = rig(agent, same);
    await r.turn(...EVERYTHING);
    expect(await r.ran()).toEqual({ worker: 1, plans: 1, research: 1, travel: 0 });
  });

  it('nobody switches: each call runs once', async () => {
    const r = rig(agent, { tools: [] });
    await r.turn(...EVERYTHING.slice(1));
    expect(await r.ran()).toEqual({ worker: 1, plans: 1, research: 1, travel: 0 });
  });

  it('the new mode has every tool by a star, and no subagent, no skill and no plans: none of the three runs or is offered again', async () => {
    const r = rig(agent, { tools: ['*'] });
    await r.turn(...EVERYTHING);
    expect(await r.ran()).toEqual({ worker: 0, plans: 0, research: 0, travel: 0 });
    expect(await r.outcome(0)).toBe('switched');
    expect([await r.outcome(1), await r.outcome(2), await r.outcome(3)]).toEqual([gone('worker'), gone('skill_read'), gone('plan_draft')]);
    expect(r.offers().at(-1)).toEqual(['flip']);
  });

  it('the new mode has them by a star and declares the same: the subagent and the plan tool run once', async () => {
    const r = rig(agent, { ...same, tools: ['*'] });
    await r.turn(['flip'], TASK, DRAFT);
    expect(await r.ran()).toMatchObject({ worker: 1, plans: 1 });
  });

  it.each([
    ['description', { description: 'Does other work.' }],
    ['mode', { mode: 'other' }],
    ['budget', { max_steps: 3 }],
    ['cost budget', { max_cost_usd: 1 }],
    ['scope', { scope: 'elsewhere' }],
    ['provider', { provider: 'p2' }],
    ['model', { model: 'm2' }],
    ['choice to inherit the model', { inherit_session_model: true }],
  ])('the new mode has a subagent of the same name with another %s: it does not run', async (_what, other) => {
    const r = rig(agent, { ...same, subagents: { worker: { ...WORKER, ...other } } });
    await r.turn(['flip'], TASK);
    expect((await r.ran()).worker).toBe(0);
    expect(await r.outcome(1)).toBe(gone('worker'));
  });

  it('the new mode has another skill: the reader reads that one, and no longer the first', async () => {
    const r = rig(agent, { ...same, skills: ['travel'] });
    await r.turn(['flip'], read('research'), read('travel'));
    expect(await r.ran()).toMatchObject({ research: 0, travel: 1 });
  });

  it('the subagent was approved before the switch: with the same declaration it runs once, without one it does not run', async () => {
    for (const [second, times] of [[same, 1], [{ tools: ['*'] }, 0]] as const) {
      const r = rig(agent, second, { asks: ['flip', 'worker'] });
      const parked = await r.turn(['flip'], TASK);
      expect(parked.pendingApprovals).toHaveLength(2);
      for (const { id } of parked.pendingApprovals) await recordApproval(r.open(), id, true);
      await r.resume();
      expect(await r.outcome(0)).toBe('switched');
      expect((await r.ran()).worker).toBe(times);
    }
  });

  it('switched while the model is answering, to a mode that asks about the name and declares another subagent: nobody is asked, and it does not run', async () => {
    const r = rig(agent, { ...same, requires_approval: ['worker'], subagents: { worker: { ...WORKER, max_steps: 3 } } });
    r.during.answer = () => r.open().usingMode('second');
    const response = await r.turn(TASK);
    expect(response.pendingApprovals).toEqual([]);
    expect((await r.ran()).worker).toBe(0);
  });
});

describe('the declaration the tool runs is what is compared', () => {
  const same: ModeConfig = { tools: ['flip', 'worker'], subagents: { worker: WORKER } };

  it('behind an offer policy and under its provider\'s name: the same runs once, another does not run', async () => {
    for (const [second, times] of [[same, 1], [{ ...same, subagents: { worker: { ...WORKER, max_steps: 3 } } }, 0]] as const) {
      const r = rig('general', second, { wrapped: true });
      await r.turn(['flip'], TASK);
      expect((await r.ran()).worker).toBe(times);
    }
  });

  it.each([false, true])('its tool runs another declaration than both modes have: it is not offered and does not run (behind a policy: %s)', async (wrapped) => {
    const r = rig('general', same, { wrapped, runs: new Subagent('worker', 'Does the work.', 'other', new RunBudget(4)) });
    await expect(r.turn(['flip'], TASK)).rejects.toMatchObject({ code: 'tool_not_available' });
    expect(r.offers()[0]).not.toContain('worker');
    expect((await r.ran()).worker).toBe(0);
  });
});

describe.each(['general', 'named'] as const)('a question about what comes with a mode: %s agent', (agent) => {
  const NOT_OFFERED = 'Tool call was not run because its tool is not offered';
  const MODES: [string, ModeConfig, boolean][] = [
    ['has plans, and its tools do not name the plan tools', { tools: ['flip'], plans: true }, true],
    ['has every tool by a star and no plans', { tools: ['*'] }, false],
  ];
  const approveAll = async (r: ReturnType<typeof rig>, { pendingApprovals }: AgentResponse, count: number): Promise<void> => {
    expect(pendingApprovals).toHaveLength(count);
    for (const { id } of pendingApprovals) await recordApproval(r.open(), id, true);
  };

  it.each(MODES)('switched while the model is answering, and the new mode %s: a person is asked about a plan only where there are plans', async (_what, second, has) => {
    const r = rig(agent, second, { asksAboutPlans: true });
    r.during.answer = () => r.open().usingMode('second');
    const { pendingApprovals } = await r.turn(DRAFT);
    expect(pendingApprovals).toHaveLength(has ? 1 : 0);
    expect((await r.plan()) === null).toBe(!has);
    if (!has) expect(await r.outcome(0)).toBe(gone('plan_draft'));
  });

  it.each(MODES)('a plan was approved, an earlier call of the step switches the mode, and the new mode %s: it starts only where there are plans', async (_what, second, has) => {
    const r = rig(agent, second, { asks: ['flip'], asksAboutPlans: true });
    await approveAll(r, await r.turn(['flip'], DRAFT), 2);
    await r.resume();
    expect(await r.outcome(0)).toBe('switched');
    expect((await r.plan()) === 'active').toBe(has);
    if (!has) expect(await r.outcome(1)).toBe(gone('plan_draft'));
  });

  it.each(MODES)('a plan was approved, the mode is switched before the next turn, and the new mode %s: it starts only where there are plans', async (_what, second, has) => {
    const r = rig(agent, second, { asksAboutPlans: true });
    await approveAll(r, await r.turn(DRAFT), 1);
    await r.open().usingMode('second');
    await r.resume();
    expect((await r.plan()) === 'active').toBe(has);
    if (!has) expect(await r.outcome(0)).toBe(NOT_OFFERED);
  });

  it.each<[string, ModeConfig, number]>([
    ['has the skill', { tools: ['skill_read'], skills: ['research'] }, 1],
    ['has every tool by a star and no skill', { tools: ['*'] }, 0],
  ])('a read was approved, the mode is switched before the next turn, and the new mode %s', async (_what, second, times) => {
    const r = rig(agent, second, { asks: ['skill_read'] });
    await approveAll(r, await r.turn(read('research')), 1);
    await r.open().usingMode('second');
    await r.resume();
    expect((await r.ran()).research).toBe(times);
    if (times === 0) expect(await r.outcome(0)).toBe(NOT_OFFERED);
  });
});
