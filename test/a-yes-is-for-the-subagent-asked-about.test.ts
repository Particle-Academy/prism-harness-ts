import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  Subagent,
  SubagentRunner,
  ToolRegistry,
  recordApproval,
  type HarnessTool,
  type JsonObject,
  type JsonValue,
  type LlmRequest,
  type ModeConfig,
  type Session,
} from '../src/index.js';

// A yes to a call of a subagent is a yes to that subagent as it was declared
// when the person was asked. In a turn whose mode declares another one under
// the name, or none, it starts nothing. Judged at what ran: the subagent's own
// requests, and the runs of a registered tool of the same name. Offline.

const KEY = 'harness_asked_subagents';
const NOT_OFFERED = 'Tool call was not run because its tool is not offered';
const gone = (tool: string): string => `Not run: ${tool} is not available to this run.`;
const WORKER = { description: 'Looks something up.', mode: 'work' };
const OTHER = { ...WORKER, max_steps: 5 };
type Declared = JsonObject | null;

class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

interface Options {
  agent?: 'general' | 'named';
  /**
   * How the tool `worker` is registered: `fixed` runs what the first mode declares, `built` is built anew for each turn
   * from what the mode of that turn declares (a plain tool where it declares none), `plain` is no subagent.
   */
  kind?: 'fixed' | 'built' | 'plain';
  asks?: boolean;
  second?: ModeConfig;
}

/** A conversation in the mode `first`, whose model calls `worker`, until it is switched to `second`. */
function desk(first: Declared, second: Declared, { agent = 'general', kind = 'built', asks = true, second: more = {} }: Options = {}) {
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  let calls = ['worker'];
  let moded: 'first' | 'second' = 'first';
  const mode = (declared: Declared, prompt: string): ModeConfig => ({ system_prompt: prompt, tools: ['*'], max_steps: 8, requires_approval: asks ? ['*'] : [], ...(declared === null ? {} : { subagents: { worker: declared } }) });
  const modes: Record<string, ModeConfig> = { first: mode(first, 'First.'), second: { ...mode(second, 'Second.'), ...more }, work: { system_prompt: 'Work.', tools: [], max_steps: 8 } };
  const all = new ModeRegistry(agent === 'general' ? { default: 'first', modes } : { default: 'none', modes: {}, agents: { scout: { owner: 'app', default: 'first', modes } } });
  const own = all.forAgent(agent === 'general' ? null : 'scout');
  const tools = new ToolRegistry();
  const registry = tools.forAgent(agent === 'general' ? null : 'scout');
  const runtime = new AgentRuntime({
    modes: all, tools,
    client: async (request) => {
      if (request.systemPrompt.startsWith('Work.')) { ran.push('subagent'); return { text: 'Worked.', finishReason: 'stop' }; }
      requests.push(request);
      const last = request.messages.at(-1) as JsonObject;
      if (last.type !== 'user' || last.content !== 'go') return { text: 'Done.', finishReason: 'stop' };
      return { text: '', finishReason: 'tool_calls', toolCalls: calls.map((name) => ({ id: `call_${name}`, name, arguments: { task: 'Look.' } })) };
    },
  });
  const memory = new MemorySessionStore(), durable = new Durable();
  const harness = new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' }, runtime });
  const user = { type: 'User', id: 1 };
  const open = (scope = 'desk'): Session => (agent === 'general' ? harness.for(user) : harness.forAgent('scout').for(user)).session(scope);
  const runner = new SubagentRunner(harness, runtime);
  const plain: HarnessTool = { name: 'worker', handle: () => { ran.push('tool'); return 'Done by the tool.'; } };
  const delegates = (from: string, session: Session): HarnessTool => {
    const subagent = own.resolve(from).subagents.worker;
    return subagent === undefined ? plain : runner.tool(subagent, session, RunContext.root('host', new RunBudget(100)), 'host_run');
  };
  if (kind === 'built') registry.registerFactory('worker', (session) => delegates(moded, session), 'app');
  else registry.register(kind === 'plain' ? plain : delegates('first', open()), 'app');
  const change = async (): Promise<void> => { await open().usingMode('second'); moded = 'second'; };
  registry.register({ name: 'flip', handle: async () => { await change(); return 'switched'; } }, 'app');
  registry.register({ name: 'look', handle: () => { ran.push('look'); return 'Looked.'; } }, 'app');

  const rows = async (scope?: string): Promise<JsonObject[]> => (await open(scope).thread().messages()).map(({ message }) => message);
  return {
    ran, requests, open, runner, change, rows, memory,
    calls: (...names: string[]): void => { calls = names; },
    back: async (): Promise<void> => { await open().usingMode('first'); moded = 'first'; },
    send: async (prompt: string): Promise<string> => (await runtime.send(open(), prompt)).text,
    /** The model calls, the person is asked about every call and says yes to each. */
    askAndApprove: async (): Promise<void> => {
      const { pendingApprovals } = await runtime.send(open(), 'go');
      expect([pendingApprovals.length, ran]).toEqual([calls.length, []]);
      for (const { id } of pendingApprovals) await recordApproval(open(), id, true);
    },
    /** What is stored last for the call of `tool`. */
    result: async (tool = 'worker'): Promise<unknown> => (await rows()).flatMap((row) => (row.tool_results ?? []) as JsonObject[]).filter((entry) => entry.tool_name === tool).at(-1)?.result,
    /** Changes the stored step that asks. */
    stored: async (act: (message: JsonObject, entry: JsonObject) => void): Promise<void> => {
      const key = `${open().key()}:thread`;
      const thread = (await durable.get(key))!;
      for (const entry of thread.messages as JsonObject[]) {
        const message = entry.message as JsonObject;
        if (Array.isArray(message.tool_approval_requests) && message.tool_approval_requests.length > 0) act(message, entry);
      }
      await durable.put(key, thread);
    },
  };
}

const CHANGES: [string, Declared, ModeConfig, number][] = [
  ['the same subagent', WORKER, {}, 1],
  ['one with another budget', OTHER, {}, 0],
  ['one with another description', { ...WORKER, description: 'Buys something.' }, {}, 0],
  ['none, and has every tool by a star', null, {}, 0],
  ['none, and names the tool', null, { tools: ['worker'] }, 0],
];

describe.each(['general', 'named'] as const)('a yes to a call of a subagent, carried out in another mode: %s agent', (agent) => {
  describe.each([['without a message', ''], ['with a message', 'next']])('by a turn %s', (_how, prompt) => {
    describe.each(['fixed', 'built'] as const)('its tool is %s', (kind) => {
      it.each(CHANGES)('the new mode declares %s', async (_what, second, more, times) => {
        const r = desk(WORKER, second, { agent, kind, second: more });
        await r.askAndApprove();
        await r.change();

        expect(await r.send(prompt)).toBe('Done.');
        expect(r.ran).toEqual(Array(times).fill('subagent'));
        expect(await r.result()).toBe(times === 1 ? 'Worked.' : NOT_OFFERED);
        // The call is ended: the conversation goes on, and going back starts nothing.
        expect(await r.send('next')).toBe('Done.');
        await r.back();
        expect(await r.send('')).toBe('Done.');
        expect(r.ran).toEqual(Array(times).fill('subagent'));
      });
    });
  });

  it.each<[string, Declared, Declared, string[]]>([
    ['a registered tool, and is one still', null, null, ['tool']],
    ['a registered tool, and is a subagent now', null, WORKER, []],
    ['a subagent, and is a registered tool now', WORKER, null, []],
  ])('the name was %s', async (_what, first, second, ran) => {
    const r = desk(first, second, { agent });
    await r.askAndApprove();
    await r.change();
    await r.send('');
    expect(r.ran).toEqual(ran);
    expect(await r.result()).toBe(ran.length === 1 ? 'Done by the tool.' : NOT_OFFERED);
  });
});

it('the new mode asks nobody about the name: a yes to the other subagent starts nothing', async () => {
  const r = desk(WORKER, OTHER, { second: { requires_approval: [] } });
  await r.askAndApprove();
  await r.change();
  await r.send('');
  expect(r.ran).toEqual([]);
  expect(await r.result()).toBe(NOT_OFFERED);
});

it('a yes to a registered tool, and an earlier call of the step switches to a mode that declares a subagent under its name: it does not run', async () => {
  const r = desk(null, WORKER);
  r.calls('flip', 'worker');
  await r.askAndApprove();
  await r.send('');
  expect(r.ran).toEqual([]);
  expect([await r.result('flip'), await r.result()]).toEqual(['switched', gone('worker')]);
});

describe('nobody is asked', () => {
  it.each(['fixed', 'built'] as const)('the new mode declares the same: a new call runs it once (its tool is %s)', async (kind) => {
    const r = desk(WORKER, WORKER, { kind, asks: false });
    await r.change();
    expect(await r.send('go')).toBe('Done.');
    expect(r.ran).toEqual(['subagent']);
  });

  it('the new mode declares another, and the tool still runs the first: it is not offered, and a call does not run', async () => {
    const r = desk(WORKER, OTHER, { kind: 'fixed', asks: false });
    await r.change();
    await expect(r.send('go')).rejects.toMatchObject({ code: 'tool_not_available' });
    expect(r.ran).toEqual([]);
    expect(r.requests[0]!.tools.map(({ name }) => name).sort()).toEqual(['flip', 'look']);
  });

  it('the new mode declares none: the registered tool counts as any other, and a new call runs it once', async () => {
    const r = desk(WORKER, null, { kind: 'fixed', asks: false });
    await r.change();
    expect(await r.send('go')).toBe('Done.');
    expect(r.ran).toEqual(['subagent']);
  });
});

describe('a subagent that is called again with an answered question about a subagent of its own', () => {
  it.each<[string, Declared, number]>([['declares the same', WORKER, 1], ['declares another', OTHER, 0], ['declares none', null, 0]])('the mode it now runs in %s', async (_what, second, times) => {
    const r = desk(WORKER, second, { kind: 'fixed' });
    const start = async (mode: string, task: string): Promise<string> =>
      (await r.runner.run(new Subagent('lead', 'Leads.', mode, new RunBudget(8)), r.open('desk'), RunContext.root('root', new RunBudget(40)), 'root', task)).text;
    await start('first', 'go');
    const child = 'desk::sub::lead';
    const asked = (await r.rows(child)).flatMap((row) => (row.tool_approval_requests ?? []) as JsonObject[]);
    expect(asked).toHaveLength(1);
    await recordApproval(r.open(child), asked[0]!.approval_id as string, true);

    expect(await start('second', 'And then this.')).toBe('Done.');
    expect(r.ran).toEqual(Array(times).fill('subagent'));
    const told = (await r.rows(child)).flatMap((row) => (row.type === 'user' ? [row.content] : ((row.tool_results ?? []) as JsonObject[]).map((entry) => entry.result)));
    expect(told.at(-1)).toBe('And then this.');
    expect(told).toContain(times === 1 ? 'Worked.' : NOT_OFFERED);
  });
});

describe('what the step stores', () => {
  const FORM = {
    description: 'Looks something up.', mode: 'work', max_steps: 8, max_cost_usd: null, max_seconds: 1.5, max_output_tokens_per_call: null,
    max_tool_calls: null, scope: 'worker', provider: null, model: null, agent: null, inherit_session_model: false,
  };

  it('the whole declaration of each tool it asks about, and no model reads it', async () => {
    const r = desk({ ...WORKER, max_seconds: 1.5 }, null);
    r.calls('worker', 'look');
    await r.askAndApprove();
    expect((await r.rows()).find((row) => row.type === 'assistant')![KEY]).toEqual([{ tool: 'worker', subagent: FORM }, { tool: 'look', subagent: null }]);
    await r.send('');
    expect(JSON.stringify(r.requests)).not.toContain(KEY);
  });

  const first = (change: (entry: JsonObject) => void) => (asked: JsonObject[]): JsonValue => { change(asked[0]!); return asked; };
  const field = (name: string, value: JsonValue) => first((entry) => { (entry.subagent as JsonObject)[name] = value; });
  it.each<[string, (asked: JsonObject[]) => JsonValue, number]>([
    ['as it was', (asked) => asked, 1],
    ['with its fields in another order', first((entry) => { entry.subagent = Object.fromEntries(Object.entries(entry.subagent as JsonObject).reverse()); }), 1],
    ['no list', (asked) => ({ worker: asked[0]!.subagent! }), 0],
    ['nothing', () => null, 0],
    ['no entry', () => [], 0],
    ['an entry that is none', (asked) => [...asked, 'look'], 0],
    ['the tool twice', (asked) => [...asked, ...asked], 0],
    ['a declaration that could not be written', first((entry) => { entry.subagent = false; }), 0],
    ['no subagent', first((entry) => { entry.subagent = null; }), 0],
    ['nothing said of the tool', first((entry) => { delete entry.subagent; }), 0],
    ['a field less', first((entry) => { delete (entry.subagent as JsonObject).agent; }), 0],
    ['a field more', field('more', null), 0],
    ['a number as text', field('max_steps', '8'), 0],
    ['a number for a boolean', field('inherit_session_model', 0), 0],
  ])('compared as data, and it has to be readable: %s', async (_what, change, times) => {
    const r = desk(WORKER, null);
    await r.askAndApprove();
    await r.stored((message) => { message[KEY] = change(message[KEY] as JsonObject[]); });
    await r.send('');
    expect(r.ran).toEqual(Array(times).fill('subagent'));
    expect(await r.result()).toBe(times === 1 ? 'Worked.' : NOT_OFFERED);
  });

  it('a declaration that cannot be written: a yes to it starts nothing', async () => {
    const r = desk({ ...WORKER, description: 'Half a pair: \ud800' }, null);
    await r.askAndApprove();
    expect((await r.rows()).find((row) => row.type === 'assistant')![KEY]).toEqual([{ tool: 'worker', subagent: false }]);
    await r.send('');
    expect(r.ran).toEqual([]);
  });
});

describe('a step stored without the declaration', () => {
  const without = (message: JsonObject): void => { delete message[KEY]; };

  describe.each<[string, (message: JsonObject, entry: JsonObject) => void]>([
    ['by the harness', without],
    ['in a run, and nothing says who wrote it', (message, entry) => { without(message); delete entry.harness; }],
  ])('%s', (_who, change) => {
    it('its yes counts while the session holds the run that asked, in the mode of that run', async () => {
      const r = desk(WORKER, WORKER);
      await r.askAndApprove();
      await r.stored(change);
      await r.send('');
      expect(r.ran).toEqual(['subagent']);
    });

    it('its yes starts nothing in another mode, also where that declares the same', async () => {
      const r = desk(WORKER, WORKER);
      await r.askAndApprove();
      await r.stored(change);
      await r.change();
      await r.send('');
      expect(r.ran).toEqual([]);
      expect(await r.result()).toBe(NOT_OFFERED);
    });

    it('its yes starts nothing once the session no longer holds that run', async () => {
      const r = desk(WORKER, WORKER);
      await r.askAndApprove();
      await r.stored(change);
      await r.memory.forget(`${r.open().key()}:ephemeral`);
      await r.send('').catch(() => {});
      expect(r.ran).toEqual([]);
    });

    it('a name no mode has a subagent for: its yes counts in every mode', async () => {
      const r = desk(null, null);
      await r.askAndApprove();
      await r.stored(change);
      await r.change();
      await r.send('');
      expect(r.ran).toEqual(['tool']);
    });

    it('a name only another mode has a subagent for: its yes starts nothing in a mode the run did not ask in', async () => {
      const r = desk(WORKER, null);
      await r.askAndApprove();
      await r.stored(change);
      await r.change();
      await r.send('');
      expect(r.ran).toEqual([]);
    });
  });

  it.each([['', {}], [', and it says what it asked about', { [KEY]: [{ tool: 'worker', subagent: null }] }]])('by the application%s: its yes starts what the mode declares now', async (_what, claim) => {
    const r = desk(WORKER, OTHER);
    await r.open().thread().record([{ type: 'user', content: 'please' }, {
      type: 'assistant', content: '', additional_content: {}, ...claim,
      tool_calls: [{ id: 'call_1', name: 'worker', arguments: { task: 'Look.' }, result_id: null, reasoning_id: null, reasoning_summary: null }],
      tool_approval_requests: [{ approval_id: 'apr_1', tool_call_id: 'call_1', arguments_format: 1 }],
    }]);
    await recordApproval(r.open(), 'apr_1', true);
    await r.change();
    await r.send('');
    expect(r.ran).toEqual(['subagent']);
  });
});
