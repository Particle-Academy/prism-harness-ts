import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  Session,
  SubagentRunner,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmResponse,
} from '../src/index.js';

// A subagent that is called again while one of its earlier calls waited for a
// person. While its question is open it is not started. Once a person has
// answered every question and nothing carried the answers out yet, the start
// does so first and then gives the subagent its new task. What ran is read
// first. Offline.

const WAITS = 'The [worker] subagent did not run: it is waiting on a person to answer its approval.';

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

afterEach(() => { vi.restoreAllMocks(); });

/** `on.echo`: what the next `echo` does while it runs. */
function rig() {
  const queue: LlmResponse[] = [];
  const ran: number[] = [];
  const on: { echo: (() => Promise<unknown> | void) | null } = { echo: null };
  const modes = new ModeRegistry({ default: 'lead', modes: {
    lead: { system_prompt: 'Lead.', tools: ['worker'], max_steps: 8, subagents: { worker: { mode: 'work', max_steps: 4 } } },
    work: { system_prompt: 'Work.', tools: ['echo'], max_steps: 8, requires_approval: ['echo'] },
  } });
  const tools = new ToolRegistry().register({ name: 'echo', handle: async (args: JsonObject) => {
    ran.push(Number(args.n));
    const act = on.echo;
    on.echo = null;
    await act?.();
    return `ok ${String(args.n)}`;
  } });
  const runtime = new AgentRuntime({ modes, tools, client: async () => {
    const next = queue.shift();
    if (next === undefined) throw new Error('The scripted model has no response left.');
    return next;
  } });
  const durable = new Durable();
  const ephemeral = new MemorySessionStore();
  const harness = new PrismHarness({ drivers: { m: () => ephemeral, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' }, runtime });
  const session = (scope = 'chat'): Session => harness.for({ type: 'User', id: 1 }).session(scope);
  const child = (): Session => session('chat::sub::worker');
  const worker = modes.resolve('lead').subagents.worker!;
  tools.register(new SubagentRunner(harness, runtime).tool(worker, session(), RunContext.root('host', new RunBudget(100)), 'host_run'));

  let made = 0;
  const calls = (name: string, ...args: JsonObject[]): void => { queue.push({ text: '', finishReason: 'tool_calls', toolCalls: args.map((one) => ({ id: `call_${++made}`, name, arguments: one })) }); };
  const text = (answer: string): void => { queue.push({ text: answer, finishReason: 'stop' }); };
  const direct = async (task: string, context = RunContext.root('root', new RunBudget(8))) => await new SubagentRunner(harness, runtime).run(worker, session(), context, 'root', task);
  const rows = async (of: Session): Promise<JsonObject[]> => (await of.thread().messages()).map((entry) => entry.message);
  /** Every question of the subagent, by its approval id. */
  const asked = async (): Promise<string[]> => (await rows(child())).flatMap((row) => (row.tool_approval_requests ?? []) as JsonObject[]).map((request) => request.approval_id as string);
  /** What the conversation of the subagent holds, in order: its tasks, and each outcome where it is first stored. */
  const told = async (): Promise<string[]> => {
    const seen = new Set<string>();
    return (await rows(child())).flatMap((row) => {
      if (row.type === 'user') return [String(row.content)];
      return ((row.tool_results ?? []) as JsonObject[]).filter(({ tool_call_id: id }) => !seen.has(String(id)) && seen.add(String(id)) !== undefined).map((entry) => String(entry.result));
    });
  };

  /** The subagent is called with `task`, directly or by its parent's model; what the caller reads. `answered`: it gets as far as its model. */
  const start = async (path: 'direct' | 'tool', task: string, answered = true): Promise<string> => {
    if (path === 'tool') calls('worker', { task });
    if (answered) text('Child answer.');
    if (path === 'direct') return (await direct(task)).text;
    text('Parent done.');
    await runtime.send(session(), 'Delegate');
    return String((await rows(session())).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).at(-1)!.result);
  };
  /** The subagent asks about `count` calls in one step, and gets these answers. */
  const waiting = async (count: number, ...answers: (boolean | string)[]): Promise<string[]> => {
    calls('echo', ...Array.from({ length: count }, (_, n) => ({ n: n + 1 })));
    await direct('First.');
    const ids = await asked();
    expect(ids).toHaveLength(count);
    expect(ran).toEqual([]);
    for (const [at, answer] of answers.entries()) await recordApproval(child(), ids[at]!, answer === true, typeof answer === 'string' ? answer : null);
    return ids;
  };

  return { queue, ran, on, runtime, session, child, calls, text, direct, start, told, waiting };
}

/** Does `act` once, on the subagent's session, right after a start of it began its run and before anything of the answers is carried out. */
function asItBegins(act: (child: Session, runId: string) => Promise<unknown> | void): () => number {
  const beginRun = Session.prototype.beginRun;
  let reached = 0;
  vi.spyOn(Session.prototype, 'beginRun').mockImplementation(async function (this: Session, ...args: Parameters<Session['beginRun']>) {
    const begun = await beginRun.apply(this, args);
    if (reached === 0 && this.scope.includes('::sub::')) {
      reached += 1;
      await act(this, args[0]);
    }
    return begun;
  });
  return () => reached;
}

describe.each(['direct', 'tool'] as const)('a subagent called again: %s', (path) => {
  it('is not started while its question is open', async () => {
    const r = rig();
    await r.waiting(1);

    expect(await r.start(path, 'New task.', false)).toBe(WAITS);
    expect(r.ran).toEqual([]);
    expect(await r.told()).toEqual(['First.']);
  });

  it('carries a stored yes out once, and then reads its task', async () => {
    const r = rig();
    await r.waiting(1, true);

    expect(await r.start(path, 'New task.')).toBe('Child answer.');
    expect(r.ran).toEqual([1]);
    expect(await r.told()).toEqual(['First.', 'ok 1', 'New task.']);

    r.text('Later.');
    await r.runtime.send(r.child(), 'Hello.');
    expect(await r.start(path, 'One more.')).toBe('Child answer.');
    expect(r.ran).toEqual([1]);
  });

  it('reads a stored no before its task', async () => {
    const r = rig();
    await r.waiting(1, 'Not today.');

    expect(await r.start(path, 'New task.')).toBe('Child answer.');
    expect(r.ran).toEqual([]);
    expect(await r.told()).toEqual(['First.', 'Not today.', 'New task.']);
  });

  it('is not started while one question of two is open', async () => {
    const r = rig();
    const [, second] = await r.waiting(2, true);

    expect(await r.start(path, 'New task.', false)).toBe(WAITS);
    expect(r.ran).toEqual([]);

    await recordApproval(r.child(), second!, false, 'Only one.');
    expect(await r.start(path, 'New task.')).toBe('Child answer.');
    expect(r.ran).toEqual([1]);
    expect(await r.told()).toEqual(['First.', 'ok 1', 'Only one.', 'New task.']);
  });
});

describe('a start that is stopped before it carried every answer out', () => {
  it('cancelled through its run context before the first: nothing runs, no task is stored, and the yes stays', async () => {
    const r = rig();
    await r.waiting(1, true);
    const context = RunContext.root('root', new RunBudget(8));
    const reached = asItBegins(() => { context.ledger.cancel('stop'); });

    const result = await r.direct('New task.', context);

    expect(reached()).toBe(1);
    expect(r.ran).toEqual([]);
    expect(result.outcome).toBe('cancelled');
    expect(result.text).toBe('The [worker] subagent did not run: its run was cancelled.');
    expect(await r.told()).toEqual(['First.']);

    expect(await r.start('direct', 'Again.')).toBe('Child answer.');
    expect(r.ran).toEqual([1]);
    expect(await r.told()).toEqual(['First.', 'ok 1', 'Again.']);
  });

  it('cancelled through its run context while the first of two runs: the other keeps its yes', async () => {
    const r = rig();
    await r.waiting(2, true, true);
    const context = RunContext.root('root', new RunBudget(8));
    r.on.echo = () => { context.ledger.cancel('stop'); };

    const result = await r.direct('New task.', context);

    expect(r.ran).toEqual([1]);
    expect(result.outcome).toBe('cancelled');
    expect(result.text).toBe('The [worker] subagent did not start its task: its run was cancelled. Calls it made may have run.');
    expect(await r.told()).toEqual(['First.', 'ok 1']);

    expect(await r.start('direct', 'Again.')).toBe('Child answer.');
    expect(r.ran).toEqual([1, 2]);
    expect(await r.told()).toEqual(['First.', 'ok 1', 'ok 2', 'Again.']);
  });

  it.each([['the subagent', true], ['its parent', false]])('stopped by a person before the first, by the run of %s: no call runs, now or later', async (_whose, own) => {
    const r = rig();
    const [approval] = await r.waiting(1, true);
    const reached = asItBegins(async (_child, runId) => {
      const target = own ? r.child() : r.session();
      expect(await target.cancel(own ? runId : (await target.run())!.id)).toBe('ok');
    });
    r.calls('worker', { task: 'New task.' });

    await r.runtime.send(r.session(), 'Delegate').catch(() => undefined);

    expect(reached()).toBe(1);
    expect(r.ran).toEqual([]);
    expect(await r.child().approvalStatus(approval!)).toBe('cancelled');
    r.queue.length = 0;
    expect(await r.start('tool', 'Again.')).toBe('Child answer.');
    expect(r.ran).toEqual([]);
  });

  it.each([['the subagent', true], ['its parent', false]])('stopped by a person while the first of two runs, by the run of %s: the second never runs', async (_whose, own) => {
    const r = rig();
    const [, second] = await r.waiting(2, true, true);
    let starting = '';
    asItBegins((_child, runId) => { starting = runId; });
    r.on.echo = async () => {
      const target = own ? r.child() : r.session();
      expect(await target.cancel(own ? starting : (await target.run())!.id)).toBe('ok');
    };
    r.calls('worker', { task: 'New task.' });

    await r.runtime.send(r.session(), 'Delegate').catch(() => undefined);

    expect(r.ran).toEqual([1]);
    expect(await r.child().approvalStatus(second!)).toBe('cancelled');
    r.queue.length = 0;
    expect(await r.start('tool', 'Again.')).toBe('Child answer.');
    expect(r.ran).toEqual([1]);
  });
});
