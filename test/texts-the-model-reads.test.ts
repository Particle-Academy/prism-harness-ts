import { mkdtemp, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import {
  agentCompletionTool,
  AgentRuntime,
  FileSessionStore,
  HarnessError,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  StoreTaskSource,
  SubagentRunner,
  ToolAuthorizer,
  ToolRegistry,
  recordApproval,
  type AgentTaskSource,
  type HarnessEvent,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type RunStep,
} from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';

// The model reads what became of a call, never the app's own words, an outside
// error's message or a session key. Judged at the requests the client receives
// and at the parent's stored rows; the app's side at its events. Offline.

const OWN_WORDS = 'db-7.internal refused the connection';
const FAILED = 'The [helper] subagent did not finish: it failed (Error). Calls it made may have run.';
const FAILED_FIRST = 'The [helper] subagent did not run: it failed (Error).';

class Durable extends MemorySessionStore {
  /** Whether a subagent's session cannot be written. */
  refuse = false;
  override durability(): 'durable' { return 'durable'; }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    if (this.refuse && key.includes('::sub::')) throw new Error(OWN_WORDS);
    await super.put(key, payload, ttl);
  }
}

const dirs: string[] = [];
afterEach(async () => { for (const dir of dirs.splice(0)) await rm(dir, { recursive: true, force: true }); });

/** A parent whose model calls the subagent once a turn; `child` gives the subagent's replies in order. */
function rig(child: (() => LlmResponse)[], gated = false) {
  const store = new Durable();
  const harness = new PrismHarness({ drivers: { m: () => store, d: () => store }, stores: { ephemeral: 'm', durable: 'd' } });
  const session = harness.for({ type: 'User', id: 1 }).session('texts');
  const requests: LlmRequest[] = [];
  const events: HarnessEvent[] = [];
  const bus = new HarnessEvents();
  bus.listen((event) => { events.push(event); });
  let asked = 0;
  let ran = 0;
  const modes = new ModeRegistry({ default: 'parent', modes: {
    parent: { system_prompt: 'P', tools: ['helper'], max_steps: 6, subagents: { helper: { mode: 'child', max_steps: 4 } } },
    child: { system_prompt: 'C', tools: ['work'], max_steps: 4, requires_approval: gated ? ['work'] : [] },
  } });
  const tools = new ToolRegistry().register({ name: 'work', handle: () => { ran += 1; return 'WORKED'; } });
  const agent = new AgentRuntime({
    events: bus, modes, tools,
    client: async (request) => {
      if (request.systemPrompt === 'C') return child[asked++]!();
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return (request.messages as JsonObject[]).at(-1)?.type === 'user'
        ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `p${requests.length}`, name: 'helper', arguments: { task: 'x' } }] }
        : { text: 'done', finishReason: 'stop' };
    },
  });
  const context = RunContext.root('root', new RunBudget(20));
  const runner = new SubagentRunner(harness, agent);
  const helper = modes.resolve('parent').subagents.helper!;
  tools.register(runner.tool(helper, session, context, 'root'));
  return {
    store, session, requests, context,
    turn: async (prompt = 'go') => await agent.send(session, prompt, undefined, context),
    /** The subagent's own answer, as its tool hands it back. */
    direct: async () => (await runner.run(helper, session, context, 'root', 'x')).toToolResult(),
    /** What the parent's model read of its last call. */
    read: (): unknown => (requests.at(-1)!.messages as JsonObject[]).flatMap((row) => (row.tool_results ?? []) as JsonObject[]).at(-1)?.result,
    /** Everything the parent's model was sent, and everything stored for the parent. */
    parentHolds: async (): Promise<string> => JSON.stringify([requests, await session.thread().messages()]),
    failures: (): string[] => events.flatMap((event) => (event.type === 'run.failed' ? [event.failure] : [])),
    childSession: () => harness.for({ type: 'User', id: 1 }).session(helper.scopeUnder('texts')),
    ran: (): number => ran,
  };
}
const work = (): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'w1', name: 'work', arguments: {} }] });
const down = (): LlmResponse => { throw new Error(OWN_WORDS); };

describe('a subagent that failed', () => {
  for (const [name, child, text, ran] of [
    ['before it made a call', [down], FAILED_FIRST, 0],
    ['after a call it made', [work, down], FAILED, 1],
  ] as const) {
    it(`${name}: the parent's model reads only that, and the app reads the class of the error on its event`, async () => {
      const r = rig([...child]);
      expect((await r.turn()).finishReason).toBe('stop');
      expect([r.read(), r.ran()]).toEqual([text, ran]);
      expect(await r.parentHolds()).not.toContain(OWN_WORDS);
      expect(r.failures()).toEqual(['The run failed (Error).']);
    });
  }

  it('after it started an approved call of an earlier turn: that call counts', async () => {
    const r = rig([work, down], true);
    await r.turn();
    const [request] = (await r.childSession().thread().messages()).flatMap(({ message }) => (message.tool_approval_requests ?? []) as JsonObject[]);
    await recordApproval(r.childSession(), request!.approval_id as string, true);
    await r.turn('again');
    expect([r.read(), r.ran()]).toEqual([FAILED, 1]);
  });

  it('while it was set up in the app\'s store: the parent\'s model reads that it made no call, and the app reads the class of the error on one event', async () => {
    const r = rig([]);
    r.store.refuse = true;
    expect((await r.turn()).finishReason).toBe('stop');
    expect(r.read()).toBe(FAILED_FIRST);
    expect(await r.parentHolds()).not.toContain(OWN_WORDS);
    expect(r.failures()).toEqual(['The run failed (Error).']);
  });

  it('control: one that answered: the parent\'s model reads its answer', async () => {
    const r = rig([work, () => ({ text: 'ANSWER', finishReason: 'stop' })]);
    await r.turn();
    expect([r.read(), r.ran(), r.failures()]).toEqual(['ANSWER', 1, []]);
  });
});

describe('the app\'s reason for a cancel', () => {
  it('before the subagent began: the text says that the run was cancelled, and the app keeps its reason', async () => {
    const r = rig([]);
    r.context.ledger.cancel(OWN_WORDS);
    expect(await r.direct()).toBe('The [helper] subagent did not run: its run was cancelled.');
    expect(r.context.ledger.cancelReason).toBe(OWN_WORDS);
  });

  for (const [name, reasons] of [['once', [OWN_WORDS]], ['twice, with two reasons', [OWN_WORDS, `${OWN_WORDS} again`]]] as const) {
    it(`while the subagent worked, ${name}: its partial answer comes with the same words`, async () => {
      const r = rig([() => { for (const reason of reasons) r.context.ledger.cancel(reason); return { ...work(), text: 'PART' }; }]);
      expect(await r.direct()).toBe('The [helper] subagent stopped early: its run was cancelled. Partial answer: PART');
    });
  }

  it('a lease that cannot be extended in a cancelled run says the same', async () => {
    const tasks = new StoreTaskSource(new Durable(), 'k');
    await tasks.add('do it');
    const task = (await tasks.claim('w-1', 600))!;
    const context = RunContext.root('root', new RunBudget(8));
    context.ledger.cancel(OWN_WORDS);
    const error = await tasks.extendLease(task, 'w-1', 30, context.ledger, context.budget).then(() => null, (thrown: unknown) => thrown as Error);
    expect(error).toMatchObject({ code: 'run_not_permitted' });
    expect(error!.message).toContain('cannot be extended: its run was cancelled. ');
    expect(error!.message).not.toContain(OWN_WORDS);
  });

  it('control: a stop of our own is told as what it is', async () => {
    const r = rig([]);
    r.context.ledger.recordSteps(20);
    expect(await r.direct()).toBe('The [helper] subagent did not run: its run has no steps left.');
  });
});

/** A run whose model closes its task once; `change` replaces what the source of that task does. */
async function closing(change: (tasks: StoreTaskSource) => Partial<AgentTaskSource>, onSourceError?: (error: unknown) => unknown) {
  const tasks = new StoreTaskSource(new Durable(), 'k');
  await tasks.add('do it');
  const task = (await tasks.claim('w-1', 600))!;
  const source = { find: async (id: string) => await tasks.find(id), release: async (...of: Parameters<AgentTaskSource['release']>) => { await tasks.release(...of); }, ...change(tasks) } as AgentTaskSource;
  const authorizer = new ToolAuthorizer({ enabled: true, call: () => true });
  const requests: LlmRequest[] = [];
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('closing');
  const agent = new AgentRuntime({
    authorizer,
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S', tools: ['complete_task'], max_steps: 4 } } }),
    tools: new ToolRegistry().registerFactory('complete_task', agentCompletionTool({ source, task, worker: 'w-1', authorizer, ...(onSourceError === undefined ? {} : { onSourceError }) })),
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length === 1 ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'complete_task', arguments: { outcome: 'done' } }] } : { text: 'done', finishReason: 'stop' };
    },
  });
  const steps: RunStep[] = [];
  for await (const one of agent.streamSteps(session, 'go')) steps.push(one);
  const told = steps.find((one) => one.type === 'tool_result');
  return {
    task,
    read: (requests[1]?.messages as JsonObject[] | undefined)?.flatMap((row) => (row.tool_results ?? []) as JsonObject[]).at(-1)?.result,
    step: told?.type === 'tool_result' ? { ok: told.ok, refused: told.refused, code: told.ok ? null : told.error.code } : null,
    parentHolds: JSON.stringify([requests, await session.thread().messages(), steps]),
    state: (await tasks.find(task.id()))?.state(),
  };
}

describe('an error of the app\'s task source', () => {
  const NOT_READ = 'The task could not be read. No outcome was recorded.';
  const NOT_CERTAIN = 'The outcome could not be stored for certain. Check the task before you report it again.';
  const FAILED_STEP = { ok: false, refused: false, code: 'tool_failed' };
  const problem = new Error(OWN_WORDS);
  const unread = (): Partial<AgentTaskSource> => ({ find: async () => { throw problem; } });

  it.each<[string, (tasks: StoreTaskSource) => Partial<AgentTaskSource>, string, string]>([
    ['while the task is read', unread, NOT_READ, 'claimed'],
    ['while the state of the task is read', () => ({ find: async () => ({ id: () => 'x', instruction: () => 'x', state: () => { throw problem; } }) }), NOT_READ, 'claimed'],
    ['after the outcome was stored', (tasks) => ({ release: async (...of) => { await tasks.release(...of); throw problem; } }), NOT_CERTAIN, 'done'],
  ])('%s: the model reads only our sentence, the step failed, and the app gets the error itself', async (_when, change, text, state) => {
    const given: unknown[] = [];
    const r = await closing(change, (error) => { given.push(error); });
    expect(r).toMatchObject({ read: text, step: FAILED_STEP, state });
    expect(r.parentHolds).not.toContain(OWN_WORDS);
    expect(given.map((error) => error === problem)).toEqual([true]);
  });

  it.each<[string, ((error: unknown) => unknown) | undefined]>([
    ['there is no callback', undefined],
    ['the callback throws', () => { throw new Error(`${OWN_WORDS} again`); }],
    ['the promise of the callback is rejected', async () => { throw new Error(`${OWN_WORDS} again`); }],
  ])('%s: the run goes on, and the model reads the same', async (_what, callback) => {
    const r = await closing(unread, callback);
    expect(r).toMatchObject({ read: NOT_READ, step: FAILED_STEP });
    expect(r.parentHolds).not.toContain(OWN_WORDS);
  });

  it.each<[string, (id: string) => HarnessError]>([
    ['the words of the app', () => new HarnessError('task_lease_not_held', `${OWN_WORDS}, w-2 is holding it`)],
    ['the words of our own source', (id) => HarnessError.taskLeaseNotHeld(id, 'w-1', 'another worker is holding it')],
  ])('a refused lease, in %s: the model reads that this agent is not holding the task', async (_words, refusal) => {
    const r = await closing(() => ({ release: async (task) => { throw refusal(task.id()); } }));
    expect(r.read).toBe(`The tool failed: The worker [w-1] is not holding the task [${r.task.id()}]: this agent is not holding it. Claim it again rather than acting on it.`);
    expect(r.step).toEqual({ ok: false, refused: true, code: 'tool_call_refused' });
    expect(r.parentHolds).not.toContain(OWN_WORDS);
  });

  it('a task that ended, in the words of the app: the model reads only our sentence', async () => {
    const r = await closing(() => ({ release: async () => { throw new HarnessError('task_already_terminal', OWN_WORDS); } }));
    expect(r).toMatchObject({ read: NOT_CERTAIN, step: FAILED_STEP });
    expect(r.parentHolds).not.toContain(OWN_WORDS);
  });

  it('control: an outcome that was stored is told as before, and no error is given', async () => {
    const given: unknown[] = [];
    const r = await closing(() => ({}), (error) => { given.push(error); });
    expect(JSON.parse(String(r.read))).toEqual({ id: r.task.id(), state: 'done' });
    expect([r.state, given]).toEqual(['done', []]);
  });
});

describe('a result the app stores after a later message replaced its call', () => {
  it('and after the harness stored that: the model reads the result of the app', async () => {
    const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('replaced');
    const requests: LlmRequest[] = [];
    const agent = new AgentRuntime({
      modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S', tools: ['work'], max_steps: 4, requires_approval: ['work'] } } }),
      tools: new ToolRegistry().register({ name: 'work', handle: () => 'WORKED' }),
      client: async (request) => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return { text: 'done', finishReason: 'stop' }; },
    });
    const read = (): unknown[] => (requests.at(-1)!.messages as JsonObject[]).flatMap((row) => (row.tool_results ?? []) as JsonObject[]).map((entry) => entry.result);
    await session.thread().record([{ type: 'user', content: 'go' }, {
      type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['work'],
      tool_calls: [{ id: 'w1', name: 'work', arguments: {}, result_id: null, reasoning_id: null, reasoning_summary: null }],
      tool_approval_requests: [{ approval_id: 'a1', tool_call_id: 'w1', arguments_format: 1 }],
    }], null, HARNESS_RECORDING);
    await session.thread().record([{ type: 'user', content: 'Never mind.' }]);
    await agent.send(session, '');
    expect(read()).toEqual(['Tool call was not run because a later step replaced it']);
    await session.thread().record([{ type: 'tool_result', tool_approval_responses: [], tool_results: [{ tool_call_id: 'w1', tool_name: 'work', args: {}, result: 'FROM THE APP', tool_call_result_id: null, artifacts: [] }] }]);
    await agent.send(session, '');
    expect(read()).toEqual(['FROM THE APP']);
  });
});

describe('an error of our stores names no session', () => {
  const KEY = 'User:41:a-scope';
  const messageOf = async (body: Promise<unknown>): Promise<string> => await body.then(() => 'no error', (error: unknown) => (error as Error).message);

  it('a lock that is held', async () => {
    const store = new MemorySessionStore();
    const message = await store.withLock(KEY, async () => await messageOf(store.withLock(KEY, () => null, 10, 0.02)));
    expect(message).toBe('Could not acquire the session lock within 0.02s. Another worker is holding it, so nothing was done under the lock.');
  });

  for (const [name, kind, content, text] of [
    ['a stored value that is not JSON', '.json', '{', 'the stored payload is not valid JSON'],
    ['a stored value that is not an object', '.json', '[]', 'the stored payload is not an object'],
    ['a line of the log that is not JSON', '.jsonl', '{\n{}\n', 'line 1 of the thread log is not valid JSON'],
    ['a line of the log that is not an object', '.jsonl', '[]\n{}\n', 'line 1 of the thread log is not an object'],
  ] as const) {
    it(name, async () => {
      const dir = await mkdtemp(join(tmpdir(), 'texts-'));
      dirs.push(dir);
      const store = new FileSessionStore(dir);
      if (kind === '.json') await store.put(KEY, { a: 1 });
      else await store.appendLog(KEY, [{ a: 1 }]);
      const [file] = (await readdir(dir)).filter((entry) => entry.endsWith(kind));
      await writeFile(join(dir, file!), content);
      const message = await messageOf(kind === '.json' ? store.get(KEY) : store.readLog(KEY));
      expect(message).toBe(`Could not rebuild stored content: ${text}.`);
    });
  }
});
