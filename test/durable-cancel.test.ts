import { randomBytes, randomUUID } from 'node:crypto';
import { mkdtemp, readdir, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  FileSessionStore,
  HarnessError,
  HarnessEvents,
  ModeRegistry,
  Plans,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolRegistry,
  pendingTool,
  recordApproval,
  recordDecisions,
  type HarnessEvent,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type RunStep,
  type Session,
} from '../src/index.js';
import { RunTrees } from '../src/run-trees.js';
import { pendingApprovalIds, unresolvedApprovalIds } from '../src/thread-rows.js';

// G-285: a durable, cross-process cancel (the TS port of the PHP reference's
// tests/DurableCancelTest.php). Every test drives the public API
// (runtime.send / streamSteps / sendStructured, the decision paths and
// session.plan().advance()) with a scripted model client; fetch is refused
// before the first test. The run executes in the "worker" process; the cancel
// comes from a "web" process: a SEPARATE harness and runtime, built on its own
// FileSessionStore instances over the same temp directory, as a web request
// stopping a queued run would be. Nothing in memory is shared between them.

beforeEach(() => {
  vi.stubGlobal('fetch', () => { throw new Error('A test tried to use the network.'); });
});

const directories: string[] = [];

afterEach(async () => {
  vi.unstubAllGlobals();
  for (const directory of directories.splice(0)) await rm(directory, { recursive: true, force: true }).catch(() => undefined);
});

const REFUSAL = 'Not run: the run was cancelled.';
const WATCHED = new Set(['run.cancel_requested', 'run.cancelled', 'run.finished', 'run.failed', 'run.pending_tool_settled']);

type Call = [string, JsonObject];
type Path = 'send' | 'streamSteps' | 'sendStructured';

interface RigOptions {
  /** The modes, when not the default chat mode. */
  modes?: Record<string, ModeConfig>;
  requiresApproval?: string[];
  plans?: boolean;
}

/** The chat mode delegating `run_op` to an op runner, as the reference's subagent tests configure it. */
function delegating(chat: Partial<ModeConfig>, opRunner: Partial<ModeConfig>, deep?: Partial<ModeConfig>): Record<string, ModeConfig> {
  return {
    chat: { system_prompt: 'You delegate.', max_steps: 6, subagents: { run_op: { mode: 'op_runner', max_steps: 3 } }, ...chat } as ModeConfig,
    op_runner: { system_prompt: 'You run one Op.', max_steps: 4, ...opRunner } as ModeConfig,
    ...(deep === undefined ? {} : { deep_runner: { system_prompt: 'You dig.', tools: ['search'], max_steps: 4, ...deep } as ModeConfig }),
  };
}

class Rig {
  readonly queue: LlmResponse[] = [];
  readonly requests: LlmRequest[] = [];
  events: HarnessEvent[] = [];
  readonly ran = { search: 0, weather: 0 };
  readonly during: { search?: () => Promise<void> } = {};
  /** The capabilities `write_report` handed out, in order. */
  readonly capabilities: string[] = [];
  /** `write_report`'s deadline, in seconds. */
  reportDeadline = 900;
  /** Seconds added to the clock pending tools read. */
  skew = 0;
  /**
   * Called (once, until it returns true) when a store of this rig reads a
   * session's durable cancel flag, before the read: the moment a run checks
   * for a cancel. Nothing else of the harness is changed.
   */
  onCancelRead: (() => Promise<boolean>) | null = null;
  onRequest: ((request: number) => Promise<void>) | null = null;
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;
  readonly modes: ModeRegistry;
  /** The worker runtime's event bus. */
  readonly bus: HarnessEvents;
  #call = 0;

  private constructor(readonly directory: string, readonly options: RigOptions) {
    this.modes = Rig.modes(options);
    const tools = Rig.tools(this);
    const events = this.#listener();
    this.bus = events;
    this.runtime = new AgentRuntime({
      modes: this.modes,
      tools,
      events,
      now: () => Date.now() / 1000 + this.skew,
      client: async (request) => {
        this.requests.push(request);
        await this.onRequest?.(this.requests.length);
        const next = this.queue.shift();
        if (next === undefined) throw new Error('The scripted model has no response left.');

        return next;
      },
    });
    const plans = options.plans === true ? new Plans({ modes: this.modes, config: { enabled: true }, events }) : undefined;
    this.harness = this.#harness(this.runtime, plans);
    // The host wires each subagent tool with a context of its own; called by
    // a turn, the child runs in that turn's tree.
    const runOp = this.modes.resolve('chat').subagents.run_op;
    if (runOp !== undefined) {
      tools.registerFactory('run_op', (session) => new SubagentRunner(this.harness, this.runtime)
        .tool(runOp, session, RunContext.root('host', new RunBudget(100)), 'host_run'));
    }
    const dig = options.modes?.op_runner === undefined ? undefined : this.modes.resolve('op_runner').subagents.dig;
    if (dig !== undefined) {
      tools.registerFactory('dig', (session) => new SubagentRunner(this.harness, this.runtime)
        .tool(dig, session, RunContext.root('dig', new RunBudget(100)), 'dig_run'));
    }
  }

  static async make(options: RigOptions = {}): Promise<Rig> {
    const directory = await mkdtemp(join(tmpdir(), 'prism-harness-g285-'));
    directories.push(directory);

    return new Rig(directory, options);
  }

  static modes(options: RigOptions): ModeRegistry {
    return new ModeRegistry({
      default: 'chat',
      modes: options.modes ?? {
        chat: {
          system_prompt: 'You help.', tools: ['search', 'weather', 'mimic'], max_steps: 6,
          requires_approval: options.requiresApproval ?? [], ...(options.plans === true ? { plans: true } : {}),
        } as ModeConfig,
      },
    });
  }

  static tools(rig: Rig | null): ToolRegistry {
    return new ToolRegistry()
      .register({
        name: 'search',
        handle: async () => {
          if (rig === null) throw new Error('The web process never runs a tool.');
          rig.ran.search += 1;
          await rig.during.search?.();

          return 'Found it';
        },
      })
      .register({
        name: 'weather',
        handle: () => {
          if (rig === null) throw new Error('The web process never runs a tool.');
          rig.ran.weather += 1;

          return 'Sunny';
        },
      })
      // A tool whose own result says exactly what the harness's cancel refusal says.
      .register({ name: 'mimic', handle: () => REFUSAL })
      // A tool that outlasts its turn: it hands out a capability and goes pending.
      .register({
        name: 'write_report',
        handle: () => {
          if (rig === null) throw new Error('The web process never runs a tool.');

          return pendingTool({ start: (capability: string) => { rig.capabilities.push(capability); }, deadlineSeconds: rig.reportDeadline });
        },
      });
  }

  #listener(): HarnessEvents {
    const events = new HarnessEvents();
    events.listen((event) => { if (WATCHED.has(event.type)) this.events.push(event); });

    return events;
  }

  /** Each call builds NEW store instances over the shared directory. */
  #harness(runtime: AgentRuntime | undefined, plans?: Plans): PrismHarness {
    const directory = this.directory;

    return new PrismHarness({
      drivers: {
        eph: () => new FileSessionStore(join(directory, 'ephemeral')),
        dur: () => new CancelReadStore(join(directory, 'durable'), this),
      },
      stores: { ephemeral: 'eph', durable: 'dur' },
      ...(runtime === undefined ? {} : { runtime }),
      ...(plans === undefined ? {} : { plans }),
    });
  }

  /** The queue worker's session: the one that runs. */
  worker(name = 'Ada', scope = 'chat'): Session {
    return this.harness.for({ type: 'User', id: name }).session(scope);
  }

  /** Another process's session for the same address: its own harness, runtime and store instances. */
  web(name = 'Ada', runtime = true, scope = 'chat'): Session {
    const own = runtime ? new AgentRuntime({
      modes: Rig.modes(this.options),
      tools: Rig.tools(null),
      events: this.#listener(),
      now: () => Date.now() / 1000 + this.skew,
      client: async () => { throw new Error('The web process never calls a model.'); },
    }) : undefined;

    return this.#harness(own).for({ type: 'User', id: name }).session(scope);
  }

  /** The run id as another process reads it: from the store, never from the worker's memory. */
  async runId(name = 'Ada', scope = 'chat'): Promise<string> {
    const id = (await this.web(name, true, scope).run())?.id;
    expect(typeof id).toBe('string');

    return id!;
  }

  calls(calls: Call[]): void {
    this.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: calls.map(([name, args]) => ({ id: `call_g285_${++this.#call}`, name, arguments: args })) });
  }

  text(text: string): void {
    this.queue.push({ text, finishReason: 'stop', structured: { answer: text } });
  }

  /** Run the worker's turn on a path, returning the error it ended with (or null). */
  async turn(path: Path, prompt = 'go', name = 'Ada'): Promise<unknown> {
    try {
      if (path === 'send') await this.runtime.send(this.worker(name), prompt);
      else if (path === 'sendStructured') await this.runtime.sendStructured(this.worker(name), prompt, { type: 'object' });
      else await drain(this.runtime.streamSteps(this.worker(name), prompt));
    } catch (error) {
      return error;
    }

    return null;
  }

  async threadText(name = 'Ada', scope = 'chat'): Promise<string> {
    return JSON.stringify((await this.web(name, true, scope).thread().messages()).map((entry) => entry.message));
  }

  /** The tool results the thread holds, by call id. */
  async outputs(): Promise<Record<string, string>> {
    const rows = (await this.web().thread().messages()).map((entry) => entry.message);

    return Object.fromEntries(rows.filter((row) => row.type === 'tool_result')
      .flatMap((row) => (row.tool_results as JsonObject[]).map((entry) => [entry.tool_call_id as string, entry.result as string])));
  }

  /** Rewrite the stored run slot of Ada's chat session, as another build would have left it. */
  async rewriteRun(change: (run: JsonObject) => JsonObject): Promise<void> {
    const store = new FileSessionStore(join(this.directory, 'ephemeral'));
    const key = `${this.web().key()}:ephemeral`;
    const state = (await store.get(key))!;
    await store.put(key, { ...state, run: change(state.run as JsonObject) });
  }

  /** Every key G-285 could write for Ada's chat session, as stored. */
  async snapshot(): Promise<string> {
    const key = this.web().key();
    const ephemeral = new FileSessionStore(join(this.directory, 'ephemeral'));
    const durable = new FileSessionStore(join(this.directory, 'durable'));

    return JSON.stringify([await ephemeral.get(`${key}:ephemeral`), await durable.get(`${key}:cancel`), await durable.get(`${key}:run-trees`),
      (await this.web().thread().messages()).length]);
  }

  /** The approval ids `session` is waiting on, as the harness reads them. */
  async pending(session: Session): Promise<string[]> {
    return pendingApprovalIds(await session.thread().readerRows());
  }

  names(): string[] {
    return this.events.map((event) => event.type);
  }
}

/** A file store that lets the rig act at the moment a run reads its cancel flag. */
class CancelReadStore extends FileSessionStore {
  constructor(directory: string, private readonly rig: Rig) { super(directory); }

  override async get(key: string): Promise<JsonObject | null> {
    const hook = this.rig.onCancelRead;
    if (hook !== null && key.endsWith(':cancel')) {
      this.rig.onCancelRead = null;
      if (!(await hook())) this.rig.onCancelRead = hook;
    }

    return super.get(key);
  }
}

/** Every stored file of the rig's two stores, by path, as bytes (lock files aside). */
async function storedBytes(directory: string): Promise<Record<string, string>> {
  const out: Record<string, string> = {};
  for (const part of ['ephemeral', 'durable']) {
    const root = join(directory, part);
    const entries = await readdir(root, { recursive: true, withFileTypes: true }).catch(() => []);
    for (const entry of entries) {
      if (!entry.isFile() || /lock/i.test(entry.name)) continue;
      const path = join(entry.parentPath, entry.name);
      out[path.slice(directory.length)] = (await readFile(path)).toString('base64');
    }
  }

  return out;
}

async function drain(stream: AsyncGenerator<RunStep, unknown, undefined>): Promise<RunStep[]> {
  const out: RunStep[] = [];
  for (;;) {
    const next = await stream.next();
    if (next.done === true) return out;
    out.push(next.value);
  }
}

/** Red by assertion on a build without G-285, rather than by a missing method. */
async function cancel(session: Session, runId: string): Promise<string> {
  const candidate = session as unknown as { cancel?: (runId: string) => Promise<string> };
  expect(typeof candidate.cancel, 'Session.cancel() is G-285').toBe('function');

  return candidate.cancel!.call(session, runId);
}

async function approvalStatus(session: Session, approvalId: string): Promise<string> {
  const candidate = session as unknown as { approvalStatus?: (approvalId: string) => Promise<string> };
  expect(typeof candidate.approvalStatus, 'Session.approvalStatus() is G-285').toBe('function');

  return candidate.approvalStatus!.call(session, approvalId);
}

async function cancelRequestedFor(session: Session, runId: string): Promise<boolean> {
  const candidate = session as unknown as { cancelRequestedFor?: (runId: string) => Promise<boolean> };
  expect(typeof candidate.cancelRequestedFor, 'Session.cancelRequestedFor() is G-285').toBe('function');

  return candidate.cancelRequestedFor!.call(session, runId);
}

async function treeCancelled(session: Session, tree: { session: string; run: string } | null): Promise<boolean> {
  const trees = RunTrees as unknown as { treeCancelled?: (session: Session, tree: { session: string; run: string } | null) => Promise<boolean> };
  expect(typeof trees.treeCancelled, 'RunTrees.treeCancelled() is G-285').toBe('function');

  return trees.treeCancelled!(session, tree);
}

function code(error: unknown): string | null {
  return error instanceof HarnessError ? error.code : null;
}

function field(event: HarnessEvent | undefined, name: string): unknown {
  return (event as unknown as Record<string, unknown> | undefined)?.[name];
}

describe('durable cross-process cancel (G-285)', () => {
  it.each<Path>(['send', 'streamSteps', 'sendStructured'])('stops a run from another process at the next tool, and lets the running tool finish (%s)', async (path) => {
    const r = await Rig.make();
    let outcome: string | null = null;
    r.during.search = async () => { outcome = await cancel(r.web(), await r.runId()); };
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    r.text('This step must never be asked for.');

    const failure = await r.turn(path);

    expect(outcome).toBe('ok');
    expect(code(failure)).toBe('run_cancelled');
    // The in-flight call finished; the next call in the same step did not run.
    expect(r.ran).toEqual({ search: 1, weather: 0 });
    // And no next model step was requested.
    expect(r.requests).toHaveLength(1);
    expect((await r.web().run())?.status).toBe('cancelled');
    expect(await r.threadText()).toContain(REFUSAL);
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
    const [requested, cancelled] = r.events;
    const runId = (await r.web().run())!.id;
    expect(field(requested, 'runId')).toBe(field(cancelled, 'runId'));
    expect(field(requested, 'runId')).toBe(runId);
    expect(field(requested, 'rootRunId')).toBe(runId);
    expect(field(cancelled, 'rootRunId')).toBe(runId);
    expect(field(requested, 'parentRunId')).toBeNull();
    expect(field(requested, 'sessionKey')).toBe(r.web().key());
    expect(field(cancelled, 'sessionKey')).toBe(r.web().key());
    expect(field(requested, 'state')).toBe('running');
  });

  it.each<Path>(['send', 'streamSteps', 'sendStructured'])('stops between steps when the cancel lands while the model is thinking (%s)', async (path) => {
    const r = await Rig.make();
    let outcome: string | null = null;
    r.onRequest = async (request) => { if (request === 1) outcome = await cancel(r.web(), await r.runId()); };
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    r.text('This step must never be asked for.');

    const failure = await r.turn(path);

    expect(outcome).toBe('ok');
    expect(code(failure)).toBe('run_cancelled');
    expect(r.ran).toEqual({ search: 0, weather: 0 });
    expect(r.requests).toHaveLength(1);
    expect((await r.web().run())?.status).toBe('cancelled');
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
  });

  it.each<Path>(['send', 'streamSteps'])('ends a run cancelled when the cancel races its last step (%s)', async (path) => {
    const r = await Rig.make();
    let outcome: string | null = null;
    r.onRequest = async (request) => { if (request === 2) outcome = await cancel(r.web(), await r.runId()); };
    r.calls([['search', { query: 'tigers' }]]);
    r.text('All done.');

    const failure = await r.turn(path);

    // The last step had already been asked for, so its answer is kept; but a
    // cancel that returned ok is never followed by a run that reads completed.
    expect(outcome).toBe('ok');
    expect(code(failure)).toBe('run_cancelled');
    expect((await r.web().run())?.status).toBe('cancelled');
    // The STORED record says so, not only the read of it.
    const stored = (await r.web().state()).run as JsonObject;
    expect(stored.status).toBe('cancelled');
    expect(stored.ended_as).toBe('completed');
    expect(await r.threadText()).toContain('All done.');
    expect(r.requests).toHaveLength(2);
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
  });

  it('refuses to cancel another session\'s run, and that run is untouched', async () => {
    const r = await Rig.make();
    // Bob has a run of his own, so an id that is not his reads as what it is.
    r.text('Bob is done.');
    await r.runtime.send(r.worker('Bob'), 'mine');
    r.events = [];
    const outcome: string[] = [];
    r.during.search = async () => {
      outcome.push(await cancel(r.web('Bob'), await r.runId('Ada')));
      // A session with no run at all touches nothing either.
      outcome.push(await cancel(r.web('Cy'), await r.runId('Ada')));
    };
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    r.text('Both done.');

    expect(await r.turn('send')).toBeNull();
    expect(outcome).toEqual(['refused', 'no-turn']);
    expect(r.ran).toEqual({ search: 1, weather: 1 });
    expect((await r.web('Ada').run())?.status).toBe('completed');
    expect((await r.web('Bob').run())?.status).toBe('completed');
    expect(r.names()).toEqual(['run.finished']);
  });

  it('refuses a forged or malformed run id, whatever the session holds', async () => {
    const r = await Rig.make();
    const outcome: string[] = [];
    r.during.search = async () => {
      const real = await r.runId();
      const forged = [
        randomUUID(), '', real.slice(0, 9), `../${real}`, real.toUpperCase(), `${real}\n`, `${real} `, ` ${real}`,
        // The reference's own id format is not this port's: a well-formed id of it was never issued here.
        `run_${randomBytes(12).toString('hex')}`,
        // A codepoint that looks like a hyphen, in place of one.
        real.replace('-', '‐'),
      ];
      for (const id of forged) outcome.push(await cancel(r.web(), id));
    };
    r.calls([['search', { query: 'tigers' }]]);
    r.text('Done.');

    expect(await r.turn('send')).toBeNull();
    expect(outcome).toHaveLength(10);
    expect([...new Set(outcome)]).toEqual(['refused']);
    expect((await r.web().run())?.status).toBe('completed');
    expect(r.names()).toEqual(['run.finished']);
  });

  it('answers no-turn, not-running and unsupported without changing anything', async () => {
    const r = await Rig.make();
    expect(await cancel(r.web(), randomUUID())).toBe('no-turn');
    // The order of decisions: the store first, then the id's format, then the run.
    expect(await cancel(r.web(), `${randomUUID()}\n`)).toBe('refused');
    expect(await cancel(r.web(), '')).toBe('refused');
    expect(await cancel(r.web('Ada', false), '')).toBe('unsupported');

    r.text('First.');
    r.text('Second.');
    await r.runtime.send(r.worker(), 'one');
    const first = await r.runId();
    await r.runtime.send(r.worker(), 'two');
    const second = await r.runId();
    const before = JSON.stringify(await r.web().state());

    expect(await cancel(r.web(), second)).toBe('not-running');
    // An earlier run of this session is its own, and over.
    expect(await cancel(r.web(), first)).toBe('not-running');
    expect(await cancel(r.web('Ada', false), second)).toBe('unsupported');
    expect((await r.web().run())?.status).toBe('completed');
    expect(JSON.stringify(await r.web().state())).toBe(before);
    expect(await cancelRequestedFor(r.web(), first)).toBe(false);
    expect(await cancelRequestedFor(r.web(), second)).toBe(false);
    expect(r.names()).toEqual(['run.finished', 'run.finished']);
  });

  it('cancels twice harmlessly: one request event, one end, and then not-running', async () => {
    const r = await Rig.make();
    const outcome: string[] = [];
    r.during.search = async () => {
      outcome.push(await cancel(r.web(), await r.runId()));
      outcome.push(await cancel(r.web(), await r.runId()));
    };
    r.calls([['search', { query: 'tigers' }]]);
    r.text('Never.');

    expect(code(await r.turn('send'))).toBe('run_cancelled');
    expect(outcome).toEqual(['ok', 'ok']);
    expect(await cancel(r.web(), await r.runId())).toBe('not-running');
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
  });

  it('settles a run parked on an approval as cancelled, and it never resumes', async () => {
    const r = await Rig.make({ requiresApproval: ['weather'] });
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    const pending = (await r.runtime.send(r.worker(), 'go')).pendingApprovals[0]!;
    const runId = await r.runId();
    expect(await approvalStatus(r.web(), pending.id)).toBe('pending');
    r.events = [];

    expect(await cancel(r.web(), runId)).toBe('ok');
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
    expect(field(r.events[0], 'state')).toBe('parked');
    expect(field(r.events[0], 'runId')).toBe(runId);
    expect(field(r.events[1], 'runId')).toBe(runId);
    expect(await approvalStatus(r.web(), pending.id)).toBe('cancelled');
    expect((await r.web().run())?.status).toBe('cancelled');
    expect(await cancel(r.web(), runId)).toBe('not-running');

    const requests = r.requests.length;
    const rows = await r.threadText();
    r.text('A resumed run must never be asked for.');
    const tries: (() => Promise<unknown>)[] = [
      () => recordApproval(r.worker(), pending.id, true),
      () => recordApproval(r.worker(), pending.id, false),
      () => recordDecisions(r.worker(), [{ approvalId: pending.id, approved: true }]),
      () => r.runtime.decide(r.worker(), pending.id, true),
      () => drain(r.runtime.streamDecision(r.worker(), [{ approvalId: pending.id, approved: true }])),
    ];
    for (const attempt of tries) {
      expect(code(await attempt().then(() => null, (error: unknown) => error))).toBe('approval_not_pending');
    }
    expect(code(await r.turn('send', ''))).toBe('run_cancelled');
    expect(code(await r.turn('streamSteps', ''))).toBe('run_cancelled');
    expect(r.requests).toHaveLength(requests);
    // Refused before anything began: no row written, no run started or ended.
    expect(await r.threadText()).toBe(rows);
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
    expect(r.ran).toEqual({ search: 1, weather: 0 });
    expect(await approvalStatus(r.web(), pending.id)).toBe('cancelled');
    expect(await approvalStatus(r.web(), 'apr_never_issued')).toBe('unknown');
  });

  it('ends a run cancelled, not parked, when the cancel lands in the step that asks for approval', async () => {
    const r = await Rig.make({ requiresApproval: ['weather'] });
    let outcome: string | null = null;
    r.during.search = async () => { outcome = await cancel(r.web(), await r.runId()); };
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);

    const failure = await r.turn('send');

    expect(outcome).toBe('ok');
    expect(code(failure)).toBe('run_cancelled');
    expect((await r.web().run())?.status).toBe('cancelled');
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
    const approval = JSON.parse(await r.threadText()).flatMap((row: JsonObject) => (row.tool_approval_requests as JsonObject[] | undefined) ?? [])[0] as JsonObject;
    expect(await approvalStatus(r.web(), approval.approval_id as string)).toBe('cancelled');
    expect(code(await r.turn('send', ''))).toBe('run_cancelled');
    expect(r.ran).toEqual({ search: 1, weather: 0 });
    expect(r.requests).toHaveLength(1);
  });

  it('stops the whole run tree when the root is cancelled during a subagent', async () => {
    const r = await Rig.make({ modes: delegating({ tools: ['run_op'] }, { tools: ['search'] }) });
    let outcome: string | null = null;
    // The person stops the ROOT run, from another process, while the child works.
    r.during.search = async () => { outcome = await cancel(r.web(), await r.runId()); };
    r.calls([['run_op', { task: 'Run the billing Op' }]]);
    r.calls([['search', { query: 'billing' }]]);
    r.text('Never asked for.');

    expect(code(await r.turn('send'))).toBe('run_cancelled');
    expect(outcome).toBe('ok');
    expect(r.ran.search).toBe(1);
    // Parent step, child step; neither took another.
    expect(r.requests).toHaveLength(2);
    expect((await r.web().run())?.status).toBe('cancelled');
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled', 'run.cancelled']);
    // The child ended cancelled too, under its own id, in the root's tree.
    const [, child, root] = r.events;
    expect(field(child, 'runId')).not.toBe(field(root, 'runId'));
    expect(field(child, 'rootRunId')).toBe(field(root, 'runId'));
    expect(field(child, 'parentRunId')).toBe(field(root, 'runId'));
  });

  it('blocks a plan whose step turn was cancelled, and the next advance runs nothing', async () => {
    const r = await Rig.make({ plans: true });
    r.calls([['plan_draft', { goal: 'Plan the trip', steps: [1, 2].map((n) => ({ title: `Step ${n}`, instruction: `Do part ${n}.`, owner: 'agent' })) }]]);
    const pending = (await r.runtime.send(r.worker(), 'Plan the trip')).pendingApprovals[0]!;
    r.text('Plan approved.');
    await recordApproval(r.worker(), pending.id, true);
    await r.runtime.send(r.worker(), '');
    expect((await (await r.worker().plan()).current())?.toJSON().status).toBe('active');

    let outcome: string | null = null;
    const asked = r.requests.length + 1;
    r.onRequest = async (request) => { if (request === asked) outcome = await cancel(r.web(), await r.runId()); };
    r.calls([['plan_complete_step', { summary: 'Booked the flight' }]]);
    r.text('Never asked for.');

    const advanced = await (await r.worker().plan()).advance();
    const plan = (await (await r.worker().plan()).current())?.toJSON() as Record<string, any>;

    expect(outcome).toBe('ok');
    expect(advanced.status).toBe('blocked');
    expect(advanced.reason).toBe('run_cancelled');
    expect(plan.status).toBe('blocked');
    expect(plan.blockedReason).toBe('run_cancelled');
    expect(plan.steps[0].state).toBe('todo');
    expect(r.requests).toHaveLength(asked);

    // Blocked plans do not advance: nothing runs until the host resumes it.
    const again = await (await r.worker().plan()).advance();
    expect(again.ran()).toBe(false);
    expect(again.planStatus).toBe('blocked');
    expect(r.requests).toHaveLength(asked);
  });

  it('keeps the tool calls it guards identical in every other respect', async () => {
    const r = await Rig.make();
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    r.text('Both done.');

    expect(await r.turn('send')).toBeNull();
    expect(r.ran).toEqual({ search: 1, weather: 1 });
    expect(await r.outputs()).toEqual({ call_g285_1: 'Found it', call_g285_2: 'Sunny' });
    expect((await r.web().run())?.status).toBe('completed');
    expect(r.names()).toEqual(['run.finished']);
  });

  // A subagent child parked on an approval when its tree is cancelled is
  // cancelled with the tree: the person stopped the whole tree, so the
  // child's approval can no longer be answered and nothing more of it runs.
  it('cancels a subagent child parked on an approval when its run tree is cancelled', async () => {
    const r = await Rig.make({ modes: delegating({ tools: ['search', 'run_op'] }, { tools: ['weather'], requires_approval: ['weather'] }) });
    let outcome: string | null = null;
    r.during.search = async () => { outcome = await cancel(r.web(), await r.runId()); };
    r.calls([['run_op', { task: 'Run the billing Op' }]]);
    r.calls([['weather', { city: 'Detroit' }]]);
    r.calls([['search', { query: 'billing' }]]);
    r.text('Never asked for.');

    expect(code(await r.turn('send'))).toBe('run_cancelled');
    expect(outcome).toBe('ok');
    const child = r.worker('Ada', 'chat::sub::run_op');
    const pending = await r.pending(child);
    expect(pending).toHaveLength(1);
    expect(await approvalStatus(child, pending[0]!)).toBe('cancelled');
    // The child's own run reads cancelled, from another process too, and
    // says why (R5): the tree's cancel reached a run no process was running.
    const childRunId = (await child.run())?.id;
    expect(typeof childRunId).toBe('string');
    const read = (await r.web('Ada', true, 'chat::sub::run_op').run())!;
    expect(read.id).toBe(childRunId);
    expect(read.status).toBe('cancelled');
    expect(read.failure).toBe('cancelled');

    const requests = r.requests.length;
    const ran = { ...r.ran };
    r.text('A cancelled child must never be asked for.');
    expect(code(await recordApproval(child, pending[0]!, true).then(() => null, (error: unknown) => error))).toBe('approval_not_pending');
    expect(code(await r.runtime.send(child, '').then(() => null, (error: unknown) => error))).toBe('run_cancelled');
    expect(code(await r.runtime.send(child, 'Carry on').then(() => null, (error: unknown) => error))).toBe('run_cancelled');
    expect(r.requests).toHaveLength(requests);
    // No tool of the tree runs again: none at all after the cancel.
    expect(r.ran).toEqual(ran);
    expect(r.ran.weather).toBe(0);
    expect((await r.web('Ada', true, 'chat::sub::run_op').run())?.status).toBe('cancelled');
  });

  // G-502 (open): a run-tree cancel does not yet announce run.cancelled for a
  // member run parked in ANOTHER session that nothing touches afterwards. Its
  // status reads cancelled (above); the event is the gap. Kept here, skipped,
  // so the gap stays visible until G-502 lands and this is unskipped.
  it.skip('G-502: a run-tree cancel does not yet emit run.cancelled for member runs in other sessions that nothing touches; their status reads cancelled', async () => {
    const r = await Rig.make({ modes: delegating({ tools: ['search', 'run_op'] }, { tools: ['weather'], requires_approval: ['weather'] }) });
    r.during.search = async () => { await cancel(r.web(), await r.runId()); };
    r.calls([['run_op', { task: 'Run the billing Op' }]]);
    r.calls([['weather', { city: 'Detroit' }]]);
    r.calls([['search', { query: 'billing' }]]);
    r.text('Never asked for.');
    await r.turn('send');

    const childRunId = (await r.web('Ada', true, 'chat::sub::run_op').run())?.id;
    const cancelled = r.events.filter((event) => event.type === 'run.cancelled' && field(event, 'runId') === childRunId);
    expect(cancelled).toHaveLength(1);
  });

  // A plan step held on an approval whose run a person then cancels is
  // blocked with run_cancelled, the step back at todo, instead of waiting on
  // an approval nobody can answer; resume() starts it again.
  it('blocks a plan whose step is held on an approval of a cancelled run', async () => {
    const r = await Rig.make({ plans: true, requiresApproval: ['weather'] });
    r.calls([['plan_draft', { goal: 'Plan the trip', steps: [1, 2].map((n) => ({ title: `Step ${n}`, instruction: `Do part ${n}.`, owner: 'agent' })) }]]);
    const pending = (await r.runtime.send(r.worker(), 'Plan the trip')).pendingApprovals[0]!;
    r.text('Plan approved.');
    await recordApproval(r.worker(), pending.id, true);
    await r.runtime.send(r.worker(), '');

    r.calls([['weather', { city: 'Detroit' }]]);
    await (await r.worker().plan()).advance();
    let plan = (await (await r.worker().plan()).current())?.toJSON() as Record<string, any>;
    expect(plan.steps[0].state).toBe('held');

    expect(await cancel(r.web(), await r.runId())).toBe('ok');
    const requests = r.requests.length;
    const advanced = await (await r.worker().plan()).advance();
    plan = (await (await r.worker().plan()).current())?.toJSON() as Record<string, any>;

    expect(advanced.status).toBe('blocked');
    expect(advanced.reason).toBe('run_cancelled');
    expect(plan.status).toBe('blocked');
    expect(plan.blockedReason).toBe('run_cancelled');
    expect(plan.steps[0].state).toBe('todo');
    expect(plan.steps[0].approvalIds).toEqual([]);
    expect(r.requests).toHaveLength(requests);
    expect(r.ran.weather).toBe(0);
  });

  // A cancel made on a subagent child stops the whole tree, so a root parked
  // on its own approval reads cancelled too, and approving it runs nothing.
  it('cancels a parked root when a child of its tree is cancelled', async () => {
    const r = await Rig.make({ modes: delegating({ tools: ['search', 'run_op'], requires_approval: ['search'] }, { tools: ['weather'], requires_approval: ['weather'] }) });
    r.calls([['run_op', { task: 'Run the billing Op' }]]);
    r.calls([['weather', { city: 'Detroit' }]]);
    r.calls([['search', { query: 'billing' }]]);
    const root = (await r.runtime.send(r.worker(), 'go')).pendingApprovals[0]!;
    const child = r.worker('Ada', 'chat::sub::run_op');
    const childRun = (await child.run())?.id;
    expect(typeof childRun).toBe('string');
    expect(await r.pending(child)).toHaveLength(1);

    expect(await cancel(child, childRun!)).toBe('ok');
    const requests = r.requests.length;
    r.text('A cancelled root must never be asked for.');

    expect(await approvalStatus(r.web(), root.id)).toBe('cancelled');
    expect(code(await recordApproval(r.worker(), root.id, true).then(() => null, (error: unknown) => error))).toBe('approval_not_pending');
    expect(code(await r.runtime.send(r.worker(), '').then(() => null, (error: unknown) => error))).toBe('run_cancelled');
    expect(r.requests).toHaveLength(requests);
    expect(r.ran).toEqual({ search: 0, weather: 0 });
  });

  // A child the runner starts again under a run tree the host built keeps
  // the tree it saved before, but a cancel of its run there belongs to the
  // host's tree: the tree it saved before is not marked.
  it('does not mark the tree a child saved before when its run under a host-built tree is cancelled', async () => {
    const r = await Rig.make({ modes: delegating({ tools: ['run_op'] }, { tools: ['search'] }) });
    r.calls([['run_op', { task: 'First' }]]);
    r.text('Child done.');
    r.text('Parent done.');
    await r.runtime.send(r.worker(), 'go');
    const child = r.worker('Ada', 'chat::sub::run_op');
    const saved = (await child.childRefs())?.tree ?? null;
    expect(saved).not.toBeNull();

    let outcome: string | null = null;
    r.during.search = async () => {
      const web = r.web('Ada', true, 'chat::sub::run_op');
      outcome = await cancel(web, (await web.run())?.id ?? '');
    };
    r.calls([['run_op', { task: 'Again' }]]);
    r.calls([['search', { query: 'billing' }]]);
    r.text('Parent again.');
    r.text('Spare.');
    await r.runtime.send(r.worker(), 'again', undefined, RunContext.root('host_root', new RunBudget(20))).catch(() => null);

    expect(outcome).toBe('ok');
    expect((await child.childRefs())?.tree).toEqual(saved);
    expect(await treeCancelled(child, saved)).toBe(false);
  });

  // A child resumed outside the runner continues its run tree, and a
  // grandchild it starts belongs to that tree too: cancelling the grandchild
  // marks the tree, so every other run of it stops.
  it('marks the run tree when a grandchild started by a resumed child is cancelled', async () => {
    const r = await Rig.make({ modes: delegating(
      { tools: ['run_op'], subagents: { run_op: { mode: 'op_runner', max_steps: 5 } } } as Partial<ModeConfig>,
      { tools: ['weather', 'dig'], requires_approval: ['weather'], max_steps: 6, subagents: { dig: { mode: 'deep_runner', max_steps: 3 } } } as Partial<ModeConfig>,
      {},
    ) });
    r.calls([['run_op', { task: 'Run the billing Op' }]]);
    r.calls([['weather', { city: 'Detroit' }]]);
    r.text('Root done.');
    await r.runtime.send(r.worker(), 'go');
    const child = r.worker('Ada', 'chat::sub::run_op');
    const tree = (await child.childRefs())?.tree ?? null;
    const pending = await r.pending(child);
    expect(tree).not.toBeNull();
    expect(pending).toHaveLength(1);

    let outcome: string | null = null;
    r.during.search = async () => {
      const grandchild = r.web('Ada', true, 'chat::sub::run_op::sub::dig');
      outcome = await cancel(grandchild, (await grandchild.run())?.id ?? '');
    };
    r.calls([['dig', { task: 'Dig into billing' }]]);
    r.calls([['search', { query: 'billing' }]]);
    r.text('Spare.');
    r.text('Spare.');
    await recordApproval(child, pending[0]!, true);
    await r.runtime.send(child, '').catch(() => null);

    expect(outcome).toBe('ok');
    expect(await treeCancelled(child, tree)).toBe(true);
  });

  // The same, with the host answering the child under a run context of its
  // own: the child continues its saved tree, and so does the grandchild.
  it('marks the run tree when a grandchild of a child resumed under a host context is cancelled', async () => {
    const r = await Rig.make({ modes: delegating(
      { tools: ['run_op'], subagents: { run_op: { mode: 'op_runner', max_steps: 5 } } } as Partial<ModeConfig>,
      { tools: ['weather', 'dig'], requires_approval: ['weather'], max_steps: 6, subagents: { dig: { mode: 'deep_runner', max_steps: 3 } } } as Partial<ModeConfig>,
      {},
    ) });
    r.calls([['run_op', { task: 'Run the billing Op' }]]);
    r.calls([['weather', { city: 'Detroit' }]]);
    r.text('Root done.');
    await r.runtime.send(r.worker(), 'go');
    const child = r.worker('Ada', 'chat::sub::run_op');
    const tree = (await child.childRefs())?.tree ?? null;
    const pending = await r.pending(child);
    expect(tree).not.toBeNull();
    expect(pending).toHaveLength(1);

    let outcome: string | null = null;
    r.during.search = async () => {
      const grandchild = r.web('Ada', true, 'chat::sub::run_op::sub::dig');
      outcome = await cancel(grandchild, (await grandchild.run())?.id ?? '');
    };
    r.calls([['dig', { task: 'Dig into billing' }]]);
    r.calls([['search', { query: 'billing' }]]);
    r.text('Spare.');
    r.text('Spare.');
    await recordApproval(child, pending[0]!, true);
    await r.runtime.send(child, '', undefined, RunContext.root('host_answer', new RunBudget(100))).catch(() => null);

    const grandchild = r.worker('Ada', 'chat::sub::run_op::sub::dig');
    expect(outcome).toBe('ok');
    expect((await grandchild.childRefs())?.tree).toEqual(tree);
    expect(await treeCancelled(child, tree)).toBe(true);
    // The root's run belongs to that tree too: it reads cancelled.
    expect((await r.web().run())?.status).toBe('cancelled');
  });

  // A host may hand one run context to several sessions. A grandchild belongs
  // to the tree of the run it was started from, never to another session's
  // run that happens to spend from the same ledger.
  it('gives a grandchild the tree of its own parent when a host shares one context between people', async () => {
    const r = await Rig.make({ modes: delegating(
      { tools: ['run_op'], subagents: { run_op: { mode: 'op_runner', max_steps: 5 } } } as Partial<ModeConfig>,
      { tools: ['weather', 'search', 'dig'], requires_approval: ['weather'], max_steps: 6, subagents: { dig: { mode: 'deep_runner', max_steps: 3 } } } as Partial<ModeConfig>,
      { tools: [], max_steps: 3 },
    ) });
    const child = (name: string, scope = 'chat::sub::run_op'): Session => r.worker(name, scope);
    for (const name of ['Ada', 'Bob']) {
      r.calls([['run_op', { task: 'Run the Op' }]]);
      r.calls([['weather', { city: 'Detroit' }]]);
      r.text('Root done.');
      await r.runtime.send(r.worker(name), 'go');
    }
    const adaTree = (await child('Ada').childRefs())?.tree ?? null;
    const bobTree = (await child('Bob').childRefs())?.tree ?? null;
    expect(adaTree).not.toBeNull();
    expect(bobTree).not.toBeNull();
    expect(bobTree).not.toEqual(adaTree);

    const shared = RunContext.root('host_shared', new RunBudget(100));
    r.during.search = async () => {
      const bobChild = child('Bob');
      await recordApproval(bobChild, (await r.pending(bobChild))[0]!, true);
      await r.runtime.send(bobChild, '', undefined, shared);
    };
    r.calls([['search', { query: 'billing' }]]);
    r.calls([['dig', { task: 'Dig' }]]);
    r.text('Grandchild done.');
    r.text('Bob child done.');
    r.text('Ada child done.');
    const adaChild = child('Ada');
    await recordApproval(adaChild, (await r.pending(adaChild))[0]!, true);
    await r.runtime.send(adaChild, '', undefined, shared);

    expect((await child('Bob', 'chat::sub::run_op::sub::dig').childRefs())?.tree).toEqual(bobTree);
  });

  it('settles a run whose approval was decided but never acted on, and the approved call never runs', async () => {
    // A person approves, the resume that would act on it never runs (in
    // this port: decide() records it and nothing runs until the next turn),
    // then the person presses Stop. The run is still parked on that
    // decision: the cancel must settle it, or the next empty-prompt turn
    // runs the approved call.
    const r = await Rig.make({ requiresApproval: ['weather'] });
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    const pending = (await r.runtime.send(r.worker(), 'go')).pendingApprovals[0]!;
    const runId = await r.runId();
    await r.runtime.decide(r.worker(), pending.id, true);
    expect(await approvalStatus(r.web(), pending.id)).toBe('approved');
    r.events = [];
    const requests = r.requests.length;

    expect(await cancel(r.web(), runId)).toBe('ok');
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
    expect(field(r.events[0], 'state')).toBe('parked');
    // It never ran, and now never will: it reads cancelled, not approved.
    expect(await approvalStatus(r.web(), pending.id)).toBe('cancelled');
    expect((await r.web().run())?.status).toBe('cancelled');
    // Idempotent: the second Stop changes nothing and announces nothing.
    expect(await cancel(r.web(), runId)).toBe('not-running');
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);

    r.text('A resumed run must never be asked for.');
    expect(code(await r.turn('send', ''))).toBe('run_cancelled');
    expect(code(await r.turn('streamSteps', ''))).toBe('run_cancelled');
    expect(code(await recordApproval(r.worker(), pending.id, false).then(() => null, (error: unknown) => error))).toBe('approval_not_pending');
    expect(r.requests).toHaveLength(requests);
    expect(r.ran).toEqual({ search: 1, weather: 0 });
  });

  it('never reads a tool result or a host row as a cancel', async () => {
    // A tool's own result that says what a cancel refusal says is the tool's
    // text, not a cancel: only Session.cancel() writes the flag.
    const r = await Rig.make();
    r.text('Bob is done.');
    await r.runtime.send(r.worker('Bob'), 'mine');
    r.events = [];
    r.calls([['mimic', { q: 'x' }], ['weather', { city: 'Detroit' }]]);
    r.text('Done.');

    expect(await r.turn('send')).toBeNull();
    expect(r.ran.weather).toBe(1);
    expect((await r.web().run())?.status).toBe('completed');
    expect(r.names()).toEqual(['run.finished']);

    // A host row naming Ada's run, written into BOB's thread, does not make
    // the run Bob's: the run ids a session may cancel are its own run slot
    // and history, never anything a row says.
    const adaRun = await r.runId();
    await r.web('Bob').thread().record([{ type: 'user', content: `cancel ${adaRun}` }], adaRun);
    await r.web().thread().record([{ type: 'user', content: 'cancel' }], adaRun);
    expect(await cancel(r.web('Bob'), adaRun)).toBe('refused');
    expect(await cancel(r.web(), adaRun)).toBe('not-running');
    expect((await r.web().run())?.status).toBe('completed');
    expect(await cancelRequestedFor(r.web(), adaRun)).toBe(false);
    expect(r.names()).toEqual(['run.finished']);
  });

  it('never reads a run_cancelled thrown by host code as a cancel', async () => {
    // Host code (a tool, a provider client) that throws the harness's own
    // refusal is not a person's cancel: only the durable flag (or the run's
    // own ledger) is. The run fails, with run.failed, and nothing reads cancelled.
    for (const where of ['tool', 'client'] as const) {
      const r = await Rig.make();
      if (where === 'tool') r.during.search = async () => { throw HarnessError.runCancelled(); };
      else r.onRequest = async (request) => { if (request === 2) throw HarnessError.runCancelled(); };
      r.calls([['search', { query: 'tigers' }]]);
      r.text('Never.');

      await r.turn('send');
      const runId = await r.runId();
      expect((await r.web().run())?.status, where).not.toBe('cancelled');
      expect(await cancelRequestedFor(r.web(), runId), where).toBe(false);
      expect(r.names(), where).not.toContain('run.cancelled');
      if (where === 'client') expect(r.names(), where).toEqual(['run.failed']);
    }
  });

  it('keeps the running call\'s own result beside the refusal when a cancel races it', async () => {
    const r = await Rig.make();
    const outcome: string[] = [];
    r.during.search = async () => { outcome.push(await cancel(r.web(), await r.runId())); };
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);

    expect(code(await r.turn('send'))).toBe('run_cancelled');
    expect(outcome).toEqual(['ok']);
    const text = await r.threadText();
    // The call that was running when the cancel landed finished and its
    // result is durable; the next call has the harness's own refusal; no
    // call reads as running or unanswered.
    expect(text).toContain('Found it');
    expect(text).toContain(REFUSAL);
    const rows = await r.web().thread().readerRows();
    expect(pendingApprovalIds(rows)).toEqual([]);
    expect(unresolvedApprovalIds(rows)).toEqual([]);
    expect(await r.outputs()).toEqual({ call_g285_1: 'Found it', call_g285_2: REFUSAL });
    expect(((await r.web().state()).run as JsonObject).status).toBe('cancelled');
  });

  // Ruling 1 (2026-12-16): an empty-prompt turn continues the run before it,
  // so after a cancelled run it is cancelled too, with no provider call; a
  // new non-empty prompt is a new instruction and runs normally.
  // Ruling R1' (2026-12-16, PHP f8ab02b): ONE rule. An empty-prompt resume
  // of any cancelled run, parked or stopped while running, is refused before
  // it begins: no run, no row, no event, no provider call. A new message is
  // a new turn, and runs.
  it.each<Path>(['send', 'streamSteps', 'sendStructured'])('refuses an empty-prompt resume of a run cancelled while running, beginning nothing (%s)', async (path) => {
    const r = await Rig.make();
    r.during.search = async () => { await cancel(r.web(), await r.runId()); };
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    expect(code(await r.turn('send'))).toBe('run_cancelled');
    const cancelledRun = await r.runId();
    delete r.during.search;
    const rows = await r.threadText();
    const snapshot = await r.snapshot();
    r.events = [];
    const requests = r.requests.length;

    r.text('A resumed run must never be asked for.');
    expect(code(await r.turn(path, ''))).toBe('run_cancelled');
    expect(r.requests).toHaveLength(requests);
    const run = (await r.web().run())!;
    expect(run.id).toBe(cancelledRun);
    expect(run.status).toBe('cancelled');
    expect(run.failure).toBe('cancelled');
    expect(await r.threadText()).toBe(rows);
    expect(await r.snapshot()).toEqual(snapshot);
    expect(r.names()).toEqual([]);

    r.queue.length = 0;
    r.events = [];
    r.text('A new instruction runs.');
    expect(await r.turn(path, 'Something else')).toBeNull();
    expect(r.requests).toHaveLength(requests + 1);
    expect((await r.web().run())?.status).toBe('completed');
  });

  // Ruling R5 (2026-12-16, hrc-0012): a cancelled run says why it ended,
  // a parked run a cancel settled included.
  it('reads failure cancelled wherever a run reads cancelled, a settled parked run included', async () => {
    const r = await Rig.make({ requiresApproval: ['weather'] });
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    await r.runtime.send(r.worker(), 'go');
    const runId = await r.runId();
    expect(await cancel(r.web(), runId)).toBe('ok');
    const run = (await r.web().run())!;
    expect(run.status).toBe('cancelled');
    expect(run.failure).toBe('cancelled');
  });

  // Ruling 2 (2026-12-16): one behaviour in every language. A turn that would
  // continue a cancelled run tree BEGINS its run, makes no provider call, is
  // closed `cancelled` (failure `cancelled`) and announces its own
  // run.cancelled, never a second run.cancel_requested.
  it('records a turn refused for continuing a cancelled tree as a cancelled run, and announces it', async () => {
    const r = await Rig.make({ modes: delegating({ tools: ['search', 'run_op'] }, { tools: ['weather'], requires_approval: ['weather'] }) });
    r.during.search = async () => { await cancel(r.web(), await r.runId()); };
    r.calls([['run_op', { task: 'Run the billing Op' }]]);
    r.calls([['weather', { city: 'Detroit' }]]);
    r.calls([['search', { query: 'billing' }]]);
    expect(code(await r.turn('send'))).toBe('run_cancelled');
    const child = r.worker('Ada', 'chat::sub::run_op');
    const before = (await child.run())?.id;
    r.events = [];
    const requests = r.requests.length;

    expect(code(await r.runtime.send(child, 'Carry on').then(() => null, (error: unknown) => error))).toBe('run_cancelled');
    const run = (await r.web('Ada', true, 'chat::sub::run_op').run())!;
    expect(run.id).not.toBe(before);
    expect(run.status).toBe('cancelled');
    expect(run.failure).toBe('cancelled');
    expect(r.requests).toHaveLength(requests);
    expect(r.names()).toEqual(['run.cancelled']);
    expect(field(r.events[0], 'runId')).toBe(run.id);
    // The refused turn's message is never recorded: nothing reached the thread.
    expect(await r.threadText('Ada', 'chat::sub::run_op')).not.toContain('Carry on');
  });

  // Ruling 3 (2026-12-16): a run parked by a build without parked_at, with no
  // live process, is settled by cancel() itself, as any parked run is.
  it('settles a run parked by an earlier build (no parked_at) and announces its end', async () => {
    const r = await Rig.make({ requiresApproval: ['weather'] });
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    const pending = (await r.runtime.send(r.worker(), 'go')).pendingApprovals[0]!;
    const runId = await r.runId();
    // The run record exactly as a pre-G-285 build left it: still `running`,
    // no parked_at, none of the tags this build writes.
    await r.rewriteRun((run) => {
      const { parked_at: _p, parent_run_id: _a, root_run_id: _b, turn_id: _c, ...legacy } = run;
      return legacy;
    });
    r.events = [];

    expect(await cancel(r.web(), runId)).toBe('ok');
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
    expect(field(r.events[0], 'state')).toBe('parked');
    expect(field(r.events[1], 'runId')).toBe(runId);
    expect(await approvalStatus(r.web(), pending.id)).toBe('cancelled');
    // R5: it reads cancelled, and says why, like any settled parked run.
    const settled = (await r.web().run())!;
    expect(settled.status).toBe('cancelled');
    expect(settled.failure).toBe('cancelled');
    expect(await cancel(r.web(), runId)).toBe('not-running');
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
    const requests = r.requests.length;
    expect(code(await r.turn('send', ''))).toBe('run_cancelled');
    expect(r.requests).toHaveLength(requests);
    expect(r.ran.weather).toBe(0);
  });

  // The accepted rolling-deploy residual (G-285, decision D): a TS <= 0.11.3
  // send() holds no turn lock, so after cancel() settled its parked run, the
  // old process can still write its own terminal state over the slot. The
  // cancel was recorded first, durably, so new-build reads keep `cancelled`.
  // A run of this build that ends on its own, with no cancel recorded for it,
  // reads exactly what it wrote: the rule cannot hide a genuine outcome.
  it('keeps cancelled when an earlier build writes a terminal state after cancel, and leaves a new run\'s own end alone', async () => {
    const r = await Rig.make({ requiresApproval: ['weather'] });
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    await r.runtime.send(r.worker(), 'go');
    const runId = await r.runId();
    let legacy: JsonObject = {};
    await r.rewriteRun((run) => {
      const { parked_at: _p, parent_run_id: _a, root_run_id: _b, turn_id: _c, ...old } = run;
      legacy = old;
      return old;
    });
    expect(await cancel(r.web(), runId)).toBe('ok');

    // The old process, unaware, ends the run as it would have: failed, then completed.
    for (const status of ['failed', 'completed']) {
      await r.rewriteRun(() => ({ ...legacy, status, finished_at: new Date().toISOString() }));
      const read = (await r.web().run())!;
      expect(read.id).toBe(runId);
      expect(read.status).toBe('cancelled');
      expect(read.failure).toBe('cancelled');
      expect(await cancel(r.web(), runId)).toBe('not-running');
    }

    // A new run of this build completes: it reads completed, never cancelled.
    r.text('Done');
    expect(await r.turn('send', 'Next question')).toBeNull();
    const completed = (await r.web().run())!;
    expect(completed.id).not.toBe(runId);
    expect(completed.status).toBe('completed');
    expect(completed.failure ?? null).not.toBe('cancelled');

    // A new run of this build that genuinely fails reads failed.
    r.queue.length = 0;
    expect(await r.turn('send', 'And another')).not.toBeNull();
    const failed = (await r.web().run())!;
    expect(failed.id).not.toBe(completed.id);
    expect(failed.status).toBe('failed');
    expect(failed.failure).not.toBe('cancelled');
    expect(r.ran.weather).toBe(0);
  });

  // The hostile half of ruling 3: a run of THIS build still executing, even
  // with its thread ending on approvals it just asked for, is never settled
  // as parked by a cancel: it stops at its own next check and announces its
  // own end, once.
  it('never settles a run of this build that is still executing as parked', async () => {
    const r = await Rig.make({ requiresApproval: ['weather'] });
    let outcome: string | null = null;
    // weather is gated; search runs after the step asked for weather's approval.
    r.during.search = async () => { outcome = await cancel(r.web(), await r.runId()); };
    r.calls([['weather', { city: 'Detroit' }], ['search', { query: 'tigers' }]]);

    expect(code(await r.turn('send'))).toBe('run_cancelled');
    expect(outcome).toBe('ok');
    expect(r.names()).toEqual(['run.cancel_requested', 'run.cancelled']);
    expect(field(r.events[0], 'state')).toBe('running');
  });

  // Ruling 4 (2026-12-16): a malformed or foreign-format id has PHP's refusal
  // shape: `refused`, no event, nothing written anywhere.
  it('refuses a malformed id, a reference-format id included, with no event and nothing written', async () => {
    const r = await Rig.make({ requiresApproval: ['weather'] });
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    const pending = (await r.runtime.send(r.worker(), 'go')).pendingApprovals[0]!;
    const real = await r.runId();
    r.events = [];
    const before = await r.snapshot();

    const outcome: string[] = [];
    for (const id of [`run_${randomBytes(12).toString('hex')}`, `run_${'0'.repeat(24)}`, real.toUpperCase(), `${real}\n`, ` ${real}`, `${real}\u0000`, '']) {
      outcome.push(await cancel(r.web(), id));
    }

    expect([...new Set(outcome)]).toEqual(['refused']);
    expect(r.events).toEqual([]);
    expect(await r.snapshot()).toEqual(before);
    expect(await approvalStatus(r.web(), pending.id)).toBe('pending');
    expect(await cancelRequestedFor(r.web(), real)).toBe(false);
  });
});

// G-285 on R18 (G-414, G-472 W2b F2): every cancel write on a run row goes
// through the run's fenced state write. A holder whose session lease another
// worker took lands nothing, a cancelled end included, and a field another
// worker changed meanwhile is never put back.
describe('durable cancel under the run lease (G-285 with G-414)', () => {
  it('refuses the cancelled end of a run whose session another worker took, writing nothing', async () => {
    const r = await Rig.make();
    r.text('Done.');
    expect(await r.turn('send')).toBeNull();
    const id = await r.runId();
    const holder = r.worker();
    const now = Math.floor(Date.now() / 1000);
    await holder.takeRunLease(id, 5, now, false);
    // The holder's entry lapsed; another worker takes the lease (a new token)
    // and has written nothing yet.
    await r.web().takeRunLease('run_other_worker', 5, now + 3600, false);
    const before = await r.snapshot();

    let failure: unknown = null;
    try {
      await holder.cancelRun(id);
    } catch (error) {
      failure = error;
    }

    expect(code(failure)).toBe('session_lock_lost');
    expect(await r.snapshot()).toEqual(before);
    expect((await r.web().run())?.status).toBe('completed');
  });

  it('lands no cancel write from a run whose session lease another worker took during its tool', async () => {
    const r = await Rig.make();
    r.during.search = async () => {
      expect(await cancel(r.web(), await r.runId())).toBe('ok');
      await r.web().takeRunLease('run_other_worker', 5, Math.floor(Date.now() / 1000) + 3600, false);
    };
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);
    r.text('This step must never be asked for.');

    const failure = await r.turn('send');

    expect(code(failure)).toBe('session_lock_lost');
    expect(r.ran).toEqual({ search: 1, weather: 0 });
    // Not ended by a worker that no longer holds the session, and not announced.
    expect((await r.web().run())?.status).toBe('running');
    expect(r.names()).toEqual(['run.cancel_requested']);
  });

  // The runtime's cancel path, entered as the real caller enters it: a person
  // cancels during a tool, the tool's result row lands under the run's lease,
  // and at the run's next cancel check (before its next model step) another
  // worker takes the session's lease. The run stops on the cancel, and its
  // cancelled end is refused by the fence: it writes nothing, the new
  // holder's lease and state stay byte-identical, the caller gets the lease
  // loss, and no run.cancelled is announced.
  it('writes and announces nothing when the lease is lost between the cancel and the cancelled end', async () => {
    const r = await Rig.make();
    let before: Record<string, string> | null = null;
    r.during.search = async () => {
      expect(await cancel(r.web(), await r.runId())).toBe('ok');
      r.onCancelRead = async () => {
        // Only once the tool's own result row is in the thread: from here the
        // next write the run makes is its cancelled end.
        if (!(await r.threadText()).includes('Found it')) return false;
        await r.web().takeRunLease('run_new_holder', 5, Math.floor(Date.now() / 1000) + 3600, false);
        before = await storedBytes(r.directory);

        return true;
      };
    };
    r.calls([['search', { query: 'tigers' }]]);
    r.text('This step must never be asked for.');

    const failure = await r.turn('send');

    // (3) The refusal is the lease loss, rethrown by the cancel path, and only
    // the cancel request was announced.
    expect(before, 'the lease changed hands at the cancel check').not.toBeNull();
    expect(code(failure)).toBe('session_lock_lost');
    expect(r.names()).toEqual(['run.cancel_requested']);
    expect(r.ran).toEqual({ search: 1, weather: 0 });
    expect(r.requests).toHaveLength(1);
    // (1) and (2): nothing written after the lease changed hands; the run
    // has no cancelled end, and the new holder's lease record is untouched.
    expect(await storedBytes(r.directory)).toEqual(before);
    const run = (await r.web().state()).run as JsonObject;
    expect(run.status).toBe('running');
    expect(run).not.toHaveProperty('finished_at');
  });

  it('keeps a field another worker changed while the run was cancelled', async () => {
    const r = await Rig.make();
    r.during.search = async () => {
      const web = r.web();
      expect(await cancel(web, await r.runId())).toBe('ok');
      await web.usingModel('model-another-worker-chose');
    };
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);

    expect(code(await r.turn('send'))).toBe('run_cancelled');
    const state = await r.web().state();
    expect((state.run as JsonObject).status).toBe('cancelled');
    expect(state.model).toBe('model-another-worker-chose');
  });

  it('keeps a field another worker changed while a run parked', async () => {
    const r = await Rig.make({ requiresApproval: ['weather'] });
    r.during.search = async () => { await r.web().usingModel('model-another-worker-chose'); };
    r.calls([['search', { query: 'tigers' }], ['weather', { city: 'Detroit' }]]);

    expect(await r.turn('send')).toBeNull();
    const state = await r.web().state();
    expect(typeof (state.run as JsonObject).parked_at).toBe('string');
    expect(state.model).toBe('model-another-worker-chose');
  });
});

// A run waiting on a tool that outlasts its turn, cancelled through its RUN
// TREE, announces run.cancelled exactly once, whichever of its tool's
// completion, its expiry or a new request settles it, and never again on a
// later completion, expiry or cancel. A run cancelled directly announces at
// its cancel, and never a second time. The titles are the PHP reference's.
describe('a cancelled run waiting on its tools is announced once', () => {
  /** A root waiting on `write_report`, with a subagent child parked on an approval: one run tree. */
  async function awaitingRoot(r: Rig): Promise<[string, string]> {
    r.calls([['run_op', { task: 'Run the billing Op' }]]);
    r.calls([['weather', { city: 'Detroit' }]]);
    r.calls([['write_report', { topic: 'billing' }]]);
    await r.runtime.send(r.worker(), 'go');

    const root = await r.runId();
    const child = await r.runId('Ada', 'chat::sub::run_op');
    expect(await r.web().runStatus(root)).toBe('awaiting_tool');
    expect(child).not.toBe(root);
    expect(await r.pending(r.worker('Ada', 'chat::sub::run_op'))).toHaveLength(1);
    expect(r.capabilities).toHaveLength(1);
    r.events = [];

    return [root, child];
  }

  async function rig(): Promise<Rig> {
    return Rig.make({ modes: delegating({ tools: ['write_report', 'run_op'] }, { tools: ['weather'], requires_approval: ['weather'] }) });
  }

  /** How many events of `type` name this run. */
  function count(r: Rig, type: string, runId: string): number {
    return r.events.filter((event) => event.type === type && field(event, 'runId') === runId).length;
  }

  const cancelled = (r: Rig, runId: string): number => count(r, 'run.cancelled', runId);
  const settled = (r: Rig, runId: string): number => count(r, 'run.pending_tool_settled', runId);
  const childWeb = (r: Rig): Session => r.web('Ada', true, 'chat::sub::run_op');

  async function newRequest(r: Rig): Promise<void> {
    r.text('A new request.');
    await r.runtime.send(r.worker(), 'Something else').catch(() => undefined);
  }

  /** Hold Ada's chat cancel lock from a store instance of its own, as another process would. */
  async function holdCancelLock(r: Rig): Promise<{ release: () => void; done: Promise<void> }> {
    const store = new FileSessionStore(join(r.directory, 'ephemeral'));
    let release!: () => void;
    let held!: () => void;
    const gate = new Promise<void>((done) => { release = done; });
    const acquired = new Promise<void>((done) => { held = done; });
    const done = store.withLock(`${r.web().key()}:cancel-lock`, async () => { held(); await gate; }, 60, 0);
    await acquired;

    return { release, done };
  }

  it('announces RunCancelled once for a waiting root whose run tree is cancelled, when its tool completes', async () => {
    const r = await rig();
    const [root, child] = await awaitingRoot(r);

    expect(await cancel(childWeb(r), child)).toBe('ok');
    expect(cancelled(r, child)).toBe(1);

    expect(await r.worker().completeTool(r.capabilities[0]!, 'The report.')).toBe('already_done');
    expect(await r.web().runStatus(root)).toBe('cancelled');
    expect(cancelled(r, root)).toBe(1);

    // Never a second: a late completion, an expiry, a re-cancel.
    r.skew = 3600;
    expect(await r.worker().completeTool(r.capabilities[0]!, 'Again.')).not.toBe('ok');
    await r.worker().expirePendingTools();
    expect(await cancel(r.web(), root)).toBe('not-running');
    expect(cancelled(r, root)).toBe(1);
    expect(cancelled(r, child)).toBe(1);
    expect(r.ran.weather).toBe(0);
  });

  it('announces RunCancelled once for a waiting root whose run tree is cancelled, when its tool expires', async () => {
    const r = await rig();
    r.reportDeadline = 60;
    const [root, child] = await awaitingRoot(r);
    expect(await cancel(childWeb(r), child)).toBe('ok');

    r.skew = 120;
    await r.worker().expirePendingTools();
    expect(await r.web().runStatus(root)).toBe('cancelled');
    expect(cancelled(r, root)).toBe(1);

    // The completion that raced the expiry, landing after it: nothing more.
    await r.worker().completeTool(r.capabilities[0]!, 'Too late.');
    await r.worker().expirePendingTools();
    expect(cancelled(r, root)).toBe(1);
  });

  it('announces RunCancelled once for a waiting root whose run tree is cancelled, when a new request settles it', async () => {
    const r = await rig();
    const [root, child] = await awaitingRoot(r);
    expect(await cancel(childWeb(r), child)).toBe('ok');

    await newRequest(r);
    expect(cancelled(r, root)).toBe(1);

    await r.worker().completeTool(r.capabilities[0]!, 'Too late.');
    expect(cancelled(r, root)).toBe(1);
  });

  it('announces RunCancelled once when a waiting root is re-cancelled after its run tree was cancelled', async () => {
    const r = await rig();
    const [root, child] = await awaitingRoot(r);
    expect(await cancel(childWeb(r), child)).toBe('ok');

    // The tree already holds the cancel: the root's own cancel adds nothing,
    // and the run still ends announced exactly once when its tool settles.
    await cancel(r.web(), root);
    await cancel(r.web(), root);
    await r.worker().completeTool(r.capabilities[0]!, 'The report.');
    await cancel(r.web(), root);
    expect(await r.web().runStatus(root)).toBe('cancelled');
    expect(cancelled(r, root)).toBe(1);
  });

  it('announces RunCancelled once for a waiting root cancelled directly, whatever settles it afterwards', async () => {
    const r = await rig();
    const [root] = await awaitingRoot(r);

    expect(await cancel(r.web(), root)).toBe('ok');
    expect(cancelled(r, root)).toBe(1);
    await r.worker().completeTool(r.capabilities[0]!, 'The report.');
    r.skew = 3600;
    await r.worker().expirePendingTools();
    expect(await cancel(r.web(), root)).toBe('not-running');
    expect(await r.web().runStatus(root)).toBe('cancelled');
    expect(cancelled(r, root)).toBe(1);
  });

  it('announces RunCancelled once for a waiting root cancelled directly while its session is busy', async () => {
    const r = await rig();
    const [root] = await awaitingRoot(r);

    const outcome = await r.worker().lock(async () => cancel(r.web(), root), 30, 0);
    expect(outcome).toBe('ok');
    expect(cancelled(r, root)).toBe(1);
    await r.worker().completeTool(r.capabilities[0]!, 'The report.');
    await r.worker().completeTool(r.capabilities[0]!, 'Again.');
    expect(await r.web().runStatus(root)).toBe('cancelled');
    expect(cancelled(r, root)).toBe(1);
  });

  // The section that ends a waiting run and claims its run.cancelled takes
  // the cancel lock ONCE and is not re-entrant: another holder of that lock
  // (a second store instance, another process) makes it wait, and while it
  // is held past the wait it is refused, ending nothing and announcing nothing.
  it('makes the waiting root\'s end wait for a cancel lock another instance holds, then announces it once', async () => {
    const r = await rig();
    const [root, child] = await awaitingRoot(r);
    expect(await cancel(childWeb(r), child)).toBe('ok');

    const holder = await holdCancelLock(r);
    const timer = setTimeout(holder.release, 1000);
    const started = performance.now();
    try {
      await r.worker().completeTool(r.capabilities[0]!, 'The report.');
    } finally {
      clearTimeout(timer);
      holder.release();
      await holder.done;
    }

    // An uncontended settle takes a fraction of that second.
    expect(performance.now() - started).toBeGreaterThan(900);
    expect(await r.web().runStatus(root)).toBe('cancelled');
    expect(cancelled(r, root)).toBe(1);
  });

  it('refuses the waiting root\'s end while another instance holds the cancel lock, ending and announcing nothing', async () => {
    const r = await rig();
    const [root, child] = await awaitingRoot(r);
    expect(await cancel(childWeb(r), child)).toBe('ok');

    const holder = await holdCancelLock(r);
    let refused: unknown = null;
    try {
      await r.worker().completeTool(r.capabilities[0]!, 'The report.');
    } catch (error) {
      refused = error;
    } finally {
      holder.release();
      await holder.done;
    }

    // The calls were settled and recorded: their events fire, the end does not.
    expect(code(refused)).toBe('session_locked');
    expect(await r.web().runStatus(root)).toBe('awaiting_tool');
    expect(settled(r, root)).toBe(1);
    expect(cancelled(r, root)).toBe(0);

    // Once the lock is free, the next settle ends it, announced once.
    r.skew = 3600;
    await r.worker().expirePendingTools();
    await newRequest(r);
    expect(cancelled(r, root)).toBe(1);
    expect(settled(r, root)).toBe(1);
  }, 30_000);

  it('announces RunCancelled once for a waiting root whose run tree is cancelled, even when what follows its end fails', async () => {
    const r = await Rig.make({ plans: true, modes: delegating({ tools: ['write_report', 'run_op'] }, { tools: ['weather'], requires_approval: ['weather'] }) });
    const [root, child] = await awaitingRoot(r);
    expect(await cancel(childWeb(r), child)).toBe('ok');

    // The plan reconcile after the end fails (as a lost lease makes it).
    const afterTurn = vi.spyOn(Plans.prototype, 'afterTurn').mockRejectedValue(new Error('The plan reconcile failed.'));
    let failed: string | null = null;
    try {
      await r.worker().completeTool(r.capabilities[0]!, 'The report.');
    } catch (error) {
      failed = error instanceof Error ? error.message : String(error);
    } finally {
      afterTurn.mockRestore();
    }

    expect(failed).toBe('The plan reconcile failed.');
    expect(await r.web().runStatus(root)).toBe('cancelled');
    expect(cancelled(r, root)).toBe(1);

    // Never a second, and never lost: a later completion, expiry or request.
    r.skew = 3600;
    await r.worker().completeTool(r.capabilities[0]!, 'Again.');
    await r.worker().expirePendingTools();
    await newRequest(r);
    expect(cancelled(r, root)).toBe(1);
  });

  // A listener never breaks what it observes here (HarnessEvents.emit), so
  // the completion itself succeeds; the order and the end are what is checked.
  it('announces a run-tree-cancelled waiting root\'s settled calls before its RunCancelled, and RunCancelled whatever their listener throws', async () => {
    const r = await rig();
    const [root, child] = await awaitingRoot(r);
    expect(await cancel(childWeb(r), child)).toBe('ok');
    const warn = vi.spyOn(process, 'emitWarning').mockImplementation(() => undefined);
    r.bus.listen((event) => {
      if (event.type === 'run.pending_tool_settled') throw new Error('A settled listener failed.');
    });

    try {
      expect(await r.worker().completeTool(r.capabilities[0]!, 'The report.')).toBe('already_done');
    } finally {
      warn.mockRestore();
    }
    const order = r.events.filter((event) => (event.type === 'run.pending_tool_settled' || event.type === 'run.cancelled') && field(event, 'runId') === root)
      .map((event) => event.type);

    expect(order).toEqual(['run.pending_tool_settled', 'run.cancelled']);
    expect(await r.web().runStatus(root)).toBe('cancelled');
  });
});
