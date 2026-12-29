import { AsyncLocalStorage } from 'node:async_hooks';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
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
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type Session,
} from '../src/index.js';
import { pendingApprovalIds } from '../src/thread-rows.js';

// A call a plan's step asked for does not start once that plan was cancelled,
// whatever was decided about it and whenever: the yes can come before the cancel
// or after it, the question can be stored after it, and a subagent the step
// started can have asked it. A plan that is done stops none of its approved calls.
// What ran is read first in every row. Scripted model, stores in memory.

const CANCELLED = 'Not run: the plan this call was proposed under was cancelled.';
const GONE = 'Not run: the plan this call was proposed under is no longer active.';
const LIMIT_MS = 4000;

beforeEach(() => {
  vi.stubGlobal('fetch', () => { throw new Error('A test tried to use the network.'); });
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** The locks the code running now holds, outermost first. */
const holding = new AsyncLocalStorage<readonly string[]>();

const isPlan = (key: string): boolean => key.endsWith(':plan');
/** The locks a plan's lock is never taken inside of: a thread's, a lease's, a cancel's, and those of a session's records. */
const INNER = /(:thread|-lock|:durable|:ephemeral|:mode|:tasks)$/;
const isThread = (key: string): boolean => key.endsWith(':thread');

/** A store that knows which locks are taken inside which, and whose plan reads or thread writes can fail. */
class Store extends MemorySessionStore {
  /** How many reads of a plan still succeed; null for all of them. */
  planReadsLeft: number | null = null;
  planReadsFailed = 0;
  threadWritesFail = false;
  /** Each plan lock asked for inside one of the INNER locks, and each session lock inside a plan's. */
  readonly wrong: string[] = [];
  /** How often a thread's lock was taken inside a plan's. */
  inOrder = 0;
  /** Called when a lock was taken, before what it guards runs. */
  taken: ((key: string, held: readonly string[]) => Promise<void>) | null = null;
  /** Called when a lock is asked for. */
  asked: ((key: string) => void) | null = null;

  constructor(private readonly kind: Durability) { super(); }

  override durability(): Durability { return this.kind; }

  override async get(key: string): Promise<JsonObject | null> {
    if (isPlan(key) && this.planReadsLeft !== null) {
      if (this.planReadsLeft === 0) { this.planReadsFailed += 1; throw new Error('store down'); }
      this.planReadsLeft -= 1;
    }
    return super.get(key);
  }

  override async put(key: string, payload: JsonObject, ttlSeconds: number | null = null): Promise<void> {
    if (isThread(key) && this.threadWritesFail) throw new Error('store down');
    await super.put(key, payload, ttlSeconds);
  }

  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds?: number, waitSeconds?: number): Promise<T> {
    const held = holding.getStore() ?? [];
    if (isPlan(key) && held.some((one) => INNER.test(one))) this.wrong.push(`${key} inside ${held.join(' > ')}`);
    if (held.some((one) => isPlan(one) && (key === one.slice(0, -':plan'.length) || key === `${one}-advance`))) this.wrong.push(`${key} inside ${held.join(' > ')}`);
    if (isThread(key) && held.some(isPlan)) this.inOrder += 1;
    this.asked?.(key);
    return super.withLock(key, () => holding.run([...held, key], async () => {
      await this.taken?.(key, held);
      return callback();
    }), ttlSeconds, waitSeconds);
  }
}

interface TripOptions { mode?: Partial<ModeConfig>; subagents?: boolean; stores?: { durable: Store; ephemeral: Store } }

class Trip {
  readonly queue: LlmResponse[] = [];
  readonly requests: LlmRequest[] = [];
  readonly ran: string[] = [];
  readonly durable: Store;
  readonly ephemeral: Store;
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;
  readonly modes: ModeRegistry;
  onLookup: (() => Promise<void>) | null = null;
  onRequest: (() => Promise<void>) | null = null;
  #call = 0;

  constructor(options: TripOptions = {}) {
    this.durable = options.stores?.durable ?? new Store('durable');
    this.ephemeral = options.stores?.ephemeral ?? new Store('volatile');
    const child = options.subagents === true;
    this.modes = new ModeRegistry({
      default: 'chat',
      modes: {
        chat: {
          system_prompt: 'You are a travel agent.', tools: child ? ['weather', 'lookup', 'research'] : ['weather', 'lookup'], requires_approval: ['weather'], plans: true,
          ...(child ? { subagents: { research: { mode: 'research', max_steps: 8 } } } : {}), ...options.mode,
        } as ModeConfig,
        research: { system_prompt: 'You research.', tools: ['weather', 'lookup'], requires_approval: ['weather'], max_steps: 8 } as ModeConfig,
      },
    });
    const tools = new ToolRegistry()
      .register({ name: 'weather', handle: () => { this.ran.push('weather'); return 'Sunny'; } })
      .register({ name: 'lookup', handle: async () => { this.ran.push('lookup'); await this.onLookup?.(); return 'Found'; } });
    const plans = new Plans({ modes: this.modes, config: { enabled: true } });
    this.runtime = new AgentRuntime({
      modes: this.modes,
      tools,
      client: async (request) => {
        this.requests.push(request);
        await this.onRequest?.();
        const next = this.queue.shift();
        if (next === undefined) throw new Error('The scripted model has no response left.');
        return next;
      },
    });
    this.harness = new PrismHarness({
      drivers: { memory: () => this.ephemeral, durable: () => this.durable },
      stores: { ephemeral: 'memory', durable: 'durable' },
      runtime: this.runtime,
      plans,
    });
    if (child) tools.register(new SubagentRunner(this.harness, this.runtime).tool(this.modes.resolve('chat').subagents.research!, this.session(), RunContext.root('host', new RunBudget(100)), 'host_run'));
  }

  session(scope = 'chat'): Session {
    return this.harness.for({ type: 'User', id: 1 }).session(scope);
  }

  child(): Session {
    return this.session('chat::sub::research');
  }

  calls(...calls: [string, JsonObject][]): void {
    this.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: calls.map(([name, args]) => ({ id: `call_${++this.#call}`, name, arguments: args })) });
  }

  text(text = 'Done.'): void {
    this.queue.push({ text, finishReason: 'stop' });
  }

  async active(steps = 1): Promise<void> {
    this.calls(['plan_draft', { goal: 'Plan the trip', steps: Array.from({ length: steps }, (_, at) => ({ title: `Step ${at + 1}`, instruction: `Do part ${at + 1} of the work.`, owner: 'agent' })) }]);
    const waiting = (await this.runtime.send(this.session(), 'Plan the trip')).pendingApprovals[0]!;
    this.text('Plan approved.');
    await recordApproval(this.session(), waiting.id, true);
    await this.runtime.send(this.session(), '');
  }

  async advance(): Promise<string> {
    return (await (await this.session().plan()).advance()).status;
  }

  async cancel(): Promise<void> {
    await (await this.session().plan()).cancel(RunContext.metadata(null, 'user:ada'));
  }

  async pending(session: Session = this.session()): Promise<string[]> {
    return pendingApprovalIds(await session.thread().readerRows());
  }

  /** A plan whose step asked about the weather; the approval's id. */
  async asks(steps = 1): Promise<string> {
    await this.active(steps);
    this.calls(['weather', { city: 'Paris' }]);
    await this.advance();
    const waiting = await this.pending();
    expect(waiting).toHaveLength(1);
    return waiting[0]!;
  }

  /** A plan whose step started a subagent that asked about the weather; the approval's id. */
  async childAsks(): Promise<string> {
    await this.active();
    this.calls(['research', { task: 'Find the weather.' }]);
    this.calls(['weather', { city: 'Paris' }]);
    this.calls(['plan_complete_step', { summary: 'Asked.' }]);
    this.text('Step done.');
    await this.advance();
    const waiting = await this.pending(this.child());
    expect(waiting).toHaveLength(1);
    return waiting[0]!;
  }

  async storePlan(change: (plan: JsonObject) => JsonObject | null): Promise<void> {
    const key = `${this.session().key()}:plan`;
    const plan = change((await this.durable.get(key))!.plan as JsonObject);
    if (plan === null) await this.durable.forget(key);
    else await this.durable.put(key, { plan });
  }

  /** What the model reads of its calls in the next turn, newest last. */
  async goesOn(session: Session = this.session(), prompt = ''): Promise<unknown[]> {
    this.queue.length = 0;
    this.text();
    await this.runtime.send(session, prompt);
    return (this.requests.at(-1)!.messages as JsonObject[]).flatMap((row) => (row.type === 'tool_result' ? (row.tool_results as JsonObject[]).map((entry) => entry.result) : []));
  }

  /** Each stored outcome of the calls to the weather. */
  async outcomes(session: Session = this.session()): Promise<unknown[]> {
    return (await session.thread().messages()).flatMap(({ message }) => (Array.isArray(message.tool_results) ? message.tool_results as JsonObject[] : []))
      .filter((entry) => entry.tool_name === 'weather').map((entry) => entry.result);
  }
}

const codeOf = async (work: Promise<unknown>): Promise<string> => work.then(() => 'none', (error: unknown) => String((error as { code?: unknown }).code ?? error));

const PROMPTS = ['', 'Something else.'];

describe('a call that a step of a cancelled plan asked for', () => {
  it.each(PROMPTS)('does not start with a yes given before the cancel (next message: "%s")', async (prompt) => {
    const trip = new Trip();
    await recordApproval(trip.session(), await trip.asks(), true);

    await trip.cancel();

    // It is ended at once: nothing waits for a person any more.
    expect(await trip.pending()).toEqual([]);
    expect(await trip.outcomes()).toEqual([CANCELLED]);
    for (let turn = 0; turn < 2; turn++) {
      const read = await trip.goesOn(trip.session(), prompt);
      expect(trip.ran).toEqual([]);
      expect(read.at(-1)).toBe(CANCELLED);
    }
    expect(await trip.outcomes()).toEqual([CANCELLED]);
  });

  it.each([false, true])('refuses a yes given after the cancel (one given before: %s)', async (before) => {
    const trip = new Trip();
    const approval = await trip.asks();
    if (before) await recordApproval(trip.session(), approval, true);
    await trip.cancel();
    const rows = await trip.session().thread().count();

    const code = await codeOf(recordApproval(trip.session(), approval, true));

    expect(await trip.session().thread().count()).toBe(rows);
    expect(await trip.session().approvalStatus(approval)).toBe('cancelled');
    expect((await trip.goesOn()).at(-1)).toBe(CANCELLED);
    expect(trip.ran).toEqual([]);
    expect(code).toBe('approval_not_pending');
  });

  it('does not start when the plan is cancelled while the approved call before it runs', async () => {
    const trip = new Trip({ mode: { requires_approval: ['weather', 'lookup'] } });
    await trip.active();
    trip.calls(['lookup', { q: 'a' }], ['weather', { city: 'Paris' }]);
    await trip.advance();
    for (const approval of await trip.pending()) await recordApproval(trip.session(), approval, true);
    trip.onLookup = () => trip.cancel();

    const read = await trip.goesOn();

    expect(trip.ran).toEqual(['lookup']);
    expect(read.slice(-2).sort()).toEqual(['Found', CANCELLED]);
    await trip.goesOn();
    expect(trip.ran).toEqual(['lookup']);
  });

  it('keeps the reason of a no given before the cancel', async () => {
    const trip = new Trip();
    // The no ends the step that asked. A second step keeps the plan live until the cancel.
    await recordApproval(trip.session(), await trip.asks(2), false, 'too far');

    await trip.cancel();

    expect((await trip.goesOn()).at(-1)).toContain('too far');
    expect(trip.ran).toEqual([]);
  });

  it('does not start when its question was stored after the cancel', async () => {
    const trip = new Trip();
    await trip.active();
    trip.calls(['weather', { city: 'Paris' }]);
    trip.onRequest = () => trip.cancel();
    await trip.advance();
    trip.onRequest = null;
    const [approval] = await trip.pending();

    const code = await codeOf(recordApproval(trip.session(), approval!, true));

    expect((await trip.goesOn()).at(-1)).toBe(CANCELLED);
    expect(trip.ran).toEqual([]);
    expect(code).toBe('approval_not_pending');
  });

  const STATES: [string, (plan: JsonObject) => JsonObject | null, string][] = [
    ['cancelled', (plan) => ({ ...plan, status: 'cancelled' }), CANCELLED],
    ['rejected', (plan) => ({ ...plan, status: 'rejected' }), GONE],
    ['in no known state', (plan) => ({ ...plan, status: '?' }), GONE],
    ['replaced', (plan) => ({ ...plan, id: 'another', status: 'active' }), GONE],
    ['replaced by a cancelled one', (plan) => ({ ...plan, id: 'another', status: 'cancelled' }), GONE],
    ['gone', () => null, GONE],
  ];

  it.each(STATES.flatMap(([state, change, said]) => PROMPTS.map((prompt) => [state, prompt, change, said] as const)))('does not start where the stored plan is %s (next message: "%s")', async (_state, prompt, change, said) => {
    const trip = new Trip();
    const approval = await trip.asks();
    await recordApproval(trip.session(), approval, true);
    await trip.storePlan(change);

    const read = await trip.goesOn(trip.session(), prompt);

    expect(trip.ran).toEqual([]);
    expect(read.at(-1)).toBe(said);
    expect(await codeOf(recordApproval(trip.session(), approval, true))).toBe('approval_not_pending');
  });

  it('is stopped also where the cancel could not write to the thread', async () => {
    const trip = new Trip();
    await recordApproval(trip.session(), await trip.asks(), true);
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    trip.durable.threadWritesFail = true;
    await trip.cancel();
    trip.durable.threadWritesFail = false;
    expect(await trip.outcomes()).toEqual([]);

    expect((await trip.goesOn()).at(-1)).toBe(CANCELLED);
    expect(trip.ran).toEqual([]);
  });
});

describe('a call that a subagent of a plan step asked for', () => {
  it.each(PROMPTS)('does not start after the cancel (next message: "%s")', async (prompt) => {
    const trip = new Trip({ subagents: true });
    const approval = await trip.childAsks();
    await recordApproval(trip.child(), approval, true);

    await trip.cancel();
    const code = await codeOf(recordApproval(trip.child(), approval, true));
    const read = await trip.goesOn(trip.child(), prompt);

    expect(trip.ran).toEqual([]);
    expect(read.at(-1)).toBe(CANCELLED);
    expect(await trip.outcomes(trip.child())).toEqual([CANCELLED]);
    expect(code).toBe('approval_not_pending');
  });

  it('runs once with a yes given after the plan was done', async () => {
    const trip = new Trip({ subagents: true });
    const approval = await trip.childAsks();
    expect(await trip.advance()).toBe('done');

    await recordApproval(trip.child(), approval, true);
    await trip.goesOn(trip.child());
    await trip.goesOn(trip.child());

    expect(trip.ran).toEqual(['weather']);
  });

  it('does not start where a later turn of the subagent asked it while the plan was live', async () => {
    const trip = new Trip({ subagents: true });
    await trip.childAsks();
    trip.calls(['weather', { city: 'Rome' }]);
    await trip.runtime.send(trip.child(), 'And in Rome?');
    const [approval] = await trip.pending(trip.child());
    await recordApproval(trip.child(), approval!, true);

    await trip.storePlan((plan) => ({ ...plan, status: 'cancelled' }));

    expect((await trip.goesOn(trip.child())).at(-1)).toBe(CANCELLED);
    expect(trip.ran).toEqual([]);
  });

  it.each(['cancelled', 'done'])('is a call of its own once the plan is %s', async (ended) => {
    const trip = new Trip({ subagents: true });
    await trip.childAsks();
    await trip.storePlan((plan) => ({ ...plan, status: ended }));
    trip.calls(['weather', { city: 'Rome' }]);
    await trip.runtime.send(trip.child(), 'And in Rome?');
    const [approval] = await trip.pending(trip.child());
    await recordApproval(trip.child(), approval!, true);

    expect((await trip.goesOn(trip.child())).at(-1)).toBe('Sunny');
    expect(trip.ran).toEqual(['weather']);
  });

  it('does not start where an approved call started the subagent beside a new message', async () => {
    const trip = new Trip({ subagents: true, mode: { requires_approval: ['weather', 'research'] } });
    await trip.active();
    trip.calls(['research', { task: 'Find the weather.' }]);
    await trip.advance();
    const [start] = await trip.pending();
    await recordApproval(trip.session(), start!, true);
    trip.calls(['weather', { city: 'Paris' }]);
    trip.text();
    await trip.runtime.send(trip.session(), 'Something else.');
    const [asked] = await trip.pending(trip.child());
    await recordApproval(trip.child(), asked!, true);

    await trip.cancel();

    expect((await trip.goesOn(trip.child())).at(-1)).toBe(CANCELLED);
    expect(trip.ran).toEqual([]);
  });

  it('does not start with a new start of the subagent, which then does its new task', async () => {
    const trip = new Trip({ subagents: true });
    await recordApproval(trip.child(), await trip.childAsks(), true);
    await trip.cancel();
    trip.text('Child answer.');

    const result = await new SubagentRunner(trip.harness, trip.runtime)
      .run(trip.modes.resolve('chat').subagents.research!, trip.session(), RunContext.root('host', new RunBudget(8)), 'host', 'New task.');

    expect(trip.ran).toEqual([]);
    expect(result.text).toBe('Child answer.');
  });
});

describe('what the end of a plan does not stop', () => {
  it.each(['active', 'waiting', 'blocked', 'done'])('an approved call of a plan that is %s: it runs once', async (status) => {
    const trip = new Trip();
    await recordApproval(trip.session(), await trip.asks(), true);
    await trip.storePlan((plan) => ({ ...plan, status }));

    expect((await trip.goesOn()).at(-1)).toBe('Sunny');
    await trip.goesOn();
    expect(trip.ran).toEqual(['weather']);
  });

  it('a call asked for beside the report of the last step, once the plan is done: it runs once', async () => {
    const trip = new Trip();
    await trip.active();
    trip.calls(['weather', { city: 'Paris' }], ['plan_complete_step', { summary: 'Asked.' }]);
    await trip.advance();
    const [approval] = await trip.pending();
    await recordApproval(trip.session(), approval!, true);
    expect(await trip.advance()).toBe('done');
    expect(trip.ran).toEqual([]);

    await trip.goesOn();
    await trip.goesOn();

    expect(trip.ran).toEqual(['weather']);
  });

  it('the turn that is running: its calls that need nobody run', async () => {
    const trip = new Trip();
    await trip.active();
    trip.calls(['lookup', { q: 'a' }], ['lookup', { q: 'b' }]);
    trip.text();
    trip.onLookup = async () => { trip.onLookup = null; await trip.cancel(); };
    await trip.advance();

    expect(trip.ran).toEqual(['lookup', 'lookup']);
  });

  it.each(['beside the plan', 'after the cancel', 'in the next turn'])('a call an ordinary turn asked for %s', async (asked) => {
    const trip = new Trip();
    if (asked === 'beside the plan') {
      await trip.active();
      trip.calls(['weather', { city: 'Rome' }]);
      await trip.runtime.send(trip.session(), 'How is Rome?');
      await trip.cancel();
    } else {
      await trip.asks();
      await trip.cancel();
      // A turn that begins now knows of the cancel, with a message or without one.
      trip.calls(['weather', { city: 'Rome' }]);
      await trip.runtime.send(trip.session(), asked === 'after the cancel' ? 'How is Rome?' : '');
    }
    expect(trip.ran).toEqual([]);
    const [approval] = await trip.pending();
    await recordApproval(trip.session(), approval!, true);

    expect((await trip.goesOn()).at(-1)).toBe('Sunny');
    expect(trip.ran).toEqual(['weather']);
    expect((await trip.outcomes()).filter((text) => text !== 'Sunny')).toEqual(asked === 'beside the plan' ? [] : [CANCELLED]);
  });

  it('a call of the next plan', async () => {
    const trip = new Trip();
    await recordApproval(trip.session(), await trip.asks(), true);
    await trip.cancel();

    const second = await trip.asks();
    expect(trip.ran).toEqual([]);
    await recordApproval(trip.session(), second, true);

    expect((await trip.goesOn()).at(-1)).toBe('Sunny');
    expect(trip.ran).toEqual(['weather']);
  });
});

describe('the plan a question names', () => {
  it('is the plan and the step that asked', async () => {
    const trip = new Trip();
    await trip.asks();
    const plan = (await trip.durable.get(`${trip.session().key()}:plan`))!.plan as JsonObject;

    const row = (await trip.session().thread().readerRows()).find((one) => Array.isArray(one.tool_calls) && (one.tool_calls as JsonObject[]).some((call) => call.name === 'weather'));

    expect(row!.harness_asked_for_plan).toEqual([{ session: trip.session().key(), plan: plan.id, step: (plan.steps as JsonObject[])[0]!.id }]);
  });

  it('is not read from a row of the application', async () => {
    const trip = new Trip();
    await trip.session().thread().record([{ type: 'user', content: 'go' }, {
      type: 'assistant', content: '', tool_calls: [{ id: 'c1', name: 'weather', arguments: { city: 'Rome' } }],
      tool_approval_requests: [{ approval_id: 'apr_1', tool_call_id: 'c1' }], harness_asked_for_plan: [{ session: trip.session().key(), plan: 'gone', step: 's1' }],
    }]);

    expect((await trip.session().thread().readerRows()).some((row) => Object.hasOwn(row, 'harness_asked_for_plan'))).toBe(false);
  });
});

describe('a plan that cannot be read', () => {
  it.each(Array.from({ length: 12 }, (_, reads) => reads))('starts nothing and keeps the yes (reads before it fails: %i)', async (reads) => {
    const trip = new Trip();
    await recordApproval(trip.session(), await trip.asks(), true);
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});

    trip.durable.planReadsLeft = reads;
    trip.text();
    const failed = await trip.runtime.send(trip.session(), '').then(() => false, () => true);
    trip.durable.planReadsLeft = null;

    if (reads === 0) expect(trip.durable.planReadsFailed).toBeGreaterThan(0);
    if (failed) {
      // Nothing ran, and nothing is stored that would end the call.
      expect(trip.ran).toEqual([]);
      expect(await trip.outcomes()).toEqual([]);
    }
    await trip.goesOn();
    expect(trip.ran).toEqual(['weather']);
  });

  it('takes no yes, and the question stays', async () => {
    const trip = new Trip();
    const approval = await trip.asks();
    trip.durable.planReadsLeft = 0;

    const code = await codeOf(recordApproval(trip.session(), approval, true));
    trip.durable.planReadsLeft = null;

    expect(code).not.toBe('none');
    expect(await trip.pending()).toEqual([approval]);
    expect(trip.ran).toEqual([]);
  });
});

describe('the order of the locks: a plan, then a thread, then a lease', () => {
  const within = async <T>(work: Promise<T>): Promise<T> => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      return await Promise.race([work, new Promise<never>((_resolve, reject) => { timer = setTimeout(() => reject(new Error('Two workers wait for each other.')), LIMIT_MS); })]);
    } finally {
      clearTimeout(timer);
    }
  };
  const signal = (): { reached: Promise<void>; reach: () => void } => {
    let reach!: () => void;
    const reached = new Promise<void>((resolve) => { reach = resolve; });
    return { reached, reach };
  };

  /** Two workers on one plan whose step asked, with the yes stored. */
  const workers = async (): Promise<[Trip, Trip]> => {
    const one = new Trip();
    await recordApproval(one.session(), await one.asks(), true);
    return [one, new Trip({ stores: one })];
  };

  it('lets a call that is being stored as started run once while another worker cancels the plan', async () => {
    const [starts, cancels] = await workers();
    const [inside, asked] = [signal(), signal()];
    let armed = true;
    // The first worker stands inside both locks until the second asks for the plan's.
    starts.durable.taken = async (key, held) => {
      if (!armed || !isThread(key) || !held.some(isPlan)) return;
      armed = false;
      starts.durable.asked = (next) => { if (isPlan(next)) asked.reach(); };
      inside.reach();
      await asked.reached;
    };

    const turn = starts.goesOn();
    await within(inside.reached);
    const cancel = cancels.cancel();
    const [read] = await within(Promise.all([turn, cancel]));

    expect([...starts.ran, ...cancels.ran]).toEqual(['weather']);
    expect(read.at(-1)).toBe('Sunny');
    expect(await starts.outcomes()).toEqual(['Sunny']);
    expect(starts.durable.wrong).toEqual([]);
  });

  it('starts nothing while another worker is storing the cancel', async () => {
    const [starts, cancels] = await workers();
    const [inside, asked] = [signal(), signal()];
    let armed = true;
    // The second worker stands inside the plan's lock until the first asks for it.
    starts.durable.taken = async (key) => {
      if (!armed || !isPlan(key)) return;
      armed = false;
      starts.durable.asked = (next) => { if (isPlan(next)) asked.reach(); };
      inside.reach();
      await asked.reached;
    };

    const cancel = cancels.cancel();
    await within(inside.reached);
    const turn = starts.goesOn();
    const [read] = await within(Promise.all([turn, cancel]));

    expect([...starts.ran, ...cancels.ran]).toEqual([]);
    expect(read.at(-1)).toBe(CANCELLED);
    expect(await starts.outcomes()).toEqual([CANCELLED]);
    expect(starts.durable.wrong).toEqual([]);
  });

  it.each([false, true])('is kept by a whole plan, its approvals, its subagent and its cancel (the subagent asks: %s)', async (child) => {
    const trip = new Trip({ subagents: true });
    const session = child ? trip.child() : trip.session();
    await recordApproval(session, child ? await trip.childAsks() : await trip.asks(), true);
    await trip.goesOn(session);
    expect(trip.ran).toEqual(['weather']);
    trip.calls(['weather', { city: 'Rome' }]);
    await trip.runtime.send(session, 'And in Rome?');
    await trip.cancel();
    await trip.goesOn(session);

    // The start of the approved call took the thread's lock inside the plan's, and nothing took them the other way round.
    expect(trip.durable.inOrder).toBeGreaterThan(0);
    expect([...trip.durable.wrong, ...trip.ephemeral.wrong]).toEqual([]);
  });
});
