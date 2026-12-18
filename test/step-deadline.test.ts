import { mkdtemp } from 'node:fs/promises';
import { inspect } from 'node:util';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  FileSessionStore,
  HarnessError,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolRegistry,
  type HarnessEvent,
  type LlmRequest,
  type LlmResponse,
  type RuntimeConfig,
  type Session,
} from '../src/index.js';
import { stopCodeOf } from '../src/runtime.js';

/*
 * G-430: a per-step deadline, from the caller, else the run's remaining
 * maxSeconds. Every test reads what reached the CLIENT seam: the LlmRequest a
 * recording client was handed, entering at send()/sendStructured()/streamSteps().
 */

const done: LlmResponse = { text: 'done', finishReason: 'stop' };

// The run's clock (Date) is frozen, so setting up a session on a loaded
// machine never spends a run's maxSeconds before its step starts; the step
// deadline itself is a real timer, and fires on time.
beforeEach(() => { vi.useFakeTimers({ toFake: ['Date'] }); });
afterEach(() => { vi.useRealTimers(); });

function modes(chat: Record<string, unknown> = {}): ModeRegistry {
  return new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'Be brief.', tools: [], max_steps: 4, ...chat } } });
}

async function aSession(): Promise<Session> {
  const directory = await mkdtemp(join(tmpdir(), 'prism-harness-deadline-'));
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory) },
    stores: { ephemeral: 'memory', durable: 'files' },
  });
  const session = harness.for({ type: 'User', id: 1 }).session('deadline');
  await session.usingMode('chat');
  await session.usingProvider('anthropic');
  await session.usingModel('claude-sonnet-5-5');

  return session;
}

function recording(seen: LlmRequest[], answer: (request: LlmRequest) => Promise<LlmResponse> = async () => done) {
  return async (request: LlmRequest): Promise<LlmResponse> => {
    seen.push(request);
    return await answer(request);
  };
}

function runtime(client: (request: LlmRequest) => Promise<LlmResponse>, chat: Record<string, unknown> = {}, config?: RuntimeConfig, events?: HarnessEvents): AgentRuntime {
  return new AgentRuntime({ client, modes: modes(chat), tools: new ToolRegistry(), ...(config === undefined ? {} : { config }), ...(events === undefined ? {} : { events }) });
}

/** A client that streams: it rejects when aborted, with what it had received. */
function streamingUntilAborted(received: string) {
  return (request: LlmRequest): Promise<LlmResponse> => new Promise((_resolve, reject) => {
    request.signal?.addEventListener('abort', () => {
      reject(Object.assign(new Error('aborted'), { partialText: received }));
    });
  });
}

/** A client that ignores the signal and never answers. */
const hanging = (): Promise<LlmResponse> => new Promise(() => {});

describe('G-430 step deadline reaches the client', () => {
  it('passes a mode\'s step deadline, with an aborting signal, on send()', async () => {
    const seen: LlmRequest[] = [];
    const session = await aSession();
    await runtime(recording(seen), { step_deadline: 840 }).send(session, 'go');

    expect(seen).toHaveLength(1);
    expect(seen[0]!.stepDeadline).toBe(840);
    expect(seen[0]!.signal).toBeInstanceOf(AbortSignal);
    expect(seen[0]!.signal!.aborted).toBe(false);
  });

  it('takes the runtime config key on its own (no env exists in this port)', async () => {
    const seen: LlmRequest[] = [];
    const session = await aSession();
    await runtime(recording(seen, async () => ({ text: '{}', finishReason: 'stop', structured: {} })), {}, { step_deadline: 840.5 }).sendStructured(session, 'go', { type: 'object' });

    expect(seen[0]!.stepDeadline).toBe(840.5);
  });

  it('lets the per-call override outrank the mode, and the mode outrank the app', async () => {
    const seen: LlmRequest[] = [];
    const session = await aSession();
    const agent = runtime(recording(seen), { step_deadline: 200 }, { step_deadline: 100 });
    await agent.send(session, 'mode');
    await agent.send(session.withStepDeadline(300), 'call');
    await agent.send(session.withStepDeadline(null), 'mode again');
    await runtime(recording(seen), {}, { step_deadline: 100 }).send(session, 'app');

    expect(seen.map((request) => request.stepDeadline)).toEqual([200, 300, 200, 100]);
  });

  it('never lets a step outlive the run: 840 asked with 60 s left reaches the client as <= 60', async () => {
    const seen: LlmRequest[] = [];
    const session = (await aSession()).withStepDeadline(840);
    await runtime(recording(seen)).send(session, 'go', undefined, RunContext.root('time-root', new RunBudget(10, null, 60)));

    expect(seen[0]!.stepDeadline).toBeLessThanOrEqual(60);
    expect(seen[0]!.stepDeadline).toBeGreaterThan(55);
  });

  it('falls back to the run\'s remaining maxSeconds, held to one day', async () => {
    const seen: LlmRequest[] = [];
    const session = await aSession();
    await runtime(recording(seen)).send(session, 'go', undefined, RunContext.root('a', new RunBudget(10, null, 840)));
    await runtime(recording(seen)).send(session, 'go', undefined, RunContext.root('b', new RunBudget(10, null, 10_000_000)));

    expect(seen[0]!.stepDeadline).toBeLessThanOrEqual(840);
    expect(seen[0]!.stepDeadline).toBeGreaterThan(835);
    expect(seen[1]!.stepDeadline).toBe(86400);
  });

  it('sets nothing when there is no deadline and no time budget', async () => {
    const seen: LlmRequest[] = [];
    await runtime(recording(seen)).send(await aSession(), 'go');

    expect(Object.hasOwn(seen[0]!, 'stepDeadline')).toBe(false);
    expect(Object.hasOwn(seen[0]!, 'signal')).toBe(false);
  });

  it('gives every step of a multi-step run its own deadline', async () => {
    const seen: LlmRequest[] = [];
    let call = 0;
    const tools = new ToolRegistry().register({ name: 'echo', handle: () => 'ok' });
    const agent = new AgentRuntime({
      client: async (request) => {
        seen.push(request);
        return call++ < 2
          ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `c${call}`, name: 'echo', arguments: {} }] }
          : done;
      },
      modes: new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: '', tools: ['echo'], max_steps: 5, step_deadline: 120 } } }),
      tools,
    });
    await agent.send(await aSession(), 'go');

    expect(seen.map((request) => request.stepDeadline)).toEqual([120, 120, 120]);
    expect(new Set(seen.map((request) => request.signal)).size).toBe(3);
  });
});

describe('G-430 hostile values are refused before anything is sent', () => {
  it.each([
    ['huge', 1e9], ['one past a day', 86400.001], ['infinite', Infinity], ['negative infinite', -Infinity],
    ['not a number', NaN], ['zero', 0], ['negative zero', -0], ['negative', -1], ['below a millisecond', 0.0001],
  ])('refuses a %s per-call deadline', async (_label, value) => {
    const session = await aSession();
    expect(() => session.withStepDeadline(value)).toThrow(/step_deadline/);
  });

  it.each([
    ['a word', 'abc'], ['a numeric string', '840'], ['a bool', true], ['zero', 0], ['a list', [840]],
    ['NaN', NaN], ['infinite', Infinity], ['huge', 1e9], ['negative', -5],
  ])('refuses %s as a mode step_deadline, with no client call', async (_label, value) => {
    const seen: LlmRequest[] = [];
    const failure = await runtime(recording(seen), { step_deadline: value }).send(await aSession(), 'go').catch((error: unknown) => error);

    expect(failure).toBeInstanceOf(HarnessError);
    expect((failure as HarnessError).code).toBe('mode_malformed');
    expect((failure as HarnessError).message).toMatch(/step_deadline/);
    expect(seen).toHaveLength(0);
  });

  it.each([['a word', 'abc'], ['a bool', true], ['zero', 0], ['NaN', NaN], ['huge', 1e9]])(
    'refuses %s as the runtime or an agent step_deadline when the runtime is built',
    (_label, value) => {
      const config = { step_deadline: value } as unknown as RuntimeConfig;
      expect(() => new AgentRuntime({ client: hanging, modes: modes(), tools: new ToolRegistry(), config })).toThrow(/step_deadline/);
      expect(() => new AgentRuntime({ client: hanging, modes: modes(), tools: new ToolRegistry(), agents: { writer: config } })).toThrow(/step_deadline/);
    },
  );
});

describe('G-430 when the deadline passes', () => {
  it('ends a run whose remaining maxSeconds ran out mid-step EXACTLY as a spent time budget, with the partial text', async () => {
    const events: HarnessEvent[] = [];
    const bus = new HarnessEvents();
    bus.listen((event) => events.push(event));
    const session = (await aSession()).withStepDeadline(840);
    const seen: LlmRequest[] = [];
    const run = RunContext.root('time-root', new RunBudget(10, null, 2));

    const response = await runtime(recording(seen, streamingUntilAborted('The answer so far')), {}, undefined, bus)
      .send(session, 'go', undefined, run);

    // The step was actually sent, cut to the run's remaining time.
    expect(seen).toHaveLength(1);
    expect(seen[0]!.stepDeadline).toBeLessThan(840);
    expect(response.finishReason).toBe('budget_exhausted');
    expect(response.stoppedBecause).toMatch(/^time budget exhausted \(/);
    expect(stopCodeOf(response)).toBe('time');
    expect(response.partialText).toBe('The answer so far');
    // Ran until stopped: counted, and charged as unmetered so a cost cap fails closed.
    expect(run.ledger.steps).toBe(1);
    expect(run.ledger.unmeteredRuns).toBe(1);
    expect(events.filter((event) => event.type === 'run.finished')).toHaveLength(1);
    expect(events.some((event) => event.type === 'run.failed')).toBe(false);
    // Never recorded as an answer that would replay as finished.
    expect((await session.thread().messages()).some((m) => m.message.type === 'assistant')).toBe(false);
  });

  it('names the time stop, not the step cap, when the run-bound step was the last one allowed', async () => {
    const response = await runtime(streamingUntilAborted('so far'))
      .send((await aSession()).withStepDeadline(840), 'go', undefined, RunContext.root('last', new RunBudget(1, null, 1)));

    expect(response.finishReason).toBe('budget_exhausted');
    expect(response.stoppedBecause).toMatch(/^time budget exhausted \(/);
    expect(stopCodeOf(response)).toBe('time');
  });

  it('keeps the time stop and the partial text through sendStructured()', async () => {
    const response = await runtime(streamingUntilAborted('{"half":'))
      .sendStructured((await aSession()).withStepDeadline(840), 'go', { type: 'object' }, undefined, RunContext.root('shaped', new RunBudget(10, null, 1)));

    expect(response.finishReason).toBe('budget_exhausted');
    expect(response.structured).toBeNull();
    expect(stopCodeOf(response)).toBe('time');
    expect(response.partialText).toBe('{"half":');
  });

  it('matches the between-steps time check: the same finish reason, stop and event', async () => {
    const events: HarnessEvent[] = [];
    const bus = new HarnessEvents();
    bus.listen((event) => events.push(event));
    const seen: LlmRequest[] = [];
    const response = await runtime(recording(seen), {}, undefined, bus)
      .send(await aSession(), 'go', undefined, RunContext.root('spent-root', new RunBudget(10, null, 0)));

    expect(seen).toHaveLength(0);
    expect(response.finishReason).toBe('budget_exhausted');
    expect(response.stoppedBecause).toMatch(/^time budget exhausted \(/);
    expect(stopCodeOf(response)).toBe('time');
    expect(Object.hasOwn(response, 'partialText')).toBe(false);
    expect(events.filter((event) => event.type === 'run.finished')).toHaveLength(1);
  });

  it('ends a step whose OWN deadline ran out with step_deadline_exceeded and the partial text', async () => {
    const session = (await aSession()).withStepDeadline(0.05);
    const run = RunContext.root('own-root', new RunBudget(10, null, 3600));
    const failure = await runtime(streamingUntilAborted('partial text'))
      .send(session, 'go', undefined, run)
      .catch((error: unknown) => error);

    expect(run.ledger.unmeteredRuns).toBe(1);

    expect(failure).toBeInstanceOf(HarnessError);
    expect((failure as HarnessError).code).toBe('step_deadline_exceeded');
    expect((failure as HarnessError).partialText).toBe('partial text');
    expect((await session.thread().messages()).some((m) => m.message.type === 'assistant')).toBe(false);
  });

  it('stops a client that ignores the signal, and reports no partial text it never had', async () => {
    const session = (await aSession()).withStepDeadline(0.05);
    const started = performance.now();
    const failure = await runtime(hanging).send(session, 'go').catch((error: unknown) => error);

    expect((failure as HarnessError).code).toBe('step_deadline_exceeded');
    expect((failure as HarnessError).partialText).toBeNull();
    expect(performance.now() - started).toBeLessThan(5000);
  });

  it('drops an answer that arrives after the deadline, never recording it', async () => {
    const session = (await aSession()).withStepDeadline(0.05);
    const late = (): Promise<LlmResponse> => new Promise((resolve) => setTimeout(() => resolve({ text: 'too late', finishReason: 'stop' }), 300));
    const failure = await runtime(late).send(session, 'go').catch((error: unknown) => error);
    await new Promise((resolve) => setTimeout(resolve, 400));

    expect((failure as HarnessError).code).toBe('step_deadline_exceeded');
    expect((await session.thread().messages()).some((m) => m.message.type === 'assistant')).toBe(false);
  });

  it('leaves a client failure before the deadline as it was', async () => {
    const session = (await aSession()).withStepDeadline(120);
    const failure = await runtime(async () => { throw new Error('provider down'); }).send(session, 'go').catch((error: unknown) => error);

    expect(failure).not.toBeInstanceOf(HarnessError);
    expect((failure as Error).message).toBe('provider down');
  });
});

describe('G-430 which limit bound the step', () => {
  it('labels a step the one-day cap bound as the step\'s own, and a step the run\'s time bound as the run\'s', async () => {
    const { stepDeadlineFor } = await import('../src/step-deadline.js');
    const huge = stepDeadlineFor(null, RunContext.root('cap', new RunBudget(10, null, 10_000_000)));
    const short = stepDeadlineFor(840, RunContext.root('short', new RunBudget(10, null, 60)));
    const own = stepDeadlineFor(30, RunContext.root('own', new RunBudget(10, null, 60)));

    expect(huge).toEqual({ seconds: 86400, bound: 'step' });
    expect(short?.bound).toBe('run');
    expect(own).toEqual({ seconds: 30, bound: 'step' });
  });
});

/** A client that, when the deadline aborts it, settles with `settle`. */
function onAbort(settle: (resolve: (r: LlmResponse) => void, reject: (e: unknown) => void) => void) {
  return (request: LlmRequest): Promise<LlmResponse> => new Promise((resolve, reject) => {
    request.signal?.addEventListener('abort', () => { settle(resolve, reject); });
  });
}

class AuthFailure extends Error {}
class ProviderTimeout extends Error {
  override name = 'TimeoutError';
}

describe('G-430 only a deadline is relabelled', () => {
  it.each([[840, 'run-bound', 2], [0.05, 'step-bound', 3600]] as const)(
    'fails the run on a late failure that is not the deadline (%s %s)',
    async (requested, _label, maxSeconds) => {
      const events: HarnessEvent[] = [];
      const bus = new HarnessEvents();
      bus.listen((event) => events.push(event));
      const session = (await aSession()).withStepDeadline(requested);

      const failure = await runtime(onAbort((_resolve, reject) => { reject(new AuthFailure('401 invalid key')); }), {}, undefined, bus)
        .send(session, 'go', undefined, RunContext.root('late-401', new RunBudget(10, null, maxSeconds)))
        .catch((error: unknown) => error);

      expect(failure).toBeInstanceOf(AuthFailure);
      expect(events.some((event) => event.type === 'run.failed')).toBe(true);
      expect(events.some((event) => event.type === 'run.finished')).toBe(false);
      const run = await session.run();
      expect(run?.status).toBe('failed');
      expect(String(run?.failure)).toContain('AuthFailure');
      expect(run !== null && Object.hasOwn(run, 'deadline_failure')).toBe(false);
    },
  );

  it('recognises a TimeoutError, and one along the cause chain', async () => {
    for (const error of [new ProviderTimeout('timed out'), new Error('wrapped', { cause: new DOMException('timed out', 'TimeoutError') })]) {
      const failure = await runtime(onAbort((_resolve, reject) => { reject(error); }))
        .send((await aSession()).withStepDeadline(0.05), 'go', undefined, RunContext.root('t', new RunBudget(10, null, 3600)))
        .catch((caught: unknown) => caught);
      expect((failure as HarnessError).code).toBe('step_deadline_exceeded');
    }
  });

  it('records the replaced error\'s class on the run row and in a warning, never its message', async () => {
    const secret = 'provider body with a key sk-123';
    const warnings: string[] = [];
    const original = console.warn;
    console.warn = (...args: unknown[]) => { warnings.push(args.map(String).join(' ')); };
    try {
      const runBound = (await aSession()).withStepDeadline(840);
      await runtime(onAbort((_resolve, reject) => { reject(new ProviderTimeout(secret)); }))
        .send(runBound, 'go', undefined, RunContext.root('rb', new RunBudget(10, null, 1)));
      const stepBound = (await aSession()).withStepDeadline(0.05);
      await runtime(onAbort((_resolve, reject) => { reject(new ProviderTimeout(secret)); }))
        .send(stepBound, 'go', undefined, RunContext.root('sb', new RunBudget(10, null, 3600)))
        .catch(() => undefined);

      for (const [session, status] of [[runBound, 'completed'], [stepBound, 'failed']] as const) {
        const run = await session.run();
        expect(run?.status).toBe(status);
        expect(run?.deadline_failure).toBe('ProviderTimeout');
        expect(JSON.stringify(run)).not.toContain(secret);
      }
      expect(warnings.join('\n')).toContain('ProviderTimeout');
      expect(warnings.join('\n')).not.toContain(secret);
    } finally {
      console.warn = original;
    }
  });

  it('refuses a value past a double\'s range as malformed, everywhere', async () => {
    const huge = Number('1e400');
    const session = await aSession();
    expect(() => session.withStepDeadline(huge)).toThrow(RangeError);
    expect(() => session.withStepDeadline(10n ** 400n as unknown as number)).toThrow(TypeError);
    expect(() => runtime(hanging, {}, { step_deadline: huge })).toThrow(/step_deadline/);
    const seen: LlmRequest[] = [];
    const failure = await runtime(recording(seen), { step_deadline: 10n ** 400n }).send(await aSession(), 'go').catch((error: unknown) => error);
    expect((failure as HarnessError).code).toBe('mode_malformed');
    expect(seen).toHaveLength(0);
  });
});

describe('G-430 a late answer\'s reported cost is charged (cross-language ruling)', () => {
  it('charges the cost a late answer reports, and treats one with none as unmetered', async () => {
    // A cost that is not a finite number is no cost at all: unmetered, never 0.
    for (const [cost, metered] of [[0.25, true], [null, false], [Number.NaN, false], [Infinity, false], [-Infinity, false]] as const) {
      const run = RunContext.root('late', new RunBudget(10, 5, 3600));
      const failure = await runtime(onAbort((resolve) => { resolve({ text: 'too late', finishReason: 'stop', costUsd: cost }); }))
        .send((await aSession()).withStepDeadline(0.05), 'go', undefined, run)
        .catch((error: unknown) => error);

      expect((failure as HarnessError).code).toBe('step_deadline_exceeded');
      expect((failure as HarnessError).deadlineFailure).toBe('late answer');
      expect(run.ledger.unmeteredRuns).toBe(metered ? 0 : 1);
      expect(run.ledger.costUsd).toBe(metered ? 0.25 : 0);
    }
  });
});

describe('G-430 end to end: a subagent child stopped by its deadline', () => {
  it.each([[0.05, 'step-bound', 3600], [840, 'run-bound', 3]] as const)(
    'never hands the parent its partial text, and the cost cap fails closed (%s %s)',
    async (childDeadline, _label, maxSeconds) => {
      const secret = 'PARTIAL-CHILD-TEXT';
      const parentRequests: LlmRequest[] = [];
      const childRequests: LlmRequest[] = [];
      const client = async (request: LlmRequest): Promise<LlmResponse> => {
        if (request.systemPrompt.startsWith('You research.')) {
          childRequests.push(request);
          return await streamingUntilAborted(secret)(request);
        }
        parentRequests.push(request);
        return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `c${parentRequests.length}`, name: 'researcher', arguments: { task: 'dig' } }], costUsd: 0.01 };
      };
      const registry = new ModeRegistry({
        default: 'parent',
        modes: {
          parent: { system_prompt: 'You delegate.', tools: ['researcher'], max_steps: 8, subagents: { researcher: { mode: 'child', max_steps: 2 } } },
          child: { system_prompt: 'You research.', tools: [], max_steps: 2 },
        },
      });
      const tools = new ToolRegistry();
      const agentRuntime = new AgentRuntime({ client, modes: registry, tools, config: { step_deadline: childDeadline } });
      const directory = await mkdtemp(join(tmpdir(), 'prism-harness-deadline-sub-'));
      const harness = new PrismHarness({
        drivers: { memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory) },
        stores: { ephemeral: 'memory', durable: 'files' },
        runtime: agentRuntime,
      });
      const parent = harness.for({ type: 'User', id: 1 }).session('support');
      await parent.usingMode('parent');
      await parent.usingProvider('anthropic');
      await parent.usingModel('claude-sonnet-5-5');
      // The run's own time (3 s) binds the child's 840 s ask; 0.05 s is the child's own.
      const run = RunContext.root('tree', new RunBudget(8, 1, maxSeconds));
      const subagent = registry.resolve('parent').subagents.researcher!;
      tools.registerFactory('researcher', (session) => new SubagentRunner(harness, agentRuntime).tool(subagent, session, run, 'tree'));

      const response = await agentRuntime.send(parent, 'go', undefined, run);

      // The child really ran, and its one step was the one stopped.
      expect(childRequests).toHaveLength(1);
      const rows = await parent.thread().messages();
      expect(rows.some((m) => m.message.type === 'tool_result')).toBe(true);
      expect(JSON.stringify(rows.map((m) => m.message))).not.toContain(secret);
      expect(JSON.stringify(parentRequests.map((r) => r.messages))).not.toContain(secret);
      expect(run.ledger.unmeteredRuns).toBeGreaterThanOrEqual(1);
      expect(response.finishReason).toBe('budget_exhausted');
      expect(stopCodeOf(response)).toBe('cost_unenforceable');
      expect(parentRequests).toHaveLength(1);
    },
  );
});

describe('G-430 review round 3', () => {
  it('keeps only the cost of a refused late answer: its text and tool calls never ride on the error', async () => {
    const run = RunContext.root('late-leak', new RunBudget(10, 5, 3600));
    const failure = await runtime(onAbort((resolve) => {
      resolve({ text: 'LATE-SECRET-TEXT', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'LATE-SECRET-TOOL', arguments: { q: 'LATE-SECRET-ARG' } }], costUsd: 0.25 });
    }))
      .send((await aSession()).withStepDeadline(0.05), 'go', undefined, run)
      .catch((error: unknown) => error);

    expect((failure as HarnessError).code).toBe('step_deadline_exceeded');
    const shown = inspect(failure, { depth: 20, showHidden: true });
    expect(shown).not.toContain('LATE-SECRET-TEXT');
    expect(shown).not.toContain('LATE-SECRET-TOOL');
    expect(shown).not.toContain('LATE-SECRET-ARG');
    expect(run.ledger.costUsd).toBe(0.25);
  });

  it('accepts a client that returns a plain value rather than a promise', async () => {
    const plain = ((_request: LlmRequest) => done) as unknown as (request: LlmRequest) => Promise<LlmResponse>;
    const response = await runtime(plain).send((await aSession()).withStepDeadline(30), 'go');

    expect(response.text).toBe('done');
  });

  it('leaves a late failure whose cause getter throws as the client\'s own failure', async () => {
    const hostile = new AuthFailure('401');
    Object.defineProperty(hostile, 'cause', { get() { throw new Error('hostile getter'); } });
    const failure = await runtime(onAbort((_resolve, reject) => { reject(hostile); }))
      .send((await aSession()).withStepDeadline(0.05), 'go', undefined, RunContext.root('hostile', new RunBudget(10, null, 3600)))
      .catch((error: unknown) => error);

    expect(failure).toBe(hostile);
  });

  it('ends the cause walk on a cycle: a non-deadline cycle stays a failure, a timeout in it is the deadline', async () => {
    const a = new AuthFailure('a');
    const b = new AuthFailure('b');
    Object.assign(a, { cause: b });
    Object.assign(b, { cause: a });
    const plainCycle = await runtime(onAbort((_resolve, reject) => { reject(a); }))
      .send((await aSession()).withStepDeadline(0.05), 'go', undefined, RunContext.root('cycle', new RunBudget(10, null, 3600)))
      .catch((error: unknown) => error);
    expect(plainCycle).toBe(a);

    const c = new AuthFailure('c');
    const timeout = new ProviderTimeout('t');
    Object.assign(c, { cause: timeout });
    Object.assign(timeout, { cause: c });
    const timedCycle = await runtime(onAbort((_resolve, reject) => { reject(c); }))
      .send((await aSession()).withStepDeadline(0.05), 'go', undefined, RunContext.root('cycle-t', new RunBudget(10, null, 3600)))
      .catch((error: unknown) => error);
    expect((timedCycle as HarnessError).code).toBe('step_deadline_exceeded');
  });
});

describe('G-430 review round 4: nothing a client builds steers the classification', () => {
  it('leaves a late failure whose prototype trap throws as the client\'s own', async () => {
    const hostile = new Proxy(new AuthFailure('401'), {
      getPrototypeOf() { throw new Error('hostile trap'); },
    });
    const failure = await runtime(onAbort((_resolve, reject) => { reject(hostile); }))
      .send((await aSession()).withStepDeadline(0.05), 'go', undefined, RunContext.root('proxy', new RunBudget(10, null, 3600)))
      .catch((error: unknown) => error);

    expect(failure).toBe(hostile);
  });

  it('puts no label on the run row for a step deadline error the client forged', async () => {
    const forged = HarnessError.stepDeadlineExceeded(30, null, null, 'FORGED<label>');
    const session = await aSession();
    const failure = await runtime(async () => { throw forged; })
      .send(session, 'go')
      .catch((error: unknown) => error);

    expect(failure).toBe(forged);
    const run = await session.run();
    expect(run?.status).toBe('failed');
    expect(run !== null && Object.hasOwn(run, 'deadline_failure')).toBe(false);
    expect(JSON.stringify(run)).not.toContain('FORGED');
  });
});

describe('G-430 review round 5', () => {
  it('labels only the row of the run that stopped: its error rethrown by another run labels nothing', async () => {
    const first = await aSession();
    const stopped = await runtime(hanging).send(first.withStepDeadline(0.05), 'go').catch((error: unknown) => error);
    expect((stopped as HarnessError).code).toBe('step_deadline_exceeded');
    expect((await first.run())?.deadline_failure).toBe('DOMException');

    // A second run, with no deadline at all, whose client rethrows that same error.
    const second = await aSession();
    const failure = await runtime(async () => { throw stopped; }).send(second, 'go').catch((error: unknown) => error);

    expect(failure).toBe(stopped);
    const row = await second.run();
    expect(row?.status).toBe('failed');
    expect(row !== null && Object.hasOwn(row, 'deadline_failure')).toBe(false);
  });
});

describe('G-430 review round 6', () => {
  it('shrinks each later step\'s deadline by the run time spent before it, and the run binds it once less is left', async () => {
    const seen: LlmRequest[] = [];
    let call = 0;
    // Each tool run spends run time: 200 s, then 50 s.
    const spent = [200, 50];
    const tools = new ToolRegistry().register({ name: 'slow', handle: () => { vi.setSystemTime(Date.now() + spent.shift()! * 1000); return 'ok'; } });
    const agent = new AgentRuntime({
      client: async (request) => {
        seen.push(request);
        return call++ < 2
          ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `c${call}`, name: 'slow', arguments: {} }] }
          : done;
      },
      modes: new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: '', tools: ['slow'], max_steps: 5, step_deadline: 120 } } }),
      tools,
    });
    await agent.send(await aSession(), 'go', undefined, RunContext.root('shrink', new RunBudget(10, null, 300)));

    // 120 of the 300 s asked; then 100 left (the run binds); then 50 left.
    expect(seen.map((request) => request.stepDeadline)).toEqual([120, 100, 50]);
  });

  it('labels a relabelled HarnessError by its class alone, as Python does: never a code the client chose', async () => {
    const forged = Object.assign(new HarnessError('budget_unpriced', 'not ours'), { name: 'AbortError' });
    const session = (await aSession()).withStepDeadline(0.05);
    const failure = await runtime(onAbort((_resolve, reject) => { reject(forged); })).send(session, 'go').catch((error: unknown) => error);

    expect((failure as HarnessError).code).toBe('step_deadline_exceeded');
    expect((await session.run())?.deadline_failure).toBe('HarnessError');
  });
});

describe('G-430 an on-time answer\'s cost (parity with Python)', () => {
  it.each([
    ['NaN', Number.NaN], ['Infinity', Infinity], ['-Infinity', -Infinity], ['a bigint', 10n ** 400n], ['a bool', true], ['a string', '0.1'],
  ] as const)('charges an on-time cost that is %s as unmetered', async (_label, cost) => {
    const run = RunContext.root('on-time-cost', new RunBudget(10, 1, null));
    const response = await runtime(async () => ({ text: 'done', finishReason: 'stop', costUsd: cost as unknown as number }))
      .send(await aSession(), 'go', undefined, run);

    expect(response.text).toBe('done');
    expect(run.ledger.unmeteredRuns).toBe(1);
    expect(run.ledger.costUsd).toBe(0);
  });

  it('charges an on-time cost whose getter throws as unmetered, and the run still answers', async () => {
    const run = RunContext.root('on-time-getter', new RunBudget(10, 1, null));
    const answer = { text: 'done', finishReason: 'stop', get costUsd(): number { throw new Error('hostile'); } } as LlmResponse;
    const response = await runtime(async () => answer).send(await aSession(), 'go', undefined, run);

    expect(response.text).toBe('done');
    expect(run.ledger.unmeteredRuns).toBe(1);
  });

  it('charges a finite on-time cost as it is', async () => {
    const run = RunContext.root('on-time-ok', new RunBudget(10, 1, null));
    await runtime(async () => ({ text: 'done', finishReason: 'stop', costUsd: 0.25 })).send(await aSession(), 'go', undefined, run);

    expect(run.ledger.unmeteredRuns).toBe(0);
    expect(run.ledger.costUsd).toBe(0.25);
  });
});

/*
 * A run whose session lease another worker took while its step was in flight
 * writes no end and announces none, whether the step's own deadline or the
 * run's time stopped it, or the client simply failed. The caller gets the
 * lease loss. Entered as the real caller enters: the client, mid-step, lets a
 * second worker on the same session take the lease (a new token).
 */
describe('a step stopped after the run lost its session lease', () => {
  async function twoWorkers(): Promise<{ session: Session; other: Session }> {
    const directory = await mkdtemp(join(tmpdir(), 'prism-harness-deadline-lease-'));
    const harness = new PrismHarness({
      drivers: { memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory) },
      stores: { ephemeral: 'memory', durable: 'files' },
    });
    const session = harness.for({ type: 'User', id: 1 }).session('deadline');
    await session.usingMode('chat');
    await session.usingProvider('anthropic');
    await session.usingModel('claude-sonnet-5-5');

    return { session, other: harness.for({ type: 'User', id: 1 }).session('deadline') };
  }

  /** Another worker takes the session's lease (every entry of the run's has lapsed by its clock). */
  async function takeOver(other: Session): Promise<void> {
    await other.takeRunLease('run_other_worker', 5, Math.floor(Date.now() / 1000) + 3600, false);
  }

  function taking(other: Session, then: (request: LlmRequest) => Promise<LlmResponse>) {
    return async (request: LlmRequest): Promise<LlmResponse> => {
      await takeOver(other);
      return await then(request);
    };
  }

  function listening(): { bus: HarnessEvents; names: () => string[] } {
    const events: HarnessEvent[] = [];
    const bus = new HarnessEvents();
    bus.listen((event) => events.push(event));
    return { bus, names: () => events.map((event) => event.type) };
  }

  async function expectNothingLanded(session: Session, names: string[]): Promise<void> {
    expect(names).not.toContain('run.failed');
    expect(names).not.toContain('run.finished');
    expect(names).not.toContain('run.cancelled');
    const run = await session.run();
    expect(run?.status).toBe('running');
    expect(run !== null && Object.hasOwn(run, 'deadline_failure')).toBe(false);
    expect(run !== null && Object.hasOwn(run, 'failure')).toBe(false);
    expect((await session.thread().messages()).some((m) => m.message.type === 'assistant')).toBe(false);
  }

  it.each([
    ['a client that hangs', () => hanging()],
    ['a client that streams, then rejects', streamingUntilAborted('partial text')],
  ] as const)('reports the lease loss for a step-bound stop of %s, landing nothing', async (_label, client) => {
    const { session, other } = await twoWorkers();
    const { bus, names } = listening();
    const failure = await runtime(taking(other, client as (request: LlmRequest) => Promise<LlmResponse>), {}, undefined, bus)
      .send(session.withStepDeadline(0.05), 'go', undefined, RunContext.root('lost-step', new RunBudget(10, null, 3600)))
      .catch((error: unknown) => error);

    expect(HarnessError.isLeaseLost(failure)).toBe(true);
    expect((failure as HarnessError).code).toBe('session_lock_lost');
    await expectNothingLanded(session, names());
  });

  it('reports the lease loss for a run-bound stop, landing nothing', async () => {
    const { session, other } = await twoWorkers();
    const { bus, names } = listening();
    const failure = await runtime(taking(other, streamingUntilAborted('partial text')), {}, undefined, bus)
      .send(session.withStepDeadline(840), 'go', undefined, RunContext.root('lost-run', new RunBudget(10, null, 1)))
      .catch((error: unknown) => error);

    expect(HarnessError.isLeaseLost(failure)).toBe(true);
    expect((failure as HarnessError).code).toBe('session_lock_lost');
    await expectNothingLanded(session, names());
  });

  it('reports the lease loss for an ordinary client failure, landing nothing', async () => {
    const { session, other } = await twoWorkers();
    const { bus, names } = listening();
    const failure = await runtime(taking(other, async () => { throw new Error('provider down'); }), {}, undefined, bus)
      .send(session, 'go')
      .catch((error: unknown) => error);

    expect(HarnessError.isLeaseLost(failure)).toBe(true);
    expect((failure as HarnessError).code).toBe('session_lock_lost');
    await expectNothingLanded(session, names());
  });

  it('still fails a run that holds its lease: run.failed and step_deadline_exceeded, as before', async () => {
    const { session } = await twoWorkers();
    const { bus, names } = listening();
    const failure = await runtime(hanging, {}, undefined, bus)
      .send(session.withStepDeadline(0.05), 'go', undefined, RunContext.root('held', new RunBudget(10, null, 3600)))
      .catch((error: unknown) => error);

    expect((failure as HarnessError).code).toBe('step_deadline_exceeded');
    expect(names()).toContain('run.failed');
    const run = await session.run();
    expect(run?.status).toBe('failed');
    expect(run?.deadline_failure).toBe('DOMException');
  });

  it('still fails a run that holds its lease on an ordinary client failure', async () => {
    const { session } = await twoWorkers();
    const { bus, names } = listening();
    const failure = await runtime(async () => { throw new Error('provider down'); }, {}, undefined, bus)
      .send(session, 'go')
      .catch((error: unknown) => error);

    expect((failure as Error).message).toBe('provider down');
    expect(names()).toContain('run.failed');
    expect((await session.run())?.status).toBe('failed');
  });
});

/*
 * Only the harness's OWN lease loss turns a refused end into a lease loss. A
 * store (or anything under failRun) that throws a HarnessError it built with
 * the same code is an ordinary write failure: the run still announces
 * run.failed, and the caller still gets the step's own failure. The lookalike
 * is built from the public API, as a host's store could build it.
 */
describe('a failed run whose end write throws a lookalike lease loss', () => {
  /** A memory store whose write of a failed run row throws HarnessError('session_lock_lost'), not the harness's own. */
  class LookalikeOnFailedRow extends MemorySessionStore {
    thrown: unknown = null;

    override async putIfLease(key: string, payload: Parameters<MemorySessionStore['putIfLease']>[1], leaseKey: string, token: string, ttlSeconds: number | null = null): Promise<boolean> {
      const run = (payload as { run?: { status?: unknown } }).run;
      if (run?.status === 'failed') {
        this.thrown = new HarnessError('session_lock_lost', 'session_lock_lost: the harness run no longer owns the session lock.');
        throw this.thrown;
      }

      return await super.putIfLease(key, payload, leaseKey, token, ttlSeconds);
    }
  }

  async function lookalikeSession(): Promise<{ session: Session; store: LookalikeOnFailedRow }> {
    const directory = await mkdtemp(join(tmpdir(), 'prism-harness-deadline-lookalike-'));
    const store = new LookalikeOnFailedRow();
    const harness = new PrismHarness({
      drivers: { memory: () => store, files: () => new FileSessionStore(directory) },
      stores: { ephemeral: 'memory', durable: 'files' },
    });
    const session = harness.for({ type: 'User', id: 1 }).session('deadline');
    await session.usingMode('chat');
    await session.usingProvider('anthropic');
    await session.usingModel('claude-sonnet-5-5');

    return { session, store };
  }

  function listening(): { bus: HarnessEvents; names: () => string[] } {
    const events: HarnessEvent[] = [];
    const bus = new HarnessEvents();
    bus.listen((event) => events.push(event));
    return { bus, names: () => events.map((event) => event.type) };
  }

  it('announces run.failed and rethrows step_deadline_exceeded for a deadline stop', async () => {
    const { session, store } = await lookalikeSession();
    const { bus, names } = listening();
    const failure = await runtime(hanging, {}, undefined, bus)
      .send(session.withStepDeadline(0.05), 'go', undefined, RunContext.root('lookalike-deadline', new RunBudget(10, null, 3600)))
      .catch((error: unknown) => error);

    expect(store.thrown).not.toBeNull();
    expect(HarnessError.isLeaseLost(store.thrown)).toBe(false);
    expect(failure).not.toBe(store.thrown);
    expect((failure as HarnessError).code).toBe('step_deadline_exceeded');
    expect(names()).toContain('run.failed');
  });

  it('announces run.failed and rethrows the client\'s own error for an ordinary client failure', async () => {
    const { session, store } = await lookalikeSession();
    const { bus, names } = listening();
    const failure = await runtime(async () => { throw new Error('provider down'); }, {}, undefined, bus)
      .send(session, 'go')
      .catch((error: unknown) => error);

    expect(store.thrown).not.toBeNull();
    expect(failure).not.toBe(store.thrown);
    expect((failure as Error).message).toBe('provider down');
    expect(names()).toContain('run.failed');
  });
});
