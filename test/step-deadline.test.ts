import { mkdtemp } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { describe, expect, it } from 'vitest';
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
    const started = Date.now();
    const failure = await runtime(hanging).send(session, 'go').catch((error: unknown) => error);

    expect((failure as HarnessError).code).toBe('step_deadline_exceeded');
    expect((failure as HarnessError).partialText).toBeNull();
    expect(Date.now() - started).toBeLessThan(5000);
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
