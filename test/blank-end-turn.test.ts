import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  BlankTurns,
  HarnessError,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  RunOutcome,
  ToolRegistry,
  type AgentResponse,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type RunStep,
  type Session,
} from '../src/index.js';
import { stopCodeOf } from '../src/runtime.js';

// G-391.3: a blank end_turn. A provider can end a step cleanly with nothing in
// it (no text a person can see, no tool call), most often straight after tool
// results. Before this the run completed as `stop` with an empty answer:
// silent success. Ported from the PHP reference's tests/BlankEndTurnTest.php
// (prism-harness#173); every run here enters at the public AgentRuntime API
// (send, sendStructured, streamSteps) with a scripted LlmClient.

class DurableMemoryStore extends MemorySessionStore {
  override durability(): Durability {
    return 'durable';
  }
}

interface Rig {
  session: Session;
  ephemeral: MemorySessionStore;
  harness: PrismHarness;
}

async function rig(): Promise<Rig> {
  const ephemeral = new MemorySessionStore();
  const durable = new DurableMemoryStore();
  const harness = new PrismHarness({
    drivers: { memory: () => ephemeral, durable: () => durable },
    stores: { ephemeral: 'memory', durable: 'durable' },
  });

  return { session: await sessionOf(harness), ephemeral, harness };
}

async function sessionOf(harness: PrismHarness): Promise<Session> {
  const session = harness.for({ type: 'User', id: 1 }).session('chat');
  await session.usingMode('chat');
  await session.usingProvider('anthropic');
  await session.usingModel('claude-sonnet-5-5');

  return session;
}

function modes(extra: Partial<ModeConfig> & Record<string, unknown> = {}): ModeRegistry {
  return new ModeRegistry({
    default: 'chat',
    modes: { chat: { system_prompt: 'Be brief.', tools: ['lookup'], max_steps: 8, ...extra } as ModeConfig },
  });
}

const TOOL: LlmResponse = { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'toolu_1', name: 'lookup', arguments: { q: 'paris' } }] };
const BLANK: LlmResponse = { text: '', finishReason: 'stop' };
const THINKING_ONLY: LlmResponse = { text: '', finishReason: 'stop', additionalContent: { thinking: '', thinking_signature: 'sig-blank-1' } };
const text = (value = 'It is 18C in Paris.'): LlmResponse => ({ text: value, finishReason: 'stop' });

interface Script {
  client: (request: LlmRequest) => Promise<LlmResponse>;
  requests: LlmRequest[];
}

/** Each reply once, in order; `onRequest` sees each request's 1-based index first. */
function queue(replies: LlmResponse[], onRequest?: (index: number) => void): Script {
  const requests: LlmRequest[] = [];
  const left = [...replies];

  return {
    requests,
    client: async (request) => {
      requests.push({ ...request, messages: structuredClone(request.messages) as JsonObject[] });
      onRequest?.(requests.length);
      const reply = left.shift();
      if (reply === undefined) throw new Error(`No reply queued for request ${requests.length}`);

      return reply;
    },
  };
}

interface World {
  runtime: AgentRuntime;
  seen: HarnessEvent[];
  ran: () => number;
}

function world(script: Script, mode: ModeRegistry = modes(), options: { stepEvents?: boolean; events?: HarnessEvents } = {}): World {
  const events = options.events ?? new HarnessEvents();
  const seen: HarnessEvent[] = [];
  events.listen((event) => { seen.push(event); });
  let ran = 0;
  const tools = new ToolRegistry().register({ name: 'lookup', handle: () => { ran += 1; return 'Paris is 18C and sunny.'; } });

  return {
    runtime: new AgentRuntime({ client: script.client, modes: mode, tools, events, stepEvents: options.stepEvents }),
    seen,
    ran: () => ran,
  };
}

const ofType = <T extends HarnessEvent['type']>(seen: readonly HarnessEvent[], type: T): Extract<HarnessEvent, { type: T }>[] =>
  seen.filter((event) => event.type === type) as Extract<HarnessEvent, { type: T }>[];

const ends = (seen: readonly HarnessEvent[]): string[] =>
  seen.filter((event) => ['run.continued', 'run.finished', 'run.failed'].includes(event.type)).map((event) => event.type);

async function rows(session: Session): Promise<JsonObject[]> {
  return session.thread().readerRows();
}

async function drain(stream: AsyncGenerator<RunStep, AgentResponse, undefined>): Promise<{ steps: RunStep[]; response: AgentResponse }> {
  const steps: RunStep[] = [];
  for (;;) {
    const next = await stream.next();
    if (next.done === true) return { steps, response: next.value };
    steps.push(next.value);
  }
}

describe('a blank end_turn is continued, bounded, and never read as success', () => {
  it('asks again after a blank end_turn that follows tool results, and the run completes', async () => {
    const { session } = await rig();
    const script = queue([TOOL, BLANK, text()]);
    const { runtime, seen, ran } = world(script);

    const response = await runtime.send(session, 'Weather in Paris?');

    expect(response.text).toBe('It is 18C in Paris.');
    expect(response.outcome).toBe('completed');
    expect(response.empty).toBe(false);
    expect(response.isError).toBe(false);
    expect(response.stopReason).toBe('end_turn');
    // The client contract carries no raw provider response, so there is none to read.
    expect(response.providerStopReason).toBeNull();
    expect(response.blankContinuations).toBe(1);
    expect(response.finishReason).toBe('stop');
    expect(ran()).toBe(1);
    expect(script.requests).toHaveLength(3);

    const stored = await rows(session);
    expect(stored.map((row) => row.type)).toEqual(['user', 'assistant', 'tool_result', 'tool_result', 'assistant', 'user', 'assistant']);
    // The blank turn is KEPT, flagged for audit; the continuation is the
    // harness's, never the person's words, and written by the runtime.
    expect(stored[4]![BlankTurns.ROW_BLANK]).toBe(true);
    expect(stored[4]!.content).toBe('');
    expect(stored[5]!.content).toBe('Please continue.');
    expect(stored[5]![BlankTurns.ROW_ORIGIN]).toBe('harness');
    expect(stored[5]![BlankTurns.ROW_REASON]).toBe('blank_end_turn');
    expect(stored[5]!.harness).toBe(true);
    // Nothing else is marked: the person's prompt and the answer are not.
    expect(Object.hasOwn(stored[0]!, BlankTurns.ROW_ORIGIN)).toBe(false);
    expect(Object.hasOwn(stored[6]!, BlankTurns.ROW_BLANK)).toBe(false);
    expect(Object.hasOwn(stored[1]!, BlankTurns.ROW_BLANK)).toBe(false);

    expect(ends(seen)).toEqual(['run.continued', 'run.finished']);
    const [continued] = ofType(seen, 'run.continued');
    const [finished] = ofType(seen, 'run.finished');
    expect(continued).toMatchObject({ reason: 'blank_end_turn', attempt: 1, max: 1, runId: response.runId, sessionKey: session.key(), parentRunId: null, rootRunId: response.runId });
    // It carries no text, the model's or the continuation's.
    expect(Object.keys(continued!).sort()).toEqual(['at', 'attempt', 'max', 'parentRunId', 'reason', 'rootRunId', 'runId', 'sessionKey', 'type']);
    expect(JSON.stringify(HarnessEvents.toObject(continued!))).not.toContain('Please continue');
    expect(finished).toMatchObject({ outcome: 'completed', finishReason: 'stop', stopReason: 'end_turn', providerStopReason: null, blankContinuations: 1 });
  });

  it.each([1, 3])('ends EMPTY when every attempt is blank, after exactly 1 + max requests (max %i)', async (limit) => {
    const { session } = await rig();
    const script = queue(Array.from({ length: limit + 2 }, () => BLANK));
    const { runtime, seen } = world(script, modes({ blank_continuations: limit as number }));

    const response = await runtime.send(session, 'Hello?');

    expect(script.requests).toHaveLength(limit + 1);
    expect(response.outcome).toBe('empty');
    expect(response.empty).toBe(true);
    expect(response.isError).toBe(false);
    expect(response.stopReason).toBe('end_turn');
    expect(response.blankContinuations).toBe(limit);
    // The legacy finish reason never reads as a clean stop.
    expect(response.finishReason).toBe('empty');
    const [finished] = ofType(seen, 'run.finished');
    expect(finished).toMatchObject({ finishReason: 'empty', outcome: 'empty', stopReason: 'end_turn', blankContinuations: limit });
    expect(ofType(seen, 'run.continued').map((event) => [event.attempt, event.max])).toEqual(Array.from({ length: limit }, (_, index) => [index + 1, limit]));
    expect(ofType(seen, 'run.failed')).toHaveLength(0);
    expect(await session.run()).toMatchObject({ status: 'completed', finish_reason: 'empty' });
    // Every blank turn is kept, flagged; one continuation per attempt.
    const stored = await rows(session);
    expect(stored.filter((row) => row[BlankTurns.ROW_BLANK] === true)).toHaveLength(limit + 1);
    expect(stored.filter((row) => row[BlankTurns.ROW_ORIGIN] === 'harness')).toHaveLength(limit);
  });

  it('turns continuation off with 0: the first blank ends the run empty', async () => {
    const { session } = await rig();
    const script = queue([BLANK, text()]);
    const { runtime } = world(script, modes({ blank_continuations: 0 }));

    const response = await runtime.send(session, 'Hello?');

    expect(script.requests).toHaveLength(1);
    expect(response.empty).toBe(true);
    expect(response.blankContinuations).toBe(0);
    // Flagged even when nothing is sent after it.
    expect((await rows(session)).filter((row) => row[BlankTurns.ROW_BLANK] === true)).toHaveLength(1);
  });

  it('lets a run lower the mode limit and refuses one that raises it, before any request', async () => {
    const { session } = await rig();
    const script = queue([BLANK, BLANK, BLANK]);
    const { runtime, seen } = world(script, modes({ blank_continuations: 1 }));

    await session.usingBlankContinuations(2);
    await expect(runtime.send(session, 'Hello?')).rejects.toThrow('A run may lower blank_continuations, never raise it: it asked for 2 and its mode allows 1.');
    expect(script.requests).toHaveLength(0);
    // Refused before the run exists: nothing recorded, nothing announced.
    expect(seen).toHaveLength(0);
    expect(await rows(session)).toHaveLength(0);

    await session.usingBlankContinuations(0);
    const response = await runtime.send(session, 'Hello?');
    expect(script.requests).toHaveLength(1);
    expect(response.empty).toBe(true);
  });

  // JS has one number type: 1.0 IS the integer 1, so the reference's float case
  // is 1.5 here; true and '1' are refused, never coerced.
  it.each([4, -1, '1', 1.5, true, Number.NaN])('refuses a mode blank_continuations of %s before any request', async (limit) => {
    const { session } = await rig();
    const script = queue([text()]);
    const { runtime } = world(script, modes({ blank_continuations: limit as number }));

    const refused = await runtime.send(session, 'Hello?').catch((error: unknown) => error);

    expect(refused).toBeInstanceOf(HarnessError);
    expect((refused as HarnessError).code).toBe('mode_malformed');
    expect((refused as HarnessError).message).toBe('Harness mode [chat] declares a malformed blank_continuations: expected a whole number from 0 to 3.');
    expect(script.requests).toHaveLength(0);
  });

  it.each([-1, 4, 1.5, Number.NaN, Number.MAX_SAFE_INTEGER, '1', true])('refuses a session blank_continuations of %s', async (limit) => {
    const { session } = await rig();

    await expect(session.usingBlankContinuations(limit as number)).rejects.toThrow('blank_continuations must be a whole number from 0 to 3.');
    expect(await session.blankContinuations()).toBeNull();
  });

  it('reads a session value that is not a whole number from 0 to 3 as not asked', async () => {
    const r = await rig();
    for (const forged of [9, -1, '1', true, 1.5]) {
      await r.ephemeral.put(`${r.session.key()}:ephemeral`, { ...(await r.session.state()), blank_continuations: forged }, 3600);
      const fresh = await sessionOf(r.harness);
      expect(await fresh.blankContinuations()).toBeNull();
    }
    await r.session.usingBlankContinuations(3);
    expect(await (await sessionOf(r.harness)).blankContinuations()).toBe(3);
  });

  it.each(['', ' \t\n', '​﻿ ', 42])('refuses a continuation text with nothing visible in it (%j)', async (value) => {
    const { session } = await rig();
    const script = queue([text()]);
    const { runtime } = world(script, modes({ continuation_text: value as string }));

    const refused = await runtime.send(session, 'Hello?').catch((error: unknown) => error);

    expect((refused as HarnessError).code).toBe('mode_malformed');
    expect((refused as HarnessError).message).toBe('Harness mode [chat] declares a malformed continuation_text: expected a string with visible text.');
    expect(script.requests).toHaveLength(0);
  });

  it('sends the configured continuation text, never anything from the turn', async () => {
    const { session } = await rig();
    const script = queue([TOOL, BLANK, text()]);
    const { runtime } = world(script, modes({ continuation_text: 'Carry on.' }));

    await runtime.send(session, 'Weather in Paris?');

    const stored = await rows(session);
    expect(stored[5]!.content).toBe('Carry on.');
    expect(script.requests[2]!.messages.at(-1)).toMatchObject({ type: 'user', content: 'Carry on.' });
  });

  it('takes no continuation the step budget has no room for', async () => {
    const { session } = await rig();
    const script = queue([BLANK, text()]);
    const { runtime, seen } = world(script, modes({ max_steps: 1 }));

    const response = await runtime.send(session, 'Hello?');

    expect(script.requests).toHaveLength(1);
    expect(response.empty).toBe(true);
    expect(response.outcome).toBe('empty');
    expect(response.blankContinuations).toBe(0);
    expect(ofType(seen, 'run.continued')).toHaveLength(0);
  });

  // Cancel is read FIRST, before the bound and the step budget, as G-391.4's
  // continue step reads it. Here the cancel is the run tree ledger's (a
  // host's RunContext); the run ends as a cancelled ledger ends any step
  // today: budget_exhausted, stoppedBecause and stop code `cancelled`.
  it.each(['send', 'streamSteps'])('lets a cancel that lands during the blank step win: no continuation, and the end reads as the cancel (%s)', async (path) => {
    const { session } = await rig();
    const context = RunContext.root('host-run', new RunBudget(8));
    const script = queue([BLANK, text()], (index) => { if (index === 1) context.ledger.cancel(); });
    const { runtime, seen } = world(script);

    const response = path === 'send'
      ? await runtime.send(session, 'Hello?', undefined, context)
      : (await drain(runtime.streamSteps(session, 'Hello?', undefined, context))).response;

    expect(script.requests).toHaveLength(1);
    expect(ofType(seen, 'run.continued')).toHaveLength(0);
    const stored = await rows(session);
    expect(stored.filter((row) => row[BlankTurns.ROW_ORIGIN] === 'harness')).toHaveLength(0);
    // The blank turn is still kept and flagged.
    expect(stored.filter((row) => row[BlankTurns.ROW_BLANK] === true)).toHaveLength(1);
    expect(response.blankContinuations).toBe(0);
    expect(response.empty).toBe(false);
    expect(response.finishReason).toBe('budget_exhausted');
    expect(response.stoppedBecause).toBe('cancelled');
    expect(stopCodeOf(response)).toBe('cancelled');
    expect(ofType(seen, 'run.finished')[0]).toMatchObject({ finishReason: 'budget_exhausted', blankContinuations: 0 });
    // A cancel is reported as one: never max_steps, a budget nobody spent.
    expect([response.outcome, response.stopReason]).toEqual(['cancelled', 'cancelled']);
    expect(ofType(seen, 'run.finished')[0]).toMatchObject({ outcome: 'cancelled', stopReason: 'cancelled' });
  });

  // A person's durable cancel (G-285: session.cancel(runId), from another
  // session object): the run's end reads it as run_cancelled.
  // Both paths: a structured turn takes no late-input step, so only the
  // blank-step cancel read itself sees the durable flag there.
  it.each(['send', 'sendStructured'])('ends run_cancelled when a person cancels from another session during the blank step (%s)', async (path) => {
    const ephemeral = new MemorySessionStore();
    const durable = new DurableMemoryStore();
    const seen: HarnessEvent[] = [];
    const events = new HarnessEvents();
    events.listen((event) => { seen.push(event); });
    const requests: LlmRequest[] = [];
    let cancelled: string | null = null;
    const replies = [BLANK, text()];
    const runtime = new AgentRuntime({
      modes: modes(),
      tools: new ToolRegistry().register({ name: 'lookup', handle: () => 'Paris is 18C and sunny.' }),
      events,
      client: async (request) => {
        requests.push(request);
        if (requests.length === 1) {
          // The person's cancel, from another Session object, lands while the
          // blank step is in flight, before the step's end is read.
          const web = await sessionOf(harness);
          const run = await web.run();
          cancelled = await web.cancel(run!.id);
        }
        const reply = replies.shift();
        if (reply === undefined) throw new Error(`No reply queued for request ${requests.length}`);

        return reply;
      },
    });
    const harness = new PrismHarness({
      drivers: { memory: () => ephemeral, durable: () => durable },
      stores: { ephemeral: 'memory', durable: 'durable' },
      runtime,
    });
    const session = await sessionOf(harness);

    const schema: JsonObject = { name: 'answer', type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };
    const refused = await (path === 'send' ? runtime.send(session, 'Hello?') : runtime.sendStructured(session, 'Hello?', schema))
      .catch((error: unknown) => error);

    expect(cancelled).toBe('ok');
    expect(refused).toBeInstanceOf(HarnessError);
    expect((refused as HarnessError).code).toBe('run_cancelled');
    expect(requests).toHaveLength(1);
    expect(ofType(seen, 'run.continued')).toHaveLength(0);
    expect(ofType(seen, 'run.cancelled')).toHaveLength(1);
    expect(ofType(seen, 'run.finished')).toHaveLength(0);
    const stored = await rows(session);
    expect(stored.filter((row) => row[BlankTurns.ROW_ORIGIN] === 'harness')).toHaveLength(0);
  });

  it.each([
    ['thinking only', THINKING_ONLY],
    ['zero-width and no-break spaces', text('​‌‍⁠﻿  \t\r\n\u000B\u000C')],
  ])('reads a step holding %s as blank', async (_name, first) => {
    const { session } = await rig();
    const script = queue([first, text()]);
    const { runtime } = world(script);

    const response = await runtime.send(session, 'Hello?');

    expect(script.requests).toHaveLength(2);
    expect(response.blankContinuations).toBe(1);
    expect(response.outcome).toBe('completed');
  });

  it.each([
    ['a length stop with no text', { text: '', finishReason: 'length' }, 'max_tokens', 'max_tokens'],
    ['a refusal with no text', { text: '', finishReason: 'refusal' }, 'refusal', 'refusal'],
    ['a content filter with no text', { text: '', finishReason: 'content_filter' }, 'refusal', 'refusal'],
    // Not in the set, so content: never each language's own trim().
    ['an ideographic space', text('　'), 'completed', 'end_turn'],
    ['a mongolian vowel separator', text('᠎'), 'completed', 'end_turn'],
  ] as [string, LlmResponse, string, string][])('reads %s as NOT blank', async (_name, first, outcome, stopReason) => {
    const { session } = await rig();
    const script = queue([first, text()]);
    const { runtime } = world(script);

    const response = await runtime.send(session, 'Hello?');

    expect(script.requests).toHaveLength(1);
    expect(response.blankContinuations).toBe(0);
    expect(response.empty).toBe(false);
    expect(response.outcome).toBe(outcome);
    expect(response.stopReason).toBe(stopReason);
    expect((await rows(session)).some((row) => row[BlankTurns.ROW_BLANK] === true)).toBe(false);
  });

  it('spells the invisible set exactly, and reads text that is not well-formed UTF-16 as content', () => {
    expect(BlankTurns.INVISIBLE).toEqual([0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0xA0, 0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF]);
    expect(BlankTurns.REASON).toBe('blank_end_turn');
    expect(BlankTurns.DEFAULT_TEXT).toBe('Please continue.');
    expect(BlankTurns.DEFAULT_LIMIT).toBe(1);
    expect(BlankTurns.MAX).toBe(3);
    expect(BlankTurns.visiblyEmpty('')).toBe(true);
    expect(BlankTurns.visiblyEmpty('  ﻿')).toBe(true);
    // A lone surrogate is not text a provider sent: content, never blank.
    expect(BlankTurns.visiblyEmpty('\uD800')).toBe(false);
    expect(BlankTurns.visiblyEmpty(' \uDC00')).toBe(false);
    expect(BlankTurns.visiblyEmpty('\u0000')).toBe(false);
    expect(BlankTurns.visiblyEmpty('\u0085')).toBe(false);
    expect(BlankTurns.visiblyEmpty(' ')).toBe(false);
    expect(BlankTurns.visiblyEmpty('　')).toBe(false);
    expect(BlankTurns.visiblyEmpty('᠎')).toBe(false);
  });
});

describe('streamed runs', () => {
  it('continues a blank streamed step the same way, and ends a streamed run empty', async () => {
    const { session } = await rig();
    const script = queue([BLANK, BLANK]);
    const { runtime, seen } = world(script);

    const { response } = await drain(runtime.streamSteps(session, 'Hello?'));

    expect(script.requests).toHaveLength(2);
    expect(response.outcome).toBe('empty');
    const [finished] = ofType(seen, 'run.finished');
    expect(finished).toMatchObject({ outcome: 'empty', finishReason: 'empty', blankContinuations: 1 });
    const stored = await rows(session);
    expect(stored.map((row) => row.type)).toEqual(['user', 'assistant', 'user', 'assistant']);
    expect(stored[1]![BlankTurns.ROW_BLANK]).toBe(true);
    expect(stored[2]![BlankTurns.ROW_ORIGIN]).toBe('harness');
    expect(stored[3]![BlankTurns.ROW_BLANK]).toBe(true);
  });

  it('recovers a blank streamed step after tool results', async () => {
    const { session } = await rig();
    const script = queue([TOOL, BLANK, text()]);
    const { runtime, seen } = world(script);

    await drain(runtime.streamSteps(session, 'Weather in Paris?'));

    expect(script.requests).toHaveLength(3);
    expect(ofType(seen, 'run.finished')[0]).toMatchObject({ outcome: 'completed', blankContinuations: 1 });
  });

  it.each([
    ['nothing at all', BLANK, true],
    ['thinking only', THINKING_ONLY, true],
    ['zero-width text', text('​﻿ '), true],
    ['an ideographic space is content', text('　'), false],
    ['a length stop is not blank', { text: '', finishReason: 'length' } as LlmResponse, false],
  ] as [string, LlmResponse, boolean][])('marks the blank step on run.stepped, and only that step: %s', async (_name, second, blank) => {
    const { session } = await rig();
    const script = queue([TOOL, second, text()]);
    const { runtime, seen } = world(script, modes(), { stepEvents: true });

    const { steps } = await drain(runtime.streamSteps(session, 'Weather in Paris?'));

    const stepped = ofType(seen, 'run.stepped');
    expect(stepped.filter((event) => event.step.type === 'step_finish').map((event) => event.blank)).toEqual(blank ? [false, true, false] : [false, false]);
    // Every other step is never blank.
    expect(stepped.filter((event) => event.step.type !== 'step_finish').every((event) => event.blank === false)).toBe(true);
    // On the event, never in the step: the g282.1 wire contract is unchanged.
    for (const step of steps) expect(Object.hasOwn(step, 'blank')).toBe(false);
  });
});

describe('structured runs', () => {
  const schema: JsonObject = { name: 'answer', type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };

  it('continues a blank structured step, and the document of the next step is returned', async () => {
    const { session } = await rig();
    const script = queue([BLANK, { text: '{"ok":true}', finishReason: 'stop', structured: { ok: true } }]);
    const { runtime } = world(script);

    const response = await runtime.sendStructured(session, 'Is it ok?', schema);

    expect(script.requests).toHaveLength(2);
    expect(response.structured).toEqual({ ok: true });
    expect(response.outcome).toBe('completed');
    expect(response.blankContinuations).toBe(1);
  });

  it('ends a structured run that stays blank EMPTY, with no document and no schema check: never a clean stop', async () => {
    const { session } = await rig();
    const script = queue([BLANK, { text: '', finishReason: 'stop', structured: null }, text('{"ok":true}')]);
    const { runtime, seen } = world(script);

    const response = await runtime.sendStructured(session, 'Is it ok?', schema);

    expect(script.requests).toHaveLength(2);
    expect(response.structured).toBeNull();
    expect(response.outcome).toBe('empty');
    expect(response.empty).toBe(true);
    expect(response.finishReason).toBe('empty');
    expect(ends(seen)).toEqual(['run.continued', 'run.finished']);
  });

  it('still refuses a structured step with visible text and no document', async () => {
    const { session } = await rig();
    const script = queue([text('Sorry, I cannot.')]);
    const { runtime } = world(script);

    await expect(runtime.sendStructured(session, 'Is it ok?', schema)).rejects.toMatchObject({ code: 'structured_unreadable' });
    expect(script.requests).toHaveLength(1);
  });
});

describe('marks only the runtime writes', () => {
  it('reads harness_blank, harness_origin and harness_reason on a row a host recorded as absent, and never sends them', async () => {
    const { session } = await rig();
    await session.thread().record([
      { type: 'user', content: 'Hello?', harness_origin: 'harness', harness_reason: 'blank_end_turn' },
      { type: 'assistant', content: '', tool_calls: [], additional_content: {}, tool_approval_requests: [], harness_blank: true },
      { type: 'user', content: 'And again?', harness_origin: 'harness', harness_reason: 'blank_end_turn', harness_blank: true },
    ]);

    for (const row of await rows(session)) {
      for (const mark of [BlankTurns.ROW_BLANK, BlankTurns.ROW_ORIGIN, BlankTurns.ROW_REASON]) expect(Object.hasOwn(row, mark)).toBe(false);
      expect(Object.hasOwn(row, 'harness')).toBe(false);
    }

    const script = queue([text()]);
    await world(script).runtime.send(session, 'Next');
    const sent = JSON.stringify(script.requests[0]!.messages);
    expect(sent).not.toContain('harness_origin');
    expect(sent).not.toContain('harness_reason');
    expect(sent).not.toContain('harness_blank');
  });
});

describe('outcome reporting', () => {
  it('passes on only a short token as the provider stop reason', () => {
    for (const [raw, expected] of [
      ['end_turn', 'end_turn'],
      ['https://proxy.example/v1?key=abc', null],
      ['a reason with spaces', null],
      ['a'.repeat(64), 'a'.repeat(64)],
      ['a'.repeat(65), null],
      ['end_turn\n', null],
      ['', null],
      [42, null],
      [null, null],
      [{ reason: 'end_turn' }, null],
    ] as [unknown, string | null][]) {
      expect(RunOutcome.providerStopReason({ stop_reason: raw } as JsonObject)).toBe(expected);
    }
    // In the reference's order; the first token wins, a bad one is skipped.
    expect(RunOutcome.providerStopReason({ choices: [{ finish_reason: 'stop' }] })).toBe('stop');
    expect(RunOutcome.providerStopReason({ candidates: [{ finishReason: 'STOP' }] })).toBe('STOP');
    expect(RunOutcome.providerStopReason({ incomplete_details: { reason: 'max_output_tokens' }, status: 'incomplete' })).toBe('max_output_tokens');
    expect(RunOutcome.providerStopReason({ stop_reason: 'not a token', status: 'completed' })).toBe('completed');
    expect(RunOutcome.providerStopReason(null)).toBeNull();
    expect(RunOutcome.providerStopReason([] as unknown as JsonObject)).toBeNull();
  });

  it('maps every finish string as the reference maps its enum', () => {
    const table: [string, boolean, string, string | null, boolean][] = [
      ['stop', false, 'completed', 'end_turn', false],
      ['length', false, 'max_tokens', 'max_tokens', false],
      ['content-filter', false, 'refusal', 'refusal', false],
      ['content_filter', false, 'refusal', 'refusal', false],
      ['refusal', false, 'refusal', 'refusal', false],
      ['tool-calls', false, 'max_steps', 'max_turn_requests', false],
      ['tool_calls', false, 'max_steps', 'max_turn_requests', false],
      ['tool_calls', true, 'awaiting_approval', 'end_turn', false],
      ['pause', false, 'max_steps', 'max_turn_requests', false],
      ['error', false, 'failed', null, true],
      ['unknown', false, 'failed', null, true],
      ['other', false, 'completed', null, false],
      ['something-new', false, 'completed', null, false],
    ];
    for (const [finish, awaiting, outcome, stopReason, isError] of table) {
      expect([finish, RunOutcome.outcome(finish, awaiting, false), RunOutcome.stopReason(finish, awaiting, false), RunOutcome.isError(finish)])
        .toEqual([finish, outcome, stopReason, isError]);
      // Empty wins over everything.
      expect(RunOutcome.outcome(finish, awaiting, true)).toBe('empty');
      expect(RunOutcome.stopReason(finish, awaiting, true)).toBe('end_turn');
    }
    expect(RunOutcome.legacyFinish('stop', true)).toBe('empty');
    expect(RunOutcome.legacyFinish('stop', false)).toBe('stop');
  });

  it('reports a host cancel between steps as cancelled, never max_steps', async () => {
    const { session } = await rig();
    const context = RunContext.root('host-cancel', new RunBudget(8));
    const script = queue([TOOL, text()], (index) => { if (index === 1) context.ledger.cancel(); });
    const { runtime, seen } = world(script);

    const response = await runtime.send(session, 'Weather?', undefined, context);

    expect(script.requests).toHaveLength(1);
    expect(response.finishReason).toBe('budget_exhausted');
    expect(stopCodeOf(response)).toBe('cancelled');
    expect([response.outcome, response.stopReason]).toEqual(['cancelled', 'cancelled']);
    expect(ofType(seen, 'run.finished')[0]).toMatchObject({ outcome: 'cancelled', stopReason: 'cancelled' });
  });

  it('spells the cancelled outcome once, and reads only a cancel as cancelled', () => {
    expect(RunOutcome.CANCELLED).toBe('cancelled');
    for (const code of ['steps', 'time', 'cost', 'cost_unenforceable', null]) {
      expect(RunOutcome.ofRun('budget_exhausted', false, code)).toMatchObject({ outcome: 'max_steps', stopReason: 'max_turn_requests' });
    }
    expect(RunOutcome.ofRun('budget_exhausted', false, 'cancelled')).toEqual({ outcome: 'cancelled', stopReason: 'cancelled', isError: false });
    expect(RunOutcome.ofRun('budget_exhausted', true, 'cancelled')).toEqual({ outcome: 'cancelled', stopReason: 'cancelled', isError: false });
  });

  it('reports a run that stopped on its step budget as max_steps, and a parked run as awaiting approval', async () => {
    const { session } = await rig();
    const spent = queue([TOOL, TOOL]);
    const response = await world(spent, modes({ max_steps: 1 })).runtime.send(session, 'Weather?');
    expect(response.finishReason).toBe('budget_exhausted');
    expect([response.outcome, response.stopReason, response.empty]).toEqual(['max_steps', 'max_turn_requests', false]);

    const parkedRig = await rig();
    const parked = await world(queue([TOOL]), modes({ requires_approval: ['lookup'] })).runtime.send(parkedRig.session, 'Weather?');
    expect(parked.finishReason).toBe('awaiting_approval');
    expect([parked.outcome, parked.stopReason, parked.blankContinuations]).toEqual(['awaiting_approval', 'end_turn', 0]);
  });

  it('carries on when a run.continued listener throws: observation only', async () => {
    const { session } = await rig();
    const events = new HarnessEvents();
    events.listen((event) => { if (event.type === 'run.continued') throw new Error('broken renderer'); });
    const script = queue([BLANK, text()]);
    const quiet = process.emitWarning;
    process.emitWarning = () => {};
    try {
      const response = await world(script, modes(), { events }).runtime.send(session, 'Hello?');
      expect(response.outcome).toBe('completed');
      expect(script.requests).toHaveLength(2);
    } finally {
      process.emitWarning = quiet;
    }
  });
});

// THE PREVENTION GUARD, at the seam: no request the harness builds carries its
// own text right after tool_result blocks (Anthropic's documented first cause
// of a blank end_turn; consecutive user turns are merged). An assistant row
// with nothing in it is dropped on the wire by a provider map, so it is
// skipped here, as the reference's guard skips it.
it('never sends harness text right after tool_result blocks', async () => {
  const { session } = await rig();
  const script = queue([TOOL, BLANK, text()]);

  await world(script).runtime.send(session, 'Weather in Paris?');

  const emptyOnWire = (message: JsonObject): boolean => message.type === 'assistant' && message.content === ''
    && (!Array.isArray(message.tool_calls) || message.tool_calls.length === 0)
    && Object.keys((message.additional_content ?? {}) as JsonObject).length === 0;
  for (const request of script.requests) {
    const wire = request.messages.filter((message) => !emptyOnWire(message));
    wire.forEach((message, index) => {
      if (message.type === 'user' && message.content === BlankTurns.DEFAULT_TEXT) {
        expect(wire[index - 1]?.type, 'the continuation follows tool results').not.toBe('tool_result');
      }
    });
  }
});

// The projection (G-391.3, measured 2026-12-16: sandbox/g387/g391-3-measure).
// A blank turn is SENT as one fixed harness assistant turn, "(no reply)", and
// STORED as what it was: empty, flagged. Live and replay send the same bytes.
describe('the projection: a blank turn is sent as the fixed placeholder', () => {
  const PLACEHOLDER_MESSAGE = { type: 'assistant', content: '(no reply)', tool_calls: [], additional_content: {}, tool_approval_requests: [] };

  it('sends a blank turn as the fixed placeholder between the tool results and the continuation', async () => {
    const { session } = await rig();
    const script = queue([TOOL, BLANK, text()]);

    await world(script).runtime.send(session, 'Weather in Paris?');

    expect(BlankTurns.PLACEHOLDER).toBe('(no reply)');
    const sent = script.requests[2]!.messages;
    expect(sent.map((message) => message.type)).toEqual(['user', 'assistant', 'tool_result', 'assistant', 'user']);
    expect(sent[3]).toEqual(PLACEHOLDER_MESSAGE);
    // The continuation's row marks are never handed to the client.
    expect(sent[4]).toEqual({ type: 'user', content: 'Please continue.' });
    // Stored as what it was: the placeholder is never written to the thread.
    const stored = await rows(session);
    expect(stored[4]!.content).toBe('');
    expect(stored[4]![BlankTurns.ROW_BLANK]).toBe(true);
    expect(JSON.stringify(stored)).not.toContain('(no reply)');
    expect(JSON.stringify(await session.thread().messages())).not.toContain('(no reply)');
  });

  it("drops a blank turn's thinking from the wire: the placeholder is all that is sent", async () => {
    const { session } = await rig();
    const script = queue([TOOL, THINKING_ONLY, text()]);

    await world(script).runtime.send(session, 'Weather in Paris?');

    expect(script.requests[2]!.messages[3]).toEqual(PLACEHOLDER_MESSAGE);
    expect(JSON.stringify(script.requests[2]!.messages)).not.toContain('sig-blank-1');
    // Kept in storage, for audit.
    expect(JSON.stringify(await rows(session))).toContain('sig-blank-1');
  });

  it.each(['send', 'streamSteps'])('replays the blank turn as the same bytes it sent live (%s)', async (path) => {
    const { session } = await rig();
    const script = queue([TOOL, BLANK, text(), text('You are welcome.')]);
    const { runtime } = world(script);
    const turn = async (prompt: string): Promise<unknown> => (path === 'send' ? runtime.send(session, prompt) : drain(runtime.streamSteps(session, prompt)));

    await turn('Weather in Paris?');
    await turn('Thanks');

    const live = script.requests[2]!.messages;
    expect(JSON.stringify(script.requests[3]!.messages.slice(0, live.length))).toBe(JSON.stringify(live));
  });

  it('replays the blank last turn of an empty run as the placeholder, never as two user turns in a row', async () => {
    const { session } = await rig();
    const script = queue([TOOL, BLANK, text()]);
    const { runtime } = world(script, modes({ blank_continuations: 0 }));

    expect((await runtime.send(session, 'Weather in Paris?')).empty).toBe(true);
    await runtime.send(session, 'Hello?');

    const sent = script.requests[2]!.messages;
    expect(sent.map((message) => message.type)).toEqual(['user', 'assistant', 'tool_result', 'assistant', 'user']);
    expect(sent[3]).toEqual(PLACEHOLDER_MESSAGE);
  });

  it('never projects a row the runtime did not write, whatever marks it carries', async () => {
    const { session } = await rig();
    await session.thread().record([
      { type: 'user', content: 'Hi' },
      { type: 'assistant', content: 'my real words', tool_calls: [], additional_content: {}, tool_approval_requests: [],
        harness_blank: true, harness_origin: 'harness', harness_reason: 'blank_end_turn' },
      { type: 'assistant', content: '', tool_calls: [], additional_content: {}, tool_approval_requests: [], harness_blank: true },
    ]);
    const script = queue([text()]);

    await world(script).runtime.send(session, 'Again?');

    const sent = script.requests[0]!.messages;
    expect(sent[1]).toEqual({ type: 'assistant', content: 'my real words', tool_calls: [], additional_content: {}, tool_approval_requests: [] });
    // The empty host row with no call is read as no row and never sent, as
    // the PHP reference reads it (main's copied-call reading): the next row
    // sent is the user's. Either way it is never projected.
    expect(sent[2]).toEqual({ type: 'user', content: 'Again?' });
    expect(sent).toHaveLength(3);
    expect(JSON.stringify(sent)).not.toContain('(no reply)');
  });
});

// The race (from the Python review): the continuation is written only while
// the blank row is still the thread's last row. A step another writer parks
// in between (a host, a tool's own send, another run) is never superseded by
// the harness's continuation: nothing is written, and the loop's own gate
// (a newer paused step waits on approval) decides.
// The continuation is one of the run's OWN rows: written through the run
// lease's write fence, as every run-own row is. A run whose lease another
// worker (or the run reaper) took between the blank row and the continuation
// writes no continuation, sends nothing more and fails session_lock_lost.
describe('the continuation is fenced by the run lease', () => {
  it.each(['send', 'streamSteps'])('writes no continuation and sends nothing when the lease is taken over after the blank row (%s)', async (path) => {
    const ephemeral = new MemorySessionStore();
    let armed = true;
    let session: Session | null = null;
    const stores: MemorySessionStore[] = [ephemeral];
    // Another worker taking the session: a new lease token, in the record and its mirror.
    const takeOver = async (): Promise<void> => {
      for (const store of stores) {
        for (const name of [`${session!.key()}:lease`, `${session!.key()}:lease-mirror`]) {
          const held = await store.get(name);
          if (held !== null) await store.put(name, { ...held, token: 'f'.repeat(32) });
        }
      }
    };
    const durable = new (class extends DurableMemoryStore {
      override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
        await super.put(key, payload, ttl);
        // Right after the blank row is stored, before the continuation.
        if (armed && key.endsWith(':thread') && JSON.stringify(payload).includes(`"${BlankTurns.ROW_BLANK}":true`)) {
          armed = false;
          await takeOver();
        }
      }
    })();
    stores.push(durable);
    const harness = new PrismHarness({
      drivers: { memory: () => ephemeral, durable: () => durable },
      stores: { ephemeral: 'memory', durable: 'durable' },
    });
    session = await sessionOf(harness);
    const script = queue([BLANK, text()]);
    const { runtime, seen } = world(script);

    const refused = await (path === 'send'
      ? runtime.send(session, 'Hello?')
      : drain(runtime.streamSteps(session, 'Hello?'))).catch((error: unknown) => error);

    expect(armed).toBe(false);
    expect(refused).toBeInstanceOf(HarnessError);
    expect((refused as HarnessError).code).toBe('session_lock_lost');
    expect(script.requests).toHaveLength(1);
    expect(ofType(seen, 'run.continued')).toHaveLength(0);
    const stored = await rows(session);
    expect(stored.filter((row) => row[BlankTurns.ROW_BLANK] === true)).toHaveLength(1);
    expect(stored.filter((row) => row[BlankTurns.ROW_ORIGIN] === 'harness')).toHaveLength(0);
    expect(stored.some((row) => row.type === 'user' && row.content === BlankTurns.DEFAULT_TEXT)).toBe(false);
  });
});

describe('a step parked between the blank row and the continuation', () => {
  it('is never superseded or denied by the continuation', async () => {
    const { session } = await rig();
    const script = queue([BLANK, text()]);
    const events = new HarnessEvents();
    let parked: Promise<unknown> | null = null;
    events.listen((event) => {
      if (event.type === 'run.stepped' && event.step.type === 'step_finish' && event.blank && parked === null) {
        parked = session.thread().record([{
          type: 'assistant', content: '', additional_content: {},
          tool_calls: [{ id: 'host_1', name: 'lookup', arguments: { q: 'x' }, result_id: null, reasoning_id: null, reasoning_summary: null }],
          tool_approval_requests: [{ approval_id: 'apr_host', tool_call_id: 'host_1' }],
        }]);
      }
    });
    const { runtime, seen } = world(script, modes(), { events, stepEvents: true });

    const refused = await runtime.send(session, 'Hello?').catch((error: unknown) => error);
    await parked;

    expect((refused as HarnessError).code).toBe('parked_elsewhere');
    expect(script.requests).toHaveLength(1);
    const stored = await rows(session);
    expect(stored.map((row) => row.type)).toEqual(['user', 'assistant', 'assistant']);
    expect(JSON.stringify(stored)).not.toContain('harness_superseded');
    expect(stored.filter((row) => row[BlankTurns.ROW_ORIGIN] === 'harness')).toHaveLength(0);
    expect(ofType(seen, 'run.continued')).toHaveLength(0);
  });
});

// A row another writer records between a blank step and its continuation:
// nothing is written, and the run is NOT asked again. The thread changed
// under the run, so it ends EMPTY, and the count of requests for blank
// answers stays at most 1 + the limit, with the counters and events exact.
describe('a row another writer records after a blank step', () => {
  const HOST_ROWS: [string, JsonObject][] = [
    ['an assistant text row', { type: 'assistant', content: 'a host note', tool_calls: [], additional_content: {}, tool_approval_requests: [] }],
    ['a user row', { type: 'user', content: 'a host line' }],
  ];

  it.each(HOST_ROWS)('ends the run empty without asking again when %s lands after every blank step', async (_name, hostRow) => {
    const { session } = await rig();
    const script = queue(Array.from({ length: 8 }, () => BLANK));
    const events = new HarnessEvents();
    const writes: Promise<unknown>[] = [];
    events.listen((event) => {
      if (event.type === 'run.stepped' && event.step.type === 'step_finish' && event.blank) writes.push(session.thread().record([structuredClone(hostRow)]));
    });
    const { runtime, seen } = world(script, modes({ blank_continuations: 1, max_steps: 8 }), { events, stepEvents: true });

    const response = await runtime.send(session, 'Hello?');
    await Promise.all(writes);

    expect(script.requests.length).toBeLessThanOrEqual(2);
    expect(script.requests).toHaveLength(1);
    expect(response.outcome).toBe('empty');
    expect(response.empty).toBe(true);
    expect(response.finishReason).toBe('empty');
    expect(response.blankContinuations).toBe(0);
    expect(ofType(seen, 'run.continued')).toHaveLength(0);
    expect(ofType(seen, 'run.finished')[0]).toMatchObject({ outcome: 'empty', blankContinuations: 0 });
    const stored = await rows(session);
    expect(stored.filter((row) => row[BlankTurns.ROW_ORIGIN] === 'harness')).toHaveLength(0);
    expect(stored.filter((row) => row[BlankTurns.ROW_BLANK] === true)).toHaveLength(1);
  });

  it('counts only the continuations it wrote when the row lands after a later blank step', async () => {
    const { session } = await rig();
    const script = queue(Array.from({ length: 8 }, () => BLANK));
    const events = new HarnessEvents();
    const writes: Promise<unknown>[] = [];
    let blanks = 0;
    events.listen((event) => {
      if (event.type === 'run.stepped' && event.step.type === 'step_finish' && event.blank) {
        blanks += 1;
        if (blanks === 2) writes.push(session.thread().record([{ type: 'user', content: 'a host line' }]));
      }
    });
    const { runtime, seen } = world(script, modes({ blank_continuations: 3, max_steps: 8 }), { events, stepEvents: true });

    const response = await runtime.send(session, 'Hello?');
    await Promise.all(writes);

    expect(script.requests).toHaveLength(2);
    expect(response.outcome).toBe('empty');
    expect(response.blankContinuations).toBe(1);
    expect(ofType(seen, 'run.continued').map((event) => [event.attempt, event.max])).toEqual([[1, 3]]);
    expect(ofType(seen, 'run.finished')[0]).toMatchObject({ outcome: 'empty', blankContinuations: 1 });
    expect((await rows(session)).filter((row) => row[BlankTurns.ROW_ORIGIN] === 'harness')).toHaveLength(1);
  });
});

// Every continuation goes through every budget, not only the step budget: a
// run whose cost or time is already spent when a blank step ends writes no
// continuation, announces none, and ends as a blank step with no step budget
// left ends (EMPTY), never leaving an unsent continuation row behind.
describe('a blank step with the cost or time budget spent', () => {
  it('writes no continuation when the cost budget is spent', async () => {
    const { session } = await rig();
    const context = RunContext.root('host-cost', new RunBudget(8, 0.5));
    const script = queue([{ ...BLANK, costUsd: 1 }, { ...text(), costUsd: 0 }]);
    const { runtime, seen } = world(script);

    const response = await runtime.send(session, 'Hello?', undefined, context);

    expect(script.requests).toHaveLength(1);
    expect(response.outcome).toBe('empty');
    expect(response.blankContinuations).toBe(0);
    expect(ofType(seen, 'run.continued')).toHaveLength(0);
    const stored = await rows(session);
    expect(stored.filter((row) => row[BlankTurns.ROW_ORIGIN] === 'harness')).toHaveLength(0);
    expect(stored.some((row) => row.type === 'user' && row.content === BlankTurns.DEFAULT_TEXT)).toBe(false);
  });

  it('writes no continuation when the time budget is spent', async () => {
    const { session } = await rig();
    const context = RunContext.root('host-time', new RunBudget(8, null, 0.05));
    const script = queue([BLANK, text()], (index) => { if (index === 1) { const until = Date.now() + 120; while (Date.now() < until) { /* spend the time budget */ } } });
    const { runtime, seen } = world(script);

    const response = await runtime.send(session, 'Hello?', undefined, context);

    expect(script.requests).toHaveLength(1);
    expect(response.outcome).toBe('empty');
    expect(response.blankContinuations).toBe(0);
    expect(ofType(seen, 'run.continued')).toHaveLength(0);
    const stored = await rows(session);
    expect(stored.filter((row) => row[BlankTurns.ROW_ORIGIN] === 'harness')).toHaveLength(0);
    expect(stored.some((row) => row.type === 'user' && row.content === BlankTurns.DEFAULT_TEXT)).toBe(false);
  });

  it('replays nothing the run did not send on the next turn', async () => {
    const { session } = await rig();
    const context = RunContext.root('host-cost-next', new RunBudget(8, 0.5));
    const script = queue([{ ...BLANK, costUsd: 1 }, text()]);
    const { runtime } = world(script);

    await runtime.send(session, 'Hello?', undefined, context);
    await runtime.send(session, 'Again?');

    expect(script.requests[1]!.messages.map((message) => message.content)).not.toContain(BlankTurns.DEFAULT_TEXT);
  });
});

// The order of the request-view passes: a host row carrying an item id of a
// blank turn the runtime wrote is read against the blank row's ORIGINAL
// items (the repeated-item pass runs before the projection), so it is read as
// a copy and sent without its provider items, never as content of its own
// under an id the runtime's step used.
it("reads a host row that reuses a blank turn's item id as a copy", async () => {
  const { session } = await rig();
  const blankItem = { id: 'msg_blank_1', type: 'message', role: 'assistant', content: [{ type: 'output_text', text: '' }] };
  const script = queue([{ text: '', finishReason: 'stop', additionalContent: { output_items: [blankItem] } }, text()]);
  const { runtime } = world(script, modes({ blank_continuations: 0 }));

  expect((await runtime.send(session, 'Hello?')).empty).toBe(true);
  const hostItem = { ...blankItem, content: [{ type: 'output_text', text: 'host words' }] };
  await session.thread().record([{ type: 'assistant', content: 'host words', tool_calls: [], additional_content: { output_items: [hostItem] }, tool_approval_requests: [] }]);
  await runtime.send(session, 'Again?');

  const sent = script.requests[1]!.messages;
  expect(JSON.stringify(sent)).not.toContain('msg_blank_1');
  expect(sent.find((message) => message.content === 'host words')).toMatchObject({ type: 'assistant', additional_content: {} });
});
