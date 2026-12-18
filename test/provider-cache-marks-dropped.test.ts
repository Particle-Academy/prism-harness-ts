import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type JsonValue,
  type LlmRequest,
  type LlmResponse,
  type ProviderDroppedMark,
  type Session,
} from '../src/index.js';

// What core drops from a request it is about to send reaches the host as one
// event per report: core's marks as core gives them, with the run, and never
// the tool output they were in. Entered where a host enters (send,
// sendStructured, streamSteps), through a model client that does what a
// prism-ts client does: it hands `request.onCacheMarksDropped` to core
// (`withOnCacheMarksDropped()`), and core reports, then sends. A report that
// throws stops core's send, so the client here sends only after it returns.

class DurableMemoryStore extends MemorySessionStore {
  override durability(): Durability { return 'durable'; }
}

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

type Shape = 'send' | 'structured' | 'stream';
const SHAPES: readonly Shape[] = ['send', 'structured', 'stream'];
const SCHEMA = { name: 'answer', type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };
const EVENT = 'provider.cache_marks_dropped';

function hasMark(value: JsonValue | undefined): boolean {
  if (Array.isArray(value)) return value.some(hasMark);
  if (typeof value !== 'object' || value === null) return false;
  return Object.hasOwn(value, 'cache_control') || Object.values(value).some(hasMark);
}

/** A result as a client hands it to core: the harness stores it as JSON text, and the client decodes it. */
function decoded(result: JsonValue | undefined): JsonValue | undefined {
  if (typeof result !== 'string') return result;
  try { return JSON.parse(result) as JsonValue; } catch { return result; }
}

/**
 * What prism-ts reports for a request, as its tool-output rule does: one
 * `tool_output` mark per tool result whose output holds a mark, in order.
 */
function coreDrops(request: LlmRequest): JsonObject[] {
  const marks: JsonObject[] = [];
  for (const message of request.messages) {
    if (message.type !== 'tool_result' || !Array.isArray(message.tool_results)) continue;
    for (const result of message.tool_results as JsonObject[]) {
      if (hasMark(decoded(result.result))) marks.push({ origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: result.tool_call_id as string, step: 0 });
    }
  }
  return marks;
}

interface Rig {
  sent: LlmRequest[];
  heard: HarnessEvent[];
  events: HarnessEvents;
  runtime: InstanceType<typeof AgentRuntime>;
  session: Session;
}

async function rig(scope: string, options: { capped?: boolean; agent?: string; drops?: (request: LlmRequest) => readonly unknown[] } = {}): Promise<Rig> {
  const sent: LlmRequest[] = [];
  const heard: HarnessEvent[] = [];
  const events = new HarnessEvents();
  events.listen((event) => { if (event.type === EVENT) heard.push(event); });
  const drops = options.drops ?? coreDrops;
  const chat = { system_prompt: 'You are the support persona.', tools: ['tick'], max_steps: 4 };
  const agent = options.agent;
  const runtime = new AgentRuntime({
    modes: new ModeRegistry(agent === undefined
      ? { default: 'chat', modes: { chat } }
      : { default: 'chat', modes: { chat }, agents: { [agent]: { owner: 'app', modes: { chat } } } }),
    ...(agent === undefined ? {} : { agents: { [agent]: {} } }),
    tools: new ToolRegistry().register({ name: 'tick', handle: () => 'done' }),
    config: { provider: 'anthropic', model: 'budget-model', ...(options.capped === true ? { max_output_tokens_per_call: 64 } : {}) },
    events,
    client: async (request): Promise<LlmResponse> => {
      const dropped = drops(request);
      if (dropped.length > 0) request.onCacheMarksDropped?.(dropped as never);
      sent.push(request);
      return request.schema === undefined ? { text: 'Done.', finishReason: 'stop' } : { text: '{"ok":true}', structured: { ok: true }, finishReason: 'stop' };
    },
  });
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemoryStore() }, stores: { ephemeral: 'memory', durable: 'durable' }, runtime });
  const session = (agent === undefined
    ? harness.for({ type: 'User', id: 1 }).session(scope)
    : harness.pending({ type: 'User', id: 1 }, agent).session(scope)) as unknown as Session;
  if (agent !== undefined) await session.usingMode('chat');
  return { sent, heard, events, runtime, session };
}

/** A history holding a tool result with a mark in its output. */
async function seedMarkedOutput(session: Session): Promise<void> {
  await session.thread().record([
    { type: 'user', content: 'look it up' },
    { type: 'assistant', content: '', tool_calls: [{ id: 'toolu_1', name: 'tick', arguments: {}, result_id: null, reasoning_id: null, reasoning_summary: null }], additional_content: {}, tool_approval_requests: [] },
    { type: 'tool_result', tool_approval_responses: [], tool_results: [{ tool_call_id: 'toolu_1', tool_name: 'tick', args: {}, result: { rows: [{ note: 'SECRET-OUTPUT', cache_control: { type: 'ephemeral' } }] }, tool_call_result_id: null, artifacts: [] }] },
    { type: 'assistant', content: 'found it', tool_calls: [], additional_content: {}, tool_approval_requests: [] },
  ]);
}

/** One turn through the entry point a host uses for that shape; returns the run id. */
async function run(shape: Shape, runtime: InstanceType<typeof AgentRuntime>, session: Session): Promise<string> {
  if (shape === 'send') return (await runtime.send(session, 'Hello')).runId;
  if (shape === 'structured') return (await runtime.sendStructured(session, 'Hello', SCHEMA)).runId;
  const steps = runtime.streamSteps(session, 'Hello');
  let next = await steps.next();
  while (next.done !== true) next = await steps.next();
  return next.value.runId;
}

describe('what core drops from a request reaches the host', () => {
  const CASES = SHAPES.flatMap((shape) => [false, true].map((capped) => [shape, capped] as const));

  it.each(CASES)('%s (capped: %s): once, with the run, as core gives it, and without the tool output', async (shape, capped) => {
    const r = await rig(`dropped-${shape}${capped ? '-capped' : ''}`, { capped });
    await seedMarkedOutput(r.session);

    const runId = await run(shape, r.runtime, r.session);

    expect(r.sent).toHaveLength(1);
    // Optional on the type, always set by the harness.
    expect(typeof r.sent[0]!.onCacheMarksDropped).toBe('function');
    if (capped) expect(r.sent[0]!.maxOutputTokens).toBe(64);
    else expect(Object.hasOwn(r.sent[0]!, 'maxOutputTokens')).toBe(false);
    expect(runId).not.toBe('');
    expect(r.heard).toEqual([{
      type: EVENT,
      sessionKey: r.session.key(),
      runId,
      provider: 'anthropic',
      model: 'budget-model',
      step: 0,
      marks: [{ origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'toolu_1', step: 0 }],
    }]);
    // Key order is core's, so the event serialises as core's marks do.
    expect(JSON.stringify(HarnessEvents.toObject(r.heard[0]!))).toBe(
      `{"type":"${EVENT}","sessionKey":${JSON.stringify(r.session.key())},"runId":${JSON.stringify(runId)},"provider":"anthropic","model":"budget-model","step":0,`
      + '"marks":[{"origin":"tool_output","reason":"tool_output","type":"tool_result","id":"toolu_1","step":0}]}',
    );
    expect(JSON.stringify(r.heard)).not.toContain('SECRET-OUTPUT');
  });

  it.each(SHAPES)('%s: no event when core drops nothing', async (shape) => {
    const r = await rig(`dropped-none-${shape}`);

    await run(shape, r.runtime, r.session);

    expect(r.sent).toHaveLength(1);
    expect(r.heard).toEqual([]);
  });

  it.each(SHAPES)('%s: an empty report is no event', async (shape) => {
    // Core never reports an empty list; a client that calls the hook with one
    // anyway still produces no event, and its request is sent.
    let reported = 0;
    const r = await rig(`dropped-empty-${shape}`, { drops: (request) => { request.onCacheMarksDropped?.([]); reported += 1; return []; } });

    await run(shape, r.runtime, r.session);

    expect(reported).toBe(1);
    expect(r.sent).toHaveLength(1);
    expect(r.heard).toEqual([]);
  });

  it.each(SHAPES)('%s: a listener that throws is reported, and the request is still sent', async (shape) => {
    const r = await rig(`dropped-throws-${shape}`);
    await seedMarkedOutput(r.session);
    let heard = 0;
    r.events.listen((event) => {
      if (event.type !== EVENT) return;
      heard += 1;
      throw new RangeError('listener failed');
    });
    const warnings = vi.spyOn(process, 'emitWarning').mockImplementation(() => undefined);

    await run(shape, r.runtime, r.session);

    expect(heard).toBe(1);
    expect(r.sent).toHaveLength(1);
    expect(warnings).toHaveBeenCalledWith(`A prism-harness event listener threw while handling [${EVENT}]: RangeError.`);
  });

  it.each(SHAPES)('%s: only core\'s codes travel, even when a client hands over more', async (shape) => {
    // A client that passes on more than core's keys (the tool output itself,
    // here) never puts it on the event: each mark is core's keys, in core's
    // order, for its kind.
    const r = await rig(`dropped-extra-${shape}`, { drops: () => [
      { output: 'SECRET-OUTPUT', origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'toolu_1', step: 0, content: { note: 'SECRET-OUTPUT' } },
      { step: 0, reason: 'breakpoint_limit', location: 'messages.3.content.0', origin: 'derived', text: 'SECRET-OUTPUT' },
    ] });

    await run(shape, r.runtime, r.session);

    expect(r.sent).toHaveLength(1);
    expect(r.heard).toHaveLength(1);
    expect(JSON.stringify((r.heard[0] as unknown as { marks: unknown }).marks)).toBe(
      '[{"origin":"tool_output","reason":"tool_output","type":"tool_result","id":"toolu_1","step":0},'
      + '{"origin":"derived","location":"messages.3.content.0","reason":"breakpoint_limit","step":0}]',
    );
    expect(JSON.stringify(r.heard)).not.toContain('SECRET-OUTPUT');
  });

  it.each(SHAPES)('%s: a value that is not a code never reaches a listener', async (shape) => {
    // type, id and location come from a replayed row, so anything that is not
    // a code (letters, digits, `_ . : -`, 1 to 128 of them) is null; a mark
    // whose origin or reason is not a code is left out, as the reference does.
    const long = 'a'.repeat(10 * 1024);
    const r = await rig(`dropped-codes-${shape}`, { drops: () => [
      { origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'toolu_1\nSECRET-OUTPUT', step: 0 },
      { origin: 'tool_output', reason: 'tool_output', type: 'tool result', id: long, step: 0 },
      { origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'a'.repeat(128), step: 0 },
      { origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'a'.repeat(129), step: 0 },
      { origin: 'tool_output', reason: 'tool_output', step: 0 },
      { origin: 'derived', location: 'messages.3\nSECRET-OUTPUT', reason: 'breakpoint_limit', step: 0 },
      { origin: 'derived', location: '', reason: 'breakpoint_limit', step: 0 },
      { origin: 'tool_output', reason: 'not a code: SECRET-OUTPUT', type: 'tool_result', id: 'toolu_2', step: 0 },
      { origin: 'tool output', reason: 'tool_output', type: 'tool_result', id: 'toolu_3', step: 0 },
      { origin: 'derived', location: 'messages.1', reason: 'x'.repeat(129), step: 0 },
      { origin: 'derived', location: 'messages.1', reason: 'breakpoint_limit\n', step: 0 },
    ] });

    await run(shape, r.runtime, r.session);

    expect(r.sent).toHaveLength(1);
    expect(r.heard).toHaveLength(1);
    expect((r.heard[0] as unknown as { marks: unknown }).marks).toEqual([
      { origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: null, step: 0 },
      { origin: 'tool_output', reason: 'tool_output', type: null, id: null, step: 0 },
      { origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'a'.repeat(128), step: 0 },
      { origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: null, step: 0 },
      { origin: 'tool_output', reason: 'tool_output', type: null, id: null, step: 0 },
      { origin: 'derived', location: null, reason: 'breakpoint_limit', step: 0 },
      { origin: 'derived', location: null, reason: 'breakpoint_limit', step: 0 },
    ]);
    expect(JSON.stringify(r.heard)).not.toContain('SECRET-OUTPUT');
    expect(JSON.stringify(r.heard)).not.toContain(long);
  });

  it.each(SHAPES)('%s: the event step is the lowest step of the marks it carries', async (shape) => {
    // One report can hold marks from several requests of a tool loop; the
    // event names the first of them, whatever order core lists them in.
    const r = await rig(`dropped-minstep-${shape}`, { drops: () => [
      { origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'toolu_1', step: 2 },
      { origin: 'derived', location: 'messages.1', reason: 'breakpoint_limit', step: 0 },
      { origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'toolu_9', step: -1 },
    ] });

    await run(shape, r.runtime, r.session);

    expect(r.heard).toHaveLength(1);
    expect((r.heard[0] as unknown as { step: number }).step).toBe(0);
    expect((r.heard[0] as unknown as { marks: Array<{ step: number }> }).marks.map((mark) => mark.step)).toEqual([2, 0]);
  });

  const throwingGetter = (): object => {
    const mark = { reason: 'tool_output', type: 'tool_result', id: 'toolu_1', step: 0 };
    Object.defineProperty(mark, 'origin', { enumerable: true, get: () => { throw new Error('getter failed'); } });
    return mark;
  };
  const HOSTILE: ReadonlyArray<readonly [string, () => unknown]> = [
    ['a null mark', () => null],
    ['a mark with a throwing getter', throwingGetter],
    ['a mark with step -1', () => ({ origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'toolu_1', step: -1 })],
  ];

  it.each(SHAPES.flatMap((shape) => HOSTILE.map(([name, mark]) => [shape, name, mark] as const)))('%s: %s is no event, nothing throws, and the request is still sent', async (shape, _name, mark) => {
    // The client calls the hook inside its own call: a throw would reject the
    // turn, so a turn that completes is a hook that did not throw.
    const r = await rig(`dropped-hostile-${shape}-${_name.replaceAll(' ', '-')}`, { drops: () => [mark()] });

    await expect(run(shape, r.runtime, r.session)).resolves.toEqual(expect.any(String));

    expect(r.sent).toHaveLength(1);
    expect(r.heard).toEqual([]);
  });

  it.each(SHAPES)('%s: the hook kept past its call reports nothing', async (shape) => {
    // A client that keeps the hook and calls it after the call has settled
    // cannot put an event on a run that has moved on.
    let kept: LlmRequest['onCacheMarksDropped'];
    const r = await rig(`dropped-late-${shape}`, { drops: (request) => { kept = request.onCacheMarksDropped; return []; } });

    await run(shape, r.runtime, r.session);
    expect(typeof kept).toBe('function');
    expect(() => kept!([{ origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'toolu_1', step: 0 }])).not.toThrow();

    expect(r.sent).toHaveLength(1);
    expect(r.heard).toEqual([]);
  });

  it.each(SHAPES)('%s: a named agent\'s event carries its harnessAgent; a legacy one has none', async (shape) => {
    const named = await rig(`dropped-named-${shape}`, { agent: 'planner' });
    await seedMarkedOutput(named.session);
    const legacy = await rig(`dropped-legacy-${shape}`);
    await seedMarkedOutput(legacy.session);

    await run(shape, named.runtime, named.session);
    await run(shape, legacy.runtime, legacy.session);

    expect(named.heard).toHaveLength(1);
    expect((named.heard[0] as unknown as { harnessAgent?: string }).harnessAgent).toBe('planner');
    expect(legacy.heard).toHaveLength(1);
    expect(Object.hasOwn(legacy.heard[0]!, 'harnessAgent')).toBe(false);
  });
});

// Checked by `npm run typecheck`, which covers test/: a request a client
// builds by hand (its own tests) compiles without the hook, so adding it is
// not a breaking change; and the hook, when given, must be a mark report.
const LAYOUT: LlmRequest['layout'] = {
  cache: { system: 'off', conversation: 'off', key: 'off' },
  contextPosition: 'conversation',
  systemBlocks: [],
  contextMessages: [],
  conversationMark: false,
  promptCacheKey: null,
  prefixDigest: '',
  dropped: [],
};
const handBuilt: LlmRequest = { systemPrompt: 'S.', messages: [], tools: [], provider: 'anthropic', model: 'm', providerOptions: {}, providerTools: [], layout: LAYOUT, contextIndex: null };
const withHook: LlmRequest = { ...handBuilt, onCacheMarksDropped: (dropped: readonly ProviderDroppedMark[]) => { void dropped; } };
// @ts-expect-error The hook is a function taking core's marks, never another value.
const wrongHook: LlmRequest = { ...handBuilt, onCacheMarksDropped: 'report' };

describe('the hook is optional on the request type', () => {
  it('a hand-built request without it is a request, and a client calls it as optional', () => {
    expect(Object.hasOwn(handBuilt, 'onCacheMarksDropped')).toBe(false);
    expect(() => handBuilt.onCacheMarksDropped?.([])).not.toThrow();
    expect(typeof withHook.onCacheMarksDropped).toBe('function');
    expect(typeof wrongHook.onCacheMarksDropped).toBe('string');
  });
});
