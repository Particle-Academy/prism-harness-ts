import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  FallbackBinding,
  HarnessEvents,
  LimitWindows,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ProviderUnavailable,
  RunBudget,
  RunContext,
  RunLedger,
  Session,
  ToolRegistry,
  classifyAvailability,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type RuntimeConfig,
} from '../src/index.js';

// G-391.6 B: sequential provider fallback, at the public seams a host enters
// (runtime.send / sendStructured / streamSteps). The "provider" is a scripted
// fake LlmClient keyed by model; nothing leaves the process. Every key below
// is a FAKE value the test sets itself; no real credential is read.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

/** A price every model the tests use has. */
const PRICE = { inputPerMTok: 1, outputPerMTok: 2 };
const PRICING = {
  anthropic: { 'claude-a': PRICE },
  openai: { 'gpt-a': PRICE, 'gpt-b': PRICE, 'gpt-c': PRICE },
};

/** The fake key each provider's own credentials resolve to, by provider: a host client's own resolution. */
const KEYS: Record<string, string> = { anthropic: 'fake-anthropic-key-PRIMARY', openai: 'fake-openai-key-SECONDARY' };

type Reply = LlmResponse | Error | ((request: LlmRequest) => LlmResponse | Error | Promise<LlmResponse | Error>);

class Wire {
  readonly sent: { request: LlmRequest; key: string }[] = [];
  readonly replies = new Map<string, Reply[]>();
  ran = 0;

  reply(model: string, reply: Reply): this {
    this.replies.set(model, [...(this.replies.get(model) ?? []), reply]);
    return this;
  }

  models(): string[] {
    return this.sent.map((entry) => entry.request.model);
  }

  body(index: number): string {
    return JSON.stringify(this.sent[index]!.request.messages);
  }

  readonly client = async (request: LlmRequest): Promise<LlmResponse> => {
    // The host client resolves credentials from the provider it is asked for.
    this.sent.push({ request, key: KEYS[request.provider] ?? 'none' });
    const next = this.replies.get(request.model)?.shift();
    if (next === undefined) throw new Error(`No scripted reply for ${request.model}`);
    const value = typeof next === 'function' ? await next(request) : next;
    if (value instanceof Error) throw value;
    return value;
  };
}

const overloaded = (): Error => new ProviderUnavailable('overloaded', { status: 529 });
const text = (value: string, extra: Partial<LlmResponse> = {}): LlmResponse => ({ text: value, finishReason: 'stop', costUsd: 0.01, ...extra });
const tick = (id = 'call_1', extra: Partial<LlmResponse> = {}): LlmResponse => ({
  text: '', finishReason: 'tool_calls', costUsd: 0.01, toolCalls: [{ id, name: 'tick', arguments: {} }], ...extra,
});

class Rig {
  readonly wire = new Wire();
  readonly events: HarnessEvent[] = [];
  readonly waits: number[] = [];
  readonly windows: LimitWindows;
  clock = 1_000_000;
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;
  readonly durable = new Store('durable');
  readonly ephemeralStore = new Store('volatile');
  /** What the tick tool throws after it has run, when set. */
  tickError: Error | null = null;
  /** Awaited inside each wait between attempts. */
  onWait: (() => Promise<void>) | null = null;

  constructor(mode: ModeConfig, config: RuntimeConfig = {}, baseUrl?: (provider: string) => string | null) {
    const events = new HarnessEvents();
    events.listen((event) => { this.events.push(event); });
    this.windows = new LimitWindows(() => this.clock);
    const modes = new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'Work.', tools: ['tick'], ...mode } } });
    const tools = new ToolRegistry().register({ name: 'tick', handle: () => { this.ran += 1; if (this.tickError !== null) throw this.tickError; return 'ticked'; } });
    this.runtime = new AgentRuntime({
      modes, tools, events, client: this.wire.client,
      config: { pricing: PRICING, ...config },
      limitWindows: this.windows,
      fallbackTimer: { wait: async (ms: number) => { this.waits.push(ms); await this.onWait?.(); } },
      ...(baseUrl === undefined ? {} : { providerBaseUrl: baseUrl }),
    });
    const durable = this.durable, ephemeral = this.ephemeralStore;
    this.harness = new PrismHarness({ drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime: this.runtime });
  }

  get ran(): number { return this.wire.ran; }
  set ran(value: number) { this.wire.ran = value; }

  session(): Session {
    return this.harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
  }

  of<T extends HarnessEvent['type']>(type: T): Extract<HarnessEvent, { type: T }>[] {
    return this.events.filter((event): event is Extract<HarnessEvent, { type: T }> => event.type === type);
  }

  async assistantRows(): Promise<JsonObject[]> {
    return (await this.session().thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'assistant');
  }
}

/**
 * Each call on the request with the result that answers it, as the client
 * receives them. With prism-ts these become the provider's wire: for OpenAI
 * a call's `id` is the function_call item id and its `result_id` the
 * `call_id`, and the result's `tool_call_result_id` is the
 * function_call_output's `call_id` (maps/message-map.ts). A `call_id` that
 * is null, or that matches nothing, is refused by the provider.
 */
function pairs(request: LlmRequest): { call: JsonObject; result: JsonObject | null }[] {
  const out: { call: JsonObject; result: JsonObject | null }[] = [];
  const results = request.messages.flatMap((row) => (row.type === 'tool_result' && Array.isArray(row.tool_results) ? row.tool_results as JsonObject[] : []));
  for (const row of request.messages) {
    if (row.type !== 'assistant' || !Array.isArray(row.tool_calls)) continue;
    for (const call of row.tool_calls as JsonObject[]) {
      const result = results.find((entry) => entry.tool_call_id === call.id) ?? null;
      out.push({
        call: { id: call.id ?? null, result_id: call.result_id ?? null },
        result: result === null ? null : { tool_call_id: result.tool_call_id ?? null, tool_call_result_id: result.tool_call_result_id ?? null, result: result.result ?? null },
      });
    }
  }

  return out;
}

const primary = { provider: 'anthropic', model: 'claude-a' };
const withChain = (fallback: unknown[], extra: ModeConfig = {}): ModeConfig => ({ ...primary, fallback, ...extra } as ModeConfig);
const capped = (steps = 8): RunContext => RunContext.root('host_run', new RunBudget(steps, 1.0));

describe('G-391.6 B: sequential provider fallback', () => {
  it('falls back on a 529 to the listed secondary, counting and charging both attempts on the one ledger', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', text('from the secondary'));
    const run = capped();

    const response = await r.runtime.send(r.session(), 'go', undefined, run);

    expect(response.text).toBe('from the secondary');
    expect(r.wire.models()).toEqual(['claude-a', 'gpt-a']);
    expect(run.ledger.steps).toBe(2);
    expect(run.ledger.costUsd).toBeCloseTo(0.01);
    expect(run.ledger.unmeteredRuns).toBe(0);
    const fell = r.of('run.fell_back');
    expect(fell).toHaveLength(1);
    expect(fell[0]).toMatchObject({
      reason: 'overloaded',
      from: { provider: 'anthropic', model: 'claude-a', account: null },
      to: { provider: 'openai', model: 'gpt-a', account: null },
      primaryMayStillBill: false,
      cacheLost: true,
      runId: response.runId,
    });
    // The thread records which binding answered the step.
    const [assistant] = await r.assistantRows();
    expect((assistant!.additional_content as JsonObject).harness_answered_by).toEqual({ provider: 'openai', model: 'gpt-a', account: null });
  });

  it.each([
    ['invalid request (duck-typed status)', Object.assign(new Error('bad'), { status: 400 })],
    ['permission (statusCode)', Object.assign(new Error('no'), { statusCode: 403 })],
    ['refusal marker', Object.assign(new Error('refused'), { code: 'response_refused', status: 503 })],
    ['a plain error', new Error('plain')],
  ])('never falls back on %s', async (_label, failure) => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    r.wire.reply('claude-a', failure);

    await expect(r.runtime.send(r.session(), 'go')).rejects.toBe(failure);
    expect(r.wire.models()).toEqual(['claude-a']);
    expect(r.of('run.fell_back')).toHaveLength(0);
  });

  it('classifies only availability failures as fallback triggers', () => {
    expect(classifyAvailability(new ProviderUnavailable('rate_limited', { status: 429 }))).toBe('rate_limited');
    expect(classifyAvailability(new ProviderUnavailable('overloaded'))).toBe('overloaded');
    expect(classifyAvailability(new ProviderUnavailable('server_error', { status: 503 }))).toBe('server_error');
    expect(classifyAvailability(new ProviderUnavailable('connection'))).toBe('connection');
    // Duck typing: a numeric status / statusCode by the one status rule.
    expect(classifyAvailability(Object.assign(new Error('x'), { status: 429 }))).toBe('rate_limited');
    expect(classifyAvailability(Object.assign(new Error('x'), { status: 529 }))).toBe('overloaded');
    expect(classifyAvailability(Object.assign(new Error('x'), { statusCode: 502 }))).toBe('server_error');
    expect(classifyAvailability(Object.assign(new Error('x'), { status: 400 }))).toBeNull();
    expect(classifyAvailability(Object.assign(new Error('x'), { status: 413 }))).toBeNull();
    expect(classifyAvailability(Object.assign(new Error('x'), { status: '503' }))).toBeNull();
    expect(classifyAvailability(new Error('plain'))).toBeNull();
    expect(classifyAvailability('a string')).toBeNull();
    expect(classifyAvailability(null)).toBeNull();
    // A refusal wrapped around (or wrapping) a 5xx is still a refusal.
    const refusal = Object.assign(new Error('no'), { code: 'response_refused' });
    expect(classifyAvailability(new Error('wrap', { cause: refusal }))).toBeNull();
    expect(classifyAvailability(Object.assign(new Error('w', { cause: refusal }), { status: 503 }))).toBeNull();
    // A cause that IS an availability failure is found.
    expect(classifyAvailability(new Error('wrap', { cause: Object.assign(new Error('x'), { status: 503 }) }))).toBe('server_error');
    // The harness's own refusals (cancel, budget, lock) are never triggers.
    expect(classifyAvailability(new Error('w', { cause: new (class extends Error {})('x') }))).toBeNull();
    // A deadline is never a trigger (G-430 composes): by code, by name, by a transport timeout.
    expect(classifyAvailability(Object.assign(new Error('d'), { code: 'step_deadline_exceeded', status: 503 }))).toBeNull();
    expect(classifyAvailability(Object.assign(new Error('d'), { code: 'stream_deadline_exceeded' }))).toBeNull();
    expect(classifyAvailability(new ProviderUnavailable('connection', { message: 'cURL error 28: Operation timed out' }))).toBeNull();
    expect(classifyAvailability(new ProviderUnavailable('connection', { message: 'The request TIMED OUT' }))).toBeNull();
    expect(classifyAvailability(new Error('step', { cause: new ProviderUnavailable('connection', { message: 'timed out' }) }))).toBeNull();
    expect(classifyAvailability(Object.assign(new Error('t'), { name: 'TimeoutError' }))).toBeNull();
    expect(classifyAvailability(Object.assign(new Error('t'), { name: 'AbortError', status: 503 }))).toBeNull();
    expect(classifyAvailability(Object.assign(new Error('c'), { code: 'ETIMEDOUT' }))).toBeNull();
    expect(classifyAvailability(Object.assign(new Error('c'), { code: 'ECONNREFUSED' }))).toBe('connection');
    expect(classifyAvailability(new TypeError('fetch failed', { cause: Object.assign(new Error('c'), { code: 'ECONNRESET' }) }))).toBe('connection');
    // "stalled" is reserved for G-391.5: nothing produces it.
    expect(() => new ProviderUnavailable('stalled' as never)).toThrow(TypeError);
  });

  it('never calls a provider the host did not list (hostile run narrowing)', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    const failure = overloaded();
    r.wire.reply('claude-a', failure);
    // The run names a binding the mode does not list, and leaves out the one it does.
    const context = RunContext.root('host_run', new RunBudget(8)).withFallback([{ provider: 'openai', model: 'gpt-c' }]);

    await expect(r.runtime.send(r.session(), 'go', undefined, context)).rejects.toBe(failure);
    expect(r.wire.models()).toEqual(['claude-a']);
  });

  it('an empty run list turns fallback off; a run list keeps the mode order', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }, { provider: 'openai', model: 'gpt-b' }]));
    r.wire.reply('claude-a', overloaded()).reply('claude-a', overloaded()).reply('gpt-b', text('b'));
    await expect(r.runtime.send(r.session(), 'go', undefined, RunContext.root('h', new RunBudget(8)).withFallback([]))).rejects.toBeInstanceOf(ProviderUnavailable);
    expect(r.wire.models()).toEqual(['claude-a']);

    const narrowed = RunContext.root('h2', new RunBudget(8)).withFallback([{ provider: 'openai', model: 'gpt-b' }]);
    expect((await r.runtime.send(r.session(), 'go', undefined, narrowed)).text).toBe('b');
    expect(r.wire.models()).toEqual(['claude-a', 'claude-a', 'gpt-b']);
  });

  it.each([
    ['trailing space', { provider: 'openai ', model: 'gpt-a' }],
    ['zero-width', { provider: 'open​ai', model: 'gpt-a' }],
    ['fullwidth', { provider: 'ｏpenai', model: 'gpt-a' }],
    ['leading dash', { provider: '-openai', model: 'gpt-a' }],
    ['extra key', { provider: 'openai', model: 'gpt-a', api_key: 'x' }],
    ['non-string account', { provider: 'openai', model: 'gpt-a', account: 7 }],
    ['not a map', 'openai'],
    ['a list', ['openai', 'gpt-a']],
    ['null', null],
    ['too long', { provider: 'o'.repeat(129), model: 'gpt-a' }],
  ])('refuses a near-miss binding (%s) rather than normalising it', async (_label, entry) => {
    expect(() => RunContext.root('h', new RunBudget(8)).withFallback([entry] as never)).toThrow(/fallback/);
    const r = new Rig(withChain([entry]));
    await expect(r.runtime.modeOf(r.session())).rejects.toThrow(TypeError);
  });

  it('refuses a malformed mode fallback list at resolution, never reading it as empty', () => {
    const resolve = (fallback: unknown): unknown => new ModeRegistry({ modes: { chat: { fallback } as ModeConfig } }).resolve('chat');
    expect(() => resolve({ provider: 'openai', model: 'gpt-a' })).toThrow(/fallback/);
    expect(() => resolve([{ provider: 'openai' }])).toThrow(/fallback/);
    expect(() => resolve([{ provider: 'openai', model: 'a' }, { provider: 'openai', model: 'a' }])).toThrow(/fallback/);
    expect(() => resolve(Array.from({ length: 9 }, (_v, i) => ({ provider: 'openai', model: `m${i}` })))).toThrow(/fallback/);
    expect(() => resolve('openai')).toThrow(TypeError);
    // Absent or null: no fallback. Eight distinct entries: accepted.
    expect((new ModeRegistry({ modes: { chat: {} } }).resolve('chat')).fallback).toEqual([]);
    const eight = resolve(Array.from({ length: 8 }, (_v, i) => ({ provider: 'openai', model: `m${i}`, account: null }))) as { fallback: FallbackBinding[] };
    expect(eight.fallback.map((binding) => binding.toJSON())[0]).toEqual({ provider: 'openai', model: 'm0', account: null });
  });

  it('defaults: no fallback list, step_retries 2, fallback_backoff_ms 0', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }, { provider: 'openai', model: 'gpt-b' }, { provider: 'openai', model: 'gpt-c' }]));
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', overloaded()).reply('gpt-b', overloaded()).reply('gpt-c', text('c'));

    await expect(r.runtime.send(r.session(), 'go')).rejects.toBeInstanceOf(ProviderUnavailable);
    // One call plus step_retries (2): three attempts, never gpt-c.
    expect(r.wire.models()).toEqual(['claude-a', 'gpt-a', 'gpt-b']);
    expect(r.waits).toEqual([]);
    expect(() => new AgentRuntime({ client: r.wire.client, modes: new ModeRegistry(), tools: new ToolRegistry(), config: { step_retries: -1 } })).toThrow(/step_retries/);
    expect(() => new AgentRuntime({ client: r.wire.client, modes: new ModeRegistry(), tools: new ToolRegistry(), config: { fallback_backoff_ms: 1.5 } })).toThrow(/fallback_backoff_ms/);
  });

  it.each([['capped', true], ['uncapped', false]])('refuses an unpriced binding at run start, before any call (%s)', async (_label, isCapped) => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-unpriced' }]));

    await expect(r.runtime.send(r.session(), 'go', undefined, isCapped ? capped() : undefined)).rejects.toMatchObject({ code: 'budget_unpriced', message: expect.stringContaining('prices') });
    expect(r.wire.sent).toEqual([]);
  });

  it('refuses a malformed price as unpriced (a NaN rate, a negative rate, a missing output rate)', async () => {
    for (const price of [{ inputPerMTok: Number.NaN, outputPerMTok: 1 }, { inputPerMTok: -1, outputPerMTok: 1 }, { inputPerMTok: 1 }]) {
      const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]), { pricing: { ...PRICING, openai: { 'gpt-a': price } } as never });
      await expect(r.runtime.send(r.session(), 'go')).rejects.toMatchObject({ code: 'budget_unpriced' });
      expect(r.wire.sent).toEqual([]);
    }
  });

  it('checks nothing new for a mode with no list: an unpriced primary still runs', async () => {
    const r = new Rig({ provider: 'local', model: 'unpriced' });
    r.wire.reply('unpriced', text('fine'));
    expect((await r.runtime.send(r.session(), 'go')).text).toBe('fine');
  });

  it('skips a binding that would need a provider file re-uploaded', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    const failure = overloaded();
    r.wire.reply('claude-a', failure);

    await expect(r.runtime.send(r.session(), 'read it', undefined, undefined, [{ kind: 'document', file_id: 'file_anthropic_1' }])).rejects.toBe(failure);
    expect(r.wire.models()).toEqual(['claude-a']);
    expect(r.of('run.fallback_skipped')).toEqual([expect.objectContaining({ reason: 'non_portable_content', binding: { provider: 'openai', model: 'gpt-a', account: null } })]);
    expect(r.of('run.fell_back')).toHaveLength(0);
  });

  it('a file id stays portable to another model of the same provider and account', async () => {
    const r = new Rig({ provider: 'openai', model: 'gpt-a', fallback: [{ provider: 'openai', model: 'gpt-b' }] } as ModeConfig);
    r.wire.reply('gpt-a', overloaded()).reply('gpt-b', text('b'));
    expect((await r.runtime.send(r.session(), 'read it', undefined, undefined, [{ kind: 'document', file_id: 'file_1' }])).text).toBe('b');
  });

  it('sends each binding only its own provider: credentials and provider options never follow a hop', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a', account: 'team-b' }], { provider_options: { thinking: { budget: 'SECRET-ANTHROPIC-OPTION' } } }));
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', text('ok'));

    await r.runtime.send(r.session(), 'go');

    const [first, second] = r.wire.sent;
    expect(first!.request.provider).toBe('anthropic');
    expect(first!.key).toBe(KEYS.anthropic);
    expect(first!.request.providerOptions).toEqual({ thinking: { budget: 'SECRET-ANTHROPIC-OPTION' } });
    expect(second!.request.provider).toBe('openai');
    expect(second!.request.model).toBe('gpt-a');
    expect(second!.key).toBe(KEYS.openai);
    expect(second!.request.providerOptions).toEqual({});
    // The account names a limit window only: it is never on the request.
    const flat = JSON.stringify(second!.request);
    expect(flat).not.toContain('team-b');
    expect(flat).not.toContain('SECRET-ANTHROPIC-OPTION');
    expect(flat).not.toContain(KEYS.anthropic);
  });

  it('passes over a binding whose tightest known window is empty, and treats an unread window as unknown', async () => {
    const r = new Rig(withChain([
      { provider: 'openai', model: 'gpt-a', account: 'team-a' },
      { provider: 'openai', model: 'gpt-b', account: 'team-b' },
    ]));
    r.wire.reply('claude-a', overloaded()).reply('gpt-b', text('from b'));
    // team-a: one roomy window and one empty one; the tightest decides.
    r.windows.observe(new FallbackBinding('openai', 'gpt-a', 'team-a'), [
      { name: 'requests', limit: 100, remaining: 90, resetsAt: 1_000_060 },
      { name: 'tokens', limit: 1000, remaining: 0, resetsAt: 1_000_060 },
    ]);

    expect(r.windows.state(new FallbackBinding('openai', 'gpt-b', 'team-b'))).toBe('unknown');
    expect((await r.runtime.send(r.session(), 'go')).text).toBe('from b');
    expect(r.wire.models()).toEqual(['claude-a', 'gpt-b']);
    expect(r.of('run.fallback_skipped')).toEqual([expect.objectContaining({ reason: 'limit_exhausted', binding: { provider: 'openai', model: 'gpt-a', account: 'team-a' } })]);
    // Once the window resets it is unknown again, never still full.
    r.clock = 1_000_061;
    expect(r.windows.state(new FallbackBinding('openai', 'gpt-a', 'team-a'))).toBe('unknown');
  });

  it('marks a 429 binding full until its retry-after (60 s without one), then unknown', () => {
    let now = 500;
    const windows = new LimitWindows(() => now);
    const binding = new FallbackBinding('openai', 'gpt-a');
    windows.observe(binding, [], true, 30);
    expect(windows.state(binding)).toBe('exhausted');
    now = 530;
    expect(windows.state(binding)).toBe('unknown');
    windows.observe(binding, [], true, null);
    now = 589;
    expect(windows.state(binding)).toBe('exhausted');
    now = 590;
    expect(windows.state(binding)).toBe('unknown');
    // A window with headroom reads available; a negative remaining clamps to zero.
    windows.observe(binding, [{ name: 'r', limit: 5, remaining: 3, resetsAt: null }]);
    expect(windows.state(binding)).toBe('available');
    windows.observe(binding, [{ name: 'r', limit: 5, remaining: -4, resetsAt: null }]);
    expect(windows.state(binding)).toBe('exhausted');
    // Another account's window is its own.
    expect(windows.state(new FallbackBinding('openai', 'gpt-a', 'other'))).toBe('unknown');
  });

  it('a 429 marks the failed binding full for the next run; a response reports its windows', async () => {
    const r = new Rig({ provider: 'openai', model: 'gpt-a', fallback: [{ provider: 'anthropic', model: 'claude-a' }] } as ModeConfig);
    r.wire.reply('gpt-a', new ProviderUnavailable('rate_limited', { status: 429, retryAfter: 120 }))
      .reply('claude-a', text('ok', { rateLimits: [{ name: 'requests', limit: 10, remaining: 0, resetsAt: 1_000_030 }] }));

    await r.runtime.send(r.session(), 'go');

    expect(r.windows.state(new FallbackBinding('openai', 'gpt-a'))).toBe('exhausted');
    expect(r.windows.state(new FallbackBinding('anthropic', 'claude-a'))).toBe('exhausted');
    r.clock = 1_000_121;
    expect(r.windows.state(new FallbackBinding('openai', 'gpt-a'))).toBe('unknown');
  });

  it('sends a fallback binding no other model\'s own content, and stores the original', async () => {
    const r = new Rig({ provider: 'openai', model: 'gpt-a', fallback: [{ provider: 'openai', model: 'gpt-b' }] } as ModeConfig);
    r.wire.reply('gpt-a', {
      text: '', finishReason: 'tool_calls', costUsd: 0.01,
      toolCalls: [{ id: 'call_1', name: 'tick', arguments: {}, resultId: 'fc_1', reasoningId: 'rs_OWN_gpt-a', reasoningSummary: ['SUMMARY-OWN-gpt-a'] }],
      additionalContent: { reasoning: 'ENC-OWN-gpt-a', thinking_signature: 'SIG-OWN-gpt-a' },
    })
      .reply('gpt-a', new ProviderUnavailable('server_error', { status: 500 }))
      .reply('gpt-b', text('done'));

    await r.runtime.send(r.session(), 'go');

    expect(r.wire.models()).toEqual(['gpt-a', 'gpt-a', 'gpt-b']);
    expect(r.ran).toBe(1);
    // Positive control: the primary's own retry carried its own content.
    expect(r.wire.body(1)).toContain('ENC-OWN-gpt-a');
    expect(r.wire.body(1)).toContain('rs_OWN_gpt-a');
    // The fallback binding never sees it, but keeps the call, its ids and its result.
    for (const own of ['ENC-OWN-gpt-a', 'SIG-OWN-gpt-a', 'rs_OWN_gpt-a', 'SUMMARY-OWN-gpt-a']) expect(r.wire.body(2)).not.toContain(own);
    expect(r.wire.body(2)).toContain('call_1');
    expect(r.wire.body(2)).toContain('ticked');
    // The call's pairing ids are the call's, not the binding's: they travel.
    expect(r.wire.body(2)).toContain('fc_1');
    // The stored step is the original, its own content intact, recorded once.
    const stored = await r.assistantRows();
    expect(JSON.stringify(stored)).toContain('ENC-OWN-gpt-a');
    expect(JSON.stringify(stored)).toContain('rs_OWN_gpt-a');
    expect(stored).toHaveLength(2);
    // The primary's step carries the primary's mark; the answer the fallback's.
    expect((stored[0]!.additional_content as JsonObject).harness_answered_by).toEqual({ provider: 'openai', model: 'gpt-a', account: null });
    expect((stored[1]!.additional_content as JsonObject).harness_answered_by).toEqual({ provider: 'openai', model: 'gpt-b', account: null });
  });

  it('never runs a tool twice: a step whose tool ran is not asked again elsewhere', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    r.wire.reply('claude-a', tick('call_1', { additionalContent: { thinking: 'T', thinking_signature: 'SIG-ANTHROPIC-OWN' } }))
      .reply('claude-a', overloaded()).reply('gpt-a', text('done'));

    await r.runtime.send(r.session(), 'go');

    expect(r.ran).toBe(1);
    expect(r.wire.models()).toEqual(['claude-a', 'claude-a', 'gpt-a']);
    expect(r.wire.body(2)).not.toContain('SIG-ANTHROPIC-OWN');
    expect(r.wire.body(2)).toContain('ticked');
  });

  it('the run stays on the binding that answered (sticky); the next run starts on the primary again', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', tick()).reply('gpt-a', text('second step'))
      .reply('claude-a', text('next run'));

    expect((await r.runtime.send(r.session(), 'go')).text).toBe('second step');
    expect((await r.runtime.send(r.session(), 'again')).text).toBe('next run');
    expect(r.wire.models()).toEqual(['claude-a', 'gpt-a', 'gpt-a', 'claude-a']);
    // The primary is sent the fallback's step as a copy: its own marks only.
    expect(r.wire.body(3)).toContain('ticked');
  });

  it('keeps a parked approval through a fallback', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }], { requires_approval: ['tick'] }));
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', tick());

    const response = await r.runtime.send(r.session(), 'go');

    expect(response.finishReason).toBe('awaiting_approval');
    expect(response.pendingApprovals).toHaveLength(1);
    expect(r.ran).toBe(0);
  });

  it('a parked approval is sent to the next binding unchanged in what it asks', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }], { requires_approval: ['tick'] }));
    r.wire.reply('claude-a', tick('call_1', { additionalContent: { thinking_signature: 'SIG-A' } }));
    const parked = await r.runtime.send(r.session(), 'go');
    await r.runtime.decide(r.session(), parked.pendingApprovals[0]!.id, true);
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', text('done'));

    expect((await r.runtime.send(r.session(), '')).text).toBe('done');
    expect(r.ran).toBe(1);
    expect(r.wire.body(2)).toContain(parked.pendingApprovals[0]!.id);
    expect(r.wire.body(2)).not.toContain('SIG-A');
  });

  it('counts every attempt against the step budget: a fallback never resets it', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    r.wire.reply('claude-a', overloaded());

    await expect(r.runtime.send(r.session(), 'go', undefined, RunContext.root('h', new RunBudget(1)))).rejects.toThrow();
    expect(r.wire.models()).toEqual(['claude-a']);
    expect(r.of('run.fell_back')).toHaveLength(0);
  });

  it('caps a step at one call plus step_retries attempts', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }, { provider: 'openai', model: 'gpt-b' }]), { step_retries: 1 });
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', overloaded()).reply('gpt-b', text('never'));

    await expect(r.runtime.send(r.session(), 'go')).rejects.toBeInstanceOf(ProviderUnavailable);
    expect(r.wire.models()).toEqual(['claude-a', 'gpt-a']);
  });

  it('step_retries is read per named agent', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]), { step_retries: 0 });
    r.wire.reply('claude-a', overloaded());
    await expect(r.runtime.send(r.session(), 'go')).rejects.toBeInstanceOf(ProviderUnavailable);
    expect(r.wire.models()).toEqual(['claude-a']);
  });

  it('waits through the injected timer between attempts', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]), { fallback_backoff_ms: 250 });
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', text('ok'));

    await r.runtime.send(r.session(), 'go');

    expect(r.waits).toEqual([250]);
  });

  it('caps the wait between attempts at 5000 ms (READY R8)', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]), { fallback_backoff_ms: 600_000 });
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', text('ok'));

    await r.runtime.send(r.session(), 'go');

    expect(r.waits).toEqual([5000]);
  });

  it('never falls back after the run was cancelled during the attempt', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    const run = RunContext.root('h', new RunBudget(8));
    const failure = overloaded();
    r.wire.reply('claude-a', () => { run.ledger.cancel('host stop'); return failure; });

    await expect(r.runtime.send(r.session(), 'go', undefined, run)).rejects.toBe(failure);
    expect(r.wire.models()).toEqual(['claude-a']);
  });

  it('never falls back after a cancel from another process during the failing attempt', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }, { provider: 'openai', model: 'gpt-b' }]));
    const failure = overloaded();
    let outcome = '';
    // Another process: its own Session object over the same stores, writing only the durable flag.
    r.wire.reply('claude-a', async () => {
      const other = r.session();
      outcome = await other.cancel((await other.run())!.id);
      return failure;
    });

    await expect(r.runtime.send(r.session(), 'go')).rejects.toBeDefined();

    expect(outcome).toBe('ok');
    expect(r.wire.models()).toEqual(['claude-a']);
    expect(r.of('run.fell_back')).toEqual([]);
  });

  it('a cancel from another process during the wait between attempts makes no further attempt', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]), { fallback_backoff_ms: 250 });
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', text('ok'));
    let outcome = '';
    r.onWait = async () => {
      const other = r.session();
      outcome = await other.cancel((await other.run())!.id);
    };

    await expect(r.runtime.send(r.session(), 'go')).rejects.toBeDefined();

    expect(r.waits).toEqual([250]);
    expect(outcome).toBe('ok');
    expect(r.wire.models()).toEqual(['claude-a']);
  });

  it('a run whose lease another worker took during the failing attempt makes no further attempt', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    r.wire.reply('claude-a', async () => {
      // Another worker takes the session over: the lease's token changes.
      const key = `${r.session().key()}:lease`;
      for (const store of [r.durable, r.ephemeralStore]) {
        const lease = await store.get(key);
        if (lease !== null) await store.put(key, { ...lease, token: 'f'.repeat(32) });
      }
      return overloaded();
    }).reply('gpt-a', text('ok'));

    await expect(r.runtime.send(r.session(), 'go')).rejects.toMatchObject({ code: 'session_lock_lost' });

    expect(r.wire.models()).toEqual(['claude-a']);
  });

  it.each([['uncapped', false], ['capped', true]])('falls back in a stream when nothing reached the host yet (%s)', async (_label, isCapped) => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', text('streamed'));

    let streamed = '';
    let starts = 0;
    for await (const step of r.runtime.streamSteps(r.session(), 'go', undefined, isCapped ? capped() : undefined)) {
      if (step.type === 'text') streamed += (step as unknown as { delta: string }).delta;
      if (step.type === 'step_start') starts += 1;
    }

    expect(streamed).toBe('streamed');
    expect(starts).toBe(1);
    expect(r.wire.models()).toEqual(['claude-a', 'gpt-a']);
    expect(r.of('run.fell_back')).toHaveLength(1);
  });

  it('falls back in a structured turn', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', { text: '{"ok":true}', structured: { ok: true }, finishReason: 'stop', costUsd: 0.01 });
    const schema = { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };

    const response = await r.runtime.sendStructured(r.session(), 'go', schema);

    expect(response.structured).toEqual({ ok: true });
    expect(r.wire.models()).toEqual(['claude-a', 'gpt-a']);
    expect(r.wire.sent[1]!.request.schema).toEqual(schema);
  });

  it('changes nothing for a mode with no fallback list', async () => {
    const r = new Rig({ provider: 'anthropic', model: 'claude-a' });
    const failure = overloaded();
    r.wire.reply('claude-a', text('first')).reply('claude-a', failure);

    await r.runtime.send(r.session(), 'one');
    await expect(r.runtime.send(r.session(), 'go')).rejects.toBe(failure);
    expect(r.wire.models()).toEqual(['claude-a', 'claude-a']);
    const rows = await r.assistantRows();
    expect(rows).toHaveLength(1);
    // No mark is written for a run with no chain: rows are unchanged.
    expect(Object.hasOwn(rows[0]!.additional_content as JsonObject, 'harness_answered_by')).toBe(false);
    expect(r.of('run.fell_back')).toHaveLength(0);
  });

  it('a chain that lists only the primary is no chain', async () => {
    const r = new Rig(withChain([primary]));
    r.wire.reply('claude-a', text('x'));
    await r.runtime.send(r.session(), 'go');
    expect(Object.hasOwn((await r.assistantRows())[0]!.additional_content as JsonObject, 'harness_answered_by')).toBe(false);
  });

  it('every binding is tried at most once per step, the primary included', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]), { step_retries: 5 });
    const last = overloaded();
    r.wire.reply('claude-a', overloaded()).reply('gpt-a', last);
    await expect(r.runtime.send(r.session(), 'go')).rejects.toBeInstanceOf(ProviderUnavailable);
    expect(r.wire.models()).toEqual(['claude-a', 'gpt-a']);
  });
  // -- the round-1 review of the reference (F4, F6, F7, F10) ----------------

  it('F4: a tool that ran and then threw a connection error is never a fallback trigger', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    r.tickError = Object.assign(new Error('socket reset'), { code: 'ECONNRESET', status: 503 });
    r.wire.reply('claude-a', tick('call_1')).reply('claude-a', text('after the tool'));

    const response = await r.runtime.send(r.session(), 'go');

    expect(response.text).toBe('after the tool');
    expect(r.wire.models()).toEqual(['claude-a', 'claude-a']);
    expect(r.ran).toBe(1);
    expect(r.of('run.fell_back')).toHaveLength(0);
  });

  it('F6/F7: history another binding answered is stripped for the next binding even when the run has no fallback plan', async () => {
    const r = new Rig({ provider: 'openai', model: 'gpt-a', fallback: [{ provider: 'openai', model: 'gpt-b' }] } as ModeConfig);
    r.wire.reply('gpt-a', new ProviderUnavailable('server_error', { status: 500 }))
      .reply('gpt-b', {
        text: '', finishReason: 'tool_calls', costUsd: 0.01,
        toolCalls: [{ id: 'call_1', name: 'tick', arguments: {}, resultId: 'fc_B', reasoningId: 'rs_OWN_gpt-b', reasoningSummary: ['SUMMARY-OWN-gpt-b'] }],
        additionalContent: { reasoning: 'ENC-OWN-gpt-b' },
      })
      .reply('gpt-b', text('first done'))
      .reply('gpt-a', text('second done'));
    await r.runtime.send(r.session(), 'go');

    // Fallback off for this turn: no plan at all, answered by the mode's own binding.
    const off = new RunContext(RunLedger.start('host-root'), new RunBudget(8)).withFallback([]);
    expect((await r.runtime.send(r.session(), 'again', undefined, off)).text).toBe('second done');

    const last = r.wire.sent.length - 1;
    expect(r.wire.sent[last]!.request.model).toBe('gpt-a');
    for (const own of ['ENC-OWN-gpt-b', 'rs_OWN_gpt-b', 'SUMMARY-OWN-gpt-b']) expect(r.wire.body(last)).not.toContain(own);
    expect(pairs(r.wire.sent[last]!.request)).toEqual([{ call: { id: 'call_1', result_id: 'fc_B' }, result: { tool_call_id: 'call_1', tool_call_result_id: 'fc_B', result: 'ticked' } }]);
  });

  it('F6: a stored mark naming another binding strips a plain mode\'s history too', async () => {
    const r = new Rig({ provider: 'openai', model: 'gpt-a' } as ModeConfig);
    await r.session().thread().record([{ type: 'user', content: 'hi' }, {
      type: 'assistant', content: 'earlier', tool_calls: [],
      additional_content: { reasoning: 'ENC-OWN-other', harness_answered_by: { provider: 'anthropic', model: 'claude-a', account: null } },
    }]);
    r.wire.reply('gpt-a', text('now'));

    await r.runtime.send(r.session(), 'go');

    expect(r.wire.body(0)).not.toContain('ENC-OWN-other');
    expect(r.wire.body(0)).toContain('earlier');
  });

  it('F10: an empty window that names no reset holds for the default retry time, then reads unknown', () => {
    let now = 1_000;
    const windows = new LimitWindows(() => now);
    const binding = new FallbackBinding('openai', 'gpt-a');
    windows.observe(binding, [{ name: 'tokens', limit: 10, remaining: 0, resetsAt: null }]);
    expect(windows.state(binding)).toBe('exhausted');
    now += LimitWindows.DEFAULT_RETRY_SECONDS - 1;
    expect(windows.state(binding)).toBe('exhausted');
    now += 1;
    expect(windows.state(binding)).toBe('unknown');
  });

  it('F10: windows are kept per account AND per provider base URL', async () => {
    const r = new Rig({ provider: 'openai', model: 'gpt-a', fallback: [{ provider: 'anthropic', model: 'claude-a' }] } as ModeConfig, {},
      (provider) => (provider === 'openai' ? 'https://tenant-a.example/v1' : null));
    r.wire.reply('gpt-a', new ProviderUnavailable('rate_limited', { status: 429, retryAfter: 120 })).reply('claude-a', text('ok'));

    await r.runtime.send(r.session(), 'go');

    const gptA = new FallbackBinding('openai', 'gpt-a');
    expect(r.windows.state(gptA, 'https://tenant-a.example/v1')).toBe('exhausted');
    expect(r.windows.state(gptA, 'https://tenant-b.example/v1')).toBe('unknown');
    expect(r.windows.state(gptA)).toBe('unknown');
  });
  it('F7 (corrected): a call recorded under one binding and replayed to another keeps its pairing ids, call and result alike, and nothing else of its binding', async () => {
    const r = new Rig({ provider: 'openai', model: 'gpt-a', fallback: [{ provider: 'openai', model: 'gpt-b' }] } as ModeConfig);
    // OpenAI's shapes: the item id `fc_…` as the call's id, its `call_…` as the result id.
    r.wire.reply('gpt-a', {
      text: '', finishReason: 'tool_calls', costUsd: 0.01,
      toolCalls: [{ id: 'fc_A1', name: 'tick', arguments: {}, resultId: 'call_A1', reasoningId: 'rs_A_ONLY', reasoningSummary: ['A-ONLY-SUMMARY'] }],
      additionalContent: { reasoning: 'A-ONLY-ENCRYPTED', thinking_signature: 'A-ONLY-SIGNATURE' },
    })
      .reply('gpt-a', new ProviderUnavailable('overloaded', { status: 529 }))
      .reply('gpt-b', text('done'));

    await r.runtime.send(r.session(), 'go');

    expect(r.wire.models()).toEqual(['gpt-a', 'gpt-a', 'gpt-b']);
    const expected = [{ call: { id: 'fc_A1', result_id: 'call_A1' }, result: { tool_call_id: 'fc_A1', tool_call_result_id: 'call_A1', result: 'ticked' } }];
    // The binding that recorded it, and the one it is replayed to: the same pairing.
    expect(pairs(r.wire.sent[1]!.request)).toEqual(expected);
    expect(pairs(r.wire.sent[2]!.request)).toEqual(expected);
    for (const { call, result } of pairs(r.wire.sent[2]!.request)) {
      expect(call.result_id).not.toBeNull();
      expect(result?.tool_call_result_id).toBe(call.result_id);
    }
    for (const own of ['rs_A_ONLY', 'A-ONLY-SUMMARY', 'A-ONLY-ENCRYPTED', 'A-ONLY-SIGNATURE']) {
      expect(r.wire.body(1)).toContain(own);
      expect(r.wire.body(2)).not.toContain(own);
    }
  });
  // G-470: a model client receives descriptors only, so it can dispatch
  // nothing. Skipped until G-470 lands on main (this branch's base still
  // hands the client the tools); then rebased and unskipped.
  it.skip('contract (awaits descriptor-only client tools): nothing callable is reachable from request.tools', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    const seen: unknown[] = [];
    r.wire.reply('claude-a', (request) => { seen.push(request.tools); return text('ok'); });

    await r.runtime.send(r.session(), 'go');

    const callables: string[] = [];
    const walk = (value: unknown, path: string, depth: number): void => {
      if (typeof value === 'function') { callables.push(path); return; }
      if (typeof value !== 'object' || value === null || depth > 8) return;
      for (const key of Reflect.ownKeys(value)) walk((value as Record<PropertyKey, unknown>)[key], `${path}.${String(key)}`, depth + 1);
      const proto = Object.getPrototypeOf(value) as object | null;
      if (proto !== null && proto !== Object.prototype && proto !== Array.prototype) {
        for (const key of Reflect.ownKeys(proto)) if (key !== 'constructor') walk((proto as Record<PropertyKey, unknown>)[key], `${path}.<proto>.${String(key)}`, depth + 1);
      }
    };
    walk(seen[0], 'tools', 0);
    expect(callables).toEqual([]);
  });

  it('F5: a plain provider 429 still falls back', async () => {
    const r = new Rig(withChain([{ provider: 'openai', model: 'gpt-a' }]));
    r.wire.reply('claude-a', new ProviderUnavailable('rate_limited', { status: 429, retryAfter: 30 })).reply('gpt-a', text('fell back'));

    const response = await r.runtime.send(r.session(), 'go');

    expect(response.text).toBe('fell back');
    expect(r.wire.models()).toEqual(['claude-a', 'gpt-a']);
    expect(r.of('run.fell_back')).toEqual([expect.objectContaining({ reason: 'rate_limited' })]);
  });
});
