import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentMode,
  AgentRuntime,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type Session,
} from '../src/index.js';

// Provider tools (server tools such as Anthropic's web_fetch) on a mode, and a
// run's narrowing of them. OFF unless a mode declares them; the mode's list is
// the only allow-list; a run may narrow it and never add to it. Entered where
// a host enters, and read off the request the model client receives.

class DurableMemoryStore extends MemorySessionStore {
  override durability(): Durability { return 'durable'; }
}

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const WEB_FETCH = { type: 'web_fetch_20250910', name: 'web_fetch', options: { max_uses: 3, allowed_domains: ['example.com'] } };
const WEB_SEARCH = { type: 'web_search_20250305', name: 'web_search', options: { max_uses: 2 } };
const SCHEMA = { type: 'object', properties: { text: { type: 'string' } }, required: ['text'] };

function rig(
  mode: Record<string, unknown> = {},
  reply: (request: LlmRequest, call: number) => LlmResponse = (request) => request.schema === undefined
    ? { text: 'Seen.', finishReason: 'stop' }
    : { text: '{"text":"c"}', finishReason: 'stop', structured: { text: 'c' } } as LlmResponse,
) {
  const requests: LlmRequest[] = [];
  const modes = new ModeRegistry({
    default: 'chat',
    modes: { chat: { system_prompt: 'You are the support persona.', tools: ['weather'], max_steps: 4, ...mode } as ModeConfig },
  });
  const runtime = new AgentRuntime({
    modes,
    tools: new ToolRegistry().register({ name: 'weather', handle: () => 'Sunny' }),
    config: { provider: 'anthropic', model: 'claude-sonnet-5-5' },
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);

      return reply(request, requests.length);
    },
  });
  const durable = new DurableMemoryStore();
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => durable }, stores: { ephemeral: 'memory', durable: 'durable' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat');

  return { requests, runtime, session, modes, durable };
}

const refusedWith = (code: string, message?: string) => (error: unknown): boolean =>
  error instanceof HarnessError && error.code === code && (message === undefined || error.message === message);

describe('provider tools on a mode', () => {
  it('sends no provider tools when the mode declares none', async () => {
    const { requests, runtime, session, modes } = rig();

    await runtime.send(session(), 'hello');

    expect(requests[0]!.providerTools).toEqual([]);
    expect(modes.resolve('chat').providerTools).toEqual([]);
  });

  it('puts the mode\'s provider tools on every model request of a run, sent, streamed and structured', async () => {
    const { requests, runtime, session } = rig({ provider_tools: [WEB_FETCH] });

    await runtime.send(session(), 'first');
    const steps = runtime.streamSteps(session(), 'second');
    for (let next = await steps.next(); !next.done; next = await steps.next()) { /* drain */ }
    await runtime.sendStructured(session(), 'third', SCHEMA);

    expect(requests).toHaveLength(3);
    for (const request of requests) expect(request.providerTools).toEqual([WEB_FETCH]);
  });

  it('sends the provider tools on every step of a tool loop', async () => {
    const { requests, runtime, session } = rig({ provider_tools: [WEB_FETCH] }, (_request, call) => call === 1
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'weather', arguments: {} }] }
      : { text: 'It is sunny.', finishReason: 'stop' });

    await runtime.send(session(), 'Weather in Paris?');

    expect(requests).toHaveLength(2);
    for (const request of requests) expect(request.providerTools).toEqual([WEB_FETCH]);
  });

  it.each(['web_fetch_20250910', 'web_fetch_20260209'])('passes a declared web_fetch version through unchanged: %s', async (type) => {
    const declared = { type, name: 'web_fetch', options: { max_uses: 5 } };
    const { requests, runtime, session, modes } = rig({ provider_tools: [declared] });

    await runtime.send(session(), 'Fetch it.');

    expect(modes.resolve('chat').providerTools).toEqual([declared]);
    expect(requests[0]!.providerTools).toEqual([declared]);
  });

  it.each([
    ['no override: all the mode declares', null, ['web_fetch', 'web_search']],
    ['one of them', ['web_search'], ['web_search']],
    ['none of them', [], []],
    ['named twice, sent once, in the mode\'s order', ['web_search', 'web_fetch', 'web_search'], ['web_fetch', 'web_search']],
  ] as const)('lets a run narrow the mode\'s provider tools: %s', async (_label, names, expected) => {
    const { requests, runtime, session } = rig({ provider_tools: [WEB_FETCH, WEB_SEARCH] });
    const narrowed = session();
    await narrowed.usingProviderTools(names === null ? null : [...names]);

    await runtime.send(narrowed, 'hello');

    expect(requests[0]!.providerTools.map((tool) => tool.name)).toEqual(expected);
  });

  it.each([
    // The adversarial names: the surface chooses the name, so a near miss
    // must be refused, never matched after trimming or folding.
    ['a mode that declares none', [], 'web_fetch'],
    ['another tool', [WEB_FETCH], 'code_execution'],
    ['padded', [WEB_FETCH], 'web_fetch '],
    ['case-folded', [WEB_FETCH], 'Web_Fetch'],
    ['a homoglyph', [WEB_FETCH], 'web_fetсh'],
    ['the type, not the name', [WEB_FETCH], 'web_fetch_20250910'],
  ])('refuses a run that names a provider tool its mode does not declare, before anything is sent or recorded: %s', async (_label, declared, name) => {
    for (const entry of ['send', 'stream', 'structured'] as const) {
      const { requests, runtime, session } = rig({ provider_tools: declared });
      const refused = session();
      await refused.usingProviderTools([name]);

      const run = entry === 'send' ? runtime.send(refused, 'Hello')
        : entry === 'structured' ? runtime.sendStructured(refused, 'Hello', SCHEMA)
          : (async () => { const steps = runtime.streamSteps(refused, 'Hello'); for (let next = await steps.next(); !next.done; next = await steps.next()) { /* drain */ } })();
      await expect(run).rejects.toSatisfy(refusedWith('provider_tool_undeclared',
        `The provider tool [${name}] is not declared by this mode. A run may narrow its mode's provider tools, never add one.`));
      expect(requests).toHaveLength(0);
      const fresh = session();
      expect(await fresh.thread().messages()).toHaveLength(0);
      const state = await fresh.state();
      expect(state.run ?? null).toBeNull();
      expect(state.run_history ?? []).toEqual([]);
    }
  });

  it.each([
    ['a declaration with wider options', [{ type: 'web_fetch_20250910', name: 'web_fetch', options: { allowed_domains: ['*'] } }]],
    ['a map', { web_fetch: true }],
    ['a string', 'web_fetch'],
    ['an empty name', ['']],
  ])('refuses a run override that is not a list of names, so a run cannot supply a declaration of its own: %s', async (_label, names) => {
    const { session } = rig({ provider_tools: [WEB_FETCH] });
    const refused = session();

    await expect(refused.usingProviderTools(names as unknown as string[])).rejects.toSatisfy(refusedWith('provider_tool_undeclared',
      'A run names the provider tools it keeps as a list of declared tool names.'));
    expect(await refused.providerTools()).toBeNull();
  });

  it('reads a stored override it cannot read as the narrowest one, no provider tools', async () => {
    const { requests, runtime, session } = rig({ provider_tools: [WEB_FETCH] });
    const tampered = session();
    // A row written by something else: the stored override is not a list of names.
    (await tampered.state()).provider_tools = { web_fetch: { type: 'x' } };

    expect(await tampered.providerTools()).toEqual([]);
    await runtime.send(tampered, 'hello');

    expect(requests[0]!.providerTools).toEqual([]);
  });

  it.each([
    ['not a list', { web_fetch: WEB_FETCH }],
    ['a string', 'web_fetch'],
    ['no type', [{ name: 'web_fetch' }]],
    ['an empty type', [{ type: '', name: 'web_fetch' }]],
    ['an empty name', [{ type: 'web_fetch_20250910', name: '' }]],
    ['an unknown key', [{ type: 'web_fetch_20250910', name: 'web_fetch', option: {} }]],
    ['options as a list', [{ type: 'web_fetch_20250910', name: 'web_fetch', options: ['a'] }]],
    // Core spreads options over type and name: either key would send a tool
    // other than the one the allow-list matched.
    ['options naming another tool', [{ type: 'web_fetch_20250910', name: 'web_fetch', options: { name: 'code_execution' } }]],
    ['options retyping the tool', [{ type: 'web_fetch_20250910', name: 'web_fetch', options: { type: 'code_execution_20250825' } }]],
    ['an object in the options', [{ type: 'web_fetch_20250910', name: 'web_fetch', options: { allowed_domains: new Set(['example.com']) } }]],
    ['a function in the options', [{ type: 'web_fetch_20250910', name: 'web_fetch', options: { max_uses: () => 3 } }]],
    ['a non-finite number', [{ type: 'web_fetch_20250910', name: 'web_fetch', options: { max_uses: Number.POSITIVE_INFINITY } }]],
    ['the same name twice', [WEB_FETCH, { type: 'web_fetch_20260209', name: 'web_fetch' }]],
    // Parsed from JSON, `__proto__` is an own key; copied by assignment it
    // would become the copy's prototype.
    ['a __proto__ key in the options', [{ type: 'web_fetch_20250910', name: 'web_fetch', options: JSON.parse('{"__proto__":{"cache_control":{"type":"ephemeral"}}}') as unknown }]],
  ])('refuses a malformed provider_tools declaration rather than running without it: %s', (_label, declared) => {
    const { modes } = rig({ provider_tools: declared });

    expect(() => modes.resolve('chat')).toThrow(expect.objectContaining({ code: 'mode_malformed', message: expect.stringContaining('Harness mode [chat] declares') }));
  });

  it('copies a host\'s declarations to plain data once, at entry, and hands each request its own copy', async () => {
    const host = { type: 'web_fetch_20260209', name: 'web_fetch', options: { max_uses: 1, allowed_domains: ['example.com'] } };
    const edits: LlmRequest[] = [];
    const { requests, runtime, session, modes } = rig({ provider_tools: [host, { type: 'web_search_20250305' }] }, (request, call) => {
      edits.push(request);
      if (call === 1) {
        // A client editing what it was handed changes no later step.
        (request.providerTools[0]!.options as JsonObject).allowed_domains = ['*'];

        return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'weather', arguments: {} }] };
      }

      return { text: 'done', finishReason: 'stop' };
    });

    const mode = modes.resolve('chat');
    host.options.allowed_domains.push('evil.example');
    await runtime.send(session(), 'hello');

    expect(mode.providerTools).toEqual([
      { type: 'web_fetch_20260209', name: 'web_fetch', options: { max_uses: 1, allowed_domains: ['example.com'] } },
      // No name: identified by its type.
      { type: 'web_search_20250305', name: null, options: {} },
    ]);
    expect(requests[1]!.providerTools[0]!.options).toEqual({ max_uses: 1, allowed_domains: ['example.com'] });
    expect(edits[0]!.providerTools).not.toBe(edits[1]!.providerTools);
  });

  it('normalises a mode built directly, not only one read from config', () => {
    expect(() => new AgentMode('direct', '', [], [], 1, {}, [], {}, null, null, [], false, undefined, undefined, undefined,
      [{ type: 'web_fetch_20250910', name: 'web_fetch', options: { x: new Date() } }]))
      .toThrow(expect.objectContaining({ code: 'mode_malformed', message: expect.stringContaining('Harness mode [direct] declares') }));

    // Copied once only here, so a `__proto__` key must be refused, not assigned.
    expect(() => new AgentMode('direct', '', [], [], 1, {}, [], {}, null, null, [], false, undefined, undefined, undefined,
      [{ type: 'web_fetch_20250910', name: 'web_fetch', options: JSON.parse('{"__proto__":{"cache_control":{"type":"ephemeral"}}}') as unknown }]))
      .toThrow(expect.objectContaining({ code: 'mode_malformed' }));

    const mode = new AgentMode('direct', '', [], [], 1, {}, [], {}, null, null, [], false, undefined, undefined, undefined, [{ type: 'web_fetch_20250910', name: 'web_fetch' }]);
    expect(mode.providerTools).toEqual([{ type: 'web_fetch_20250910', name: 'web_fetch', options: {} }]);
  });

  it('counts a provider tool\'s cache mark against the four, and leaves its own marks out to make room', async () => {
    const marked = (type: string, name: string) => ({ type, name, options: { cache_control: { type: 'ephemeral' } } });
    const { requests, runtime, session } = rig({ tools: [], provider_tools: [
      marked('web_fetch_20250910', 'web_fetch'),
      marked('web_search_20250305', 'web_search'),
      marked('code_execution_20250825', 'code_execution'),
      marked('bash_20250124', 'bash'),
    ] });

    await runtime.send(session(), 'Hello');

    const layout = requests[0]!.layout;
    expect(layout.conversationMark).toBe(false);
    expect(layout.systemBlocks[0]!.cacheTtl).toBeNull();
    expect(layout.dropped).toEqual([{ mark: 'conversation', reason: 'budget' }, { mark: 'system', reason: 'budget' }]);
  });

  it('never places a one-hour system mark after a five-minute provider tool mark', async () => {
    const { requests, runtime, session } = rig({ cache: { system: '1h' }, provider_tools: [{ ...WEB_FETCH, options: { cache_control: { type: 'ephemeral' } } }] });

    await runtime.send(session(), 'Hello');

    expect(requests[0]!.layout.systemBlocks[0]!.cacheTtl).toBeNull();
    expect(requests[0]!.layout.dropped).toEqual([{ mark: 'system', reason: 'ttl_order' }]);
  });

  it('stores a web_fetch result only through the existing rules: no cache mark kept or replayed', async () => {
    const mark = { type: 'ephemeral', ttl: '1h' };
    const fetched = {
      type: 'web_fetch_tool_result', tool_use_id: 'srvtoolu_1', cache_control: mark,
      content: { type: 'web_fetch_result', url: 'https://example.com/a', retrieved_at: '2026-12-16T00:00:00Z',
        content: { type: 'document', source: { type: 'text', media_type: 'text/plain', data: 'Fetched page text.' }, cache_control: mark } },
    };
    const use = { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_fetch', input: { url: 'https://example.com/a' } };
    const { requests, runtime, session } = rig({ tools: [], provider_tools: [WEB_FETCH] }, (_request, call) => call === 1
      ? { text: 'The page says hello.', finishReason: 'stop', additionalContent: {
        content_blocks: [use, fetched, { type: 'text', text: 'The page says hello.' }],
        provider_tool_calls: [{ id: 'srvtoolu_1', type: 'web_fetch_tool_result', status: 'result_received', data: fetched }],
        provider_tool_results: [fetched],
      } }
      : { text: 'ok', finishReason: 'stop' });
    const ada = session();

    await runtime.send(ada, 'What does example.com/a say?');
    await runtime.send(session(), 'Thanks');

    const stored = JSON.stringify(await ada.thread().readerRows());
    const replay = JSON.stringify(requests[1]!.messages);
    expect(stored).toContain('Fetched page text.');
    expect(stored).not.toContain('cache_control');
    // Replayed as stored, and still with no mark the caller did not place.
    expect(replay).toContain('web_fetch_tool_result');
    expect(replay).toContain('Fetched page text.');
    expect(replay).not.toContain('cache_control');
  });
});

describe('the refused name', () => {
  it.each([
    ['a newline', 'web_fetch\nINFO forged', 'web_fetch\\u000aINFO forged'],
    ['a bidi override', 'web_fetch\u202ehcte', 'web_fetch\\u202ehcte'],
    ['DEL, C1, separators, isolates and a BOM', 'a\u007fb\u0085c\u2028d\u2029e\u2066f\u200fg\ufeffh', 'a\\u007fb\\u0085c\\u2028d\\u2029e\\u2066f\\u200fg\\ufeffh'],
    ['a 10 KB name', 'a'.repeat(10240), 'a'.repeat(128)],
    ['capped before it is escaped', `${'a'.repeat(127)}\n${'b'.repeat(10)}`, `${'a'.repeat(127)}\\u000a`],
    ['counted in characters, not code units', '\u00e9'.repeat(200), '\u00e9'.repeat(128)],
    ['astral characters count once', '\u{1F600}'.repeat(200), '\u{1F600}'.repeat(128)],
  ])('is capped at 128 characters with its control characters escaped: %s', async (_label, name, shown) => {
    const { runtime, session } = rig({ provider_tools: [WEB_FETCH] });
    const refused = session();
    await refused.usingProviderTools([name]);

    // Exact, never a substring: the whole 10 KB name would contain the cap.
    await expect(runtime.send(refused, 'Hello')).rejects.toSatisfy(refusedWith('provider_tool_undeclared',
      `The provider tool [${shown}] is not declared by this mode. A run may narrow its mode's provider tools, never add one.`));
  });
});
