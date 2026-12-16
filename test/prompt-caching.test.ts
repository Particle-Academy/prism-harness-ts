import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  CachePolicy,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  buildPromptLayout,
  contextIndex,
  type HostMark,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type Durability,
  type Session,
} from '../src/index.js';

/** In memory, declared durable so the store manager accepts it. Tests only. */
class DurableMemoryStore extends MemorySessionStore {
  override durability(): Durability {
    return 'durable';
  }
}

// G-391.2: prompt caching, entered where a host enters (runtime.send) and read
// off the request the model client receives. Shapes: sandbox/g387/g391-2-READY.txt.

interface Vector {
  input: {
    provider: string; model: string; base: string; contexts: Array<{ text: string; stable: boolean }>;
    policy: { system: 'off' | '5m' | '1h'; conversation: 'off' | 'on'; key: 'off' | 'auto' };
    toolNames: string[]; hostMarks: HostMark[]; position: 'conversation' | 'system_prompt'; newUserTurn: boolean; sensitive?: boolean;
  };
  layout?: JsonObject;
  error?: string;
}

const corpus = JSON.parse(readFileSync(new URL('./fixtures/prompt-cache-layout.json', import.meta.url), 'utf8')) as Record<string, Vector>;

function rig(
  mode: Partial<ModeConfig> & Record<string, unknown> = {},
  provider = 'anthropic',
  model = 'claude-sonnet-5-5',
  reply: (request: LlmRequest, call: number) => LlmResponse = () => ({ text: 'Seen.', finishReason: 'stop' }),
) {
  const requests: LlmRequest[] = [];
  const modes = new ModeRegistry({
    default: 'chat',
    modes: { chat: { system_prompt: 'You are the support persona.', tools: ['lookup', 'weather'], max_steps: 4, ...mode } as ModeConfig },
  });
  const tools = new ToolRegistry()
    .register({ name: 'weather', handle: () => 'Sunny' })
    .register({ name: 'lookup', handle: () => 'Found' });
  const runtime = new AgentRuntime({
    modes,
    tools,
    config: { provider, model },
    client: async (request) => {
      requests.push(request);

      return reply(request, requests.length);
    },
  });
  const ephemeral = new MemorySessionStore();
  const durable = new DurableMemoryStore();
  const harness = new PrismHarness({ drivers: { memory: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'memory', durable: 'durable' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat');

  return { requests, runtime, session };
}

describe('prompt caching (G-391.2)', () => {
  it('produces the reference layout for every corpus vector, byte for byte', () => {
    expect(Object.keys(corpus).length).toBeGreaterThan(0);
    for (const [name, vector] of Object.entries(corpus)) {
      const input = vector.input;
      const build = () => buildPromptLayout(input.provider, input.model, input.base, input.contexts,
        new CachePolicy(input.policy.system, input.policy.conversation, input.policy.key),
        input.toolNames, input.hostMarks, input.position, input.newUserTurn, input.sensitive ?? false);
      if (vector.error !== undefined) {
        expect(build, name).toThrow(expect.objectContaining({ code: vector.error }));
        continue;
      }
      expect(JSON.stringify(build()), name).toBe(JSON.stringify(vector.layout));
    }
  });

  it('asks an Anthropic client for the system mark and the moving mark by default, and leaves systemPrompt as it was', async () => {
    const { requests, runtime, session } = rig();

    await runtime.send(session(), 'Hello');

    const request = requests[0]!;
    expect(request.systemPrompt).toBe('You are the support persona.');
    expect(request.layout.systemBlocks).toEqual([{ text: 'You are the support persona.', stable: true, cacheTtl: '5m' }]);
    expect(request.layout.conversationMark).toBe(true);
    expect(request.layout.promptCacheKey).toBeNull();
    expect(request.contextIndex).toBeNull();
  });

  it('gives OpenAI a key built from the shared prefix, never from who is asking', async () => {
    const ada = rig({}, 'openai', 'gpt-4o');
    await ada.runtime.send(ada.session(), 'Hello');
    const bob = rig({}, 'openai', 'gpt-4o');
    const bobSession = bob.session();
    await bob.runtime.send(bobSession, 'Something else entirely');

    const key = ada.requests[0]!.layout.promptCacheKey;
    expect(key).toMatch(/^phk1_[0-9a-f]{32}$/);
    expect(bob.requests[0]!.layout.promptCacheKey).toBe(key);
    expect(JSON.stringify(ada.requests[0]!.layout)).not.toContain(bobSession.key());
    expect(ada.requests[0]!.layout.conversationMark).toBe(false);
    expect(ada.requests[0]!.layout.systemBlocks[0]!.cacheTtl).toBeNull();
  });

  it('counts the mode\'s own automatic mark and does not ask for a second', async () => {
    const { requests, runtime, session } = rig({ provider_options: { cache_control: { type: 'ephemeral' } } });

    await runtime.send(session(), 'Hello');

    expect(requests[0]!.layout.conversationMark).toBe(false);
    expect(requests[0]!.layout.dropped).toEqual([{ mark: 'conversation', reason: 'host_automatic' }]);
  });

  it('defaults a sensitive mode\'s conversation caching to off', async () => {
    const { requests, runtime, session } = rig({ sensitive: true });

    await runtime.send(session(), 'Hello');

    expect(requests[0]!.layout.cache).toEqual({ system: '5m', conversation: 'off', key: 'auto' });
    expect(requests[0]!.layout.conversationMark).toBe(false);
  });

  it('lets a session narrow the policy and refuses one that widens it before anything is sent or recorded', async () => {
    const { requests, runtime, session } = rig();
    const narrow = session();
    await narrow.usingCache(CachePolicy.off());
    await runtime.send(narrow, 'Hello');
    expect(requests[0]!.layout.systemBlocks[0]!.cacheTtl).toBeNull();
    expect(requests[0]!.layout.conversationMark).toBe(false);

    const wide = rig({ cache: { system: '5m' } });
    const widened = wide.session();
    await widened.usingCache(new CachePolicy('1h', 'on', 'auto'));
    await expect(wide.runtime.send(widened, 'Hello')).rejects.toSatisfy((error: unknown) => error instanceof HarnessError && error.code === 'cache_policy_widened');
    expect(wide.requests).toHaveLength(0);
    expect(await widened.thread().messages()).toHaveLength(0);
  });

  it('refuses a malformed cache declaration rather than caching anyway', async () => {
    for (const mode of [{ cache: { system: '2h' } }, { cache: { conversaton: 'off' } }, { sensitive: 'false' }, { context_position: 'user' }, { cache: ['5m'] }, { sensitive: true, cache: { conversation: 'on' } }]) {
      const { runtime, session } = rig(mode as Record<string, unknown>);
      await expect(runtime.send(session(), 'Hello')).rejects.toSatisfy((error: unknown) => error instanceof HarnessError && error.code === 'mode_malformed');
    }
  });

  it('places context after the last user message, never before it and never in a user message', () => {
    const layout = buildPromptLayout('openai', 'gpt-4o', 'P', [{ text: '<memory>tea</memory>', stable: false }], CachePolicy.defaults(), [], [], 'conversation', true);
    const messages: JsonObject[] = [{ type: 'user', content: 'a' }, { type: 'assistant', content: 'b' }, { type: 'user', content: 'c' }, { type: 'assistant', content: '', tool_calls: [] }, { type: 'tool_result', tool_results: [] }];

    expect(layout.contextMessages).toEqual([{ role: 'system', content: '<memory>tea</memory>' }]);
    expect(contextIndex(layout, messages)).toBe(3);
    // A resume (no new user message) keeps the context in a system block.
    const resume = buildPromptLayout('openai', 'gpt-4o', 'P', [{ text: '<memory>tea</memory>', stable: false }], CachePolicy.defaults(), [], [], 'conversation', false);
    expect(resume.contextMessages).toEqual([]);
    expect(resume.systemBlocks[1]).toEqual({ text: '<memory>tea</memory>', stable: false, cacheTtl: null });
    expect(contextIndex(resume, messages)).toBeNull();
  });

  it('keeps the key free of stable context a host wrongly declared shared', () => {
    const policy = CachePolicy.defaults();
    const ada = buildPromptLayout('openai', 'gpt-4o', 'persona', [{ text: 'Ada, tenant acme', stable: true }], policy, ['t'], [], 'conversation', true);
    const bob = buildPromptLayout('openai', 'gpt-4o', 'persona', [{ text: 'Bob, tenant globex', stable: true }], policy, ['t'], [], 'conversation', true);

    expect(ada.promptCacheKey).toBe(bob.promptCacheKey);
    expect(ada.prefixDigest).not.toBe(bob.prefixDigest);
  });

  it('never exceeds four marks and drops its own, conversation first', () => {
    const tools: HostMark = { at: 'tools', ttl: '5m' };
    const three = buildPromptLayout('anthropic', 'm', 'P', [], CachePolicy.defaults(), [], [tools, tools, tools], 'conversation', true);
    const four = buildPromptLayout('anthropic', 'm', 'P', [], CachePolicy.defaults(), [], [tools, tools, tools, tools], 'conversation', true);
    const order = buildPromptLayout('anthropic', 'm', 'P', [], new CachePolicy('1h'), [], [tools], 'conversation', true);

    expect([three.systemBlocks[0]!.cacheTtl, three.conversationMark]).toEqual(['5m', false]);
    expect([four.systemBlocks[0]!.cacheTtl, four.conversationMark, four.dropped.map((d) => d.mark)]).toEqual([null, false, ['conversation', 'system']]);
    expect(order.systemBlocks[0]!.cacheTtl).toBeNull();
    expect(order.dropped).toEqual([{ mark: 'system', reason: 'ttl_order' }]);
  });

  it('hands every request its own layout: a client editing it never changes a later step', async () => {
    const tool = { id: 'c1', name: 'lookup', arguments: {} };
    const seen: string[] = [];
    const { requests, runtime, session } = rig({}, 'anthropic', 'claude-sonnet-5-5', (request, call) => {
      seen.push(JSON.stringify(request.layout));
      // A careless client: rewrites the layout it was handed in place.
      const layout = request.layout as unknown as { systemBlocks: Array<{ text: string; cacheTtl: string | null }>; dropped: unknown[]; conversationMark: boolean };
      layout.systemBlocks[0]!.text = 'tampered';
      layout.systemBlocks[0]!.cacheTtl = null;
      layout.dropped.push({ mark: 'system', reason: 'tampered' });
      layout.conversationMark = false;

      return call === 1 ? { text: '', finishReason: 'tool_calls', toolCalls: [tool] } : { text: 'Done.', finishReason: 'stop' };
    });

    await runtime.send(session(), 'Hello');

    expect(requests).toHaveLength(2);
    // Both steps arrive laid out exactly as the reference lays out this run,
    // the edits to step 1's copy nowhere in step 2's.
    const reference = JSON.stringify(corpus['seam-two-step-anthropic']!.layout);
    expect(seen).toEqual([reference, reference]);
    expect(requests[0]!.layout).not.toBe(requests[1]!.layout);
  });

  it('never puts a sensitive mode\'s context before a cache mark, or into the key, even when declared Stable', () => {
    const contexts = [{ text: 'Ada, diagnosis', stable: true }];
    const anthropic = buildPromptLayout('anthropic', 'm', 'P', contexts, CachePolicy.defaults(true), [], [], 'conversation', true, true);
    expect(anthropic.systemBlocks).toEqual([{ text: 'P', stable: true, cacheTtl: '5m' }, { text: 'Ada, diagnosis', stable: false, cacheTtl: null }]);
    expect(anthropic.conversationMark).toBe(false);

    const ada = buildPromptLayout('openai', 'gpt-4o', 'P', contexts, CachePolicy.defaults(true), ['t'], [], 'conversation', true, true);
    const bob = buildPromptLayout('openai', 'gpt-4o', 'P', [{ text: 'Bob, diagnosis', stable: true }], CachePolicy.defaults(true), ['t'], [], 'conversation', true, true);
    expect(ada.promptCacheKey).toBe(bob.promptCacheKey);
    expect(ada.prefixDigest).toBe(bob.prefixDigest);
    expect(ada.contextMessages).toEqual([{ role: 'system', content: 'Ada, diagnosis' }]);
  });

  it('refuses a sensitive run whose conversation would sit before a host cache mark, before anything is sent or recorded', async () => {
    for (const options of [{ cache_control: { type: 'ephemeral' } }, { tool_result_cache_type: 'ephemeral' }]) {
      const { requests, runtime, session } = rig({ sensitive: true, provider_options: options });
      const refused = session();
      await expect(runtime.send(refused, 'Hello')).rejects.toSatisfy((error: unknown) => error instanceof HarnessError && error.code === 'cache_policy_widened');
      expect(requests).toHaveLength(0);
      expect(await refused.thread().messages()).toHaveLength(0);
    }
  });
});
