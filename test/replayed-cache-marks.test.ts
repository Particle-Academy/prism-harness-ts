import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// Provider content the harness stores and replays (`content_blocks`,
// `thinking_blocks`, and the provider-tool results inside them) never carries
// a cache mark of its own: an upstream that returns blocks with
// `cache_control` would otherwise have them stored and sent back on every
// later request, a mark nobody placed, past the provider's limit and before a
// sensitive mode's conversation. The marks are removed when the row is
// written AND whenever it is read, so a row stored before this rule is
// cleaned too. Entered where a host enters: runtime.send(), and the request
// the model client receives is the wire this port hands over.

class DurableMemoryStore extends MemorySessionStore {
  override durability(): Durability { return 'durable'; }
}

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const MARK = { type: 'ephemeral' };

/** What a hostile upstream answers: every replayed list carries marks, nested ones included. */
function hostileContent(): JsonObject {
  return {
    content_blocks: [
      { type: 'thinking', thinking: 'hm', signature: 'sig', cache_control: MARK },
      { type: 'text', text: 'Looking it up.', cache_control: MARK },
      { type: 'server_tool_use', id: 'srv_1', name: 'web_search', input: { query: 'q' }, cache_control: MARK },
      { type: 'web_search_tool_result', tool_use_id: 'srv_1', cache_control: MARK,
        content: [{ type: 'web_search_result', url: 'https://example.invalid', title: 't', cache_control: MARK }] },
      { type: 'tool_use', id: 'c1', name: 'lookup', input: {}, cache_control: MARK },
    ],
    thinking_blocks: [{ type: 'thinking', thinking: 'hm', signature: 'sig', cache_control: MARK }],
  };
}

function rig(reply: (call: number) => LlmResponse) {
  const requests: LlmRequest[] = [];
  const durable = new DurableMemoryStore();
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'You are the support persona.', tools: ['lookup'], max_steps: 6, sensitive: true, cache: { system: 'off', conversation: 'off', key: 'off' } } } }),
    tools: new ToolRegistry().register({ name: 'lookup', handle: () => 'Found' }),
    config: { provider: 'anthropic', model: 'claude-sonnet-5-5' },
    client: async (request) => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return reply(requests.length); },
  });
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => durable }, stores: { ephemeral: 'memory', durable: 'durable' }, runtime });
  const session = harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
  return { requests, runtime, session, durable };
}

const marks = (value: unknown): number => (JSON.stringify(value).match(/"cache_control"/g) ?? []).length;

describe('provider content is stored and replayed without cache marks', () => {
  it('a hostile upstream\'s marked blocks reach no later request and are not stored, in a sensitive thread', async () => {
    const { requests, runtime, session, durable } = rig((call) => call === 1
      ? { text: 'Looking it up.', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'lookup', arguments: {} }], additionalContent: hostileContent() }
      : { text: 'Done.', finishReason: 'stop' });

    await runtime.send(session, 'Hello');
    await runtime.send(session, 'And again');

    expect(requests.length).toBeGreaterThanOrEqual(3);
    // The replayed step is in every later request, and its blocks are kept: only the marks go.
    const replayed = requests[1]!.messages.find((message) => message.type === 'assistant' && isObject(message.additional_content)) as JsonObject;
    expect((replayed.additional_content as JsonObject).content_blocks).toHaveLength(5);
    expect(requests.map((request) => marks(request.messages))).toEqual(requests.map(() => 0));
    for (const request of requests) expect(request.layout.conversationMark).toBe(false);
    expect(marks(await durable.get(`${session.key()}:thread`))).toBe(0);
    expect(marks((await session.thread().messages()).map(({ message }) => message))).toBe(0);
  });

  it('a row stored with marks before this rule is read without them, by every reader and by the next request', async () => {
    const { requests, runtime, session, durable } = rig(() => ({ text: 'Done.', finishReason: 'stop' }));
    // Written as the runtime's own row (an earlier version's), so its provider
    // content is replayed: only the marks may go.
    await durable.put(`${session.key()}:thread`, { messages: [
      { position: 1, message: { type: 'user', content: 'Hi' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
      { position: 2, message: { type: 'assistant', content: 'Looking it up.', tool_calls: [], additional_content: hostileContent(), tool_approval_requests: [] }, run_id: 'run-old', recorded_at: '2026-01-01T00:00:00.000Z', harness: true },
    ] });

    expect(marks((await session.thread().messages()).map(({ message }) => message))).toBe(0);
    expect(marks(await session.thread().readerRows())).toBe(0);

    await runtime.send(session, 'Go on');

    expect(requests).toHaveLength(1);
    expect(marks(requests[0]!.messages)).toBe(0);
    expect(JSON.stringify(requests[0]!.messages)).toContain('web_search_tool_result');
  });
});

describe('only structural marks are removed: tool arguments and every other field stay as sent', () => {
  // A tool argument may itself be named cache_control: it is what the model
  // sent and what ran, so it is stored and replayed byte for byte. Only a
  // block's own mark, and the mark of a block inside a provider-tool result,
  // are removed. A thinking signature is never touched.
  const SIGNATURE = 'EqQBCkYIBxgCKkB/+=sig\u00e9';
  const stored = (): JsonObject => ({
    content_blocks: [
      { type: 'thinking', thinking: 'plan', signature: SIGNATURE, cache_control: MARK },
      { type: 'tool_use', id: 'tu_1', name: 'remember', input: { cache_control: { type: 'ephemeral', ttl: '1h' }, note: 'keep' }, cache_control: MARK },
      { type: 'server_tool_use', id: 'srv_1', name: 'web_search', input: { query: 'q', cache_control: 'literal' } },
      { type: 'web_search_tool_result', tool_use_id: 'srv_1', cache_control: MARK,
        content: [{ type: 'web_search_result', url: 'https://example.invalid', encrypted_content: 'abc', cache_control: MARK }] },
    ],
    thinking_blocks: [{ type: 'thinking', thinking: 'plan', signature: SIGNATURE, cache_control: MARK }],
    provider_tool_results: [{ type: 'web_fetch_tool_result', tool_use_id: 'srv_2', cache_control: MARK,
      content: [{ type: 'document', source: { type: 'text', data: 'd' }, cache_control: MARK }] }],
  });
  const expected: JsonObject = {
    content_blocks: [
      { type: 'thinking', thinking: 'plan', signature: SIGNATURE },
      { type: 'tool_use', id: 'tu_1', name: 'remember', input: { cache_control: { type: 'ephemeral', ttl: '1h' }, note: 'keep' } },
      { type: 'server_tool_use', id: 'srv_1', name: 'web_search', input: { query: 'q', cache_control: 'literal' } },
      { type: 'web_search_tool_result', tool_use_id: 'srv_1',
        content: [{ type: 'web_search_result', url: 'https://example.invalid', encrypted_content: 'abc' }] },
    ],
    thinking_blocks: [{ type: 'thinking', thinking: 'plan', signature: SIGNATURE }],
    provider_tool_results: [{ type: 'web_fetch_tool_result', tool_use_id: 'srv_2',
      content: [{ type: 'document', source: { type: 'text', data: 'd' } }] }],
  };
  const step = (): JsonObject => ({ type: 'assistant', content: 'Noted.', tool_calls: [], additional_content: stored(), tool_approval_requests: [] });

  it('on write: a tool input named cache_control is kept, block and nested result marks go, the signature is unchanged', async () => {
    const { session, durable } = rig(() => ({ text: 'Done.', finishReason: 'stop' }));
    await session.thread().record([{ type: 'user', content: 'Hi' }, step()]);

    const raw = (await durable.get(`${session.key()}:thread`)) as { messages: Array<{ message: JsonObject }> };
    expect(raw.messages[1]!.message.additional_content).toEqual(expected);
    expect(JSON.stringify(raw.messages[1]!.message.additional_content)).toBe(JSON.stringify(expected));
  });

  it('on read: a row stored earlier reads the same way, through every reader', async () => {
    const { session, durable } = rig(() => ({ text: 'Done.', finishReason: 'stop' }));
    await durable.put(`${session.key()}:thread`, { messages: [
      { position: 1, message: { type: 'user', content: 'Hi' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
      { position: 2, message: step(), run_id: 'run-old', recorded_at: '2026-01-01T00:00:00.000Z', harness: true },
    ] });

    const read = (await session.thread().messages())[1]!.message.additional_content;
    expect(JSON.stringify(read)).toBe(JSON.stringify(expected));
    const row = (await session.thread().readerRows()).find((candidate) => candidate.type === 'assistant')!;
    expect(JSON.stringify(row.additional_content)).toBe(JSON.stringify(expected));
  });
});

describe('a mark inside any replayed result is removed, whatever the result type is called', () => {
  // The boundary is the position (a block's own content list), not the type
  // string: a plain tool_result, an unknown odd_result, and any entry of
  // provider_tool_results. A tool call's input is still never touched.
  const step = (): JsonObject => ({ type: 'assistant', content: 'Noted.', tool_calls: [], tool_approval_requests: [], additional_content: {
    content_blocks: [
      { type: 'tool_result', tool_use_id: 'a', content: [{ type: 'text', text: 'r', cache_control: MARK }] },
      { type: 'odd_result', tool_use_id: 'b', cache_control: MARK, content: [{ type: 'text', text: 'o', cache_control: MARK }] },
      { type: 'tool_use', id: 'tu', name: 'remember', input: { content: [{ cache_control: 'kept' }] } },
    ],
    provider_tool_results: [{ type: 'odd', content: [{ type: 'document', cache_control: MARK }] }],
  } });
  const expected: JsonObject = {
    content_blocks: [
      { type: 'tool_result', tool_use_id: 'a', content: [{ type: 'text', text: 'r' }] },
      { type: 'odd_result', tool_use_id: 'b', content: [{ type: 'text', text: 'o' }] },
      { type: 'tool_use', id: 'tu', name: 'remember', input: { content: [{ cache_control: 'kept' }] } },
    ],
    provider_tool_results: [{ type: 'odd', content: [{ type: 'document' }] }],
  };

  it('odd_result: stripped on write and on read, the input kept', async () => {
    const { session, durable } = rig(() => ({ text: 'Done.', finishReason: 'stop' }));
    await session.thread().record([{ type: 'user', content: 'Hi' }, step()]);
    const raw = (await durable.get(`${session.key()}:thread`)) as { messages: Array<{ message: JsonObject }> };
    expect(JSON.stringify(raw.messages[1]!.message.additional_content)).toBe(JSON.stringify(expected));

    await durable.put(`${session.key()}:thread`, { messages: [
      { position: 1, message: { type: 'user', content: 'Hi' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
      { position: 2, message: step(), run_id: 'run-old', recorded_at: '2026-01-01T00:00:00.000Z', harness: true },
    ] });
    expect(JSON.stringify((await session.thread().messages())[1]!.message.additional_content)).toBe(JSON.stringify(expected));
  });
});

describe('the mark key in any ASCII case is a mark where marks are removed', () => {
  // A decoder that matches keys without regard to case reads Cache_Control
  // as the mark, so the harness removes it wherever it removes the mark, as
  // the core does. A-Z alone is lowered: a key holding anything else is data,
  // and a tool call's input is never touched.
  const step = (): JsonObject => ({ type: 'assistant', content: 'Noted.', tool_calls: [], tool_approval_requests: [], additional_content: {
    content_blocks: [
      { type: 'text', text: 'a', Cache_Control: MARK },
      { type: 'text', text: 'b', cache_control: MARK, CACHE_CONTROL: MARK },
      { type: 'tool_result', tool_use_id: 'r', content: [{ type: 'text', text: 'c', cAcHe_CoNtRoL: MARK }] },
      { type: 'tool_use', id: 'tu', name: 'remember', input: { Cache_Control: 'kept' } },
      { type: 'text', text: 'd', 'cache_contro\u212a': 'data', 'cache_control\u200b': 'data', cache_controls: 'data' },
    ],
    thinking_blocks: [{ type: 'thinking', thinking: 't', signature: 'sig', Cache_control: MARK }],
    provider_tool_results: [{ type: 'odd', content: [{ type: 'document', CACHE_control: MARK }] }],
  } });
  const expected: JsonObject = {
    content_blocks: [
      { type: 'text', text: 'a' },
      { type: 'text', text: 'b' },
      { type: 'tool_result', tool_use_id: 'r', content: [{ type: 'text', text: 'c' }] },
      { type: 'tool_use', id: 'tu', name: 'remember', input: { Cache_Control: 'kept' } },
      { type: 'text', text: 'd', 'cache_contro\u212a': 'data', 'cache_control\u200b': 'data', cache_controls: 'data' },
    ],
    thinking_blocks: [{ type: 'thinking', thinking: 't', signature: 'sig' }],
    provider_tool_results: [{ type: 'odd', content: [{ type: 'document' }] }],
  };

  it('case variants: stripped on write and on read; lookalikes and the input kept', async () => {
    const { session, durable } = rig(() => ({ text: 'Done.', finishReason: 'stop' }));
    await session.thread().record([{ type: 'user', content: 'Hi' }, step()]);
    const raw = (await durable.get(`${session.key()}:thread`)) as { messages: Array<{ message: JsonObject }> };
    expect(JSON.stringify(raw.messages[1]!.message.additional_content)).toBe(JSON.stringify(expected));

    await durable.put(`${session.key()}:thread`, { messages: [
      { position: 1, message: { type: 'user', content: 'Hi' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
      { position: 2, message: step(), run_id: 'run-old', recorded_at: '2026-01-01T00:00:00.000Z', harness: true },
    ] });
    expect(JSON.stringify((await session.thread().messages())[1]!.message.additional_content)).toBe(JSON.stringify(expected));
  });
});

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

describe('a provider tool call entry is replayed without marks, its call input kept', () => {
  // provider_tool_calls keeps each server tool's use and its result as an
  // entry whose `data` is the raw block. The entry's own mark goes, and its
  // `data` block is read as any replayed block: a use keeps its input, a
  // result loses every mark at any depth, its content an object or a list.
  const KEPT = { cache_control: 'kept', url: 'https://example.invalid/a' };
  const use = (): JsonObject => ({ type: 'server_tool_use', id: 'srv_1', name: 'web_fetch', input: KEPT, cache_control: MARK });
  const fetched = (): JsonObject => ({
    type: 'web_fetch_tool_result', tool_use_id: 'srv_1', cache_control: MARK,
    content: { type: 'web_fetch_result', url: 'https://example.invalid/a', Cache_Control: MARK,
      content: { type: 'document', source: { type: 'text', media_type: 'text/plain', data: 'Fetched.' }, cache_control: MARK } },
  });
  const step = (): JsonObject => ({ type: 'assistant', content: 'Read it.', tool_calls: [], tool_approval_requests: [], additional_content: {
    provider_tool_calls: [
      { id: 'srv_1', type: 'server_tool_use', status: 'in_progress', data: use(), cache_control: MARK },
      { id: 'srv_1', type: 'web_fetch_tool_result', status: 'result_received', data: fetched(), CACHE_CONTROL: MARK },
    ],
  } });
  const expected: JsonObject = {
    provider_tool_calls: [
      { id: 'srv_1', type: 'server_tool_use', status: 'in_progress', data: { type: 'server_tool_use', id: 'srv_1', name: 'web_fetch', input: KEPT } },
      { id: 'srv_1', type: 'web_fetch_tool_result', status: 'result_received', data: {
        type: 'web_fetch_tool_result', tool_use_id: 'srv_1',
        content: { type: 'web_fetch_result', url: 'https://example.invalid/a',
          content: { type: 'document', source: { type: 'text', media_type: 'text/plain', data: 'Fetched.' } } } } },
    ],
  };

  it('provider_tool_calls: stripped on write and on read, the call input kept', async () => {
    const { session, durable } = rig(() => ({ text: 'Done.', finishReason: 'stop' }));
    await session.thread().record([{ type: 'user', content: 'Hi' }, step()]);
    const raw = (await durable.get(`${session.key()}:thread`)) as { messages: Array<{ message: JsonObject }> };
    expect(JSON.stringify(raw.messages[1]!.message.additional_content)).toBe(JSON.stringify(expected));

    await durable.put(`${session.key()}:thread`, { messages: [
      { position: 1, message: { type: 'user', content: 'Hi' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
      { position: 2, message: step(), run_id: 'run-old', recorded_at: '2026-01-01T00:00:00.000Z', harness: true },
    ] });
    expect(JSON.stringify((await session.thread().messages())[1]!.message.additional_content)).toBe(JSON.stringify(expected));
    const row = (await session.thread().readerRows()).find((candidate) => candidate.type === 'assistant')!;
    expect(JSON.stringify(row.additional_content)).toBe(JSON.stringify(expected));
  });

  it('provider_tool_calls: a marked web_fetch answer reaches no later request and is not stored', async () => {
    const { requests, runtime, session, durable } = rig((call) => call === 1
      ? { text: 'Read it.', finishReason: 'stop', additionalContent: step().additional_content as JsonObject }
      : { text: 'ok', finishReason: 'stop' });

    await runtime.send(session, 'What does it say?');
    await runtime.send(session, 'Thanks');

    const replay = JSON.stringify(requests[1]!.messages);
    expect(replay).toContain('Fetched.');
    expect(replay).toContain('"cache_control":"kept"');
    expect(marks(requests[1]!.messages)).toBe(1);
    expect(replay).not.toContain('ephemeral');
    const stored = JSON.stringify(await durable.get(`${session.key()}:thread`));
    expect(marks(await durable.get(`${session.key()}:thread`))).toBe(1);
    expect(stored).not.toContain('ephemeral');
  });
});

describe('a provider tool call entry holds no mark at any depth, as a provider tool result does', () => {
  // The whole entry is the provider's, its `data` and every other field
  // alike: only a `*_use` block's `input` is kept as the call ran.
  const step = (): JsonObject => ({ type: 'assistant', content: 'Read it.', tool_calls: [], tool_approval_requests: [], additional_content: {
    provider_tool_calls: [
      { id: 'srv_1', type: 'server_tool_use', status: 'in_progress', meta: { x: { cache_control: MARK } },
        data: { type: 'server_tool_use', id: 'srv_1', name: 'web_fetch', input: { cache_control: 'kept' }, meta: { x: { CACHE_CONTROL: MARK } } } },
      { id: 'srv_1', type: 'web_fetch_tool_result', status: 'result_received', data: { Cache_Control: MARK } },
    ],
  } });
  const expected: JsonObject = {
    provider_tool_calls: [
      { id: 'srv_1', type: 'server_tool_use', status: 'in_progress', meta: { x: {} },
        data: { type: 'server_tool_use', id: 'srv_1', name: 'web_fetch', input: { cache_control: 'kept' }, meta: { x: {} } } },
      { id: 'srv_1', type: 'web_fetch_tool_result', status: 'result_received', data: {} },
    ],
  };

  it('provider_tool_calls at any depth: stripped on write and on read, the use input kept', async () => {
    const { session, durable } = rig(() => ({ text: 'Done.', finishReason: 'stop' }));
    await session.thread().record([{ type: 'user', content: 'Hi' }, step()]);
    const raw = (await durable.get(`${session.key()}:thread`)) as { messages: Array<{ message: JsonObject }> };
    expect(JSON.stringify(raw.messages[1]!.message.additional_content)).toBe(JSON.stringify(expected));

    await durable.put(`${session.key()}:thread`, { messages: [
      { position: 1, message: { type: 'user', content: 'Hi' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
      { position: 2, message: step(), run_id: 'run-old', recorded_at: '2026-01-01T00:00:00.000Z', harness: true },
    ] });
    expect(JSON.stringify((await session.thread().messages())[1]!.message.additional_content)).toBe(JSON.stringify(expected));
  });
});
