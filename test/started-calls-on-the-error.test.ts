import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { HarnessEvent, JsonObject, LlmRequest, LlmResponse, LlmToolCall, Session } from '../src/index.js';
import { AgentRuntime, HarnessError, HarnessEvents, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';

/**
 * The error that ends a turn says which tool calls of that turn were started.
 * Judged by the error the app catches, by the event, by what the model is sent
 * and by the stored rows. Offline.
 */
interface Listed { case: string; line: string; calls: { name: string; id?: string | null; id_utf16?: string[] }[] }
// The list every language reads.
const LIST = (JSON.parse(readFileSync(new URL('./fixtures/started-calls-line.json', import.meta.url), 'utf8')) as { cases: Listed[] }).cases;
const LINE = 'These tool calls of this turn were started before the error: ';
const DOWN = 'the model is down';

class Durable extends MemorySessionStore {
  /** Thrown once, where the store is asked for its next lock. */
  fails: Error | null = null;
  override durability(): 'durable' { return 'durable'; }
  override async withLock<T>(...args: Parameters<typeof MemorySessionStore.prototype.withLock<T>>): Promise<T> {
    const error = this.fails; this.fails = null;
    if (error !== null) throw error;
    return await super.withLock<T>(...args);
  }
}

type Reply = LlmResponse | (() => never);
const calls = (...toolCalls: LlmToolCall[]): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls });
const call = (id: string, name: string): LlmToolCall => ({ id, name, arguments: {} });
const done: LlmResponse = { text: 'done', finishReason: 'stop', structured: {} };

/** `replies` are the model's answers in order; `handles` are the tools, `asks` the ones a person approves. */
function app(replies: Reply[], handles: Record<string, () => unknown>, asks: string[] = []) {
  const store = new Durable();
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } });
  const open = (scope = 'chat'): Session => harness.for({ type: 'User', id: 1 }).session(scope);
  const requests: LlmRequest[] = [];
  const failed: HarnessEvent[] = [];
  const events = new HarnessEvents();
  events.listen((event) => { if (event.type === 'run.failed') failed.push(event); });
  const tools = new ToolRegistry();
  for (const [name, handle] of Object.entries(handles)) tools.register({ name, handle });
  const runtime = new AgentRuntime({
    events, tools,
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      const reply = replies.shift() ?? done;
      return typeof reply === 'function' ? reply() : reply;
    },
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: Object.keys(handles), max_steps: 9, requires_approval: asks } } }),
  });
  const held = async (): Promise<string> => JSON.stringify([requests, (await open().thread().messages()).map(({ message }) => message)]);
  return { store, runtime, open, requests, failed, held, send: async (prompt = 'go') => await runtime.send(open(), prompt) };
}

const thrown = async (act: () => Promise<unknown>): Promise<unknown> => { try { await act(); return 'nothing was thrown'; } catch (error) { return error; } };
const said = (error: unknown): unknown => (error as { startedToolCalls?: unknown }).startedToolCalls;
const fieldOf = (event: HarnessEvent | undefined): unknown => (event as { startedToolCalls?: unknown } | undefined)?.startedToolCalls;
const throwing = (error: unknown): (() => never) => () => { throw error; };

describe('the sentence, for the list every language reads', () => {
  it.each(LIST.map((one): [string, Listed] => [one.case, one]))('%s', async (_name, { calls: listed, line }) => {
    const asked = listed.map(({ name, id, id_utf16 }) => ({ name, arguments: {}, ...(id_utf16 === undefined ? (id === undefined ? {} : { id }) : { id: String.fromCharCode(...id_utf16.map((unit) => parseInt(unit, 16))) }) }) as LlmToolCall);
    const problem = new Error(DOWN);
    const r = app([...(asked.length === 0 ? [] : [calls(...asked)]), throwing(problem)], Object.fromEntries([...new Set(listed.map(({ name }) => name))].map((name) => [name, () => 'ok'])));
    expect(await thrown(r.send)).toBe(problem);
    expect([said(problem), fieldOf(r.failed[0])]).toEqual(line === '' ? [undefined, undefined] : [line, line]);
  });
});

describe('an error that ends a turn after calls were started', () => {
  it.each(['send()', 'sendStructured()', 'streamSteps()'])('through %s: the same error, its message as it was, and the property is not enumerable', async (entry) => {
    const problem = new Error(DOWN);
    const r = app([calls(call('c1', 'look'), call('c2', 'ship')), throwing(problem)], { look: () => 'seen', ship: () => 'shipped' });
    const error = await thrown(async () => {
      if (entry === 'send()') await r.send();
      else if (entry === 'sendStructured()') await r.runtime.sendStructured(r.open(), 'go', { type: 'object' });
      else for await (const _step of r.runtime.streamSteps(r.open(), 'go'));
    });
    expect(error).toBe(problem);
    expect({ said: said(error), message: problem.message, keys: Object.keys(problem), event: r.failed.map(fieldOf) })
      .toEqual({ said: `${LINE}look [c1], ship [c2].`, message: DOWN, keys: [], event: [`${LINE}look [c1], ship [c2].`] });
  });

  it('approved calls, and the store fails before the last one starts: the two started before are named', async () => {
    const problem = new Error('the store is down');
    const r = app([calls(call('c1', 'pay'), call('c2', 'ship'), call('c3', 'mail'))], { pay: () => 'paid', ship: () => { r.store.fails = problem; return 'shipped'; }, mail: () => 'sent' }, ['pay', 'ship', 'mail']);
    for (const { id } of (await r.send()).pendingApprovals) await recordApproval(r.open(), id, true);
    expect(await thrown(async () => await r.send(''))).toBe(problem);
    expect(said(problem)).toBe(`${LINE}pay [c1], ship [c2].`);
  });

  it('calls that did not start are not named: one that is not offered, and one whose arguments are no object', async () => {
    const problem = new Error(DOWN);
    const r = app([calls(call('c1', 'look'), { id: 'c2', name: 'ship', arguments: 'not an object' as unknown as JsonObject }), throwing(problem), calls(call('c3', 'look'), call('c4', 'nowhere'))], { look: () => 'seen', ship: () => 'shipped' });
    expect(await thrown(r.send)).toBe(problem);
    expect(said(problem)).toBe(`${LINE}look [c1].`);
    const refused = await thrown(async () => await r.send('next'));
    expect(refused).toBeInstanceOf(HarnessError);
    expect(said(refused)).toBe(`${LINE}look [c3].`);
  });

  it('an approved call of a stored step whose arguments are no object is not named', async () => {
    const problem = new Error(DOWN);
    const r = app([throwing(problem)], { look: () => 'seen', ship: () => 'shipped' }, ['look', 'ship']);
    const waits = (id: string): JsonObject => ({ approval_id: `a-${id}`, tool_call_id: id, arguments_format: 1 });
    await r.open().thread().record([{ type: 'user', content: 'go' }, {
      type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['look', 'ship'],
      tool_calls: [{ id: 'c1', name: 'ship', arguments: 'not an object' }, { id: 'c2', name: 'look', arguments: {} }], tool_approval_requests: [waits('c1'), waits('c2')],
    }]);
    for (const id of ['a-c1', 'a-c2']) await recordApproval(r.open(), id, true);
    expect(await thrown(async () => await r.send(''))).toBe(problem);
    expect(said(problem)).toBe(`${LINE}look [c2].`);
  });

  it('the calls of an earlier turn are not named', async () => {
    const problem = new Error(DOWN);
    const r = app([calls(call('c1', 'look')), done, calls(call('c2', 'look')), throwing(problem)], { look: () => 'seen' });
    await r.send();
    expect(await thrown(async () => await r.send('next'))).toBe(problem);
    expect(said(problem)).toBe(`${LINE}look [c2].`);
  });

  it('a tool that runs a turn of its own and fails with its error: neither the model nor a stored row holds the sentence', async () => {
    const inner = new Error('the inner turn failed'), problem = new Error(DOWN);
    const child = app([calls(call('i1', 'look')), throwing(inner)], { look: () => 'seen' });
    const r = app([calls(call('c1', 'helper')), throwing(problem)], { helper: async () => await child.send() });
    expect(await thrown(r.send)).toBe(problem);
    expect([said(inner), said(problem)]).toEqual([`${LINE}look [i1].`, `${LINE}helper [c1].`]);
    expect(await r.held()).toContain('The tool failed: the inner turn failed');
    expect(await r.held()).not.toContain('were started before');
    await r.send('next');
    expect(await r.held()).not.toContain('were started before');
  });

  it('an error that nothing can be put on, a thrown text and a thrown null: the app gets them as they are, and the event has the sentence', async () => {
    for (const problem of [Object.freeze(new Error(DOWN)), DOWN, null]) {
      const r = app([calls(call('c1', 'look')), throwing(problem)], { look: () => 'seen' });
      expect(await thrown(r.send)).toBe(problem);
      expect(r.failed.map(fieldOf)).toEqual([`${LINE}look [c1].`]);
    }
  });

  it('one error object that ends two turns: it names the calls of the later one, also when that started none', async () => {
    const problem = new Error(DOWN);
    const r = app([calls(call('c1', 'look')), throwing(problem), calls(call('c2', 'look')), throwing(problem), throwing(problem)], { look: () => 'seen' });
    const read: unknown[] = [];
    for (const prompt of ['one', 'two', 'three']) { expect(await thrown(async () => await r.send(prompt))).toBe(problem); read.push(said(problem)); }
    expect(read).toEqual([`${LINE}look [c1].`, `${LINE}look [c2].`, undefined]);
  });
});

it('a lock that was not obtained says that nothing was done under it, for each kind of owner', () => {
  expect([HarnessError.sessionLockOwned?.(2, 'running').message, HarnessError.sessionLockOwned?.(2, 'unproven').message]).toEqual([
    'Could not acquire the session lock within 2s. Another worker is holding it, so nothing was done under the lock.',
    'Could not acquire the session lock within 2s. Its owner cannot be proved dead, so it was not taken over and nothing was done under the lock.',
  ]);
});
