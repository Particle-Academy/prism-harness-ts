import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmResponse,
  type LlmToolCall,
  type Session,
} from '../src/index.js';
import { withWireIds } from '../src/wire-ids.js';
import { requestView, threadView } from '../src/thread-rows.js';

// What each model request SENDS, read as output only: no request carries a
// tool call id (or a Responses call id) twice, every call is answered by the
// result written for ITS arguments, and request k is sent again unchanged
// inside request k+1. The rows as stored keep the original ids. Offline;
// every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

let counter = 0;
function rig(steps: LlmResponse[], gated: string[] = []) {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  counter += 1;
  const session = harness.for({ type: 'User', id: 1 }).session(`wire-${counter}`);
  const ran: JsonObject[] = [];
  const requests: JsonObject[][] = [];
  const queue = [...steps];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'W.', tools: ['weather'], max_steps: 6, requires_approval: gated } } }),
    tools: new ToolRegistry().register({ name: 'weather', handle: (args: JsonObject) => { ran.push(args); return `weather in ${String(args.city)}`; } }),
    client: async (request): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request.messages)) as JsonObject[]);
      return queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
    },
  });
  return { session, agent, ran, requests };
}

const call = (id: string, city: string, resultId: string | null = null) => ({ id, name: 'weather', arguments: { city }, resultId });

/** Every id a request sends for a call, and each result's call it names, with the arguments of both. */
function wire(messages: readonly JsonObject[]): { ids: string[]; pairs: [string, string, string][] } {
  const ids: string[] = [];
  const args = new Map<string, string>();
  const pairs: [string, string, string][] = [];
  for (const row of messages) {
    if (row.type === 'assistant' && Array.isArray(row.tool_calls)) {
      for (const sent of row.tool_calls as JsonObject[]) {
        ids.push(sent.id as string);
        if (typeof sent.result_id === 'string' && sent.result_id !== sent.id) ids.push(sent.result_id);
        args.set(sent.id as string, JSON.stringify(sent.arguments));
      }
    }
    if (row.type === 'tool_result' && Array.isArray(row.tool_results)) {
      for (const result of row.tool_results as JsonObject[]) pairs.push([result.tool_call_id as string, args.get(result.tool_call_id as string) ?? '?', JSON.stringify(result.args)]);
    }
  }
  return { ids, pairs };
}

function expectClean(requests: readonly JsonObject[][]): void {
  requests.forEach((messages, at) => {
    const { ids, pairs } = wire(messages);
    expect(new Set(ids).size, `request ${at + 1}: ${ids.join(', ')}`).toBe(ids.length);
    for (const [id, sent, answered] of pairs) expect(answered, `request ${at + 1}: ${id} is answered for its own arguments`).toBe(sent);
  });
}

function expectPrefixes(requests: readonly JsonObject[][]): void {
  for (let at = 1; at < requests.length; at += 1) {
    const earlier = requests[at - 1]!;
    expect(requests[at]!.slice(0, earlier.length), `request ${at} is the start of request ${at + 1}`).toEqual(earlier);
  }
}

describe('each same-id call is sent under its own wire id, with its own result', () => {
  it('two calls the model emits in one step with one id: both run, and the next request answers each', async () => {
    const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [call('c1', 'Paris'), call('c1', 'Rome')] }]);
    await r.agent.send(r.session, 'Paris and Rome?');

    expect(r.ran).toEqual([{ city: 'Paris' }, { city: 'Rome' }]);
    expect(wire(r.requests[1]!).ids).toEqual(['c1', 'c1_1']);
    expectClean(r.requests);
    const stored = (await r.session.thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'assistant');
    expect((stored[0]!.tool_calls as JsonObject[]).map((sent) => sent.id)).toEqual(['c1', 'c1']);
  });

  it('a later step the model emits reusing an answered id', async () => {
    const r = rig([
      { text: '', finishReason: 'tool_calls', toolCalls: [call('c1', 'Paris')] },
      { text: '', finishReason: 'tool_calls', toolCalls: [call('c1', 'Rome')] },
    ]);
    await r.agent.send(r.session, 'Paris, then Rome?');

    expect(wire(r.requests.at(-1)!).ids).toEqual(['c1', 'c1_1']);
    expectClean(r.requests);
    expectPrefixes(r.requests);
  });

  it('a Responses call reused by a later step: the item id keeps its fc_ prefix and the call id is renamed too', async () => {
    const r = rig([
      { text: '', finishReason: 'tool_calls', toolCalls: [call('fc_1', 'Paris', 'call_1')] },
      { text: '', finishReason: 'tool_calls', toolCalls: [call('fc_1', 'Rome', 'call_1')] },
    ]);
    await r.agent.send(r.session, 'Paris, then Rome?');

    expect(wire(r.requests.at(-1)!).ids).toEqual(['fc_1', 'call_1', 'fc_1_1', 'call_1_1']);
    const results = r.requests.at(-1)!.filter((row) => row.type === 'tool_result').flatMap((row) => row.tool_results as JsonObject[]);
    expect(results.map((result) => [result.tool_call_id, result.tool_call_result_id])).toEqual([['fc_1', 'call_1'], ['fc_1_1', 'call_1_1']]);
    expectClean(r.requests);
  });

  it('an item id equal to its call id stays equal when renamed', async () => {
    const r = rig([
      { text: '', finishReason: 'tool_calls', toolCalls: [call('c1', 'Paris', 'c1')] },
      { text: '', finishReason: 'tool_calls', toolCalls: [call('c1', 'Rome', 'c1')] },
    ]);
    await r.agent.send(r.session, 'Paris, then Rome?');

    const calls = r.requests.at(-1)!.filter((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).length > 0).flatMap((row) => row.tool_calls as JsonObject[]);
    expect(calls.map((sent) => [sent.id, sent.result_id])).toEqual([['c1', 'c1'], ['c1_1', 'c1_1']]);
  });

  for (const order of ['A', 'B'] as const) {
    for (const shape of ['changed-args', 'original-and-changed'] as const) {
      it(`a host copy of the parked step (${shape}, order ${order}): no request sends c1 twice, and each call is answered for its own arguments`, async () => {
        const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [call('c1', 'Paris')] }], ['weather']);
        const first = await r.agent.send(r.session, 'go');
        const approval = first.pendingApprovals[0]!.id;
        const decide = async () => { await recordApproval(r.session, approval, true).catch(() => undefined); };
        if (order === 'A') await decide();
        const parked = (await r.session.thread().messages()).map((entry) => entry.message).find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && (row.tool_calls as JsonObject[]).length > 0)!;
        const copy = JSON.parse(JSON.stringify(parked)) as JsonObject;
        const original = (copy.tool_calls as JsonObject[])[0]!;
        const changed = { ...original, arguments: { city: 'Rome' } };
        copy.tool_calls = shape === 'changed-args' ? [changed] : [original, changed];
        await r.session.thread().record([copy]);
        if (order === 'B') await decide();
        for (let resume = 0; resume < 3; resume += 1) await r.agent.send(r.session, '').catch(() => undefined);
        await r.agent.send(r.session, 'next').catch(() => undefined);

        expect(r.requests.length).toBeGreaterThan(1);
        expectClean(r.requests);
        // Stored: both steps still name c1.
        const stored = (await r.session.thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'assistant' && Array.isArray(row.tool_calls));
        expect(stored.flatMap((row) => (row.tool_calls as JsonObject[]).filter((sent) => sent !== null && typeof sent === 'object').map((sent) => sent.id)).every((id) => id === 'c1')).toBe(true);
      });
    }
  }
});

describe('one turn per run of call rows', () => {
  const step = (calls: [string, string][]): JsonObject => ({ type: 'assistant', content: '', tool_calls: calls.map(([id, city]) => ({ id, name: 'weather', arguments: { city }, result_id: null, reasoning_id: null, reasoning_summary: null })), additional_content: {}, tool_approval_requests: [] });
  const results = (entries: [string, string][]): JsonObject => ({ type: 'tool_result', tool_results: entries.map(([id, city]) => ({ tool_call_id: id, tool_name: 'weather', args: { city }, result: city, tool_call_result_id: null, artifacts: [] })), tool_approval_responses: [] });
  const text: JsonObject = { type: 'assistant', content: 'And Rome.', tool_calls: [], additional_content: {}, tool_approval_requests: [] };

  it('a text-only assistant row between two call rows does not end the turn: their results pair in order', () => {
    const sent = withWireIds([step([['c1', 'Paris']]), text, step([['c1', 'Rome']]), results([['c1', 'Paris'], ['c1', 'Rome']])]);
    expect(wire(sent).ids).toEqual(['c1', 'c1_1']);
    expect(wire(sent).pairs).toEqual([['c1', '{"city":"Paris"}', '{"city":"Paris"}'], ['c1_1', '{"city":"Rome"}', '{"city":"Rome"}']]);
  });

  it('a tool-result row ends the turn: a result for the earlier turn after the next turn\'s calls is refused', () => {
    expect(() => withWireIds([step([['c1', 'Paris']]), results([['c1', 'Paris']]), step([['c2', 'Rome']]), results([['c2', 'Rome'], ['c1', 'Paris']])]))
      .toThrow(expect.objectContaining({ code: 'duplicate_tool_call_id' }));
  });

  it('same-id results listed out of call order are refused, never re-paired by their arguments', () => {
    expect(() => withWireIds([step([['c1', 'Paris'], ['c1', 'Rome']]), results([['c1', 'Rome'], ['c1', 'Paris']])]))
      .toThrow(expect.objectContaining({ code: 'duplicate_tool_call_id' }));
    expect(() => requestView([step([['c1', 'Paris'], ['c1', 'Rome']]), results([['c1', 'Rome'], ['c1', 'Paris']])]))
      .toThrow(expect.objectContaining({ code: 'duplicate_tool_call_id' }));
  });

  it('a same-id result whose tool name is not that of its in-order call is refused', () => {
    const named = results([['c1', 'Paris'], ['c1', 'Rome']]);
    (named.tool_results as JsonObject[])[1]!.tool_name = 'forecast';
    expect(() => withWireIds([step([['c1', 'Paris'], ['c1', 'Rome']]), named])).toThrow(expect.objectContaining({ code: 'duplicate_tool_call_id' }));
  });

  it('a same-id result with absent or empty arguments makes no claim: it pairs in order', () => {
    const bare = results([['c1', 'Paris'], ['c1', 'Rome']]);
    delete (bare.tool_results as JsonObject[])[0]!.args;
    (bare.tool_results as JsonObject[])[1]!.args = {};
    expect(wire(withWireIds([step([['c1', 'Paris'], ['c1', 'Rome']]), bare])).ids).toEqual(['c1', 'c1_1']);
    expect((withWireIds([step([['c1', 'Paris'], ['c1', 'Rome']]), bare])[1]!.tool_results as JsonObject[]).map((entry) => entry.tool_call_id)).toEqual(['c1', 'c1_1']);
    // A 0.3.0 result row (one per call, no arguments) reads as {}: no claim either.
    const legacy = (city: string): JsonObject => ({ type: 'tool_result', tool_call_id: 'c1', name: 'weather', result: city });
    expect(() => requestView([step([['c1', 'Paris'], ['c1', 'Rome']]), legacy('Paris'), legacy('Rome')])).not.toThrow();
  });

  it('more same-id results than calls is refused', () => {
    expect(() => withWireIds([step([['c1', 'Paris'], ['c1', 'Rome']]), results([['c1', 'Paris'], ['c1', 'Rome'], ['c1', 'Rome']])]))
      .toThrow(expect.objectContaining({ code: 'duplicate_tool_call_id' }));
  });

  it('same-id results in call order pair in order; distinct ids pair by id, in any order', () => {
    expect(wire(withWireIds([step([['c1', 'Paris'], ['c1', 'Rome']]), results([['c1', 'Paris'], ['c1', 'Rome']])])).pairs)
      .toEqual([['c1', '{"city":"Paris"}', '{"city":"Paris"}'], ['c1_1', '{"city":"Rome"}', '{"city":"Rome"}']]);
    expect(wire(withWireIds([step([['a', 'Paris'], ['b', 'Rome']]), results([['b', 'Rome'], ['a', 'Paris']])])).pairs)
      .toEqual([['b', '{"city":"Rome"}', '{"city":"Rome"}'], ['a', '{"city":"Paris"}', '{"city":"Paris"}']]);
  });

  describe('the replay puts a step\u2019s same-id results into call order by tool name, when the name decides', () => {
    const mixed = (calls: [string, string][]): JsonObject => ({ type: 'assistant', content: '', tool_calls: calls.map(([name, n]) => ({ id: 'dup', name, arguments: { n }, result_id: null, reasoning_id: null, reasoning_summary: null })), additional_content: {}, tool_approval_requests: [] });
    const answers = (entries: [string, string][]): JsonObject => ({ type: 'tool_result', tool_results: entries.map(([name, n]) => ({ tool_call_id: 'dup', tool_name: name, args: { n }, result: `${name}-${n}`, tool_call_result_id: null, artifacts: [] })), tool_approval_responses: [] });

    it('two same-id calls with different tools, results stored in the other order: replayed in call order, each sent with its own call', () => {
      const rows = [mixed([['echo', '1'], ['free', '2']]), answers([['free', '2'], ['echo', '1']])];
      const viewed = threadView(rows);
      expect((viewed[1]!.tool_results as JsonObject[]).map((entry) => entry.tool_name)).toEqual(['echo', 'free']);
      const sent = requestView(rows);
      expect((sent[0]!.tool_calls as JsonObject[]).map((call) => [call.id, call.name])).toEqual([['dup', 'echo'], ['dup_1', 'free']]);
      expect((sent[1]!.tool_results as JsonObject[]).map((entry) => [entry.tool_call_id, entry.tool_name, entry.result])).toEqual([['dup', 'echo', 'echo-1'], ['dup_1', 'free', 'free-2']]);
    });

    const withSolo = (): JsonObject => {
      const step = mixed([['echo', '1'], ['free', '2']]);
      (step.tool_calls as JsonObject[]).push({ id: 'solo', name: 'echo', arguments: { n: '3' }, result_id: null, reasoning_id: null, reasoning_summary: null });
      return step;
    };
    const soloResult = { tool_call_id: 'solo', tool_name: 'echo', args: { n: '3' }, result: 'solo', tool_call_result_id: null, artifacts: [] };

    it('every result of the step is placed: one by the only call with its id, the others by the only same-id call with their tool name; sorted stably by call', () => {
      const row = answers([['free', '2'], ['echo', '1']]);
      (row.tool_results as JsonObject[]).unshift({ ...soloResult });
      expect((threadView([withSolo(), row])[1]!.tool_results as JsonObject[]).map((entry) => [entry.tool_call_id, entry.tool_name])).toEqual([['dup', 'echo'], ['dup', 'free'], ['solo', 'echo']]);
    });

    it('one result that cannot be placed keeps the whole step in row order', () => {
      // The second result names the tool whose call the first already took.
      const taken = answers([['free', '2'], ['free', '1']]);
      (taken.tool_results as JsonObject[]).unshift({ ...soloResult });
      expect((threadView([withSolo(), taken])[1]!.tool_results as JsonObject[]).map((entry) => entry.result)).toEqual(['solo', 'free-2', 'free-1']);
    });

    it('same-id calls that share a tool name are filled in row order by that name\u2019s results; the other names are placed beside them (the shrunk case)', () => {
      // b/free, b/echo, b/free: the frees ran at step time, echo was answered later.
      const rows = [mixed([['free', '1'], ['echo', '2'], ['free', '3']]), answers([['free', '1'], ['free', '3'], ['echo', '2']])];
      expect((threadView(rows)[1]!.tool_results as JsonObject[]).map((entry) => [entry.tool_name, (entry.args as JsonObject).n])).toEqual([['free', '1'], ['echo', '2'], ['free', '3']]);
      const sent = requestView(rows);
      expect((sent[0]!.tool_calls as JsonObject[]).map((call) => [call.id, call.name, (call.arguments as JsonObject).n])).toEqual([['dup', 'free', '1'], ['dup_1', 'echo', '2'], ['dup_2', 'free', '3']]);
      expect((sent[1]!.tool_results as JsonObject[]).map((entry) => [entry.tool_call_id, entry.result])).toEqual([['dup', 'free-1'], ['dup_1', 'echo-2'], ['dup_2', 'free-3']]);
    });

    it('a result with no name whose id repeats is unplaceable: the whole step keeps row order', () => {
      const row = answers([['free', '1'], ['free', '3'], ['echo', '2']]);
      delete (row.tool_results as JsonObject[])[2]!.tool_name;
      const rows = [mixed([['free', '1'], ['echo', '2'], ['free', '3']]), row];
      expect((threadView(rows)[1]!.tool_results as JsonObject[]).map((entry) => (entry.args as JsonObject).n)).toEqual(['1', '3', '2']);
    });

    it('a step whose call ids are all distinct is never reordered', () => {
      const step = { type: 'assistant', content: '', tool_calls: [['a', 'echo'], ['b', 'free']].map(([id, name]) => ({ id, name, arguments: {}, result_id: null, reasoning_id: null, reasoning_summary: null })), additional_content: {}, tool_approval_requests: [] };
      const row = { type: 'tool_result', tool_results: [['b', 'free'], ['a', 'echo']].map(([id, name]) => ({ tool_call_id: id, tool_name: name, args: {}, result: id, tool_call_result_id: null, artifacts: [] })), tool_approval_responses: [] };
      expect((threadView([step, row])[1]!.tool_results as JsonObject[]).map((entry) => entry.tool_call_id)).toEqual(['b', 'a']);
    });

    it('same-id calls that share a tool name: the name cannot decide, row order is kept, and a contradiction is refused', () => {
      const rows = [mixed([['echo', '1'], ['echo', '2']]), answers([['echo', '2'], ['echo', '1']])];
      expect((threadView(rows)[1]!.tool_results as JsonObject[]).map((entry) => (entry.args as JsonObject).n)).toEqual(['2', '1']);
      expect(() => requestView(rows)).toThrow(expect.objectContaining({ code: 'duplicate_tool_call_id' }));
    });

    it('a result with no tool name: row order is kept, and a contradiction is refused', () => {
      const row = answers([['free', '2'], ['echo', '1']]);
      delete (row.tool_results as JsonObject[])[0]!.tool_name;
      const rows = [mixed([['echo', '1'], ['free', '2']]), row];
      expect((threadView(rows)[1]!.tool_results as JsonObject[]).map((entry) => (entry.args as JsonObject).n)).toEqual(['2', '1']);
      expect(() => requestView(rows)).toThrow(expect.objectContaining({ code: 'duplicate_tool_call_id' }));
    });

    it('never across steps: a later step\u2019s results are not moved into an earlier step', () => {
      const rows = [mixed([['echo', '1'], ['free', '2']]), answers([['echo', '1'], ['free', '2']]), mixed([['free', '3'], ['echo', '4']]), answers([['echo', '4'], ['free', '3']])];
      const viewed = threadView(rows);
      expect((viewed[1]!.tool_results as JsonObject[]).map((entry) => (entry.args as JsonObject).n)).toEqual(['1', '2']);
      expect((viewed[3]!.tool_results as JsonObject[]).map((entry) => (entry.args as JsonObject).n)).toEqual(['3', '4']);
    });
  });

  it('a stored step whose same-id results are out of call order: the request is refused and nothing is sent', async () => {
    const r = rig([]);
    await r.session.thread().record([
      { type: 'user', content: 'Paris and Rome?' },
      step([['c1', 'Paris'], ['c1', 'Rome']]),
      results([['c1', 'Rome'], ['c1', 'Paris']]),
    ]);
    await expect(r.agent.send(r.session, 'next')).rejects.toMatchObject({ code: 'duplicate_tool_call_id' });
    expect(r.requests).toEqual([]);
  });
});

describe('a call id repeated anywhere in the request: its results are checked against their calls', () => {
  const step = (calls: [string, string][]): JsonObject => ({ type: 'assistant', content: '', tool_calls: calls.map(([id, city]) => ({ id, name: 'weather', arguments: { city }, result_id: null, reasoning_id: null, reasoning_summary: null })), additional_content: {}, tool_approval_requests: [] });
  const results = (entries: [string, string][]): JsonObject => ({ type: 'tool_result', tool_results: entries.map(([id, city]) => ({ tool_call_id: id, tool_name: 'weather', args: { city }, result: city, tool_call_result_id: null, artifacts: [] })), tool_approval_responses: [] });

  async function sendAfter(rows: JsonObject[]) {
    const r = rig([]);
    await r.session.thread().record([{ type: 'user', content: 'Paris, then Rome?' }, ...rows]);
    const sent = r.agent.send(r.session, 'next');
    return { r, sent };
  }

  it('a later step reuses an earlier step\u2019s id and its result states the earlier call\u2019s arguments: refused, nothing sent, nothing run', async () => {
    const { r, sent } = await sendAfter([step([['c1', 'Paris']]), results([['c1', 'Paris']]), step([['c1', 'Rome']]), results([['c1', 'Paris']])]);
    await expect(sent).rejects.toMatchObject({ code: 'duplicate_tool_call_id' });
    expect(r.requests).toEqual([]);
    expect(r.ran).toEqual([]);
  });

  it('a later step\u2019s result naming another tool than its in-order call, under an id an earlier step used: refused by the wire pass', () => {
    const later = results([['c1', 'Rome']]);
    (later.tool_results as JsonObject[])[0]!.tool_name = 'forecast';
    expect(() => withWireIds([step([['c1', 'Paris']]), results([['c1', 'Paris']]), step([['c1', 'Rome']]), later]))
      .toThrow(expect.objectContaining({ code: 'duplicate_tool_call_id' }));
    // An id the request carries once: its result is not compared.
    const lone = results([['c2', 'Rome']]);
    (lone.tool_results as JsonObject[])[0]!.tool_name = 'forecast';
    expect(() => withWireIds([step([['c1', 'Paris']]), results([['c1', 'Paris']]), step([['c2', 'Rome']]), lone])).not.toThrow();
  });

  it('an earlier step\u2019s result contradicting its call, under an id a later step reuses: refused, nothing sent', async () => {
    const { r, sent } = await sendAfter([step([['c1', 'Paris']]), results([['c1', 'Rome']]), step([['c1', 'Rome']]), results([['c1', 'Rome']])]);
    await expect(sent).rejects.toMatchObject({ code: 'duplicate_tool_call_id' });
    expect(r.requests).toEqual([]);
  });

  it('control: the same id in two steps, each result stating its own call: sent, each under its own wire id', async () => {
    const { r, sent } = await sendAfter([step([['c1', 'Paris']]), results([['c1', 'Paris']]), step([['c1', 'Rome']]), results([['c1', 'Rome']])]);
    await sent;
    expect(r.requests).toHaveLength(1);
    expect(wire(r.requests[0]!).ids).toEqual(['c1', 'c1_1']);
    expectClean(r.requests);
  });

  it('control: a result with absent or empty arguments makes no claim, wherever its id repeats', async () => {
    const bare = results([['c1', 'Rome']]);
    delete (bare.tool_results as JsonObject[])[0]!.args;
    const empty = results([['c1', 'Paris']]);
    (empty.tool_results as JsonObject[])[0]!.args = {};
    const { r, sent } = await sendAfter([step([['c1', 'Paris']]), empty, step([['c1', 'Rome']]), bare]);
    await sent;
    expect(wire(r.requests[0]!).ids).toEqual(['c1', 'c1_1']);
  });

  for (const name of ['forecast', 'weather ', 'WEATHER']) {
    it(`a later step\u2019s result stored under the tool name ${JSON.stringify(name)}, under an id an earlier step used: refused at send, nothing sent`, async () => {
      const later = results([['c1', 'Rome']]);
      (later.tool_results as JsonObject[])[0]!.tool_name = name;
      const { r, sent } = await sendAfter([step([['c1', 'Paris']]), results([['c1', 'Paris']]), step([['c1', 'Rome']]), later]);
      await expect(sent).rejects.toMatchObject({ code: 'duplicate_tool_call_id' });
      expect(r.requests).toEqual([]);
    });
  }

  it('control: a result stored with an empty tool name makes no claim through it, as the reference reads it', async () => {
    const later = results([['c1', 'Rome']]);
    (later.tool_results as JsonObject[])[0]!.tool_name = '';
    const { r, sent } = await sendAfter([step([['c1', 'Paris']]), results([['c1', 'Paris']]), step([['c1', 'Rome']]), later]);
    await sent;
    expect(wire(r.requests[0]!).ids).toEqual(['c1', 'c1_1']);
  });

  it('two same-id calls of one step with different tools, each result stored under the other tool\u2019s name: refused at send', async () => {
    const both = step([['c1', 'Paris'], ['c1', 'Rome']]);
    (both.tool_calls as JsonObject[])[1]!.name = 'forecast';
    const swapped = results([['c1', 'Paris'], ['c1', 'Rome']]);
    (swapped.tool_results as JsonObject[])[0]!.tool_name = 'forecast';
    (swapped.tool_results as JsonObject[])[1]!.tool_name = 'weather';
    const { r, sent } = await sendAfter([both, swapped]);
    await expect(sent).rejects.toMatchObject({ code: 'duplicate_tool_call_id' });
    expect(r.requests).toEqual([]);
  });

  it('a host step whose replayed tool_use block states other arguments than its call: stored sealed to its call\u2019s arguments, so what is sent agrees with the result', async () => {
    const host = step([['c1', 'Paris']]);
    host.additional_content = { content_blocks: [{ type: 'tool_use', id: 'c1', name: 'weather', input: { city: 'Rome' } }] };
    const { r, sent } = await sendAfter([host, results([['c1', 'Paris']]), step([['c1', 'Rome']]), results([['c1', 'Rome']])]);
    await sent;
    const replayed = r.requests[0]!.find((row) => row.type === 'assistant' && (row.additional_content as JsonObject | undefined)?.content_blocks !== undefined)!;
    expect((replayed.additional_content as JsonObject).content_blocks).toEqual([{ type: 'tool_use', id: 'c1', name: 'weather', input: { city: 'Paris' } }]);
    expect(wire(r.requests[0]!).pairs).toEqual([['c1', '{"city":"Paris"}', '{"city":"Paris"}'], ['c1_1', '{"city":"Rome"}', '{"city":"Rome"}']]);
  });

  it('rows given to the request view unsealed, a replayed tool_use block stating other arguments than its call under a repeated id: refused', () => {
    const host = step([['c1', 'Paris']]);
    host.additional_content = { content_blocks: [{ type: 'tool_use', id: 'c1', name: 'weather', input: { city: 'Rome' } }] };
    expect(() => requestView([host, results([['c1', 'Paris']]), step([['c1', 'Rome']]), results([['c1', 'Rome']])])).toThrow(expect.objectContaining({ code: 'duplicate_tool_call_id' }));
    // The same block under an id the request carries once is not compared.
    expect(() => requestView([host, results([['c1', 'Paris']]), step([['c2', 'Rome']]), results([['c2', 'Rome']])])).not.toThrow();
  });

  it('control: a replayed tool_use block stating its call\u2019s own arguments is sent with its call', async () => {
    const host = step([['c1', 'Paris']]);
    host.additional_content = { content_blocks: [{ type: 'tool_use', id: 'c1', name: 'weather', input: { city: 'Paris' } }] };
    const { r, sent } = await sendAfter([host, results([['c1', 'Paris']]), step([['c1', 'Rome']]), results([['c1', 'Rome']])]);
    await sent;
    expect(wire(r.requests[0]!).ids).toEqual(['c1', 'c1_1']);
  });

  it('control: an id that appears once in the whole request leaves its result\u2019s arguments uncompared', async () => {
    const { r, sent } = await sendAfter([step([['c1', 'Paris']]), results([['c1', 'Paris']]), step([['c2', 'Rome']]), results([['c2', 'Madrid']])]);
    await sent;
    expect(r.requests).toHaveLength(1);
    expect(wire(r.requests[0]!).ids).toEqual(['c1', 'c2']);
  });
});

describe('a resume whose stored rows hold a contradicting result runs nothing more', () => {
  const at = (city: string, id: string): LlmToolCall => ({ id, name: 'weather', arguments: { city }, resultId: null });
  const forged = (city: string, name = 'weather'): JsonObject => ({ type: 'tool_result', tool_results: [{ tool_call_id: 'c1', tool_name: name, args: { city }, result: `forged ${city}`, tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [] });

  /** c1 approved and run, then a step [a, b, c1] parked on its approvals; `during` runs while a's call runs. */
  async function parked(during?: (session: Session) => Promise<void>) {
    const ran: string[] = [];
    const requests: number[] = [];
    const queue: LlmResponse[] = [
      { text: '', finishReason: 'tool_calls', toolCalls: [at('Paris', 'c1')] },
      { text: '', finishReason: 'tool_calls', toolCalls: [at('Oslo', 'a'), at('Bern', 'b'), at('Rome', 'c1')] },
    ];
    const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
    counter += 1;
    const session = harness.for({ type: 'User', id: 1 }).session(`resume-${counter}`);
    const agent = new AgentRuntime({
      modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'W.', tools: ['weather'], max_steps: 6, requires_approval: ['weather'] } } }),
      tools: new ToolRegistry().register({ name: 'weather', handle: async (args: JsonObject) => {
        ran.push(String(args.city));
        if (args.city === 'Oslo' && during !== undefined) await during(session);
        return `weather in ${String(args.city)}`;
      } }),
      client: async (): Promise<LlmResponse> => { requests.push(1); return queue.shift() ?? { text: 'Done.', finishReason: 'stop' }; },
    });
    const first = await agent.send(session, 'go');
    await recordApproval(session, first.pendingApprovals[0]!.id, true);
    const second = await agent.send(session, '');
    expect(second.pendingApprovals).toHaveLength(3);
    return { session, agent, ran, requests, approvals: second.pendingApprovals.map((approval) => approval.id) };
  }

  for (const [title, row] of [['states the earlier c1 call\u2019s arguments', forged('Paris')], ['names another tool', forged('Rome', 'forecast')]] as const) {
    it(`a host result for the parked c1 that ${title}: the resume is refused before any approved call runs`, async () => {
      const p = await parked();
      await p.session.thread().record([row]);
      for (const id of p.approvals.slice(0, 2)) await recordApproval(p.session, id, true);
      const ran = p.ran.length;
      const sent = p.requests.length;
      await expect(p.agent.send(p.session, '')).rejects.toMatchObject({ code: 'duplicate_tool_call_id' });
      expect(p.ran.slice(ran)).toEqual([]);
      expect(p.requests.length).toBe(sent);
    });
  }

  it('a contradicting result written while an approved call runs: no later approved call of the resume runs', async () => {
    const p = await parked(async (session) => { await session.thread().record([forged('Paris')]); });
    for (const id of p.approvals.slice(0, 2)) await recordApproval(p.session, id, true);
    const ran = p.ran.length;
    const sent = p.requests.length;
    await expect(p.agent.send(p.session, '')).rejects.toMatchObject({ code: 'duplicate_tool_call_id' });
    expect(p.ran.slice(ran)).toEqual(['Oslo']);
    expect(p.requests.length).toBe(sent);
  });
});

describe('a host row whose replayed provider items are stored in another order than its calls', () => {
  const callRow = (calls: [string, string, string][], additional: JsonObject): JsonObject => ({ type: 'assistant', content: '', tool_calls: calls.map(([id, name, city]) => ({ id, name, arguments: { city }, result_id: null, reasoning_id: null, reasoning_summary: null })), additional_content: additional, tool_approval_requests: [] });
  const answers = (entries: [string, string, string][]): JsonObject => ({ type: 'tool_result', tool_results: entries.map(([id, name, city]) => ({ tool_call_id: id, tool_name: name, args: { city }, result: `${name} ${city}`, tool_call_result_id: null, artifacts: [] })), tool_approval_responses: [] });
  const block = ([id, name, city]: [string, string, string]): JsonObject => ({ type: 'tool_use', id, name, input: { city } });
  const item = ([id, name, city]: [string, string, string]): JsonObject => ({ type: 'function_call', id, call_id: id, name, arguments: JSON.stringify({ city }), status: 'completed' });

  /** Every replayed item, and every result, on the wire names the call with its wire id, and states that call's tool and arguments. */
  function expectPaired(messages: readonly JsonObject[]): void {
    const calls = new Map<string, { name: string; args: string }>();
    for (const row of messages) {
      if (row.type === 'assistant' && Array.isArray(row.tool_calls)) {
        for (const sent of row.tool_calls as JsonObject[]) calls.set(sent.id as string, { name: sent.name as string, args: JSON.stringify(sent.arguments) });
        const additional = (row.additional_content ?? {}) as JsonObject;
        for (const entry of [...((additional.content_blocks ?? []) as JsonObject[]), ...((additional.output_items ?? []) as JsonObject[])]) {
          if (entry.type !== 'tool_use' && entry.type !== 'function_call') continue;
          const own = calls.get(entry.id as string);
          expect(own, `item ${String(entry.id)} names a call`).toBeDefined();
          expect(entry.name, `item ${String(entry.id)}'s tool`).toBe(own!.name);
          const stated = entry.type === 'tool_use' ? entry.input : JSON.parse(entry.arguments as string);
          expect(JSON.stringify(stated), `item ${String(entry.id)}'s arguments`).toBe(own!.args);
        }
      }
      if (row.type === 'tool_result' && Array.isArray(row.tool_results)) {
        for (const result of row.tool_results as JsonObject[]) {
          const own = calls.get(result.tool_call_id as string)!;
          expect(`${String(result.result)}`, `result for ${String(result.tool_call_id)}`).toBe(`${own.name} ${(JSON.parse(own.args) as { city: string }).city}`);
        }
      }
    }
  }

  const cases: [string, [string, string, string][], (calls: [string, string, string][]) => JsonObject][] = [
    ['two calls sharing an id, different tools, tool_use blocks swapped', [['c1', 'weather', 'Paris'], ['c1', 'forecast', 'Rome']], (calls) => ({ content_blocks: [block(calls[1]!), block(calls[0]!)] })],
    ['two calls sharing an id and a tool, tool_use blocks swapped', [['c1', 'weather', 'Paris'], ['c1', 'weather', 'Rome']], (calls) => ({ content_blocks: [block(calls[1]!), block(calls[0]!)] })],
    ['two calls sharing an id, different tools, function_call items swapped', [['c1', 'weather', 'Paris'], ['c1', 'forecast', 'Rome']], (calls) => ({ output_items: [item(calls[1]!), item(calls[0]!)] })],
    ['two calls with distinct ids, tool_use blocks swapped', [['a', 'weather', 'Paris'], ['b', 'forecast', 'Rome']], (calls) => ({ content_blocks: [block(calls[1]!), block(calls[0]!)] })],
    ['two calls with distinct ids, function_call items swapped', [['a', 'weather', 'Paris'], ['b', 'forecast', 'Rome']], (calls) => ({ output_items: [item(calls[1]!), item(calls[0]!)] })],
  ];

  for (const [title, calls, additional] of cases) {
    it(`${title}: each item and result is sent paired with its own call, or the request is refused`, async () => {
      const r = rig([]);
      await r.session.thread().record([{ type: 'user', content: 'Paris and Rome?' }, callRow(calls, additional(calls)), answers(calls)]);
      const outcome = await r.agent.send(r.session, 'next').then(() => 'sent', (error: { code?: string }) => error.code ?? String(error));
      if (outcome !== 'sent') {
        expect(outcome).toBe('duplicate_tool_call_id');
        expect(r.requests).toEqual([]);
        return;
      }
      expect(r.requests.length).toBeGreaterThan(0);
      for (const request of r.requests) expectPaired(request);
    });
  }
});
