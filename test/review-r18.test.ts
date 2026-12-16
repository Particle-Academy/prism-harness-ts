import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { ARGUMENTS_AS_SENT } from '../src/thread-rows.js';

// G-387 round 18 (BRIEF-R18, r18-READY.txt), at the public seams: send,
// recordApproval, a host's thread().record(). Every check of what the model
// is shown reads the request ACTUALLY SENT. No network; stores in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

interface Rig {
  session: Session;
  agent: AgentRuntime;
  ran: JsonObject[];
  requests: LlmRequest[];
  queue: LlmResponse[];
}

function rig(options: { tools?: string[]; gated?: string[]; maxSteps?: number } = {}): Rig {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  const session = harness.for({ type: 'User', id: 1 }).session('r18');
  const ran: JsonObject[] = [];
  const requests: LlmRequest[] = [];
  const queue: LlmResponse[] = [];
  const tools = new ToolRegistry();
  for (const name of options.tools ?? ['echo']) tools.register({ name, handle: (args: JsonObject) => { ran.push({ tool: name, ...args }); return `${name}:${JSON.stringify(args)}`; } });
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: options.tools ?? ['echo'], max_steps: options.maxSteps ?? 6, requires_approval: options.gated ?? ['echo'] } } }),
    tools,
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return queue.shift() ?? { text: 'done', finishReason: 'stop' };
    },
  });
  return { session, agent, ran, requests, queue };
}

/** A tool-call step as a host records it: [id, tool, args, approval id or null]. */
function hostStep(calls: [string, string, JsonObject, string | null][], extra: JsonObject = {}): JsonObject {
  return {
    type: 'assistant',
    content: '',
    tool_calls: calls.map(([id, name, args]) => ({ id, name, arguments: args, result_id: null, reasoning_id: null, reasoning_summary: null })),
    additional_content: {},
    tool_approval_requests: calls.flatMap(([id, , , approval]) => (approval === null ? [] : [{ approval_id: approval, tool_call_id: id, arguments_format: ARGUMENTS_AS_SENT }])),
    ...extra,
  };
}

const result = (id: string, name: string, args: JsonObject, text: string): JsonObject => ({
  type: 'tool_result',
  tool_results: [{ tool_call_id: id, tool_name: name, args, result: text, tool_call_result_id: null, artifacts: [] }],
  tool_approval_responses: [],
});

/** For each step in a sent request: its call ids and, in its own result run, the results by call id. */
function answers(request: LlmRequest): { calls: string[]; results: [string, string][] }[] {
  const rows = request.messages as JsonObject[];
  return rows.flatMap((row, at) => {
    if (row.type !== 'assistant' || !Array.isArray(row.tool_calls) || row.tool_calls.length === 0) return [];
    const results: [string, string][] = [];
    for (let next = at + 1; next < rows.length && rows[next]!.type === 'tool_result'; next += 1) {
      for (const entry of rows[next]!.tool_results as JsonObject[]) results.push([String(entry.tool_call_id), String(entry.result)]);
    }
    return [{ calls: (row.tool_calls as JsonObject[]).map((call) => String(call.id)), results }];
  });
}

describe('A3: ONE assignment of results to calls, for the readers and for what is sent', () => {
  it('the review probe: calls A(x,{d:1}) and B(x,{d:2}); rows [(x,{d:9})] then [(x,{d:1})]: the second row is a repeat of A, never sent as B\'s; B, with no outcome, is denied as replaced by the new message', async () => {
    const r = rig({ gated: [] });
    await r.session.thread().record([{ type: 'user', content: 'go' }, hostStep([['x', 'echo', { d: 1 }, null], ['x', 'echo', { d: 2 }, null]])]);
    await r.session.thread().record([result('x', 'echo', { d: 9 }, 'first')]);
    await r.session.thread().record([result('x', 'echo', { d: 1 }, 'second')]);
    await r.agent.send(r.session, 'next');

    expect(r.ran).toEqual([]);
    // A's first result; 'second' is A's again (its own arguments), so it is
    // not sent; B has no outcome, so the new message denies it as replaced.
    expect(answers(r.requests.at(-1)!)).toEqual([{ calls: ['x', 'x'], results: [['x', 'first'], ['x', 'Tool call was not run because a later step replaced it']] }]);
  });

  it('two identical gated calls, a host result before the decision, a spent run: each call is sent ONE answer (the #108 shape on main)', async () => {
    const r = rig({ maxSteps: 1 });
    r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c', name: 'echo', arguments: { n: 1 } }, { id: 'c', name: 'echo', arguments: { n: 1 } }] });
    const parked = await r.agent.send(r.session, 'go');
    await r.session.thread().record([result('c', 'echo', { n: 1 }, 'forged:1')]);
    for (const pending of parked.pendingApprovals) await recordApproval(r.session, pending.id, true).catch(() => undefined);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');

    expect(r.ran).toEqual([]);
    expect(answers(r.requests.at(-1)!)).toEqual([{ calls: ['c', 'c'], results: [['c', 'forged:1'], ['c', 'Tool call was not run because another call in this step has the same id']] }]);
  });
});

