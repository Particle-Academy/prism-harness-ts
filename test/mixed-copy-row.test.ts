import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type JsonValue,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { ARGUMENTS_AS_SENT } from '../src/thread-rows.js';

// A host assistant row whose tool_calls mix non-object entries with an exact
// copy of the parked call: the copy is no call (the reference's
// ProviderItems::withoutCopiedCalls() keeps the non-object entries and drops
// the copy), so the row reads as text, the parked step it follows reads as
// replaced, and nothing runs. Offline; every store is in memory.

const REPLACED = 'Tool call was not run because a later step replaced it';

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

function rig(): { session: Session; agent: AgentRuntime; ran: number[]; queue: LlmResponse[] } {
  const ran: number[] = [];
  const queue: LlmResponse[] = [];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'guarded', modes: { guarded: { system_prompt: 'Careful.', tools: ['echo'], max_steps: 1, requires_approval: ['echo'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return `ran:${String(args.n)}`; } }),
    client: async (): Promise<LlmResponse> => queue.shift() ?? { text: 'done', finishReason: 'stop' },
  });
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemory() },
    stores: { ephemeral: 'memory', durable: 'durable' },
    runtime: agent,
  });
  return { session: harness.for({ type: 'User', id: 1 }).session('mixed-copy'), agent, ran, queue };
}

const call: JsonObject = { id: 'c1', name: 'echo', arguments: { n: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null };
const request: JsonObject = { approval_id: 'apr_s', tool_call_id: 'c1', arguments_format: ARGUMENTS_AS_SENT };
const parked: JsonObject = { type: 'assistant', content: '', tool_calls: [call], additional_content: {}, tool_approval_requests: [request], harness_tool_names: ['echo'] };

const MIXES: [string, JsonValue[]][] = [
  ['x, copy, null, 1', ['x', { ...call }, null, 1]],
  ['copy, x', [{ ...call }, 'x']],
  ['null, copy (arguments as a JSON string)', [null, { ...call, arguments: '{"n":1}' }]],
  ['1, copy, x, null', [1, { ...call }, 'x', null]],
  // A list holding the copy is not a call (no id of its own): an entry.
  ['[copy], copy', [[{ ...call }], { ...call }]],
];

/** The parked step: recorded by the host, or parked by the runtime from a real model tool call. */
async function park(r: ReturnType<typeof rig>, by: 'host' | 'runtime'): Promise<{ call: JsonObject; request: JsonObject }> {
  if (by === 'host') {
    await r.session.thread().record([{ type: 'user', content: 'go' }, parked], 'run_x');
    return { call, request };
  }
  r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'echo', arguments: { n: 1 } }] });
  await r.agent.send(r.session, 'go');
  const step = (await r.session.thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'assistant').at(-1)!;
  return { call: (step.tool_calls as JsonObject[])[0]!, request: (step.tool_approval_requests as JsonObject[])[0]! };
}

/** `calls` with the test's call replaced by the parked step's own call (an exact copy of it). */
function copiesOf(calls: JsonValue[], own: JsonObject): JsonValue[] {
  const swap = (value: JsonValue): JsonValue => {
    if (Array.isArray(value)) return value.map(swap);
    if (value !== null && typeof value === 'object' && value.id === 'c1') {
      return { ...own, ...(typeof value.arguments === 'string' ? { arguments: value.arguments } : {}) };
    }
    return value;
  };
  return calls.map(swap);
}

async function outcomes(session: Session): Promise<string[]> {
  return (await session.thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'tool_result' && Array.isArray(row.tool_results))
    .flatMap((row) => row.tool_results as JsonObject[]).map((entry) => String(entry.result));
}

describe('a host row mixing non-objects with an exact copy of the parked call', () => {
  for (const by of ['host', 'runtime'] as const) for (const [label, calls] of MIXES) {
    for (const requests of [true, false]) {
      it(`parked by the ${by}, [${label}]${requests ? ' keeping the approval request' : ''}: record-only decisions and a resume run nothing; ${by === 'host' ? 'nothing is stored for the call' : 'the parked step reads replaced'}`, async () => {
        const r = rig();
        const own = await park(r, by);
        await r.session.thread().record([{
          type: 'assistant', content: '', tool_calls: copiesOf(calls, own.call), additional_content: {},
          tool_approval_requests: requests ? [{ ...own.request }] : [], harness_tool_names: ['echo'],
        }]);
        // The step the decision was asked for has been replaced: the
        // record-only decision asks for nothing pending.
        await expect(recordApproval(r.session, String(own.request.approval_id), true)).rejects.toMatchObject({ code: 'approval_not_pending' });
        await r.agent.send(r.session, '').catch(() => undefined);
        await r.agent.send(r.session, '').catch(() => undefined);

        expect(r.ran).toEqual([]);
        expect(await outcomes(r.session)).toEqual(by === 'host' ? [] : [REPLACED]);
      });
    }
  }
});
