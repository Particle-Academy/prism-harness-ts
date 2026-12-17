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

function rig(): { session: Session; agent: AgentRuntime; ran: number[] } {
  const ran: number[] = [];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'guarded', modes: { guarded: { system_prompt: 'Careful.', tools: ['echo'], max_steps: 1, requires_approval: ['echo'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return `ran:${String(args.n)}`; } }),
    client: async (): Promise<LlmResponse> => ({ text: 'done', finishReason: 'stop' }),
  });
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemory() },
    stores: { ephemeral: 'memory', durable: 'durable' },
    runtime: agent,
  });
  return { session: harness.for({ type: 'User', id: 1 }).session('mixed-copy'), agent, ran };
}

const call: JsonObject = { id: 'c1', name: 'echo', arguments: { n: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null };
const request: JsonObject = { approval_id: 'apr_s', tool_call_id: 'c1', arguments_format: ARGUMENTS_AS_SENT };
const parked: JsonObject = { type: 'assistant', content: '', tool_calls: [call], additional_content: {}, tool_approval_requests: [request], harness_tool_names: ['echo'] };

const MIXES: [string, JsonValue[]][] = [
  ['x, copy, null, 1', ['x', { ...call }, null, 1]],
  ['copy, x', [{ ...call }, 'x']],
  ['null, copy (arguments as a JSON string)', [null, { ...call, arguments: '{"n":1}' }]],
];

async function outcomes(session: Session): Promise<string[]> {
  return (await session.thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'tool_result' && Array.isArray(row.tool_results))
    .flatMap((row) => row.tool_results as JsonObject[]).map((entry) => String(entry.result));
}

describe('a host row mixing non-objects with an exact copy of the parked call', () => {
  for (const [label, calls] of MIXES) {
    for (const requests of [true, false]) {
      it(`[${label}]${requests ? ' keeping the approval request' : ''}: record-only decisions and a resume run nothing; the parked step reads replaced`, async () => {
        const r = rig();
        await r.session.thread().record([{ type: 'user', content: 'go' }, parked], 'run_x');
        await r.session.thread().record([{
          type: 'assistant', content: '', tool_calls: calls, additional_content: {},
          tool_approval_requests: requests ? [{ ...request }] : [], harness_tool_names: ['echo'],
        }]);
        // The step the decision was asked for has been replaced: the
        // record-only decision asks for nothing pending.
        await expect(recordApproval(r.session, 'apr_s', true)).rejects.toMatchObject({ code: 'approval_not_pending' });
        await r.agent.send(r.session, '').catch(() => undefined);
        await r.agent.send(r.session, '').catch(() => undefined);

        expect(r.ran).toEqual([]);
        expect(await outcomes(r.session)).toEqual([REPLACED]);
      });
    }
  }
});
