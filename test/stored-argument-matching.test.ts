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
import { ARGUMENTS_AS_SENT, toolResultEntry, toolResultRow } from '../src/thread-rows.js';

// G-397: a result is matched to its call by id and by the call's arguments in
// the form the harness uses them (parsed), whatever form they are stored in:
// a JSON string, as the PHP reference stores them, or an object. A result in
// the newest step's segment that matches one of its calls answers that call,
// never an earlier call that reuses the id and arguments. So an approved call
// runs once, however many resumes follow. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

const tools = (ran: number[]): ToolRegistry => new ToolRegistry()
  .register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return `ran:${String(args.n)}`; } })
  .register({ name: 'free', handle: () => 'free' });

function mode(maxSteps: number): ModeRegistry {
  return new ModeRegistry({ default: 'guarded', modes: { guarded: { system_prompt: 'Careful.', tools: ['echo', 'free'], max_steps: maxSteps, requires_approval: ['echo'] } } });
}

function session(): Session {
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemory() },
    stores: { ephemeral: 'memory', durable: 'durable' },
  });
  return harness.for({ type: 'User', id: 1 }).session('stored-arguments');
}

const step = (id: string, args: JsonValue, approval: string): JsonObject => ({
  type: 'assistant',
  content: '',
  tool_calls: [{ id, name: 'echo', arguments: args, result_id: null, reasoning_id: null, reasoning_summary: null }],
  additional_content: {},
  tool_approval_requests: [{ approval_id: approval, tool_call_id: id, arguments_format: ARGUMENTS_AS_SENT }],
  harness_tool_names: ['echo', 'free'],
});

/**
 * An earlier answered step with `earlier` arguments (or none), then a parked
 * step whose one call has `parked` arguments.
 *
 * main (0.12), round 18: when an earlier step is there, the parked step is
 * stored as the RUNTIME writes its own (`harness: true` on the entry, the one
 * trust signal). A HOST step that repeats an earlier step's call exactly (the
 * same id, tool and arguments) is a copy of it and no call (G-418, r18-READY
 * section 1 (a)); that shape is pinned on its own below. A step the runtime
 * wrote is never changed, so these shapes still ask what they asked on the
 * release line: a stored result with the same id and arguments, in an EARLIER
 * segment, never answers the parked call.
 */
async function thread(s: Session, earlier: JsonValue | null, parked: JsonValue): Promise<void> {
  const rows: [JsonObject, boolean][] = [];
  if (earlier !== null) {
    rows.push(
      [{ type: 'user', content: 'one' }, false],
      [step('c1', earlier, 'apr_e'), false],
      [toolResultRow([toolResultEntry({ id: 'c1', name: 'echo', arguments: { n: 1 } }, 'ran:old')], [{ approval_id: 'apr_e', approved: true, reason: null }]), false],
      [{ type: 'assistant', content: 'ok', tool_calls: [], tool_approval_requests: [] }, false],
    );
  }
  rows.push([{ type: 'user', content: 'two' }, false], [step('c1', parked, 'apr_s'), earlier !== null]);
  if (earlier === null) {
    await s.thread().record(rows.map(([row]) => row), 'run_x');
    return;
  }
  // Through record() for the binding the runtime writes on its own request,
  // then the parked step's entry marked as the runtime's.
  await s.thread().record(rows.map(([row]) => row), 'run_x');
  const thread = s.thread() as unknown as { store: MemorySessionStore; key: string };
  const payload = (await thread.store.get(thread.key)) as unknown as { messages: JsonObject[] };
  await thread.store.put(thread.key, { ...payload, messages: payload.messages.map((entry, index) => (rows[index]![1] ? { ...entry, harness: true } : entry)) } as never);
}

async function outcomesAfterPark(s: Session): Promise<string[]> {
  const rows = (await s.thread().messages()).map((entry) => entry.message);
  let parked = rows.length - 1;
  while (parked >= 0 && !(rows[parked]!.type === 'assistant' && Array.isArray(rows[parked]!.tool_calls) && (rows[parked]!.tool_calls as JsonValue[]).length > 0)) parked -= 1;
  return [...new Set(rows.slice(parked + 1).filter((row) => row.type === 'tool_result')
    .flatMap((row) => row.tool_results as JsonObject[]).map((entry) => String(entry.result)))];
}

const SHAPES: [string, JsonValue | null, JsonValue][] = [
  ['arguments stored as a JSON string, an earlier step reusing the id with the same arguments', { n: 1 }, '{"n":1}'],
  ['arguments stored as a JSON string on both steps', '{"n":1}', '{"n":1}'],
  ['arguments stored as objects, an earlier step reusing the id with the same arguments', { n: 1 }, { n: 1 }],
  ['arguments stored as a JSON string, no earlier step', null, '{"n":1}'],
];

describe('G-397: an approved call runs once, whatever form its arguments are stored in', () => {
  for (const [label, earlier, parked] of SHAPES) {
    it(`${label}; the run's steps are spent, so no resume calls the model`, async () => {
      const s = session();
      const ran: number[] = [];
      let model = 0;
      const agent = new AgentRuntime({ modes: mode(1), tools: tools(ran), client: async (): Promise<LlmResponse> => { model += 1; return { text: 'done', finishReason: 'stop' }; } });
      await thread(s, earlier, parked);
      await recordApproval(s, 'apr_s', true);
      for (let i = 0; i < 3; i += 1) await agent.send(s, '');

      expect(model).toBe(0);
      expect(ran).toEqual([1]);
      expect(await outcomesAfterPark(s)).toEqual(['ran:1']);
    });

    it(`${label}; the provider fails after each resolution`, async () => {
      const s = session();
      const ran: number[] = [];
      const agent = new AgentRuntime({ modes: mode(6), tools: tools(ran), client: async (): Promise<LlmResponse> => { throw new Error('The provider is down (scripted).'); } });
      await thread(s, earlier, parked);
      await recordApproval(s, 'apr_s', true);
      for (let i = 0; i < 3; i += 1) await expect(agent.send(s, '')).rejects.toThrow('scripted');

      expect(ran).toEqual([1]);
      expect(await outcomesAfterPark(s)).toEqual(['ran:1']);
    });

    it(`${label}; the model answers after the resolution: one run, one outcome`, async () => {
      const s = session();
      const ran: number[] = [];
      const agent = new AgentRuntime({ modes: mode(6), tools: tools(ran), client: async (): Promise<LlmResponse> => ({ text: 'done', finishReason: 'stop' }) });
      await thread(s, earlier, parked);
      await recordApproval(s, 'apr_s', true);
      for (let i = 0; i < 3; i += 1) await agent.send(s, '');

      expect(ran).toEqual([1]);
      expect(await outcomesAfterPark(s)).toEqual(['ran:1']);
    });
  }
});

describe('G-418 (round 18): a HOST step repeating an earlier host step\'s call exactly is a copy, and no call', () => {
  for (const [label, earlier, parked] of SHAPES.filter(([, earlier]) => earlier !== null)) {
    it(`${label}, both steps recorded by a host: the copy's request is gone, so the approval is refused and nothing runs`, async () => {
      const s = session();
      const ran: number[] = [];
      let model = 0;
      const agent = new AgentRuntime({ modes: mode(6), tools: tools(ran), client: async (): Promise<LlmResponse> => { model += 1; return { text: 'done', finishReason: 'stop' }; } });
      await s.thread().record([
        { type: 'user', content: 'one' },
        step('c1', earlier, 'apr_e'),
        toolResultRow([toolResultEntry({ id: 'c1', name: 'echo', arguments: { n: 1 } }, 'ran:old')], [{ approval_id: 'apr_e', approved: true, reason: null }]),
        { type: 'assistant', content: 'ok', tool_calls: [], tool_approval_requests: [] },
        { type: 'user', content: 'two' },
        step('c1', parked, 'apr_s'),
      ], 'run_x');

      expect((await s.thread().readerRows()).at(-1)!.tool_calls).toEqual([]);
      await expect(recordApproval(s, 'apr_s', true)).rejects.toThrow();
      for (let i = 0; i < 2; i += 1) await agent.send(s, '');
      expect(ran).toEqual([]);
      expect(model).toBeGreaterThan(0);
    });
  }
});
