import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { requestView } from '../src/thread-rows.js';

// G-387 round 18 (the upgrade check): the rows the PUBLISHED 0.11.3 wrote
// for an approved call that started and then crashed, byte for byte as its
// Thread stored them (v0.11.3 src/thread.ts #entries(): position, message,
// run_id, recorded_at, and `harness: true` on every row its runtime recorded
// through HARNESS_RECORDING; src/thread-rows.ts startedRow(): an empty result
// row with harness_started and harness_answers_step). 0.11.3 is the only
// published line that wrote started rows. After the upgrade a resume must
// read the started row (the entry's harness flag IS main's one trust signal),
// so the call never runs again: it is replayed as interrupted, its one
// outcome. Offline; the store is in memory.

const INTERRUPTED = 'Tool call was interrupted, it may have run';

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Durable extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

/** The 0.11.3 thread: the turn, the parked step, the person's approval, the started row, then the crash (no result). */
function entries0113(started: boolean): JsonObject[] {
  const at = '2026-12-01T10:00:00.000Z';
  const rows: [JsonObject, string | null][] = [
    [{ type: 'user', content: 'Echo one.', additional_content: [], additional_attributes: [] }, 'run_1'],
    [{
      type: 'assistant', content: '',
      tool_calls: [{ id: 'c1', name: 'echo', arguments: { n: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null }],
      additional_content: {},
      tool_approval_requests: [{ approval_id: 'apr_1', tool_call_id: 'c1', arguments_format: 1 }],
      harness_tool_names: ['echo'],
    }, 'run_1'],
    // recordApproval() in 0.11.3: the decision row, through HARNESS_RECORDING.
    [{ type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'apr_1', approved: true, reason: null }] }, null],
  ];
  if (started) {
    rows.push([{ type: 'tool_result', tool_results: [], tool_approval_responses: [], harness_started: { tool_call_id: 'c1', tool_name: 'echo', approval_id: 'apr_1' }, harness_answers_step: { position: 2 } }, 'run_2']);
  }
  return rows.map(([message, runId], index) => ({ position: index + 1, message, run_id: runId, recorded_at: at, harness: true }));
}

async function upgraded(started: boolean, slot = true): Promise<{ session: Session; ran: number[]; requests: LlmRequest[]; agent: AgentRuntime }> {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  const session = harness.for({ type: 'User', id: 1 }).session('upgrade');
  await session.thread().messages();
  // 0.11.3 kept no run record; its run slot still holds the run that parked
  // (a resume continues it). With neither, the parked approval cannot be
  // accounted for and is refused.
  if (slot) await session.beginRun(started ? 'run_2' : 'run_1', 'guarded', 'synthetic', 'offline');
  const thread = session.thread() as unknown as { store: MemorySessionStore; key: string };
  const payload = ((await thread.store.get(thread.key)) ?? {}) as JsonObject;
  await thread.store.put(thread.key, { ...payload, messages: entries0113(started) } as never);
  const ran: number[] = [];
  const requests: LlmRequest[] = [];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'guarded', modes: { guarded: { system_prompt: 'Careful.', tools: ['echo'], max_steps: 4, requires_approval: ['echo'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return `ran:${String(args.n)}`; } }),
    client: async (request: LlmRequest): Promise<LlmResponse> => { requests.push(request); return { text: 'done', finishReason: 'stop' }; },
  });
  return { session, ran, requests, agent };
}

describe('upgrade from 0.11.3: a call that started and then crashed never runs again', () => {
  it('the resume reads the 0.11.3 started row: nothing runs, the call is replayed as interrupted, and a second resume changes nothing', async () => {
    const { session, ran, requests, agent } = await upgraded(true);
    await agent.send(session, '');
    await agent.send(session, '');

    expect(ran).toEqual([]);
    const sent = requests.at(-1)!.messages as JsonObject[];
    const step = sent.findIndex((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && row.tool_calls.length > 0);
    expect((sent[step + 1]!.tool_results as JsonObject[]).map((entry) => entry.result)).toEqual([INTERRUPTED]);
    // Nothing stored as the call's result: interrupted is replay-only.
    const stored = (await session.thread().messages()).map((entry) => entry.message);
    expect(stored.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === 'c1')).toEqual([]);
    expect(requestView(await session.thread().readerRows()).filter((row) => row.type === 'tool_result').flatMap((row) => (row.tool_results as JsonObject[]).map((entry) => entry.result))).toEqual([INTERRUPTED]);
  });

  it('control: the same 0.11.3 thread WITHOUT the started row (approved, never started) runs the call once on resume', async () => {
    const { session, ran, agent } = await upgraded(false);
    await agent.send(session, '');
    await agent.send(session, '');

    expect(ran).toEqual([1]);
  });

  it('the same thread with its run slot gone too: the approval cannot be accounted for, and the call never runs', async () => {
    const { session, ran, agent } = await upgraded(false, false);
    await agent.send(session, '');

    expect(ran).toEqual([]);
    const results = (await session.thread().messages()).flatMap((entry) => (entry.message.type === 'tool_result' ? entry.message.tool_results as JsonObject[] : []));
    expect(results.map((entry) => entry.result)).toEqual(['Not run: the run this call was approved in cannot be accounted for.']);
  });
});

// A21 (Lane C): a line BEFORE 0.11.3 wrote no started row at all and no entry
// flag. An ungated call of a step that also parked a gated call, with no
// result (it may have run before a crash), is answered INTERRUPTED at resume
// ("it may have run"), never "not run": a "not run" would stand (the first
// result stands) and invite the model to call a side-effecting tool again.
describe('A21: an ungated call with no started row and no result, from a line before 0.11.3', () => {
  it('is answered interrupted at resume, never run, never "not run"', async () => {
    const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
    const session = harness.for({ type: 'User', id: 1 }).session('upgrade-a21');
    await session.thread().messages();
    const thread = session.thread() as unknown as { store: MemorySessionStore; key: string };
    const at = '2026-11-01T10:00:00.000Z';
    const rows: [JsonObject, string | null][] = [
      [{ type: 'user', content: 'Do both.', additional_content: [], additional_attributes: [] }, 'run_1'],
      [{
        type: 'assistant', content: '',
        tool_calls: [
          { id: 'c1', name: 'echo', arguments: { n: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null },
          { id: 'u1', name: 'free', arguments: { n: 9 }, result_id: null, reasoning_id: null, reasoning_summary: null },
        ],
        additional_content: {},
        tool_approval_requests: [{ approval_id: 'apr_1', tool_call_id: 'c1', arguments_format: 1 }],
        // The record of the calls not offered at the park (none): without
        // one, an approved call on this step refuses (G-493).
        harness_unsupplied: [],
      }, 'run_1'],
      [{ type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'apr_1', approved: true, reason: null }] }, null],
    ];
    const payload = ((await thread.store.get(thread.key)) ?? {}) as JsonObject;
    await thread.store.put(thread.key, { ...payload, messages: rows.map(([message, runId], index) => ({ position: index + 1, message, run_id: runId, recorded_at: at })) } as never);
    const ran: string[] = [];
    const agent = new AgentRuntime({
      modes: new ModeRegistry({ default: 'guarded', modes: { guarded: { system_prompt: 'Careful.', tools: ['echo', 'free'], max_steps: 4, requires_approval: ['echo'] } } }),
      tools: new ToolRegistry()
        .register({ name: 'echo', handle: (args: JsonObject) => { ran.push(`echo:${String(args.n)}`); return 'ran'; } })
        .register({ name: 'free', handle: (args: JsonObject) => { ran.push(`free:${String(args.n)}`); return 'free'; } }),
      client: async (): Promise<LlmResponse> => ({ text: 'done', finishReason: 'stop' }),
    });
    await agent.send(session, '');
    await agent.send(session, '');

    expect(ran.filter((entry) => entry.startsWith('free'))).toEqual([]);
    const outcomes = (await session.thread().messages()).map((entry) => entry.message)
      .flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_call_id === 'u1').map((entry) => entry.result);
    expect(outcomes).toEqual([INTERRUPTED]);
  });
});
