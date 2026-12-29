import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmResponse,
} from '../src/index.js';

// A step as 0.11.4 stored it, answered by a person, whose session state has
// expired: there is no run slot and no run record. The person's yes still
// counts, once, unless a Stop, a stored start or a later no ends it. Offline;
// the stores are in memory.

const ASKED = 'aaaaaaaa-0000-4000-8000-000000000000';
const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Durable extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

async function answered(started = false) {
  const ran: number[] = [];
  let requests = 0;
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'guarded', modes: { guarded: { system_prompt: 'Careful.', tools: ['echo'], max_steps: 4, requires_approval: ['echo'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return `ran:${String(args.n)}`; } }),
    client: async (): Promise<LlmResponse> => { requests += 1; return { text: 'done', finishReason: 'stop' }; },
  });
  const ephemeral = new MemorySessionStore(), durable = new Durable();
  const session = new PrismHarness({ drivers: { m: () => ephemeral, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' }, runtime: agent }).for({ type: 'User', id: 1 }).session('upgrade');
  const rows: [JsonObject, string | null][] = [
    [{ type: 'user', content: 'Echo one.', additional_content: [], additional_attributes: [] }, ASKED],
    [{
      type: 'assistant', content: '',
      tool_calls: [{ id: 'c1', name: 'echo', arguments: { n: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null }],
      additional_content: {},
      tool_approval_requests: [{ approval_id: 'apr_1', tool_call_id: 'c1', arguments_format: 1 }],
      harness_tool_names: ['echo'],
    }, ASKED],
    [{ type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'apr_1', approved: true, reason: null }] }, null],
    ...(started ? [[{ type: 'tool_result', tool_results: [], tool_approval_responses: [], harness_started: { tool_call_id: 'c1', tool_name: 'echo', approval_id: 'apr_1' }, harness_answers_step: { position: 2 } }, ASKED] as [JsonObject, string | null]] : []),
  ];
  await session.thread().messages();
  const { key } = session.thread() as unknown as { key: string };
  const payload = (await durable.get(key)) ?? {};
  await durable.put(key, { ...payload, messages: rows.map(([message, runId], at) => ({ position: at + 1, message, run_id: runId, recorded_at: '2026-12-20T10:00:00.000Z', harness: true })) });
  const turn = async (prompt: string): Promise<string | null> => agent.send(session, prompt).then(() => null, (error: unknown) => (error instanceof HarnessError ? error.code : String(error)));

  return { session, ephemeral, durable, ran, turn, requests: () => requests };
}

describe('a step 0.11.4 stored, answered, with its run slot and run record gone', () => {
  it('nobody stopped it: the call runs once, and a second resume runs nothing', async () => {
    const r = await answered();
    expect(await r.turn('')).toBeNull();
    expect(r.ran).toEqual([1]);
    expect(await r.turn('')).toBeNull();
    expect(r.ran).toEqual([1]);
  });

  it.each([['an empty resume first', ['', 'Something else', '']], ['a new message first', ['Something else', '']]])('a person stopped it and more runs were cancelled after it than the session remembers: the call never runs, %s', async (_what, prompts) => {
    const r = await answered();
    expect(await r.session.cancel(ASKED)).toBe('ok');
    // Later runs, each cancelled while it starts.
    for (let n = 1; n <= 25; n += 1) {
      const id = `bbbbbbbb-0000-4000-8000-${String(n).padStart(12, '0')}`;
      await r.ephemeral.put(`${r.session.key()}:ephemeral`, { run: { id, status: 'running', provisional: id, prior: null, root_run_id: null } });
      expect(await r.session.cancel(id)).toBe('ok');
    }
    await r.ephemeral.forget(`${r.session.key()}:ephemeral`);
    const record = (await r.durable.get(`${r.session.key()}:cancel`))!;
    expect(Object.keys(record.runs as JsonObject)).toHaveLength(21);
    expect(Object.keys(record.runs as JsonObject)).toContain(ASKED);
    expect(await r.session.approvalStatus('apr_1')).toBe('cancelled');

    for (const prompt of prompts) await r.turn(prompt);
    expect(r.ran).toEqual([]);
    expect(await r.session.approvalStatus('apr_1')).toBe('cancelled');
  });

  it('its start is stored: the call may have run, and never runs again', async () => {
    const r = await answered(true);
    for (const prompt of ['', '', 'Something else']) await r.turn(prompt);
    expect(r.ran).toEqual([]);
  });

  it('the person said no after the yes: the call never runs', async () => {
    const r = await answered();
    await recordApproval(r.session, 'apr_1', false, 'not that one');
    for (const prompt of ['', '', 'Something else']) await r.turn(prompt);
    expect(r.ran).toEqual([]);
    expect(await r.session.approvalStatus('apr_1')).toBe('denied');
  });
});
