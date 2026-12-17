import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  recordDecisions,
  type ApprovalDecision,
  type Durability,
  type JsonObject,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { pendingApprovalIds } from '../src/thread-rows.js';

// A decision is read ONCE, as plain data, before the pending check, the
// actionability check, the events and the write: every one of them sees the
// same value, and the value stored is the value checked. A decision whose
// in-memory form and JSON form differ (a toJSON()), or whose fields change
// between reads (an accessor), never splits what was checked from what was
// written. Oracle: the stored decision and the tool's handler calls only.
// Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

async function parked() {
  const ran: string[] = [];
  const queue: LlmResponse[] = [{ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'echo', arguments: { n: 1 } }] }];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['echo'], max_steps: 4, requires_approval: ['echo'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: async () => { ran.push('echo'); return 'ok'; } }),
    client: async () => queue.shift() ?? { text: 'Done.', finishReason: 'stop' },
  });
  const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => new Store('durable') }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('d') as unknown as Session;
  await runtime.send(session(), 'go');
  const [id] = pendingApprovalIds(await session().thread().readerRows());
  const stored = async (): Promise<JsonValueList> => (await session().thread().messages())
    .flatMap(({ message }) => (Array.isArray(message.tool_approval_responses) ? message.tool_approval_responses as JsonObject[] : []))
    .map((response) => response.approved ?? null);
  return { ran, runtime, session, id: id!, stored };
}
type JsonValueList = unknown[];

describe('a decision is copied once, as plain data', () => {
  it('a field that is an accessor (deny on the check, approve on the write) is refused, with nothing written', async () => {
    const r = await parked();
    let reads = 0;
    const decision = { approvalId: r.id } as ApprovalDecision;
    Object.defineProperty(decision, 'approved', { enumerable: true, get: () => (reads++ === 0 ? false : 1) });
    await expect(recordDecisions(r.session(), [decision])).rejects.toThrow(TypeError);
    expect(await r.stored()).toEqual([]);
    await r.runtime.send(r.session(), '');
    expect(r.ran).toEqual([]);
  });

  it('recordApproval with an approved that is not a boolean is refused, with nothing written', async () => {
    const r = await parked();
    await expect(recordApproval(r.session(), r.id, 1 as unknown as boolean)).rejects.toThrow(TypeError);
    await expect(recordApproval(r.session(), r.id, 'false' as unknown as boolean)).rejects.toThrow(TypeError);
    expect(await r.stored()).toEqual([]);
  });

  it('a decision whose properties deny and whose toJSON approves is stored as the denial it was checked as', async () => {
    const r = await parked();
    const decision = { approvalId: r.id, approved: false, toJSON: () => ({ approvalId: r.id, approved: true }) };
    await recordDecisions(r.session(), [decision]);
    expect(await r.stored()).toEqual([false]);
    await r.runtime.send(r.session(), '');
    expect(r.ran).toEqual([]);
  });

  it('a Proxy decision whose get trap flips is read once, from its own data', async () => {
    const r = await parked();
    let reads = 0;
    const decision = new Proxy({ approvalId: r.id, approved: false }, { get: (t, k) => (k === 'approved' ? reads++ > 0 : (t as Record<string | symbol, unknown>)[k]) });
    await recordDecisions(r.session(), [decision]).catch(() => undefined);
    const stored = await r.stored();
    await r.runtime.send(r.session(), '');
    // Whatever was stored is what ran: never a denial stored beside a run.
    expect(stored.every((value) => typeof value === 'boolean')).toBe(true);
    expect(r.ran.length).toBe(stored.includes(true) ? 1 : 0);
  });

  it('a plain decision still runs the approved call once', async () => {
    const r = await parked();
    await recordDecisions(r.session(), [{ approvalId: r.id, approved: true }]);
    await r.runtime.send(r.session(), '');
    expect(r.ran).toEqual(['echo']);
  });
});
