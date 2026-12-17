import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  recordDecisions,
  type ApprovalDecision,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { pendingApprovalIds } from '../src/thread-rows.js';

// A decision's fields are read ONCE, and only that copy is pending-checked,
// evented and written. A decision whose fields disagree with its own JSON
// form (on approvalId, approved and reason) is refused with
// inconsistent_host_value before anything else: nothing is recorded, no
// handler runs, no event fires. Extra fields of its own are fine. Oracle: the
// stored decisions, the handler calls and the events only. Offline.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

const errCode = (e: unknown): string => String((e as { code?: string }).code ?? (e as Error).name);

async function parked() {
  const ran: string[] = [];
  const events = new HarnessEvents();
  const seen: HarnessEvent[] = [];
  const queue: LlmResponse[] = [{ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'echo', arguments: { n: 1 } }] }];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['echo'], max_steps: 4, requires_approval: ['echo'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: async () => { ran.push('echo'); return 'ok'; } }),
    client: async () => queue.shift() ?? { text: 'Done.', finishReason: 'stop' },
    events,
  });
  const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => new Store('durable') }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('d') as unknown as Session;
  await runtime.send(session(), 'go');
  const [id] = pendingApprovalIds(await session().thread().readerRows());
  // Only what happens after the park is watched.
  events.listen((event) => { seen.push(event); });
  const stored = async (): Promise<unknown[]> => (await session().thread().messages())
    .flatMap(({ message }) => (Array.isArray(message.tool_approval_responses) ? message.tool_approval_responses as JsonObject[] : []))
    .map((response) => response.approved ?? null);
  return { ran, runtime, session, id: id!, stored, seen };
}

describe('a decision is read once and checked against its own JSON form', () => {
  it('fields that deny and a JSON form that approves: refused, nothing recorded, no handler, no event', async () => {
    const r = await parked();
    const decision = { approvalId: r.id, approved: false, toJSON: () => ({ approvalId: r.id, approved: true }) };
    expect(await recordDecisions(r.session(), [decision]).then(() => 'ok', errCode)).toBe('inconsistent_host_value');
    expect(await r.stored()).toEqual([]);
    expect(r.seen).toEqual([]);
    expect(r.ran).toEqual([]);
  });

  it('an accessor that denies on its first read and approves after: refused, nothing recorded, no handler, no event', async () => {
    const r = await parked();
    let reads = 0;
    const decision = { approvalId: r.id } as ApprovalDecision;
    Object.defineProperty(decision, 'approved', { enumerable: true, get: () => reads++ > 0 });
    expect(await recordDecisions(r.session(), [decision]).then(() => 'ok', errCode)).toBe('inconsistent_host_value');
    expect(await r.stored()).toEqual([]);
    expect(r.seen).toEqual([]);
    expect(r.ran).toEqual([]);
  });

  it('a Proxy whose get trap flips: refused, nothing recorded, no handler, no event', async () => {
    const r = await parked();
    let reads = 0;
    const decision = new Proxy({ approvalId: r.id, approved: false }, { get: (t, k) => (k === 'approved' ? reads++ > 0 : (t as Record<string | symbol, unknown>)[k]) });
    expect(await recordDecisions(r.session(), [decision]).then(() => 'ok', errCode)).toBe('inconsistent_host_value');
    expect(await r.stored()).toEqual([]);
    expect(r.seen).toEqual([]);
    expect(r.ran).toEqual([]);
  });

  it('recordApproval with an approved that is not a boolean is refused, with nothing written', async () => {
    const r = await parked();
    await expect(recordApproval(r.session(), r.id, 1 as unknown as boolean)).rejects.toThrow(TypeError);
    await expect(recordApproval(r.session(), r.id, 'false' as unknown as boolean)).rejects.toThrow(TypeError);
    expect(await r.stored()).toEqual([]);
  });

  it('control: an honest decision with extra fields of its own (and a toJSON that agrees) runs the approved call once', async () => {
    const r = await parked();
    const decision = { approvalId: r.id, approved: true, note: 'by the reviewer', toJSON: () => ({ approvalId: r.id, approved: true, note: 'by the reviewer', extra: 1 }) };
    await recordDecisions(r.session(), [decision]);
    expect(await r.stored()).toEqual([true]);
    await r.runtime.send(r.session(), '');
    expect(r.ran).toEqual(['echo']);
  });
});
