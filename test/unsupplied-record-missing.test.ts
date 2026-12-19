import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type Durability,
  type JsonObject,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { pendingApprovalIds } from '../src/thread-rows.js';

// A parked step with NO record of its unsupplied calls: what was offered at
// the park is read only from the step itself, never from the runtime that
// resumes it. A harness row with its recorded offer (harness_tool_names)
// resumes within those names; with no recorded offer (a host's step, or a
// harness row that lost both), an approved call is refused with
// offer_probe_required and never runs. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

const errCode = (e: unknown): string => String((e as { code?: string }).code ?? (e as Error).message);

function rig() {
  const ran: string[] = [];
  const tools = new ToolRegistry()
    .register({ name: 'echo', handle: async () => { ran.push('echo'); return 'e'; } })
    .register({ name: 'X', handle: async () => { ran.push('X'); return 'x'; } });
  const client = () => { let n = 0; return async (): Promise<LlmResponse> => (n++ === 0 ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'cx', name: 'X', arguments: { a: 1 } }] } : { text: 'Done.', finishReason: 'stop' }); };
  const modes = (names: string[]) => new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: names, max_steps: 6, requires_approval: ['echo', 'X'] } } });
  // R1 does not offer X; R2 (same registry) does. No runtime is registered.
  const R1 = new AgentRuntime({ modes: modes(['echo']), tools, client: client() });
  const R2 = new AgentRuntime({ modes: modes(['echo', 'X']), tools, client: client() });
  const durable = new Store('durable');
  const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('m') as unknown as Session;
  const parks = (m: JsonObject): boolean => m.type === 'assistant' && Array.isArray(m.tool_approval_requests) && m.tool_approval_requests.length > 0;
  /** The host edits its own store: the stored park row. */
  const editPark = async (edit: (row: JsonObject) => void): Promise<void> => {
    const key = `${session().key()}:thread`;
    const payload = (await durable.get(key))!;
    const park = (payload.messages as JsonObject[]).find((entry) => parks(entry.message as JsonObject))!;
    edit(park.message as JsonObject);
    await durable.put(key, payload);
  };
  return { ran, R1, R2, session, editPark };
}

async function approveAll(session: () => Session): Promise<void> {
  for (const id of pendingApprovalIds(await session().thread().readerRows())) await recordApproval(session(), id, true);
}

describe('a parked step with no record of its unsupplied calls', () => {
  it('(a) a harness row whose record AND recorded offer are gone: the resume is refused, offer_probe_required, and X never runs', async () => {
    const r = rig();
    // Parked where X is offered; then the row as an older build left it.
    await r.R2.send(r.session(), 'go');
    await r.editPark((row) => { delete row.harness_unsupplied; delete row.harness_tool_names; delete row.harness_park_mark; });
    await approveAll(r.session);
    await expect(r.R2.send(r.session(), '')).rejects.toMatchObject({
      code: 'offer_probe_required',
      message: 'This run may not resume (offer_probe_required): the step it resumes has no offer record the harness can verify, so none of its calls may run.',
    });
    expect(r.ran).toEqual([]);
  });

  it('(c) a host-written park whose record is gone: the resume is refused, offer_probe_required, and X never runs', async () => {
    const r = rig();
    const s = r.session();
    s.servedBy(r.R1);
    await s.thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [{ id: 'hx', name: 'X', arguments: { a: 1 } }], tool_approval_requests: [{ approval_id: 'apr_hx', tool_call_id: 'hx' }] }]);
    await r.editPark((row) => { delete row.harness_unsupplied; });
    await approveAll(r.session);
    expect(await r.R2.send(r.session(), '').then(() => 'ok', errCode)).toBe('offer_probe_required');
    expect(r.ran).toEqual([]);
  });

  it('control: a harness row with its recorded offer but no record resumes within its recorded names only', async () => {
    const r = rig();
    await r.R2.send(r.session(), 'go');
    // An older build's row: the parking runtime's recorded offer (echo), no record.
    await r.editPark((row) => { delete row.harness_unsupplied; delete row.harness_park_mark; row.harness_tool_names = ['echo']; });
    await approveAll(r.session);
    // R2 offers X, but the recorded offer (echo) does not: X never runs.
    expect(await r.R2.send(r.session(), '').then(() => 'ok', errCode)).toBe('ok');
    expect(r.ran).toEqual([]);
  });

  it('control: a harness row with its recorded offer naming X, and no record, runs the approved call once', async () => {
    const r = rig();
    await r.R2.send(r.session(), 'go');
    await r.editPark((row) => { delete row.harness_unsupplied; delete row.harness_park_mark; });
    await approveAll(r.session);
    expect(await r.R2.send(r.session(), '').then(() => 'ok', errCode)).toBe('ok');
    expect(r.ran).toEqual(['X']);
  });

  it('a denial needs no offer: with no record and no recorded offer, a denied call is answered and the session goes on', async () => {
    const r = rig();
    await r.R2.send(r.session(), 'go');
    await r.editPark((row) => { delete row.harness_unsupplied; delete row.harness_tool_names; delete row.harness_park_mark; });
    for (const id of pendingApprovalIds(await r.session().thread().readerRows())) await recordApproval(r.session(), id, false);
    expect(await r.R2.send(r.session(), '').then(() => 'ok', errCode)).toBe('ok');
    expect(r.ran).toEqual([]);
  });
});
