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

// A run's own marks in its durable run record (`resolves` / `resolved_by`,
// `park_mark` / `park_offer`, `ended: 'failed'`) are written only while the
// run still holds its run lease. A worker whose lease another worker took
// writes none of them: it neither takes up the approvals the new owner is
// to resolve, nor marks its run failed over that owner's work.
// Offline; every store is in memory; the clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const TTL = 5;
type Hook = (() => Promise<void>) | null;

/** Runs `onRecordWrite` once, before the next write of `:run-trees` whose payload `matches`. */
class Store extends MemorySessionStore {
  onRecordWrite: Hook = null;
  matches: (text: string) => boolean = () => false;
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  async #fire(key: string, payload: JsonObject): Promise<void> {
    const hook = this.onRecordWrite;
    if (hook === null || !key.endsWith(':run-trees') || !this.matches(JSON.stringify(payload))) return;
    this.onRecordWrite = null;
    await hook();
  }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    await this.#fire(key, payload);
    return super.put(key, payload, ttl);
  }
  override async putIfLease(...args: Parameters<MemorySessionStore['putIfLease']>): Promise<boolean> {
    await this.#fire(args[0], args[1]);
    return super.putIfLease(...args);
  }
}

function rig(failFirstRequest = false, conditioned = true) {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  // A durable store with no putIfLease: a run's own write is made while its
  // lease is held under the lease's lock, instead of in one store call.
  if (!conditioned) Object.defineProperty(durable, 'putIfLease', { value: undefined });
  const handlers = { alpha: 0, bravo: 0 };
  const state = { requests: 0, beforeRequest: null as Hook };
  const runtime = new AgentRuntime({
    clock: () => clock.now,
    config: { lock_ttl: TTL, lock_wait: 0 },
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['alpha', 'bravo'], max_steps: 6, requires_approval: ['alpha', 'bravo'] } } }),
    tools: new ToolRegistry()
      .register({ name: 'alpha', handle: () => { handlers.alpha += 1; return 'ran:alpha'; } })
      .register({ name: 'bravo', handle: () => { handlers.bravo += 1; return 'ran:bravo'; } }),
    client: async (): Promise<LlmResponse> => {
      state.requests += 1;
      const hook = state.beforeRequest;
      state.beforeRequest = null;
      if (hook !== null) await hook();
      if (failFirstRequest && state.requests === 1) throw new Error('provider unavailable');
      if (state.requests === 1) return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c-a', name: 'alpha', arguments: {} }, { id: 'c-b', name: 'bravo', arguments: {} }] };
      return { text: 'done', finishReason: 'stop' };
    },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('records');
  const records = async (): Promise<Record<string, JsonObject>> => (((await durable.get(`${session().key()}:run-trees`))?.runs ?? {}) as Record<string, JsonObject>);
  /** Another worker takes the session's lease: the stale run's entry has lapsed, and it begins its own run. */
  const takeOver = async (): Promise<() => Promise<void>> => {
    clock.now += 60;
    const other = session();
    const token = await other.takeRunLease('run_other', TTL, clock.now, false);
    return async () => { await other.releaseRunLease('run_other', token); };
  };
  const approveAll = async (): Promise<void> => {
    const rows = (await session().thread().messages()).map((entry) => entry.message);
    const parked = [...rows].reverse().find((row) => Array.isArray(row.tool_approval_requests) && row.tool_approval_requests.length > 0);
    for (const request of (parked?.tool_approval_requests ?? []) as { approval_id: string }[]) await recordApproval(session(), request.approval_id, true);
  };
  const send = async (prompt: string): Promise<unknown> => {
    try { await runtime.send(session(), prompt); return null; } catch (error) { return error; }
  };

  return { clock, durable, handlers, state, session, records, takeOver, approveAll, send };
}

/** The records naming `resolves` or `resolved_by`. */
function resolving(records: Record<string, JsonObject>): string[] {
  return Object.entries(records).flatMap(([id, entry]) => [
    ...(typeof entry.resolves === 'string' ? [`${id} resolves ${entry.resolves}`] : []),
    ...(typeof entry.resolved_by === 'string' ? [`${id} resolved_by ${entry.resolved_by}`] : []),
  ]);
}

describe('a run record write as the run\'s own is fenced by its lease', () => {
  it('records who resolves the approvals when the run still holds its lease (control)', async () => {
    const r = rig();
    expect(await r.send('go')).toBeNull();
    const asked = (await r.session().run())!.id;
    await r.approveAll();
    expect(await r.send('')).toBeNull();

    expect(r.handlers).toEqual({ alpha: 1, bravo: 1 });
    const resolver = (await r.session().run())!.id;
    expect(resolver).not.toBe(asked);
    expect(resolving(await r.records()).sort()).toEqual([`${asked} resolved_by ${resolver}`, `${resolver} resolves ${asked}`].sort());
  });

  it('writes nothing of the approvals it was to resolve once another worker took the lease, and the new owner still resolves them', async () => {
    const r = rig();
    expect(await r.send('go')).toBeNull();
    await r.approveAll();
    let release: (() => Promise<void>) | null = null;
    r.durable.matches = (text) => text.includes('"resolves"') || text.includes('"resolved_by"');
    r.durable.onRecordWrite = async () => { release = await r.takeOver(); };

    expect(await r.send('')).toMatchObject({ code: 'session_lock_lost' });
    expect(release).not.toBeNull();
    expect(r.handlers).toEqual({ alpha: 0, bravo: 0 });
    expect(resolving(await r.records())).toEqual([]);

    // The worker that took the session over finishes its turn; resuming the
    // parked approvals is still possible, and they run once.
    await release!();
    r.clock.now += 60;
    expect(await r.send('')).toBeNull();
    expect(r.handlers).toEqual({ alpha: 1, bravo: 1 });
  });

  it('marks no asking run resolved_by a worker that lost the lease between its two resolving writes, and the new owner still resolves them', async () => {
    const r = rig();
    expect(await r.send('go')).toBeNull();
    const asked = (await r.session().run())!.id;
    await r.approveAll();
    let release: (() => Promise<void>) | null = null;
    // Only the second write: the `resolves` mark has already landed.
    r.durable.matches = (text) => text.includes('"resolved_by"');
    r.durable.onRecordWrite = async () => { release = await r.takeOver(); };

    expect(await r.send('')).toMatchObject({ code: 'session_lock_lost' });
    expect(release).not.toBeNull();
    expect(r.handlers).toEqual({ alpha: 0, bravo: 0 });
    const marked = Object.entries(await r.records()).filter(([, entry]) => Object.hasOwn(entry, 'resolved_by'));
    expect(marked).toEqual([]);
    expect(Object.hasOwn((await r.records())[asked] ?? {}, 'resolved_by')).toBe(false);

    await release!();
    r.clock.now += 60;
    expect(await r.send('')).toBeNull();
    expect(r.handlers).toEqual({ alpha: 1, bravo: 1 });
  });

  it('writes no park mark once another worker took the lease', async () => {
    const r = rig();
    r.durable.matches = (text) => text.includes('"park_mark"');
    r.durable.onRecordWrite = async () => { await r.takeOver(); };

    expect(await r.send('go')).toMatchObject({ code: 'session_lock_lost' });
    const marked = Object.values(await r.records()).filter((entry) => Object.hasOwn(entry, 'park_mark'));
    expect(marked).toEqual([]);
  });

  it('marks its run failed when it still holds its lease (control)', async () => {
    const r = rig(true);
    expect(await r.send('go')).toMatchObject({ message: 'provider unavailable' });
    const run = (await r.session().run())!;
    expect(run.status).toBe('failed');
    expect((await r.records())[run.id]?.ended).toBe('failed');
  });

  it('marks no run failed once another worker took the lease', async () => {
    const r = rig(true);
    r.state.beforeRequest = async () => { await r.takeOver(); };
    await r.send('go');

    const ended = Object.entries(await r.records()).filter(([, entry]) => entry.ended === 'failed').map(([id]) => id);
    expect(ended).toEqual([]);
  });
});

describe('with a durable store that has no putIfLease, a run record write is checked against the lease before it lands', () => {
  let warn: ReturnType<typeof vi.spyOn>;
  beforeEach(() => { warn = vi.spyOn(console, 'warn').mockImplementation(() => {}); });
  afterEach(() => {
    expect(warn.mock.calls.some((call: unknown[]) => String(call[0]).includes('putIfLease'))).toBe(true);
    warn.mockRestore();
  });

  it('records who resolves the approvals when the run still holds its lease (control)', async () => {
    const r = rig(false, false);
    expect(await r.send('go')).toBeNull();
    const asked = (await r.session().run())!.id;
    await r.approveAll();
    expect(await r.send('')).toBeNull();

    expect(r.handlers).toEqual({ alpha: 1, bravo: 1 });
    const resolver = (await r.session().run())!.id;
    expect(resolving(await r.records()).sort()).toEqual([`${asked} resolved_by ${resolver}`, `${resolver} resolves ${asked}`].sort());
  });

  it('marks no asking run resolved_by a worker that lost the lease, runs nothing, and the new owner still resolves them', async () => {
    const r = rig(false, false);
    expect(await r.send('go')).toBeNull();
    await r.approveAll();
    let taking = null as Promise<() => Promise<void>> | null;
    // Another worker takes the session over while the `resolves` write is in
    // the store call: the takeover waits for that write to land, and the next
    // write, `resolved_by`, is refused.
    r.durable.matches = (text) => text.includes('"resolves"');
    r.durable.onRecordWrite = async () => { taking = r.takeOver(); };

    expect(await r.send('')).toMatchObject({ code: 'session_lock_lost' });
    expect(taking).not.toBeNull();
    const release = await taking!;
    expect(r.handlers).toEqual({ alpha: 0, bravo: 0 });
    const marked = Object.entries(await r.records()).filter(([, entry]) => Object.hasOwn(entry, 'resolved_by'));
    expect(marked).toEqual([]);

    await release();
    r.clock.now += 60;
    expect(await r.send('')).toBeNull();
    expect(r.handlers).toEqual({ alpha: 1, bravo: 1 });
  });

  it('marks no run failed once another worker took the lease', async () => {
    const r = rig(true, false);
    r.state.beforeRequest = async () => { await r.takeOver(); };
    await r.send('go');

    const ended = Object.entries(await r.records()).filter(([, entry]) => entry.ended === 'failed').map(([id]) => id);
    expect(ended).toEqual([]);
  });
});
