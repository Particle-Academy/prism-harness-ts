import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MemorySessionStore, PrismHarness, type Durability, type Session } from '../src/index.js';

// A nested lease (a subagent child's) is held only while every lease above it
// is: the child's own token and entry are not enough once its parent's lease
// was retaken or has lapsed. Checked at the session's own answer, which the
// harness reads where no ancestor lock is held (a run's write that changes
// nothing, and whether a turn lost its lease). Offline; the clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

const TTL = 60;

function rig() {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } });
  const session = (scope: string): Session => harness.for({ type: 'User', id: 1 }).session(scope);
  const tick = () => clock.now;
  return { clock, ephemeral, session, tick };
}

async function nested(w: ReturnType<typeof rig>, parentSeconds = TTL) {
  const parent = w.session('chat');
  const child = w.session('chat::sub::research');
  const parentToken = await parent.takeRunLease('run_p', parentSeconds, w.clock.now, false, w.tick);
  const childToken = await child.takeRunLease('run_c', TTL, w.clock.now, false, w.tick,
    { session: parent, token: parentToken, runId: 'run_p', clock: w.tick, parent: null });
  return { parent, child, parentToken, childToken };
}

describe("a child's lease is held only while its parent's is", () => {
  it('control: both held', async () => {
    const w = rig();
    const n = await nested(w);
    expect(await n.child.holdsRunLease(n.childToken, 'run_c', w.clock.now)).toBe(true);
  });

  it("the parent's lease retaken by another worker: the child's is not held", async () => {
    const w = rig();
    const n = await nested(w);
    const key = `${n.parent.key()}:lease`;
    await w.ephemeral.withLock(`${key}-lock`, async () => {
      await w.ephemeral.put(key, { token: 'b'.repeat(32), until: w.clock.now + TTL, runs: { run_b: w.clock.now + TTL } });
    });
    expect(await n.child.holdsRunLease(n.childToken, 'run_c', w.clock.now)).toBe(false);
  });

  it("the parent's lease lapsed, the child's entry still unexpired: the child's is not held", async () => {
    const w = rig();
    const n = await nested(w, 10);
    w.clock.now += 11;
    expect(await n.child.holdsRunLease(n.childToken, 'run_c', w.clock.now)).toBe(false);
  });
});
