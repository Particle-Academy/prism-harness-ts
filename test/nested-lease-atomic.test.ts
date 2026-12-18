import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
} from '../src/index.js';

// A subagent child's write lands only while its own lease AND every lease
// above it are held, with no retake of an ancestor possible between that
// check and the write: the write holds each ancestor's lease lock, the lock
// every take and retake of that lease is made under. These probes interleave
// a retake of the parent's lease with the child's write at the store seams
// (withLock and putIfLease entry). Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const TTL = 60;

class Store extends MemorySessionStore {
  beforeLock: ((key: string) => Promise<void>) | null = null;
  beforeConditioned: ((key: string) => Promise<void>) | null = null;
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds = 10, waitSeconds = 5): Promise<T> {
    if (this.beforeLock !== null) await this.beforeLock(key);
    return super.withLock(key, callback, ttlSeconds, waitSeconds);
  }
  override async putIfLease(key: string, payload: JsonObject, leaseKey: string, token: string, ttlSeconds: number | null = null): Promise<boolean> {
    if (this.beforeConditioned !== null) await this.beforeConditioned(key);
    return super.putIfLease(key, payload, leaseKey, token, ttlSeconds);
  }
}

function rig() {
  const clock = { now: 1_800_000_000 };
  const ephemeral = new Store('volatile');
  const durable = new Store('durable');
  const modes = new ModeRegistry({
    default: 'chat',
    modes: {
      chat: { system_prompt: 'Parent.', tools: ['research'], max_steps: 6, subagents: { research: { mode: 'research' } } } as ModeConfig,
      research: { system_prompt: 'Child.', tools: [], max_steps: 6 } as ModeConfig,
    },
  });
  const tools = new ToolRegistry();
  let childRequests = 0;
  const runtime: AgentRuntime = new AgentRuntime({
    clock: () => clock.now,
    config: { lock_ttl: TTL, lock_wait: 0 },
    modes,
    tools,
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      if (JSON.stringify(request).includes('Child.')) {
        childRequests += 1;
        return { text: 'child done', finishReason: 'stop' };
      }
      return JSON.stringify(request).includes('"d1"')
        ? { text: 'parent done', finishReason: 'stop' }
        : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'd1', name: 'research', arguments: { task: 'dig' } }] };
    },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const session = (scope = 'chat') => harness.for({ type: 'User', id: 1 }).session(scope);
  tools.register(new SubagentRunner(harness, runtime).tool(modes.resolve('chat').subagents.research!, session(), RunContext.root('host', new RunBudget(100)), 'host_run'));
  const parentLease = `${session().key()}:lease`;
  const childKey = session('chat::sub::research').key();
  /** Another worker retakes the parent's lease, as a takeover does: under its lease lock. */
  const retake = async (): Promise<void> => {
    await ephemeral.withLock(`${parentLease}-lock`, async () => {
      await ephemeral.put(parentLease, { token: 'b'.repeat(32), until: clock.now + TTL, runs: { run_b: clock.now + TTL } });
    });
  };
  return { ephemeral, durable, runtime, session, parentLease, childKey, retake, requests: () => childRequests };
}

const codeOf = (error: unknown): string | undefined => (error as { code?: string } | null)?.code;
const rows = (stored: JsonObject | null): number => (Array.isArray(stored?.messages) ? stored.messages.length : 0);

describe("a child's write and a retake of its parent's lease", () => {
  it('a retake that starts while the child writes waits for that write: the write lands whole, and every later write is refused', async () => {
    const w = rig();
    let retaking: Promise<void> | null = null;
    let retakeDoneAtWrite: boolean | null = null;
    let retakeDone = false;
    let rowsAtWrite = -1;
    // At the child's first conditioned thread write (its ancestors' lease
    // locks already held), another worker starts a retake of the parent.
    w.durable.beforeConditioned = async (key) => {
      if (key !== `${w.childKey}:thread` || retaking !== null) return;
      rowsAtWrite = rows(await w.durable.get(key));
      retaking = w.retake().then(() => { retakeDone = true; });
      await new Promise((resolve) => setTimeout(resolve, 25));
      retakeDoneAtWrite = retakeDone;
    };

    const failure = await w.runtime.send(w.session(), 'go').then(() => null, (error: unknown) => error);
    await retaking;

    // The retake waited for the write in flight: it had not run when the write was made.
    expect(retakeDoneAtWrite).toBe(false);
    expect(retakeDone).toBe(true);
    // That write landed whole (one row more), and nothing after it did.
    expect(rowsAtWrite).toBe(0);
    expect(rows(await w.durable.get(`${w.childKey}:thread`))).toBe(1);
    expect(w.requests()).toBe(0);
    expect(codeOf(failure)).toBe('session_lock_lost');
    expect(JSON.stringify(await w.ephemeral.get(w.parentLease))).toContain('run_b');
  });

  it('a retake that lands before the child takes its ancestors\' locks refuses the write: nothing of it is stored', async () => {
    const w = rig();
    let armed = false;
    let retaken = false;
    let lease = '';
    // Armed once the child has taken its own lease; the next acquisition of
    // the parent's lease lock is the child's first fenced write, and the
    // retake lands just before it.
    w.ephemeral.beforeLock = async (key) => {
      if (key === `${w.childKey}:lease-lock`) { armed = true; return; }
      if (!armed || retaken || key !== `${w.parentLease}-lock`) return;
      retaken = true;
      await w.retake();
      lease = JSON.stringify(await w.ephemeral.get(w.parentLease));
    };

    const failure = await w.runtime.send(w.session(), 'go').then(() => null, (error: unknown) => error);

    expect(retaken).toBe(true);
    expect(codeOf(failure)).toBe('session_lock_lost');
    expect(rows(await w.durable.get(`${w.childKey}:thread`))).toBe(0);
    expect(w.requests()).toBe(0);
    expect(JSON.stringify(await w.ephemeral.get(w.parentLease))).toBe(lease);
  });
});
