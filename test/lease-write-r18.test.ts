import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  FileSessionStore,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmResponse,
  type Session,
  type SessionStore,
} from '../src/index.js';

// G-472 W2b, option (a): a lease-conditioned write. SessionStore gains an
// OPTIONAL putIfLease / appendLogIfLease: each writes ONLY while the store's
// `<sessionKey>:lease` still holds the run's token, and otherwise writes
// nothing and returns false. Every built-in store implements it
// atomically, and the runtime uses it for every row a run writes as its own.
// A custom store without it keeps the narrowed check and warns once.
//
// The interleaving is deterministic: a store hook runs INSIDE the store call
// the run's write makes (putIfLease / appendLogIfLease when present, else put / appendLog),
// and there "B" takes the lease, as a takeover does, with a new token.
// Offline; no timing, no sleeps.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const B = 'b'.repeat(32);
type Hook = (() => Promise<void>) | null;

/** Runs `hook` once, inside the next store call that writes the thread. */
interface Hooked { hook: Hook }

class HookedMemory extends MemorySessionStore implements Hooked {
  hook: Hook = null;
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  async #fire(): Promise<void> { const hook = this.hook; this.hook = null; if (hook !== null) await hook(); }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    if (key.endsWith(':thread')) await this.#fire();
    return super.put(key, payload, ttl);
  }
  override async putIfLease(...args: Parameters<MemorySessionStore['putIfLease']>): Promise<boolean> {
    await this.#fire();
    return super.putIfLease(...args);
  }
}

class HookedFile extends FileSessionStore implements Hooked {
  hook: Hook = null;
  async #fire(): Promise<void> { const hook = this.hook; this.hook = null; if (hook !== null) await hook(); }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    if (key.endsWith(':thread')) await this.#fire();
    return super.put(key, payload, ttl);
  }
  override async appendLog(key: string, entries: readonly JsonObject[]): Promise<void> {
    if (key.endsWith(':thread')) await this.#fire();
    return super.appendLog(key, entries);
  }
  override async putIfLease(...args: Parameters<FileSessionStore['putIfLease']>): Promise<boolean> {
    await this.#fire();
    return super.putIfLease(...args);
  }
  override async appendLogIfLease(...args: Parameters<FileSessionStore['appendLogIfLease']>): Promise<boolean> {
    await this.#fire();
    return super.appendLogIfLease(...args);
  }
}

function rig(durable: SessionStore & Partial<Hooked>, ephemeral: SessionStore = new HookedMemory('volatile')) {
  const queue: LlmResponse[] = [];
  let during: (() => Promise<void>) | null = null;
  const ran: string[] = [];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['quick'], max_steps: 4 } } }),
    tools: new ToolRegistry().register({ name: 'quick', handle: async () => {
      ran.push('quick');
      const hook = during;
      during = null;
      if (hook !== null) await hook();
      return 'quick';
    } }),
    client: async () => queue.shift() ?? { text: 'A done', finishReason: 'stop' },
  });
  const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('lease-write') as unknown as Session;
  return { runtime, session, queue, ran, ephemeral, durable, during: (hook: () => Promise<void>) => { during = hook; } };
}

/** B takes the lease: the lease record AND the thread store's copy of its token get a new token, as a takeover writes them. */
async function takeLease(session: Session, lockStore: SessionStore, threadStore: SessionStore): Promise<void> {
  const key = `${session.key()}:lease`;
  const current = (await lockStore.get(key)) ?? {};
  await lockStore.put(key, { ...current, token: B });
  // The thread store's copy is kept under its own key (`<sessionKey>:lease-mirror`).
  if (threadStore !== lockStore) await threadStore.put(`${session.key()}:lease-mirror`, { token: B });
}

async function code(promise: Promise<unknown>): Promise<string> {
  return promise.then(() => 'ok', (error: unknown) => String((error as { code?: string }).code));
}

async function results(session: Session, id: string): Promise<string[]> {
  return (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : []))
    .filter((entry) => entry.tool_call_id === id).map((entry) => String(entry.result));
}

const stores: [string, () => Promise<{ durable: SessionStore & Hooked; done: () => Promise<void> }>][] = [
  ['the memory store', async () => ({ durable: new HookedMemory('durable'), done: async () => {} })],
  ['the file store', async () => {
    const directory = await mkdtemp(join(tmpdir(), 'prism-lease-write-'));
    return { durable: new HookedFile(directory), done: async () => { await rm(directory, { recursive: true, force: true }); } };
  }],
];

describe('W2b (a): a run\'s write is conditioned on its lease, atomically, in every built-in store', () => {
  for (const [name, make] of stores) {
    it(`${name}: B takes the lease INSIDE A's store call: A's write does not land, and A fails session_lock_lost`, async () => {
      const { durable, done } = await make();
      try {
        const r = rig(durable);
        r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'quick', arguments: {} }] });
        // Armed while the tool runs: the next thread write is A's result row.
        r.during(async () => { durable.hook = async () => { await takeLease(r.session(), r.ephemeral, durable); }; });

        expect(await code(r.runtime.send(r.session(), 'go'))).toBe('session_lock_lost');
        expect(r.ran).toEqual(['quick']);
        expect(await results(r.session(), 'A1')).toEqual([]);
        const rows = (await r.session().thread().messages()).map(({ message }) => message);
        expect(rows.some((row) => row.type === 'assistant' && row.content === 'A done')).toBe(false);
      } finally {
        await done();
      }
    });

    it(`${name}: putIfLease / appendLogIfLease write while the token holds, and write NOTHING and return false once it does not`, async () => {
      const { durable, done } = await make();
      try {
        const lease = { key: 'k:lease', token: 'a'.repeat(32) };
        await durable.put(lease.key, { token: lease.token });
        expect(await durable.putIfLease!('k:thread', { v: 1 }, lease.key, lease.token)).toBe(true);
        expect(await durable.get('k:thread')).toEqual({ v: 1 });

        await durable.put(lease.key, { token: B });
        expect(await durable.putIfLease!('k:thread', { v: 2 }, lease.key, lease.token)).toBe(false);
        expect(await durable.get('k:thread')).toEqual({ v: 1 });

        await durable.forget(lease.key);
        expect(await durable.putIfLease!('k:thread', { v: 3 }, lease.key, lease.token)).toBe(false);
        expect(await durable.get('k:thread')).toEqual({ v: 1 });

        if (durable instanceof FileSessionStore) {
          await durable.put(lease.key, { token: lease.token });
          expect(await durable.appendLogIfLease('k:log', [{ n: 1 }], lease.key, lease.token)).toBe(true);
          await durable.put(lease.key, { token: B });
          expect(await durable.appendLogIfLease('k:log', [{ n: 2 }], lease.key, lease.token)).toBe(false);
          expect(await durable.readLog('k:log')).toEqual([{ n: 1 }]);
        }
      } finally {
        await done();
      }
    });
  }
});

describe('W2b (a): a custom store without putIfLease', () => {
  it('still works, keeps the narrowed check, and warns exactly once', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    const inner = new HookedMemory('durable');
    const custom: SessionStore = {
      get: (key) => inner.get(key),
      put: (key, payload, ttl) => inner.put(key, payload, ttl),
      forget: (key) => inner.forget(key),
      withLock: (key, callback, ttl, wait) => inner.withLock(key, callback, ttl, wait),
      durability: () => 'durable',
    };
    const r = rig(custom);
    r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'A1', name: 'quick', arguments: {} }] });
    expect(await code(r.runtime.send(r.session(), 'go'))).toBe('ok');
    expect(await code(r.runtime.send(r.session(), 'again'))).toBe('ok');
    expect(await results(r.session(), 'A1')).toEqual(['quick']);
    const about = warn.mock.calls.filter((call) => String(call[0]).includes('putIfLease'));
    expect(about).toHaveLength(1);
  });
});
