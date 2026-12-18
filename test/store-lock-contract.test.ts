import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { isMainThread, threadId } from 'node:worker_threads';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  Session,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmResponse,
} from '../src/index.js';

// In PHP, core runs `concurrent()` tools in CHILD PROCESSES, which hold
// none of the runtime's hooks, so their journal row is written by the
// parent. TypeScript has no such path: every ungated call runs in THIS
// process, one after another, after ONE write of all their started rows. A
// tool that says it is concurrent (a PHP habit) changes nothing. Proved at
// the public seam (send) and by a scan that fails the day src imports a
// worker or process API.
//
// The withLock contract (README "Store lock contract"): not reentrant on one
// key, released on a throw, the callback's error rethrown unchanged.
//
// No network; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const SRC = join(import.meta.dirname, '..', 'src');
const OUT_OF_PROCESS_API = String.raw`(node:)?(worker_threads|child_process|cluster)`;
// A static import or re-export (`import ... from`, `export ... from`), a
// require(), a dynamic import(), or a Worker constructed directly.
const OUT_OF_PROCESS = new RegExp([
  String.raw`\bfrom\s+['"\`]${OUT_OF_PROCESS_API}['"\`]`,
  String.raw`\bimport\s+['"\`]${OUT_OF_PROCESS_API}['"\`]`,
  String.raw`\brequire\(\s*['"\`]${OUT_OF_PROCESS_API}['"\`]`,
  String.raw`\bimport\(\s*['"\`]${OUT_OF_PROCESS_API}['"\`]`,
  String.raw`\bnew\s+Worker\s*\(`,
].join('|'));
const IDENTITY_QUERY = new Set([
  join(SRC, 'stores', 'file-lock-identity.ts'),
  join(SRC, 'stores', 'file-lock-windows-identity.ts'),
]);

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

interface Seen { name: string; mainThread: boolean; thread: number; pid: number; startedBeforeRun: string[]; inFlight: number }

function rig() {
  const queue: LlmResponse[] = [];
  const seen: Seen[] = [];
  let inFlight = 0;
  const durable = new Store('durable');
  const ephemeral = new Store('volatile');
  let threadKey = '';
  const startedIds = async (): Promise<string[]> => {
    const stored = await durable.get(threadKey);
    const reader = durable as unknown as { readLog?: (key: string) => Promise<JsonObject[] | null> };
    const log = reader.readLog === undefined ? null : await reader.readLog(threadKey);
    const entries = (log ?? (Array.isArray(stored?.messages) ? stored.messages as JsonObject[] : [])) as JsonObject[];
    return entries.map((entry) => (entry.message ?? entry) as JsonObject)
      .map((message) => message.harness_started as JsonObject | undefined)
      .filter((started): started is JsonObject => started !== undefined)
      .map((started) => String(started.tool_call_id));
  };
  const tool = (name: string, extra: JsonObject = {}) => ({
    ...extra,
    name,
    handle: async (args: JsonObject) => {
      inFlight += 1;
      const startedBeforeRun = await startedIds();
      seen.push({ name, mainThread: isMainThread, thread: threadId, pid: process.pid, startedBeforeRun, inFlight });
      await new Promise((resolve) => setTimeout(resolve, 5));
      inFlight -= 1;
      return `${name}:${String(args.n)}`;
    },
  });
  const modes = new ModeRegistry({
    default: 'work',
    modes: { work: { system_prompt: 'Work.', tools: ['free', 'together'], max_steps: 4 } },
  });
  // `concurrent: true` is what a PHP tool would say; TypeScript ignores it.
  const tools = new ToolRegistry().register(tool('free')).register(tool('together', { concurrent: true }));
  const runtime = new AgentRuntime({ modes, tools, client: async () => queue.shift() ?? { text: 'Done.', finishReason: 'stop' } });
  const harness = new PrismHarness({ drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
  threadKey = (session().thread() as unknown as { key: string }).key;
  return { queue, seen, runtime, session };
}

describe('no ungated call runs outside this process', () => {
  it('runs every ungated call, a "concurrent" one included, in this process and thread, one at a time, each after its started row', async () => {
    const r = rig();
    r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [
      { id: 't1', name: 'together', arguments: { n: 1 } },
      { id: 'f1', name: 'free', arguments: { n: 2 } },
      { id: 't2', name: 'together', arguments: { n: 3 } },
    ] });

    const response = await r.runtime.send(r.session(), 'Go');

    expect(response.finishReason).not.toBe('awaiting_approval');
    expect(r.seen.map((s) => s.name)).toEqual(['together', 'free', 'together']);
    for (const s of r.seen) {
      expect(s.mainThread).toBe(isMainThread);
      expect(s.thread).toBe(threadId);
      expect(s.pid).toBe(process.pid);
      expect(s.inFlight).toBe(1);
      // Write-ahead: every call of the batch is journaled before the first runs.
      expect([...s.startedBeforeRun].sort()).toEqual(['f1', 't1', 't2']);
    }
  });

  it('src imports no worker, child-process or cluster API: there is no out-of-process path to journal', () => {
    const offending: string[] = [];
    const walk = (dir: string): void => {
      for (const entry of readdirSync(dir, { withFileTypes: true })) {
        const path = join(dir, entry.name);
        if (entry.isDirectory()) { walk(path); continue; }
        if (!entry.name.endsWith('.ts')) continue;
        const source = readFileSync(path, 'utf8');
        if (OUT_OF_PROCESS.test(source)) offending.push(path);
      }
    };
    walk(SRC);
    // FileSessionStore's lock identity query runs a fixed system command; it
    // runs no tool call. Any OTHER file appearing here needs a journal review.
    expect(offending.filter((path) => !IDENTITY_QUERY.has(path))).toEqual([]);
  });
});

describe('store lock contract (README "Store lock contract")', () => {
  it('is not reentrant: a nested withLock on the same key fails session_locked and never runs its callback; different keys nest', async () => {
    const store = new MemorySessionStore();
    let inner = false;

    const outcome = await store.withLock('s:1', async () => {
      try {
        await store.withLock('s:1', () => { inner = true; }, 10, 0.05);
        return 'ran';
      } catch (error) {
        return (error as { code?: string }).code ?? 'threw';
      }
    }, 10, 1);

    expect(outcome).toBe('session_locked');
    expect(inner).toBe(false);
    expect(await store.withLock('s:1', () => store.withLock('s:2', () => 'both', 10, 0.05), 10, 1)).toBe('both');
  });

  it('releases the lock when the callback throws, and rethrows the callback\'s error unchanged', async () => {
    const store = new MemorySessionStore();
    const mine = new Error('mine');

    await expect(store.withLock('s:1', () => { throw mine; }, 10, 1)).rejects.toBe(mine);
    expect(await store.withLock('s:1', () => 'again', 10, 0.05)).toBe('again');
  });
});
