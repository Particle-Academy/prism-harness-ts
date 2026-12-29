import { AsyncLocalStorage } from 'node:async_hooks';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// A turn looks at a waiting step again only when something was stored since it
// last looked. Where the rows are the same, it ends, starts no call and gives
// the session back. The store counts how often a turn reads the thread and
// fails past the limit, so a turn that goes on without end turns its row red:
// a timer alone could not stop it.

const READS = 500;
const LIMIT_MS = 10_000;

beforeEach(() => { vi.stubGlobal('fetch', () => { throw new Error('A test tried to use the network.'); }); });
afterEach(() => { vi.unstubAllGlobals(); });

/** The locks the code running now holds. */
const holding = new AsyncLocalStorage<readonly string[]>();

class Store extends MemorySessionStore {
  /** Whether a read of the thread outside its lock leaves out what a person answered. The number of rows stays. */
  answersHidden = false;
  reads = 0;

  override durability(): 'durable' { return 'durable'; }

  override async get(key: string): Promise<JsonObject | null> {
    const payload = await super.get(key);
    if (!key.endsWith(':thread') || payload === null) return payload;
    this.reads += 1;
    if (this.reads > READS) throw new Error('The turn reads the thread without end.');
    if (!this.answersHidden || (holding.getStore() ?? []).includes(key)) return payload;
    return { ...payload, messages: (payload.messages as JsonObject[]).map((entry) => {
      const message = entry.message as JsonObject;
      return message.type === 'tool_result' ? { ...entry, message: { ...message, tool_approval_responses: [] } } : entry;
    }) };
  }

  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds?: number, waitSeconds?: number): Promise<T> {
    return super.withLock(key, () => holding.run([...(holding.getStore() ?? []), key], async () => callback()), ttlSeconds, waitSeconds);
  }
}

interface Rig { store: Store; agent: AgentRuntime; session: Session; ran: JsonObject[]; queue: LlmResponse[] }

function rig(): Rig {
  const store = new Store();
  const ran: JsonObject[] = [];
  const queue: LlmResponse[] = [];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['echo'], max_steps: 6, requires_approval: ['echo'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: (args: JsonObject) => { ran.push(args); return 'echoed'; } }),
    client: async () => queue.shift() ?? { text: 'done', finishReason: 'stop' },
  });
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' }, runtime: agent });
  return { store, agent, session: harness.for({ type: 'User', id: 1 }).session('ends'), ran, queue };
}

async function send(r: Rig, prompt: string): Promise<void> {
  r.store.reads = 0;
  await r.agent.send(r.session, prompt);
}

describe('a turn that finds a waiting call', () => {
  it('ends with an error where its look never shows the answer the thread holds, and a later turn starts the call once', async () => {
    const r = rig();
    r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'echo', arguments: { n: 1 } }] });
    const [question] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    await recordApproval(r.session, question!.id, true);
    const stored = await r.session.thread().count();

    r.store.answersHidden = true;
    const ended = await send(r, '').then(() => 'no error', (error: unknown) => (error as { code?: string }).code ?? String(error));
    r.store.answersHidden = false;
    r.store.reads = 0;

    expect(r.ran).toEqual([]);
    expect(ended).toBe('run_not_permitted');
    expect(await r.session.thread().count()).toBe(stored);
    // The session is free again, and the yes still stands.
    await send(r, '');
    await send(r, '');
    expect(r.ran).toEqual([{ n: 1 }]);
  }, LIMIT_MS);

  it('ends where the yes is for a question that was first asked behind a text reply: the call does not run and has one outcome', async () => {
    const r = rig();
    const question: JsonObject = { type: 'tool_approval_request', approvals: [{ id: 'c1', tool: 'echo', arguments: { n: 1 } }] };
    await r.session.thread().record([
      { type: 'user', content: 'go' },
      { type: 'assistant', content: 'One moment.', tool_calls: [], additional_content: {} },
      question,
      {
        type: 'assistant', content: '', additional_content: {}, tool_approval_requests: [],
        tool_calls: [{ id: 'c1', name: 'echo', arguments: { n: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null }],
      },
      question,
    ]);
    await recordApproval(r.session, 'c1', true);

    for (const prompt of ['', 'next']) await send(r, prompt);

    expect(r.ran).toEqual([]);
    const outcomes = (await r.session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : []));
    expect(outcomes.map(({ tool_call_id }) => tool_call_id)).toEqual(['c1']);
  }, LIMIT_MS);
});
