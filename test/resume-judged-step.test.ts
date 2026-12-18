import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, RunBudget, RunContext, RunLedger, SkillRegistry, ToolRegistry, recordApproval,
  type Durability, type JsonObject, type LlmRequest, type Session,
} from '../src/index.js';
import { declarationDigest, pausedSkillsRead, pendingApprovalIds } from '../src/thread-rows.js';

// A resume judges its paused step from a read without the session lock, then
// acts under the lock. The step it acts on must be the step it judged, and
// what the parking run read is taken from the locked read: a step another
// writer recorded in between refuses the resume (offer_probe_required) and
// nothing is written or run. The window is driven by a store whose lock runs
// another writer first when the resolution takes it. Oracle: the tools each
// provider request offered and which handlers ran. Offline.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const SKILLS = join(fileURLToPath(new URL('.', import.meta.url)), 'fixtures', 'g391-skills');
const code = (e: unknown): string => String((e as { code?: string }).code ?? (e as Error).message);
type Reply = { text: string; finishReason: string; toolCalls?: { id: string; name: string; arguments: JsonObject }[] };

const window: { hook: (() => Promise<void>) | null; fired: number } = { hook: null, fired: 0 };

/** A store whose lock, when the resolution takes it, first lets another writer act. */
class WindowStore extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async withLock<T>(key: string, callback: () => Promise<T>, ...rest: unknown[]): Promise<T> {
    if (window.hook !== null && (new Error().stack ?? '').includes('resolveApprovals')) {
      const hook = window.hook;
      window.hook = null;
      window.fired += 1;
      await hook();
    }
    return (super.withLock as (...args: unknown[]) => Promise<T>)(key, callback, ...rest);
  }
}

function world() {
  window.hook = null;
  window.fired = 0;
  const ran: Record<string, number> = { search: 0, weather: 0, booking: 0 };
  const tools = new ToolRegistry();
  for (const name of Object.keys(ran)) tools.register({ name, handle: async () => { ran[name]! += 1; return `${name} done`; } });
  const offers: string[][] = [];
  const queue: Reply[] = [];
  const client = async (request: LlmRequest) => { offers.push(request.tools.map((tool) => tool.name)); return queue.shift() ?? { text: 'Done.', finishReason: 'stop' }; };
  const runtime = new AgentRuntime({ client: client as never, tools, skills: new SkillRegistry(SKILLS),
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['search', 'weather', 'booking'], requires_approval: ['booking', 'weather'], skills: ['travel'], max_steps: 10 } } }) } as never);
  const ephemeral = new WindowStore('volatile');
  const durable = new WindowStore('durable');
  const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('window') as unknown as Session;
  let n = 0;
  const calls = (...list: [string, JsonObject][]) => queue.push({ text: '', finishReason: 'tool_calls', toolCalls: list.map(([name, args]) => ({ id: `r${++n}`, name, arguments: args })) });
  const approveAll = async () => { for (const id of pendingApprovalIds(await session().thread().readerRows())) await recordApproval(session(), id, true).catch(() => undefined); };
  const send = (prompt: string) => runtime.send(session(), prompt).then((result) => (result as { finishReason?: string }).finishReason, code);
  const rowCount = async (): Promise<number> => (await session().thread().messages()).length;
  return { ran, offers, runtime, session, calls, approveAll, send, rowCount, durable };
}

const hostStep = (id: string): JsonObject => ({ type: 'assistant', content: '', tool_calls: [{ id, name: 'booking', arguments: { q: id } }], tool_approval_requests: [{ approval_id: `apr_${id}`, tool_call_id: id }] });

describe('a resume acts only on the step it judged', () => {
  it('a step recorded and approved while a resume (outside a remembered run tree) waits for the lock: refused, nothing written, nothing offered or run', async () => {
    const w = world();
    w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]); w.calls(['weather', { q: 'A' }]);
    await w.runtime.send(w.session(), 'go', undefined, new RunContext(RunLedger.start('host_root'), new RunBudget(10)) as never);
    await w.approveAll();
    expect(await w.session().resumedRunTree()).toBeNull();
    let rows = -1;
    window.hook = async () => {
      await w.session().thread().record([hostStep('hb')]);
      await recordApproval(w.session(), 'apr_hb', true);
      rows = await w.rowCount();
    };
    w.calls(['booking', { q: 'continued' }]);
    const offersBefore = w.offers.length;

    expect(await w.send('')).toBe('offer_probe_required');
    expect(window.fired).toBe(1);
    expect(await w.rowCount()).toBe(rows);
    expect(w.offers.length).toBe(offersBefore);
    expect(w.ran).toEqual({ search: 0, weather: 0, booking: 0 });
  });

  it('a deny-only step judged, then a step with no offer record approved in the window: refused, nothing run', async () => {
    const w = world();
    await w.session().thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [{ id: 'hw', name: 'weather', arguments: {} }], tool_approval_requests: [{ approval_id: 'apr_hw', tool_call_id: 'hw' }] }]);
    await recordApproval(w.session(), 'apr_hw', false);
    let rows = -1;
    window.hook = async () => {
      const s = w.session();
      await s.thread().record([hostStep('hb3')]);
      await recordApproval(s, 'apr_hb3', true);
      // An older writer sharing the store: the step carries no record.
      const key = `${s.key()}:thread`;
      const store = (s as unknown as { planStore(): MemorySessionStore }).planStore();
      const payload = (await store.get(key))!;
      for (const entry of payload.messages as JsonObject[]) {
        const message = entry.message as JsonObject;
        if (Array.isArray(message.tool_calls) && (message.tool_calls as JsonObject[]).some((call) => call.id === 'hb3')) {
          for (const k of Object.keys(message).filter((k) => k.startsWith('harness_'))) delete message[k];
        }
      }
      await store.put(key, payload);
      rows = await w.rowCount();
    };
    w.calls(['booking', { q: 'x' }]);

    expect(await w.send('')).toBe('offer_probe_required');
    expect(window.fired).toBe(1);
    expect(await w.rowCount()).toBe(rows);
    expect(w.ran).toEqual({ search: 0, weather: 0, booking: 0 });
  });

  it('control: the same step resumed with nothing written in between releases what its run read, and runs', async () => {
    const w = world();
    w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]); w.calls(['weather', { q: 'A' }]);
    await w.runtime.send(w.session(), 'go', undefined, new RunContext(RunLedger.start('host_root'), new RunBudget(10)) as never);
    await w.approveAll();
    w.calls(['booking', { q: 'continued' }]);
    expect(await w.send('')).toBe('awaiting_approval');
    expect(w.offers.at(-1)).toContain('booking');
    await w.approveAll();
    await w.send('');

    expect(w.ran.weather).toBe(1);
    expect(w.ran.booking).toBe(1);
  });
});

describe('the skills a parking run read', () => {
  const D1 = 'ff0601ab34e6419ef2e689a3c2135199e908447a7ec8ff7950147a1dadca1fcf';
  const D2 = '69562b4a03fd8d1918f9edb5001989814ec612de2789f25a69162ff4c31f53d3';
  const step = (extra: JsonObject): JsonObject[] => [
    { type: 'user', content: 'q' },
    { type: 'assistant', content: '', tool_calls: [{ id: 'c1', name: 'weather', arguments: {} }], tool_approval_requests: [{ approval_id: 'a1', tool_call_id: 'c1' }], harness_skills_read: [{ skill: 'travel', declaration: D1 }], ...extra },
  ];
  const read = (rows: JsonObject[]) => Object.fromEntries(pausedSkillsRead(rows));

  it('are read from a row the runtime wrote, each skill with its declaration', () => {
    expect(read(step({ harness: true }))).toEqual({ travel: D1 });
  });

  it('are never read from a row the runtime did not write, even when the row still carries the field', () => {
    expect(read(step({}))).toEqual({});
    expect(read(step({ harness: false }))).toEqual({});
  });

  it('keep only well-formed entries, and drop a skill named twice with different declarations', () => {
    expect(read(step({ harness: true, harness_skills_read: [
      'travel', { skill: '', declaration: D1 }, { skill: 'a', declaration: D1.toUpperCase() }, { skill: 'b', declaration: `${D1}0` },
      { skill: 'c', declaration: 7 }, { skill: 'd', declaration: D1 }, { skill: 'd', declaration: D1 }, { skill: 'e', declaration: D1 }, { skill: 'e', declaration: D2 },
    ] }))).toEqual({ d: D1 });
    expect(read(step({ harness: true, harness_skills_read: { skill: 'travel', declaration: D1 } }))).toEqual({});
  });
});

describe('the digest of a skill\'s declaration', () => {
  it('matches the reference\'s worked examples byte for byte', () => {
    expect(declarationDigest(['booking'])).toBe('ff0601ab34e6419ef2e689a3c2135199e908447a7ec8ff7950147a1dadca1fcf');
    expect(declarationDigest(['search', 'booking', 'search'])).toBe('69562b4a03fd8d1918f9edb5001989814ec612de2789f25a69162ff4c31f53d3');
    expect(declarationDigest([])).toBe('4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945');
    expect(declarationDigest(['travel.book', 'Booking', 'booking'])).toBe(createHash('sha256').update('["Booking","booking","travel.book"]').digest('hex'));
  });
});
