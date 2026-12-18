import { mkdirSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, SkillRegistry, ToolRegistry, recordApproval,
  type Durability, type JsonObject, type LlmRequest, type Session } from '../src/index.js';
import { pendingApprovalIds } from '../src/thread-rows.js';

// Held-back tools (a mode skill's declared tools, offered once a skill_read
// releases them) and the record of what a parked step was offered. One
// answer serves the runtime's own park, a host's park and the runtime that
// answers for the session: a held-back tool counts as offered only when a
// skill_read in the PARKING run released it. Oracle: which handlers ran.
// Offline; every store is in memory.
const network = vi.fn(() => { throw new Error('net'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });
class Mem extends MemorySessionStore { constructor(private readonly kind: Durability) { super(); } override durability(): Durability { return this.kind; } }
const SKILLS = join(fileURLToPath(new URL('.', import.meta.url)), 'fixtures', 'g391-skills');
// The reference's digest of a declaration of booking alone: SHA-256 of the
// bytes ["booking"] (its worked example, HeldSkillToolHostStepTest).
const BOOKING = 'ff0601ab34e6419ef2e689a3c2135199e908447a7ec8ff7950147a1dadca1fcf';
const code = (e: unknown) => String((e as { code?: string }).code ?? (e as Error).message);
type Reply = { text: string; finishReason: string; toolCalls?: { id: string; name: string; arguments: JsonObject }[] };

/**
 * A skill directory of the test's own: `travel` and `other` both declare
 * booking, so two runtimes can hold the same tool behind different skills.
 */
function ownSkills(declares = 'booking'): string {
  const root = mkdtempSync(join(tmpdir(), 'prism-held-back-'));
  for (const name of ['travel', 'other']) {
    mkdirSync(join(root, name));
    writeFileSync(join(root, name, 'SKILL.md'), ['---', `name: ${name}`, `description: The ${name} skill.`, `tools: [${declares}]`, '---', '', `Read ${name}/NOTES.md.`, ''].join('\n'));
    writeFileSync(join(root, name, 'NOTES.md'), `${name} notes.\n`);
  }
  return root;
}

function world(opts: { r1Skills: string[]; r2Skills?: string[]; register: boolean; skillsRoot?: string; r2SkillsRoot?: string }) {
  const ran: Record<string, number> = { search: 0, weather: 0, booking: 0 };
  const tools = new ToolRegistry();
  for (const name of Object.keys(ran)) tools.register({ name, handle: async () => { ran[name]! += 1; return `${name} done`; } });
  const offers: string[][] = [];
  const queue: Reply[] = [];
  const client = async (req: LlmRequest) => { offers.push(req.tools.map((t) => t.name)); return queue.shift() ?? { text: 'Done.', finishReason: 'stop' }; };
  const mk = (skills: string[], root = opts.skillsRoot ?? SKILLS) => new AgentRuntime({ client: client as never, tools, skills: new SkillRegistry(root),
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['search', 'weather', 'booking'], requires_approval: ['booking', 'weather'], skills, max_steps: 6 } } }) } as never);
  const R1 = mk(opts.r1Skills);
  const R2 = mk(opts.r2Skills ?? opts.r1Skills, opts.r2SkillsRoot ?? opts.skillsRoot ?? SKILLS);
  const harness = new PrismHarness({ drivers: { e: () => new Mem('volatile'), d: () => new Mem('durable') }, stores: { ephemeral: 'e', durable: 'd' }, ...(opts.register ? { runtime: R1 } : {}) });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('h') as unknown as Session;
  let n = 0;
  const calls = (...list: [string, JsonObject][]) => queue.push({ text: '', finishReason: 'tool_calls', toolCalls: list.map(([name, args]) => ({ id: `c${++n}`, name, arguments: args })) });
  const text = (t: string) => queue.push({ text: t, finishReason: 'stop' });
  const park = async () => (await session().thread().messages()).map((m) => m.message).filter((m) => m.type === 'assistant' && Array.isArray(m.tool_approval_requests) && (m.tool_approval_requests as unknown[]).length > 0).at(-1);
  const approveAll = async () => { const ids = pendingApprovalIds(await session().thread().readerRows()); for (const id of ids) await recordApproval(session(), id, true).catch(() => undefined); return ids; };
  return { ran, offers, R1, R2, session, calls, text, park, approveAll };
}
const send = (rt: AgentRuntime, s: Session, p: string) => rt.send(s, p).then((x) => (x as { finishReason?: string }).finishReason, code);

describe('runtime-own parks, one registered runtime', () => {
  it('a held-back tool called BEFORE its skill is read is answered in the same run as no tool is found: never parked, never put to a person, never run', async () => {
    const w = world({ r1Skills: ['travel'], register: true });
    w.calls(['booking', { q: 'Paris' }]); w.text('continued');
    const first = await send(w.R1, w.session(), 'go');

    expect(first).toBe('stop');
    expect(await w.park()).toBeUndefined();
    expect(pendingApprovalIds(await w.session().thread().readerRows())).toEqual([]);
    expect(w.ran.booking).toBe(0);
    // The run continued: a second model request, after the answer.
    expect(w.offers.length).toBe(2);
    const results = (await w.session().thread().messages()).map((m) => m.message).filter((m) => m.type === 'tool_result')
      .flatMap((m) => m.tool_results as JsonObject[]);
    // The reference's bytes (PrismException::toolNotFound()).
    expect(results.map((entry) => [entry.tool_call_id, entry.result])).toEqual([['c1', 'Tool (booking) not found']]);
  });

  it('P1 held-back booking called BEFORE travel is read: never runs, whatever is approved or resumed', async () => {
    const w = world({ r1Skills: ['travel'], register: true });
    w.calls(['booking', { q: 'Paris' }]); w.text('x');
    const first = await send(w.R1, w.session(), 'go');
    const p = await w.park();
    await w.approveAll();
    w.calls(['booking', { q: 'again' }]); w.text('y');
    const resume = await send(w.R1, w.session(), '');
    expect(w.ran.booking).toBe(0);
  });
  it('P2 travel read, then booking (activated): parks with booking in the stored offer; approved -> runs once (control)', async () => {
    const w = world({ r1Skills: ['travel', 'research'], register: true });
    w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]); w.calls(['booking', { q: 'Paris' }]);
    const first = await send(w.R1, w.session(), 'go');
    const p = await w.park();
    await w.approveAll();
    // After the resume the model calls weather (held back by research, never read): must not run.
    w.calls(['weather', { q: 'Paris' }]); w.text('z');
    const resume = await send(w.R1, w.session(), '');
    const p2 = await w.park();
    const ids2 = await w.approveAll();
    const resume2 = await send(w.R1, w.session(), '');
    expect(w.ran.booking).toBe(1);
    expect(w.ran.weather).toBe(0);
  });
});

describe('host parks and non-registered senders against held-back tools', () => {
  it('P3 HOST park of a held-back booking call (no skill read anywhere); approve; resume via R1', async () => {
    const w = world({ r1Skills: ['travel'], register: true });
    const rec = await w.session().thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [{ id: 'hb', name: 'booking', arguments: { q: 1 } }], tool_approval_requests: [{ approval_id: 'apr_hb', tool_call_id: 'hb' }] }] as JsonObject[]).then(() => 'ok', code);
    const p = await w.park();
    await w.approveAll();
    const resume = await send(w.R1, w.session(), '');
    expect(w.ran.booking).toBe(0);
  });
  it('P4 R1 registered holds booking back (travel); R2 (no skills) sends and parks on booking; approve; resume via R2, then R1', async () => {
    const w = world({ r1Skills: ['travel'], r2Skills: [], register: true });
    w.calls(['booking', { q: 'Paris' }]);
    const first = await send(w.R2, w.session(), 'go');
    const p = await w.park();
    await w.approveAll();
    const r2 = await send(w.R2, w.session(), '');
    const r1 = await send(w.R1, w.session(), '');
    expect(w.ran.booking).toBe(0);
  });
  it('P5 R1 registered (travel); R2 (travel) reads travel and parks on booking; approve; resume via R1 (which never read travel)', async () => {
    const w = world({ r1Skills: ['travel'], register: true });
    w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]); w.calls(['booking', { q: 'Paris' }]);
    const first = await send(w.R2, w.session(), 'go');
    const p = await w.park();
    await w.approveAll();
    const r1 = await send(w.R1, w.session(), '');
    expect(r1).not.toBe('awaiting_approval');
    expect(w.ran.booking).toBe(1);
  });
});

describe('a release counts only through a skill the executing runtime holds the tool behind', () => {
  it('R1 holds booking behind travel (never read); R2 holds it behind other and reads other, then parks on booking; approved: booking is not offered and never runs, whoever resumes', async () => {
    for (const resumer of ['R1', 'R2'] as const) {
      const w = world({ r1Skills: ['travel'], r2Skills: ['other'], register: true, skillsRoot: ownSkills() });
      w.calls(['skill_read', { skill: 'other', path: 'NOTES.md' }]); w.calls(['booking', { q: 'Paris' }]);
      expect(await send(w.R2, w.session(), 'go')).toBe('awaiting_approval');
      const p = await w.park();
      expect(p?.harness_unsupplied).toEqual([{ tool_call_id: (p!.tool_calls as JsonObject[])[0]!.id, approval_id: (p!.tool_approval_requests as JsonObject[])[0]!.approval_id }]);
      await w.approveAll();
      await send(resumer === 'R1' ? w.R1 : w.R2, w.session(), '');

      expect(w.ran.booking).toBe(0);
      const results = (await w.session().thread().messages()).map((m) => m.message).filter((m) => m.type === 'tool_result')
        .flatMap((m) => (Array.isArray(m.tool_results) ? m.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_name === 'booking');
      expect(results.map((entry) => entry.result)).toEqual(['Tool call was not run because its tool is not offered']);
    }
  });

  it('control: R2 holds booking behind travel, reads it and parks; resumed by R1 (also travel): booking runs once', async () => {
    const w = world({ r1Skills: ['travel'], r2Skills: ['travel'], register: true, skillsRoot: ownSkills() });
    w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]); w.calls(['booking', { q: 'Paris' }]);
    expect(await send(w.R2, w.session(), 'go')).toBe('awaiting_approval');
    await w.approveAll();
    await send(w.R1, w.session(), '');

    expect(w.ran.booking).toBe(1);
  });
});

describe('a resumed run releases only what the parking run read', () => {
  it('a host step on a held-back tool, approved and resumed: the resumed run does not offer the tool, and a new call of it never runs', async () => {
    const w = world({ r1Skills: ['travel'], register: true });
    await w.session().thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [{ id: 'hb', name: 'booking', arguments: { q: 1 } }], tool_approval_requests: [{ approval_id: 'apr_hb', tool_call_id: 'hb' }] }] as JsonObject[]);
    await w.approveAll();
    w.calls(['booking', { q: 'again' }]);
    await send(w.R1, w.session(), '');
    await w.approveAll();
    await send(w.R1, w.session(), '');

    expect(w.offers.every((offer) => !offer.includes('booking'))).toBe(true);
    expect(w.ran.booking).toBe(0);
  });

  it('a step parked by a runtime with no skills, its stored offer holding the tool, resumed by the runtime that holds it: a new call of it never runs', async () => {
    const w = world({ r1Skills: ['travel'], r2Skills: [], register: true });
    w.calls(['weather', { q: 'x' }]);
    await send(w.R2, w.session(), 'go');
    await w.approveAll();
    w.calls(['booking', { q: 'again' }]);
    await send(w.R1, w.session(), '');
    await w.approveAll();
    await send(w.R1, w.session(), '');

    expect(w.ran.weather).toBe(1);
    expect(w.ran.booking).toBe(0);
  });

  it('control: travel read in the parking run releases booking for the resumed run, and the park row records the skill read', async () => {
    const w = world({ r1Skills: ['travel'], register: true });
    w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]); w.calls(['weather', { q: 'x' }]);
    await send(w.R1, w.session(), 'go');
    const parked = await w.park();
    expect(parked?.harness_skills_read).toEqual([{ skill: 'travel', declaration: BOOKING }]);
    await w.approveAll();
    w.calls(['booking', { q: 'resumed' }]);
    await send(w.R1, w.session(), '');
    const again = await w.park();
    // The resumed run carries the parking run's reads onto its own park.
    expect(again?.harness_skills_read).toEqual([{ skill: 'travel', declaration: BOOKING }]);
    await w.approveAll();
    await send(w.R1, w.session(), '');

    expect(w.ran.weather).toBe(1);
    expect(w.ran.booking).toBe(1);
  });

  it('a skills-read record on a row the runtime did not write releases nothing', async () => {
    const w = world({ r1Skills: ['travel'], register: true });
    await w.session().thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: '', harness_skills_read: ['travel'], tool_calls: [{ id: 'hb', name: 'booking', arguments: {} }], tool_approval_requests: [{ approval_id: 'apr_hb', tool_call_id: 'hb' }] }] as JsonObject[]);
    await w.approveAll();
    w.calls(['booking', { q: 'again' }]);
    await send(w.R1, w.session(), '').catch(() => undefined);
    await w.approveAll();
    await send(w.R1, w.session(), '').catch(() => undefined);

    expect(w.ran.booking).toBe(0);
  });
});

// A skill releases a held tool only with the declaration it had when the
// parking run read it (the reference's harness_skills_read record: by skill,
// the digest of the tool names it declared then).
describe('a skill releases a held tool only with the declaration it had when read', () => {
  const results = async (w: ReturnType<typeof world>) => (await w.session().thread().messages()).map((m) => m.message).filter((m) => m.type === 'tool_result')
    .flatMap((m) => (Array.isArray(m.tool_results) ? m.tool_results as JsonObject[] : [])).filter((entry) => entry.tool_name === 'booking').map((entry) => entry.result);

  for (const [label, resumerDeclares, runs] of [
    ['the same declaration (control)', 'booking', true],
    ['the same names in another order, repeated (control)', 'booking, booking', true],
    ['a tool added to the skill between the park and the resume', 'booking, search', false],
  ] as const) {
    it(`${label}: the approved held call ${runs ? 'runs once' : 'never runs'}`, async () => {
      const w = world({ r1Skills: ['travel'], register: true, skillsRoot: ownSkills('booking'), r2SkillsRoot: ownSkills(resumerDeclares) });
      w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]); w.calls(['booking', { q: 'Paris' }]);
      expect(await send(w.R1, w.session(), 'go')).toBe('awaiting_approval');
      expect((await w.park())?.harness_skills_read).toEqual([{ skill: 'travel', declaration: BOOKING }]);
      await w.approveAll();
      await send(w.R2, w.session(), '');

      expect(w.ran.booking).toBe(runs ? 1 : 0);
      expect(await results(w)).toEqual([runs ? 'booking done' : 'Tool call was not run because its tool is not offered']);
    });
  }

  it('a same-name skill whose declaration at the park was different releases nothing', async () => {
    // The parking runtime's travel declares search only, so it does not hold booking back.
    const w = world({ r1Skills: ['travel'], register: true, skillsRoot: ownSkills('search'), r2SkillsRoot: ownSkills('booking') });
    w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]); w.calls(['booking', { q: 'Paris' }]);
    expect(await send(w.R1, w.session(), 'go')).toBe('awaiting_approval');
    await w.approveAll();
    w.calls(['booking', { q: 'again' }]);
    await send(w.R2, w.session(), '');
    await w.approveAll();
    await send(w.R2, w.session(), '').catch(() => undefined);

    expect(w.ran.booking).toBe(0);
  });

  it('the record of a parking run that read a skill declaring two tools holds their sorted names\' digest', async () => {
    const w = world({ r1Skills: ['travel'], register: true, skillsRoot: ownSkills('search, booking, search') });
    w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]); w.calls(['booking', { q: 'Paris' }]);
    expect(await send(w.R1, w.session(), 'go')).toBe('awaiting_approval');
    // The reference's worked example for ["booking","search"].
    expect((await w.park())?.harness_skills_read).toEqual([{ skill: 'travel', declaration: '69562b4a03fd8d1918f9edb5001989814ec612de2789f25a69162ff4c31f53d3' }]);
  });
});
