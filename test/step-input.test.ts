import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  FileSessionStore,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  SkillRegistry,
  ToolRegistry,
  recordApproval,
  type AgentResponse,
  type HarnessEvent,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// G-391.4: skills bringing authorised tools mid-turn (B) — the TS port of the
// reference's StepInputTest. Every test drives the public runtime API
// (send / streamSteps / sendStructured) with a scripted model client.

const SKILLS = join(fileURLToPath(new URL('.', import.meta.url)), 'fixtures', 'g391-skills');
const TOOLS = ['search', 'weather', 'booking', 'shell'] as const;
type Path = 'send' | 'streamSteps' | 'sendStructured';
const PATHS: Path[] = ['send', 'streamSteps', 'sendStructured'];
const SCHEMA: JsonObject = { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };

interface WorldOptions {
  tools?: string[];
  requiresApproval?: string[];
  skills?: string[];
  skillRegistry?: boolean;
}

function world(options: WorldOptions = {}) {
  const ran: Record<string, number> = Object.fromEntries(TOOLS.map((name) => [name, 0]));
  const offers: string[][] = [];
  const requests: LlmRequest[] = [];
  const queue: LlmResponse[] = [];
  const events: HarnessEvent[] = [];
  const harnessEvents = new HarnessEvents();
  harnessEvents.listen((event) => { events.push(event); });
  const stores = { ephemeral: new MemorySessionStore(), durable: new FileSessionStore(mkdtempSync(join(tmpdir(), 'prism-g3914-'))) };
  const harness = new PrismHarness({ drivers: { e: () => stores.ephemeral, d: () => stores.durable }, stores: { ephemeral: 'e', durable: 'd' } });
  const client = async (request: LlmRequest): Promise<LlmResponse> => {
    requests.push(request);
    offers.push(request.tools.map((tool) => tool.name));
    const next = queue.shift();
    if (next === undefined) throw new Error('Unexpected extra model call');
    return next;
  };
  const runtime = (): AgentRuntime => {
    const registry = new ToolRegistry();
    for (const name of TOOLS) registry.register({ name, description: `The ${name} tool.`, handle: () => { ran[name]! += 1; return `${name} done`; } });
    return new AgentRuntime({
      client,
      tools: registry,
      events: harnessEvents,
      modes: new ModeRegistry({ default: 'chat', modes: { chat: {
        system_prompt: 'Be brief.',
        tools: options.tools ?? ['search', 'weather'],
        requires_approval: options.requiresApproval ?? [],
        skills: options.skills ?? [],
        max_steps: 6,
      } } }),
      ...(options.skillRegistry === false ? {} : { skills: new SkillRegistry(SKILLS) }),
    } as ConstructorParameters<typeof AgentRuntime>[0]);
  };
  const session = async (): Promise<Session> => {
    const live = harness.for({ type: 'User', id: 'ada' }).session('chat');
    await live.usingMode('chat'); await live.usingProvider('synthetic'); await live.usingModel('offline');
    return live;
  };
  const calls = (...list: [string, JsonObject][]): void => {
    queue.push({ text: '', finishReason: 'tool_calls', toolCalls: list.map(([name, args], index) => ({ id: `call_${offers.length + queue.length}_${index}`, name, arguments: args })) });
  };
  const text = (value: string): void => {
    queue.push({ text: value, finishReason: 'stop', structured: { ok: true } });
  };
  const turn = async (path: Path, prompt = 'go', toolNames?: string[], live?: Session): Promise<AgentResponse> => {
    const target = live ?? await session();
    if (path === 'send') return await runtime().send(target, prompt, toolNames);
    if (path === 'sendStructured') return await runtime().sendStructured(target, prompt, SCHEMA, toolNames);
    const steps = runtime().streamSteps(target, prompt, toolNames);
    for (;;) {
      const next = await steps.next();
      if (next.done === true) return next.value;
    }
  };
  const activated = () => events.filter((event) => (event.type as string) === 'tools.activated') as unknown as { skill: string; names: string[]; runId: string; sessionKey: string }[];

  return { ran, offers, requests, queue, events, runtime, session, calls, text, turn, activated };
}

describe('G-391.4 B: skills bring authorised tools mid-turn', () => {
  it.each(PATHS)('wires mode skills: the prompt carries each SKILL.md and skill_read is offered (%s)', async (path) => {
    const w = world({ skills: ['research'] });
    w.calls(['skill_read', { skill: 'research', path: 'NOTES.md' }]);
    w.text('Done.');

    await w.turn(path);

    expect(w.requests[0]!.systemPrompt).toContain('<skill name="research">');
    expect(w.requests[0]!.systemPrompt).toContain('Be brief.');
    expect(w.offers[0]).toContain('skill_read');
    // The read's result is the file, returned to the model.
    expect(JSON.stringify(w.requests[1]!.messages)).toContain('Use the weather tool.');
  });

  it('offers no skill_read and leaves the prompt alone for a mode without skills', async () => {
    const w = world();
    w.text('Done.');

    await w.turn('send');

    expect(w.offers[0]).toEqual(['search', 'weather']);
    expect(w.requests[0]!.systemPrompt).toBe('Be brief.');
  });

  it.each(PATHS)('holds a skill\'s declared tools back until the skill is read, then offers them (%s)', async (path) => {
    const w = world({ skills: ['research'] });
    w.calls(['skill_read', { skill: 'research', path: 'NOTES.md' }]);
    w.calls(['weather', { query: 'Paris' }]);
    w.text('Sunny.');

    await w.turn(path);

    expect(w.offers[0]).not.toContain('weather');
    expect(w.offers[0]).toEqual(expect.arrayContaining(['search', 'skill_read']));
    expect(w.offers[1]).toContain('weather');
    expect(w.ran.weather).toBe(1);
    const activated = w.activated();
    expect(activated).toHaveLength(1);
    expect(activated[0]!.skill).toBe('research');
    expect(activated[0]!.names).toEqual(['weather']);
  });

  it.each(PATHS)('never lets a skill bring in a tool the run was not authorised to offer (%s)', async (path) => {
    // The hostile skill declares shell (registered, outside the mode), a
    // padded name, look-alikes (Cyrillic е, a zero-width space, a NBSP) and
    // skill_read itself.
    const w = world({ skills: ['research', 'hostile'] });
    w.calls(['skill_read', { skill: 'hostile', path: 'NOTES.md' }]);
    w.calls(['search', { query: 'id' }]);
    w.text('Done.');

    await w.turn(path);

    for (const offer of w.offers) {
      expect(offer).not.toContain('shell');
      expect(offer).not.toContain('weather');
      expect(offer).toContain('skill_read');
    }
    expect(w.offers).toHaveLength(3);
    expect(w.ran.shell).toBe(0);
    expect(w.activated()).toEqual([]);
  });

  it('never activates a tool the caller narrowed away', async () => {
    const w = world({ skills: ['research'] });
    w.calls(['skill_read', { skill: 'research', path: 'NOTES.md' }]);
    w.text('Done.');

    await w.turn('send', 'go', ['search']);

    expect(w.offers[0]).not.toContain('weather');
    expect(w.offers[1]).not.toContain('weather');
    expect(w.activated()).toEqual([]);
  });

  it('activates nothing on a failed read, or a read of a skill outside the mode', async () => {
    const w = world({ tools: ['search', 'weather', 'booking'], skills: ['research'] });
    w.calls(['skill_read', { skill: 'research', path: '../travel/NOTES.md' }], ['skill_read', { skill: 'research', path: 'MISSING.md' }]);
    w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]);
    w.text('Done.');

    await w.turn('send');

    expect(w.offers[1]).not.toContain('weather');
    expect(w.offers[2]).not.toContain('weather');
    expect(w.offers[2]).not.toContain('booking');
    expect(w.activated()).toEqual([]);
  });

  it('activates nothing from a skill read outside any run', async () => {
    const skills = new SkillRegistry(SKILLS);
    // A host calling the reader itself: no run's tool is executing.
    expect(await skills.readerTool(['research']).handle({ skill: 'research', path: 'NOTES.md' })).toContain('weather');
    const w = world({ skills: ['research'] });
    w.text('Done.');

    await w.turn('send');

    expect(w.offers[0]).not.toContain('weather');
    expect(w.activated()).toEqual([]);
  });

  it('parks an activated gated tool, and the resume offers exactly that step\'s set', async () => {
    const w = world({ tools: ['search', 'weather', 'booking'], requiresApproval: ['booking'], skills: ['research', 'travel'] });
    w.calls(['skill_read', { skill: 'travel', path: 'NOTES.md' }]);
    w.calls(['booking', { query: 'Paris' }]);
    w.text('Booked.');

    const parked = await w.turn('send');

    expect(parked.finishReason).toBe('awaiting_approval');
    expect(w.offers[0]).not.toContain('booking');
    expect(w.offers[1]).toContain('booking');
    // Two skills, one read: only its tools came in.
    expect(w.offers[1]).not.toContain('weather');
    expect(w.ran.booking).toBe(0);
    // The stored offer beside the approval is the step's, activation included.
    const live = await w.session();
    const rows = await live.thread().messages();
    const stored = rows.map((row) => row.message.harness_tool_names).filter((names) => names !== undefined).at(-1) as string[];
    expect(stored).toContain('booking');
    expect(stored).not.toContain('weather');

    // Resumed by a fresh runtime: the same set, and the approved call runs once.
    await recordApproval(live, parked.pendingApprovals[0]!.id, true);
    const done = await w.runtime().send(await w.session(), '');

    expect(done.text).toBe('Booked.');
    expect(w.ran.booking).toBe(1);
    expect(w.offers[2]).toContain('booking');
    expect(w.offers[2]).not.toContain('weather');
  });

  it('a gated skill_read nobody approved activates nothing', async () => {
    const w = world({ skills: ['research'], requiresApproval: ['skill_read'] });
    w.calls(['skill_read', { skill: 'research', path: 'NOTES.md' }]);

    const parked = await w.turn('send');

    expect(parked.finishReason).toBe('awaiting_approval');
    expect(w.activated()).toEqual([]);

    // Denied: still nothing, and the resume still holds weather back.
    const live = await w.session();
    await recordApproval(live, parked.pendingApprovals[0]!.id, false);
    w.text('Fine.');
    await w.runtime().send(await w.session(), '');

    expect(w.offers.at(-1)).not.toContain('weather');
    expect(w.activated()).toEqual([]);
  });
});
