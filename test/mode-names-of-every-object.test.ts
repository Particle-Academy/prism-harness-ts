import { describe, expect, it } from 'vitest';
import type { JsonObject } from '../src/index.js';
import { AgentRuntime, HarnessError, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry } from '../src/index.js';

/**
 * Names that every object answers to are no modes unless the application configured them. Judged by the error, by what
 * the model was asked and by what ran. Offline.
 */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const NAMES = ['constructor', 'toString', '__proto__', 'hasOwnProperty'];
const open = { system_prompt: 'S', tools: ['pay'], max_steps: 5 };
const REFUSED = { error: 'mode_not_configured', asked: 0, ran: [] };
const RAN = { error: null, asked: 2, ran: ['pay'] };

/** One session with one tool that needs nobody; the model calls it once. `widening` lets the caller name tools the mode does not have. */
function app({ agent = null, widening = false }: { agent?: string | null; widening?: boolean } = {}) {
  const durable = new Durable(), memory = new MemorySessionStore();
  const harness = new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } });
  const session = harness.forAgent(agent).for({ type: 'User', id: 1 }).session('chat');
  const ran: string[] = [];
  let asked = 0;
  const tools = new ToolRegistry();
  // A named agent has tools of its own: it does not see those of the others.
  for (const toolset of [tools, tools.forAgent('bot')]) toolset.register({ name: 'pay', handle: () => { ran.push('pay'); return 'paid'; } }, 'app.bot');
  const runtime = new AgentRuntime({
    client: async () => {
      asked += 1;
      return asked === 1 ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'pay', arguments: {} }] } : { text: 'done', finishReason: 'stop' };
    },
    tools,
    modes: new ModeRegistry({ default: 'open', modes: { open, other: open }, agents: { bot: { owner: 'app.bot', default: 'open', modes: { open, other: open } } } }),
    ...(widening ? { allowLegacyToolListWidening: true } : {}),
  });
  return {
    session,
    store: async (mode: string): Promise<void> => { await durable.put(`${session.key()}:mode`, { mode } as JsonObject); },
    turn: async (tools?: string[]) => {
      let error: unknown = null;
      try { await runtime.send(session, 'go', tools); } catch (thrown) { error = thrown instanceof HarnessError ? thrown.code : String(thrown); }
      return { error, asked, ran };
    },
  };
}

describe.each(NAMES)('a mode named %s that is not configured', (name) => {
  it('chosen by the application: the turn is refused before the model is asked', async () => {
    const r = app();
    await r.session.usingMode(name);
    expect(await r.turn()).toEqual(REFUSED);
  });

  it('in the stored entry: the turn is refused before the model is asked', async () => {
    const r = app();
    await r.store(name);
    expect(await r.turn()).toEqual(REFUSED);
  });

  it("for a named agent with modes of its own: the turn is refused before the model is asked", async () => {
    const r = app({ agent: 'bot' });
    await r.session.usingMode(name);
    expect(await r.turn()).toEqual(REFUSED);
  });

  it('where the caller may name tools the mode does not have: no tool runs', async () => {
    const r = app({ widening: true });
    await r.session.usingMode(name);
    expect(await r.turn(['pay'])).toEqual(REFUSED);
  });
});

it('control: a configured mode runs its tool, chosen by the application, for a named agent, and with a list of the caller', async () => {
  const turns = [];
  for (const [options, tools] of [[{}, undefined], [{ agent: 'bot' }, undefined], [{ widening: true }, ['pay']]] as const) {
    const r = app(options);
    await r.session.usingMode('other');
    turns.push(await r.turn(tools === undefined ? undefined : [...tools]));
  }
  expect(turns).toEqual([RAN, RAN, RAN]);
});

it('a named agent called constructor has no modes of its own unless they are configured', async () => {
  expect(await app({ agent: 'constructor' }).turn()).toEqual(REFUSED);
});

it('a subagent whose mode is named toString and not configured: its parent mode is refused', () => {
  const modes = new ModeRegistry({ default: 'parent', modes: { parent: { ...open, subagents: { helper: { mode: 'toString' } } } } });
  let code: unknown = null;
  try { modes.resolve('parent'); } catch (error) { code = (error as HarnessError).code; }
  expect(code).toBe('mode_malformed');
});

it.each(NAMES)('a mode registered under the name %s is that mode, and is listed', (name) => {
  const modes = new ModeRegistry({ default: 'open', modes: { open } }).register(name, { ...open, system_prompt: 'registered' });
  expect({ names: modes.names(), prompt: modes.resolve(name).systemPrompt }).toEqual({ names: ['open', name], prompt: 'registered' });
});
