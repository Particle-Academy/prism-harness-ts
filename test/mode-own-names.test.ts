import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { AgentRuntime, FileSessionStore, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, type LlmResponse } from '../src/index.js';

// Names every plain object answers to without defining them.
const INHERITED = ['constructor', 'toString', '__proto__', 'hasOwnProperty', 'valueOf', 'isPrototypeOf'];

function setup(modes: ModeRegistry) {
  let calls = 0;
  const client = async (): Promise<LlmResponse> => {
    calls++;
    return { text: 'ran', finishReason: 'stop' };
  };
  const directory = mkdtempSync(join(tmpdir(), 'prism-mode-names-'));
  const runtime = new AgentRuntime({ client, tools: new ToolRegistry(), modes });
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory) }, stores: { ephemeral: 'memory', durable: 'files' }, runtime });

  return { runtime, harness, calls: () => calls };
}

async function refusal(promise: Promise<unknown>): Promise<string> {
  try {
    await promise;
  } catch (error) {
    return (error as { code?: string }).code ?? String(error);
  }
  return 'sent';
}

describe('a mode is found only by a name the configuration defines', () => {
  it.each(INHERITED)('a session in mode [%s], which no configuration defines, sends nothing and is refused mode_not_configured', async (name) => {
    const { runtime, harness, calls } = setup(new ModeRegistry({ default: 'chat', modes: { chat: { max_steps: 2 } } }));
    const session = harness.for({ type: 'User', id: 1 }).session('scope');
    await session.usingMode(name);

    expect(await refusal(runtime.send(session, 'hello'))).toBe('mode_not_configured');
    expect(calls()).toBe(0);
  });

  it('a session in a mode the configuration defines still sends', async () => {
    const { runtime, harness, calls } = setup(new ModeRegistry({ default: 'chat', modes: { chat: { max_steps: 2 } } }));
    const session = harness.for({ type: 'User', id: 1 }).session('scope');
    await session.usingMode('chat');

    expect((await runtime.send(session, 'hello')).text).toBe('ran');
    expect(calls()).toBe(1);
  });

  it('an agent no configuration defines, whatever its name, has no modes: a send is refused mode_not_configured', async () => {
    for (const agent of ['ghost', 'constructor']) {
      const { runtime, harness, calls } = setup(new ModeRegistry({ default: 'chat', modes: { chat: { max_steps: 2 } }, agents: { support: { modes: { chat: { max_steps: 2 } } } } }));
      const session = harness.forAgent(agent).for({ type: 'User', id: 1 }).session('scope');
      await session.usingMode('chat');

      expect(await refusal(runtime.send(session, 'hello'))).toBe('mode_not_configured');
      expect(calls()).toBe(0);
    }
  });

  it.each(INHERITED)('a subagent whose mode is [%s], which no configuration defines, makes its parent mode malformed', async (name) => {
    const modes = new ModeRegistry({ default: 'plan', modes: { plan: { max_steps: 2, subagents: { helper: { mode: name } } } } });
    const { runtime, harness, calls } = setup(modes);
    const session = harness.for({ type: 'User', id: 1 }).session('scope');
    await session.usingMode('plan');

    expect(await refusal(runtime.send(session, 'hello'))).toBe('mode_malformed');
    expect(calls()).toBe(0);
  });
});
