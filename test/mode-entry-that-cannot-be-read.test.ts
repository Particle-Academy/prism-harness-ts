import { createHash } from 'node:crypto';
import { mkdtemp, readFile, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { JsonObject, Session } from '../src/index.js';
import { AgentRuntime, FileSessionStore, HarnessError, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry } from '../src/index.js';

/** The file of a session's mode is valid JSON and holds no payload the store can give back. The short-lived state is gone. Judged by what ran and by who is asked. Offline. */
async function app() {
  const directory = await mkdtemp(join(tmpdir(), 'prism-mode-entry-'));
  const memory = new MemorySessionStore();
  const open = (): Session => new PrismHarness({ drivers: { m: () => memory, d: () => new FileSessionStore(directory) }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const key = `${open().key()}:mode`;
  const file = join(directory, `${createHash('sha256').update(key).digest('hex').slice(0, 32)}.json`);
  const ran: string[] = [];
  const during: { act: (() => Promise<unknown>) | null } = { act: null };
  const mode = (requires_approval: string[]) => ({ system_prompt: 'S', tools: ['first', 'pay'], max_steps: 6, requires_approval });
  const tools = new ToolRegistry();
  for (const name of ['first', 'pay']) tools.register({ name, handle: async () => { ran.push(name); const act = during.act; during.act = null; await act?.(); return `${name} done`; } });
  let asked = 0;
  const runtime = new AgentRuntime({
    client: async () => { asked += 1; return asked > 1 ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls: ['first', 'pay'].map((name, at) => ({ id: `c${at + 1}`, name, arguments: {} })) }; },
    tools, modes: new ModeRegistry({ default: 'open', modes: { open: mode([]), asking: mode(['first', 'pay']) } }),
  });
  return {
    open, file, key, ran, during,
    lose: async (): Promise<void> => { await memory.forget(`${open().key()}:ephemeral`); },
    damage: async (rest: JsonObject): Promise<void> => { await writeFile(file, JSON.stringify({ key, expires_at: null, ...rest }), 'utf8'); },
    send: async (): Promise<{ error: unknown; waits: number }> => {
      try { return { error: null, waits: (await runtime.send(open(), 'go')).pendingApprovals.length }; } catch (error) { return { error: error instanceof HarnessError ? error.code : error, waits: 0 }; }
    },
  };
}

const DAMAGES: [string, JsonObject][] = [['is missing', {}], ['is null', { payload: null }], ['is a number', { payload: 7 }], ['is a list', { payload: ['asking'] }]];

describe.each(DAMAGES)('the payload of the stored mode %s', (_what, rest) => {
  it('before a turn: the turn is refused and nothing runs', async () => {
    const r = await app();
    await r.open().usingMode('asking');
    await r.lose();
    await r.damage(rest);
    expect({ ...await r.send(), ran: r.ran }).toEqual({ error: 'unmappable_content', waits: 0, ran: [] });
  });

  it('during a run, after a switch: the next call does not run, and the run ends with that error', async () => {
    const r = await app();
    await r.open().usingMode('open');
    r.during.act = async () => { await r.open().usingMode('asking'); await r.lose(); await r.damage(rest); };
    expect({ ...await r.send(), ran: r.ran }).toEqual({ error: 'unmappable_content', waits: 0, ran: ['first'] });
  });
});

it('control: no stored mode gives the default mode, and both calls run', async () => {
  const r = await app();
  expect({ ...await r.send(), ran: r.ran }).toEqual({ error: null, waits: 0, ran: ['first', 'pay'] });
});

it('control: a mode chosen after such an entry counts again, and its file can be read', async () => {
  const r = await app();
  await r.damage({ payload: null });
  await r.open().usingMode('asking');
  expect({ ...await r.send(), ran: r.ran }).toEqual({ error: null, waits: 2, ran: [] });
  expect((JSON.parse(await readFile(r.file, 'utf8')) as JsonObject).payload).toEqual({ mode: 'asking' });
});
