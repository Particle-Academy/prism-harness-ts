import { mkdtemp, readdir } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { JsonObject, Session } from '../src/index.js';
import { FileSessionStore, MemorySessionStore, PrismHarness } from '../src/index.js';

/** usingMode() and forget() with files as the durable store. Judged by what a new process reads: the mode, the stored entry, the conversation, and the locks left behind. */
async function app(ephemeral: 'memory' | 'files', agent: string | null) {
  const directory = await mkdtemp(join(tmpdir(), 'prism-harness-mode-'));
  /** A session as another process opens it: its own stores, nothing in memory. */
  const open = (): Session => {
    const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory) }, stores: { ephemeral, durable: 'files' } });
    return (agent === null ? harness : harness.forAgent(agent)).for({ type: 'User', id: 1 }).session('chat');
  };
  const left = async (): Promise<{ mode: string | null; entry: JsonObject | null; messages: number; locks: string[] }> => {
    const session = open();
    return {
      mode: await session.mode(),
      entry: await new FileSessionStore(directory).get(`${session.key()}:mode`),
      messages: await session.thread().count(),
      locks: (await readdir(directory)).filter((name) => name.includes('.lock')),
    };
  };
  return { open, left };
}

const WIRINGS: [string, 'memory' | 'files', string | null][] = [
  ['the short-lived half in memory', 'memory', null],
  ['both halves in files', 'files', null],
  ['a named agent, whose session lock is a file lock', 'memory', 'support'],
];
const PLACES: [string, (session: Session, act: (live: Session) => Promise<unknown>) => Promise<unknown>][] = [
  ['outside session.lock()', async (session, act) => await act(session)],
  ['inside session.lock()', async (session, act) => await session.lock(act)],
];

describe.each(WIRINGS)('files as the durable store, %s', (_wiring, ephemeral, agent) => {
  it.each(PLACES)('usingMode() %s is what a new process reads', async (_place, within) => {
    const r = await app(ephemeral, agent);
    const session = r.open();
    await session.thread().record([{ type: 'user', content: 'hello' }]);
    await within(session, async (live) => await live.usingMode('careful'));
    expect(await r.left()).toEqual({ mode: 'careful', entry: { mode: 'careful' }, messages: 1, locks: [] });
  });

  it.each(PLACES)('forget() %s leaves the conversation and no mode', async (_place, within) => {
    const r = await app(ephemeral, agent);
    const session = r.open();
    await session.thread().record([{ type: 'user', content: 'hello' }]);
    await session.usingMode('careful');
    const before = (await r.left()).mode;
    await within(session, async (live) => await live.forget());
    expect({ before, after: await r.left() }).toEqual({ before: 'careful', after: { mode: null, entry: { mode: null, forgotten: true }, messages: 1, locks: [] } });
  });
});
