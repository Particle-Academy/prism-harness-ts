import { mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { FileSessionStore, MemorySessionStore, type SessionStore } from '../src/index.js';

// A caller that gives up waiting for a lock never frees a lock it does not
// hold: while the holder runs, every later caller still waits for it (and is
// refused session_locked once its own wait runs out), and the next caller
// after the holder releases gets the lock at once.

const codeOf = (error: unknown): string => (error as { code?: string } | null)?.code ?? String(error);

const stores: [string, () => Promise<SessionStore>][] = [
  ['memory', async () => new MemorySessionStore()],
  ['file', async () => new FileSessionStore(await mkdtemp(join(tmpdir(), 'prism-lock-waiter-')))],
];

describe.each(stores)('a timed-out waiter (%s store)', (_name, make) => {
  it('never frees the lock the holder still has: a later caller is refused too, and runs nothing', async () => {
    const store = await make();
    const log: string[] = [];
    let release!: () => void;
    const holding = new Promise<void>((resolve) => { release = resolve; });
    let entered!: () => void;
    const inside = new Promise<void>((resolve) => { entered = resolve; });
    const a = store.withLock('k', async () => { log.push('A in'); entered(); await holding; log.push('A out'); }, 10, 0);
    await inside;

    const b = await store.withLock('k', async () => { log.push('B ran'); }, 10, 0).then(() => 'ran', codeOf);
    const c = await store.withLock('k', async () => { log.push('C ran'); }, 10, 0).then(() => 'ran', codeOf);

    expect(b).toBe('session_locked');
    expect(c).toBe('session_locked');
    expect(log).toEqual(['A in']);

    // A waiter with time to spare runs only once the holder released.
    const d = store.withLock('k', async () => { log.push('D ran'); }, 10, 5);
    await new Promise((resolve) => { setTimeout(resolve, 50); });
    expect(log).toEqual(['A in']);
    release();
    await a;
    await d;
    expect(log).toEqual(['A in', 'A out', 'D ran']);

    // And the lock is free afterwards.
    expect(await store.withLock('k', async () => 'E ran', 10, 0)).toBe('E ran');
  });
});
