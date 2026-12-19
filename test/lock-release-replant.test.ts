import { linkSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';

// A lock release whose temporary name is taken again between the store
// clearing it and creating it (a writer racing the release) fails closed: the
// release errors, it is not tried again, and the lock is held until it would
// be anyway. The planted file is never written through. The checks read the
// outside file's bytes, how many times the release cleared its name, and
// whether the lock can be taken.

const race = vi.hoisted(() => ({ plant: null as string | null, clears: 0 }));
vi.mock('node:fs/promises', async (original) => {
  const actual = await original<typeof import('node:fs/promises')>();
  return {
    ...actual,
    unlink: async (...args: Parameters<typeof actual.unlink>) => {
      const path = String(args[0]);
      const result = await actual.unlink(...args).catch((error: unknown) => { if ((error as { code?: string }).code !== 'ENOENT') throw error; });
      if (path.endsWith('.release.tmp')) {
        race.clears++;
        // Re-planted the moment the store has cleared the name: a second name of the outside file.
        if (race.plant !== null) linkSync(race.plant, path);
      }
      return result;
    },
  };
});

const { FileSessionStore, HarnessError } = await import('../src/index.js');

describe('a lock release whose temporary is planted again after it is cleared', () => {
  it('fails closed: the release errors once, is not retried, writes nothing through, and the lock stays held', async () => {
    const root = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'replant-'));
    const directory = join(root, 'store');
    const outside = join(root, 'outside.txt');
    writeFileSync(outside, 'VICTIM');
    const store = new FileSessionStore(directory);
    race.plant = outside;
    race.clears = 0;
    const first = await store.withLock('k', () => 'ran', 60, 0).then(() => null, (error: unknown) => error);
    race.plant = null;
    expect(first).not.toBeNull();
    expect(readFileSync(outside, 'utf8')).toBe('VICTIM');
    const cleared = race.clears;

    // The next lock of the same key is refused as held, and the failed release is not run again.
    const second = await store.withLock('k', () => 'ran', 60, 0).then(() => null, (error: unknown) => error);
    expect(second).toBeInstanceOf(HarnessError);
    expect((second as InstanceType<typeof HarnessError>).code).toBe('session_locked');
    expect(race.clears).toBe(cleared);
    expect(readFileSync(outside, 'utf8')).toBe('VICTIM');
  });

  it('control: a release with nothing planted releases the lock', async () => {
    const root = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'replant-'));
    const store = new FileSessionStore(join(root, 'store'));
    race.plant = null;
    expect(await store.withLock('k', () => 'ran', 60, 0)).toBe('ran');
    expect(await store.withLock('k', () => 'again', 60, 0)).toBe('again');
  });
});
