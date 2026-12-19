import { linkSync, mkdtempSync, readFileSync, readdirSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';

// A store's temporary files are never written through a link, and a file
// planted where the store will write its temporary is neither written into nor
// replaced: the file a link points at, and a planted file, keep their bytes.
// The names are made predictable here (a fixed clock and a fixed random id) so
// the link can be planted at them; the check reads only the outside file's bytes.

const FIXED_UUID = '00000000-0000-4000-8000-000000000000';
vi.mock('node:crypto', async (original) => {
  const actual = await original<typeof import('node:crypto')>();
  return { ...actual, randomUUID: () => FIXED_UUID };
});

const { FileSessionStore } = await import('../src/index.js');
const NOW = 1234567890123;
const VICTIM = 'VICTIM';

function linksAllowed(): boolean {
  const root = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'templink-probe-'));
  try {
    symlinkSync(join(root, 'nowhere'), join(root, 'link'));
    return true;
  } catch {
    return false;
  }
}

afterEach(() => { vi.restoreAllMocks(); });

describe.skipIf(!linksAllowed())('a store temporary that is a link is not written through', () => {
  it('a document write leaves the file a link at its temporary name points at whole', async () => {
    const root = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'templink-'));
    const directory = join(root, 'store');
    const outside = join(root, 'outside.txt');
    writeFileSync(outside, VICTIM);
    const store = new FileSessionStore(directory);
    await store.put('k', { a: 1 });
    const target = readdirSync(directory).find((file) => file.endsWith('.json') && !file.endsWith('.index.json'))!;
    vi.spyOn(Date, 'now').mockReturnValue(NOW);
    // Every name the temporary could have under this clock and id.
    for (const name of [`${target}.${process.pid}.${NOW}.tmp`, `${target}.${FIXED_UUID}.tmp`]) symlinkSync(outside, join(directory, name));
    await store.put('k', { secret: 'PAYLOAD' }).catch(() => undefined);
    expect(readFileSync(outside, 'utf8')).toBe(VICTIM);
  });

  it('a lock release leaves the file a link at its release temporary points at whole', async () => {
    const root = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'templink-'));
    const directory = join(root, 'store');
    const outside = join(root, 'outside.txt');
    writeFileSync(outside, VICTIM);
    const store = new FileSessionStore(directory);
    await store.put('k', { a: 1 });
    await store.withLock('k', () => {
      // The lock directory holds this owner's record, named by its nonce.
      const lockDirectory = readdirSync(directory).find((file) => file.endsWith('.lock'))!;
      for (const file of readdirSync(join(directory, lockDirectory))) {
        const owner = /^owner-(.+)\.json$/.exec(file);
        if (owner !== null) symlinkSync(outside, join(directory, lockDirectory, `owner-${owner[1]}.release.tmp`));
      }
    }).catch(() => undefined);
    expect(readFileSync(outside, 'utf8')).toBe(VICTIM);
    // The lock is still released: its directory is gone.
    expect(readdirSync(directory).some((file) => file.endsWith('.lock'))).toBe(false);
  });

  it('a document write neither writes into nor replaces a file planted at its temporary name', async () => {
    const root = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'templink-'));
    const directory = join(root, 'store');
    const store = new FileSessionStore(directory);
    await store.put('k', { a: 1 });
    const target = readdirSync(directory).find((file) => file.endsWith('.json') && !file.endsWith('.index.json'))!;
    vi.spyOn(Date, 'now').mockReturnValue(NOW);
    const planted = [`${target}.${process.pid}.${NOW}.tmp`, `${target}.${FIXED_UUID}.tmp`].map((name) => join(directory, name));
    for (const path of planted) writeFileSync(path, VICTIM);
    await store.put('k', { secret: 'PAYLOAD' }).catch(() => undefined);
    for (const path of planted) expect(readFileSync(path, 'utf8')).toBe(VICTIM);
  });

  it('a lock release does not write into a file planted, as a second name of another file, at its release temporary', async () => {
    const root = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'templink-'));
    const directory = join(root, 'store');
    const outside = join(root, 'outside.txt');
    writeFileSync(outside, VICTIM);
    const store = new FileSessionStore(directory);
    await store.put('k', { a: 1 });
    await store.withLock('k', () => {
      const lockDirectory = readdirSync(directory).find((file) => file.endsWith('.lock'))!;
      for (const file of readdirSync(join(directory, lockDirectory))) {
        const owner = /^owner-(.+)\.json$/.exec(file);
        if (owner !== null) linkSync(outside, join(directory, lockDirectory, `owner-${owner[1]}.release.tmp`));
      }
    }).catch(() => undefined);
    expect(readFileSync(outside, 'utf8')).toBe(VICTIM);
    // The lock is still released: its directory is gone.
    expect(readdirSync(directory).some((file) => file.endsWith('.lock'))).toBe(false);
  });
});
