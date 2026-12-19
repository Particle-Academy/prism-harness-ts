import { constants, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

// A store file that is a link is never followed: the bytes the link points at
// are neither read as the thread nor written to. The check is on those bytes.
// Where the platform has no way to refuse a link at open, or this process may
// not make one, the case does not run.

const { FileSessionStore } = await import('../src/index.js');

function linkAllowed(directory: string): boolean {
  if (constants.O_NOFOLLOW === undefined) return false;
  try {
    symlinkSync(join(directory, 'nowhere'), join(directory, 'probe-link'));
    rmSync(join(directory, 'probe-link'));
    return true;
  } catch {
    return false;
  }
}

const scratch = mkdtempSync(join(tmpdir(), 'hts-nofollow-'));
const available = linkAllowed(scratch);
const OUTSIDE = '{"payload":{"outside":true},"role":"user","content":"outside"}\n';

/** A store whose files for `key` exist, then the named one replaced by a link to `outside`. */
async function linkedStore(kind: 'log' | 'document'): Promise<{ store: InstanceType<typeof FileSessionStore>; outside: string }> {
  const root = mkdtempSync(join(scratch, 'case-'));
  const directory = join(root, 'store');
  const outside = join(root, 'outside.txt');
  writeFileSync(outside, OUTSIDE);
  const store = new FileSessionStore(directory);
  await store.appendLog('k', [{ role: 'user', content: 'mine' }]);
  await store.put('k', { mine: true });
  const before = new Set(readdirSync(directory));
  const name = [...before].find((file) => kind === 'log' ? file.endsWith('.jsonl') : file.endsWith('.json') && !file.endsWith('.index.json'));
  if (name === undefined) throw new Error(`no ${kind} file was written`);
  rmSync(join(directory, name));
  for (const file of before) if (file.startsWith(name) && file !== name) rmSync(join(directory, file), { force: true });
  symlinkSync(outside, join(directory, name));
  return { store: new FileSessionStore(directory), outside };
}

describe.skipIf(!available)('a store file that is a link is not followed', () => {
  it('an append does not write through a log that is a link', async () => {
    const { store, outside } = await linkedStore('log');
    await expect(store.appendLog('k', [{ role: 'user', content: 'appended' }])).rejects.toThrow();
    expect(readFileSync(outside, 'utf8')).toBe(OUTSIDE);
  });

  it('a read does not return the rows of the file a log link points at', async () => {
    const { store } = await linkedStore('log');
    const rows = await store.readLog('k').catch(() => 'refused');
    expect(rows).toBe('refused');
  });

  it('the length of a log that is a link is not counted from the file it points at', async () => {
    const { store } = await linkedStore('log');
    const length = await store.logLength('k').catch(() => 'refused');
    expect(length).toBe('refused');
  });

  it('clearing a log that is a link leaves the file it points at whole', async () => {
    const { store, outside } = await linkedStore('log');
    await store.clearLog('k').catch(() => undefined);
    expect(readFileSync(outside, 'utf8')).toBe(OUTSIDE);
  });

  it('a stored document that is a link is not read', async () => {
    const { store } = await linkedStore('document');
    const document = await store.get('k').catch(() => 'refused');
    expect(document).toBe('refused');
  });
});
