import { mkdtemp, open, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, expect, it, vi } from 'vitest';
import { FileSessionStore } from '../src/index.js';

/** The system takes a write to a thread log only in part, as on a disk that runs full. Judged by the answer to the caller and by what a new store reads. */
const dirs: string[] = [];
afterEach(async () => { vi.restoreAllMocks(); for (const dir of dirs.splice(0)) await rm(dir, { recursive: true, force: true }); });

/** Every write to an open file takes at most half of what it is given; after `parts` of them there is no room left: an error, or, when `silent`, a write that takes nothing. */
async function inParts(directory: string, parts: number, silent = false): Promise<void> {
  const file = await open(join(directory, 'probe'), 'w');
  const prototype = Object.getPrototypeOf(file) as { write: (data: string | Buffer, offset?: number | null, length?: number | null) => Promise<{ bytesWritten: number }> };
  await file.close();
  const write = prototype.write;
  let left = parts;
  vi.spyOn(prototype, 'write').mockImplementation(async function (this: unknown, data, offset) {
    if (left === 0 && silent) return { bytesWritten: 0 };
    if (left === 0) throw Object.assign(new Error('no space left on device'), { code: 'ENOSPC' });
    left -= 1;
    const bytes = Buffer.from(data as string).subarray(offset ?? 0);
    return await write.call(this, bytes, 0, Math.ceil(bytes.length / 2));
  });
}

async function setup(): Promise<string> {
  const directory = await mkdtemp(join(tmpdir(), 'prism-log-parts-'));
  dirs.push(directory);
  await new FileSessionStore(directory).appendLog('chat', [{ n: 1 }]);
  return directory;
}
const ENTRY = { approved: false, reason: 'not this one, please' };

it('an entry the system takes in parts is stored whole', async () => {
  const directory = await setup();
  await inParts(directory, 100);
  await new FileSessionStore(directory).appendLog('chat', [ENTRY]);
  vi.restoreAllMocks();
  expect(await new FileSessionStore(directory).readLog('chat')).toEqual([{ n: 1 }, ENTRY]);
});

it('an entry of which only a part fits is an error for the caller, and the entries before it stay', async () => {
  const directory = await setup();
  await inParts(directory, 1);
  const answer = await new FileSessionStore(directory).appendLog('chat', [ENTRY]).then(() => 'stored', (error: { code?: unknown }) => error.code);
  vi.restoreAllMocks();
  await new FileSessionStore(directory).appendLog('chat', [{ n: 2 }]);
  expect({ answer, entries: await new FileSessionStore(directory).readLog('chat') }).toEqual({ answer: 'ENOSPC', entries: [{ n: 1 }, { n: 2 }] });
});

it('a write that takes nothing is an error for the caller and is not tried for ever, and the entries before it stay', async () => {
  const directory = await setup();
  await inParts(directory, 1, true);
  const answer = await new FileSessionStore(directory).appendLog('chat', [ENTRY]).then(() => 'stored', () => 'an error');
  vi.restoreAllMocks();
  await new FileSessionStore(directory).appendLog('chat', [{ n: 2 }]);
  expect({ answer, entries: await new FileSessionStore(directory).readLog('chat') }).toEqual({ answer: 'an error', entries: [{ n: 1 }, { n: 2 }] });
});
