import { appendFileSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';

// A write may take fewer bytes than it was given. The log must hold every
// entry appended, or the append must fail: never a batch cut short in silence.

let shortWrites = 0;
let failAfterShort = false;
// When set, the failing write first finds these bytes added past its own by
// another writer, as a writer whose lock lapsed would add them.
let foreignLine: string | null = null;
let throwNext = false;
vi.mock('node:fs/promises', async (original) => {
  const actual = await original<typeof import('node:fs/promises')>();
  return {
    ...actual,
    open: async (...args: Parameters<typeof actual.open>) => {
      const handle = await actual.open(...args);
      const path = String(args[0]);
      const write = handle.write.bind(handle) as (...a: unknown[]) => Promise<{ bytesWritten: number }>;
      (handle as unknown as { write: unknown }).write = async (data: unknown, ...rest: unknown[]) => {
        if (shortWrites === 0 && throwNext) { throwNext = false; throw Object.assign(new Error('EIO: i/o error, write'), { code: 'EIO' }); }
        if (shortWrites === 0 && failAfterShort) {
          failAfterShort = false;
          if (foreignLine !== null) { appendFileSync(path, foreignLine); foreignLine = null; }
          return { bytesWritten: 0, buffer: data };
        }
        if (shortWrites > 0) {
          shortWrites--;
          // write(string, position, encoding) or write(buffer, offset, length, position).
          const [bytes, position] = typeof data === 'string'
            ? [Buffer.from(data, (typeof rest[1] === 'string' ? rest[1] : 'utf8') as BufferEncoding), rest[0] as number]
            : [Buffer.from(data as Uint8Array).subarray(rest[0] as number, (rest[0] as number) + (rest[1] as number)), rest[2] as number];
          // Takes the bytes up to and including the first newline, as a short write can.
          const cut = bytes.indexOf(0x0a) + 1;
          return write(bytes.subarray(0, cut), 0, cut, position);
        }
        return write(data, ...rest);
      };
      return handle;
    },
  };
});

const { FileSessionStore } = await import('../src/index.js');

describe('a short write to the log', () => {
  it('an append that cannot finish fails and leaves none of its lines', async () => {
    const dir = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'short-'));
    const store = new FileSessionStore(dir);
    await store.appendLog('k', [{ position: 1, message: { type: 'user', content: 'one' } }]);
    shortWrites = 1;
    failAfterShort = true;
    const failed = await store.appendLog('k', [{ position: 2, message: { type: 'user', content: 'two' } }, { position: 3, message: { type: 'user', content: 'three' } }]).then(() => false, () => true);
    expect(failed).toBe(true);
    const file = join(dir, readdirSync(dir).find((name) => name.endsWith('.jsonl'))!);
    expect(readFileSync(file, 'utf8').split('\n').filter((line) => line !== '').map((line) => (JSON.parse(line) as { position: number }).position)).toEqual([1]);
    expect(((await store.readLog('k')) ?? []).map((entry) => entry.position)).toEqual([1]);
  });

  it('an append whose write throws fails and leaves none of its lines', async () => {
    const dir = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'short-'));
    const store = new FileSessionStore(dir);
    await store.appendLog('k', [{ position: 1, message: { type: 'user', content: 'one' } }]);
    shortWrites = 1;
    throwNext = true;
    const failed = await store.appendLog('k', [{ position: 2, message: { type: 'user', content: 'two' } }, { position: 3, message: { type: 'user', content: 'three' } }]).then(() => false, () => true);
    expect(failed).toBe(true);
    const file = join(dir, readdirSync(dir).find((name) => name.endsWith('.jsonl'))!);
    expect(readFileSync(file, 'utf8').split('\n').filter((line) => line !== '').map((line) => (JSON.parse(line) as { position: number }).position)).toEqual([1]);
  });

  it('a failed append does not cut bytes another writer added after its own', async () => {
    const dir = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'short-'));
    const store = new FileSessionStore(dir);
    await store.appendLog('k', [{ position: 1, message: { type: 'user', content: 'one' } }]);
    shortWrites = 1;
    failAfterShort = true;
    foreignLine = JSON.stringify({ position: 9, message: { type: 'user', content: 'other' } }) + '\n';
    const failed = await store.appendLog('k', [{ position: 2, message: { type: 'user', content: 'two' } }, { position: 3, message: { type: 'user', content: 'three' } }]).then(() => false, () => true);
    expect(failed).toBe(true);
    const file = join(dir, readdirSync(dir).find((name) => name.endsWith('.jsonl'))!);
    expect(readFileSync(file, 'utf8')).toContain('"content":"other"');
  });

  it('every entry of the batch is in the log afterwards', async () => {
    const dir = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'short-'));
    const store = new FileSessionStore(dir);
    await store.appendLog('k', [{ position: 1, message: { type: 'user', content: 'one' } }]);
    shortWrites = 1;
    await store.appendLog('k', [{ position: 2, message: { type: 'user', content: 'two' } }, { position: 3, message: { type: 'user', content: 'three' } }]);
    const file = join(dir, readdirSync(dir).find((name) => name.endsWith('.jsonl'))!);
    const lines = readFileSync(file, 'utf8').split('\n').filter((line) => line !== '').map((line) => (JSON.parse(line) as { position: number }).position);
    expect(lines).toEqual([1, 2, 3]);
    expect(((await store.readLog('k')) ?? []).map((entry) => entry.position)).toEqual([1, 2, 3]);
  });
});
