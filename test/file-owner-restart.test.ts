import { spawn, type ChildProcess } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, beforeEach, expect, it, vi } from 'vitest';
import type { FileSessionStore as Store } from '../src/index.js';

// Only the operating system's answers are stood in for: restarts live in the
// records, processes are real. This file enters through FileSessionStore alone.
const system = vi.hoisted(() => ({ calls: [] as string[], history: '' as string | null, stderr: '', boot: '', bounds: [] as unknown[],
  realm: 'pid:[4026531836]', mounts: '' as string | null, answered: null as Promise<void> | null }));
vi.mock('node:child_process', async original => ({
  ...(await original<typeof import('node:child_process')>()),
  execFile: (binary: string, args: string[], options: { timeout?: number }, done: (error: Error | null, stdout: string, stderr: string) => void) => {
    const history = args.some(arg => arg.includes('EventLogReader') || arg === '--list-boots');
    system.calls.push(history ? 'history' : 'identity');
    const answer = history ? system.history : /powershell/i.test(binary) ? `boot=${system.boot}\r\ncontainer=absent\r\n` : `${system.boot}\n`;
    system.bounds.push(options.timeout);
    void (history && system.answered ? system.answered : Promise.resolve())
      .then(() => done(answer === null ? new Error('refused') : null, answer ?? '', history ? system.stderr : ''));
    return {};
  },
}));

vi.mock('node:fs', async original => {
  const fs = await original<typeof import('node:fs')>();
  const readFile = ((path: string, ...rest: [never]) => {
    if (path !== '/proc/self/mountinfo') return fs.readFileSync(path, ...rest);
    if (system.mounts === null) throw new Error('refused');
    return system.mounts;
  }) as typeof fs.readFileSync;
  const readlink = ((path: string, ...rest: [never]) => path === '/proc/self/ns/pid' ? system.realm : fs.readlinkSync(path, ...rest)) as typeof fs.readlinkSync;
  return { ...fs, readFileSync: readFile, readlinkSync: readlink };
});

type Row = { asker?: string; log?: string; boot_id?: string; id: string; boot: string; realm: string; pid: string; released: boolean; record: string; expected: string; platforms?: string[] };
const vectors = JSON.parse(readFileSync(new URL('./fixtures/file-lock-boot-history.json', import.meta.url), 'utf8'));
const rows = (vectors.owners.rows as Row[]).filter(row => row.platforms === undefined || row.platforms.includes(process.platform));
const windows = process.platform === 'win32', darwin = process.platform === 'darwin';
const EARLIER = 'cab3b08a-42c0-4a51-a321-22505df42487';
const byId = (id: string): string => (vectors.windows.cases as { id: string; boot_id: string }[]).find(row => row.id === id)!.boot_id;

let live: ChildProcess, dead: number, FileSessionStore: typeof Store;
let local: { platform: string; boot_id: string; pid_namespace: string };
const directories: string[] = [];

async function fixture(): Promise<{ store: Store; lock: string }> {
  const directory = await mkdtemp(join(tmpdir(), 'prism-owner-restart-'));
  directories.push(directory);
  return { store: new FileSessionStore(directory), lock: join(directory, createHash('sha256').update('k').digest('hex').slice(0, 32) + '.json.lock') };
}

beforeAll(async () => {
  live = spawn(process.execPath, ['-e', 'process.stdin.resume()'], { stdio: ['pipe', 'ignore', 'ignore'], windowsHide: true });
  const gone = spawn(process.execPath, ['-e', ''], { stdio: 'ignore', windowsHide: true });
  await new Promise(done => { gone.once('close', done); });
  dead = gone.pid!;
}, 20000);
afterAll(async () => {
  live.kill();
  await Promise.all(directories.map(directory => rm(directory, { recursive: true, force: true })));
});
const mounts = (id: string): string => (vectors.linux.mounts as { id: string; lines: string[] }[]).find(row => row.id === id)!.lines.join('\n') + '\n';

/** A new process: nothing sampled yet. */
async function arrive(asker = 'host'): Promise<void> {
  // A fresh module graph: each row starts as a new process would, with nothing sampled.
  vi.resetModules();
  Object.assign(system, { calls: [], bounds: [], stderr: '', answered: null,
    realm: asker === 'other-namespace' ? 'pid:[4026533731]' : 'pid:[4026531836]',
    mounts: asker === 'mounts-unreadable' ? null : mounts(asker === 'fake-boot-id' ? 'systemd-nspawn' : 'plain-host') });
  system.boot = windows ? '639328402952126680' : EARLIER.replace('cab3', 'cab4');
  ({ FileSessionStore } = await import('../src/index.js'));
  const { store, lock } = await fixture();
  local = await store.withLock('k', async () => JSON.parse(await readFile(join(lock, (await readdir(lock))[0]!), 'utf8')).identity, 10, 5);
  expect(local.pid_namespace).toBeTypeOf('string');
  system.history = windows ? (vectors.windows.stdout_lines as string[]).map(line => line + '\r\n').join('')
    : ` -1 ${EARLIER.replaceAll('-', '')} Mon 2026-12-21\n  0 ${local.boot_id.replaceAll('-', '')} Tue 2026-12-22\n`;
  system.calls = [];
  system.bounds = [];
}
beforeEach(() => arrive());

function bootOf(kind: string): string {
  if (kind === 'running') return local.boot_id;
  if (kind === 'corrected') return byId('reported-a');
  if (kind === 'earlier') return windows ? byId('previous-boot') : EARLIER;
  if (kind === 'foreign') return windows ? byId('another-machine') : '5f256ed5-0014-474f-ada2-5052a9b7bf09';
  return 'unknown';
}
async function plant(lock: string, row: Row): Promise<Map<string, string>> {
  if (row.log) system.history = (vectors.windows.other_logs as { id: string; stdout_lines: string[] }[]).find(log => log.id === row.log)!.stdout_lines.join('\n') + '\n';
  const nonce = randomBytes(16).toString('hex');
  const identity = { platform: local.platform, boot_id: row.boot_id ?? bootOf(row.boot),
    pid_namespace: row.realm === 'none' ? null : row.realm === 'initial' ? 'pid:[4026531836]' : row.realm === 'other' ? local.pid_namespace + ':other' : local.pid_namespace };
  const owner = { version: 2, pid: row.pid === 'live' ? live.pid! : dead, identity, nonce, released: row.released, expires_at: 1 };
  const files = new Map<string, string>();
  const add = (name: string, value: object, end = '\n'): void => { files.set(`owner-${name}.json`, JSON.stringify(value) + end); };
  if (row.record === 'truncated') add(nonce, owner, '');
  else if (row.record === 'extra-field') add(nonce, { ...owner, host: 'this one' });
  else if (row.record === 'other-nonce') add(nonce, { ...owner, nonce: 'a'.repeat(32) });
  else add(nonce, owner);
  if (row.record === 'doubled') add('b'.repeat(32), { ...owner, nonce: 'b'.repeat(32) });
  await mkdir(lock);
  for (const [name, bytes] of files) await writeFile(join(lock, name), bytes);
  return files;
}

it.each(rows)('one save after $id: $expected', async row => {
  if (row.asker) await arrive(row.asker);
  const { store, lock } = await fixture(), files = await plant(lock, row);
  expect(live.exitCode).toBeNull();
  // macOS keeps no record of earlier starts, so nothing proves one ended.
  const expected = darwin && row.expected === 'reclaimed' && row.boot === 'earlier' ? 'unproven' : row.expected;
  let ran = 0;
  const save = store.withLock('k', () => { ran++; return 7; }, 10, expected === 'reclaimed' ? 5 : 0.1);
  if (expected === 'reclaimed') {
    expect(await save).toBe(7);
    expect(existsSync(lock)).toBe(false);
    return;
  }
  const error = await save.then(() => null, (reason: unknown) => reason as Error & { code: string; lockOwner?: string });
  expect(error).toMatchObject({ code: 'session_locked', lockOwner: expected });
  expect(ran).toBe(0);
  expect(new Map(await Promise.all((await readdir(lock)).map(async name => [name, await readFile(join(lock, name), 'utf8')] as const)))).toEqual(files);
  const said = error!.message + JSON.stringify(error);
  for (const secret of [lock, String(live.pid), ...files.keys(), '[k]']) expect(said).not.toContain(secret);
});

const crashed = (vectors.owners.rows as Row[]).find(row => row.id === 'crash-then-restart')!;

it.skipIf(darwin)('holds an earlier owner when the system records cannot be read, and asks once', async () => {
  const { store, lock } = await fixture();
  await plant(lock, crashed);
  system.history = null;
  await expect(store.withLock('k', () => 1, 10, 0.3)).rejects.toMatchObject({ code: 'session_locked', lockOwner: 'unproven' });
  await expect(store.withLock('k', () => 1, 10, 0)).rejects.toMatchObject({ code: 'session_locked' });
  expect(system.calls).toEqual(['history']);
});

it.skipIf(darwin)('asks again after a minute, within a bounded query', async () => {
  const { store, lock } = await fixture();
  await plant(lock, crashed);
  const records = system.history;
  system.history = null;
  await expect(store.withLock('k', () => 1, 10, 0)).rejects.toMatchObject({ lockOwner: 'unproven' });
  system.history = records;
  let passed = 59000;
  const native = performance.now.bind(performance), clock = vi.spyOn(performance, 'now').mockImplementation(() => native() + passed);
  try {
    await expect(store.withLock('k', () => 1, 10, 0)).rejects.toMatchObject({ lockOwner: 'unproven' });
    passed = 61000;
    expect(await store.withLock('k', () => 7, 10, 5)).toBe(7);
  } finally { clock.mockRestore(); }
  expect(system.calls).toEqual(['history', 'history']);
  expect(system.bounds).toEqual([10000, 10000]);
});

it.runIf(windows)('holds an earlier owner when the query also reports an error', async () => {
  const { store, lock } = await fixture();
  await plant(lock, crashed);
  system.stderr = 'the log could not be read to its end';
  await expect(store.withLock('k', () => 1, 10, 0.1)).rejects.toMatchObject({ lockOwner: 'unproven' });
});

it.each([['same-boot-dead', 'running'], ...(darwin ? [] : [['crash-then-restart', 'earlier']])])('enters without waiting once it removed a dead owner: %s', async (_id, boot) => {
  const { store, lock } = await fixture();
  await plant(lock, { ...crashed, boot: boot! });
  expect(await store.withLock('k', () => 7, 10, 0)).toBe(7);
});

it.skipIf(darwin)('keeps to the wait of a save that finds another one asking', async () => {
  const { store, lock } = await fixture();
  await plant(lock, crashed);
  let answer!: () => void;
  system.answered = new Promise(done => { answer = done; });
  const asking = store.withLock('k', () => 7, 10, 5);
  await vi.waitFor(() => { expect(system.calls).toEqual(['history']); });
  await expect(store.withLock('k', () => 1, 10, 0)).rejects.toMatchObject({ lockOwner: 'unproven' });
  answer();
  expect(await asking).toBe(7);
});

it.each(['running', ...(process.platform === 'linux' ? ['earlier'] : [])])('holds an owner whose PID it may not signal, of the %s start', async boot => {
  const { store, lock } = await fixture();
  // The recorded PID is free, so only the refusal can keep the lock.
  const files = await plant(lock, { ...crashed, boot });
  const probe = vi.spyOn(process, 'kill').mockImplementation(() => { throw Object.assign(new Error('not permitted'), { code: 'EPERM' }); });
  try {
    await expect(store.withLock('k', () => { throw new Error('must not enter'); }, 10, 0.1)).rejects.toMatchObject({ code: 'session_locked', lockOwner: 'running' });
    expect(probe).toHaveBeenCalledWith(dead, 0);
  } finally { probe.mockRestore(); }
  expect(await readdir(lock)).toEqual([...files.keys()]);
});

it('asks for no system record under ordinary contention', async () => {
  const { store, lock } = await fixture();
  await plant(lock, { ...crashed, boot: 'running', pid: 'live' });
  await expect(store.withLock('k', () => 1, 10, 0.1)).rejects.toMatchObject({ lockOwner: 'running' });
  expect(system.calls).toEqual([]);
});

it.skipIf(darwin)('lets workers that find the same dead owner in one at a time', async () => {
  const { store, lock } = await fixture();
  await plant(lock, crashed);
  let inside = 0, most = 0, ran = 0;
  await Promise.all(Array.from({ length: 6 }, () => store.withLock('k', async () => {
    most = Math.max(most, ++inside);
    await new Promise(done => { setTimeout(done, 5); });
    inside--; ran++;
  }, 10, 10)));
  expect({ most, ran }).toEqual({ most: 1, ran: 6 });
});
