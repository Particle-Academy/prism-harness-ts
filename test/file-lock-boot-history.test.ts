import { readFileSync } from 'node:fs';
import { expect, it } from 'vitest';
import { ownerBoot, parseLinuxBoots, parseWindowsBoots, showsKernelBootId } from '../src/stores/file-lock-boot-history.js';
import { nativeLockIdentity } from '../src/stores/file-lock-identity.js';

const vectors = JSON.parse(readFileSync(new URL('./fixtures/file-lock-boot-history.json', import.meta.url), 'utf8'));
type Case = { id: string; boot_id: string; expected: string };
type Refusal = { id: string; stdout_lines: string[] };
const text = (lines: string[], end = '\n'): string => lines.map(line => line + end).join('');

it.each(vectors.windows.cases as Case[])('places a Windows owner: $id', ({ boot_id, expected }) => {
  for (const end of ['\r\n', '\n']) expect(parseWindowsBoots(text(vectors.windows.stdout_lines, end))?.classify(boot_id)).toBe(expected);
});
it.each(vectors.windows.no_evidence as Refusal[])('takes no evidence from a Windows log: $id', ({ stdout_lines }) => {
  expect(parseWindowsBoots(text(stdout_lines))).toBeNull();
});
it.each(vectors.windows.other_logs as { id: string; stdout_lines: string[]; cases: Case[] }[])('joins and ends Windows starts: $id', ({ stdout_lines, cases }) => {
  const history = parseWindowsBoots(text(stdout_lines));
  for (const { boot_id, expected } of cases) expect(history?.classify(boot_id), boot_id).toBe(expected);
});
it.each(vectors.linux.mounts as { id: string; lines: string[]; expected: boolean }[])('tells a kernel boot_id from a mounted one: $id', ({ lines, expected }) => {
  expect(showsKernelBootId(text(lines))).toBe(expected);
});
it('takes no evidence from output over 4 MiB', () => {
  const padding = 'step 1 2026-12-15T00:00:00Z 2026-12-15T00:00:00Z\n'.repeat(90000);
  expect(parseWindowsBoots('now 639328402755000000\n' + padding + 'boot 2026-12-14T10:17:55.5000000Z\n')).toBeNull();
  const line = (vectors.linux.stdout_lines as string[]).at(-1)! + '\n';
  expect(parseLinuxBoots(line.repeat(60000), vectors.linux.current_boot_id)).toBeNull();
});
it('takes no evidence from a cut-off journal list', () => {
  expect(parseLinuxBoots(text(vectors.linux.stdout_lines).slice(0, -1), vectors.linux.current_boot_id)).toBeNull();
});
it('takes no evidence from a cut-off Windows log', () => {
  expect(parseWindowsBoots(text(vectors.windows.stdout_lines).slice(0, -1))).toBeNull();
  expect(parseWindowsBoots('')).toBeNull();
});
it.each(vectors.linux.cases as Case[])('places a Linux owner: $id', ({ boot_id, expected }) => {
  expect(parseLinuxBoots(text(vectors.linux.stdout_lines), vectors.linux.current_boot_id)?.classify(boot_id)).toBe(expected);
});
it.each(vectors.linux.no_evidence as Refusal[])('takes no evidence from a journal: $id', ({ stdout_lines }) => {
  expect(parseLinuxBoots(text(stdout_lines), vectors.linux.current_boot_id)).toBeNull();
});

it('reads the system records by a fixed first-party query only', () => {
  const source = readFileSync(new URL('../src/stores/file-lock-boot-history.ts', import.meta.url), 'utf8');
  const imports = [...source.matchAll(/from ['"]([^'"]+)['"]/g)].map(match => match[1]).sort();
  expect(imports).toEqual(['./file-lock-identity.js', 'node:child_process', 'node:fs', 'node:path']);
  expect(source).not.toMatch(/Add-Type|DllImport|EncodedCommand|Set-|Remove-|Clear-|Write-EventLog|\b(?:require|import)\s*\(/);
  const script = /String\.raw`([^]*?)`;/.exec(source)![1]!;
  expect(script).not.toContain('${');
  expect(script).toContain("$PSModuleAutoloadingPreference = 'None'");
});

it.runIf(process.platform === 'win32')('reads this machine\'s real records, unstubbed', async () => {
  const local = (await nativeLockIdentity())!;
  // One microsecond off is still this start, but only the records can say so.
  const near = 'cim-utc-ticks:' + (BigInt(local.boot_id.slice(14)) + 10n);
  expect(await ownerBoot({ ...local, boot_id: near }, local)).toBe('current');
  expect(await ownerBoot({ ...local, boot_id: 'cim-utc-ticks:1' }, local)).toBe('unknown');
}, 40000);
