import assert from 'node:assert/strict';
import { copyFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';
import { test } from 'node:test';
import process from 'node:process';
import { URL } from 'node:url';
import { shipped } from './package-files.mjs';

const right = ['LICENSE', 'README.md', 'package.json', ...['index', 'deep/part'].flatMap((name) => ['.js', '.d.ts'].map((end) => `dist/${name}${end}`))];

/** Runs the script on a made-up package with two source files and a made-up report of npm pack. */
function execute(t, report, extra = []) {
  const root = mkdtempSync(join(tmpdir(), 'prism-package-files-'));
  t.after(() => { assert(root.startsWith(join(tmpdir(), 'prism-package-files-'))); rmSync(root, { recursive: true, force: true }); });
  mkdirSync(join(root, '.github/scripts'), { recursive: true }); mkdirSync(join(root, 'src/deep'), { recursive: true });
  copyFileSync(new URL('./package-files.mjs', import.meta.url), join(root, '.github/scripts/package-files.mjs'));
  for (const name of ['index.ts', 'deep/part.ts', ...extra]) writeFileSync(join(root, 'src', name), '');
  writeFileSync(join(root, 'pack.json'), typeof report === 'string' ? report : JSON.stringify(report));

  return spawnSync(process.execPath, [join(root, '.github/scripts/package-files.mjs'), join(root, 'pack.json')], { env: { ...process.env, NODE_OPTIONS: '', NODE_PATH: '' }, encoding: 'utf8', timeout: 10_000 });
}
const report = (paths) => [{ files: paths.map((path) => ({ path })) }];

test('accepts exactly the listed files', (t) => {
  const result = execute(t, report(right));
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /holds 7 files/);
});

for (const [name, paths, says] of [
  ['a test', [...right, 'test/index.test.ts'], /test\/index\.test\.ts is packed and not on the list/],
  ['a source file', [...right, 'src/index.ts'], /src\/index\.ts is packed and not on the list/],
  ['a settings file', [...right, '.env'], /\.env is packed and not on the list/],
  ['a build file without a source', [...right, 'dist/old.js'], /dist\/old\.js is packed and not on the list/],
  ['a missing licence', right.filter((path) => path !== 'LICENSE'), /LICENSE is on the list and not packed/],
  ['a missing build file', right.filter((path) => path !== 'dist/deep/part.d.ts'), /dist\/deep\/part\.d\.ts is on the list and not packed/],
  ['a package without a build', right.slice(0, 3), /dist\/index\.js is on the list and not packed/],
  ['a file twice', [...right, 'LICENSE'], /packed twice/],
]) {
  test('refuses ' + name, (t) => {
    const result = execute(t, report(paths));
    assert.equal(result.status, 1);
    assert.match(result.stderr, says);
  });
}

for (const [name, text] of Object.entries({ 'an empty report': '', 'no package': [], 'two packages': [...report(right), ...report(right)], 'a report without files': [{}], 'a file without a path': [{ files: [{}] }], 'another form': { files: [] } })) {
  test('refuses ' + name, (t) => {
    const result = execute(t, text);
    assert.equal(result.status, 1);
    assert.equal(result.stdout, '');
    assert.match(result.stderr, /^::error::/);
  });
}

test('refuses a source it has no rule for', (t) => {
  const result = execute(t, report(right), ['data.json']);
  assert.equal(result.status, 1);
  assert.match(result.stderr, /src\/data\.json is no TypeScript source/);
});

test('refuses a package without sources', () => {
  assert.throws(() => shipped([]), /no source file/);
});
