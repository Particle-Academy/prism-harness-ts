import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { test } from 'node:test';
import { URL } from 'node:url';
import { NOT_REQUIRED, REQUIRED } from './release-guard.mjs';

const folder = new URL('../workflows/', import.meta.url);
const workflows = Object.fromEntries(readdirSync(folder).map((name) => [name, readFileSync(new URL(name, folder), 'utf8')]));

/** The steps of a workflow that use an action, each as its own piece of text. */
const uses = Object.entries(workflows).flatMap(([name, text]) => text.split(/^ {6}- /m).slice(1)
  .filter((step) => /^\s*uses:/m.test(step)).map((step) => ({ name, step })));

test('every action is taken by commit id, with its version beside it', () => {
  assert.equal(uses.length, Object.values(workflows).join('').match(/^[ -]*uses:/gm).length);
  for (const { name, step } of uses) assert.match(step, /uses: [\w./-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+\n/, name);
});

test('one action has one commit id everywhere', () => {
  const ids = new Map();
  for (const { step } of uses) {
    const [, action, id] = /uses: ([\w./-]+)@(\S+ # \S+)/.exec(step);
    assert.equal(ids.get(action) ?? id, id, action);
    ids.set(action, id);
  }
});

test('no checkout keeps its token', () => {
  const checkouts = uses.filter(({ step }) => step.includes('uses: actions/checkout@'));
  assert(checkouts.length > 0);
  for (const { name, step } of checkouts) assert.match(step, /^ {10}persist-credentials: false$/m, name);
});

test('another repository is taken by commit id', () => {
  const others = uses.filter((use) => /^ {10}repository:/m.test(use.step));
  assert(others.length > 0);
  for (const { name, step } of others) assert.match(/^ {10}ref: (.+)$/m.exec(step)?.[1] ?? 'none', /^[0-9a-f]{40}$/, name);
});

test('the guard knows every workflow, and waits only for those that run for main and for a release branch', () => {
  assert.deepEqual([...REQUIRED, ...Object.keys(NOT_REQUIRED)].sort(), Object.keys(workflows).sort());
  for (const reason of Object.values(NOT_REQUIRED)) assert(reason.length > 20);
  for (const name of REQUIRED) {
    const on = /^on:\n((?:[ #].*\n|\n)+)/m.exec(workflows[name])[1];
    const push = /^ {2}push:\n((?: {4}.*\n)+)/m.exec(on)[1];
    assert.match(push, /^ {4}branches:\n {6}- main\n {6}- "\*\.x"\n {6}- "release\/\*\.x"\n$/, name);
  }
});

test('publish.yml asks every question before it uploads, and uploads only with the npm it checked', () => {
  const text = workflows['publish.yml'];
  let from = 0;
  const after = (piece) => { const index = text.indexOf(piece, from); assert(index >= from, piece); from = index + piece.length; };
  const npm = ['| sha512sum --check --strict\n', 'tar -xzf '];
  for (const piece of ['release-guard.mjs commit\n', 'release-guard.mjs runs\n', 'release-guard.mjs tag "', 'sh tools/check-release-notes.sh "',
    '\n  build:\n', '    needs: guard\n', 'npm ci\n', ...npm, ' pack --ignore-scripts --json ', 'package-files.mjs "', 'actions/upload-artifact@',
    '\n  publish:\n', '    needs: build\n', ...npm, 'actions/download-artifact@', '"$(ls -A)" = package.tgz ]', 'echo "${SHA512}  package.tgz" | sha512sum --check --strict ', "tar -tvzf package.tgz | grep -c '^-'", '= "${PACKAGE}@${GITHUB_REF_NAME}" ]', 'npm-cli.js" publish "${RUNNER_TEMP}/packed/package.tgz" --ignore-scripts --provenance --access public\n',
    '\n  release:\n', '    needs: [guard, publish]\n', 'release-guard.mjs confirm "', 'gh release view ', 'gh release create ']) after(piece);
  assert.equal(text.split('npm-cli.js" publish').length, 2);
  assert.doesNotMatch(text, /^\s+(?:run: )?npx /m);
  assert.doesNotMatch(text, /continue-on-error|\|\| true/);
});

test('the job that can ask for an identity token installs and builds nothing and holds no repository', () => {
  const jobs = Object.values(workflows).flatMap((text) => text.split(/^ {2}(?=[a-zA-Z0-9_-]+:\s*$)/m)).filter((job) => /^ +id-token:/m.test(job));
  assert.equal(jobs.length, 1);
  const lines = jobs[0].split('\n').filter((line) => !/^\s*#/.test(line)).join('\n');
  assert.doesNotMatch(lines, /npm (ci|install|i|run|exec)\b|npx|actions\/checkout@|\.github\/scripts|cache:/);
  assert.deepEqual(lines.match(/^ {6}\S+: \w+$/gm), ['      id-token: write']);
});
