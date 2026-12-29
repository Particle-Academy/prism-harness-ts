// package-files.mjs <file>: compares what `npm pack --json` wrote to <file> with
// the files this package ships. Ends with 0 only when they are the same: a file
// more fails, and so does a file less.
import { readFileSync, readdirSync } from 'node:fs';
import { URL, fileURLToPath, pathToFileURL } from 'node:url';
import process from 'node:process';
import console from 'node:console';

const root = fileURLToPath(new URL('../../', import.meta.url));

/** Three files by name, and for each source file the two that tsc writes for it. */
export function shipped(sources) {
  const built = sources.flatMap((name) => {
    const match = /^([\w/.-]+)\.ts$/.exec(name);
    if (!match || name.endsWith('.d.ts')) throw new Error(`src/${name} is no TypeScript source; add a rule for what the build makes of it.`);

    return ['.js', '.d.ts'].map((end) => `dist/${match[1]}${end}`);
  });
  if (built.length === 0) throw new Error('There is no source file.');

  return ['LICENSE', 'README.md', 'package.json', ...built];
}

/** The paths in the report of `npm pack --json`, for the one package it packed. */
export function packed(report) {
  const files = Array.isArray(report) && report.length === 1 ? report[0]?.files : undefined;
  if (!Array.isArray(files) || !files.every((file) => typeof file?.path === 'string')) throw new Error('The report of npm pack is not readable.');

  return files.map((file) => file.path);
}

export function problems(have, want) {
  return [
    ...have.filter((path) => !want.includes(path)).map((path) => `${path} is packed and not on the list`),
    ...want.filter((path) => !have.includes(path)).map((path) => `${path} is on the list and not packed`),
    ...(new Set(have).size === have.length ? [] : ['a file is packed twice']),
  ];
}

function main() {
  if (process.argv.length !== 3) throw new Error('Usage: package-files.mjs <report of npm pack --json>');
  const sources = readdirSync(`${root}src`, { recursive: true, withFileTypes: true }).filter((entry) => !entry.isDirectory())
    .map((entry) => `${entry.parentPath}/${entry.name}`.replaceAll('\\', '/').slice(`${root}src/`.length));
  const have = packed(JSON.parse(readFileSync(process.argv[2], 'utf8')));
  const wrong = problems(have, shipped(sources));
  if (wrong.length > 0) throw new Error(`The package does not hold what it should: ${wrong.slice(0, 20).join('; ')}${wrong.length > 20 ? `; and ${wrong.length - 20} more` : ''}.`);
  console.log(`The package holds ${have.length} files, all of them on the list and none missing.`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  try { main(); } catch (error) { console.error(`::error::${error.message}`); process.exitCode = 1; }
}
