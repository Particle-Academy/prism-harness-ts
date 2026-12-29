import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {describe, expect, it} from 'vitest';

const DIST = new URL('../dist/index.js', import.meta.url).href;
const CHECK = new URL('../dist/tool-arguments.js', import.meta.url).href;

// A hard limit on the heap of a separate process: the engine either fits or
// exits, so the result does not depend on when a collection happens to run.
// Measured for a whole turn: Node 22 and 24 need up to 56 MB, Node 26 needs 84.
const HEAP_LIMIT_MB = Number(process.versions.node.split('.')[0]) >= 26 ? 96 : 72;

// The check of the arguments alone, on a list so long that a second one, of the
// numbers it only has to look at, does not fit beside it. Measured on Node 22, 24
// and 26: the check passes at 40 MB; with a second list it fails at 64.
const CHECK_LIMIT_MB = 56;

const SCRIPT = `
  import {mkdtempSync} from 'node:fs';
  import {tmpdir} from 'node:os';
  import {join} from 'node:path';
  globalThis.fetch = () => { throw new Error('A test tried to use the network.'); };
  const {AgentRuntime, FileSessionStore, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry} = await import(${JSON.stringify(DIST)});
  const directory = mkdtempSync(join(tmpdir(), 'prism-arguments-'));
  const harness = new PrismHarness({drivers: {memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory)}, stores: {ephemeral: 'memory', durable: 'files'}});
  const session = harness.for({type: 'User', id: 1}).session('long');
  await session.usingMode('chat'); await session.usingProvider('synthetic'); await session.usingModel('offline');
  const replies = [
    {text: '', finishReason: 'tool_calls', toolCalls: [{id: 'call-1', name: 'lookup', arguments: '{"a":[' + '0,'.repeat(999999) + '0]}'}]},
    {text: 'done', finishReason: 'stop'},
  ];
  let modelCalls = 0;
  let toolRuns = 0;
  const tools = new ToolRegistry();
  tools.register({name: 'lookup', handle: () => { toolRuns += 1; return 'ran'; }});
  const runtime = new AgentRuntime({
    client: async () => { modelCalls += 1; return replies.shift(); },
    tools,
    modes: new ModeRegistry({default: 'chat', modes: {chat: {tools: ['lookup'], max_steps: 4}}}),
  });
  const response = await runtime.send(session, 'Look it up.');
  console.log(JSON.stringify({finish: response.finishReason, modelCalls, toolRuns}));
`;

const CHECK_SCRIPT = `
  const {usableArguments} = await import(${JSON.stringify(CHECK)});
  const given = {a: new Array(4000000).fill(0)};
  console.log(JSON.stringify({same: usableArguments(given) === given}));
`;

const run = (script: string, limit: number) => spawnSync(
  process.execPath,
  [`--max-old-space-size=${limit}`, '--input-type=module', '-e', script],
  {cwd: fileURLToPath(new URL('..', import.meta.url)), encoding: 'utf8', timeout: 60_000},
);

describe('a long argument list', () => {
  it('completes a turn inside a bounded heap', () => {
    const turn = run(SCRIPT, HEAP_LIMIT_MB);

    expect(turn.status, String(turn.stderr).slice(-3000)).toBe(0);
    expect(JSON.parse(turn.stdout.trim())).toEqual({finish: 'stop', modelCalls: 2, toolRuns: 1});
  }, 70_000);

  it('is checked without holding its numbers a second time', () => {
    const check = run(CHECK_SCRIPT, CHECK_LIMIT_MB);

    expect(check.status, String(check.stderr).slice(-3000)).toBe(0);
    expect(JSON.parse(check.stdout.trim())).toEqual({same: true});
  }, 70_000);
});
