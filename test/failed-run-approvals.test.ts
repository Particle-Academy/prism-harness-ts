import {mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {describe, expect, it} from 'vitest';
import {AgentRuntime, FileSessionStore, HarnessEvents, MemorySessionStore, ModeRegistry, PrismHarness, RunBudget, RunContext,
  SubagentRunner, ToolAuthorizer, ToolRegistry, recordApproval, type HarnessEvent, type JsonObject, type LlmResponse, type Session} from '../src/index.js';
import {assistantRow} from '../src/thread-rows.js';
import {recordingInRunLeased} from './support/run-own-rows.js';

/*
 * G-500, the widened design (PHP #181): an approval decided into a run that
 * ended failed never runs. Its run is the run that ASKED it (the step's run
 * id) or a run that took up resolving it (`resolves`, recorded durably before
 * its first approved call runs); `ended: 'failed'` is recorded on the run's
 * durable record. Fail closed: an asking run the record does not hold, and
 * that is not the current run, ends its approvals too. The record merges
 * into a known run id and keeps at most ONE pinned failed resolver per parked
 * asking run. Top-level and child sessions alike.
 */

const FAILED = 'Not run: the run this call was approved in ended failed.';
const names = ['alpha', 'bravo', 'charlie'] as const;
type Name = typeof names[number];

/** A file store whose writes fail while `fault` matches their text. */
class FaultyStore extends FileSessionStore {
  fault: ((text: string) => boolean) | null = null;
  faults = 0;
  #hit(payload: unknown): boolean {
    if (this.fault === null || !this.fault(JSON.stringify(payload))) return false;
    this.faults += 1;
    return true;
  }
  override async put(key: string, payload: JsonObject, ttlSeconds: number | null = null): Promise<void> {
    if (this.#hit(payload)) throw new Error('store fault');
    return super.put(key, payload, ttlSeconds);
  }
  override async appendLog(key: string, entries: readonly JsonObject[]): Promise<void> {
    if (this.#hit(entries)) throw new Error('store fault');
    return super.appendLog(key, entries);
  }
}

async function rig(options: {child?: boolean; revoked?: Name | null} = {}) {
  const handlers: Record<Name, number> = {alpha: 0, bravo: 0, charlie: 0};
  const state = {granted: true, requests: 0};
  const revoked = options.revoked === undefined ? 'bravo' : options.revoked;
  const client = async (): Promise<LlmResponse> => {
    state.requests += 1;
    if (state.requests === 1) return {text: '', finishReason: 'tool_calls', costUsd: 0, toolCalls: names.map(name => ({id: `c-${name}`, name, arguments: {}}))};
    return {text: 'done', finishReason: 'stop', costUsd: 0};
  };
  const modes = new ModeRegistry({
    default: 'lead',
    modes: {
      lead: {system_prompt: 'Lead.', tools: [...names], max_steps: 40, requires_approval: [...names], subagents: {worker: {mode: 'work', max_steps: 30}}},
      work: {system_prompt: 'Work.', tools: [...names], max_steps: 30, requires_approval: [...names]},
    },
  });
  const tools = new ToolRegistry();
  for (const name of names) tools.register({name, handle: () => { handlers[name] += 1; return `ran:${name}`; }});
  const authorizer = new ToolAuthorizer({enabled: true, offer: () => true, call: (_s, tool) => tool.name !== revoked || state.granted});
  const store = new FaultyStore(await mkdtemp(join(tmpdir(), 'g500w-')));
  const events = new HarnessEvents();
  const seen: HarnessEvent[] = [];
  events.listen(event => { seen.push(event); });
  const runtime = new AgentRuntime({client, modes, authorizer, tools, events});
  const harness = new PrismHarness({drivers: {memory: () => new MemorySessionStore(), files: () => store}, stores: {ephemeral: 'files', durable: 'files'}, runtime});
  const parent = harness.for({type: 'User', id: 1}).session('support');
  await parent.usingMode('lead'); await parent.usingProvider('anthropic'); await parent.usingModel('m');
  const subagent = modes.resolve('lead').subagents.worker!;
  const session = (): Session => options.child === false ? harness.for(parent.participant).session('support')
    : harness.for(parent.participant).session(subagent.scopeUnder(parent.scope));
  if (options.child === false) await runtime.send(parent, 'go');
  else await new SubagentRunner(harness, runtime).run(subagent, parent, RunContext.root('root', new RunBudget(40)), 'root', 'go');

  const approvals = async (): Promise<string[]> => {
    const rows = (await session().thread().messages()).map(entry => entry.message);
    const parked = [...rows].reverse().find(row => Array.isArray(row.tool_approval_requests) && row.tool_approval_requests.length > 0);
    return ((parked?.tool_approval_requests ?? []) as {approval_id: string}[]).map(request => request.approval_id);
  };
  const approveAll = async () => { for (const id of await approvals()) await recordApproval(session(), id, true); };
  const resume = async (prompt = ''): Promise<unknown> => {
    try {
      await runtime.send(session(), prompt);
      return null;
    } catch (error) {
      return error;
    }
  };
  const records = async (): Promise<JsonObject> => ((await store.get(`${session().key()}:run-trees`))?.runs ?? {}) as JsonObject;
  const results = async (): Promise<Record<string, string[]>> => {
    const out: Record<string, string[]> = {};
    for (const row of (await session().thread().messages()).map(entry => entry.message)) {
      for (const result of (Array.isArray(row.tool_results) ? row.tool_results : []) as {tool_name: string; result: string}[]) {
        (out[result.tool_name] ??= []).push(result.result);
      }
    }
    return out;
  };

  return {handlers, state, store, runtime, session, seen, approvals, approveAll, resume, records, results};
}

describe('G-500: approvals decided into a failed run', () => {
  it('an answers write that fails, then 21 resumes that each fail too, then recovery: nothing approved into the failed run runs', async () => {
    const r = await rig();
    r.state.granted = false;
    await r.approveAll();
    r.store.fault = text => text.includes('Not run:');
    expect(await r.resume()).not.toBeNull();
    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
    for (let i = 0; i < 21; i++) await r.resume();
    expect(await r.approvals()).not.toEqual([]);
    r.store.fault = null;
    await r.resume();

    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
    expect((await r.results()).charlie).toEqual([FAILED]);
    // Bounded: 20 kept, plus the parked asking run and its ONE failed resolver.
    expect(Object.keys(await r.records()).length).toBeLessThanOrEqual(22);
  });

  it('a top-level run that failed resolving an approval ends it too', async () => {
    const r = await rig({child: false, revoked: null});
    await r.approveAll();
    // bravo's started row fails to record: alpha ran, the run fails, and
    // bravo and charlie are left approved and open.
    r.store.fault = text => text.includes('harness_started') && text.includes('"tool_name":"bravo"');
    expect(await r.resume()).not.toBeNull();
    r.store.fault = null;
    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
    await r.resume();

    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
    expect((await r.results()).charlie).toEqual([FAILED]);
  });

  it('pre-upgrade rows: a step naming a run the record does not hold is refused (the backstop)', async () => {
    const r = await rig({revoked: null});
    // A later step, written in a run no record holds (an earlier release's).
    const row = assistantRow('', [{id: 'u-alpha', name: 'alpha', arguments: {}}], {}, [{approval_id: 'apr_old', tool_call_id: 'u-alpha', arguments_format: 1}]);
    await r.resume('next');
    const owner = r.session();
    await recordingInRunLeased(owner, 'run-before-the-record', () => owner.thread().record([row], 'run-before-the-record'));
    await recordApproval(r.session(), 'apr_old', true);
    const before = r.handlers.alpha;
    await r.resume();

    expect(r.handlers.alpha).toBe(before);
    expect((await r.results()).alpha).toContain(FAILED);
  });

  it('a lost record: the run record is gone, and the approvals of the failed run still never run', async () => {
    const r = await rig();
    r.state.granted = false;
    await r.approveAll();
    r.store.fault = text => text.includes('Not run:');
    await r.resume();
    r.store.fault = null;
    await r.store.forget(`${r.session().key()}:run-trees`);
    await r.resume();

    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
  });

  it('a removed mark: the failed resolver’s record alone is removed, and its started rows still end the approvals', async () => {
    const r = await rig();
    r.state.granted = false;
    await r.approveAll();
    r.store.fault = text => text.includes('Not run:');
    await r.resume();
    r.store.fault = null;
    const key = `${r.session().key()}:run-trees`;
    const stored = (await r.store.get(key))!;
    const runs = {...(stored.runs as JsonObject)};
    for (const [id, entry] of Object.entries(runs)) if ((entry as JsonObject).ended === 'failed') delete runs[id];
    await r.store.put(key, {...stored, runs});
    await r.resume();

    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
  });

  it('a new run reusing the failed run’s id keeps its failed mark', async () => {
    const r = await rig();
    r.state.granted = false;
    await r.approveAll();
    r.store.fault = text => text.includes('Not run:');
    await r.resume();
    r.store.fault = null;
    const failed = Object.entries(await r.records()).find(([, entry]) => (entry as JsonObject).ended === 'failed')![0];
    await r.session().beginRun(failed, 'work', 'anthropic', 'm', 'none', 0);

    expect((await r.records())[failed]).toMatchObject({ended: 'failed'});
    await r.resume();
    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
  });

  it('a forged flood of failed resolvers stays bounded: one pinned per parked asking run', async () => {
    const r = await rig();
    const key = `${r.session().key()}:run-trees`;
    const stored = (await r.store.get(key))!;
    const asked = Object.keys(stored.runs as JsonObject)[0]!;
    const runs: JsonObject = {...(stored.runs as JsonObject)};
    for (let i = 0; i < 60; i++) runs[`forged-${i}`] = {tree: 'none', depth: 0, seq: 1, ended: 'failed', resolves: asked};
    await r.store.put(key, {seq: (stored.seq as number) + 1, runs});
    await r.session().beginRun('a-new-run', 'work', 'anthropic', 'm', 'none', 0);

    // The 20 newest runs, the parked asking run, and ONE pinned failed
    // resolver beyond them: never the 60.
    const kept = await r.records();
    expect(Object.keys(kept).length).toBeLessThanOrEqual(22);
    expect(Object.keys(kept)).toContain(asked);
  });

  // PENDING on the reference (a3b10aa measures it): whether a call refused
  // with FAILED_RUN_APPROVAL emits a tool_denied, and with which decidedBy.
  it.todo('FAILED_RUN_APPROVAL emits exactly what PHP emits (pending the value from a3b10aa)');
});
