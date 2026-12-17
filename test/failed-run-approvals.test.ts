import {mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {describe, expect, it} from 'vitest';
import {AgentRuntime, FileSessionStore, HarnessEvents, MemorySessionStore, ModeRegistry, PrismHarness, RunBudget, RunContext,
  SubagentRunner, ToolAuthorizer, ToolRegistry, recordApproval, type HarnessEvent, type JsonObject, type LlmResponse, type Session} from '../src/index.js';

/*
 * G-500, the reference's final design (PHP #181): an approval decided into a
 * run that ended failed never runs. Its run is the run that ASKED it (the
 * runtime-written step's run id) or a run that took up resolving it
 * (`resolves` on the resolver, `resolved_by` on the asking run, recorded
 * durably before its first approved call runs); `ended: 'failed'` is recorded
 * on the run's durable record. Backstop: an asking run with no record is
 * refused unless the resuming run provably continues it (`continues`, the run
 * the slot held when that run had stopped), and a run another run already
 * took up is refused. The record merges into a known run id and keeps ONE
 * pinned failed resolver per parked asking run, the newest. Top-level and
 * child sessions alike; no tool_denied for either refusal. Test names mirror
 * the reference's ChildCallRevocationTest.
 */

const FAILED = 'Not run: the run this call was approved in ended failed.';
const UNACCOUNTED = 'Not run: the run this call was approved in cannot be accounted for.';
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

/** Set `fields` aside: what the record holds now, edited by `edit` (null removes it). */
async function editRecord(r: Rig, edit: (stored: JsonObject) => JsonObject | null): Promise<void> {
  const key = `${r.session().key()}:run-trees`;
  const next = edit(structuredClone((await r.store.get(key)) ?? {}));
  if (next === null) await r.store.forget(key);
  else await r.store.put(key, next);
}

function runsOf(stored: JsonObject): Record<string, JsonObject> {
  return (stored.runs ?? {}) as Record<string, JsonObject>;
}

/**
 * The child's refusal fails with its answers unrecorded (bravo revoked; alpha
 * ran), then `resumes` more failing resumes. `beforeDecide` runs at the park.
 */
async function failed(r: Rig, resumes = 0, beforeDecide?: (asked: string) => Promise<void>): Promise<{asked: string; failed: string}> {
  const asked = (await r.session().run())!.id;
  if (beforeDecide !== undefined) await beforeDecide(asked);
  r.state.granted = false;
  await r.approveAll();
  r.store.fault = text => text.includes('Not run:');
  expect(await r.resume()).not.toBeNull();
  const run = (await r.session().run())!;
  expect(run.status).toBe('failed');
  for (let i = 0; i < resumes; i++) await r.resume();
  r.store.fault = null;

  return {asked, failed: run.id};
}

type Rig = Awaited<ReturnType<typeof rig>>;

/** The last result each tool's call reads. */
async function lastResults(r: Rig): Promise<Record<string, string>> {
  const out: Record<string, string> = {};
  for (const [name, all] of Object.entries(await r.results())) out[name] = all[all.length - 1]!;
  return out;
}

/** Continue once; the tool_denied events of that turn. */
async function continued(r: Rig): Promise<HarnessEvent[]> {
  const mark = r.seen.length;
  await r.resume();
  return r.seen.slice(mark).filter(event => event.type === 'tool_denied');
}

describe('G-500: approvals decided into a failed run (PHP #181 ChildCallRevocationTest)', () => {
  for (const prompt of ['', 'next']) {
    it(`never runs an approval decided into a run that ended failed, even when its answers were not recorded (${prompt === '' ? 'continue' : 'new message'})`, async () => {
      const r = await rig();
      await failed(r);
      await r.resume(prompt);

      expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
    });
  }

  it('never runs an approval decided into a failed run, after more runs than the run record keeps', async () => {
    const r = await rig();
    await failed(r, 21);
    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
    expect(await r.approvals()).not.toEqual([]);
    await r.resume();

    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
  }, 120_000);

  const edits: [string, (stored: JsonObject, asked: string, failed: string) => JsonObject | null][] = [
    // Q2
    ['lost record', () => null],
    ['trimmed: the asking and the failed run gone', (s, asked, failed) => { delete runsOf(s)[asked]; delete runsOf(s)[failed]; return s; }],
    ['trimmed: the failed run gone', (s, _asked, failed) => { delete runsOf(s)[failed]; return s; }],
    ['removed failed mark', (s, _asked, failed) => { delete runsOf(s)[failed]!.ended; return s; }],
    // Q1
    ['pre-upgrade rows: no ended or resolves anywhere', (s) => {
      for (const entry of Object.values(runsOf(s))) { delete entry.ended; delete entry.resolves; }
      return s;
    }],
  ];
  for (const [name, edit] of edits) {
    it(`never runs an approval whose run record was lost, trimmed or edited (${name})`, async () => {
      const r = await rig();
      const ids = await failed(r);
      await editRecord(r, stored => edit(stored, ids.asked, ids.failed));
      await continued(r);

      expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
      expect([FAILED, UNACCOUNTED]).toContain((await lastResults(r)).charlie);
    });
  }

  it('never runs an approval once the failed run id is begun again (Q3)', async () => {
    const r = await rig();
    const ids = await failed(r);
    await r.session().beginRun(ids.failed, 'work', 'anthropic', 'm', 'none', 0);

    // The entry is merged, never replaced: its marks survive.
    expect((await r.records())[ids.failed]).toMatchObject({ended: 'failed'});
    await continued(r);

    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
  });

  for (const dropAll of [false, true]) {
    it(`still resumes the current parked run when it never had a run record (${dropAll ? 'no record at all' : 'its own entry missing'})`, async () => {
      const r = await rig({revoked: null});
      const asked = (await r.session().run())!.id;
      // Written before the run record existed.
      await editRecord(r, s => { if (dropAll) return null; delete runsOf(s)[asked]; return s; });
      await r.approveAll();

      expect(await r.resume()).toBeNull();
      expect(r.handlers).toEqual({alpha: 1, bravo: 1, charlie: 1});
    });
  }

  it('refuses a parked run that never had a run record once the run resuming it does not continue it', async () => {
    const r = await rig();
    const ids = await failed(r, 0, async asked => editRecord(r, s => { delete runsOf(s)[asked]; return s; }));
    await editRecord(r, s => { delete runsOf(s)[ids.asked]; delete runsOf(s)[ids.failed]; return s; });
    await continued(r);

    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
    expect((await lastResults(r)).charlie).toBe(UNACCOUNTED);
  });

  it('emits no tool_denied for a call it ends as approved into a failed run', async () => {
    const r = await rig();
    await failed(r);
    const denied = await continued(r);

    // Pinned, as the reference: the call reads FAILED_RUN_APPROVAL, and no
    // tool_denied is emitted for it.
    expect((await lastResults(r)).charlie).toBe(FAILED);
    expect(denied).toEqual([]);
  });

  it('keeps the pinned runs bounded however many failed resumes follow', async () => {
    const r = await rig();
    const ids = await failed(r, 25);
    const runs = await r.records();
    const resolvers = Object.keys(runs).filter(id => (runs[id] as JsonObject).resolves !== undefined);

    // Refused resumes never become resolvers: the asking run and the one run
    // that took its approvals up are all that outlive the newest twenty.
    expect(resolvers).toEqual([ids.failed]);
    expect(Object.keys(runs).length).toBeLessThanOrEqual(22);
    expect(Object.keys(runs)).toContain(ids.asked);
  }, 120_000);

  it('keeps ONE pinned failed resolver per parked run under a forged flood (Q5)', async () => {
    const r = await rig();
    const ids = await failed(r);
    for (let i = 0; i < 100; i++) {
      await r.session().beginRun(`forge_${i}`, 'work', 'anthropic', 'm', 'none', 0);
      await r.session().failRun(`forge_${i}`, 'x');
      await r.session().rememberResolving(`forge_${i}`, ids.asked);
    }
    await r.session().beginRun('run_after_forge', 'work', 'anthropic', 'm', 'none', 0);
    const runs = await r.records();
    const failedResolvers = Object.values(runs).filter(entry => (entry as JsonObject).ended === 'failed' && (entry as JsonObject).resolves !== undefined);
    const old = Object.keys(runs).filter(id => !id.startsWith('forge_') && id !== 'run_after_forge');

    // The newest twenty, the parked asking run, and one pinned resolver.
    expect(Object.keys(runs).length).toBeLessThanOrEqual(22);
    expect(Object.keys(runs)).toContain(ids.asked);
    expect(failedResolvers.length).toBeLessThanOrEqual(21);
    expect(old).toEqual([ids.asked]);
  }, 120_000);

  it('ends a top-level approval with a run that failed resolving it (Q7)', async () => {
    const r = await rig({child: false, revoked: null});
    await r.approveAll();
    // bravo's started row fails to record: alpha ran, and the resuming run
    // ends failed with bravo and charlie approved and open.
    r.store.fault = text => text.includes('harness_started') && text.includes('"tool_name":"bravo"');
    expect(await r.resume()).not.toBeNull();
    r.store.fault = null;
    await r.resume();

    // A behaviour change: before G-500 the continue ran bravo and charlie.
    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
    expect((await lastResults(r)).charlie).toBe(FAILED);
  });
});
