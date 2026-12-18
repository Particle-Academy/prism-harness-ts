import {mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {describe, expect, it} from 'vitest';
import {AgentRuntime, FileSessionStore, HarnessEvents, MemorySessionStore, ModeRegistry, PrismHarness, RunBudget, RunContext,
  SubagentRunner, ToolAuthorizer, ToolRegistry, recordApproval, type HarnessEvent, type JsonObject, type JsonValue, type LlmResponse, type Session} from '../src/index.js';
import {assistantRow, offerDigest, pendingApprovalIds} from '../src/thread-rows.js';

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

/** Edit the stored payload of the paused step row in place. */
async function editStep(r: Rig, edit: (message: JsonObject) => JsonObject, session: Session = r.session()): Promise<void> {
  const key = (session.thread() as unknown as {key: string}).key;
  const log = (await r.store.readLog(key)) ?? [];
  let at = log.length - 1;
  while (at >= 0 && !(Array.isArray((log[at]!.message as JsonObject).tool_approval_requests) && ((log[at]!.message as JsonObject).tool_approval_requests as JsonValue[]).length > 0)) at -= 1;
  if (at < 0) throw new Error('No parked step row.');
  log[at] = {...log[at]!, message: edit(structuredClone(log[at]!.message as JsonObject))};
  await r.store.clearLog(key);
  await r.store.appendLog(key, log);
}

/** A step written before the park mark and its stamp existed. */
function legacy(message: JsonObject): JsonObject {
  delete message[PARK_MARK];
  delete message[UNSUPPLIED];
  return message;
}

const PARK_MARK = 'harness_park_mark';
const UNSUPPLIED = 'harness_unsupplied';

/** The last result each tool's call reads. */
async function lastResults(r: Rig): Promise<Record<string, string>> {
  const out: Record<string, string> = {};
  for (const [name, all] of Object.entries(await r.results())) out[name] = all[all.length - 1]!;
  return out;
}

/** Deny every approval of the paused step, one decision each. */
async function denyAll(r: Rig): Promise<void> {
  for (const id of await r.approvals()) await recordApproval(r.session(), id, false);
}

const DENIED = 'User denied tool execution';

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
    // A stored step names the failed run: its id is never begun again, so its
    // record keeps its marks.
    await expect(r.session().beginRun(ids.failed, 'work', 'anthropic', 'm', 'none', 0)).rejects.toMatchObject({code: 'run_id_taken'});
    expect((await r.records())[ids.failed]).toMatchObject({ended: 'failed'});
    await continued(r);

    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
  });

  for (const dropAll of [false, true]) {
    it(`refuses an approval of a parked run an earlier version wrote, which never had a run record, and it can only be denied (${dropAll ? 'no record at all' : 'its own entry missing'})`, async () => {
      const r = await rig({revoked: null});
      const asked = (await r.session().run())!.id;
      // Written before the run record and the park mark existed: it has no
      // offer record the harness can verify, so it can only be denied.
      await editStep(r, legacy);
      await editRecord(r, s => { if (dropAll) return null; delete runsOf(s)[asked]; return s; });
      const ids = await r.approvals();
      await expect(r.approveAll()).rejects.toMatchObject({code: 'offer_probe_required'});
      expect(await pending(r.session())).toEqual(ids);

      expect(await r.resume()).toMatchObject({code: 'offer_probe_required'});
      expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});

      await denyAll(r);
      expect(await r.resume()).toBeNull();
      expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
      expect(await lastResults(r)).toEqual({alpha: DENIED, bravo: DENIED, charlie: DENIED});
    });
  }

  it('refuses an approval of a parked run an earlier version wrote; denied, none of its calls runs, whichever run resumes it', async () => {
    const r = await rig();
    const asked = (await r.session().run())!.id;
    // A legacy step: written before the park mark existed. It can only be
    // denied, so no approval of it is recorded, and none of its calls runs,
    // in this resume or a later one.
    await editStep(r, legacy);
    await editRecord(r, s => { delete runsOf(s)[asked]; return s; });
    r.state.granted = false;
    await expect(r.approveAll()).rejects.toMatchObject({code: 'offer_probe_required'});
    await denyAll(r);
    // The resume that answers the denials fails with them unrecorded.
    r.store.fault = text => text.includes(DENIED);
    expect(await r.resume()).not.toBeNull();
    const run = (await r.session().run())!;
    expect(run.status).toBe('failed');
    r.store.fault = null;
    await editRecord(r, s => { delete runsOf(s)[asked]; delete runsOf(s)[run.id]; return s; });
    await continued(r);

    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    expect(await lastResults(r)).toEqual({alpha: DENIED, bravo: DENIED, charlie: DENIED});
    // None is left unaccounted: each call has exactly one outcome, and no
    // approval of the step is left pending for a later resume.
    expect(await r.results()).toEqual({alpha: [DENIED], bravo: [DENIED], charlie: [DENIED]});
    expect(pendingApprovalIds(await r.session().thread().readerRows())).toEqual([]);
    expect(await r.resume()).toBeNull();
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    expect(await r.results()).toEqual({alpha: [DENIED], bravo: [DENIED], charlie: [DENIED]});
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
  // The park mark. The run's own park carries a fresh mark in its step row
  // and in the parking run's durable record. A step this build parked resumes
  // only when the asking run's record carries the same mark.

  it('R5b: never runs a consumed approval after the record is lost and the asking run id is begun again', async () => {
    const r = await rig();
    const ids = await failed(r);
    await editRecord(r, () => null);

    // A run id a stored step names is never begun again.
    await expect(r.session().beginRun(ids.asked, 'work', 'anthropic', 'm', 'none', 0)).rejects.toMatchObject({code: 'run_id_taken'});
    await continued(r);

    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
  });

  for (const [name, entry] of [
    ['bare entry', {tree: 'none', depth: 0, seq: 1}],
    ['another mark', {tree: 'none', depth: 0, seq: 1, park_mark: '0'.repeat(32)}],
  ] as [string, JsonObject][]) {
    it(`R5b: never runs a consumed approval from an asking-run record recreated without its park mark (${name})`, async () => {
      const r = await rig();
      const ids = await failed(r);
      // The store loses the record, and something writes the asking run's
      // entry back without the step's mark.
      await editRecord(r, () => ({seq: 1, runs: {[ids.asked]: entry}}));
      await continued(r);

      expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
      expect((await lastResults(r)).charlie).toBe(UNACCOUNTED);
    });
  }

  it('R5b: never recreates a lost asking-run record from the step mark', async () => {
    const r = await rig();
    const ids = await failed(r);
    const mark = (await stepRow(r.session())).message[PARK_MARK];
    expect(typeof mark).toBe('string');
    await editRecord(r, () => null);

    await (r.session() as unknown as {rememberParkMark(runId: string, mark: string): Promise<void>}).rememberParkMark(ids.asked, mark as string);
    expect(Object.keys(await r.records())).not.toContain(ids.asked);
    await continued(r);

    expect(r.handlers).toEqual({alpha: 1, bravo: 0, charlie: 0});
  });

  it('refuses a step this build parked whose mark was removed, even with its record intact', async () => {
    const r = await rig({revoked: null});
    await editStep(r, (message) => { delete message[PARK_MARK]; return message; });
    await r.approveAll();
    await r.resume();

    // Stamped by this build but unmarked: never read as legacy.
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    expect((await lastResults(r)).alpha).toBe(UNACCOUNTED);
  });

  it('refuses a step this build parked once the asking run lost its record, even when the resume continues it', async () => {
    const r = await rig({revoked: null});
    const asked = (await r.session().run())!.id;
    await editRecord(r, s => { delete runsOf(s)[asked]; return s; });
    await r.approveAll();
    await r.resume();

    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    expect((await lastResults(r)).alpha).toBe(UNACCOUNTED);
  });

  it('refuses a marked step that lost its stamp as tampered (offer_probe_required): its approval and a denial are both refused, with nothing written, unlike a legacy step', async () => {
    const r = await rig({revoked: null});
    await editStep(r, (message) => { delete message[UNSUPPLIED]; return message; });
    await expect(r.approveAll()).rejects.toMatchObject({code: 'offer_probe_required', message: OFFER_UNVERIFIABLE});

    expect(await r.resume()).toMatchObject({code: 'offer_probe_required', message: OFFER_UNVERIFIABLE});
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    // A denial is refused too, with nothing written, and the step stays refused.
    const before = (await r.session().thread().messages()).length;
    await expect(denyAll(r)).rejects.toMatchObject({code: 'offer_probe_required', message: OFFER_UNVERIFIABLE});
    expect((await r.session().thread().messages()).length).toBe(before);
    expect(await r.resume()).toMatchObject({code: 'offer_probe_required', message: OFFER_UNVERIFIABLE});
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
  });

  it('a marked step that lost its stamp refuses even a denial and stays refused, while a step an earlier version parked is answered deny-only', async () => {
    const tampered = await rig({revoked: null});
    await editStep(tampered, (message) => { delete message[UNSUPPLIED]; return message; });
    await expect(denyAll(tampered)).rejects.toMatchObject({code: 'offer_probe_required', message: OFFER_UNVERIFIABLE});
    expect(await tampered.resume()).toMatchObject({code: 'offer_probe_required', message: OFFER_UNVERIFIABLE});
    expect(tampered.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    expect(await tampered.results()).toEqual({});

    const earlier = await rig({revoked: null});
    await editStep(earlier, legacy);
    await denyAll(earlier);
    expect(await earlier.resume()).toBeNull();
    expect(earlier.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    expect(await earlier.results()).toEqual({alpha: [DENIED], bravo: [DENIED], charlie: [DENIED]});
  });

  it('refuses a marked step whose stamp was edited to name no unsupplied call (offer_probe_required)', async () => {
    const r = await rig({revoked: null});
    // A parked call no source supplied, edited out of the stamp, the mark kept.
    await editStep(r, (message) => ({...message, [UNSUPPLIED]: [{tool_call_id: 'c-bravo'}]}));
    await r.approveAll();
    expect(await r.resume()).toMatchObject({code: 'offer_probe_required', message: OFFER_UNVERIFIABLE});
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
  });

  it('refuses a marked step whose stored tool names were edited (offer_probe_required)', async () => {
    const r = await rig({revoked: null});
    await editStep(r, (message) => ({...message, harness_tool_names: ['alpha']}));
    await r.approveAll();
    expect(await r.resume()).toMatchObject({code: 'offer_probe_required', message: OFFER_UNVERIFIABLE});
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
  });

  // No public method writes a park record from values a caller passes: the
  // mark and the offer digest come only from the write that parked.
  type CallerRecord = {rememberParkMark(runId: string, mark: string, offer: string): Promise<void>};

  it('D9: never lets a caller rewrite the offer digest of a run it continues', async () => {
    const r = await rig({revoked: null});
    const step = await stepRow(r.session());
    const asked = step.runId!;
    const edited = {...step.message, harness_tool_names: ['alpha']};
    await editStep(r, () => ({...edited}));

    const session = r.session();
    await session.beginRun(asked, 'work', 'anthropic', 'm', 'none', 0);
    // A caller's values reach nothing.
    await (session as unknown as CallerRecord).rememberParkMark(asked, step.message[PARK_MARK] as string, offerDigest(edited));
    await session.completeRun(asked, 'tool_calls');
    await r.approveAll();

    expect(await r.resume()).toMatchObject({code: 'offer_probe_required', message: OFFER_UNVERIFIABLE});
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    expect(((await r.records()) as Record<string, JsonObject>)[asked]?.park_offer).not.toBe(offerDigest(edited));
  });

  it("S7: never lets a caller restore a lost park record with the row's own mark and digest", async () => {
    const r = await rig({revoked: null});
    const step = await stepRow(r.session());
    const asked = step.runId!;
    await editRecord(r, (stored) => { delete runsOf(stored)[asked]; return stored; });

    const session = r.session();
    await session.beginRun(asked, 'work', 'anthropic', 'm', 'none', 0);
    // A caller's values reach nothing.
    await (session as unknown as CallerRecord).rememberParkMark(asked, step.message[PARK_MARK] as string, offerDigest(step.message));
    await session.completeRun(asked, 'tool_calls');
    await r.approveAll();
    await r.resume();

    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    expect(((await r.records()) as Record<string, JsonObject>)[asked]?.park_mark).toBeUndefined();
  });

  it('never lets a host-driven begin of a parked run change its park record, so an edited offer still refuses', async () => {
    const r = await rig({revoked: null});
    const asked = (await stepRow(r.session())).runId!;
    const before = ((await r.records()) as Record<string, JsonObject>)[asked]!;
    await editStep(r, (message) => ({...message, harness_tool_names: ['alpha']}));

    // A host begins the parking run again under its own id and ends it.
    const session = r.session();
    await session.beginRun(asked, 'work', 'anthropic', 'm', 'none', 0);
    await session.completeRun(asked, 'tool_calls');
    const after = ((await r.records()) as Record<string, JsonObject>)[asked]!;
    await r.approveAll();

    expect([after.park_mark, after.park_offer]).toEqual([before.park_mark, before.park_offer]);
    expect(await r.resume()).toMatchObject({code: 'offer_probe_required', message: OFFER_UNVERIFIABLE});
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
  });

  // Invariant: EVERY park the runtime writes carries the mark, in the step row
  // and in the parking run's record. If one path did not, "no mark" would
  // become normal.
  for (const path of ['runtime park', 'host-step park', 'subagent child', 're-park after partial decisions'] as const) {
    it(`writes the park mark on every park path (${path})`, async () => {
      if (path === 'subagent child') {
        const r = await rig({revoked: null});
        await assertMarked(r.store, r.session());
        return;
      }
      const t = await topRig(path === 'host-step park' ? () => ['alpha'] : (n) => (n === 1 ? ['alpha', 'bravo'] : ['bravo']));
      if (path === 'host-step park') {
        // A host step with a pending approval: it can only be denied (its
        // approval is refused), and the runtime's resume parks again.
        await t.session.thread().record([
          {type: 'user', content: 'hi'},
          assistantRow('', [{id: 'call_h', name: 'alpha', arguments: {}}], {}, [{approval_id: 'apr_h', tool_call_id: 'call_h', arguments_format: 1}]) as unknown as JsonObject,
        ]);
        await expect(recordApproval(t.session, 'apr_h', true)).rejects.toMatchObject({code: 'offer_probe_required'});
        await recordApproval(t.session, 'apr_h', false);
        await t.runtime.send(t.session, '');
        expect(await pending(t.session)).toHaveLength(1);
        await assertMarked(t.store, t.session);
        return;
      }
      await t.runtime.send(t.session, 'go');
      await assertMarked(t.store, t.session);
      if (path === 're-park after partial decisions') {
        const [first] = await pending(t.session);
        // One of the two decided: the resume answers the other, and its own
        // model step parks again, under the resuming run.
        await recordApproval(t.session, first!, true);
        await t.runtime.send(t.session, '');
        expect(await pending(t.session)).toHaveLength(1);
        await assertMarked(t.store, t.session);
      }
    });
  }

  it('a host-written step carries no park mark, and a host cannot give it one', async () => {
    const t = await topRig(() => []);
    await t.session.thread().record([
      {type: 'user', content: 'hi'},
      {...assistantRow('', [{id: 'call_h', name: 'alpha', arguments: {}}], {}, [{approval_id: 'apr_h', tool_call_id: 'call_h', arguments_format: 1}]), [PARK_MARK]: 'f'.repeat(32)} as unknown as JsonObject,
    ], 'run_' + '1'.repeat(24));

    const step = await stepRow(t.session);
    expect(step.harness).toBe(false);
    expect(step.message[PARK_MARK]).toBeUndefined();
  });
});

/** The paused step's stored row: its message, run id, and whether the runtime wrote it. */
async function stepRow(session: Session): Promise<{message: JsonObject; runId: string | null; harness: boolean}> {
  const entries = await session.thread().messages();
  const rows = await session.thread().readerRows();
  for (let at = entries.length - 1; at >= 0; at--) {
    const message = entries[at]!.message;
    if (Array.isArray(message.tool_approval_requests) && message.tool_approval_requests.length > 0) {
      return {message, runId: entries[at]!.runId, harness: rows[at]?.harness === true};
    }
  }
  throw new Error('No parked step row.');
}

/** That a session's paused step carries a mark, and its parking run's record the same one. */
async function assertMarked(store: FileSessionStore, session: Session): Promise<void> {
  const step = await stepRow(session);
  const mark = step.message[PARK_MARK];
  const runs = ((await store.get(`${session.key()}:run-trees`))?.runs ?? {}) as Record<string, JsonObject>;

  expect(step.harness).toBe(true);
  expect(mark).toMatch(/^[0-9a-f]{32}$/);
  expect(runs[step.runId!]?.park_mark).toBe(mark);
  expect(runs[step.runId!]?.park_offer).toBe(offerDigest(step.message));
}

const OFFER_UNVERIFIABLE = 'This run may not resume (offer_probe_required): the step it resumes has no offer record the harness can verify, so none of its calls may run.';

describe('the offer digest', () => {
  // Pinned against the PHP reference: the same input gives the same hex in
  // every port (sorted object keys, no whitespace, slashes and non-ASCII
  // unescaped, SHA-256 lowercase hex).
  it.each([
    [{harness_unsupplied: [{tool_call_id: 'c1', approval_id: null}], harness_tool_names: ['alpha']}, '664d5ccb117b3c4f087ad0a40fa7d09298ec36952235b1749e48d8e75d69834b'],
    [{}, '95cb9b4f84ceff132cc7a875d8c192bf4997016a939ee64141c1fd628c0e8738'],
    [{harness_unsupplied: [{tool_call_id: 'c/2', approval_id: 'apr_1'}], harness_tool_names: ['pr\u00e9/vue', '\u30c4\u30fc\u30eb']}, '83c50755d5661ab9c4ab59fcfe73cd4c4a0f9a4f466f381100c0af7828b686f8'],
    // An empty object encodes as the reference's decoded array, and U+2028
    // stays escaped as PHP escapes it.
    [{harness_unsupplied: {}, harness_tool_names: ['a\u2028b']}, '10d050a79110920d27d8c128a83056d66aaa06206f410ea3bbe77f5e2feb3f1a'],
    // A record PHP cannot encode (a lone surrogate) has no digest.
    [{harness_tool_names: ['\ud800']}, ''],
  ] as [JsonObject, string][])('%j digests as the reference does', (message, hex) => {
    expect(offerDigest(message)).toBe(hex);
  });
});

async function pending(session: Session): Promise<string[]> {
  return pendingApprovalIds((await session.thread().messages()).map((entry) => entry.message));
}

/** A top-level session in mode `top` (alpha and bravo gated); request n asks for `calls(n)`. */
async function topRig(calls: (n: number) => string[]) {
  let n = 0;
  const client = async (): Promise<LlmResponse> => {
    n += 1;
    const names = calls(n);
    return names.length === 0 ? {text: 'done', finishReason: 'stop', costUsd: 0}
      : {text: '', finishReason: 'tool_calls', costUsd: 0, toolCalls: names.map((name) => ({id: `${name}_${n}`, name, arguments: {}}))};
  };
  const modes = new ModeRegistry({default: 'top', modes: {top: {system_prompt: 'Top.', tools: ['alpha', 'bravo'], max_steps: 30, requires_approval: ['alpha', 'bravo']}}});
  const tools = new ToolRegistry();
  for (const name of ['alpha', 'bravo']) tools.register({name, handle: () => `ran:${name}`});
  const runtime = new AgentRuntime({client, modes, tools});
  const store = new FileSessionStore(await mkdtemp(join(tmpdir(), 'g500pm-')));
  const harness = new PrismHarness({drivers: {memory: () => new MemorySessionStore(), files: () => store}, stores: {ephemeral: 'files', durable: 'files'}, runtime});
  const session = harness.for({type: 'User', id: 2}).session('top');
  await session.usingMode('top');

  return {runtime, store, session};
}
