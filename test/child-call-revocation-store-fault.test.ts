import {mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {describe, expect, it} from 'vitest';
import {AgentRuntime, FileSessionStore, HarnessEvents, MemorySessionStore, ModeRegistry, PrismHarness, RunBudget, RunContext,
  SubagentRunner, ToolAuthorizer, ToolRegistry, recordApproval, type HarnessEvent, type JsonObject, type LlmResponse, type Session} from '../src/index.js';

/*
 * G-500: a linked child parks on three gated calls (B, C, D). B's grant is
 * revoked, every call is approved, and resume 1 fails the run at B. The
 * durable write of the step's answers then FAILS (a store fault), so C and D
 * are left with approvals and no answer. A later send must still not run C or
 * D on approvals that failed run consumed: whether they may run is decided
 * by the run they were decided into, never by whether the answers landed.
 */

type Name = 'lookup' | 'other' | 'extra';

/** A file store whose writes of the step's answers fail while armed. */
class FaultyStore extends FileSessionStore {
  armed = false;
  faults = 0;
  #hit(payload: unknown): boolean {
    if (!this.armed) return false;
    const text = JSON.stringify(payload);
    if (!text.includes('is not authorized')) return false;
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

async function world(later: LlmResponse[], options: {fault?: boolean; deny?: Name[]; names?: string[]; revoked?: string} = {}) {
  const names = (options.names ?? ['lookup', 'other', 'extra']) as Name[];
  const revokedName = options.revoked ?? 'lookup';
  const state = {granted: true, requests: 0, handlers: Object.fromEntries(names.map(name => [name, 0])) as Record<Name, number>};
  const client = async (): Promise<LlmResponse> => {
    state.requests += 1;
    if (state.requests === 1) return {text: '', finishReason: 'tool_calls', costUsd: 0, toolCalls: names.map(name => ({id: `c-${name}`, name, arguments: {}}))};
    return later.shift() ?? {text: 'done', finishReason: 'stop', costUsd: 0};
  };
  const modes = new ModeRegistry({
    default: 'lead',
    modes: {
      lead: {system_prompt: 'Lead.', tools: names, max_steps: 8, subagents: {worker: {mode: 'work', max_steps: 6}}},
      work: {system_prompt: 'Work.', tools: names, max_steps: 8, requires_approval: names},
    },
  });
  const tools = new ToolRegistry();
  for (const name of names) tools.register({name, handle: () => { state.handlers[name] += 1; return `ran:${name}`; }});
  const authorizer = new ToolAuthorizer({enabled: true, offer: () => true, call: (_s, tool) => tool.name !== revokedName || state.granted});
  const directory = await mkdtemp(join(tmpdir(), 'g500-'));
  const store = new FaultyStore(directory);
  const harness = new PrismHarness({drivers: {memory: () => new MemorySessionStore(), files: () => store}, stores: {ephemeral: 'files', durable: 'files'}});
  const events = new HarnessEvents();
  const seen: HarnessEvent[] = [];
  events.listen(event => { seen.push(event); });
  const runtime = new AgentRuntime({client, modes, authorizer, tools, events});
  const parent = harness.for({type: 'User', id: 1}).session('support');
  await parent.usingMode('lead'); await parent.usingProvider('anthropic'); await parent.usingModel('m');
  const subagent = modes.resolve('lead').subagents.worker!;
  await new SubagentRunner(harness, runtime).run(subagent, parent, RunContext.root('root', new RunBudget(8)), 'root', 'go');
  const child = (): Session => harness.for(parent.participant).session(subagent.scopeUnder(parent.scope));
  const rows = (await child().thread().messages()).map(entry => entry.message);
  const parked = [...rows].reverse().find(row => Array.isArray(row.tool_approval_requests) && row.tool_approval_requests.length > 0);
  const ids = ((parked?.tool_approval_requests ?? []) as {approval_id: string}[]).map(request => request.approval_id);

  // Revoke B, approve B, C and D (or deny those named), and fail the
  // answers' write on resume 1.
  state.granted = false;
  for (const [index, id] of ids.entries()) {
    const denied = options.deny?.includes(names[index]!) === true;
    await recordApproval(child(), id, !denied, denied ? 'not this one' : undefined);
  }
  const mark = seen.length;
  store.armed = options.fault ?? true;
  let first: unknown = null;
  try {
    await runtime.send(child(), '');
  } catch (error) {
    first = error;
  }
  store.armed = false;

  return {state, store, runtime, child, ids, first, seen, resumed: seen.slice(mark), directory};
}

describe('G-500: approvals a failed run consumed never run, even when its answers were never written', () => {
  for (const prompt of ['', 'again']) {
    it(`a later send (${prompt === '' ? 'empty resume' : 'new message'}) runs neither C nor D`, async () => {
      const w = await world([]);

      expect(w.ids).toHaveLength(3);
      // The fault was hit, and resume 1 failed (on the fault or the refusal).
      expect(w.store.faults).toBeGreaterThan(0);
      expect(w.first).not.toBeNull();
      expect(w.state.handlers).toEqual({lookup: 0, other: 0, extra: 0});
      expect((await w.child().run())?.status).toBe('failed');

      await w.runtime.send(w.child(), prompt).catch(() => undefined);
      await w.runtime.send(w.child(), '').catch(() => undefined);

      expect(w.state.handlers).toEqual({lookup: 0, other: 0, extra: 0});
      // An empty resume answers C and D as not run, naming why; a new message
      // supersedes the paused step (DECISION B) and denies them as replaced.
      if (prompt === '') {
        const rows = JSON.stringify((await w.child().thread().messages()).map(entry => entry.message));
        expect(rows).toContain('Not run: the run this call was approved in ended failed.');
      }
    });
  }
});

/*
 * G-500 item 2: a later call of the step the PERSON already denied keeps that
 * denial when an earlier call's grant is revoked: its one decision event is
 * the person's tool_denied, never relabelled 'policy', and no extra policy
 * event is emitted for it. Only an approved later call, which would otherwise
 * run, is answered as ended with the run.
 */
describe('G-500: a person denial in the failed step stays a person denial', () => {
  it('B revoked, C denied by the person, D approved: C keeps its person denial and reason, D is not run by policy', async () => {
    const w = await world([], {fault: false, deny: ['other']});
    const decisions = w.resumed
      .filter((event): event is Extract<HarnessEvent, {type: 'tool_denied' | 'tool_approved'}> => event.type === 'tool_denied' || event.type === 'tool_approved')
      .map(event => `${event.type}:${event.tool}:${event.decidedBy}`);

    expect((w.first as {code?: string}).code).toBe('call_not_authorized');
    expect(w.state.handlers).toEqual({lookup: 0, other: 0, extra: 0});
    expect(decisions).toEqual(['tool_approved:lookup:person', 'tool_denied:other:person', 'tool_denied:extra:policy']);
    const results = (await w.child().thread().messages()).map(entry => entry.message)
      .flatMap(row => (Array.isArray(row.tool_results) ? row.tool_results : []) as {tool_name?: string; result?: string}[]);
    expect(results.find(result => result.tool_name === 'other')?.result).toBe('not this one');
  });
});

/*
 * G-500: the record of the run an approval was decided into may be missing
 * or aged out. Then the resume fails closed: the approval never runs.
 */
describe('G-500: a missing run record fails closed', () => {
  it('the records of the failed run are gone: C and D still never run', async () => {
    const w = await world([]);
    expect(w.store.faults).toBeGreaterThan(0);
    // Every durable record of a run's status or membership, gone (aged out).
    const key = w.child().key();
    await w.store.forget(`${key}:run-trees`);
    await w.runtime.send(w.child(), '').catch(() => undefined);

    expect(w.state.handlers).toEqual({lookup: 0, other: 0, extra: 0});
    // The failed run is still in the slot (it failed), or no run accounts
    // for the approvals: either refusal, as the reference allows.
    const rows = JSON.stringify((await w.child().thread().messages()).map(entry => entry.message));
    expect(rows).toMatch(/Not run: the run this call was approved in (ended failed|cannot be accounted for)[.]/);
  });
});

/*
 * Finding 2, the scenario of the reference: alpha approved, bravo approved
 * then revoked, charlie denied by the host, delta approved. The resume is a
 * NEW run that fails: only delta gets a policy tool_denied; bravo gets no
 * tool_denied, and charlie keeps the person denial.
 */
describe('G-500 finding 2: alpha / bravo / charlie / delta', () => {
  it('results, the events of the resume run, and the policy payload', async () => {
    const w = await world([], {fault: false, names: ['alpha', 'bravo', 'charlie', 'delta'], revoked: 'bravo', deny: ['charlie' as Name]});
    const parked = w.seen.filter(event => 'runId' in event && event.type === 'run.started').map(event => (event as {runId: string}).runId);
    const failed = w.resumed.find(event => event.type === 'run.failed') as {runId: string} | undefined;

    expect((w.first as {code?: string}).code).toBe('call_not_authorized');
    expect(failed).toBeDefined();
    expect(parked.slice(0, 1)).not.toContain(failed!.runId);
    const results = Object.fromEntries((await w.child().thread().messages()).map(entry => entry.message)
      .flatMap(row => (Array.isArray(row.tool_results) ? row.tool_results : []) as {tool_name: string; result: string}[])
      .map(result => [result.tool_name, result.result]));
    expect(results).toEqual({
      alpha: 'ran:alpha',
      bravo: 'Not run: this call to bravo is not authorized.',
      charlie: 'not this one',
      delta: 'Not run: an earlier call in this step was refused by the tool authorization policy, and the subagent run ended.',
    });
    const denied = w.resumed.filter(event => event.type === 'tool_denied') as unknown as {tool: string; decidedBy: string}[];
    expect(denied.filter(event => event.tool === 'bravo')).toEqual([]);
    expect(denied.filter(event => event.decidedBy === 'policy').map(event => event.tool)).toEqual(['delta']);
    const policy = w.resumed.find(event => event.type === 'tool_denied' && (event as {tool: string}).tool === 'delta');
    expect(policy).toEqual({
      type: 'tool_denied', runId: failed!.runId, sessionKey: w.child().key(), policyRevision: '', server: null, tool: 'delta',
      argsDigest: expect.stringMatching(/^sha256:[0-9a-f]{64}$/), decidedBy: 'policy', harnessAgent: null,
    });
    expect(w.resumed.map(event => event.type).filter(type => type.startsWith('run.')).at(-1)).toBe('run.failed');
    // For the report: every event of the resume run, in order.
    console.log('G500-TS-RESUME ' + JSON.stringify(w.resumed.map(event => `${event.type}${'tool' in event ? ':' + String(event.tool) + ':' + String((event as {decidedBy?: string}).decidedBy) : ''}`)));
  });
});

