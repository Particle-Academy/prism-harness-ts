import {mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {describe, expect, it} from 'vitest';
import {AgentRuntime, FileSessionStore, HarnessError, HarnessEvents, MemorySessionStore, ModeRegistry, PrismHarness, RunBudget, RunContext,
  SubagentRunner, ToolAuthorizer, ToolRegistry, recordApproval, type HarnessEvent, type LlmResponse, type Session} from '../src/index.js';

/*
 * G-479: a linked CHILD whose approved call the policy now refuses (the parent
 * revoked the grant while the child was parked) FAILS CLOSED. It fails with
 * call_not_authorized, makes no further provider request and runs no handler,
 * so no other offered tool runs, then or on a later resume. A child is known
 * by its DURABLE link, never by a run context: here the host resumes it with
 * none. A top-level session keeps "Not run" and continues (out of scope).
 *
 * Entered where a host enters (recordApproval + send on the child session, no
 * RunContext) and observed at the provider client and the tool handlers.
 */

type Name = 'lookup' | 'other';

async function setup(options: {gated: Name[]; first: Name[]; onFirst?: (state: {granted: boolean}) => void; later?: LlmResponse[]}) {
  const state = {granted: true, requests: 0, handlers: {lookup: 0, other: 0} as Record<Name, number>};
  const client = async (): Promise<LlmResponse> => {
    state.requests += 1;
    if (state.requests === 1) {
      options.onFirst?.(state);
      return {text: '', finishReason: 'tool_calls', costUsd: 0, toolCalls: options.first.map(name => ({id: `c-${name}`, name, arguments: {}}))};
    }
    if (options.later !== undefined) return options.later.shift() ?? {text: 'done', finishReason: 'stop', costUsd: 0};
    if (state.requests === 2) return {text: '', finishReason: 'tool_calls', costUsd: 0, toolCalls: [{id: 'c-other-2', name: 'other', arguments: {}}]};
    return {text: 'done', finishReason: 'stop', costUsd: 0};
  };
  const modes = new ModeRegistry({
    default: 'lead',
    modes: {
      lead: {system_prompt: 'Lead.', tools: ['lookup', 'other'], max_steps: 8, requires_approval: options.gated, subagents: {worker: {mode: 'work', max_steps: 6}}},
      work: {system_prompt: 'Work.', tools: ['lookup', 'other'], max_steps: 8, requires_approval: options.gated},
    },
  });
  const tools = new ToolRegistry();
  for (const name of ['lookup', 'other'] as Name[]) tools.register({name, handle: () => { state.handlers[name] += 1; return `ran:${name}`; }});
  // Only `lookup` is revoked: `other` stays permitted, so its not running is
  // the failed child's doing, not the policy's.
  const authorizer = new ToolAuthorizer({enabled: true, offer: () => true, call: (_s, tool) => tool.name !== 'lookup' || state.granted});
  const directory = await mkdtemp(join(tmpdir(), 'g479-'));
  const harness = new PrismHarness({
    drivers: {memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory)},
    stores: {ephemeral: 'files', durable: 'files'},
  });
  const events = new HarnessEvents();
  const seen: HarnessEvent[] = [];
  events.listen(event => { seen.push(event); });
  const runtime = new AgentRuntime({client, modes, authorizer, tools, events});
  const parent = harness.for({type: 'User', id: 1}).session('support');
  await parent.usingMode('lead'); await parent.usingProvider('anthropic'); await parent.usingModel('m');

  return {state, modes, harness, runtime, parent, seen};
}

type Setup = Awaited<ReturnType<typeof setup>>;

async function pendingIds(session: Session): Promise<string[]> {
  const rows = (await session.thread().messages()).map(entry => entry.message);
  const parked = [...rows].reverse().find(row => Array.isArray(row.tool_approval_requests) && row.tool_approval_requests.length > 0);
  return ((parked?.tool_approval_requests ?? []) as {approval_id: string}[]).map(request => request.approval_id);
}

/** Park the subagent child on its gated calls, revoke `lookup`, approve every call, resume as the host with no context. */
async function revokeAndResume(s: Setup) {
  const subagent = s.modes.resolve('lead').subagents.worker!;
  const first = await new SubagentRunner(s.harness, s.runtime).run(subagent, s.parent, RunContext.root('root', new RunBudget(8)), 'root', 'go');
  const child = () => s.harness.for(s.parent.participant).session(subagent.scopeUnder(s.parent.scope));
  const ids = await pendingIds(child());
  const before = {requests: s.state.requests, handlers: {...s.state.handlers}, events: s.seen.length};
  s.state.granted = false;
  for (const id of ids) await recordApproval(child(), id, true);
  let threw: unknown = null;
  let finish: string | null = null;
  try {
    finish = (await s.runtime.send(child(), '')).finishReason;
  } catch (error) {
    threw = error;
  }

  return {first, child, ids, before, threw, finish, after: s.seen.slice(before.events)};
}

describe('G-479: a linked child whose granted call is revoked fails closed', () => {
  it('a host resuming the parked child with no context: call_not_authorized, no further request, no handler', async () => {
    const s = await setup({gated: ['lookup'], first: ['lookup']});
    const r = await revokeAndResume(s);

    expect(r.ids).toHaveLength(1);
    expect(r.before.requests).toBe(1);
    expect(r.finish).toBeNull();
    expect(r.threw).toBeInstanceOf(HarnessError);
    expect((r.threw as HarnessError).code).toBe('call_not_authorized');
    // No further provider request and no handler: `other` never runs.
    expect(s.state.requests - r.before.requests).toBe(0);
    expect(s.state.handlers).toEqual({lookup: 0, other: 0});
    // The child's run failed, and said so with the harness's code only.
    expect((await r.child().run())?.status).toBe('failed');
    const failed = r.after.filter(event => event.type === 'run.failed');
    expect(failed).toHaveLength(1);
    expect(failed[0]).toMatchObject({failure: expect.stringContaining('call_not_authorized')});
    expect(r.after.some(event => event.type === 'run.finished')).toBe(false);
    // Not stuck: nothing is left to approve, and a new message runs again.
    expect(await r.child().thread().hasOpenStep()).toBe(false);
    s.state.granted = true;
    // The scripted client answers it with a call to `other`, then stops.
    await s.runtime.send(r.child(), 'again');
    expect(s.state.requests - r.before.requests).toBe(2);
    expect(s.state.handlers).toEqual({lookup: 0, other: 1});
  });

  it('no later call of the same step runs, now or on a later resume', async () => {
    const s = await setup({gated: ['lookup', 'other'], first: ['lookup', 'other']});
    const r = await revokeAndResume(s);

    expect(r.ids).toHaveLength(2);
    expect((r.threw as HarnessError).code).toBe('call_not_authorized');
    expect(s.state.requests - r.before.requests).toBe(0);
    expect(s.state.handlers).toEqual({lookup: 0, other: 0});
    // A host resuming again finds nothing approved left to run.
    await s.runtime.send(r.child(), '').catch(() => undefined);
    expect(s.state.handlers).toEqual({lookup: 0, other: 0});
  });

  it('a delegation whose grant is revoked mid-run fails at the refused call', async () => {
    const s = await setup({gated: [], first: ['lookup', 'other'], onFirst: state => { state.granted = false; }});
    const subagent = s.modes.resolve('lead').subagents.worker!;
    const result = await new SubagentRunner(s.harness, s.runtime).run(subagent, s.parent, RunContext.root('root', new RunBudget(8)), 'root', 'go');

    expect(s.state.requests).toBe(1);
    expect(s.state.handlers).toEqual({lookup: 0, other: 0});
    expect(result.outcome).toBe('failed');
    expect(result.text).toContain('call_not_authorized');
  });

  it('a top-level session is unchanged: "Not run", and the run continues', async () => {
    const s = await setup({gated: ['lookup'], first: ['lookup']});
    await s.runtime.send(s.parent, 'go');
    const ids = await pendingIds(s.parent);
    expect(ids).toHaveLength(1);
    s.state.granted = false;
    await recordApproval(s.parent, ids[0]!, true);
    const response = await s.runtime.send(s.parent, '');

    expect(response.finishReason).toBe('stop');
    expect(s.state.requests).toBe(3);
    expect(s.state.handlers).toEqual({lookup: 0, other: 1});
    const rows = JSON.stringify((await s.parent.thread().messages()).map(entry => entry.message));
    expect(rows).toContain('Not run: this call to lookup is not authorized.');
  });
});

/*
 * G-492: a later host send to a child that failed on a policy refusal is a
 * NEW turn. (a) The failed run stays failed: no later event, status or
 * terminal names its run id, and the new turn has a distinct run id. (b) In
 * the new turn a model re-calling the revoked tool is refused by the policy,
 * and the step's later calls do not run on their consumed approvals: they
 * park for a fresh approval. 0 handlers. (c) A model that just answers lets
 * the new run complete on its own.
 */
describe('G-492: a send after the policy failure is a new turn', () => {
  const calls = (...names: Name[]): LlmResponse => ({text: '', finishReason: 'tool_calls', costUsd: 0, toolCalls: names.map(name => ({id: `n-${name}`, name, arguments: {}}))});

  async function failed(later: LlmResponse[], gated: Name[] = ['lookup', 'other']) {
    const s = await setup({gated, first: gated, later});
    const r = await revokeAndResume(s);
    expect((r.threw as HarnessError).code).toBe('call_not_authorized');
    const failure = r.after.find(event => event.type === 'run.failed') as Extract<HarnessEvent, {type: 'run.failed'}>;
    expect(failure).toBeDefined();
    const run = await r.child().run();
    expect(run).toMatchObject({id: failure.runId, status: 'failed'});
    const mark = s.seen.length;
    const named = () => s.seen.slice(mark).filter(event => 'runId' in event && event.runId === failure.runId);

    return {s, r, failedRunId: failure.runId, mark, named};
  }

  for (const prompt of ['', 'again']) {
    it(`(a)+(c) a send (${prompt === '' ? 'empty resume' : 'new message'}) after the failure is a NEW run that completes on its own; the failed run stays failed`, async () => {
      const {s, r, failedRunId, named} = await failed([{text: 'done', finishReason: 'stop', costUsd: 0}]);
      const response = await s.runtime.send(r.child(), prompt);

      expect(response.finishReason).toBe('stop');
      expect(response.runId).not.toBe(failedRunId);
      expect(await r.child().run()).toMatchObject({id: response.runId, status: 'completed'});
      // Nothing later names the failed run: its terminal event stands.
      expect(named()).toEqual([]);
      expect(s.state.handlers).toEqual({lookup: 0, other: 0});
    });
  }

  it('(b) the new turn re-calling the revoked tool and the other one parks both for a FRESH approval; 0 handlers', async () => {
    const {s, r, failedRunId, named} = await failed([calls('lookup', 'other')]);
    const response = await s.runtime.send(r.child(), 'again');

    expect(response.finishReason).toBe('awaiting_approval');
    expect(response.runId).not.toBe(failedRunId);
    const fresh = await pendingIds(r.child());
    expect(fresh).toHaveLength(2);
    expect(fresh.some(id => r.ids.includes(id))).toBe(false);
    expect(s.state.handlers).toEqual({lookup: 0, other: 0});
    expect(named()).toEqual([]);
    // A resume with no new decision runs nothing on the consumed approvals.
    await s.runtime.send(r.child(), '').catch(() => undefined);
    expect(s.state.handlers).toEqual({lookup: 0, other: 0});
  });

  it('(b) approving the re-call while the grant is still revoked fails the new run too; 0 handlers', async () => {
    const {s, r, failedRunId, named} = await failed([calls('lookup', 'other')]);
    await s.runtime.send(r.child(), 'again');
    for (const id of await pendingIds(r.child())) await recordApproval(r.child(), id, true);
    const requests = s.state.requests;
    let threw: unknown = null;
    try {
      await s.runtime.send(r.child(), '');
    } catch (error) {
      threw = error;
    }

    expect((threw as HarnessError).code).toBe('call_not_authorized');
    expect(s.state.requests).toBe(requests);
    expect(s.state.handlers).toEqual({lookup: 0, other: 0});
    const run = await r.child().run();
    expect(run).toMatchObject({status: 'failed'});
    expect(run!.id).not.toBe(failedRunId);
    expect(named()).toEqual([]);
  });

  it('(b) a re-call of the revoked tool that needs no approval is refused by the policy; 0 handlers', async () => {
    // `other` is the gated one here, so the child parks on it; the new turn
    // calls `lookup`, which no person is asked about: the policy refuses it.
    const s = await setup({gated: ['other'], first: ['other'], later: [calls('lookup', 'other')]});
    const subagent = s.modes.resolve('lead').subagents.worker!;
    await new SubagentRunner(s.harness, s.runtime).run(subagent, s.parent, RunContext.root('root', new RunBudget(8)), 'root', 'go');
    const child = () => s.harness.for(s.parent.participant).session(subagent.scopeUnder(s.parent.scope));
    s.state.granted = false;
    let threw: unknown = null;
    try {
      await s.runtime.send(child(), 'again');
    } catch (error) {
      threw = error;
    }

    expect((threw as HarnessError).code).toBe('call_not_authorized');
    expect(s.state.handlers).toEqual({lookup: 0, other: 0});
  });
});
