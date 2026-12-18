import {mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {describe, expect, it} from 'vitest';
import {AgentRuntime, FileSessionStore, HarnessEvents, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordApproval, recordDecisions,
  type HarnessEvent, type JsonObject, type JsonValue, type LlmResponse} from '../src/index.js';

/*
 * A paused step with no offer record the harness can verify (a host's step,
 * or one an earlier version parked) never runs a call: it can only be denied.
 * A batch with no denial in it is refused before anything is recorded; in a
 * batch with one, each approval is recorded as a denial, by policy. The
 * resume then answers every open call once, in one write, runs none, and the
 * run moves on; the step is closed. A resume with an approval standing (one
 * an earlier version recorded) or nothing denied is refused, nothing written.
 */

const REFUSED = {code: 'offer_probe_required', message: 'This run may not resume (offer_probe_required): the step it resumes has no offer record the harness can verify, so none of its calls may run.'};
const CONVERTED = 'Tool call was not run because its step has no offer record the harness can verify';
const UNDECIDED = 'No approval response provided';
const DENIED = 'User denied tool execution';

const names = ['alpha', 'bravo', 'charlie'] as const;
type Name = typeof names[number];
type Shape = 'harness row without a stamp' | '0.11.x row without the harness flag' | 'host step';

async function rig(shape: Shape, options: {maxSteps?: number; approvedBefore?: boolean} = {}) {
  const handlers: Record<Name, number> = {alpha: 0, bravo: 0, charlie: 0};
  const state = {requests: 0};
  const client = async (): Promise<LlmResponse> => {
    state.requests += 1;
    if (state.requests === 1) return {text: '', finishReason: 'tool_calls', costUsd: 0, toolCalls: names.map(name => ({id: `c-${name}`, name, arguments: {}}))};
    return {text: 'done', finishReason: 'stop', costUsd: 0};
  };
  const modes = new ModeRegistry({default: 'lead', modes: {lead: {system_prompt: 'Lead.', tools: [...names], max_steps: options.maxSteps ?? 10, requires_approval: [...names]}}});
  const tools = new ToolRegistry();
  for (const name of names) tools.register({name, handle: () => { handlers[name] += 1; return `ran:${name}`; }});
  const store = new FileSessionStore(await mkdtemp(join(tmpdir(), 'legacy-park-')));
  const events = new HarnessEvents();
  const seen: HarnessEvent[] = [];
  events.listen(event => { seen.push(event); });
  const runtime = new AgentRuntime({client, modes, tools, events});
  const harness = new PrismHarness({drivers: {memory: () => new MemorySessionStore(), files: () => store}, stores: {ephemeral: 'files', durable: 'files'}, runtime});
  const session = () => harness.for({type: 'User', id: 1}).session('support');
  const first = session();
  await first.usingMode('lead'); await first.usingProvider('anthropic'); await first.usingModel('m');

  const approvals = async (): Promise<string[]> => {
    const rows = (await session().thread().messages()).map(e => e.message);
    const parked = [...rows].reverse().find(row => Array.isArray(row.tool_approval_requests) && row.tool_approval_requests.length > 0);
    return ((parked?.tool_approval_requests ?? []) as {approval_id: string}[]).map(request => request.approval_id);
  };

  if (shape === 'host step') {
    // A step a host recorded: the runtime stored no offer of its own on it.
    state.requests = 1;
    await session().thread().record([
      {type: 'user', content: 'go'},
      {type: 'assistant', content: '', additional_content: {}, tool_calls: names.map(name => ({id: `c-${name}`, name, arguments: {}})),
        tool_approval_requests: names.map(name => ({approval_id: `apr-${name}`, tool_call_id: `c-${name}`, arguments_format: 1}))},
    ]);
  } else {
    await runtime.send(first, 'go');
    // An earlier version may have recorded an approval already.
    if (options.approvedBefore === true) for (const id of await approvals()) await recordApproval(session(), id, true);
    // The paused step as an earlier version stored it: no offer flag, no
    // park mark, and (0.11.x) no harness flag on the entry either.
    const key = (session().thread() as unknown as {key: string}).key;
    const log = (await store.readLog(key)) ?? [];
    let at = log.length - 1;
    while (at >= 0 && !Array.isArray((log[at]!.message as JsonObject).tool_approval_requests)) at -= 1;
    expect(at).toBeGreaterThanOrEqual(0);
    const message = structuredClone(log[at]!.message as JsonObject);
    delete message.harness_unsupplied;
    delete message.harness_park_mark;
    const entry: JsonObject = {...log[at]!, message};
    if (shape === '0.11.x row without the harness flag') delete entry.harness;
    log[at] = entry;
    await store.clearLog(key);
    await store.appendLog(key, log);
  }

  const decide = async (decisions: Partial<Record<Name, boolean>>): Promise<void> => {
    const ids = await approvals();
    const batch = names.flatMap((name, index) => (decisions[name] === undefined ? [] : [{approvalId: ids[index]!, approved: decisions[name]!}]));
    await recordDecisions(session(), batch);
  };
  const resume = async (prompt = ''): Promise<unknown> => {
    try {
      await runtime.send(session(), prompt);
      return null;
    } catch (error) {
      return error;
    }
  };
  const resultRows = async (): Promise<JsonObject[]> => (await session().thread().messages()).map(e => e.message)
    .filter(row => Array.isArray(row.tool_results) && (row.tool_results as JsonValue[]).length > 0);
  const results = async (): Promise<Record<string, string[]>> => {
    const out: Record<string, string[]> = {};
    for (const row of await resultRows()) {
      for (const result of row.tool_results as {tool_name: string; result: string}[]) (out[result.tool_name] ??= []).push(result.result);
    }
    return out;
  };
  const count = async (): Promise<number> => (await session().thread().messages()).length;

  return {handlers, state, seen, decide, resume, resultRows, results, count, approvals, session};
}

const shapes: Shape[] = ['harness row without a stamp', '0.11.x row without the harness flag', 'host step'];

describe('a paused step with no offer record the harness can verify can only be denied', () => {
  for (const shape of shapes) {
    describe(shape, () => {
      for (const [label, decisions] of [
        ['approved only', {alpha: true, bravo: true, charlie: true}],
        ['approved, the rest undecided', {bravo: true}],
      ] as [string, Partial<Record<Name, boolean>>][]) {
        it(`refuses the decision before anything is recorded, and the resume (${label})`, async () => {
          const r = await rig(shape);
          const before = await r.count();

          await expect(r.decide(decisions)).rejects.toMatchObject(REFUSED);
          expect(await r.count()).toBe(before);
          expect(await r.resume()).toMatchObject(REFUSED);
          expect(await r.count()).toBe(before);
          expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
          expect(r.seen.filter(event => event.type.startsWith('tool_') && event.type !== 'tool_approval_asked')).toEqual([]);
          expect(r.state.requests).toBe(1);
        });
      }

      it('refuses a resume with nothing decided, writing nothing', async () => {
        const r = await rig(shape);
        const before = await r.count();

        expect(await r.resume()).toMatchObject(REFUSED);
        expect(await r.count()).toBe(before);
        expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
        expect(r.state.requests).toBe(1);
      });

      for (const [label, decisions] of [
        ['all denied', {alpha: false, bravo: false, charlie: false}],
        ['approvals beside a denial', {alpha: true, bravo: false, charlie: true}],
        ['a denial beside an undecided call', {alpha: false}],
      ] as [string, Partial<Record<Name, boolean>>][]) {
        it(`records approvals as denials, answers every call once in one write, runs none, and moves on (${label})`, async () => {
          const r = await rig(shape);
          await r.decide(decisions);
          const rowsBefore = (await r.resultRows()).length;
          const seen = r.seen.length;

          expect(await r.resume()).toBeNull();

          expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
          // ONE write answers the step.
          expect((await r.resultRows()).length).toBe(rowsBefore + 1);
          const results = await r.results();
          for (const name of names) {
            const decision = decisions[name];
            expect(results[name]).toEqual([decision === undefined ? UNDECIDED : decision ? CONVERTED : DENIED]);
          }
          // Its only outcome is a denial: an approval's by policy.
          const toolEvents = r.seen.slice(seen).filter(event => event.type.startsWith('tool_')) as (HarnessEvent & {decidedBy?: string})[];
          expect(toolEvents.map(event => event.type)).toEqual(['tool_denied', 'tool_denied', 'tool_denied']);
          // The run moves on: the model is asked again.
          expect(r.state.requests).toBe(2);

          // The step is closed: a later approval and resume run nothing.
          await r.decide({alpha: true, bravo: true, charlie: true}).catch(() => undefined);
          await r.resume();
          expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
        });
      }

      it('takes no model step past a spent allowance', async () => {
        const r = await rig(shape, {maxSteps: 1});
        await r.decide({alpha: false, bravo: false, charlie: false});
        await r.resume();

        expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
        expect(r.state.requests).toBe(1);
      });
    });
  }

  it('never runs a step an earlier version parked and approved but did not start: refused until denied', async () => {
    const r = await rig('0.11.x row without the harness flag', {approvedBefore: true});
    const before = await r.count();

    expect(await r.resume()).toMatchObject(REFUSED);
    expect(await r.count()).toBe(before);
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});

    // A denial of each revokes its approval; then the resume answers them.
    await r.decide({alpha: false, bravo: false, charlie: false});
    expect(await r.resume()).toBeNull();
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    expect(await r.results()).toEqual({alpha: [DENIED], bravo: [DENIED], charlie: [DENIED]});
  });

  it('a denial on a step an earlier version parked and approved also denies the approvals it did not name, so the resume answers the step', async () => {
    const r = await rig('0.11.x row without the harness flag', {approvedBefore: true});

    await r.decide({alpha: false});
    expect(await r.resume()).toBeNull();
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    expect(await r.results()).toEqual({alpha: [DENIED], bravo: [CONVERTED], charlie: [CONVERTED]});

    // The step is closed: a later approval and resume run nothing.
    await r.decide({alpha: true, bravo: true, charlie: true}).catch(() => undefined);
    await r.resume();
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
  });

  it('a new message supersedes a step an earlier version parked and approved', async () => {
    const r = await rig('0.11.x row without the harness flag', {approvedBefore: true});

    expect(await r.resume('Something else.')).toBeNull();
    expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
    // Each call has its one outcome, and none ran.
    const results = await r.results();
    for (const name of names) expect(results[name]).toHaveLength(1);
    expect(await r.approvals()).not.toEqual([]);
    expect(r.state.requests).toBe(2);
  });
});
