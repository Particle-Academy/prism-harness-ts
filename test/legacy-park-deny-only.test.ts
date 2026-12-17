import {mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {describe, expect, it} from 'vitest';
import {AgentRuntime, FileSessionStore, HarnessEvents, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordApproval,
  type HarnessEvent, type JsonObject, type JsonValue, type LlmResponse} from '../src/index.js';

/*
 * A step parked by an earlier version, with no offer record the harness can
 * verify (no harness_unsupplied), never runs an approved call. It can only be
 * denied: a resume with at least one denial answers every open call with one
 * outcome that is not a run, in one write, and the run moves on; the step is
 * then closed. Approvals alone, or no decision at all, refuse the resume and
 * write nothing.
 */

// Placeholders until the reference's own code and text are settled.
const REFUSED_CODE = 'offer_probe_required';
const NOT_VERIFIED = 'Tool call was not run because its step has no offer record the harness can verify';
const UNDECIDED = 'No approval response provided';

const names = ['alpha', 'bravo', 'charlie'] as const;
type Name = typeof names[number];
type Shape = 'harness row without a stamp' | '0.11.x row without the harness flag';

async function rig(shape: Shape, maxSteps = 10) {
  const handlers: Record<Name, number> = {alpha: 0, bravo: 0, charlie: 0};
  const state = {requests: 0};
  const client = async (): Promise<LlmResponse> => {
    state.requests += 1;
    if (state.requests === 1) return {text: '', finishReason: 'tool_calls', costUsd: 0, toolCalls: names.map(name => ({id: `c-${name}`, name, arguments: {}}))};
    return {text: 'done', finishReason: 'stop', costUsd: 0};
  };
  const modes = new ModeRegistry({default: 'lead', modes: {lead: {system_prompt: 'Lead.', tools: [...names], max_steps: maxSteps, requires_approval: [...names]}}});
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
  await runtime.send(first, 'go');

  // The paused step as an earlier version stored it: no offer record, no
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

  const approvals = async (): Promise<string[]> => {
    const rows = (await session().thread().messages()).map(e => e.message);
    const parked = [...rows].reverse().find(row => Array.isArray(row.tool_approval_requests) && row.tool_approval_requests.length > 0);
    return ((parked?.tool_approval_requests ?? []) as {approval_id: string}[]).map(request => request.approval_id);
  };
  const decide = async (decisions: Partial<Record<Name, boolean>>): Promise<void> => {
    const ids = await approvals();
    for (const [index, name] of names.entries()) {
      const decision = decisions[name];
      if (decision !== undefined) await recordApproval(session(), ids[index]!, decision);
    }
  };
  const resume = async (): Promise<unknown> => {
    try {
      await runtime.send(session(), '');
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

  return {handlers, state, seen, decide, resume, resultRows, results, count};
}

const shapes: Shape[] = ['harness row without a stamp', '0.11.x row without the harness flag'];

describe('a step parked by an earlier version can only be denied', () => {
  for (const shape of shapes) {
    describe(shape, () => {
      for (const [label, decisions] of [
        ['approved only', {alpha: true, bravo: true, charlie: true}],
        ['undecided', {}],
        ['partly approved, the rest undecided', {bravo: true}],
      ] as [string, Partial<Record<Name, boolean>>][]) {
        it(`refuses the resume and writes nothing (${label})`, async () => {
          const r = await rig(shape);
          await r.decide(decisions);
          const before = await r.count();
          const seen = r.seen.length;

          expect(await r.resume()).toMatchObject({code: REFUSED_CODE});
          expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
          expect(await r.count()).toBe(before);
          expect(r.seen.slice(seen).filter(event => event.type.startsWith('tool_'))).toEqual([]);
          expect(r.state.requests).toBe(1);
        });
      }

      for (const [label, decisions] of [
        ['all denied', {alpha: false, bravo: false, charlie: false}],
        ['approvals beside a denial', {alpha: true, bravo: false, charlie: true}],
        ['a denial beside an undecided call', {alpha: false, bravo: true}],
      ] as [string, Partial<Record<Name, boolean>>][]) {
        it(`answers every call once, runs none, and moves on (${label})`, async () => {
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
            expect(results[name]).toEqual([decision === undefined ? UNDECIDED : decision ? NOT_VERIFIED : 'User denied tool execution']);
          }
          // Its only outcome is a denial.
          const toolEvents = r.seen.slice(seen).filter(event => event.type.startsWith('tool_'));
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
        const r = await rig(shape, 1);
        await r.decide({alpha: false, bravo: false, charlie: false});
        await r.resume();

        expect(r.handlers).toEqual({alpha: 0, bravo: 0, charlie: 0});
        expect(r.state.requests).toBe(1);
      });
    });
  }
});
