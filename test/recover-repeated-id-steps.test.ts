import { mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  FileSessionStore,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type HarnessEvent,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// A host recovers threads whose stored steps repeat a call id (or whose stored
// provider content does not match their calls), written by releases that did
// not check ids when a step was received. Every thread here starts from rows
// the PUBLISHED 0.11.3 stored (test/fixtures/recovery-0.11.3, the store file
// as it was right after the first send), or from rows a store already holds.
// The checks read only the store's bytes, what ran, what was sent and the
// events. Offline.

const REPEATED_REASON = 'Tool call was not run because its step cannot be replayed: two of its calls shared an id';
const MISMATCH_REASON = 'Tool call was not run because its step cannot be replayed: its stored content does not match its calls';
const RECOVERED_AT = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$/;
const FIXTURES = join(import.meta.dirname, 'fixtures', 'recovery-0.11.3');
/** The 0.11.3 store's file name for the thread of User 7's 'strand' session. */
const THREAD_FILE = '011b31c47251ef3257fd8c02d96c0427.jsonl';

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

interface Rig {
  dir: string;
  store: FileSessionStore;
  session: Session;
  agent: AgentRuntime;
  events: HarnessEvent[];
  requests: LlmRequest[];
  ran: string[];
  bytes: () => string;
  lines: () => JsonObject[];
}

function rig(fixture: string | null, gated = true): Rig {
  const dir = mkdtempSync(join(process.env.TMP ?? tmpdir(), 'recover-'));
  if (fixture !== null) writeFileSync(join(dir, THREAD_FILE), readFileSync(join(FIXTURES, `${fixture}.jsonl`)));
  const store = new FileSessionStore(dir);
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), files: () => store },
    stores: { ephemeral: 'memory', durable: 'files' },
  });
  const session = harness.for({ type: 'User', id: 7 }).session('strand');
  const ran: string[] = [];
  const tools = new ToolRegistry().register({ name: 'lookup', handle: (args: JsonObject) => { ran.push(String(args.q)); return 'found'; } });
  const modes = new ModeRegistry({ modes: { m: { system_prompt: 'sys', tools: ['lookup'], requires_approval: gated ? ['lookup'] : [] } }, default: 'm' });
  const requests: LlmRequest[] = [];
  const client = async (request: LlmRequest): Promise<LlmResponse> => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return { text: 'done', finishReason: 'stop' }; };
  const events: HarnessEvent[] = [];
  const bus = new HarnessEvents();
  bus.listen((event) => { events.push(event); });
  const agent = new AgentRuntime({ client, modes, tools, events: bus });
  const file = (): string => join(dir, readdirSync(dir).find((name) => name.endsWith('.jsonl'))!);
  const bytes = (): string => readFileSync(file(), 'utf8');
  const lines = (): JsonObject[] => bytes().split('\n').filter((line) => line !== '').map((line) => JSON.parse(line) as JsonObject);
  return { dir, store, session, agent, events, requests, ran, bytes, lines };
}

const recoveryEvents = (r: Rig): HarnessEvent[] => r.events.filter((event) => event.type === 'step_marked_unreplayable' || event.type === 'recovery_row_ignored');

const cases: { fixture: string; ids: string[]; gated: boolean }[] = [
  { fixture: 'anthropic-same-id-gated', ids: ['toolu_1', 'toolu_1'], gated: true },
  { fixture: 'anthropic-same-id-ungated', ids: ['toolu_1', 'toolu_1'], gated: false },
  { fixture: 'openai-same-call-id-gated', ids: ['call_1', 'call_1'], gated: true },
  { fixture: 'openai-same-call-id-ungated', ids: ['call_1', 'call_1'], gated: false },
  { fixture: 'openai-same-item-id-gated', ids: ['call_1', 'call_1'], gated: true },
  { fixture: 'openai-same-item-id-ungated', ids: ['call_1', 'call_1'], gated: false },
];

describe('recoverRepeatedIdSteps on threads the published 0.11.3 stored', () => {
  for (const { fixture, ids, gated } of cases) {
    it(`${fixture}: a dry run writes nothing; recovery appends one row, the next send works and sends none of the step's ids; a second recovery changes no byte`, async () => {
      const r = rig(fixture, gated);
      const before = r.bytes();
      const step = r.lines().find((line) => (line.message as JsonObject).type === 'assistant')!;
      const position = step.position as number;

      const dry = await r.agent.recoverRepeatedIdSteps(r.session, { dryRun: true });
      expect(dry).toEqual([{ session_key: r.session.key(), position, call_ids: ids }]);
      expect(r.bytes()).toBe(before);
      expect(recoveryEvents(r)).toEqual([]);

      const marked = await r.agent.recoverRepeatedIdSteps([r.session]);
      expect(marked).toEqual(dry);
      const after = r.bytes();
      expect(after.startsWith(before)).toBe(true);
      const appended = after.slice(before.length).split('\n').filter((line) => line !== '').map((line) => JSON.parse(line) as JsonObject);
      expect(appended).toHaveLength(1);
      const [row] = appended;
      expect(row!.harness).toBe(true);
      const payload = row!.message as JsonObject;
      const unreplayable = payload.unreplayable as JsonObject;
      expect(Object.keys(payload)).toEqual(['type', 'tool_results', 'tool_approval_responses', 'harness_answers_step', 'recovery_denial', 'unreplayable', 'harness']);
      expect(payload.type).toBe('tool_result');
      expect(payload.harness_answers_step).toEqual({ position });
      expect(payload.recovery_denial).toEqual({ code: 'recovered_unreplayable' });
      expect(Object.keys(unreplayable)).toEqual(['reason', 'recovered_at', 'position']);
      expect(unreplayable.reason).toBe('repeated_call_id');
      expect(unreplayable.position).toBe(position);
      expect(String(unreplayable.recovered_at)).toMatch(RECOVERED_AT);
      expect(payload.harness).toBe(true);
      const calls = (step.message as JsonObject).tool_calls as JsonObject[];
      const requests = (step.message as JsonObject).tool_approval_requests as JsonObject[];
      if (gated) {
        // Both calls were waiting on a person: each closes as not run.
        expect(payload.tool_results).toEqual(calls.map((call) => ({
          tool_call_id: call.id, tool_name: call.name, args: call.arguments, result: REPEATED_REASON,
          tool_call_result_id: call.result_id, artifacts: [], code: 'recovered_unreplayable',
        })));
        expect(payload.tool_approval_responses).toEqual(requests.map((request) => ({
          approval_id: request.approval_id, approved: false, reason: REPEATED_REASON, code: 'recovered_unreplayable',
        })));
      } else {
        // The ungated calls ran when the step was taken: nothing is open.
        expect(payload.tool_results).toEqual([]);
        expect(payload.tool_approval_responses).toEqual([]);
      }
      expect(recoveryEvents(r)).toEqual([{ type: 'step_marked_unreplayable', sessionKey: r.session.key(), position, callIds: ids }]);

      // The next send works, sends none of the step's ids, and runs nothing.
      const next = await r.agent.send(r.session, 'next');
      expect(next.finishReason).toBe('stop');
      const sent = JSON.stringify(r.requests.at(-1));
      for (const id of new Set(ids)) expect(sent).not.toContain(id);
      expect(sent).not.toContain('recovered_unreplayable');
      expect(sent).not.toContain('unreplayable');
      expect(r.ran).toEqual([]);

      // A decision sent afterwards for the step's approvals runs nothing.
      for (const request of requests) {
        const error = await recordApproval(r.session, String(request.approval_id), true).then(() => null, (e: unknown) => e);
        expect((error as { code?: string } | null)?.code).toBe('approval_not_pending');
      }
      await r.agent.send(r.session, '');
      expect(r.ran).toEqual([]);

      // Idempotent: a second recovery returns nothing and changes no byte.
      const settled = r.bytes();
      expect(await r.agent.recoverRepeatedIdSteps(r.session)).toEqual([]);
      expect(await r.agent.recoverRepeatedIdSteps(r.session, { dryRun: true })).toEqual([]);
      expect(r.bytes()).toBe(settled);
    });
  }

  for (const fixture of ['openai-same-item-id-distinct-call-id-gated', 'openai-same-item-id-distinct-call-id-ungated']) {
    it(`${fixture}: calls stored under distinct ids are not marked, and nothing is written`, async () => {
      const r = rig(fixture, fixture.endsWith('-gated'));
      const before = r.bytes();
      expect(await r.agent.recoverRepeatedIdSteps(r.session)).toEqual([]);
      expect(r.bytes()).toBe(before);
    });
  }
});

/** A stored thread row, as rows a store already holds (another writer, or an older release). */
const assistant = (calls: { id: string; resultId?: string | null; q: string }[], requests: [string, string][], additional: JsonObject = {}): JsonObject => ({
  type: 'assistant', content: '', additional_content: additional, harness_tool_names: ['lookup'],
  tool_calls: calls.map((call) => ({ id: call.id, name: 'lookup', arguments: { q: call.q }, result_id: call.resultId ?? null, reasoning_id: null, reasoning_summary: null })),
  tool_approval_requests: requests.map(([approval, call]) => ({ approval_id: approval, tool_call_id: call, arguments_format: 1 })),
});

/** Entries appended to the thread's log as a store holds them, with an origin mark of the caller's choosing. */
async function appendRaw(r: Rig, messages: JsonObject[], harness: boolean): Promise<void> {
  const key = `${r.session.key()}:thread`;
  const length = (await r.store.logLength(key)) ?? 0;
  await r.store.appendLog(key, messages.map((message, index) => ({
    position: length + index + 1, message, run_id: null, recorded_at: '2026-12-01T00:00:00.000Z', ...(harness ? { harness: true } : {}),
  })));
}

describe('recovery: the wider predicate, the stored-content check, and an older step only the marked step superseded', () => {
  it('a step whose approval requests repeat an approval id, or a result id, is marked', async () => {
    const r = rig(null);
    await appendRaw(r, [
      { type: 'user', content: 'a' },
      assistant([{ id: 'a1', q: '1' }, { id: 'a2', q: '2' }], [['apr_x', 'a1'], ['apr_x', 'a2']]),
      { type: 'user', content: 'b' },
      assistant([{ id: 'fc_1', resultId: 'call_9', q: '3' }, { id: 'fc_2', resultId: 'call_9', q: '4' }], []),
    ], false);
    const marked = await r.agent.recoverRepeatedIdSteps(r.session);
    expect(marked.map((step) => [step.position, step.call_ids])).toEqual([[2, ['a1', 'a2']], [4, ['call_9', 'call_9']]]);
  });

  it('a step whose stored provider content names other calls is marked stored_content_mismatch, with its own reason', async () => {
    const r = rig(null);
    await appendRaw(r, [
      { type: 'user', content: 'a' },
      assistant([{ id: 'fc_1', resultId: 'call_1', q: '1' }], [['apr_1', 'fc_1']], {
        output_items: [{ type: 'function_call', id: 'fc_OTHER', call_id: 'call_1', name: 'lookup', arguments: '{"q":"1"}' }],
      }),
    ], true);
    const marked = await r.agent.recoverRepeatedIdSteps(r.session);
    expect(marked).toEqual([{ session_key: r.session.key(), position: 2, call_ids: ['call_1'] }]);
    const payload = r.lines().at(-1)!.message as JsonObject;
    expect((payload.unreplayable as JsonObject).reason).toBe('stored_content_mismatch');
    expect((payload.tool_results as JsonObject[]).map((entry) => [entry.result, entry.code])).toEqual([[MISMATCH_REASON, 'recovered_unreplayable']]);
    await r.agent.send(r.session, 'next');
    expect(JSON.stringify(r.requests.at(-1))).not.toContain('fc_OTHER');
    expect(r.ran).toEqual([]);
  });

  it('an older parked step that only the marked step superseded gets the replaced denial, and approving it runs nothing', async () => {
    const r = rig(null);
    await appendRaw(r, [
      { type: 'user', content: 'a' },
      assistant([{ id: 'old_1', q: 'old' }], [['apr_old', 'old_1']]),
      assistant([{ id: 'dup', q: '1' }, { id: 'dup', q: '2' }], [['apr_d1', 'dup'], ['apr_d2', 'dup']]),
    ], false);
    const before = r.lines().length;
    await r.agent.recoverRepeatedIdSteps(r.session);
    const appended = r.lines().slice(before).map((line) => line.message as JsonObject);
    expect(appended).toHaveLength(2);
    expect(appended[0]).toEqual({
      type: 'tool_result',
      tool_results: [{ tool_call_id: 'old_1', tool_name: 'lookup', args: { q: 'old' }, result: 'Tool call was not run because a later step replaced it', tool_call_result_id: null, artifacts: [] }],
      tool_approval_responses: [{ approval_id: 'apr_old', approved: false, reason: 'Tool call was not run because a later step replaced it' }],
      harness_replaced_step: { position: 2 },
    });
    expect((appended[1]!.unreplayable as JsonObject).position).toBe(3);
    const stored = r.bytes();
    const decision = await recordApproval(r.session, 'apr_old', true).then(() => null, (e: unknown) => (e as { code?: string }).code);
    expect(decision).toBe('approval_not_pending');
    expect(r.bytes()).toBe(stored);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');
    expect(r.ran).toEqual([]);
    for (const request of r.requests) expect(JSON.stringify(request)).not.toContain('"approved":true');
  });
});

describe('the recovery row is honoured only where the harness wrote it for a flagged step', () => {
  const repeated = [
    { type: 'user', content: 'a' },
    assistant([{ id: 'dup', q: '1' }, { id: 'dup', q: '2' }], [['apr_1', 'dup'], ['apr_2', 'dup']]),
  ];
  const claimed = (position: number, extra: JsonObject = {}): JsonObject => ({
    type: 'tool_result', tool_results: [], tool_approval_responses: [],
    harness_answers_step: { position }, recovery_denial: { code: 'recovered_unreplayable' },
    unreplayable: { reason: 'repeated_call_id', recovered_at: '2026-12-01T00:00:00.000000Z', position }, harness: true, ...extra,
  });

  it('the store refuses a host write carrying unreplayable, recovery_denial or harness', async () => {
    const r = rig(null);
    for (const row of [
      { type: 'tool_result', tool_results: [], tool_approval_responses: [], unreplayable: { reason: 'repeated_call_id', recovered_at: 'x', position: 1 } },
      { type: 'tool_result', tool_results: [], tool_approval_responses: [], recovery_denial: { code: 'recovered_unreplayable' } },
      { type: 'tool_result', tool_results: [], tool_approval_responses: [], harness: true },
      { type: 'assistant', content: 'hi', tool_calls: [], harness: false },
    ]) {
      const error = await r.session.thread().record([row]).then(() => null, (e: unknown) => e);
      expect((error as { code?: string } | null)?.code).toBe('reserved_row_key');
    }
    // An untyped caller's origin that is not one of the harness's own writers is a public write.
    const untyped = r.session.thread().record.bind(r.session.thread()) as unknown as (rows: JsonObject[], runId: string | null, origin: unknown) => Promise<unknown>;
    for (const origin of ['x', null, 0, Symbol('other')]) {
      for (const row of [{ type: 'user', content: 'u', harness: true }, { type: 'user', content: 'u', harness: false }, { type: 'user', content: 'u', unreplayable: {} }]) {
        const error = await untyped([row], null, origin).then(() => null, (e: unknown) => e);
        expect((error as { code?: string } | null)?.code).toBe('reserved_row_key');
      }
    }
    expect((await r.session.thread().messages())).toEqual([]);
    // Ordinary host rows and the harness's own rows are written as before.
    await r.session.thread().record([{ type: 'user', content: 'ok' }]);
    await r.agent.send(r.session, 'again');
    expect((await r.session.thread().messages()).map(({ message }) => message.type)).toEqual(['user', 'user', 'assistant']);
  });

  it('a legacy row carrying harness:true without the harness origin stays readable, is ignored and recorded, and is never sent', async () => {
    const r = rig(null);
    await appendRaw(r, [...repeated, claimed(2)], false);
    const read = await r.session.thread().messages();
    expect(read).toHaveLength(3);
    await r.agent.send(r.session, 'next');
    expect(recoveryEvents(r)).toContainEqual({ type: 'recovery_row_ignored', sessionKey: r.session.key(), position: 3, claimed: 2 });
    expect(JSON.stringify(r.requests.at(-1))).not.toContain('recovered_unreplayable');
    // The step is not recovered by it: recovery still marks it.
    expect((await r.agent.recoverRepeatedIdSteps(r.session)).map((step) => step.position)).toEqual([2]);
  });

  it('a harness-origin recovery row claiming a step the checks do not flag is ignored and recorded; the step is still sent', async () => {
    const r = rig(null);
    await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'c1', q: '1' }], []), {
      type: 'tool_result', tool_results: [{ tool_call_id: 'c1', tool_name: 'lookup', args: { q: '1' }, result: 'found', tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [],
    }], false);
    await appendRaw(r, [claimed(2)], true);
    await r.agent.send(r.session, 'next');
    expect(recoveryEvents(r)).toContainEqual({ type: 'recovery_row_ignored', sessionKey: r.session.key(), position: 4, claimed: 2 });
    const sent = JSON.stringify(r.requests.at(-1));
    expect(sent).toContain('"c1"');
    expect(sent).not.toContain('recovered_unreplayable');
  });

  it('when two rows claim one position, the first the recovery writer wrote is honoured and the other is ignored and recorded', async () => {
    const r = rig(null);
    await appendRaw(r, repeated, false);
    await r.agent.recoverRepeatedIdSteps(r.session);
    await appendRaw(r, [claimed(2, { tool_results: [{ tool_call_id: 'dup', tool_name: 'lookup', args: { q: '1' }, result: 'claimed', tool_call_result_id: null, artifacts: [] }] })], true);
    await r.agent.send(r.session, 'next');
    expect(recoveryEvents(r)).toContainEqual({ type: 'recovery_row_ignored', sessionKey: r.session.key(), position: 4, claimed: 2 });
    const sent = JSON.stringify(r.requests.at(-1));
    expect(sent).not.toContain('"dup"');
    expect(sent).not.toContain('claimed');
    expect(r.ran).toEqual([]);
  });

  it('a recovery row whose answers-step position differs from its claim is ignored', async () => {
    const r = rig(null);
    await appendRaw(r, repeated, false);
    await appendRaw(r, [claimed(2, { harness_answers_step: { position: 1 } })], true);
    await r.agent.send(r.session, 'next');
    expect(recoveryEvents(r)).toContainEqual({ type: 'recovery_row_ignored', sessionKey: r.session.key(), position: 3, claimed: 2 });
  });
});

describe('a legacy host row carrying a recovery key is read as the ordinary row it is', () => {
  const parked = [{ type: 'user', content: 'a' }, assistant([{ id: 'c1', q: '1' }], [['apr_1', 'c1']])];

  it('a denial on a host row with host metadata in the harness key stands: a later approval is refused and nothing runs', async () => {
    const r = rig(null);
    await appendRaw(r, [...parked, {
      type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'apr_1', approved: false, reason: 'No.' }], harness: 'host-metadata',
    }], false);
    // The denial stands: an approval after it changes nothing stored.
    const stored = r.bytes();
    await recordApproval(r.session, 'apr_1', true);
    expect(r.bytes()).toBe(stored);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');
    expect(r.ran).toEqual([]);
  });

  it('a result a host recorded on such a row answers its call: the call is not run again', async () => {
    const r = rig(null);
    await appendRaw(r, [...parked, {
      type: 'tool_result',
      tool_results: [{ tool_call_id: 'c1', tool_name: 'lookup', args: { q: '1' }, result: 'host ran it', tool_call_result_id: null, artifacts: [] }],
      tool_approval_responses: [{ approval_id: 'apr_1', approved: true }],
      harness: 'host-metadata',
    }], false);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');
    expect(r.ran).toEqual([]);
    const sent = JSON.stringify(r.requests.at(-1));
    expect(sent).toContain('host ran it');
    expect(sent.split('host ran it')).toHaveLength(2);
  });

  // No reader drops a row the honouring check did not honour: every
  // recovery-shaped row below is honoured by nothing (no flagged step, or no
  // harness origin), so its result reaches the wire and its call never runs.
  const shapes: [string, JsonObject, boolean][] = [
    ['harness metadata', { harness: 'host-metadata' }, false],
    ['harness: false', { harness: false }, false],
    ['harness: true with no harness origin', { harness: true }, false],
    ['an unreplayable claim on the unflagged step', { unreplayable: { reason: 'repeated_call_id', recovered_at: '2026-12-01T00:00:00.000000Z', position: 2 } }, false],
    ['a recovery_denial note', { recovery_denial: { code: 'recovered_unreplayable' } }, false],
    ['every recovery key, harness origin, claiming the unflagged step', {
      harness_answers_step: { position: 2 }, recovery_denial: { code: 'recovered_unreplayable' },
      unreplayable: { reason: 'repeated_call_id', recovered_at: '2026-12-01T00:00:00.000000Z', position: 2 }, harness: true,
    }, true],
  ];
  for (const [name, keys, origin] of shapes) {
    it(`a result row carrying ${name} that nothing honours is read and sent as the row it is`, async () => {
      const r = rig(null);
      await appendRaw(r, parked, false);
      await appendRaw(r, [{
        type: 'tool_result',
        tool_results: [{ tool_call_id: 'c1', tool_name: 'lookup', args: { q: '1' }, result: 'answered elsewhere', tool_call_result_id: null, artifacts: [] }],
        tool_approval_responses: [{ approval_id: 'apr_1', approved: true }],
        ...keys,
      }], origin);
      await r.agent.send(r.session, '');
      await r.agent.send(r.session, 'next');
      expect(r.ran).toEqual([]);
      expect(JSON.stringify(r.requests.at(-1)).split('answered elsewhere')).toHaveLength(2);
      expect(recoveryEvents(r).filter((event) => event.type === 'recovery_row_ignored')).toContainEqual(expect.objectContaining({ position: 3 }));
    });
  }

  it('a host result row whose mark names a marked step answers the step whose segment holds it, as every outcome reader reads it', async () => {
    const r = rig(null);
    await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'dup', q: '1' }, { id: 'dup', q: '2' }], [])], true);
    await r.agent.recoverRepeatedIdSteps(r.session);
    const at = r.lines().length;
    await appendRaw(r, [assistant([{ id: 'c1', q: 'clean' }], [['apr_c1', 'c1']]), {
      type: 'tool_result',
      tool_results: [{ tool_call_id: 'c1', tool_name: 'lookup', args: { q: 'clean' }, result: 'HOST_ANSWER', tool_call_result_id: null, artifacts: [] }],
      tool_approval_responses: [{ approval_id: 'apr_c1', approved: true }],
      harness_answers_step: { position: 2 },
    }], false);
    expect(at).toBe(3);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');
    expect(r.ran).toEqual([]);
    expect(JSON.stringify(r.requests.at(-1)).split('HOST_ANSWER')).toHaveLength(2);
  });

  for (const key of ['unreplayable', 'recovery_denial'] as const) {
    it(`a host denial row carrying ${key} that claims no flagged step keeps its denial`, async () => {
      const r = rig(null);
      await appendRaw(r, [...parked, {
        type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'apr_1', approved: false, reason: 'No.' }], [key]: { note: 'host' },
      }], false);
      const stored = r.bytes();
      await recordApproval(r.session, 'apr_1', true);
      expect(r.bytes()).toBe(stored);
      await r.agent.send(r.session, '');
      expect(r.ran).toEqual([]);
    });
  }
});

describe('a call recovery denied never runs later, whatever reads the thread afterwards', () => {
  it('after recovery, a runtime on another provider and model, with every approval then approved, runs nothing and sends none of the step', async () => {
    const r = rig(null);
    await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'dup', q: '1' }, { id: 'dup', q: '2' }], [['apr_1', 'dup'], ['apr_2', 'dup']])], false);
    await r.agent.recoverRepeatedIdSteps(r.session);
    const ran: string[] = [];
    const requests: LlmRequest[] = [];
    await r.session.usingProvider('anthropic');
    await r.session.usingModel('another-model');
    const later = new AgentRuntime({
      client: async (request: LlmRequest): Promise<LlmResponse> => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return { text: 'done', finishReason: 'stop' }; },
      modes: new ModeRegistry({ modes: { m: { system_prompt: 'sys', tools: ['lookup'], requires_approval: ['lookup'] } }, default: 'm' }),
      tools: new ToolRegistry().register({ name: 'lookup', handle: (args: JsonObject) => { ran.push(String(args.q)); return 'found'; } }),
    });
    for (const id of ['apr_1', 'apr_2']) await recordApproval(r.session, id, true).catch(() => undefined);
    await later.send(r.session, '');
    await later.send(r.session, 'next');
    expect(ran).toEqual([]);
    expect(r.ran).toEqual([]);
    expect(requests.at(-1)!.provider).toBe('anthropic');
    for (const request of requests) expect(JSON.stringify(request)).not.toContain('"dup"');
  });

  it('a recovery row the harness wrote for a step the checks no longer flag is not honoured as a mark, but its denials stand: the step is sent, and approving its calls runs nothing', async () => {
    const r = rig(null);
    await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'c1', q: '1' }, { id: 'c2', q: '2' }], [['apr_1', 'c1'], ['apr_2', 'c2']])], false);
    // The row recovery writes, as a release whose checks flagged this step wrote it.
    await appendRaw(r, [{
      type: 'tool_result',
      tool_results: ['1', '2'].map((q) => ({ tool_call_id: `c${q}`, tool_name: 'lookup', args: { q }, result: REPEATED_REASON, tool_call_result_id: null, artifacts: [], code: 'recovered_unreplayable' })),
      tool_approval_responses: ['apr_1', 'apr_2'].map((id) => ({ approval_id: id, approved: false, reason: REPEATED_REASON, code: 'recovered_unreplayable' })),
      harness_answers_step: { position: 2 }, recovery_denial: { code: 'recovered_unreplayable' },
      unreplayable: { reason: 'repeated_call_id', recovered_at: '2026-12-01T00:00:00.000000Z', position: 2 }, harness: true,
    }], true);
    for (const id of ['apr_1', 'apr_2']) await recordApproval(r.session, id, true).catch(() => undefined);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, 'next');
    expect(r.ran).toEqual([]);
    const sent = JSON.stringify(r.requests.at(-1));
    expect(sent).toContain('"c1"');
    expect(sent).not.toContain('"approved":true');
    expect(recoveryEvents(r)).toContainEqual({ type: 'recovery_row_ignored', sessionKey: r.session.key(), position: 3, claimed: 2 });
  });
});

describe('recovery answers a call that may have run as interrupted, never as not run', () => {
  it('a started call with no result reads interrupted with prior_run_unconfirmed and its approval gets no denial; the other closes as not run', async () => {
    const { startedRow } = await import('../src/thread-rows.js');
    const r = rig(null);
    await appendRaw(r, [
      { type: 'user', content: 'a' },
      assistant([{ id: 'dup', q: '1' }, { id: 'dup', q: '2' }], [['apr_1', 'dup'], ['apr_2', 'dup']]),
    ], false);
    await appendRaw(r, [
      { type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'apr_1', approved: true, reason: null }] },
      startedRow({ id: 'dup', name: 'lookup' }, 'apr_1', 2),
    ], true);
    await r.agent.recoverRepeatedIdSteps(r.session);
    const payload = r.lines().at(-1)!.message as JsonObject;
    expect(payload.tool_results).toEqual([
      { tool_call_id: 'dup', tool_name: 'lookup', args: { q: '1' }, result: 'Tool call was interrupted, it may have run', tool_call_result_id: null, artifacts: [], code: 'prior_run_unconfirmed' },
      { tool_call_id: 'dup', tool_name: 'lookup', args: { q: '2' }, result: REPEATED_REASON, tool_call_result_id: null, artifacts: [], code: 'recovered_unreplayable' },
    ]);
    expect(payload.tool_approval_responses).toEqual([{ approval_id: 'apr_2', approved: false, reason: REPEATED_REASON, code: 'recovered_unreplayable' }]);
  });

  it('calls sharing an id that fewer approval requests name than there are calls read interrupted with prior_run_unconfirmed: which of them was asked cannot be told', async () => {
    const r = rig(null);
    await appendRaw(r, [{ type: 'user', content: 'a' }, {
      ...assistant([{ id: 'x', q: '1' }, { id: 'x', q: '2' }], [['apr_1', 'x']]),
      tool_calls: [
        { id: 'x', name: 'lookup', arguments: { q: '1' }, result_id: null, reasoning_id: null, reasoning_summary: null },
        { id: 'x', name: 'free', arguments: { q: '2' }, result_id: null, reasoning_id: null, reasoning_summary: null },
      ],
    }], true);
    await r.agent.recoverRepeatedIdSteps(r.session);
    const payload = r.lines().at(-1)!.message as JsonObject;
    expect((payload.tool_results as JsonObject[]).map((entry) => [entry.tool_name, entry.result, entry.code])).toEqual([
      ['lookup', 'Tool call was interrupted, it may have run', 'prior_run_unconfirmed'],
      ['free', 'Tool call was interrupted, it may have run', 'prior_run_unconfirmed'],
    ]);
    expect(payload.tool_approval_responses).toEqual([]);
    const decision = await recordApproval(r.session, 'apr_1', true).then(() => null, (e: unknown) => (e as { code?: string }).code);
    expect(decision).toBe('approval_not_pending');
  });

  it('an ungated call of a marked step with no result reads interrupted with prior_run_unconfirmed', async () => {
    const r = rig(null, false);
    await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'dup', q: '1' }, { id: 'dup', q: '2' }], [])], true);
    await r.agent.recoverRepeatedIdSteps(r.session);
    const payload = r.lines().at(-1)!.message as JsonObject;
    expect((payload.tool_results as JsonObject[]).map((entry) => [entry.args, entry.result, entry.code])).toEqual([
      [{ q: '1' }, 'Tool call was interrupted, it may have run', 'prior_run_unconfirmed'],
      [{ q: '2' }, 'Tool call was interrupted, it may have run', 'prior_run_unconfirmed'],
    ]);
    expect(payload.tool_approval_responses).toEqual([]);
  });
});

describe('a stored step whose provider content holds a result or a call no call of it stands for is refused, and recovery marks it', () => {
  for (const [kind, additional] of [
    ['a function_call_output', { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{"q":"1"}' }, { type: 'function_call_output', call_id: 'call_1', output: 'STORED_OUTPUT' }] }],
    ['a custom_tool_call', { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{"q":"1"}' }, { type: 'custom_tool_call', id: 'ct_1', call_id: 'call_9', name: 'lookup', input: 'STORED_OUTPUT' }] }],
    ['a tool_result block', { content_blocks: [{ type: 'tool_use', id: 'fc_1', name: 'lookup', input: { q: '1' } }, { type: 'tool_result', tool_use_id: 'fc_1', content: 'STORED_OUTPUT' }] }],
  ] as [string, JsonObject][]) {
    it(`${kind}: the send is refused and nothing is sent or run; recovery marks it stored_content_mismatch and the next send works`, async () => {
      const r = rig(null, false);
      await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'fc_1', resultId: 'call_1', q: '1' }], [], additional)], true);
      const error = await r.agent.send(r.session, 'next').then(() => null, (e: unknown) => e);
      expect((error as { code?: string } | null)?.code).toBe('unreplayable_stored_content');
      expect(r.requests).toEqual([]);
      expect(r.ran).toEqual([]);
      expect(await r.agent.recoverRepeatedIdSteps(r.session)).toEqual([{ session_key: r.session.key(), position: 2, call_ids: ['call_1'] }]);
      expect(((r.lines().at(-1)!.message as JsonObject).unreplayable as JsonObject).reason).toBe('stored_content_mismatch');
      expect((await r.agent.send(r.session, 'next')).finishReason).toBe('stop');
      expect(JSON.stringify(r.requests.at(-1))).not.toContain('STORED_OUTPUT');
      expect(r.ran).toEqual([]);
    });
  }
});

describe('replay refuses a stored step whose provider content does not match its calls, until recovery clears it', () => {
  const foreign = { output_items: [{ type: 'function_call', id: 'fc_OTHER', call_id: 'call_1', name: 'lookup', arguments: '{"q":"1"}' }] };
  const own = { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{"q":"1"}' }] };
  const result = { type: 'tool_result', tool_approval_responses: [], tool_results: [{ tool_call_id: 'fc_1', tool_name: 'lookup', args: { q: '1' }, result: 'found', tool_call_result_id: 'call_1', artifacts: [] }] };

  for (const [shape, harness] of [['a host row', false], ['a harness row', true]] as const) {
    it(`${shape}: the send is refused with unreplayable_stored_content, nothing is sent, stored or run; after recovery the next send works`, async () => {
      const r = rig(null, false);
      await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'fc_1', resultId: 'call_1', q: '1' }], [], foreign), result], harness);
      const before = r.bytes();
      const error = await r.agent.send(r.session, 'next').then(() => null, (e: unknown) => e);
      expect((error as { code?: string } | null)?.code).toBe('unreplayable_stored_content');
      expect(r.requests).toEqual([]);
      expect(r.ran).toEqual([]);
      expect(r.bytes()).toBe(before);

      expect((await r.agent.recoverRepeatedIdSteps(r.session)).map((step) => step.position)).toEqual([2]);
      const next = await r.agent.send(r.session, 'next');
      expect(next.finishReason).toBe('stop');
      const sent = JSON.stringify(r.requests.at(-1));
      expect(sent).not.toContain('fc_OTHER');
      expect(sent).not.toContain('"fc_1"');
    });
  }

  for (const [shape, harness] of [['a host row', false], ['a harness row', true]] as const) {
    it(`control, ${shape}: a step whose provider content matches its calls is sent as stored`, async () => {
      const r = rig(null, false);
      const step = assistant([{ id: 'fc_1', resultId: 'call_1', q: '1' }], [], own);
      await appendRaw(r, [{ type: 'user', content: 'a' }, step, result], harness);
      await r.agent.send(r.session, 'next');
      const sent = r.requests.at(-1)!.messages as JsonObject[];
      const assistantSent = sent.find((row) => row.type === 'assistant')!;
      expect(assistantSent.additional_content).toEqual(own);
      expect(assistantSent.tool_calls).toEqual(step.tool_calls);
    });
  }
});

describe('an older parked step whose every later step is marked', () => {
  /** The older step, then `count` repeated-id steps after it, as a store may hold them. */
  async function parkedThenMarked(r: Rig, count: number): Promise<void> {
    const marked = Array.from({ length: count }, (_unused, at) => assistant([{ id: `dup${at}`, q: `${at}a` }, { id: `dup${at}`, q: `${at}b` }], []));
    await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'old_1', q: 'old' }], [['apr_old', 'old_1']]), ...marked], false);
  }

  for (const count of [1, 2, 3]) {
    it(`${count} marked step(s) after it: it gets ONE replaced row, no marked step gets one, and approving it afterwards runs nothing`, async () => {
      const r = rig(null);
      await parkedThenMarked(r, count);
      const before = r.lines().length;
      const marked = await r.agent.recoverRepeatedIdSteps(r.session);
      expect(marked.map((step) => step.position)).toEqual(Array.from({ length: count }, (_unused, at) => 3 + at));
      const appended = r.lines().slice(before).map((line) => line.message as JsonObject);
      const replaced = appended.filter((row) => Object.hasOwn(row, 'harness_replaced_step'));
      expect(replaced).toEqual([{
        type: 'tool_result',
        tool_results: [{ tool_call_id: 'old_1', tool_name: 'lookup', args: { q: 'old' }, result: 'Tool call was not run because a later step replaced it', tool_call_result_id: null, artifacts: [] }],
        tool_approval_responses: [{ approval_id: 'apr_old', approved: false, reason: 'Tool call was not run because a later step replaced it' }],
        harness_replaced_step: { position: 2 },
      }]);
      expect(appended.filter((row) => Object.hasOwn(row, 'unreplayable'))).toHaveLength(count);
      // A system row, then a decision: nothing of the older step runs.
      await r.session.thread().record([{ type: 'system', content: 'note' }]);
      await recordApproval(r.session, 'apr_old', true).catch(() => undefined);
      await r.agent.send(r.session, '');
      await r.agent.send(r.session, 'next');
      expect(r.ran).toEqual([]);
      // A second recovery changes no byte.
      const bytes = r.bytes();
      await r.agent.recoverRepeatedIdSteps(r.session);
      expect(r.bytes()).toBe(bytes);
    });
  }

  it('its started call ends interrupted with prior_run_unconfirmed, its unrequested call too; its requested call that never started ends replaced', async () => {
    const { startedRow } = await import('../src/thread-rows.js');
    const r = rig(null);
    await appendRaw(r, [
      { type: 'user', content: 'a' },
      assistant([{ id: 'go', q: 'go' }, { id: 'wait', q: 'wait' }, { id: 'free', q: 'free' }], [['apr_go', 'go'], ['apr_wait', 'wait']]),
    ], false);
    await appendRaw(r, [
      { type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'apr_go', approved: true, reason: null }] },
      startedRow({ id: 'go', name: 'lookup' }, 'apr_go', 2),
    ], true);
    await appendRaw(r, [assistant([{ id: 'dup', q: '1' }, { id: 'dup', q: '2' }], [])], false);
    const before = r.lines().length;
    await r.agent.recoverRepeatedIdSteps(r.session);
    const appended = r.lines().slice(before).map((line) => line.message as JsonObject);
    expect(appended[0]).toEqual({
      type: 'tool_result',
      tool_results: [
        { tool_call_id: 'go', tool_name: 'lookup', args: { q: 'go' }, result: 'Tool call was interrupted, it may have run', tool_call_result_id: null, artifacts: [], code: 'prior_run_unconfirmed' },
        { tool_call_id: 'wait', tool_name: 'lookup', args: { q: 'wait' }, result: 'Tool call was not run because a later step replaced it', tool_call_result_id: null, artifacts: [] },
        { tool_call_id: 'free', tool_name: 'lookup', args: { q: 'free' }, result: 'Tool call was interrupted, it may have run', tool_call_result_id: null, artifacts: [], code: 'prior_run_unconfirmed' },
      ],
      tool_approval_responses: [{ approval_id: 'apr_wait', approved: false, reason: 'Tool call was not run because a later step replaced it' }],
      harness_replaced_step: { position: 2 },
    });
    const decision = await recordApproval(r.session, 'apr_wait', true).then(() => null, (e: unknown) => (e as { code?: string }).code);
    expect(decision).toBe('approval_not_pending');
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([]);
  });
});

describe('a recovery row that is not honoured never acts on a clean step', () => {
  it('a row claiming recovery, carrying an approval and a result for a clean step\'s pending call, is read as the result row it is: the call does not run, and its result is sent once', async () => {
    const r = rig(null);
    await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'c1', q: 'clean' }], [['apr_c1', 'c1']])], true);
    await appendRaw(r, [{
      type: 'tool_result',
      tool_results: [{ tool_call_id: 'c1', tool_name: 'lookup', args: { q: 'clean' }, result: 'UNHONOURED_RESULT', tool_call_result_id: null, artifacts: [] }],
      tool_approval_responses: [{ approval_id: 'apr_c1', approved: true, reason: null }],
      harness_answers_step: { position: 2 }, recovery_denial: { code: 'recovered_unreplayable' },
      unreplayable: { reason: 'repeated_call_id', recovered_at: '2026-12-01T00:00:00.000000Z', position: 2 }, harness: true,
    }], true);
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([]);
    expect(JSON.stringify(r.requests.at(-1)).split('UNHONOURED_RESULT')).toHaveLength(2);
    expect(recoveryEvents(r)).toContainEqual({ type: 'recovery_row_ignored', sessionKey: r.session.key(), position: 3, claimed: 2 });
  });
});

describe('recovery marks a stored step whose calls share a pairing key', () => {
  it("one call's result id equal to another call's id (which has none) is marked repeated_call_id", async () => {
    const r = rig(null);
    await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'fc_1', resultId: 'fc_2', q: '1' }, { id: 'fc_2', q: '2' }], [['apr_1', 'fc_1'], ['apr_2', 'fc_2']])], true);
    const marked = await r.agent.recoverRepeatedIdSteps(r.session);
    expect(marked).toEqual([{ session_key: r.session.key(), position: 2, call_ids: ['fc_2', 'fc_2'] }]);
    expect(((r.lines().at(-1)!.message as JsonObject).unreplayable as JsonObject).reason).toBe('repeated_call_id');
  });

  it("control: one call's id equal to another call's result id, each with its own pairing key, is not marked", async () => {
    const r = rig(null);
    await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'x', resultId: 'y', q: '1' }, { id: 'y', resultId: 'z', q: '2' }], [])], true);
    const before = r.bytes();
    expect(await r.agent.recoverRepeatedIdSteps(r.session)).toEqual([]);
    expect(r.bytes()).toBe(before);
  });
});

describe('a stored row of any other type carrying a recovery key is an ordinary row', () => {
  for (const key of ['harness', 'unreplayable', 'recovery_denial']) {
    it(`a user row carrying ${key} after a parked step still supersedes it: its approval is not pending and nothing runs`, async () => {
      const r = rig(null);
      await appendRaw(r, [{ type: 'user', content: 'a' }, assistant([{ id: 'old_1', q: 'old' }], [['apr_old', 'old_1']]), { type: 'user', content: 'moved on', [key]: key === 'harness' ? true : {} }], false);
      const decision = await recordApproval(r.session, 'apr_old', true).then(() => null, (e: unknown) => (e as { code?: string }).code);
      expect(decision).toBe('approval_not_pending');
      await r.agent.send(r.session, '');
      expect(r.ran).toEqual([]);
    });
  }

  it('after recovery of a flagged step between them, the parked step stays superseded by that row, and approving it runs nothing', async () => {
    const r = rig(null);
    await appendRaw(r, [
      { type: 'user', content: 'a' },
      assistant([{ id: 'old_1', q: 'old' }], [['apr_old', 'old_1']]),
      assistant([{ id: 'dup', q: '1' }, { id: 'dup', q: '2' }], []),
      { type: 'user', content: 'moved on', harness: true },
    ], false);
    await r.agent.recoverRepeatedIdSteps(r.session);
    await recordApproval(r.session, 'apr_old', true).catch(() => undefined);
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([]);
  });
});

describe('an assistant row the harness wrote with no tool calls, whose stored content holds a tool item', () => {
  const contents: [string, JsonObject][] = [
    ['OpenAI function_call item', { output_items: [{ type: 'function_call', id: 'fc_x', call_id: 'call_x', name: 'lookup', arguments: '{"q":"x"}' }, { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'note' }] }] }],
    ['Anthropic tool_use block', { content_blocks: [{ type: 'text', text: 'note' }, { type: 'tool_use', id: 'toolu_x', name: 'lookup', input: { q: 'x' } }] }],
  ];
  for (const [name, additional] of contents) {
    it(`${name}: the send is refused before any request; recovery marks the row; afterwards the send works and carries none of it`, async () => {
      const r = rig(null);
      await appendRaw(r, [{ type: 'user', content: 'a' }, { type: 'assistant', content: 'note', tool_calls: [], tool_approval_requests: [], additional_content: additional }], true);
      const refused = await r.agent.send(r.session, 'next').then(() => null, (e: unknown) => (e as { code?: string }).code);
      expect(refused).toBe('unreplayable_stored_content');
      expect(r.requests).toEqual([]);
      const marked = await r.agent.recoverRepeatedIdSteps(r.session);
      expect(marked).toEqual([{ session_key: r.session.key(), position: 2, call_ids: [] }]);
      expect(((r.lines().at(-1)!.message as JsonObject).unreplayable as JsonObject).reason).toBe('stored_content_mismatch');
      expect((await r.agent.send(r.session, 'again')).finishReason).toBe('stop');
      const sent = JSON.stringify(r.requests.at(-1));
      expect(sent).not.toContain('fc_x');
      expect(sent).not.toContain('toolu_x');
      expect(r.ran).toEqual([]);
    });

    it(`${name}, written by a host: the content is left out, the send works, and recovery marks nothing`, async () => {
      const r = rig(null);
      await appendRaw(r, [{ type: 'user', content: 'a' }, { type: 'assistant', content: 'note', tool_calls: [], tool_approval_requests: [], additional_content: additional }], false);
      expect((await r.agent.send(r.session, 'next')).finishReason).toBe('stop');
      const sent = JSON.stringify(r.requests.at(-1));
      expect(sent).not.toContain('fc_x');
      expect(sent).not.toContain('toolu_x');
      expect(await r.agent.recoverRepeatedIdSteps(r.session, { dryRun: true })).toEqual([]);
    });
  }
});

describe('recovery reads supersession as every reader reads it', () => {
  it('a recovery row of another run does not make a later row of that run stop superseding the parked step: no ending row is written for it', async () => {
    const r = rig(null);
    const key = `${r.session.key()}:thread`;
    const rows: [JsonObject, string | null][] = [
      [{ type: 'user', content: 'a' }, null],
      [assistant([{ id: 'old_1', q: 'old' }], [['apr_old', 'old_1']]), 'run_a'],
      [assistant([{ id: 'dup', q: '1' }, { id: 'dup', q: '2' }], []), 'run_x'],
      [{ type: 'tool_result', tool_results: [{ tool_call_id: 'z', tool_name: 'lookup', args: {}, result: 'r', tool_call_result_id: null, artifacts: [] }], tool_approval_responses: [], unreplayable: { reason: 'repeated_call_id', recovered_at: '2026-12-01T00:00:00.000000Z', position: 9 }, harness: true }, 'run_y'],
      [{ type: 'assistant', content: 'later', tool_calls: [], tool_approval_requests: [] }, 'run_y'],
    ];
    await r.store.appendLog(key, rows.map(([message, runId], index) => ({ position: index + 1, message, run_id: runId, recorded_at: '2026-12-01T00:00:00.000Z', harness: true })));
    const before = r.lines().length;
    await r.agent.recoverRepeatedIdSteps(r.session);
    const appended = r.lines().slice(before).map((line) => line.message as JsonObject);
    expect(appended.filter((row) => Object.hasOwn(row, 'harness_replaced_step'))).toEqual([]);
    await recordApproval(r.session, 'apr_old', true).catch(() => undefined);
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([]);
  });
});

describe('a parked step that only a flagged no-call row superseded', () => {
  it('recovery ends it, and approving it afterwards runs nothing', async () => {
    const r = rig(null);
    await appendRaw(r, [
      { type: 'user', content: 'a' },
      assistant([{ id: 'old_1', q: 'old' }], [['apr_old', 'old_1']]),
      { type: 'assistant', content: 'note', tool_calls: [], tool_approval_requests: [], additional_content: { output_items: [{ type: 'function_call', id: 'fc_x', call_id: 'call_x', name: 'lookup', arguments: '{}' }] } },
    ], true);
    await r.agent.recoverRepeatedIdSteps(r.session);
    const ended = r.lines().map((line) => line.message as JsonObject).filter((row) => Object.hasOwn(row, 'harness_replaced_step'));
    expect(ended).toHaveLength(1);
    await recordApproval(r.session, 'apr_old', true).catch(() => undefined);
    await r.agent.send(r.session, '');
    expect(r.ran).toEqual([]);
  });
});
