import { describe, expect, it } from 'vitest';
import type { JsonObject, JsonValue, LlmResponse, RunStep, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolRegistry } from '../src/index.js';
import { HARNESS_RECORDING } from '../src/thread.js';
import { answeringStep, startedRow } from '../src/thread-rows.js';

/** A result the application records for a call stands. Judged by the stored results, by what ran, by what the model reads and by the steps. */
class Durable extends MemorySessionStore {
  /** Called once, just before the next write a run makes to the thread: not when the run takes its lease, which is done under the same lock. */
  before: (() => Promise<void>) | null = null;
  override durability(): 'durable' { return 'durable'; }
  override async withLock<T>(key: string, callback: () => Promise<T>, ttl?: number, wait?: number): Promise<T> {
    const now = this.before;
    if (now !== null && key.endsWith(':thread') && await this.get(`${key.slice(0, -':thread'.length)}:lease-mirror`) !== null) { this.before = null; await now(); }
    return await super.withLock(key, callback, ttl, wait);
  }
}

const APPLICATION = 'Dry, from the application';
const call = (id: string, city: string): JsonObject => ({ id, name: 'weather', arguments: { city }, result_id: null, reasoning_id: null, reasoning_summary: null });
const asked = (...calls: [string, string, string][]): JsonObject => ({
  type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['weather'], tool_calls: calls.map(([id, city]) => call(id, city)),
  tool_approval_requests: calls.map(([id, , approval]) => ({ approval_id: approval, tool_call_id: id, arguments_format: 1 })),
});
const result = (id: string, city: string, text = APPLICATION): JsonObject => ({
  type: 'tool_result', tool_approval_responses: [], tool_results: [{ tool_call_id: id, tool_name: 'weather', args: { city }, result: text, tool_call_result_id: null, artifacts: [] }],
});
const user: JsonObject = { type: 'user', content: 'Weather?' };
const step = asked(['c1', 'Paris', 'a1'], ['c2', 'Rome', 'a2']);

function app(during: (city: JsonValue) => Promise<void> = async () => {}, approval = true, replies: LlmResponse[] = []) {
  const store = new Durable();
  const open = (): Session => new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('results');
  let session = open();
  const ran: JsonValue[] = [];
  const requests: JsonObject[][] = [];
  const steps: RunStep[] = [];
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(structuredClone(request.messages) as JsonObject[]); return replies.shift() ?? { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry().register({ name: 'weather', description: 'Weather.', handle: async (args: JsonObject) => { ran.push(args.city ?? null); await during(args.city ?? null); return `Sunny in ${String(args.city)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['weather'], max_steps: 6, requires_approval: approval ? ['weather'] : [] } } }),
  });
  const send = async (text = ''): Promise<void> => { for await (const one of agent.streamSteps(session, text)) steps.push(one); };
  /** What ran, every stored result for the city and who stored it, what the last request says of it, and the steps that tell it. */
  const seen = async (id: string, city: string) => ({
    ran,
    stored: (await session.thread().messages()).flatMap(({ message, harness }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : [])
      .filter((entry) => (entry.args as JsonObject).city === city).map((entry) => `${harness === true ? 'run' : 'application'}: ${String(entry.result)}`)),
    read: (requests.at(-1) ?? []).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : []))
      .filter((entry) => entry.tool_call_id === id && (entry.args as JsonObject).city === city).map((entry) => entry.result),
    told: steps.flatMap((one) => (one.type === 'tool_result' && one.toolCallId === id ? [one.ok ? `ok: ${one.result}` : `refused: ${one.error.message}`] : [])),
  });
  return { session, store, ran, send, seen, openAgain: () => { session = open(); } };
}
const stands = { stored: [`application: ${APPLICATION}`], read: [APPLICATION] };

describe('a result the application records for a call of a step that waited for a person', () => {
  it('before the run: the call does not run, and the run repeats the result unchanged in its own row', async () => {
    const r = app();
    await r.session.thread().record([user, step, result('c2', 'Rome')]);
    await recordApproval(r.session, 'a1', true);
    await expect(recordApproval(r.session, 'a2', true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await r.send();
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris'], stored: [`application: ${APPLICATION}`, `run: ${APPLICATION}`], read: [APPLICATION], told: [] });
  });

  it.each([
    ['approved', true, `ok: ${APPLICATION}`],
    ['not answered', null, 'refused: No approval response provided'],
  ] as const)('while an earlier call runs, the later call %s: it does not run and nothing is recorded beside the result', async (_what, answer, told) => {
    const r = app(async (city) => { if (city === 'Paris') await r.session.thread().record([result('c2', 'Rome')]); });
    await r.session.thread().record([user, step]);
    await recordApproval(r.session, 'a1', true);
    if (answer !== null) await recordApproval(r.session, 'a2', answer);
    await r.send();
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris'], ...stands, told: [told] });
  });

  it('while an earlier call runs, the later call denied with a reason: it does not run, and the denial is stored beside the result and is what the model reads, also in a session opened again', async () => {
    const r = app(async (city) => { if (city === 'Paris') await r.session.thread().record([result('c2', 'Rome')]); });
    await r.session.thread().record([user, step]);
    await recordApproval(r.session, 'a1', true);
    await recordApproval(r.session, 'a2', false, 'not Rome');
    const requests = async (): Promise<unknown[]> => [(await r.seen('c1', 'Paris')).read, (await r.seen('c2', 'Rome')).read];
    for (let request = 0; request < 3; request += 1) {
      if (request === 2) r.openAgain();
      await r.send(request === 0 ? '' : 'next');
      expect(await requests()).toEqual([['Sunny in Paris'], ['not Rome']]);
    }
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris'], stored: [`application: ${APPLICATION}`, 'run: not Rome'], read: ['not Rome'], told: ['refused: not Rome'] });
  });

  it('after the earlier call ran, just before the later one is marked as started: it does not run', async () => {
    const r = app(async (city) => { if (city === 'Paris') r.store.before = async () => { await r.session.thread().record([result('c2', 'Rome')]); }; });
    await r.session.thread().record([user, step]);
    await recordApproval(r.session, 'a1', true);
    await recordApproval(r.session, 'a2', true);
    await r.send();
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris'], ...stands, told: [`ok: ${APPLICATION}`] });
  });

  it.each([['while the call itself runs', false], ['just before the outcomes are recorded', true]])('%s: it ran, and the result of the application stands', async (_what, late) => {
    const r = app(async (city) => {
      if (city !== 'Rome') return;
      const record = async (): Promise<void> => { await r.session.thread().record([result('c2', 'Rome')]); };
      if (late) r.store.before = record; else await record();
    });
    await r.session.thread().record([user, step]);
    await recordApproval(r.session, 'a1', true);
    await recordApproval(r.session, 'a2', true);
    await r.send();
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris', 'Rome'], ...stands, told: ['ok: Sunny in Rome'] });
    expect((await r.seen('c1', 'Paris')).stored).toEqual(['run: Sunny in Paris']);
  });

  it('a second result for a call that has one: the newer one is read, and the older one is not repeated after it', async () => {
    const r = app(async () => { await r.session.thread().record([result('c2', 'Rome', 'Rain, from the application')]); });
    await r.session.thread().record([user, step, result('c2', 'Rome')]);
    await recordApproval(r.session, 'a1', true);
    await r.send();
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris'], stored: [`application: ${APPLICATION}`, 'application: Rain, from the application'], read: ['Rain, from the application'], told: [] });
  });

  it('in a step that repeats a call id: nothing runs, and the result stands', async () => {
    const r = app();
    await r.session.thread().record([user, asked(['c1', 'Paris', 'a1'], ['c1', 'Rome', 'a2'])], null, HARNESS_RECORDING);
    r.store.before = async () => { await r.session.thread().record([result('c1', 'Rome')]); };
    await r.send();
    await r.send();
    expect(await r.seen('c1', 'Rome')).toMatchObject({ ran: [], ...stands });
    expect((await r.seen('c1', 'Paris')).stored).toHaveLength(1);
  });

  it('in a step a later message replaced: the result is read, behind the text that was stored for the call before', async () => {
    const r = app();
    await r.session.thread().record([user, asked(['c2', 'Rome', 'a2'])], null, HARNESS_RECORDING);
    await r.session.thread().record([{ type: 'user', content: 'Never mind.' }]);
    r.store.before = async () => { await r.session.thread().record([result('c2', 'Rome')]); };
    await r.send();
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: [], stored: ['run: Tool call was not run because a later step replaced it', `application: ${APPLICATION}`], read: [APPLICATION], told: [] });
  });
});

describe('two workers on one chat, after the session lock of the first ran out', () => {
  const MAY = 'Tool call was interrupted, it may have run';
  /** What the other worker writes, as the harness writes it: the step stands at position 2. */
  const other = async (session: Session, row: JsonObject): Promise<void> => { await session.thread().record([row], null, HARNESS_RECORDING); };
  const starts = startedRow({ id: 'c2', name: 'weather' }, 'a2', 2);
  const approved = async (r: ReturnType<typeof app>): Promise<void> => {
    await r.session.thread().record([user, step]);
    await recordApproval(r.session, 'a1', true);
    await recordApproval(r.session, 'a2', true);
  };

  it.each([['while an earlier call runs here', false], ['just before it is marked as started here', true]])('the other one starts the later call %s: it does not run here, nothing is stored for it, and its result is read once it lands', async (_what, late) => {
    const r = app(async (city) => {
      if (city !== 'Paris') return;
      if (late) r.store.before = async () => { await other(r.session, starts); }; else await other(r.session, starts);
    });
    await approved(r);
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris'], stored: [], read: [MAY], told: [`refused: ${MAY}`] });
    await other(r.session, answeringStep(result('c2', 'Rome', 'Sunny in Rome'), 2));
    await r.send();
    expect(await r.seen('c2', 'Rome')).toMatchObject({ ran: ['Paris'], stored: ['run: Sunny in Rome'], read: ['Sunny in Rome'] });
  });

  it.each([
    ['before it is started by the other one, with a result of the application', 'before', true, [`application: ${APPLICATION}`], APPLICATION, `ok: ${APPLICATION}`],
    ['between its start and its end, with a result of the application', 'between', true, [`application: ${APPLICATION}`], APPLICATION, `ok: ${APPLICATION}`],
    ['after its end', 'after', false, ['run: Sunny in Rome'], 'Sunny in Rome', `refused: ${MAY}`],
    ['after its end, with a result of the application', 'after', true, ['run: Sunny in Rome', `application: ${APPLICATION}`], APPLICATION, `ok: ${APPLICATION}`],
  ] as const)('this one looks at the later call %s: it does not run here', async (_what, when, application, stored, read, told) => {
    const r = app(async (city) => {
      if (city !== 'Paris') return;
      const writes = async (): Promise<void> => {
        await other(r.session, starts);
        if (when === 'after') await other(r.session, answeringStep(result('c2', 'Rome', 'Sunny in Rome'), 2));
        if (application) await r.session.thread().record([result('c2', 'Rome')]);
      };
      if (when === 'before') r.store.before = writes; else await writes();
    });
    await approved(r);
    await r.send();
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris'], stored, read: [read], told: [told] });
  });

  it.each([
    ['a denial with its reason', 'not Rome', { approval_id: 'a2', approved: false, reason: 'not Rome' }],
    ['a denial without a reason', 'User denied tool execution', { approval_id: 'a2', approved: false, reason: null }],
    ['that nobody answered', 'No approval response provided', null],
  ])('the other one records %s and no start: the model and the steps say that, and nothing more is stored', async (_what, text, denial) => {
    const r = app(async (city) => {
      if (city === 'Paris') await other(r.session, answeringStep({ ...result('c2', 'Rome', text), tool_approval_responses: denial === null ? [] : [denial] }, 2));
    });
    await approved(r);
    await r.send();
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris'], stored: [`run: ${text}`], read: [text], told: [`refused: ${text}`] });
  });

  it('the thread holds "Not run" as 0.11.3 stores it when the result of the call arrives: both are stored and the result is read', async () => {
    const text = 'Not run: this call is not the one that was approved, or it is no longer open.';
    const r = app(async (city) => {
      if (city !== 'Rome') return;
      const key = `${r.session.key()}:thread`;
      const payload = (await r.store.get(key))!;
      const messages = payload.messages as JsonObject[];
      const message = { ...result('c2', 'Rome', text), tool_approval_responses: [{ approval_id: 'a1', approved: true, reason: null }, { approval_id: 'a2', approved: true, reason: null }], harness_answers_step: { position: 2 } };
      await r.store.put(key, { ...payload, messages: [...messages, { position: messages.length + 1, message, run_id: 'another run', recorded_at: '2026-12-24T00:00:00.000Z', harness: true }] });
    });
    await approved(r);
    await r.send();
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris', 'Rome'], stored: [`run: ${text}`, 'run: Sunny in Rome'], read: ['Sunny in Rome'], told: ['ok: Sunny in Rome'] });
  });

  it.each([
    ['is no longer open', 'Not run: this call is not the one that was approved, or it is no longer open.', {}],
    ['was denied', 'User denied tool execution', {}],
    ['was replaced', 'Tool call was not run because a later step replaced it', { harness_replaced_step: { position: 2 } }],
  ])('the other one records that a call %s while it runs here: the result of the call is stored and read', async (_what, text, mark) => {
    const r = app(async (city) => {
      if (city === 'Rome') await other(r.session, 'harness_replaced_step' in mark ? { ...result('c2', 'Rome', text), ...mark } : answeringStep(result('c2', 'Rome', text), 2));
    });
    await approved(r);
    await r.send();
    await r.send();
    expect(await r.seen('c2', 'Rome')).toEqual({ ran: ['Paris', 'Rome'], stored: [`run: ${text}`, 'run: Sunny in Rome'], read: ['Sunny in Rome'], told: ['ok: Sunny in Rome'] });
  });
});

describe('a result the application records for a call that needs nobody', () => {
  const both: LlmResponse = { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'weather', arguments: { city: 'Paris' } }, { id: 'c2', name: 'weather', arguments: { city: 'Rome' } }] };

  it.each([
    ['an earlier call', 'Paris', ['Paris'], `ok: ${APPLICATION}`],
    ['the call itself', 'Rome', ['Paris', 'Rome'], 'ok: Sunny in Rome'],
  ])('while %s runs: the result stands', async (_what, running, ran, told) => {
    const r = app(async (city) => { if (city === running) await r.session.thread().record([result('c2', 'Rome')]); }, false, [both]);
    await r.send('Weather?');
    expect(await r.seen('c2', 'Rome')).toEqual({ ran, ...stands, told: [told] });
    expect((await r.seen('c1', 'Paris')).stored).toEqual(['run: Sunny in Paris']);
  });
});
