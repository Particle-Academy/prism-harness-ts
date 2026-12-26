import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmResponse, RunStep, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, recordDecisions, ToolRegistry } from '../src/index.js';

/** Messages and denials that reach the thread while approved calls run. Judged by what ran, by the stored results, by what the model reads and by the steps. */
class Durable extends MemorySessionStore {
  /** Called once, just before the next write to the thread. */
  before: (() => Promise<void>) | null = null;
  override durability(): 'durable' { return 'durable'; }
  override async withLock<T>(key: string, callback: () => Promise<T>, ttl?: number, wait?: number): Promise<T> {
    const now = this.before;
    if (now !== null && key.endsWith(':thread')) { this.before = null; await now(); }
    return await super.withLock(key, callback, ttl, wait);
  }
}

const REPLACED = 'Tool call was not run because a later step replaced it';
const MAY = 'Tool call was interrupted, it may have run';
const NOT_OPEN = 'Not run: this call is not the one that was approved, or it is no longer open.';
const MESSAGES = {
  'a user message': { type: 'user', content: 'Stop, not Rome.' },
  'an assistant message without calls': { type: 'assistant', content: 'A note.', tool_calls: [], additional_content: {}, tool_approval_requests: [] },
} satisfies Record<string, JsonObject>;
type Cities = readonly string[];

function app(during: (city: string) => Promise<void> = async () => {}) {
  const store = new Durable();
  const session: Session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('messages');
  const ran: string[] = [];
  const requests: JsonObject[][] = [];
  const steps: RunStep[] = [];
  const replies: LlmResponse[] = [];
  const agent = new AgentRuntime({
    client: async (request) => { requests.push(structuredClone(request.messages) as JsonObject[]); return replies.shift() ?? { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry().register({ name: 'weather', description: 'Weather.', handle: async (args: JsonObject) => { ran.push(String(args.city)); await during(String(args.city)); return `Sunny in ${String(args.city)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['weather'], max_steps: 9, requires_approval: ['weather'] } } }),
    config: { lock_wait: 0 },
  });
  const stream = async (text = ''): Promise<void> => { for await (const one of agent.streamSteps(session, text)) steps.push(one); };
  /** The model calls weather once for each city, and the approval ids come back in their order. */
  const asks = async (cities: Cities): Promise<string[]> => {
    replies.push({ text: '', finishReason: 'tool_calls', toolCalls: cities.map((city) => ({ id: `call_${city}`, name: 'weather', arguments: { city } })) });
    return (await agent.send(session, 'Weather?')).pendingApprovals.map(({ id }) => id);
  };
  const results = (rows: readonly JsonObject[], city: string): string[] => rows.flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : []))
    .filter((entry) => entry.tool_call_id === `call_${city}`).map((entry) => String(entry.result));
  const stored = async (city: string): Promise<string[]> => results((await session.thread().messages()).map(({ message }) => message), city);
  /** What every request since the calls were made says of the city. */
  const read = (city: string): string[][] => requests.slice(1).map((rows) => results(rows, city));
  const told = (city: string): string[] => steps.flatMap((one) => (one.type === 'tool_result' && one.toolCallId === `call_${city}` ? [one.ok ? `ok: ${one.result}` : `refused: ${one.error.message}`] : []));
  return { agent, session, store, ran, stream, asks, stored, read, told };
}

describe('a message the application records while the run answers a step', () => {
  it.each([
    ['a user message', 'send'], ['a user message', 'streamSteps'], ['an assistant message without calls', 'send'], ['an assistant message without calls', 'streamSteps'],
  ] as const)('%s while the first of two approved calls runs, %s: the second does not start, and every later request says the same of it', async (what, way) => {
    const r = app(async (city) => { if (city === 'Paris') await r.session.thread().record([MESSAGES[what]]); });
    for (const id of await r.asks(['Paris', 'Rome'])) await recordApproval(r.session, id, true);
    const go = async (): Promise<unknown> => (way === 'send' ? await r.agent.send(r.session, '') : await r.stream());
    await go();
    await go();
    expect({ ran: r.ran, paris: await r.stored('Paris'), rome: await r.stored('Rome') }).toEqual({ ran: ['Paris'], paris: ['Sunny in Paris'], rome: [REPLACED] });
    expect({ paris: r.read('Paris'), rome: r.read('Rome') }).toEqual({ paris: [['Sunny in Paris'], ['Sunny in Paris']], rome: [[REPLACED], [REPLACED]] });
    expect(r.told('Rome')).toEqual(way === 'send' ? [] : [`refused: ${REPLACED}`]);
  });

  it.each(Object.entries(MESSAGES))('%s between the look at the only call and its start: it does not start', async (_what, message) => {
    const r = app();
    const [id] = await r.asks(['Rome']);
    await recordApproval(r.session, id!, true);
    r.store.before = async () => { await r.session.thread().record([message]); };
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');
    expect({ ran: r.ran, stored: await r.stored('Rome'), read: r.read('Rome') }).toEqual({ ran: [], stored: [REPLACED], read: [[REPLACED], [REPLACED]] });
  });

  it('a user message while the first call runs, and a denial of the second before it: the model reads the reason', async () => {
    const r = app(async (city) => {
      if (city !== 'Paris') return;
      await recordApproval(r.session, ids[1]!, false, 'not Rome');
      await r.session.thread().record([MESSAGES['a user message']]);
    });
    const ids = await r.asks(['Paris', 'Rome']);
    for (const id of ids) await recordApproval(r.session, id, true);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');
    expect({ ran: r.ran, stored: await r.stored('Rome'), read: r.read('Rome') }).toEqual({ ran: ['Paris'], stored: ['not Rome'], read: [['not Rome'], ['not Rome']] });
  });

  it('in a step the application recorded: the second call does not start, and nothing is stored for it', async () => {
    const r = app(async (city) => { if (city === 'Paris') await r.session.thread().record([MESSAGES['a user message']]); });
    const cities = ['Paris', 'Rome'];
    await r.session.thread().record([{ type: 'user', content: 'Weather?' }, {
      type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['weather'],
      tool_calls: cities.map((city) => ({ id: `call_${city}`, name: 'weather', arguments: { city }, result_id: null, reasoning_id: null, reasoning_summary: null })),
      tool_approval_requests: cities.map((city) => ({ approval_id: `apr_${city}`, tool_call_id: `call_${city}`, arguments_format: 1 })),
    }]);
    for (const city of cities) await recordApproval(r.session, `apr_${city}`, true);
    await r.stream('');
    await r.stream('');
    expect({ ran: r.ran, stored: await r.stored('Rome'), read: r.read('Rome'), told: r.told('Rome') }).toEqual({ ran: ['Paris'], stored: [], read: [[MAY]], told: [`refused: ${MAY}`] });
  });

  it('no message: both calls run', async () => {
    const r = app();
    for (const id of await r.asks(['Paris', 'Rome'])) await recordApproval(r.session, id, true);
    await r.agent.send(r.session, '');
    await r.agent.send(r.session, '');
    expect({ ran: r.ran, rome: await r.stored('Rome') }).toEqual({ ran: ['Paris', 'Rome'], rome: ['Sunny in Rome'] });
  });

  it('a user message while the only call runs: it is not stopped, and its result is stored', async () => {
    const r = app(async () => { await r.session.thread().record([MESSAGES['a user message']]); });
    const [id] = await r.asks(['Paris']);
    await recordApproval(r.session, id!, true);
    await r.agent.send(r.session, '');
    expect({ ran: r.ran, stored: await r.stored('Paris') }).toEqual({ ran: ['Paris'], stored: ['Sunny in Paris'] });
  });
});

describe('a denial while a run is under way', () => {
  it.each(['recordApproval', 'recordDecisions', 'streamDecision'] as const)('%s while the first call runs: the second does not start, and the model reads the reason', async (way) => {
    const codes: unknown[] = [];
    const r = app(async (city) => {
      if (city !== 'Paris') return;
      const denial = { approvalId: ids[1]!, approved: false, reason: 'not Rome' };
      if (way === 'recordApproval') await recordApproval(r.session, denial.approvalId, false, denial.reason);
      else if (way === 'recordDecisions') await recordDecisions(r.session, [denial]);
      else try { for await (const _step of r.agent.streamDecision(r.session, [denial])) { /* read to its end */ } } catch (error) { codes.push((error as { code?: unknown }).code); }
    });
    const ids = await r.asks(['Paris', 'Rome']);
    for (const id of ids) await recordApproval(r.session, id, true);
    await r.agent.send(r.session, '');
    expect({ ran: r.ran, stored: await r.stored('Rome'), read: r.read('Rome').at(-1) }).toEqual({ ran: ['Paris'], stored: ['not Rome'], read: ['not Rome'] });
    // The stream could not take the session from the run, and said so: its denial counts all the same.
    expect(codes).toEqual(way === 'streamDecision' ? ['session_locked'] : []);
  });
});

describe('a chat 0.11.3 left', () => {
  it('it stored "Not run" for a call after the result the application had stored: the model reads the result of the application', async () => {
    const r = app();
    const [paris, rome] = await r.asks(['Paris', 'Rome']);
    const result = (city: string, text: string): JsonObject => ({ tool_call_id: `call_${city}`, tool_name: 'weather', args: { city }, result: text, tool_call_result_id: null, artifacts: [] });
    const yes = [paris!, rome!].map((approval_id) => ({ approval_id, approved: true, reason: null }));
    const key = `${r.session.key()}:thread`;
    const payload = (await r.store.get(key))!;
    const messages = payload.messages as JsonObject[];
    const rows: [JsonObject, boolean][] = [
      [{ type: 'tool_result', tool_results: [], tool_approval_responses: yes }, true],
      [{ type: 'tool_result', tool_results: [], tool_approval_responses: [], harness_started: { tool_call_id: 'call_Paris', tool_name: 'weather', approval_id: paris! }, harness_answers_step: { position: 2 } }, true],
      [{ type: 'tool_result', tool_results: [result('Rome', 'Dry, from the application')], tool_approval_responses: [] }, false],
      [{ type: 'tool_result', tool_results: [result('Paris', 'Sunny in Paris'), result('Rome', NOT_OPEN)], tool_approval_responses: yes, harness_answers_step: { position: 2 } }, true],
    ];
    await r.store.put(key, { ...payload, messages: [...messages, ...rows.map(([message, harness], at) => ({ position: messages.length + at + 1, message, run_id: harness ? 'a run' : null, recorded_at: '2026-12-24T00:00:00.000Z', ...(harness ? { harness: true } : {}) }))] });
    await r.agent.send(r.session, 'And now?');
    expect({ ran: r.ran, paris: r.read('Paris'), rome: r.read('Rome') }).toEqual({ ran: [], paris: [['Sunny in Paris']], rome: [['Dry, from the application']] });
  });
});
