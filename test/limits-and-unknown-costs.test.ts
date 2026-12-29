import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  RunLedger,
  SubagentRunner,
  ToolRegistry,
  type HarnessEvent,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';

// What a limit may be, and what a cost cap does with a cost nobody knows.
// Judged at the errors, at the requests the client receives and at how the run
// ends. Offline.

const SCHEMA = { type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };
const DONE: LlmResponse = { text: '{"ok":true}', finishReason: 'stop', structured: { ok: true }, costUsd: 0.1 };
const UNKNOWN = /^cost budget cannot be enforced/;

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

/** An agent whose model gives `answers` in order (a function throws or returns one), then DONE. A subagent's requests are kept apart. */
function rig(answers: (() => LlmResponse)[], child: () => LlmResponse = () => DONE) {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  const session = harness.for({ type: 'User', id: 1 }).session('costs');
  const requests: LlmRequest[] = [];
  const childRequests: LlmRequest[] = [];
  const events: HarnessEvent[] = [];
  const bus = new HarnessEvents();
  bus.listen((event) => { events.push(event); });
  const modes = new ModeRegistry({ default: 'parent', modes: {
    parent: { system_prompt: 'P', tools: ['free', 'helper'], max_steps: 6, subagents: { helper: { mode: 'child', max_steps: 2 } } },
    child: { system_prompt: 'C', tools: [], max_steps: 2 },
  } });
  const tools = new ToolRegistry().register({ name: 'free', handle: () => 'FREE' });
  const agent = new AgentRuntime({
    events: bus, modes, tools,
    client: async (request) => {
      if (request.systemPrompt === 'C') { childRequests.push(request); return child(); }
      requests.push(request);
      return (answers[requests.length - 1] ?? (() => DONE))();
    },
  });
  const context = (cap: number | null = 5): RunContext => {
    const root = RunContext.root('root', new RunBudget(6, cap));
    tools.register(new SubagentRunner(harness, agent).tool(modes.resolve('parent').subagents.helper!, session, root, 'root'));
    return root;
  };
  return { session, agent, requests, childRequests, events, context };
}
const calls = (name: string, costUsd: unknown): (() => LlmResponse) => () => ({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c', name, arguments: { task: 'x' } }], costUsd: costUsd as number });
const failing = (error: unknown): (() => LlmResponse) => () => { throw error; };

describe('a limit that is not one is refused', () => {
  const LIMITS = [
    ['steps', 'max_steps', 'A step budget must be a whole, non-negative number of steps.', [-1, 2.5, Number.NaN, Number.POSITIVE_INFINITY, 2 ** 53, '3']],
    ['cost', 'max_cost_usd', 'A cost budget must be a finite, non-negative number of USD or null.', [-0.01, Number.NaN, Number.POSITIVE_INFINITY, '1']],
    ['time', 'max_seconds', 'A time budget must be a finite, non-negative number of seconds or null.', [-1, Number.NaN, Number.POSITIVE_INFINITY, '60']],
  ] as const;
  for (const [what, key, text, values] of LIMITS) {
    it.each(values.map((value) => [typeof value === 'string' ? `the text ${value}` : String(value), value] as const))(`${what}, %s: by RunBudget, and by a subagent's declared limits`, (_name, value) => {
      const refused = expect.objectContaining({ name: 'TypeError', message: text });
      const given = (body: () => unknown): unknown => { try { return body(); } catch (error) { return error; } };
      expect(given(() => new RunBudget(key === 'max_steps' ? value as number : 1, key === 'max_cost_usd' ? value as number : null, key === 'max_seconds' ? value as number : null))).toEqual(refused);
      expect(given(() => new ModeRegistry({ modes: { p: { system_prompt: 'P', subagents: { s: { mode: 'p', [key]: value } } } } }).resolve('p').subagents)).toEqual(refused);
    });
  }

  it('control: zero is a limit, for each of them', () => {
    const budget = RunBudget.fromConfig({ max_steps: 0, max_cost_usd: 0, max_seconds: 0 });
    expect([budget.maxSteps, budget.maxCostUsd, budget.maxSeconds]).toEqual([0, 0, 0]);
    expect(RunLedger.start('r').exhaustion(new RunBudget(0))).toMatch(/step budget exhausted/);
  });

  it.each([['absent', {}], ['null', { max_steps: null, max_cost_usd: null, max_seconds: null }]])('control: %s is the default number of steps, and no limit of cost or time', (_name, config) => {
    const budget = RunBudget.fromConfig(config);
    expect([budget.maxSteps, budget.maxCostUsd, budget.maxSeconds]).toEqual([8, null, null]);
  });
});

describe('a cost that is not one, under a cap', () => {
  it.each([['NaN', Number.NaN], ['infinite', Number.POSITIVE_INFINITY], ['negative', -1], ['negative and infinite', Number.NEGATIVE_INFINITY], ['a text', '1']])('%s: the run stops before the next request, as for a cost that was not reported', async (_name, cost) => {
    const r = rig([calls('free', cost)]);
    const context = r.context();
    const response = await r.agent.send(r.session, 'go', undefined, context);
    expect(r.requests).toHaveLength(1);
    expect(response.finishReason).toBe('budget_exhausted');
    expect(response.stoppedBecause).toMatch(UNKNOWN);
  });

  it('control: a cost that was not reported stops it, and zero does not', async () => {
    for (const [cost, sent] of [[null, 1], [undefined, 1], [0, 2]] as const) {
      const r = rig([calls('free', cost)]);
      await r.agent.send(r.session, 'go', undefined, r.context());
      expect(r.requests).toHaveLength(sent);
    }
  });

  it('without a cap the run goes on, and its event says that the cost is not known', async () => {
    const r = rig([calls('free', Number.NaN)]);
    expect((await r.agent.send(r.session, 'go', undefined, r.context(null))).finishReason).toBe('stop');
    expect(r.requests).toHaveLength(2);
    expect(r.events.flatMap((event) => (event.type === 'run.finished' ? [event.costUsd] : []))).toEqual([null]);
  });

  it('a known cost is still counted beside it', () => {
    const ledger = RunLedger.start('r');
    for (const cost of [0.5, Number.NaN, -3, 0.25]) ledger.recordCost(cost);
    expect([ledger.costUsd, ledger.unmeteredRuns]).toEqual([0.75, 2]);
  });
});

/** An error with the two fields prism-ts gives its own. */
const http = (httpStatus: number, responseBody: unknown): Error => Object.assign(new Error('The provider refused.'), { httpStatus, responseBody });
const body = (type: string): string => JSON.stringify({ type: 'error', error: { type, message: 'm' } });

describe('a request to the model that failed, under a cap', () => {
  for (const way of ['send', 'stream', 'structured'] as const) {
    it(`${way}: the app gets the error itself, and the tree sends no other request`, async () => {
      const error = new Error('The connection was lost.');
      const r = rig([failing(error)]);
      const context = r.context();
      const turn = async (): Promise<void> => {
        if (way === 'send') await r.agent.send(r.session, 'go', undefined, context);
        else if (way === 'structured') await r.agent.sendStructured(r.session, 'go', SCHEMA, undefined, context);
        else for await (const _step of r.agent.streamSteps(r.session, 'go', undefined, context));
      };
      await expect(turn()).rejects.toBe(error);
      const next = await r.agent.send(r.session, 'again', undefined, context);
      expect(r.requests).toHaveLength(1);
      expect(next.stoppedBecause).toMatch(UNKNOWN);
    });
  }

  const unreadable = Object.defineProperty(http(401, ''), 'responseBody', { get: () => { throw new Error('unreadable'); } });
  it.each<[string, unknown]>([
    ['status 500', http(500, body('invalid_request_error'))],
    ['status 429', http(429, body('rate_limit_error'))],
    ['status 400 with another type', http(400, body('billing_error'))],
    ['status 401 without a body', http(401, null)],
    ['status 401 with a page of text', http(401, '<html>No.</html>')],
    ['status 401 with a broken body', http(401, body('authentication_error').slice(0, -2))],
    ['status 401 with a body nested very deeply', http(401, '['.repeat(200_000))],
    ['status 401 with the body null', http(401, 'null')],
    ['status 401 with a body that is no text', http(401, { error: { type: 'authentication_error' } })],
    ['status 401 with a body that throws when it is read', unreadable],
    ['no status, the type alone', Object.assign(new Error('x'), { responseBody: body('authentication_error') })],
    ['a text that was thrown', 'no error object'],
    ['null that was thrown', null],
  ])('%s: its cost is not known, and the app gets what was thrown', async (_name, thrown) => {
    const r = rig([failing(thrown)]);
    const context = r.context();
    const got = await r.agent.send(r.session, 'go', undefined, context).then(() => 'nothing was thrown', (error: unknown) => error);
    expect(got).toBe(thrown);
    const next = await r.agent.send(r.session, 'again', undefined, context);
    expect(r.requests).toHaveLength(1);
    expect(next.stoppedBecause).toMatch(UNKNOWN);
  });

  it.each([[400, 'invalid_request_error'], [401, 'authentication_error'], [403, 'permission_error'], [404, 'not_found_error'], [401, 'invalid_request_error']])('control: status %i, %s: it cost nothing, and the next request goes out', async (status, type) => {
    const error = http(status, body(type));
    const r = rig([failing(error)]);
    const context = r.context();
    await expect(r.agent.send(r.session, 'go', undefined, context)).rejects.toBe(error);
    expect((await r.agent.send(r.session, 'again', undefined, context)).finishReason).toBe('stop');
    expect([r.requests.length, context.ledger.costUsd]).toEqual([2, 0.1]);
  });

  it('it was a subagent\'s: the parent sends no other request', async () => {
    const r = rig([calls('helper', 0.1)], failing(new Error('The connection was lost.')));
    const response = await r.agent.send(r.session, 'go', undefined, r.context());
    expect([r.requests.length, r.childRequests.length]).toEqual([1, 1]);
    expect(response.stoppedBecause).toMatch(UNKNOWN);
  });

  it('control: it was a subagent\'s, and the provider refused it before it generated anything: the parent goes on', async () => {
    const r = rig([calls('helper', 0.1)], failing(http(401, body('authentication_error'))));
    const response = await r.agent.send(r.session, 'go', undefined, r.context());
    expect([r.requests.length, r.childRequests.length]).toEqual([2, 1]);
    expect(response.finishReason).toBe('stop');
  });
});

it('a failed request without a cap: the next one goes out, and the tree\'s ledger holds that a cost is not known', async () => {
  const r = rig([failing(new Error('The connection was lost.'))]);
  const context = r.context(null);
  await expect(r.agent.send(r.session, 'go', undefined, context)).rejects.toThrow('The connection was lost.');
  expect((await r.agent.send(r.session, 'again', undefined, context)).finishReason).toBe('stop');
  expect([r.requests.length, context.ledger.unmeteredRuns]).toEqual([2, 1]);
});
