import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';

// A tool, a client or an app that changes a call's arguments changes its own
// copy: what the model sent stays in the stored call, in the stored result, in
// what a person is shown and in the next request. Judged at those four and at
// what each tool received. Offline.

type Calls = NonNullable<LlmResponse['toolCalls']>;

/** An app's own store that hands back, and keeps, the very objects it is given. */
class LiveStore extends MemorySessionStore {
  readonly #held = new Map<string, JsonObject>();
  override durability(): 'durable' { return 'durable'; }
  override async get(key: string): Promise<JsonObject | null> { return this.#held.get(key) ?? null; }
  override async put(key: string, payload: JsonObject): Promise<void> { this.#held.set(key, payload); }
}
class CopyingStore extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const SENT = { path: '/tmp/a', options: { force: false } };
const sent = (): JsonObject => structuredClone(SENT) as JsonObject;
const top = (args: JsonObject): void => { args.path = 'CHANGED'; };
const nested = (args: JsonObject): void => { (args.options as JsonObject).force = 'CHANGED'; };

function rig(calls: Calls, options: { gated?: string[]; live?: boolean; body?: (name: string, args: JsonObject) => void } = {}) {
  const store = options.live === true ? new LiveStore() : new CopyingStore();
  const memory = new MemorySessionStore();
  const received: JsonObject[] = [];
  const requests: LlmRequest[] = [];
  const session = new PrismHarness({ drivers: { m: () => memory, d: () => store }, stores: { ephemeral: 'm', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('copied');
  const handle = (name: string) => (args: JsonObject): string => {
    received.push(JSON.parse(JSON.stringify(args)) as JsonObject);
    options.body?.(name, args);
    return `${name} done`;
  };
  const agent = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length === 1 ? { text: '', finishReason: 'tool_calls', toolCalls: calls } : { text: 'done', finishReason: 'stop' };
    },
    tools: new ToolRegistry().register({ name: 'one', handle: handle('one') }).register({ name: 'two', handle: handle('two') }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['one', 'two'], max_steps: 4, requires_approval: options.gated ?? [] } } }),
  });
  /** The arguments of every stored call, and of every stored result, by call id. */
  const stored = async (): Promise<{ calls: unknown[]; results: unknown[] }> => {
    const rows = (await session.thread().messages()).map((entry) => entry.message);
    return {
      calls: rows.flatMap((row) => (row.tool_calls ?? []) as JsonObject[]).map((call) => call.arguments),
      results: rows.flatMap((row) => (row.tool_results ?? []) as JsonObject[]).map((entry) => entry.args),
    };
  };
  const lastRequest = (): { calls: unknown[]; results: unknown[] } => {
    const rows = requests.at(-1)!.messages as JsonObject[];
    return {
      calls: rows.flatMap((row) => (row.tool_calls ?? []) as JsonObject[]).map((call) => call.arguments),
      results: rows.flatMap((row) => (row.tool_results ?? []) as JsonObject[]).map((entry) => entry.args),
    };
  };
  return { session, agent, received, requests, stored, lastRequest };
}

describe('a tool that changes its arguments', () => {
  for (const [depth, change] of [['at the top level', top], ['in a nested object', nested]] as const) {
    it(`${depth}, on a first run: the stored call, its result and the next request hold what the model sent`, async () => {
      const r = rig([{ id: 'c1', name: 'one', arguments: sent() }], { body: (_name, args) => change(args) });
      await r.agent.send(r.session, 'go');
      expect(r.received).toEqual([SENT]);
      expect(await r.stored()).toEqual({ calls: [SENT], results: [SENT] });
      expect(r.lastRequest()).toEqual({ calls: [SENT], results: [SENT] });
    });

    it(`${depth}, on a resumed run: the tool gets what the person was shown, and the same three hold it`, async () => {
      const r = rig([{ id: 'c1', name: 'one', arguments: sent() }], { gated: ['one'], body: (_name, args) => change(args) });
      const [pending] = (await r.agent.send(r.session, 'go')).pendingApprovals;
      expect(pending!.arguments).toEqual(SENT);
      await recordApproval(r.session, pending!.id, true);
      await r.agent.send(r.session, '');
      expect(r.received).toEqual([SENT]);
      expect(await r.stored()).toEqual({ calls: [SENT], results: [SENT] });
      expect(r.lastRequest()).toEqual({ calls: [SENT], results: [SENT] });
    });
  }

  it('that the client gave to two calls as one object: the second tool gets what the model sent', async () => {
    const shared = sent();
    const r = rig([{ id: 'c1', name: 'one', arguments: shared }, { id: 'c2', name: 'two', arguments: shared }], { body: (name, args) => { if (name === 'one') { top(args); nested(args); } } });
    await r.agent.send(r.session, 'go');
    expect(r.received).toEqual([SENT, SENT]);
  });

  it('that the client gave to two calls as one object, the second one waiting for a person: the person is shown what the model sent', async () => {
    const shared = sent();
    const r = rig([{ id: 'c1', name: 'one', arguments: shared }, { id: 'c2', name: 'two', arguments: shared }], { gated: ['two'], body: (_name, args) => { top(args); nested(args); } });
    const response = await r.agent.send(r.session, 'go');
    expect(r.received).toHaveLength(1);
    expect(response.pendingApprovals.map((pending) => pending.arguments)).toEqual([SENT]);
  });

  for (const live of [true, false]) {
    it(`after its result is stored, in ${live ? 'an app\'s store that hands back its own objects' : 'our memory store'}: the stored call and result hold what the model sent`, async () => {
      const kept: JsonObject[] = [];
      const r = rig([{ id: 'c1', name: 'one', arguments: sent() }], { live, body: (_name, args) => { kept.push(args); } });
      await r.agent.send(r.session, 'go');
      expect(kept).toHaveLength(1);
      top(kept[0]!);
      nested(kept[0]!);
      expect(await r.stored()).toEqual({ calls: [SENT], results: [SENT] });
    });
  }

  it('on a resumed run, in an app\'s store that hands back its own objects: the stored call and result hold what the model sent', async () => {
    const r = rig([{ id: 'c1', name: 'one', arguments: sent() }], { live: true, gated: ['one'], body: (_name, args) => { top(args); nested(args); } });
    const [pending] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    await recordApproval(r.session, pending!.id, true);
    await r.agent.send(r.session, '');
    expect(r.received).toEqual([SENT]);
    expect(await r.stored()).toEqual({ calls: [SENT], results: [SENT] });
  });
});

describe('arguments changed by someone else', () => {
  it('by the client, in its own reply, while a tool runs: the next tool gets what the model sent', async () => {
    const own = sent();
    const r = rig([{ id: 'c1', name: 'one', arguments: {} }, { id: 'c2', name: 'two', arguments: own }], { body: (name) => { if (name === 'one') { top(own); nested(own); } } });
    await r.agent.send(r.session, 'go');
    expect(r.received).toEqual([{}, SENT]);
    expect((await r.stored()).results).toEqual([{}, SENT]);
  });

  it('by the app, in what it was given to show a person: the approved tool gets what the model sent', async () => {
    const r = rig([{ id: 'c1', name: 'one', arguments: sent() }], { live: true, gated: ['one'] });
    const [pending] = (await r.agent.send(r.session, 'go')).pendingApprovals;
    top(pending!.arguments as JsonObject);
    nested(pending!.arguments as JsonObject);
    await recordApproval(r.session, pending!.id, true);
    await r.agent.send(r.session, '');
    expect(r.received).toEqual([SENT]);
  });
});

describe('arguments that would read differently as JSON', () => {
  const REFUSED = 'Not run: the arguments for one are not a JSON object.';
  for (const [name, args] of [
    ['a number past the float range', { amount: Number.POSITIVE_INFINITY }],
    ['an object that writes itself as text', { amount: 1, toJSON: () => '{}' }],
  ] as const) {
    it(`${name}: the tool does not run, and the model is told`, async () => {
      const r = rig([{ id: 'c1', name: 'one', arguments: args as unknown as JsonObject }]);
      await r.agent.send(r.session, 'go');
      expect(r.received).toEqual([]);
      const results = (r.requests.at(-1)!.messages as JsonObject[]).flatMap((row) => (row.tool_results ?? []) as JsonObject[]);
      expect(results.map((entry) => entry.result)).toEqual([REFUSED]);
    });
  }

  it('that cannot be written any more when an approved call is about to start: the call does not run, no start of it is recorded, and the model is told', async () => {
    let spoil = (): void => undefined;
    const r = rig([{ id: 'c1', name: 'one', arguments: sent() }, { id: 'c2', name: 'two', arguments: sent() }], { live: true, gated: ['one', 'two'], body: (name) => { if (name === 'one') spoil(); } });
    const rows = async (): Promise<JsonObject[]> => (await r.session.thread().messages()).map((entry) => entry.message);
    for (const pending of (await r.agent.send(r.session, 'go')).pendingApprovals) await recordApproval(r.session, pending.id, true);
    // An app's store that hands back its own objects: while the first approved tool runs, one inside the second call's arguments stops being writable.
    const second = (await rows()).flatMap((row) => (row.tool_calls ?? []) as JsonObject[])[1]!;
    spoil = () => { Object.defineProperty((second.arguments as JsonObject).options as object, 'toJSON', { enumerable: false, value: () => { throw new Error('cannot be written'); } }); };
    const end = await r.agent.send(r.session, '').then((response) => response.finishReason, () => 'an error');
    expect(r.received).toEqual([SENT]);
    expect((await rows()).filter((row) => 'harness_started' in row).map((row) => (row.harness_started as JsonObject).tool_call_id)).toEqual(['c1']);
    expect(end).toBe('stop');
    const results = (r.requests.at(-1)!.messages as JsonObject[]).flatMap((row) => (row.tool_results ?? []) as JsonObject[]);
    expect(results.map((entry) => entry.result)).toEqual(['one done', 'Not run: the arguments for two are not a JSON object.']);
  });

  it('control: a number that can be written: the tool runs', async () => {
    const r = rig([{ id: 'c1', name: 'one', arguments: { amount: 1 } }]);
    await r.agent.send(r.session, 'go');
    expect(r.received).toEqual([{ amount: 1 }]);
  });
});
