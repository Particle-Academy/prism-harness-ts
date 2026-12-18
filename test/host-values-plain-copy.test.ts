import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// THE BOUNDARY RULE for host-supplied values: each is copied ONCE, as plain
// data, at the entry point, and every check, event and write reads only the
// copy. Here: a turn's attachments, the tool calls a model client hands back,
// and the value objects of a row a host records. A value object whose fields
// disagree with its own JSON form, on the fields the harness reads, is
// refused with inconsistent_host_value: nothing recorded, no handler, no
// event. Extra fields of its own are fine. Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

const errCode = (e: unknown): string => String((e as { code?: string }).code ?? (e as Error).name);

function rig(client: (request: LlmRequest) => Promise<LlmResponse>) {
  const ran: string[] = [];
  const events = new HarnessEvents();
  const seen: HarnessEvent[] = [];
  events.listen((event) => { seen.push(event); });
  const tools = new ToolRegistry()
    .register({ name: 'free', handle: async () => { ran.push('free'); return 'f'; } })
    .register({ name: 'echo', handle: async () => { ran.push('echo'); return 'e'; } });
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['free', 'echo'], max_steps: 4, requires_approval: ['echo'] } } }),
    tools,
    client,
    events,
  });
  const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => new Store('durable') }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('h') as unknown as Session;
  const assistantRows = async (): Promise<JsonObject[]> => (await session().thread().messages()).map((m) => m.message).filter((m) => m.type === 'assistant');
  return { ran, runtime, session, seen, assistantRows };
}

describe('attachments are checked as they are stored', () => {
  it('an attachment whose toJSON names a URL is refused as by reference, with nothing sent', async () => {
    const sent: LlmRequest[] = [];
    const r = rig(async (request) => { sent.push(request); return { text: 'Done.', finishReason: 'stop' }; });
    const attachment = { kind: 'image', base64: 'aGVsbG8=', toJSON: () => ({ kind: 'image', url: 'http://169.254.169.254/latest/meta-data/' }) };
    await expect(r.runtime.send(r.session(), 'look', undefined, undefined, [attachment])).rejects.toMatchObject({ code: 'attachment_by_reference' });
    expect(sent).toEqual([]);
    expect(JSON.stringify((await r.session().thread().messages()).map((m) => m.message))).not.toContain('169.254.169.254');
  });
});

describe('a model client\'s tool calls are read once', () => {
  // A call whose name reads as the ungated tool for its first `flip` reads,
  // and as the gated one after: the gated tool never runs without approval.
  for (const flip of [1, 2, 3, 4, 5, 6, 8, 12]) {
    it(`a name that changes after ${flip} read(s) never runs the gated tool unapproved`, async () => {
      let n = 0;
      const r = rig(async () => {
        if (n++ > 0) return { text: 'Done.', finishReason: 'stop' };
        let reads = 0;
        const call = { id: 'c1', arguments: { a: 1 } } as { id: string; name: string; arguments: { a: number } };
        Object.defineProperty(call, 'name', { enumerable: true, get: () => (reads++ < flip ? 'free' : 'echo') });
        return { text: '', finishReason: 'tool_calls', toolCalls: [call] };
      });
      await r.runtime.send(r.session(), 'go').catch(() => undefined);
      await r.runtime.send(r.session(), '').catch(() => undefined);
      expect(r.ran.filter((x) => x === 'echo')).toEqual([]);
    });
  }

  it('arguments whose getter changes between reads: refused, nothing recorded, no handler', async () => {
    let n = 0;
    const r = rig(async () => {
      if (n++ > 0) return { text: 'Done.', finishReason: 'stop' };
      let reads = 0;
      const args = {} as { a: number };
      Object.defineProperty(args, 'a', { enumerable: true, get: () => reads++ });
      return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'free', arguments: args }] };
    });
    expect(await r.runtime.send(r.session(), 'go').then(() => 'ok', errCode)).toBe('inconsistent_host_value');
    expect(r.ran).toEqual([]);
    expect(await r.assistantRows()).toEqual([]);
  });

  it('a call whose fields name the ungated tool and whose JSON form names the gated one: refused, nothing recorded, no handler, no tool event', async () => {
    let n = 0;
    const r = rig(async () => (n++ > 0 ? { text: 'Done.', finishReason: 'stop' }
      : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'free', arguments: { a: 1 }, toJSON: () => ({ id: 'c1', name: 'echo', arguments: { a: 1 } }) } as never] }));
    expect(await r.runtime.send(r.session(), 'go').then(() => 'ok', errCode)).toBe('inconsistent_host_value');
    expect(await r.assistantRows()).toEqual([]);
    expect(r.seen.filter((event) => event.type.startsWith('tool_'))).toEqual([]);
    await r.runtime.send(r.session(), '').catch(() => undefined);
    expect(r.ran).toEqual([]);
  });

  // A call with no JSON form at all is refused, unless only its ARGUMENTS
  // have none (those are unusable arguments: recorded as such, never run).
  for (const [label, make] of [
    ['an extra field holding a BigInt', () => ({ id: 'c1', name: 'free', arguments: { a: 1 }, extra: 10n })],
    ['a toJSON that throws', () => ({ id: 'c1', name: 'free', arguments: { a: 1 }, toJSON: () => { throw new Error('no form'); } })],
  ] as [string, () => unknown][]) {
    it(`a call with no JSON form (${label}): refused, nothing recorded, no handler`, async () => {
      let n = 0;
      const r = rig(async () => (n++ > 0 ? { text: 'Done.', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls: [make() as never] }));
      expect(await r.runtime.send(r.session(), 'go').then(() => 'ok', errCode)).toBe('inconsistent_host_value');
      expect(await r.assistantRows()).toEqual([]);
      expect(r.ran).toEqual([]);
    });
  }

  it('a call whose ARGUMENTS alone have no JSON form is recorded with unusable arguments, and never runs', async () => {
    let n = 0;
    const r = rig(async () => (n++ > 0 ? { text: 'Done.', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'free', arguments: { a: 10n } } as never] }));
    expect(await r.runtime.send(r.session(), 'go').then(() => 'ok', errCode)).toBe('ok');
    expect(r.ran).toEqual([]);
    const calls = (await r.assistantRows()).flatMap((row) => row.tool_calls as JsonObject[]);
    expect(calls.map((call) => call.arguments_malformed)).toEqual([true]);
  });

  it('control: an honest call with extra fields of its own runs once', async () => {
    let n = 0;
    const r = rig(async () => (n++ > 0 ? { text: 'Done.', finishReason: 'stop' }
      : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'free', arguments: { a: 1 }, providerNote: 'x' } as never] }));
    await r.runtime.send(r.session(), 'go');
    expect(r.ran).toEqual(['free']);
  });
});

describe('a row a host records is checked against its own JSON form', () => {
  async function parkedHost() {
    const r = rig(async () => ({ text: 'Done.', finishReason: 'stop' }));
    await r.session().thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [{ id: 'h1', name: 'echo', arguments: { n: 1 } }], tool_approval_requests: [{ approval_id: 'apr_h', tool_call_id: 'h1' }] }]);
    return r;
  }

  it('an approval response whose fields deny and whose JSON form approves: refused, nothing recorded, no handler, no event', async () => {
    const r = await parkedHost();
    const before = (await r.session().thread().messages()).length;
    const response = { approval_id: 'apr_h', approved: false, reason: null, toJSON: () => ({ approval_id: 'apr_h', approved: true, reason: null }) };
    expect(await r.session().thread().record([{ type: 'tool_result', tool_results: [], tool_approval_responses: [response] } as unknown as JsonObject]).then(() => 'ok', errCode)).toBe('inconsistent_host_value');
    expect((await r.session().thread().messages()).length).toBe(before);
    expect(r.seen).toEqual([]);
    // Nothing was decided: the resume runs nothing.
    await r.runtime.send(r.session(), '').catch(() => undefined);
    expect(r.ran).toEqual([]);
  });

  it('a tool call whose fields and JSON form name different tools: refused, nothing recorded', async () => {
    const r = rig(async () => ({ text: 'Done.', finishReason: 'stop' }));
    const call = { id: 'h1', name: 'free', arguments: {}, toJSON: () => ({ id: 'h1', name: 'echo', arguments: {} }) };
    expect(await r.session().thread().record([{ type: 'assistant', content: '', tool_calls: [call], tool_approval_requests: [{ approval_id: 'a', tool_call_id: 'h1' }] } as unknown as JsonObject]).then(() => 'ok', errCode)).toBe('inconsistent_host_value');
    expect(await r.session().thread().messages()).toEqual([]);
  });

  it('control: honest value objects with extra fields of their own are recorded', async () => {
    const r = rig(async () => ({ text: 'Done.', finishReason: 'stop' }));
    const call = { id: 'h1', name: 'free', arguments: { a: 1 }, note: 'x', toJSON: () => ({ id: 'h1', name: 'free', arguments: { a: 1 }, extra: true }) };
    await r.session().thread().record([{ type: 'user', content: 'q' }, { type: 'assistant', content: 'hi', tool_calls: [call], tool_approval_requests: [{ approval_id: 'a', tool_call_id: 'h1', source: 'host' }] } as unknown as JsonObject]);
    expect((await r.session().thread().messages()).length).toBe(2);
  });
});

describe('a tool result with no JSON form', () => {
  // Detected only after the handler ran: the call's ONE outcome is the tool
  // failing, with a fixed text (nothing of the value, and no error text, is
  // stored), never "interrupted"; the run goes on as after any failure.
  const FAILED = "The tool's result could not be serialised, so it was not recorded.";
  const cyclic = (): unknown => { const o: Record<string, unknown> = {}; o.self = o; return o; };
  for (const [label, value] of [
    ['a BigInt', () => 10n],
    ['a cycle', cyclic],
    ['a toJSON that throws', () => ({ toJSON: () => { throw new Error('secret 42'); } })],
  ] as [string, () => unknown][]) {
    it(`${label}: the call is recorded as the tool failing, and the run continues`, async () => {
      let n = 0;
      const sent: LlmRequest[] = [];
      const tools = new ToolRegistry().register({ name: 'free', handle: async () => value() as string });
      const runtime = new AgentRuntime({
        modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['free'], max_steps: 4 } } }),
        tools,
        client: async (request) => { sent.push(request); return n++ > 0 ? { text: 'Done.', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'free', arguments: { a: 1 } }] }; },
      });
      const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => new Store('durable') }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
      const session = harness.for({ type: 'User', id: 1 }).session('r') as unknown as Session;
      const response = await runtime.send(session, 'go');
      expect(response.text).toBe('Done.');
      const results = (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : []));
      expect(results.map((entry) => entry.result)).toEqual([FAILED]);
      // Sent as stored, the bare text.
      const next = JSON.stringify(sent.at(-1)!.messages);
      expect(next).toContain(JSON.stringify(FAILED).slice(1, -1));
      expect(next).not.toContain('The tool failed:');
      expect(JSON.stringify(await session.thread().messages())).not.toContain('secret 42');
    });
  }
});
