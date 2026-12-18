import { mkdtemp } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  FileSessionStore,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type HarnessTool,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

/**
 * What a model client is handed is plain JSON data of its own: it shares no
 * mutable object with the host's configuration, and a schema that is not plain
 * JSON, or is too deep or too large, is refused with a clear error rather than
 * copied. These enter through `send()` / `sendStructured()`.
 */

async function aSession(mode = 'chat'): Promise<Session> {
  const directory = await mkdtemp(join(tmpdir(), 'prism-harness-request-data-'));
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory) },
    stores: { ephemeral: 'memory', durable: 'files' },
  });
  const session = harness.for({ type: 'User', id: 1 }).session('request-data');
  await session.usingMode(mode);
  await session.usingProvider('anthropic');
  await session.usingModel('claude-sonnet-5-5');

  return session;
}

/** Exactly `levels` nested maps: the root is level 1. */
function nested(levels: number): JsonObject {
  let value: JsonObject = { type: 'object' };
  for (let level = 1; level < levels; level++) value = { type: 'object', a: value };

  return value;
}

describe('request data is the client\'s own copy', () => {
  it('a client mutating provider options or the schema changes neither the config nor the next run', async () => {
    const declared = { temperature: 0.2, nested: { a: 1 }, list: [1, 2] };
    const config = { default: 'chat', modes: { chat: { tools: [], provider_options: declared } } };
    const modes = new ModeRegistry(config);
    const schema: JsonObject = { type: 'object', properties: { answer: { type: 'string' } }, required: ['answer'] };
    const seen: string[] = [];
    const client = async (request: LlmRequest): Promise<LlmResponse> => {
      seen.push(JSON.stringify({ options: request.providerOptions, schema: request.schema ?? null }));
      const options = request.providerOptions as Record<string, unknown>;
      const attempts = [
        () => { options.temperature = 2; },
        () => { (options.nested as Record<string, unknown>).a = 99; },
        () => { (options.list as unknown[]).push(3); },
        () => { delete options.nested; },
        () => { ((request.schema as Record<string, unknown>).properties as Record<string, unknown>).answer = { type: 'number' }; },
        () => { (request.schema as Record<string, unknown>).required = []; },
      ];
      for (const attempt of attempts) try { attempt(); } catch { /* a frozen copy refuses */ }

      return { text: '{"answer":"x"}', structured: { answer: 'x' }, finishReason: 'stop' };
    };
    const agent = new AgentRuntime({ client, modes, tools: new ToolRegistry() });

    await agent.sendStructured(await aSession(), 'one', schema);
    await agent.sendStructured(await aSession(), 'two', schema);

    const expected = JSON.stringify({ options: { temperature: 0.2, nested: { a: 1 }, list: [1, 2] }, schema });
    expect(seen).toEqual([expected, expected]);
    expect(declared).toEqual({ temperature: 0.2, nested: { a: 1 }, list: [1, 2] });
    expect(schema).toEqual({ type: 'object', properties: { answer: { type: 'string' } }, required: ['answer'] });
  });

  it('refuses provider options that are not plain JSON when the mode is parsed', () => {
    const modes = new ModeRegistry({ default: 'chat', modes: { chat: { tools: [], provider_options: { temperature: Number.NaN } } } });

    expect(() => modes.resolve('chat')).toThrow(expect.objectContaining({ code: 'mode_malformed' }));
  });

  it('refuses a structured schema with a cycle before any model call', async () => {
    const schema: Record<string, unknown> = { type: 'object' };
    schema.properties = { self: schema };
    let calls = 0;
    const agent = new AgentRuntime({
      client: async () => { calls++; return { text: '{}', structured: {}, finishReason: 'stop' }; },
      modes: new ModeRegistry({ default: 'chat', modes: { chat: { tools: [] } } }),
      tools: new ToolRegistry(),
    });

    await expect(agent.sendStructured(await aSession(), 'go', schema as JsonObject)).rejects.toMatchObject({ code: 'json_value_refused' });
    expect(calls).toBe(0);
  });
});

describe('a tool schema with no JSON form is refused, not copied', () => {
  async function offer(tool: HarnessTool): Promise<{ result: Promise<unknown>; requests: LlmRequest[] }> {
    const requests: LlmRequest[] = [];
    const agent = new AgentRuntime({
      client: async (request) => { requests.push(request); return { text: 'done', finishReason: 'stop' }; },
      modes: new ModeRegistry({ default: 'chat', modes: { chat: { tools: [tool.name] } } }),
      tools: new ToolRegistry().register(tool),
    });

    return { result: agent.send(await aSession(), 'go'), requests };
  }

  function withSchema(parameters: unknown): HarnessTool {
    return Object.assign({ name: 'hostile', handle: () => 'ran' }, { parameters }) as HarnessTool;
  }

  it('refuses a cycle', async () => {
    const parameters: Record<string, unknown> = { type: 'object' };
    parameters.properties = { loop: parameters };
    const { result, requests } = await offer(withSchema(parameters));

    await expect(result).rejects.toMatchObject({ code: 'json_value_refused' });
    expect(requests).toHaveLength(0);
  });

  it('accepts 64 levels and refuses 65', async () => {
    const ok = await offer(withSchema(nested(64)));
    await expect(ok.result).resolves.toMatchObject({ text: 'done' });

    const deep = await offer(withSchema(nested(65)));
    await expect(deep.result).rejects.toMatchObject({ code: 'json_value_refused' });
    expect(deep.requests).toHaveLength(0);
  });

  it('refuses a schema larger than 1 MiB', async () => {
    const { result, requests } = await offer(withSchema({ type: 'object', description: 'x'.repeat(1_048_577) }));

    await expect(result).rejects.toMatchObject({ code: 'json_value_refused' });
    expect(requests).toHaveLength(0);
  });

  it('refuses NaN and Infinity', async () => {
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY]) {
      const { result } = await offer(withSchema({ type: 'number', maximum: bad }));
      await expect(result).rejects.toMatchObject({ code: 'json_value_refused' });
    }
  });

  it('drops a __proto__ key, and the copy keeps the ordinary prototype', async () => {
    const parameters = JSON.parse('{"type":"object","__proto__":{"polluted":true},"properties":{}}') as JsonObject;
    const { result, requests } = await offer(withSchema(parameters));
    await result;

    const copy = requests[0]!.tools[0]!.parameters!;
    expect(Object.keys(copy)).toEqual(['type', 'properties']);
    expect(Object.getPrototypeOf(copy)).toBe(Object.prototype);
    expect((copy as Record<string, unknown>).polluted).toBeUndefined();
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
  });

  it('reads parametersAsSchema() and holds it to the same rules', async () => {
    const good = await offer({ name: 'hostile', handle: () => 'ran', parametersAsSchema: () => ({ type: 'object', properties: {} }) } as HarnessTool);
    await good.result;
    expect(good.requests[0]!.tools[0]!.parameters).toEqual({ type: 'object', properties: {} });

    const bad = await offer({ name: 'hostile', handle: () => 'ran', parametersAsSchema: () => ({ type: 'number', minimum: Number.NaN }) } as HarnessTool);
    await expect(bad.result).rejects.toMatchObject({ code: 'json_value_refused' });

    const callable = await offer({ name: 'hostile', handle: () => 'ran', parametersAsSchema: () => ({ type: 'object', run: () => 'x' }) } as HarnessTool);
    await expect(callable.result).rejects.toMatchObject({ code: 'json_value_refused' });
  });
});

describe('every refusal of a copied value is json_value_refused', () => {
  async function outcome(parameters: unknown): Promise<unknown> {
    const agent = new AgentRuntime({
      client: async () => ({ text: 'done', finishReason: 'stop' }),
      modes: new ModeRegistry({ default: 'chat', modes: { chat: { tools: ['hostile'] } } }),
      tools: new ToolRegistry().register(Object.assign({ name: 'hostile', handle: () => 'ran' }, { parameters }) as HarnessTool),
    });

    return agent.send(await aSession(), 'go').then(() => 'accepted', (error: unknown) => error);
  }

  it('refuses a lone surrogate in a value and in a key, as the Python port does', async () => {
    const lone = String.fromCharCode(0xd800);
    expect(await outcome({ k: lone })).toMatchObject({ code: 'json_value_refused' });
    expect(await outcome({ [String.fromCharCode(0xdfff)]: 1 })).toMatchObject({ code: 'json_value_refused' });
    expect(await outcome({ k: `${String.fromCharCode(0xd83d)}${String.fromCharCode(0xde00)}` })).toBe('accepted');
  });

  it('maps a value that throws while it is read', async () => {
    const parameters = { type: 'object', get properties(): never { throw new RangeError('no'); } };
    expect(await outcome(parameters)).toMatchObject({ code: 'json_value_refused' });

    const trap = new Proxy({}, { ownKeys: () => { throw new TypeError('no keys'); } });
    expect(await outcome({ type: 'object', properties: trap })).toMatchObject({ code: 'json_value_refused' });
  });
});
