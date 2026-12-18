import { readFileSync } from 'node:fs';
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
  type JsonValue,
  type LlmRequest,
} from '../src/index.js';

/**
 * The boundary cases both ports agree on, from a vector file vendored
 * byte-identically into prism-harness-py. Each case is a tool's schema, offered
 * through `send()`: accepted ones reach the client as exactly the expected
 * compact JSON; refused ones stop the run with `json_value_refused` before any
 * model call.
 */

interface Build { kind: string; levels?: number; bytes?: number; text?: string }
interface Vector { name: string; build: Build; outcome: 'accepted' | 'refused'; expect?: string; bytes?: number }

const vectors = (JSON.parse(readFileSync(new URL('./fixtures/plain-json-vectors.json', import.meta.url), 'utf8')) as { cases: Vector[] }).cases;

function build(spec: Build): JsonValue {
  switch (spec.kind) {
    case 'nest_object': {
      let value: JsonValue = {};
      for (let level = 1; level < spec.levels!; level++) value = { a: value };
      return value;
    }
    case 'nest_array': {
      let inner: JsonValue = [];
      for (let level = 2; level < spec.levels!; level++) inner = [inner];
      return { a: inner };
    }
    case 'sized_string':
      return { k: 'x'.repeat(spec.bytes! - 8) };
    case 'sized_list':
      return { k: new Array<number>(Math.floor((spec.bytes! - 7) / 2)).fill(1) };
    case 'json':
      return JSON.parse(spec.text!) as JsonValue;
    default:
      throw new Error(`unknown vector kind ${spec.kind}`);
  }
}

describe('plain JSON boundary vectors shared with the Python port', () => {
  it.each(vectors)('$name is $outcome', async (vector) => {
    const requests: LlmRequest[] = [];
    const tool = Object.assign({ name: 'vector', handle: () => 'ran' }, { parameters: build(vector.build) }) as HarnessTool;
    const directory = await mkdtemp(join(tmpdir(), 'prism-harness-vectors-'));
    const harness = new PrismHarness({
      drivers: { memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory) },
      stores: { ephemeral: 'memory', durable: 'files' },
    });
    const session = harness.for({ type: 'User', id: 1 }).session('vectors');
    await session.usingMode('chat');
    await session.usingProvider('anthropic');
    await session.usingModel('claude-sonnet-5-5');
    const agent = new AgentRuntime({
      client: async (request) => { requests.push(request); return { text: 'done', finishReason: 'stop' }; },
      modes: new ModeRegistry({ default: 'chat', modes: { chat: { tools: ['vector'] } } }),
      tools: new ToolRegistry().register(tool),
    });

    const sent = agent.send(session, 'go');

    if (vector.outcome === 'refused') {
      await expect(sent).rejects.toMatchObject({ code: 'json_value_refused' });
      expect(requests).toHaveLength(0);
      return;
    }
    await sent;
    const copied = JSON.stringify(requests[0]!.tools[0]!.parameters);
    expect(copied).toBe(vector.expect ?? JSON.stringify(build(vector.build)));
    expect(new TextEncoder().encode(copied).length).toBe(vector.bytes);
  });
});
