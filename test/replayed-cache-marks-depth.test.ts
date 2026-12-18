import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type Session,
} from '../src/index.js';

// A mark in replayed provider content is removed at ANY depth: inside every
// provider_tool_results entry, inside any block's `content` (a list or an
// object), anywhere in a tool result (a block carrying `tool_use_id`, or
// typed `tool_result` / `*_tool_result`), and in a list of blocks nested in a
// replayed list. A tool call's `input` is kept as the call ran, wherever it
// sits, and so is data outside a block's content (a citation). The cases are
// the reference's (fixtures/replayed-mark-depth.json, byte for byte), and the
// oracle reads only the output. Entered at a send: the stored row as written,
// as read, and the request the client receives.

class DurableMemoryStore extends MemorySessionStore {
  override durability(): Durability { return 'durable'; }
}

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const FIXTURE = readFileSync(new URL('./fixtures/replayed-mark-depth.json', import.meta.url), 'utf8');
const CASES = JSON.parse(FIXTURE) as Record<string, JsonObject>;
const fresh = (name: string): JsonObject => (JSON.parse(FIXTURE) as Record<string, JsonObject>)[name]!;

const isObject = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value);

/** Every path in `value` holding a mark key, in any ASCII case, outside a tool call's input. */
function markPaths(value: unknown, path = '$'): string[] {
  if (Array.isArray(value)) return value.flatMap((child, index) => markPaths(child, `${path}.${index}`));
  if (!isObject(value)) return [];
  const isUse = typeof value.type === 'string' && value.type.endsWith('_use');
  const found: string[] = [];
  for (const [key, child] of Object.entries(value)) {
    if (isUse && key === 'input') continue;
    if (key.length === 13 && /^[A-Za-z_]+$/.test(key) && key.toLowerCase() === 'cache_control') found.push(`${path}.${key}`);
    found.push(...markPaths(child, `${path}.${key}`));
  }
  return found;
}

/** The value at a dotted path, or the string 'missing'. */
function at(value: unknown, path: string): unknown {
  let current: unknown = value;
  for (const step of path.split('.')) {
    if (Array.isArray(current) && /^\d+$/.test(step) && Number(step) < current.length) current = current[Number(step)];
    else if (isObject(current) && Object.hasOwn(current, step)) current = current[step];
    else return 'missing';
  }
  return current;
}

// Marks the stored turn may still hold, besides a tool call's input: data
// outside any block's content (a citation; a field a plain block holds,
// `__proto__` included), which the harness never reads.
const ALLOWED = /^\$\.citations\.|^\$\.content_blocks\.\d+\.__proto__\./;

function rig() {
  const requests: LlmRequest[] = [];
  const durable = new DurableMemoryStore();
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'P', tools: ['lookup'], max_steps: 6, sensitive: true, cache: { system: 'off', conversation: 'off', key: 'off' } } } }),
    tools: new ToolRegistry().register({ name: 'lookup', handle: () => 'Found' }),
    config: { provider: 'anthropic', model: 'claude-sonnet-5-5' },
    client: async (request) => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return { text: 'Done.', finishReason: 'stop' }; },
  });
  const harness = new PrismHarness({ drivers: { memory: () => new MemorySessionStore(), durable: () => durable }, stores: { ephemeral: 'memory', durable: 'durable' }, runtime });
  const session = harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
  return { requests, runtime, session, durable };
}

const step = (content: JsonObject): JsonObject => ({ type: 'assistant', content: 'x', tool_calls: [], tool_approval_requests: [], additional_content: content });

/** The turn as written, as read back, and as sent to the client. */
async function roundTrip(name: string): Promise<{ written: string; read: string; sent: string }> {
  const first = rig();
  await first.session.thread().record([{ type: 'user', content: 'Hi' }, step(fresh(name))]);
  const stored = (await first.durable.get(`${first.session.key()}:thread`)) as { messages: Array<{ message: JsonObject }> };
  const written = JSON.stringify(stored.messages[1]!.message.additional_content);

  const second = rig();
  await second.durable.put(`${second.session.key()}:thread`, { messages: [
    { position: 1, message: { type: 'user', content: 'Hi' }, run_id: null, recorded_at: '2026-01-01T00:00:00.000Z' },
    { position: 2, message: step(fresh(name)), run_id: 'run-old', recorded_at: '2026-01-01T00:00:00.000Z', harness: true },
  ] });
  const read = JSON.stringify((await second.session.thread().messages())[1]!.message.additional_content);
  await second.runtime.send(second.session, 'Go on');
  const row = second.requests[0]!.messages.find((message) => message.type === 'assistant');
  return { written, read, sent: JSON.stringify(row?.additional_content) };
}

describe('every mark a replayed provider result holds is removed, at any depth, on write, on read and on the wire', () => {
  for (const name of Object.keys(CASES)) {
    it(name, async () => {
      const content = fresh(name);
      const outputs = Object.values(await roundTrip(name));

      for (const json of outputs) {
        expect(markPaths(JSON.parse(json) as unknown).filter((path) => !ALLOWED.test(path))).toEqual([]);
      }
      // What was not a mark is kept exactly: every tool call input.
      for (const json of outputs) {
        const out = JSON.parse(json) as unknown;
        for (const list of ['content_blocks', 'provider_tool_results']) {
          const blocks = content[list];
          if (!Array.isArray(blocks)) continue;
          blocks.forEach((block, index) => {
            if (isObject(block) && typeof block.type === 'string' && block.type.endsWith('_use') && Object.hasOwn(block, 'input')) {
              expect(JSON.stringify(at(out, `${list}.${index}.input`))).toBe(JSON.stringify(block.input));
            }
          });
        }
        if (name === 'c08_lookalikes_kept') expect(json).toBe(JSON.stringify(content));
        if (name === 'c02_thinking_sig') expect(at(out, 'thinking_blocks.0.signature')).toBe(at(content, 'thinking_blocks.0.signature'));
        if (name === 'c11_result_containing_use') expect(JSON.stringify(at(out, 'content_blocks.0.content.0.input'))).toBe(JSON.stringify(at(content, 'content_blocks.0.content.0.input')));
        if (name === 'c14_other_ac_keys') expect(JSON.stringify(at(out, 'citations'))).toBe(JSON.stringify(content.citations));
      }
    });
  }
});
