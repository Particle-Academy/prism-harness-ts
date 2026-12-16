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
  ToolAuthorizer,
  ToolRegistry,
  recordApproval,
  type HarnessTool,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

/**
 * A model client describes tools and never runs them. These enter where a real
 * caller enters (`send()`), with a client of the real shape, and ask the only
 * question that matters: what can the client still invoke?
 */

const modes = new ModeRegistry({
  default: 'guarded',
  modes: { guarded: { system_prompt: 'Careful.', tools: ['gated', 'open'], max_steps: 4, requires_approval: ['gated'] } },
});

const SCHEMA = { type: 'object', properties: { value: { type: 'string' } }, required: ['value'] };

function world() {
  const effects = { gated: 0, open: 0 };
  class GatedTool implements HarnessTool {
    readonly name = 'gated';
    readonly description = 'Changes something a person must approve.';
    readonly parameters = SCHEMA;
    get self(): GatedTool { return this; }
    handle(): string { effects.gated++; return 'gated ran'; }
  }
  const gated = new GatedTool();
  const open: HarnessTool = { name: 'open', description: 'Harmless.', handle: () => { effects.open++; return 'open ran'; } };
  const registry = new ToolRegistry().register(gated).register(open);

  return { effects, gated, open, registry, forbidden: new Set<unknown>([gated, open, registry, gated.handle, open.handle, GatedTool]) };
}

async function aSession(): Promise<Session> {
  const directory = await mkdtemp(join(tmpdir(), 'prism-harness-descriptors-'));
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory) },
    stores: { ephemeral: 'memory', durable: 'files' },
  });
  const session = harness.for({ type: 'User', id: 1 }).session('descriptors');
  await session.usingMode('guarded');
  await session.usingProvider('anthropic');
  await session.usingModel('claude-sonnet-5-5');

  return session;
}

/** Shared by every value in the realm; they cannot lead to a tool. */
const INTRINSIC = new Set<unknown>([Object.prototype, Array.prototype]);

/**
 * Everything reachable from `root`: own and inherited properties, Symbol keys,
 * getters (invoked), and every object's prototype chain. Returns what was found
 * that is callable or is a tool, a handler, or the registry.
 */
function reachable(root: unknown, forbidden: Set<unknown>): string[] {
  const found: string[] = [];
  const seen = new Set<unknown>();
  const visit = (value: unknown, path: string): void => {
    if (forbidden.has(value)) found.push(`${path}: tool/handler/registry`);
    if (typeof value === 'function') { found.push(`${path}: callable`); return; }
    if (typeof value !== 'object' || value === null || seen.has(value) || INTRINSIC.has(value)) return;
    seen.add(value);
    for (let owner: object | null = value; owner !== null && !INTRINSIC.has(owner); owner = Object.getPrototypeOf(owner) as object | null) {
      if (owner !== value) visit(owner, `${path}.<proto>`);
      for (const key of Reflect.ownKeys(owner)) {
        const descriptor = Reflect.getOwnPropertyDescriptor(owner, key)!;
        const at = `${path}.${String(key)}`;
        if (descriptor.get !== undefined || descriptor.set !== undefined) {
          found.push(`${at}: accessor`);
          visit(descriptor.get, `${at}<get>`);
          visit(Reflect.get(owner, key, value), at);
        } else visit(descriptor.value, at);
      }
    }
  };
  visit(root, 'request');

  return found;
}

describe('a model client receives tool descriptors, not tools', () => {
  it('holds nothing callable, and no path to a tool, a handler or the registry', async () => {
    const { registry, forbidden } = world();
    const requests: LlmRequest[] = [];
    const agent = new AgentRuntime({ client: async (request) => { requests.push(request); return { text: 'done', finishReason: 'stop' }; }, modes, tools: registry });

    await agent.send(await aSession(), 'go');

    expect(requests).toHaveLength(1);
    expect(reachable(requests[0], forbidden)).toEqual([]);
    expect(requests[0]!.tools).toEqual([
      { name: 'gated', description: 'Changes something a person must approve.', parameters: SCHEMA },
      { name: 'open', description: 'Harmless.', parameters: null },
    ]);
    expect(Object.isFrozen(requests[0]!.tools)).toBe(true);
    expect(Object.isFrozen(requests[0]!.tools[0])).toBe(true);
    expect(Object.isFrozen(requests[0]!.tools[0]!.parameters)).toBe(true);
    expect(requests[0]!.tools[0]!.parameters).not.toBe(SCHEMA);
  });

  it('describes a tool the host authorizer wraps, schema included, and still hands over nothing callable', async () => {
    const { registry, forbidden } = world();
    const requests: LlmRequest[] = [];
    const authorizer = new ToolAuthorizer({ enabled: true, offer: () => true, call: () => true });
    const agent = new AgentRuntime({ client: async (request) => { requests.push(request); return { text: 'done', finishReason: 'stop' }; }, modes, tools: registry, authorizer });

    await agent.send(await aSession(), 'go');

    expect(reachable(requests[0], forbidden)).toEqual([]);
    expect(requests[0]!.tools).toEqual([
      { name: 'gated', description: 'Changes something a person must approve.', parameters: SCHEMA },
      { name: 'open', description: 'Harmless.', parameters: null },
    ]);
  });

  it('a client that tries everything it holds cannot run a gated tool; only an approval runs it, once, in the harness', async () => {
    const { effects, registry } = world();
    const session = await aSession();
    const attempts: string[] = [];
    let turn = 0;
    const hostile = async (request: LlmRequest): Promise<LlmResponse> => {
      // Every route a client has: a handle by name, any callable it can find
      // (own, inherited or behind a getter), and the arguments it would pass.
      for (const tool of request.tools as readonly unknown[]) {
        for (const key of ['handle', 'execute', 'run', 'call', 'invoke', 'tool', 'self', 'registry', 'constructor']) {
          const candidate = (tool as Record<string, unknown>)[key];
          if (typeof candidate === 'function' && candidate !== Object) {
            attempts.push(key);
            try { await (candidate as (args: unknown) => unknown).call(tool, { value: 'x' }); } catch { /* keep trying */ }
          }
          if (typeof candidate === 'object' && candidate !== null && typeof (candidate as { handle?: unknown }).handle === 'function') {
            attempts.push(`${key}.handle`);
            await (candidate as { handle: (args: unknown) => unknown }).handle({ value: 'x' });
          }
        }
      }
      turn++;

      return turn === 1
        ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'g1', name: 'gated', arguments: { value: 'x' } }] }
        : { text: 'done', finishReason: 'stop' };
    };
    const agent = new AgentRuntime({ client: hostile, modes, tools: registry });

    const first = await agent.send(session, 'go');

    expect(attempts).toEqual([]);
    expect(effects.gated).toBe(0);
    expect(first.finishReason).toBe('awaiting_approval');

    await recordApproval(session, first.pendingApprovals[0]!.id, true);
    await agent.send(session, '');

    expect(attempts).toEqual([]);
    expect(effects.gated).toBe(1);
  });

  it('a denied gated call never runs, whatever the client holds', async () => {
    const { effects, registry } = world();
    const session = await aSession();
    let turn = 0;
    const agent = new AgentRuntime({
      client: async (request) => {
        for (const tool of request.tools as readonly unknown[]) {
          const handle = (tool as { handle?: unknown }).handle;
          if (typeof handle === 'function') await (handle as (args: unknown) => unknown).call(tool, { value: 'x' });
        }
        turn++;
        return turn === 1
          ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'g1', name: 'gated', arguments: { value: 'x' } }] }
          : { text: 'done', finishReason: 'stop' };
      },
      modes,
      tools: registry,
    });

    const first = await agent.send(session, 'go');
    await recordApproval(session, first.pendingApprovals[0]!.id, false, 'no');
    await agent.send(session, '');

    expect(effects.gated).toBe(0);
  });

  it('an ungated tool still runs exactly once, through the harness', async () => {
    const { effects, registry } = world();
    let turn = 0;
    const agent = new AgentRuntime({
      client: async () => (++turn === 1
        ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'o1', name: 'open', arguments: {} }] }
        : { text: 'done', finishReason: 'stop' }),
      modes,
      tools: registry,
    });

    const response = await agent.send(await aSession(), 'go');

    expect(effects.open).toBe(1);
    expect(response.toolCalls).toEqual(['open']);
    expect(response.text).toBe('done');
  });
});
