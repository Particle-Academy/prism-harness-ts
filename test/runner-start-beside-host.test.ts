import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolRegistry,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type Session,
} from '../src/index.js';

// A subagent start never runs beside another turn on the child's session: a
// host's message on the child that is still running (its run lease renewed,
// however long ago its turn began) refuses a delegation to that child, and
// the child's model is never called for it. Offline; the clock is a variable.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const lastUser = (request: LlmRequest): string => String(request.messages.filter((row) => row.type === 'user').at(-1)?.content ?? '');

function rig(tickEvery: number) {
  const clock = { now: 1_800_000_000 };
  // The wall clock moves with the runtime's: a step hold is stamped from it.
  const wall = Date.now.bind(Date);
  let moved = 0;
  vi.spyOn(Date, 'now').mockImplementation(() => wall() + moved * 1000);
  const ephemeral = new MemorySessionStore();
  const durable = new DurableMemory();
  const modes = new ModeRegistry({
    default: 'chat',
    modes: {
      chat: { system_prompt: 'Parent.', tools: ['research'], max_steps: 50, subagents: { research: { mode: 'research', max_steps: 40 } } } as ModeConfig,
      research: { system_prompt: 'Child.', tools: ['tick'], max_steps: 8 } as ModeConfig,
    },
  });
  const tools = new ToolRegistry();
  const seen = { hostInTool: false, runnerCalls: 0, runnerBesideHost: 0, runIdsDuringRunner: [] as string[] };
  const during: { onTick: ((tick: number) => Promise<void>) | null } = { onTick: null };
  let ticks = 0;
  let delegations = 0;
  const runtime = new AgentRuntime({
    clock: () => clock.now,
    config: { lock_ttl: 300, lock_wait: 0 },
    modes,
    tools,
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      if (request.systemPrompt.startsWith('Parent.')) {
        const lastUserAt = request.messages.map((row) => row.type).lastIndexOf('user');
        if (request.messages.slice(lastUserAt).some((row) => row.type === 'tool_result')) return { text: 'Parent done.', finishReason: 'stop' };
        delegations += 1;
        return { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `d${delegations}`, name: 'research', arguments: { task: 'dig' } }] };
      }
      if (lastUser(request) === 'HOST') {
        const done = (JSON.stringify(request.messages).match(/"tool_name":"tick"/g) ?? []).length;
        return done < 3
          ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `t${done + 1}`, name: 'tick', arguments: {} }] }
          : { text: 'Host done.', finishReason: 'stop' };
      }
      // A delegation's own child turn.
      seen.runnerCalls += 1;
      if (seen.hostInTool) {
        seen.runnerBesideHost += 1;
        seen.runIdsDuringRunner.push(String((await child().run())?.id));
      }
      return { text: 'Child done.', finishReason: 'stop' };
    },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const harness = new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const parent = (): Session => harness.for({ type: 'User', id: 1 }).session('chat');
  const child = (): Session => harness.for({ type: 'User', id: 1 }).session('chat::sub::research');
  tools.register(new SubagentRunner(harness, runtime).tool(modes.resolve('chat').subagents.research!, parent(), RunContext.root('host', new RunBudget(100)), 'host_run'));
  tools.register({ name: 'tick', handle: async () => {
    ticks += 1;
    clock.now += tickEvery;
    moved += tickEvery;
    seen.hostInTool = true;
    try { await during.onTick?.(ticks); } finally { seen.hostInTool = false; }
    return 'ticked';
  } });
  return { clock, runtime, parent, child, seen, during };
}

describe('a subagent start is refused while another turn on the child is live', () => {
  for (const [label, every] of [['soon after the host turn began', 1], ['after the step hold lapsed (the lease kept renewing)', 200]] as const) {
    it(`a host message on the child is in its tool ${label}: a delegation to that child is refused and never calls the child model`, async () => {
      const r = rig(every);
      // Once, so the child session exists and has its mode.
      expect((await r.runtime.send(r.parent(), 'first')).text).toBe('Parent done.');
      expect(r.seen.runnerCalls).toBe(1);

      let second = '';
      r.during.onTick = async (tick) => {
        if (tick !== 2) return;
        second = await r.runtime.send(r.parent(), 'again').then((response) => response.text, (error: { code?: string }) => error.code ?? 'threw');
      };
      const host = await r.runtime.send(r.child(), 'HOST');
      const results = (await r.parent().thread().messages()).map((entry) => entry.message).filter((row) => row.type === 'tool_result')
        .flatMap((row) => (row.tool_results as { result: string }[]).map((entry) => entry.result));

      expect(host.text).toBe('Host done.');
      expect(second).toBe('Parent done.');
      // The child's model was never called for the delegation while the host's turn ran.
      expect(r.seen.runnerBesideHost).toBe(0);
      expect(r.seen.runIdsDuringRunner).toEqual([]);
      expect(r.seen.runnerCalls).toBe(1);
      // The delegation came back as a refusal, never as the child's answer.
      expect(results).toHaveLength(2);
      expect(results[0]).toBe('Child done.');
      expect(results[1]).toMatch(/^The \[research\] subagent did not run/);
      expect((await r.child().run())?.id).toBe(host.runId);
    });
  }
});
