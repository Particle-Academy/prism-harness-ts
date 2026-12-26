import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolAuthorizer,
  ToolRegistry,
  authorizedTool,
  recordApproval,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
} from '../src/index.js';

// Only a call refused before its tool started is told as one that did not run.
// Judged at what the tool did and at what the model reads. Offline.

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

/** `outer` does some work, then calls the authorized tool `inner`, or raises the refusal itself. */
function rig(refuse: 'outer' | 'inner' | 'itself', gated: boolean) {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('policy');
  const work: string[] = [];
  const requests: LlmRequest[] = [];
  const authorizer = new ToolAuthorizer({ enabled: true, call: (_session, asked) => asked.name !== refuse });
  const inner = authorizedTool({ name: 'inner', handle: () => 'INNER' }, session, authorizer);
  const agent = new AgentRuntime({
    authorizer,
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length === 1 ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c', name: 'outer', arguments: {} }] } : { text: 'done', finishReason: 'stop' };
    },
    tools: new ToolRegistry().register({ name: 'outer', handle: async () => {
      work.push('outer worked');
      if (refuse === 'itself') throw HarnessError.callNotAuthorized('outer');
      return await inner.handle({});
    } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['outer'], max_steps: 6, requires_approval: gated ? ['outer'] : [] } } }),
  });
  const go = async (): Promise<void> => {
    const { pendingApprovals } = await agent.send(session, 'go');
    if (!gated) return;
    await recordApproval(session, pendingApprovals[0]!.id, true);
    await agent.send(session, '');
  };
  const read = (): unknown[] => (requests.at(-1)!.messages as JsonObject[]).filter((row) => row.type === 'tool_result')
    .flatMap((row) => row.tool_results as JsonObject[]).map((entry) => entry.result);
  return { work, go, read };
}

const FAILED = (tool: string): string => `The tool failed: This call to [${tool}] was refused by the tool authorization policy.`;

for (const [path, gated] of [['an approved call', true], ['a call that needs nobody', false]] as const) {
  describe(`${path}, refused by the policy`, () => {
    it.each([['by a tool it calls', 'inner', 'inner'], ['by the tool itself', 'itself', 'outer']] as const)('%s, after some work: the run goes on, and the model is told that the tool failed', async (_what, refuse, named) => {
      const r = rig(refuse, gated);
      await r.go();
      expect(r.work).toEqual(['outer worked']);
      expect(r.read()).toEqual([FAILED(named)]);
    });
  });
}

describe('control: a call the policy refuses before its tool starts', () => {
  it('approved: the model is told that it did not run', async () => {
    const r = rig('outer', true);
    await r.go();
    expect(r.work).toEqual([]);
    expect(r.read()).toEqual(['Not run: this call to outer is not authorized.']);
  });

  it('needs nobody: the refusal ends the run', async () => {
    const r = rig('outer', false);
    await expect(r.go()).rejects.toMatchObject({ code: 'call_not_authorized' });
    expect(r.work).toEqual([]);
  });
});
