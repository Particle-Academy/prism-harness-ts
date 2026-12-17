import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type Durability,
  type JsonObject,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// G-472 (round 18, thr-0055), from the PHP review: a call whose arguments do
// not decode is recorded and viewed as "]" with arguments_malformed, and the
// model's RAW argument text is never persisted anywhere: not in the call, not
// in the provider-native items a runtime row keeps for replay (Responses
// output_items, Anthropic content_blocks), not in a result entry, not in a
// run event or run step. The oracle is the raw text itself: every byte any
// store was asked to keep, and every event and step, is scanned for it.
// Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const RAW = 'RAWSECRET{"city": "Par';

/** Keeps a copy of everything it was asked to store, so a test can scan it. */
class Recording extends MemorySessionStore {
  readonly kept: string[] = [];
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async put(key: string, payload: JsonObject, ttl?: number | null): Promise<void> {
    this.kept.push(`${key} ${JSON.stringify(payload)}`);
    return super.put(key, payload, ttl);
  }
}

function step(provider: 'openai_responses' | 'anthropic'): LlmResponse {
  return {
    text: '',
    finishReason: 'tool_calls',
    toolCalls: [{ id: 'm1', name: 'echo', arguments: RAW as unknown as JsonObject }],
    additionalContent: provider === 'openai_responses'
      ? { output_items: [{ type: 'reasoning', id: 'rs_1', summary: [] }, { type: 'function_call', id: 'fc_1', call_id: 'm1', name: 'echo', arguments: RAW }] }
      : { content_blocks: [{ type: 'tool_use', id: 'm1', name: 'echo', input: RAW }] },
  };
}

describe('a malformed call\'s raw argument text is never persisted (thr-0055)', () => {
  for (const provider of ['openai_responses', 'anthropic'] as const) {
    for (const gated of [false, true]) {
      it(`${provider}, ${gated ? 'gated' : 'ungated'}: no store, event or run step holds the raw text; the call is "]" with arguments_malformed`, async () => {
        const durable = new Recording('durable');
        const ephemeral = new Recording('volatile');
        const events: string[] = [];
        const queue: LlmResponse[] = [step(provider)];
        const ran: string[] = [];
        const runtime = new AgentRuntime({
          modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['echo'], max_steps: 4, requires_approval: gated ? ['echo'] : [] } } }),
          tools: new ToolRegistry().register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(JSON.stringify(args)); return 'ok'; } }),
          events: { emit: (event: unknown) => { events.push(JSON.stringify(event)); } } as never,
          client: async () => queue.shift() ?? { text: 'Done.', finishReason: 'stop' },
        } as ConstructorParameters<typeof AgentRuntime>[0]);
        const session = (): Session => new PrismHarness({ drivers: { e: () => ephemeral, d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
          .for({ type: 'User', id: 1 }).session('raw') as unknown as Session;

        const steps: string[] = [];
        const stream = runtime.streamSteps(session(), 'go');
        for (;;) {
          const next = await stream.next();
          if (next.done) {
            for (const pending of next.value.pendingApprovals) await recordApproval(session(), pending.id, true);
            if (next.value.pendingApprovals.length > 0) await runtime.send(session(), '');
            break;
          }
          steps.push(JSON.stringify(next.value));
        }
        await runtime.send(session(), 'next');

        expect(ran).toEqual([]);
        const call = (await session().thread().messages()).map(({ message }) => message)
          .find((row) => row.type === 'assistant' && Array.isArray(row.tool_calls) && row.tool_calls.length > 0)?.tool_calls as JsonObject[] | undefined;
        expect(call?.[0]).toMatchObject({ arguments: ']', arguments_malformed: true });
        for (const [where, kept] of [['durable store', durable.kept], ['ephemeral store', ephemeral.kept], ['events', events], ['run steps', steps]] as const) {
          expect(kept.filter((entry) => entry.includes('RAWSECRET')), where).toEqual([]);
        }
      });
    }
  }
});
