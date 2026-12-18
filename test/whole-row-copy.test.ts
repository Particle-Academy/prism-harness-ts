import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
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
  type Session,
} from '../src/index.js';
import { ARGUMENTS_AS_SENT } from '../src/thread-rows.js';
import { parkAsRuntime } from './support/run-own-rows.js';

// A host assistant row whose every call is an exact copy of an earlier call
// is no row at all, text included, when it also re-carries an earlier row's
// approval ids or provider item ids: it is a copy of that whole row (the
// reference's ProviderItems::withoutCopiedCalls(), $copiesState). It neither
// ends the parked step nor is sent. Text is read as PHP's trim() reads it.
// Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class DurableMemory extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

function rig(): { session: Session; agent: AgentRuntime; ran: number[]; sent: LlmRequest[]; queue: LlmResponse[] } {
  const ran: number[] = [];
  const sent: LlmRequest[] = [];
  const queue: LlmResponse[] = [];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'guarded', modes: { guarded: { system_prompt: 'Careful.', tools: ['echo'], max_steps: 2, requires_approval: ['echo'] } } }),
    tools: new ToolRegistry().register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return `ran:${String(args.n)}`; } }),
    client: async (request: LlmRequest): Promise<LlmResponse> => { sent.push(request); return queue.shift() ?? { text: 'done', finishReason: 'stop' }; },
  });
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), durable: () => new DurableMemory() },
    stores: { ephemeral: 'memory', durable: 'durable' },
    runtime: agent,
  });
  return { session: harness.for({ type: 'User', id: 1 }).session('whole-copy'), agent, ran, sent, queue };
}

const call: JsonObject = { id: 'c1', name: 'echo', arguments: { n: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null };
const request: JsonObject = { approval_id: 'apr_s', tool_call_id: 'c1', arguments_format: ARGUMENTS_AS_SENT };
const parked: JsonObject = {
  type: 'assistant', content: '', tool_calls: [call], tool_approval_requests: [request], harness_tool_names: ['echo'],
  additional_content: { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'c1' }] },
};

const WHOLE: [string, () => JsonObject][] = [
  ['re-carries the approval id, with text', () => ({ type: 'assistant', content: 'Sure, running it.', tool_calls: [{ ...call }], tool_approval_requests: [{ ...request }], additional_content: {}, harness_tool_names: ['echo'] })],
  ['re-carries the approval id under another call id, with text', () => ({ type: 'assistant', content: 'Sure, running it.', tool_calls: [{ ...call }], tool_approval_requests: [{ ...request, tool_call_id: 'zz' }], additional_content: {}, harness_tool_names: ['echo'] })],
  ['re-carries a provider item id, with text', () => ({ type: 'assistant', content: 'Sure, running it.', tool_calls: [{ ...call }], tool_approval_requests: [], additional_content: { output_items: [{ type: 'message', id: 'fc_1' }] }, harness_tool_names: ['echo'] })],
  ['re-carries a function call id as a call_id, with text', () => ({ type: 'assistant', content: 'Sure, running it.', tool_calls: [{ ...call }], tool_approval_requests: [], additional_content: { output_items: [{ type: 'function_call', id: 'fc_9', call_id: 'c1' }] }, harness_tool_names: ['echo'] })],
  ['carries no state, with only whitespace text', () => ({ type: 'assistant', content: ' \t\n', tool_calls: [{ ...call }], tool_approval_requests: [], additional_content: {}, harness_tool_names: ['echo'] })],
];

describe('a host copy of a whole parked row', () => {
  for (const [label, copy] of WHOLE) {
    it(`${label}: is no row; the parked step stays the one decided, its call runs once, and the copy is not sent`, async () => {
      const r = rig();
      await parkAsRuntime(r.session, [{ type: 'user', content: 'go' }, parked], ['echo'], 'run_x');
      await r.session.thread().record([copy()]);
      await recordApproval(r.session, 'apr_s', true);
      await r.agent.send(r.session, '');
      await r.agent.send(r.session, 'next');

      expect(r.ran).toEqual([1]);
      // The next turn's request replays the thread: the copy is not in it.
      expect(r.sent.length).toBeGreaterThan(0);
      const texts = r.sent.flatMap((request) => request.messages).map((message) => JSON.stringify(message));
      expect(texts.some((text) => text.includes('Sure, running it.') || text.includes('fc_9'))).toBe(false);
      expect(r.sent.flatMap((request) => request.messages).filter((message) => message.type === 'assistant' && typeof message.content === 'string' && message.content !== '' && message.content.trim() === '')).toEqual([]);
    });
  }

  it('control: text and no re-carried state is a text row that replaces the step', async () => {
    const r = rig();
    await parkAsRuntime(r.session, [{ type: 'user', content: 'go' }, parked], ['echo'], 'run_x');
    await r.session.thread().record([{ type: 'assistant', content: 'Sure, running it.', tool_calls: [{ ...call }], tool_approval_requests: [], additional_content: {}, harness_tool_names: ['echo'] }]);
    await expect(recordApproval(r.session, 'apr_s', true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await r.agent.send(r.session, '').catch(() => undefined);

    expect(r.ran).toEqual([]);
  });
});

describe('a host row with text that copies a call but asks its OWN new approval', () => {
  it('is a text row: the parked step reads replaced, nothing runs, and its text is sent', async () => {
    const r = rig();
    await parkAsRuntime(r.session, [{ type: 'user', content: 'go' }, parked], ['echo'], 'run_x');
    await r.session.thread().record([{ type: 'assistant', content: 'Mine.', tool_calls: [{ ...call }], tool_approval_requests: [{ ...request, approval_id: 'apr_new' }], additional_content: {}, harness_tool_names: ['echo'] }]);
    await expect(recordApproval(r.session, 'apr_s', true)).rejects.toMatchObject({ code: 'approval_not_pending' });
    await r.agent.send(r.session, '').catch(() => undefined);
    await r.agent.send(r.session, 'next');

    expect(r.ran).toEqual([]);
    expect(r.sent.flatMap((sent) => sent.messages).some((message) => message.type === 'assistant' && message.content === 'Mine.')).toBe(true);
  });
});

/** The runtime's own step for a model tool call, answered: its call and request. */
async function answeredStep(r: ReturnType<typeof rig>, n: number, prompt: string): Promise<{ step: JsonObject; request: JsonObject }> {
  r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: `c${n}`, name: 'echo', arguments: { n } }] });
  await r.agent.send(r.session, prompt);
  const step = (await r.session.thread().messages()).map((entry) => entry.message)
    .filter((row) => row.type === 'assistant' && Array.isArray(row.tool_approval_requests) && row.tool_approval_requests.length > 0).at(-1)!;
  return { step, request: (step.tool_approval_requests as JsonObject[])[0]! };
}

describe('a no-row host copy earlier in the session', () => {
  const COPIES: [string, string, boolean][] = [
    ['a whole copy with text that re-carries the approval', 'Hidden.', true],
    ['a copy with whitespace text', ' ', false],
    ['a copy with no text', '', false],
    ['control: no copy row', '', false],
  ];
  for (const [label, text, keepRequest] of COPIES) {
    it(`${label}: a later step's approval still runs its call`, async () => {
      const r = rig();
      const first = await answeredStep(r, 1, 'go');
      await recordApproval(r.session, String(first.request.approval_id), true);
      await r.agent.send(r.session, '');
      expect(r.ran).toEqual([1]);
      if (!label.startsWith('control')) {
        await r.session.thread().record([{
          type: 'assistant', content: text, tool_calls: [{ ...(first.step.tool_calls as JsonObject[])[0]! }], additional_content: {},
          tool_approval_requests: keepRequest ? [{ ...first.request }] : [],
        }]);
      }
      const second = await answeredStep(r, 2, 'again');
      await recordApproval(r.session, String(second.request.approval_id), true);
      await r.agent.send(r.session, '');

      expect(r.ran).toEqual([1, 2]);
    });
  }
});
