import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type LlmToolCall,
} from '../src/index.js';

// A step the harness accepts is one a client built on prism-ts pairs the same
// way: every tool output it sends goes under the call_id of the function_call
// for the call whose result it is. The harness's request is mapped through
// prism-ts's own Responses message map, and only the wire items are read.
//
// It needs a built prism-ts (dist) that has the stored-content checks:
// PRISM_TS_DIST names its directory. Without it the comparison is skipped and
// says so; nothing is installed or fetched.

const DIST = process.env.PRISM_TS_DIST ?? '';
const available = DIST !== '' && existsSync(join(DIST, 'index.js')) && existsSync(join(DIST, 'providers', 'openai', 'maps', 'message-map.js'));

type CoreMessage = unknown;
type Core = { messageFromObject: (row: JsonObject) => CoreMessage; mapMessages: (messages: CoreMessage[]) => JsonObject[] };

async function core(): Promise<Core> {
  const { messageFromObject } = await import(pathToFileURL(join(DIST, 'index.js')).href) as { messageFromObject: Core['messageFromObject'] };
  const { mapMessages } = await import(pathToFileURL(join(DIST, 'providers', 'openai', 'maps', 'message-map.js')).href) as { mapMessages: Core['mapMessages'] };
  return { messageFromObject, mapMessages };
}

/** Send one tool step through the harness; return its verdict and, when accepted, the rows of the request after it. */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

async function harnessVerdict(response: LlmResponse): Promise<{ accepted: boolean; rows: JsonObject[] }> {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  const session = harness.for({ type: 'User', id: 1 }).session('pairing');
  const requests: LlmRequest[] = [];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S.', tools: ['free'], max_steps: 4 } } }),
    tools: new ToolRegistry().register({ name: 'free', handle: (args: JsonObject) => `out:${String(args.n)}` }),
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length === 1 ? response : { text: 'done', finishReason: 'stop' };
    },
  });
  const accepted = await agent.send(session, 'go').then(() => true, () => false);
  return { accepted, rows: accepted ? (requests[1]!.messages as JsonObject[]).filter((row) => row.type !== 'system') : [] };
}

/** For every tool output on the wire, whether it is under the call_id of the function_call of the call it answers. */
function pairing(items: JsonObject[]): { output: string; call: string | null }[] {
  const calls = items.filter((item) => item.type === 'function_call');
  return items.filter((item) => item.type === 'function_call_output').map((output) => {
    const owner = calls.filter((call) => call.call_id === output.call_id);
    return { output: String(output.output), call: owner.length === 1 ? `out:${String((JSON.parse(String(owner[0]!.arguments)) as JsonObject).n)}` : null };
  });
}

const call = (id: string, n: number, resultId?: string): LlmToolCall => ({ id, name: 'free', arguments: { n }, ...(resultId === undefined ? {} : { resultId }) });
const item = (id: string, n: number, callId: string): JsonObject => ({ type: 'function_call', id, call_id: callId, name: 'free', arguments: `{"n":${n}}` });

const shapes: [string, LlmToolCall[], JsonObject[]][] = [
  ['result ids, each item under its call\'s result id', [call('fc_1', 1, 'call_1'), call('fc_2', 2, 'call_2')], [item('fc_1', 1, 'call_1'), item('fc_2', 2, 'call_2')]],
  ['no result ids, each item under its call\'s id', [call('a', 1), call('b', 2)], [item('a', 1, 'a'), item('b', 2, 'b')]],
  ['no result ids, one item held and one call rebuilt', [call('a', 1), call('b', 2)], [item('a', 1, 'a')]],
  ['no result ids, the items swap call ids', [call('a', 1), call('b', 2)], [item('a', 1, 'b'), item('b', 2, 'a')]],
  ['no result id, an item under a call id that is no call\'s', [call('a', 1), call('b', 2)], [item('a', 1, 'x')]],
  ['result ids, the items swap call ids', [call('fc_1', 1, 'call_1'), call('fc_2', 2, 'call_2')], [item('fc_1', 1, 'call_2'), item('fc_2', 2, 'call_1')]],
  ['a result id, its item under the call\'s id', [call('fc_1', 1, 'call_1')], [item('fc_1', 1, 'fc_1')]],
  ['no result id, an item with no call_id', [call('a', 1)], [{ type: 'function_call', id: 'a', name: 'free', arguments: '{"n":1}' }]],
];

describe.skipIf(!available)('a step the harness accepts is paired by prism-ts as the harness pairs it', () => {
  for (const [name, toolCalls, items] of shapes) {
    it(`${name}: refused, or every output goes under its own call's call_id`, async () => {
      const verdict = await harnessVerdict({ text: '', finishReason: 'tool_calls', toolCalls, additionalContent: { output_items: items } });
      if (!verdict.accepted) return;
      const { messageFromObject, mapMessages } = await core();
      const wire = mapMessages(verdict.rows.map((row) => messageFromObject(row)));
      const paired = pairing(wire);
      expect(paired).toHaveLength(toolCalls.length);
      for (const { output, call: owner } of paired) expect(owner).toBe(output);
    });
  }
});

if (!available) {
  describe('without a built prism-ts', () => {
    it.skip('skipped: needs prism-ts >= 0.13.1 pinned as a dev dependency (PRISM_TS_DIST unset)', () => undefined);
  });
}
