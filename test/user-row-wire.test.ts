import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type JsonObject,
  type LlmResponse,
} from '../src/index.js';
import { requestView } from '../src/thread-rows.js';

// A user row is sent in one form, whichever path built the request: the
// request of a running turn, and the replay of the same rows on a later
// turn, send the same user row, with its additional content and attributes
// (empty when the turn had none), as the reference sends it.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const USER = { type: 'user', content: 'Paris and Rome?', additional_content: [], additional_attributes: [] };

let counter = 0;
function rig(steps: LlmResponse[]) {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  counter += 1;
  const session = harness.for({ type: 'User', id: 1 }).session(`user-row-${counter}`);
  const requests: JsonObject[][] = [];
  const queue = [...steps];
  const agent = new AgentRuntime({
    modes: new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'U.', tools: ['weather'], max_steps: 6 } } }),
    tools: new ToolRegistry().register({ name: 'weather', handle: (args: JsonObject) => `weather in ${String(args.city)}` }),
    client: async (request): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request.messages)) as JsonObject[]);
      return queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
    },
  });
  return { session, agent, requests };
}

describe('the user row a request sends', () => {
  it('the first request of a turn sends the prompt with empty additional content and attributes', async () => {
    const r = rig([]);
    await r.agent.send(r.session, 'Paris and Rome?');

    expect(r.requests[0]).toEqual([USER]);
  });

  it('the next request of the same run sends the user row as the replay of the same rows does', async () => {
    const r = rig([{ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'weather', arguments: { city: 'Paris' } }] }]);
    await r.agent.send(r.session, 'Paris and Rome?');
    await r.agent.send(r.session, 'Thanks.');

    const inRun = r.requests[1]!;
    const replay = r.requests[2]!;
    expect(inRun[0]).toEqual(USER);
    // The later turn replays the same rows: the in-run request is its prefix, byte for byte.
    expect(JSON.stringify(replay.slice(0, inRun.length))).toBe(JSON.stringify(inRun));
    expect(replay.at(-1)).toEqual({ type: 'user', content: 'Thanks.', additional_content: [], additional_attributes: [] });
  });

  it('a stored user row with no additional fields is sent with them; one that has them is sent as stored', () => {
    expect(requestView([{ type: 'user', content: 'Hi.' }])).toEqual([{ type: 'user', content: 'Hi.', additional_content: [], additional_attributes: [] }]);
    const stored = { type: 'user', content: 'Look.', additional_content: [{ type: 'image', url: 'https://example.test/a.png' }, { text: 'Look.' }], additional_attributes: {} };
    expect(requestView([stored])).toEqual([stored]);
  });
});
