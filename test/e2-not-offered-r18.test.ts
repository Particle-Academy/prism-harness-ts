import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolAuthorizer,
  ToolRegistry,
  recordApproval,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';
import { pendingApprovalIds } from '../src/thread-rows.js';
import { PROVIDERS, body, unanswered } from './support/sent-requests.js';

// G-472 E2 (sixth edition; the reference's CarryHostStepWithoutOfferTest): a
// paused step's open call whose tool the mode LISTS but no source supplies to
// the session (or the authorizer does not allow) is NOT OFFERED. At the
// resume's reading it gets the stored result "Tool call was not run because
// its tool is not offered" as its ONE outcome, whatever is decided, and it
// never runs: a tool registered under that name later does not run it.
// Offline; every store is in memory.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const NOT_OFFERED = 'Tool call was not run because its tool is not offered';
const REPLACED = 'Tool call was not run because a later step replaced it';

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

function rig(refuse: string[] = []) {
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const queue: LlmResponse[] = [];
  const tools = new ToolRegistry().register({ name: 'echo', handle: async (args: JsonObject) => { ran.push(`echo:${String(args.n)}`); return 'ok'; } });
  if (refuse.length > 0) tools.register({ name: 'phantom', handle: async () => { ran.push('phantom'); return 'boo'; } });
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'work', modes: { work: { system_prompt: 'Work.', tools: ['echo', 'phantom'], max_steps: 6, requires_approval: ['echo', 'phantom'] } } }),
    tools,
    ...(refuse.length > 0 ? { authorizer: new ToolAuthorizer({ enabled: true, offer: (_session: unknown, tool: { name: string }) => !refuse.includes(tool.name) }) } : {}),
    client: async (request) => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return queue.shift() ?? { text: 'Done.', finishReason: 'stop' }; },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const durable = new Store('durable');
  const ephemeral = new Store('volatile');
  const harness = new PrismHarness({ drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('chat') as unknown as Session;
  return { ran, requests, queue, tools, session, runtime };
}

async function outcomes(session: Session, id: string): Promise<string[]> {
  return (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : []))
    .filter((entry) => entry.tool_call_id === id).map((entry) => String(entry.result));
}

describe('E2: a paused call whose tool is listed but not offered', () => {
  for (const source of ['not registered', 'refused by the authorizer'] as const) {
    for (const resume of ['an approval', 'a host row approval', 'an empty resume'] as const) {
      it(`${source}, then ${resume}: the resume is refused with nothing written, a new message replaces the step, and it never runs`, async () => {
        const r = rig(source === 'not registered' ? [] : ['phantom']);
        await r.session().thread().record([{ type: 'user', content: 'Weather?' },
          { type: 'assistant', content: '', additional_content: {}, tool_calls: [{ id: 'h1', name: 'phantom', arguments: { city: 'Paris' } }],
            tool_approval_requests: [{ approval_id: 'apr_h', tool_call_id: 'h1', arguments_format: 1 }] }]);
        if (resume === 'an approval') await expect(recordApproval(r.session(), 'apr_h', true)).rejects.toMatchObject({ code: 'offer_probe_required' });
        if (resume === 'a host row approval') await r.session().thread().record([{ type: 'tool_result', tool_results: [], tool_approval_responses: [{ approval_id: 'apr_h', approved: true, reason: null }] }]);
        // The step's own record names the call as not supplied: it can only be denied.
        const before = JSON.stringify(await r.session().thread().messages());
        await expect(r.runtime.send(r.session(), '')).rejects.toMatchObject({ code: 'offer_probe_required' });
        expect(JSON.stringify(await r.session().thread().messages())).toBe(before);
        // Registered under that name later: still never run.
        if (source === 'not registered') r.tools.register({ name: 'phantom', handle: async () => { r.ran.push('phantom'); return 'boo'; } });
        await r.runtime.send(r.session(), 'Next question.');

        expect(await outcomes(r.session(), 'h1')).toEqual([REPLACED]);
        expect(pendingApprovalIds(await r.session().thread().readerRows())).toEqual([]);
        expect(r.ran).toEqual([]);
        for (const request of r.requests) for (const provider of PROVIDERS) expect(unanswered(provider, body(provider, request.messages as JsonObject[])), provider).toEqual([]);
      });
    }

    it(`${source}, then a denial: its one outcome is "not offered", and it never runs`, async () => {
      const r = rig(source === 'not registered' ? [] : ['phantom']);
      await r.session().thread().record([{ type: 'user', content: 'Weather?' },
        { type: 'assistant', content: '', additional_content: {}, tool_calls: [{ id: 'h1', name: 'phantom', arguments: { city: 'Paris' } }],
          tool_approval_requests: [{ approval_id: 'apr_h', tool_call_id: 'h1', arguments_format: 1 }] }]);
      await recordApproval(r.session(), 'apr_h', false);
      if (source === 'not registered') r.tools.register({ name: 'phantom', handle: async () => { r.ran.push('phantom'); return 'boo'; } });
      await r.runtime.send(r.session(), '');

      expect(await outcomes(r.session(), 'h1')).toEqual([NOT_OFFERED]);
      expect(pendingApprovalIds(await r.session().thread().readerRows())).toEqual([]);
      expect(r.ran).toEqual([]);
      for (const request of r.requests) for (const provider of PROVIDERS) expect(unanswered(provider, body(provider, request.messages as JsonObject[])), provider).toEqual([]);
    });
  }
});
