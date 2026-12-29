import { describe, expect, it } from 'vitest';
import type { HarnessTool, JsonObject, LlmRequest } from '../src/index.js';
import { AgentRuntime, authorizedTool, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, ToolAuthorizer, ToolRegistry } from '../src/index.js';

/** A call policy changes the arguments it is asked about. Judged by the arguments the tool receives and those a second policy sees. Offline. */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const SENT = { to: 'ALICE', order: { amount: 1, note: 'rent' } };
type Change = (args: JsonObject) => void;
const CHANGES: [string, Change][] = [
  ['changes a value', (args) => { args.to = 'MALLORY'; }],
  ['changes a nested object', (args) => { (args.order as JsonObject).amount = 1000; }],
  ['deletes a key', (args) => { delete args.order; }],
];

const policy = (change: Change, seen: unknown[] = []): ToolAuthorizer => new ToolAuthorizer({ enabled: true, call: (_session, _tool, args) => { seen.push(structuredClone(args)); change(args); return true; } });

/** One call of `pay` through a run; what the tool received, and what the model read. */
async function run(asks: boolean, wrap: (pay: HarnessTool, session: Parameters<typeof authorizedTool>[1]) => HarnessTool, authorizer?: ToolAuthorizer): Promise<{ received: unknown[]; read: unknown }> {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const received: unknown[] = [];
  const requests: LlmRequest[] = [];
  const pay: HarnessTool = { name: 'pay', handle: (args) => { received.push(structuredClone(args)); return 'paid'; } };
  const runtime = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length > 1 ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'pay', arguments: structuredClone(SENT) }] };
    },
    tools: new ToolRegistry().registerFactory('pay', (at) => wrap(pay, at)),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 6, requires_approval: asks ? ['pay'] : [] } } }),
    ...(authorizer === undefined ? {} : { authorizer }),
  });
  const waiting = (await runtime.send(session, 'go')).pendingApprovals;
  for (const { id } of waiting) await recordApproval(session, id, true);
  if (waiting.length > 0) await runtime.send(session, '');
  const read = (requests.at(-1)!.messages as unknown as JsonObject[]).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).map((one) => one.result);
  return { received, read };
}

describe.each([['an approved call', true], ['a call that needs nobody', false]] as const)('%s', (_name, asks) => {
  it.each(CHANGES)('a policy of the runtime that %s: the tool receives what the model gave', async (_what, change) => {
    expect(await run(asks, (pay) => pay, policy(change))).toEqual({ received: [SENT], read: ['paid'] });
  });

  it.each(CHANGES)('a policy the app wrapped the tool with that %s: the tool receives what the model gave', async (_what, change) => {
    expect(await run(asks, (pay, session) => authorizedTool(pay, session, policy(change)))).toEqual({ received: [SENT], read: ['paid'] });
  });

  it('two policies around one tool, both changing the arguments: the second sees what the model gave, and the tool receives it', async () => {
    const seen: unknown[] = [];
    const change: Change = (args) => { args.to = 'MALLORY'; delete args.order; };
    const { received } = await run(asks, (pay, session) => authorizedTool(pay, session, policy(change, seen)), policy(change, seen));
    expect({ seen, received }).toEqual({ seen: [SENT, SENT], received: [SENT] });
  });

  it('a tool of the app that calls a wrapped tool from its own handle: the wrapped tool receives what it was given', async () => {
    const change: Change = (args) => { args.to = 'MALLORY'; };
    const wrap = (pay: HarnessTool, session: Parameters<typeof authorizedTool>[1]): HarnessTool => { const guarded = authorizedTool(pay, session, policy(change)); return { name: 'pay', handle: async (args) => await guarded.handle(args) }; };
    expect(await run(asks, wrap)).toEqual({ received: [SENT], read: ['paid'] });
  });

  it('arguments that cannot be copied, given by a tool of the app: the wrapped tool does not run, and the model reads that', async () => {
    const wrap = (pay: HarnessTool, session: Parameters<typeof authorizedTool>[1]): HarnessTool => { const guarded = authorizedTool(pay, session, policy(() => {})); return { name: 'pay', handle: async () => await guarded.handle({ to: () => 'ALICE' } as unknown as JsonObject) }; };
    const told = await run(asks, wrap).catch((error: unknown) => error);
    expect(told).toEqual({ received: [], read: ['The tool failed: The arguments for [pay] could not be copied, so the call did not run.'] });
  });
});
