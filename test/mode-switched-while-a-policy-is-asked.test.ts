import { describe, expect, it } from 'vitest';
import type { HarnessTool, JsonObject, LlmRequest, Session, ToolAuthorizerOptions } from '../src/index.js';
import { AgentRuntime, authorizedTool, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, RunBudget, RunContext, ToolAuthorizer, ToolRegistry } from '../src/index.js';

/**
 * Something changes while a policy is asked about a call, right before that
 * call would run. Judged by what ran, by the stored starts and by what the
 * model reads. Offline.
 */
type Which = 'offer' | 'call';
type Guard = 'runtime' | 'app';

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

/** The model asks once for `first` and `pay`. `during` happens once, while the named policy is asked about `pay` after `first` ran. */
async function app({ asks, guard, which, during }: { asks: boolean; guard: Guard; which: Which; during: (r: { session: () => Session; context: RunContext; approval: string }) => Promise<unknown> }) {
  const memory = new MemorySessionStore(), durable = new Durable();
  const open = (): Session => new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const context = RunContext.root('root', new RunBudget(9));
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const asked: Which[] = [];
  let approval = '';
  const ask = async (now: Which, tool: string): Promise<boolean> => {
    if (tool !== 'pay' || !ran.includes('first')) return true;
    asked.push(now);
    if (now === which && asked.filter((one) => one === now).length === 1) await during({ session: open, context, approval });
    return true;
  };
  const options: ToolAuthorizerOptions = { enabled: true, offer: async (_session, tool) => await ask('offer', tool.name), call: async (_session, tool) => await ask('call', tool.name) };
  const authorizer = new ToolAuthorizer(options);
  const tool = (name: string): HarnessTool => ({ name, handle: () => { ran.push(name); return `${name} done`; } });
  const names = ['first', 'pay'];
  const mode = (tools: string[], requires_approval: string[]) => ({ system_prompt: 'S', tools, max_steps: 9, requires_approval });
  const runtime = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      return requests.length > 1 ? { text: 'done', finishReason: 'stop' }
        : { text: '', finishReason: 'tool_calls', toolCalls: names.map((name, at) => ({ id: `c${at + 1}`, name, arguments: {} })) };
    },
    tools: new ToolRegistry().register(tool('first')).registerFactory('pay', (session) => (guard === 'app' ? authorizedTool(tool('pay'), session, authorizer) : tool('pay'))),
    modes: new ModeRegistry({ default: 'start', modes: { start: mode(names, asks ? names : []), without: mode(['first'], []), asking: mode(names, names) } }),
    ...(guard === 'runtime' ? { authorizer } : {}),
  });
  const waiting = (await runtime.send(open(), 'go', undefined, asks ? undefined : context)).pendingApprovals;
  for (const { id } of waiting) await recordApproval(open(), id, true);
  approval = waiting[1]?.id ?? '';
  if (asks) await runtime.send(open(), '', undefined, context);
  const rows = async (): Promise<JsonObject[]> => (await open().thread().messages()).map(({ message }) => message);
  return {
    ran, asked,
    again: async () => { await runtime.send(open(), ''); },
    /** The ids of the approved calls whose start is stored. */
    starts: async (): Promise<unknown[]> => (await rows()).flatMap((row) => Object.values(row)).filter((value): value is JsonObject => typeof value === 'object' && value !== null && 'approval_id' in value && 'tool_name' in value && value.approval_id !== null).map((mark) => mark.tool_call_id),
    read: (): unknown => (requests.at(-1)!.messages as unknown as JsonObject[]).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).find((one) => one.tool_call_id === 'c2')?.result,
  };
}

const GONE = 'Not run: pay is not available to this run.';
const ASK = "Not run: pay now needs a person's approval. Call the tool again if it is still needed, and the person will be asked.";
const PLACES: [Which, Guard][] = [['offer', 'runtime'], ['call', 'runtime'], ['offer', 'app'], ['call', 'app']];

describe.each(PLACES)('while the %s policy is asked, for a guard of the %s', (which, guard) => {
  it.each([['an approved call', true], ['a call that needs nobody', false]])('%s, the mode is switched to one without the tool: it does not run, and the model reads that', async (_what, asks) => {
    const r = await app({ asks, guard, which, during: ({ session }) => session().usingMode('without') });
    expect({ ran: r.ran, starts: await r.starts(), read: r.read() }).toEqual({ ran: ['first'], starts: asks ? ['c1'] : [], read: GONE });
    // No policy is asked twice.
    expect(new Set(r.asked).size).toBe(r.asked.length);
  });

  it('a call that needs nobody, the mode is switched to one that asks a person: it does not run, and the model reads that', async () => {
    const r = await app({ asks: false, guard, which, during: ({ session }) => session().usingMode('asking') });
    expect({ ran: r.ran, read: r.read() }).toEqual({ ran: ['first'], read: ASK });
  });

  it('an approved call, the run is cancelled: it does not run, its approval stays, and a later run starts it once', async () => {
    const r = await app({ asks: true, guard, which, during: async ({ context }) => { context.ledger.cancel('enough'); } });
    expect({ ran: r.ran, starts: await r.starts() }).toEqual({ ran: ['first'], starts: ['c1'] });
    for (let time = 0; time < 2; time += 1) await r.again();
    expect({ ran: r.ran, starts: await r.starts(), read: r.read() }).toEqual({ ran: ['first', 'pay'], starts: ['c1', 'c2'], read: 'pay done' });
  });

  it('an approved call, a no is recorded: it does not run, and the model reads the reason', async () => {
    const r = await app({ asks: true, guard, which, during: async ({ session, approval }) => await recordApproval(session(), approval, false, 'Not today.') });
    expect({ ran: r.ran, starts: await r.starts(), read: r.read() }).toEqual({ ran: ['first'], starts: ['c1'], read: 'Not today.' });
  });

  it('control, an approved call, the mode is switched to another one that has the tool and asks: the yes stands, and it runs', async () => {
    const r = await app({ asks: true, guard, which, during: ({ session }) => session().usingMode('asking') });
    expect({ ran: r.ran, read: r.read() }).toEqual({ ran: ['first', 'pay'], read: 'pay done' });
  });
});
