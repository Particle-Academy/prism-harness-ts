import { describe, expect, it } from 'vitest';
import type { JsonObject, Session } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, RunBudget, RunContext, ToolRegistry } from '../src/index.js';

/**
 * A step holds two calls that need nobody. While the first runs, the application changes the mode of the run under its own
 * name: a person now has to approve `pay`. Judged by what ran, by what the model reads and by who is asked in the next turn.
 */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const mode = (requires_approval: string[]) => ({ system_prompt: 'S', tools: ['first', 'pay'], max_steps: 6, requires_approval });

async function turns(act: (session: Session, context: RunContext) => Promise<unknown> | void) {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const context = RunContext.root('root', new RunBudget(6));
  const modes = new ModeRegistry({ default: 'open', modes: { open: mode([]), guarded: mode(['pay']) } });
  const asks = (): boolean => modes.resolve('open').needsApproval('pay');
  /** Whether the mode asks about `pay`, before and after the change. */
  const changed = [asks()];
  const ran: string[] = [];
  let steps = 0;
  const runtime = new AgentRuntime({
    client: async (request) => {
      if ((request.messages.at(-1) as JsonObject).type !== 'user') return { text: 'done', finishReason: 'stop' };
      steps += 1;
      return { text: '', finishReason: 'tool_calls', toolCalls: ['first', 'pay'].map((name) => ({ id: `${name} ${steps}`, name, arguments: {} })) };
    },
    tools: new ToolRegistry()
      .register({ name: 'first', handle: async () => {
        ran.push('first');
        if (changed.length === 1) { modes.register('open', mode(['pay'])); changed.push(asks()); await act(session, context); }
        return 'first done';
      } })
      .register({ name: 'pay', handle: () => { ran.push('pay'); return 'pay done'; } }),
    modes,
  });
  await runtime.send(session, 'go', undefined, context);
  const step = {
    ran: [...ran],
    read: (await session.thread().messages()).flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : [])).filter((one) => one.tool_name === 'pay').map((one) => one.result),
  };
  const from = ran.length;
  const waits = (await runtime.send(session, 'next')).pendingApprovals.map(({ tool }) => tool);
  return { changed, step, next: { ran: ran.slice(from), waits } };
}

const BOTH = { ran: ['first', 'pay'], read: ['pay done'] };
const ASKED = { ran: ['first'], waits: ['pay'] };

describe('a mode changed under its own name while the first of two calls runs', () => {
  it('the second call runs without an approval, and the next run asks for one', async () => {
    expect(await turns(() => {})).toEqual({ changed: [false, true], step: BOTH, next: ASKED });
  });

  it('then the session is switched to another mode that asks: the second call does not run, and the model reads that', async () => {
    expect(await turns((session) => session.usingMode('guarded')))
      .toEqual({ changed: [false, true], step: { ran: ['first'], read: ["Not run: pay now needs a person's approval. Call the tool again if it is still needed, and the person will be asked."] }, next: ASKED });
  });

  it('then the session is switched to another mode and back: the second call runs as in the run\'s first mode, and the next run asks', async () => {
    expect(await turns(async (session) => { await session.usingMode('guarded'); await session.usingMode('open'); })).toEqual({ changed: [false, true], step: BOTH, next: ASKED });
  });

  it('then the run is cancelled: the second call does not run, and the next run asks', async () => {
    expect(await turns((_session, context) => { context.ledger.cancel('stop'); }))
      .toEqual({ changed: [false, true], step: { ran: ['first'], read: ['Not run: this run was stopped before this call was started. Call the tool again if it is still needed.'] }, next: ASKED });
  });
});
