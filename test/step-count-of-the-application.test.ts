import { describe, expect, it } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, RunBudget, RunContext, ToolRegistry } from '../src/index.js';

/** A tool of the application adds steps of its own to the run's ledger. Judged by the error it gets, the requests the client receives and how the run ends. */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

async function run(counted: unknown, caught: boolean): Promise<unknown> {
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('chat');
  const context = RunContext.root('root', new RunBudget(3));
  let requests = 0;
  let error: unknown = null;
  const work = (): string => {
    if (requests !== 1) return 'worked';
    try {
      context.ledger.recordSteps(counted as number);
    } catch (thrown) {
      error = (thrown as Error).name;
      if (!caught) throw thrown;
    }
    return 'worked';
  };
  const agent = new AgentRuntime({
    // Asks for the tool six times, twice the limit, then stops by itself.
    client: async () => {
      requests += 1;
      return requests > 6 ? { text: 'done', finishReason: 'stop' } : { text: '', finishReason: 'tool_calls', toolCalls: [{ id: `c${requests}`, name: 'work', arguments: {} }] };
    },
    tools: new ToolRegistry().register({ name: 'work', handle: work }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['work'], max_steps: 3 } } }),
  });
  const { finishReason, steps } = await agent.send(session, 'go', undefined, context);
  return { error, requests, finishReason, storable: Number.isFinite(steps) };
}

describe.each([['the tool does not catch the error', false], ['the tool catches the error', true]])('%s', (_when, caught) => {
  it.each<[string, unknown]>([['NaN', Number.NaN], ['nothing', undefined], ['a text', 'some'], ['a number as text', '1'], ['a negative number', -1], ['half a step', 0.5], ['infinite', Number.POSITIVE_INFINITY]])('a step count that is not a whole number of 0 or more is refused and ends the run: %s', async (_name, counted) => {
    expect(await run(counted, caught)).toEqual({ error: 'TypeError', requests: 1, finishReason: 'budget_exhausted', storable: true });
  });
});

it.each([[0, 3], [1, 2]])('control: %i is counted beside the steps of the run', async (counted, requests) => {
  expect(await run(counted, false)).toEqual({ error: null, requests, finishReason: 'budget_exhausted', storable: true });
});
