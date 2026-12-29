import { describe, expect, it } from 'vitest';
import type { JsonObject, LlmRequest, Session, ToolAuthorizerOptions } from '../src/index.js';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, recordApproval, RunBudget, RunContext, SubagentRunner, ToolAuthorizer, ToolRegistry } from '../src/index.js';

/**
 * Two processes share the durable store, each has a short-lived store of its own, and one switches the mode. The entry
 * points and moments that mode-in-several-processes.test.ts leaves out. Judged by what ran, by who waits, by what the model
 * reads and by what is stored. Offline.
 */
class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const GONE = 'Not run: pay is not available to this run.';
const ASK = "Not run: pay now needs a person's approval. Call the tool again if it is still needed, and the person will be asked.";

/** Told `go`, the model asks once for `first` and `pay`. The default mode is `open`, which asks nobody. */
function world(agent: string | null = null, policy?: ToolAuthorizerOptions['call']) {
  const durable = new Durable();
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const during: { act: (() => Promise<unknown>) | null } = { act: null };
  const names = ['first', 'pay'];
  const mode = (tools: string[], requires_approval: string[]) => ({ system_prompt: 'S', tools, max_steps: 9, requires_approval });
  const parent = { system_prompt: 'P', tools: ['helper'], max_steps: 9, subagents: { helper: { mode: 'open', max_steps: 9 }, careful: { mode: 'asking', max_steps: 9 } } };
  const modes = { open: mode(names, []), asking: mode(names, names), without: mode(['first'], []), parent };
  const registry = new ModeRegistry({ default: 'open', modes, agents: { bot: { owner: 'app.bot', default: 'open', modes } } });
  const tools = new ToolRegistry();
  // A named agent has tools of its own: it does not see those of the others.
  for (const toolset of [tools, tools.forAgent('bot')]) for (const name of names) toolset.register({ name, handle: async () => { ran.push(name); const act = during.act; during.act = null; await act?.(); return `${name} done`; } }, 'app.bot');
  const runtime = new AgentRuntime({
    client: async (request) => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      if ((request.messages.at(-1) as JsonObject).content !== 'go') return { text: 'done', finishReason: 'stop' };
      return { text: '', finishReason: 'tool_calls', toolCalls: names.map((name, at) => ({ id: `c${at + 1}`, name, arguments: {} })) };
    },
    tools, modes: registry,
    ...(policy === undefined ? {} : { authorizer: new ToolAuthorizer({ enabled: true, call: policy }) }),
  });
  const process = (memory = new MemorySessionStore()) => {
    const harness = new PrismHarness({ drivers: { m: () => memory, d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } });
    const open = (scope = 'chat'): Session => harness.forAgent(agent).for({ type: 'User', id: 1 }).session(scope);
    return {
      memory, harness, open,
      turn: async (prompt = 'go') => (await runtime.send(open(), prompt)).pendingApprovals.map((one) => one.id),
    };
  };
  return {
    durable, ran, during, registry, runtime, tools, process,
    read: (): unknown => (requests.at(-1)!.messages as unknown as JsonObject[]).flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : [])).find((one) => one.tool_call_id === 'c2')?.result,
  };
}

describe('streamDecision(), after another process switched the mode', () => {
  it.each([
    ['to one without the tool: the approved call does not run, and the model reads that', 'without', { ran: ['first'], read: GONE }],
    ['control, to another one that has the tool and asks: the yes stands, and the call runs', 'asking', { ran: ['first', 'pay'], read: 'pay done' }],
  ])('%s', async (_what, to, wanted) => {
    const w = world(), one = w.process();
    await one.open().usingMode('asking');
    const ids = await one.turn();
    await w.process().open().usingMode(to);
    for await (const _step of w.runtime.streamDecision(one.open(), ids.map((approvalId) => ({ approvalId, approved: true })))) { /* read to the end */ }
    expect({ asked: ids.length, ran: w.ran, read: w.read() }).toEqual({ asked: 2, ...wanted });
  });
});

it('a subagent: another process switches its session to a mode that asks while it runs, and its next call does not run', async () => {
  const w = world(), one = w.process(), two = w.process();
  await one.open().usingMode('parent');
  const helper = w.registry.resolve('parent').subagents.helper!;
  w.during.act = async () => await two.open(helper.scopeUnder('chat')).usingMode('asking');
  await new SubagentRunner(one.harness, w.runtime).tool(helper, one.open(), RunContext.root('root', new RunBudget(30)), 'root').handle({ task: 'go' });
  expect({ ran: w.ran, read: w.read() }).toEqual({ ran: ['first'], read: ASK });
});

describe.each([['only the durable store', false], ['both stores', true]])('a subagent while another process switches its session, sharing %s', (_what, both) => {
  const CHILD = '::sub::';

  function started(name: 'helper' | 'careful') {
    const w = world(), one = w.process(), two = w.process(both ? one.memory : undefined);
    const subagent = w.registry.resolve('parent').subagents[name]!;
    const scope = subagent.scopeUnder('chat');
    const before: { act: (() => Promise<unknown>) | null } = { act: null };
    // Asked for its tools after the start has put the mode down and before the task is stored.
    w.tools.registerProvider(async (session) => {
      const act = session.scope.includes(CHILD) ? before.act : null;
      if (act !== null) { before.act = null; await act(); }
      return [];
    }, 'app', 'app_probe');
    return {
      w, one, two, scope, before,
      start: async (task: string) => {
        await one.open().usingMode('parent');
        return await new SubagentRunner(one.harness, w.runtime).tool(subagent, one.open(), RunContext.root('root', new RunBudget(30)), 'root').handle({ task });
      },
    };
  }

  describe.each<[string, string | null]>([['no mode', null], ['the mode it is switched to', 'without'], ['another mode', 'asking']])('and it had %s before', (_had, had) => {
    it.each([['before its task is stored', true], ['while its first call runs', false]])('to a mode without the tool, %s: that call does not run', async (_when, early) => {
      const { w, two, one, scope, before, start } = started('helper');
      if (had !== null) await one.open(scope).usingMode(had);
      (early ? before : w.during).act = async () => await two.open(scope).usingMode('without');
      await start('go').catch(() => undefined);
      expect({ early: before.act, during: w.during.act }).toEqual({ early: null, during: null });
      expect(w.ran.filter((name) => name === 'pay')).toEqual([]);
      if (!early) expect({ ran: w.ran, read: w.read() }).toEqual({ ran: ['first'], read: GONE });
      expect([await one.open(scope).mode(), await w.process().open(scope).mode()]).toEqual(['without', 'without']);
    });

    it('control: nobody switches it: both calls run, and every process reads the mode of the start', async () => {
      const { w, one, scope, start } = started('helper');
      if (had !== null) await one.open(scope).usingMode(had);
      await start('go');
      expect(w.ran).toEqual(['first', 'pay']);
      expect([await one.open(scope).mode(), await w.process().open(scope).mode()]).toEqual(['open', 'open']);
    });

    it.each([['and it is switched meanwhile: that mode stays', true], ['and nobody switches it: it has the mode it had', false]])('its start fails before the task is stored, %s', async (_what, switched) => {
      const { w, one, two, scope, before, start } = started('helper');
      if (had !== null) await one.open(scope).usingMode(had);
      before.act = async () => {
        if (switched) await two.open(scope).usingMode('asking');
        throw new Error('The tools are away.');
      };
      await start('go').catch(() => undefined);
      expect({ act: before.act, ran: w.ran }).toEqual({ act: null, ran: [] });
      const wanted = switched ? 'asking' : had;
      expect([await one.open(scope).mode(), await w.process().open(scope).mode()]).toEqual([wanted, wanted]);
    });
  });

  it('to a mode that asks, before its task is stored: nothing runs', async () => {
    const { w, two, scope, before, start } = started('helper');
    before.act = async () => await two.open(scope).usingMode('asking');
    await start('go').catch(() => undefined);
    expect({ act: before.act, ran: w.ran }).toEqual({ act: null, ran: [] });
  });

  it.each([['to a mode without the tool: the second does not run', true, ['first'], GONE], ['control, nobody switches it: both run', false, ['first', 'pay'], 'pay done']] as const)('called again with two approved calls, while the first runs, %s', async (_what, switched, ran, read) => {
    const { w, one, two, scope, start } = started('careful');
    await start('go');
    const child = one.open(scope);
    const asked = (await child.thread().messages()).flatMap(({ message }) => (message.type === 'assistant' ? (message.tool_approval_requests as JsonObject[] | undefined) ?? [] : []));
    expect({ asked: asked.length, ran: w.ran, mode: await w.process().open(scope).mode() }).toEqual({ asked: 2, ran: [], mode: 'asking' });
    for (const request of asked) await recordApproval(child, request.approval_id as string, true);
    if (switched) w.during.act = async () => await two.open(scope).usingMode('without');
    await start('more');
    expect({ ran: w.ran, read: w.read() }).toEqual({ ran, read });
  });
});

it('a named agent: another process switched the mode, and the next turn asks for both calls', async () => {
  const w = world('bot'), one = w.process();
  await one.open().usingMode('open');
  await one.turn('hello');
  await w.process().open().usingMode('asking');
  expect({ waits: (await one.turn()).length, ran: w.ran }).toEqual({ waits: 2, ran: [] });
});

it('another process switches to a mode without the tool while the policy is asked, right before the start of an approved call is stored: no start is stored, and the call does not run', async () => {
  const at: { act: () => Promise<unknown> } = { act: async () => undefined };
  const w: ReturnType<typeof world> = world(null, async (_session, tool) => { if (tool.name === 'pay' && w.ran.includes('first')) await at.act(); return true; });
  const one = w.process(), two = w.process();
  await one.open().usingMode('asking');
  for (const id of await one.turn()) await recordApproval(one.open(), id, true);
  at.act = async () => await two.open().usingMode('without');
  await one.turn('');
  const values = (await one.open().thread().messages()).flatMap(({ message }) => Object.values(message));
  const starts = values.filter((value): value is JsonObject => typeof value === 'object' && value !== null && 'approval_id' in value && 'tool_name' in value).map((start) => start.tool_call_id);
  expect({ ran: w.ran, starts, read: w.read() }).toEqual({ ran: ['first'], starts: ['c1'], read: GONE });
});

/** What 0.11.3 leaves in a short-lived store that survives the update: the mode alone, without `mode_kept`. */
describe('a mode stored by 0.11.3 in a short-lived store of its own, and a newer switch in another process', () => {
  async function updated() {
    const w = world(), one = w.process();
    await one.memory.put(`${one.open().key()}:ephemeral`, { mode: 'open' });
    await w.process().open().usingMode('asking');
    return { w, one };
  }

  it('documented limit: until the mode is set again, the older one counts in that process and replaces the newer one', async () => {
    const { w, one } = await updated();
    const waits = (await one.turn()).length;
    expect({ waits, ran: w.ran, entry: await w.durable.get(`${one.open().key()}:mode`) }).toEqual({ waits: 0, ran: ['first', 'pay'], entry: { mode: 'open' } });
  });

  it('the mode is set again in that process, as the upgrade note asks: it counts, and both calls wait', async () => {
    const { w, one } = await updated();
    await one.open().usingMode('asking');
    expect({ waits: (await one.turn()).length, ran: w.ran }).toEqual({ waits: 2, ran: [] });
  });
});
