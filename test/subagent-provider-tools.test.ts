import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  SubagentRunner,
  ToolRegistry,
  type Durability,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
  type Session,
} from '../src/index.js';

// A subagent is offered only the provider tools its parent run kept. The child
// sends what its OWN mode declares, within the names the run that started it
// sent; a grandchild within what the child sent, and so on down the tree. A
// later turn on the child the runner did not start (a new message, a resume)
// keeps the same bound, saved with the child's durable records.
//
// Entered where a host enters: runtime.send() on the parent session, the
// scripted model calling the subagent tool. Asserted on the request the model
// client received for each run. fetch is refused.

class DurableMemoryStore extends MemorySessionStore {
  override durability(): Durability { return 'durable'; }
}

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const WEB_FETCH = { type: 'web_fetch_20250910', name: 'web_fetch', options: { max_uses: 3 } };
const WEB_SEARCH = { type: 'web_search_20250305', name: 'web_search', options: { max_uses: 2 } };

class Rig {
  readonly queue: LlmResponse[] = [];
  /** Every request, with the system prompt that says which run sent it. */
  readonly requests: LlmRequest[] = [];
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;
  readonly durable = new DurableMemoryStore();
  readonly modes: ModeRegistry;
  #call = 0;

  constructor(parentTools: readonly JsonObject[], childTools: readonly JsonObject[], grandchildTools: readonly JsonObject[] = []) {
    const modes = this.modes = new ModeRegistry({
      default: 'chat',
      modes: {
        chat: {
          system_prompt: 'PARENT', tools: ['research'], max_steps: 20, provider_tools: parentTools,
          subagents: { research: { mode: 'research' } },
        } as ModeConfig,
        research: {
          system_prompt: 'CHILD', tools: ['weather', 'dig'], requires_approval: ['weather'], max_steps: 8, provider_tools: childTools,
          subagents: { dig: { mode: 'dig' } },
        } as ModeConfig,
        dig: { system_prompt: 'GRANDCHILD', tools: [], max_steps: 4, provider_tools: grandchildTools } as ModeConfig,
      },
    });
    const tools = new ToolRegistry().register({ name: 'weather', handle: () => 'Sunny' });
    this.runtime = new AgentRuntime({
      config: { provider: 'anthropic', model: 'claude-sonnet-5-5' },
      modes,
      tools,
      client: async (request) => {
        this.requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
        const next = this.queue.shift();
        if (next === undefined) throw new Error('The scripted model has no response left.');

        return next;
      },
    });
    const durable = this.durable;
    this.harness = new PrismHarness({
      drivers: { memory: () => new MemorySessionStore(), durable: () => durable },
      stores: { ephemeral: 'memory', durable: 'durable' },
      runtime: this.runtime,
    });
    tools.registerFactory('research', (session) => new SubagentRunner(this.harness, this.runtime)
      .tool(modes.resolve('chat').subagents.research!, session, RunContext.root('host', new RunBudget(100)), 'host_run'));
    tools.registerFactory('dig', (session) => new SubagentRunner(this.harness, this.runtime)
      .tool(modes.resolve('research').subagents.dig!, session, RunContext.root('dig', new RunBudget(100)), 'dig_run'));
  }

  session(scope = 'chat'): Session {
    return this.harness.for({ type: 'User', id: 1 }).session(scope);
  }

  /** Remove these keys from a session's durable record, as a record from an earlier version would lack them. */
  async without(session: Session, keys: readonly string[]): Promise<void> {
    const name = `${session.key()}:durable`;
    const record = { ...(await this.durable.get(name)) };
    for (const key of keys) delete record[key];
    await this.durable.put(name, record);
  }

  calls(calls: [string, JsonObject][]): void {
    this.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: calls.map(([name, args]) => ({ id: `call_${++this.#call}`, name, arguments: args })) });
  }

  text(text = 'Done.'): void {
    this.queue.push({ text, finishReason: 'stop' });
  }

  /** The provider tool names each request of the run with this system prompt carried. */
  sent(run: 'PARENT' | 'CHILD' | 'GRANDCHILD', from = 0): string[][] {
    return this.requests.slice(from)
      .filter((request) => request.systemPrompt.startsWith(run))
      .map((request) => request.providerTools.map((tool) => tool.name ?? tool.type));
  }
}

/** The parent delegates once; the child answers. */
async function delegated(r: Rig, parent: Session): Promise<void> {
  r.calls([['research', { task: 'Look it up.' }]]);
  r.text('Child answer.');
  r.text('Parent answer.');
  await r.runtime.send(parent, 'Go');
}

/** The parent delegates; the child delegates to its own subagent; each answers. */
async function delegatedTwice(r: Rig, parent: Session): Promise<void> {
  r.calls([['research', { task: 'Look it up.' }]]);
  r.calls([['dig', { task: 'Dig deeper.' }]]);
  r.text('Grandchild answer.');
  r.text('Child answer.');
  r.text('Parent answer.');
  await r.runtime.send(parent, 'Go');
}

describe('a subagent is offered only provider tools its parent run kept', () => {
  it('control: a parent that kept web_fetch lets a child that declares it send it', async () => {
    const r = new Rig([WEB_FETCH, WEB_SEARCH], [WEB_FETCH]);

    await delegated(r, r.session());

    expect(r.sent('PARENT')).toEqual([['web_fetch', 'web_search'], ['web_fetch', 'web_search']]);
    expect(r.sent('CHILD')).toEqual([['web_fetch']]);
  });

  it('sends the child none when the parent session kept none', async () => {
    const r = new Rig([WEB_FETCH], [WEB_FETCH]);
    const parent = r.session();
    await parent.usingProviderTools([]);

    await delegated(r, parent);

    expect(r.sent('PARENT')).toEqual([[], []]);
    expect(r.sent('CHILD')).toEqual([[]]);
  });

  it('sends the child only what it declares within the narrower list the parent kept', async () => {
    const r = new Rig([WEB_FETCH, WEB_SEARCH], [WEB_FETCH, WEB_SEARCH]);
    const parent = r.session();
    await parent.usingProviderTools(['web_search']);

    await delegated(r, parent);

    expect(r.sent('CHILD')).toEqual([['web_search']]);
  });

  it('never sends the child a tool its parent run did not send, even one the child mode declares', async () => {
    const r = new Rig([WEB_SEARCH], [WEB_FETCH]);

    await delegated(r, r.session());

    expect(r.sent('CHILD')).toEqual([[]]);
  });

  it('bounds a grandchild by what the child sent, down the tree', async () => {
    const r = new Rig([WEB_FETCH, WEB_SEARCH], [WEB_FETCH, WEB_SEARCH], [WEB_FETCH, WEB_SEARCH]);
    const parent = r.session();
    await parent.usingProviderTools(['web_search']);

    await delegatedTwice(r, parent);

    expect(r.sent('CHILD')).toEqual([['web_search'], ['web_search']]);
    expect(r.sent('GRANDCHILD')).toEqual([['web_search']]);
  });

  it('bounds a grandchild by the child session\'s own narrowing too', async () => {
    const r = new Rig([WEB_FETCH], [WEB_FETCH], [WEB_FETCH]);
    await r.session('chat::sub::research').usingProviderTools([]);

    await delegatedTwice(r, r.session());

    expect(r.sent('PARENT')[0]).toEqual(['web_fetch']);
    expect(r.sent('CHILD')).toEqual([[], []]);
    expect(r.sent('GRANDCHILD')).toEqual([[]]);
  });

  it('keeps the bound on a later turn on the child the runner did not start', async () => {
    const r = new Rig([WEB_FETCH], [WEB_FETCH]);
    const parent = r.session();
    await parent.usingProviderTools([]);
    // The child stops on an approval; the parent answers.
    r.calls([['research', { task: 'Look it up.' }]]);
    r.calls([['weather', { city: 'Paris' }]]);
    r.text('Parent answer.');
    await r.runtime.send(parent, 'Go');
    const child = r.session('chat::sub::research');
    const before = r.requests.length;

    r.text('Again.');
    await r.runtime.send(child, 'New question');

    expect(r.sent('CHILD', before)).toEqual([[]]);
  });

  it('keeps a later turn on a child the parent kept web_fetch for able to send it', async () => {
    const r = new Rig([WEB_FETCH], [WEB_FETCH]);
    await delegated(r, r.session());
    const child = r.session('chat::sub::research');
    const before = r.requests.length;

    r.text('Again.');
    await r.runtime.send(child, 'New question');

    expect(r.sent('CHILD', before)).toEqual([['web_fetch']]);
  });

  it('fails closed for a runner-started child whose durable record has no saved bound', async () => {
    const r = new Rig([WEB_FETCH], [WEB_FETCH]);
    const parent = r.session();
    await parent.usingProviderTools([]);
    await delegated(r, parent);
    const child = r.session('chat::sub::research');
    expect(r.sent('CHILD')).toEqual([[]]);
    // A child started by a version that saved no bound.
    await r.without(child, ['child_provider_tools']);
    const before = r.requests.length;

    r.text('Again.');
    await r.runtime.send(child, 'New question');

    expect(r.sent('CHILD', before)).toEqual([[]]);
  });

  it('fails closed for a runner-started child whose saved bound is null', async () => {
    const r = new Rig([WEB_FETCH], [WEB_FETCH]);
    await delegated(r, r.session());
    const child = r.session('chat::sub::research');
    const name = `${child.key()}:durable`;
    await r.durable.put(name, { ...(await r.durable.get(name)), child_provider_tools: null });
    const before = r.requests.length;

    r.text('Again.');
    await r.runtime.send(child, 'New question');

    expect(r.sent('CHILD', before)).toEqual([[]]);
  });

  it('fails closed for a child whose binding comes only from its paused row', async () => {
    const r = new Rig([WEB_FETCH], [WEB_FETCH]);
    const parent = r.session();
    await parent.usingProviderTools([]);
    r.calls([['research', { task: 'Look it up.' }]]);
    r.calls([['weather', { city: 'Paris' }]]);
    r.text('Parent answer.');
    await r.runtime.send(parent, 'Go');
    const child = r.session('chat::sub::research');
    // No durable child record at all: the binding is read off the paused row.
    await r.without(child, ['child_binding', 'child_refs', 'child_confirmed_refs', 'child_provider_tools']);
    expect(await child.childBinding()).toBeNull();
    const before = r.requests.length;

    r.text('Again.');
    await r.runtime.send(child, 'New question');

    expect(r.sent('CHILD', before)).toEqual([[]]);
  });

  it('leaves a session the runner never started unbounded', async () => {
    const r = new Rig([], [WEB_FETCH]);
    const before = r.requests.length;

    const plain = await r.session('research').usingMode('research');

    r.text('Hello.');
    await r.runtime.send(plain, 'Hi');

    expect(r.requests.slice(before).map((request) => request.providerTools.map((tool) => tool.name))).toEqual([['web_fetch']]);
  });

  it('drops a child tool whose name the parent kept under a different type', async () => {
    const kept = { type: 'web_fetch_20250910', name: 'web_fetch', options: { max_uses: 1, allowed_domains: ['example.com'] } };
    const r = new Rig([kept], [{ type: 'code_execution_20250825', name: 'web_fetch', options: { max_uses: 99 } }]);

    await delegated(r, r.session());

    expect(r.sent('CHILD')).toEqual([[]]);
  });

  it('drops a child tool of the same type and name with wider options', async () => {
    const kept = { type: 'web_fetch_20250910', name: 'web_fetch', options: { max_uses: 1, allowed_domains: ['example.com'] } };
    const r = new Rig([kept], [{ type: 'web_fetch_20250910', name: 'web_fetch', options: { max_uses: 99 } }]);

    await delegated(r, r.session());

    expect(r.sent('CHILD')).toEqual([[]]);
  });

  it('keeps a child tool identical to the one the parent kept, whatever the key order of its options', async () => {
    const r = new Rig(
      [{ type: 'web_fetch_20250910', name: 'web_fetch', options: { max_uses: 1, allowed_domains: ['example.com'] } }],
      [{ type: 'web_fetch_20250910', name: 'web_fetch', options: { allowed_domains: ['example.com'], max_uses: 1 } }],
    );

    await delegated(r, r.session());

    expect(r.sent('CHILD')).toEqual([['web_fetch']]);
  });

  it('does not let a named child tool pass on an unnamed parent tool whose type is that name', async () => {
    const r = new Rig([{ type: 'web_fetch', options: {} }], [{ type: 'code_execution_20250825', name: 'web_fetch', options: {} }]);

    await delegated(r, r.session());

    expect(r.sent('PARENT')[0]).toEqual(['web_fetch']);
    expect(r.sent('CHILD')).toEqual([[]]);
  });

  it('keeps the saved bound when the subagent tool runs with no active turn', async () => {
    const r = new Rig([WEB_FETCH], [WEB_FETCH]);
    const parent = r.session();
    await parent.usingProviderTools([]);
    await delegated(r, parent);
    const child = r.session('chat::sub::research');
    const tool = new SubagentRunner(r.harness, r.runtime)
      .tool(r.modes.resolve('chat').subagents.research!, parent, RunContext.root('host', new RunBudget(100)), 'host_run');
    const before = r.requests.length;

    r.text('Direct answer.');
    await tool.handle({ task: 'Directly.' });
    r.text('Again.');
    await r.runtime.send(child, 'New question');

    expect(r.sent('CHILD', before)).toEqual([[], []]);
  });

  it('sends a child the runner starts with no active turn and no saved bound none', async () => {
    const r = new Rig([WEB_FETCH], [WEB_FETCH]);
    const parent = r.session();
    const tool = new SubagentRunner(r.harness, r.runtime)
      .tool(r.modes.resolve('chat').subagents.research!, parent, RunContext.root('host', new RunBudget(100)), 'host_run');

    r.text('Direct answer.');
    await tool.handle({ task: 'Directly.' });

    expect(r.sent('CHILD')).toEqual([[]]);
  });
});
