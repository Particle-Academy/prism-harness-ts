import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolPolicy,
  ToolRegistry,
  recordApproval,
  type JsonObject,
} from '../src/index.js';

// What a listener is told of a call is stored by then: that it does not run
// once its outcome is stored, and that it was approved once its start is stored
// and before the tool runs. Judged at the moment of the event, by what the
// store holds and by what ran. Offline.

/** A store whose writes to the conversation can fail, and that shows what it holds without waiting. */
class Durable extends MemorySessionStore {
  thread: JsonObject[] = [];
  fail: ((rows: JsonObject[]) => boolean) | null = null;
  override durability(): 'durable' { return 'durable'; }
  override async put(key: string, payload: JsonObject, ttl: number | null = null): Promise<void> {
    const conversation = key.endsWith(':thread');
    const rows = conversation ? (payload.messages as { message: JsonObject }[]).map((entry) => entry.message) : [];
    if (conversation && this.fail?.(rows) === true) throw new Error('store down');
    await super.put(key, payload, ttl);
    if (conversation) this.thread = structuredClone(rows);
  }
}

const resultsIn = (rows: JsonObject[]): Record<string, unknown> => Object.fromEntries(rows
  .flatMap((row) => (row.type === 'tool_result' ? row.tool_results as JsonObject[] : []))
  .map((entry) => [entry.tool_call_id, entry.result]));

/** The model asks for these tools at once, call c1, c2 and so on; `first` allows its tools without a person. */
function desk(names: string[], first = ToolPolicy.none()) {
  const store = new Durable();
  const ran: string[] = [];
  const told: { event: string; by: unknown; outcome: unknown; started: boolean; ran: string[] }[] = [];
  const events = new HarnessEvents();
  const callOf = (tool: string): string => `c${names.indexOf(tool) + 1}`;
  events.listen((event) => {
    if (event.type !== 'tool_denied' && event.type !== 'tool_approved' && event.type !== 'tool_approval_expired') return;
    told.push({
      event: `${event.type} ${event.tool}`, by: event.decidedBy, outcome: resultsIn(store.thread)[callOf(event.tool)],
      started: store.thread.some((row) => (row.harness_started as JsonObject | undefined)?.tool_call_id === callOf(event.tool)), ran: [...ran],
    });
  });
  let onRun: (() => void) | null = null;
  const tools = new ToolRegistry();
  for (const name of names) tools.register({ name, handle: () => { ran.push(name); onRun?.(); return `${name} done`; } });
  const modes = new ModeRegistry({ default: 'm', modes: { m: { system_prompt: 'S', tools: names, max_steps: 6, requires_approval: ['*'] } } });
  let asked = false;
  const runtime = new AgentRuntime({
    modes, tools, events, toolPolicy: first,
    client: async () => {
      if (asked) return { text: 'Done.', finishReason: 'stop' };
      asked = true;
      return { text: '', finishReason: 'tool_calls', toolCalls: names.map((name) => ({ id: callOf(name), name, arguments: {} })) };
    },
  });
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('desk');
  return { store, ran, told, runtime, session, whenRun: (act: () => void) => { onRun = act; } };
}

describe('an event about a call follows what is stored of it', () => {
  it('approved: after its start and before the tool runs; denied: after its outcome', async () => {
    const r = desk(['pay', 'mail', 'wait']);
    const { pendingApprovals } = await r.runtime.send(r.session, 'go');
    await recordApproval(r.session, pendingApprovals[1]!.id, false, 'not this one');
    await recordApproval(r.session, pendingApprovals[0]!.id, true);

    await r.runtime.send(r.session, '');

    expect(r.ran).toEqual(['pay']);
    expect(r.told).toEqual([
      { event: 'tool_approved pay', by: 'person', outcome: undefined, started: true, ran: [] },
      { event: 'tool_denied mail', by: 'person', outcome: 'not this one', started: false, ran: ['pay'] },
      { event: 'tool_denied wait', by: 'person', outcome: 'No approval response provided', started: false, ran: ['pay'] },
    ]);
  });

  it('where the outcomes cannot be stored, none is told, and the turn that stores them tells each once', async () => {
    const r = desk(['pay', 'mail']);
    const { pendingApprovals } = await r.runtime.send(r.session, 'go');
    for (const { id } of pendingApprovals) await recordApproval(r.session, id, false, 'no');
    r.store.fail = (rows) => Object.keys(resultsIn(rows)).length > 0;

    await expect(r.runtime.send(r.session, '')).rejects.toThrow();
    expect(r.told).toEqual([]);

    r.store.fail = null;
    await r.runtime.send(r.session, '');
    expect(r.ran).toEqual([]);
    expect(r.told.map(({ event, outcome }) => [event, outcome])).toEqual([['tool_denied pay', 'no'], ['tool_denied mail', 'no']]);
  });

  it('a call the policy let run, and no longer does: denied after its outcome is stored', async () => {
    const r = desk(['pay', 'mail'], ToolPolicy.fromJson({ revision: 'r1', allow: [{ tool: 'pay' }, { tool: 'mail' }], honor: true }));
    r.whenRun(() => { r.runtime.setToolPolicy(ToolPolicy.none()); });

    await r.runtime.send(r.session, 'go');

    expect(r.ran).toEqual(['pay']);
    expect(r.told).toEqual([
      { event: 'tool_denied mail', by: 'policy', outcome: 'Not run: this call needs approval, and the tool policy no longer allows it.', started: true, ran: ['pay'] },
    ]);
  });
});
