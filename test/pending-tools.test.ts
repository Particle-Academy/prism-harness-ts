import { createHash } from 'node:crypto';
import { inspect } from 'node:util';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  RunLedger,
  Session,
  ToolRegistry,
  pendingTool,
  type Durability,
  type HarnessEvent,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type ModeConfig,
} from '../src/index.js';
import { pendingApprovalIds } from '../src/thread-rows.js';

// G-391.6 A: tools that outlast their turn, at the public seams (runtime.send /
// streamSteps / decide, session.completeTool / expirePendingTools /
// pendingTools, the session's task list). A scripted fake client; the clock is
// injected; nothing leaves the process.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

const PENDING_TEXT = 'Pending: this tool is still running; its result will follow when it completes.';
const EXPIRED_TEXT = 'Error: the tool did not complete before its deadline.';
const NOT_HERE = 'Not run: this tool can go pending only inside a harness model step.';
const BAD_DEADLINE = "Not run: a pending tool's deadline must be between 1 and 86400 seconds.";
const BAD_HANDLE = "Not run: a pending tool's handle is malformed.";
// A start that threw may have dispatched first: the standard interrupted text (round 3, F4).
const NOT_STARTED = 'Tool call was interrupted, it may have run';
// The standard interrupted text: every held call has started, so it may have run (READY R2, round 3).
const CANCELLED_TEXT = 'Tool call was interrupted, it may have run';

/** A store that keeps every payload ever written, for the leak test. */
class Store extends MemorySessionStore {
  readonly written: string[] = [];
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  /** Refuse a task-list write that holds a task (a store failing right after the step is held). */
  failHolds = false;
  /** Called after the pending record is written (a cancel landing between the write and the start). */
  afterPendingWrite: (() => void) | null = null;
  /** Refuse the next thread write (a store failing while a step is settled). */
  failThreadOnce = false;
  /** Called once, after the next read of the pending record (another process interleaving there). */
  afterPendingRead: (() => Promise<void>) | null = null;
  override async get(key: string): Promise<JsonObject | null> {
    const value = await super.get(key);
    if (this.afterPendingRead !== null && key.endsWith(':pending-tools')) {
      const work = this.afterPendingRead;
      this.afterPendingRead = null;
      await work();
    }
    return value;
  }
  override async put(key: string, payload: JsonObject, ttlSeconds: number | null = null): Promise<void> {
    if (this.afterPendingWrite !== null && key.endsWith(':pending-tools')) {
      await super.put(key, payload, ttlSeconds);
      this.afterPendingWrite();
      this.written.push(`${key}=${JSON.stringify(payload)}`);
      return;
    }
    if (this.failThreadOnce && key.includes(':thread')) {
      this.failThreadOnce = false;
      throw new Error('thread write failed');
    }
    if (this.failHolds && key.endsWith(':tasks') && JSON.stringify(payload).includes('"state":"held"')) throw new Error('store write failed');
    this.written.push(`${key}=${JSON.stringify(payload)}`);
    return super.put(key, payload, ttlSeconds);
  }
}

interface WriterOptions { deadlineSeconds?: unknown; handle?: unknown; fail?: boolean; deadlines?: number[] }

class Rig {
  readonly requests: LlmRequest[] = [];
  readonly queue: LlmResponse[] = [];
  readonly events: HarnessEvent[] = [];
  readonly durable = new Store('durable');
  readonly ephemeral = new Store('volatile');
  readonly capabilities: string[] = [];
  starts = 0;
  clock = 1_800_000_000;
  writer: WriterOptions = {};
  stop: (() => void) | null = null;
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;

  constructor(mode: ModeConfig = {}, stepEvents = false) {
    const events = new HarnessEvents();
    events.listen((event) => { this.events.push(event); });
    const modes = new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'Work.', tools: ['write_doc', 'tick', 'grab', 'stopper'], ...mode } } });
    const tools = new ToolRegistry()
      .register({
        name: 'write_doc',
        handle: () => pendingTool({
          start: (capability: string) => {
            this.starts += 1;
            if (this.writer.fail === true) throw new Error(`could not reach the writer with ${capability}`);
            this.capabilities.push(capability);
          },
          ...(this.writer.deadlines !== undefined && this.writer.deadlines.length > 0 ? { deadlineSeconds: this.writer.deadlines.shift()! }
            : this.writer.deadlineSeconds === undefined ? { deadlineSeconds: 900 } : { deadlineSeconds: this.writer.deadlineSeconds as number }),
          ...(this.writer.handle === undefined ? { handle: 'job-1' } : { handle: this.writer.handle as string }),
        }),
      })
      .register({ name: 'tick', handle: () => 'ticked' })
      // Cancels the run from inside its step, as a host's stop would.
      .register({ name: 'stopper', handle: () => { this.stop?.(); return 'stopped'; } })
      // Claims a task INSIDE the run, as an agent's own tool would.
      .register({ name: 'grab', handle: async () => (await this.session().tasks({ now: () => this.clock }).claim('w-1', 300))?.id() ?? 'nothing' });
    this.runtime = new AgentRuntime({
      modes, tools, events, stepEvents,
      now: () => this.clock,
      client: async (request) => {
        this.requests.push(request);
        return this.queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
      },
    });
    const durable = this.durable, ephemeral = this.ephemeral;
    this.harness = new PrismHarness({ drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime: this.runtime });
  }

  session(id = 1): Session {
    return this.harness.for({ type: 'User', id }).session('chat') as unknown as Session;
  }

  calls(...calls: [string, string][]): LlmResponse {
    return { text: '', finishReason: 'tool_calls', toolCalls: calls.map(([name, id]) => ({ id, name, arguments: {} })) };
  }

  of<T extends HarnessEvent['type']>(type: T): Extract<HarnessEvent, { type: T }>[] {
    return this.events.filter((event): event is Extract<HarnessEvent, { type: T }> => event.type === type);
  }

  /** Every tool result the model was sent for `id`, across every request. */
  resultsSent(index: number, id: string): string[] {
    return this.requests[index]!.messages.flatMap((row) => (Array.isArray(row.tool_results) ? row.tool_results as JsonObject[] : []))
      .filter((entry) => entry.tool_call_id === id).map((entry) => String(entry.result));
  }

  async storedResults(id: string): Promise<string[]> {
    return (await this.session().thread().messages()).flatMap((entry) => (Array.isArray(entry.message.tool_results) ? entry.message.tool_results as JsonObject[] : []))
      .filter((entry) => entry.tool_call_id === id).map((entry) => String(entry.result));
  }
}

const code = async (promise: Promise<unknown>): Promise<string> => {
  try {
    await promise;
    return 'no error';
  } catch (error) {
    return (error as { code?: string }).code ?? 'threw';
  }
};

describe('G-391.6 A: tools that outlast their turn', () => {
  it('a 15-minute writer completes exactly once: started once, result recorded once, resumed once', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Report written.', finishReason: 'stop' });

    const response = await r.runtime.send(r.session(), 'Write the report');

    expect(response.finishReason).toBe('awaiting_tool');
    expect(response.awaitingTool).toEqual([{ toolCallId: 'call_w', toolName: 'write_doc', deadlineAt: r.clock + 900, handle: 'job-1' }]);
    expect(response.pendingApprovals).toEqual([]);
    expect(r.starts).toBe(1);
    expect(r.requests).toHaveLength(1);
    expect((await r.session().run())?.status).toBe('awaiting_tool');
    expect(r.of('run.finished')).toHaveLength(0);
    expect(r.of('run.awaiting_tool')).toEqual([expect.objectContaining({ runId: response.runId, toolCallIds: ['call_w'], deadlineAt: r.clock + 900 })]);
    expect(await r.session().pendingTools()).toEqual([{ toolCallId: 'call_w', toolName: 'write_doc', deadlineAt: r.clock + 900, handle: 'job-1', status: 'pending' }]);
    // The pending call has no result in the thread while it runs.
    expect(await r.storedResults('call_w')).toEqual([]);

    r.clock += 899;
    expect(await r.session().completeTool(r.capabilities[0]!, 'doc-42 written')).toBe('ok');

    expect(r.requests).toHaveLength(2);
    expect(r.resultsSent(1, 'call_w')).toEqual(['doc-42 written']);
    expect(await r.storedResults('call_w')).toEqual(['doc-42 written']);
    // The resume is exactly an empty-prompt send: its own run.started, no run.resumed.
    expect(r.of('run.resumed')).toHaveLength(0);
    expect(r.of('run.started')).toHaveLength(2);
    expect(r.of('run.finished')).toHaveLength(1);
    expect((await r.session().run())?.status).toBe('completed');
    expect(await r.session().pendingTools()).toEqual([]);
    // The result is attributed to the run that went pending.
    const row = (await r.session().thread().messages()).find((entry) => Array.isArray(entry.message.tool_results)
      && (entry.message.tool_results as JsonObject[]).some((result) => result.tool_call_id === 'call_w'));
    expect(row?.runId).toBe(response.runId);

    // A duplicate completion changes nothing: the settled record is gone, so the capability is unknown.
    expect(await r.session().completeTool(r.capabilities[0]!, 'again')).toBe('unknown');
    expect(r.requests).toHaveLength(2);
    expect(r.starts).toBe(1);
    expect(await r.storedResults('call_w')).toEqual(['doc-42 written']);
  });

  it('the step\'s other calls run as usual; the loop takes no further model step', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['tick', 'call_t'], ['write_doc', 'call_w']));

    const response = await r.runtime.send(r.session(), 'go');

    expect(response.finishReason).toBe('awaiting_tool');
    expect(response.toolCalls).toEqual(['tick', 'write_doc']);
    expect(await r.storedResults('call_t')).toEqual(['ticked']);
    expect(r.requests).toHaveLength(1);
  });

  it('a stream yields the fixed pending text for the call', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    const results: string[] = [];
    const stream = r.runtime.streamSteps(r.session(), 'go');
    let step = await stream.next();
    while (step.done !== true) {
      if (step.value.type === 'tool_result') results.push((step.value as unknown as { result: string }).result);
      step = await stream.next();
    }
    expect(results).toEqual([PENDING_TEXT]);
    expect(step.value.finishReason).toBe('awaiting_tool');
  });

  it.each([
    ['all zeroes', `phc_${'0'.repeat(64)}`],
    ['malformed', 'abc'],
    ['empty', ''],
    ['uppercase hex', `phc_${'A'.repeat(64)}`],
    ['63 hex', `phc_${'a'.repeat(63)}`],
  ])('a forged or guessed capability (%s) is unknown and writes nothing', async (_label, forged) => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    await r.runtime.send(r.session(), 'go');
    const before = r.durable.written.length;

    expect(await r.session().completeTool(forged, 'forged result')).toBe('unknown');
    expect(await r.session().completeTool(`${r.capabilities[0]!}\n`, 'forged result')).toBe('unknown');
    expect(await r.session().completeTool(` ${r.capabilities[0]!}`, 'forged result')).toBe('unknown');
    expect(await r.session().completeTool(r.capabilities[0]!.toUpperCase(), 'forged result')).toBe('unknown');
    expect(await r.session().completeTool(7 as unknown as string, 'forged result')).toBe('unknown');
    expect(r.durable.written.length).toBe(before);
    expect(await r.storedResults('call_w')).toEqual([]);
    expect(r.requests).toHaveLength(1);
  });

  it('another session\'s capability is unknown here', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_a']), r.calls(['write_doc', 'call_b']));
    await r.runtime.send(r.session(1), 'go');
    await r.runtime.send(r.session(2), 'go');
    const [first, second] = r.capabilities;

    expect(await r.session(1).completeTool(second!, 'cross')).toBe('unknown');
    expect(await r.session(2).completeTool(first!, 'cross')).toBe('unknown');
    expect(await r.session(1).completeTool(first!, 'own')).toBe('ok');
  });

  it('a deadline that passed settles the call as expired: the error result is recorded and the turn continues', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'It timed out.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'go');

    r.clock += 900;
    expect(await r.session().completeTool(r.capabilities[0]!, 'too late')).toBe('expired');

    expect(await r.storedResults('call_w')).toEqual([EXPIRED_TEXT]);
    expect(r.resultsSent(1, 'call_w')).toEqual([EXPIRED_TEXT]);
    expect(r.of('run.started')).toHaveLength(2);
    expect(await r.session().completeTool(r.capabilities[0]!, 'later still')).toBe('unknown');
  });

  it('a second completion while a sibling is still pending is already_done; the turn resumes once both settle', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_a'], ['write_doc', 'call_b']), { text: 'Both done.', finishReason: 'stop' });
    const response = await r.runtime.send(r.session(), 'write two');

    expect(response.awaitingTool.map((call) => call.toolCallId)).toEqual(['call_a', 'call_b']);
    const [a, b] = r.capabilities;
    expect(await r.session().completeTool(a!, 'A')).toBe('ok');
    expect(await r.session().completeTool(a!, 'A again')).toBe('already_done');
    expect(r.requests).toHaveLength(1);
    expect(await r.session().completeTool(b!, 'B')).toBe('ok');
    expect(r.requests).toHaveLength(2);
    expect(r.resultsSent(1, 'call_a')).toEqual(['A']);
    expect(r.resultsSent(1, 'call_b')).toEqual(['B']);
  });

  it('a resume that fails is reported by class name only and swallowed: the completion stands', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    await r.runtime.send(r.session(), 'go');
    const warn = vi.spyOn(process, 'emitWarning').mockImplementation(() => undefined);
    const failing = r.requests.length;
    // The scripted client throws on the resume step with a secret-bearing message.
    const original = r.queue.shift;
    r.queue.shift = () => { throw new Error('upstream said sk-secret-value'); };

    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');
    r.queue.shift = original;

    expect(r.requests.length).toBe(failing + 1);
    expect(await r.storedResults('call_w')).toEqual(['written']);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(String(warn.mock.calls[0]![0])).toContain('Error');
    expect(String(warn.mock.calls[0]![0])).not.toContain('sk-secret-value');
  });

  it('expirePendingTools() settles every expired call and resumes', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Moved on.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'go');

    expect(await r.session().expirePendingTools()).toBe(0);
    r.clock += 901;
    expect(await r.session().expirePendingTools()).toBe(1);
    expect(await r.storedResults('call_w')).toEqual([EXPIRED_TEXT]);
    expect(r.requests).toHaveLength(2);
    expect(await r.session().expirePendingTools()).toBe(0);
  });

  it.each([
    ['above 24 h', 86401, BAD_DEADLINE],
    ['zero', 0, BAD_DEADLINE],
    ['negative', -5, BAD_DEADLINE],
    ['a fraction', 1.5, BAD_DEADLINE],
    ['a string', '900', BAD_DEADLINE],
    ['NaN', Number.NaN, BAD_DEADLINE],
  ])('refuses a deadline %s: start is never called', async (_label, deadlineSeconds, refusal) => {
    const r = new Rig();
    r.writer = { deadlineSeconds };
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'ok', finishReason: 'stop' });

    const response = await r.runtime.send(r.session(), 'go');

    expect(r.starts).toBe(0);
    expect(response.finishReason).toBe('stop');
    expect(await r.storedResults('call_w')).toEqual([refusal]);
    expect(await r.session().pendingTools()).toEqual([]);
  });

  it('accepts the bounds exactly: 1 second and 86400 seconds', async () => {
    for (const deadlineSeconds of [1, 86400]) {
      const r = new Rig();
      r.writer = { deadlineSeconds };
      r.queue.push(r.calls(['write_doc', 'call_w']));
      expect((await r.runtime.send(r.session(), 'go')).awaitingTool[0]!.deadlineAt).toBe(r.clock + deadlineSeconds);
    }
  });

  it.each([
    ['a space', 'job 1'],
    ['too long', 'j'.repeat(129)],
    ['empty', ''],
    ['a newline', 'job-1\n'],
    ['a number', 7],
  ])('refuses a malformed handle (%s): start is never called', async (_label, handle) => {
    const r = new Rig();
    r.writer = { handle };
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'ok', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'go');
    expect(r.starts).toBe(0);
    expect(await r.storedResults('call_w')).toEqual([BAD_HANDLE]);
  });

  it('a start that throws drops the entry and never echoes its text', async () => {
    const r = new Rig();
    r.writer = { fail: true };
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'ok', finishReason: 'stop' });

    const response = await r.runtime.send(r.session(), 'go');

    expect(r.starts).toBe(1);
    expect(response.finishReason).toBe('stop');
    expect(await r.storedResults('call_w')).toEqual(['Tool call was interrupted, it may have run']);
    // On the wire: the next request carries that text, never "Not run".
    expect(r.resultsSent(1, 'call_w')).toEqual(['Tool call was interrupted, it may have run']);
    expect(JSON.stringify(r.requests[1])).not.toContain('Not run');
    expect(await r.session().pendingTools()).toEqual([]);
    expect(JSON.stringify(r.requests)).not.toContain('could not reach the writer');
    expect(r.durable.written.join('\n')).not.toContain('could not reach the writer');
  });

  it('an approved call resolved on resume may not go pending', async () => {
    const r = new Rig({ requires_approval: ['write_doc'] });
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'ok', finishReason: 'stop' });
    const parked = await r.runtime.send(r.session(), 'go');
    await r.runtime.decide(r.session(), parked.pendingApprovals[0]!.id, true);

    await r.runtime.send(r.session(), '');

    expect(r.starts).toBe(0);
    expect(await r.storedResults('call_w')).toEqual([NOT_HERE]);
  });

  it('while a call is pending, a new message, a decision or a stream is refused awaiting_tool before any run row', async () => {
    const r = new Rig({ requires_approval: ['tick'] });
    r.queue.push(r.calls(['write_doc', 'call_w'], ['tick', 'call_t']));
    const first = await r.runtime.send(r.session(), 'go');
    const runBefore = await r.session().run();

    expect(await code(r.runtime.send(r.session(), 'another message'))).toBe('awaiting_tool');
    expect(await code(r.runtime.send(r.session(), ''))).toBe('awaiting_tool');
    expect(await code(r.runtime.sendStructured(r.session(), 'doc', { type: 'object' }))).toBe('awaiting_tool');
    expect(await code(r.runtime.streamSteps(r.session(), 'stream').next())).toBe('awaiting_tool');
    const approvalId = pendingApprovalIds(await r.session().thread().readerRows())[0]!;
    expect(await code(r.runtime.decide(r.session(), approvalId, true))).toBe('awaiting_tool');
    expect(await code(r.runtime.streamDecision(r.session(), [{ approvalId, approved: true }]).next())).toBe('awaiting_tool');

    expect(r.requests).toHaveLength(1);
    expect(await r.session().run()).toEqual(runBefore);
    expect(r.of('run.started')).toHaveLength(1);
    expect(first.finishReason).toBe('awaiting_tool');
  });

  it('once every deadline has passed, a new message settles them as expired and proceeds', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Fresh answer.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'go');
    r.clock += 900;

    expect((await r.runtime.send(r.session(), 'new question')).text).toBe('Fresh answer.');
    expect(await r.storedResults('call_w')).toEqual([EXPIRED_TEXT]);
    expect(r.resultsSent(1, 'call_w')).toEqual([EXPIRED_TEXT]);
    expect(await r.session().pendingTools()).toEqual([]);
  });

  it('a held step with approval requests does not resume: the session awaits approval as usual', async () => {
    const r = new Rig({ requires_approval: ['tick'] });
    r.queue.push(r.calls(['write_doc', 'call_w'], ['tick', 'call_t']), { text: 'all done', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'go');

    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    expect(r.requests).toHaveLength(1);
    expect(r.of('run.started')).toHaveLength(1);
    const rows = await r.session().thread().readerRows();
    expect(pendingApprovalIds(rows)).toHaveLength(1);
    expect(await r.storedResults('call_w')).toEqual(['written']);
    // A person decides, and the turn resumes with every result in place.
    await r.runtime.decide(r.session(), pendingApprovalIds(rows)[0]!, true);
    expect((await r.runtime.send(r.session(), '')).text).toBe('all done');
    expect(r.resultsSent(1, 'call_w')).toEqual(['written']);
    expect(r.resultsSent(1, 'call_t')).toEqual(['ticked']);
  });

  it('a held task is never reclaimed: claim skips it, lease expiry ignores it, release and extension are refused', async () => {
    const r = new Rig();
    const tasks = r.session().tasks({ now: () => r.clock });
    await tasks.add('Write the report', 'plan-1');
    await tasks.add('Something else', 'plan-2');
    r.queue.push(r.calls(['grab', 'call_g'], ['write_doc', 'call_w']), { text: 'done', finishReason: 'stop' });

    await r.runtime.send(r.session(), 'go');
    const claimed = (await tasks.find('plan-1'))!;

    const held = (await tasks.find('plan-1'))!;
    expect(held.state()).toBe('held');
    expect(held.toRecord()).toEqual({
      claimed_by: 'w-1', claimed_until: r.clock + 300, held_call: 'call_w', held_run: expect.any(String), held_until: r.clock + 900,
      id: 'plan-1', instruction: 'Write the report', state: 'held',
    });
    // Past the lease, before the deadline: still held, never back in the queue.
    r.clock += 600;
    expect((await tasks.find('plan-1'))!.state()).toBe('held');
    expect((await tasks.claim('w-2', 300))!.id()).toBe('plan-2');
    expect(await tasks.claim('w-3', 300)).toBeNull();
    expect(await code(tasks.release(claimed, 'w-1', 'done'))).toBe('task_lease_not_held');
    expect(await code(tasks.release(claimed, 'w-2', 'done'))).toBe('task_lease_not_held');

    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    const back = (await tasks.find('plan-1'))!;
    expect(back.state()).toBe('claimed');
    expect(back.claimedBy()).toBe('w-1');
    expect(back.claimedUntil()).toBe(r.clock + 300);
    expect(Object.keys(back.toRecord())).toEqual(['claimed_by', 'claimed_until', 'id', 'instruction', 'state']);
    await tasks.release(back, 'w-1', 'done');
  });

  it('a held task past its hold reads as the claim it was, with a lease from the hold\'s end', async () => {
    const r = new Rig();
    const tasks = r.session().tasks({ now: () => r.clock });
    await tasks.add('Write', 'plan-1');
    r.queue.push(r.calls(['grab', 'call_g'], ['write_doc', 'call_w']));
    await r.runtime.send(r.session(), 'go');
    const until = r.clock + 900;

    r.clock = until;
    const task = (await tasks.find('plan-1'))!;
    expect(task.state()).toBe('claimed');
    expect(task.claimedBy()).toBe('w-1');
    expect(task.claimedUntil()).toBe(until + 300);
    r.clock = until + 300;
    expect((await tasks.find('plan-1'))!.state()).toBe('todo');
  });

  // -- the round-1 review of the reference (F1..F11) ------------------------

  it('F1: a resume offers only the tools the turn was narrowed to', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Done.', finishReason: 'stop' });
    // No cost cap here: this fake client reports no cost, and an unmetered
    // step under a cost cap stops the run (as it would have without the wait).
    const context = new RunContext(RunLedger.start('host-root'), new RunBudget(5, null));

    await r.runtime.send(r.session(), 'go', ['write_doc'], context);
    expect(r.requests[0]!.tools.map((tool) => tool.name)).toEqual(['write_doc']);
    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    expect(r.requests).toHaveLength(2);
    expect(r.requests[1]!.tools.map((tool) => tool.name)).toEqual(['write_doc']);
  });

  it('F1: a resume spends against the turn\'s original step cap, not a fresh one', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Over budget.', finishReason: 'stop' });
    const context = new RunContext(RunLedger.start('host-root'), new RunBudget(1, null));

    await r.runtime.send(r.session(), 'go', undefined, context);
    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    // The one step the cap allowed was spent before the tool went pending.
    expect(r.requests).toHaveLength(1);
    expect(await r.storedResults('call_w')).toEqual(['written']);
  });

  it('F1: a resume spends against the turn\'s original cost cap', async () => {
    const r = new Rig();
    r.queue.push({ ...r.calls(['write_doc', 'call_w']), costUsd: 0.5 }, { text: 'Over budget.', finishReason: 'stop', costUsd: 0.5 });
    const context = new RunContext(RunLedger.start('host-root'), new RunBudget(5, 0.5));

    await r.runtime.send(r.session(), 'go', undefined, context);
    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    expect(r.requests).toHaveLength(1);
    expect((await r.session().run())?.finish_reason).toBe('budget_exhausted');
  });

  it('F1: with no context, a resume continues the mode\'s step budget from what the turn used', async () => {
    const r = new Rig({ max_steps: 1 });
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Over budget.', finishReason: 'stop' });

    await r.runtime.send(r.session(), 'go');
    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    expect(r.requests).toHaveLength(1);
  });

  it('F1: a turn whose context cannot be carried (a structured turn) settles and leaves the resume to the host', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: '{"ok":true}', finishReason: 'stop', structured: { ok: true } });
    const schema = { name: 'doc', type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };

    await r.runtime.sendStructured(r.session(), 'go', schema);
    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    expect(r.requests).toHaveLength(1);
    expect(await r.storedResults('call_w')).toEqual(['written']);
    // The host resumes it, as a structured turn.
    expect((await r.runtime.sendStructured(r.session(), '', schema)).structured).toEqual({ ok: true });
  });

  it('F2: the capability is in no error, stack or inspect output, even when start throws with it in scope', async () => {
    const r = new Rig();
    let raw = '';
    const thrown: unknown[] = [];
    const tools = new ToolRegistry().register({
      name: 'write_doc',
      handle: () => pendingTool({ start: (capability: string) => { raw = capability; const error = new Error(`writer down for ${capability}`); thrown.push(error); throw error; }, deadlineSeconds: 900 }),
    });
    const runtime = new AgentRuntime({
      modes: new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'Work.', tools: ['write_doc'] } } }), tools, now: () => r.clock,
      client: async (request) => { r.requests.push(request); return r.queue.shift() ?? { text: 'Done.', finishReason: 'stop' }; },
    });
    const warned: string[] = [];
    vi.spyOn(process, 'emitWarning').mockImplementation((warning: string | Error) => { warned.push(String(warning)); });
    for (const method of ['log', 'info', 'warn', 'error', 'debug'] as const) vi.spyOn(console, method).mockImplementation((...args: unknown[]) => { warned.push(inspect(args)); });
    r.queue.push(r.calls(['write_doc', 'call_w']));
    const session = r.session();

    const response = await runtime.send(session, 'go');

    expect(raw).toMatch(/^phc_[0-9a-f]{64}$/);
    const bare = raw.slice(4);
    const surfaces = [
      inspect(response, { depth: 10 }), inspect(runtime, { depth: 6, showHidden: true }), inspect(session, { depth: 6, showHidden: true }),
      inspect(tools, { depth: 6, showHidden: true }), inspect(await session.pendingTools()), JSON.stringify(r.requests), ...warned,
    ];
    for (const surface of surfaces) {
      expect(surface).not.toContain(bare);
    }
    // The tool's own error is the tool's: it never reaches the response, the thread or the model.
    expect(thrown).toHaveLength(1);
    expect(JSON.stringify(await session.thread().messages())).not.toContain(bare);
  });

  it('F2: a PendingTool shows no start function or capability when inspected', () => {
    const pending = pendingTool({ start: () => undefined, deadlineSeconds: 60, handle: 'job-1' });
    expect(inspect(pending, { showHidden: true, depth: 5 })).not.toMatch(/start|phc_/);
  });

  it('F3: cancelling an awaiting_tool run settles every pending call cancelled, records the step, returns held tasks and never resumes', async () => {
    const r = new Rig();
    const tasks = r.session().tasks({ now: () => r.clock });
    await tasks.add('Write', 'plan-1');
    r.queue.push(r.calls(['grab', 'call_g'], ['write_doc', 'call_a'], ['write_doc', 'call_b']), { text: 'never', finishReason: 'stop' });
    const response = await r.runtime.send(r.session(), 'go');
    expect((await tasks.find('plan-1'))!.state()).toBe('held');

    expect(await r.session().cancelPendingTools()).toBe(true);

    expect(r.events.filter((event) => event.type === 'run.cancel_requested' || event.type === 'run.cancelled')
      .map((event) => (event.type === 'run.cancel_requested' ? `requested:${event.state}` : 'cancelled'))).toEqual(['requested:awaiting_tool', 'cancelled']);
    expect(await r.storedResults('call_a')).toEqual([CANCELLED_TEXT]);
    expect(await r.storedResults('call_b')).toEqual([CANCELLED_TEXT]);
    expect(r.requests).toHaveLength(1);
    expect((await r.session().run())).toMatchObject({ id: response.runId, status: 'cancelled' });
    expect((await tasks.find('plan-1'))!.state()).toBe('claimed');
    // The record keeps hashes only (READY R2), and lists nothing pending.
    expect(await r.session().pendingTools()).toEqual([]);
    const tombstone = (await r.session().pendingToolRecord())!;
    expect(tombstone).toEqual({ run_id: response.runId, held: [], cancelled: true, calls: [expect.any(Object), expect.any(Object)] });
    for (const call of tombstone.calls as JsonObject[]) expect(Object.keys(call).sort()).toEqual(['hash', 'id', 'status']);
    // A late completion changes nothing, and is told so.
    expect(await r.session().completeTool(r.capabilities[0]!, 'late')).toBe('already_done');
    expect(await r.session().expirePendingTools()).toBe(0);
    expect(await r.storedResults('call_a')).toEqual([CANCELLED_TEXT]);
    expect(r.requests).toHaveLength(1);
    expect(await r.session().completeTool(r.capabilities[1]!, 'late')).toBe('already_done');
    // Nothing to cancel twice.
    expect(await r.session().cancelPendingTools()).toBe(false);
    // The session is free: a new turn proceeds, and drops the record (READY R2).
    expect((await r.runtime.send(r.session(), 'next')).text).toBe('never');
    expect(await r.session().pendingToolRecord()).toBeNull();
    expect(await r.session().completeTool(r.capabilities[1]!, 'late')).toBe('unknown');
    // A later tool may go pending again; the cancelled run's capabilities are then unknown.
    r.queue.push(r.calls(['write_doc', 'call_c']));
    expect((await r.runtime.send(r.session(), 'write again')).finishReason).toBe('awaiting_tool');
    expect(await r.session().completeTool(r.capabilities[0]!, 'late')).toBe('unknown');
    r.queue.push({ text: 'written', finishReason: 'stop' });
    expect(await r.session().completeTool(r.capabilities[2]!, 'third')).toBe('ok');
    expect(await r.storedResults('call_c')).toEqual(['third']);
  });

  it('a call the cancel reaches before its tool runs never starts: the cancel refusal, nothing pending, the run stops cancelled', async () => {
    const r = new Rig();
    const context = new RunContext(RunLedger.start('host-root'), new RunBudget(8));
    r.stop = () => { context.ledger.cancel(); };
    r.queue.push(r.calls(['stopper', 'call_s'], ['write_doc', 'call_w']), { text: 'never', finishReason: 'stop' });

    const response = await r.runtime.send(r.session(), 'go', undefined, context);

    expect(r.starts).toBe(0);
    const result = (await r.storedResults('call_w'))[0]!;
    expect(result.startsWith('Not run: the run was cancelled')).toBe(true);
    expect(await r.session().pendingToolRecord()).toBeNull();
    expect(await r.session().pendingTools()).toEqual([]);
    expect(response.finishReason).not.toBe('awaiting_tool');
    expect(response.stoppedBecause).toBe('cancelled');
    expect(r.requests).toHaveLength(1);
  });

  it('F8: the conversation cannot be cleared while a call is pending', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    await r.runtime.send(r.session(), 'go');

    expect(await code(r.session().thread().clear())).toBe('awaiting_tool');
    expect((await r.session().thread().messages()).length).toBeGreaterThan(0);
  });

  it('F11: only claims made in the run are held, until the latest deadline of its pending calls', async () => {
    const r = new Rig();
    r.writer.deadlines = [900, 1800];
    const tasks = r.session().tasks({ now: () => r.clock });
    await tasks.add('Theirs', 'plan-0');
    await tasks.add('Mine', 'plan-1');
    await tasks.claim('w-0', 3000);
    r.queue.push(r.calls(['grab', 'call_g'], ['write_doc', 'call_a'], ['write_doc', 'call_b']));

    const response = await r.runtime.send(r.session(), 'go');

    // Earliest deadline on the event and the response.
    expect(r.of('run.awaiting_tool')[0]!.deadlineAt).toBe(r.clock + 900);
    expect((await tasks.find('plan-0'))!.state()).toBe('claimed');
    const mine = (await tasks.find('plan-1'))!;
    expect(mine.state()).toBe('held');
    expect(mine.toRecord()).toMatchObject({ held_run: response.runId, held_until: r.clock + 1800 });
  });

  // -- the reference's second review (structured seam, failed-after-hold, stream actor, forged cost) --

  it.each([
    ['uncapped', null],
    ['capped', 1],
  ])('a structured turn holds its pending call (%s): awaiting, refused, no marker anywhere, then the result pairs on the resumed request', async (_label, cap) => {
    const r = new Rig();
    const schema = { name: 'doc', type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };
    r.queue.push({ text: '', finishReason: 'tool_calls', costUsd: 0.01, toolCalls: [{ id: 'fc_w', name: 'write_doc', arguments: {}, resultId: 'call_w' }] });
    const context = cap === null ? undefined : new RunContext(RunLedger.start('host-root'), new RunBudget(8, cap));

    const response = await r.runtime.sendStructured(r.session(), 'go', schema, undefined, context);

    expect(response.structured).toBeNull();
    expect(response.finishReason).toBe('awaiting_tool');
    expect(response.awaitingTool.map((call) => call.toolCallId)).toEqual(['fc_w']);
    expect((await r.session().run())?.status).toBe('awaiting_tool');
    expect(await code(r.runtime.sendStructured(r.session(), 'again', schema))).toBe('awaiting_tool');
    expect(await code(r.runtime.send(r.session(), 'again'))).toBe('awaiting_tool');
    expect(r.requests).toHaveLength(1);
    expect(JSON.stringify(await r.session().thread().messages())).not.toContain(PENDING_TEXT);
    expect(JSON.stringify(r.requests)).not.toContain(PENDING_TEXT);

    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');
    // A structured turn is resumed by its host, with its schema.
    r.queue.push({ text: '{"ok":true}', finishReason: 'stop', costUsd: 0.01, structured: { ok: true } });
    expect((await r.runtime.sendStructured(r.session(), '', schema, undefined, context)).structured).toEqual({ ok: true });

    const sent = r.requests[1]!.messages.flatMap((row) => (Array.isArray(row.tool_results) ? row.tool_results as JsonObject[] : []));
    expect(sent.map((entry) => [entry.tool_call_id, entry.tool_call_result_id, entry.result])).toEqual([['fc_w', 'call_w', 'written']]);
    expect(JSON.stringify(r.requests)).not.toContain(PENDING_TEXT);
  });

  it('a run that fails after its step was held can still be cancelled: calls cancelled, run stays failed, nothing resumes', async () => {
    const r = new Rig();
    const tasks = r.session().tasks({ now: () => r.clock });
    await tasks.add('Write', 'plan-1');
    r.durable.failHolds = true;
    r.queue.push(r.calls(['grab', 'call_g'], ['write_doc', 'call_w']), { text: 'never', finishReason: 'stop' });

    await expect(r.runtime.send(r.session(), 'go')).rejects.toThrow();
    r.durable.failHolds = false;
    expect((await r.session().run())?.status).toBe('failed');
    expect(await code(r.runtime.send(r.session(), 'next'))).toBe('awaiting_tool');

    expect(await r.session().cancelPendingTools()).toBe(true);

    expect(await r.storedResults('call_w')).toEqual([CANCELLED_TEXT]);
    expect((await r.session().run())?.status).toBe('failed');
    expect(await r.session().completeTool(r.capabilities[0]!, 'late')).toBe('already_done');
    expect(r.requests).toHaveLength(1);
    expect((await r.runtime.send(r.session(), 'next')).text).toBe('never');
  });

  it('a streamed run holds the claims its own turn made, and its resume keeps the actor', async () => {
    const r = new Rig();
    const tasks = r.session().tasks({ now: () => r.clock });
    await tasks.add('Write', 'plan-1');
    r.queue.push(r.calls(['grab', 'call_g'], ['write_doc', 'call_w']));
    const context = new RunContext(RunLedger.start('x'), new RunBudget(8), null, 0, { actor: 'alice', metadataOnly: true });

    const stream = r.runtime.streamSteps(r.session(), 'go', undefined, context);
    let step = await stream.next();
    while (step.done !== true) step = await stream.next();

    expect(step.value.finishReason).toBe('awaiting_tool');
    expect((await tasks.find('plan-1'))!.state()).toBe('held');
    expect(((await r.session().pendingToolRecord())!.resume as JsonObject).actor).toBe('alice');
  });

  it('a forged resume record cannot lift the configured spend ceiling: the resume makes at most one call', async () => {
    let clock = 1_800_000_000;
    const capabilities: string[] = [];
    const requests: LlmRequest[] = [];
    const registry = new ModeRegistry({ modes: {}, agents: { planner: { owner: 'app', modes: { chat: { system_prompt: 'Work.', tools: ['write_doc', 'tick'] } } } } });
    const tools = new ToolRegistry();
    tools.forAgent('planner').register({ name: 'write_doc', handle: () => pendingTool({ start: (capability: string) => { capabilities.push(capability); }, deadlineSeconds: 900 }) }, 'app');
    tools.forAgent('planner').register({ name: 'tick', handle: () => 'ticked' }, 'app');
    const runtime = new AgentRuntime({
      agents: { planner: { spend_ceiling: 0.105 } }, modes: registry, tools, now: () => clock,
      client: async (request) => {
        requests.push(request);
        // Every step costs 0.1 and asks for another: only a budget stops it.
        return requests.length === 1
          ? { text: '', finishReason: 'tool_calls', costUsd: 0.1, toolCalls: [{ id: 'call_w', name: 'write_doc', arguments: {} }] }
          : { text: '', finishReason: 'tool_calls', costUsd: 0.1, toolCalls: [{ id: `call_t${requests.length}`, name: 'tick', arguments: {} }] };
      },
    });
    const durable = new Store('durable'), ephemeral = new Store('volatile');
    const harness = new PrismHarness({ drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime });
    const session = harness.pending({ type: 'User', id: 1 }, 'planner').session('support') as unknown as Session;
    await session.usingMode('chat');
    vi.spyOn(process, 'emitWarning').mockImplementation(() => undefined);

    expect((await runtime.send(session, 'go')).finishReason).toBe('awaiting_tool');
    // The durable record is forged: any cost cap, a fresh step count, nothing spent.
    await session.changePendingTools(async (record) => {
      const resume = record!.resume as JsonObject;
      return { record: { ...record!, resume: { ...resume, max_cost_usd: 1e9, max_steps: 1000, steps_used: 0, cost_usd: 0 } }, value: null };
    });
    clock += 1;
    expect(await session.completeTool(capabilities[0]!, 'written')).toBe('ok');

    // The resume ran (one call), and the configured ceiling stopped the next one.
    expect(requests).toHaveLength(2);
  });

  // -- the reference's third review (F1, F3) ----------------------------------

  it('a cancel fired inside the pending tool\'s own handler: start is never called, no record, the cancel refusal', async () => {
    const r = new Rig();
    const context = new RunContext(RunLedger.start('host-root'), new RunBudget(8));
    let starts = 0;
    const tools = new ToolRegistry().register({
      name: 'cancel_then_pend',
      handle: () => { context.ledger.cancel(); return pendingTool({ start: () => { starts += 1; }, deadlineSeconds: 900 }); },
    });
    const runtime = new AgentRuntime({
      modes: new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'Work.', tools: ['cancel_then_pend'] } } }), tools, now: () => r.clock,
      client: async (request) => { r.requests.push(request); return r.queue.shift() ?? { text: 'Done.', finishReason: 'stop' }; },
    });
    r.queue.push(r.calls(['cancel_then_pend', 'call_c']));

    const response = await runtime.send(r.session(), 'go', undefined, context);

    expect(starts).toBe(0);
    expect(await r.storedResults('call_c')).toEqual(['Not run: the run was cancelled.']);
    expect(await r.session().pendingToolRecord()).toBeNull();
    expect(response.stoppedBecause).toBe('cancelled');
    expect(r.requests).toHaveLength(1);
  });

  it('a cancel that lands between the durable write and the start: the entry is dropped and start is never called', async () => {
    const r = new Rig();
    const context = new RunContext(RunLedger.start('host-root'), new RunBudget(8));
    r.durable.afterPendingWrite = () => { context.ledger.cancel(); };
    r.queue.push(r.calls(['write_doc', 'call_w']));

    const response = await r.runtime.send(r.session(), 'go', undefined, context);
    r.durable.afterPendingWrite = null;

    expect(r.starts).toBe(0);
    expect(await r.storedResults('call_w')).toEqual(['Not run: the run was cancelled.']);
    expect(await r.session().pendingToolRecord()).toBeNull();
    expect(response.stoppedBecause).toBe('cancelled');
  });

  it.each(['failed', 'completed'] as const)('cancelling a run that ended (%s) while its step was held cancels the held tools, not the run', async (ended) => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_a'], ['write_doc', 'call_b']));
    const response = await r.runtime.send(r.session(), 'go');
    if (ended === 'failed') await r.session().failRun(response.runId, 'listener');
    else await r.session().completeRun(response.runId, 'stop');

    expect(await r.session().cancelPendingTools()).toBe(true);

    const closing = new Set(['run.cancel_requested', 'run.cancelled', 'run.held_tools_cancelled']);
    expect(r.events.filter((event) => closing.has(event.type)).map((event) => (event.type === 'run.cancel_requested' ? `requested:${event.state}`
      : event.type === 'run.held_tools_cancelled' ? `held-cancelled:${event.toolCallIds.join(',')}` : 'cancelled'))).toEqual(['requested:ended_holding', 'held-cancelled:call_a,call_b']);
    const held = r.events.find((event) => event.type === 'run.held_tools_cancelled');
    expect(held).toMatchObject({ sessionKey: r.session().key(), runId: response.runId, parentRunId: null, rootRunId: expect.any(String), turnId: null });
    const run = (await r.session().run())!;
    // The run keeps its status (billing and UX read it); the HELD TOOLS are what was cancelled.
    expect(run.status).toBe(ended);
    expect(run.held_cancelled).toBe(true);
    expect(Object.hasOwn(run, 'cancel_requested')).toBe(false);
    expect(await r.session().pendingTools()).toEqual([]);
    expect(await r.storedResults('call_a')).toEqual(['Tool call was interrupted, it may have run']);
    // A second cancel finds nothing running.
    expect(await r.session().cancelPendingTools()).toBe(false);
    expect(await r.session().completeTool(r.capabilities[0]!, 'late')).toBe('already_done');
    expect(r.requests).toHaveLength(1);
  });

  it('run.held_tools_cancelled names only the calls the cancel settled, never one already completed', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_a'], ['write_doc', 'call_b']));
    const response = await r.runtime.send(r.session(), 'go');
    await r.session().failRun(response.runId, 'listener');
    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(await r.session().cancelPendingTools()).toBe(true);

    const held = r.events.filter((event) => event.type === 'run.held_tools_cancelled');
    expect(held).toEqual([expect.objectContaining({ toolCallIds: ['call_b'] })]);
    expect(await r.storedResults('call_a')).toEqual(['doc written']);
    expect(await r.storedResults('call_b')).toEqual(['Tool call was interrupted, it may have run']);
  });

  describe('round 4: the ended_holding cancel is decided under the session lock', () => {
    const closing = new Set(['run.cancel_requested', 'run.cancelled', 'run.held_tools_cancelled']);

    it('lost update: another process clears the record and begins run Y right after the cancel first reads it; Y stays the stored run', async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_a']));
      const x = await r.runtime.send(r.session(), 'go');
      await r.session().failRun(x.runId, 'listener');
      const cancelling = r.session();
      r.durable.afterPendingRead = async () => {
        const other = r.session();
        await r.durable.forget(`${other.key()}:pending-tools`);
        await other.beginRun('run-y', 'chat', 'anthropic', 'claude-a');
      };

      expect(await cancelling.cancelPendingTools()).toBe(false);

      const run = (await r.session().run())!;
      expect(run.id).toBe('run-y');
      expect(run.status).toBe('running');
      expect(Object.hasOwn(run, 'held_cancelled')).toBe(false);
      expect(r.events.filter((event) => closing.has(event.type))).toEqual([]);
      // Nothing stale was put back: Y is not blocked by X's record.
      expect(await r.session().pendingToolRecord()).toBeNull();
      // The mark lives in its own key, and none was written.
      expect(await r.durable.get(`${r.session().key()}:held-cancel`)).toBeNull();
    });

    it('a completion that lands right after the cancel first reads the record wins: not running, no events, no mark, its result recorded', async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_a']));
      const x = await r.runtime.send(r.session(), 'go');
      await r.session().failRun(x.runId, 'listener');
      let completed: string | null = null;
      r.durable.afterPendingRead = async () => { completed = await r.session().completeTool(r.capabilities[0]!, 'doc written'); };

      expect(await r.session().cancelPendingTools()).toBe(false);

      expect(completed).toBe('ok');
      expect(r.events.filter((event) => closing.has(event.type))).toEqual([]);
      const run = (await r.session().run())!;
      expect(run.status).toBe('failed');
      expect(Object.hasOwn(run, 'held_cancelled')).toBe(false);
      expect(await r.storedResults('call_a')).toEqual(['doc written']);
    });

    it('a settle whose thread write fails leaves no mark and no unpaired event; a later completion leaves held_cancelled absent', async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_a']));
      const x = await r.runtime.send(r.session(), 'go');
      await r.session().failRun(x.runId, 'listener');
      r.durable.failThreadOnce = true;

      await expect(r.session().cancelPendingTools()).rejects.toThrow('thread write failed');

      expect(r.events.filter((event) => closing.has(event.type))).toEqual([]);
      expect(await r.durable.get(`${r.session().key()}:held-cancel`)).toBeNull();
      expect(Object.hasOwn((await r.session().pendingToolRecord())!, 'cancel_requested')).toBe(false);
      expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');
      expect(Object.hasOwn((await r.session().run())!, 'held_cancelled')).toBe(false);
      expect(await r.storedResults('call_a')).toEqual(['doc written']);
    });

    it('a run that ends between the cancel classifying it and the flag is cancelled as ended_holding', async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_a']));
      const x = await r.runtime.send(r.session(), 'go');
      expect((await r.session().run())!.status).toBe('awaiting_tool');
      const cancelling = r.session();
      await cancelling.run();
      r.durable.afterPendingRead = async () => { await r.session().failRun(x.runId, 'listener'); };

      expect(await cancelling.cancelPendingTools()).toBe(true);

      expect(r.events.filter((event) => closing.has(event.type)).map((event) => (event.type === 'run.cancel_requested' ? `requested:${event.state}` : event.type)))
        .toEqual(['requested:ended_holding', 'run.held_tools_cancelled']);
      const run = (await r.session().run())!;
      expect(run.status).toBe('failed');
      expect(run.held_cancelled).toBe(true);
    });

    it("a reused run id never inherits an earlier run's held-cancel mark", async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_a']));
      const x = await r.runtime.send(r.session(), 'go');
      await r.session().failRun(x.runId, 'listener');
      expect(await r.session().cancelPendingTools()).toBe(true);
      expect((await r.session().run())!.held_cancelled).toBe(true);

      await r.session().beginRun(x.runId, 'chat', 'anthropic', 'claude-a');
      await r.session().failRun(x.runId, 'again');

      expect(Object.hasOwn((await r.session().run())!, 'held_cancelled')).toBe(false);
    });

    it('a read-only resolution view never deletes a held-cancel mark: beginRun throws and the mark stands', async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_a']));
      const x = await r.runtime.send(r.session(), 'go');
      await r.session().failRun(x.runId, 'listener');
      expect(await r.session().cancelPendingTools()).toBe(true);
      const before = await r.durable.get(`${r.session().key()}:held-cancel`);

      await r.session().resolveReadOnly('chat', async (view) => {
        await expect(view.beginRun(x.runId, 'chat', 'anthropic', 'claude-a')).rejects.toThrow('read-only');
      });

      expect((await r.session().run())!.held_cancelled).toBe(true);
      expect(await r.durable.get(`${r.session().key()}:held-cancel`)).toEqual(before);
    });

    it('a provisional start of a marked run id keeps the mark until its start is confirmed, then clears it', async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_a']));
      const x = await r.runtime.send(r.session(), 'go');
      await r.session().failRun(x.runId, 'listener');
      expect(await r.session().cancelPendingTools()).toBe(true);
      const key = `${r.session().key()}:held-cancel`;

      await r.session().beginRun(x.runId, 'chat', 'anthropic', 'claude-a', undefined, undefined, true);
      // A start writes nothing to the mark: it is cleared only on confirmation.
      expect(Object.hasOwn((await r.durable.get(key))!.runs as JsonObject, x.runId)).toBe(true);

      await r.session().thread().record([{ type: 'user', content: 'go again' }], x.runId);
      await r.session().confirmChildStart(x.runId);
      expect(Object.hasOwn((await r.durable.get(key))!.runs as JsonObject, x.runId)).toBe(false);
      await r.session().failRun(x.runId, 'again');
      expect(Object.hasOwn((await r.session().run())!, 'held_cancelled')).toBe(false);
    });

    it('a busy session lock refuses the cancel with session_locked, and nothing is written', async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_a']));
      const x = await r.runtime.send(r.session(), 'go');
      await r.session().failRun(x.runId, 'listener');

      await r.session().lock(async () => {
        await expect(r.session().cancelPendingTools()).rejects.toMatchObject({ code: 'session_locked' });
      });

      expect(r.events.filter((event) => closing.has(event.type))).toEqual([]);
      const record = (await r.session().pendingToolRecord())!;
      expect(Object.hasOwn(record, 'cancel_requested')).toBe(false);
      expect(Object.hasOwn((await r.session().run())!, 'held_cancelled')).toBe(false);
      // Sent again once the lock is free: the pair opens and closes in one go.
      expect(await r.session().cancelPendingTools()).toBe(true);
      expect(r.events.filter((event) => closing.has(event.type)).map((event) => event.type)).toEqual(['run.cancel_requested', 'run.held_tools_cancelled']);
      expect((await r.session().run())!.held_cancelled).toBe(true);
      expect(await r.durable.get(`${r.session().key()}:held-cancel`)).not.toBeNull();
    });
  });

  it('an awaiting_tool run that is cancelled ends cancelled: cancel_requested, then run.cancelled, no held-tools event', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    await r.runtime.send(r.session(), 'go');

    expect(await r.session().cancelPendingTools()).toBe(true);

    expect(r.events.filter((event) => ['run.cancel_requested', 'run.cancelled', 'run.held_tools_cancelled'].includes(event.type)).map((event) => event.type))
      .toEqual(['run.cancel_requested', 'run.cancelled']);
    const run = (await r.session().run())!;
    expect(run.status).toBe('cancelled');
    expect(Object.hasOwn(run, 'held_cancelled')).toBe(false);
  });

  it('LEAK TEST: the raw capability appears in no event, step, log, store value, thread row or response', async () => {
    const r = new Rig({}, true);
    const logged: string[] = [];
    const capture = (...args: unknown[]): void => { logged.push(args.map((arg) => { try { return typeof arg === 'string' ? arg : JSON.stringify(arg); } catch { return String(arg); } }).join(' ')); };
    for (const method of ['log', 'info', 'warn', 'error', 'debug'] as const) vi.spyOn(console, method).mockImplementation(capture);
    vi.spyOn(process, 'emitWarning').mockImplementation(capture as never);
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'finished', finishReason: 'stop' });

    const seen: unknown[] = [];
    const stream = r.runtime.streamSteps(r.session(), 'go');
    let step = await stream.next();
    while (step.done !== true) { seen.push(step.value); step = await stream.next(); }
    seen.push(step.value);
    seen.push(await r.session().pendingTools());
    seen.push(await r.session().run());
    const raw = r.capabilities[0]!;
    seen.push(await r.session().completeTool(raw, 'written'));
    seen.push(await r.session().completeTool(raw, 'written'));
    seen.push(await r.session().thread().messages());
    seen.push(await r.session().thread().readerRows());
    seen.push(await r.session().run());

    const body = raw.slice(4);
    const needles = [
      raw,
      body,
      Buffer.from(raw, 'utf8').toString('base64'),
      Buffer.from(raw, 'utf8').toString('base64url'),
      Buffer.from(body, 'hex').toString('base64'),
      Buffer.from(body, 'hex').toString('base64url'),
      Buffer.from(raw, 'utf8').toString('hex'),
      encodeURIComponent(raw),
    ];
    const haystack = [
      JSON.stringify(r.events),
      JSON.stringify(seen),
      JSON.stringify(r.requests),
      logged.join('\n'),
      r.durable.written.join('\n'),
      r.ephemeral.written.join('\n'),
    ].join('\n');
    for (const needle of needles) expect(haystack.includes(needle), `leaked ${needle.length}-char form`).toBe(false);
    // Positive control: the capability was issued and completed the call.
    expect(raw).toMatch(/^phc_[0-9a-f]{64}$/);
    expect(seen).toContain('ok');
    expect(r.requests).toHaveLength(2);
    // The store held only its hash.
    const hash = createHash('sha256').update(raw, 'utf8').digest('hex');
    expect(r.durable.written.join('\n')).toContain(hash);
  });

  it('the durable record holds the reference\'s shape: hash only, starting then pending, removed once settled', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    const response = await r.runtime.send(r.session(), 'go');
    const key = `${r.session().key()}:pending-tools`;

    const record = (await r.durable.get(key))!;
    expect(record.run_id).toBe(response.runId);
    expect(record.held).toEqual([]);
    const calls = record.calls as JsonObject[];
    expect(calls).toHaveLength(1);
    expect(calls[0]).toEqual({
      id: expect.stringMatching(/^[0-9a-f]{32}$/),
      hash: createHash('sha256').update(r.capabilities[0]!, 'utf8').digest('hex'),
      tool_call_id: 'call_w',
      tool_name: 'write_doc',
      deadline_at: r.clock + 900,
      handle: 'job-1',
      status: 'pending',
      output: null,
    });
    // "starting" was written before start() ran, with no tool call id yet.
    const writes = r.durable.written.filter((entry) => entry.startsWith(`${key}=`));
    expect(writes[0]).toContain('"status":"starting"');
    expect(writes[0]).toContain('"tool_call_id":null');

    await r.session().completeTool(r.capabilities[0]!, 'x');
    expect(await r.durable.get(key)).toBeNull();
  });
});
