import { createHash } from 'node:crypto';
import { inspect } from 'node:util';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessError,
  HarnessEvents,
  RUN_INDEX_KEY,
  RunIndex,
  RunReaper,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  RunBudget,
  RunContext,
  RunLedger,
  RunOutcome,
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

// Tools that outlast their turn, at the public seams (runtime.send /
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
// A start that threw may have dispatched first: the standard interrupted text.
const NOT_STARTED = 'Tool call was interrupted, it may have run';
// The standard interrupted text: every held call has started, so it may have run.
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
  /** Awaited before each lock is taken, by key (another process acting between two locks). */
  beforeLock: ((key: string) => Promise<void>) | null = null;
  override async withLock<T>(key: string, callback: () => T | Promise<T>, ttlSeconds?: number, waitSeconds?: number): Promise<T> {
    await this.beforeLock?.(key);
    return super.withLock(key, callback, ttlSeconds, waitSeconds);
  }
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
  stop: (() => void | Promise<void>) | null = null;
  /** Awaited inside each model call, by its index, before it answers. */
  onRequest: ((index: number) => Promise<void>) | null = null;
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;

  constructor(mode: ModeConfig = {}, stepEvents = false, runs?: { installationId: string; now: () => number }) {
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
      .register({ name: 'stopper', handle: async () => { await this.stop?.(); return 'stopped'; } })
      // Claims a task INSIDE the run, as an agent's own tool would.
      .register({ name: 'grab', handle: async () => (await this.session().tasks({ now: () => this.clock }).claim('w-1', 300))?.id() ?? 'nothing' });
    this.runtime = new AgentRuntime({
      modes, tools, events, stepEvents,
      now: () => this.clock,
      client: async (request) => {
        this.requests.push(request);
        const reply = this.queue.shift() ?? { text: 'Done.', finishReason: 'stop' };
        await this.onRequest?.(this.requests.length - 1);
        return reply;
      },
    });
    const durable = this.durable, ephemeral = this.ephemeral;
    this.harness = new PrismHarness({
      drivers: { ephemeral: () => ephemeral, durable: () => durable }, stores: { ephemeral: 'ephemeral', durable: 'durable' }, runtime: this.runtime,
      ...(runs === undefined ? {} : { runs: { ...runs, process: { host: 'host-a', pid: 4242, processStartedAt: 'boot-1' } } }),
    });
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

/**
 * Cancel the session's current run as a host does, through the one cancel
 * API (`Session.cancel()`): a waiting run is cancelled whole; a run that
 * already ended has only its held tools cancelled.
 */
async function cancelCurrent(session: Session): Promise<string> {
  const run = await session.run();

  return run === null ? 'no-turn' : await session.cancel(run.id);
}

const code = async (promise: Promise<unknown>): Promise<string> => {
  try {
    await promise;
    return 'no error';
  } catch (error) {
    return (error as { code?: string }).code ?? 'threw';
  }
};

describe('tools that outlast their turn', () => {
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

  // -- carried context, capability secrecy, cancel, clear and task holds ----

  it('a resume offers only the tools the turn was narrowed to', async () => {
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

  it('a resume spends against the turn\'s original step cap, not a fresh one', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Over budget.', finishReason: 'stop' });
    const context = new RunContext(RunLedger.start('host-root'), new RunBudget(1, null));

    await r.runtime.send(r.session(), 'go', undefined, context);
    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    // The one step the cap allowed was spent before the tool went pending.
    expect(r.requests).toHaveLength(1);
    expect(await r.storedResults('call_w')).toEqual(['written']);
  });

  it('a resume spends against the turn\'s original cost cap', async () => {
    const r = new Rig();
    r.queue.push({ ...r.calls(['write_doc', 'call_w']), costUsd: 0.5 }, { text: 'Over budget.', finishReason: 'stop', costUsd: 0.5 });
    const context = new RunContext(RunLedger.start('host-root'), new RunBudget(5, 0.5));

    await r.runtime.send(r.session(), 'go', undefined, context);
    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    expect(r.requests).toHaveLength(1);
    expect((await r.session().run())?.finish_reason).toBe('budget_exhausted');
  });

  it('with no context, a resume continues the mode\'s step budget from what the turn used', async () => {
    const r = new Rig({ max_steps: 1 });
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Over budget.', finishReason: 'stop' });

    await r.runtime.send(r.session(), 'go');
    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    expect(r.requests).toHaveLength(1);
  });

  it('a turn whose context cannot be carried (a structured turn) settles and leaves the resume to the host', async () => {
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

  it('the capability is in no error, stack or inspect output, even when start throws with it in scope', async () => {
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

  it('a PendingTool shows no start function or capability when inspected', () => {
    const pending = pendingTool({ start: () => undefined, deadlineSeconds: 60, handle: 'job-1' });
    expect(inspect(pending, { showHidden: true, depth: 5 })).not.toMatch(/start|phc_/);
  });

  it('cancelling an awaiting_tool run settles every pending call cancelled, records the step, returns held tasks and never resumes', async () => {
    const r = new Rig();
    const tasks = r.session().tasks({ now: () => r.clock });
    await tasks.add('Write', 'plan-1');
    r.queue.push(r.calls(['grab', 'call_g'], ['write_doc', 'call_a'], ['write_doc', 'call_b']), { text: 'never', finishReason: 'stop' });
    const response = await r.runtime.send(r.session(), 'go');
    expect((await tasks.find('plan-1'))!.state()).toBe('held');

    expect(await cancelCurrent(r.session())).toBe('ok');

    expect(r.events.filter((event) => event.type === 'run.cancel_requested' || event.type === 'run.cancelled')
      .map((event) => (event.type === 'run.cancel_requested' ? `requested:${event.state}` : 'cancelled'))).toEqual(['requested:awaiting_tool', 'cancelled']);
    expect(await r.storedResults('call_a')).toEqual([CANCELLED_TEXT]);
    expect(await r.storedResults('call_b')).toEqual([CANCELLED_TEXT]);
    expect(r.requests).toHaveLength(1);
    expect((await r.session().run())).toMatchObject({ id: response.runId, status: 'cancelled' });
    expect((await tasks.find('plan-1'))!.state()).toBe('claimed');
    // The record keeps hashes only, and lists nothing pending.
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
    expect(await cancelCurrent(r.session())).toBe('not-running');
    // The session is free: a new turn proceeds, and drops the record.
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

  it('the conversation cannot be cleared while a call is pending', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    await r.runtime.send(r.session(), 'go');

    expect(await code(r.session().thread().clear())).toBe('awaiting_tool');
    expect((await r.session().thread().messages()).length).toBeGreaterThan(0);
  });

  it('only claims made in the run are held, until the latest deadline of its pending calls', async () => {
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

    expect(await cancelCurrent(r.session())).toBe('ok');

    expect(await r.storedResults('call_w')).toEqual([CANCELLED_TEXT]);
    expect((await r.session().run())?.status).toBe('failed');
    expect(await r.session().completeTool(r.capabilities[0]!, 'late')).toBe('already_done');
    expect(r.requests).toHaveLength(1);
    expect((await r.runtime.send(r.session(), 'next')).text).toBe('never');
  });

  it('a streamed run holds the claims its own turn made, and records the actor it ran as', async () => {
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

  // -- cancels inside the handler and carried context ------------------------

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

    expect(await cancelCurrent(r.session())).toBe('ok');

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
    expect(await cancelCurrent(r.session())).toBe('not-running');
    expect(await r.session().completeTool(r.capabilities[0]!, 'late')).toBe('already_done');
    expect(r.requests).toHaveLength(1);
  });

  it('run.held_tools_cancelled names only the calls the cancel settled, never one already completed', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_a'], ['write_doc', 'call_b']));
    const response = await r.runtime.send(r.session(), 'go');
    await r.session().failRun(response.runId, 'listener');
    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(await cancelCurrent(r.session())).toBe('ok');

    const held = r.events.filter((event) => event.type === 'run.held_tools_cancelled');
    expect(held).toEqual([expect.objectContaining({ toolCallIds: ['call_b'] })]);
    expect(await r.storedResults('call_a')).toEqual(['doc written']);
    expect(await r.storedResults('call_b')).toEqual(['Tool call was interrupted, it may have run']);
  });

  describe('the ended_holding cancel is decided under the session lock', () => {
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

      expect(await cancelCurrent(cancelling)).toBe('not-running');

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

      expect(await cancelCurrent(r.session())).toBe('not-running');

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

      await expect(cancelCurrent(r.session())).rejects.toThrow('thread write failed');

      expect(r.events.filter((event) => closing.has(event.type))).toEqual([]);
      expect(await r.durable.get(`${r.session().key()}:held-cancel`)).toBeNull();
      expect(Object.hasOwn((await r.session().pendingToolRecord())!, 'cancel_requested')).toBe(false);
      expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');
      expect(Object.hasOwn((await r.session().run())!, 'held_cancelled')).toBe(false);
      expect(await r.storedResults('call_a')).toEqual(['doc written']);
    });

    it('a waiting run that ends between its cancel and the settle of its calls ends cancelled, never as its own end', async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_a']));
      const x = await r.runtime.send(r.session(), 'go');
      expect((await r.session().run())!.status).toBe('awaiting_tool');
      const cancelling = r.session();
      await cancelling.run();
      // Another worker ends the run once the cancel is durable, before its calls settle.
      r.durable.afterPendingRead = async () => { await r.session().failRun(x.runId, 'listener'); };

      expect(await cancelCurrent(cancelling)).toBe('ok');

      expect(r.events.filter((event) => closing.has(event.type)).map((event) => (event.type === 'run.cancel_requested' ? `requested:${event.state}` : event.type)))
        .toEqual(['requested:awaiting_tool', 'run.cancelled']);
      // The end the cancel lock turned: stored cancelled, what it would have ended as kept.
      const stored = (await r.session().state()).run as JsonObject;
      expect(stored).toMatchObject({ id: x.runId, status: 'cancelled', failure: 'cancelled', ended_as: 'failed' });
      expect(Object.hasOwn((await r.session().run())!, 'held_cancelled')).toBe(false);
      expect(await r.storedResults('call_a')).toEqual([CANCELLED_TEXT]);
    });

    it("a reused run id never inherits an earlier run's held-cancel mark", async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_a']));
      const x = await r.runtime.send(r.session(), 'go');
      await r.session().failRun(x.runId, 'listener');
      expect(await cancelCurrent(r.session())).toBe('ok');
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
      expect(await cancelCurrent(r.session())).toBe('ok');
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
      expect(await cancelCurrent(r.session())).toBe('ok');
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
        await expect(cancelCurrent(r.session())).rejects.toMatchObject({ code: 'session_locked' });
      });

      expect(r.events.filter((event) => closing.has(event.type))).toEqual([]);
      const record = (await r.session().pendingToolRecord())!;
      expect(Object.hasOwn(record, 'cancel_requested')).toBe(false);
      expect(Object.hasOwn((await r.session().run())!, 'held_cancelled')).toBe(false);
      // Sent again once the lock is free: the pair opens and closes in one go.
      expect(await cancelCurrent(r.session())).toBe('ok');
      expect(r.events.filter((event) => closing.has(event.type)).map((event) => event.type)).toEqual(['run.cancel_requested', 'run.held_tools_cancelled']);
      expect((await r.session().run())!.held_cancelled).toBe(true);
      expect(await r.durable.get(`${r.session().key()}:held-cancel`)).not.toBeNull();
    });
  });

  it('an awaiting_tool run that is cancelled ends cancelled: cancel_requested, then run.cancelled, no held-tools event', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    await r.runtime.send(r.session(), 'go');

    expect(await cancelCurrent(r.session())).toBe('ok');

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

/** Each `run.pending_tool_settled`, as the attribution tests read it. */
function settledCalls(r: Rig): { status: string; completedBy: string; toolCallId: string | null }[] {
  return r.of('run.pending_tool_settled').map((event) => ({ status: event.status, completedBy: event.completedBy, toolCallId: event.toolCallId }));
}

/** The actor the session's current held turn ran as, as its resume record says (never read back for a resume). */
async function heldActor(r: Rig): Promise<unknown> {
  return ((await r.session().pendingToolRecord())?.resume as JsonObject | undefined)?.actor;
}

const worker = (name: string): RunContext => RunContext.metadata(null, name);

// Who completed a held call is a trust property: the actor the HOST supplies
// on the completing call, and nothing else. Never the model, the tool's
// output, the job, the turn that went pending, or anything in the stored
// record but the stamp the harness writes when the call settles. The PHP
// reference's titles, where it has them.
describe('who completed a held call', () => {
  it('completion is attributed to the completing actor', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), r.calls(['write_doc', 'call_x']));
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));

    expect(await r.session().completeTool(r.capabilities[0]!, 'written', worker('worker-2'))).toBe('ok');

    expect(settledCalls(r)).toEqual([{ status: 'done', completedBy: 'worker-2', toolCallId: 'call_w' }]);
    // The resumed turn went pending again: it ran as worker-2.
    expect(r.requests).toHaveLength(2);
    expect(await heldActor(r)).toBe('worker-2');
  });

  it("no actor records host, never the original turn's actor", async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), r.calls(['write_doc', 'call_x']));
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));
    expect(await heldActor(r)).toBe('worker-1');

    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');

    expect(settledCalls(r)).toEqual([{ status: 'done', completedBy: 'host', toolCallId: 'call_w' }]);
    // The turn did resume, and acts for nobody.
    expect(r.requests).toHaveLength(2);
    expect(await heldActor(r)).toBeNull();
  });

  it('forged actor in output, payload or record is ignored', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), r.calls(['write_doc', 'call_x']));
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));
    // Everything a non-host party could write: the stored record and the output.
    await r.session().changePendingTools(async (record) => {
      (record!.resume as JsonObject).actor = 'worker-9';
      (record!.calls as JsonObject[])[0]!.completed_by = 'worker-9';
      record!.completed_by = 'worker-9';
      return { record, value: null };
    });

    await r.session().completeTool(r.capabilities[0]!, JSON.stringify({ actor: 'worker-9', completed_by: 'worker-9', worker: 'worker-9' }));

    expect(settledCalls(r)).toEqual([{ status: 'done', completedBy: 'host', toolCallId: 'call_w' }]);
    expect(r.requests).toHaveLength(2);
    expect(await heldActor(r)).toBeNull();
  });

  it.each(['explicit', 'by a request'] as const)('expiry attributes the expiring actor or host (%s)', async (how) => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'after', finishReason: 'stop' }, { text: 'next', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));
    r.clock += 1000;

    if (how === 'explicit') expect(await r.session().expirePendingTools(worker('worker-3'))).toBe(1);
    // A request that settles the expired calls first is not a completing call.
    else await r.runtime.send(r.session(), 'next', undefined, worker('worker-4'));

    expect(settledCalls(r)).toEqual([{ status: 'expired', completedBy: how === 'explicit' ? 'worker-3' : 'host', toolCallId: 'call_w' }]);
  });

  it('attributes each call of a step to its own completer, and resumes as the last', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_a'], ['write_doc', 'call_b']), r.calls(['write_doc', 'call_x']));
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));

    await r.session().completeTool(r.capabilities[0]!, 'a', worker('worker-2'));
    expect(settledCalls(r)).toEqual([]);
    await r.session().completeTool(r.capabilities[1]!, 'b', worker('worker-3'));

    expect(settledCalls(r).map((call) => call.completedBy)).toEqual(['worker-2', 'worker-3']);
    expect(await heldActor(r)).toBe('worker-3');
  });

  it('ignores a stamp forged on a call still pending', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_a'], ['write_doc', 'call_b']), { text: 'done', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));
    await r.session().changePendingTools(async (record) => {
      for (const call of record!.calls as JsonObject[]) call.completed_by = 'worker-9';
      return { record, value: null };
    });

    await r.session().completeTool(r.capabilities[0]!, 'a', worker('worker-2'));
    await r.session().completeTool(r.capabilities[1]!, 'b');

    expect(settledCalls(r).map((call) => call.completedBy)).toEqual(['worker-2', 'host']);
  });

  it('attributes cancelled calls to the host, and a late completion changes nothing', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));

    expect(await cancelCurrent(r.session())).toBe('ok');
    const late = await r.session().completeTool(r.capabilities[0]!, 'late', worker('worker-2'));

    expect(late).toBe('already_done');
    expect(settledCalls(r)).toEqual([{ status: 'cancelled', completedBy: 'host', toolCallId: 'call_w' }]);
  });

  it("takes the completer only from a metadata context, never a run context carrying the turn's actor", async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), r.calls(['write_doc', 'call_x']));
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));

    // Handing back a run's own context is not naming who completed the call.
    await r.session().completeTool(r.capabilities[0]!, 'written', new RunContext(RunLedger.start('x'), new RunBudget(8), null, 0, { actor: 'worker-1' }));

    expect(settledCalls(r).map((call) => call.completedBy)).toEqual(['host']);
    expect(r.requests).toHaveLength(2);
    expect(await heldActor(r)).toBeNull();
  });

  it('never takes the reserved host value as a named actor', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), r.calls(['write_doc', 'call_x']));
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));

    await r.session().completeTool(r.capabilities[0]!, 'written', worker('host'));

    expect(settledCalls(r).map((call) => call.completedBy)).toEqual(['host']);
    expect(r.requests).toHaveLength(2);
    expect(await heldActor(r)).toBeNull();
  });

  it('attributes a completion that arrives after the deadline to the host, and resumes as nobody', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), r.calls(['write_doc', 'call_x']));
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));
    r.clock += 1000;

    expect(await r.session().completeTool(r.capabilities[0]!, 'late', worker('worker-2'))).toBe('expired');

    expect(settledCalls(r)).toEqual([{ status: 'expired', completedBy: 'host', toolCallId: 'call_w' }]);
    expect(r.requests).toHaveLength(2);
    expect(await heldActor(r)).toBeNull();
  });

  it('resumes as the actor that expired the last call', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), r.calls(['write_doc', 'call_x']));
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));
    r.clock += 1000;

    expect(await r.session().expirePendingTools(worker('worker-3'))).toBe(1);

    expect(await heldActor(r)).toBe('worker-3');
  });

  it('resumes as nobody when the completing call also expired the call settled last', async () => {
    // A finishes in time; B's deadline passed unseen. The completion settles
    // both, the last by the expiry it found, so the turn is nobody's.
    const r = new Rig();
    r.writer.deadlines = [900, 100];
    r.queue.push(r.calls(['write_doc', 'call_a'], ['write_doc', 'call_b']), r.calls(['write_doc', 'call_x']));
    await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));
    r.clock += 500;

    expect(await r.session().completeTool(r.capabilities[0]!, 'a', worker('worker-2'))).toBe('ok');

    expect(settledCalls(r).map((call) => `${call.status}:${call.completedBy}`)).toEqual(['done:worker-2', 'expired:host']);
    expect(r.requests).toHaveLength(2);
    expect(await heldActor(r)).toBeNull();
  });
});

// The one cancel API is Session.cancel(runId), the durable cancel: a run
// waiting on its tools is cancelled through it like any other run.
describe('cancelling a run that waits on its tools', () => {
  const order = (r: Rig): string[] => r.events.filter((event) => ['run.cancel_requested', 'run.cancelled', 'run.pending_tool_settled', 'run.held_tools_cancelled'].includes(event.type))
    .map((event) => (event.type === 'run.pending_tool_settled' ? `settled:${event.status}:${event.completedBy}` : event.type === 'run.cancel_requested' ? `requested:${event.state}` : event.type));

  it('announces the request first, the settled calls next and the cancellation last; the run reads cancelled as stored', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    const response = await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));

    expect(await r.session().cancel(response.runId)).toBe('ok');

    expect(order(r)).toEqual(['requested:awaiting_tool', 'settled:cancelled:host', 'run.cancelled']);
    expect(await r.session().runStatus(response.runId)).toBe('cancelled');
    expect(await r.session().cancelRequestedFor(response.runId)).toBe(true);
    // Twice is not-running, and announces nothing more.
    expect(await r.session().cancel(response.runId)).toBe('not-running');
    expect(order(r)).toHaveLength(3);
  });

  it("cancels a waiting run while the session is busy, and the next completion settles it as the host's", async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'never', finishReason: 'stop' });
    const response = await r.runtime.send(r.session(), 'write', undefined, worker('worker-1'));

    await r.session().lock(async () => {
      expect(await r.session().cancel(response.runId)).toBe('ok');
    });
    expect(order(r)).toEqual(['requested:awaiting_tool', 'run.cancelled']);
    // Not settled yet: stored as waiting, read as cancelled.
    expect(await r.session().runStatus(response.runId)).toBe('awaiting_tool');
    expect((await r.session().run())!.status).toBe('cancelled');

    expect(await r.session().completeTool(r.capabilities[0]!, 'late', worker('worker-2'))).toBe('already_done');

    expect(order(r)).toEqual(['requested:awaiting_tool', 'run.cancelled', 'settled:cancelled:host']);
    expect(await r.session().runStatus(response.runId)).toBe('cancelled');
    expect(await r.storedResults('call_w')).toEqual([CANCELLED_TEXT]);
    expect(r.requests).toHaveLength(1);
  });

  it("closes an ended run's held-tools cancel after its settled calls", async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    const response = await r.runtime.send(r.session(), 'write');
    await r.session().completeRun(response.runId, 'stop');

    expect(await r.session().cancel(response.runId)).toBe('ok');

    expect(order(r)).toEqual(['requested:ended_holding', 'settled:cancelled:host', 'run.held_tools_cancelled']);
    expect(await r.session().runStatus(response.runId)).toBe('completed');
  });

  it('a run cancelled while its step ran ends cancelled once it holds its calls: settled as cancelled, announced cancelled, never awaiting', async () => {
    const r = new Rig();
    // The writer starts first; then a person cancels while the step still runs.
    r.queue.push(r.calls(['write_doc', 'call_w'], ['stopper', 'call_s']), { text: 'never', finishReason: 'stop' });
    let runId = '';
    r.stop = async () => { runId = (await r.session().run())!.id; expect(await r.session().cancel(runId)).toBe('ok'); };

    const failure = await code(r.runtime.send(r.session(), 'write'));

    expect(failure).toBe('run_cancelled');
    expect(order(r)).toEqual(['requested:running', 'settled:cancelled:host', 'run.cancelled']);
    expect(r.of('run.awaiting_tool')).toEqual([]);
    expect(await r.session().runStatus(runId)).toBe('cancelled');
    expect(await r.storedResults('call_w')).toEqual([CANCELLED_TEXT]);
    expect(await r.session().pendingTools()).toEqual([]);
    expect(r.requests).toHaveLength(1);
  });
});

// Every run-row write this branch adds goes through the session's fenced
// state write: written only while the writer still holds the run's lease,
// and built from the run slot AS STORED at the write.
describe('the run-row writes of a waiting run are fenced by the run lease', () => {
  const RUN = '6c4f5a3e-1b2d-4c5e-8f9a-0b1c2d3e4f50';
  const OTHER = '7d5a6b4f-2c3e-4d6f-9a0b-1c2d3e4f5a61';
  const writers = {
    awaitTool: (session: Session) => session.awaitTool(RUN, ['write_doc']),
    cancelRun: (session: Session) => session.cancelRun(RUN),
    failRun: (session: Session) => session.failRun(RUN, 'listener'),
  } as const;
  const ended = { awaitTool: 'awaiting_tool', cancelRun: 'cancelled', failRun: 'failed' } as const;

  it.each(Object.keys(writers) as (keyof typeof writers)[])('%s writes nothing, and fails session_lock_lost, once another worker took the lease', async (name) => {
    const r = new Rig();
    await r.session().beginRun(RUN, 'chat', 'anthropic', 'claude-a');
    const holder = r.session();
    const now = Math.floor(Date.now() / 1000);
    await holder.takeRunLease(RUN, 5, now, false);
    // The holder's entry lapsed; another worker takes the lease (a new token).
    await r.session().takeRunLease(OTHER, 5, now + 3600, false);
    const before = await r.ephemeral.get(`${r.session().key()}:ephemeral`);

    expect(await code(writers[name](holder))).toBe('session_lock_lost');

    expect(await r.ephemeral.get(`${r.session().key()}:ephemeral`)).toEqual(before);
    expect(await r.session().runStatus(RUN)).toBe('running');
  });

  it.each(Object.keys(writers) as (keyof typeof writers)[])('%s keeps what another worker changed meanwhile, and never ends a run it no longer holds', async (name) => {
    const r = new Rig();
    await r.session().beginRun(RUN, 'chat', 'anthropic', 'claude-a');
    const holder = r.session();
    await holder.run();
    // Another worker changes the session after the holder read it.
    await r.session().usingModel('claude-b');

    await writers[name](holder);

    const state = await r.ephemeral.get(`${r.session().key()}:ephemeral`);
    expect(state!.model).toBe('claude-b');
    expect(await r.session().runStatus(RUN)).toBe(ended[name]);

    // A run another worker began since is left alone.
    await r.session().beginRun(OTHER, 'chat', 'anthropic', 'claude-a');
    await writers[name](holder);
    expect(await r.session().runStatus(OTHER)).toBe('running');
    expect(await r.session().runStatus(RUN)).toBeNull();
  });
});

describe('the run reaper and a run waiting on its tools', () => {
  const LATE = 1_900_000_000;

  it('treats a waiting run whose calls settled without a resume as ended: never reaped, never suspect, dropped from its index', async () => {
    const r = new Rig({}, false, { installationId: 'inst-a', now: () => 1_800_000_000 });
    r.queue.push(r.calls(['write_doc', 'call_w']));
    const schema = { name: 'doc', type: 'object', properties: { ok: { type: 'boolean' } }, required: ['ok'] };
    const response = await r.runtime.sendStructured(r.session(), 'go', schema);
    // A structured turn's resume is the host's: its calls settle, and nothing resumes.
    expect(await r.session().completeTool(r.capabilities[0]!, 'written')).toBe('ok');
    expect(r.requests).toHaveLength(1);
    expect(await r.session().runStatus(response.runId)).toBe('awaiting_tool');
    // Its own end removed it from the index of running runs.
    expect(Object.values(await RunIndex.all(r.durable)).map((entry) => entry.run)).not.toContain(response.runId);
    // Even indexed again (a stale entry), the reaper reads it as ended.
    await r.durable.put(RUN_INDEX_KEY, { [r.session().key()]: { run: response.runId, thread: null, agent: null } });
    const reaper = new RunReaper({
      ephemeral: r.ephemeral, durable: r.durable, installationId: 'inst-a', now: () => LATE, host: 'host-b', skewMargin: 30, events: new HarnessEvents(),
      registry: { beat: async () => {}, verdict: async () => 'expired' },
    });

    const decisions = await reaper.sweep();

    expect(decisions.map((decision) => decision.verdict)).toEqual(['gone']);
    expect(await r.session().runStatus(response.runId)).toBe('awaiting_tool');
    expect(r.of('run.reaped')).toEqual([]);
    expect(r.of('run.suspect')).toEqual([]);
    expect(await RunIndex.all(r.durable)).toEqual({});
  });
});

describe('a resumed turn and the session lock', () => {
  /** Let every other pending promise run as far as it can. */
  const settle = async (): Promise<void> => { for (let turn = 0; turn < 50; turn += 1) await new Promise((resolve) => setImmediate(resolve)); };

  /** The thread's rows, as role and text, in order. */
  const rows = async (r: Rig): Promise<string[]> => (await r.session().thread().messages())
    .map((entry) => `${String(entry.message.type)}:${typeof entry.message.content === 'string' ? entry.message.content : ''}`);

  // Every turn that holds the session lock (a stream, a decision) waits for
  // the resumed turn, entered through completeTool() and expirePendingTools().
  it.each([['completeTool'], ['expirePendingTools']])('a streamed turn started while %s resumes the turn waits for it, or is refused session_locked; the resume is unaffected', async (entry) => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Report written.', finishReason: 'stop' }, { text: 'Second answer.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'Write the report');
    let concurrent: Promise<string> | null = null;
    r.onRequest = async (index) => {
      if (index !== 1) return;
      concurrent = (async () => {
        for await (const _step of r.runtime.streamSteps(r.session(), 'new message')) { /* drained */ }
      })().then(() => 'ok', (error: { code?: string }) => error.code ?? 'threw');
      await settle();
    };

    if (entry === 'completeTool') {
      expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');
    } else {
      r.clock += 901;
      expect(await r.session().expirePendingTools()).toBe(1);
    }
    const outcome = await concurrent!;

    const thread = await rows(r);
    const resumed = thread.indexOf('assistant:Report written.');
    expect(resumed).toBeGreaterThan(-1);
    if (outcome === 'session_locked') {
      expect(thread).not.toContain('user:new message');
    } else {
      expect(outcome).toBe('ok');
      // Strictly after the resumed turn: its message and answer follow the resume's reply.
      expect(thread.indexOf('user:new message')).toBeGreaterThan(resumed);
      expect(thread.indexOf('assistant:Second answer.')).toBeGreaterThan(resumed);
    }
  });

  /**
   * Run `act` once, as another process, between the completion's settle and
   * the resume: at the first session-lock acquisition after the pending
   * record is gone.
   */
  const betweenSettleAndResume = (r: Rig, act: () => Promise<void>): void => {
    const key = r.session().key();
    let done = false;
    const hook = async (lockKey: string): Promise<void> => {
      if (done || lockKey !== key || (await r.durable.get(`${key}:pending-tools`)) !== null) return;
      done = true;
      await act();
    };
    r.durable.beforeLock = hook;
    r.ephemeral.beforeLock = hook;
  };

  it('a cancel that lands between the settle and the resume: the turn never resumes', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Report written.', finishReason: 'stop' });
    const response = await r.runtime.send(r.session(), 'Write the report');
    const started = r.of('run.started').length;
    let cancelled = '';
    betweenSettleAndResume(r, async () => { cancelled = await cancelCurrent(r.session()); });
    const warned = vi.spyOn(process, 'emitWarning').mockImplementation(() => {});

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(cancelled).toBe('ok');
    expect(r.requests).toHaveLength(1);
    expect(r.of('run.started')).toHaveLength(started);
    expect((await r.session().run())?.id).toBe(response.runId);
    expect(await r.session().runStatus(response.runId)).toBe('awaiting_tool');
    // Not a failed resume: nothing is reported.
    expect(warned).not.toHaveBeenCalled();
  });

  it('a run another worker began between the settle and the resume: the waiting run never resumes over it', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Report written.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'Write the report');
    const started = r.of('run.started').length;
    const OTHER = '00000000-0000-4000-8000-000000000001';
    betweenSettleAndResume(r, async () => { await r.session().beginRun(OTHER, 'chat', 'anthropic', 'claude-a'); });
    const warned = vi.spyOn(process, 'emitWarning').mockImplementation(() => {});

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(r.requests).toHaveLength(1);
    expect(r.of('run.started')).toHaveLength(started);
    expect((await r.session().run())?.id).toBe(OTHER);
    expect(warned).not.toHaveBeenCalled();
  });

  it('a resume that cannot take the session lock is announced as left for the host, and the run stays waiting', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Report written.', finishReason: 'stop' });
    const response = await r.runtime.send(r.session(), 'Write the report');
    const started = r.of('run.started').length;
    betweenSettleAndResume(r, async () => { throw HarnessError.sessionLocked(r.session().key(), 0); });
    vi.spyOn(process, 'emitWarning').mockImplementation(() => {});

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(r.requests).toHaveLength(1);
    expect(r.of('run.started')).toHaveLength(started);
    expect(await r.session().runStatus(response.runId)).toBe('awaiting_tool');
    const left = r.events.filter((event) => event.type === 'run.resume_left_for_host');
    expect(left).toHaveLength(1);
    expect(left[0]).toMatchObject({ type: 'run.resume_left_for_host', runId: response.runId, sessionKey: r.session().key(), reason: 'HarnessError session_locked' });

    // The host continues it with an empty-prompt send.
    const continued = await r.runtime.send(r.session(), '');
    expect(continued.text).toBe('Report written.');
    expect(r.requests).toHaveLength(2);
  });

  it('a resume that runs is never announced as left for the host', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Report written.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'Write the report');

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(r.requests).toHaveLength(2);
    expect(r.events.filter((event) => event.type === 'run.resume_left_for_host')).toHaveLength(0);
  });
});

describe('a pending call written by a run that lost its lease', () => {
  /** Another worker takes the session over, as the reaper does: every copy of the lease's token changes. */
  const takeOver = async (r: Rig): Promise<void> => {
    const key = r.session().key();
    for (const store of [r.durable, r.ephemeral]) {
      for (const name of [`${key}:lease`, `${key}:lease-mirror`]) {
        const lease = await store.get(name);
        if (lease !== null) await store.put(name, { ...lease, token: 'f'.repeat(32) });
      }
    }
  };

  it('writes no record, never starts the outside job, and leaves the session free for the next turn', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    const pendingKey = `${r.session().key()}:pending-tools`;
    let taken = false;
    r.durable.beforeLock = async (key) => {
      if (taken || key !== pendingKey) return;
      taken = true;
      await takeOver(r);
    };

    expect(await code(r.runtime.send(r.session(), 'Write the report'))).toBe('session_lock_lost');
    r.durable.beforeLock = null;

    expect(taken).toBe(true);
    expect(r.starts).toBe(0);
    expect(await r.durable.get(pendingKey)).toBeNull();
    expect(await r.session().pendingTools()).toEqual([]);
    // Not blocked: the next turn runs.
    r.queue.length = 0;
    expect((await r.runtime.send(r.session(), 'Next')).finishReason).toBe('stop');
  });

  it('a run that lost its lease after the job started does not hold the step', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    const pendingKey = `${r.session().key()}:pending-tools`;
    let locks = 0;
    r.durable.beforeLock = async (key) => {
      if (key !== pendingKey) return;
      locks += 1;
      // The second lock on the record is the step's hold.
      if (locks === 2) await takeOver(r);
    };

    expect(await code(r.runtime.send(r.session(), 'Write the report'))).toBe('session_lock_lost');
    r.durable.beforeLock = null;

    expect(r.starts).toBe(1);
    const record = await r.durable.get(pendingKey);
    // Its hold was never written: no step position, no resume context.
    expect(record?.step_position).toBeUndefined();
    expect(record?.resume).toBeUndefined();
  });

  it('a run that lost its lease after its step was written does not hold its claims: they stay claimed and run out with their lease', async () => {
    const r = new Rig();
    const tasks = r.session().tasks({ now: () => r.clock });
    await tasks.add('Write', 'plan-1');
    r.queue.push(r.calls(['grab', 'call_g'], ['write_doc', 'call_w']));
    const pendingKey = `${r.session().key()}:pending-tools`;
    const tasksKey = `${r.session().key()}:tasks`;
    let taken = false;
    r.durable.beforeLock = async (key) => {
      if (taken || key !== tasksKey) return;
      // The step's hold has been written: the next task-list lock is the claims' hold.
      if ((await r.durable.get(pendingKey))?.step_position === undefined) return;
      taken = true;
      await takeOver(r);
    };

    expect(await code(r.runtime.send(r.session(), 'Write the report'))).toBe('session_lock_lost');
    r.durable.beforeLock = null;

    expect(taken).toBe(true);
    const task = (await tasks.find('plan-1'))!;
    expect(task.state()).toBe('claimed');
    expect(task.toRecord()).toMatchObject({ claimed_by: 'w-1', claimed_until: r.clock + 300 });
    expect(JSON.stringify(await r.durable.get(tasksKey))).not.toContain('"held"');
    expect((await r.session().run())?.status).not.toBe('awaiting_tool');
    expect(r.of('run.awaiting_tool')).toEqual([]);
    // Past the claim's lease, the task is anyone's again.
    r.clock += 301;
    expect((await tasks.claim('w-2', 300))?.id()).toBe('plan-1');
  });

  it('a run that still holds its lease holds its claims as before', async () => {
    const r = new Rig();
    const tasks = r.session().tasks({ now: () => r.clock });
    await tasks.add('Write', 'plan-1');
    r.queue.push(r.calls(['grab', 'call_g'], ['write_doc', 'call_w']));

    const response = await r.runtime.send(r.session(), 'Write the report');

    expect(response.finishReason).toBe('awaiting_tool');
    expect((await tasks.find('plan-1'))!.toRecord()).toMatchObject({ state: 'held', held_run: response.runId, claimed_by: 'w-1' });
    r.clock += 301;
    expect(await tasks.claim('w-2', 300)).toBeNull();
  });

  /** Lose the run's lease right before its step's hold: the second lock on the pending record. */
  const loseAtHold = (r: Rig, lose: (r: Rig) => Promise<void>): void => {
    const pendingKey = `${r.session().key()}:pending-tools`;
    let locks = 0;
    r.durable.beforeLock = async (key) => {
      if (key !== pendingKey) return;
      locks += 1;
      if (locks === 2) await lose(r);
    };
  };

  /** The run's own lease entry runs out, the token unchanged: a lapse nobody has taken over yet. */
  const lapse = async (r: Rig): Promise<void> => {
    const key = r.session().key();
    for (const store of [r.durable, r.ephemeral]) {
      const lease = await store.get(`${key}:lease`);
      if (lease === null || typeof lease.runs !== 'object' || lease.runs === null) continue;
      const runs = Object.fromEntries(Object.keys(lease.runs).map((id) => [id, 1]));
      await store.put(`${key}:lease`, { ...lease, until: 1, runs });
    }
  };

  for (const [name, lose] of [['another worker took its lease', takeOver], ['its lease ran out', lapse]] as const) {
    it(`a started call whose run lost its lease before holding (${name}) does not block the next turn, and its job completes nothing`, async () => {
      const r = new Rig();
      r.queue.push(r.calls(['write_doc', 'call_w']));
      loseAtHold(r, lose);

      expect(await code(r.runtime.send(r.session(), 'Write the report'))).toBe('session_lock_lost');
      r.durable.beforeLock = null;
      expect(r.starts).toBe(1);
      const pendingKey = `${r.session().key()}:pending-tools`;
      expect((await r.durable.get(pendingKey))?.step_position).toBeUndefined();

      // Well before the call's deadline, the next turn runs, and the dead record is gone.
      r.queue.length = 0;
      expect((await r.runtime.send(r.session(), 'Next')).finishReason).toBe('stop');
      expect(await r.durable.get(pendingKey)).toBeNull();
      expect(await r.session().pendingTools()).toEqual([]);

      // The outside job reports back: refused, and nothing resumes.
      const requests = r.requests.length;
      const started = r.of('run.started').length;
      expect(await r.session().completeTool(r.capabilities[0]!, 'doc-42 written')).toBe('unknown');
      expect(r.requests).toHaveLength(requests);
      expect(r.of('run.started')).toHaveLength(started);
      expect(await r.storedResults('call_w')).toEqual([]);
    });
  }

  it('a started call whose run still holds its lease, slow between start and hold, keeps blocking new turns', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    const pendingKey = `${r.session().key()}:pending-tools`;
    let during: string | null = null;
    let recordDuring: JsonObject | null = null;
    loseAtHold(r, async () => {
      r.durable.beforeLock = null;
      // Another request arrives while the run is between its job's start and its hold.
      during = await code(r.runtime.send(r.session(), 'Meanwhile'));
      recordDuring = await r.durable.get(pendingKey);
    });

    const response = await r.runtime.send(r.session(), 'Write the report');

    expect(during).toBe('awaiting_tool');
    expect(recordDuring).not.toBeNull();
    expect(response.finishReason).toBe('awaiting_tool');
    expect(await r.session().pendingTools()).toEqual([{ toolCallId: 'call_w', toolName: 'write_doc', deadlineAt: r.clock + 900, handle: 'job-1', status: 'pending' }]);
    expect(await code(r.runtime.send(r.session(), 'Next'))).toBe('awaiting_tool');
  });
});


describe('a run held on a tool that outlasts its turn reports awaiting_tool', () => {
  it('outcome awaiting_tool, stopReason end_turn, never an error or empty', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));

    const response = await r.runtime.send(r.session(), 'go');

    expect(response).toMatchObject({ finishReason: 'awaiting_tool', outcome: 'awaiting_tool', stopReason: 'end_turn', providerStopReason: null, isError: false, empty: false });
    expect(r.of('run.finished')).toHaveLength(0);
  });

  it('takes precedence over awaiting_approval when the held step also asked a person', async () => {
    const r = new Rig({ requires_approval: ['tick'] });
    r.queue.push(r.calls(['write_doc', 'call_w'], ['tick', 'call_t']));

    const response = await r.runtime.send(r.session(), 'go');

    expect(pendingApprovalIds(await r.session().thread().readerRows())).toHaveLength(1);
    expect(response).toMatchObject({ outcome: 'awaiting_tool', stopReason: 'end_turn', isError: false });
  });

  it('a stream ends with the same outcome', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']));
    const stream = r.runtime.streamSteps(r.session(), 'go');
    let step = await stream.next();
    while (step.done !== true) step = await stream.next();

    expect(step.value).toMatchObject({ outcome: 'awaiting_tool', stopReason: 'end_turn' });
  });

  it('the pure mapping matches the reference', () => {
    expect(RunOutcome.AWAITING_TOOL).toBe('awaiting_tool');
    expect(RunOutcome.outcome('tool_calls', true, false, true)).toBe('awaiting_tool');
    expect(RunOutcome.stopReason('tool_calls', false, false, true)).toBe('end_turn');
    expect(RunOutcome.outcome('stop', false, false, true)).toBe('awaiting_tool');
    // An empty end and a failed step keep their own reading.
    expect(RunOutcome.outcome('stop', false, true, true)).toBe('empty');
    expect(RunOutcome.outcome('error', false, false, true)).toBe('failed');
    expect(RunOutcome.stopReason('error', false, false, true)).toBeNull();
    // Without a held call, nothing changes.
    expect(RunOutcome.outcome('tool_calls', true, false)).toBe('awaiting_approval');
    expect(RunOutcome.outcome('tool_calls', false, false)).toBe('max_steps');
    expect(RunOutcome.ofRun('awaiting_tool', false)).toEqual({ outcome: 'awaiting_tool', stopReason: 'end_turn', isError: false });
  });
});

describe('a new message between the settle and the resume', () => {
  /** Run `act` once, between the completion's settle and the resume's session lock. */
  const between = (r: Rig, act: () => Promise<void>): void => {
    const key = r.session().key();
    let done = false;
    const hook = async (lockKey: string): Promise<void> => {
      if (done || lockKey !== key || (await r.durable.get(`${key}:pending-tools`)) !== null) return;
      done = true;
      await act();
    };
    r.durable.beforeLock = hook;
    r.ephemeral.beforeLock = hook;
  };
  const rows = async (r: Rig): Promise<string[]> => (await r.session().thread().messages())
    .map((entry) => `${String(entry.message.type)}:${typeof entry.message.content === 'string' ? entry.message.content : ''}`);

  it('the stale resume writes nothing on top of the new turn', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'New answer.', finishReason: 'stop' }, { text: 'Stale resume.', finishReason: 'stop' });
    const held = await r.runtime.send(r.session(), 'Write the report');
    let fresh: string | null = null;
    between(r, async () => { fresh = (await r.runtime.send(r.session(), 'new message')).runId; });
    const warned = vi.spyOn(process, 'emitWarning').mockImplementation(() => {});

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(fresh).not.toBeNull();
    expect(r.requests).toHaveLength(2);
    const thread = await rows(r);
    expect(thread).not.toContain('assistant:Stale resume.');
    expect(thread.at(-1)).toBe('assistant:New answer.');
    expect((await r.session().run())?.id).toBe(fresh);
    expect(await r.storedResults('call_w')).toEqual(['doc written']);
    expect(held.runId).not.toBe(fresh);
    expect(warned).not.toHaveBeenCalled();
  });

  it('the stale resume never answers the new turn\'s pending approval', async () => {
    const r = new Rig({ requires_approval: ['tick'] });
    r.queue.push(r.calls(['write_doc', 'call_w']), r.calls(['tick', 'call_t2']), { text: 'Stale resume.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'Write the report');
    let parked: string[] = [];
    between(r, async () => {
      await r.runtime.send(r.session(), 'new message');
      parked = pendingApprovalIds(await r.session().thread().readerRows());
    });
    vi.spyOn(process, 'emitWarning').mockImplementation(() => {});

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(parked).toHaveLength(1);
    expect(pendingApprovalIds(await r.session().thread().readerRows())).toEqual(parked);
    expect(await r.storedResults('call_t2')).toEqual([]);
    expect(r.requests).toHaveLength(2);
    expect(await rows(r)).not.toContain('assistant:Stale resume.');
  });
});

describe('a new message beside a resumed turn', () => {
  /**
   * Run `act` once, as another worker, after the resume re-checked the run
   * under the session lock and before its turn takes the run lease: at the
   * first lease-lock acquisition after that session lock.
   */
  const afterRecheck = (r: Rig, act: () => Promise<void>): void => {
    const key = r.session().key();
    let armed = false;
    let done = false;
    const hook = async (lockKey: string): Promise<void> => {
      if (done) return;
      if (lockKey === key && (await r.durable.get(`${key}:pending-tools`)) === null) { armed = true; return; }
      if (!armed || lockKey !== `${key}:thread`) return;
      done = true;
      await act();
    };
    r.durable.beforeLock = hook;
    r.ephemeral.beforeLock = hook;
  };
  const rows = async (r: Rig): Promise<string[]> => (await r.session().thread().messages())
    .map((entry) => `${String(entry.message.type)}:${typeof entry.message.content === 'string' ? entry.message.content : ''}`);

  it('a new message that parked an approval after the re-check: the resume writes nothing and never answers it', async () => {
    const r = new Rig({ requires_approval: ['tick'] });
    r.queue.push(r.calls(['write_doc', 'call_w']), r.calls(['tick', 'call_e1']), { text: 'Stale resume.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'Write the report');
    let beside: { finishReason: string } | null = null;
    afterRecheck(r, async () => { beside = await r.runtime.send(r.session(), 'please tick'); });
    vi.spyOn(process, 'emitWarning').mockImplementation(() => {});

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(beside).toMatchObject({ finishReason: 'awaiting_approval' });
    expect(await r.storedResults('call_e1')).toEqual([]);
    expect(pendingApprovalIds(await r.session().thread().readerRows())).toHaveLength(1);
    expect(r.requests).toHaveLength(2);
    expect(await rows(r)).not.toContain('assistant:Stale resume.');
  });

  it('a new message that finished after the re-check: the resume takes no model step on a run that moved on', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Beside done.', finishReason: 'stop' }, { text: 'Stale resume.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'Write the report');
    afterRecheck(r, async () => { await r.runtime.send(r.session(), 'hello'); });
    vi.spyOn(process, 'emitWarning').mockImplementation(() => {});

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(r.requests).toHaveLength(2);
    expect((await rows(r)).at(-1)).toBe('assistant:Beside done.');
  });

  it('a new message while the resumed turn\'s model step is in flight is refused run_live and writes nothing', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Report written.', finishReason: 'stop' }, { text: 'Beside.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'Write the report');
    let beside = '';
    let structured = '';
    r.onRequest = async (index) => {
      if (index !== 1) return;
      beside = await code(r.runtime.send(r.session(), 'please echo'));
      structured = await code(r.runtime.sendStructured(r.session(), 'please echo', { type: 'object' }));
    };

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(beside).toBe('run_live');
    expect(structured).toBe('run_live');
    expect(r.requests).toHaveLength(2);
    const thread = await rows(r);
    expect(thread).not.toContain('user:please echo');
    expect(thread.at(-1)).toBe('assistant:Report written.');
  });

  it('a new message while the resumed turn\'s tool runs is refused run_live and writes nothing', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), r.calls(['stopper', 'call_s']), { text: 'Report written.', finishReason: 'stop' }, { text: 'Beside.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'Write the report');
    let beside = '';
    r.stop = async () => { beside = await code(r.runtime.send(r.session(), 'please echo')); };

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(beside).toBe('run_live');
    expect(r.requests).toHaveLength(3);
    const thread = await rows(r);
    expect(thread).not.toContain('user:please echo');
    expect(thread.at(-1)).toBe('assistant:Report written.');
  });

  it('a host row written after the re-check: the resume writes nothing and is left for the host', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Stale resume.', finishReason: 'stop' });
    const held = await r.runtime.send(r.session(), 'Write the report');
    afterRecheck(r, async () => { await r.session().thread().record([{ type: 'user', content: 'host note' }]); });
    const warned = vi.spyOn(process, 'emitWarning').mockImplementation(() => {});

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(r.requests).toHaveLength(1);
    expect((await rows(r)).at(-1)).toBe('user:host note');
    expect(await r.session().runStatus(held.runId)).toBe('awaiting_tool');
    expect(r.events.filter((event) => event.type === 'run.resume_left_for_host')).toEqual([expect.objectContaining({ runId: held.runId })]);
    expect(warned).not.toHaveBeenCalled();
  });

  it.each([
    ['an assistant row', { type: 'assistant', content: 'forged' }, 'assistant:forged'],
    ['a result row', { type: 'tool_result', tool_results: [], tool_approval_responses: [] }, 'tool_result:'],
  ])('%s a host writes under the held run\'s id after the re-check: the resume writes nothing and is left for the host', async (_label, row, lastRow) => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Stale resume.', finishReason: 'stop' });
    const held = await r.runtime.send(r.session(), 'Write the report');
    afterRecheck(r, async () => { await r.session().thread().record([row as JsonObject], held.runId); });
    vi.spyOn(process, 'emitWarning').mockImplementation(() => {});

    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect(r.requests).toHaveLength(1);
    expect((await rows(r)).at(-1)).toBe(lastRow);
    expect(await r.session().runStatus(held.runId)).toBe('awaiting_tool');
    expect(r.events.filter((event) => event.type === 'run.resume_left_for_host')).toEqual([expect.objectContaining({ runId: held.runId })]);
  });

  it('a new message after the resumed turn ended runs as usual', async () => {
    const r = new Rig();
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'Report written.', finishReason: 'stop' }, { text: 'Next.', finishReason: 'stop' });
    await r.runtime.send(r.session(), 'Write the report');
    expect(await r.session().completeTool(r.capabilities[0]!, 'doc written')).toBe('ok');

    expect((await r.runtime.send(r.session(), 'next')).text).toBe('Next.');
  });
});
