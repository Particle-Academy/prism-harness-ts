import { createHash } from 'node:crypto';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessEvents,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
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
const NOT_STARTED = 'Not run: the tool could not start.';

/** A store that keeps every payload ever written, for the leak test. */
class Store extends MemorySessionStore {
  readonly written: string[] = [];
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
  override async put(key: string, payload: JsonObject, ttlSeconds: number | null = null): Promise<void> {
    this.written.push(`${key}=${JSON.stringify(payload)}`);
    return super.put(key, payload, ttlSeconds);
  }
}

interface WriterOptions { deadlineSeconds?: unknown; handle?: unknown; fail?: boolean }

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
  readonly runtime: AgentRuntime;
  readonly harness: PrismHarness;

  constructor(mode: ModeConfig = {}, stepEvents = false) {
    const events = new HarnessEvents();
    events.listen((event) => { this.events.push(event); });
    const modes = new ModeRegistry({ default: 'chat', modes: { chat: { system_prompt: 'Work.', tools: ['write_doc', 'tick'], ...mode } } });
    const tools = new ToolRegistry()
      .register({
        name: 'write_doc',
        handle: () => pendingTool({
          start: (capability: string) => {
            this.starts += 1;
            if (this.writer.fail === true) throw new Error(`could not reach the writer with ${capability}`);
            this.capabilities.push(capability);
          },
          ...(this.writer.deadlineSeconds === undefined ? { deadlineSeconds: 900 } : { deadlineSeconds: this.writer.deadlineSeconds as number }),
          ...(this.writer.handle === undefined ? { handle: 'job-1' } : { handle: this.writer.handle as string }),
        }),
      })
      .register({ name: 'tick', handle: () => 'ticked' });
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
    expect(await r.storedResults('call_w')).toEqual([NOT_STARTED]);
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
    const claimed = (await tasks.claim('w-1', 300))!;
    r.queue.push(r.calls(['write_doc', 'call_w']), { text: 'done', finishReason: 'stop' });

    await r.runtime.send(r.session(), 'go');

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
    await tasks.claim('w-1', 300);
    r.queue.push(r.calls(['write_doc', 'call_w']));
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
