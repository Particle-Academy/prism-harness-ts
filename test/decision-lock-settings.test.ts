import {mkdtemp} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';
import {AgentRuntime, FileSessionStore, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry,
  type LlmResponse, type RuntimeConfig} from '../src/index.js';

/**
 * Recording a decision through the runtime does not wait for the session's lock:
 * it is stored at once, and nothing runs until the next turn.
 */
async function parked(config: RuntimeConfig) {
  const directory = await mkdtemp(join(tmpdir(), 'prism-decision-lock-'));
  const harness = new PrismHarness({drivers: {memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory)}, stores: {ephemeral: 'memory', durable: 'files'}});
  const session = harness.for({type: 'User', id: 1}).session('decision-lock');
  await session.usingMode('chat'); await session.usingProvider('synthetic'); await session.usingModel('offline');

  const ran: unknown[] = [];
  const responses: LlmResponse[] = [
    {text: '', finishReason: 'tool_calls', toolCalls: [{id: 'call-1', name: 'lookup', arguments: {city: 'Paris'}}]},
    {text: 'done', finishReason: 'stop'},
  ];
  const tools = new ToolRegistry();
  tools.register({name: 'lookup', handle: (input: unknown) => {ran.push(input); return 'ran';}});
  const runtime = new AgentRuntime({
    client: async () => {
      const response = responses.shift();
      if (!response) throw new Error('Unexpected extra model call');
      return response;
    },
    tools,
    config,
    modes: new ModeRegistry({default: 'chat', modes: {chat: {tools: ['lookup'], max_steps: 4, requires_approval: ['lookup']}}}),
  });

  const response = await runtime.send(session, 'Look it up.');
  const holder = harness.for({type: 'User', id: 1}).session('decision-lock');

  return {session, holder, runtime, ran, approvalId: response.pendingApprovals[0]!.id};
}

describe('a decision recorded through the runtime', () => {
  const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });

  beforeEach(() => {
    network.mockClear();
    vi.stubGlobal('fetch', network);
  });

  afterEach(() => {
    expect(network).not.toHaveBeenCalled();
    vi.unstubAllGlobals();
  });

  it('is recorded at once while another holder has the lock, and the call does not start there', async () => {
    const {session, holder, runtime, ran, approvalId} = await parked({lock_wait: 0});
    const before = await session.thread().count();
    const started = Date.now();

    await holder.lock(async () => {
      await runtime.decide(session, approvalId, true);
    }, 30, 0);

    expect(Date.now() - started).toBeLessThan(5000);
    expect(await session.thread().count()).toBe(before + 1);
    expect(ran).toEqual([]);
  });

  it('honours lock_wait: refused at once with session_locked while another holder has the lock, recording nothing', async () => {
    // Answering and going on in one call: the approval is recorded only under the session's lock.
    const {session, holder, runtime, ran, approvalId} = await parked({lock_wait: 0});
    const before = await session.thread().count();
    const started = Date.now();

    await holder.lock(async () => {
      await expect(runtime.streamDecision(session, [{approvalId, approved: true}]).next()).rejects.toMatchObject({code: 'session_locked'});
    }, 30, 0);

    expect(Date.now() - started).toBeLessThan(5000);
    expect(await session.thread().count()).toBe(before);
    expect(ran).toEqual([]);
  });

  it('records the decision once the lock is free, and the next send() acts on it', async () => {
    const {session, runtime, ran, approvalId} = await parked({lock_wait: 0});

    await runtime.decide(session, approvalId, true);
    // The same approval again is no error, and nothing is recorded for it.
    const recorded = await session.thread().count();
    await runtime.decide(session, approvalId, true);
    expect(await session.thread().count()).toBe(recorded);

    // A resume acts on it (a new message would supersede the step, DECISION B).
    const resumed = await runtime.send(session, '');
    expect(resumed.finishReason).toBe('stop');
    expect(ran).toEqual([{city: 'Paris'}]);
  });
});
