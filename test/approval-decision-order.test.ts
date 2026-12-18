import { mkdtemp } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  FileSessionStore,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// Two decisions on one approval id, in every order, with the order FORCED: the
// first holds the session lock until the second has started and is waiting on
// it. The outcome table is the same in all three languages, and must stay so:
// the same answer twice records once; a deny first refuses the approve; an
// approve first is revoked by the deny that follows (any deny is final), so
// both are recorded and the call never runs.

const modes = new ModeRegistry({
  default: 'guarded',
  modes: { guarded: { system_prompt: 'Careful.', tools: ['echo'], max_steps: 4, requires_approval: ['echo'] } },
});

beforeEach(() => {
  vi.stubGlobal('fetch', () => { throw new Error('network blocked in tests'); });
});

afterEach(() => {
  vi.unstubAllGlobals();
});

async function rig(): Promise<{ session: Session; agent: AgentRuntime; ran: () => number }> {
  const directory = await mkdtemp(join(tmpdir(), 'prism-harness-decision-order-'));
  const harness = new PrismHarness({
    drivers: { memory: () => new MemorySessionStore(), files: () => new FileSessionStore(directory) },
    stores: { ephemeral: 'memory', durable: 'files' },
  });
  const session = harness.for({ type: 'User', id: 1 }).session('support');
  await session.usingProvider('anthropic');
  await session.usingModel('claude-sonnet-5-5');
  let calls = 0;
  let runs = 0;
  const tools = new ToolRegistry().register({ name: 'echo', handle: () => { runs += 1; return 'echoed'; } });
  const client = async (_request: LlmRequest): Promise<LlmResponse> => {
    calls += 1;

    return calls === 1
      ? { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'echo', arguments: { value: 'x' } }] }
      : { text: 'done', finishReason: 'stop' };
  };

  return { session, agent: new AgentRuntime({ client, modes, tools }), ran: () => runs };
}

async function approvedColumn(session: Session): Promise<unknown[]> {
  return (await session.thread().messages())
    .map((entry) => entry.message)
    .filter((row) => row.type === 'tool_result')
    .flatMap((row) => (Array.isArray(row.tool_approval_responses) ? row.tool_approval_responses : []) as JsonObject[])
    .map((decision) => decision.approved);
}

const pause = (ms: number): Promise<void> => new Promise((resolve) => { setTimeout(resolve, ms); });

/** Both decisions, the first holding the session lock until the second is waiting on it. */
async function race(session: Session, id: string, first: boolean, second: boolean): Promise<string[]> {
  const real = session.lock.bind(session);
  let entered = 0;
  let secondInside = false;
  let release!: () => void;
  const released = new Promise<void>((resolve) => { release = resolve; });
  let firstInside!: () => void;
  const holding = new Promise<void>((resolve) => { firstInside = resolve; });

  session.lock = (async (callback: (live: Session) => unknown, ttl?: number, wait?: number) => real(async (live) => {
    entered += 1;
    if (entered === 1) {
      firstInside();
      await released;
    } else {
      secondInside = true;
    }

    return callback(live);
  }, ttl, wait)) as Session['lock'];

  const outcome = (decision: Promise<void>): Promise<string> => decision.then(
    () => 'recorded',
    (error: unknown) => (error instanceof HarnessError ? error.code : String(error)),
  );

  const leader = outcome(recordApproval(session, id, first, first ? null : 'no'));
  await holding;
  const follower = outcome(recordApproval(session, id, second, second ? null : 'no'));
  await pause(300);
  // Still waiting on the session lock: the two are serialised.
  expect(secondInside).toBe(false);
  release();
  const outcomes = [await leader, await follower];
  session.lock = real as Session['lock'];

  return outcomes;
}

describe('two concurrent decisions on one approval id', () => {
  it.each([
    { order: 'approve, approve', first: true, second: true, outcomes: ['recorded', 'approval_not_pending'], recorded: [true], ran: 1 },
    { order: 'deny, deny', first: false, second: false, outcomes: ['recorded', 'approval_not_pending'], recorded: [false], ran: 0 },
    { order: 'deny then approve', first: false, second: true, outcomes: ['recorded', 'approval_not_pending'], recorded: [false], ran: 0 },
    { order: 'approve then deny', first: true, second: false, outcomes: ['recorded', 'recorded'], recorded: [true, false], ran: 0 },
  ])('$order: serialised, and a deny wins', async ({ first, second, outcomes, recorded, ran }) => {
    const { session, agent, ran: runs } = await rig();
    const id = (await agent.send(session, 'go')).pendingApprovals[0]!.id;

    expect(await race(session, id, first, second)).toEqual(outcomes);
    expect(await approvedColumn(session)).toEqual(recorded);

    await agent.send(session, '');
    expect(runs()).toBe(ran);
  });
});
