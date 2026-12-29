import { describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime,
  HarnessError,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type AgentResponse,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type Session,
} from '../src/index.js';

// Another worker switches the session's mode, or records a step with a
// narrower tool list, while a run is under way. The outcome is the one of a
// switch before the run: a tool that is gone does not run, and one that now
// needs a person waits for one. Judged at the tools that ran, the requests the
// client received and the stored state. Offline.

class Durable extends MemorySessionStore { override durability(): 'durable' { return 'durable'; } }

const DONE: LlmResponse = { text: 'done', finishReason: 'stop' };
const asks = (...calls: [string, string][]): LlmResponse => ({ text: '', finishReason: 'tool_calls', toolCalls: calls.map(([id, name]) => ({ id, name, arguments: {} })) });
const gone = (tool: string): string => `Not run: ${tool} is not available to this run.`;

/** `narrow` needs a person in the first mode, `wide` nobody. `second` is the mode switched to, by default one without `wide`. */
function rig(replies: LlmResponse[], second: { tools: string[]; asks?: string[] } = { tools: ['narrow'], asks: ['narrow'] }) {
  const store = new Durable();
  const memory = new MemorySessionStore();
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const open = (): Session => new PrismHarness({ drivers: { m: () => memory, d: () => store }, stores: { ephemeral: 'm', durable: 'd' } })
    .for({ type: 'User', id: 1 }).session('switched');
  /** Each runs once: while the model is answering its next request, and inside the next tool that runs. */
  const during: { answer: (() => Promise<unknown>) | null; tool: (() => Promise<unknown>) | null } = { answer: null, tool: null };
  const once = async (which: 'answer' | 'tool'): Promise<void> => {
    const body = during[which];
    during[which] = null;
    await body?.();
  };
  const mode = (tools: string[], requires: string[] = [], prompt = 'S') => ({ system_prompt: prompt, tools, max_steps: 6, requires_approval: requires });
  const tools = new ToolRegistry();
  for (const name of ['narrow', 'wide']) tools.register({ name, handle: async () => { ran.push(name); await once('tool'); return name.toUpperCase(); } });
  const agent = new AgentRuntime({
    client: async (request: LlmRequest): Promise<LlmResponse> => {
      requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest);
      await once('answer');
      return replies.shift() ?? DONE;
    },
    tools,
    modes: new ModeRegistry({ default: 'first', modes: { first: mode(['narrow', 'wide'], ['narrow']), second: mode(second.tools, second.asks, 'SECOND'), third: mode([]) } }),
  });
  const state = async (): Promise<JsonObject> => (await memory.get(`${open().key()}:ephemeral`)) ?? {};
  return { open, agent, ran, requests, replies, during, state };
}
type Rig = ReturnType<typeof rig>;

const times = (r: Rig, name: string): number => r.ran.filter((one) => one === name).length;
const offers = (r: Rig): string[][] => r.requests.map((request) => request.tools.map((tool) => tool.name));
/** What the model reads of a call, in the last request. */
const answersTo = (r: Rig, id: string): unknown[] => (r.requests.at(-1)!.messages as JsonObject[])
  .filter((row) => row.type === 'tool_result').flatMap((row) => row.tool_results as JsonObject[])
  .filter((entry) => entry.tool_call_id === id).map((entry) => entry.result);

/** A call to a tool the run was not offered ends the run with `tool_not_available`; what ran is judged by the row. */
async function ends(run: Promise<AgentResponse>): Promise<AgentResponse | null> {
  try { return await run; } catch (error) {
    if (error instanceof HarnessError && error.code === 'tool_not_available') return null;
    throw error;
  }
}

/** A thread whose first step is parked, each of its calls approved. */
async function approved(calls: [string, string][], replies: LlmResponse[], second?: Parameters<typeof rig>[1]): Promise<Rig> {
  const r = rig([asks(...calls), ...replies], second);
  for (const pending of (await r.agent.send(r.open(), 'go')).pendingApprovals) await recordApproval(r.open(), pending.id, true);
  r.requests.length = 0;
  return r;
}

/** Runs `body` when the run first asks for the session lock, before the lock is taken. */
function beforeLock(session: Session, body: () => Promise<unknown>): void {
  const lock: typeof session.lock = session.lock.bind(session);
  let landed = false;
  vi.spyOn(session, 'lock').mockImplementation(async <T>(callback: (live: Session) => T | Promise<T>, ttl = 10, wait = 5): Promise<T> => {
    if (!landed) { landed = true; await body(); }
    return lock(callback, ttl, wait);
  });
}

describe('the mode is switched before a resume, or while the resume waits for the session', () => {
  for (const when of ['before the resume', 'while it waits'] as const) {
    const resume = async (r: Rig, change: () => Promise<unknown> = () => r.open().usingMode('second')): Promise<AgentResponse | null> => {
      const session = r.open();
      if (when === 'before the resume') await change();
      else beforeLock(session, change);
      return ends(r.agent.send(session, ''));
    };

    it(`${when}: an approved call whose tool the new mode lacks does not run, and the model reads why`, async () => {
      const r = await approved([['a', 'narrow']], [], { tools: ['wide'] });
      await resume(r);
      expect(r.ran).toEqual([]);
      expect(answersTo(r, 'a')).toEqual([gone('narrow')]);
      expect(offers(r)).toEqual([['wide']]);
    });

    it(`${when}: a tool the new mode lacks is not offered and does not run`, async () => {
      const r = await approved([['a', 'narrow']], [asks(['w', 'wide'])]);
      await resume(r);
      expect(r.ran).toEqual(['narrow']);
      expect(offers(r)).toEqual([['narrow']]);
    });

    it(`${when}: a tool the new mode asks a person about waits for one`, async () => {
      const r = await approved([['a', 'narrow']], [asks(['w', 'wide'])], { tools: ['narrow', 'wide'], asks: ['narrow', 'wide'] });
      const response = await resume(r);
      expect(r.ran).toEqual(['narrow']);
      expect(response?.pendingApprovals.map((pending) => pending.toolCallId)).toEqual(['w']);
    });

    it(`${when}: a mode with more tools adds none to a run whose pause was granted fewer`, async () => {
      const r = rig([asks(['w', 'wide'])], { tools: ['narrow', 'wide'] });
      await r.open().usingMode('second');
      const session = r.open();
      await session.thread().record([
        { type: 'user', content: 'A narrower turn.' },
        { type: 'assistant', content: '', additional_content: {}, tool_calls: [{ id: 'a', name: 'narrow', arguments: {}, result_id: null, reasoning_id: null, reasoning_summary: null }],
          tool_approval_requests: [{ approval_id: 'apr_a', tool_call_id: 'a', arguments_format: 1 }], harness_tool_names: ['narrow'] },
      ]);
      await recordApproval(r.open(), 'apr_a', true);
      await resume(r, () => r.open().usingMode('first'));
      expect(times(r, 'wide')).toBe(0);
      expect(offers(r)).toEqual([['narrow']]);
    });
  }

  it('control: nobody switches: the approved call runs, and so does the tool that needs nobody', async () => {
    const r = await approved([['a', 'narrow']], [asks(['w', 'wide'])]);
    await r.agent.send(r.open(), '');
    expect(r.ran).toEqual(['narrow', 'wide']);
    expect(offers(r)).toEqual([['narrow', 'wide'], ['narrow', 'wide']]);
  });
});

/** The two ways an app reads a turn: whole, and as its steps come. */
const TURNS: [string, (r: Rig, prompt: string) => Promise<AgentResponse>][] = [
  ['send', (r, prompt) => r.agent.send(r.open(), prompt)],
  ['stream', async (r, prompt) => {
    const steps = r.agent.streamSteps(r.open(), prompt);
    for (;;) { const next = await steps.next(); if (next.done === true) return next.value; }
  }],
];

for (const [way, turn] of TURNS) {
describe(`the mode is switched while the model is answering (${way})`, () => {
  it('to one without the tool: the call does not run, the model reads why, and the tool is not offered again', async () => {
    const r = rig([asks(['w', 'wide'])]);
    r.during.answer = () => r.open().usingMode('second');
    await turn(r, 'go');
    expect(r.ran).toEqual([]);
    expect(answersTo(r, 'w')).toEqual([gone('wide')]);
    expect(offers(r)).toEqual([['narrow', 'wide'], ['narrow']]);
  });

  it('to one that asks a person about the tool: the call waits for a person', async () => {
    const r = rig([asks(['w', 'wide'])], { tools: ['narrow', 'wide'], asks: ['wide'] });
    r.during.answer = () => r.open().usingMode('second');
    const response = await turn(r, 'go');
    expect(r.ran).toEqual([]);
    expect(response.pendingApprovals.map((pending) => pending.toolCallId)).toEqual(['w']);
  });

  it('to one without the tool, which the first mode asks a person about: nobody is asked, and it does not run', async () => {
    const r = rig([asks(['a', 'narrow'])], { tools: ['wide'] });
    r.during.answer = () => r.open().usingMode('second');
    const response = await turn(r, 'go');
    expect(r.ran).toEqual([]);
    expect(response.finishReason).toBe('stop');
    expect(answersTo(r, 'a')).toEqual([gone('narrow')]);
  });

  it('control: nobody switches: the call runs', async () => {
    const r = rig([asks(['w', 'wide'])]);
    await turn(r, 'go');
    expect(r.ran).toEqual(['wide']);
  });

  it('to one that asks nobody about the tool: the call runs, as after a switch before the run', async () => {
    const r = rig([asks(['a', 'narrow'])], { tools: ['narrow', 'wide'] });
    r.during.answer = () => r.open().usingMode('second');
    const response = await turn(r, 'go');
    expect(r.ran).toEqual(['narrow']);
    expect(response.pendingApprovals).toEqual([]);
  });

  it('control: the state is forgotten, and the default mode asks for less: the run keeps the mode it began in', async () => {
    const r = rig([asks(['w', 'wide'])], { tools: ['narrow', 'wide'], asks: ['wide'] });
    await r.open().usingMode('second');
    r.during.answer = () => r.open().forget();
    const response = await turn(r, 'go');
    expect(r.ran).toEqual([]);
    expect(response.pendingApprovals.map((pending) => pending.toolCallId)).toEqual(['w']);
  });

  it('to one that is not configured: the call does not run', async () => {
    const r = rig([asks(['w', 'wide'])]);
    r.during.answer = () => r.open().usingMode('missing');
    await expect(turn(r, 'go')).rejects.toMatchObject({ code: 'mode_not_configured' });
    expect(r.ran).toEqual([]);
  });
});

describe(`the mode is switched by the first call of a step as it runs (${way})`, () => {
  it('to one without the tool: the second approved call does not run, and the first keeps its result', async () => {
    const r = await approved([['a', 'narrow'], ['b', 'narrow']], [], { tools: ['wide'] });
    r.during.tool = () => r.open().usingMode('second');
    await turn(r, '');
    expect(r.ran).toEqual(['narrow']);
    expect([answersTo(r, 'a'), answersTo(r, 'b')]).toEqual([['NARROW'], [gone('narrow')]]);
  });

  it('to one without the tool: the second call that needs nobody does not run, and the first keeps its result', async () => {
    const r = rig([asks(['a', 'wide'], ['b', 'wide'])]);
    r.during.tool = () => r.open().usingMode('second');
    await turn(r, 'go');
    expect(r.ran).toEqual(['wide']);
    expect([answersTo(r, 'a'), answersTo(r, 'b')]).toEqual([['WIDE'], [gone('wide')]]);
  });

  it('to one that asks a person about the tool: the second call does not run, and a new call waits for a person', async () => {
    const r = rig([asks(['a', 'wide'], ['b', 'wide']), asks(['c', 'wide'])], { tools: ['narrow', 'wide'], asks: ['wide'] });
    r.during.tool = () => r.open().usingMode('second');
    const response = await turn(r, 'go');
    expect(r.ran).toEqual(['wide']);
    expect(answersTo(r, 'b')).toEqual(["Not run: wide now needs a person's approval. Call the tool again if it is still needed, and the person will be asked."]);
    expect(response.pendingApprovals.map((pending) => pending.toolCallId)).toEqual(['c']);
  });

  it('control: nobody switches: both calls run', async () => {
    const r = rig([asks(['a', 'wide'], ['b', 'wide'])]);
    await turn(r, 'go');
    expect(r.ran).toEqual(['wide', 'wide']);
  });
});
}

describe('another worker records a step with a narrower tool list', () => {
  const land = (r: Rig): Promise<unknown> => r.open().thread().record([
    { type: 'user', content: 'A narrower turn.' },
    { type: 'assistant', content: '', additional_content: {}, tool_calls: [{ id: 'late', name: 'narrow', arguments: {}, result_id: null, reasoning_id: null, reasoning_summary: null }],
      tool_approval_requests: [{ approval_id: 'apr_late', tool_call_id: 'late', arguments_format: 1 }], harness_tool_names: ['narrow'] },
    { type: 'tool_result', tool_results: [{ tool_call_id: 'late', tool_name: 'narrow', args: {}, result: 'LATE', tool_call_result_id: null, artifacts: [] }],
      tool_approval_responses: [{ approval_id: 'apr_late', approved: true, reason: null }] },
  ]);

  it('after the resume\'s last look and before the model is asked: only its tools are offered, and no other runs', async () => {
    const r = await approved([['a', 'narrow']], [asks(['w', 'wide'])]);
    // The turn holds the session's lock to its end: the step lands once the outcome of the approved call is stored.
    let landed = false;
    const lock = MemorySessionStore.prototype.withLock;
    const spy = vi.spyOn(Durable.prototype, 'withLock').mockImplementation(async function <T>(this: Durable, key: string, callback: () => T | Promise<T>, ttl?: number, wait?: number): Promise<T> {
      const done = await lock.call(this, key, callback, ttl, wait) as T;
      if (!landed && key.endsWith(':thread') && JSON.stringify(await this.get(key)).includes('"result":"NARROW"')) {
        landed = true;
        await land(r);
      }
      return done;
    } as typeof lock);
    try { await ends(r.agent.send(r.open(), '')); } finally { spy.mockRestore(); }
    expect(landed).toBe(true);
    expect(r.ran).toEqual(['narrow']);
    expect(offers(r)).toEqual([['narrow']]);
  });

  it('while the first call of a step runs: a second call outside the list does not run', async () => {
    const r = rig([asks(['a', 'wide'], ['b', 'wide'])]);
    r.during.tool = () => land(r);
    await r.agent.send(r.open(), 'go');
    expect(r.ran).toEqual(['wide']);
  });
});

/** One turn of the run under test, by each way an app drives one. */
const WAYS: [string, (r: Rig, session: Session) => Promise<unknown>][] = [
  ['send', (r, session) => ends(r.agent.send(session, 'go'))],
  ['stream', async (r, session) => {
    try { for await (const _ of r.agent.streamSteps(session, 'go')) { /* read to the end */ } } catch (error) {
      if (!(error instanceof HarnessError) || error.code !== 'tool_not_available') throw error;
    }
  }],
  ['resume', (r, session) => ends(r.agent.send(session, ''))],
];

/** A session in its first mode; for a resume, one whose approved call is waiting. */
async function started(way: string, replies: LlmResponse[] = []): Promise<{ r: Rig; session: Session }> {
  if (way !== 'resume') {
    const r = rig(replies);
    return { r, session: await r.open().usingMode('first') };
  }
  const r = rig([asks(['p', 'narrow']), ...replies]);
  const session = await r.open().usingMode('first');
  const [pending] = (await r.agent.send(session, 'start')).pendingApprovals;
  await recordApproval(r.open(), pending!.id, true);
  return { r, session };
}

describe('a mode another worker chose stays chosen', () => {
  for (const [way, turn] of WAYS) {
    it(`while the model is answering (${way}): the switch stands, and on the next send the removed tool does not run`, async () => {
      const { r, session } = await started(way);
      r.during.answer = () => r.open().usingMode('second');
      await turn(r, session);
      expect((await r.state()).mode).toBe('second');
      r.replies.push(asks(['next', 'wide']));
      await ends(r.agent.send(r.open(), 'next'));
      expect(times(r, 'wide')).toBe(0);
    });

    it(`before the turn, on a session object the app kept (${way}): the removed tool does not run, and the switch stands`, async () => {
      const { r, session } = await started(way, [asks(['w', 'wide'])]);
      expect(await session.mode()).toBe('first');
      await r.open().usingMode('second');
      await turn(r, session);
      expect(times(r, 'wide')).toBe(0);
      expect((await r.state()).mode).toBe('second');
    });
  }

  it('two switches during a run: the last one stands', async () => {
    const { r, session } = await started('send');
    r.during.answer = async () => { await r.open().usingMode('second'); await r.open().usingMode('third'); };
    await r.agent.send(session, 'go');
    expect((await r.state()).mode).toBe('third');
  });

  it('a tool switches the mode through the run\'s own session: the switch stands', async () => {
    const { r, session } = await started('send', [asks(['w', 'wide'])]);
    r.during.tool = () => session.usingMode('second');
    await r.agent.send(session, 'go');
    expect(r.ran).toEqual(['wide']);
    expect((await r.state()).mode).toBe('second');
  });

  it('the model and the provider are changed during a run: both changes stand', async () => {
    const { r, session } = await started('send');
    await session.usingModel('m1');
    await session.usingProvider('p1');
    r.during.answer = async () => { await r.open().usingModel('m2'); await r.open().usingProvider('p2'); };
    await r.agent.send(session, 'go');
    expect(await r.state()).toMatchObject({ model: 'm2', provider: 'p2' });
  });

  it('a newer run begins: the older run, ending later, does not replace its record', async () => {
    const { r, session } = await started('send');
    r.during.answer = () => r.open().beginRun('newer', 'first', 'p', 'm');
    await r.agent.send(session, 'go');
    expect((await r.state()).run).toMatchObject({ id: 'newer', status: 'running' });
  });

  for (const field of ['model', 'provider'] as const) {
    it(`choosing a ${field} on a session object the app kept leaves a mode chosen elsewhere alone`, async () => {
      const r = rig([]);
      const kept = await r.open().usingMode('first');
      await r.open().usingMode('second');
      await (field === 'model' ? kept.usingModel('m1') : kept.usingProvider('p1'));
      expect(await r.state()).toMatchObject({ mode: 'second', [field]: field === 'model' ? 'm1' : 'p1' });
    });
  }

  it('control: a mode chosen on a kept session object is the one its next run starts in', async () => {
    const r = rig([asks(['w', 'wide'])]);
    const kept = await r.open().usingMode('second');
    await r.open().usingMode('second');
    await kept.usingMode('first');
    await r.agent.send(kept, 'go');
    expect(r.ran).toEqual(['wide']);
  });
});

describe('a waiting step the application stored itself', () => {
  /** One call to `tool`, with a question about it, in a step whose list names both tools. */
  const stored = async (r: Rig, tool: string, approve: boolean): Promise<void> => {
    await r.open().thread().record([
      { type: 'user', content: 'go' },
      { type: 'assistant', content: '', additional_content: {}, tool_calls: [{ id: 'a', name: tool, arguments: { n: 1 }, result_id: null, reasoning_id: null, reasoning_summary: null }],
        tool_approval_requests: [{ approval_id: 'apr_a', tool_call_id: 'a', arguments_format: 1 }], harness_tool_names: ['narrow', 'wide'] },
    ]);
    await recordApproval(r.open(), 'apr_a', approve);
  };

  it('its list names a tool nobody was asked about: only the approved call runs, that tool is not offered, and a new call to it does not run', async () => {
    const r = rig([asks(['w', 'wide'])]);
    await stored(r, 'narrow', true);
    await expect(r.agent.send(r.open(), '')).rejects.toMatchObject({ code: 'tool_not_available' });
    expect(r.ran).toEqual(['narrow']);
    expect(offers(r)).toEqual([['narrow']]);
  });

  it('a tool the mode asks nobody about was approved once: that call runs, and a new call to it waits for a person', async () => {
    const r = rig([asks(['w', 'wide'])]);
    await stored(r, 'wide', true);
    const response = await r.agent.send(r.open(), '');
    expect(r.ran).toEqual(['wide']);
    expect(response.pendingApprovals.map(({ toolCallId }) => toolCallId)).toEqual(['w']);
  });

  it('a no for the call stops it, also where the mode asks nobody about its tool', async () => {
    const r = rig([]);
    await stored(r, 'wide', false);
    await r.agent.send(r.open(), '');
    expect(r.ran).toEqual([]);
  });

  it('a tool of its list that the mode does not have never runs, neither the approved call nor a new one, and nothing else of the list is offered', async () => {
    const r = rig([asks(['w', 'wide'])]);
    await stored(r, 'wide', true);
    await r.open().usingMode('second');
    await ends(r.agent.send(r.open(), ''));
    expect(r.ran).toEqual([]);
    expect(offers(r)).toEqual([[]]);
  });
});
