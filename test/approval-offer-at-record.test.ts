import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolAuthorizer, ToolRegistry, recordDecisions,
  type Durability, type JsonObject, type LlmResponse, type Session,
} from '../src/index.js';
import { pendingApprovalIds } from '../src/thread-rows.js';

// An approval is checked against the offer its step was parked with when it
// is recorded: an approval whose step's offer no longer matches is refused
// (offer_probe_required) and nothing is recorded. A denial is always recorded.
// The check made when the run resumes stands on its own as well. Entered at
// each public decision seam. Oracle: what the thread and the store hold, and
// which handlers ran. Offline.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

const OFFER_UNVERIFIABLE = 'This run may not resume (offer_probe_required): the step it resumes has no offer record the harness can verify, so none of its calls may run.';

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

async function world() {
  const ran: Record<string, number> = { alpha: 0, bravo: 0 };
  const withdrawn = new Set<string>();
  const tools = new ToolRegistry();
  for (const name of Object.keys(ran)) tools.register({ name, handle: async () => { ran[name]! += 1; return `${name} done`; } });
  let requests = 0;
  const client = async (): Promise<LlmResponse> => {
    requests += 1;
    if (requests === 1) return { text: '', finishReason: 'tool_calls', costUsd: 0, toolCalls: [{ id: 'c1', name: 'alpha', arguments: { city: 'Paris' } }] };
    return { text: 'Done.', finishReason: 'stop', costUsd: 0 };
  };
  const authorizer = new ToolAuthorizer({ enabled: true, offer: (_session, tool) => !withdrawn.has(tool.name), call: () => true });
  const runtime = new AgentRuntime({ client, tools, authorizer,
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: ['alpha', 'bravo'], requires_approval: ['alpha', 'bravo'], max_steps: 10 } } }) });
  const durable = new Store('durable');
  const harness = new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => durable }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('offer-at-record');
  const first = session();
  await first.usingProvider('anthropic');
  await first.usingModel('m');
  await runtime.send(first, 'go');
  const [approval] = pendingApprovalIds(await session().thread().readerRows());
  expect(approval).toBeDefined();

  /** Edit the stored payload of the paused step in place, as a store's writer could. */
  const editStep = async (edit: (message: JsonObject) => void): Promise<void> => {
    const key = `${session().key()}:thread`;
    const payload = (await durable.get(key))!;
    let edited = 0;
    for (const entry of payload.messages as JsonObject[]) {
      const message = entry.message as JsonObject;
      if (Array.isArray(message.tool_approval_requests) && message.tool_approval_requests.length > 0) { edit(message); edited += 1; }
    }
    expect(edited).toBe(1);
    await durable.put(key, payload);
  };
  /** Edit the asking run's durable record. */
  const editRecord = async (edit: (entry: JsonObject) => void): Promise<void> => {
    const key = `${session().key()}:run-trees`;
    const stored = (await durable.get(key))!;
    const runs = stored.runs as Record<string, JsonObject>;
    expect(Object.keys(runs).length).toBeGreaterThan(0);
    for (const entry of Object.values(runs)) edit(entry);
    await durable.put(key, stored);
  };
  /** What a refused decision must leave as it was: the thread and the run records. */
  const stored = async (): Promise<string> => JSON.stringify([
    await durable.get(`${session().key()}:thread`),
    await durable.get(`${session().key()}:run-trees`),
  ]);
  const resume = async (): Promise<unknown> => runtime.send(session(), '').then(() => null, (error: unknown) => error);

  return { ran, withdrawn, runtime, session, approval: approval!, editStep, editRecord, stored, resume };
}

type World = Awaited<ReturnType<typeof world>>;

/** The public seams a decision is recorded through. */
const seams: Record<string, (w: World, approved: boolean) => Promise<void>> = {
  recordDecisions: async (w, approved) => { await recordDecisions(w.session(), [{ approvalId: w.approval, approved, reason: null }]); },
  decide: async (w, approved) => { await w.runtime.decide(w.session(), w.approval, approved); },
  streamDecision: async (w, approved) => {
    const steps = w.runtime.streamDecision(w.session(), [{ approvalId: w.approval, approved, reason: null }]);
    for (;;) if ((await steps.next()).done === true) break;
  },
};

/** Each way the step's offer can stop matching the step after it parked. */
const changes: Record<string, (w: World) => Promise<void>> = {
  'its call\'s arguments changed': (w) => w.editStep((message) => { (message.tool_calls as JsonObject[])[0]!.arguments = { city: 'Lyon' }; }),
  'its call\'s tool changed': (w) => w.editStep((message) => { (message.tool_calls as JsonObject[])[0]!.name = 'bravo'; }),
  'its offered tool names changed': (w) => w.editStep((message) => { message.harness_tool_names = ['alpha']; }),
  'its park mark is not the run record\'s': (w) => w.editStep((message) => { message.harness_park_mark = 'f'.repeat(32); }),
  'the run record\'s park mark is not the step\'s': (w) => w.editRecord((entry) => { entry.park_mark = 'e'.repeat(32); }),
  'the mode no longer offers its tool': async (w) => { w.withdrawn.add('alpha'); },
};

describe('an approval is checked against its step\'s offer when it is recorded', () => {
  for (const [seam, decide] of Object.entries(seams)) {
    for (const [change, apply] of Object.entries(changes)) {
      it(`${seam}: an approval is refused when ${change}, and nothing is recorded`, async () => {
        const w = await world();
        await apply(w);
        const before = await w.stored();

        const refused = await decide(w, true).then(() => null, (error: unknown) => error);

        expect(refused).toMatchObject({ code: 'offer_probe_required' });
        expect(await w.stored()).toBe(before);
        expect(pendingApprovalIds(await w.session().thread().readerRows())).toEqual([w.approval]);
        expect(w.ran).toEqual({ alpha: 0, bravo: 0 });
      });

      it(`${seam}: a denial is recorded when ${change}, and nothing runs`, async () => {
        const w = await world();
        await apply(w);

        // The step stream resumes at once: the resume's own check of the step
        // may refuse it, after the denial is recorded.
        await decide(w, false).catch((error: unknown) => {
          if (seam !== 'streamDecision') throw error;
          expect(error).toMatchObject({ code: 'offer_probe_required' });
        });

        expect(pendingApprovalIds(await w.session().thread().readerRows())).toEqual([]);
        await w.resume();
        expect(w.ran).toEqual({ alpha: 0, bravo: 0 });
      });
    }

    it(`${seam}: control: an approval of an unchanged step is recorded and runs`, async () => {
      const w = await world();

      await decide(w, true);
      if (seam !== 'streamDecision') expect(await w.resume()).toBeNull();

      expect(w.ran).toEqual({ alpha: 1, bravo: 0 });
    });
  }
});

describe('the offer is checked again when the run resumes', () => {
  for (const [change, apply] of Object.entries(changes)) {
    it(`an approval recorded before ${change} runs nothing`, async () => {
      const w = await world();
      await seams.recordDecisions!(w, true);
      await apply(w);

      await w.resume();

      expect(w.ran).toEqual({ alpha: 0, bravo: 0 });
    });
  }

  for (const seam of ['recordDecisions', 'decide'] as const) {
    it(`${seam}: an approval recorded before its offered tool names changed (its tool still named) is refused at the resume`, async () => {
      const w = await world();
      await seams[seam]!(w, true);
      await changes['its offered tool names changed']!(w);

      expect(await w.resume()).toMatchObject({ code: 'offer_probe_required', message: OFFER_UNVERIFIABLE });
      expect(w.ran).toEqual({ alpha: 0, bravo: 0 });
    });
  }
});
