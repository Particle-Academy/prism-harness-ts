import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type LlmToolCall,
  type Session,
} from '../src/index.js';

// Property tests for the receipt refusal and for recovery, over generated
// steps whose ids come from a small pool (so repeats and the empty id are
// common), with and without result ids, gated and ungated. The oracle is a
// small independent model that only counts ids; every check reads what ran,
// the bytes the store holds, and the bytes each request carried.
//
// Deterministic: a fixed base seed. PRISM_PROPERTY_EXAMPLES sets the count,
// PRISM_PROPERTY_BASE_SEED the base; a failure prints the seed and the case.

const EXAMPLES = Number(process.env.PRISM_PROPERTY_EXAMPLES ?? 200);
const BASE = Number(process.env.PRISM_PROPERTY_BASE_SEED ?? 0x0114);
if (!Number.isSafeInteger(EXAMPLES) || EXAMPLES < 1 || !Number.isSafeInteger(BASE) || BASE < 0) throw new Error('PRISM_PROPERTY_EXAMPLES / PRISM_PROPERTY_BASE_SEED must be whole numbers.');

class Rng {
  #state: number;
  constructor(seed: number) { this.#state = seed >>> 0; }
  next(): number {
    this.#state = (this.#state + 0x6d2b79f5) >>> 0;
    let t = this.#state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  int(lo: number, hi: number): number { return lo + Math.floor(this.next() * (hi - lo + 1)); }
  pick<T>(items: readonly T[]): T { return items[this.int(0, items.length - 1)]!; }
}

class Durable extends MemorySessionStore {
  readonly writes: string[] = [];
  override durability(): 'durable' { return 'durable'; }
  override async put(key: string, payload: JsonObject, ttl: number | null = null): Promise<void> {
    this.writes.push(JSON.stringify(payload));
    await super.put(key, payload, ttl);
  }
}

type Gen = { id: string; resultId: string | null; tool: 'echo' | 'free'; n: number };

const IDS = ['a', 'b', ''];
const RESULT_IDS = [null, null, 'r1', 'r2'];

function calls(rng: Rng, base: number): Gen[] {
  return Array.from({ length: rng.int(1, 4) }, (_v, i) => ({ id: rng.pick(IDS), resultId: rng.pick(RESULT_IDS), tool: rng.pick(['echo', 'free'] as const), n: base + i }));
}

/** The oracle: whether any id, or any non-null result id, occurs twice. */
function repeats(step: Gen[]): boolean {
  const count = (values: string[]): boolean => values.some((value, at) => values.indexOf(value) !== at);
  return count(step.map((call) => call.id)) || count(step.flatMap((call) => (call.resultId === null ? [] : [call.resultId])));
}

function rig(replies: LlmResponse[]): { session: Session; agent: AgentRuntime; store: Durable; ran: number[]; requests: string[] } {
  const store = new Durable();
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => store }, stores: { ephemeral: 'm', durable: 'd' } });
  const session = harness.for({ type: 'User', id: 1 }).session('prop');
  const ran: number[] = [];
  const requests: string[] = [];
  const tools = new ToolRegistry()
    .register({ name: 'echo', handle: (args: JsonObject) => { ran.push(Number(args.n)); return 'ok'; } })
    .register({ name: 'free', handle: (args: JsonObject) => { ran.push(Number(args.n)); return 'ok'; } });
  const modes = new ModeRegistry({ default: 'g', modes: { g: { system_prompt: 'S.', tools: ['echo', 'free'], max_steps: 8, requires_approval: ['echo'] } } });
  const client = async (request: LlmRequest): Promise<LlmResponse> => {
    requests.push(JSON.stringify(request.messages));
    return replies[requests.length - 1] ?? { text: 'done', finishReason: 'stop' };
  };
  return { session, agent: new AgentRuntime({ client, modes, tools }), store, ran, requests };
}

const toCall = (call: Gen): LlmToolCall => ({ id: call.id, name: call.tool, arguments: { n: call.n }, ...(call.resultId === null ? {} : { resultId: call.resultId }) });

function report(seed: number, kase: unknown, error: unknown): Error {
  return new Error(`Property failed at seed ${seed}: ${error instanceof Error ? error.message : String(error)}\nCase: ${JSON.stringify(kase)}`);
}

describe('property: a received step whose ids repeat is refused before anything of it is stored or run', () => {
  it(`holds for ${EXAMPLES} examples from base seed ${BASE}`, async () => {
    for (let i = 0; i < EXAMPLES; i += 1) {
      const seed = (BASE + i * 0x9e3779b1) >>> 0;
      const rng = new Rng(seed);
      // A step of ungated calls first (it runs at once, so the turn goes on), then the generated step.
      const first = calls(rng, 100).map((call, at) => ({ ...call, tool: 'free' as const, id: `f${at}`, resultId: null }));
      const step = calls(rng, 200);
      const kase = { first, step };
      try {
        const r = rig([
          { text: '', finishReason: 'tool_calls', toolCalls: first.map(toCall) },
          { text: '', finishReason: 'tool_calls', toolCalls: step.map(toCall) },
        ]);
        const outcome = await r.agent.send(r.session, 'go').then(() => null, (e: unknown) => e);
        const stored = r.store.writes.filter((bytes) => bytes.includes('"messages"')).at(-1) ?? '';
        expect(r.ran.filter((n) => n < 200)).toEqual(first.map((call) => call.n));
        if (repeats(step)) {
          expect((outcome as { code?: string } | null)?.code).toBe('duplicate_tool_call_id');
          expect(r.ran.filter((n) => n >= 200)).toEqual([]);
          for (const call of step) expect(stored).not.toContain(`"n":${call.n}`);
          const next = await r.agent.send(r.session, 'next');
          expect(next.finishReason).toBe('stop');
          expect(r.ran.filter((n) => n >= 200)).toEqual([]);
        } else {
          expect((outcome as { code?: string } | null)?.code).not.toBe('duplicate_tool_call_id');
          expect(r.ran.filter((n) => n >= 200).sort()).toEqual(step.filter((call) => call.tool === 'free').map((call) => call.n).sort());
          for (const call of step) expect(stored).toContain(`"n":${call.n}`);
        }
      } catch (error) {
        throw report(seed, kase, error);
      }
    }
  });
});

describe('property: recovery marks exactly the stored steps whose ids repeat; none of them is sent or run again', () => {
  it(`holds for ${EXAMPLES} examples from base seed ${BASE}`, async () => {
    for (let i = 0; i < EXAMPLES; i += 1) {
      const seed = (BASE + 0x5bd1e995 + i * 0x9e3779b1) >>> 0;
      const rng = new Rng(seed);
      // Steps as rows a store already holds: each with its own unique token in
      // its ids, so what a request carries can be told apart by step.
      const steps = Array.from({ length: rng.int(1, 4) }, (_v, s) => calls(rng, 300 + 10 * s).map((call) => ({
        ...call, id: `s${s}_${call.id}`, resultId: call.resultId === null ? null : `s${s}_${call.resultId}`,
      })));
      const kase = { steps };
      try {
        const r = rig([]);
        const rows: JsonObject[] = [];
        steps.forEach((step, s) => {
          rows.push({ type: 'user', content: `u${s}` });
          rows.push({
            type: 'assistant', content: '', additional_content: {}, harness_tool_names: ['echo', 'free'],
            tool_calls: step.map((call) => ({ id: call.id, name: call.tool, arguments: { n: call.n }, result_id: call.resultId, reasoning_id: null, reasoning_summary: null })),
            tool_approval_requests: step.flatMap((call, at) => (call.tool === 'echo' ? [{ approval_id: `apr_${s}_${at}`, tool_call_id: call.id, arguments_format: 1 }] : [])),
          });
          rows.push({
            type: 'tool_result', tool_approval_responses: [],
            tool_results: step.filter((call) => call.tool === 'free').map((call) => ({ tool_call_id: call.id, tool_name: call.tool, args: { n: call.n }, result: 'ok', tool_call_result_id: call.resultId, artifacts: [] })),
          });
        });
        await r.session.thread().record(rows);
        const positionOf = (s: number): number => 3 * s + 2;
        const expected = steps.flatMap((step, s) => (repeats(step) ? [positionOf(s)] : []));

        const before = r.store.writes.length;
        const dry = await r.agent.recoverRepeatedIdSteps(r.session, { dryRun: true });
        expect(r.store.writes.length).toBe(before);
        const marked = await r.agent.recoverRepeatedIdSteps(r.session);
        expect(marked).toEqual(dry);
        expect(marked.map((step) => step.position)).toEqual(expected);
        const settled = r.store.writes.at(-1);
        expect(await r.agent.recoverRepeatedIdSteps(r.session)).toEqual([]);
        expect(r.store.writes.at(-1)).toBe(settled);

        await r.agent.send(r.session, 'next');
        const sent = r.requests.at(-1)!;
        steps.forEach((step, s) => {
          for (const call of step) {
            if (expected.includes(positionOf(s))) expect(sent).not.toContain(`"n":${call.n}`);
          }
        });
        expect(sent).not.toContain('recovered_unreplayable');
        expect(r.ran).toEqual([]);
      } catch (error) {
        throw report(seed, kase, error);
      }
    }
  });
});
