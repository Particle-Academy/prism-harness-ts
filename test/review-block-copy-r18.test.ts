import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AgentRuntime, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordApproval,
  type Durability, type JsonObject, type LlmRequest, type LlmResponse, type Session } from '../src/index.js';
import { parkAsRuntime } from './support/run-own-rows.js';

// G-472 review BLOCK (R18 TS #118 at fff4947), from the independent review probes: F3 (a host copy of an OPEN parked step supersedes nothing: the original stays parked, its approval resolves, it runs once) and F4 (a malformed call's result args are {}).
// Oracle: the LlmRequest the fake client receives and the rows the store holds. Offline.
const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });
class Store extends MemorySessionStore { constructor(private readonly kind: Durability) { super(); } override durability(): Durability { return this.kind; } }

function rig(opts: { gated?: string[]; tools?: string[]; register?: string[] } = {}) {
  const ran: string[] = []; const requests: LlmRequest[] = []; const queue: LlmResponse[] = [];
  const tools = new ToolRegistry();
  const reg = (t: string) => tools.register({ name: t, handle: async (args: JsonObject) => { ran.push(`${t}:${JSON.stringify(args)}`); return `${t}-ok`; } });
  for (const t of opts.register ?? ['echo', 'free']) reg(t);
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: opts.tools ?? ['echo', 'free'], max_steps: 6, requires_approval: opts.gated ?? ['echo'] } } }),
    tools,
    client: async (r: LlmRequest) => { requests.push(JSON.parse(JSON.stringify(r)) as LlmRequest); return queue.shift() ?? { text: 'Done.', finishReason: 'stop' }; },
  } as ConstructorParameters<typeof AgentRuntime>[0]);
  const d = new Store('durable'), e = new Store('volatile');
  const harness = new PrismHarness({ drivers: { e: () => e, d: () => d }, stores: { ephemeral: 'e', durable: 'd' }, runtime });
  const session = (): Session => harness.for({ type: 'User', id: 1 }).session('c') as unknown as Session;
  return { ran, requests, queue, runtime, session, tools, reg, d };
}
const rows = async (s: Session): Promise<JsonObject[]> => (await s.thread().messages()).map(({ message }) => message);
const outcomes = async (s: Session, id: string): Promise<string[]> => (await rows(s)).flatMap((r) => (r.type === 'tool_result' ? r.tool_results as JsonObject[] : [])).filter((e) => e.tool_call_id === id).map((e) => String(e.result));
const errCode = (e: unknown) => String((e as { code?: string }).code ?? (e as Error).message);

/** Every provider-facing id in a request, as the client receives it: tool call ids, output_items ids/call_ids, content_blocks ids. */
function duplicateIds(r: LlmRequest): string[] {
  const seen = new Map<string, number>();
  const add = (v: unknown) => { if (typeof v === 'string' && v !== '') seen.set(v, (seen.get(v) ?? 0) + 1); };
  for (const m of r.messages as JsonObject[]) {
    if (m.type !== 'assistant') continue;
    for (const c of (m.tool_calls as JsonObject[] | undefined) ?? []) add(c.id);
    const ac = (m.additional_content ?? {}) as JsonObject;
    for (const it of (ac.output_items as JsonObject[] | undefined) ?? []) { add(it.id); if (it.call_id !== undefined && it.call_id !== it.id) add(`call_id:${String(it.call_id)}`); }
    for (const b of (ac.content_blocks as JsonObject[] | undefined) ?? []) add(b.id);
  }
  return [...seen].filter(([, n]) => n > 1).map(([k]) => k);
}
/** Every tool call in a request that is not answered by exactly one result in the row right after it. */
function badlyAnswered(r: LlmRequest): string[] {
  const msgs = r.messages as JsonObject[]; const bad: string[] = [];
  msgs.forEach((m, i) => {
    if (m.type !== 'assistant') return;
    for (const c of (m.tool_calls as JsonObject[] | undefined) ?? []) {
      const next = msgs[i + 1];
      const n = next?.type === 'tool_result' ? (next.tool_results as JsonObject[]).filter((e) => e.tool_call_id === c.id).length : 0;
      if (n !== 1) bad.push(`${String(c.id)}@${i}:${n}`);
    }
  });
  return bad;
}

const FC = (id: string, callId: string) => ({ output_items: [{ type: 'reasoning', id: `rs_${id}` }, { type: 'function_call', id, call_id: callId }] });

describe('G-472 review F3/F4: copies and malformed calls', () => {
  const variants: [string, unknown][] = [
    ['key order', { b: 2, a: 1 }],
    ['string, whitespace + key order', '{ "b" : 2,\n "a":1 }'],
    ['string, unicode-escaped key', '{"a":1,"\\u0062":2}'],
  ];
  for (const state of ['answered', 'open'] as const) {
    for (const [label, args] of variants) {
      it(`F3 ${state}: host copy (${label}) with its own approval + provider items is never sent and runs nothing extra`, async () => {
        const r = rig();
        r.queue.push({ text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'c1', name: 'echo', arguments: { a: 1, b: 2 } }], additionalContent: FC('fc_1', 'c1') as JsonObject });
        const parked = await r.runtime.send(r.session(), 'go');
        if (state === 'answered') { await recordApproval(r.session(), parked.pendingApprovals[0]!.id, true); await r.runtime.send(r.session(), ''); }
        await r.session().thread().record([{ type: 'assistant', content: '', tool_calls: [{ id: 'c1', name: 'echo', arguments: args as JsonObject }],
          additional_content: FC('fc_1', 'c1'), tool_approval_requests: [{ approval_id: 'apr_copy', tool_call_id: 'c1', arguments_format: 1 }] }]);
        const copyDecision = await recordApproval(r.session(), 'apr_copy', true).then(() => 'accepted', errCode);
        // The copy supersedes nothing (F3): the original's approval is still pending, and resolves.
        if (state === 'open') await recordApproval(r.session(), parked.pendingApprovals[0]!.id, true);
        const resumed = await r.runtime.send(r.session(), '').then((x) => x.finishReason, errCode);
        await r.runtime.send(r.session(), 'again').catch(() => undefined);
        const dups = r.requests.map(duplicateIds); const bad = r.requests.map(badlyAnswered);
        expect(copyDecision).not.toBe('accepted');
        expect(dups.flat()).toEqual([]);
        expect(bad.flat()).toEqual([]);
        expect(r.ran).toEqual(['echo:{"a":1,"b":2}']);
      });
    }
  }

  it('F4: a parked malformed call, gated and approved, never runs, and its result entry holds {} as its args (never the recorded text spread into an object)', async () => {
    const r = rig();
    await parkAsRuntime(r.session(), [{ type: 'user', content: 'q' }, { type: 'assistant', content: '', tool_calls: [{ id: 'h1', name: 'echo', arguments: 'SECRET{x' }],
      tool_approval_requests: [{ approval_id: 'apr_h', tool_call_id: 'h1', arguments_format: 1 }] }], ['echo']);
    await recordApproval(r.session(), 'apr_h', true);
    await r.runtime.send(r.session(), '').catch(() => undefined);
    await r.runtime.send(r.session(), 'next').catch(() => undefined);
    const results = (await rows(r.session())).filter((x) => x.type === 'tool_result').flatMap((x) => x.tool_results as JsonObject[]);
    expect(r.ran).toEqual([]);
    expect(results.filter((entry) => entry.tool_call_id === 'h1').map((entry) => entry.args)).toEqual([{}]);
    expect(JSON.stringify(results).includes('SECRET')).toBe(false);
    expect(JSON.stringify(r.requests).includes('SECRET')).toBe(false);
  });
});
