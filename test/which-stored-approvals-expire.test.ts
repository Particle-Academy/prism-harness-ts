import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { AgentRuntime, HarnessEvents, MemorySessionStore, ModeRegistry, PrismHarness, ToolRegistry, recordApproval, type HarnessEvent, type JsonObject, type JsonValue, type LlmRequest, type LlmResponse, type RunStep } from '../src/index.js';
import { argsDigest, canonicalJson } from '../src/older-step-calls.js';
import { usableArguments } from '../src/tool-arguments.js';

// Stored chats with a call that waits for a person. Judged
// at what ran, what the application and the model are told, and what goes out.
// Offline.

class Durable extends MemorySessionStore {
  override durability(): 'durable' { return 'durable'; }
}

const EXPIRED = 'Not run: the approval for pay has expired. Call the tool again if it is still needed, and the person will be asked to approve it again.';
const EMPTY: JsonObject = { id: '', name: '', arguments: {}, result_id: null, reasoning_id: null, reasoning_summary: null };
const call = (id: string, to: string): JsonObject => ({ ...EMPTY, id, name: 'pay', arguments: { to } });
const use = (id: string, to: string, type = 'tool_use'): JsonObject => ({ type, id, name: 'pay', input: { to } });
const FALLBACK: JsonObject = { type: 'fallback' };
const TEXT: JsonObject = { type: 'text', text: 'hi' };
const FOUND: JsonObject = { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] };

/** A thread the harness stored: one step with `calls`, a question for each that has a name, and `blocks` as its content. */
async function open(calls: JsonObject[], blocks: JsonObject[] | null, reply?: LlmResponse, stored: { by?: 'harness' | 'other'; asks?: boolean; yes?: ('harness' | 'other')[] } = {}) {
  const events: HarnessEvent[] = [];
  const emitter = new HarnessEvents();
  emitter.listen((event) => { events.push(event); });
  const ran: string[] = [];
  const requests: LlmRequest[] = [];
  const steps: RunStep[] = [];
  const durable = new Durable();
  const session = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => durable }, stores: { ephemeral: 'm', durable: 'd' } }).for({ type: 'User', id: 1 }).session('model');
  const agent = new AgentRuntime({
    events: emitter,
    client: async (request: LlmRequest): Promise<LlmResponse> => { requests.push(JSON.parse(JSON.stringify(request)) as LlmRequest); return requests.length === 1 && reply !== undefined ? reply : { text: 'done', finishReason: 'stop' }; },
    tools: new ToolRegistry().register({ name: 'pay', handle: (args) => { ran.push(String(args.to)); return `paid ${String(args.to)}`; } }),
    modes: new ModeRegistry({ default: 'o', modes: { o: { system_prompt: 'S', tools: ['pay'], max_steps: 8, requires_approval: stored.asks === false ? [] : ['pay'] } } }),
  });
  const asked = calls.filter((one) => one.name !== '');
  const rows: JsonObject[] = [
    { type: 'user', content: 'go' },
    { type: 'assistant', content: 'hi', tool_calls: calls, additional_content: blocks === null ? {} : { content_blocks: blocks, stop_reason: 'end_turn' }, tool_approval_requests: asked.map((one) => ({ approval_id: `apr_${String(one.id)}`, tool_call_id: one.id!, arguments_format: 1 })), harness_tool_names: ['pay'] },
  ];
  const by = [stored.by ?? 'harness', stored.by ?? 'harness', ...(stored.yes ?? [])];
  for (const _ of stored.yes ?? []) rows.push({ type: 'tool_result', tool_results: [], tool_approval_responses: asked.map((one) => ({ approval_id: `apr_${String(one.id)}`, approved: true, reason: null })) });
  await durable.put(`${session.key()}:thread`, { messages: rows.map((message, at) => ({ position: at + 1, message, recorded_at: '2026-01-01T00:00:00.000Z', run_id: 'run_1', ...(by[at] === 'harness' ? { harness: true } : {}) })) as unknown as JsonValue[] });
  const turn = async (prompt: string): Promise<void> => {
    const run = agent.streamSteps(session, prompt);
    for (;;) { const next = await run.next(); if (next.done === true) return; steps.push(next.value); }
  };
  const decide = async (approved: boolean): Promise<void> => { for (const one of asked) await recordApproval(session, `apr_${String(one.id)}`, approved); };
  const questions = async (): Promise<string[]> => (await session.thread().messages()).flatMap(({ message }) => (message.type === 'assistant' ? message.tool_approval_requests as JsonObject[] : [])).map((one) => one.approval_id as string);
  /** The stored step as the last request has it, and what it says of each call. */
  const sent = (): { content: JsonValue; results: [JsonValue, JsonValue][] } => {
    const messages = requests.at(-1)!.messages as unknown as JsonObject[];
    const at = messages.findIndex((row) => row.type === 'assistant' && (row.tool_calls as JsonObject[]).length > 0);
    return { content: messages[at]!.additional_content!, results: (messages[at + 1]!.tool_results as JsonObject[]).filter((one) => one.tool_name !== '').map((one) => [one.tool_call_id!, one.result!]) };
  };
  return { events, session, ran, requests, steps, turn, decide, questions, sent };
}

describe('a yes for a waiting call the stored reply does not show as one for the application', () => {
  it.each<[string, JsonObject[], JsonObject[]]>([
    ['two calls', [call('toolu_1', 'ALICE'), call('toolu_2', 'BOB')], [FALLBACK, TEXT]],
    ['one call', [call('toolu_1', 'ALICE')], [FALLBACK, TEXT]],
    ['the content shows another call only', [call('toolu_1', 'ALICE')], [FALLBACK, use('toolu_2', 'BOB')]],
  ])('%s: none runs, the application and the model are told why, and the chat goes on', async (_label, calls, blocks) => {
    const p = await open(calls, blocks);
    await p.decide(true);
    for (const prompt of ['', 'next']) {
      await p.turn(prompt);
      expect(p.ran).toEqual([]);
      expect(p.sent().results).toEqual(calls.map((one) => [one.id, EXPIRED]));
      expect(p.sent().content).not.toHaveProperty('content_blocks');
    }
    // The same step as for every other call that did not run.
    const told = p.steps.filter((step) => step.type === 'tool_result');
    expect(told).toMatchObject(calls.map((one) => ({ toolCallId: one.id, ok: false, error: { code: 'approval_denied', message: EXPIRED } })));
    // Reported where an expired approval is, once for each call.
    expect(p.events.filter((event) => event.type === 'tool_approval_expired')).toMatchObject(calls.map(() => ({ tool: 'pay', decidedBy: 'policy', argsDigest: expect.stringMatching(/^sha256:[0-9a-f]{64}$/) })));
  });

  it('the model calls again: the person is asked anew, the earlier yes is not used for it, and it runs after a yes of its own', async () => {
    const p = await open([call('toolu_1', 'ALICE')], [FALLBACK, TEXT], { text: '', finishReason: 'tool_calls', toolCalls: [{ id: 'toolu_9', name: 'pay', arguments: { to: 'ALICE' } }] });
    await p.decide(true);
    await p.turn('');
    expect(p.ran).toEqual([]);
    const [earlier, own] = await p.questions();
    expect(own).toEqual(expect.any(String));
    expect(own).not.toBe(earlier);
    await recordApproval(p.session, own!, true);
    for (const prompt of ['', 'next']) {
      await p.turn(prompt);
      expect(p.ran).toEqual(['ALICE']);
    }
  });

  it('a no reads as a no', async () => {
    const p = await open([call('toolu_1', 'ALICE')], [FALLBACK, TEXT]);
    await p.decide(false);
    await p.turn('');
    expect(p.ran).toEqual([]);
    expect(p.sent().results).toEqual([['toolu_1', 'User denied tool execution']]);
  });
});

describe('a yes for any other waiting call', () => {
  it.each<[string, JsonObject[], JsonObject[] | null]>([
    ['its block is there after the switch', [call('toolu_2', 'BOB')], [FALLBACK, TEXT, use('toolu_2', 'BOB')]],
    ['no switch', [call('toolu_2', 'BOB')], [TEXT]],
    ['no provider content', [call('toolu_2', 'BOB')], null],
    ['no switch, beside a tool the provider ran', [call('toolu_2', 'BOB')], [use('srvtoolu_1', 'x', 'server_tool_use'), FOUND, TEXT]],
    ['a call that holds nothing before it', [EMPTY, call('toolu_2', 'BOB')], null],
  ])('%s: it runs', async (_label, calls, blocks) => {
    const p = await open(calls, blocks);
    await p.decide(true);
    for (const prompt of ['', 'next']) {
      await p.turn(prompt);
      expect(p.ran).toEqual(['BOB']);
      expect(p.sent().results).toEqual([['toolu_2', 'paid BOB']]);
    }
    if (blocks !== null) expect(p.sent().content).toMatchObject({ content_blocks: blocks });
  });
});

describe('a yes for a waiting call of a stored step without provider content', () => {
  it.each<[string, JsonObject[], string[]]>([
    ['an Anthropic call before a call that holds nothing', [call('toolu_1', 'ALICE'), EMPTY], []],
    ['one before it and one after it', [call('toolu_1', 'ALICE'), EMPTY, call('toolu_2', 'BOB')], ['BOB']],
    ['an id of a tool the provider runs', [call('srvtoolu_1', 'ALICE'), EMPTY], []],
    ['an id of a tool the provider runs, after a call that holds nothing', [EMPTY, call('srvtoolu_1', 'ALICE')], []],
    ['an id of a tool of an MCP server', [call('mcptoolu_1', 'ALICE'), EMPTY], []],
    ['an id of a tool the provider runs, then a call for the application', [call('srvtoolu_1', 'ALICE'), EMPTY, call('toolu_2', 'BOB')], ['BOB']],
    ['another provider, a call before one that holds nothing', [call('call_1', 'ALICE'), EMPTY], ['ALICE']],
    ['Anthropic, one call', [call('toolu_1', 'ALICE')], ['ALICE']],
    ['Anthropic, two calls', [call('toolu_1', 'ALICE'), call('toolu_2', 'BOB')], ['ALICE', 'BOB']],
  ])('%s', async (_label, calls, ran) => {
    const p = await open(calls, null);
    await p.decide(true);
    for (const prompt of ['', 'next']) {
      await p.turn(prompt);
      expect(p.ran).toEqual(ran);
      expect(p.sent().results).toEqual(calls.filter((one) => one.name !== '').map((one) => { const to = (one.arguments as JsonObject).to as string; return [one.id, ran.includes(to) ? `paid ${to}` : EXPIRED]; }));
    }
  });
});

describe('what the model reads of a call whose approval expired', () => {
  it.each<[string, Parameters<typeof open>[3], boolean]>([
    ['a step the harness stored', { yes: ['harness'] }, false],
    ['a step the harness stored, the mode asks nobody now', { yes: ['harness'], asks: false }, false],
    ['a step without the mark of the harness', { by: 'other', yes: ['harness'] }, false],
    ['a step without the mark of the harness, the mode asks nobody now', { by: 'other', yes: ['harness'], asks: false }, true],
    ['a step and an earlier yes without the mark of the harness', { by: 'other', yes: ['other', 'harness'] }, true],
  ])('%s', async (_label, stored, mayHaveRun) => {
    const p = await open([call('toolu_1', 'ALICE'), EMPTY], null, undefined, stored);
    for (const prompt of ['', 'next']) {
      await p.turn(prompt);
      expect(p.ran).toEqual([]);
      expect(p.sent().results).toEqual([['toolu_1', mayHaveRun ? expect.stringMatching(/, it may have run$/) : EXPIRED]]);
    }
  });
});

describe('the digest of the arguments of a call', () => {
  const examples = JSON.parse(readFileSync(new URL('./fixtures/arguments-digests.json', import.meta.url), 'utf8')) as { name: string; text: string; canonical: string | null; digest: string | null }[];
  it.each(examples.map((one) => [one.name, one] as const))('%s', (_name, { text, canonical, digest }) => {
    const args = usableArguments(text);
    expect(args === null ? [null, null] : [canonicalJson(args), argsDigest(args)]).toEqual([canonical, digest]);
  });
});
