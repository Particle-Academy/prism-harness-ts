import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { JsonObject } from '../src/index.js';
import { resultsInCallOrder } from '../src/thread-rows.js';
import { withWireIds } from '../src/wire-ids.js';

/** A step's results put in call order (the replay's rule), then the wire ids. */
const sentRows = (rows: JsonObject[]): JsonObject[] => withWireIds(resultsInCallOrder(rows));

/**
 * The shared wire-id vectors (prism-parity tools/harness-wire-ids, vendored
 * byte for byte): each vector's messages as harness view rows, through the
 * request view's wire-id pass, read back as what is sent. Output only: the
 * ids each request sends, never how they are computed.
 */

const FILE = new URL('./fixtures/harness-wire-id-vectors.json', import.meta.url);
// prism-parity 4f700c9, line endings as LF. The `responses`
// and `mistral` sections are core's (raw provider items), not the request view's.
const PINNED = '75d28fe84922fe2e9b8397c900ff05ca9159e799f97141ceae9c0236f581238b';

interface Call { id: string; name?: string; arguments?: JsonObject; call_id?: string }
interface Message { role: 'user' | 'assistant' | 'tool_results'; content?: string; tool_calls?: Call[]; content_blocks?: JsonObject[]; output_items?: JsonObject[]; results?: { id: string; name?: string; arguments?: JsonObject; call_id?: string; content: string }[] }
interface Vector { id: string; messages: Message[]; expected: { sent?: JsonObject[]; refused?: string } }

const text = readFileSync(FILE, 'utf8');
const vectors = JSON.parse(text) as { rule: string; vectors: Vector[]; core: { vectors: CoreVector[] } };

interface CoreVector { id: string; provider: string; messages: Message[]; expected: { refused?: string; messages?: { role: string; content: JsonObject[] }[] } }

/**
 * The core vectors the request view can hold: Anthropic and OpenAI chat
 * messages of plain tool calls and results (no stored provider blocks or
 * items, no call_id, every id given and every argument a map). Their
 * expected body is read back as its tool call and tool result ids, in order.
 */
const plain = vectors.core.vectors.filter((vector) => ['anthropic', 'openai-chat'].includes(vector.provider)
  && vector.messages.every((message) => ['user', 'assistant', 'tool_results'].includes(message.role)
    && message.content_blocks === undefined
    && (message.tool_calls ?? []).every((call) => typeof call.id === 'string' && call.id !== '' && call.call_id === undefined && (call.arguments === undefined || (typeof call.arguments === 'object' && !Array.isArray(call.arguments))))
    && (message.results ?? []).every((result) => typeof result.id === 'string' && result.id !== '')));

/**
 * And the refused vectors whose stored provider content (a `tool_use` block,
 * a Responses `function_call` item) holds no call: the request view keeps
 * such content in the row's additional content.
 */
const STORED_NO_CALL = [
  'core-stored-block-without-call-repeats-id-contradiction-later-step',
  'core-stored-block-without-call-repeats-id-contradiction-own-step',
  'core-stored-item-without-call-repeats-call-id-contradiction',
];
/**
 * And the Responses vectors where a call with no call_id is sent under its
 * own id as its call_id, which another call names. (A stored item with no
 * call_id and no call is refused by core as an invalid id, a code the
 * request view does not have.)
 */
const CALL_ID_FALLBACK = [
  'core-responses-call-id-falls-back-to-id-contradiction',
  'core-responses-call-id-falls-back-to-id-contradiction-reversed',
];
const viewable = [...plain, ...vectors.core.vectors.filter((vector) => STORED_NO_CALL.includes(vector.id) || CALL_ID_FALLBACK.includes(vector.id))];

/** Vector messages as the rows the request view holds. A Responses result names its call by call_id. */
function rowsOf(messages: readonly Message[]): JsonObject[] {
  let latest: Call[] = [];
  return messages.map((message) => {
    if (message.role === 'user') return { type: 'user', content: message.content ?? '' } as JsonObject;
    if (message.role === 'assistant') {
      const calls = message.tool_calls ?? [];
      if (calls.length > 0) latest = calls;
      return {
        type: 'assistant',
        content: '',
        tool_calls: calls.map((call) => ({ id: call.id, name: call.name ?? 'weather', arguments: call.arguments ?? {}, result_id: call.call_id ?? null, reasoning_id: null, reasoning_summary: null })),
        additional_content: {
          ...(message.content_blocks === undefined ? {} : { content_blocks: message.content_blocks }),
          ...(message.output_items === undefined ? {} : { output_items: message.output_items }),
        },
        tool_approval_requests: [],
      } as JsonObject;
    }
    return {
      type: 'tool_result',
      tool_results: (message.results ?? []).map((result) => {
        // A core result carries its Responses call_id beside its id.
        if (result.call_id !== undefined) return { tool_call_id: result.id, ...(result.name === undefined ? {} : { tool_name: result.name }), args: result.arguments ?? {}, result: result.content, tool_call_result_id: result.call_id, artifacts: [] };
        const responses = latest.find((call) => call.call_id === result.id);
        // A result's tool name as the vector gives it; none given reads as no name.
        return { tool_call_id: responses?.id ?? result.id, ...(result.name === undefined ? {} : { tool_name: result.name }), args: result.arguments ?? {}, result: result.content, tool_call_result_id: responses === undefined ? null : result.id, artifacts: [] };
      }),
      tool_approval_responses: [],
    } as JsonObject;
  });
}

/** View rows read back in the vectors' sent shape. */
function sentOf(rows: readonly JsonObject[], messages: readonly Message[]): JsonObject[] {
  return rows.map((row, index) => {
    if (row.type === 'assistant') {
      const out: JsonObject = { role: 'assistant', tool_calls: (row.tool_calls as JsonObject[]).map((call) => (call.result_id === null ? { id: call.id } : { id: call.id, call_id: call.result_id })) };
      if (messages[index]!.content_blocks !== undefined) {
        out.content_blocks = ((row.additional_content as JsonObject).content_blocks as JsonObject[]).map((block) => ({ id: block.id }));
      }
      return out;
    }
    return {
      role: 'tool_results',
      results: (row.tool_results as JsonObject[]).map((result) => (result.tool_call_result_id === null
        ? { id: result.tool_call_id, content: result.result }
        : { id: result.tool_call_id, call_id: result.tool_call_result_id, content: result.result })),
    };
  });
}

describe('the shared wire-id vectors', () => {
  it('are the vendored file, byte for byte', () => {
    expect(createHash('sha256').update(text.replace(/\r\n/g, '\n'), 'utf8').digest('hex')).toBe(PINNED);
  });

  it.each(vectors.vectors.map((vector) => [vector.id, vector] as const))('%s', (_id, vector) => {
    const rows = rowsOf(vector.messages);
    if (vector.expected.refused !== undefined) {
      expect(() => sentRows(rows)).toThrow(expect.objectContaining({ code: vector.expected.refused }));
      return;
    }
    const before = JSON.stringify(rows);
    expect(sentOf(sentRows(rows), vector.messages)).toEqual(vector.expected.sent);
    // The rows the pass was given are never changed.
    expect(JSON.stringify(rows)).toBe(before);
  });
});

/** What a request sends, as its tool call ids and its results' ids and text, in order. */
function idsSent(rows: readonly JsonObject[]): string[][] {
  return rows.flatMap((row) => {
    if (row.type === 'assistant') return (row.tool_calls as JsonObject[]).map((call) => ['call', call.id as string]);
    if (row.type === 'tool_result') return (row.tool_results as JsonObject[]).map((result) => ['result', result.tool_call_id as string, result.result as string]);
    return [];
  });
}

/** The same, read from a core vector's expected Anthropic or OpenAI chat body. */
function idsExpected(vector: CoreVector): string[][] {
  if (vector.provider !== 'anthropic') throw new Error(`no reader for a ${vector.provider} body`);
  return (vector.expected.messages ?? []).flatMap((message) => {
    if (!Array.isArray(message.content)) return [];
    return message.content.flatMap((block): string[][] => {
      if (block.type === 'tool_use') return [['call', block.id as string]];
      if (block.type === 'tool_result') return [['result', block.tool_use_id as string, block.content as string]];
      return [];
    });
  });
}

describe('the shared core vectors the request view can hold', () => {
  it('include the whole-request contradiction vectors', () => {
    expect(viewable.map((vector) => vector.id)).toEqual(expect.arrayContaining([
      'core-repeated-id-across-steps-contradiction-anthropic',
      'core-repeated-id-across-steps-contradiction-openai-chat',
      ...STORED_NO_CALL,
      ...CALL_ID_FALLBACK,
    ]));
  });

  it.each(viewable.map((vector) => [vector.id, vector] as const))('%s', (_id, vector) => {
    const rows = rowsOf(vector.messages);
    if (vector.expected.refused !== undefined) {
      expect(() => sentRows(rows)).toThrow(expect.objectContaining({ code: vector.expected.refused }));
      return;
    }
    const before = JSON.stringify(rows);
    expect(idsSent(sentRows(rows))).toEqual(idsExpected(vector));
    expect(JSON.stringify(rows)).toBe(before);
  });
});

/** A seeded generator, so a failing case reproduces. */
function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('wire ids, over random id sequences (seeded)', () => {
  // Ids drawn from a small pool with lookalikes, long ids and characters
  // outside the wire alphabet, so collisions are common.
  const POOL = ['c1', 'c1_1', 'c1_2', 'c2', 'call.x', 'callx_83b2efcd8daa9c1a', 'x'.repeat(64), `${'y'.repeat(47)}_tail_one`, `${'y'.repeat(47)}_tail_two`, 'fc_1', 'call_1', 'é'];

  it.each(Array.from({ length: 300 }, (_, seed) => [seed]))('seed %i: every id sent once, each result with its own call', (seed) => {
    const random = mulberry32(seed + 1);
    const pick = (): string => POOL[Math.floor(random() * POOL.length)]!;
    // Rows as the harness writes them: each result names its own call's ids,
    // results in the order of the calls (same-id results answer in order).
    const rows: JsonObject[] = [];
    const steps = 1 + Math.floor(random() * 4);
    for (let step = 0; step < steps; step += 1) {
      const calls = Array.from({ length: 1 + Math.floor(random() * 3) }, (_, at) => ({
        id: pick(), name: 'weather', arguments: { step, at }, result_id: random() < 0.3 ? pick() : null, reasoning_id: null, reasoning_summary: null,
      }));
      rows.push({ type: 'assistant', content: '', tool_calls: calls, additional_content: {}, tool_approval_requests: [] } as JsonObject);
      rows.push({
        type: 'tool_result',
        tool_results: calls.map((call, at) => ({ tool_call_id: call.id, tool_name: 'weather', args: {}, result: `result ${step}.${at}`, tool_call_result_id: call.result_id, artifacts: [] })),
        tool_approval_responses: [],
      } as JsonObject);
    }
    const before = JSON.stringify(rows);
    const sent = withWireIds(rows);
    expect(JSON.stringify(rows)).toBe(before);
    const ids: string[] = [];
    for (const row of sent) {
      if (row.type !== 'assistant') continue;
      for (const call of row.tool_calls as JsonObject[]) {
        ids.push(call.id as string);
        if (call.result_id !== null && call.result_id !== call.id) ids.push(call.result_id as string);
      }
    }
    expect(new Set(ids).size).toBe(ids.length);
    for (const id of ids) expect(id.length).toBeLessThanOrEqual(64);
    // Each result is sent with the wire ids of the call it was written for.
    for (let at = 0; at < sent.length; at += 2) {
      const calls = sent[at]!.tool_calls as JsonObject[];
      const results = sent[at + 1]!.tool_results as JsonObject[];
      results.forEach((result, position) => {
        expect(result.tool_call_id).toBe(calls[position]!.id);
        expect(result.tool_call_result_id).toBe(calls[position]!.result_id);
        expect(result.result).toBe(`result ${at / 2}.${position}`);
      });
    }
  });
});

/**
 * A vendored core vector this harness deliberately departs from until the
 * shared vectors move: a stored tool_use block naming another tool than the
 * call whose id and arguments it carries is refused here
 * (unreplayable_stored_content: the tool name decides first, and such a
 * block never ties to its call), where the vendored copy still sends it as
 * that call's block. Pinned by the vector's own bytes, so this fails the
 * moment the vector changes; it then joins the vectors checked above.
 */
const PENDING_DIVERGENCE: Record<string, { sha256: string; refused: string }> = {
  'core-anthropic-stored-block-ties-by-id-and-arguments': { sha256: '1d8a7b713b287327126e2456f2ce29bf674a7af72c44c34f39da656387664009', refused: 'unreplayable_stored_content' },
};

describe('vendored core vectors this harness departs from, pending the shared vectors', () => {
  it.each(Object.entries(PENDING_DIVERGENCE))('%s', (id, pending) => {
    const vector = vectors.core.vectors.find((candidate) => candidate.id === id);
    expect(vector, `${id} is no longer vendored`).toBeDefined();
    // Still the vendored expectation this harness departs from: a tie.
    expect(createHash('sha256').update(JSON.stringify(vector)).digest('hex'), `${id} changed: check it against the harness and move it to the vectors checked above`).toBe(pending.sha256);
    expect(vector!.expected.refused).toBeUndefined();
    expect(viewable.map((candidate) => candidate.id)).not.toContain(id);
    // What the harness does instead.
    expect(() => sentRows(rowsOf(vector!.messages))).toThrow(expect.objectContaining({ code: pending.refused }));
  });
});
