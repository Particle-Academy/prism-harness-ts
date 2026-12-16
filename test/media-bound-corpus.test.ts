import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  DEFAULT_COUNT_MARGIN,
  HarnessError,
  MAX_TOKENS,
  mediaInputBound,
  type MediaPart,
} from '../src/index.js';

/**
 * The cross-language media-bound corpus (G-391.1).
 *
 * Every expected value was recorded from the PHP reference
 * (`MediaInputBound::compute`). A part this port reserves lower than PHP, or
 * admits where PHP refuses, lets an attachment push spend past a cap, so the
 * rows are compared as parsed values, every field.
 */
interface MediaCase {
  id: string;
  title: string;
  provider: string;
  baseTokens: number;
  price: Record<string, unknown>;
  serverTools?: boolean;
  parts: { kind: string; transport: string; bytes: number | null }[];
  inspector?: unknown[];
  counter?: unknown[];
  expected: unknown;
}

const corpus = JSON.parse(
  readFileSync(new URL('./fixtures/harness-media-bound.json', import.meta.url), 'utf8'),
) as { suite: string; cases: MediaCase[] };

/** A per-part answer, looked up by the part's position in the call. */
function answers(values: unknown[], indexOf: Map<MediaPart, number>, what: string): (part: MediaPart) => unknown {
  return (part) => {
    const value = values[indexOf.get(part) as number];
    if (value === 'throws') throw new Error(`${what} failure`);
    return value;
  };
}

function record(row: MediaCase): unknown {
  const parts = row.parts.map((part) => ({ kind: part.kind, transport: part.transport, bytes: part.bytes }) as MediaPart);
  const indexOf = new Map(parts.map((part, index) => [part, index]));
  try {
    const bound = mediaInputBound(parts, row.price, {
      provider: row.provider,
      baseTokens: row.baseTokens,
      serverTools: row.serverTools ?? false,
      inspector: row.inspector === undefined ? undefined : answers(row.inspector, indexOf, 'inspector'),
      counter: row.counter === undefined ? undefined : answers(row.counter, indexOf, 'counter'),
    });
    return JSON.parse(JSON.stringify(bound));
  } catch (error) {
    if (error instanceof HarnessError) return { refused: error.code };
    throw error;
  }
}

describe('harness-media-bound corpus', () => {
  it('is the media-bound suite and has rows', () => {
    expect(corpus.suite).toBe('harness-media-bound');
    expect(corpus.cases.length).toBe(56);
  });

  for (const row of corpus.cases) {
    it(`${row.id}: ${row.title}`, () => {
      expect(record(row)).toEqual(row.expected);
    });
  }

  it('never reserves a part at zero or from an unnamed source', () => {
    for (const row of corpus.cases) {
      const expected = row.expected as { parts?: { source: string; tokens: number }[] };
      for (const part of expected.parts ?? []) {
        expect(['inspector', 'bytes', 'provider_cap', 'context_window', 'counted']).toContain(part.source);
        expect(part.tokens).toBeGreaterThan(0);
      }
    }
  });
});

describe('mediaInputBound beyond the corpus (hostile inputs JSON cannot carry)', () => {
  const document: MediaPart = { kind: 'document', transport: 'file_id', bytes: null };
  const capped = { documentPageTokenBound: 4568, maxDocumentPagesPerRequest: 100 };

  it('exports the shared constants', () => {
    expect(MAX_TOKENS).toBe(9007199254740991);
    expect(DEFAULT_COUNT_MARGIN).toBe(0.25);
  });

  for (const pages of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY]) {
    it(`ignores an inspector reporting ${pages} pages`, () => {
      const bound = mediaInputBound([document], capped, { provider: 'openai', baseTokens: 0, inspector: () => ({ pages }) });
      expect(JSON.parse(JSON.stringify(bound))).toEqual({
        inputTokens: 456800,
        mediaTokens: 456800,
        mediaUsd: 0,
        parts: [{ kind: 'document', source: 'provider_cap', units: 100, tokens: 456800, usd: 0 }],
        diagnostics: ['media_inspector_failed'],
      });
    });
  }

  for (const reported of [Number.NaN, 7, [{ pages: 3 }], true, { pages: true }, { pages: '3' }]) {
    it(`ignores an inspector returning ${JSON.stringify(reported)}`, () => {
      const bound = mediaInputBound([document], capped, { provider: 'openai', baseTokens: 0, inspector: () => reported });
      expect(bound.parts[0]?.source).toBe('provider_cap');
      expect(bound.diagnostics).toEqual(['media_inspector_failed']);
    });
  }

  for (const count of [true, '1000', Number.NaN, Number.POSITIVE_INFINITY, 1000n]) {
    it(`ignores a counter returning ${typeof count} ${String(count)}`, () => {
      const bound = mediaInputBound([document], { ...capped, countPolicy: 'provider' }, {
        provider: 'openai',
        baseTokens: 0,
        counter: () => count,
      });
      expect(bound.parts[0]).toMatchObject({ source: 'provider_cap', tokens: 456800 });
      expect(bound.diagnostics).toEqual(['input_counter_failed']);
    });
  }

  for (const bytes of [4.5, Number.NaN, -1, '4096', null]) {
    it(`refuses a text document whose bytes are ${String(bytes)}`, () => {
      const part = { kind: 'document', transport: 'text', bytes } as unknown as MediaPart;
      expect(() => mediaInputBound([part], {}, { provider: 'openai', baseTokens: 0 })).toThrow(
        expect.objectContaining({ code: 'budget_input_unbounded' }),
      );
    });
  }

  for (const value of [Number.NaN, Number.POSITIVE_INFINITY, true, '100', null, 1.5]) {
    it(`refuses a page cap of ${String(value)}`, () => {
      expect(() =>
        mediaInputBound([document], { documentPageTokenBound: 4568, maxDocumentPagesPerRequest: value }, { provider: 'openai', baseTokens: 0 }),
      ).toThrow(expect.objectContaining({ code: 'budget_input_unbounded' }));
    });
  }

  for (const value of [Number.NaN, Number.POSITIVE_INFINITY, true, '0.001']) {
    it(`refuses a per-page USD of ${String(value)}`, () => {
      expect(() => mediaInputBound([], { documentPerPageUsd: value }, { provider: 'openai', baseTokens: 0 })).toThrow(
        expect.objectContaining({ code: 'budget_input_unbounded' }),
      );
    });
  }

  for (const base of [Number.NaN, 1.5, -1]) {
    it(`refuses a base of ${base}`, () => {
      expect(() => mediaInputBound([], {}, { provider: 'openai', baseTokens: base })).toThrow(
        expect.objectContaining({ code: 'budget_input_unbounded' }),
      );
    });
  }

  it('matches the provider with ASCII lowercasing only', () => {
    const audio: MediaPart = { kind: 'audio', transport: 'file_id', bytes: null };
    const price = { audioSecondTokenBound: 32, maxAudioSecondsPerRequest: 600 };
    expect(() => mediaInputBound([audio], price, { provider: 'ANTHROPIC', baseTokens: 0 })).toThrow(
      expect.objectContaining({ code: 'media_unsupported' }),
    );
    expect(mediaInputBound([audio], price, { provider: 'anthropic ', baseTokens: 0 }).mediaTokens).toBe(19200);
  });

  it('computes the byte bound exactly near 2^53', () => {
    const audio: MediaPart = { kind: 'audio', transport: 'inline', bytes: 9007199254740991 };
    const bound = mediaInputBound([audio], { audioSecondTokenBound: 1, audioMinBytesPerSecond: 3 }, { provider: 'openai', baseTokens: 0 });
    expect(bound.parts[0]).toMatchObject({ source: 'bytes', units: 3002399751580331 });
  });
});
