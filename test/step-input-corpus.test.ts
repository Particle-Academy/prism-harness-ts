import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import * as harness from '../src/index.js';
import type { JsonObject } from '../src/index.js';

// G-391.4: the cross-language corpus every port drives with the same inputs
// (tests/Fixtures/harness-step-input.json in the PHP reference, unchanged).

interface Corpus {
  blank_codepoints: number[];
  max_bytes_default: number;
  declared_tools: { name: string; contents: string; expected: string[] }[];
  inject_text: { name: string; text: string; expected: boolean }[];
  delivery_dedup: { name: string; entries: JsonObject[]; rows: JsonObject[]; expected: string[] }[];
}

const corpus = JSON.parse(readFileSync(new URL('./fixtures/harness-step-input.json', import.meta.url), 'utf8')) as Corpus;

interface InjectedInputShape {
  BLANK_CODEPOINTS: readonly number[];
  DEFAULT_MAX_BYTES: number;
  textOf(message: unknown, maxBytes: number): string | null;
  alreadyRecorded?: (entries: readonly JsonObject[], rows: Iterable<JsonObject>) => string[];
}

const injected = (): InjectedInputShape => {
  const value = (harness as Record<string, unknown>).InjectedInput;
  expect(value, 'InjectedInput is G-391.4').toBeDefined();
  return value as InjectedInputShape;
};

const parse = (contents: string): string[] => {
  const parser = (harness.SkillRegistry as unknown as { parseDeclaredTools?: (contents: string) => string[] }).parseDeclaredTools;
  expect(parser, 'SkillRegistry.parseDeclaredTools is G-391.4').toBeTypeOf('function');
  return parser!(contents);
};

describe('harness-step-input corpus', () => {
  it('spells the blank codepoints and the byte cap as the corpus does', () => {
    expect([...injected().BLANK_CODEPOINTS]).toEqual(corpus.blank_codepoints);
    expect(injected().DEFAULT_MAX_BYTES).toBe(corpus.max_bytes_default);
  });

  it.each(corpus.declared_tools.map((entry) => [entry.name, entry] as const))('parses declared tools as the corpus pins: %s', (_name, entry) => {
    expect(parse(entry.contents)).toEqual(entry.expected);
  });

  it.each(corpus.inject_text.map((entry) => [entry.name, entry] as const))('accepts or refuses injected text as the corpus pins: %s', (_name, entry) => {
    expect(injected().textOf(entry.text, injected().DEFAULT_MAX_BYTES) !== null).toBe(entry.expected);
  });

  it.each(corpus.delivery_dedup.map((entry) => [entry.name, entry] as const))('skips only the entries a delivery already recorded, as the corpus pins: %s', (_name, entry) => {
    const alreadyRecorded = injected().alreadyRecorded;
    expect(alreadyRecorded, 'InjectedInput.alreadyRecorded is G-391.4 R6').toBeTypeOf('function');
    expect(alreadyRecorded!(entry.entries, entry.rows)).toEqual(entry.expected);
  });

  it('refuses ill-formed UTF-16 (a lone surrogate), the port\'s spelling of invalid UTF-8', () => {
    expect(injected().textOf('a\uD800b', injected().DEFAULT_MAX_BYTES)).toBeNull();
    expect(injected().textOf('\uDC00', injected().DEFAULT_MAX_BYTES)).toBeNull();
  });
});
