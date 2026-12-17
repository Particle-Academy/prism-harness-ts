import { describe, expect, it } from 'vitest';
import { jsonStringEnd, phpArgumentsJson } from '../src/php-json.js';

// The JSON string reader of the stored json_encode form is a single-pass
// character scanner. It replaced a sticky regex that a static analyser flagged
// as possibly polynomial; the replacement must change nothing. These tests
// pin that: the scanner and the regex it replaced agree on every input tried
// (fixed hostile strings and seeded random ones), and the scanner stays linear
// on 2 MB of hostile input. Offline; no store, no network.

// The regex as it stood before the scanner, kept here only as the oracle.
const OLD_STRING = /"(?:[^"\\\u0000-\u001f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"/y;

function oldEnd(text: string, start: number): number {
  OLD_STRING.lastIndex = start;
  return OLD_STRING.exec(text) === null ? -1 : OLD_STRING.lastIndex;
}

const BACKSLASH = String.fromCharCode(0x5c);
const QUOTE = '"';
const ESCAPED_QUOTE = BACKSLASH + QUOTE;

const ADVERSARIAL: string[] = [
  '', QUOTE, QUOTE + QUOTE, 'a', 'x"y"',
  QUOTE + ESCAPED_QUOTE.repeat(50),
  QUOTE + ESCAPED_QUOTE.repeat(50) + QUOTE,
  QUOTE + BACKSLASH.repeat(51),
  QUOTE + BACKSLASH.repeat(50) + QUOTE,
  QUOTE + BACKSLASH.repeat(51) + QUOTE,
  QUOTE + BACKSLASH.repeat(49) + QUOTE + QUOTE,
  QUOTE + BACKSLASH + 'u00e9' + QUOTE,
  QUOTE + BACKSLASH + 'u00E' + QUOTE,
  QUOTE + BACKSLASH + 'u00' + QUOTE,
  QUOTE + BACKSLASH + 'uzzzz' + QUOTE,
  QUOTE + BACKSLASH + 'x' + QUOTE,
  QUOTE + BACKSLASH + '/' + BACKSLASH + 'b' + BACKSLASH + 'f' + BACKSLASH + 'n' + BACKSLASH + 'r' + BACKSLASH + 't' + QUOTE,
  QUOTE + 'a' + String.fromCharCode(0) + QUOTE,
  QUOTE + 'a' + String.fromCharCode(0x1f) + QUOTE,
  QUOTE + 'a' + String.fromCharCode(0x0a) + QUOTE,
  QUOTE + String.fromCharCode(0x7f) + QUOTE,
  QUOTE + String.fromCharCode(0x20) + QUOTE,
  QUOTE + '/' + QUOTE,
  QUOTE + String.fromCharCode(0x2028, 0x2029) + QUOTE,
  QUOTE + String.fromCharCode(0xd800) + QUOTE,
  QUOTE + String.fromCharCode(0xdfff) + QUOTE,
  QUOTE + String.fromCharCode(0xdc00, 0xd800) + QUOTE,
  QUOTE + String.fromCharCode(0xd83d, 0xde00) + QUOTE,
  QUOTE + BACKSLASH + 'ud800' + QUOTE,
  QUOTE + 'tail' + BACKSLASH,
  '{"a":"b"}',
];

// Code units the random strings are drawn from: everything the reader
// distinguishes, and the classes it must leave alone.
const UNITS: number[] = [
  0x22, 0x22, 0x5c, 0x5c, 0x5c, 0x2f, 0x75, 0x62, 0x66, 0x6e, 0x72, 0x74, 0x78,
  0x30, 0x39, 0x61, 0x46, 0x67, 0x20, 0x7f, 0x80, 0xe9,
  0x00, 0x01, 0x0a, 0x1f, 0x2028, 0x2029, 0xd800, 0xdbff, 0xdc00, 0xdfff, 0xfffd, 0xffff,
];

function rng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('the JSON string scanner is the regex it replaced, and linear', () => {
  it.each(ADVERSARIAL.map((text) => [JSON.stringify(text), text] as const))('agrees with the old regex on %s at every start', (_label, text) => {
    for (let start = 0; start <= text.length; start++) expect(jsonStringEnd(text, start), `start ${start}`).toBe(oldEnd(text, start));
  });

  it('agrees with the old regex on 400 seeded random strings, at every start', () => {
    const random = rng(0x2f5c22);
    for (let example = 0; example < 400; example++) {
      const length = Math.floor(random() * 40);
      let text = random() < 0.8 ? QUOTE : '';
      for (let i = 0; i < length; i++) text += String.fromCharCode(UNITS[Math.floor(random() * UNITS.length)]!);
      if (random() < 0.5) text += QUOTE;
      for (let start = 0; start <= text.length; start++) {
        expect(jsonStringEnd(text, start), `example ${example} ${JSON.stringify(text)} at ${start}`).toBe(oldEnd(text, start));
      }
    }
  });

  it('reads 2 MB of a quote followed by escaped quotes in linear time, terminated or not', () => {
    const body = ESCAPED_QUOTE.repeat(1024 * 1024);
    const unterminated = QUOTE + body;
    const terminated = unterminated + QUOTE;
    const began = performance.now();
    expect(jsonStringEnd(unterminated, 0)).toBe(-1);
    expect(jsonStringEnd(terminated, 0)).toBe(terminated.length);
    expect(phpArgumentsJson('{"a":' + terminated + '}')).toBe('{"a":' + terminated + '}');
    const backslashes = '{"a":' + QUOTE + BACKSLASH.repeat(2 * 1024 * 1024) + QUOTE + '}';
    expect(phpArgumentsJson(backslashes)).toBe(backslashes);
    expect(phpArgumentsJson('{"a":' + QUOTE + BACKSLASH.repeat(2 * 1024 * 1024 + 1) + QUOTE + '}')).toBeNull();
    // Generous: a linear pass over these takes milliseconds; a polynomial one would not finish.
    expect(performance.now() - began).toBeLessThan(5000);
  });
});
