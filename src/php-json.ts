import { escapeControlCharactersInStrings, usableArguments } from './tool-arguments.js';

/**
 * A call's usable arguments as the reference's core writes them as text
 * (G-472, thr-0056): ToolCall::argumentsAsJson(), which is json_encode() with
 * no flags over the decoded object. Byte for byte:
 *
 *   - `/` is written `\/`, and every non-ASCII code unit `\uXXXX` (U+2028
 *     and U+2029 included; above the BMP as a surrogate pair), lowercase hex;
 *   - a float prints in the shortest form that reads back the same, with no
 *     `.0` when it is integral (1.0 is `1`, -0.0 is `-0`), and in exponent
 *     form (`1.0e+20`, `1.5e-7`) when its point is more than 17 places past
 *     the first digit or more than 3 before it;
 *   - an integer prints as written when it fits int64, and as a double when
 *     it does not (`9.223372036854776e+18`).
 *
 * Text arguments are read from their own text, so an integer beyond 2^53
 * keeps its digits. An arguments OBJECT was decoded by JavaScript already: an
 * integer in it beyond 2^53 has been rounded, and prints as the double it now
 * is. Null when the arguments are refused. @internal
 */
export function phpArgumentsJson(value: unknown): string | null {
  const usable = usableArguments(value);
  if (usable === null) return null;
  if (typeof value !== 'string') return Object.keys(usable).length === 0 ? '{}' : emitValue(usable);
  let tree: Node;
  try {
    tree = parse(value);
  } catch {
    try {
      tree = parse(escapeControlCharactersInStrings(value));
    } catch {
      // Usable, but text this reader does not take ("" and "0"): no arguments.
      return '{}';
    }
  }
  return tree.k === 'obj' ? emitNode(tree) : '{}';
}

type Node =
  | { k: 'obj'; entries: Map<string, Node> }
  | { k: 'arr'; items: Node[] }
  | { k: 'str'; v: string }
  | { k: 'num'; lex: string }
  | { k: 'lit'; v: 'true' | 'false' | 'null' };

const NUMBER = /-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/y;
const SPACE = /[ \t\n\r]*/y;
const SIMPLE_ESCAPES = '"\\/bfnrt';
const HEX4 = /^[0-9a-fA-F]{4}$/;

/**
 * Where the JSON string starting at `start` ends (the index past its closing
 * quote), or -1 when there is none there. One pass, one code unit at a time:
 * any code unit but `"`, `\` and U+0000..U+001F stands for itself (a lone
 * surrogate included), and `\` takes one of `"\/bfnrt` or `u` and four hex
 * digits. @internal
 */
export function jsonStringEnd(text: string, start: number): number {
  if (text.charCodeAt(start) !== 0x22) return -1;
  let at = start + 1;
  while (at < text.length) {
    const code = text.charCodeAt(at);
    if (code === 0x22) return at + 1;
    if (code < 0x20) return -1;
    if (code === 0x5c) {
      const escape = text.charAt(at + 1);
      if (escape !== '' && SIMPLE_ESCAPES.includes(escape)) { at += 2; continue; }
      if (escape === 'u' && HEX4.test(text.slice(at + 2, at + 6))) { at += 6; continue; }
      return -1;
    }
    at += 1;
  }
  return -1;
}

function parse(text: string): Node {
  let at = 0;
  const space = (): void => { SPACE.lastIndex = at; SPACE.exec(text); at = SPACE.lastIndex; };
  const fail = (): never => { throw new SyntaxError(`Unreadable JSON at ${at}.`); };
  const string = (): string => {
    const end = jsonStringEnd(text, at);
    if (end === -1) return fail();
    const literal = text.slice(at, end);
    at = end;
    return JSON.parse(literal) as string;
  };
  const value = (): Node => {
    space();
    const char = text[at];
    if (char === '{') {
      at += 1;
      const entries = new Map<string, Node>();
      space();
      if (text[at] === '}') { at += 1; return { k: 'obj', entries }; }
      for (;;) {
        space();
        if (text[at] !== '"') fail();
        const key = string();
        space();
        if (text[at] !== ':') fail();
        at += 1;
        // A repeated key keeps its first place and its last value, as both decoders do.
        entries.set(key, value());
        space();
        if (text[at] === ',') { at += 1; continue; }
        if (text[at] === '}') { at += 1; return { k: 'obj', entries }; }
        fail();
      }
    }
    if (char === '[') {
      at += 1;
      const items: Node[] = [];
      space();
      if (text[at] === ']') { at += 1; return { k: 'arr', items }; }
      for (;;) {
        items.push(value());
        space();
        if (text[at] === ',') { at += 1; continue; }
        if (text[at] === ']') { at += 1; return { k: 'arr', items }; }
        fail();
      }
    }
    if (char === '"') return { k: 'str', v: string() };
    for (const literal of ['true', 'false', 'null'] as const) {
      if (text.startsWith(literal, at)) { at += literal.length; return { k: 'lit', v: literal }; }
    }
    NUMBER.lastIndex = at;
    const match = NUMBER.exec(text);
    if (match === null) return fail();
    at = NUMBER.lastIndex;
    return { k: 'num', lex: match[0] };
  };
  const root = value();
  space();
  if (at !== text.length) fail();
  return root;
}

function emitNode(node: Node): string {
  switch (node.k) {
    case 'obj': return `{${[...node.entries].map(([key, entry]) => `${emitString(key)}:${emitNode(entry)}`).join(',')}}`;
    case 'arr': return `[${node.items.map(emitNode).join(',')}]`;
    case 'str': return emitString(node.v);
    case 'lit': return node.v;
    case 'num': return emitLexeme(node.lex);
  }
}

function emitValue(value: unknown): string {
  if (value === null) return 'null';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'number') return Number.isSafeInteger(value) && !Object.is(value, -0) ? String(value) : phpDouble(value);
  if (typeof value === 'string') return emitString(value);
  if (Array.isArray(value)) return `[${value.map(emitValue).join(',')}]`;
  const record = value as Record<string, unknown>;
  return `{${Object.keys(record).filter((key) => record[key] !== undefined).map((key) => `${emitString(key)}:${emitValue(record[key])}`).join(',')}}`;
}

const INT64_MIN = -(2n ** 63n);
const INT64_MAX = 2n ** 63n - 1n;

/** A number as written: an integer that fits int64 as itself, anything else as PHP prints a double. */
function emitLexeme(lex: string): string {
  if (!/[.eE]/.test(lex)) {
    const integer = BigInt(lex);
    if (integer >= INT64_MIN && integer <= INT64_MAX) return integer.toString();
  }
  return phpDouble(Number(lex));
}

/** A double as PHP prints it with serialize_precision -1 (zend_gcvt, precision 17). */
function phpDouble(value: number): string {
  if (Object.is(value, -0)) return '-0';
  if (value === 0) return '0';
  const sign = value < 0 ? '-' : '';
  // The shortest digits that read back the same, and where the point goes.
  const [mantissa, exponent] = Math.abs(value).toExponential().split('e') as [string, string];
  const digits = mantissa.replace('.', '');
  const point = Number(exponent) + 1;
  if (point < -3 || point > 17) {
    const rest = digits.length > 1 ? digits.slice(1) : '0';
    const power = point - 1;
    return `${sign}${digits[0]}.${rest}e${power < 0 ? '-' : '+'}${Math.abs(power)}`;
  }
  if (point <= 0) return `${sign}0.${'0'.repeat(-point)}${digits}`;
  if (digits.length <= point) return `${sign}${digits}${'0'.repeat(point - digits.length)}`;
  return `${sign}${digits.slice(0, point)}.${digits.slice(point)}`;
}

/** A string as json_encode() writes it with no flags. */
function emitString(value: string): string {
  let out = '"';
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    const char = value[i]!;
    if (char === '"') out += '\\"';
    else if (char === '\\') out += '\\\\';
    else if (char === '/') out += '\\/';
    else if (char === '\b') out += '\\b';
    else if (char === '\f') out += '\\f';
    else if (char === '\n') out += '\\n';
    else if (char === '\r') out += '\\r';
    else if (char === '\t') out += '\\t';
    else if (code < 0x20 || code > 0x7f) out += `\\u${code.toString(16).padStart(4, '0')}`;
    else out += char;
  }
  return `${out}"`;
}
