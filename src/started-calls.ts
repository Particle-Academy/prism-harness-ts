/** A tool call of a turn whose tool was entered, or whose start is stored. @internal */
export interface StartedCall {
  name: string;
  id?: string | null;
}

/** The errors this module has marked. */
const marked = new WeakSet<object>();

/** `text` in printable ASCII, brackets and backslashes escaped, at most 100 characters; no escape and no character above U+FFFF is cut apart. */
function shown(text: string): string {
  const parts = [...text].map((character) => (/^[ -Z^-~]$/.test(character) ? character
    : Array.from({ length: character.length }, (_, at) => `\\u${character.charCodeAt(at).toString(16).padStart(4, '0')}`).join('')));
  const whole = parts.join('');
  if (whole.length <= 100) return whole;
  let cut = '';
  for (const part of parts) {
    if (cut.length + part.length > 97) break;
    cut += part;
  }
  return `${cut}...`;
}

/** The sentence that names the calls, in the order they were started, or null where none was. @internal */
export function startedCallsLine(calls: readonly StartedCall[]): string | null {
  if (calls.length === 0) return null;
  const named = calls.slice(0, 20).map(({ name, id }) => `${shown(name)} [${id ? shown(id) : 'no id'}]`).join(', ');
  return `These tool calls of this turn were started before the error: ${named}${calls.length > 20 ? `, and ${calls.length - 20} more` : ''}.`;
}

/**
 * Puts the sentence on the error that ended a turn, as its property
 * `startedToolCalls`, which is not enumerable: the message stays as it is, and
 * a copy of the error as JSON does not hold it. An error object that ended an
 * earlier turn does not keep that turn's sentence.
 *
 * @internal
 */
export function markStartedCalls(error: unknown, line: string | null): void {
  if (typeof error !== 'object' || error === null) return;
  try {
    if (line === null) {
      if (marked.delete(error)) Reflect.deleteProperty(error, 'startedToolCalls');
    } else if (Reflect.defineProperty(error, 'startedToolCalls', { value: line, enumerable: false, configurable: true, writable: true })) marked.add(error);
  } catch {
    // The error itself is what the app must get, also where nothing can be put on it.
  }
}
