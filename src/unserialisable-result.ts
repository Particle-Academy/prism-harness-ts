/** The fixed text a tool result with no JSON form is recorded with (the same in every language). */
export const RESULT_NOT_SERIALISABLE = "The tool's result could not be serialised, so it was not recorded.";

/** Thrown out of the replacer to end the serialisation: never seen by a caller. */
const UNFAITHFUL: unique symbol = Symbol('unfaithful');

/** Collections whose entries JSON.stringify drops, leaving `{}`. */
const DROPPED_COLLECTIONS = new Set(['[object Map]', '[object Set]', '[object WeakMap]', '[object WeakSet]']);

/**
 * The ONE text a tool's result is stored and sent as, or `undefined` when the
 * value has no faithful JSON form, which the caller records as the tool
 * failing with {@link RESULT_NOT_SERIALISABLE}.
 *
 * A string is its own text, and a void tool (`undefined`) is `null`, as
 * before. Anything else is serialised once, and refused when JSON.stringify
 * would throw (a BigInt, a cycle, a toJSON that throws) or would quietly
 * change the value: a function, Symbol or `undefined` anywhere in it
 * (including the top level, an array hole, and what a toJSON returns), a
 * number JSON has no form for (NaN, Infinity), or a Map or Set (sent as `{}`).
 * Refusing is the replacer throwing, so the value is walked once, by the
 * serialiser itself, after each toJSON has run.
 */
export function resultText(result: unknown): string | undefined {
  if (typeof result === 'string') return result;
  if (result === undefined) return 'null';
  try {
    return JSON.stringify(result, refuseUnfaithful);
  } catch {
    return undefined;
  }
}

function refuseUnfaithful(_key: string, value: unknown): unknown {
  switch (typeof value) {
    case 'undefined':
    case 'function':
    case 'symbol':
      throw UNFAITHFUL;
    case 'number':
      if (!Number.isFinite(value)) throw UNFAITHFUL;
      return value;
    case 'object':
      if (value === null) return value;
      if (value instanceof Number && !Number.isFinite(value.valueOf())) throw UNFAITHFUL;
      if (DROPPED_COLLECTIONS.has(Object.prototype.toString.call(value))) throw UNFAITHFUL;
      return value;
    default:
      return value;
  }
}
