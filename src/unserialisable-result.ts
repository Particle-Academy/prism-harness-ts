/** The fixed text a tool result with no JSON form is recorded with (the same in every language). */
export const RESULT_NOT_SERIALISABLE = "The tool's result could not be serialised, so it was not recorded.";

/** Thrown out of the replacer to end the serialisation: never seen by a caller. */
const UNFAITHFUL: unique symbol = Symbol('unfaithful');

/** A UTF-16 code unit of a surrogate pair standing alone: text with no UTF-8 form. */
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

/** Collections whose entries JSON.stringify drops, leaving `{}`. */
const DROPPED_COLLECTIONS = new Set(['[object Map]', '[object Set]', '[object WeakMap]', '[object WeakSet]']);

/**
 * The ONE text a tool's result is stored and sent as, or `undefined` when the
 * value has no faithful JSON form, which the caller records as the tool
 * failing with {@link RESULT_NOT_SERIALISABLE}.
 *
 * A string is its own text. A tool that returns `undefined` itself (a void
 * tool) is recorded as `null`. This differs from the PHP reference on
 * purpose: there, a tool may only return a string or a ToolOutput, and core
 * reports any other return as the tool failing, a constraint of its return
 * type that a TypeScript tool returning a value does not have.
 *
 * Anything else is serialised once, and refused when JSON.stringify would
 * throw (a BigInt, a cycle, a toJSON that throws) or would quietly change the
 * value: a function or Symbol anywhere in it; `undefined` in an array slot,
 * an array hole, or as the whole value a toJSON returns at the top level; a
 * number JSON has no form for (NaN, Infinity); or a Map or Set (sent as
 * `{}`); or text that is not well-formed, a lone surrogate in a string or
 * a key, which has no UTF-8 form (the reference records such output as the
 * tool failing). An object property whose value is `undefined` (or whose toJSON
 * returns it) is left out, as JSON.stringify writes it: an absent optional
 * field. Refusing is the replacer throwing, so the value is walked once, by
 * the serialiser itself, after each toJSON has run.
 */
export function resultText(result: unknown): string | undefined {
  if (typeof result === 'string') return LONE_SURROGATE.test(result) ? undefined : result;
  if (result === undefined) return 'null';
  try {
    return JSON.stringify(result, function refuseUnfaithful(this: unknown, key: string, value: unknown): unknown {
      if (LONE_SURROGATE.test(key)) throw UNFAITHFUL;
      switch (typeof value) {
        case 'string':
          if (LONE_SURROGATE.test(value)) throw UNFAITHFUL;
          return value;
        case 'undefined':
          // Left out of an object, as stringify does; an array slot would
          // become null. (At the top level, stringify itself gives no text.)
          if (Array.isArray(this)) throw UNFAITHFUL;
          return value;
        case 'function':
        case 'symbol':
          throw UNFAITHFUL;
        case 'number':
          if (!Number.isFinite(value)) throw UNFAITHFUL;
          return value;
        case 'object':
          if (value === null) return value;
          if (value instanceof Number && !Number.isFinite(value.valueOf())) throw UNFAITHFUL;
          if (value instanceof String && LONE_SURROGATE.test(value.valueOf())) throw UNFAITHFUL;
          if (DROPPED_COLLECTIONS.has(Object.prototype.toString.call(value))) throw UNFAITHFUL;
          return value;
        default:
          return value;
      }
    });
  } catch {
    return undefined;
  }
}
