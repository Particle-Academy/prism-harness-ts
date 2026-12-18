/** The fixed text a tool result with no JSON form is recorded with (the same in every language). */
export const RESULT_NOT_SERIALISABLE = "The tool's result could not be serialised, so it was not recorded.";

/** Thrown out of the replacer to end the serialisation: never seen by a caller. */
const UNFAITHFUL: unique symbol = Symbol('unfaithful');

/** A UTF-16 code unit of a surrogate pair standing alone: text with no UTF-8 form. */
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

/**
 * Built-ins whose state JSON.stringify cannot see: their entries, bytes,
 * message or settled value are dropped, leaving `{}` or an index map.
 */
const OPAQUE_TAGS = new Set([
  'Map', 'Set', 'WeakMap', 'WeakSet', 'WeakRef', 'FinalizationRegistry', 'Promise',
  'Error', 'RegExp', 'ArrayBuffer', 'SharedArrayBuffer', 'DataView',
  'Int8Array', 'Uint8Array', 'Uint8ClampedArray', 'Int16Array', 'Uint16Array', 'Int32Array', 'Uint32Array',
  'Float16Array', 'Float32Array', 'Float64Array', 'BigInt64Array', 'BigUint64Array',
].map((tag) => `[object ${tag}]`));

/** The same built-ins by prototype, so an overridden Symbol.toStringTag cannot hide one. */
const OPAQUE_TYPES: Function[] = [
  Map, Set, WeakMap, WeakSet, WeakRef, FinalizationRegistry, Promise, Error, RegExp, ArrayBuffer, SharedArrayBuffer, DataView,
];

function isOpaque(value: object): boolean {
  return OPAQUE_TAGS.has(Object.prototype.toString.call(value))
    || ArrayBuffer.isView(value)
    || OPAQUE_TYPES.some((type) => value instanceof type);
}

/** Whether `value` carries the internal slot `valueOf` checks (a boxed primitive of that kind). */
function hasSlot(valueOf: () => unknown, value: object): boolean {
  try {
    valueOf.call(value);
    return true;
  } catch {
    return false;
  }
}

/** An own data property holding a Date with no time value (its toJSON gives `null`). */
function isInvalidDateAt(holder: unknown, key: string): boolean {
  if (typeof holder !== 'object' || holder === null) return false;
  // The descriptor, not a read: a getter is not run a second time.
  const own = Object.getOwnPropertyDescriptor(holder, key);
  if (own === undefined || !('value' in own)) return false;
  try {
    return Number.isNaN(Date.prototype.getTime.call(own.value));
  } catch {
    return false;
  }
}

function hasEnumerableSymbolKey(value: object): boolean {
  return Object.getOwnPropertySymbols(value).some((symbol) => Object.prototype.propertyIsEnumerable.call(value, symbol));
}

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
 * number JSON has no form for (NaN, Infinity), including what a boxed
 * Number converts to; an invalid Date (written as `null`); a built-in whose
 * state JSON cannot see (a Map, Set, WeakMap, WeakSet, WeakRef,
 * FinalizationRegistry, Promise, Error, RegExp, ArrayBuffer,
 * SharedArrayBuffer, DataView or typed array), found by its tag or its
 * prototype; an own enumerable Symbol-keyed property (left out); or text
 * that is not well-formed, a lone surrogate in a string, a boxed String or
 * a key, which has no UTF-8 form (the reference records such output as the
 * tool failing). Each check sees what is serialised, after toJSON: a
 * built-in whose toJSON returns a plain form is kept as that form. A class
 * instance is serialised by its own enumerable properties; state held only
 * in private fields is not visible to this check. An object property whose value is `undefined` (or whose toJSON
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
        case 'object': {
          if (value === null) {
            // An invalid Date's toJSON gives null, which is not the value.
            if (isInvalidDateAt(this, key)) throw UNFAITHFUL;
            return value;
          }
          // A boxed primitive is converted here, as JSON.stringify would
          // (through Symbol.toPrimitive), once, and the primitive returned.
          if (hasSlot(Number.prototype.valueOf, value)) {
            const number = Number(value);
            if (!Number.isFinite(number)) throw UNFAITHFUL;
            return number;
          }
          if (hasSlot(String.prototype.valueOf, value)) {
            const text = String(value);
            if (LONE_SURROGATE.test(text)) throw UNFAITHFUL;
            return text;
          }
          if (hasSlot(Boolean.prototype.valueOf, value)) return value;
          if (isOpaque(value)) throw UNFAITHFUL;
          // A Symbol-keyed property is left out of the JSON form.
          if (hasEnumerableSymbolKey(value)) throw UNFAITHFUL;
          return value;
        }
        default:
          return value;
      }
    });
  } catch {
    return undefined;
  }
}
