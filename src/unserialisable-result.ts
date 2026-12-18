import { types } from 'node:util';

/** The fixed text a tool result with no JSON form is recorded with (the same in every language). */
export const RESULT_NOT_SERIALISABLE = "The tool's result could not be serialised, so it was not recorded.";

/** Thrown out of the replacer to end the serialisation: never seen by a caller. */
const UNFAITHFUL: unique symbol = Symbol('unfaithful');

/** A UTF-16 code unit of a surrogate pair standing alone: text with no UTF-8 form. */
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

/** The only tags whose JSON form is the object itself: its own enumerable properties, or its indices. */
const PLAIN_TAGS = new Set(['[object Object]', '[object Array]']);

/** The shared prototype of every typed array (Int8Array's parent). */
const TypedArray = Object.getPrototypeOf(Int8Array) as Function;

/**
 * The prototype of an iterator helper (what Iterator.prototype.map returns),
 * on a runtime that has them. Iterator.prototype itself is not listed: a
 * class extending Iterator is the caller's own object.
 */
function iteratorHelperPrototype(): unknown[] {
  const values = [].values() as unknown as { map?: (mapper: (value: unknown) => unknown) => object };
  return typeof values.map === 'function' ? [Object.getPrototypeOf(values.map((value) => value))] : [];
}

/**
 * Built-ins by prototype, so a tag overridden with Symbol.toStringTag (or a
 * Proxy, which reports the target's prototype) cannot pass one off as plain.
 */
const BUILT_IN_PROTOTYPES: ReadonlySet<unknown> = new Set([
  ...[
    Map, Set, WeakMap, WeakSet, WeakRef, FinalizationRegistry, Promise, Error, RegExp, Date,
    ArrayBuffer, SharedArrayBuffer, DataView, TypedArray, Number, String, Boolean,
  ].map((type) => type.prototype as unknown),
  // Array, String and RegExp String iterators: their state is internal.
  Object.getPrototypeOf([][Symbol.iterator]()),
  Object.getPrototypeOf(''[Symbol.iterator]()),
  Object.getPrototypeOf('a'.matchAll(/a/g)),
  ...iteratorHelperPrototype(),
  // Intl.Segmenter's segments: its prototype has no tag of its own.
  ...(typeof Intl.Segmenter === 'function' ? [Object.getPrototypeOf(new Intl.Segmenter().segment(''))] : []),
]);

/** Past this many prototypes the chain is not an ordinary one, and is refused. */
const MAX_PROTOTYPE_DEPTH = 1_000;

/** Whether a built-in's prototype is on the chain: `instanceof` for them all, in one walk. */
function inheritsBuiltIn(value: object): boolean {
  let prototype: unknown = Object.getPrototypeOf(value);
  for (let depth = 0; prototype !== null; depth += 1) {
    if (depth >= MAX_PROTOTYPE_DEPTH || BUILT_IN_PROTOTYPES.has(prototype)) return true;
    prototype = Object.getPrototypeOf(prototype);
  }
  return false;
}

/**
 * The same built-ins by internal slot, which holds across realms and whatever
 * the tag says. Each is a look-up, never an exception thrown and caught.
 */
function isBuiltIn(value: object): boolean {
  return ArrayBuffer.isView(value)
    || types.isAnyArrayBuffer(value)
    || types.isMap(value)
    || types.isSet(value)
    || types.isMapIterator(value)
    || types.isSetIterator(value)
    || types.isWeakMap(value)
    || types.isWeakSet(value)
    || types.isPromise(value)
    || types.isNativeError(value)
    || types.isRegExp(value)
    || types.isDate(value)
    || types.isGeneratorObject(value)
    || types.isArgumentsObject(value)
    || types.isKeyObject(value)
    || types.isCryptoKey(value)
    || inheritsBuiltIn(value);
}

/**
 * Whether JSON.stringify writes `value` as itself: a plain object or an
 * array (a class instance, an object with no prototype and a Proxy of either
 * included), and no other kind of object.
 */
function isPlain(value: object): boolean {
  if (!PLAIN_TAGS.has(Object.prototype.toString.call(value)) || isBuiltIn(value)) return false;
  // An array is written by its indices alone: a named property is left out.
  return !Array.isArray(value) || Object.keys(value).length === value.length;
}

/** An own data property holding a Date with no time value (its toJSON gives `null`). */
function isInvalidDateAt(holder: unknown, key: string): boolean {
  if (typeof holder !== 'object' || holder === null) return false;
  // The descriptor, not a read: a getter is not run a second time.
  const own = Object.getOwnPropertyDescriptor(holder, key);
  if (own === undefined || !('value' in own) || !types.isDate(own.value)) return false;
  return Number.isNaN(Date.prototype.getTime.call(own.value));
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
 * Number converts to; an invalid Date value (written as `null`); a built-in
 * object whose state JSON cannot see, such as a Map or Set; a Map, Set,
 * Array, String or RegExp String iterator; an iterator helper, the segments
 * of an Intl.Segmenter, a Promise, Error, RegExp, ArrayBuffer, typed array,
 * KeyObject, Headers or generator, found by its tag and its
 * prototype (also behind a Proxy that reports them) and by its internal slot
 * where the runtime exposes one, which holds for a value from another realm
 * whatever its tag says; an array with a named
 * property, or an own enumerable Symbol-keyed property (both left out); or
 * text that is not well-formed, a lone surrogate in a string, a boxed String
 * or a key, which has no UTF-8 form (the reference records such output as
 * the tool failing). A boxed Number or String is converted as JSON converts
 * it, and refused where that conversion throws. Each check sees what is
 * serialised, after toJSON: a valid Date, or a built-in whose toJSON returns
 * a plain form, is kept as that form. A class instance, an object with no
 * prototype and a Proxy of a plain object or array are serialised by their
 * own enumerable properties; state held only in private fields is not
 * visible to this check. An object property whose value is `undefined` (or
 * whose toJSON returns it) is left out, as JSON.stringify writes it: an
 * absent optional field. Refusing is the replacer throwing, so the value is
 * walked once, by the serialiser itself, after each toJSON has run.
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
          // A boxed primitive (found by its internal slot) is converted here
          // with the conversion JSON.stringify uses (through
          // Symbol.toPrimitive, throwing where it throws), once, and the
          // primitive returned. A boxed BigInt or Symbol has no JSON form.
          if (types.isBoxedPrimitive(value)) {
            if (types.isNumberObject(value)) {
              const number = +(value as unknown as number);
              if (!Number.isFinite(number)) throw UNFAITHFUL;
              return number;
            }
            if (types.isStringObject(value)) {
              const text = `${value as unknown as string}`;
              if (LONE_SURROGATE.test(text)) throw UNFAITHFUL;
              return text;
            }
            if (types.isBooleanObject(value)) return value;
            throw UNFAITHFUL;
          }
          if (!isPlain(value)) throw UNFAITHFUL;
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
