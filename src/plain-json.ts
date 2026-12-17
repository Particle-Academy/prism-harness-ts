import { HarnessError } from './errors.js';
import type { JsonObject, JsonValue } from './json.js';

/** Deepest nesting a copied value may have; the root object is level 1. */
export const PLAIN_JSON_MAX_DEPTH = 64;
/** Largest a copied value may be, measured as compact UTF-8 JSON (see `plainJsonCopy`). */
export const PLAIN_JSON_MAX_BYTES = 1_048_576;

const encoder = new TextEncoder();
/** A UTF-16 surrogate with no partner: not valid UTF-8, so not valid JSON text. */
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

/**
 * A deep, frozen copy of a JSON object, holding plain objects, arrays and JSON
 * scalars only.
 *
 * What a model client is handed (a tool's schema, the mode's provider options,
 * a structured turn's schema) is its own data: it shares no mutable object with
 * the host's configuration, and nothing callable survives the copy.
 *
 * REFUSED, always with `json_value_refused`: a cycle, nesting deeper than
 * {@link PLAIN_JSON_MAX_DEPTH}, more than {@link PLAIN_JSON_MAX_BYTES} of JSON,
 * a number that is not finite (NaN, Infinity), a string or key holding a lone
 * surrogate, a function, symbol or bigint, an object whose prototype is not
 * `Object.prototype` or null, `undefined` in a list, and anything that throws
 * while it is read (a getter, a Proxy trap). An object property holding
 * `undefined` is left out, as JSON does; a `__proto__` key is dropped; a Symbol
 * key is dropped, as JSON does.
 *
 * The size is the compact UTF-8 JSON of the copy, counted as it is made, so
 * exactly {@link PLAIN_JSON_MAX_BYTES} is accepted. Numbers are counted as this
 * language writes them, which the Python port does differently for some floats
 * (`1.0`, `1e16`), so the limit is a bound on the JSON size rather than the
 * bytes on the wire. The Python port's `plain_json_copy` applies the same rules
 * and limits; the boundary cases both agree on are pinned in
 * `test/fixtures/plain-json-vectors.json`.
 *
 * @internal
 */
export function plainJsonCopy(value: unknown, what: string): Readonly<JsonObject> {
  let bytes = 0;
  const ancestors = new Set<object>();
  const count = (size: number): void => {
    bytes += size;
    if (bytes > PLAIN_JSON_MAX_BYTES) throw refused(what, `it is larger than ${PLAIN_JSON_MAX_BYTES} bytes`);
  };
  const text = (item: string): void => {
    // A UTF-8 encoding is never shorter than its UTF-16 length.
    if (item.length > PLAIN_JSON_MAX_BYTES) count(item.length);
    if (LONE_SURROGATE.test(item)) throw refused(what, 'it holds a lone surrogate');
    count(encoder.encode(JSON.stringify(item)).length);
  };
  const copy = (item: unknown, depth: number): JsonValue => {
    if (item === null) { count(4); return null; }
    if (typeof item === 'boolean') { count(item ? 4 : 5); return item; }
    if (typeof item === 'string') { text(item); return item; }
    if (typeof item === 'number') {
      if (!Number.isFinite(item)) throw refused(what, 'it holds a number that is not finite');
      count(String(item).length);
      return item;
    }
    if (typeof item !== 'object') throw refused(what, `it holds a ${typeof item}`);
    if (depth > PLAIN_JSON_MAX_DEPTH) throw refused(what, `it is nested deeper than ${PLAIN_JSON_MAX_DEPTH} levels`);
    if (ancestors.has(item)) throw refused(what, 'it holds a cycle');
    ancestors.add(item);
    count(2);
    let result: JsonValue;
    if (Array.isArray(item)) {
      const list: JsonValue[] = [];
      for (const entry of item as unknown[]) {
        if (entry === undefined) throw refused(what, 'it holds undefined in a list');
        if (list.length > 0) count(1);
        list.push(copy(entry, depth + 1));
      }
      result = Object.freeze(list) as JsonValue;
    } else {
      if (!isPlainObject(item)) throw refused(what, 'it holds an object that is not plain');
      const map: JsonObject = {};
      let entries = 0;
      for (const key of Object.keys(item)) {
        if (key === '__proto__') continue;
        const entry = (item as Record<string, unknown>)[key];
        if (entry === undefined) continue;
        text(key);
        count(entries++ > 0 ? 2 : 1);
        map[key] = copy(entry, depth + 1);
      }
      result = Object.freeze(map);
    }
    ancestors.delete(item);

    return result;
  };

  try {
    if (!isPlainObject(value)) throw refused(what, 'it is not a map');
    return copy(value, 1) as Readonly<JsonObject>;
  } catch (error) {
    if (error instanceof HarnessError && error.code === 'json_value_refused') throw error;
    throw refused(what, 'it could not be read', error);
  }
}

function isPlainObject(value: unknown): value is object {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const prototype: unknown = Object.getPrototypeOf(value);

  return prototype === Object.prototype || prototype === null;
}

function refused(what: string, why: string, cause?: unknown): HarnessError {
  return new HarnessError('json_value_refused', `The ${what} is refused: ${why}.`, cause === undefined ? {} : { cause });
}
