export type JsonValue = string | number | boolean | null | JsonValue[] | JsonObject;

export interface JsonObject {
  [key: string]: JsonValue | undefined;
}

export function isJsonObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * A deep copy, by round trip.
 *
 * Stores hand payloads back to callers, and a caller that mutates what it was
 * given would otherwise reach into the store's own state — which the in-memory
 * driver makes trivially possible and every other driver makes impossible. A
 * bug that only appears on one driver is the worst kind here, because the
 * in-memory one is what tests run against.
 */
export function clone<T extends JsonValue | JsonObject>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

/**
 * A host-supplied value as plain data, its JSON form taken ONCE: `toJSON()`
 * and every getter (a Proxy's traps included) are applied a single time, and
 * what comes back is a fresh value with nothing left to run. `undefined` when
 * the value has no JSON form (undefined, a function, a symbol); it throws
 * what JSON.stringify throws (a cycle, a BigInt, a throwing toJSON).
 *
 * THE BOUNDARY RULE: every public entry point that takes host objects
 * (thread rows, a model client's response, attachments) copies them with
 * this once, at entry, and every check, event and write after it reads only
 * the copy. The same form every store holds (clone() above), so what a write
 * is checked as is what a reader later reads; an in-memory value that reads
 * one way and serialises another cannot reach a check. Decisions take only
 * their own data properties instead (runtime.ts, assertDecisions).
 */
export function jsonForm(value: unknown): JsonValue | undefined {
  const text = JSON.stringify(value);
  return text === undefined ? undefined : JSON.parse(text) as JsonValue;
}
