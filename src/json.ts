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

/** `value` as its JSON form, serialised once; undefined when it cannot be serialised. */
export function jsonForm(value: unknown): JsonValue | undefined {
  try {
    const serialised = JSON.stringify(value);
    return typeof serialised === 'string' ? JSON.parse(serialised) as JsonValue : undefined;
  } catch {
    return undefined;
  }
}

/**
 * A plain copy of `value`'s OWN enumerable fields, each as its JSON form, read
 * once: nothing inherited, no getter or `toJSON` read again later. A field
 * that cannot be serialised is left out.
 */
export function ownJsonCopy(value: object): JsonObject {
  const copy: JsonObject = {};
  for (const key of Object.keys(value)) {
    const form = jsonForm((value as Record<string, unknown>)[key]);
    if (form !== undefined) copy[key] = form;
  }
  return copy;
}

/** Whether `row` is a row the harness wrote: its OWN `harness` field is true. */
export function isHarnessRow(row: object | null | undefined): boolean {
  return row !== null && row !== undefined && Object.hasOwn(row, 'harness') && (row as Record<string, unknown>).harness === true;
}
