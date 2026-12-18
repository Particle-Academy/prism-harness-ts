/**
 * The rules a person's injected message is held to (G-391.4), spelled once
 * and identically in every port.
 *
 * An injected message is CONTENT, never control: plain text, size-capped,
 * delivered as the person's words and nothing else. It carries no trust the
 * harness grants its own rows, no attachments, no provider options and no
 * cache hints, so it cannot change what a request asks of the provider
 * beyond adding the person's text.
 */

import { types } from 'node:util';

/** A user message a person may inject: exactly one text part, nothing else. */
export interface InjectableMessage {
  type: 'user';
  content: string;
  additional_content?: readonly [];
  additional_attributes?: Readonly<Record<string, never>>;
}

/** The host's `injection` settings (G-391.4); the same keys in every port. */
export interface InjectionConfig {
  /** Undelivered messages a session's inbox holds. Default 5, hard maximum 20. */
  max_pending?: number;
  /** One message's size in UTF-8 bytes. Default 16384, hard maximum 65536. */
  max_bytes?: number;
  /** `next_turn` (default) or `continue`: anything but exactly `continue` is `next_turn`. */
  on_turn_end?: string;
}

/** A surrogate standing alone: a UTF-16 string with no UTF-8 encoding. */
const LONE_SURROGATE = /\p{Cs}/u;

const MESSAGE_KEYS = new Set(['type', 'content', 'additional_content', 'additional_attributes']);

export const InjectedInput = {
  /** Default and hard maximum of undelivered messages a session's inbox holds. */
  DEFAULT_MAX_PENDING: 5,
  HARD_MAX_PENDING: 20,
  /** Default and hard maximum size of one message, in UTF-8 bytes. */
  DEFAULT_MAX_BYTES: 16384,
  HARD_MAX_BYTES: 65536,
  /** `next_turn` (default): what the turn did not deliver opens the next turn. `continue`: the run takes one more step for it. */
  ON_TURN_END: ['next_turn', 'continue'] as const,
  /**
   * The codepoints a message may not consist of alone: ASCII whitespace,
   * NBSP, the zero-width space/joiners, word joiner and BOM. An explicit
   * set, never the language's own trim() (the G-36 lesson): U+3000 is text.
   */
  BLANK_CODEPOINTS: Object.freeze([0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0xA0, 0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF]) as readonly number[],
  /** The durable payload key on an injected row, beside the message itself. */
  ROW_KEY: 'injected' as const,

  /**
   * The text of `message`, or null when it is not a message a person may
   * inject: anything beyond one text part, attributes, provider options or a
   * cache hint; ill-formed (a lone surrogate, which has no UTF-8 encoding);
   * blank; over the byte cap.
   */
  textOf(message: unknown, maxBytes: number): string | null {
    let text: string;
    if (typeof message === 'string') {
      text = message;
    } else {
      const content = messageContent(message);
      if (content === null) return null;
      text = content;
    }
    if (text === '' || LONE_SURROGATE.test(text) || Buffer.byteLength(text, 'utf8') > maxBytes || InjectedInput.isBlank(text)) return null;

    return text;
  },

  /** Whether `text` holds nothing but BLANK_CODEPOINTS. */
  isBlank(text: string): boolean {
    for (const char of text) {
      if (!InjectedInput.BLANK_CODEPOINTS.includes(char.codePointAt(0)!)) return false;
    }

    return true;
  },

  /**
   * Of the inbox `entries`, the ids a delivery ALREADY recorded in the thread
   * (effectively-once delivery): a worker that died between recording them
   * and clearing the inbox must not deliver them again.
   *
   * A row counts only when it is a `user` row with a run id, its
   * `injected.id` is the entry's id AND its `content` is the entry's text.
   * The id is random and never published, and a row with other words never
   * matches, so a row a host wrote cannot suppress a different message.
   * Pure, so the cross-language corpus drives it. In inbox order.
   */
  alreadyRecorded(entries: readonly { id: unknown; text: unknown }[], rows: Iterable<{ type?: unknown; run_id?: unknown; payload?: unknown }>): string[] {
    const seen = new Map<string, string[]>();
    for (const row of rows) {
      const payload = row.payload;
      if (typeof payload !== 'object' || payload === null || Array.isArray(payload)) continue;
      const record = payload as Record<string, unknown>;
      const injected = record[InjectedInput.ROW_KEY];
      if (row.type !== 'user' || typeof row.run_id !== 'string' || typeof injected !== 'object' || injected === null || Array.isArray(injected)) continue;
      const id = (injected as Record<string, unknown>).id;
      if (typeof id !== 'string' || typeof record.content !== 'string') continue;
      seen.set(id, [...(seen.get(id) ?? []), record.content]);
    }
    const recorded: string[] = [];
    for (const entry of entries) {
      if (typeof entry.id === 'string' && typeof entry.text === 'string' && (seen.get(entry.id) ?? []).includes(entry.text)) recorded.push(entry.id);
    }

    return recorded;
  },

  maxPending(config: InjectionConfig | undefined): number {
    return bounded(config?.max_pending, InjectedInput.DEFAULT_MAX_PENDING, InjectedInput.HARD_MAX_PENDING);
  },

  maxBytes(config: InjectionConfig | undefined): number {
    return bounded(config?.max_bytes, InjectedInput.DEFAULT_MAX_BYTES, InjectedInput.HARD_MAX_BYTES);
  },

  /** `continue` only when configured exactly so; anything else is the default. */
  continuesOnTurnEnd(config: InjectionConfig | undefined): boolean {
    return config?.on_turn_end === 'continue';
  },
};

/**
 * The `content` of a message object, or null when it is not one a person may
 * inject. The message and its nested fields are each taken as one snapshot of
 * plain data, and every value is read from those snapshots, so the text
 * checked is exactly the text kept and sent. A value that throws while it is
 * read is refused, never passed on.
 */
function messageContent(message: unknown): string | null {
  try {
    const record = plainObject(message);
    if (record === null) return null;
    if (Object.keys(record).some((key) => !MESSAGE_KEYS.has(key)) || record.type !== 'user' || typeof record.content !== 'string') return null;
    // `additional_content`: absent, or exactly an empty plain array.
    if (record.additional_content !== undefined) {
      const parts = plainArray(record.additional_content);
      if (parts === null || parts.length !== 0) return null;
    }
    // `additional_attributes`: absent, or an empty plain object.
    if (record.additional_attributes !== undefined) {
      const attributes = plainObject(record.additional_attributes);
      if (attributes === null || Object.keys(attributes).length !== 0) return null;
    }

    return record.content;
  } catch {
    return null;
  }
}

/**
 * A copy of `value`'s own properties when it is a plain object (prototype
 * `Object.prototype` or null, never a Proxy) whose properties are all
 * enumerable data with string keys; null otherwise.
 */
function plainObject(value: unknown): Record<string, unknown> | null {
  if (typeof value !== 'object' || value === null || types.isProxy(value) || Array.isArray(value)) return null;
  const prototype: unknown = Object.getPrototypeOf(value);
  if (prototype !== Object.prototype && prototype !== null) return null;
  const copy: Record<string, unknown> = Object.create(null) as Record<string, unknown>;

  return copyData(value, copy, () => false) ? copy : null;
}

/**
 * A copy of `value`'s elements when it is a plain array (prototype
 * `Array.prototype`, never a Proxy or a subclass) whose own properties are
 * its `length` and enumerable data elements; null otherwise.
 */
function plainArray(value: unknown): unknown[] | null {
  if (typeof value !== 'object' || value === null || types.isProxy(value) || !Array.isArray(value)) return null;
  if (Object.getPrototypeOf(value) !== Array.prototype) return null;
  const copy: Record<string, unknown> = Object.create(null) as Record<string, unknown>;
  if (!copyData(value, copy, (key) => key === 'length')) return null;
  const length = copy.length;
  delete copy.length;
  if (typeof length !== 'number' || Object.keys(copy).length !== length) return null;

  return Array.from({ length }, (_, index) => copy[String(index)]);
}

/** Copy `value`'s own data properties into `copy`; false on a symbol key, an accessor, or a non-enumerable key `hidden` does not allow. */
function copyData(value: object, copy: Record<string, unknown>, hidden: (key: string) => boolean): boolean {
  const descriptors = Object.getOwnPropertyDescriptors(value);
  for (const key of Reflect.ownKeys(descriptors)) {
    if (typeof key !== 'string') return false;
    const descriptor = descriptors[key]!;
    if (!('value' in descriptor) || (descriptor.enumerable !== true && !hidden(key))) return false;
    copy[key] = descriptor.value;
  }

  return true;
}

function bounded(value: unknown, fallback: number, hard: number): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 1) return fallback;

  return Math.min(value, hard);
}
