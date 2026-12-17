import { readFileSync } from 'node:fs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { MemorySessionStore, PrismHarness, type Durability, type JsonObject, type Session } from '../src/index.js';
import { phpArgumentsJson } from '../src/tool-arguments.js';

// G-472 / thr-0056 (round 18): a provider item's TEXT arguments field holds
// its call's stored form as the reference's core writes it,
// ToolCall::argumentsAsJson(): json_encode() with no flags. Slashes escape
// as \/, all non-ASCII as \uXXXX (U+2028/2029 included, surrogate pairs above
// the BMP), an integral float prints as an integer (1.0 is 1, -0.0 is -0), the
// exponent form appears more than 17 places past the first digit or more than
// 3 before it, and an integer beyond int64 prints as a double. The vectors
// were measured from PHP 8.4.28 (test/fixtures/php-arguments-as-json.json).
// Integers are read from the arguments' own text, so one beyond 2^53 keeps
// its digits wherever the text survives. Offline.

const network = vi.fn(() => { throw new Error('A test tried to use the network.'); });
beforeEach(() => { vi.stubGlobal('fetch', network); });
afterEach(() => { expect(network).not.toHaveBeenCalled(); vi.unstubAllGlobals(); });

type Vector = { raw: string; malformed: boolean; json: string | null };
const vectors = JSON.parse(readFileSync(new URL('./fixtures/php-arguments-as-json.json', import.meta.url), 'utf8')) as Vector[];

class Store extends MemorySessionStore {
  constructor(private readonly kind: Durability) { super(); }
  override durability(): Durability { return this.kind; }
}

describe('a stored text arguments field is the reference core\'s argumentsAsJson(), byte for byte (28 measured vectors)', () => {
  it('has the 28 vectors', () => { expect(vectors).toHaveLength(28); });

  vectors.forEach((vector, at) => {
    it(`vector ${at}: ${JSON.stringify(vector.raw)}`, async () => {
      expect(phpArgumentsJson(vector.raw)).toBe(vector.json);
      const durable = new Store('durable');
      const session = (): Session => new PrismHarness({ drivers: { e: () => new Store('volatile'), d: () => durable }, stores: { ephemeral: 'e', durable: 'd' } })
        .for({ type: 'User', id: 1 }).session('php-json') as unknown as Session;
      await session().thread().record([
        { type: 'user', content: 'q' },
        { type: 'assistant', content: '', tool_calls: [{ id: 'c1', result_id: 'call_1', name: 'echo', arguments: vector.raw }],
          additional_content: { output_items: [{ type: 'function_call', id: 'c1', call_id: 'call_1', name: 'echo', arguments: vector.raw }] }, tool_approval_requests: [] },
      ]);
      const step = (await session().thread().messages()).map(({ message }) => message).find((message) => message.type === 'assistant')!;
      const item = ((step.additional_content as JsonObject).output_items as JsonObject[])[0]!;
      expect(item.arguments).toBe(vector.malformed ? ']' : vector.json);
    });
  });

  it('leaves DEL (U+007F) raw, as json_encode does: only controls below U+0020 and code points above U+007F are escaped', () => {
    const del = String.fromCharCode(0x7f);
    expect(phpArgumentsJson(JSON.stringify({ a: `x${del}y` }))).toBe(`{"a":"x${del}y"}`);
    expect(phpArgumentsJson({ a: `x${del}y` })).toBe(`{"a":"x${del}y"}`);
  });
});
