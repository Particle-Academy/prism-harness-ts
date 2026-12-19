import { describe, expect, it } from 'vitest';
import { storedContentMismatch } from '../src/thread-rows.js';
import type { JsonObject } from '../src/index.js';

// Matching a step's provider items to its calls is done on every response
// received and for every stored step on every request, so its cost must grow
// with the step, not with the step squared: a step of many calls from a
// hostile endpoint, or a large host-written row, must not stall each send.

const COUNT = 20000;
const calls: JsonObject[] = Array.from({ length: COUNT }, (_unused, at) => ({ id: `fc_${at}`, name: 'lookup', arguments: { q: String(at) }, result_id: `call_${at}` }));
const items: JsonObject[] = calls.map((call, at) => ({ type: 'function_call', id: call.id, call_id: call.result_id, name: 'lookup', arguments: `{"q":"${at}"}` }));

describe('matching provider items to calls scales with the step', () => {
  it(`${COUNT} calls and their items, in reverse order, are matched well within a second`, () => {
    const row = { type: 'assistant', content: '', tool_calls: calls, additional_content: { output_items: [...items].reverse() } };
    const started = performance.now();
    expect(storedContentMismatch(row)).toBe(false);
    expect(performance.now() - started).toBeLessThan(1000);
  });

  it(`${COUNT} calls sharing one id and name, their items in reverse order, are matched well within a second`, () => {
    const shared = calls.map((call) => ({ ...call, id: 'x', result_id: 'x' }));
    const sharedItems = items.map((item) => ({ ...item, id: 'x', call_id: 'x' })).reverse();
    const started = performance.now();
    expect(storedContentMismatch({ type: 'assistant', content: '', tool_calls: shared, additional_content: { output_items: sharedItems } })).toBe(false);
    expect(performance.now() - started).toBeLessThan(1000);
  });

  it('one item that is no call\'s among them is still found', () => {
    const forged = [...items];
    forged[COUNT - 1] = { ...forged[COUNT - 1]!, call_id: 'call_0' };
    expect(storedContentMismatch({ type: 'assistant', content: '', tool_calls: calls, additional_content: { output_items: forged } })).toBe(true);
  });
});
