import { describe, expect, it } from 'vitest';
import { replayableRows, resultOwners, storedContentMismatch, type StoredRow } from '../src/thread-rows.js';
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

  it(`pairing the results of a step of ${COUNT} calls with them, and reading a thread that holds a marked step, each take well under a second`, () => {
    const many = { type: 'assistant', content: '', tool_calls: calls.map((call) => ({ ...call, result_id: null })), additional_content: {}, tool_approval_requests: [] };
    const results = { type: 'tool_result', tool_results: calls.map((call, at) => ({ tool_call_id: call.id, tool_name: 'lookup', args: { q: String(at) }, result: 'r', tool_call_result_id: null, artifacts: [] })).reverse(), tool_approval_responses: [], harness_answers_step: { position: 4 } };
    const repeated = { type: 'assistant', content: '', tool_calls: [{ id: 'd', name: 'lookup', arguments: {} }, { id: 'd', name: 'lookup', arguments: {} }], additional_content: {}, tool_approval_requests: [] };
    const recovery = { type: 'tool_result', tool_results: [], tool_approval_responses: [], harness_answers_step: { position: 2 }, recovery_denial: { code: 'recovered_unreplayable' }, unreplayable: { reason: 'repeated_call_id', recovered_at: '2026-12-01T00:00:00.000000Z', position: 2 }, harness: true };
    const thread: StoredRow[] = [
      { position: 1, message: { type: 'user', content: 'a' }, runId: null },
      { position: 2, message: repeated, runId: null, harness: true },
      { position: 3, message: recovery, runId: null, harness: true },
      { position: 4, message: many, runId: null, harness: true },
      { position: 5, message: results, runId: null, harness: true },
    ];
    let started = performance.now();
    const owners = resultOwners(thread);
    expect(owners.get(3)!.size).toBe(COUNT);
    expect(performance.now() - started).toBeLessThan(1000);
    started = performance.now();
    const { rows, marked } = replayableRows(thread);
    expect(marked.has(2)).toBe(true);
    expect(rows.map((row) => row.position)).toEqual([1, 4, 5]);
    expect(performance.now() - started).toBeLessThan(1000);
  });

  it('one item that is no call\'s among them is still found', () => {
    const forged = [...items];
    forged[COUNT - 1] = { ...forged[COUNT - 1]!, call_id: 'call_0' };
    expect(storedContentMismatch({ type: 'assistant', content: '', tool_calls: calls, additional_content: { output_items: forged } })).toBe(true);
  });
});
