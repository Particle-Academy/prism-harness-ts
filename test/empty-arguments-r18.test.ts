import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { JsonObject } from '../src/index.js';
import { requestView } from '../src/thread-rows.js';
import { readerRows } from '../src/thread.js';

/**
 * Round 18, thr-0056: an empty arguments string is the empty object.
 *
 * A call stored with arguments "" and one stored with {} are the same call for
 * the copy rule, and both are sent as {}. A provider never sees "" as a call's
 * arguments, and a host copy of an open call is not a second row because one
 * side spelled "no arguments" as an empty string.
 */
const corpus = JSON.parse(readFileSync(new URL('./fixtures/harness-thread-rows.json', import.meta.url), 'utf8')) as {
  cases: Array<{ id: string; place?: JsonObject[]; rows: { php: string } }>;
};

function asStored(rows: readonly JsonObject[]): JsonObject[] {
  return readerRows(rows.map((row) => {
    const { harness, run_id: _runId, ...message } = row;
    return { message, harness: harness === true };
  }));
}

describe('an empty arguments string (thr-0056)', () => {
  const testCase = corpus.cases.find((candidate) => candidate.id === 'thr-0056');

  it('drops the host copy stored as "" of an open call stored as {}, and sends "" as {}', () => {
    expect(testCase?.place).toBeDefined();
    expect(JSON.stringify(requestView(asStored(testCase!.place!)))).toBe(testCase!.rows.php);
  });

  it('never sends "" as a call\'s arguments', () => {
    const sent = JSON.stringify(requestView(asStored(testCase!.place!)));
    expect(sent).not.toContain('"arguments":""');
  });
});
