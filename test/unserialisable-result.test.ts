import { createSecretKey, webcrypto } from 'node:crypto';
import { runInNewContext } from 'node:vm';
import { describe, expect, it } from 'vitest';
import {
  AgentRuntime,
  MemorySessionStore,
  ModeRegistry,
  PrismHarness,
  ToolRegistry,
  recordApproval,
  type AgentResponse,
  type JsonObject,
  type LlmRequest,
  type LlmResponse,
  type RunStep,
  type Session,
} from '../src/index.js';
import { resultText } from '../src/unserialisable-result.js';

/**
 * A tool's result is stored and sent as ONE serialisation. A value whose JSON
 * form is not faithful to it (no form at all, or one that silently drops or
 * nulls a part of it) is the tool failing, with a fixed text: nothing of the
 * value is kept, the call has that one outcome, and the run goes on. A call
 * beside it in the same step keeps its own result.
 */
const FAILED = "The tool's result could not be serialised, so it was not recorded.";

class Durable extends MemorySessionStore {
  override durability(): 'durable' {
    return 'durable';
  }
}

let sessions = 0;

function rig(gated: string[], results: Record<string, () => unknown>, first: LlmResponse) {
  const harness = new PrismHarness({ drivers: { m: () => new MemorySessionStore(), d: () => new Durable() }, stores: { ephemeral: 'm', durable: 'd' } });
  sessions += 1;
  const session = harness.for({ type: 'User', id: 1 }).session(`unserialisable-${sessions}`) as unknown as Session;
  const runs: Record<string, number> = {};
  const tools = new ToolRegistry();
  for (const [name, make] of Object.entries(results)) {
    tools.register({ name, handle: async () => { runs[name] = (runs[name] ?? 0) + 1; return make() as string; } });
  }
  const sent: LlmRequest[] = [];
  const queue: LlmResponse[] = [first];
  const runtime = new AgentRuntime({
    modes: new ModeRegistry({ default: 'w', modes: { w: { system_prompt: 'W.', tools: Object.keys(results), max_steps: 6, requires_approval: gated } } }),
    tools,
    client: async (request) => { sent.push(request); return queue.shift() ?? { text: 'Done.', finishReason: 'stop' }; },
  });

  return { session, runtime, runs, sent };
}

const calls = (...names: string[]): LlmResponse => ({
  text: '',
  finishReason: 'tool_calls',
  toolCalls: names.map((name) => ({ id: `${name.toLowerCase()}1`, name, arguments: {} })),
});

async function stepsOf(stream: AsyncGenerator<RunStep, AgentResponse, undefined>): Promise<{ steps: RunStep[]; response: AgentResponse }> {
  const steps: RunStep[] = [];
  for (;;) {
    const next = await stream.next();
    if (next.done === true) return { steps, response: next.value };
    steps.push(next.value);
  }
}

async function storedResults(session: Session): Promise<Record<string, unknown>[]> {
  return (await session.thread().messages())
    .flatMap(({ message }) => (message.type === 'tool_result' ? message.tool_results as JsonObject[] : []))
    .map((entry) => ({ id: entry.tool_call_id, result: entry.result }));
}

function sentResults(request: LlmRequest): Record<string, unknown>[] {
  return (JSON.parse(JSON.stringify(request.messages)) as JsonObject[])
    .filter((message) => message.type === 'tool_result')
    .flatMap((message) => (message.tool_results as JsonObject[]).map((entry) => ({ id: entry.tool_call_id, result: entry.result })));
}

const endless = (): object => new Proxy({}, { getPrototypeOf: () => endless() });

const cyclic = (): unknown => { const value: Record<string, unknown> = { a: 1 }; value.self = value; return value; };

/** The object with its Symbol.toStringTag set to Object, so the tag alone cannot tell it apart. */
function asObject(value: object): object {
  return Object.defineProperty(value, Symbol.toStringTag, { value: 'Object' });
}

/** The Iterator global, and its helpers (Iterator.prototype.map), are not on every supported runtime. */
const IteratorBase = (globalThis as unknown as { Iterator?: new () => object }).Iterator;
const hasIteratorHelpers = typeof (IteratorBase?.prototype as { map?: unknown } | undefined)?.map === 'function';

function iteratorHelper(): object {
  return ([1].values() as unknown as { map(f: (x: number) => number): object }).map((x) => x);
}

describe('a result whose JSON form drops or nulls part of it', () => {
  for (const [label, make] of [
    ['a top-level function', () => () => 1],
    ['a top-level Symbol', () => Symbol('s')],
    ['a function nested in an object', () => ({ a: () => 1, b: 2 })],
    ['a Symbol nested in an object', () => ({ a: Symbol('x'), b: 2 })],
    ['a function and a Symbol in an array', () => [1, () => 2, Symbol('x')]],
    ['undefined in an array', () => [1, undefined]],
    ['a hole in an array', () => [1, , 3]], // eslint-disable-line no-sparse-arrays
    ['a function two levels deep', () => ({ outer: { inner: () => 1 }, keep: 'x' })],
    ['a Symbol two levels deep, inside an array', () => ({ outer: [{ inner: Symbol('x') }] })],
    ['undefined two levels deep, in an array slot', () => [{ list: [1, undefined] }]],
    ['undefined in an array a toJSON returns', () => ({ a: { toJSON: () => [undefined] } })],
    ['a function as an object property', () => ({ a: { b: () => 1 } })],
    ['a top-level toJSON that returns undefined', () => ({ toJSON: () => undefined })],
    ['a nested toJSON that returns a function', () => ({ a: { toJSON: () => () => 1 } })],
    ['NaN', () => ({ n: Number.NaN })],
    ['Infinity', () => [Number.POSITIVE_INFINITY]],
    ['a Map', () => ({ m: new Map([['k', 1]]) })],
    ['a Set', () => new Set([1])],
    // Text that is not well-formed (a lone surrogate) has no UTF-8 form: the
    // reference records such output as the tool failing.
    ['a string with a lone high surrogate', () => 'bad\ud800'],
    ['a string with a lone low surrogate', () => '\udc00 tail'],
    ['a lone surrogate in a nested string', () => ({ a: ['ok', { b: 'x\ud83d' }] })],
    ['a lone surrogate in an object key', () => ({ ['k\udfff']: 1 })],
    ['a lone surrogate in what a toJSON returns', () => ({ a: { toJSON: () => '\ud800' } })],
    ['a lone surrogate in a String object', () => ({ a: new String('\ud800') })], // eslint-disable-line no-new-wrappers
    // Built-ins whose state JSON.stringify cannot see: written as `{}`, an
    // index map, or `null`, none of which is the value.
    ['an Error', () => ({ e: new Error('boom') })],
    ['an Error subclass with its own field', () => ({ e: new (class extends Error { code = 'E1'; })('boom') })],
    ['a RegExp', () => ({ r: /x/ })],
    ['an ArrayBuffer', () => ({ b: new ArrayBuffer(2) })],
    ['a SharedArrayBuffer', () => ({ b: new SharedArrayBuffer(2) })],
    ['a DataView', () => ({ v: new DataView(new ArrayBuffer(2)) })],
    ['a Uint8Array', () => ({ u: Uint8Array.from([1, 2]) })],
    ['a Float64Array', () => [new Float64Array([0.5])]],
    ['a Promise', () => ({ p: Promise.resolve(1) })],
    ['a WeakRef', () => ({ w: new WeakRef({}) })],
    ['a FinalizationRegistry', () => ({ f: new FinalizationRegistry(() => undefined) })],
    ['a WeakMap', () => ({ w: new WeakMap() })],
    ['a WeakSet', () => ({ w: new WeakSet() })],
    ['a Map with its Symbol.toStringTag overridden', () => ({ m: Object.defineProperty(new Map([['k', 1]]), Symbol.toStringTag, { value: 'Object' }) })],
    ['a Uint8Array with its Symbol.toStringTag overridden', () => ({ u: Object.defineProperty(Uint8Array.from([1, 2]), Symbol.toStringTag, { value: 'Object' }) })],
    ['an Error with its Symbol.toStringTag overridden', () => ({ e: new (class extends Error { get [Symbol.toStringTag]() { return 'Object'; } })('boom') })],
    // From another realm, where `instanceof` against this realm's built-ins is false.
    ['an Error from another realm', () => ({ e: runInNewContext("new Error('boom')") })],
    ['a RegExp from another realm', () => ({ r: runInNewContext('/x/') })],
    ['a Promise from another realm', () => ({ p: runInNewContext('Promise.resolve(1)') })],
    ['an invalid Date', () => ({ at: new Date(Number.NaN) })],
    ['an invalid Date at the top level', () => new Date(Number.NaN)],
    ['an invalid Date in an array', () => [new Date(0), new Date(Number.NaN)]],
    // A property keyed by a Symbol is left out of the JSON form.
    ['a Symbol-keyed property', () => ({ a: 1, [Symbol('s')]: 2 })],
    ['a Symbol-keyed property two levels deep', () => ({ a: [{ b: 1, [Symbol('s')]: 2 }] })],
    // A boxed primitive is written through the same conversion JSON uses.
    ['a Number object whose Symbol.toPrimitive gives NaN', () => ({ n: new (class extends Number { [Symbol.toPrimitive]() { return Number.NaN; } })(1) })],
    ['a String object whose Symbol.toPrimitive gives a lone surrogate', () => ({ s: new (class extends String { [Symbol.toPrimitive]() { return '\ud800'; } })('ok') })],
    ['a Number object whose Symbol.toPrimitive gives a BigInt', () => ({ n: new (class extends Number { [Symbol.toPrimitive]() { return 12345678901234567000n; } })(1) })],
    ['a String object whose Symbol.toPrimitive gives a Symbol', () => ({ s: new (class extends String { [Symbol.toPrimitive]() { return Symbol('s'); } })('ok') })],
    // Only a plain object or an array is serialised as itself: any other kind
    // of object is written as `{}` or an index map, which is not the value.
    ['a Proxy of a Uint8Array', () => ({ u: new Proxy(Uint8Array.from([1, 2]), {}) })],
    ['a Proxy of a Map', () => ({ m: new Proxy(new Map([['k', 1]]), {}) })],
    ['a Proxy of an Error', () => ({ e: new Proxy(new Error('boom'), {}) })],
    ['a Proxy of a Promise', () => ({ p: new Proxy(Promise.resolve(1), {}) })],
    ['a Proxy of a Number object', () => ({ n: new Proxy(new Number(3), {}) })], // eslint-disable-line no-new-wrappers
    ['a Headers', () => ({ h: new Headers({ a: '1' }) })],
    ['a URLSearchParams', () => ({ q: new URLSearchParams('a=1') })],
    ['a Response', () => ({ r: new Response('body') })],
    ['a generator object', () => ({ g: (function* gen() { yield 1; })() })],
    ['an arguments object', () => ({ a: (function args(..._: unknown[]) { return arguments; })(1, 2) })], // eslint-disable-line prefer-rest-params
    ['a Map from another realm with its Symbol.toStringTag overridden', () => ({ m: runInNewContext("Object.defineProperty(new Map([['k', 1]]), Symbol.toStringTag, { value: 'Object' })") })],
    ['a Uint8Array from another realm with its Symbol.toStringTag overridden', () => ({ u: runInNewContext("Object.defineProperty(Uint8Array.from([1, 2]), Symbol.toStringTag, { value: 'Object' })") })],
    ['an Error from another realm with its Symbol.toStringTag overridden', () => ({ e: runInNewContext("Object.defineProperty(new Error('boom'), Symbol.toStringTag, { value: 'Object' })") })],
    // Each found by its internal slot alone: from another realm, with the tag overridden.
    ['a Map iterator from another realm with its Symbol.toStringTag overridden', () => ({ i: runInNewContext("Object.defineProperty(new Map([['k', 1]]).entries(), Symbol.toStringTag, { value: 'Object' })") })],
    ['a Set iterator from another realm with its Symbol.toStringTag overridden', () => ({ i: runInNewContext("Object.defineProperty(new Set([1]).values(), Symbol.toStringTag, { value: 'Object' })") })],
    ['a generator object from another realm with its Symbol.toStringTag overridden', () => ({ g: runInNewContext("Object.defineProperty((function* gen() { yield 1; })(), Symbol.toStringTag, { value: 'Object' })") })],
    ['an arguments object from another realm with its Symbol.toStringTag overridden', () => ({ a: runInNewContext("Object.defineProperty((function args() { return arguments; })(1, 2), Symbol.toStringTag, { value: 'Object' })") })],
    ['a BigInt object from another realm with its Symbol.toStringTag overridden', () => ({ b: runInNewContext("Object.defineProperty(Object(1n), Symbol.toStringTag, { value: 'Object' })") })],
    ['a Symbol object from another realm with its Symbol.toStringTag overridden', () => ({ s: runInNewContext("Object.defineProperty(Object(Symbol('s')), Symbol.toStringTag, { value: 'Object' })") })],
    ['a Date from another realm with its Symbol.toStringTag and toJSON overridden', () => ({ d: runInNewContext("Object.defineProperties(new Date(0), { [Symbol.toStringTag]: { value: 'Object' }, toJSON: { value: undefined } })") })],
    ['a DataView from another realm with its Symbol.toStringTag overridden', () => ({ v: runInNewContext("Object.defineProperty(new DataView(new ArrayBuffer(2)), Symbol.toStringTag, { value: 'Object' })") })],
    ['an ArrayBuffer from another realm with its Symbol.toStringTag overridden', () => ({ v: runInNewContext("Object.defineProperty(new ArrayBuffer(2), Symbol.toStringTag, { value: 'Object' })") })],
    ['a Set from another realm with its Symbol.toStringTag overridden', () => ({ v: runInNewContext("Object.defineProperty(new Set([1]), Symbol.toStringTag, { value: 'Object' })") })],
    ['a WeakMap from another realm with its Symbol.toStringTag overridden', () => ({ v: runInNewContext("Object.defineProperty(new WeakMap(), Symbol.toStringTag, { value: 'Object' })") })],
    ['a WeakSet from another realm with its Symbol.toStringTag overridden', () => ({ v: runInNewContext("Object.defineProperty(new WeakSet(), Symbol.toStringTag, { value: 'Object' })") })],
    ['a Promise from another realm with its Symbol.toStringTag overridden', () => ({ v: runInNewContext("Object.defineProperty(Promise.resolve(1), Symbol.toStringTag, { value: 'Object' })") })],
    ['a RegExp from another realm with its Symbol.toStringTag overridden', () => ({ v: runInNewContext("Object.defineProperty(/x/, Symbol.toStringTag, { value: 'Object' })") })],
    ['a CryptoKey with its Symbol.toStringTag overridden', async () => ({ k: Object.defineProperty(await webcrypto.subtle.importKey('raw', new Uint8Array([1, 2]), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']), Symbol.toStringTag, { value: 'Object' }) })],
    ['a KeyObject with its Symbol.toStringTag overridden', () => ({ k: Object.defineProperty(createSecretKey(Buffer.from('ab')), Symbol.toStringTag, { value: 'Object' }) })],
    ['a Proxy whose prototype chain never ends', () => ({ p: endless() })],
    ['an Array iterator with its Symbol.toStringTag overridden', () => ({ i: asObject([1][Symbol.iterator]()) })],
    ['a String iterator with its Symbol.toStringTag overridden', () => ({ i: asObject('ab'[Symbol.iterator]()) })],
    ['a RegExp String iterator with its Symbol.toStringTag overridden', () => ({ i: asObject('aa'.matchAll(/a/g)) })],
    ...(hasIteratorHelpers ? [['an iterator helper with its Symbol.toStringTag overridden', () => ({ i: asObject(iteratorHelper()) })]] : []),
    ['the segments of an Intl.Segmenter', () => ({ s: new Intl.Segmenter('en').segment('abc') as object })],
    ['an object inheriting from Number.prototype', () => ({ n: Object.create(Number.prototype) as object })],
    // An array is written by its indices alone: a named property is left out.
    ['an array with a named property', () => ({ a: Object.assign([1, 2], { extra: 3 }) })],
  ] as [string, () => unknown][]) {
    it(`${label}: the tool failing with the fixed text, stored and sent alike; the run continues`, async () => {
      const r = rig([], { B: make }, calls('B'));
      const { steps, response } = await stepsOf(r.runtime.streamSteps(r.session, 'go'));

      expect(response.text).toBe('Done.');
      expect(r.runs).toEqual({ B: 1 });
      const outcome = steps.filter((step) => step.type === 'tool_result');
      expect(outcome).toHaveLength(1);
      expect(outcome[0]).toMatchObject({ ok: false, refused: false, error: { code: 'tool_failed', message: FAILED } });
      expect(await storedResults(r.session)).toEqual([{ id: 'b1', result: FAILED }]);
      expect(sentResults(r.sent.at(-1)!)).toEqual([{ id: 'b1', result: FAILED }]);
    });
  }
});

describe('results with a faithful JSON form are unchanged', () => {
  for (const [label, make, text] of [
    ['a string', () => 'plain', 'plain'],
    ['a void tool (undefined)', () => undefined, 'null'],
    ['null', () => null, 'null'],
    ['a number', () => 3, '3'],
    ['an object with an array', () => ({ a: [1, 'x', null, true], b: { c: -0.5 } }), '{"a":[1,"x",null,true],"b":{"c":-0.5}}'],
    ['a Date (toJSON)', () => ({ at: new Date(0) }), '{"at":"1970-01-01T00:00:00.000Z"}'],
    ['a class instance', () => new (class { a = 1; })(), '{"a":1}'],
    ['a valid Date at the top level', () => new Date(0), '"1970-01-01T00:00:00.000Z"'],
    ['a plain object', () => ({ k: 'v', n: 1 }), '{"k":"v","n":1}'],
    ['a Number object', () => ({ n: new Number(3) }), '{"n":3}'], // eslint-disable-line no-new-wrappers
    ['a String object', () => ({ s: new String('s') }), '{"s":"s"}'], // eslint-disable-line no-new-wrappers
    ['a Boolean object', () => [new Boolean(false)], '[false]'], // eslint-disable-line no-new-wrappers
    ['a Number object whose Symbol.toPrimitive gives a finite number', () => ({ n: new (class extends Number { [Symbol.toPrimitive]() { return 7; } })(1) }), '{"n":7}'],
    ['a non-enumerable Symbol-keyed property', () => Object.defineProperty({ a: 1 }, Symbol('s'), { value: 2, enumerable: false }), '{"a":1}'],
    ['an Error with a toJSON', () => ({ e: Object.assign(new Error('x'), { toJSON(this: Error) { return { message: this.message }; } }) }), '{"e":{"message":"x"}}'],
    ['the same object twice (not a cycle)', () => { const shared = { v: 1 }; return [shared, shared]; }, '[{"v":1},{"v":1}]'],
    // An object property whose value is undefined is left out, as JSON.stringify writes it.
    ['an undefined object property', () => ({ name: 'n', note: undefined }), '{"name":"n"}'],
    ['an undefined property two levels deep', () => ({ a: { b: undefined, c: 1 } }), '{"a":{"c":1}}'],
    ['an undefined property inside an array', () => [{ b: undefined, c: 1 }], '[{"c":1}]'],
    ['an undefined property of what a toJSON returns', () => ({ a: { toJSON: () => ({ x: undefined, y: 2 }) } }), '{"a":{"y":2}}'],
    ['a property whose toJSON returns undefined', () => ({ a: { toJSON: () => undefined }, b: 1 }), '{"b":1}'],
    // A surrogate PAIR is well-formed text (an emoji), kept as it is.
    ['a string with a surrogate pair', () => 'ok \ud83d\ude00', 'ok \ud83d\ude00'],
    ['a surrogate pair nested, and in a key', () => ({ ['\ud83d\ude00']: ['\ud83d\ude00'] }), '{"\ud83d\ude00":["\ud83d\ude00"]}'],
    ['an object with no prototype', () => Object.assign(Object.create(null) as object, { a: 1 }), '{"a":1}'],
    ['an Array subclass instance', () => ({ a: (class List extends Array<number> {}).from([1, 2]) }), '{"a":[1,2]}'],
    ['a Proxy of an array', () => ({ a: new Proxy([1, 2], {}) }), '{"a":[1,2]}'],
    ['a Proxy of a plain object', () => new Proxy({ a: 1 }, {}), '{"a":1}'],
    ['a plain object from another realm', () => runInNewContext('({ a: [1, { b: 2 }] })'), '{"a":[1,{"b":2}]}'],
    ...(IteratorBase !== undefined ? [['a class instance extending Iterator, with its tag set to Object', () => ({ i: new (class Counter extends IteratorBase { a = 1; get [Symbol.toStringTag]() { return 'Object'; } next(): IteratorResult<number> { return { done: true, value: undefined }; } })() }), '{"i":{"a":1}}']] : []),
  ] as [string, () => unknown, string][]) {
    it(`${label}: recorded as its JSON text, ok`, async () => {
      const r = rig([], { B: make }, calls('B'));
      const { steps } = await stepsOf(r.runtime.streamSteps(r.session, 'go'));

      expect(steps.filter((step) => step.type === 'tool_result')[0]).toMatchObject({ ok: true });
      expect(await storedResults(r.session)).toEqual([{ id: 'b1', result: text }]);
      expect(sentResults(r.sent.at(-1)!)).toEqual([{ id: 'b1', result: text }]);
    });
  }

  it('the serialiser itself: one text, or nothing', () => {
    expect(resultText('s')).toBe('s');
    expect(resultText(undefined)).toBe('null');
    expect(resultText({ '': undefined, a: 1 })).toBe('{"a":1}');
    expect(resultText([undefined])).toBeUndefined();
    expect(resultText({ a: [1, { b: 'c' }] })).toBe('{"a":[1,{"b":"c"}]}');
    expect(resultText({ a: [1, { b: () => 1 }] })).toBeUndefined();
    expect(resultText(10n)).toBeUndefined();
    expect(resultText(cyclic())).toBeUndefined();
  });
});

describe('a step with one good call and one result that cannot be serialised', () => {
  for (const [kind, make] of [['a BigInt', () => 10n], ['a cycle', cyclic], ['a nested function', () => ({ a: () => 1 })]] as [string, () => unknown][]) {
    it(`ungated, B returns ${kind}: A's result is kept, B fails, each runs once, across later sends`, async () => {
      const r = rig([], { A: () => 'a-ok', B: make }, calls('A', 'B'));
      const { steps, response } = await stepsOf(r.runtime.streamSteps(r.session, 'go'));

      expect(response.text).toBe('Done.');
      expect(steps.filter((step) => step.type === 'tool_result').map((step) => [step.toolCallId, step.ok])).toEqual([['a1', true], ['b1', false]]);
      await r.runtime.send(r.session, '');
      await r.runtime.send(r.session, 'next');

      expect(r.runs).toEqual({ A: 1, B: 1 });
      expect(await storedResults(r.session)).toEqual([{ id: 'a1', result: 'a-ok' }, { id: 'b1', result: FAILED }]);
      for (const request of r.sent.slice(1)) {
        expect(sentResults(request)).toEqual([{ id: 'a1', result: 'a-ok' }, { id: 'b1', result: FAILED }]);
        expect(JSON.stringify(request.messages)).not.toContain('interrupted');
      }
    });

    it(`both approved, B returns ${kind}: A's result is kept, B fails, each runs once, across resumes`, async () => {
      const r = rig(['A', 'B'], { A: () => 'a-ok', B: make }, calls('A', 'B'));
      const parked = await r.runtime.send(r.session, 'go');
      expect(parked.pendingApprovals).toHaveLength(2);
      for (const pending of parked.pendingApprovals) await recordApproval(r.session, pending.id, true);

      const resumed = await r.runtime.send(r.session, '');
      expect(resumed.text).toBe('Done.');
      await r.runtime.send(r.session, '');
      await r.runtime.send(r.session, '');

      expect(r.runs).toEqual({ A: 1, B: 1 });
      const stored = await storedResults(r.session);
      expect(stored).toEqual([{ id: 'a1', result: 'a-ok' }, { id: 'b1', result: FAILED }]);
      for (const request of r.sent.slice(1)) {
        expect(sentResults(request)).toEqual([{ id: 'a1', result: 'a-ok' }, { id: 'b1', result: FAILED }]);
        expect(JSON.stringify(request.messages)).not.toContain('interrupted');
      }
    });
  }
});

describe('a large result', () => {
  const rows = Array.from({ length: 50_000 }, (_, i) => ({ i, s: `row ${i}`, a: [i], n: null }));

  /** The fastest of a few runs, in milliseconds, after one run to warm up. */
  function fastest(run: () => unknown): number {
    run();
    let best = Infinity;
    for (let attempt = 0; attempt < 3; attempt += 1) {
      const started = performance.now();
      run();
      best = Math.min(best, performance.now() - started);
    }
    return best;
  }

  // The check is a few constant-time look-ups per value, not an exception
  // thrown and caught per object. Measured against JSON.stringify with a
  // replacer that does nothing, in the same process, so the bound holds
  // however fast the machine running it is.
  it('the check costs a small multiple of serialising with a replacer that does nothing', () => {
    expect(resultText(rows)).toBe(JSON.stringify(rows));
    const checked = fastest(() => resultText(rows));
    const baseline = fastest(() => JSON.stringify(rows, (_key, value: unknown) => value));

    expect(checked / baseline).toBeLessThan(40);
  }, 60_000);

  it('50,000 rows through a registered tool are recorded as their JSON text', async () => {
    const r = rig([], { B: () => rows }, calls('B'));
    const started = performance.now();
    const { steps } = await stepsOf(r.runtime.streamSteps(r.session, 'go'));
    const elapsed = performance.now() - started;

    expect(steps.filter((step) => step.type === 'tool_result')[0]).toMatchObject({ ok: true });
    expect(await storedResults(r.session)).toEqual([{ id: 'b1', result: JSON.stringify(rows) }]);
    // A guard against a hang only: the relative bound above is the measure.
    expect(elapsed).toBeLessThan(10_000);
  }, 60_000);
});
