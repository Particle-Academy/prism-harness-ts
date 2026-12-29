import type { JsonObject, JsonValue } from './json.js';

/**
 * The characters ignored at both ends of an id when it is asked whether a
 * question could mean a call: controls, spaces and characters that show
 * nothing, which an app may cut off on the way. Spelled out by codepoint, as
 * ranges, the same in every Prism language. One in the middle of an id counts.
 */
const ENDS: readonly (readonly [number, number])[] = [
  [0x0000, 0x0020], [0x007F, 0x00A0], [0x1680, 0x1680], [0x2000, 0x200A], [0x2028, 0x2028], [0x2029, 0x2029],
  [0x202F, 0x202F], [0x205F, 0x205F], [0x3000, 0x3000], [0x00AD, 0x00AD], [0x034F, 0x034F], [0x061C, 0x061C],
  [0x115F, 0x115F], [0x1160, 0x1160], [0x17B4, 0x17B4], [0x17B5, 0x17B5], [0x180B, 0x180F], [0x200B, 0x200F],
  [0x202A, 0x202E], [0x2060, 0x206F], [0x3164, 0x3164], [0xFE00, 0xFE0F], [0xFEFF, 0xFEFF], [0xFFA0, 0xFFA0],
  [0xFFF0, 0xFFF8], [0x1BCA0, 0x1BCA3], [0x1D173, 0x1D17A], [0xE0000, 0xE0FFF], [0x2800, 0x2800], [0x1D159, 0x1D159],
];

/** An id, or any other stored value, as text: the one reading of it everywhere. @internal */
export function text(value: JsonValue | undefined): string {
  return typeof value === 'string' ? value : value === undefined || value === null ? '' : JSON.stringify(value);
}

const atAnEnd = (character: string): boolean => { const point = character.codePointAt(0)!; return ENDS.some(([first, last]) => point >= first && point <= last); };

/**
 * An id without those characters at its ends. Only to find which call a
 * question could mean, never to match one, and never sent. Null for an id that
 * is not valid text: it looks like no other.
 */
function bare(id: string): string | null {
  if (/\p{Surrogate}/u.test(id)) return null;
  const characters = [...id];
  let first = 0;
  let end = characters.length;
  while (first < end && atAnEnd(characters[first]!)) first += 1;
  while (end > first && atAnEnd(characters[end - 1]!)) end -= 1;
  return characters.slice(first, end).join('');
}

/** Whether an id holds nothing but those characters, or nothing at all. @internal */
export function showsNothing(id: string): boolean {
  return bare(id) === '';
}

/** Whether two ids differ by nothing but those characters at their ends. @internal */
export function looksLike(one: string, other: string): boolean {
  const looks = bare(one);
  return looks !== null && looks === bare(other);
}

/** An id as a number keeps it: a whole number of 2^53 or more can lose its last digits when it is stored as one. */
function asNumber(id: string): string {
  return /^-?\d+$/.test(id) && !Number.isSafeInteger(Number(id)) ? String(Number(id)) : id;
}

/** Whether two ids differ, and one of them is what a number keeps of the other. @internal */
export function losesDigits(one: string, other: string): boolean {
  return one !== other && (asNumber(one) === other || asNumber(other) === one);
}

/** The places of `ids` by what `by` says of each; none for null. */
function placesBy(ids: readonly string[], by: (id: string) => string | null): Map<string, number[]> {
  const places = new Map<string, number[]>();
  ids.forEach((id, place) => {
    const key = by(id);
    if (key === null) return;
    const held = places.get(key);
    if (held === undefined) places.set(key, [place]);
    else held.push(place);
  });
  return places;
}

/**
 * The questions of a step that could mean each of its calls, by the call's
 * place, where it is not clear which of them does: a question whose id fits no
 * call exactly could mean every call whose id looks the same, also one with an
 * exact question of its own; and several questions can name one call. Such a
 * call does not run on any answer. A question under the call's second id is
 * one of them (`secondQuestions`). A question without an id, in a step where no
 * call is without one, could mean every call of the step. A question with an id
 * that looks like no call's is not found here: it stops every call of the newest
 * step that waits (`asksAboutNoCall` in thread-rows.ts). Two calls whose ids
 * look the same stop nothing when each has its own exact question.
 *
 * Each value holds the places of those questions in `requests`.
 *
 * @internal
 */
export function unclearQuestions(calls: readonly JsonObject[], requests: readonly JsonObject[]): Map<number, number[]> {
  const ids = calls.map((call) => text(call.id));
  const carriers = placesBy(ids, (id) => id);
  const asked = requests.map((request) => text(request.tool_call_id));
  const exact = placesBy(asked, (id) => id);
  const strays = placesBy(asked, (id) => (carriers.has(id) ? null : bare(id)));
  const unnamed = !strays.has('') || ids.some((id) => bare(id) === '') ? [] : strays.get('')!;
  const bySecondId = [...secondQuestions(calls, requests)];
  const found = new Map<number, number[]>();
  ids.forEach((id, place) => {
    const own = exact.get(id) ?? [];
    const looks = strays.size === 0 ? null : bare(id);
    const alike = [...(looks === null ? [] : strays.get(looks) ?? []), ...unnamed];
    // Several calls with one id are told apart, or not, by the rules for them.
    const several = own.length > 1 && carriers.get(id)!.length === 1;
    const second = bySecondId.flatMap(([question, places]) => (places.includes(place) ? [question] : []));
    if (alike.length > 0 || several || second.length > 0) found.set(place, [...own, ...alike, ...second].sort((one, other) => one - other));
  });
  return found;
}

/**
 * The questions of a step that name a call by its second id (`result_id`), by
 * their place in `requests`, with the places of the calls: an id no call has as
 * its own, for a call that has a question under its own id too. A question that
 * is the only one about its call starts nothing under a second id.
 *
 * @internal
 */
export function secondQuestions(calls: readonly JsonObject[], requests: readonly JsonObject[]): Map<number, number[]> {
  const asked = requests.map((request) => text(request.tool_call_id));
  const found = new Map<number, number[]>();
  asked.forEach((id, question) => {
    if (id === '') return;
    const places = calls.flatMap((call, place) => (call.result_id === id && asked.includes(text(call.id)) ? [place] : []));
    if (places.length > 0 && callsMeant(calls, id).length === 0) found.set(question, places);
  });
  return found;
}

/**
 * The places of the calls a question naming `asked` could mean: those with
 * exactly that id; with none, those whose id looks the same; and for a question
 * without an id, in a step where no call is without one, every call.
 *
 * @internal
 */
export function callsMeant(calls: readonly JsonObject[], asked: string): number[] {
  const ids = calls.map((call) => text(call.id));
  const exact = ids.flatMap((id, place) => (id === asked ? [place] : []));
  if (exact.length > 0) return exact;
  const looks = bare(asked);
  if (looks === null) return [];
  const alike = ids.flatMap((id, place) => (bare(id) === looks ? [place] : []));
  return alike.length === 0 && looks === '' ? ids.map((_id, place) => place) : alike;
}

/**
 * The questions of a step, each under a place of its own instead of the id it
 * names. Several of them for one call stop that call (`unclearQuestions`), and
 * no other call of the step.
 *
 * @internal
 */
export function questionsApart(requests: readonly JsonObject[]): JsonObject[] {
  return requests.map((request, at) => ({ ...request, tool_call_id: `question ${at}` }));
}
