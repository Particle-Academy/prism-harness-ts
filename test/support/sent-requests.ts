import type { JsonObject, JsonValue } from '../../src/index.js';

// What a prism client would put on the wire for the messages the harness
// hands it (G-387 round 18; the reference's tests/Support/SentRequests.php).
// This package has no provider client of its own, so these are the three
// request shapes as prism-ts maps them, kept to what the round-17 and
// round-18 invariants read: item ids and the pairing of calls with results.
//
//  - OpenAI Responses: an assistant row's additional_content.output_items as
//    given; otherwise a reasoning item (a call's reasoning_id), a message
//    item (the text) and one function_call item per call
//    ({id, call_id: result_id ?? id}); a result is a function_call_output
//    {call_id: tool_call_result_id ?? tool_call_id}.
//  - OpenAI Chat Completions: tool_calls[*].id; a result is a tool message
//    {tool_call_id}.
//  - Anthropic Messages: content_blocks as given (from the last 'fallback'
//    block on, when there is one); otherwise a text block and one tool_use
//    block per call; a result is a tool_result block {tool_use_id}.

type Body = JsonObject;
export type Provider = 'openai_responses' | 'openai_chat' | 'anthropic';
export const PROVIDERS: readonly Provider[] = ['openai_responses', 'openai_chat', 'anthropic'];

const isObject = (value: unknown): value is JsonObject => typeof value === 'object' && value !== null && !Array.isArray(value);
const objects = (value: JsonValue | undefined): JsonObject[] => (Array.isArray(value) ? value.filter(isObject) : []);
const str = (value: JsonValue | undefined): string => (typeof value === 'string' ? value : '');

export function body(provider: Provider, messages: readonly JsonObject[]): Body {
  // A call the harness flags `arguments_malformed` (its arguments recorded as
  // "]") is refused before any request is built, for every provider. Stricter
  // than prism-ts 0.13.0, which refuses one no result answers and sends an
  // answered one with empty arguments; neither sends "]" or the model's text.
  for (const row of messages) {
    if (row.type === 'assistant' && objects(row.tool_calls).some((call) => call.arguments_malformed === true)) {
      throw new Error('malformed_tool_call_arguments: a tool call\'s stored arguments are not usable, so the request is not sent.');
    }
  }
  switch (provider) {
    case 'openai_responses': return { input: messages.flatMap(responsesItems) };
    case 'openai_chat': return { messages: messages.flatMap(chatMessages) };
    case 'anthropic': return { messages: messages.flatMap(anthropicMessages) };
  }
}

function responsesItems(row: JsonObject): JsonValue[] {
  if (row.type === 'user' || row.type === 'system') return [{ role: row.type, content: str(row.content) }];
  if (row.type === 'tool_result') {
    return objects(row.tool_results).map((entry) => ({ type: 'function_call_output', call_id: str(entry.tool_call_result_id) || str(entry.tool_call_id), output: str(entry.result) }));
  }
  if (row.type !== 'assistant') return [];
  const additional = isObject(row.additional_content) ? row.additional_content : {};
  if (Array.isArray(additional.output_items)) return additional.output_items as JsonValue[];
  const calls = objects(row.tool_calls);
  const items: JsonValue[] = [];
  for (const id of new Set(calls.map((call) => str(call.reasoning_id)).filter((id) => id !== ''))) items.push({ type: 'reasoning', id, summary: [] });
  if (str(row.content) !== '') items.push({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: str(row.content) }] });
  for (const call of calls) items.push({ type: 'function_call', id: str(call.id), call_id: str(call.result_id) || str(call.id), name: str(call.name), arguments: JSON.stringify(call.arguments ?? {}) });
  return items;
}

function chatMessages(row: JsonObject): JsonValue[] {
  if (row.type === 'user' || row.type === 'system') return [{ role: row.type, content: str(row.content) }];
  if (row.type === 'tool_result') return objects(row.tool_results).map((entry) => ({ role: 'tool', tool_call_id: str(entry.tool_call_id), content: str(entry.result) }));
  if (row.type !== 'assistant') return [];
  const calls = objects(row.tool_calls);
  return [{ role: 'assistant', content: str(row.content), ...(calls.length === 0 ? {} : { tool_calls: calls.map((call) => ({ id: str(call.id), type: 'function', function: { name: str(call.name), arguments: JSON.stringify(call.arguments ?? {}) } })) }) }];
}

function anthropicMessages(row: JsonObject): JsonValue[] {
  if (row.type === 'user') return [{ role: 'user', content: [{ type: 'text', text: str(row.content) }] }];
  if (row.type === 'system') return [];
  if (row.type === 'tool_result') {
    const results = objects(row.tool_results);
    return results.length === 0 ? [] : [{ role: 'user', content: results.map((entry) => ({ type: 'tool_result', tool_use_id: str(entry.tool_call_id), content: str(entry.result) })) }];
  }
  if (row.type !== 'assistant') return [];
  const additional = isObject(row.additional_content) ? row.additional_content : {};
  if (Array.isArray(additional.content_blocks)) {
    const blocks = objects(additional.content_blocks);
    const fallback = blocks.map((block) => block.type).lastIndexOf('fallback');
    return [{ role: 'assistant', content: fallback === -1 ? blocks : blocks.slice(fallback + 1) }];
  }
  const content: JsonValue[] = [];
  if (str(row.content) !== '') content.push({ type: 'text', text: str(row.content) });
  for (const call of objects(row.tool_calls)) content.push({ type: 'tool_use', id: str(call.id), name: str(call.name), input: isObject(call.arguments) ? call.arguments : {} });
  return content.length === 0 ? [] : [{ role: 'assistant', content }];
}

/** Every non-empty provider item id the body carries more than once (r18-READY section 1's invariant). */
export function duplicateIds(provider: Provider, sent: Body): string[] {
  const ids: string[] = [];
  if (provider === 'openai_responses') {
    for (const item of objects(sent.input)) {
      if (str(item.id) !== '') ids.push(str(item.id));
      if (item.type === 'function_call' && str(item.call_id) !== '') ids.push(`call_id:${str(item.call_id)}`);
    }
  } else if (provider === 'openai_chat') {
    for (const message of objects(sent.messages)) for (const call of objects(message.tool_calls)) if (str(call.id) !== '') ids.push(str(call.id));
  } else {
    for (const message of objects(sent.messages)) for (const block of objects(message.content)) if (block.type === 'tool_use' && str(block.id) !== '') ids.push(str(block.id));
  }
  const seen = new Set<string>();
  const twice = new Set<string>();
  for (const id of ids) (seen.has(id) ? twice : seen).add(id);
  return [...twice];
}

/** Every call the body carries that is NOT answered exactly once in the result run directly after it (the round-17 invariant). */
/** The first function_call item of the consecutive run holding items[at]. */
function start(items: JsonObject[], at: number): number {
  let first = at;
  while (first > 0 && items[first - 1]!.type !== 'function_call_output' && items[first - 1]!.role === undefined) first -= 1;
  return first;
}

export function unanswered(provider: Provider, sent: Body): string[] {
  const out: string[] = [];
  if (provider === 'openai_responses') {
    const items = objects(sent.input);
    items.forEach((item, at) => {
      if (item.type !== 'function_call') return;
      // The calls of one turn are consecutive items; their outputs follow them.
      let end = at;
      while (end + 1 < items.length && items[end + 1]!.type !== 'function_call_output' && items[end + 1]!.role === undefined) end += 1;
      const outputs: string[] = [];
      for (let next = end + 1; next < items.length && items[next]!.type === 'function_call_output'; next += 1) outputs.push(str(items[next]!.call_id));
      const asked = items.slice(start(items, at), end + 1).filter((other) => other.type === 'function_call' && str(other.call_id) === str(item.call_id)).length;
      if (outputs.filter((id) => id === str(item.call_id)).length !== asked) out.push(str(item.call_id));
    });
  } else if (provider === 'openai_chat') {
    const messages = objects(sent.messages);
    messages.forEach((message, at) => {
      const calls = objects(message.tool_calls);
      if (calls.length === 0) return;
      const answers: string[] = [];
      for (let next = at + 1; next < messages.length && messages[next]!.role === 'tool'; next += 1) answers.push(str(messages[next]!.tool_call_id));
      for (const call of calls) if (answers.filter((id) => id === str(call.id)).length !== calls.filter((other) => str(other.id) === str(call.id)).length) out.push(str(call.id));
    });
  } else {
    const messages = objects(sent.messages);
    messages.forEach((message, at) => {
      const uses = objects(message.content).filter((block) => block.type === 'tool_use');
      if (message.role !== 'assistant' || uses.length === 0) return;
      const next = messages[at + 1];
      const answers = next?.role === 'user' ? objects(next.content).filter((block) => block.type === 'tool_result').map((block) => str(block.tool_use_id)) : [];
      for (const use of uses) if (answers.filter((id) => id === str(use.id)).length !== uses.filter((other) => str(other.id) === str(use.id)).length) out.push(str(use.id));
    });
  }
  return out;
}
