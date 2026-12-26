import { createHash } from 'node:crypto';
import type { JsonObject, JsonValue } from './json.js';
import { text } from './unclear-questions.js';

const isObject = (value: unknown): value is JsonObject => typeof value === 'object' && value !== null && !Array.isArray(value);

/**
 * Whether the content stored with a step does not show that one of its calls is
 * for the application to run: no `tool_use` block after the last `fallback`
 * block is the call, or the call is a tool the provider runs itself. An
 * approval of such a call expires. A step without such content is not judged.
 *
 * A call that the content does not place after the last `fallback` block is
 * never guessed to be the application's.
 *
 * @internal
 */
export function notShownByContent(content: JsonValue | undefined, call: { id: string; name: string }): boolean {
  if (!isObject(content) || !Array.isArray(content.content_blocks)) return false;
  const blocks = content.content_blocks.filter(isObject);
  if (blocks.some((block) => (block.type === 'server_tool_use' || block.type === 'mcp_tool_use') && call.id !== '' && text(block.id) === call.id)) return true;
  const fallback = blocks.map((block) => block.type).lastIndexOf('fallback');
  return fallback !== -1 && !blocks.slice(fallback + 1).some((block) => block.type === 'tool_use' && text(block.id) === call.id && block.name === call.name);
}

/**
 * Whether an approval of `asked`, a call of a stored step, expires. It stands
 * for a call the stored step shows as the application's. A streamed step has no
 * content to read, so its calls are read instead: an id of a tool the provider
 * runs (`srvtoolu_`, and `mcptoolu_`, which Anthropic documents and no recorded
 * reply shows here) expires, and so does an Anthropic id (`toolu_`) followed by
 * a call that holds nothing.
 *
 * @internal
 */
export function approvalExpires(step: JsonObject | undefined, asked: { id: string; name: string }): boolean {
  if (step === undefined || !Array.isArray(step.tool_calls)) return false;
  // A client can hand back a call without an id, or with a number: read as text, as everywhere.
  const call = { id: text(asked.id), name: asked.name };
  const at = step.tool_calls.findIndex((one) => isObject(one) && text(one.id) === call.id && one.name === call.name);
  if (call.id.startsWith('srvtoolu_') || call.id.startsWith('mcptoolu_')) return true;
  if (call.id.startsWith('toolu_') && step.tool_calls.slice(at + 1).some((later) => isObject(later) && later.id === '' && later.name === '' && isObject(later.arguments) && Object.keys(later.arguments).length === 0)) return true;
  return notShownByContent(step.additional_content, call);
}

/** What the model reads of a call that needs no approval and that its reply does not show as the application's. @internal */
export function notForTheApp(tool: string): string {
  return `Not run: it is not clear that this call to ${tool} is for this application to run. `
    + 'Call the tool again if it is still needed.';
}

/** What the model reads of a call whose approval expired. @internal */
export function expiredApproval(tool: string): string {
  return `Not run: the approval for ${tool} has expired. `
    + 'Call the tool again if it is still needed, and the person will be asked to approve it again.';
}

/**
 * RFC 8785 (JCS) canonical JSON: keys sorted by UTF-16 code units, no
 * whitespace, ECMAScript number formatting. The same bytes in every language,
 * so the same arguments give the same digest.
 */
export function canonicalJson(value: unknown): string {
  if (value === null) return 'null';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) throw new TypeError('Canonical JSON has no representation for a non-finite number.');
    return JSON.stringify(value);
  }
  if (typeof value === 'string') return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map((item) => canonicalJson(item)).join(',')}]`;
  if (typeof value === 'object') {
    const record = value as Record<string, unknown>;
    const keys = Object.keys(record).filter((key) => record[key] !== undefined).sort();
    return `{${keys.map((key) => `${JSON.stringify(key)}:${canonicalJson(record[key])}`).join(',')}}`;
  }
  throw new TypeError(`Canonical JSON has no representation for a ${typeof value}.`);
}

/** `sha256:` and the hex sha256 of the arguments' canonical JSON. Never the arguments. */
export function argsDigest(args: unknown): string {
  return `sha256:${createHash('sha256').update(canonicalJson(args ?? {}), 'utf8').digest('hex')}`;
}
