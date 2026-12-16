import type { JsonObject } from './json.js';
import type { HarnessTool } from './tools.js';

/**
 * One offered tool, as a model client sees it: what to describe to a
 * provider, and nothing that runs.
 *
 * A client DESCRIBES tools and never runs them. The harness is the only place
 * an offered tool executes, after its gates and approvals; a client that was
 * handed the tool itself could run one a person has not approved, and so could
 * an SDK that executes tool calls on its own. So this is plain, frozen data: no
 * handler, no method, no getter, and no reference back to the tool or the
 * registry it came from.
 */
export interface LlmToolDescriptor {
  readonly name: string;
  readonly description: string | null;
  /** JSON Schema for the arguments, or null when the tool declares none. */
  readonly parameters: Readonly<JsonObject> | null;
}

/**
 * The descriptors for a turn's offered tools, in offer order.
 *
 * The schema is read from the tool's `parametersAsSchema()` when it has one,
 * else from a `parameters` JSON object, then copied by a JSON round trip: the
 * copy holds only plain objects, arrays and scalars, so nothing callable or
 * tool-owned survives it. Everything returned is deeply frozen.
 *
 * @internal Built by the runtime for each model request.
 */
export function toolDescriptors(tools: readonly HarnessTool[]): readonly LlmToolDescriptor[] {
  return Object.freeze(tools.map(describe));
}

function describe(tool: HarnessTool): LlmToolDescriptor {
  const description = (tool as { description?: unknown }).description;

  return Object.freeze({
    name: String(tool.name),
    description: typeof description === 'string' ? description : null,
    parameters: toolSchema(tool),
  });
}

/**
 * The tool's argument schema as a deep, frozen JSON copy, or null.
 *
 * @internal Also carried through `authorizedTool()`, so a wrapped tool is
 * described with its schema.
 */
export function toolSchema(tool: HarnessTool): Readonly<JsonObject> | null {
  const source = tool as { parametersAsSchema?: unknown; parameters?: unknown };
  const declared: unknown = typeof source.parametersAsSchema === 'function'
    ? (source.parametersAsSchema as () => unknown).call(tool)
    : source.parameters;
  if (typeof declared !== 'object' || declared === null || Array.isArray(declared)) return null;

  const copy: unknown = JSON.parse(JSON.stringify(declared));

  return typeof copy === 'object' && copy !== null && !Array.isArray(copy) ? deepFreeze(copy as JsonObject) : null;
}

function deepFreeze<T>(value: T): T {
  if (typeof value === 'object' && value !== null) {
    for (const child of Object.values(value)) deepFreeze(child);
    Object.freeze(value);
  }

  return value;
}
