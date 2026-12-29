import { isDeepStrictEqual } from 'node:util';
import { isJsonObject, type JsonObject, type JsonValue } from './json.js';
import type { AgentMode } from './modes.js';
import type { Subagent } from './subagents.js';

/**
 * What a question was asked about: the subagent its tool was, as it was
 * declared then.
 *
 * A person who approves a call of a subagent approves THAT subagent: its mode,
 * its budget, the agent it runs as. The step stores the whole declaration
 * beside its questions, and a yes starts the call only while the mode of the
 * turn that carries it out declares the same. The stored form is the same in
 * every language of the harness.
 */

/**
 * On the assistant row that asks: `[{tool, subagent}]`, one entry for each
 * tool a question is about. `subagent` is the whole declaration, null where
 * the name was no subagent, or false where the declaration cannot be written.
 * It counts only on a row the harness wrote.
 *
 * @internal
 */
export const ASKED_SUBAGENTS_KEY = 'harness_asked_subagents';

const isText = (value: JsonValue): boolean => typeof value === 'string' && !/\p{Surrogate}/u.test(value);
const isNumber = (value: JsonValue): boolean => typeof value === 'number' && Number.isFinite(value);
const isWhole = (value: JsonValue): boolean => Number.isInteger(value);
const orNull = (kind: (value: JsonValue) => boolean) => (value: JsonValue): boolean => value === null || kind(value);

const FIELDS: Readonly<Record<string, (value: JsonValue) => boolean>> = {
  description: isText,
  mode: isText,
  max_steps: isWhole,
  max_cost_usd: orNull(isNumber),
  max_seconds: orNull(isNumber),
  max_output_tokens_per_call: orNull(isWhole),
  max_tool_calls: orNull(isWhole),
  scope: isText,
  provider: orNull(isText),
  model: orNull(isText),
  agent: orNull(isText),
  inherit_session_model: (value) => typeof value === 'boolean',
};

function readable(form: JsonValue | undefined): form is JsonObject {
  return isJsonObject(form) && Object.keys(form).length === Object.keys(FIELDS).length
    && Object.entries(FIELDS).every(([field, kind]) => Object.hasOwn(form, field) && kind(form[field]!));
}

/** The declaration in the stored form: all of it, or false for one that cannot be written. */
function written(subagent: Subagent): JsonObject | false {
  const { budget } = subagent;
  const form: JsonObject = {
    description: subagent.description,
    mode: subagent.mode,
    max_steps: budget.maxSteps,
    max_cost_usd: budget.maxCostUsd,
    max_seconds: budget.maxSeconds,
    max_output_tokens_per_call: budget.maxOutputTokensPerCall,
    // A subagent of this harness has no limit of its own on its tool calls.
    max_tool_calls: null,
    scope: subagent.scopeSuffix ?? subagent.name,
    provider: subagent.provider,
    model: subagent.model,
    agent: subagent.agent,
    inherit_session_model: subagent.inheritSessionModel,
  };

  return readable(form) ? form : false;
}

/** Whether two forms are the same declaration. Every field has one kind, so no text equals a number and no number a boolean. */
function same(one: JsonValue | undefined, other: JsonValue | undefined): boolean {
  return readable(one) && readable(other) && Object.keys(FIELDS).every((field) => one[field] === other[field]);
}

/** The subagent a mode declares under a name, and undefined for none. @internal */
export function subagentIn(mode: AgentMode, name: string): Subagent | undefined {
  return Object.hasOwn(mode.subagents, name) ? mode.subagents[name] : undefined;
}

/** Whether two declarations say the same; none is the same as none. @internal */
export function sameSubagent(one: Subagent | undefined, other: Subagent | undefined): boolean {
  if (one === undefined || other === undefined) return one === other;

  return isDeepStrictEqual(one, other) || same(written(one), written(other));
}

/**
 * What a step stores beside its questions about `tools`. `subagentOf` gives
 * the subagent the mode has under a name, and undefined for none.
 *
 * @internal
 */
export function askedSubagents(tools: readonly string[], subagentOf: (tool: string) => Subagent | undefined): JsonObject[] {
  return [...new Set(tools)].map((tool) => {
    const subagent = subagentOf(tool);

    return { tool, subagent: subagent === undefined ? null : written(subagent) };
  });
}

/** What of the session a step stored without the declaration is judged by. @internal */
export interface WithoutDeclaration {
  /** The run the step was recorded in. */
  runId: string | null;
  /** The run the session had before this one. */
  before: { id: string; mode?: string | null } | null;
  /** The mode of this turn. */
  mode: string;
  /** Whether any mode of the session's agent declares a subagent under the name. */
  declaredSomewhere: boolean;
}

/**
 * Whether the question about `tool` in `row` was about `now`, what the mode
 * has under that name. A step stored without the declaration counts for a name
 * no mode has a subagent under, and otherwise only while the session still
 * holds the run that asked, and in the mode of that run.
 *
 * @internal
 */
export function wasAskedAbout(row: JsonObject, tool: string, now: Subagent | undefined, without: WithoutDeclaration): boolean {
  if (!Object.hasOwn(row, ASKED_SUBAGENTS_KEY)) {
    if (now === undefined && !without.declaredSomewhere) return true;

    return without.runId !== null && without.before?.id === without.runId && without.before.mode === without.mode;
  }
  const entries = row[ASKED_SUBAGENTS_KEY];
  if (!Array.isArray(entries) || !entries.every((entry): entry is JsonObject => isJsonObject(entry) && typeof entry.tool === 'string')) return false;
  if (new Set(entries.map((entry) => entry.tool)).size !== entries.length) return false;
  const asked = entries.find((entry) => entry.tool === tool)?.subagent;
  if (asked === null || now === undefined) return asked === null && now === undefined;

  return same(asked, written(now));
}
