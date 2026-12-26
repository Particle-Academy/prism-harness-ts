import type { JsonObject } from './json.js';
import type { PrismHarness } from './harness.js';
import type { AgentRuntime } from './runtime.js';
import type { Session } from './session.js';
import { MAX_DEPTH, RunContext, type Subagent } from './subagents.js';
import type { HarnessTool } from './tools.js';
import { HarnessError } from './errors.js';
import { markRefused } from './refusals.js';

export type SubagentOutcome =
  /** It ran and returned. */
  | 'completed'
  /** The tree had nothing left to spend. */
  | 'exhausted'
  /** The tree was stopped. */
  | 'cancelled'
  /** Refused before it began — depth, most often. */
  | 'denied'
  /** It ran and threw. */
  | 'failed';

export interface SubagentResult {
  subagent: string;
  runId: string;
  parentRunId: string;
  outcome: SubagentOutcome;
  text: string;
  /** What to hand back to the model as the tool's result. */
  toToolResult(): string;
}

/**
 * Turns a declared `Subagent` into a TOOL the parent run can call.
 *
 * The parent is mid-run and holding its own session lock when this executes.
 * Everything here is arranged so that fact stays harmless:
 *
 *  - the child resolves its OWN session address, so it takes a different lock;
 *  - the child's authority comes from its declared mode, never the parent's;
 *  - the child's budget is drawn from the tree's remaining allowance;
 *  - EVERY way the child can end returns a framed result rather than throwing,
 *    because the parent is a legitimate audience for "that did not work" and
 *    tearing down the parent run would discard work it had already done.
 */
export class SubagentRunner {
  constructor(
    private readonly harness: PrismHarness,
    private readonly runtime: AgentRuntime,
  ) {}

  tool(subagent: Subagent, parent: Session, context: RunContext, parentRunId: string): HarnessTool {
    return {
      name: subagent.name,
      description: subagent.description,
      handle: async (args: JsonObject): Promise<string> => {
        if (parent.agent !== null && Object.keys(args).some(key => key !== 'task')) {
          throw HarnessError.runNotPermitted('Named subagent input may contain only task. Identity changes require an explicit host-owned delegation binding.');
        }
        const asked = args.task ?? '';
        if (typeof asked !== 'string' || args.task === null) {
          markRefused();
          return `The [${subagent.name}] subagent did not start: its task has to be text.`;
        }

        const result = await this.run(subagent, parent, context, parentRunId, asked);

        // The tree refusing to let a child run is a gate, not the child's
        // failure: said here, so a run step reports it as one.
        if (result.outcome === 'exhausted' || result.outcome === 'cancelled' || result.outcome === 'denied') markRefused();

        return result.toToolResult();
      },
    };
  }

  async run(
    subagent: Subagent,
    parent: Session,
    context: RunContext,
    parentRunId: string,
    task: string,
  ): Promise<SubagentResult> {
    const runId = `run_${Math.random().toString(16).slice(2, 14)}`;

    // Checked BEFORE spawning, so an exhausted tree does not pay for a session,
    // a thread write and a provider call to discover it is exhausted.
    const stop = context.ledger.exhaustion(context.budget);

    if (stop !== null) {
      return refused(
        subagent.name,
        runId,
        parentRunId,
        context.ledger.cancelled ? 'cancelled' : 'exhausted',
        context.ledger.told(stop),
      );
    }

    const childContext = context.forChild(subagent, parentRunId);

    // Refused BEFORE the child's address is built. Two modes naming each other
    // as subagents form a cycle budgets would eventually stop — but only after
    // each level had appended `::sub::<name>` to an address that may truncate
    // rather than error, and two children truncated to the same string are one
    // conversation.
    if (childContext.tooDeep()) {
      return refused(
        subagent.name,
        runId,
        parentRunId,
        'denied',
        `subagent nesting reached the maximum depth of ${MAX_DEPTH}`,
      );
    }

    const child = this.harness
      .pending(parent.participant, parent.agent, parent.actor)
      .session(subagent.scopeUnder(parent.scope));

    const calls = context.ledger.calls;

    try {
      // The child's authority comes from ITS mode, not the parent's.
      await child.usingMode(subagent.mode);
      const provider = await parent.provider(), model = await parent.model();
      if (parent.agent === null || provider !== null) await child.usingProvider(provider ?? 'unknown');
      if (parent.agent === null || model !== null) await child.usingModel(model ?? 'unknown');

      const response = await this.runtime.send(child, task, undefined, childContext);

      return {
        subagent: subagent.name,
        runId: response.runId,
        parentRunId,
        outcome: response.stoppedBecause === null ? 'completed' : 'exhausted',
        text: response.text,
        toToolResult(): string {
          return response.stoppedBecause === null
            ? response.text
            : `The [${subagent.name}] subagent stopped early: ${context.ledger.told(response.stoppedBecause)}. Partial answer: ${response.text}`;
        },
      };
    } catch (error) {
      // Framed, not thrown. Tearing down the parent run would discard work it
      // has already done, and "that subagent failed" is something the parent
      // can act on. The error's own words are for the app, on a run.failed event.
      this.runtime.reportFailure(childContext, child, runId, error);

      return ended(
        subagent.name,
        runId,
        parentRunId,
        'failed',
        context.ledger.calls > calls
          ? `The [${subagent.name}] subagent failed. Calls it made may have run.`
          : `The [${subagent.name}] subagent failed before it made a call.`,
      );
    }
  }
}

function refused(
  subagent: string,
  runId: string,
  parentRunId: string,
  outcome: SubagentOutcome,
  reason: string,
): SubagentResult {
  return ended(subagent, runId, parentRunId, outcome, `The [${subagent}] subagent did not run: ${reason}.`);
}

function ended(subagent: string, runId: string, parentRunId: string, outcome: SubagentOutcome, text: string): SubagentResult {
  return {
    subagent,
    runId,
    parentRunId,
    outcome,
    text,
    toToolResult: () => text,
  };
}
