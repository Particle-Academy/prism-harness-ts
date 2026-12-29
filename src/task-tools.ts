import type { JsonObject } from './json.js';
import { HarnessError, type HarnessErrorCode } from './errors.js';
import { markFailed, markRefused } from './refusals.js';
import { authorizedTool } from './tools.js';
import type { HarnessTool, ToolAuthorizer, ToolFactory } from './tools.js';
import { isTerminalState } from './tasks.js';
import { activeRunFence } from './runtime.js';
import { StoreTaskSource } from './store-task-source.js';
import { underAncestors } from './lease-write.js';
import type { AgentTask, AgentTaskSource, LeasedAgentTask, TaskOutcome, TaskState } from './tasks.js';

export interface CompletionToolOptions {
  /** Where the task lives. */
  source: AgentTaskSource;

  /** The task this tool may close. ONE task, the one the worker is holding. */
  task: AgentTask;

  /**
   * The worker holding the task. REQUIRED, and load-bearing.
   *
   * A completion tool that names only a source can close any task in the list,
   * including one another worker is midway through -- and a tool the model can
   * call is the last place to leave that reachable. Passing the worker through
   * means the source refuses anything this worker is not actually holding.
   */
  worker: string;

  /** Must be ENABLED. See below for why that is checked rather than assumed. */
  authorizer: ToolAuthorizer;

  /** Defaults to `complete_task`. */
  name?: string;

  /**
   * Called with the error the source threw while the task was read or its
   * outcome stored. The model reads a fixed text instead, so without this the
   * error is kept nowhere. It is not waited for, and an error of its own is
   * ignored.
   */
  onSourceError?: (error: unknown) => unknown;
}

/** What the model reads when the source could not be read: never the source's own error. */
const NOT_READ = 'The task could not be read. No outcome was recorded.';
/** The same when storing the outcome failed: the source may have stored it before it threw. */
const NOT_CERTAIN = 'The outcome could not be stored for certain. Check the task before you report it again.';

/**
 * A tool that lets the AGENT close its own task. OFF UNLESS A CONSUMER BUILDS IT.
 *
 * ## Why this is not the default
 *
 * If the model can set its own task to `done`, then "run until the goal is met"
 * silently becomes "run until it decides it is met", and a run that has stalled
 * ends by declaring victory. That is the same failure `prism-human-plus`
 * addresses by reserving confirmation for the human, and the same reason the
 * default here is off in all three languages. A port that ships it on has
 * changed an observable decision, not a default.
 *
 * By default `release()` is called by the APPLICATION, from evidence. Nothing
 * in this package registers this tool, and a `StoreTaskSource` on its own gives
 * an agent no route to a terminal state.
 *
 * ## Why the authorizer is checked
 *
 * Through the EXISTING `ToolAuthorizer` -- no new permission mechanism, because
 * a second mechanism is a second place to grant something by accident.
 *
 * A disabled authorizer is refused rather than tolerated. `ToolAuthorizer`
 * defaults to off, and off means every registered tool is offered to every run
 * and every call is allowed; a consumer who wires this tool up against one has
 * granted the agent completion authority while believing a control is in place.
 * Same argument, and the same error code, as a policy that is defined and never
 * consulted.
 *
 * The returned factory produces a tool wrapped by `authorizedTool`, so the call
 * policy is asked again AT CALL TIME with the arguments -- an offer-time check
 * alone can say "may complete tasks" and never "only this task, only once the
 * tests pass".
 */
/** The refusals the completion tool applies before it touches the task. */
const GATE_CODES: ReadonlySet<HarnessErrorCode> = new Set<HarnessErrorCode>([
  'task_outcome_invalid',
  'task_not_found',
  'task_already_terminal',
  'task_lease_not_held',
]);

export function agentCompletionTool(options: CompletionToolOptions): ToolFactory {
  const name = options.name ?? 'complete_task';

  if (!options.authorizer.enabled) {
    throw HarnessError.completionToolWithoutAuthorizer(name);
  }

  const { source, task, worker, authorizer, onSourceError } = options;

  /** The source threw: the app gets its error, the model reads `text`. */
  function failedAtSource(error: unknown, text: string): string {
    markFailed();
    try {
      // An async callback that fails is caught too.
      Promise.resolve(onSourceError?.(error)).catch(() => {});
    } catch { /* The callback's own error is not the run's. */ }
    return text;
  }

  const tool: HarnessTool = {
    name,
    description:
      `Record the outcome of the task [${task.id()}] as either "done" or "failed". Only call this ` +
      'when the work is actually finished; "failed" is a legitimate answer and is not a worse one.',
    async handle(args: JsonObject): Promise<unknown> {
      try {
        return await complete(args);
      } catch (error) {
        // The four codes below are GATES — the task is not this worker's to
        // close, or the outcome is malformed — not the work failing: said
        // here, so a run step reports them as refused. Anything else a source
        // throws is told by `failedAtSource`.
        if (error instanceof HarnessError && GATE_CODES.has(error.code)) markRefused();
        throw error;
      }
    },
  };

  async function complete(args: JsonObject): Promise<unknown> {
    const given = args.outcome;

    // REQUIRED and VALIDATED. `outcome` is the one value the MODEL supplies
    // and it decides a terminal state, so mapping anything else onto `done`
    // -- `"complete"`, `"DONE"`, `null`, or nothing at all -- would let a
    // malformed call produce the more privileged result: an agent declaring
    // victory by typo.
    //
    // ABSENT is refused too, and that is a ruling rather than an obvious
    // reading. The argument for allowing it is real: calling a tool named
    // `complete_task` looks like the declaration by itself. The reference
    // settled it the other way, and the same code covers both, so a model
    // that omitted the argument is told to say which outcome it means rather
    // than having one chosen for it.
    if (given !== 'done' && given !== 'failed') {
      throw HarnessError.taskOutcomeInvalid(name, given);
    }

    const outcome: TaskOutcome = given;

    // CHECKED HERE TOO, and this is not belt-and-braces.
    //
    // `StoreTaskSource.release()` refuses a worker that is not the holder, so
    // against that source this block changes nothing -- deleting it is
    // invisible, and the mutation SURVIVES. That is precisely the argument
    // for it: an interface cannot make an implementation check anything, and
    // `release(task, worker, outcome)` reads to a third party like "find it
    // and set the state", which is what they will write. This tool is the
    // thing a MODEL can call, so it does not get to assume the source behind
    // it is the careful one. A fixture source with no guard at all is in the
    // suite for exactly this, because nothing else would notice.
    let current: { state: TaskState; holder: ReturnType<typeof holderOf> } | null;
    try {
      const found = await source.find(task.id());
      current = found === null ? null : { state: found.state(), holder: holderOf(found) };
    } catch (error) {
      return failedAtSource(error, NOT_READ);
    }

    if (current === null) {
      throw HarnessError.taskNotFound(task.id());
    }

    if (isTerminalState(current.state)) {
      throw HarnessError.taskAlreadyTerminal(task.id(), current.state);
    }

    if (current.state !== 'claimed') {
      throw HarnessError.taskLeaseNotHeld(task.id(), worker, 'nothing is holding it');
    }

    // ONE comparison, and it must be `!==` against the worker rather than a
    // hunt for a mismatch. The three ways this is not the worker's task --
    // somebody else holds it, nobody holds it, or the holder CANNOT BE
    // ESTABLISHED -- all have to land on refusal, and the third is the one
    // that is easy to get wrong.
    //
    // `AgentTask` is `id`, `instruction`, `state` and nothing else, so a
    // conforming source may legally return a task from which no holder can be
    // read. The first version here treated that as "no mismatch, therefore
    // allowed", which is READING SILENCE AS PERMISSION -- the same mistake as
    // inferring `done` from an absent outcome, asked about a different field
    // and one level down. An unknowable holder resolves to a sentinel that
    // matches no worker, so it refuses.
    if (current.holder !== worker) {
      throw HarnessError.taskLeaseNotHeld(task.id(), worker, 'it is not held by this worker');
    }

    // The run's own write, fenced by the lease of the turn calling the tool:
    // a run that lost it closes nothing. The store source conditions its
    // write on the lease. A source of another kind, or a store source whose
    // release() a subclass overrides (so the host's own checks there still
    // apply), cannot: its release() runs while the run's lease, and every
    // ancestor's, is held and found unexpired under its lock.
    const fence = activeRunFence();
    try {
      if (source instanceof StoreTaskSource && source.release === StoreTaskSource.prototype.release) {
        await source.releaseAsRun(task, worker, outcome, fence);
      } else if (fence === null) {
        await source.release(task, worker, outcome);
      } else {
        await underAncestors(fence, () => fence.session.holdingRunLease(fence.token, fence.runId, fence.clock, () => source.release(task, worker, outcome)));
      }
    } catch (error) {
      // A run that lost its lease is refused, as for any of its own writes.
      if (HarnessError.isLeaseLost(error)) throw error;
      // The source's refusals, in our own words: its text may be the app's.
      if (error instanceof HarnessError) {
        if (error.code === 'task_lease_not_held') throw HarnessError.taskLeaseNotHeld(task.id(), worker, 'this agent is not holding it');
        if (error.code === 'task_not_found') throw HarnessError.taskNotFound(task.id());
        const ended = (['done', 'failed'] as const).map((state) => HarnessError.taskAlreadyTerminal(task.id(), state)).find(({ message }) => message === error.message);
        if (error.code === 'task_already_terminal' && ended !== undefined) throw ended;
      }
      return failedAtSource(error, NOT_CERTAIN);
    }

    return { id: task.id(), state: outcome };
  }

  return (session) => {
    const scoped = session.agent === null ? authorizer : authorizer.forAgent(session.agent);
    if (session.agent !== null && (!scoped.enabled || !scoped.hasCallPolicy())) throw HarnessError.completionToolWithoutAuthorizer(name);
    return authorizedTool(tool, session, scoped);
  };
}

/**
 * A holder that MATCHES NO WORKER, for a task whose holder cannot be read.
 *
 * A symbol rather than a string, so no worker id can ever equal it -- not the
 * empty string, not `'unknown'`, not whatever a consumer happens to name a
 * worker. "Impossible to collide with" is the entire job.
 */
const UNKNOWABLE_HOLDER = Symbol('the holder could not be established');

/**
 * Who holds this task -- or the sentinel, when that cannot be established.
 *
 * `AgentTaskSource.find()` returns an `AgentTask`: three methods, no lease.
 * That is deliberate, because a consumer adapting an existing table may have
 * nowhere to put an owner, and it means a perfectly conforming source can hand
 * back a task from which no holder is readable. `LeasedAgentTask` adds the
 * lease, and everything this package produces is one.
 *
 * The unreadable case resolves to a sentinel rather than to `undefined`,
 * because `undefined` invites the caller to skip the comparison -- which is
 * what the first version of this did, and skipping the comparison is granting
 * the permission.
 */
function holderOf(task: AgentTask): string | null | typeof UNKNOWABLE_HOLDER {
  const candidate = task as Partial<LeasedAgentTask>;

  if (typeof candidate.claimedBy !== 'function') {
    return UNKNOWABLE_HOLDER;
  }

  return candidate.claimedBy();
}
