/**
 * Failures carry a stable CODE.
 *
 * The PHP reference identifies a failure by its exception class and an English
 * sentence. A class name does not survive a port and a sentence is not a
 * contract, so the code is what a consumer branches on here: treat
 * `HarnessError.code` as stable and `HarnessError.message` as free to change in
 * any release. Same decision, and the same reasoning, as `prism-ts`.
 */
export type HarnessErrorCode =
  /** A lock on a session key could not be acquired before the wait expired. */
  | 'session_locked'
  /**
   * The run no longer owns its session (G-387 round 18 / G-391.5): its lease
   * lapsed and another worker, or the run reaper, took the session. The write
   * that found it stored nothing.
   */
  | 'session_lock_lost'
  /** A store that reports itself volatile was configured for durable state. */
  | 'unsafe_state_configuration'
  /** A store slot names a driver nothing is registered under. */
  | 'unknown_store_driver'
  /** A tool was asked for that this session cannot reach. */
  | 'tool_not_available'
  /** A run was refused — by budget, by depth, or by a cancelled ledger. */
  | 'run_not_permitted'
  /**
   * A run may not begin under an id a step the runtime wrote already names:
   * that run has been, and its record is not to be begun again. The same
   * code and text in the PHP reference.
   */
  | 'run_id_taken'
  /**
   * A person cancelled this run, or the run tree it belongs to (G-285). Its
   * own code: a stop someone asked for is not a spent budget, and a caller
   * must never report it as one. The same code in the PHP reference.
   */
  | 'run_cancelled'
  /**
   * A run may not take another model step: a NEWER step on its session, which
   * another run or a host wrote while it ran, is waiting on approval (G-387
   * round 16, a nested park). The same code in the PHP reference.
   */
  | 'parked_elsewhere'
  /**
   * The run no longer holds its session lease (G-414, G-387 round 18 A1): a
   * call outlived `lock_ttl` and another worker took the session, or the run
   * reaper ended the run. Nothing of the write that found it was stored. The
   * same code and text in the PHP reference.
   */
  | 'session_lock_lost'
  /**
   * A step that parks (asks for approval) was recorded through a thread with
   * no runtime to ask which of its calls' tools are offered (G-493). Nothing
   * was written. Register the runtime: new PrismHarness({ ..., runtime }).
   */
  | 'offer_probe_required'
  /**
   * A resume was refused because another run on the session still holds an
   * unexpired run lease (G-387 round 18 A10). Nothing was written; resume
   * again once that run has ended or its lease has lapsed.
   */
  | 'run_live'
  /**
   * A subagent child session has no saved provider and model binding, so it
   * may not run outside the subagent runner. The same code in the PHP reference.
   */
  | 'child_binding_missing'
  /** A plan's shared budget is spent (G-366). The same code in the PHP reference and the Python port. */
  | 'plan_budget_exhausted'
  /** A model returned a terminal error/unknown finish; its tools must not run. */
  | 'model_step_failed'
  /** A model reply gave two of its tool calls the same id: refused before any of them runs or is stored. */
  | 'duplicate_tool_call_id'
  /** A stored payload could not be mapped back into a value object. */
  | 'unmappable_content'
  /** A session was asked to do something that needs a runtime it does not have. */
  | 'no_agent_runtime'
  /** A mode was asked for that the application has not configured. */
  | 'mode_not_configured'
  /** A configured mode is malformed, or names something that does not exist. */
  | 'mode_malformed'
  /** A tool policy is defined but the authorizer that would consult it is off. */
  | 'unsafe_authorization_configuration'
  /** A tool call was refused by the call-time policy. */
  | 'call_not_authorized'
  /** A host tool policy names something that may never run without asking, or is malformed. */
  | 'tool_policy_refused'
  /** A skill file was asked for that would resolve outside its own skill. */
  | 'skill_path_refused'
  /**
   * A decision named an approval the session is not waiting on: one the run
   * never issued, or one already answered (G-354). Refused before anything is
   * written or sent. The same code in the PHP reference and the Python port.
   */
  | 'approval_not_pending'
  /** A task was added under an id the source already holds. */
  | 'duplicate_task_id'
  /** A worker id or a task id was the empty string. */
  | 'task_identifier_blank'
  /** A lease or extension that was not a whole positive number of seconds. */
  | 'task_lease_invalid'
  /** A task id was named that its source does not hold. */
  | 'task_not_found'
  /** A task that is already `done` or `failed` was released again. */
  | 'task_already_terminal'
  /**
   * A worker acted on a task it is not holding.
   *
   * ONE code for every shape of "not yours": nobody holds it, someone else
   * does, or your own lease has expired. Decision 0020 would rather see those
   * split, and the first draft here did split them -- but decision 0004 pins
   * codes ACROSS LANGUAGES, and the Python port settled on one. A consumer
   * branching on a code that exists in one port and not another is worse than a
   * coarse code that means the same thing everywhere. The sentence still says
   * which case it was.
   */
  | 'task_lease_not_held'
  /**
   * A completion tool was called with an outcome that is not `done` or `failed`.
   *
   * NOT in the set the Python port settled, and raised rather than dropped --
   * see `taskOutcomeInvalid` for why coercing instead is a security defect.
   */
  | 'task_outcome_invalid'
  /** A turn attachment was built from a URL or a path. */
  | 'attachment_by_reference'
  /** A turn attachment is not an image, document, audio or video. */
  | 'attachment_not_media'
  /** A turn attachment carries no bytes, no file id and no chunks. */
  | 'attachment_empty'
  /** Attachments were offered with an empty prompt, which sends no user message. */
  | 'attachment_without_prompt'
  /** A structured turn came back with text holding no readable document. */
  | 'structured_unreadable'
  /** A structured turn returned a document its schema refuses. */
  | 'structured_schema_violation'
  /**
   * A named agent's run would spend under a ceiling no provider gives numbers
   * for: it reported no cost, so the ceiling cannot be enforced (G-321 E).
   * The same code the PHP reference uses for an unpriced capped call.
   */
  | 'budget_unpriced'
  /** A named agent reached its `spend_ceiling` in this run tree (G-321 E). */
  | 'agent_spend_ceiling_exceeded'
  /** An agent plan operation was refused (G-360); the same codes in every language. */
  | import('./plans/refusal.js').PlanRefusalCode
  /** Plans are off for this session: the host config or the mode does not turn them on (G-360). */
  | 'plan.disabled';

/**
 * Every code the harness itself defines, as a value (G-387 round 9): a
 * failure is reported with its code only when the code is one of these, so
 * a HarnessError a host or a store built with a code of its own choosing
 * never puts that text in a tool result, a run row or an event. Plan
 * refusal codes are added where they are defined (failures.ts).
 */
export const HARNESS_ERROR_CODES = [
  'session_locked', 'session_lock_lost', 'offer_probe_required', 'run_live', 'unsafe_state_configuration', 'unknown_store_driver', 'tool_not_available', 'run_not_permitted', 'run_id_taken', 'run_cancelled', 'parked_elsewhere',
  'child_binding_missing', 'plan_budget_exhausted', 'model_step_failed', 'duplicate_tool_call_id', 'unmappable_content', 'no_agent_runtime',
  'mode_not_configured', 'mode_malformed', 'unsafe_authorization_configuration', 'call_not_authorized',
  'tool_policy_refused', 'skill_path_refused', 'approval_not_pending', 'duplicate_task_id', 'task_identifier_blank',
  'task_lease_invalid', 'task_not_found', 'task_already_terminal', 'task_lease_not_held', 'task_outcome_invalid',
  'attachment_by_reference', 'attachment_not_media', 'attachment_empty', 'attachment_without_prompt',
  'structured_unreadable', 'structured_schema_violation', 'budget_unpriced', 'agent_spend_ceiling_exceeded',
  'plan.disabled',
] as const satisfies readonly HarnessErrorCode[];

// Every non-plan code in the type is in the list: a code added to the type
// and not here fails the typecheck.
type ListedCode = (typeof HARNESS_ERROR_CODES)[number] | import('./plans/refusal.js').PlanRefusalCode;
const _everyCodeListed: Exclude<HarnessErrorCode, ListedCode> extends never ? true : never = true;
void _everyCodeListed;

export interface HarnessErrorOptions {
  cause?: unknown;
  finishReason?: 'error' | 'unknown';
  /** The model's own text, on a structured failure. See `HarnessError.document`. */
  document?: string;
  /** Every way a document missed its schema, on a structured failure. */
  problems?: readonly string[];
  /** What is known of a file lock's owner, on `session_locked`. See `HarnessError.lockOwner`. */
  lockOwner?: 'running' | 'unproven';
}

/** The lease-loss errors the harness itself raised (HarnessError.isLeaseLost). */
const LEASE_LOST = new WeakSet<object>();
/** Lease losses a subagent start raised for the run that called it (endsCallingRun). */
const ENDS_CALLING_RUN = new WeakSet<object>();

export class HarnessError extends Error {
  readonly code: HarnessErrorCode;
  readonly finishReason?: 'error' | 'unknown';

  /**
   * The model's own text, on a structured failure.
   *
   * It travels on the error because the first question anyone asks is "what did
   * it actually say", and an error that answers it turns a support thread into
   * a log line. It is model output: log it where you log model output.
   */
  readonly document?: string;

  /** Every way a document missed its schema, rather than only the first. */
  readonly problems: readonly string[];

  /**
   * On `session_locked` from a `FileSessionStore`: `running` when a process
   * with the owner's PID runs on this machine (after a crash, possibly another
   * one that got the same PID), `unproven` when the owner cannot be proved dead
   * (another machine or container, or a record this machine cannot read or
   * place). Either can outlive its owner and need an operator; the README says
   * how. Undefined where no owner was established.
   */
  readonly lockOwner?: 'running' | 'unproven';

  constructor(code: HarnessErrorCode, message: string, options: HarnessErrorOptions = {}) {
    super(message, options);
    this.name = 'HarnessError';
    this.code = code;
    if (options.finishReason !== undefined && options.finishReason !== 'error' && options.finishReason !== 'unknown') {
      throw new TypeError('Model step finish reason must be error or unknown');
    }
    this.finishReason = options.finishReason;
    this.document = options.document;
    this.problems = options.problems ?? [];
    this.lockOwner = options.lockOwner;
  }

  static sessionLocked(_key: string, waitSeconds: number): HarnessError {
    // The text names NO session, thread key, participant or session name
    // (round 16, item 6): a tool can put an error's text in front of the
    // model. The caller knows which session it asked for.
    return new HarnessError(
      'session_locked',
      `Could not acquire the session lock within ${waitSeconds}s. ` +
        'Another worker is holding it, so nothing was done under the lock.',
    );
  }

  /**
   * The guard this package exists for.
   *
   * A cache is disposable by definition, and the durable slot holds pending
   * tool approvals — a half-executed action waiting on a human. Losing one is a
   * correctness failure, not a cache miss, so a store that reports itself
   * volatile is refused here rather than accepted and discovered later.
   */
  static volatileDurableStore(slot: string, driver: string): HarnessError {
    return new HarnessError(
      'unsafe_state_configuration',
      `The [${slot}] slot is configured with the [${driver}] driver, which reports itself VOLATILE. ` +
        'Durable state (threads, pending tool approvals) must survive a deploy. Either point this ' +
        'slot at a durable driver, or — if this store really does persist — declare it durable when ' +
        'you register it. That declaration is an assertion about your infrastructure, not a preference.',
    );
  }

  /** `sessionLocked`, with what is known of the owner. Never the key, a path or a PID. */
  static sessionLockOwned(waitSeconds: number, owner: 'running' | 'unproven'): HarnessError {
    return new HarnessError(
      'session_locked',
      `Could not acquire the session lock within ${waitSeconds}s. ` +
        (owner === 'running'
          ? 'Another worker is holding it, so nothing was done under the lock.'
          : 'Its owner cannot be proved dead, so it was not taken over and nothing was done under the lock.'),
      { lockOwner: owner },
    );
  }

  static unknownStoreDriver(slot: string, driver: string): HarnessError {
    return new HarnessError(
      'unknown_store_driver',
      `The [${slot}] slot names the driver [${driver}], which is not registered.`,
    );
  }

  static toolNotAvailable(name: string, available: readonly string[]): HarnessError {
    return new HarnessError(
      'tool_not_available',
      `The tool [${name}] is not available to this session (has: ${available.join(', ') || 'none'}).`,
    );
  }

  /** A person cancelled this run, or its run tree (G-285). The reference's exact words. */
  static runCancelled(): HarnessError {
    return new HarnessError('run_cancelled', 'This run may not proceed (run_cancelled): it was cancelled.');
  }

  /**
   * Decisions that were not recorded, each with its reason; the approvals held
   * back because of them; and the denials of the same list that do stand.
   */
  static decisionsNotRecorded(
    refused: readonly { approvalId: string; why: 'never asked' | 'replaced' | 'denied' | 'too late' | 'answered' | 'may have run' }[],
    heldBack: readonly string[],
    denied: readonly string[],
  ): HarnessError {
    const why = {
      'never asked': 'no step of this chat asks for it, so a decision on it is not recorded. Record the step with its question first.',
      replaced: 'a later row replaced the step that asked for it, so a decision on it is not recorded.',
      denied: 'a denial is stored for it, so an approval does not change it and is not recorded.',
      'too late': 'its call has started or already has a result, so a denial does not stop it and is not recorded.',
      answered: 'no call of its step waits for this answer, so an approval runs nothing and is not recorded.',
      'may have run': 'its call may already have run, so an approval does not start it and is not recorded.',
    };
    return new HarnessError('approval_not_pending', [
      ...refused.map((one) => `The approval [${one.approvalId}] is ${one.why === 'never asked' || one.why === 'may have run' ? 'not' : 'no longer'} pending: ${why[one.why]}`),
      ...(heldBack.length === 0 ? [] : [`Not recorded because of that: the approval of [${heldBack.join(', ')}]. Send it again.`]),
      ...(denied.length === 0 ? [] : [`Recorded: the denial of [${denied.join(', ')}].`]),
    ].join(' '));
  }

  static runNotPermitted(reason: string): HarnessError {
    return new HarnessError('run_not_permitted', reason);
  }

  /** A stored step already names the run id a run was asked to begin under. */
  static runIdTaken(): HarnessError {
    return new HarnessError('run_id_taken', 'This run may not start (run_id_taken): a stored step already names this run id.');
  }

  /**
   * A resume whose paused step carries a park mark its run's record holds,
   * but whose offer record is not the one that park stored (or a mark with no
   * offer record at all): none of its calls may run. The reference's text.
   */
  static offerUnverifiable(): HarnessError {
    return new HarnessError('offer_probe_required',
      'This run may not resume (offer_probe_required): the step it resumes has no offer record the harness can verify, so none of its calls may run.');
  }

  /**
   * The reference's text, exactly. `cause` is the failure the run was
   * handling when its write was refused, kept so it is never lost.
   */
  static sessionLockLost(cause?: unknown): HarnessError {
    const error = new HarnessError('session_lock_lost', 'session_lock_lost: the harness run no longer owns the session lock.', cause === undefined ? {} : { cause });
    LEASE_LOST.add(error);
    return error;
  }

  /**
   * Whether `error` is the harness's OWN lease loss (sessionLockLost()), the
   * one failure that skips failure cleanup. A HarnessError a host, a store or
   * a listener builds with the same code is not: it fails the run as any
   * failure does. @internal
   */
  static isLeaseLost(error: unknown): boolean {
    return typeof error === 'object' && error !== null && LEASE_LOST.has(error);
  }

  /**
   * Mark the harness's own lease loss as one a subagent start raised because
   * the run calling it lost its lease: the call then ends that run with this
   * error (and its cause) instead of becoming a tool result. @internal
   */
  static endingCallingRun(error: HarnessError): HarnessError {
    if (LEASE_LOST.has(error)) ENDS_CALLING_RUN.add(error);
    return error;
  }

  /** Whether `error` was marked by endingCallingRun(). @internal */
  static endsCallingRun(error: unknown): boolean {
    return typeof error === 'object' && error !== null && ENDS_CALLING_RUN.has(error);
  }

  /** Names no session, run or thread key: a tool can put an error's text in front of the model. */
  static runLive(): HarnessError {
    return new HarnessError('run_live', 'This run may not resume (run_live): another run on its session is still live.');
  }

  /** A new message beside a live run that is running a call a person approved. */
  static approvedCallLive(): HarnessError {
    return new HarnessError('run_live', 'This message is not taken (run_live): another run on its session is running a call a person approved. Send it again once that call has ended.');
  }

  /** A newer step on the run's session waits on approval: the run takes no further model step (G-387 round 16). */
  static parkedElsewhere(): HarnessError {
    return new HarnessError('parked_elsewhere', 'This run may not take another model step (parked_elsewhere): a newer step on its session is waiting on approval.');
  }

  /**
   * A subagent child session has no saved provider and model binding. Running
   * it on the root rules would send the child's conversation to a provider its
   * declaration did not choose, so it is refused instead.
   */
  static childBindingMissing(): HarnessError {
    return new HarnessError(
      'child_binding_missing',
      'This subagent child session has no saved provider and model binding, so it may not run outside the subagent runner.',
    );
  }

  static modelStepFailed(finishReason: 'error' | 'unknown'): HarnessError {
    if (finishReason !== 'error' && finishReason !== 'unknown') {
      throw new TypeError('Model step finish reason must be error or unknown');
    }
    return new HarnessError('model_step_failed', `Model step failed: ${finishReason}.`, { finishReason });
  }

  /** A model reply whose tool calls repeat an id. A call without an id repeats none. */
  static duplicateToolCallId(): HarnessError {
    return new HarnessError('duplicate_tool_call_id', 'A provider step gave two of its tool calls the same id, so the step was refused and nothing of the step was stored.');
  }

  static unmappableContent(description: string, options: HarnessErrorOptions = {}): HarnessError {
    return new HarnessError(
      'unmappable_content',
      `Could not rebuild stored content: ${description}.`,
      options,
    );
  }

  static modeNotConfigured(name: string): HarnessError {
    return new HarnessError('mode_not_configured', `Harness mode [${name}] is not configured.`);
  }

  static modeMalformed(name: string, detail: string): HarnessError {
    return new HarnessError('mode_malformed', `Harness mode [${name}] is malformed: ${detail}.`);
  }

  /**
   * Both at once is the one configuration not to leave in place.
   *
   * A defined policy that is never consulted looks like a control to every
   * reader and is not one -- every registered tool is offered to every run
   * while the code says otherwise.
   */
  static policyDefinedButDisabled(): HarnessError {
    return new HarnessError(
      'unsafe_authorization_configuration',
      'A tool authorization policy was supplied, but the authorizer is disabled, so that policy is ' +
        'never consulted and every registered tool is offered to every run. Either enable the ' +
        'authorizer, or remove the policy so nothing suggests tool access is being restricted.',
    );
  }

  /**
   * Thrown rather than returned as a tool result.
   *
   * A refusal handed back as a result reads to the model as a failure it might
   * retry differently, and a denied action being retried is the opposite of
   * what a guard is for.
   */
  static callNotAuthorized(tool: string): HarnessError {
    return new HarnessError(
      'call_not_authorized',
      `This call to [${tool}] was refused by the tool authorization policy.`,
    );
  }

  /**
   * A skill name or path that would leave the skill directory.
   *
   * Refused rather than sanitised. Silently rewriting a traversal to something
   * safe teaches a caller — or a model — that the request was fine.
   */
  static skillPathRefused(detail: string): HarnessError {
    return new HarnessError('skill_path_refused', `Refused to read a skill file: ${detail}.`);
  }

  /**
   * A task list pointed at a store whose contents can vanish.
   *
   * The SAME code as `volatileDurableStore`, deliberately. It is the same
   * misconfiguration reaching the same conclusion, and a consumer branching on
   * "durable state was pointed somewhere it cannot live" should not have to
   * know which feature noticed. Prose is free per prism-parity decision 0004;
   * the code is not.
   *
   * A half-finished task list that vanishes on a deploy is indistinguishable
   * from a finished one, which is why this refuses at construction rather than
   * degrading to a default.
   */
  static volatileTaskSource(): HarnessError {
    return new HarnessError(
      'unsafe_state_configuration',
      'An agent task list was pointed at a store that reports itself VOLATILE. The list is durable ' +
        'state: losing it is a correctness failure, because a half-finished list that vanishes on a ' +
        'deploy looks exactly like a finished one. Point it at a durable store, or -- if this store ' +
        'really does persist -- declare it durable when you register it. That declaration is an ' +
        'assertion about your infrastructure, not a preference.',
    );
  }

  /**
   * A lease that is not a whole positive number of seconds. REFUSED, not adjusted.
   *
   * Both halves were learned the hard way. Zero or less was CLAMPED to one
   * second at first, because a clamp fails closed; a positive fraction was then
   * still TRUNCATED. Both are a value quietly becoming a different value, and
   * this repository has already shipped a configuration that did exactly that
   * and stayed green throughout. A caller asking for a zero-second or
   * fractional lease has a bug, and the useful thing to hand back is the bug.
   *
   * Takes `unknown` rather than `number` deliberately: the value that reaches
   * this is whatever actually arrived, including a string out of a JSON config
   * that the type annotation never saw.
   */
  static taskLeaseInvalid(seconds: unknown): HarnessError {
    return new HarnessError(
      'task_lease_invalid',
      `A lease of [${String(seconds)}] seconds was asked for. It must be a whole number of seconds, ` +
        'at least one. A fraction cannot be honoured -- the expiry is an integer timestamp -- and a ' +
        'lease that has already expired when it is granted hands the same task to a second worker.',
    );
  }

  static taskNotFound(id: string): HarnessError {
    return new HarnessError('task_not_found', `No task with the id [${id}] is in this source.`);
  }

  static duplicateTaskId(id: string): HarnessError {
    return new HarnessError(
      'duplicate_task_id',
      `A task with the id [${id}] is already in this source. Ids are unique within a source, and ` +
        'reusing one would let two units of work share a claim.',
    );
  }

  /**
   * An empty identifier, compared against `""` EXACTLY.
   *
   * DELIBERATELY NOT TRIMMED, in any of the three languages. PHP's `trim`,
   * JavaScript's `String.prototype.trim` and Python's `str.strip` each strip a
   * different set of codepoints, so trimming here would produce three different
   * answers for the same input -- which is precisely how `prism-human-plus`
   * G-36 happened. A worker id of one space is accepted, and that is the
   * correct behaviour rather than an oversight.
   */
  static taskIdentifierBlank(what: string): HarnessError {
    return new HarnessError(
      'task_identifier_blank',
      `The ${what} is the empty string. An identifier that is not an identifier would make one ` +
        'claim indistinguishable from another.',
    );
  }

  /**
   * An error, never a silent no-op.
   *
   * A second `release()` means two things believe they own the outcome of one
   * task, and swallowing it leaves whichever wrote last as the answer with
   * nothing recording that they disagreed.
   */
  static taskAlreadyTerminal(id: string, state: string): HarnessError {
    return new HarnessError(
      'task_already_terminal',
      `The task [${id}] is already [${state}], which is terminal. Re-releasing it is refused rather ` +
        'than ignored: two callers believing they own one outcome is worth reporting.',
    );
  }

  /**
   * "You are not holding this" -- and NOT WHO IS.
   *
   * The holder is deliberately left out of the sentence. This error can be
   * raised inside a tool call, and a tool's failure comes back to the model as
   * readable text: naming the other worker would hand an agent the identity of
   * a peer it has no business knowing, from a refusal. The caller that needs to
   * know who holds a task can ask the source.
   *
   * Covers three situations -- nobody holds it, someone else does, and your own
   * lease expired -- because all three have the same answer: claim it again.
   */
  static taskLeaseNotHeld(id: string, worker: string, detail: string): HarnessError {
    return new HarnessError(
      'task_lease_not_held',
      `The worker [${worker}] is not holding the task [${id}]: ${detail}. Claim it again rather ` +
        'than acting on it.',
    );
  }

  /**
   * An outcome that is not `done` or `failed` was named.
   *
   * REFUSED, not coerced. The outcome decides a TERMINAL state; mapping
   * `"complete"`, `"DONE"`, `null` or a MISSING argument onto `done` would mean
   * a malformed call produces the MORE privileged result -- an agent declaring
   * victory by typo. Failing closed here costs a retry with a valid value.
   *
   * Absent is covered by the same code deliberately. The argument for treating
   * it as `done` is real -- calling a tool named `complete_task` looks like the
   * declaration by itself -- and the reference settled against it.
   *
   * `where` names the door that refused rather than always a tool, because
   * there are two: the completion tool a model can call, and
   * `StoreTaskSource.release()`, which is reachable from any untyped caller.
   */
  static taskOutcomeInvalid(where: string, given: unknown): HarnessError {
    return new HarnessError(
      'task_outcome_invalid',
      `[${where}] was given the outcome [${String(given)}]. It must be exactly [done] ` +
        'or [failed]; anything else is refused rather than guessed at, because guessing would let a ' +
        'malformed argument close a task.',
    );
  }

  /**
   * A self-completion tool built against an authorizer that is switched off.
   *
   * The same code, and the same argument, as `policyDefinedButDisabled`: a
   * control that is never consulted reads as a control to every reader and is
   * not one. An agent closing its own tasks is exactly the authority that must
   * not be granted by accident.
   */
  static completionToolWithoutAuthorizer(name: string): HarnessError {
    return new HarnessError(
      'unsafe_authorization_configuration',
      `The tool [${name}] would let the agent mark its own task complete, but the ToolAuthorizer it ` +
        'was given is disabled, so nothing would ever be asked whether that call may proceed. An ' +
        'agent that can close its own tasks turns "run until the goal is met" into "run until it ' +
        'decides it is met". Enable the authorizer and give it a call policy, or do not register ' +
        'this tool.',
    );
  }

  /**
   * A decision for an approval that is not pending (G-354).
   *
   * Accepted, a made-up id closed a pending call as unanswered, cancelling the
   * person's real decision, and with nothing pending started a model turn with
   * no new user message.
   */
  static approvalNotPending(approvalId: string): HarnessError {
    return new HarnessError(
      'approval_not_pending',
      `No pending approval has the id [${approvalId}]. It was never issued, or it has already been answered.`,
    );
  }

  /** The approval belongs to a run a person cancelled: it is settled, and the run never resumes (G-285). */
  static approvalCancelled(approvalId: string): HarnessError {
    return new HarnessError(
      'approval_not_pending',
      `The approval [${approvalId}] is settled: the run that asked for it was cancelled.`,
    );
  }

  static approvalOfStoppedPlan(approvalId: string): HarnessError {
    return new HarnessError(
      'approval_not_pending',
      `The approval [${approvalId}] is not pending: the plan its call was proposed under is no longer active, so approving it is not recorded and runs nothing.`,
    );
  }

  static noAgentRuntime(action: string): HarnessError {
    return new HarnessError(
      'no_agent_runtime',
      `This session cannot ${action}: it was built without an agent runtime.`,
    );
  }
  /**
   * A turn attachment built from a URL or a path.
   *
   * A URL from request input is somebody else's choice of address, and a path's
   * contents would go to a third-party model. The same four attachment codes are
   * raised by the PHP reference and the Python port.
   */
  static attachmentByReference(index: number, what: string): HarnessError {
    return new HarnessError(
      'attachment_by_reference',
      `Attachment [${index}] was built from ${what}. A turn sends media as its bytes or as a provider file id, ` +
        'never as a URL or path for someone else to resolve. Read the content yourself and attach the bytes.',
    );
  }

  static attachmentNotMedia(index: number, type: string): HarnessError {
    return new HarnessError(
      'attachment_not_media',
      `Attachment [${index}] is ${type}, not an image, document, audio or video. A turn's text belongs in the prompt.`,
    );
  }

  static attachmentEmpty(index: number): HarnessError {
    return new HarnessError(
      'attachment_empty',
      `Attachment [${index}] carries nothing to send: no bytes, no file id and no chunks.`,
    );
  }

  /** An empty prompt resumes a paused run and sends no user message, so attachments would vanish. */
  static attachmentWithoutPrompt(): HarnessError {
    return new HarnessError(
      'attachment_without_prompt',
      'Attachments need a prompt to travel with. An empty prompt resumes a paused run and sends no user ' +
        'message, so these attachments would be dropped without a word.',
    );
  }

  /**
   * A structured turn whose text held no document at all.
   *
   * Separate from the schema violation because the caller's next move differs:
   * an apology in prose or a truncated answer is a prompting or a budget
   * problem, and a document with the wrong shape is a schema one.
   */
  static structuredUnreadable(document: string): HarnessError {
    return new HarnessError(
      'structured_unreadable',
      'The model returned no readable document for a structured turn. Its text is on this error as document.',
      { document },
    );
  }

  /**
   * Valid JSON, wrong shape.
   *
   * NOT coerced, not trimmed to the fields that fit, and never an empty
   * document: one that fails the contract arriving as `{}` reads to the code
   * receiving it exactly like a considered answer of "nothing".
   */
  static structuredSchemaViolation(document: string, problems: readonly string[]): HarnessError {
    return new HarnessError(
      'structured_schema_violation',
      `The model returned a document that does not satisfy the schema: ${problems.join(' ')}`,
      { document, problems },
    );
  }
}
