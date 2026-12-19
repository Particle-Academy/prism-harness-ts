# Changelog

## 0.11.4

Security release on the 0.11 line. Nothing else from main is included.

### Changed

- A model response whose tool calls repeat an id within the step (an id, the
  empty id included, or a non-null `resultId`) is refused when it is
  received, with `HarnessError` code `duplicate_tool_call_id`. A result names
  its call only by id, so such a step cannot say which result belongs to which
  call. The harness checks each response its LlmClient returns, before running
  any tool; tools a client runs itself are outside the harness. No call of the
  step runs, gated or not, nothing of the step is stored, and the session's
  next send works. Earlier steps of the same turn are kept.
- A stored step whose provider content does not match its calls is refused
  instead of being sent or silently trimmed; recoverRepeatedIdSteps clears it.
  The send is refused with code `unreplayable_stored_content` before anything
  is resolved, recorded or sent. This changes what a 0.11.3 thread sends.
  A model response like that (provider content naming a call that is not one
  of its tool calls) is refused the same way when it is received: no call of
  it runs and nothing of it is stored. A tool item is one of the calls only
  with the call's id and tool name, its arguments where the item carries them
  and its call id where both carry one, each call standing for one item at
  most. Content that leaves calls out, as
  prism-ts stores it, is the step's own and is sent as before.
- A thread row recorded through `Thread.record()` may not carry the keys
  `unreplayable`, `recovery_denial` or `harness`: such a write is refused
  with code `reserved_row_key` and nothing is written. Rows the harness wrote
  before stay readable.

### Added

- `AgentRuntime.recoverRepeatedIdSteps(sessions, { dryRun })` recovers
  threads whose stored steps cannot be replayed. It covers a step whose calls
  repeat an id or a result id, whose approval requests repeat a tool call id
  or an approval id, or whose stored provider content names other calls than
  its own. A provider item id that the client does not return cannot be
  checked. Each such step gets one appended row written by the harness;
  nothing stored is rewritten. From then on the step, every result answering
  it and that row are left out of every request, and none of its calls runs.
  A call of it that was waiting on a person closes as not run and its
  approval request as a denial, each carrying the code
  `recovered_unreplayable`. A decision sent for one afterwards is refused
  with `approval_not_pending`. An older parked step only that step superseded
  gets the replaced denial. It returns `[{ session_key, position, call_ids }]`
  and emits one `step_marked_unreplayable` event per step. A row claiming to
  be a recovery row that the harness did not write for a flagged step is
  never trusted or sent, and emits `recovery_row_ignored`. It is never run
  automatically. Each session is held as a turn holds it, a dry run writes
  and emits nothing, and a second call changes nothing.

### Upgrading

- **Recover stored threads once.** A thread stored by an earlier release can
  hold a step whose calls share an id, and a provider can refuse every later
  request that replays it. After upgrading, call
  `agent.recoverRepeatedIdSteps(sessions)` for the sessions you hold, at a
  time no run holds them (`{ dryRun: true }` first lists what it would mark).

## 0.11.2

Security-only release on the 0.11 line. Nothing else from main is included.

### Changed

- Approval requests are now written with `arguments_format: 1`, which records
  that the call's arguments were stored as the model sent them.
- An approved call whose request has no `arguments_format` and whose stored
  arguments are empty no longer runs on resume. 0.11.0 stored a call whose
  arguments arrived as a bare number or boolean as no arguments, so the two
  cannot be told apart. The call's result, recorded with no arguments, says
  the approval expired and asks the model to call the tool again; a new call
  needs a new approval. A `tool_approval_expired` event (`runId`,
  `sessionKey`, `tool`, `argsDigest` of no arguments, `decidedBy: 'policy'`;
  never the arguments) records it. Only the turn being resumed decides this,
  so a call id reused across turns does not expire a marked approval.

### Upgrading

- **One-time expiry.** Approvals that are pending when you upgrade, on a call
  stored with no arguments, expire once instead of running, including ones
  written by 0.11.1, which wrote no marker either. The model is told to call
  the tool again, and the person is asked again. Approvals on calls with
  named arguments are not affected. Resuming a thread written by another
  language's harness is not supported for this check.
- If your code writes approval request rows itself, write
  `arguments_format: 1` only for calls stored exactly as the model sent them.

## 0.11.1

### Fixed

- A run's step limit (`max_steps`, and `max_steps_ceiling` for a named agent)
  now covers the whole run, including every pause for an approval and every
  resume after one. A resume (`send(session, '')` or `streamDecision()`)
  continues the paused run's step count instead of starting a new one, also
  when another worker resumes it from persisted state. The count is read from
  the stored thread rows, so no new state is written. A resume that finds the
  limit already reached still runs the calls a person approved, then finishes
  with `budget_exhausted` without another model call. A new prompt starts a
  new run with its own limit, as before.
- A tool call whose arguments are not a JSON object (unparsed text, a list,
  a number, a map with integer-like keys, or values a follow-up request could
  not carry) is recorded with no arguments, asks nobody to approve it, is not
  passed to a call policy or handler, and is answered to the model as not run.
  The same check applies when an approved call is resumed from stored rows.
  An empty string, `0`, `null`, `[]` and `{}` all mean no arguments, and a
  tool taking none still runs with `{}`. JSON text naming values is read as
  those values.

### Upgrading

- Resolve or deny any approval that is pending when you upgrade if its tool
  call had arguments that were not an object. 0.11.0 stored some of those
  calls (a bare number or boolean) as `{}`, so an approved resume runs them
  with no arguments.

No breaking changes.

## 0.11.0

### Added

- `AgentRuntime.streamSteps()` yields tagged run steps (contract `g282.1`,
  byte-compatible with prism-harness PHP 0.25.0) and returns the run's response.
- `AgentRuntime.streamDecision()` records approval decisions under the session
  lock, then streams the resumed run under the parked run's id, continuing its
  `seq` and emitting `run.resumed`.
- `recordDecisions()`, `RunContext.metadata()`, `withTurn()` and `withActor()`.
- Opt-in `run.stepped` events with `stepEvents: true`.

`send()`, `sendStructured()` and `recordApproval()` behave as before.

## 0.10.3

### Fixed

- Read Windows and macOS lock identity with asynchronous native queries, so a
  first lock or retry keeps the host event loop responsive.
- Share one pending sample across concurrent locks while preserving successful
  identity caching, the sixty-second retry and all metadata validation.
- Export optional `warmLockIdentity()` and the read-only
  `fileLockIdentityStatus()` helper for host startup and diagnostics.

No breaking changes.

## 0.10.2

### Fixed

- Stream file-session log records instead of decoding the entire file as one
  string, so logs larger than the JavaScript string limit can reopen.
- Count completed log lines without loading message history. A disposable small
  sidecar avoids repeated scans after a new store instance; changed file metadata
  or an invalid index causes a streaming rebuild.
- Preserve incomplete-tail recovery, corrupt-record errors, cross-process locks
  and the existing sync on each durable append.

No breaking changes.

## 0.10.0

### Fixed

- Fixed: on Windows, a lock cleanup refused because another worker still holds the file now waits instead of crashing.

### Breaking changes

- Caller-supplied tool names now narrow a legacy session's mode list by default,
  through both `send()` and `sendStructured()`. A name outside the ceiling is
  refused before a model call; an empty list offers no tools.
- To retain legacy replacement behavior, explicitly set
  `allowLegacyToolListWidening: true`. The authorizer still applies, and named
  agents always enforce their mode ceiling.
- Remove an explicit `narrowRequestedTools: false`; it now raises a migration
  error naming the new opt-out. Explicit `true` remains valid, but combining it
  with the widening opt-out is a configuration error.

Legacy duplicate-registration and address defaults retain their existing behavior.
