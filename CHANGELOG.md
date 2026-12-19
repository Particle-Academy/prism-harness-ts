# Changelog

## 0.11.4

Security release on the 0.11 line. Nothing else from main is included.

### Changed

- A model response whose tool calls repeat an id within the step (an id, the
  empty id included, a non-null `resultId`, or a pairing key: a call's
  `resultId`, or its id when it has none) is refused when it is received,
  with `HarnessError` code `duplicate_tool_call_id`. A result names its call
  only by that key, so such a step cannot say which result belongs to which
  call. The harness checks each response its LlmClient returns, before running
  any tool; tools a client runs itself are outside the harness. No call of the
  step runs, gated or not, nothing of the step is stored, and the session's
  next send works. Earlier steps of the same turn are kept.
- A stored step whose provider content does not match its calls is refused
  instead of being sent or silently trimmed; recoverRepeatedIdSteps clears it.
  The send is refused with code `unreplayable_stored_content` before any
  tool call is resolved and before anything is stored or sent; the run's
  start is still reported. This changes what a 0.11.3 thread sends.
  A model response like that (provider content naming a call that is not one
  of its tool calls) is refused the same way when it is received: no call of
  it runs and nothing of it is stored. A tool item is one of the calls only
  with the call's id and tool name, its arguments where the item carries them
  (compared with the arguments the call is recorded with, both read as the
  harness reads arguments) and, where the item carries a call id, the call's
  pairing key (an OpenAI `function_call` item must carry one), each call
  standing for one item at most. A call whose arguments cannot be read is
  recorded with none, so an item carrying them is not its item, and such a
  response is refused rather than run with none. Every tool_use block
  is checked, wherever it sits among the blocks. Content that leaves calls
  out, as prism-ts stores it, is the step's own and is sent as before. An
  assistant row the harness stored with no tool calls whose content holds a
  tool item is refused the same way, and recovery marks it.
- An assistant row a host records keeps its provider content only when all of
  it can be checked against the row: every entry an object of a kind the
  harness checks (OpenAI Responses `message` and `function_call` items,
  Anthropic `text` and `tool_use` blocks), its tool items exactly the row's
  calls, with their arguments, and an item's call id its call's pairing key.
  Otherwise the client is given the row without it, built from `content` and
  `tool_calls`. Rows the harness writes are sent as stored.
- A stored step whose calls repeat a result id or a pairing key now approves
  nothing when it is resumed, as a step whose calls repeat an id already did;
  its gated calls stay open until it is recovered.
- A thread row recorded through `Thread.record()` may not carry the keys
  `unreplayable`, `recovery_denial` or `harness`, whatever else is passed:
  such a write is refused with code `reserved_row_key` and nothing is
  written. Rows the harness wrote before stay readable.
- The file session store appends to a thread log, and repairs a cut-off last
  line, through one open handle of the file, and writes every byte of an
  append or fails it, leaving none of its lines. A skill file is read
  through the same handle its file check is made on, opened without
  following a link in its last path component where the platform supports
  it. Its folders are checked by path before it is opened and again after:
  on Linux the open file's own path must be the one checked; elsewhere the
  path must still resolve to itself and name the file opened. A skill file that cannot be opened as
  a file is refused with `skill_path_refused`, and opening one never waits.
- Matching a step's provider items to its calls, and pairing stored results
  with their calls, cost in proportion to the step, not to its square.
- Every entry of a step's stored provider content is classified by the shared
  classification of stored provider content, `stored-item-kinds.json`,
  shipped in the package and read only when its bytes are the ones this
  release was built with; any other copy refuses every entry. A response
  holding an entry it refuses is refused when received with
  `unreplayable_stored_content`, and recovery marks a stored step holding
  one. Refused: a call or result the client runs or answers (an OpenAI
  `function_call_output`, `custom_tool_call`, `computer_call`,
  `local_shell_call`, `apply_patch_call`, a `shell_call` outside a hosted
  container, an
  `mcp_approval_response`, their outputs, or an Anthropic `tool_result`
  block), content only a user turn carries, a malformed entry, an OpenAI
  Responses kind the file does not list, and an Anthropic block of an
  unlisted type that could carry a call or result at any depth. Stored item
  keys and types must be ASCII; others are refused. Values (text,
  arguments, names) are never refused for their characters. Items the
  provider ran itself are accepted as stored. A new provider-run Responses
  output kind is refused until a release adds it. A provider-run item with
  its paired result is taken as stored: it can be shown to the model, and
  nothing of it runs on the client.
- The file session store opens its log, its index and its stored documents
  without following a link where the platform supports it (not on Windows):
  a store file that is a link is refused, and the file it points at is
  neither read nor written. A failed append cuts back only its own bytes,
  and only while the file ends where they end; it then syncs. Its temporary
  files (a stored document's, an index's and a lock release's) are created
  new, readable and writable by their owner only, synced, and never through
  a link: a file or link already at the name is neither written into nor
  replaced. A lock release whose temporary name is taken again while it
  runs fails and is not retried; the lock stays held until the process that
  holds it exits. A
  local writer to the lock directory can block a lock release; it can never
  redirect a write.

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
  `recovered_unreplayable`. A call of it that may have run (a run started
  it, or it is not known to have been asked of a person, as when fewer
  approval requests name an id than calls carry it) is answered as
  interrupted with the code `prior_run_unconfirmed`, and its approval is
  left as decided. A decision sent for one afterwards is refused with
  `approval_not_pending`. A parked step that only such steps superseded has
  every call without a result ended in one row: a call that may have run as
  interrupted with `prior_run_unconfirmed`, any other as replaced with its
  approval denied, and a decision sent for that approval afterwards is
  refused with `approval_not_pending`. It returns
  `[{ session_key, position, call_ids }]` and emits one
  `step_marked_unreplayable` event per step. A row carrying one of those
  keys that the harness did not write as the recovery row of a flagged step
  is not taken as one, and emits `recovery_row_ignored` when it is a
  `tool_result` row; it is read as the ordinary row it is, so a result or a
  decision on it stands as on any other row. So a call recovery denied never
  runs later: a recovery row not taken as a mark still denies what it
  denied, and the step it names is sent with those denials. It is never run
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
