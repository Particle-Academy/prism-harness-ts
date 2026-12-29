# Changelog

## Unreleased

### Changed: a subagent called again after all answers

- Behaviour change: when a person has answered every question of a subagent and
  the subagent is called again, the start carries the answers out first: an
  approved call runs, a denied one reads the reason, and then the subagent reads
  its new task. Before, such a start was refused until the subagent's own session
  was resumed. While one question is open, the subagent is still not started.
- A start that is cancelled or out of time before it carried the answers out
  stores no task, and the answers stay for a later turn. A person's `cancel()` of
  the run that was starting, or of the run that called it, ends them.

### Changed: a new message after an approval

- Behaviour change: when a call a person approved is still waiting and a new
  message is sent, the turn first carries out the approved calls, then stores
  the message behind their results. If the turn is stopped before an approved
  call starts, the approval stays, and the message is not stored: send it again.
- A subagent that an approved call starts beside a new message spends from the
  run that asked for the approval: from the steps that run had left, and from
  the shared budget of its plan. The turn with the new message keeps its own
  budget; a turn of `plan.advance()` pays for the subagent itself, so the plan
  is charged once. A cancel through the run context an approved call reads also stops
  the turn before the next approved call and before the next model step.
- `cancel()` of a turn that carried answers out beside a new message also stops
  the other waiting subagents of the run that asked.
- Behaviour change: a tool that sends a new message to the session its own run
  is on is refused at once with `session_locked`, and nothing of the message is
  stored, while an approved call of that run is running or another call on the
  session has an approval that was not carried out yet.

### Changed: the approved calls of a plan that was cancelled

- Behaviour change: an approved call that a plan's step asked for does not start
  once that plan was cancelled or replaced, also one a subagent of the step asked
  for. The model reads "Not run: the plan this call was proposed under was
  cancelled." or "... is no longer active.", and an approval given after that is
  refused with `approval_not_pending`. A question stored without the plan that
  asked it is acted on as before. A turn that is running when you cancel the plan
  goes on; stop it with `session.cancel(runId)`.

### Changed: when an event about a call is emitted

- `tool_denied` and `tool_approval_expired` are emitted once the outcome of the
  call is stored, and only for an outcome that this turn stored. When it cannot be
  stored, or another result of the call stands, there is no event. Such an event
  can therefore come after the `tool_approved` of a later call of the same step.
- `tool_approved` is emitted once the start of the call is stored, before the
  tool runs.

### Changed: a run's own durable writes are fenced by its lease

- Every durable write a run makes for itself lands only while it still holds
  its session lease: its entry in the session's run history, the records of a
  subagent it starts with their confirmation and undo, the model's
  `complete_task` tool, its plan records (the plan, the live-plans index, and
  the writes of the plan tools, the turn's plan context and its end-of-turn
  bookkeeping), and the budget it gives back (run tree, delegation and plan
  step settles, the release of a start's holds). A run that lost its lease
  writes nothing and is refused `session_lock_lost`. Holds a run takes are not
  fenced. A host's own writes are not fenced.
- The `complete_task` tool still calls a task source's own `release()` when a
  subclass of `StoreTaskSource` overrides it, or the source is of another
  kind; that call runs while the run's lease, and every lease above it, is
  held, under their locks. Keep such a `release()` short: those locks last
  10 seconds, and while it runs, renewals and fenced writes on those leases
  wait for it, up to 5 seconds, then fail with `session_locked`.
- A subagent start refused because the calling run lost its lease ends that
  run with `session_lock_lost` instead of becoming a tool result. A plan tool
  whose write is refused returns the refusal as its result.
- A subagent's lease is nested under its parent's, up to the root: the child's
  own writes land only while its lease and every lease above it are held,
  checked under each ancestor's lease lock in the same step as the write.
- A child start that fails and cannot be undone because the parent's lease no
  longer holds fails with `session_lock_lost`; the start's own failure is kept
  as the error's `cause`. `HarnessError.sessionLockLost()` takes an optional
  `cause`.
- The session lock stays a short mutex that is never extended; the run lease
  is what authorises a run's writes, a resumed turn's and a decision's
  included.
- A run's lease is held only while it has not expired, even when no other
  worker took the session. A single model or tool call longer than `lock_ttl`
  is now refused. Set `lock_ttl` above your longest single call.
- A renewal extends a lease only while it is still the run's own and
  unexpired; a lapsed lease is never brought back. Runs now also renew before
  an approved call starts.
- A run renews bottom-up, its own lease first and then each lease above it to
  the root, so a parent waiting on a child keeps its session.
- On an installation that reaps, each renewal also extends the end of the
  lease the run's recorded owner carries (`run.owner.lease_until`), in the
  same conditional step, so the run reaper judges a renewing run live. It
  updates only a running record of that run, never shortens the end, and
  keeps the lease id. `RunOwners.leaseUntil()` is new.
- `Session.forget()` now takes the state's lock, so a forget and a run's state
  write apply one after the other.
- A run settles its budget holds before it releases its lease.

### Changed: the public tool registry drops a name nothing supplies

- `ToolRegistry.resolve()` and `resolveDetailed()` leave a name nothing
  supplies out of the result, never granting anything for it, as the PHP
  reference does; they no longer throw `tool_not_available` for it. An agent
  namespace's registry (`forAgent(name)`) still refuses a name it does not
  register, as the reference's does. A turn is unchanged: a tool the mode
  lists that nothing supplies is not offered, and a name the caller adds
  that the mode does not list is still refused with `tool_not_available`.

### Fixed: host rows that copy calls read as the PHP reference reads them

- A host assistant row whose `tool_calls` hold an exact copy of an earlier
  call beside non-object entries (`['x', copy, null, 1]`) keeps those
  entries when the copy is removed, as the PHP and Python harnesses do: it
  reads as an assistant row without calls, so the step before it reads
  replaced and its call is never run.
- A host row left with no `tool_calls` entry at all once its copies are
  removed is read as no row (it neither replaces the step before it nor is
  sent) when its text is empty as PHP's `trim()` reads it, or when it
  re-carries an approval id or provider item id an earlier row carries; it
  is then a copy of that whole row. With text and no re-carried id, it is a
  text row.

### Added: a person's message at the next step (G-391.4)

- `session.inject(runId, message)` gives a running run a person's message from
  any process. It is written to the session's durable inbox under the cancel
  lock and delivered at the run's next step boundary, after the step's tool
  results and before the next provider request, recorded first as the
  person's `user` row (never harness-written, with
  `injected: { id, origin, injected_at, after_step }`). Delivery is
  effectively once: under the cancel lock, an entry the thread already holds
  (same id and text, on a user row with a run id) is cleared, never delivered
  again, so a worker dying between the record and the inbox write never
  repeats a message. Returns `queued`,
  `not-running`, `refused`, `full` or `unsupported`.
- Plain text only, within `injection.max_bytes` UTF-8 bytes (default 16384,
  hard maximum 65536), not blank by an explicit codepoint set; at most
  `injection.max_pending` undelivered (default 5, hard maximum 20). A run
  parked on an approval, cancelled or ended is `not-running`; an id this
  session never issued is `refused`.
- A message the turn ends before delivering opens the next turn
  (`injection.on_turn_end` = `next_turn`, the default) or takes one more step
  (`continue`, once per run, through every gate). `AgentResponse` and
  `run.finished` carry `injectionsCarried`. Structured turns never deliver
  mid-turn. New event `run.input_injected` (no text).

### Added: skills bring authorised tools mid-turn (G-391.4)

- New runtime option `skills: SkillRegistry`. A mode's skills are wired as the
  reference wires them: `SKILL.md` in the system prompt and a `skill_read`
  tool, offered through the same pipeline as every other tool.
- Tools a skill declares in its `SKILL.md` front matter (`tools: [...]` or a
  block list) are held back from the run's resolved offer until a `skill_read`
  of that skill succeeds inside one of the run's tool calls, then offered from
  the next request (`tools.activated`). Only names the run was already
  authorised to offer can be activated; a declared name must be exactly a tool
  name, never normalised. `SkillRegistry.declaredTools()` /
  `SkillRegistry.parseDeclaredTools()`, pinned by the cross-language
  `harness-step-input` corpus.

### Added: durable cross-process cancel (G-285)

- `session.cancel(runId)` stops a run from any process: a durable flag the run
  reads before every model step and before every tool call. A call already
  running finishes and its result is kept; the next call records
  `Not run: the run was cancelled.`; the run ends `cancelled` and rejects with
  `run_cancelled`. Returns `ok`, `not-running`, `no-turn`, `unsupported` or
  `refused` (an id that is not this session's own run: malformed, padded,
  forged or another session's).
- A run parked on a person, on undecided approvals or on decisions no resume
  has acted on, is settled at once: its approvals read `cancelled`
  (`session.approvalStatus()`), every decision path refuses them with
  `approval_not_pending`, and an empty-prompt turn that would continue it
  rejects with `run_cancelled`. The approved call never runs, in a later turn
  with a new message either, and neither do the approved calls a cancelled run
  had not started yet when it was carrying out several. The model reads
  `Not run: the run was cancelled.` for each, once. What is asked after the
  cancel is not affected.
- Where a later run ended without carrying the answers out, `session.cancel()`
  takes the id of the run that asked or of that later run. A cancel on the
  ledger of a `RunContext` stops that run only.
- `session.forget()` keeps the record of a run that is still working, without
  its mode, provider and model, so that `cancel()` still reaches it. A run that
  waits for a person is found in the conversation.
- A cancel that lands during a run's last step still ends it `cancelled`, under
  a lock of its own, so a cancel that returned `ok` is never followed by a run
  that reads `completed`.
- A mode set on a subagent's session while the subagent starts or works counts
  before its next call, also where the processes share only the durable store.
  A start that fails leaves a mode that was set meanwhile.
- A second `session.cancel()` of a run that is still running also ends the
  approvals given since the first. It announces nothing again.
- A session keeps the run tree of its last 20 runs, and, for a step that still
  waits, those of the run that asked and of each run that started a call of it.
- Cancelling a run stops its whole run tree: subagent children, running or
  parked in their own sessions, and a root parked in the tree a cancelled child
  belongs to. A plan whose step turn was cancelled, or whose held step waits
  on approvals of a cancelled run, blocks with `run_cancelled`.
- Every write a cancel makes to a run row goes through the run's lease-fenced
  state write (G-414): a run whose session another worker took lands no
  cancelled end and announces no `run.cancelled`, and a cancelled or parked
  end never puts back a field another worker changed meanwhile.
- New events `run.cancel_requested` and `run.cancelled` (instead of
  `run.finished` / `run.failed`), new error code `run_cancelled`, run status
  `cancelled`.
- Upgrading: drain every TS harness ≤0.11.3 process before relying on cancel.
  Until every older harness process is drained, cancel does not stop runs on
  those processes: their tools keep running to the run's own end. During a
  mixed deploy an old process can write a terminal state after `cancelled`.
  `session.run()` keeps reading `cancelled` for that run, because the cancel
  was recorded first; listeners should treat the first terminal event for a
  run id as final.

### Changed: a subagent child fails when a granted call is revoked

- A linked subagent child whose approved call the tool authorization policy now refuses (the grant was revoked while it waited) fails with `call_not_authorized` instead of continuing: no further provider request, and no other tool runs. Top-level sessions are unchanged.
- An approved call that a failed run did not start keeps its approval: the next turn that carries the answers out can start it. A call whose start was stored is not started again. A person's cancel, by the id of the run that asked or of the one that failed, ends what still waits.
- An approval stored by 0.11.3 or 0.11.4 still counts when the session's state has expired since: those versions kept no run record, so none is missing, and the next turn that carries the answers out can start the call. A step stored by 0.11.2 or earlier does not show whether its call had started: such a call reads that it may have run, and does not start.
- An approved call of a step the harness marked, whose run cannot be accounted for (its run record is missing or does not carry the mark), is answered "Not run: the run this call was approved in cannot be accounted for." and is not run. That answer emits no `tool_denied`. A run id begun again keeps the marks of its run record.
- A later call of a refused child step that the person denied keeps the person's denial and its one `person` event.
- The runtime's own park writes a random mark (`harness_park_mark`) into the step row and into the parking run's durable record, with a digest of the offer the park stored. A step stored with the park stamp (`harness_unsupplied`) resumes only when the asking run's record carries the same mark; otherwise its approved calls are answered "Not run: the run this call was approved in cannot be accounted for.". A stored step whose mark has no stamp, or whose stored offer differs from the one its park recorded, is refused with `offer_probe_required`. A host-written step carries no mark.
- `beginRun()` refuses, with the new code `run_id_taken`, a run id that a step the runtime wrote already names, except the parked run continued under its own id.
- These run-record marks (the run that took up a step's approvals, the park mark, and a failed end) are written only while the run still holds its run lease. A worker whose session another worker has taken over writes none of them, so it neither takes up nor ends the approvals that worker is now to resolve.

### Fixed: a run that lost its session stores nothing more, and a host's copy of a call is no call (G-387 round 18)

- Every turn holds a run lease on its session (`<sessionKey>:lease`, for the
  agent's `lock_ttl`), renewed before each model step and each tool call. A
  run that no longer holds it (a call outlived `lock_ttl` while another turn
  began, or the run was ended from outside) stores nothing more: its next own
  write fails with the new code `session_lock_lost`, and it records no failure
  of its own. A call it had started reads "Tool call was interrupted, it may
  have run". Host writes through `thread().record()` are never refused. New
  `AgentRuntimeOptions.clock` (whole Unix seconds) times the lease.
- A resume while another run on the session still holds its lease is refused
  with the new code `run_live`, and writes nothing.
- A resumed run gates every tool the resumed step's approvals asked about. When
  the runtime did not write that step (a host's step, or an older version's),
  each of those tools needs a person's approval for every call in the run,
  whatever the mode or the host `ToolPolicy` says.
- A host row that repeats an earlier call (same id, tool and arguments),
  whether that call is still open or already answered, is read as a copy: the
  copy is no call, its approval requests go with it, and it is never sent, so
  a call id reaches a provider once. A host row left with no call and no text
  is no row. A reused id under another tool or with other arguments is
  another call, and two identical calls in one row both stay. A host row's
  provider content that is not its own is not sent.
- Each of the run's own writes, its thread rows and its run state (its end
  and its step sequence included), is made only while the lease is still the
  one it took, so a write is refused when the session changed hands while the
  write was being prepared or made (a store whose locks expire). New optional
  `SessionStore.putIfLease()` and `appendLogIfLease()` make the check and the
  write one step; `MemorySessionStore` and `FileSessionStore` implement them.
  A store without them is still supported, with a narrower check and a
  one-time `console.warn` (README, "The run lease").
- A resume of the same parked run on another worker while the first is still
  live is refused with `run_live`, and `streamDecision()` refuses it before it
  records any decision.
- Session state the run writes (its run record) is changed from what is
  stored at that moment, under the state's lock, so a model, provider, mode or
  capability another worker changed during the run is kept; so is the mode a
  sub-agent start writes, confirms or puts back.
- A host's exact copy of a parked step does not end that step: its approvals
  stay pending and its calls run once.
- A result recorded for a call whose arguments are not a JSON object carries
  `{}` as its `args`, and the provider items the runtime keeps with its step
  (Responses `output_items`, Anthropic `content_blocks`) hold `"]"` in place of
  that call's arguments: the text the model sent is never stored.
- `streamDecision()` writes its approvals only while it still holds the session
  lock: when its lock lapsed while another writer took it, it writes no
  approval and fails with `session_lock_lost`. A denial recorded after an
  approval, before the call starts, still revokes it.
- A paused call whose tool the mode lists but nothing supplies to the session
  (or the authorizer does not offer) is answered "Tool call was not run because
  its tool is not offered" when the run resumes. That is its one outcome
  whatever was decided, and registering a tool under that name later does not
  run it. The parked step records those calls by call id and approval id, so
  the outcome follows the call, not its position; a step written before this
  version keeps its earlier outcome. A new message instead of the resume is
  accepted and replaces the step. A tool the mode lists that nothing supplies
  is not offered on any turn; a tool added by name that the mode does not list
  is still refused with `tool_not_available`.
- A step that asks for approval, recorded through a session whose harness has
  no runtime and which no runtime has served, is stored without a record of the
  tools that were not offered, and its questions wait as usual. Register the
  runtime to have it recorded: `new PrismHarness({ ..., runtime })`.
- A refused call's provider items are sealed by the call's identity (its id
  or its result id, either way round), whatever the item's type, in
  `output_items`, `content_blocks` and `tool_calls`; each argument field holds
  `"]"`. A usable call's string arguments are stored in the PHP reference's
  `json_encode` form.
- `additional_content` beyond `output_items`, `content_blocks` and
  `tool_calls` is persisted exactly as supplied. Do not put raw provider
  responses there; they can carry the unvalidated text of refused tool calls.
- Each result answers one call, assigned strictest first (id, tool and
  arguments; then id and tool; then id), the same for the readers and for
  what a provider is sent; a result paired by id alone is sent under its
  call's ids and tool name. Stored string arguments that encode an object are
  keyed and sent as that object; an empty arguments string is `{}`, so a host
  copy stored as `""` of an open call is no call.
- A call whose arguments cannot be used is stored, and reaches the model
  client, as the PHP reference records it: arguments `"]"` with
  `arguments_malformed: true` (it was `{}`). The text the model sent is never
  stored, and the record can never run.
- A turn reports `parked_elsewhere` (not `replaced`) while a newer step has
  any unresolved approval, decided or not, and takes no further model step
  over a newer step with an open call. Each call of a batch is re-checked
  just before it runs.
- New `AgentResponse.decidedAwaitingResume`: the turn's step is still paused
  and every approval it asked for was decided before it returned; send an
  empty prompt to act on them.
- A step's tool calls keyed from 1 (a sparse array, or an object) are stored,
  run and sent as a list; any other shape that is not a list is refused
  before anything is stored.
- An unlocked resume reads the stored thread once fewer.
### Added: a reaper for runs whose worker died (G-391.5)

- Every run records its owner when it begins (`run.owner`: installation id,
  host, pid, process start identity, lease id, lease end).
- `PrismHarness({ runs: { installationId } })`, `harness.runReaper().sweep()`
  and `harness.beatWorkers()`. A `running` run is ended only when it is this
  installation's, not parked, past its lease by more than the skew margin, has
  a positive death signal, and its session lock is free; it then reads
  `failed` / `reaped` with `run.reaped` (or `cancelled` with `run.cancelled`
  when a cancel was requested). Otherwise it is `suspect` (`run.suspect`) and
  never ended. Off until an installation id is set.
- A run the reaper ended is never overwritten: a worker that wakes after it
  throws `session_lock_lost`, and writes no failure and emits no `run.failed`.
- A pid the reaper cannot see because `/proc` is mounted with `hidepid` is
  never read as a dead worker (`unknown`, so the run stays `suspect`).
- The run index never overflows silently: entries past the 5000 cap are
  counted, and the next sweep emits `run.index_overflowed` once
  (`{ sessionKey, dropped, max }`). Runs that ended on their own leave the
  index in one write per sweep.
- A run that could not be indexed is logged at warning under the stable key
  `prism-harness.run_index_write_failed` (`{ session_key, run_id, error }`,
  the error's name only). Such a run is never reaped: alert on the key.
- On an installation that reaps, a run's end is read and written under the
  session's cancel lock, the lock the reaper ends a run under, so a worker
  finishing while the reaper sweeps ends the run exactly once.

### Fixed: every request a provider is sent answers every call, in its own step (G-387 round 17)

- The replay places each step's results directly after that step, past any
  message, assistant text or system row written while its call ran (by a
  person, a host, or the tool itself). Before, a message sent while a call ran
  could leave every later request on the session with a call whose result came
  too late, which providers refuse.
- The run state a paused run carries (model binding, tool list, run tree, plan
  ledger, agent spend) is read only from rows the runtime itself wrote; a step
  recorded through `thread().record()` resumes on the session's own binding
  and tree, offered the tools of the calls its approval requests were issued
  for (approved or not); a call still runs only on its own approval.
- The replay answers each call of a step once and sends each result with its
  call's ids; a stored result that answers no call of its step is not sent.
- A call whose start a denial refused (a denial recorded after the approval,
  before the call started) reads "Not run: this call was denied before it
  started."
- A call that needs nobody runs only while its step is still open: one that a
  row written meanwhile replaced keeps that one outcome and never runs. When its
  `started` row cannot be stored, nothing of the batch runs, and each call reads
  "not run".
- Of two results for one call, the first stands in what a provider is sent,
  the one every outcome reader counts; a later one is left out.
- A run whose tool parked a newer step, or whose step was replaced while its
  calls ran, never reports an approval that is no longer pending. When a row
  replaced its step before it returned, it is not awaiting approval: its
  `finishReason` and `stoppedBecause` are `replaced` (nothing waits) or
  `parked_elsewhere` (another step's approvals are pending), with no pending
  approvals. While its step is still paused it stays `awaiting_approval`,
  listing only what is still undecided (possibly nothing: then an empty prompt
  acts on the decisions).
- A resume answers a paused step's calls that need nobody and have no outcome
  (a host's own step) as interrupted, so the next request answers them.
- The readers' one-pass index lives for one reader call, so a caller's rows
  array edited between two calls is always read afresh.

### Fixed: what ran and what the thread says was decided always agree (G-387 round 16)

- A decision counts only while its call has no outcome (no started row, no
  result): a decision row recorded after the call started or ran, by any
  channel, changes nothing in the thread's readers, the plan or the replay
  a provider is sent. A resume re-checks that an approval still stands just
  before it starts the call, so a denial recorded meanwhile means the call
  does not run, and that denial is its one outcome.
- An approval whose call already has an outcome (for example a call closed
  as unanswered) is no longer pending: a first decision on it is refused
  `approval_not_pending` instead of being accepted and never acted on.
- The calls a step runs at once get a `started` row before they run, so one
  whose result could not be stored reads "Tool call was interrupted, it may
  have run", never "not run", and is never denied by a later message. The
  replay gives any call of an earlier step with no stored result that
  interrupted result, so a provider request always answers every call.
- A run during which a newer step on its session (a tool's own `send()`,
  another run, a host) parked for a person takes no further model step: it
  fails with the new code `parked_elsewhere`, having recorded what it ran,
  and never replaces that step.
- A result answers the first call of its step with no outcome, so two
  identical calls answered by two rows each read answered.
- The harness's marks, a request's binding included, are honoured only on
  rows the runtime itself wrote; a run id is never a trust signal.
- A decision a tool records on its own session is stored at once, and a
  `session_locked` error's text names no session.
- A resume reads the whole thread a fixed number of times, and every reader
  takes what it needs from one pass over it.

### Fixed: a running approved call is never denied, and a write during it is never refused (G-387 round 15)

- Before a resume runs an approved call it records a `started` row for that
  call. A new message from another request, a host `thread().record()` or a
  row a tool records on its own session while the call runs is accepted, and
  gives the running call no replaced denial: the call keeps its one real
  result. The in-flight claim is removed, so nothing about a running call
  expires.
- Every result row the harness writes names the step it answers
  (`harness_answers_step`), and its results count for that step wherever
  the row lands.
- A started call whose result never lands reads "Tool call was interrupted,
  it may have run": it is never run again on a later resume, and the replay
  gives it that one result.
- The harness's marks (started, answers-step, ended, replaced) are read only
  on rows the harness itself wrote.
- An assistant row is a tool-call step only when its `tool_calls` is a list
  holding at least one object (its calls are those objects), for every
  reader; and an approval belongs only to the step that first asked for it.
- Every stored approval request is bound to the call it was asked for
  (`harness_call: {tool_name, args_digest}`): a call runs only when its
  request's binding matches it, and is otherwise denied with one outcome. A
  request stored before bindings existed binds to its own step's call.
- A result row the runtime writes holds only results its step does not hold
  yet, so every call has exactly one stored outcome.
- A denial recorded after an approval, before the call starts, is the
  answer; nothing overrides a denial.
- A lock refusal inside a tool reaches the model as its code only.
- Threads an older version wrote read a step it replaced as replaced, with
  one outcome per call, never approvable afterwards.

### Fixed: one outcome per call when a new message or a host row lands during a resume, and a replay that shows each result once (G-387 round 14)

- A new message on a session parked on approvals denies each of the paused
  step's calls that is still open when the message is stored, even if that
  new turn then fails: the denial is written in the same write as the
  message, so neither is ever stored without the other.
- A call that ran is never also recorded as not run (round 15 replaced the
  lock this round used for it with a started row: see above).
- A decision's pending check is made again inside the thread write, so a
  decision recorded while a new message or a host row replaces the step is
  refused `approval_not_pending`, with every approval of its batch, in every window;
  and an approval answered by the harness's own replaced or ended mark is
  never read as pending.
- The replay a provider is sent folds results by call id, tool name and
  arguments, occurrence by occurrence (as the reference does), never by call
  id alone, so two calls that share an id each keep their result, and each
  result is shown once, in its own step's segment, even when a copy of it
  was stored after a row of another kind.
- A copy of an earlier result of the same step answers no other call.
- Only the runtime's own record call counts as written inside its run: a row
  a store hook or listener records during that write is outside it.
- A structured turn parked on approvals returns `structured: null`, never a
  document it has not validated (pinned with a provider that keeps text on a
  tool-call step).

### Fixed: ended approvals in steps that repeat a call id, and cleanup on success (G-387 round 13)

- An approval a runner start ended reads ended when ANY result row of its
  request's own turn carries the start's mark naming it. It was read only
  from the first result row carrying its call id, so in a step where an
  ungated call (or a call with unusable arguments) shared that id and
  already had a result, the plan could count a person's approval of a call
  that never ran as approved work. Pinned by the harness-thread-rows corpus.
- Every decision recorded on a step whose calls repeat a tool call id is
  recorded as it was given, on every decision path (`recordApproval()`,
  `recordDecisions()`, `decide()`, `streamDecision()`). None of the step's
  gated calls runs, and a plan never counts an approval there as approved work.
- A call's result is paired with it by its position in the step, never by
  its tool call id: an ungated call's result no longer makes a gated call
  sharing its id look finished, nor takes its approval in the plan's view of
  the pending calls.
- A run releases its holds BEFORE `run.finished`, as it already did before
  `run.failed`, and a delegation's step-count settle is tried twice, so one
  failed store read at the end of a completed delegation no longer leaves the
  child's count over-charged. A completed start is never undone by its
  cleanup.
- `sendStructured()` on a turn that stops before any document (it parks on an
  approval, or a budget stops it) returns the structured response with
  `structured: null` and its pending approvals; the field was missing.
- With the G-392 property tests (now in the suite, with a nightly long run):
  every gated call in a step gets exactly one recorded outcome, a result
  belongs to the call at its position, and a request pairs only with a call
  that has no result of its own, so an ungated call never takes an approval
  or a repeated-id denial.
- A decision applies only to the step whose approvals were requested: the
  decision checks, the repeated-id rule, the resume and the plan readers all
  take that step from one selector (the last assistant row, unless a user row
  follows it). A row recorded after the park can no longer make one of them
  read another step: a decision on a step a later assistant or user row
  superseded is refused on every path, and the resume acts on nothing of it.
- A parked step is superseded by any later assistant row with tool calls,
  or by an assistant text row or user row recorded outside the run that owns
  it (a host's `thread().record()`, whatever run id it passes, or a new
  message). Each of its calls that has no result then gets ONE result, `Tool
  call was not run because a later step replaced it`, in a row the harness writes before the
  superseding row and marks `harness_superseded: {approval_ids}`. Nothing
  from the step runs, whatever was decided on it, and a later decision is
  refused, with every approval of its batch (`approval_not_pending`). A call a
  person denied keeps the person's reason as its result, and nothing is stored
  for a step an application recorded. The runs that
  own a step are the run that recorded it and every run that recorded one of
  its results; a step whose requests repeat an APPROVAL id fails closed like
  one that repeats a call id. A new message acts on approvals recorded for the
  paused step before it is stored (see "A new message after an approval").
- A thread written by the 0.11.x line resumes correctly: its answer to a
  replaced step (`harness_replaced_step: {position}`, stored after the later
  step) is read as that earlier step's, never as the later step's results
  or replayed to a provider, and an earlier step that line left superseded
  but unanswered is answered once, in the same shape.
- A step's results are read from every result row after it, up to the next
  assistant row, so a row of another kind between them (a system row, an
  empty result row, a host's own row) can no longer hide a call's result and
  let a resume act on it again.
- A runner start that fails after its records are written but before its run
  begins (a plan watch for a streamed turn) now ends its own view and is
  undone, as every later failure is.
- Segment ownership, pinned (G-387 round 13b): a result counts only for the
  calls of the step whose segment it is in (the rows after that step's
  assistant row, before the next assistant row with tool calls), matched by
  exact arguments, then id and tool name, then id. A result whose stored
  arguments differ from its own call's and happen to equal an earlier
  same-id call's answers its own step's call, never the earlier one, and an
  approved call runs once however often the session is resumed. The earlier
  step's unanswered calls keep their one replaced denial. This line already
  read results this way; seam tests and the property test's oracle now pin it.

### Changed: one gate for a runner start (G-387)

- A runner start (`SubagentRunner.run()`, and the subagent tool that calls it)
  is decided by ONE pure gate, `RunStarts.gate()`, pinned across languages by
  the harness-plans corpus 0.1.10 (`start_gate`, hpl-0084..hpl-0089). Every
  fact is read first and nothing is written before the gate answers: the task,
  depth, the cancel and time of the context the child would run under and of
  the context the tool was wired with, the steps the start's allowance would
  give, cost (a context's cost budget and the child agent's `spend_ceiling`,
  spent or unmeterable), a turn on the child still running, an approval on it
  a person can still answer, and what the run tree and plan would grant. The
  first stop in that order is the reason the parent's model reads, in the
  harness's own words.
- A refused start writes nothing: not the child's binding, depth, ceiling,
  count, run tree refs or mode, no run state or run history, no tree hold.
- On start it commits in order: the run tree hold, in a conditional locked
  write refused if the tree was spent since the gate read it; the child's
  records, in one locked write that is refused if a turn on the child claimed
  its count since (the tree hold is then released); then the run. Once the run
  has begun, a later stop only stops model steps; the start is never refused
  after its records were written.
- The child agent's `spend_ceiling` now refuses the start (`exhausted`) before
  the child's run begins, rather than failing the child's run on its first
  step; no `run.started`/`run.failed` event is emitted for that child.
- A subagent task that is not text now reaches the parent's model as "the
  task is not text" (it was reported as empty), and a cancelled run's
  refusal no longer repeats the host's cancel reason.

### Fixed: a runner start after its records are written (G-387 round 8)

- A runner start is narrowed from the steps its context had when the gate
  read them: a step spent on a shared context after that read is counted
  against the child, never added back on top.
- The child's mode is saved in the same locked write as its other records.
  A start that fails after that write and before its task row is recorded
  (the run cannot begin, the tool offer or a plan read throws) restores the
  child's records and mode as they were, only if nobody has written them
  since (otherwise only the start's own count hold is settled), and releases
  its holds (see round 9: this is now housekeeping only).
- That write also re-checks, under the child's lock, for an approval a person
  could answer that parked since the gate read the child: the start is then
  refused (`denied`, waiting on a person) with nothing written.
- Whether a pending approval could be answered is decided by the known
  reasons only (no binding, too deep). A store read that fails there now
  fails the start (`failed`, nothing written) instead of counting the
  approval unanswerable.
- A runner start's tree hold is released only by the start that took it.
- Everything the parent's model reads of a child is harness-written and chosen
  by code: the gate's reasons, a fixed reason for each stop after the start
  (cancelled, steps, cost, time), a fixed reason for a child agent's spend
  ceiling or an unmetered cost, and otherwise the class name and harness code.
  A host's cancel reason no longer reaches the parent's tool result or a later
  provider request; `AgentResponse.stoppedBecause` keeps it for the host. An
  error's `code` is read once, guarded, and a refusal's outcome comes from its
  code, never from the thrown object. A task lease that cannot be extended
  names the stop, not the host's cancel reason.
- `RunBudget` (and `RunBudget.fromConfig`) refuses a cost or time limit that
  is `NaN`, infinite or negative (`TypeError`); `fromConfig` used to read such
  a value as no limit. A runner start counts a non-finite limit as spent.

### Fixed: a runner start's child records are provisional until its task row (G-387 round 9)

- Everything a runner start saves on its child (binding, depth, step ceiling
  and count, run tree and plan references, mode) carries the start's run id
  and reads as ABSENT until the start's task row, the user row recorded under
  that run id, is in the child's thread. Until then a turn on the child the
  runner did not start, a decision on its approvals (`recordApproval`,
  `decide`, `streamDecision`), the start gate's answerability read and the
  delegation step count all fail closed (`child_binding_missing`, no
  allowance), and a binding on the child's paused row is not used either.
  Confirmation is read from the task row, never from another write: a start
  that fails before its task row leaves nothing answerable that was not, even
  when the store also fails while it cleans up. The round-8 restore is now
  housekeeping and its failure changes nothing; a count hold it could not
  release expires after `lock_ttl`. Records with no mark (written before this
  change) behave as before; a mark that is not a run id fails closed.
- The child's run state and run history do the same: until the task row,
  `session.run()` is the run the child had before the start (a parked or
  finished run stays current after a failed start), and the attempted run has
  no run tree entry.
- A runner start acts on no recorded decision. Its task row ends every call
  the child was still waiting on, recorded as not run in the same write,
  whatever decision is recorded on it (one recorded while an earlier binding
  was alive included).
- A run's failure handler cleans up before it reads anything from the error,
  reads it only guarded, and emits `run.failed` even when the failed-run write
  itself fails. An error whose prototype or `code` cannot be read is framed as
  a failure by class name.
- Only the codes this package defines are reported as harness codes in a
  framed failure, a run row or `run.failed`; a `HarnessError` built with any
  other code is reported as `HarnessError error`.
- Configured limits stay strict: a `max_cost_usd`, `max_seconds` or
  `max_steps` that is present but not a finite non-negative number (`'NAN'`,
  `'INF'`, `'-INF'`, `'0,50'`, a quoted number) is a `TypeError`, never "no
  limit", in `RunBudget.fromConfig`, the runtime config, modes and plan
  budgets (now pinned by tests).

### Fixed: one ended-mark shape, and run events that cannot break a run (G-387 round 12)

- The row a runner start writes when it ends the calls its child was parked
  on now has the PHP reference's shape, so a thread reads the same in every
  language: one result row holding only the ended calls, each with the fixed
  result `Not run: the delegation this call was proposed under ended.`, and
  marked beside (never inside) the results with
  `harness_ended_by_start: {approval_ids: [...]}`, the calls' own approvals in
  call order. Only that mark makes a call read ended: the approval named by
  it, on the first result of its call after its request row. Pinned by the
  harness-thread-rows corpus (thr-0014). The per-entry mark of round 11 was
  never released and is no longer written or read.
- A throwing event listener can no longer break a run: a listener's failure
  is reported by its class name only (the warning no longer carries the
  listener's own text), by a conversion that cannot throw, whatever the
  listener threw.
- Every run event is emitted inside the run's failure handling: a throw from
  emitting `run.started` (a host's own events object may throw anything)
  fails the run with the class name only, undoes a runner start that had not
  recorded its task, releases its holds, emits `run.failed` and reaches the
  caller. No run is left `running`, and no child stays busy until `lock_ttl`.
- On a failed run, the run tree hold and the delegation hold are released
  before `run.failed` is emitted, so a listener never sees a hold that is
  about to be released.
- A tool that throws a value that cannot be converted to text fails as a
  tool result naming its class, instead of failing the run.
- The child-state invariant matrix covers more phases (inside `run.started`
  and `tool_denied` listeners, a failed start measured inside `run.failed`),
  more readers (provisional, plans, the plan's run, the paused row, busy, the
  resumed tree, the tool policy) and actions (a resume, a second start, a
  decision or turn on the start's own Session, and that Session used from
  outside its run).

### Fixed: a runner start's own reads, and how an ended call is recognised (G-387 round 11)

- A call a runner start's task row ended is recognised only by a mark the
  harness writes on the row (round 12: `harness_ended_by_start`, below),
  never by the "Not run" text: a tool whose result
  is exactly that text is an ordinary result, and its approval stays
  approved. The mark applies only to the approval it names, asked for before
  it, so a provider that reuses tool call ids across turns can no longer make
  a later approval (a plan draft, a plan step) read as ended.
- Inside a runner start's own run, the child's Session (and the read-only
  view a tool provider is given) reads what the start committed: its mode,
  binding, run tree, depth, ceiling and run. The plan context of the start
  follows its mode and run. Every other Session object on the child, and any
  decision or turn, even one entered on the start's own Session, keeps the
  provisional rule until the task row.
- A start's task is marked recorded the moment its row is written, before
  any event for the calls it ended: a failure after that never undoes it.
- Warnings about a failed budget, plan or step-sequence update name the
  error's class by the named-class rule only, never a path or its message.

### Fixed: provisional child records, round 10 (G-387)

- A child whose records a runner start left provisional reads as the run
  tree and shared plan budget it was last CONFIRMED with, kept beside the
  provisional records, never as none. A later start outside a parent turn (a
  direct `SubagentRunner.run()`, or the subagent tool called with the
  context it was wired with) keeps them, so every later turn on the child
  stays in the root's run tree, bounded by it, and spends from the same plan
  budget. A child with nothing confirmed before still reads as having none.
- A subagent that is called again while a person can still answer one of its
  questions is not started (`denied`, waiting on a person, nothing written), at
  the gate and in the locked re-check of the child's records. Once every question
  is answered, the start carries the answers out first (see "A subagent called
  again after all answers"). A decision nobody can act on any more (its binding
  gone, too deep) does not block, and is not acted on.
- A host `ToolProvider`, factory or offer policy may read the child's session
  state (`run()`, `childBinding()`, `childRefs()`, `childDepth()`,
  `childCeiling()`, `mode()`) while a runner start resolves its tools: the
  read that confirms a provisional record is allowed in the read-only
  resolution view, which still refuses every write.
- The `tool_denied` events (and run steps) for the calls a runner start ends
  as not run are emitted only after those rows are recorded with its task
  row; a store failure on that write reports none.
- A call a runner start ended as not run no longer counts as approved work in
  the child's plan: its approval reads as superseded, whatever decision was
  recorded on it.
- Pinned by tests (unchanged behaviour): the mode a start wrote reads as the
  mode before it (or none) until its task row; a thrown value that is not an
  `Error` fails the run with the same cleanup and still reaches the caller;
  a framed failure, `run.failed` and the run row name an identifier-shaped
  class only, never a path, file or line (an anonymous class, or a class or
  constructor whose name carries a path, reads as `Error`).

### Changed: no exception text in run rows or `run.failed` (G-387 round 8)

- A failed run's row (`session.run().failure`) and its `run.failed` event now
  carry a fixed description with the error's class name and harness code,
  `The run failed (HarnessError model_step_failed).`, never the exception's
  message. This package has no content-capture setting, so exception text is
  never written there. A structured run's schema violation still records its
  code alone. The exception is still thrown to the caller.

Includes every fix released on the 0.11 line in 0.11.1 and 0.11.2.

### Changed: one authority for a run's step allowance (G-387)

- How many model steps a run may take is decided once, when it begins, by one
  pure function, `RunBudgets.allowance()`, pinned across languages by the
  harness-plans corpus 0.1.9 (`step_allowance`, hpl-0072..hpl-0083), and
  recorded beside the run's tree membership. The run is narrowed to it once;
  the step gate, the row it parks on, the subagent runner's pre-check, the
  run-tree and plan holds and both decision checks read that record or that
  budget.
- A subagent child's ceiling is the runner's grant (its declared `max_steps`
  within what its parent had left, and `max_steps_ceiling`), saved with the
  child's binding when the runner starts it. It is the delegation's budget for
  its whole life: every turn on the child the runner did not start (a resume
  with no context, a metadata context or a host context, a new message, an
  empty send) claims from it, in one locked write against a durable count of
  the steps the child has used since the runner last started it, so two turns
  running at once never both spend the same remainder. A turn is charged
  what it took when it ends, parks or fails, even when it ran past the lock
  TTL; a hold whose turn never settles is charged in full once the lock TTL
  has passed, and replaced by what the turn took if it settles after all,
  never counted twice. A count, or any part of it, that is not a
  non-negative whole number fails closed (no model step) and is never
  repaired; only a runner start writes a fresh one. A runner start begins
  the count again, and is refused while a turn on the child is still
  running. A host context can only lower what is left, never raise it.
- A subagent child session fails closed when it has no saved ceiling, or
  one that is not a non-negative whole number: its approved calls still run,
  it takes no model step, and a new message to it is refused before anything
  is recorded. A session is a child when its address is one the runner
  builds (`::sub::` in its scope), including a child a released version
  parked, or when it has saved run tree references, a saved binding, or a
  parked row that names a run tree. `::sub::` in a scope is reserved for
  subagent children: a host scope containing it is treated as a child. Any
  other session runs on its mode's
  `max_steps`, or on a host context's budget.
- A step budget that is not a whole, non-negative number is refused:
  `new RunBudget(NaN)`, `Infinity`, `undefined`, `-1` or `1.5`, and
  `RunBudget.fromConfig({ max_steps: 1.5 })`, throw `TypeError`; a run
  context whose budget is not a number (a host-built object) has no step
  left.
- The row a run parks on now records `harness_steps_used`: the steps the run
  had used, its subagent children's included. Its resume continues from that
  count, never from fewer than the model steps the session's own rows show; a
  row written before the field existed is counted from its rows, and a value
  that is not a non-negative whole number fails closed (no model step), as
  does a missing value on a child session that saved its ceiling.
  `harness_steps_left` is still written (it now includes plan narrowing), but
  nothing reads it to decide a budget.
- `max_steps_ceiling` bounds a run's whole count under every context.
- A root run under a host-supplied run context runs on that context's budget,
  not its mode's `max_steps` (still capped by `max_steps_ceiling`).
- A spent budget, steps or cost (the run's own, its run tree's or a shared
  plan's), never refuses a decision and never refuses a resume: acting on an
  approved call makes no provider call. The decision is recorded, the resume
  runs the approved call and finishes with `budget_exhausted` without a model
  call, on `send()`, `streamDecision()` and `sendStructured()` alike. An
  approved subagent call on such a run is acted on: the call runs, and its
  result is the runner's "did not run" refusal (the step budget is
  exhausted), so its child takes no step. This replaces the
  `run_not_permitted` / `plan_budget_exhausted` decision refusals described
  below.
- A decision its resume could not act on is refused before anything is
  written, on every decision path (`recordApproval()`, `recordDecisions()`,
  `decide()`, `streamDecision()`): a subagent child whose binding is missing
  (`child_binding_missing`), a run nested too deep, and a supplied run context
  whose ledger was cancelled or whose time is spent (`run_not_permitted`; a
  batch of denials only is not refused for spent time, as recording a denial
  runs nothing, but is for a cancelled context); and
  a plan step handed a run tree of its own (`plan.budget_context`). A resume
  under a cancelled run context, or one whose time is spent, acts on none of
  the recorded decisions (that a denial-only batch started, too): they stay
  recorded for a later resume that can act on them. A new prompt under such a
  context, on a session parked on approvals, is refused (`run_not_permitted`)
  before anything is recorded, so it cannot end the parked turn; a runner
  start refused that way leaves the child's saved records unchanged.
- The subagent runner refuses (`denied`, a framed result, nothing written to
  the child) a task that is not text, or that consists only of the blank
  codepoints U+0009-U+000D, U+0020, U+0085, U+00A0, U+1680, U+2000-U+200D,
  U+2028, U+2029, U+202F, U+205F, U+2060, U+3000 and U+FEFF (the same set in
  every port); a delegation into a child that is waiting on a person to
  answer an approval that person could still answer; and one into a child
  on which a turn is still running. The subagent tool checks the host
  context it was wired with first: a cancelled one, or one with nothing
  left (an unenforceable cost cap included), returns the framed `cancelled`
  or `exhausted` result before any child starts, inside a turn too. Every
  failure while it starts or runs the child is framed as `failed`, naming
  the error's class (an identifier, else `Error`) and a HarnessError's code,
  never its message.
- A host-supplied `RunContext` belongs to one session's turn: its ledger is
  the account every run under it spends from, so one context shared across
  sessions charges each child the steps the others took on it.
- A turn with a NEW prompt (it resumes no decisions) that is left no model
  step is refused before anything is recorded, as before:
  `plan_budget_exhausted` when the shared plan budget is what has nothing left
  for it (also a fresh `advance()` whose remainder a live turn holds), and
  `run_not_permitted` otherwise (its own saved ceiling, its run tree or a cost
  budget spent).

### Added

- `bindingRoute()`: the one rule for which provider/model binding a turn runs
  on and whether it is saved with the session, now asked by the runtime and
  pinned by the harness-plans corpus (hpl-0056..hpl-0058) in all three
  languages. Behaviour is unchanged.
- Plan budgets (G-366): the plans config's `budget.mode` is `per_step` (the
  default, unchanged behaviour), `shared` (one ledger of `max_steps` model
  steps and optionally `max_cost_usd` across the plan's own turns, kept in
  the plan store) or `none`. Host code can choose it per plan with
  `PlanHandle.useBudget()`; `PlanHandle.budget()` reports it. A spent shared
  budget blocks the plan with `plan_budget_exhausted`, emits
  `plan.budget_exhausted` once, and cannot be resumed. See the README's
  "Plan budgets".
- A shared plan budget charges only the plan's own turns: the turn
  `advance()` runs for the step it claimed and the resume of an approval that
  step asked for. A person chatting while a step is held, or while a claim
  whose worker died is still live, is no longer charged to the plan or
  refused once it is spent. A decision on the held step's approval is refused
  with `plan_budget_exhausted` before anything is recorded when the shared
  budget is spent, on every decision path, and the next `advance()` blocks
  the plan once, so an approval is never recorded and then never run.
- A subagent tool built with `SubagentRunner.tool()` and called by a turn on
  its parent session now runs its child in that turn's run tree, so the
  child's spend counts against the turn's budget and a shared plan budget.
  The run context the host built the tool with can only narrow the turn's
  limits; before, the child spent from that context's own ledger, outside the
  turn and outside the plan budget.
- A subagent child that stopped on an approval and is resumed outside the
  runner continues the run tree it was started in instead of a fresh root
  budget. The first time a root run starts a child, the tree's allowance is
  kept in the durable store and the root run settles what the tree spent when
  it ends; the resumed child holds what is left, settles what it spent, and
  is refused with `run_not_permitted` once it is spent. A decision on that
  child's approval is refused the same way before anything is recorded. When
  the tree spent from a shared plan budget, the resumed child spends from it
  too, and its decision is refused with `plan_budget_exhausted` once the plan
  budget is spent. A child started under a host-built context outside a turn
  keeps the previous behaviour.

### Fixed

- A subagent child the runner starts again under a run tree the host built
  is no longer held against the run tree its session saved before (which
  refused it once that tree was spent, or charged it to that tree), and that
  saved tree is kept rather than replaced with nothing, so a later turn the
  runner does not start still continues it instead of a fresh root budget.
  The runner's own context is the runner's for the budget routes too, as in
  the PHP reference.
- A subagent child's depth is saved with its binding, and every later turn on
  the child runs at least that deep, a host context included, as in the PHP
  reference: a resumed child can no longer reset its nesting depth.

- A subagent child the runner starts under a run tree the HOST built (the
  parent's turn was handed a `RunContext` the host made) now saves its
  provider/model binding with the child session, as the PHP reference does.
  Before, only a child under a tree this runtime opened was saved, so the
  child's next turn outside the runner ran on the default provider. Only the
  context the runner itself builds and marks counts as the runner's; a
  context the host builds, or binds again, never saves a binding. Pinned by
  harness-plans hpl-0059 and hpl-0060.

- A subagent child's provider and model binding is now kept with the child
  session's durable data, as the PHP reference keeps it, not only on the row
  a paused run stopped on. A new message to a child session, a resume, and a
  turn under a context the host built all run on the binding the runner gave
  the child; before, a new message resolved its provider and model like a
  root run. A child session with saved run tree references and no saved
  binding is refused with `child_binding_missing`, the reference's code,
  before any request. A context the host supplies never replaces the
  binding or run tree a child saved: only the runner's own context writes
  them.
- `MemorySessionStore.withLock()` no longer unrefs its lock-wait timer while
  the wait is awaited. A script whose only pending work was a lock wait used
  to exit with code 13 (unsettled top-level await) instead of getting
  `session_locked`. The timer is cleared as soon as the lock is acquired.

- Every turn on a subagent child session that the runner did not start
  continues the child's run tree and the shared plan budget it was started
  under, not only the empty-prompt resume: a new message sent to the child
  instead of an answer to its approval no longer gets a fresh root budget,
  and is refused with `run_not_permitted` (or `plan_budget_exhausted`) once
  they are spent. The references are now kept on the child session as well as
  on the row it paused on, so a turn with a new message can read them. This
  matches the PHP reference.
- A run context the host hands a turn on such a child (`streamDecision()` or
  `send(child, '', …, context)`) is narrowed to what the run tree and the
  plan budget have left, and charged to them, instead of running on its own
  budget outside both. It is refused only when they are spent. The runner's
  own context for a child it is running is not charged twice.
- Which budgets a turn spends from is decided by one pure function,
  `PlanBudget.route()`, pinned across languages by the harness-plans corpus
  0.1.5 (hpl-0053..hpl-0055).
- The run-tree check before a decision is recorded uses the agent's
  `lock_ttl`, as the turn does, instead of a fixed 300 seconds.

- Agent plans (G-360), the port of the reference's: an agent drafts an ordered
  plan with `plan_draft`, a person approves it, and `session.plan().advance()`
  runs one step per turn. Off unless the new `Plans` service's config sets
  `enabled` and the mode sets `plans: true`. A step is done only when the agent
  called `plan_complete_step` and the turn ended cleanly; a refused approval
  fails its step. Plans are bounded (40 steps, 160-character titles, a first
  update under 8 KB) and refused, never truncated, when over. `plan_updated`
  run steps (contract `g282.3`) are off unless the config's
  `events.run_steps` is on; `plan.updated` events carry ids and counts only.
  See the README's "Agent plans".
- `ToolPolicy` refuses a policy naming a plan tool, in any spelling
  (`RESERVED_TOOLS`).

### Changed

- Approval requests are now written with `arguments_format: 1`, which records
  that the call's arguments were stored as the model sent them.
- An approved call whose request has no `arguments_format` and whose stored
  arguments are empty no longer runs on resume. 0.11.0 and earlier stored a
  call whose arguments arrived as a bare number or boolean as no arguments, so
  the two cannot be told apart. The call's result, recorded with no arguments,
  says the approval expired and asks the model to call the tool again; a new
  call needs a new approval. A `tool_approval_expired` event records it. Approvals pending
  with no arguments when you upgrade expire once, including ones written by the
  previous release.

### Fixed

- An approval has one answer, and a denial is final. `recordApproval()`,
  `recordDecisions()` and the new `runtime.decide(session, approvalId, approved,
  reason?)` check that an id is pending and record the decision under the
  thread's lock, which a call's start is recorded under too, and do not wait for
  the session. A repeated decision records nothing. An approval after a stored
  denial is refused with `approval_not_pending`; a denial after an approval
  revokes it as long as the call has not started. Where a thread holds several
  decisions for one id, a denial among them decides it.
- Tool call arguments holding values JSON has no form for are unusable, like
  unparsable arguments: `undefined` in a list, a function, a symbol, a bigint,
  or an object that is not a plain object (a `Date`, a `Map`, a class
  instance). Such a call asks nobody and runs nothing, and the model is told.
  These are exactly the values its digest cannot represent. Before, a gated call with
  such a value threw a `TypeError` out of `send()` when its decision event was
  digested, and a `Date` was digested as `{}` while being sent back as text.
  An `undefined` property still reads as an absent one.
- A named agent's `spend_ceiling` now holds across an approval pause. The
  agent's spend so far is stored on the row that asks for the approval
  (`harness_agent_spend`) and counted again when the run resumes, instead of
  starting at nothing. A subagent's child run resumed outside the runner keeps
  the provider and model it was bound to (`harness_binding`) instead of
  resolving them like a root run. Each `send()` with a prompt, and each
  `plan.advance()` without a context, still starts a new run tree; see the
  README.
- Whether a stored call's arguments are unusable is read from the turn being
  resumed only, so an older turn's call with a reused id no longer refuses a
  newer approved call.
- The file store reads a stored `arguments_format` written as anything but
  `1` (for example `1.0`) as no marker, as the PHP and Python harnesses do.
- A decision for an approval the session is not waiting on is refused with
  `approval_not_pending` (G-354), and no model turn starts for it:
  `recordApproval()`, `recordDecisions()` and `streamDecision()` refuse an id
  that was never asked, and a first approval of a call that already has an
  outcome. When one decision of a list is refused, none of its approvals is
  recorded. Streaming the same decision again records nothing new, and no call
  runs twice.
- A run's step limit (`max_steps`, and `max_steps_ceiling` for a named agent)
  now covers the whole run, including every pause for an approval and every
  resume after one. A resume (`send(session, '')` or `streamDecision()`) continues the paused run's step count
  instead of starting a new one, also when another worker resumes it from
  persisted state. The count is read from the stored thread rows, so no new
  state is written. A resume that finds the limit already reached still runs
  the calls a person approved, then finishes with `budget_exhausted` without
  another model call. A new prompt starts a new run with its own limit, as
  before.

### Added

- `ToolPolicy`, a host-owned list of approval-gated tools that run without
  asking a person (G-326). Built with `ToolPolicy.fromJson({ revision, allow:
  [{ server?, tool }], honor })`, the same JSON shape as the PHP and Python
  harnesses. Passed per launch as `AgentRuntime({ toolPolicy })` and replaced
  live with `runtime.setToolPolicy()`; the default `ToolPolicy.none()` changes
  nothing. Matching is exact: a padded, look-alike or case-variant name never
  matches, an entry without `server` never matches a tool that has one, and
  there are no wildcards. Confirmation and approval tools, malformed entries,
  and tools declaring `tier: 'destructive'` are refused with
  `tool_policy_refused`. `honor: false` turns the list off. A replacement
  applies from the next call; a call already waiting keeps waiting, and a call
  the old policy allowed is refused if the new one no longer does. The policy
  is never sent to the model and has no tool surface.
- `HarnessTool` takes optional `server` (the MCP server a tool comes from) and
  `tier` (`read_only`, `write`, `destructive`; advisory).
  `ToolRegistry.declarations()` lists what the static tools declare.
- A tool that arrives through `registerProvider` is scoped by the registry:
  its `server` is the provider's registered name, whatever the tool itself
  declares. A provider that forgets to set `server`, or a tool that claims
  another server, can no longer make a provider's tool match an unscoped
  entry or another server's entry. Only a natively registered tool matches an
  entry without `server`. Name a provider (`registerProvider(provider, owner,
  name)`) to give a policy a stable scope to list; an unnamed one is scoped as
  `provider:<n>`. `ToolAuthorizer`'s call-time wrapper now keeps `server` and
  `tier`, which it used to drop.
- Events `tool_auto_allowed`, `tool_approval_asked`, `tool_approved` and
  `tool_denied` for every call to an approval-gated tool, carrying
  `policyRevision`, `server`, `tool`, `argsDigest` (sha256 of the arguments'
  RFC 8785 canonical JSON; never the arguments), `decidedBy` (`policy` or
  `person`) and `harnessAgent`. They are emitted whether or not a policy is
  set, so a listener that expects only `run.*` events will now also see these.
- `canonicalJson()` and `argsDigest()`.
- Modes take optional `provider`, `model` and `agents` keys. Subagent declarations
  take optional `provider`, `model`, `agent` and `inherit_session_model` keys
  (G-321 E). For a run, the order is session > mode > agent > global.
- A subagent may run as another named agent with `agent`, but only when the parent
  mode lists that agent in `agents`. An unlisted agent, or a padded or mixed-case
  id, is refused with `mode_malformed` when the mode is resolved. Ids are never
  trimmed or case-folded.
- `agents.<id>.spend_ceiling` on `AgentRuntime` caps what that agent spends in one
  run tree. It is checked against the same root ledger before each model call. An
  agent over its ceiling is refused with `agent_spend_ceiling_exceeded`. One whose
  provider reported no cost is refused with `budget_unpriced`. A refused subagent
  returns to its parent as `exhausted`. Per-day windows are not implemented.
- Every run event of a named agent carries `harnessAgent`. Legacy events are
  unchanged.
- `RunLedger.agentCostUsd()`, `agentUnmeteredRuns()` and `assertAgentCeiling()`.
  `RunLedger.recordCost()` takes an optional agent label.
- `AgentRuntime.modeOf()`, `RunContext.binding`, a `binding` argument on
  `forChild()`, and the `ModelBinding`, `ModelChoice` and `HarnessAgentTag` types.
- `isAgentId()`.

### Changed (breaking)

- **A subagent's child no longer inherits the parent session's provider/model
  override.** `SubagentRunner` used to copy the parent's override onto the child
  session. For a legacy parent with no override, it wrote `'unknown'`. It now
  writes nothing. The child resolves its own subagent declaration first, then its
  own mode, then the parent's mode (same agent only), then the agent default and
  the global default. To keep the old behaviour, set
  `inherit_session_model: true` on the declaration. The child session's own
  override slot is not read for a subagent run, so a value an earlier version
  wrote there has no effect. The rule is the same in PHP and Python and is pinned
  by the `harness-agent-binding` corpus.

## 0.11.4

### Breaking changes

- The mode you choose with `usingMode()` now lasts until you switch it or call
  `forget()`. It is also kept in the durable store, under a key of its own. Before, it
  was lost with the session's short-lived state, and the next run used the default mode
  with that mode's tools and approvals. A looser mode lasts too: switch back with `usingMode()`
  when you meant it for one turn. A mode chosen with 0.11.3 or earlier is kept from
  the first turn on. When a kept mode is no longer configured, the turn is refused with
  `mode_not_configured`. `forget()` leaves one entry in the durable store, which says that
  the mode was forgotten. The entry holds the session's key as the store writes it, and
  nothing of the conversation.
- When the stored mode cannot be read, the turn is refused and the model is not asked. When it
  cannot be read during a run, a call that has not started does not run, and the run ends with
  an error before its next request to the model if the mode still cannot be read then.
- If you wrote your own durable store, it has to accept one more key per session, the
  session's key followed by `:mode`.
- A denial under an id nobody was asked about is refused with `approval_not_pending` and is
  not stored. 0.11.3 stored it without an error. Your application has to pass the denial on
  again under the right id; until then nothing stops an approval. Two exceptions: a denial
  whose id differs from that of a question only by spaces or invisible characters at its ends, or
  by the last digits that a number of 2^53 or more loses when it is stored as one, counts as the
  denial of that question. A denial whose id holds only spaces or invisible characters is stored,
  and it stops the waiting calls of the newest step.
- A `tool_result` row your application stores with a `result` of its own but without a call id
  now stops the calls of its step that wait to start, unless a call of that step has no id
  itself, also when its list holds good results for other calls. 0.11.3 ran them. Give every
  result the id of its call.
- An approval that your application stores itself with `thread().record()` runs nothing in a
  step that your application stored too, or that harness 0.11.2 or older stored. The model
  reads that the call may have run. In a step that harness 0.11.3 or later stored with its
  question, such an approval still runs its call when it stands in the list of a `tool_result`
  row or on a `tool_approval_response` row itself. Give the approval with `recordApproval()`,
  `recordDecisions()` or `streamDecision()` instead. In a step that your application or harness
  0.11.2 or older stored, an approval that a person gives after such an approval raises no error
  as long as the conversation has not gone on, but it changes nothing and does not run the call
  either.

### Changed

- An approval is checked against what is stored with the step. When that shows
  that the call is not, or may not be, one for your application to run, the approval
  has expired and no longer runs the call. The model reads that the approval has
  expired and can call the tool again, and a new call asks the person again. In
  a step your application recorded, the call may have run already; where it may,
  the model reads "Tool call was interrupted, it may have run".
- `tool_approval_expired` is emitted for these approvals too. Its `argsDigest`
  is the digest of the call's arguments as they are read, never the arguments.
- The same check is now made for every call when the model's reply arrives. A
  call that the reply shows is not, or may not be, one for your application to run
  does not run, also when its tool needs no approval, and nobody is asked to
  approve it. The model reads that the call did not run and that it can call the
  tool again. 0.11.3 ran such a call, or asked. A reply that switched models
  partway and was not streamed shows its calls only with prism 0.13.2 or later:
  with prism 0.4.0 to 0.13.1, none of the calls of such a reply runs.
- In 0.11.3, a decision with an approval id that was never asked was stored without an
  error, and it neither started nor stopped a call that was waiting. It is now refused with
  `approval_not_pending` and not recorded. This holds for a denial too: pass it on
  again under the right id. The two exceptions stand under Breaking changes. Until then
  nothing stops an approval. Record the step with its question before the decision.
- `recordApproval()` with an approval id that is not text is now refused with
  `approval_not_pending`, and nothing is stored. 0.11.3 stored the decision without an error.
- A tool call that a person refused before it started now shows the refusal to the model. A
  result your application stores for it afterwards is kept in the thread but not sent, unless
  the call has more than one question, its step uses a call id twice, or the result is stored
  after a later step that has a call with the same id and tool. In that last case it counts for
  the later call when it is stored before the next step with tool calls. Behind one more step it
  counts for neither call. The refusal is also read when a later step replaced the call's step.
  0.11.3 then said that a later step replaced it. In a chat where 0.11.3 stored that text, or
  another one that says the call was not run or got no answer, the refusal is now sent as well.
- Once a later step with tool calls stands behind the outcome the harness itself stored for a
  call that ran, a result your application stores for that call is kept in the thread but not
  sent. 0.11.3 sent both.
- When two steps have a call with the same id and tool, a result your application stores after
  the later one is sent with the earlier call only when it holds that call's arguments. Behind
  one more step with tool calls, it is sent with one of the two only when its arguments fit that
  call alone. A result that is sent with neither call stays in the thread.
- When a list of decisions holds an approval id that was never asked, `recordDecisions()` and
  `streamDecision()` throw `approval_not_pending` and store none of its approvals. Its denials
  that are in time are stored. A denial whose id differs from that of a question only by spaces
  or invisible characters at its ends, or by the last digits that a number of 2^53 or more loses
  when it is stored as one, counts as the denial of that question. A denial whose id
  holds only spaces or invisible characters does not count as such an id: it is stored, and it stops the waiting calls of the newest step.
- A first approval for a call whose result your application recorded itself is now
  refused with `approval_not_pending`. 0.11.3 stored it and ran nothing.
- An approval of a question that names no call of its step is now refused with
  `approval_not_pending`. 0.11.3 stored it and ran nothing.
- A denial that comes after its call has started, after the call has a result, or where a
  stored result without a call id can be the call's, is now refused with `approval_not_pending`
  and not recorded. 0.11.3 recorded it and raised no error.
- When a step and its approval were stored by 0.11.2 or older, or by your application
  itself, nothing shows whether the call started. A denial that comes after such an approval
  now reads "Tool call was interrupted, it may have run", followed by the reason if there is
  one. In 0.11.3 the model read the reason alone, or "User denied tool execution". Where 0.11.3
  stored for such a call that a later step replaced it, the model now also reads that the call
  may have run. So it does for a call that nobody was asked about, in a step stored by 0.11.2
  or older or by your application. A call with a question that nobody approved keeps the stored
  text, or reads the denial.
- `recordDecisions()` and `streamDecision()` now record a decision whose
  `approved` is missing or not a boolean as a denial, and a denial is final.
  0.11.3 threw a `TypeError` and recorded nothing.
- When a step your application recorded is replaced while a call of it waits, the
  model now reads "Tool call was interrupted, it may have run", and no result is
  stored. 0.11.3 stored that a later step replaced it.
- A call to a tool the current mode does not gate, on a step the application recorded,
  with no decision, is now reported as possibly run, where 0.11.3 reported it denied.
- The `tool_result` step for a call nobody answered is now sent after its outcome is
  stored, and so after the steps of the other calls. It is not sent when the outcome
  cannot be stored.
- Provider content stored with a step the harness recorded is left out of the
  request when it shows that one of the step's calls is not, or may not be, one
  for your application to run. The step is then sent from its text and its tool
  calls. The stored row is not changed.
- Behaviour change: A run that is cancelled or out of time starts no approved call. The
  approval stays stored, and a later run can still start the call. If a call is still waiting
  then, a new message given to that run is not stored: send it again. Calls of the same
  reply that need no approval are not started either, and the model reads that. Before, they
  still ran.
- Behaviour change: the `offer` policy of `ToolAuthorizer` is also asked right before
  each call, and no longer only when a run starts. When it then says no, the call does
  not run, also when a person approved it. This holds for a tool your application
  wrapped with `authorizedTool` too, also where the runtime has no authorizer: the `offer`
  policy of that wrapping, which was never asked again before, is now asked right before
  each call. A tool of yours that calls such a wrapped tool from its own `handle` is not
  covered: only the `call` policy is asked there, and an error it throws is reported as
  that tool's failure. Right before a call, both policies see the session's mode of that
  moment. Before, they could read the mode the run started with.
- Behaviour change: when the `offer` or `call` policy throws right before a call, the run
  ends with that error and the call does not run. An approval of the call stays stored,
  and a later run can still start it. Before, a `call` policy that threw was reported to
  the model as a failed tool, with the text of its error, and the approval was used up.
- Behaviour change: each `call` policy gets its own copy of a call's arguments. What it
  changes there no longer reaches the tool, which gets what the person approved or what the
  model gave. If your `call` policy corrected arguments, do that in the tool.
- Behaviour change: `RunBudget` and a subagent's declared limits refuse a negative,
  fractional-step, non-finite or text value with a TypeError. Before, a declared 2.5 steps
  counted as 2, a declared step limit that was no number became the default number of
  steps, and a declared cost or time limit that was no number became no limit.
- Behaviour change: `RunLedger.recordSteps()` refuses a value that is not a whole number of
  0 or more with a TypeError, and the run's steps are then used up. Before, a value that is
  not a number switched the step limit off.
- Behaviour change: a request to the model that fails counts as unknown cost, also when it
  failed on your side before anything was sent, unless the provider refused it before it
  generated anything. A reported cost that is negative or not a finite number counts as
  unknown too. Under a cost cap the run then stops before its next request.
- A reply that gives two of its calls the same id is refused with the new error code
  `duplicate_tool_call_id`. None of its calls runs, and nothing of the reply is stored.
- A reply with a call that has no name is refused with `tool_not_available`. None of its
  calls runs, and nothing of the reply is stored. 0.11.3 stored the reply and ran the
  calls before that one.
- When a subagent fails, the calling model reads "The [x] subagent failed. Calls it made
  may have run.", or "The [x] subagent failed before it made a call." when that is
  certain. It no longer reads the error's message, which is on the `run.failed` event and
  in the subagent's own run record.
- A call to a subagent whose task is not text does not start the subagent. The model reads
  "The [x] subagent did not start: its task has to be text."
- The message of an `approval_not_pending` error is new, and it can name several approvals.
  Read `error.code`, not the message.
- The static method `HarnessError.approvalNotPending()` is gone, and
  `HarnessError.decisionsNotRecorded()` takes its place. If your application called it, call
  `HarnessError.decisionsNotRecorded([{ approvalId, why: 'replaced' }], [], [])`. The code of
  the error is still `approval_not_pending`.
- The text about skills in the prompt no longer tells the model to use `skill_read` for
  referenced files. If your application registered a tool of that name, say so in your own
  prompt.
- The reason you cancel a run with is no longer repeated to a model.
- The session key is no longer in the message of a `session_locked` error, or of a
  `FileSessionStore` error about a stored payload or thread log that cannot be read.
- When the task source of `complete_task` throws, the model reads a fixed text and not the
  error's message.
- The start and the end of a run, `usingModel()` and `usingProvider()` now take a short
  lock in the durable store, as `usingMode()` and `forget()` do. `usingCapability()` and
  `forgetCapability()` take one too. If it cannot be had within five seconds, they throw
  `session_locked`. At the start of a run nothing has been sent or stored then; at its
  end the messages and tool results are stored already, so do not send the same message
  again.

### Fixed

- A result your application records for a call while the run is answering the
  same step now stands, and the model reads it. An approved call that has not
  started then does not run. If the call has started, its own result is not
  recorded.
- A user or assistant message your application records while an approved call
  runs now stops the calls of the same step that have not started.
- An approval or a denial that arrives while a run is answering the same step is no
  longer lost. When it is stored before the run records the outcomes, it counts: an
  approved call can then start, and the model reads the reason of a denial. One that
  comes later is refused with `approval_not_pending`. 0.11.3 stored that nobody had
  answered.
- An approval stored before its question does not start the call, also when your application stored
  the step with the question while an approved call of an earlier step ran. Approve after the
  question, under an id that no earlier step asked under. A denial stored before its question still
  stops the call.
- When an approval was stored before its question, and no earlier step asked under that id, 0.11.3
  accepted a second one, given after the question, but did not store it and raised no error. After
  the update the second one does not count either: the call does not start, and the model usually
  reads "No approval response provided". Approve it again before the next `send()`.
- A denial whose reason is an empty text now reads "User denied tool execution". 0.11.3
  gave the model an empty result.
- An approved call whose stored arguments cannot be read does not run, as before. In a
  step your application recorded, for a tool the current mode asks nobody about, the
  model now reads that the call may have run.
- An approved call is no longer refused because an earlier step used the same call id
  with arguments that could not be read. It runs on its own arguments.
- When a call, or a failure of the store between two calls, ends the run with an
  error, the results of the calls of the same step that ran before it are now
  stored.
- An answer stored in a form that cannot be read, or a denial that does not say
  which approval it is for, now stops the calls of its step that need approval
  and have not started. This includes a row of a type of your own with
  `approved` other than `true`.
- A stored denial that names no question of the conversation, and no earlier answer, now
  stops the calls of the newest step that wait. So does a denial of a question that names no
  call of its step. The model reads that it is not clear whether they may run. Before, such a
  denial stopped nothing. The error code of such a call is `approval_denied`, as for an expired
  approval.
- An approved call no longer runs when its step has a stored question that names no call. The
  model reads that it is not clear whether the call may run, and can ask again. 0.11.3 ran the
  call, unless two such questions named the same id. There are two exceptions. A question about a
  call of an earlier step stops nothing once it is answered, when no user or assistant message was
  stored between the newest step and that answer; an answer after such a message comes too late.
  A question under an approval id that an earlier step asked first stops nothing either.
- A denial stored under the second id of a call stops that call. 0.11.3 ran it.
- An approval no longer runs a call when it may belong to another question, of the same step or an
  earlier one, because one of the two approval ids was stored as a number of 2^53 or more. Such a
  number can lose its last digits. The model reads that it is not clear whether the call may run,
  and can ask again. 0.11.3 ran the call.
- A denial with all digits now counts for a question whose approval id was stored as such a
  number. When it can mean two questions, it counts for both. 0.11.3 did not count it, and an
  approved call ran.
- An entry of a stored thread that is not an object is no longer deleted by the
  next write. `thread().messages()` now returns it, as a message of the type
  `harness_unreadable` at position 0, and it is never sent to the model. When it stands
  after the approval of a call that has no result, the call does not run and the model reads
  "Tool call was interrupted, it may have run".
- An approved call whose stored start is damaged does not run again as long as the harness can
  still tell that the start is its own and which call it is about. The model reads "Tool call was
  interrupted, it may have run". Where the start names another call of the step, that call does
  not run. When the thread entry has lost its `harness` field or the start itself, or the ids of
  the start no longer fit the call, the harness may not recognise the start, and the call can run
  again.
- An approved call no longer runs when a result is stored for it that cannot be read: a list of
  results that is not a list, or an entry that is not an object, or has no call id or an empty
  one, in a step whose calls all have an id. The model reads "Tool call was interrupted, it may
  have run". 0.11.3 ran the call. The same holds for a `result` on a `tool_result` row itself
  without a call id, also beside a list with other results, and for one that names the call
  beside a list.
- The same holds for a result that names the call in a row of a type the harness does not know. A
  result there without a call id stops nothing, and neither does a result in a `system`,
  `tool_approval_request` or `tool_approval_response` row: store results in a `tool_result` row.
- A result your application records under the second id of a call (`result_id`, the `resultId`
  your client gave) now counts as the result of that call: an approved call then does not start,
  and the model reads your result. Such a result never takes the place of what the tool of a call
  gave. The call's own id goes first. When the two ids of a result
  name two different calls, or its id could mean two calls of the step, none of these calls
  starts. The same holds when only the second id of a result fits, and it is the own id of an
  earlier call and the second id of one of the step. When two calls of the step have the same
  second id, a result with both ids of one of them also stops the other. The model then reads
  "Tool call was interrupted, it may have run" of each of them that has no result of its own.
  0.11.3 started such calls.
- An approved call that also has a question under its second id does not run, as with two
  questions under one id. The model can call the tool again. 0.11.3 ran it.
- A stored denial now stops the call in the row of the step or behind it: in the list of a row
  of any type, or on the row itself beside an `approval_id`. The id can be the approval id or
  the id of the call. A row with `approved` but no `approval_id` on the row itself is your
  application's own data and no denial, except in a `tool_approval_response` row and in a row
  of a type the harness does not know. Every value of `approved` other than `true` is a denial,
  `null` too, and so is a list entry without `approved`. 0.11.3 read denials only in the list
  of a result row and in a `tool_approval_response` row, under the approval id, and ran the
  call when an approval was stored too.
- A reply whose `toolCalls` is not a list, or holds `null`, is no longer lost. Its text is
  stored and returned, and its good calls are handled as usual. 0.11.3 ended the run with an
  error.
- A `FileSessionStore` lock left by a process that died no longer blocks its
  session for ever after the machine restarts. The lock is taken over when the
  machine's own records (the Windows System event log, or the systemd journal
  on Linux) show that its owner belonged to an earlier start of this machine.
  Locks written by earlier versions are recovered too.
- On Windows, a lock left by a dead process is recovered after the clock was
  corrected. Each correction moves the boot time that Windows reports, so the
  owner used to look like it came from another start and stayed held.
- A save that removes a dead owner's lock just as its wait runs out now takes the
  free lock instead of failing with `session_locked`.
- A mode switched while a run is going now counts for the calls of that run that have not
  started. A tool the new mode does not have does not run, and a call that now needs a
  person's approval does not run without it. This holds in both directions. If the new mode asks
  nobody about a tool, the next call of it in the running run starts without asking a person, also
  when a person refused an earlier call like it. A call that was already asked about still needs
  its answer. With `send()` and `streamSteps()` the run also
  no longer writes its old mode over the new one when it ends.
- A `Session` object used for several turns now reads the session's mode, model and provider
  from the store at the start of each turn. In 0.11.3 `send()` and `sendStructured()` on
  such an object went on with the ones it had read before, also after another worker had
  switched the mode or called `forget()`.
- A tool result that cannot be written as JSON no longer ends the run. The model reads that
  the tool ran and that its result is not shown.
- A tool that changes the arguments it is given no longer changes the stored call.
- The results of a step whose calls share an id, or where more than one has none, are now sent to
  the model in the order of its calls. Stored rows do not change.
- When a tool that has started raises `call_not_authorized`, the model now reads that the
  tool failed. Before, it read that an approved call did not run, and any other call ended
  the run.
- A call that needed no approval when it started and has no result now reads "Tool call was
  interrupted, it may have run", also when the mode has since been switched to one that asks
  about its tool.
- A mode that is not configured is refused, whatever its name.
- A capability you take away with `forgetCapability()` stays away when another worker changes
  another capability of the same session at the same moment.
- With `MemorySessionStore`, a wait for a lock that times out no longer lets another caller
  in while the first one still holds the lock.
- The file store now writes a thread entry completely or reports the error. Before, on a
  full disk, an entry could be lost without an error.

### Added

- `lockOwner` on a `session_locked` `HarnessError`: `running` when a process
  with the owner's PID runs on this machine, `unproven` when the owner cannot be
  proved dead. The README says what to do about a lock that does not go away.
- `complete_task`: pass `onSourceError` to receive the error your task source threw. The
  model reads a fixed text instead, and without the callback the error is not kept
  anywhere.
- The error that ends a turn after tool calls were started has the property
  `startedToolCalls`, one sentence that names them. The `run.failed` event has the same field.

### Upgrading

- If your own store has one lock for all keys, give it a lock for each key before you
  update. The methods that change the mode, the model, the provider or a capability,
  `forget()`, `beginRun()`, `completeRun()` and `failRun()` now take a lock in the durable
  store. Called inside `session.lock()` on such a store, they wait for that same lock and
  throw `session_locked`, or wait without end if your lock has no time limit.
- Stop all workers of 0.11.2 or older before 0.11.4 runs on the same store, because they do not
  record that a call has started: 0.11.4 could run a call again that they approved and started,
  or tell the model that it did not run although it did. If 0.11.2 or older has already worked
  on a store after 0.11.3 did, stopping its workers is not enough for the chats it worked on: a
  call it had started can run again. Before you update, check for each approved call without a
  result whether its tool ran. If it did, record the result of the call, or deny the approval
  and say in the reason that the tool has already run.
- Stop all workers of earlier versions before 0.11.4 serves the same sessions. They do not
  know the lasting mode, so they can go on in an earlier one or put it back.
- If your processes keep the short-lived state in separate stores that survive the update,
  such as files on each host, set each session's mode again in every process after the
  update. Until then, the mode a process stored before counts there and can replace a newer
  one.
- If a PHP app shares the store, it must not serve the same sessions as 0.11.4 until it runs
  `particle-academy/prism-harness` 0.26.12 or later, nor a Python app until it runs
  `prism-ai-harness` 0.5.5 or later.
- An approval that is pending when you upgrade can expire once, as described
  above. The model is told that it can call the tool again.
- Approvals that were given under 0.11.2 or older and have not been acted on yet are not
  carried out after the update when your application, or 0.11.2 or older, stored the step. The
  model is told that the call may have run, and the approval has to be given again when it asks
  again. When 0.11.3 stored the step with its question, the call runs. When your application added
  the question in a row of its own to a step that harness 0.11.3 or later stored, no approval runs
  the call: the model reads that it may have run, followed by your reason if you deny it before the
  conversation goes on, and `recordApproval()`, `recordDecisions()` and `streamDecision()` refuse
  the approval with `approval_not_pending`.
- If a conversation was stored by 0.4.0 to 0.6.0, a question can appear again although its
  tool already ran: those versions could lose a stored yes when two processes wrote the
  same conversation. Check whether the tool ran before you approve it again. With the
  stores that come with the package, 0.7.0 and later don't lose it.
- If your own store writes inside a database transaction of your app, do not call the
  session inside that transaction: if it is rolled back, the stored start of an approved
  call is lost, and the call can run again. Call it after the commit. The stores in this
  package are not affected.
- Use this version together with prism 0.13.2 or later. With prism 0.13.2 and harness 0.11.3,
  a call that was already waiting for an answer before you updated prism still runs after an
  approval, even when it is not one for your application to run.
- In a chat stored with prism 0.4.0 to 0.13.1, a reply that switched models partway and was not
  streamed does not show which of its calls are for your application to run. None of them runs
  after an approval. The model reads that the approval has expired. It can call the tool again,
  and the person is then asked again.
- Streamed OpenAI Responses tool calls need prism 0.13.0 or later. With 0.12.0 they are sent
  without a call id.

### Known limits

- A denial of an earlier question may not stop a later call that was approved on its own, even
  one with the same id, tool and arguments. `recordApproval()`, `recordDecisions()` and
  `streamDecision()` refuse such a denial with `approval_not_pending`; `thread().record()` stores it
  without an error. Deny the later call under its own approval id.
- When the stored questions of a step with two or more calls are damaged, the model reads
  "Tool call was interrupted, it may have run" also of a call that only waited for an answer.
- Store approval ids as text. When one is stored as a number of 2^53 or more, an approved call may
  not run, because the id can be the same as that of another question.
- Use a new approval id for each question: the harness cannot know the id of a question that your
  application removed from the chat. An approval under an id that an earlier step asked under is
  refused with `approval_not_pending`, and the call of the later question does not run. When your
  application records a step in which two approval
  requests have the same approval id, none of the step's calls that wait for approval runs, not
  even one with an approval of its own. The model can then read "Tool call was not run because
  another call in this step has the same id" also of a call whose id no other call has.
- When harness 0.11.2 or older stored a step and your application later adds a question in a row of
  its own about a call that needed no approval, an approval of that question can run the call
  again: check first whether its tool ran, and if it did, deny the approval.
- When your application stores a step itself and runs one of its calls, the harness does not know that
  the call ran, and an approval given after that can run it again. Store the result of each call your
  application runs before you ask for an approval.
- An approval given through the Python harness does not run the call of a step that your application
  or harness 0.11.2 or older stored: the model reads that the call may have run, and a further
  approval changes nothing. Give the approval through the harness that runs the chat.
- When a denial counts for two questions and the call of one of them has already run,
  `recordApproval()` throws `approval_not_pending`. The denial is still stored for the other
  question and stops its call.
- A denial your application stores under the second id of a call stops that call, but the model
  does not read its reason.
- When your application records a further step while a call runs, and that run then goes on with
  your new message or an answer of the model, an approval given for the further step after that is
  accepted, but its call does not start. The model reads that the tool is not available. Ask for
  the call again in the next turn; the person is then asked again.
- The limits you declare for a subagent hold for the run its parent starts.
- A subagent called without a task still starts, with an empty prompt.
- When a subagent stops to wait for a person's yes, its outcome is `completed` and the
  parent's model is not told that a call waits. That call has not run. Calling the subagent
  again closes that question without an answer, unless the yes was already stored.
- A cap covers what is counted in one `RunLedger`. A run with a new ledger starts at no
  cost and no time.
- Two processes that work on one session at the same moment can still get in each
  other's way: of two runs, only the record of the later one is kept, and what one of
  them reads can be out of date when it writes. A change of the mode, the model, the
  provider or a capability is kept. Do other such work inside `session.lock()`.
  Do not start a turn inside it: streamed turns and turns that answer an approval take that
  lock themselves.
- A capability taken away during a run does not take away the tools that run already has: a
  tool built from it when the run started keeps what it read then until that run ends or
  stops for an approval. To stop its calls too, check the capability in the `offer` or
  `call` policy; both are asked again right before each call.
- A mode switched in the moment between the harness's last look and the start of a tool
  does not stop that call.
- When your application changes a mode under the same name while a run goes on, the change
  counts from the next run. A tool that now needs approval still runs without it until then.
  To have it count for the calls that have not started, switch the session to a mode with
  another name that has the change, or cancel the run. Switching back to the first name
  during the same run brings back the rules the run began with.
- A named agent keeps its own copy of its modes, made when the agent is first used. A later
  change to the configuration or to the application's other modes does not reach it. A tool
  that now needs approval keeps running without it there. Change such a mode with
  `modes.forAgent(name).replace()`; that change counts from the next run.
- The harness checks each reply your client returns, before it runs a tool. Tools that
  your client runs itself are outside the harness: nobody is asked to approve them.
- If calls of two steps have the same id and tool and your application records the result of the earlier
  call only after the later step, that result counts for the later call when it is recorded
  before the next step with tool calls: the later call does not run, even when it was approved,
  and the model can read the result as that call's own. If the later call has already run, the
  model can read that result instead of the call's own. No error says so when the approval was
  already stored. Behind one more step with tool calls, the result counts for neither call and is
  sent with one of the two only when its arguments fit that call alone. When only the id is the same
  and the tools differ, the later call does not run either. If the result is sent to the model, it
  goes with the earlier call when it has that call's tool name, and with the later call when it has
  none, or the later call's, and is recorded before the next step with tool calls. Record each
  result directly after its step, or give every call its own id.
- With OpenAI Responses, when two calls of a conversation have the same second id (`result_id`),
  prism refuses every later request of that conversation with `duplicate_tool_call_id`. Start a
  new session.
- When two or more calls of one step have no id, need nobody's approval and have the same
  arguments, and your application records results for some of them while the step runs, nothing
  tells which call a result is for: a call your application has already done can still run, and a
  call that ran can be reported as one that may have run. The same can happen when the arguments
  of a result fit none of the calls; the result then stands in place of the first call's own.
  Give every call its own id. With prism 0.13.2 or later every call has one.
- When a stored step holds two calls under one id, or without an id, and your application later
  stores a result under that id, the model can read that result at the wrong one of the two calls,
  also at one a person refused. Give every call its own id.
- A result your application stores for a call that needs no approval does not stop that call when
  the harness is about to start it, also while a policy is asked: the tool then runs as well, and
  the work can be done twice. Let only one of the two do the work, or have the tool check first
  whether it is already done.
- In a step whose calls share an id, or where more than one has none, store a result with the id and
  the tool name of its call. Otherwise the model does not read it at that call, and can read that
  the call did not run.
- When an approved call does not run, no event names the approval. Usually the reason is
  stored as the call's result in the thread, and `streamSteps()` and `streamDecision()`
  show the call as refused in that turn; with `send()`, build the runtime with
  `stepEvents: true` to get those steps as `run.stepped` events. There is no such step
  when a later step or message had replaced the call's step before the run came to answer it: then
  only the stored result says so. When your application recorded a result for the call, that result
  stands, and nothing else says that the call did not run. For steps your application recorded, and
  for approvals stored by 0.11.2 or older, the reason may not be stored at all.
- An owner that may be alive is still not taken over: one from another machine
  or container, one the records do not show, and one whose record cannot be read
  all stay held. After a restart, a lock therefore also stays held on macOS, in
  every container and WSL2 distribution, in a systemd service with
  `ProtectKernelTunables=yes`, and for a Linux user who cannot read the system
  journal. On any Linux machine it also stays held while another process uses
  the owner's old PID, most likely for services started at boot. These locks
  stayed held before this release too.
  There is one exception, and it is not supported: when a machine and a copy of it
  made while it ran or was hibernated (a clone, a snapshot or a restored backup) share the
  folder, a live owner can be taken for one from an earlier start.
- With `FileSessionStore`, a mode set with `usingMode()` in the last seconds before a power cut or
  a crash of the whole machine can be lost. The mode from before, or the default mode, is then
  back, and it may ask for fewer approvals.

### Not tested

- Recovery after a real restart was tested on one Linux system, a Debian 12
  virtual machine, with TypeScript and Python each taking the other's lock. A
  real Windows restart, hibernation, Fast Startup, LXC and macOS were never
  tested.


## 0.11.3

### Changed

- BREAKING: a decision for a paused step that has been replaced is refused with
  the new error code `approval_not_pending`, and nothing of that batch is recorded.
- A denial can revoke an earlier approval. A later approval does not undo a
  recorded denial.
- A paused step is replaced by a later step with tool calls, and by a user or
  assistant message your application records with `thread().record()`.
- When two calls of a step have the same id, none of its calls that need approval
  runs.
- An approved call is recorded as started before it runs. When its result is never
  recorded, the model reads "Tool call was interrupted, it may have run".
- A tool result answers only a call of the step it was recorded after, and the
  model is sent each step's results directly after the step.
- Thread entries the harness records carry a `harness` field. A custom store must
  keep it. An approval that is pending when you upgrade can be replaced once.
- An empty prompt continues the current turn and its step count.
- Provider content on an assistant row your application records is sent only when
  it is the row's own. Reasoning on such a row is never sent.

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
