# Changelog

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
