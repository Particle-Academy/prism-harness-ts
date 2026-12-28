# Prism Harness for TypeScript

Durable agent sessions — threads, session state and store drivers. The
TypeScript port of [`particle-academy/prism-harness`](https://github.com/Particle-Academy/prism-harness).

Zero runtime dependencies. Node 22+.

```
npm install @particle-academy/prism-harness
```

```ts
import { FileSessionStore, MemorySessionStore, PrismHarness } from '@particle-academy/prism-harness';

const harness = new PrismHarness({
  drivers: {
    memory: () => new MemorySessionStore(),
    files: () => new FileSessionStore('./storage/harness'),
  },
  stores: { ephemeral: 'memory', durable: 'files' },
});

const session = harness.for({ type: 'User', id: 7 }).session('support');

await session.usingMode('plan').then((s) => s.usingModel('claude-sonnet-5-5'));

await session.lock(async (live) => {
  // whatever must not happen twice
  await live.beginRun('run-1', 'plan', 'anthropic', 'claude-sonnet-5-5');
});
```

With these stores, `session.lock()` holds within one process only, because it uses the
ephemeral store. If several processes work on one session, give the ephemeral slot a
store whose lock holds across them.

## Named agents

Select a stable agent id in trusted application code, using
[a-z][a-z0-9_-]{0,63}. The existing calls without an agent retain their addresses.
Each named agent has its own tools, providers, modes, session state, threads and
default task list.

```ts
import { AgentRuntime, ModeRegistry, ToolRegistry } from '@particle-academy/prism-harness';

const tools = new ToolRegistry(), modes = new ModeRegistry();
tools.forAgent('support').register({ name: 'lookup', handle: () => 'found' }, 'app.support');
modes.forAgent('support').register('reply', { tools: ['lookup'] }, 'app.support').setDefault('reply');
const runtime = new AgentRuntime({ tools, modes,
  client: async () => ({ text: 'done', finishReason: 'stop' }),
}); // Replace the synthetic client when connecting a model.
const session = harness.forAgent('support').for({ type: 'User', id: 7 }).session('case:42');
const descriptors = await runtime.effectiveTools(session, 'reply');
```

Import ToolRegistry, ModeRegistry and AgentRuntime from this package. When the
harness is constructed with runtime, its bound agent also exposes
effectiveTools('reply', participant, scope). Descriptors contain name, owner and
source and come from the model offer resolver. Inspection executes no handler,
creates no session, thread or index entry and makes no model/provider request
or logical state change. Reads may physically purge expired entries, exactly as
an ordinary store read does. Explicit state writes during resolution refuse.

The mode list is the ceiling for named and legacy sessions. Caller-supplied
names narrow it; omitting names uses the mode's full list, and an empty list
offers no tools. A requested `*` selects the mode's ceiling. Other names outside
the ceiling fail before the model is called.

Legacy callers that intentionally need the previous replacement behavior can
set `AgentRuntimeOptions.allowLegacyToolListWidening` to `true`. This permits
widening only in the legacy namespace; the configured authorizer still filters
the offer and tool calls. Named agents always retain their ceiling. Remove an
old explicit `narrowRequestedTools: false`: it now raises a migration error.
Explicit `true` remains supported, and conflicts with the widening opt-out.
Named agents inherit no legacy authority. Builtins require explicit registration and
mode selection. Named-agent duplicates are refused; use
tools.forAgent('support').replace(replacement, 'app.support', 'app.support.v2')
for an intentional replacement.

Legacy registries retain duplicate overwrite and existing cross-kind precedence.
Use `new ToolRegistry({ refuseDuplicates: true })` and
`new ModeRegistry({ refuseDuplicates: true })` to refuse legacy duplicates.
Named session addresses are immutable and validated; legacy participant/scope
values retain their existing mutable behavior.

AgentRuntime's agents map accepts provider/model, max_steps_ceiling,
max_output_tokens_per_call and lock_ttl/lock_wait overrides. Unset scalars fall
back to config; explicit null clears nullable defaults. Caps narrow the existing
shared RunContext ledger and output budget. ToolAuthorizer's agents map supplies
enabled/offer/call policy overrides, retaining invocation-time rechecks.
The `offer` policy is asked for each tool once when a run starts, and once more
right before each call. When it then says no, the call does not run and the
model reads that the tool is not available. When either policy throws right
before a call, the call does not run and the run ends with that error; an
approval of the call stays stored, and a later run asks again. Right before a
call, both policies see the session as it is at that moment, its mode included.
This holds for a tool your application wrapped with `authorizedTool` too, but not for a
tool of yours that calls such a wrapped tool from its own `handle`: only the `call`
policy is asked there, and an error it throws is reported as that tool's failure.
`streamSteps()` and `streamDecision()` ask both while they hold the session's lock, and
any run that resumes after an approval can do so too: a policy must not call
`session.lock()` itself.
PrismHarness's agents map separately supplies ttlSeconds, defaultScope and
defaultTaskList. Typed ParticipantRef values require a ParticipantAdapters actor
resolver; a child keeps the already-bound actor. Existing plain participants
continue to work.

## Resolved, never held

A server handles a request and moves on, so a session cannot be an object kept
in memory the way a single-process agent's is. Every call rebuilds one from a
store. A fresh worker sees the conversation and the mode as the last request left
them, and the model and provider for as long as the `ephemeral` slot keeps them. A looser
mode lasts too: switch back with `usingMode()` when you meant it for one turn. All
workers of a session must use the same durable store: without it, a worker can miss a mode
that another worker switched.

## The two halves

State is split into named slots, because the halves have genuinely different
requirements:

| Slot | Holds | Losing it means |
|---|---|---|
| `ephemeral` | selected model and provider, run bookkeeping | falls back to a default |
| `durable` | threads, active mode, stored capabilities, agent task lists | work is gone |

**A store that reports itself volatile is REFUSED for the durable slot**, at the
moment a session is opened. That is the guard the package exists for: a cache is
disposable by definition, and the durable slot holds approvals a human has not
answered yet. Accepting it and finding out later is exactly the failure this
package was written to avoid.

`session.forget()` drops the short-lived state and the chosen mode, so the next run uses
the default mode. It also drops the model, the provider and the run record. The conversation,
the capabilities and the task lists stay. In the
durable store it leaves one entry that says the mode was forgotten. The entry holds the
session's key as the store writes it, and nothing of the conversation. Without a named
agent, that key contains the participant's id and the scope in readable form.

`usingMode()` throws when a store cannot write the change. The new mode can already be in
use then: set the mode you want again before the next run.

When the stored mode cannot be read, the turn is refused and the model is not asked. When it
cannot be read during a run, a call that has not started does not run, and the run ends with
an error before its next request to the model if the mode still cannot be read then.

Construct a `PrismHarness` with no drivers and it works — and then refuses
durable state, loudly, with a message that names the fix. That is deliberate. A
package that silently accepted an in-memory durable store would pass every test
on one process and lose a half-executed action the first time it ran on two.

## The same address as PHP

`Session.key()` is byte for byte what the reference builds: `session:` plus the
sha1 of the participant type truncated to 12, the participant id, and the scope.
Matching exactly is what lets a PHP app and a TypeScript agent **share one store
and resolve the same session**. A different digest would give two conversations
that look identical and never meet.

## Threads

`record()` assigns positions inside the store lock, reading the current length
and writing the new messages as one operation. Two turns landing concurrently
would otherwise both read position 4 and both write position 5, silently losing
a message — the race the reference tracks as prism-harness#2.

## Attachments

A turn can carry media alongside its prompt:

```ts
import { Image } from '@particle-academy/prism';

await runtime.send(session, 'What is wrong with this layout?', undefined, undefined, [
  Image.fromBase64(screenshot, 'image/png'),
]);
```

Pass `prism-ts` media objects or media already serialized. Attachments are stored
with the turn in the shape `UserMessage.fromObject()` rebuilds. Each one must be
an image, document, audio or video that carries its bytes, a provider file id or
document chunks. The same rules as the PHP reference and the Python port apply,
pinned across all three by prism-parity's `harness-turn-attachments` corpus.

**Refused, with a `HarnessError` whose `code` names the problem:**

| Code | When |
|---|---|
| `attachment_by_reference` | built from a URL or read from a file |
| `attachment_not_media` | anything other than those four media types |
| `attachment_empty` | no bytes, no file id and no chunks |
| `attachment_without_prompt` | attachments with an empty prompt |

A refusal happens before a run starts: no run, no events, nothing in the thread.

## Provider options per mode

A mode can declare `provider_options`. They reach your model client unchanged,
as `request.providerOptions`, on every step of every run in that mode. Pass them
to your provider call (with `prism-ts`, `withProviderOptions()`):

```ts
import { ModeRegistry } from '@particle-academy/prism-harness';

new ModeRegistry({
  modes: { overseer: { system_prompt: '...', provider_options: { thinking: { type: 'adaptive' } } } },
});
```

A value that is not a map is refused when the mode is resolved, with
`mode_malformed`.

## What your model client receives

`request.messages` is the thread, oldest first, in the shape the PHP reference
stores Prism's messages:

| `type` | Carries |
|---|---|
| `user` | `content`, and `additional_content` when the turn has attachments |
| `assistant` | `content`, `tool_calls` (`id`, `name`, `arguments`, `result_id`, `reasoning_id`, `reasoning_summary`), `additional_content`, `tool_approval_requests` |
| `tool_result` | `tool_results` (`tool_call_id`, `tool_name`, `args`, `result`, `tool_call_result_id`, `artifacts`), `tool_approval_responses` |

Consecutive tool result rows reach the client as one, so each call's result is
sent to the provider once. Return a call's provider ids as `resultId`,
`reasoningId` and `reasoningSummary`, and provider state for the turn as
`additionalContent`: they are recorded and come back in `messages`.

The harness checks each reply your client returns, before it runs a tool. Tools that
your client runs itself are outside the harness: nobody is asked to approve them.

## Structured turns

When the answer is a document rather than prose, hand the turn a schema:

```ts
const schema = {
  name: 'plan',
  type: 'object',
  properties: {
    title: { type: 'string' },
    steps: { type: 'array', items: { type: 'string' } },
  },
  required: ['title', 'steps'],
};

const response = await runtime.sendStructured(session, 'Plan the release', schema);

response.structured; // { title: 'Ship it', steps: ['write', 'test'] }
response.text; // the document as the model wrote it
```

It is the same run as `send()` — the mode's system prompt, its tools, the step
budget, the events — asking the provider for structured output. Your client
receives the schema as `request.schema` and returns what it parsed as
`response.structured`; with `prism-ts` that is `Prism.structured().withSchema()`
and the response's `structured`.

**The thread keeps the text, with the parsed object beside it.** The assistant
message is the raw document, and `structured` rides along in the row's
`additional_content`. A later turn replays the conversation as messages and reads
the text, so a thread that contains a structured answer reads like any other.

**A document that misses the schema is refused, not repaired.**

```ts
import { HarnessError } from '@particle-academy/prism-harness';

try {
  const plan = (await runtime.sendStructured(session, brief, schema)).structured;
} catch (error) {
  if (error instanceof HarnessError) {
    error.code; // structured_schema_violation, or structured_unreadable
    error.problems; // every way it missed, not the first
    error.document; // what the model actually said
  }
}
```

Nothing is coerced, nothing is trimmed to the fields that fit, and the result is
never an empty document. An empty plan settles a batch as `done`, which reads
exactly like a considered answer of "nothing to propose" — the failure this
refusal exists to prevent. The exchange is still recorded, and the run is marked
failed: a thread that omits the answer it did not like cannot explain the retry
sitting next to it. The run row and the `run.failed` event name the CODE, not the
message — the message quotes the values that missed, and an event carrying those
would ship model output to every listener, which is the same reason tool
arguments are names-only here.

The check reads the schema's own JSON Schema, so a hand-written schema is held to
the same terms. `schemaProblems()` is exported if you want it directly. It checks
declared types, required keys, enum members, array items, and — where a schema
closes itself — keys nobody declared. It does not read `$ref`, `allOf`, `oneOf`
or the numeric and string facets; what it cannot read, it passes, rather than
reporting a constraint it did not actually check. The same rules as the PHP
reference, message for message, so a document refused in one language is refused
in the other for the same stated reason.

## Failed model steps

A client response with `finishReason: 'error'` or `'unknown'` ends the run with
`HarnessError.code === 'model_step_failed'`. Its `finishReason` identifies which
of those two finishes occurred; the error message contains no model output.
The step, cost, and assistant response are recorded before the error is raised.
Tools requested by that response are refused, with no pending approval authority,
so approving or resuming later cannot execute them. A new turn can still be sent.

A reply that gives two of its calls the same id ends the run with
`duplicate_tool_call_id`. None of its calls runs, and nothing of the reply is
stored.

A reply with a call that has no name ends the run with `tool_not_available`. None
of its calls runs, and nothing of the reply is stored.

A request to the model that fails counts as unknown cost, also when it failed on
your side before anything was sent. Only a request the provider refused before it
generated anything costs nothing: status 400, 401, 403 or 404 together with the
error type `invalid_request_error`, `authentication_error`, `permission_error` or
`not_found_error`. Under a cost cap a run with an unknown cost stops before its next
request.

## Limits and cancelling

`RunBudget` caps the steps, the cost and the time of a run and of every subagent it
starts. Spending is counted in the run's `RunLedger`, so a cap covers what is counted
in that one ledger. A run with a new ledger, for example one that acts on an approval
later, starts at no cost and no time.

The limits you declare for a subagent hold for the run its parent starts.

A subagent runs with the provider and model its parent session has set with
`usingProvider()` and `usingModel()`. When the parent session has none, a subagent
outside a named agent is given `unknown` for both, also when your `config` names
defaults. Set both on the session so its subagents get them. When a session's
short-lived state is lost, its next run uses the configured default provider and model.

A run that is cancelled or out of time starts no approved call. The approval stays
stored, and a later run can still start the call. If a call is still waiting then, a new
message given to that run is not stored: send it again. A call that has started is
not stopped. The other calls of the same reply that need no approval do not run either:
the model reads that the run was stopped before they were started.

When a subagent fails, the calling model does not read the error's message. Your
application finds it on the `run.failed` event, and the subagent's own run record, if
its run had begun, holds it.

When an error ends a turn after tool calls were started, the error's property
`startedToolCalls` names them in one sentence, and the `run.failed` event has the same
field: `(error as { startedToolCalls?: string }).startedToolCalls`. The error's message
does not change, and the property is not enumerable, so a JSON copy leaves it out.

## Approvals

A mode names the tools a person must approve:

```ts
new ModeRegistry({
  modes: {
    guarded: { system_prompt: '...', tools: ['read', 'delete'], requires_approval: ['delete'] },
  },
});
```

A step that calls one stops with `finishReason: 'awaiting_approval'`. The calls
that need nobody have already run. Record a decision for every pending approval,
then resume with an empty prompt:

```ts
import { recordApproval } from '@particle-academy/prism-harness';

const response = await runtime.send(session, 'Clean up the failed run');

if (response.finishReason === 'awaiting_approval') {
  for (const pending of response.pendingApprovals) {
    await recordApproval(session, pending.id, true); // or false, 'not on production'
  }

  await runtime.send(session, '');
}
```

On resume the harness runs the approved calls that have no stored result and no
stored start. Denied calls return their reason, and then the model continues. The
model is not asked to make the calls again. A
pending call with no decision is refused with "No approval response provided".
For a call of a step your application recorded, to a tool the current mode asks
nobody about, the model reads "Tool call was interrupted, it may have run" instead.
A later run does not start a call when it finds a result stored for it. Who may
approve is your application's decision: authorize before calling `recordApproval()`. `recordDecisions(session,
[{ approvalId, approved, reason }])` records several decisions as one row.
When a list of decisions holds an approval id that was never asked, `recordDecisions()` and
`streamDecision()` throw `approval_not_pending` and store none of its approvals. Its denials
that are in time are stored. A denial whose id differs from that of a question only by spaces or
invisible characters at its ends, or by the last digits that a number of 2^53 or more loses when it is
stored as one, counts as the denial of that question. A denial whose id holds only
spaces or invisible characters does not count as such an id: it is stored, and it stops the waiting calls of the newest step.
A denial is final. Once a denial is recorded for an approval, the call is not
started, and a later approval for it records nothing. A denial recorded after an
approval revokes it, as long as the call has not started. A denial that comes
later, or where a stored result without a call id can be the call's, is refused
with `approval_not_pending` and not recorded. So is a first
approval for a call that already has a result. Only `true`
approves: any other value counts as a denial, `null` too. In a stored list of
answers a missing `approved` is a denial as well. A stored row that has only one of
`approved` and `approval_id` on the row itself is your application's own data and no answer.
There are two exceptions: a row of the type `tool_approval_response` is always an answer, and in
a row of a type the harness does not know, `approved` alone is enough.
A repeated decision
records nothing, and a `decision_recorded` step reports the decision that
stands. When the thread already holds several decisions for an approval, any denial among them
decides it. These functions look for such decisions in the list of a stored result row, or in a
`tool_approval_response` row, under the approval id. A denial stored in another place, or under the
id of the call, stops the call too, but the functions do not know of it: they record a later
approval and report it as standing. Where such a row also counts as the call's result, they refuse a
first approval with `approval_not_pending`.

An answer that cannot be read could be a denial, so no call of its step that
needs approval and has not started runs. Such an answer is a stored row of a type the harness does not
know that holds answers, or one answer other than `true`; a stored list of questions or
answers that is not a list; an entry of such a list that is not an object, or one whose approval
id is not text or a number; a denial whose approval id is missing, empty or made of characters that show
nothing; and an entry of the stored thread that is not an object. Such a thread entry is kept, is never sent to the model, and
`thread().messages()` returns it as a message of the type `harness_unreadable`
at position 0.

A stored denial that names no question of the conversation, or a question about no call of its
step, stops the waiting calls of the step it was stored after. So does a stored question that names no
call of its step. One about a call of an earlier step does so only until it is answered; an answer stored after a later user or assistant message comes too late for that. A denial under one of the ids of a call of that step stops this call only. One under an id that was already answered before that step stops nothing.
Store an answer under the approval id exactly as the question gave it.

A call that the model's reply shows is not, or may not be, one for your application to
run does not run, also when its tool needs no approval, and nobody is
asked to approve it. The model reads that the call did not run and that it can call
the tool again. A reply that switched models partway and was not streamed shows its
calls only with prism 0.13.2 or later.

When `recordDecisions()` or `streamDecision()` refuses one decision of a list,
no approval of that list is recorded. Its other denials are recorded, and the
error names what was not. Send the remaining approvals again. A list with a
malformed entry throws a `TypeError` and records nothing.

Record an approval with one of these functions. One that stands in the thread without them, written
with `thread().record()`, counts too where the harness stored the step with its question and it stands
in the list of a `tool_result` row or on a `tool_approval_response` row itself: its call runs. Where your
application or 0.11.2 or older recorded the step, such an approval runs nothing: the call may have
run already, and the model reads "Tool call was interrupted, it may have run". You can still deny
it. The model then reads that sentence, followed by your reason if you gave one. If your application
records a result for the call, the model reads that result instead. After such an approval in one of
these steps, another approval of the same question, also one given with these functions, raises no
error as long as the conversation has not gone on, but it changes nothing and does not run the call
either.

Store each question with the step that holds its call. When your application adds a question in a row
of its own to a step that harness 0.11.3 or later stored, no approval runs the call, and these
functions refuse the approval with `approval_not_pending`. The model reads "Tool call was interrupted,
it may have run", followed by your reason if you deny it before the conversation goes on.

Whoever can write an assistant message with tool calls and approval requests
decides what a later approval runs. Never build such a message from client input
or from an imported transcript.

`threadView()` can show an approval behind a question it was not given for, in chats an earlier
version left. To find out which questions are open, do not read them from the view: keep the
`pendingApprovals` of the response that stopped for them, or the approval request steps of the stream.

A paused step is replaced when a later step with tool calls is recorded after
it, or when your application records a user or assistant message on the thread
with `thread().record()`, whatever run id it passes. None of its calls
runs. A message recorded after a call has started does not stop that call. To
stop a call for certain, record a denial under its own approval id: either the call does not start
after that, or it throws an error: `approval_not_pending` when it comes too late. After any other
error, record the denial again. A call that has no result is answered with "Tool call was not
run because
a later step replaced it" when the harness's own records show that it never
started, and with the denial when a person had denied it. Otherwise, for example in a step your application recorded, the model
reads "Tool call was interrupted, it may have run", and no result is stored. A
decision for a replaced step is
refused with `approval_not_pending` and not recorded. When a later step or message
replaces a step that waits for an approval, no event says so. A tool result counts as
the answer only to a call of the step it was recorded after. The model can still be sent it with an
earlier call of the same id and tool. If calls of two steps have the same id and tool and your application
records the result of the earlier call only after the later step, that result counts for the later
call when it is recorded before the next step with tool calls: the later call does not run, even
when it was approved, and the model can read the result as that call's own. If the later call has
already run, the model can read that result instead of the call's own. No error says so when the
approval was already stored. Behind one more step with tool calls, the result counts for neither
call and is sent with one of the two only when its arguments fit that call alone. When only the id is
the same and the tools differ, the later call does not run either. If the result is sent to the model,
it goes with the earlier call when it has that call's tool name, and with the later call when it has
none, or the later call's, and is recorded before the next step with tool calls. Record each result
directly after its step, or give every call its own id.

When two or more calls of one step have no id, need nobody's approval and have the same
arguments, and your application records results for some of them while the step runs, nothing
tells which call a result is for: a call your application has already done can still run, and a
call that ran can be reported as one that may have run. The same can happen when the arguments
of a result fit none of the calls; the result then stands in place of the first call's own.
Give every call its own id. With prism 0.13.2 or later every call has one.

A result your application records
for a call stands, also while a run is going, and no other outcome is recorded
beside it. An approved call that has not started then does not run. There are two exceptions.
A call that a person denied before it started shows the denial to the model: a result your
application records for it afterwards is kept in the thread but not sent. This does not hold for a
call with more than one question, or in a step that uses a call id twice: there the model reads the
result. Nor does it hold for a result recorded after a later step that has a call with the same id
and tool: before the next step with tool calls it counts for that later call, and behind one more
step it counts for neither call. And once a later step with tool calls stands behind the
outcome the harness itself stored for a call that ran, that outcome stays: a result your application
records after that is kept but not sent. For a call that needs no approval, the harness looks for
such a result just before the call, once another call of the step has its outcome. A result recorded
before that keeps the call from running; one recorded in the moment between the look and the start
does not. A result your application records for a call that is not in the conversation stays stored,
but it is not sent to the model, and no error or event says so. Give the result the id of the call
it is for. The second id of the call (`result_id`) counts too. A result under an id that is no call's
does not count, and an approved call then still
runs. A `tool_result` row whose result has no call id can be for any call of its step, so where all
calls of the step have an id, none of its calls that needs approval and has not started runs.

When an approved call does not run, no event names the approval. Usually the reason is
stored as the call's result in the thread, and `streamSteps()` and `streamDecision()` show
the call as refused in that turn; with `send()`, build the runtime with `stepEvents: true`
to get those steps as `run.stepped` events. There is no such step when a later step or
message had replaced the call's step before the run came to answer it: then only the stored result
says so. When your application recorded a result for the call, that result stands, and nothing else
says that the call did not run. For steps your application recorded, and for approvals stored by
0.11.2 or older, the reason may not be stored at all.

A mode that is switched during a run counts for the calls that have not started: a
tool the new mode does not have does not run, and a call that now needs a person's
approval does not run without it. This holds in both directions. If the new mode asks nobody
about a tool, the next call of it in the running run starts without asking a person, also when
a person refused an earlier call like it. A call that was already asked about still needs its
answer. The harness looks right before each call, so a
switch in the moment between that look and the start of the tool does not stop the
call.

When your application changes a mode under the same name while a run goes on, the change
counts from the next run. A tool that now needs approval still runs without it until then.
To have it count for the calls that have not started, switch the session to a mode with
another name that has the change, or cancel the run. Switching back to the first name
during the same run brings back the rules the run began with.

A named agent keeps its own copy of its modes, made when the agent is first used. A later
change to the configuration or to the application's other modes does not reach it. A tool
that now needs approval keeps running without it there. Change such a mode with
`modes.forAgent(name).replace()`; that change counts from the next run.

## Run steps for a UI

`streamSteps()` takes the same arguments as `send()` and yields run steps as the
run happens: thinking, text, tool calls and results, approval requests, errors
and step boundaries, each tagged for a client to render. The generator's return
value is the run's `AgentResponse`.

```ts
const steps = runtime.streamSteps(session, 'Refactor the billing job', undefined, RunContext.metadata(turnId, userId));

for await (const step of steps) {
  JSON.stringify(step); // contractVersion "g282.1", runId, parentRunId, rootRunId, turnId, seq, at, type, ...
}
```

- `seq` counts from 1 per run with no gaps; render in that order.
- A tool call carries `startedAt`. Its result carries `ok`, `result` or
  `error { code, message }`, `refused`, `durationMs` and `durationExact`.
  - `refused` is true for an expected refusal: a denied approval, a tool no
    longer offered, tool authorization, or a gate. A tool that threw is
    `ok: false, refused: false`.
  - `durationExact` is false when the step made several tool calls or the tool
    ran while resuming an approval. The duration is then an upper bound.
- An `error` step's message is a fixed generic text.
- `RunContext.metadata(turnId, actor)` sets `turnId` and `actor` without
  changing how the run executes.
- The stream holds the session lock for the whole turn. If another holder has
  it, the stream fails with `session_locked` after `lock_wait` seconds without
  calling the model. `streamDecision()` records the denials of its list before
  it waits, so they count even then.
- Once started, a run finishes even if you stop reading.

`send()` is unchanged. To also receive every step as a `run.stepped` event,
build the runtime with `stepEvents: true`. It is off by default because steps
carry tool arguments, results and model text, and anything that records or
forwards every event would otherwise capture them.

### Streaming an approval

`streamDecision(session, decisions, context)` checks the decisions when called,
then, once the stream starts, records them in the thread as `recordApproval()`
does, its denials at once and its approvals under the session lock, and resumes
the run. The first step for
each decision is `decision_recorded` (`approvalId`, `verdict`, `reason`,
`actor`); a denial that counts for several questions gives one for each, under the id of the
question. The run's steps follow, continuing its `seq`. Decisions are saved
before any tool runs. The resumed run emits
`run.resumed`, not a second `run.started`. `actor` comes from your `RunContext`,
never from the model.

```ts
for await (const step of runtime.streamDecision(session, [{ approvalId, approved: true }], RunContext.metadata(turnId, userId))) {
  render(step);
}
```

## Agent task lists

An agent given a goal has to keep working across many requests. It needs a list
of what remains, and that list has to survive the request, the worker, a crash
and a deploy.

```ts
const tasks = session.tasks();

await tasks.addMany(['read the issue', 'write the patch', 'run the gates']);

const task = await tasks.claim('worker-1');   // ONE atomic call

if (task !== null) {
  // …do the work…
  await tasks.release(task, 'worker-1', 'done');
}

await tasks.pending();   // a COUNT, which is what a loop needs to stop
```

There is **no task model, no schema and no migration**. Two contracts and
adapters: `AgentTaskSource` is where tasks come from — `claim`, `release`,
`pending`, `find` — and `AgentTask` is one unit of work. `find()` is on the
contract because `release()` takes a task while every external caller holds
only an id: a tool call carries `{"id": "t-1"}` and an HTTP route has
`/tasks/t-1`.

`StoreTaskSource` is the default, backed by the durable slot; a consumer with an
existing table wraps their own record with `asAgentTask()` or mixes
`withAgentTask()` into their class. Both satisfy one contract.

Four states — `todo`, `claimed`, `done`, `failed` — and the transitions are
pinned across all three languages:

| | |
|---|---|
| `claim()` is one call | Read-then-mark is two operations with a window between them, and two workers arriving in that window get the same task. |
| A claim carries an owner AND an expiry | Five minutes by default. An expired claim returns the task to **`todo`**, never to `failed`: a worker dying is not the task failing, and conflating them burns a retry that never ran. |
| `claimed` is written before the work begins | So "started and died" is distinguishable from "never started". |
| `done` and `failed` are terminal | Re-releasing one is an error, not a silent no-op. |
| A worker may extend its own lease | Only while it still holds it, and bounded by the RUN. `RunLedger.exhaustion()` refuses outright — cancelled, out of steps, out of money or out of time — and `remainingSeconds()` bounds what is granted. There is no second timeout to set, or to forget to set. The new expiry is `now + granted` even when that shortens the lease: the grant is what the run can still afford. |
| A lease must be whole positive seconds | Zero or less is refused rather than clamped, and a fraction is refused rather than truncated — both are a value quietly becoming a different value, and `claimed_until` is an integer timestamp so a fractional lease could never have been honoured anyway. The check is `Number.isInteger`, which also refuses `NaN`, the infinities, and the string a JSON config would have delivered past the type annotation. |
| `release()` names the worker | Not in the spec's sketch, and added because without it a completion tool can close any task in the list — including one another worker is midway through. A release by anyone but the holder is refused, and the refusal does not say who the holder is. |

**A volatile store is refused**, the same way the durable slot is. A
half-finished task list that vanishes on a deploy is indistinguishable from a
finished one.

**An empty worker id or task id is refused, and nothing is trimmed first.**
`trim`, `strip` and `String.prototype.trim` each strip a different set of
codepoints, so trimming would have three ports disagreeing about whether the
same id is blank. A single space is a legal id. That is the `prism-human-plus`
lesson applied before it costs anything.

**An agent cannot mark its own task complete.** `release()` is the
application's call, made from evidence. A consumer who wants the agent to close
its own tasks builds `agentCompletionTool()` and authorizes it through the
existing `ToolAuthorizer` — which must be enabled, because an authorizer that is
off allows every call and would grant the authority while reading as a control.
If the model can declare its own work done, "run until the goal is met" becomes
"run until it decides it is met", and a run that has stalled ends by declaring
victory.

That tool **requires an explicit `outcome`** of `done` or `failed`. Anything
else — `"complete"`, `null`, or a missing argument — is refused rather than
guessed at, because `outcome` is the one value the model supplies and it decides
a terminal state. Guessing would let a malformed call produce the more
privileged result.

It also **checks the holder itself** rather than trusting the source to. It is
typed to the `AgentTaskSource` contract, and an interface cannot make an
implementation check anything — `release(task, worker, outcome)` reads like
"find it and set the state", which is what a third party will write. A task
whose holder cannot be established at all is refused too: `AgentTask` is three
methods, so a conforming source may expose no holder, and reading that silence
as permission is the same mistake as inferring `done` from a missing outcome.

`complete_task`: pass `onSourceError` to receive the error your task source threw.
The model reads a fixed text instead, and without the callback the error is not kept
anywhere.

Stopping is the existing `RunBudget` — cost, turns and wall-clock. Dependency
ordering is not here: drive [`fancy-flow`](https://github.com/Particle-Academy/fancy-flow)
for that. A task list that grows a scheduler has rebuilt a workflow engine
badly.

## Drivers

- **`MemorySessionStore`** — volatile, and says so. Right for the ephemeral slot
  in a test or a single-process tool. Its lock is real but process-local.
- **`FileSessionStore`** — durable. Payload writes remain atomic. Cross-process
  local locks follow [decision 0022](https://github.com/Particle-Academy/prism-parity/blob/main/docs/decisions/0022-local-file-lock-ownership.md):
  a complete nonce-bound owner directory is published atomically; TTL expiry
  never proves that a live holder died. A lock is taken over only when its owner
  is explicitly released or proven dead: its PID is gone in the same system
  start and PID namespace, or the machine's own records show that the owner
  belonged to an earlier start of this machine. On Linux its PID must then be
  gone as well. Those records are the Windows
  System event log and the systemd journal (`journalctl --list-boots`). Local
  filesystems on one host only; SMB/NFS are unsupported.

  The records are read only when a lock names another start. That first lookup
  usually takes a second or two and is given up after 10 seconds, so one save can
  take that much longer than the wait it asked for. Other saves in the same
  process keep to their own wait meanwhile. A lookup that fails leaves the lock
  held and is repeated after a minute at the earliest.

  A restart is recognized only on the machine itself. A lock from before a
  restart stays held on macOS, in every container and WSL2 distribution, in a
  systemd service with `ProtectKernelTunables=yes`, and for a Linux user who
  cannot read the system journal. On any Linux machine it also stays held while
  another process uses the owner's old PID, which is most likely for services
  started at boot. This check protects a live owner in a container that shares the
  host's PID namespace but has a `boot_id` of its own, as LXC can set up.

  Not supported, because a live owner can then be taken for one from an earlier
  start: sharing the folder between a machine and a copy of it made while it ran or
  was hibernated (a clone, a snapshot or a restored backup).

  Recovery after a real restart was tested on one Linux system, a Debian 12
  virtual machine. Not tested: a real Windows restart, hibernation, Fast Startup,
  LXC and macOS.

  A `session_locked` error from this store says what is known of the owner in
  `lockOwner`, which is undefined when no owner was established:

  - `running`: a process with the owner's PID runs on this machine. Usually it is
    the owner; retry later. After a crash it can be an unrelated process that got
    the same PID.
  - `unproven`: the owner may be alive where this process cannot see it, or its
    record is unreadable.

  If either does not go away, stop every process that uses the store's folder, on
  every machine and in every container, then move the one `.json.lock` directory
  out of the folder. The data files beside it are not part of the lock.

  State readers close their handles before decoding the document. On Windows,
  replacement of a state file can fail while another process holds it open,
  even with delete sharing. Permission failures retry for up to 750 ms. If the
  reader stays open or access is permanently denied, the original native error
  is raised and the temporary file is removed; the previous state stays intact.
  Other errors and POSIX replacement do not retry. Callbacks are never replayed.

  On Windows, the first file-lock operation makes one fixed, read-only metadata
  query using the system Windows PowerShell and CIM module, with a fifteen-second
  timeout. Established identities and detected container conditions are cached
  for the process lifetime. Transient query failures are cached for sixty seconds,
  then permit a new sample. With unknown identity a worker can acquire a free
  lock and release its own owner record, but unknown owners and unknown probers
  never authorize PID probes or recovery. A crashed unknown owner's lock stays
  held for explicit operator inspection. `FileSessionStore.identityStatus()` is
  an in-memory snapshot and performs no query or filesystem work. No runtime
  compilation or extra dependency is used.

  Windows CIM and macOS boot-identity queries run asynchronously. Locks await a
  shared pending sample; successful identity stays cached, and a transient
  failure waits sixty seconds before another async sample. Hosts can optionally
  call `await warmLockIdentity()` at startup. The exported
  `fileLockIdentityStatus()` and the store's `identityStatus()` only observe the
  current cache and never start a query. Unknown identity still cannot authorize
  recovery, and the ownership/nonce/death checks are unchanged.

  **BREAKING CHANGE: Stop all old workers before upgrading the file-lock
  protocol.** Inspect and archive stale legacy timestamp lockfiles explicitly.
  The library refuses them with `session_locked` and
  `legacy_lock_requires_maintenance`, naming the canonical path and action
  `stop_old_workers_then_inspect_and_archive`. On Windows, Node can replace a
  legacy file created between preflight and rename; leaving old workers running
  can break exclusion. No rolling upgrade is supported. The hard stop is a
  correctness requirement in both ports.

  A blocked Windows reader can delay release. The callback may already have
  completed when release raises an error; the library does not replay it.
  Pending cleanup is retried at the owning process's next file-lock operation.
  The `file_lock_release_pending` warning includes only the key digest and nonce.
  Read `store.pendingReleases()` for this directory's pending digest/nonce entries;
  the snapshot's length is the count. Querying does not retry or write anything.

  **Threads are append-only logs** (`<digest>.jsonl` beside the payload file):
  one line per message, one write and an `fsync` per `record()`, so recording
  costs the size of the new messages however long the thread already is.
  Before 0.7.0, every message re-read and rewrote the whole conversation. A
  thread stored that way is read as before and moved into the log the first
  time it grows. A line cut off by a crash is dropped, and the next append
  starts after the last complete line. A damaged line anywhere else is refused
  with `unmappable_content` rather than silently skipped.

  If you wrap `FileSessionStore`, pass on its log methods too. Without them the record
  that a call has started can be lost in a power cut, and the call can run again after the
  restart.

  Reading decodes one completed line at a time, avoiding the whole-file
  JavaScript string limit. `readLog()` still returns the complete array, so
  memory for the decoded messages and the largest single record is required.
  `logLength()` counts newline boundaries without parsing message JSON; record
  validation happens when history is read. Its disposable `<digest>.jsonl.index.json`
  sidecar contains only a count and file metadata, never message content. The
  count is reused only while size, modification/change times and file identity
  match; invalid or missing indexes are rebuilt by streaming the log. The
  checksum detects damaged cache metadata; it is not an authentication boundary.
  Removing a sidecar is safe and does not remove history. Log writes retain
  their existing per-append `fsync`; the advisory sidecar adds no durability claim.

  The thread log is **not yet shared with the PHP and Python ports**: a Python
  worker pointed at the same directory does not read it.

Implement `SessionStore` for anything else. Declare your own `durability()`:
only you know whether your Redis is persistent or a disposable cache, and that
declaration is an assertion about your infrastructure, not a preference. Your store must
return every entry unchanged, in the order it was stored.

In `lock()`, `ttlSeconds` is only for a holder that has died: the lock must not end while the
callback runs, however long that takes.

`withLock()` has to hold across every process that shares the store: inside it the
harness checks that an approved call is still open and records its start. If its lock
holds in one process only, two processes can both start the same approved call. Give each
key its own lock: the harness takes a second lock inside the first.

Two processes that work on one session at the same moment can still get in each
other's way: of two runs, only the record of the later one is kept, and what one of
them reads can be out of date when it writes. A change of the mode, the model, the
provider or a capability is kept. Do other such work inside `session.lock()`.
Do not start a turn inside it: streamed turns and turns that answer an approval take that
lock themselves.
