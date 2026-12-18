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
PrismHarness's agents map separately supplies ttlSeconds, defaultScope and
defaultTaskList. Typed ParticipantRef values require a ParticipantAdapters actor
resolver; a child keeps the already-bound actor. Existing plain participants
continue to work.

## Resolved, never held

A server handles a request and moves on, so a session cannot be an object kept
in memory the way a single-process agent's is. Every call rebuilds one from a
store, which is what makes a fresh worker see the same mode, model and
conversation as the request that set them.

## The two halves

State is split into named slots, because the halves have genuinely different
requirements:

| Slot | Holds | Losing it means |
|---|---|---|
| `ephemeral` | active mode, selected model, run bookkeeping | falls back to a default |
| `durable` | threads, stored capabilities, agent task lists | work is gone |

**A store that reports itself volatile is REFUSED for the durable slot**, at the
moment a session is opened. That is the guard the package exists for: a cache is
disposable by definition, and the durable slot holds approvals a human has not
answered yet. Accepting it and finding out later is exactly the failure this
package was written to avoid.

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

`::sub::` in a session scope is reserved for subagent children: the runner
builds a child's scope as `<parent scope>::sub::<name>`. A session the host
opens with a scope that contains it is treated as a child, so with no saved
ceiling it fails closed (no model step; a new message is refused). Do not use
`::sub::` in scopes of your own.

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

## Provider and model per mode, subagent and agent

`request.provider` and `request.model` are resolved field by field. For a run:

1. the session override (`usingProvider()` / `usingModel()`);
2. the mode's `provider` / `model`;
3. the agent's `provider` / `model` (`agents.<id>` on `AgentRuntime`);
4. the runtime `config`, then `'unknown'`.

A subagent's child run resolves:

1. the parent session's override, only when the declaration sets
   `inherit_session_model: true`;
2. the subagent declaration's `provider` / `model`;
3. the child's own mode;
4. the parent's mode, only when the child runs in the parent's agent;
5. the child agent's default, then the runtime `config`.

A subagent can run as another named agent with `agent`, but only when the parent
mode lists that agent in `agents`. Any other agent, and any id that is padded or
not lowercase, is refused with `mode_malformed` when the mode is resolved. Ids
are never trimmed or case-folded.

```ts
new ModeRegistry({ agents: {
  planner: { owner: 'app', modes: { plan: {
    model: 'big-model',
    agents: ['researcher'],
    subagents: { research: { mode: 'research', agent: 'researcher' } },
  } } },
  researcher: { owner: 'app', modes: { research: {} } },
} });
new AgentRuntime({ /* ... */ agents: {
  planner: { provider: 'anthropic', model: 'planner-model' },
  researcher: { provider: 'my-vllm', model: 'small-model', spend_ceiling: 0.25 },
} });
```

`spend_ceiling` is the most an agent may spend, in USD, within one run tree. It is
checked against the tree's own ledger before each model call, so it never opens a
second account. An agent at its ceiling is refused with
`agent_spend_ceiling_exceeded`. If its provider reported no cost, it is refused
with `budget_unpriced`, because the ceiling cannot be measured. A refused
subagent returns to the parent as an `exhausted` result, and the parent keeps
running.

The ceiling covers one run tree; there is no per-day window. A run that pauses
for an approval and is resumed (`send(session, '')` or `streamDecision()`) is
the same run: the agent's spend so far is stored with the approval request and
counts against the ceiling after the resume, as the step count does. A subagent's
child run resumed that way, outside the runner, also keeps the provider and model
it was bound to, and continues the run tree it was started in rather than getting
a fresh root budget. So does every other turn on the child session the runner did
not start: a new message sent to it instead of an answer, and a turn handed a run
context the host built, which is narrowed to what the tree (and the plan budget
below) has left and can never widen it. The first time a root run starts a child, the tree's step and
cost allowance is kept in the durable store, and the root run settles what the
whole tree spent when it ends. The resumed child holds what the tree has left
before it calls a provider and settles what it spent when it ends. Once the
tree is spent (steps or cost), a decision on the child's approval is still
accepted: acting on it makes no provider call, so the resume runs the approved
call and finishes with `budget_exhausted` without calling a provider. A new
message to the child is refused with `run_not_permitted`, recording nothing.
A hold whose run never settled is charged in full once the run lock's
TTL has passed. When the child was started by a turn that spent from a shared
plan budget, the resumed child spends from that plan budget too.

How many model steps any run may take is decided once, when it begins, and
never re-derived (G-387): the least of its own ceiling less the steps it has
used, what a host context offers, and what its run tree and shared plan budget
grant it. Its own ceiling is:

- for a child the runner starts, the runner's grant: its declared `max_steps`
  within what its parent has left. It is saved with the child and is the
  delegation's budget for its whole life: every later turn on that child the
  runner did not start (a resume, a new message, a turn under a host context)
  spends from what is left of it, claimed in one locked write against a
  durable count, so two turns at once cannot both spend it. A runner start
  begins a new delegation and a new count;
- for a root run under a host-supplied context, that context's budget (the
  mode's `max_steps` does not apply);
- otherwise, the mode's `max_steps`.

`max_steps_ceiling` caps it under every context. The steps used are written on
the row a run parks on (`harness_steps_used`, its subagent children's steps
included) and its resume continues from them. A child session with no usable
saved ceiling or count, or a parked row whose count is missing or not a
non-negative whole number, fails closed: the approved calls run, and no model
step is taken. A session is a child when its address is one the runner builds
(`::sub::` in its scope), or it has saved run tree references, a saved
binding, or a parked row that names a run tree. A turn is charged what it
took when it ends, even after the lock TTL. A budget that is not a whole,
non-negative number is refused (`RunBudget` throws `TypeError`) or, from a
host-built object, leaves no step. A cost or time limit (`maxCostUsd`,
`maxSeconds`, and `max_cost_usd` / `max_seconds` in config) must be a finite,
non-negative number or null: `NaN`, `Infinity` and negatives are refused the
same way, and a runner start counts a limit that is not a finite number as
spent.

A host-supplied `RunContext` belongs to ONE session's turn. Its ledger is the
account every run under it spends from: share one context across sessions and
every child is charged the steps the others took on it. Build a context per
turn.

A decision its resume could not act on is refused before it is written: a
child whose binding is missing, a run nested too deep, a supplied run context
that was cancelled, or is out of time (a batch of denials only is accepted
there: recording a denial runs nothing). A resume under a cancelled context,
or one whose time is spent, acts on no recorded decision; they stay recorded
for a later resume. A spent step or cost budget never
refuses one: the resume runs the approved call and takes no model step. An
approved subagent call on a run with no step left is acted on, and its result
is the runner's refusal (the child did not run).

A runner start (`SubagentRunner.run()`, and the subagent tool that calls it)
is decided by one gate, before it writes anything. In this order it refuses:
a task that is not text or is blank (only the codepoints listed in the
CHANGELOG, the same set in every port), a child nested too deep, a cancelled
run, a run out of time, out of steps, or out of cost (the child agent's
`spend_ceiling` included, and a cost cap that cannot be metered), a child a
turn is still running on, a child waiting on an answer a person could still
give, and a run tree or plan budget with nothing left for it. The cancel,
time, steps and cost of the context the tool was wired with count too. A
refused start writes nothing: not the child's binding, ceiling, count or
mode, not a run, not a tree hold. Only once the gate says start does it hold
its run tree's budget, save the child's records in one write, and begin the
run; once begun, a later stop only stops its model steps (its task is still
recorded). Its run is narrowed from the steps its context had when the
gate read them, so a step spent on a shared context after that read is
counted against the child. Saving the child's records re-checks, under the
child's lock, both a turn still running on it and an approval a person could
answer that parked since the read; either refuses the start with nothing
written. The child's mode is saved in that same write. Everything that write saves
is PROVISIONAL until the start's task row (the child's user row recorded
under the start's run id) is in the child's thread: until then every reader
treats it as absent, so a turn on the child the runner did not start, a
decision on its approvals and its step count all fail closed (no binding:
`child_binding_missing`), and the child's run state and run history still
name the run it had before. Confirmation is read from the task row, never
from another write, so a start that fails before its task row leaves nothing
answerable that was not, even when the store fails again while it cleans up.
It does clean up, as housekeeping: it puts the child's records and mode back
as they were, provided nobody else has written them since, and releases its
holds; a count hold it could not release expires after `lock_ttl`. A runner
start acts on no recorded decision: its task row ends every call the child
was still waiting on, recorded as not run, and such a call never reads as
approved in the child's plan. The harness recognises such a call only by a
mark it writes itself on that result row (`harness_ended_by_start`, the same
shape in every language), naming the approvals it ended; never by
the result's words or by a tool call id, so a tool whose output happens to
read "Not run", or a provider that reuses call ids, cannot make an approved
call that ran read as ended, nor end a later approval. Any result row of
the request's own turn that carries that mark ends the approvals it names,
so an earlier result sharing the call's id (an ungated call in the same
step, or a call whose arguments could not be used) never hides it. A
decision recorded on a step whose calls repeat a tool call id is recorded
as a denial ("another call in this step has the same id"): none of that
step's gated calls runs, so the thread never says one was approved, and a
call's result is matched to it by its position in the step, never by its
id. A paused step that a later step replaces (any later assistant row with tool
calls, or an assistant or user row recorded outside its run, a new message
included) gives each call still waiting ONE result, "Tool call was not run because a
later step replaced it", and nothing from it runs: to act on recorded decisions, resume
with an empty prompt before sending a new message. A new message denies even an
approved call that has not run yet, and does so even if its own turn then fails;
its denial and its message are one write. Before a resume runs an approved
call, it records a `started` row for that call (`harness_started`), so a call
that is running is never denied: a new message, a host `thread().record()` of
any row, or a tool writing to its own session while the call runs is accepted
at once (no lock, no wait), and the call keeps its one real result. Every
result row the harness writes names the step it answers
(`harness_answers_step: {position}`), and pairs to that step wherever it lands.
A started call whose result never lands (the process died, the write failed)
reads "Tool call was interrupted, it may have run": it is never run again, and
running it again takes a new call and a new approval. The calls a step runs
at once (those that need nobody) get their `started` rows too, before they
run, so one whose result could not be stored reads interrupted as well, never
"not run". The replay a provider is sent gives any call of an earlier step
that has no stored result that interrupted result, so every request answers
every call. If a newer step on the session (a tool's own `send()`, another
run, a host) parks for a person while a run is going, that run takes no
further model step: it fails with `parked_elsewhere` (a `HarnessError` code)
after recording what it ran, and never replaces a step that was just
reported as awaiting approval; a step's own run also re-reads what is
pending once its calls ran, so it never reports an approval that is no
longer pending. A call that needs nobody runs only while its step is still
open: one a row written in the meantime replaced keeps its one "replaced"
outcome and never runs; if its `started` row cannot be stored, nothing of the
batch runs and each call reads "not run". The replay answers every call of
every step directly after that step: its results (wherever they were stored,
for example after a message sent while the call ran) come first, and any
user, assistant or system row written in between follows them, so every
request a provider is sent answers every call in that step's own result
run; each call is answered once, and each result is sent with its call's
ids (a stored result that answers no call of its step is not sent). A
resume answers a paused step's calls that need nobody and still have no
outcome (a host's own step) as interrupted, and that answer is the call's one
outcome: the first stored result stands. If your application runs such a call
itself, record its result before any resume; one recorded afterwards is not
sent to the model. A step with no stored tool list
the runtime wrote is offered the tools of the calls its approval requests
were issued for, approved or not; a call still runs only on its own
approval. A call whose start a denial refused reads "Not run: this call was
denied before it started." The harness's marks (started,
answers-step, ended, superseded, replaced, the repeated-id mark and a
request's binding) and the run state a paused run carries (its model
binding, tool list, run tree, plan ledger and agent spend) are read only on
rows the runtime itself wrote; on any other row, whatever
run id it carries, they are read as absent. A run id is never a trust
signal. A decision counts only while its call has no outcome: a denial
recorded after an approval, before the call starts, revokes it (and the
resume re-checks that the approval still stands just before it starts the
call); a decision recorded once the call has started or ran, by any channel,
changes nothing, in the thread, the plan or the replay; nothing overrides a
denial. An approval whose call already has an outcome is not pending, and a
decision on it is refused `approval_not_pending`. An assistant row is a tool-call step only when its
`tool_calls` is a list holding at least one object (its calls are those
objects), and an approval belongs only to the step that first asked for it.
Every stored approval request is bound to the call it was asked for
(`harness_call: {tool_name, args_digest}`, the sha256 of the call's canonical
arguments): a call runs only when its request's binding matches it, and is
otherwise denied. A request stored before bindings existed binds to its own
step's call. A decision applies only to the step whose approvals were requested, taken
by one selector everywhere (the last assistant row, unless a user row follows
it); and that step's results are read from every result row after it, up to
the next assistant row, so no other row can hide one. A result counts
only for the calls of the step whose rows it sits in, matched by exact
arguments, then id and tool name, then id: one stored after a later step
answers that later step's call (or nothing), never an earlier step's, so a
result whose stored arguments happen to equal an earlier same-id call's
cannot make an approved call run again. Stored arguments are compared as
what they encode: a string holding a JSON object is that object, and an empty
string is no arguments (`{}`), so a call stored as `""` and its copy stored as
`{}` are one call; an empty string is sent as `{}`. A start that completed is never undone by its own cleanup: a store
read that fails after its task row only ends its own view. A decision a person recorded that a resume
could still act on refuses the start, as an approval waiting on a person
does, so a re-delegation never ends a call a person decided. While its
records are provisional the child keeps the run tree and plan budget it was
last confirmed with, so no later start or turn detaches it from them. A tool
provider may read the child's session state while a start resolves its
tools; the resolution view refuses writes only. Inside the start's own run
those reads see what the start committed (its mode, binding, run tree, depth,
ceiling and run), so a provider that offers tools by mode is never shown the
child's previous mode; every other reader, and any decision or turn, keeps
the provisional rule until the task row. Whether an approval on the child could be answered is decided by
the known reasons only (no binding, too deep); a store read that fails
there fails the start rather than counting the approval unanswerable.
Any failure while it starts or runs the child comes back as a framed
`failed` result naming the error's class (and the code of a harness error,
when the code is one this package defines), never its message. Everything the parent's model reads of a child is chosen by the
harness: a fixed reason for each refusal, a fixed reason for each stop (a
host's cancel reason is never repeated to a model, nor to the provider on a
later turn; `AgentResponse.stoppedBecause` still carries it for the host), and
a fixed reason for a child agent's spend ceiling or an unmetered cost. Every other `send()` starts a new run tree with the full
ceiling, and so does each `plan.advance()` called without a context. To hold
the steps of a plan to one ceiling, pass the same `RunContext` to every
`advance(context)`; that context's budget then bounds the whole plan, its step
limit included.

A subagent tool built with `SubagentRunner.tool(subagent, parent, context, parentRunId)`
and called by a turn on `parent` runs its child in THAT turn's run tree: the
child spends from the turn's ledger, so from the turn's budget and, for a plan
step, from the plan's shared budget. The `context` it was built with can then
only narrow the turn's limits, by what it has left; it never widens them and
its own ledger is not charged. Called outside a turn, `context` is the run tree,
as before.

Every run event of a named agent carries `harnessAgent`. Legacy events do not.

## What your model client receives

`request.messages` is the thread, oldest first, in the shape the PHP reference
stores Prism's messages:

| `type` | Carries |
|---|---|
| `user` | `content`, and `additional_content` when the turn has attachments |
| `assistant` | `content`, `tool_calls` (`id`, `name`, `arguments`, `result_id`, `reasoning_id`, `reasoning_summary`), `additional_content`, `tool_approval_requests` |
| `tool_result` | `tool_results` (`tool_call_id`, `tool_name`, `args`, `result`, `tool_call_result_id`, `artifacts`), `tool_approval_responses` |

A call's `arguments` is normally an object. When the arguments could not be
used (they do not decode to a map of named values), the call carries
`arguments_malformed: true` and `arguments` is the text `"]"`, the record the
PHP reference keeps: the text the model sent is never stored, and `"]"` can
never decode, so the call can never run. **Never send `"]"` as a call's
arguments.** prism-ts refuses a flagged call that no result answers, with
`malformed_tool_call_arguments`; one that is answered (the harness always
answers it, with an error result) it sends with empty arguments beside that
result. A client of your own should do the same, or refuse. An empty arguments
string is not malformed: it is sent as `{}`.

A step's provider items (`output_items`, `content_blocks` and `tool_calls` in
`additional_content`) are stored sealed the same way. Every argument field of
an item that belongs to a refused call holds `"]"`, matched by the call's
identity (its id or its result id), whatever the item's type, so two items
with one label never share a fate. A usable call's string arguments are stored
as the PHP reference writes them with `json_encode`: `\/` for a slash,
non-ASCII as lowercase `\uXXXX`, whole floats without `.0`. An integer up to
the 64-bit range keeps every digit when it arrives as text; a number the
JavaScript side already holds as a value is exact only up to 2^53.

**`additional_content` beyond `output_items`, `content_blocks` and `tool_calls`
is persisted exactly as supplied. Do not put raw provider responses there;
they can carry the unvalidated text of refused tool calls.**

Consecutive tool result rows reach the client as one, so each call's result is
sent to the provider once. Return a call's provider ids as `resultId`,
`reasoningId` and `reasoningSummary`, and provider state for the turn as
`additionalContent`: they are recorded and come back in `messages`.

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

A structured turn that stops before any document, because it parked on an
approval or a budget stopped it, returns the same shape with `structured:
null`, its `finishReason` (`awaiting_approval`, `budget_exhausted`) and its
`pendingApprovals`. Answer them and resume with `sendStructured(session, '',
schema)` for the document. A parked structured turn is `null` even when the model
wrote a document beside its tool calls (some providers keep text on a
tool-call step): only a document checked against the schema is ever returned.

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

The same holds for every failed run: the run row (`session.run().failure`) and
the `run.failed` event carry a fixed description with the error's class name
and, for a `HarnessError`, its code (`The run failed (HarnessError
session_locked).`), never the exception's message. This package has no
content-capture setting, so that is always the case; the exception itself is
still thrown to the caller of `send()`.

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

## Provider fallback

A mode may list the providers that answer when its own one is unavailable.
The list is explicit and ordered, and nothing outside it is ever tried.

```ts
const modes = new ModeRegistry({ modes: { chat: {
  provider: 'anthropic', model: 'claude-a',
  fallback: [{ provider: 'openai', model: 'gpt-b' }, { provider: 'mistral', model: 'm-c', account: 'eu' }],
} } });

const runtime = new AgentRuntime({ client, modes, tools, config: {
  pricing: { anthropic: { 'claude-a': price }, openai: { 'gpt-b': price }, mistral: { 'm-c': price } },
  step_retries: 2,          // a step makes at most 1 + step_retries calls
  fallback_backoff_ms: 0,   // the wait before each next attempt, at most 5000
} });
```

- **Bindings.** `provider`, `model` and the optional `account` must each match
  `/^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$/` exactly: no trimming, no case
  folding. A list has at most 8 entries. A malformed list is refused when the
  mode resolves, not at the first failure. `account` only names the rate-limit
  window a binding draws on; it is never sent to your client and never picks
  credentials. Your client receives the binding as `request.provider` /
  `request.model` and resolves that provider's own key.
- **Your client only describes tools.** The harness runs every tool itself,
  after your client returns, so an attempt dispatches nothing and a tool's own
  failure is never a fallback trigger. A client must never run a tool itself.
- **Only availability falls back.** A 429 (`rate_limited`), 529 (`overloaded`),
  any other 5xx (`server_error`) and a connection failure move to the next
  binding. A 4xx, a refusal (`code: 'response_refused'`), any `HarnessError`, a
  step deadline and a timeout never do; they fail the step as before.
- **Your client reports availability** by throwing `ProviderUnavailable(kind,
  { status, retryAfter, rateLimits })`, or any error carrying a numeric
  `status` or `statusCode` (and optionally `retryAfter` in seconds and
  `rateLimits`), anywhere in its `cause` chain (up to 8 deep). An error that
  carries `costUsd` is charged to the run's ledger.
- **Priced at start.** Every binding in the chain needs finite, non-negative
  input and output prices in `pricing`; otherwise the run is refused
  `budget_unpriced` before any call.
- **One ledger.** Every attempt counts as a step against the run's budget, and
  a budget-exhausted retry rethrows the original failure.
- **Sticky.** Once a binding answers, the run stays on it.
- **Own content stays with its provider.** `providerOptions` go only to the
  mode's own provider. A step another binding answered (its
  `harness_answered_by` mark names another binding) reaches whoever answers
  next without that binding's reasoning or provider state, with or without a
  chain. Its calls keep their ids and result ids, which pair each call with
  its result. A step whose replay carries provider file ids is
  skipped on a different provider (`run.fallback_skipped`, `non_portable_content`).
- **Events.** `run.fell_back` (`from`, `to`, `reason`, `primaryMayStillBill`,
  `cacheLost: true`) for each hop, and `run.fallback_skipped` for a binding
  passed over (`limit_exhausted`: its rate-limit window is still closed;
  `non_portable_content`). The assistant
  step records which binding answered in `additional_content.harness_answered_by`
  when a chain exists.
- `RunContext.withFallback(bindings)` narrows a run's chain to a subset of the
  mode's list; it can never add a binding.
- **Limit windows** are kept per `account` and per provider base URL: pass
  `providerBaseUrl: (provider) => url` to `AgentRuntime` when your client
  sends one provider name to more than one endpoint. A window read empty with
  no reset time holds for 60 seconds, then reads unknown again.

## Blank end_turn: an answer with nothing in it

A provider can end a step cleanly with nothing in it, most often straight after tool
results. That means no text a person can see, no tool call, sometimes only a thinking
block. The run used to complete as `stop` with an empty answer. Now that step is
**blank**, and the run handles it in three ways:

- **It asks again, a bounded number of times.** The harness sends a continuation and
  takes a new step through every normal gate: steps, time, cost and cancel. A cancel
  is read first and always wins: no continuation is sent, and the run ends as a
  cancelled run does (`finishReason` `budget_exhausted`, `stoppedBecause`
  `cancelled`), not as `empty`. A continuation is written only while the run has
  steps, time and money left; with any of them spent, none is written and the run
  ends `empty`. The continuation is `continuation_text` (default
  `Please continue.`), a constant from config, never built from the turn. It is
  written only while the blank turn is still the thread's last row: when anything
  else was recorded in between, nothing is written and the model is not asked again.
  A step parked there stops the run with `parked_elsewhere` (it is never denied); any
  other row ends the run `empty`. So a blank answer is asked again at most
  `blank_continuations` times, whatever else writes to the thread.
- **It ends `empty` when the continuations do not recover it.**
  - `response.empty` is true, `response.outcome` is `empty`, `response.stopReason` is
    `end_turn` and `response.isError` is false.
  - The finish reason never reads as a clean stop: `response.finishReason`,
    `run.finished`'s `finishReason` and the run row read `empty`.
  - **Read `empty` or `outcome`.** A host that reads neither shows the person an empty
    answer.
- **It keeps the record honest.** The blank turn is kept in the thread, flagged
  `harness_blank: true`. The continuation is stored as a user row with
  `harness_origin: 'harness'` and `harness_reason: 'blank_end_turn'`, written by the
  runtime, so it is never mistaken for the person's words. Only the runtime's own write
  can set these keys: on a row recorded through `thread().record()` they read as absent.
- **It sends the blank turn as `(no reply)`.** In what your client receives, a blank
  turn the runtime recorded is one assistant message with the content `(no reply)`
  (`BlankTurns.PLACEHOLDER`) and nothing else: no tool calls, no additional content,
  no thinking. So the continuation never follows tool results directly. The same
  holds when the conversation is replayed later, including the blank last turn of an
  empty run, so live and replayed requests carry the same messages. The thread keeps
  the turn as it was (empty, flagged); the placeholder is never stored. The row marks
  are never sent to the client, and a row another writer recorded is sent as its own
  content whatever keys it carries.

```ts
const modes = new ModeRegistry({
  modes: {
    chat: {
      blank_continuations: 1,               // 0 (off) to 3; default 1
      continuation_text: 'Please continue.',
    },
  },
});

await session.usingBlankContinuations(0);  // a run may LOWER it; asking for more is refused
```

A `blank_continuations` that is not a whole number from 0 to 3 (a string, a boolean, a
fraction) and a `continuation_text` with nothing visible in it are refused with
`mode_malformed` when the mode resolves, before any request. A session that asks for
more than its mode allows is refused before its run begins.

A step is blank when all of these hold:

- it ended cleanly (finish reason `stop`, Anthropic `end_turn`);
- it called no tool, client or provider-side (`provider_tool_calls` /
  `provider_tool_results` empty);
- the document, if one was asked for, is absent;
- its text holds only these codepoints: U+0009 to U+000D, U+0020, U+00A0, U+200B to
  U+200D, U+2060 and U+FEFF (`BlankTurns.INVISIBLE`).

That set is the same one the PHP and Python harnesses use, never a language's own
`trim()`. A length stop, a refusal and a pause are never blank, and neither is a string
holding a lone surrogate.

Every response and `run.finished` also carry the following. `run.continued` (`reason`,
`attempt`, `max`, and no text) fires before each continuation.

| field | values |
|---|---|
| `outcome` | `completed`, `empty`, `awaiting_approval`, `awaiting_tool`, `cancelled`, `max_steps`, `max_tokens`, `refusal`, `failed` |
| `stopReason` | `end_turn`, `max_tokens`, `max_turn_requests`, `refusal`, `cancelled`; null when there is none |
| `providerStopReason` | the provider's own stop reason; always null here, because `LlmResponse` carries no raw response |
| `blankContinuations` | continuations the run took |

A cancelled run (`budget_exhausted` with stop code `cancelled`) reads `cancelled` /
`cancelled`. A run stopped by its step, time or cost budget reads `max_steps` /
`max_turn_requests`; a run parked on approval reads `awaiting_approval` / `end_turn`.

With `stepEvents` on, the `run.stepped` event for a blank step's `step_finish` has
`blank: true`. Every other step has `false`. The flag is on the event, not in the
step, so the step wire contract is unchanged.

A blank **structured** step is continued the same way. One that stays blank ends
`empty` with `structured: null`; its text is not checked against the schema.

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
that need nobody have already run. A parked turn lists only the approvals still
pending when it returns. When a row replaced its step meanwhile, it is not
awaiting approval: `finishReason` and `stoppedBecause` are `replaced`, or
`parked_elsewhere` when another step still waits (an approval of it is
undecided, or decided and not yet acted on). When its step is still paused but
every approval was decided before it returned, it stays `awaiting_approval`
with no pending approvals and `decidedAwaitingResume: true`: send an empty
prompt to act on the decisions, and do not wait for approvals to appear (a
stream shows none).

`parked_elsewhere` reaches you in one of two ways, and a caller should handle
both:

- **Returned**: the turn's own step stopped waiting (a row replaced it) while
  another step still waits. `send()` resolves with `finishReason` and
  `stoppedBecause` both `parked_elsewhere` and no pending approvals.
- **Raised**: the run found a newer step waiting for a person before taking
  its next model step. `send()` rejects with a `HarnessError` whose `code` is
  `parked_elsewhere`, after recording what it ran.

Either way, the step that waits is answered by its own approvals and a resume.

A resumed run also gates every tool the resumed step's approvals asked about,
for the whole run. When that step was not written by the runtime itself (a
host's step, or one an older version wrote), each of those tools needs a
person's approval for every call in the run, whatever the mode or the host
`ToolPolicy` says: a tool a person denied is never called again without a new
approval.

A paused call whose tool the mode lists but nothing supplies to the session
(or your authorizer does not offer) when its step is parked is answered "Tool
call was not run because its tool is not offered" when the run resumes,
whatever was decided. That is its one outcome: registering a tool under that
name later never runs it. The step records which of its calls were not
offered, by call id and approval id, so the outcome follows the call and not
its position in the step. A new message instead of the resume is accepted and
replaces the step. A tool the mode lists that nothing supplies is simply not
offered, on any turn; a tool you add by name that the mode does not list is
still refused with `tool_not_available`.

**Register the runtime with the harness.** A step that asks for approval needs
the runtime to record which of its tools are offered, and it can only do that
for a session it serves:

```ts
const harness = new PrismHarness({ drivers, stores, runtime });
```

A step that asks for approval, written through a session whose harness has no
runtime and which no runtime has served, is refused with
`offer_probe_required`, and nothing is written. A session the runtime has
already run a turn on is served by it too.

A step you record yourself that asks a call again under an earlier call's id,
tool and arguments is a copy, whether the earlier call is still open or was
answered: it is no call, its approval requests are not pending, and it is never
sent, so a provider never sees one call id twice. A reused id under another
tool or with other arguments is a new call.

Record a decision for every pending approval, then resume with an empty prompt:

```ts
import { recordApproval } from '@particle-academy/prism-harness';

const response = await runtime.send(session, 'Clean up the failed run');

if (response.finishReason === 'awaiting_approval') {
  // Empty when response.decidedAwaitingResume: everything is already decided.
  for (const pending of response.pendingApprovals) {
    await recordApproval(session, pending.id, true); // or false, 'not on production'
  }

  await runtime.send(session, '');
}
```

On resume the approved calls run once and denied calls return their reason, and
then the model continues. The model is not asked to make the calls again. A
pending call with no decision is refused with "No approval response provided".
A call that has a result never runs again. Who may approve is your application's
decision: authorize before calling `recordApproval()`. `recordDecisions(session,
[{ approvalId, approved, reason }])` records several decisions as one row.

Recording a decision takes the session lock, which is not re-entrant: do not
call these from inside your own `session.lock(...)` callback. `recordApproval()`
and `recordDecisions()` wait up to 30 s for the lock; `runtime.decide(session,
approvalId, approved, reason?)` records the same decision using the session's
agent `lock_ttl` / `lock_wait`. A tool that records a decision on its OWN
session while its turn holds that session's lock waits the agent's configured
`lock_wait`, not 30 s. A caller that cannot get the lock gets
`session_locked`, and nothing is recorded; the error's text names no session,
thread key or participant.

### The run lease

Every turn holds a run lease on its session for the agent's `lock_ttl`
(seconds). The run that lost its lease stores nothing more: its next write
fails with a `HarnessError` coded `session_lock_lost` ("session_lock_lost: the
harness run no longer owns the session lock."), and it records no failure of
its own and announces no end. A call it had started reads "Tool call was
interrupted, it may have run".

#### How long a run holds its session

- The lease lasts `lock_ttl` seconds from its last renewal, on the runtime's
  `clock`.
- It is renewed before every model step, before every tool call, and before
  an approved call starts. A renewal extends the run's lease only while that
  lease is still the run's own and has not expired. A lease that lapsed is
  never brought back, whether or not another worker took the session since.
- A subagent's lease is nested under the lease of the run that started it,
  and so on up to the root: the child holds its session only while its own
  lease AND every lease above it are held (each with its token, unexpired on
  the runtime's `clock`). Every write the child makes as its own (its rows,
  its run state, its tasks, its plan, the budget it gives back) is made while
  each lease above it is locked and checked, root first, the lock every take
  and retake of that lease is made under, so none of them can change hands
  between the check and the write. A child whose parent's lease is retaken
  writes nothing more and asks the provider nothing more.
- A run renews bottom-up: its own lease first, then the run that started it,
  then that run's parent, up to the root. A parent waiting on a child of many
  short steps therefore keeps its session. If any of those leases has lapsed
  or been taken, the child stops before its next step with
  `session_lock_lost`, and nothing above that point is renewed.
- That nesting is exactly as strong as the lock store's `withLock`: an
  exclusive lock across every worker that shares the session (see
  `lockScope()`; the memory store's lock covers one process, the file store's
  one host).
- A single model call or tool call longer than `lock_ttl` is refused: the run
  writes nothing after it, even when no other worker took the session. Set
  `lock_ttl` above your longest single call, and use held or long tools for
  work that takes longer.

A resume (an empty prompt, or `streamDecision()`) while another run on the
session still holds its lease, the same parked run resumed by another worker
included, is refused with a `HarnessError` coded `run_live` ("This run may not
resume (run_live): another run on its session is still live."), and nothing is
written: `streamDecision()` records no decision first. This is the TypeScript
port's name for the refusal of a concurrent resume. Resume again once
that run has ended. A new message during a live run is not refused. Writes you
make yourself through `thread().record()` are never refused. The lease is
timed by the runtime's `clock` option (whole Unix seconds; the system clock by
default). Renewing the lease writes only the lease record, and the run's own
state writes start from what is stored at that moment, so a model, mode or
capability another worker sets during a run is kept, and a run that no longer
holds its lease does not end the run another worker began.

Every durable write a run makes on its own behalf is made only while it still
holds its lease: its thread rows, its run state, its entry in the session's
run history, the records of a subagent it starts (and their confirmation or
undo), the model's `complete_task` tool, its plan records (the plan, the
live-plans index, and what the plan tools, the turn's plan context and its
end-of-turn bookkeeping write), and the budget it gives back when it
ends (a run tree's or a delegation's settle, a plan step's settle, the release
of a start's holds). A plan tool whose write is refused returns that refusal as
its result, and the run's next write is refused. A child start that fails and cannot be undone because the
parent's lease no longer holds fails with `session_lock_lost`, and the start's
own failure is its `cause`. A subagent's records are written by the run that started
it, so they are fenced by that run's lease. A write of budget a run takes
(a hold, a plan or run-tree budget debit) is not fenced: a run that has lost
its lease can still be charged for a step it started, never credited. A refused write writes nothing; a refused
budget release is not reported as a failure. Writes you make yourself (your own
`thread().record()`, `tasks().release()`, `usingModel()`) are never fenced.

The session lock and the run lease do different jobs. The session lock is a
short mutex: it lasts `lock_ttl` from when it is taken, is never extended, and
only keeps two writers out of the same step at once. The run lease is what
authorises a run's writes. A resumed turn and a decision write are both
checked against it, so a run whose session lock lapsed during its turn, and
whose session another worker then took, has its next write refused with
`session_lock_lost`.

Each of these writes first checks that the run's lease has not expired, then
writes in ONE step with the lease's token. The built-in stores do the second
part atomically: `SessionStore` has two optional methods,

```ts
putIfLease?(key: string, payload: JsonObject, leaseKey: string, token: string, ttlSeconds?: number | null): Promise<boolean>;
appendLogIfLease?(key: string, entries: readonly JsonObject[], leaseKey: string, token: string): Promise<boolean>; // on an append-log store
```

Each reads `leaseKey` in the same store, and writes only when it holds an
object whose `token` is `token`, returning true; otherwise it writes nothing
and returns false (it never throws for a lost lease). The check and the write
must not be separable: hold `<leaseKey>-lock` (your `withLock`) across both, as
`MemorySessionStore` and `FileSessionStore` do, or use a transaction. The
harness keeps the lease token where each store can read it: the lease record
in the store it locks in, and a copy at `<sessionKey>:lease-mirror` in any
other store.

A delete a run makes as its own (a start it undoes) needs no new method: the
harness takes `<leaseKey>-lock`, checks the token and deletes under it.

A store of your own without these methods still works. The harness then checks
the lease just before an ordinary `put` or `appendLog`, which leaves a window:
another worker that takes the session while that one store call is in flight
can have the write land anyway. It says so once per store, through
`console.warn`. Implement `putIfLease` (and `appendLogIfLease` on an append-log
store) to close it.

A decision is written only while its writer still holds the session lock. A
writer whose lock lapsed while another took the lock and decided writes
nothing, and fails with `session_lock_lost`. The harness keeps a token for that
at `<sessionKey>:write-fence` in the thread's store, and writes the decision
with `putIfLease` / `appendLogIfLease` where the store has them.

A decision must answer an approval the session is waiting on. `recordApproval()`,
`recordDecisions()` and `streamDecision()` reject with a `HarnessError` coded
`approval_not_pending` for an approval id the run never issued, or one already
answered, and refuse the whole batch when any one decision is like that. Nothing
is written and nothing is sent, so a made-up id cannot cancel a real one, and a
decision with nothing pending starts no model turn.

## Tools that outlast their turn

A tool whose work takes minutes (a report writer, a build, a human outside the
chat) returns `pendingTool()` instead of a result:

```ts
import { RunContext, pendingTool } from '@particle-academy/prism-harness';

tools.register({
  name: 'write_report',
  handle: (args) => pendingTool({
    start: (capability) => queue.push({ args, capability }), // hand the job its capability
    deadlineSeconds: 900,   // 1..86400, default 3600
    handle: 'job-42',       // optional, shown to hosts; /^[A-Za-z0-9._:/@+-]{1,128}$/
  }),
});

// later, from the job:
// Name the caller you authenticated: the call is attributed to it.
await session.completeTool(capability, reportText, RunContext.metadata(null, workerId)); // 'ok' | 'unknown' | 'expired' | 'already_done'
```

- The step's other calls run as usual. The model takes no further step: the run
  is `awaiting_tool`, `send()` returns `finishReason: 'awaiting_tool'` with
  `awaitingTool` (`toolCallId`, `toolName`, `deadlineAt`, `handle`), and
  `run.awaiting_tool` is emitted (never `run.finished`). Its `outcome` is
  `awaiting_tool` and its `stopReason` `end_turn`, even when the step also
  asked a person for approval: never `completed`, `empty` or `max_steps`. A stream yields the fixed pending text for the
  call.
- **The capability is the only authority.** It is `phc_` plus 64 hex, handed to
  `start` once; only its sha256 is stored and it is compared in constant time.
  It never appears in an event, a step, a thread row, a stored value or a
  response. A malformed, forged, guessed or other session's capability is
  `unknown`, alike. A second completion while a sibling call is still pending is
  `already_done`; once every call is settled the record is gone, and the
  capability is `unknown`.
- **Once every call is settled** the results are written in the step's order and
  the turn resumes as an empty-prompt turn, with that path's usual events,
  under the context the held run had: the same tool offer (narrowed and
  authorized again), the same step, cost and time caps with what it had
  already spent counted against them, the same turn id and fallback
  narrowing. A run whose context cannot be stored whole (a structured turn, a
  subagent child, a run under a model binding, a run tree or a plan's shared
  budget) is settled and not resumed: send the empty prompt yourself. Nor is a
  run that is no longer awaiting its tool. A resume that fails is reported by
  class name only and swallowed; the completion stands.
- **A resume left for you.** The resume takes the session lock with the
  agent's `lock_ttl` / `lock_wait`. When it cannot (another request holds the
  session longer than `lock_wait`) or fails before its turn begins, the run
  stays `awaiting_tool` and `run.resume_left_for_host` (`runId`, `turnId`,
  `reason`) is emitted. Nothing resumes it on its own: continue it with an
  empty-prompt send. That turn runs under the context you give it, not the
  held run's stored offer, caps or settling actor, so pass the context you
  want it to have.
- **The resumed turn runs alone.** It is checked again in the same locks as
  the run lease it takes: the run must still be the session's, awaiting its
  tools and not cancelled, with no pending call, and its own step, and every
  row after it, written by the harness for that run (a row you record, under
  any run id, counts as the session moving on), with no approval open.
  Otherwise nothing is written, and when the run still waits,
  `run.resume_left_for_host` is emitted. The resumed turn holds the session
  lock and its run lease until it ends. Meanwhile `send()` and
  `sendStructured()` on the session are refused with `run_live`, writing
  nothing, and `streamSteps()` (like every call that takes the session lock)
  waits up to `lock_wait` and is then refused `session_locked`. Send again once
  the turn has ended.
- **Who completed it is yours to say.** `completeTool(capability, output,
  context)` and `expirePendingTools(context)` take an optional `RunContext`,
  and the call is attributed to its `actor`: authenticate the caller and pass
  `RunContext.metadata(null, workerId)`. With no actor the completion is the
  host's, recorded as `host` (`HOST_ACTOR`). Only a metadata context names
  one: handing back a run's own context names nobody, and so does naming
  `host`. A completion after the deadline completed nothing (its output is
  dropped), so the expired call is the host's. Calls a cancel settled, or a
  request found expired, are the host's too. It is never the actor of the
  turn that went pending, and never anything the output, the job or the
  stored record says: the harness stamps it on the call when it settles.
  When the step is recorded, `run.pending_tool_settled` (`toolCallId`,
  `toolName`, `status` `done` / `expired` / `cancelled`, `completedBy`) is
  emitted once per held call, and a turn that resumes on its own runs as the
  actor that settled the last call (nobody, when the completing call also
  found another call expired).
- **Cancel.** `session.cancel(runId)`, the same durable cancel as any run's,
  on a run waiting on its tools settles every pending call with `Tool call was
  interrupted, it may have run` (each had started), records the step, returns
  held tasks and ends the run `cancelled`; it never resumes, and a later
  completion reads `already_done` until the session's next request. Events:
  `run.cancel_requested` (`state` `awaiting_tool`) first, the calls'
  `run.pending_tool_settled` next, `run.cancelled` last. When another request
  holds the session lock, the cancel is still `ok` and durable: the next
  completion, expiry or request settles the calls as cancelled first, so
  their events follow `run.cancelled`. A run cancelled while its step still
  ran (`state` `running`) ends `cancelled` once it holds its calls: they
  settle as cancelled at once and the turn throws `run_cancelled` with
  `run.cancelled`, never `run.awaiting_tool`. A pending tool whose run is
  already cancelled never starts: it reads `Not run: the run was cancelled.`
  A waiting run cancelled through its RUN TREE (a cancel of another run in
  it) ends `cancelled` when its tool completes, expires or the next request
  settles it, with its calls' `run.pending_tool_settled` first and
  `run.cancelled` last. Each waiting run announces `run.cancelled` exactly
  once, whichever settles it and however they race: the end and the claim
  to announce it are one section under the cancel lock, the claim kept in
  `<sessionKey>:cancel-announced` (newest 20). An end refused while another
  holder keeps the cancel lock throws `session_locked` with the calls
  settled and announced; the next completion, expiry or request ends it.
- **A run that had already ended** (failed or completed) while its step was
  held: `cancel(runId)` cancels its HELD TOOLS, not the run. Its status stays
  what it was (it is what billing and UX read), `session.run()` reads
  `held_cancelled: true` (kept in its own durable key, `<sessionKey>:held-cancel`,
  never written onto the run row), and the events are `run.cancel_requested`
  (`ended_holding`), the settled calls, then `run.held_tools_cancelled` (with
  the `toolCallIds` the cancel settled), never `run.cancelled`. The cancel is
  decided under the session lock: a completion or a new turn that came first
  wins, and the cancel returns `not-running` with nothing written. While
  another request holds the session lock, it throws `session_locked` having
  written nothing; call it again. A second cancel returns `not-running`.
- **Deadlines.** A completion past its deadline settles the call as expired
  (`Error: the tool did not complete before its deadline.`), and so does
  `session.expirePendingTools()` for every overdue call. Run it on a schedule.
- **While a call is pending** a new message, a decision, a stream or
  `thread().clear()` is refused `awaiting_tool` before anything is written. Once every deadline has passed, a
  new message settles them as expired and proceeds.
- **Refused, never started:** a deadline outside 1..86400 seconds or not an
  integer, a malformed handle, and a pending tool outside a harness model step.
  Each call reads a fixed `Not run: ...` result. A `start` that throws may
  already have dispatched its job, so its call reads `Tool call was
  interrupted, it may have run` (the error's text is never echoed).
- `completeTool` and `expirePendingTools` take the session lock without
  waiting; one that meets the run's own step holding it gets `session_locked`
  and is sent again.
- **Tasks.** A task the run's own turn claimed is `held` while its call is
  pending, until the latest of its calls' deadlines (a claim anyone else made
  is left alone): `claim` skips it, lease expiry ignores it, and `release` and
  `extendLease` are refused. A hold past its deadline reads as the claim it was,
  with a lease from the hold's end.
- `session.pendingTools()` lists the calls (`toolCallId`, `toolName`, `status`,
  `deadlineAt`, `handle`): never a hash, never a capability.

## Reaping runs whose worker died

A worker killed mid-run (a SIGKILL at a job timeout, an out-of-memory kill, a lost host) leaves
its run reading `running`. The run reaper ends such runs. It is off until you name this
deployment:

```ts
const harness = new PrismHarness({ /* stores, runtime */ runs: { installationId: 'billing-prod' } });

// On one host, on a schedule:
await harness.runReaper({ events }).sweep();             // or sweep({ dryRun: true })

// On EVERY worker host, as its own scheduled process (never inside a worker):
await harness.beatWorkers();
```

Each run records its owner when it begins: the installation id, host, pid, the process's start
identity, a lease id, and when its lease ends (the agent's `lock_ttl`, default 300 s). Each
renewal of the run's lease moves that end forward too, in the same step and only while the
lease is still the run's own and unexpired, so a run that keeps renewing is live to the reaper
however long it runs; a renewal never shortens it and never writes a run record that is not
that run's, running. The reaper ends a run only when **all** of these hold: it is still `running` and **this
installation's**; it is **not parked** on a person's decision (a parked run here reads
`running`, and is never reaped); its lease ended more than `skewMargin` (30 s) ago on the
reaper's clock; there is a **positive death signal** (on the reaper's own host, the recorded
`{pid, process start}` pair is gone, so a reused pid never counts, and a pid merely hidden by a
`/proc` mounted with `hidepid` is never read as gone; on another host, that host's
heartbeat lapsed or your `WorkerRegistry` says the worker is gone); and the session lock can be
taken without waiting. Anything else whose lease ended is **suspect**: `run.suspect` is
emitted, and the run is never ended.

A reaped run reads status `failed`, failure `reaped`, and `run.reaped` is emitted instead of
`run.failed`. A run whose cancel was already requested ends `cancelled` with `run.cancelled`.
A worker that wakes after its run was reaped cannot overwrite that end: its run throws
`HarnessError` `session_lock_lost`. Approvals and spend are never changed by the reaper. It
settles records only: nothing here signals or kills a process. The clock, `RunProbe` and
`WorkerRegistry` are all injectable.

The reaper finds runs through an index of running runs, kept in the same durable store as the
session's own state: a named agent's session is indexed like any other, and a session on a
harness with stores of its own is reaped by a `RunReaper` built over those same stores. The
index holds at most 5000 runs (`RUN_INDEX_MAX`). Past that, the oldest entries are dropped, and
a dropped run is never reaped. That is never silent: the next sweep emits
`run.index_overflowed` once, with `dropped` (how many runs were dropped since the last
announcement), `max` (the cap) and `sessionKey` (the index's own record key).

A run whose index write fails still runs, but is never reaped. It is logged with `console.warn`
under the key `prism-harness.run_index_write_failed` (`RUN_INDEX_WRITE_FAILED_LOG`), with
`session_key`, `run_id` and `error` (the error's name, never its message): alert on that key.

## Cancelling a run

A run executing in one process can be stopped from another: a web request
stopping a run in a queue worker.

```ts
// In the web request, after YOUR authorization check:
const outcome = await session.cancel(runId); // 'ok' | 'not-running' | 'no-turn' | 'unsupported' | 'refused'
```

- **The flag is durable.** `cancel()` writes it to the session's durable store
  (`<sessionKey>:cancel`), so the process running the run reads it at its next
  check. Nothing in memory is shared.
- **Where it is checked.** Before every model step and before every tool call,
  an approved call included. A tool call that is already running is **not
  interrupted**: it finishes, its result is recorded, and the next tool or step
  is refused with `Not run: the run was cancelled.` The run then ends
  `cancelled`, and `send()`, `sendStructured()` and `streamSteps()` reject with
  a `HarnessError` coded `run_cancelled`. A cancel that lands during the run's
  last model call still ends the run `cancelled`; the answer that call produced
  is kept in the thread. A run whose step would park on an approval ends
  `cancelled` instead of parking. A cancelled run reads `status: 'cancelled'`
  with `failure: 'cancelled'`, and an empty-prompt turn that would continue
  it rejects with `run_cancelled` before anything begins: no run, no thread
  row, no event, no provider call. A new prompt starts a new run as usual.
- **Events.** `run.cancel_requested` fires the moment the flag is written, in
  the process that wrote it, once. `run.cancelled` fires when the run stops,
  instead of `run.finished` or `run.failed`. Both carry the run's `runId`,
  `sessionKey`, `parentRunId`, `rootRunId` and `harnessAgent`, and `turnId`
  when the run serves an ACP turn.
- **The first terminal event is final.** `run.finished`, `run.failed` and
  `run.cancelled` each end a run. A listener should treat the first one it
  receives for a `runId` as final and ignore any later one for the same id.
  During a deploy that mixes this release with TS harness ≤0.11.3, an old
  process does not read the cancel flag: its run continues, and can write and
  announce its own end after `cancelled`; `session.run()` keeps reading
  `cancelled` for that run, because the cancel was recorded first. Drain every
  ≤0.11.3 process before relying on cancel. Until every older harness process
  is drained, cancel does not stop runs on those processes: their tools keep
  running to the run's own end.
- **A run parked on an approval** is cancelled at once. Its approvals read
  `await session.approvalStatus(id) === 'cancelled'`, never `pending`, and
  `recordApproval()`, `recordDecisions()`, `runtime.decide()` and
  `streamDecision()` reject with `approval_not_pending` for them. A cancelled
  run never resumes: an empty-prompt turn that would continue it rejects with
  `run_cancelled`. A run whose approvals a person already decided, but that no
  resume has acted on yet (`decide()` records a decision and runs nothing), is
  still parked, and is cancelled the same way: the approved call never runs,
  and its approval reads `cancelled`, because it never ran.
- **The whole tree stops.** Cancelling a run stops the run tree it belongs to:
  its subagents' child runs. A subagent child parked on an approval, in its own
  session, is cancelled with the tree: its approvals read `cancelled` and cannot
  be decided, and no later turn on the child continues that tree. A plan whose
  step turn was cancelled, or whose step is held on an approval of a cancelled
  run, is blocked with `run_cancelled`, and `resume()` continues it with a new
  run.
- **The outcome.** `ok`: the flag is set (a second cancel of a run still running
  is `ok` too, and announces nothing again). `not-running`: one of this
  session's runs (the current one, or one of its last 20) that has already
  ended; nothing changed, and cancelling a finished run twice is `ok` then
  `not-running`. `no-turn`: the session has no run. `unsupported`: the session
  was built without a runtime, or its lock store reports `lockScope()`
  `unsupported`. `refused`: the id is not one of this session's runs, whether
  malformed, padded, upper-cased, made up or another session's. This port's run
  ids are lowercase v4 UUIDs, matched exactly.

**Who may cancel is your decision.** The session is scoped to a participant, so
nobody can cancel another participant's run through it, but whether this user
may stop THIS run is a question only your application can answer. Authorize
before calling, as for `recordApproval()`. Nothing a thread row or a tool result
says can set the flag: only `cancel()` writes it.

## A person's message while the run works

A person who types while a long tool loop runs need not wait for the turn to
end, or cancel it and lose its work. Give the running run their message:

```ts
// In the web request, after YOUR authorization check:
const outcome = await session.inject(runId, 'Also check Paris.'); // or { type: 'user', content: '...' }
```

- **Delivered at the next step boundary.** The message goes into the session's
  durable, ordered inbox (written under a cancel's lock, so another process
  sees it). The run delivers it after the step's tool results and before its
  next provider request, after the tool results, the only place a provider
  accepts new user text there.
- **Recorded as the person's words, first.** The thread gets a `user` row
  before the request that carries it is sent, with
  `injected: { id, origin: 'person', injected_at, after_step }` beside the
  message. It is NEVER a harness-written row: no trust the harness gives its
  own rows reaches it. A worker that dies before the boundary loses nothing;
  the inbox still holds it.
- **Effectively once.** Delivery runs under the cancel lock, and each row
  carries its inbox entry's random id. A worker that dies between recording a
  message and clearing the inbox does not deliver it twice: the next delivery
  finds the row (a user row with a run id, that id AND that text) and only
  clears the entry. A row with other words naming the same id suppresses
  nothing.
- **When the turn ends first.** A message the turn finished before delivering
  is not lost. By default (`injection.on_turn_end` = `next_turn`) the session's
  next turn delivers it at its first request, after that turn's own input. With
  `continue`, the run takes one more step for it, through every budget gate, at
  most once per run. `AgentResponse.injectionsCarried` and the `run.finished`
  event's `injectionsCarried` say how many were left undelivered.
- **Content, never control.** It changes only what the model reads. The run's
  mode, tool offer, approvals, tool policy and budgets stay those it started
  with. "Stop" typed here is text to the model; stopping is `cancel()`. A run
  parked on an approval is `not-running`: the decision API is the only way past
  an approval, never chat.
- **A host API, never a tool.** No tool, subagent or model output can reach it.
- **The outcome.** `queued`. `not-running`: this session's run, but ended,
  cancelled or parked on an approval. `refused`: the id is not one of this
  session's runs (this port's run ids are lowercase v4 UUIDs, matched exactly),
  or the message is not plain text within the cap (attachments, attributes,
  provider options, a lone surrogate, blank, or over `injection.max_bytes`
  UTF-8 bytes, default 16384, hard maximum 65536). Blank means only the
  codepoints U+0009-000D, U+0020, U+00A0, U+200B-200D, U+2060 and U+FEFF: an
  explicit set, never `trim()`. `full`: the inbox already holds
  `injection.max_pending` messages (default 5, hard maximum 20). `unsupported`:
  the session has no runtime, or its lock store reports `lockScope()`
  `unsupported`.
- **Event.** `run.input_injected` (`runId`, `step`) once per message
  delivered, never with its text.
- **Structured turns** do not deliver mid-turn. What a structured turn leaves
  in the inbox, the next `send()` or `streamSteps()` turn delivers.

```ts
const runtime = new AgentRuntime({
  client, modes, tools,
  injection: { max_pending: 5, max_bytes: 16384, on_turn_end: 'next_turn' },
});
```

**Who may inject is your decision**, as for `cancel()`: the principal that may
prompt this session. Authorize before calling.

## Skills that bring tools

Pass a `SkillRegistry` to the runtime and a mode's `skills` are wired as the PHP
reference wires them: each skill's `SKILL.md` is added to the system prompt,
and a `skill_read` tool (`skill`, `path`) reads the files they reference. A
session with no named agent gets `skill_read` whenever its mode names skills; a
named agent's mode must list `skill_read` among its tools. It reads only the
mode's own skills, and goes through the same offer as every other tool: the
mode's ceiling, the caller's narrowing, approval gating, authorisation and the
stored offer of a step being resumed.

```ts
const runtime = new AgentRuntime({ client, modes, tools, skills: new SkillRegistry('/path/to/skills') });
```

A skill can declare tools in its `SKILL.md` front matter:

```markdown
---
name: travel
tools: [booking]
---
```

(or a block list: `tools:` then `  - booking` lines). A declaration is NEVER a
grant.

- The run resolves its whole offer once, at start, through that one pipeline.
  The tools its mode's skills declare are then **held back** from the first
  request.
- A successful `skill_read` of a skill, made by a tool call of this run, brings
  that skill's held-back tools into the next request, and `tools.activated`
  (`skill`, `names`) is emitted. A read that failed, was not approved, named a
  skill outside the mode, or was made outside any run activates nothing.
- **Only names the pipeline produced can be held back, so only those can ever
  be activated.** A skill declaring a tool the run was not authorised for,
  outside the mode or narrowed away by the caller, never brings it in. A
  declared name must be EXACTLY a tool name (letters, digits, `_ . : -`, at
  most 128); a padded or look-alike name is dropped, never normalised.
- An activated gated tool stays gated, and the tool policy applies to it
  unchanged. The offer stored beside a pending approval is the step's,
  activations included, so a resume offers exactly what was offered when it
  asked.
- The mode never changes mid-turn. A changed tool list rebuilds the provider's
  prompt cache.
- `effectiveTools()` reports the whole resolved offer, nothing held back.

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
  calling the model.
- Once started, a run finishes even if you stop reading.

`send()` is unchanged. To also receive every step as a `run.stepped` event,
build the runtime with `stepEvents: true`. It is off by default because steps
carry tool arguments, results and model text, and anything that records or
forwards every event would otherwise capture them.

### Streaming an approval

`streamDecision(session, decisions, context)` checks the decisions when called,
then, once the stream starts and under the session lock, records them in the
thread exactly as `recordApproval()` does and resumes the run. The first step for
each decision is `decision_recorded` (`approvalId`, `verdict`, `reason`,
`actor`); the run's steps follow, continuing its `seq`. Decisions are saved
before any tool runs, so resuming again runs nothing twice: streaming the same
decision again is refused with `approval_not_pending`. The resumed run emits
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
G-36 lesson applied before it costs anything.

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

Stopping is the existing `RunBudget` — cost, turns and wall-clock. Dependency
ordering is not here: drive [`fancy-flow`](https://github.com/Particle-Academy/fancy-flow)
for that. A task list that grows a scheduler has rebuilt a workflow engine
badly.

## Agent plans

A plan is an optional, ordered list of steps that an agent writes for a goal.
A person approves it, and then the host moves it forward one step per turn. A
plan says what to do next and when to stop for a person. It grants nothing:
every tool call a step makes still goes through the mode's tools, approvals,
the tool policy and the run budget. A plan step is a separate thing from a task
in the list above, and a done plan step never closes a task.

### Turning plans on

Plans are off unless both switches are on: the `Plans` config's `enabled`, and
the mode's `plans` flag. Give the harness the same `Plans` its runtime's
sessions use:

```ts
import { AgentRuntime, ModeRegistry, Plans, PrismHarness, RunContext, diagnose } from '@particle-academy/prism-harness';

const modes = new ModeRegistry({ modes: { study: { tools: ['search'], plans: true } } });
const plans = new Plans({ modes, events, config: { enabled: true } });
const runtime = new AgentRuntime({ client, modes, tools, events });
const harness = new PrismHarness({ drivers, stores, runtime, plans });
```

When either switch is off, no plan tool is offered, nothing is added to the
system prompt, no plan step is streamed, and `await session.plan()` rejects
with `PlansDisabled` (code `plan.disabled`). A mode's `plans` must be `true` or
`false`; anything else is refused with `mode_malformed`.

### A person approves every plan

A drafted plan waits for a person before any step runs. The draft is an
ordinary tool approval, answered with `recordApproval()`, `recordDecisions()`
or `streamDecision()`, then resumed with `send(session, '')`. Turning this off
is a host decision made in config (`require_approval: false`). There is no
per-call option, and nothing the model sends can change it. Plan changes and
approval pauses always go to a person.

### The agent's tools

| tool | asks a person | what it does |
|---|---|---|
| `plan_draft(goal, steps)` | yes | Proposes the plan. Each step is the agent's own (`owner: agent`, with an `instruction`) or a question for the person (`owner: human`, `interaction: input`, with a `question`). |
| `plan_complete_step(summary)` | no | Reports the current step done. The next `advance()` settles it. |
| `plan_pause_for_person(kind, question, options?)` | `approve`: yes | Stops before the current step. `approve` is a tool approval; `input` waits for `answerStep()`. |
| `plan_propose_change(reason, base_revision, steps)` | yes | Proposes a new list for the steps that can still be replaced. Every other step is kept by id. |

Each plan tool carries a JSON Schema for its arguments as `parameters`, for
your model client to send to its provider. No tool takes an approval id, and
only `plan_propose_change` takes step ids (to keep steps unchanged). A refusal
is a fixed sentence and a code, such as `[plan.text]`.

The plan tools decide for themselves which calls need a person. A mode's
`requires_approval` (even `'*'`) and the host tool policy never apply to them,
and no tool policy can name one: `ToolPolicy.fromJson()` refuses a plan tool in
any spelling.

### Bounds

A plan has at most 40 steps (`max_steps`, 20 by default). A title is at most
160 characters, an instruction at most 600, and a note at most 200, counted in
Unicode code points. The first update must stay under 8 KB. Text with line
breaks, control, bidi or zero-width characters, guillemets, a lone surrogate,
or the plan frame's markers is refused. A plan over a bound is refused when it
is drafted, and is never truncated.

### Driving a plan

```ts
const plan = await session.plan();

await plan.advance();                   // settle the last step, run one turn on the next
for await (const step of plan.streamAdvance()) render(step); // the same, as run steps
(await plan.current())?.toJSON();       // the whole plan, for a fetch-on-change endpoint

// Host calls: authorize first, and name the person as the actor.
await plan.answerStep(stepId, 'Paris', null, RunContext.metadata(null, 'user:42'));
await plan.resume(RunContext.metadata(null, 'user:42'));
await plan.cancel(RunContext.metadata(null, 'user:42'));
```

`advance()` runs at most one step and returns an `AdvanceOutcome`: `ran`,
`waiting`, `blocked` (with a `reason`), `done` or `not_active`. A step is done
only when the agent called `plan_complete_step` and the turn ended cleanly with
nothing pending. A turn that ends without the tool sends the step back to
`todo`, and it counts as an attempt. Completion is never read from the model's
text. The model's turn is always "Continue the plan. Work on step N."; the
step's instruction reaches it only in the plan block of the system prompt.

When a step's turn asks for a tool approval, the step is held on that
approval. Once a person answers it, call `advance()` again. A refused approval
fails the step. It is never shown as done. An answer to a question step never
releases a held step.

Limits: `max_attempts` per step (3), `max_pauses_per_step` (1),
`max_changes` per plan (5), and `max_advances` per plan (60). Hitting one
blocks the plan. `resume()` adds a retry step where that makes sense. It never
replays a step that paused too often, and it never resumes a plan that ran out
of advances.

Only one `advance()` runs at a time per session. A second one fails at once
with `session_locked` and changes nothing.

### Plan budgets

How a plan's steps are budgeted is the app's choice, set in the plans config's
`budget` or per plan with `plan.useBudget({...})`. The model and per-call
options cannot choose it or widen it.

| mode | what it means |
|---|---|
| `per_step` (default) | Each step's turn gets the per-turn budget, as before. |
| `shared` | The plan's own turns also spend from one ledger: `max_steps` model steps in total (required) and optionally `max_cost_usd`. Per-turn limits still apply to each turn. When the ledger is spent, the plan is blocked with `plan_budget_exhausted` and a `plan.budget_exhausted` event is emitted once. |
| `none` | No plan-level budget. Per-turn limits, the plan's own limits and agent spend ceilings still apply. |

```ts
const plans = new Plans({ modes, events, config: { enabled: true, budget: { mode: 'shared', max_steps: 40, max_cost_usd: 2 } } });

// or for one plan, in host code:
await (await session.plan()).useBudget({ mode: 'shared', max_steps: 12 });
await (await session.plan()).budget(); // mode, limits, and what a shared budget has spent
```

A shared ledger lives in the plan store, so it carries across approval pauses,
restarts and workers. Each turn holds what it may spend before it starts and
settles what it spent when it ends, in one locked write each, so two turns are
never granted the same remainder. A hold whose turn never settled is charged in
full once the plan lock TTL has passed. A plan's budget is fixed when it is
first chosen or first used: after that its mode cannot change
(`plan.budget_fixed`) and its limits can only be lowered. A step whose turn is
handed a run tree of its own is refused (`plan.budget_context`) rather than run
outside the ledger. A turn on a subagent child that a plan's turn started, handed
a host-built context, is narrowed to what the plan budget has left instead. An invalid mode or limit throws `PlanBudgetInvalid` when
plans are used, before anything runs. A resume whose ledger has nothing left
(steps or cost) acts on its decisions and takes no model step; a turn with a
new prompt, such as the one `advance()` runs, fails with
`plan_budget_exhausted` before anything is recorded.

The plan's own turns are the turn `advance()` runs for the step it claimed and
the resume of an approval that step asked for. Any other turn on the session,
such as the person chatting while a step waits on their approval, spends
nothing from the plan's budget and is never refused for it. A decision on an
approval the step asked for (`recordApproval()`, `recordDecisions()`,
`runtime.decide()` or `streamDecision()`) is accepted even when the shared
budget's steps are spent: the resume runs the approved call and takes no model
step, so an approval is never accepted and then not acted on. The next
`advance()` then blocks the plan. The same holds when the budget's cost is
spent.

### Hosts with queues

If a queued job calls `advance()`, register a reaper callback and run the sweep
on a schedule:

```ts
plans.reapUsing((sessionKey, planId) => queue.dispatch('advance-plan', { sessionKey }));
setInterval(() => void plans.sweep(), 5 * 60 * 1000);

diagnose({ modes, stores, plans: await plans.doctor({ queued: true }) });
```

With plans on and `queued: true`, the doctor fails when the sweep has not run
recently.

### What a client sees

- A `plan.updated` event on every write. It carries ids, the revision, the
  status and counts only. Fetch `current()` for the rest.
- With the config's `events: { run_steps: true }`, `streamSteps()`,
  `streamDecision()` and `streamAdvance()` carry `plan_updated` steps
  (contract `g282.3`). The first is a full snapshot, and later ones carry only
  the steps that changed. Every other step stays `g282.1`. Leave this off until
  your consumer knows `g282.3`.
- The plan block the model reads each turn is built per run and never stored
  in the thread. Instructions, notes, questions and answers do not appear in
  events, plan steps or warnings.

## Drivers

- **`MemorySessionStore`** — volatile, and says so. Right for the ephemeral slot
  in a test or a single-process tool. Its lock is real but process-local.
- **`FileSessionStore`** — durable. Payload writes remain atomic. Cross-process
  local locks follow [decision 0022](https://github.com/Particle-Academy/prism-parity/blob/main/docs/decisions/0022-local-file-lock-ownership.md):
  a complete nonce-bound owner directory is published atomically; TTL expiry
  never proves that a live holder died. Recovery requires a matching established
  native boot/PID realm and a proven dead or explicitly released owner. Local
  filesystems on one host only; SMB/NFS are unsupported.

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
declaration is an assertion about your infrastructure, not a preference.
