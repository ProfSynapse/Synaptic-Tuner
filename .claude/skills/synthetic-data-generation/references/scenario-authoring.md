# Scenario Authoring Reference

Scenarios define what SynthChat should generate. Tool-call structure is config-driven; scenarios should reference the active configured format instead of assuming a hardcoded wrapper in code.

---

## Config-Driven Tool Scenario Shape

```yaml
scenarios:
  workspace_move_file:
    type: tool
    tool: storage move
    system: true
    tool_call_format: default
    workspace_format: cli_only
    rubrics:
      system_prompt: [system_prompt_format]
      response: [tool_alignment, factuality]
    prompts:
      system: |
        Generate a realistic system prompt with:
        - <session_context> containing sessionId and workspaceId
        - <vault_structure>
        - <available_workspaces>
        - <available_prompts>
        - <selected_workspace> JSON
      user: |
        Generate a natural request that requires moving a file.
        OUTPUT ONLY THE REQUEST TEXT.
      assistant: |
        Generate a single tool response using the configured tool_call_format.
        Follow the active wrapper name, argument shape, and command format from config.
```

`prompts.user` asks a model to write the person's message. When the exact words
matter (practice that varies one fact or only the tone of a message), set
`prompts.user_text` instead: that string is the person's message, sent word for
word with no model call. It must be a non-empty string.

The active format is only a scenario/config choice, not a repo-wide runtime
truth. In this repo, the default expectation is that scenarios are
rubric-backed and judge-backed unless there is a deliberate reason to run a raw
smoke test without them.

For new or production-bound scenarios:
- add `rubrics` for at least the stages you care about
- prefer a response-stage rubric for tool correctness
- add `final_judge` and/or in-loop `judge` when the scenario needs an explicit
  quality gate beyond schema/runtime validation

Judge-less scenarios are allowed for narrow plumbing checks, but they should be
treated as temporary smoke-test scaffolding rather than the standard setup.

Give a judge its criteria by naming a rubric file (`final_judge.judge.rubric` or
`judge.in_loop.rubric`): a reason and a score per dimension, a total worked out
by code, and floors that fail the answer on their own. See
[rubric-authoring.md](rubric-authoring.md). A judge can instead carry its own
`prompt` and `output_schema`.

With a rubric, the final judge can also have a failed job done again:

```yaml
final_judge:
  judge:
    rubric: helpdesk_answer
    tries: 2                 # total tries; default 1, no retry
    feedback: true           # default true; false reruns without any
    # feedback_template: "..."   optional; must use {example} and {feedback}
    # feedback_checks:           optional; reword what the judge marks beside the rubric
    #   output: {name: "...", question: "..."}
    #   thinking: {name: "...", question: "..."}
    #   on_thinking_fail: leave_out   # the only choice for now
```

- A try is the whole answer, however many steps it takes. When the judge or a
  [check](#checks-in-code-beside-the-judge) fails it,
  the job starts again from the same conversation and a clean environment. A pass
  ends it, and so does a judge that gives no verdict (`unjudged`).
- With `feedback`, the next try privately gets the failed answer as an example (its
  tool calls and replies, without tool results or thinking) and the failed items with
  the judge's reasoning. The default text tells the model to do better, to do the work
  itself, not to rely on the example for facts, and to mention none of this. A third
  try sees only the second answer and its feedback, not the first.
- Every line of the example and the feedback starts with `| `, so nothing in them can
  look like their end. A space goes into chat-template markers (`<|im_start|>` becomes
  `< |im_start|>`, `[INST]` becomes `[ INST]`), so a server never sees a turn in them.
  Other tags, such as `<h1>`, stay as they are.
- The example is never shortened. If the server says that the retry's request is too long
  for the model (HTTP 413, or a 400, 422 or 500 that says so), it would say so every
  time, so the example ends with its last finished try, still failed.
  `metadata.tries.stopped` has the try's number, what the server said and the text that
  was sent. After any other error, such as a crashed or unloaded model, a rate limit or
  a wrong model name, the next try stays open for `--resume-tries`. Give long answers a
  model with enough context. A server that silently drops text can't be noticed.
- That text is never a turn in the conversation or part of the trace. In native mode
  it follows the system message's text, so there is still one system message and the
  person's message is what the model answers. Otherwise it follows the
  `prompts.assistant` instructions, which come after the person's message inside the
  one prompt that those modes send.
- The rubric's verdict on the new answer is the same as without feedback. In the same
  call the judge marks two things beside it: whether the reply, actions and saved
  documents mention the example, the feedback or an earlier try, and whether the
  thinking does. Mentioning a change is fine when the person asked for one. If either
  mark fails or is missing, the answer keeps its verdict but the row is left out of
  training; `metadata.tries.training` says why. A mark with a misspelled name, or one in
  which the judge's reply broke off, counts as missing and doesn't cost the verdict.
- The result is one row, the last try. If the tries run out, it stays failed.
  `metadata.tries` lists every try with its `id`, `previous_id`, `verdict`, `training`
  and `feedback_sent` (the exact private text); earlier tries are kept whole under
  `example`.
- Projection trains a passed retry as if it were the first try, and leaves failed
  tries out: see [rollout-projection.md](rollout-projection.md).
- Each try is saved to `<output>.tries.ndjson` when it ends, with the feedback for
  the next, before that next try starts. If the run crashes or is killed, the
  example has **no row** in the output, so it can never pass or be exported. Its
  last record in that file says `episode_finished: false`. Go on from the next try
  with the same command plus `--resume-tries` (and the same `--output`, provider and
  model); then generate any examples the run had not started.
- A resumed example goes on with the scenario it started with, and says so if the file
  was edited since. It is refused if any rubric the scenario names has changed, for a judge or under
  `rubrics:`. An
  example that cannot go on is reported and kept; the others are finished.
- The tries file is removed once every example in it has its row. Until then it holds
  the conversation as generated, before any privacy step on the output.
- With an external tool command, more than one try needs `send_episode_id: true` in the
  command's config, or the run is refused: only the command can give each try a clean
  world of its own. See
  [tool-loading.md](tool-loading.md#checking-calls-with-an-applications-own-rules-operator-opt-in).

### Checks in code beside the judge

Some mistakes need no judge: a total that is wrong, a file that is missing. Name
them as `checks`, next to the judge:

```yaml
final_judge:
  checks:
    - id: total                          # unique in this scenario
      name: The total is right           # for the person who reads the results
      feedback: The total doesn't match the costs. Add them up again from the list.
      assertion: {type: file_contains, path: budget.md, text: "Total: 90"}
  judge:
    rubric: helpdesk_answer
    tries: 2
```

- `assertion` is one environment assertion (`file_contains`, `tool_called`,
  `final_text_grounded` and so on) on the finished episode. `{task_...}` variables
  are filled in there, and nowhere else. `final_text_flags` can't be a check, since it
  never fails.
- Put texts in quotes, numbers and times too: YAML reads an unquoted `12:30` as 750 and
  `yes` as true. For a time in a file's front matter, use `file_matches_regex` and allow
  for quotes, since the file may have either form. A date is the same date with or
  without them.
- A failed check fails the answer whatever the judge says, also when the judge gives
  no verdict, and also with `final_judge.enforce: false`: that lets only a fail by the
  judge or a gate through, never an answer whose check failed or couldn't run. With
  `tries` above 1, a failed check starts the next try.
- The next try is told `name: feedback` for each failed check, then the judge's
  reasoning if the judge failed the answer too. Both are fixed texts that the model
  reads, so don't put the right answer in them. What the assertion found stays in
  the saved result and is never sent.
- The judge is always asked, and never sees the checks or their results. To let it see
  one, or to let the episode end as soon as something is done, use
  `environment.assertions` instead. A value in `task_context` is shown to a judge whose
  prompt uses `{task_context_json}` or `{payload_json}`.
- A check that can't run, such as a file that can't be read, is no fail: the answer
  gets no verdict (`unjudged`), is not tried again and is not trained on. If the
  judge or another check failed the answer, it is failed all the same.
- The results are in `metadata.stage_reviews.final.checks` (`id`, `name`, `result`:
  `pass`, `fail` or `error`, and `detail`), apart from the judge's in `judge`.
- A check that could never settle anything stops the run before the first model call: a
  misspelled or empty key, a bad pattern, a variable that nothing fills, or a `checks`
  block in the wrong place. A model-written, seeded or document-based scenario is looked
  at when its turn comes.
- So does a tool, group or argument that the environment doesn't have. The tools are
  those in `tool_loading`; without that block, the ones in the environment's tool schema,
  by their full name (`agent_tool`), and in `environment.allowed_tools`. If a check needs
  a tool that neither lists, add it to `allowed_tools` (which then blocks every tool that
  isn't in it).
- They need the tool loop (`environment.loop.enabled: true`) and can't be combined with
  `rubrics.response`, which rewrites the answer afterwards. They work without a judge
  too, but `tries` needs a judge with a rubric.

### Checks by your own command

Some mistakes only your application can find, for example in what an answer saved
there. The person running generation can set a command for that, and a scenario asks it
for a check by its id, with `command: true` in place of an `assertion`:

```yaml
final_judge:
  checks:
    - id: total
      name: The lines add up
      feedback: The total doesn't match the lines. Work it out again from the lines.
      command: true
```

The command is set outside the scenario, in a file of its own, and turned on with
`python -m SynthChat.run generate ... --answer-checker-config checker.yaml`:

```yaml
answer_checker:
  argv: [python, examples/answer_checker/invoice_checker.py]   # list; no shell is used
  checks: [readable, total]            # the ids it answers
  timeout_seconds: 10                  # the rest is optional
  max_output_bytes: 100000
  max_stderr_bytes: 16000
  cwd: path/to/app
  env_passthrough: [MY_APP_CONFIG]     # variable names the command may see
```

It starts once for every finished answer, each try included, and gets one JSON request
on stdin with all the checks that the scenario asks for:

```json
{"protocol": "synaptic-answer-check/v1", "scenario": "invoice_for_a_painter",
 "episode_id": null, "checks": ["total"],
 "conversation": [
   {"role": "user", "content": "Make an invoice for 3 tins of paint at 20 each, as JSON."},
   {"role": "assistant", "content": "{\"lines\": [{\"item\": \"Paint\", \"quantity\": 3, \"price\": 20}], \"total\": 50}"}]}
```

It prints one JSON object with exactly the checks it was asked for:

```json
{"checks": {"total": {"result": "fail", "detail": "The lines add up to 60, the invoice says 50."}}}
```

- `result` is `pass`, `fail` or `error`, and counts as described above. Use `error` when
  the command can't tell. `detail` is optional. It is saved for a person, and no model
  gets it: the next try is told only the scenario's `feedback`.
- If the command crashes, takes too long or prints anything else, all the checks it was
  asked for end as `error` and generation goes on. A key written twice counts as anything
  else. Half of a character in a `detail`, as a text cut in the middle of an emoji leaves
  it, is replaced by `�`.
- In `conversation`, a tool call is `"tool_calls": [{"name": "...", "arguments": {...}}]`
  on the assistant's message, and its result a message with the role `tool`. Turns from
  before this answer have `"earlier": true`. The model's reasoning and the feedback on
  earlier tries are left out.
- `episode_id` is the id that the
  [tool executor](tool-loading.md#checking-calls-with-an-applications-own-rules-operator-opt-in)
  got with every call of this answer, so the command can look at what those calls left
  behind. It is null without `send_episode_id: true` there.
- Before the first model call, the command gets one request with no checks and no
  conversation and must answer `{"checks": {}}`. A wrong path then stops the run at once.
  So does a check that has no command, or an id that isn't in `checks`.
- These checks also work without the tool loop.

What leaves Tuner, and where it is kept:

- The request goes to the standard input of the program you named, and nowhere else. It
  holds the scenario's name, the `episode_id`, the check ids and the whole conversation:
  the system message, earlier turns, tool calls with their arguments, tool results and
  replies.
- The command gets the conversation as it was generated, before any privacy step on the
  output (`privacy_preprocess.apply_to.generated_output`). With that step on, every
  check's `detail` goes through it before the row is saved.
- When the command breaks, up to 2,000 characters of what it wrote to stderr go to the
  run's log and not into the row. No privacy step looks at the log, and the command may
  have quoted the conversation there.
- With reasoning written into the reply's own text, as `rubrics.thinking` does for tool
  calls, the command sees it.
- `--resume-tries` doesn't notice that the command or its settings changed since the run
  was interrupted.

Example: [invoice_checker.py](../../../examples/answer_checker/invoice_checker.py),
[checker.yaml](../../../examples/answer_checker/checker.yaml).

### Judge prompt variables

Stage and final judge prompts (`final_judge.judge.prompt`, or the rubric's
`judge_prompt`) fill these
variables: `{scenario_key}`, `{user_text}`, `{assistant_response_json}`,
`{environment_result_json}`, `{conversation_trace_json}`,
`{hard_requirements_json}`, `{quality_rubric_json}`, `{task_context_json}`,
`{payload_json}`, plus two compact ones for multi-step episodes:

- `{transcript}`: the conversation as plain blocks in order (`[system]`,
  `[earlier user]`, `[user]`, `[assistant thinking]`, `[assistant calls] name
  {arguments}`, `[tool result]`, `[assistant]`), text kept whole but without
  the per-step tool lists that make `{conversation_trace_json}` long. Prefer it
  for a local judge with a small context.
- `{environment_issues_json}`: only the environment result's issues, including
  warnings left for the judge (such as `final_text_unmatched_quote`).

---

## Format Rule

The tool wrapper, top-level fields, command style, and any context payload shape
must come from config:
- [Tool-call format configuration](../../../SynthChat/config/tool_call_formats.yaml)
- scenario YAML
- evaluator/tool schema config

Do not treat the currently active wrapper as permanent. A different user should
be able to define a different format without changing code.

---

## Scenario Types

### Tool
Use for tool-calling datasets. Define the model-facing tool surface in config
or scenario YAML. Do not assume a particular wrapper, manager namespace, CLI
command shape, or argument field set unless the scenario explicitly configures
it.

### Behavioral
Use for clarification, verification, destructive safety, and similar behaviors.

### Docs-Based
Use when `--docs` is supplying source material.

---

## Environment Validation

Use the `environment` block when the tool call should be executed locally during generation:

```yaml
environment:
  allowed_tools:
    - storage move
    - content read
  max_steps: 4
  execution:
    strict_schema: true
  assertions:
    - type: path_exists
      path: "archive/today.md"
```

`allowed_tools`, `expected_tools`, scoring paths, and prose examples should use
the configured model-facing tool surface. The runtime may internally expand
those names for execution, but the scenario should not leak a different
implementation namespace into the training prompt unless that is the surface
being trained.

To start an episode with a few tools plus a catalogue of tool groups that the
model loads on demand (scenario-supplied schemas, a loader tool, recorded
wrong-group / needless-load / call-before-load / wrong-argument outcomes), add a
`tool_loading` block: see [tool-loading.md](tool-loading.md). The same page
covers mid-conversation starts (`environment.history`, scripted earlier turns
replayed before the first live turn) and best-path scoring
(`tool_loading.best_path`).

For multi-turn environment-backed scenarios, configure the loop explicitly:

```yaml
environment:
  loop:
    enabled: true
    mode: agentic
    max_turns: 6
    max_tool_steps: 8
    continue_on_execution_error: true
    continue_on_validation_error: true
    max_validation_retries: 2
    # validation_feedback_prompt: optional override of the repair instruction
    stop_on_text_response: true
    stop_on_environment_pass: true
    tool_result_name_format: command
  require_expected_tools: true
```

`continue_on_validation_error` turns a response-validation failure (for
example single-quoted pseudo-JSON in `function.arguments`) into a repair turn:
the rejected assistant message and a validation-feedback user message are
appended and the model answers again, up to `max_validation_retries` times per
episode (default 2). Without it the episode stops at
`schema_validation_failed` before any environment step. The feedback lists the
validator's issues under a generic instruction; set
`validation_feedback_prompt` to replace that instruction. Repair turns are
traced as `validation_feedback` and counted in
`metadata.environment.validation_retries`, so projections can filter them.

Use `tool_result_name_format` when the model-facing feedback should display
configured command/tool names rather than internal executor identifiers. This
keeps generated conversations aligned with the surface being trained.

When a scenario requires a final natural-language answer after tool work, make
that behavior a positive completion rule in the model-facing prompt, not only a
negative prohibition in the judge. For example, tell the model that once the
needed tool results answer the request or confirm the action is complete, it
should stop calling tools and send concise text summarizing the answer or
completed action. Keep the exact transport/wrapper details in config, but make
the completion behavior clear in shared assistant instructions, tool-options
sections, or equivalent scenario prompt blocks.

For GRPO curriculum design, consider separating "environment solved" from
"final text emitted correctly." Early shaped rewards can give credit for
correct tool/environment completion while applying a penalty for missing final
text. Once the model reliably acts in the environment, tighten final gates or
reward config so extra post-completion tool calls become clear failures.

For generated environments, prefer deterministic stage gates for structural
validity: payload shape, canonical schema, placeholder scans, and minimum
fixture size. Use an LLM environment-generation judge only for semantic checks
that deterministic gates cannot express. If that judge starts contradicting the
normalized JSON (for example claiming `fixture.files` is an array when the
schema gate passed an object), disable or narrow the LLM judge in config rather
than adding parser/runtime repairs.

Model selection is stage-specific. The model that authors a generated
workspace does not have to be the same model that produces the assistant
trajectory, and neither has to match the in-loop or final judge. In
environment-backed training data, a reliable fixture author can reduce noise
while the rollout model remains the model being trained or evaluated. Express
this only in config:

```yaml
environment_generation:
  provider: your_provider
  model: fixture_author_model
  response_format: json_object
  gates: [...]
  judge:
    enabled: true
    provider: your_provider
    model: environment_review_model

assistant_generation:
  provider: your_provider
  model: rollout_model

judge:
  in_loop:
    provider: your_provider
    model: turn_review_model
```

Validate each stage separately. Run `env-generate` to prove fixture shape and
hidden answer keys before running an agentic rollout. Then inspect the rollout
trace to decide whether failures came from environment authoring, the
assistant model, the in-loop judge, or final judging. Do not patch runtime code
to make one stage compensate for another stage's bad config.

When a generated environment contains loose dynamic keys such as arbitrary file
paths or task-specific answer-key fields, provider JSON mode is the simplest
starting point for that stage:

```yaml
environment_generation:
  schema: canonical_environment
  response_format: json_object
  gates:
    - type: json_schema
      field: generated_environment
      schema: canonical_environment
```

Strict `json_schema` mode is best for fixed response shapes such as tool-call
wrappers, and it can also work for generated environments when the scenario
provides a complete inline schema for the allowed structure. Use it when you
can constrain dynamic file maps with typed `additionalProperties`, require the
needed `task_context` keys, enforce fixed command counts, and add ASCII/path
patterns. Prefer this path when JSON mode produces malformed JSON, corrupted
hidden anchors, or sparse environments that repeatedly need review feedback.
If the environment shape is too open-ended to express cleanly as JSON Schema,
keep `json_object` and let deterministic stage gates reject bad samples.

Shared environment gates are only a baseline. If a generated scenario depends
on exact `task_context` keys, a fixed command count, or assertion semantics,
add scenario-specific gates in YAML. Prefer `required_mapping_keys` for hidden
answer-key fields and an inline `json_schema` gate for constraints such as
"expected_command_sequence has exactly two commands" or "assertion types may
only be `path_exists` and `file_contains`." This catches bad generated
environments before the agent loop wastes turns on impossible assertions.
If a scenario references a deterministic gate type that the runner does not
support, either express the check with supported gates or add a generic gate
implementation. Do not add scenario-specific validation logic to runtime code.
Also gate generated answer-key commands against stale or unsupported command
surfaces. If the trained interface is a configured tool wrapper or CLI, reject
shell examples such as `grep`, `cat`, pipes, semicolons, and chained shell
operators in `task_context.expected_command_sequence` with
`no_placeholder_strings` or an inline schema/pattern gate.

For CLI-style tools, keep raw command validation config-driven. If debug
artifacts show model-emitted commands with non-ASCII whitespace, markdown
backticks, shell syntax, or other provider-specific artifacts, add
`invalid_cli_patterns` in the environment execution config or scenario
execution overrides. Do not repair those strings in scenario-specific runtime
code; the model should receive structured validation/tool feedback and retry.

Assistant turns and in-loop judges can choose their provider response format
the same way environment generation does. For routed providers, strict
`json_schema` may be useful for simple fixed outputs, but complex nested
tool-call arrays can trigger provider-internal artifacts or long stalls. In
that case, set `assistant_generation.response_format: json_object` or
`judge.in_loop.response_format: json_object` in YAML, then rely on local schema
validation, environment execution, and judge feedback for retries.

Use `continue_on_validation_error` when malformed assistant turns should be
fed back to the model and retried inside the same episode. This is usually the
right default for agentic data generation because otherwise an invalid first
tool call exits before any environment result can guide correction.

For GRPO-style environment datasets, prefer `stop_on_environment_pass: true`
unless the reward/scenario explicitly requires a natural-language final answer.
This keeps the rollout focused on the completed environment trajectory and
avoids brittle post-pass text generation through a structured tool-call schema.

Only opt into post-environment single-response repair for an agentic scenario
when you intentionally want a failed trajectory rewritten as one assistant
message. For normal multi-turn data, debug and gate the full episode trace.

Only opt into post-loop response validation/improvement when you intentionally
want a separate response-stage rewrite after the agentic episode. For normal
multi-turn datasets, leave that off so the saved conversation remains the
actual environment-backed trajectory.

For recovery-style multi-turn data, decide explicitly whether earlier
recoverable tool errors should fail the example. If the behavior being trained
is "recover after a bad tool call," final gates should usually require the final
environment assertions to pass, while final judges should allow earlier
recoverable errors that were corrected later in the same rollout.

---

## Authoring Rules

- Use `tool_call_format: default` unless there is a strong reason to override it.
- Default to rubric-backed scenarios. Do not leave `rubrics`, `judge`, and
  `final_judge` empty by accident.
- For tool scenarios, the baseline should usually include:
  - `rubrics.response` with tool-format/tool-alignment checks
  - `final_judge` when you need a final pass/fail gate on overall quality
  - `judge.in_loop` only when the scenario benefits from iterative correction
- If environment validation is enabled, make sure the response-stage judge or
  improver can see environment/runtime failures through template variables or
  stage payloads. Those failures should inform improvement recommendations.
- For content edits, define concrete read/write/insert/replace commands in
  scenario or tool-schema config and make examples match that syntax exactly.
- For early training on edit tools, prefer command-safe generated anchors:
  hyphenated search tokens and underscore-only replacement strings. Add quoting
  and multi-word arguments as a later difficulty tier after the model reliably
  performs search -> read -> edit.
- Keep format-specific instructions inside scenario/config text, not runtime code.
- Use checked-in target manifests for smoke tests.
- If you intentionally omit rubrics/judges for a smoke test, note that choice in
  the scenario comments or plan so it is clearly an exception.
- For retrieval-then-action tasks, do not require a fallback search/list tool
  as an expected tool if the primary search can satisfy the environment. Put
  fallback behavior in judge/improver guidance, not in mandatory expected tools,
  unless every passing trajectory must execute that fallback.
- When a later action depends on unknown tool output, instruct the model to stop
  after the discovery command and wait for feedback. Chain multiple commands
  only when every path and argument is already known.
- In-loop judge feedback should be short and copyable. Prefer one next command:
  `Call useTools with tool exactly: <command>`. Avoid wrapper JSON, markdown
  fences, multiple alternatives, and escaped command examples in feedback shown
  back to the model.
- For loops that require a final text answer after environment pass, make the
  in-loop judge distinguish final-text turns from tool turns. Once the
  environment preview has passed and the runner asks for final text, the judge
  should accept a concise text-only answer with no tool calls. Do not let the
  judge invent extra verification/search/read steps unless those exact commands
  are still missing from the configured/generated expected command sequence.
  Grounded supporting details from the latest tool output are acceptable unless
  they contradict the environment result or violate the scenario's requested
  answer style.

---

## Dry-Run First

Before broad generation:

```bash
python3 -m SynthChat.run generate \
  --targets-file SynthChat/config/targets_cli_existing_tools_quickcheck.json \
  --max-iterations 3 \
  --output Datasets/synthchat/dryrun_cli_existing_tools_quickcheck.jsonl
```
