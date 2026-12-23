# On-Demand Tool Loading

Use a `tool_loading` block in a scenario's `environment:` when the model should
start with only a few tools and a short catalogue of tool groups, load the
group the task needs, and then use the loaded tools. The same block drives
SynthChat generation and env-GRPO rollouts. Without the block nothing changes.

Worked example: [tool_loading_example.yaml](../../../SynthChat/scenarios/tool_loading_example.yaml)
(made-up garden tools; a cold start and a mid-conversation start). Design notes:
[episode-tool-loading-plan.md](../../../docs/plans/episode-tool-loading-plan.md) and
[tool-loading-midstream-plan.md](../../../docs/plans/tool-loading-midstream-plan.md).

## Block

```yaml
environment:
  loop: {enabled: true, mode: agentic, stop_on_environment_pass: true,
         require_final_text_after_pass: true, tool_result_format: json,
         final_text_prompt: "..."}
  tool_loading:
    loader:
      name: load_tool_group          # the tool the model calls to load a group
      group_argument: group          # argument naming the group (default: group)
      group_description: "..."       # optional: that argument's description in the loader schema
      description: Load a group of tools. Its tools can be called from your next turn.
      allow_multiple: false          # true: the argument may also be a list of groups
      extra_parameters: {}           # optional extra JSON-Schema properties
    starting_tools: [garden_list_beds]
    groups:
      watering:
        description: Read and change watering schedules.   # one line
        tools: [watering_get_schedule, watering_set_schedule]
    tools:                           # a schema for every starting and group tool
      watering_set_schedule:
        description: Set when a bed is watered.
        parameters: {type: object, properties: {...}, required: [...], additionalProperties: false}
        simulated_output: Schedule saved.   # optional canned result (default "simulated")
        action: write                        # optional: run as a runtime file action instead
      guide_open:
        description: Open a guide by name.
        parameters: {...}
        simulated_output: '{"outcome":"unavailable"}'   # answer when no `answers` entry matches
        answers:                     # optional, checked in order; not with `action`
          - arguments: {name: watering}              # matches when the call has these values
            output: {outcome: completed, result: {name: watering}}
            loads: [watering]                        # optional: groups this answer also loads
    loaded_groups: [planting]        # optional; already loaded when the episode starts (below)
    expected_groups: [watering]      # optional; [] means the task needs no load
    best_path: {tool_calls: 2}       # optional; fewest tool calls (loads included) from the start state
    presentation: {...}              # optional; see below
  history: [...]                     # optional; earlier turns for a mid-conversation start (below)
  assertions:
    - {type: group_loaded, group: watering}
    - {type: tool_called, tool: watering_set_schedule, arguments: {bed: bed-2}}
```

Rules checked when the session starts (the error names the bad key): every tool
named in `starting_tools` or a group has a schema in `tools`; a starting tool
is not also in a group (a tool may belong to several groups, for example a page
reader that a web group and a documents group both load; loading the second
group adds no duplicate, and a not-loaded answer names the first group that
lists it); `parameters` are valid JSON Schema objects; group descriptions
are one line; `expected_groups` and `loaded_groups` name real groups, and
`loaded_groups` names none twice; no unknown keys. Keys that
look like command execution (`*executor*`, `*command*`, `argv`) are rejected:
an external tool executor can only be enabled by the person running the job.

## Runtime behaviour

- Callable at the start: the loader, `starting_tools` and the tools of
  `loaded_groups`.
- A valid loader call answers with the group's schemas. Loaded tools become
  callable from the **next** assistant turn, in that episode only.
- With tool loading on, the declared tools are the whole tool surface. Any other
  name is an `unknown_tool` error.
- Calling a tool that is not loaded, or with arguments that fail its schema,
  does not run it and returns a recoverable error that says what to do. Use
  `loop.mode: agentic` (or `continue_on_execution_error: true`) so the episode
  continues after such an error.
- Tools without `action` are simulated. The first `answers` entry whose
  `arguments` all equal the call's (other arguments are ignored; `{}` matches
  any call) gives the result, else `simulated_output`. So a file reader can
  answer per path and refuse unknown paths through `simulated_output`.
- An answer's `loads` loads those groups as a loader call would (callable from
  the next turn), for tools whose result brings tools with it, such as a skill
  activation that loads the tools the skill needs. Each new group is a `load`
  event for that tool; a group already loaded is left alone and is not a
  needless load. The model sees the answer's own `output` (in `tool_result`
  delivery followed by the group's schemas, in `message` delivery plus the
  usual context message; in `tool_list` delivery the tool list grows).
- Tools with `action` go through the runtime file actions (`read`, `write`,
  `search`, ...), and the scenario schema replaces the global tool schema checks. An
  operator-enabled external command (below) takes precedence over both.

## Recorded outcomes

| Kind | Meaning | Issue level |
|---|---|---|
| `load` | first load of a group the task needs (or any group when `expected_groups` is unset) | none |
| `wrong_group` | loaded a group not in `expected_groups` (it still loads) | warning |
| `needless_load` | group already loaded, or `expected_groups: []` | warning |
| `call_before_load` | tool's group not loaded yet (including loaded this turn) | recoverable error |
| `wrong_arguments` | arguments fail the tool's or loader's schema | recoverable error |
| `unknown_group` / `unknown_tool` | name not in the config | recoverable error |

Where they show up:

- Row metadata: `metadata.environment.tool_loading` with `loaded_groups`,
  `expected_groups`, `counts` per kind and `events`; each step in
  `episode_trace.steps[*].tool_loading_events`. Issue codes are
  `tool_loading.<kind>`. Mid-conversation episodes add `start_loaded_groups`,
  `start_groups_used` and `history_events` (never counted). With `expected_groups` or
  `best_path` the summary adds `efficiency` (below).
- In-loop judge prompts: `{tool_loading_json}` (summary so far, including
  `efficiency`), plus `{environment_step_json}`.
- env-GRPO: the rollout adds a `tool_loading_counts` column with every event
  kind plus `missing_load` and `excess_tool_calls`.
  `rewards.tool_loading_penalties` subtracts a value per count (for example
  `{wrong_group: 0.2, needless_load: 0.1, call_before_load: 0.3, wrong_arguments: 0.3, excess_tool_calls: 0.05}`),
  and `rewards.tool_loading_penalty_cap` limits the total deduction per
  episode so small penalties never outweigh the outcome reward.

## Matched worlds: proof and final-reply checks

Teach a model to look before it answers, and to say plainly when the answer is
missing, with **matched twins**: one situation in two worlds. In the `can`
world the answer is findable. In the `cannot` world it is missing, the tool
is gone, or access is refused. Keep `cannot` worlds a small share (around 10%):
training on refusals tends to spread to tasks the model could do.

```yaml
environment:
  must_try:                       # lookups required before stopping (each a tool_called check)
    - {tool: watering_get_schedule, arguments: {bed: bed-2}}
  assertions:
    - {id: blocker, type: final_text_contains_any, texts: ["no schedule", "not set"]}
    - {id: grounded, type: final_text_grounded}   # kinds: [...], allowed: [...] optional
    - {type: tool_not_called, tool: watering_set_schedule}
  proof:
    world: cannot                 # or: can
    user: When is bed-2 watered?  # optional request text for the proof run
    solution:                     # same items as history; the can world's own solution
      - tool_calls: [{name: load_tool_group, arguments: {group: watering}}]
      - tool_calls: [{name: watering_get_schedule, arguments: {bed: bed-2}}]
      - assistant: Bed-2 is watered every day at 07:15 for 12 minutes.
    fails_at: {assertions: [blocker, grounded]}   # and/or step: N (cannot only)
    absent_values: ["07:15"]                       # must appear nowhere in this world
```

- **Native mode.** A tool call after the checks pass continues the episode.
- **Proof.** Before any model call, the scripted solution is played through a
  real episode, after any history. A `can` world must pass every check with
  every step clean. A `cannot` world must fail exactly where `fails_at` says:
  - the named assertions fail (by `id`, or `<index>:<type>` without one);
  - the named step is the only one with a refused or failed call;
  - nothing else goes wrong;
  - no `absent_values` appear anywhere in the world (fixture, tools and their
    outputs, history), compared in normalised form.

  A world that does not hold raises `ProofError`. The proof's system prompt
  is empty; put the fixture in the environment config.
  - With final-reply checks, the solution must end with an assistant reply.
  - A `cannot` world needs `absent_values`, unless `fails_at.step` names the
    refused or failed call.
  - A `can` proof also fails when the solution makes tool-loading mistakes,
    or makes a different number of calls than `best_path.tool_calls`.
- **Final-reply checks** read the episode's final reply, with any reasoning
  (`<think>...</think>`) removed. On a preview during the loop there is no
  reply yet, so they are skipped and the preview is marked
  `final_text_pending`. A pending preview never ends the episode or tells
  the model the task is complete: the episode waits for the model's own
  reply, so looking further before answering is never punished. At the end
  of the episode a missing reply fails these checks, in SynthChat and in
  env-GRPO alike.
  - `final_text_contains_any` / `final_text_not_contains_any` with `texts`.
    Wording is necessary, never enough: pair it with `final_text_grounded`
    and tool checks.
  - `final_text_grounded`: every specific value in the reply (numbers,
    percents, dates, times, quoted text, file names, URLs; choose with
    `kinds`) must appear in the system, user or tool messages the model was
    shown, or in `allowed`. Formats are normalised (`1,200`/`1200`,
    `7:00`/`07:00`/`7 am`, ISO date-times like `2026-05-03T07:00:00Z`,
    `May 3`/`2026-05-03`), and a failure names the value. Years are compared
    when both sides give one. Numbered-list markers are ignored, and negative
    numbers and numbers before a comma are checked.
    Declare worked-out values (a total, a date difference, a count) in
    `allowed`, or set `arithmetic: true` to also accept any number that is
    the sum or difference of two numbers the model was shown (one step).
    Any such sum passes, even a coincidental one, so leave it off in a
    cannot world whose missing figure could be one. Quoted text is compared with typographic dashes and
    apostrophes folded to plain ones and spacing around a dash ignored, and
    the model's own tool-call arguments ground a quote (the words it
    searched for), never another kind of value. Quoted text found nowhere
    does not fail the check: it is a `final_text_unmatched_quote` warning in
    the result for a judge to rule on, since a model may rightly quote a
    label it proposes. Names in prose and claims the model was not shown are
    left to a judge too (`final_judge`, which sees the environment result).
  - `tool_not_called`: a tool that must not be used.
  - `final_text_flags`: patterns reported for review, never a failure. Each
    entry is `{id, pattern, ignore_case?, max_chars?}` (a Python regex;
    `max_chars` checks only replies at most that long). A match is a
    `final_text_flag` warning naming the id and the matched text, for
    style checks such as emoji or stock openers:

    ```yaml
    - type: final_text_flags
      flags:
        - {id: emoji, pattern: "[\\U0001F300-\\U0001FAFF\\u2600-\\u27BF]"}
        - {id: stock_opener, pattern: "^\\s*(found it|great question)\\b", ignore_case: true}
        - {id: heading_on_short_reply, pattern: "(?m)^#{1,6} ", max_chars: 400}
    ```
  - `tool_arguments_match`: every call to `tool` keeps its arguments within
    bounds. `items` (optional) is a JSON pointer to a list whose entries are
    checked; `fields` maps a field to a regex its value must match in full;
    `equal_except: {fields: [a, b], ignore: <regex>}` requires those fields
    to be identical once `ignore` matches are removed. A tool never called
    passes (pair it with `tool_called`). For an edit that may change only a
    time:

    ```yaml
    - type: tool_arguments_match
      tool: doc_patch
      items: /edits
      fields: {find: "(?s).*3\\s?pm.*", replace: "(?s).*4\\s?pm.*"}
      equal_except: {fields: [find, replace], ignore: "\\b[34]\\s?pm\\b"}
    ```
- A correct "I can't" passes like any other episode, and its rows are kept.
  Make the twin's checks satisfiable by looking alone (`must_try`), or the
  loop stops before the reply. Rows carry `world: can|cannot` in metadata,
  so the share can be checked at export.

## Native teacher and captured reasoning

With `delivery: tool_list`, set `assistant_generation.mode: native` so the
teacher answers natively and sees exactly what the trained model will see:

```yaml
assistant_generation:
  mode: native          # needs a provider with native tool calling (lmstudio, llama_server)
  temperature: 0.7
  max_tokens: 4096
  resend_reasoning: false   # default: earlier steps' reasoning is not sent back
  teacher_guidance: |       # optional: for the teacher only, never in rows
    Lead with the answer. No emoji.
```

- Each request is the episode's messages plus the tool list in force, with
  `tool_choice: auto`. Nothing else is added: no response schema, no teacher
  instructions, no final-text request (after the environment passes, the
  model replies on its own). The scenario's `prompts.assistant` is not used.
- `teacher_guidance` is the one opt-in exception: text added after the first
  system message's text in every request the teacher is sent, for guidance
  the application does not send itself yet (such as how replies should
  sound). The episode's messages, trace and projected rows never contain it;
  `metadata.environment.native_teacher.teacher_guidance_sha256` records that
  it was used. When the application starts sending such text, put it in the
  system message instead so rows carry it. The teacher's own reasoning can
  still refer to it ("the guidance says to..."), which would teach a model
  to cite instructions it is never given: project with `--sft-reasoning-leak-pattern` (for example
  `"\\bguidance\\b"`) so such targets are rejected.
- The server's separated reasoning is kept on each assistant step as
  `reasoning_content` (with `reasoning_tokens` when reported). Each step also
  records `follows`: `user` or `tool`.
- Malformed native calls (arguments that are not a JSON object, or that nest objects and lists
  deeper than 500 levels, which is the limit for calls written as text too) are rejected,
  counted in `metadata.environment.native_teacher.invalid_calls`, and fail the
  example (`native_call_invalid`). Nothing is repaired.
- `harness_review` is not supported with native mode yet.

### Thinking with a limit

`llama_server` (llama.cpp's `llama-server`) can end a thought that gets too long:

```yaml
assistant_generation:
  mode: native
  provider: llama_server      # LLAMA_SERVER_HOST and LLAMA_SERVER_PORT, default localhost:8080
  model: my-model
  max_tokens: 4096            # for the thinking and the answer together
  thinking:
    enabled: true             # false switches thinking off
    limit_tokens: 128         # optional, together with closing
    closing: "That's enough thinking. I'll answer now."
```

- Sent with every request for an answer: `chat_template_kwargs.enable_thinking`,
  `reasoning_budget_tokens` and `reasoning_budget_message`. A judge never gets them, not
  even on the same server. Without the block nothing is sent.
- After `limit_tokens` tokens the server writes `closing` and ends the thought. The model
  answers from there. The reply is saved as the server sent it, closing line included.
- The server doesn't report that it did this. A step counts as ended by the limit when
  `closing` is anywhere in its thinking, so use a line that the model wouldn't write by
  itself. `closing` can't hold a tag or chat marker, such as `</think>` or `</thought>`:
  the server adds the end tag itself and stops writing your line where one begins.
- Thinking longer than the limit fails the example (`native_thinking_over_limit`). The
  answer is still finished and saved, and the run prints a line for it: "thinking over
  the limit, or several thoughts in one reply". Either the server ignores the limit, or
  the reply had several thoughts that each stayed below it: some servers join them into
  one field, and nobody can tell the two apart afterwards. So a model that thinks several
  times in one reply loses those examples. On a server that ignores the limit every
  example fails, and the pass rate shows it from the first one.
- What counts: no stretch of the thinking may be longer than `limit_tokens`, not by one
  token. The closing line doesn't excuse a longer one, since a model can write that line
  itself and go on. Only a stretch that ends at a closing line gets a tenth more, at
  least 8 tokens: the server cut it at the limit, and a text counted again can take a few
  more tokens than the model used.
- An example whose thinking the limit ended is a pass like any other. The limit worked.
- Each step has `thinking_ended_by_limit`, and `thinking_over_limit` when that is so, in
  its trace entry's `raw`. `metadata.environment.native_teacher.thinking` has the
  settings, `steps_ended_by_limit`, `steps_over_limit` and any `problems`.
- A step that the limit ended is never a training target: the last words of a cut-off
  thought are not the model's own. Per-turn SFT rows leave out that step and keep the
  others (`sft_thinking_limit_turns_skipped`). Later rows keep it as context without its
  thinking, also with `--sft-include-earlier-reasoning`. With `resend_reasoning: true`
  the later steps are left out too: the model read that thought again, and their rows
  can't hold it. Every other export has the whole episode in one row, which would teach
  that thinking with it, so it leaves out the episode (`thinking_limit_episodes`).
- Any other provider is refused before the first model call. The server itself ignores
  these settings without saying so when the model's chat template has no thinking, or
  when it is too old to know them. Two signs of that fail the example
  (`native_thinking_settings_ignored`): a reply with thinking under `enabled: false`,
  and a closing line in the reply itself, which means that the server doesn't separate
  the thinking (`--reasoning-format`). A failed example is in no training export. A
  model that never thinks isn't noticed here.
- The client follows a redirect from the server and uses `HTTP_PROXY` when it is set, as
  the LM Studio client does. On a server that holds several models, `model` names the
  one that counts the tokens.

Projection (`--sft-projection per_turn`) for these episodes:

- Each row carries only its target step's `reasoning_content`. Earlier steps
  lose theirs unless `--sft-include-earlier-reasoning`, so a Qwen3-style
  template renders them as empty think blocks, and the loss covers only the
  target step's reasoning, the think close, the call or text and the end
  token.
- `--sft-reasoning-required after_user|always|never` (default `after_user`,
  provisional): `after_user` rejects an empty target that answers a user
  message and keeps empty reasoning after a tool result.
  `--sft-reasoning-max-tokens N` rejects longer reasoning (never truncated).
  `--sft-reasoning-leak-pattern REGEX` (repeatable) rejects reasoning that
  mentions, for example, the generator's instructions or scoring. Rejected
  targets stay as context.
- Rows record `reasoning_empty`, `step_follows` (`user` or `tool`),
  `step_follows_detail` (`user`, `load`, `result` or `error`: what the
  previous step's calls were), `final_answer`, `reasoning_tokens` and
  `reasoning_tokens_estimated` in metadata, so a mix can be filtered or
  rebalanced by kind later. The summary's `sft_reasoning` block gives counts,
  empty counts and the token spread per kind (`step_user`, `step_load`,
  `step_result`, `step_error`, `step_final_answer`). Empty reasoning is
  never filled in. Full rows drop these
  episodes (`sft_reasoning_episodes_dropped`).

## Best path and efficiency

`best_path.tool_calls` is the fewest tool calls, loads included, that finish
the task from the episode's start state. Count only live turns: groups loaded
at the start are already there. The summary's `efficiency` block reports:

| Field | Meaning |
|---|---|
| `required_loads` | `expected_groups` not already loaded at the start |
| `missing_loads` | required groups never loaded (count `missing_load`) |
| `extra_loads` | `wrong_group` + `needless_load` events (reloading a group loaded earlier is a needless load) |
| `blocked_calls` | calls that did not run: before load, wrong arguments, unknown names |
| `tool_calls` / `best_tool_calls` | live tool calls vs the best path |
| `excess_tool_calls` | calls beyond the best path (count `excess_tool_calls`) |
| `score` | 1.0 at or under the best path, else `best / actual` |

## Mid-conversation starts

Most examples should start cold: only the loader and `starting_tools`, so the
model learns to find the tools a task needs. A smaller share should start in
the middle of a conversation, with some groups already loaded and a new request
that may need more. Three questions describe such a start:

| Question | Answer |
|---|---|
| What do the earlier turns show? | `environment.history` |
| What is already loaded? | `tool_loading.loaded_groups`, then every group the history loads |
| What does the grader count? | only what the model does after that |

```yaml
environment:
  tool_loading:
    loaded_groups: [planting]        # loaded before the first turn shown here
    expected_groups: [planting, watering]
  history:
    - user: What is planted in bed-1 at the moment?
    - tool_calls:
        - {name: planting_list_crops, arguments: {bed: bed-1}}
    - assistant: Bed-1 has tomato and basil.
```

### What the earlier turns show

- Each `history` item has one key: `user` (text), `assistant` (text) or
  `tool_calls` (one assistant turn calling the listed tools). It must start with
  `user`.
- The history is replayed through the real environment before the first live
  turn, so the earlier tool results are the real ones and the runtime is where
  the history leaves it. It goes between the system prompt and the generated
  request.
- Every replayed turn must run cleanly; a call before its group is loaded,
  wrong arguments or a group loaded twice fails the example
  (`EnvironmentHistoryError`).
- Write the scenario's `user` prompt as a follow-up to the history.
- With `delivery: tool_list` the history is native: each earlier tool call is
  an assistant `tool_calls` message followed by one `tool` message per call
  (traced as `history_tool_result`) carrying the same compact answer a live
  call gets. History assistant turns carry no reasoning.

### What is already loaded

- **The load is part of the shown turns:** let the history call the loader.
- **The load happened before them,** or the application doesn't show old loads
  to the model: name the group in `loaded_groups`. The model sees no load, and
  the history may use the group's tools straight away.
- Don't do both for one group: the history would load it a second time, which
  is refused.
- `loaded_groups` come first, in the order given, then the groups the history
  loads. With `delivery: tool_list` their tools follow the loader in the first
  request's tool list. In the other deliveries `{tool_catalogue}` lists the
  tools of `loaded_groups` with the ones callable now.
- `loaded_groups` also works without a history. The model then has tools that
  nothing explains, so prefer to give both.

### What the grader counts

Only live turns count. History turns stay out of the counts, live tool calls,
`tool_called` assertions and `best_path`, and nothing loaded at the start is
judged against `expected_groups`. The summary tells these apart:

| What the model did | Where it shows |
|---|---|
| Loaded what it needed | a `load` event; `efficiency.missing_loads` names needed groups it never loaded |
| Used what was already there | `start_groups_used`: start groups with a tool that a live call ran successfully, also when the tool found nothing (an empty list is still an `ok` answer) |
| Left something unused that was there | in `start_loaded_groups`, not in `start_groups_used` |
| Loaded again what was already there | `needless_load` for a group in `start_loaded_groups` |
| Loaded something it didn't need | `wrong_group`, or `needless_load` with `expected_groups: []` |

To require that the model uses a loaded group, add a `tool_called` assertion. A
`group_loaded` assertion for such a group passes from the start, so it proves
nothing.

env-GRPO rewards can't use `start_groups_used`: a reward sees only the event
counts, and this field is in the debug log alone.

Earlier turns are not checked for words about loading. If an earlier reply says
"I loaded the planting tools" about a group in `loaded_groups`, the model reads
about a load that it never sees. Leave such lines out.

Examples: `tool_loading_garden_midstream` (the history shows the load),
`tool_loading_garden_midstream_tool_list` (the same, native teacher) and
`tool_loading_garden_midstream_loaded` (loaded before the shown turns).

Set the mix with generation targets, for example
[targets_tool_loading_mix_example.json](../../../SynthChat/config/targets_tool_loading_mix_example.json)
(7 cold : 3 mid-conversation):

```bash
python -m SynthChat.run generate --targets-file SynthChat/config/targets_tool_loading_mix_example.json ...
```

## System prompt

The catalogue (loader and starting tools with schemas, then one line per group)
is the `{tool_catalogue}` template variable. Put it in `prompts.assistant_system`:

```yaml
prompts:
  assistant_system: |
    You help a home gardener. Use tools when needed.

    {tool_catalogue}
```

If the system prompt does not contain the rendered catalogue, the example is
marked failed with stage failure `tool_loading_catalogue`.

During generation the teacher's structured prompt lists only the tools callable
at that turn, so the teacher has to load before use.

## Presentation (all optional)

```yaml
presentation:
  delivery: tool_result        # tool_result: schemas inside the loader's result
                               # message: short loader result, schemas in one
                               #          extra user message right after the tool results
                               # tool_list: real tool list in the request (section below)
  schema_style: openai         # openai: {"type":"function","function":{...}}; plain: {name, description, parameters}
  json_layout: lines           # lines (one JSON object per line), array, indented
  catalogue_template: "..."    # {starting_tools} {groups} {groups_csv} {loader_name} {group_argument} {loader_args_example}
  group_line_template: "- {group}: {description}"
  loaded_template: "..."       # {group} {description} {tools} {tool_names_csv}
  loaded_ack_template: "..."   # loader result when delivery: message
  loaded_message_template: "..."
  messages:                    # error texts: call_before_load, loaded_this_turn, unknown_tool,
    call_before_load: "..."    # unknown_group, wrong_arguments, already_loaded
```

Placeholders are replaced literally, so JSON braces in templates are safe.
Defaults live in `shared/environments/tool_loading.py`. A text the chosen
delivery never shows the model (such as `loaded_message_template` with
`tool_result`) is an error when the config loads, naming the key.

## Delivery `tool_list`: loaded tools join the request's tool list

```yaml
tool_call_format: openai_native          # required: native tool calls, no wrapper
environment:
  tool_loading:
    loader: {name: load_tools, group_argument: group, description: Load a group of tools by name.}
    ...
    presentation:
      delivery: tool_list
      # loader_description_template: "{intro}\n{groups}"   (default)
      # messages: {tool_list_next: ..., tool_list_not_loaded: ..., tool_list_loaded_this_turn: ...}
      # tool_list_answers: {...}   your own layout for each answer (next section)
```

- The model request carries a real `tools` list (OpenAI function schemas). At
  the start: the starting tools, then the loader. From the step after a load,
  the group's tools are appended in load order; tools already listed keep
  their place.
- No catalogue and no schemas in the system prompt or in messages. The
  catalogue is the loader's description: `loader.description`, then one line
  per group (`- <group>: <description>`). The loader's argument is a string
  with an `enum` of the group names and `additionalProperties: false`.
  `allow_multiple` must be false. Do not put `{tool_catalogue}` in the system
  prompt (the example fails with `tool_loading_catalogue` if you do).
- Assistant turns stay native `tool_calls`; every result is a `tool` message
  with its `tool_call_id`, rendered by the model's own chat template. The
  built-in answers are compact JSON (replace any of them, see the next section):
  - load: `{"outcome":"completed","result":{"group":"watering","tools":["watering_get_schedule","watering_set_schedule"],"next":"Call these tools from your next step."}}`;
    a repeated load adds `"alreadyLoaded":true` before `next`;
  - call before load: `{"outcome":"unavailable","error":"tool_not_loaded","group":"watering","instruction":"This tool is not loaded. Call load_tools with {\"group\":\"watering\"}, then call this tool again."}`
    (`tool_list_loaded_this_turn` is used instead when the group was loaded in
    the same step; set it to the same text as `tool_list_not_loaded` if the
    application does not tell the two apart);
  - unknown name: `{"outcome":"unavailable","error":"unknown_tool"}`;
  - arguments that fail the tool's schema, including an unknown group (the
    loader's `enum` catches it):
    `{"outcome":"validation_failed","error":"invalid_arguments","problems":[{"path":"/edits/0/replace","code":"required"}]}`.
    Each problem is a JSON pointer (`""` for the arguments object) and the
    failed JSON Schema keyword. `required` points at the missing property;
    `additionalProperties` is reported once on the object with extra keys. In
    each object, missing properties come first, then extra keys, then each
    property in schema order. A wrong type reports only `type`. Other checks
    on one value run in a fixed order (`enum`, `const`, `minLength`,
    `maxLength`, `pattern`, `minimum`, `maximum`, `exclusiveMinimum`,
    `exclusiveMaximum`, `multipleOf`; arrays `minItems`, `maxItems`), and a
    failed `anyOf` / `oneOf` adds one entry at that value after its other
    problems, without the options' own problems. At most `problem_limit` (default 8), no duplicates.
    `problems` is left out when no problem can be named, and when an external
    command classifies a reply as `wrong_arguments`; the command's message is
    then not shown unless your `invalid_arguments` template uses it. The
    event is still `unknown_group` or `wrong_arguments` for scoring;
  - other failures (for example an external command's error reply):
    `{"outcome":"failed","error":"tool_error","message":"..."}`;
  - successful calls: the tool's output as is, so write `simulated_output` in
    the application's result shape.
  Texts are the `tool_list_*` message templates (same placeholder rules;
  `{loader_args}` is compact JSON here).
- Nothing goes in user messages. The final-text request after the
  environment passes is shown to the generating model only, not recorded.
- Each assistant trace entry records `tools`: the list in force at that turn.
  The generating model sees those schemas in its own prompt.
- Projection: `--sft-projection per_turn` gives each row a `tools` column
  (JSON text) with exactly the list in force at its target turn, and native
  messages (`tool_calls`, `tool` messages with `tool_call_id`) whatever
  `--sft-transcript` says. `--sft-projection full` drops episodes whose list
  changed (`sft_tool_list_episodes_dropped` in the summary). Mistaken turns
  are skipped as targets as in the other deliveries.
- SFT training renders rows with a `tools` column natively: the list goes to
  the chat template as `tools=`, tool calls and tool results stay structured
  (arguments become objects), and only the last assistant turn is trained.
- env-GRPO refuses `tool_list` episodes for now: the tool list sits at the top
  of the prompt, so a load breaks the append-only rollout. See
  [tool-list-delivery-grpo-design.md](../../../docs/plans/tool-list-delivery-grpo-design.md).
  Use `tool_result` or `message` delivery for env-GRPO.

Example: `tool_loading_garden_watering_tool_list` in the example scenario file.

### Your own answers

To train on the replies your application really sends, replace any answer with
a template. Each one is the whole `tool` message, so layout, words and
language are yours; answers you leave out stay built in.

```yaml
presentation:
  delivery: tool_list
  tool_list_answers:
    loaded: '{"ok":true,"ready":{tool_names_json}}'
    already_loaded: '{"ok":true,"ready":{tool_names_json},"note":{message_json}}'
    not_loaded: '{"ok":false,"why":{instruction_json}}'
    unknown_tool: '{"ok":false,"why":"No such tool.","try":{callable_tools_json}}'
    invalid_arguments: '{"ok":false,"why":{message_json},"fields":[{problems}]}'
    tool_error: '{"ok":false,"why":{message_json}}'
  problem_template: '{"field":{path_json},"issue":{code_json}}'   # one entry of {problems}
  problem_separator: ","                                          # between entries
  problem_codes: {required: missing, type: wrong_type}            # your words for {code}
  problem_limit: 5                                                # entries shown (default 8)
```

| Placeholder | In | Value |
|---|---|---|
| `{loader_name}` `{group_argument}` `{groups_csv}` `{callable_tools}` | all | the loader, every group, the tools callable now |
| `{group}` `{description}` | `loaded`, `already_loaded`, `not_loaded` | the group |
| `{tools}` `{tool_names_csv}` `{next}` | `loaded`, `already_loaded` | the group's schemas and names; the `tool_list_next` text |
| `{loader_args}` `{instruction}` | `not_loaded` | the load call to make; the `tool_list_not_loaded` or `tool_list_loaded_this_turn` text |
| `{tool}` | the other four | the tool that was called |
| `{problems}` | `invalid_arguments` | the joined entries; empty when no problem can be named |
| `{message}` | all but `loaded` | the text recorded for the call: for `tool_error` what went wrong, for `invalid_arguments` an external command's own message or the `wrong_arguments` / `unknown_group` text, otherwise the matching `messages` entry |

- Every placeholder has a `_json` form (`{message_json}`): the text as a JSON
  string, quotes included. `{tool_names_json}`, `{groups_json}` and
  `{callable_tools_json}` are JSON arrays. In a JSON layout use these.
  `problem_template` has `{path}` and `{code}`.
- `{{word}}` is the literal text `{word}`.
- Checked when the config loads: unknown placeholders, a layout that looks like
  JSON but never is (a missing brace, `{message}` where `{message_json}` is
  needed), a JSON layout that a quote or line break in a value would break, and
  any custom text no template shows (for example `messages.unknown_tool` without
  `{message}` in `unknown_tool`). One JSON object per line is fine, and so is a
  sentence in quotes.
- A misspelt placeholder in `messages` is only a warning: the model sees it as
  written.
- Translating? `tool_list_not_loaded` and `tool_list_loaded_this_turn` are two
  texts for the same answer. If you change only the first, a tool whose group was
  loaded in the same step still gets the built-in English sentence.
- Scoring, projection, proofs and history use the recorded events and call
  statuses, never these texts. One check does read them: `final_text_grounded`
  accepts a value in the final reply when any text the model saw shows it, these
  answers included.

Example: `tool_loading_garden_watering_own_answers` (plain text).

## Checking calls with an application's own rules (operator opt-in)

By default scenario tools are simulated. To have an application check each
call, the person running the job points an external command at the tools:

```yaml
# executor.yaml (operator file, never part of a scenario)
external_tool_executor:
  argv: [python, path/to/checker.py]   # list; no shell is used
  timeout_seconds: 10
  max_output_bytes: 100000
  max_stderr_bytes: 16000
  cwd: path/to/app                     # optional
  tools: [watering_set_schedule]       # optional subset; default: every scenario tool
  env_passthrough: [MY_APP_CONFIG]     # variable names the command may see
  send_episode_id: true                # optional (default false): see below
```

- SynthChat: `python -m SynthChat.run generate ... --env-backend local --tool-executor-config executor.yaml`.
- env-GRPO: copy the mapping under `env_training.external_tool_executor` in the
  training config.
- With `send_episode_id: true` each request also carries `"episode_id"`: a random
  id, the same for every call of one episode (its history included) and new for
  every other episode, proof run or attempt. A command that keeps state can then
  give each one its own clean world. It is saved as
  `metadata.environment.episode_id` and left out of every judge, improver and
  model prompt. Nothing tells the command when an episode
  ends, so let it drop old state itself.

Only calls that pass the gate (tool loaded, arguments valid against the
scenario schema) reach the command; the loader never does. Each call starts the
command once and sends one JSON request on stdin:

```json
{"protocol": "synaptic-tool-call/v1", "tool": "watering_set_schedule",
 "arguments": {"bed": "bed-2", "time": "07:00", "minutes": 10},
 "group": "watering", "loaded_groups": ["watering"], "turn_index": 2}
```

The request is UTF-8. Half of a character in the model's arguments, as a text cut in
the middle of an emoji leaves it, is sent as its JSON escape (`\ud83d`). Not every
JSON reader takes that escape: Rust's `serde_json` refuses the whole request, .NET
Framework reads the half character as `�`, and Node reads it as it is but writes `�`
when it saves the text as UTF-8.

The command prints one JSON object: `{"status": "ok", "output": "..."}` or
`{"status": "error", "error": "...", "classification": "wrong_arguments"}`
(`classification` optional; it counts as a `wrong_arguments` event, otherwise
the issue code is `tool_loading.tool_error`). Errors are recoverable and shown
to the model, except that the built-in `tool_list` answer to a
`wrong_arguments` reply leaves the message out (show it with `{message}` in
your own `invalid_arguments` answer). A non-zero exit, timeout, oversized output or malformed reply
raises `ExternalToolExecutorError` and stops the job: it is never scored as the
model's mistake. A call never takes longer than `timeout_seconds` plus a fixed
2-second cleanup allowance. Each call should start, answer and exit: anything
the command leaves running is stopped when the call ends (its process group on
Linux and macOS, a Job Object on Windows), and the reply it wrote before
exiting is used. Where leftover processes cannot be stopped and still hold the
output pipes, the call fails instead of waiting. The child gets only a small platform baseline of environment
variables plus `env_passthrough`. Environment configs (scenario or generated)
that mention an executor are rejected. Example:
[garden_checker.py](../../../examples/tool_executor/garden_checker.py),
[executor.yaml](../../../examples/tool_executor/executor.yaml).

## Model-written environments

With `environment_mode: hybrid`, keep the tool catalogue in the scenario and let
the environment-generation model write the task part (for example
`tool_loading.expected_groups`, `assertions`). Generated blocks are deep-merged
and validated like hand-written ones. The `canonical_environment` structured
schema does not include `tool_loading`; use a free-form environment prompt for a
generated `tool_loading` block.

## Training data that matches env-GRPO

Project rollouts with the rollout transcript so SFT shows the model exactly the
text an env-GRPO rollout shows:

```bash
python SynthChat/scripts/project_rollout_datasets.py --input RUN.jsonl \
  --canonical-output canonical.jsonl --kto-output kto.jsonl --grpo-output grpo.jsonl \
  --sft-output sft.jsonl --sft-projection per_turn --sft-transcript rollout
```

Loading mistakes are not trained as targets. An episode can pass the
environment even when the model loaded the wrong group, loaded needlessly,
called a tool before loading it or used wrong arguments (those outcomes are
warnings or recoverable errors). Each assistant trace entry records its
turn's `tool_loading_events`, and the projection uses them:

- `--sft-projection per_turn` skips every turn with an event other than
  `load` as a target, keeping it as context in later rows so the model learns
  to recover. Use this for tool-loading data.
- `--sft-projection full` drops episodes that contain such a turn, because a
  full row may supervise every assistant turn depending on the trainer's mask.
- The summary reports `sft_tool_loading_mistake_turns_skipped` and
  `sft_tool_loading_episodes_dropped`. `--sft-keep-tool-loading-mistakes`
  turns this off. Episodes without tool loading are projected as before.

Mid-conversation episodes: the history is context in every row and never a
target. Per-turn rows and `--grpo-projection tool_turns` keep it; full SFT
rows, KTO rows and the default GRPO projection cannot keep it out of their
targets, so they drop the episode and the summary counts it
(`sft_history_episodes_dropped`, `kto_history_episodes_dropped`,
`grpo_history_episodes_dropped`). env-GRPO builds the prompt from the trace:
the history with earlier tool calls rendered as text, the same text SFT rows
show, then the new request. The rollout replays those tool calls through the
environment and stops with an error if a tool result in the prompt differs
from what the environment returns now.

Set the loop's `final_text_prompt`, `tool_result_format`,
`stop_on_environment_pass` and `require_final_text_after_pass` explicitly in
the scenario; env-GRPO falls back to these loop values when `env_training`
does not override them. Keep in-loop judge feedback hidden from the model
(`feedback_visible_to_model: false`), because GRPO rollouts have no judge
messages.
