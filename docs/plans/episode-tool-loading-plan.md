# On-Demand Tool Loading in Practice Episodes

**Date:** 2026-12-18
**Status:** Implemented in two PRs (core loading; opt-in external tool executor)

## Goal

Today an episode's tools are fixed when its environment session starts. We want a
small model to learn a two-step habit:

1. See a few starting tools plus a short catalogue of tool groups (one line each).
2. Pick the group the task needs, call a loader tool, and then use the loaded
   tools correctly from the next turn.

The same mechanism has to drive SynthChat SFT data generation and multi-turn
env-GRPO rollouts, and both must show the model exactly the same text.

Everything is configuration. When the new config block is absent, nothing
changes.

## Where it lives

| Concern | Module |
|---|---|
| Config parsing, validation, per-session load state, call gating, rendering | `shared/environments/tool_loading.py` (new) |
| Session wiring (gate each call, commit loads after the turn) | `shared/environments/validator.py` |
| Gate hook in the executor (one optional keyword) | `shared/environments/tool_executor.py` |
| Step/result records for rewards and judges | `shared/environments/types.py` |
| SynthChat loop: appended context messages, per-turn callable tools | `shared/agentic_loop.py`, `SynthChat/agentic/episode.py`, `SynthChat/generator.py` |
| GRPO rollout: appended context messages, counts for rewards | `Trainers/grpo/src/env_rollout.py`, `Trainers/grpo/src/env_rewards.py` |
| SFT projection that matches the rollout transcript | `SynthChat/scripts/project_rollout_datasets.py` |
| External executor (PR 2) | `shared/environments/external_executor.py` (new) |

## Config (environment config, `tool_loading` block)

The block sits in a scenario's `environment:` mapping (or a generated
environment), so it reaches the SynthChat session and, through
`metadata.resolved_environment_config`, the GRPO rollout unchanged.

```yaml
environment:
  tool_loading:
    enabled: true
    loader:
      name: load_tool_group          # tool the model calls
      group_argument: group          # argument that names the group
      description: Load a tool group. Its tools can be called from your next turn.
      allow_multiple: false          # true: the argument may also be a list
      extra_parameters: {}           # optional extra JSON-schema properties
    starting_tools: [garden_list_beds]
    groups:
      watering:
        description: Read and change watering schedules.
        tools: [watering_get_schedule, watering_set_schedule]
    tools:                           # scenario-supplied schemas
      watering_set_schedule:
        description: Set a bed's watering schedule.
        parameters: {type: object, properties: {...}, required: [...]}
        simulated_output: "Schedule saved."   # optional canned result
        action: simulate                       # optional runtime action hint
    expected_groups: [watering]      # optional; enables wrong-group / needless-load scoring
    presentation:                    # all optional; defaults shown in docs
      delivery: tool_result          # or: message
      schema_style: openai           # or: plain
      json_layout: lines             # or: array, indented
      catalogue_template: ...
      loaded_template: ...
      loaded_ack_template: ...       # loader result when delivery=message
      loaded_message_template: ...   # appended user message when delivery=message
      messages: {call_before_load: ..., unknown_tool: ..., ...}
```

Validation fails fast with a message naming the bad key: unknown groups in
`expected_groups`, a group tool without a schema, a starting tool that is
also in a group, the loader name colliding with a tool, unknown keys anywhere
in the block. A tool may belong to several groups; loading a second group that
lists it adds no duplicate, and a not-loaded answer names the first group.

A third delivery, `tool_list`, puts loaded tools into the request's real tool
list instead of any message (see the skill reference). SynthChat generation
and per-turn SFT support it; env-GRPO refuses it for now
(`tool-list-delivery-grpo-design.md`).

The block may not carry executor settings. Any `external_executor`-like key is
rejected so generated or model-written scenario content cannot turn on command
execution (see PR 2).

## Runtime semantics

* Callable at the start: the loader and `starting_tools`.
* A valid loader call answers with the group's real schemas (rendered by the
  presentation templates) and marks the group as pending. Pending groups are
  committed after the whole assistant turn has executed, so loaded tools are
  callable from the **next** turn, in that session only.
* Calling a tool that is not callable returns a recoverable error that names the
  fix (for example: call `load_tool_group` with `{"group": "watering"}` first,
  then call the tool on your next turn).
* Arguments of scenario-supplied tools (and of the loader) are validated with
  JSON Schema before anything runs.
* Loaded tools run through the existing executor path: an `action` hint maps
  them onto runtime file actions, otherwise they are simulated (with
  `simulated_output` if given). PR 2 adds an operator-enabled external command.

### Recorded outcomes

Every outcome becomes both an `EnvironmentIssue` with a stable code
(recoverable, so the episode can continue) and a structured event:

| Kind | When |
|---|---|
| `wrong_group` | the loaded group is not in `expected_groups` (only when configured) |
| `needless_load` | the group was already loaded, all of its tools were already callable, or `expected_groups` is `[]` |
| `call_before_load` | the tool belongs to a group that is not loaded yet (including one loaded in the same turn) |
| `wrong_arguments` | arguments fail the tool's (or loader's) schema |
| `unknown_group` | the loader named a group that does not exist |
| `unknown_tool` | the tool is in no group and not a starting tool |
| `load` | a successful, first load of a group (not an error) |

Results expose them in three places:

* `EnvironmentStepResult.tool_loading_events` (per turn; shown to in-loop judges
  through `environment_step_json`, plus a `tool_loading_json` template variable).
* `EnvironmentValidationResult.tool_loading`: `loaded_groups`, `expected_groups`,
  `counts` per kind, and all events. It lands in SynthChat row metadata.
* GRPO rollouts return a `tool_loading_counts` column, and
  `rewards.tool_loading_penalties` (kind → penalty) subtracts per event.

The fields only appear when tool loading is enabled, so existing records are
byte-identical.

## Same text for SFT and GRPO

The loader result travels inside the normal tool-results message
(`format_tool_results_message`), appended as a user message in both loops, so
newly loaded schemas never touch an earlier system prompt or tool list and the
GRPO prompt keeps extending (`env_rollout` requires this). With
`delivery: message` the schemas go into one extra user message appended right
after the tool results, again in both loops.

The catalogue is rendered once and exposed as the `{tool_catalogue}` template
variable for the system prompt. Generation fails the example with a clear stage
failure if the system prompt does not contain it.

Two gaps in the existing SFT projection would make SFT text differ from GRPO:
tool results were re-tagged as `tool` messages and prefixed with
`tool_result:`, and the final-text request was dropped. A new projection option
`--sft-transcript rollout` emits exactly the rollout messages: tool results and
tool context as the same user messages, the final-text request kept, and only
teacher scaffolding (judge and validation feedback) dropped. The default stays
`tool_role`, so existing projections do not change. Combined with
`--sft-projection per_turn`, every assistant turn becomes the single trained
target of one row, which matches GRPO's mask (only sampled assistant tokens are
trained).

Loading mistakes are never SFT targets. They can sit in an episode that still
passes (warnings and recovered errors), so the loop records each turn's
tool-loading events on its assistant trace entry. `per_turn` skips mistaken
turns as targets but keeps them as context; `full` drops such episodes. An
opt-out flag keeps them, and the summary reports the counts.

GRPO also now falls back to the scenario's `loop.tool_result_format` when
`env_training.tool_result_format` is unset, so both sides render tool results
the same way.

Token identity holds for chat templates that render conversation history
prefix-stably. Templates that strip earlier reasoning blocks differ between a
whole-conversation SFT render and a GRPO rollout for reasons unrelated to tool
loading; the GRPO side already documents that.

## SynthChat teacher

Each turn's structured-generation prompt lists only the tools callable at that
point (loader, starting tools, loaded groups), so the teacher has to load before
use. Allowed tools for user-stage review stay as before.

## PR 2: external tool executor (opt-in)

Purpose: let an application check calls against its own rules. A scenario
supplies its tools' schemas (above); the person running generation or training
supplies a command that receives each call and returns the result.

* **Opt-in only by the operator.** SynthChat: `--tool-executor-config <yaml>`.
  GRPO: `env_training.external_tool_executor` in the training config. Never read
  from scenario or generated environment content; such keys are rejected.
* **No shell.** `argv` is a list. The call travels as one JSON object on stdin;
  model-produced data never reaches the command line.
* **Limits.** Wall-clock timeout, stdout and stderr byte caps, bounded error
  text. The whole call, including cleanup, ends within the timeout plus a fixed
  2-second allowance, even when the command leaves processes running.
* **Leftover processes.** Everything the command starts is stopped when the call
  ends. POSIX: the command leads its own process group, its exit is detected
  without reaping it (Linux `waitid(WNOWAIT)`, macOS kqueue), and the group is
  signalled only while the leader is unreaped, so a reused group id is never
  signalled. Windows: a kill-on-close Job Object, which also reaches children
  of a parent that has already exited. A clean exit with leftovers returns the
  reply written before exit; if leftovers cannot be stopped and still hold the
  pipes, the call fails.
* **Protocol.** Request `{"protocol": "synaptic-tool-call/v1", "tool", "arguments",
  "group", "loaded_groups"}`; response `{"status": "ok"|"error", "output",
  "error", "classification"}`. `classification: wrong_arguments` lets the
  application's own rules feed the same counts.
* **Failures are loud.** Non-zero exit, timeout, oversize or malformed output
  raise `ExternalToolExecutorError` with the reason and a bounded stderr tail.
  The episode stops; it is never silently scored as the model's fault.
* **Portable.** `subprocess.Popen` with reader threads (no `select` on pipes),
  works on Windows, macOS and Linux.

## Scenario authoring with a local model

The scenario-writing model (served by LM Studio) writes environments through the
existing `environment_generation` stage. `tool_loading` is plain JSON, so a
generated environment may carry it; validation rejects malformed blocks and any
executor settings. Findings about the LM Studio provider are recorded in the PR.

## Testing

* Unit tests per behaviour in `tests/environments/test_tool_loading.py`.
* Scripted episode (load, then use) through the shared agentic loop and through
  `SynthChatGenerator.generate_single` against a fake OpenAI-compatible server
  using the LM Studio provider.
* GRPO rollout across a load: prompts extend, mask is 1 only on sampled ids, and
  each per-turn SFT row's prompt render equals the GRPO prompt for that turn.
* External executor tests with small Python child processes (timeout, crash,
  oversize, malformed JSON, Windows-safe argv).
