# Tool loading: mid-conversation starts and best-path scoring

Follows [episode-tool-loading-plan.md](episode-tool-loading-plan.md). That plan
covers episodes that start cold: the model has the loader and a few starting
tools, loads the group a task needs and then uses it. This plan adds two
things a deployed harness needs:

1. **Mid-conversation starts.** Real sessions are often part-way through a
   conversation, with some tool groups already loaded, when a new request
   arrives. The model should use what is already loaded, load only what is
   missing, and never reload a group.
2. **Best-path scoring.** Each scenario knows the most efficient way to finish
   from its start state. Episodes are scored on how close they came, including
   loading a group the model does not have yet.

Most training examples should still start cold, to teach finding the tools a
task needs. Mid-conversation examples are a smaller share.

## Where loaded tools appear

The default delivery (`tool_result`) already keeps the start of the prompt
fixed: the tool list never changes, and a group's schemas arrive at the end of
the conversation, in the loader's result. That is the placement that keeps a
prompt cache valid across a load, and env-GRPO trains it as one token-faithful
sequence. The text of the loader's result is a template
(`presentation.loaded_template`), so an application can match its own format
without code changes. Nothing in this plan changes delivery.

## Mid-conversation starts: `environment.history`

```yaml
environment:
  tool_loading: {...}
  history:
    - user: What is planted in bed-1 at the moment?
    - tool_calls:
        - {name: load_tool_group, arguments: {group: planting}}
    - tool_calls:
        - {name: planting_list_crops, arguments: {bed: bed-1}}
    - assistant: Bed-1 has tomato and basil.
```

Decisions:

- **Replay, not a "preloaded" flag.** With schemas delivered at the end of
  the conversation, the model only knows a loaded tool through an earlier
  loader result. A flag that marks groups as loaded without that result would
  show the model a state the deployed harness never produces. So the history
  is a short script that is replayed through the real environment
  (`EnvironmentSession.execute_history_response`) before the first live turn.
  Every tool result in the history, including the loaded schemas, is the one
  the environment returns, and the runtime and loaded groups end where the
  history leaves them.
- **Strict replay.** Each replayed turn must run without any issue. A call
  before its group is loaded, wrong arguments, an unknown name or a group
  loaded twice raises `EnvironmentHistoryError`. SynthChat parses the history
  before any model call, so a broken scenario fails at once.
- **History is never scored.** Replayed steps live in `history_steps`, apart
  from `steps`, `executed_tools` and `issues`. Their tool-loading events go to
  `history_events`, never into `counts`; history loads are not judged against
  `expected_groups`. Live turn numbering starts at 1. `tool_called`
  assertions, `max_steps`, `max_tool_steps` and stuck detection see live
  calls only. `group_loaded` checks state, so a group loaded in the history
  counts.
- **Placement.** The history goes after the system prompt and before the
  generated request, so the request reads as a follow-up. Scenario authors
  write the `user` prompt accordingly.

### Generation (SynthChat)

`run_environment_episode(history=...)` replays the steps through the session
and traces them with distinct kinds: `history_user`, `history_assistant`
(with the structured message in `raw`), `history_tool_feedback` and
`history_tool_context`. The teacher sees the history in its context, and the
first live turn's allowed tools already include the groups loaded earlier.

### SFT

History turns are context, never targets.

- Per-turn rows (`--sft-projection per_turn`) target only live assistant
  turns (`assistant_response`), so history assistant turns are never the
  final, supervised turn of a row. Both transcripts (`tool_role`, `rollout`)
  render history turns the same way as live ones.
- Full rows, KTO rows and the default GRPO projection cannot keep the
  history out of their targets (a full row may supervise every assistant
  turn; KTO and the default GRPO projection read the first user and
  assistant messages). They drop mid-conversation episodes and the summary
  counts them. `--grpo-projection tool_turns` keeps them, with the history in
  each prompt.

### env-GRPO

- The env dataset builds the prompt from the trace when it has history:
  system, history, new request. Earlier tool calls are rendered as text with
  the same renderer SFT rows use (`sanitize_messages_for_chat_template`), so
  the GRPO prompt and the SFT rows render to identical ids.
- At the start of a rollout, `replay_prompt_history` runs each earlier
  tool-call turn through the environment exactly as a live completion would
  run, and checks that the tool results that follow it in the prompt equal
  what the environment returns now. A mismatch (an edited prompt, a changed
  scenario, a non-deterministic external executor) raises instead of
  training on a prompt the environment disagrees with.
- The history is part of the prompt, so it is never sampled or trained.

## Best-path scoring: `tool_loading.best_path`

```yaml
tool_loading:
  expected_groups: [planting, watering]
  best_path: {tool_calls: 3}   # fewest live tool calls, loads included
```

When a scenario has `expected_groups` or `best_path`, the summary gains an
`efficiency` block:

| Field | Meaning |
|---|---|
| `required_loads` | `expected_groups` not loaded at the start |
| `missing_loads` | required groups never loaded |
| `extra_loads` | `wrong_group` + `needless_load` (reloading a group from the history is a needless load) |
| `blocked_calls` | calls that did not run: before load, wrong arguments, unknown names |
| `tool_calls`, `best_tool_calls` | live calls and the best path |
| `excess_tool_calls` | `max(0, tool_calls - best)` |
| `score` | 1.0 at or under the best path, else `best / tool_calls` |

The counts column for rewards (`event_counts`, the env-GRPO
`tool_loading_counts` column) adds `missing_load` and `excess_tool_calls`
next to the event kinds, so `rewards.tool_loading_penalties` can weight them
like any event. `rewards.tool_loading_penalty_cap` bounds the total
tool-loading deduction per episode: the outcome reward stays the main signal,
and small per-mistake penalties shape efficiency without outweighing it.
Judges see the block through `{tool_loading_json}`.

`best_path` is a number the scenario author states, not a search. It is the
fewest calls from the scenario's start state; for mid-conversation scenarios
that excludes loads the history already made.

## Scenario mix

Generation targets already set counts per scenario, so the mix is config:
[targets_tool_loading_mix_example.json](../../SynthChat/config/targets_tool_loading_mix_example.json)
asks for 7 cold-start and 3 mid-conversation examples. No new mechanism is
needed.

## Per-turn rows and loss weighting

Per-turn rows make some targets very short (a loader call is a few tokens).
If loss were averaged per row, those tokens would weigh far more than tokens
in long replies. With the pinned versions (transformers 4.57.1, TRL 0.24.0),
the SFT trainer passes `num_items_in_batch` to the loss, which sums token
losses and divides by the number of trainable tokens across the whole
optimizer step, including gradient accumulation. Each trainable token
therefore weighs the same whatever row it is in, and the repo does not
override `compute_loss` on the default SFT path. No change is needed. This
rests on how those library versions compute the loss and on the repo code,
not on a training run; a check that exercises the loss needs torch and is
left to a training environment.

## Tests

- `tests/environments/test_tool_loading_history.py`: history parsing and
  errors, replay and start state, history excluded from counts, live calls
  and assertions, strict replay failures, prompt replay and tampering,
  best-path config and efficiency.
- `tests/trainers/grpo/test_env_rollout_tool_loading_history.py`: SynthChat
  loop with a history; env-GRPO prompt from the trace; per-turn SFT rows
  render to exactly each GRPO prompt and supervise only the sampled ids, for
  both deliveries; a tool loaded in the history is callable on the first live
  turn; projections drop and count episodes they cannot represent; the reward
  cap.
- `tests/synthchat/test_tool_loading_generation.py`: the mid-conversation
  example through the LM Studio provider against a fake local server, and a
  malformed history failing before any model call.
