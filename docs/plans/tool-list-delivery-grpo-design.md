# env-GRPO for `delivery: tool_list` (design, not implemented)

**Date:** 2026-12-19
**Status:** Proposed. env-GRPO currently refuses `tool_list` episodes with a clear
error; SynthChat generation and SFT support them.

## Why the current rollout cannot train it

`tool_list` delivery puts the tools in the request's tool list. Chat templates
render that list at the very top of the prompt (inside or before the system
turn). After a load the list grows, so the prompt for the next turn does not
start with the previous prompt plus the sampled completion:

```
turn 1 prompt: [system + tools A][user]                      -> completion c1 (load)
turn 2 prompt: [system + tools A+B][user][c1][tool result]   -> completion c2
```

`Trainers/grpo/src/env_rollout.py` builds one episode as one token sequence:
`prompt(t+1) = prompt(t) + completion(t) + suffix(t)`, checked by
`_find_prefix_mismatches`, with `env_mask` marking sampled ids. TRL's
`rollout_func` returns exactly one row per prompt and groups rows by position
to compute group-relative advantages. A load breaks the append-only property,
so the existing path would truncate the episode at the load (the prefix check
already does this) and never train the turns that use the loaded tools.

## Options considered

1. **Render the final tool list from the start.** Rejected: the model would
   see tools it has not loaded and learn that loading is unnecessary.
2. **Move loaded schemas into appended messages during GRPO only.** Rejected:
   GRPO would train on a different text than SFT and the application.
3. **Split each episode into segments at every load (proposed).**

## Proposed design: segments that share the episode's reward

A segment is a maximal run of turns with the same tool list.

**Rollout.** Within a segment, prompts stay prefix-stable as today. At a load
boundary, the next prompt is a fresh chat-template render of the whole
conversation so far with the new tool list (the same render SFT uses for that
turn). Generation conditions on exactly that render, so every sampled id is
still conditioned on what the model actually saw.

**Per-segment row.** `prompt_ids` = the segment's first render; `completion_ids`
= the segment's sampled turns interleaved with context ids; `env_mask` = 1 on
sampled ids only; `logprobs` aligned as today. Earlier segments' turns appear
only inside later prompts (never trained twice).

**Reward and advantage.** The episode is scored once. Its group-relative
advantage (computed over the `num_generations` episodes of one prompt) is
broadcast to all of its segments. Loss normalisation should be per episode
(divide each segment's token loss by the episode's total sampled tokens), so
episodes with more loads do not weigh more.

**Trainer changes.** TRL's `rollout_func` contract cannot return a variable
number of rows per prompt. This needs a `GRPOTrainer` subclass (the repo
already builds one in `build_grpo_trainer_class`) that:

- receives episodes from the rollout with a list of segments each;
- computes rewards and advantages per episode, as now;
- expands episodes into segment rows after advantage computation, carrying
  `advantage`, `env_mask`, old logprobs and an episode id;
- pads the expanded batch and normalises loss per episode.

The reference/old-policy logprob passes run on the expanded rows, so the
change is confined to generation output shaping and the loss weighting.

**Checks to add.** A prefix check within each segment (as today); at each
boundary, a check that the fresh render equals the SFT render of that turn
(shared code with the SFT materializer); tests with the Qwen3.5-style fixture
template showing each segment's prompt lists exactly the tools in force.

## Effort and risk

Medium to large: rollout changes (segment bookkeeping, fresh render at loads),
a trainer subclass touching batching and loss normalisation, and GPU
qualification against the pinned TRL version. Version drift in TRL's GRPO
internals is the main risk; pin and test against the exact version used by
the env-GRPO recipe.

## Until then

Use `tool_list` for SynthChat generation and per-turn SFT. For env-GRPO on
tool-loading tasks, use `delivery: tool_result` or `message`, which keep
prompts append-only.
