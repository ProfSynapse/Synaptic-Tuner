# Rollout Projection & Dataset Curation Reference

The [rollout dataset projector](../../../SynthChat/scripts/project_rollout_datasets.py) turns saved environment-rollout artifacts into training datasets. It always writes canonical, KTO, and GRPO outputs, and can optionally write a full multi-turn SFT output. A config-driven filter engine lets you curate which rollouts reach each projection target.

A rollout is a **quality positive** when its environment passed and nothing in its generation failed: no stage in `metadata.labels.filter.stage_failures`, and no failed review in `metadata.stage_reviews`. `generate` also writes examples that failed. One that failed for any reason, such as a reply cut off at the token limit on its last step, is in no SFT, GRPO or DPO output and is no KTO positive. The summary counts them as `failed_examples`, so fewer rows than examples has a reason.

An earlier projector only looked at the environment and the reviews, so files it wrote can hold rows from failed examples. [find_failed_example_rows.py](../../../SynthChat/scripts/find_failed_example_rows.py) lists them: `python SynthChat/scripts/find_failed_example_rows.py --rollouts run.jsonl --export sft.jsonl --export grpo.jsonl`. `--rollouts` takes the files `generate` wrote, or the canonical output. Without them it can only list rows whose last thought stops in the middle of a sentence, which is a hint and no proof. Rows are named after their input file, so it refuses two `--rollouts` files with the same name; check them one at a time. It can't check a canonical output that was made from two inputs with the same file name.

A row that holds half of a character is left out of the SFT, GRPO, DPO and KTO files. A text cut in the middle of an emoji ends in half of a character (`\ud83d` in JSON), and one such row makes the whole file unreadable for `datasets`. The row is refused and not repaired: a `�` in its place would become something the model learns to write, or a prompt the model never saw. The summary names each row under `left_out_with_half_a_character`, by output. The finder script lists such rows in a file an earlier projector wrote, as `rows_with_half_a_character`.

The search also reads JSON that a row keeps as text, such as tool arguments: an object, a list, or one JSON string in quotes. There the half character is a backslash and letters, and `datasets` loads the file, but the tokenizer stops once a trainer reads the arguments. The search is cautious. It also leaves out a row where a message or tool result is itself JSON with the escape in it, and one where the escape is two or more JSON levels down, though those would tokenize.

The canonical output keeps every example as it was made, also one with half of a character: written as an escape, it could not be told from text that really says `\ud83d`. The summary names those examples under `canonical_half_characters`, and says with `stops_datasets_from_loading_the_file` whether a half character stops `datasets` from loading that file. It does when it is in plain text or in arguments kept as an object. `false` says nothing about other reasons why `datasets` may refuse a file.

This reference covers three things:

1. The generic, config-driven **rollout-filter engine** (`--filter-config`)
2. **Full-trajectory SFT projection** (`--sft-output`)
3. **Data-recipe guidance** heuristics for planning generation runs

---

## 1. Generic Rollout-Filter Engine

The projector accepts `--filter-config <yaml>` pointing at a YAML file with a `projection.filters` list. The engine lives in the [generic rollout filter module](../../../shared/validation/rollout_filters.py) and filters arbitrary record dictionaries on any field via dot-path. It knows nothing about "turns" or "tools" specifically.

**Default OFF.** An empty or absent `--filter-config` is a no-op: every record passes for every target. You opt into filtering by supplying a config.

### YAML shape

```yaml
projection:
  filters:
    - field: metadata.environment.episode_trace.total_turns   # dot-path into the record
      op: gte
      value: 5
      applies_to: [grpo, kto_positive]   # optional; default = sft, grpo, kto_positive (NOT kto_negative)
      on_missing: keep                   # keep (default) | drop
```

- `field` — dot-path addressed into the rollout record as-is (top-level keys include `metadata`, so e.g. `metadata.environment.episode_trace.total_turns`).
- `op` — comparison operator (see below).
- `value` — the comparison operand. `in`/`not_in` take a list; `exists`/`missing` ignore it.
- `applies_to` — optional list of targets this filter applies to. When omitted, it applies to the **default target set** (see below).
- `on_missing` — `keep` (default) or `drop`; decides the verdict when the addressed field is absent.

### Operators

`eq, ne, gt, gte, lt, lte, in, not_in, exists, missing`

- `in` / `not_in` take a **list** value (membership test).
- `exists` / `missing` test field presence and ignore `value`.
- Spec validation is eager and fail-closed: an unknown `op`, bad `on_missing`, or a missing required key raises at load time rather than being silently ignored.

### Targets

`sft, grpo, kto_positive, kto_negative, dpo`

The **default target set** when `applies_to` is omitted is `sft, grpo, kto_positive, dpo`. Hard negatives (`kto_negative`) are **NEVER** filtered unless `kto_negative` is explicitly listed in `applies_to`. This is deliberate: quality filters that drop short or low-scoring rollouts should never silently discard your hard-negative training signal.

### `on_missing` semantics

Records that lack the addressed field **pass through by default** (`on_missing: keep`). Set `on_missing: drop` to exclude records missing the field. There is no silent data loss either way — the choice is explicit per filter.

### AND semantics + drop breakdown

Within a target, all applicable filters must match (logical AND) for a record to pass. When filters are active, the run summary (the JSON the projector prints) includes a `filter_stats` block with a per-target / per-filter drop breakdown so you can see exactly how many records each filter removed.

### Worked examples

**(a) Keep only multi-step trajectories** (applies to the default set: sft, grpo, kto_positive; negatives untouched):

```yaml
projection:
  filters:
    - field: metadata.environment.episode_trace.total_turns
      op: gte
      value: 5
```

**(b) Scope a quality-score floor to SFT only** (KTO/GRPO targets unaffected):

```yaml
projection:
  filters:
    - field: metadata.stage_reviews.final.judge.score
      op: gte
      value: 0.8
      applies_to: [sft]
      on_missing: drop          # SFT rows without a judge score are excluded
```

**(c) Explicitly filter a stop_reason on hard negatives** (opt-in; this is the only way kto_negative is filtered):

```yaml
projection:
  filters:
    - field: metadata.environment.episode_trace.stop_reason
      op: ne
      value: max_tool_steps_exceeded
      applies_to: [kto_negative]
      on_missing: drop
```

---

## Second tries (`final_judge.judge.tries`)

A retry that passed is projected as if it had been the first try: the original
conversation and the new answer, with no failed answer, feedback or other sign of a
retry. Its row's `metadata.try` keeps `id`, `number` and `previous_id`.

- **Failed tries** are in no training export, and the summary counts them in
  `failed_tries_left_out`. `--include-failed-tries` lets them into the KTO export,
  under the same rules as any other rollout; a failed try that had feedback may mention
  it. The canonical output still holds whole records, `metadata.tries` included, so it
  is not training data.
- **Right answers that mention their feedback** are left out: the reply, an action, a
  saved document or the thinking refers to the example, the feedback or an earlier
  try, or the judge did not say. The judge settles this when it judges the answer (see
  [scenario-authoring.md](scenario-authoring.md)); `left_out_of_training` in the
  summary names each row and why.
- **Preference pairs** (`--dpo-output`) are never made from a try that had feedback. A
  proposal the reviewer replaced is in no transcript, so nobody checked whether it
  mentions the feedback.
- **The interactions log** (`logging.save_interactions`, training data for judges and
  improvers) leaves out every try that had feedback.
- **Unjudged rollouts** give no KTO row, positive or negative, with or without tries: a
  judge was asked and its reply could not be read, or one of `final_judge.checks` could
  not run. An answer that a check did fail counts as failed, whatever the judge said.
- **Interrupted examples** have no row in the output until `generate --resume-tries`
  finishes them, so there is nothing to export. The `<output>.tries.ndjson` file that
  holds their finished tries is not an input for this script; it gives no rows.

---

## 2. Full-Trajectory SFT Projection (`--sft-output`)

The projector has an **optional** `--sft-output <path>`. When provided, each quality-positive rollout is projected into a single FULL multi-turn SFT row:

```json
{
  "conversations": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": null, "tool_calls": [...]},
    {"role": "tool", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "label": true,
  "total_turns": 5
}
```

Behavior:

- It only projects **quality positives** — failed/negative rollouts are skipped for this output.
- It reconstructs the **whole episode** from `conversation_trace`, dropping the `judge_feedback`, `validation_feedback`, and `final_text_request` scaffolding turns (these are environment scaffolding, not training signal).
- Tool results become `tool`-role messages on disk; assistant tool-call turns carry `tool_calls`.
- Schema: [SFT projection schema](../../../Datasets/environment_rollouts/sft_projection.schema.json).

### Per-turn SFT (`--sft-projection per_turn`)

The SFT loss mask trains only the final assistant turn of each row. With
`--sft-projection per_turn`, each quality-positive rollout becomes one row per
assistant turn, ending at that turn, so every accepted turn is supervised.
Turns listed in `metadata.environment.harness_review.reviewer_voice_turns`
are skipped. Rows carry `metadata.turn_index`. Use `metadata.seed_id` as the
validation group key so an episode's turns stay together.

### Rollout transcript (`--sft-transcript rollout`)

The default `--sft-transcript tool_role` re-tags tool results as `tool`
messages (rendered with a `tool_result:` prefix at template time) and drops
the final-text request. An env-GRPO rollout shows neither of those. With
`--sft-transcript rollout`, rows copy the messages exactly as the environment
loop showed them: tool results, environment context messages (for example
loaded tool schemas, trace kind `tool_context`) and the final-text request as
the same user messages. Judge feedback, validation feedback and assistant
turns that failed validation are dropped. Combined with
`--sft-projection per_turn`, each row's prompt renders to the same tokens a
GRPO rollout conditions on for that turn (for chat templates that render
history prefix-stably), and only the assistant reply is trained. Rows carry
`metadata.transcript: rollout`. See [tool-loading.md](tool-loading.md).

For tool-loading episodes, turns that made a loading mistake are never SFT
targets: `per_turn` skips them as targets (keeping them as context), `full`
drops the episode. `--sft-keep-tool-loading-mistakes` disables this; the
summary reports the counts. Other episodes are unaffected.

Episodes generated with tool-loading `delivery: tool_list` are projected as
native messages (`tool_calls`, `tool` messages with `tool_call_id`) and each
per-turn row gets a `tools` column: JSON text holding exactly the tool list in
force at that row's target turn. `full` drops such episodes when the list
changed during the episode and reports `sft_tool_list_episodes_dropped`.

Mid-conversation episodes (scripted earlier turns in `environment.history`,
traced as `history_*`) keep the history as context and never train it:
`per_turn` SFT rows and `--grpo-projection tool_turns` keep the episode;
`full` SFT rows, KTO rows and the default GRPO projection drop it and the
summary counts `sft_history_episodes_dropped`, `kto_history_episodes_dropped`
and `grpo_history_episodes_dropped`.

Episodes whose teacher's reasoning was captured (native teacher, tool_list):
`per_turn` rows keep only the target step's `reasoning_content` and apply
`--sft-reasoning-required`, `--sft-reasoning-max-tokens` and
`--sft-reasoning-leak-pattern`; `--sft-include-earlier-reasoning` keeps
earlier steps' reasoning. See [tool-loading.md](tool-loading.md).

### DPO pairs from harness review (`--dpo-output`)

For rollouts collected with `harness_review`, each REPLACE decision becomes a
pair: `prompt` is the transcript before that turn, `chosen` is the executed
correction, and `rejected` is the student's proposal. Pairs are taken only
from quality-positive rollouts. Reviewer-voice turns and empty proposals are
skipped. Metadata records `turn_index`, `structural_replacement`,
`components_used` and `review_reason`. The `dpo` filter target applies.

### Chat-template behavior

The [SFT preprocessor](../../../shared/sft_preprocessing.py) renders the `tool` role to **text** (re-tagged consistent with how the environment presents tool output to the model) at template time. Consequences:

- **Existing single-turn SFT data is unaffected** — rows that use only system/user/assistant roles template identically to before.
- **Multi-turn rows template into a coherent transcript** — the on-disk `tool` role is rendered into the house ChatML-style text so a chat template that only understands system/user/assistant still produces a sensible transcript.
- The on-disk `tool` role is **preserved for auditing** — only the template-time rendering flattens it to text; the saved JSONL keeps the structured `tool` messages.

### Full invocation example (all four outputs + filter config)

```bash
python SynthChat/scripts/project_rollout_datasets.py \
  --input Datasets/environment_rollouts/run_a.jsonl \
  --input Datasets/environment_rollouts/run_b.jsonl \
  --canonical-output Datasets/environment_rollouts/canonical.jsonl \
  --kto-output Datasets/environment_rollouts/kto.jsonl \
  --grpo-output Datasets/environment_rollouts/grpo.jsonl \
  --sft-output Datasets/environment_rollouts/sft.jsonl \
  --filter-config configs/projection/keep_multistep.yaml
```

**Omitting `--sft-output` keeps the original 3-output behavior** (canonical/KTO/GRPO only). `--filter-config` is independent and optional in either mode.

### Flywheel staging filters

The same generic filter engine (section 1) is wired into the flywheel `DatasetStager` in the [flywheel stager module](../../../shared/flywheel/stager.py), so you can declaratively filter which inference logs get staged into SFT/KTO/GRPO training sets. It is the **same engine, different field namespace**: flywheel filters evaluate against an inference-log record, not an environment rollout.

**Filter view (the dot-path namespace).** Each record is exposed as a "filter view" dict with two layers:

- **Record fields at the top level** (from `InferenceLogRecord`): `log_id`, `timestamp`, `model_id`, `adapter_name`, `temperature`, `max_tokens`, `tools_requested`, `finish_reason`, `prompt_tokens`, `completion_tokens`, `latency_ms`, `fitness_score`, `is_valid`, `tag`, `dataset_version`, `source_file`, `line_number`, `tenant_id`.
- **Parsed log content under a `content.` prefix**: e.g. `content.messages`, `content.response_content`, `content.tool_calls`, `content.completion_token_ids`.

So a researcher can write `field: fitness_score` (record field) or `field: content.response_content` (transcript). For records read from the catalog index, prefer the `content.*` view for transcript data — only index-backed fields are populated at the top level.

**Config key.** Filters live under the top-level `filters:` key of the flywheel config YAML (loaded into `FlywheelConfig.filters`), using the same spec shape as section 1:

```yaml
# configs/flywheel/<your>.yaml
filters:
  - field: fitness_score
    op: gte
    value: 0.85
```

Empty/absent `filters:` is a no-op — default staging behavior is unchanged.

**Default targets.** The stager's targets are `sft`, `kto_positive`, `kto_negative`, `grpo`. The **default target set** (when `applies_to` is omitted) is `sft, kto_positive, grpo` — it **excludes `kto_negative`**, matching the projector convention: quality filters must not silently drop hard negatives unless a researcher explicitly lists `kto_negative` in `applies_to`. KTO interleaving (per `KTO_TRAINING_REFERENCE.md`) is preserved — filtering happens before the positive/negative lists are built. The applied filter specs and a per-target drop breakdown are recorded in the staged `DatasetVersion.filter_criteria` (keys `staging_filters` and `staging_filter_stats`).

---

## 3. Data-Recipe Guidance

Heuristics for planning generation runs, drawn from OpenThoughts-Agent (arXiv 2606.24855). These are **planning heuristics, NOT codified behavior** in this repo — use them to decide what to generate, not as automatic pipeline steps.

- **Task source is the highest-leverage knob.** Swapping/mixing task sources (scenarios) swings results the most. Prefer mixing the top ~4 task sources over over-specializing on a single one; adding many weak sources hurts.
- **Strongest model ≠ best teacher.** Before committing a big generation run, run a small teacher bake-off across candidate generation models. The SOTA benchmark model is often NOT the best teacher (~5pp swings observed). Use the per-stage model split in scenario YAML to test generation models cheaply.
- **Difficulty ≈ teacher response length.** When selecting which tasks to keep, prefer tasks where a strong model produces longer responses — a free difficulty proxy worth roughly +3pp. Do **NOT** use embedding-diversity to filter which tasks to keep; in the paper it underperformed random selection.
- **Keep multi-step trajectories.** Longer agentic trajectories (e.g. `total_turns >= 5`) are higher-quality SFT signal even at a matched token budget. Enforce it with the `total_turns` filter from section 1.
  - **Caveat for THIS repo:** today's scenarios are mostly single-step (turn counts cluster at 1-3), so the real lever is **authoring genuinely multi-step tasks first** — the filter only helps once such data actually exists.
- **Augmentation caution.** LLM task-hardening/constraining rewriting was within noise. What scales past the upsampling plateau is **expanding surface forms (paraphrases) of GOOD sources**, not making tasks artificially harder.

## 4. Validation Split Group Keys

Projected rows are near-duplicates of each other whenever they come from one
scenario template, one shared environment seed, or several turns of one
episode. A random row-level validation split then leaks. When a trainer runs
with `split_dataset: true`, set `dataset.validation_group_key` to a dot-path
that the rows actually carry (the loaders fail loudly on a missing value):

| Rows | Key | Keeps together |
|------|-----|----------------|
| Canonical rollouts from `generate` | `metadata.scenario` | One scenario template |
| Canonical rollouts | `metadata.environment_seed.seed_id` | One shared seed fixture (several scenarios) |
| KTO / SFT / GRPO projections | `scenario_id` | One scenario template |
| Per-turn projections | `metadata.seed_id` | All turn rows of an episode and its seed |

`source_example_id` is unique per projected row (it includes the turn index), so
it is not a group key. Before evaluating, run `python tuner.py check-contamination`
against the generated data to confirm no eval prompt was reproduced (see the
`evaluation` skill).

