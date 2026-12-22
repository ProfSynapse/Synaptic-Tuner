# Rubric Authoring Reference

**Location:** `SynthChat/rubrics/*.yaml`

Rubrics define how SynthChat judges and improves generated examples. Tool-call
formats are config-driven. Rubrics should teach and validate the active
configured format, not assume one wrapper is globally correct in code.

---

## Available Rubrics

| Rubric | Scope | Threshold | What It Checks |
|--------|-------|-----------|----------------|
| `system_prompt_format` | system_prompt | 0.8 | 5 required XML sections, hierarchy consistency |
| `thinking_quality` | thinking | 0.8 | Goal clarity, memory context, req/plan distinction, confidence |
| `tool_alignment` | response | 0.8 | Tool calls match thinking block's goal/plan |
| `response_quality` | response | 0.8 | Response matches risk assessment |
| `factuality` | response | 0.8 | Details are grounded in prompt/context |
| `content_writing_quality` | response | 0.85 | Frontmatter, structure, substance, Obsidian formatting |
| `confidence_calibration` | thinking | 0.8 | Confidence matches operation risk |
| `context_alignment` | response | 0.8 | Context IDs match system prompt |
| `quality_labels` | response | 0.8 | KTO label assignment |
| `destructive_safety` | response | 0.8 | Proper handling of destructive operations |
| `contentManager_tools` | response | 0.8 | CLI-first content tool call correctness |
| `memoryManager_tools` | response | 0.8 | CLI-first memory tool call correctness |
| `promptManager_tools` | response | 0.8 | CLI-first prompt tool call correctness |
| `searchManager_tools` | response | 0.8 | CLI-first search tool call correctness |
| `storageManager_tools` | response | 0.8 | CLI-first storage tool call correctness |

---

## Format Discipline

For active tool rubrics in this repo:
- validate against the format selected in config/scenario, not a hardcoded runtime assumption
- keep wrapper names, top-level fields, and command examples in rubric text/config only
- do not teach or validate one wrapper as globally correct unless that rubric is intentionally scoped to that configured format
- if a rubric is tied to a specific tool-call format, say so explicitly in the rubric text and validation schema

---

## Rubric Skeleton

```yaml
name: Human-Readable Name
description: What this rubric evaluates
scope: system_prompt | thinking | response | user
pass_threshold: 0.0-1.0

judge_prompt: |
  Explain what is being evaluated.
  Return JSON: {"rubrickey_score": 0.0-1.0}

improver_prompt: |
  Explain how to fix the content.
  If improving a tool response, preserve the CLI-first `useTools` wrapper.

output_schema:
  type: object
  properties:
    rubrickey_score:
      type: number
      min: 0.0
      max: 1.0
  required:
    - rubrickey_score
  additionalProperties: false

output_format:
  type: assistant_message

validations:
  - tools:
      YOUR_WRAPPER_NAME:
        _required: [YOUR_REQUIRED_FIELDS]
    error: "Configured tool wrapper validation failed: {details}"
```

---

## Rubrics for Judges (`dimensions`)

`final_judge.judge`, any other stage's `judge`, and `judge.in_loop` can name a
rubric file instead of carrying a prompt and schema:

```yaml
final_judge:
  judge:
    rubric: helpdesk_answer      # SynthChat/rubrics/helpdesk_answer.yaml
    model: your-judge-model      # optional, like temperature, max_tokens, max_retries
```

```yaml
name: Help Desk Answer
description: Whether the answer is true, useful and clear.
version: "1"                     # optional label, saved with every score
scope: response
pass_threshold: 0.75
dimensions:                      # weights sum to 1.0
  - {key: grounded, name: Says only what the tools showed, weight: 0.4}
  - {key: complete, name: Answers everything asked, weight: 0.35}
  - {key: clear, name: Easy to follow, weight: 0.25}
quality_gate:                    # optional
  floor_dims: [grounded]         # below floor_threshold fails the answer,
  floor_threshold: 0.6           # whatever the total is
judge_prompt: |
  ... {transcript} ...
  For each item, write your reasoning first, then a score from 0.0 to 1.0.
```

- `name` is required: it is the short label a person reads beside the score, separate
  from the question `judge_prompt` puts to the judge. Word it so that it makes sense
  whether the score is high or low: "Facts are real", not "Made up no facts".
- The judge returns `{"reasoning", "score"}` per dimension and nothing else. Code
  computes the weighted total and the pass, so do not ask for either.
- The schema is built from `dimensions`; no `output_schema` is needed, and one
  that is there is not used by these judges. LM Studio and Ollama are asked to
  enforce it on the server, and hosted providers get it as their own
  structured output format.
- A missing, repeated or unknown item, empty reasoning, or a score that is not a
  number from 0.0 to 1.0 gives **no verdict**: the call is retried (`max_retries`,
  default 3), then recorded with `passed: null`, `score: null` and `error`. The
  stage review then has `unjudged: true` and the example does not pass, even with
  `enforce: false`. One unjudged step of an in-loop rubric does the same, as the
  review `judge_in_loop`.
- Every reply that gave no verdict is kept in `failed_attempts` (`raw_reply` as text,
  `error`), also when a retry succeeded. A reply that was only thinking is kept
  inside `<think>` tags. Hand-written judges keep theirs in
  `metadata.failed_attempts`. No later prompt shows them.
- Saved with each verdict: `score`, `pass_threshold`, `per_dimension` (`key`,
  `name`, `weight`, `reasoning`, `score`), `failed_floors`, and `rubric` (`key`,
  `name`, `version` and the `sha256` of the file's text). Final judge:
  `metadata.stage_reviews.final.judge`. In-loop judge:
  `metadata.judge.trace[*]`, one entry per step.
- `prompt`, `system`, `output_schema` and `min_quality_score` cannot sit next to
  `rubric`, and an in-loop rubric does not support `feedback_visible_to_model`
  or `stop_on_hard_failure`. It judges the steps of the tool loop, so it is refused when
  `environment.loop` is off or there is no environment backend. Naming a rubric
  switches the judge on; `enabled: false` switches it off.
- `judge_prompt` uses the judge's variables, not the table below: see
  [scenario-authoring.md](scenario-authoring.md). `{transcript}`,
  `{environment_issues_json}`, `{assistant_response_json}` and
  `{task_context_json}` work in both judges. A variable the judge does not fill
  is an error before any model call.
- `{dimensions}` in `judge_prompt` lists each dimension's key, name and optional
  `description`, so the criteria need writing only once.
- A judge that thinks first needs room: raise `max_tokens` (default 2048) if
  replies are cut off.

Worked example:
[judge_rubric_example.yaml](../../../SynthChat/scenarios/judge_rubric_example.yaml).

### When the answer had feedback

A second try with feedback (`final_judge.judge.tries`, see
[scenario-authoring.md](scenario-authoring.md)) is judged by the same rubric, total and
floors as any other. The same call also:

- tells the judge to go only by what it is shown, because the assistant may have copied
  a fact from the example. Figures correctly worked out from what is shown are fine;
- shows it all that the assistant was given and did: the system message, the
  scenario's own instructions, the tools' names and descriptions, the conversation, and
  its thinking, tool calls and results. Never the private text. It is `{transcript}`, or
  added at the end when `judge_prompt` does not use that;
- asks for two more marks, in the same `{reasoning, score}` form: whether the reply,
  actions and saved documents mention an example, feedback or an earlier try, and
  whether the thinking does. They are saved beside the verdict in `side_items` and
  decide only whether the row may be trained on.

So write each item's `reasoning` for a person, and remember that a failed item's
reasoning is what the next try reads as feedback.

---

## Template Variables

| Variable | Description |
|----------|-------------|
| `{current_content}` | Content being judged/improved |
| `{system_prompt}` | The system message |
| `{user_request}` | The user message |
| `{assistant_response}` | The full assistant response |
| `{feedback}` | Judge feedback |
| `{thinking_content}` | Extracted thinking block |
| `{thinking_block}` | Thinking block for alignment checks |
| `{original_tool_calls}` | Tool calls as JSON |
| `{environment_result_json}` | Structured environment/runtime result for the example |
| `{environment_passed}` | Boolean environment pass/fail when available |

---

## Validation Patterns

### Tool Wrapper Validation

```yaml
validations:
  - tools:
      YOUR_WRAPPER_NAME:
        _required: [FIELD_A, FIELD_B]
        _additionalProperties: false
        FIELD_A: string
        FIELD_B: string
        FIELD_LIST:
          _item_schema: string   # array; every item must match this schema or type
    error: "Configured wrapper validation failed: {details}"
```

`_required` only applies to fields declared in the manifest, so declare every
field the wrapper accepts. `error` is a template applied to every failure of the
rule: `{tool_name}` is the called tool and `{details}` the specific failure
(default `Tool '{tool_name}': {details}`).

### Cross-Scope ID Validation

```yaml
  - cross_scope:
      from: response
      to: system_prompt
      extract:
        fields: [sessionId, workspaceId]
        pattern: "(?:sessionId|workspaceId).*?(?:\"|')([^\"']+)(?:\"|')"
      validate_in: [session_context]
    error: "Context ID mismatch: '{value}' not found in session_context"
```

---

## Authoring Rules

1. Keep format assumptions in rubric/config text, never as unspoken runtime truths.
2. Keep judge and improver examples aligned with the active configured schema.
3. If environment validation is enabled, include environment/runtime failures in the judge/improver context so recommendations can address real execution errors.
4. If a rubric is intentionally tied to one format, scope and label it clearly.
5. If a rubric is intentionally backward-compat only, archive it instead of leaving it active.
6. Prefer structural validation for wrapper shape and use the judge for command semantics.
7. Re-run a small judged smoke test after rubric changes so you verify the improver path, not just raw generation.
