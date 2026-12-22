"""Judge a scenario's answer with a rubric file.

The judge gives a reason and a score for each of the rubric's dimensions.
``shared.judge`` works out the total and the pass. A reply that lacks a
dimension, a reason or a real score gives no verdict: it is retried, and kept
either way.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from shared.judge import JudgeConfig, JudgeService, RubricDef
from shared.judge_attempts import failed_attempt

DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_TOKENS = 2048
DEFAULT_MAX_RETRIES = 3

# Added to the prompt of a rubric with ``guidance: true``.
GUIDANCE_INSTRUCTIONS = """\
Each item also has a `guidance` field. `reasoning` is your honest review, for a person to read. \
`guidance` is advice for an assistant that is about to do this job for the first time and knows \
nothing about this answer or your review.

- Leave `guidance` empty ("") for an item that is fine.
- Otherwise say in one or two short sentences what to take care of. Never mention this answer, a \
mistake, a review or a correction.
- Do not hand over the answer. Do not state a fact the assistant has not been shown, such as \
something only a tool result says: say where to look. Do not state a result it should work out \
itself, such as the correct total or the right choice: say what to check.

Good guidance: "Make sure the total covers every item on the list."
Bad guidance: "You left an item out, the total should be 57.\""""

_PLACEHOLDER = re.compile(r"\{([^\W\d]\w*)\}")


@dataclass
class RubricVerdict:
    """What a rubric judge decided. ``passed`` and ``score`` are None without a verdict."""

    rubric: Dict[str, Any]
    passed: Optional[bool] = None
    score: Optional[float] = None
    pass_threshold: Optional[float] = None
    # One {key, name, weight, reasoning, score} per dimension.
    per_dimension: List[Dict[str, Any]] = field(default_factory=list)
    failed_floors: List[str] = field(default_factory=list)
    raw_output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    latency_s: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Every reply that gave no verdict, also when a later one did.
    failed_attempts: List[Dict[str, Any]] = field(default_factory=list)

    # The episode loop reads these from any turn judge. A rubric scores; it
    # never steers the episode.
    feedback_to_model = None
    hard_failure = False
    should_stop = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "score": self.score,
            "pass_threshold": self.pass_threshold,
            "per_dimension": [dict(item) for item in self.per_dimension],
            "failed_floors": list(self.failed_floors),
            "rubric": dict(self.rubric),
            "raw_output": self.raw_output,
            "error": self.error,
            "latency_s": self.latency_s,
            "metadata": dict(self.metadata),
            "failed_attempts": [dict(item) for item in self.failed_attempts],
        }


def check_rubric(rubric: RubricDef, variables: Sequence[str]) -> None:
    """Raise ValueError when a rubric cannot judge, before any model is called."""
    JudgeService(None, JudgeConfig(strict=True)).check_strict(rubric)  # type: ignore[arg-type]
    variables = [*variables, "dimensions"]
    unknown = sorted(set(_PLACEHOLDER.findall(rubric.judge_prompt)) - set(variables))
    if unknown:
        raise ValueError(
            f"Rubric '{rubric.key}' judge_prompt uses {{{unknown[0]}}}, which this judge does not fill "
            f"(it fills: {', '.join(sorted(variables))})"
        )


def dimension_text(dimension: Mapping[str, Any]) -> str:
    """A dimension in the rubric's own words: its name, and its description when it has one."""
    name = str(dimension.get("name") or dimension["key"]).strip()
    description = str(dimension.get("description") or "").strip()
    return f"{name}: {description}" if description else name


class RubricJudge:
    """One rubric, asked of each client in turn until a reply can be scored."""

    def __init__(
        self,
        *,
        rubric: RubricDef,
        llm_clients: Sequence[Any],
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self.rubric = rubric
        self.llm_clients = list(llm_clients)
        self.max_retries = max_retries
        self.config = JudgeConfig(
            temperature=temperature, max_tokens=max_tokens, reasoning_effort=None, strict=True
        )

    def judge(self, template_vars: Mapping[str, str]) -> RubricVerdict:
        # One pass, so braces inside a transcript are never filled.
        listed = "\n".join(f"- {item['key']}: {dimension_text(item)}" for item in self.rubric.dimensions or [])
        values = {**template_vars, "dimensions": listed}
        prompt = _PLACEHOLDER.sub(lambda match: values.get(match.group(1), match.group(0)), self.rubric.judge_prompt)
        rubric = {key: getattr(self.rubric, key) for key in ("key", "name", "version", "sha256")}
        if self.rubric.guidance:
            instructions = GUIDANCE_INSTRUCTIONS if self.rubric.guidance is True else self.rubric.guidance.strip()
            prompt = f"{prompt.rstrip()}\n\n{instructions}"
            rubric["guidance_instructions_sha256"] = hashlib.sha256(instructions.encode("utf-8")).hexdigest()
        verdict = RubricVerdict(rubric=rubric, pass_threshold=self.rubric.pass_threshold)
        started_at = time.perf_counter()
        for client_index, client in enumerate(self.llm_clients):
            for attempt in range(1, self.max_retries + 1):
                result = JudgeService(client, self.config).judge(prompt, [self.rubric])
                verdict.latency_s = round(time.perf_counter() - started_at, 3)
                if result.error is not None:
                    # The first line only: clients add an excerpt of the reply below it.
                    verdict.error = f"No verdict: {result.error.splitlines()[0]}"
                    verdict.failed_attempts.append(
                        failed_attempt(
                            client,
                            client_index=client_index,
                            attempt=attempt,
                            error=result.error,
                            raw_reply=result.raw_output if result.raw_output is not None else result.raw_text,
                        )
                    )
                    continue
                score = result.scores[0]
                verdict.error = None
                verdict.passed = result.passed
                verdict.score = score.score
                verdict.per_dimension = list(score.per_dimension or [])
                verdict.failed_floors = list(score.failed_floors or [])
                verdict.raw_output = result.raw_output
                verdict.metadata = {
                    "client_index": client_index,
                    "attempt": attempt,
                    "provider": getattr(client, "provider_name", None),
                    "model": getattr(client, "model_name", None),
                }
                return verdict
        return verdict
