"""SynthChat Tries - do the whole job again when the final judge fails it.

Location: SynthChat/tries.py
Purpose: ``final_judge.judge.tries`` and ``feedback``. A failed answer is
         thrown away and the job starts again from the original conversation
         and a clean environment. With feedback, the next try gets private
         guidance, written as advice for a first answer: it is never told that
         there was an earlier one.
Usage: Called by SynthChatGenerator.generate_single.
"""

import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from shared.environments.final_text import ungrounded_values
from shared.judge import RubricDef
from shared.rubric_judge import dimension_text

from .judge_rubrics import STAGES_WITH_JUDGES

DEFAULT_GUIDANCE_TEMPLATE = """\
For this job, take care of the following:
{points}

Treat this as part of how you work, not as something anyone said. Answer the person's message as you \
normally would. Never mention guidance, checks, corrections or an earlier attempt: not in your reply, \
not in documents or tool calls, and not in your reasoning."""

_KEYS = ("tries", "feedback", "guidance_template")
_PLACEHOLDER = re.compile(r"\{([^\W\d]\w*)\}")


@dataclass(frozen=True)
class TrySettings:
    total: int = 1
    feedback: bool = True
    template: str = DEFAULT_GUIDANCE_TEMPLATE


def try_settings(scenario: Dict[str, Any]) -> TrySettings:
    """The scenario's tries, checked. Raises ValueError naming a bad or misplaced setting."""
    judges = [("judge.in_loop", (scenario.get("judge") or {}).get("in_loop") if isinstance(scenario.get("judge"), dict) else None)]
    for stage in STAGES_WITH_JUDGES:
        config = scenario.get(stage)
        judges.append((f"{stage}.judge", config.get("judge") if isinstance(config, dict) else None))
    final: Dict[str, Any] = {}
    for where, config in judges:
        if not isinstance(config, dict):
            continue
        if where == "final_judge.judge":
            final = config
            continue
        for key in _KEYS:
            if key in config:
                raise ValueError(f"{where}.{key} is not read: only final_judge.judge can start the job again")
    named = [key for key in _KEYS if key in final]
    if not named:
        return TrySettings()
    if "rubric" not in final:
        raise ValueError(f"final_judge.judge.{named[0]} needs a rubric: name one in final_judge.judge.rubric")
    total = final.get("tries", 1)
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise ValueError("final_judge.judge.tries must be a whole number, 1 or more (1 means no retry)")
    feedback = final.get("feedback", True)
    if not isinstance(feedback, bool):
        raise ValueError("final_judge.judge.feedback must be true or false")
    template = final.get("guidance_template", DEFAULT_GUIDANCE_TEMPLATE)
    if not isinstance(template, str) or not template.strip():
        raise ValueError("final_judge.judge.guidance_template must be a non-empty text")
    if set(_PLACEHOLDER.findall(template)) != {"points"}:
        raise ValueError("final_judge.judge.guidance_template must use {points}, and no other placeholder")
    if not final.get("enabled", True):
        return TrySettings()
    return TrySettings(total=total, feedback=feedback, template=template)


def with_guidance(text: str, guidance: Optional[str]) -> str:
    """Instructions for the generating model, with this try's private guidance after them."""
    return text if guidance is None else f"{text}\n\n{guidance}".strip()


def guidance_points(judge: Dict[str, Any], rubric: RubricDef, shown: Sequence[str]) -> List[Dict[str, str]]:
    """What the next try should take care of: one point per dimension that failed.

    The judge's own guidance is used when it wrote some, unless it names a
    value (a number, date, name in quotes, ...) that the conversation has not
    shown: that would hand over the answer. Otherwise the point is the
    rubric's own text for the dimension. The judge's reasoning is never used,
    because it usually says what the right answer was.
    """
    dimensions = {dimension["key"]: dimension for dimension in rubric.dimensions or []}
    points = []
    for item in judge["per_dimension"]:
        if item["score"] >= judge["pass_threshold"] and item["key"] not in judge["failed_floors"]:
            continue
        written = item.get("guidance") or ""
        revealed = [value.text for value in ungrounded_values(written, shown)]
        if written and not revealed:
            points.append({"key": item["key"], "source": "judge", "text": written})
            continue
        point = {"key": item["key"], "source": "rubric", "text": dimension_text(dimensions[item["key"]])}
        if revealed:
            point["refused_guidance"] = written
            point["refused_values"] = ", ".join(revealed)
        points.append(point)
    return points


def run_tries(
    settings: TrySettings,
    *,
    generate: Callable[[Optional[str]], Any],
    load_rubric: Callable[[], RubricDef],
    shown: Sequence[str],
) -> Any:
    """Generate and judge the whole answer until it passes or the tries run out.

    ``generate`` starts from the original conversation every time and takes the
    try's private guidance. The last result is returned. With more than one try
    allowed, its ``metadata.tries`` lists every try in order, each with its id,
    verdict, guidance and the id of the one before; earlier tries are kept
    there whole.
    """
    if settings.total == 1:
        return generate(None)
    attempts: List[Dict[str, Any]] = []
    guidance: Optional[str] = None
    points: List[Dict[str, str]] = []
    iterations = 0
    while True:
        result = generate(guidance)
        iterations += result.iterations
        judge = _final_verdict(result)
        verdict = {True: "passed", False: "failed", None: "unjudged"}[judge.get("passed")]
        attempts.append(
            {
                "id": uuid.uuid4().hex,
                "number": len(attempts) + 1,
                "previous_id": attempts[-1]["id"] if attempts else None,
                "verdict": verdict,
                "stage_failures": list(result.stage_failures),
                "guidance": guidance,
                "guidance_points": points,
            }
        )
        if verdict != "failed" or len(attempts) == settings.total:
            break
        attempts[-1]["example"] = result.example
        if settings.feedback:
            points = guidance_points(judge, load_rubric(), shown)
            guidance = settings.template.replace("{points}", "\n".join(f"- {point['text']}" for point in points))
    result.iterations = iterations
    result.example["metadata"]["tries"] = {
        "allowed": settings.total,
        "feedback": settings.feedback,
        "id": attempts[-1]["id"],
        "number": len(attempts),
        "previous_id": attempts[-1]["previous_id"],
        "verdict": attempts[-1]["verdict"],
        "attempts": attempts,
    }
    return result


def _final_verdict(result: Any) -> Dict[str, Any]:
    review = (result.example["metadata"].get("stage_reviews") or {}).get("final") or {}
    return review.get("judge") or {}


def shown_before_answer(
    conversations: Sequence[Dict[str, Any]], environment_config: Optional[Dict[str, Any]]
) -> Tuple[str, ...]:
    """Every text a new try is shown before it does anything: the conversation and any scripted earlier turns."""
    texts = [str(message.get("content") or "") for message in conversations]
    for turn in (environment_config or {}).get("history") or []:
        if isinstance(turn, dict):
            texts.extend(value for value in turn.values() if isinstance(value, str))
    return tuple(texts)
