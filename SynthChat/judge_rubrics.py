"""SynthChat Judge Rubrics - rubric files named by a scenario's judges.

Location: SynthChat/judge_rubrics.py
Purpose: Resolve ``rubric: <name>`` on a judge to its rubric file, check it
         before any model call, and build the judge that uses it.
Usage: Called by generator.py, review.py and agentic/episode.py for
       ``final_judge.judge``, the other stages' ``judge`` and ``judge.in_loop``.
"""

from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from shared.judge import RubricDef, RubricLoader
from shared.rubric_judge import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_TOKENS,
    DEFAULT_TEMPERATURE,
    RubricJudge,
    check_rubric,
)

RubricSource = Callable[[str], RubricDef]

STAGES_WITH_JUDGES = (
    "environment_generation",
    "system_generation",
    "user_generation",
    "assistant_generation",
    "final_judge",
)
# The rubric file holds these; a second copy in the scenario would be ignored
# or would leave a saved score that the rubric alone does not explain.
_HELD_BY_THE_RUBRIC = ("prompt", "system", "output_schema", "min_quality_score")
# A rubric judge scores a step. It does not steer the episode.
_NOT_WITH_A_RUBRIC = ("feedback_visible_to_model", "stop_on_hard_failure")


def rubric_source(rubrics_dir: Path, input_snapshot: Any = None) -> RubricSource:
    """Load rubrics by name from the rubrics folder, or only from an input snapshot."""
    if input_snapshot is None:
        return RubricLoader(Path(rubrics_dir)).load

    def load(name: str) -> RubricDef:
        for role, ref, raw in input_snapshot.documents:
            if (role, ref) == ("rubric", f"rubric:{name}"):
                return RubricLoader.parse(name, raw)
        raise ValueError(f"Judge rubric '{name}' is absent from the input snapshot")

    return load


def rubric_judges(scenario: Dict[str, Any]) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Each judge of a scenario that names a rubric, with its place in the config."""
    judge = scenario.get("judge")
    if isinstance(judge, dict):
        if "rubric" in judge:
            raise ValueError("judge.rubric is not read: name the rubric in judge.in_loop.rubric or final_judge.judge.rubric")
        in_loop = judge.get("in_loop")
        if isinstance(in_loop, dict) and "rubric" in in_loop:
            yield "judge.in_loop", in_loop
    for stage in STAGES_WITH_JUDGES:
        config = scenario.get(stage)
        if not isinstance(config, dict):
            continue
        if "rubric" in config:
            raise ValueError(f"{stage}.rubric is not read: name the rubric in {stage}.judge.rubric")
        stage_judge = config.get("judge")
        if isinstance(stage_judge, dict) and "rubric" in stage_judge:
            yield f"{stage}.judge", stage_judge


def check_judge_rubrics(
    scenario: Dict[str, Any],
    load_rubric: RubricSource,
    *,
    stage_variables: Sequence[str],
    turn_variables: Sequence[str],
) -> None:
    """Fail before any model call when a scenario's judge cannot use its rubric."""
    for where, config in rubric_judges(scenario):
        try:
            name = config["rubric"]
            if not isinstance(name, str) or not name.strip():
                raise ValueError("rubric must be the name of a rubric file")
            for key in _HELD_BY_THE_RUBRIC:
                if config.get(key) is not None:
                    raise ValueError(f"{key} belongs in the rubric file, not next to rubric")
            for key in _NOT_WITH_A_RUBRIC:
                if config.get(key):
                    raise ValueError(f"{key} is not supported with a rubric")
            _settings(config)
            check_rubric(load_rubric(name), turn_variables if where == "judge.in_loop" else stage_variables)
        except (ValueError, FileNotFoundError) as exc:
            raise ValueError(f"{where}: {exc}") from None


def build_rubric_judge(
    config: Dict[str, Any], load_rubric: Optional[RubricSource], llm_clients: List[Any], *, had_feedback: Any = None
) -> Optional[RubricJudge]:
    """The judge for a config that names a rubric, or None when it is switched off.

    ``had_feedback`` (a tries.HadFeedback) judges a try that had private
    feedback: it is asked two more things beside the rubric.
    """
    if not config.get("enabled", True):
        return None
    if load_rubric is None:
        raise ValueError("a judge that names a rubric needs a place to load rubrics from")
    rubric = load_rubric(config["rubric"])
    beside = None if had_feedback is None else had_feedback.settings.side_items(rubric.judge_prompt)
    return RubricJudge(rubric=rubric, llm_clients=llm_clients, side_items=beside, **_settings(config))


def _settings(config: Dict[str, Any]) -> Dict[str, Any]:
    temperature = config.get("temperature", DEFAULT_TEMPERATURE)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0:
        raise ValueError("temperature must be a number, 0 or more")
    settings: Dict[str, Any] = {"temperature": float(temperature)}
    for key, default in (("max_tokens", DEFAULT_MAX_TOKENS), ("max_retries", DEFAULT_MAX_RETRIES)):
        value = config.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a whole number, 1 or more")
        settings[key] = value
    return settings
