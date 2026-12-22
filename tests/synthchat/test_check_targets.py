"""A bad scenario stops a run before the first model call, not partway."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from SynthChat.generator import SynthChatGenerator
from shared.environments import EnvironmentValidator

ROOT = Path(__file__).resolve().parents[2]
GOOD = {"type": "behavioral", "environment_mode": "provided", "prompts": {"user": "u", "assistant": "a"}}


class _NoCalls:
    provider_name, model_name = "fake", "none"

    def chat(self, *_args, **_kwargs):
        raise AssertionError("a model was called")

    structured_output = chat


def _generator(tmp_path, **scenarios):
    (tmp_path / "set.yaml").write_text(yaml.safe_dump({"scenarios": {"good": GOOD, **scenarios}}), encoding="utf-8")
    return SynthChatGenerator(
        config_dir=ROOT / "SynthChat" / "config", scenarios_dir=tmp_path, rubrics_dir=ROOT / "SynthChat" / "rubrics",
        llm_client=_NoCalls(), engine=None, environment_validator=EnvironmentValidator(backend="local"),
        enable_stage_validation=False,
    )


def _tools(**changes):
    return {
        "loader": {"name": "load_tools"},
        "starting_tools": ["search"],
        "tools": {"search": {"description": "Search."}},
        **changes,
    }


@pytest.mark.parametrize(
    "bad,error",
    [
        ({"environment": {"tool_loading": _tools(starting_tools=["missing"])}}, r"\[bad\] tool 'missing' has no schema"),
        ({"environment": {"history": [{"assistant": "Hello."}]}}, r"\[bad\] environment.history must start with a user turn"),
        ({"final_judge": {"judge": {"rubric": "absent"}}}, r"\[bad\] final_judge.judge: Rubric file not found"),
    ],
)
def test_the_second_scenario_is_checked_before_the_first_one_runs(tmp_path, bad, error):
    generator = _generator(tmp_path, bad={**GOOD, **bad})
    with pytest.raises(ValueError, match=error):
        generator.generate_batch({"good": 1, "bad": 1}, max_iterations=1)


def test_what_only_the_run_can_know_is_left_for_its_turn(tmp_path):
    broken = _tools(starting_tools=["missing"])
    generator = _generator(
        tmp_path,
        rendered={
            **GOOD, "task_context": {"tool": "search"},
            "environment": {"tool_loading": _tools(starting_tools=["{task_tool}"])},
        },
        written_by_a_model={**GOOD, "environment_mode": "hybrid", "environment": {"tool_loading": broken}},
        from_a_document={**GOOD, "environment": {"tool_loading": broken, "fixture": {"files": {"a.md": "{doc_content}"}}}},
        seeded={**GOOD, "environment": {"tool_loading": broken}},
    )
    generator.check_targets({"good": 1, "rendered": 1, "written_by_a_model": 1, "from_a_document": 1, "unknown": 1})
    generator.check_targets({"seeded": 1}, {"scenario": "good", "seed_count": 1, "targets": ["seeded"]})
    with pytest.raises(ValueError, match="missing"):
        generator.check_targets({"seeded": 1})


def test_every_checked_in_scenario_passes():
    generator = SynthChatGenerator(
        config_dir=ROOT / "SynthChat" / "config", scenarios_dir=ROOT / "SynthChat" / "scenarios",
        rubrics_dir=ROOT / "SynthChat" / "rubrics", llm_client=_NoCalls(), engine=None, enable_stage_validation=False,
    )
    keys = generator.scenario_loader.list_scenarios()
    assert keys
    generator.check_targets({key: 1 for key in keys})
