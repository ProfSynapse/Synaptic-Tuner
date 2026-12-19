"""SFT projection of tool-loading episodes: loading mistakes are never targets.

An episode where the model loads the wrong group, calls a tool before loading
it or passes wrong arguments can still pass the environment: those outcomes
are warnings or recoverable errors, which finalize turns into warnings. The
mistaken turns must stay as context (so the model learns to recover) but must
not become supervised targets.
"""

from __future__ import annotations

import json
from pathlib import Path

from SynthChat.scripts import project_rollout_datasets as proj
from shared.agentic_loop import AgenticModelResponse, run_environment_episode
from shared.environments import EnvironmentValidator

SCHEDULE_SCHEMA = {
    "type": "object",
    "properties": {"bed": {"type": "string"}, "time": {"type": "string"}},
    "required": ["bed", "time"],
    "additionalProperties": False,
}
ENVIRONMENT = {
    "loop": {"mode": "agentic"},
    "tool_loading": {
        "loader": {"name": "load_tool_group"},
        "starting_tools": ["beds_list"],
        "groups": {
            "watering": {"description": "Change watering schedules.", "tools": ["watering_set"]},
            "planting": {"description": "Record crops.", "tools": ["planting_add"]},
        },
        "tools": {
            "beds_list": {"description": "List beds.", "parameters": {"type": "object", "properties": {}}},
            "watering_set": {"description": "Set a schedule.", "parameters": SCHEDULE_SCHEMA, "simulated_output": "saved"},
            "planting_add": {"description": "Add a crop.", "parameters": {"type": "object", "properties": {}}},
        },
        "expected_groups": ["watering"],
    },
    "assertions": [{"type": "tool_called", "tool": "watering_set", "arguments": {"bed": "bed-2", "time": "07:00"}}],
}


def _call(name, args):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": f"c_{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
    }


SCRIPT = [
    _call("watering_set", {"bed": "bed-2", "time": "07:00"}),  # 1: call_before_load
    _call("load_tool_group", {"group": "planting"}),  # 2: wrong_group
    _call("load_tool_group", {"group": "watering"}),  # 3: load (clean)
    _call("watering_set", {"bed": "bed-2"}),  # 4: wrong_arguments
    _call("watering_set", {"bed": "bed-2", "time": "07:00"}),  # 5: clean, passes
    {"role": "assistant", "content": "Done.", "tool_calls": None},  # 6: final text
]


def _row(script=SCRIPT, environment=ENVIRONMENT):
    session = EnvironmentValidator(backend="local").start_session(system_prompt="S", environment_config=environment)
    try:
        episode = run_environment_episode(
            initial_messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "Water bed-2 at 7."}],
            session=session,
            respond=lambda _messages, turn: AgenticModelResponse(message=script[turn - 1]),
            validate=lambda message: {"passed": True, "tool_calls": message.get("tool_calls") or []},
            max_turns=len(script),
            stop_on_environment_pass=True,
            continue_on_execution_error=True,
            require_final_text_after_pass=True,
            final_text_prompt="FINAL",
        )
    finally:
        session.close()
    return {
        "metadata": {"scenario": "loading", "environment": episode.environment_result.to_dict()},
        "conversation_trace": episode.conversation_trace,
    }


def test_episode_with_loading_mistakes_still_passes_the_environment():
    row = _row()
    environment = row["metadata"]["environment"]
    assert environment["passed"] is True
    assert proj._is_quality_positive(row["metadata"]) is True
    # Recovered errors become warnings at finalize (validator._normalize_final_issue).
    codes = {issue["code"]: issue["level"] for issue in environment["issues"]}
    assert codes == {
        "tool_loading.call_before_load": "warning",
        "tool_loading.wrong_group": "warning",
        "tool_loading.wrong_arguments": "warning",
    }


def test_per_turn_rows_skip_loading_mistakes_as_targets_but_keep_them_as_context():
    stats = {}
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, _row(), tool_loading_stats=stats)

    assert [row["metadata"]["turn_index"] for row in rows] == [3, 5, 6]
    assert stats == {"skipped_turns": 3, "dropped_episodes": 0}
    targets = [row["conversations"][-1] for row in rows]
    assert targets[0]["tool_calls"][0]["function"]["arguments"] == json.dumps({"group": "watering"})
    # The first kept row still shows the earlier mistakes and their errors.
    context = rows[0]["conversations"]
    assistant_calls = [m["tool_calls"][0]["function"]["name"] for m in context[:-1] if m["role"] == "assistant"]
    assert assistant_calls == ["watering_set", "load_tool_group"]
    assert any("is not loaded" in str(m["content"]) for m in context if m["role"] == "tool")


def test_per_turn_mistake_turns_can_be_kept_with_the_opt_out():
    stats = {}
    rows = proj._build_sft_turn_rows(
        Path("run.jsonl"), 0, _row(), tool_loading_stats=stats, keep_tool_loading_mistakes=True
    )
    assert [row["metadata"]["turn_index"] for row in rows] == [1, 2, 3, 4, 5, 6]
    assert stats == {"skipped_turns": 0, "dropped_episodes": 0}


def test_full_projection_drops_episodes_with_loading_mistakes():
    stats = {}
    assert proj._build_sft_row(Path("run.jsonl"), 0, _row(), tool_loading_stats=stats) is None
    assert stats == {"skipped_turns": 0, "dropped_episodes": 1}
    kept = proj._build_sft_row(Path("run.jsonl"), 0, _row(), keep_tool_loading_mistakes=True)
    assert kept is not None


def test_clean_tool_loading_episode_projects_every_turn():
    clean = [SCRIPT[2], SCRIPT[4], SCRIPT[5]]
    stats = {}
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, _row(script=clean), tool_loading_stats=stats)
    assert [row["metadata"]["turn_index"] for row in rows] == [1, 2, 3]
    assert proj._build_sft_row(Path("run.jsonl"), 0, _row(script=clean), tool_loading_stats=stats) is not None
    assert stats == {"skipped_turns": 0, "dropped_episodes": 0}


def test_episodes_without_tool_loading_project_exactly_as_before():
    environment = {
        "loop": {"mode": "agentic"},
        "assertions": [{"type": "path_exists", "path": "notes/a.md"}],
    }
    script = [
        _call("contentManager_write", {"path": "notes/a.md", "content": "x"}),
        {"role": "assistant", "content": "Done.", "tool_calls": None},
    ]
    row = _row(script=script, environment=environment)
    stats = {}
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, row, tool_loading_stats=stats)
    assert rows == proj._build_sft_turn_rows(Path("run.jsonl"), 0, row)
    assert [r["metadata"]["turn_index"] for r in rows] == [1, 2]
    assert all("tool_loading_events" not in entry for entry in row["conversation_trace"])
    assert stats == {"skipped_turns": 0, "dropped_episodes": 0}
