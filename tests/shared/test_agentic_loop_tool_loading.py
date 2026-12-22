"""Scripted episode through the shared agentic loop: load a tool group, then use it."""

from __future__ import annotations

import json

import pytest

from shared.agentic_loop import AgenticModelResponse, run_environment_episode
from shared.environments import EnvironmentValidator
from shared.environments.tool_executor import format_tool_results_message

SCHEDULE_SCHEMA = {
    "type": "object",
    "properties": {"bed": {"type": "string"}, "time": {"type": "string"}},
    "required": ["bed", "time"],
    "additionalProperties": False,
}


def _environment(**presentation):
    tool_loading = {
        "loader": {"name": "load_tool_group"},
        "starting_tools": ["beds_list"],
        "groups": {"watering": {"description": "Change watering schedules.", "tools": ["watering_set"]}},
        "tools": {
            "beds_list": {"description": "List beds.", "parameters": {"type": "object", "properties": {}}},
            "watering_set": {"description": "Set a schedule.", "parameters": SCHEDULE_SCHEMA, "simulated_output": "saved"},
        },
        "expected_groups": ["watering"],
    }
    if presentation:
        tool_loading["presentation"] = presentation
    return {
        "loop": {"mode": "agentic"},
        "tool_loading": tool_loading,
        "assertions": [
            {"type": "group_loaded", "group": "watering"},
            {"type": "tool_called", "tool": "watering_set", "arguments": {"bed": "bed-2", "time": "07:00"}},
        ],
    }


def _tool_message(name, args, call_id):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
    }


SCRIPT = [
    _tool_message("watering_set", {"bed": "bed-2", "time": "07:00"}, "c1"),  # before load
    _tool_message("load_tool_group", {"group": "watering"}, "c2"),
    _tool_message("watering_set", {"bed": "bed-2", "time": "07:00"}, "c3"),
    {"role": "assistant", "content": "Done: bed-2 is watered at 07:00.", "tool_calls": None},
]


class _ScriptedModel:
    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def __call__(self, messages, turn_index):
        self.seen.append([dict(message) for message in messages])
        return AgenticModelResponse(message=self.script[turn_index - 1])


def _validate(message):
    return {"passed": True, "tool_calls": message.get("tool_calls") or []}


def _run(environment, script=SCRIPT):
    validator = EnvironmentValidator(backend="local")
    session = validator.start_session(system_prompt="", environment_config=environment)
    model = _ScriptedModel(script)
    try:
        episode = run_environment_episode(
            initial_messages=[{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "Water bed-2 at 7."}],
            session=session,
            respond=model,
            validate=_validate,
            max_turns=6,
            stop_on_environment_pass=True,
            continue_on_execution_error=True,
            require_final_text_after_pass=True,
            final_text_prompt="FINAL",
        )
    finally:
        session.close()
    return episode, model


def test_scripted_episode_loads_then_uses_the_group():
    episode, model = _run(_environment())

    assert episode.stop_reason == "environment_passed_final_text"
    assert episode.environment_result.passed is True
    summary = episode.environment_result.tool_loading
    assert summary["loaded_groups"] == ["watering"]
    assert summary["counts"]["call_before_load"] == 1
    assert summary["counts"]["load"] == 1
    assert summary["counts"]["wrong_group"] == summary["counts"]["needless_load"] == 0

    steps = episode.environment_result.episode_trace.steps
    assert [tool.status for step in steps for tool in step.executed_tools] == ["blocked", "ok", "ok"]

    # The model saw a recoverable error naming the fix, then the loaded schemas.
    turn2_view = model.seen[1][-1]["content"]
    assert 'Call load_tool_group with {\\"group\\": \\"watering\\"} first' in turn2_view
    turn3_view = model.seen[2][-1]["content"]
    assert turn3_view == format_tool_results_message(steps[1].executed_tools, steps[1].issues, "json")
    assert "Loaded tool group" in turn3_view and "watering_set" in turn3_view

    kinds = [entry["kind"] for entry in episode.conversation_trace]
    assert kinds == [
        "prompt_message",
        "prompt_message",
        "assistant_response",
        "tool_feedback",
        "assistant_response",
        "tool_feedback",
        "assistant_response",
        "tool_feedback",
        "final_text_request",
        "assistant_response",
    ]
    # Every later prompt extends the previous one (messages are only appended).
    for earlier, later in zip(model.seen, model.seen[1:]):
        assert later[: len(earlier)] == earlier


@pytest.mark.parametrize(
    ("content", "stop_reason"),
    [
        ("<think>All done, I should say so.</think>", "final_text_missing"),
        ("All done, I should say so.</think>", "final_text_missing"),
        ("<think>All done, I should", "final_text_missing"),
        ("<think>All done.</think>Bed-2 is watered at 07:00.", "environment_passed_final_text"),
    ],
)
def test_thinking_alone_is_no_final_reply(content, stop_reason):
    episode, _ = _run(_environment(), [*SCRIPT[:-1], {"role": "assistant", "content": content, "tool_calls": None}])
    assert episode.stop_reason == stop_reason
    assert episode.final_text_satisfied is (stop_reason == "environment_passed_final_text")


@pytest.mark.parametrize(("content", "satisfied"), [("<think>Done, I think.</think>", False), ("Done.", True)])
def test_the_models_own_last_reply_needs_more_than_thinking(content, satisfied):
    # Its final-reply check is still pending, so the loop doesn't ask for a reply.
    environment = _environment()
    environment["assertions"].append({"type": "final_text_contains_any", "texts": ["done"]})
    episode, _ = _run(environment, [*SCRIPT[:-1], {"role": "assistant", "content": content, "tool_calls": None}])
    assert (episode.stop_reason, episode.final_text_satisfied) == ("text_response", satisfied)


def test_message_delivery_appends_schema_message_after_tool_results():
    episode, model = _run(_environment(delivery="message"))

    assert episode.environment_result.passed is True
    kinds = [entry["kind"] for entry in episode.conversation_trace]
    load_feedback = kinds.index("tool_feedback", kinds.index("tool_feedback") + 1)
    assert kinds[load_feedback + 1] == "tool_context"
    context = episode.conversation_trace[load_feedback + 1]
    assert context["role"] == "user"
    assert context["content"].startswith('Tools loaded from group "watering"')
    # The model sees tool results, then the schema message, as its last two messages.
    assert model.seen[2][-1]["content"] == context["content"]
    assert model.seen[2][-2]["content"].startswith("Tool execution results:")
