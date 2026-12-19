"""``tool_arguments_match``: every call to a tool keeps its arguments within bounds."""

from __future__ import annotations

import json

import pytest

from shared.environments import EnvironmentValidator

PATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "documentId": {"type": "string"},
        "edits": {"type": "array", "items": {"type": "object", "properties": {"find": {"type": "string"}, "replace": {"type": "string"}}}},
    },
    "required": ["documentId", "edits"],
}
TIME_ONLY = {
    "type": "tool_arguments_match",
    "tool": "doc_patch",
    "items": "/edits",
    "fields": {"find": "(?s).*3\\s?pm.*", "replace": "(?s).*4\\s?pm.*"},
    "equal_except": {"fields": ["find", "replace"], "ignore": "\\b[34]\\s?pm\\b"},
}


def _environment(assertion):
    return {
        "loop": {"mode": "agentic"},
        "tool_loading": {
            "loader": {"name": "load_tools"},
            "starting_tools": ["doc_patch", "doc_create"],
            "groups": {"other": {"description": "Other tools.", "tools": ["doc_read"]}},
            "tools": {
                "doc_patch": {"description": "Edit a document.", "parameters": PATCH_SCHEMA, "simulated_output": "failed"},
                "doc_create": {"description": "Create a document.", "parameters": {"type": "object", "properties": {}}},
                "doc_read": {"description": "Read a document.", "parameters": {"type": "object", "properties": {}}},
            },
        },
        "assertions": [assertion],
    }


def _run(assertion, *edit_lists):
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=_environment(assertion))
    try:
        for number, edits in enumerate(edit_lists, start=1):
            arguments = {"documentId": "doc-1", "edits": edits}
            session.execute_response({"content": None, "tool_calls": [
                {"id": f"c{number}", "type": "function", "function": {"name": "doc_patch", "arguments": json.dumps(arguments)}},
            ]})
        return session.finalize()
    finally:
        session.close()


def test_an_edit_that_changes_only_the_time_passes():
    assert _run(TIME_ONLY, [{"find": "Team meeting - 3pm", "replace": "Team meeting - 4pm"}]).passed is True
    assert _run(TIME_ONLY, [{"find": "3pm", "replace": "4pm"}], [{"find": "at 3 pm", "replace": "at 4 pm"}]).passed is True


@pytest.mark.parametrize(
    "edits, problem",
    [
        ([{"find": "Team meeting - 3pm", "replace": "Team meeting - 4pm\n1. Check-in\n2. Updates"}], "differ beyond what may change"),
        ([{"find": "Team meeting", "replace": "Team meeting - 4pm"}], "find \"Team meeting\" does not match"),
        ([{"find": "3pm", "replace": "4pm"}, {"find": "Updates", "replace": "News"}], "/edits/1: find"),
    ],
)
def test_an_edit_that_changes_more_than_the_time_fails_naming_it(edits, problem):
    result = _run(TIME_ONLY, edits)
    assert result.passed is False
    message = next(issue.message for issue in result.issues if issue.code == "assertion_tool_arguments_match")
    assert problem in message


def test_a_tool_never_called_passes():
    assert _run(TIME_ONLY).passed is True


def test_without_items_the_arguments_object_is_checked():
    assertion = {"type": "tool_arguments_match", "tool": "doc_patch", "fields": {"documentId": "doc-1"}}
    assert _run(assertion, [{"find": "a", "replace": "b"}]).passed is True
    assertion["fields"] = {"documentId": "doc-2"}
    assert _run(assertion, [{"find": "a", "replace": "b"}]).passed is False


@pytest.mark.parametrize(
    "change, problem",
    [
        ({"fields": {"find": "("}}, "bad regex"),
        ({"fields": {}, "equal_except": None}, "needs a tool and fields"),
        ({"equal_except": {"fields": ["find"], "ignore": "x"}}, "two or more"),
        ({"when": "always"}, "unknown keys: when"),
    ],
)
def test_malformed_assertions_fail_clearly(change, problem):
    assertion = {**TIME_ONLY, **change}
    if assertion.get("equal_except") is None:
        assertion.pop("equal_except")
    result = _run(assertion, [{"find": "3pm", "replace": "4pm"}])
    assert result.passed is False
    assert problem in result.issues[0].message
