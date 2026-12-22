"""The built-in tool-loading answers stay byte for byte what they were.

``tests/fixtures/tool_loading/default_answers.json`` was written by this file
before answer templates existed (``python tests/environments/test_tool_loading_default_answers.py``
on commit 5328a3a5). It covers scripted episodes in every delivery: the
messages the model sees and the proofs in full, and a SHA-256 each for the
trace, the environment result with its scores, and the projected training
rows. Regenerate it only for a deliberate change to the default answers.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from shared.agentic_loop import AgenticModelResponse, run_environment_episode  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.environments.external_executor import ExternalToolReply  # noqa: E402
from shared.environments.history import parse_history  # noqa: E402
from shared.environments.proof import prove  # noqa: E402
from shared.environments.tool_loading import event_counts  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "tool_loading" / "default_answers.json"

MANY = {f"f{index}": {"type": "string"} for index in range(12)}


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def _tool_loading(presentation):
    return {
        "loader": {"name": "load_tools", "description": "Load a group of tools by name."},
        "starting_tools": ["notes_search", "guide_open"],
        "groups": {
            "web": {"description": "Fetch and read web pages.", "tools": ["web_fetch", "form_send"]},
            "files": {"description": "Open files.", "tools": ["file_read"]},
            "drawing": {"description": "Draw diagrams.", "tools": ["drawing_create"]},
        },
        "tools": {
            "notes_search": {"description": "Search notes.", "parameters": _object({"query": {"type": "string"}}), "simulated_output": "[]"},
            "guide_open": {
                "description": "Open a guide.", "parameters": _object({"name": {"type": "string"}}, ["name"]),
                "simulated_output": '{"outcome":"unavailable"}',
                "answers": [{"arguments": {"name": "drawing"}, "output": {"name": "drawing"}, "loads": ["drawing"]}],
            },
            "web_fetch": {"description": "Fetch a URL.", "parameters": _object({"url": {"type": "string"}}, ["url"]), "simulated_output": "fetched"},
            "form_send": {"description": "Send a form.", "parameters": _object(MANY, MANY), "simulated_output": "sent"},
            "file_read": {"description": "Read a file.", "parameters": _object({"doc": {"type": "string"}}, ["doc"]), "action": "read"},
            "drawing_create": {"description": "Draw.", "parameters": _object({"title": {"type": "string"}}), "simulated_output": "drawn"},
        },
        "expected_groups": ["web"],
        "best_path": {"tool_calls": 2},
        "presentation": presentation,
    }


class Checker:
    """Stands in for an application's external command (no process is started)."""

    def handles(self, tool):
        return tool == "web_fetch"

    def run(self, *, tool, arguments, group, loaded_groups, turn_index):
        url = arguments["url"]
        if url == "refused":
            return ExternalToolReply(status="error", error='url must start with "https"', classification="wrong_arguments")
        if url == "down":
            return ExternalToolReply(status="error", error='host "down" did not answer')
        return ExternalToolReply(status="ok", output="café page")


SCRIPT = [
    [("nope", {})],
    [("web_fetch", {"url": "a"})],
    [("load_tools", {"group": "compost"})],
    [("load_tools", {})],
    [("load_tools", {"group": "web", "x": 1})],
    [("load_tools", {"group": "web"}), ("web_fetch", {"url": "a"})],
    [("form_send", {}), ("web_fetch", {"url": 3})],
    [("load_tools", {"group": "web"})],
    [("web_fetch", {"url": "refused"})],
    [("web_fetch", {"url": "down"})],
    [("load_tools", {"group": "files"}), ("guide_open", {"name": "other"})],
    [("file_read", {"doc": "not a path argument"})],
    [("guide_open", {"name": "drawing"})],
    [("drawing_create", {"title": "t"}), ("web_fetch", {"url": "ok"})],
    "The page is a café page.",
]
LATER_SCRIPT = [
    [("drawing_create", {"title": "t"}), ("load_tools", {"group": "web"})],
    [("web_fetch", {"url": "ok"})],
    "The page is a café page.",
]
HISTORY = [
    {"user": "Open the drawing guide."},
    {"tool_calls": [{"name": "guide_open", "arguments": {"name": "drawing"}}, {"name": "load_tools", "arguments": {"group": "files"}}]},
    {"assistant": "It is open."},
]
PRESENTATIONS = {
    "tool_result": {"delivery": "tool_result"},
    "tool_result_custom": {
        "delivery": "tool_result", "schema_style": "plain", "json_layout": "array",
        "loaded_template": "<{group}> {tools}", "messages": {"unknown_tool": "No {tool}. {callable_tools}"},
    },
    "message": {"delivery": "message", "loaded_ack_template": "ok {group}"},
    "tool_list": {"delivery": "tool_list"},
    "tool_list_custom": {
        "delivery": "tool_list",
        "messages": {
            "tool_list_next": 'Use "them" next.',
            "tool_list_not_loaded": "Load {group} with {loader_name} {loader_args}.",
            "tool_list_loaded_this_turn": "Wait a step before {tool}.",
        },
    },
}


def message(turn, index):
    if isinstance(turn, str):
        return {"role": "assistant", "content": turn}
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": f"call_{index}_{number}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            for number, (name, args) in enumerate(turn)
        ],
    }


def play(environment, script, executor=None):
    """Run one scripted episode and return everything an app would keep from it."""
    session = EnvironmentValidator(backend="local", external_executor=executor).start_session(
        system_prompt="", environment_config=environment
    )
    try:
        episode = run_environment_episode(
            initial_messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "Go."}],
            session=session,
            respond=lambda _messages, turn: AgenticModelResponse(message=message(script[turn - 1], turn)),
            validate=lambda reply: {"passed": True, "tool_calls": reply.get("tool_calls") or []},
            max_turns=len(script),
            continue_on_execution_error=True,
            stuck_repeat_limit=100,
            no_progress_window=100,
            history=parse_history(environment),
        )
    finally:
        session.close()
    result = episode.environment_result.to_dict()
    result["snapshot"] = {}  # the runtime's temporary folder
    # Added to mid-conversation summaries later. Everything else is as before.
    assert ("start_groups_used" in result["tool_loading"]) is ("history" in environment)
    result["tool_loading"].pop("start_groups_used", None)
    row = {"metadata": {"environment": result}, "conversation_trace": episode.conversation_trace}
    native = environment["tool_loading"]["presentation"]["delivery"] == "tool_list"
    options = {"reasoning": proj.ReasoningOptions(required="never")} if native else {}
    return {
        "stop_reason": episode.stop_reason,
        "messages": episode.messages,
        "trace": episode.conversation_trace,
        "result": result,
        "counts": event_counts(result["tool_loading"]),
        "rows": proj._build_sft_turn_rows(Path("run.jsonl"), 0, row, **options),
    }


def _digest(value):
    # Text with the key order kept: the order is part of what must not change.
    return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode("utf-8")).hexdigest()


def _kept(played):
    return {key: value if key in {"stop_reason", "messages", "counts"} else _digest(value) for key, value in played.items()}


def build():
    built = {}
    for name, presentation in PRESENTATIONS.items():
        environment = {
            "loop": {"mode": "agentic"},
            "tool_loading": _tool_loading(presentation),
            "assertions": [
                {"type": "tool_called", "tool": "web_fetch", "arguments": {"url": "ok"}},
                {"type": "group_loaded", "group": "web"},
                {"type": "final_text_grounded"},
            ],
        }
        built[name] = _kept(play(environment, SCRIPT, Checker()))
        built[f"{name}_history"] = _kept(play({**environment, "history": HISTORY}, LATER_SCRIPT, Checker()))
        solution = [
            {"tool_calls": [{"name": "load_tools", "arguments": {"group": "web"}}]},
            {"tool_calls": [{"name": "web_fetch", "arguments": {"url": "ok"}}]},
            {"assistant": "Done."},
        ]
        refused = [solution[0], {"tool_calls": [{"name": "form_send", "arguments": {}}]}, solution[2]]
        validator = EnvironmentValidator(backend="local", external_executor=Checker())
        can = {**environment, "proof": {"world": "can", "solution": solution}}
        cannot = {
            **environment,
            "proof": {"world": "cannot", "solution": refused, "fails_at": {"assertions": ["0:tool_called"], "step": 2}},
        }
        built[f"{name}_proofs"] = [prove(validator, world).to_dict() for world in (can, cannot)]
    return json.loads(json.dumps(built, ensure_ascii=False))


@pytest.fixture(scope="module")
def episodes():
    return json.loads(FIXTURE.read_text(encoding="utf-8")), build()


@pytest.mark.parametrize("name", list(PRESENTATIONS))
def test_default_output_is_byte_for_byte_unchanged(episodes, name):
    before, after = episodes
    assert list(before) == list(after)
    for key in (name, f"{name}_history", f"{name}_proofs"):
        assert json.dumps(after[key], ensure_ascii=False) == json.dumps(before[key], ensure_ascii=False)


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
