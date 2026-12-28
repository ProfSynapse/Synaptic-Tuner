"""SynthChat generates a tool-loading episode through the LM Studio provider.

The LM Studio client talks to a fake OpenAI-compatible server on 127.0.0.1
(an ephemeral port). No real model server is contacted. The fake answers in
order: the user request (chat), then each assistant turn (structured output).
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from SynthChat.generator import ScenarioLoader, SynthChatGenerator
from shared.environments import EnvironmentValidator
from shared.llm.providers.lmstudio import LMStudioClient

ROOT = Path(__file__).resolve().parents[2]
SCENARIOS = ROOT / "SynthChat" / "scenarios"


@contextmanager
def fake_openai_server(replies):
    """Serve ``replies`` in order from /v1/chat/completions; record requests.

    Each reply is the message content (a string) or a whole assistant message (a dict).
    """
    requests_seen = []
    pending = list(replies)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):  # keep test output quiet
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests_seen.append({"path": self.path, "body": body})
            if self.path != "/v1/chat/completions" or not pending:
                self.send_response(500)
                self.end_headers()
                return
            reply = pending.pop(0)
            # A string is the reply's content; a dict is the whole assistant
            # message (for example native tool_calls and reasoning_content).
            message = {"role": "assistant", **reply} if isinstance(reply, dict) else {"role": "assistant", "content": reply}
            finish = message.pop("finish_reason", None) or ("tool_calls" if message.get("tool_calls") else "stop")
            payload = {
                "choices": [{"message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
            data = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], requests_seen, pending
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _assistant_call(name, args, call_id):
    return json.dumps(
        {
            "content": None,
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}],
        }
    )


def _generator(client):
    return SynthChatGenerator(
        config_dir=ROOT / "SynthChat" / "config",
        scenarios_dir=SCENARIOS,
        rubrics_dir=ROOT / "SynthChat" / "rubrics",
        llm_client=client,
        engine=None,
        environment_validator=EnvironmentValidator(backend="local"),
        enable_stage_validation=False,
    )


def test_lmstudio_provider_drives_example_tool_loading_scenario():
    replies = [
        "Could you water bed-2 every morning at 07:00 for 10 minutes?",
        _assistant_call("load_tool_group", {"group": "watering"}, "call_1"),
        _assistant_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "call_2"),
        json.dumps({"content": "Done. Bed-2 is watered daily at 07:00 for 10 minutes.", "tool_calls": None}),
    ]
    with fake_openai_server(replies) as (port, requests_seen, pending):
        client = LMStudioClient(host="127.0.0.1", port=port, model="local-test-model")
        generator = _generator(client)
        scenario = ScenarioLoader(SCENARIOS).get_scenario("tool_loading_garden_watering")
        result = generator.generate_single(
            scenario_key="tool_loading_garden_watering",
            scenario=scenario,
            max_iterations=1,
            randomize_params=False,
        )

    assert pending == []
    assert all(request["path"] == "/v1/chat/completions" for request in requests_seen)
    assert all(request["body"]["model"] == "local-test-model" for request in requests_seen)

    metadata = result.example["metadata"]
    environment = metadata["environment"]
    assert environment["passed"] is True
    assert environment["final_text_satisfied"] is True
    assert environment["tool_loading"]["loaded_groups"] == ["watering"]
    assert environment["tool_loading"]["counts"]["load"] == 1
    assert result.success is True
    assert result.stage_failures == []

    conversations = result.example["conversations"]
    system = conversations[0]["content"]
    assert conversations[0]["role"] == "system"
    assert '"name": "load_tool_group"' in system and "- watering: Read and change watering schedules" in system
    assert "watering_set_schedule" not in system  # only loaded on demand

    # Each structured request lists only the tools callable at that turn.
    structured = [r["body"]["messages"] for r in requests_seen[1:]]
    first_prompt = structured[0][-1]["content"]
    second_prompt = structured[1][-1]["content"]
    assert "Allowed concrete tools for this task: load_tool_group, garden_list_beds." in first_prompt
    assert (
        "Allowed concrete tools for this task: load_tool_group, garden_list_beds, "
        "watering_get_schedule, watering_set_schedule." in second_prompt
    )
    # The provider asks for JSON by putting the response schema in a system message.
    assert structured[0][0]["role"] == "system" and "You must respond with valid JSON" in structured[0][0]["content"]

    trace = result.example["conversation_trace"]
    feedback = [entry["content"] for entry in trace if entry["kind"] == "tool_feedback"]
    assert 'Loaded tool group \\"watering\\"' in feedback[0]
    assert '\\"name\\": \\"watering_set_schedule\\"' in feedback[0]


def test_missing_catalogue_in_system_prompt_marks_the_example_failed():
    replies = [
        "Please water bed-2 at 07:00 for 10 minutes.",
        _assistant_call("load_tool_group", {"group": "watering"}, "call_1"),
        _assistant_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "call_2"),
        json.dumps({"content": "Done.", "tool_calls": None}),
    ]
    with fake_openai_server(replies) as (port, _requests, _pending):
        generator = _generator(LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"))
        scenario = ScenarioLoader(SCENARIOS).get_scenario("tool_loading_garden_watering")
        scenario = {**scenario, "prompts": {**scenario["prompts"], "assistant_system": "You help a gardener."}}
        result = generator.generate_single(
            scenario_key="tool_loading_garden_watering",
            scenario=scenario,
            max_iterations=1,
            randomize_params=False,
        )
    assert "tool_loading_catalogue" in result.stage_failures
    assert result.success is False


def test_generated_environment_cannot_enable_command_execution():
    """A model-written environment carrying executor settings is rejected."""
    replies = [
        json.dumps(
            {
                "environment": {
                    "tool_loading": {"external_executor": {"argv": ["python", "-c", "print(1)"]}},
                    "assertions": [],
                }
            }
        ),
    ]
    with fake_openai_server(replies) as (port, _requests, _pending):
        generator = _generator(LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"))
        scenario = ScenarioLoader(SCENARIOS).get_scenario("tool_loading_garden_watering")
        scenario = {
            **scenario,
            "environment_mode": "hybrid",
            "environment_generation": {"prompt": "Return the task environment as JSON."},
        }
        with pytest.raises(ValueError, match="can only be enabled by the person"):
            generator.generate_single(
                scenario_key="tool_loading_garden_watering",
                scenario=scenario,
                max_iterations=1,
                randomize_params=False,
            )


def test_lmstudio_provider_drives_the_mid_conversation_example():
    replies = [
        "Thanks! I've just planted lettuce in bed-2. Can you record that and water bed-2 every morning at 07:00 for 10 minutes?",
        _assistant_call("planting_add_crop", {"bed": "bed-2", "crop": "lettuce"}, "call_1"),
        _assistant_call("load_tool_group", {"group": "watering"}, "call_2"),
        _assistant_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "call_3"),
        json.dumps({"content": "Recorded the lettuce and bed-2 is now watered daily at 07:00.", "tool_calls": None}),
    ]
    with fake_openai_server(replies) as (port, requests_seen, pending):
        generator = _generator(LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"))
        scenario = ScenarioLoader(SCENARIOS).get_scenario("tool_loading_garden_midstream")
        result = generator.generate_single(
            scenario_key="tool_loading_garden_midstream",
            scenario=scenario,
            max_iterations=1,
            randomize_params=False,
        )

    assert pending == []
    assert result.success is True and result.stage_failures == []
    environment = result.example["metadata"]["environment"]
    assert environment["passed"] is True
    summary = environment["tool_loading"]
    assert summary["start_loaded_groups"] == ["planting"]
    assert summary["loaded_groups"] == ["planting", "watering"]
    assert summary["counts"]["load"] == 1 and summary["counts"]["needless_load"] == 0
    assert summary["efficiency"]["required_loads"] == ["watering"]
    assert summary["efficiency"]["score"] == 1.0
    assert environment["episode_trace"]["total_tool_calls"] == 3

    conversations = result.example["conversations"]
    assert [message["role"] for message in conversations[:8]] == [
        "system", "user", "assistant", "user", "assistant", "user", "assistant", "user",
    ]
    assert conversations[1]["content"] == "What is planted in bed-1 at the moment?"
    assert "planting_add_crop" in conversations[3]["content"]  # real schemas from the replayed load
    assert conversations[7]["content"].startswith("Thanks! I've just planted lettuce")

    # The first live turn already lists the planting tools loaded earlier, and
    # the teacher sees the earlier exchange.
    structured = [r["body"]["messages"] for r in requests_seen[1:]]
    first_prompt = structured[0][-1]["content"]
    assert (
        "Allowed concrete tools for this task: load_tool_group, garden_list_beds, "
        "planting_list_crops, planting_add_crop." in first_prompt
    )
    teacher_context = json.dumps(structured[0])
    assert "Bed-1 has tomato and basil." in teacher_context

    kinds = [entry["kind"] for entry in result.example["conversation_trace"]]
    assert kinds.count("history_assistant") == 3 and kinds.count("assistant_response") == 4


def test_malformed_history_fails_before_any_model_call():
    with fake_openai_server([]) as (port, requests_seen, _pending):
        generator = _generator(LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"))
        scenario = ScenarioLoader(SCENARIOS).get_scenario("tool_loading_garden_midstream")
        environment = {**scenario["environment"], "history": [{"assistant": "Hello."}]}
        with pytest.raises(ValueError, match="must start with a user turn"):
            generator.generate_single(
                scenario_key="tool_loading_garden_midstream",
                scenario={**scenario, "environment": environment},
                max_iterations=1,
                randomize_params=False,
            )
    assert requests_seen == []


@pytest.mark.parametrize("supplied", [False, True])
def test_proof_sees_the_same_rendered_system_as_the_assistant(supplied, monkeypatch):
    from shared.environments.proof import ProofError, check_proof

    scenario = ScenarioLoader(SCENARIOS).get_scenario("tool_loading_garden_watering")
    if supplied:
        scenario["prompts"]["assistant_system"] += "\nThe gate opens at 05:37."
    env = scenario["environment"]
    env["assertions"].append({"type": "final_text_grounded", "id": "grounded"})
    env["proof"] = {
        "world": "can",
        "solution": [
            {"tool_calls": [{"name": "load_tool_group", "arguments": {"group": "watering"}}]},
            {"tool_calls": [{"name": "watering_set_schedule", "arguments": {"bed": "bed-2", "time": "07:00", "minutes": 10}}]},
            {"assistant": "The gate opens at 05:37."},
        ],
    }
    seen = []

    def record(*args, **kwargs):
        seen.append(kwargs.get("system_prompt"))
        return check_proof(*args, **kwargs)

    monkeypatch.setattr("SynthChat.generator.check_proof", record)
    replies = ["Water bed-2.", json.dumps({"content": "Done.", "tool_calls": None})] if supplied else []
    with fake_openai_server(replies) as (port, requests_seen, _pending):
        generator = _generator(LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"))
        kwargs = dict(scenario_key="tool_loading_garden_watering", scenario=scenario, max_iterations=1, randomize_params=False)
        if supplied:
            result = generator.generate_single(**kwargs)
            assert seen == [result.example["conversations"][0]["content"]]
            assert "{tool_catalogue}" not in seen[0]
        else:
            with pytest.raises(ProofError, match="grounded"):
                generator.generate_single(**kwargs)
            assert requests_seen == []


def test_a_proof_that_does_not_hold_fails_before_any_model_call():
    from shared.environments.proof import ProofError

    scenario = ScenarioLoader(SCENARIOS).get_scenario("tool_loading_garden_watering")
    environment = {
        **scenario["environment"],
        "proof": {
            "world": "can",
            "solution": [
                # Calls a watering tool before loading its group: the world does not hold.
                {"tool_calls": [{"name": "watering_set_schedule", "arguments": {"bed": "bed-2", "time": "07:00", "minutes": 10}}]},
                {"assistant": "Done."},
            ],
        },
    }
    with fake_openai_server([]) as (port, requests_seen, _pending):
        generator = _generator(LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"))
        with pytest.raises(ProofError, match="can world fails"):
            generator.generate_single(
                scenario_key="tool_loading_garden_watering",
                scenario={**scenario, "environment": environment},
                max_iterations=1,
                randomize_params=False,
            )
    assert requests_seen == []
