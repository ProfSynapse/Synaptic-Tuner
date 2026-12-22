"""The episode id is saved, and no model is ever shown it."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_tool_list_sft import SCENARIO_KEY, _call  # noqa: E402
from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.engine import ImprovementEngine  # noqa: E402
from SynthChat.generator import ScenarioLoader, SynthChatGenerator  # noqa: E402
from SynthChat.services.scope_handlers.response_handler import ResponseHandler  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.environments.external_executor import ExternalToolExecutor, ExternalToolExecutorConfig  # noqa: E402
from shared.llm.providers.lmstudio import LMStudioClient  # noqa: E402

SCENARIOS = ROOT / "SynthChat" / "scenarios"
FINE = json.dumps({"passed": True, "score": 1.0, "feedback": "ok", "hard_failure": False, "should_stop": False,
                   "feedback_to_model": "", "feedback_for_trace": ""})


def _generate():
    argv = [sys.executable, str(ROOT / "examples" / "tool_executor" / "garden_checker.py")]
    config = ExternalToolExecutorConfig.from_mapping({"argv": argv, "timeout_seconds": 20, "send_episode_id": True})
    scenario = {
        **ScenarioLoader(SCENARIOS).get_scenario(SCENARIO_KEY),
        "judge": {"in_loop": {"enabled": True, "prompt": "PREVIEW {environment_preview_json} STEP {environment_step_json}"}},
        "final_judge": {"judge": {"enabled": True, "prompt": "RESULT {environment_result_json} ALL {payload_json}"}},
    }
    replies = [
        "Water bed-2 at 07:00 for 10 minutes.",
        _call("load_tool_group", {"group": "watering"}, "c1"), FINE,
        _call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "c2"), FINE,
        json.dumps({"content": "Done.", "tool_calls": None}), FINE,
        FINE,
    ]
    with fake_openai_server(replies) as (port, requests_seen, pending):
        result = SynthChatGenerator(
            config_dir=ROOT / "SynthChat" / "config", scenarios_dir=SCENARIOS, rubrics_dir=ROOT / "SynthChat" / "rubrics",
            llm_client=LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"), engine=None,
            environment_validator=EnvironmentValidator(backend="local", external_executor=ExternalToolExecutor(config)),
            enable_stage_validation=False,
        ).generate_single(scenario_key=SCENARIO_KEY, scenario=scenario, max_iterations=1, randomize_params=False)
    assert pending == [] and result.success, result.stage_failures
    return result, [json.dumps(request["body"]) for request in requests_seen]


def test_no_model_or_judge_request_has_the_episode_id():
    result, requests = _generate()
    environment = result.example["metadata"]["environment"]
    assert len(environment["episode_id"]) == 32
    # The judges did get the rest of the result.
    assert "executed_tools" in requests[-1] and "PREVIEW" in requests[2]
    assert not [request for request in requests if environment["episode_id"] in request or "episode_id" in request]


def test_the_improver_and_its_judge_are_not_shown_it_either():
    context = {"environment_result": {"passed": False, "issues": ["late"], "episode_id": "e" * 32}}
    example = {"conversations": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}
    engine = ImprovementEngine(
        llm_client=SimpleNamespace(provider_name="fake"), rubrics_dir=ROOT / "SynthChat" / "rubrics",
        config_path=ROOT / "SynthChat" / "config" / "validation.yaml", enable_interactions=False,
    )
    values = ResponseHandler(engine.scope_config, engine.scope_extractor).build_prompt_variables(example, {}, context)
    improver = values["environment_result_json"]
    assert json.loads(improver) == {"passed": False, "issues": ["late"]}
    judge = "\n".join(engine._build_judge_prompt(example, [{"key": "r"}], {}, context))
    assert '"late"' in judge and "episode_id" not in judge
