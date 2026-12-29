"""Judges that name a rubric file: scoring, no-verdict handling and what is saved.

The judge is a fake server speaking the LM Studio API; no model runs.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "synthchat"))

from test_tool_loading_generation import fake_openai_server  # noqa: E402

from SynthChat.generator import ScenarioLoader, SynthChatGenerator  # noqa: E402
from SynthChat.input_snapshot import WorkflowInputSnapshot  # noqa: E402
from SynthChat.judge_rubrics import rubric_source  # noqa: E402
from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from shared.agentic_judge import AgenticTurnJudge  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.judge import JudgeConfig, JudgeService, RubricLoader  # noqa: E402
from shared.llm.providers.lmstudio import LMStudioClient  # noqa: E402
from shared.llm.providers.ollama import OllamaClient  # noqa: E402
from shared.llm.providers.openrouter import OpenRouterClient  # noqa: E402
from shared.rubric_judge import RubricJudge, check_rubric  # noqa: E402
from shared.stage_judges import ConfigurableStageJudge  # noqa: E402

RUBRICS = ROOT / "SynthChat" / "rubrics"
SCENARIOS = ROOT / "SynthChat" / "scenarios"
SCENARIO_KEY = "library_helpdesk_rubric_judge"
USER = "Can I borrow Tide Tables today, and where is it?"
ANSWER = "Yes, one copy is on shelf C4."


def _reply(grounded=1.0, complete=1.0, clear=1.0, **changes):
    scores = {"grounded": grounded, "complete": complete, "clear": clear}
    return {**{key: {"reasoning": f"why {key}", "score": value} for key, value in scores.items()}, **changes}


def _episode():
    call = {"id": "c1", "type": "function", "function": {"name": "catalogue_search", "arguments": '{"title": "Tide Tables"}'}}
    return [USER, json.dumps({"content": None, "tool_calls": [call]}), json.dumps({"content": ANSWER, "tool_calls": None})]


def _generate(replies, *, rubrics_dir=RUBRICS, change=None, prepare=None, validator=EnvironmentValidator(backend="local")):
    scenario = ScenarioLoader(SCENARIOS).get_scenario(SCENARIO_KEY)
    if change:
        change(scenario)
    with fake_openai_server(replies) as (port, requests_seen, pending):
        generator = SynthChatGenerator(
            config_dir=ROOT / "SynthChat" / "config",
            scenarios_dir=SCENARIOS,
            rubrics_dir=rubrics_dir,
            llm_client=LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"),
            engine=None,
            environment_validator=validator,
            enable_stage_validation=False,
        )
        if prepare:
            prepare(generator)
        result = generator.generate_single(scenario_key=SCENARIO_KEY, scenario=scenario, max_iterations=1, randomize_params=False)
    assert pending == []
    return result, [request["body"] for request in requests_seen]


# ---------------------------------------------------------------------------
# In a generated episode
# ---------------------------------------------------------------------------


def test_final_judge_scores_with_the_named_rubric_and_saves_every_dimension():
    result, requests = _generate([*_episode(), json.dumps(_reply(complete=0.6, clear=0.8))])
    assert result.success, result.stage_failures
    judge = result.example["metadata"]["stage_reviews"]["final"]["judge"]
    assert judge["passed"] is True and judge["error"] is None and judge["failed_attempts"] == []
    assert judge["score"] == pytest.approx(0.4 * 1.0 + 0.35 * 0.6 + 0.25 * 0.8)
    assert judge["per_dimension"][1] == {
        "key": "complete", "name": "Answers everything asked", "weight": 0.35, "reasoning": "why complete", "score": 0.6,
    }
    text = (RUBRICS / "helpdesk_answer.yaml").read_text(encoding="utf-8")
    assert judge["rubric"] == {
        "key": "helpdesk_answer", "name": "Help Desk Answer", "version": "1",
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    # The server is asked to enforce the schema: reasoning, then score, per dimension.
    sent = requests[-1]
    schema = sent["response_format"]["json_schema"]["schema"]
    assert sent["response_format"]["type"] == "json_schema" and sent["temperature"] == 0
    assert list(schema["properties"]) == schema["required"] == ["grounded", "complete", "clear"]
    assert list(schema["properties"]["clear"]["properties"]) == ["reasoning", "score"]
    assert f"[assistant]\n{ANSWER}" in sent["messages"][-1]["content"]
    # Only the judge's request changes.
    assert all("response_format" not in request for request in requests[:-1])


def test_a_failed_floor_fails_the_example_whatever_the_total():
    result, _ = _generate([*_episode(), json.dumps(_reply(grounded=0.5))])
    review = result.example["metadata"]["stage_reviews"]["final"]
    assert review["judge"]["score"] == pytest.approx(0.8)  # above pass_threshold 0.75
    assert review["judge"]["failed_floors"] == ["grounded"]
    assert review["judge"]["passed"] is False and "unjudged" not in review
    assert result.stage_failures == ["final"]


def test_no_verdict_is_neither_a_zero_nor_a_pass():
    broken = '{"grounded": {"reasoning": "invented the shelf", "score": 0.0'
    missing = _reply()
    del missing["clear"]
    result, _ = _generate([*_episode(), broken, json.dumps(missing)])
    review = result.example["metadata"]["stage_reviews"]["final"]
    judge = review["judge"]
    assert (judge["passed"], judge["score"], judge["per_dimension"]) == (None, None, [])
    assert "clear is missing" in judge["error"]
    assert [attempt["raw_reply"] for attempt in judge["failed_attempts"]] == [broken, json.dumps(missing)]
    assert review["unjudged"] is True and result.success is False
    assert result.example["metadata"]["labels"]["filter"]["kto_candidate_label"] is None


def test_a_retry_that_passes_keeps_the_reply_it_replaced():
    broken = '<think>hm</think>{"grounded": {"reasoning": "invented the shelf", "score": 0.0'
    result, _ = _generate([*_episode(), broken, json.dumps(_reply())])
    judge = result.example["metadata"]["stage_reviews"]["final"]["judge"]
    assert judge["passed"] is True and judge["metadata"]["attempt"] == 2
    assert [attempt["raw_reply"] for attempt in judge["failed_attempts"]] == [broken]


def test_in_loop_judge_uses_the_same_rubric_and_saves_each_step():
    def in_loop(scenario):
        del scenario["final_judge"]
        scenario["judge"] = {"in_loop": {"rubric": "helpdesk_answer"}}

    user, call, answer = _episode()
    result, requests = _generate([user, call, json.dumps(_reply(0.5)), answer, json.dumps(_reply())], change=in_loop)
    trace = result.example["metadata"]["judge"]["trace"]
    assert [(entry["turn_index"], entry["passed"], entry["failed_floors"]) for entry in trace] == [
        (1, False, ["grounded"]), (2, True, []),
    ]
    assert trace[0]["per_dimension"][0]["reasoning"] == "why grounded"
    assert trace[0]["rubric"]["key"] == "helpdesk_answer"
    # A score never steers the episode.
    assert result.success, result.stage_failures
    assert "catalogue_search" in requests[2]["messages"][-1]["content"]


def _rows(result):
    """The training rows of an example, by export."""
    row = json.loads(json.dumps(result.example))
    kto = proj._build_kto_row(Path("run.jsonl"), 0, row)
    grpo = proj._build_grpo_row(Path("run.jsonl"), 0, row)
    return {
        "kto": [kto] if kto else [],
        "grpo": [grpo] if grpo else [],
        "sft": proj._build_sft_turn_rows(Path("run.jsonl"), 0, row),
        "sft_full": [item for item in [proj._build_sft_row(Path("run.jsonl"), 0, row)] if item],
    }


@pytest.mark.parametrize("replies", [["no idea", json.dumps(_reply())], [json.dumps(_reply()), "no idea"], ["no idea"] * 2])
def test_an_in_loop_judge_without_a_verdict_keeps_the_example_out_of_positive_rows(replies):
    def in_loop(scenario):
        del scenario["final_judge"]
        scenario["judge"] = {"in_loop": {"rubric": "helpdesk_answer", "max_retries": 1}}

    user, call, answer = _episode()
    result, _ = _generate([user, call, replies[0], answer, replies[1]], change=in_loop)
    metadata = result.example["metadata"]
    assert result.success is False and result.stage_failures == ["judge_in_loop"]
    unjudged = [turn for turn, reply in enumerate(replies, start=1) if reply == "no idea"]
    assert metadata["stage_reviews"]["judge_in_loop"]["unjudged_steps"] == unjudged
    assert metadata["labels"]["filter"]["kto_candidate_label"] is None
    assert not any(_rows(result).values())

    judged, _ = _generate([user, call, json.dumps(_reply()), answer, json.dumps(_reply())], change=in_loop)
    assert judged.success and "judge_in_loop" not in judged.example["metadata"].get("stage_reviews", {})
    assert all(_rows(judged).values())


def test_a_repaired_episode_keeps_what_its_in_loop_judge_said():
    """The improver replaces an answer that failed the environment. The missing verdict stays missing."""
    def in_loop(scenario):
        del scenario["final_judge"]
        scenario["judge"] = {"in_loop": {"rubric": "helpdesk_answer", "max_retries": 1}}
        scenario["rubrics"] = {"response": ["response_quality"]}

    call = json.loads(_episode()[1])["tool_calls"]

    def improver_repairs(generator):
        generator.enable_stage_validation = True

        def repair(example, stage, rubrics, max_iterations, prompt_context=None, environment_config=None):
            repaired = {**example, "conversations": [dict(message) for message in example["conversations"]]}
            if prompt_context is not None:  # the repair of a failed environment
                repaired["conversations"][-1] = {"role": "assistant", "content": None, "tool_calls": call}
            return repaired, 1, True

        generator._improve_stage = repair

    guess = json.dumps({"content": "Yes, it is in.", "tool_calls": None})
    results = [
        _generate([USER, guess, reply], change=in_loop, prepare=improver_repairs)[0]
        for reply in ("no idea LOST", json.dumps(_reply()))
    ]
    unjudged, judged = results
    for result in results:
        assert result.example["metadata"]["environment"]["passed"] is True  # repaired
        assert len(result.example["metadata"]["judge"]["trace"]) == 1
    assert unjudged.success is False and unjudged.stage_failures == ["judge_in_loop"]
    assert unjudged.example["metadata"]["labels"]["filter"]["kto_candidate_label"] is None
    assert unjudged.example["metadata"]["judge"]["trace"][0]["failed_attempts"][0]["raw_reply"] == "no idea LOST"
    assert not any(_rows(unjudged).values())
    assert judged.success is True


def test_an_in_loop_rubric_without_a_loop_is_refused_before_any_model_call():
    def without_loop(scenario):
        scenario["judge"] = {"in_loop": {"rubric": "helpdesk_answer"}}
        scenario["environment"]["loop"] = {**scenario["environment"]["loop"], "enabled": False}

    def switched_off(scenario):
        without_loop(scenario)
        scenario["judge"]["in_loop"]["enabled"] = False

    with pytest.raises(ValueError, match="judge.in_loop.rubric judges the steps of the tool loop, and the loop is off"):
        _generate([], change=without_loop)
    with pytest.raises(ValueError, match="the loop is off"):
        _generate([], change=lambda scenario: scenario.update(judge={"in_loop": {"rubric": "helpdesk_answer"}}), validator=None)
    _generate([USER, json.dumps({"content": ANSWER, "tool_calls": None}), json.dumps(_reply())], change=switched_off)


def test_no_verdict_is_never_a_success_even_when_the_judge_is_not_enforced():
    def relaxed(scenario):
        scenario["final_judge"] = {"enforce": False, "judge": {"rubric": "helpdesk_answer", "max_retries": 1}}

    unjudged, _ = _generate([*_episode(), "no idea"], change=relaxed)
    assert unjudged.stage_failures == ["final"]
    assert unjudged.example["metadata"]["labels"]["filter"]["kto_candidate_label"] is None
    assert not any(_rows(unjudged).values())
    # A real fail is still let through, as enforce: false asks.
    failed, _ = _generate([*_episode(), json.dumps(_reply(0.0))], change=relaxed)
    assert failed.success is True


HAND_WRITTEN = {"enabled": True, "max_retries": 2}


@pytest.mark.parametrize("in_loop", [{"rubric": "helpdesk_answer", "max_retries": 2}, {**HAND_WRITTEN, "prompt": "Judge."}])
def test_lost_replies_are_saved_but_never_in_a_later_prompt(in_loop):
    def both(scenario):
        scenario["judge"] = {"in_loop": in_loop}
        prompt = "{environment_result_json}\n{payload_json}\n{conversation_trace_json}"
        scenario["final_judge"] = {"judge": {**HAND_WRITTEN, "prompt": prompt}}

    fine = _reply() if "rubric" in in_loop else {"passed": True, "feedback_to_model": ""}
    lost = '{"grounded": "INVENTED A FACT"'
    user, call, answer = _episode()
    last = json.dumps({"passed": True, "score": 1.0, "feedback": "ok"})
    result, requests = _generate([user, call, lost, json.dumps(fine), answer, json.dumps(fine), last], change=both)
    assert result.success, result.stage_failures
    assert "INVENTED A FACT" in json.dumps(result.example["metadata"]["judge"]["trace"])
    assert not [request for request in requests if "INVENTED" in json.dumps(request) or "failed_attempts" in json.dumps(request)]


# ---------------------------------------------------------------------------
# Errors before any model call
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "judge,error",
    [
        ({"rubric": "no_such_rubric"}, "final_judge.judge: Rubric file not found"),
        ({"rubric": "../helpdesk_answer"}, "Invalid rubric key"),
        ({"rubric": ""}, "rubric must be the name of a rubric file"),
        ({"rubric": "response_quality"}, "has no dimensions"),
        ({"rubric": "helpdesk_answer", "prompt": "Judge it."}, "prompt belongs in the rubric file"),
        ({"rubric": "helpdesk_answer", "output_schema": {}}, "output_schema belongs in the rubric file"),
        ({"rubric": "helpdesk_answer", "min_quality_score": 0.9}, "min_quality_score belongs in the rubric file"),
        ({"rubric": "helpdesk_answer", "max_retries": 0}, "max_retries must be a whole number, 1 or more"),
        ({"rubric": "helpdesk_answer", "temperature": "low"}, "temperature must be a number"),
    ],
)
def test_a_judge_that_cannot_use_its_rubric_fails_before_any_model_call(judge, error):
    with pytest.raises(ValueError, match=error):
        _generate([], change=lambda scenario: scenario.update(final_judge={"judge": judge}))


@pytest.mark.parametrize(
    "scenario,error",
    [
        ({"final_judge": {"rubric": "helpdesk_answer"}}, "final_judge.rubric is not read"),
        ({"judge": {"rubric": "helpdesk_answer"}}, "judge.rubric is not read"),
        ({"judge": {"in_loop": {"rubric": "helpdesk_answer", "feedback_visible_to_model": True}}}, "not supported with a rubric"),
    ],
)
def test_misplaced_or_unsupported_settings_are_named(scenario, error):
    with pytest.raises(ValueError, match=error):
        _generate([], change=lambda config: config.update(scenario))


def _rubric(change=lambda data: None):
    import yaml

    data = yaml.safe_load((RUBRICS / "helpdesk_answer.yaml").read_text(encoding="utf-8"))
    change(data)
    return RubricLoader.parse("helpdesk_answer", yaml.safe_dump(data).encode("utf-8"))


@pytest.mark.parametrize(
    "change,error",
    [
        (lambda data: data.update(judge_prompt="{transcipt}"), r"uses \{transcipt\}, which this judge does not fill"),
        (lambda data: data.update(pass_threshold=75), "pass_threshold must be a number from 0.0 to 1.0"),
        (lambda data: data.update(pass_threshold=True), "pass_threshold must be a number, got True"),
        (lambda data: data["quality_gate"].update(floor_dims=["honest"]), "names 'honest', which is not one of its dimensions"),
        (lambda data: data["quality_gate"].pop("floor_threshold"), "floor_threshold must be a number"),
        (lambda data: data["quality_gate"].update(floor_dim=["clear"]), "unknown entry: 'floor_dim'"),
        (lambda data: data["dimensions"][0].pop("weight"), "missing 'weight'"),
        (lambda data: data["dimensions"][0].update(weight=float("nan")), "'grounded' weight must be a number, 0 or more"),
        (lambda data: data["dimensions"][0].update(weight=float("inf")), "'grounded' weight must be a number"),
        (lambda data: data["dimensions"][0].update(weight=True), "'grounded' weight must be a number"),
        (lambda data: data["quality_gate"].update(quality_weights={"clear": float("nan")}), "quality_weights 'clear' must be"),
        (lambda data: data["dimensions"][1].update(key="grounded"), "all different"),
        (lambda data: data["dimensions"][1].pop("name"), "dimension 'complete' needs a name"),
        (lambda data: data["dimensions"][2].update(name="  "), "dimension 'clear' needs a name"),
        (lambda data: data.update(dimensions=[{"name": "x"}]), "must be a list of entries with a 'key'"),
    ],
)
def test_a_rubric_that_cannot_be_scored_is_rejected(change, error):
    with pytest.raises(ValueError, match=error):
        check_rubric(_rubric(change), ["transcript", "environment_issues_json"])


def test_a_snapshot_must_hold_the_named_rubric():
    raw = (RUBRICS / "helpdesk_answer.yaml").read_bytes()
    snapshot = WorkflowInputSnapshot(documents=(("rubric", "rubric:helpdesk_answer", raw),))
    load = rubric_source(Path("unused"), snapshot)
    assert load("helpdesk_answer") == RubricLoader(RUBRICS).load("helpdesk_answer")
    with pytest.raises(ValueError, match="absent from the input snapshot"):
        load("other")


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


class _Client:
    provider_name, model_name = "fake", "judge"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def structured_output(self, messages, schema, **kwargs):
        self.seen.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return type("Reply", (), {"value": reply})()


@pytest.mark.parametrize(
    "bad,problem",
    [
        ({"score": 1.0}, "clear has no reasoning"),
        ({"reasoning": "  ", "score": 1.0}, "clear has no reasoning"),
        ({"reasoning": "ok"}, "clear has no numeric score"),
        ({"reasoning": "ok", "score": "0.9"}, "clear has no numeric score"),
        ({"reasoning": "ok", "score": True}, "clear has no numeric score"),
        ({"reasoning": "ok", "score": float("nan")}, "clear has no numeric score"),
        ({"reasoning": "ok", "score": 9}, "clear scores 9, outside 0.0 to 1.0"),
        (0.9, "clear is not an object"),
        (None, "clear is missing"),
    ],
)
def test_a_malformed_dimension_gives_no_verdict(bad, problem):
    verdict = RubricJudge(rubric=_rubric(), llm_clients=[_Client({**_reply(), "clear": bad})], max_retries=1).judge({})
    assert (verdict.passed, verdict.score) == (None, None) and problem in verdict.error


@pytest.mark.parametrize(
    "reply,problem",
    [
        ({**_reply(), "honesty": {"reasoning": "lied", "score": 0.0}}, "items the rubric does not: honesty"),
        ({**_reply(), "passed": False}, "items the rubric does not: passed"),
        ({**_reply(), "clear": {"reasoning": "ok", "score": 1.0, "passed": False}}, "clear has extra fields (passed)"),
    ],
)
def test_a_reply_that_says_more_than_the_rubric_asks_gives_no_verdict(reply, problem):
    verdict = RubricJudge(rubric=_rubric(), llm_clients=[_Client(reply)], max_retries=1).judge({})
    assert (verdict.passed, verdict.score) == (None, None) and problem in verdict.error
    assert json.loads(verdict.failed_attempts[0]["raw_reply"]) == reply


def _first_read(client, message):
    """What a client keeps of one reply sent by its own server format."""
    replies = {"choices": [{"message": message, "finish_reason": "stop"}], "message": message}
    client._make_request = lambda _payload: replies
    return RubricJudge(rubric=_rubric(), llm_clients=[client], max_retries=1).judge({})


def _clients():
    return [
        LMStudioClient(model="m"), OllamaClient(model="m"),
        OpenRouterClient(api_key="unused", model="m"),
    ]


@pytest.mark.parametrize("client", _clients(), ids=lambda client: client.provider_name)
def test_an_item_sent_twice_gives_no_verdict_and_keeps_the_text(client):
    good = json.dumps(_reply())
    twice = '{"grounded": {"reasoning": "invented", "score": 0.0}, ' + good[1:]
    verdict = _first_read(client, {"content": twice})
    assert verdict.passed is None and "'grounded' twice" in verdict.error
    assert verdict.failed_attempts[0]["raw_reply"] == twice
    assert _first_read(client, {"content": good}).passed is True


@pytest.mark.parametrize("client", _clients(), ids=lambda client: client.provider_name)
@pytest.mark.parametrize("field", ["reasoning_content", "reasoning", "thinking"])
@pytest.mark.parametrize("content", [{"content": ""}, {"content": None}, {}], ids=["empty", "null", "absent"])
def test_a_reply_that_was_only_thinking_is_kept_and_marked(client, field, content):
    verdict = _first_read(client, {**content, field: "It invented the shelf."})
    assert verdict.passed is None
    assert verdict.failed_attempts[0]["raw_reply"] == "<think>It invented the shelf.</think>"
    assert _first_read(client, {**content, field: ""}).failed_attempts[0]["raw_reply"] is None


def _unsloth(reply):
    from shared.llm.providers.unsloth import UnslothClient
    from shared.llm.usage import LLMCompletionV1

    client = UnslothClient.__new__(UnslothClient)
    client._adapter_path, client._model = Path("adapter"), None
    client.chat = lambda *_, **__: LLMCompletionV1(reply, None)
    return client


GOOD, BAD = json.dumps(_reply()), json.dumps(_reply(0.0))


@pytest.mark.parametrize(
    "reply,passed",
    [
        (f"<think>Draft: ```json\n{GOOD}\n```</think>```json\n{BAD}\n```", False),  # the final answer counts
        (f"<think>{BAD}</think>{GOOD}", True),
        (f"```json\n{GOOD}\n```\nOn reflection:\n```json\n{BAD}\n```", None),  # two answers
        (f"{GOOD}\nNo, wait: {BAD[:60]}", None),  # a second one that broke off
        (f"<think>{GOOD}", None),  # never got to an answer
        (f"Here it is: ```json\n{GOOD}\n``` Done.", True),
        (json.dumps({**_reply(), "clear": {"reasoning": "It says ```x``` {y}.", "score": 1.0}}), True),
    ],
)
def test_the_unsloth_client_reads_the_final_answer_or_none(reply, passed):
    verdict = RubricJudge(rubric=_rubric(), llm_clients=[_unsloth(reply)], max_retries=1).judge({})
    assert verdict.passed is passed
    if passed is None:
        assert verdict.failed_attempts[0]["raw_reply"] == reply


def test_other_callers_of_the_unsloth_client_read_as_before():
    fenced = f"```json\n{GOOD}\n```\n```json\n{BAD}\n```"
    assert _unsloth(fenced).structured_output([{"role": "user", "content": "u"}], {}).value == _reply()


def test_a_total_exactly_at_the_threshold_passes():
    def even(data):
        data.update(pass_threshold=0.7)
        for dimension, weight in zip(data["dimensions"], (0.1, 0.2, 0.7)):
            dimension["weight"] = weight

    verdict = RubricJudge(rubric=_rubric(even), llm_clients=[_Client(_reply(0.7, 0.7, 0.7))]).judge({})
    assert verdict.passed is True and verdict.score == 0.7


def test_a_fallback_client_is_asked_and_both_are_named():
    first, second = _Client(RuntimeError("down")), _Client(_reply())
    verdict = RubricJudge(rubric=_rubric(), llm_clients=[first, second], max_retries=1).judge({"transcript": "{environment_issues_json}"})
    assert verdict.passed is True and verdict.metadata["client_index"] == 1
    assert verdict.failed_attempts[0]["error"] == "down" and verdict.failed_attempts[0]["raw_reply"] is None
    assert second.seen[0]["enforce_schema"] is True


def test_other_users_of_the_shared_judge_are_unchanged():
    client = _Client({"grounded": {"score": 1.0}})
    result = JudgeService(client, JudgeConfig()).judge("p", [_rubric(lambda data: data.pop("quality_gate"))])
    assert (result.passed, result.scores[0].score) == (False, pytest.approx(0.4))
    assert "enforce_schema" not in client.seen[0]


@pytest.mark.parametrize("judge_class", [ConfigurableStageJudge, AgenticTurnJudge])
def test_hand_written_judges_keep_a_lost_reply_and_change_nothing_else(judge_class):
    from shared.llm.exceptions import LLMResponseError

    good = {"passed": True, "score": 0.9, "feedback": "fine"}
    lost = LLMResponseError("not JSON", raw_response='{"passed": false')
    retried = judge_class(llm_client=_Client(lost, good), prompt_template="p").judge({})
    assert retried.passed is True
    assert retried.metadata["failed_attempts"][0]["raw_reply"] == '{"passed": false'
    clean = judge_class(llm_client=_Client(good), prompt_template="p").judge({})
    assert "failed_attempts" not in clean.metadata


def test_repeating_judge_stream_never_supplies_a_partial_grade(monkeypatch):
    import requests

    calls = []

    class Repeating(requests.Response):
        def iter_content(self, **kwargs):
            for field, fragment in [("content", json.dumps(_reply())), ("reasoning", "private " * 300)]:
                yield b"data: " + json.dumps({"choices": [{"delta": {field: fragment}}]}).encode() + b"\n\n"

        def close(self):
            calls.append("closed")

    def post(*args, **kwargs):
        assert kwargs["stream"] and kwargs["json"]["stream"]
        response = Repeating()
        response.status_code = 200
        return response

    monkeypatch.setattr(requests, "post", post)
    client = LMStudioClient(loop_guard_seconds=15)
    verdict = RubricJudge(rubric=_rubric(), llm_clients=[client], max_retries=2).judge({})
    assert verdict.passed is None and verdict.score is None
    assert len(verdict.failed_attempts) == 2 and "repetition" in verdict.error
    stage = ConfigurableStageJudge(llm_client=client, prompt_template="grade", max_retries=1).judge({})
    assert stage.passed is False and "repetition" in stage.error
    for attempt in verdict.failed_attempts + stage.metadata["failed_attempts"]:
        assert attempt["raw_reply"] is None and "private" not in attempt["error"]
    assert calls == ["closed"] * 3
