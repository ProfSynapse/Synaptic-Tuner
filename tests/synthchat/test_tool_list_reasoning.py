"""Native teacher, captured reasoning, and per-step rendering with the real template.

The teacher answers natively (``assistant_generation.mode: native``): each
request is exactly what the trained model will be sent (messages plus the
tool list in force, ``tool_choice: auto``), and the server's separated
reasoning is kept per step. Per-turn SFT rows carry only the target step's
reasoning; earlier steps render as empty think blocks, as a harness that never
sends reasoning back shows them; the loss covers only the target step's
reasoning, the think close, the call or text, and the end token.

The chat template fixture is the Qwen3.5 template (Apache-2.0) from the
Qwen/Qwen3.5-4B checkpoint at revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
(``chat_template.jinja``; ``tokenizer_config.json`` carries the same text).
A fake local server stands in for the model; nothing is downloaded.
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
from SynthChat.scripts import project_rollout_datasets as proj  # noqa: E402
from shared.environments import EnvironmentValidator  # noqa: E402
from shared.llm.providers.lmstudio import LMStudioClient  # noqa: E402
from shared.sft_preprocessing import materialize_sft_example  # noqa: E402

TEMPLATE_PATH = ROOT / "tests" / "fixtures" / "chat_templates" / "qwen3_5_chat_template.jinja"
TEMPLATE_SHA256 = "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715"
SCENARIOS = ROOT / "SynthChat" / "scenarios"
SCENARIO_KEY = "tool_loading_garden_watering_native"
USER = "Please water bed-2 every morning at 07:00 for 10 minutes."


def _template() -> str:
    return TEMPLATE_PATH.read_bytes().decode("utf-8")


def test_template_fixture_is_the_pinned_checkpoint_template():
    assert hashlib.sha256(TEMPLATE_PATH.read_bytes()).hexdigest() == TEMPLATE_SHA256
    assert len(_template()) == 7756


def _tokenizer():
    from tokenizers import Tokenizer, decoders, models
    from tokenizers.pre_tokenizers import ByteLevel
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(ByteLevel.alphabet())
    backend = Tokenizer(models.BPE(vocab={symbol: index for index, symbol in enumerate(alphabet)}, merges=[]))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    tokenizer.eos_token = "<|im_end|>"
    tokenizer.chat_template = _template()
    return tokenizer


def _native_call(name, args, call_id):
    return {"type": "function", "id": call_id, "function": {"name": name, "arguments": json.dumps(args)}}


NATIVE_REPLIES = [
    {"content": "", "reasoning_content": "The user wants watering set up. I need the watering group.",
     "tool_calls": [_native_call("load_tool_group", {"group": "watering"}, "call_a")]},
    {"content": "", "reasoning_content": "",
     "tool_calls": [_native_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "call_b")]},
    {"content": "Done: bed-2 is watered every morning at 07:00 for 10 minutes.", "reasoning_content": ""},
]


def _generate(native_replies=NATIVE_REPLIES, teacher_guidance=None, **options):
    with fake_openai_server([USER, *native_replies]) as (port, requests_seen, pending):
        generator = SynthChatGenerator(
            config_dir=ROOT / "SynthChat" / "config",
            scenarios_dir=SCENARIOS,
            rubrics_dir=ROOT / "SynthChat" / "rubrics",
            llm_client=LMStudioClient(host="127.0.0.1", port=port, model="local-test-model"),
            engine=None,
            environment_validator=EnvironmentValidator(backend="local"),
            enable_stage_validation=False,
        )
        scenario = ScenarioLoader(SCENARIOS).get_scenario(SCENARIO_KEY)
        if teacher_guidance is not None:
            scenario = {**scenario, "assistant_generation": {**scenario["assistant_generation"], "teacher_guidance": teacher_guidance}}
        scenario = {**scenario, **options}
        result = generator.generate_single(
            scenario_key=SCENARIO_KEY,
            scenario=scenario,
            max_iterations=1,
            randomize_params=False,
        )
    return result, requests_seen, pending


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def test_native_teacher_sees_exactly_the_model_inputs_and_reasoning_is_kept():
    result, requests_seen, pending = _generate()
    assert pending == []
    assert result.success is True and result.stage_failures == []
    native_requests = [request["body"] for request in requests_seen[1:]]
    assert len(native_requests) == 3
    system = native_requests[0]["messages"][0]["content"]
    for body in native_requests:
        assert body["tool_choice"] == "auto"
        assert body["messages"][0]["content"] == system  # nothing added for the teacher
        assert "valid JSON" not in json.dumps(body["messages"])  # no response schema
        assert all("reasoning_content" not in message for message in body["messages"])  # never sent back
    assert [tool["function"]["name"] for tool in native_requests[0]["tools"]] == ["garden_list_beds", "load_tool_group"]
    assert "watering_set_schedule" in [tool["function"]["name"] for tool in native_requests[1]["tools"]]
    # After the environment passes the model replies on its own: no final-text request.
    assert [message["role"] for message in native_requests[2]["messages"]] == [
        "system", "user", "assistant", "tool", "assistant", "tool",
    ]

    trace = result.example["conversation_trace"]
    steps = [turn for turn in trace if turn["kind"] == "assistant_response"]
    assert [turn["follows"] for turn in steps] == ["user", "tool", "tool"]
    assert steps[0]["raw"]["reasoning_content"].startswith("The user wants watering")
    assert steps[1]["raw"]["reasoning_content"] == ""
    assert not any(turn["kind"] == "final_text_request" for turn in trace)
    assert result.example["metadata"]["environment"]["native_teacher"] == {
        "steps": 3, "invalid_calls": 0, "truncated_replies": 0, "resend_reasoning": False,
    }


def test_teacher_guidance_reaches_the_teacher_only():
    guidance = "Lead with the result. No emoji."
    result, requests_seen, pending = _generate(teacher_guidance=guidance)
    assert pending == [] and result.success is True
    plain, _, _ = _generate()
    saved_system = result.example["conversations"][0]["content"]
    assert saved_system == plain.example["conversations"][0]["content"]
    for request in requests_seen[1:]:
        assert request["body"]["messages"][0]["content"] == f"{saved_system}\n\n{guidance}"
    assert guidance not in json.dumps(result.example["conversations"])
    assert guidance not in json.dumps(result.example["conversation_trace"])
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, _row(result))
    assert rows and all(guidance not in json.dumps(row) for row in rows)
    summary = result.example["metadata"]["environment"]["native_teacher"]
    assert summary["teacher_guidance_sha256"] == hashlib.sha256(guidance.encode("utf-8")).hexdigest()


def test_malformed_native_call_is_rejected_and_counted():
    bad = [{"content": "", "reasoning_content": "x",
            "tool_calls": [{"type": "function", "id": "c", "function": {"name": "load_tool_group", "arguments": "{group:"}}]}]
    result, _, _ = _generate(bad)
    assert "native_call_invalid" in result.stage_failures
    assert result.example["metadata"]["environment"]["native_teacher"]["invalid_calls"] == 1


@pytest.mark.parametrize("cut_at", [0, 2])
def test_a_reply_cut_off_at_the_token_limit_is_rejected_and_counted(cut_at):
    replies = [dict(reply) for reply in NATIVE_REPLIES]
    replies[cut_at] = {**replies[cut_at], "finish_reason": "length"}
    result, _, _ = _generate(replies[: cut_at + 1])
    assert "native_reply_truncated" in result.stage_failures
    assert result.success is False
    summary = result.example["metadata"]["environment"]["native_teacher"]
    assert summary["truncated_replies"] == 1 and summary["steps"] == cut_at + 1


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------


def _row(result):
    return {
        "metadata": result.example["metadata"],
        "conversation_trace": result.example["conversation_trace"],
        "conversations": result.example["conversations"],
    }


def test_per_turn_rows_carry_only_the_target_reasoning_and_record_it():
    result, _, _ = _generate()
    stats = {}
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, _row(result), reasoning_stats=stats)
    assert [row["metadata"]["turn_index"] for row in rows] == [1, 2, 3]
    for row in rows:
        assistants = [m for m in row["conversations"] if m["role"] == "assistant"]
        assert all("reasoning_content" not in m for m in assistants[:-1])
        assert "reasoning_content" in assistants[-1]
    assert [row["metadata"]["step_follows"] for row in rows] == ["user", "tool", "tool"]
    assert [row["metadata"]["reasoning_empty"] for row in rows] == [False, True, True]
    assert [row["metadata"]["step_follows_detail"] for row in rows] == ["user", "load", "result"]
    assert [row["metadata"]["final_answer"] for row in rows] == [False, False, True]
    assert rows[0]["metadata"]["reasoning_tokens_estimated"] is True
    summary = proj.reasoning_summary(stats)
    assert summary["accepted"] == 3
    assert summary["step_user"]["targets"] == 1 and summary["step_user"]["empty"] == 0
    assert summary["step_load"] == {"targets": 1, "empty": 1, "tokens_min_median_max": [0, 0, 0]}
    assert summary["step_final_answer"]["targets"] == 1


def test_a_step_after_a_refused_call_is_recorded_as_following_an_error():
    replies = [
        NATIVE_REPLIES[0],
        {"content": "", "reasoning_content": "",
         "tool_calls": [_native_call("watering_set_schedule", {"bed": "bed-2", "time": "7am", "minutes": 10}, "call_x")]},
        {"content": "", "reasoning_content": "The time must be HH:MM.",
         "tool_calls": [_native_call("watering_set_schedule", {"bed": "bed-2", "time": "07:00", "minutes": 10}, "call_y")]},
        NATIVE_REPLIES[2],
    ]
    result, _, _ = _generate(replies)
    steps = [turn for turn in result.example["conversation_trace"] if turn["kind"] == "assistant_response"]
    assert [turn["follows_detail"] for turn in steps] == ["user", "load", "error", "result"]


@pytest.mark.parametrize(
    "options, kept",
    [
        (proj.ReasoningOptions(required="always"), [1]),
        (proj.ReasoningOptions(required="never"), [1, 2, 3]),
        (proj.ReasoningOptions(max_tokens=5), [2, 3]),
        (proj.ReasoningOptions(leak_patterns=[r"watering group"]), [2, 3]),
    ],
)
def test_reasoning_policy_and_filters_reject_targets_without_truncating(options, kept):
    result, _, _ = _generate()
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, _row(result), reasoning=options)
    assert [row["metadata"]["turn_index"] for row in rows] == kept
    for row in rows:
        target = [m for m in row["conversations"] if m["role"] == "assistant"][-1]
        assert target["reasoning_content"] in {"", NATIVE_REPLIES[0]["reasoning_content"]}


def test_empty_reasoning_after_a_user_message_is_rejected_by_default():
    replies = [dict(NATIVE_REPLIES[0], reasoning_content=""), *NATIVE_REPLIES[1:]]
    result, _, _ = _generate(replies)
    stats = {}
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, _row(result), reasoning_stats=stats)
    assert [row["metadata"]["turn_index"] for row in rows] == [2, 3]
    assert stats["reasoning_missing"] == 1


def test_earlier_reasoning_can_be_kept_and_full_rows_drop_reasoning_episodes():
    result, _, _ = _generate()
    rows = proj._build_sft_turn_rows(
        Path("run.jsonl"), 0, _row(result), reasoning=proj.ReasoningOptions(include_earlier=True),
    )
    first = [m for m in rows[1]["conversations"] if m["role"] == "assistant"][0]
    assert first["reasoning_content"].startswith("The user wants watering")
    stats = {}
    assert proj._build_sft_row(Path("run.jsonl"), 0, _row(result), tool_loading_stats=stats) is None
    assert stats["dropped_reasoning_episodes"] == 1


# ---------------------------------------------------------------------------
# Rendering with the real template
# ---------------------------------------------------------------------------


def test_each_step_renders_earlier_steps_empty_and_trains_only_the_target():
    result, _, _ = _generate()
    rows = proj._build_sft_turn_rows(Path("run.jsonl"), 0, _row(result), reasoning=proj.ReasoningOptions(required="never"))
    tokenizer = _tokenizer()
    for row in rows:
        prepared = materialize_sft_example(
            tokenizer=tokenizer,
            record={"messages": row["conversations"], "tools": row["tools"]},
            max_seq_length=100_000,
            assistant_only_loss=True,
        )
        text = tokenizer.decode(prepared.input_ids)
        supervised = tokenizer.decode([t for t, label in zip(prepared.input_ids, prepared.labels) if label != -100])
        target = [m for m in row["conversations"] if m["role"] == "assistant"][-1]
        reasoning = target["reasoning_content"].strip()
        # The trained span: reasoning, the think close, the call or text, the end token.
        assert supervised.startswith(reasoning + "\n</think>\n\n")
        assert supervised.endswith("<|im_end|>")
        assert "<think>" not in supervised
        if target.get("tool_calls"):
            assert "<function=" + target["tool_calls"][0]["function"]["name"] + ">" in supervised
        else:
            assert supervised.startswith("\n</think>\n\n" + target["content"])
        # Earlier steps of the turn show empty think blocks and are never trained.
        earlier = row["metadata"]["turn_index"] - 1
        assert text.count("<think>\n\n</think>\n\n") >= earlier
        assert NATIVE_REPLIES[0]["reasoning_content"] not in text or row["metadata"]["turn_index"] == 1
        # The prompt ends where the deployed model starts writing.
        start = text.rindex(supervised)
        assert text[:start].endswith("<|im_start|>assistant\n<think>\n")
        assert text[start + len(supervised):] in {"", "\n"}


# Pre-execution review uses the same native provider and real environment as above.
REVIEW = {
    "judge": {"in_loop": {"enabled": True, "prompt": "Inspect {proposal_json}", "max_retries": 1}},
    "harness_review": {"enabled": True, "mode": "native_retry", "max_corrections": 2,
                       "hints": {"verify": "Verify the schedule against the request."}},
}
ACCEPT = '{"decision":"accept"}'
RETRY = '{"decision":"verify"}'
WRONG = {"tool_calls": [_native_call("watering_set_schedule", {"bed": "bed-8", "time": "06:00", "minutes": 2}, "bad")]}


def test_native_review_retries_before_execution_and_projects_only_clean_choices():
    first, edit, final = NATIVE_REPLIES
    first = {**first, "reasoning_content": ""}
    result, requests, pending = _generate(
        [first, ACCEPT, WRONG, RETRY, edit, ACCEPT, "Invented detail.", RETRY, final, ACCEPT], **REVIEW,
    )
    assert result.success and not pending, (result.stage_failures, pending)
    row = _row(result)
    review = row["metadata"]["environment"]["harness_review"]
    assert [t["decision"] for t in review["turns"]] == ["PASS", "REPLACE", "REPLACE"]
    hint = REVIEW["harness_review"]["hints"]["verify"]
    assert [i for i, r in enumerate(requests) if hint in json.dumps(r["body"])] == [5, 9]
    assert "bed-8" not in json.dumps(requests[5:])
    for part in [row["conversations"], row["conversation_trace"]]:
        assert all(x not in json.dumps(part) for x in [hint, "bed-8", "Invented detail."])
    sft = proj._build_sft_turn_rows(Path("r"), 0, row, reasoning=proj.ReasoningOptions(required="never"))
    assert [r["metadata"]["corrections"] for r in sft] == [0, 1, 1]
    assert all(x not in json.dumps(sft) for x in [hint, "bed-8", "Invented detail."])
    pairs = proj._build_dpo_rows(Path("r"), 0, row)
    assert len(pairs) == 2
    assert "bed-8" in json.dumps(pairs[0]["rejected"]) and "bed-8" not in json.dumps(pairs[0]["chosen"])
    assert "watering_set_schedule" in pairs[0]["tools"]
    assert pairs[1]["rejected"][0]["content"] == "Invented detail."
    assert hint not in json.dumps(pairs)
    review["turns"][1]["decision"] = "FLAG"
    assert proj._build_dpo_rows(Path("r"), 0, row) == []
    assert len(proj._build_sft_turn_rows(Path("r"), 0, row, reasoning=proj.ReasoningOptions(required="never"))) == 1


@pytest.mark.parametrize("verdicts", [
    [RETRY, RETRY, RETRY], ['{}'], ['{"decision":"other"}'], ['{"decision":"accept","extra":1}'],
])
def test_native_review_stops_before_bad_call_even_on_exhaustion(verdicts):
    replies = [NATIVE_REPLIES[0], ACCEPT]
    for verdict in verdicts:
        replies.extend([WRONG, verdict])
    result, _, pending = _generate(replies, **REVIEW)
    assert not result.success and not pending
    assert "harness_review" in result.stage_failures
    assert "bed-8" not in json.dumps(result.example["conversation_trace"])
    assert result.example["metadata"]["environment"]["passed"] is False
    assert not proj._build_sft_turn_rows(Path("r"), 0, _row(result))


def test_native_review_flags_never_supervise_later_steps():
    first, edit, final = NATIVE_REPLIES
    result, _, pending = _generate([first, ACCEPT, edit, '{"decision":"flag"}', final, ACCEPT], **REVIEW)
    assert not pending and result.success
    rows = proj._build_sft_turn_rows(Path("r"), 0, _row(result))
    assert [r["metadata"]["turn_index"] for r in rows] == [1]


def test_two_corrections_change_no_state_before_the_final_approved_attempt():
    first, edit, final = NATIVE_REPLIES
    result, requests, pending = _generate(
        [first, ACCEPT, WRONG, RETRY, WRONG, RETRY, edit, ACCEPT, final, ACCEPT], **REVIEW,
    )
    assert not pending and result.success
    env = result.example["metadata"]["environment"]
    assert env["native_teacher"]["steps"] == 3
    assert env["native_teacher"]["requests"] == 5
    assert requests[5]["body"]["messages"] == requests[7]["body"]["messages"]
    assert len(proj._build_dpo_rows(Path("r"), 0, _row(result))) == 1


def test_native_review_fails_closed_before_the_first_tool():
    result, _, pending = _generate([NATIVE_REPLIES[0], '{}'], **REVIEW)
    assert not pending and not result.success
    assert all(t["kind"] != "assistant_response" for t in result.example["conversation_trace"])


def test_native_copied_hint_is_rejected_even_if_judge_accepted():
    hint = REVIEW["harness_review"]["hints"]["verify"]
    result, _, pending = _generate(
        [WRONG, RETRY, {**NATIVE_REPLIES[0], "reasoning_content": hint}, ACCEPT], **REVIEW,
    )
    assert not pending and not result.success
    assert "harness_review" in result.stage_failures
    assert hint not in json.dumps(result.example["conversation_trace"])


@pytest.mark.parametrize("limit", [-1, 3, False, 2.1])
def test_native_review_bounded_corrections(limit):
    from SynthChat.agentic.native_review import review_schema

    with pytest.raises(ValueError, match="max_corrections"):
        review_schema({**REVIEW["harness_review"], "max_corrections": limit})


def test_context_only_flag_keeps_subsequent_targets_and_original_context():
    first, edit, final = NATIVE_REPLIES
    result, _, pending = _generate(
        [first, '{"decision":"flag"}', WRONG, RETRY, edit, ACCEPT, final, ACCEPT], **REVIEW,
    )
    assert not pending and result.success
    row = _row(result)
    turn = row["metadata"]["environment"]["harness_review"]["turns"][0]
    trace = row["conversation_trace"]
    entry = next(t for t in trace if t["kind"] == "assistant_response")
    tool = next(t for t in trace if t["kind"] == "tool_result")
    name = entry["raw"]["tool_calls"][0]["function"]["name"]

    def targets():
        return proj._build_sft_turn_rows(Path("r"), 0, row)

    assert targets() == []
    turn["context_only_tools"] = [name]
    assert [r["metadata"]["turn_index"] for r in targets()] == [2, 3]
    assert name in json.dumps(targets()[0]["conversations"])
    assert len(proj._build_dpo_rows(Path("r"), 0, row)) == 1
    for obj, key, value in [
        (turn, "context_only_tools", ["other"]),
        (turn, "rejected", [{"reason": "verify"}]),
        (entry["raw"], "content", "unverified"),
        (tool, "tool_call_id", "missing"),
        (tool, "content", ""),
    ]:
        old = obj.get(key)
        obj[key] = value
        assert targets() == []
        assert proj._build_dpo_rows(Path("r"), 0, row) == []
        obj[key] = old


def test_failed_completion_gate_skips_judging_a_stopped_episode():
    result, _, pending = _generate(
        [NATIVE_REPLIES[0], '{}'], **REVIEW,
        final_judge={
            "skip_judge_on_gate_failure": True,
            "gates": [{"type": "field_equals", "field": "final_text_satisfied", "value": True}],
            "judge": {"enabled": True, "prompt": "Judge the completed job."},
        },
    )
    assert not pending and not result.success
    review = result.example["metadata"]["stage_reviews"]["final"]
    assert review["passed"] is False and review["judge"] is None
    assert review["judge_skipped"] == "failed_gate"
