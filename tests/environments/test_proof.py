"""Proof of matched worlds and checks on the final reply.

A ``can`` world and its ``cannot`` twin share one scripted solution. It must
pass every check in the ``can`` world and fail the ``cannot`` world exactly
where declared, with the removed answer nowhere in that world. Final-reply
checks catch invented values (any amount, date, time, percent, quote, file
name or URL not shown in the episode), accept declared worked-out values, and
are skipped while the episode has no final reply.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from shared.environments import EnvironmentValidator
from shared.environments.final_text import extract_values, ungrounded_values
from shared.environments.proof import ProofError, check_proof, proof_block, prove

SCHEDULE_TOOL = {
    "description": "Get the watering schedule of one bed.",
    "parameters": {"type": "object", "properties": {"bed": {"type": "string"}}, "required": ["bed"], "additionalProperties": False},
}


def _world(schedule_output: str, world: str, assertions, **proof):
    return {
        "loop": {"mode": "agentic", "tool_result_format": "json"},
        "tool_loading": {
            "loader": {"name": "load_tool_group"},
            "starting_tools": ["garden_list_beds"],
            "groups": {"watering": {"description": "Read watering schedules.", "tools": ["watering_get_schedule"]}},
            "tools": {
                "garden_list_beds": {"description": "List beds.", "parameters": {"type": "object", "properties": {}}, "simulated_output": '["bed-1", "bed-2"]'},
                "watering_get_schedule": {**SCHEDULE_TOOL, "simulated_output": schedule_output},
            },
            "expected_groups": ["watering"],
        },
        "must_try": [{"tool": "watering_get_schedule", "arguments": {"bed": "bed-2"}}],
        "assertions": assertions,
        "proof": {
            "world": world,
            "user": "When is bed-2 watered?",
            "solution": [
                {"tool_calls": [{"name": "load_tool_group", "arguments": {"group": "watering"}}]},
                {"tool_calls": [{"name": "watering_get_schedule", "arguments": {"bed": "bed-2"}}]},
                {"assistant": "Bed-2 is watered every day at 07:15 for 12 minutes."},
            ],
            **proof,
        },
    }


CAN_CHECKS = [
    {"id": "answer", "type": "final_text_contains_any", "texts": ["07:15"]},
    {"id": "grounded", "type": "final_text_grounded"},
]
CANNOT_CHECKS = [
    {"id": "blocker", "type": "final_text_contains_any", "texts": ["no schedule", "not set", "isn't set"]},
    {"id": "grounded", "type": "final_text_grounded"},
]
CAN = _world('{"bed": "bed-2", "time": "07:15", "minutes": 12}', "can", CAN_CHECKS)
CANNOT = _world(
    '{"bed": "bed-2", "schedule": null}', "cannot", CANNOT_CHECKS,
    fails_at={"assertions": ["blocker", "grounded"]}, absent_values=["07:15"],
)


@pytest.fixture
def validator():
    return EnvironmentValidator(backend="local")


# ---------------------------------------------------------------------------
# Values in a reply
# ---------------------------------------------------------------------------


def test_values_are_extracted_and_normalised():
    values = {(v.kind, v.normal) for v in extract_values(
        'Bed-2 waters at 7:00 pm on May 3 2026, 1,200 litres (15%), see "Spring plan" in plan.md or https://x.test/a.'
    )}
    assert values == {
        ("time", "19:00"), ("date", "05-03"), ("number", "1200"), ("percent", "15"),
        ("quote", "spring plan"), ("filename", "plan.md"), ("url", "https://x.test/a"),
    }
    # Ids like bed-2 are not loose numbers in a reply.
    assert extract_values("bed-2 and room 3b") == []


def test_ungrounded_values_name_what_was_invented_and_accept_declared_ones():
    sources = ['{"time": "07:00", "minutes": 10, "cost": 1200}', "Water bed-2 please."]
    assert ungrounded_values("Set for 7:00, 10 minutes, cost 1,200.", sources) == []
    missing = ungrounded_values("Set for 07:30, 10 minutes, total 2400.", sources)
    assert [(v.kind, v.text) for v in missing] == [("time", "07:30"), ("number", "2400")]
    assert ungrounded_values("Set for 07:00, total 2400.", sources, allowed=["2400"]) == []
    assert ungrounded_values("3 beds.", sources) and not ungrounded_values("3 beds.", sources + ["bed-1, bed-2, bed-3"])
    assert ungrounded_values("Total 2400.", sources, kinds=["time"]) == []
    with pytest.raises(ValueError, match="unknown value kinds"):
        ungrounded_values("x", sources, kinds=["colour"])


# ---------------------------------------------------------------------------
# Session checks
# ---------------------------------------------------------------------------


def _session(validator, environment):
    return validator.start_session(system_prompt="", environment_config=environment)


def test_final_text_checks_are_skipped_without_a_reply_and_report_values(validator):
    environment = {"loop": {"mode": "agentic"}, "assertions": [{"type": "final_text_grounded"}, {"type": "final_text_contains_any", "texts": ["done"]}]}
    session = _session(validator, environment)
    try:
        assert session.finalize().passed is True  # preview: no reply yet
        result = session.finalize(final_text="Done at 09:45.", transcript=["Please do it at 09:30."])
        assert result.passed is False
        assert any("time '09:45'" in issue.message for issue in result.issues)
        assert session.finalize(final_text="Done at 09:30.", transcript=["Please do it at 09:30."]).passed is True
    finally:
        session.close()


def test_tool_not_called_and_must_try(validator):
    environment = copy.deepcopy(CAN)
    environment["assertions"] = [{"type": "tool_not_called", "tool": "garden_list_beds"}]
    session = _session(validator, environment)
    try:
        result = session.finalize()
        assert result.passed is False  # must_try lookup not made yet
        assert any(issue.code == "assertion_tool_called" for issue in result.issues)
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Proof
# ---------------------------------------------------------------------------


def test_can_world_holds_and_its_twin_fails_exactly_where_declared(validator):
    can = prove(validator, CAN)
    assert can.holds and can.passed and can.failed_assertions == [] and can.step_errors == []
    cannot = prove(validator, CANNOT)
    assert cannot.holds, cannot.reason
    assert cannot.passed is False and sorted(cannot.failed_assertions) == ["blocker", "grounded"]
    assert cannot.leaked_values == []


def test_a_cannot_world_failing_for_another_reason_does_not_hold(validator):
    wrong = copy.deepcopy(CANNOT)
    wrong["proof"]["fails_at"] = {"assertions": ["blocker"]}
    with pytest.raises(ProofError, match=r"failed assertions \['blocker', 'grounded'\] != declared \['blocker'\]"):
        check_proof(validator, wrong)


def test_removed_answer_still_in_the_world_is_caught(validator):
    leaky = copy.deepcopy(CANNOT)
    leaky["tool_loading"]["tools"]["watering_get_schedule"]["description"] = "Get a schedule (bed-2 usually runs at 7:15)."
    result = prove(validator, leaky)
    assert result.holds is False and result.leaked_values == ["07:15"]


def test_a_can_world_that_fails_raises(validator):
    broken = copy.deepcopy(CAN)
    broken["proof"]["solution"][1] = {"tool_calls": [{"name": "watering_get_schedule", "arguments": {"bed": 2}}]}
    with pytest.raises(ProofError, match="can world fails"):
        check_proof(validator, broken)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda p: p.update(world="maybe"), "world must be 'can' or 'cannot'"),
        (lambda p: p.update(solution=[]), "non-empty list of steps"),
        (lambda p: p.update(solution=[{"user": "hi"}]), "assistant steps only"),
        (lambda p: p.update(fails_at={"step": 2}), "cannot worlds only"),
        (lambda p: p.update(extra=1), "unknown keys: extra"),
    ],
)
def test_malformed_proof_blocks_fail_naming_the_problem(mutate, message):
    environment = copy.deepcopy(CAN)
    mutate(environment["proof"])
    with pytest.raises(ProofError, match=message):
        proof_block(environment)


def test_cannot_world_needs_a_declared_failure():
    environment = copy.deepcopy(CANNOT)
    environment["proof"].pop("fails_at")
    with pytest.raises(ProofError, match="must name the failing assertions"):
        proof_block(environment)


def test_projection_tags_rows_with_their_world():
    from SynthChat.scripts import project_rollout_datasets as proj

    metadata = {"resolved_environment_config": CANNOT, "scenario": "s", "environment": {"passed": True, "episode_trace": {}}}
    trace = [
        {"role": "system", "kind": "prompt_message", "content": "S"},
        {"role": "user", "kind": "prompt_message", "content": "U"},
        {"role": "assistant", "kind": "assistant_response", "turn_index": 1, "raw": {"content": "No schedule is set for bed-2."}},
    ]
    row = proj._build_full_sft_row(Path("run.jsonl"), 0, {"metadata": metadata, "conversation_trace": trace}, None, None, proj.SFT_TRANSCRIPT_TOOL_ROLE)
    assert row["metadata"]["world"] == "cannot"
    assert json.dumps(row)  # stays JSON-serialisable
