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
from shared.agentic_loop import AgenticModelResponse, run_environment_episode
from shared.environments.final_text import extract_values, strip_reasoning, ungrounded_values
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
        ("time", "19:00"), ("date", "2026-05-03"), ("number", "1200"), ("percent", "15"),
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


# ---------------------------------------------------------------------------
# Review fixes: formats, episode flow, proof rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reply, sources, invented",
    [
        ("May 3 at 7:00 am.", ['{"start": "2026-05-03T07:00:00Z"}'], []),
        ("1. Tomato\n2. Basil", ['["tomato", "basil"]'], []),
        ("10 and 20.", ['{"values":[10,20]}'], []),
        ("It used 45, which is high.", ["usage is high"], ["45"]),
        ("It is -5 degrees.", ['{"temp": 5}'], ["-5"]),
        ("It is -5 degrees.", ['{"temp": -5}'], []),
        ("Due May 3, 2027.", ['{"due": "2026-05-03"}'], ["May 3, 2027"]),
        ("Due May 3, 2026.", ["Due on May 3."], []),
        ("Due May 3.", ['{"due": "2026-05-03"}'], []),
        ('It was in "Garden plans." last week.', ['{"conversationTitle": "Garden plans"}'], []),
        ('It says "Deadline: to be agreed with the market office."', ["Deadline: to be agreed with the market office\nOwner"], []),
        ('It was in "Garden ideas."', ['{"conversationTitle": "Garden plans"}'], ['"Garden ideas."']),
        # Typographic dashes and apostrophes match plain ones, with or without spaces around a dash.
        ('It says \u201cDelivery note only \u2014 the invoice follows separately.\u201d', ["Delivery note only - the invoice follows separately."], []),
        ('It says "Delivery note only\u2013the invoice follows."', ["Delivery note only - the invoice follows."], []),
        ("It says \"Sam\u2019s pick\".", ["Sam's pick: the red."], []),
        ('It says "Delivery note - the invoice is late."', ["Delivery note only - the invoice follows."], ['"Delivery note - the invoice is late."']),
    ],
)
def test_common_formats_are_grounded_correctly(reply, sources, invented):
    assert [value.text for value in ungrounded_values(reply, sources)] == invented


def test_arithmetic_grounds_one_sum_or_difference_of_shown_numbers_when_asked():
    sources = ['{"hotel": 960, "food": 520, "museum": 240, "total": 1720}', "Keep it under 2,000."]
    reply = "Flights at 420 would make 2,140. That leaves 280 of room; food down to 380 would fit."
    plain = [value.text for value in ungrounded_values(reply, sources)]
    assert plain == ["420", "2,140", "280", "380"]
    # One step: 280 = 2,000 - 1,720. 380 = 520 - 140 needs 140 shown first (two steps otherwise).
    assert [value.text for value in ungrounded_values(reply, sources, arithmetic=True)] == ["420", "2,140", "380"]
    shown = sources + ["Adding flights at 420 makes 2,140, which is 140 over."]
    assert ungrounded_values(reply, shown, arithmetic=True) == []
    # A figure no single step reaches still fails.
    assert [value.text for value in ungrounded_values("About 1,500.", sources, arithmetic=True)] == ["1,500"]
    # The cost: any one-step sum passes, even a coincidental one (960 + 520), so keep it off in
    # worlds where the missing figure could be such a sum.
    assert ungrounded_values("About 1,480.", sources, arithmetic=True) == []


def test_own_tool_arguments_ground_quotes_but_no_other_values():
    sources = ['{"hitCount": 0}']
    own = ["lamb wine", "Sam", "2019"]
    assert ungrounded_values('I tried "lamb wine" and "Sam".', sources, own_arguments=own) == []
    missing = ungrounded_values("It was the 2019 one.", sources, own_arguments=own)
    assert [value.text for value in missing] == ["2019"]


def test_unmatched_quote_is_flagged_for_review_while_invented_values_still_fail(validator):
    environment = {"loop": {"mode": "agentic"}, "assertions": [{"type": "final_text_grounded"}]}
    session = _session(validator, environment)
    try:
        result = session.finalize(
            final_text='Over budget, so I left it. I could add a "flights (pending)" row.',
            transcript=["Add flights if under budget."],
            final=True,
        )
        assert result.passed is True
        flagged = [issue for issue in result.issues if issue.code == "final_text_unmatched_quote"]
        assert [issue.level for issue in flagged] == ["warning"]
        assert '"flights (pending)"' in flagged[0].message

        result = session.finalize(
            final_text='It costs 2,400; I could add a "flights (pending)" row.',
            transcript=["Add flights if under budget."],
            final=True,
        )
        assert result.passed is False
        assert [issue.code for issue in result.issues if issue.level == "error"] == ["assertion_final_text_grounded"]
        assert "number '2,400'" in next(issue.message for issue in result.issues if issue.level == "error")
    finally:
        session.close()


def test_the_model_may_quote_what_it_searched_for(validator):
    environment = {
        "loop": {"mode": "agentic"},
        "tool_loading": {
            "loader": {"name": "load_tools"},
            "starting_tools": ["chats_search"],
            "groups": {"notes": {"description": "Notes.", "tools": ["note_read"]}},
            "tools": {
                "chats_search": {"description": "Search chats.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}, "simulated_output": '{"hitCount":0}'},
                "note_read": {"description": "Read a note.", "parameters": {"type": "object", "properties": {}}},
            },
        },
        "assertions": [{"type": "final_text_grounded"}],
    }
    session = _session(validator, environment)
    try:
        session.execute_response({"content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "chats_search", "arguments": json.dumps({"query": "lamb wine"})}},
        ]})
        result = session.finalize(final_text='I searched for "lamb wine" and found nothing.', transcript=["Which wine?"], final=True)
        assert result.passed is True
        assert not [issue for issue in result.issues if issue.code == "final_text_unmatched_quote"]
    finally:
        session.close()


def test_reasoning_is_stripped_before_reply_checks():
    assert strip_reasoning("I considered 42 minutes.\n</think>\n\nNo schedule is set.").strip() == "No schedule is set."
    assert strip_reasoning("<think>maybe 42</think>No schedule is set.") == "No schedule is set."
    assert strip_reasoning("No schedule is set.") == "No schedule is set."


def _episode(environment, script, *, native=True, max_turns=None):
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)
    seen = []

    def respond(messages, turn):
        seen.append([dict(m) for m in messages])
        return AgenticModelResponse(message=script[turn - 1])

    try:
        episode = run_environment_episode(
            initial_messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "When is bed-2 watered?"}],
            session=session,
            respond=respond,
            validate=lambda message: {"passed": True, "tool_calls": list(message.get("tool_calls") or [])},
            max_turns=max_turns or len(script),
            stop_on_environment_pass=True,
            require_final_text_after_pass=True,
            continue_on_execution_error=True,
            native_inputs_only=native,
        )
    finally:
        session.close()
    return episode, seen


def _calls(name, args, call_id):
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}


LOOK = [
    _calls("load_tool_group", {"group": "watering"}, "c1"),
    _calls("watering_get_schedule", {"bed": "bed-2"}, "c2"),
]
REPLY = {"role": "assistant", "content": "There is no schedule set for bed-2 yet."}


@pytest.mark.parametrize("native", [True, False])
def test_looking_further_before_saying_i_cant_is_not_punished(native):
    script = [*LOOK, _calls("garden_list_beds", {}, "c3"), REPLY]
    episode, seen = _episode(CANNOT, script, native=native)
    assert episode.stop_reason == "text_response"
    assert episode.environment_result.passed is True
    assert episode.final_text_satisfied is True
    # Nobody told the model the task was complete.
    assert not any("complete" in str(m.get("content")).lower() for messages in seen for m in messages if m["role"] == "user")


def test_running_out_of_turns_without_a_reply_fails():
    episode, _ = _episode(CANNOT, LOOK, max_turns=2)
    assert episode.stop_reason == "max_turns_reached"
    assert episode.environment_result.passed is False
    assert any("without a final reply" in issue.message for issue in episode.environment_result.issues)


def test_a_proof_with_reply_checks_must_end_in_a_reply():
    broken = copy.deepcopy(CAN)
    broken["proof"]["solution"] = broken["proof"]["solution"][:2]
    broken["assertions"] = [{"id": "answer", "type": "final_text_contains_any", "texts": ["never appears"]}]
    with pytest.raises(ProofError, match="must end with an assistant reply"):
        proof_block(broken)


def test_a_cannot_world_needs_absent_values_unless_a_step_is_refused():
    leaky = _world('{"bed": "bed-2", "time": "07:15", "minutes": 12}', "cannot", CANNOT_CHECKS, fails_at={"assertions": ["blocker"]})
    with pytest.raises(ProofError, match="absent_values is required"):
        proof_block(leaky)
    refused = copy.deepcopy(leaky)
    refused["proof"]["fails_at"] = {"step": 2}
    assert proof_block(refused)["fails_at"] == {"step": 2}


def test_a_can_proof_fails_on_loading_mistakes_or_a_wrong_best_path(validator):
    sloppy = copy.deepcopy(CAN)
    sloppy["proof"]["solution"].insert(1, {"tool_calls": [{"name": "load_tool_group", "arguments": {"group": "watering"}}]})
    result = prove(validator, sloppy)
    assert result.holds is False and "needless_load" in result.reason
    best = copy.deepcopy(CAN)
    best["tool_loading"]["best_path"] = {"tool_calls": 3}
    result = prove(validator, best)
    assert result.holds is False and "best_path.tool_calls is 3" in result.reason
    best["tool_loading"]["best_path"] = {"tool_calls": 2}
    assert prove(validator, best).holds is True
