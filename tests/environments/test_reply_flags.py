"""``final_text_flags``: report-only patterns on the final reply (emoji, stock openers, ...)."""

from __future__ import annotations

import pytest

from shared.environments import EnvironmentValidator
from shared.environments.final_text import parse_reply_flags, reply_flags

FLAGS = [
    {"id": "emoji", "pattern": "[\\U0001F300-\\U0001FAFF\\u2600-\\u27BF]"},
    {"id": "stock_opener", "pattern": "^\\s*(found it|great question)\\b", "ignore_case": True},
    {"id": "heading_on_short_reply", "pattern": "(?m)^#{1,6} ", "max_chars": 80},
]


def test_flags_name_the_pattern_and_the_matched_text():
    flags = parse_reply_flags(FLAGS)
    assert reply_flags("Found it! The 2019 Douro red. \U0001F377", flags) == [("emoji", "\U0001F377"), ("stock_opener", "Found it")]
    assert reply_flags("The 2019 Douro red, from your dinner chat.", flags) == []
    assert reply_flags("## Answer\nThe Douro red.", flags) == [("heading_on_short_reply", "## ")]
    long_reply = "## Plan\n" + "word " * 40
    assert reply_flags(long_reply, flags) == []  # a heading on a long reply is fine


@pytest.mark.parametrize(
    "raw, message",
    [
        ([], "non-empty list"),
        ([{"id": "x"}], "needs an id and a pattern"),
        ([{"id": "x", "pattern": "("}], "not a valid regex"),
        ([{"id": "x", "pattern": "a", "max_chars": 0}], "positive integer"),
        ([{"id": "x", "pattern": "a", "level": "error"}], "unknown keys: level"),
    ],
)
def test_malformed_flags_fail_naming_the_problem(raw, message):
    with pytest.raises(ValueError, match=message):
        parse_reply_flags(raw)


def test_flags_are_warnings_and_never_fail_the_episode():
    environment = {"loop": {"mode": "agentic"}, "assertions": [{"type": "final_text_flags", "flags": FLAGS}]}
    session = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=environment)
    try:
        result = session.finalize(final_text="Great question! It's the Douro red. \U0001F377", transcript=["Which wine?"], final=True)
        assert result.passed is True
        flagged = [issue for issue in result.issues if issue.code == "final_text_flag"]
        assert [issue.level for issue in flagged] == ["warning", "warning"]
        assert "stock_opener: 'Great question'" in flagged[1].message

        bad = {"loop": {"mode": "agentic"}, "assertions": [{"type": "final_text_flags", "flags": [{"id": "x", "pattern": "("}]}]}
        broken = EnvironmentValidator(backend="local").start_session(system_prompt="", environment_config=bad)
        try:
            outcome = broken.finalize(final_text="hi", transcript=[], final=True)
            assert outcome.passed is False
            assert "final_text_flags is malformed" in outcome.issues[0].message
        finally:
            broken.close()
    finally:
        session.close()
