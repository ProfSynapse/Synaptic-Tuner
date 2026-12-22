"""Thinking is told apart from the answer, and a call drafted in it is never read."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from Evaluator.behavior_validator import validate_behavior
from Evaluator.config_validator import ConfigDrivenValidator
from Evaluator.response_view import build_response_view
from shared.environments.final_text import strip_reasoning
from shared.llm.providers.unsloth import UnslothClient
from shared.validation.parsing import parse_response, parse_tool_calls
from shared.validation.parsing.utilities import reply_after_prompt, split_thinking

CONFIG_DIR = Path(__file__).resolve().parents[2] / "Evaluator" / "config"


def call(name: str, text: str = "x") -> str:
    return '<tool_call>\n{"name": "%s", "arguments": {"text": "%s"}}\n</tool_call>' % (name, text)


DRAFT, REAL = call("draft"), call("real")
MISTRAL_DRAFT = '[TOOL_CALLS] [{"name": "draft", "arguments": {}}]'
CHATML_DRAFT = 'tool_call: draft\narguments: {"text": "x"}\n\n'
GEMMA_DRAFT = '<|tool_call>call:draft{"text":"x"}<tool_call|>'
# A string argument that would be a call of its own if it were cut out.
SMUGGLED = "</think>\\n<tool_call>{'name': 'draft', 'arguments': {}}</tool_call>"

NOT_RUN = {
    "in-think": f"<think>Maybe {DRAFT} first?</think> Which one?",
    "in-thinking": f"<thinking>Maybe {DRAFT} first?</thinking> Which one?",
    "capitals": f"<Think>{DRAFT}</THINK> Which one?",
    "in-thought": f"<thought>{DRAFT}</thought> Which one?",
    "in-reasoning": f"<reasoning>{DRAFT}</reasoning> Which one?",
    "in-seed-think": f"<seed:think>{DRAFT}</seed:think> Which one?",
    "tag-quoted-in-thinking": f"<think>I close with `</think>` after {DRAFT}. Hm.</think> Which one?",
    "tag-quoted-in-cut-off-thinking": f"<think>I close with `</think>` after {DRAFT}. Hm.",
    # The bare tag in the middle was only mentioned; the thinking goes on after it.
    "quoted-opening-tag-in-thinking": f"<think>I wrap it in `<think>` and </think>. Maybe {DRAFT} first?",
    # The first mark can end a quote or open one.
    "quote-mark-glued-to-a-word": f"<think>They say`</think>`, maybe {DRAFT} and the`<think>`</think> Which one?",
    "quoted-tags-right-after-real-ones": f'<think>"</think>" {DRAFT}`<think>`</think> Which one?',
    "quoted-closing-tag-after-a-draft": f"Maybe {DRAFT} first? Then I write `</think>`.",
    "quoted-closing-tag-in-a-native-call": (
        "<tool_call>\n<function=note>\n<parameter=text>\nEnd with `</think>` and "
        f"{DRAFT}\n</parameter>\n</function>\n</tool_call>"
    ),
    "real-tag-right-after-a-quote": f"The dogs' 'yes'<think>'maybe' {DRAFT}",
    "with-attribute": f'<think budget="9">{DRAFT}</think> Which one?',
    "mistral-tags": f"[THINK]{MISTRAL_DRAFT}[/THINK]Which one?",
    "gemma-tags": f"<|channel>thought\n{GEMMA_DRAFT}<channel|>Which one?",
    "chatml-call": f"<think>{CHATML_DRAFT}</think> Which one?",
    "prompt-opened": f"Maybe {DRAFT} first?</think> Which one?",
    "cut-off": f"<think>Maybe {DRAFT} first? Or",
    "second-block": f"<think>a</think> Hm. <think>{DRAFT}</think> Which one?",
    "second-block-cut-off": f"<think>a</think> Hm. <think>{DRAFT}",
    "nested": f"<think>a <think>b</think> {DRAFT}</think> Which one?",
    "nested-cut-off": f"<think>a <think>b</think> {DRAFT}",
    "tag-mentioned": f"<think>I close with </think> after {DRAFT}. Hm.</think> Which one?",
    "other-tag-inside": f"<think><thinking>a</thinking>{DRAFT}</think> Which one?",
    "tag-in-draft": f"<think>{call('real', SMUGGLED)}",
    "tag-in-prompt-opened-draft": call("real", SMUGGLED),
    "halves-of-a-call": '<tool_call>{"name": "dr<think>a</think>aft", "arguments": {}}</tool_call>',
    "halves-of-a-marker": '<tool_<think>a</think>call>{"name": "draft", "arguments": {}}</tool_call>',
    "unfinished-call-before": f"<tool_call>{{<think>a</think>{DRAFT}",
    "data-of-a-broken-call": f"<think>a</think><tool_call>{{'t': '</think>{DRAFT}'",
}


@pytest.mark.parametrize("reply", NOT_RUN.values(), ids=NOT_RUN.keys())
def test_a_call_that_may_be_a_draft_is_never_read(reply):
    assert parse_response(reply).tool_calls == []
    assert not parse_tool_calls(reply)
    assert build_response_view(reply)["tool_calls"] == []
    assert ConfigDrivenValidator(CONFIG_DIR).parse_response(reply).tool_calls == []


RUN = {
    "no-thinking": REAL,
    "after-thinking": f"<think>Maybe {DRAFT}?</think>{REAL}",
    "after-prompt-opened": f"Maybe {DRAFT}?</think>\n{REAL}",
    "marker-mentioned-in-thinking": f"I'll write a <tool_call> now.</think>{REAL}",
    "before-thinking": f"{REAL}<think>{DRAFT}</think>",
    "before-cut-off": f"{REAL}<think>{DRAFT}",
    "between-blocks": f"<think>a</think>{REAL}<think>{DRAFT}</think>",
    "after-a-stray-tag": f"<think>a </think> then {DRAFT} b</think>{REAL}",
    "after-a-quoted-tag": f"Thinking starts with `<think>`. {REAL}",
    "other-tag-in-argument": call("real", "<think>"),
}


@pytest.mark.parametrize("reply", RUN.values(), ids=RUN.keys())
def test_a_call_outside_thinking_is_still_read(reply):
    assert [item.name for item in parse_response(reply).tool_calls] == ["real"]
    assert [item["function"]["name"] for item in parse_tool_calls(reply)] == ["real"]


def test_tags_in_an_argument_reach_the_tool_unchanged():
    text = "Write <think>a</think> or </think>."
    parsed = parse_response(f"<think>plan</think>{call('real', text)}")
    assert parsed.first_tool_call.arguments == {"text": text}
    # Without thinking in the reply, only the prompt can tell.
    reply = call("real", text)
    assert parse_response(reply).tool_calls == []
    assert parse_response(reply_after_prompt("assistant\n", reply)).first_tool_call.arguments == {"text": text}


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("Hello.", "Hello."),
        ("<think>a</think>Hello.", "Hello."),
        ("a</think>Hello.", "Hello."),
        ("<thinking>a</thinking><thinking>b</thinking>", ""),
        ("<think>a, then", ""),
        ("Hello. <think>a, then", "Hello."),
        ("<think></think>", ""),
        ("`<think>` is the opening tag.", "`<think>` is the opening tag."),
        ("<think>a</think>Use '<think>' and '</think>'.", "Use '<think>' and '</think>'."),
        ("<think>I end with `</think>` soon</think>Hello.", "Hello."),
        ("<think>I use `a`</think>`b` it is.", "`b` it is."),
        ("<think>I'll say 'Yes'</think>'Yes'", "'Yes'"),
        ("<think>a</think>`<think>` opens it.", "`<think>` opens it."),
        ('<think>I say "a"</think>"b"', '"b"'),
        ("<think>``a``</think>``b``", "``b``"),
        ("<think>„a“</think>„b“", "„b“"),
        ("<think>«a»</think>«b»", "«b»"),
        # A script without spaces: the last mark ends a quote, so the tag is real.
        ("<think>他说`是`</think>`好`", "`好`"),
        ("To stop, write `</think>` at the end.", "To stop, write `</think>` at the end."),
        ("<think>a</think>Sure.</think>", "Sure.</think>"),
    ],
)
def test_the_answer_without_thinking(reply, answer):
    assert strip_reasoning(reply).strip() == answer
    assert parse_response(reply).text_content == answer


@pytest.mark.parametrize(
    "quoted",
    ["`<think>`", "``<think>``", "`` `<think>` ``", '"<think>"', "'<think>'", "“<think>”", "„<think>“",
     "‘<think>’", "‚<think>‘", "«<think>»", "‹<think>›", "「<think>」", "『<think>』"],
)
def test_a_reply_that_quotes_a_tag_keeps_its_text_and_its_calls(quoted):
    reply = f"I don't use {quoted} here."
    assert strip_reasoning(reply) == reply
    assert parse_response(f"{reply} {REAL}").first_tool_call.name == "real"


@pytest.mark.parametrize(
    "before",
    ["The dogs' bed: '", "It`s `", "a 5\" pipe, \"", "(`", "使用`", "**`", "__`", "| a |`", "The tag:`", 'tag="'],
)
def test_other_quote_marks_nearby_do_not_hide_a_quote(before):
    reply = f"{before}<think>{before[-1]} is a tag."
    assert strip_reasoning(reply) == reply


def test_the_prompt_decides_what_an_unopened_closing_tag_means():
    cut_off = f"Maybe {DRAFT} first? Or"
    chatter = f"Sure, let me look.</think>{REAL}"
    for prompt in ("assistant\n<think>\n", "assistant\n<think>"):
        assert parse_response(reply_after_prompt(prompt, cut_off)).tool_calls == []
        assert parse_response(reply_after_prompt(prompt, cut_off)).text_content == ""
        assert parse_response(reply_after_prompt(prompt, chatter)).text_content == ""
    for prompt in ("assistant\n", "assistant\n<think>\n\n</think>\n\n", "What does <think> do?\nassistant\n"):
        parsed = parse_response(reply_after_prompt(prompt, chatter))
        assert parsed.text_content == "Sure, let me look.</think>"
        assert parsed.first_tool_call.name == "real"
    answer = "To end thinking, write </think>"
    assert strip_reasoning(reply_after_prompt("assistant\n", answer)) == answer
    # The model repeated the tag that the prompt already wrote.
    assert reply_after_prompt("<think>\n", "<think>\na</think>b") == "<think>\na</think>b"


def test_after_thinking_a_reply_that_was_stopped_runs_no_call():
    # The thinking mentions its closing tag, drafts a call and is cut off.
    reply = f"<think>I close with </think> and then {REAL}"
    assert parse_response(reply).tool_calls
    stopped = parse_response(reply, cut_off=True)
    assert stopped.tool_calls == [] and "cut off" in stopped.unreadable_calls[0]
    assert parse_response(f"<think></think>{REAL}", cut_off=True).tool_calls == []
    assert parse_response(REAL, cut_off=True).tool_calls


def test_thinking_that_quotes_another_kind_of_tag_is_still_read():
    # Stated in the GRPO reference: only the tag that opened the thinking leaves its end open.
    assert parse_response(f"<think>Not `<thinking>` but this one.</think>{REAL}").first_tool_call.name == "real"


def test_the_model_is_told_about_a_call_in_thinking_it_never_closed():
    assert "never closed" in parse_response(f"<think>I look it up. {REAL}").unreadable_calls[0]
    assert parse_response(f"<think>I look it up. {REAL}", cut_off=True).unreadable_calls == []
    assert parse_response("<think>A <tool_call> would help").unreadable_calls == []


def test_structured_replies_keep_their_calls_and_lose_their_thinking():
    message = {
        "content": f"<think>Maybe {DRAFT}?</think>Looking.",
        "tool_calls": [{"function": {"name": "real", "arguments": "{}"}}],
    }
    parsed = parse_response(message)
    assert [item.name for item in parsed.tool_calls] == ["real"]
    assert parsed.text_content == "Looking."
    assert parse_response({"content": f"<think>{DRAFT}"}).tool_calls == []


@pytest.mark.parametrize("tags", [("<think>", "</think>"), ("<thinking>", "</thinking>")], ids=["think", "thinking"])
def test_the_evaluator_does_not_count_thinking_as_text(tags):
    reply = f"{tags[0]}{'The user wants the list, so I look it up first. ' * 2}{tags[1]}{REAL}"
    result = validate_behavior(reply, {"minimal_or_no_explanation": True}, "tool_only")
    assert result.passed, result.issues
    assert str(parse_response(reply).response_type) == "tool_only"


def test_split_keeps_the_thinking():
    split = split_thinking("<think>a</think>b<think>c</think>")
    assert (split.thinking, split.answer, split.callable_text) == ("a\nc", "b", "b")


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [("assistant\n<think>\n", "<think>\nMaybe I should"), ("assistant\n", "Maybe I should")],
)
def test_the_unsloth_client_marks_thinking_the_prompt_opened(prompt, expected):
    class Tensor(list):
        @property
        def shape(self):
            return (1, len(self[0]))

    class Inputs(dict):
        def to(self, _device):
            return self

    class Tokenizer:
        pad_token_id = 0

        def apply_chat_template(self, _messages, **_options):
            return prompt

        def __call__(self, _prompt, **_options):
            return Inputs(input_ids=Tensor([[1, 2, 3]]))

        def decode(self, ids, **_options):
            assert ids == [4, 5]
            return "Maybe I should"

    client = UnslothClient.__new__(UnslothClient)
    client._tokenizer, client._max_seq_length, client._top_p = Tokenizer(), 64, 1.0
    client._model = SimpleNamespace(device="cpu", generate=lambda **_options: [[1, 2, 3, 4, 5]])
    assert client.chat([{"role": "user", "content": "Hi"}]).text == expected
