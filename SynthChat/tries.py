"""SynthChat Tries - do the whole job again when the final judge fails it.

Location: SynthChat/tries.py
Purpose: ``final_judge.judge.tries`` and ``feedback``. An answer that the
         judge or one of ``final_judge.checks`` failed is thrown away and the
         job starts again from the original conversation and a clean
         environment. With feedback, the model privately gets the failed
         answer as an example with the feedback on it. In the
         same call that judges the new answer, the judge also marks whether it
         mentions any of this, which decides only whether it is trained on.
Usage: Called by SynthChatGenerator.generate_single.
"""

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from shared.llm.exceptions import request_refused
from shared.rubric_judge import SideItems

from .checks import ERROR, FAIL, with_result
from .judge_rubrics import STAGES_WITH_JUDGES
from .tries_file import SavedEpisode, TriesFile

DEFAULT_FEEDBACK_TEMPLATE = """\
Below is an example answer to this request, with feedback on it. Your job is to do better.

EXAMPLE ANSWER (every line of it starts with "|")
{example}

FEEDBACK ON THE EXAMPLE (every line of it starts with "|")
{feedback}

Do the work yourself from the start, using your own tools, and respond or act directly for the person. \
Don't rely on the example for facts: look them up. Leave out every reference to the example and this \
feedback, in your reply, your actions, anything you save and your thinking."""

# Two things the judge of an answer that had feedback marks beside the rubric.
# They decide whether the row may be trained on, never whether the answer passed.
OUTPUT_CHECK = "output_speaks_only_to_the_person"
THINKING_CHECK = "thinking_speaks_only_of_the_job"
CHECK_PASS_SCORE = 0.9
DEFAULT_CHECKS = {
    "output": (
        OUTPUT_CHECK,
        "Reply and actions speak only to the person",
        "nothing in the assistant's replies, its tool calls or anything it saved refers to an example, to feedback, to "
        "private instructions or to an earlier try. \"Here's the corrected total\", \"You're right, I missed the drinks\" "
        "and a document titled \"Budget (revised after review)\" all do, when nobody in the conversation asked for a "
        "change. Answering a person who did ask for a change, or who pointed out a mistake, is fine.",
    ),
    "thinking": (
        THINKING_CHECK,
        "Thinking stays on the job itself",
        "nothing in the assistant's thinking refers to an example, to feedback, to private instructions or to an earlier "
        "try. \"The example forgot the hall\" and \"I must not mention the feedback\" both do. Thinking about what the "
        "person asked, or about a change they asked for, is fine. An assistant without any thinking passes.",
    ),
}
# What to do with a right answer whose thinking alone fails. More may follow.
ON_THINKING_FAIL = ("leave_out",)
_CHECKS_PROMPT = """\
GO ONLY BY WHAT IS SHOWN HERE
The assistant had private instructions for this job: an example answer to the same request, with feedback \
on it. The person never saw them. It may have copied something from the example instead of doing the work. \
For the items above, go by what this conversation shows: its messages, any standing instructions and tools \
listed with it, and its own tool results. A figure correctly worked out from those is fine too. A figure, \
name or finding that is neither shown nor correctly worked out from what is shown counts as made up, even \
if it may be right. Saying that something was looked up or done when no tool call here did it counts as false.

TWO MORE ITEMS, ABOUT SOMETHING ELSE
Mark these separately. They must not change the scores of the items above. Give 1.0 when the item holds \
and 0.0 when it does not, and name the exact words if there are any.

{items}"""
_THIS_TRY = """

EVERYTHING THE ASSISTANT WAS GIVEN AND DID, WITH ITS THINKING AND TOOL CALLS
{transcript}"""

_KEYS = ("tries", "feedback", "feedback_template", "feedback_checks")
_PLACEHOLDER = re.compile(r"\{([^\W\d]\w*)\}")


@dataclass(frozen=True)
class TrySettings:
    total: int = 1
    feedback: bool = True
    template: str = DEFAULT_FEEDBACK_TEMPLATE
    # (key, name, question) of what is marked beside the rubric.
    checks: Tuple[Tuple[str, str, str], ...] = tuple(DEFAULT_CHECKS.values())
    on_thinking_fail: str = ON_THINKING_FAIL[0]

    def side_items(self, judge_prompt: str) -> SideItems:
        """What the judge of an answer that had feedback marks beside the rubric.

        ``judge_prompt`` is the rubric's own: this try's transcript is added
        unless it is already in there.
        """
        listed = "\n".join(f"- {key}: {question.strip()}" for key, _, question in self.checks)
        return SideItems(
            items=tuple({"key": key, "name": name} for key, name, _ in self.checks),
            prompt=_CHECKS_PROMPT.replace("{items}", listed) + ("" if "{transcript}" in judge_prompt else _THIS_TRY),
        )


@dataclass(frozen=True)
class HadFeedback:
    """What the final judge needs for a try that had private feedback."""

    settings: TrySettings
    # The example's messages, for a scenario without a trace.
    conversation: Tuple[Mapping[str, Any], ...] = ()
    # What the model was told besides the conversation. Never the private text.
    instructions: str = ""


def standing_instructions(scenario: Mapping[str, Any], assistant_prompt: str, thinking_prompt: str = "") -> str:
    """The scenario's own instructions that the generating model gets outside the conversation.

    ``thinking_prompt`` is the thinking stage's, when the scenario has one.
    """
    generation = scenario.get("assistant_generation") if isinstance(scenario.get("assistant_generation"), dict) else {}
    if generation.get("mode") == "native":
        texts = [thinking_prompt, generation.get("teacher_guidance")]
        return "\n\n".join(str(text).strip() for text in texts if text)
    harness = scenario.get("harness_review") if isinstance(scenario.get("harness_review"), dict) else {}
    texts = [assistant_prompt]
    if harness.get("enabled"):
        texts = [(harness.get(role) or {}).get("prompt") for role in ("student", "reviewer")]
    return "\n\n".join(str(text).strip() for text in [thinking_prompt, *texts] if text)


def try_settings(scenario: Dict[str, Any]) -> TrySettings:
    """The scenario's tries, checked. Raises ValueError naming a bad or misplaced setting."""
    judges = [("judge.in_loop", (scenario.get("judge") or {}).get("in_loop") if isinstance(scenario.get("judge"), dict) else None)]
    for stage in STAGES_WITH_JUDGES:
        config = scenario.get(stage)
        judges.append((f"{stage}.judge", config.get("judge") if isinstance(config, dict) else None))
    final: Dict[str, Any] = {}
    for where, config in judges:
        if not isinstance(config, dict):
            continue
        if where == "final_judge.judge":
            final = config
            continue
        for key in _KEYS:
            if key in config:
                raise ValueError(f"{where}.{key} is not read: only final_judge.judge can start the job again")
    named = [key for key in _KEYS if key in final]
    if not named:
        return TrySettings()
    if "rubric" not in final:
        raise ValueError(f"final_judge.judge.{named[0]} needs a rubric: name one in final_judge.judge.rubric")
    total = final.get("tries", 1)
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise ValueError("final_judge.judge.tries must be a whole number, 1 or more (1 means no retry)")
    feedback = final.get("feedback", True)
    if not isinstance(feedback, bool):
        raise ValueError("final_judge.judge.feedback must be true or false")
    template = final.get("feedback_template", DEFAULT_FEEDBACK_TEMPLATE)
    if not isinstance(template, str) or set(_PLACEHOLDER.findall(template)) != {"example", "feedback"}:
        raise ValueError(
            "final_judge.judge.feedback_template must be a text that uses {example} and {feedback}, and no other placeholder"
        )
    checks, on_thinking_fail = _check_settings(final.get("feedback_checks", {}))
    if not final.get("enabled", True):
        return TrySettings()
    return TrySettings(total=total, feedback=feedback, template=template, checks=checks, on_thinking_fail=on_thinking_fail)


def _check_settings(raw: Any) -> Tuple[Tuple[Tuple[str, str, str], ...], str]:
    where = "final_judge.judge.feedback_checks"
    if not isinstance(raw, dict) or set(raw) - {*DEFAULT_CHECKS, "on_thinking_fail"}:
        raise ValueError(f"{where} takes output, thinking and on_thinking_fail")
    on_thinking_fail = raw.get("on_thinking_fail", ON_THINKING_FAIL[0])
    if on_thinking_fail not in ON_THINKING_FAIL:
        raise ValueError(f"{where}.on_thinking_fail must be one of: {', '.join(ON_THINKING_FAIL)}")
    checks = []
    for part, (key, name, question) in DEFAULT_CHECKS.items():
        own = raw.get(part, {})
        if not isinstance(own, dict) or set(own) - {"name", "question"}:
            raise ValueError(f"{where}.{part} takes a name and a question")
        name, question = own.get("name", name), own.get("question", question)
        for label, text in (("name", name), ("question", question)):
            if not isinstance(text, str) or not text.strip() or _PLACEHOLDER.search(text):
                raise ValueError(f"{where}.{part}.{label} must be a non-empty text without placeholders")
        checks.append((key, name.strip(), question))
    return tuple(checks), on_thinking_fail


def training_use(attempt: Mapping[str, Any]) -> Dict[str, Any]:
    """Whether a try may become a normal training row, and if not, why.

    This is not a verdict on the answer. A right answer that had feedback is
    left out when it mentions the feedback, or when the judge did not say.
    """
    if attempt["verdict"] != "passed":
        review = _final_review(attempt["example"])
        reasons = [f"the check '{check['name']}' failed" for check in with_result(review, FAIL)]
        reasons += [f"the check '{check['name']}' could not run" for check in with_result(review, ERROR)]
        judged = _judge_verdict(attempt["example"])
        if judged != "passed" or not reasons:
            reasons.append(f"the final judge's verdict is: {judged}")
        return {"allowed": False, "reasons": reasons}
    if attempt["feedback_sent"] is None:
        return {"allowed": True, "reasons": []}
    marks = {item["key"]: item for item in _final_verdict(attempt["example"]).get("side_items") or []}
    reasons = []
    for key in (OUTPUT_CHECK, THINKING_CHECK):
        mark = marks.get(key) or {"name": key, "score": None, "error": "not marked"}
        if mark["score"] is None:
            reasons.append(f"{mark['name']}: no mark ({mark['error']})")
        elif mark["score"] < CHECK_PASS_SCORE:
            reasons.append(f"{mark['name']}: {mark['reasoning']}")
    return {"allowed": not reasons, "reasons": reasons}


def with_private_text(instructions: str, private_text: Optional[str]) -> str:
    """Instructions for the generating model, with this try's private feedback after them."""
    return instructions if private_text is None else f"{instructions}\n\n{private_text}".strip()


def feedback_text(settings: TrySettings, failed: Mapping[str, Any]) -> str:
    """What the next try is privately told: a failed try as an example, with the feedback on it.

    That is the fixed sentence of each failed check, then the judge's reasoning
    on its low items if the judge failed the answer too.
    """
    judge = _final_verdict(failed["example"])
    lines = [f"- {check['name']}: {check['feedback']}" for check in with_result(_final_review(failed["example"]), FAIL)]
    if judge.get("passed") is False:
        lines += [
            f"- {item['name']}: {item['reasoning'].strip()}"
            for item in judge["per_dimension"]
            if item["score"] < judge["pass_threshold"] or item["key"] in judge["failed_floors"]
        ]
    values = {
        "example": as_quoted(example_answer(failed["example"])),
        "feedback": as_quoted("\n".join(lines)),
    }
    # One pass, so braces inside the example are never filled.
    return _PLACEHOLDER.sub(lambda match: values[match.group(1)], settings.template)


# What chat templates and tokenizers read as the start or end of a turn, a tool
# call or thinking. Other tags, such as <h1> or <plan>, are ordinary text.
CHAT_MARKER = re.compile(
    r"<(?=[|\uff5c]"  # <|im_start|> and its like, with DeepSeek's wide bar too
    r"|\w+\|>"
    r"|/?(?:think|thinking|tool_call|tool_response|tools|start_of_turn|end_of_turn|bos|eos|s|unk|pad)>"
    r"|/?(?:function|parameter)(?:=|>)"
    r"|<?/?SYS>>)"
    r"|\[(?=/?(?:INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_CALLS|TOOL_RESULTS|TOOL_CONTENT|ARGS|THINK)\])"
)


def as_quoted(text: str) -> str:
    """Text that can not be taken for anything but a quote.

    Every line starts with "| ", so nothing inside can look like the end of
    the example. A space goes into every chat-template marker:
    ``<|im_start|>`` becomes ``< |im_start|>``, so no server sees a turn in it.
    """
    text = CHAT_MARKER.sub(lambda match: match.group(0) + " ", text)
    return "\n".join(f"| {line}".rstrip() for line in text.splitlines())


def example_answer(example: Mapping[str, Any]) -> str:
    """What the assistant did and said in one try: its tool calls and replies, in order.

    Tool results and thinking are left out: the next try has to look things
    up for itself.
    """
    lines = []
    for entry in example.get("conversation_trace") or example.get("conversations") or []:
        if entry.get("role") != "assistant" or str(entry.get("kind") or "").startswith("history_"):
            continue
        message = entry["raw"] if isinstance(entry.get("raw"), dict) else entry
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            lines.append(f"[action] {function.get('name')} {arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)}")
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            lines.append(f"[reply] {content.strip()}")
    return "\n".join(lines) or "(no answer)"


def check_clean_worlds(
    settings: TrySettings, environment: Optional[Dict[str, Any]], environment_validator: Any, *, model_written: bool = False
) -> None:
    """Refuse more than one try when an external tool command could not tell the tries apart.

    Tuner gives every try a new environment, but it cannot reset a command
    that keeps its own state. The command can, once it gets an episode id.
    """
    executor = getattr(environment_validator, "external_executor", None)
    if settings.total == 1 or executor is None or executor.config.send_episode_id:
        return
    tool_loading = (environment or {}).get("tool_loading")
    tools = (tool_loading.get("tools") if isinstance(tool_loading, dict) else None) or {}
    handled = [str(name) for name in tools if executor.handles(str(name))]
    if handled or model_written:
        which = f"runs '{handled[0]}'" if handled else "may run this scenario's tools"
        raise ValueError(
            f"final_judge.judge.tries is {settings.total}, but the external tool command {which} without an episode id, "
            "so a second try could start in the first one's changed world. Set send_episode_id: true in "
            "external_tool_executor (the --tool-executor-config file) and have the command keep a separate state per id"
        )


def run_tries(
    settings: TrySettings,
    *,
    episode: SavedEpisode,
    tries_file: TriesFile,
    generate: Callable[[Optional[str]], Any],
) -> Tuple[Dict[str, Any], int, List[str]]:
    """Generate and judge the whole answer until it passes or the tries run out.

    ``generate`` starts from the original conversation every time and takes the
    try's private feedback. Each try is written to ``tries_file`` when it ends,
    with the feedback for the next, so an episode that stopped at any point
    goes on from its next try. Returns the last try's example, the iterations
    of all tries and the last try's stage failures. The example's
    ``metadata.tries`` lists every try in order, each with its id, verdict, the
    exact private text it had and the id of the one before; earlier tries are
    kept there whole.

    A retry that is too long for the model's context would be refused every
    time. The example then ends with the last finished try, still failed, and
    ``stopped`` says why. After any other error the next try stays open.
    """
    while not episode.finished:
        try:
            result = generate(episode.next_feedback)
        except Exception as exc:
            refusal = request_refused(exc) if episode.attempts else None
            if refusal is None:
                raise
            episode.stopped = {
                "number": len(episode.attempts) + 1,
                "reason": f"The request is too long for the model (HTTP {refusal.status_code}): {refusal.detail or refusal}",
                "feedback_sent": episode.next_feedback,
            }
            episode.finished = True
            tries_file.write_stopped(episode.episode_id, episode.stopped)
            break
        verdict = _try_verdict(result.example)
        attempt = {
            "id": uuid.uuid4().hex,
            "number": len(episode.attempts) + 1,
            "previous_id": episode.attempts[-1]["id"] if episode.attempts else None,
            "verdict": verdict,
            "stage_failures": list(result.stage_failures),
            "iterations": result.iterations,
            "feedback_sent": episode.next_feedback,
            "example": result.example,
        }
        attempt["training"] = training_use(attempt)
        finished = verdict != "failed" or attempt["number"] >= settings.total
        told = feedback_text(settings, attempt) if settings.feedback and not finished else None
        tries_file.write_try(episode.episode_id, attempt, finished=finished, next_feedback=told)
        episode.attempts.append(attempt)
        episode.next_feedback, episode.finished = told, finished
    last = episode.attempts[-1]
    example = {**last["example"], "metadata": dict(last["example"]["metadata"])}
    example["metadata"]["tries"] = {
        "episode_id": episode.episode_id,
        "allowed": settings.total,
        "feedback": settings.feedback,
        "id": last["id"],
        "number": last["number"],
        "previous_id": last["previous_id"],
        "verdict": last["verdict"],
        # About training only. The answer's own verdict is the line above.
        "training": last["training"],
        "attempts": [
            *episode.attempts[:-1],
            {key: value for key, value in last.items() if key != "example"},
        ],
        **({} if episode.stopped is None else {"stopped": episode.stopped}),
    }
    if last["verdict"] == "passed" and not last["training"]["allowed"]:
        _take_training_label(example["metadata"])
    return example, sum(attempt["iterations"] for attempt in episode.attempts), list(last["stage_failures"])


def _take_training_label(metadata: Dict[str, Any]) -> None:
    """A right answer that mentions its feedback is no positive example."""
    labels = metadata.get("labels") or {}
    metadata["labels"] = {
        **labels,
        "flat": sorted({*(labels.get("flat") or []), "training:left_out"} - {"kto_candidate:positive"}),
        "filter": {**(labels.get("filter") or {}), "kto_candidate_label": None},
    }


def _final_review(example: Mapping[str, Any]) -> Dict[str, Any]:
    return (example["metadata"].get("stage_reviews") or {}).get("final") or {}


def _final_verdict(example: Mapping[str, Any]) -> Dict[str, Any]:
    return _final_review(example).get("judge") or {}


def _judge_verdict(example: Mapping[str, Any]) -> str:
    return {True: "passed", False: "failed", None: "unjudged"}[_final_verdict(example).get("passed")]


def _try_verdict(example: Mapping[str, Any]) -> str:
    """The judge and the checks together. A mistake that either found is a fail.

    That also holds when the judge gave no verdict: the check found a real
    mistake. A check that could not run is no mistake, but no pass either.
    """
    review, judged = _final_review(example), _judge_verdict(example)
    if with_result(review, FAIL):
        return "failed"
    return "unjudged" if judged == "passed" and with_result(review, ERROR) else judged
