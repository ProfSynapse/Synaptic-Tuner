"""SynthChat Thinking - a thinking limit for the model that writes the answers.

Location: SynthChat/agentic/thinking.py
Purpose: ``assistant_generation.thinking``: thinking switched on or off with
         every request for an answer, and optionally a limit after which the
         server ends the thought with a closing line. The judge never gets it.
         A step whose thought the limit ended, or that is longer than the limit,
         is marked, so it is not trained on. Thinking longer than the limit
         fails the example.
Usage: Checked by generator.py before any model call, used by NativeTeacher in
       episode.py; scripts/project_rollout_datasets.py reads the mark.
"""

import re
from typing import Any, Callable, Dict, List, Mapping, Optional

from ..tries import CHAT_MARKER

# On an assistant message: whether the limit ended its thinking.
LIMIT_MARK = "thinking_ended_by_limit"
# On an assistant message with thinking longer than the limit.
OVER_MARK = "thinking_over_limit"
# Any tag. Which one ends a thought depends on the model's chat template, so no list of names can be complete.
_TAG = re.compile(r"</?[A-Za-z_][^<>\s]*>")
_WHERE = "assistant_generation.thinking"
_KEYS = {"enabled", "limit_tokens", "closing"}


def thinking_settings(scenario: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The scenario's thinking settings, checked. Raises ValueError naming a bad one."""
    config = scenario.get("assistant_generation")
    if not isinstance(config, Mapping) or "thinking" not in config:
        return None
    raw = config["thinking"]
    if not isinstance(raw, Mapping) or set(raw) - _KEYS or not isinstance(raw.get("enabled"), bool):
        raise ValueError(f"{_WHERE} needs enabled (true or false), and takes limit_tokens with closing, nothing else")
    if config.get("mode") != "native":
        raise ValueError(f"{_WHERE} needs assistant_generation.mode: native")
    if ("limit_tokens" in raw) != ("closing" in raw):
        # The server doesn't say that the limit ended a thought. The closing line is the only sign of it.
        raise ValueError(f"{_WHERE}: limit_tokens and closing need each other")
    if "limit_tokens" in raw:
        limit, closing = raw["limit_tokens"], raw["closing"]
        if not raw["enabled"]:
            raise ValueError(f"{_WHERE}: limit_tokens does nothing with enabled: false")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError(f"{_WHERE}.limit_tokens must be a whole number, 1 or more")
        if limit >= int(config.get("max_tokens", 4096)):
            raise ValueError(f"{_WHERE}.limit_tokens must be below assistant_generation.max_tokens, which also holds the answer")
        if not isinstance(closing, str) or not closing.strip():
            raise ValueError(f"{_WHERE}.closing must be a non-empty text")
        marker = CHAT_MARKER.search(closing) or _TAG.search(closing)
        if marker:
            # The server ends the thought itself, and stops writing the line where an end tag begins.
            raise ValueError(
                f"{_WHERE}.closing can't hold a tag or chat marker ({closing[marker.start():marker.start() + 24].split()[0]}): "
                "the saved thinking would never have the whole line, so no step could be recognised. Leave it out"
            )
    return dict(raw)


def check_thinking(scenario: Mapping[str, Any], get_stage_llm_clients: Callable[[Any], List[Any]]) -> None:
    """Refuse the settings where the server would silently ignore them."""
    if thinking_settings(scenario) is None:
        return
    # A fallback model may answer too.
    for client in get_stage_llm_clients(scenario["assistant_generation"]):
        if not getattr(client, "supports_thinking_limit", False):
            provider = getattr(client, "provider_name", type(client).__name__)
            raise ValueError(f"{_WHERE} works with the provider llama_server only; '{provider}' can't take these settings")


class ThinkingLimit:
    """Works out for each reply whether the settings held, and marks the steps to leave out of training."""

    def __init__(self, settings: Mapping[str, Any], client: Any):
        self.settings = settings
        self.client = client
        self.steps_ended_by_limit = 0
        self.steps_over_limit = 0
        # What showed that the server ignores the settings. One such reply fails the example.
        self.problems: List[str] = []

    def problem(self, message: Mapping[str, Any]) -> Optional[str]:
        """Why this reply shows that the server ignores the settings (``None``: it doesn't). Marks the message."""
        thinking = str(message.get("reasoning_content") or "").strip()
        reply = str(message.get("content") or "")
        problem = None
        if not self.settings["enabled"]:
            if thinking or reply.lstrip().startswith("<think>"):
                problem = "thinking is switched off and the reply has thinking"
        elif "limit_tokens" in self.settings:
            problem = self._limit_problem(message, thinking, reply)
        if problem:
            self.problems.append(problem)
        return problem

    def _limit_problem(self, message: Mapping[str, Any], thinking: str, reply: str) -> Optional[str]:
        limit = self.settings["limit_tokens"]
        closing = self.settings["closing"].strip()
        # Anywhere in it: some servers join several thoughts of one reply, and the limit can end any of them.
        *cut, rest = thinking.split(closing)
        ended = bool(cut)
        # No stretch of the thinking may be longer than the limit, also when a closing line is there:
        # a model can write that line itself and go on. The server cut the stretches before a closing
        # line at the limit, and counted again a text can take a few more tokens than the model used
        # for it, so those get a tenth more. They are never trained on.
        over = self._longer(rest, limit) or any(self._longer(part, limit + max(8, limit // 10)) for part in cut)
        if isinstance(message, dict):
            message[LIMIT_MARK] = ended
            if over:
                message[OVER_MARK] = True
        self.steps_ended_by_limit += ended
        self.steps_over_limit += over
        if not ended and closing in reply:
            return "the closing line is in the reply itself: the server doesn't keep thinking apart from it"
        return None

    def _longer(self, text: str, tokens: int) -> bool:
        # Fewer bytes than tokens allowed can't be too many tokens, so that needs no request.
        return len(text.encode("utf-8")) > tokens and self.client.count_tokens(text) > tokens

    def summary(self) -> Dict[str, Any]:
        summary = dict(self.settings)
        if "limit_tokens" in self.settings:
            summary.update(steps_ended_by_limit=self.steps_ended_by_limit, steps_over_limit=self.steps_over_limit)
        if "limit_tokens" in self.settings or self.problems:
            summary["problems"] = list(self.problems)
        return summary


def left_out_by_limit(trace: Any) -> set:
    """The turn indexes of a saved trace whose thinking the limit ended, or that is longer than the limit."""
    return {
        turn.get("turn_index")
        for turn in trace or []
        if isinstance(turn, dict) and isinstance(turn.get("raw"), dict)
        and (turn["raw"].get(LIMIT_MARK) is True or turn["raw"].get(OVER_MARK) is True)
    }
