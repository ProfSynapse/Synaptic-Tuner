"""SynthChat Thinking - a thinking limit for the model that writes the answers.

Location: SynthChat/agentic/thinking.py
Purpose: ``assistant_generation.thinking``: thinking switched on or off with
         every request for an answer, and optionally a limit after which the
         server ends the thought with a closing line. The judge never gets it.
         A step whose thought the limit ended is marked, so it is not trained on.
Usage: Checked by generator.py before any model call, used by NativeTeacher in
       episode.py; scripts/project_rollout_datasets.py reads the mark.
"""

from typing import Any, Callable, Dict, List, Mapping, Optional

# On an assistant message: whether the limit ended its thinking.
LIMIT_MARK = "thinking_ended_by_limit"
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
    """Works out for each reply whether the limit ended its thinking."""

    def __init__(self, settings: Mapping[str, Any], client: Any):
        self.settings = settings
        self.client = client
        self.steps_ended_by_limit = 0
        # What showed that the limit wasn't working. One such reply fails the example.
        self.problems: List[str] = []

    def problem(self, message: Mapping[str, Any]) -> Optional[str]:
        """Why this reply shows that the limit isn't working (``None``: it is). Marks the message."""
        limit = self.settings.get("limit_tokens")
        if limit is None:
            return None
        closing = self.settings["closing"].strip()
        thinking = str(message.get("reasoning_content") or "").strip()
        ended = thinking.endswith(closing)
        if isinstance(message, dict):
            message[LIMIT_MARK] = ended
        if ended:
            self.steps_ended_by_limit += 1
            return None
        problem = None
        if closing in str(message.get("content") or ""):
            problem = "the closing line is in the reply itself: the server doesn't keep thinking apart from it"
        # Fewer characters than tokens allowed can't be too many tokens. Counted again, a text
        # can take a few more tokens than the model used for it.
        elif len(thinking.encode("utf-8")) > limit:
            tokens = self.client.count_tokens(thinking)
            if tokens > limit + max(8, limit // 10):
                problem = f"the thinking has {tokens} tokens, the limit is {limit}: the server ignores it"
        if problem:
            self.problems.append(problem)
        return problem

    def summary(self) -> Dict[str, Any]:
        counts = {"steps_ended_by_limit": self.steps_ended_by_limit, "limit_problems": list(self.problems)}
        return {**self.settings, **(counts if "limit_tokens" in self.settings else {})}


def ended_by_limit(trace: Any) -> set:
    """The turn indexes of a saved trace whose thinking the limit ended."""
    return {
        turn.get("turn_index")
        for turn in trace or []
        if isinstance(turn, dict) and isinstance(turn.get("raw"), dict) and turn["raw"].get(LIMIT_MARK) is True
    }
