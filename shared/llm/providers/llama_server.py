"""llama.cpp server (``llama-server``) provider implementation."""

import requests
from typing import Any, Dict, List, Mapping, Optional

from ..exceptions import LLMConnectionError, LLMResponseError
from .lmstudio import LMStudioClient


class LlamaServerClient(LMStudioClient):
    """llama-server client: the OpenAI-compatible API, plus its thinking limit.

    Only this server takes a limit and a closing line with each request, so it
    is the one provider with ``supports_thinking_limit``.
    """

    label = "llama-server"
    connection_help = "Start it with, for example: llama-server -m model.gguf --jinja --port 8080"
    supports_thinking_limit = True

    @property
    def provider_name(self) -> str:
        return "llama_server"

    def native_tool_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        tool_choice: str = "auto",
        thinking: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """One native tool-calling turn, see :meth:`LMStudioClient.native_tool_chat`.

        ``thinking`` has ``enabled``, and optionally ``limit_tokens`` with
        ``closing``: after that many tokens the server itself writes the
        closing line and ends the thought. It doesn't report that it did, and
        it ignores the limit for a model whose template has no thinking.
        """
        extra: Dict[str, Any] = {}
        if thinking is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": thinking["enabled"]}
            if thinking.get("limit_tokens") is not None:
                extra["reasoning_budget_tokens"] = thinking["limit_tokens"]
                extra["reasoning_budget_message"] = thinking["closing"]
        return super().native_tool_chat(messages, tools, temperature, max_tokens, tool_choice, extra=extra)

    def count_tokens(self, text: str) -> int:
        """How many tokens the loaded model needs for a text."""
        try:
            # ``model`` is for a server that holds several models and sends each request to the one named.
            request = {"model": self.model, "content": text, "add_special": False}
            response = requests.post(f"{self.base_url}/tokenize", json=request, timeout=30)
            response.raise_for_status()
            return len(response.json()["tokens"])
        except requests.exceptions.RequestException as exc:
            raise LLMConnectionError(f"{self.label} could not count tokens: {exc}")
        except (KeyError, TypeError, ValueError) as exc:
            raise LLMResponseError(f"{self.label} returned no tokens: {exc}")
