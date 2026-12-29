"""LM Studio provider implementation."""

import json
import time
import re
import requests
from typing import Dict, Any, List, Literal, Optional, Union

from ..base import BaseLLMClient
from ..config import _guard_seconds
from ..exceptions import LLMConnectionError, LLMResponseError
from ..usage import LLMCompletionV1, LLMStructuredV1, usage_from_openai_block


# A leading reasoning block that thinking models emit in ``content`` when the
# server is not set to separate reasoning from the answer.
_LEADING_REASONING_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


# WSL troubleshooting message
WSL_HELP = """
WSL Users: If connecting to LM Studio on Windows fails:

1. In LM Studio (Windows):
   - Click "Developer" → "Server"
   - Enable "Serve on Local Network"
   - Note the IP (e.g., 192.168.1.104)

2. Set environment variable:
   export LMSTUDIO_HOST=192.168.1.104

3. Re-run your command
"""


class LMStudioClient(BaseLLMClient):
    """LM Studio client using OpenAI-compatible API."""

    # What error messages call the server, and what to try when it can't be reached.
    label = "LM Studio"
    connection_help = WSL_HELP

    def __init__(
        self, host: str = "localhost", port: int = 1234, model: str = "local-model",
        *, loop_guard_seconds: Union[int, None, Literal["env"]] = "env",
    ):
        """
        Initialize LM Studio client.

        Args:
            host: LM Studio host (default: localhost)
            port: LM Studio port (default: 1234)
            model: Model name (or 'local-model' for whatever is loaded)
            loop_guard_seconds: Opt in to repetition detection on non-tool responses,
                with a deadline in seconds for the stream. By default read
                LMSTUDIO_LOOP_GUARD_SECONDS. Pass None to disable explicitly.
        """
        if loop_guard_seconds == "env":
            loop_guard_seconds = _guard_seconds(self.provider_name, {})
        if loop_guard_seconds is not None and (type(loop_guard_seconds) is not int or loop_guard_seconds <= 0):
            raise ValueError("loop_guard_seconds must be a positive integer")
        self.loop_guard_seconds = loop_guard_seconds
        self.host = host
        self.port = port
        self.model = model
        self.base_url = f"http://{host}:{port}"
        self.api_url = f"{self.base_url}/v1/chat/completions"

    @property
    def provider_name(self) -> str:
        return "lmstudio"

    @property
    def model_name(self) -> str:
        return self.model

    def list_models(self) -> List[str]:
        """List models exposed by LM Studio via /v1/models."""
        url = f"{self.base_url}/v1/models"
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            data = response.json()
            items = data.get("data") or []
            models = []
            for item in items:
                mid = item.get("id") or item.get("model") or item.get("name")
                if mid:
                    models.append(str(mid))
            return models
        except Exception as e:
            raise LLMResponseError(f"Failed to list {self.label} models: {e}")

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs
    ) -> LLMCompletionV1:
        """Send chat completion request to LM Studio.

        Usage is measured from the OpenAI-compatible ``usage`` block when the
        server reports one; ``None`` otherwise.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }

        try:
            data = self._make_request(payload)
            content = data["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                content = "" if content is None else str(content)
            return LLMCompletionV1(content, usage_from_openai_block(data.get("usage")))

        except Exception as e:
            raise LLMResponseError(f"{self.label} chat request failed: {e}")

    def structured_output(
        self,
        messages: List[Dict[str, str]],
        schema: Dict[str, Any],
        temperature: float = 0.3,
        max_tokens: int = 2048,
        enforce_schema: bool = False,
        **kwargs
    ) -> LLMStructuredV1:
        """
        Request structured JSON output from LM Studio.

        JSON instructions go into the system prompt. With ``enforce_schema``
        the request also carries the schema as ``response_format``, so the
        server only lets the model write JSON that fits it.
        """
        # Inject JSON schema instructions into copies of the messages; the
        # caller's dicts are reused across retries and must not change.
        enhanced_messages = [dict(msg) for msg in messages]

        # Add JSON instruction to first system message or create one
        json_instruction = f"\n\nYou must respond with valid JSON matching this schema:\n{json.dumps(schema, indent=2)}\n\nRespond ONLY with valid JSON, no other text."

        # Find system message or add one
        system_found = False
        for msg in enhanced_messages:
            if msg.get("role") == "system":
                msg["content"] += json_instruction
                system_found = True
                break

        if not system_found:
            enhanced_messages.insert(0, {
                "role": "system",
                "content": f"You are a helpful assistant.{json_instruction}"
            })

        # Regular chat request (response_format only when asked for)
        payload = {
            "model": self.model,
            "messages": enhanced_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        if enforce_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": schema},
            }

        content = ""
        raw = None
        try:
            data = self._make_request(payload)
            usage = usage_from_openai_block(data.get("usage"))
            message = data["choices"][0]["message"]
            content = message.get("content")
            raw = self._unread_reply(message)

            # Parse JSON response
            if not content or not content.strip():
                raise LLMResponseError(f"Empty response from {self.label}")

            # Try to extract JSON if wrapped in markdown or other text
            content = _LEADING_REASONING_RE.sub("", content, count=1).strip()

            # Strip LM Studio channel tags if present
            # Example: <|start|>assistant<|channel|>commentary to=functions.send_message <|constrain|>json<|message|>{...}
            if "<|message|>" in content:
                # Extract JSON from between <|message|> tags
                start_idx = content.find("<|message|>")
                if start_idx != -1:
                    content = content[start_idx + 11:]  # Skip <|message|>
                    # Find end tag if present
                    end_idx = content.find("<|")
                    if end_idx != -1:
                        content = content[:end_idx]

            # Strip markdown code blocks
            if content.startswith("```json"):
                content = content[7:]  # Remove ```json
            if content.startswith("```"):
                content = content[3:]  # Remove ```
            if content.endswith("```"):
                content = content[:-3]  # Remove trailing ```
            content = content.strip()

            value = self._parse_structured(content)
            if not isinstance(value, dict):
                raise LLMResponseError(f"Structured output from {self.label} is not a JSON object")
            return LLMStructuredV1(value, usage)

        except json.JSONDecodeError as e:
            raise LLMResponseError(
                f"Failed to parse JSON from {self.label}: {e}\nResponse: {content[:200]}", raw_response=raw
            )
        except Exception as e:
            raise LLMResponseError(f"{self.label} structured output failed: {e}", raw_response=raw)

    def native_tool_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        tool_choice: str = "auto",
        *,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """One native tool-calling turn: the request carries ``tools``; nothing is added to the prompt.

        Returns the assistant message as the server sent it: ``content``,
        ``tool_calls`` (arguments left as the JSON text the model wrote) and
        ``reasoning_content`` (the server's separated reasoning, ``""`` when
        the model wrote none), plus ``reasoning_tokens`` from ``usage`` when
        the server reports it. ``extra`` are request fields that only a
        subclass's server knows.
        """
        payload = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "tools": list(tools),
            "tool_choice": tool_choice,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
            **(extra or {}),
        }
        data = self._make_request(payload)
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError(f"{self.label} native tool chat returned no message: {exc}")
        reasoning = message.get("reasoning_content")
        details = (data.get("usage") or {}).get("completion_tokens_details") or {}
        reasoning_tokens = details.get("reasoning_tokens")
        return {
            "content": message.get("content"),
            "tool_calls": [call for call in (message.get("tool_calls") or []) if isinstance(call, dict)],
            "reasoning_content": reasoning if isinstance(reasoning, str) else "",
            "reasoning_tokens": reasoning_tokens if isinstance(reasoning_tokens, int) else None,
            "finish_reason": choice.get("finish_reason"),
            "usage": usage_from_openai_block(data.get("usage")),
        }

    def _make_request(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Make HTTP request to LM Studio API."""
        try:
            if self.provider_name == "lmstudio" and self.loop_guard_seconds is not None and "tools" not in payload:
                from .lmstudio_stream import read_completion

                deadline = time.monotonic() + self.loop_guard_seconds
                body = {**payload, "stream": True, "stream_options": {"include_usage": True}}
                with requests.post(
                    self.api_url, headers={"Content-Type": "application/json"},
                    json=body, stream=True, timeout=self.loop_guard_seconds,
                ) as response:
                    try:
                        response.raise_for_status()
                    except requests.exceptions.HTTPError as exc:
                        # Read the refusal while the streaming response is still open.
                        raise self._http_error(f"{self.label} HTTP error: {exc}", response) from exc
                    return read_completion(response, deadline)
            response = requests.post(
                self.api_url,
                headers={"Content-Type": "application/json"},
                json=payload,
                timeout=120  # Longer timeout for local models
            )
            response.raise_for_status()
            return response.json()

        except (LLMResponseError, LLMConnectionError):
            raise
        except requests.exceptions.ConnectionError:
            error_msg = f"Cannot connect to {self.label} at {self.base_url}\n{self.connection_help}"
            raise LLMConnectionError(error_msg)
        except requests.exceptions.Timeout as e:
            raise LLMConnectionError(f"{self.label} request timed out: {e}")
        except requests.exceptions.HTTPError as e:
            raise self._http_error(f"{self.label} HTTP error: {e}", e.response)
        except Exception as e:
            raise LLMConnectionError(f"{self.label} request failed: {e}")

    def test_connection(self) -> bool:
        """Test LM Studio connection."""
        try:
            # Try to list models endpoint
            response = requests.get(
                f"{self.base_url}/v1/models",
                timeout=5
            )
            return response.status_code == 200
        except Exception:
            return False
