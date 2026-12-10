"""
Shared LLM client system for Toolset-Training.

Provides unified interface to multiple LLM providers:
- OpenRouter (cloud)
- OpenAI Responses API (cloud)
- LM Studio (local)
- Ollama (local)

Easy to add new providers - just implement BaseLLMClient interface.

Usage:
    from shared.llm import create_client

    # Auto-detect from environment variables
    client = create_client()

    # Or specify explicitly
    client = create_client(provider="lmstudio", model="local-model")

    # Chat completion: LLMCompletionV1 with .text and .usage
    completion = client.chat([
        {"role": "user", "content": "Hello!"}
    ])
    print(completion.text)

    # Structured output with JSON schema
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "confidence": {"type": "number"}
        },
        "required": ["answer", "confidence"]
    }
    result = client.structured_output(messages, schema)   # LLMStructuredV1
    print(result.value["answer"], result.usage)

Environment variables:
    IMPROVEMENT_BACKEND=openrouter  # or openai_responses, lmstudio, ollama
    IMPROVEMENT_MODEL=~anthropic/claude-haiku-latest
    OPENROUTER_API_KEY=sk-or-v1-...
    OPENAI_API_KEY=sk-...
    LMSTUDIO_HOST=localhost
    LMSTUDIO_PORT=1234
    OLLAMA_HOST=localhost
    OLLAMA_PORT=11434
"""

from .base import BaseLLMClient
from .config import DEFAULT_MODEL, DEFAULT_OPENAI_MODEL, LLMConfig
from .usage import LLMCompletionV1, LLMStructuredV1
from .factory import create_client, list_providers
from .exceptions import (
    LLMError,
    LLMConnectionError,
    LLMResponseError,
    LLMConfigError
)

__all__ = [
    # Main API
    "create_client",
    "list_providers",

    # Base classes and defaults
    "BaseLLMClient",
    "DEFAULT_MODEL",
    "DEFAULT_OPENAI_MODEL",
    "LLMConfig",

    # Return types
    "LLMCompletionV1",
    "LLMStructuredV1",

    # Exceptions
    "LLMError",
    "LLMConnectionError",
    "LLMResponseError",
    "LLMConfigError",
]
