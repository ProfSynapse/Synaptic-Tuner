## Shared LLM Client System

Unified interface to multiple LLM providers used throughout the codebase.

### **Supported Providers**

| Provider | Type | Use Case |
|----------|------|----------|
| **OpenRouter** | Cloud | Access to Claude, GPT, etc. via API |
| **OpenAI Responses** | Cloud | Direct OpenAI Responses API for text and structured output |
| **LM Studio** | Local | Run models locally on your machine |
| **llama-server** | Local | llama.cpp's own server; the only one that can limit thinking per request |
| **Ollama** | Local | Run models locally via Ollama |

### **Quick Start**

```python
from shared.llm import create_client

# Auto-detect from environment variables
client = create_client()

# Simple chat -> LLMCompletionV1 (never a bare str)
completion = client.chat([
    {"role": "user", "content": "Hello!"}
])
print(completion.text)
print(completion.usage)   # UsageRecordV1 (measured) or None

# Structured output with JSON schema -> LLMStructuredV1 (never a bare dict)
schema = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "number"}
    },
    "required": ["answer", "confidence"]
}
result = client.structured_output(messages, schema)
print(result.value["answer"], result.usage)
```

### **Usage metering**

Every adapter fills `usage` from the provider response when it reports prompt
and completion token counts (`shared/llm/usage.py`):

| Provider | Source of the counts |
|---|---|
| OpenRouter | `usage.prompt_tokens` / `usage.completion_tokens` |
| OpenAI Responses | `usage.input_tokens` / `usage.output_tokens` |
| LM Studio | OpenAI-compatible `usage` block when the server sends one |
| Ollama | top-level `prompt_eval_count` / `eval_count` |
| Unsloth | exact prompt and generated token tensor lengths |

When the provider reports nothing, `usage` is `None` (the `unavailable` case).
No adapter estimates tokens or invents a cost; `cost_minor_units` stays `None`
because none of these providers returns an exact minor-unit amount.
`UsageAccumulator` sums per-call usage into one per-run record and flags a run
as indeterminate when any call went unmeasured; `MeteredLLMClient`
(`shared/llm/metering.py`) wraps a client so every call is counted.

### **Configuration**

Set environment variables in `.env`:

```bash
# Default provider for improvement engine
IMPROVEMENT_BACKEND=openrouter  # or openai_responses, lmstudio, llama_server, ollama
IMPROVEMENT_MODEL=~anthropic/claude-haiku-latest

# OpenRouter (cloud)
OPENROUTER_API_KEY=sk-or-v1-your-key-here
OPENROUTER_THINKING_EFFORT=medium  # Optional: none, minimal, low, medium, high, xhigh

# OpenAI Responses (cloud)
OPENAI_API_KEY=sk-your-key-here
OPENAI_RESPONSES_BASE_URL=https://api.openai.com/v1
OPENAI_RESPONSES_TIMEOUT_SECONDS=60
OPENAI_RESPONSES_STORE=false
OPENAI_RESPONSES_STRUCTURED_OUTPUT_STRICT=false
OPENAI_RESPONSES_THINKING_EFFORT=medium  # Optional: model-dependent reasoning effort

# LM Studio (local)
LMSTUDIO_HOST=localhost
LMSTUDIO_PORT=1234

# llama-server (local)
LLAMA_SERVER_HOST=localhost
LLAMA_SERVER_PORT=8080

# Ollama (local)
OLLAMA_HOST=localhost
OLLAMA_PORT=11434
```

### **Usage Examples**

#### **1. OpenRouter (Cloud)**

The default is the rolling alias `~anthropic/claude-haiku-latest`. To use
OpenAI through OpenRouter, set `IMPROVEMENT_MODEL=~openai/gpt-luna-latest`.
Rolling aliases follow new releases, so results can change when they move.

```bash
# .env
IMPROVEMENT_BACKEND=openrouter
IMPROVEMENT_MODEL=~anthropic/claude-haiku-latest
OPENROUTER_API_KEY=sk-or-v1-...
```

```python
from shared.llm import create_client

client = create_client()
response = client.chat([{"role": "user", "content": "Hello!"}])
```

#### **2. OpenAI Responses (Cloud)**

The direct API defaults to `DEFAULT_OPENAI_MODEL` (`gpt-6-luna`) when no model
is configured. OpenAI's [model docs](https://developers.openai.com/api/docs/models/gpt-6-luna)
document this ID but no rolling Luna alias; OpenRouter aliases apply only to OpenRouter.

```bash
# .env
IMPROVEMENT_BACKEND=openai_responses
IMPROVEMENT_MODEL=gpt-6-luna
OPENAI_API_KEY=sk-...
```

```python
from shared.llm import create_client

client = create_client()
response = client.chat([{"role": "user", "content": "Hello!"}])
```

The provider calls `POST /v1/responses`, sends `store: false` by default, maps the shared `max_tokens` argument to `max_output_tokens`, and uses `text.format` for JSON Schema structured output. Structured-output strict mode defaults to false for schema compatibility and can be enabled with `OPENAI_RESPONSES_STRUCTURED_OUTPUT_STRICT=true` or explicit config.

For reasoning models, set `thinking_effort` in config defaults or `OPENAI_RESPONSES_THINKING_EFFORT` in the environment. The provider maps it to Responses API `reasoning.effort`.

#### **3. LM Studio (Local)**

```bash
# .env
IMPROVEMENT_BACKEND=lmstudio
IMPROVEMENT_MODEL=local-model
LMSTUDIO_HOST=localhost  # Or IP if on Windows from WSL
LMSTUDIO_PORT=1234
```

```python
from shared.llm import create_client

client = create_client()
response = client.chat([{"role": "user", "content": "Hello!"}])
```

**Catching a repeating response.** Set `LMSTUDIO_LOOP_GUARD_SECONDS=1800` for a
process that uses LM Studio, or pass `loop_guard_seconds=1800` to
`LMStudioClient`. The value sets the per-call timeout in seconds. Omit the
setting for the original non-streaming behavior. Pass `None` explicitly to
disable it on one client. The factory accepts `lmstudio_loop_guard_seconds`
in its configuration defaults. Native tool calls keep their original transport.

The guard reads OpenAI-compatible text streams, including structured answers.
It warns once at 32,768 characters, reporting only counts for the total and
for separate reasoning fields, and keeps reading. It checks each text or
reasoning field separately every 256 characters and at completion. An exact
cycle spanning at least 2,048 characters and eight consecutive copies of a
unit up to 2,048 characters long closes that request.

For separate reasoning fields only, the guard also checks for repeated
passages with small edits. It splits each new 4,096-character block into
32-character fragments and looks for each fragment in the previous 16,384
characters of that field. It stops for suspected repetition when at least 90%
of fragments match in each of three consecutive blocks. Visible text and
inline thinking only get the exact cycle check.

A guard failure raises `LLMResponseError` without a partial answer.
The caller still owns any retries.
No output or reasoning token limit is added. Long legitimate repetitions can
trigger the guard. Paraphrases and hidden reasoning that the server never
streams can evade it.

Use a server that sends one choice, a normal stop and `[DONE]`. If it sends
usage, the client reads it even after the stop. Malformed or interrupted
streams fail without replay. The client checks elapsed time as bytes arrive
and uses the configured socket timeout while waiting for data. Each SSE event
must fit within 1 MiB and end with a blank line.

#### **4. Ollama (Local)**

```bash
# .env
IMPROVEMENT_BACKEND=ollama
IMPROVEMENT_MODEL=llama2
OLLAMA_HOST=localhost
OLLAMA_PORT=11434
```

```python
from shared.llm import create_client

client = create_client()
response = client.chat([{"role": "user", "content": "Hello!"}])
```

#### **5. Explicit Configuration**

```python
from shared.llm import create_client

# Override environment variables
client = create_client(
    provider="ollama",
    model="mistral"
)

# Or use different env prefix
client = create_client(env_prefix="EVAL")  # Uses EVAL_BACKEND, EVAL_MODEL
```

### **Adding New Providers**

Super easy! Just implement the `BaseLLMClient` interface:

```python
# shared/llm/providers/new_provider.py
from ..base import BaseLLMClient
from ..exceptions import LLMConnectionError, LLMResponseError
from ..usage import LLMCompletionV1, LLMStructuredV1, usage_from_counts

class NewProviderClient(BaseLLMClient):
    @property
    def provider_name(self) -> str:
        return "newprovider"

    @property
    def model_name(self) -> str:
        return self.model

    def chat(self, messages, temperature=0.7, max_tokens=1024, **kwargs) -> LLMCompletionV1:
        # Implement chat logic; return LLMCompletionV1(text, usage_or_None)
        pass

    def structured_output(self, messages, schema, temperature=0.3, max_tokens=2048, **kwargs) -> LLMStructuredV1:
        # Implement structured output logic; return LLMStructuredV1(value, usage_or_None)
        pass

    def test_connection(self) -> bool:
        # Implement connection test
        pass
```

Then register in `factory.py`:

```python
from .providers.new_provider import NewProviderClient

def create_client(...):
    # ...
    elif config.provider == "newprovider":
        return NewProviderClient(...)
```

### **Architecture**

```
shared/llm/
├── __init__.py          # Public API
├── base.py              # BaseLLMClient interface
├── config.py            # Configuration classes
├── exceptions.py        # Custom exceptions
├── factory.py           # Client factory
└── providers/
    ├── openrouter.py
    ├── lmstudio.py
    ├── llama_server.py
    └── ollama.py
```

### **API Reference**

#### **create_client()**

```python
def create_client(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    config: Optional[LLMConfig] = None,
    env_prefix: str = "IMPROVEMENT"
) -> BaseLLMClient
```

Create an LLM client based on configuration.

#### **BaseLLMClient Methods**

```python
# Simple chat
completion: LLMCompletionV1 = client.chat(   # .text: str, .usage: UsageRecordV1 | None
    messages: List[Dict[str, str]],
    temperature: float = 0.7,
    max_tokens: int = 1024,
    **kwargs
)

# Structured output
result: LLMStructuredV1 = client.structured_output(   # .value: dict, .usage
    messages: List[Dict[str, str]],
    schema: Dict[str, Any],
    temperature: float = 0.3,
    max_tokens: int = 2048,
    **kwargs
)

# Test connection
is_connected: bool = client.test_connection()

# Properties
provider_name: str = client.provider_name
model_name: str = client.model_name
```

### **Notes**

- **Structured output support varies by provider**:
  - OpenRouter: Full JSON Schema support via Chat Completions response format
  - OpenAI Responses: JSON Schema support via Responses `text.format`
  - LM Studio: Basic JSON object format
  - Ollama: JSON format hint

- **WSL + LM Studio**: If running LM Studio on Windows, enable "Serve on Local Network" and set `LMSTUDIO_HOST` to the Windows IP address.

- **Error handling**: All methods raise `LLMError` subclasses:
  - `LLMConnectionError` - Connection/network issues
  - `LLMResponseError` - Invalid/malformed responses
  - `LLMConfigError` - Configuration problems
