"""LM Studio provider against a fake OpenAI-compatible server on 127.0.0.1.

No real model server is contacted: a local HTTP server on an ephemeral port
answers /v1/chat/completions with scripted replies and records each request.
"""

from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from SynthChat.llm.caller import call_llm_structured
from shared.llm.exceptions import LLMResponseError
from shared.llm.providers.lmstudio import LMStudioClient

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}


@contextmanager
def fake_server(replies, *, loop_guard_seconds=None):
    seen = []
    pending = list(replies)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            reply = pending.pop(0)
            body = reply if isinstance(reply, bytes) else json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": reply}}]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if isinstance(reply, bytes) else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield LMStudioClient(host="127.0.0.1", port=server.server_address[1], model="local-test-model", loop_guard_seconds=loop_guard_seconds), seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_structured_output_does_not_change_the_callers_messages():
    messages = [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "Hi"}]
    original = json.loads(json.dumps(messages))
    with fake_server(['{"answer": "a"}', '{"answer": "b"}']) as (client, seen):
        assert client.structured_output(messages, SCHEMA).value == {"answer": "a"}
        assert client.structured_output(messages, SCHEMA).value == {"answer": "b"}
    assert messages == original
    for request in seen:
        system = request["messages"][0]["content"]
        assert system.startswith("Be terse.")
        assert system.count("You must respond with valid JSON") == 1


def test_retries_send_the_schema_instruction_once():
    """SynthChat reuses one message list across retries of a structured call."""
    with fake_server(["not json", '{"answer": "ok"}']) as (client, seen):
        payload = call_llm_structured(
            prompt="Answer.",
            schema=SCHEMA,
            default_client=client,
            randomize=False,
            system_prompt="You write JSON.",
            max_retries=2,
        )
    assert payload == {"answer": "ok"}
    assert len(seen) == 2
    assert [request["messages"][0]["content"].count("You must respond with valid JSON") for request in seen] == [1, 1]


def test_leading_reasoning_block_is_ignored():
    reply = '<think>\nThe schema wants {"answer": ...}; keep it short.\n</think>\n\n{"answer": "yes"}'
    with fake_server([reply]) as (client, _seen):
        assert client.structured_output([{"role": "user", "content": "q"}], SCHEMA).value == {"answer": "yes"}


def test_reasoning_without_an_answer_still_fails_clearly():
    with fake_server(["<think>only thinking</think>"]) as (client, _seen):
        with pytest.raises(LLMResponseError, match="Failed to parse JSON"):
            client.structured_output([{"role": "user", "content": "q"}], SCHEMA)


def _event(delta=None, *, finish=None):
    choice = {"index": 0, "delta": delta or {}, "finish_reason": finish}
    return b"data: " + json.dumps({"model": "local-test-model", "choices": [choice]}, ensure_ascii=False).encode() + b"\n\n"


_END = _event(finish="stop") + b"data: [DONE]\n\n"


def test_guard_streams_text_and_usage_and_preserves_the_contract(caplog):
    body = b": keepalive\n\n" + _event({"role": "assistant"})
    # More than the warning threshold, but progressing. Include split multibyte text.
    text = "".join(f"number {i} " for i in range(5000))
    body += _event({"reasoning_content": text})
    body += _event({"content": '{"answer":"'}) + _event({"content": 'caf\u00e9 \u2600"}'})
    body += _event(finish="stop")
    body += b'data: {"choices":[],"usage":{"prompt_tokens":31,"completion_tokens":71}}\n\ndata: [DONE]\n\n'
    with fake_server([body], loop_guard_seconds=10) as (client, seen):
        result = client.structured_output([], SCHEMA, enforce_schema=True, max_tokens=-1)
    assert result.value == {"answer": "caf\u00e9 \u2600"}
    assert (result.usage.input_tokens, result.usage.output_tokens) == (31, 71)
    assert len(seen) == 1 and seen[0]["stream"] is True
    assert seen[0]["stream_options"] == {"include_usage": True}
    assert seen[0]["max_tokens"] == -1
    assert seen[0]["response_format"]["json_schema"]["schema"] == SCHEMA
    assert f"{len(text)} in separate reasoning fields" in caplog.text
    assert caplog.text.count("Long LM Studio response") == 1 and "number 1" not in caplog.text


@pytest.mark.parametrize("field", ["content", "reasoning", "reasoning_content", "thinking"])
def test_loop_interrupts_before_terminal_event_without_saving_partial_text(field, monkeypatch):
    import requests

    class Stream(requests.Response):
        closed_by_guard = False

        def iter_content(self, **kwargs):
            yield _event({"content": '{"answer":"partial"}'})
            for _ in range(160):
                yield _event({field: "private fragment "})
            pytest.fail("guard missed the repeated passage")

        def close(self):
            self.closed_by_guard = True

    response = Stream()
    response.status_code = 200
    monkeypatch.setattr(requests, "post", lambda *a, **kw: response)
    with pytest.raises(LLMResponseError, match="repetition") as err:
        LMStudioClient(loop_guard_seconds=10).structured_output([], SCHEMA)
    assert err.value.raw_response is None and response.closed_by_guard
    assert "private fragment" not in str(err.value) and "partial" not in str(err.value)


def test_exact_boundaries_and_split_channels():
    from shared.llm.providers.lmstudio_stream import _Tail

    block = "".join(chr(0x400 + i) for i in range(2048))
    for period in (1, 5, 256, 350, 2048):
        tail = _Tail()
        chunk = block[:period]
        repeated = (chunk * 2048)[:max(2048, period * 8)]
        tail.feed(repeated[:-1])
        tail.check()
        with pytest.raises(LLMResponseError, match="repetition"):
            tail.feed(repeated[-1])
            tail.check()
    # Each field contains only four repeats and must stay separate.
    data = _event({"reasoning": block * 4}) + _event({"content": block * 4}) + _END
    with fake_server([data], loop_guard_seconds=10) as (client, _):
        assert client.chat([]).text == block * 4


@pytest.mark.parametrize("ending", [
    b"", _event(finish="stop"), b"data: [DONE]\n\n",
    _event(finish="length") + b"data: [DONE]\n\n",
    b'data: {"error":"private details"}\n\n', b'data: broken\n\n',
    _event({"tool_calls": [{}]}) + _END,
])
def test_bad_stream_never_returns_a_partial_grade(ending):
    with fake_server([_event({"content": '{"answer":"ok"}'}) + ending], loop_guard_seconds=10) as (client, seen):
        with pytest.raises(LLMResponseError) as err:
            client.structured_output([], SCHEMA)
        assert len(seen) == 1 and err.value.raw_response is None
        assert "private details" not in str(err.value)


def test_opt_in_is_local_to_one_provider_and_excludes_tool_calls(monkeypatch):
    from shared.llm import create_client
    from shared.llm.config import LLMConfig

    monkeypatch.setenv("LMSTUDIO_LOOP_GUARD_SECONDS", "1800")
    from shared.llm.providers.llama_server import LlamaServerClient

    assert create_client(provider="lmstudio").loop_guard_seconds == 1800
    assert LMStudioClient().loop_guard_seconds == 1800
    assert LlamaServerClient().loop_guard_seconds is None
    assert LMStudioClient(loop_guard_seconds=None).loop_guard_seconds is None
    assert create_client(provider="lmstudio", config_defaults={"lmstudio_loop_guard_seconds": None}).loop_guard_seconds is None
    monkeypatch.setenv("LMSTUDIO_LOOP_GUARD_SECONDS", "no")
    with pytest.raises(ValueError, match="positive"):
        create_client(provider="lmstudio")
    assert LLMConfig.from_env(config_defaults={"provider": "ollama"}).lmstudio_loop_guard_seconds is None
    with fake_server(["ok"], loop_guard_seconds=10) as (client, seen):
        assert client.native_tool_chat([], [])["content"] == "ok"
        assert seen[0]["stream"] is False and "stream_options" not in seen[0]
    with fake_server(["ok"]) as (client, seen):
        assert client.chat([]).text == "ok"
        assert seen[0]["stream"] is False and "stream_options" not in seen[0]


def test_deadline_applies_while_stream_is_still_sending_data(monkeypatch):
    from shared.llm.providers import lmstudio_stream
    from shared.llm.exceptions import LLMConnectionError

    class Events:
        def iter_content(self, **kwargs):
            yield _event({"content": "part"})
            yield b": keepalive"
            pytest.fail("deadline missed")

    ticks = iter([0, 11])
    monkeypatch.setattr(lmstudio_stream.time, "monotonic", lambda: next(ticks))
    with pytest.raises(LLMConnectionError, match="deadline"):
        lmstudio_stream.read_completion(Events(), deadline=10)


def test_guard_keeps_http_refusal_classification(monkeypatch):
    import requests
    from shared.llm.exceptions import LLMRequestRefused, request_refused

    response = requests.Response()
    response.status_code = 400
    response._content = b'{"error":{"code":"context_length_exceeded"}}'
    response._content_consumed = True
    monkeypatch.setattr(requests, "post", lambda *a, **kw: response)
    with pytest.raises(LLMResponseError) as err:
        LMStudioClient(loop_guard_seconds=10).structured_output([], SCHEMA)
    assert isinstance(request_refused(err.value), LLMRequestRefused)


def test_one_repeating_call_does_not_poison_the_next_call():
    repeated = _event({"content": "<think>" + "do it again " * 400}) + _END
    good = _event({"content": "ready"}) + _END
    with fake_server([repeated, good], loop_guard_seconds=10) as (client, seen):
        with pytest.raises(LLMResponseError, match="repetition"):
            client.chat([])
        assert client.chat([]).text == "ready"
        assert len(seen) == 2


@pytest.mark.parametrize("malformed", [
    _event(finish="stop") + b"data: [DONE]\n",
    _event(finish="stop").rstrip() + b"\ndata: [DONE]\n\n",
    b'data: {"choices":[{"delta":{},"finish_reason":"length","finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
    b'data: {"choices":[{"delta":{"content":"private","content":"ok"}}]}\n\n' + _END,
])
def test_only_complete_unambiguous_events_can_supply_a_verdict(malformed):
    with fake_server([_event({"content": '{"answer":"yes"}'}) + malformed], loop_guard_seconds=10) as (client, _):
        with pytest.raises(LLMResponseError) as err:
            client.structured_output([], SCHEMA)
        assert err.value.raw_response is None and "private" not in str(err.value)


def test_guard_checks_time_and_size_before_a_newline(monkeypatch):
    from shared.llm.providers import lmstudio_stream
    from shared.llm.exceptions import LLMConnectionError

    class Trickle:
        def iter_content(self, **kwargs):
            yield b"data: "
            yield b"0123456789"
            pytest.fail("unfinished event was not stopped")

    monkeypatch.setattr(lmstudio_stream, "_MAX_EVENT_BYTES", 12)
    with pytest.raises(LLMResponseError, match="Oversized"):
        lmstudio_stream.read_completion(Trickle(), deadline=float("inf"))
    ticks = iter([0, 11])
    monkeypatch.setattr(lmstudio_stream.time, "monotonic", lambda: next(ticks))
    with pytest.raises(LLMConnectionError, match="deadline"):
        lmstudio_stream.read_completion(Trickle(), deadline=10)


def test_split_utf8_and_multiline_crlf_event():
    stream = 'data: {"choices":\r\ndata: [{"delta": {"content": "\u2600"}}]}\r\n\r\n'.encode()
    with fake_server([stream + _END], loop_guard_seconds=10) as (client, _):
        assert client.chat([]).text == "\u2600"


def _changing_blocks(count):
    # A different label each lap, with a passage longer than the exact limit.
    passage = "".join(f"item {i:04d} with a fixed description. " for i in range(120))
    return [f"{i:04d}" + passage[:4092] for i in range(count)]


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content", "thinking"])
def test_repeated_reasoning_with_minor_edits_fails_without_a_verdict(field):
    blocks = _changing_blocks(7)
    data = _event({"content": '{"answer":"partial"}'})
    for block in blocks:
        data += _event({field: block[:77]}) + _event({field: block[77:]})
    with fake_server([data + _END], loop_guard_seconds=10) as (client, seen):
        with pytest.raises(LLMResponseError, match="suspected repetition") as err:
            client.structured_output([], SCHEMA)
        assert err.value.raw_response is None and len(seen) == 1
        assert "partial" not in str(err.value) and "description" not in str(err.value)


def test_a_new_reasoning_block_resets_reuse_and_similar_visible_rows_are_allowed():
    blocks = _changing_blocks(9)
    fresh = "".join(f"new details {i} " for i in range(300))[:4096]
    assert len(fresh) == 4096
    thought = "".join(blocks[:6] + [fresh] + blocks[6:8])
    visible = "".join(blocks)
    data = _event({"reasoning": thought}) + _event({"content": visible}) + _END
    with fake_server([data], loop_guard_seconds=10) as (client, _):
        assert client.chat([]).text == visible


def test_reuse_threshold_compares_each_block_to_prior_text_only():
    from shared.llm.providers.lmstudio_stream import _Tail

    # 128 fragments per block. 115 hits fall short of 90%, 116 exceed it.
    for hits in (115, 116):
        tail = _Tail(reasoning=True)
        history = "".join(chr(0x400 + i) for i in range(16384))
        tail.feed(history)
        for index in range(3):
            start = index * 4096
            end = start + hits * 32
            block = history[start:end] + chr(0x5000 + index) * (4096 - hits * 32)
            if hits == 116 and index == 2:
                with pytest.raises(LLMResponseError, match="suspected repetition"):
                    tail.feed(block)
            else:
                tail.feed(block)
