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
def fake_server(replies):
    seen = []
    pending = list(replies)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": pending.pop(0)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield LMStudioClient(host="127.0.0.1", port=server.server_address[1], model="local-test-model"), seen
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
