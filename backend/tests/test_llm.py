"""Runs the real provider SDKs against a local fake server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.core import llm
from app.core.config import settings

MESSAGES = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    {"role": "user", "content": "who am I?"},
]


@pytest.fixture
def server(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            server.requests.append((self.path, body))
            status, reply = server.reply
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    llm._gemini_client.cache_clear()
    llm._anthropic_client.cache_clear()
    yield server
    server.shutdown()
    llm._gemini_client.cache_clear()
    llm._anthropic_client.cache_clear()


async def test_gemini_request_and_reply(server):
    server.reply = 200, {"candidates": [{
        "content": {"role": "model", "parts": [{"text": " You are Asha. "}]},
        "finishReason": "STOP",
    }]}
    assert await llm.generate(MESSAGES, system="Be brief") == "You are Asha."
    path, body = server.requests[0]
    assert f"models/{settings.GEMINI_MODEL}:generateContent" in path
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["systemInstruction"]["parts"][0]["text"] == "Be brief"


async def test_gemini_blocked_reply(server):
    server.reply = 200, {"promptFeedback": {"blockReason": "SAFETY"}}
    with pytest.raises(llm.AIRefusedError):
        await llm.generate(MESSAGES)


async def test_gemini_rate_limit_is_not_retried(server):
    server.reply = 429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}}
    with pytest.raises(llm.AIRateLimitError):
        await llm.generate(MESSAGES)
    assert len(server.requests) == 1


async def test_anthropic_request_and_reply(server, monkeypatch):
    monkeypatch.setattr(settings, "AI_PROVIDER", "anthropic")
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", "test-key")
    server.reply = 200, {
        "id": "msg_1", "type": "message", "role": "assistant", "model": settings.CLAUDE_MODEL,
        "content": [
            {"type": "thinking", "thinking": "", "signature": "x"},
            {"type": "text", "text": "You are Asha."},
        ],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }
    assert await llm.generate(MESSAGES, system="Be brief") == "You are Asha."
    assert server.requests[0][1]["system"] == "Be brief"


async def test_missing_key(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    with pytest.raises(llm.AINotConfiguredError, match="GEMINI_API_KEY"):
        await llm.generate(MESSAGES)
