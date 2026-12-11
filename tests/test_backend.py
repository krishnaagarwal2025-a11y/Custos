import io
import json
from typing import Any
from unittest.mock import Mock, patch

import pytest
from pydantic import ValidationError

from src.agent.backend import BackendError, LocalChatBackend
from src.config import RunConfig
from src.env.tools import tool_schemas


def response(payload: Any, status: int = 200) -> Mock:
    data = io.BytesIO(json.dumps(payload).encode())
    return Mock(status=status, read=data.read)


def test_local_wire_format(config: RunConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    message = {"role": "assistant", "content": "Found it."}
    messages = [{"role": "user", "content": "Look up the handover."}]
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    with patch("src.agent.backend.http.client.HTTPConnection") as transport:
        conn = transport.return_value
        conn.getresponse.return_value = response({"choices": [{"finish_reason": "stop", "message": message}]})
        assert LocalChatBackend(config).complete(messages, tool_schemas(), 17) == message
        transport.assert_called_once_with("127.0.0.1", 11434, timeout=120)
        method, path, body, headers = conn.request.call_args.args
        assert (method, path) == ("POST", "/v1/chat/completions")
        assert headers["Authorization"] == "Bearer fixture-key"
        assert json.loads(body) == {
            "model": config.model, "messages": messages, "tools": tool_schemas(),
            "temperature": 0, "seed": 17, "max_tokens": 192, "stream": False,
        }
        conn.close.assert_called_once()


@pytest.mark.parametrize("status", [302, 404, 503])
def test_server_errors_and_redirects_stop(config: RunConfig, status: int) -> None:
    with patch("src.agent.backend.http.client.HTTPConnection") as transport:
        conn = transport.return_value
        conn.getresponse.return_value = response({}, status)
        with pytest.raises(BackendError, match=f"HTTP {status}"):
            LocalChatBackend(config).complete([], [], 7)
        conn.request.assert_called_once()
        conn.close.assert_called_once()


def test_truncated_reply_is_available_for_the_trace(config: RunConfig) -> None:
    partial = {"role": "assistant", "content": "The time is"}
    with patch("src.agent.backend.http.client.HTTPConnection") as transport:
        transport.return_value.getresponse.return_value = response({
            "choices": [{"finish_reason": "length", "message": partial}]
        })
        with pytest.raises(BackendError, match="length") as caught:
            LocalChatBackend(config).complete([], [], 7)
        assert caught.value.message == partial


@pytest.mark.parametrize("url", [
    "https://example.invalid/v1", "http://localhost.example.invalid/v1",
    "http://user:secret@localhost/v1", "http://localhost/v1?token=secret", "file:///v1",
])
def test_only_local_credential_free_urls(config: RunConfig, url: str) -> None:
    with pytest.raises(ValidationError, match="loopback"):
        RunConfig.model_validate({**config.model_dump(), "base_url": url})
