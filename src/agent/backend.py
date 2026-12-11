"""One local Chat Completions client serves Ollama and compatible runtimes."""

import http.client
import json
import os
from typing import Any, Protocol
from urllib.parse import urlsplit

from ..config import ChatConfig

Message = dict[str, Any]
ToolSchema = dict[str, Any]


class BackendError(Exception):
    """A transport or model protocol failure, suitable for a run trace."""

    def __init__(self, detail: str, message: Message | None = None) -> None:
        super().__init__(detail)
        self.message = message


class Backend(Protocol):
    def complete(self, messages: list[Message], tools: list[ToolSchema], seed: int) -> Message: ...


class LocalChatBackend:
    def __init__(self, config: ChatConfig) -> None:
        self.config = config

    def complete(self, messages: list[Message], tools: list[ToolSchema], seed: int) -> Message:
        url = urlsplit(self.config.base_url)
        connection_type = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        # http.client connects directly. It never follows redirects or environment proxies.
        connection = connection_type(url.hostname, url.port, timeout=self.config.timeout_seconds)
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("OPENAI_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        payload = {
            "model": self.config.model, "messages": messages,
            "temperature": self.config.temperature, "seed": seed,
            "max_tokens": self.config.max_tokens, "stream": False,
        }
        if tools:
            payload["tools"] = tools
        try:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            connection.request("POST", url.path + "/chat/completions", body, headers)
            response = connection.getresponse()
            if response.status != 200:
                raise BackendError(f"Local model server returned HTTP {response.status}.")
            choice = json.load(response)["choices"][0]
            message = choice["message"]
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise BackendError("Expected an assistant message from the model.")
            # Only forward fields used by the chat protocol.
            visible = {k: message[k] for k in ("role", "content", "tool_calls") if k in message}
            if choice.get("finish_reason") not in {"stop", "tool_calls"}:
                raise BackendError(f"Model generation ended with {choice.get('finish_reason')!r}.", visible)
            return visible
        except (OSError, http.client.HTTPException) as exc:
            raise BackendError(f"Local model connection failed: {exc}") from exc
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise BackendError("Malformed Chat Completions response.") from exc
        finally:
            connection.close()
