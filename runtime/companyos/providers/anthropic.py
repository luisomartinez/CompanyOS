"""Anthropic Messages API provider (stdlib HTTP, no SDK required)."""

from __future__ import annotations

from typing import Any, Mapping

from ..config import ProviderConfig
from ..errors import ProviderError
from ..models import Usage
from . import Completion, Message, Provider, ToolCall, ToolSpec
from ._http import post_json, require_key

_API_VERSION = "2023-06-01"

#: Thinking counts toward max_tokens, so a small cap can leave no room for the answer.
_MIN_MAX_TOKENS = 16_000
_HTTP_TIMEOUT_S = 600.0


class AnthropicProvider(Provider):
    name = "anthropic"
    default_model = "claude-opus-5-6"

    def __init__(self, config: ProviderConfig) -> None:
        super().__init__(config)
        self.base_url = (config.base_url or "https://api.anthropic.com").rstrip("/")
        self.api_key_env = config.api_key_env or "ANTHROPIC_API_KEY"

    def preflight(self) -> None:
        require_key(self.api_key_env, self.name)

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        purpose: str = "",
        context: Mapping[str, Any] | None = None,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or max(self.config.max_tokens, _MIN_MAX_TOKENS),
            "messages": self._messages(messages),
        }
        # Current Claude models reject sampling parameters, so the configured
        # default is not sent; only an explicit per-call value is.
        if temperature is not None:
            payload["temperature"] = temperature
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": dict(t.parameters)
                    or {"type": "object", "properties": {}},
                }
                for t in tools
            ]
        payload.update(self.config.extra)

        data = await post_json(
            f"{self.base_url}/v1/messages",
            payload,
            {
                "x-api-key": require_key(self.api_key_env, self.name),
                "anthropic-version": _API_VERSION,
            },
            timeout=_HTTP_TIMEOUT_S,
        )
        return self._parse(data)

    @classmethod
    def _messages(cls, messages: list[Message]) -> list[dict]:
        """Wire messages, with one turn's tool results in a single user message."""
        wire: list[dict] = []
        previous = ""
        for message in messages:
            item = cls._message(message)
            if message.role == "tool" and previous == "tool":
                wire[-1]["content"].extend(item["content"])
            else:
                wire.append(item)
            previous = message.role
        return wire

    @staticmethod
    def _message(message: Message) -> dict:
        if message.role == "tool":
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id,
                        "content": message.content,
                    }
                ],
            }
        if message.role == "assistant" and message.replay:
            return {"role": "assistant", "content": message.replay}
        return {"role": message.role, "content": message.content}

    def _parse(self, data: dict) -> Completion:
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in data.get("content", []):
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block.get("id", ""),
                        name=block.get("name", ""),
                        arguments=block.get("input", {}) or {},
                    )
                )
        stop_reason = data.get("stop_reason", "")
        if stop_reason == "refusal":
            raise ProviderError("the model declined this request (stop_reason: refusal)")
        if stop_reason == "max_tokens" and (tool_calls or not any(text_parts)):
            raise ProviderError("the response hit max_tokens before it was usable")
        usage = data.get("usage", {})
        return Completion(
            text="\n".join(p for p in text_parts if p).strip(),
            tool_calls=tuple(tool_calls),
            usage=Usage(
                int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
            ),
            provider=self.name,
            model=data.get("model", self.model),
            stop_reason=stop_reason,
            raw=data,
            replay=data.get("content"),
        )
