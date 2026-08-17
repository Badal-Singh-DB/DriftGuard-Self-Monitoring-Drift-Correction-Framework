"""NVIDIA NIM API client for LLM inference."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from driftguard.core.config import get_settings

log = logging.getLogger(__name__)


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class CompletionResponse:
    text: str
    usage: dict[str, int]
    model: str
    latency_ms: int
    raw: dict[str, Any]


class NVIDIAClient:
    """Async client for NVIDIA NIM chat completions."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ):
        settings = get_settings()
        self.api_key = api_key or settings.nvidia_api_key
        if not self.api_key or self.api_key.strip() == "":
            raise ValueError(
                "NVIDIA_API_KEY not set. Please set it in .env or pass it to the client. "
                "Get your API key at https://build.nvidia.com"
            )
        self.base_url = (base_url or settings.nvidia_base_url).rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "NVIDIAClient":
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=self.timeout,
        )
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.aclose()

    @retry(
        wait=wait_exponential_jitter(initial=1, max=30),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def complete(
        self,
        model: str,
        messages: list[ChatMessage],
        temperature: float = 0.2,
        top_p: float = 0.9,
        max_tokens: int = 2048,
        stream: bool = False,
    ) -> CompletionResponse:
        if not self._client:
            raise RuntimeError("Client not initialized. Use async context manager.")

        start = time.perf_counter()
        payload = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": stream,
        }

        resp = await self._client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()

        latency = int((time.perf_counter() - start) * 1000)

        choice = data["choices"][0]
        text = choice["message"]["content"]
        usage = data.get("usage", {})

        return CompletionResponse(
            text=text,
            usage=usage,
            model=data.get("model", model),
            latency_ms=latency,
            raw=data,
        )

    async def complete_with_json(
        self,
        model: str,
        messages: list[ChatMessage],
        schema: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[CompletionResponse, dict[str, Any]]:
        """Complete and parse JSON according to schema."""
        json_prompt = (
            "Respond with valid JSON matching this schema:\n"
            f"{json.dumps(schema, indent=2)}\n\n"
            "Do not include any explanation, only the JSON object."
        )
        msgs = messages + [ChatMessage(role="system", content=json_prompt)]
        resp = await self.complete(model, msgs, **kwargs)
        try:
            parsed = json.loads(resp.text)
        except json.JSONDecodeError as e:
            log.warning("Failed to parse JSON response: %s", e)
            parsed = {}
        return resp, parsed


class SyncNVIDIAClient:
    """Synchronous wrapper for convenience."""

    def __init__(self, *args: Any, **kwargs: Any):
        self._async = NVIDIAClient(*args, **kwargs)

    def __enter__(self) -> "SyncNVIDIAClient":
        self._async.__enter__()
        return self

    def __exit__(self, *args: Any) -> None:
        self._async.__exit__(*args)

    def complete(self, *args: Any, **kwargs: Any) -> CompletionResponse:
        return asyncio.run(self._async.complete(*args, **kwargs))

    def complete_with_json(self, *args: Any, **kwargs: Any):
        return asyncio.run(self._async.complete_with_json(*args, **kwargs))