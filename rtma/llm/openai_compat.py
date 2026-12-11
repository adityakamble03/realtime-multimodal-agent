"""OpenAI-compatible streaming backend.

Works with llama.cpp ``llama-server``, Ollama (``/v1``), vLLM, LM Studio and
hosted APIs (OpenAI, Groq, Gemini's OpenAI endpoint, ...).

With ``flavor='llamacpp'`` the warm-up path is enabled: a request carrying the
prefix (system + history + current images, no transcript) is sent with
``max_tokens=1`` and ``cache_prompt=true`` pinned to slot 0, so the image is
encoded and prefilled while the user is still talking. llama-server keys the
image chunk by a hash of its pixels, so the final request reuses the cached
prefix and only prefills the transcript tokens.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

import httpx

from ..config import LlmCfg
from ..util import now_ms
from .base import GenStats, PromptSpec, WarmStats

log = logging.getLogger("rtma.llm.openai")


class OpenAICompatLLM:
    def __init__(self, cfg: LlmCfg):
        self.cfg = cfg
        self.name = f"openai:{cfg.model}@{cfg.base_url}"
        self.client = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {cfg.api_key}"},
            timeout=httpx.Timeout(60.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=300),
        )
        self._lock = asyncio.Lock()  # one in-flight request => warm cache stays in slot 0
        self._pending_warm: PromptSpec | None = None

    def _body(self, spec: PromptSpec, max_tokens: int, stream: bool) -> dict:
        body = {
            "model": self.cfg.model,
            "messages": spec.openai_messages(),
            "max_tokens": max_tokens,
            "temperature": self.cfg.temperature,
            "stream": stream,
        }
        if self.cfg.flavor == "llamacpp":
            body.update({"cache_prompt": True, "id_slot": 0, "timings_per_token": False})
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    async def warm(self, spec: PromptSpec) -> WarmStats | None:
        if self.cfg.flavor != "llamacpp":
            return None
        st = WarmStats(t_start=now_ms())
        # Latest-wins: if a warm-up is already queued, replace its payload.
        if self._pending_warm is not None:
            self._pending_warm = spec
            st.skipped = True
            return st
        self._pending_warm = spec
        async with self._lock:
            spec, self._pending_warm = self._pending_warm, None
            if spec is None:
                st.skipped = True
                return st
            try:
                r = await self.client.post("/chat/completions", json=self._body(spec, 1, False))
                r.raise_for_status()
                t = r.json().get("timings", {})
                st.tokens = int(t.get("prompt_n", 0))
                st.reused = int(t.get("cache_n", 0))
            except Exception as e:  # warm-up is best effort
                log.warning("warm-up failed: %s", e)
        st.t_done = now_ms()
        return st

    async def stream(self, spec: PromptSpec, stats: GenStats) -> AsyncIterator[str]:
        stats.image_tokens = sum(i.tokens for i in spec.images)
        t_wait = now_ms()
        async with self._lock:
            stats.waited_for_warm_ms = now_ms() - t_wait
            stats.t_request = now_ms()
            try:
                async with self.client.stream("POST", "/chat/completions", json=self._body(spec, self.cfg.max_tokens, True)) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        obj = json.loads(data)
                        if obj.get("usage"):
                            u = obj["usage"]
                            stats.prompt_tokens = u.get("prompt_tokens", 0)
                            stats.completion_tokens = u.get("completion_tokens", stats.completion_tokens)
                            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                            if cached is not None:
                                stats.cached_tokens = cached
                        if "timings" in obj:
                            t = obj["timings"]
                            stats.cached_tokens = int(t.get("cache_n", stats.cached_tokens))
                            stats.prefill_ms = float(t.get("prompt_ms", 0.0))
                        for ch in obj.get("choices", []):
                            delta = (ch.get("delta") or {}).get("content")
                            if delta:
                                if stats.t_first_token is None:
                                    stats.t_first_token = now_ms()
                                stats.completion_tokens += 1
                                yield delta
                stats.t_done = now_ms()
            except (asyncio.CancelledError, GeneratorExit):
                # Leaving the ``client.stream`` context closes the connection;
                # llama-server/vLLM abort generation on disconnect.
                stats.cancelled = True
                stats.t_halted = now_ms()
                raise

    async def close(self) -> None:
        await self.client.aclose()
