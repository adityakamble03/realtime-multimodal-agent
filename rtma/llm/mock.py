from __future__ import annotations

import asyncio
from typing import AsyncIterator

from ..util import now_ms
from .base import GenStats, PromptSpec, WarmStats


class MockLLM:
    """Deterministic backend for tests and CI (no GPU, no network).

    Simulates a prefix cache: a warmed prefix makes the next request's TTFT
    ``ttft_warm_ms`` instead of ``ttft_cold_ms``."""

    name = "mock"

    def __init__(self, ttft_cold_ms: float = 120, ttft_warm_ms: float = 30, token_ms: float = 15, reply: str | None = None):
        self.ttft_cold_ms = ttft_cold_ms
        self.ttft_warm_ms = ttft_warm_ms
        self.token_ms = token_ms
        self.reply = reply
        self._warm_key: tuple | None = None
        self.calls: list[PromptSpec] = []

    @staticmethod
    def _key(spec: PromptSpec) -> tuple:
        return (spec.system, tuple(spec.history), tuple(i.key for i in spec.images))

    async def warm(self, spec: PromptSpec) -> WarmStats:
        st = WarmStats(t_start=now_ms())
        await asyncio.sleep(self.ttft_cold_ms / 1000)
        self._warm_key = self._key(spec)
        st.t_done = now_ms()
        return st

    async def stream(self, spec: PromptSpec, stats: GenStats) -> AsyncIterator[str]:
        self.calls.append(spec)
        stats.t_request = now_ms()
        hit = self._warm_key == self._key(spec)
        stats.cached_tokens = 100 if hit else 0
        stats.image_tokens = sum(i.tokens for i in spec.images)
        await asyncio.sleep((self.ttft_warm_ms if hit else self.ttft_cold_ms) / 1000)
        text = self.reply or f"I can see {len(spec.images)} image{'s' if len(spec.images) != 1 else ''}. You said: {spec.user_text}."
        words = text.split(" ")
        try:
            for i, w in enumerate(words):
                if i == 0:
                    stats.t_first_token = now_ms()
                else:
                    await asyncio.sleep(self.token_ms / 1000)
                stats.completion_tokens += 1
                yield (w if i == 0 else " " + w)
            stats.t_done = now_ms()
        except (asyncio.CancelledError, GeneratorExit):
            stats.cancelled = True
            stats.t_halted = now_ms()
            raise

    async def close(self) -> None:
        pass
