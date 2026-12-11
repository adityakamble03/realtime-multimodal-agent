from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol

from PIL import Image


@dataclass
class PromptImage:
    key: str  # content identity (digest@WxH): equal keys => identical pixels
    image: Image.Image
    tokens: int

    def jpeg_b64(self, quality: int = 85) -> str:
        buf = io.BytesIO()
        self.image.save(buf, "JPEG", quality=quality)
        return base64.b64encode(buf.getvalue()).decode()


@dataclass
class PromptSpec:
    """Model-agnostic prompt. ``user_text=None`` denotes a *warm-up prefix*:
    everything the final prompt will contain up to (and including) the images
    of the current turn, but not the transcript, which is not known yet."""

    system: str
    history: list[tuple[str, str]]  # (role, text), oldest first
    images: list[PromptImage]
    user_text: str | None

    @property
    def is_prefix(self) -> bool:
        return self.user_text is None

    def prefix(self) -> "PromptSpec":
        return PromptSpec(self.system, self.history, self.images, None)

    def openai_messages(self) -> list[dict]:
        msgs: list[dict] = [{"role": "system", "content": self.system}]
        msgs += [{"role": r, "content": t} for r, t in self.history]
        content: list[dict] = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{im.jpeg_b64()}"}} for im in self.images
        ]
        if self.user_text is not None:
            content.append({"type": "text", "text": self.user_text})
        msgs.append({"role": "user", "content": content if self.images else (self.user_text or "")})
        return msgs


@dataclass
class GenStats:
    """Filled in by the backend while streaming (all times: rtma.util.now_ms)."""

    t_request: float = 0.0
    t_first_token: float | None = None
    t_done: float | None = None
    t_halted: float | None = None  # generation actually stopped after a cancel
    prompt_tokens: int = 0
    cached_tokens: int = 0  # prefix tokens reused from the KV cache
    image_tokens: int = 0
    completion_tokens: int = 0
    prefill_ms: float = 0.0
    waited_for_warm_ms: float = 0.0
    cancelled: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def ttft_ms(self) -> float | None:
        return None if self.t_first_token is None else self.t_first_token - self.t_request

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "extra"}
        d["ttft_ms"] = self.ttft_ms
        d.update(self.extra)
        return d


@dataclass
class WarmStats:
    t_start: float = 0.0
    t_done: float = 0.0
    tokens: int = 0
    reused: int = 0
    skipped: bool = False


class VisionLLM(Protocol):
    name: str

    async def warm(self, spec: PromptSpec) -> WarmStats | None:
        """Prefill the KV cache with ``spec`` (a prefix). May be a no-op."""

    def stream(self, spec: PromptSpec, stats: GenStats) -> AsyncIterator[str]:
        """Yield text deltas. Cancelling the consuming task stops generation."""

    async def close(self) -> None: ...
