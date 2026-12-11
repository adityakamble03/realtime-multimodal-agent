from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rtma.audio.asr import MockASR  # noqa: E402
from rtma.audio.tts import MockTTS  # noqa: E402
from rtma.config import Settings  # noqa: E402
from rtma.engines import Engines  # noqa: E402
from rtma.llm.mock import MockLLM  # noqa: E402
from rtma.util import SerialExecutor  # noqa: E402


class AmplitudeVAD:
    """Deterministic VAD for tests: loud frames are speech."""

    def stream(self):
        return self

    def reset(self):
        pass

    def __call__(self, frame: np.ndarray) -> float:
        return 0.95 if float(np.sqrt(np.mean(frame**2))) > 0.02 else 0.02


def make_engines(script=None, reply=None, token_ms=10.0) -> Engines:
    return Engines(
        vad=AmplitudeVAD(),
        asr=MockASR(script or ["what do you see"], words_per_s=50),
        tts=MockTTS(sample_rate=16000),
        tts_exec=SerialExecutor("tts-test"),
        llm=MockLLM(ttft_cold_ms=40, ttft_warm_ms=10, token_ms=token_ms, reply=reply),
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = Settings()
    s.server.runs_dir = str(tmp_path / "runs")
    return s


def scene_jpeg(color=(200, 30, 30), shape="circle", noise=0.0, shift=(0, 0), size=(320, 240), seed=0) -> bytes:
    im = Image.new("RGB", size, (235, 235, 235))
    d = ImageDraw.Draw(im)
    x, y = 110 + shift[0], 70 + shift[1]
    if shape == "circle":
        d.ellipse([x, y, x + 100, y + 100], fill=color)
    else:
        d.rectangle([x, y, x + 100, y + 100], fill=color)
    arr = np.asarray(im, dtype=np.float32)
    if noise:
        arr = arr + np.random.default_rng(seed).normal(0, noise, arr.shape)
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=85)
    return buf.getvalue()


def speech_like(ms: int, sr: int = 16000, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(sr * ms / 1000)) / sr
    return (np.sin(2 * np.pi * 180 * t) * amp * 32767).astype(np.int16)


def silence(ms: int, sr: int = 16000) -> np.ndarray:
    return np.zeros(int(sr * ms / 1000), dtype=np.int16)
