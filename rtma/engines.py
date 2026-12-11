"""Process-wide model engines, loaded once at startup and shared by sessions."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from .audio.asr import MockASR, SherpaASR
from .audio.tts import KokoroTTS, MockTTS, PiperTTS
from .audio.vad import EnergyVAD, SileroVAD
from .config import Settings
from .util import SerialExecutor

log = logging.getLogger("rtma.engines")


@dataclass
class Engines:
    vad: object
    asr: object
    tts: object
    tts_exec: SerialExecutor
    llm: object

    async def close(self) -> None:
        self.tts_exec.shutdown()
        await self.llm.close()


def _timed(label: str, fn):
    t = time.perf_counter()
    obj = fn()
    log.info("loaded %-4s in %.2fs", label, time.perf_counter() - t)
    return obj


def build_llm(s: Settings):
    b = s.llm.backend
    if b == "mock":
        from .llm.mock import MockLLM

        return MockLLM()
    if b == "openai":
        from .llm.openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(s.llm)
    if b == "hf":
        from .llm.hf_local import HFVisionLLM

        return HFVisionLLM(s.path(s.llm.hf_model), s.llm)
    raise ValueError(f"unknown LLM backend {b!r}")


def load_engines(s: Settings) -> Engines:
    vad_path = s.path(s.vad.model)
    vad = _timed("vad", lambda: SileroVAD(vad_path)) if vad_path.exists() else EnergyVAD()
    if isinstance(vad, EnergyVAD):
        log.warning("Silero model not found at %s: falling back to energy VAD", vad_path)

    if s.asr.backend == "mock":
        asr = MockASR()
    else:
        asr = _timed("asr", lambda: SherpaASR(s.path(s.asr.model_dir), s.asr.threads))

    if s.tts.backend == "mock":
        tts = MockTTS()
    elif s.tts.backend == "kokoro":
        tts = _timed("tts", lambda: KokoroTTS(s.path(s.tts.kokoro_model), s.path(s.tts.kokoro_voices), s.tts.kokoro_voice, s.tts.speed))
    else:
        tts = _timed("tts", lambda: PiperTTS(s.path(s.tts.piper_model), s.tts.speed))
    # Warm the TTS graph so the first real reply does not pay for allocation.
    for _ in range(2):
        tts.synthesize("Warming up the voice.")

    llm = _timed("llm", lambda: build_llm(s))
    return Engines(vad=vad, asr=asr, tts=tts, tts_exec=SerialExecutor("tts"), llm=llm)
