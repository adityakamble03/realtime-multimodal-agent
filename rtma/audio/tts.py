"""Text-to-speech engines. All return mono int16 PCM at ``sample_rate``.

Measured on a Ryzen 7 7840HS (CPU only), warm, short clause (~1.1 s of audio):
Piper ``en_US-lessac-medium`` ~66 ms, Kokoro-82M int8 ~1100 ms. Piper is
the default because the first audio chunk sits directly on the TTFAB path.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger("rtma.tts")


class TtsEngine(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> np.ndarray: ...


class PiperTTS:
    def __init__(self, model_path: str | Path, speed: float = 1.0):
        from piper_tts import PiperVoice, SynthesisConfig

        self.voice = PiperVoice.load(str(model_path))
        self.sample_rate = int(self.voice.config.sample_rate)
        # length_scale < 1 speaks faster.
        self.syn = SynthesisConfig(length_scale=1.0 / max(0.5, speed))

    def synthesize(self, text: str) -> np.ndarray:
        parts = [c.audio_int16_array for c in self.voice.synthesize(text, syn_config=self.syn)]
        return np.concatenate(parts) if parts else np.zeros(0, np.int16)


class KokoroTTS:
    def __init__(self, model_path: str | Path, voices_path: str | Path, voice: str = "af_heart", speed: float = 1.0):
        from kokoro_onnx import Kokoro

        self.k = Kokoro(str(model_path), str(voices_path))
        self.voice = voice
        self.speed = speed
        self.sample_rate = 24000

    def synthesize(self, text: str) -> np.ndarray:
        audio, sr = self.k.create(text, voice=self.voice, speed=self.speed)
        self.sample_rate = sr
        return np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)


class MockTTS:
    """Deterministic tone generator: 60 ms per word, fixed compute delay."""

    def __init__(self, sample_rate: int = 22050, delay_s: float = 0.0):
        self.sample_rate = sample_rate
        self.delay_s = delay_s

    def synthesize(self, text: str) -> np.ndarray:
        import time

        if self.delay_s:
            time.sleep(self.delay_s)
        n = int(self.sample_rate * 0.06 * max(1, len(text.split())))
        t = np.arange(n) / self.sample_rate
        return (np.sin(2 * np.pi * 220 * t) * 3000).astype(np.int16)


_MD = re.compile(r"[*_`#>\[\]]|\(https?://[^)]*\)")
_EMOJI = re.compile("[\U0001f300-\U0001faff☀-➿]")


def clean_for_speech(text: str) -> str:
    text = _MD.sub("", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class SpeechChunker:
    """Groups streamed LLM tokens into TTS-sized text chunks.

    The *first* chunk is cut as early as prosody allows (a clause boundary
    after ``first_min`` words, or a forced cut at ``first_max`` words), because
    its synthesis time is on the TTFAB critical path. Later chunks follow
    sentence boundaries, which sound more natural, and are synthesized while
    earlier audio is already playing.
    """

    _CLAUSE = re.compile(r"[,;:—]\s*$|\s[-–]\s*$")
    _SENTENCE = re.compile(r"[.!?]['\")\]]?\s*$")

    def __init__(self, first_min: int = 3, first_max: int = 7, max_words: int = 24):
        self.first_min, self.first_max, self.max_words = first_min, first_max, max_words
        self.buf = ""
        self.emitted = 0

    def push(self, delta: str) -> list[str]:
        out: list[str] = []
        for ch in delta:
            self.buf += ch
            if ch.isspace() or ch in ".,!?;:":
                cut = self._should_cut(ch)
                if cut:
                    out.append(cut)
        return out

    def _should_cut(self, trigger: str) -> str | None:
        text = self.buf
        words = len(text.split())
        if words == 0:
            return None
        stripped = text.rstrip()
        sentence_end = bool(self._SENTENCE.search(stripped)) and not _is_abbrev(stripped)
        # "3." may be the start of "3.5": wait for the following whitespace.
        if sentence_end and trigger == "." and len(stripped) > 1 and stripped[-2].isdigit():
            sentence_end = False
        clause_end = bool(self._CLAUSE.search(stripped))
        if self.emitted == 0:
            ok = (sentence_end and words >= 1) or (clause_end and words >= self.first_min) or (
                words >= self.first_max and text.endswith(" ")
            )
        else:
            ok = (sentence_end and words >= 2) or (words >= self.max_words and (clause_end or text.endswith(" ")))
        if not ok:
            return None
        carry = ""
        if not (sentence_end or clause_end):
            # Forced cut: never leave a dangling "the"/"and"/"is" at the end of
            # a chunk (it sounds clipped); carry it into the next chunk.
            ws = text.split()
            min_keep = self.first_min if self.emitted == 0 else 2
            while len(ws) > min_keep and ws[-1].lower().strip("'\"") in _FUNCTION_WORDS:
                carry = ws.pop() + " " + carry
            text = " ".join(ws)
        chunk = clean_for_speech(text)
        self.buf = carry
        if not chunk or not re.search(r"\w", chunk):
            return None
        self.emitted += 1
        return chunk

    def flush(self) -> str | None:
        chunk = clean_for_speech(self.buf)
        self.buf = ""
        if chunk and re.search(r"\w", chunk):
            self.emitted += 1
            return chunk
        return None


_FUNCTION_WORDS = frozenset(
    "a an the and or but so of to in on at by for with from as is are was were be been it its "
    "this that these those my your his her our their i you he she we they there".split()
)

_ABBREV = re.compile(r"\b(mr|mrs|ms|dr|st|vs|etc|e\.g|i\.e|no)\.$", re.I)


def _is_abbrev(text: str) -> bool:
    return bool(_ABBREV.search(text))
