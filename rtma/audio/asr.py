"""Streaming speech recognition.

``SherpaASR`` wraps a sherpa-onnx online transducer (default: NeMo FastConformer
streaming, 80 ms chunks, int8). Audio is decoded *while the user speaks*, so at
end-of-turn the transcript is already final: with this model the last word is
emitted within ~32 ms of trailing silence, i.e. ASR adds ~0 ms to TTFAB.

``AsrWorker`` owns one recognizer stream per session and runs it on a private
thread. ``barrier()`` returns the transcript after every frame submitted so far
has been decoded, which is how the dialogue manager gets a consistent final
transcript at PAUSE/END without racing the decoder.

A streaming transducer only emits the last word once it has seen ~250-300 ms
of audio after it (chunk + right context). ``finalize(pad_ms)`` pushes that
much synthetic silence at once when the VAD reports a pause, so the transcript
is final ~50 ms after PAUSE rather than ~300 ms after the user stopped. If
the user resumes, the stream has merely heard a slightly longer pause.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from ..util import SerialExecutor, now_ms

log = logging.getLogger("rtma.asr")


class AsrStream(Protocol):
    def accept(self, frame: np.ndarray) -> None: ...
    def text(self) -> str: ...


class AsrEngine(Protocol):
    def new_stream(self) -> AsrStream: ...


class SherpaASR:
    def __init__(self, model_dir: str | Path, threads: int = 2):
        import sherpa_onnx

        d = Path(model_dir)

        def pick(stem: str) -> str:
            for name in (f"{stem}.int8.onnx", f"{stem}.onnx"):
                if (d / name).exists():
                    return str(d / name)
            matches = sorted(d.glob(f"{stem}*.onnx"))
            if not matches:
                raise FileNotFoundError(f"{stem}*.onnx not found in {d}")
            return str(matches[0])

        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"),
            encoder=pick("encoder"),
            decoder=pick("decoder"),
            joiner=pick("joiner"),
            num_threads=threads,
            sample_rate=16000,
            decoding_method="greedy_search",
        )

    def new_stream(self) -> "SherpaStream":
        return SherpaStream(self.rec)


class SherpaStream:
    def __init__(self, rec):
        self.rec = rec
        self.s = rec.create_stream()

    def accept(self, frame: np.ndarray) -> None:
        self.s.accept_waveform(16000, frame)
        while self.rec.is_ready(self.s):
            self.rec.decode_stream(self.s)

    def text(self) -> str:
        r = self.rec.get_result(self.s)
        return (r if isinstance(r, str) else getattr(r, "text", "")).strip()


class MockASR:
    """Test double: returns a scripted transcript once enough audio arrived."""

    def __init__(self, script: list[str] | None = None, words_per_s: float = 3.0):
        self.script = list(script or [])
        self.words_per_s = words_per_s

    def new_stream(self) -> "MockStream":
        text = self.script.pop(0) if self.script else "hello there"
        return MockStream(text, self.words_per_s)


class MockStream:
    def __init__(self, text: str, words_per_s: float):
        self.words = text.split()
        self.samples = 0
        self.words_per_s = words_per_s

    def accept(self, frame: np.ndarray) -> None:
        self.samples += len(frame)

    def text(self) -> str:
        n = int(self.samples / 16000 * self.words_per_s) + 1
        return " ".join(self.words[:n])


class AsrWorker:
    """Per-session ASR runner: ordered frame submission, partial transcript
    callbacks, and a barrier for final results."""

    def __init__(self, engine: AsrEngine, on_partial: Callable[[str], None] | None = None):
        self.engine = engine
        self.exec = SerialExecutor("asr")
        self.on_partial = on_partial
        self._stream: AsrStream | None = None
        self._last_text = ""
        self._pending: asyncio.Future | None = None
        self._flushed = False  # no audio since the last finalize()
        self.decode_ms_total = 0.0
        self.frames = 0
        self.flush_ms_total = 0.0
        self.flushes = 0
        self.last_flush_ms = 0.0  # compute time of the last finalize() (excl. queue wait)

    def start_utterance(self, preroll: list[np.ndarray]) -> None:
        def _start():
            self._stream = self.engine.new_stream()
            self._last_text = ""
            self._flushed = False
            for f in preroll:
                self._stream.accept(f)

        self._pending = self.exec.submit(_start)

    def feed(self, frame: np.ndarray) -> None:
        if self._stream is None and self._pending is None:
            return
        loop = asyncio.get_running_loop()

        def _feed():
            if self._stream is None:
                return None
            t = now_ms()
            self._stream.accept(frame)
            self.decode_ms_total += now_ms() - t
            self.frames += 1
            self._flushed = False
            txt = self._stream.text()
            if txt != self._last_text:
                self._last_text = txt
                return txt
            return None

        fut = self.exec.submit(_feed)
        if self.on_partial:
            fut.add_done_callback(lambda f: self._deliver(loop, f))

    def _deliver(self, loop: asyncio.AbstractEventLoop, fut) -> None:
        try:
            txt = fut.result()
        except Exception:  # pragma: no cover - surfaced in logs
            log.exception("ASR decode failed")
            return
        if txt is not None and self.on_partial:
            loop.call_soon_threadsafe(self.on_partial, txt)

    async def barrier(self) -> str:
        """Transcript after all audio submitted so far has been decoded."""
        return await self.exec.run(lambda: self._stream.text() if self._stream else "")

    async def finalize(self, pad_ms: int, frame: int = 512) -> str:
        """Flush the recogniser with ``pad_ms`` of silence (once per pause) and
        return the transcript."""

        def _flush() -> str:
            if self._stream is None:
                return ""
            self.last_flush_ms = 0.0
            if not self._flushed and pad_ms > 0:
                t = now_ms()
                z = np.zeros(int(16 * pad_ms), dtype=np.float32)
                for i in range(0, len(z), frame):
                    self._stream.accept(z[i : i + frame])
                self._flushed = True
                self.last_flush_ms = now_ms() - t
                self.flush_ms_total += self.last_flush_ms
                self.flushes += 1
            return self._stream.text()

        return await self.exec.run(_flush)

    def end_utterance(self) -> None:
        def _end():
            self._stream = None

        self.exec.submit(_end)

    def close(self) -> None:
        self.exec.shutdown()
