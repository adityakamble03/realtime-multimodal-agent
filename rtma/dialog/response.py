"""One assistant reply: VLM token stream -> speech chunker -> TTS -> client.

Two concurrent tasks joined by a queue, so the GPU (token generation) and the
CPU (speech synthesis) work in parallel and the first audio chunk leaves as
soon as the first clause is synthesized:

    [llm task]  tokens --SpeechChunker--> text chunks --queue-->
    [tts task]  synthesize(chunk) --gate--> AUDIO_OUT frames

The *gate* implements speculative endpointing: a reply started at a short
pause is fully computed but its audio is held until the end of turn is
confirmed. If the user resumes speaking, the reply is cancelled before anyone
hears it.

``cancel()`` (barge-in) cancels both tasks; the LLM backend aborts generation
on cancellation (closes the HTTP stream or signals the decode loop).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable

import numpy as np

from ..audio.tts import SpeechChunker, TtsEngine
from ..config import TtsCfg
from ..llm.base import GenStats, PromptSpec, VisionLLM
from ..metrics import TurnMetrics
from ..util import Gate, SerialExecutor, now_ms

log = logging.getLogger("rtma.response")

SendAudio = Callable[[int, int, int, bytes, bool, str], Awaitable[None]]


@dataclass
class SpokenChunk:
    text: str
    start_ms: float  # offset of this chunk in the turn's audio
    dur_ms: float


class ResponsePipeline:
    def __init__(
        self,
        turn_id: int,
        spec: PromptSpec,
        llm: VisionLLM,
        tts: TtsEngine,
        tts_exec: SerialExecutor,
        tts_cfg: TtsCfg,
        send_audio: SendAudio,
        metrics: TurnMetrics,
        gate: Gate,
    ):
        self.turn_id = turn_id
        self.spec = spec
        self.llm = llm
        self.tts = tts
        self.tts_exec = tts_exec
        self.tts_cfg = tts_cfg
        self.send_audio = send_audio
        self.m = metrics
        self.gate = gate
        self.gen = GenStats()
        self.text = ""
        self.spoken: list[SpokenChunk] = []
        self.audio_sent_ms = 0.0
        self.done = asyncio.Event()
        self.cancelled = False
        self.reported = False  # turn metrics already published
        self._q: asyncio.Queue[str | None] = asyncio.Queue()
        self._tasks: list[asyncio.Task] = []

    # ------------------------------------------------------------------ run
    def start(self) -> None:
        self._tasks = [
            asyncio.create_task(self._llm_task(), name=f"llm-{self.turn_id}"),
            asyncio.create_task(self._tts_task(), name=f"tts-{self.turn_id}"),
        ]
        asyncio.create_task(self._join())

    async def _join(self) -> None:
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self.done.set()

    async def _llm_task(self) -> None:
        chunker = SpeechChunker(self.tts_cfg.first_chunk_min_words, self.tts_cfg.first_chunk_max_words, self.tts_cfg.chunk_max_words)
        self.m.t_llm_request = now_ms()
        try:
            async for delta in self.llm.stream(self.spec, self.gen):
                if self.m.t_first_token is None:
                    self.m.t_first_token = now_ms()
                self.text += delta
                for chunk in chunker.push(delta):
                    self._put(chunk)
            tail = chunker.flush()
            if tail:
                self._put(tail)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("turn %d: LLM stream failed", self.turn_id)
            if not self.spoken and self._q.empty():
                self._put("Sorry, I had trouble answering that.")
        finally:
            self.m.prompt_tokens = self.gen.prompt_tokens
            self.m.cached_tokens = self.gen.cached_tokens
            self.m.completion_tokens = self.gen.completion_tokens
            self.m.response = self.text
            self._q.put_nowait(None)

    def _put(self, chunk: str) -> None:
        if self.m.t_first_chunk_text is None:
            self.m.t_first_chunk_text = now_ms()
            self.m.first_chunk_text = chunk
        self._q.put_nowait(chunk)

    async def _tts_task(self) -> None:
        seq = 0
        while True:
            chunk = await self._q.get()
            if chunk is None:
                break
            t0 = now_ms()
            pcm: np.ndarray = await self.tts_exec.run(self.tts.synthesize, chunk)
            t1 = now_ms()
            self.m.tts_ms_total += t1 - t0
            if seq == 0:
                self.m.t_tts_first_start, self.m.t_tts_first_done = t0, t1
            if not self.gate.is_open:
                if not await self.gate.wait():
                    return  # speculation discarded
            if pcm.size == 0:
                continue
            dur = pcm.size * 1000.0 / self.tts.sample_rate
            self.spoken.append(SpokenChunk(chunk, self.audio_sent_ms, dur))
            await self.send_audio(self.turn_id, seq, self.tts.sample_rate, pcm.tobytes(), seq == 0, chunk)
            if seq == 0:
                self.m.t_first_audio_sent = now_ms()
            self.m.t_last_audio_sent = now_ms()
            self.audio_sent_ms += dur
            self.m.audio_ms = self.audio_sent_ms
            seq += 1

    # --------------------------------------------------------------- cancel
    async def cancel(self) -> float:
        """Stop generation and synthesis. Returns elapsed ms."""
        t0 = now_ms()
        self.cancelled = True
        self.gate.discard()
        for t in self._tasks:
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        return now_ms() - t0

    def heard_text(self, played_ms: float) -> str:
        """Text the user actually heard, given client playback progress."""
        words: list[str] = []
        for c in self.spoken:
            if played_ms >= c.start_ms + c.dur_ms:
                words += c.text.split()
            elif played_ms > c.start_ms:
                ws = c.text.split()
                frac = (played_ms - c.start_ms) / max(1.0, c.dur_ms)
                words += ws[: int(len(ws) * frac)]
                break
            else:
                break
        return " ".join(words)
