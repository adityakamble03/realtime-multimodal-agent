"""Per-turn latency profiling.

All absolute times are ``rtma.util.now_ms()`` (server monotonic clock). The
reference point for user-perceived latency is ``t_user_stop``: the wall time
at which the server received the last audio frame that contained speech
(the frame ending at the VAD offset boundary). On localhost this equals the
moment the user stopped talking to within a few ms; the benchmark client
additionally measures TTFAB on its own clock from the exact last speech sample.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .util import summarize

log = logging.getLogger("rtma.metrics")


@dataclass
class TurnMetrics:
    turn: int
    session: str = ""
    text: str = ""
    response: str = ""
    speculative: bool = False  # reply started at PAUSE, released at END
    spec_discarded: int = 0  # speculative replies thrown away (user resumed)
    warm_used: bool = False
    warm_ms: float | None = None
    warm_note: str = ""  # why the warmed images were (not) reused
    images: int = 0
    image_tokens: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    interrupted: bool = False

    t_speech_start: float | None = None
    t_user_stop: float | None = None
    t_pause: float | None = None
    t_asr_flushed: float | None = None  # transcript final after the PAUSE flush
    asr_flush_compute_ms: float | None = None  # of which decoding the padding (rest: queue)
    t_endpoint: float | None = None
    t_asr_final: float | None = None
    t_llm_request: float | None = None
    t_first_token: float | None = None
    t_first_chunk_text: float | None = None
    t_tts_first_start: float | None = None
    t_tts_first_done: float | None = None
    t_gate_open: float | None = None
    t_first_audio_sent: float | None = None
    t_last_audio_sent: float | None = None
    first_chunk_text: str = ""
    audio_ms: float = 0.0
    tts_ms_total: float = 0.0
    asr_rtf: float | None = None

    def rel(self, t: float | None) -> float | None:
        if t is None or self.t_user_stop is None:
            return None
        return round(t - self.t_user_stop, 1)

    @property
    def ttfab_ms(self) -> float | None:
        """Time-to-first-audio-byte from the end-of-turn decision (VAD END)."""
        if self.t_first_audio_sent is None or self.t_endpoint is None:
            return None
        return round(self.t_first_audio_sent - self.t_endpoint, 1)

    @property
    def ttfab_user_ms(self) -> float | None:
        """TTFAB from the moment the user actually stopped speaking (includes
        the endpointing silence)."""
        return self.rel(self.t_first_audio_sent)

    def timeline(self) -> dict[str, float | None]:
        return {
            "pause_detected": self.rel(self.t_pause),
            "asr_flushed": self.rel(self.t_asr_flushed),
            "endpoint_confirmed": self.rel(self.t_endpoint),
            "asr_final": self.rel(self.t_asr_final),
            "llm_request": self.rel(self.t_llm_request),
            "llm_first_token": self.rel(self.t_first_token),
            "first_chunk_text": self.rel(self.t_first_chunk_text),
            "tts_first_start": self.rel(self.t_tts_first_start),
            "tts_first_done": self.rel(self.t_tts_first_done),
            "gate_open": self.rel(self.t_gate_open),
            "first_audio_sent": self.rel(self.t_first_audio_sent),
        }

    def breakdown(self) -> dict[str, float | None]:
        def d(a, b):
            return None if a is None or b is None else round(b - a, 1)

        return {
            "asr_flush_ms": d(self.t_pause, self.t_asr_flushed),
            "llm_ttft_ms": d(self.t_llm_request, self.t_first_token),
            "first_chunk_gen_ms": d(self.t_first_token, self.t_first_chunk_text),
            "tts_first_ms": d(self.t_tts_first_start, self.t_tts_first_done),
            "pipeline_ms": d(self.t_llm_request, self.t_tts_first_done),
        }

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ttfab_ms"] = self.ttfab_ms
        d["ttfab_user_ms"] = self.ttfab_user_ms
        d["timeline"] = self.timeline()
        d["breakdown"] = self.breakdown()
        return d


@dataclass
class BargeInMetrics:
    turn: int
    session: str = ""
    t_onset_audio: float = 0.0
    t_detect_audio: float = 0.0
    t_detect: float = 0.0
    t_interrupt_sent: float = 0.0
    t_cancelled: float = 0.0
    t_gen_halted: float | None = None
    audio_sent_ms: float = 0.0
    heard_text: str = ""
    client_flush_ms: float | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["detect_latency_ms"] = round(self.t_detect_audio - self.t_onset_audio, 1)
        d["interrupt_sent_ms"] = round(self.t_interrupt_sent - self.t_detect, 2)
        d["cancel_ms"] = round(self.t_cancelled - self.t_detect, 2)
        d["gen_halt_ms"] = None if self.t_gen_halted is None else round(self.t_gen_halted - self.t_detect, 2)
        return d


@dataclass
class MetricsStore:
    """Collects metrics for a session and appends them to runs/<session>.jsonl."""

    session: str
    out_dir: Path | None = None
    turns: list[dict] = field(default_factory=list)
    barge_ins: list[dict] = field(default_factory=list)

    def _write(self, kind: str, rec: dict) -> None:
        if self.out_dir is None:
            return
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(self.out_dir / f"{self.session}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"kind": kind, **rec}) + "\n")
        except OSError as e:  # metrics must never break the session
            log.warning("could not write metrics: %s", e)

    def add_turn(self, m: TurnMetrics) -> dict:
        rec = m.to_dict()
        self.turns.append(rec)
        self._write("turn", rec)
        return rec

    def add_barge_in(self, m: BargeInMetrics) -> dict:
        rec = m.to_dict()
        self.barge_ins.append(rec)
        self._write("barge_in", rec)
        return rec

    def summary(self) -> dict:
        return {
            "turns": len(self.turns),
            "ttfab_ms": summarize([t["ttfab_ms"] for t in self.turns if t["ttfab_ms"] is not None]),
            "ttfab_user_ms": summarize([t["ttfab_user_ms"] for t in self.turns if t["ttfab_user_ms"] is not None]),
            "llm_ttft_ms": summarize([t["breakdown"]["llm_ttft_ms"] for t in self.turns if t["breakdown"]["llm_ttft_ms"] is not None]),
            "barge_ins": len(self.barge_ins),
            "barge_in_cancel_ms": summarize([b["cancel_ms"] for b in self.barge_ins]),
            "barge_in_detect_ms": summarize([b["detect_latency_ms"] for b in self.barge_ins]),
        }
