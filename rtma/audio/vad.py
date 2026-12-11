"""Voice activity detection and turn endpointing.

Two layers:

* **Frame classifiers** turn each 32 ms frame of 16 kHz audio into a speech
  probability: ``SileroVAD`` (Silero v5 ONNX, default) and ``EnergyVAD`` (an
  adaptive-noise-floor energy detector used as a baseline in ``bench/run_vad.py``).
* **``VadStateMachine``** turns the probability stream into turn-taking events
  with hysteresis and two silence horizons:

  ``START``  speech onset confirmed (``min_speech_frames`` consecutive frames
             above ``threshold_on``; stricter ``barge_in_*`` while the agent talks)
  ``PAUSE``  ``pause_ms`` of silence inside a turn -> start a *speculative* reply
  ``RESUME`` speech again after a PAUSE -> discard the speculative reply
  ``END``    ``endpoint_ms`` of silence -> end of turn confirmed, release audio

Every event carries the audio-timeline time of the boundary it marks (onset or
offset, i.e. the first speech / first silent frame) and the time at which it
was detected, so detection latency can be measured exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import VadCfg


class SileroVAD:
    """Shared, thread-safe Silero v5 ONNX model. Create one ``stream()`` per
    audio source; the stream holds the recurrent state and 64-sample context."""

    CONTEXT = 64

    def __init__(self, model_path: str | Path):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self._sr = np.array(16000, dtype=np.int64)

    def stream(self) -> "SileroStream":
        return SileroStream(self)


class SileroStream:
    def __init__(self, model: SileroVAD):
        self.m = model
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, SileroVAD.CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """``frame``: 512 float32 samples in [-1, 1]. Returns P(speech)."""
        x = np.concatenate([self._ctx, frame.reshape(1, -1).astype(np.float32, copy=False)], axis=1)
        out, self._state = self.m.session.run(None, {"input": x, "state": self._state, "sr": self.m._sr})
        self._ctx = x[:, -SileroVAD.CONTEXT :]
        return float(out[0, 0])


class EnergyVAD:
    """Baseline: frame energy against an adaptive noise floor, mapped through a
    logistic so it plugs into the same state machine as Silero."""

    def __init__(self, margin_db: float = 9.0, slope_db: float = 2.5):
        self.margin_db = margin_db
        self.slope_db = slope_db
        self.floor_db = -60.0
        self._n = 0

    def stream(self) -> "EnergyVAD":
        return EnergyVAD(self.margin_db, self.slope_db)

    def reset(self) -> None:
        self.floor_db, self._n = -60.0, 0

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)) + 1e-12))
        db = 20.0 * math.log10(rms + 1e-9)
        self._n += 1
        # Fast attack downwards, slow release upwards: tracks the noise floor.
        if self._n < 10:
            self.floor_db = db if self._n == 1 else min(self.floor_db, db)
        elif db < self.floor_db:
            self.floor_db = 0.7 * self.floor_db + 0.3 * db
        else:
            self.floor_db = 0.998 * self.floor_db + 0.002 * db
        z = (db - (self.floor_db + self.margin_db)) / self.slope_db
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


@dataclass(slots=True)
class VadEvent:
    type: str  # START | PAUSE | RESUME | END
    t_boundary_ms: float  # audio time of the onset/offset this event marks
    t_detect_ms: float  # audio time (end of frame) at which it was detected
    speech_ms: float = 0.0  # END only: voiced duration of the utterance
    noise: bool = False  # END only: utterance too short to be speech
    barge_in: bool = False  # START only: detected while the agent was speaking


class VadStateMachine:
    SILENCE, SPEECH, PAUSED = "silence", "speech", "paused"

    def __init__(self, cfg: VadCfg):
        self.cfg = cfg
        self.frame_ms = cfg.frame_samples * 1000.0 / cfg.sample_rate
        self.agent_speaking = False
        # Set by the dialogue manager to extend the end-of-turn silence for
        # the current pause (hesitation-aware endpointing).
        self.endpoint_extra_ms = 0.0
        self.reset()

    def reset(self) -> None:
        self.state = self.SILENCE
        self._run = 0  # consecutive frames supporting a pending transition
        self._onset_t = 0.0
        self._silence_start_t = 0.0
        self._silence_frames = 0
        self._voiced_frames = 0
        self.utt_start_t: float | None = None
        self.last_prob = 0.0

    @property
    def in_turn(self) -> bool:
        return self.state != self.SILENCE

    def update(self, prob: float, t_frame_ms: float) -> list[VadEvent]:
        """Feed one frame's probability. ``t_frame_ms`` is the audio-timeline
        start time of the frame. Returns zero or more events."""
        c = self.cfg
        self.last_prob = prob
        t_end = t_frame_ms + self.frame_ms
        ev: list[VadEvent] = []

        if self.state == self.SILENCE:
            thr = c.barge_in_threshold if self.agent_speaking else c.threshold_on
            need = c.barge_in_min_frames if self.agent_speaking else c.min_speech_frames
            if prob >= thr:
                if self._run == 0:
                    self._onset_t = t_frame_ms
                self._run += 1
                if self._run >= need:
                    self.state = self.SPEECH
                    self.utt_start_t = self._onset_t
                    self._voiced_frames = self._run
                    self._silence_frames = 0
                    self._run = 0
                    ev.append(VadEvent("START", self._onset_t, t_end, barge_in=self.agent_speaking))
            else:
                self._run = 0
            return ev

        # Inside a user turn (SPEECH or PAUSED): hysteresis on threshold_off.
        if prob >= c.threshold_off:
            if self.state == self.PAUSED:
                # Resuming needs the stronger onset rule, to ignore breaths/noise.
                if prob >= c.threshold_on:
                    self._run += 1
                    if self._run >= c.min_speech_frames:
                        self.state = self.SPEECH
                        self._voiced_frames += self._run
                        self._silence_frames = 0
                        self._run = 0
                        ev.append(VadEvent("RESUME", t_frame_ms, t_end))
                        return ev
                else:
                    self._run = 0
                # Unconfirmed blip: keep counting it as silence.
                return self._count_silence(t_frame_ms, t_end, ev)
            self._voiced_frames += 1
            self._silence_frames = 0
            return ev

        self._run = 0
        return self._count_silence(t_frame_ms, t_end, ev)

    def _count_silence(self, t_frame_ms: float, t_end: float, ev: list[VadEvent]) -> list[VadEvent]:
        c = self.cfg
        if self._silence_frames == 0:
            self._silence_start_t = t_frame_ms
        self._silence_frames += 1
        silence_ms = self._silence_frames * self.frame_ms
        if self.state == self.SPEECH and silence_ms >= c.pause_ms and c.pause_ms < c.endpoint_ms:
            self.state = self.PAUSED
            ev.append(VadEvent("PAUSE", self._silence_start_t, t_end))
        # A pending resume (a voiced frame waiting for confirmation) defers END
        # by a frame: speech that restarts exactly at the endpoint must resume
        # this turn, not split it into two turns.
        if silence_ms >= c.endpoint_ms + self.endpoint_extra_ms and self._run == 0:
            speech_ms = self._voiced_frames * self.frame_ms
            ev.append(
                VadEvent(
                    "END",
                    self._silence_start_t,
                    t_end,
                    speech_ms=speech_ms,
                    noise=speech_ms < c.min_utterance_ms,
                )
            )
            self.state = self.SILENCE
            self._silence_frames = 0
            self._voiced_frames = 0
            self.utt_start_t = None
            self.endpoint_extra_ms = 0.0
        return ev


class Framer:
    """Re-chunks arbitrary-length PCM16 input into fixed float32 frames and
    tracks the audio timeline (sample-accurate, independent of network jitter)."""

    def __init__(self, frame_samples: int, sample_rate: int):
        self.n = frame_samples
        self.sr = sample_rate
        self._buf = np.zeros(0, dtype=np.float32)
        self.samples_out = 0  # samples emitted so far = audio clock

    @property
    def t_ms(self) -> float:
        return self.samples_out * 1000.0 / self.sr

    def push(self, pcm16: np.ndarray) -> list[tuple[float, np.ndarray]]:
        x = pcm16.astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf, x]) if self._buf.size else x
        frames = []
        while self._buf.size >= self.n:
            frames.append((self.t_ms, self._buf[: self.n]))
            self._buf = self._buf[self.n :]
            self.samples_out += self.n
        return frames

    def pad_gap(self, n_samples: int) -> list[tuple[float, np.ndarray]]:
        """Conceal lost packets with silence so the timeline stays aligned."""
        return self.push(np.zeros(n_samples, dtype=np.int16))
