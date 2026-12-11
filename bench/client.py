"""Headless real-time client used by the benchmarks.

It behaves like the browser: 20 ms PCM16 packets at real-time pace (always
streaming, silence included), JPEG camera frames at the server-requested
rate, a simulated handheld camera (jitter, sensor noise, motion-blurred scene
transitions), and it reports playback progress back to the server.

Timing is measured on the client's own clock. The *true* end of an utterance
is the scheduled real-time instant of its last voiced sample on the audio
timeline, i.e. exactly when a real user would have stopped talking.
"""

from __future__ import annotations

import asyncio
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

from rtma import protocol as P

from .synth import camera_frame, transition

SR = 16000
FRAME = 320  # 20 ms


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def load_wav(path: Path) -> np.ndarray:
    pcm, sr = sf.read(str(path), dtype="int16")
    assert sr == SR, f"{path} must be 16 kHz"
    return pcm


def speech_bounds(pcm: np.ndarray, rel_db: float = -35.0) -> tuple[int, int]:
    """First/last sample of the voiced region (10 ms windows above peak-35 dB)."""
    x = pcm.astype(np.float32)
    win = 160
    n = len(x) // win
    rms = np.sqrt(np.mean(x[: n * win].reshape(n, win) ** 2, axis=1) + 1e-9)
    thr = rms.max() * 10 ** (rel_db / 20)
    voiced = np.nonzero(rms > thr)[0]
    return int(voiced[0] * win), int((voiced[-1] + 1) * win)


@dataclass
class Turn:
    turn: int | None = None
    t_speech_start: float | None = None  # client clock, true onset
    t_speech_end: float | None = None  # client clock, true end of utterance
    t_first_audio: float | None = None
    text_final: str | None = None
    agent_text: str = ""
    metrics: dict | None = None
    audio_ms: float = 0.0


@dataclass
class Camera:
    scene: Image.Image | None = None
    prev: Image.Image | None = None
    t_switch: float = 0.0
    transition_ms: float = 350.0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))

    def set(self, scene: Image.Image) -> None:
        self.prev, self.scene, self.t_switch = self.scene, scene, now_ms()

    def frame(self) -> bytes | None:
        if self.scene is None:
            return None
        t = now_ms()
        a = (t - self.t_switch) / self.transition_ms
        img = self.scene if self.prev is None or a >= 1 else transition(self.prev, self.scene, max(0.0, a))
        im = camera_frame(img, t / 1000.0, self.rng)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=75)
        return buf.getvalue()


class BenchClient:
    def __init__(self, url: str, overrides: dict | None = None, session_id: str | None = None):
        self.url = url
        self.overrides = overrides or {}
        self.session_id = session_id
        self.ws = None
        self.cam = Camera()
        self.fps = 6.0
        self._q = np.zeros(0, np.int16)  # audio not yet sent (silence is implicit)
        self._marks: list[tuple[int, str]] = []  # (sample index into _q, mark name)
        self.samples_sent = 0
        self.t0 = 0.0
        self.events: list[tuple[float, dict]] = []
        self.turns: dict[int, Turn] = {}
        self.pending: Turn | None = None
        self.mark_times: dict[str, float] = {}
        self.interrupts: list[tuple[float, dict]] = []
        self.barge_ins: list[dict] = []
        self.keyframes: list[dict] = []
        self.audio_after_interrupt = 0
        self._interrupted_turns: set[int] = set()
        self.played_ms: dict[int, float] = {}
        self.cond = asyncio.Condition()
        self._tasks: list[asyncio.Task] = []
        self.ready: dict | None = None

    # ------------------------------------------------------------ lifecycle
    async def __aenter__(self) -> "BenchClient":
        import websockets

        self.ws = await websockets.connect(self.url, max_size=8 * 2**20, ping_interval=None)
        await self.ws.send(json.dumps({"type": "hello", "session_id": self.session_id, "client": "bench", "overrides": self.overrides}))
        self.ready = json.loads(await self.ws.recv())
        assert self.ready["type"] == "ready", self.ready
        self.t0 = now_ms()
        self._tasks = [asyncio.create_task(self._recv()), asyncio.create_task(self._send_audio()), asyncio.create_task(self._send_video())]
        return self

    async def __aexit__(self, *exc) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self.ws.close()

    # -------------------------------------------------------------- senders
    async def _send_audio(self) -> None:
        seq = 0
        while True:
            due = self.t0 + (self.samples_sent + FRAME) * 1000.0 / SR
            delay = (due - now_ms()) / 1000.0
            if delay > 0:
                await asyncio.sleep(delay)
            q = self._q
            if q.size >= FRAME:
                frame, self._q = q[:FRAME], q[FRAME:]
            else:
                frame = np.concatenate([q, np.zeros(FRAME - q.size, np.int16)])
                self._q = np.zeros(0, np.int16)
            # marks inside this frame get their true timeline time
            for idx, name in self._marks:
                if idx < FRAME:
                    self.mark_times[name] = self.t0 + (self.samples_sent + idx) * 1000.0 / SR
            self._marks = [(idx - FRAME, n) for idx, n in self._marks if idx >= FRAME]
            await self.ws.send(P.pack_in(P.AUDIO_IN, seq, now_ms(), frame.tobytes()))
            seq += 1
            self.samples_sent += FRAME

    async def _send_video(self) -> None:
        seq = 0
        loop = asyncio.get_running_loop()
        while True:
            t = now_ms()
            jpeg = await loop.run_in_executor(None, self.cam.frame)
            if jpeg is not None:
                await self.ws.send(P.pack_in(P.VIDEO_IN, seq, now_ms(), jpeg))
                seq += 1
            await asyncio.sleep(max(0.0, 1.0 / self.fps - (now_ms() - t) / 1000.0))

    def say(self, pcm: np.ndarray, tag: str) -> None:
        """Queue an utterance; records ``{tag}_start``/``{tag}_end`` marks at
        the true voiced onset/offset on the client clock."""
        s, e = speech_bounds(pcm)
        queued = self._q.size
        self._marks += [(queued + s, f"{tag}_start"), (queued + e - 1, f"{tag}_end")]
        self._q = np.concatenate([self._q, pcm])

    async def wait_mark(self, name: str, timeout: float = 30.0) -> float:
        t_end = time.time() + timeout
        while name not in self.mark_times:
            if time.time() > t_end:
                raise TimeoutError(name)
            await asyncio.sleep(0.005)
        return self.mark_times[name]

    # ------------------------------------------------------------- receiver
    async def _recv(self) -> None:
        async for msg in self.ws:
            t = now_ms()
            if isinstance(msg, bytes):
                a = P.unpack_audio_out(msg)
                if a.turn in self._interrupted_turns:
                    self.audio_after_interrupt += 1
                tr = self.turns.setdefault(a.turn, Turn(turn=a.turn))
                if tr.t_first_audio is None:
                    tr.t_first_audio = t
                    # simulate playback start so the server tracks "agent speaking"
                    await self.ws.send(json.dumps({"type": "playback", "turn": a.turn, "state": "playing", "played_ms": 0}))
                dur = len(a.pcm16) / 2 * 1000.0 / a.sample_rate
                tr.audio_ms += dur
                async with self.cond:
                    self.cond.notify_all()
                continue
            m = json.loads(msg)
            typ = m.get("type")
            if typ in ("level", "pong"):
                continue
            self.events.append((t, m))
            if typ == "video_config":
                self.fps = float(m["fps"])
            elif typ == "keyframe":
                self.keyframes.append({k: v for k, v in m.items() if k != "jpeg_b64"})
            elif typ == "user_final":
                tr = self.turns.setdefault(m["turn"], Turn(turn=m["turn"]))
                tr.text_final = m["text"]
            elif typ == "agent_chunk":
                tr = self.turns.setdefault(m["turn"], Turn(turn=m["turn"]))
                tr.agent_text = (tr.agent_text + " " + m["text"]).strip()
            elif typ == "turn_metrics":
                tr = self.turns.setdefault(m["turn"], Turn(turn=m["turn"]))
                tr.metrics = m
            elif typ == "interrupt":
                self.interrupts.append((t, m))
                self._interrupted_turns.add(m["turn"])
                tr = self.turns.get(m["turn"])
                played = 0.0
                if tr is not None and tr.t_first_audio is not None:
                    played = min(tr.audio_ms, t - tr.t_first_audio)
                await self.ws.send(json.dumps({"type": "playback", "turn": m["turn"], "state": "stopped", "played_ms": played}))
            elif typ == "barge_in":
                self.barge_ins.append(m)
            async with self.cond:
                self.cond.notify_all()

    async def wait_for(self, pred, timeout: float = 20.0):
        async with self.cond:
            await asyncio.wait_for(self.cond.wait_for(pred), timeout)

    async def finish_playback(self, turn: int) -> None:
        """Pretend the reply was played to the end (real time), then report it."""
        tr = self.turns[turn]
        if tr.t_first_audio is None:
            return
        end = tr.t_first_audio + tr.audio_ms
        while now_ms() < end:
            await asyncio.sleep(min(0.05, (end - now_ms()) / 1000.0 + 0.001))
            end = tr.t_first_audio + tr.audio_ms
        await self.ws.send(json.dumps({"type": "playback", "turn": turn, "state": "ended", "played_ms": tr.audio_ms}))

    async def reset(self) -> None:
        await self.ws.send(json.dumps({"type": "reset"}))
