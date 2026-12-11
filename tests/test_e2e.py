"""End-to-end over a real WebSocket with mock engines (no GPU / models)."""

from __future__ import annotations

import json
import time

import numpy as np
from conftest import make_engines, scene_jpeg, silence, speech_like
from fastapi.testclient import TestClient

from rtma import protocol as P
from rtma.server import create_app


class Client:
    def __init__(self, ws):
        self.ws = ws
        self.seq = 0
        self.vseq = 0
        self.log: list[dict] = []
        self.audio: list[P.AudioOut] = []

    def hello(self, **kw) -> dict:
        self.ws.send_text(json.dumps({"type": "hello", **kw}))
        return self.until(lambda m: m.get("type") == "ready")

    def send_audio(self, pcm: np.ndarray, frame: int = 320, pace: float = 0.0) -> None:
        for i in range(0, len(pcm), frame):
            self.ws.send_bytes(P.pack_in(P.AUDIO_IN, self.seq, time.time() * 1000, pcm[i : i + frame].tobytes()))
            self.seq += 1
            if pace:
                time.sleep(pace)

    def send_frame(self, jpeg: bytes) -> None:
        self.ws.send_bytes(P.pack_in(P.VIDEO_IN, self.vseq, 0.0, jpeg))
        self.vseq += 1

    def recv(self) -> dict:
        m = self.ws.receive()
        if m.get("bytes") is not None:
            a = P.unpack_audio_out(m["bytes"])
            self.audio.append(a)
            return {"type": "_audio", "turn": a.turn, "first": a.first}
        obj = json.loads(m["text"])
        self.log.append(obj)
        return obj

    def until(self, pred, timeout: float = 10.0) -> dict:
        end = time.time() + timeout
        while time.time() < end:
            m = self.recv()
            if pred(m):
                return m
        raise AssertionError(f"timeout; last messages: {[x.get('type') for x in self.log[-15:]]}")


def test_turn_speculative_release_and_barge_in(settings):
    reply = "I can see a red circle on a light gray background. It is round and bright. There is nothing else in view right now."
    engines = make_engines(script=["what do you see", "wait stop"], reply=reply, token_ms=40)
    app = create_app(settings, engines)
    with TestClient(app) as tc, tc.websocket_connect("/ws") as ws:
        c = Client(ws)
        ready = c.hello()
        assert ready["audio_out"]["sample_rate"] == 16000
        for i in range(3):
            c.send_frame(scene_jpeg(seed=i, noise=3))
        c.until(lambda m: m.get("type") == "keyframe")

        c.send_audio(silence(300))
        c.send_audio(speech_like(900))
        c.send_audio(silence(500))
        final = c.until(lambda m: m.get("type") == "user_final")
        assert final["text"] == "what do you see"
        first = c.until(lambda m: m.get("type") == "_audio")
        assert first["first"] and first["turn"] == final["turn"]
        # The reply was started speculatively at PAUSE and released at END.
        assert engines.llm.calls[-1].user_text == "what do you see"
        assert len(engines.llm.calls[-1].images) == 1

        # User talks over the agent -> barge-in.
        c.send_audio(speech_like(300))
        intr = c.until(lambda m: m.get("type") == "interrupt")
        assert intr["turn"] == final["turn"]
        b = c.until(lambda m: m.get("type") == "barge_in")
        assert b["cancel_ms"] < 150 and b["interrupt_sent_ms"] < 5
        # No more audio for the interrupted turn after the interrupt.
        idx = c.log.index(intr)
        c.send_audio(silence(400))
        nxt = c.until(lambda m: m.get("type") == "user_final")
        assert nxt["text"] == "wait stop"
        later_audio_types = [m for m in c.log[idx:] if m.get("type") == "agent_chunk" and m["turn"] == final["turn"]]
        assert later_audio_types == []
        tm = [m for m in c.log if m.get("type") == "turn_metrics" and m["turn"] == final["turn"]]
        assert tm and tm[0]["interrupted"] is True


def test_resume_keeps_history(settings):
    engines = make_engines(script=["hello", "and again"], reply="Hi there.", token_ms=5)
    app = create_app(settings, engines)
    with TestClient(app) as tc:
        with tc.websocket_connect("/ws") as ws:
            c = Client(ws)
            sid = c.hello(session_id="abc123")["session_id"]
            c.send_audio(speech_like(500))
            c.send_audio(silence(500))
            c.until(lambda m: m.get("type") == "turn_metrics")
        with tc.websocket_connect("/ws") as ws:
            c = Client(ws)
            ready = c.hello(session_id=sid)
            assert ready["resumed"] is True
            assert ready["history"][0]["user"] == "hello"


def test_malformed_frames_do_not_kill_session(settings):
    app = create_app(settings, make_engines())
    with TestClient(app) as tc, tc.websocket_connect("/ws") as ws:
        c = Client(ws)
        c.hello()
        ws.send_bytes(b"\x01\x00")
        err = c.until(lambda m: m.get("type") == "error")
        assert "short" in err["error"]
        ws.send_text("{not json")
        c.until(lambda m: m.get("type") == "error")
        ws.send_text(json.dumps({"type": "ping", "t": 5}))
        pong = c.until(lambda m: m.get("type") == "pong")
        assert pong["t"] == 5


def test_packet_loss_is_concealed(settings):
    app = create_app(settings, make_engines(script=["lost packets"], reply="Okay."))
    with TestClient(app) as tc, tc.websocket_connect("/ws") as ws:
        c = Client(ws)
        c.hello()
        pcm = np.concatenate([speech_like(600), silence(500)])
        for i in range(0, len(pcm), 320):
            if (i // 320) % 7 == 3:
                c.seq += 1  # drop this packet
                continue
            ws.send_bytes(P.pack_in(P.AUDIO_IN, c.seq, 0.0, pcm[i : i + 320].tobytes()))
            c.seq += 1
        final = c.until(lambda m: m.get("type") == "user_final")
        assert final["text"]
        ws.send_text(json.dumps({"type": "status"}))
        st = c.until(lambda m: m.get("type") == "status")
        assert st["audio_gaps"] > 0
