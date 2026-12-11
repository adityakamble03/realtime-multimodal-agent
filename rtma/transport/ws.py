"""WebSocket transport adapter.

Keeps the network concerns out of the dialogue logic:

* **Reader**: validates and decodes frames (16-byte binary header for media,
  JSON for control), enforces size limits, answers clock-sync pings and
  tracks liveness. Malformed input produces an ``error`` event, never a crash.
* **Writer**: a single task owns ``ws.send_*``. Control/JSON messages always
  jump ahead of queued audio; ``interrupt()`` drops the interrupted turn's
  queued audio *and* puts the interrupt message at the front of the line, so a
  barge-in reaches the client without waiting behind seconds of audio.
* **Resume**: the conversation context outlives the socket for
  ``resume_ttl_s``, so a client that reconnects with its ``session_id`` keeps
  its history.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import deque
from typing import Any

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from .. import protocol as P
from ..config import Settings, with_overrides
from ..dialog.context import ConversationContext
from ..dialog.session import Session
from ..util import now_ms

log = logging.getLogger("rtma.ws")


class WsOutbound:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self._ctrl: deque[tuple[int | None, str]] = deque()  # (turn of agent_chunk, json)
        self._audio: deque[tuple[int, bytes]] = deque()
        self._wake = asyncio.Event()
        self.closed = False
        self.bytes_out = 0
        self.audio_dropped_on_interrupt = 0

    def send_json(self, obj: dict[str, Any]) -> None:
        if self.closed:
            return
        self._ctrl.append((None, json.dumps(obj, separators=(",", ":"))))
        self._wake.set()

    async def send_audio(self, turn: int, seq: int, sample_rate: int, pcm16: bytes, first: bool, text: str) -> None:
        if self.closed:
            return
        self._ctrl.append((turn, json.dumps({"type": "agent_chunk", "turn": turn, "seq": seq, "text": text, "audio_ms": round(len(pcm16) / 2 * 1000 / sample_rate, 1), "t_server": round(now_ms(), 2)})))
        self._audio.append((turn, P.pack_audio_out(turn, seq, sample_rate, pcm16, first)))
        self._wake.set()

    def interrupt(self, turn: int, payload: dict[str, Any]) -> None:
        before = len(self._audio)
        self._audio = deque(a for a in self._audio if a[0] != turn)
        self.audio_dropped_on_interrupt += before - len(self._audio)
        self._ctrl = deque(c for c in self._ctrl if c[0] != turn)
        self._ctrl.appendleft((None, json.dumps(payload)))
        self._wake.set()

    async def run(self) -> None:
        try:
            while not self.closed:
                await self._wake.wait()
                self._wake.clear()
                while self._ctrl or self._audio:
                    if self._ctrl:
                        _, msg = self._ctrl.popleft()
                        await self.ws.send_text(msg)
                        self.bytes_out += len(msg)
                    else:
                        _, data = self._audio.popleft()
                        await self.ws.send_bytes(data)
                        self.bytes_out += len(data)
        except (WebSocketDisconnect, RuntimeError, ConnectionError):
            self.closed = True


class SessionRegistry:
    """Conversation contexts of recently disconnected sessions (for resume)."""

    def __init__(self, ttl_s: float):
        self.ttl_s = ttl_s
        self._parked: dict[str, tuple[float, ConversationContext]] = {}
        self.live: dict[str, Session] = {}

    def park(self, sid: str, ctx: ConversationContext) -> None:
        self._parked[sid] = (time.monotonic(), ctx)

    def take(self, sid: str | None) -> ConversationContext | None:
        now = time.monotonic()
        for k in [k for k, (t, _) in self._parked.items() if now - t > self.ttl_s]:
            del self._parked[k]
        if sid and sid in self._parked:
            return self._parked.pop(sid)[1]
        return None


async def handle_ws(ws: WebSocket, engines, settings: Settings, registry: SessionRegistry, runs_dir) -> None:
    await ws.accept()
    out = WsOutbound(ws)
    writer = asyncio.create_task(out.run())
    session: Session | None = None
    last_seen = time.monotonic()
    try:
        # ---- handshake: first message must be a JSON hello ----------------
        hello = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=10))
        if hello.get("type") != "hello":
            raise ValueError("expected hello")
        sid = str(hello.get("session_id") or uuid.uuid4().hex[:12])
        ctx = registry.take(sid)
        cfg = with_overrides(settings, hello.get("overrides"))
        if ctx is not None:
            ctx.cfg = cfg.llm
        session = Session(sid, engines, cfg, out, ctx=ctx, metrics_dir=runs_dir)
        registry.live[sid] = session
        session.start()
        out.send_json(
            {
                "type": "ready",
                "session_id": sid,
                "resumed": ctx is not None,
                "history": [{"user": t.user, "assistant": t.assistant_for_history()} for t in session.ctx.turns],
                "audio_in": {"sample_rate": cfg.vad.sample_rate, "format": "pcm16"},
                "audio_out": {"sample_rate": engines.tts.sample_rate, "format": "pcm16"},
                "video": {"fps": cfg.vision.fps_active, "max_side": cfg.vision.max_side_px},
                "llm": engines.llm.name,
                "flags": {"warmup": cfg.llm.warmup, "speculative": cfg.llm.speculative},
                "t_server": now_ms(),
            }
        )
        log.info("session %s connected (resumed=%s, overrides=%s)", sid, ctx is not None, hello.get("overrides"))

        # ---- main receive loop -------------------------------------------
        max_bytes = settings.server.max_message_bytes
        while True:
            msg = await asyncio.wait_for(ws.receive(), timeout=settings.server.heartbeat_timeout_s)
            last_seen = time.monotonic()
            if msg["type"] == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data is not None:
                if len(data) > max_bytes:
                    out.send_json({"type": "error", "error": "frame too large"})
                    continue
                try:
                    m = P.unpack_in(data)
                except P.ProtocolError as e:
                    out.send_json({"type": "error", "error": str(e)})
                    continue
                if m.kind == P.AUDIO_IN:
                    session.push_audio(np.frombuffer(m.payload, dtype=np.int16).copy(), m.seq, m.t_client_ms)
                else:
                    session.push_video(bytes(m.payload), m.t_client_ms)
                continue
            text = msg.get("text")
            if text is None:
                continue
            try:
                ctl = json.loads(text)
            except json.JSONDecodeError:
                out.send_json({"type": "error", "error": "invalid json"})
                continue
            if ctl.get("type") == "ping":
                out.send_json({"type": "pong", "t": ctl.get("t"), "t_server": now_ms()})
            elif ctl.get("type") == "status":
                out.send_json({"type": "status", **session.status()})
            else:
                session.on_control(ctl)
    except (WebSocketDisconnect, asyncio.TimeoutError) as e:
        log.info("session %s disconnected (%s, idle %.1fs)", session.sid if session else "?", type(e).__name__, time.monotonic() - last_seen)
    except Exception:
        log.exception("websocket handler error")
    finally:
        out.closed = True
        out._wake.set()
        if session is not None:
            registry.live.pop(session.sid, None)
            registry.park(session.sid, session.ctx)
            await session.close()
        writer.cancel()
        try:
            await ws.close()
        except Exception:
            pass
