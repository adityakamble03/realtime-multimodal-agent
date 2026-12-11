"""Session orchestrator: the dialogue state machine for one connected client.

Independent asyncio tasks, connected by queues and events:

    transport --audio_q--> [audio task]  framing -> VAD -> turn events -> ASR feed
    transport --mailbox--> [video task]  features -> keyframes (latest-wins, drops stale)
                           [ticker]      VAD level meter, adaptive fps hints, playback tracking
    turn events  -------->  warm-up (VLM prefix prefill while the user talks)
                 -------->  ResponsePipeline (VLM -> chunker -> TTS -> gate -> client)

Turn-taking:

* ``START``   user speech. If the agent is talking or thinking, this is a
              *barge-in*: the client is told to flush playback first, then
              generation and synthesis are cancelled. The VLM warm-up for the
              new turn is scheduled with the current best image(s).
* ``PAUSE``   short silence. A *speculative* reply starts, gated. Further
              (silent) audio is held back from ASR, so the transcript the
              speculation used is final unless the user resumes. If the
              transcript ends in a hesitation ("and", "the", "um"), the
              end-of-turn timeout is extended instead of speculating.
* ``RESUME``  user kept talking. Speculative reply cancelled silently; held
              audio is fed to ASR.
* ``END``     end of turn confirmed. If the transcript matches the
              speculative one, its gate opens (audio is usually ready);
              otherwise a fresh reply starts.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import deque
from typing import Any, Protocol

import numpy as np

from ..audio.asr import AsrWorker
from ..audio.vad import Framer, VadEvent, VadStateMachine
from ..config import Settings
from ..llm.base import PromptImage, WarmStats
from ..metrics import BargeInMetrics, MetricsStore, TurnMetrics
from ..util import Gate, SerialExecutor, now_ms
from ..vision.buffer import TurnImage, VisualBuffer
from .context import ConversationContext, Turn
from .response import ResponsePipeline

log = logging.getLogger("rtma.session")

# Words after which a pause is a hesitation, not the end of a turn.
_HESITATION = frozenset(
    # Only words that (almost) never end a complete utterance: "what is it
    # made of", "what's going on", "tell me where it is" must not be delayed.
    "and or but because the a an to my your our their um uhm uh er erm hmm".split()
)


def ends_in_hesitation(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    return bool(words) and words[-1] in _HESITATION


class Outbound(Protocol):
    def send_json(self, obj: dict[str, Any]) -> None: ...
    async def send_audio(self, turn: int, seq: int, sample_rate: int, pcm16: bytes, first: bool, text: str) -> None: ...
    def interrupt(self, turn: int, payload: dict[str, Any]) -> None: ...


class Session:
    def __init__(self, sid: str, engines, settings: Settings, out: Outbound, ctx: ConversationContext | None = None, metrics_dir=None):
        self.sid = sid
        self.cfg = settings
        self.out = out
        self.engines = engines
        self.llm = engines.llm
        self.tts = engines.tts
        self.tts_exec: SerialExecutor = engines.tts_exec
        vc = settings.vad
        self.vad_stream = engines.vad.stream()
        self.vad = VadStateMachine(vc)
        self.framer = Framer(vc.frame_samples, vc.sample_rate)
        self.asr = AsrWorker(engines.asr, on_partial=self._on_partial)
        self.visual = VisualBuffer(settings.vision)
        self.vis_exec = SerialExecutor("vision")
        self.ctx = ctx or ConversationContext(settings.llm)
        self.metrics = MetricsStore(sid, metrics_dir)

        frame_ms = vc.frame_samples * 1000 / vc.sample_rate
        self.preroll: deque[np.ndarray] = deque(maxlen=max(1, int(vc.preroll_ms / frame_ms)))
        self._arrivals: deque[tuple[float, float]] = deque(maxlen=256)  # (audio t_end, wall)
        self.audio_q: asyncio.Queue = asyncio.Queue(maxsize=settings.server.max_audio_queue)
        self._expected_seq: int | None = None
        self._last_samples = 320
        self.audio_gaps = 0
        self.audio_dropped = 0

        self._video_pending: tuple[bytes, float] | None = None
        self._video_ev = asyncio.Event()

        self.turn_seq = max([t.id for t in self.ctx.turns], default=0)
        self.tm: TurnMetrics | None = None  # metrics of the user turn in progress
        self.current: ResponsePipeline | None = None  # reply being generated/played
        self.current_tm: TurnMetrics | None = None
        self.spec: ResponsePipeline | None = None  # speculative reply (gated)
        self.spec_text = ""
        self.spec_tm: TurnMetrics | None = None
        self.pinned: list[TurnImage] | None = None
        self.pinned_warm: WarmStats | None = None
        self._warm_task: asyncio.Task | None = None
        self._warm_gen = 0
        self._held: list[np.ndarray] = []  # audio held back from ASR while PAUSED
        self.playback_end_est = 0.0
        self.client_playing_turn: int | None = None
        self.client_played_ms: dict[int, float] = {}  # latest progress report per turn
        self._client_stopped: dict[int, float] = {}  # final position when playback was flushed
        self._pending_barge: dict[int, ResponsePipeline] = {}
        self._fps_sent: float | None = None
        self._tasks: list[asyncio.Task] = []
        self.closed = False

    # ============================================================ lifecycle
    def start(self) -> None:
        self._tasks = [
            asyncio.create_task(self._audio_loop(), name=f"audio-{self.sid}"),
            asyncio.create_task(self._video_loop(), name=f"video-{self.sid}"),
            asyncio.create_task(self._ticker(), name=f"tick-{self.sid}"),
        ]

    async def close(self) -> None:
        self.closed = True
        for p in (self.current, self.spec):
            if p is not None:
                await p.cancel()
        for t in self._tasks + ([self._warm_task] if self._warm_task else []):
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self.asr.close()
        self.vis_exec.shutdown()

    # ============================================================== ingest
    def push_audio(self, pcm16: np.ndarray, seq: int, t_client: float) -> None:
        if self.audio_q.full():
            try:
                self.audio_q.get_nowait()
                self.audio_dropped += 1
            except asyncio.QueueEmpty:
                pass
        self.audio_q.put_nowait((pcm16, seq, t_client, now_ms()))

    def push_video(self, jpeg: bytes, t_client: float) -> None:
        if self._video_pending is not None:
            self.visual.stats.frames_dropped_backlog += 1
            self.visual.stats.frames_in += 1
        self._video_pending = (jpeg, t_client)
        self._video_ev.set()

    async def _audio_loop(self) -> None:
        while True:
            pcm, seq, _t_client, wall = await self.audio_q.get()
            frames = []
            if self._expected_seq is not None and seq != self._expected_seq:
                missing = (seq - self._expected_seq) & 0xFFFFFFFF
                if 0 < missing < 50:  # lost frames: conceal with silence
                    self.audio_gaps += missing
                    frames += self.framer.pad_gap(missing * self._last_samples)
            self._expected_seq = (seq + 1) & 0xFFFFFFFF
            self._last_samples = len(pcm) or self._last_samples
            frames += self.framer.push(pcm)
            for t_audio, frame in frames:
                await self._on_frame(t_audio, frame, wall)

    async def _on_frame(self, t_audio: float, frame: np.ndarray, wall: float) -> None:
        frame_ms = self.vad.frame_ms
        self._arrivals.append((t_audio + frame_ms, wall))
        prob = self.vad_stream(frame)
        self.vad.agent_speaking = self.agent_speaking()
        was_in_turn = self.vad.in_turn
        was_paused = self.vad.state == VadStateMachine.PAUSED
        events = self.vad.update(prob, t_audio)
        if not was_in_turn:
            self.preroll.append(frame)
        elif self.vad.state == VadStateMachine.PAUSED and was_paused:
            # At PAUSE the recogniser was flushed with synthetic silence, so
            # the real trailing silence adds nothing; holding it back keeps the
            # PAUSE transcript final and makes END instant.
            self._held.append(frame)
        elif self.vad.state == VadStateMachine.SILENCE:
            self._held.clear()  # turn ended
        else:
            for f in self._held:  # RESUME: replay what was held, in order
                self.asr.feed(f)
            self._held.clear()
            self.asr.feed(frame)
        for ev in events:
            await self._on_vad(ev)

    def _wall_at(self, t_audio_end: float) -> float:
        """Arrival wall time of the frame ending at audio time ``t_audio_end``."""
        for t_end, wall in reversed(self._arrivals):
            if t_end <= t_audio_end + 1e-6:
                return wall
        return self._arrivals[0][1] if self._arrivals else now_ms()

    async def _video_loop(self) -> None:
        while True:
            await self._video_ev.wait()
            self._video_ev.clear()
            item, self._video_pending = self._video_pending, None
            if item is None:
                continue
            jpeg, _ = item
            try:
                kf = await self.vis_exec.run(self.visual.process, jpeg, None)
            except Exception as e:
                log.warning("bad video frame: %s", e)
                continue
            if kf is None:
                continue
            preview = await self.vis_exec.run(kf.preview_b64, self.cfg.vision.preview_side_px)
            self.out.send_json(
                {
                    "type": "keyframe",
                    "id": kf.id,
                    "reason": kf.reason,
                    "change": kf.change,
                    "sharpness": round(kf.feat.sharpness, 1),
                    "jpeg_b64": preview,
                    "stats": self.visual.stats.as_dict(),
                }
            )
            # Scene changed while the user is talking: re-warm with the new view.
            # (Refresh/upgrade keyframes show the same scene: the pinned images
            # stay valid, so no re-warm.)
            if self.vad.in_turn and kf.reason == "scene_change":
                self._schedule_warm(reason="scene_change")

    # ============================================================ VAD events
    async def _on_vad(self, ev: VadEvent) -> None:
        if ev.type == "START":
            await self._on_start(ev)
        elif ev.type == "PAUSE":
            await self._on_pause(ev)
        elif ev.type == "RESUME":
            await self._on_resume(ev)
        elif ev.type == "END":
            await self._on_end(ev)

    async def _on_start(self, ev: VadEvent) -> None:
        if self.current is not None and self.agent_speaking():
            await self._barge_in(ev)
        self.asr.start_utterance(list(self.preroll))
        self.preroll.clear()
        self.turn_seq += 1
        self.tm = TurnMetrics(turn=self.turn_seq, session=self.sid, t_speech_start=now_ms())
        self.out.send_json({"type": "vad", "state": "speech", "turn": self.turn_seq, "barge_in": ev.barge_in})
        self.pinned = None
        self.pinned_warm = None
        self._held.clear()
        self.vad.endpoint_extra_ms = 0
        log.debug("turn %d START onset=%.0f barge_in=%s", self.turn_seq, ev.t_boundary_ms, ev.barge_in)
        self._schedule_warm(reason="speech_start")

    async def _on_pause(self, ev: VadEvent) -> None:
        tm = self.tm
        if tm is None:
            return
        tm.t_pause = now_ms()
        text = (await self.asr.finalize(self.cfg.asr.flush_pad_ms)).strip()
        tm.t_asr_flushed = now_ms()
        tm.asr_flush_compute_ms = round(self.asr.last_flush_ms, 1)
        if self.tm is not tm or not text:
            return
        if ends_in_hesitation(text) and self.cfg.vad.hesitation_extra_ms > 0:
            # "what colour is the ..." -- the user is probably still thinking.
            self.vad.endpoint_extra_ms = self.cfg.vad.hesitation_extra_ms
            log.debug("turn %d PAUSE on hesitation %r: endpoint +%dms", tm.turn, text[-20:], self.vad.endpoint_extra_ms)
            return
        if not self.cfg.llm.speculative:
            return
        tm.t_user_stop = self._wall_at(ev.t_boundary_ms)
        self.spec_text = text
        self.spec_tm = tm
        # (The audio task awaits this handler, so END cannot overtake it.)
        self.spec = await self._start_reply(text, tm, gated=True)

    async def _on_resume(self, ev: VadEvent) -> None:
        self.vad.endpoint_extra_ms = 0
        if self.spec is not None:
            await self.spec.cancel()
            self.spec = None
            log.debug("turn %d RESUME: speculative reply for %r discarded", self.turn_seq, self.spec_text)
            if self.tm is not None:
                self.tm.spec_discarded += 1
                self.tm.t_pause = None
                self._reset_reply_marks(self.tm)

    async def _on_end(self, ev: VadEvent) -> None:
        tm = self.tm
        self.tm = None
        if tm is None:
            return
        tm.t_endpoint = now_ms()
        tm.t_user_stop = self._wall_at(ev.t_boundary_ms)
        self._held.clear()
        self.vad.endpoint_extra_ms = 0
        # Instant after a PAUSE (nothing was fed since its flush).
        text = (await self.asr.finalize(self.cfg.asr.flush_pad_ms)).strip()
        tm.t_asr_final = now_ms()
        self.asr.end_utterance()
        self.out.send_json({"type": "vad", "state": "silence", "turn": tm.turn})
        if ev.noise or not text:
            if self.spec is not None:
                await self.spec.cancel()
                self.spec = None
            self.out.send_json({"type": "user_final", "turn": tm.turn, "text": "", "ignored": True})
            return
        tm.text = text
        self.out.send_json({"type": "user_final", "turn": tm.turn, "text": text})
        spec, self.spec = self.spec, None
        if spec is not None and self.spec_text == text:
            tm.speculative = True
            spec.gate.open()
            tm.t_gate_open = now_ms()
            pipeline = spec
        else:
            if spec is not None:
                log.info("turn %d speculation discarded: %r != %r", tm.turn, self.spec_text, text)
                await spec.cancel()
                tm.spec_discarded += 1
                self._reset_reply_marks(tm)
            pipeline = await self._start_reply(text, tm, gated=False)
            tm.t_gate_open = now_ms()
        self.current, self.current_tm = pipeline, tm
        self.ctx.add(Turn(tm.turn, text, image_keys=[i.key for i in pipeline.spec.images]))
        asyncio.create_task(self._finish_turn(pipeline, tm))

    @staticmethod
    def _reset_reply_marks(tm: TurnMetrics) -> None:
        for k in ("t_llm_request", "t_first_token", "t_first_chunk_text", "t_tts_first_start", "t_tts_first_done", "t_first_audio_sent", "t_last_audio_sent"):
            setattr(tm, k, None)
        tm.first_chunk_text, tm.audio_ms, tm.tts_ms_total = "", 0.0, 0.0

    # ============================================================== replies
    async def _images_for_turn(self, tm: TurnMetrics) -> tuple[list[TurnImage], bool]:
        """Reuse the images pinned at warm-up if they still show the scene
        (=> KV-cache hit); otherwise select fresh ones (correctness first).
        Selection runs on the vision thread, which owns the VisualBuffer."""
        pinned = self.pinned
        if pinned is None:
            tm.warm_note = "no warm-up" if not self.cfg.llm.warmup else "warm-up not ready"
        else:
            score = await self.vis_exec.run(self.visual.view_change, pinned)
            if score <= self.cfg.vision.same_view_score:
                tm.warm_note = f"reused (view change {score:.2f})"
                return pinned, True
            tm.warm_note = f"stale (view change {score:.2f})"
        return await self.vis_exec.run(self.visual.select_for_turn, tm.t_speech_start), False

    async def _start_reply(self, text: str, tm: TurnMetrics, gated: bool) -> ResponsePipeline:
        images, reused = await self._images_for_turn(tm)
        # The warm-up job may still be running: the GPU executor is FIFO, so
        # generation waits for it and then hits the cache (see GenStats.cached_tokens).
        tm.warm_used = reused
        tm.warm_ms = None if self.pinned_warm is None else round(self.pinned_warm.t_done - self.pinned_warm.t_start, 1)
        tm.images = len(images)
        tm.image_tokens = sum(i.tokens for i in images)
        self.visual.record_sent(images)
        spec = self.ctx.build([PromptImage(i.key, i.image, i.tokens) for i in images], text)
        p = ResponsePipeline(tm.turn, spec, self.llm, self.tts, self.tts_exec, self.cfg.tts, self.out.send_audio, tm, Gate(opened=not gated))
        p.start()
        return p

    async def _finish_turn(self, p: ResponsePipeline, tm: TurnMetrics) -> None:
        await p.done.wait()
        turn = self.ctx.get(tm.turn)
        if turn is not None:
            turn.assistant = p.text.strip()
        if p.cancelled or p.reported:
            return  # reported by the barge-in path
        p.reported = True
        self.playback_end_est = max(self.playback_end_est, (tm.t_first_audio_sent or now_ms()) + p.audio_sent_ms + 250)
        rec = self.metrics.add_turn(tm)
        rec["gen"] = p.gen.as_dict()
        self.out.send_json({"type": "turn_metrics", **rec})
        log.info(
            "turn %d ttfab=%sms user_ttfab=%sms spec=%s warm=%s cached=%s/%s ttft=%s text=%r -> %r",
            tm.turn, tm.ttfab_ms, tm.ttfab_user_ms, tm.speculative, tm.warm_used, tm.cached_tokens,
            tm.prompt_tokens, tm.breakdown()["llm_ttft_ms"], tm.text, p.text[:80],
        )

    def agent_speaking(self) -> bool:
        if self.current is None:
            return False
        if self.client_playing_turn == self.current.turn_id:
            return True
        return not self.current.done.is_set() or now_ms() < self.playback_end_est

    # ============================================================= barge-in
    async def _barge_in(self, ev: VadEvent) -> None:
        p, tm = self.current, self.current_tm
        assert p is not None
        t_detect = now_ms()
        # 1) stop the user hearing us: priority message + drop queued audio.
        self.out.interrupt(p.turn_id, {"type": "interrupt", "turn": p.turn_id, "t_server": t_detect})
        t_sent = now_ms()
        self._pending_barge[p.turn_id] = p  # the client's "stopped" report may race the cancel
        # 2) stop computing.
        await p.cancel()
        t_cancel = now_ms()
        self.current = None
        self.playback_end_est = 0.0
        self.client_playing_turn = None
        bm = BargeInMetrics(
            turn=p.turn_id,
            session=self.sid,
            t_onset_audio=ev.t_boundary_ms,
            t_detect_audio=ev.t_detect_ms,
            t_detect=t_detect,
            t_interrupt_sent=t_sent,
            t_cancelled=t_cancel,
            t_gen_halted=p.gen.t_halted,
            audio_sent_ms=round(p.audio_sent_ms, 1),
        )
        # 3) truncate memory to what was heard: the client's final playback
        # position if it already reported it, else an estimate from the time
        # audio has been flowing (refined when the client's report arrives).
        played = self._client_stopped.pop(p.turn_id, None)
        if played is None:
            est = 0.0
            if tm is not None and tm.t_first_audio_sent is not None:
                est = min(p.audio_sent_ms, t_detect - tm.t_first_audio_sent)
            played = max(est, self.client_played_ms.get(p.turn_id, 0.0))
        else:
            self._pending_barge.pop(p.turn_id, None)
        turn = self.ctx.get(p.turn_id)
        if turn is not None:
            turn.interrupted = True
            turn.assistant = p.text.strip()
            turn.heard = p.heard_text(played or 0.0)
            bm.heard_text = turn.heard
        if tm is not None and not p.reported:
            p.reported = True
            tm.interrupted = True
            rec = self.metrics.add_turn(tm)
            self.out.send_json({"type": "turn_metrics", **rec, "gen": p.gen.as_dict()})
        g = p.gen
        if g.t_request is not None and g.t_done is None:
            # The GPU thread stops at its next token boundary, after the
            # cancel returned: report once it has (off the critical path).
            asyncio.create_task(self._report_barge_in(bm, p, wait_halt=True))
        else:
            await self._report_barge_in(bm, p, wait_halt=False)
        log.info("barge-in turn %d detect=%.0fms cancel=%.1fms heard=%r", p.turn_id, ev.t_detect_ms - ev.t_boundary_ms, t_cancel - t_detect, bm.heard_text)

    async def _report_barge_in(self, bm: BargeInMetrics, p: ResponsePipeline, wait_halt: bool) -> None:
        if wait_halt:
            t_end = now_ms() + 500
            while p.gen.t_done is None and now_ms() < t_end:
                await asyncio.sleep(0.001)
            bm.t_gen_halted = p.gen.t_halted
        self.out.send_json({"type": "barge_in", **self.metrics.add_barge_in(bm)})

    # ============================================================== warm-up
    def _schedule_warm(self, reason: str) -> None:
        """Prefill [system][history][images] into the VLM's KV cache while the
        user is still talking. The images prefilled are *pinned*: the reply
        reuses them as long as the camera still shows the same view, so its
        prompt shares the whole warmed prefix and only the transcript remains
        to be prefilled at end of turn."""
        if not self.cfg.llm.warmup or self.tm is None:
            return
        self._warm_gen += 1
        gen, t0 = self._warm_gen, self.tm.t_speech_start

        async def _run():
            images = await self.vis_exec.run(self.visual.select_for_turn, t0)
            if gen != self._warm_gen:
                return  # superseded by a newer warm-up
            if self.pinned is not None and [i.key for i in images] == [i.key for i in self.pinned]:
                return  # same images: the cache is already warm (or warming)
            self.pinned, self.pinned_warm = images, None
            spec = self.ctx.build([PromptImage(i.key, i.image, i.tokens) for i in images], None)
            log.debug("warm-up (%s): %d image(s), %d vision tokens", reason, len(images), sum(i.tokens for i in images))
            try:
                st = await self.llm.warm(spec)
            except Exception:
                log.exception("warm-up failed")
                return
            if self.pinned is images:
                self.pinned_warm = st

        self._warm_task = asyncio.create_task(_run())

    # ============================================================ control
    def on_control(self, msg: dict[str, Any]) -> None:
        typ = msg.get("type")
        if typ == "playback":
            turn = int(msg.get("turn", -1))
            state = msg.get("state")
            played = float(msg.get("played_ms", 0.0))
            self.client_played_ms[turn] = played
            if state == "playing":
                self.client_playing_turn = turn
            elif state in ("ended", "stopped"):
                if self.client_playing_turn == turn:
                    self.client_playing_turn = None
                if state == "ended" and self.current is not None and self.current.turn_id == turn:
                    self.playback_end_est = 0.0
                if state == "stopped":
                    # Client-reported playback position is the ground truth
                    # for what the user heard before interrupting.
                    p = self._pending_barge.pop(turn, None)
                    t = self.ctx.get(turn)
                    if p is not None and t is not None and t.interrupted:
                        t.heard = p.heard_text(played)
                    else:  # report beat the barge-in bookkeeping: keep it for _barge_in
                        self._client_stopped[turn] = played
        elif typ == "reset":
            self.ctx.turns.clear()
            self.out.send_json({"type": "reset_ok"})

    def _on_partial(self, text: str) -> None:
        self.out.send_json({"type": "user_partial", "turn": self.turn_seq, "text": text})

    # ============================================================== ticker
    async def _ticker(self) -> None:
        while True:
            await asyncio.sleep(0.1)
            self.out.send_json({"type": "level", "vad": round(self.vad.last_prob, 3), "speaking": self.agent_speaking()})
            fps = self.visual.recommended_fps(self.vad.in_turn)
            if fps != self._fps_sent:
                self._fps_sent = fps
                self.out.send_json({"type": "video_config", "fps": fps})
            if self.current is not None and self.current.done.is_set() and not self.agent_speaking():
                self.current = None

    def status(self) -> dict[str, Any]:
        return {
            "session": self.sid,
            "turns": len(self.ctx.turns),
            "vision": self.visual.stats.as_dict(),
            "audio_gaps": self.audio_gaps,
            "audio_dropped": self.audio_dropped,
            "asr_decode_ms_per_frame": round(self.asr.decode_ms_total / max(1, self.asr.frames), 2),
            "metrics": self.metrics.summary(),
        }
