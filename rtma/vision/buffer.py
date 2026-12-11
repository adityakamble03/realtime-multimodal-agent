"""Dynamic visual buffering: decide which frames are worth the VLM's attention.

Pipeline per incoming frame (all on ~64x48 / 160x120 grayscale features):

1. **Quality gate**: drop frames that are too dark or much blurrier than the
   running median sharpness (motion blur, autofocus hunting).
2. **Change detection** against the *last keyframe* (not the previous frame,
   so slow drifts accumulate instead of hiding), using two complementary
   signals on exposure-normalised thumbnails, both *shift-tolerant* (per-pixel
   minimum difference over +-1 thumbnail-pixel shifts, which cancels hand
   jitter): global mean absolute difference (whole-scene changes) and the max
   over overlapping 8x8 windows (an object appearing in one region). Sensor
   noise, jitter and lighting flicker stay below both thresholds.
3. **Settling**: a change opens a candidate window. The keyframe is committed
   once the camera is stable again (frame-to-frame block MAD below
   ``motion_block_mad`` for ``settle_ms``), or after ``max_wait_ms``, picking the sharpest frame
   seen in the window. Transient occlusions that return to the old scene are
   discarded.
4. **Refresh/upgrade**: a static scene is refreshed every ``refresh_ms`` if it
   drifted slightly, and a keyframe is upgraded in place when a markedly
   sharper view of the same scene arrives.

At turn time ``select_for_turn`` picks at most ``max_images`` images (the
current view plus, if the scene changed during or just before the utterance,
the previous scene) and resizes them to fit an exact vision-token budget.
The server also tells the client to lower its capture rate while the scene is
static (``recommended_fps``), so filtering starts at the source.
"""

from __future__ import annotations

import base64
import hashlib
import io
import statistics
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from ..config import VisionCfg
from ..util import now_ms
from .features import FrameFeatures, block_mad, change_score, decode_features, fit_to_token_budget, image_tokens, mad


@dataclass
class Keyframe:
    id: int
    t_ms: float
    jpeg: bytes
    feat: FrameFeatures
    reason: str
    change: float = 0.0
    t_change: float | None = None  # when the change was first seen (commit is later: settling)
    _img: Image.Image | None = field(default=None, repr=False)

    @property
    def digest(self) -> str:
        return hashlib.blake2b(self.jpeg, digest_size=8).hexdigest()

    def image(self) -> Image.Image:
        if self._img is None:
            self._img = Image.open(io.BytesIO(self.jpeg)).convert("RGB")
        return self._img

    def preview_b64(self, side: int) -> str:
        im = self.image().copy()
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode()


@dataclass
class TurnImage:
    kf_id: int
    t_ms: float
    image: Image.Image
    tokens: int
    digest: str
    thumb: np.ndarray

    @property
    def key(self) -> str:
        return f"{self.digest}@{self.image.width}x{self.image.height}"


@dataclass
class _Pending:
    t_start: float
    best: tuple[float, bytes, FrameFeatures] | None = None  # (sharpness, jpeg, feat)
    stable_since: float | None = None
    last: tuple[bytes, FrameFeatures] | None = None
    max_sharp: float = 0.0  # sharpest frame of the *new* view seen so far


@dataclass
class VisionStats:
    frames_in: int = 0
    frames_dropped_backlog: int = 0
    frames_rejected_quality: int = 0
    keyframes: int = 0
    keyframe_reasons: dict = field(default_factory=dict)
    transients_discarded: int = 0
    images_to_vlm: int = 0
    vision_tokens_to_vlm: int = 0
    process_ms_total: float = 0.0
    bytes_in: int = 0

    def as_dict(self) -> dict:
        d = dict(self.__dict__)
        d["avg_process_ms"] = round(self.process_ms_total / max(1, self.frames_in - self.frames_dropped_backlog), 2)
        d["keep_ratio"] = round(self.keyframes / max(1, self.frames_in), 4)
        return d


class VisualBuffer:
    def __init__(self, cfg: VisionCfg):
        self.cfg = cfg
        self.keyframes: deque[Keyframe] = deque(maxlen=cfg.keyframe_history)
        self.latest: tuple[float, bytes, FrameFeatures] | None = None
        self._prev: FrameFeatures | None = None
        self._pending: _Pending | None = None
        self._sharp_hist: deque[float] = deque(maxlen=30)
        self._next_id = 1
        self.motion = 0.0
        self.last_motion_t = 0.0
        self.stats = VisionStats()

    # ------------------------------------------------------------------ ingest
    @property
    def last_kf(self) -> Keyframe | None:
        return self.keyframes[-1] if self.keyframes else None

    def process(self, jpeg: bytes, t_ms: float | None = None) -> Keyframe | None:
        """Process one frame; returns the keyframe if one was committed."""
        t0 = now_ms()
        t = t0 if t_ms is None else t_ms
        c = self.cfg
        self.stats.frames_in += 1
        self.stats.bytes_in += len(jpeg)
        f = decode_features(jpeg, c.thumb_w, c.thumb_h)
        motion = block_mad(f.thumb, self._prev.thumb) if self._prev is not None else 0.0
        self._prev = f
        self.motion = 0.6 * self.motion + 0.4 * motion
        if motion > c.motion_block_mad:
            self.last_motion_t = t
        stable = motion <= c.motion_block_mad

        committed: Keyframe | None = None
        try:
            if f.brightness < c.min_brightness:
                self.stats.frames_rejected_quality += 1
                return None
            med = statistics.median(self._sharp_hist) if len(self._sharp_hist) >= 5 else None
            blurry = med is not None and f.sharpness < c.min_sharpness_ratio * med

            kf = self.last_kf
            if kf is None:
                self._sharp_hist.append(f.sharpness)
                if not blurry:
                    self.latest = (t, jpeg, f)
                    committed = self._commit(t, jpeg, f, "first", 1.0)
                return committed

            score = change_score(f.thumb, kf.feat.thumb, c.change_mad, c.change_block_mad)
            changed = score > 1.0

            if changed:
                p = self._pending or _Pending(t_start=t)
                self._pending = p
                # A new view has its own level of detail (a plain wall vs. a
                # page of text): judge blur against the new view, not against
                # the sharpness history of the old one.
                p.max_sharp = max(p.max_sharp, f.sharpness)
                blurry = f.sharpness < c.min_sharpness_ratio * p.max_sharp
                if not blurry:
                    self.latest = (t, jpeg, f)
                if not blurry and (p.best is None or f.sharpness * (1.0 if stable else 0.6) > p.best[0]):
                    p.best = (f.sharpness * (1.0 if stable else 0.6), jpeg, f)
                if stable and not blurry:
                    p.stable_since = p.stable_since or t
                    p.last = (jpeg, f)
                else:
                    p.stable_since = None
                settled = p.stable_since is not None and t - p.stable_since >= c.settle_ms
                timed_out = t - p.t_start >= c.max_wait_ms and p.best is not None
                if settled and p.last is not None:
                    committed = self._commit(t, p.last[0], p.last[1], "scene_change", score, t_change=p.t_start)
                elif timed_out:
                    _, bj, bf = p.best
                    committed = self._commit(t, bj, bf, "scene_change", score, t_change=p.t_start)
                return committed

            self._sharp_hist.append(f.sharpness)
            if not blurry:
                self.latest = (t, jpeg, f)
            if self._pending is not None:  # change reverted (e.g. a hand passed by)
                self.stats.transients_discarded += 1
                self._pending = None

            if blurry or not stable:
                return None
            if t - kf.t_ms >= c.refresh_ms and mad(f.thumb, kf.feat.thumb) > c.refresh_mad:
                committed = self._commit(t, jpeg, f, "refresh", score)
            elif f.sharpness > 1.6 * kf.feat.sharpness and kf.reason != "upgrade" and t - kf.t_ms < c.refresh_ms:
                committed = self._commit(t, jpeg, f, "upgrade", score, replace=True)
            return committed
        finally:
            self.stats.process_ms_total += now_ms() - t0

    def _commit(self, t: float, jpeg: bytes, f: FrameFeatures, reason: str, change: float, replace: bool = False, t_change: float | None = None) -> Keyframe:
        kf = Keyframe(self._next_id, t, jpeg, f, reason, round(float(change), 3), t_change if t_change is not None else t)
        self._next_id += 1
        if replace and self.keyframes:
            self.keyframes.pop()
        if reason == "scene_change":  # new view: restart its sharpness statistics
            self._sharp_hist.clear()
            self._sharp_hist.append(f.sharpness)
        self.keyframes.append(kf)
        self._pending = None
        self.stats.keyframes += 1
        self.stats.keyframe_reasons[reason] = self.stats.keyframe_reasons.get(reason, 0) + 1
        return kf

    def recommended_fps(self, user_speaking: bool, t_now: float | None = None) -> float:
        """Adaptive source sampling: full rate while the user talks or the scene
        moves, low rate for a static scene."""
        recent_motion = (now_ms() if t_now is None else t_now) - self.last_motion_t < 1500
        if user_speaking or recent_motion or self._pending is not None:
            return self.cfg.fps_active
        return self.cfg.fps_idle

    # ------------------------------------------------------------ turn select
    def select_for_turn(self, t_turn_start: float | None, max_images: int | None = None, budget: int | None = None) -> list[TurnImage]:
        c = self.cfg
        max_images = c.max_images_per_turn if max_images is None else max_images
        budget = c.image_token_budget if budget is None else budget
        if max_images <= 0 or not self.keyframes:
            return []
        kf = self.last_kf
        assert kf is not None
        # Current view: the latest sharp frame if it differs from the last
        # keyframe (change not yet committed), else the keyframe itself.
        # (id, t_ms, jpeg, features, t_change); id -1 = a frame not (yet) a keyframe
        primary: tuple[int, float, bytes, FrameFeatures, float]
        cur = (kf.id, kf.t_ms, kf.jpeg, kf.feat, kf.t_change if kf.t_change is not None else kf.t_ms)
        if self.latest is not None and self.latest[0] > kf.t_ms:
            lt, lj, lf = self.latest
            d = change_score(lf.thumb, kf.feat.thumb, c.change_mad, c.change_block_mad)
            # Prefer the (stable, already-hashed) keyframe unless the view has
            # really changed: a fresh noisy frame each time would defeat the
            # KV-cache warm-up for no accuracy gain.
            t_chg = self._pending.t_start if self._pending is not None else lt
            primary = (-1, lt, lj, lf, t_chg) if d > c.same_view_score else cur
        else:
            primary = cur
        chosen = [primary[:4]]
        if max_images >= 2 and t_turn_start is not None:
            # Previous scene, only if the view changed while the user was
            # speaking (or just before): then "it"/"now"/"what changed" may
            # refer to either. Otherwise one image at the full token budget
            # is both cheaper and more accurate.
            window_start = t_turn_start - c.prev_scene_window_ms
            prev = [k for k in self.keyframes if k.id != primary[0] and k.reason in ("first", "scene_change")]
            cur_is_new = primary[4] >= window_start
            if prev and cur_is_new:
                p = prev[-1] if primary[0] == -1 else next((k for k in reversed(prev) if k.t_ms < primary[1]), None)
                if p is not None and change_score(p.feat.thumb, primary[3].thumb, c.change_mad, c.change_block_mad) > 1.0:
                    chosen.insert(0, (p.id, p.t_ms, p.jpeg, p.feat))
        chosen = chosen[-max_images:]
        per = max(16, budget // len(chosen))
        out: list[TurnImage] = []
        for kid, t, jpeg, f in chosen:
            img = Image.open(io.BytesIO(jpeg)).convert("RGB")
            w, h = fit_to_token_budget(img.width, img.height, per, c.patch_px, c.max_side_px)
            if (w, h) != img.size:
                img = img.resize((w, h), Image.BICUBIC)
            out.append(TurnImage(kid, t, img, image_tokens(w, h, c.patch_px), hashlib.blake2b(jpeg, digest_size=8).hexdigest(), f.thumb))
        return out

    def view_change(self, pinned: list[TurnImage]) -> float:
        """Change score (1.0 == keyframe threshold) between the camera's view
        now and the current-view image of a selection pinned earlier (e.g.
        for KV-cache warm-up). 0 if there is nothing newer to compare with."""
        if not pinned:
            return 0.0 if not self.keyframes else 99.0
        if self.latest is None:
            return 0.0
        _, _, lf = self.latest
        return float(change_score(lf.thumb, pinned[-1].thumb, self.cfg.change_mad, self.cfg.change_block_mad))

    def still_fresh(self, pinned: list[TurnImage]) -> bool:
        """Is a pinned selection still an accurate picture of the scene?"""
        return self.view_change(pinned) <= self.cfg.same_view_score

    def record_sent(self, images: list[TurnImage]) -> None:
        self.stats.images_to_vlm += len(images)
        self.stats.vision_tokens_to_vlm += sum(i.tokens for i in images)
