"""Phase 2 benchmark: dynamic visual buffering and token optimisation (offline).

Simulates a 3-minute handheld-webcam session with ground truth:

  semantic changes (must be caught):  scene switches, a small object put down
  distractors (must be ignored):      a hand passing in front of the lens,
                                      lighting steps, motion-blur bursts,
                                      lens briefly covered

and feeds the JPEG frames to several keyframe selectors:

  ours            rtma.vision.buffer.VisualBuffer (default settings)
  ours_no_shift   same, without the shift-tolerant difference (ablation)
  naive_diff      keyframe whenever the global MAD vs the previous frame > thr
  fixed_1fps      one frame per second, no selection (video-LLM style)

Reported: change recall and latency, false keyframes per minute (by cause),
per-frame processing cost, and -- for a user question every ~10 s -- vision
tokens sent to the VLM per turn and whether the image sent was up to date.
The adaptive capture rate (server -> client fps hints) is evaluated too.

    python -m bench.run_vision
"""

from __future__ import annotations

import argparse
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import rtma.vision.features as F
from rtma.config import load_settings
from rtma.util import summarize
from rtma.vision.buffer import VisualBuffer

from .synth import camera_frame, make_scenes, transition

NATIVE_TOKENS = (640 // 32) * (480 // 32)  # one 640x480 frame at 32 px/token = 300


@dataclass
class Event:
    t: float
    kind: str  # scene | object | occlusion | light | blur | dark
    dur: float = 0.0
    arg: object = None


def make_timeline(duration_s: float, rng: np.random.Generator, scene_names: list[str]) -> list[Event]:
    ev: list[Event] = [Event(0.0, "scene", 0, scene_names[0])]
    t = 0.0
    k = 1
    while True:
        t += rng.uniform(9, 14) * 1000
        if t > duration_s * 1000 - 3000:
            break
        ev.append(Event(t, "scene", 0, scene_names[k % len(scene_names)]))
        k += 1
        # inside each scene: a few distractors and sometimes an object put down
        for kind in rng.permutation(["occlusion", "light", "blur", "dark", "object"])[: rng.integers(2, 4)]:
            tt = t + rng.uniform(2.0, 7.5) * 1000
            if tt > duration_s * 1000 - 2000:
                continue
            dur = {"occlusion": rng.uniform(300, 700), "light": 0, "blur": rng.uniform(300, 600), "dark": rng.uniform(600, 1200), "object": 0}[kind]
            ev.append(Event(tt, str(kind), dur, int(rng.integers(1 << 30))))
    return sorted(ev, key=lambda e: e.t)


class World:
    """Renders what the camera sees at time t, and the ground-truth 'clean' view."""

    def __init__(self, timeline: list[Event], scenes: dict[str, Image.Image]):
        self.tl = timeline
        self.scenes = scenes
        self._cache: dict[tuple, Image.Image] = {}

    def state(self, t: float):
        scene, prev_scene, t_scene, objects, gain = None, None, 0.0, [], 1.0
        for e in self.tl:
            if e.t > t:
                break
            if e.kind == "scene":
                prev_scene, scene, t_scene, objects = scene, e.arg, e.t, []
            elif e.kind == "object":
                objects.append(e.arg)
            elif e.kind == "light":
                gain = 0.8 if (e.arg % 2) else 1.2
        return scene, prev_scene, t_scene, tuple(objects), gain

    def clean(self, scene: str, objects: tuple) -> Image.Image:
        key = (scene, objects)
        if key not in self._cache:
            im = self.scenes[scene].copy()
            d = ImageDraw.Draw(im)
            for seed in objects:
                r = np.random.default_rng(seed)
                size = int(r.integers(110, 170))
                x, y = int(r.integers(20, 640 - size - 20)), int(r.integers(20, 480 - size - 20))
                col = tuple(int(c) for c in r.integers(0, 255, 3))
                (d.ellipse if r.random() < 0.5 else d.rectangle)([x, y, x + size, y + size], fill=col)
            self._cache[key] = im
        return self._cache[key]

    def frame(self, t: float, rng: np.random.Generator) -> bytes:
        scene, prev, t_scene, objects, gain = self.state(t)
        img = self.clean(scene, objects)
        a = (t - t_scene) / 350.0
        if prev is not None and a < 1:
            img = transition(self.clean(prev, ()), img, max(0.0, a))
        for e in self.tl:
            if e.kind in ("occlusion", "blur", "dark") and e.t <= t < e.t + e.dur:
                if e.kind == "occlusion":  # a hand sweeping across
                    img = img.copy()
                    p = (t - e.t) / e.dur
                    cx = int(-150 + p * 940)
                    ImageDraw.Draw(img).ellipse([cx - 140, 120, cx + 140, 560], fill=(150, 110, 90))
                elif e.kind == "blur":
                    img = img.filter(ImageFilter.BoxBlur(9))
                elif e.kind == "dark":
                    img = Image.new("RGB", img.size, (6, 6, 6))
        im = camera_frame(img, t / 1000.0, rng)
        if gain != 1.0:
            arr = np.clip(np.asarray(im, dtype=np.float32) * gain, 0, 255).astype(np.uint8)
            im = Image.fromarray(arr)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=75)
        return buf.getvalue()


def truth_changes(tl: list[Event]) -> list[Event]:
    return [e for e in tl if e.kind in ("scene", "object") and e.t > 0]


def distractor_of(tl: list[Event], t: float) -> str | None:
    for e in tl:
        if e.kind in ("occlusion", "light", "blur", "dark") and e.t - 200 <= t <= e.t + e.dur + 1500:
            return e.kind
    return None


def evaluate(name: str, keyframe_times: list[float], tl: list[Event], duration_ms: float, window_ms: float = 1500) -> dict:
    changes = truth_changes(tl)
    lat, missed = [], []
    matched = set()
    for c in changes:
        ks = [i for i, t in enumerate(keyframe_times) if c.t <= t <= c.t + window_ms]
        if ks:
            lat.append(keyframe_times[ks[0]] - c.t)
            matched.update(ks)
        else:
            missed.append(c.kind)
    false = [t for i, t in enumerate(keyframe_times) if i not in matched and t > 0]
    causes: dict[str, int] = {}
    for t in false:
        k = distractor_of(tl, t) or "none (noise/jitter)"
        causes[k] = causes.get(k, 0) + 1
    return {
        "selector": name,
        "keyframes": len(keyframe_times),
        "recall": f"{len(changes) - len(missed)}/{len(changes)}",
        "recall_frac": round((len(changes) - len(missed)) / max(1, len(changes)), 3),
        "missed": missed,
        "latency_ms": summarize(lat),
        "false_keyframes": len(false),
        "false_per_min": round(len(false) / (duration_ms / 60000), 2),
        "false_by_cause": causes,
    }


def run_ours(world: World, tl, duration_ms, cfg, adaptive: bool, seed: int, turns: list[float]):
    vb = VisualBuffer(cfg)
    rng = np.random.default_rng(seed)
    t, frames, cost = 0.0, 0, 0.0
    kfs: list[float] = []
    turn_rows = []
    ti = 0
    while t < duration_ms:
        # user speaks for 1.5 s before each turn
        if ti < len(turns) and t >= turns[ti]:
            speech_start = turns[ti] - 1500
            imgs = vb.select_for_turn(speech_start)
            scene, _, _, objects, gain = world.state(turns[ti])
            truth = world.clean(scene, objects)
            if gain != 1.0:  # same lighting as the camera sees (but no noise, jitter or occluders)
                truth = Image.fromarray(np.clip(np.asarray(truth, dtype=np.float32) * gain, 0, 255).astype(np.uint8))
            gt = F.decode_features(_jpeg(truth), cfg.thumb_w, cfg.thumb_h)
            up_to_date = bool(imgs) and F.change_score(imgs[-1].thumb, gt.thumb, cfg.change_mad, cfg.change_block_mad) <= 1.0
            turn_rows.append({"t": turns[ti], "images": len(imgs), "tokens": sum(i.tokens for i in imgs), "up_to_date": up_to_date})
            ti += 1
        speaking = ti < len(turns) and turns[ti] - 1500 <= t < turns[ti]
        jpeg = world.frame(t, rng)
        t0 = time.perf_counter()
        kf = vb.process(jpeg, t)
        cost += time.perf_counter() - t0
        frames += 1
        if kf is not None and kf.reason == "scene_change":
            kfs.append(t)
        fps = vb.recommended_fps(speaking, t_now=t) if adaptive else cfg.fps_active
        t += 1000.0 / fps
    return kfs, frames, cost * 1000 / frames, turn_rows, vb.stats.as_dict()


def _jpeg(im: Image.Image) -> bytes:
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return b.getvalue()


def run_naive(world: World, duration_ms, cfg, seed: int, thr: float = 0.04):
    rng = np.random.default_rng(seed)
    t, prev, kfs = 0.0, None, []
    while t < duration_ms:
        f = F.decode_features(world.frame(t, rng), cfg.thumb_w, cfg.thumb_h)
        if prev is not None and float(np.abs(f.thumb - prev.thumb).mean()) > thr:
            kfs.append(t)
        prev = f
        t += 1000.0 / cfg.fps_active
    return kfs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--duration", type=float, default=180.0)
    args = ap.parse_args()
    s = load_settings()
    cfg = s.vision
    rng = np.random.default_rng(args.seed)
    scenes = make_scenes()
    names = list(rng.permutation(sorted(scenes)))
    tl = make_timeline(args.duration, rng, names)
    world = World(tl, scenes)
    dur = args.duration * 1000
    turns = list(np.cumsum(rng.uniform(7000, 13000, 40)))
    turns = [t for t in turns if t < dur - 500]
    counts = {k: sum(1 for e in tl if e.kind == k) for k in ("scene", "object", "occlusion", "light", "blur", "dark")}
    print(f"timeline {args.duration:.0f}s: {counts}, {len(turns)} user turns")

    rows, extra = [], {}
    for name, adaptive, patch in (("ours", False, None), ("ours_adaptive_fps", True, None), ("ours_no_shift", False, 0)):
        orig = F.absdiff
        if patch is not None:
            F.absdiff = lambda a, b, r=0, _o=orig: _o(a, b, r=0)  # noqa: E731
        try:
            kfs, frames, ms, turn_rows, stats = run_ours(world, tl, dur, cfg, adaptive, args.seed, turns)
        finally:
            F.absdiff = orig
        r = evaluate(name, kfs, tl, dur)
        r.update(
            {
                "frames_processed": frames,
                "ms_per_frame": round(ms, 2),
                "transients_discarded": stats["transients_discarded"],
                "rejected_quality": stats["frames_rejected_quality"],
                "tokens_per_turn": summarize([x["tokens"] for x in turn_rows]),
                "images_per_turn": summarize([x["images"] for x in turn_rows]),
                "turn_image_up_to_date": f"{sum(x['up_to_date'] for x in turn_rows)}/{len(turn_rows)}",
            }
        )
        rows.append(r)
    naive = evaluate("naive_diff", run_naive(world, dur, cfg, args.seed), tl, dur)
    naive["frames_processed"] = int(dur / 1000 * cfg.fps_active)
    rows.append(naive)
    fixed = evaluate("fixed_1fps", [float(t) for t in np.arange(1000, dur, 1000)], tl, dur)
    rows.append(fixed)

    # token accounting per user turn (vision tokens in the prompt)
    ours_tok = rows[0]["tokens_per_turn"].get("mean", 0)
    extra["tokens_per_turn"] = {
        "ours (<=2 keyframes, budget %d)" % cfg.image_token_budget: ours_tok,
        "latest frame at native 640x480": NATIVE_TOKENS,
        "8 frames @1 fps at native res (video-LLM style)": 8 * NATIVE_TOKENS,
        "every frame of the utterance @6 fps (1.5 s)": int(1.5 * cfg.fps_active * NATIVE_TOKENS),
    }
    extra["token_reduction_vs_8_frames"] = round(1 - ours_tok / (8 * NATIVE_TOKENS), 3)
    extra["uplink_frames_saved_by_adaptive_fps"] = round(1 - rows[1]["frames_processed"] / rows[0]["frames_processed"], 3)

    for r in rows:
        print(
            f"{r['selector']:<18} recall {r['recall']:<6} latency p50 {r['latency_ms'].get('p50')} ms  "
            f"false/min {r['false_per_min']:<5} {r['false_by_cause']}  frames {r.get('frames_processed')}  "
            f"ms/frame {r.get('ms_per_frame')}  tokens/turn {r.get('tokens_per_turn', {}).get('mean')}  up-to-date {r.get('turn_image_up_to_date')}"
        )
    print(json.dumps(extra, indent=1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vision.json").write_text(
        json.dumps({"duration_s": args.duration, "events": counts, "turns": len(turns), "rows": rows, **extra}, indent=1)
    )


if __name__ == "__main__":
    main()
