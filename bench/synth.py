"""Generate reproducible benchmark assets into ``$RTMA_DATA_DIR/bench``.

* ``scenes/*.jpg``     synthetic camera scenes with known content (ground truth)
* ``utt/*.wav``        spoken questions (Kokoro TTS, several voices, 16 kHz)
* ``scenario.json``    the scripted conversation used by the TTFAB/accuracy
                        benchmark and by the browser's simulation mode

The *user* voice (Kokoro) is deliberately a different TTS model from the
*agent* voice (Piper), so ASR is not tested on the voice it hears in replies.

    python -m bench.synth            # idempotent; --force to regenerate
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from rtma.config import load_settings

W, H = 640, 480

# id, scene, question, voice, required keyword groups (all groups must match, any word per group)
QA = [
    ("q_shape", "red_circle", "What shape do you see, and what color is it?", "am_michael", [["red"], ["circle", "round", "sphere", "ball"]]),
    ("q_read", "banana_card", "Can you read the word on this card?", "af_sarah", [["banana"]]),
    ("q_count", "three_squares", "How many squares are there?", "bf_emma", [["three", "3"]]),
    ("q_count_ctx", "three_squares", "And what color are they?", "bf_emma", [["blue"]]),
    ("q_left", "left_right", "What is on the left side of the picture?", "am_adam", [["triangle"]]),
    ("q_number", "number_sign", "What number is written on the sign?", "af_nicole", [["42", "forty-two", "forty two"]]),
    ("q_arrow", "arrow_right", "Which direction is the arrow pointing?", "bm_george", [["right"]]),
    ("q_bg", "purple_heart", "What color is the background?", "af_bella", [["purple", "violet", "magenta", "lilac", "lavender"]]),
    ("q_face", "smiley", "What kind of face is drawn here?", "am_michael", [["smil", "happy", "smiley"]]),
    ("q_object", "mug", "What object is in front of the camera?", "af_sarah", [["mug", "cup", "coffee"]]),
    ("q_stop", "stop_sign", "What does the sign say?", "bf_emma", [["stop"]]),
    ("q_switch", "red_circle", "I'm changing the picture now so what color is the background?", "am_adam", [["purple", "violet", "magenta", "lilac", "lavender"]]),
]
# For q_switch the scene changes *while the question is being asked*.
SWITCH = {"q_switch": ("purple_heart", 1400)}
BARGE = ("q_story", "mug", "Describe everything you can see in this picture in great detail.", "am_michael")
# Single sentences without internal full stops: a TTS voice pauses ~0.4 s at a
# full stop, which any silence-based endpointer (ours: 288 ms) treats as a turn
# end. Real users pause too; see the "hesitation" handling in the session.
BARGE_IN = ("q_interrupt", "Stop and just tell me what color it is.", "af_sarah")
# Interruptions for the barge-in benchmark (bench/run_bargein.py).
BARGE_EXTRA = [
    ("b_wait", "Wait, hold on a second.", "am_michael"),
    ("b_no", "No no, that is not what I asked.", "bf_emma"),
    ("b_actually", "Actually, can you just tell me the color?", "am_adam"),
    ("b_enough", "Okay, that is enough, thank you.", "af_nicole"),
]
VAD_EXTRA = [
    ("v1", "Okay, let me think about that for a second.", "am_adam"),
    ("v2", "Hmm. Is it? Yes. I think so.", "af_nicole"),
    ("v3", "Could you tell me the time please?", "bm_george"),
    ("v4", "Thanks, that was really helpful!", "af_bella"),
]


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _backdrop(seed: int, base=(214, 205, 190)) -> Image.Image:
    """A desk/wall-like backdrop: vertical gradient, vignette, wood-ish grain."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0, 1, H)[:, None]
    x = np.linspace(-1, 1, W)[None, :]
    g = 1.0 - 0.18 * y - 0.12 * (x**2)
    grain = rng.normal(0, 1, (H // 8, W // 8))
    grain = np.asarray(Image.fromarray(((grain - grain.min()) / np.ptp(grain) * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), dtype=np.float32) / 255.0
    img = np.stack([np.clip(c * g * (0.95 + 0.1 * grain), 0, 255) for c in base], axis=-1)
    return Image.fromarray(img.astype(np.uint8))


def _shadowed(bg: Image.Image, draw_fn) -> Image.Image:
    shadow = Image.new("L", bg.size, 0)
    draw_fn(ImageDraw.Draw(shadow), offset=(8, 10), fill=110)
    shadow = shadow.filter(ImageFilter.GaussianBlur(9))
    bg = Image.composite(Image.new("RGB", bg.size, (60, 55, 50)), bg, shadow)
    draw_fn(ImageDraw.Draw(bg), offset=(0, 0), fill=None)
    return bg


def make_scenes() -> dict[str, Image.Image]:
    s: dict[str, Image.Image] = {}

    def circle(d, offset, fill):
        ox, oy = offset
        d.ellipse([220 + ox, 140 + oy, 420 + ox, 340 + oy], fill=fill if fill is not None else (205, 30, 35))

    s["red_circle"] = _shadowed(_backdrop(1), circle)

    def card(d, offset, fill):
        ox, oy = offset
        d.rounded_rectangle([110 + ox, 150 + oy, 530 + ox, 330 + oy], 18, fill=fill if fill is not None else (250, 250, 246))
        if fill is None:
            d.text((320, 240), "BANANA", font=_font(78), fill=(25, 25, 25), anchor="mm")

    s["banana_card"] = _shadowed(_backdrop(2, (150, 165, 180)), card)

    def squares(d, offset, fill):
        ox, oy = offset
        for x in (105, 265, 425):
            d.rectangle([x + ox, 180 + oy, x + 110 + ox, 290 + oy], fill=fill if fill is not None else (35, 85, 205))

    s["three_squares"] = _shadowed(_backdrop(3), squares)

    def left_right(d, offset, fill):
        ox, oy = offset
        d.polygon([(90 + ox, 330 + oy), (250 + ox, 330 + oy), (170 + ox, 160 + oy)], fill=fill if fill is not None else (40, 160, 60))
        cx, cy, R, r = 470 + ox, 245 + oy, 95, 40
        pts = [(cx + (R if k % 2 == 0 else r) * math.sin(k * math.pi / 5), cy - (R if k % 2 == 0 else r) * math.cos(k * math.pi / 5)) for k in range(10)]
        d.polygon(pts, fill=fill if fill is not None else (240, 200, 30))

    s["left_right"] = _shadowed(_backdrop(4), left_right)

    def sign(d, offset, fill):
        ox, oy = offset
        d.rectangle([300 + ox, 300 + oy, 340 + ox, 470 + oy], fill=fill if fill is not None else (110, 110, 115))
        d.rounded_rectangle([170 + ox, 90 + oy, 470 + ox, 310 + oy], 14, fill=fill if fill is not None else (20, 110, 60))
        if fill is None:
            d.text((320, 200), "42", font=_font(150), fill=(255, 255, 255), anchor="mm")

    s["number_sign"] = _shadowed(_backdrop(5, (175, 200, 225)), sign)

    def arrow(d, offset, fill):
        ox, oy = offset
        c = fill if fill is not None else (25, 25, 30)
        d.rectangle([140 + ox, 215 + oy, 400 + ox, 265 + oy], fill=c)
        d.polygon([(390 + ox, 160 + oy), (520 + ox, 240 + oy), (390 + ox, 320 + oy)], fill=c)

    s["arrow_right"] = _shadowed(_backdrop(6, (235, 232, 225)), arrow)

    def heart(d, offset, fill):
        ox, oy = offset
        c = fill if fill is not None else (250, 250, 250)
        d.ellipse([215 + ox, 150 + oy, 325 + ox, 260 + oy], fill=c)
        d.ellipse([315 + ox, 150 + oy, 425 + ox, 260 + oy], fill=c)
        d.polygon([(222 + ox, 228 + oy), (418 + ox, 228 + oy), (320 + ox, 360 + oy)], fill=c)

    s["purple_heart"] = _shadowed(_backdrop(7, (120, 50, 160)), heart)

    def smiley(d, offset, fill):
        ox, oy = offset
        d.ellipse([200 + ox, 120 + oy, 440 + ox, 360 + oy], fill=fill if fill is not None else (250, 210, 40))
        if fill is None:
            d.ellipse([265, 185, 295, 225], fill=(30, 30, 30))
            d.ellipse([345, 185, 375, 225], fill=(30, 30, 30))
            d.arc([255, 200, 385, 320], 20, 160, fill=(30, 30, 30), width=10)

    s["smiley"] = _shadowed(_backdrop(8, (170, 210, 235)), smiley)

    def mug(d, offset, fill):
        ox, oy = offset
        c = fill if fill is not None else (225, 240, 250)
        d.ellipse([400 + ox, 200 + oy, 500 + ox, 320 + oy], outline=c if fill is None else fill, width=22)
        d.rounded_rectangle([230 + ox, 160 + oy, 430 + ox, 370 + oy], 20, fill=c)
        d.ellipse([230 + ox, 140 + oy, 430 + ox, 185 + oy], fill=(90, 55, 30) if fill is None else fill)

    s["mug"] = _shadowed(_backdrop(9, (120, 85, 60)), mug)

    def stop(d, offset, fill):
        ox, oy = offset
        cx, cy, r = 320 + ox, 230 + oy, 140
        pts = [(cx + r * math.cos(math.pi / 8 + k * math.pi / 4), cy + r * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
        d.rectangle([310 + ox, 360 + oy, 330 + ox, 480 + oy], fill=fill if fill is not None else (120, 120, 120))
        d.polygon(pts, fill=fill if fill is not None else (200, 20, 30))
        if fill is None:
            d.text((cx, cy), "STOP", font=_font(76), fill=(255, 255, 255), anchor="mm")

    s["stop_sign"] = _shadowed(_backdrop(10, (180, 205, 225)), stop)
    return s


def camera_frame(scene: Image.Image, t: float, rng: np.random.Generator, noise: float = 5.0, jitter: float = 3.0) -> Image.Image:
    """Simulate a handheld webcam: sub-pixel jitter, sensor noise, mild flicker."""
    dx = jitter * math.sin(t * 2.1) + rng.normal(0, 0.6)
    dy = jitter * math.cos(t * 1.7) + rng.normal(0, 0.6)
    im = scene.transform(scene.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), resample=Image.BILINEAR, fillcolor=scene.getpixel((5, 5)))
    arr = np.asarray(im, dtype=np.float32) * (1.0 + 0.02 * math.sin(t * 6.0))
    arr += rng.normal(0, noise, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def transition(a: Image.Image, b: Image.Image, alpha: float) -> Image.Image:
    """Scene change as seen by a camera: motion blur + cross-fade."""
    mid = Image.blend(a, b, alpha)
    blur = 10 * math.sin(math.pi * alpha)
    return mid.filter(ImageFilter.BoxBlur(blur)) if blur > 0.5 else mid


def tts_kokoro(text: str, voice: str, kokoro) -> np.ndarray:
    import soxr

    audio, sr = kokoro.create(text, voice=voice, speed=1.0)
    a16 = soxr.resample(audio.astype(np.float32), sr, 16000)
    peak = float(np.max(np.abs(a16))) or 1.0
    return (a16 / peak * 0.7 * 32767).astype(np.int16)


def write_wav(path: Path, pcm: np.ndarray, sr: int = 16000) -> None:
    import soundfile as sf

    sf.write(str(path), pcm, sr, subtype="PCM_16")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenerate everything")
    ap.add_argument("--only", nargs="*", default=[], help="regenerate these utterance ids")
    args = ap.parse_args()
    s = load_settings()
    out = s.data_dir / "bench"
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    (out / "utt").mkdir(parents=True, exist_ok=True)

    scenes = make_scenes()
    for name, im in scenes.items():
        p = out / "scenes" / f"{name}.jpg"
        if args.force or not p.exists():
            im.save(p, quality=92)

    kokoro = None
    texts = [(q[0], q[2], q[3]) for q in QA] + [(BARGE[0], BARGE[2], BARGE[3]), BARGE_IN] + VAD_EXTRA + BARGE_EXTRA
    for uid, text, voice in texts:
        p = out / "utt" / f"{uid}.wav"
        if args.force or uid in args.only or not p.exists():
            if kokoro is None:
                from kokoro_onnx import Kokoro

                kokoro = Kokoro(str(s.path(s.tts.kokoro_model)), str(s.path(s.tts.kokoro_voices)))
            write_wav(p, tts_kokoro(text, voice, kokoro))
            print("utterance", uid, "<-", repr(text))

    steps = []
    for uid, scene, text, voice, kw in QA:
        step = {"id": uid, "scene": f"scenes/{scene}.jpg", "audio": f"utt/{uid}.wav", "text": text, "keywords": kw, "lead_ms": 1500}
        if uid in SWITCH:
            step["scene_during"] = f"scenes/{SWITCH[uid][0]}.jpg"
            step["scene_during_at_ms"] = SWITCH[uid][1]
        steps.append(step)
    steps.insert(
        9,
        {
            "id": BARGE[0], "scene": f"scenes/{BARGE[1]}.jpg", "audio": f"utt/{BARGE[0]}.wav", "text": BARGE[2], "keywords": [],
            "barge_in_audio": f"utt/{BARGE_IN[0]}.wav", "barge_in_text": BARGE_IN[1], "barge_in_after_ms": 1200,
            "barge_in_keywords": [["white", "light", "pale", "cream", "blue"]], "lead_ms": 1500,
        },
    )
    (out / "scenario.json").write_text(json.dumps({"version": 1, "steps": steps}, indent=2))
    print(f"wrote {len(scenes)} scenes, {len(texts)} utterances and scenario.json to {out}")


if __name__ == "__main__":
    main()
