"""Cheap per-frame visual features (~1-3 ms per 640x480 JPEG on one core).

The JPEG is decoded with PIL's *draft* mode, which lets libjpeg skip most of
the IDCT work by decoding directly at 1/2, 1/4 or 1/8 scale. Every feature is
computed on small grayscale images, so the gate in front of the VLM costs a
tiny fraction of what a single VLM call would.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(slots=True)
class FrameFeatures:
    thumb: np.ndarray  # float32 [h, w] in 0..1, zero-mean (change detection)
    sharpness: float  # variance of Laplacian on a 160x120 gray image
    brightness: float  # mean luma 0..1
    width: int
    height: int


def decode_features(jpeg: bytes, thumb_w: int = 64, thumb_h: int = 48) -> FrameFeatures:
    im = Image.open(io.BytesIO(jpeg))
    width, height = im.size
    im.draft("L", (160, 120))  # decode at reduced scale, luma only
    g = im.convert("L")
    mid = np.asarray(g.resize((160, 120), Image.BILINEAR), dtype=np.float32) / 255.0
    thumb = np.asarray(g.resize((thumb_w, thumb_h), Image.BOX), dtype=np.float32) / 255.0
    return FrameFeatures(
        thumb=thumb - thumb.mean(),  # exposure-normalised once, here
        sharpness=laplacian_var(mid),
        brightness=float(mid.mean()),
        width=width,
        height=height,
    )


def laplacian_var(g: np.ndarray) -> float:
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var() * 1000.0)


def absdiff(a: np.ndarray, b: np.ndarray, r: int = 1) -> np.ndarray:
    """Shift-tolerant absolute difference: per pixel, the minimum over shifts
    of ``b`` by up to ``r`` thumbnail pixels (~10 px of the full frame). Hand
    jitter and sub-pixel resampling move edges by a pixel and would otherwise
    light up whole blocks; a real change (new object, new scene) has no shift
    that explains it away."""
    if r <= 0:
        return np.abs(a - b)
    h, w = a.shape
    bp = np.pad(b, r, mode="edge")
    d = None
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            e = np.abs(a - bp[dy : dy + h, dx : dx + w])
            d = e if d is None else np.minimum(d, e)
    return d


def mad(a: np.ndarray, b: np.ndarray) -> float:
    """Global mean absolute difference of exposure-normalised thumbnails, so
    auto-exposure / lighting flicker does not count as a scene change."""
    return float(absdiff(a, b).mean())


def _window_max(d: np.ndarray, win: int, stride: int) -> float:
    """Max mean of ``d`` over overlapping ``win`` x ``win`` windows (integral image)."""
    h, w = d.shape
    win = min(win, h, w)
    ii = np.pad(d.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ys = np.arange(0, h - win + 1, stride)[:, None]
    xs = np.arange(0, w - win + 1, stride)[None, :]
    sums = ii[ys + win, xs + win] - ii[ys, xs + win] - ii[ys + win, xs] + ii[ys, xs]
    return float(sums.max()) / (win * win)


def block_mad(a: np.ndarray, b: np.ndarray, win: int = 8, stride: int = 2) -> float:
    """Max over overlapping windows (8x8 thumbnail px ~ 80x80 px of a 640x480
    frame) of the mean shift-tolerant difference. A small object entering one
    region barely moves the global MAD (it is averaged over the whole frame)
    but dominates the window that contains it, while pixel noise still
    averages out inside each window. Overlapping windows mean an object never
    straddles a fixed grid line. Measured on the benchmark camera model
    (hand jitter + sensor noise + flicker): same scene <= 0.071; a 100 px
    object added: median 0.109; a different scene: >= 0.14."""
    return _window_max(absdiff(a, b), win, stride)


def change_score(a: np.ndarray, b: np.ndarray, global_thr: float, block_thr: float) -> float:
    """>1 means 'changed'. Combines a global and a local criterion."""
    d = absdiff(a, b)
    return max(float(d.mean()) / global_thr, _window_max(d, 8, 2) / block_thr)


def fit_to_token_budget(w: int, h: int, tokens: int, patch: int = 32, max_side: int = 1024) -> tuple[int, int]:
    """Largest (w', h'), multiples of ``patch``, keeping aspect ratio, such that
    (w'/patch)*(h'/patch) <= tokens. Qwen-VL style encoders spend one LLM token
    per patch x patch pixel block, so this is an exact vision-token budget."""
    tokens = max(1, tokens)
    scale = min((tokens * patch * patch / float(w * h)) ** 0.5, max_side / max(w, h), 1.0)
    nw = max(patch, int(w * scale) // patch * patch)
    nh = max(patch, int(h * scale) // patch * patch)
    while (nw // patch) * (nh // patch) > tokens:
        if nw >= nh:
            nw -= patch
        else:
            nh -= patch
    return nw, nh


def image_tokens(w: int, h: int, patch: int = 32) -> int:
    return -(-w // patch) * -(-h // patch)
