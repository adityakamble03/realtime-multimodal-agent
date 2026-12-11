"""Phase 1 benchmark: voice activity detection and turn segmentation (offline).

Builds a long microphone stream from all benchmark utterances separated by
random gaps, mixes in noise (white, pink, babble, keyboard clicks) at several
SNRs, and runs it through the *same* streaming VAD state machine the server
uses, with two frame classifiers: Silero v5 (ours) and an adaptive energy
detector (baseline). Ground truth comes from the clean utterances.

Reported per (classifier, noise, SNR):
  recall          true utterances that opened a turn
  false_turns     turns opened where nobody spoke (per minute of non-speech)
  splits          extra end-of-turn events inside an utterance (cut-offs)
  onset_ms        START detection time - true speech onset (median / p90)
  endpoint_ms     END detection time - true speech offset (median / p90)
  pause_ms        PAUSE detection time - true speech offset (speculation start)
  frame_f1        frame-level speech/non-speech F1

Plus an echo test: the agent's own voice leaking into the mic (as after
imperfect browser echo cancellation) while the agent speaks, which must not
trigger a barge-in, and real user speech on top of it, which must.

    python -m bench.run_vad            # ~1-2 min on CPU
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rtma.audio.vad import EnergyVAD, Framer, SileroVAD, VadStateMachine
from rtma.config import VadCfg, load_settings
from rtma.util import summarize

from .client import load_wav, speech_bounds

SR = 16000


# ------------------------------------------------------------------ signals
def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.normal(0, 1, n)
    f = np.fft.rfft(white)
    f /= np.sqrt(np.maximum(1, np.arange(len(f))))
    x = np.fft.irfft(f, n)
    return x / (np.std(x) + 1e-9)


def babble(n: int, utts: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Several time-reversed talkers mixed: speech-like spectrum and rhythm,
    but no intelligible words: the classic hard case for VADs."""
    out = np.zeros(n)
    for _ in range(4):
        pos = 0
        while pos < n:
            u = utts[rng.integers(len(utts))][::-1].astype(np.float64)
            seg = u[: n - pos]
            out[pos : pos + len(seg)] += seg
            pos += len(seg) + int(rng.integers(0, SR // 4))
    return out / (np.std(out) + 1e-9)


def clicks(n: int, rng: np.random.Generator) -> np.ndarray:
    """Keyboard-like transients: short decaying bursts, ~6 per second."""
    out = rng.normal(0, 0.02, n)
    t = 0
    while t < n:
        t += int(rng.exponential(SR / 6))
        L = int(SR * 0.012)
        if t + L < n:
            out[t : t + L] += rng.normal(0, 1, L) * np.exp(-np.arange(L) / (L / 4))
    return out / (np.std(out) + 1e-9)


def noise_of(kind: str, n: int, utts, rng) -> np.ndarray:
    return {
        "white": lambda: rng.normal(0, 1, n),
        "pink": lambda: pink_noise(n, rng),
        "babble": lambda: babble(n, utts, rng),
        "clicks": lambda: clicks(n, rng),
    }[kind]()


def build_stream(utts: list[np.ndarray], rng: np.random.Generator):
    """Concatenate utterances with 1.0-2.5 s gaps; return float signal and
    ground-truth (onset, offset) in ms for each utterance."""
    parts, truth, pos = [np.zeros(SR)], [], SR
    for u in utts:
        a, b = speech_bounds(u)
        parts.append(u.astype(np.float64))
        truth.append(((pos + a) / SR * 1000, (pos + b) / SR * 1000))
        pos += len(u)
        gap = int(rng.uniform(1.0, 2.5) * SR)
        parts.append(np.zeros(gap))
        pos += gap
    return np.concatenate(parts), truth


def mix(clean: np.ndarray, truth, noise: np.ndarray | None, snr_db: float | None) -> np.ndarray:
    x = clean.copy()
    if noise is not None and snr_db is not None:
        mask = np.zeros(len(x), bool)
        for on, off in truth:
            mask[int(on * SR / 1000) : int(off * SR / 1000)] = True
        p_speech = np.mean(x[mask] ** 2)
        x = x + noise[: len(x)] * np.sqrt(p_speech / 10 ** (snr_db / 10))
    peak = np.max(np.abs(x))
    if peak > 32000:
        x *= 32000 / peak
    return np.clip(x, -32768, 32767).astype(np.int16)


# ------------------------------------------------------------------ scoring
def run_vad(pcm: np.ndarray, stream, cfg: VadCfg, agent_mask=None):
    """Feed the stream through Framer -> classifier -> state machine."""
    sm = VadStateMachine(cfg)
    fr = Framer(cfg.frame_samples, SR)
    events, probs, cost = [], [], 0.0
    for t, frame in fr.push(pcm):
        if agent_mask is not None:
            sm.agent_speaking = bool(agent_mask(t))
        t0 = time.perf_counter()
        p = stream(frame)
        cost += time.perf_counter() - t0
        probs.append((t, p))
        events += sm.update(p, t)
    return events, probs, cost * 1000 / max(1, len(probs))


def turns_of(events) -> list[dict]:
    """Pair START..END into turns (noise ENDs dropped)."""
    out, cur = [], None
    for e in events:
        if e.type == "START":
            cur = {"start": e, "pauses": []}
        elif cur is not None and e.type == "PAUSE":
            cur["pauses"].append(e)
        elif cur is not None and e.type == "END":
            cur["end"] = e
            if not e.noise:
                out.append(cur)
            cur = None
    return out


def score(events, probs, truth, total_ms: float, cfg: VadCfg) -> dict:
    turns = turns_of(events)
    tol = 250.0  # a turn "belongs" to an utterance if it overlaps it (+-tol)
    onset, endpoint, pause, splits, hit = [], [], [], 0, 0
    used = set()
    for on, off in truth:
        mine = [i for i, tr in enumerate(turns) if tr["start"].t_boundary_ms < off + tol and tr["end"].t_boundary_ms > on - tol]
        if not mine:
            continue
        hit += 1
        used.update(mine)
        first, last = turns[mine[0]], turns[mine[-1]]
        onset.append(first["start"].t_detect_ms - on)
        endpoint.append(last["end"].t_detect_ms - off)
        final_pauses = [p for p in last["pauses"] if p.t_boundary_ms >= off - 400]
        if final_pauses:
            pause.append(final_pauses[-1].t_detect_ms - off)
        splits += len(mine) - 1
    false_turns = [tr for i, tr in enumerate(turns) if i not in used]
    speech_ms = sum(off - on for on, off in truth)
    # frame-level
    tp = fp = fn = 0
    for t, p in probs:
        mid = t + cfg.frame_samples / SR * 500
        g = any(on <= mid <= off for on, off in truth)
        d = p >= cfg.threshold_on
        tp += g and d
        fp += (not g) and d
        fn += g and not d
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {
        "recall": f"{hit}/{len(truth)}",
        "recall_frac": round(hit / len(truth), 3),
        "false_turns": len(false_turns),
        "false_turns_per_min": round(len(false_turns) / max(1e-9, (total_ms - speech_ms) / 60000), 2),
        "splits": splits,
        "onset_ms": summarize(onset),
        "endpoint_ms": summarize(endpoint),
        "pause_ms": summarize(pause),
        "frame_precision": round(prec, 3),
        "frame_recall": round(rec, 3),
        "frame_f1": round(2 * prec * rec / max(1e-9, prec + rec), 3),
    }


# --------------------------------------------------------------- echo test
ECHO_TAKES = 6


def echo_test(silero: SileroVAD, cfg: VadCfg, user_utts: list[np.ndarray], rng) -> dict:
    """Agent audio leaking into the mic at -50..-20 dB re. user speech while
    the agent is speaking (-40 dB and below ~ residual after browser echo
    cancellation; -20 dB ~ loudspeaker without it). Counts false barge-ins
    (START while the user is silent) and, when the user really talks over the
    agent, detection latency. Detection is only meaningful where there are no
    false barge-ins (otherwise the turn is often already open when the user
    starts)."""
    import wave

    s = load_settings()
    text = (
        "Sure. In this picture I can see a white coffee mug standing on a wooden table, "
        "with a soft shadow to its right. The background is a warm beige wall, and the light "
        "comes from the upper left, which gives the scene a calm and cosy feeling. "
        "There is nothing else on the table, so the mug is clearly the main subject."
    )
    # Piper samples noise on every synthesis, so one take is a small, random
    # sample: use several takes (~3 min of agent speech) and cache them, which
    # makes reruns reproducible.
    cache = s.data_dir / "bench" / "agent_echo.wav"
    if not cache.exists():
        import soxr

        from rtma.audio.tts import PiperTTS

        tts = PiperTTS(s.path(s.tts.piper_model))
        takes = [soxr.resample(tts.synthesize(text).astype(np.float32), tts.sample_rate, SR) for _ in range(ECHO_TAKES)]
        gap = np.zeros(int(0.3 * SR), dtype=np.float32)
        pcm16 = np.clip(np.concatenate([np.concatenate([t, gap]) for t in takes]), -32768, 32767).astype(np.int16)
        with wave.open(str(cache), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm16.tobytes())
    agent = load_wav(cache).astype(np.float64)
    u_rms = np.sqrt(np.mean(np.concatenate([u.astype(np.float64) for u in user_utts]) ** 2))
    res = {}
    for leak_db in (-50, -40, -30, -20):
        a = agent / (np.sqrt(np.mean(agent**2)) + 1e-9) * u_rms * 10 ** (leak_db / 20)
        # 1) agent talks, user silent: any START is a false barge-in
        pcm = np.clip(a + rng.normal(0, 20, len(a)), -32768, 32767).astype(np.int16)
        ev, _, _ = run_vad(pcm, silero.stream(), cfg, agent_mask=lambda t: True)
        false_b = sum(1 for e in ev if e.type == "START")
        # 2) user interrupts at random points: detection latency
        lat, missed = [], 0
        for k, u in enumerate(user_utts[:8]):
            at = int(rng.uniform(1.0, 4.0) * SR)
            x = a[: at + len(u) + SR] + rng.normal(0, 20, at + len(u) + SR)  # same room-noise floor
            x[at : at + len(u)] += u
            pcm = np.clip(x, -32768, 32767).astype(np.int16)
            on = (at + speech_bounds(u)[0]) / SR * 1000
            ev, _, _ = run_vad(pcm, silero.stream(), cfg, agent_mask=lambda t: True)
            st = [e for e in ev if e.type == "START" and e.t_detect_ms >= on - 100]
            if st:
                lat.append(st[0].t_detect_ms - on)
            else:
                missed += 1
        res[f"{leak_db}dB"] = {
            "agent_audio_s": round(len(a) / SR, 1),
            "false_barge_ins": false_b,
            "false_barge_ins_per_min": round(false_b / (len(a) / SR / 60), 1),
            "barge_in_detect_ms": summarize(lat),
            "barge_in_missed": missed,
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    s = load_settings()
    cfg = s.vad
    rng = np.random.default_rng(args.seed)
    utt_dir = s.data_dir / "bench" / "utt"
    utts = [load_wav(p) for p in sorted(utt_dir.glob("*.wav"))]
    order = rng.permutation(len(utts))
    clean, truth = build_stream([utts[i] for i in order], rng)
    total_ms = len(clean) / SR * 1000
    silero = SileroVAD(s.path(cfg.model))
    conditions = [("clean", None)] + [(k, snr) for k in ("white", "pink", "babble", "clicks") for snr in (20, 10, 5)]
    rows = []
    print(f"stream: {total_ms / 1000:.0f} s, {len(truth)} utterances")
    for kind, snr in conditions:
        noise = None if kind == "clean" else noise_of(kind, len(clean), utts, np.random.default_rng(args.seed + 1))
        pcm = mix(clean, truth, noise, snr)
        for name, stream in (("silero", silero.stream()), ("energy", EnergyVAD().stream())):
            ev, probs, cost = run_vad(pcm, stream, cfg)
            r = {"vad": name, "noise": kind, "snr_db": snr, "ms_per_frame": round(cost, 3), **score(ev, probs, truth, total_ms, cfg)}
            rows.append(r)
            print(
                f"{name:<7} {kind:<7} {str(snr):>4} dB  recall {r['recall']:<6} false/min {r['false_turns_per_min']:<5} "
                f"splits {r['splits']:<2} onset p50 {r['onset_ms'].get('p50')} endpoint p50 {r['endpoint_ms'].get('p50')} "
                f"pause p50 {r['pause_ms'].get('p50')} F1 {r['frame_f1']}"
            )
    echo = echo_test(silero, cfg, utts, rng)
    print("echo leak:", json.dumps(echo))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vad.json").write_text(
        json.dumps(
            {
                "config": {k: getattr(cfg, k) for k in ("threshold_on", "threshold_off", "min_speech_frames", "pause_ms", "endpoint_ms", "barge_in_threshold", "barge_in_min_frames")},
                "stream_s": round(total_ms / 1000, 1),
                "utterances": len(truth),
                "rows": rows,
                "echo": echo,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
