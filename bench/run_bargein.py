"""Phase 4 benchmark: barge-in (live server, real models, real time).

Repeatedly asks for a long description, lets the agent talk for a random
0.6-2.5 s, then talks over it with one of several interruptions. Measures, per
trial:

  onset_to_interrupt_ms   client clock: first sample of the user's speech ->
                          the 'interrupt' control message arrives (the browser
                          flushes its playback buffer on that message, so this
                          is when the agent goes silent)
  detect_ms               server: speech onset -> barge-in confirmed (audio time)
  cancel_ms               server: barge-in confirmed -> LLM + TTS tasks cancelled
  gen_halt_ms             server: barge-in confirmed -> GPU decode loop stopped
  audio_after_interrupt   agent audio packets of the interrupted turn received
                          after the interrupt (must be 0)
  heard_text              what the server recorded as actually heard

Negative trials inject non-speech noise (keyboard clicks, a knock) while the
agent talks: these must *not* interrupt it.

    python -m rtma                       # in another terminal
    python -m bench.run_bargein --trials 20
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
from PIL import Image

from rtma.config import load_settings
from rtma.util import hires_timer, power_source, summarize

from .client import BenchClient, load_wav, now_ms
from .run_ttfab import wait_new_turn

INTERRUPTIONS = ["q_interrupt", "b_wait", "b_no", "b_actually", "b_enough"]
SR = 16000


def noise_burst(kind: str, rng: np.random.Generator) -> np.ndarray:
    n = int(0.9 * SR)
    x = rng.normal(0, 30, n)
    if kind == "clicks":
        L, t = 200, 0
        while True:
            t += int(rng.exponential(SR / 8)) + 200
            if t + L > n:
                break
            x[t : t + L] += rng.normal(0, 5000, L) * np.exp(-np.arange(L) / 50)
    elif kind == "knock":
        for t in (int(0.1 * SR), int(0.35 * SR), int(0.6 * SR)):
            L = 1200
            env = np.exp(-np.arange(L) / 250)
            x[t : t + L] += 9000 * np.sin(2 * np.pi * 110 * np.arange(L) / SR) * env
    return np.clip(x, -32768, 32767).astype(np.int16)


async def ask_long(c: BenchClient, base: Path, tag: str) -> tuple[int, float]:
    known = set(c.turns)
    c.say(load_wav(base / "utt/q_story.wav"), tag)
    t_end = await c.wait_mark(f"{tag}_end")
    # Trigger on the first audio packet (not on turn_metrics, which only
    # arrives once generation is complete): the interruption can then land
    # while the VLM is still generating.
    fresh = lambda: [tr for t, tr in c.turns.items() if t not in known and tr.t_first_audio and tr.t_first_audio > t_end - 2000]  # noqa: E731
    await c.wait_for(lambda: bool(fresh()), 25)
    tr = fresh()[-1]
    return tr.turn, tr.t_first_audio


async def main_async(args) -> None:
    s = load_settings()
    base = s.data_dir / "bench"
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trials, negatives = [], []
    async with BenchClient(args.url) as c:
        c.cam.set(Image.open(base / "scenes/mug.jpg").convert("RGB"))
        await asyncio.sleep(1.5)
        for k in range(args.trials):
            if k % 4 == 0:
                await c.reset()  # keep the prompt short and comparable
                await asyncio.sleep(0.3)
            tag = f"bi{k}"
            turn, t_first = await ask_long(c, base, tag)
            delay = rng.uniform(args.min_delay, args.max_delay)
            await asyncio.sleep(max(0.0, (t_first + delay * 1000 - now_ms()) / 1000))
            name = INTERRUPTIONS[k % len(INTERRUPTIONS)]
            n_int, n_b, after0 = len(c.interrupts), len(c.barge_ins), c.audio_after_interrupt
            known2 = set(c.turns)
            c.say(load_wav(base / f"utt/{name}.wav"), tag + "_b")
            t_on = await c.wait_mark(f"{tag}_b_start")
            try:
                await c.wait_for(lambda: len(c.interrupts) > n_int and len(c.barge_ins) > n_b, 8)
            except asyncio.TimeoutError:
                trials.append({"trial": k, "interruption": name, "missed": True})
                print(f"trial {k:2d} {name:<12} MISSED")
                await c.wait_mark(f"{tag}_b_end")
                await asyncio.sleep(3)
                continue
            t_int = c.interrupts[-1][0]
            b = c.barge_ins[-1]
            t_bend = await c.wait_mark(f"{tag}_b_end")
            # the reply to the interruption (and its TTFAB) -- then let it play out
            try:
                tr2 = await wait_new_turn(c, known2, t_bend - 2000)
                ttfab2 = round(tr2.t_first_audio - t_bend, 1)
                await c.finish_playback(tr2.turn)
            except asyncio.TimeoutError:
                ttfab2 = None
            row = {
                "trial": k,
                "interruption": name,
                "talk_before_ms": round(delay * 1000),
                "onset_to_interrupt_ms": round(t_int - t_on, 1),
                "detect_ms": b.get("detect_latency_ms"),
                "cancel_ms": b.get("cancel_ms"),
                "gen_halt_ms": b.get("gen_halt_ms"),
                "audio_after_interrupt": c.audio_after_interrupt - after0,
                "heard_text": b.get("heard_text"),
                "reply_ttfab_ms": ttfab2,
            }
            trials.append(row)
            print(
                f"trial {k:2d} {name:<12} after {row['talk_before_ms']:>4} ms: onset->interrupt {row['onset_to_interrupt_ms']:>6} ms "
                f"(detect {row['detect_ms']}, cancel {row['cancel_ms']}, halt {row['gen_halt_ms']}) late audio {row['audio_after_interrupt']} "
                f"heard={row['heard_text']!r}"
            )

        # negatives: noise while the agent talks must not interrupt it
        for k, kind in enumerate(["clicks", "knock"] * max(1, args.negatives // 2)):
            await c.reset()
            await asyncio.sleep(0.3)
            tag = f"neg{k}"
            turn, t_first = await ask_long(c, base, tag)
            await asyncio.sleep(max(0.0, (t_first + 800 - now_ms()) / 1000))
            n_int = len(c.interrupts)
            c.say(noise_burst(kind, rng), tag + "_n")
            await c.wait_mark(f"{tag}_n_end")
            await asyncio.sleep(1.0)
            interrupted = len(c.interrupts) > n_int
            negatives.append({"trial": k, "noise": kind, "false_interrupt": interrupted})
            print(f"negative {k} {kind:<6} false interrupt: {interrupted}")
            if not interrupted:
                await c.finish_playback(turn)

    ok = [t for t in trials if not t.get("missed")]
    summary = {
        "trials": len(trials),
        "missed": len(trials) - len(ok),
        "onset_to_interrupt_ms": summarize([t["onset_to_interrupt_ms"] for t in ok]),
        "within_150ms": f"{sum(1 for t in ok if t['onset_to_interrupt_ms'] <= 150)}/{len(ok)}",
        "detect_ms": summarize([t["detect_ms"] for t in ok]),
        "cancel_ms": summarize([t["cancel_ms"] for t in ok]),
        "gen_halt_ms": summarize([t["gen_halt_ms"] for t in ok if t.get("gen_halt_ms") is not None]),
        "audio_after_interrupt_total": sum(t["audio_after_interrupt"] for t in ok),
        "reply_ttfab_ms": summarize([t["reply_ttfab_ms"] for t in ok if t.get("reply_ttfab_ms") is not None]),
        "negatives": len(negatives),
        "false_interrupts": sum(1 for n in negatives if n["false_interrupt"]),
        "power": power_source(),
    }
    print(json.dumps(summary, indent=1))
    (out / f"{args.name}.json").write_text(json.dumps({"summary": summary, "trials": trials, "negatives": negatives}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--negatives", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--min-delay", type=float, default=0.6, help="agent talk time before the interruption (s)")
    ap.add_argument("--max-delay", type=float, default=2.5)
    ap.add_argument("--name", default="bargein", help="output file stem")
    ap.add_argument("--out", default="docs/results")
    hires_timer()
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
