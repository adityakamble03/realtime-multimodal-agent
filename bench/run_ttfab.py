"""Phase 3 benchmark: TTFAB across many runs + visual-verbal accuracy + barge-in.

Runs the scripted multi-turn conversation (bench/synth.py) against a running
server, in real time, through the same WebSocket protocol as the browser, for
several configurations (ablations of the latency optimisations):

    full      KV warm-up + speculative endpointing (default)
    no_spec   KV warm-up only
    no_warm   speculative endpointing only
    baseline  neither

    python -m rtma                                  # in another terminal
    python -m bench.run_ttfab --rounds 3 --ablation-rounds 1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

from PIL import Image

from rtma.config import load_settings
from rtma.util import hires_timer, power_source, summarize

from .client import BenchClient, load_wav, now_ms

CONFIGS = {
    "full": {"warmup": True, "speculative": True},
    "no_spec": {"warmup": True, "speculative": False},
    "no_warm": {"warmup": False, "speculative": True},
    "baseline": {"warmup": False, "speculative": False},
}


def norm_words(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", s.lower()).split()


def wer(ref: str, hyp: str) -> float:
    r, h = norm_words(ref), norm_words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)] / max(1, len(r))


def keywords_ok(text: str, groups: list[list[str]]) -> bool:
    t = text.lower()
    return all(any(k in t for k in g) for g in groups)


async def wait_new_turn(c: BenchClient, known: set[int], t_after: float, timeout: float = 25.0):
    """Wait for a new non-ignored user turn whose reply audio started."""

    def done():
        for tid, tr in c.turns.items():
            if tid not in known and tr.text_final and tr.t_first_audio and tr.t_first_audio > t_after and tr.metrics:
                return True
        return False

    await c.wait_for(done, timeout)
    tid = max(t for t, tr in c.turns.items() if t not in known and tr.text_final and tr.metrics)
    return c.turns[tid]


def turn_record(cfg: str, rnd: int, step: dict, tr, t_end: float, question: str, keywords) -> dict:
    m = tr.metrics or {}
    answer = m.get("response") or tr.agent_text
    return {
        "config": cfg,
        "round": rnd,
        "step": step["id"],
        "question": question,
        "transcript": tr.text_final,
        "asr_wer": round(wer(question, tr.text_final or ""), 3),
        "answer": answer,
        "correct": keywords_ok(answer, keywords) if keywords else None,
        "ttfab_client_ms": round(tr.t_first_audio - t_end, 1),
        "ttfab_server_user_ms": m.get("ttfab_user_ms"),
        "ttfab_endpoint_ms": m.get("ttfab_ms"),
        "speculative": m.get("speculative"),
        "warm_used": m.get("warm_used"),
        "warm_note": m.get("warm_note"),
        "asr_flush_ms": (m.get("breakdown") or {}).get("asr_flush_ms"),
        "asr_flush_compute_ms": m.get("asr_flush_compute_ms"),
        "spec_discarded": m.get("spec_discarded"),
        "images": m.get("images"),
        "image_tokens": m.get("image_tokens"),
        "prompt_tokens": m.get("prompt_tokens"),
        "cached_tokens": m.get("cached_tokens"),
        "llm_ttft_ms": (m.get("breakdown") or {}).get("llm_ttft_ms"),
        "first_chunk_gen_ms": (m.get("breakdown") or {}).get("first_chunk_gen_ms"),
        "tts_first_ms": (m.get("breakdown") or {}).get("tts_first_ms"),
        "first_chunk_text": m.get("first_chunk_text"),
        "timeline": m.get("timeline"),
    }


async def run_round(url: str, cfg: str, rnd: int, steps: list[dict], base: Path, log, extra: dict | None = None) -> tuple[list[dict], list[dict]]:
    scenes: dict[str, Image.Image] = {}

    def scene(p: str) -> Image.Image:
        if p not in scenes:
            scenes[p] = Image.open(base / p).convert("RGB")
        return scenes[p]

    turns, barges = [], []
    async with BenchClient(url, overrides={**CONFIGS[cfg], **(extra or {})}) as c:
        cur_scene = None
        for step in steps:
            if step["scene"] != cur_scene:
                c.cam.set(scene(step["scene"]))
                cur_scene = step["scene"]
            await asyncio.sleep(step.get("lead_ms", 1500) / 1000)
            known = set(c.turns)
            tag = f"{cfg}{rnd}_{step['id']}"
            c.say(load_wav(base / step["audio"]), tag)
            if step.get("scene_during"):
                t_start = await c.wait_mark(f"{tag}_start")
                await asyncio.sleep(max(0.0, (t_start + step["scene_during_at_ms"] - now_ms()) / 1000))
                c.cam.set(scene(step["scene_during"]))
                cur_scene = step["scene_during"]
            t_end = await c.wait_mark(f"{tag}_end")
            try:
                tr = await wait_new_turn(c, known, t_end - 2000)
            except asyncio.TimeoutError:
                log(f"  [{cfg} r{rnd}] {step['id']}: no reply (timeout)")
                turns.append({"config": cfg, "round": rnd, "step": step["id"], "question": step["text"], "timeout": True})
                continue

            if step.get("barge_in_audio"):
                # Talk over the agent while it is answering.
                await asyncio.sleep(step.get("barge_in_after_ms", 1200) / 1000)
                known2 = set(c.turns)
                n_int = len(c.interrupts)
                btag = tag + "_barge"
                c.say(load_wav(base / step["barge_in_audio"]), btag)
                t_on = await c.wait_mark(f"{btag}_start")
                await c.wait_for(lambda: len(c.interrupts) > n_int, 10)
                t_int, _ = c.interrupts[-1]
                await c.wait_for(lambda: len(c.barge_ins) > len(barges), 5)
                b = dict(c.barge_ins[len(barges)])
                b.update({"config": cfg, "round": rnd, "client_onset_to_interrupt_ms": round(t_int - t_on, 1)})
                barges.append(b)
                t_bend = await c.wait_mark(f"{btag}_end")
                tr2 = await wait_new_turn(c, known2, t_bend - 2000)
                rec = turn_record(cfg, rnd, {"id": step["id"] + "_after_barge"}, tr2, t_bend, step["barge_in_text"], step.get("barge_in_keywords"))
                turns.append(rec)
                log(f"  [{cfg} r{rnd}] barge-in: onset->interrupt {b['client_onset_to_interrupt_ms']}ms (detect {b['detect_latency_ms']}ms, cancel {b['cancel_ms']}ms) heard={b.get('heard_text')!r}")
                log(f"  [{cfg} r{rnd}] {rec['step']}: TTFAB {rec['ttfab_client_ms']}ms  {rec['transcript']!r} -> {rec['answer']!r}")
                await c.finish_playback(tr2.turn)
                continue

            rec = turn_record(cfg, rnd, step, tr, t_end, step["text"], step.get("keywords"))
            turns.append(rec)
            ok = {True: "OK ", False: "BAD", None: "   "}[rec["correct"]]
            log(f"  [{cfg} r{rnd}] {step['id']:<12} TTFAB {rec['ttfab_client_ms']:>6.1f}ms (ep {rec['ttfab_endpoint_ms']}) {ok} spec={rec['speculative']} warm={rec['warm_note']} {rec['transcript']!r} -> {rec['answer']!r}")
            await c.finish_playback(tr.turn)
        await asyncio.sleep(0.5)
    return turns, barges


def summarize_cfg(turns: list[dict]) -> dict:
    ok = [t for t in turns if not t.get("timeout")]
    ttfab = [t["ttfab_client_ms"] for t in ok]
    graded = [t for t in ok if t.get("correct") is not None]
    return {
        "turns": len(turns),
        "timeouts": len(turns) - len(ok),
        "ttfab_client_ms": summarize(ttfab),
        "ttfab_endpoint_ms": summarize([t["ttfab_endpoint_ms"] for t in ok if t.get("ttfab_endpoint_ms") is not None]),
        "under_500ms": f"{sum(1 for x in ttfab if x < 500)}/{len(ttfab)}",
        "llm_ttft_ms": summarize([t["llm_ttft_ms"] for t in ok if t.get("llm_ttft_ms") is not None]),
        "tts_first_ms": summarize([t["tts_first_ms"] for t in ok if t.get("tts_first_ms") is not None]),
        "accuracy": f"{sum(1 for t in graded if t['correct'])}/{len(graded)}",
        "asr_wer_mean": round(sum(t["asr_wer"] for t in ok) / max(1, len(ok)), 3),
        "speculative_hits": sum(1 for t in ok if t.get("speculative")),
        "warm_hits": sum(1 for t in ok if t.get("warm_used")),
    }


async def main_async(args) -> None:
    s = load_settings()
    base = s.data_dir / "bench"
    steps = json.loads((base / "scenario.json").read_text())["steps"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "ttfab_log.txt", "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    extra = dict(kv.split("=", 1) for kv in args.set)
    if extra:
        log(f"session overrides: {extra}")
    plan = [("full", r) for r in range(args.rounds)]
    if args.ablation_rounds:
        plan += [(cfg, r) for cfg in ("no_spec", "no_warm", "baseline") for r in range(args.ablation_rounds)]
    all_turns, all_barges = [], []
    t0 = time.time()
    for cfg, r in plan:
        log(f"== config={cfg} round={r} ({time.time() - t0:.0f}s)")
        turns, barges = await run_round(args.url, cfg, r, steps, base, log, extra)
        all_turns += turns
        all_barges += barges
    summary = {cfg: summarize_cfg([t for t in all_turns if t["config"] == cfg]) for cfg in dict.fromkeys(c for c, _ in plan)}
    summary["barge_in"] = {
        "n": len(all_barges),
        "client_onset_to_interrupt_ms": summarize([b["client_onset_to_interrupt_ms"] for b in all_barges]),
        "detect_latency_ms": summarize([b["detect_latency_ms"] for b in all_barges]),
        "cancel_ms": summarize([b["cancel_ms"] for b in all_barges]),
        "gen_halt_ms": summarize([b["gen_halt_ms"] for b in all_barges if b.get("gen_halt_ms") is not None]),
    }
    (out / "ttfab.json").write_text(json.dumps({"summary": summary, "power": power_source(), "turns": all_turns, "barge_ins": all_barges}, indent=1))
    log(json.dumps(summary, indent=1))
    logf.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ablation-rounds", type=int, default=1)
    ap.add_argument("--out", default="docs/results")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="extra per-session overrides, e.g. image_token_budget=300")
    hires_timer()
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
