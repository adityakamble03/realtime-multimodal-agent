"""Turn benchmark JSON (docs/results/*.json) into charts + a markdown summary.

    python -m bench.report            # writes docs/results/summary.md and charts/*.png
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Reference palette (light mode): categorical slots in their validated order,
# text inks, recessive grid. Colour never carries identity alone: every
# segment / dot group is also labelled.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "text.color": TEXT,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
    }
)


def load(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def fmt(d: dict | None, k: str = "p50") -> str:
    if not d or d.get(k) is None:
        return "-"
    return f"{d[k]:.0f}"


# ------------------------------------------------------------------ charts
def chart_ttfab(tt: dict, out: Path) -> None:
    cfgs = [c for c in ("full", "no_spec", "no_warm", "baseline") if c in tt["summary"]]
    labels = {
        "full": "full (warm-up + speculation)",
        "no_spec": "no speculation",
        "no_warm": "no KV warm-up",
        "baseline": "neither",
    }
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(cfgs) + 1.3))
    for i, c in enumerate(cfgs):
        xs = [t["ttfab_client_ms"] for t in tt["turns"] if t["config"] == c and not t.get("timeout")]
        y = len(cfgs) - 1 - i
        jitter = [(((k * 7919) % 101) / 101 - 0.5) * 0.35 for k in range(len(xs))]
        ax.scatter(xs, [y + j for j in jitter], s=14, color=SERIES[0], alpha=0.55, linewidths=0, zorder=3)
        med = statistics.median(xs)
        ax.plot([med, med], [y - 0.3, y + 0.3], color=TEXT, lw=2, zorder=4)
        ax.text(med, y + 0.36, f"median {med:.0f} ms", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.axvline(500, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=2)
    # label at the bottom, below the slowest row (whose turns sit far right of 500 ms)
    ax.text(508, -0.72, "500 ms target", color=TEXT2, fontsize=8, va="bottom")
    ax.set_ylim(-0.8, len(cfgs) - 0.35)
    ax.set_yticks(range(len(cfgs)), [labels[c] for c in reversed(cfgs)])
    ax.set_xlabel("time to first audio byte after the user stops speaking (ms, client clock)")
    ax.set_title("TTFAB per turn, by optimisation configuration", loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(left=0)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def median_timeline(tt: dict) -> list[tuple[str, float, float]]:
    """Median stage boundaries of full-config turns, relative to speech offset."""
    turns = [t for t in tt["turns"] if t["config"] == "full" and not t.get("timeout") and t.get("timeline") and t.get("speculative")]
    if not turns:
        return []

    def med(k):
        v = [t["timeline"].get(k) for t in turns if t["timeline"].get(k) is not None]
        return statistics.median(v) if v else None

    lag = statistics.median([t["ttfab_client_ms"] - t["ttfab_server_user_ms"] for t in turns if t.get("ttfab_server_user_ms") is not None])
    pts = [
        ("VAD tail + network", -lag, 0.0),
        ("pause detection (96 ms silence)", 0.0, med("pause_detected")),
        ("ASR flush", med("pause_detected"), med("asr_flushed")),
        ("VLM first token", med("asr_flushed"), med("llm_first_token")),
        ("first clause", med("llm_first_token"), med("first_chunk_text")),
        ("TTS first clause", med("first_chunk_text"), med("tts_first_done")),
    ]
    return [(n, a + lag, b + lag) for n, a, b in pts if a is not None and b is not None]


def chart_waterfall(tt: dict, out: Path) -> None:
    stages = median_timeline(tt)
    if not stages:
        return
    turns = [t for t in tt["turns"] if t["config"] == "full" and t.get("speculative")]
    lag = statistics.median([t["ttfab_client_ms"] - t["ttfab_server_user_ms"] for t in turns if t.get("ttfab_server_user_ms") is not None])
    ep = statistics.median([t["timeline"]["endpoint_confirmed"] for t in turns if t["timeline"].get("endpoint_confirmed") is not None]) + lag
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for i, (name, a, b) in enumerate(stages):
        y = len(stages) - 1 - i
        ax.barh(y, b - a, left=a, height=0.55, color=SERIES[i % len(SERIES)], edgecolor=SURFACE, linewidth=2)
        ax.text(b + 6, y, f"{name}  {b - a:.0f} ms", va="center", fontsize=8, color=TEXT)
    end = stages[-1][2]
    ax.axvline(ep, color=TEXT2, lw=1, ls=(0, (2, 2)))
    ax.text(ep, -0.95, f"end of turn confirmed\n({ep:.0f} ms): audio released", color=TEXT2, fontsize=7.5, ha="center", va="top")
    ax.axvline(500, color=TEXT2, lw=1, ls=(0, (4, 3)))
    ax.text(503, len(stages) - 0.4, "500 ms", color=TEXT2, fontsize=8)
    ax.set_yticks([])
    ax.set_xlim(0, max(620, end + 200))
    ax.set_ylim(-1.9, len(stages) - 0.2)
    ax.set_xlabel("ms after the user stopped speaking (median of speculative full-config turns)")
    ax.set_title(f"Where the time goes: first audio ready at ~{end:.0f} ms", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def chart_bargein(bi: dict, out: Path, early: dict | None = None) -> None:
    ok = [t for t in bi["trials"] + (early["trials"] if early else []) if not t.get("missed")]
    if not ok:
        return
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    xs = [t["onset_to_interrupt_ms"] for t in ok]
    det = [t["detect_ms"] for t in ok]
    ax.scatter(xs, [1 + (((k * 7919) % 101) / 101 - 0.5) * 0.3 for k in range(len(xs))], s=16, color=SERIES[0], alpha=0.6, linewidths=0, zorder=3)
    ax.scatter(det, [0 + (((k * 3571) % 101) / 101 - 0.5) * 0.3 for k in range(len(det))], s=16, color=SERIES[1], alpha=0.6, linewidths=0, zorder=3)
    ax.axvline(150, color=TEXT2, lw=1, ls=(0, (4, 3)))
    ax.text(152, 1.45, "150 ms target", color=TEXT2, fontsize=8)
    ax.set_yticks([0, 1], ["VAD confirms speech\n(server, audio time)", "agent silenced\n(client receives interrupt)"])
    ax.set_xlabel("ms after the user starts talking over the agent")
    ax.set_title("Barge-in latency per trial", loc="left")
    ax.set_xlim(0, max(200, max(xs) + 20))
    ax.set_ylim(-0.6, 1.7)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def chart_tokens(vi: dict, out: Path) -> None:
    tok = vi.get("tokens_per_turn")
    if not tok:
        return
    items = sorted(tok.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(items) + 1.0))
    for i, (k, v) in enumerate(items):
        ax.barh(i, v, height=0.55, color=SERIES[0] if i == 0 else "#9c9c9c", edgecolor=SURFACE, linewidth=2)
        ax.text(v + 30, i, f"{v:.0f}", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(items)), [k for k, _ in items])
    ax.set_xlabel("vision tokens in the VLM prompt per user turn")
    # figure-level title: the long bar labels push the axes far to the right
    fig.suptitle("Visual context per turn: keyframe selection vs. frame sampling", x=0.02, ha="left", fontsize=10, fontweight="bold", color=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(v for _, v in items) * 1.12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- markdown
def md_ttfab(tt: dict) -> str:
    rows = ["| config | turns | TTFAB p50 | p90 | max | < 500 ms | from end-of-turn p50 | VLM TTFT p50 | accuracy | speculative hits | warm hits |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in ("full", "no_spec", "no_warm", "baseline"):
        s = tt["summary"].get(c)
        if not s:
            continue
        rows.append(
            f"| {c} | {s['turns']} | {fmt(s['ttfab_client_ms'])} | {fmt(s['ttfab_client_ms'], 'p90')} | {fmt(s['ttfab_client_ms'], 'max')} | {s['under_500ms']} | "
            f"{fmt(s['ttfab_endpoint_ms'])} | {fmt(s['llm_ttft_ms'])} | {s['accuracy']} | {s['speculative_hits']} | {s['warm_hits']} |"
        )
    b = tt["summary"].get("barge_in", {})
    out = "\n".join(rows)
    if b.get("n"):
        out += (
            f"\n\nBarge-in inside the scripted conversation ({b['n']} trials): onset to interrupt received p50 "
            f"{fmt(b['client_onset_to_interrupt_ms'])} ms, max {fmt(b['client_onset_to_interrupt_ms'], 'max')} ms."
        )
    return out


def md_stages(tt: dict) -> str:
    st = median_timeline(tt)
    if not st:
        return ""
    rows = ["| stage | starts (ms) | ends (ms) | duration (ms) |", "|---|---|---|---|"]
    rows += [f"| {n} | {a:.0f} | {b:.0f} | {b - a:.0f} |" for n, a, b in st]
    return "\n".join(rows)


def md_vad(vd: dict) -> str:
    rows = ["| VAD | noise | SNR dB | turn recall | false turns /min | splits | onset p50 (ms) | endpoint p50 (ms) | pause p50 (ms) | frame F1 | ms/frame |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in vd["rows"]:
        rows.append(
            f"| {r['vad']} | {r['noise']} | {r['snr_db'] if r['snr_db'] is not None else '-'} | {r['recall']} | {r['false_turns_per_min']} | {r['splits']} | "
            f"{fmt(r['onset_ms'])} | {fmt(r['endpoint_ms'])} | {fmt(r['pause_ms'])} | {r['frame_f1']} | {r['ms_per_frame']} |"
        )
    e = vd.get("echo", {})
    if e:
        rows.append("\nAgent echo leaking into the microphone while the agent speaks (stricter barge-in thresholds):\n")
        rows.append("| echo level | agent audio (s) | false barge-ins | real barge-in detect p50 (ms) | missed |")
        rows.append("|---|---|---|---|---|")
        for k, v in e.items():
            rows.append(f"| {k} | {v['agent_audio_s']} | {v['false_barge_ins']} | {fmt(v['barge_in_detect_ms'])} | {v['barge_in_missed']} |")
    return "\n".join(rows)


def md_vision(vi: dict) -> str:
    rows = ["| selector | frames | keyframes | change recall | latency p50 (ms) | false keyframes /min | false by cause | ms/frame | tokens/turn | turn image up to date |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in vi["rows"]:
        tok = r.get("tokens_per_turn", {}).get("mean")
        rows.append(
            f"| {r['selector']} | {r.get('frames_processed', '-')} | {r['keyframes']} | {r['recall']} | {fmt(r['latency_ms'])} | {r['false_per_min']} | "
            f"{', '.join(f'{k}: {v}' for k, v in r['false_by_cause'].items()) or '-'} | {r.get('ms_per_frame', '-')} | {tok if tok is not None else '-'} | {r.get('turn_image_up_to_date', '-')} |"
        )
    rows.append("")
    rows.append(f"Token reduction vs. 8 frames @ 1 fps: **{vi['token_reduction_vs_8_frames'] * 100:.0f}%**; uplink frames saved by adaptive capture rate: **{vi['uplink_frames_saved_by_adaptive_fps'] * 100:.0f}%**.")
    return "\n".join(rows)


def md_bargein(bi: dict, title: str = "") -> str:
    s = bi["summary"]
    return "\n".join(
        ([f"**{title}**", ""] if title else [])
        + [
            "| metric | p50 | p90 | max |",
            "|---|---|---|---|",
            f"| user onset -> agent silenced (client) | {fmt(s['onset_to_interrupt_ms'])} | {fmt(s['onset_to_interrupt_ms'], 'p90')} | {fmt(s['onset_to_interrupt_ms'], 'max')} |",
            f"| VAD detection (server, audio time) | {fmt(s['detect_ms'])} | {fmt(s['detect_ms'], 'p90')} | {fmt(s['detect_ms'], 'max')} |",
            f"| cancel LLM + TTS tasks | {s['cancel_ms'].get('p50', '-')} | {s['cancel_ms'].get('p90', '-')} | {s['cancel_ms'].get('max', '-')} |",
            f"| GPU decode loop halted | {fmt(s['gen_halt_ms'])} | {fmt(s['gen_halt_ms'], 'p90')} | {fmt(s['gen_halt_ms'], 'max')} |",
            "",
            f"Trials: {s['trials']}, missed: {s['missed']}, within 150 ms: **{s['within_150ms']}**, late audio packets after interrupt: "
            f"{s['audio_after_interrupt_total']}, false interrupts from noise: {s['false_interrupts']}/{s['negatives']}, "
            f"TTFAB of the reply to the interruption p50 {fmt(s['reply_ttfab_ms'])} ms.",
            "",
        ]
    )


# ------------------------------------------------- headline numbers in docs
# README.md / REPORT.md quote results between invisible markers,
# <!--m:key-->value<!--/m-->; each run of this script rewrites the values.
MARK = re.compile(r"<!--m:(\w+)-->(.*?)<!--/m-->", re.S)


def _frac(*fr: str) -> str:
    a = b = 0
    for f in fr:
        x, y = f.split("/")
        a, b = a + int(x), b + int(y)
    return f"{a}/{b}"


def _power_note(*runs: dict | None) -> str:
    p = {r.get("power") or (r.get("summary") or {}).get("power") for r in runs if r} - {None}
    if not p:
        return "on an unrecorded power source"
    return " and ".join(f"on {x} power" if x in ("AC", "battery") else f"on {x}" for x in sorted(p))


def headline(tt: dict | None, bi: dict | None, be: dict | None) -> dict[str, str]:
    v: dict[str, str] = {}
    if tt:
        s = tt["summary"]
        f = s.get("full")
        if f:
            c = f["ttfab_client_ms"]
            v |= {
                "p50": fmt(c), "p90": fmt(c, "p90"), "max": fmt(c, "max"), "under": f["under_500ms"], "turns": str(f["turns"]),
                "acc": f["accuracy"], "wer": f"{f['asr_wer_mean']:.3f}", "ep_p50": fmt(f["ttfab_endpoint_ms"]),
                "ttft_p50": fmt(f["llm_ttft_ms"]), "spec_hits": f"{f['speculative_hits']}/{f['turns']}",
            }
        for cfg, k in (("no_spec", "ns"), ("no_warm", "nw"), ("baseline", "base")):
            x = s.get(cfg)
            if x:
                v |= {f"{k}_p50": fmt(x["ttfab_client_ms"]), f"{k}_p90": fmt(x["ttfab_client_ms"], "p90"), f"{k}_under": x["under_500ms"]}
        v["stages"] = "\n\n" + md_stages(tt) + "\n\n"
    runs = [(k, r) for k, r in (("bi", bi), ("be", be)) if r]
    for k, r in runs:
        s = r["summary"]
        v |= {
            f"{k}_n": str(s["trials"]), f"{k}_within": s["within_150ms"], f"{k}_p50": fmt(s["onset_to_interrupt_ms"]),
            f"{k}_max": fmt(s["onset_to_interrupt_ms"], "max"), f"{k}_ttfab": fmt(s["reply_ttfab_ms"]), f"{k}_halt": fmt(s["gen_halt_ms"]),
            f"{k}_false": f"{s['false_interrupts']}/{s['negatives']}", f"{k}_late": str(s["audio_after_interrupt_total"]),
            f"{k}_cancel": f"p50 {s['cancel_ms']['p50']:.1f}, max {s['cancel_ms']['max']:.1f} ms",
        }
    if runs:
        trials = [t for _, r in runs for t in r["trials"] if not t.get("missed")]
        lat = sorted(t["onset_to_interrupt_ms"] for t in trials)
        halts = [t["gen_halt_ms"] for t in trials if t.get("gen_halt_ms") is not None]
        v |= {
            "all_within": _frac(*(r["summary"]["within_150ms"] for _, r in runs)),
            "all_p50": f"{statistics.median(lat):.0f}", "all_max": f"{lat[-1]:.0f}",
            "all_false": _frac(*(f"{r['summary']['false_interrupts']}/{r['summary']['negatives']}" for _, r in runs)),
            "all_late": str(sum(r["summary"]["audio_after_interrupt_total"] for _, r in runs)),
            "halt_p50": f"{statistics.median(halts):.0f}" if halts else "-",
            "cancel_max": f"{max(t['cancel_ms'] for t in trials):.1f}",
        }
    v["power"] = _power_note(tt, bi, be)
    return v


def refresh_docs(paths: list[Path], values: dict[str, str]) -> None:
    for p in paths:
        if not p.exists():
            continue
        s = p.read_text(encoding="utf-8")
        missing: set[str] = set()

        def sub(m: re.Match) -> str:
            k = m.group(1)
            if k not in values:
                missing.add(k)
                return m.group(0)
            return f"<!--m:{k}-->{values[k]}<!--/m-->"

        new = MARK.sub(sub, s)
        if new != s:
            p.write_text(new, encoding="utf-8")
        print(f"{p}: {len(MARK.findall(s))} numbers refreshed" + (f", no data for {sorted(missing)}" if missing else ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="docs/results")
    ap.add_argument("--docs", nargs="*", default=["README.md", "REPORT.md"], help="files whose <!--m:key--> numbers to refresh")
    args = ap.parse_args()
    d = Path(args.dir)
    charts = d / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    tt, vd, vi, bi, be = (load(d / f"{n}.json") for n in ("ttfab", "vad", "vision", "bargein", "bargein_early"))
    parts = [
        "# Benchmark results\n",
        f"Generated by `python -m bench.report` from the JSON files in this folder. Live benchmarks (TTFAB, barge-in) ran {_power_note(tt, bi, be)}.\n",
    ]
    if tt:
        chart_ttfab(tt, charts / "ttfab.png")
        chart_waterfall(tt, charts / "waterfall.png")
        parts += ["## TTFAB (Phase 3)\n", md_ttfab(tt), "\n![TTFAB](charts/ttfab.png)\n", "### Latency budget (median speculative turn)\n", md_stages(tt), "\n![waterfall](charts/waterfall.png)\n"]
    if bi:
        chart_bargein(bi, charts / "bargein.png", be)
        parts += ["## Barge-in (Phase 4)\n", md_bargein(bi, "Interruptions 0.6-2.5 s into the answer")]
        if be:
            parts += [md_bargein(be, "Interruptions 0.15-0.4 s into the answer (VLM still generating)")]
        parts += ["![barge-in](charts/bargein.png)\n"]
    if vd:
        parts += ["## VAD and turn segmentation (Phase 1)\n", f"Stream: {vd['stream_s']} s, {vd['utterances']} utterances. Config: `{json.dumps(vd['config'])}`\n", md_vad(vd), ""]
    if vi:
        chart_tokens(vi, charts / "tokens.png")
        parts += ["## Visual buffering (Phase 2)\n", f"Simulated session: {vi['duration_s']:.0f} s, events {vi['events']}, {vi['turns']} user turns.\n", md_vision(vi), "\n![tokens](charts/tokens.png)\n"]
    (d / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {d / 'summary.md'} and charts in {charts}")
    refresh_docs([Path(p) for p in args.docs], headline(tt, bi, be))


if __name__ == "__main__":
    main()
