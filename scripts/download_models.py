"""Download every model the agent needs into $RTMA_DATA_DIR/models (default ~/.rtma).

Idempotent: files that already exist with the expected size are skipped.
Standard library only, so it runs before anything else is installed.

    python scripts/download_models.py               # runtime models (~4.9 GB)
    python scripts/download_models.py --bench       # + Kokoro (benchmark user voices)
    python scripts/download_models.py --gguf        # + GGUF for the llama.cpp backend

Models (all permissively licensed):
  VAD  Silero VAD v5 (ONNX)                                        MIT
  ASR  NeMo FastConformer streaming transducer, 80 ms, int8         CC-BY-4.0
       (sherpa-onnx export)
  TTS  Piper en_US-lessac-medium                                    MIT (voice: CC-BY / see card)
  VLM  Qwen3-VL-2B-Instruct (safetensors)                           Apache-2.0
  opt  Kokoro v1.0 int8 (bench only), Qwen3-VL-2B GGUF Q8_0 + mmproj
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
GH = "https://github.com"

RUNTIME = [
    ("vad/silero_vad.onnx", f"{GH}/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"),
    ("tts/en_US-lessac-medium.onnx", f"{HF}/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx"),
    ("tts/en_US-lessac-medium.onnx.json", f"{HF}/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"),
]
ASR_NAME = "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8"
ASR_URL = f"{GH}/k2-fsa/sherpa-onnx/releases/download/asr-models/{ASR_NAME}.tar.bz2"
VLM_REPO = "Qwen/Qwen3-VL-2B-Instruct"
VLM_FILES = [
    "config.json",
    "generation_config.json",
    "chat_template.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "model.safetensors",
]
BENCH = [
    ("tts/kokoro-v1.0.int8.onnx", f"{GH}/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx"),
    ("tts/voices-v1.0.bin", f"{GH}/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"),
]
GGUF = [
    ("vlm/Qwen3-VL-2B-Instruct-Q8_0.gguf", f"{HF}/ggml-org/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3-VL-2B-Instruct-Q8_0.gguf"),
    ("vlm/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf", f"{HF}/ggml-org/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3-VL-2B-Instruct-Q8_0.gguf"),
]


def fetch(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "rtma-setup/1.0"})
    token = os.environ.get("HF_TOKEN")
    if token and url.startswith(HF):
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as r:
        total = int(r.headers.get("Content-Length") or 0)
        if dest.exists() and total and dest.stat().st_size == total:
            print(f"  ok      {dest.name}")
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        done, t0, last = 0, time.time(), 0.0
        with open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if time.time() - last > 1.0 or done == total:
                    last = time.time()
                    pct = f"{100 * done / total:5.1f}%" if total else ""
                    rate = done / max(1e-6, time.time() - t0) / 1e6
                    sys.stdout.write(f"\r  get     {dest.name:<48} {done / 1e6:8.1f} MB {pct} {rate:6.1f} MB/s")
                    sys.stdout.flush()
        tmp.replace(dest)
        print()


def ensure(rel: str, url: str, root: Path) -> None:
    dest = root / rel
    if dest.exists() and dest.stat().st_size > 0 and not rel.endswith(".safetensors"):
        print(f"  ok      {rel}")
        return
    fetch(url, dest)


def ensure_asr(root: Path) -> None:
    d = root / "asr" / ASR_NAME
    if (d / "tokens.txt").exists():
        print(f"  ok      asr/{ASR_NAME}")
        return
    arc = root / "asr" / f"{ASR_NAME}.tar.bz2"
    fetch(ASR_URL, arc)
    with tarfile.open(arc) as tf:
        tf.extractall(root / "asr", filter="data")
    arc.unlink()
    for junk in ("test_wavs",):
        shutil.rmtree(d / junk, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", action="store_true", help="also Kokoro TTS (benchmark user voices)")
    ap.add_argument("--gguf", action="store_true", help="also the GGUF model for the llama.cpp backend")
    ap.add_argument("--no-vlm", action="store_true", help="skip the 4.3 GB VLM (e.g. for the mock LLM)")
    args = ap.parse_args()
    root = Path(os.environ.get("RTMA_DATA_DIR", Path.home() / ".rtma")).expanduser() / "models"
    print(f"models -> {root}")
    for rel, url in RUNTIME:
        ensure(rel, url, root)
    ensure_asr(root)
    if not args.no_vlm:
        for f in VLM_FILES:
            ensure(f"hf/Qwen3-VL-2B-Instruct/{f}", f"{HF}/{VLM_REPO}/resolve/main/{f}", root)
    if args.bench:
        for rel, url in BENCH:
            ensure(rel, url, root)
    if args.gguf:
        for rel, url in GGUF:
            ensure(rel, url, root)
    print("done")


if __name__ == "__main__":
    main()
