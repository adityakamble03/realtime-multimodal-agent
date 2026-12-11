"""Runtime configuration.

Every setting can be overridden with an environment variable named
``RTMA_<SECTION>_<FIELD>`` (e.g. ``RTMA_VAD_ENDPOINT_MS=300``) or from a ``.env``
file in the working directory. Per-session overrides for the ablation switches
(warm-up, speculative endpointing, image budget) can also be sent by the client
in its ``hello`` message, which is how the benchmarks run A/B comparisons
against a single server process.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # optional dependency, only used to read a local .env file
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass


def _data_dir() -> Path:
    return Path(os.environ.get("RTMA_DATA_DIR", Path.home() / ".rtma")).expanduser()


@dataclass
class ServerCfg:
    host: str = "127.0.0.1"
    port: int = 8765
    # Seconds a disconnected session's conversation context is kept for resume.
    resume_ttl_s: float = 120.0
    # Inbound audio queue bound (frames). Overflow drops the oldest frame.
    max_audio_queue: int = 400
    max_message_bytes: int = 2_000_000
    heartbeat_timeout_s: float = 15.0
    log_level: str = "INFO"
    runs_dir: str = "runs"


@dataclass
class VadCfg:
    model: str = "models/vad/silero_vad.onnx"
    sample_rate: int = 16000
    frame_samples: int = 512  # 32 ms @ 16 kHz (Silero v5 native window)
    threshold_on: float = 0.5
    threshold_off: float = 0.35
    # Consecutive speech frames needed to open a user turn (2 x 32 ms = 64 ms).
    min_speech_frames: int = 2
    # Stricter rule while the agent is talking (barge-in), to reject echo/noise.
    barge_in_threshold: float = 0.6
    barge_in_min_frames: int = 2
    # Silence that triggers a *speculative* response (audio is held back).
    pause_ms: int = 96
    # Silence that confirms end-of-turn and releases the held-back audio.
    endpoint_ms: int = 288
    # Extra silence allowed when the transcript so far ends in a hesitation
    # ("... and", "... the", "um"): the user is likely mid-sentence.
    hesitation_extra_ms: int = 500
    # Audio kept before the detected onset and fed to ASR (captures plosives).
    preroll_ms: int = 320
    # Utterances shorter than this are treated as noise.
    min_utterance_ms: int = 160


@dataclass
class AsrCfg:
    backend: str = "sherpa"  # sherpa | mock
    model_dir: str = "models/asr/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8"
    threads: int = 2
    # At a pause, this much synthetic silence is pushed through the recogniser
    # so it emits the last word now (it needs ~250-300 ms of right context),
    # instead of waiting for that much real silence. See bench/asr_tail.py.
    flush_pad_ms: int = 192


@dataclass
class TtsCfg:
    backend: str = "piper"  # piper | kokoro | mock
    piper_model: str = "models/tts/en_US-lessac-medium.onnx"
    kokoro_model: str = "models/tts/kokoro-v1.0.int8.onnx"
    kokoro_voices: str = "models/tts/voices-v1.0.bin"
    kokoro_voice: str = "af_heart"
    speed: float = 1.0
    # First chunk is flushed early (after this many words at a clause boundary,
    # or force-flushed at first_chunk_max_words) to minimise TTFAB.
    first_chunk_min_words: int = 3
    first_chunk_max_words: int = 6
    chunk_max_words: int = 24


@dataclass
class LlmCfg:
    backend: str = "hf"  # hf | openai | mock
    # hf backend (in-process transformers, prefix-KV cache)
    hf_model: str = "models/hf/Qwen3-VL-2B-Instruct"
    hf_dtype: str = "bfloat16"
    hf_quant: str = "int4"  # int4 (MLP + LM head, tinygemm) | none
    hf_fast_decode: bool = True  # CUDA-graph single-token decode
    hf_max_ctx: int = 2048
    # openai-compatible backend (llama.cpp server, Ollama, vLLM, OpenAI, Groq...)
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "qwen3-vl-2b"
    api_key: str = "none"
    # 'llamacpp' enables cache_prompt/slot pinning so warm-up requests prefill
    # the KV cache; 'generic' disables warm-up for providers without it.
    flavor: str = "llamacpp"
    max_tokens: int = 96
    temperature: float = 0.0  # greedy: deterministic, reproducible benchmarks
    warmup: bool = True
    speculative: bool = True
    history_token_budget: int = 900
    max_history_turns: int = 8
    system_prompt: str = (
        "You are a friendly real-time voice assistant that can see the user through "
        "their camera. The image(s) in the user's message are what the camera shows "
        "right now; if two images are given, the last one is the most recent. "
        "Reply in one or two short spoken sentences. Begin with the direct answer. "
        "No markdown, lists, emojis or stage directions. If something is not visible "
        "or unclear, say so briefly."
    )


@dataclass
class VisionCfg:
    # Client capture rate bounds; the server adapts within them.
    fps_idle: float = 2.0
    fps_active: float = 6.0
    # Keyframe selection (see rtma/vision/buffer.py for the algorithm).
    thumb_w: int = 64
    thumb_h: int = 48
    change_mad: float = 0.04  # global mean-abs-diff (0..1) vs last keyframe
    change_block_mad: float = 0.08  # max windowed MAD vs last keyframe (local changes)
    motion_block_mad: float = 0.09  # frame-to-frame windowed MAD above this => camera/scene moving
    settle_ms: int = 250  # wait for motion to settle before committing
    max_wait_ms: int = 700  # ... but never longer than this
    refresh_ms: int = 6000  # periodic refresh of a static scene
    refresh_mad: float = 0.015
    min_brightness: float = 0.06
    min_sharpness_ratio: float = 0.35  # vs running median sharpness
    keyframe_history: int = 12
    # Token budget for images sent to the VLM on a single turn.
    max_images_per_turn: int = 2
    image_token_budget: int = 192
    # The previous scene is added as a second image only if the view started
    # changing less than this long before the user started speaking (or while
    # they spoke), e.g. "I'm switching the picture, what colour is it now?".
    prev_scene_window_ms: int = 300
    # A frame counts as "the same view" as a pinned/key image while its change
    # score (1.0 == the keyframe threshold) stays at or below this.
    same_view_score: float = 1.0
    patch_px: int = 32  # Qwen3-VL: 16 px patches x 2x2 merge = 32 px / token
    max_side_px: int = 640
    preview_side_px: int = 160


@dataclass
class Settings:
    data_dir: Path = field(default_factory=_data_dir)
    server: ServerCfg = field(default_factory=ServerCfg)
    vad: VadCfg = field(default_factory=VadCfg)
    asr: AsrCfg = field(default_factory=AsrCfg)
    tts: TtsCfg = field(default_factory=TtsCfg)
    llm: LlmCfg = field(default_factory=LlmCfg)
    vision: VisionCfg = field(default_factory=VisionCfg)

    def path(self, rel: str) -> Path:
        p = Path(rel).expanduser()
        return p if p.is_absolute() else self.data_dir / p

    def public(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["data_dir"] = str(self.data_dir)
        d["llm"].pop("api_key", None)
        return d


def _coerce(value: str, typ: Any) -> Any:
    if typ is bool or typ == "bool":
        return value.strip().lower() in {"1", "true", "yes", "on"}
    if typ is int or typ == "int":
        return int(value)
    if typ is float or typ == "float":
        return float(value)
    return value


def load_settings() -> Settings:
    s = Settings()
    for section in ("server", "vad", "asr", "tts", "llm", "vision"):
        obj = getattr(s, section)
        for f in dataclasses.fields(obj):
            env = f"RTMA_{section.upper()}_{f.name.upper()}"
            if env in os.environ:
                setattr(obj, f.name, _coerce(os.environ[env], f.type))
    return s


# Keys a client may override per session (used by the ablation benchmarks).
SESSION_OVERRIDES = {
    "warmup": ("llm", "warmup", bool),
    "speculative": ("llm", "speculative", bool),
    "max_images_per_turn": ("vision", "max_images_per_turn", int),
    "image_token_budget": ("vision", "image_token_budget", int),
    "pause_ms": ("vad", "pause_ms", int),
    "endpoint_ms": ("vad", "endpoint_ms", int),
}


def with_overrides(s: Settings, overrides: dict[str, Any] | None) -> Settings:
    """Return a copy of ``s`` with whitelisted per-session overrides applied."""
    if not overrides:
        return s
    s2 = dataclasses.replace(
        s,
        vad=dataclasses.replace(s.vad),
        llm=dataclasses.replace(s.llm),
        vision=dataclasses.replace(s.vision),
    )
    for key, value in overrides.items():
        if key in SESSION_OVERRIDES and value is not None:
            section, name, typ = SESSION_OVERRIDES[key]
            setattr(getattr(s2, section), name, typ(value))
    return s2
