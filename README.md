# Real-time multimodal voice agent

A voice assistant that **sees through your webcam and talks back**. Webcam video and microphone audio stream in over a WebSocket. The agent detects when you finish speaking, decides which video frames matter, asks a vision-language model, and streams synthesized speech back chunk by chunk. You can interrupt it mid-sentence.

Everything runs **locally on one laptop GPU** (RTX 3050 Laptop, 6 GB) with open models: Silero VAD, a streaming NeMo FastConformer transducer (sherpa-onnx), Qwen3-VL-2B-Instruct, and Piper TTS. No cloud APIs.

| what (measured on the live system, real time, client clock) | result |
|---|---|
| **Time to first audio byte** after the user stops speaking, <!--m:turns-->39<!--/m--> turns | **p50 <!--m:p50-->437<!--/m--> ms**, p90 <!--m:p90-->495<!--/m--> ms, <!--m:under-->35/39<!--/m--> < 500 ms |
| same without the two main optimisations (KV warm-up + speculative endpointing) | p50 <!--m:base_p50-->1078<!--/m--> ms |
| **Barge-in**: user starts talking → agent audio stops | **<!--m:all_within-->28/28<!--/m--> within 150 ms**, p50 <!--m:all_p50-->77<!--/m--> ms, max <!--m:all_max-->106<!--/m--> ms. <!--m:all_late-->0<!--/m--> audio packets leaked after the interrupt, <!--m:all_false-->0/8<!--/m--> false interrupts from noise |
| Visual-verbal accuracy (13 graded questions about the camera view × 3 rounds) | <!--m:acc-->39/39<!--/m--> |
| Vision context per turn vs. 8 sampled frames at native resolution | **~190 vs 2400 vision tokens (−92%)**. Scene changes caught 23/24, 1.7 false keyframes/min under jitter, occlusion, blur and lighting changes |

Live latency figures were measured <!--m:power-->on AC power<!--/m-->. Reproduce: `python -m bench.run_ttfab`, `bench.run_bargein`, `bench.run_vad`, `bench.run_vision`, then `bench.report`, which also rewrites the numbers quoted in this README and in REPORT.md. Full tables and charts: [docs/results/summary.md](docs/results/summary.md). The design write-up is in [REPORT.md](REPORT.md). The wire protocol is in [docs/protocol.md](docs/protocol.md).

![dashboard](docs/img/dashboard.png)

## Quick start

**Windows** (tested: Windows 11, Python 3.12, NVIDIA driver with CUDA 12.8 support):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1   # venv + pinned deps + models (~5 GB) + tests
& "$HOME\.rtma\venv\Scripts\python.exe" -m rtma               # ~30 s to "ready on http://127.0.0.1:8765"
```

**Linux / WSL**: `bash scripts/setup.sh`, then `~/.rtma/venv/bin/python -m rtma`.

**Docker** (NVIDIA Container Toolkit): `docker compose up --build`. Models download into a volume on first start.

Then open **http://127.0.0.1:8765**. Pick *Webcam + mic* and talk, or pick *Scripted simulation* to replay the benchmark conversation through the same pipeline.

No GPU? `python -m rtma --llm mock` runs the whole pipeline with a stub VLM. Alternatively point `RTMA_LLM_BACKEND=openai` at any OpenAI-compatible vision endpoint (llama.cpp server, vLLM, Ollama, hosted).

Large files (the venv, models, and benchmark media) live in `RTMA_DATA_DIR` (default `~/.rtma`), outside the repository.

## Architecture

```mermaid
flowchart LR
  subgraph Browser
    MIC[mic → AudioWorklet<br/>16 kHz PCM16, 20 ms] --> WS
    CAM[webcam → JPEG<br/>2–6 fps adaptive] --> WS
    WS((WebSocket)) --> PLAY[AudioWorklet player<br/>ring buffer, instant flush]
  end
  subgraph Server["Server (asyncio + worker threads)"]
    WS --> AQ[audio queue] --> VAD[Silero VAD<br/>turn state machine]
    VAD -->|frames| ASR[streaming ASR<br/>own thread]
    WS --> VQ[latest-wins mailbox] --> VB[visual buffer<br/>keyframes, own thread]
    VAD -->|START| WARM[KV warm-up:<br/>system+history+images]
    VAD -->|PAUSE 96 ms| SPEC[speculative reply<br/>gated]
    VAD -->|END 288 ms| GATE[open gate /<br/>or restart reply]
    VAD -->|START while agent talks| BARGE[barge-in:<br/>interrupt + cancel]
    VB --> WARM
    ASR --> SPEC
    SPEC --> VLM[Qwen3-VL-2B<br/>GPU thread, prefix KV cache,<br/>int4 MLP, CUDA graphs] --> CH[clause chunker] --> TTS[Piper TTS<br/>own thread] --> GATE --> WS
  end
```

Every stage is an independent task or thread connected by queues, events, and futures. No stage waits on a slower one unless it needs its result:

| stage | runs on | job | typical cost |
|---|---|---|---|
| transport | asyncio | binary media frames + JSON control. A priority control queue lets `interrupt` overtake queued audio | < 1 ms |
| VAD | audio task | Silero v5 per 32 ms frame, hysteresis state machine → `START / PAUSE / RESUME / END` | ~0.2 ms/frame |
| ASR | ASR thread | streaming transducer decodes *while the user speaks*. At `PAUSE`, 192 ms of synthetic silence flushes the last word | ~10 ms/frame; flush 50–110 ms |
| vision | vision thread | quality gate, shift-tolerant change detection, settling, keyframes, token-budgeted selection | ~2 ms/frame |
| VLM | GPU thread | prefix-cached prefill, then CUDA-graph decode (int4 MLP/LM head) | TTFT ~<!--m:ttft_p50-->42<!--/m--> ms warm, 14 ms/token |
| chunker → TTS | TTS thread | first clause cut early (3–6 words), then sentences. Synthesis overlaps generation and playback | ~70–90 ms first clause |
| response gate | asyncio | holds a speculative reply's audio until the end of the turn is confirmed | 0 |

### How the 500 ms budget is met

1. **KV warm-up.** At speech start, and again if the scene changes while the user speaks, the prompt prefix `[system][history][images]` is prefilled into the VLM's KV cache. At end of turn, only the ~15 transcript tokens remain to be prefilled. Saves ~450–600 ms.
2. **Speculative endpointing.** At 96 ms of silence the ASR is flushed and the reply starts behind a gate. At 288 ms the turn end is confirmed and the gate opens; by then the first audio is usually ready. If the user keeps talking, the reply is discarded silently. Saves ~100–120 ms.
3. **Fast decode.** The VLM's text MLPs and LM head use int4 tinygemm, and decode steps replay a captured CUDA graph per context-length bucket: 93 → 14 ms/token on this GPU.
4. **Early first clause.** The first TTS chunk is cut at the first clause boundary after 3 words (forced at 6, never ending on "the"/"and"). Later chunks follow sentences and are synthesized while earlier audio plays.

### Barge-in

When speech starts while the agent's audio is playing (stricter threshold: p ≥ 0.6 for 2 frames):
1. A priority `interrupt` message jumps ahead of all queued output, and the interrupted turn's queued audio is dropped server-side. The browser flushes its playback buffer on receipt.
2. The LLM and TTS tasks are cancelled. The GPU decode loop stops at the next token.
3. The conversation memory keeps only the words the client reports it actually played, marked `[interrupted by the user]`.

### Visual buffering

Frames are reduced to 64×48 exposure-normalised thumbnails. A frame becomes a **keyframe** only if it differs from the last keyframe beyond the noise floor, combining a global measure and a local one over overlapping windows. Both measures are **shift-tolerant**, which cancels hand jitter. A candidate must also *settle* (camera still for 250 ms, picking the sharpest frame), so a hand passing by is discarded. Blurry and dark frames are rejected. At turn time, at most 2 images (the current view, plus the previous scene if it changed during the question) are resized to an exact **192-vision-token budget**. The server also lowers the client's capture rate to 2 fps for a static scene.

## Configuration

Every setting in [rtma/config.py](rtma/config.py) can be overridden as `RTMA_<SECTION>_<FIELD>` (environment variable or `.env`, see [.env.example](.env.example)). Examples: `RTMA_VAD_ENDPOINT_MS=400`, `RTMA_LLM_BACKEND=openai`, `RTMA_VISION_IMAGE_TOKEN_BUDGET=256`. The UI toggles (KV warm-up, speculative endpointing) are per-session overrides.

## Tests and benchmarks

```bash
python -m pytest -q                       # 24 unit + end-to-end tests (mock models, ~3 s)
python -m bench.synth                     # benchmark scenes + user utterances (Kokoro TTS voices)
python -m rtma &                          # real models
python -m bench.run_ttfab --rounds 3 --ablation-rounds 1
python -m bench.run_bargein --trials 20
python -m bench.run_vad                   # offline, Silero vs energy baseline, noise/SNR sweep
python -m bench.run_vision                # offline, keyframe recall / false keyframes / tokens
python -m bench.report                    # → docs/results/summary.md + charts; refreshes the numbers quoted here and in REPORT.md
```

The benchmark client speaks the same protocol as the browser, in real time: 20 ms audio packets and a jittery, noisy simulated camera. It measures TTFAB on its own clock, from the last sample of the user's speech to the first agent audio packet received.

## Repository layout

```
rtma/            server: config, protocol, transport (ws), dialog (session, response, context),
                 audio (vad, asr, tts), vision (features, buffer), llm (hf_local, fast_decode, openai_compat, mock)
web/             browser client (dashboard, capture/playback AudioWorklets, scripted simulation)
bench/           benchmark data generation, clients, benchmarks, report
tests/           unit + end-to-end tests (mock engines)
docs/            protocol, benchmark results
scripts/         setup + model download
```

## Limitations

- English only (ASR model and voices). Semantic turn-taking is limited to a hesitation-word rule; a very long thinking pause mid-sentence still ends the turn after 288 ms.
- The 2B VLM is small: it miscounts in some contexts (3 squares → "4") and occasionally confuses referents. A larger VLM, given more VRAM, drops in via the same backends.
- Echo handling relies on the browser's echo cancellation plus stricter barge-in thresholds. There is no server-side AEC. Measured (`bench.run_vad`): with the agent's voice leaking in at −50 dB, real interruptions were all detected, but the echo alone caused 3.6 false barge-ins per minute of agent speech. From −40 dB up (a loudspeaker without echo cancellation), echo triggers false barge-ins. **Use headphones, or keep the browser's echo cancellation on.**
- The Docker files follow the tested setup but were not built on the development machine (no Docker daemon available there).
