# Report: real-time multimodal voice agent

This report covers what was built, how it works, how it was measured, and what did and did not work. All numbers come from benchmarks in `bench/` against the live system: real models, real time, the same WebSocket protocol as the browser. Raw data, tables and charts are in [docs/results/](docs/results/summary.md).

**Test machine:** Windows 11 laptop, Ryzen 7 7840HS (8 cores), 15 GB RAM, **RTX 3050 Laptop GPU with 6 GB VRAM**. Everything runs locally. There are no cloud APIs. The live benchmarks (TTFAB, barge-in) ran <!--m:power-->on AC power<!--/m-->. Power matters on a laptop: on battery, Windows throttles the CPU, and the CPU-bound stages (ASR flush, TTS) slow down by tens of milliseconds. The same build on battery measured TTFAB p50 488 ms (p90 555 ms, 23/39 turns under 500 ms) against the AC figures below.

## 1. Results against the requirements

| requirement | result | how it was measured |
|---|---|---|
| Ingest webcam video + mic audio over WebSockets | browser client and benchmark client stream 16 kHz PCM (20 ms packets) and JPEG frames (2–6 fps, adaptive) over one WebSocket | [docs/protocol.md](docs/protocol.md), 4 end-to-end tests (incl. packet loss, malformed frames, resume) |
| Downsample video, extract the critical visual information without flooding the context | keyframes only on semantic change: **23/24 changes caught**, **1.7 false keyframes/min** under jitter, noise, hand occlusions, blur, lighting steps and a covered lens. ≤ 2 images, **190 vision tokens per turn (−92% vs. 8 frames at 1 fps)** | `bench/run_vision.py` (3-min simulated session with ground truth) |
| Maintain conversational context | text history (token-budgeted, 8 turns). Interrupted replies are truncated to what was actually heard. "*And what colour are they?*" resolves to the squares from the previous turn | scripted conversation, `q_count_ctx` correct in all rounds |
| Stream audio chunk by chunk | clause-level chunks. The first is cut after 3–6 words; synthesis overlaps generation and playback | per-turn timelines |
| **TTFAB < 500 ms** from the end of the user's utterance | **p50 <!--m:p50-->437<!--/m--> ms, p90 <!--m:p90-->495<!--/m--> ms, <!--m:under-->35/39<!--/m--> turns < 500 ms** (client clock, 3 rounds × 13 turns). Without the optimisations: p50 <!--m:base_p50-->1078<!--/m--> ms | `bench/run_ttfab.py` |
| Visual-verbal accuracy | **<!--m:acc-->39/39<!--/m-->** graded answers correct (12 questions about the camera view + 1 barge-in follow-up, × 3 rounds) | keyword grading of each answer |
| **Barge-in: cancel generation and playback within 150 ms** | **<!--m:all_within-->28/28<!--/m--> trials within 150 ms**: user onset → agent silenced p50 <!--m:all_p50-->77<!--/m--> ms, max <!--m:all_max-->106<!--/m--> ms. Server-side cancel of the LLM and TTS tasks ≤ <!--m:cancel_max-->3.4<!--/m--> ms. GPU decode loop halts <!--m:halt_p50-->11<!--/m--> ms after detection. <!--m:all_late-->0<!--/m--> audio packets leak after the interrupt. <!--m:all_false-->0/8<!--/m--> false interrupts from noise | `bench/run_bargein.py` |

## 2. Architecture

```
browser ──WebSocket──► transport ──► audio queue ──► [VAD + turn state machine] ──► [ASR thread]
   ▲                       │                              │ START/PAUSE/RESUME/END
   │                       └──► video mailbox ──► [vision thread: visual buffer]
   │                                                      │
   │                       session orchestrator ◄─────────┘ (asyncio, one per client)
   │                         │ warm-up / speculative reply / barge-in
   │                         ▼
   └── priority writer ◄── response gate ◄── [TTS thread] ◄── clause chunker ◄── [GPU thread: VLM]
```

- **Event-driven and decoupled.** Each stage is an asyncio task or a dedicated worker thread (`SerialExecutor`). Stages talk through bounded queues, a latest-wins mailbox, futures and gates. A slow stage never blocks a faster one: video frames that arrive while the vision thread is busy are dropped (keeping only the newest), and audio never waits for vision.
- **One orchestrator per session** (`rtma/dialog/session.py`) owns the turn-taking state machine. The VAD emits `START` (user speaks), `PAUSE` (96 ms silence), `RESUME`, `END` (288 ms silence). The orchestrator reacts:
  - `START` → barge-in if the agent is audible. Then KV warm-up with the current images.
  - `PAUSE` → flush ASR, start a speculative reply behind a closed gate.
  - `RESUME` → discard the speculative reply.
  - `END` → if the transcript is unchanged, open the gate; otherwise start a fresh reply.
- **A response pipeline** (`rtma/dialog/response.py`) is a self-contained, cancellable unit: VLM token stream → clause chunker → TTS → gate → transport. Cancelling it cancels both tasks and stops the GPU loop at the next token.
- **The transport** has a single writer with a control queue ahead of the audio queue. `interrupt` is put at the head and the interrupted turn's queued audio is dropped, so stopping playback never waits behind buffered audio.
- **Pluggable engines** behind small protocols: VAD (Silero / energy), ASR (sherpa-onnx / mock), TTS (Piper / Kokoro / mock), VLM (in-process HF / any OpenAI-compatible endpoint / mock). All tests run on the mocks in ~3 s.

## 3. Phase 1: streaming ingestion and VAD

**Transport.** Binary frames carry a 16-byte header (kind, flags, seq, client timestamp) followed by PCM16 or JPEG. The server rebuilds a sample-accurate audio timeline: sequence gaps from lost packets are concealed with silence, so VAD timestamps stay true. The server also re-frames to 32 ms. Sessions survive reconnects: the context is parked for 120 s and restored with the same `session_id`. Malformed or oversized frames produce an error message, not a disconnect. Clock sync uses ping/pong.

**VAD.** Silero v5 (ONNX, 1 thread, 0.25 ms per 32 ms frame) feeds a hysteresis state machine (on 0.5 / off 0.35, 2-frame onset confirmation). Utterances under 160 ms are treated as noise. While the agent is audible, a stricter rule applies (p ≥ 0.6) to reject echo.

**ASR.** A NeMo FastConformer streaming transducer (80 ms chunks, int8, sherpa-onnx) decodes *while the user speaks*, ~10 ms per 32 ms frame, so the transcript is nearly complete when they stop. One finding: the transducer only emits the last word after ~250–300 ms of right context, which is more than the 96 ms of silence at `PAUSE`. Without help, the transcript at `PAUSE` lacked its last word in 13 of 25 pauses ("*how many squares are*"). The fix: at `PAUSE`, push **192 ms of synthetic silence** through the recogniser, which makes the transcript final ~50 ms later instead of waiting for real silence. Real trailing audio is then held back while paused and replayed if the user resumes. With pause = 96 ms and pad = 192 ms, the final-pause transcript equalled the offline full-context transcript in 13/14 utterances (the 14th differs only by a lead-in artefact). Mean WER over the benchmark utterances: <!--m:wer-->0.027<!--/m-->.

**Hesitation-aware endpointing.** If the transcript at a pause ends in a word that almost never ends an utterance ("and", "the", "my", "um" …), the end-of-turn silence is extended by 500 ms instead of speculating.

**VAD benchmark** (`bench/run_vad.py`: 85 s stream, 22 utterances, white/pink/babble/keyboard-click noise at 20/10/5 dB SNR, energy detector as baseline):

| | Silero (ours) | energy baseline |
|---|---|---|
| turn recall, all 13 conditions | 22/22 in every condition | 17–22/22 |
| false turns / min | 0 except babble (≤ 2.8) | up to 12.8 (keyboard clicks) |
| frame F1, clean / white 5 dB / pink 5 dB | 0.96 / 0.92 / 0.93 | 0.95 / 0.26 / 0.53 |
| onset detection after true onset (p50, clean) | 72 ms | 10 ms |
| PAUSE / END after true offset (p50, clean) | 148 / 340 ms | 205 / 397 ms |

**Echo.** Silero is nearly level-invariant: it detects the agent's own voice leaking into the microphone. The test uses 99 s of agent speech (6 Piper takes, cached so that reruns are identical). With the leak at −50 dB re. the user (typical after browser echo cancellation), every real interruption is still detected (8/8, p50 67 ms), but the echo alone triggers 3.6 false barge-ins per minute of agent speech. From −40 dB up (a loudspeaker without echo cancellation), the echo opens turns on its own (~12/min) and masks most real interruptions. The browser client therefore enables WebRTC echo cancellation, and live use needs it or headphones. A reference-aware echo gate, using the known playback signal, is the natural next step (§8).

## 4. Phase 2: dynamic visual buffering and token optimisation

Per frame, on a 64×48 grayscale, exposure-normalised thumbnail (~2.2 ms per frame including JPEG draft-mode decode):

1. **Quality gate.** Drop dark frames, and frames much blurrier than the current view (motion blur, autofocus). Blur is judged relative to the sharpest frame *of the new view* during a change, so a plain scene after a detailed one is not mistaken for blur.
2. **Change detection against the last keyframe** (not the previous frame, so slow drifts accumulate). The score combines global mean-absolute-difference (whole-scene change) with the maximum over overlapping 8×8 windows (an object appearing in one region). Both are **shift-tolerant**: the per-pixel minimum difference over ±1 thumbnail-pixel shifts cancels hand jitter.
3. **Settling.** A change opens a candidate window. It commits once the camera is still for 250 ms (or after 700 ms), with the sharpest frame. A change that reverts (a hand passing) is discarded.
4. **Refresh/upgrade.** A static scene is refreshed after 6 s if it drifted. A much sharper view of the same scene replaces the keyframe.
5. **Turn selection.** The current view, plus the previous scene *only if the view changed during or just before the question*. Each image is resized to an exact vision-token budget (Qwen3-VL: 32 px per token; 192 tokens total).
6. **Adaptive capture rate.** The server tells the client to drop to 2 fps for a static scene and go back to 6 fps when the user talks or the scene moves.

Calibration showed why shift tolerance matters. Under the simulated hand jitter, same-scene scores reached **1.94× the threshold** with a plain difference: every frame looked like a change. With the shift-tolerant difference, the maximum is 0.92× while different scenes stay ≥ 2.17×. A 100 px object added to the scene is detected in 8/10 test scenes (1/10 with a fixed 4×4 grid).

**Vision benchmark** (`bench/run_vision.py`: 180 s, 24 scored ground-truth changes (scene switches and objects put down); 8 hand occlusions, 5 lighting steps, 10 blur bursts, 3 lens-covered periods as distractors; 17 user turns):

| selector | changes caught (≤ 1.5 s) | false keyframes / min | frames processed | vision tokens / turn | turn image up to date |
|---|---|---|---|---|---|
| **ours** | **23/24** | **1.7** | 1081 | 190 | 17/17 |
| ours + adaptive fps | 23/24 | 1.0 | 679 (−37%) | 190 | 17/17 |
| ours without shift tolerance | 24/24 | 16.3 | 1081 | | |
| naive frame difference | 15/24 | 10.3 | 1080 | | |
| fixed 1 fps sampling | 24/24 | 48.7 (every sample) | | 2400 (8 frames) | |

Keyframe latency (p50 ~0.8 s) is mostly deliberate settling. The *turn* never waits for it: selection uses the newest sharp frame when the view has changed but no keyframe is committed yet, which is why every turn got an up-to-date image.

## 5. Phase 3: pipelined streaming inference (VLM + TTS)

**Models.** The VLM is Qwen3-VL-2B-Instruct, chosen as the strongest open VLM that fits next to everything else in 6 GB. TTS is Piper `en_US-lessac-medium` (~70 ms per short clause on CPU), chosen over Kokoro (~1.1 s on this CPU).

The TTFAB budget is spent like this (median speculative turn, ms after the user stopped speaking; see [summary.md](docs/results/summary.md#latency-budget-median-speculative-turn)):

<!--m:stages-->

| stage | starts (ms) | ends (ms) | duration (ms) |
|---|---|---|---|
| VAD tail + network | 0 | 68 | 68 |
| pause detection (96 ms silence) | 68 | 168 | 100 |
| ASR flush | 168 | 233 | 65 |
| VLM first token | 233 | 280 | 47 |
| first clause | 280 | 360 | 80 |
| TTS first clause | 360 | 435 | 75 |

<!--/m-->

The optimisations, in order of impact (ablation: same conversation, same server, switches per session):

| configuration | TTFAB p50 | p90 | < 500 ms |
|---|---|---|---|
| **full** | **<!--m:p50-->437<!--/m-->** | <!--m:p90-->495<!--/m--> | <!--m:under-->35/39<!--/m--> |
| without speculative endpointing | <!--m:ns_p50-->557<!--/m--> | <!--m:ns_p90-->677<!--/m--> | <!--m:ns_under-->0/13<!--/m--> |
| without KV warm-up | <!--m:nw_p50-->903<!--/m--> | <!--m:nw_p90-->1066<!--/m--> | <!--m:nw_under-->3/13<!--/m--> |
| neither | <!--m:base_p50-->1078<!--/m--> | <!--m:base_p90-->1195<!--/m--> | <!--m:base_under-->0/13<!--/m--> |

1. **Prefix KV cache + warm-up while the user talks** (≈ −450 to −600 ms across runs). The prompt is ordered `[system][history][images][transcript]`. When speech starts, and again if a new scene is committed mid-utterance, everything but the transcript is prefilled. The cache is keyed by token ids plus image digests, and a longest-common-prefix match never splits an image. At end of turn only ~15 transcript tokens are new: the VLM's first token comes **<!--m:ttft_p50-->42<!--/m--> ms** (p50) after the request instead of ~500–600 ms. The images prefilled during warm-up are *pinned*: the reply reuses them while the camera still shows the same view (change score ≤ 1), so the cache hits. Before the shift-tolerant change score, jitter made pinned images look stale and cut the cache hit to ~250/450 tokens.
2. **Fast decode** (93 → 14 ms per token on this GPU). The text model's MLPs and LM head use int4 weights (tinygemm, group size 32; attention stays bf16). Each decode step replays a CUDA graph captured per context bucket (512/1024/2048), with grouped-query attention as two bf16 matmuls; PyTorch SDPA fell back to its slow math kernel with masks + GQA. Short text suffixes are prefilled with a graph-captured 32-token chunk. Greedy outputs are identical to the bf16 reference on the probe questions. Quantising in 8192-row chunks keeps peak VRAM at 4.4 GB (6.7 GB in one shot).
3. **Speculative endpointing** (≈ −100 to −120 ms). The reply starts at `PAUSE` (96 ms of silence) and its audio is held at a gate until `END` (288 ms) confirms the turn. Speculative hits: <!--m:spec_hits-->39/39<!--/m--> full-config turns; discarded speculations (the user went on talking) cost nothing audible.
4. **Early first clause + overlapped synthesis.** The chunker cuts the first TTS chunk at the first clause boundary after 3 words, or forces a cut at 6 words. It never ends a chunk on "the/and/is", carrying such words into the next chunk. Later chunks follow sentences and are synthesised while earlier audio plays.
5. **Platform details.** 1 ms Windows timer resolution (default 15.6 ms rounds every asyncio sleep). The vision thread is kept off the audio path.

**Accuracy.** <!--m:acc-->39/39<!--/m--> graded answers correct in the full configuration (keyword grading against the scene ground truth). The 2B VLM has two known failure modes, seen across all benchmark runs. First, it sometimes answers "4 squares" for three squares *in this conversation context*: the same frame without that history is counted correctly 9/9 times, and a larger image budget (300 tokens) did not fix it. Second, after a description of a mug is interrupted, "*what colour is it*" is sometimes answered with the background colour. Both are model limits, not pipeline errors: a larger VLM drops in through the same backends.

## 6. Phase 4: barge-in and final optimisation

**Mechanism.** A barge-in is a VAD `START` while the agent is audible. "Audible" means the client reports playback, or audio is still in flight. Then:
1. A priority `interrupt` goes out ahead of all queued output, and the turn's queued audio is dropped server-side. The browser flushes its AudioWorklet ring buffer on receipt.
2. The pipeline is cancelled: the LLM and TTS tasks stop, and the GPU loop stops at its next token boundary.
3. The context keeps only what the client says it actually played, as `"<heard words>... [interrupted by the user]"`. A race where the client's "stopped" report overtook the bookkeeping was found and fixed.
4. The new utterance becomes a normal turn with its own warm-up and speculation.

**Results** (`bench/run_bargein.py`, 5 different interruption phrases):

| | late interruptions (0.6–2.5 s into the answer, <!--m:bi_n-->20<!--/m--> trials) | early interruptions (0.15–0.4 s, VLM still generating, <!--m:be_n-->8<!--/m--> trials) |
|---|---|---|
| user onset → agent silenced (client clock) | p50 <!--m:bi_p50-->77<!--/m-->, max <!--m:bi_max-->106<!--/m--> ms | p50 <!--m:be_p50-->78<!--/m-->, max <!--m:be_max-->104<!--/m--> ms |
| VAD confirmation | 64 ms (2 frames) | 64 ms |
| cancel LLM + TTS tasks | <!--m:bi_cancel-->p50 0.1, max 0.9 ms<!--/m--> | <!--m:be_cancel-->p50 0.4, max 3.4 ms<!--/m--> |
| GPU decode loop halted after detection | p50 <!--m:bi_halt-->12<!--/m--> ms (when still generating) | p50 <!--m:be_halt-->11<!--/m--> ms |
| audio packets of the old turn after the interrupt | <!--m:bi_late-->0<!--/m--> | <!--m:be_late-->0<!--/m--> |
| TTFAB of the reply to the interruption | p50 <!--m:bi_ttfab-->476<!--/m--> ms | p50 <!--m:be_ttfab-->485<!--/m--> ms |
| false interrupts from keyboard clicks / knocks | <!--m:bi_false-->0/6<!--/m--> | <!--m:be_false-->0/2<!--/m--> |

### What was tried and measured along the way

| change | effect |
|---|---|
| int4 MLP/LM head + CUDA graphs + matmul GQA | decode 93 → 42 → **14 ms/token** |
| chunked int4 packing | peak VRAM 6.7 → 4.4 GB |
| shift-tolerant change score | warm-up cache hits ~55% → ~97% of the prompt. False keyframes 17.7 → 1.7/min |
| ASR flush at pause (192 ms synthetic silence) | last word present at the pause: 12/25 → final transcript. Speculation now survives to END in 39/39 turns |
| pause 160 → 96 ms | −64 ms median, 3 more spurious pauses per 18 utterances (harmless) |
| previous-scene image only for changes during the question | fewer, larger images. Removed answers mixing two scenes |
| blur gate relative to the new view | scene-change recall 20/25 → 23/24 |
| END deferred while a resume is pending (bug found by the TTFAB run) | speech restarting exactly on the 288 ms endpoint frame used to split the question into two turns and fake a barge-in (1 in 117 turns). Now it resumes the same turn. Regression test added |
| capping Piper's ONNX threads (contention theory) | **worse**: 71 ms default vs 94–128 ms with 2–4 threads. Kept the default |
| more ASR threads | 50 → 45 ms flush, not worth the cores |
| speculating on the pre-flush transcript | rejected: only 12/25 pause transcripts were already final |
| 300-token image budget | no accuracy gain, one new hallucination. Kept 192 |
| GPU keep-alive during speech (clock ramp) | inconclusive on this laptop, not shipped. Only the first turn of a session shows a slower GPU |

## 7. Code quality, profiling and reproducibility

- **Profiling built in.** Every turn records a timeline (pause, ASR flush, VLM request / first token, first clause, TTS, gate, first audio) plus tokens and cache hits. It goes to the dashboard waterfall, to the `turn_metrics` message and to `runs/<session>.jsonl`.
- **Tests.** 24 tests (`pytest`, ~3 s) cover protocol, VAD state machine, framing, chunker, token budget, visual buffer, context truncation, overrides, and end-to-end WebSocket sessions with mock engines: speculative turn, barge-in, resume, malformed frames, packet loss.
- **Reproducibility.** Pinned `requirements.txt`, a stdlib-only model downloader, one-shot setup scripts, a Dockerfile and compose file (GPU, optional llama.cpp service). Greedy decoding and seeded generators. The benchmark data (scenes, utterances via Kokoro voices) is generated by `bench/synth.py`. `bench/report.py` rebuilds every table and chart from JSON.
- **Configuration.** Every knob is an env var (`RTMA_<SECTION>_<FIELD>`). The ablation switches are per-session overrides, so one server process serves A/B runs.

## 8. Limitations and next steps

- **Echo:** live use depends on browser echo cancellation or headphones (§3). Next: a reference-aware gate that compares the microphone against the known playback signal.
- **Turn-taking** is silence-based plus a hesitation rule. A semantic end-of-turn model would allow shorter silences for complete questions and longer ones mid-thought.
- **Model size:** the 2B VLM has the counting/referent errors above. Qwen3-VL-4B/8B, or a server GPU behind the OpenAI-compatible backend, would raise accuracy; the latency design carries over.
- **Docker** files mirror the tested environment but could not be built on the development machine (no Docker daemon). The llama.cpp backend is implemented, but its local binary was not run here.
- English only. Single GPU, one active conversation at a time per GPU (sessions are isolated, but the GPU executor is shared).
