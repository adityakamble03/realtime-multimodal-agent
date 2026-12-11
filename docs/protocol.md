# Wire protocol

One WebSocket per client at `ws://<host>:8765/ws`. Media travels in **binary** frames with a fixed 16-byte little-endian header. Everything else is **JSON text** frames with a `type` field. The browser client (`web/app.js`), the benchmark client (`bench/client.py`) and the server (`rtma/protocol.py`, `rtma/transport/ws.py`) all implement this protocol.

## Binary frames

| kind | dir | header (`struct`) | fields | payload |
|---|---|---|---|---|
| `0x01` AUDIO_IN | C→S | `<B B H I d` | kind, flags, reserved, seq, t_client_ms | mono PCM16 @ 16 kHz, any length. The browser sends 20 ms = 320 samples; the server re-frames to 32 ms |
| `0x02` VIDEO_IN | C→S | `<B B H I d` | kind, flags, reserved, seq, t_client_ms | one JPEG (browser: ≤ 640 px, quality 0.75) |
| `0x11` AUDIO_OUT | S→C | `<B B H I I I` | kind, flags (bit0 = first chunk of turn), turn, seq, sample_rate, n_samples | mono PCM16 at `sample_rate` (Piper: 22050 Hz) |

The server conceals sequence gaps in `seq` (AUDIO_IN) with silence, so the VAD and ASR timelines stay sample-accurate under packet loss. Malformed frames get an `error` message and are dropped; the connection stays up. Frames larger than `RTMA_SERVER_MAX_MESSAGE_BYTES` are rejected.

## Handshake

```jsonc
// C→S: the first frame must be a hello (within 10 s)
{"type": "hello", "session_id": "optional, to resume", "client": "browser",
 "overrides": {"warmup": true, "speculative": true}}   // whitelisted per-session switches

// S→C
{"type": "ready", "session_id": "3f2c...", "resumed": false, "history": [],
 "audio_in": {"sample_rate": 16000, "format": "pcm16"},
 "audio_out": {"sample_rate": 22050, "format": "pcm16"},
 "video": {"fps": 6, "max_side": 640}, "llm": "hf:Qwen3-VL-2B-Instruct",
 "flags": {"warmup": true, "speculative": true}, "t_server": 1234.5}
```

When the socket drops, the conversation context is parked for `RTMA_SERVER_RESUME_TTL_S` (120 s). A client that reconnects with the same `session_id` gets `resumed: true` and the history.

Per-session overrides are limited to `warmup`, `speculative`, `max_images_per_turn`, `image_token_budget`, `pause_ms` and `endpoint_ms`.

## Client → server control

| type | fields | purpose |
|---|---|---|
| `ping` | `t` (client ms) | clock sync + liveness, every 2 s. The server answers `pong` |
| `playback` | `turn`, `state` (`playing` / `ended` / `stopped`), `played_ms`, `flush_ms`? | Where playback is. The server uses it to know whether the agent is audible (stricter barge-in thresholds) and, after a barge-in, to truncate the remembered reply to what was actually heard |
| `status` | – | ask for session stats (vision, ASR, metrics). The server answers `status` |
| `reset` | – | clear the conversation history. The server answers `reset_ok` |

## Server → client events

| type | fields | meaning |
|---|---|---|
| `vad` | `state` (`speech` / `silence`), `turn`, `barge_in`? | user turn opened / closed |
| `user_partial` | `turn`, `text` | streaming transcript while the user talks |
| `user_final` | `turn`, `text`, `ignored`? | final transcript at end of turn (`ignored`: noise, no reply) |
| `agent_chunk` | `turn`, `seq`, `text`, `audio_ms` | text of the audio chunk that follows (sent just before its AUDIO_OUT frame) |
| `interrupt` | `turn`, `t_server` | **priority**: stop playing `turn` now and flush buffered audio. It jumps ahead of everything queued. All queued audio and `agent_chunk`s of that turn are dropped server-side |
| `barge_in` | detect / cancel timings, `heard_text` | barge-in metrics |
| `turn_metrics` | timeline, breakdown, tokens, `ttfab_ms`, `ttfab_user_ms`, … | per-turn latency profile (also appended to `runs/<session>.jsonl`) |
| `keyframe` | `id`, `reason`, `change`, `sharpness`, `jpeg_b64` (160 px preview), `stats` | the visual buffer committed a keyframe |
| `video_config` | `fps` | adaptive capture rate: 2 fps for a static scene, 6 fps while the user talks or the scene moves |
| `level` | `vad`, `speaking` | 10 Hz meter for the UI |
| `pong` | `t`, `t_server` | clock sync reply |
| `error` | `error` | non-fatal protocol error |

## Ordering and back-pressure

- The server's single writer task drains, in order: the control queue, then the audio queue. An `interrupt` is put at the front of the control queue, and the interrupted turn's pending audio and text are removed. So no audio of an interrupted turn is ever sent after the interrupt; `bench/run_bargein.py` checks this.
- Inbound audio uses a bounded queue (`RTMA_SERVER_MAX_AUDIO_QUEUE`) that drops the oldest frames on overflow. Inbound video uses a single-slot mailbox (latest wins): a slow vision step drops stale frames and never delays audio.
