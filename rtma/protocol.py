"""Wire protocol shared by the browser client, the benchmark client and the server.

Binary WebSocket frames carry media and start with a fixed 16-byte little-endian
header (so the int16 payload that follows stays 2-byte aligned):

Client -> server
    AUDIO_IN  ``<B B H I d``  kind, flags, reserved, seq, t_client_ms
              payload: mono PCM16 @ 16 kHz (any length; the server re-frames)
    VIDEO_IN  ``<B B H I d``  kind, flags, reserved, seq, t_client_ms
              payload: one JPEG image

Server -> client
    AUDIO_OUT ``<B B H I I I``  kind, flags, turn, seq, sample_rate, n_samples
              payload: mono PCM16 at ``sample_rate``; flags bit0 = first chunk of turn

Everything else (handshake, transcripts, events, metrics, clock sync) is JSON
text frames with a ``type`` field. See ``docs/protocol.md`` for the full list.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

AUDIO_IN = 0x01
VIDEO_IN = 0x02
AUDIO_OUT = 0x11

FLAG_FIRST = 0x01

_IN = struct.Struct("<BBHId")
_OUT = struct.Struct("<BBHIII")
HEADER_BYTES = 16
assert _IN.size == HEADER_BYTES and _OUT.size == HEADER_BYTES


class ProtocolError(ValueError):
    pass


@dataclass(slots=True)
class MediaIn:
    kind: int
    flags: int
    seq: int
    t_client_ms: float
    payload: memoryview


def pack_in(kind: int, seq: int, t_client_ms: float, payload: bytes, flags: int = 0) -> bytes:
    return _IN.pack(kind, flags, 0, seq & 0xFFFFFFFF, t_client_ms) + payload


def unpack_in(data: bytes | bytearray | memoryview) -> MediaIn:
    if len(data) < HEADER_BYTES:
        raise ProtocolError(f"frame too short ({len(data)} bytes)")
    kind, flags, _, seq, t = _IN.unpack_from(data, 0)
    if kind not in (AUDIO_IN, VIDEO_IN):
        raise ProtocolError(f"unknown media kind 0x{kind:02x}")
    payload = memoryview(data)[HEADER_BYTES:]
    if kind == AUDIO_IN and len(payload) % 2:
        raise ProtocolError("odd-length PCM16 payload")
    return MediaIn(kind, flags, seq, t, payload)


def pack_audio_out(turn: int, seq: int, sample_rate: int, pcm16: bytes, first: bool) -> bytes:
    return _OUT.pack(AUDIO_OUT, FLAG_FIRST if first else 0, turn & 0xFFFF, seq, sample_rate, len(pcm16) // 2) + pcm16


@dataclass(slots=True)
class AudioOut:
    turn: int
    seq: int
    sample_rate: int
    first: bool
    pcm16: memoryview


def unpack_audio_out(data: bytes) -> AudioOut:
    kind, flags, turn, seq, sr, n = _OUT.unpack_from(data, 0)
    if kind != AUDIO_OUT:
        raise ProtocolError("not an AUDIO_OUT frame")
    pcm = memoryview(data)[HEADER_BYTES : HEADER_BYTES + 2 * n]
    return AudioOut(turn, seq, sr, bool(flags & FLAG_FIRST), pcm)
