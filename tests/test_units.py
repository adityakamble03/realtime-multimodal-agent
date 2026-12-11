from __future__ import annotations

import numpy as np
from conftest import scene_jpeg

from rtma import protocol as P
from rtma.audio.tts import SpeechChunker, clean_for_speech
from rtma.audio.vad import Framer, VadStateMachine
from rtma.config import Settings, VadCfg, VisionCfg, with_overrides
from rtma.dialog.context import ConversationContext, Turn
from rtma.dialog.session import ends_in_hesitation
from rtma.vision.buffer import VisualBuffer
from rtma.vision.features import fit_to_token_budget, image_tokens


# ----------------------------------------------------------------- protocol
def test_protocol_roundtrip():
    pcm = np.arange(-100, 100, dtype=np.int16).tobytes()
    m = P.unpack_in(P.pack_in(P.AUDIO_IN, 7, 1234.5, pcm))
    assert (m.kind, m.seq, m.t_client_ms) == (P.AUDIO_IN, 7, 1234.5)
    assert bytes(m.payload) == pcm
    o = P.unpack_audio_out(P.pack_audio_out(3, 9, 22050, pcm, True))
    assert (o.turn, o.seq, o.sample_rate, o.first) == (3, 9, 22050, True)
    assert bytes(o.pcm16) == pcm


def test_protocol_rejects_garbage():
    import pytest

    with pytest.raises(P.ProtocolError):
        P.unpack_in(b"\x01\x02")
    with pytest.raises(P.ProtocolError):
        P.unpack_in(P.pack_in(0x7F, 0, 0.0, b""))
    with pytest.raises(P.ProtocolError):
        P.unpack_in(P.pack_in(P.AUDIO_IN, 0, 0.0, b"\x00\x01\x02"))


# ---------------------------------------------------------------------- VAD
def run_vad(probs, cfg=None, agent=False):
    sm = VadStateMachine(cfg or VadCfg())
    sm.agent_speaking = agent
    out = []
    for i, p in enumerate(probs):
        for e in sm.update(p, i * 32.0):
            out.append(e)
    return out


def test_vad_start_pause_end():
    cfg = VadCfg(pause_ms=160, endpoint_ms=288)
    probs = [0.1] * 5 + [0.9] * 20 + [0.05] * 12
    ev = run_vad(probs, cfg)
    assert [e.type for e in ev] == ["START", "PAUSE", "END"]
    start, pause, end = ev
    assert start.t_boundary_ms == 5 * 32  # onset = first speech frame
    assert start.t_detect_ms == 7 * 32  # 2 frames to confirm
    assert pause.t_boundary_ms == end.t_boundary_ms == 25 * 32  # offset = first silent frame
    assert pause.t_detect_ms == 25 * 32 + 160
    assert end.t_detect_ms == 25 * 32 + 9 * 32  # 288 ms
    assert not end.noise


def test_vad_resume_cancels_turn_end():
    ev = run_vad([0.9] * 10 + [0.05] * 6 + [0.9] * 5 + [0.05] * 10)
    assert [e.type for e in ev] == ["START", "PAUSE", "RESUME", "PAUSE", "END"]


def test_vad_speech_resuming_at_the_endpoint_frame_resumes_the_turn():
    # 8 silent frames, then speech restarts on frame 9, the one that reaches
    # 288 ms. Used to fire END there and open a second turn with a stale onset.
    ev = run_vad([0.9] * 10 + [0.05] * 8 + [0.9] * 5 + [0.05] * 10)
    assert [e.type for e in ev] == ["START", "PAUSE", "RESUME", "PAUSE", "END"]
    # A lone blip on that frame only delays END by one frame.
    ev = run_vad([0.9] * 10 + [0.05] * 8 + [0.9] + [0.05] * 6)
    assert [e.type for e in ev] == ["START", "PAUSE", "END"]
    assert ev[-1].t_detect_ms - ev[-1].t_boundary_ms == 288 + 32


def test_vad_hysteresis_keeps_speech_between_thresholds():
    # 0.4 is below threshold_on but above threshold_off: stays speech.
    ev = run_vad([0.9] * 3 + [0.4] * 20 + [0.05] * 10)
    assert [e.type for e in ev] == ["START", "PAUSE", "END"]
    assert ev[-1].t_boundary_ms == 23 * 32


def test_vad_short_blip_is_noise():
    ev = run_vad([0.9] * 2 + [0.05] * 12)
    assert ev[-1].type == "END" and ev[-1].noise


def test_vad_barge_in_uses_stricter_threshold():
    cfg = VadCfg(barge_in_threshold=0.8)
    assert run_vad([0.7] * 10, cfg, agent=True) == []
    ev = run_vad([0.9] * 3, cfg, agent=True)
    assert ev[0].type == "START" and ev[0].barge_in


def test_vad_hesitation_extends_endpoint():
    sm = VadStateMachine(VadCfg(pause_ms=160, endpoint_ms=288))
    evs = []
    for i, p in enumerate([0.9] * 10 + [0.05] * 30):
        for e in sm.update(p, i * 32.0):
            evs.append(e)
            if e.type == "PAUSE":
                sm.endpoint_extra_ms = 320  # what the session does on "... and"
    end = [e for e in evs if e.type == "END"][0]
    assert end.t_detect_ms - end.t_boundary_ms == 288 + 320
    assert sm.endpoint_extra_ms == 0  # reset for the next turn


def test_hesitation_words():
    assert ends_in_hesitation("what colour is the")
    assert ends_in_hesitation("I see a cup and")
    assert ends_in_hesitation("it's um")
    for done in ("what is that", "what is it made of", "what's going on", "what color is it", "what does it look like"):
        assert not ends_in_hesitation(done), done


def test_framer_is_sample_accurate():
    f = Framer(512, 16000)
    frames = f.push(np.zeros(1000, np.int16)) + f.push(np.zeros(100, np.int16))
    assert [t for t, _ in frames] == [0.0, 32.0]
    assert f.samples_out == 1024


# ------------------------------------------------------------------ chunker
def test_chunker_first_chunk_is_early():
    c = SpeechChunker(first_min=3, first_max=7)
    out = []
    for tok in ["Sure", ",", " that", " is", " a", " red", " mug", ",", " sitting", " on", " the", " desk", ".", " It", " looks", " new", "."]:
        out += c.push(tok)
    tail = c.flush()
    if tail:
        out.append(tail)
    # "Sure," alone is too short for a clause cut; first cut at 7 words
    assert out[0] == "Sure, that is a red mug,"
    assert out[1:] == ["sitting on the desk.", "It looks new."]


def test_chunker_forced_cut_does_not_end_on_function_word():
    c = SpeechChunker(first_min=3, first_max=6)
    out = []
    for tok in ["I", " can", " see", " a", " big", " red", " circle", " on", " the", " card", "."]:
        out += c.push(tok)
    # 6 words would be "I can see a big red" -- fine; ending on "the"/"a" is not.
    assert out[0] == "I can see a big red"
    c = SpeechChunker(first_min=3, first_max=5)
    out = []
    for tok in ["There", " is", " one", " cup", " and", " a", " plate", "."]:
        out += c.push(tok)
    assert out[0] == "There is one cup"
    assert out[1] == "and a plate."


def test_chunker_decimal_and_abbrev():
    c = SpeechChunker(first_max=12)
    out = []
    for tok in ["It", " costs", " 3", ".", "5", " dollars", " at", " Dr", ".", " Smith", "'s", " store", ".", " "]:
        out += c.push(tok)
    assert out == ["It costs 3.5 dollars at Dr. Smith's store."]


def test_clean_for_speech():
    assert clean_for_speech("**Hello** `world` 😀  !") == "Hello world !"


# ------------------------------------------------------------------- vision
def test_token_budget_fit():
    w, h = fit_to_token_budget(640, 480, 192)
    assert (w % 32, h % 32) == (0, 0) and image_tokens(w, h) <= 192
    assert (w, h) == (512, 384)
    w, h = fit_to_token_budget(640, 480, 96)
    assert image_tokens(w, h) <= 96
    assert fit_to_token_budget(200, 100, 1000) == (192, 96)  # never upscale


def test_visual_buffer_filters_noise_and_detects_changes():
    vb = VisualBuffer(VisionCfg(settle_ms=200, max_wait_ms=600))
    t = 0.0
    kfs = []
    # 3 s of the same scene with sensor noise + small jitter -> 1 keyframe
    for i in range(18):
        kf = vb.process(scene_jpeg(noise=6, shift=(i % 3 - 1, 0), seed=i), t)
        kfs += [kf] if kf else []
        t += 166
    assert len(kfs) == 1 and kfs[0].reason == "first"
    # scene change -> exactly one new keyframe after settling
    for i in range(12):
        kf = vb.process(scene_jpeg(color=(30, 160, 40), shape="square", noise=6, seed=100 + i), t)
        kfs += [kf] if kf else []
        t += 166
    assert [k.reason for k in kfs] == ["first", "scene_change"]
    # transient: 1 frame of a different scene, then back -> discarded
    vb.process(scene_jpeg(color=(20, 20, 200), noise=6, seed=7), t)
    t += 166
    for i in range(4):
        assert vb.process(scene_jpeg(color=(30, 160, 40), shape="square", noise=6, seed=200 + i), t) is None
        t += 166
    assert vb.stats.transients_discarded == 1


def test_visual_selection_respects_budget_and_includes_previous_scene():
    vb = VisualBuffer(VisionCfg(settle_ms=100, max_wait_ms=300, image_token_budget=160, max_images_per_turn=2))
    t = 0.0
    for i in range(6):
        vb.process(scene_jpeg(seed=i, noise=4), t)
        t += 100
    t_speech = t
    for i in range(6):
        vb.process(scene_jpeg(color=(30, 160, 40), shape="square", seed=50 + i, noise=4), t)
        t += 100
    imgs = vb.select_for_turn(t_speech - 500)
    assert len(imgs) == 2
    assert sum(i.tokens for i in imgs) <= 160
    assert imgs[0].t_ms < imgs[1].t_ms
    one = vb.select_for_turn(t_speech - 500, max_images=1)
    assert len(one) == 1 and one[0].kf_id == imgs[1].kf_id


# ------------------------------------------------------------------ context
def test_context_budget_and_interruption():
    s = Settings()
    s.llm.history_token_budget = 40
    ctx = ConversationContext(s.llm)
    for i in range(5):
        ctx.add(Turn(i, f"question number {i} " * 3, f"answer {i}"))
    ctx.add(Turn(9, "tell me a story", "Once upon a time there was a cat", heard="Once upon a", interrupted=True))
    h = ctx.history()
    assert h[-1] == ("assistant", "Once upon a... [interrupted by the user]")
    assert len(h) < 12  # trimmed by budget
    spec = ctx.build([], None)
    assert spec.is_prefix and spec.history == h


def test_session_overrides_are_whitelisted():
    s = Settings()
    s2 = with_overrides(s, {"warmup": False, "pause_ms": "100", "system_prompt": "pwned"})
    assert s2.llm.warmup is False and s2.vad.pause_ms == 100
    assert s.llm.warmup is True  # original untouched
    assert s2.llm.system_prompt == s.llm.system_prompt
