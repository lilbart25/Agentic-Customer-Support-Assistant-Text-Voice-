"""The scenario runner's simulated microphone and its event descriptions (no network, no audio device)."""

import json

import numpy as np

from src.voice.audio import FRAME_SAMPLES
from src.voice.scenario_runner import SCENARIOS, CallerAudio, Inject, describe, injected_audio


def test_room_tone_loops_and_a_clip_replaces_it_for_its_length():
    room = np.full(FRAME_SAMPLES * 2 + 100, 0.01, dtype=np.float32)
    mic = CallerAudio(room)
    for _ in range(5):  # wraps around the room tone without running out
        assert len(mic.next_frame()) == FRAME_SAMPLES
    mic.start("speech", np.full(FRAME_SAMPLES + 10, 0.5, dtype=np.float32))
    first, second, third = mic.next_frame(), mic.next_frame(), mic.next_frame()
    assert np.all(first == 0.5)
    assert np.all(second[:10] == 0.5) and np.all(second[10:] == np.float32(0.01))  # tail padded with room tone
    assert np.all(third == np.float32(0.01)) and not mic.active


def test_mixed_inject_is_summed_and_clipped():
    audio = injected_audio(Inject("i01_wait_wrong_order", 2.0, mix="bg01_tv_only", mix_gain=0.5))
    assert audio.dtype == np.float32 and np.max(np.abs(audio)) <= 1.0


def test_every_scenario_clip_exists_and_loads():
    for sc in SCENARIOS:
        assert len(injected_audio(Inject(sc.opening, 0))) > 0
        for inject in sc.injects:
            assert len(injected_audio(inject)) > 0


def test_describe_never_raises_on_logged_events():
    sample = [
        {"event": "state", "frm": "LISTENING", "to": "USER_SPEAKING", "reason": "onset"},
        {"event": "vad", "kind": "onset", "t_ms": 1952},
        {"event": "audio_out", "since_speech_end_ms": {}},
        {"event": "stale_result", "result": "SttDone", "event_turn": 1, "current_turn": 2},
        {"event": "tts_fail", "provider": "edge-tts", "error": "timeout"},
        {"event": "llm_ok", "label": "router"},
    ]
    lines = [describe(r) for r in sample]
    assert all(isinstance(line, str) for line in lines[:-1]) and lines[-1] is None
    json.dumps(lines)
