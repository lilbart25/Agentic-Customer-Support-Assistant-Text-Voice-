"""VadTracker on scripted probability sequences (32 ms frames).

The logic tests use a fixed config (commit at 500 ms) so they don't move when the default
thresholds are tuned: onset after 8 speech frames (256 ms), commit at 16 (512 ms), pause
after 10 silent frames (320 ms), end after 19 (608 ms).
"""

import numpy as np
import pytest

from src.voice.audio import FRAME_SAMPLES, frames
from src.voice.vad import VadConfig, VadTracker

S, Q = 0.9, 0.05  # a speech frame, a quiet frame
LOGIC = VadConfig(commit_ms=500)


def run(probs, config=LOGIC):
    tracker = VadTracker(config)
    out = []
    for p in probs:
        out += tracker.update(p)
    return out


def kinds(events):
    return [e.kind for e in events]


def test_silence_produces_nothing():
    assert run([Q] * 100) == []


def test_short_noise_burst_never_reaches_onset():
    # a 7-frame (224 ms) cough, twice, separated by silence
    assert run([Q] * 10 + [S] * 7 + [Q] * 30 + [S] * 7 + [Q] * 30) == []


def test_real_utterance_onset_commit_pause_end_in_order():
    events = run([Q] * 5 + [S] * 30 + [Q] * 40)
    assert kinds(events) == ["onset", "commit", "pause", "end"]
    onset, commit, pause, end = events
    assert onset.t_ms == pytest.approx((5 + 8) * 32) and onset.speech_start_ms == pytest.approx(5 * 32)
    assert commit.t_ms == pytest.approx((5 + 16) * 32)
    assert end.last_speech_ms == pytest.approx((5 + 30) * 32)
    assert end.t_ms == pytest.approx((5 + 30 + 19) * 32)


def test_false_start_reaches_onset_but_not_commit():
    events = run([S] * 10 + [Q] * 40)
    assert kinds(events) == ["onset", "pause", "end"]


def test_short_gap_inside_speech_neither_pauses_nor_ends():
    events = run([S] * 12 + [Q] * 5 + [S] * 12 + [Q] * 40)
    assert kinds(events) == ["onset", "commit", "pause", "end"]  # one utterance, commit counts both parts


def test_pause_then_resume_before_hangover_is_one_utterance():
    events = run([S] * 20 + [Q] * 12 + [S] * 10 + [Q] * 40)
    assert kinds(events) == ["onset", "commit", "pause", "resume", "pause", "end"]


def test_exactly_one_end_per_utterance():
    events = run(([S] * 20 + [Q] * 40) * 3)
    assert kinds(events).count("end") == 3 and kinds(events).count("onset") == 3


def test_hysteresis_keeps_a_quieter_tail_inside_the_word():
    events = run([S] * 8 + [0.4] * 10 + [Q] * 40)  # 0.4 < 0.5 starts nothing, but >= 0.35 continues speech
    assert kinds(events) == ["onset", "commit", "pause", "end"]


def test_frames_pad_the_last_partial_frame():
    chunks = frames(np.ones(FRAME_SAMPLES * 2 + 10, dtype=np.float32))
    assert len(chunks) == 3 and all(len(c) == FRAME_SAMPLES for c in chunks)
    assert chunks[-1][10:].sum() == 0


def test_default_commit_lets_a_700ms_filler_duck_without_interrupting():
    # fs01's "umm" is ~704 ms of speech (evals/results/vad_probe.csv); a real interruption is >= 1.3 s.
    assert kinds(run([S] * 22 + [Q] * 40, VadConfig())) == ["onset", "pause", "end"]
    assert "commit" in kinds(run([S] * 40 + [Q] * 40, VadConfig()))
