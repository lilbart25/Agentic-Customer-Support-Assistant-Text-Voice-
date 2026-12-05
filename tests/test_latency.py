"""Latency arithmetic: stage durations from marks, percentiles, summary."""

from src.voice.latency import pct, stage_durations, summary


def test_stage_durations_follow_the_marks_a_turn_has():
    full = {"speech_end": 0.0, "endpoint": 0.6, "stt_done": 0.9, "guard_done": 1.4, "route_done": 1.9,
            "agent_done": 3.4, "output_guard_done": 3.7, "reply_ready": 3.701, "tts_first_chunk": 4.3,
            "audio_out": 4.301}
    d = stage_durations(full)
    assert d["hangover"] == 600.0 and d["stt"] == 300.0 and d["agent"] == 1500.0 and d["to_player"] == 1.0
    assert round(sum(d.values()), 1) == 4301.0  # stages add up to e2e

    blocked = {"speech_end": 0.0, "endpoint": 0.6, "stt_done": 0.9, "guard_done": 1.4, "reply_ready": 1.401,
               "tts_first_chunk": 2.0, "audio_out": 2.001}
    d = stage_durations(blocked)
    assert "router" not in d and "agent" not in d and d["handoff_to_voice"] == 1.0
    assert round(sum(d.values()), 1) == 2001.0


def test_nearest_rank_percentiles():
    values = list(range(1, 21))  # 1..20
    assert pct(values, 50) == 10 and pct(values, 95) == 19 and pct([5.0], 95) == 5.0


def test_summary_shares_are_against_mean_e2e():
    rows = [{"e2e_ms": 1000.0, "stt_ms": 250.0}, {"e2e_ms": 3000.0, "stt_ms": 250.0}]
    by_stage = {s["stage"]: s for s in summary(rows)}
    assert by_stage["e2e"]["mean_ms"] == 2000.0 and by_stage["stt"]["share_of_mean_e2e"] == 0.125
