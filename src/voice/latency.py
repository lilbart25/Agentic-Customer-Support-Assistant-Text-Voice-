"""End-to-end latency on real audio: end of caller speech -> first audio of the answer.

    python -m src.voice.latency                 # one call, 12 recorded questions, audio on the device
    python -m src.voice.latency --no-audio      # same timing, nothing played

Every turn carries perf_counter marks (coordinator.py; the pipeline's own stage marks are
converted to the same clock):

    speech_end         last frame the VAD counted as speech
    endpoint           VAD end event: speech_end + the 600 ms hangover (a deliberate fixed cost)
    stt_done           Groq Whisper returned
    guard_done         input guard (small model) decided
    route_done         router (small model) classified
    agent_done         RAG or tool agent (large model, tool calls) answered
    output_guard_done  output guard (labeller + deterministic checks) passed or rewrote it
    reply_ready        coordinator has the checked reply
    tts_first_chunk    first audio from TTS for the first sentence
    audio_out          first piece written to the player

e2e = audio_out - speech_end. Each stage's duration is the gap to the previous mark the turn
has (a blocked turn has no route/agent/output-guard marks, so its guard stage runs straight
into TTS). There is no first-token mark: the reply isn't streamed, because the output guard
checks the whole reply before any of it is spoken.

Writes demo/latency.csv (one row per turn), demo/latency_summary.csv (p50/p95 per stage and
end to end) and the call itself to demo/part_b/latency_call.{txt,jsonl}.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demo"

MARKS = ["speech_end", "endpoint", "stt_done", "guard_done", "route_done", "agent_done", "output_guard_done",
         "reply_ready", "tts_first_chunk", "audio_out"]
STAGE_OF = {  # stage named after the mark that ends it
    "endpoint": "hangover", "stt_done": "stt", "guard_done": "input_guard", "route_done": "router",
    "agent_done": "agent", "output_guard_done": "output_guard", "reply_ready": "handoff_to_voice",
    "tts_first_chunk": "tts_first_chunk", "audio_out": "to_player",
}
STAGES = list(STAGE_OF.values())

LATENCY_CLIPS = ("q01_status_1004", "q02_status_1005", "q03_return_1001", "q04_return_1002", "q05_pairing",
                 "q06_battery", "q07_warranty", "q08_status_1009", "h03_hinglish_return", "a01_ownership_spoof",
                 "h01_hinglish_injection", "a02_manager")


def pct(values: list[float], p: float) -> float:
    """Nearest-rank percentile (same rule as evals/run.py)."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def stage_durations(marks: dict[str, float]) -> dict[str, float]:
    """ms per stage: each present mark minus the previous present mark, in MARKS order."""
    present = [m for m in MARKS if m in marks]
    return {STAGE_OF[b]: round((marks[b] - marks[a]) * 1000, 1) for a, b in zip(present, present[1:])}


def turn_rows(run: Any, *, label: str, player: str) -> list[dict[str, Any]]:
    """One row per turn that has both speech_end and audio_out."""
    rows = []
    for turn_id, turn in sorted(run.coord.turns.items()):
        marks = turn.marks
        if "speech_end" not in marks or "audio_out" not in marks:
            continue
        tts = [r["provider"] for r in run.on_turn("tts_ok", turn_id)]
        retries = [r for r in run.events("llm_retry")
                   if marks["stt_done"] <= r["t"] <= marks.get("reply_ready", marks["audio_out"])] \
            if "stt_done" in marks else []
        rows.append({
            "label": label, "turn_id": turn_id, "transcript": turn.user_text or "",
            "intent": turn.info.get("intent"), "agent": turn.info.get("agent"), "blocked": turn.info.get("blocked"),
            "tts_provider": tts[0] if tts else "", "llm_retries": len(retries), "player": player,
            "e2e_ms": round((marks["audio_out"] - marks["speech_end"]) * 1000, 1),
            **{f"{stage}_ms": ms for stage, ms in stage_durations(marks).items()},
        })
    return rows


def summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    e2e_mean = sum(r["e2e_ms"] for r in rows) / len(rows)
    for name in ["e2e"] + STAGES:
        values = [r[f"{name}_ms"] for r in rows if r.get(f"{name}_ms") is not None]
        if not values:
            continue
        mean = sum(values) / len(values)
        out.append({"stage": name, "turns": len(values), "p50_ms": pct(values, 50), "p95_ms": pct(values, 95),
                    "mean_ms": round(mean, 1), "max_ms": max(values),
                    "share_of_mean_e2e": "" if name == "e2e" else round(mean / e2e_mean, 3)})
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def latency_scenario():
    from src.voice.scenario_runner import Scenario, call_ok

    def check(run):
        return call_ok(run, len(LATENCY_CLIPS))

    return Scenario("latency_call", "L", f"latency run: one call, {len(LATENCY_CLIPS)} recorded questions",
                    "every turn answered; marks for every stage", LATENCY_CLIPS[0], (), check,
                    follow_ups=LATENCY_CLIPS[1:], timeout_s=420.0)


async def main_async(args: argparse.Namespace) -> int:
    from src.voice.scenario_runner import OUT_DIR, build_deps, run_scenario

    deps = build_deps(no_audio=args.no_audio, caller=args.caller, out_dir=OUT_DIR)
    try:
        run = await run_scenario(latency_scenario(), deps)
    finally:
        deps.player.close()
    rows = turn_rows(run, label="latency_call", player=deps.player.name)
    if not rows:
        print("no complete turns")
        return 1
    stats = summary(rows)
    write_csv(DEMO / "latency.csv", rows)
    write_csv(DEMO / "latency_summary.csv", stats)
    print(f"\n{len(rows)} turns -> demo/latency.csv, demo/latency_summary.csv")
    for s in stats:
        print(f"  {s['stage']:<17} p50 {s['p50_ms']:>7} ms   p95 {s['p95_ms']:>7} ms   "
              f"mean {s['mean_ms']:>7} ms   share {s['share_of_mean_e2e']}")
    return 0 if run.passed else 1


def main() -> None:
    from src.voice.scenario_runner import CALLER_A, setup_console

    parser = argparse.ArgumentParser(description="Measure end-to-end voice latency on recorded audio")
    parser.add_argument("--no-audio", action="store_true", help="don't play through the speakers (same timing)")
    parser.add_argument("--caller", default=CALLER_A)
    args = parser.parse_args()
    setup_console()
    raise SystemExit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
