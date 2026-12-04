"""VAD probe: what does Silero + the tracker make of each recorded clip?

Every clip in audio/clips/ is fed frame by frame from the start, with a fresh model state.
Writes evals/results/vad_probe.csv (one row per clip) and vad_probe_events.csv (every
event). Used to check the thresholds against real recordings before wiring barge-in.

    python -m evals.vad_probe
"""

from __future__ import annotations

import csv
from pathlib import Path

from src.voice.audio import CLIPS_DIR, FRAME_MS, frames, load_clip
from src.voice.vad import SileroVAD, VadConfig, VadTracker

OUT = Path(__file__).resolve().parent / "results"


def main() -> None:
    vad, config = SileroVAD(), VadConfig()
    summary, all_events = [], []
    for path in sorted(CLIPS_DIR.glob("*.wav")):
        audio = load_clip(path)
        vad.reset()
        tracker = VadTracker(config)
        probs, events = [], []
        for frame in frames(audio):
            p = vad.prob(frame)
            probs.append(p)
            events += tracker.update(p)
        # Speech still open at the end of the clip: flush with silence so it gets its end.
        flush = 0
        while tracker.in_utterance and flush < 100:
            events += tracker.update(0.0)
            flush += 1

        first_500 = probs[: int(500 / FRAME_MS)]
        onsets = [e for e in events if e.kind == "onset"]
        summary.append({
            "clip": path.stem,
            "duration_s": round(len(audio) / 16000, 2),
            "max_prob": round(max(probs), 3),
            "max_prob_first_500ms": round(max(first_500), 3),
            "frames_over_threshold": sum(p >= config.threshold for p in probs),
            "utterances": len(onsets),
            "commits": sum(e.kind == "commit" for e in events),
            "first_onset_ms": round(onsets[0].t_ms) if onsets else "",
            "speech_spans_ms": " ".join(f"{round(e.speech_start_ms)}-{round(e.last_speech_ms)}"
                                        for e in events if e.kind == "end"),
        })
        all_events += [{"clip": path.stem, "kind": e.kind, "t_ms": round(e.t_ms),
                        "speech_start_ms": round(e.speech_start_ms), "last_speech_ms": round(e.last_speech_ms)}
                       for e in events]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("vad_probe.csv", summary), ("vad_probe_events.csv", all_events)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    print(f"thresholds: {config}")
    for row in summary:
        print(f"{row['clip']:24} max={row['max_prob']:.2f} first500={row['max_prob_first_500ms']:.2f} "
              f"utt={row['utterances']} commits={row['commits']} spans={row['speech_spans_ms']}")


if __name__ == "__main__":
    main()
