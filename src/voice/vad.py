"""Voice activity detection: Silero VAD per 32 ms frame, then a tracker that turns frame
probabilities into the few events the call coordinator acts on.

Events (times are stream time in ms, from the audio itself, not the wall clock):
- onset:  speech for at least onset_ms without a break. Shorter sounds (a cough, a knock)
          never produce an onset. During playback this is where the assistant ducks.
- commit: onset plus commit_ms of speech in total. During playback this is where a
          barge-in becomes an interruption; a false start ("umm") that stops before it
          does not interrupt.
- pause:  pause_ms of silence after speech. During a duck, a pause before commit means
          it was a blip: resume playback.
- resume: speech again after a pause, before the end.
- end:    hangover_ms of silence after the last speech frame: the utterance is over.
          Exactly one end per onset.

Hysteresis: a frame starts speech at prob >= threshold, and speech continues while
prob >= neg_threshold, so a word's quieter tail doesn't split it in two.

The tracker is pure (probabilities in, events out), so it is unit-tested without audio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.voice.audio import FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE


@dataclass(frozen=True)
class VadConfig:
    threshold: float = 0.5
    neg_threshold: float = 0.35
    onset_ms: float = 250
    commit_ms: float = 800   # from evals/results/vad_probe.csv: fillers 448-704 ms, interruptions >= 1.3 s
    pause_ms: float = 300
    hangover_ms: float = 600


@dataclass(frozen=True)
class VadEvent:
    kind: str                # onset | commit | pause | resume | end
    t_ms: float              # end of the frame that triggered the event
    speech_start_ms: float   # start of this utterance's speech
    last_speech_ms: float    # end of the last speech frame so far


class VadTracker:
    def __init__(self, config: VadConfig = VadConfig(), frame_ms: float = FRAME_MS):
        self.config = config
        self.frame_ms = frame_ms
        self.onset_frames = math.ceil(config.onset_ms / frame_ms)
        self.commit_frames = math.ceil(config.commit_ms / frame_ms)
        self.pause_frames = math.ceil(config.pause_ms / frame_ms)
        self.hangover_frames = math.ceil(config.hangover_ms / frame_ms)
        self.reset()

    def reset(self, t_ms: float = 0.0) -> None:
        self.t_ms = t_ms
        self._state = "idle"          # idle | candidate | speaking | trailing
        self._run_start = 0.0
        self._run = 0                 # consecutive speech frames (candidate)
        self._speech_frames = 0       # speech frames in this utterance
        self._silent = 0              # consecutive silent frames (trailing)
        self._last_speech = 0.0
        self._committed = False
        self._paused = False

    @property
    def in_utterance(self) -> bool:
        return self._state in ("speaking", "trailing")

    def update(self, prob: float) -> list[VadEvent]:
        start, self.t_ms = self.t_ms, self.t_ms + self.frame_ms
        cfg = self.config
        speech = prob >= (cfg.neg_threshold if self._state in ("candidate", "speaking", "trailing") else cfg.threshold)
        events: list[VadEvent] = []

        def emit(kind: str) -> None:
            events.append(VadEvent(kind, self.t_ms, self._run_start, self._last_speech))

        if self._state == "idle":
            if speech:
                self._state, self._run_start, self._run = "candidate", start, 1
                self._last_speech = self.t_ms
        elif self._state == "candidate":
            if speech:
                self._run += 1
                self._last_speech = self.t_ms
            else:
                self._state = "idle"  # too short to be speech: no event at all
        elif self._state == "speaking":
            if speech:
                self._speech_frames += 1
                self._last_speech = self.t_ms
            else:
                self._state, self._silent = "trailing", 1
        elif self._state == "trailing":
            if speech:
                if self._paused:
                    emit("resume")
                self._state, self._silent, self._paused = "speaking", 0, False
                self._speech_frames += 1
                self._last_speech = self.t_ms
            else:
                self._silent += 1

        if self._state == "candidate" and self._run >= self.onset_frames:
            self._state, self._speech_frames = "speaking", self._run
            self._committed = self._paused = False
            emit("onset")
        if self._state in ("speaking", "trailing") and not self._committed \
                and self._speech_frames >= self.commit_frames:
            self._committed = True
            emit("commit")
        if self._state == "trailing":
            if not self._paused and self._silent >= self.pause_frames:
                self._paused = True
                emit("pause")
            if self._silent >= self.hangover_frames:
                emit("end")
                self._state = "idle"
        return events


class SileroVAD:
    """Speech probability for one 512-sample frame. Stateful across frames, like the model."""

    def __init__(self):
        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        self._model = load_silero_vad()

    def reset(self) -> None:
        self._model.reset_states()

    def prob(self, frame: np.ndarray) -> float:
        if len(frame) != FRAME_SAMPLES:
            raise ValueError(f"frame must be {FRAME_SAMPLES} samples")
        with self._torch.no_grad():
            return float(self._model(self._torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32)),
                                     SAMPLE_RATE).item())
