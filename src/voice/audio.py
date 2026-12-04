"""Audio format used everywhere in the voice pipeline: 16 kHz mono float32 in [-1, 1].

Clips in audio/clips/ are 16 kHz mono 16-bit WAV. Frames are 512 samples (32 ms), the
only size Silero VAD accepts at 16 kHz.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
FRAME_MS = FRAME_SAMPLES * 1000 / SAMPLE_RATE  # 32.0

CLIPS_DIR = Path(__file__).resolve().parents[2] / "audio" / "clips"


def load_clip(path: Path | str) -> np.ndarray:
    """A recorded clip as float32 mono at 16 kHz. Refuses other formats rather than resampling silently."""
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise ValueError(f"{path}: {rate} Hz, expected {SAMPLE_RATE} (convert with ffmpeg -ar 16000 -ac 1)")
    if audio.shape[1] != 1:
        raise ValueError(f"{path}: {audio.shape[1]} channels, expected mono")
    return audio[:, 0]


def frames(audio: np.ndarray) -> list[np.ndarray]:
    """Split into whole 512-sample frames; a trailing partial frame is zero-padded."""
    pad = (-len(audio)) % FRAME_SAMPLES
    if pad:
        audio = np.concatenate([audio, np.zeros(pad, dtype=np.float32)])
    return [audio[i:i + FRAME_SAMPLES] for i in range(0, len(audio), FRAME_SAMPLES)]


def silence(ms: float) -> np.ndarray:
    return np.zeros(int(SAMPLE_RATE * ms / 1000), dtype=np.float32)
