"""Audio output for the coordinator: write() returns when the device can take the next piece.

- DevicePlayer: the default output device through sounddevice. The blocking write runs in a
  worker thread, so the event loop (VAD, barge-in) keeps going while audio plays.
- PacedPlayer: no device. Keeps the same timing (one piece ahead of the play head), for
  runs without speakers and for logs that must match real time.

Pausing (duck) is the coordinator not writing: the device plays out what it already has
(at most one 50 ms piece plus the device buffer) and then silence.
"""

from __future__ import annotations

import asyncio
import time

import numpy as np

from src.voice.audio import SAMPLE_RATE


class DevicePlayer:
    def __init__(self, device: int | str | None = None):
        import sounddevice as sd

        self._stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", latency="low",
                                       device=device)
        self._stream.start()
        self.name = sd.query_devices(self._stream.device)["name"]
        self.buffer_ms = round(self._stream.latency * 1000, 1)

    async def write(self, audio: np.ndarray) -> None:
        await asyncio.to_thread(self._stream.write, np.ascontiguousarray(audio, dtype=np.float32).reshape(-1, 1))

    def close(self) -> None:
        self._stream.stop()
        self._stream.close()


class PacedPlayer:
    name = "paced (no device)"
    buffer_ms = 0.0

    def __init__(self):
        self._head = 0.0  # perf_counter time when everything written so far has finished playing

    async def write(self, audio: np.ndarray) -> None:
        now = time.perf_counter()
        if self._head > now:
            await asyncio.sleep(self._head - now)  # wait for the previous piece to finish
        self._head = max(self._head, time.perf_counter()) + len(audio) / SAMPLE_RATE

    def close(self) -> None:
        pass
