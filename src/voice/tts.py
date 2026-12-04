"""Text to speech: edge-tts (streamed) -> pyttsx3 (offline) -> a pre-recorded apology.

The reply is spoken sentence by sentence, so the first sentence can play while the rest
is still being synthesised.

- edge-tts streams MP3; ffmpeg decodes it on the fly to 16 kHz PCM, so audio is yielded
  as it arrives. The 2 s timeout covers the first chunk (measured first chunk on this
  machine: ~0.9-1.1 s, mostly connection setup).
- pyttsx3 uses the OS speech engine: no network, so a network failure can't silence the
  call. It renders a whole sentence at once, in a child process that is killed on timeout.
- If both fail for a sentence, a pre-recorded apology clip is played and the rest of the
  reply is dropped: the turn still ends in audio, and the coordinator logs it.

If edge-tts fails after some audio of a sentence was already yielded, the fallback speaks
that sentence again from the start. Simple, and logged; the caller may hear a few words
twice.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

import numpy as np
import soundfile as sf

from src.log import log_event
from src.voice.audio import SAMPLE_RATE, load_clip
from src.voice.resilience import (ChainFailed, CircuitBreaker, FaultPlan, ProviderError, ProviderNetworkError, Step,
                                  run_chain)

VOICE = "en-IN-NeerjaNeural"
FIRST_CHUNK_TIMEOUT_S = 2.0
OFFLINE_TIMEOUT_S = 4.0  # measured ~0.45 s per sentence
CHUNK_BYTES = 3200  # 100 ms of 16-bit mono at 16 kHz
ROOT = Path(__file__).resolve().parents[2]
SYSTEM_DIR = ROOT / "audio" / "system"
APOLOGY_CLIP = SYSTEM_DIR / "tts_unavailable.wav"
APOLOGY_TEXT = "Sorry, I'm having trouble speaking right now. I'm connecting you to someone from our team."


def ffmpeg_path() -> str:
    path = os.getenv("FFMPEG") or shutil.which("ffmpeg")
    if not path:
        raise ProviderError("ffmpeg not found (install it or set FFMPEG)")
    return path


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


ORDER_ID = re.compile(r"\bDH-(\d{4})\b")
RUPEES = re.compile(r"₹\s?([\d,]+)")


def spoken_form(text: str) -> str:
    """What the TTS should read: order IDs digit by digit, ₹ amounts as rupees."""
    text = ORDER_ID.sub(lambda m: "D H " + " ".join(m.group(1)), text)
    return RUPEES.sub(lambda m: f"{m.group(1)} rupees", text)


def _pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


async def _empty() -> AsyncIterator[np.ndarray]:
    return
    yield  # pragma: no cover


@dataclass
class Stream:
    """First chunk (already received, so the provider is known to work) plus the rest."""
    first: np.ndarray
    rest: AsyncIterator[np.ndarray]


class EdgeTTS:
    name = "edge-tts"

    def __init__(self, voice: str = VOICE):
        self.voice = voice

    async def _pcm(self, text: str) -> AsyncIterator[np.ndarray]:
        import edge_tts

        proc = await asyncio.create_subprocess_exec(
            ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-probesize", "32", "-analyzeduration", "0",
            "-f", "mp3", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)

        async def feed() -> None:
            try:
                async for chunk in edge_tts.Communicate(text, self.voice).stream():
                    if chunk["type"] == "audio":
                        proc.stdin.write(chunk["data"])
                        await proc.stdin.drain()
            finally:
                proc.stdin.close()

        feeder = asyncio.create_task(feed())
        leftover = b""
        try:
            while True:
                data = await proc.stdout.read(CHUNK_BYTES)
                if not data:
                    break
                data, leftover = leftover + data, b""
                if len(data) % 2:
                    data, leftover = data[:-1], data[-1:]
                yield _pcm16_to_float(data)
            try:
                await feeder  # surface an edge-tts error that ended the stream early
            except Exception as exc:
                raise ProviderNetworkError(f"edge-tts: {type(exc).__name__}: {exc}") from exc
        finally:
            feeder.cancel()
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def __call__(self, text: str) -> Stream:
        stream = self._pcm(text)
        try:
            first = await stream.__anext__()
        except StopAsyncIteration:
            raise ProviderNetworkError("edge-tts returned no audio") from None
        except BaseException:  # incl. the chain's timeout cancelling us: make sure ffmpeg is gone
            await stream.aclose()
            raise
        return Stream(first, stream)


class Pyttsx3TTS:
    """OS speech engine, rendered in a child process (see offline_tts.py for why)."""

    name = "pyttsx3"

    async def __call__(self, text: str) -> Stream:
        fd, name = tempfile.mkstemp(suffix=".wav")
        os.close(fd)  # SAPI must be able to open the file for writing
        path = Path(name)
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "src.voice.offline_tts", str(path), cwd=str(ROOT),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        try:
            _, err = await proc.communicate(text.encode("utf-8"))
            if proc.returncode != 0:
                raise ProviderError(f"pyttsx3 exited {proc.returncode}: {err.decode(errors='replace')[-200:]}")
            audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
        except (OSError, RuntimeError, sf.LibsndfileError) as exc:
            raise ProviderError(f"pyttsx3: {type(exc).__name__}: {exc}") from exc
        finally:
            if proc.returncode is None:  # timed out or cancelled: don't leave it running
                proc.kill()
                await proc.wait()
            path.unlink(missing_ok=True)
        audio = audio[:, 0]
        if rate != SAMPLE_RATE:  # linear resample is enough for a fallback voice
            positions = np.arange(0, len(audio), rate / SAMPLE_RATE)
            audio = np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)
        if not len(audio):
            raise ProviderError("pyttsx3 produced no audio")
        return Stream(audio, _empty())


@dataclass(frozen=True)
class SpeechChunk:
    sentence_index: int
    sentence: str        # the text as written (for the transcript of what was actually played)
    audio: np.ndarray
    provider: str


class TextToSpeech:
    def __init__(self, *, faults: FaultPlan | None = None, steps: list[Step] | None = None,
                 apology_clip: Path = APOLOGY_CLIP):
        self.faults = faults if faults is not None else FaultPlan.from_env()
        self.steps = steps or [
            # No retry on edge-tts: a second 2 s wait is dead air on a call; the offline voice is faster.
            Step(EdgeTTS.name, EdgeTTS(), FIRST_CHUNK_TIMEOUT_S, retries=0, breaker=CircuitBreaker("tts:edge-tts")),
            Step(Pyttsx3TTS.name, Pyttsx3TTS(), OFFLINE_TIMEOUT_S, retries=0),
        ]
        self.apology_clip = apology_clip

    async def speak(self, text: str, *, turn_id: int) -> AsyncIterator[SpeechChunk]:
        """Audio for `text`, sentence by sentence, chunk by chunk. Always yields something."""
        for index, sentence in enumerate(split_sentences(text) or [text]):
            spoken = spoken_form(sentence)
            try:
                result = await run_chain("tts", self.steps, spoken, turn_id=turn_id, faults=self.faults)
            except ChainFailed:
                yield SpeechChunk(index, APOLOGY_TEXT, load_clip(self.apology_clip), "apology_clip")
                log_event("tts_gave_up", turn_id=turn_id, sentence_index=index)
                return
            stream: Stream = result.value
            yield SpeechChunk(index, sentence, stream.first, result.provider)
            try:
                async for audio in stream.rest:
                    yield SpeechChunk(index, sentence, audio, result.provider)
            except ProviderError as exc:
                log_event("tts_midstream_fail", turn_id=turn_id, provider=result.provider, sentence_index=index,
                          error=str(exc)[:120])
                try:
                    fallback = await asyncio.wait_for(Pyttsx3TTS()(spoken), OFFLINE_TIMEOUT_S)
                except (ProviderError, asyncio.TimeoutError):
                    yield SpeechChunk(index, APOLOGY_TEXT, load_clip(self.apology_clip), "apology_clip")
                    log_event("tts_gave_up", turn_id=turn_id, sentence_index=index)
                    return
                yield SpeechChunk(index, sentence, fallback.first, Pyttsx3TTS.name)


async def make_system_clips() -> None:
    """Render the apology clip used when every TTS provider fails. Run once; the file is committed."""
    SYSTEM_DIR.mkdir(parents=True, exist_ok=True)
    stream = await EdgeTTS()(APOLOGY_TEXT)
    parts = [stream.first] + [chunk async for chunk in stream.rest]
    sf.write(str(APOLOGY_CLIP), np.concatenate(parts), SAMPLE_RATE, subtype="PCM_16")
    print(f"wrote {APOLOGY_CLIP}")


if __name__ == "__main__":
    asyncio.run(make_system_clips())
