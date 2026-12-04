"""Speech to text: Groq Whisper with a fallback model.

Chain: whisper-large-v3-turbo (fast) -> whisper-large-v3 (more accurate, slower). Each step
has a 5 s timeout and one retry for network/rate-limit errors (on the next API key); a
timeout goes straight to the fallback model. The whole chain has an 8 s deadline. If both
fail, transcribe() returns None and the coordinator asks the caller to say it again, so a
turn never waits on STT for more than 8 s.

language="en" plus a short prompt with the order-ID format: on the recorded clips this is
what turns "DH 1004" / "DH1005" into "DH-1004", and Hinglish into Latin script instead of
Devanagari (DECISIONS 2026-12-05). normalise_ids() is the deterministic backstop.

Note: Groq bills transcription with a 10-second minimum per request, so short turns cost
more than their length suggests.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

import groq
import numpy as np
import soundfile as sf

from src.llm_client import load_keys
from src.voice.audio import SAMPLE_RATE
from src.voice.resilience import (ChainFailed, CircuitBreaker, FaultPlan, ProviderAuthError, ProviderError,
                                  ProviderNetworkError, Step, run_chain)

PRIMARY_MODEL = "whisper-large-v3-turbo"
FALLBACK_MODEL = "whisper-large-v3"
TIMEOUT_S = 5.0
DEADLINE_S = 8.0
PROMPT = "Dhun Audio support call. Order IDs look like DH-1004, DH-1005."

SPOKEN_ID = re.compile(r"\bD\.?\s?H\.?[\s\-‐-―]?(\d{4})\b", re.IGNORECASE)


def normalise_ids(text: str) -> str:
    """'DH 1004', 'DH1004', 'D.H. 1004' -> 'DH-1004'."""
    return SPOKEN_ID.sub(lambda m: f"DH-{m.group(1)}", text)


def to_wav_bytes(audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@dataclass(frozen=True)
class Transcript:
    text: str
    provider: str
    attempts: int


class GroqWhisper:
    def __init__(self, model: str, keys: list[str]):
        self.model = model
        self._clients = [groq.AsyncGroq(api_key=k, max_retries=0, timeout=TIMEOUT_S) for k in keys]
        self._next = 0

    async def __call__(self, wav: bytes) -> str:
        client = self._clients[self._next % len(self._clients)]
        self._next += 1  # a retry goes to the next key
        try:
            result = await client.audio.transcriptions.create(
                file=("turn.wav", wav), model=self.model, language="en", prompt=PROMPT, temperature=0)
        except (groq.AuthenticationError, groq.PermissionDeniedError) as exc:
            raise ProviderAuthError(str(exc)) from exc
        except (groq.APIConnectionError, groq.RateLimitError, groq.InternalServerError) as exc:
            raise ProviderNetworkError(str(exc)) from exc
        except groq.APIStatusError as exc:
            raise ProviderError(f"status {exc.status_code}") from exc
        return result.text


class SpeechToText:
    def __init__(self, keys: list[str] | None = None, *, faults: FaultPlan | None = None, steps: list[Step] | None = None):
        keys = keys if keys is not None else load_keys()
        self.faults = faults if faults is not None else FaultPlan.from_env()
        self.steps = steps or [
            Step(PRIMARY_MODEL, GroqWhisper(PRIMARY_MODEL, keys), TIMEOUT_S,
                 breaker=CircuitBreaker(f"stt:{PRIMARY_MODEL}")),
            Step(FALLBACK_MODEL, GroqWhisper(FALLBACK_MODEL, keys), TIMEOUT_S,
                 breaker=CircuitBreaker(f"stt:{FALLBACK_MODEL}")),
        ]

    async def transcribe(self, audio: np.ndarray, *, turn_id: int) -> Transcript | None:
        try:
            result = await run_chain("stt", self.steps, to_wav_bytes(audio), turn_id=turn_id, faults=self.faults,
                                     deadline_s=DEADLINE_S)
        except ChainFailed:
            return None
        return Transcript(normalise_ids(result.value.strip()), result.provider, len(result.attempts))
