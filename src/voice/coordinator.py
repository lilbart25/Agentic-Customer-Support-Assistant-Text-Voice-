"""Call coordinator: the one owner of call state.

Everything that happens on the call arrives as an event on one asyncio.Queue: microphone
frames, STT results, replies, playback progress. Only `_handle` changes state, one event
at a time, so playback, barge-in and the STT handoff can't race each other.

States
    LISTENING       waiting for the caller
    USER_SPEAKING   VAD onset confirmed; buffering the utterance
    ENDPOINTING     silence after speech; hangover running (VAD pause -> end)
    TRANSCRIBING    utterance closed, STT running
    THINKING        handle_turn() running, then TTS until the first audio is written
    SPEAKING        assistant audio playing
    DUCKED          possible barge-in: playback paused until commit (interrupt) or pause (blip)
    INTERRUPTED     barge-in committed; passes straight on to USER_SPEAKING

Rules
- turn_id goes up when a new user turn really starts: onset while listening, the caller
  talking again while we transcribe or think, or a committed barge-in. A blip during
  playback doesn't start a turn. Every task tags its result with its turn_id; anything
  from an older turn is discarded and logged as stale.
- Starting a new turn cancels the previous turn's STT, reply and playback tasks
  (task.cancel(), not just ignoring their results).
- Exactly one utterance_end per utterance: it is closed once, on the VAD end event.
- Pre-roll: recent frames are kept in a ring buffer, so the audio sent to STT starts
  300 ms before the speech the VAD confirmed.
- The transcript holds what was actually played: whole sentences heard, then
  "[interrupted during: '...']" for the sentence that was cut. `record_played` passes
  that back to the pipeline's session history.
"""

from __future__ import annotations

import asyncio
import collections
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Awaitable, Callable, Protocol

import numpy as np

from src.log import log_event
from src.models import Session
from src.voice.audio import FRAME_MS, SAMPLE_RATE
from src.voice.vad import VadConfig, VadEvent, VadTracker

NOT_HEARD = "Sorry, I didn't catch that. Could you say it again?"
TURN_FAILED = "Sorry, something went wrong on our side. Let me connect you to someone from our team."
NOT_PLAYED = "[not played: caller kept talking]"
PIECE_SAMPLES = 800  # 50 ms: playback is written in pieces this size, so a duck or cancel takes effect quickly


class State(str, Enum):
    LISTENING = "LISTENING"
    USER_SPEAKING = "USER_SPEAKING"
    ENDPOINTING = "ENDPOINTING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    SPEAKING = "SPEAKING"
    DUCKED = "DUCKED"
    INTERRUPTED = "INTERRUPTED"


# --- events ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class AudioFrame:
    samples: np.ndarray
    wall: float          # perf_counter when the frame arrived


@dataclass(frozen=True)
class Speak:
    text: str            # assistant speaks without a user turn (greeting)


@dataclass(frozen=True)
class SttDone:
    turn_id: int
    text: str | None     # None: every STT provider failed


@dataclass(frozen=True)
class ReplyReady:
    turn_id: int
    text: str
    pipeline_turn: int | None


@dataclass(frozen=True)
class TurnFailed:
    turn_id: int
    error: str


@dataclass(frozen=True)
class SentenceStarted:
    turn_id: int
    index: int
    text: str


@dataclass(frozen=True)
class SentenceDone:
    turn_id: int
    index: int


@dataclass(frozen=True)
class AudioOut:
    turn_id: int
    wall: float


@dataclass(frozen=True)
class PlaybackDone:
    turn_id: int


@dataclass(frozen=True)
class Hangup:
    pass


@dataclass(frozen=True)
class _Frame:
    samples: np.ndarray
    t_ms: float          # stream time at the end of the frame (the VAD's clock)
    wall: float


class Player(Protocol):
    async def write(self, audio: np.ndarray) -> None: ...


@dataclass
class Turn:
    turn_id: int
    marks: dict[str, float] = field(default_factory=dict)    # perf_counter per stage
    user_text: str | None = None
    reply_text: str | None = None
    pipeline_turn: int | None = None
    sentences: dict[int, str] = field(default_factory=dict)  # started
    done: set[int] = field(default_factory=set)              # fully played
    played_any: bool = False


def session_recorder(session: Session) -> Callable[[int, str, str], None]:
    """record_played callback: put what was actually played into the pipeline's history."""
    def record(pipeline_turn: int, played: str, status: str) -> None:
        for entry in reversed(session.history):
            if entry.get("turn") == pipeline_turn and entry.get("role") == "assistant":
                entry.setdefault("generated", entry["text"])
                entry["text"], entry["status"] = played, status
                return
    return record


class Coordinator:
    def __init__(
        self,
        *,
        vad_prob: Callable[[np.ndarray], float],
        transcribe: Callable[..., Awaitable[Any]],     # (audio, turn_id=) -> Transcript | None
        respond: Callable[[str], Awaitable[Any]],      # (text) -> pipeline Reply (.text, .turn_id)
        speak: Callable[..., AsyncIterator[Any]],      # (text, turn_id=) -> SpeechChunk stream
        player: Player,
        vad_config: VadConfig = VadConfig(),
        preroll_ms: float = 300,
        record_played: Callable[[int, str, str], None] | None = None,
    ):
        self._vad_prob, self._transcribe, self._respond, self._speak = vad_prob, transcribe, respond, speak
        self.player = player
        self.tracker = VadTracker(vad_config)
        self.preroll_ms = preroll_ms
        self.record_played = record_played

        self.queue: asyncio.Queue = asyncio.Queue()
        self.state = State.LISTENING
        self.turn_id = 0
        self.turns: dict[int, Turn] = {}
        self.transcript: list[dict[str, Any]] = []     # what the caller said and what was actually played
        self.utterance_ends = 0

        # Long enough to reach back to the pre-roll at onset, and to the last speech frame at end.
        ring_ms = max(vad_config.onset_ms + preroll_ms, vad_config.hangover_ms)
        self._ring: collections.deque[_Frame] = collections.deque(maxlen=math.ceil(ring_ms / FRAME_MS) + 2)
        self._utterance: list[np.ndarray] | None = None
        self._last_audio: np.ndarray | None = None     # audio of the turn being transcribed/answered
        self._carry: list[np.ndarray] = []             # audio of a superseded turn, put before the next one
        self._unpaused = asyncio.Event()
        self._unpaused.set()
        self._tasks: dict[str, asyncio.Task] = {}      # "stt" | "respond" | "speak", current turn only
        self._speaking_turn: int | None = None          # turn whose reply is playing or about to
        self._playback_finished = False

    # --- public ------------------------------------------------------------------------------

    def post(self, event: Any) -> None:
        self.queue.put_nowait(event)

    def feed(self, samples: np.ndarray) -> None:
        """One 512-sample frame from the microphone (or a scenario clip)."""
        self.post(AudioFrame(samples, time.perf_counter()))

    @property
    def idle(self) -> bool:
        """Nothing in progress: listening, no speech being tracked, no task running."""
        return (self.state == State.LISTENING and not self.tracker.in_utterance
                and all(task.done() for task in self._tasks.values()))

    async def run(self) -> None:
        try:
            while True:
                event = await self.queue.get()
                if isinstance(event, Hangup):
                    break
                self._handle(event)
        finally:
            tasks = list(self._tasks.values())
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            log_event("call_end", turn_id=self.turn_id, state=self.state.value, utterance_ends=self.utterance_ends)

    # --- helpers -----------------------------------------------------------------------------

    def _set(self, state: State, reason: str) -> None:
        if state != self.state:
            log_event("state", turn_id=self.turn_id, frm=self.state.value, to=state.value, reason=reason)
            self.state = state

    def _turn(self, turn_id: int) -> Turn:
        return self.turns.setdefault(turn_id, Turn(turn_id))

    def _mark(self, turn_id: int, stage: str, wall: float | None = None) -> None:
        self._turn(turn_id).marks.setdefault(stage, time.perf_counter() if wall is None else wall)

    def _cancel(self, *names: str) -> None:
        for name in names or tuple(self._tasks):
            task = self._tasks.pop(name, None)
            if task is not None and not task.done():
                task.cancel()
                log_event("task_cancelled", turn_id=self.turn_id, task=name)

    def _start(self, name: str, coro: Awaitable[Any]) -> None:
        self._cancel(name)
        self._tasks[name] = asyncio.create_task(coro)

    def _new_turn(self, reason: str) -> None:
        self._cancel()  # every task of the previous turn
        self.turn_id += 1
        self._turn(self.turn_id)
        log_event("call_turn", turn_id=self.turn_id, reason=reason)

    def _stale(self, event: Any) -> bool:
        if event.turn_id != self.turn_id:
            log_event("stale_result", result=type(event).__name__, event_turn=event.turn_id, current_turn=self.turn_id)
            return True
        return False

    # --- events ------------------------------------------------------------------------------

    def _handle(self, event: Any) -> None:
        if isinstance(event, AudioFrame):
            self._on_frame(event)
        elif isinstance(event, Speak):
            if self.state == State.LISTENING:
                self._set(State.THINKING, "speak")
                self._play(self.turn_id, event.text, None)
        elif isinstance(event, SttDone):
            self._on_stt(event)
        elif isinstance(event, ReplyReady):
            self._on_reply(event)
        elif isinstance(event, TurnFailed):
            if not self._stale(event) and self.state == State.THINKING:
                log_event("turn_failed", turn_id=event.turn_id, error=event.error)
                self._play(event.turn_id, TURN_FAILED, None)
        elif isinstance(event, SentenceStarted):
            if event.turn_id == self._speaking_turn:
                self._turn(event.turn_id).sentences[event.index] = event.text
        elif isinstance(event, SentenceDone):
            if event.turn_id == self._speaking_turn:
                self._turn(event.turn_id).done.add(event.index)
        elif isinstance(event, AudioOut):
            self._on_audio_out(event)
        elif isinstance(event, PlaybackDone):
            self._on_playback_done(event)

    def _on_frame(self, event: AudioFrame) -> None:
        vad_events = self.tracker.update(self._vad_prob(event.samples))
        frame = _Frame(event.samples, self.tracker.t_ms, event.wall)
        self._ring.append(frame)
        if self._utterance is not None:
            self._utterance.append(frame.samples)
        for vad_event in vad_events:
            self._on_vad(vad_event)

    def _on_vad(self, e: VadEvent) -> None:
        log_event("vad", kind=e.kind, t_ms=round(e.t_ms), state=self.state.value, turn_id=self.turn_id)
        s = self.state
        if e.kind in ("onset", "resume"):
            if s == State.LISTENING and e.kind == "onset":
                self._new_turn("speech")
                self._open_utterance(e)
                self._set(State.USER_SPEAKING, "onset")
            elif s in (State.TRANSCRIBING, State.THINKING):
                # The caller started talking again before we answered: this turn is superseded
                # and its audio goes in front of the new utterance.
                self._carry = [self._last_audio] if self._last_audio is not None else []
                if self._speaking_turn is not None:
                    self._record_assistant(self._speaking_turn, NOT_PLAYED, "not_played")
                self._stop_playback()
                self._new_turn("caller_continued")
                self._open_utterance(e)
                self._set(State.USER_SPEAKING, "caller_continued")
            elif s == State.SPEAKING:
                self._open_utterance(e)
                self._unpaused.clear()
                self._set(State.DUCKED, e.kind)
            elif s == State.ENDPOINTING and e.kind == "resume":
                self._set(State.USER_SPEAKING, "resume")
        elif e.kind == "commit":
            if s == State.DUCKED:
                self._barge_in()
        elif e.kind == "pause":
            if s == State.USER_SPEAKING:
                self._set(State.ENDPOINTING, "pause")
            elif s == State.DUCKED:
                # Speech stopped before commit: a blip (cough, "umm"). Not a turn.
                self._utterance = None
                log_event("barge_in_rejected", turn_id=self.turn_id, reason="paused_before_commit")
                if self._playback_finished:
                    self._finish_playback("blip_after_playback")
                else:
                    self._unpaused.set()
                    self._set(State.SPEAKING, "blip")
        elif e.kind == "end":
            if s in (State.USER_SPEAKING, State.ENDPOINTING) and self._utterance is not None:
                self._close_utterance(e)

    def _open_utterance(self, e: VadEvent) -> None:
        start = e.speech_start_ms - self.preroll_ms
        preroll = [f.samples for f in self._ring if f.t_ms > start]
        self._utterance = self._carry + preroll
        log_event("utterance_start", turn_id=self.turn_id, speech_start_ms=round(e.speech_start_ms),
                  frames_from_ring=len(preroll), carried=len(self._carry))
        self._carry = []

    def _close_utterance(self, e: VadEvent) -> None:
        audio = np.concatenate(self._utterance) if self._utterance else np.zeros(0, dtype=np.float32)
        self._utterance = None
        self._last_audio = audio
        self.utterance_ends += 1
        turn_id = self.turn_id
        last = next((f for f in reversed(self._ring) if f.t_ms <= e.last_speech_ms), None)
        self._mark(turn_id, "speech_end", last.wall if last is not None else None)
        self._mark(turn_id, "endpoint")
        log_event("utterance_end", turn_id=turn_id, seconds=round(len(audio) / SAMPLE_RATE, 2),
                  last_speech_ms=round(e.last_speech_ms))
        self._set(State.TRANSCRIBING, "end")
        self._start("stt", self._run_stt(turn_id, audio))

    def _barge_in(self) -> None:
        old = self._speaking_turn
        if old is not None:
            if self._playback_finished:
                self._record_assistant(old, self._played_text(old, interrupted=False), "played")
            else:
                played = self._played_text(old, interrupted=True)
                log_event("barge_in", turn_id=old, played=played)
                self._record_assistant(old, played, "interrupted")
        self._set(State.INTERRUPTED, "commit")
        self._stop_playback()
        self._new_turn("barge_in")
        self._set(State.USER_SPEAKING, "barge_in")

    def _stop_playback(self) -> None:
        self._cancel("speak")
        self._speaking_turn = None
        self._playback_finished = False
        self._unpaused.set()

    # --- STT -> pipeline -> TTS ----------------------------------------------------------------

    async def _run_stt(self, turn_id: int, audio: np.ndarray) -> None:
        result = await self._transcribe(audio, turn_id=turn_id)
        self.post(SttDone(turn_id, None if result is None else result.text))

    def _on_stt(self, event: SttDone) -> None:
        if self._stale(event) or self.state != State.TRANSCRIBING:
            return
        self._mark(event.turn_id, "stt_done")
        if event.text is None:
            log_event("stt_failed", turn_id=event.turn_id)
            self._set(State.THINKING, "stt_failed")
            self._play(event.turn_id, NOT_HEARD, None)
            return
        text = event.text.strip()
        log_event("transcript", turn_id=event.turn_id, text=text)
        if not text:
            log_event("empty_transcript", turn_id=event.turn_id)
            self._set(State.LISTENING, "empty_transcript")
            return
        self._turn(event.turn_id).user_text = text
        self.transcript.append({"turn_id": event.turn_id, "role": "user", "text": text})
        self._set(State.THINKING, "transcript")
        self._start("respond", self._run_respond(event.turn_id, text))

    async def _run_respond(self, turn_id: int, text: str) -> None:
        try:
            reply = await self._respond(text)
        except Exception as exc:  # CancelledError is not an Exception: a barge-in still stops this
            self.post(TurnFailed(turn_id, f"{type(exc).__name__}: {exc}"[:200]))
            return
        self.post(ReplyReady(turn_id, reply.text, getattr(reply, "turn_id", None)))

    def _on_reply(self, event: ReplyReady) -> None:
        if self._stale(event) or self.state != State.THINKING:
            # The pipeline finished a turn the caller talked over: its history must not
            # claim the caller heard the reply.
            if event.pipeline_turn is not None and self.record_played is not None:
                self.record_played(event.pipeline_turn, NOT_PLAYED, "not_played")
            return
        self._play(event.turn_id, event.text, event.pipeline_turn)

    def _play(self, turn_id: int, text: str, pipeline_turn: int | None) -> None:
        turn = self._turn(turn_id)
        turn.reply_text, turn.pipeline_turn = text, pipeline_turn
        turn.sentences, turn.done, turn.played_any = {}, set(), False
        self._mark(turn_id, "reply_ready")
        self._speaking_turn = turn_id
        self._playback_finished = False
        self._start("speak", self._run_speak(turn_id, text))

    async def _run_speak(self, turn_id: int, text: str) -> None:
        index, first = None, True
        async for chunk in self._speak(text, turn_id=turn_id):
            if chunk.sentence_index != index:
                if index is not None:
                    self.post(SentenceDone(turn_id, index))
                index = chunk.sentence_index
                self.post(SentenceStarted(turn_id, index, chunk.sentence))
            for start in range(0, len(chunk.audio), PIECE_SAMPLES):
                await self._unpaused.wait()
                await self.player.write(chunk.audio[start:start + PIECE_SAMPLES])
                if first:
                    first = False
                    self.post(AudioOut(turn_id, time.perf_counter()))
        if index is not None:
            self.post(SentenceDone(turn_id, index))
        self.post(PlaybackDone(turn_id))

    def _on_audio_out(self, event: AudioOut) -> None:
        if event.turn_id != self._speaking_turn:
            return
        self._mark(event.turn_id, "audio_out", event.wall)
        self._turn(event.turn_id).played_any = True
        log_event("audio_out", turn_id=event.turn_id, since_speech_end_ms=self.latency(event.turn_id))
        if self.state == State.THINKING:
            self._set(State.SPEAKING, "first_audio")

    def _on_playback_done(self, event: PlaybackDone) -> None:
        if event.turn_id != self._speaking_turn:
            log_event("stale_result", result="PlaybackDone", event_turn=event.turn_id, current_turn=self.turn_id)
            return
        if self.state == State.DUCKED:
            self._playback_finished = True  # the commit or the blip decides what happens next
            return
        self._finish_playback("playback_done")

    def _finish_playback(self, reason: str) -> None:
        turn_id = self._speaking_turn
        self._record_assistant(turn_id, self._played_text(turn_id, interrupted=False), "played")
        self._tasks.pop("speak", None)
        self._speaking_turn = None
        self._playback_finished = False
        self._set(State.LISTENING, reason)

    # --- what was actually played --------------------------------------------------------------

    def _played_text(self, turn_id: int, *, interrupted: bool) -> str:
        turn = self._turn(turn_id)
        heard = [turn.sentences[i] for i in sorted(turn.done) if i in turn.sentences]
        if not interrupted:
            return " ".join(heard)
        if not turn.played_any:
            return "[interrupted before speaking]"
        cut = [turn.sentences[i] for i in sorted(turn.sentences) if i not in turn.done]
        return " ".join(heard + [f"[interrupted during: '{cut[0]}']" if cut else "[interrupted]"])

    def _record_assistant(self, turn_id: int, text: str, status: str) -> None:
        self.transcript.append({"turn_id": turn_id, "role": "assistant", "text": text, "status": status})
        log_event("assistant_played", turn_id=turn_id, status=status, text=text)
        pipeline_turn = self._turn(turn_id).pipeline_turn
        if self.record_played is not None and pipeline_turn is not None and status != "played":
            self.record_played(pipeline_turn, text, status)

    def latency(self, turn_id: int) -> dict[str, float]:
        """Each mark in ms after speech_end (empty for a turn with no user speech, e.g. the greeting)."""
        marks = self._turn(turn_id).marks
        base = marks.get("speech_end")
        if base is None:
            return {}
        return {stage: round((t - base) * 1000, 1) for stage, t in marks.items()}
