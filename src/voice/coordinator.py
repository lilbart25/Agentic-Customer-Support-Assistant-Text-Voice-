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
- End of turn: after STT, a transcript that ends mid-thought (endpointing.py: trailing
  connector, filler or comma) is held in LISTENING for up to 1.5 s. If the caller goes on,
  both parts are transcribed together as one turn; if not, the held text is answered.
- A task that dies without reporting (an exception, or a cancel the coordinator didn't
  make) is caught by a done-callback; one that hangs is caught by a watchdog checked on
  every frame (STT 10 s, pipeline 15 s, playback 8 s without progress). Recovery: STT ->
  "didn't catch that", pipeline -> handoff line, playback -> the pre-recorded apology.
  No turn waits forever.
- The transcript holds what was actually played: whole sentences heard, then
  "[interrupted during: '...']" for the sentence that was cut. `record_played` passes
  that back to the pipeline's session history.
"""

from __future__ import annotations

import asyncio
import collections
import functools
import math
import time
import traceback
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Awaitable, Callable, Protocol

import numpy as np

from src.log import log_event
from src.models import Session
from src.voice.audio import FRAME_MS, SAMPLE_RATE, load_clip
from src.voice.endpointing import HOLD_S, ends_mid_thought
from src.voice.tts import APOLOGY_CLIP, APOLOGY_TEXT, SpeechChunk
from src.voice.vad import VadConfig, VadEvent, VadTracker

NOT_HEARD = "Sorry, I didn't catch that. Could you say it again?"
TURN_FAILED = "Sorry, something went wrong on our side. Let me connect you to someone from our team."
NOT_PLAYED = "[not played: caller kept talking]"
# Watchdog limits. Each provider has its own timeouts; these catch anything that still
# doesn't come back (a stuck cleanup, a hung library call), so no turn waits forever.
STT_LIMIT_S = 10.0       # STT chain deadline is 8 s
RESPOND_LIMIT_S = 15.0   # pipeline: 4 LLM calls, each with its own retries
SPEAK_STALL_S = 8.0      # no audio progress; TTS worst case per sentence is ~6.5 s (2 s edge + 4 s offline)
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
    stages: dict[str, float] = field(default_factory=dict)   # pipeline marks as perf_counter times
    info: dict[str, Any] = field(default_factory=dict)       # intent, agent, blocked


@dataclass(frozen=True)
class HoldExpired:
    turn_id: int


@dataclass(frozen=True)
class TaskEnded:
    turn_id: int
    name: str            # stt | hold | respond | speak
    error: str           # it raised, or something other than the coordinator cancelled it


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
    wall: float          # first piece written to the player
    first_chunk: float   # first TTS chunk received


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
    info: dict[str, Any] = field(default_factory=dict)       # from the pipeline reply: intent, agent, blocked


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
        handoff: Callable[[str], None] | None = None,       # (reason) when we tell the caller a human takes over
        mid_thought: Callable[[str], str | None] | None = ends_mid_thought,  # None: never hold
        hold_s: float = HOLD_S,
        limits: tuple[float, float, float] = (STT_LIMIT_S, RESPOND_LIMIT_S, SPEAK_STALL_S),
    ):
        self._vad_prob, self._transcribe, self._respond, self._speak = vad_prob, transcribe, respond, speak
        self.player = player
        self.tracker = VadTracker(vad_config)
        self.preroll_ms = preroll_ms
        self.record_played = record_played
        self.handoff = handoff
        self._handed_off: set[int] = set()
        self.mid_thought, self.hold_s = mid_thought, hold_s
        self.stt_limit_s, self.respond_limit_s, self.speak_stall_s = limits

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
        self._held: str | None = None                  # transcript waiting for the caller to go on
        self._unpaused = asyncio.Event()
        self._unpaused.set()
        self._tasks: dict[str, asyncio.Task] = {}      # "stt" | "hold" | "respond" | "speak", current turn only
        self._speaking_turn: int | None = None          # turn whose reply is playing or about to
        self._playback_finished = False
        self._state_since = time.perf_counter()
        self._speak_progress = 0.0                      # heartbeat: last time the speak task made progress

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
            self._state_since = time.perf_counter()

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
        task = asyncio.create_task(coro)
        task.add_done_callback(functools.partial(self._task_done, name, self.turn_id))
        self._tasks[name] = task

    def _task_done(self, name: str, turn_id: int, task: asyncio.Task) -> None:
        """A task ended. Normal ends report through their own events; this catches the rest."""
        if task.cancelled():
            if self._tasks.get(name) is not task:
                return  # cancelled by us: _cancel() unregisters before cancelling
            error = "cancelled by something other than the coordinator"
        elif task.exception() is not None:
            exc = task.exception()
            where = " <- ".join(f"{f.name}:{f.lineno}" for f in reversed(traceback.extract_tb(exc.__traceback__)))
            error = f"{type(exc).__name__}: {exc}"[:200] + " | " + where[:300]
        else:
            return
        self.post(TaskEnded(turn_id, name, error))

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
        elif isinstance(event, HoldExpired):
            self._on_hold_expired(event)
        elif isinstance(event, TaskEnded):
            self._on_task_ended(event)
        elif isinstance(event, TurnFailed):
            if not self._stale(event) and self.state == State.THINKING:
                log_event("turn_failed", turn_id=event.turn_id, error=event.error)
                self._play(event.turn_id, TURN_FAILED, None)
        elif isinstance(event, SentenceStarted):
            if event.turn_id == self._speaking_turn:
                self._turn(event.turn_id).sentences[event.index] = event.text
                if event.text == APOLOGY_TEXT:
                    self._hand_off(event.turn_id, "tts_unavailable")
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
        self._watchdog(event.wall)

    def _watchdog(self, now: float) -> None:
        """Checked on every frame (every 32 ms of the call)."""
        if self.state == State.TRANSCRIBING and now - self._state_since > self.stt_limit_s:
            log_event("watchdog", turn_id=self.turn_id, task="stt", limit_s=self.stt_limit_s)
            self._cancel("stt")
            self._on_stt(SttDone(self.turn_id, None))
        elif (self.state == State.THINKING and self._speaking_turn is None
              and now - self._state_since > self.respond_limit_s):
            log_event("watchdog", turn_id=self.turn_id, task="respond", limit_s=self.respond_limit_s)
            self._cancel("respond")
            self._play(self.turn_id, TURN_FAILED, None)
        elif (self._speaking_turn is not None and self.state in (State.THINKING, State.SPEAKING)
              and now - self._speak_progress > self.speak_stall_s):
            log_event("watchdog", turn_id=self._speaking_turn, task="speak", limit_s=self.speak_stall_s)
            self._on_task_ended(TaskEnded(self._speaking_turn, "speak", "stalled"))

    def _on_vad(self, e: VadEvent) -> None:
        log_event("vad", kind=e.kind, t_ms=round(e.t_ms), state=self.state.value, turn_id=self.turn_id)
        s = self.state
        if e.kind in ("onset", "resume"):
            if s == State.LISTENING and e.kind == "onset":
                reason = "speech"
                if self._held is not None:
                    # The caller went on after a mid-thought pause: one turn, transcribed together.
                    self._carry = [self._last_audio] if self._last_audio is not None else []
                    self._held, reason = None, "continued_after_hold"
                self._new_turn(reason)
                self._open_utterance(e)
                self._set(State.USER_SPEAKING, reason)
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
        why = self.mid_thought(text) if self.mid_thought is not None else None
        if why is not None:
            self._held = text
            log_event("endpoint_hold", turn_id=event.turn_id, why=why, text=text, hold_s=self.hold_s)
            self._set(State.LISTENING, "hold")
            self._start("hold", self._run_hold(event.turn_id))
            return
        self._answer(event.turn_id, text, "transcript")

    async def _run_hold(self, turn_id: int) -> None:
        await asyncio.sleep(self.hold_s)
        self.post(HoldExpired(turn_id))

    def _on_hold_expired(self, event: HoldExpired) -> None:
        if self._stale(event) or self.state != State.LISTENING or self._held is None:
            return
        text, self._held = self._held, None
        self._mark(event.turn_id, "hold_expired")
        log_event("endpoint_hold_expired", turn_id=event.turn_id, text=text)
        self._answer(event.turn_id, text, "hold_expired")

    def _answer(self, turn_id: int, text: str, reason: str) -> None:
        self._turn(turn_id).user_text = text
        self.transcript.append({"turn_id": turn_id, "role": "user", "text": text})
        self._set(State.THINKING, reason)
        self._start("respond", self._run_respond(turn_id, text))

    async def _run_respond(self, turn_id: int, text: str) -> None:
        started = time.perf_counter()
        try:
            reply = await self._respond(text)
        except Exception as exc:  # CancelledError is not an Exception: a barge-in still stops this
            self.post(TurnFailed(turn_id, f"{type(exc).__name__}: {exc}"[:200]))
            return
        # The pipeline reports its stage marks in ms from its own start; make them absolute.
        stages = {stage: started + ms / 1000 for stage, ms in (getattr(reply, "marks_ms", None) or {}).items()
                  if stage != "total"}
        info = {key: getattr(reply, key) for key in ("intent", "agent", "blocked") if hasattr(reply, key)}
        self.post(ReplyReady(turn_id, reply.text, getattr(reply, "turn_id", None), stages, info))

    def _on_reply(self, event: ReplyReady) -> None:
        if self._stale(event) or self.state != State.THINKING:
            # The pipeline finished a turn the caller talked over: its history must not
            # claim the caller heard the reply.
            if event.pipeline_turn is not None and self.record_played is not None:
                self.record_played(event.pipeline_turn, NOT_PLAYED, "not_played")
            return
        for stage, wall in event.stages.items():
            self._mark(event.turn_id, stage, wall)
        self._turn(event.turn_id).info = dict(event.info)
        self._play(event.turn_id, event.text, event.pipeline_turn)

    def _play(self, turn_id: int, text: str, pipeline_turn: int | None,
              chunks: AsyncIterator[Any] | None = None) -> None:
        turn = self._turn(turn_id)
        turn.reply_text, turn.pipeline_turn = text, pipeline_turn
        if text == TURN_FAILED:
            self._hand_off(turn_id, "voice_turn_failed")
        turn.sentences, turn.done, turn.played_any = {}, set(), False
        self._mark(turn_id, "reply_ready")
        self._speaking_turn = turn_id
        self._playback_finished = False
        self._speak_progress = time.perf_counter()
        self._start("speak", self._run_speak(turn_id, chunks or self._speak(text, turn_id=turn_id)))

    async def _run_speak(self, turn_id: int, chunks: AsyncIterator[Any]) -> None:
        index, first = None, True
        first_chunk = None
        async for chunk in chunks:
            first_chunk = first_chunk or time.perf_counter()
            if chunk.sentence_index != index:
                if index is not None:
                    self.post(SentenceDone(turn_id, index))
                index = chunk.sentence_index
                self.post(SentenceStarted(turn_id, index, chunk.sentence))
            for start in range(0, len(chunk.audio), PIECE_SAMPLES):
                if not self._unpaused.is_set():
                    await self._unpaused.wait()
                    self._speak_progress = time.perf_counter()  # a duck is not a stall
                await self.player.write(chunk.audio[start:start + PIECE_SAMPLES])
                self._speak_progress = time.perf_counter()
                if first:
                    first = False
                    self.post(AudioOut(turn_id, time.perf_counter(), first_chunk))
        if index is not None:
            self.post(SentenceDone(turn_id, index))
        self.post(PlaybackDone(turn_id))

    def _on_task_ended(self, event: TaskEnded) -> None:
        """A task died without reporting: recover so the turn still ends in audio, never hangs."""
        log_event("task_failed", turn_id=event.turn_id, task=event.name, error=event.error)
        if event.name == "speak":
            if event.turn_id != self._speaking_turn:
                return
            turn = self._turn(event.turn_id)
            if turn.played_any:
                self._record_assistant(event.turn_id, self._played_text(event.turn_id, interrupted=True), "failed")
            if turn.reply_text == APOLOGY_TEXT:  # the apology itself could not be played: give up on audio
                self._finish_playback("apology_failed", record=False)
                return
            if self.state == State.DUCKED:
                self._unpaused.set()
            self._set(State.THINKING, "speak_failed")
            self._play(event.turn_id, APOLOGY_TEXT, None, self._apology())
            return
        if self._stale(event):
            return
        if event.name == "stt" and self.state == State.TRANSCRIBING:
            self._on_stt(SttDone(event.turn_id, None))
        elif event.name == "respond" and self.state == State.THINKING:
            self._play(event.turn_id, TURN_FAILED, None)
        elif event.name == "hold":
            self._on_hold_expired(HoldExpired(event.turn_id))

    async def _apology(self) -> AsyncIterator[SpeechChunk]:
        yield SpeechChunk(0, APOLOGY_TEXT, load_clip(APOLOGY_CLIP), "apology_clip")

    def _hand_off(self, turn_id: int, reason: str) -> None:
        """The caller is being told a human takes over: record it once per turn."""
        if turn_id in self._handed_off:
            return
        self._handed_off.add(turn_id)
        log_event("voice_handoff", turn_id=turn_id, reason=reason)
        if self.handoff is not None:
            self.handoff(reason)

    def _on_audio_out(self, event: AudioOut) -> None:
        if event.turn_id != self._speaking_turn:
            return
        self._mark(event.turn_id, "tts_first_chunk", event.first_chunk)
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

    def _finish_playback(self, reason: str, record: bool = True) -> None:
        turn_id = self._speaking_turn
        if record:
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
