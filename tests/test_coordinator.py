"""Coordinator state machine with scripted VAD probabilities and fake STT / pipeline / TTS.

Each frame carries its own speech probability in sample 0 and its index in sample 1, so
the tests decide exactly what the VAD sees and can check which frames reached STT.
Playback goes through a gated player: audio is only "played" when the test allows it, so
a barge-in can be placed at an exact point of the reply.

Default VadConfig at 32 ms frames: onset 8 frames, commit 25, pause 10, hangover 19.
"""

import asyncio
import json
import logging

import numpy as np
import pytest

from src.models import Session
from src.voice.coordinator import (NOT_HEARD, NOT_PLAYED, PIECE_SAMPLES, TURN_FAILED, Coordinator, Speak, State, SttDone,
                                   session_recorder)
from src.voice.audio import FRAME_SAMPLES
from src.voice.tts import APOLOGY_TEXT, SpeechChunk

SPEECH, QUIET = 0.9, 0.0
SENTENCE_PIECES = 4  # each fake sentence is 4 playback pieces long


class Text:
    def __init__(self, text):
        self.text = text


class Reply:
    """Shaped like pipeline.Reply: stage marks are ms from the start of handle_turn."""

    def __init__(self, text, turn_id):
        self.text, self.turn_id = text, turn_id
        self.intent, self.agent, self.blocked = "order_status", "tool", False
        # zero-length stages: the fake returns at once, so any real duration here would be invented
        self.marks_ms = {"guard_done": 0.0, "route_done": 0.0, "agent_done": 0.0, "output_guard_done": 0.0,
                         "total": 0.0}


class FakeSTT:
    """Returns scripted transcripts in order; holds each call until released if gated."""

    def __init__(self, *texts, gated=False):
        self.texts, self.calls, self.gated = list(texts), [], gated
        self.release = asyncio.Event()

    async def __call__(self, audio, *, turn_id):
        self.calls.append((turn_id, audio))
        text = self.texts.pop(0)
        if self.gated:
            await self.release.wait()
        return None if text is None else Text(text)


class FakePipeline:
    def __init__(self, reply="First sentence. Second sentence.", *, gated=False, error=None, session=None):
        self.reply, self.gated, self.error, self.session = reply, gated, error, session
        self.calls, self.cancelled = [], 0
        self.release = asyncio.Event()

    async def __call__(self, text):
        self.calls.append(text)
        try:
            if self.gated:
                await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if self.error:
            raise self.error
        turn = len(self.calls)
        if self.session is not None:  # what pipeline.handle_turn writes
            self.session.history += [{"turn": turn, "role": "user", "text": text},
                                     {"turn": turn, "role": "assistant", "text": self.reply}]
        return Reply(self.reply, turn)


async def fake_speak(text, *, turn_id):
    for index, sentence in enumerate(s for s in text.replace(". ", ".|").split("|") if s):
        for piece in range(SENTENCE_PIECES):
            await asyncio.sleep(0)
            yield SpeechChunk(index, sentence, np.full(PIECE_SAMPLES, index * 10 + piece, dtype=np.float32), "fake")


class GatedPlayer:
    def __init__(self):
        self.written = []
        self.permits = asyncio.Semaphore(0)

    def allow(self, pieces):
        for _ in range(pieces):
            self.permits.release()

    async def write(self, audio):
        await self.permits.acquire()
        self.written.append(audio)


def frame(prob, index):
    samples = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    samples[0], samples[1] = prob, index
    return samples


class Call:
    def __init__(self, stt=None, pipeline=None, session=None, speak=fake_speak, **options):
        self.stt = stt or FakeSTT("where is DH-1004")
        self.pipeline = pipeline or FakePipeline()
        self.player = GatedPlayer()
        self.session = session
        self.coord = Coordinator(vad_prob=lambda f: float(f[0]), transcribe=self.stt, respond=self.pipeline,
                                 speak=speak, player=self.player,
                                 record_played=session_recorder(session) if session else None, **options)
        self.index = 0
        self.states = [self.coord.state]   # every transition, including the instant INTERRUPTED
        set_state = self.coord._set

        def record(state, reason):
            set_state(state, reason)
            if self.states[-1] != state:
                self.states.append(state)
        self.coord._set = record

    async def __aenter__(self):
        self.task = asyncio.create_task(self.coord.run())
        return self

    async def __aexit__(self, *exc):
        if self.task.done():  # the coordinator loop must never die on its own
            self.task.result()
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def settle(self):
        for _ in range(60):
            await asyncio.sleep(0)

    async def feed(self, prob, n):
        for _ in range(n):
            self.coord.feed(frame(prob, self.index))
            self.index += 1
            await self.settle()

    async def utterance(self, speech_frames=20):
        await self.feed(SPEECH, speech_frames)
        await self.feed(QUIET, 20)  # past the 19-frame hangover

    async def play(self, pieces):
        self.player.allow(pieces)
        await self.settle()

    def assistant(self):
        return [t for t in self.coord.transcript if t["role"] == "assistant"]


def run(test):
    return asyncio.run(test())


# --- scenario 1 shape: assistant speaks, caller silent ------------------------------------------

def test_silence_through_full_playback():
    async def test():
        async with Call() as call:
            call.coord.post(Speak("Welcome to Dhun Audio. How can I help?"))
            await call.settle()
            for _ in range(2 * SENTENCE_PIECES):
                await call.feed(QUIET, 1)
                await call.play(1)
            assert call.coord.state == State.LISTENING
            assert call.states == [State.LISTENING, State.THINKING, State.SPEAKING, State.LISTENING]
            assert call.assistant() == [{"turn_id": 0, "role": "assistant", "status": "played",
                                         "text": "Welcome to Dhun Audio. How can I help?"}]
            assert call.coord.turn_id == 0 and call.stt.calls == []
    run(test)


def test_one_full_turn_and_its_latency_marks():
    async def test():
        async with Call() as call:
            await call.utterance()
            assert call.coord.state == State.THINKING and call.pipeline.calls == ["where is DH-1004"]
            await call.play(2 * SENTENCE_PIECES)
            assert call.coord.state == State.LISTENING and call.coord.utterance_ends == 1
            assert call.assistant()[0]["text"] == "First sentence. Second sentence."
            marks = call.coord.turns[1].marks
            order = ["speech_end", "endpoint", "stt_done", "guard_done", "route_done", "agent_done",
                     "output_guard_done", "reply_ready", "tts_first_chunk", "audio_out"]
            assert list(marks) == order and [marks[k] for k in order] == sorted(marks[k] for k in order)
            assert set(call.coord.latency(1)) == set(order)
            assert call.coord.turns[1].info == {"intent": "order_status", "agent": "tool", "blocked": False}
    run(test)


def test_preroll_reaches_stt():
    async def test():
        async with Call() as call:
            await call.feed(QUIET, 30)
            await call.utterance(speech_frames=20)  # speech starts at frame 30 = 960 ms
            _, audio = call.stt.calls[0]
            first_index = audio[1]
            # 300 ms before 960 ms is 660 ms: frames ending after it start at frame 20 (640-672 ms)
            assert first_index == 20
            assert len(audio) == (10 + 20 + 19) * FRAME_SAMPLES  # pre-roll + speech + 19-frame hangover
    run(test)


# --- scenario 2 shape: noise during playback ----------------------------------------------------

def test_short_noise_burst_does_not_duck():
    async def test():
        async with Call() as call:
            await call.utterance()
            await call.play(2)
            await call.feed(SPEECH, 4)  # 128 ms: below the 250 ms onset
            await call.feed(QUIET, 12)
            assert State.DUCKED not in call.states
            await call.play(2 * SENTENCE_PIECES)
            assert call.coord.state == State.LISTENING and call.coord.turn_id == 1
            assert len(call.player.written) == 2 * SENTENCE_PIECES
    run(test)


def test_blip_ducks_then_resumes_without_losing_or_repeating_audio():
    async def test():
        async with Call() as call:
            await call.utterance()
            await call.play(2)
            await call.feed(SPEECH, 12)  # onset at 8 frames, stops before the 25-frame commit
            assert call.coord.state == State.DUCKED
            call.player.allow(3)
            await call.settle()
            written_while_ducked = len(call.player.written)
            await call.feed(QUIET, 10)  # pause before commit -> blip
            assert call.coord.state == State.SPEAKING
            await call.play(2 * SENTENCE_PIECES)
            assert written_while_ducked <= 3  # the piece already in flight, nothing after
            pieces = [int(a[0]) for a in call.player.written]
            assert pieces == [0, 1, 2, 3, 10, 11, 12, 13]  # every piece once, in order
            assert call.coord.state == State.LISTENING and call.coord.turn_id == 1
            assert call.stt.calls and len(call.stt.calls) == 1
    run(test)


# --- scenario 3 shape: real interruption ---------------------------------------------------------

def test_barge_in_cancels_playback_and_starts_exactly_one_new_turn():
    async def test():
        session = Session("s1", "+919000000001")
        stt = FakeSTT("where is DH-1004", "wait, wrong order")
        pipeline = FakePipeline(session=session)
        async with Call(stt=stt, pipeline=pipeline, session=session) as call:
            await call.utterance()
            await call.play(SENTENCE_PIECES + 1)   # first sentence done, second started
            await call.feed(SPEECH, 30)             # onset (duck) then commit (interrupt)
            assert State.DUCKED in call.states and State.INTERRUPTED in call.states
            assert call.coord.state == State.USER_SPEAKING and call.coord.turn_id == 2
            assert "speak" not in call.coord._tasks
            await call.feed(QUIET, 20)
            assert call.coord.utterance_ends == 2 and len(stt.calls) == 2 and stt.calls[1][0] == 2
            assert pipeline.calls == ["where is DH-1004", "wait, wrong order"]
            first = call.assistant()[0]
            assert first["status"] == "interrupted"
            assert first["text"] == "First sentence. [interrupted during: 'Second sentence.']"
            assert session.history[1]["text"] == first["text"]
            assert session.history[1]["generated"] == "First sentence. Second sentence."
            await call.play(20)
            assert call.coord.state == State.LISTENING
            # nothing from turn 1 was played after the interruption
            assert len(call.player.written) == SENTENCE_PIECES + 1 + 2 * SENTENCE_PIECES
    run(test)


def test_barge_in_audio_includes_the_start_of_the_interruption():
    async def test():
        stt = FakeSTT("where is DH-1004", "wait")
        async with Call(stt=stt) as call:
            await call.utterance()
            await call.play(1)
            start = call.index
            await call.feed(SPEECH, 30)
            await call.feed(QUIET, 20)
            _, audio = stt.calls[1]
            assert audio[1] < start  # pre-roll from before the onset, not cut at the commit
    run(test)


def test_interruption_while_thinking_cancels_the_reply_task():
    async def test():
        stt = FakeSTT("where is DH-1004", "no, DH-1005")
        pipeline = FakePipeline(gated=True)
        async with Call(stt=stt, pipeline=pipeline) as call:
            await call.utterance()
            assert call.coord.state == State.THINKING
            await call.utterance()   # caller talks again before we answered
            assert pipeline.cancelled == 1
            assert call.coord.turn_id == 2 and stt.calls[1][0] == 2
            # the superseded turn's audio is carried into the new utterance
            assert len(stt.calls[1][1]) > len(stt.calls[0][1])
    run(test)


def test_stale_stt_result_is_discarded(caplog):
    caplog.set_level(logging.INFO, logger="dhun")

    async def test():
        stt = FakeSTT("where is DH-1004", "and DH-1005", gated=True)
        async with Call(stt=stt) as call:
            await call.utterance()
            assert call.coord.state == State.TRANSCRIBING
            await call.feed(SPEECH, 10)  # caller continues: turn 2 starts, turn 1's STT is cancelled
            assert call.coord.turn_id == 2
            call.coord.post(SttDone(1, "where is DH-1004"))  # a result that got out anyway
            await call.settle()
            assert call.pipeline.calls == []
            assert any(json.loads(r.message)["event"] == "stale_result" for r in caplog.records)
    run(test)


def test_reply_that_was_never_played_is_marked_in_session_history():
    async def test():
        session = Session("s1", "+919000000001")
        stt = FakeSTT("where is DH-1004", "sorry, DH-1005")
        pipeline = FakePipeline(session=session)
        async with Call(stt=stt, pipeline=pipeline, session=session) as call:
            await call.utterance()
            assert call.coord.state == State.THINKING  # reply ready, no audio written yet
            await call.feed(SPEECH, 10)
            assert session.history[1]["text"] == NOT_PLAYED and session.history[1]["status"] == "not_played"
            assert call.player.written == []
    run(test)


# --- one utterance_end, failures -------------------------------------------------------------------

def test_pause_inside_an_utterance_gives_one_utterance_end():
    async def test():
        async with Call() as call:
            await call.feed(SPEECH, 15)
            await call.feed(QUIET, 12)   # pause (10) but not end (19)
            assert call.coord.state == State.ENDPOINTING
            await call.feed(SPEECH, 10)
            assert call.coord.state == State.USER_SPEAKING
            await call.feed(QUIET, 40)
            assert call.coord.utterance_ends == 1 and len(call.stt.calls) == 1 and call.coord.turn_id == 1
    run(test)


@pytest.mark.parametrize("stt_text, error, spoken", [
    (None, None, NOT_HEARD),                              # every STT provider failed
    ("where is DH-1004", RuntimeError("boom"), TURN_FAILED),  # the pipeline raised
])
def test_failures_still_end_the_turn_in_audio(stt_text, error, spoken):
    async def test():
        async with Call(stt=FakeSTT(stt_text), pipeline=FakePipeline(error=error)) as call:
            await call.utterance()
            await call.play(20)
            assert call.coord.state == State.LISTENING
            assert call.assistant()[0]["text"] == spoken
    run(test)


def test_empty_transcript_goes_back_to_listening_without_a_reply():
    async def test():
        async with Call(stt=FakeSTT("  ")) as call:
            await call.utterance()
            assert call.coord.state == State.LISTENING and call.pipeline.calls == []
    run(test)


# --- lexical end-of-turn hold --------------------------------------------------------------------

def test_mid_thought_pause_is_held_and_both_parts_become_one_turn():
    async def test():
        stt = FakeSTT("mera order DH-1004 maklab", "mera order DH-1004 matlab kab aayega")
        async with Call(stt=stt, hold_s=5) as call:
            await call.utterance()
            assert call.coord.state == State.LISTENING and call.pipeline.calls == []   # held, not answered
            await call.utterance()                                                     # caller goes on
            assert call.pipeline.calls == ["mera order DH-1004 matlab kab aayega"]
            assert len(stt.calls[1][1]) > len(stt.calls[0][1])                         # first part carried
            user = [t["text"] for t in call.coord.transcript if t["role"] == "user"]
            assert user == ["mera order DH-1004 matlab kab aayega"]
    run(test)


def test_held_turn_is_answered_when_the_caller_stays_silent():
    async def test():
        async with Call(stt=FakeSTT("I want to return DH-1001 and"), hold_s=0.05) as call:
            await call.utterance()
            assert call.pipeline.calls == []
            await asyncio.sleep(0.1)
            await call.settle()
            assert call.pipeline.calls == ["I want to return DH-1001 and"]
            assert "hold_expired" in call.coord.turns[1].marks
    run(test)


def test_hold_can_be_switched_off():
    async def test():
        async with Call(stt=FakeSTT("mera order DH-1004 maklab"), mid_thought=None) as call:
            await call.utterance()
            assert call.pipeline.calls == ["mera order DH-1004 maklab"]
    run(test)


# --- a task that dies without reporting -----------------------------------------------------------

def test_playback_task_crash_plays_the_apology_instead_of_hanging():
    async def broken_speak(text, *, turn_id):
        yield SpeechChunk(0, "First sentence.", np.zeros(PIECE_SAMPLES, dtype=np.float32), "fake")
        raise RuntimeError("bug inside the TTS library")

    async def test():
        async with Call(speak=broken_speak) as call:
            await call.utterance()
            await call.play(1)
            assert call.coord.turns[1].reply_text == APOLOGY_TEXT   # the apology is queued to play
            assert not call.coord._tasks["speak"].done()
            await call.play(400)
            assert call.coord.state == State.LISTENING
            first, apology = call.assistant()
            assert first["status"] == "failed" and apology == {"turn_id": 1, "role": "assistant",
                                                               "text": APOLOGY_TEXT, "status": "played"}
    run(test)


@pytest.mark.parametrize("failure", [RuntimeError("bug"), asyncio.CancelledError()])
def test_stt_task_that_raises_or_is_cancelled_elsewhere_asks_the_caller_to_repeat(failure):
    async def transcribe(audio, *, turn_id):
        await asyncio.sleep(0)
        raise failure

    async def test():
        async with Call(stt=transcribe) as call:
            await call.utterance()
            await call.play(20)
            assert call.coord.state == State.LISTENING and call.assistant()[0]["text"] == NOT_HEARD
    run(test)


# --- watchdog: a task that hangs ----------------------------------------------------------------

async def hang(*args, **kwargs):
    await asyncio.Event().wait()


async def silent_tts(text, *, turn_id):
    await asyncio.Event().wait()
    yield  # pragma: no cover


@pytest.mark.parametrize("stuck, spoken", [
    ("stt", NOT_HEARD),
    ("respond", TURN_FAILED),
    ("speak", APOLOGY_TEXT),
])
def test_watchdog_ends_a_hung_turn_in_audio(stuck, spoken):
    async def test():
        stage = ["stt", "respond", "speak"].index(stuck)
        limits = tuple(0.05 if i == stage else 60 for i in range(3))  # only the stuck stage has a short limit
        options = {"stt": hang} if stuck == "stt" else {"pipeline": hang} if stuck == "respond" else {"speak": silent_tts}
        async with Call(limits=limits, **options) as call:
            call.player.allow(1000)       # the player itself plays freely here
            await call.utterance()
            for _ in range(4):           # frames keep arriving; the watchdog runs on each one
                await asyncio.sleep(0.03)
                await call.feed(QUIET, 1)
            assert any(t["text"] == spoken for t in call.assistant())
            assert call.coord.state == State.LISTENING
    run(test)


def test_handoff_is_recorded_once_when_the_caller_is_told_a_human_takes_over():
    async def test():
        reasons = []
        async with Call(pipeline=FakePipeline(error=RuntimeError("boom")), handoff=reasons.append) as call:
            await call.utterance()
            await call.play(20)
            assert call.assistant()[0]["text"] == TURN_FAILED and reasons == ["voice_turn_failed"]
    run(test)
