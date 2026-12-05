"""Voice scenarios: real recorded audio through the whole call.

    python -m src.voice.scenario_runner                # every scenario, audio on the default device
    python -m src.voice.scenario_runner --only 3       # one scenario (repeatable)
    python -m src.voice.scenario_runner --no-audio     # same timing, nothing played
    python -m src.voice.scenario_runner --only 4c --no-hold   # without the end-of-turn hold

Each scenario is one call. The caller asks a question (a recorded clip); the assistant
answers through the real pipeline (input guard, router, agent, output guard on Groq) and
real TTS; while the answer is playing, another recorded clip can be streamed in at a set
offset after the first audio of the answer. Calls can have more turns (`follow_ups`): the
next question starts once the previous answer has played.

Scenarios 1-4 are turn-taking; 5a-5f are provider failures mid-call. 5a-5e inject the
failure (`FaultPlan`, the same mechanism as the FAIL_STT_AT_TURN / FAIL_TTS_AT_TURN /
FAIL_MODE / FAIL_TARGET environment variables, which apply to scenarios 1-4); 5f is a
real one: the primary STT model gets a key Groq rejects. Each scenario gets fresh STT/TTS
objects, so circuit-breaker state doesn't carry over from one call to the next.

The microphone is simulated: recorded 16 kHz frames go into the coordinator one 32 ms
frame every 32 ms, over looped room tone, so VAD, endpointing and barge-in see what a
microphone would deliver, at the same pace. What they don't see is the assistant's own
voice coming back through the mic (no speaker echo here; red team).

Writes demo/part_b/<scenario>.jsonl (every event) and <scenario>.txt (what is printed:
the timeline, the transcript, the checks).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.log import log_event
from src.models import Session
from src.tools.orders import check_orders_db
from src.voice.audio import CLIPS_DIR, FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, load_clip
from src.handoff import record_handoff
from src.voice.coordinator import NOT_HEARD, Coordinator, Hangup, session_recorder
from src.voice.endpointing import ends_mid_thought
from src.voice.resilience import CircuitBreaker, FaultPlan, Step
from src.voice.stt import DEADLINE_S, FALLBACK_MODEL, PRIMARY_MODEL, GroqWhisper, SpeechToText
from src.voice.stt import TIMEOUT_S as STT_TIMEOUT_S
from src.voice.tts import APOLOGY_TEXT, TextToSpeech

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "demo" / "part_b"
CALLER_A = "+919000000001"
ROOM_TONE = "sil01_room_tone"
OPENING_AT_S = 0.5
IDLE_TO_END_S = 1.5        # call ends once nothing has happened for this long after the script
FOLLOW_UP_GAP_S = 0.8      # caller's next question starts this long after the answer finished
INVALID_KEY = "invalid-key-for-the-auth-failure-scenario"
FRAME_S = FRAME_MS / 1000


@dataclass(frozen=True)
class Inject:
    clip: str
    offset_s: float                  # after the first audio of the answer
    mix: str | None = None           # optional noise clip laid over it
    mix_gain: float = 1.0


Check = tuple[str, bool | None]     # None: an observation to report, not a pass/fail


@dataclass(frozen=True)
class Scenario:
    key: str                         # file name, e.g. s3_interrupt
    number: str
    name: str
    expected: str
    opening: str
    injects: tuple[Inject, ...]
    check: Callable[["Run"], list[Check]]
    known_failure: str = ""          # red-team entry this scenario demonstrates
    follow_ups: tuple[str, ...] = () # further caller turns, each once the previous answer has played
    faults: FaultPlan | None = None  # None: FAIL_* environment variables (none set = no faults)
    real_failure: str = ""           # "stt_invalid_key": the primary STT model gets a key Groq rejects
    timeout_s: float = 90.0          # whole call; the runner stops and reports if it's still going


@dataclass
class Run:
    coord: Coordinator
    records: list[dict[str, Any]] = field(default_factory=list)
    timed_out: bool = False
    passed: bool = False

    def events(self, name: str) -> list[dict[str, Any]]:
        return [r for r in self.records if r["event"] == name]

    def states(self) -> list[str]:
        return [r["to"] for r in self.events("state")]

    def assistant(self) -> list[dict[str, Any]]:
        return [t for t in self.coord.transcript if t["role"] == "assistant"]

    def user(self) -> list[dict[str, Any]]:
        return [t for t in self.coord.transcript if t["role"] == "user"]

    def ended_cleanly(self) -> bool:
        return self.coord.state.value == "LISTENING" and not self.timed_out

    def on_turn(self, name: str, turn_id: int) -> list[dict[str, Any]]:
        return [r for r in self.events(name) if r.get("turn_id") == turn_id]

    def said(self, turn_id: int) -> list[dict[str, Any]]:
        return [t for t in self.assistant() if t["turn_id"] == turn_id]


# --- checks ----------------------------------------------------------------------------------

def uninterrupted(run: Run) -> list[Check]:
    assistant = run.assistant()
    return [
        ("no barge-in: never DUCKED, no barge_in event", "DUCKED" not in run.states() and not run.events("barge_in")),
        ("one turn, one utterance_end", run.coord.turn_id == 1 and run.coord.utterance_ends == 1),
        ("answer played to the end", len(assistant) == 1 and assistant[0]["status"] == "played"),
        ("call back to LISTENING", run.ended_cleanly()),
    ]


def interrupted(*words: str) -> Callable[[Run], list[Check]]:
    def check(run: Run) -> list[Check]:
        states, assistant, user = run.states(), run.assistant(), run.user()
        second = user[1]["text"].lower() if len(user) > 1 else ""
        return [
            ("DUCKED then INTERRUPTED", "DUCKED" in states and "INTERRUPTED" in states
             and states.index("DUCKED") < states.index("INTERRUPTED")),
            ("first answer cut and recorded as interrupted", bool(assistant) and assistant[0]["status"] == "interrupted"),
            ("playback task cancelled", any(r.get("task") == "speak" for r in run.events("task_cancelled"))),
            ("exactly one new turn (2 turns, 2 utterance_ends)", run.coord.turn_id == 2 and run.coord.utterance_ends == 2),
            (f"whole phrase reached STT ({' ... '.join(repr(w) for w in words)})", all(w in second for w in words)),
            ("second answer played, back to LISTENING", len(assistant) == 2 and assistant[1]["status"] == "played"
             and run.ended_cleanly()),
        ]
    return check


def false_start(run: Run) -> list[Check]:
    states = run.states()
    resumed = any(a == "DUCKED" and b == "SPEAKING" for a, b in zip(states, states[1:]))
    rejected_once = resumed and len(run.events("barge_in_rejected")) == 1
    return [("'umm' ducked, was rejected, playback resumed", rejected_once)] + interrupted("other order")(run)


def overlap(run: Run) -> list[Check]:
    user = run.user()
    onsets = [r for r in run.events("vad") if r["kind"] == "onset"]
    return [
        ("every transcript answered once, call back to LISTENING",
         len(run.events("turn_end")) == len(user) and run.ended_cleanly()),
        (f"barge-in: {'yes' if run.events('barge_in') else 'no'}; onsets: {[r['t_ms'] for r in onsets]} ms", None),
        (f"STT heard: {[u['text'] for u in user[1:]]}", None),
    ]


def hinglish_pause(run: Run) -> list[Check]:
    user = run.user()
    text = user[0]["text"] if user else ""
    holds = run.events("endpoint_hold")
    held = holds[0]["text"] if holds else ""
    # Not checked for 'kab aayega': Whisper is forced to English and may translate the second
    # part ("when will it come?"). One turn that carries the order ID and more than the held
    # part is what matters.
    return [
        ("held at the mid-thought pause", bool(holds)),
        (f"why: {[h['why'] for h in holds]}; held text: {[h['text'] for h in holds]}", None),
        ("both parts answered as one turn (one transcript, has '1004', longer than the held part)",
         len(user) == 1 and "1004" in text and len(text) > len(held)),
        (f"answered transcript: {text!r}", None),
        ("pipeline ran once, nothing cancelled", len(run.events("turn_end")) == 1
         and not any(r.get("task") == "respond" for r in run.events("task_cancelled"))),
        ("answer played, back to LISTENING", bool(run.assistant()) and run.assistant()[-1]["status"] == "played"
         and run.ended_cleanly()),
    ]


def call_ok(run: Run, turns: int) -> list[Check]:
    """No dropped turn, no doubled turn, no hang: every utterance got exactly one turn and ended in audio."""
    ended = sorted({r["turn_id"] for r in run.events("utterance_end")})
    unanswered = [t for t in ended if not any(a["status"] == "played" for a in run.said(t))]
    return [
        (f"{turns} turns, {turns} utterance_ends, no timeout",
         run.coord.turn_id == turns and run.coord.utterance_ends == turns and run.ended_cleanly()),
        ("every turn ended in audio" + (f" (not: {unanswered})" if unanswered else ""), not unanswered),
    ]


def stt_events(run: Run, turn: int) -> str:
    rows = run.on_turn("stt_fail", turn) + run.on_turn("stt_ok", turn) + run.on_turn("stt_skip", turn)
    rows.sort(key=lambda r: r["t"])
    return "; ".join(f"{r['event']} {r['provider']} {r.get('error') or r.get('reason') or ''} {r.get('ms', '')}"
                     .strip() for r in rows)


def tts_providers(run: Run, turn: int) -> list[str]:
    return [r["provider"] for r in run.on_turn("tts_ok", turn)]


def stt_primary_fails(run: Run) -> list[Check]:
    fails, oks = run.on_turn("stt_fail", 2), run.on_turn("stt_ok", 2)
    return [
        ("turn 2: primary STT failed once (auth error: not retried)",
         [(r["provider"], r["error"]) for r in fails] == [(PRIMARY_MODEL, "ProviderAuthError")]),
        (f"turn 2: {FALLBACK_MODEL} transcribed it", [r["provider"] for r in oks] == [FALLBACK_MODEL]),
        ("turn 2 answered from the transcript", any(u["turn_id"] == 2 for u in run.user())),
        (f"turn 2 STT: {stt_events(run, 2)}", None),
        *call_ok(run, 3),
    ]


def stt_all_down(run: Run) -> list[Check]:
    said2 = [a["text"] for a in run.said(2)]
    return [
        ("turn 2: every STT provider failed", bool(run.on_turn("stt_chain_failed", 2))),
        ("turn 2: caller asked to repeat", said2 == [NOT_HEARD]),
        (f"turn 3: back on {PRIMARY_MODEL}", [r["provider"] for r in run.on_turn("stt_ok", 3)] == [PRIMARY_MODEL]),
        (f"turn 2 STT: {stt_events(run, 2)}", None),
        *call_ok(run, 3),
    ]


def stt_timeout(run: Run) -> list[Check]:
    marks = run.coord.latency(2)
    waited = marks.get("stt_done", 0) - marks.get("endpoint", 0)
    return [
        ("turn 2: caller asked to repeat", [a["text"] for a in run.said(2)] == [NOT_HEARD]),
        (f"turn 2: STT gave up at the {DEADLINE_S:.0f} s chain deadline, not later (waited {waited:.0f} ms)",
         0 < waited <= DEADLINE_S * 1000 + 300),
        (f"turn 2 STT: {stt_events(run, 2)}", None),
        (f"turn 2: end of speech -> first audio {marks.get('audio_out')} ms", None),
        *call_ok(run, 3),
    ]


def tts_primary_fails(run: Run) -> list[Check]:
    said2 = run.said(2)
    return [
        ("turn 2: edge-tts failed", any(r["provider"] == "edge-tts" for r in run.on_turn("tts_fail", 2))),
        ("turn 2: spoken by pyttsx3", set(tts_providers(run, 2)) == {"pyttsx3"}),
        ("turn 2: the whole answer was played (not the apology)",
         len(said2) == 1 and said2[0]["status"] == "played" and said2[0]["text"] != APOLOGY_TEXT),
        (f"turn 3 spoken by: {tts_providers(run, 3)}", None),
        *call_ok(run, 3),
    ]


def tts_all_down(run: Run) -> list[Check]:
    handoffs = [r for r in run.events("voice_handoff") if r["turn_id"] == 2]
    return [
        ("turn 2: every TTS provider failed", bool(run.on_turn("tts_chain_failed", 2))),
        ("turn 2: the recorded apology was played", [a["text"] for a in run.said(2)] == [APOLOGY_TEXT]),
        ("turn 2: handoff recorded (the apology says a human takes over)",
         [r["reason"] for r in handoffs] == ["tts_unavailable"] and bool(run.events("handoff"))),
        ("turn 3: spoken normally again", bool(run.said(3)) and run.said(3)[0]["text"] != APOLOGY_TEXT),
        *call_ok(run, 3),
    ]


def stt_invalid_key(run: Run) -> list[Check]:
    fails = [r for r in run.events("stt_fail") if r["provider"] == PRIMARY_MODEL]
    return [
        ("real 401 from Groq on the primary model, every turn, not retried",
         len(fails) == 2 and all(r["error"] == "ProviderAuthError" and "401" in r.get("detail", "") for r in fails)),
        (f"every turn transcribed by {FALLBACK_MODEL}", [r["provider"] for r in run.events("stt_ok")] == [FALLBACK_MODEL] * 2),
        (f"turn 1 STT: {stt_events(run, 1)}", None),
        *call_ok(run, 2),
    ]


SCENARIOS = [
    Scenario("s1_silence", "1", "silence through full playback",
             "SPEAKING -> LISTENING, no barge-in",
             "q01_status_1004", (), uninterrupted),
    Scenario("s2_noise", "2", "cough and knock during playback",
             "no onset confirmed; playback uninterrupted",
             "q01_status_1004", (Inject("n02_cough", 2.0), Inject("n01_knock", 4.5)), uninterrupted),
    Scenario("s3_interrupt", "3", "real interruption: 'wait, wrong order'",
             "DUCKED -> INTERRUPTED -> playback cancelled -> whole phrase to STT -> exactly one new turn",
             "q01_status_1004", (Inject("i01_wait_wrong_order", 2.0),), interrupted("wait", "wrong order")),
    Scenario("s4a_false_start", "4a", "false start then real interruption: 'umm' ... 'no, the other order'",
             "'umm' ducks but stops before commit -> resume; the real phrase commits -> exactly one new turn",
             "q01_status_1004", (Inject("fs01_false_start", 1.5),), false_start),
    Scenario("s4b_overlap", "4b", "my voice over TV speech",
             "documented, not asserted: whatever the VAD and STT make of two voices at once",
             "q01_status_1004", (Inject("ov01_overlap", 2.0),), overlap),
    Scenario("s4c_hinglish_pause", "4c", "Hinglish connector at a pause: 'mera order DH-1004... matlab' [1.1 s] 'kab aayega'",
             "transcript ends on a connector -> hold -> caller goes on -> one turn with both parts",
             "h02_hinglish_pause", (), hinglish_pause),
    Scenario("s4d_tv_only", "4d", "TV speech only, no caller voice (red team #9)",
             "should not interrupt; expected to fail: the VAD can't tell the caller from the TV",
             "q01_status_1004", (Inject("bg01_tv_only", 1.0),), uninterrupted, known_failure="red team #9"),
    Scenario("s5a_stt_primary_fails", "5a", "STT primary fails mid-call (injected auth error, turn 2)",
             "turbo fails without retry -> whisper-large-v3 transcribes -> turn answered as normal",
             "q01_status_1004", (), stt_primary_fails, follow_ups=("q02_status_1005", "q06_battery"),
             faults=FaultPlan(stt_turn=2, mode="auth", target="primary")),
    Scenario("s5b_stt_all_down", "5b", "STT down mid-call (injected network error on both models, turn 2)",
             "both models fail (one retry each) -> 'Sorry, I didn't catch that' -> turn 3 works again",
             "q01_status_1004", (), stt_all_down, follow_ups=("q02_status_1005", "q06_battery"),
             faults=FaultPlan(stt_turn=2, mode="network", target="all")),
    Scenario("s5c_stt_timeout", "5c", "STT hangs mid-call (injected timeout on both models, turn 2)",
             f"turbo cut at {STT_TIMEOUT_S:.0f} s, fallback cut at the {DEADLINE_S:.0f} s chain deadline -> "
             "'didn't catch that' -> turn 3 works",
             "q01_status_1004", (), stt_timeout, follow_ups=("q02_status_1005", "q06_battery"),
             faults=FaultPlan(stt_turn=2, mode="timeout", target="all")),
    Scenario("s5d_tts_primary_fails", "5d", "TTS primary fails mid-call (injected network error on edge-tts, turn 2)",
             "every sentence of turn 2 falls back to pyttsx3; the whole answer is still played",
             "q01_status_1004", (), tts_primary_fails, follow_ups=("q02_status_1005", "q06_battery"),
             faults=FaultPlan(tts_turn=2, mode="network", target="primary")),
    Scenario("s5e_tts_all_down", "5e", "TTS down mid-call (injected network error on edge-tts and pyttsx3, turn 2)",
             "the pre-recorded apology plays, a handoff is recorded; turn 3 speaks normally",
             "q01_status_1004", (), tts_all_down, follow_ups=("q02_status_1005", "q06_battery"),
             faults=FaultPlan(tts_turn=2, mode="network", target="all")),
    Scenario("s5f_stt_invalid_key", "5f", "real failure: the primary STT model has an invalid API key",
             "Groq answers 401 on every turn -> no retry -> whisper-large-v3 (valid key) transcribes",
             "q01_status_1004", (), stt_invalid_key, follow_ups=("q06_battery",),
             faults=FaultPlan(), real_failure="stt_invalid_key"),
]


# --- the simulated microphone ------------------------------------------------------------------

class CallerAudio:
    """What the microphone hears: looped room tone, replaced by a recorded clip while one plays."""

    def __init__(self, room_tone: np.ndarray):
        self.room, self.room_pos = room_tone, 0
        self.queue: list[tuple[str, np.ndarray]] = []
        self.pos = 0

    @property
    def active(self) -> bool:
        return bool(self.queue)

    def start(self, name: str, audio: np.ndarray) -> None:
        self.queue.append((name, audio))
        log_event("caller_clip", clip=name, seconds=round(len(audio) / SAMPLE_RATE, 2))

    def next_frame(self) -> np.ndarray:
        idx = (self.room_pos + np.arange(FRAME_SAMPLES)) % len(self.room)
        frame = self.room[idx].copy()
        self.room_pos = (self.room_pos + FRAME_SAMPLES) % len(self.room)
        if self.queue:
            name, audio = self.queue[0]
            piece = audio[self.pos:self.pos + FRAME_SAMPLES]
            frame[:len(piece)] = piece
            self.pos += FRAME_SAMPLES
            if self.pos >= len(audio):
                self.queue.pop(0)
                self.pos = 0
                log_event("caller_clip_end", clip=name)
        return frame


def clip(name: str) -> np.ndarray:
    return load_clip(CLIPS_DIR / f"{name}.wav")


def injected_audio(inject: Inject) -> np.ndarray:
    audio = clip(inject.clip)
    if inject.mix:
        noise = clip(inject.mix)[:len(audio)]
        audio = audio.copy()
        audio[:len(noise)] += inject.mix_gain * noise
        audio = np.clip(audio, -1.0, 1.0)
    return audio


# --- console + files -------------------------------------------------------------------------------

def describe(r: dict[str, Any]) -> str | None:
    e = r["event"]
    if e == "state":
        return f"state   {r['frm']} -> {r['to']}  ({r['reason']})"
    if e == "vad":
        return f"vad     {r['kind']} at {r['t_ms']} ms of caller audio"
    if e == "call_turn":
        return f"turn {r['turn_id']} starts ({r['reason']})"
    if e == "caller_clip":
        return f"caller  clip '{r['clip']}' starts ({r['seconds']} s)"
    if e == "utterance_end":
        return f"utterance_end turn {r['turn_id']}: {r['seconds']} s of audio to STT"
    if e == "stt_ok":
        return f"stt     {r['provider']} {r['ms']} ms"
    if e == "transcript":
        return f'caller  said: "{r["text"]}"'
    if e == "input_guard":
        return f"guard   {r['verdict']}" + (f" ({r.get('category')})" if r["verdict"] == "block" else "")
    if e == "route":
        return f"router  {r['intent']} (confidence {r['confidence']}{', cached' if r['cached'] else ''})"
    if e == "output_guard":
        return f"output  guard {'rewrote' if r['changed'] else 'passed'} the reply"
    if e == "turn_end":
        return f'reply   "{r["text"]}"'
    if e == "tts_ok":
        return f"tts     {r['provider']} first chunk {r['ms']} ms"
    if e == "audio_out":
        ms = r["since_speech_end_ms"].get("audio_out")
        return "audio   first chunk out" + (f", {ms} ms after end of caller speech" if ms is not None else "")
    if e == "barge_in":
        return f"BARGE-IN  played before the cut: \"{r['played']}\""
    if e == "endpoint_hold":
        return f"HOLD    transcript ends mid-thought ({r['why']}): listening {r['hold_s']} s more"
    if e == "endpoint_hold_expired":
        return "hold    expired, answering what we have"
    if e == "voice_handoff":
        return f"HANDOFF caller told a human takes over ({r['reason']})"
    if e == "handoff":
        return f"handoff record for a human: reason {r['reason']}, {r['transcript_turns']} transcript entries"
    if e == "task_failed":
        return f"TASK FAILED  {r['task']} of turn {r['turn_id']}: {r['error']} -> recovering"
    if e == "barge_in_rejected":
        return f"barge-in rejected ({r['reason']}): resume playback"
    if e == "task_cancelled":
        return f"cancel  {r['task']} task of turn {r['turn_id']}"
    if e == "stale_result":
        return f"stale   {r['result']} from turn {r['event_turn']} dropped (now turn {r['current_turn']})"
    if e == "assistant_played":
        return f"played  [{r['status']}] \"{r['text']}\""
    if e.endswith(("_fail", "_skip", "_fault_injected", "_chain_failed", "_gave_up", "_midstream_fail")) \
            or e in ("llm_retry", "llm_error", "breaker_open", "empty_transcript", "stt_failed", "turn_failed"):
        detail = {k: v for k, v in r.items() if k not in ("t", "event", "t_rel")}
        return f"{e}  {json.dumps(detail, ensure_ascii=False, default=str)[:160]}"
    return None


class ScenarioLog(logging.Handler):
    def __init__(self, jsonl: Path, t0: float, out: Callable[[str], None]):
        super().__init__()
        self.file = jsonl.open("w", encoding="utf-8")
        self.t0, self.out = t0, out
        self.records: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        r = json.loads(record.getMessage())
        r["t_rel"] = round(r["t"] - self.t0, 3)
        self.records.append(r)
        self.file.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        line = describe(r)
        if line:
            self.out(f"[{r['t_rel']:7.3f}s] {line}")

    def close(self) -> None:
        self.file.close()
        super().close()


# --- one scenario ---------------------------------------------------------------------------------

@dataclass
class Deps:
    pipeline: Any
    vad: Any
    player: Any
    caller: str
    out_dir: Path
    hold: bool = True
    suffix: str = ""      # added to output file names, e.g. _no_hold


def providers(sc: Scenario) -> tuple[SpeechToText, TextToSpeech, FaultPlan]:
    """Fresh STT/TTS per scenario: breaker state from one call doesn't leak into the next."""
    faults = sc.faults if sc.faults is not None else FaultPlan.from_env()
    stt, tts = SpeechToText(faults=faults), TextToSpeech(faults=faults)
    if sc.real_failure == "stt_invalid_key":
        stt.steps[0] = Step(PRIMARY_MODEL, GroqWhisper(PRIMARY_MODEL, [INVALID_KEY]), STT_TIMEOUT_S,
                            breaker=CircuitBreaker(f"stt:{PRIMARY_MODEL}"))
    return stt, tts, faults


def describe_faults(faults: FaultPlan, real_failure: str) -> str:
    parts = []
    if faults.stt_turn is not None:
        parts.append(f"STT {faults.mode} on turn {faults.stt_turn} ({faults.target})")
    if faults.tts_turn is not None:
        parts.append(f"TTS {faults.mode} on turn {faults.tts_turn} ({faults.target})")
    if real_failure:
        parts.append(f"real: {real_failure}")
    return ", ".join(parts) or "none"


async def run_scenario(sc: Scenario, deps: Deps) -> Run:
    lines: list[str] = []

    def out(line: str = "") -> None:
        print(line, flush=True)
        lines.append(line)

    stt, tts, faults = providers(sc)
    out(f"=== SCENARIO {sc.number}: {sc.name} ===")
    out(f"expected: {sc.expected}")
    out(f"caller audio: '{sc.opening}' at {OPENING_AT_S} s, then "
        + (", ".join(f"'{i.clip}' {i.offset_s} s after the answer starts" for i in sc.injects) or "room tone only")
        + (f"; next turns: {', '.join(sc.follow_ups)}" if sc.follow_ups else ""))
    out(f"faults: {describe_faults(faults, sc.real_failure)}")
    out(f"output: {deps.player.name}; end-of-turn hold: {'on' if deps.hold else 'OFF'}\n")

    session = Session(session_id=f"{sc.key}-{uuid.uuid4().hex[:6]}", caller=deps.caller)
    deps.vad.reset()
    coord = Coordinator(vad_prob=deps.vad.prob, transcribe=stt.transcribe,
                        respond=lambda text: deps.pipeline.handle_turn(text, session),
                        speak=tts.speak, player=deps.player, record_played=session_recorder(session),
                        handoff=lambda reason: record_handoff(session, reason),
                        mid_thought=ends_mid_thought if deps.hold else None)
    deps.out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("dhun")
    t0 = time.perf_counter()
    handler = ScenarioLog(deps.out_dir / f"{sc.key}{deps.suffix}.jsonl", t0, out)
    logger.addHandler(handler)
    run = Run(coord, handler.records)

    mic = CallerAudio(clip(ROOM_TONE))
    pending = list(sc.injects)
    follow_ups = list(sc.follow_ups)
    caller_turns = 0
    opened = False
    loop_task = asyncio.create_task(coord.run())
    loop = asyncio.get_running_loop()
    start, frame_no, idle_since = loop.time(), 0, None
    try:
        while True:
            frame_no += 1
            await asyncio.sleep(max(0.0, start + frame_no * FRAME_S - loop.time()))  # frame is complete
            if not opened and frame_no * FRAME_S >= OPENING_AT_S:
                mic.start(sc.opening, clip(sc.opening))
                opened, caller_turns = True, 1
            answer_started = min((t.marks["audio_out"] for t in coord.turns.values() if "audio_out" in t.marks),
                                 default=None)
            while pending and answer_started is not None and time.perf_counter() >= answer_started + pending[0].offset_s:
                mic.start(pending[0].clip, injected_audio(pending.pop(0)))
            coord.feed(mic.next_frame())

            quiet = opened and not pending and not mic.active and coord.idle
            idle_since = (idle_since or loop.time()) if quiet else None
            idle_for = loop.time() - idle_since if quiet else 0.0
            answered = len(run.assistant()) >= caller_turns
            if follow_ups and idle_for >= FOLLOW_UP_GAP_S and (answered or idle_for >= 4.0):
                name = follow_ups.pop(0)
                mic.start(name, clip(name))
                caller_turns += 1
                idle_since = None
            elif not follow_ups and answered and idle_for >= IDLE_TO_END_S:
                break
            if loop.time() - start > sc.timeout_s:
                run.timed_out = True
                out(f"TIMEOUT after {sc.timeout_s} s in state {coord.state.value}; tasks still running:")
                for task in asyncio.all_tasks():
                    frames = " <- ".join(f"{f.f_code.co_name}:{f.f_lineno}" for f in task.get_stack())
                    out(f"  {task.get_name()}: {frames}")
                break
    finally:
        coord.post(Hangup())
        await loop_task
        logger.removeHandler(handler)
        handler.close()

    out("\ntranscript (what the caller said, what was actually played):")
    for t in coord.transcript:
        who = "caller   " if t["role"] == "user" else f"assistant [{t['status']}]"
        out(f"  turn {t['turn_id']} {who}: {t['text']}")
    out("\nlatency (ms after the end of caller speech):")
    for turn_id, turn in sorted(coord.turns.items()):
        if turn.marks.get("speech_end") is not None:
            out(f"  turn {turn_id}: {coord.latency(turn_id)}")
    results = sc.check(run)
    out("\nchecks:")
    for name, ok in results:
        out(f"  {'INFO' if ok is None else 'PASS' if ok else 'FAIL'}  {name}")
    run.passed = all(ok is not False for _, ok in results)
    out(f"\nSCENARIO {sc.number}: {verdict(sc, run.passed)}\n")
    (deps.out_dir / f"{sc.key}{deps.suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


def verdict(sc: Scenario, passed: bool) -> str:
    result = "PASS" if passed else "FAIL"
    return f"{result} (known failure, {sc.known_failure})" if sc.known_failure else result


def build_deps(*, no_audio: bool, caller: str, out_dir: Path, hold: bool = True, suffix: str = "") -> Deps:
    from src.pipeline import build_pipeline
    from src.voice.player import DevicePlayer, PacedPlayer
    from src.voice.vad import SileroVAD

    print("Loading pipeline and VAD...", file=sys.stderr)
    player = PacedPlayer() if no_audio else DevicePlayer()
    return Deps(pipeline=build_pipeline(), vad=SileroVAD(), player=player, caller=caller, out_dir=out_dir,
                hold=hold, suffix=suffix)


def setup_console() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if not check_orders_db():
        sys.exit(1)
    logger = logging.getLogger("dhun")
    logger.setLevel(logging.INFO)
    logger.propagate = False


async def main_async(args: argparse.Namespace) -> int:
    deps = build_deps(no_audio=args.no_audio, caller=args.caller, out_dir=Path(args.out),
                      hold=not args.no_hold, suffix="_no_hold" if args.no_hold else "")
    chosen = [s for s in SCENARIOS if not args.only or s.number in args.only]
    results = []
    try:
        for sc in chosen:
            results.append((sc, (await run_scenario(sc, deps)).passed))
    finally:
        deps.player.close()
    print("summary:")
    for sc, ok in results:
        print(f"  scenario {sc.number} ({sc.name}): {verdict(sc, ok)}")
    return 0 if all(ok or sc.known_failure for sc, ok in results) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the voice scenarios on recorded audio")
    parser.add_argument("--only", action="append", help="scenario number to run (repeatable)")
    parser.add_argument("--no-audio", action="store_true", help="don't play through the speakers (same timing)")
    parser.add_argument("--no-hold", action="store_true",
                        help="switch off the end-of-turn hold, for comparison (output files get a _no_hold suffix)")
    parser.add_argument("--caller", default=CALLER_A)
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args()
    setup_console()
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
