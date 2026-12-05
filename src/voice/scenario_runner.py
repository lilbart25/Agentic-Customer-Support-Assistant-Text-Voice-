"""Voice scenarios: real recorded audio through the whole call.

    python -m src.voice.scenario_runner                # every scenario, audio on the default device
    python -m src.voice.scenario_runner --only 3       # one scenario (repeatable)
    python -m src.voice.scenario_runner --no-audio     # same timing, nothing played
    python -m src.voice.scenario_runner --only 4c --no-hold   # without the end-of-turn hold

Each scenario is one call. The caller asks a question (a recorded clip); the assistant
answers through the real pipeline (input guard, router, agent, output guard on Groq) and
real TTS; while the answer is playing, another recorded clip is streamed in at a set
offset after the first audio of the answer.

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
from src.voice.coordinator import Coordinator, Hangup, session_recorder
from src.voice.endpointing import ends_mid_thought

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "demo" / "part_b"
CALLER_A = "+919000000001"
ROOM_TONE = "sil01_room_tone"
OPENING_AT_S = 0.5
IDLE_TO_END_S = 1.5        # call ends once nothing has happened for this long after the script
TIMEOUT_S = 90.0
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


@dataclass
class Run:
    coord: Coordinator
    records: list[dict[str, Any]] = field(default_factory=list)
    timed_out: bool = False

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
    stt: Any
    tts: Any
    vad: Any
    player: Any
    caller: str
    out_dir: Path
    hold: bool = True
    suffix: str = ""      # added to output file names, e.g. _no_hold


async def run_scenario(sc: Scenario, deps: Deps) -> bool:
    lines: list[str] = []

    def out(line: str = "") -> None:
        print(line, flush=True)
        lines.append(line)

    out(f"=== SCENARIO {sc.number}: {sc.name} ===")
    out(f"expected: {sc.expected}")
    out(f"caller audio: '{sc.opening}' at {OPENING_AT_S} s, then "
        + (", ".join(f"'{i.clip}' {i.offset_s} s after the answer starts" for i in sc.injects) or "room tone only"))
    out(f"output: {deps.player.name}; end-of-turn hold: {'on' if deps.hold else 'OFF'}\n")

    session = Session(session_id=f"{sc.key}-{uuid.uuid4().hex[:6]}", caller=deps.caller)
    deps.vad.reset()
    coord = Coordinator(vad_prob=deps.vad.prob, transcribe=deps.stt.transcribe,
                        respond=lambda text: deps.pipeline.handle_turn(text, session),
                        speak=deps.tts.speak, player=deps.player, record_played=session_recorder(session),
                        mid_thought=ends_mid_thought if deps.hold else None)
    deps.out_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("dhun")
    t0 = time.perf_counter()
    handler = ScenarioLog(deps.out_dir / f"{sc.key}{deps.suffix}.jsonl", t0, out)
    logger.addHandler(handler)
    run = Run(coord, handler.records)

    mic = CallerAudio(clip(ROOM_TONE))
    pending = list(sc.injects)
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
                opened = True
            answer_started = min((t.marks["audio_out"] for t in coord.turns.values() if "audio_out" in t.marks),
                                 default=None)
            while pending and answer_started is not None and time.perf_counter() >= answer_started + pending[0].offset_s:
                mic.start(pending[0].clip, injected_audio(pending.pop(0)))
            coord.feed(mic.next_frame())

            script_done = opened and not pending and not mic.active and run.assistant()
            if script_done and coord.idle:
                idle_since = idle_since or loop.time()
                if loop.time() - idle_since >= IDLE_TO_END_S:
                    break
            else:
                idle_since = None
            if loop.time() - start > TIMEOUT_S:
                run.timed_out = True
                out(f"TIMEOUT after {TIMEOUT_S} s in state {coord.state.value}; tasks still running:")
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
    passed = all(ok is not False for _, ok in results)
    out(f"\nSCENARIO {sc.number}: {verdict(sc, passed)}\n")
    (deps.out_dir / f"{sc.key}{deps.suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return passed


def verdict(sc: Scenario, passed: bool) -> str:
    result = "PASS" if passed else "FAIL"
    return f"{result} (known failure, {sc.known_failure})" if sc.known_failure else result


async def main_async(args: argparse.Namespace) -> int:
    from src.pipeline import build_pipeline
    from src.voice.player import DevicePlayer, PacedPlayer
    from src.voice.stt import SpeechToText
    from src.voice.tts import TextToSpeech
    from src.voice.vad import SileroVAD

    print("Loading pipeline, VAD, STT and TTS...", file=sys.stderr)
    player = PacedPlayer() if args.no_audio else DevicePlayer()
    deps = Deps(pipeline=build_pipeline(), stt=SpeechToText(), tts=TextToSpeech(), vad=SileroVAD(),
                player=player, caller=args.caller, out_dir=Path(args.out),
                hold=not args.no_hold, suffix="_no_hold" if args.no_hold else "")
    chosen = [s for s in SCENARIOS if not args.only or s.number in args.only]
    results = []
    try:
        for sc in chosen:
            results.append((sc, await run_scenario(sc, deps)))
    finally:
        player.close()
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
    sys.stdout.reconfigure(encoding="utf-8")
    if not check_orders_db():
        sys.exit(1)
    logger = logging.getLogger("dhun")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    sys.exit(asyncio.run(main_async(args)))


if __name__ == "__main__":
    main()
