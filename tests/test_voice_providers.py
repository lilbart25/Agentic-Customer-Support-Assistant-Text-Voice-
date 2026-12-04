"""Provider resilience (chain, breaker, fault injection) and the STT/TTS wrappers, with fakes.

No network: every provider here is a scripted async function. The live behaviour against
Groq, edge-tts and pyttsx3 is shown by the provider-failure demo run.
"""

import asyncio

import numpy as np
import pytest

from src.voice.resilience import (ChainFailed, CircuitBreaker, FaultPlan, ProviderAuthError, ProviderNetworkError,
                                  Step, run_chain)
from src.voice.stt import SpeechToText, normalise_ids
from src.voice.tts import APOLOGY_CLIP, APOLOGY_TEXT, Stream, TextToSpeech, spoken_form, split_sentences


async def no_sleep(_):
    return None


class Scripted:
    """Async provider returning or raising the scripted outcomes in order; 'hang' sleeps forever."""

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), 0

    async def __call__(self, *args):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if outcome == "hang":
            await asyncio.sleep(3600)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def chain(*steps, **kw):
    return asyncio.run(run_chain("test", list(steps), "input", sleep=no_sleep, **kw))


# --- the chain -----------------------------------------------------------------------------

def test_first_step_success():
    a = Scripted("ok")
    assert chain(Step("a", a, 1.0)).provider == "a"


def test_network_error_is_retried_once_on_the_same_step():
    a = Scripted(ProviderNetworkError("down"), "ok")
    result = chain(Step("a", a, 1.0, retries=1), Step("b", Scripted("unused"), 1.0))
    assert result.provider == "a" and a.calls == 2


def test_auth_error_is_not_retried_and_falls_back():
    a, b = Scripted(ProviderAuthError("bad key")), Scripted("ok")
    result = chain(Step("a", a, 1.0, retries=1), Step("b", b, 1.0))
    assert result.provider == "b" and a.calls == 1


def test_timeout_is_not_retried_and_falls_back():
    a, b = Scripted("hang", "hang"), Scripted("ok")
    result = chain(Step("a", a, 0.05, retries=1), Step("b", b, 1.0))
    assert result.provider == "b" and a.calls == 1


def test_every_step_failing_raises_chain_failed():
    with pytest.raises(ChainFailed):
        chain(Step("a", Scripted(ProviderNetworkError("x"), ProviderNetworkError("x")), 1.0),
              Step("b", Scripted(ProviderAuthError("y")), 1.0))


def test_deadline_bounds_the_whole_chain():
    async def run():
        started = asyncio.get_running_loop().time()
        with pytest.raises(ChainFailed):
            await run_chain("test", [Step("a", Scripted("hang"), 0.2), Step("b", Scripted("hang"), 0.2),
                                     Step("c", Scripted("hang"), 0.2)], "x", deadline_s=0.3, sleep=no_sleep)
        return asyncio.get_running_loop().time() - started

    assert asyncio.run(run()) < 0.45  # not 0.6: the third step is skipped and the second is cut short


# --- circuit breaker ------------------------------------------------------------------------

def test_breaker_opens_after_threshold_and_half_opens_after_cooldown():
    now = [0.0]
    breaker = CircuitBreaker("x", threshold=3, cooldown_s=30, clock=lambda: now[0])
    for _ in range(3):
        breaker.record_failure()
    assert breaker.state == "open" and not breaker.allow()
    now[0] = 31
    assert breaker.state == "half_open" and breaker.allow()
    breaker.record_failure()  # the trial call failed: open again
    assert breaker.state == "open"
    now[0] = 62
    breaker.record_success()
    assert breaker.state == "closed"


def test_open_breaker_skips_the_step():
    breaker = CircuitBreaker("a", threshold=1)
    breaker.record_failure()
    a, b = Scripted("ok"), Scripted("ok")
    assert chain(Step("a", a, 1.0, breaker=breaker), Step("b", b, 1.0)).provider == "b" and a.calls == 0


# --- fault injection ------------------------------------------------------------------------

def test_fault_hits_only_the_primary_on_the_chosen_turn():
    plan = FaultPlan(stt_turn=2, mode="network")
    assert plan.should_fail("stt", 2, 0) and not plan.should_fail("stt", 2, 1)
    assert not plan.should_fail("stt", 1, 0) and not plan.should_fail("tts", 2, 0)


def test_injected_fault_goes_through_the_normal_fallback():
    a, b = Scripted("never returned"), Scripted("ok")
    result = asyncio.run(run_chain("stt", [Step("a", a, 1.0), Step("b", b, 1.0)], "x",
                                   turn_id=2, faults=FaultPlan(stt_turn=2, mode="auth"), sleep=no_sleep))
    assert result.provider == "b" and a.calls == 0  # the fault fires before the real call


def test_fault_plan_from_env(monkeypatch):
    monkeypatch.setenv("FAIL_TTS_AT_TURN", "3")
    monkeypatch.setenv("FAIL_MODE", "timeout")
    plan = FaultPlan.from_env()
    assert plan.tts_turn == 3 and plan.stt_turn is None and plan.mode == "timeout" and plan.target == "primary"


# --- STT ------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    ("where is DH 1004", "where is DH-1004"),
    ("order DH1005 please", "order DH-1005 please"),
    ("D.H. 1009", "DH-1009"),
    ("DH-1001 already fine", "DH-1001 already fine"),
    ("my 1004 earbuds", "my 1004 earbuds"),
])
def test_spoken_order_ids_are_normalised(raw, expected):
    assert normalise_ids(raw) == expected


def test_stt_returns_none_when_every_provider_fails():
    stt = SpeechToText(keys=[], faults=FaultPlan(),
                       steps=[Step("a", Scripted(ProviderAuthError("x")), 1.0)])
    assert asyncio.run(stt.transcribe(np.zeros(1600, dtype=np.float32), turn_id=1)) is None


def test_stt_normalises_the_transcript():
    stt = SpeechToText(keys=[], faults=FaultPlan(), steps=[Step("a", Scripted(" where is DH 1004 "), 1.0)])
    result = asyncio.run(stt.transcribe(np.zeros(1600, dtype=np.float32), turn_id=1))
    assert result.text == "where is DH-1004" and result.provider == "a"


# --- TTS ------------------------------------------------------------------------------------

def test_spoken_form_reads_ids_digit_by_digit_and_rupees():
    assert spoken_form("Refund for DH-1007 is ₹4,999.") == "Refund for D H 1 0 0 7 is 4,999 rupees."


def test_split_sentences():
    assert split_sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]


def chunk(value):
    return np.full(160, value, dtype=np.float32)


async def stream_of(*values, fail_after=False):
    for v in values:
        yield chunk(v)
    if fail_after:
        raise ProviderNetworkError("dropped mid-sentence")


def collect(tts, text):
    async def run():
        return [c async for c in tts.speak(text, turn_id=1)]
    return asyncio.run(run())


def test_tts_speaks_each_sentence_with_the_primary():
    async def primary(text):
        return Stream(chunk(1), stream_of(2))

    chunks = collect(TextToSpeech(faults=FaultPlan(), steps=[Step("edge", primary, 1.0)]), "One. Two.")
    assert [(c.sentence_index, c.provider) for c in chunks] == [(0, "edge"), (0, "edge"), (1, "edge"), (1, "edge")]


def test_tts_falls_back_then_to_the_apology_clip():
    async def offline(text):
        return Stream(chunk(9), stream_of())

    steps = [Step("edge", Scripted(ProviderNetworkError("x")), 1.0, retries=0), Step("offline", offline, 1.0)]
    assert {c.provider for c in collect(TextToSpeech(faults=FaultPlan(), steps=steps), "Hi.")} == {"offline"}

    dead = [Step("edge", Scripted(ProviderNetworkError("x")), 1.0, retries=0),
            Step("offline", Scripted(ProviderNetworkError("y")), 1.0, retries=0)]
    chunks = collect(TextToSpeech(faults=FaultPlan(), steps=dead), "Hi. More.")
    assert len(chunks) == 1 and chunks[0].provider == "apology_clip" and chunks[0].sentence == APOLOGY_TEXT
    assert APOLOGY_CLIP.exists()


def test_tts_mid_stream_failure_respeaks_the_sentence_offline(monkeypatch):
    async def primary(text):
        return Stream(chunk(1), stream_of(2, fail_after=True))

    async def fake_offline(self, text):
        return Stream(chunk(7), stream_of())

    monkeypatch.setattr("src.voice.tts.Pyttsx3TTS.__call__", fake_offline)
    chunks = collect(TextToSpeech(faults=FaultPlan(), steps=[Step("edge", primary, 1.0)]), "Hello there.")
    assert [c.provider for c in chunks] == ["edge", "edge", "pyttsx3"]
