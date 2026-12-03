import asyncio
import json
from types import SimpleNamespace

import pytest

from src.cache import ClassifierCache, make_key
from src.guards.input_guard import CheckedMessage
from src.intents import ESCALATE, INTENTS, IntentSpec
from src.router import Router
from tests.fakes import checked, scripted_llm, timed_out


def run(coro):
    return asyncio.run(coro)


def label(intent, confidence=0.9):
    return json.dumps({"intent": intent, "confidence": confidence})


def recording_handlers(names):
    """Handlers that return their own intent name, so dispatch is easy to check."""
    def make(name):
        async def handler(msg, session, decision):
            return name
        return handler
    return {name: make(name) for name in names}


def make_router(*outcomes, specs=INTENTS, cache=None, **kwargs):
    llm, fake = scripted_llm(*outcomes)
    router = Router(recording_handlers([s.name for s in specs]), llm=llm,
                    cache=cache or ClassifierCache(), specs=specs, **kwargs)
    return router, fake


# --- dispatch to distinct handlers -------------------------------------------

@pytest.mark.parametrize("intent", [s.name for s in INTENTS])
def test_each_intent_reaches_its_own_handler(intent):
    router, _ = make_router(label(intent))
    assert run(router.route(checked("anything"))) == intent


# --- uncertain -> escalation, never a default agent ---------------------------

def test_low_confidence_goes_to_escalation():
    router, _ = make_router(label("order_status", 0.3))
    decision = run(router.classify("hmm"))
    assert (decision.intent, decision.predicted, decision.fallback_reason) == (ESCALATE, "order_status", "low_confidence")


@pytest.mark.parametrize("reply", [label("refund_now"), json.dumps({"confidence": 0.9}), label("order_status", "high")])
def test_unknown_or_malformed_output_goes_to_escalation(reply):
    router, _ = make_router(reply)
    assert run(router.classify("x")).intent == ESCALATE


def test_nan_confidence_goes_to_escalation():
    router, _ = make_router('{"intent": "order_status", "confidence": NaN}')
    assert run(router.classify("x")).intent == ESCALATE


def test_classifier_failure_goes_to_escalation():
    router, _ = make_router(timed_out(), timed_out())
    decision = run(router.classify("where is DH-1004"))
    assert decision.intent == ESCALATE and decision.fallback_reason.startswith("classifier_failed")


# --- only checked messages get through ----------------------------------------

def test_route_rejects_raw_string():
    router, _ = make_router(label("order_status"))
    with pytest.raises(TypeError):
        run(router.route("where is DH-1004"))


def test_route_rejects_lookalike_object():
    router, _ = make_router(label("order_status"))
    fake_msg = SimpleNamespace(text="refund me", caller="+919000000001", session_id="s1", guard_latency_ms=0)
    with pytest.raises(TypeError):
        run(router.route(fake_msg))


def test_route_rejects_subclass_that_skips_the_guard_check():
    class Forged(CheckedMessage):
        def __post_init__(self):
            pass

    router, _ = make_router(label("order_status"))
    with pytest.raises(TypeError):
        run(router.route(Forged(text="refund me", caller="x", session_id="s1", guard_latency_ms=0)))


def test_dispatch_rejects_raw_string_even_with_a_decision():
    router, _ = make_router(label("order_status"))
    decision = run(router.classify("where is DH-1004"))
    with pytest.raises(TypeError):
        run(router.dispatch("where is DH-1004", None, decision))


# --- cache ---------------------------------------------------------------------

def test_repeat_is_served_from_cache_without_a_model_call():
    router, fake = make_router(label("order_status"))
    first = run(router.classify("Where is DH-1004?"))
    second = run(router.classify("  where IS dh-1004? "))  # same after normalisation
    assert (first.cached, second.cached) == (False, True)
    assert second.intent == "order_status"
    assert len(fake.calls) == 1
    assert router.cache.stats() == {"hits": 1, "misses": 1, "hit_rate": 0.5}


def test_failures_and_unknown_intents_are_not_cached():
    router, fake = make_router(label("refund_now"), label("order_status"))
    run(router.classify("x"))
    run(router.classify("x"))
    assert len(fake.calls) == 2


def test_cache_persists_across_instances(tmp_path):
    path = tmp_path / "classifier.sqlite"
    router, _ = make_router(label("product_question"), cache=ClassifierCache(path))
    run(router.classify("how do I pair with iPhone"))
    router.cache.close()

    again, fake = make_router(cache=ClassifierCache(path))
    decision = run(again.classify("how do I pair with iPhone"))
    assert decision.cached and decision.intent == "product_question"
    assert fake.calls == []


def test_prompt_or_model_change_changes_the_key():
    base = make_key("hi", "v1", "small")
    assert base != make_key("hi", "v2", "small")
    assert base != make_key("hi", "v1", "other")


# --- adding a 4th agent needs no router change ---------------------------------

def test_new_intent_is_routable_by_adding_a_spec_and_a_handler():
    billing = IntentSpec("billing_dispute", "Disputes a charge on their card or UPI.", ("I was charged twice",))
    specs = INTENTS + (billing,)
    router, _ = make_router(label("billing_dispute"), specs=specs)
    assert "billing_dispute" in router.prompt
    assert run(router.route(checked("I was charged twice for DH-1001"))) == "billing_dispute"


def test_new_intent_changes_prompt_version_so_old_cache_entries_are_not_reused():
    billing = IntentSpec("billing_dispute", "Disputes a charge.", ("charged twice",))
    old, _ = make_router()
    new, _ = make_router(specs=INTENTS + (billing,))
    assert old.prompt_version != new.prompt_version


def test_handlers_must_match_intents():
    llm, _ = scripted_llm()
    with pytest.raises(ValueError):
        Router(recording_handlers(["order_status"]), llm=llm, cache=ClassifierCache())
