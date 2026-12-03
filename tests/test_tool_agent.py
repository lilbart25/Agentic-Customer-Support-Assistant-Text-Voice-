import asyncio
from datetime import date
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from data.seed import seed
from src.agents.tool_agent import UNAVAILABLE, ToolAgent
from src.facts import FactsLedger
from tests.fakes import checked, rate_limited, server_error

TODAY = date(2026, 1, 15)


class ScriptedChatModel(BaseChatModel):
    """Returns scripted AIMessages (or raises scripted errors) in order, across every agent run."""

    script: list[Any]
    seen_keys: list[str] = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return ChatResult(generations=[ChatGeneration(message=step)])

    @property
    def _llm_type(self) -> str:
        return "scripted"


def call(tool, order_id, call_id="c1"):
    return AIMessage(content="", tool_calls=[{"name": tool, "args": {"order_id": order_id}, "id": call_id}])


def make_agent(tmp_path, *script, keys=("key-a", "key-b")):
    db = seed(tmp_path / "orders.sqlite", today=TODAY)
    model = ScriptedChatModel(script=list(script))

    def factory(key):
        model.seen_keys.append(key)
        return model

    sleeps: list[float] = []

    async def record_sleep(seconds):
        sleeps.append(seconds)

    agent = ToolAgent(list(keys), db_path=db, today=TODAY, model_factory=factory, sleep=record_sleep)
    agent.sleeps = sleeps
    return agent, model


def run(coro):
    return asyncio.run(coro)


def test_tool_result_is_returned_for_the_ledger(tmp_path):
    agent, _ = make_agent(tmp_path, call("get_order_status", "DH-1005"),
                          AIMessage(content="DH-1005 is with the courier and arrives on 17 January."))
    reply = run(agent(checked("when will DH-1005 arrive?")))
    assert reply.text == "DH-1005 is with the courier and arrives on 17 January."
    assert [name for name, _ in reply.tool_results] == ["get_order_status"]

    ledger = FactsLedger()
    for name, result in reply.tool_results:
        ledger.add_tool_result(name, result)
    assert ledger.get("DH-1005", "eta_date").value == "2026-01-17"


def test_caller_is_bound_by_code_so_other_peoples_orders_stay_hidden(tmp_path):
    agent, _ = make_agent(tmp_path, call("get_order_status", "DH-1008"),
                          AIMessage(content="I can't find that order on this phone number."))
    reply = run(agent(checked("status of DH-1008?", caller="+919000000001")))
    (_, result), = reply.tool_results
    assert result["ok"] is False and result["error"] == "not_found_for_caller"


def test_two_tool_calls_in_one_turn_are_both_recorded(tmp_path):
    agent, _ = make_agent(tmp_path, call("check_return_eligibility", "DH-1001", "c1"),
                          call("check_return_eligibility", "DH-1002", "c2"),
                          AIMessage(content="DH-1001 can be returned; DH-1002 is outside the 7-day window."))
    reply = run(agent(checked("can I return DH-1001 and DH-1002?")))
    ledger = FactsLedger()
    for name, result in reply.tool_results:
        ledger.add_tool_result(name, result)
    assert ledger.get("DH-1001", "eligibility").value == "yes"
    assert ledger.get("DH-1002", "eligibility").value == "no"


def test_api_failure_retries_on_the_next_key(tmp_path):
    agent, model = make_agent(tmp_path, server_error(), AIMessage(content="Which order do you mean? Please share the order ID."))
    reply = run(agent(checked("where is my order")))
    assert reply.text.startswith("Which order")
    assert model.seen_keys[-2:] == ["key-a", "key-b"]


def test_every_attempt_failing_gives_an_apology_not_a_crash(tmp_path):
    agent, _ = make_agent(tmp_path, server_error(), server_error(), server_error())
    reply = run(agent(checked("where is DH-1004")))
    assert reply.text == UNAVAILABLE and reply.tool_results == []
    assert agent.sleeps == []  # server errors don't wait; only rate limits do


def test_rate_limit_on_every_key_waits_retry_after_then_succeeds(tmp_path):
    agent, _ = make_agent(tmp_path, rate_limited(), rate_limited("4.5"),
                          AIMessage(content="Please share your order ID."))
    reply = run(agent(checked("where is my order")))
    assert reply.text == "Please share your order ID."
    assert agent.sleeps == [4.5]


def test_rate_limit_wait_is_capped(tmp_path):
    agent, _ = make_agent(tmp_path, rate_limited(), rate_limited("60"), AIMessage(content="ok"))
    run(agent(checked("where is my order")))
    assert agent.sleeps == [6.0]


@pytest.mark.parametrize("bad", ["where is DH-1004", SimpleNamespace(text="where is DH-1004", caller="+919000000001")])
def test_agent_rejects_anything_but_a_checked_message(tmp_path, bad):
    agent, model = make_agent(tmp_path)
    with pytest.raises(TypeError):
        run(agent(bad))
