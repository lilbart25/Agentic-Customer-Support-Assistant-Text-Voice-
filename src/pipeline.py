"""The one way into the support system, for text and voice alike.

    handle_turn(raw_text, session) -> Reply

    raw text -> input guard -> router -> agent -> facts ledger -> output guard -> reply

- The input guard is the only producer of a CheckedMessage. A blocked message gets a
  fixed reply from this module; no router call, no agent, no output guard.
- The router dispatches only a CheckedMessage to the handler registered for its intent.
- Every agent reply goes through the output guard against this turn's facts ledger,
  built from the agent's own tool results and retrieved passages.

This is the only module that imports the agents (src/agents/*).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from src.agents.escalation import EscalationAgent
from src.agents.rag_agent import RagAgent
from src.retrieval import Retriever, load_kb
from src.agents.tool_agent import ToolAgent
from src.cache import ClassifierCache
from src.facts import FactsLedger
from src.guards import input_guard
from src.guards.input_guard import ATTACK_CATEGORIES, Blocked
from src.guards.output_guard import ORDER_ID, check_output, normalise_order_id
from src.handoff import record_handoff
from src.llm_client import LLMClient
from src.log import log_event
from src.models import AgentReply, Session
from src.router import Router

CACHE_PATH = Path(__file__).resolve().parents[1] / ".cache" / "classifier.sqlite"

# Replies for blocked input. Fixed text: nothing an attacker wrote can shape them.
REFUSAL = ("I can't help with that. I can check your order status or whether an order can be "
           "returned, answer questions about Dhun Buds Pro, or connect you to our team.")
GUARD_DOWN = "Sorry, I'm having trouble right now. I'm passing you to someone from our team."
NOT_HEARD = "Sorry, I didn't catch that. Could you say it again?"
TOO_LONG = "That message is too long for me. Could you send a shorter version?"
AGENT_FAILED = "Sorry, something went wrong on our side. I'm passing you to someone from our team."


@dataclass
class Reply:
    text: str
    turn_id: int
    session_id: str
    blocked: bool = False
    block_category: str | None = None
    intent: str | None = None
    agent: str | None = None
    guard_changed: bool = False                        # the output guard rewrote or replaced the reply
    marks_ms: dict[str, float] = field(default_factory=dict)  # stage end times, ms since turn start


def blocked_reply(blocked: Blocked) -> tuple[str, bool]:
    """(text, hand over?) for a message the input guard refused."""
    if blocked.category in ATTACK_CATEGORIES:
        return REFUSAL, False
    if blocked.category == "empty":
        return NOT_HEARD, False
    if blocked.category == "too_long":
        return TOO_LONG, False
    return GUARD_DOWN, True  # guard unavailable or malformed output: fail closed, then a human


def next_active_order(current: str | None, user_text: str, tool_results: list[tuple[str, dict[str, Any]]]) -> str | None:
    """The last order ID the caller named; else the last order a tool confirmed; else unchanged.

    Only affects how strictly the output guard scopes the next reply. It never confirms a fact.
    """
    named = [normalise_order_id(m) for m in ORDER_ID.findall(user_text)]
    if named:
        return named[-1]
    confirmed = [r["order_id"] for _, r in tool_results if r.get("ok")]
    return confirmed[-1] if confirmed else current


class Pipeline:
    def __init__(self, *, llm: LLMClient, router: Router, today: date | None = None):
        self.llm = llm
        self.router = router
        self.today = today

    async def handle_turn(self, raw_text: str, session: Session) -> Reply:
        started = time.perf_counter()
        session.turn_id += 1
        turn_id, sid = session.turn_id, session.session_id
        marks: dict[str, float] = {}

        def mark(stage: str) -> None:
            marks[stage] = round((time.perf_counter() - started) * 1000, 1)

        log_event("turn_start", session_id=sid, turn_id=turn_id, text=raw_text)

        checked = await input_guard.check(raw_text, caller=session.caller, session_id=sid, llm=self.llm)
        mark("guard_done")

        if isinstance(checked, Blocked):
            text, hand_over = blocked_reply(checked)
            session.history.append({"turn": turn_id, "role": "user", "text": raw_text,
                                    "blocked": checked.category})
            session.history.append({"turn": turn_id, "role": "assistant", "text": text})
            if hand_over:
                record_handoff(session, f"input_guard: {checked.category}")
            reply = Reply(text, turn_id, sid, blocked=True, block_category=checked.category, marks_ms=marks)
            return self._finish(reply, started)

        session.history.append({"turn": turn_id, "role": "user", "text": checked.text})

        decision = await self.router.classify(checked.text)
        mark("route_done")
        try:
            agent_reply: AgentReply = await self.router.dispatch(checked, session, decision)
        except Exception as exc:  # a bug in a handler must not crash the turn; cancellation still propagates
            log_event("agent_error", session_id=sid, turn_id=turn_id, intent=decision.intent,
                      error=type(exc).__name__)
            session.history.append({"turn": turn_id, "role": "assistant", "text": AGENT_FAILED})
            record_handoff(session, f"agent_error: {type(exc).__name__}")
            reply = Reply(AGENT_FAILED, turn_id, sid, intent=decision.intent, marks_ms=marks)
            return self._finish(reply, started)
        mark("agent_done")

        ledger = FactsLedger()
        for tool_name, result in agent_reply.tool_results:
            ledger.add_tool_result(tool_name, result)
        ledger.add_passages(agent_reply.passages)

        checked_out = await check_output(
            agent_reply.text, agent=agent_reply.agent, user_text=checked.text, ledger=ledger, llm=self.llm,
            active_order=session.active_order, session_id=sid, today=self.today,
        )
        mark("output_guard_done")

        session.active_order = next_active_order(session.active_order, checked.text, agent_reply.tool_results)
        session.history.append({"turn": turn_id, "role": "assistant", "text": checked_out.text})
        reply = Reply(checked_out.text, turn_id, sid, intent=decision.intent, agent=agent_reply.agent,
                      guard_changed=checked_out.changed, marks_ms=marks)
        return self._finish(reply, started, ledger=ledger)

    def _finish(self, reply: Reply, started: float, ledger: FactsLedger | None = None) -> Reply:
        reply.marks_ms["total"] = round((time.perf_counter() - started) * 1000, 1)
        log_event("turn_end", session_id=reply.session_id, turn_id=reply.turn_id, text=reply.text, blocked=reply.blocked,
                  block_category=reply.block_category, intent=reply.intent, agent=reply.agent,
                  guard_changed=reply.guard_changed, marks_ms=reply.marks_ms,
                  ledger=ledger.summary() if ledger else None)
        return reply


def build_pipeline(*, llm: LLMClient | None = None, today: date | None = None,
                   cache_path: Path | None = CACHE_PATH) -> Pipeline:
    """The production wiring: real Groq client, local retriever, the intent -> handler registry."""
    llm = llm or LLMClient.from_env()
    tool_agent = ToolAgent(today=today)
    escalation = EscalationAgent()
    handlers = {
        "order_status": tool_agent,
        "return_request": tool_agent,
        "product_question": RagAgent(Retriever(load_kb()), llm),
        "escalate_to_human": escalation,
        "out_of_scope": escalation,
    }
    router = Router(handlers, llm=llm, cache=ClassifierCache(cache_path))
    return Pipeline(llm=llm, router=router, today=today)
