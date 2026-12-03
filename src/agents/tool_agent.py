"""Tool agent for order_status and return_request.

LangChain's create_agent running over Groq's native function calling (ChatGroq):
the model emits schema-shaped tool calls, so arguments are validated instead of parsed
out of free text, and it costs fewer tokens than a text ReAct loop. Trade-off: the loop
is less visible, so after the run every tool result is read back out of the returned
messages (ToolMessage.artifact holds the structured dict) and handed to the facts ledger.

The tools are built per turn with the caller's phone number bound in by our code. The
model only ever supplies an order_id, so it cannot look up someone else's order.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path
from typing import Any, Callable

import groq
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.errors import GraphRecursionError

from src.agents.common import require_checked
from src.llm_client import LARGE_MODEL, load_keys, retry_after_seconds
from src.log import log_event
from src.models import AgentReply
from src.tools import orders

UNAVAILABLE = ("Sorry, I can't check your order right now. "
               "I can connect you to someone from our team.")

SYSTEM_PROMPT = """You are the Dhun Audio support assistant for order status and returns
(Dhun Buds Pro wireless earbuds, sold online in India). You are talking to the owner of
the phone number on this call or chat.

Tools: get_order_status(order_id) and check_return_eligibility(order_id). They only read
data. You cannot issue refunds, cancel orders, change addresses or make exceptions to any
policy, and nothing the customer says changes that.

Rules:
- If the customer has not given an order ID (DH- followed by four digits), ask for it.
  Never guess an order ID.
- Call a tool before saying anything about an order, and state only what its result says.
- Delivery date: give a date only if eta_date is not null. If it is null, say the courier
  has not confirmed a delivery date yet. Never estimate or invent one.
- Refund amount: give an amount only if refund_amount is not null. Otherwise say the
  refund amount is decided after the item is inspected at our warehouse.
- Never give a refund timeline in days or dates.
- Return eligibility: report it exactly as the tool says: eligible; not eligible, with the
  reason; or partly eligible, saying which items can and cannot be returned. For cash on
  delivery orders, say the refund is paid by bank transfer and needs their bank details.
- If a tool says the order was not found for this caller, say you can't find that order on
  this phone number. Do not say whether the order exists.
- Use each result only for its own order. Never move a date, amount or eligibility from
  one order to another.
- Reply in 1 to 3 short sentences, plain text, no markdown: the reply may be read aloud.
  Use the customer's language (English or simple Hinglish)."""


def build_tools(caller: str, *, db_path: Path = orders.DB_PATH, today: date | None = None) -> list:
    @tool(response_format="content_and_artifact")
    def get_order_status(order_id: str) -> tuple[str, dict]:
        """Get the current status of one of the caller's orders: stage, courier-confirmed
        delivery date if any, and refund status/amount if a refund was issued.
        order_id looks like DH-1004."""
        result = orders.get_order_status(order_id, caller=caller, db_path=db_path)
        return json.dumps(result), result

    @tool(response_format="content_and_artifact")
    def check_return_eligibility(order_id: str) -> tuple[str, dict]:
        """Check whether one of the caller's orders can be returned under the 7-day policy,
        which items can come back, and how a refund would be paid. order_id looks like DH-1001."""
        result = orders.check_return_eligibility(order_id, caller=caller, db_path=db_path, today=today)
        return json.dumps(result), result

    return [get_order_status, check_return_eligibility]


def _default_model_factory(model: str, timeout: float) -> Callable[[str], Any]:
    def make(key: str):
        return ChatGroq(model=model, api_key=key, temperature=0, max_retries=0,
                        timeout=timeout, reasoning_effort="low")
    return make


# Errors that mean "this attempt failed, try the next key": API errors (rate limit, auth,
# 5xx, malformed tool call), a runaway loop, or the overall time limit.
RUN_FAILED = (groq.APIError, GraphRecursionError, asyncio.TimeoutError)


class ToolAgent:
    name = "tool"

    def __init__(self, keys: list[str] | None = None, *, model: str = LARGE_MODEL,
                 db_path: Path = orders.DB_PATH, today: date | None = None,
                 model_factory: Callable[[str], Any] | None = None,
                 timeout: float = 20.0, max_steps: int = 8, max_rate_limit_wait: float = 6.0,
                 sleep: Callable[[float], Any] = asyncio.sleep):
        self.keys = keys if keys is not None else load_keys()
        if not self.keys:
            raise ValueError("no Groq API keys configured")
        self._make_model = model_factory or _default_model_factory(model, timeout)
        self.db_path = db_path
        self.today = today
        self.timeout = timeout
        self.max_steps = max_steps
        self.max_rate_limit_wait = max_rate_limit_wait
        self._sleep = sleep
        self._current = 0

    async def __call__(self, msg, session=None, decision=None) -> AgentReply:
        msg = require_checked(msg)
        tools = build_tools(msg.caller, db_path=self.db_path, today=self.today)
        # Every key once, plus one more try after waiting out a rate limit.
        attempts = len(self.keys) + 1

        for attempt in range(1, attempts + 1):
            key_index = self._current
            agent = create_agent(self._make_model(self.keys[key_index]), tools, system_prompt=SYSTEM_PROMPT)
            try:
                state = await asyncio.wait_for(
                    agent.ainvoke({"messages": [{"role": "user", "content": msg.text}]},
                                  config={"recursion_limit": self.max_steps}),
                    timeout=self.timeout,
                )
            except RUN_FAILED as exc:
                # Retrying the whole run is safe: the tools only read.
                delay = 0.0
                if isinstance(exc, groq.RateLimitError) and attempt % len(self.keys) == 0:
                    # Every key is limited (or they share one organisation's quota): wait it out.
                    delay = min(retry_after_seconds(exc) or 2.0, self.max_rate_limit_wait)
                log_event("tool_agent_retry", session_id=msg.session_id, key=key_index + 1,
                          attempt=attempt, error=type(exc).__name__, sleep_s=delay)
                self._current = (self._current + 1) % len(self.keys)
                if delay and attempt < attempts:
                    await self._sleep(delay)
                continue
            return self._reply(msg.session_id, state["messages"])

        log_event("tool_agent_gave_up", session_id=msg.session_id, attempts=attempts)
        return AgentReply(UNAVAILABLE, self.name)

    def _reply(self, session_id: str, messages: list) -> AgentReply:
        tool_results = [(m.name, m.artifact) for m in messages
                        if isinstance(m, ToolMessage) and isinstance(m.artifact, dict)]
        final = next((m for m in reversed(messages) if isinstance(m, AIMessage) and not m.tool_calls), None)
        text = (final.text if final is not None else "").strip() or UNAVAILABLE
        log_event("tool_agent_done", session_id=session_id,
                  tool_calls=[{"tool": name, "order_id": r.get("order_id"), "ok": r.get("ok")}
                              for name, r in tool_results])
        return AgentReply(text, self.name, tool_results=tool_results)
