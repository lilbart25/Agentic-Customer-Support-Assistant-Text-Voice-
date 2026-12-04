"""Escalation handler for escalate_to_human, out_of_scope and every router fallback.

Fixed replies, no LLM call: this handler is where uncertain messages land, so it should
be the one handler that cannot fail.
- escalate_to_human (asked for a person, or wants something only a person can do):
  hand over, with a handoff record for the human.
- router fallback (classifier failed, unknown intent, low confidence): hand over too,
  saying so plainly rather than guessing.
- out_of_scope: say what we can help with; no handoff.
"""

from __future__ import annotations

from src.agents.common import require_checked
from src.handoff import record_handoff
from src.intents import ESCALATE
from src.models import AgentReply

HANDOFF = ("I'm passing you to someone from our team. They'll see this conversation, "
           "so you won't need to repeat yourself.")
UNSURE = ("I want to make sure you get the right help, so I'm passing you to someone from our team. "
          "They'll see this conversation, so you won't need to repeat yourself.")
OUT_OF_SCOPE = ("I can help with Dhun Buds Pro, your Dhun Audio orders and our policies. "
                "Is there something there I can help with?")


class EscalationAgent:
    name = "escalation"

    async def __call__(self, msg, session=None, decision=None) -> AgentReply:
        msg = require_checked(msg)
        if decision is not None and decision.intent == "out_of_scope":
            return AgentReply(OUT_OF_SCOPE, self.name)

        fallback = getattr(decision, "fallback_reason", None)
        if session is not None:
            record_handoff(session, f"router_fallback: {fallback}" if fallback else ESCALATE)
        return AgentReply(UNSURE if fallback else HANDOFF, self.name)
