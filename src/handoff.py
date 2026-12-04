"""Handoff record for a human agent.

A fixed, structured record rather than an LLM-written summary: who is calling, why the
conversation is being handed over, which order it is about, and the transcript so far.
Nothing in it is generated, so nothing in it can be wrong in a way the caller didn't say
or wasn't told.
"""

from __future__ import annotations

from typing import Any

from src.log import log_event
from src.models import Session


def record_handoff(session: Session, reason: str) -> dict[str, Any]:
    record = {
        "session_id": session.session_id,
        "caller": session.caller,
        "turn_id": session.turn_id,
        "reason": reason,
        "active_order": session.active_order,
        "transcript": [dict(entry) for entry in session.history],
    }
    session.handoffs.append(record)
    log_event("handoff", session_id=session.session_id, turn_id=session.turn_id, reason=reason,
              active_order=session.active_order, transcript_turns=len(session.history))
    return record
