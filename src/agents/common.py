"""Shared types and checks for the agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.guards.input_guard import CheckedMessage


def require_checked(msg: Any) -> CheckedMessage:
    """Every agent calls this first. Anything that is not exactly a CheckedMessage is refused."""
    if type(msg) is not CheckedMessage:
        raise TypeError("agents only accept a CheckedMessage")
    return msg


@dataclass(frozen=True)
class Passage:
    doc: str        # file stem, e.g. "10_refunds"
    title: str      # doc title, e.g. "Refunds"
    section: str    # section heading
    text: str       # section body
    score: float = 0.0


@dataclass
class AgentReply:
    text: str
    agent: str
    passages: list[Passage] = field(default_factory=list)       # KB passages retrieved this turn
    sources: list[str] = field(default_factory=list)            # docs the answer actually cited
    tool_results: list[dict[str, Any]] = field(default_factory=list)  # raw tool outputs, for the ledger
