"""Plain data types shared by the agents, the facts ledger, the guards and the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Session:
    """One conversation. The same object is used by the text CLI and the voice coordinator.

    history holds what the caller said and what they were actually given (after the output
    guard). active_order is the order the conversation is about, used by the output guard
    to decide scope; it never confirms anything about that order.
    """

    session_id: str
    caller: str
    active_order: str | None = None
    turn_id: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    handoffs: list[dict[str, Any]] = field(default_factory=list)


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
    passages: list[Passage] = field(default_factory=list)              # KB passages retrieved this turn
    sources: list[str] = field(default_factory=list)                   # docs the answer actually cited
    tool_results: list[tuple[str, dict[str, Any]]] = field(default_factory=list)  # (tool name, result)
