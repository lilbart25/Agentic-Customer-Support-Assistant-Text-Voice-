"""FactsLedger: what this turn has actually confirmed. The output guard checks claims against it.

Two kinds of entry, kept apart:
- Order facts, source "tool": typed and keyed by order_id, e.g. refund_amount[DH-1007].
  Only tool results create them.
- KB passages, source "kb": retrieved policy text. General facts, never tied to an order.

A number in a KB passage (e.g. the ₹4,999 price) can never fill an order slot, because
order slots are only written from tool results. Unknown values (None) are not recorded:
a missing fact means "not confirmed".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from src.models import Passage

# The claim types the output guard checks, and the tool fields that can confirm them.
ORDER_FACT_KINDS = ("status", "eta_date", "delivered_on", "refund_status", "refund_amount",
                    "payment_mode", "eligibility", "refund_method", "window_days",
                    "days_since_delivery")


@dataclass(frozen=True)
class Fact:
    kind: str
    value: Any
    source: Literal["tool", "kb"]
    order_id: str | None
    ref: str  # tool name, or doc name for KB facts


@dataclass
class FactsLedger:
    _order_facts: dict[tuple[str, str], Fact] = field(default_factory=dict)
    _passages: list[Passage] = field(default_factory=list)
    lookups_failed: list[dict[str, Any]] = field(default_factory=list)

    # --- writing ----------------------------------------------------------------

    def add_tool_result(self, tool: str, result: dict[str, Any]) -> None:
        """Record every confirmed value in a tool result under its order_id."""
        if not result.get("ok"):
            self.lookups_failed.append({"tool": tool, "order_id": result.get("order_id"),
                                        "error": result.get("error")})
            return
        order_id = result["order_id"]
        values = dict(result)
        if "eligible" in values:
            values["eligibility"] = values.pop("eligible")
        for kind in ORDER_FACT_KINDS:
            value = values.get(kind)
            if value is not None:
                self._order_facts[(order_id, kind)] = Fact(kind, value, "tool", order_id, tool)

    def add_passages(self, passages: list[Passage]) -> None:
        self._passages.extend(passages)

    # --- reading ----------------------------------------------------------------

    def get(self, order_id: str, kind: str) -> Fact | None:
        return self._order_facts.get((order_id, kind))

    def order_ids(self) -> list[str]:
        return sorted({order_id for order_id, _ in self._order_facts})

    def order_facts(self, order_id: str) -> dict[str, Any]:
        return {kind: f.value for (oid, kind), f in self._order_facts.items() if oid == order_id}

    def all_values(self) -> list[Any]:
        """Every confirmed tool value, any order. Used to check numbers in general statements."""
        return [f.value for f in self._order_facts.values()]

    @property
    def passages(self) -> list[Passage]:
        return list(self._passages)

    def summary(self) -> dict[str, Any]:
        """Compact form for logs and for the output guard's verifier prompt."""
        return {
            "orders": {oid: self.order_facts(oid) for oid in self.order_ids()},
            "kb_passages": [f"{p.doc} / {p.section}" for p in self._passages],
            "lookups_failed": self.lookups_failed,
        }
