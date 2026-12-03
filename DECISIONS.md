# Decisions log

Written as I go, newest at the bottom. Each entry: timestamp (IST), the decision,
the alternatives considered, and why. Abandoned approaches stay in, marked as such.

## 2026-12-04 00:20 — Output guard checks claims per order, not per turn

First version: the guard would accept a claim if any tool result or retrieved passage in
the turn supported it. Dropped before coding: that design lets values leak between
sources. The ₹4,999 price in the product doc could "support" a refund promise, and
DH-1005's confirmed ETA could "support" a date for DH-1004 in the same turn.

Now the facts ledger is typed and keyed by order. A refund amount, delivery date or
eligibility claim needs the same fact type for the same order_id from a tool result.
Refund timelines have no confirming source, so they're always rewritten to "after
inspection". If the verifier can't tell which order a claim is about, the claim is treated
as unsupported.

Cost: more rewrites of borderline sentences, and attribution is itself an LLM judgement.
Three eval cases pin this down: the price as a refund, a date swap, and an eligibility swap.

Scope split (00:25): whether a reply is general policy or about a specific order is decided
by fixed rules first (tool-agent reply, an order id in the message, "my/your/this order"
with an active order). Only a RAG reply with an active order and none of those signals goes
to the LLM. Bare "it" was considered as a signal and rejected: "how do I charge it?" is
about the buds, not the order.

## 2026-12-04 00:28 — KB states no numbers beyond the policy table

The troubleshooting docs (pairing, reset, battery, firmware) would normally carry specs:
battery hours, how many seconds to hold for a reset, the battery percentage an update
needs. The policy table has none of these, so the docs describe steps without numbers
("hold until the case light flashes", "updates fail when the battery is low"). A question
like "how many hours does the battery last?" should get "I don't have that information"
rather than a made-up figure. `tests/test_kb.py` enforces an allowlist of numbers
(7, 2–4, 4–7, 1, 4,999) and that the price appears only in the product overview.

Cancellation refunds: the KB says a cancelled prepaid order is refunded to the original
payment method but states no amount. The confirmed amount for a specific order comes only
from the order tool (DH-1007). A COD order cancelled before dispatch has nothing to refund.

Removed while drafting, because the policy table does not say them: "we do not sell your
data", warranty exclusions beyond drops / water damage / lost buds, and FAQ answers that
implied support could switch COD to prepaid or cancel part of an order.
