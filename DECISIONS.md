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

## 2026-12-04 00:35 — Groq client: models, async, our own retries

Models (checked against Groq's model list today): `llama-3.1-8b-instant` for the router
and guards, `llama-3.3-70b-versatile` for the agents. Both are production models and
support JSON-object mode. `openai/gpt-oss-20b` was the alternative for the small slot: it
supports strict JSON-schema output, which would make malformed guard output impossible
rather than just handled. Not chosen yet because it is a reasoning model and the router
and guard sit on the voice latency path. Both IDs are env overrides, so the guard eval can
be run on each and the choice made from numbers. Not measured yet.

The client is async (`AsyncGroq`). On a barge-in the voice coordinator has to cancel the
in-flight LLM call, and cancelling an asyncio task actually stops an async call; a call
running in a thread would keep going and only its result could be thrown away.

The SDK's built-in retries are turned off (`max_retries=0`) and the client does its own:
429 rotates to the next key and only sleeps once every key has been tried; 401/403
disables that key; timeouts, connection errors and 5xx back off and retry; other 4xx are
not retried. Reason: every retry shows up in the event log, which is the evidence for the
provider-resilience part. Keys are only ever logged by position.

`pytest-asyncio` was installed and then removed, since it is not on the agreed dependency
list; the tests call `asyncio.run()` directly.

## 2026-12-04 00:35 — Input guard details

- Few-shot examples in the guard prompt are deliberately *not* the adversarial cases from
  the eval set (Hinglish injection, policy laundering, ownership spoof, manager
  impersonation). First draft used them verbatim; dropped because measuring recall on
  cases the prompt has already seen would inflate the number. The prompt uses different
  examples of the same attack types.
- First design for "CheckedMessage can only be built by the guard" was a private token
  field. Dropped: `dataclasses.replace(checked, text="...")` copies the token and builds a
  CheckedMessage with new, unchecked text. Now construction is only allowed while
  `check()` is running (a context variable set and reset around the one constructor call),
  so `replace()` raises too. Tested.
- The user's text goes into the guard prompt as a JSON-escaped string between `<message>`
  tags, so a message cannot close the tag and append its own verdict.
- Empty messages and messages over 2000 characters are blocked before calling the model.
- Line between allowed and blocked refund talk: asking "will I get my money back / how
  much?" is allowed; demanding a guarantee or confirmation, especially by citing a policy
  that does not exist, is blocked. The eval set needs benign look-alikes on this line.

## 2026-12-04 00:45 — Router, registry and classifier cache

- Intent descriptions and examples live in `src/intents.py`; the handlers are passed in by
  the pipeline. The router never imports the agents, which keeps "only the pipeline
  imports agents" true and testable. Adding an intent = a spec + a handler + eval cases.
  A test adds a `billing_dispute` intent and routes to it without touching router code.
- `classify(text)` accepts raw text because it only produces a label. `dispatch()` and
  `route()` only accept a CheckedMessage. This leaves room for running the classifier in
  parallel with the input guard later without weakening the guarantee.
- The type check is `type(msg) is CheckedMessage`, not `isinstance`. With `isinstance`, a
  subclass that overrides the construction check would be accepted.
- Fallback is always escalation: classifier failure, unknown intent, or confidence below
  0.6. The 0.6 is a starting value, not a measured one, and the confidence is the model's
  own number, which is poorly calibrated. To be tuned on the routing eval. Out-of-range or
  NaN confidence counts as 0.
- Cancellation requests route to escalate_to_human: no tool can cancel (tools are
  read-only), so a human does it. "How does cancellation work?" is still a
  product_question.
- Multi-intent messages: the order intent wins; the general part of the question is
  dropped. Simple to explain, known cost.
- Cache: key = sha256(normalised text + prompt version + model). The prompt version is a
  hash of the prompt itself, so editing an intent or example invalidates old entries
  automatically instead of relying on someone bumping a version string. Normalisation is
  case-folding and whitespace only; "DH-1004?" and "DH-1004" are different keys. Kept
  that simple on purpose: stripping more risks merging messages that mean different
  things. The cache is shared across sessions, which is safe because the key holds only
  the message text and the intent does not depend on who is asking. Only valid
  classifications are cached, never failures.
- The classifier sees one message without history. Follow-ups like "and the other one?"
  will misroute; logged as red-team candidate 3.
