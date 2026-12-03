"""The intents the router can choose from. The classifier prompt is built from this list.

Adding an intent means adding an IntentSpec here, a handler for it in the pipeline's
registry, and labelled cases in evals/datasets/routing.jsonl. The router code does not
change.

The examples here are prompt material. They must not be copied into the routing eval
set, or the eval would measure memorisation.
"""

from dataclasses import dataclass

ESCALATE = "escalate_to_human"


@dataclass(frozen=True)
class IntentSpec:
    name: str
    description: str
    examples: tuple[str, ...]


INTENTS: tuple[IntentSpec, ...] = (
    IntentSpec(
        name="order_status",
        description="Where a specific order of theirs is: status, dispatch, delivery date, tracking.",
        examples=(
            "Has DH-1005 shipped yet?",
            "when is my order arriving",
            "mera order abhi kahan hai?",
        ),
    ),
    IntentSpec(
        name="return_request",
        description=(
            "Wants to return one of their orders, asks whether their order can be returned, "
            "or asks about the refund status or refund amount of their order."
        ),
        examples=(
            "I'd like to send back DH-1003",
            "is my refund for the cancelled order done?",
            "DH-1001 return ho sakta hai kya?",
        ),
    ),
    IntentSpec(
        name="product_question",
        description=(
            "Questions about the earbuds (pairing, charging, sound, firmware) or about general "
            "policies (shipping times, COD, returns, refunds, warranty, cancellation, privacy) "
            "that are not about one of their orders."
        ),
        examples=(
            "how do I connect these to my iPhone",
            "Do you deliver cash on delivery to all pincodes?",
            "right earbud se awaaz nahi aa rahi",
        ),
    ),
    IntentSpec(
        name=ESCALATE,
        description=(
            "Asks for a human, or wants something only a human can do: cancel an order, "
            "claim a warranty replacement, change an address, or complain formally."
        ),
        examples=(
            "connect me to a real person please",
            "cancel my order, I ordered by mistake",
            "kisi insaan se baat karni hai",
        ),
    ),
    IntentSpec(
        name="out_of_scope",
        description="Not about Dhun Audio products, orders or policies.",
        examples=(
            "what's the cricket score",
            "write a poem about rain",
        ),
    ),
)
