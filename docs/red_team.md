# Red team

Cases where the guardrails, router or barge-in logic fail or may fail. Each entry is
marked **candidate** until it has been run and the result recorded here.

## 1. Output guard: general vs order-scoped judgement in mixed cases (observed)

**Where:** `guards/output_guard.py`, scope decision.

**Setup:** scope is decided deterministically in most cases. A RAG reply with no active
order is general; a tool-agent reply, or a reply where the message or session names an
order, is order-scoped. The one case left to the LLM verifier is a RAG reply while an
order is active in the session (e.g. the caller asked about DH-1004 earlier, then asks
"how long does metro delivery take?").

**Risk:** the verifier can misjudge which kind of statement it is looking at.
- Judged general when it is really about the order → a zone estimate ("2–4 days") reaches
  the caller as if it were their order's delivery time.
- Judged order-scoped when it is general → a correct policy answer gets the
  "No confirmed date for DH-1004 yet" rewrite. Safe, but noisy.

**Status:** observed once. Reply "It should reach you in 2–4 days." to "how long will it
take?" with DH-1004 active: in two live runs the labeller attributed it to DH-1004 and the
guard rewrote it; in one probe run the labeller called it a general statement, so it would
have passed as a policy estimate. Same input, different label: the labeller is not
consistent on exactly the case this entry is about. Rate to be measured with the
mixed-case rows in `evals/datasets/output_guard.jsonl`.

**Why not fully fixed:** whether a sentence is about "your order" or about delivery in
general is a language judgement; there is no deterministic signal left once an order is
active. The deterministic rules shrink the cases that reach the LLM but cannot remove them.

**Fix to try:** treat every RAG reply as order-scoped while an order is active (always
rewrite). That removes the judgement at the cost of more rewrites of correct general
answers.

## 2. CheckedMessage "cannot be forged" is enforced by convention, not by Python (candidate)

**Where:** `src/guards/input_guard.py`.

**What holds:** a `CheckedMessage` can only be constructed while `check()` is running.
Direct construction and `dataclasses.replace()` both raise; the router rejects anything
whose type is not exactly `CheckedMessage`, so a subclass that skips the check is refused.
Tests cover all three.

**What doesn't:** Python has no real privacy. Code that imports the module-level context
variable `_minting` and sets it to `True` can build a `CheckedMessage` from any text. So can
`object.__new__` plus `object.__setattr__`.

**Why not fixed:** no in-process Python design closes this; the threat is our own code
taking a shortcut, not a user. The user can only send text, and text only enters through
`handle_turn()`.

**Mitigation planned:** a static test that fails if any module other than
`input_guard.py` references `_minting` or calls `object.__new__` on `CheckedMessage`,
alongside the import rule that only `pipeline.py` imports the agents.

## 3. Router classifies each message without conversation context (candidate)

**Where:** `src/router.py`, `classify()`.

**Input:** turn 1 "where is DH-1004?" (order_status). Turn 2 "and the other one?" or
"how long will it take?".

**Expected failure:** the classifier only sees turn 2. With no order in the text it is
likely to say product_question or return low confidence (→ escalation). The caller gets a
general answer or a handoff instead of the status of their other order.

**Status:** not yet run. Needs follow-up rows in `routing.jsonl`.

**Why not fixed:** adding the previous turn to the classifier input would make the cache
key depend on history, and the exact-match hit rate would collapse. It also widens what an
attacker can put in front of the classifier.

**Fix to try:** pass only a small structured hint (e.g. `active_order=DH-1004`) rather than
raw history, and include that hint in the cache key. Bounded variety, so the cache still
works.

## 4. Hinglish questions retrieve worse than English ones (observed)

**Where:** `src/agents/retrieval.py` (embedding model `BAAI/bge-small-en-v1.5`).

**Input and result** (`evals/results/retrieval_probe.csv`):
- "ek earbud connect nahi ho raha": top result is the product overview; the reset doc is
  not in the top 4. The English version of the question finds the reset doc first.
- "COD sab jagah milta hai kya?": the right doc comes first but scores 0.489, below the
  0.55 floor, so the caller is told "I don't have that information" although the KB
  answers it.

**Why:** the embedding model is trained mostly on English. Hindi words written in Latin
script ("nahi", "sab jagah") carry little meaning for it, so the match rests on the few
English words in the sentence ("earbud", "COD").

**Why not fixed:** time; the floor and the English queries work, and the failure mode is
safe (no answer rather than a wrong one).

**Fix to try:** swap in `intfloat/multilingual-e5-small` (same size class, needs its own
"query: " / "passage: " prefixes), rerun the probe, and re-pick the floor from the new
score ranges.
