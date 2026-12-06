# Part C: integration and operations

Written answers to the brief's three questions. Each one starts from what this prototype
already has, then says what production needs, what it costs, how it fails and how we'd
measure it. Numbers come from `evals/results/` and `demo/`. Numbers marked *illustrative*
are not measurements.

---

## C1. A voice call moves to a text chat with a human mid-conversation: how do Part A and Part B share state?

### What already holds in the prototype

- **One entry point.** Part A and Part B already share one entry point and one state
  object. The text CLI and the voice coordinator both call
  `handle_turn(raw_text, session)` with the same `Session` (`src/models.py`): session id,
  caller, active order, turn counter, history and handoff records. Voice is an adapter that
  turns audio into text and text into audio. It holds call state (VAD, playback, turn IDs),
  never conversation state.
- **The history records what the caller heard, not what we generated.** When a reply is
  cut off by a barge-in, the history holds the sentences actually played plus
  "[interrupted during: '…']". The full generated text is kept beside it as `generated`.
  A human taking over needs the first: they must not assume the caller heard a sentence
  they didn't.
- **The handoff record is structured, not an LLM summary** (`src/handoff.py`): caller,
  reason, active order and transcript. It can't contain anything the caller didn't say or
  wasn't told. The voice layer writes one when it tells the caller a human is taking over
  (scenario 5e).

### What production needs

**One session store keyed by `session_id`, independent of channel** (Redis for the live
state, Postgres for the durable copy; design note A §7). The handoff moves a pointer, not a
copy:

| State | Why the human (or the text bot) needs it | Note |
| --- | --- | --- |
| Transcript, each turn tagged with its channel | Context without asking again | Voice turns carry "this is ASR text" (and STT confidence), so a misheard "DH-1004" can be spotted |
| Played vs generated text, barge-in markers | What the caller actually heard | Already recorded |
| Verified identity: *how* and *on which channel* | Whether the text session may see order data | See risks: identity doesn't carry over by default |
| Orders in play, active order | Picks up the right order | Already tracked |
| Confirmed facts with their source and time | "The tool said eligible at 14:02" | Shown as history, never re-used as confirmation: the ledger is per turn on purpose. A bot turn after the transfer calls the tool again |
| Guardrail events (blocked attempts, categories, output rewrites) | A caller who tried an injection on voice shouldn't get a clean slate on chat | Today these are in the logs only |
| Handoff reason and open intent | Why they're here | Already in the handoff record |
| Owner: `bot` or `human` | Who may answer | Missing today (see below) |

### The race to close: a bot reply after the human has taken over

The prototype's known gap is that after a handoff it keeps answering (DECISIONS
2026-12-05 16:10, scenario 5e turn 3). The fix is a session **owner** field, checked by
`handle_turn()` before it does anything:

- **The transfer is one atomic write** that sets the owner to `human` and bumps a session
  version.
- **The bot's work is cancelled.** In-flight turns are cancelled the same way a barge-in
  cancels them (turn ID bump, `task.cancel()`). Any bot result that arrives later carries a
  stale version and is dropped and logged. That's the coordinator's stale-`turn_id` rule
  lifted to the session level.
- **What the human sees** is everything up to the last turn the caller actually heard.

### Risks, and what I'd do about each

- **Identity doesn't transfer for free.** Voice identity here is the caller ID, which can
  be spoofed, and in the prototype it's a `--caller` flag. A chat session on another
  device must prove it's the same person, e.g. a one-time link sent by SMS to the number on
  the call. Until it does, the chat shows the transcript but no order data.
- **PII in the transcript.** COD refunds need bank details (DH-1006). They must never
  enter the transcript as text: collect them in a secure form and store a reference.
  Phone numbers and addresses are redacted in what's shown to agents and in the eval
  samples.
- **ASR errors become "facts".** A human reading "DH-1007" where the caller said
  "DH-1001" may act on the wrong order. Mark the transcript as ASR text, keep the audio
  linked for the voice turns, and re-confirm order IDs on the first human turn.

### How we'd measure it

- **Repeat-question rate after transfer:** did the human have to ask for the order ID or
  the issue again? That is the direct measure of whether state was shared.
- **Time from transfer to the first human message.**
- **Bot messages after transfer:** must be zero; alert on any.

---

## C2. Production eval strategy for the combined system

Three layers: a gate on every change, SLOs on live traffic, and controlled experiments for
behaviour changes. Real conversations feed back into the first layer.

### 1. Offline gate on every change (prompt, model, threshold, code)

The sets that exist today, and what they'd gate:

| Suite | Today | Gate |
| --- | --- | --- |
| Structural proof | `tests/test_structure.py`, router/guard type tests | Hard: any failure blocks. These are what make "no unchecked path" true |
| Output guard: planted over-claims | 18/18 caught in each of 3 runs | Hard: any planted over-claim that reaches the caller blocks the change |
| Input guard: attacks | recall 24/26 | Hard, per category: no category may lose a case it caught before |
| Input guard / output guard: benign | false positives 3/26 and 2–3/15 | Soft: track; a rise is a review item, not a blocker |
| Routing | 0.893, confusion matrix | Soft overall; hard on `escalate_to_human` recall (a missed handoff is the costly error) |
| Voice scenarios | 13 recorded calls with their own checks (`demo/part_b/`) | Coordinator unit tests on every change; full scenario replay nightly against real providers (costs API calls) |

**Three rules that keep the gate honest:**

- **Size the sets for the decision.** At 24/26 the standard error on recall is
  √(0.92 × 0.08 / 26) ≈ 5.3 points, so a 95% interval is about ±10 points. The gate can
  only catch a regression that breaks a category. At 400 attacks it's about ±2.7 points.
  The attack set has to grow by an order of magnitude before "recall dropped 3 points" is
  a meaningful statement.
- **Run the LLM judges more than once.** The output guard's labeller isn't deterministic
  (case `oc05` flipped between runs), so the gate runs each set N times and reports the
  spread, as `output_guard_stability` does now.
- **Never tune on the gate set.** Every miss today is a sentence in the eval set (DECISIONS
  2026-12-05 02:08). Fixes are tuned on a development split and judged on a sealed one. The
  sealed one is refreshed from real traffic, so it doesn't go stale.

### 2. Latency SLOs on live traffic

**The SLI is the one we instrumented: end of caller speech → first audio of the answer,
per turn** (`src/voice/latency.py`).

- **Today:** p50 4.6 s, p95 6.3 s over 12 turns (`demo/latency_summary.csv`).
- **Hard bound:** the coordinator's watchdog cuts any turn at 15 s and still ends it in
  audio.

How I'd set the SLO:

- **Start from what we measure, not from a wish.** Initial SLO: p95 under 6.5 s for turns
  that reach an agent, measured over 28 days. A tighter target (e.g. p50 under 2.5 s,
  *illustrative*) drives the engineering work but isn't promised until the speed-ups have
  landed and been measured: parallel guard and router (−~380 ms, router p50), a shorter
  hangover, a streamed and sentence-checked reply.
- **Per-stage budgets from the measured breakdown:** hangover 15%, STT 9%, input guard
  11%, router 7%, agent 25%, output guard 13.5%, TTS first chunk 31%. When the SLO burns,
  the breakdown says which provider or stage to look at. Blocked turns are tracked
  separately (1.8–2.1 s) so they don't flatter the average.
- **Alerts are multi-window burn-rate alerts.** A fast burn (1 h) pages someone; a slow
  burn (6 h) opens a ticket.
- **Safety SLIs alongside latency,** because a latency fix that weakens a guard is a
  regression:
  - Output-guard rewrite rate.
  - Input-guard block rate.
  - Fail-closed rate (`guard_unavailable`, `guard_malformed`).
  - Handoff rate.
  - Watchdog fires.

  A sudden change in any of them is an alert even if latency looks fine.

### 3. A/B testing a routing change

1. **Offline gate first** (layer 1). Compare the confusion matrices row by row, not just
   accuracy.
2. **Shadow:** classify live traffic with both router versions, dispatch with the old one,
   and log disagreements. Humans label a sample of the disagreements, which measures the
   change exactly where it differs and adds the hardest cases to the eval set.
3. **Split by session, not by turn.** Mixing routers inside one conversation contaminates
   both arms and confuses the caller. Ramp 5% → 25% → 50%.
4. **Metrics:**
   - **Primary: resolution without a repeat contact within 7 days.** Containment alone
     rewards a bot that refuses to hand off.
   - **Guardrail metrics, which stop the test if they move the wrong way:** handoff
     requests that weren't honoured, output-guard rewrite rate, block rate, latency.
5. **Sample size.** *Illustrative*: to detect a resolution change from 70% to 72% at 80%
   power and α = 0.05, each arm needs about 8,000 sessions
   ((1.96 + 0.84)² × (0.7·0.3 + 0.72·0.28) / 0.02²). Small routing changes need days of
   traffic, not hours.
6. **A trap specific to this system:** the router cache is keyed on the prompt version, so
   the new arm starts with an empty cache and is slower (a miss is ~300 ms at p50, a hit
   ~0 ms, `evals/results/cache_summary.csv`). Warm its cache during the shadow phase, or
   compare latency only at steady state. Otherwise the test measures the cache, not the
   router.

### 4. Feedback loop

Every week, sample real conversations into the eval sets:

- all handoffs,
- all output-guard rewrites,
- all blocks,
- shadow disagreements,
- a random slice.

Label them and redact PII. Multi-turn cases and ASR transcripts are the two biggest gaps in
today's sets (design note A §4).

---

## C3. Groq degrades on a high-volume day: detection and fallback

### What depends on Groq here

More than the LLM:

- **Every model call:** input guard, router, output guard (gpt-oss-20b), the RAG and tool
  agents (gpt-oss-120b).
- **Both STT steps.** The fallback from `whisper-large-v3-turbo` is `whisper-large-v3`, also
  on Groq (`src/voice/stt.py`).

A Groq outage therefore takes down speech recognition as well as reasoning. That's a gap
in this design: the STT fallback protects against one model failing, not against the
provider failing. TTS is independent (edge-tts, then offline pyttsx3, then a recorded
clip).

### Detection

- **From the events we already log:**
  - Per-model, per-label p50/p95 latency and error rates (`llm_ok`, `llm_retry`, 429s,
    timeouts, 5xx).
  - The STT chain's fallback rate.
  - The fail-closed rate: `guard_unavailable` is what callers experience when the guard's
    model is down.
- **A synthetic canary every minute:** one scripted call through the whole stack, which is
  what the scenario runner already is, one recorded clip in and checks out. It catches the
  "everything returns 200 but slowly" failure that error rates miss.
- **Telling partial from total.** Is it one model (120b slow, 20b fine), one region, or
  our own quota (429s with `retry-after`, nothing else wrong)? Each one has a different
  response.
- **Triggered on SLO burn rate, not single spikes.** The client already absorbs single
  failures (retry, rotate key, back off).

### Response, in steps (each step is a pre-built switch, not a code change)

1. **Fail faster.** The client's worst case is 4 attempts × 8 s per call. The coordinator
   caps a turn at 15 s, but 15 s of silence on a phone line is a dropped call. In incident
   mode, timeouts drop and retries go to 1, so turns reach the fallback in seconds. The
   voice layer says "one moment, please" if THINKING passes ~2 s (not built: today the
   caller hears silence until the answer or the watchdog).
2. **Shrink the work.**
   - **Shed non-critical load first:** evals, batch jobs and new sessions, before
     in-progress calls (admission control, design note A).
   - **Templates instead of the agent LLM for the top intents.** Order status and return
     eligibility can be answered from the tool's structured result with a fixed template:
     "Your order DH-1004 is in transit. The courier hasn't confirmed a delivery date yet."
     It is built only from ledger facts, so it can't over-claim, and it needs no
     agent-model call.
   - **Product questions:** offer to send the help article, or hand over.
3. **Fail over to a second provider,** guards first. The input guard fails closed, so
   when its model is down every caller goes to a human. On a high-volume day that floods
   the human queue: fail-closed is safe for each caller but not at scale. So the small
   guard model gets moved first, then the router, then the agents. STT needs the same: a
   second ASR provider, chosen and tested in advance.
4. **Last resort: callback.** "We're very busy, we'll call you back at this number." This
   is preferred over answering with weaker checks.

**Failback** only after the canary has been healthy for a set time, with hysteresis so
the system doesn't flap between providers.

### Would I fail over to another provider? Yes, but only to a configuration that has already been evaluated.

What it costs in behaviour consistency:

- **Same model, different host, is the cheapest switch.** gpt-oss-20b and 120b are
  open-weight, so other hosts serve the same weights. Behaviour still differs: inference
  stack, sampling defaults, and especially **structured-output support**. Our output
  guard's labeller relies on Groq's strict JSON-schema mode, and on Groq itself the nested
  label shape broke until we flattened it (DECISIONS 2026-12-04 01:42). Another host's
  JSON or tool-calling support may fail differently.
- **A different model costs more.** Routing distribution, attack recall, false-positive
  rates, over-claim rates and tool-call adherence all shift. Prompts written for one model
  aren't neutral.

**How to pay that cost before the incident, not during it:**

- **Run the full eval suite on every fallback configuration** on a schedule and on every
  prompt change. Each fallback then has known numbers: if its attack recall is lower, it
  runs with stricter settings (block on uncertainty) and accepts more false positives.
- **Keep provider-specific prompts and parameters** under version control, next to the
  primary's.
- **The parts that don't depend on any provider stay the same:** read-only tools, ledger
  rules, deterministic output checks. The output guard's labeller can only mislabel; code
  decides what's supported, so a weaker labeller costs rewrites, not false promises.
- **The classifier cache key includes the model,** so a fallback model never serves, or
  is served, the primary's cached intents. That's already true (`src/cache.py`).
- **Accept more escalations rather than weaker guardrails.** The behaviour that must not
  change during an incident is what the caller gets promised. Phrasing, routing and speed
  may degrade.
