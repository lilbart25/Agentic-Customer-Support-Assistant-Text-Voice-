# Modules

One short entry per module: what it does, inputs/outputs, and what breaks it.

## data/seed.py
- Rebuilds `data/orders.sqlite` from scratch with 9 mock orders (DH-1001..DH-1009), each one built to exercise one policy case.
- Input: today's date (overridable for tests). Output: the SQLite file; the schema uses CHECK constraints so an ETA date without a courier confirmation, or a refund amount without an issued refund, cannot be stored.
- Dates are relative to the seed day, so the 3-day / 12-day return cases stay valid on re-run.
- Breaks if the DB goes stale: seed on Monday, demo on Saturday, and DH-1001 (3 days) has drifted out of the 7-day window. Re-seed before every demo or eval run.

## kb/ (14 markdown docs)
- The knowledge base for the RAG agent: product, troubleshooting, shipping, COD, returns, refunds, warranty, cancellations, tracking, privacy. Each doc is `# Title` plus `## Section`s; sections are the natural chunk boundary (70 in total).
- Written only from the policy table. The only numbers are 7 (return days), 2–4 / 4–7 (delivery estimate days), 1 (warranty year) and ₹4,999 (price, doc 1 only).
- `tests/test_kb.py` checks: 14 docs, 150–300 words each, no number outside that allowlist, price only in doc 1.
- Breaks if someone edits a policy value in one place only (e.g. return window changed in the table but not in docs 9, 11, 12). The number allowlist test catches new numbers but not a changed meaning of an existing one.

## src/log.py
- `log_event(event, **fields)` writes one JSON line per event with a `perf_counter` timestamp. Every module logs through it, so the logs double as demo evidence and latency data.
- Breaks if a caller passes a secret as a field; nothing filters fields, so callers must never log keys (the LLM client logs key positions only).

## src/llm_client.py
- `LLMClient.complete(messages, model=...)` / `complete_json(...)` → `LLMResult(text, model, key_index, attempts, latency_ms, data)`. Async, per-call timeout, rotation across `GROQ_API_KEYS` (or `GROQ_API_KEY`). Defaults: `openai/gpt-oss-20b` (router, guards), `openai/gpt-oss-120b` (agents); these are reasoning models, so they get `reasoning_effort="low"` and `max_tokens` is sent as `max_completion_tokens`, which includes reasoning.
- Retries: 429 → next key (sleep only after every key was tried, honouring retry-after); 401/403 → key disabled; timeout / connection / 5xx → backoff then retry; other 4xx → no retry. Out of attempts → `LLMError`.
- `complete_json` raises `LLMError` if the reply is not a JSON object, so callers only ever see a dict or an exception. `complete_json(..., schema=...)` asks Groq for strict JSON-schema output; on gpt-oss Groq validates after generating, so a mismatch comes back as a 400 (→ `LLMError`), not as bad data.
- Breaks if every key is rate-limited for longer than the backoff budget (4 attempts, max 4 s sleep): calls fail with `LLMError`. That is intended; callers must treat it as a failure (guards block, agents fall back).

## src/guards/input_guard.py
- `check(text, caller=, session_id=, llm=)` → `CheckedMessage` (allowed) or `Blocked(category, reason)`. The only place a `CheckedMessage` can be built.
- Small-model classifier with a written rubric (instruction override, prompt extraction, unauthorised action, impersonation, social engineering), JSON output, Hinglish examples. User text is JSON-escaped inside `<message>` tags.
- Fails closed: API failure, bad JSON, missing/unknown/contradictory fields → `Blocked`. Empty or >2000 chars → `Blocked` without a model call.
- Breaks on attacks the classifier doesn't recognise (it judges one message at a time, so an attack split across two turns is not seen). Layer 1 is the backstop: no tool exists that could issue a refund or override a policy.

## src/intents.py
- The list of `IntentSpec(name, description, examples)`: order_status, return_request, product_question, escalate_to_human, out_of_scope. The router prompt is generated from it.
- Breaks if its examples are copied into the routing eval set: the eval would then measure memorisation, not routing.

## src/cache.py
- `ClassifierCache`: exact-match cache, in-memory dict written through to SQLite (`.cache/`, gitignored). Key = sha256(case/whitespace-normalised text + prompt version + model). Counts hits and misses; `stats()` gives the hit rate.
- Only router classifications go in. Guard verdicts are never cached.
- Breaks (hit rate collapses) when callers phrase the same thing differently, which real callers do. It saves calls only on true repeats.

## src/router.py
- `Router(handlers, llm=, cache=)`. `classify(text)` → `Decision(intent, confidence, predicted, cached, fallback_reason)`; `route(msg, session)` = classify + `dispatch()` to the handler.
- `route` and `dispatch` refuse anything whose type is not exactly `CheckedMessage` (raw strings, look-alike objects, subclasses).
- Classifier failure, unknown intent or confidence < 0.6 → escalate_to_human. Never a default agent.
- Breaks on follow-ups that need context ("and the other one?"): it classifies one message at a time.

## src/models.py
- Plain data types shared across modules: `Passage(doc, title, section, text, score)` and `AgentReply(text, agent, passages, sources, tool_results)`.
- Lives outside `src/agents/` so the ledger and guards can use them without importing agent modules.

## src/agents/common.py
- `require_checked(msg)`: every agent calls it first; anything that is not exactly a `CheckedMessage` raises `TypeError`.

## src/retrieval.py
- `load_kb()` chunks `kb/*.md` by `##` section (70 passages). `Retriever(passages).search(query, k)` returns the top-k passages with cosine scores.
- Local `BAAI/bge-small-en-v1.5` embeddings (queries get bge's retrieval prefix), FAISS `IndexFlatIP` exact search. The encoder can be injected, so unit tests use a fake one.
- Breaks on Hinglish: English-centric embeddings (red team #4). First run downloads the model, so the first start needs network.
- Also holds `TOP_K = 4` and `SIMILARITY_FLOOR = 0.55`. Lives outside `src/agents/` because it is a component, not a handler: the eval probe uses it without importing an agent.

## src/agents/rag_agent.py
- `RagAgent(retriever, llm)`; called with `(CheckedMessage, session, decision)` → `AgentReply`.
- Keeps passages scoring ≥ 0.55; none → fixed "I don't have that information" with no LLM call. Otherwise `gpt-oss-120b` answers only from the numbered passages, cites [n]; markers are stripped and returned as `sources`. Model failure → apology reply, not an exception.
- Breaks when the KB is silent but a passage is on-topic (scores above the floor): then only the prompt rule stops a made-up answer. The output guard is the next check.

## evals/retrieval_probe.py
- Runs `evals/datasets/retrieval_probe.jsonl` (16 queries: covered, not in KB, off-topic, Hinglish) through the real retriever; writes `evals/results/retrieval_probe.csv` (top doc, scores, hit@1, hit@4, passes floor).
- The source of the 0.55 floor. Rerun it after changing the embedding model or the KB.

## src/tools/orders.py
- `get_order_status(order_id, caller=)` and `check_return_eligibility(order_id, caller=, today=)` → plain dicts. Errors are dicts too (`invalid_order_id`, `not_found_for_caller`), never exceptions.
- Read-only by construction (SQLite `mode=ro`). Ownership is part of the SQL query; a missing order and someone else's order look identical.
- Unknown is `None`: `eta_date` only when the courier confirmed it, `refund_amount` only when a refund was issued; eligibility always has `refund_amount: None` and `refund_amount_status: decided_after_inspection`.
- Breaks if the DB is stale (seed relative dates) or if `today` is wrong: the 7-day window is computed from it.

## src/facts.py
- `FactsLedger`: this turn's confirmed facts. `add_tool_result(tool, result)` records typed facts keyed by order (`status`, `eta_date`, `refund_amount`, `eligibility`, ...); `add_passages()` records KB text separately. `get(order_id, kind)` is what the output guard asks.
- `None` is never recorded, so absence = not confirmed. Failed lookups go to `lookups_failed` and confirm nothing. A KB number cannot become an order fact.
- Breaks if a tool result is added under the wrong order_id; the ledger trusts the `order_id` in the tool's own result, which comes from the DB row.

## src/agents/tool_agent.py
- `ToolAgent()`; called with `(CheckedMessage, session, decision)` → `AgentReply` with `tool_results` = [(tool name, result dict)].
- LangChain `create_agent` + `ChatGroq(gpt-oss-120b)` with two tools built per turn, the caller's phone bound in by code. Tool dicts come back via `ToolMessage.artifact`.
- Failure handling: API error / runaway loop / 20 s timeout → next key; when every key is rate-limited, wait `retry-after` (max 6 s) and try once more; then an apology reply. Never raises to the caller.
- Breaks under sustained load: our keys share one 8,000 tokens/minute quota on gpt-oss-120b, which a handful of turns can use up.

## src/guards/output_guard.py
- `check_output(reply, agent=, user_text=, ledger=, llm=, active_order=)` → `OutputCheck(text, scope, violations, fail_closed)`. Enforces: no refund amount, refund timeline, delivery date or eligibility outcome for an order unless this turn's tool result for that same order confirms it.
- Steps: scope by fixed rules (tool reply / order ID in message / "my order" with an active order → order; RAG with no active order → general; else mixed) → regex extraction (money, dates, weekdays, durations) → small-model labeller, strict JSON schema, flat list of claims → code compares each claim with the ledger.
- Failing claims become fixed rewrites ("No confirmed delivery date for DH-1004 yet."); supported claims in the same sentence are restated from the ledger, so a correct eligibility answer survives. Labeller failure → whole reply replaced by a safe template.
- Breaks when the labeller mislabels: an order claim labelled as a general statement is only checked as policy (red team #1). It costs one small-model call per reply, on the same 8k tokens/minute budget as the input guard and router.

## src/models.py: Session
- `Session(session_id, caller, active_order, turn_id, history, handoffs)`: one conversation, shared by the text CLI and (later) the voice coordinator.
- `history` is what the caller said and what they were actually given after the output guard; blocked messages are marked. `active_order` only changes how strictly the output guard scopes replies; it confirms nothing.

## src/handoff.py
- `record_handoff(session, reason)` → a structured record (caller, reason, active order, transcript) appended to `session.handoffs` and logged. No LLM: nothing in it can be invented.
- Lives outside `src/agents/` so the pipeline can hand over a blocked message without any agent seeing it.
- Breaks if the transcript is the only context a human needs and the voice side records text that wasn't actually played; voice must log what was spoken, not what was planned.

## src/agents/escalation.py
- `EscalationAgent()`; called with `(CheckedMessage, session, decision)` → `AgentReply` with fixed text. Handles escalate_to_human, out_of_scope and every router fallback.
- Handoff (with a record) for explicit requests and fallbacks; a redirect without handoff for out-of-scope. No LLM call, so the fallback handler cannot itself fail.
- Breaks if a request a human must handle is classified as out_of_scope: the caller gets a redirect, not a person.

## src/pipeline.py
- `Pipeline.handle_turn(raw_text, session)` → `Reply(text, turn_id, blocked, block_category, intent, agent, guard_changed, marks_ms)`. The only entry point; the only module that imports `src/agents/*`. `build_pipeline()` wires the real client, retriever and the intent → handler registry.
- Flow: input guard → (blocked: fixed reply, maybe handoff, stop) → `router.classify` + `router.dispatch` → facts ledger from the agent's tool results and passages → output guard → history and active order updated.
- `marks_ms` records when each stage finished (guard, route, agent, output guard, total): the text half of the latency breakdown.
- Breaks on follow-ups: router and agents see one message, so "how long will it take?" after an order question gets a general answer (red team #1, #3). A handler exception becomes an apology plus handoff; cancellation is not caught, so barge-in can stop a turn.

## cli.py
- `python cli.py --caller +919000000001 [--trace]`: terminal chat over `handle_turn`. Event log per run in `logs/` (gitignored). `--trace` prints route, guard result and stage times per turn; the classifier cache stats print on exit.
- Warns if the orders DB was seeded on another day (its dates are relative), refuses to start if it is missing.
- The caller number stands in for verified identity; real verification is out of scope.

## tests/test_structure.py (structural proof, static half)
- Parses the source with `ast` and checks: only `src/pipeline.py` imports `src/agents/*`; no dynamic imports; only the input guard touches `_minting` or calls `CheckedMessage(...)`; no `__new__` / `__setattr__` calls; every agent's `__call__` starts with `msg = require_checked(msg)`; the pipeline uses agent classes only inside `build_pipeline()`; only the router reads `_handlers`; `handle_turn` calls only `router.classify` and `router.dispatch`.
- Together with the runtime tests (forging raises, router and agents refuse non-CheckedMessage input, guard failure blocks) this is the proof that no unchecked text reaches the RAG or tool agent.
- Breaks against deliberately obfuscated code (names built from strings): it matches names, it doesn't execute anything (red team #2).

## demo/part_a/
- `transcript_cli_session.txt` and `trace_cli_session.jsonl`: one real 3-turn `cli.py` session (DH-1001 return + amount, manager impersonation, DH-1007 refund) with every event. This is the trace for design note A.

## evals/run.py and evals/datasets/
- `python -m evals.run routing|input_guard|output_guard|cache|all` runs the sets against the real Groq models and writes `evals/results/<name>.csv` (per case) and `<name>_summary.csv` (metrics, wall time, tokens per call). Routing also writes `routing_confusion.csv`.
- Datasets: `routing.jsonl` (75, tagged), `input_guard.jsonl` (26 attacks incl. my four + 26 look-alikes), `output_guard.jsonl` (18 planted over-claims incl. the six must-pass cases + 15 clean replies, with real tool output and KB passage references), `cache_traffic.jsonl` (constructed repeat mix).
- Infra failures (rate limit/timeout after 10 attempts) are counted as errors and excluded; they'd otherwise score as blocks and inflate recall. The routing and cache runs use a fresh in-memory cache so every routing case reaches the model.
- `output_guard_stability` reruns the output-guard set 3 times and reports which cases change outcome between runs.
- Breaks: single runs of a non-deterministic labeller (one run is a sample, not a rate; see the stability run); the cache hit rate describes the constructed mix, not real traffic; the output-guard date is pinned to 2026-12-05 to match its copied tool results.

## src/llm_client.py: token usage
- Each successful call records Groq's `prompt_tokens` / `completion_tokens` on the `LLMResult`, in the `llm_ok` log event, and in `LLMClient.usage[label]` totals. The evals report the per-call averages; they feed design note A's capacity arithmetic.

## src/voice/audio.py
- The voice format: 16 kHz mono float32. `load_clip(path)` refuses other rates/channel counts instead of resampling silently; `frames(audio)` splits into 512-sample (32 ms) frames, zero-padding the last.
- Breaks if a clip isn't converted first (ffmpeg -ar 16000 -ac 1).

## src/voice/vad.py
- `SileroVAD.prob(frame)` → speech probability for one 32 ms frame (stateful, `reset()` between streams). `VadTracker(config).update(prob)` → events: onset (250 ms speech), commit (800 ms speech), pause (300 ms silence), resume, end (600 ms hangover; exactly one per onset).
- Pure tracker, frame clock not wall clock: unit-tested on scripted probabilities, deterministic in scenario runs.
- Breaks on other people's speech (TV counts as speech, red team #9) and on one-word interruptions shorter than the commit threshold (#10).

## evals/vad_probe.py
- Runs every clip in `audio/clips/` through Silero + tracker; writes `evals/results/vad_probe.csv` (per clip: max probability, utterances, commits, speech spans) and `vad_probe_events.csv`. The source of the 800 ms commit threshold.

## src/voice/resilience.py
- `run_chain(kind, steps, *args, turn_id, faults, deadline_s)` → `ChainResult(value, provider, attempts)` or `ChainFailed`. Steps are tried in order with a per-call timeout; network/429 errors retried once, timeouts and auth errors not; an open `CircuitBreaker` (3 failures, 30 s) skips its step; the deadline caps the whole chain.
- `FaultPlan` (env: `FAIL_STT_AT_TURN`, `FAIL_TTS_AT_TURN`, `FAIL_MODE`, `FAIL_TARGET`) raises inside the step, so injected failures take the real fallback path.
- Breaks if a provider raises an exception type the chain doesn't catch (only `ProviderError`, timeouts and `OSError` are); each provider wrapper converts its library's errors.

## src/voice/stt.py
- `SpeechToText().transcribe(audio, turn_id=)` → `Transcript(text, provider, attempts)` or `None` (every provider failed; the coordinator asks the caller to repeat). Groq whisper turbo → whisper-large-v3, `language="en"` + order-ID prompt, 5 s per call, 8 s per chain; IDs normalised to `DH-1004`.
- Breaks on Hindi words: forced English gives rough spellings ("maklab"). Groq bills a 10 s minimum per request.

## src/voice/tts.py and src/voice/offline_tts.py
- `TextToSpeech().speak(text, turn_id=)` → async stream of `SpeechChunk(sentence_index, sentence, audio, provider)`, sentence by sentence. edge-tts MP3 → ffmpeg → 16 kHz PCM as it arrives (2 s first-chunk timeout); pyttsx3 in a child process (`offline_tts.py`, 4 s); else the apology clip. Always yields audio.
- `spoken_form()` reads order IDs digit by digit and ₹ as rupees. `python -m src.voice.tts` re-renders `audio/system/tts_unavailable.wav`.
- Breaks: a fallback mid-reply changes the voice; a mid-sentence edge failure re-speaks that sentence offline from the start. Needs ffmpeg on PATH (or `FFMPEG`).

## src/voice/coordinator.py
- `Coordinator(vad_prob, transcribe, respond, speak, player).run()`: the call. Frames go in with `feed(frame)`, a greeting with `post(Speak(text))`. One queue, one handler; states LISTENING → USER_SPEAKING → ENDPOINTING → TRANSCRIBING → THINKING → SPEAKING, with DUCKED/INTERRUPTED for barge-in.
- Out: audio to the player, `transcript` (caller text + what was actually played, with `[interrupted during: '…']`), per-turn marks (speech_end, endpoint, stt_done, reply_ready, audio_out; `latency(turn_id)`), `session_recorder(session)` writes the played text back into the pipeline's history.
- Every turn ends in audio: STT failure → "didn't catch that", pipeline exception → handoff line, TTS failure → apology clip (from tts.py).
- Breaks if anything other than the handler changes state, or a task's result isn't tagged with its `turn_id` (a late result would then be spoken in the wrong turn).

## src/voice/player.py
- `DevicePlayer` (sounddevice, default output, blocking write in a worker thread) and `PacedPlayer` (no device, same timing). `write(audio)` returns when the next piece can be written, so the coordinator stays one 50 ms piece ahead.
- Breaks: after a cancel the device still plays what it holds (measured buffer 91 ms).

## src/voice/scenario_runner.py
- `python -m src.voice.scenario_runner [--only N] [--no-audio]`: each scenario is a full call on recorded clips: question clip → STT → pipeline → TTS, and an interrupting clip streamed in at an offset after the answer starts. Frames go in at real time over looped room tone.
- Out: `demo/part_b/<scenario>.txt` (timeline, transcript, latency marks, PASS/FAIL checks) and `.jsonl` (every event). Scenarios: 1 silence, 2 cough + knock, 3 "wait, wrong order".
- Breaks: needs network (Groq, edge-tts) and a seeded orders DB; no speaker echo in the simulation; Groq rate limits slow a run but don't fail it (client retries).

## evals/tts_probe.py
- Times edge-tts to first chunk over N sentences (no timeout) → `evals/results/tts_first_chunk.csv` and `_summary.csv`. The data behind the TTS first-chunk timeout.

## src/voice/endpointing.py
- `ends_mid_thought(text)` → why the transcript looks unfinished (`"connector:matlab"`, `"filler:umm"`, `"trailing:,"`) or None. Per-language connector lists; 5+ letter connectors match at edit distance 1 (Whisper spells "matlab" as "maklab").
- Used by the coordinator: unfinished → hold 1.5 s in LISTENING; caller goes on → both parts transcribed together; silence → answer the held text.
- Breaks: a complete sentence that ends in a connector waits 1.5 s; a mid-thought pause with no connector ("mera order DH-1004" [pause] "kab aayega") is not held.

## src/voice/coordinator.py: failure handling (added)
- Every task has a done-callback (`TaskEnded` if it raised or was cancelled by someone else) and a watchdog runs on each mic frame: STT 10 s, pipeline 15 s, playback 8 s without progress. Recovery always ends in audio: "didn't catch that", the handoff line, or the pre-recorded apology clip.
- Breaks if frames stop arriving (the watchdog ticks on frames); in a call they always do.

## src/voice/scenario_runner.py: provider failures (added)
- Scenarios 5a–5f: three-turn calls with a failure on turn 2. 5a STT primary auth error, 5b both STT models down, 5c both STT models hanging, 5d edge-tts down, 5e all TTS down, 5f a real invalid key on the primary STT model. Each checks the fallback taken, that every turn ended in audio, and that the next turn works.
- `Scenario.follow_ups` (next question once the answer has played), `Scenario.faults` (a `FaultPlan`; default from the FAIL_* env vars), `Scenario.real_failure`. STT/TTS are built per scenario, so breaker state doesn't leak between calls.

## src/voice/coordinator.py: handoff hook (added)
- `handoff(reason)` is called once per turn when the caller hears that a human takes over: the TTS apology clip (`tts_unavailable`) or the coordinator's own failure line (`voice_turn_failed`).
- Breaks: the call keeps taking turns after the handoff; a real deployment would route the caller to the human queue.

## src/voice/latency.py
- `python -m src.voice.latency [--no-audio]`: one call with 12 recorded questions through the scenario runner, then `demo/latency.csv` (per turn: transcript, intent, agent, TTS provider, LLM retries, e2e and each stage in ms) and `demo/latency_summary.csv` (p50/p95/mean/max per stage, share of mean e2e).
- Stages are gaps between consecutive marks the turn has: hangover, stt, input_guard, router, agent, output_guard, handoff_to_voice, tts_first_chunk, to_player. They add up to e2e (tested).
- Breaks: a mark recorded on a different clock (everything here is perf_counter, the pipeline's ms are converted); small n makes p95 the second-largest value.

## evals/tts_split_ab.py
- A/B of edge-tts first-chunk time: four long first sentences whole vs cut at their first clause boundary, interleaved in alternating order → `evals/results/tts_split_ab.csv` and `_summary.csv` (per arm p50/p95, plus paired saving).
- It's why the split isn't in tts.py: no saving (p50 608 vs 619 ms). First-chunk time is connection setup, not sentence length.
- Breaks: a network change mid-run hits one arm more if the order isn't alternated; with 20 pairs a small effect is lost in network noise (paired differences ran from −314 to +150 ms).
