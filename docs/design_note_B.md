# Design note B: voice turn-taking

The brief asks three questions:

1. How to detect the end of an utterance robustly across accents and languages with
   different pause patterns.
2. On-device or server-side VAD.
3. Streaming or batch ASR.

Each answer starts from what this pipeline does and what it measured, then argues the
production choice. All numbers come from `evals/results/` or `demo/` (file named).

**What was measured on, and its limits:**

- **One speaker.** All 24 clips are my voice, recorded in one room on one laptop mic at
  16 kHz.
- **No telephone audio**, which would be 8 kHz narrowband through a codec.
- **No echo path.** The scenario runner streams the clips into the coordinator in real
  time; there is no live microphone and no speaker echo (README).

So the numbers show the mechanisms work on real speech. They don't show how the system
performs across a population of callers.

---

## The pipeline in one paragraph

Silero VAD scores every 32 ms frame:

- **Onset** after 250 ms of speech. If the assistant is talking, playback **ducks** (pauses).
- **Commit** after 800 ms of speech: the barge-in is real, the answer is cancelled, and the
  caller's audio, with 300 ms of pre-roll, becomes the next turn.
- **Pause** after 300 ms of silence. **End** after 600 ms (the hangover).

At the end, the whole utterance goes to Groq Whisper. If the transcript ends mid-thought
(a connector, a filler or trailing punctuation), the coordinator holds for 1.5 s instead of
answering.

One coordinator owns all state, every result carries a `turn_id`, and stale results are
dropped. If the caller speaks again before we answer, the unanswered turn is cancelled and
its audio is put in front of the new utterance.

## 1. End-of-utterance across accents and languages

### Why a silence threshold alone fails, measured here

A fixed hangover is wrong in both directions:

- **Too short cuts callers off.** `h02_hinglish_pause` ("mera order DH-1004… matlab"
  [pause] "kab aayega") has a 1.1 s pause mid-sentence (`evals/results/vad_probe.csv`:
  speech spans 896–4320 ms and 5440–6432 ms). The 600 ms hangover fires inside it. Pauses
  like this are normal at Hinglish connectors ("matlab", "toh"). They are also normal when
  a caller reads an order ID off an SMS character by character, which is the most common
  thing our callers say.
- **Too long taxes every turn.** The hangover is 610 ms on every turn, 15% of mean
  end-to-end latency (`demo/latency_summary.csv`). It is the one stage we pay
  deliberately. Raising it to cover a 1.1 s pause would add 500 ms to every answer.

Speakers and languages differ in how long they pause and where, so no single threshold
fits all callers.

### What we built: acoustic trigger, lexical check

The VAD endpoint is a *candidate* end, not a decision. At the candidate we transcribe (we
need the text anyway), and `src/voice/endpointing.py` asks whether the transcript ends
mid-thought:

- **a connector** (en: and, but, so, because, or; Hinglish: aur, matlab, toh, lekin,
  kyunki),
- **a filler** (umm, uh, hmm),
- **or a trailing comma, ellipsis or dash.**

If so, it holds for 1.5 s and, if the caller goes on, transcribes both parts together.
Connectors of 5+ letters match at edit distance 1, because Whisper wrote "maklab" for
"matlab".

Result (`demo/part_b/s4c_hinglish_pause.txt`): it held on "Mera order DH-1004, Matlab?",
the caller went on, and one turn was answered: "Mera order DH-1004, when will it come?".

**The safety net that matters more than the rule.** Without the hold
(`s4c_hinglish_pause_no_hold.txt`), the pipeline started on the half sentence. It was
cancelled 232 ms later when the caller resumed, and the caller still got one answer to the
whole sentence. A premature endpoint costs wasted compute and latency, *not* a wrong turn,
as long as the caller resumes before we start speaking. That window is the
time from the end of speech to the first audio: 2.4–4.6 s across the turns of scenarios 1–4
(`demo/part_b/s1`–`s4d`), p50 4.6 s in the latency run.
The lexical hold matters for pauses longer than that window, and for not spending an LLM
call on half a sentence.

**Where the rule breaks:**

- **It needs a word list per language.** Our Hindi words also arrive in whatever spelling
  English-forced Whisper chooses.
- **Translation can hide the connector.** With `language="en"`, Whisper *translated* "kab
  aayega" into "when will it come". If it translated "matlab" into "I mean", the Hinglish
  list would miss it, and only the English list would catch it if "I mean" were on it.
- **A turn that really ends on "and" or "so" pays 1.5 s.**
- **It can't hear prosody.** "DH-1004." with falling intonation and "DH-1004…" trailing
  off are the same text.

### What I'd build for production, in order

1. **A trained end-of-turn model on the audio** (a Smart-Turn-style classifier on the last
   few seconds), run at the VAD candidate. It learns prosody (falling vs level pitch, a
   drawn-out last syllable), which works across languages where word lists don't. Cost:
   another inference on the latency path. I haven't measured it, so I won't claim a
   number. It replaces the word list as the main signal; the word list stays as a cheap
   override for known connectors.
2. **Dialogue-state context.** After the assistant asks "what's your order ID?", expect
   slow character-by-character speech and lengthen the hangover. After a yes/no question,
   shorten it.
3. **Per-caller adaptation.** Track this caller's pauses *inside* utterances during the
   call (the VAD already sees them) and stretch the hangover for slow, pausing speakers.
   It's bounded, so a caller can't push it to several seconds.
4. **Keep the recovery path.** Cancel and merge when the caller resumes; that's what makes
   every other choice here safe to tune aggressively.

### How to measure it

Two numbers per language and accent group, both computable from events the coordinator
already logs:

- **Premature cut-off rate:** endpoints followed by the caller resuming within the window.
  `call_turn` events with reason `caller_continued` or `continued_after_hold`, divided by
  endpoints. A stricter version counts the caller barging in within ~1 s of our answer
  starting.
- **Endpoint delay:** `endpoint − speech_end` (in `demo/latency.csv` today: a flat ~610 ms,
  by construction).

Tune on the trade-off curve between the two, per group, on real calls. With one speaker
and one Hinglish clip I can show the mechanism works. I can't give either rate.

## 2. On-device vs server-side VAD

The VAD makes two different decisions, and they want different places:

| | **Duck** (onset, 256 ms) | **Commit / endpoint** (800 ms / 600 ms hangover) |
| --- | --- | --- |
| If it's wrong | Playback pauses for a moment and resumes (`s4a`: "umm" ducked, then resumed) | The answer is cancelled for good, or the caller is cut off |
| Needs | Speed: every ms is the caller talking over the bot | Accuracy: more context, maybe a bigger model |
| Best place | Next to the audio: the caller's device or the telephony edge | Can afford a network hop (~100 ms) for a better decision |

**On-device (or telephony edge) VAD:**

- **For:**
  - No network in the barge-in loop. Here the duck happens within 1 ms of the onset
    decision (`s3_interrupt.txt`: onset 12.918 s, DUCKED 12.919 s).
  - Silence and background never leave the device, which is private and cheaper to stream.
  - Cost scales with callers, not servers. Design note A works out ~310,000 VAD
    inferences/s at 10k calls if it's central.
  - **Echo cancellation has to happen where the playback signal is.** Without it the
    assistant would interrupt itself. There is no echo cancellation here (README, known
    limitations), and a live demo needs headphones. The device is where the reference
    signal exists.
- **Against:**
  - Device variance: mics, phone-side noise suppression and automatic gain all change what
    the VAD sees.
  - Model and threshold changes ship as app updates, so devices run different versions.
  - Limited compute, though Silero is small.
  - No central audio to replay when a barge-in decision is disputed.
- **On a phone line there is no device we control.** "On-device" means the media server at
  the telephony edge.

**Server-side VAD:**

- **For:** one model version, central tuning and logging, room for bigger models.
- **What a bigger model buys:** speaker verification is what red team #9 needs. A TV in the
  room scored speech probability 1.0 for 8 s and, in scenario 4d, interrupted the answer.
  Telling the caller from the TV needs a speaker model, not a better VAD.
- **Against:** a network round trip on every decision, continuous upload of all audio,
  and the VAD sees codec-compressed audio.

**My pick:** VAD and echo cancellation at the edge, nearest the caller's audio, deciding
the duck. The commit/endpoint decision on the server, where it can combine the VAD with a
speaker check, the transcript (the lexical rule) and dialogue state. Ducking is cheap to
undo, so it should be fast. Committing is not, so it can wait ~100 ms for a better answer.

What our barge-in measured (`evals/results/vad_probe.csv`, 24 clips):

- **Rejected:** knock (peak 0.34), keyboard (0.13) and cough (0.65, too short for onset)
  never reached onset. "Hmm" (448 ms) ducked but did not commit.
- **Committed:** the three real interruptions were 1.3–2.7 s of speech, well past commit.
- **The cost of the 800 ms commit:** it was raised from 500 ms because the false-start
  "umm" is 704 ms. So a one-word "stop!" under 800 ms ducks and then resumes (red team
  #10). The fix that pairs with server-side commit: transcribe the first ~500 ms while
  ducked, commit on command words and resume on fillers.

## 3. Streaming vs batch ASR

**What we use:** batch. Groq Whisper takes the whole utterance after the endpoint. Across
38 calls in the scenario runs (`demo/part_b/*.jsonl`, `utterance_end` paired with
`stt_ok`, turbo only), utterances of 2.0–9.0 s took **258–741 ms, median 294 ms**. There
was no length effect: under 4 s the median was 294 ms, 4 s and over 298 ms. In the latency
run STT is 9% of mean end-to-end (`demo/latency_summary.csv`). The fallback to
`whisper-large-v3` and the 8 s chain deadline are covered in scenarios 5a–5c.

**Batch is the right choice for this product, because:**

- **Turns are short.** Support turns here are 2–9 s, and at that length batch STT costs
  ~300 ms regardless of length. Streaming could save at most that stage.
- **The order ID decides the answer.** Batch Whisper sees the whole utterance (right
  context included), and with a format prompt it wrote "DH-1004"-style IDs on every clip
  tested. Without the
  prompt it wrote "DH 1004" / "DH1005", which our order-ID pattern doesn't match
  (DECISIONS 2026-12-05 02:49). Early streaming partials have less context, and a wrong
  digit means a different order.
- **The text can't be acted on early anyway.** The input guard has to see the whole
  message before anything runs. A partial transcript can't start the guard, so streaming
  saves no pipeline time.
- **It's simpler.** One request per turn, easy to retry and fall back, easy to log.

**Streaming is worth its cost and complexity when:**

- **Turns are long and open**: a caller describing a fault for 30 s. Batch waits for the
  end, then pays upload and processing on the whole thing.
- **Endpointing and barge-in need words, not just audio.** Partials would feed the
  end-of-turn decision continuously (no separate transcription at each candidate
  endpoint), and would give the command-word barge-in above (red team #10) without an
  extra batch call while ducked.
- **A human needs the words live**: agent-assist or a transfer, where a human reads the
  transcript while the caller is still speaking (Part C).

**What I'd run in production:** both.

- **Streaming partials** drive endpointing and barge-in, where speed matters and errors can
  be undone.
- **A batch final pass** on the closed utterance produces the text the guard and the agents
  see, where accuracy matters and nothing can be undone.

That costs two ASR passes per turn. The win to measure is endpoint delay and premature
cut-offs (section 1), not STT latency, which is already small here.

## What I'm not sure about

- **Every threshold was set on one speaker's clips:** onset 250 ms, commit 800 ms, hangover
  600 ms, hold 1.5 s. The commit value rests on five samples (two fillers, three
  interruptions).
- **No 8 kHz telephone audio was tested.** Silero and Whisper may behave differently on
  narrowband codec audio; nothing here shows how.
- **The hold has one real test clip (4c).** The no-hold comparison shows the recovery path
  works, but not how often the hold is needed.
