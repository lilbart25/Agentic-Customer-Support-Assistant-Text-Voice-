"""Does splitting a long first sentence cut edge-tts time to first audio?

    python -m evals.tts_split_ab [--rounds 5]

Tests the idea of cutting a long first sentence at its first clause boundary (comma,
semicolon, "and") so the first TTS request is short. The pairs are the long first
sentences of four replies from the latency call and their cut-down first part. Each
round sends, for every pair, the whole sentence and the first part back to back, in
alternating order, so network drift during the run hits both arms equally. Fresh
connection per request, as in a call; no timeout.

Result: no saving (DECISIONS.md), so the split was not kept in tts.py.

Writes evals/results/tts_split_ab.csv (per request) and tts_split_ab_summary.csv.
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from evals.tts_probe import pct, sample
from src.voice.latency import write_csv

RESULTS = Path(__file__).resolve().parent / "results"
PAIRS = [  # (whole first sentence, first part up to the clause boundary)
    ("Your order DH-1005 is dispatched and is expected to be delivered on 2026-12-07.",
     "Your order DH-1005 is dispatched"),
    ("Your order DH-1001 is eligible for return; you can send back the buds, charging case and ear‑tips.",
     "Your order DH-1001 is eligible for return;"),
    ("Your order DH-1009 is currently processing and has not been dispatched yet.",
     "Your order DH-1009 is currently processing"),
    ("DH-1001 ke liye aap 7‑din ke return window ke andar hain, isliye aap sabhi items "
     "(buds, charging case, ear tips) return kar sakte hain.",
     "DH-1001 ke liye aap 7‑din ke return window ke andar hain,"),
]


async def main(rounds: int) -> None:
    rows = []
    for r in range(rounds):
        for i, (whole, first_unit) in enumerate(PAIRS):
            arms = [("whole", whole), ("first_unit", first_unit)]
            if (r + i) % 2:
                arms.reverse()
            for arm, text in arms:
                first, total, error = await sample(text)
                rows.append({"round": r, "sentence": i, "arm": arm, "text": text, "chars": len(text),
                             "first_chunk_ms": None if first is None else round(first, 1),
                             "total_ms": None if total is None else round(total, 1), "error": error})
                print(r, i, arm, rows[-1]["first_chunk_ms"], error)
    write_csv(RESULTS / "tts_split_ab.csv", rows)

    summary = []
    for arm in ("whole", "first_unit"):
        ok = [x["first_chunk_ms"] for x in rows if x["arm"] == arm and x["first_chunk_ms"] is not None]
        summary.append({"arm": arm, "samples": sum(x["arm"] == arm for x in rows),
                        "errors": sum(x["arm"] == arm and x["error"] != "" for x in rows),
                        "p50_ms": pct(ok, 50) if ok else None, "p95_ms": pct(ok, 95) if ok else None,
                        "mean_ms": round(sum(ok) / len(ok), 1) if ok else None, "max_ms": max(ok) if ok else None})
    pairs = {}
    for x in rows:
        pairs.setdefault((x["round"], x["sentence"]), {})[x["arm"]] = x["first_chunk_ms"]
    diffs = [round(p["whole"] - p["first_unit"], 1) for p in pairs.values()
             if p.get("whole") is not None and p.get("first_unit") is not None]
    if diffs:
        summary.append({"arm": "paired_saving", "samples": len(diffs), "errors": len(pairs) - len(diffs),
                        "p50_ms": pct(diffs, 50), "p95_ms": pct(diffs, 95),
                        "mean_ms": round(sum(diffs) / len(diffs), 1), "max_ms": max(diffs)})
    write_csv(RESULTS / "tts_split_ab_summary.csv", summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    asyncio.run(main(parser.parse_args().rounds))
