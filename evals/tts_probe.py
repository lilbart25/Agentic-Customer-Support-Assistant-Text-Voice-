"""Time to first audio chunk for edge-tts, to set its timeout from data.

    python -m evals.tts_probe [--n 20]

Each sample is one sentence, a fresh edge-tts connection (as in a call), no timeout.
Writes evals/results/tts_first_chunk.csv (per sample) and tts_first_chunk_summary.csv.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import math
import time
from pathlib import Path

from src.voice.tts import EdgeTTS, spoken_form

RESULTS = Path(__file__).resolve().parent / "results"
SENTENCES = [
    "Your order DH-1004 is currently in transit.",
    "The courier has not confirmed a delivery date yet.",
    "Your order DH-1001 is eligible for return.",
    "The refund amount is confirmed after inspection at our warehouse.",
    "To pair your Dhun Buds Pro, open the case and hold the button for three seconds.",
]


def pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


async def sample(text: str) -> tuple[float | None, float | None, str]:
    started = time.perf_counter()
    try:
        stream = await asyncio.wait_for(EdgeTTS()(spoken_form(text)), 30)
        first = (time.perf_counter() - started) * 1000
        async for _ in stream.rest:
            pass
        return first, (time.perf_counter() - started) * 1000, ""
    except Exception as exc:  # recorded, not raised: a failure is a data point
        return None, None, f"{type(exc).__name__}: {exc}"[:120]


async def main(n: int) -> None:
    rows = []
    for i in range(n):
        text = SENTENCES[i % len(SENTENCES)]
        first, total, error = await sample(text)
        rows.append({"i": i, "sentence": text, "first_chunk_ms": None if first is None else round(first, 1),
                     "total_ms": None if total is None else round(total, 1), "error": error})
        print(rows[-1])
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "tts_first_chunk.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    ok = [r["first_chunk_ms"] for r in rows if r["first_chunk_ms"] is not None]
    summary = {"samples": n, "errors": n - len(ok)}
    if ok:
        summary.update({"p50_ms": pct(ok, 50), "p90_ms": pct(ok, 90), "p95_ms": pct(ok, 95), "max_ms": max(ok),
                        "over_2000_ms": sum(v > 2000 for v in ok), "over_3000_ms": sum(v > 3000 for v in ok)})
    with (RESULTS / "tts_first_chunk_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    asyncio.run(main(parser.parse_args().n))
