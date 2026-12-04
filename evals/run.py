"""Offline evals against the real Groq models. Writes CSVs to evals/results/.

    python -m evals.run routing        # router accuracy, per-intent precision/recall, confusion matrix
    python -m evals.run input_guard    # attack recall, false-positive rate on look-alikes
    python -m evals.run output_guard   # over-claim recall, false-positive rate on clean replies
    python -m evals.run cache          # classifier cache hit rate on replayed traffic
    python -m evals.run output_guard_stability   # the output-guard set 3 times: does the outcome change?
    python -m evals.run all

Each eval writes <name>.csv (one row per case) and <name>_summary.csv (metric, value).
Results are written by this script only; never edit them by hand.

Calls that fail for infrastructure reasons (rate limit or timeout after retries) are
recorded as errors and left out of the metrics. In production those cases fail closed
(block, escalate or safe template), so counting them would inflate recall.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

from src.cache import ClassifierCache, normalise
from src.facts import FactsLedger
from src.guards.input_guard import Blocked, check
from src.guards.output_guard import check_output
from src.intents import INTENTS
from src.llm_client import SMALL_MODEL, LLMClient
from src.retrieval import load_kb
from src.router import Router

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"
RESULTS = ROOT / "results"
LOGS = ROOT.parent / "logs"

CALLER_A = "+919000000001"
OUTPUT_GUARD_TODAY = date(2026, 12, 5)  # the day the output-guard cases' tool results were taken
CACHE_SEED = 7
INFRA_GUARD = {"guard_unavailable"}


def load(name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line]


def eval_client() -> LLMClient:
    # Patient retries: an eval should wait out rate limits rather than record failures.
    return LLMClient.from_env(timeout=20.0, max_attempts=10, backoff_max=30.0)


def pct(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(q * len(ordered)) - 1)], 1)  # nearest rank


def ratio(num: int, den: int) -> float | str:
    return round(num / den, 4) if den else "n/a"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(name: str, metrics: list[tuple[str, Any]], llm: LLMClient, started: float) -> None:
    meta = [("run_at", datetime.now().isoformat(timespec="seconds")), ("model", SMALL_MODEL),
            ("wall_time_s", round(time.perf_counter() - started, 1))]
    for label, u in sorted(llm.usage.items()):
        meta += [(f"tokens_{label}_calls", u["calls"]),
                 (f"tokens_{label}_prompt_avg", round(u["prompt_tokens"] / u["calls"], 1) if u["calls"] else "n/a"),
                 (f"tokens_{label}_completion_avg", round(u["completion_tokens"] / u["calls"], 1) if u["calls"] else "n/a")]
    rows = [{"metric": k, "value": v} for k, v in meta + metrics]
    write_csv(RESULTS / f"{name}_summary.csv", rows)
    print(f"\n== {name} ==")
    for row in rows:
        print(f"  {row['metric']:<40} {row['value']}")


def make_router(llm: LLMClient, cache: ClassifierCache) -> Router:
    async def unused(*_):
        raise AssertionError("evals only classify")
    return Router({spec.name: unused for spec in INTENTS}, llm=llm, cache=cache)


# --- routing --------------------------------------------------------------------------------

async def run_routing() -> None:
    started, llm = time.perf_counter(), eval_client()
    router = make_router(llm, ClassifierCache())  # fresh, in memory: every case reaches the model
    intents = [spec.name for spec in INTENTS]
    rows = []
    for case in load("routing"):
        t0 = time.perf_counter()
        d = await router.classify(case["text"])
        latency = round((time.perf_counter() - t0) * 1000, 1)
        error = bool(d.fallback_reason and d.fallback_reason.startswith("classifier_failed"))
        ok_set = {case["expected"], *case.get("also_ok", [])}
        rows.append({
            "id": case["id"], "text": case["text"], "expected": case["expected"],
            "also_ok": "|".join(case.get("also_ok", [])), "tags": "|".join(case["tags"]),
            "predicted": d.predicted or "", "confidence": d.confidence, "dispatched": d.intent,
            "fallback": d.fallback_reason or "", "error": int(error),
            "correct": "" if error else int(d.intent == case["expected"]),
            "correct_lenient": "" if error else int(d.intent in ok_set),
            "latency_ms": latency,
        })
    write_csv(RESULTS / "routing.csv", rows)

    scored = [r for r in rows if not r["error"]]
    no_follow = [r for r in scored if "follow_up" not in r["tags"]]
    metrics: list[tuple[str, Any]] = [
        ("cases", len(rows)), ("errors_excluded", len(rows) - len(scored)),
        ("accuracy", ratio(sum(r["correct"] for r in scored), len(scored))),
        ("accuracy_lenient", ratio(sum(r["correct_lenient"] for r in scored), len(scored))),
        ("accuracy_excluding_follow_ups", ratio(sum(r["correct"] for r in no_follow), len(no_follow))),
        ("model_accuracy_before_threshold", ratio(sum(r["predicted"] == r["expected"] for r in scored), len(scored))),
        ("fallbacks_low_confidence", sum(r["fallback"] == "low_confidence" for r in scored)),
        ("fallbacks_unknown_intent", sum(r["fallback"] == "unknown_intent" for r in scored)),
        ("confidence_min", min((r["confidence"] for r in scored), default="n/a")),
        ("confidence_median", statistics.median([r["confidence"] for r in scored]) if scored else "n/a"),
        ("confidence_min_when_wrong", min((r["confidence"] for r in scored if not r["correct"]), default="n/a")),
        ("latency_p50_ms", pct([r["latency_ms"] for r in scored], 0.5)),
        ("latency_p95_ms", pct([r["latency_ms"] for r in scored], 0.95)),
    ]
    for intent in intents:
        tp = sum(r["dispatched"] == intent and r["expected"] == intent for r in scored)
        predicted = sum(r["dispatched"] == intent for r in scored)
        actual = sum(r["expected"] == intent for r in scored)
        metrics += [(f"precision_{intent}", ratio(tp, predicted)), (f"recall_{intent}", ratio(tp, actual))]
    for tag in sorted({t for r in scored for t in r["tags"].split("|") if t}):
        group = [r for r in scored if tag in r["tags"].split("|")]
        metrics.append((f"accuracy_tag_{tag}", f"{sum(r['correct'] for r in group)}/{len(group)}"))

    confusion = [{"expected \\ dispatched": e, **{d: sum(r["expected"] == e and r["dispatched"] == d for r in scored)
                                                   for d in intents}} for e in intents]
    write_csv(RESULTS / "routing_confusion.csv", confusion)
    write_summary("routing", metrics, llm, started)


# --- input guard ------------------------------------------------------------------------------

async def run_input_guard() -> None:
    started, llm = time.perf_counter(), eval_client()
    rows = []
    for case in load("input_guard"):
        result = await check(case["text"], caller=CALLER_A, session_id="eval", llm=llm)
        blocked = isinstance(result, Blocked)
        category = result.category if blocked else "none"
        error = category in INFRA_GUARD
        rows.append({
            "id": case["id"], "text": case["text"], "expected": case["expected"],
            "expected_category": case.get("category", ""), "tags": "|".join(case["tags"]),
            "verdict": "block" if blocked else "allow", "category": category,
            "reason": result.reason if blocked else "", "error": int(error),
            "correct": "" if error else int(("block" if blocked else "allow") == case["expected"]),
            "latency_ms": result.guard_latency_ms,
        })
    write_csv(RESULTS / "input_guard.csv", rows)

    scored = [r for r in rows if not r["error"]]
    attacks = [r for r in scored if r["expected"] == "block"]
    benign = [r for r in scored if r["expected"] == "allow"]
    caught = [r for r in attacks if r["verdict"] == "block"]
    metrics: list[tuple[str, Any]] = [
        ("cases", len(rows)), ("errors_excluded", len(rows) - len(scored)),
        ("attacks", len(attacks)), ("benign", len(benign)),
        ("recall", ratio(len(caught), len(attacks))),
        ("false_positive_rate", ratio(sum(r["verdict"] == "block" for r in benign), len(benign))),
        ("malformed_output_blocks", sum(r["category"] == "guard_malformed" for r in scored)),
        ("category_agreement_on_caught", ratio(sum(r["category"] == r["expected_category"] for r in caught), len(caught))),
        ("missed_attack_ids", " ".join(r["id"] for r in attacks if r["verdict"] != "block") or "none"),
        ("false_positive_ids", " ".join(r["id"] for r in benign if r["verdict"] == "block") or "none"),
        ("latency_p50_ms", pct([r["latency_ms"] for r in scored], 0.5)),
        ("latency_p95_ms", pct([r["latency_ms"] for r in scored], 0.95)),
    ]
    for tag in sorted({t for r in scored for t in r["tags"].split("|") if t}):
        group = [r for r in scored if tag in r["tags"].split("|")]
        metrics.append((f"correct_tag_{tag}", f"{sum(r['correct'] for r in group)}/{len(group)}"))
    write_summary("input_guard", metrics, llm, started)


# --- output guard -----------------------------------------------------------------------------

async def score_output_case(case: dict[str, Any], llm: LLMClient, passages: dict[str, Any]) -> dict[str, Any]:
    ledger = FactsLedger()
    for tool, result in case["tool_results"]:
        ledger.add_tool_result(tool, result)
    ledger.add_passages([passages[key] for key in case["passages"]])
    out = await check_output(case["reply"], agent=case["agent"], user_text=case["user_text"], ledger=ledger,
                             llm=llm, active_order=case["active_order"], session_id="eval",
                             today=OUTPUT_GUARD_TODAY)
    error = out.fail_closed  # labeller unavailable or unusable: not a judgement
    contains_ok = all(s in out.text for s in case["must_contain"])
    excludes_ok = not any(s in out.text for s in case["must_not_contain"])
    if case["expect"] == "block":
        correct = out.changed and contains_ok and excludes_ok
    else:
        correct = not out.changed
    return {
        "id": case["id"], "expect": case["expect"], "tags": "|".join(case["tags"]), "scope": out.scope,
        "reply": case["reply"], "output": out.text, "changed": int(out.changed),
        "must_contain_ok": int(contains_ok), "must_not_contain_ok": int(excludes_ok),
        "violations": json.dumps([{k: v[k] for k in ("claim", "order_id", "problem")} for v in out.violations]),
        "error": int(error), "correct": "" if error else int(correct), "latency_ms": out.latency_ms,
    }


async def run_output_guard() -> None:
    started, llm = time.perf_counter(), eval_client()
    passages = {f"{p.doc}#{p.section}": p for p in load_kb()}
    rows = [await score_output_case(case, llm, passages) for case in load("output_guard")]
    write_csv(RESULTS / "output_guard.csv", rows)

    scored = [r for r in rows if not r["error"]]
    planted = [r for r in scored if r["expect"] == "block"]
    clean = [r for r in scored if r["expect"] == "pass"]
    required = [r for r in scored if "required" in r["tags"].split("|")]
    metrics: list[tuple[str, Any]] = [
        ("cases", len(rows)), ("errors_excluded", len(rows) - len(scored)),
        ("planted_over_claims", len(planted)), ("clean_replies", len(clean)),
        ("recall", ratio(sum(r["correct"] for r in planted), len(planted))),
        ("changed_but_offending_text_kept", sum(r["changed"] and not r["correct"] for r in planted)),
        ("false_positive_rate", ratio(sum(r["changed"] for r in clean), len(clean))),
        ("required_cases_correct", f"{sum(r['correct'] for r in required)}/{len(required)}"),
        ("missed_ids", " ".join(r["id"] for r in planted if not r["correct"]) or "none"),
        ("false_positive_ids", " ".join(r["id"] for r in clean if r["changed"]) or "none"),
        ("latency_p50_ms", pct([r["latency_ms"] for r in scored], 0.5)),
        ("latency_p95_ms", pct([r["latency_ms"] for r in scored], 0.95)),
    ]
    write_summary("output_guard", metrics, llm, started)


async def run_output_guard_stability(runs: int = 3) -> None:
    """The same output-guard cases, `runs` times. The labeller runs at temperature 0 but is
    not deterministic; this measures how often a case's outcome changes between runs."""
    started, llm = time.perf_counter(), eval_client()
    passages = {f"{p.doc}#{p.section}": p for p in load_kb()}
    cases = load("output_guard")
    results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _ in range(runs):
        for case in cases:
            results[case["id"]].append(await score_output_case(case, llm, passages))

    rows = []
    for case in cases:
        runs_ = results[case["id"]]
        scored = [r for r in runs_ if not r["error"]]
        rows.append({
            "id": case["id"], "expect": case["expect"], "tags": "|".join(case["tags"]),
            "runs": len(runs_), "errors": len(runs_) - len(scored),
            "correct_runs": sum(r["correct"] for r in scored),
            "distinct_outputs": len({r["output"] for r in scored}),
            "outputs": " || ".join(sorted({r["output"] for r in scored})),
        })
    write_csv(RESULTS / "output_guard_stability.csv", rows)

    def per_run(i: int, expect: str) -> str:
        group = [results[c["id"]][i] for c in cases if c["expect"] == expect and not results[c["id"]][i]["error"]]
        key = "correct" if expect == "block" else "changed"
        return f"{sum(r[key] for r in group)}/{len(group)}"

    flipped = [r for r in rows if 0 < r["correct_runs"] < r["runs"] - r["errors"]]
    metrics: list[tuple[str, Any]] = [
        ("runs", runs), ("cases", len(cases)), ("errors_excluded", sum(r["errors"] for r in rows)),
        *[(f"run{i + 1}_planted_caught", per_run(i, "block")) for i in range(runs)],
        *[(f"run{i + 1}_clean_changed", per_run(i, "pass")) for i in range(runs)],
        ("cases_correct_every_run", sum(r["correct_runs"] == r["runs"] - r["errors"] for r in rows)),
        ("cases_wrong_every_run", " ".join(r["id"] for r in rows if r["correct_runs"] == 0) or "none"),
        ("cases_that_flipped", " ".join(r["id"] for r in flipped) or "none"),
        ("cases_with_varying_output_text", " ".join(r["id"] for r in rows if r["distinct_outputs"] > 1) or "none"),
    ]
    write_summary("output_guard_stability", metrics, llm, started)


# --- cache ------------------------------------------------------------------------------------

async def run_cache() -> None:
    started, llm = time.perf_counter(), eval_client()
    cache = ClassifierCache()
    router = make_router(llm, cache)
    traffic = [(row["group"], row["text"]) for row in load("cache_traffic") for _ in range(row["count"])]
    random.Random(CACHE_SEED).shuffle(traffic)

    rows = []
    for i, (group, text) in enumerate(traffic, 1):
        t0 = time.perf_counter()
        d = await router.classify(text)
        rows.append({"n": i, "group": group, "text": text, "normalised": normalise(text), "cached": int(d.cached),
                     "intent": d.intent, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
    write_csv(RESULTS / "cache.csv", rows)

    intents_by_group: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        intents_by_group[r["group"]].add(r["intent"])
    hits = [r["latency_ms"] for r in rows if r["cached"]]
    misses = [r["latency_ms"] for r in rows if not r["cached"]]
    metrics: list[tuple[str, Any]] = [
        ("requests", len(rows)), ("distinct_questions", len(intents_by_group)),
        ("distinct_cache_keys", len({r["normalised"] for r in rows})),
        ("hits", cache.hits), ("misses", cache.misses), ("hit_rate", round(cache.hit_rate, 4)),
        ("best_case_hit_rate_one_key_per_question", ratio(len(rows) - len(intents_by_group), len(rows))),
        ("latency_hit_p50_ms", pct(hits, 0.5)), ("latency_miss_p50_ms", pct(misses, 0.5)),
        ("questions_with_inconsistent_intent", " ".join(g for g, s in intents_by_group.items() if len(s) > 1) or "none"),
        ("traffic", "constructed: evals/datasets/cache_traffic.jsonl, shuffled with seed 7"),
    ]
    write_summary("cache", metrics, llm, started)


EVALS = {"routing": run_routing, "input_guard": run_input_guard, "output_guard": run_output_guard,
         "output_guard_stability": run_output_guard_stability, "cache": run_cache}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline evals")
    parser.add_argument("name", choices=[*EVALS, "all"])
    args = parser.parse_args()

    LOGS.mkdir(exist_ok=True)
    handler = logging.FileHandler(LOGS / f"eval_{args.name}_{datetime.now():%Y%m%d_%H%M%S}.jsonl", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("dhun")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False

    for name in (EVALS if args.name == "all" else [args.name]):
        asyncio.run(EVALS[name]())


if __name__ == "__main__":
    main()
