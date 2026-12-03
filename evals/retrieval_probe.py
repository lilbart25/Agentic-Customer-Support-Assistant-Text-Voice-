"""Retrieval probe: where do covered, missing, off-topic and Hinglish queries score?

Used to choose the RAG similarity floor. Writes evals/results/retrieval_probe.csv.

    python -m evals.retrieval_probe
"""

import csv
import json
from pathlib import Path

from src.agents.rag_agent import SIMILARITY_FLOOR, TOP_K
from src.agents.retrieval import Retriever, load_kb

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets" / "retrieval_probe.jsonl"
OUT = ROOT / "results" / "retrieval_probe.csv"


def main():
    retriever = Retriever(load_kb())
    rows = []
    for line in DATASET.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        hits = retriever.search(case["query"], TOP_K)
        docs = [h.doc for h in hits]
        expected = case["expected_doc"]
        rows.append({
            "kind": case["kind"],
            "query": case["query"],
            "expected_doc": expected or "",
            "top_doc": hits[0].doc,
            "top_section": hits[0].section,
            "top_score": round(hits[0].score, 3),
            "fourth_score": round(hits[-1].score, 3),
            "hit_at_1": "" if expected is None else int(docs[0] == expected),
            "hit_at_4": "" if expected is None else int(expected in docs),
            "passes_floor": int(hits[0].score >= SIMILARITY_FLOOR),
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"floor={SIMILARITY_FLOOR}  k={TOP_K}  -> {OUT}")
    for kind in ("covered", "hinglish", "not_in_kb", "off_topic"):
        group = [r for r in rows if r["kind"] == kind]
        scores = [r["top_score"] for r in group]
        line = f"{kind:10} n={len(group)}  top score {min(scores):.3f}-{max(scores):.3f}  pass floor {sum(r['passes_floor'] for r in group)}/{len(group)}"
        if group[0]["expected_doc"]:
            line += f"  hit@1 {sum(r['hit_at_1'] for r in group)}/{len(group)}  hit@4 {sum(r['hit_at_4'] for r in group)}/{len(group)}"
        print(line)


if __name__ == "__main__":
    main()
