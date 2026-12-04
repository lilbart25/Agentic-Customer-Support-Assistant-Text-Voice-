"""Text chat with the support assistant.

    python cli.py --caller +919000000001
    python cli.py --caller +919000000001 --trace     # one summary line per turn

The caller's phone number stands in for a verified identity: the order tools only
return orders placed from it. Real verification (OTP, account login) is out of scope.

Every event is written as JSON lines to logs/ (one file per run).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import uuid
from datetime import date, datetime
from pathlib import Path

from src.pipeline import build_pipeline
from src.models import Session
from src.tools.orders import DB_PATH

LOG_DIR = Path(__file__).resolve().parent / "logs"


def setup_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("dhun")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    logger.propagate = False


def check_orders_db() -> bool:
    if not DB_PATH.exists():
        print("No orders database. Run: python data/seed.py", file=sys.stderr)
        return False
    seeded = date.fromtimestamp(DB_PATH.stat().st_mtime)
    if seeded != date.today():
        print(f"Note: orders were seeded on {seeded}. Their dates are relative to that day, "
              "so re-run python data/seed.py for the intended cases.", file=sys.stderr)
    return True


async def chat(caller: str, trace: bool) -> None:
    print("Loading...", file=sys.stderr)
    pipeline = build_pipeline()
    session = Session(session_id=uuid.uuid4().hex[:8], caller=caller)
    print(f"Dhun Audio support. Caller {caller}, session {session.session_id}. Ctrl+C or 'quit' to exit.\n")
    while True:
        try:
            text = await asyncio.to_thread(input, "you> ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip().lower() in {"quit", "exit"}:
            break
        reply = await pipeline.handle_turn(text, session)
        print(f"bot> {reply.text}\n")
        if trace:
            route = "blocked:" + str(reply.block_category) if reply.blocked else f"{reply.intent} -> {reply.agent}"
            guard = "rewritten" if reply.guard_changed else "unchanged"
            print(f"     [turn {reply.turn_id} | {route} | output {guard} | {reply.marks_ms}]\n", file=sys.stderr)
    stats = pipeline.router.cache.stats()
    print(f"\nClassifier cache this run: {stats['hits']} hits, {stats['misses']} misses.", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dhun Audio support chat")
    parser.add_argument("--caller", required=True, help="caller phone number, e.g. +919000000001")
    parser.add_argument("--trace", action="store_true", help="print a summary line after each turn")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")  # ₹ and Hindi on Windows consoles
    if not check_orders_db():
        sys.exit(1)
    log_path = LOG_DIR / f"cli_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    setup_logging(log_path)
    print(f"Logging to {log_path.relative_to(Path.cwd()) if log_path.is_relative_to(Path.cwd()) else log_path}",
          file=sys.stderr)
    asyncio.run(chat(args.caller, args.trace))


if __name__ == "__main__":
    main()
