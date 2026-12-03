"""Exact-match cache for router classifications.

Key = sha256(normalised text + prompt version + model id). Changing the prompt (for
example adding an intent) or the model changes every key, so stale classifications are
never served.

Only the classifier is cached. Guard verdicts are never cached: a cached "allow" must
never be replayed for a message the guard has not seen in this turn.

A semantic (embedding-similarity) cache was considered and rejected: a near-miss could
serve "return_request" for a message that is really an order-status question, or the
other way round.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path


def normalise(text: str) -> str:
    return " ".join(text.casefold().split())


def make_key(text: str, prompt_version: str, model: str) -> str:
    raw = "\x1f".join((normalise(text), prompt_version, model))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ClassifierCache:
    """In-memory dict, written through to SQLite when a path is given."""

    def __init__(self, path: Path | None = None):
        self._memory: dict[str, tuple[str, float]] = {}
        self._db: sqlite3.Connection | None = None
        self.hits = 0
        self.misses = 0
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS classifications ("
                "key TEXT PRIMARY KEY, intent TEXT NOT NULL, confidence REAL NOT NULL, created REAL NOT NULL)"
            )

    def get(self, key: str) -> tuple[str, float] | None:
        value = self._memory.get(key)
        if value is None and self._db is not None:
            row = self._db.execute(
                "SELECT intent, confidence FROM classifications WHERE key = ?", (key,)
            ).fetchone()
            if row:
                value = (row[0], row[1])
                self._memory[key] = value
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def put(self, key: str, intent: str, confidence: float) -> None:
        self._memory[key] = (intent, confidence)
        if self._db is not None:
            self._db.execute(
                "INSERT OR REPLACE INTO classifications VALUES (?, ?, ?, ?)",
                (key, intent, confidence, time.time()),
            )
            self._db.commit()

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def stats(self) -> dict[str, float]:
        return {"hits": self.hits, "misses": self.misses, "hit_rate": round(self.hit_rate, 4)}

    def reset_counters(self) -> None:
        self.hits = self.misses = 0

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None
