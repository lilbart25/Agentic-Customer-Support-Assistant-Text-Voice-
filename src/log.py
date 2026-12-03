"""JSON-lines event log. One line per event, timestamped with perf_counter."""

import json
import logging
import time

logger = logging.getLogger("dhun")


def log_event(event: str, **fields) -> None:
    record = {"t": round(time.perf_counter(), 4), "event": event, **fields}
    logger.info(json.dumps(record, default=str, ensure_ascii=False))
