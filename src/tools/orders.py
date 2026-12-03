"""Order tools: get_order_status and check_return_eligibility. Read-only.

- The database is opened with SQLite's mode=ro, so these functions cannot write even
  by mistake. There is no tool that issues a refund, cancels an order, changes an
  address or overrides a policy.
- The caller's phone number is passed in by our code, never by the model. An order that
  does not exist and an order that belongs to someone else get the same answer, so the
  tool does not reveal which order IDs exist.
- Results are plain dicts. Unknown values are None, never guessed: no ETA unless the
  courier confirmed one, no refund amount unless a refund was issued.
"""

from __future__ import annotations

import re
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "orders.sqlite"
ORDER_ID = re.compile(r"DH-\d{4}")
RETURN_WINDOW_DAYS = 7


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _lookup(order_id: str, caller: str, db_path: Path) -> tuple[sqlite3.Row | None, dict[str, Any] | None]:
    """Return (row, None) or (None, error result)."""
    order_id = order_id.strip().upper()
    if not ORDER_ID.fullmatch(order_id):
        return None, {"ok": False, "order_id": order_id, "error": "invalid_order_id",
                      "message": "Order IDs look like DH- followed by four digits."}
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM orders WHERE order_id = ? AND customer_phone = ?", (order_id, caller)
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None, {"ok": False, "order_id": order_id, "error": "not_found_for_caller",
                      "message": "No order with this ID is linked to the caller's phone number."}
    return row, None


def get_order_status(order_id: str, *, caller: str, db_path: Path = DB_PATH) -> dict[str, Any]:
    row, error = _lookup(order_id, caller, db_path)
    if error:
        return error

    status = row["status"]
    eta_date = row["eta_date"] if row["eta_confirmed"] else None
    notes = {
        "processing": "Being prepared, not yet dispatched. There is no delivery date yet.",
        "dispatched": "Handed to the courier.",
        "in_transit": "With the courier, on the way.",
        "delivered": "Delivered.",
        "cancelled": "Cancelled before dispatch.",
    }
    note = notes[status]
    if status in ("dispatched", "in_transit"):
        note += " Courier-confirmed delivery date available." if eta_date else " The courier has not confirmed a delivery date yet."

    return {
        "ok": True,
        "order_id": row["order_id"],
        "status": status,
        "payment_mode": row["payment_mode"],
        "delivered_on": row["delivered_on"],
        "eta_date": eta_date,
        "refund_status": row["refund_status"],
        "refund_amount": row["refund_amount"],  # None unless a refund was issued
        "note": note,
    }


def check_return_eligibility(order_id: str, *, caller: str, db_path: Path = DB_PATH,
                             today: date | None = None) -> dict[str, Any]:
    row, error = _lookup(order_id, caller, db_path)
    if error:
        return error

    today = today or date.today()
    refund_method = ("bank_transfer_needs_bank_details" if row["payment_mode"] == "cod"
                     else "original_payment_method")
    result: dict[str, Any] = {
        "ok": True,
        "order_id": row["order_id"],
        "eligible": "no",
        "reason": "",
        "returnable": [],
        "not_returnable": [],
        "days_since_delivery": None,
        "window_days": RETURN_WINDOW_DAYS,
        "refund_amount": None,  # never known before inspection
        "refund_amount_status": "decided_after_inspection",
        "refund_method": refund_method,
        "conditions": "Buds and case must be undamaged; checked at inspection.",
    }

    if row["status"] != "delivered":
        result["reason"] = ("order_cancelled" if row["status"] == "cancelled" else "not_delivered_yet")
        result["refund_amount_status"] = "not_applicable"
        return result

    days = (today - date.fromisoformat(row["delivered_on"])).days
    result["days_since_delivery"] = days
    if days > RETURN_WINDOW_DAYS:
        result["reason"] = "outside_return_window"
        result["refund_amount_status"] = "not_applicable"
        return result

    if row["opened_tips"]:
        result.update(eligible="partial", reason="ear_tips_opened_hygiene_rule",
                      returnable=["buds", "charging_case"], not_returnable=["ear_tips"])
    else:
        result.update(eligible="yes", reason="within_return_window",
                      returnable=["buds", "charging_case", "ear_tips"])
    return result
