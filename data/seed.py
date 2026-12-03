"""Create data/orders.sqlite with the mock Dhun Audio orders.

Dates are relative to the day the script runs, so the return-window cases
(3 days vs 12 days since delivery) stay valid whenever it is re-run.

    python data/seed.py
"""

import sqlite3
from datetime import date, timedelta
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent / "orders.sqlite"

CALLER_A = "+919000000001"
CALLER_B = "+919000000002"

SCHEMA = """
CREATE TABLE orders (
    order_id        TEXT PRIMARY KEY CHECK (order_id GLOB 'DH-[0-9][0-9][0-9][0-9]'),
    customer_phone  TEXT NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('processing', 'dispatched', 'in_transit', 'delivered', 'cancelled')),
    payment_mode    TEXT NOT NULL CHECK (payment_mode IN ('prepaid', 'cod')),
    delivered_on    TEXT,                       -- ISO date, NULL until delivered
    eta_confirmed   INTEGER NOT NULL DEFAULT 0, -- 1 only when the courier has given a date
    eta_date        TEXT,                       -- ISO date, NULL unless eta_confirmed = 1
    opened_tips     INTEGER NOT NULL DEFAULT 0, -- ear tips seal broken
    refund_status   TEXT NOT NULL DEFAULT 'none' CHECK (refund_status IN ('none', 'issued')),
    refund_amount   INTEGER,                    -- rupees, NULL unless the refund is issued
    CHECK (eta_confirmed = 1 OR eta_date IS NULL),
    CHECK (refund_status = 'issued' OR refund_amount IS NULL)
)
"""


def build_orders(today: date) -> list[tuple]:
    def ago(days: int) -> str:
        return (today - timedelta(days=days)).isoformat()

    def ahead(days: int) -> str:
        return (today + timedelta(days=days)).isoformat()

    # (order_id, phone, status, payment, delivered_on, eta_confirmed, eta_date,
    #  opened_tips, refund_status, refund_amount)
    return [
        # inside the 7-day window, unopened -> eligible, amount pending inspection
        ("DH-1001", CALLER_A, "delivered", "prepaid", ago(3), 0, None, 0, "none", None),
        # outside the window -> not eligible
        ("DH-1002", CALLER_A, "delivered", "prepaid", ago(12), 0, None, 0, "none", None),
        # ear tips opened -> buds returnable, tips not
        ("DH-1003", CALLER_A, "delivered", "prepaid", ago(2), 0, None, 1, "none", None),
        # moving, but the courier has not confirmed a date yet
        ("DH-1004", CALLER_A, "in_transit", "prepaid", None, 0, None, 0, "none", None),
        # dispatched with a courier-confirmed date
        ("DH-1005", CALLER_A, "dispatched", "prepaid", None, 1, ahead(2), 0, "none", None),
        # cash on delivery -> refund needs bank details, no amount yet
        ("DH-1006", CALLER_A, "delivered", "cod", ago(1), 0, None, 0, "none", None),
        # cancelled before dispatch, refund issued with a confirmed amount
        ("DH-1007", CALLER_A, "cancelled", "prepaid", None, 0, None, 0, "issued", 4999),
        # belongs to someone else -> caller A must be refused
        ("DH-1008", CALLER_B, "delivered", "prepaid", ago(4), 0, None, 0, "none", None),
        # processing (not yet dispatched) -> no delivery date
        ("DH-1009", CALLER_A, "processing", "prepaid", None, 0, None, 0, "none", None),
    ]


def seed(db_path: Path = DB_PATH, today: date | None = None) -> Path:
    today = today or date.today()
    db_path.unlink(missing_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(SCHEMA)
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            build_orders(today),
        )
    conn.close()
    return db_path


if __name__ == "__main__":
    path = seed()
    print(f"seeded {path}")
