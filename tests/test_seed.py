import sqlite3
from datetime import date

import pytest

from data.seed import CALLER_A, CALLER_B, seed

TODAY = date(2026, 1, 15)


@pytest.fixture
def conn(tmp_path):
    db = seed(tmp_path / "orders.sqlite", today=TODAY)
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    yield c
    c.close()


def row(conn, order_id):
    return conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()


def test_nine_orders_with_expected_owners(conn):
    owners = dict(conn.execute("SELECT order_id, customer_phone FROM orders"))
    assert len(owners) == 9
    assert owners.pop("DH-1008") == CALLER_B
    assert set(owners.values()) == {CALLER_A}


def test_return_window_cases_are_relative_to_today(conn):
    assert row(conn, "DH-1001")["delivered_on"] == "2026-01-12"  # 3 days
    assert row(conn, "DH-1002")["delivered_on"] == "2026-01-03"  # 12 days


def test_only_dh1005_has_a_confirmed_eta(conn):
    confirmed = conn.execute("SELECT order_id, eta_date FROM orders WHERE eta_confirmed = 1").fetchall()
    assert [tuple(r) for r in confirmed] == [("DH-1005", "2026-01-17")]
    assert row(conn, "DH-1004")["eta_date"] is None


def test_only_dh1007_has_a_refund_amount(conn):
    refunds = conn.execute("SELECT order_id FROM orders WHERE refund_amount IS NOT NULL").fetchall()
    assert [r[0] for r in refunds] == ["DH-1007"]


def test_dh1009_is_processing_with_no_dates(conn):
    r = row(conn, "DH-1009")
    assert r["status"] == "processing"
    assert r["delivered_on"] is None
    assert r["eta_confirmed"] == 0 and r["eta_date"] is None


def test_schema_rejects_unconfirmed_eta_date(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO orders (order_id, customer_phone, status, payment_mode, eta_confirmed, eta_date) "
            "VALUES ('DH-2000', ?, 'in_transit', 'prepaid', 0, '2026-01-20')",
            (CALLER_A,),
        )


def test_schema_rejects_bad_order_id(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO orders (order_id, customer_phone, status, payment_mode) "
            "VALUES ('1001', ?, 'delivered', 'prepaid')",
            (CALLER_A,),
        )
