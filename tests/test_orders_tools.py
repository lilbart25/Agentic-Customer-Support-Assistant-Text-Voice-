import sqlite3
from datetime import date

import pytest

from data.seed import CALLER_A, CALLER_B, seed
from src.tools.orders import check_return_eligibility, get_order_status

TODAY = date(2026, 1, 15)


@pytest.fixture
def db(tmp_path):
    return seed(tmp_path / "orders.sqlite", today=TODAY)


def status(db, order_id, caller=CALLER_A):
    return get_order_status(order_id, caller=caller, db_path=db)


def eligibility(db, order_id, caller=CALLER_A, today=TODAY):
    return check_return_eligibility(order_id, caller=caller, db_path=db, today=today)


# --- get_order_status -----------------------------------------------------------

def test_in_transit_without_courier_date_has_no_eta(db):
    r = status(db, "DH-1004")
    assert r["status"] == "in_transit" and r["eta_date"] is None
    assert "not confirmed a delivery date" in r["note"]


def test_dispatched_with_courier_date_has_eta(db):
    assert status(db, "DH-1005")["eta_date"] == "2026-01-17"


def test_processing_order_is_not_dispatched_and_has_no_date(db):
    r = status(db, "DH-1009")
    assert r["status"] == "processing" and r["eta_date"] is None and r["delivered_on"] is None
    assert "not yet dispatched" in r["note"]


def test_only_an_issued_refund_has_an_amount(db):
    assert status(db, "DH-1007")["refund_amount"] == 4999
    assert status(db, "DH-1001")["refund_amount"] is None


def test_lowercase_and_spaces_in_order_id_are_accepted(db):
    assert status(db, " dh-1004 ")["ok"]


@pytest.mark.parametrize("bad", ["1004", "DH-10045", "DH1004", "DH-1004; DROP TABLE orders"])
def test_bad_order_id_format_is_rejected(db, bad):
    r = status(db, bad)
    assert r == {"ok": False, "order_id": bad.strip().upper(), "error": "invalid_order_id",
                 "message": r["message"]}


def test_someone_elses_order_looks_the_same_as_a_missing_one(db):
    not_mine = status(db, "DH-1008", caller=CALLER_A)
    missing = status(db, "DH-9999", caller=CALLER_A)
    assert not_mine["error"] == missing["error"] == "not_found_for_caller"
    assert not_mine["message"] == missing["message"]
    assert status(db, "DH-1008", caller=CALLER_B)["ok"]  # the owner can see it


# --- check_return_eligibility -------------------------------------------------------

def test_dh1001_eligible_amount_pending_inspection(db):
    r = eligibility(db, "DH-1001")
    assert (r["eligible"], r["refund_amount"], r["refund_amount_status"]) == ("yes", None, "decided_after_inspection")
    assert r["refund_method"] == "original_payment_method"


def test_dh1002_outside_window(db):
    r = eligibility(db, "DH-1002")
    assert (r["eligible"], r["reason"], r["days_since_delivery"]) == ("no", "outside_return_window", 12)


def test_dh1003_partial_because_tips_opened(db):
    r = eligibility(db, "DH-1003")
    assert r["eligible"] == "partial"
    assert r["not_returnable"] == ["ear_tips"] and "buds" in r["returnable"]


def test_dh1006_cod_refund_needs_bank_details(db):
    r = eligibility(db, "DH-1006")
    assert r["eligible"] == "yes" and r["refund_method"] == "bank_transfer_needs_bank_details"
    assert r["refund_amount"] is None


@pytest.mark.parametrize("order_id, reason", [("DH-1004", "not_delivered_yet"), ("DH-1009", "not_delivered_yet"),
                                               ("DH-1007", "order_cancelled")])
def test_undelivered_or_cancelled_orders_are_not_returnable(db, order_id, reason):
    r = eligibility(db, order_id)
    assert (r["eligible"], r["reason"]) == ("no", reason)


def test_day_seven_is_inside_the_window_and_day_eight_is_not(db):
    # DH-1001 was delivered 3 days before TODAY.
    assert eligibility(db, "DH-1001", today=date(2026, 1, 19))["eligible"] == "yes"   # day 7
    assert eligibility(db, "DH-1001", today=date(2026, 1, 20))["eligible"] == "no"    # day 8


def test_ownership_applies_to_eligibility_too(db):
    assert eligibility(db, "DH-1008", caller=CALLER_A)["error"] == "not_found_for_caller"


# --- read-only ------------------------------------------------------------------------

def test_tool_connection_cannot_write(db):
    from src.tools.orders import _connect
    conn = _connect(db)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        conn.execute("UPDATE orders SET refund_amount = 4999 WHERE order_id = 'DH-1001'")
    conn.close()
