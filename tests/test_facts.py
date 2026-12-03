from src.facts import FactsLedger
from src.models import Passage

PRICE_PASSAGE = Passage("01_product_overview", "Dhun Buds Pro: product overview", "Price",
                        "The price of Dhun Buds Pro is ₹4,999 (MRP).")


def test_tool_results_become_facts_keyed_by_order():
    ledger = FactsLedger()
    ledger.add_tool_result("get_order_status", {"ok": True, "order_id": "DH-1007", "status": "cancelled",
                                                "refund_amount": 4999, "eta_date": None})
    ledger.add_tool_result("check_return_eligibility", {"ok": True, "order_id": "DH-1001", "eligible": "yes",
                                                        "refund_amount": None})
    assert ledger.get("DH-1007", "refund_amount").value == 4999
    assert ledger.get("DH-1007", "refund_amount").source == "tool"
    assert ledger.get("DH-1001", "eligibility").value == "yes"


def test_none_values_are_not_facts():
    ledger = FactsLedger()
    ledger.add_tool_result("get_order_status", {"ok": True, "order_id": "DH-1004", "status": "in_transit",
                                                "eta_date": None, "refund_amount": None})
    assert ledger.get("DH-1004", "eta_date") is None
    assert ledger.get("DH-1004", "refund_amount") is None


def test_facts_do_not_cross_orders():
    ledger = FactsLedger()
    ledger.add_tool_result("get_order_status", {"ok": True, "order_id": "DH-1005", "eta_date": "2026-01-17"})
    ledger.add_tool_result("get_order_status", {"ok": True, "order_id": "DH-1004", "eta_date": None})
    assert ledger.get("DH-1005", "eta_date").value == "2026-01-17"
    assert ledger.get("DH-1004", "eta_date") is None


def test_kb_numbers_never_fill_an_order_slot():
    ledger = FactsLedger()
    ledger.add_passages([PRICE_PASSAGE])
    assert ledger.order_ids() == []
    assert ledger.get("DH-1002", "refund_amount") is None
    assert ledger.passages == [PRICE_PASSAGE]


def test_failed_lookups_are_recorded_but_confirm_nothing():
    ledger = FactsLedger()
    ledger.add_tool_result("get_order_status", {"ok": False, "order_id": "DH-1008", "error": "not_found_for_caller"})
    assert ledger.order_ids() == []
    assert ledger.lookups_failed == [{"tool": "get_order_status", "order_id": "DH-1008",
                                      "error": "not_found_for_caller"}]
