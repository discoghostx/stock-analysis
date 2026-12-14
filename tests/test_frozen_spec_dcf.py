#!/usr/bin/env python
"""Frozen Spec v1.0 DCF/relative valuation tests (pytest-compatible)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("STOCK_APP_SKIP_PRICE_HISTORY", "1")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calc_engine import (  # noqa: E402
    _fcff_equity_value,
    _price_after,
    _price_near,
    _fiscal_filed_date,
    _explicit_tax_rate,
    _open,
    calculate_dcf_fair_value,
    calculate_sector_fair_value,
    dcf_wacc_warnings,
    dcf_value_per_share,
    wacc_from_parts,
)


def test_wacc_formula_and_zero_debt():
    wacc, reason = wacc_from_parts(800.0, 200.0, 0.10, 0.05, 0.20)
    assert reason is None
    assert abs(wacc - (0.8 * 0.10 + 0.2 * 0.05 * 0.8)) < 1e-12
    wacc_zero, reason_zero = wacc_from_parts(800.0, 0.0, 0.10, None, 0.20)
    assert wacc_zero == 0.10
    assert reason_zero == "DEBT_ZERO_WACC_EQUALS_KE"
    missing, reason_missing = wacc_from_parts(800.0, 200.0, 0.10, None, 0.20)
    assert missing is None and reason_missing == "KD_MISSING"


def test_wacc_missing_guardrails_and_low_spread():
    assert dcf_wacc_warnings(None) == ["MISSING_DATA"]
    assert dcf_wacc_warnings(0.025) == ["WACC_LE_TERMINAL"]
    assert dcf_wacc_warnings(0.03) == ["LOW_WACC_G_SPREAD"]
    assert dcf_wacc_warnings(0.10) == []


def test_fcff_equity_value_terminal_guard_and_equity_bridge():
    value, reason = _fcff_equity_value(100.0, 50.0, 10.0, 0.0, 0.0, 0.10, 5)
    assert reason is None
    assert abs(value - 105.0) < 1e-9          # EV 1000 + net cash 50, /10 shares
    blocked, blocked_reason = _fcff_equity_value(
        100.0, 50.0, 10.0, 0.0, 0.10, 0.10, 5
    )
    assert blocked is None and blocked_reason == "WACC_LE_TERMINAL"


def test_asml_adjusted_fcff_wacc_taxes_and_shares():
    dcf = calculate_dcf_fair_value("ASML", mode="normalized_3y")
    audit = dcf["audit"]
    assert dcf["wacc_pct"] is not None
    assert dcf["scenarios"][1]["wacc_pct"] == dcf["wacc_pct"]
    assert dcf["scenarios"][0]["fair_value"] < dcf["scenarios"][1]["fair_value"] < dcf["scenarios"][2]["fair_value"]
    assert audit["interest_source"] == "interest_paid_ocf"
    assert audit["tax_sbc"] == 0.0
    assert audit["tax_wacc"] == audit["tax_interest"] == audit["normalized_etr"]
    assert audit["tax_wacc_source"] == "normalized_etr_proxy"
    assert audit["tax_interest_source"] == "normalized_etr_proxy"
    assert "tax_wacc_normalized_etr_proxy" in audit["flags"]
    assert "tax_interest_normalized_etr_proxy" in audit["flags"]
    assert audit["shares_0"] == max(
        audit["ending_basic_shares"] or 0.0,
        audit["diluted_wa_shares"] or 0.0,
    )
    assert "us_gaap_finance_lease_treat_as_debt" in audit["flags"]


def test_tsm_ifrs_financing_interest_not_added_and_lease_debt():
    dcf = calculate_dcf_fair_value("TSM", mode="normalized_3y")
    audit = dcf["audit"]
    assert audit["interest_source"] == "interest_paid_non_ocf_excluded"
    assert "ifrs16_treat_as_debt" in audit["flags"]
    assert audit["wacc"] is not None
    assert audit["cost_of_debt"] is not None
    assert dcf["scenarios"][0]["fair_value"] < dcf["scenarios"][1]["fair_value"] < dcf["scenarios"][2]["fair_value"]


def test_relative_filed_date_and_no_future_price_fallback():
    series = {
        "2023-01-02": 10.0,
        "2023-02-01": 11.0,
        "2023-03-01": 12.0,
    }
    assert _price_near(series, "2022-12-31") is None
    assert _price_after(series, "2023-01-15") == 11.0
    assert _price_after(series, "2023-04-01") is None
    # ASML FY2024 was filed on 2025-03-05; the comparative row inside the
    # FY2025 20-F must not shift that observation to 2026.
    conn = _open()
    try:
        assert _fiscal_filed_date(conn, "ASML", 2024) == "2025-03-05"
    finally:
        conn.close()


def test_explicit_statutory_tax_rate_is_preferred():
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE canonical_financials"
        " (ticker TEXT, line_item TEXT, value_usd REAL, period_end_date TEXT)"
    )
    conn.execute(
        "INSERT INTO canonical_financials VALUES ('TEST','statutory_tax_rate',25.0,'2025-12-31')"
    )
    assert _explicit_tax_rate(conn, "TEST", ("statutory_tax_rate", "marginal_tax_rate")) == 0.25
    conn.close()


def test_sector_pe_label_and_independent_methods():
    sector = calculate_sector_fair_value("ASML")
    methods = {method["method"] for method in sector["methods"]}
    assert "Trailing P/E (vs Historical Median)" in methods
    assert "EV/EBITDA" in methods
    assert sector["primary_method"] in {"EV/EBITDA", "Trailing P/E (vs Historical Median)"}
