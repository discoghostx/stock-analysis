"""R5.4 — Same-period rule (calc_engine) — offline tests (no network)."""
from __future__ import annotations

import sqlite3
from datetime import date as D

import pytest

from src import calc_engine
from src.calc_engine import value_stock
from src.database import init_db


def _mk(tmp_path):
    db_path = str(init_db(tmp_path / "r54.db"))
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "INSERT INTO companies (ticker, cik, company_name, security_type,"
        " reporting_currency, capital_model, accounting_standard, is_active,"
        " fiscal_year_end, adr_ratio) VALUES (?, '0000000010', 'T', 'US',"
        " 'USD', ?, 'US_GAAP', 1, '12-31', 1.0)",
        ("TEST", "asset_heavy"),
    )
    conn.commit()
    return db_path, conn


def _bs(conn, ticker, item, end, value, flags=None, tag=None, taxonomy="us-gaap"):
    conn.execute(
        "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
        " line_item, period_type, period_end_date, duration_days, fiscal_year,"
        " fiscal_period, unit_basis, value_local, value_usd,"
        " reporting_currency, de_cumulation, fx_to_usd, source_taxonomy,"
        " quality_flags, source_tag, status, source) VALUES"
        " (?, 1, 'BS', ?, 'I', ?, NULL, ?, 'FY', 'currency_amount', ?, ?,"
        " 'USD', 'NONE', 1.0, ?, ?, ?, 'ACTIVE', 'SEC_20F')",
        (ticker, item, end, int(end[:4]), value, value, taxonomy,
         '["' + '","'.join(flags) + '"]' if flags else "[]", tag),
    )
    conn.commit()


def _cf_flow(conn, ticker, item, end, value, period_type="Y"):
    conn.execute(
        "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
        " line_item, period_type, period_end_date, period_start_date,"
        " duration_days, fiscal_year, fiscal_period, unit_basis, value_local,"
        " value_usd, reporting_currency, de_cumulation, fx_to_usd,"
        " source_taxonomy, status, source) VALUES"
        " (?, 1, 'CF', ?, ?, ?, ?, 365, ?, 'FY', 'currency_amount', ?, ?,"
        " 'USD', 'DIRECT_QUARTER', 1.0, 'us-gaap', 'ACTIVE', 'SEC_20F')",
        (ticker, item, period_type, end, "2020-01-01", int(end[:4]),
         value, value),
    )
    conn.commit()


def _market_macro(conn, ticker="TEST"):
    conn.execute(
        "INSERT INTO market_daily (ticker, price_date, close_price_local,"
        " fx_to_usd, close_price_usd, shares_outstanding, market_cap_usd,"
        " beta, forward_eps_usd, growth_estimate, source, fetch_status)"
        " VALUES (?, '2026-12-16', 100.0, 1.0, 100.0, 100.0, 10000.0,"
        " 1.0, 10.0, 0.10, 'yfinance', 'OK')",
        (ticker,),
    )
    conn.execute(
        "INSERT INTO macro_rates (series_code, observation_date, value, unit)"
        " VALUES ('DGS10', '2026-12-15', 4.0, 'percent'),"
        " ('AAA', '2026-12-15', 4.5, 'percent')"
    )
    conn.commit()


# ---------- _net_debt same-period ----------

def test_net_debt_273d_still_computable(tmp_path):
    _, conn = _mk(tmp_path)
    _bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _bs(conn, "TEST", "short_term_debt", "2025-12-31", 50.0)
    _bs(conn, "TEST", "long_term_debt", "2026-09-30", 100.0)
    value, reason = calc_engine._net_debt(conn, "TEST")
    assert value is not None
    assert value == pytest.approx(50.0 + 100.0 - 200.0)
    assert reason is None or reason == "CASH_FROM_CF_ENDING_CASH_INCL_RESTRICTED"


def test_net_debt_mismatch_blocks(tmp_path):
    _, conn = _mk(tmp_path)
    _bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _bs(conn, "TEST", "short_term_debt", "2023-12-31", 50.0)
    _bs(conn, "TEST", "long_term_debt", "2022-12-31", 100.0)
    value, reason = calc_engine._net_debt(conn, "TEST")
    assert value is None
    assert reason == "DEBT_PERIOD_MISMATCH"


def test_net_debt_fresh_zero_rows_pass(tmp_path):
    _, conn = _mk(tmp_path)
    _bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _bs(conn, "TEST", "short_term_debt", "2026-09-30", 0.0,
        flags=["NO_DEBT_CONCEPT_IN_BS"], tag="EXPLICIT_ZERO")
    _bs(conn, "TEST", "long_term_debt", "2026-09-30", 0.0,
        flags=["NO_DEBT_CONCEPT_IN_BS"], tag="EXPLICIT_ZERO")
    value, reason = calc_engine._net_debt(conn, "TEST")
    assert value == pytest.approx(-200.0)
    assert reason is None


def test_net_debt_bank_fallback_same_period_ok(tmp_path):
    _, conn = _mk(tmp_path)
    conn.execute("UPDATE companies SET capital_model='bank' WHERE ticker='TEST'")
    conn.commit()
    # BS cash ค้างปี 2022 แต่ fallback CF ending_cash สดเท่างวด BS
    _bs(conn, "TEST", "cash_and_equivalents", "2022-12-01", 10.0)
    _bs(conn, "TEST", "short_term_debt", "2026-09-30", 50.0)
    _bs(conn, "TEST", "long_term_debt", "2026-09-30", 100.0)
    _cf_flow(conn, "TEST", "ending_cash", "2026-09-30", 300.0)
    value, reason = calc_engine._net_debt(conn, "TEST")
    assert value is not None
    assert value == pytest.approx(50.0 + 100.0 - 300.0)
    assert reason == "CASH_FROM_CF_ENDING_CASH_INCL_RESTRICTED"


def test_net_debt_bank_fallback_stale_blocks(tmp_path):
    _, conn = _mk(tmp_path)
    conn.execute("UPDATE companies SET capital_model='bank' WHERE ticker='TEST'")
    conn.commit()
    _bs(conn, "TEST", "short_term_debt", "2026-09-30", 50.0)
    _bs(conn, "TEST", "long_term_debt", "2026-09-30", 100.0)
    _cf_flow(conn, "TEST", "ending_cash", "2022-12-31", 300.0)
    value, reason = calc_engine._net_debt(conn, "TEST")
    assert value is None
    assert reason == "DEBT_PERIOD_MISMATCH"


def test_dei_row_does_not_inflate_anchor(tmp_path):
    _, conn = _mk(tmp_path)
    _bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _bs(conn, "TEST", "short_term_debt", "2026-09-30", 50.0)
    _bs(conn, "TEST", "long_term_debt", "2026-09-30", 100.0)
    # cover-page DEI ที่ period ใหม่กว่า — ห้ามเป็น anchor
    _bs(conn, "TEST", "shares_outstanding", "2026-12-07", 1.0,
        tag="EntityCommonStockSharesOutstanding", taxonomy="dei")
    value, reason = calc_engine._net_debt(conn, "TEST")
    assert value is not None
    assert reason is None or reason == "CASH_FROM_CF_ENDING_CASH_INCL_RESTRICTED"


# ---------- _wacc_bundle same-period ----------

def test_wacc_stale_debt_excluded_from_d(tmp_path, conn=None):
    db_path, conn = _mk(tmp_path)
    _bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _bs(conn, "TEST", "short_term_debt", "2023-12-31", 50.0)
    _bs(conn, "TEST", "long_term_debt", "2022-12-31", 100.0)
    _bs(conn, "TEST", "total_equity", "2026-09-30", 500.0)
    _market_macro(conn)
    valuation = value_stock("TEST", db_path=db_path)
    bundle = calc_engine._wacc_bundle(conn, "TEST", valuation, {"tax_wacc": 0.2})
    assert bundle["debt_current"] == 0.0  # หนี้ค้างถูกตัด ไม่ลากข้ามปี
    assert "STALE_DEBT_COMPONENT" in bundle["flags"]
    assert "DEBT_PERIOD_MISMATCH" in valuation.debt_component_flags
    # D = 0 → WACC = K_e
    assert bundle["wacc"] is not None
    assert bundle["wacc"] == pytest.approx(bundle["cost_of_equity"])


def test_value_stock_no_debt_flag_only_when_both_sides_zero(tmp_path):
    # CRSP case: short=0 (flag) + long มีหนี้จริง → NO_DEBT_CONCEPT ต้องไม่ขึ้น
    db_path, conn = _mk(tmp_path)
    _bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _bs(conn, "TEST", "short_term_debt", "2026-09-30", 0.0,
        flags=["NO_DEBT_CONCEPT_IN_BS"], tag="EXPLICIT_ZERO")
    _bs(conn, "TEST", "long_term_debt", "2026-09-30", 586.9)
    _bs(conn, "TEST", "total_equity", "2026-09-30", 500.0)
    _market_macro(conn)
    valuation = value_stock("TEST", db_path=db_path)
    assert "NO_DEBT_CONCEPT_IN_BS" not in valuation.debt_component_flags
    assert valuation.net_debt == pytest.approx(586.9 - 200.0 + 0.0)


def test_wacc_fresh_zero_rows_pass(tmp_path):
    db_path, conn = _mk(tmp_path)
    _bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _bs(conn, "TEST", "short_term_debt", "2026-09-30", 0.0,
        flags=["NO_DEBT_CONCEPT_IN_BS"], tag="EXPLICIT_ZERO")
    _bs(conn, "TEST", "long_term_debt", "2026-09-30", 0.0,
        flags=["NO_DEBT_CONCEPT_IN_BS"], tag="EXPLICIT_ZERO")
    _bs(conn, "TEST", "total_equity", "2026-09-30", 500.0)
    _market_macro(conn)
    valuation = value_stock("TEST", db_path=db_path)
    assert "NO_DEBT_CONCEPT_IN_BS" in valuation.debt_component_flags
    assert "DEBT_PERIOD_MISMATCH" not in valuation.debt_component_flags
    bundle = calc_engine._wacc_bundle(conn, "TEST", valuation, {"tax_wacc": 0.2})
    assert bundle["debt_current"] == 0.0
    assert bundle["wacc"] == pytest.approx(bundle["cost_of_equity"])
