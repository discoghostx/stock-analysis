"""Round 5.1 fixes — offline regression tests (no network).

ครอบคลุม:
  Step 1: ADR 4-quarter backfill (quarterly filer guard + GATE4 + ไม่ทับ SEC)
  Step 2: unified DCF (dcf_value == _dcf_fair_value_impl; bank/reit fallback)
  Step 3: FY_PROXY_FALLBACK flags (live notes + snapshot payload)
  Step 4: Net Debt staleness flags (STALE_CASH/DEBT_COMPONENT)
  Step 5: lease ใน EV/Invested Capital ตามนโยบายเดียวกับ WACC
"""

from __future__ import annotations

import json
import sqlite3
import types
from datetime import date as D
from datetime import timedelta

import pytest

from src import calc_engine, ingestor
from src.calc_engine import ValuationParams, _value_stock
from src.canonical import CanonicalFact
from src.database import init_db


def _insert_company(conn, ticker="TEST", model="asset_heavy", standard="US_GAAP"):
    conn.execute(
        "INSERT INTO companies (ticker, cik, company_name, security_type,"
        " reporting_currency, capital_model, accounting_standard, is_active,"
        " fiscal_year_end, adr_ratio) VALUES (?, '0000000009', 'Test Co',"
        " 'US', 'USD', ?, ?, 1, '12-31', 1.0)",
        (ticker, model, standard),
    )
    conn.commit()


def _insert_market(conn, ticker="TEST", price=100.0, shares=100.0):
    conn.execute(
        "INSERT INTO market_daily (ticker, price_date, close_price_local,"
        " fx_to_usd, close_price_usd, shares_outstanding, market_cap_usd,"
        " beta, forward_eps_usd, growth_estimate, source, fetch_status)"
        " VALUES (?, '2026-12-16', ?, 1.0, ?, ?, ?, 1.0, 10.0, 0.10,"
        " 'yfinance', 'OK')",
        (ticker, price, price, shares, price * shares),
    )
    conn.execute(
        "INSERT INTO macro_rates (series_code, observation_date, value, unit)"
        " VALUES ('DGS10', '2026-12-15', 4.0, 'percent'),"
        " ('AAA', '2026-12-15', 4.5, 'percent')"
    )
    conn.commit()


def _insert_flow(conn, ticker, stmt, item, start, end, value, period_type="Q",
                 fiscal_year=None, fiscal_period=None):
    s = D.fromisoformat(start)
    e = D.fromisoformat(end)
    conn.execute(
        "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
        " line_item, period_type, period_end_date, period_start_date,"
        " duration_days, fiscal_year, fiscal_period, unit_basis, value_local,"
        " value_usd, reporting_currency, de_cumulation, fx_to_usd,"
        " source_taxonomy, status, source) VALUES"
        " (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, 'currency_amount', ?, ?, 'USD',"
        " 'DIRECT_QUARTER', 1.0, 'us-gaap', 'ACTIVE', ?)",
        (ticker, stmt, item, period_type, end, s, (e - s).days + 1,
         fiscal_year or e.year, fiscal_period or "", value, value,
         "SEC_6K" if period_type == "Q" else "SEC_20F"),
    )
    conn.commit()


def _insert_bs(conn, ticker, item, end, value, taxonomy="us-gaap"):
    conn.execute(
        "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
        " line_item, period_type, period_end_date, duration_days, fiscal_year,"
        " fiscal_period, unit_basis, value_local, value_usd,"
        " reporting_currency, de_cumulation, fx_to_usd, source_taxonomy,"
        " status, source) VALUES"
        " (?, 1, 'BS', ?, 'I', ?, NULL, ?, 'FY', 'currency_amount', ?, ?,"
        " 'USD', 'NONE', 1.0, ?, 'ACTIVE', 'SEC_20F')",
        (ticker, item, end, int(end[:4]), value, value, taxonomy),
    )
    conn.commit()


def _insert_metric(conn, ticker, name, value, status="OK", method="QUARTERS",
                   period_end="2026-09-30"):
    payload = {"ttm_method": method, "ttm_period_end": period_end,
               "period_end": period_end}
    conn.execute(
        "INSERT INTO fundamental_metrics (ticker, metric_name, as_of_date,"
        " period_end_date, capital_model, metric_value, status, na_reason,"
        " inputs_json, engine_version) VALUES"
        " (?, ?, '2026-09-30', ?, 'asset_heavy', ?, ?, NULL, ?, 'test')",
        (ticker, name, period_end, value, status, json.dumps(payload)),
    )
    conn.commit()


# ---------------------------------------------------------------- Step 1

def test_r51_backfill_missing_adr_quarter(monkeypatch, tmp_path):
    """SEC Q ครบ 3 งวด → เติมงวดขาดจาก Yahoo ภายใต้ GATE4; semiannual ข้าม."""
    db_path = str(init_db(tmp_path / "r51_backfill.db"))
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _insert_company(conn, "TESTADR", "asset_heavy", "IFRS")
    conn.execute(
        "UPDATE companies SET security_type='ADR' WHERE ticker='TESTADR'"
    )
    conn.commit()
    for start, end in (
        ("2026-01-01", "2026-03-31"),
        ("2026-04-01", "2026-06-30"),
        ("2026-07-01", "2026-09-30"),
    ):
        _insert_flow(conn, "TESTADR", "IS", "revenue", start, end, 250.0)
    _insert_flow(conn, "TESTADR", "IS", "net_income", "2026-07-01", "2026-09-30", 30.0)

    def fake_records(conn_arg, ticker, company):
        records = []
        for start, end in (
            ("2025-10-01", "2025-12-31"), ("2026-01-01", "2026-03-31"),
            ("2026-04-01", "2026-06-30"), ("2026-07-01", "2026-09-30"),
        ):
            s, e = D.fromisoformat(start), D.fromisoformat(end)
            records.append({
                "period_start": s, "period_end": e, "period_type": "Q",
                "duration_days": (e - s).days + 1, "fx_to_usd": 1.0,
                "local": {"revenue": 250.0, "net_income": 30.0, "ocf": 60.0},
                "usd": {"revenue": 250.0, "net_income": 30.0, "ocf": 60.0},
                "eps_local": 1.0, "eps_usd": 1.0,
            })
        return records

    monkeypatch.setattr(ingestor, "fetch_latest_adr_annual_metadata", lambda t: None)
    monkeypatch.setattr(
        ingestor, "fetch_latest_adr_quarter_metadata",
        lambda t: {"period_end_date": "2026-09-30", "accession_number": "acctest",
                   "form_type": "6-K", "filed_date": "2026-11-01"},
    )
    monkeypatch.setattr(
        ingestor, "_extract_filing_facts",
        lambda *a, **k: types.SimpleNamespace(raw_facts=[], error=""),
    )
    monkeypatch.setattr(ingestor, "_fetch_yahoo_records_for_adr", fake_records)
    result = ingestor._auto_sync_adr_impl("TESTADR", force=True, db_path=db_path)
    assert result["ok"] is True
    assert result.get("quarter_backfill", 0) > 0
    rows = conn.execute(
        "SELECT period_end_date, source FROM canonical_financials"
        " WHERE ticker='TESTADR' AND statement_type='IS' AND line_item='revenue'"
        " AND period_type='Q' ORDER BY period_end_date"
    ).fetchall()
    by_end = {r["period_end_date"]: r["source"] for r in rows}
    # งวด SEC เดิมไม่ถูกเขียนทับ
    assert by_end["2026-03-31"] == "SEC_6K"
    assert by_end["2026-09-30"] == "SEC_6K"
    # งวดขาดได้จาก Yahoo
    assert by_end["2025-12-31"] == "YAHOO_Q"
    conn.close()


def test_r51_no_backfill_for_semiannual_filer(monkeypatch, tmp_path):
    """มีแต่ H rows (semiannual) → backfill ไม่ทำงานแม้ Yahoo มี Q (MUFG pattern)."""
    db_path = str(init_db(tmp_path / "r51_semi.db"))
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _insert_company(conn, "TESTADR", "asset_heavy", "IFRS")
    conn.execute("UPDATE companies SET security_type='ADR' WHERE ticker='TESTADR'")
    conn.commit()
    _insert_flow(conn, "TESTADR", "IS", "revenue", "2026-04-01", "2026-09-30",
                 500.0, period_type="H")
    calls = {"fetch": 0}

    def fake_records(conn_arg, ticker, company):
        calls["fetch"] += 1
        s, e = D(2026, 7, 1), D(2026, 9, 30)
        return [{
            "period_start": s, "period_end": e, "period_type": "Q",
            "duration_days": 92, "fx_to_usd": 1.0,
            "local": {"revenue": 300.0, "net_income": 30.0, "ocf": 60.0},
            "usd": {"revenue": 300.0, "net_income": 30.0, "ocf": 60.0},
            "eps_local": 1.0, "eps_usd": 1.0,
        }]

    monkeypatch.setattr(ingestor, "fetch_latest_adr_annual_metadata", lambda t: None)
    monkeypatch.setattr(ingestor, "fetch_latest_adr_quarter_metadata", lambda t: None)
    monkeypatch.setattr(ingestor, "_fetch_yahoo_records_for_adr", fake_records)
    result = ingestor._auto_sync_adr_impl("TESTADR", force=True, db_path=db_path)
    assert result["ok"] is True
    # quarterly filer guard: ไม่มี SEC Q → quarter backfill ไม่ทำงาน
    assert "quarter_backfill" not in result
    yahoo_q = conn.execute(
        "SELECT COUNT(*) FROM canonical_financials WHERE ticker='TESTADR'"
        " AND COALESCE(source,'')='YAHOO_Q'"
    ).fetchone()[0]
    assert yahoo_q == 0
    conn.close()


# ---------------------------------------------------------------- Step 2

def test_r51_unified_dcf_value_matches_impl(tmp_path):
    """_value_stock.dcf_value == _dcf_fair_value_impl().fair_value (mode เดียว)."""
    db_path = str(init_db(tmp_path / "r51_dcf.db"))
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _insert_company(conn, "TEST", "asset_light", "US_GAAP")  # ttm mode (no 3Y FY needed)
    _insert_market(conn, price=100.0, shares=100.0)
    # FY rows 3 ปี — ให้ _normalized_tax_profile มี ETR จริง (WACC ต้องใช้)
    for year in (2023, 2024, 2025):
        start, end = f"{year}-01-01", f"{year}-12-31"
        _insert_flow(conn, "TEST", "IS", "revenue", start, end, 800.0,
                     period_type="Y", fiscal_year=year, fiscal_period="FY")
        _insert_flow(conn, "TEST", "IS", "net_income", start, end, 80.0,
                     period_type="Y", fiscal_year=year, fiscal_period="FY")
        _insert_flow(conn, "TEST", "IS", "pretax_income", start, end, 100.0,
                     period_type="Y", fiscal_year=year, fiscal_period="FY")
        _insert_flow(conn, "TEST", "IS", "income_tax_expense", start, end, 20.0,
                     period_type="Y", fiscal_year=year, fiscal_period="FY")
        _insert_flow(conn, "TEST", "IS", "interest_expense", start, end, 20.0,
                     period_type="Y", fiscal_year=year, fiscal_period="FY")
        _insert_flow(conn, "TEST", "IS", "eps_diluted", start, end, 3.0,
                     period_type="Y", fiscal_year=year, fiscal_period="FY")
    for start, end, mult in (
        ("2025-10-01", "2025-12-31", 1.0), ("2026-01-01", "2026-03-31", 1.05),
        ("2026-04-01", "2026-06-30", 1.10), ("2026-07-01", "2026-09-30", 1.15),
    ):
        _insert_flow(conn, "TEST", "IS", "revenue", start, end, 250.0 * mult)
        _insert_flow(conn, "TEST", "IS", "net_income", start, end, 30.0 * mult)
        _insert_flow(conn, "TEST", "IS", "eps_diluted", start, end, 1.25 * mult)
        _insert_flow(conn, "TEST", "CF", "ocf", start, end, 55.0 * mult)
        _insert_flow(conn, "TEST", "CF", "capex", start, end, 10.0 * mult)
        _insert_flow(conn, "TEST", "CF", "stock_based_comp", start, end, 5.0 * mult)
        _insert_flow(conn, "TEST", "IS", "interest_expense", start, end, 5.0 * mult)
        _insert_flow(conn, "TEST", "IS", "operating_income", start, end, 60.0 * mult)
        _insert_flow(conn, "TEST", "IS", "income_tax_expense", start, end, 12.0 * mult)
        _insert_flow(conn, "TEST", "IS", "pretax_income", start, end, 40.0 * mult)
    _insert_flow(conn, "TEST", "IS", "shares_diluted_wa", "2025-01-01",
                 "2025-12-31", 100.0, period_type="Y", fiscal_period="FY")
    _insert_bs(conn, "TEST", "short_term_debt", "2026-09-30", 100.0)
    _insert_bs(conn, "TEST", "long_term_debt", "2026-09-30", 300.0)
    _insert_bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _insert_bs(conn, "TEST", "total_equity", "2026-09-30", 500.0)
    for name, value, method in (
        ("ttm_eps_diluted", 5.0, "QUARTERS"), ("ttm_revenue", 1000.0, "QUARTERS"),
        ("ttm_fcf", 200.0, "QUARTERS"), ("ttm_net_income", 120.0, "QUARTERS"),
        ("ttm_operating_income", 240.0, "QUARTERS"), ("roe", 0.24, "QUARTERS"),
        ("roic", 0.12, "QUARTERS"), ("eps_cagr_3y", 0.10, "ANNUAL"),
        ("eps_cagr_5y", 0.09, "ANNUAL"),
    ):
        _insert_metric(conn, "TEST", name, value, method=method)

    valuation = _value_stock(conn, "TEST", ValuationParams())
    company = conn.execute("SELECT * FROM companies WHERE ticker='TEST'").fetchone()
    impl = calc_engine._dcf_fair_value_impl(conn, "TEST", valuation, company, None)
    assert valuation.dcf_value is not None
    assert valuation.dcf_value == pytest.approx(impl["fair_value"], rel=1e-9)
    # wrapper คืนจาก cache ค่าเดิม (ไม่คำนวณซ้ำ)
    wrapped = calc_engine.calculate_dcf_fair_value("TEST", conn=conn)
    assert wrapped["fair_value"] == pytest.approx(valuation.dcf_value, rel=1e-9)
    conn.close()


def test_r51_bank_dcf_none_and_justified_pb_fallback(tmp_path):
    db_path = str(init_db(tmp_path / "r51_bank.db"))
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _insert_company(conn, "TESTB", "bank", "US_GAAP")
    _insert_market(conn, "TESTB", price=100.0, shares=100.0)
    _insert_bs(conn, "TESTB", "short_term_debt", "2026-09-30", 100.0)
    _insert_bs(conn, "TESTB", "long_term_debt", "2026-09-30", 300.0)
    _insert_bs(conn, "TESTB", "cash_and_equivalents", "2026-09-30", 200.0)
    _insert_bs(conn, "TESTB", "total_equity", "2026-09-30", 500.0)
    _insert_flow(conn, "TESTB", "IS", "net_income", "2026-01-01", "2026-09-30",
                 120.0, period_type="9M")
    _insert_flow(conn, "TESTB", "IS", "revenue", "2026-01-01", "2026-09-30",
                 400.0, period_type="9M")
    for name, value, method in (
        ("ttm_revenue", 400.0, "YTD"), ("ttm_net_income", 120.0, "YTD"),
        ("roe", 0.24, "YTD"),
    ):
        _insert_metric(conn, "TESTB", name, value, method=method)
    valuation = _value_stock(conn, "TESTB", ValuationParams())
    assert valuation.dcf_value is None
    assert valuation.notes.get("dcf_value") == "MODEL_NOT_MEANINGFUL"
    assert valuation.primary_valuation_model == "Justified P/B"
    conn.close()


# ---------------------------------------------------------------- Step 3

def test_r51_live_fy_proxy_fallback_notes(tmp_path):
    db_path = str(init_db(tmp_path / "r51_fp.db"))
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _insert_company(conn, "TEST", "asset_heavy", "US_GAAP")
    _insert_market(conn, price=100.0, shares=100.0)
    _insert_flow(conn, "TEST", "IS", "revenue", "2025-01-01", "2025-12-31",
                 800.0, period_type="Y", fiscal_year=2025, fiscal_period="FY")
    _insert_flow(conn, "TEST", "IS", "net_income", "2025-01-01", "2025-12-31",
                 120.0, period_type="Y", fiscal_year=2025, fiscal_period="FY")
    _insert_flow(conn, "TEST", "IS", "operating_income", "2025-01-01",
                 "2025-12-31", 150.0, period_type="Y", fiscal_year=2025,
                 fiscal_period="FY")
    _insert_bs(conn, "TEST", "short_term_debt", "2026-09-30", 100.0)
    _insert_bs(conn, "TEST", "long_term_debt", "2026-09-30", 300.0)
    _insert_bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _insert_bs(conn, "TEST", "total_equity", "2026-09-30", 500.0)
    _insert_bs(conn, "TEST", "total_assets", "2026-09-30", 900.0)
    # metric value เป็น None (proxy/degraded) → fallback เข้า canonical YTD
    _insert_metric(conn, "TEST", "ttm_revenue", None, status="DEGRADED",
                   method="FY_PROXY", period_end="2025-12-31")
    _insert_metric(conn, "TEST", "ttm_net_income", None, status="DEGRADED",
                   method="FY_PROXY", period_end="2025-12-31")
    _insert_metric(conn, "TEST", "ttm_operating_income", None, status="DEGRADED",
                   method="FY_PROXY", period_end="2025-12-31")
    _insert_metric(conn, "TEST", "ttm_fcf", 100.0, method="QUARTERS")
    _insert_metric(conn, "TEST", "ttm_eps_diluted", 5.0, method="QUARTERS")
    _insert_metric(conn, "TEST", "roic", 0.1, method="QUARTERS")
    _insert_metric(conn, "TEST", "roe", 0.24, method="QUARTERS")
    _insert_metric(conn, "TEST", "eps_cagr_3y", 0.1, method="ANNUAL")
    _insert_metric(conn, "TEST", "eps_cagr_5y", 0.09, method="ANNUAL")
    valuation = _value_stock(conn, "TEST", ValuationParams())
    assert valuation.roe_pct is not None
    assert valuation.notes.get("roe_pct") == "FY_PROXY_FALLBACK"
    assert valuation.notes.get("roa_pct") == "FY_PROXY_FALLBACK"
    assert valuation.notes.get("net_debt_to_op_income") == "FY_PROXY_FALLBACK"
    conn.close()


def test_r51_snapshot_fallback_flags_in_payload():
    """compute_fundamental_metrics: ratio ที่ถอยเป็น FY_PROXY ได้ fallback_flags."""
    facts = [
        CanonicalFact(
            ticker="TEST", filing_id=1, statement_type="IS", line_item="revenue",
            period_type="Y", period_end_date=D(2025, 12, 31),
            period_start_date=D(2025, 1, 1), duration_days=365, fiscal_year=2025,
            fiscal_period="FY", unit_basis="currency_amount", raw_value_local=800.0,
            value_local=800.0, de_cumulation="FY_DIRECT", fx_to_usd=1.0,
            value_usd=800.0, reporting_currency="USD", source_taxonomy="us-gaap",
            source_tag=None,
        ),
        CanonicalFact(
            ticker="TEST", filing_id=1, statement_type="IS", line_item="net_income",
            period_type="Y", period_end_date=D(2025, 12, 31),
            period_start_date=D(2025, 1, 1), duration_days=365, fiscal_year=2025,
            fiscal_period="FY", unit_basis="currency_amount", raw_value_local=120.0,
            value_local=120.0, de_cumulation="FY_DIRECT", fx_to_usd=1.0,
            value_usd=120.0, reporting_currency="USD", source_taxonomy="us-gaap",
            source_tag=None,
        ),
        CanonicalFact(
            ticker="TEST", filing_id=1, statement_type="IS", line_item="eps_diluted",
            period_type="Y", period_end_date=D(2025, 12, 31),
            period_start_date=D(2025, 1, 1), duration_days=365, fiscal_year=2025,
            fiscal_period="FY", unit_basis="per_share", raw_value_local=4.0,
            value_local=4.0, de_cumulation="FY_DIRECT", fx_to_usd=1.0,
            value_usd=4.0, reporting_currency="USD", source_taxonomy="us-gaap",
            source_tag=None,
        ),
    ]
    rows, _ = ingestor.compute_fundamental_metrics("TEST", "asset_heavy", facts)
    by_name = {r["metric_name"]: r for r in rows}
    assert "roe" in by_name
    payload = json.loads(by_name["roe"]["inputs_json"])
    assert payload.get("fallback_flags") == ["FY_PROXY_FALLBACK"]
    assert payload["ttm_method"] == "FY_PROXY"
    # ttm_* ไม่ติด flag (มี ttm_method อยู่แล้ว)
    assert "ttm_revenue" in by_name
    ttm_payload = json.loads(by_name["ttm_revenue"]["inputs_json"])
    assert "fallback_flags" not in ttm_payload


# ---------------------------------------------------------------- Step 4

def test_r51_net_debt_staleness_flags(tmp_path):
    db_path = str(init_db(tmp_path / "r51_stale.db"))
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _insert_company(conn, "TEST", "asset_heavy", "US_GAAP")
    _insert_market(conn, price=100.0, shares=100.0)
    _insert_bs(conn, "TEST", "short_term_debt", "2019-03-31", 100.0)
    _insert_bs(conn, "TEST", "long_term_debt", "2026-03-31", 300.0)
    _insert_bs(conn, "TEST", "cash_and_equivalents", "2022-03-31", 200.0)
    _insert_bs(conn, "TEST", "total_equity", "2026-03-31", 500.0)
    _insert_flow(conn, "TEST", "IS", "revenue", "2026-01-01", "2026-09-30",
                 400.0, period_type="9M")
    _insert_flow(conn, "TEST", "IS", "net_income", "2026-01-01", "2026-09-30",
                 120.0, period_type="9M")
    for name, value, method in (
        ("ttm_revenue", 400.0, "QUARTERS"), ("ttm_net_income", 120.0, "QUARTERS"),
        ("ttm_fcf", 100.0, "QUARTERS"), ("ttm_eps_diluted", 5.0, "QUARTERS"),
        ("ttm_operating_income", 150.0, "QUARTERS"),
    ):
        _insert_metric(conn, "TEST", name, value, method=method)
    valuation = _value_stock(conn, "TEST", ValuationParams())
    flags = valuation.debt_component_flags
    assert "STALE_CASH_COMPONENT" in flags
    assert "STALE_DEBT_COMPONENT" in flags
    assert "STALE_CASH_COMPONENT" in valuation.notes.get("total_debt", "")
    conn.close()


def test_r51_no_staleness_flags_for_fresh_bs(tmp_path):
    db_path = str(init_db(tmp_path / "r51_fresh.db"))
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _insert_company(conn, "TEST", "asset_heavy", "US_GAAP")
    _insert_market(conn, price=100.0, shares=100.0)
    _insert_bs(conn, "TEST", "short_term_debt", "2026-09-30", 100.0)
    _insert_bs(conn, "TEST", "long_term_debt", "2026-09-30", 300.0)
    _insert_bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _insert_bs(conn, "TEST", "total_equity", "2026-09-30", 500.0)
    _insert_flow(conn, "TEST", "IS", "revenue", "2026-01-01", "2026-09-30",
                 400.0, period_type="9M")
    _insert_flow(conn, "TEST", "IS", "net_income", "2026-01-01", "2026-09-30",
                 120.0, period_type="9M")
    for name, value, method in (
        ("ttm_revenue", 400.0, "QUARTERS"), ("ttm_net_income", 120.0, "QUARTERS"),
        ("ttm_fcf", 100.0, "QUARTERS"), ("ttm_eps_diluted", 5.0, "QUARTERS"),
        ("ttm_operating_income", 150.0, "QUARTERS"),
    ):
        _insert_metric(conn, "TEST", name, value, method=method)
    valuation = _value_stock(conn, "TEST", ValuationParams())
    flags = valuation.debt_component_flags
    assert "STALE_CASH_COMPONENT" not in flags
    assert "STALE_DEBT_COMPONENT" not in flags
    conn.close()


# ---------------------------------------------------------------- Step 5

def test_r51_lease_included_in_ev_and_invested_capital(tmp_path):
    """IFRS lease 50 → EV = mcap + st + lt + lease − cash; IC รวม lease."""
    db_path = str(init_db(tmp_path / "r51_lease.db"))
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    _insert_company(conn, "TEST", "asset_heavy", "IFRS")
    _insert_market(conn, price=100.0, shares=100.0)  # market cap = 10,000
    _insert_bs(conn, "TEST", "short_term_debt", "2026-09-30", 100.0)
    _insert_bs(conn, "TEST", "long_term_debt", "2026-09-30", 300.0)
    _insert_bs(conn, "TEST", "finance_lease_liability", "2026-09-30", 50.0,
               taxonomy="ifrs-full")
    _insert_bs(conn, "TEST", "cash_and_equivalents", "2026-09-30", 200.0)
    _insert_bs(conn, "TEST", "total_equity", "2026-09-30", 500.0)
    for start, end, mult in (
        ("2025-10-01", "2025-12-31", 1.0), ("2026-01-01", "2026-03-31", 1.05),
        ("2026-04-01", "2026-06-30", 1.10), ("2026-07-01", "2026-09-30", 1.15),
    ):
        _insert_flow(conn, "TEST", "IS", "revenue", start, end, 250.0 * mult)
        _insert_flow(conn, "TEST", "IS", "operating_income", start, end, 60.0 * mult)
        _insert_flow(conn, "TEST", "IS", "net_income", start, end, 30.0 * mult)
        _insert_flow(conn, "TEST", "IS", "income_tax_expense", start, end, 12.0 * mult)
        _insert_flow(conn, "TEST", "IS", "pretax_income", start, end, 42.0 * mult)
        _insert_flow(conn, "TEST", "CF", "depreciation_amortization", start, end, 8.0 * mult)
    for name, value, method in (
        ("ttm_revenue", 1000.0, "QUARTERS"), ("ttm_net_income", 120.0, "QUARTERS"),
        ("ttm_fcf", 200.0, "QUARTERS"), ("ttm_eps_diluted", 5.0, "QUARTERS"),
        ("ttm_operating_income", 240.0, "QUARTERS"),
    ):
        _insert_metric(conn, "TEST", name, value, method=method)
    valuation = _value_stock(conn, "TEST", ValuationParams())
    # EV = 10,000 + 100 + 300 + 50 − 200 = 10,250
    assert valuation.enterprise_value == pytest.approx(10_250.0)
    assert valuation.dcf_assumptions.get("lease_liabilities") == pytest.approx(50.0)
    assert valuation.dcf_assumptions.get("ev_roic_includes_lease") is True
    # Invested capital = 400 + 50 + 500 − 200 = 750; op income TTM = 60×4.3 = 258
    expected_roic = 258.0 * (1.0 - 51.6 / 180.6) / 750.0 * 100.0
    assert valuation.roic_pct == pytest.approx(expected_roic, rel=1e-9)
    conn.close()
