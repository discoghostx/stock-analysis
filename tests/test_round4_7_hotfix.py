"""Round 4.7 tests — strict TTM temporal consistency and Last Audited FY reference."""

from __future__ import annotations

import json
import sqlite3

import pytest

from src import app
from src.calc_engine import (
    TTM_FCFF_INCOMPLETE_WARNING,
    TTM_INCOMPLETE_REASON,
    ValuationParams,
    _value_stock,
    build_ai_analysis_context,
    calculate_dcf_fair_value,
    value_stock,
)
from src.database import init_db


def _make_db(
    tmp_path,
    *,
    eps_status="OK",
    eps_method="QUARTERS",
    revenue_status="OK",
    revenue_method="QUARTERS",
    fcf_status="OK",
    fcf_method="QUARTERS",
    quarters=True,
):
    db_path = init_db(tmp_path / "round4_7.db")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "INSERT INTO companies (ticker, cik, company_name, security_type,"
        " reporting_currency, capital_model, accounting_standard, is_active)"
        " VALUES ('TEST', '0000000001', 'Test Co', 'US', 'USD',"
        " 'asset_light', 'US_GAAP', 1)"
    )
    conn.execute(
        "INSERT INTO sec_filings (ticker, accession_number, form_type, filed_date,"
        " period_end_date, source_url) VALUES"
        " ('TEST', '0000-00-000001', '10-K', '2026-02-01', '2025-12-31', 'local')"
    )
    filing_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]

    def fact(statement_type, line_item, period_type, end, start, value,
             fiscal_year, *, unit_basis="currency_amount", fiscal_period=None):
        duration = 90 if period_type == "Q" else (
            364 if period_type == "Y" else None
        )
        conn.execute(
            "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
            " line_item, period_type, period_end_date, period_start_date,"
            " duration_days, fiscal_year, fiscal_period, unit_basis,"
            " value_local, value_usd, reporting_currency, de_cumulation,"
            " fx_to_usd, source_taxonomy, status)"
            " VALUES ('TEST', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'USD',"
            " ?, 1.0, 'us-gaap', 'ACTIVE')",
            (
                filing_id, statement_type, line_item, period_type, end, start,
                duration, fiscal_year,
                fiscal_period or ("FY" if period_type == "Y" else period_type),
                unit_basis, value, value, "NONE" if period_type == "I" else "FY_DIRECT",
            ),
        )

    annual = {
        2023: {"revenue": 600.0, "net_income": 80.0, "eps_diluted": 3.2,
               "ocf": 180.0, "capex": 30.0, "fcf": 150.0,
               "stock_based_comp": 25.0, "interest_expense": 16.0,
               "pretax_income": 100.0, "income_tax_expense": 21.0},
        2024: {"revenue": 700.0, "net_income": 90.0, "eps_diluted": 3.6,
               "ocf": 200.0, "capex": 35.0, "fcf": 165.0,
               "stock_based_comp": 30.0, "interest_expense": 18.0,
               "pretax_income": 110.0, "income_tax_expense": 23.0},
        2025: {"revenue": 800.0, "net_income": 100.0, "eps_diluted": 4.0,
               "ocf": 220.0, "capex": 40.0, "fcf": 180.0,
               "stock_based_comp": 40.0, "interest_expense": 20.0,
               "pretax_income": 120.0, "income_tax_expense": 25.0},
    }
    for year, values in annual.items():
        end = f"{year}-12-31"
        start = f"{year}-01-01"
        for item, value in values.items():
            if item in ("revenue", "net_income", "eps_diluted", "pretax_income",
                        "income_tax_expense", "interest_expense"):
                stmt = "IS"
            else:
                stmt = "CF"
            fact(
                stmt, item, "Y", end, start, value, year,
                unit_basis="per_share" if item == "eps_diluted" else "currency_amount",
            )
        fact("IS", "shares_diluted_wa", "Y", end, start, 100.0, year,
             unit_basis="shares")

    # BS snapshots (instant facts need NULL start/duration per schema CHECK).
    def bs_fact(end, item, value):
        conn.execute(
            "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
            " line_item, period_type, period_end_date, period_start_date,"
            " duration_days, fiscal_year, fiscal_period, unit_basis,"
            " value_local, value_usd, reporting_currency, de_cumulation,"
            " fx_to_usd, source_taxonomy, status)"
            " VALUES ('TEST', ?, 'BS', ?, 'I', ?, NULL, NULL, 2025, 'FY',"
            " 'currency_amount', ?, ?, 'USD', 'NONE', 1.0, 'us-gaap', 'ACTIVE')",
            (filing_id, item, end, value, value),
        )

    for end, scale in (("2026-09-30", 1.0), ("2025-12-31", 0.9)):
        bs_fact(end, "short_term_debt", 100.0 * scale)
        bs_fact(end, "long_term_debt", 300.0 * scale)
        bs_fact(end, "cash_and_equivalents", 200.0 * scale)
        bs_fact(end, "total_equity", 500.0 * scale)

    if quarters:
        for index, (start, end, mult) in enumerate((
            ("2025-10-01", "2025-12-31", 1.0),
            ("2026-01-01", "2026-03-31", 1.05),
            ("2026-04-01", "2026-06-30", 1.10),
            ("2026-07-01", "2026-09-30", 1.15),
        )):
            fact("IS", "revenue", "Q", end, start, 250.0 * mult, 2026)
            fact("IS", "net_income", "Q", end, start, 30.0 * mult, 2026)
            fact("IS", "eps_diluted", "Q", end, start, 1.25 * mult, 2026,
                 unit_basis="per_share")
            fact("CF", "ocf", "Q", end, start, 55.0 * mult, 2026)
            fact("CF", "capex", "Q", end, start, 10.0 * mult, 2026)
            fact("CF", "fcf", "Q", end, start, 45.0 * mult, 2026)
            fact("CF", "stock_based_comp", "Q", end, start, 10.0 * mult, 2026)
            fact("IS", "interest_expense", "Q", end, start, 5.0 * mult, 2026)

    conn.execute(
        "INSERT INTO market_daily (ticker, price_date, close_price_local,"
        " fx_to_usd, close_price_usd, shares_outstanding, market_cap_usd,"
        " beta, forward_eps_usd, growth_estimate, source, fetch_status)"
        " VALUES ('TEST', '2026-12-16', 100.0, 1.0, 100.0, 100.0, 10000.0,"
        " 1.0, 10.0, 0.10, 'yfinance', 'OK')"
    )
    conn.executemany(
        "INSERT INTO macro_rates (series_code, observation_date, value, unit)"
        " VALUES (?, '2026-12-15', ?, 'percent')",
        [("DGS10", 4.0), ("AAA", 4.5)],
    )

    def metric(name, value, status, method):
        payload = {
            "ttm_method": method,
            "ttm_period_end": "2025-12-31" if method == "FY_PROXY" else "2026-09-30",
            "period_end": "2025-12-31" if method == "FY_PROXY" else "2026-09-30",
        }
        conn.execute(
            "INSERT INTO fundamental_metrics (ticker, metric_name, as_of_date,"
            " period_end_date, capital_model, metric_value, status, na_reason,"
            " inputs_json, engine_version)"
            " VALUES ('TEST', ?, '2026-09-30', ?, 'asset_light', ?, ?, NULL, ?, 'test')",
            (name, payload["ttm_period_end"], value, status, json.dumps(payload)),
        )

    metric("ttm_eps_diluted", 5.0, eps_status, eps_method)
    metric("ttm_revenue", 1000.0, revenue_status, revenue_method)
    metric("ttm_fcf", 200.0, fcf_status, fcf_method)
    metric("ttm_net_income", 120.0, "OK", "QUARTERS")
    metric("ttm_operating_income", 150.0, "OK", "QUARTERS")
    metric("roic", 0.15, "OK", "QUARTERS")
    metric("roe", 0.18, "OK", "QUARTERS")
    metric("eps_cagr_3y", 0.10, "OK", "QUARTERS")
    metric("eps_cagr_5y", 0.10, "OK", "QUARTERS")
    conn.commit()
    return conn


def test_complete_ttm_metrics_compute_multiples_and_separate_last_fy(tmp_path):
    conn = _make_db(tmp_path)
    try:
        valuation = _value_stock(conn, "TEST", ValuationParams())
        assert valuation.trailing_pe == pytest.approx(100.0 / 5.0)
        assert valuation.ps_ratio == pytest.approx(10000.0 / 1000.0)
        # De-cumulated quarterly SBC = 10 * (1.00 + 1.05 + 1.10 + 1.15) = 43.
        assert valuation.sbc_ttm == pytest.approx(43.0)
        assert valuation.p_fcf == pytest.approx(10000.0 / (200.0 - 43.0))
        assert valuation.graham_value is not None and valuation.graham_value > 0
        assert valuation.dcf_value is not None and valuation.dcf_value > 0
        assert valuation.warnings == []
        assert valuation.na_reasons == {}
        fy = valuation.last_audited_fy
        assert fy["fiscal_year"] == 2025
        assert fy["fiscal_year_label"] == "FY2025 Audited"
        assert fy["revenue"] == pytest.approx(800.0)
        assert fy["net_income"] == pytest.approx(100.0)
        assert fy["eps_diluted"] == pytest.approx(4.0)
        assert fy["fcf"] == pytest.approx(180.0)
        assert fy["fy_pe"] == pytest.approx(100.0 / 4.0)
        assert fy["fy_ps"] == pytest.approx(10000.0 / 800.0)
        assert fy["fy_pfcf"] == pytest.approx(10000.0 / 180.0)
    finally:
        conn.close()


@pytest.mark.parametrize(
    "kwargs, expected_none, expected_present",
    [
        (
            {"eps_status": "OK", "eps_method": "FY_PROXY"},
            ("trailing_pe", "graham_value"),
            ("ps_ratio", "p_fcf"),
        ),
        (
            {"revenue_status": "DEGRADED", "revenue_method": "QUARTERS"},
            ("ps_ratio",),
            ("trailing_pe", "p_fcf", "graham_value"),
        ),
        (
            # Round 5.1 (Step 2): dcf_value เปลี่ยนไปตาม unified engine ที่อ่าน
            # canonical โดยตรง (เหมือน Valuation Tab) — metric DEGRADED gate
            # เหลือผลกับ p_fcf/ratios เท่านั้น ไม่ block DCF อีกต่อไป
            {"fcf_status": "DEGRADED", "fcf_method": "FY_PROXY"},
            ("p_fcf",),
            ("trailing_pe", "ps_ratio", "graham_value", "dcf_value"),
        ),
    ],
)
def test_fy_proxy_or_degraded_ttm_metrics_return_none_with_reason(
    tmp_path, kwargs, expected_none, expected_present
):
    conn = _make_db(tmp_path, **kwargs)
    try:
        valuation = _value_stock(conn, "TEST", ValuationParams())
        for field in expected_none:
            assert getattr(valuation, field) is None, (field, getattr(valuation, field))
        for field in expected_present:
            assert getattr(valuation, field) is not None, field
        assert TTM_INCOMPLETE_REASON in valuation.warnings
        assert any(reason == TTM_INCOMPLETE_REASON
                   for reason in valuation.na_reasons.values())
        assert valuation.notes  # reason is also visible to existing notes consumers
        # Reference block is still populated independently from canonical FY.
        fy = valuation.last_audited_fy
        assert fy["fiscal_year"] == 2025
        assert fy["fy_pe"] == pytest.approx(25.0)
        assert fy["fy_ps"] == pytest.approx(12.5)
        assert fy["fy_pfcf"] == pytest.approx(10000.0 / 180.0)
        if "dcf_value" in expected_none:
            assert TTM_FCFF_INCOMPLETE_WARNING in valuation.warnings
            assert valuation.na_reasons["dcf_value"] == TTM_FCFF_INCOMPLETE_WARNING
        else:
            # Round 5.1 (Step 2): unified DCF — canonical ครบ 4Q → ต้องได้ค่า
            # (สอดคล้องกับ Valuation Tab) และไม่มี warning TTM_FCFF_INCOMPLETE
            assert "dcf_value" not in expected_none
    finally:
        conn.close()


def test_dcf_ttm_incomplete_returns_none_while_normalized_3y_still_computes(tmp_path):
    conn = _make_db(tmp_path, quarters=False)
    try:
        ttm = calculate_dcf_fair_value("TEST", conn=conn, mode="ttm")
        normalized = calculate_dcf_fair_value("TEST", conn=conn, mode="normalized_3y")
        assert ttm["fair_value"] is None
        assert ttm["base_fcf"] is None
        assert ttm["ttm_fcff_incomplete"] is True
        assert TTM_FCFF_INCOMPLETE_WARNING in ttm["warnings"]
        assert all(row["fair_value"] is None for row in ttm["scenarios"])
        assert normalized["fair_value"] is not None
        assert normalized["base_fcf"] is not None
        assert normalized["base_fcf"] > 0
        assert TTM_FCFF_INCOMPLETE_WARNING not in normalized["warnings"]
    finally:
        conn.close()


def test_ai_context_separates_ttm_valuation_from_last_audited_fy(tmp_path):
    conn = _make_db(tmp_path, fcf_status="DEGRADED", fcf_method="FY_PROXY")
    try:
        context = build_ai_analysis_context(conn, "TEST", include_narrative=False)
        assert "### TTM Valuation (12M Rolling)" in context
        assert "### Last Audited FY Reference — FY2025 Audited" in context
        ttm_section = context.split("### TTM Valuation (12M Rolling)", 1)[1].split(
            "### Last Audited FY Reference", 1
        )[0]
        fy_section = context.split("### Last Audited FY Reference", 1)[1].split(
            "### Fallback Reference", 1
        )[0]
        assert "- P/FCF (TTM): N/A" in ttm_section
        assert "TTM_INCOMPLETE_USE_LAST_AUDITED_FY" in ttm_section
        assert "FY P/E: 25.00" in fy_section
        assert "Revenue (FY): 800.00 USD" in fy_section
        assert "FY2025 Audited" in fy_section
    finally:
        conn.close()


def test_ui_source_exposes_ttm_na_and_last_audited_fy_blocks():
    source = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
        / "src" / "app.py"
    ).read_text(encoding="utf-8")
    assert "TTM Valuation (12M Rolling)" in source
    assert "Last Audited FY Reference" in source
    assert "TTM_FCFF_INCOMPLETE_WARNING" in source


def test_production_jnj_pfcf_is_na_and_moved_to_last_audited_fy():
    valuation = value_stock("JNJ")
    assert valuation.trailing_pe is not None
    assert valuation.ps_ratio is not None
    assert valuation.graham_value is not None
    assert valuation.p_fcf is None
    assert valuation.na_reasons.get("p_fcf") == TTM_INCOMPLETE_REASON
    assert TTM_INCOMPLETE_REASON in valuation.warnings
    assert valuation.last_audited_fy["fiscal_year"] == 2025
    assert valuation.last_audited_fy["fiscal_year_label"] == "FY2025 Audited"
    assert valuation.last_audited_fy["fy_pfcf"] is not None
    assert valuation.last_audited_fy["fy_pe"] is not None
