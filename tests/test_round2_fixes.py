"""Round 2 verification: industry archetypes, global XBRL tags, metadata & UI badges."""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "stock_analysis.db"


def _ro_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _fact(line_item: str, value, *, period_type: str = "Y", period_end: str = "2025-12-31",
          period_start: str = "2025-01-01", statement_type: str = "IS",
          de_cumulation: str = "FY_DIRECT", ticker: str = "TEST",
          quality_flags: tuple[str, ...] = ()) -> "object":
    from src.canonical import CanonicalFact, unit_basis_for

    end = date.fromisoformat(period_end)
    start = date.fromisoformat(period_start) if period_type != "I" else None
    return CanonicalFact(
        ticker=ticker,
        filing_id=1,
        statement_type=statement_type,
        line_item=line_item,
        period_type=period_type,
        period_end_date=end,
        period_start_date=start,
        duration_days=(end - start).days + 1 if start else None,
        fiscal_year=end.year,
        fiscal_period="FY" if period_type in ("Y", "I") else "Q4",
        unit_basis=unit_basis_for(line_item),
        raw_value_local=value,
        value_local=value,
        de_cumulation=de_cumulation,
        fx_to_usd=1.0,
        value_usd=value,
        reporting_currency="USD",
        source_taxonomy="us-gaap",
        source_tag="TestTag",
        quality_flags=quality_flags,
    )


def _latest_metric(conn: sqlite3.Connection, ticker: str, metric: str) -> dict:
    row = conn.execute(
        "SELECT metric_value, status, na_reason, period_end_date, inputs_json, capital_model"
        " FROM fundamental_metrics WHERE ticker=? AND metric_name=?"
        " ORDER BY computed_at DESC, rowid DESC LIMIT 1",
        (ticker, metric),
    ).fetchone()
    assert row is not None, (ticker, metric)
    return {
        "value": row["metric_value"],
        "status": row["status"],
        "reason": row["na_reason"],
        "period_end": row["period_end_date"],
        "capital_model": row["capital_model"],
        "payload": json.loads(row["inputs_json"] or "{}"),
    }


# 1. Industry archetype separation
def test_bdc_bank_utility_archetype_gating():
    from src.canonical import (
        BDC_CORE_METRICS,
        INDUSTRIAL_RATIO_METRICS,
        metric_applicability,
        resolve_archetype,
    )

    bank = metric_applicability("bank")
    bdc = metric_applicability("bdc")
    utility = metric_applicability("utility")
    for metric in INDUSTRIAL_RATIO_METRICS:
        assert bank[metric] is False
        assert bdc[metric] is False
        assert utility[metric] is True
    for metric in BDC_CORE_METRICS:
        assert bdc[metric] is True
        assert bank[metric] is False
    assert bdc["roic"] is False and bdc["fcf_yield"] is False
    assert bdc["pb"] is True and bdc["pe_ttm"] is True

    investment_profile = [
        _fact("interest_income", 1_000_000_000.0),
        _fact("interest_expense", 200_000_000.0),
        _fact("total_equity", 5_000_000_000.0, period_type="I", period_end="2025-12-31",
              period_start="2025-12-31", statement_type="BS", de_cumulation="NONE"),
    ]
    assert resolve_archetype("bank", facts=investment_profile) == "bdc"
    bank_profile = investment_profile + [_fact("revenue", 9_000_000_000.0)]
    assert resolve_archetype("bank", facts=bank_profile) == "bank"
    assert resolve_archetype("bank", sic_code="6199") == "bdc"
    assert resolve_archetype("bank", company_name="Example Capital Corp") == "bdc"
    assert resolve_archetype("utility", facts=investment_profile) == "utility"


def test_bdc_vs_bank_metric_snapshots_and_live_arcc():
    from src.ingestor import BDC_METRIC_NAMES, compute_fundamental_metrics

    bdc_facts = [
        _fact("interest_income", 1_000_000_000.0),
        _fact("interest_expense", 200_000_000.0),
        _fact("net_income", 400_000_000.0),
        _fact("eps_diluted", 2.0),
        _fact("shares_diluted_wa", 200_000_000.0),
        _fact("shares_outstanding", 200_000_000.0, period_type="I",
              period_end="2025-12-31", period_start="2025-12-31",
              statement_type="BS", de_cumulation="NONE"),
        _fact("total_equity", 4_000_000_000.0, period_type="I",
              period_end="2025-12-31", period_start="2025-12-31",
              statement_type="BS", de_cumulation="NONE"),
        _fact("long_term_debt", 2_000_000_000.0, period_type="I",
              period_end="2025-12-31", period_start="2025-12-31",
              statement_type="BS", de_cumulation="NONE"),
        _fact("short_term_debt", 0.0, period_type="I",
              period_end="2025-12-31", period_start="2025-12-31",
              statement_type="BS", de_cumulation="NONE"),
        _fact("cash_and_equivalents", 500_000_000.0, period_type="I",
              period_end="2025-12-31", period_start="2025-12-31",
              statement_type="BS", de_cumulation="NONE"),
    ]
    bdc_rows, bdc_debug = compute_fundamental_metrics("BDCX", "bank", bdc_facts)
    assert bdc_debug["archetype"] == "bdc"
    by_name = {row["metric_name"]: row for row in bdc_rows}
    for metric in ("operating_margin", "net_margin", "debt_to_equity", "interest_coverage"):
        assert by_name[metric]["status"] == "NA"
        assert by_name[metric]["na_reason"] == "MODEL_NOT_MEANINGFUL"
        assert by_name[metric]["metric_value"] is None
    for metric in BDC_METRIC_NAMES:
        assert metric in by_name
    assert by_name["net_investment_income"]["metric_value"] == pytest.approx(800_000_000.0)
    assert by_name["nav_per_share"]["metric_value"] == pytest.approx(20.0)
    assert by_name["bdc_leverage_ratio"]["metric_value"] == pytest.approx(0.5)

    bank_rows, bank_debug = compute_fundamental_metrics("BANKX", "bank", bdc_facts + [
        _fact("revenue", 9_000_000_000.0),
        _fact("operating_income", 2_000_000_000.0),
    ])
    assert bank_debug["archetype"] == "bank"
    bank_by_name = {row["metric_name"]: row for row in bank_rows}
    for metric in ("operating_margin", "net_margin", "debt_to_equity", "interest_coverage"):
        assert bank_by_name[metric]["status"] == "NA"
        assert bank_by_name[metric]["na_reason"] == "MODEL_NOT_MEANINGFUL"
        assert bank_by_name[metric]["metric_value"] is None
    for metric in BDC_METRIC_NAMES:
        assert metric not in bank_by_name

    utility_facts = [
        _fact("revenue", 10_000_000_000.0),
        _fact("operating_income", 2_000_000_000.0),
        _fact("net_income", 1_000_000_000.0),
        _fact("eps_diluted", 1.0),
        _fact("shares_diluted_wa", 1_000_000_000.0),
    ]
    utility_rows, utility_debug = compute_fundamental_metrics("UTILX", "utility", utility_facts)
    assert utility_debug["archetype"] == "utility"
    utility_by_name = {row["metric_name"]: row for row in utility_rows}
    assert utility_by_name["operating_margin"]["metric_value"] is not None
    assert utility_by_name["operating_margin"]["status"] != "NA"

    conn = _ro_conn()
    try:
        for ticker in ("JPM", "MUFG", "ARCC"):
            for metric in ("operating_margin", "net_margin", "debt_to_equity", "interest_coverage"):
                row = _latest_metric(conn, ticker, metric)
                assert row["status"] == "NA", (ticker, metric)
                assert row["reason"] == "MODEL_NOT_MEANINGFUL", (ticker, metric)
                assert row["value"] is None, (ticker, metric)
            assert _latest_metric(conn, ticker, "ttm_fcf")["value"] is None
        for metric in BDC_METRIC_NAMES:
            row = _latest_metric(conn, "ARCC", metric)
            assert row["payload"].get("archetype") == "bdc", metric
        assert _latest_metric(conn, "JPM", "roe")["payload"].get("archetype") == "bank"
        assert _latest_metric(conn, "ARCC", "nii")["value"] is not None
        assert _latest_metric(conn, "ARCC", "nav_per_share")["value"] is not None
    finally:
        conn.close()

    from src import calc_engine
    valuation = calc_engine.value_stock("ARCC")
    assert valuation.is_bdc is True
    assert "BDC" in (valuation.capital_model_label or "")
    assert valuation.nav_per_share is not None
    assert valuation.bdc_leverage_ratio is not None or "DEBT_PARTIAL_COMPONENTS" in valuation.debt_component_flags
    jpm = calc_engine.value_stock("JPM")
    assert jpm.is_bdc is False
    assert jpm.operating_margin_pct is None
    assert jpm.interest_coverage is None


# 2. Global XBRL tags + safe missing-component handling
def _df_row(concept: str, value: float, *, statement_type: str,
            currency: str = "USD", period_start="2025-01-01",
            period_end="2025-12-31", unit_ref="usd") -> dict:
    return {
        "concept": concept,
        "numeric_value": value,
        "is_dimensioned": False,
        "statement_type": statement_type,
        "period_start": period_start,
        "period_end": period_end,
        "period_instant": None,
        "currency": currency,
        "unit_ref": unit_ref,
        "fiscal_year": 2025,
        "fiscal_period": "FY",
    }


def test_global_tag_mapping_for_tjx_nee_lly_pm_nok():
    from src.ingestor import TAG_PRIORITY, _facts_from_dataframe

    for key, expected_tag in (
        (("IS", "revenue"), "RevenueFromContractWithCustomerIncludingAssessedTax"),
        (("IS", "revenue"), "RegulatedAndUnregulatedOperatingRevenue"),
        (("CF", "capex"), "PaymentsToAcquirePropertyPlantAndEquipment"),
        (("CF", "capex"), "PaymentsToAcquireOtherPropertyPlantAndEquipment"),
        (("CF", "stock_based_comp"), "StockIssuedDuringPeriodValueShareBasedCompensation"),
        (("CF", "stock_based_comp"), "ExpenseFromSharebasedPaymentTransactionsWithEmployees"),
        (("CF", "stock_based_comp"), "AdjustmentsForSharebasedPayments"),
    ):
        assert expected_tag in TAG_PRIORITY[key], (key, expected_tag)

    cases = [
        ("TX", "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
         "IncomeStatement", 60_372_000_000.0, "revenue"),
        ("NEEX", "us-gaap:RegulatedAndUnregulatedOperatingRevenue",
         "IncomeStatement", 27_412_000_000.0, "revenue"),
        ("LLYX", "us-gaap:PaymentsToAcquireOtherPropertyPlantAndEquipment",
         "CashFlowStatement", 7_841_000_000.0, "capex"),
        ("NOKX", "ifrs-full:AdjustmentsForSharebasedPayments",
         "CashFlowStatementParenthetical", 337_000_000.0, "stock_based_comp"),
        ("PMX", "us-gaap:StockIssuedDuringPeriodValueShareBasedCompensation",
         "StatementOfEquity", 208_000_000.0, "stock_based_comp"),
    ]
    for ticker, concept, statement_type, value, expected_item in cases:
        df = pd.DataFrame([_df_row(
            concept, value, statement_type=statement_type,
            currency="EUR" if ticker == "NOKX" else "USD",
        )])
        facts = _facts_from_dataframe(
            df, "EUR" if ticker == "NOKX" else "USD", "10-K", "test-acc",
            date(2026, 2, 1), 1, ticker=ticker,
        )
        assert any(f.line_item == expected_item and f.value == pytest.approx(value)
                   for f in facts), (ticker, expected_item, facts)


def test_canonical_and_metric_partial_debt_cash_flags_no_zero_fill():
    from src import calc_engine, canonical, ingestor

    # Explicit zero with a source tag is preserved and counts as present.
    assert calc_engine._sum_debt_components(0.0, 100.0) == (100.0, [])
    total, flags = calc_engine._sum_debt_components(None, 100.0)
    assert total is None and "DEBT_PARTIAL_COMPONENTS" in flags
    assert "SHORT_TERM_DEBT_MISSING" in flags
    total, flags = calc_engine._sum_debt_components(None, None)
    assert total is None and "DEBT_COMPONENTS_MISSING" in flags

    facts_missing = [
        _fact("total_equity", 1_000.0, period_type="I", period_end="2025-12-31",
              period_start="2025-12-31", statement_type="BS", de_cumulation="NONE"),
        _fact("long_term_debt", 400.0, period_type="I", period_end="2025-12-31",
              period_start="2025-12-31", statement_type="BS", de_cumulation="NONE"),
    ]
    flagged = canonical._flag_balance_sheet_components(facts_missing)
    long_row = next(r for r in flagged if r.line_item == "long_term_debt")
    assert "DEBT_PARTIAL_COMPONENTS" in long_row.quality_flags
    total_equity_row = next(r for r in flagged if r.line_item == "total_equity")
    assert "CASH_MISSING" in total_equity_row.quality_flags
    assert all(r.value_local != 0.0 for r in flagged)

    facts_explicit_zero = facts_missing + [
        _fact("short_term_debt", 0.0, period_type="I", period_end="2025-12-31",
              period_start="2025-12-31", statement_type="BS", de_cumulation="NONE"),
        _fact("cash_and_equivalents", 100.0, period_type="I", period_end="2025-12-31",
              period_start="2025-12-31", statement_type="BS", de_cumulation="NONE"),
    ]
    clean = canonical._flag_balance_sheet_components(facts_explicit_zero)
    long_clean = next(r for r in clean if r.line_item == "long_term_debt")
    assert "DEBT_PARTIAL_COMPONENTS" not in long_clean.quality_flags

    flow_facts = [
        _fact("revenue", 1_000.0),
        _fact("operating_income", 200.0),
        _fact("net_income", 150.0),
        _fact("eps_diluted", 1.5),
        _fact("shares_diluted_wa", 100.0),
        _fact("total_equity", 1_000.0, period_type="I", period_end="2025-12-31",
              period_start="2025-12-31", statement_type="BS", de_cumulation="NONE"),
        _fact("long_term_debt", 400.0, period_type="I", period_end="2025-12-31",
              period_start="2025-12-31", statement_type="BS", de_cumulation="NONE"),
    ]
    rows, _ = ingestor.compute_fundamental_metrics("PARTIALX", "asset_light", flow_facts)
    by_name = {r["metric_name"]: r for r in rows}
    payload = json.loads(by_name["debt_to_equity"]["inputs_json"])
    assert payload["total_debt"] is None
    assert "DEBT_PARTIAL_COMPONENTS" in payload["debt_component_flags"]
    assert "SHORT_TERM_DEBT_MISSING" in payload["debt_component_flags"]
    assert "CASH_MISSING" in payload["cash_component_flags"]
    assert by_name["debt_to_equity"]["metric_value"] is None
    assert by_name["debt_to_equity"]["status"] == "NA"


# 3. Taxonomy-driven accounting standard & filing period validation
def test_taxonomy_standard_and_filing_period_validation():
    from src import calc_engine, ingestor
    from src.database import accounting_standard_for

    assert accounting_standard_for("X", "ADR", ["ifrs-full", "ifrs-full"]) == "IFRS"
    assert accounting_standard_for("X", "US", ["us-gaap", "us-gaap"]) == "US_GAAP"
    # Actual taxonomy beats a conflicting static fallback.
    assert accounting_standard_for("GFS", "US", ["us-gaap"]) == "US_GAAP"
    assert accounting_standard_for("ASML", "ADR") == "US_GAAP"
    assert accounting_standard_for("X", "ADR") == "IFRS"

    facts = [SimpleNamespace(period_end_date=date(2025, 12, 31),
                             period_start_date=date(2025, 1, 1),
                             duration_days=365, fiscal_year=2025, fiscal_period="FY")]
    fixed, flag = ingestor.validate_filing_period_end(
        date(2026, 12, 31), date(2026, 3, 31), facts
    )
    assert fixed == date(2025, 12, 31)
    assert flag == "PERIOD_END_CORRECTED_FROM_FACTS"
    fixed, flag = ingestor.validate_filing_period_end(
        date(2026, 12, 31), date(2026, 3, 31), []
    )
    assert fixed == date(2026, 3, 31)
    assert flag == "PERIOD_END_CORRECTED_FROM_FILED_DATE"
    unchanged, flag = ingestor.validate_filing_period_end(
        date(2025, 12, 31), date(2026, 3, 31), facts
    )
    assert unchanged == date(2025, 12, 31) and flag is None

    ff = ingestor._FilingFacts(
        filing=SimpleNamespace(url="https://www.sec.gov/x"),
        accession="meta-period", form_type="6-K",
        filed_date=date(2025, 12, 16), period_end=date(2026, 12, 16),
        raw_facts=[], status="skipped",
    )
    ingestor._apply_filing_metadata(ff)
    assert ff.period_end == date(2025, 12, 16)
    assert "PERIOD_END_CORRECTED_FROM_FILED_DATE" in ff.flags

    ifrs_lease = {"value_usd": 100.0, "source_taxonomy": "ifrs-full",
                  "source_tag": "LeaseLiabilities"}
    amount, policy = calc_engine._lease_debt_amount(
        {"accounting_standard": "US_GAAP"}, ifrs_lease,
        {"source_tag": "LongtermBorrowings", "source_taxonomy": "ifrs-full"},
    )
    assert amount == 100.0 and policy == "ifrs16_treat_as_debt"
    us_lease = {"value_usd": 100.0, "source_taxonomy": "us-gaap",
                "source_tag": "FinanceLeaseLiability"}
    amount, policy = calc_engine._lease_debt_amount(
        {"accounting_standard": "IFRS"}, us_lease,
        {"source_tag": "LongTermDebtAndCapitalLeaseObligations",
         "source_taxonomy": "us-gaap"},
    )
    assert amount == 0.0 and policy == "finance_lease_already_in_long_term_debt"

    conn = _ro_conn()
    try:
        for ticker in ("TSM", "NOK", "GFS"):
            row = conn.execute("SELECT accounting_standard FROM companies WHERE ticker=?",
                               (ticker,)).fetchone()
            assert row["accounting_standard"] == "IFRS", ticker
        for ticker in ("ASML", "MUFG"):
            row = conn.execute("SELECT accounting_standard FROM companies WHERE ticker=?",
                               (ticker,)).fetchone()
            assert row["accounting_standard"] == "US_GAAP", ticker
        future = conn.execute(
            "SELECT COUNT(*) FROM sec_filings"
            " WHERE period_end_date > date(filed_date, '+7 day')"
        ).fetchone()[0]
        assert future == 0
        for ticker in ("GFS", "MUFG"):
            rows = conn.execute(
                "SELECT period_end_date, filed_date FROM sec_filings"
                " WHERE ticker=? AND accession_number IN"
                " ('0001709048-26-000270', '0001193125-25-319892')",
                (ticker,),
            ).fetchall()
            for row in rows:
                assert row["period_end_date"] <= row["filed_date"] or (
                    date.fromisoformat(row["period_end_date"])
                    <= date.fromisoformat(row["filed_date"])
                )
    finally:
        conn.close()


# 4. UI data-quality & edge-case badges
def test_ui_quality_badges_and_bdc_cards():
    from src import app

    mcd_badges = app.load_data_quality_badges("MCD")
    assert any("Negative Equity" in badge for badge in mcd_badges), mcd_badges
    assert any("FALLBACK_DERIVED" in badge for badge in mcd_badges), mcd_badges
    pm_badges = app.load_data_quality_badges("PM")
    assert any("Negative Equity" in badge for badge in pm_badges), pm_badges
    gfs_badges = app.load_data_quality_badges("GFS")
    assert any("สถานะหลัก: OK" in badge for badge in gfs_badges), gfs_badges
    assert not any("DEGRADED" in badge for badge in gfs_badges), gfs_badges
    assert not any("FY_PROXY" in badge for badge in gfs_badges), gfs_badges
    tsm_badges = app.load_data_quality_badges("TSM")
    # Round 5.1 (Step 1): quarter backfill คืน Q ที่ขาด → TSM กลับเป็น QUARTERS/OK
    assert any("สถานะหลัก: OK" in badge for badge in tsm_badges), tsm_badges
    assert not any("FY_PROXY" in badge for badge in tsm_badges), tsm_badges
    gfs_info = app.load_ticker_badges("GFS") or {}
    assert "interest_coverage" in gfs_info.get("core_ttm_status", {}).get(
        "secondary_degraded", []
    ), gfs_info.get("core_ttm_status")
    lly_badges = app.load_data_quality_badges("LLY")
    assert any("FALLBACK_DERIVED" in badge for badge in lly_badges), lly_badges

    assert app.format_metric_status_badge({
        "status": "DEGRADED", "ttm_method": "FY_PROXY",
        "ttm_period_end": "2025-12-31", "period_end": "2025-12-31",
    }) == "DEGRADED · FY_PROXY 2025-12-31"

    tsm = app.load_ticker_badges("TSM") or {}
    assert "data_quality_badges" in tsm and "negative_equity" in tsm
    mcd = app.load_ticker_badges("MCD") or {}
    assert mcd.get("negative_equity") is True

    bdc_labels = [
        label for label, _ in app.model_metric_cards({
            "capital_model": "bank", "ticker": "ARCC", "is_bdc": True,
            "pb_ratio": 1.1, "dividend_yield_pct": 9.2, "roe_pct": 12.0,
            "trailing_pe": 12.5, "net_interest_income": 2.2e9,
            "nav_per_share": 18.5, "portfolio_gains_losses_ttm": -1e8,
            "bdc_leverage_ratio": 0.8,
        })
    ]
    assert "Net Investment Income (NII)" in bdc_labels
    assert "NAV / Share" in bdc_labels
    assert "Portfolio Gains/Losses" in bdc_labels
    assert "NII" not in bdc_labels and "NIM (%)" not in bdc_labels

    source = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
    assert "Data quality:" in source
    assert "Negative Equity" in source
