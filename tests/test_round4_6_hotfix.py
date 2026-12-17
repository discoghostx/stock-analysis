"""Round 4.6 tests — generic ratio rounding, class EPS fallback, as-reported tags."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src import app, ingestor
from src.calc_engine import (
    FY_PROXY_LAG_TAG,
    build_as_reported_fallback,
)


def test_generic_integer_adr_ratio_rounding_within_five_percent():
    assert ingestor.round_adr_ratio(3.0) == 3.0
    assert ingestor.round_adr_ratio(3.14) == 3.0
    assert ingestor.round_adr_ratio(6.0) == 6.0
    assert ingestor.round_adr_ratio(8.0) == 8.0
    assert ingestor.round_adr_ratio(0.5) == 0.5
    assert ingestor.round_adr_ratio(0.52) == 0.5
    assert ingestor.round_adr_ratio(1.04) == 1.0
    # Outside ±5% of 0.5 and of every positive integer -> fallback None.
    assert ingestor.round_adr_ratio(3.3) is None
    assert ingestor.round_adr_ratio(2.5) is None
    assert ingestor.round_adr_ratio(0.47) is None
    assert ingestor.round_adr_ratio(None) is None
    assert ingestor.round_adr_ratio(0) is None

    raw = [ingestor.RawFact(
        statement_type="BS", line_item="ordinary_shares_number",
        period_end_date=date(2025, 12, 31), value=6_000_000_000.0,
        source_tag="EntityCommonStockSharesOutstanding",
        source_taxonomy="dei", form_type="20-F", unit_basis="shares",
    )]
    ratio, source = ingestor.infer_adr_ratio_from_fundamentals(
        raw, {"sharesOutstanding": 1_000_000_000}
    )
    assert ratio == 6.0
    assert source == "inferred_yahoo_shares"
    bad_ratio, bad_source = ingestor.infer_adr_ratio_from_fundamentals(
        raw, {"sharesOutstanding": 1_000_000_000 * 6 / 3.3}
    )
    assert bad_ratio is None and bad_source is None


def test_adr_ratio_uses_market_cap_implied_ads_and_share_candidates():
    def share_fact(item, value, start=None):
        return ingestor.RawFact(
            statement_type="IS", line_item=item,
            period_end_date=date(2025, 12, 31), period_start_date=start,
            value=value, source_tag="x", source_taxonomy="ifrs-full",
            form_type="20-F", unit_basis=ingestor.unit_basis_for(item),
        )

    # BP-like: cover shares include treasury (ratio 6.4 invalid); weighted
    # average ordinary shares fit 6.0 using market-cap-implied ADS count.
    raw_bp = [
        share_fact("ordinary_shares_number", 16_486_312_994.0),
        share_fact("shares_basic_wa", 15_586_782_000.0, date(2025, 1, 1)),
        share_fact("shares_diluted_wa", 15_913_000_000.0, date(2025, 1, 1)),
    ]
    info_bp = {
        "sharesOutstanding": 2_575_712_600,
        "marketCap": 103_981_514_752, "currentPrice": 40.37,
    }
    ratio, source = ingestor.infer_adr_ratio_from_fundamentals(raw_bp, info_bp)
    assert ratio == 6.0
    assert source == "inferred_market_cap_price"

    # BIDU-like: stale sharesOutstanding implies 10.0, but market-cap/price
    # implied ADS count plus weighted average ordinary shares fits 8.0.
    raw_bidu = [
        share_fact("ordinary_shares_number", 2_197_993_760.0),
        share_fact("shares_basic_wa", 2_202_000_000.0, date(2025, 1, 1)),
        share_fact("shares_diluted_wa", 2_744_000_000.0, date(2025, 1, 1)),
    ]
    info_bidu = {
        "sharesOutstanding": 274_267_433,
        "marketCap": 21_171_068_928, "currentPrice": 62.31,
    }
    ratio, source = ingestor.infer_adr_ratio_from_fundamentals(raw_bidu, info_bidu)
    assert ratio == 8.0
    assert source == "inferred_market_cap_price"


def test_canonical_usd_reporting_adr_per_share_scales_by_adr_ratio():
    from src.canonical import Company, RawFact, canonicalize
    company = Company(
        ticker="TEST", reporting_currency="USD", security_type="ADR",
        adr_ratio=6.0, capital_model="asset_light", fiscal_year_end="12-31",
        accounting_standard="US_GAAP",
    )
    raw = [RawFact(
        statement_type="IS", line_item="eps_diluted",
        period_end_date=date(2025, 12, 31),
        period_start_date=date(2025, 1, 1),
        value=0.0034, source_tag="DilutedEarningsLossPerShare",
        source_taxonomy="ifrs-full", form_type="20-F",
        currency="USD", unit_basis="per_share",
        fiscal_year=2025, fiscal_period="FY",
    )]
    result = canonicalize(company, raw, [])
    eps = [f for f in result.facts if f.line_item == "eps_diluted"]
    assert eps and eps[0].value_usd == pytest.approx(0.0204)


def _eps_df(rows: list[dict]) -> pd.DataFrame:
    base = {
        "concept": "us-gaap:EarningsPerShareDiluted",
        "numeric_value": 1.0,
        "currency": "USD",
        "period_start": "2025-01-01",
        "period_end": "2025-12-31",
        "fiscal_year": 2025,
        "fiscal_period": "FY",
        "statement_type": "IncomeStatement",
        "is_dimensioned": False,
        "dimension": None,
        "member": None,
    }
    frame = pd.DataFrame([{**base, **row} for row in rows])
    for row in rows:
        for key, value in row.items():
            if key.startswith("dim_"):
                if key not in frame.columns:
                    frame[key] = None
                # pandas already keeps per-row values via the dict records.
                _ = value
    return frame


def test_dimensioned_share_class_eps_fallback_selects_primary_class_only():
    # V-like: only dimensioned Class A row -> fallback accepted.
    df = _eps_df([{
        "numeric_value": 12.32,
        "is_dimensioned": True,
        "dimension": "us-gaap:StatementClassOfStockAxis",
        "member": "us-gaap:CommonClassAMember",
        "dim_us-gaap_StatementClassOfStockAxis": "us-gaap:CommonClassAMember",
    }])
    facts = ingestor._facts_from_dataframe(
        df, "USD", "10-K", "acc", None, 1, ticker="TEST"
    )
    eps = [f for f in facts if f.line_item == "eps_diluted"]
    assert len(eps) == 1
    assert eps[0].value == 12.32

    # Non-primary class only -> skipped.
    df_b = _eps_df([{
        "numeric_value": 19.10,
        "is_dimensioned": True,
        "dimension": "us-gaap:StatementClassOfStockAxis",
        "member": "us-gaap:CommonClassBMember",
        "dim_us-gaap_StatementClassOfStockAxis": "us-gaap:CommonClassBMember",
    }])
    facts_b = ingestor._facts_from_dataframe(
        df_b, "USD", "10-K", "acc", None, 1, ticker="TEST"
    )
    assert not [f for f in facts_b if f.line_item == "eps_diluted"]

    # Extra non-class dimension -> skipped.
    df_extra = _eps_df([{
        "numeric_value": 11.78,
        "is_dimensioned": True,
        "dimension": "us-gaap:StatementClassOfStockAxis",
        "member": "us-gaap:CommonClassAMember",
        "dim_us-gaap_StatementClassOfStockAxis": "us-gaap:CommonClassAMember",
        "dim_us-gaap_StatementEquityComponentsAxis": "x:ADS",
    }])
    facts_extra = ingestor._facts_from_dataframe(
        df_extra, "USD", "10-K", "acc", None, 1, ticker="TEST"
    )
    assert not [f for f in facts_extra if f.line_item == "eps_diluted"]

    # Undimensioned fact always wins over a dimensioned fallback.
    df_both = _eps_df([
        {
            "numeric_value": 2.00,
            "is_dimensioned": False,
        },
        {
            "numeric_value": 12.32,
            "is_dimensioned": True,
            "dimension": "us-gaap:StatementClassOfStockAxis",
            "member": "us-gaap:CommonClassAMember",
            "dim_us-gaap_StatementClassOfStockAxis": "us-gaap:CommonClassAMember",
        },
    ])
    facts_both = ingestor._facts_from_dataframe(
        df_both, "USD", "10-K", "acc", None, 1, ticker="TEST"
    )
    eps_both = [f for f in facts_both if f.line_item == "eps_diluted"]
    assert len(eps_both) == 1
    assert eps_both[0].value == 2.00

    # IFRS share-capital class axis ordinary member -> accepted (BP shape).
    df_ifrs = pd.DataFrame([{
        "concept": "ifrs-full:DilutedEarningsLossPerShare",
        "numeric_value": 0.0034,
        "currency": "USD",
        "period_start": "2025-01-01",
        "period_end": "2025-12-31",
        "fiscal_year": 2025,
        "fiscal_period": "FY",
        "statement_type": "IncomeStatement",
        "is_dimensioned": True,
        "dimension": "ifrs-full:ClassesOfShareCapitalAxis",
        "member": "ifrs-full:OrdinarySharesMember",
        "dim_ifrs-full_ClassesOfShareCapitalAxis": "ifrs-full:OrdinarySharesMember",
    }])
    facts_ifrs = ingestor._facts_from_dataframe(
        df_ifrs, "USD", "20-F", "acc", None, 1, ticker="TEST"
    )
    eps_ifrs = [f for f in facts_ifrs if f.line_item == "eps_diluted"]
    assert len(eps_ifrs) == 1
    assert eps_ifrs[0].value == 0.0034


def test_as_reported_fallback_is_verbatim_and_never_annualized():
    rows = [
        {
            "statement_type": "IS", "line_item": "revenue",
            "period_type": "Y", "period_start_date": "2025-01-01",
            "period_end_date": "2025-12-31", "value_usd": 1000.0,
            "fiscal_year": 2025, "source": "SEC_20F", "status": "ACTIVE",
        },
        {
            "statement_type": "IS", "line_item": "revenue",
            "period_type": "H", "period_start_date": "2026-01-01",
            "period_end_date": "2026-06-30", "value_usd": 540.0,
            "duration_days": 181, "fiscal_year": 2026, "source": "SEC_6K",
            "status": "ACTIVE",
        },
        {
            "statement_type": "IS", "line_item": "revenue",
            "period_type": "H", "period_start_date": "2025-01-01",
            "period_end_date": "2025-06-30", "value_usd": 500.0,
            "duration_days": 181, "fiscal_year": 2025, "source": "SEC_6K",
            "status": "ACTIVE",
        },
    ]
    rec = build_as_reported_fallback(
        rows, "ttm_revenue", status="DEGRADED",
        ttm_method="FY_PROXY", ttm_period_end="2025-12-31",
    )
    assert rec["needs_fallback"] is True
    assert rec["valuation_eligible"] is False
    assert rec["lag_tag"] == FY_PROXY_LAG_TAG
    fy = rec["latest_audited_fy"]
    assert fy["value"] == 1000.0
    assert fy["fiscal_year"] == 2025
    assert fy["tag"] == "ตัวเลขยังไม่อัปเดตงวดระหว่างปี (FY2025)"
    interim = rec["latest_reported_interim"]
    assert interim["value"] == 540.0
    assert interim["period_label"] == "6M"
    assert interim["period_end"] == "2026-06-30"
    assert interim["yoy_pct"] == 8.0
    assert interim["valuation_eligible"] is False

    # TTM OK metric: no fallback payload is emitted.
    ok = build_as_reported_fallback(
        rows, "ttm_revenue", status="OK",
        ttm_method="HALVES", ttm_period_end="2026-06-30",
    )
    assert ok["needs_fallback"] is False
    assert ok["latest_audited_fy"] is None


def test_ui_lag_tag_and_as_reported_display_lines():
    entry = {
        "status": "DEGRADED", "ttm_method": "FY_PROXY",
        "ttm_period_end": "2025-12-31", "period_end": "2025-12-31",
        "lag_tag": FY_PROXY_LAG_TAG,
        "fy_reference": {"fiscal_year": 2025},
    }
    badge = app.format_metric_status_badge(entry)
    assert badge == "DEGRADED · FY_PROXY 2025-12-31 · ตัวเลขยังไม่อัปเดตงวดระหว่างปี (FY2025)"
    # Back-compat: legacy entries without lag_tag keep the exact old badge.
    assert app.format_metric_status_badge({
        "status": "DEGRADED", "ttm_method": "FY_PROXY",
        "ttm_period_end": "2025-12-31",
    }) == "DEGRADED · FY_PROXY 2025-12-31"
    lines = app.format_as_reported_fallback_lines("ttm_eps_diluted", {
        "latest_audited_fy": {
            "value": 0.0204, "fiscal_year": 2025,
            "period_end": "2025-12-31",
            "tag": "ตัวเลขยังไม่อัปเดตงวดระหว่างปี (FY2025)",
        },
        "latest_reported_interim": None,
    })
    assert lines and "Latest Audited FY EPS (Diluted)" in lines[0]
    assert "$0.02" in lines[0]
    assert "ตัวเลขยังไม่อัปเดตงวดระหว่างปี (FY2025)" in lines[0]
