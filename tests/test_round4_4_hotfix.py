"""Round 4.4 tests — share-base sanity gate & strict TTM completeness."""

from __future__ import annotations

from datetime import date

from src.calc_engine import _cadence_ttm_entry
from src.canonical import CanonicalFact, compute_ttm, unit_basis_for
from src import ingestor


def _fact(line_item, value, period_type, start, end, *, source=None, status="ACTIVE"):
    start_d = date.fromisoformat(start) if start else None
    end_d = date.fromisoformat(end)
    return CanonicalFact(
        ticker="TEST", filing_id=1, statement_type="IS", line_item=line_item,
        period_type=period_type, period_end_date=end_d,
        period_start_date=start_d,
        duration_days=(end_d - start_d).days + 1 if start_d else None,
        fiscal_year=end_d.year,
        fiscal_period="FY" if period_type == "Y" else period_type,
        unit_basis=unit_basis_for(line_item), raw_value_local=value,
        value_local=value,
        de_cumulation="FY_DIRECT" if period_type == "Y" else "DIRECT_QUARTER",
        fx_to_usd=1.0, value_usd=value, reporting_currency="USD",
        source_taxonomy="custom", source_tag=source, source=source, status=status,
    )


def _row(period_type, start, end, value, *, source=None, status="ACTIVE"):
    return {
        "period_type": period_type,
        "period_start_date": date.fromisoformat(start),
        "period_end_date": date.fromisoformat(end),
        "value_usd": value,
        "status": status,
        "remark": None,
        "source": source,
    }


def test_per_metric_q_window_with_one_null_falls_back_not_quarters():
    facts = [
        _fact("revenue", 1000.0, "Y", "2025-01-01", "2025-12-31", source="SEC_20F"),
        _fact("revenue", 100.0, "Q", "2026-01-01", "2026-03-31"),
        _fact("revenue", None, "Q", "2026-04-01", "2026-06-30"),
        _fact("revenue", 120.0, "Q", "2026-07-01", "2026-09-30"),
        _fact("revenue", 130.0, "Q", "2026-10-01", "2026-12-31"),
    ]
    ttm = compute_ttm(facts)["revenue"]
    assert ttm.method == "FY_PROXY"
    assert ttm.value == 1000.0

    rows = [
        _row("Y", "2025-01-01", "2025-12-31", 1000.0, source="SEC_20F"),
        _row("Q", "2026-01-01", "2026-03-31", 100.0),
        _row("Q", "2026-04-01", "2026-06-30", None),
        _row("Q", "2026-07-01", "2026-09-30", 120.0),
        _row("Q", "2026-10-01", "2026-12-31", 130.0),
    ]
    entry = _cadence_ttm_entry(rows, line_item="revenue")
    assert entry["method"] == "FY_PROXY"
    assert entry["value"] == 1000.0


def test_per_metric_half_window_with_one_null_falls_back_not_halves():
    facts = [
        _fact("revenue", 1000.0, "Y", "2025-01-01", "2025-12-31", source="SEC_20F"),
        _fact("revenue", 500.0, "H", "2026-01-01", "2026-06-30"),
        _fact("revenue", None, "H", "2026-07-01", "2026-12-31"),
    ]
    ttm = compute_ttm(facts)["revenue"]
    assert ttm.method == "FY_PROXY"
    assert ttm.value == 1000.0
    rows = [
        _row("Y", "2025-01-01", "2025-12-31", 1000.0, source="SEC_20F"),
        _row("H", "2026-01-01", "2026-06-30", 500.0),
        _row("H", "2026-07-01", "2026-12-31", None),
    ]
    entry = _cadence_ttm_entry(rows, line_item="revenue")
    assert entry["method"] == "FY_PROXY"
    assert entry["value"] == 1000.0


def test_ttm_revenue_scale_guard_against_sec20f_fy():
    facts = [
        _fact("revenue", 1000.0, "Y", "2025-01-01", "2025-12-31", source="SEC_20F"),
        _fact("revenue", 100.0, "Q", "2025-10-01", "2025-12-31"),
        _fact("revenue", 100.0, "Q", "2026-01-01", "2026-03-31"),
        _fact("revenue", 100.0, "Q", "2026-04-01", "2026-06-30"),
        _fact("revenue", 100.0, "Q", "2026-07-01", "2026-09-30"),
    ]
    ttm = compute_ttm(facts)["revenue"]
    assert ttm.method == "FY_PROXY"
    assert ttm.value == 1000.0
    assert ttm.period_end_date == date(2025, 12, 31)
    assert "TTM_FY_SCALE_REJECTED" in ttm.flags

    rows = [
        _row("Y", "2025-01-01", "2025-12-31", 1000.0, source="SEC_20F"),
        _row("Q", "2025-10-01", "2025-12-31", 100.0),
        _row("Q", "2026-01-01", "2026-03-31", 100.0),
        _row("Q", "2026-04-01", "2026-06-30", 100.0),
        _row("Q", "2026-07-01", "2026-09-30", 100.0),
    ]
    entry = _cadence_ttm_entry(rows, line_item="revenue")
    assert entry["method"] == "FY_PROXY"
    assert entry["value"] == 1000.0


def test_ttm_window_must_end_at_latest_flow_anchor():
    facts = [
        _fact("revenue", 1000.0, "Y", "2025-01-01", "2025-12-31", source="SEC_20F"),
        _fact("revenue", 100.0, "Q", "2025-10-01", "2025-12-31"),
        _fact("revenue", 110.0, "Q", "2026-01-01", "2026-03-31"),
        _fact("revenue", 120.0, "Q", "2026-04-01", "2026-06-30"),
        _fact("revenue", 130.0, "Q", "2026-07-01", "2026-09-30"),
        # newer half period from another later Yahoo row
        _fact("revenue", 250.0, "H", "2026-04-01", "2026-09-30"),
    ]
    ttm = compute_ttm(facts)["revenue"]
    assert ttm.method == "FY_PROXY"
    assert ttm.value == 1000.0


def test_share_base_resolver_source_tags_and_market_cap_sanity():
    # BABA-like: SEC-derived base fails market-cap sanity -> Yahoo ADS fallback
    info = {"sharesOutstanding": 2_489_520_139.0, "marketCap": 206_381_219_840.0,
            "currentPrice": 82.9}
    res = ingestor.resolve_adr_eps_share_base(
        None, "BABA", {"adr_ratio": 8.0}, info,
        primary_shares=232_254_678.375,
        primary_source="sec_ordinary_shares_div_adr_ratio",
    )
    assert res["shares"] == 2_489_520_139.0
    assert res["source"] == "yahoo_ads"
    assert res["switched"] is True
    assert res["sanity_ratio"] < 0.5

    # Normal SEC base within 0.5x-2.0x -> unchanged, no ratio re-division
    info_ok = {"sharesOutstanding": 5_186_472_994.0, "marketCap": 1_646_238_367_744.0,
               "currentPrice": 317.41}
    res_ok = ingestor.resolve_adr_eps_share_base(
        None, "TSMX", {"adr_ratio": 5.0}, info_ok,
        primary_shares=5_186_472_994.0,
        primary_source="sec_ordinary_shares_div_adr_ratio",
    )
    assert res_ok["shares"] == 5_186_472_994.0
    assert res_ok["source"] == "sec_ordinary_shares_div_adr_ratio"
    assert res_ok["switched"] is False

    # Missing primary -> Yahoo ADS sharesOutstanding (never divide ratio)
    res_yahoo = ingestor.resolve_adr_eps_share_base(
        None, "ANY", {"adr_ratio": 8.0}, info
    )
    assert res_yahoo["shares"] == 2_489_520_139.0
    assert res_yahoo["source"] == "yahoo_ads"


def test_detect_reporting_currency_from_dominant_xbrl_facts():
    records = [
        {"numeric_value": 100.0 + i, "currency": "USD", "is_dimensioned": False}
        for i in range(40)
    ] + [{"numeric_value": 1.0, "currency": "BRL", "is_dimensioned": False}]
    assert ingestor._detect_reporting_currency_from_df(records, "BRL") == "USD"
    records_matching = [
        {"numeric_value": 100.0 + i, "currency": "TWD", "is_dimensioned": False}
        for i in range(40)
    ] + [{"numeric_value": 1.0, "currency": "USD", "is_dimensioned": False}]
    assert ingestor._detect_reporting_currency_from_df(records_matching, "TWD") == "TWD"
