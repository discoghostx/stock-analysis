"""Round 4.3 structural fixes tests (routing, ratio, 6M, horizon, FYE sync)."""

from __future__ import annotations

import sqlite3
from datetime import date
from types import SimpleNamespace

import pytest

from src import ingestor
from src.calc_engine import _cadence_ttm_entry
from src.canonical import (
    CanonicalFact,
    RawFact,
    classify_duration,
    compute_ttm,
    fy_proxy_within_horizon,
    unit_basis_for,
)
from src.database import init_db


class _FakeEdgar:
    def __init__(self, forms, *, is_foreign=False, cik="0000000001"):
        self.forms = set(forms)
        self.is_foreign = is_foreign
        self.cik = cik


def test_security_classification_routes_20f_and_quote_type_adr():
    assert ingestor._classify_security_type(
        _FakeEdgar({"20-F", "6-K"}, is_foreign=False), {"quoteType": "EQUITY"}
    ) == ("ADR", "sec_submissions_20f")
    assert ingestor._classify_security_type(
        _FakeEdgar({"40-F", "6-K"}, is_foreign=False), {"quoteType": "EQUITY"}
    ) == ("ADR", "sec_submissions_20f")
    assert ingestor._classify_security_type(
        _FakeEdgar({"10-K", "10-Q"}, is_foreign=False), {"quoteType": "EQUITY"}
    ) == ("US", "sec_submissions_10k")
    # quoteType ADR always routes to ADR even if form history lacks 20-F.
    assert ingestor._classify_security_type(
        _FakeEdgar({"10-K", "8-K"}, is_foreign=False), {"quoteType": "ADR"}
    ) == ("ADR", "yf_quote_type")


def test_adr_ratio_autonomous_inference_standard_and_market_cap():
    raw = [RawFact(
        statement_type="BS", line_item="ordinary_shares_number",
        period_end_date=date(2025, 12, 31), value=5_000_000_000.0,
        source_tag="EntityCommonStockSharesOutstanding",
        source_taxonomy="dei", form_type="20-F", unit_basis="shares",
    )]
    ratio, source = ingestor.infer_adr_ratio_from_fundamentals(
        raw, {"sharesOutstanding": 1_000_000_000}
    )
    assert ratio == 5.0
    assert source == "inferred_yahoo_shares"
    ratio_mc, source_mc = ingestor.infer_adr_ratio_from_fundamentals(
        raw, {"sharesOutstanding": None, "marketCap": 100e9, "currentPrice": 100.0}
    )
    assert ratio_mc == 5.0
    assert source_mc == "inferred_market_cap_price"
    bad_ratio, bad_source = ingestor.infer_adr_ratio_from_fundamentals(
        raw, {"sharesOutstanding": 5_000_000_000 / 3.3}
    )
    assert bad_ratio is None and bad_source is None


def _fact(line_item, value, period_type, start, end, *, status="ACTIVE", remark=None):
    start_d = date.fromisoformat(start) if start else None
    end_d = date.fromisoformat(end)
    return CanonicalFact(
        ticker="TEST", filing_id=1, statement_type="IS", line_item=line_item,
        period_type=period_type, period_end_date=end_d,
        period_start_date=start_d,
        duration_days=(end_d - start_d).days + 1 if start_d else None,
        fiscal_year=end_d.year, fiscal_period="FY" if period_type == "Y" else period_type,
        unit_basis=unit_basis_for(line_item), raw_value_local=value,
        value_local=value, de_cumulation="FY_DIRECT" if period_type == "Y" else "DIRECT_QUARTER",
        fx_to_usd=1.0, value_usd=value, reporting_currency="USD",
        source_taxonomy="custom", source_tag=None, status=status, remark=remark,
    )


def test_semiannual_duration_and_ttm_halves_with_superseded_bridge():
    assert classify_duration(91) == "Q"
    assert classify_duration(182) == "H"
    assert classify_duration(205) == "H"
    facts = [
        _fact("revenue", 1000.0, "Y", "2025-01-01", "2025-12-31"),
        _fact("revenue", 480.0, "H", "2025-01-01", "2025-06-30", status="SUPERSEDED"),
        _fact("revenue", 520.0, "H", "2025-07-01", "2025-12-31", status="SUPERSEDED"),
        _fact("revenue", 510.0, "H", "2026-01-01", "2026-06-30", remark="Yahoo Quarterly"),
        _fact("revenue", 540.0, "H", "2026-07-01", "2026-12-31", remark="Yahoo Quarterly"),
    ]
    ttm = compute_ttm(facts)["revenue"]
    assert ttm.method == "HALVES"
    assert ttm.value == 1050.0
    assert ttm.period_end_date == date(2026, 12, 31)
    assert ttm.period_basis == "TTM"
    assert ttm.remark == "Yahoo Quarterly"
    rows = [
        {"period_type": "H", "period_start_date": date(2025, 1, 1),
         "period_end_date": date(2025, 6, 30), "value_usd": 480.0,
         "status": "SUPERSEDED", "remark": None},
        {"period_type": "H", "period_start_date": date(2025, 7, 1),
         "period_end_date": date(2025, 12, 31), "value_usd": 520.0,
         "status": "SUPERSEDED", "remark": None},
        {"period_type": "H", "period_start_date": date(2026, 1, 1),
         "period_end_date": date(2026, 6, 30), "value_usd": 510.0,
         "status": "ACTIVE", "remark": "Yahoo Quarterly"},
        {"period_type": "H", "period_start_date": date(2026, 7, 1),
         "period_end_date": date(2026, 12, 31), "value_usd": 540.0,
         "status": "ACTIVE", "remark": "Yahoo Quarterly"},
    ]
    entry = _cadence_ttm_entry(rows)
    assert entry["method"] == "HALVES"
    assert entry["value"] == 1050.0
    assert entry["period_basis"] == "TTM"


def test_gate4_twelve_month_supports_2x6m():
    periods = [
        (date(2025, 1, 1), date(2025, 6, 30), "H"),
        (date(2025, 7, 1), date(2025, 12, 31), "H"),
    ]
    assert ingestor.gate4_twelve_month_complete(periods) is True
    bad = [
        (date(2025, 1, 1), date(2025, 6, 30), "H"),
        (date(2026, 1, 1), date(2026, 6, 30), "H"),
    ]
    assert ingestor.gate4_twelve_month_complete(bad) is False


def test_fy_proxy_recency_horizon_18_to_24_months():
    facts = [
        _fact("revenue", 90.0, "Q", "2025-10-01", "2025-12-31"),
        _fact("revenue", 95.0, "Q", "2026-01-01", "2026-03-31"),
        _fact("revenue", 98.0, "Q", "2026-04-01", "2026-06-30"),
        _fact("revenue", 100.0, "Q", "2026-07-01", "2026-09-30"),
        _fact("fcf", 50.0, "Y", "2020-01-01", "2020-12-31"),
    ]
    ttm = compute_ttm(facts)
    assert ttm["revenue"].method == "QUARTERS"
    # FY 2020 is stale relative to latest flow 2026-09-30 -> NA
    assert ttm["fcf"].method == "NA"
    assert ttm["fcf"].value is None
    assert "FY_PROXY_STALE" in ttm["fcf"].flags
    assert fy_proxy_within_horizon(date(2024, 12, 31), date(2026, 9, 30)) is True
    assert fy_proxy_within_horizon(date(2024, 12, 31), date(2027, 3, 31)) is False
    rows = [
        {"period_type": "Y", "period_start_date": date(2020, 1, 1),
         "period_end_date": date(2020, 12, 31), "value_usd": 50.0,
         "status": "ACTIVE", "remark": None},
    ]
    entry = _cadence_ttm_entry(rows, latest_flow_end=date(2026, 9, 30))
    assert entry["method"] == "NA" and entry["value"] is None


def test_fye_sync_backfills_null_company_column(tmp_path):
    db_path = tmp_path / "fye.db"
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "INSERT INTO companies (ticker, cik, company_name, security_type,"
            " reporting_currency, fiscal_year_end) VALUES"
            " ('BABA', '0000000001', 'BABA', 'ADR', 'CNY', NULL)"
        )
        conn.commit()
        row = conn.execute("SELECT * FROM companies WHERE ticker='BABA'").fetchone()
        cols = [d[0] for d in conn.execute("SELECT * FROM companies WHERE 1=0").description]
        company = dict(zip(cols, row))
        assert ingestor._sync_company_fye_from_adr_state(
            conn, "BABA", company, "03-31"
        )
        conn.commit()
        value = conn.execute(
            "SELECT fiscal_year_end, fiscal_year_end_source FROM companies WHERE ticker='BABA'"
        ).fetchone()
        assert value == ("03-31", "adr_sync_state")
        assert company["fiscal_year_end"] == "03-31"
    finally:
        conn.close()


def test_6k_html_semiannual_table_parses_as_h():
    html = """
    <table>
      <tr><th>SIX MONTHS ENDED JUNE 30, 2025</th><th></th></tr>
      <tr><td>Revenue</td><td>100</td></tr>
      <tr><td>Cost of revenue</td><td>60</td></tr>
      <tr><td>Gross profit</td><td>40</td></tr>
    </table>
    """
    facts = ingestor._parse_6k_statement_html(
        html, period_end=date(2025, 6, 30), currency="USD",
        form_type="6-K", accession="ACC-1", filed=date(2025, 7, 15),
        local_index=1,
    )
    assert facts, "semiannual table should parse"
    revenue = next(f for f in facts if f.line_item == "revenue")
    assert revenue.period_start_date == date(2025, 1, 1)
    assert 150 <= (revenue.period_end_date - revenue.period_start_date).days + 1 <= 220


def test_gate4_scale_compares_usd_not_local():
    db_path = None
    # Pure helper check: local revenue is 100x; USD after FX is 3.0.
    record = {
        "local": {"revenue": 100.0}, "usd": {"revenue": 3.0},
        "period_start": date(2026, 1, 1), "period_end": date(2026, 3, 31),
    }
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE canonical_financials (ticker TEXT, statement_type TEXT,"
        " line_item TEXT, period_type TEXT, period_end_date TEXT, value_usd REAL)"
    )
    conn.execute(
        "INSERT INTO canonical_financials VALUES"
        " ('TEST','IS','revenue','Y','2025-12-31',12.0)"
    )
    ok, bad = ingestor._gate4_candidate_scale_ok(conn, "TEST", record)
    conn.close()
    assert ok is True and bad is None
