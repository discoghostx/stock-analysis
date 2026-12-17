"""Round 4.1 hotfix tests — 4x 3M TTM window with SUPERSEDED bridge quarters."""

from __future__ import annotations

from datetime import date

from src.calc_engine import _cadence_ttm_entry
from src.canonical import CanonicalFact, compute_ttm, unit_basis_for


def _fact(
    line_item: str,
    value: float,
    *,
    period_type: str = "Q",
    period_end: str,
    period_start: str | None = None,
    statement_type: str = "IS",
    status: str = "ACTIVE",
    remark: str | None = None,
    source: str | None = None,
) -> CanonicalFact:
    end = date.fromisoformat(period_end)
    start = date.fromisoformat(period_start) if period_start else (
        None if period_type in ("I", "Y") else end
    )
    if period_type not in ("I", "Y") and start is None:
        start = date(end.year, end.month - 2, 1)
    return CanonicalFact(
        ticker="TEST",
        filing_id=1,
        statement_type=statement_type,
        line_item=line_item,
        period_type=period_type,
        period_end_date=end,
        period_start_date=start,
        duration_days=(end - start).days + 1 if start else None,
        fiscal_year=end.year,
        fiscal_period="FY" if period_type == "Y" else "Q",
        unit_basis=unit_basis_for(line_item),
        raw_value_local=value,
        value_local=value,
        de_cumulation="FY_DIRECT" if period_type == "Y" else "DIRECT_QUARTER",
        fx_to_usd=1.0,
        value_usd=value,
        reporting_currency="USD",
        source_taxonomy="custom",
        source_tag=source,
        source=source,
        status=status,
        remark=remark,
    )


def test_canonical_ttm_direct_4q_includes_superseded_boundary():
    facts = [
        _fact("revenue", 1000.0, period_type="Y", period_end="2025-12-31",
              period_start="2025-01-01", source="SEC_20F"),
        _fact("revenue", 280.0, period_end="2025-09-30", period_start="2025-07-01",
              status="SUPERSEDED", remark="Yahoo Quarterly", source="YAHOO_Q"),
        _fact("revenue", 300.0, period_end="2025-12-31", period_start="2025-10-01",
              status="SUPERSEDED", remark="Yahoo Quarterly", source="YAHOO_Q"),
        _fact("revenue", 200.0, period_end="2026-03-31", period_start="2026-01-01",
              source="SEC_6K"),
        _fact("revenue", 250.0, period_end="2026-06-30", period_start="2026-04-01",
              source="SEC_6K"),
        _fact("revenue", 300.0, period_end="2026-09-30", period_start="2026-07-01",
              source="SEC_6K", remark="SEC 6-K + Yahoo OCF"),
    ]
    ttm = compute_ttm(facts)["revenue"]
    assert ttm.method == "QUARTERS"
    assert ttm.value == 1050.0
    assert ttm.period_end_date == date(2026, 9, 30)
    assert ttm.period_basis == "TTM"
    assert ttm.is_proxy is False
    assert ttm.remark == "SEC 6-K + Yahoo OCF"


def test_canonical_ttm_priority_ytd_bridge_when_no_4q():
    facts = [
        _fact("revenue", 1000.0, period_type="Y", period_end="2025-12-31",
              period_start="2025-01-01", source="SEC_20F"),
        _fact("revenue", 100.0, period_end="2025-03-31", period_start="2025-01-01",
              status="SUPERSEDED", source="YAHOO_Q"),
        _fact("revenue", 120.0, period_end="2026-03-31", period_start="2026-01-01",
              source="SEC_6K", remark="SEC 6-K + Yahoo OCF"),
    ]
    ttm = compute_ttm(facts)["revenue"]
    assert ttm.method == "YTD"
    assert ttm.value == 1020.0
    assert ttm.period_basis == "TTM"
    assert ttm.is_proxy is False
    assert ttm.remark == "SEC 6-K + Yahoo OCF"


def test_canonical_ttm_fy_proxy_last_resort():
    facts = [
        _fact("revenue", 1000.0, period_type="Y", period_end="2025-12-31",
              period_start="2025-01-01", source="SEC_20F"),
    ]
    ttm = compute_ttm(facts)["revenue"]
    assert ttm.method == "FY_PROXY"
    assert ttm.period_basis == "FY_PROXY"
    assert ttm.is_proxy is True


def test_cadence_db_entry_uses_superseded_q4_bridge_and_active_remark():
    rows = [
        {"period_type": "Y", "period_start_date": date(2025, 1, 1),
         "period_end_date": date(2025, 12, 31), "value_usd": 1000.0,
         "status": "ACTIVE", "remark": None, "source": "SEC_20F"},
        {"period_type": "Q", "period_start_date": date(2025, 10, 1),
         "period_end_date": date(2025, 12, 31), "value_usd": 300.0,
         "status": "SUPERSEDED", "remark": "Yahoo Quarterly", "source": "YAHOO_Q"},
        {"period_type": "Q", "period_start_date": date(2026, 1, 1),
         "period_end_date": date(2026, 3, 31), "value_usd": 200.0,
         "status": "ACTIVE", "remark": None, "source": "SEC_6K"},
        {"period_type": "Q", "period_start_date": date(2026, 4, 1),
         "period_end_date": date(2026, 6, 30), "value_usd": 250.0,
         "status": "ACTIVE", "remark": None, "source": "SEC_6K"},
        {"period_type": "Q", "period_start_date": date(2026, 7, 1),
         "period_end_date": date(2026, 9, 30), "value_usd": 300.0,
         "status": "ACTIVE", "remark": "SEC 6-K + Yahoo OCF", "source": "SEC_6K"},
    ]
    entry = _cadence_ttm_entry(rows)
    assert entry["method"] == "QUARTERS"
    assert entry["value"] == 1050.0
    assert entry["period_basis"] == "TTM"
    assert entry["is_proxy"] is False
    assert entry["period_end"] == "2026-09-30"
    assert entry["remark"] == "SEC 6-K + Yahoo OCF"


def test_cadence_db_entry_fy_proxy_marks_proxy():
    rows = [
        {"period_type": "Y", "period_start_date": date(2025, 1, 1),
         "period_end_date": date(2025, 12, 31), "value_usd": 1000.0,
         "status": "ACTIVE", "remark": None, "source": "SEC_20F"},
        {"period_type": "Q", "period_start_date": date(2026, 1, 1),
         "period_end_date": date(2026, 3, 31), "value_usd": 200.0,
         "status": "ACTIVE", "remark": None, "source": "SEC_6K"},
    ]
    entry = _cadence_ttm_entry(rows)
    assert entry["method"] == "FY_PROXY"
    assert entry["period_basis"] == "FY_PROXY"
    assert entry["is_proxy"] is True
