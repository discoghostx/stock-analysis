"""Round 4.6c tests — core vs secondary UI status and revenue-only Gate 4."""

from __future__ import annotations

import sqlite3

from src import app
from src.calc_engine import (
    CORE_TTM_METRICS,
    SECONDARY_TTM_METRICS,
    classify_core_ttm_status,
)
from src import ingestor


def _metrics(core_statuses, secondary=None):
    out = {}
    for name, status in zip(CORE_TTM_METRICS, core_statuses):
        out[name] = {
            "status": status,
            "ttm_method": "QUARTERS" if status == "OK" else "FY_PROXY",
            "ttm_period_end": "2026-09-30",
            "period_end": "2026-09-30",
        }
    for name, status in (secondary or {}).items():
        out[name] = {
            "status": status,
            "ttm_method": "FY_PROXY" if status == "DEGRADED" else "QUARTERS",
            "ttm_period_end": "2025-12-31",
            "period_end": "2025-12-31",
        }
    return out


def test_core_ttm_status_ignores_secondary_degraded_lines():
    status_map = _metrics(
        ["OK", "OK", "OK"],
        {"ttm_operating_income": "DEGRADED", "ttm_fcf": "DEGRADED",
         "interest_coverage": "DEGRADED"},
    )
    result = classify_core_ttm_status(status_map)
    assert result["status"] == "OK"
    assert result["core_degraded"] == []
    assert "ttm_operating_income" in result["secondary_degraded"]
    assert "ttm_fcf" in result["secondary_degraded"]
    assert "interest_coverage" in result["secondary_degraded"]
    assert "ttm_operating_income" in SECONDARY_TTM_METRICS


def test_core_ttm_status_degraded_only_when_core_metric_degraded():
    status_map = _metrics(["OK", "DEGRADED", "OK"],
                          {"ttm_fcf": "DEGRADED"})
    result = classify_core_ttm_status(status_map)
    assert result["status"] == "DEGRADED"
    assert result["core_degraded"] == ["ttm_net_income"]
    assert result["secondary_degraded"] == ["ttm_fcf"]


def test_core_ttm_status_na_when_core_incomplete_but_not_degraded():
    status_map = _metrics(["NA", "OK", "OK"], {"ttm_fcf": "DEGRADED"})
    result = classify_core_ttm_status(status_map)
    assert result["status"] == "NA"
    assert result["core_degraded"] == []
    assert result["core_not_ok"] == ["ttm_revenue"]


def test_split_fallback_reason_lines_primary_core_vs_secondary_expander():
    status_map = _metrics(
        ["OK", "OK", "OK"],
        {"ttm_operating_income": "DEGRADED", "ttm_fcf": "DEGRADED",
         "interest_coverage": "DEGRADED"},
    )
    primary, secondary = app.split_fallback_reason_lines(status_map)
    assert primary == []
    assert len(secondary) == 3
    assert any("Operating Income" in line for line in secondary)
    assert any("Free Cash Flow" in line for line in secondary)
    assert any("Interest Coverage" in line for line in secondary)

    core_degraded = _metrics(
        ["OK", "OK", "DEGRADED"],
        {"ttm_operating_income": "DEGRADED"},
    )
    core_degraded["ttm_eps_diluted"]["fallback_message"] = (
        "ขาดข้อมูล: Diluted EPS งวด Q2 (มี 3/4 ไตรมาส)"
    )
    primary2, secondary2 = app.split_fallback_reason_lines(core_degraded)
    assert primary2 == ["ขาดข้อมูล: Diluted EPS งวด Q2 (มี 3/4 ไตรมาส)"]
    assert len(secondary2) == 1
    assert "Operating Income" in secondary2[0]


def test_gate4_scale_checks_revenue_only_and_ignores_net_income_swings():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE canonical_financials (ticker TEXT, statement_type TEXT,"
        " line_item TEXT, period_type TEXT, period_end_date TEXT, value_usd REAL)"
    )
    conn.execute(
        "INSERT INTO canonical_financials VALUES"
        " ('TEST','IS','revenue','Y','2025-12-31',100.0),"
        " ('TEST','IS','net_income','Y','2025-12-31',10.0),"
        " ('TEST','CF','ocf','Y','2025-12-31',40.0)"
    )
    base_record = {
        "usd": {"revenue": 25.0, "net_income": 500.0, "ocf": 1000.0},
        "period_start": "2026-01-01", "period_end": "2026-03-31",
    }
    ok, bad = ingestor._gate4_candidate_scale_ok(conn, "TEST", base_record)
    assert ok is True and bad is None
    bad_revenue = {
        "usd": {"revenue": 300.0, "net_income": 500.0, "ocf": 1000.0},
        "period_start": "2026-01-01", "period_end": "2026-03-31",
    }
    ok, bad = ingestor._gate4_candidate_scale_ok(conn, "TEST", bad_revenue)
    assert ok is False and bad == "revenue"
    conn.close()


def test_secondary_only_degraded_company_shows_primary_ok_badge():
    badges = app.load_data_quality_badges("LLY")
    assert any("สถานะหลัก: OK" in badge for badge in badges), badges
    assert not any(
        "DEGRADED" in badge and "สถานะหลัก" not in badge for badge in badges
    ), badges
    info = app.load_ticker_badges("LLY") or {}
    assert info.get("company_primary_status") == "OK"
    assert info.get("core_ttm_status", {}).get("status") == "OK"
    assert info.get("core_ttm_status", {}).get("secondary_degraded")
