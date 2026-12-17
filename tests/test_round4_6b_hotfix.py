"""Round 4.6b tests — concise human-readable TTM fallback reasons."""

from __future__ import annotations

from datetime import date

from src import app
from src.calc_engine import (
    FALLBACK_REASON_ADVICE,
    FALLBACK_REASON_HALVES,
    FALLBACK_REASON_SCALE,
    build_fallback_reason,
)
from src.canonical import CanonicalFact, unit_basis_for


def _fact(line_item, value, period_type, start, end, *, statement_type="IS"):
    if period_type == "I":
        start_d = None
    else:
        start_d = date.fromisoformat(start) if start else None
    end_d = date.fromisoformat(end)
    return CanonicalFact(
        ticker="TEST", filing_id=1, statement_type=statement_type,
        line_item=line_item, period_type=period_type,
        period_end_date=end_d, period_start_date=start_d,
        duration_days=(end_d - start_d).days + 1 if start_d else None,
        fiscal_year=end_d.year,
        fiscal_period="FY" if period_type == "Y" else period_type,
        unit_basis=unit_basis_for(line_item), raw_value_local=value,
        value_local=value,
        de_cumulation="FY_DIRECT" if period_type == "Y" else "DIRECT_QUARTER",
        fx_to_usd=1.0, value_usd=value, reporting_currency="USD",
        source_taxonomy="custom", source_tag=None, status="ACTIVE",
    )


def _quarter_facts(*, drop_eps_q2: bool = False, eps_q2_null: bool = False):
    facts = [
        _fact("revenue", 400.0, "Y", "2025-01-01", "2025-12-31"),
        _fact("revenue", 100.0, "Q", "2026-01-01", "2026-03-31"),
        _fact("revenue", 110.0, "Q", "2026-04-01", "2026-06-30"),
        _fact("revenue", 120.0, "Q", "2026-07-01", "2026-09-30"),
        _fact("revenue", 130.0, "Q", "2026-10-01", "2026-12-31"),
        _fact("eps_diluted", 1.0, "Q", "2026-01-01", "2026-03-31"),
        _fact("eps_diluted", 3.0, "Q", "2026-07-01", "2026-09-30"),
        _fact("eps_diluted", 4.0, "Q", "2026-10-01", "2026-12-31"),
    ]
    if eps_q2_null:
        facts.append(_fact("eps_diluted", None, "Q", "2026-04-01", "2026-06-30"))
    elif not drop_eps_q2:
        facts.append(_fact("eps_diluted", 2.0, "Q", "2026-04-01", "2026-06-30"))
    return facts


def test_missing_input_reason_names_line_and_missing_quarter():
    for facts in (
        _quarter_facts(drop_eps_q2=True),
        _quarter_facts(eps_q2_null=True),
    ):
        rec = build_fallback_reason(
            "ttm_eps_diluted", "NA", "MISSING_INPUT", "NA", facts,
            ttm_period_end="2026-12-31",
        )
        assert rec is not None
        assert rec["code"] == "MISSING_INPUT"
        assert rec["reason"] == "ขาดข้อมูล: Diluted EPS งวด Q2 (มี 3/4 ไตรมาส)"
        assert rec["advice"] == FALLBACK_REASON_ADVICE
        assert rec["message"] == f"{rec['reason']} {FALLBACK_REASON_ADVICE}"
        assert rec["fallback_missing_periods"] == ["Q2"]
        assert rec["fallback_available_periods"] == 3


def test_halves_reason_when_no_quarterly_disclosure():
    facts = [
        _fact("revenue", 1000.0, "Y", "2025-01-01", "2025-12-31"),
        _fact("revenue", 500.0, "H", "2025-01-01", "2025-06-30"),
        _fact("revenue", 520.0, "H", "2026-01-01", "2026-06-30"),
        _fact("eps_diluted", 5.0, "Y", "2025-01-01", "2025-12-31"),
    ]
    rec = build_fallback_reason(
        "ttm_eps_diluted", "DEGRADED", None, "FY_PROXY", facts,
        ttm_period_end="2025-12-31",
    )
    assert rec is not None
    assert rec["code"] == "HALVES"
    assert rec["reason"] == FALLBACK_REASON_HALVES
    assert rec["message"] == f"{FALLBACK_REASON_HALVES} {FALLBACK_REASON_ADVICE}"


def test_gate4_scale_and_market_cap_errors_map_to_human_reason():
    facts = _quarter_facts()
    for errors, expected_code in (
        (["GATE4_SCALE_REJECTED:net_income"], "GATE4_SCALE_REJECTED"),
        (["MKT_CAP:EPS_SHARE_BASE"], "MKT_CAP"),
    ):
        rec = build_fallback_reason(
            "ttm_net_income", "DEGRADED", None, "FY_PROXY", facts,
            ttm_period_end="2026-12-31", gate_errors=errors,
        )
        assert rec is not None
        assert rec["code"] == expected_code
        assert rec["reason"] == FALLBACK_REASON_SCALE
        assert rec["message"] == f"{FALLBACK_REASON_SCALE} {FALLBACK_REASON_ADVICE}"


def test_ok_or_model_not_meaningful_has_no_fallback_reason():
    facts = _quarter_facts()
    assert build_fallback_reason(
        "ttm_eps_diluted", "OK", None, "QUARTERS", facts,
        ttm_period_end="2026-12-31",
    ) is None
    assert build_fallback_reason(
        "ttm_fcf", "NA", "MODEL_NOT_MEANINGFUL", "NA", facts,
        ttm_period_end="2026-12-31",
    ) is None
    # Derived ratio with no TTM method (NA/NA) does not get a 12M reason.
    assert build_fallback_reason(
        "gross_margin", "NA", "MISSING_INPUT", "NA", facts,
        ttm_period_end="2026-12-31",
    ) is None


def test_ui_badge_and_fallback_status_line_include_human_reason_and_advice():
    entry = {
        "status": "DEGRADED", "ttm_method": "FY_PROXY",
        "ttm_period_end": "2025-12-31", "period_end": "2025-12-31",
        "lag_tag": "ตัวเลขยังไม่อัปเดตงวดระหว่างปี",
        "fy_reference": {"fiscal_year": 2025},
        "fallback_code": "GATE4_SCALE_REJECTED",
        "fallback_reason": FALLBACK_REASON_SCALE,
        "fallback_advice": FALLBACK_REASON_ADVICE,
        "fallback_message": f"{FALLBACK_REASON_SCALE} {FALLBACK_REASON_ADVICE}",
    }
    badge = app.format_metric_status_badge(entry)
    assert FALLBACK_REASON_SCALE in badge
    assert FALLBACK_REASON_ADVICE in badge
    assert app.format_fallback_status_line(entry) == entry["fallback_message"]
    # Legacy entry without fallback fields keeps the old exact badge unchanged.
    assert app.format_metric_status_badge({
        "status": "DEGRADED", "ttm_method": "FY_PROXY",
        "ttm_period_end": "2025-12-31",
    }) == "DEGRADED · FY_PROXY 2025-12-31"
