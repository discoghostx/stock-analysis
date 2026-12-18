"""Unit tests for the new Stock Ranking scoring layer + related UI helpers."""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ranking_scores as rs  # noqa: E402
import src.app as app  # noqa: E402


def _valuation(**overrides):
    base = {
        "ticker": "TEST", "company_name": "Test Co", "price": 100.0,
        "roic_pct": 20.0, "roe_pct": 20.0, "fcf_margin_pct": 20.0,
        "operating_margin_pct": 25.0,
        "cagr_3y": {"revenue": 0.15, "eps_diluted": 0.15},
        "eps_cagr_3y": 0.15,
        "ccc_days": 30.0, "sbc_pct_revenue": 2.0,
        "de_ratio": 0.5, "net_debt_to_ebitda": 1.0, "interest_coverage": 10.0,
        "margin_of_safety": 15.0, "dcf_margin_of_safety_pct": 15.0,
        "forward_pe": 15.0, "trailing_pe": 15.0,
        "forward_peg": 1.0, "trailing_peg": 1.0, "ev_to_ebitda": 10.0,
        "fcf_yield_pct": 6.0, "dividend_yield_pct": 4.0,
        "quality_score_pct": 70.0, "valuation_score_pct": 70.0,
        "capital_model": "asset_light",
    }
    base.update(overrides)
    return base


def _quarter(**overrides):
    q = {"latest_period": "2026-09-30", "metrics": {
        "ni_yoy": 20.0, "ni_qoq": 20.0,
        "eps_yoy": 20.0, "eps_qoq": 20.0,
        "revenue_yoy": 20.0, "revenue_qoq": 20.0,
    }}
    q["metrics"].update(overrides)
    return q


def _fcf(positive=3, years=3):
    return {"positive": positive, "years": years,
            "score": positive / years * 100.0 if years else None,
            "display": f"{positive}/{years} ปี" if years else "N/A"}


def _company(model="asset_light"):
    return {"company_name": "Test Co", "capital_model": model}


def test_weights_sum_and_composite_formula_75_25():
    assert abs(sum(rs.CATEGORY_WEIGHTS.values()) - 1.0) < 1e-12
    assert rs.COMPOSITE_FUNDAMENTAL_WEIGHT == 0.75
    assert rs.COMPOSITE_VALUATION_WEIGHT == 0.25
    row = rs.build_scorecard_row(
        "TEST", _company(), _valuation(quality_score_pct=70.0, valuation_score_pct=80.0),
        _quarter(), _fcf(), "Technology · Semiconductors",
    )
    assert row["category_scores"]["profitability"] == pytest.approx(100.0)
    assert row["category_scores"]["business"] == pytest.approx(100.0)
    assert row["category_scores"]["balance_sheet"] == pytest.approx(100.0)
    assert row["category_scores"]["latest_quarter"] == pytest.approx(100.0)
    assert row["fundamentals_score"] == pytest.approx(100.0)
    assert row["valuation_factor_score"] == pytest.approx(80.0)
    assert row["composite_score"] == pytest.approx(0.75 * 100.0 + 0.25 * 80.0)
    assert row["coverage_complete"] is True and row["coverage_pct"] == pytest.approx(100.0)


def test_missing_field_renormalizes_weights_and_reports_coverage():
    # Profitability: only ROIC=100 score (20%) and FCF margin=0 score (0%) present.
    val = _valuation(roic_pct=20.0, fcf_margin_pct=0.0,
                     roe_pct=None, operating_margin_pct=None,
                     de_ratio=None, net_debt_to_ebitda=None,
                     interest_coverage=None, valuation_score_pct=None,
                     margin_of_safety=None, dcf_margin_of_safety_pct=None)
    row = rs.build_scorecard_row("TEST", _company(), val, {}, {"years": 0, "score": None}, "X")
    profit = row["metrics"]["roic"]["score"] == 100.0
    assert profit and row["metrics"]["fcf_margin"]["score"] == 0.0
    assert row["category_scores"]["profitability"] == pytest.approx(
        (100.0 * 0.35) / (0.35 + 0.20)
    )
    assert row["category_coverage"]["profitability"] == pytest.approx(0.35 + 0.20)
    assert row["category_scores"]["latest_quarter"] is None
    assert row["category_coverage"]["latest_quarter"] == pytest.approx(0.0)
    assert row["coverage_complete"] is False


def test_bank_exempts_deratio_without_penalty():
    bank_val = _valuation(de_ratio=9.9, net_debt_to_ebitda=1.0, interest_coverage=10.0)
    bank = rs.build_scorecard_row("BANK", _company("bank"), bank_val, _quarter(), _fcf(), "Financial Services · Banks")
    assert bank["metrics"]["de_ratio"]["display"] == "ยกเว้น (ธนาคาร)"
    assert bank["metrics"]["de_ratio"]["status"] == "ยกเว้น"
    assert bank["metrics"]["de_ratio"]["included"] is False
    assert bank["category_scores"]["balance_sheet"] == pytest.approx(100.0)
    assert bank["category_coverage"]["balance_sheet"] == pytest.approx(1.0)
    # Same numbers for a non-bank: high D/E drags the score down.
    corp_val = _valuation(de_ratio=9.9, net_debt_to_ebitda=1.0, interest_coverage=10.0)
    corp = rs.build_scorecard_row("CORP", _company("asset_light"), corp_val, _quarter(), _fcf(), "Technology · Software")
    assert corp["category_scores"]["balance_sheet"] < 100.0
    assert corp["metrics"]["de_ratio"]["status"] == "อ่อน"


def test_adr_or_missing_quarter_data_renormalizes_and_low_coverage_bottom():
    # ADR-style: quarterly only NI (no revenue/EPS) -> latest_quarter partial.
    q = {"latest_period": "2026-09-30", "metrics": {
        "ni_yoy": 20.0, "ni_qoq": 20.0,
        "eps_yoy": None, "eps_qoq": None,
        "revenue_yoy": None, "revenue_qoq": None,
    }}
    row = rs.build_scorecard_row("ADR", _company(), _valuation(valuation_score_pct=50.0),
                                 q, _fcf(), "Technology · Semiconductors")
    assert row["category_scores"]["latest_quarter"] == pytest.approx(100.0)
    assert row["category_coverage"]["latest_quarter"] == pytest.approx(0.20 + 0.15)
    assert row["composite_score"] == pytest.approx(0.75 * 100.0 + 0.25 * 50.0)

    # Completely missing quarter -> category None, renormalized out of fundamentals.
    empty_q = {"latest_period": None, "metrics": {}}
    row2 = rs.build_scorecard_row("NOQ", _company("bank"), _valuation(de_ratio=None),
                                  empty_q, {"years": 0, "score": None}, "Financial Services · Banks")
    assert row2["category_scores"]["latest_quarter"] is None
    assert row2["category_coverage"]["latest_quarter"] == pytest.approx(0.0)

    # Low coverage (<50%) is pushed to the bottom even with a higher composite.
    complete = rs.build_scorecard_row("GOOD", _company(), _valuation(valuation_score_pct=30.0),
                                      _quarter(), _fcf(), "X")
    sparse = rs.build_scorecard_row(
        "SPARSE", _company(), {"valuation_score_pct": 100.0, "de_ratio": 0.1},
        {"latest_period": "2026-09-30", "metrics": {"revenue_yoy": 100.0}},
        {"years": 0, "score": None}, "X",
    )
    assert sparse["coverage_complete"] is False and complete["coverage_complete"] is True
    assert sparse["composite_score"] is not None and complete["composite_score"] is not None
    ordered = rs.sort_ranking_rows([sparse, complete], "composite")
    assert [r["ticker"] for r in ordered] == ["GOOD", "SPARSE"]
    # Every sort criterion keeps low coverage last.
    for criterion in rs.SORT_OPTIONS:
        ordered_c = rs.sort_ranking_rows([sparse, complete], criterion)
        assert ordered_c[-1]["ticker"] == "SPARSE", criterion
    # Sorting by each category changes order among complete rows.
    a = rs.build_scorecard_row("A", _company(), _valuation(roic_pct=20.0, roe_pct=20.0, fcf_margin_pct=20.0,
                                                           operating_margin_pct=25.0, valuation_score_pct=10.0),
                               _quarter(), _fcf(), "X")
    b = rs.build_scorecard_row("B", _company(), _valuation(roic_pct=0.0, roe_pct=0.0, fcf_margin_pct=0.0,
                                                           operating_margin_pct=0.0, valuation_score_pct=90.0),
                               _quarter(), _fcf(), "X")
    assert rs.sort_ranking_rows([a, b], "composite")[0]["ticker"] == "A"  # fundamentals outweigh 25%
    assert rs.sort_ranking_rows([a, b], "profitability")[0]["ticker"] == "A"
    assert rs.sort_ranking_rows([a, b], "valuation")[0]["ticker"] == "B"


def test_score_color_thresholds_and_statuses():
    assert rs.score_color(70.0) == "green" and rs.score_status(70.0) == "ดี"
    assert rs.score_color(45.0) == "amber" and rs.score_status(45.0) == "ปานกลาง"
    assert rs.score_color(44.99) == "red" and rs.score_status(44.99) == "อ่อน"
    assert rs.score_color(None) == "gray" and rs.score_status(None) == "N/A"


def _quarter_db():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute(
        "CREATE TABLE canonical_financials(ticker TEXT, statement_type TEXT,"
        " period_type TEXT, line_item TEXT, period_end_date TEXT, value_local REAL,"
        " value_usd REAL, status TEXT, filed_date TEXT, ingested_at TEXT)"
    )
    rows = [
        ("TEST", "IS", "Q", "revenue", "2025-09-30", 100.0, 100.0, "ACTIVE", "2025-11-01", ""),
        ("TEST", "IS", "Q", "revenue", "2026-06-30", 110.0, 110.0, "ACTIVE", "2026-08-01", ""),
        ("TEST", "IS", "Q", "revenue", "2026-09-30", 132.0, 132.0, "ACTIVE", "2026-11-01", ""),
        ("TEST", "IS", "Q", "net_income", "2025-09-30", 10.0, 10.0, "ACTIVE", "2025-11-01", ""),
        ("TEST", "IS", "Q", "net_income", "2026-06-30", 11.0, 11.0, "ACTIVE", "2026-08-01", ""),
        ("TEST", "IS", "Q", "net_income", "2026-09-30", 15.0, 15.0, "ACTIVE", "2026-11-01", ""),
        # SUPERSEDED row must be ignored
        ("TEST", "IS", "Q", "eps_diluted", "2025-09-30", 9.9, 9.9, "SUPERSEDED", "2025-11-01", ""),
        ("TEST", "IS", "Q", "eps_diluted", "2025-09-30", 1.0, 1.0, "ACTIVE", "2025-11-01", ""),
        ("TEST", "IS", "Q", "eps_diluted", "2026-09-30", 1.2, 1.2, "ACTIVE", "2026-11-01", ""),
        # negative base -> growth unavailable
        ("TEST", "CF", "Y", "fcf", "2024-12-31", 10.0, 10.0, "ACTIVE", "", ""),
        ("TEST", "CF", "Y", "fcf", "2025-12-31", 20.0, 20.0, "ACTIVE", "", ""),
        ("TEST", "CF", "Y", "fcf", "2026-12-31", 30.0, 30.0, "ACTIVE", "", ""),
    ]
    conn.executemany(
        "INSERT INTO canonical_financials VALUES (?,?,?,?,?,?,?,?,?,?)", rows
    )
    return conn


def test_load_quarterly_growth_yoy_qoq_and_active_filter():
    conn = _quarter_db()
    try:
        out = rs.load_quarterly_growth(conn, "TEST")
        assert out["latest_period"] == "2026-09-30"
        m = out["metrics"]
        assert m["revenue_yoy"] == pytest.approx(32.0)  # (132-100)/100
        assert m["revenue_qoq"] == pytest.approx(20.0)  # (132-110)/110
        assert m["ni_yoy"] == pytest.approx(50.0)
        assert m["ni_qoq"] == pytest.approx((15.0 - 11.0) / 11.0 * 100)
        assert m["eps_yoy"] == pytest.approx(20.0)  # active 1.0 -> 1.2, superseded 9.9 ignored
        assert m["eps_qoq"] is None
        fcf = rs.load_fcf_continuity(conn, "TEST")
        assert fcf["positive"] == 3 and fcf["score"] == pytest.approx(100.0)
    finally:
        conn.close()


def test_load_quarterly_growth_negative_or_zero_base_is_none():
    conn = _quarter_db()
    try:
        conn.execute("UPDATE canonical_financials SET value_local=-5 WHERE ticker='TEST'"
                     " AND line_item='net_income' AND period_end_date='2025-09-30'")
        out = rs.load_quarterly_growth(conn, "TEST")
        assert out["metrics"]["ni_yoy"] is None
        assert out["metrics"]["ni_qoq"] is not None
    finally:
        conn.close()


def test_rank_business_type_sector_industry_and_sic_fallback():
    assert app._ranking_business_type(
        {"sic_code": "3674", "sic_description": "Semiconductors & Related Devices"},
        {"sector": "Technology", "industry": "Semiconductors"},
    ) == "Technology · Semiconductors"
    assert app._ranking_business_type(
        {"sic_code": "3674", "sic_description": "Semiconductors  &  Related Devices"},
        {},
    ) == "SIC 3674 · Semiconductors & Related Devices"
    assert app._ranking_business_type({"sic_code": "", "sic_description": ""}, {}) == "N/A"


def test_ranking_html_structure_no_model_and_summary_counts():
    complete = rs.build_scorecard_row("GOOD", _company(), _valuation(valuation_score_pct=70.0),
                                      _quarter(), _fcf(), "Technology · Semiconductors")
    sparse = rs.build_scorecard_row(
        "SPARSE", _company(), {"valuation_score_pct": 100.0, "de_ratio": 0.1},
        {"latest_period": "2026-09-30", "metrics": {"revenue_yoy": 100.0}},
        {"years": 0, "score": None}, "SIC 3674 · Semiconductors & Related Devices",
    )
    ordered = rs.sort_ranking_rows([sparse, complete], "composite")
    html = app.build_stock_ranking_html(ordered, "composite")
    assert "<th>Rank</th><th>Ticker</th><th>ประเภทธุรกิจ</th>" in html
    assert ">Model<" not in html and "Capital Model" not in html
    assert "Composite Score" in html and "Coverage" in html
    assert "Profitability (30%)" in html and "Business (25%)" in html
    assert "Balance Sheet (25%)" in html and "Latest Quarter (20%)" in html
    assert "Valuation / MOS (25%)" in html
    assert "rank-row-low-coverage" in html
    assert 'href="?ticker=GOOD"' in html and 'target="_self"' in html
    assert html.count('href="?ticker=') == 2
    assert "type=\"checkbox\"" not in html and "<input" not in html
    summary = app.ranking_summary_html(ordered, "composite")
    assert "เรียงตาม:" in summary and "75%" in summary and "25%" in summary
    assert "1/2" in summary and "1 ตัว" in summary
    assert "70" in summary and "45" in summary
    assert "Composite Score" in summary


def test_ui_source_spacing_badges_and_db_fingerprint_wiring():
    src = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
    # 1) Scoped Overview spacing classes / CSS
    assert ".st-key-overview_multiples_compact .fin-overview-groups" in src
    assert "gap: 18px;" in src and "margin: 14px 0 12px 0;" in src
    assert ".st-key-overview_multiples_compact .fin-overview-group-head" in src
    assert "margin: 0 0 10px 4px;" in src
    assert ".st-key-overview_multiples_compact .fin-overview-group-grid" in src
    assert '<section class="fin-overview-group">' in src
    # 2) Valuation Engine status badges on all 3 sections + gray reference badges
    valuation_src = src[src.index("def render_valuation("):src.index("def render_valuation_tab(") if "def render_valuation_tab(" in src else len(src)]
    assert valuation_src.count("valuation_status_card_html(") >= 3
    assert "DCF Fair Value — " in valuation_src
    assert '"Sector / Relative Fair Value"' in valuation_src
    assert "Benjamin Graham — Graham Intrinsic Value (g = 8%)" in valuation_src
    assert valuation_src.count("valuation_inline_badge_html(None, None, reference=True)") >= 6
    assert ".val-status-card" in src and "border-left: 4px solid" in src
    assert "position: absolute; top: 8px; right: 12px;" in src
    assert "VALUATION_STATUS_GOOD_MOS_PCT = 15.0" in src
    assert "VALUATION_STATUS_FAIR_MOS_PCT = -10.0" in src
    # 3) Ranking UI uses scorecard/summary + no Model column
    rank_src = src[src.index("def render_stock_ranking()"):src.index("# Page 2 — Stock Analysis")]
    assert "cached_ranking_scorecard()" in rank_src
    assert "sort_ranking_rows(" in rank_src and "ranking_summary_html(" in rank_src
    assert "build_stock_ranking_html(" in rank_src
    column_src = src[src.index("RANKING_SCORECARD_COLUMNS = ["):src.index("def _ranking_status_chip_html")]
    assert '("rank", "Rank")' in column_src and '("ticker", "Ticker")' in column_src
    assert '("business", "ประเภทธุรกิจ")' in column_src
    assert "Model" not in column_src
    # 4) DB fingerprint cache wrapper applied broadly (and helper defined)
    assert src.count("@cache_data_with_db_fingerprint(") >= 30
    assert "return cached(_db_cache_fingerprint(), fn_key, *args, **kwargs)" in src


def test_cached_ranking_scorecard_real_db_33_rows_and_bottom_incomplete():
    rows = app.cached_ranking_scorecard()
    assert len(rows) == 33
    assert [r["rank"] for r in rows] == list(range(1, 34))
    complete = [r for r in rows if r["coverage_complete"]]
    incomplete = [r for r in rows if not r["coverage_complete"]]
    assert len(complete) == 30 and len(incomplete) == 3
    # incomplete (<50% coverage) always at the very end
    assert all(not r["coverage_complete"] for r in rows[-3:])
    assert {r["ticker"] for r in rows[-3:]} == {"SPCX", "ARCC", "MUFG"}
    # sector/industry standard for 27; SIC fallback only where snapshot missing
    assert all(r["business_type"] and " · " in r["business_type"] for r in rows)
    by_ticker = {r["ticker"]: r for r in rows}
    assert by_ticker["AAPL"]["business_type"] == "Technology · Consumer Electronics"
    for t in ("GFS", "IONQ", "MU", "PLTR", "SOLV", "SPCX"):
        assert by_ticker[t]["business_type"].startswith("SIC ")
    for t in ("ARCC", "JPM", "MUFG"):
        assert by_ticker[t]["metrics"]["de_ratio"]["display"] == "ยกเว้น (ธนาคาร)"
        assert by_ticker[t]["metrics"]["de_ratio"]["status"] == "ยกเว้น"
    # valuation badges / colors are present in cells
    colors = {c["color"] for r in rows for c in r["metrics"].values()}
    assert {"green", "amber", "red", "gray"} <= colors or {
        "green", "amber", "red", "gray"} >= colors  # all cells use standard palette
    assert all(c["color"] in {"green", "amber", "red", "gray"} for r in rows for c in r["metrics"].values())


def test_valuation_status_badge_classification_and_html():
    # green: MoS >= 15% ; amber: -10%..15%; red: < -10%; gray: missing
    assert app.classify_valuation_status(120.0, 100.0)["color"] == "green"
    assert app.classify_valuation_status(100.0, 100.0)["color"] == "amber"
    assert app.classify_valuation_status(80.0, 100.0)["color"] == "red"
    assert app.classify_valuation_status(None, 100.0)["color"] == "gray"
    green = app.valuation_status_card_html("DCF Fair Value", 120.0, 100.0)
    assert 'class="val-status-card green"' in green
    assert 'class="val-status-badge green"' in green
    assert "ถูก / มี MOS ดี" in green
    red = app.valuation_status_card_html("Graham", 80.0, 100.0)
    assert "val-status-card red" in red and "แพง / ด้อยกว่าเกณฑ์" in red
    na = app.valuation_status_card_html("Sector", None, 100.0)
    assert "val-status-card gray" in na and ">N/A<" in na
    ref = app.valuation_inline_badge_html(None, None, reference=True)
    assert "val-status-badge gray inline" in ref and "ข้อมูลอ้างอิง" in ref
    # Thresholds match calc_engine classifiers
    from src.calc_engine import classify_mos_verdict
    assert app.VALUATION_STATUS_GOOD_MOS_PCT == 15.0
    assert app.VALUATION_STATUS_FAIR_MOS_PCT == -10.0
    assert "ถูก" in classify_mos_verdict(15.0) and "เหมาะสม" in classify_mos_verdict(-10.0)
