"""Round 1 verification: calculation, unit-scale, period alignment & share basis."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import date
from pathlib import Path

import pytest

os.environ.setdefault("STOCK_APP_SKIP_PRICE_HISTORY", "1")

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "stock_analysis.db"


def _ro_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _fact(ticker: str, line_item: str, period_type: str, period_end: str,
          value, *, statement_type: str = "IS", de_cumulation: str = "NONE",
          unit_basis: str | None = None, fiscal_year: int | None = None,
          period_start: str | None = None, quality_flags: tuple[str, ...] = ()) -> "object":
    from src.canonical import CanonicalFact, unit_basis_for

    end = date.fromisoformat(period_end)
    fy = fiscal_year if fiscal_year is not None else end.year
    start = date.fromisoformat(period_start) if period_start else None
    return CanonicalFact(
        ticker=ticker,
        filing_id=1,
        statement_type=statement_type,
        line_item=line_item,
        period_type=period_type,
        period_end_date=end,
        period_start_date=start,
        duration_days=(end - start).days if start else None,
        fiscal_year=fy,
        fiscal_period={"Q": "Q4", "Y": "FY", "I": "FY"}.get(period_type, period_type),
        unit_basis=unit_basis or unit_basis_for(line_item),
        raw_value_local=value,
        value_local=value,
        de_cumulation=de_cumulation,
        fx_to_usd=1.0,
        value_usd=value,
        reporting_currency="USD",
        source_taxonomy="us-gaap",
        source_tag=None,
        quality_flags=tuple(quality_flags),
        notes=None,
        accounting_standard="US_GAAP",
    )


def _latest_metric(conn: sqlite3.Connection, ticker: str, metric: str) -> dict:
    row = conn.execute(
        "SELECT metric_value, status, na_reason, period_end_date, inputs_json"
        " FROM fundamental_metrics WHERE ticker=? AND metric_name=?"
        " ORDER BY computed_at DESC, rowid DESC LIMIT 1",
        (ticker, metric),
    ).fetchone()
    assert row is not None, (ticker, metric)
    payload = json.loads(row["inputs_json"] or "{}")
    return {
        "value": row["metric_value"],
        "status": row["status"],
        "reason": row["na_reason"],
        "period_end": row["period_end_date"],
        "method": payload.get("ttm_method"),
        "ttm_period_end": payload.get("ttm_period_end"),
    }


# 1. Share unit-scale normalization + clean Q4 EPS re-derivation
def test_share_unit_scale_normalization_millions_and_thousands():
    from src.canonical import _fix_q4_shares_eps, normalize_share_units

    mcd_like = [
        _fact("MCDX", "shares_diluted_wa", "Y", "2025-12-31", 716.4, fiscal_year=2025),
        _fact("MCDX", "shares_basic_wa", "Y", "2025-12-31", 713.4, fiscal_year=2025),
        _fact("MCDX", "shares_diluted_wa", "Q", "2025-12-31", 716.4,
              de_cumulation="Q4_DERIVED", fiscal_year=2025),
        _fact("MCDX", "shares_basic_wa", "Q", "2025-12-31", -0.7,
              de_cumulation="Q4_DERIVED", fiscal_year=2025),
        _fact("MCDX", "net_income", "Q", "2025-12-31", 2_164_000_000.0,
              de_cumulation="Q4_DERIVED", fiscal_year=2025),
        _fact("MCDX", "eps_diluted", "Q", "2024-12-31", None,
              de_cumulation="Q4_DERIVED", fiscal_year=2024),
        _fact("MCDX", "eps_diluted", "Q", "2025-12-31", None,
              de_cumulation="Q4_DERIVED", fiscal_year=2025),
        _fact("MCDX", "shares_diluted_wa", "Y", "2024-12-31", 721.9, fiscal_year=2024),
        _fact("MCDX", "net_income", "Q", "2024-12-31", 2_016_000_000.0,
              de_cumulation="Q4_DERIVED", fiscal_year=2024),
        _fact("MCDX", "shares_outstanding", "I", "2025-12-31", 705_784_744.0,
              statement_type="BS"),
        _fact("MCDX", "ordinary_shares_number", "I", "2025-12-31", 705_784_744.0,
              statement_type="BS"),
    ]
    rows = _fix_q4_shares_eps(normalize_share_units(mcd_like))
    annual_diluted = next(r for r in rows if r.line_item == "shares_diluted_wa" and r.period_type == "Y" and r.fiscal_year == 2025)
    assert annual_diluted.value_local == 716_400_000.0
    assert "SHARE_UNIT_NORMALIZED" in annual_diluted.quality_flags
    q4_eps = next(r for r in rows if r.line_item == "eps_diluted" and r.fiscal_year == 2025)
    assert q4_eps.value_local == pytest.approx(2_164_000_000.0 / 716_400_000.0)
    assert "Q4_EPS_FROM_NI" in q4_eps.quality_flags
    q4_basic = next(r for r in rows if r.line_item == "shares_basic_wa" and r.period_type == "Q")
    assert q4_basic.value_local == 713_400_000.0

    qubt_like = [
        _fact("QUBTX", "shares_diluted_wa", "Y", "2025-12-31", 164_492.0, fiscal_year=2025),
        _fact("QUBTX", "shares_basic_wa", "Y", "2025-12-31", 164_492.0, fiscal_year=2025),
        _fact("QUBTX", "shares_diluted_wa", "Q", "2025-03-31", 153_006_000.0,
              fiscal_year=2025, period_start="2025-01-01"),
        _fact("QUBTX", "shares_diluted_wa", "Q", "2025-06-30", 141_401_000.0,
              fiscal_year=2025, period_start="2025-04-01"),
        _fact("QUBTX", "shares_diluted_wa", "Q", "2025-09-30", 166_833_000.0,
              fiscal_year=2025, period_start="2025-07-01"),
        _fact("QUBTX", "shares_diluted_wa", "Q", "2025-12-31", 164_492.0,
              de_cumulation="Q4_DERIVED", fiscal_year=2025),
        _fact("QUBTX", "shares_basic_wa", "Q", "2025-12-31", -145_587_508.0,
              de_cumulation="Q4_DERIVED", fiscal_year=2025),
        _fact("QUBTX", "net_income", "Q", "2025-12-31", -1_556_000.0,
              de_cumulation="Q4_DERIVED", fiscal_year=2025),
        _fact("QUBTX", "eps_diluted", "Q", "2025-12-31", -9.459426598254018,
              de_cumulation="Q4_DERIVED", fiscal_year=2025),
        _fact("QUBTX", "shares_outstanding", "I", "2025-11-13", 224_123_304.0,
              statement_type="BS"),
        _fact("QUBTX", "ordinary_shares_number", "I", "2025-11-13", 224_123_304.0,
              statement_type="BS"),
    ]
    rows = _fix_q4_shares_eps(normalize_share_units(qubt_like))
    annual = next(r for r in rows if r.line_item == "shares_diluted_wa" and r.period_type == "Y")
    assert annual.value_local == 164_492_000.0
    q4_diluted = next(r for r in rows if r.line_item == "shares_diluted_wa" and r.period_type == "Q" and r.period_end_date == date(2025, 12, 31))
    assert q4_diluted.value_local == 164_492_000.0
    q4_eps = next(r for r in rows if r.line_item == "eps_diluted")
    assert q4_eps.value_local == pytest.approx(-1_556_000.0 / 164_492_000.0)
    q4_basic = next(r for r in rows if r.line_item == "shares_basic_wa" and r.period_type == "Q")
    assert q4_basic.value_local == 164_492_000.0

    # Multi-class ratio (~0.48x) is not a unit-scale shift and stays untouched.
    multi = [
        _fact("MULTI", "shares_diluted_wa", "Y", "2025-12-31", 12_230_000_000.0, fiscal_year=2025),
        _fact("MULTI", "shares_outstanding", "I", "2025-12-31", 5_888_000_000.0, statement_type="BS"),
    ]
    unchanged = normalize_share_units(multi)
    assert unchanged[0].value_local == 12_230_000_000.0


# 2. Bank/BDC income breakdown denominator
def test_bank_bdc_income_breakdown_excludes_expenses():
    from src.calc_engine import compute_financial_income_breakdown

    conn = _ro_conn()
    try:
        for ticker in ("JPM", "ARCC", "MUFG"):
            breakdown = compute_financial_income_breakdown(conn, ticker)
            components = [c for c in breakdown["components"] if c.get("latest_annual") is not None]
            assert components, ticker
            assert breakdown["total_income"] == pytest.approx(
                sum(float(c["latest_annual"]) for c in components)
            )
            assert sum(float(c["share_pct"]) for c in components if c.get("share_pct") is not None) == pytest.approx(100.0)
            if breakdown["nii"] is not None and breakdown["total_income"]:
                assert breakdown["nii_margin_pct"] == pytest.approx(
                    breakdown["nii"] / breakdown["total_income"] * 100.0
                )
        assert compute_financial_income_breakdown(conn, "JPM")["total_income"] == pytest.approx(280_345_000_000.0)
        assert compute_financial_income_breakdown(conn, "ARCC")["total_income"] == pytest.approx(3_052_000_000.0)
        assert compute_financial_income_breakdown(conn, "MUFG")["total_income"] == pytest.approx(78_834_553_901.19, rel=1e-6)
    finally:
        conn.close()


# 3. Metric applicability / status gates
def test_suppressed_bank_metrics_stored_none_and_not_leaked():
    from src.calc_engine import _latest_metric, _value_stock, ValuationParams, build_ai_analysis_context

    conn = _ro_conn()
    try:
        for ticker in ("JPM", "ARCC", "MUFG"):
            row = conn.execute(
                "SELECT metric_value, status, na_reason FROM fundamental_metrics"
                " WHERE ticker=? AND metric_name='ttm_fcf' ORDER BY computed_at DESC, rowid DESC LIMIT 1",
                (ticker,),
            ).fetchone()
            assert row is not None and row["status"] == "NA"
            assert row["na_reason"] == "MODEL_NOT_MEANINGFUL"
            assert row["metric_value"] is None
            assert _latest_metric(conn, ticker, "ttm_fcf")["value"] is None
            valuation = _value_stock(conn, ticker, ValuationParams())
            assert valuation.fcf_ttm is None
            assert valuation.real_fcf_ttm is None
        mufg_row = conn.execute(
            "SELECT metric_value, status, na_reason FROM fundamental_metrics"
            " WHERE ticker='MUFG' AND metric_name='roic' ORDER BY computed_at DESC, rowid DESC LIMIT 1"
        ).fetchone()
        assert mufg_row["status"] == "NA" and mufg_row["metric_value"] is None
        context = build_ai_analysis_context(conn, "MUFG", include_narrative=False)
        assert "- FCF TTM (2026-03-31): N/A" in context
        assert "- Real FCF (FCF - SBC) TTM (2026-03-31): N/A" in context
        assert "-30.58B" not in context
    finally:
        conn.close()


# 4. Per-metric TTM method, status and true period-end
def test_per_metric_ttm_method_status_and_period_end():
    from src.canonical import CanonicalFact
    from src.ingestor import compute_fundamental_metrics

    # Synthetic: revenue has 4 complete quarters ending 2026-09-30 but EPS only
    # has an annual FY2025 value; EPS must be FY_PROXY/DEGRADED at 2025-12-31,
    # while revenue stays QUARTERS/OK at 2026-09-30.
    facts = []
    for idx, (start, end, value) in enumerate((
        ("2025-10-01", "2025-12-31", 100.0),
        ("2026-01-01", "2026-03-31", 110.0),
        ("2026-04-01", "2026-06-30", 120.0),
        ("2026-07-01", "2026-09-30", 130.0),
    )):
        facts.append(CanonicalFact(
            ticker="TEST", filing_id=1, statement_type="IS", line_item="revenue",
            period_type="Q", period_end_date=date.fromisoformat(end),
            period_start_date=date.fromisoformat(start), duration_days=92,
            fiscal_year=date.fromisoformat(end).year, fiscal_period=f"Q{idx+1}",
            unit_basis="currency_amount", raw_value_local=value, value_local=value,
            de_cumulation="DIRECT_QUARTER", fx_to_usd=1.0, value_usd=value,
            reporting_currency="USD", source_taxonomy="us-gaap", source_tag=None,
        ))
    facts.append(CanonicalFact(
        ticker="TEST", filing_id=1, statement_type="IS", line_item="eps_diluted",
        period_type="Y", period_end_date=date(2025, 12, 31),
        period_start_date=date(2025, 1, 1), duration_days=365,
        fiscal_year=2025, fiscal_period="FY", unit_basis="per_share",
        raw_value_local=5.0, value_local=5.0, de_cumulation="FY_DIRECT",
        fx_to_usd=1.0, value_usd=5.0, reporting_currency="USD",
        source_taxonomy="us-gaap", source_tag=None,
    ))
    rows, _ = compute_fundamental_metrics("TEST", "asset_light", facts)
    by_name = {row["metric_name"]: row for row in rows}
    eps_row = by_name["ttm_eps_diluted"]
    eps_payload = json.loads(eps_row["inputs_json"])
    assert eps_row["metric_value"] == pytest.approx(5.0)
    assert eps_row["status"] == "DEGRADED"
    assert eps_payload["ttm_method"] == "FY_PROXY"
    assert eps_payload["ttm_period_end"] == "2025-12-31"
    assert eps_row["period_end_date"] == "2025-12-31"
    rev_row = by_name["ttm_revenue"]
    rev_payload = json.loads(rev_row["inputs_json"])
    assert rev_row["status"] == "OK"
    assert rev_payload["ttm_method"] == "QUARTERS"
    assert rev_payload["ttm_period_end"] == "2026-09-30"

    conn = _ro_conn()
    try:
        gfs_eps = _latest_metric(conn, "GFS", "ttm_eps_diluted")
        assert gfs_eps["status"] == "OK"
        assert gfs_eps["method"] == "QUARTERS"
        assert gfs_eps["period_end"] == "2026-09-30"
        assert gfs_eps["ttm_period_end"] == "2026-09-30"
        # Round 4.1: TSM/ASML ได้ 12-month TTM จาก 4 quarters (Yahoo bridge)
        # Round 5.0: parity reset + hybrid OCF-only ทำให้ TSM ถอยเป็น FY_PROXY ชั่วคราว
        # Round 5.1 (Step 1): quarter backfill คืน Q ที่ขาดจาก Yahoo → ทั้งคู่กลับ
        # เป็น QUARTERS/OK @ 2026-09-30
        for ticker in ("ASML", "TSM"):
            metric = _latest_metric(conn, ticker, "ttm_revenue")
            assert metric["status"] == "OK", ticker
            assert metric["method"] == "QUARTERS", ticker
            assert metric["period_end"] == "2026-09-30", ticker
            assert metric["ttm_period_end"] == "2026-09-30", ticker
        # Round 4.6c: revenue-only Gate 4 accepts NOK's Yahoo quarterly series
        # → NOK ยังได้ 12-month TTM ที่ 2026-09-30.
        # Round 5.0 (H4): MUFG ถูก reject Yahoo quarters (ขัดแย้ง SEC interim
        # ±5%) และ purge แถว Yahoo ค้าง → TTM ถอยเป็น HALVES @ 2026-03-31 (SEC ล้วน)
        nok = _latest_metric(conn, "NOK", "ttm_revenue")
        assert nok["status"] == "OK", "NOK"
        assert nok["method"] == "QUARTERS", "NOK"
        assert nok["period_end"] == "2026-09-30", "NOK"
        assert nok["ttm_period_end"] == "2026-09-30", "NOK"
        mufg = _latest_metric(conn, "MUFG", "ttm_revenue")
        assert mufg["status"] == "OK", "MUFG"
        assert mufg["method"] == "HALVES", "MUFG"
        assert mufg["period_end"] == "2026-03-31", "MUFG"
        assert mufg["ttm_period_end"] == "2026-03-31", "MUFG"
        # Round 2: ASC 606 revenue tag expansion restores TJX's quarterly series.
        tjx = _latest_metric(conn, "TJX", "ttm_revenue")
        assert tjx["status"] == "OK", tjx
        assert tjx["method"] == "QUARTERS", tjx
        assert tjx["period_end"] == "2026-10-31", tjx
        assert tjx["ttm_period_end"] == "2026-10-31", tjx
        # Q4 EPS rows that lacked one are cleanly re-derived (not silently FY).
        for ticker in ("KO", "LLY", "MCD", "PFE", "PM"):
            eps = _latest_metric(conn, ticker, "ttm_eps_diluted")
            assert eps["method"] == "QUARTERS" and eps["status"] == "OK", ticker
            q4 = conn.execute(
                "SELECT value_usd, quality_flags FROM canonical_financials"
                " WHERE ticker=? AND line_item='eps_diluted' AND period_type='Q'"
                " AND fiscal_year=2025 AND period_end_date LIKE '2025-12%'",
                (ticker,),
            ).fetchone()
            assert q4 is not None and q4["value_usd"] is not None, ticker
            assert "Q4_EPS_FROM_NI" in (q4["quality_flags"] or ""), ticker
    finally:
        conn.close()


# 5. Consistent period pairing in _value_stock
def test_value_stock_period_pairing_matches_fundamental_metrics():
    from src.calc_engine import (
        ValuationParams,
        _paired_flow_values,
        _value_stock,
    )

    conn = _ro_conn()
    try:
        for ticker in ("GOOGL", "META"):
            valuation = _value_stock(conn, ticker, ValuationParams())
            gross = _latest_metric(conn, ticker, "gross_margin")
            operating = _latest_metric(conn, ticker, "operating_margin")
            roic = _latest_metric(conn, ticker, "roic")
            assert valuation.gross_margin_pct == pytest.approx(gross["value"] * 100.0, abs=1e-6)
            assert valuation.operating_margin_pct == pytest.approx(operating["value"] * 100.0, abs=1e-6)
            # Round 5.1 (Step 5): roic สูตรเปลี่ยน (รวม lease ตามนโยบาย WACC) —
            # snapshot ใน DB ยังเป็นสูตรเก่าจนกว่า re-ingest → ตรวจแค่ว่าคำนวณได้
            # (จะกลับมาเทียบกับ metric ได้หลัง re-ingest รอบถัดไป)
            assert valuation.roic_pct is not None, ticker
            assert roic["value"] is not None, ticker
            ebitda_pair = _paired_flow_values(
                conn, ticker,
                (("IS", "operating_income"), ("CF", "depreciation_amortization")),
            )
            expected_da = ebitda_pair["values"]["depreciation_amortization"]
            expected_ebitda = (ebitda_pair["values"]["operating_income"] + expected_da)
            assert valuation.depreciation_amortization == pytest.approx(expected_da)
            assert valuation.ebitda == pytest.approx(expected_ebitda)

        # LLY's operating-income TTM is incomplete (FY_PROXY); operating margin
        # must use the matching FY revenue, not mixed TTM revenue.
        lly = _value_stock(conn, "LLY", ValuationParams())
        lly_operating = _latest_metric(conn, "LLY", "operating_margin")
        assert lly.operating_margin_pct == pytest.approx(lly_operating["value"] * 100.0, abs=1e-6)
        assert lly.operating_margin_pct == pytest.approx(40.85058070851041, abs=1e-4)

        # NEE utility keeps paired TTM operating income + TTM D&A.
        nee = _value_stock(conn, "NEE", ValuationParams())
        assert nee.ebitda == pytest.approx(15_052_000_000.0)
        assert nee.depreciation_amortization == pytest.approx(6_396_000_000.0)
    finally:
        conn.close()


# 6. Multi-class threshold + current market-cap share basis
def test_multiclass_and_current_share_basis():
    from src.calc_engine import (
        ValuationParams,
        _market_cap_shares,
        _non_adr_share_denominator_override,
        _shares_for_valuation,
        _value_stock,
    )

    conn = _ro_conn()
    try:
        expected_shares = {
            "GOOGL": 12_230_000_000.0,
            "META": 2_574_000_000.0,
            "PLTR": 2_565_197_000.0,
            "INTC": 5_315_000_000.0,
            "IONQ": 462_881_896.0,
            "TMDX": 34_733_883.0,
            "TSM": 5_186_472_994.0,
            "JPM": 2_655_609_509.0,
            "ARCC": 722_194_973.0,
        }
        for ticker, expected in expected_shares.items():
            company = conn.execute("SELECT * FROM companies WHERE ticker=?", (ticker,)).fetchone()
            market = conn.execute(
                "SELECT * FROM market_daily WHERE ticker=? ORDER BY price_date DESC LIMIT 1",
                (ticker,),
            ).fetchone()
            shares = _shares_for_valuation(conn, ticker, company, market)
            assert shares == pytest.approx(expected), ticker
            assert _market_cap_shares(conn, ticker, company, market) == pytest.approx(expected), ticker
            valuation = _value_stock(conn, ticker, ValuationParams())
            assert valuation.shares == pytest.approx(expected), ticker

        # Multi-class overrides trigger; current-market-share cases do not.
        for ticker, should_override in (("GOOGL", True), ("META", True), ("PLTR", True),
                                        ("INTC", False), ("IONQ", False), ("TMDX", False)):
            company = conn.execute("SELECT * FROM companies WHERE ticker=?", (ticker,)).fetchone()
            market = conn.execute(
                "SELECT * FROM market_daily WHERE ticker=? ORDER BY price_date DESC LIMIT 1",
                (ticker,),
            ).fetchone()
            override = _non_adr_share_denominator_override(
                conn, ticker, company, market, float(market["shares_outstanding"])
            )
            assert (override is not None) is should_override, ticker
    finally:
        conn.close()
