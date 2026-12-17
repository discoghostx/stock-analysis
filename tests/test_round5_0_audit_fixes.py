"""Round 5.0 audit fixes — offline regression tests (no network).

ครอบคลุม:
  C1: FX window เฉลี่ยเฉพาะ [start..end] (ไม่ใช่ทั้ง series) + closing แยก +
      fallback FX_PARENT_WINDOW สำหรับ derived rows + ห้าม default 1.0
  H2: gate bank/BDC/reit ออกจาก calculate_dcf_fair_value (utility ยังผ่าน)
  H3: ไม่มี network I/O ขณะถือ write lock + rollback ไม่ทิ้งแถวครึ่งทาง
  H4: SUPERSEDED แถว metric งวดเก่า + _latest_metric ข้าม SUPERSEDED +
      GATE4 ±5% เทียบ SEC interim (ครอบเต็ม window เท่านั้น)
"""

from __future__ import annotations

import sqlite3
import types
from datetime import date as D
from datetime import timedelta

import pytest

from src import calc_engine, ingestor
from src.canonical import Company, FxRate, RawFact, canonicalize
from src.database import init_db


def _flow_fact(item: str, start: str, end: str, value: float,
               currency: str = "EUR", form: str = "20-F",
               filing_id: int = 1) -> RawFact:
    return RawFact(
        statement_type="IS", line_item=item,
        period_start_date=D.fromisoformat(start),
        period_end_date=D.fromisoformat(end),
        value=value, currency=currency, form_type=form,
        filing_id=filing_id, filed_date=D(2026, 3, 1),
        unit_basis="currency_amount",
    )


# ---------------------------------------------------------------- C1

def test_c1_build_fx_rates_instant_first_uses_period_window(monkeypatch):
    """instant fact มาก่อน flow → flow ต้องได้ค่าเฉลี่ย [start..end] เท่านั้น
    (bug เดิม: start=None ทำให้เฉลี่ยทั้ง series ตั้งแต่ปี 2014)."""
    dates = [D(2023, 6, 1) + timedelta(days=i) for i in range(730)]
    values = [1.0 + (i % 100) / 1000.0 for i in range(730)]
    monkeypatch.setattr(
        ingestor, "_fx_series",
        lambda currency, earliest=None: (dates, values, "TEST=X"),
    )
    facts = [
        # BS instant มาก่อน (เคย trigger bug)
        RawFact(statement_type="BS", line_item="cash_and_equivalents",
                period_end_date=D(2024, 12, 31), value=100.0,
                currency="EUR", unit_basis="currency_amount"),
        RawFact(statement_type="IS", line_item="revenue",
                period_start_date=D(2024, 1, 1),
                period_end_date=D(2024, 12, 31), value=1000.0,
                currency="EUR", unit_basis="currency_amount"),
    ]
    rates, missing = ingestor._build_fx_rates(facts)
    assert not missing
    flow = [r for r in rates if r.period_start_date == D(2024, 1, 1)]
    closing = [r for r in rates if r.period_start_date is None]
    window = [v for d, v in zip(dates, values) if D(2024, 1, 1) <= d <= D(2024, 12, 31)]
    expected_avg = sum(window) / len(window)
    whole_series = sum(values[: len(values)]) / len(values)
    assert len(flow) == 1
    assert flow[0].average_to_usd is not None
    assert abs(flow[0].average_to_usd - expected_avg) < 1e-12
    assert flow[0].average_to_usd != pytest.approx(whole_series, abs=1e-6)
    assert flow[0].period_end_to_usd is None
    assert len(closing) == 1
    assert closing[0].average_to_usd is None
    last_close = [v for d, v in zip(dates, values) if d <= D(2024, 12, 31)][-1]
    assert closing[0].period_end_to_usd == last_close


def test_c1_derived_q4_gets_parent_window_flag():
    """แถว Q4_DERIVED ไม่มี window ตรงเป๊ะ → ใช้ window แม่ที่แคบสุด + flag."""
    company = Company("EURT", "EUR", "ADR", 1.0, "standard", "12-31")
    fx = [
        FxRate("EUR", D(2025, 12, 31), period_start_date=D(2025, 1, 1), average_to_usd=1.10),
        FxRate("EUR", D(2025, 9, 30), period_start_date=D(2025, 1, 1), average_to_usd=1.05),
        FxRate("EUR", D(2025, 6, 30), period_start_date=D(2025, 1, 1), average_to_usd=1.02),
        FxRate("EUR", D(2025, 3, 31), period_start_date=D(2025, 1, 1), average_to_usd=1.01),
        FxRate("EUR", D(2025, 12, 31), period_end_to_usd=1.20),
        FxRate("EUR", D(2025, 9, 30), period_end_to_usd=1.18),
    ]
    raws = [
        _flow_fact("revenue", "2025-01-01", "2025-03-31", 100.0, form="6-K", filing_id=1),
        _flow_fact("revenue", "2025-01-01", "2025-06-30", 250.0, form="6-K", filing_id=2),
        _flow_fact("revenue", "2025-01-01", "2025-09-30", 420.0, form="6-K", filing_id=3),
        _flow_fact("revenue", "2025-01-01", "2025-12-31", 560.0, form="20-F", filing_id=4),
        RawFact(statement_type="BS", line_item="total_assets",
                period_end_date=D(2025, 12, 31), value=1000.0,
                currency="EUR", form_type="20-F", filing_id=4,
                filed_date=D(2026, 3, 1), unit_basis="currency_amount"),
    ]
    res = canonicalize(company, raws, fx)
    assert not res.rejected
    fy = [f for f in res.facts if f.line_item == "revenue" and f.period_type == "Y"]
    q4 = [f for f in res.facts
          if f.line_item == "revenue" and f.de_cumulation == "Q4_DERIVED"]
    bs = [f for f in res.facts if f.line_item == "total_assets"]
    assert len(fy) == 1 and fy[0].fx_to_usd == 1.10
    assert "FX_PARENT_WINDOW" not in fy[0].quality_flags
    assert len(q4) == 1 and q4[0].fx_to_usd == 1.10
    assert "FX_PARENT_WINDOW" in q4[0].quality_flags
    assert len(bs) == 1 and bs[0].fx_to_usd == 1.20


def test_c1_missing_flow_rate_rejected_not_default_1():
    """มีแต่ closing entry → แถว flow ต้องถูก reject FX_MISSING (ห้าม default 1.0)."""
    company = Company("EURT", "EUR", "ADR", 1.0, "standard", "12-31")
    fx = [FxRate("EUR", D(2025, 12, 31), period_end_to_usd=1.20)]
    raws = [_flow_fact("revenue", "2025-01-01", "2025-12-31", 100.0)]
    res = canonicalize(company, raws, fx)
    assert not [f for f in res.facts if f.line_item == "revenue"]
    assert any(r.reason == "FX_MISSING" for r in res.rejected)


# ---------------------------------------------------------------- H2

def test_h2_bank_and_reit_gate_out_of_dcf(tmp_path, monkeypatch):
    """bank/BDC(reit) ไม่ได้ FCFF DCF — fair_value=None + MODEL_NOT_MEANINGFUL."""
    db_path = init_db(tmp_path / "h2.db")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "INSERT INTO companies (ticker, cik, company_name, security_type,"
        " reporting_currency, capital_model, accounting_standard, is_active)"
        " VALUES ('BANKT', '0000000001', 'Test Bank', 'US', 'USD', 'bank', 'US_GAAP', 1),"
        " ('REITT', '0000000002', 'Test Reit', 'US', 'USD', 'reit', 'US_GAAP', 1)"
    )
    conn.commit()
    fake = types.SimpleNamespace(capital_model="bank", price=None)
    monkeypatch.setattr(calc_engine, "_value_stock",
                        lambda conn, ticker, params: fake)
    for ticker in ("BANKT", "REITT"):
        result = calc_engine.calculate_dcf_fair_value(ticker, conn=conn)
        assert result["fair_value"] is None
        assert result["reason"] == "MODEL_NOT_MEANINGFUL"
        assert "MODEL_NOT_MEANINGFUL" in result["warnings"]
        assert result["scenarios"] == [] and result["audit"] == {}
        assert result["wacc_pct"] is None and result["ke_pct"] is None
    conn.close()


# ---------------------------------------------------------------- H4

def _metric_row(**overrides) -> dict:
    base = dict(
        ticker="TEST", metric_name="ttm_revenue", as_of_date="2026-12-16",
        period_end_date="2026-03-31", capital_model="asset_heavy",
        metric_value=99.0, status="OK", na_reason=None, inputs_json="{}",
        engine_version="step4-0.4.0", computed_at="2026-12-16T00:00:00Z",
    )
    base.update(overrides)
    return base


def test_h4_upsert_metric_supersedes_older_periods(tmp_path):
    db_path = init_db(tmp_path / "h4.db")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    ingestor._upsert_metric(conn, _metric_row())
    ingestor._upsert_metric(conn, _metric_row(period_end_date="2026-09-30",
                                              metric_value=52.0))
    conn.commit()
    rows = conn.execute(
        "SELECT period_end_date, status, metric_value FROM fundamental_metrics"
        " WHERE ticker='TEST' AND metric_name='ttm_revenue' ORDER BY period_end_date"
    ).fetchall()
    assert [(r["period_end_date"], r["status"]) for r in rows] == [
        ("2026-03-31", "SUPERSEDED"), ("2026-09-30", "OK"),
    ]
    # อัปเดตงวดเดิมซ้ำ → update ค่า ไม่สร้างแถวใหม่ และไม่ supersede ตัวเอง
    ingestor._upsert_metric(conn, _metric_row(period_end_date="2026-09-30",
                                              metric_value=53.0))
    conn.commit()
    count = conn.execute(
        "SELECT COUNT(*) FROM fundamental_metrics"
        " WHERE ticker='TEST' AND metric_name='ttm_revenue'"
    ).fetchone()[0]
    assert count == 2
    same = conn.execute(
        "SELECT metric_value, status FROM fundamental_metrics"
        " WHERE ticker='TEST' AND metric_name='ttm_revenue'"
        " AND period_end_date='2026-09-30'"
    ).fetchone()
    assert same["metric_value"] == 53.0 and same["status"] == "OK"
    conn.close()


def test_h4_latest_metric_skips_superseded(tmp_path):
    db_path = init_db(tmp_path / "h4b.db")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    ingestor._upsert_metric(conn, _metric_row(metric_value=99.0))
    ingestor._upsert_metric(conn, _metric_row(period_end_date="2026-06-30",
                                              metric_value=77.0))
    # จำลองข้อมูลเดิม: แถวเก่า ACTIVE, แถวใหม่ถูก mark SUPERSEDED
    conn.execute("UPDATE fundamental_metrics SET status='OK' WHERE period_end_date='2026-03-31'")
    conn.execute("UPDATE fundamental_metrics SET status='SUPERSEDED' WHERE period_end_date='2026-06-30'")
    conn.commit()
    m = calc_engine._latest_metric(conn, "TEST", "ttm_revenue")
    assert m["value"] == 99.0
    conn.close()


def _gate4_records(q1_rev: float, q2_rev: float | None) -> list[dict]:
    records = []
    if q1_rev is not None:
        records.append({
            "period_start": D(2025, 4, 1), "period_end": D(2025, 6, 30),
            "period_type": "Q", "duration_days": 91, "fx_to_usd": 1.0,
            "local": {"revenue": q1_rev, "net_income": 10.0, "ocf": 20.0},
            "usd": {"revenue": q1_rev, "net_income": 10.0, "ocf": 20.0},
            "eps_local": 1.0, "eps_usd": 1.0,
        })
    if q2_rev is not None:
        records.append({
            "period_start": D(2025, 7, 1), "period_end": D(2025, 9, 30),
            "period_type": "Q", "duration_days": 92, "fx_to_usd": 1.0,
            "local": {"revenue": q2_rev, "net_income": 10.0, "ocf": 20.0},
            "usd": {"revenue": q2_rev, "net_income": 10.0, "ocf": 20.0},
            "eps_local": 1.0, "eps_usd": 1.0,
        })
    return records


def test_h4_gate4_sec_interim_revenue_mismatch(tmp_path):
    db_path = init_db(tmp_path / "h4c.db")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
        " line_item, period_type, period_end_date, period_start_date,"
        " duration_days, fiscal_year, fiscal_period, unit_basis, value_local,"
        " value_usd, reporting_currency, de_cumulation, fx_to_usd,"
        " source_taxonomy, status, source) VALUES"
        " ('TEST', 1, 'IS', 'revenue', 'H', '2025-09-30', '2025-04-01', 183,"
        " 2025, 'FPYTD6', 'currency_amount', 100.0, 100.0, 'USD', 'NONE', 1.0,"
        " 'us-gaap', 'ACTIVE', 'SEC_6K')"
    )
    conn.commit()
    # Yahoo รวม 120 vs SEC 100 → +20% → reject
    complete, ok, bad = ingestor._gate4_records_check(
        conn, "TEST", _gate4_records(55.0, 65.0))
    assert ok is False and bad == "SEC_INTERIM_MISMATCH:revenue"
    # Yahoo รวม 103 vs SEC 100 → +3% → ผ่าน
    complete, ok, bad = ingestor._gate4_records_check(
        conn, "TEST", _gate4_records(51.0, 52.0))
    assert ok is True and bad is None
    # ครอบไม่เต็ม window (มีแค่ Q1) → skip ไม่ reject
    complete, ok, bad = ingestor._gate4_records_check(
        conn, "TEST", _gate4_records(55.0, None))
    assert ok is True and bad is None
    conn.close()


# ---------------------------------------------------------------- H3

def _fake_yahoo_records() -> list[dict]:
    ends = [
        (D(2025, 7, 1), D(2025, 9, 30)),
        (D(2025, 10, 1), D(2025, 12, 31)),
        (D(2026, 1, 1), D(2026, 3, 31)),
        (D(2026, 4, 1), D(2026, 6, 30)),
        (D(2026, 7, 1), D(2026, 9, 30)),
    ]
    records = []
    for start, end in ends:
        records.append({
            "period_start": start, "period_end": end, "period_type": "Q",
            "duration_days": (end - start).days + 1,
            "fx_to_usd": 1.0,
            "local": {"revenue": 1000.0, "net_income": 100.0, "ocf": 200.0},
            "usd": {"revenue": 1000.0, "net_income": 100.0, "ocf": 200.0},
            "eps_local": 1.0, "eps_usd": 1.0,
        })
    return records


def _make_adr_db(tmp_path) -> tuple[str, sqlite3.Connection]:
    db_path = init_db(tmp_path / "h3.db")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute(
        "INSERT INTO companies (ticker, cik, company_name, security_type,"
        " reporting_currency, capital_model, accounting_standard, is_active,"
        " fiscal_year_end, adr_ratio) VALUES"
        " ('TESTADR', '0000000003', 'Test ADR', 'ADR', 'USD', 'asset_heavy',"
        " 'IFRS', 1, '12-31', 1.0)"
    )
    conn.commit()
    return str(db_path), conn


def test_h4_gate4_mismatch_purges_stale_yahoo_rows(tmp_path, monkeypatch):
    """GATE4 พบ Yahoo ขัดแย้ง SEC interim ±5% → ลบ YAHOO_Q ค้าง + TTM เหลือแถวเดียว."""
    db_path, conn = _make_adr_db(tmp_path)
    conn.execute(
        "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
        " line_item, period_type, period_end_date, period_start_date,"
        " duration_days, fiscal_year, fiscal_period, unit_basis, value_local,"
        " value_usd, reporting_currency, de_cumulation, fx_to_usd,"
        " source_taxonomy, status, source) VALUES"
        " ('TESTADR', 1, 'IS', 'revenue', 'H', '2025-09-30', '2025-07-01', 92,"
        " 2025, 'FPYTD6', 'currency_amount', 100.0, 100.0, 'USD', 'NONE', 1.0,"
        " 'us-gaap', 'ACTIVE', 'SEC_6K')"
    )
    conn.execute(
        "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
        " line_item, period_type, period_end_date, period_start_date,"
        " duration_days, fiscal_year, fiscal_period, unit_basis, value_local,"
        " value_usd, reporting_currency, de_cumulation, fx_to_usd,"
        " source_taxonomy, status, source) VALUES"
        " ('TESTADR', 1, 'IS', 'revenue', 'Q', '2025-09-30', '2025-07-01', 92,"
        " 2025, 'FPQ3', 'currency_amount', 1000.0, 1000.0, 'USD',"
        " 'DIRECT_QUARTER', 1.0, 'us-gaap', 'ACTIVE', 'YAHOO_Q')"
    )
    conn.commit()
    monkeypatch.setattr(ingestor, "fetch_latest_adr_annual_metadata",
                        lambda ticker: None)
    monkeypatch.setattr(ingestor, "fetch_latest_adr_quarter_metadata",
                        lambda ticker: None)
    monkeypatch.setattr(ingestor, "_fetch_yahoo_records_for_adr",
                        lambda conn_arg, ticker, company: _fake_yahoo_records())
    result = ingestor._auto_sync_adr_impl("TESTADR", force=True, db_path=db_path)
    assert result["ok"] is True
    assert any("SEC_INTERIM_MISMATCH" in str(e) for e in result["errors"])
    assert result.get("purged_yahoo_rows") == 1
    left = conn.execute(
        "SELECT COUNT(*) FROM canonical_financials WHERE ticker='TESTADR'"
        " AND COALESCE(source,'')='YAHOO_Q'"
    ).fetchone()[0]
    assert left == 0
    active = conn.execute(
        "SELECT COUNT(*) FROM fundamental_metrics WHERE ticker='TESTADR'"
        " AND metric_name='ttm_revenue'"
        " AND (status IS NULL OR status != 'SUPERSEDED')"
    ).fetchone()[0]
    assert active <= 1
    conn.close()


def test_h3_adr_sync_no_network_inside_transaction(tmp_path, monkeypatch):
    """ขณะเรียก network (fetch Yahoo) ต้องไม่มี write transaction ค้างอยู่."""
    db_path, conn = _make_adr_db(tmp_path)
    captured: dict = {}

    def fake_fetch(conn_arg, ticker, company):
        captured["in_tx_during_network"] = conn_arg.in_transaction
        return _fake_yahoo_records()

    monkeypatch.setattr(ingestor, "fetch_latest_adr_annual_metadata",
                        lambda ticker: None)
    monkeypatch.setattr(ingestor, "fetch_latest_adr_quarter_metadata",
                        lambda ticker: None)
    monkeypatch.setattr(ingestor, "_fetch_yahoo_records_for_adr", fake_fetch)
    result = ingestor._auto_sync_adr_impl("TESTADR", force=True, db_path=db_path)
    assert result["ok"] is True
    assert captured["in_tx_during_network"] is False
    assert result["gate"] == "GATE2_STALE_YAHOO"
    assert result.get("rows", 0) > 0
    rows = conn.execute(
        "SELECT COUNT(*) FROM canonical_financials WHERE ticker='TESTADR'"
        " AND COALESCE(source,'')='YAHOO_Q'"
    ).fetchone()[0]
    assert rows > 0
    metrics = conn.execute(
        "SELECT COUNT(*) FROM fundamental_metrics WHERE ticker='TESTADR'"
    ).fetchone()[0]
    assert metrics > 0
    conn.close()


def test_h3_adr_sync_rollback_leaves_no_partial_rows(tmp_path, monkeypatch):
    """ถ้าเขียนล้มเหลวกลางทาง → rollback ทั้งก้อน ไม่มีแถวครึ่งทางค้างใน DB."""
    db_path, conn = _make_adr_db(tmp_path)

    def boom(conn_arg, ticker, company, records, **kwargs):
        raise RuntimeError("store boom")

    monkeypatch.setattr(ingestor, "fetch_latest_adr_annual_metadata",
                        lambda ticker: None)
    monkeypatch.setattr(ingestor, "fetch_latest_adr_quarter_metadata",
                        lambda ticker: None)
    monkeypatch.setattr(ingestor, "_fetch_yahoo_records_for_adr",
                        lambda conn_arg, ticker, company: _fake_yahoo_records())
    monkeypatch.setattr(ingestor, "_store_yahoo_records", boom)
    result = ingestor._auto_sync_adr_impl("TESTADR", force=True, db_path=db_path)
    assert result["ok"] is False
    assert any("store boom" in str(e) for e in result["errors"])
    rows = conn.execute(
        "SELECT COUNT(*) FROM canonical_financials WHERE ticker='TESTADR'"
    ).fetchone()[0]
    metrics = conn.execute(
        "SELECT COUNT(*) FROM fundamental_metrics WHERE ticker='TESTADR'"
    ).fetchone()[0]
    assert rows == 0
    assert metrics == 0
    conn.close()
