"""Offline tests สำหรับ Data Health helper (read-only audit, Round 5.3)."""
from __future__ import annotations

import datetime
import sqlite3

from src import data_health as dh
from src.database import init_db

D = datetime.date


def _insert_company(conn, ticker, capital_model="asset_heavy"):
    conn.execute(
        "INSERT INTO companies (ticker, cik, company_name, security_type,"
        " capital_model, reporting_currency, fiscal_year_end, is_active)"
        " VALUES (?,?,?,?,?,?,?,1)",
        (ticker, f"{1000000 + sum(ord(c) for c in ticker):010d}",
         f"{ticker} Corp", "US", capital_model, "USD", "12-31"),
    )


def _insert_bs(conn, ticker, item, end, value, tag="us-gaap:Test", flags=None):
    import json
    conn.execute(
        "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
        " line_item, period_type, period_end_date, duration_days, fiscal_year,"
        " fiscal_period, unit_basis, value_local, value_usd,"
        " reporting_currency, de_cumulation, fx_to_usd, source_taxonomy,"
        " status, source, source_tag, quality_flags) VALUES"
        " (?, 1, 'BS', ?, 'I', ?, NULL, ?, 'FY', 'currency_amount', ?, ?,"
        " 'USD', 'NONE', 1.0, 'us-gaap', 'ACTIVE', 'SEC_20F', ?, ?)",
        (ticker, item, end, int(end[:4]), value, value, tag,
         json.dumps(flags) if flags else "[]"),
    )


def _insert_flow(conn, ticker, stmt, item, start, end, value, period_type="Q"):
    s = D.fromisoformat(start)
    e = D.fromisoformat(end)
    conn.execute(
        "INSERT INTO canonical_financials (ticker, filing_id, statement_type,"
        " line_item, period_type, period_end_date, period_start_date,"
        " duration_days, fiscal_year, fiscal_period, unit_basis, value_local,"
        " value_usd, reporting_currency, de_cumulation, fx_to_usd,"
        " source_taxonomy, status, source, source_tag) VALUES"
        " (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, 'currency_amount', ?, ?, 'USD',"
        " 'DIRECT_QUARTER', 1.0, 'us-gaap', 'ACTIVE', ?, 'us-gaap:Test')",
        (ticker, stmt, item, period_type, end, s, (e - s).days + 1,
         e.year, "", value, value, "SEC_10Q"),
    )


def _insert_metric(conn, ticker, name, status="OK", method="QUARTERS",
                   na_reason=None, fallback_flags=None,
                   period_end="2026-09-30"):
    import json
    payload = {"ttm_method": method, "ttm_period_end": period_end}
    if fallback_flags:
        payload["fallback_flags"] = fallback_flags
    conn.execute(
        "INSERT INTO fundamental_metrics (ticker, metric_name, metric_value,"
        " status, na_reason, period_end_date, as_of_date, inputs_json,"
        " capital_model, engine_version) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (ticker, name, None, status, na_reason, period_end, period_end,
         json.dumps(payload), "asset_heavy", 1),
    )


def _mk(tmp_path):
    db_path = str(init_db(tmp_path / "dh.db"))
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return db_path, conn


def test_dei_cover_rows_do_not_shift_bs_anchor(tmp_path):
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "AAA")
    _insert_bs(conn, "AAA", "total_assets", "2026-09-30", 100.0)
    _insert_bs(conn, "AAA", "cash_and_equivalents", "2026-09-30", 10.0)
    _insert_bs(conn, "AAA", "short_term_debt", "2026-09-30", 5.0)
    _insert_bs(conn, "AAA", "long_term_debt", "2026-09-30", 20.0)
    # DEI cover-page shares row — period_end = วัน cover (ใหม่กว่า BS จริง)
    _insert_bs(conn, "AAA", "shares_outstanding", "2026-12-07", 1000.0,
               tag="EntityCommonStockSharesOutstanding")
    conn.commit()
    rows = dh.data_health_rows(db_path)
    row = next(r for r in rows if r["ticker"] == "AAA")
    assert row["bs"] == "2026-09-30"      # ไม่โดน cover date ปน
    assert row["stale_parts"] == []
    conn.close()


def test_stale_debt_component_is_tag_category(tmp_path):
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "BBB")
    _insert_bs(conn, "BBB", "total_assets", "2026-09-30", 100.0)
    _insert_bs(conn, "BBB", "cash_and_equivalents", "2026-09-30", 10.0)
    _insert_bs(conn, "BBB", "long_term_debt", "2026-09-30", 20.0)
    _insert_bs(conn, "BBB", "short_term_debt", "2023-12-31", 5.0)  # ค้าง
    _insert_metric(conn, "BBB", "ttm_revenue", status="OK", method="QUARTERS")
    conn.commit()
    rows = dh.data_health_rows(db_path)
    row = next(r for r in rows if r["ticker"] == "BBB")
    assert row["category"] == dh.CATEGORY_TAG
    assert any("short_debt=2023-12-31" in p for p in row["stale_parts"])
    conn.close()


def test_halves_semiannual_is_design(tmp_path):
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "CCC", capital_model="bank")
    _insert_bs(conn, "CCC", "total_assets", "2026-03-31", 100.0)
    _insert_bs(conn, "CCC", "cash_and_equivalents", "2026-03-31", 10.0)
    _insert_bs(conn, "CCC", "short_term_debt", "2026-03-31", 5.0)
    _insert_bs(conn, "CCC", "long_term_debt", "2026-03-31", 20.0)
    _insert_metric(conn, "CCC", "ttm_revenue", status="OK", method="HALVES",
                   period_end="2026-03-31")
    conn.commit()
    rows = dh.data_health_rows(db_path)
    row = next(r for r in rows if r["ticker"] == "CCC")
    assert row["category"] == dh.CATEGORY_DESIGN
    assert "HALVES" in row["note"]
    conn.close()


def test_missing_input_quarters_is_design_not_tag(tmp_path):
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "DDD")
    _insert_bs(conn, "DDD", "total_assets", "2026-09-30", 100.0)
    _insert_bs(conn, "DDD", "cash_and_equivalents", "2026-09-30", 10.0)
    _insert_bs(conn, "DDD", "long_term_debt", "2026-09-30", 20.0)
    _insert_flow(conn, "DDD", "IS", "revenue", "2026-07-01", "2026-09-30", 50.0)
    _insert_metric(conn, "DDD", "ttm_revenue", status="NA",
                   na_reason="MISSING_INPUT")
    conn.commit()
    rows = dh.data_health_rows(db_path)
    row = next(r for r in rows if r["ticker"] == "DDD")
    assert row["category"] == dh.CATEGORY_DESIGN
    conn.close()


def test_newer_parsed_filing_is_sync_lag(tmp_path):
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "EEE")
    _insert_bs(conn, "EEE", "total_assets", "2026-08-02", 100.0)
    _insert_bs(conn, "EEE", "cash_and_equivalents", "2026-08-02", 10.0)
    _insert_bs(conn, "EEE", "short_term_debt", "2026-08-02", 5.0)
    _insert_bs(conn, "EEE", "long_term_debt", "2026-08-02", 20.0)
    _insert_flow(conn, "EEE", "IS", "revenue", "2026-05-04", "2026-08-02", 50.0)
    conn.execute(
        "INSERT INTO sec_filings (ticker, filing_id, form_type, accession_number,"
        " filed_date, period_end_date, parse_status, source_url) VALUES"
        " (?, 1, ?, ?, ?, ?, ?, 'x')",
        ("EEE", "10-K", "acc-1", "2026-12-16", "2026-11-01", "parsed"))
    conn.commit()
    rows = dh.data_health_rows(db_path)
    row = next(r for r in rows if r["ticker"] == "EEE")
    assert row["category"] == dh.CATEGORY_SYNC
    assert "pipeline_registry_sec" in row["recommend"]
    conn.close()


def test_yahoo_q_pseudo_filing_is_not_sync_lag(tmp_path):
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "FFF", capital_model="bank")
    _insert_bs(conn, "FFF", "total_assets", "2026-03-31", 100.0)
    _insert_bs(conn, "FFF", "cash_and_equivalents", "2026-03-31", 10.0)
    _insert_bs(conn, "FFF", "short_term_debt", "2026-03-31", 5.0)
    _insert_bs(conn, "FFF", "long_term_debt", "2026-03-31", 20.0)
    _insert_metric(conn, "FFF", "ttm_revenue", status="OK", method="HALVES",
                   period_end="2026-03-31")
    conn.execute(
        "INSERT INTO sec_filings (ticker, filing_id, form_type, accession_number,"
        " filed_date, period_end_date, parse_status, source_url) VALUES"
        " (?, 1, ?, ?, ?, ?, ?, 'x')",
        ("FFF", "6-K", "YAHOO_Q:FFF", "2026-12-16", "2026-09-30", "parsed"))
    conn.commit()
    rows = dh.data_health_rows(db_path)
    row = next(r for r in rows if r["ticker"] == "FFF")
    assert row["category"] == dh.CATEGORY_DESIGN   # ไม่ใช่ SYNC (pseudo Yahoo)
    conn.close()


def test_explicit_zero_one_side_real_debt_not_design(tmp_path):
    # ฝั่ง short เป็นหนี้จริง แต่ long เป็น 0-flag → ไม่ใช่ debt-free → ไม่ design
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "ACLS")
    _insert_bs(conn, "ACLS", "total_assets", "2026-09-30", 100.0)
    _insert_bs(conn, "ACLS", "cash_and_equivalents", "2026-09-30", 50.0)
    _insert_bs(conn, "ACLS", "short_term_debt", "2026-09-30", 5.0,
               tag="ShortTermBorrowings")
    _insert_bs(conn, "ACLS", "long_term_debt", "2026-09-30", 0.0,
               tag="EXPLICIT_ZERO", flags=["NO_DEBT_CONCEPT_IN_BS"])
    _insert_metric(conn, "ACLS", "ttm_revenue", status="OK", method="QUARTERS")
    conn.commit()
    row = next(r for r in dh.data_health_rows(db_path) if r["ticker"] == "ACLS")
    assert row["category"] != dh.CATEGORY_DESIGN
    conn.close()


def test_explicit_zero_rows_are_design(tmp_path):
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "ACLS")
    _insert_bs(conn, "ACLS", "total_assets", "2026-09-30", 100.0)
    _insert_bs(conn, "ACLS", "cash_and_equivalents", "2026-09-30", 50.0)
    _insert_bs(conn, "ACLS", "short_term_debt", "2026-09-30", 0.0,
               tag="EXPLICIT_ZERO", flags=["NO_DEBT_CONCEPT_IN_BS"])
    _insert_bs(conn, "ACLS", "long_term_debt", "2026-09-30", 0.0,
               tag="EXPLICIT_ZERO", flags=["NO_DEBT_CONCEPT_IN_BS"])
    _insert_metric(conn, "ACLS", "ttm_revenue", status="OK", method="QUARTERS")
    conn.commit()
    row = next(r for r in dh.data_health_rows(db_path) if r["ticker"] == "ACLS")
    assert row["category"] == dh.CATEGORY_DESIGN
    assert "หนี้ $0 (ไม่มีหนี้จริง" in row["note"]
    assert "NO_DEBT_CONCEPT_IN_BS" in row["debt_zero_flags"]
    conn.close()


def test_explicit_zero_with_cross_check_warning_is_tag(tmp_path):
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "ACLS")
    _insert_bs(conn, "ACLS", "total_assets", "2026-09-30", 100.0)
    _insert_bs(conn, "ACLS", "cash_and_equivalents", "2026-09-30", 50.0)
    _insert_bs(conn, "ACLS", "short_term_debt", "2026-09-30", 0.0,
               tag="EXPLICIT_ZERO",
               flags=["NO_DEBT_CONCEPT_IN_BS", "CROSS_CHECK_WARNING"])
    _insert_bs(conn, "ACLS", "long_term_debt", "2026-09-30", 0.0,
               tag="EXPLICIT_ZERO",
               flags=["NO_DEBT_CONCEPT_IN_BS", "CROSS_CHECK_WARNING"])
    _insert_metric(conn, "ACLS", "ttm_revenue", status="OK", method="QUARTERS")
    conn.commit()
    row = next(r for r in dh.data_health_rows(db_path) if r["ticker"] == "ACLS")
    assert row["category"] == dh.CATEGORY_TAG
    assert "residual" in row["note"]
    conn.close()


def test_debt_additive_note_informational_not_tag(tmp_path):
    # R5.4-DBA: DEBT_ADDITIVE = ข้อมูล (หนี้รวมหลายบรรทัด) ไม่ใช่ error/check
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "PM")
    _insert_bs(conn, "PM", "total_assets", "2026-09-30", 100.0)
    _insert_bs(conn, "PM", "cash_and_equivalents", "2026-09-30", 10.0)
    _insert_bs(conn, "PM", "short_term_debt", "2026-09-30", 5.853,
               tag="ShortTermBorrowings+LongTermDebtAndCapitalLeaseObligationsCurrent",
               flags=["DEBT_ADDITIVE"])
    _insert_bs(conn, "PM", "long_term_debt", "2026-09-30", 41.709,
               tag="LongTermDebtAndCapitalLeaseObligations")
    _insert_metric(conn, "PM", "ttm_revenue", status="OK", method="QUARTERS")
    conn.commit()
    row = next(r for r in dh.data_health_rows(db_path) if r["ticker"] == "PM")
    assert row["category"] == dh.CATEGORY_OK
    assert "หนี้รวมหลายบรรทัด (DEBT_ADDITIVE)" in row["note"]
    assert ("ShortTermBorrowings+LongTermDebtAndCapitalLeaseObligationsCurrent"
            in row["note"])
    conn.close()


def test_kpi_and_frame_ordering(tmp_path):
    db_path, conn = _mk(tmp_path)
    _insert_company(conn, "AAA")          # OK
    _insert_bs(conn, "AAA", "total_assets", "2026-09-30", 100.0)
    _insert_bs(conn, "AAA", "cash_and_equivalents", "2026-09-30", 10.0)
    _insert_bs(conn, "AAA", "short_term_debt", "2026-09-30", 5.0)
    _insert_bs(conn, "AAA", "long_term_debt", "2026-09-30", 20.0)
    _insert_company(conn, "BBB")          # TAG
    _insert_bs(conn, "BBB", "total_assets", "2026-09-30", 100.0)
    _insert_bs(conn, "BBB", "cash_and_equivalents", "2026-09-30", 10.0)
    _insert_bs(conn, "BBB", "long_term_debt", "2026-09-30", 20.0)
    _insert_bs(conn, "BBB", "short_term_debt", "2023-12-31", 5.0)
    conn.commit()
    rows = dh.data_health_rows(db_path)
    kpi = dh.data_health_kpi(rows)
    assert kpi == {"total": 2, "ok": 1, "design": 0, "check": 1}
    frame = dh.data_health_frame(rows)
    assert frame[0]["Ticker"] == "BBB"    # ปัญหาเรียงก่อน
    conn.close()
