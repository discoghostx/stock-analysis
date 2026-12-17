#!/usr/bin/env python
"""Round 4 — ADR pipeline tests (schema, polling, gates, FX, TTM)."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import calc_engine, ingestor  # noqa: E402
from src.database import init_db  # noqa: E402

failures: list[str] = []
checks = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global checks
    checks += 1
    if condition:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f"  [{detail}]" if detail else ""))
        failures.append(name)


def fresh_db() -> tuple[str, Path]:
    td = tempfile.mkdtemp()
    path = Path(td) / "adr_test.db"
    init_db(path)
    return td, path


def add_company(conn: sqlite3.Connection, ticker: str, *, ratio: float = 1.0,
                currency: str = "USD", standard: str = "IFRS",
                fye: str = "12-31") -> None:
    conn.execute(
        "INSERT INTO companies (ticker, cik, company_name, security_type,"
        " reporting_currency, trading_currency, adr_ratio, capital_model,"
        " fiscal_year_end, accounting_standard)"
        " VALUES (?, '0000000001', ?, 'ADR', ?, 'USD', ?, 'standard', ?, ?)",
        (ticker, f"{ticker} Corp", currency, ratio, fye, standard),
    )


def add_filing(conn: sqlite3.Connection, ticker: str, accession: str, form: str,
               filed: str, period_end: str) -> int:
    cur = conn.execute(
        "INSERT INTO sec_filings (ticker, accession_number, form_type, filed_date,"
        " period_end_date, source_url, parse_status)"
        " VALUES (?,?,?,?,?,?,'parsed')",
        (ticker, accession, form, filed, period_end, "https://example.test/" + accession),
    )
    return int(cur.lastrowid)


def add_fact(conn: sqlite3.Connection, ticker: str, filing_id: int, stmt: str,
             item: str, ptype: str, period_end: str, value: float,
             *, start: str | None = None, duration: int | None = None,
             source: str | None = None, status: str = "ACTIVE",
             remark: str | None = None, currency: str = "USD",
             fy: int | None = None, fp: str | None = None) -> None:
    end_year = int(period_end[:4])
    row = {
        "ticker": ticker, "filing_id": filing_id, "statement_type": stmt,
        "line_item": item, "period_type": ptype, "period_end_date": period_end,
        "period_start_date": start, "duration_days": duration,
        "fiscal_year": fy if fy is not None else end_year,
        "fiscal_period": fp or ("FY" if ptype == "Y" else ("Q" + str((int(period_end[5:7]) - 1) // 3 + 1))),
        "unit_basis": "currency_amount", "raw_value_local": value,
        "value_local": value, "de_cumulation": "DIRECT_QUARTER" if ptype == "Q" else "FY_DIRECT",
        "fx_to_usd": 1.0, "value_usd": value, "reporting_currency": currency,
        "source_taxonomy": "custom", "source_tag": "SEC", "quality_flag": "OK",
        "quality_flags": "[]", "notes": remark, "accounting_standard": "IFRS",
        "filed_date": period_end, "source": source or ("SEC_20F" if form_is_annual(conn, filing_id) else "SEC_6K"),
        "status": status, "remark": remark,
    }
    ingestor._upsert_canonical(conn, row)


def form_is_annual(conn, filing_id):
    row = conn.execute("SELECT form_type FROM sec_filings WHERE filing_id=?", (filing_id,)).fetchone()
    return bool(row and str(row[0]).upper().startswith(("20-F", "40-F", "10-K")))


def make_record(period_end: str, start: str, duration: int = 91, *,
                local: dict | None = None, usd: dict | None = None,
                eps_local: float | None = None, eps_usd: float | None = None,
                fx: float = 1.0, currency: str = "USD") -> dict:
    local = local if local is not None else {
        "revenue": 100.0, "net_income": 20.0, "ocf": 30.0,
    }
    usd = usd if usd is not None else {k: v * fx for k, v in local.items()}
    return {
        "period_end": date.fromisoformat(period_end),
        "period_start": date.fromisoformat(start),
        "duration_days": duration, "fx_to_usd": fx, "currency": currency,
        "local": local, "usd": usd, "eps_local": eps_local, "eps_usd": eps_usd,
    }


def main() -> int:
    print("=== Round 4 — ADR pipeline tests ===")

    # 1) Schema compatibility
    td, path = fresh_db()
    conn = sqlite3.connect(path)
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    cols = [r[1] for r in conn.execute("PRAGMA table_info(canonical_financials)")]
    conn.close()
    check("schema keeps user_version=12", sqlite3.connect(path).execute("PRAGMA user_version").fetchone()[0] == 12)
    check("adr_sync_state exists", "adr_sync_state" in tables)
    check("canonical metadata columns added", {"source", "status", "remark"} <= set(cols))

    # 2) Adaptive polling
    check("days_since_fye day 60", ingestor.compute_days_since_fye("12-31", date(2027, 3, 1)) == 60)
    check("polling 24h in filing season", ingestor.adr_poll_interval_hours("12-31", date(2027, 3, 1)) == 24)
    check("polling 7d off season", ingestor.adr_poll_interval_hours("12-31", date(2027, 7, 1)) == 168)
    state = {"last_sec_check_at": "2027-02-28T23:00:00Z"}
    check("poll not due within 24h", not ingestor._adr_poll_due(state, "12-31", datetime(2027, 2, 28, 23, 30, tzinfo=timezone.utc)))
    check("poll due after 24h", ingestor._adr_poll_due(state, "12-31", datetime(2027, 3, 1, 23, 30, tzinfo=timezone.utc)))

    # 3) Period-FX averaging + Yahoo records (no raw EPS)
    orig_fx_series = ingestor._fx_series
    try:
        ingestor._fx_series = lambda currency, earliest=None: (
            [date(2026, 7, 1), date(2026, 8, 1), date(2026, 9, 29)],
            [0.030, 0.032, 0.034], "TWDUSD=X",
        )
        fx = ingestor._period_fx_to_usd("TWD", date(2026, 7, 1), date(2026, 9, 30))
        check("Period-FX average over quarter", fx is not None and abs(fx - (0.030 + 0.032 + 0.034) / 3) < 1e-9, repr(fx))
        check("USD FX is 1.0", ingestor._period_fx_to_usd("USD", date(2026, 1, 1), date(2026, 3, 31)) == 1.0)
        import pandas as pd
        inc = pd.DataFrame(
            {pd.Timestamp("2026-09-30"): [1494.24, 763.06, 329.0],
             pd.Timestamp("2026-06-30"): [1270.0, 600.0, 280.0]},
            index=["Total Revenue", "Net Income", "Operating Cash Flow"],
        )
        cf = pd.DataFrame(
            {pd.Timestamp("2026-09-30"): [500.0, -200.0],
             pd.Timestamp("2026-06-30"): [450.0, -180.0]},
            index=["Operating Cash Flow", "Capital Expenditure"],
        )
        fake_handle = SimpleNamespace(info={"financialCurrency": "TWD", "sharesOutstanding": 100.0,
                                            "trailingEps": 999.0, "forwardEps": 888.0},
                                      quarterly_income_stmt=inc, quarterly_cashflow=cf)
        records = ingestor.fetch_yahoo_quarterly_records(
            "TSM", "TWD", adr_ratio=5.0, adr_shares=100.0, handle=fake_handle)
        q3 = [r for r in records if r["period_end"] == date(2026, 9, 30)][0]
        check("Yahoo native currency -> USD", abs(q3["usd"]["revenue"] - 1494.24 * fx) < 1e-6)
        check("EPS derived from NI (USD) / ADR shares", abs(q3["eps_usd"] - (763.06 * fx) / 100.0) < 1e-9)
        check("EPS ignores raw Yahoo trailingEps", abs(q3["eps_usd"] - 999.0) > 1)
    finally:
        ingestor._fx_series = orig_fx_series

    # 4) Gate 1 — 6K_IMAGE skips SEC and uses Yahoo
    td, path = fresh_db()
    conn = ingest_conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    add_company(conn, "ASML", ratio=1.0, currency="EUR", standard="US_GAAP", fye="12-31")
    conn.execute(
        "INSERT INTO adr_sync_state (ticker, fye_mmdd, sec_format_type,"
        " last_20f_accession, last_20f_period_end)"
        " VALUES ('ASML','12-31','6K_IMAGE','20F-OLD','2025-12-31')")
    add_filing(conn, "ASML", "20F-OLD", "20-F", "2026-02-20", "2025-12-31")
    # existing FY reference
    fid = 1
    add_fact(conn, "ASML", fid, "IS", "revenue", "Y", "2025-12-31", 32000.0,
             start="2025-01-01", duration=365, source="SEC_20F")
    conn.commit(); conn.close()

    calls = {"yahoo": 0, "sec": 0}

    def fake_yahoo(ticker, cur, ratio, shares, handle=None):
        calls["yahoo"] += 1
        return [
            make_record("2025-12-31", "2025-10-01", local={"revenue": 9000.0, "net_income": 2500.0}, fx=1.1, currency="EUR"),
            make_record("2026-03-31", "2026-01-01", local={"revenue": 9500.0, "net_income": 2600.0}, fx=1.12, currency="EUR"),
            make_record("2026-06-30", "2026-04-01", local={"revenue": 10000.0, "net_income": 2800.0}, fx=1.13, currency="EUR"),
            make_record("2026-09-30", "2026-07-01", local={"revenue": 11000.0, "net_income": 3000.0}, fx=1.15, currency="EUR", eps_local=3.0, eps_usd=3.5),
        ]

    def fake_sec_extract(*a, **k):
        calls["sec"] += 1
        raise AssertionError("Gate 1 must skip SEC extraction for 6K_IMAGE")

    old_meta = ingestor.fetch_latest_adr_annual_metadata
    old_yahoo = ingestor.fetch_yahoo_quarterly_records
    old_extract = ingestor._extract_filing_facts
    old_recompute = ingestor.recompute_adr_metrics
    try:
        ingestor.fetch_latest_adr_annual_metadata = lambda t: {
            "accession_number": "20F-OLD", "form_type": "20-F",
            "period_end_date": "2025-12-31", "filed_date": "2026-02-20",
        }
        ingestor.fetch_yahoo_quarterly_records = fake_yahoo
        ingestor._extract_filing_facts = fake_sec_extract
        ingestor.recompute_adr_metrics = lambda c, t: {"ok": True, "metrics": 0}
        res = ingestor.auto_sync_adr("ASML", force=True, now=datetime(2026, 12, 16, tzinfo=timezone.utc), db_path=path)
        check("ASML 6K_IMAGE gate result", res.get("gate") == "GATE1_6K_IMAGE_YAHOO", str(res))
        check("ASML SEC extraction skipped", calls["sec"] == 0)
        check("ASML Yahoo fetched", calls["yahoo"] == 1)
    finally:
        ingestor.fetch_latest_adr_annual_metadata = old_meta
        ingestor.fetch_yahoo_quarterly_records = old_yahoo
        ingestor._extract_filing_facts = old_extract
        ingestor.recompute_adr_metrics = old_recompute
    conn = sqlite3.connect(path); conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT period_end_date, period_type, line_item, source, status, remark FROM canonical_financials"
        " WHERE ticker='ASML' AND line_item='revenue' ORDER BY period_end_date, period_type").fetchall()
    by_p = {(r["period_end_date"], r["period_type"]): dict(r) for r in rows}
    check("ASML Yahoo Q newer active", by_p[("2026-09-30", "Q")]["source"] == "YAHOO_Q"
          and by_p[("2026-09-30", "Q")]["status"] == "ACTIVE"
          and by_p[("2026-09-30", "Q")]["remark"] == "Yahoo Quarterly", str(by_p))
    check("ASML Yahoo Q older/equal FY superseded", by_p[("2025-12-31", "Q")]["status"] == "SUPERSEDED", str(by_p.get(("2025-12-31", "Q"))))
    check("ASML SEC 20-F FY kept active", by_p[("2025-12-31", "Y")]["source"] == "SEC_20F"
          and by_p[("2025-12-31", "Y")]["status"] == "ACTIVE", str(by_p))
    check("ASML remark helper", ingestor.ttm_source_remark(conn, "ASML") == "Yahoo Quarterly")
    conn.close()

    # 5) Gate 3 — TSM SEC 6-K + Yahoo OCF partial patch
    td, path = fresh_db()
    conn = sqlite3.connect(path)
    add_company(conn, "TSM", ratio=5.0, currency="TWD", standard="IFRS", fye="12-31")
    conn.execute("INSERT INTO adr_sync_state (ticker, fye_mmdd, sec_format_type,"
                 " last_20f_accession, last_20f_period_end)"
                 " VALUES ('TSM','12-31','6K_HTML','20F-TSM','2025-12-31')")
    fid_y = add_filing(conn, "TSM", "20F-TSM", "20-F", "2026-04-15", "2025-12-31")
    add_fact(conn, "TSM", fid_y, "IS", "revenue", "Y", "2025-12-31", 4000.0,
             start="2025-01-01", duration=365, source="SEC_20F")
    fid_q = add_filing(conn, "TSM", "6K-TSM-Q3", "6-K", "2026-11-13", "2026-09-30")
    add_fact(conn, "TSM", fid_q, "IS", "revenue", "Q", "2026-09-30", 1000.0,
             start="2026-07-01", duration=92, source="SEC_6K")
    add_fact(conn, "TSM", fid_q, "IS", "net_income", "Q", "2026-09-30", 500.0,
             start="2026-07-01", duration=92, source="SEC_6K")
    conn.commit(); conn.close()

    fields = {}
    old_meta = ingestor.fetch_latest_adr_annual_metadata
    old_qmeta = ingestor.fetch_latest_adr_quarter_metadata
    old_extract = ingestor._extract_filing_facts
    old_yahoo = ingestor.fetch_yahoo_quarterly_records
    old_recompute = ingestor.recompute_adr_metrics
    try:
        fields["q"] = {"accession_number": "6K-TSM-Q3", "form_type": "6-K",
                       "period_end_date": "2026-09-30", "filed_date": "2026-11-13"}
        ingestor.fetch_latest_adr_annual_metadata = lambda t: {
            "accession_number": "20F-TSM", "form_type": "20-F",
            "period_end_date": "2025-12-31", "filed_date": "2026-04-15"}
        ingestor.fetch_latest_adr_quarter_metadata = lambda t: fields["q"]
        ingestor._extract_filing_facts = lambda *a, **k: (_ for _ in ()).throw(AssertionError("no SEC HTML in stub"))
        ingestor.fetch_yahoo_quarterly_records = lambda *a, **k: [
            make_record("2026-09-30", "2026-07-01", fx=1.0,
                        local={"revenue": 1000.0, "net_income": 500.0, "ocf": 300.0})]
        ingestor.recompute_adr_metrics = lambda c, t: {"ok": True, "metrics": 0}
        res = ingestor.auto_sync_adr("TSM", force=True, now=datetime(2026, 12, 16, tzinfo=timezone.utc), db_path=path)
        check("TSM partial gate result", res.get("gate") == "GATE3_SEC_6K_PLUS_YAHOO_OCF", str(res))
        check("TSM partial remark", res.get("remark") == "SEC 6-K + Yahoo OCF", str(res))
    finally:
        ingestor.fetch_latest_adr_annual_metadata = old_meta
        ingestor.fetch_latest_adr_quarter_metadata = old_qmeta
        ingestor._extract_filing_facts = old_extract
        ingestor.fetch_yahoo_quarterly_records = old_yahoo
        ingestor.recompute_adr_metrics = old_recompute
    conn = sqlite3.connect(path); conn.row_factory = sqlite3.Row
    ocf = conn.execute(
        "SELECT source, remark, status, value_usd FROM canonical_financials"
        " WHERE ticker='TSM' AND line_item='ocf' AND period_end_date='2026-09-30'").fetchone()
    rev = conn.execute(
        "SELECT source, remark FROM canonical_financials"
        " WHERE ticker='TSM' AND line_item='revenue' AND period_end_date='2026-09-30'").fetchone()
    check("TSM OCF filled from Yahoo", ocf is not None and ocf["source"] == "YAHOO_Q"
          and ocf["remark"] == "SEC 6-K + Yahoo OCF" and abs(ocf["value_usd"] - 300.0) < 1e-6, str(dict(ocf) if ocf else None))
    check("TSM SEC 6-K revenue remark tagged", rev is not None and rev["source"] == "SEC_6K"
          and rev["remark"] == "SEC 6-K + Yahoo OCF", str(dict(rev) if rev else None))
    conn.close()

    # 6) Gate 3 — GFS 10-Q XBRL complete, no Yahoo call
    td, path = fresh_db()
    conn = sqlite3.connect(path)
    add_company(conn, "GFS", ratio=1.0, currency="USD", standard="US_GAAP")
    conn.execute("INSERT INTO adr_sync_state (ticker, fye_mmdd, sec_format_type,"
                 " last_20f_accession, last_20f_period_end)"
                 " VALUES ('GFS','12-31','10Q_XBRL','20F-GFS','2025-12-31')")
    fid_y = add_filing(conn, "GFS", "20F-GFS", "20-F", "2026-02-20", "2025-12-31")
    add_fact(conn, "GFS", fid_y, "IS", "revenue", "Y", "2025-12-31", 4000.0,
             start="2025-01-01", duration=365, source="SEC_20F")
    for item, val in (("revenue", 1000.0), ("net_income", 100.0), ("ocf", 150.0)):
        add_fact(conn, "GFS", fid_y, "IS" if item != "ocf" else "CF", item, "Q",
                 "2026-09-30", val, start="2026-07-01", duration=92, source="SEC_10Q")
    conn.commit(); conn.close()
    old_meta = ingestor.fetch_latest_adr_annual_metadata
    old_qmeta = ingestor.fetch_latest_adr_quarter_metadata
    old_extract = ingestor._extract_filing_facts
    old_yahoo = ingestor.fetch_yahoo_quarterly_records
    old_recompute = ingestor.recompute_adr_metrics
    try:
        ingestor.fetch_latest_adr_annual_metadata = lambda t: {
            "accession_number": "20F-GFS", "form_type": "20-F",
            "period_end_date": "2025-12-31", "filed_date": "2026-02-20"}
        ingestor.fetch_latest_adr_quarter_metadata = lambda t: {
            "accession_number": "10Q-GFS-Q3", "form_type": "10-Q",
            "period_end_date": "2026-09-30", "filed_date": "2026-11-04",
            "filing": SimpleNamespace(form="10-Q")}
        ingestor._extract_filing_facts = lambda *a, **k: SimpleNamespace(
            raw_facts=[], error="", status="parsed")
        ingestor.fetch_yahoo_quarterly_records = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("GFS complete must not call Yahoo"))
        ingestor.recompute_adr_metrics = lambda c, t: {"ok": True, "metrics": 0}
        res = ingestor.auto_sync_adr("GFS", force=True, now=datetime(2026, 12, 16, tzinfo=timezone.utc), db_path=path)
        check("GFS full SEC gate", res.get("gate") == "GATE3_SEC_COMPLETE", str(res))
        check("GFS Remark None", res.get("remark") is None, str(res.get("remark")))
    finally:
        ingestor.fetch_latest_adr_annual_metadata = old_meta
        ingestor.fetch_latest_adr_quarter_metadata = old_qmeta
        ingestor._extract_filing_facts = old_extract
        ingestor.fetch_yahoo_quarterly_records = old_yahoo
        ingestor.recompute_adr_metrics = old_recompute

    # 7) Gate 4 — scale reject
    check("Gate4 accepts 1.0x", ingestor.gate4_scale_ok(25.0, 100.0))
    check("Gate4 rejects >5x", not ingestor.gate4_scale_ok(126.0, 100.0))
    check("Gate4 rejects <0.2x", not ingestor.gate4_scale_ok(4.0, 100.0))

    # 8) 20-F trigger simulation: new accession, mark old Yahoo SUPERSEDED,
    # keep newer active, YTD TTM formula uses superseded prior-year Qs.
    td, path = fresh_db()
    conn = sqlite3.connect(path)
    add_company(conn, "TSM", ratio=5.0, currency="TWD", standard="IFRS")
    conn.execute(
        "INSERT INTO adr_sync_state (ticker, fye_mmdd, sec_format_type,"
        " last_20f_accession, last_20f_period_end, last_sec_check_at)"
        " VALUES ('TSM','12-31','6K_HTML','20F-OLD','2024-12-31','2026-12-16T00:00:00Z')")
    fid_20 = add_filing(conn, "TSM", "20F-NEW", "20-F", "2026-04-15", "2025-12-31")
    add_fact(conn, "TSM", fid_20, "IS", "revenue", "Y", "2025-12-31", 100.0,
             start="2025-01-01", duration=365, source="SEC_20F", fy=2025, fp="FY")
    yfid = ingestor._ensure_yahoo_filing_row(conn, "TSM", "2026-09-30", date(2026, 12, 16))
    for p_end, start, dur, val, status in (
        ("2025-03-31", "2025-01-01", 90, 25.0, "ACTIVE"),
        ("2025-06-30", "2025-04-01", 91, 15.0, "ACTIVE"),
        ("2026-03-31", "2026-01-01", 90, 30.0, "ACTIVE"),
        ("2026-06-30", "2026-04-01", 91, 20.0, "ACTIVE"),
    ):
        add_fact(conn, "TSM", yfid, "IS", "revenue", "Q", p_end, val,
                 start=start, duration=dur, source="YAHOO_Q", status=status,
                 remark="Yahoo Quarterly")
    conn.commit(); conn.close()
    old_meta = ingestor.fetch_latest_adr_annual_metadata
    old_extract = ingestor._extract_filing_facts
    old_yahoo = ingestor.fetch_yahoo_quarterly_records
    old_recompute = ingestor.recompute_adr_metrics
    try:
        ingestor.fetch_latest_adr_annual_metadata = lambda t: {
            "accession_number": "20F-NEW", "form_type": "20-F",
            "period_end_date": "2025-12-31", "filed_date": "2026-04-15"}
        ingestor.recompute_adr_metrics = lambda c, t: {"ok": True, "metrics": 0}
        res = ingestor.auto_sync_adr("TSM", force=True, now=datetime(2026, 12, 16, tzinfo=timezone.utc), db_path=path)
        check("20-F trigger ran", res.get("gate") == "20F_TRIGGER", str(res))
        check("20-F trigger no errors", not res.get("errors"), str(res.get("errors")))
    finally:
        ingestor.fetch_latest_adr_annual_metadata = old_meta
        ingestor._extract_filing_facts = old_extract
        ingestor.fetch_yahoo_quarterly_records = old_yahoo
        ingestor.recompute_adr_metrics = old_recompute
    conn = sqlite3.connect(path); conn.row_factory = sqlite3.Row
    state = dict(conn.execute("SELECT * FROM adr_sync_state WHERE ticker='TSM'").fetchone())
    qrows = {r["period_end_date"]: r["status"] for r in conn.execute(
        "SELECT period_end_date, status FROM canonical_financials"
        " WHERE ticker='TSM' AND source='YAHOO_Q' AND period_type='Q'")}
    check("state last_20f_accession updated", state["last_20f_accession"] == "20F-NEW", str(state))
    check("old Yahoo Q <= FY superseded", qrows.get("2025-03-31") == "SUPERSEDED" and qrows.get("2025-06-30") == "SUPERSEDED", str(qrows))
    check("newer Yahoo Q active", qrows.get("2026-03-31") == "ACTIVE" and qrows.get("2026-06-30") == "ACTIVE", str(qrows))
    ttm_value = calc_engine._ttm_line(conn, "TSM", "IS", "revenue")
    check("TTM uses FY + YTD_curr - YTD_prev without double count", ttm_value is not None and abs(ttm_value - 110.0) < 1e-6, repr(ttm_value))
    conn.close()

    print(f"\n{checks - len(failures)}/{checks} checks passed")
    if failures:
        print("FAILED:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
