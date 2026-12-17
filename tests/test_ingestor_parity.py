#!/usr/bin/env python
"""Step 4 — Data Ingestion & DB Persistence parity test (real network).

รัน:  python tests/test_ingestor_parity.py

ทดสอบกับหุ้นจริง 4 ตัว: AVGO (US, non-calendar FY), TSM (ADR/TWD, 20-F+6-K, ratio 5),
GFS (ADR/USD), JPM (FINANCIAL/bank)

หมายเหตุ: เทสต์นี้ "รีเซ็ต" ข้อมูลของ 4 ticker นี้และ macro_rates แล้วดึงใหม่จริง
        (data/stock_analysis.db เป็น dev database; ไม่แตะ repo อื่น)

ตรวจสอบ:
- Registry / SEC / canonical / fundamental_metrics (TX-1)
- macro_rates TTL 7 วัน (TX-2)
- market_daily (TX-3)
- รอบที่ 2: Gatekeeper 'Already' ข้าม SEC (0 EDGAR calls) และ macro cache HIT (0 calls)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database import get_connection, init_db  # noqa: E402
from src.ingestor import (  # noqa: E402
    api_calls,
    pipeline_macro,
    pipeline_market_daily,
    pipeline_registry_sec,
    reset_api_calls,
    verify_schema_contract,
)

TICKERS = ("AVGO", "TSM", "GFS", "JPM")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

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


def fmt(value, digits: int = 2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return str(value)


def reset_data() -> None:
    conn = get_connection()
    try:
        verify_schema_contract(conn)
        conn.execute("DELETE FROM companies WHERE ticker IN (?,?,?,?)", TICKERS)
        conn.execute("DELETE FROM macro_rates")
        conn.commit()
    finally:
        conn.close()


def metric(conn, ticker: str, name: str):
    row = conn.execute(
        "SELECT metric_value, status, na_reason FROM fundamental_metrics"
        " WHERE ticker=? AND metric_name=? ORDER BY computed_at DESC LIMIT 1",
        (ticker, name),
    ).fetchone()
    return (row["metric_value"], row["status"], row["na_reason"]) if row else (None, None, None)


def fetch_table(conn, sql: str, params=()) -> list:
    return [dict(row) for row in conn.execute(sql, params)]


def main() -> int:
    print("=== Step 4 — Ingestor parity (real SEC / yfinance / FRED) ===")
    init_db()

    conn = get_connection()
    try:
        counts = {
            table: len(list(conn.execute(f'PRAGMA table_info("{table}")')))
            for table in ("companies", "sec_filings", "canonical_financials",
                          "fundamental_metrics", "market_daily", "macro_rates")
        }
    finally:
        conn.close()
    print(f"schema contract (ingestor ↔ SQLite): {counts}")
    check("schema: 6 ตาราง / จำนวนคอลัมน์ตรงสเปก (23/17/29/12/30/6)",
          counts == {"companies": 23, "sec_filings": 17, "canonical_financials": 29,
                     "fundamental_metrics": 12, "market_daily": 30, "macro_rates": 6},
          str(counts))

    reset_data()
    reset_api_calls()

    # ------------------------------------------------------------------ RUN 1
    print("\n[Run 1] fresh ingestion (companies ถูกล้างเพื่อบังคับเส้นทาง New)")
    run1 = {ticker: pipeline_registry_sec(ticker) for ticker in TICKERS}
    macro1 = pipeline_macro()
    market1 = pipeline_market_daily(TICKERS)
    calls1 = api_calls()
    print(f"  API calls run1: {calls1}")

    for ticker in TICKERS:
        stats = run1[ticker]
        print(
            f"  {ticker}: gate={stats['gate']} filings={stats['filings']} "
            f"facts={stats['facts']} canonical={stats['canonical_rows']} "
            f"metrics={stats['metrics']} ttm={stats.get('ttm_method')}"
        )
        if stats["errors"]:
            print(f"    errors: {stats['errors']}")

    check("run1: ทั้ง 4 ticker เข้าเส้นทาง NEW",
          all(run1[t]["gate"] == "NEW" for t in TICKERS),
          str({t: run1[t]["gate"] for t in TICKERS}))
    check("run1: ทั้ง 4 ticker parse SEC สำเร็จ",
          all(run1[t]["filings"] > 0 and run1[t]["canonical_rows"] > 0 for t in TICKERS))
    check("run1: edgar มีการเรียกจริง", calls1["edgar"] > 0, str(calls1))
    check("run1: macro cache MISS และดึงข้อมูล",
          macro1["cache"] == "MISS" and macro1["rows"] >= 4, str(macro1))
    check("run1: market_daily ครบ 4 ticker", market1["rows"] == 4, str(market1))

    conn = get_connection()
    try:
        verify_schema_contract(conn)
        companies = {row["ticker"]: row for row in conn.execute("SELECT * FROM companies")}

        # ---------------------------------------------------------- registry
        print("\n--- Companies (จาก SQL) ---")
        print(f"{'ticker':6} {'type':4} {'ccy':4} {'ratio':>6} {'model':9} {'FYE':6} "
              f"{'filings':>7} {'canon':>6} {'metrics':>7}")
        for ticker in TICKERS:
            row = companies[ticker]
            count_filings = conn.execute(
                "SELECT COUNT(*) FROM sec_filings WHERE ticker=?", (ticker,)).fetchone()[0]
            count_canon = conn.execute(
                "SELECT COUNT(*) FROM canonical_financials WHERE ticker=?", (ticker,)).fetchone()[0]
            count_metrics = conn.execute(
                "SELECT COUNT(*) FROM fundamental_metrics WHERE ticker=?", (ticker,)).fetchone()[0]
            print(f"{ticker:6} {row['security_type']:4} {row['reporting_currency']:4} "
                  f"{row['adr_ratio']:>6.2f} {row['capital_model']:9} "
                  f"{str(row['fiscal_year_end']):6} {count_filings:>7} {count_canon:>6} {count_metrics:>7}")

        avgo = companies["AVGO"]
        tsm = companies["TSM"]
        gfs = companies["GFS"]
        jpm = companies["JPM"]

        check("AVGO: US / USD / asset_light / FYE 11-01",
              avgo["security_type"] == "US" and avgo["reporting_currency"] == "USD"
              and avgo["capital_model"] == "asset_light" and avgo["fiscal_year_end"] == "11-01",
              str(dict(avgo)))
        check("TSM: ADR / TWD / adr_ratio 5 / asset_heavy",
              tsm["security_type"] == "ADR" and tsm["reporting_currency"] == "TWD"
              and abs(tsm["adr_ratio"] - 5.0) < 1e-9 and tsm["capital_model"] == "asset_heavy",
              str(dict(tsm)))
        check("GFS: ADR / USD (fx forced) / ratio 1",
              gfs["security_type"] == "ADR" and gfs["reporting_currency"] == "USD"
              and abs(gfs["adr_ratio"] - 1.0) < 1e-9)
        check("JPM: US / bank (FINANCIAL)", jpm["capital_model"] == "bank")

        # ---------------------------------------------------------- filings
        tsm_20f = conn.execute(
            "SELECT COUNT(*) FROM sec_filings WHERE ticker='TSM' AND form_type='20-F' AND parse_status='parsed'"
        ).fetchone()[0]
        tsm_6k = conn.execute(
            "SELECT COUNT(*) FROM sec_filings WHERE ticker='TSM' AND form_type='6-K'"
        ).fetchone()[0]
        tsm_6k_flagged = conn.execute(
            "SELECT COUNT(*) FROM sec_filings WHERE ticker='TSM' AND form_type='6-K'"
            " AND quality_flags LIKE '%6K_HTML_UNAUDITED%'"
        ).fetchone()[0]
        check("TSM: มี 20-F parsed", tsm_20f >= 1, str(tsm_20f))
        check("TSM: มี 6-K และติด flag 6K_HTML_UNAUDITED",
              tsm_6k >= 1 and tsm_6k_flagged == tsm_6k, f"{tsm_6k}/{tsm_6k_flagged}")

        for ticker, form in (("AVGO", "10-K"), ("AVGO", "10-Q"), ("JPM", "10-K"), ("JPM", "10-Q"),
                             ("GFS", "20-F")):
            count = conn.execute(
                "SELECT COUNT(*) FROM sec_filings WHERE ticker=? AND form_type=? AND parse_status='parsed'",
                (ticker, form)).fetchone()[0]
            check(f"{ticker}: มี {form} parsed", count >= 1, str(count))

        # ---------------------------------------------------------- ADR math
        tsm_rev = conn.execute(
            "SELECT value_local, fx_to_usd, value_usd FROM canonical_financials"
            " WHERE ticker='TSM' AND line_item='revenue' AND period_type='Y'"
            " ORDER BY period_end_date DESC LIMIT 1").fetchone()
        tsm_eps = conn.execute(
            "SELECT value_local, fx_to_usd, value_usd FROM canonical_financials"
            " WHERE ticker='TSM' AND line_item='eps_diluted' AND period_type='Y'"
            " ORDER BY period_end_date DESC LIMIT 1").fetchone()
        if tsm_rev and tsm_eps and tsm_rev["value_local"] and tsm_eps["value_local"]:
            rev_ratio = tsm_rev["value_usd"] / (tsm_rev["value_local"] * tsm_rev["fx_to_usd"])
            eps_ratio = tsm_eps["value_usd"] / (tsm_eps["value_local"] * tsm_eps["fx_to_usd"])
            check("TSM: revenue = fx เท่านั้น (ไม่คูณ adr_ratio)", abs(rev_ratio - 1.0) < 1e-6,
                  f"ratio={rev_ratio}")
            check("TSM: EPS = fx × adr_ratio (5)", abs(eps_ratio - 5.0) < 1e-6, f"ratio={eps_ratio}")
        else:
            check("TSM: พบ revenue/eps สำหรับตรวจ ADR math", False)

        gfs_fx = conn.execute(
            "SELECT MIN(fx_to_usd), MAX(fx_to_usd), COUNT(*) FROM canonical_financials WHERE ticker='GFS'"
        ).fetchone()
        gfs_flags = conn.execute(
            "SELECT COUNT(*) FROM canonical_financials WHERE ticker='GFS'"
            " AND quality_flags LIKE '%FX_FORCED_USD%'"
        ).fetchone()[0]
        check("GFS: fx_to_usd = 1.0 ทุกแถว", gfs_fx[0] == 1.0 and gfs_fx[1] == 1.0,
              f"min={gfs_fx[0]} max={gfs_fx[1]}")
        check("GFS: มี flag FX_FORCED_USD", gfs_flags > 0, str(gfs_flags))

        jpm_gross = conn.execute(
            "SELECT COUNT(*) FROM canonical_financials WHERE ticker='JPM' AND line_item='gross_profit'"
        ).fetchone()[0]
        check("JPM: bank ไม่มี gross_profit ที่ derive", jpm_gross == 0, str(jpm_gross))

        # ---------------------------------------------------------- metrics
        print("\n--- Fundamental metrics (snapshot ล่าสุด) ---")
        print(f"{'ticker':6} {'ttm_rev($B)':>12} {'roe%':>7} {'roic%':>7} {'fcf($B)':>9} "
              f"{'D/E':>6} {'int_cov':>8} {'epsCAGR3y%':>11} {'method':>9}")
        metric_rows = {}

        def cell(values: dict, name: str, scale: float = 1.0) -> str:
            value, status, _reason = values[name]
            return "—" if value is None else fmt(value * scale)

        for ticker in TICKERS:
            values = {name: metric(conn, ticker, name) for name in
                      ("ttm_revenue", "roe", "roic", "ttm_fcf", "debt_to_equity",
                       "interest_coverage", "eps_cagr_3y")}
            metric_rows[ticker] = values
            print(
                f"{ticker:6} {cell(values, 'ttm_revenue', 1e-9):>12} "
                f"{cell(values, 'roe', 100):>7} "
                f"{cell(values, 'roic', 100):>7} "
                f"{cell(values, 'ttm_fcf', 1e-9):>9} "
                f"{cell(values, 'debt_to_equity'):>6} "
                f"{cell(values, 'interest_coverage'):>8} "
                f"{cell(values, 'eps_cagr_3y', 100):>11} "
                f"{run1[ticker].get('ttm_method'):>9}"
            )

        check("AVGO: roe/roic/fcf = OK",
              all(metric_rows["AVGO"][k][1] == "OK" for k in ("roe", "roic", "ttm_fcf")))
        check("AVGO: ttm_method = QUARTERS", run1["AVGO"].get("ttm_method") == "QUARTERS")
        check("JPM: roic = NA MODEL_NOT_MEANINGFUL",
              metric_rows["JPM"]["roic"][1] == "NA"
              and metric_rows["JPM"]["roic"][2] == "MODEL_NOT_MEANINGFUL")
        check("JPM: ttm_fcf = NA MODEL_NOT_MEANINGFUL",
              metric_rows["JPM"]["ttm_fcf"][1] == "NA"
              and metric_rows["JPM"]["ttm_fcf"][2] == "MODEL_NOT_MEANINGFUL")
        check("JPM: roe = OK", metric_rows["JPM"]["roe"][1] == "OK")
        check("TSM: 3Y EPS CAGR คำนวณได้", metric_rows["TSM"]["eps_cagr_3y"][1] == "OK")
        # Round 5.1 (Step 1): parity รันเฉพาะ registry pipeline (ไม่รัน ADR sync)
        # → หลัง reset TSM ไม่มีแถว Q เลย → FY_PROXY เป็นค่าที่ถูกต้องใน scope นี้;
        # ADR sync (แยกขั้นตอน) จะ backfill quarters จาก Yahoo และคืน QUARTERS
        # ภายหลัง — อย่าแก้ pin นี้ให้เป็น QUARTERS
        check("TSM: ttm_method = FY_PROXY", run1["TSM"].get("ttm_method") == "FY_PROXY")
        check("GFS: ROE คำนวณได้ (OK/DEGRADED จาก FY proxy)",
              metric_rows["GFS"]["roe"][0] is not None
              and metric_rows["GFS"]["roe"][1] in ("OK", "DEGRADED"))

        # ---------------------------------------------------------- market
        print("\n--- market_daily (ล่าสุด) ---")
        market_rows = fetch_table(
            conn,
            "SELECT ticker, price_date, close_price_usd, forward_eps_usd, growth_estimate,"
            " earnings_date, fetch_status FROM market_daily"
            " WHERE ticker IN ('AVGO','TSM','GFS','JPM') ORDER BY ticker",
        )
        print(f"{'ticker':6} {'date':10} {'close':>9} {'fwdEPS':>8} {'growth':>7} {'earnings':10} {'status':7}")
        for row in market_rows:
            print(f"{row['ticker']:6} {row['price_date']:10} {fmt(row['close_price_usd']):>9} "
                  f"{fmt(row['forward_eps_usd']):>8} {fmt(row['growth_estimate']):>7} "
                  f"{str(row['earnings_date']):10} {row['fetch_status']:7}")
        check("market_daily: ครบ 4 ticker และราคา > 0",
              len(market_rows) == 4 and all((r["close_price_usd"] or 0) > 0 for r in market_rows))
        check("market_daily: มี forward EPS อย่างน้อย 3 ตัว",
              sum(1 for r in market_rows if r["forward_eps_usd"] is not None) >= 3)

        # ---------------------------------------------------------- macro
        print("\n--- macro_rates ---")
        macro_rows = fetch_table(
            conn,
            "SELECT series_code, observation_date, value, unit, source FROM macro_rates ORDER BY series_code")
        for row in macro_rows:
            print(f"{row['series_code']:10} {row['observation_date']:10} {fmt(row['value'], 4):>10} "
                  f"{row['unit']:10} {row['source']}")
        core = {row["series_code"] for row in macro_rows}
        required = {"DGS10", "AAA", "IXIC", "GSPC", "GOLD"}
        check("macro_rates: ครบ 5 series หลัก", required <= core, str(sorted(core)))
        if "FEAR_GREED" not in core:
            print("  NOTE  FEAR_GREED ดึงไม่ได้ (CNN 418) → ข้ามการ insert เพราะ schema บังคับ value NOT NULL")
    finally:
        conn.close()

    # ------------------------------------------------------------------ RUN 2
    print("\n[Run 2] เรียกซ้ำ — Gatekeeper 'Already' + macro cache 7 วัน")
    reset_api_calls()
    run2 = {ticker: pipeline_registry_sec(ticker) for ticker in TICKERS}
    macro2 = pipeline_macro()
    market2 = pipeline_market_daily(TICKERS)
    calls2 = api_calls()

    gates = {t: run2[t]["gate"] for t in TICKERS}
    print(f"  gates: {gates}")
    print(f"  macro: {macro2}")
    print(f"  market rows: {market2['rows']}")
    print(f"  API calls run2: {calls2}")

    check("run2: gate = ALREADY ทั้ง 4 ticker", all(g == "ALREADY" for g in gates.values()), str(gates))
    check("run2: EDGAR API calls = 0 (ข้าม SEC จริง)", calls2["edgar"] == 0, str(calls2))
    check("run2: macro = cache HIT", str(macro2.get("cache", "")).startswith("HIT"), str(macro2))
    check("run2: macro ไม่เรียก FRED/CNN", calls2["fred"] == 0 and calls2["fear_greed"] == 0, str(calls2))
    check("run2: yfinance เรียกเฉพาะ market_daily (4)", calls2["yfinance"] == market2["rows"] == 4,
          str(calls2))
    check("run2: market_daily ยังอัปเดต (4 แถว)", market2["rows"] == 4)

    # ---------------------------------------------------------------- summary
    print("\n=== RESULT ===")
    if failures:
        print(f"FAILED — {len(failures)}/{checks} checks ล้มเหลว")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"PASS — {checks}/{checks} checks | 4 tickers persisted | gatekeeper + macro TTL verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
