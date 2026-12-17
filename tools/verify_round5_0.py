"""Step 5 verification — READ-ONLY probe (Round 5.0).

เปรียบเทียบ data/stock_analysis.db (หลัง re-ingest) กับ data/backup_pre_round5_0.db
(ก่อน Round 5.0) พร้อมเช็คค่าคาดหวัง:

  MUFG: FY2026 fx≈0.00664, revenue≈$78.8B, EPS≈$1.00, ttm_revenue 1 แถว ACTIVE (HALVES)
  TSM : FY2024 fx≈0.03115, revenue≈$90.1B
  ASML/NOK: FY revenue/USD ไม่เปลี่ยน (C1 ต้องไม่กระทบงบที่ถูกอยู่แล้ว)
  US spot: AAPL/GOOGL/JPM (sanity — no drift)

Usage: python tools/verify_round5_0.py [live.db] [backup.db]
"""
from __future__ import annotations

import sqlite3
import sys


def db_rows(db_path: str, query: str, params=()) -> list[sqlite3.Row]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(query, params).fetchall()
    finally:
        conn.close()


def flow_fx(db, ticker, year):
    rows = db_rows(
        db,
        "SELECT DISTINCT fx_to_usd FROM canonical_financials"
        " WHERE ticker=? AND statement_type='IS' AND line_item='revenue'"
        " AND period_type='Y' AND fiscal_year=? AND COALESCE(source,'') NOT LIKE 'YAHOO%'",
        (ticker, year),
    )
    return rows[0][0] if rows else None


def revenue_usd(db, ticker, year):
    rows = db_rows(
        db,
        "SELECT value_usd FROM canonical_financials"
        " WHERE ticker=? AND statement_type='IS' AND line_item='revenue'"
        " AND period_type='Y' AND fiscal_year=? AND de_cumulation!='Q4_DERIVED'"
        " AND COALESCE(source,'') NOT LIKE 'YAHOO%'",
        (ticker, year),
    )
    return rows[0][0] if rows else None


def eps_usd(db, ticker, year):
    rows = db_rows(
        db,
        "SELECT value_usd FROM canonical_financials"
        " WHERE ticker=? AND statement_type='IS' AND line_item IN ('eps_diluted','eps_basic')"
        " AND period_type='Y' AND fiscal_year=? AND de_cumulation!='Q4_DERIVED'",
        (ticker, year),
    )
    return rows[0][0] if rows else None


def metric_rows(db, ticker, name):
    return db_rows(
        db,
        "SELECT period_end_date, metric_value, status, inputs_json, computed_at"
        " FROM fundamental_metrics WHERE ticker=? AND metric_name=?"
        " ORDER BY computed_at DESC, rowid DESC",
        (ticker, name),
    )


def ttm_method(inputs_json: str | None) -> str | None:
    if not inputs_json:
        return None
    import json
    try:
        return json.loads(inputs_json).get("ttm_method")
    except Exception:
        return None


def approx(value, target, tol_pct=2.0) -> str:
    if value is None:
        return "MISSING"
    diff = abs(value / target - 1.0) * 100
    return f"{value:,.4f} ({'OK' if diff <= tol_pct else 'OFF+' if value > target else 'OFF-'}{diff:.2f}%)"


def main() -> int:
    live = sys.argv[1] if len(sys.argv) > 1 else "data/stock_analysis.db"
    backup = sys.argv[2] if len(sys.argv) > 2 else "data/backup_pre_round5_0.db"
    fails = 0

    def check(cond, label):
        nonlocal fails
        mark = "OK " if cond else "FAIL"
        if not cond:
            fails += 1
        print(f"  [{mark}] {label}")

    print("== MUFG ==")
    for yr, fx_t, rev_t, eps_t in [
        (2026, 0.00664, 78.8e9, 1.00),
        (2025, 0.00656, None, None),
    ]:
        fx = flow_fx(live, "MUFG", yr)
        rev = revenue_usd(live, "MUFG", yr)
        eps = eps_usd(live, "MUFG", yr)
        print(f"  FY{yr}: fx={approx(fx, fx_t) if fx else 'MISSING'}"
              f" | revenue={approx(rev, rev_t) if rev_t else (rev if rev else 'MISSING')}"
              f" | eps={eps if eps else 'MISSING'}")
        check(fx is not None and abs(fx / fx_t - 1) < 0.02, f"FY{yr} fx ≈ {fx_t}")
        if rev_t:
            check(rev is not None and abs(rev / rev_t - 1) < 0.02, f"FY{yr} revenue ≈ ${rev_t/1e9:.1f}B")
        if eps_t:
            check(eps is not None and abs(eps / eps_t - 1) < 0.05, f"FY{yr} EPS ≈ ${eps_t:.2f}")

    rows = metric_rows(live, "MUFG", "ttm_revenue")
    active = [r for r in rows if (r["status"] or "") != "SUPERSEDED"]
    methods = {ttm_method(r["inputs_json"]) for r in active}
    print(f"  ttm_revenue: total={len(rows)} active={len(active)}"
          f" methods={methods} values={[round(r['metric_value']/1e9,1) for r in active]}")
    check(len(active) == 1, "ttm_revenue มีแถว ACTIVE แถวเดียว")
    check("HALVES" in methods or "QUARTERS" in methods, f"ttm_method ใน {methods}")

    print("== TSM ==")
    fx = flow_fx(live, "TSM", 2024)
    rev = revenue_usd(live, "TSM", 2024)
    print(f"  FY2024: fx={fx} | revenue=${rev/1e9 if rev else 0:.1f}B")
    check(fx is not None and abs(fx / 0.03115 - 1) < 0.02, "TSM FY2024 fx ≈ 0.03115")
    check(rev is not None and abs(rev / 90.1e9 - 1) < 0.03, "TSM FY2024 revenue ≈ $90.1B")

    print("== ASML / NOK no-regression (live vs backup) ==")
    for t in ("ASML", "NOK"):
        for yr in (2024, 2025):
            live_rev = revenue_usd(live, t, yr)
            backup_rev = revenue_usd(backup, t, yr)
            same = live_rev is not None and backup_rev is not None and \
                abs(live_rev / backup_rev - 1) < 1e-9
            print(f"  {t} FY{yr}: live={live_rev} backup={backup_rev} same={same}")
            check(same, f"{t} FY{yr} revenue/USD ไม่เปลี่ยน")

    print("== US spot (live vs backup) ==")
    for t in ("AAPL", "GOOGL", "JPM"):
        for yr in (2024, 2025):
            live_rev = revenue_usd(live, t, yr)
            backup_rev = revenue_usd(backup, t, yr)
            same = live_rev is not None and backup_rev is not None and \
                abs(live_rev / backup_rev - 1) < 1e-9
            print(f"  {t} FY{yr}: live={live_rev} backup={backup_rev} same={same}")
            check(same, f"{t} FY{yr} revenue/USD ไม่เปลี่ยน")

    print()
    print("RESULT:", "ALL OK" if fails == 0 else f"{fails} CHECK(S) FAILED")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
