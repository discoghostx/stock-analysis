#!/usr/bin/env python
"""Step 2 — Database Layer verification.

รัน:  python tests/test_db.py

สิ่งที่ทำ:
1) เรียก init_db() สร้างไฟล์ data/stock_analysis.db จริง
2) ตรวจรายชื่อตาราง / รายชื่อคอลัมน์ / Data Type / Primary Key ของทั้ง 13 ตาราง
3) เทียบกับ DDL ใน specs/01_Technical_Spec.md (สร้าง schema จากสเปกลง in-memory DB)
4) ตรวจ PRAGMA (foreign_keys, user_version, integrity) + idempotency + constraints

Exit code 0 = ผ่านทั้งหมด, 1 = มีข้อผิดพลาด
"""

from __future__ import annotations

import re
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    SCHEMA_VERSION,
    delete_product_showcase,
    delete_revenue_segment,
    delete_segment_kpi,
    delete_ai_analysis,
    delete_ticker_assumptions,
    get_connection,
    get_latest_ai_analysis,
    insert_ai_analysis,
    list_ai_analyses,
    get_ticker_assumptions,
    init_db,
    list_all_ticker_assumptions,
    list_product_showcase,
    list_revenue_segments,
    list_segment_kpis,
    upsert_product_showcase,
    upsert_revenue_segment,
    upsert_segment_kpi,
    upsert_ticker_assumptions,
)

SPEC_PATH = ROOT / "specs" / "01_Technical_Spec.md"
EXPECTED_TABLE_COUNT = 13

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

failures: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"    FAIL  {msg}")


def tables_of(conn: sqlite3.Connection) -> list[str]:
    return sorted(
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    )


def columns_of(conn: sqlite3.Connection, table: str) -> list[dict]:
    rows = conn.execute(f'PRAGMA table_info("{table}")')
    return [
        {
            "cid": r["cid"],
            "name": r["name"],
            "type": (r["type"] or "").upper(),
            "notnull": r["notnull"],
            "pk": r["pk"],
        }
        for r in rows
    ]


def signature(cols: list[dict]) -> list[tuple[str, str, int]]:
    """(name, type, pk_order) — ใช้เทียบ schema แบบตรงตัว"""
    return [(c["name"], c["type"], c["pk"]) for c in cols]


def pk_columns(cols: list[dict]) -> list[str]:
    return [c["name"] for c in sorted(cols, key=lambda c: c["pk"]) if c["pk"] > 0]


def user_indexes(conn: sqlite3.Connection) -> set[str]:
    return {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    }


def build_spec_schema() -> dict[str, list[dict]]:
    """สร้าง schema จาก DDL ใน spec (ใน-memory) เพื่อใช้เป็น reference"""
    if not SPEC_PATH.exists():
        raise SystemExit(f"ไม่พบไฟล์สเปก: {SPEC_PATH}")

    blocks = re.findall(r"```sql\n(.*?)```", SPEC_PATH.read_text(encoding="utf-8"), re.S)
    if not blocks:
        raise SystemExit("ไม่พบ ```sql block ในสเปก")

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    for block in blocks:
        conn.executescript(block)

    schema = {t: columns_of(conn, t) for t in tables_of(conn)}
    conn.close()

    print(f"spec DDL   : {SPEC_PATH}")
    print(f"             อ่าน {len(blocks)} sql blocks -> {len(schema)} ตาราง")
    return schema


def print_table(name: str, cols: list[dict]) -> None:
    pk = pk_columns(cols)
    print(f"\n[{name}]  {len(cols)} columns | PK: {', '.join(pk)}")
    print(f"    {'column':32} {'type':8} flags")
    for c in cols:
        flags = []
        is_rowid_pk = c["pk"] == 1 and len(pk) == 1 and c["type"] == "INTEGER"
        if c["pk"]:
            flags.append(f"PK({c['pk']})" if len(pk) > 1 else "PK")
        if c["notnull"]:
            flags.append("NOT NULL")
        elif is_rowid_pk:
            flags.append("AUTO (rowid)")
        elif c["pk"]:
            flags.append("NULL-allowed ⚠")
        else:
            flags.append("NULL")
        print(f"    {c['name']:32} {c['type']:8} {', '.join(flags)}")


def main() -> int:
    print("=== Step 2 — Database Layer Verification ===")
    print(f"Python {sys.version.split()[0]} | SQLite {sqlite3.sqlite_version}")

    # --- 1) สร้าง DB ทดสอบใน tempfile เท่านั้น (ห้ามแตะ production DB) ----
    production_path = DEFAULT_DB_PATH
    prod_before = (
        (production_path.stat().st_mtime_ns, production_path.stat().st_size)
        if production_path.exists() else None
    )
    temp_dir = tempfile.TemporaryDirectory()
    db_path = Path(temp_dir.name) / "stock_analysis_test.db"
    init_db(db_path)
    ok_file = (
        db_path.exists() and db_path.stat().st_size > 0
        and db_path.resolve() != production_path.resolve()
    )
    print(f"\nDB file    : {db_path}")
    print(f"init_db()  : {'OK — ไฟล์ทดสอบถูกสร้างใน temp' if ok_file else 'FAIL — ไม่พบไฟล์'}")
    if not ok_file:
        fail("init_db() ไม่ได้สร้าง DB ทดสอบใน tempfile")

    live = get_connection(db_path)
    try:
        live_tables = tables_of(live)
        print(f"             tables = {live_tables}")

        # --- 2) ตรวจ PRAGMA -------------------------------------------------
        fk_on = live.execute("PRAGMA foreign_keys").fetchone()[0]
        version = live.execute("PRAGMA user_version").fetchone()[0]
        integrity = live.execute("PRAGMA integrity_check").fetchone()[0]
        journal = live.execute("PRAGMA journal_mode").fetchone()[0]
        print(
            f"PRAGMA     : foreign_keys={fk_on} | user_version={version} "
            f"| integrity_check={integrity} | journal_mode={journal}"
        )
        if fk_on != 1:
            fail("foreign_keys ไม่เปิดบน connection")
        if version != SCHEMA_VERSION:
            fail(f"user_version={version} แต่คาดหวัง {SCHEMA_VERSION}")
        if integrity != "ok":
            fail(f"integrity_check={integrity}")

        # --- 3) เทียบกับ DDL ในสเปก ----------------------------------------
        spec_schema = build_spec_schema()

        print("\n--- Schema comparison (live DB vs specs/01_Technical_Spec.md) ---")
        if set(live_tables) != set(spec_schema):
            fail(f"รายชื่อตารางไม่ตรง: live={live_tables} spec={sorted(spec_schema)}")
        if len(live_tables) != EXPECTED_TABLE_COUNT:
            fail(f"จำนวนตาราง {len(live_tables)} != {EXPECTED_TABLE_COUNT}")

        for name in spec_schema:
            live_cols = columns_of(live, name)
            spec_cols = spec_schema[name]
            print_table(name, live_cols)
            if signature(live_cols) != signature(spec_cols):
                fail(f"{name}: columns/type/PK ไม่ตรงกับสเปก")
                print(f"    live: {signature(live_cols)}")
                print(f"    spec: {signature(spec_cols)}")
            else:
                print("    => MATCH spec (columns / data type / primary key)")

        if live_tables != list(spec_schema):
            fail("ลำดับ/ชุดตารางไม่ตรงกับสเปก")

        technical_columns = {
            "ema_200", "price_vs_ema200_pct", "rsi_14",
            "macd_line", "macd_signal", "macd_hist",
            "volume_latest", "volume_avg_20d", "volume_ratio",
            "candle_summary", "tech_as_of_date",
        }
        live_market_columns = {c["name"] for c in columns_of(live, "market_daily")}
        if not technical_columns <= live_market_columns:
            fail(f"market_daily ขาด technical columns: "
                 f"{sorted(technical_columns - live_market_columns)}")
        else:
            print("\ntechnical columns: OK — market_daily has all 11 Yahoo technical fields")

        # --- 4) Idempotency: init_db() ซ้ำต้องไม่เปลี่ยน schema -------------
        before = {t: signature(columns_of(live, t)) for t in live_tables}
        init_db(db_path)
        after_tables = tables_of(live)
        after = {t: signature(columns_of(live, t)) for t in after_tables}
        if after_tables != live_tables or after != before:
            fail("init_db() ซ้ำแล้ว schema เปลี่ยน (ไม่ idempotent)")
        else:
            print("\nIdempotent : init_db() เรียกซ้ำ -> tables/schema ไม่เปลี่ยน OK")

        # --- 5) Constraints ถูกบังคับใช้จริง (ทดสอบบน DB ชั่วคราว) ----------
        with tempfile.TemporaryDirectory() as tmp:
            tdb = Path(tmp) / "constraints.db"
            init_db(tdb)
            c = get_connection(tdb)
            try:
                c.execute(
                    "INSERT INTO companies(ticker, cik, company_name, security_type, reporting_currency)"
                    " VALUES ('TSM', '0001046179', 'Taiwan Semiconductor', 'ADR', 'TWD')"
                )
                c.execute(
                    "INSERT INTO sec_filings(ticker, accession_number, form_type, filed_date, source_url)"
                    " VALUES ('TSM', '0001-24-000001', '20-F', '2024-04-15', 'https://www.sec.gov/x')"
                )
                c.execute(
                    "INSERT INTO canonical_financials"
                    " (ticker, filing_id, statement_type, line_item, period_type, period_end_date,"
                    "  fiscal_year, fiscal_period, unit_basis, fx_to_usd, reporting_currency)"
                    " VALUES ('TSM', 1, 'BS', 'total_assets', 'I', '2023-12-31',"
                    "         2023, 'FY', 'currency_amount', 0.032, 'TWD')"
                )

                checks = []

                try:
                    c.execute(
                        "INSERT INTO sec_filings(ticker, accession_number, form_type, filed_date, source_url)"
                        " VALUES ('NOPE', '0001-24-999999', '10-K', '2024-01-01', 'https://www.sec.gov/y')"
                    )
                    checks.append(("FK unknown ticker", False))
                except sqlite3.IntegrityError:
                    checks.append(("FK unknown ticker", True))

                try:
                    c.execute(
                        "INSERT INTO canonical_financials"
                        " (ticker, filing_id, statement_type, line_item, period_type, period_end_date,"
                        "  period_start_date, duration_days, fiscal_year, fiscal_period,"
                        "  unit_basis, reporting_currency)"
                        " VALUES ('TSM', 1, 'BS', 'cash_and_equivalents', 'Q', '2023-12-31',"
                        "         '2023-10-01', 92, 2023, 'Q4', 'currency_amount', 'TWD')"
                    )
                    checks.append(("BS must be instant (period_type='I')", False))
                except sqlite3.IntegrityError:
                    checks.append(("BS must be instant (period_type='I')", True))

                try:
                    c.execute(
                        "INSERT INTO companies(ticker, cik, company_name, security_type,"
                        " reporting_currency, adr_ratio)"
                        " VALUES ('BAD', '0000000001', 'Bad Co', 'ADR', 'USD', 0)"
                    )
                    checks.append(("adr_ratio > 0", False))
                except sqlite3.IntegrityError:
                    checks.append(("adr_ratio > 0", True))

                try:
                    c.execute(
                        "INSERT INTO companies(ticker, cik, company_name, security_type,"
                        " reporting_currency)"
                        " VALUES (NULL, '0000000002', 'Null Ticker', 'US', 'USD')"
                    )
                    checks.append(("companies.ticker NOT NULL (I-9)", False))
                except sqlite3.IntegrityError:
                    checks.append(("companies.ticker NOT NULL (I-9)", True))

                for label, passed in checks:
                    print(f"constraint : {label} -> {'rejected OK' if passed else 'NOT ENFORCED'}")
                    if not passed:
                        fail(f"constraint ไม่ถูกบังคับ: {label}")
            finally:
                c.close()
        # --- 5b) ticker_assumptions CRUD (Phase 2) -------------------------
        with tempfile.TemporaryDirectory() as tmp:
            adb = Path(tmp) / "assumptions.db"
            init_db(adb)
            ac = get_connection(adb)
            try:
                ac.execute(
                    "INSERT INTO companies(ticker, cik, company_name, security_type, reporting_currency)"
                    " VALUES ('TSM', '0001046179', 'Taiwan Semiconductor', 'ADR', 'TWD')"
                )
                saved = upsert_ticker_assumptions(ac, "tsm", {
                    "discount_rate": 0.09,
                    "dcf_growth_rate": 0.12,
                    "terminal_growth": 0.025,
                    "use_real_fcf": True,
                    "graham_growth_g": 8.0,
                    "target_buy_price": 180.0,
                    "min_mos_pct": 15.0,
                })
                ac.commit()
                loaded = get_ticker_assumptions(ac, "TSM")
                checks = [
                    ("assumptions insert/get", saved["ticker"] == "TSM"
                     and loaded is not None and loaded["use_real_fcf"] == 1),
                    ("assumptions list", len(list_all_ticker_assumptions(ac)) == 1),
                ]
                upsert_ticker_assumptions(ac, "TSM", {
                    "discount_rate": 0.10, "dcf_growth_rate": 0.10,
                    "terminal_growth": 0.02, "use_real_fcf": False,
                    "graham_growth_g": 7.0, "target_buy_price": 170.0,
                    "min_mos_pct": 10.0,
                })
                ac.commit()
                checks.append(("assumptions upsert updates one row",
                               len(list_all_ticker_assumptions(ac)) == 1
                               and get_ticker_assumptions(ac, "TSM")["target_buy_price"] == 170.0))
                checks.append(("assumptions delete", delete_ticker_assumptions(ac, "TSM")
                               and get_ticker_assumptions(ac, "TSM") is None))
                segment = upsert_revenue_segment(ac, {
                    "ticker": "TSM", "fiscal_year": 2025, "period_end": "2025-12-31",
                    "period_type": "FY", "dimension_type": "PRODUCT_SERVICE",
                    "segment_name": "Advanced Packaging", "revenue": 100.0,
                    "cost_of_revenue": None, "operating_income": None,
                    "segment_da": None, "source_tag": "Revenue",
                })
                ac.commit()
                checks.append(("revenue_segments upsert/list", segment.get("id") is not None
                               and len(list_revenue_segments(ac, "TSM")) == 1))
                card = upsert_product_showcase(ac, {
                    "ticker": "TSM", "product_name": "Advanced Packaging",
                    "revenue_model": "One-time", "manual_share_pct": 12.5,
                    "description": "test", "updated_at": "2026-01-01T00:00:00.000000Z",
                })
                ac.commit()
                checks.append(("product_showcase upsert/list", card.get("id") is not None
                               and len(list_product_showcase(ac, "TSM")) == 1))
                kpi = upsert_segment_kpi(ac, {
                    "ticker": "TSM", "segment_name": "Advanced Packaging",
                    "kpi_name": "Backlog", "unit": "USD B", "period_label": "FY2025",
                    "kpi_value": 10.0, "source_note": "MD&A",
                })
                ac.commit()
                checks.append(("segment_kpis upsert/list", kpi.get("id") is not None
                               and len(list_segment_kpis(ac, "TSM")) == 1))
                checks.append(("segment delete", delete_revenue_segment(ac, segment["id"])))
                checks.append(("product card delete", delete_product_showcase(ac, card["id"])))
                checks.append(("kpi delete", delete_segment_kpi(ac, kpi["id"])))
                analysis = insert_ai_analysis(ac, {
                    "ticker": "TSM", "provider": "local_ai",
                    "model_name": "Qwen4 35B A3B",
                    "filing_accession": "0001-26-000001",
                    "filing_period_end": "2025-12-31",
                    "analysis_markdown": "test analysis",
                    "context_snapshot": "context",
                })
                ac.commit()
                checks.append(("ai_analyses insert/latest/list",
                               analysis.get("id") is not None
                               and get_latest_ai_analysis(ac, "TSM")["id"] == analysis["id"]
                               and len(list_ai_analyses(ac, "TSM")) == 1))
                checks.append(("ai_analyses delete", delete_ai_analysis(ac, analysis["id"])))
                ac.commit()
                for label, passed in checks:
                    print(f"assumptions: {label} -> {'OK' if passed else 'FAIL'}")
                    if not passed:
                        fail(f"ticker_assumptions ตรวจไม่ผ่าน: {label}")
            finally:
                ac.close()

        # --- 6) Migration: legacy sec_filings CHECK -> 40-F/A, 6-K/A --------
        with tempfile.TemporaryDirectory() as tmp:
            legacy_path = Path(tmp) / "legacy_filings.db"
            legacy = sqlite3.connect(legacy_path)
            legacy.executescript(
                """
                CREATE TABLE sec_filings (
                    filing_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker           TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
                    accession_number TEXT NOT NULL,
                    form_type        TEXT NOT NULL
                                     CHECK (form_type IN ('10-K','10-Q','20-F','40-F','6-K','10-K/A','10-Q/A','20-F/A')),
                    is_amendment     INTEGER NOT NULL DEFAULT 0 CHECK (is_amendment IN (0,1)),
                    filed_date       TEXT NOT NULL,
                    period_end_date  TEXT,
                    duration_days    INTEGER,
                    period_type      TEXT CHECK (period_type IN ('Q','H','9M','Y')),
                    fiscal_year      INTEGER,
                    fiscal_period    TEXT,
                    source_url       TEXT NOT NULL,
                    raw_path         TEXT,
                    parse_status     TEXT NOT NULL DEFAULT 'queued'
                                     CHECK (parse_status IN ('queued','parsed','partial','failed','skipped')),
                    parse_error      TEXT,
                    quality_flags    TEXT NOT NULL DEFAULT '[]',
                    retrieved_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                    UNIQUE (ticker, accession_number)
                );
                INSERT INTO sec_filings
                    (ticker, accession_number, form_type, filed_date, source_url)
                VALUES ('TSM', 'legacy-1', '20-F', '2024-01-01', 'https://www.sec.gov/legacy');
                """
            )
            legacy.commit()
            legacy.close()

            init_db(legacy_path)
            migrated = get_connection(legacy_path)
            try:
                ddl = migrated.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='sec_filings'"
                ).fetchone()[0]
                old_row = migrated.execute(
                    "SELECT form_type FROM sec_filings WHERE accession_number='legacy-1'"
                ).fetchone()
                migrated.execute(
                    "INSERT INTO companies(ticker, cik, company_name, security_type, reporting_currency)"
                    " VALUES ('TSM', '0001046179', 'Taiwan Semiconductor', 'ADR', 'TWD')"
                )
                migrated.execute(
                    "INSERT INTO sec_filings(ticker, accession_number, form_type, filed_date, source_url)"
                    " VALUES ('TSM', 'new-40fa', '40-F/A', '2026-01-01', 'https://www.sec.gov/40fa')"
                )
                migrated.execute(
                    "INSERT INTO sec_filings(ticker, accession_number, form_type, filed_date, source_url)"
                    " VALUES ('TSM', 'new-6ka', '6-K/A', '2026-01-02', 'https://www.sec.gov/6ka')"
                )
                migrated.commit()
                forms = {row[0] for row in migrated.execute(
                    "SELECT form_type FROM sec_filings WHERE ticker='TSM'"
                ).fetchall()}
                index = migrated.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' AND name='ix_sec_filings_period'"
                ).fetchone()
                version = migrated.execute("PRAGMA user_version").fetchone()[0]
                checks = [
                    ("legacy row preserved", old_row is not None and old_row[0] == "20-F"),
                    ("40-F/A + 6-K/A accepted", {"40-F/A", "6-K/A"} <= forms),
                    ("DDL expanded", "'40-F/A'" in ddl and "'6-K/A'" in ddl),
                    ("index recreated", index is not None),
                    ("user_version updated", version == SCHEMA_VERSION),
                ]
                for label, passed in checks:
                    print(f"migration  : {label} -> {'OK' if passed else 'FAIL'}")
                    if not passed:
                        fail(f"migration ตรวจไม่ผ่าน: {label}")
            finally:
                migrated.close()
    finally:
        live.close()

    prod_after = (
        (production_path.stat().st_mtime_ns, production_path.stat().st_size)
        if production_path.exists() else None
    )
    if prod_before != prod_after:
        fail("test_db แตะ production data/stock_analysis.db")
    else:
        print("\nIsolation  : production data/stock_analysis.db ไม่ถูกแก้ไข OK")
    temp_dir.cleanup()

    print("\n=== RESULT ===")
    if failures:
        print(f"FAILED — {len(failures)} ปัญหา")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"PASS — 13/13 tables MATCH spec | integrity ok | FK on | idempotent | constraints enforced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
