"""Database layer — Step 2 (ตาม specs/01_Technical_Spec.md §5)

หน้าที่:
- SCHEMA_SQL : DDL ของ 12 ตาราง (companies, sec_filings, canonical_financials,
  fundamental_metrics, market_daily, macro_rates, macro_ohlc,
  ticker_assumptions, revenue_segments, product_showcase, segment_kpis) + indexes
- init_db()  : สร้างไฟล์ SQLite ที่ data/stock_analysis.db (idempotent)
- get_connection() : คืน connection ที่เปิด PRAGMA foreign_keys = ON ทุกครั้ง

กฎจาก AGENT_ENTRYPOINT.md:
- ทุก write ต้อง idempotent (init_db รันซ้ำได้ ไม่ error)
- foreign keys บังคับใช้ทุก connection (SQLite ตั้งค่าเป็น per-connection)
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "stock_analysis.db"

# ตรงกับ PRAGMA user_version ในสเปก (§3); bump เมื่อ schema เปลี่ยน
SCHEMA_VERSION = 13

# ---------------------------------------------------------------------------
# DDL — คัดลอกจาก specs/01_Technical_Spec.md §5 (ทุกคอลัมน์ / PK / CHECK / FK)
# เพิ่มเฉพาะ IF NOT EXISTS เพื่อให้ init_db() รันซ้ำได้ (idempotent)
# ---------------------------------------------------------------------------
SCHEMA_SQL = """
-- §5.1 companies — Registry
CREATE TABLE IF NOT EXISTS companies (
    ticker                    TEXT NOT NULL PRIMARY KEY,
    cik                       TEXT NOT NULL UNIQUE CHECK (length(cik) = 10),
    company_name              TEXT NOT NULL,
    security_type             TEXT NOT NULL CHECK (security_type IN ('US','ADR')),
    security_type_source      TEXT NOT NULL DEFAULT 'sec_form'
                              CHECK (security_type_source IN ('sec_form','manual')),
    exchange                  TEXT,
    reporting_currency        TEXT NOT NULL,
    reporting_currency_source TEXT NOT NULL DEFAULT 'xbrl'
                              CHECK (reporting_currency_source IN ('xbrl','manual')),
    trading_currency          TEXT NOT NULL DEFAULT 'USD',
    adr_ratio                 REAL NOT NULL DEFAULT 1.0
                              CHECK (adr_ratio > 0),
    adr_ratio_source          TEXT NOT NULL DEFAULT 'manual'
                              CHECK (adr_ratio_source IN ('manual','assumed_1_1')),
    capital_model             TEXT NOT NULL DEFAULT 'standard'
                              CHECK (capital_model IN ('asset_light','asset_heavy','bank','insurance','utility','reit','unclassified','standard')),
    fiscal_year_end           TEXT CHECK (fiscal_year_end GLOB '[0-9][0-9]-[0-9][0-9]'),
    fiscal_year_end_source    TEXT,
    sic_code                  TEXT,
    sic_description           TEXT,
    is_active                 INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0,1)),
    sec_sync_status           TEXT NOT NULL DEFAULT 'pending'
                              CHECK (sec_sync_status IN ('pending','partial','complete','failed')),
    last_sec_sync_at          TEXT,
    notes                     TEXT,
    created_at                TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updated_at                TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    accounting_standard       TEXT CHECK (accounting_standard IN ('US_GAAP','IFRS'))
);

-- §5.2 sec_filings — Filing index / provenance
CREATE TABLE IF NOT EXISTS sec_filings (
    filing_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker           TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    accession_number TEXT NOT NULL,
    form_type        TEXT NOT NULL
                     CHECK (form_type IN ('10-K','10-Q','20-F','40-F','6-K','10-K/A','10-Q/A','20-F/A','40-F/A','6-K/A')),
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

-- §5.3 canonical_financials — Canonical facts (long format)
CREATE TABLE IF NOT EXISTS canonical_financials (
    financial_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker             TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    filing_id          INTEGER NOT NULL REFERENCES sec_filings(filing_id) ON DELETE CASCADE,
    statement_type     TEXT NOT NULL CHECK (statement_type IN ('IS','BS','CF')),
    line_item          TEXT NOT NULL,
    period_type        TEXT NOT NULL CHECK (period_type IN ('I','Q','H','9M','Y')),
    period_end_date    TEXT NOT NULL,
    period_start_date  TEXT,
    duration_days      INTEGER,
    fiscal_year        INTEGER NOT NULL,
    fiscal_period      TEXT NOT NULL,
    unit_basis         TEXT NOT NULL
                       CHECK (unit_basis IN ('currency_amount','per_share','shares')),
    raw_value_local    REAL,
    value_local        REAL,
    de_cumulation      TEXT NOT NULL DEFAULT 'NONE'
                       CHECK (de_cumulation IN ('NONE','DIRECT_QUARTER','YTD_DIFF','Q4_DERIVED','FY_DIRECT')),
    fx_to_usd          REAL NOT NULL DEFAULT 1.0 CHECK (fx_to_usd > 0),
    value_usd          REAL,
    reporting_currency TEXT NOT NULL,
    source_taxonomy    TEXT CHECK (source_taxonomy IN ('us-gaap','ifrs-full','dei','custom')),
    source_tag         TEXT,
    quality_flag       TEXT NOT NULL DEFAULT 'OK',
    quality_flags      TEXT NOT NULL DEFAULT '[]',
    notes              TEXT,
    ingested_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    accounting_standard TEXT CHECK (accounting_standard IN ('US_GAAP','IFRS')),
    filed_date         TEXT,
    source             TEXT,                              -- SEC_20F / SEC_10Q / SEC_6K / YAHOO_Q (ADR provenance)
    status             TEXT NOT NULL DEFAULT 'ACTIVE'
                       CHECK (status IN ('ACTIVE','SUPERSEDED')),
    remark             TEXT,                              -- e.g. Yahoo Quarterly / SEC 6-K + Yahoo OCF
    CHECK (
        (statement_type = 'BS' AND period_type = 'I'
            AND period_start_date IS NULL AND duration_days IS NULL)
        OR
        (statement_type IN ('IS','CF') AND period_type IN ('Q','H','9M','Y')
            AND period_start_date IS NOT NULL AND duration_days IS NOT NULL)
    ),
    UNIQUE (ticker, statement_type, line_item, period_type, period_end_date)
);

-- §5.4 fundamental_metrics — Snapshot ของ metric ที่คำนวณสด
CREATE TABLE IF NOT EXISTS fundamental_metrics (
    metric_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker          TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    metric_name     TEXT NOT NULL,
    as_of_date      TEXT NOT NULL,
    period_end_date TEXT NOT NULL,
    capital_model   TEXT NOT NULL,
    metric_value    REAL,
    status          TEXT NOT NULL CHECK (status IN ('OK','NA','DEGRADED','SUPERSEDED')),
    na_reason       TEXT,
    inputs_json     TEXT NOT NULL,
    engine_version  TEXT NOT NULL,
    computed_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    UNIQUE (ticker, metric_name, as_of_date, period_end_date, engine_version)
);

-- §5.5 market_daily
CREATE TABLE IF NOT EXISTS market_daily (
    ticker             TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    price_date         TEXT NOT NULL,
    close_price_local  REAL,
    fx_to_usd          REAL NOT NULL DEFAULT 1.0 CHECK (fx_to_usd > 0),
    close_price_usd    REAL,
    shares_outstanding REAL,
    market_cap_usd     REAL,
    beta               REAL,
    forward_eps_usd    REAL,
    growth_estimate    REAL,
    earnings_date      TEXT,
    source             TEXT NOT NULL DEFAULT 'yfinance',
    fetch_status       TEXT NOT NULL DEFAULT 'OK'
                       CHECK (fetch_status IN ('OK','PARTIAL','FAILED')),
    quality_notes      TEXT,
    fetched_at         TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    yahoo_dividend_yield_pct REAL,
    yahoo_dividend_rate REAL,
    yahoo_five_year_avg_yield_pct REAL,
    yahoo_ex_dividend_date TEXT,
    ema_200 REAL,
    price_vs_ema200_pct REAL,
    rsi_14 REAL,
    macd_line REAL,
    macd_signal REAL,
    macd_hist REAL,
    volume_latest REAL,
    volume_avg_20d REAL,
    volume_ratio REAL,
    candle_summary TEXT,
    tech_as_of_date TEXT,
    PRIMARY KEY (ticker, price_date)
);

-- Yahoo Finance dividend history (display-only; never used by SEC calculations)
CREATE TABLE IF NOT EXISTS dividend_history (
    ticker                 TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    ex_date                TEXT NOT NULL,
    fiscal_year            INTEGER,
    amount                 REAL,
    currency               TEXT,
    price_on_ex_date       REAL,
    price_date_used        TEXT,
    yield_on_ex_date_pct   REAL,
    pay_date               TEXT,
    source                 TEXT NOT NULL DEFAULT 'yfinance',
    fetched_at             TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    PRIMARY KEY (ticker, ex_date, source)
);

CREATE INDEX IF NOT EXISTS ix_dividend_history_ticker
    ON dividend_history(ticker, ex_date DESC);

-- §5.6 macro_rates
CREATE TABLE IF NOT EXISTS macro_rates (
    series_code      TEXT NOT NULL,
    observation_date TEXT NOT NULL,
    value            REAL NOT NULL,
    unit             TEXT NOT NULL DEFAULT 'percent',
    source           TEXT NOT NULL DEFAULT 'FRED',
    fetched_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    PRIMARY KEY (series_code, observation_date)
);

CREATE TABLE IF NOT EXISTS macro_ohlc (
    series_code      TEXT NOT NULL,
    observation_date TEXT NOT NULL,
    open             REAL NOT NULL,
    high             REAL NOT NULL,
    low              REAL NOT NULL,
    close            REAL NOT NULL,
    source           TEXT NOT NULL DEFAULT 'yfinance',
    fetched_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    PRIMARY KEY (series_code, observation_date)
);

-- §5.6.2 ticker_assumptions — saved per-ticker valuation assumptions
CREATE TABLE IF NOT EXISTS ticker_assumptions (
    ticker           TEXT NOT NULL PRIMARY KEY,
    discount_rate    REAL,
    dcf_growth_rate  REAL,
    terminal_growth  REAL,
    use_real_fcf     INTEGER NOT NULL DEFAULT 0 CHECK (use_real_fcf IN (0,1)),
    graham_growth_g  REAL,
    target_buy_price REAL,
    min_mos_pct      REAL,
    updated_at       TEXT NOT NULL
);

-- §5.8.1 revenue_segments — SEC XBRL dimension facts
CREATE TABLE IF NOT EXISTS revenue_segments (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker           TEXT NOT NULL,
    fiscal_year      INTEGER,
    period_end       TEXT NOT NULL,
    period_type      TEXT NOT NULL CHECK (period_type IN ('FY','Q1','Q2','Q3','Q4')),
    dimension_type   TEXT NOT NULL CHECK (dimension_type IN ('PRODUCT_SERVICE','SEGMENT','GEOGRAPHY','TIMING')),
    segment_name     TEXT NOT NULL,
    revenue          REAL,
    cost_of_revenue  REAL,
    operating_income REAL,
    segment_da       REAL,
    source_tag       TEXT,
    UNIQUE (ticker, period_end, period_type, dimension_type, segment_name)
);

-- §5.8.2 product_showcase — manual product/service cards
CREATE TABLE IF NOT EXISTS product_showcase (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker              TEXT NOT NULL,
    product_name        TEXT NOT NULL,
    revenue_model       TEXT,
    linked_segment_name TEXT,
    manual_share_pct    REAL,
    image_path          TEXT,
    description         TEXT,
    updated_at          TEXT NOT NULL,
    source              TEXT NOT NULL DEFAULT 'MANUAL'
);

-- §5.8.3 segment_kpis — operational KPIs from MD&A
CREATE TABLE IF NOT EXISTS segment_kpis (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker       TEXT NOT NULL,
    segment_name TEXT NOT NULL,
    kpi_name     TEXT NOT NULL,
    unit         TEXT,
    period_label TEXT NOT NULL,
    kpi_value    REAL,
    source_note  TEXT,
    source       TEXT NOT NULL DEFAULT 'MANUAL',
    UNIQUE (ticker, segment_name, kpi_name, period_label)
);

-- §5.9 ai_analyses — AI analysis history
CREATE TABLE IF NOT EXISTS ai_analyses (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker            TEXT NOT NULL,
    provider          TEXT NOT NULL CHECK (provider IN ('deepseek_api','local_ai')),
    model_name        TEXT NOT NULL,
    filing_accession  TEXT,
    filing_period_end TEXT,
    analysis_markdown TEXT NOT NULL,
    context_snapshot  TEXT,
    created_at        TEXT NOT NULL
);

-- §5.3.1 adr_sync_state — ADR / Foreign Private Issuer incremental sync state
CREATE TABLE IF NOT EXISTS adr_sync_state (
    ticker               TEXT NOT NULL PRIMARY KEY,
    fye_mmdd             TEXT,
    sec_format_type      TEXT CHECK (sec_format_type IN ('10Q_XBRL','6K_HTML','6K_IMAGE') OR sec_format_type IS NULL),
    last_20f_accession   TEXT,
    last_20f_period_end  TEXT,
    last_sec_check_at    DATETIME,
    last_yahoo_sync_at   DATETIME
);

-- §5.7 Indexes (ขั้นต่ำ)
CREATE INDEX IF NOT EXISTS ix_sec_filings_period ON sec_filings(ticker, period_end_date DESC, period_type);
CREATE INDEX IF NOT EXISTS ix_cf_series          ON canonical_financials(ticker, statement_type, line_item, period_end_date DESC);
CREATE INDEX IF NOT EXISTS ix_cf_period          ON canonical_financials(ticker, period_end_date DESC);
CREATE INDEX IF NOT EXISTS ix_metrics_asof       ON fundamental_metrics(ticker, as_of_date DESC);
CREATE INDEX IF NOT EXISTS ix_macro_latest       ON macro_rates(series_code, observation_date DESC);
CREATE INDEX IF NOT EXISTS ix_macro_ohlc_latest  ON macro_ohlc(series_code, observation_date DESC);
CREATE INDEX IF NOT EXISTS ix_revenue_segments_ticker ON revenue_segments(ticker, period_end DESC);
CREATE INDEX IF NOT EXISTS ix_product_showcase_ticker ON product_showcase(ticker);
CREATE INDEX IF NOT EXISTS ix_segment_kpis_ticker ON segment_kpis(ticker, segment_name);
CREATE INDEX IF NOT EXISTS ix_ai_analyses_ticker ON ai_analyses(ticker, created_at DESC);
"""


SEC_FILINGS_FORM_TYPES = (
    "10-K", "10-Q", "20-F", "40-F", "6-K",
    "10-K/A", "10-Q/A", "20-F/A", "40-F/A", "6-K/A",
)


def _sec_filings_needs_form_migration(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='sec_filings'"
    ).fetchone()
    if row is None:
        return False
    ddl = row[0] or ""
    return not ("'40-F/A'" in ddl and "'6-K/A'" in ddl)


def _migrate_sec_filings_form_constraint(conn: sqlite3.Connection) -> bool:
    """Rebuild sec_filings so old CHECK constraints accept 40-F/A and 6-K/A.

    Copies every existing row and recreates the period index. Foreign keys are
    disabled only for the rebuild; SQLite requires this PRAGMA outside a
    transaction so it is toggled around the transaction.
    """
    if not _sec_filings_needs_form_migration(conn):
        return False

    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DROP TABLE IF EXISTS sec_filings_new")
        conn.execute(
            """
            CREATE TABLE sec_filings_new (
                filing_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker           TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
                accession_number TEXT NOT NULL,
                form_type        TEXT NOT NULL
                                 CHECK (form_type IN ('10-K','10-Q','20-F','40-F','6-K','10-K/A','10-Q/A','20-F/A','40-F/A','6-K/A')),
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
            )
            """
        )
        conn.execute("INSERT INTO sec_filings_new SELECT * FROM sec_filings")
        conn.execute("DROP TABLE sec_filings")
        conn.execute("ALTER TABLE sec_filings_new RENAME TO sec_filings")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_sec_filings_period "
            "ON sec_filings(ticker, period_end_date DESC, period_type)"
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
    return True


CAPITAL_MODEL_VALUES = (
    "asset_light", "asset_heavy", "bank", "insurance", "utility",
    "reit", "unclassified", "standard",
)


# Frozen Spec v1.0: accounting standard is based on the issuer's actual reporting
# framework (and is intentionally NOT inferred from XBRL source_taxonomy alone).
ACCOUNTING_STANDARD_BY_TICKER = {
    "ARCC": "US_GAAP",
    "ASML": "US_GAAP",
    "AVGO": "US_GAAP",
    "GFS": "IFRS",
    "JPM": "US_GAAP",
    "MUFG": "US_GAAP",
    "NOK": "IFRS",
    "NVDA": "US_GAAP",
    "PFE": "US_GAAP",
    "TSM": "IFRS",
}


def infer_accounting_standard_from_taxonomies(taxonomies) -> str | None:
    """Infer US_GAAP vs IFRS from actual ingested XBRL taxonomy namespaces.

    Returns None when there is no decisive us-gaap vs ifrs-full signal so the
    caller can fall back to the static registry.
    """
    if taxonomies is None:
        return None
    counts = {"us-gaap": 0, "ifrs-full": 0}
    for raw in taxonomies:
        key = str(raw or "").strip().lower()
        if key == "ifrs":
            key = "ifrs-full"
        if key in counts:
            counts[key] += 1
    if counts["ifrs-full"] and not counts["us-gaap"]:
        return "IFRS"
    if counts["us-gaap"] and not counts["ifrs-full"]:
        return "US_GAAP"
    if counts["ifrs-full"] > counts["us-gaap"]:
        return "IFRS"
    if counts["us-gaap"] > counts["ifrs-full"]:
        return "US_GAAP"
    return None


def accounting_standard_for(
    ticker: str, security_type: str = "US", taxonomies=None
) -> str:
    """Resolve reporting framework: actual taxonomy first, static map fallback."""
    inferred = infer_accounting_standard_from_taxonomies(taxonomies)
    if inferred is not None:
        return inferred
    key = (ticker or "").strip().upper()
    if key in ACCOUNTING_STANDARD_BY_TICKER:
        return ACCOUNTING_STANDARD_BY_TICKER[key]
    return "US_GAAP" if str(security_type).upper() == "US" else "IFRS"


def _capital_model_check_sql() -> str:
    values = ", ".join(f"'{value}'" for value in CAPITAL_MODEL_VALUES)
    return f"CHECK (capital_model IN ({values}))"


def _companies_needs_capital_model_migration(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='companies'"
    ).fetchone()
    if row is None:
        return False
    ddl = row[0] or ""
    return "asset_light" not in ddl


def _migrate_capital_model_constraint(conn: sqlite3.Connection) -> bool:
    """Expand companies.capital_model CHECK while preserving all rows/FKs."""
    import re

    if not _companies_needs_capital_model_migration(conn):
        return False
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        source = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='companies'"
        ).fetchone()[0]
        ddl = source.replace(
            "CREATE TABLE companies",
            "CREATE TABLE companies_new",
            1,
        )
        ddl = re.sub(
            r"CHECK \(capital_model IN \([^)]*\)\)",
            _capital_model_check_sql(),
            ddl,
        )
        columns = [
            row[1] for row in conn.execute("PRAGMA table_info(companies)")
        ]
        quoted = ", ".join(f'"{column}"' for column in columns)
        conn.execute(ddl)
        conn.execute(
            f'INSERT INTO companies_new ({quoted}) SELECT {quoted} FROM companies'
        )
        conn.execute("DROP TABLE companies")
        conn.execute("ALTER TABLE companies_new RENAME TO companies")
        conn.commit()
        check = conn.execute("PRAGMA foreign_key_check").fetchall()
        if check:
            raise RuntimeError(f"foreign_key_check failed after companies migration: {check}")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
    return True


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """เปิด connection ไปยัง DB (default: data/stock_analysis.db)

    เปิด PRAGMA ตามสเปก §3 ทุกครั้ง:
    - foreign_keys = ON  (SQLite เป็น per-connection — ขาดข้อนี้ FK จะไม่ถูกบังคับ)
    - journal_mode = WAL, busy_timeout = 5000, synchronous = NORMAL
    """
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def _migrate_showcase_source_columns(conn: sqlite3.Connection) -> None:
    """Add AUTO_SEC/MANUAL provenance columns to existing v0.28 databases."""
    for table in ("product_showcase", "segment_kpis"):
        columns = {row["name"] for row in conn.execute(f'PRAGMA table_info("{table}")')}
        if "source" not in columns:
            conn.execute(
                f"ALTER TABLE {table} ADD COLUMN source TEXT NOT NULL DEFAULT 'MANUAL'"
            )


def _revenue_segments_needs_timing_migration(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='revenue_segments'"
    ).fetchone()
    if row is None:
        return False
    return "'TIMING'" not in (row[0] or "")


def _migrate_revenue_segments_timing_constraint(conn: sqlite3.Connection) -> bool:
    """Expand revenue_segments.dimension_type CHECK to include TIMING."""
    if not _revenue_segments_needs_timing_migration(conn):
        return False
    conn.commit()
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("ALTER TABLE revenue_segments RENAME TO revenue_segments_old")
        conn.execute(
            """
            CREATE TABLE revenue_segments (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker           TEXT NOT NULL,
                fiscal_year      INTEGER,
                period_end       TEXT NOT NULL,
                period_type      TEXT NOT NULL CHECK (period_type IN ('FY','Q1','Q2','Q3','Q4')),
                dimension_type   TEXT NOT NULL CHECK (dimension_type IN ('PRODUCT_SERVICE','SEGMENT','GEOGRAPHY','TIMING')),
                segment_name     TEXT NOT NULL,
                revenue          REAL,
                cost_of_revenue  REAL,
                operating_income REAL,
                segment_da       REAL,
                source_tag       TEXT,
                UNIQUE (ticker, period_end, period_type, dimension_type, segment_name)
            )
            """
        )
        conn.execute(
            "INSERT INTO revenue_segments"
            " (id, ticker, fiscal_year, period_end, period_type, dimension_type,"
            "  segment_name, revenue, cost_of_revenue, operating_income, segment_da, source_tag)"
            " SELECT id, ticker, fiscal_year, period_end, period_type, dimension_type,"
            "  segment_name, revenue, cost_of_revenue, operating_income, segment_da, source_tag"
            " FROM revenue_segments_old"
        )
        conn.execute("DROP TABLE revenue_segments_old")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_revenue_segments_ticker"
            " ON revenue_segments(ticker, period_end DESC)"
        )
        conn.commit()
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
    return True


def _migrate_frozen_spec_columns(conn: sqlite3.Connection) -> None:
    """Add Frozen Spec v1.0 columns to existing DBs and backfill provenance."""
    company_cols = {row[1] for row in conn.execute("PRAGMA table_info(companies)")}
    if company_cols and "accounting_standard" not in company_cols:
        conn.execute(
            "ALTER TABLE companies ADD COLUMN accounting_standard TEXT"
            " CHECK (accounting_standard IN ('US_GAAP','IFRS'))"
        )
    canonical_cols = {row[1] for row in conn.execute("PRAGMA table_info(canonical_financials)")}
    if canonical_cols and "accounting_standard" not in canonical_cols:
        conn.execute(
            "ALTER TABLE canonical_financials ADD COLUMN accounting_standard TEXT"
            " CHECK (accounting_standard IN ('US_GAAP','IFRS'))"
        )
    if canonical_cols and "filed_date" not in canonical_cols:
        conn.execute("ALTER TABLE canonical_financials ADD COLUMN filed_date TEXT")

    for ticker, standard in ACCOUNTING_STANDARD_BY_TICKER.items():
        conn.execute(
            "UPDATE companies SET accounting_standard=?"
            " WHERE ticker=? AND (accounting_standard IS NULL OR accounting_standard='')",
            (standard, ticker),
        )
    conn.execute(
        "UPDATE companies SET accounting_standard="
        "CASE WHEN security_type='US' THEN 'US_GAAP' ELSE 'IFRS' END"
        " WHERE accounting_standard IS NULL OR accounting_standard=''"
    )
    conn.execute(
        "UPDATE canonical_financials SET accounting_standard="
        "(SELECT c.accounting_standard FROM companies c"
        " WHERE c.ticker=canonical_financials.ticker)"
        " WHERE accounting_standard IS NULL OR accounting_standard=''"
    )
    conn.execute(
        "UPDATE canonical_financials SET filed_date="
        "(SELECT f.filed_date FROM sec_filings f"
        " WHERE f.filing_id=canonical_financials.filing_id)"
        " WHERE filed_date IS NULL"
    )


def _migrate_adr_columns(conn: sqlite3.Connection) -> None:
    """Add Round-4 ADR provenance/status columns and backfill existing rows."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS adr_sync_state (
            ticker               TEXT NOT NULL PRIMARY KEY,
            fye_mmdd             TEXT,
            sec_format_type      TEXT CHECK (sec_format_type IN ('10Q_XBRL','6K_HTML','6K_IMAGE') OR sec_format_type IS NULL),
            last_20f_accession   TEXT,
            last_20f_period_end  TEXT,
            last_sec_check_at    DATETIME,
            last_yahoo_sync_at   DATETIME
        )
        """
    )
    canonical_cols = {
        row[1] for row in conn.execute("PRAGMA table_info(canonical_financials)")
    }
    if canonical_cols:
        if "source" not in canonical_cols:
            conn.execute("ALTER TABLE canonical_financials ADD COLUMN source TEXT")
        if "status" not in canonical_cols:
            conn.execute(
                "ALTER TABLE canonical_financials ADD COLUMN status TEXT NOT NULL"
                " DEFAULT 'ACTIVE' CHECK (status IN ('ACTIVE','SUPERSEDED'))"
            )
        if "remark" not in canonical_cols:
            conn.execute("ALTER TABLE canonical_financials ADD COLUMN remark TEXT")
        # Backfill ADR provenance from the owning filing form. Never overwrite
        # a source already set by a newer pipeline run.
        conn.execute(
            """
            UPDATE canonical_financials
            SET source = (
                SELECT CASE
                    WHEN UPPER(REPLACE(f.form_type, '/A', '')) IN ('20-F','40-F') THEN 'SEC_20F'
                    WHEN UPPER(REPLACE(f.form_type, '/A', '')) IN ('10-Q') THEN 'SEC_10Q'
                    WHEN UPPER(REPLACE(f.form_type, '/A', '')) IN ('6-K') THEN 'SEC_6K'
                    ELSE NULL
                END
                FROM sec_filings f
                WHERE f.filing_id = canonical_financials.filing_id
            )
            WHERE source IS NULL
              AND ticker IN (SELECT ticker FROM companies WHERE security_type='ADR')
            """
        )
        conn.execute(
            "UPDATE canonical_financials SET status='ACTIVE'"
            " WHERE status IS NULL OR status=''"
        )


def _migrate_technical_columns(conn: sqlite3.Connection) -> None:
    """Add Yahoo technical indicator display columns to existing market_daily."""
    market_cols = {row[1] for row in conn.execute("PRAGMA table_info(market_daily)")}
    additions = (
        ("ema_200", "REAL"),
        ("price_vs_ema200_pct", "REAL"),
        ("rsi_14", "REAL"),
        ("macd_line", "REAL"),
        ("macd_signal", "REAL"),
        ("macd_hist", "REAL"),
        ("volume_latest", "REAL"),
        ("volume_avg_20d", "REAL"),
        ("volume_ratio", "REAL"),
        ("candle_summary", "TEXT"),
        ("tech_as_of_date", "TEXT"),
    )
    if market_cols:
        for column, column_type in additions:
            if column not in market_cols:
                conn.execute(
                    f"ALTER TABLE market_daily ADD COLUMN {column} {column_type}"
                )


def _migrate_dividend_columns(conn: sqlite3.Connection) -> None:
    """Add Yahoo dividend display columns to existing market_daily tables.

    Also ensures the display-only dividend_history table exists. Existing
    market rows are preserved and keep NULL dividend values until backfilled.
    """
    market_cols = {row[1] for row in conn.execute("PRAGMA table_info(market_daily)")}
    additions = (
        ("yahoo_dividend_yield_pct", "REAL"),
        ("yahoo_dividend_rate", "REAL"),
        ("yahoo_five_year_avg_yield_pct", "REAL"),
        ("yahoo_ex_dividend_date", "TEXT"),
    )
    if market_cols:
        for column, column_type in additions:
            if column not in market_cols:
                conn.execute(
                    f"ALTER TABLE market_daily ADD COLUMN {column} {column_type}"
                )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS dividend_history (
            ticker                 TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
            ex_date                TEXT NOT NULL,
            fiscal_year            INTEGER,
            amount                 REAL,
            currency               TEXT,
            price_on_ex_date       REAL,
            price_date_used        TEXT,
            yield_on_ex_date_pct   REAL,
            pay_date               TEXT,
            source                 TEXT NOT NULL DEFAULT 'yfinance',
            fetched_at             TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
            PRIMARY KEY (ticker, ex_date, source)
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS ix_dividend_history_ticker"
        " ON dividend_history(ticker, ex_date DESC)"
    )


def _migrate_metric_status_superseded(conn: sqlite3.Connection) -> bool:
    """H4 (Round 5.0): rebuild fundamental_metrics ให้ status รับ 'SUPERSEDED'
    (mark แถว metric งวดเก่าแทนการเก็บสองแถว active — กัน TTM ซ้อนสองงวด)."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='fundamental_metrics'"
    ).fetchone()
    if row and "'SUPERSEDED'" in (row[0] or ""):
        return False

    # ปิด implicit transaction ที่อาจค้างจาก ALTER-based migrations ก่อนหน้า
    # (BEGIN IMMEDIATE ไม่ได้ถ้ามี TX เปิดอยู่ — เกิดกับ DB ที่มีข้อมูลจริง)
    try:
        conn.commit()
    except Exception:
        pass
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DROP TABLE IF EXISTS fundamental_metrics_new")
        conn.execute(
            """
            CREATE TABLE fundamental_metrics_new (
                metric_id       INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker          TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
                metric_name     TEXT NOT NULL,
                as_of_date      TEXT NOT NULL,
                period_end_date TEXT NOT NULL,
                capital_model   TEXT NOT NULL,
                metric_value    REAL,
                status          TEXT NOT NULL CHECK (status IN ('OK','NA','DEGRADED','SUPERSEDED')),
                na_reason       TEXT,
                inputs_json     TEXT NOT NULL,
                engine_version  TEXT NOT NULL,
                computed_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                UNIQUE (ticker, metric_name, as_of_date, period_end_date, engine_version)
            )
            """
        )
        conn.execute("INSERT INTO fundamental_metrics_new SELECT * FROM fundamental_metrics")
        conn.execute("DROP TABLE fundamental_metrics")
        conn.execute("ALTER TABLE fundamental_metrics_new RENAME TO fundamental_metrics")
        conn.execute(
            "CREATE INDEX IF NOT EXISTS ix_metrics_asof "
            "ON fundamental_metrics(ticker, as_of_date DESC)"
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
    return True


def init_db(db_path: str | Path | None = None) -> Path:
    """สร้าง schema (12 ตาราง) ถ้ายังไม่มี แล้วคืน path ของไฟล์ DB

    Idempotent: เรียกซ้ำได้โดยไม่ error และไม่ทำข้อมูลเดิมหาย
    """
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    conn = get_connection(path)
    try:
        version_row = conn.execute("PRAGMA user_version").fetchone()
        current_version = (
            int(version_row[0]) if version_row and version_row[0] is not None else 0
        )
        if current_version == SCHEMA_VERSION:
            # Already on the current schema version: do not rewrite
            # PRAGMA user_version or commit again (avoids a DB sha change on
            # read-only/startup when schema & migrations are unchanged).
            return path
        conn.executescript(SCHEMA_SQL)
        _migrate_sec_filings_form_constraint(conn)
        _migrate_capital_model_constraint(conn)
        _migrate_revenue_segments_timing_constraint(conn)
        _migrate_showcase_source_columns(conn)
        _migrate_frozen_spec_columns(conn)
        _migrate_adr_columns(conn)
        _migrate_dividend_columns(conn)
        _migrate_technical_columns(conn)
        _migrate_metric_status_superseded(conn)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.commit()
    finally:
        conn.close()
    return path


ASSUMPTION_FIELDS = (
    "discount_rate",
    "dcf_growth_rate",
    "terminal_growth",
    "use_real_fcf",
    "graham_growth_g",
    "target_buy_price",
    "min_mos_pct",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def get_ticker_assumptions(conn: sqlite3.Connection, ticker: str) -> dict | None:
    """Return saved assumptions for one ticker, or None."""
    row = conn.execute(
        "SELECT ticker, discount_rate, dcf_growth_rate, terminal_growth,"
        " use_real_fcf, graham_growth_g, target_buy_price, min_mos_pct, updated_at"
        " FROM ticker_assumptions WHERE ticker=?",
        (ticker.strip().upper(),),
    ).fetchone()
    return dict(row) if row is not None else None


def upsert_ticker_assumptions(conn: sqlite3.Connection, ticker: str, data: dict) -> dict:
    """Insert or update one ticker's saved assumptions.

    Caller owns the transaction; call ``conn.commit()`` after using this.
    ``updated_at`` is always refreshed server-side.
    """
    clean_ticker = ticker.strip().upper()
    payload = {field: data.get(field) for field in ASSUMPTION_FIELDS}
    if payload["use_real_fcf"] is not None:
        payload["use_real_fcf"] = 1 if bool(payload["use_real_fcf"]) else 0
    else:
        payload["use_real_fcf"] = 0
    updated_at = _now_iso()
    conn.execute(
        "INSERT INTO ticker_assumptions"
        " (ticker, discount_rate, dcf_growth_rate, terminal_growth, use_real_fcf,"
        "  graham_growth_g, target_buy_price, min_mos_pct, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT(ticker) DO UPDATE SET"
        "  discount_rate=excluded.discount_rate,"
        "  dcf_growth_rate=excluded.dcf_growth_rate,"
        "  terminal_growth=excluded.terminal_growth,"
        "  use_real_fcf=excluded.use_real_fcf,"
        "  graham_growth_g=excluded.graham_growth_g,"
        "  target_buy_price=excluded.target_buy_price,"
        "  min_mos_pct=excluded.min_mos_pct,"
        "  updated_at=excluded.updated_at",
        (
            clean_ticker,
            payload["discount_rate"],
            payload["dcf_growth_rate"],
            payload["terminal_growth"],
            payload["use_real_fcf"],
            payload["graham_growth_g"],
            payload["target_buy_price"],
            payload["min_mos_pct"],
            updated_at,
        ),
    )
    saved = get_ticker_assumptions(conn, clean_ticker)
    if saved is None:
        raise RuntimeError("ticker_assumptions upsert did not persist")
    return saved


def delete_ticker_assumptions(conn: sqlite3.Connection, ticker: str) -> bool:
    """Delete saved assumptions; return True when a row was removed."""
    cursor = conn.execute(
        "DELETE FROM ticker_assumptions WHERE ticker=?",
        (ticker.strip().upper(),),
    )
    return cursor.rowcount > 0


def list_all_ticker_assumptions(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT ticker, discount_rate, dcf_growth_rate, terminal_growth,"
        " use_real_fcf, graham_growth_g, target_buy_price, min_mos_pct, updated_at"
        " FROM ticker_assumptions ORDER BY ticker"
    ).fetchall()
    return [dict(row) for row in rows]


def list_revenue_segments(conn: sqlite3.Connection, ticker: str,
                          period_type: str | None = None,
                          dimension_type: str | None = None) -> list[dict]:
    sql = "SELECT * FROM revenue_segments WHERE ticker=?"
    params: list = [ticker.strip().upper()]
    if period_type:
        sql += " AND period_type=?"
        params.append(period_type)
    if dimension_type:
        sql += " AND dimension_type=?"
        params.append(dimension_type)
    sql += " ORDER BY period_end, dimension_type, segment_name"
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def upsert_revenue_segment(conn: sqlite3.Connection, data: dict) -> dict:
    payload = {
        "ticker": str(data.get("ticker", "")).strip().upper(),
        "fiscal_year": data.get("fiscal_year"),
        "period_end": data.get("period_end"),
        "period_type": data.get("period_type"),
        "dimension_type": data.get("dimension_type"),
        "segment_name": data.get("segment_name"),
        "revenue": data.get("revenue"),
        "cost_of_revenue": data.get("cost_of_revenue"),
        "operating_income": data.get("operating_income"),
        "segment_da": data.get("segment_da"),
        "source_tag": data.get("source_tag"),
    }
    conn.execute(
        "INSERT INTO revenue_segments"
        " (ticker, fiscal_year, period_end, period_type, dimension_type, segment_name,"
        "  revenue, cost_of_revenue, operating_income, segment_da, source_tag)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?)"
        " ON CONFLICT(ticker, period_end, period_type, dimension_type, segment_name)"
        " DO UPDATE SET fiscal_year=excluded.fiscal_year,"
        "  revenue=excluded.revenue, cost_of_revenue=excluded.cost_of_revenue,"
        "  operating_income=excluded.operating_income, segment_da=excluded.segment_da,"
        "  source_tag=excluded.source_tag",
        tuple(payload.values()),
    )
    row = conn.execute(
        "SELECT * FROM revenue_segments WHERE ticker=? AND period_end=?"
        " AND period_type=? AND dimension_type=? AND segment_name=?",
        (payload["ticker"], payload["period_end"], payload["period_type"],
         payload["dimension_type"], payload["segment_name"]),
    ).fetchone()
    return dict(row) if row is not None else {}


def get_revenue_segments(conn: sqlite3.Connection, ticker: str,
                         period_type: str | None = None,
                         dimension_type: str | None = None) -> list[dict]:
    return list_revenue_segments(conn, ticker, period_type, dimension_type)


def delete_revenue_segment(conn: sqlite3.Connection, segment_id: int) -> bool:
    return conn.execute(
        "DELETE FROM revenue_segments WHERE id=?", (int(segment_id),)
    ).rowcount > 0


def delete_revenue_segments_for_ticker(conn: sqlite3.Connection, ticker: str) -> int:
    return conn.execute(
        "DELETE FROM revenue_segments WHERE ticker=?", (ticker.strip().upper(),)
    ).rowcount


def list_product_showcase(conn: sqlite3.Connection, ticker: str) -> list[dict]:
    return [dict(row) for row in conn.execute(
        "SELECT * FROM product_showcase WHERE ticker=? ORDER BY product_name",
        (ticker.strip().upper(),),
    ).fetchall()]


def upsert_product_showcase(conn: sqlite3.Connection, data: dict) -> dict:
    item_id = data.get("id")
    payload = (
        str(data.get("ticker", "")).strip().upper(),
        data.get("product_name"),
        data.get("revenue_model"),
        data.get("linked_segment_name"),
        data.get("manual_share_pct"),
        data.get("image_path"),
        data.get("description"),
        data.get("source") or "MANUAL",
        data.get("updated_at") or _now_iso(),
    )
    if item_id:
        conn.execute(
            "UPDATE product_showcase SET ticker=?, product_name=?, revenue_model=?,"
            " linked_segment_name=?, manual_share_pct=?, image_path=?, description=?,"
            " source=?, updated_at=? WHERE id=?",
            (*payload, int(item_id)),
        )
        row = conn.execute("SELECT * FROM product_showcase WHERE id=?", (int(item_id),)).fetchone()
    else:
        cur = conn.execute(
            "INSERT INTO product_showcase"
            " (ticker, product_name, revenue_model, linked_segment_name,"
            "  manual_share_pct, image_path, description, source, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?,?)", payload,
        )
        row = conn.execute("SELECT * FROM product_showcase WHERE id=?", (cur.lastrowid,)).fetchone()
    return dict(row) if row is not None else {}


def get_product_showcase(conn: sqlite3.Connection, ticker: str) -> list[dict]:
    return list_product_showcase(conn, ticker)


def delete_product_showcase(conn: sqlite3.Connection, item_id: int) -> bool:
    return conn.execute(
        "DELETE FROM product_showcase WHERE id=?", (int(item_id),)
    ).rowcount > 0


def list_segment_kpis(conn: sqlite3.Connection, ticker: str,
                      segment_name: str | None = None) -> list[dict]:
    sql = "SELECT * FROM segment_kpis WHERE ticker=?"
    params: list = [ticker.strip().upper()]
    if segment_name:
        sql += " AND segment_name=?"
        params.append(segment_name)
    sql += " ORDER BY segment_name, period_label, kpi_name"
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def upsert_segment_kpi(conn: sqlite3.Connection, data: dict) -> dict:
    item_id = data.get("id")
    payload = (
        str(data.get("ticker", "")).strip().upper(),
        data.get("segment_name"),
        data.get("kpi_name"),
        data.get("unit"),
        data.get("period_label"),
        data.get("kpi_value"),
        data.get("source_note"),
        data.get("source") or "MANUAL",
    )
    if item_id:
        conn.execute(
            "UPDATE segment_kpis SET ticker=?, segment_name=?, kpi_name=?, unit=?,"
            " period_label=?, kpi_value=?, source_note=?, source=? WHERE id=?",
            (*payload, int(item_id)),
        )
        row = conn.execute("SELECT * FROM segment_kpis WHERE id=?", (int(item_id),)).fetchone()
    else:
        conn.execute(
            "INSERT INTO segment_kpis"
            " (ticker, segment_name, kpi_name, unit, period_label, kpi_value, source_note, source)"
            " VALUES (?,?,?,?,?,?,?,?)"
            " ON CONFLICT(ticker, segment_name, kpi_name, period_label)"
            " DO UPDATE SET unit=excluded.unit, kpi_value=excluded.kpi_value,"
            " source_note=excluded.source_note, source=excluded.source",
            payload,
        )
        row = conn.execute(
            "SELECT * FROM segment_kpis WHERE ticker=? AND segment_name=?"
            " AND kpi_name=? AND period_label=?",
            (payload[0], payload[1], payload[2], payload[4]),
        ).fetchone()
    return dict(row) if row is not None else {}


def get_segment_kpis(conn: sqlite3.Connection, ticker: str,
                     segment_name: str | None = None) -> list[dict]:
    return list_segment_kpis(conn, ticker, segment_name)


def delete_segment_kpi(conn: sqlite3.Connection, item_id: int) -> bool:
    return conn.execute(
        "DELETE FROM segment_kpis WHERE id=?", (int(item_id),)
    ).rowcount > 0


def get_latest_ai_analysis(conn: sqlite3.Connection, ticker: str,
                           provider: str | None = None) -> dict | None:
    sql = "SELECT * FROM ai_analyses WHERE ticker=?"
    params: list = [ticker.strip().upper()]
    if provider:
        sql += " AND provider=?"
        params.append(provider)
    sql += " ORDER BY created_at DESC, id DESC LIMIT 1"
    row = conn.execute(sql, params).fetchone()
    return dict(row) if row is not None else None


def list_ai_analyses(conn: sqlite3.Connection, ticker: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM ai_analyses WHERE ticker=? ORDER BY created_at DESC, id DESC",
        (ticker.strip().upper(),),
    ).fetchall()
    return [dict(row) for row in rows]


def insert_ai_analysis(conn: sqlite3.Connection, data: dict) -> dict:
    payload = (
        str(data.get("ticker", "")).strip().upper(),
        data.get("provider"),
        data.get("model_name"),
        data.get("filing_accession"),
        data.get("filing_period_end"),
        data.get("analysis_markdown"),
        data.get("context_snapshot"),
        data.get("created_at") or _now_iso(),
    )
    cur = conn.execute(
        "INSERT INTO ai_analyses"
        " (ticker, provider, model_name, filing_accession, filing_period_end,"
        "  analysis_markdown, context_snapshot, created_at)"
        " VALUES (?,?,?,?,?,?,?,?)", payload,
    )
    row = conn.execute("SELECT * FROM ai_analyses WHERE id=?", (cur.lastrowid,)).fetchone()
    return dict(row) if row is not None else {}


def delete_ai_analysis(conn: sqlite3.Connection, analysis_id: int) -> bool:
    return conn.execute(
        "DELETE FROM ai_analyses WHERE id=?", (int(analysis_id),)
    ).rowcount > 0


if __name__ == "__main__":
    db_path = init_db()
    print(f"init_db() OK -> {db_path}")
