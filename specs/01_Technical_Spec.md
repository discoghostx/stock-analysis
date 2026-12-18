# 01 — Technical Specification (v1.1 / v0.33.0)

> **สถานะ:** ACTIVE — v1.1 / v0.33.0 · Schema v12 · 13 tables (AI workspace & technical indicators active)
> **โปรเจกต์:** Stock Analysis APP — New Concept (`I:\Stock analysis APP New Concept`)
> **Stack:** Python + SQLite + edgartools + yfinance + Streamlit
> **เอกสารแม่:** `AGENT_ENTRYPOINT.md` (ถ้าขัดกัน ให้ยึด AGENT_ENTRYPOINT ก่อน)
> **วันที่:** 2026-12-13

---

## 1. ขอบเขต (Scope)

### 1.1 In scope (v1)
- หุ้น US (10-K/10-Q) และ ADR (20-F/6-K เป็นหลัก)
- งบ 3 งบ: Income Statement (IS), Balance Sheet (BS), Cash Flow (CF)
- Canonical layer ที่ทำความสะอาดข้อมูลก่อนลง SQL
- Metrics/valuation: P/E, PEG, DCF, Graham, Margin of Safety (+ P/B, ROE, FCF Yield)
- UI เดียว (Streamlit) อ่านจาก SQL เท่านั้น

### 1.2 Out of scope (v1)
- Real-time streaming price, options, technical analysis
- งบธนาคาร/ประกันแบบละเอียด (10-Q call reports, combined ratio) — เก็บเฉพาะ field ที่ใช้ตัดสินใจ valuation แบบง่าย
- REIT/FFO (reserved ใน enum แต่ยังไม่ implement)
- Multi-user, cloud sync, authentication
- Backtesting / portfolio management

---

## 2. สถาปัตยกรรมและขอบเขตโมดูล

```
            ┌──────────────┐
 Ticker ───▶│  companies   │──── New? ──yes──▶ SEC (edgartools) ──▶ sec_filings ──▶ canonical_financials
            └──────────────┘                                              ▲                 │
                   │ Already: skip SEC (I-2)                             │                 │
                   ▼                                                      │                 │
             Macro Check (TTL 7d, FRED) ───────▶ macro_rates             │                 │
                   │                                                      │                 │
                   ▼                                                      │                 │
             Market & FX (yfinance, every view) ─▶ market_daily           │                 │
                   │                                                      │                 │
                   ▼                                                      ▼                 ▼
             Streamlit UI ──อ่าน SQL──▶ metrics engine (คำนวณสด) ──▶ fundamental_metrics (snapshot)
```

### 2.1 Module boundaries (จะสร้างใน Step 2+)

| Module | หน้าที่ | ห้ามทำ |
|---|---|---|
| `src/database.py` | SCHEMA_SQL + `init_db()` + `get_connection()` (WAL, FK on), migration, upsert helpers | business logic |
| `src/ingest/companies.py` | ticker → CIK, US/ADR, currency, adr_ratio, capital_model | คำนวณ ratio |
| `src/ingest/sec_edgar.py` | ดึง 3 งบ + filing metadata, เก็บ raw | ตีความ/แปลงค่า |
| `src/canonical.py` | ยืนยันงวด, YTD→standalone, sign, FX/ADR, mapping (Step 3 — pure, ยังไม่เขียน DB) | อ่าน UI |
| `src/ingest/market.py`, `macro.py` | ราคา/FX/forward EPS/growth, FRED | คำนวณ valuation |
| `src/calc_engine.py` | TTM/valuation/ranking จาก DB (P/E, PEG, DCF, Graham, MOS) | เขียน DB / เรียก network |
| `src/app.py` | Streamlit 2 หน้า (Market Overview / Stock Analysis) + `@st.cache_data` | SQL ดิบ, canonical logic |

**หลักการ:** canonical = ตัวเดียวที่เขียน `canonical_financials`; metrics = pure function ที่รับ dict/rows และคืนค่าตัวเลข + inputs_json

---

## 3. ข้อตกลงการเก็บข้อมูล (Storage Conventions)

| หัวข้อ | ข้อกำหนด |
|---|---|
| DB file | `data/stock_analysis.db` (SQLite 3, single writer) |
| PRAGMA | `journal_mode=WAL`, `foreign_keys=ON`, `busy_timeout=5000`, `synchronous=NORMAL` |
| Timestamp | TEXT ISO-8601 UTC `YYYY-MM-DDTHH:MM:SS.sssZ` |
| Date | TEXT `YYYY-MM-DD` |
| หน่วยเงิน | REAL หน่วยเต็ม (absolute units) **ไม่ใช่** พัน/ล้าน เช่น 383,285,000,000.0 |
| per-share | REAL หน่วยสกุลเงินต่อ 1 share/ADR |
| ratio/growth | REAL ทศนิยม (0.12 = 12%) |
| NULL policy | ไม่มีข้อมูล = NULL + quality flag; **ห้ามเติม 0 / interpolate / extrapolate** |
| Precision | REAL (double, ~15–16 หลัก) เพียงพอต่อมูลค่าถึง 1e12; ปัดเศษเฉพาะตอนแสดงผล |
| Idempotency | ทุก write เป็น UPSERT ด้วย natural key (§5.8) |
| Transaction | TX-A งบ SEC = 1 filing ต่อ 1 transaction (atomic) · TX-B market · TX-C macro · TX-D metric snapshot |
| Schema version | `PRAGMA user_version = 13` / `SCHEMA_VERSION = 13` + `src/database.py::SCHEMA_SQL` เป็น source of truth |

---

## 4. ERD

**ERD summary (13 tables):** `companies` is the parent for `sec_filings`, `canonical_financials`, `fundamental_metrics`, `market_daily`, `dividend_history`, `ticker_assumptions`, `revenue_segments`, `product_showcase`, `segment_kpis`, and `ai_analyses`; `sec_filings` sources `canonical_financials`. Macro tables `macro_rates` and `macro_ohlc` are system-wide (not ticker-scoped).

```mermaid
erDiagram
    companies ||--o{ sec_filings : has
    companies ||--o{ canonical_financials : owns
    companies ||--o{ fundamental_metrics : has
    companies ||--o{ market_daily : has
    companies ||--o{ dividend_history : has
    companies ||--o{ ticker_assumptions : has
    companies ||--o{ revenue_segments : has
    companies ||--o{ product_showcase : has
    companies ||--o{ segment_kpis : has
    companies ||--o{ ai_analyses : has
    sec_filings ||--o{ canonical_financials : sources
    companies {
        text ticker PK
        text cik
        text security_type
        text reporting_currency
        real adr_ratio
        text capital_model
        text fiscal_year_end
    }
    sec_filings {
        int filing_id PK
        text accession_number
        text form_type
        text period_end_date
        int duration_days
        text period_type
        text parse_status
    }
    canonical_financials {
        int financial_id PK
        text statement_type
        text line_item
        text period_type
        text period_end_date
        real value_local
        real fx_to_usd
        real value_usd
        text quality_flag
    }
    fundamental_metrics {
        int metric_id PK
        text metric_name
        text as_of_date
        real metric_value
        text status
        text inputs_json
    }
    market_daily {
        text ticker PK
        text price_date PK
        real close_price_usd
        real forward_eps_usd
        real growth_estimate
    }
    macro_rates {
        text series_code PK
        text observation_date PK
        real value
        text fetched_at
    }
```

---

## 5. โครงสร้างตาราง SQL (13 ตาราง)

> DDL ด้านล่างเป็น SQLite dialect และเป็น **ข้อกำหนด** — Step 2 สร้างใน `src/database.py` (ตัวแปร `SCHEMA_SQL`; เติม `IF NOT EXISTS` เพื่อ idempotency) เพิ่ม index ได้ ห้ามตัด column/constraint

### 5.1 `companies` — Registry

```sql
CREATE TABLE companies (
    ticker                    TEXT NOT NULL PRIMARY KEY,                 -- 'AAPL', 'TSM'
    cik                       TEXT NOT NULL UNIQUE CHECK (length(cik) = 10),  -- zero-padded
    company_name              TEXT NOT NULL,
    security_type             TEXT NOT NULL CHECK (security_type IN ('US','ADR')),
    security_type_source      TEXT NOT NULL DEFAULT 'sec_form'
                              CHECK (security_type_source IN ('sec_form','manual')),
    exchange                  TEXT,                                      -- 'NASDAQ','NYSE', NULL = OTC
    reporting_currency        TEXT NOT NULL,                             -- ISO 4217 จาก XBRL
    reporting_currency_source TEXT NOT NULL DEFAULT 'xbrl'
                              CHECK (reporting_currency_source IN ('xbrl','manual')),
    trading_currency          TEXT NOT NULL DEFAULT 'USD',
    adr_ratio                 REAL NOT NULL DEFAULT 1.0
                              CHECK (adr_ratio > 0),                     -- 1 ADR = กี่ ordinary share
    adr_ratio_source          TEXT NOT NULL DEFAULT 'manual'
                              CHECK (adr_ratio_source IN ('manual','assumed_1_1')),
    capital_model             TEXT NOT NULL DEFAULT 'standard'
                              CHECK (capital_model IN ('asset_light','asset_heavy','bank','insurance','utility','reit','unclassified','standard')),
    fiscal_year_end           TEXT CHECK (fiscal_year_end GLOB '[0-9][0-9]-[0-9][0-9]'),  -- 'MM-DD'
    fiscal_year_end_source    TEXT,                                      -- 'dei','computed','manual'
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
```

**ความหมาย `adr_ratio`:** จำนวน ordinary shares ที่ 1 ADR แทน (TSM 5:1 → `5.0`) — ใช้คูณกับค่าต่อหุ้น (per-share) เท่านั้น
ค่า US ต้องเป็น 1.0 เสมอ; ADR ต้องกรอกจาก depositary สัญญา (manual) และบันทึก source

**Capital model detection (ค่าเริ่มต้น):**
`SIC 4900–4999 → utility`, `SIC 6020–6036 → bank`, `SIC 6311–6411 → insurance`, `SIC 6798 → reit`;
`SIC 35xx/36xx/37xx → asset_heavy`, อื่น ๆ → `asset_light`; ไม่มี SIC → `unclassified`; Owner override ได้ผ่าน `capital_model` + `notes`
กลุ่มที่ใช้จริงมี 7 แบบ: `asset_light`, `asset_heavy`, `bank`, `insurance`, `utility`, `reit`, `unclassified` (`standard` เป็น legacy alias → asset_light)

---

### 5.2 `sec_filings` — Filing index / provenance

```sql
CREATE TABLE sec_filings (
    filing_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker           TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    accession_number TEXT NOT NULL,
    form_type        TEXT NOT NULL
                     CHECK (form_type IN ('10-K','10-Q','20-F','40-F','6-K','10-K/A','10-Q/A','20-F/A','40-F/A','6-K/A')),
    is_amendment     INTEGER NOT NULL DEFAULT 0 CHECK (is_amendment IN (0,1)),
    filed_date       TEXT NOT NULL,                       -- YYYY-MM-DD
    period_end_date  TEXT,                                -- งวดหลักของ filing (NULL = event-only 6-K)
    duration_days    INTEGER,                             -- ความยาวงวดหลัก (period_start ถึง period_end)
    period_type      TEXT CHECK (period_type IN ('Q','H','9M','Y')),
    fiscal_year      INTEGER,
    fiscal_period    TEXT,                                -- 'Q1','Q2','Q3','Q4','H1','H2','9M','FY'
    source_url       TEXT NOT NULL,                       -- https://www.sec.gov/Archives/...
    raw_path         TEXT,                                -- NULL — SEC filings are streamed on-demand; not saved to data/raw/
    parse_status     TEXT NOT NULL DEFAULT 'queued'
                     CHECK (parse_status IN ('queued','parsed','partial','failed','skipped')),
    parse_error      TEXT,
    quality_flags    TEXT NOT NULL DEFAULT '[]',          -- JSON array
    retrieved_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    UNIQUE (ticker, accession_number)
);
```

**หมายเหตุ:** `period_type/period_end_date` ของ filing = งวดหลักที่ filing ยื่น; ส่วน **แต่ละตัวเลข** มี `duration_days` ของตัวเองใน `canonical_financials` (10-Q 1 ฉบับมีทั้ง context 3M และ 9M)

---

### 5.3 `canonical_financials` — Canonical facts (long format)

```sql
CREATE TABLE canonical_financials (
    financial_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker             TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    filing_id          INTEGER NOT NULL REFERENCES sec_filings(filing_id) ON DELETE CASCADE,
    statement_type     TEXT NOT NULL CHECK (statement_type IN ('IS','BS','CF')),
    line_item          TEXT NOT NULL,                     -- canonical key (§6)
    period_type        TEXT NOT NULL CHECK (period_type IN ('I','Q','H','9M','Y')),
    period_end_date    TEXT NOT NULL,
    period_start_date  TEXT,                              -- NULL เมื่อเป็น instant (BS)
    duration_days      INTEGER,
    fiscal_year        INTEGER NOT NULL,
    fiscal_period      TEXT NOT NULL,
    unit_basis         TEXT NOT NULL
                       CHECK (unit_basis IN ('currency_amount','per_share','shares')),
    raw_value_local    REAL,                              -- ค่าที่ filing รายงานจริง (ก่อนแปลง)
    value_local        REAL,                              -- standalone / annual, sign-normalized (สกุลรายงาน)
    de_cumulation      TEXT NOT NULL DEFAULT 'NONE'
                       CHECK (de_cumulation IN ('NONE','DIRECT_QUARTER','YTD_DIFF','Q4_DERIVED','FY_DIRECT')),
    fx_to_usd          REAL NOT NULL DEFAULT 1.0 CHECK (fx_to_usd > 0),
    value_usd          REAL,
    reporting_currency TEXT NOT NULL,
    source_taxonomy    TEXT CHECK (source_taxonomy IN ('us-gaap','ifrs-full','dei','custom')),
    source_tag         TEXT,
    quality_flag       TEXT NOT NULL DEFAULT 'OK',        -- primary code (§10)
    quality_flags      TEXT NOT NULL DEFAULT '[]',        -- JSON array (ครบทุก code)
    notes              TEXT,
    ingested_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    accounting_standard TEXT CHECK (accounting_standard IN ('US_GAAP','IFRS')),
    filed_date         TEXT,                              -- provenance: sec_filings.filed_date
    source             TEXT,                              -- SEC_20F / SEC_10Q / SEC_6K / YAHOO_Q (ADR provenance)
    status             TEXT NOT NULL DEFAULT 'ACTIVE'
                       CHECK (status IN ('ACTIVE','SUPERSEDED')),
    remark             TEXT,                              -- Yahoo Quarterly / SEC 6-K + Yahoo OCF
    CHECK (
        (statement_type = 'BS' AND period_type = 'I'
            AND period_start_date IS NULL AND duration_days IS NULL)
        OR
        (statement_type IN ('IS','CF') AND period_type IN ('Q','H','9M','Y')
            AND period_start_date IS NOT NULL AND duration_days IS NOT NULL)
    ),
    UNIQUE (ticker, statement_type, line_item, period_type, period_end_date)
);

CREATE TABLE adr_sync_state (
    ticker               TEXT NOT NULL PRIMARY KEY,
    fye_mmdd             TEXT,
    sec_format_type      TEXT CHECK (sec_format_type IN ('10Q_XBRL','6K_HTML','6K_IMAGE') OR sec_format_type IS NULL),
    last_20f_accession   TEXT,
    last_20f_period_end  TEXT,
    last_sec_check_at    DATETIME,
    last_yahoo_sync_at   DATETIME
);
```

**นโยบาย restatement:** ถ้าหลาย filing รายงานงวดเดียวกัน ให้เก็บค่าจาก filing ที่ `filed_date` ใหม่ที่สุด (tie-break accession มากกว่า) — canonical layer เลือกก่อน write (ห้ามให้ SQLite เลือกตามลำดับ insert)

**Frozen Spec v1.0 provenance:** `accounting_standard` (`US_GAAP` / `IFRS`) เก็บทั้งใน `companies` และ `canonical_financials` โดยพิจารณาจากมาตรฐานการรายงานจริง ไม่ infer จาก `source_taxonomy` อย่างเดียว; `canonical_financials.filed_date` mirror `sec_filings.filed_date` ผ่าน `filing_id` เพื่อใช้ป้องกัน look-ahead bias ในขั้นถัดไป

---

### 5.4 `fundamental_metrics` — Snapshot ของ metric ที่คำนวณสด

```sql
CREATE TABLE fundamental_metrics (
    metric_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker          TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    metric_name     TEXT NOT NULL,        -- 'pe_ttm','forward_pe','peg','pb','roe','fcf_yield',
                                          -- 'dcf_value','graham_number','margin_of_safety','ev_ebitda'
    as_of_date      TEXT NOT NULL,        -- วันที่ประเมิน (ปกติ = price_date)
    period_end_date TEXT NOT NULL,        -- งวดการเงินที่ใช้ anchor (TTM window end)
    capital_model   TEXT NOT NULL,
    metric_value    REAL,
    status          TEXT NOT NULL CHECK (status IN ('OK','NA','DEGRADED','SUPERSEDED')),
    na_reason       TEXT,                 -- NULL เมื่อ OK
    inputs_json     TEXT NOT NULL,        -- {"price":..,"eps_ttm":..,"rf":..,"params":{...},"sources":{...}}
    engine_version  TEXT NOT NULL,        -- bump เมื่อสูตรเปลี่ยน
    computed_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    UNIQUE (ticker, metric_name, as_of_date, period_end_date, engine_version)
);
```

**บทบาท:** UI คำนวณสดตาม pipeline ข้อ 6; ตารางนี้เก็บ snapshot เพื่อ audit/reproducibility และ cache ภายใน request เดียว — **ไม่ใช่** แหล่งความจริงของ metric

---

### 5.5 `market_daily`

```sql
CREATE TABLE market_daily (
    ticker             TEXT NOT NULL REFERENCES companies(ticker) ON DELETE CASCADE,
    price_date         TEXT NOT NULL,
    close_price_local  REAL,              -- ราคาตามสกุลที่ซื้อขาย (ADR = USD/ADR)
    fx_to_usd          REAL NOT NULL DEFAULT 1.0 CHECK (fx_to_usd > 0),
    close_price_usd    REAL,
    shares_outstanding REAL,              -- ordinary shares (จาก SEC/cover page)
    market_cap_usd     REAL,              -- USD (ADR: price × ordinary/ratio)
    beta               REAL,              -- yfinance info['beta']
    forward_eps_usd    REAL,              -- consensus forward EPS หน่วย USD ต่อ 1 ADR/share
    growth_estimate    REAL,              -- ทศนิยม (0.12 = 12%)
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
```

### 5.5.1 `dividend_history` — Yahoo Finance display-only dividend history

```sql
CREATE TABLE dividend_history (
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
```

**ทุกครั้งที่เปิดดู:** fetch ราคาปิดล่าสุด → upsert แถวของ `price_date` วันนั้น; ถ้า fetch ไม่สำเร็จ → ใช้แถวล่าสุด + flag `STALE_PRICE` (ห้าม crash)

---

### 5.6 `macro_rates`

```sql
CREATE TABLE macro_rates (
    series_code      TEXT NOT NULL,        -- 'DGS10','DGS2','DGS30','FEDFUNDS','T10Y2Y','VIXCLS'
    observation_date TEXT NOT NULL,
    value            REAL NOT NULL,
    unit             TEXT NOT NULL DEFAULT 'percent',
    source           TEXT NOT NULL DEFAULT 'FRED',
    fetched_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    PRIMARY KEY (series_code, observation_date)
);
```

### 5.6.1 `macro_ohlc` — daily OHLC สำหรับกราฟแท่งเทียน

```sql
CREATE TABLE macro_ohlc (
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
```

### 5.6.2 `ticker_assumptions` — saved per-ticker valuation assumptions

```sql
CREATE TABLE ticker_assumptions (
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
```

### 5.6.3 `revenue_segments` — SEC XBRL dimension facts

```sql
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
);
```

### 5.6.4 `product_showcase` — manual product/service cards

```sql
CREATE TABLE product_showcase (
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
```

### 5.6.5 `segment_kpis` — operational KPIs from MD&A

```sql
CREATE TABLE segment_kpis (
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
```

### 5.6.6 `ai_analyses` — AI analysis history

```sql
CREATE TABLE ai_analyses (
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
```

---
**TTL 7 วันแบบใช้ร่วมกันทั้งระบบ:** ก่อนใช้ macro ให้ดู `MAX(fetched_at)` ต่อ series; ถ้าเก่ากว่า 7 วัน หรือยังไม่มี → fetch ชุดที่ stale ทั้งหมดในลูปเดียว แล้ว upsert; ถ้า fetch ล้มเหลว → คงข้อมูลเดิม + `STALE_MACRO`

---

### 5.7 Indexes (ขั้นต่ำ)

```sql
CREATE INDEX ix_sec_filings_period   ON sec_filings(ticker, period_end_date DESC, period_type);
CREATE INDEX ix_cf_series            ON canonical_financials(ticker, statement_type, line_item, period_end_date DESC);
CREATE INDEX ix_cf_period            ON canonical_financials(ticker, period_end_date DESC);
CREATE INDEX ix_metrics_asof         ON fundamental_metrics(ticker, as_of_date DESC);
CREATE INDEX ix_macro_latest         ON macro_rates(series_code, observation_date DESC);
CREATE INDEX ix_macro_ohlc_latest    ON macro_ohlc(series_code, observation_date DESC);
```

### 5.8 Natural keys (UPSERT targets)

| Table | Key |
|---|---|
| companies | `ticker` |
| sec_filings | `(ticker, accession_number)` |
| canonical_financials | `(ticker, statement_type, line_item, period_type, period_end_date)` |
| fundamental_metrics | `(ticker, metric_name, as_of_date, period_end_date, engine_version)` |
| market_daily | `(ticker, price_date)` |
| macro_rates | `(series_code, observation_date)` |
| macro_ohlc | `(series_code, observation_date)` |
| ticker_assumptions | `ticker` |
| revenue_segments | `(ticker, period_end, period_type, dimension_type, segment_name)` |
| product_showcase | `id` (manual) |
| segment_kpis | `(ticker, segment_name, kpi_name, period_label)` |

---

## 6. Canonical Line-Item Dictionary — "รายการตัวเลขดิบจากงบทั้ง 3 งบ"

**Sign convention ของทั้งระบบ (บังคับ):**
- `+` = เก็บเป็น **ค่าบวกเสมอ** (magnitude) แม้ XBRL จะรายงานค่าลบ
- `signed` = เก็บตามจริง (กำไร/ขาดทุนติดลบได้)
- `instant` = ยอด ณ วันสิ้นงวด (BS) — ไม่มี duration
- `per_share` = สกุลเงินต่อ 1 ordinary share (ยังไม่คูณ adr_ratio)
- `shares` = จำนวนหุ้น

**ลำดับความสำคัญของ tag:** ใช้ตัวแรกที่พบ (us-gaap สำหรับ 10-K/10-Q, ifrs-full สำหรับ 20-F/6-K) — ห้าม fallback ข้าม taxonomy ในงวดเดียวกัน

### 6.1 Income Statement (IS)

| canonical line_item | unit | sign | required | us-gaap (priority) | ifrs-full (priority) | fallback |
|---|---|---|---|---|---|---|
| `revenue` | currency_amount | + | ✅ | `RevenueFromContractWithCustomerExcludingAssessedTax`, `Revenues`, `SalesRevenueNet` | `Revenue` | — |
| `cost_of_revenue` | currency_amount | + | ✅ | `CostOfRevenue`, `CostOfGoodsAndServicesSold` | `CostOfSales` | — |
| `gross_profit` | currency_amount | + | ⭕ | `GrossProfit` | `GrossProfit` | `revenue − cost_of_revenue` (G6) |
| `rnd` | currency_amount | + | ⭕ | `ResearchAndDevelopmentExpense` | `ResearchAndDevelopmentExpense` | — |
| `sga` | currency_amount | + | ⭕ | `SellingGeneralAndAdministrativeExpense` | `AdministrativeExpense` | — |
| `operating_expenses` | currency_amount | + | ⭕ | `OperatingExpenses` | `OperatingExpense` (taxonomy varies) | — |
| `operating_income` | currency_amount | signed | ⭕ | `OperatingIncomeLoss` | `ProfitLossFromOperatingActivities` | `pretax_income + interest_expense` (G6, standard only) |
| `interest_expense` | currency_amount | + | ⭕ | `InterestExpense`, `InterestExpenseNonoperating` | `FinanceCosts` | — (G2: abs) |
| `interest_income` | currency_amount | + | ⭕ | `InvestmentIncomeInterest`, `InterestIncomeCalculatedUsingEffectiveInterestMethod`, `OtherInterestIncome`, `RevenueFromInterest`, `InterestAndDividendIncomeOperating`, `InterestAndFeeIncomeLoansAndLeases`, `InterestIncomeOperating` | `FinanceIncome` | — |
| `provision_credit_losses` | currency_amount | + | ⭕ | `ProvisionForLoanLeaseAndOtherLosses`, `ProvisionForLoanAndLeaseLosses`, `ProvisionForCreditLosses` | `ImpairmentLossOnFinancialAssets` | — |
| `premiums_earned` | currency_amount | + | ⭕ | `PremiumsEarnedNet`, `InsurancePremiumsRevenueNet` | — | — |
| `policy_claims_benefits` | currency_amount | + | ⭕ | `PolicyholderBenefitsAndClaimsIncurredNet`, `BenefitsLossesAndExpenses` | — | — |
| `other_nonoperating` | currency_amount | signed | ⭕ | `NonoperatingIncomeExpense` | `OtherGainsLosses` | — |
| `pretax_income` | currency_amount | signed | ✅ | `IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest`, `IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments` | `ProfitLossBeforeTax` | — |
| `income_tax_expense` | currency_amount | + | ✅ | `IncomeTaxExpenseBenefit` | `IncomeTaxExpenseContinuingOperations` | — |
| `net_income` | currency_amount | signed | ✅ | `NetIncomeLoss` | `ProfitLoss` | — |
| `net_income_common` | currency_amount | signed | ⭕ | `NetIncomeLossAvailableToCommonStockholdersBasic` | `ProfitLossAttributableToOwnersOfParent` | — |
| `eps_basic` | per_share | signed | ⭕ | `EarningsPerShareBasic` | `BasicEarningsLossPerShare` | — |
| `eps_diluted` | per_share | signed | ✅* | `EarningsPerShareDiluted` | `DilutedEarningsLossPerShare` | *ถ้าไม่มี → `eps_basic` + flag `EPS_DILUTED_MISSING` |
| `shares_basic_wa` | shares | + | ⭕ | `WeightedAverageNumberOfSharesOutstandingBasic` | `WeightedAverageNumberOfOrdinarySharesOutstandingBasic` | — |
| `shares_diluted_wa` | shares | + | ⭕ | `WeightedAverageNumberOfDilutedSharesOutstanding` | `WeightedAverageNumberOfDilutedSharesOutstanding` | — |
| `dividends_per_share` | per_share | + | ⭕ | `CommonStockDividendsPerShareDeclared` | `DividendsPerShare` (varies) | — |
| `ebitda` | currency_amount | signed | ⭕ | (derived) `operating_income + depreciation_amortization` | (derived) | — (standard only) |

### 6.2 Balance Sheet (BS) — instant

| canonical line_item | unit | sign | required | us-gaap (priority) | ifrs-full (priority) | fallback |
|---|---|---|---|---|---|---|
| `cash_and_equivalents` | currency_amount | instant | ✅ | `CashAndCashEquivalentsAtCarryingValue` | `CashAndCashEquivalents` | — |
| `short_term_investments` | currency_amount | instant | ⭕ | `ShortTermInvestments`, `MarketableSecuritiesCurrent` | `CurrentInvestments` (varies) | NULL |
| `accounts_receivable` | currency_amount | instant | ⭕ | `AccountsReceivableNetCurrent` | `CurrentTradeReceivables` | — |
| `inventory` | currency_amount | instant | ⭕ | `InventoryNet` | `Inventories` | — |
| `other_current_assets` | currency_amount | instant | ⭕ | `OtherAssetsCurrent` | (varies) | — |
| `current_assets` | currency_amount | instant | ✅ | `AssetsCurrent` | `CurrentAssets` | — |
| `ppe_net` | currency_amount | instant | ⭕ | `PropertyPlantAndEquipmentNet` | `PropertyPlantAndEquipment` | — |
| `goodwill` | currency_amount | instant | ⭕ | `Goodwill` | `Goodwill` | — |
| `intangibles` | currency_amount | instant | ⭕ | `IntangibleAssetsNetExcludingGoodwill` | `IntangibleAssetsOtherThanGoodwill` | — |
| `long_term_investments` | currency_amount | instant | ⭕ | `LongTermInvestments` | (varies) | — |
| `total_assets` | currency_amount | instant | ✅ | `Assets` | `Assets` | — |
| `accounts_payable` | currency_amount | instant | ⭕ | `AccountsPayableCurrent` | `TradeAndOtherPayablesCurrent` | — |
| `short_term_debt` | currency_amount | instant | ⭕ | `ShortTermBorrowings`, `LongTermDebtCurrent`, `DebtCurrent` | `CurrentBorrowings` | — |
| `current_liabilities` | currency_amount | instant | ✅ | `LiabilitiesCurrent` | `CurrentLiabilities` | — |
| `long_term_debt` | currency_amount | instant | ⭕ | `LongTermDebtNoncurrent`, `LongTermDebt` | `NoncurrentBorrowings` | — |
| `operating_lease_liability` | currency_amount | instant | ⭕ | `OperatingLeaseLiability` (หรือ `Current + Noncurrent`) | — | `OperatingLeaseLiabilityCurrent + OperatingLeaseLiabilityNoncurrent` |
| `finance_lease_liability` | currency_amount | instant | ⭕ | `FinanceLeaseLiability` (หรือ `Current + Noncurrent`) | `LeaseLiabilities` (หรือ `CurrentLeaseLiabilities + NoncurrentLeaseLiabilities`) | — |
| `total_liabilities` | currency_amount | instant | ✅ | `Liabilities` | `Liabilities` | — |
| `total_equity` | currency_amount | instant | ✅ | `StockholdersEquity` | `Equity` | — |
| `minority_interest` | currency_amount | instant | ⭕ | `MinorityInterest` | `NoncontrollingInterests` | — |
| `retained_earnings` | currency_amount | instant | ⭕ | `RetainedEarningsAccumulatedDeficit` | `RetainedEarnings` | — |
| `shares_outstanding` | shares | instant | ✅ | `dei:EntityCommonStockSharesOutstanding` (cover), `CommonStockSharesOutstanding` | `NumberOfSharesOutstanding` | — |
| `real_estate_assets` | currency_amount | instant | ⭕ | `RealEstateInvestmentPropertyNet` | — | — |

> `total_debt`, `book_value_per_share`, `tangible_book_value` **ไม่เก็บ** ใน canonical — คำนวณใน metrics จาก field ข้างต้น

**Bank model (optional, v1):** `net_interest_income` (`InterestIncomeExpenseNet` / `InterestRevenueExpenseNet`), `loans_net` (`LoansAndLeasesReceivableNetReportedAmount` / `LoansAndAdvancesToCustomers`), `deposits` (`Deposits` / `DepositsFromCustomers`), `provision_credit_losses` (`ProvisionForLoanLeaseAndOtherLosses` / `ImpairmentLossOnFinancialAssets`)

### 6.3 Cash Flow Statement (CF)

| canonical line_item | unit | sign | required | us-gaap (priority) | ifrs-full (priority) | fallback |
|---|---|---|---|---|---|---|
| `net_income_cf` | currency_amount | signed | ⭕ | `NetIncomeLoss` | `ProfitLoss` | — |
| `depreciation_amortization` | currency_amount | + | ⭕ | `DepreciationDepletionAndAmortization`, `DepreciationAmortizationAndAccretionNet`, `DepreciationAndAmortization` | `DepreciationAmortisationExpense` | — |
| `stock_based_comp` | currency_amount | + | ⭕ | `ShareBasedCompensation` | `ShareBasedPaymentExpense` | — |
| `deferred_tax` | currency_amount | signed | ⭕ | `DeferredIncomeTaxExpenseBenefit` | `DeferredTaxExpenseIncomeRecognisedInProfitOrLoss` | — |
| `working_capital_change` | currency_amount | signed | ⭕ | `IncreaseDecreaseInOperatingCapital` | `IncreaseDecreaseInWorkingCapital` | — |
| `operating_cash_flow` (`ocf`) | currency_amount | signed | ✅ | `NetCashProvidedByUsedInOperatingActivities` | `CashFlowsFromUsedInOperatingActivities` | — (G4: NULL ได้เฉพาะ 6-K) |
| `capex` | currency_amount | + | ✅ | `PaymentsToAcquirePropertyPlantAndEquipment` | `PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities` | — (G2: abs) |
| `intangible_capex` | currency_amount | + | ⭕ | `PaymentsToAcquireIntangibleAssets` | `PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities` | ห้ามปนกับ `capex`/`PaymentsToAcquireProductiveAssets` (G2: abs) |
| `interest_paid` | currency_amount | + | ⭕ | `InterestPaidNet`, `InterestPaid` | `InterestPaidClassifiedAsFinancingActivities` | — (G2: abs; CF annual-average FX) |
| `acquisitions` | currency_amount | + | ⭕ | `PaymentsToAcquireBusinessesNetOfCashAcquired` | `CashFlowsUsedInObtainingControlOfSubsidiaries` (varies) | — (G2: abs) |
| `investing_cash_flow` | currency_amount | signed | ⭕ | `NetCashProvidedByUsedInInvestingActivities` | `CashFlowsFromUsedInInvestingActivities` | — |
| `debt_issued` | currency_amount | + | ⭕ | `ProceedsFromIssuanceOfLongTermDebt`, `ProceedsFromIssuanceOfDebt` | `ProceedsFromBorrowingsClassifiedAsFinancingActivities` | — |
| `debt_repaid` | currency_amount | + | ⭕ | `RepaymentsOfLongTermDebt` | `RepaymentsOfBorrowingsClassifiedAsFinancingActivities` | — (G2: abs) |
| `dividends_paid` | currency_amount | + | ⭕ | `PaymentsOfDividendsCommonStock`, `PaymentsOfDividends` | `DividendsPaidClassifiedAsFinancingActivities` | — (G2: abs) |
| `buybacks` | currency_amount | + | ⭕ | `PaymentsForRepurchaseOfCommonStock` | `PaymentsForRepurchaseOfEquity` (varies) | — (G2: abs) |
| `financing_cash_flow` | currency_amount | signed | ⭕ | `NetCashProvidedByUsedInFinancingActivities` | `CashFlowsFromUsedInFinancingActivities` | — |
| `fx_effect` | currency_amount | signed | ⭕ | `EffectOfExchangeRateOnCashAndCashEquivalents` | `EffectOfExchangeRateChangesOnCashAndCashEquivalents` | — |
| `net_change_in_cash` | currency_amount | signed | ⭕ | `CashAndCashEquivalentsPeriodIncreaseDecrease` | `IncreaseDecreaseInCashAndCashEquivalents` | — |
| `free_cash_flow` (`fcf`) | currency_amount | signed | ⭕ | (derived) `ocf − capex` | (derived) | NULL ถ้า OCF หรือ capex ขาด (ห้ามแทน 0) |

> Tag ที่กำกับ "(varies)" ต้องยืนยันกับ fixture จริงของ edgartools ก่อน-hardcode (Step 2) — ถ้าไม่ตรงให้ใช้ tag ที่พบจริง + บันทึกใน `notes`

---

## 7. Flaw Guards (รายละเอียด algorithm)

### 7.1 G1 — YTD-to-Standalone

ใช้กับ **IS และ CF เท่านั้น** (BS เป็น instant ไม่แปลง)

**ขั้นที่ 1 — จำแนก duration จาก `duration_days`**

| ช่วงวัน | period_type | ความหมาย |
|---|---|---|
| 75–105 | `Q` | 1 ไตรมาส (รวม 13-week / 52–53 week FY) |
| 160–200 | `H` | ครึ่งปี (ADR บางรายรายงานครึ่งปี) |
| 250–290 | `9M` | 9 เดือน |
| 350–380 | `Y` | ปีเต็ม (52w = 364, 53w = 371) |

นอกช่วงทั้งหมด → ไม่ insert + `PARSE_ANOMALY` (ห้ามเดา)

**ขั้นที่ 2 — เลือก/คำนวณ standalone**

```
ถ้า 75 ≤ d ≤ 105:
    value = raw; mode = 'DIRECT_QUARTER'          # 10-Q ปกติมี context 3M อยู่แล้ว
ถ้า d ∈ {H, 9M}:
    base = ค่าสะสมของงวดก่อนหน้าใน FY เดียวกัน (H1→Q1, 9M→H1 หรือ Q1+Q2)
    ถ้า base มีค่า: value = raw − base; mode = 'YTD_DIFF'
    ถ้า base ไม่มี: value = NULL; flag = 'YTD_BASE_MISSING'
ถ้า 350 ≤ d ≤ 380:
    value = raw; mode = 'FY_DIRECT'
ถ้าเป็น Q4 ของ FY ที่มีทั้ง FY และ 9M แต่ไม่มี Q4 standalone:
    Q4 = FY − 9M; mode = 'Q4_DERIVED'             # 10-K ไม่รายงาน Q4 แยก
```

**ขั้นที่ 3 — Chain validation**
- ค่าที่นำมาลบกันต้องมาจาก **FY เดียวกัน**, งวดก่อนหน้าต้องจบติดกัน (±10 วัน) และมาจาก **filing basis เดียวกัน** (ห้ามลบข้าม restatement รอบใหม่)
- ห้ามลบข้ามปีงบประมาณ
- ยอดลบที่ได้ติดลบได้ตามจริง (เช่น OCF Q4 ติดลบ) — ห้าม abs

**ขั้นที่ 4 — บันทึก**
- เก็บ `raw_value_local` = ค่าที่ filing รายงาน (YYT/quarter ตามที่ใช้), `value_local` = standalone, `de_cumulation` = mode
- `YTD_DIFF` → flag `YTD_DIFF_APPLIED`; `Q4_DERIVED` → flag `Q4_DERIVED`
- กรณี 10-Q มี context 3M: ใช้ 3M เป็น `DIRECT_QUARTER` (ค่าที่รายงานตรงๆ ชนะค่าที่คำนวณได้เสมอ)

### 7.2 G2 — Sign Normalization

| line_item | กติกา |
|---|---|
| `capex`, `dividends_paid`, `buybacks`, `interest_expense`, `interest_paid`, `intangible_capex` | `value_local = abs(raw)`; ถ้า raw < 0 → `notes='abs_applied'` |
| `net_income`, `operating_income`, `pretax_income`, `eps_*`, `ocf`, `fcf`, `net_change_in_cash` | คงเครื่องหมายตามจริง ห้าม abs |
| BS ทั้งหมด | คงค่าตามจริง (ไม่ควรติดลบ; ถ้าติดลบให้ flag `SIGN_ANOMALY`) |

Cross-checks หลังแปลง: ค่าทั้ง 4 ตัวต้อง ≥ 0, ถ้าติดลบให้ `SIGN_ANOMALY` และไม่เขียนทับ raw

### 7.3 G3 — ADR Currency & Ratio

**หลักการ:** แยก 2 เรื่องที่ไม่เหมือนกัน — (ก) แปลงสกุลเงิน และ (ข) แปลงหน่วยต่อหุ้นเป็นต่อ ADR

| ประเภทค่า | fx ที่ใช้ | adr_ratio | สูตร `value_usd` |
|---|---|---|---|
| `currency_amount` (IS/CF) | period-average | **ไม่คูณ** | `value_local × fx_to_usd` |
| `currency_amount` (BS) | period-end | **ไม่คูณ** | `value_local × fx_to_usd` |
| `per_share` (จาก IS) | period-average | คูณ | `value_local × fx_to_usd × adr_ratio` |
| `per_share` (จาก BS เช่น BVPS ที่คำนวณภายหลัง) | period-end | คูณ | `value_local × fx_to_usd × adr_ratio` |
| `shares` | ไม่แปลง | ไม่คูณ | `value_local` (ordinary shares) |
| ราคาตลาด | spot | ไม่คูณ | ราคา ADR เป็น USD อยู่แล้ว |

**กฎบังคับ:**
1. `reporting_currency == 'USD'` → `fx_to_usd := 1.0` (บังคับ ไม่สนใจ source), flag `FX_FORCED_USD`
2. FX หาย → `fx_to_usd = NULL` ไม่ได้ (column NOT NULL) → **ไม่ insert แถวนั้น** + `FX_MISSING`; ห้ามใช้ 1.0 แทน
3. ยอดรวม (revenue, assets, OCF ฯลฯ) **ห้ามคูณ adr_ratio** — จะทำให้ยอดผิดทั้งกระดาน (ดู I-1)
4. บันทึก `fx_to_usd` ที่ใช้จริงทุกแถวเพื่อ reproducibility

### 7.4 G4 — ADR 6-K HTML

- 6-K ของ ADR มักเป็น HTML ไม่มี XBRL → ใช้ตัวอ่าน HTML table จาก SEC EDGAR เฉพาะเอกสารที่เป็นงบการเงิน และตรวจสมการก่อนบันทึก
- อนุญาต `ocf` และ `fcf` เป็น **NULL** เฉพาะ `form_type='6-K'` + `quality_flag='6K_HTML_UNAUDITED'`
- ห้ามเดิม 0, ห้ามประมาณจาก net income
- Metric ที่ต้องใช้ OCF (`fcf_yield`, `dcf_value`) → `status='NA'`, `na_reason='OCF_UNAVAILABLE_6K'`
- 6-K ถือเป็น unaudited เสมอ: DCF จาก 6-K ต้องแสดง `DEGRADED` ไม่ใช่ `OK`

### 7.5 G5 — Non-Calendar Fiscal Year

**ลำดับการกำหนดงวด:**
1. ถ้ามี `dei:DocumentFiscalYearFocus` / `dei:DocumentFiscalPeriodFocus` → ใช้ค่านั้น (source of truth)
2. ถ้าไม่มี → คำนวณจาก `fiscal_year_end` (MM-DD) ของบริษัท:

```
fy_end(y) = date(y, MM, DD)
fiscal_year = period_end.year      ถ้า period_end ≤ fy_end(period_end.year)
              period_end.year + 1  มิฉะนั้น
```

3. `fiscal_period` มาจากลำดับงวดภายใน FY: `Q1..Q4`, `H1..H2`, `9M`, `FY`
4. รองรับ 52/53-week year (364/371 วัน) ด้วย tolerance ±10 วัน
5. ถ้า FYE เปลี่ยนกลางประวัติ → เก็บ `fiscal_year_end_source='computed'` และยึด dei ของ filing นั้นเป็นหลัก

**ห้าม**ใช้ปฏิทิน (Jan–Dec) หรือ `filed_date` เป็นตัวกำหนดงวด

### 7.6 G6 — Capital Models & Fallback

| capital_model | gross_profit | operating_income | หมายเหตุ |
|---|---|---|---|
| `asset_light` | tag ตรง หรือ `revenue − cogs` | tag ตรง หรือ `pretax + interest_expense` | DCF/Graham เปิด; เน้น ROIC/margin/SBC/D/E |
| `asset_heavy` | tag ตรง หรือ `revenue − cogs` | tag ตรง หรือ `pretax + interest_expense` | DCF/Graham เปิด; เน้น ROIC/margin/CapEx/CCC/D/E |
| `bank` | **ห้าม**คำนวณ (NULL) | **ห้าม** fallback (NULL) | NII/NIM/ROA/ROE/P/B; DCF/EV/ROIC/D/E/CCC = NULL |
| `insurance` | **ห้าม**คำนวณ (NULL) | NULL | ROE/ROA/underwriting/BVPS; DCF/EV/ROIC/D/E/CCC = NULL |
| `utility` | tag ตรง (ถ้ามี) | tag ตรง (ถ้ามี) | OCF Yield/Interest Coverage; DCF/FCF Yield = NULL |
| `reit` | reserved (NULL derived) | reserved | FFO/AFFO/P/FFO/P/AFFO; DCF/Graham/P/E/ROIC/CCC = NULL |
| `unclassified` | NULL | NULL | ระงับ Quality/Valuation/DCF/Graham |

- Fallback ทุกครั้งติด flag `FALLBACK_DERIVED` + เก็บ `notes` ว่ามาจากสูตรไหน
- Fallback ใช้ได้เฉพาะเมื่อ **ไม่มี tag** — ถ้ามี tag แต่ค่าเป็น 0 ให้เก็บ 0 ตามจริง (ห้ามถือว่า missing)

---

## 8. Metrics & Valuation (คำนวณสดใน Streamlit)

### 8.1 TTM construction

```
ถ้ามี standalone ครบ 4 ไตรมาสล่าสุดที่ต่อเนื่องกัน (period_start ถัดไป = period_end ก่อนหน้า + 1 วัน ±5):
    TTM = Σ 4 ไตรมาส
มิฉะนั้นถ้ามี FY ล่าสุด:
    TTM = FY; flag 'FY_PROXY_TTM'
มิฉะนั้น: NA
```

ใช้กับ `revenue, gross_profit, operating_income, net_income, eps_diluted, ocf, capex, fcf, interest_expense`
BS ใช้ยอด ณ `period_end_date` ล่าสุด (ไม่ใช่ TTM)

### 8.2 สูตร

| metric | สูตร | inputs | ใช้ได้กับ |
|---|---|---|---|
| `pe_ttm` | `price_usd / eps_ttm_usd` | price, eps_ttm (per ADR) | standard, bank, insurance |
| `forward_pe` | `price_usd / forward_eps_usd` | price, forward EPS | ทุก model (ถ้ามี consensus) |
| `trailing_peg` | `pe_ttm / (eps_cagr_3y × 100)` | pe, EPS ย้อนหลัง 3 ปี | standard, bank, insurance (cagr > 0) |
| `forward_peg` | `pe_ttm / (analyst growth estimate × 100)` | pe, `earningsGrowth` (I-6) | ทุก model ที่มี estimate; ไม่มี → NA |
| `pb` | `price_usd / bvps_adr_usd` | price, equity, shares | ทุก model |
| `roe` | `net_income_ttm_usd / avg(total_equity_usd)` | net income, equity (ต้น+ปลายงวด) | ทุก model |
| `fcf_yield` | `fcf_ttm_usd / market_cap_usd` | fcf, market cap | standard |
| `ev_ebitda` | `(market_cap_usd + total_debt_usd − cash_usd) / ebitda_ttm_usd` | market cap, debt, cash, EBITDA | standard |
| `dcf_value` | two-stage FCFF (ดู 8.3) | ocf, capex, growth, beta, rf | standard เท่านั้น |
| `graham_value` | `EPS × (8.5 + 2g) × 4.4 / Y` (revised 1974) | eps_ttm_adr, g% (analyst growth หรือ eps_cagr), AAA yield | standard, bank, insurance (EPS > 0, Y > 0) |
| `margin_of_safety` | `1 − price_usd / dcf_value_adr` | price, dcf | standard (ถ้า dcf > 0) |

**ADR per-share conversion (ใช้ทุกสูตร):**
`eps_ttm_adr = eps_ttm_local × fx_to_usd × adr_ratio`
`bvps_adr = (total_equity_local × fx_to_usd / shares_outstanding) × adr_ratio`
`market_cap_usd = close_price_usd × (shares_outstanding / adr_ratio)` (สำหรับ ADR)
`eps_ttm_usd = eps_ttm_adr` (ไม่คูณซ้ำ)

### 8.3 DCF (FCFF, two-stage)

```
FCF_base      = max(ocf_ttm − capex_ttm, ใช้ค่าจริง)        # ถ้า ≤ 0 → NA('FCF_NEGATIVE')
g1            = clamp(growth_estimate, 0.00, 0.25)          # ไม่มี estimate → ใช้ 0.03 + flag
rf            = macro_rates['DGS10'] ล่าสุด                 # ไม่มี → NA('RF_MISSING')
beta          = yfinance beta หรือ 1.0 + flag 'BETA_DEFAULT'
WACC          = rf + beta × ERP                              # ERP default 0.05
g_terminal    = 0.025
horizon       = 5 ปี
EV            = Σ FCF_base×(1+g1)^t/(1+WACC)^t + TV/(1+WACC)^5
TV            = FCF_5 × (1+g_terminal) / (WACC − g_terminal) # ถ้า WACC ≤ g_terminal → NA
equity_value  = EV − (total_debt_usd − cash_usd)
dcf_value_adr = (equity_value / shares_outstanding) × adr_ratio   # US: ratio = 1
```

พารามิเตอร์ทั้งหมดต้องเก็บใน `inputs_json` (rf, beta, ERP, g1, g2, WACC, source/as-of) เพื่อ reproduce

### 8.4 Capital-model validity matrix

| metric | standard | bank | insurance | reit (reserved) |
|---|---|---|---|---|
| pe_ttm | ✅ | ✅ | ✅ | ✅ |
| forward_pe | ✅ | ✅ | ✅ | ✅ |
| peg (trailing/forward) | ✅ | ✅ | ✅ | ⚪ |
| pb | ✅ | ✅ | ✅ | ✅ |
| roe | ✅ | ✅ | ✅ | ✅ |
| fcf_yield | ✅ | ❌ | ❌ | ❌ |
| ev_ebitda | ✅ | ❌ | ❌ | ❌ |
| dcf_value | ✅ | ❌ | ❌ | ❌ |
| graham_number | ✅ | ✅ | ✅ | ⚪ |
| margin_of_safety | ✅ | ❌ | ❌ | ❌ |

✅ = คำนวณ · ❌ = `status='NA'` + `na_reason='MODEL_NOT_MEANINGFUL'` · ⚪ = reserved v1

---

## 9. Acquisition Rules

### 9.1 SEC / edgartools
- Entry point: `edgartools` เท่านั้น (`Company(...).get_financials()` / `get_filings(form=...)`)
- `SEC_USER_AGENT` ต้องตั้งใน `.env` (รูปแบบ `ชื่อ แอป อีเมล`) — SEC บังคับ; default ใน `src/ingestor.py` คือ `"StockAnalysisPlatform research@stockanalysis.local"` (override ได้ด้วย env)
- Rate limit & resiliency: timeout 90 วินาที (SEC/FX/Market/Macro), sleep 0.15s ระหว่างเอกสาร SEC (≤ 10 req/s), retry ด้วย exponential backoff สูงสุด 3 ครั้งเมื่อเจอ timeout หรือ HTTP 429
- ฟอร์มที่รับ: US → `10-K`,`10-Q`; ADR → `20-F`,`6-K` (รองรับ `40-F` แบบ optional)
- โควต้าประวัติ 10 ปี: annual (`10-K`/`20-F`) **10 ฉบับล่าสุด** + quarterly `10-Q` **12 ฉบับล่าสุด**; `6-K` สแกนสูงสุด **48 ฉบับ** เพราะมี monthly report ปน (คัดเฉพาะเอกสารงบการเงิน)
- Raw SEC filings (HTML/JSON) are streamed on-demand through edgartools and are NOT saved to `data/raw/`; only parsed canonical rows and filing metadata are persisted to SQLite (raw_path remains NULL)

### 9.2 yfinance
- ราคา: `history(period='5d')` → ใช้ close ล่าสุด (ยังไม่ adjust corporate actions; v1 ยอมรับ + `quality_notes`)
- `forward_eps_usd` = `info['forwardEps']` (ถือเป็น USD ต่อ 1 ADR/share)
- `growth_estimate` = `info['earningsGrowth']` (ทศนิยม) — ถ้าไม่มี → NULL (PEG = NA); ดู I-6
- `beta` = `info['beta']` — ถ้าไม่มี → 1.0 + `BETA_DEFAULT`
- FX: ลอง `{CUR}USD=X` ก่อน; ถ้าไม่มีใช้ `{CUR}=X` แล้วกลับเศษ (invert) + flag `FX_SOURCE_INVERTED`; ตรวจ sanity 0.0001–10000
- FX history: ดึงย้อนหลังอย่างน้อย **12 ปี** (หรือ earliest period − 30 วัน) เพื่อแปลงงบ ADR 10 ปีได้ครบ

### 9.3 FRED
- `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES>` (ไม่ต้องใช้ key)
- ค่า `"."` = missing → ข้าม (ไม่ insert)
- Series ที่ใช้: `DGS10` (risk-free), `DGS2`, `DGS30`, `FEDFUNDS`, `T10Y2Y`, `VIXCLS`
- TTL 7 วันตาม §5.6; ถ้า fetch ล้มเหลว → คงค่าเดิม + `STALE_MACRO`

### 9.4 ลำดับการเรียกใช้ต่อ 1 ครั้งที่เปิด ticker

```
companies lookup → (New? ingest SEC : skip) → macro TTL check → market fetch → canonical (ถ้ามีข้อมูลใหม่) → metrics → UI
```

### 9.5 Implementation notes (Step 4)

- edgartools 6.6: ใช้ `filing.xbrl().facts.to_dataframe()` แล้วเลือกเฉพาะ `is_dimensioned = false`, `numeric_value` ไม่ว่าง, และ `statement_type` เป็น primary statement; ถ้า filing จัด fact ไว้ใต้ `ComprehensiveIncome`/`Disclosures` (พบใน TSM 20-F FY2024) ให้ใช้เป็น fallback แต่ต้องแพ้ primary statement เสมอ
- 20-F ของ TSM มีทั้ง TWD และ USD (convenience translation) → กรองด้วย `reporting_currency` (จาก yfinance `financialCurrency`) ก่อนสร้าง RawFact
- `RevenuesNetOfInterestExpense` ใช้เป็น revenue ของธนาคาร (JPM) — priority รองจาก `Revenues`
- 6-K ที่ไม่มี XBRL: อ่านตาราง IS/BS จาก HTML (SEC เท่านั้น) + validate `Gross Profit ≈ Revenue − COGS` หรือ `Pretax − Tax ≈ Net Income`; ผ่านแล้วบันทึกพร้อม flag `6K_HTML_UNAUDITED`; เอกสารปันผล/ยอดขายรายเดือนถูกข้าม; OCF/FCF คงเป็น NULL
- FX: yfinance `${CUR}=X` ตรวจทิศทางจาก median (> 5 = กลับเศษ), ดึง history ≥ 12 ปี (หรือ earliest period − 30 วัน), ใช้ period-average สำหรับ IS/CF และ period-end สำหรับ BS (I-5)
- metrics เก็บในหน่วย USD: ยอดรวม × fx, per-share × fx × adr_ratio (I-1); CAGR คำนวณจากสกุลท้องถิ่นเพื่อลด FX noise
- Gatekeeper: `companies.sec_sync_status='complete'` + `force_refresh=False` → 0 EDGAR calls; macro TTL 7 วัน → 0 API calls

---

## 10. Quality Flag Registry

| flag | ความหมาย | ระดับ | ผลต่อ metric |
|---|---|---|---|
| `OK` | ผ่านทุก guard | info | — |
| `FALLBACK_DERIVED` | ค่ามาจากสูตร fallback (G6) | warn | แสดงได้ + หมายเหตุ |
| `YTD_DIFF_APPLIED` | คำนวณ standalone จาก YTD (G1) | info | — |
| `Q4_DERIVED` | Q4 มาจาก FY − 9M (G1) | info | — |
| `YTD_BASE_MISSING` | หาฐาน YTD ก่อนหน้าไม่ได้ | warn | ค่า NULL → metric ที่ใช้ค่านี้ = NA |
| `6K_HTML_UNAUDITED` | งบจาก 6-K HTML (G4) | warn | FCF/DCF = NA หรือ DEGRADED |
| `EPS_DILUTED_MISSING` | ไม่มี diluted EPS ใช้ basic แทน | warn | P/E ใช้ basic + หมายเหตุ |
| `FX_FORCED_USD` | reporting_currency = USD → fx = 1.0 | info | — |
| `FX_MISSING` | หา FX ไม่ได้ | blocker | ไม่ insert แถวนั้น |
| `FX_SOURCE_INVERTED` | FX มาจากการกลับเศษ | warn | — |
| `SIGN_ANOMALY` | ค่าติดลบผิดปกติหลัง normalize | warn | แสดงได้ + เตือน |
| `CURRENCY_MISMATCH` | currency ของงวดไม่ตรง registry | blocker | หยุด ingest filing นั้น |
| `FY_PROXY_TTM` | TTM ใช้ FY แทน (ไม่มี 4 ไตรมาสต่อเนื่อง) | warn | แสดง TTM เป็น FY |
| `PARSE_ANOMALY` | duration/โครงสร้างผิดรูป | blocker | ไม่ insert |
| `PARSE_PARTIAL` | parse ได้บางส่วน | warn | field ที่ขาด = NULL |
| `ADR_ASSUMED_1_1` | adr_ratio ยังไม่ยืนยัน (default 1:1) | warn | แสดงเตือนใน UI |
| `BETA_DEFAULT` | ใช้ beta = 1.0 | info | DCF = DEGRADED |
| `STALE_PRICE` | ราคาไม่ใช่ของวันนี้ | warn | แสดง as-of |
| `STALE_MACRO` | macro เก่ากว่า 7 วัน | warn | DCF = DEGRADED |
| `SANITY_PE` | P/E นอกช่วง 0–200 | warn | แสดง + เตือน (ไม่ตัดทิ้ง) |

---

## 11. Test Strategy & Gates (Step 2+)

**เครื่องมือ:** `pytest`, SQLite ไฟล์ชั่วคราว (`tmp_path`), **ห้ามต่อ network ในเทสต์** — ใช้ fixture ที่บันทึกไว้

| Gate | Module | เกณฑ์ผ่าน |
|---|---|---|
| M1 | `db` | สร้าง schema ได้, ตารางครบ 11, FK/CHECK ทำงาน, upsert ซ้ำไม่เพิ่มแถว, `PRAGMA integrity_check` = ok |
| M2 | `canonical` | เทสต์ G1–G6 ครบทุกกรณี (แต่ละ guard ≥ 1 เคสปกติ + 1 เคส edge), ค่าที่คำนวณตรงกับตาราง expected ที่คำนวณมือ |
| M3 | `ingest/sec` | mapping filing → fact ถูกต้องจาก fixture; New vs Already ทำงาน; idempotent; amendment ชนะเวอร์ชันเก่า |
| M4 | `ingest/market` + `macro` | parse ราคา/FX/forward EPS/growth; TTL 7 วันทำงาน; fetch fail → ใช้ค่าเดิม + flag |
| M5 | `metrics` | golden cases (คำนวณมือ) สำหรับ P/E, PEG, DCF, Graham, MOS ทั้ง standard/bank |
| M6 | `ui` | **เริ่มได้หลัง M1–M5 ผ่านทั้งหมด** — UI ห้ามมี SQL ที่ไม่ผ่าน repository layer |

Fixture ขั้นต่ำ: 1) บริษัท US calendar FY (เช่น AAPL) 2) บริษัท non-calendar FY (เช่น MSFT FYE 30 มิ.ย.) 3) ADR 20-F + 6-K HTML (เช่น TSM) 4) bank (เช่น JPM) — อย่างละ 1 filing ต่อชนิด

---

## 12. Decisions & Approval Status (I-1…I-9)

| ID | ประเด็น | ข้อเสนอ (ที่อนุมัติ) | สถานะ |
|---|---|---|---|
| **I-1** ✅ | G3: คูณ `adr_ratio` กับยอดรวมด้วยหรือไม่ | คูณเฉพาะ per-share (EPS, BVPS); ยอดรวม (revenue/assets/OCF) ใช้ fx เท่านั้น | **APPROVED 2026-12-13** |
| **I-2** ✅ | "Already → ข้าม SEC": แล้วงบ quarter ใหม่จะเข้าเมื่อไร | ค่าเริ่มต้นข้ามตามกฎ + ปุ่ม `Refresh SEC` (manual) + auto-check รายสัปดาห์ (default ปิด) | **APPROVED 2026-12-13** |
| **I-3** ✅ | รองรับ period_type `H`/`9M` ของ ADR ที่รายงานครึ่งปี/9 เดือน หรือไม่ | รองรับ (G1 chain: H1 → H2) | **APPROVED 2026-12-13** |
| **I-4** ✅ | TTM ของบริษัทที่รายงานปีเดียว (20-F) | ใช้ FY + flag `FY_PROXY_TTM` | **APPROVED 2026-12-13** |
| **I-5** ✅ | FX ของ IS/CF ใช้ period-average, BS ใช้ period-end | ใช้ตามหลักบัญชี (average/end) | **APPROVED 2026-12-13** |
| **I-6** ✅ | `growth_estimate` ใช้ฟิลด์ไหนของ yfinance | **แยก 2 สูตร**: Trailing PEG = P/E ÷ (`eps_cagr_3y` × 100); Forward PEG = P/E ÷ (analyst growth estimate / `earningsGrowth` × 100) — ถ้าไม่มี estimate → `NA` | **APPROVED 2026-12-13** (หมายเหตุ: แยก Trailing/Forward PEG) |
| **I-7** ✅ | การ detect `capital_model` จาก SIC | SIC range + manual override; FINANCIAL (bank/insurance) ข้าม ROIC/FCF/EV-EBITDA/DCF | **APPROVED 2026-12-13** |
| **I-8** ✅ | ชื่อ flag `6K_HTML_UNAUDITED` | คงชื่อตามกฎเดิม | **APPROVED 2026-12-13** |
| **I-9** ✅ CLOSED | `companies.ticker` เป็น `TEXT PRIMARY KEY` ใน SQLite จึงรับ `NULL` ได้ (legacy quirk ของ rowid table; พิสูจน์ตอน Step 2) | **Owner อนุมัติ 2026-12-13** — เติม `NOT NULL` ที่ `companies.ticker` ใน spec + `SCHEMA_SQL` และ recreate `data/stock_analysis.db` (ไฟล์ว่าง) แล้ว | ปิดแล้ว — ดู changelog v0.2.1 |
| **I-10** ✅ APPROVED 2026-12-13 | `macro_rates.value` เป็น `NOT NULL` แต่ Step 4 สั่งให้ FEAR_GREED ใส่ NULL เมื่อดึงไม่ได้ (CNN ตอบ 418) | **Owner อนุมัติ (A): คง schema NOT NULL** — ดึงไม่ได้ = ไม่ insert แถว (ไม่ migrate DB, ไม่เขียน 0 ปลอม) | ปิดแล้ว |

**สถานะ:** I-1…I-8 = **APPROVED 2026-12-13**; I-9 = CLOSED; I-10 = **APPROVED 2026-12-13** (คง NOT NULL) — Step 4/5 implement แล้ว

---

## 13. Change Log

| Version | Date | Change |
|---|---|---|
| 0.1.0 | 2026-12-13 | Step 1: สร้าง AGENT_ENTRYPOINT + spec 6 ตาราง + canonical dictionary + flaw guards + open decisions |
| 0.2.0 | 2026-12-13 | Step 2: database layer (`src/database.py`, `tests/test_db.py`, DB `data/stock_analysis.db`) — schema 6 ตาราง MATCH spec, constraints บังคับใช้; เพิ่ม open item I-9 (`companies.ticker` รับ NULL ใน SQLite) |
| 0.2.1 | 2026-12-13 | I-9 ปิด (Owner อนุมัติ): `companies.ticker` → `TEXT NOT NULL PRIMARY KEY`; recreate `data/stock_analysis.db`; `tests/test_db.py` เพิ่ม negative case `companies.ticker NOT NULL` — PASS 6/6 |
| 0.3.0 | 2026-12-13 | Owner อนุมัติ I-1…I-8 (A ทุกข้อ; I-6 แยก trailing/forward PEG) + Step 3 canonical layer (`src/canonical.py`, `tests/test_canonical.py`) — G1–G6 + I-1/I-3/I-4/I-5/I-7/I-8, 55/55 checks PASS |
| 0.4.0 | 2026-12-13 | Step 4: ingestion layer (`src/ingestor.py`, `tests/test_ingestor_parity.py`) — 3 pipelines แยก transaction, AVGO/TSM/GFS/JPM persisted, gatekeeper + macro TTL PASS 38/38; เพิ่ม §9.5 และ open item I-10 (`macro_rates.value` NOT NULL vs FEAR_GREED NULL) |
| 0.5.0 | 2026-12-13 | Step 5: valuation & ranking engine (`src/calc_engine.py`, `tests/test_calc_engine.py`) — P/E, PEG (trailing/forward), DCF per-ADR, Graham revised, MOS, ranking; 39/39 PASS. I-10 APPROVED (คง NOT NULL). SEC UA default `StockAnalysisPlatform research@stockanalysis.local` |
| 0.6.0 | 2026-12-13 | Step 6: Streamlit UI (`src/app.py`, `tests/test_app_ui.py`) — Market Overview + Stock Analysis, `@st.cache_data` reads, ingestion controls, 3 statement tabs, interactive valuation sliders; 45/45 checks incl. AppTest render |
| 0.7.0 | 2026-12-13 | 10-year backfill: SEC quota 10 annual + 12 quarterly, FX history ≥ 12 ปี, timeout 90s + retry 3 (timeout/429) + sleep 0.15s ระหว่างเอกสาร; UI เพิ่มมุมมอง Annual/Quarterly + `st.status` ระหว่าง ingest |
| 0.8.0 | 2026-12-13 | v0.8.0: งบแนวตั้ง Annual + Quarterly พร้อมตัวกรอง 1/5/10 ปี/ทั้งหมด; หัวคอลัมน์ระบุวันที่ + เอกสาร (6-K*); แก้หน่วย Diluted EPS + format 2 ตำแหน่ง; ข้อความอ้างอิงใต้ Valuation; 6-K HTML reader (SEC tables + equation validation) สำหรับ TSM/GFS |
| 0.9.0 | 2026-12-13 | v0.9.0: Sidebar 3 หน้า + Stock Ranking เต็มหน้า (filter Capital Model/Security Type); โลโก้บริษัท data/logos; Stock Analysis 3 tabs + งบ 3 ชุดแนวตั้ง + ตัวกรอง annual/quarterly/chart type; ย้ายหมายเหตุ 6-K* ไปใต้ quarterly; 6-K reader เลือกเฉพาะคอลัมน์ 3 เดือน (ไม่มียอดสะสม FY) |
| 0.10.0 | 2026-12-13 | v0.10.0: ข้อความ 6-K อิงรอบสอบบัญชีล่าสุด + ยุบกล่องเตือน; FY_PROXY เป็นคำอธิบายไทย; range controls ในหัวข้อ annual/quarterly ซิงก์ 3 งบ; กราฟคู่ 2 คอลัมน์ (IS/BS/CF) + FCF margin/conversion; `check_sec_updates` metadata scanner; logo icon/Parqet/FMP fallback |
| 0.11.0 | 2026-12-13 | v0.11.0: กราฟราคา 4 ชั้น (Candlestick/Volume/MACD/RSI) จาก yfinance cache TTL 900 วิ; TF 1H/1D/1W/1M + EMA 20/50/200; rangebreaks วันหยุด; แยกจาก DB/valuation engine โดยสิ้นเชิง |
| 0.11.1 | 2026-12-13 | v0.11.1: แหล่งข้อมูลราคา = yahoofinance; เพิ่ม TF ALL (1d, max); EMA default 20/50/200; กราฟงบการเงิน default กราฟแท่ง |
| 0.11.2 | 2026-12-13 | v0.11.2: กราฟงบการเงินเต็มความกว้างเรียงแนวตั้ง (USD Millions / % Ratio) แทน columns(2) |
| 0.12.0 | 2026-12-13 | v0.12.0: Macro backfill 1 ปี (yfinance/FRED/CNN F&G history) + UPSERT `macro_rates`; ปุ่ม Refresh Macro ใน Market Overview |
| 0.13.0 | 2026-12-13 | v0.13.0: เพิ่ม VIX (^VIX/VIXCLS) เป็นตัวชี้วัดที่ 7; การ์ด 4+3 พร้อม delta วันก่อนหน้า; Macro history Plotly 2 คอลัมน์ (bar/line, 1M–1Y, hover dark, auto y-range) |
| 0.14.0 | 2026-12-13 | v0.14.0: BTC (USD) + `macro_ohlc` ตาราง OHLC 1 ปี (6 real + AAA/F&G synthetic); การ์ด 8 ตัว 2×4; Macro history เป็น Candlestick + EMA 20/50/200 2 คอลัมน์ 300px |
| 0.15.0 | 2026-12-13 | v0.15.0: Fear & Greed / VIX gauge meters (5 zones + needle + rating); Macro history เหลือ 6 สินทรัพย์หลัก (VIX/F&G ใช้ macro_rates สำหรับ gauge) |
| 0.16.0 | 2026-12-13 | v0.16.0: Yahoo snapshot (sector/industry, price, 52W range, market cap/beta, analyst target) + latest/next earnings dates; isolated TTL 900 cache |
| 0.17.0 | 2026-12-13 | v0.17.0: Stock Analysis starts on "เลือกหุ้น"; no data/Yahoo fetch until selection; Refresh SEC disabled until selection; new ticker auto-selects after ingest |
| 0.17.1 | 2026-12-13 | v0.17.1: top ticker controls use `st.columns(..., vertical_alignment="bottom")` |
| 0.17.2 | 2026-12-13 | v0.17.2: Stock Analysis order = company → Yahoo snapshot → tabs → price chart |
| 0.17.3 | 2026-12-13 | v0.17.3: price chart back under Yahoo snapshot, before tabs; single occurrence only |
| 0.18.0 | 2026-12-13 | v0.18.0: sec_filings form_type accepts 40-F/A and 6-K/A; init_db rebuild migration preserves rows/indexes; ingestor skips unsupported forms |
| 0.18.1 | 2026-12-13 | v0.18.1: company header flex logo+name gap 12px; badge row compact columns [1.1,1.4,1.0,1.3,4.0] gap small |
| 0.19.0 | 2026-12-14 | v0.19.0: locked statement chart series order; IS margin+EPS charts; BS reporting-currency cash/debt + D/E%; CF dividends+buybacks vs FCF; quarterly only 10-Q/6-K with Unaudited label |
| 0.20.0 | 2026-12-14 | v0.20.0: SEC payout ratios (NI/FCF/total) in calc_engine; CF payout block with SEC/Yahoo source badges, annual ratio table, XD/forward/5Y yield cards |
| 0.21.0 | 2026-12-14 | v0.21.0: EV/EBITDA, P/B, P/S, P/FCF, FCF yield and ROIC/ROE/D/E/dividend quality cards; bank model rules; DCF sensitivity matrix with green above-price highlight |
| 0.22.0 | 2026-12-14 | v0.22.0: Valuation Engine zones DCF → Multiples/Quality → Graham; MOS/multiples verdicts and 0–100 score; Graham default historical growth cap 20% (input max 25%) |
| 0.23.0 | 2026-12-14 | v0.23.0: separate Quality and Valuation scores/verdicts (standard/bank); Graham variables and formula caption; 3-zone badges |
| 0.24.0 | 2026-12-14 | v0.24.0: split-adjusted diluted shares/EPS; split trend chart; Rolling 4Q TTM label; ROIIC 3Y/5Y; annual 3Y/5Y CAGR columns |
| 0.25.0 | 2026-12-14 | v0.25.0: SBC tags/Real FCF + use_real_fcf DCF toggle; CCC (DSO/DIO/DPO) cards; SBC/Real FCF rows in annual CF table; re-ingested 9 active tickers |
| 0.25.1 | 2026-12-14 | v0.25.1: IFRS SBC/AP tags; Q4 shares/EPS repair; actual period-end split detection; TTM FY-proxy labels + FCF fallback; Real FCF synced to Zone 2 |
| 0.26.0 | 2026-12-14 | v0.26.0: `ticker_assumptions` (CRUD, user_version 4); Buy Zone evaluation/banner + Target Buy/Min DCF MoS save/reset; Stock Ranking comparison with saved assumptions and model/sort filters |
| 0.27.0 | 2026-12-14 | v0.27.0: 7 capital models (asset-light/heavy, bank, insurance, utility, REIT, unclassified); industry XBRL tags; NII/NIM/ROA, OCF Yield, FFO/AFFO and model-specific scoring/UI |
| 0.28.0 | 2026-12-14 | v0.28.0: SEC dimension segments (revenue_segments), product showcase + operational KPIs, Revenue & Margin deep-dive tab |
| 0.28.1 | 2026-12-14 | v0.28.1: AUTO_SEC product cards/RPO KPIs from SEC filing text & CompanyFacts; MANUAL edits preserved (schema 7) |
| 0.28.2 | 2026-12-14 | v0.28.2: Revenue Mix donut/table; latest-FY positive-segment pie shares; AUTO_SEC descriptions cleared |
| 0.28.4 | 2026-12-14 | v0.28.4: separate Product/Service and Business Segment charts; geographic ISO-3 choropleth; sequential sections 1–6 |
| 0.28.6 | 2026-12-14 | v0.28.6: descending revenue ordering for charts/tables; 5-year KPI pivot sorting and formatting |
| 0.28.7 | 2026-12-14 | v0.28.7: IFRS dividend/buyback tags; SEC-only financial display (Yahoo dividend/forward blocks removed) |
| 0.28.8 | 2026-12-14 | v0.28.8: bank income composition breakdown; TIMING dimension; empty-row filtering |
| 0.28.9 | 2026-12-14 | v0.28.9: Overview ratio cards; Buy Zone/DCF/Graham order; formula tooltips & SEC source table |
| 0.28.10 | 2026-12-14 | v0.28.10: Overview ratios placed before price chart |
| 0.28.11 | 2026-12-14 | v0.28.11: Overview/financial/revenue/valuation tab layout; tabs above company header |
| 0.29.0 | 2026-12-14 | v0.29.0: six Stock Analysis tabs; SEC/news feeds with Thai headlines; SEC narrative AI context; Local/DeepSeek analysis history |
| 0.29.1 | 2026-12-14 | v0.29.1: format_capital_model labels in UI without changing raw keys |
| 0.29.2 | 2026-12-14 | v0.29.2: ChatGPT-style news cards, images, Thai translation |
| 0.29.3 | 2026-12-14 | v0.29.3: text-only 8-K cards; high-res/filtered external images |
| 0.30.0 | 2026-12-14 | v0.30.0: universal valuation guardrails + capital-model primary intrinsic models |
| 0.30.1 | 2026-12-14 | v0.30.1: standard DCF/Graham scenario scales + custom settings expanders |
| 0.31.0 | 2026-12-14 | v0.31.0: investor-friendly price zones; simplified valuation page |
| 0.32.0 | 2026-12-14 | v0.32.0: independent DCF/sector Fair Value models + TTM/3Y modes + audit |
| 0.32.1 | 2026-12-14 | v0.32.1: Graham market-difference wording + summary/hide index |
| 0.32.2 | 2026-12-14 | v0.32.2: relative DCF growth scenarios + historical median multiples |
| 0.32.3 | 2026-12-14 | v0.32.3: yfinance/price_history median multiples + sector benchmark label |
| 0.33.0 | 2026-12-14 | Frozen Spec v1.0 ingestion/canonical: interest_paid, intangible_capex, lease liabilities, IFRS interest-income tags, accounting_standard + filed_date (schema v10) |

| 1.1.0 | 2026-12-14 | v1.1 / v0.33.0: synced spec with schema v12 (13 tables: dividend_history, macro_ohlc, ticker_assumptions, revenue_segments, product_showcase, segment_kpis, ai_analyses + technical indicator columns); ERD summary updated; raw SEC filings streamed on-demand (no data/raw persistence); BDC / Specialty Finance labeling |

| 1.2.0 | 2026-12-17 | v1.2 / Round 5.0 (schema v13): fundamental_metrics.status CHECK รับ 'SUPERSEDED' (rebuild migration) — mark แถว metric งวดเก่าแทนการเก็บสองงวด active (กัน TTM ซ้อน); C1 FX window เฉลี่ยเฉพาะ [start..end] + FX_PARENT_WINDOW fallback; H3 network นอก BEGIN IMMEDIATE; H2 bank/BDC/reit ไม่ได้ FCFF DCF |