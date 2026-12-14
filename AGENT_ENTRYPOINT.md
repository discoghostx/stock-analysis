# AGENT_ENTRYPOINT — Stock Analysis APP (New Concept)

> **เอกสารนี้คือ "กฎเหล็ก" ของโปรเจกต์** — Agent ทุกตัวที่ทำงานใน repo นี้ต้องอ่านไฟล์นี้ก่อนเขียนโค้ด
> ถ้าโค้ด/เอกสารอื่นขัดกับไฟล์นี้ ให้ยึดไฟล์นี้ก่อน แล้วแจ้ง Owner

| Field | Value |
|---|---|
| Project | Stock Analysis APP — New Concept (แยกจาก repo `I:\Stockanalysis` โดยเด็ดขาด) |
| Status | **v0.33.0 (Schema v12, 13 tables, AI workspace & technical indicators active)** |
| Version | v0.33.0 (Schema v12, 13 tables, AI workspace & technical indicators active) |
| Owner | ผู้ใช้ (เจ้าของโปรเจกต์) |
| Spec หลัก | `specs/01_Technical_Spec.md` |
| อัปเดตล่าสุด | 2026-12-13 |

---

## 1. เป้าหมายระบบ

ระบบวิเคราะห์ปัจจัยพื้นฐานและประเมินมูลค่าหุ้น **US & ADR** แบบ local-first

- Stack ที่กำหนด (ห้ามเปลี่ยนเอง): **Python + SQLite + edgartools + yfinance + Streamlit**
- Data source ของงบการเงิน: **SEC EDGAR** ผ่าน `edgartools` (ห้าม scrape เอง, ห้ามใช้ API อื่นแทน)
- ราคา/FX/คาดการณ์: **yfinance**
- Macro: FRED (CSV endpoint, ไม่ต้องใช้ key)
- ไม่มี cloud, ไม่มี server ภายนอก, ไม่มี multi-user ใน v1 — SQLite ไฟล์เดียวที่ `data/stock_analysis.db`

---

## 2. ลำดับการทำงาน (Pipeline) — ต้องทำตามลำดับนี้เท่านั้น

```
1) Ticker Input
   └─ เช็กตาราง companies  →  New  vs  Already

2) Registry & SEC Ingest
   ├─ New     → ลงทะเบียน Registry (CIK, US/ADR, reporting_currency, adr_ratio, capital_model)
   │            แล้วดึงงบ 3 งบจาก SEC (10-K / 10-Q / 20-F / 6-K)
   └─ Already → ข้ามการดึง SEC (ดูข้อยกเว้นใน §5 I-2 ของ spec)

3) Macro Check
   └─ อัปเดตทุก 7 วัน (TTL ระดับระบบ, ใช้ร่วมกันทุก ticker)

4) Market & FX Fetch
   └─ ทุกครั้งที่เปิดดู ticker: ราคาปิด USD, FX, Forward EPS, Growth Estimate

5) Canonical Layer
   ├─ แปลง/ทำความสะอาดข้อมูลใน Python ก่อน INSERT ลง SQL (ห้าม INSERT ข้อมูลดิบแบบไม่ผ่าน canonical)
   └─ แยก Transaction: งบ SEC (A) ≠ Market/Macro (B)

6) Streamlit UI
   └─ อ่านค่าจาก SQL → คำนวณสด (P/E, PEG, DCF, Graham, Margin of Safety)
```

**ห้ามสลับลำดับ**: UI ห้ามคำนวณจากข้อมูลดิบ SEC โดยตรง และห้ามมี logic canonical ฝังใน UI

---

## 3. กฎป้องกันข้อมูลเพี้ยน (Flaw Guards) — ห้ามข้าม

| # | Guard | ข้อกำหนด |
|---|---|---|
| G1 | **YTD-to-Standalone** | แปลงงบกระแสเงินสดสะสมของ 10-Q (6M, 9M, 12M) เป็นรายไตรมาสเดี่ยว (Q1–Q4) ก่อน INSERT |
| G2 | **Sign Normalization** | ใช้ `abs()` กับ `capex`, `dividends_paid`, `buybacks`, `interest_expense` |
| G3 | **ADR Currency & Ratio** | ถ้า `reporting_currency == 'USD'` บังคับ `fx_to_usd = 1.0`; นอกนั้นคูณ `fx_to_usd * adr_ratio` (ขอบเขตการคูณ: per-share เท่านั้น — ดู spec §7.3 + open item I-1) |
| G4 | **ADR 6-K HTML** | อนุญาต `NULL` สำหรับ `ocf` และ `fcf` ในงบไตรมาสจาก 6-K และติด `quality_flag = '6K_HTML_UNAUDITED'` |
| G5 | **Non-Calendar FY** | อ้างอิงงวดจาก `period_end_date` และ `duration_days` (~90d = Quarter, ~365d = Annual) |
| G6 | **Capital Models & Fallback** | แยกสูตรคำนวณตาม `capital_model`; ใช้ Fallback เมื่อขาด tag (`gross_profit = revenue - cogs`, `operating_income = pretax_income + interest_expense`) |

รายละเอียด algorithm, edge case และ flag ของแต่ละ guard → `specs/01_Technical_Spec.md` §7

---

## 4. กฎการทำงานของ Agent

1. **ทีละโมดูล**: สร้าง + เทสต์ทีละโมดูลให้ผ่านก่อนไปโมดูลถัดไป ห้ามเขียนหลายชั้นพร้อมกัน
2. **ห้ามสร้าง UI** จนกว่า `database`, `canonical`, `ingestor` จะเทสต์ผ่านทั้งหมด (gate ใน spec §11)
3. **ห้ามเดาข้อมูล**: ค่าไหนไม่มี → `NULL` + quality flag ห้ามเติม 0, ห้าม interpolate, ห้าม extrapolate
4. **Idempotent writes**: รันซ้ำต้องได้ผลเท่าเดิม (upsert ด้วย natural key ที่กำหนดใน spec §5)
5. **Transaction boundaries**: งบ SEC หนึ่ง filing = หนึ่ง transaction (atomic); Market/Macro แยก transaction
6. **ห้ามเปลี่ยน schema** เอง — ต้องแก้ spec + ขออนุมัติ Owner ก่อน
7. **ห้ามแตะ repo อื่น**: ห้ามอ่าน/เขียน `I:\Stockanalysis`, `.env`, ฐานข้อมูล production ของrepo เดิม
8. **Network ในเทสต์ = ห้าม** ใช้ fixture ที่บันทึกไว้เท่านั้น
9. **รายงานผลแบบมีหลักฐาน**: จะบอกว่า "ผ่าน" ได้ต่อเมื่อมีผลรันเทสต์จริงแสดงอยู่ (ไม่ใช่คำอธิบาย)
10. **Secrets**: ใช้ `.env` เท่านั้น (`SEC_USER_AGENT` ฯลฯ) ห้าม commit ค่า secret และห้ามพิมพ์ลง chat

---

## 5. โครงสร้างโฟลเดอร์

```
I:\Stock analysis APP New Concept\
├── AGENT_ENTRYPOINT.md          ← ไฟล์นี้ (กฎเหล็ก)
├── run_app.bat                 ← launcher (python -m streamlit run src\app.py --server.port 8501)
├── specs\
│   └── 01_Technical_Spec.md     ← schema v12 (13 tables) + canonical dictionary + flaw guards
├── src\
│   ├── __init__.py
│   ├── database.py              ← Step 2: SCHEMA_SQL + init_db() + get_connection()
│   ├── canonical.py             ← Step 3: G1–G6 normalization (pure)
│   ├── ingestor.py              ← Step 4: SEC / macro / market pipelines (3 transactions)
│   ├── calc_engine.py           ← Step 5: P/E, PEG, DCF, Graham, MOS, ranking
│   └── app.py                   ← Step 6: Streamlit 2 หน้า (Market / Stock)
├── data\
│   └── stock_analysis.db        ← สร้างโดย init_db() (Step 2)
└── tests\
    ├── test_db.py               ← Step 2: schema verification
    ├── test_canonical.py        ← Step 3: canonical rules (55 checks)
    ├── test_ingestor_parity.py  ← Step 4: real data for AVGO/TSM/GFS/JPM
    ├── test_calc_engine.py      ← Step 5: valuation + ranking (39 checks)
    └── test_app_ui.py           ← Step 6: UI data prep + AppTest render (45 checks)
```

แผนผัง `src/` (Step 2 สร้าง `database.py` แล้ว — ที่เหลือสร้างตาม Step ของมัน):

```
src/config.py                 # paths, TTL, SEC_USER_AGENT
src/database.py               # SCHEMA_SQL + init_db() + get_connection() (Step 2 — สร้างแล้ว)
src/ingest/{companies.py,sec_edgar.py,market.py,macro.py}
src/canonical/{periods.py,decumulate.py,signs.py,fx.py,mapping.py,writer.py}
src/metrics/{ttm.py,ratios.py,valuation.py}
src/ui/app.py                 # สร้างเป็นลำดับสุดท้ายเท่านั้น
```

---

## 6. Definition of Done ของ Step 1

- [x] สร้างโฟลเดอร์ `specs/`, `src/`, `data/`, `tests/`
- [x] `AGENT_ENTRYPOINT.md` ที่ root
- [x] `specs/01_Technical_Spec.md` ระบุ 13 ตาราง (schema v12) + รายการตัวเลขดิบทั้ง 3 งบ
- [ ] Owner review + อนุมัติ spec (ก่อนเริ่ม Step 2)
