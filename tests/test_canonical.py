#!/usr/bin/env python
"""Step 3 — Canonical & Normalization Layer verification.

รัน:  python tests/test_canonical.py

ทดสอบเคสจำลองครบทุกกฎ:
  G1 YTD-to-Standalone · G2 abs() sign · G3 ADR TWD vs USD (I-1/I-5)
  G4 6-K NULL (I-8) · G5 non-calendar FY · G6 fallback + FINANCIAL (I-7)
  I-3 H1/H2 · I-4 FY proxy TTM · restatement · rejections

Exit code 0 = ผ่านทั้งหมด, 1 = มีข้อผิดพลาด
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.canonical import (  # noqa: E402
    Company,
    FxRate,
    RawFact,
    canonicalize,
    classify_duration,
    compute_ttm,
    convert_amount_usd,
    geography_member_level,
    is_non_operating_segment_name,
    normalize_geography_member,
    convert_per_share_usd,
    metric_applicability,
    detect_split_events,
    detect_split_events_from_instants,
    split_factor_for_date,
    split_factor_for_year,
    adjust_split_value,
)
from src.ingestor import TAG_PRIORITY  # noqa: E402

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


def D(value: str) -> date:
    return date.fromisoformat(value)


def close(left: float | None, right: float | None, tol: float = 1e-9) -> bool:
    if left is None or right is None:
        return left is right
    return abs(left - right) <= tol * max(1.0, abs(left), abs(right))


def flow(statement: str, line_item: str, start: str, end: str, value: float | None, **kwargs):
    return RawFact(
        statement_type=statement,
        line_item=line_item,
        period_start_date=D(start),
        period_end_date=D(end),
        value=value,
        **kwargs,
    )


def instant(line_item: str, end: str, value: float | None, **kwargs):
    return RawFact(
        statement_type="BS",
        line_item=line_item,
        period_end_date=D(end),
        value=value,
        **kwargs,
    )


def rows(result, line_item: str, ptype: str | None = None, end: str | None = None):
    return [
        fact
        for fact in result.facts
        if fact.line_item == line_item
        and (ptype is None or fact.period_type == ptype)
        and (end is None or fact.period_end_date == D(end))
    ]


def one(result, line_item: str, ptype: str, end: str):
    found = rows(result, line_item, ptype, end)
    return found[0] if len(found) == 1 else None


# --- Companies -------------------------------------------------------------

QUARTERLY = Company("QTEST", "USD", "US", 1.0, "standard", "12-31")
SEMI = Company("SEMIT", "USD", "US", 1.0, "standard", "12-31")
ADR_TWD = Company("TSMT", "TWD", "ADR", 5.0, "standard", "12-31")
ADR_USD = Company("USADR", "USD", "ADR", 1.0, "standard", "12-31")
BANK = Company("BANKT", "USD", "US", 1.0, "bank", "12-31")
NCAL = Company("NCAL", "USD", "US", 1.0, "standard", "09-30")
ANNUAL = Company("ANNUAL", "USD", "ADR", 1.0, "standard", "12-31")


def main() -> int:
    print("=== Step 3 — Canonical & Normalization Layer Verification ===\n")

    # ---------------------------------------------------------------- G1
    print("[G1] YTD-to-Standalone — quarterly filer (10-Q/10-K)")
    raws = [
        flow("IS", "revenue", "2024-01-01", "2024-03-31", 100.0,
             form_type="10-Q", filing_id=1, filed_date=D("2024-05-01")),
        flow("IS", "revenue", "2024-01-01", "2024-06-30", 250.0,
             form_type="10-Q", filing_id=2, filed_date=D("2024-08-01")),
        flow("IS", "revenue", "2024-01-01", "2024-09-30", 420.0,
             form_type="10-Q", filing_id=3, filed_date=D("2024-11-01")),
        flow("IS", "revenue", "2024-01-01", "2024-12-31", 560.0,
             form_type="10-K", filing_id=4, filed_date=D("2025-02-15")),
    ]
    res = canonicalize(QUARTERLY, raws)
    q1 = one(res, "revenue", "Q", "2024-03-31")
    q2 = one(res, "revenue", "Q", "2024-06-30")
    q3 = one(res, "revenue", "Q", "2024-09-30")
    q4 = one(res, "revenue", "Q", "2024-12-31")
    fy = one(res, "revenue", "Y", "2024-12-31")

    check("Q1 = 100 (DIRECT_QUARTER)",
          q1 is not None and close(q1.value_local, 100) and q1.de_cumulation == "DIRECT_QUARTER")
    check("Q2 = 150 (6M − Q1, YTD_DIFF)",
          q2 is not None and close(q2.value_local, 150) and q2.de_cumulation == "YTD_DIFF")
    check("Q2 flag YTD_DIFF_APPLIED",
          q2 is not None and "YTD_DIFF_APPLIED" in q2.quality_flags)
    check("Q3 = 170 (9M − 6M)",
          q3 is not None and close(q3.value_local, 170))
    check("Q4 = 140 (FY − 9M, Q4_DERIVED)",
          q4 is not None and close(q4.value_local, 140) and q4.de_cumulation == "Q4_DERIVED")
    check("Q4 flag Q4_DERIVED",
          q4 is not None and "Q4_DERIVED" in q4.quality_flags)
    check("FY = 560 (FY_DIRECT)",
          fy is not None and close(fy.value_local, 560) and fy.de_cumulation == "FY_DIRECT")
    check("quarterly mode: ไม่มี H/9M rows",
          not rows(res, "revenue", "H") and not rows(res, "revenue", "9M"))
    check("rejected = 0", len(res.rejected) == 0, str(res.rejected))

    # ------------------------------------------------------- G1 direct wins
    print("\n[G1] 3M context ชนะ 6M ที่คำนวณได้ (ไม่สร้าง Q2 ซ้ำ)")
    raws = [
        flow("IS", "revenue", "2024-01-01", "2024-03-31", 100.0),
        flow("IS", "revenue", "2024-04-01", "2024-06-30", 150.0),
        flow("IS", "revenue", "2024-01-01", "2024-06-30", 250.0),
    ]
    res = canonicalize(QUARTERLY, raws)
    q2_rows = rows(res, "revenue", "Q", "2024-06-30")
    check("มี Q2 แถวเดียว", len(q2_rows) == 1, f"found={len(q2_rows)}")
    check("Q2 เป็น DIRECT_QUARTER (150)",
          len(q2_rows) == 1 and close(q2_rows[0].value_local, 150)
          and q2_rows[0].de_cumulation == "DIRECT_QUARTER")

    # ---------------------------------------------------------------- I-3
    print("\n[I-3] H1/H2 — ผู้รายงานครึ่งปี (20-F 6 เดือน)")
    raws = [
        flow("IS", "revenue", "2024-01-01", "2024-06-30", 300.0, form_type="20-F", filing_id=1),
        flow("IS", "revenue", "2024-01-01", "2024-12-31", 700.0, form_type="20-F", filing_id=2),
    ]
    res = canonicalize(SEMI, raws)
    h1 = one(res, "revenue", "H", "2024-06-30")
    h2 = one(res, "revenue", "H", "2024-12-31")
    fy = one(res, "revenue", "Y", "2024-12-31")
    check("H1 = 300 (งวดเดี่ยว, NONE)",
          h1 is not None and close(h1.value_local, 300) and h1.de_cumulation == "NONE")
    check("H1 label = H1", h1 is not None and h1.fiscal_period == "H1")
    check("H2 = 400 (FY − H1, YTD_DIFF)",
          h2 is not None and close(h2.value_local, 400) and h2.de_cumulation == "YTD_DIFF")
    check("H2 label = H2", h2 is not None and h2.fiscal_period == "H2")
    check("FY = 700", fy is not None and close(fy.value_local, 700))

    # ---------------------------------------------------------------- G2
    print("\n[G2] Sign normalization — abs() เฉพาะ 4 รายการ")
    raws = [
        flow("CF", "capex", "2024-01-01", "2024-03-31", -80.0, filing_id=1),
        flow("CF", "dividends_paid", "2024-01-01", "2024-03-31", -20.0, filing_id=1),
        flow("CF", "buybacks", "2024-01-01", "2024-03-31", -30.0, filing_id=1),
        flow("CF", "ocf", "2024-01-01", "2024-03-31", 100.0, filing_id=1),
        flow("IS", "interest_expense", "2024-01-01", "2024-03-31", -5.0, filing_id=1),
        flow("IS", "net_income", "2024-01-01", "2024-03-31", -50.0, filing_id=1),
    ]
    res = canonicalize(QUARTERLY, raws)
    capex = one(res, "capex", "Q", "2024-03-31")
    dividends = one(res, "dividends_paid", "Q", "2024-03-31")
    buybacks = one(res, "buybacks", "Q", "2024-03-31")
    interest = one(res, "interest_expense", "Q", "2024-03-31")
    net_income = one(res, "net_income", "Q", "2024-03-31")
    fcf = one(res, "fcf", "Q", "2024-03-31")
    check("capex = 80", capex is not None and close(capex.value_local, 80))
    check("dividends_paid = 20", dividends is not None and close(dividends.value_local, 20))
    check("buybacks = 30", buybacks is not None and close(buybacks.value_local, 30))
    check("interest_expense = 5", interest is not None and close(interest.value_local, 5))
    check("notes = 'abs_applied'", capex is not None and capex.notes == "abs_applied")
    check("net_income คงเครื่องหมาย -50",
          net_income is not None and close(net_income.value_local, -50))
    check("fcf = ocf − capex = 20", fcf is not None and close(fcf.value_local, 20))
    check("raw_value_local ยังเป็นค่าที่ filing รายงาน (-80)",
          capex is not None and close(capex.raw_value_local, -80))

    # ---------------------------------------------------------- G3 / I-1 / I-5
    print("\n[G3/I-1/I-5] ADR TWD vs USD — average/period-end FX, ratio เฉพาะ per-share")
    fx = [
        FxRate("TWD", D("2024-03-31"), period_start_date=D("2024-01-01"), average_to_usd=0.032),
        FxRate("TWD", D("2024-03-31"), period_end_to_usd=0.031),
    ]
    raws = [
        flow("IS", "revenue", "2024-01-01", "2024-03-31", 1_000_000.0, filing_id=1),
        flow("IS", "eps_diluted", "2024-01-01", "2024-03-31", 10.0, filing_id=1),
        instant("total_assets", "2024-03-31", 5_000_000.0, filing_id=1),
    ]
    res = canonicalize(ADR_TWD, raws, fx)
    revenue = one(res, "revenue", "Q", "2024-03-31")
    eps = one(res, "eps_diluted", "Q", "2024-03-31")
    assets = one(res, "total_assets", "I", "2024-03-31")
    check("revenue USD = 32,000 (FX เท่านั้น ไม่คูณ ratio)",
          revenue is not None and close(revenue.value_usd, 32_000))
    check("IS ใช้ period-average FX (0.032)",
          revenue is not None and close(revenue.fx_to_usd, 0.032))
    check("EPS per ADR = 10 × 0.032 × 5 = 1.6",
          eps is not None and close(eps.value_usd, 1.6))
    check("BS ใช้ period-end FX (0.031) → 155,000",
          assets is not None and close(assets.fx_to_usd, 0.031)
          and close(assets.value_usd, 155_000))
    check("convert_per_share_usd (BVPS) = 1.6",
          close(convert_per_share_usd(10.0, 0.032, 5.0), 1.6))
    check("convert_amount_usd ไม่คูณ adr_ratio",
          close(convert_amount_usd(1_000_000.0, 0.032), 32_000))

    res_usd = canonicalize(ADR_USD, [flow("IS", "revenue", "2024-01-01", "2024-03-31", 100.0)])
    revenue_usd = one(res_usd, "revenue", "Q", "2024-03-31")
    check("reporting_currency USD → fx = 1.0 + FX_FORCED_USD",
          revenue_usd is not None and revenue_usd.fx_to_usd == 1.0
          and close(revenue_usd.value_usd, 100)
          and "FX_FORCED_USD" in revenue_usd.quality_flags)

    # ---------------------------------------------------------------- G4
    print("\n[G4/I-8] 6-K HTML — ocf/fcf NULL ได้ + flag 6K_HTML_UNAUDITED")
    raws = [
        flow("IS", "revenue", "2024-01-01", "2024-03-31", 100.0, form_type="6-K", filing_id=1),
        flow("CF", "ocf", "2024-01-01", "2024-03-31", None, form_type="6-K", filing_id=1),
        flow("CF", "capex", "2024-01-01", "2024-03-31", 15.0, form_type="6-K", filing_id=1),
    ]
    res = canonicalize(ADR_TWD, raws, fx)
    ocf = one(res, "ocf", "Q", "2024-03-31")
    fcf = one(res, "fcf", "Q", "2024-03-31")
    revenue = one(res, "revenue", "Q", "2024-03-31")
    check("ocf = NULL (value_local/value_usd)",
          ocf is not None and ocf.value_local is None and ocf.value_usd is None)
    check("ocf ติด flag 6K_HTML_UNAUDITED",
          ocf is not None and "6K_HTML_UNAUDITED" in ocf.quality_flags)
    check("fcf = NULL + flag 6K_HTML_UNAUDITED",
          fcf is not None and fcf.value_local is None
          and "6K_HTML_UNAUDITED" in fcf.quality_flags)
    check("row อื่นจาก 6-K ก็ติด flag",
          revenue is not None and "6K_HTML_UNAUDITED" in revenue.quality_flags)
    ttm_6k = compute_ttm(res.facts)
    check("TTM ocf = NA (ไม่มี FY ให้ proxy)",
          ttm_6k["ocf"].method == "NA", str(ttm_6k["ocf"]))

    # ---------------------------------------------------------- G5 / I-4
    print("\n[G5] Non-calendar FY (FYE 09-30) + duration validation")
    raws = [flow("IS", "revenue", "2024-04-01", "2024-06-29", 90.0, form_type="10-Q", filing_id=1)]
    res = canonicalize(NCAL, raws)
    q = one(res, "revenue", "Q", "2024-06-29")
    check("period end 2024-06-29 → FY2024 Q3",
          q is not None and q.fiscal_year == 2024 and q.fiscal_period == "Q3")
    check("duration ~365 = Y", classify_duration(365) == "Y")
    bad = flow("IS", "revenue", "2024-01-01", "2024-04-29", 10.0)  # 120 วัน
    res_bad = canonicalize(NCAL, [bad])
    check("duration 120 วัน → rejected PARSE_ANOMALY",
          res_bad.rejected_reasons() == ["PARSE_ANOMALY"], str(res_bad.rejected))

    # ---------------------------------------------------------------- G6
    print("\n[G6/I-7] Fallback (standard) vs FINANCIAL (bank) + metric gating")
    raws = [
        flow("IS", "revenue", "2024-01-01", "2024-03-31", 1000.0, filing_id=1),
        flow("IS", "cost_of_revenue", "2024-01-01", "2024-03-31", 400.0, filing_id=1),
        flow("IS", "pretax_income", "2024-01-01", "2024-03-31", 200.0, filing_id=1),
        flow("IS", "interest_expense", "2024-01-01", "2024-03-31", 10.0, filing_id=1),
    ]
    std = canonicalize(QUARTERLY, raws)
    gp = one(std, "gross_profit", "Q", "2024-03-31")
    oi = one(std, "operating_income", "Q", "2024-03-31")
    check("standard: gross_profit fallback = 600 + flag",
          gp is not None and close(gp.value_local, 600)
          and "FALLBACK_DERIVED" in gp.quality_flags)
    check("standard: operating_income fallback = 210 + flag",
          oi is not None and close(oi.value_local, 210)
          and "FALLBACK_DERIVED" in oi.quality_flags)

    bank = canonicalize(BANK, raws)
    check("bank: ไม่มี gross_profit ที่ derive", rows(bank, "gross_profit") == [])
    check("bank: ไม่มี operating_income ที่ derive", rows(bank, "operating_income") == [])

    bank_app = metric_applicability("bank")
    check("bank: ROIC/FCF/EV-EBITDA/DCF/MOS = False",
          all(not bank_app[name] for name in
              ("roic", "fcf_yield", "ev_ebitda", "dcf_value", "margin_of_safety")))
    check("bank: PE/PB/ROE = True",
          bank_app["pe_ttm"] and bank_app["pb"] and bank_app["roe"])
    check("standard: ทุก metric = True", all(metric_applicability("standard").values()))

    # ---------------------------------------------------------- I-4 / TTM
    print("\n[I-4] TTM — 4 ไตรมาส vs FY proxy (20-F รายงานปีเดียว)")
    res_annual = canonicalize(
        ANNUAL,
        [
            flow("IS", "revenue", "2023-01-01", "2023-12-31", 1000.0,
                 form_type="20-F", filing_id=10),
            flow("IS", "eps_diluted", "2023-01-01", "2023-12-31", 5.0,
                 form_type="20-F", filing_id=10),
            flow("CF", "ocf", "2023-01-01", "2023-12-31", 200.0,
                 form_type="20-F", filing_id=10),
            flow("CF", "capex", "2023-01-01", "2023-12-31", -50.0,
                 form_type="20-F", filing_id=10),
        ],
    )
    ttm_annual = compute_ttm(res_annual.facts)
    check("FY proxy revenue = 1000", close(ttm_annual["revenue"].value, 1000))
    check("method = FY_PROXY + flag FY_PROXY_TTM",
          ttm_annual["revenue"].method == "FY_PROXY"
          and "FY_PROXY_TTM" in ttm_annual["revenue"].flags)
    fcf_annual = one(res_annual, "fcf", "Y", "2023-12-31")
    check("20-F fcf = 200 − 50 = 150", fcf_annual is not None and close(fcf_annual.value_local, 150))

    res_empty = canonicalize(QUARTERLY, [])
    check("TTM บริษัทที่ไม่มีข้อมูล = NO_DATA",
          compute_ttm(res_empty.facts) == {})

    # สร้างชุด 4 ไตรมาสจาก G1 แล้วตรวจ TTM = 560
    raws_q = [
        flow("IS", "revenue", "2024-01-01", "2024-03-31", 100.0),
        flow("IS", "revenue", "2024-01-01", "2024-06-30", 250.0),
        flow("IS", "revenue", "2024-01-01", "2024-09-30", 420.0),
        flow("IS", "revenue", "2024-01-01", "2024-12-31", 560.0),
    ]
    res_q = canonicalize(QUARTERLY, raws_q)
    ttm_q = compute_ttm(res_q.facts)["revenue"]
    check("TTM 4 ไตรมาส = 560 (method QUARTERS)",
          close(ttm_q.value, 560) and ttm_q.method == "QUARTERS")

    # ------------------------------------------------------ rejections
    print("\n[Rejections] FX missing, currency mismatch, BS duration, restatement")
    res_no_fx = canonicalize(ADR_TWD, [flow("IS", "revenue", "2024-01-01", "2024-03-31", 1.0)])
    check("ADR ไม่มี FX → FX_MISSING และไม่สร้าง fact",
          res_no_fx.rejected_reasons() == ["FX_MISSING"] and res_no_fx.facts == [])

    res_ccy = canonicalize(
        ADR_TWD,
        [flow("IS", "revenue", "2024-01-01", "2024-03-31", 1.0, currency="EUR")],
        fx,
    )
    check("currency ไม่ตรง registry → CURRENCY_MISMATCH",
          res_ccy.rejected_reasons() == ["CURRENCY_MISMATCH"])

    bad_bs = RawFact(
        statement_type="BS", line_item="total_assets",
        period_start_date=D("2024-01-01"), period_end_date=D("2024-03-31"),
        duration_days=91, value=1.0,
    )
    res_bs = canonicalize(QUARTERLY, [bad_bs])
    check("BS ที่มี duration → PARSE_ANOMALY",
          res_bs.rejected_reasons() == ["PARSE_ANOMALY"])

    res_rest = canonicalize(
        QUARTERLY,
        [
            flow("IS", "revenue", "2024-01-01", "2024-03-31", 100.0,
                 filing_id=1, filed_date=D("2024-05-01"), accession_number="a1"),
            flow("IS", "revenue", "2024-01-01", "2024-03-31", 110.0,
                 filing_id=2, filed_date=D("2024-08-01"), accession_number="a2"),
        ],
    )
    q = one(res_rest, "revenue", "Q", "2024-03-31")
    check("restatement: filing ใหม่ชนะ (110)",
          q is not None and close(q.value_local, 110))

    events = detect_split_events({2019: 100.0, 2020: 100.0, 2021: 1000.0})
    check("split: ตรวจจับ 10-for-1 จาก shares ปี 2021",
          len(events) == 1 and events[0].fiscal_year == 2021
          and close(events[0].ratio, 10.0))
    check("split: cumulative factor ย้อนหลัง + adjust shares/EPS",
          close(split_factor_for_year(events, 2020), 10.0)
          and close(adjust_split_value(400.0, 2020, events, "shares"), 4000.0)
          and close(adjust_split_value(20.0, 2020, events, "per_share"), 2.0)
          and split_factor_for_year(events, 2021) == 1.0)
    check("split: อัตราที่ไม่ใช่มาตรฐานไม่ถูกตรวจจับ",
          detect_split_events({2020: 100.0, 2021: 118.0}) == [])
    check("split: 1.5 ถูกตัดออกจาก STANDARD_SPLIT_RATIOS",
          detect_split_events({2020: 100.0, 2021: 150.0}) == [])
    instant_events = detect_split_events_from_instants([
        (D("2024-05-31"), 465_000_000.0),
        (D("2024-08-30"), 4_670_000_000.0),
    ])
    check("split: ตรวจจับจาก period-end จริง (10-for-1)",
          len(instant_events) == 1
          and instant_events[0].event_date == D("2024-08-30")
          and close(instant_events[0].ratio, 10.0))
    check("split: factor ตามวันก่อน/หลัง event",
          split_factor_for_date(instant_events, D("2024-05-31")) == 10.0
          and split_factor_for_date(instant_events, D("2024-08-30")) == 1.0)

    # ---------------------------------------------------------- 7 capital models
    for model in ("asset_light", "asset_heavy", "bank", "insurance",
                  "utility", "reit", "unclassified"):
        try:
            Company("MODEL", "USD", "US", 1.0, model, "12-31")
            accepted = True
        except Exception:
            accepted = False
        check(f"capital model: {model} accepted", accepted)
    applicability = metric_applicability("bank")
    check("capital model: bank ปิด DCF/ROIC/FCF Yield",
          applicability["dcf_value"] is False
          and applicability["roic"] is False
          and applicability["fcf_yield"] is False)
    utility_applicability = metric_applicability("utility")
    check("capital model: utility ปิด DCF/FCF Yield",
          utility_applicability["dcf_value"] is False
          and utility_applicability["fcf_yield"] is False)
    reit_applicability = metric_applicability("reit")
    check("capital model: reit ปิด DCF/Graham/P/E",
          reit_applicability["dcf_value"] is False
          and reit_applicability["graham_number"] is False
          and reit_applicability["pe_ttm"] is False)
    check("capital model: unclassified ระงับทุก metric",
          not any(metric_applicability("unclassified").values()))

    dividend_tags = set(TAG_PRIORITY[("CF", "dividends_paid")])
    buyback_tags = set(TAG_PRIORITY[("CF", "buybacks")])
    check("IFRS tags: dividends_paid ครบ",
          {"DividendsPaid", "DividendsPaidClassifiedAsFinancingActivities",
           "DividendsPaidClassifiedAsOperatingActivities",
           "DividendsPaidToEquityHoldersOfParentClassifiedAsFinancingActivities"}
          <= dividend_tags, str(sorted(dividend_tags)))
    check("IFRS tags: buybacks ครบ",
          {"PaymentsToAcquireOrRedeemEntitysShares", "PurchaseOfTreasuryShares",
           "PaymentsForRepurchaseOfEquity"} <= buyback_tags,
          str(sorted(buyback_tags)))
    check("Bank tags: dividend/fee/PIK/portfolio ครบ",
          {"DividendIncomeOperating", "InvestmentIncomeDividend", "DividendIncome"}
          <= set(TAG_PRIORITY[("IS", "dividend_income")])
          and {"NoninterestIncome", "FeesAndCommissions", "FeeAndCommissionIncome",
               "OtherOperatingIncome"} <= set(TAG_PRIORITY[("IS", "fee_other_income")])
          and {"PaidInKindInterest", "InterestIncomePaidInKind"}
          <= set(TAG_PRIORITY[("IS", "pik_interest")])
          and {"GainLossOnInvestments", "RealizedInvestmentGainsLosses",
               "UnrealizedGainLossOnInvestments"}
          <= set(TAG_PRIORITY[("IS", "portfolio_gains_losses")]))

    # ------------------------------------- 8 BS supplemental items + split
    check("BS supplemental: TAG_PRIORITY tags ครบ",
          {"CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"}
          <= set(TAG_PRIORITY[("BS", "ordinary_shares_number")])
          and "OperatingLeaseLiability"
          in set(TAG_PRIORITY[("BS", "operating_lease_liabilities")])
          and {"IntangibleAssetsNetExcludingGoodwill",
               "FiniteLivedIntangibleAssetsNet",
               "IndefiniteLivedIntangibleAssetsExcludingGoodwill"}
          <= set(TAG_PRIORITY[("BS", "intangible_assets")]),
          "BS supplemental TAG_PRIORITY missing")
    BS_SUPP = Company("BSTEST", "USD", "US", 1.0, "asset_light", "10-31")
    bs_raw = [
        instant("shares_outstanding", "2024-05-31", 465_000_000.0,
                form_type="10-Q", unit_basis="shares"),
        instant("shares_outstanding", "2024-08-30", 4_670_000_000.0,
                form_type="10-Q", unit_basis="shares"),
        instant("ordinary_shares_number", "2024-05-31", 450_000_000.0,
                form_type="10-Q", unit_basis="shares"),
        instant("ordinary_shares_number", "2024-08-30", 4_680_000_000.0,
                form_type="10-Q", unit_basis="shares"),
        instant("operating_lease_liability_current", "2025-11-02", 144_000_000.0,
                form_type="10-K"),
        instant("operating_lease_liability_noncurrent", "2025-11-02", 1_181_000_000.0,
                form_type="10-K"),
        instant("goodwill", "2025-11-02", 97_801_000_000.0, form_type="10-K"),
        instant("intangible_assets", "2025-11-02", 32_273_000_000.0, form_type="10-K"),
        instant("total_equity", "2025-11-02", 81_292_000_000.0, form_type="10-K"),
        instant("current_assets", "2025-11-02", 31_573_000_000.0, form_type="10-K"),
        instant("current_liabilities", "2025-11-02", 18_514_000_000.0, form_type="10-K"),
    ]
    bs_result = canonicalize(BS_SUPP, bs_raw)
    bs_pre = rows(bs_result, "ordinary_shares_number", "I", "2024-05-31")
    bs_post = rows(bs_result, "ordinary_shares_number", "I", "2024-08-30")
    bs_lease = rows(bs_result, "operating_lease_liabilities", "I", "2025-11-02")
    bs_intang = rows(bs_result, "intangible_assets", "I", "2025-11-02")
    check("BS supplemental: ordinary_shares_number split-adjusted (pre/post split)",
          len(bs_pre) == 1 and close(bs_pre[0].value_usd, 4_500_000_000.0)
          and len(bs_post) == 1 and close(bs_post[0].value_usd, 4_680_000_000.0)
          and "SPLIT_ADJUSTED" in bs_pre[0].quality_flags,
          str([(r.value_usd, r.quality_flags) for r in bs_pre + bs_post]))
    check("BS supplemental: operating_lease_liabilities derived from current+noncurrent",
          len(bs_lease) == 1
          and close(bs_lease[0].value_usd, 1_325_000_000.0)
          and "LEASE_TOTAL_DERIVED" in bs_lease[0].quality_flags,
          str([r.value_usd for r in bs_lease]))
    check("BS supplemental: intangible_assets allowed + FX/USD canonical value",
          len(bs_intang) == 1
          and close(bs_intang[0].value_usd, 32_273_000_000.0),
          str([r.value_usd for r in bs_intang]))
    check("BS supplemental: rejected carries no fabricated zero",
          not any(f.value_local == 0 for f in bs_result.facts
                  if f.line_item in ("ordinary_shares_number",
                                     "operating_lease_liabilities",
                                     "intangible_assets")))

    # ------------------------------------- 9 CF supplemental items + cash balances
    check("CF supplemental: TAG_PRIORITY tags ครบ",
          {"CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
           "CashAndCashEquivalentsAtCarryingValue"}
          <= set(TAG_PRIORITY[("CF", "beginning_cash")])
          and {"CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
               "CashAndCashEquivalentsAtCarryingValue"}
          <= set(TAG_PRIORITY[("CF", "ending_cash")])
          and "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect"
          in set(TAG_PRIORITY[("CF", "change_in_cash")])
          and {"IncomeTaxesPaidNet", "IncomeTaxesPaid"}
          <= set(TAG_PRIORITY[("CF", "income_tax_paid")])
          and {"ProceedsFromIssuanceOfCommonStock",
               "ProceedsFromStockOptionsExercised"}
          <= set(TAG_PRIORITY[("CF", "issuance_of_capital_stock")]),
          "CF supplemental TAG_PRIORITY missing")
    CF_EUR = Company("CFEUR", "EUR", "ADR", 1.0, "standard", "12-31")
    cf_fx = [
        FxRate(currency="EUR", period_end_date=D("2025-12-31"),
               period_start_date=D("2025-01-01"), average_to_usd=1.1),
        FxRate(currency="EUR", period_end_date=D("2025-09-30"),
               period_start_date=D("2025-01-01"), average_to_usd=1.1),
        FxRate(currency="EUR", period_end_date=D("2025-12-31"), period_end_to_usd=1.2),
        FxRate(currency="EUR", period_end_date=D("2025-09-30"), period_end_to_usd=1.2),
    ]
    cf_raw = [
        flow("CF", "income_tax_paid", "2025-01-01", "2025-12-31", 100.0,
             currency="EUR", form_type="10-K", fiscal_year=2025, fiscal_period="FY"),
        flow("CF", "issuance_of_capital_stock", "2025-01-01", "2025-12-31", 50.0,
             currency="EUR", form_type="10-K", fiscal_year=2025, fiscal_period="FY"),
        flow("CF", "ending_cash", "2025-01-01", "2025-12-31", 1000.0,
             currency="EUR", form_type="10-K", fiscal_year=2025, fiscal_period="FY"),
        flow("CF", "beginning_cash", "2025-01-01", "2025-12-31", 800.0,
             currency="EUR", form_type="10-K", fiscal_year=2025, fiscal_period="FY"),
        flow("CF", "ending_cash", "2025-01-01", "2025-09-30", 750.0,
             currency="EUR", form_type="10-Q", fiscal_year=2025, fiscal_period="Q3"),
        flow("CF", "change_in_cash", "2025-01-01", "2025-12-31", 200.0,
             currency="EUR", form_type="10-K", fiscal_year=2025, fiscal_period="FY"),
    ]
    cf_result = canonicalize(CF_EUR, cf_raw, cf_fx)
    cf_tax = rows(cf_result, "income_tax_paid", "Y", "2025-12-31")
    cf_issue = rows(cf_result, "issuance_of_capital_stock", "Y", "2025-12-31")
    cf_end = rows(cf_result, "ending_cash")
    cf_begin = rows(cf_result, "beginning_cash", "Y", "2025-12-31")
    check("CF supplemental: allowed + FX normalized to USD",
          len(cf_tax) == 1 and close(cf_tax[0].value_usd, 110.0)
          and len(cf_issue) == 1 and close(cf_issue[0].value_usd, 55.0),
          str([(f.line_item, f.value_usd) for f in cf_tax + cf_issue]))
    check("CF supplemental: cash balances kept direct (no YTD/Q4 subtraction)",
          len(cf_end) == 1
          and cf_end[0].period_type == "Y"
          and close(cf_end[0].value_usd, 1100.0)
          and len(cf_begin) == 1 and close(cf_begin[0].value_usd, 880.0),
          str([(f.line_item, f.period_type, f.value_local, f.value_usd) for f in cf_end + cf_begin]))
    cf_change = rows(cf_result, "change_in_cash", "Y", "2025-12-31")
    check("CF supplemental: change_in_cash allowed + FX normalized",
          len(cf_change) == 1 and close(cf_change[0].value_usd, 220.0),
          str([f.value_usd for f in cf_change]))

    # ------------------------------------- geographical dimension normalization
    check("Geography: StatementGeographicalAxis members -> clean names",
          normalize_geography_member("country:US") == "United States"
          and normalize_geography_member("srt:UnitedStatesMember") == "United States"
          and normalize_geography_member("avgo:ChinaincludingHongKongMember") == "China"
          and normalize_geography_member("country:SG") == "Singapore"
          and normalize_geography_member("country:TW") == "Taiwan"
          and normalize_geography_member("avgo:AllOtherGeographiesMemberMember") == "Other"
          and normalize_geography_member("srt:EMEAMember") == "EMEA"
          and normalize_geography_member("") == "",
          str([normalize_geography_member(x) for x in (
              "country:US", "avgo:ChinaincludingHongKongMember",
              "country:SG", "country:TW",
              "avgo:AllOtherGeographiesMemberMember")]))
    check("Geography: country vs region member level",
          geography_member_level("country:US") == "country"
          and geography_member_level("country:SG") == "country"
          and geography_member_level("avgo:AllOtherGeographiesMemberMember") == "country"
          and geography_member_level("srt:AmericasMember") == "region"
          and geography_member_level("srt:AsiaPacificMember") == "region"
          and geography_member_level("us-gaap:EMEAMember") == "region")

    check("Segment Operating Income: corporate/unallocated/elimination/summary rows excluded",
          is_non_operating_segment_name("Unallocated Expenses")
          and is_non_operating_segment_name("Corporate / Eliminations")
          and is_non_operating_segment_name("Intersegment Eliminations")
          and is_non_operating_segment_name("Reconciliation")
          and is_non_operating_segment_name("Total Segments")
          and not is_non_operating_segment_name("Semiconductor Solutions")
          and not is_non_operating_segment_name("Infrastructure Software")
          and not is_non_operating_segment_name("Cloud Services"))

    # ------------------------------------------------------------ summary
    print("\n=== RESULT ===")
    if failures:
        print(f"FAILED — {len(failures)}/{checks} checks ล้มเหลว")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"PASS — {checks}/{checks} checks (G1–G6, I-1/I-3/I-4/I-5/I-7/I-8)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
