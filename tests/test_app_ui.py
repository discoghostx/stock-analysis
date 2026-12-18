#!/usr/bin/env python
"""Step 6 — Streamlit UI smoke test (import / syntax / data-prep functions).

รัน:  python tests/test_app_ui.py

ไม่เปิด Streamlit server — ทดสอบเฉพาะ:
- `src/app.py` compile ได้
- import module ได้โดยไม่รัน UI
- ฟังก์ชันเตรียมข้อมูล (cached) อ่าน SQL จริงและคืน shape ที่คาดหวัง
- valuation wrapper / ranking ของ UI ใช้ calc_engine ได้
- edge cases: GFS forward PEG = None, JPM DCF = None, FINANCIAL CF warning

Exit code 0 = ผ่านทั้งหมด
"""

from __future__ import annotations

import logging
import os
import py_compile
import io
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import types
from unittest import mock
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# AppTest ต้องไม่ยิง yfinance สำหรับกราฟราคา/ข้อมูลตลาด
os.environ.setdefault("STOCK_APP_SKIP_PRICE_CHART", "1")
os.environ.setdefault("STOCK_APP_SKIP_YAHOO_SNAPSHOT", "1")
os.environ.setdefault("STOCK_APP_SKIP_PRICE_HISTORY", "1")
os.environ.setdefault("STOCK_APP_SKIP_NEWS", "1")
os.environ.setdefault(
    "PRODUCT_SUMMARY_ERROR_LOG_PATH",
    str(Path(tempfile.gettempdir()) / "stock_analysis_test_product_summary_errors.log"),
)
os.environ.setdefault(
    "REFRESH_SEC_HISTORY_PATH",
    str(Path(tempfile.gettempdir()) / "stock_analysis_test_refresh_sec_history.jsonl"),
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.getLogger("streamlit").setLevel(logging.ERROR)
logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)

import src.app as app  # noqa: E402
import src.ingestor as ingestor  # noqa: E402
import src.filing_text as filing_text  # noqa: E402
import src.product_summary as product_summary  # noqa: E402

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


def close(left, right, tol: float = 1e-6) -> bool:
    if left is None or right is None:
        return left is right
    return abs(left - right) <= tol * max(1.0, abs(left), abs(right))


def main() -> int:
    print("=== Step 6 — Streamlit UI smoke test ===")

    # ---------------------------------------------------------------- syntax
    try:
        py_compile.compile(str(ROOT / "src" / "app.py"), doraise=True)
        check("py_compile src/app.py", True)
    except py_compile.PyCompileError as exc:
        check("py_compile src/app.py", False, str(exc))

    check("import src.app สำเร็จ", hasattr(app, "main"))
    check("มีฟังก์ชัน cache (มี .clear)", hasattr(app.load_companies, "clear"))

    # ---------------------------------------------------------------- R5.4 net debt text
    fnd = app.format_net_debt_state
    check("R5.4: หนี้ $0 (ไม่มีหนี้จริง) เมื่อ NO_DEBT_CONCEPT_IN_BS",
          fnd({"debt_component_flags": ["NO_DEBT_CONCEPT_IN_BS"]})
          == "หนี้ $0 (ไม่มีหนี้จริง)")
    check("R5.4: residual เกินเกณฑ์ → เตือน",
          "ตรวจสอบ" in fnd({"debt_component_flags":
                            ["NO_DEBT_CONCEPT_IN_BS", "CROSS_CHECK_WARNING"]}))
    check("R5.4: N/A คนละงวด >365 วัน",
          fnd({"net_debt": None,
               "debt_component_flags": ["DEBT_PERIOD_MISMATCH"]})
          == "N/A (ข้อมูลหนี้/เงินสดคนละงวด >365 วัน)")
    check("R5.4: N/A รายการหนี้ไม่รู้จัก",
          fnd({"net_debt": None, "debt_component_flags": []})
          == "N/A (พบรายการหนี้ไม่รู้จักหรือข้อมูลคนละงวด)")
    check("R5.4: มีค่า net_debt → คืน None (แสดงตัวเลขปกติ)",
          fnd({"net_debt": 123.0, "debt_component_flags": []}) is None)

    # ---------------------------------------------------------------- data
    companies = app.load_companies()
    tickers = [row["ticker"] for row in companies]
    print(f"companies: {tickers}")
    check("companies: มี 4 ticker จาก Step 4",
          {"AVGO", "TSM", "GFS", "JPM"} <= set(tickers), str(tickers))
    check("companies: เรียงตาม ticker", tickers == sorted(tickers))
    logo_dir = ROOT / "data" / "logos"
    check("logos: มีไฟล์ PNG ครบ 4 ticker",
          all((logo_dir / f"{ticker}.png").exists()
              and (logo_dir / f"{ticker}.png").stat().st_size > 0
              for ticker in tickers),
          str(sorted(path.name for path in logo_dir.glob("*.png"))) if logo_dir.exists() else "missing")
    valid_logos = [ticker for ticker in tickers if app.logo_bytes(ticker)]
    check("logos: app.logo_bytes ใช้ไฟล์คุณภาพ >=48px (อย่างน้อย 3 ตัว)",
          len(valid_logos) >= 3, str(valid_logos))

    macro = app.load_latest_macro()
    required = {"GSPC", "IXIC", "GOLD", "BTC", "VIX", "DGS10", "AAA", "FEAR_GREED"}
    check("macro: 8 series หลักมีค่า", required <= set(macro), str(sorted(macro)))
    check("macro: VIX มีค่าและมีประวัติ > 1 จุด",
          macro.get("VIX") is not None and macro["VIX"].get("value") is not None
          and len(app.load_macro_history("VIX")) > 1,
          str(macro.get("VIX")))
    check("macro: Fear & Greed มีค่า (ไม่เป็น N/A)",
          macro.get("FEAR_GREED") is not None
          and macro["FEAR_GREED"].get("value") is not None,
          str(macro.get("FEAR_GREED")))
    fear_history = app.load_macro_history("FEAR_GREED")
    check("macro: Fear & Greed มีประวัติมากกว่า 1 จุด",
          len(fear_history) > 1, str(len(fear_history)))

    check("macro: BTC (USD) มีค่าและมี OHLC > 1 จุด",
          macro.get("BTC") is not None and macro["BTC"].get("value") is not None
          and len(app.load_macro_ohlc("BTC")) > 1,
          str(macro.get("BTC")))
    check("Macro history: แสดงเฉพาะ 6 สินทรัพย์หลัก",
          [card[0] for card in app.MACRO_HISTORY_CARDS] ==
          ["GSPC", "IXIC", "GOLD", "BTC", "DGS10", "AAA"],
          str(app.MACRO_HISTORY_CARDS))
    gspc_ohlc = app.load_macro_ohlc("GSPC")
    gspc_fig = app.build_macro_candlestick_figure(
        gspc_ohlc, "GSPC", [20, 50, 200], 90
    )
    check("Macro Plotly: Candlestick + EMA 20/50/200 + height 300",
          gspc_fig is not None
          and gspc_fig.data[0].type == "candlestick"
          and sum(trace.type == "scatter" for trace in gspc_fig.data) == 3
          and gspc_fig.layout.height == 300,
          str([trace.type for trace in gspc_fig.data]) if gspc_fig else "None")
    check("Macro Plotly: สีเขียว/แดง + hover dark + ทศนิยม 2",
          gspc_fig is not None
          and gspc_fig.data[0].increasing.line.color == "#26A69A"
          and gspc_fig.data[0].decreasing.line.color == "#EF5350"
          and gspc_fig.layout.hoverlabel.bgcolor == "#161B22"
          and "%{close:,.2f}" in gspc_fig.data[0].hovertemplate)
    check("Macro Plotly: y-range ไม่เริ่ม 0",
          gspc_fig is not None and gspc_fig.layout.yaxis.range[0] > 0,
          str(gspc_fig.layout.yaxis.range) if gspc_fig is not None else "None")
    btc_fig = app.build_macro_candlestick_figure(
        app.load_macro_ohlc("BTC"), "BTC", [20], 90
    )
    check("Macro Plotly: rangebreaks เฉพาะหุ้น (GSPC มี / BTC ไม่มี)",
          bool(getattr(gspc_fig.layout.xaxis, "rangebreaks", ()))
          and not bool(getattr(btc_fig.layout.xaxis, "rangebreaks", ()))
          if btc_fig is not None else False)
    check("Fear & Greed rating ตามโซน",
          app.fear_greed_rating(24.46) == "Extreme Fear"
          and app.fear_greed_rating(30) == "Fear"
          and app.fear_greed_rating(50) == "Neutral"
          and app.fear_greed_rating(60) == "Greed"
          and app.fear_greed_rating(80) == "Extreme Greed")
    check("VIX rating ตามโซน",
          app.vix_rating(10) == "Low Vol"
          and app.vix_rating(18) == "Normal"
          and app.vix_rating(25) == "Elevated"
          and app.vix_rating(35) == "High Fear"
          and app.vix_rating(45) == "Panic"
          and app.vix_rating(55) == "Panic")
    fear_gauge = app.build_sentiment_gauge(
        24.46, "Fear & Greed Index", app.FEAR_GREED_ZONES, 100
    )
    vix_gauge = app.build_sentiment_gauge(
        55, "VIX Volatility Index", app.VIX_ZONES, 50
    )
    check("Gauge: Indicator + 5 zones + needle + labels",
          fear_gauge is not None
          and fear_gauge.data[0].type == "indicator"
          and len(fear_gauge.data[0].gauge.steps) == 5
          and any(shape.type == "line" for shape in fear_gauge.layout.shapes)
          and len(fear_gauge.layout.annotations) == 5)
    check("Gauge: VIX >50 เข็มชี้สุดขวา",
          vix_gauge is not None
          and any(
              shape.type == "line" and shape.x1 <= 0.84
              for shape in vix_gauge.layout.shapes
          ))
    check("Gauge compact: height 200, margins t32/b8/l18/r18, number 24, fonts 10-12",
          fear_gauge.layout.height == 200
          and vix_gauge.layout.height == 200
          and fear_gauge.layout.margin.t == 32
          and fear_gauge.layout.margin.b == 8
          and fear_gauge.layout.margin.l == 18
          and fear_gauge.layout.margin.r == 18
          and fear_gauge.data[0].number.font.size == 24
          and fear_gauge.data[0].title.font.size == 12
          and fear_gauge.data[0].gauge.axis.tickfont.size == 10
          and all(annotation.font.size == 10
                  for annotation in fear_gauge.layout.annotations),
          str((fear_gauge.layout.height, fear_gauge.layout.margin,
               fear_gauge.data[0].number.font.size,
               fear_gauge.data[0].title.font.size)))
    delta_text, delta_window = app.macro_delta(
        app.load_macro_history("VIX"), "index"
    )
    check("Macro delta: ทศนิยม 2 ตำแหน่ง + ช่วงวันที่",
          delta_text is not None and re.match(r"^[+-]\d+\.\d{2}$", delta_text)
          and delta_window is not None and "→" in delta_window,
          f"{delta_text} | {delta_window}")
    check("format_metric(None) = 'N/A'", app.format_metric(None) == "N/A")

    history = app.load_macro_history("GSPC")
    check("macro history: GSPC เป็น DataFrame และมี date/value",
          not history.empty and {"observation_date", "value", "date"} <= set(history.columns),
          str(list(history.columns)))

    # ---------------------------------------------------------------- badges
    tsm = app.load_ticker_badges("TSM")
    jpm = app.load_ticker_badges("JPM")
    gfs = app.load_ticker_badges("GFS")
    check("badges TSM: ADR / TWD / ratio 5",
          tsm["security_type"] == "ADR" and tsm["reporting_currency"] == "TWD"
          and close(tsm["adr_ratio"], 5.0), str(tsm))
    check("badges TSM: มี flag 6K_HTML_UNAUDITED (จาก sec_filings)",
          "6K_HTML_UNAUDITED" in tsm["quality_flags"], str(tsm))
    check("badges JPM: capital_model = bank", jpm["capital_model"] == "bank")
    check("badges GFS: reporting currency USD", gfs["reporting_currency"] == "USD")

    # ------------------------------------------------------------- statements
    is_data = app.load_statement("AVGO", "IS")
    check("IS AVGO: has_data + ตารางมีแถว", is_data["has_data"] and len(is_data["table"]) >= 5)
    check("IS AVGO: กราฟ Revenue / Operating Income / Net Income",
          {"Revenue", "Operating Income", "Net Income"} <= set(is_data["chart"].columns),
          str(list(is_data["chart"].columns)))

    bs_data = app.load_statement("AVGO", "BS")
    check("BS AVGO: กราฟ Cash & ST Inv / Total Debt / Equity",
          {"Cash & ST Inv", "Total Debt", "Stockholders' Equity"} <= set(bs_data["chart"].columns),
          str(list(bs_data["chart"].columns)))

    cf_data = app.load_statement("AVGO", "CF")
    check("CF AVGO: กราฟ OCF / CapEx / FCF",
          {"Operating Cash Flow", "CapEx", "Free Cash Flow"} <= set(cf_data["chart"].columns),
          str(list(cf_data["chart"].columns)))
    cf_annual = app.load_statement("AVGO", "CF", "annual")
    check("CF annual: SBC / Real FCF / SBC % rows",
          {"Stock-Based Compensation (SBC)", "Real FCF (FCF - SBC)",
           "SBC % of Revenue"} <= set(cf_annual["table"].index),
          str(list(cf_annual["table"].index)))
    cf_da_row = cf_annual["table"].loc["Depreciation & Amortization"]
    cf_tsm_row = app.load_statement("TSM", "CF", "annual")["table"].loc["Depreciation & Amortization"]
    check("CF annual: D&A row USD Millions + missing as '-'",
          "Depreciation & Amortization" in cf_annual["table"].index
          and "8,775.00" in {str(value) for value in cf_da_row}
          and "-" in {str(value) for value in cf_tsm_row},
          str((list(cf_da_row)[-3:], list(cf_tsm_row)[:3])))

    cf_jpm = app.load_statement("JPM", "CF")
    check("CF JPM: มีคำเตือน FINANCIAL model",
          any("FINANCIAL" in warning for warning in cf_jpm["warnings"]),
          str(cf_jpm["warnings"]))

    # vertical annual + quarterly sections (v0.8.0)
    is_annual = app.load_statement("AVGO", "IS", "annual")
    is_quarter = app.load_statement("AVGO", "IS", "quarterly")
    header_pattern = re.compile(r"^\d{4}-\d{2}-\d{2} \((10-K|10-Q|20-F|6-K\*)\)$")
    annual_value_columns = [
        column for column in is_annual["table"].columns
        if column not in ("3Y CAGR", "5Y CAGR")
    ]
    check("IS AVGO annual: หัวคอลัมน์ = วันที่ปิดงวด + ประเภทเอกสาร",
          all(header_pattern.match(column) for column in annual_value_columns),
          str(list(is_annual["table"].columns)))
    check("IS AVGO annual: เอกสารเป็น 10-K",
          all(column.endswith("(10-K)") for column in annual_value_columns),
          str(list(is_annual["table"].columns)))
    check("IS AVGO annual: คอลัมน์ 3Y/5Y CAGR ต่อท้าย",
          list(is_annual["table"].columns[-2:]) == ["3Y CAGR", "5Y CAGR"]
          and is_annual["table"]["3Y CAGR"].notna().any(),
          str(list(is_annual["table"].columns[-2:])))
    check("IS AVGO quarterly: มี 10-Q และไม่มี suffix (Y)/(Q)",
          any(column.endswith("(10-Q)") for column in is_quarter["table"].columns)
          and not any(column.endswith(("(Y)", "(Q)")) for column in is_quarter["table"].columns),
          str(list(is_quarter["table"].columns)))
    check("IS AVGO: annual มีอย่างน้อย 8 ปี", len(is_annual["table"].columns) >= 8,
          str(len(is_annual["table"].columns)))
    check("IS AVGO: annual/quarterly เป็นคนละชุดข้อมูล",
          list(is_annual["table"].columns) != list(is_quarter["table"].columns))
    quarter_forms = [column.rsplit("(", 1)[-1].rstrip(")") for column in is_quarter["table"].columns]
    check("IS AVGO quarterly: เฉพาะ 10-Q / 6-K (ห้าม 10-K/20-F)",
          bool(quarter_forms)
          and all(form.split("*")[0] in ("10-Q", "6-K") for form in quarter_forms),
          str(quarter_forms))

    split_factors = app.load_split_factors("AVGO")
    check("split: canonical ปรับฐานแล้วและไม่ double-adjust",
          split_factors.get(2021, 1.0) == 1.0, str(split_factors))
    check("split: Diluted EPS ปี 2021 ปรับฐานเป็น 1.50",
          "2021-10-31 (10-K)" in is_annual["table"].columns
          and is_annual["table"].loc["Diluted EPS", "2021-10-31 (10-K)"] == "1.50",
          str(is_annual["table"].loc["Diluted EPS"] if "Diluted EPS" in is_annual["table"].index else "missing"))
    conn = app.get_connection()
    try:
        q4_rows = {
            (row["ticker"], row["line_item"], row["fiscal_year"]): row
            for row in conn.execute(
                "SELECT ticker, fiscal_year, line_item, value_local, quality_flags"
                " FROM canonical_financials WHERE ticker IN ('AVGO','NVDA')"
                " AND period_type='Q' AND de_cumulation='Q4_DERIVED'"
                " AND line_item IN ('shares_diluted_wa','eps_diluted')"
                " AND value_local IS NOT NULL"
            )
        }
    finally:
        conn.close()
    check("Q4 Derived: AVGO/NVDA ไม่มี shares/EPS ติดลบ",
          all(float(row["value_local"]) > 0 for row in q4_rows.values())
          and len(q4_rows) >= 4,
          str({k: v["value_local"] for k, v in q4_rows.items()}))
    share_trend = app.load_share_trend("AVGO")
    check("share trend: Adjusted Shares + Buybacks",
          not share_trend.empty
          and "Diluted Shares (Split-Adjusted)" in share_trend.columns
          and "Share Buybacks (USD Millions)" in share_trend.columns)
    check("TTM label: Rolling 4Q",
          app.load_ttm_label("AVGO").startswith("อิง Rolling 4Q: Q")
          and "–" in app.load_ttm_label("AVGO"),
          app.load_ttm_label("AVGO"))
    check("TTM label: Rolling 4Q (TSM/ASML/NOK — หลัง quarter backfill ทุกตัว QUARTERS)",
          app.load_ttm_label("TSM").startswith("อิง Rolling 4Q: Q4/2025 – Q3/2026")
          and "Remark: SEC 6-K + Yahoo OCF" in app.load_ttm_label("TSM")
          and app.load_ttm_label("ASML").startswith("อิง Rolling 4Q: Q4/2025 – Q3/2026")
          and "Remark: Yahoo Quarterly" in app.load_ttm_label("ASML")
          and app.load_ttm_label("NOK").startswith("อิง Rolling 4Q: Q4/2025 – Q3/2026")
          and "Remark: Yahoo Quarterly" in app.load_ttm_label("NOK"),
          {t: app.load_ttm_label(t) for t in ("TSM", "ASML", "NOK")})

    check("Diluted EPS: แสดงเป็น USD/หุ้น (ไม่ถูกหาร 1,000,000)",
          "Diluted EPS" in is_annual["table"].index
          and any(
              value != "-" and abs(float(value.replace(",", ""))) < 1000
              for value in is_annual["table"].loc["Diluted EPS"]
          ),
          str(is_annual["table"].loc["Diluted EPS"].to_dict())
          if "Diluted EPS" in is_annual["table"].index else "missing row")
    value_frame = is_annual["table"].drop(columns=["3Y CAGR", "5Y CAGR"], errors="ignore")
    check("ตัวเลขงบ: ทุกช่องเป็นทศนิยม 2 ตำแหน่งหรือ '-'",
          all(
              value == "-" or re.match(r"^-?\d{1,3}(,\d{3})*\.\d{2}$", str(value))
              for value in value_frame.to_numpy().ravel()
          ))

    tsm_quarter = app.load_statement("TSM", "IS", "quarterly")
    check("TSM: quarterly มีคอลัมน์ 6-K* จาก HTML reader",
          tsm_quarter["has_data"]
          and any(column.endswith("(6-K*)") for column in tsm_quarter["table"].columns),
          str(list(tsm_quarter["table"].columns)) if tsm_quarter["has_data"] else str(tsm_quarter["warnings"]))

    quarterly_all = app.load_statement("TSM", "IS", "quarterly", quarters=None)
    quarterly_4 = app.load_statement("TSM", "IS", "quarterly", quarters=4)
    check("ช่วงเวลารายไตรมาส: 4 ไตรมาส มีคอลัมน์ <= ทั้งหมด",
          len(quarterly_4["table"].columns) <= min(4, len(quarterly_all["table"].columns)),
          f"4q={len(quarterly_4['table'].columns)} all={len(quarterly_all['table'].columns)}")

    check("6-K Q4 bug: ไม่มียอดสะสมทั้งปีปนในตารางรายไตรมาส (TSM 2025-12-31)",
          "2025-12-31 (6-K*)" not in quarterly_all["table"].columns,
          str(list(quarterly_all["table"].columns)))
    revenue_values = [
        float(value.replace(",", ""))
        for value in quarterly_all["table"].loc["Revenue"]
        if value != "-"
    ]
    check("6-K Q4 bug: รายได้รายไตรมาสไม่ใช่ยอดปี (ทุกค่า < 60,000 USD M)",
          bool(revenue_values) and max(revenue_values) < 60_000,
          str(revenue_values))

    # -------------------------------------------------------------- valuation
    default = app.cached_default_valuation("AVGO")
    check("valuation default AVGO: คำนวณได้",
          default is not None and default["trailing_pe"] is not None)
    check("valuation default AVGO: trailing P/E ตรงกับ price / ttm_eps",
          close(default["trailing_pe"], default["price"] / default["ttm_eps"]))

    custom = app.cached_valuation("AVGO", 10.0, 2.5, 9.0, 5, 5.0)
    check("valuation slider AVGO: คำนวณใหม่ได้",
          custom is not None and custom["dcf_value"] is not None)
    check("valuation slider AVGO: unified DCF single-source (params ไม่เปลี่ยน dcf_value — UI read-only)",
          close(custom["dcf_value"], default["dcf_value"], tol=1e-9),
          (custom["dcf_value"], default["dcf_value"]))
    expected_mos = (
        (custom["dcf_value"] - custom["price"]) / custom["dcf_value"] * 100
        if custom is not None and custom.get("dcf_value") not in (None, 0)
        else None
    )
    check("valuation slider AVGO: MOS ตรงสูตร",
          expected_mos is not None and close(custom["margin_of_safety"], expected_mos))

    sensitivity = app.build_dcf_sensitivity_matrix(
        app.cached_default_valuation("AVGO"), 10.0, 2.5, 9.0, 5
    )
    sens_assumptions = (app.cached_default_valuation("AVGO").get("dcf_assumptions")
                        or {})
    expected_sens_base = None
    if sens_assumptions.get("fcf_ttm") and sens_assumptions.get("shares"):
        expected_sens_base, _reason = app.dcf_value_per_share(
            fcf=sens_assumptions.get("fcf_ttm"),
            net_debt=sens_assumptions.get("net_debt"),
            shares=sens_assumptions.get("shares"),
            growth=0.10, terminal_growth=0.025, discount=0.09, years=5,
        )
    check("DCF sensitivity: matrix 5×5 + labels",
          sensitivity is not None
          and sensitivity.shape == (5, 5)
          and list(sensitivity.index) == ["-1.0%", "-0.5%", "Base", "+0.5%", "+1.0%"]
          and list(sensitivity.columns) == ["-4.0%", "-2.0%", "Base", "+2.0%", "+4.0%"],
          str(sensitivity.shape if sensitivity is not None else None))
    check("DCF sensitivity: Base = dcf_value_per_share พารามิเตอร์ส่งถูก (legacy matrix)",
          sensitivity is not None
          and sensitivity.loc["Base", "Base"] is not None
          and (expected_sens_base is None
               or close(sensitivity.loc["Base", "Base"], expected_sens_base, tol=1e-5)),
          str(sensitivity.loc["Base", "Base"] if sensitivity is not None else None))

    gfs_val = app.cached_default_valuation("GFS")
    check("valuation GFS: Forward PEG = None (analyst growth NULL)",
          gfs_val["forward_peg"] is None)
    jpm_val = app.cached_default_valuation("JPM")
    check("valuation JPM: DCF = None (bank)", jpm_val["dcf_value"] is None)
    check("valuation JPM: P/E + Graham ยังมีค่า",
          jpm_val["trailing_pe"] is not None and jpm_val["graham_value"] is not None)

    model_cards = {
        "asset_light": [],
        "asset_heavy": [],
        "bank": ["NII", "NIM (%)", "ROA (%)", "Provision for Credit Losses"],
        "insurance": ["NII", "NIM (%)", "ROA (%)", "Premiums Earned",
                      "Policyholder Benefits & Claims"],
        "utility": ["OCF Yield (%)", "Interest Coverage (x)", "OCF / Total Debt"],
        "reit": ["FFO (TTM)", "AFFO (TTM)", "P/FFO", "P/AFFO", "AFFO Payout (%)",
                 "Net Debt / EBITDA"],
        "unclassified": [],
    }
    for model, expected in model_cards.items():
        labels = [label for label, _ in app.model_metric_cards({"capital_model": model})]
        check(f"UI: model cards {model}",
              set(expected) <= set(labels), str(labels))

    segment_analysis = app.load_segment_analysis("AVGO")
    check("Revenue deep dive: AVGO segment rows",
          bool(segment_analysis["rows"])
          and {"PRODUCT_SERVICE", "SEGMENT", "GEOGRAPHY"} <= set(segment_analysis["dimensions"]),
          str(segment_analysis["dimensions"]))
    auto_cards = app.load_product_showcase_cards("AVGO")
    check("Revenue deep dive: AUTO_SEC product cards",
          bool(auto_cards) and all(card.get("source") == "AUTO_SEC" for card in auto_cards)
          and all(card.get("linked_segment_name") for card in auto_cards),
          str(auto_cards[:2]))
    auto_kpis = app.load_segment_kpi_rows("AVGO")
    check("Revenue deep dive: AUTO_SEC RPO/operational KPIs",
          bool(auto_kpis) and any("Remaining Performance Obligation" in row["kpi_name"]
                                  for row in auto_kpis)
          and all(row.get("source") == "AUTO_SEC" for row in auto_kpis),
          str(auto_kpis[:2]))
    rpo_backlog_data = app.load_rpo_backlog_data("AVGO")
    rpo_metric = rpo_backlog_data["metrics"]["rpo"]
    check("Revenue deep dive: canonical RPO/Backlog separate history",
          rpo_metric.get("value") is not None
          and len(rpo_metric.get("history") or []) >= 2
          and "backlog" in rpo_backlog_data["metrics"]
          and rpo_metric.get("value") == 186_000_000_000.0,
          str({k: rpo_metric.get(k) for k in ("value", "yoy", "ratio")}))
    synthetic_facts_df = pd.DataFrame([
        {"concept": "us-gaap:RevenueRemainingPerformanceObligation",
         "numeric_value": 12_000_000_000, "is_dimensioned": False,
         "statement_type": "BalanceSheet", "currency": "USD",
         "period_end": "2026-08-02", "period_instant": None, "period_start": None,
         "fiscal_year": 2026, "fiscal_period": "Q3", "unit_ref": "USD"},
        {"concept": "us-gaap:OrderBacklog",
         "numeric_value": 7_500_000_000, "is_dimensioned": False,
         "statement_type": "Disclosures", "currency": "USD",
         "period_end": "2026-08-02", "period_instant": None, "period_start": None,
         "fiscal_year": 2026, "fiscal_period": "Q3", "unit_ref": "USD"},
    ])
    extracted_rpo_backlog = ingestor._facts_from_dataframe(
        synthetic_facts_df, "USD", "10-Q", "0001", date(2026, 9, 1), 1, "AVGO"
    )
    missing_rpo_backlog = ingestor._facts_from_dataframe(
        synthetic_facts_df.iloc[[0]].assign(concept="us-gaap:Revenues"),
        "USD", "10-Q", "0001", date(2026, 9, 1), 1, "AVGO",
    )
    check("SEC ingestion: RPO + Backlog distinct canonical metrics (no zero fabrication)",
          {(fact.line_item, fact.statement_type)
           for fact in extracted_rpo_backlog}
          == {("rpo", "BS"), ("backlog", "BS")}
          and all(fact.period_start_date is None and fact.period_end_date is not None
                  for fact in extracted_rpo_backlog)
          and sorted(float(fact.value) for fact in extracted_rpo_backlog
                     if fact.value is not None)
          == [7_500_000_000.0, 12_000_000_000.0]
          and missing_rpo_backlog == [],
          str([(f.line_item, f.value) for f in extracted_rpo_backlog]))
    modern_rpo_rows = []
    for fy, value in ((2022, 42_000_000_000), (2023, 48_000_000_000),
                      (2024, 55_000_000_000), (2025, 61_000_000_000)):
        modern_rpo_rows.append({
            "concept": "us-gaap:RevenueRemainingPerformanceObligation",
            "numeric_value": value, "is_dimensioned": False,
            "statement_type": "Disclosures", "currency": "USD",
            "period_end": f"{fy}-12-31", "period_instant": f"{fy}-12-31",
            "period_start": None, "fiscal_year": fy,
            "fiscal_period": "FY", "unit_ref": "USD",
        })
    modern_rpo_rows.append({
        "concept": "us-gaap:RevenueRemainingPerformanceObligationExpectedTimingOfSatisfactionPeriod1",
        "numeric_value": 12_000_000_000, "is_dimensioned": False,
        "statement_type": "Disclosures", "currency": "USD",
        "period_end": "2025-12-31", "period_instant": "2025-12-31",
        "period_start": None, "fiscal_year": 2025,
        "fiscal_period": "FY", "unit_ref": "USD",
    })
    modern_rpo_rows.append({
        "concept": "us-gaap:UnfilledCustomerOrders",
        "numeric_value": 3_500_000_000, "is_dimensioned": False,
        "statement_type": "Disclosures", "currency": "USD",
        "period_end": "2024-12-31", "period_instant": "2024-12-31",
        "period_start": None, "fiscal_year": 2024,
        "fiscal_period": "FY", "unit_ref": "USD",
    })
    modern_facts = ingestor._facts_from_dataframe(
        pd.DataFrame(modern_rpo_rows), "USD", "10-K", "000MOD", date(2026, 2, 1), 1, "TEST"
    )
    modern_rpo_years = sorted({
        fact.fiscal_year for fact in modern_facts
        if fact.line_item == "rpo" and fact.fiscal_year in (2022, 2023, 2024, 2025)
    })
    check("SEC XBRL: modern RPO / Backlog tags extracted across FY2022-2025",
          modern_rpo_years == [2022, 2023, 2024, 2025]
          and any(fact.line_item == "backlog" and float(fact.value or 0) == 3_500_000_000.0
                  for fact in modern_facts)
          and "RevenueRemainingPerformanceObligationExpectedTimingOfSatisfactionPeriod1"
              in ingestor.RPO_CONCEPT_TAGS
          and "UnfilledCustomerOrders" in ingestor.BACKLOG_CONCEPT_TAGS,
          str([(f.line_item, f.fiscal_year, f.value, f.source_tag) for f in modern_facts]))
    backlog_html = (
        "<html><body>"
        "<p>Item 1. Business. We design chips for cloud customers.</p>"
        "<p>Item 7. Management Discussion. Our total backlog was $5.2 billion at "
        "fiscal year end, reflecting strong demand.</p>"
        "<p>Note 3. Revenue. As of year end, remaining performance obligations "
        "were $9.4 billion, of which approximately 60% is expected to be "
        "recognized within twelve months.</p>"
        "<p>Item 1A. Risk Factors. Backlog is not a meaningful indicator of "
        "future revenue and may not convert to revenue.</p>"
        "</body></html>"
    )
    backlog_narrative = filing_text.extract_clean_narrative(backlog_html, "10-K")
    backlog_paragraphs = filing_text.extract_backlog_rpo_paragraphs(
        filing_text.strip_html_to_text(backlog_html)
    )
    check("Filing narrative: backlog / RPO paragraphs captured from MD&A + Revenue footnote",
          "$5.2 billion" in backlog_paragraphs
          and "$9.4 billion" in backlog_paragraphs
          and "not a meaningful indicator" in backlog_paragraphs
          and "Backlog / RPO disclosures" in backlog_narrative
          and "$5.2 billion" in backlog_narrative,
          backlog_paragraphs[:600])
    modern_categories = {
        "PRODUCT_SERVICE": ["Product", "Subscriptions and Services"],
        "SEGMENT": ["Semiconductor Solutions", "Infrastructure Software"],
    }
    prompt_with_backlog = product_summary.build_product_summary_prompt(
        "AVGO", "narrative text", modern_categories,
        form_type="10-K", backlog_rpo_text=backlog_paragraphs,
    )
    note_raw = (
        "<think>plan</think>```json\n"
        + json.dumps({
            "Product": ["ชิปสำหรับศูนย์ข้อมูล"],
            "Subscriptions and Services": ["ซอฟต์แวร์ virtualization"],
            "Semiconductor Solutions": ["ชิปและสวิตช์"],
            "Infrastructure Software": ["VMware Cloud Foundation"],
            "backlog_rpo_note": "บริษัทเปิดเผย Backlog 5.2 พันล้านดอลลาร์ และ RPO 9.4 พันล้านดอลลาร์ ณ สิ้นปีบัญชี",
        }, ensure_ascii=False)
        + "\n```"
    )
    parsed_note = product_summary.extract_backlog_rpo_note(note_raw)
    tagged_note = product_summary.extract_backlog_rpo_note(
        "### Product\n- ชิป\nbacklog_rpo_note: บริษัทระบุว่า backlog ไม่ใช่ตัวชี้วัดที่มีความหมายต่อรายได้ในอนาคต"
    )
    check("Product summary: backlog_rpo_note prompt + JSON/tagged extraction",
          "backlog_rpo_note" in prompt_with_backlog
          and "$5.2 billion" in prompt_with_backlog
          and "RPO" in parsed_note and "9.4" in parsed_note
          and "ไม่ใช่ตัวชี้วัดที่มีความหมาย" in tagged_note,
          str((parsed_note, tagged_note, prompt_with_backlog[-500:])))
    with tempfile.TemporaryDirectory() as tmp:
        note_cache = Path(tmp) / "note_cache.json"
        note_record = product_summary.save_cached_summary(
            "AVGO", "ACC-NOTE", {"Product": ["ชิป"]},
            filing_date="2025-12-18", form_type="10-K", model="qwen/qwen3.5-9b",
            categories={"PRODUCT_SERVICE": ["Product"]},
            backlog_rpo_note=parsed_note,
            backlog_rpo_points=[{
                "period_label": "FY2024", "amount": 4_860_000_000.0,
                "currency": "EUR", "metric_type": "backlog",
            }],
            path=note_cache,
        )
        loaded_note_record = product_summary.load_cached_summary(
            "AVGO", "ACC-NOTE", path=note_cache
        )
    check("Product summary cache persists backlog_rpo_note + backlog_rpo_points in same record",
          note_record.get("backlog_rpo_note") == parsed_note
          and loaded_note_record is not None
          and loaded_note_record.get("backlog_rpo_note") == parsed_note
          and isinstance(loaded_note_record.get("backlog_rpo_points"), list)
          and loaded_note_record["backlog_rpo_points"][0]["currency"] == "EUR"
          and len(loaded_note_record["backlog_rpo_points"]) == 1,
          str(note_record.get("backlog_rpo_note")))
    eur_narrative = (
        "Our total order backlog was €4.86 billion as of December 31, 2024, "
        "compared with €3.50 billion as of December 31, 2023. "
        "As of December 31, 2024, remaining performance obligations were $9.4 billion."
    )
    extracted_points = filing_text.extract_backlog_rpo_points(
        eur_narrative, reporting_currency="EUR"
    )
    backlog_2024 = next((point for point in extracted_points
                         if point["metric_type"] == "backlog"
                         and point["period_label"] == "FY2024"), None)
    rpo_2024 = next((point for point in extracted_points
                     if point["metric_type"] == "rpo"
                     and point["period_label"] == "FY2024"), None)
    check("Filing narrative: structured Backlog/RPO numeric points with currency + period",
          len(extracted_points) == 3
          and backlog_2024 is not None
          and abs(backlog_2024["amount"] - 4_860_000_000.0) < 1.0
          and backlog_2024["currency"] == "EUR"
          and rpo_2024 is not None
          and abs(rpo_2024["amount"] - 9_400_000_000.0) < 1.0
          and rpo_2024["currency"] == "USD",
          str(extracted_points))
    parsed_points_from_filing = product_summary._points_from_filing_data(
        {"narrative_text": "Order backlog was EUR 4.5 billion as of December 31, 2024.",
         "backlog_rpo_points": []},
        "ASML",
    )
    check("Product summary: structured backlog_rpo_points extracted from filing narrative",
          parsed_points_from_filing
          and parsed_points_from_filing[0]["metric_type"] == "backlog"
          and parsed_points_from_filing[0]["currency"] == "EUR"
          and abs(parsed_points_from_filing[0]["amount"] - 4_500_000_000.0) < 1.0,
          str(parsed_points_from_filing))
    narrative_mem = sqlite3.connect(":memory:")
    narrative_mem.row_factory = sqlite3.Row
    narrative_mem.executescript("""
        CREATE TABLE companies (ticker TEXT, reporting_currency TEXT);
        CREATE TABLE canonical_financials (
            ticker TEXT, line_item TEXT, period_end_date TEXT, period_type TEXT,
            fiscal_year INTEGER, fiscal_period TEXT, value_usd REAL,
            reporting_currency TEXT, source_tag TEXT, statement_type TEXT,
            fx_to_usd REAL
        );
        CREATE TABLE segment_kpis (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT, segment_name TEXT,
            kpi_name TEXT, unit TEXT, period_label TEXT, kpi_value REAL,
            source_note TEXT, source TEXT
        );
        INSERT INTO companies VALUES ('NAREUR', 'EUR');
        INSERT INTO canonical_financials VALUES
            ('NAREUR','rpo','2025-12-31','I',2025,'FY',50000000000.0,'EUR','RevenueRemainingPerformanceObligation','BS',1.10),
            ('NAREUR','revenue','2024-12-31','Y',2024,'FY',30000000000.0,'EUR','Revenues','IS',1.08);
    """)
    narrative_points_record = {
        "ticker": "NAREUR", "accession_number": "ACC-NARR",
        "backlog_rpo_points": [
            {"period_label": "FY2024", "amount": 4_860_000_000.0,
             "currency": "EUR", "metric_type": "backlog", "fiscal_year": 2024,
             "period_end": "2024-12-31"},
            {"period_label": "FY2024", "amount": 1_500_000_000.0,
             "currency": "EUR", "metric_type": "rpo", "fiscal_year": 2024,
             "period_end": "2024-12-31"},
            {"period_label": "FY2024", "amount": 9_999_000_000.0,
             "currency": "EUR", "metric_type": "backlog", "fiscal_year": 2024,
             "period_end": "2024-12-31"},
        ],
    }
    orig_narrative_get_conn = app.get_connection
    orig_narrative_record_loader = app.load_product_description_record
    app.get_connection = lambda: narrative_mem
    app.load_product_description_record = lambda ticker: narrative_points_record
    try:
        app.load_rpo_backlog_data.clear()
        narrative_rpo_data = app.load_rpo_backlog_data("NAREUR")
    finally:
        app.get_connection = orig_narrative_get_conn
        app.load_product_description_record = orig_narrative_record_loader
        narrative_mem.close()
        app.load_rpo_backlog_data.clear()
    narrative_rows = narrative_rpo_data.get("rows") or []
    narrative_backlog_rows = [r for r in narrative_rows
                              if r.get("line_item") == "backlog"]
    narrative_rpo_fy2024 = [r for r in narrative_rows
                            if r.get("line_item") == "rpo"
                            and r.get("period_label") == "FY2024"]
    narrative_rpo_2025 = [
        r for r in narrative_rows
        if r.get("line_item") == "rpo" and r.get("period_end_date") == "2025-12-31"
    ]
    check("Narrative Backlog/RPO: EUR -> USD via existing FX helper, XBRL kept, no duplicates",
          len(narrative_backlog_rows) == 1
          and abs(float(narrative_backlog_rows[0]["value_usd"]) - 4_860_000_000.0 * 1.08) < 1.0
          and narrative_backlog_rows[0]["source"] == "filing_narrative"
          and len(narrative_rpo_fy2024) == 1
          and abs(float(narrative_rpo_fy2024[0]["value_usd"]) - 1_500_000_000.0 * 1.08) < 1.0
          and len(narrative_rpo_2025) == 1
          and abs(float(narrative_rpo_2025[0]["value_usd"]) - 50_000_000_000.0) < 1.0
          and narrative_rpo_2025[0].get("source") != "filing_narrative"
          and abs(float(narrative_rpo_data["metrics"]["backlog"]["value"]) - 4_860_000_000.0 * 1.08) < 1.0,
          str(narrative_rows))
    chart_md, chart_cap, chart_info, chart_frames, chart_figs = [], [], [], [], []
    chart_fake_cols = mock.MagicMock()
    chart_fake_cols.__getitem__.side_effect = lambda idx: mock.MagicMock()
    with (
        mock.patch.object(app, "load_rpo_backlog_data",
                          return_value=narrative_rpo_data),
        mock.patch.object(app, "load_segment_kpi_rows", return_value=[]),
        mock.patch.object(app, "load_ticker_kpi_fx_map", return_value={}),
        mock.patch.object(app, "load_backlog_rpo_note", return_value=None),
        mock.patch.object(app.st, "markdown",
                          side_effect=lambda *a, **k: chart_md.append(" ".join(str(x) for x in a))),
        mock.patch.object(app.st, "caption",
                          side_effect=lambda *a, **k: chart_cap.append(" ".join(str(x) for x in a))),
        mock.patch.object(app.st, "info",
                          side_effect=lambda *a, **k: chart_info.append(" ".join(str(x) for x in a))),
        mock.patch.object(app.st, "dataframe",
                          side_effect=lambda frame, **k: chart_frames.append(frame)),
        mock.patch.object(app.st, "plotly_chart",
                          side_effect=lambda fig, **k: chart_figs.append(fig)),
        mock.patch.object(app.st, "columns", return_value=chart_fake_cols),
    ):
        app.render_segment_kpis("NAREUR", [], analysis=None)
    trace_names = [trace.name for fig in chart_figs for trace in fig.data]
    narrative_table = next(
        (frame for frame in chart_frames
         if "RPO (USD)" in frame.columns and "Order Backlog (USD)" in frame.columns),
        None,
    )
    check("Section 6 chart/table: distinct RPO + Order Backlog USD series and breakdown columns",
          "RPO (ASC 606)" in trace_names
          and "Order Backlog" in trace_names
          and narrative_table is not None
          and any(row.get("Period") == "FY2024"
                  and row.get("RPO (USD)") == "$1.62B"
                  and row.get("Order Backlog (USD)") == "$5.25B"
                  for _, row in narrative_table.iterrows()),
          str((trace_names, narrative_table.to_dict("records") if narrative_table is not None else None)))
    gaap_bridge_df = pd.DataFrame([
        {"concept": "us-gaap:NonoperatingIncomeExpense",
         "numeric_value": 455_000_000, "is_dimensioned": False,
         "statement_type": "IncomeStatement", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None,
         "period_start": "2024-11-04", "fiscal_year": 2025,
         "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:IncomeLossFromContinuingOperations",
         "numeric_value": 23_126_000_000, "is_dimensioned": False,
         "statement_type": "IncomeStatement", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None,
         "period_start": "2024-11-04", "fiscal_year": 2025,
         "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:IncomeLossFromDiscontinuedOperationsNetOfTax",
         "numeric_value": 125_000_000, "is_dimensioned": False,
         "statement_type": "IncomeStatement", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None,
         "period_start": "2024-11-04", "fiscal_year": 2025,
         "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:NetIncomeLossAttributableToNoncontrollingInterest",
         "numeric_value": 100_000, "is_dimensioned": False,
         "statement_type": "IncomeStatement", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None,
         "period_start": "2024-11-04", "fiscal_year": 2025,
         "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:PreferredStockDividendsIncomeStatementImpact",
         "numeric_value": 50_000, "is_dimensioned": False,
         "statement_type": "IncomeStatement", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None,
         "period_start": "2024-11-04", "fiscal_year": 2025,
         "fiscal_period": "FY", "unit_ref": "USD"},
    ])
    bridge_facts = ingestor._facts_from_dataframe(
        gaap_bridge_df, "USD", "10-K", "0001", date(2025, 12, 1), 1, "AVGO"
    )
    bridge_line_items = {fact.line_item for fact in bridge_facts}
    check("SEC ingestion: GAAP Net Income bridge 5 items extracted distinctly",
          {"net_investment_other_non_op", "net_income_continuing_ops",
           "discontinued_operations", "non_controlling_interest",
           "preferred_stock_distribution"} <= bridge_line_items
          and sum(1 for f in bridge_facts
                  if f.line_item == "net_investment_other_non_op") == 1
          and next(f.value for f in bridge_facts
                   if f.line_item == "net_investment_other_non_op") == 455_000_000.0,
          str(sorted(bridge_line_items)))
    bridge_a = app.load_net_income_bridge("AVGO", "annual", years=10)
    bridge_labels = [label for _key, label in app.GAAP_NET_INCOME_BRIDGE_ITEMS]
    check("GAAP Net Income bridge: 5-row template across fiscal periods (N/A allowed)",
          bridge_a["has_data"]
          and all(label in bridge_a["table"].index for label in bridge_labels)
          and len(bridge_a["table"].columns) >= 1
          and all(
              value == "N/A" or isinstance(value, str)
              for row in bridge_a["table"].values.tolist()
              for value in row
          ),
          str(bridge_a["table"].shape))
    ui_source = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
    check("GAAP Net Income bridge: rendered in งบการเงิน > งบกำไรขาดทุน",
          "load_net_income_bridge" in ui_source
          and "render_net_income_bridge" in ui_source
          and "รายการประกอบกำไรสุทธิ (GAAP Net Income Bridge)" in ui_source
          and 'statement_type == "IS"' in ui_source)
    supplemental_rows = [
        "Operating Expenses Subtotal", "Non-Operating Total",
        "Supplemental EBIT", "Total Unusual Items", "Normalized EBITDA",
        "Normalized Net Income", "Normalized Diluted EPS",
    ]
    supplemental_avgo = app.load_supplemental_non_gaap("AVGO", "annual", years=10)
    supplemental_source = (ROOT / "src" / "non_gaap_prototype.py").read_text(encoding="utf-8")
    calc_source = (ROOT / "src" / "calc_engine.py").read_text(encoding="utf-8")
    check("Supplemental & Non-GAAP: isolated 7-row table at bottom of IS tab",
          supplemental_avgo["has_data"]
          and all(label in supplemental_avgo["table"].index
                  for label in supplemental_rows)
          and len(supplemental_avgo["table"].columns) >= 1
          and "ข้อมูลเสริมและตัวเลขปรับปรุง (Supplemental & Non-GAAP)" in ui_source
          and "from src import non_gaap_prototype" in ui_source
          and "load_supplemental_non_gaap" in ui_source
          and "render_supplemental_non_gaap" in ui_source
          and "ไม่ถูกใช้ใน DCF / P/E / Graham" in ui_source
          and "render_net_income_bridge" in ui_source
          and ui_source.index("render_net_income_bridge(ticker, view=\"annual\"")
          < ui_source.index("render_supplemental_non_gaap(ticker, view=\"annual\"")
          and ui_source.index("render_net_income_bridge(ticker, view=\"quarterly\"")
          < ui_source.index("render_supplemental_non_gaap(ticker, view=\"quarterly\""),
          str(supplemental_avgo["table"].shape))
    period_header_html = app._period_section_header_html("งบรายไตรมาส (Quarterly)")
    check("Prominent period section header helper: 1.4rem bold + left accent card (R5.8 theme vars)",
          "งบรายไตรมาส (Quarterly)" in period_header_html
          and "font-size:1.4rem" in period_header_html
          and "font-weight:800" in period_header_html
          and any(form in period_header_html for form in (
              "var(--fin-period-text)", "#FFFFFF"))
          and any(form in period_header_html for form in (
              "border-left:5px solid var(--fin-accent)",
              "border-left:5px solid #38BDF8"))
          and any(form in period_header_html for form in (
              "var(--fin-period-from)", "rgba(15,23,42,0.96)")),
          period_header_html)
    check("_range_control: prominent header, right-aligned dropdown, quarterly divider",
          "def _period_section_header_html(" in ui_source
          and 'columns = st.columns([3, 1], vertical_alignment="center")' in ui_source
          and 'columns[0].markdown(\n        _period_section_header_html(label), unsafe_allow_html=True\n    )' in ui_source
          and 'if is_quarterly:\n        st.markdown("---")' in ui_source
          and 'columns[0].markdown(f"**{label}**")' not in ui_source,
          "_range_control styling missing")
    check("Supplemental & Non-GAAP: prototype never feeds valuation math",
          "non_gaap_prototype" not in calc_source
          and "non_gaap_prototype" not in (ROOT / "src" / "pdf_exporter.py").read_text(encoding="utf-8")
          and "supplemental_ebit" in supplemental_source
          and "normalized_ebitda" in supplemental_source
          and "0.0 if number is None" in supplemental_source,
          "isolation/null-safety check")
    bs_synth_df = pd.DataFrame([
        {"concept": "us-gaap:CommonStockSharesOutstanding",
         "numeric_value": 4_741_000_000, "is_dimensioned": False,
         "statement_type": "BalanceSheet", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None, "period_start": None,
         "fiscal_year": 2025, "fiscal_period": "FY", "unit_ref": "shares"},
        {"concept": "us-gaap:OperatingLeaseLiability",
         "numeric_value": 1_325_000_000, "is_dimensioned": False,
         "statement_type": "BalanceSheet", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None, "period_start": None,
         "fiscal_year": 2025, "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:Goodwill",
         "numeric_value": 97_801_000_000, "is_dimensioned": False,
         "statement_type": "BalanceSheet", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None, "period_start": None,
         "fiscal_year": 2025, "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:IntangibleAssetsNetExcludingGoodwill",
         "numeric_value": 32_273_000_000, "is_dimensioned": False,
         "statement_type": "BalanceSheet", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None, "period_start": None,
         "fiscal_year": 2025, "fiscal_period": "FY", "unit_ref": "USD"},
    ])
    bs_synth_facts = ingestor._facts_from_dataframe(
        bs_synth_df, "USD", "10-K", "0001", date(2025, 12, 1), 1, "AVGO"
    )
    bs_synth_by_item = {fact.line_item: fact for fact in bs_synth_facts}
    check("SEC ingestion: BS supplemental tags extract distinct canonical items",
          {"ordinary_shares_number", "operating_lease_liabilities",
           "goodwill", "intangible_assets"} <= set(bs_synth_by_item)
          and bs_synth_by_item["ordinary_shares_number"].value == 4_741_000_000.0
          and bs_synth_by_item["ordinary_shares_number"].unit_basis == "shares"
          and bs_synth_by_item["operating_lease_liabilities"].value == 1_325_000_000.0
          and bs_synth_by_item["intangible_assets"].value == 32_273_000_000.0,
          str(sorted(bs_synth_by_item)))
    bs_supp_rows = [
        "Tangible Book Value", "Working Capital",
        "Operating Lease Liabilities", "Ordinary Shares Number",
    ]
    bs_supp_avgo = app.load_balance_sheet_supplemental("AVGO", "annual", years=10)
    bs_supp_fy25 = (bs_supp_avgo.get("metrics_by_period") or {}).get("2025-11-02") or {}
    pair_source = ui_source[
        ui_source.index("def render_statement_pair("):
        ui_source.index("def format_enterprise_value(")
    ]
    check("Balance Sheet Supplemental: AVGO FY25 values + UI title/labels (annual)",
          bs_supp_avgo["has_data"]
          and all(label in bs_supp_avgo["table"].index for label in bs_supp_rows)
          and bs_supp_fy25.get("tangible_book_value") is not None
          and abs(bs_supp_fy25["tangible_book_value"] + 48_782_000_000.0) < 1.0
          and abs(bs_supp_fy25["working_capital"] - 13_059_000_000.0) < 1.0
          and abs(bs_supp_fy25["operating_lease_liabilities"] - 1_325_000_000.0) < 1.0
          and bs_supp_fy25.get("ordinary_shares_number") is not None
          and abs(bs_supp_fy25["ordinary_shares_number"] - 4_741_000_000.0) <= 5_000_000.0
          and bs_supp_avgo["table"].loc["Tangible Book Value"].iloc[-1] == "-$10.04B"
          and bs_supp_avgo["table"].loc["Working Capital"].iloc[-1] == "$44.22B"
          and bs_supp_avgo["table"].loc["Operating Lease Liabilities"].iloc[-1] == "$1.16B"
          and bs_supp_avgo["table"].loc["Ordinary Shares Number"].iloc[-1] == "4.78B"
          and "รายการประกอบงบดุล (Balance Sheet Supplemental)" in ui_source
          and "load_balance_sheet_supplemental" in ui_source
          and "render_balance_sheet_supplemental" in ui_source
          and 'render_balance_sheet_supplemental(ticker, view="annual"' in pair_source
          and 'render_balance_sheet_supplemental(ticker, view="quarterly"' in pair_source,
          str(bs_supp_fy25))
    bs_supp_qubt = app.load_balance_sheet_supplemental("QUBT", "annual", years=10)
    qubt_mbp = bs_supp_qubt.get("metrics_by_period") or {}
    check("BS Supplemental QUBT: FY23/FY24 shares จาก 10-K cover 88-91 วัน (non-accelerated)",
          qubt_mbp.get("2023-12-31", {}).get("ordinary_shares_number") is not None
          and qubt_mbp.get("2024-12-31", {}).get("ordinary_shares_number") is not None,
          {p: qubt_mbp.get(p, {}).get("ordinary_shares_number")
           for p in ("2023-12-31", "2024-12-31", "2025-12-31")})
    check("BS Supplemental QUBT: FY25 shares ยังตรง (cover 58 วัน)",
          qubt_mbp.get("2025-12-31", {}).get("ordinary_shares_number") is not None)

    bs_supp_solv = app.load_balance_sheet_supplemental("SOLV", "annual", years=10)
    solv_mbp = bs_supp_solv.get("metrics_by_period") or {}
    check("BS Supplemental SOLV: FY23 shares = N/A (10-Q cover ถูก form-filter ตัดแล้ว)",
          solv_mbp.get("2023-12-31", {}).get("ordinary_shares_number") is None,
          str(solv_mbp.get("2023-12-31")))

    bs_supp_q = app.load_balance_sheet_supplemental("AVGO", "quarterly", quarters=4)
    check("Balance Sheet Supplemental: quarterly view excludes FY snapshot (true quarters only)",
          bs_supp_q["has_data"]
          and all(label in bs_supp_q["table"].index for label in bs_supp_rows)
          and "2025-11-02" not in bs_supp_q["periods"]
          and "2026-02-01" in bs_supp_q["periods"]
          and bs_supp_q["metrics_by_period"]["2026-02-01"].get("tangible_book_value")
          is not None,
          str(bs_supp_q.get("periods")))
    cf_synth_df = pd.DataFrame([
        {"concept": "us-gaap:NetCashProvidedByUsedInOperatingActivities",
         "numeric_value": 27_537_000_000, "is_dimensioned": False,
         "statement_type": "CashFlowStatement", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None,
         "period_start": "2024-11-04", "fiscal_year": 2025,
         "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
         "numeric_value": 9_348_000_000, "is_dimensioned": False,
         "statement_type": "CashFlowStatement", "currency": "USD",
         "period_end": "2024-11-03", "period_instant": "2024-11-03",
         "period_start": None, "fiscal_year": 2024,
         "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
         "numeric_value": 16_178_000_000, "is_dimensioned": False,
         "statement_type": "CashFlowStatement", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": "2025-11-02",
         "period_start": None, "fiscal_year": 2025,
         "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect",
         "numeric_value": 6_830_000_000, "is_dimensioned": False,
         "statement_type": "CashFlowStatement", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None,
         "period_start": "2024-11-04", "fiscal_year": 2025,
         "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:IncomeTaxesPaidNet",
         "numeric_value": 2_589_000_000, "is_dimensioned": False,
         "statement_type": "CashFlowStatement", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None,
         "period_start": "2024-11-04", "fiscal_year": 2025,
         "fiscal_period": "FY", "unit_ref": "USD"},
        {"concept": "us-gaap:ProceedsFromIssuanceOfCommonStock",
         "numeric_value": 221_000_000, "is_dimensioned": False,
         "statement_type": "CashFlowStatement", "currency": "USD",
         "period_end": "2025-11-02", "period_instant": None,
         "period_start": "2024-11-04", "fiscal_year": 2025,
         "fiscal_period": "FY", "unit_ref": "USD"},
    ])
    cf_synth_facts = ingestor._facts_from_dataframe(
        cf_synth_df, "USD", "10-K", "0001", date(2025, 12, 1), 1, "AVGO"
    )
    cf_synth_by_item = {fact.line_item: fact for fact in cf_synth_facts}
    check("SEC ingestion: CF supplemental items + cash balances extracted",
          {"beginning_cash", "change_in_cash", "ending_cash",
           "income_tax_paid", "issuance_of_capital_stock"}
          <= set(cf_synth_by_item)
          and cf_synth_by_item["beginning_cash"].value == 9_348_000_000.0
          and cf_synth_by_item["ending_cash"].value == 16_178_000_000.0
          and cf_synth_by_item["change_in_cash"].value == 6_830_000_000.0
          and cf_synth_by_item["income_tax_paid"].value == 2_589_000_000.0
          and cf_synth_by_item["issuance_of_capital_stock"].value == 221_000_000.0
          and str(cf_synth_by_item["beginning_cash"].period_start_date) == "2024-11-04"
          and str(cf_synth_by_item["ending_cash"].period_end_date) == "2025-11-02",
          str({k: v.value for k, v in cf_synth_by_item.items()}))
    cf_supp_rows = [
        "Beginning Cash", "Change in Cash", "Ending Cash",
        "Income Tax Paid", "Interest Paid", "Issuance of Capital Stock",
        "Free Cash Flow to Firm (FCFF)",
    ]
    cf_supp_avgo = app.load_cash_flow_supplemental("AVGO", "annual", years=10)
    cf_supp_fy25 = (cf_supp_avgo.get("metrics_by_period") or {}).get("2025-11-02") or {}
    check("Cash Flow Supplemental: AVGO FY25 values + UI title/labels (annual)",
          cf_supp_avgo["has_data"]
          and all(label in cf_supp_avgo["table"].index for label in cf_supp_rows)
          and abs(cf_supp_fy25.get("beginning_cash", 0) - 9_348_000_000.0) < 1.0
          and abs(cf_supp_fy25.get("change_in_cash", 0) - 6_830_000_000.0) < 1.0
          and abs(cf_supp_fy25.get("ending_cash", 0) - 16_178_000_000.0) < 1.0
          and abs(cf_supp_fy25.get("income_tax_paid", 0) - 2_589_000_000.0) < 1.0
          and abs(cf_supp_fy25.get("interest_paid", 0) - 2_672_000_000.0) < 1.0
          and abs(cf_supp_fy25.get("issuance_of_capital_stock", 0) - 221_000_000.0) < 1.0
          and abs(cf_supp_fy25.get("fcff", 0) - 30_124_000_000.0) < 1.0
          and cf_supp_avgo["table"].loc["Beginning Cash"].iloc[-1] == "$16.18B"
          and cf_supp_avgo["table"].loc["Change in Cash"].iloc[-1] == "$12.45B"
          and cf_supp_avgo["table"].loc["Ending Cash"].iloc[-1] == "$28.62B"
          and cf_supp_avgo["table"].loc["Income Tax Paid"].iloc[-1] == "$2.54B"
          and cf_supp_avgo["table"].loc["Interest Paid"].iloc[-1] == "$2.66B"
          and cf_supp_avgo["table"].loc["Issuance of Capital Stock"].iloc[-1] == "$208.00M"
          and cf_supp_avgo["table"].loc["Free Cash Flow to Firm (FCFF)"].iloc[-1] == "$47.90B"
          and "รายการประกอบงบกระแสเงินสด (Cash Flow Supplemental)" in ui_source
          and "load_cash_flow_supplemental" in ui_source
          and "render_cash_flow_supplemental" in ui_source
          and 'render_cash_flow_supplemental(ticker, view="annual"' in pair_source
          and 'render_cash_flow_supplemental(ticker, view="quarterly"' in pair_source,
          str(cf_supp_fy25))
    cf_supp_q = app.load_cash_flow_supplemental("AVGO", "quarterly", quarters=4)
    check("Cash Flow Supplemental: quarterly view supported",
          cf_supp_q["has_data"]
          and all(label in cf_supp_q["table"].index for label in cf_supp_rows)
          and "2026-11-01" in cf_supp_q["periods"]
          and cf_supp_q["metrics_by_period"]["2026-11-01"].get("ending_cash")
          is not None,
          str(cf_supp_q.get("periods")))
    cf_supp_q12 = app.load_cash_flow_supplemental("AVGO", "quarterly", quarters=12)
    cf_q12_cols = list(cf_supp_q12["table"].columns)
    check("CF Supplemental: duplicates removed for AVGO quarterly 12Q (2024-02-04 (10-Q) once)",
          cf_supp_q12["has_data"]
          and cf_q12_cols.count("2024-02-04 (10-Q)") == 1
          and len(cf_q12_cols) == len(set(cf_q12_cols)),
          str(cf_q12_cols))
    duplicate_free_builders = {
        "IS quarterly 12Q": app.load_statement("AVGO", "IS", "quarterly", quarters=12),
        "BS quarterly 12Q": app.load_statement("AVGO", "BS", "quarterly", quarters=12),
        "CF quarterly 12Q": app.load_statement("AVGO", "CF", "quarterly", quarters=12),
        "Net Income Bridge quarterly 12Q": app.load_net_income_bridge("AVGO", "quarterly", quarters=12),
        "BS Supplemental quarterly 12Q": app.load_balance_sheet_supplemental("AVGO", "quarterly", quarters=12),
        "Non-GAAP quarterly 12Q": app.load_supplemental_non_gaap("AVGO", "quarterly", quarters=12),
    }
    check("All statement/supplemental builders: no duplicate period columns",
          all(
              data.get("table") is not None
              and data["table"].columns.is_unique
              for data in duplicate_free_builders.values()
          ),
          str({name: list(data["table"].columns)
               for name, data in duplicate_free_builders.items()}))
    dup_frame = pd.DataFrame(
        [["7.00", None], [None, "20.00"], ["old", "new"], ["-", "-"]],
        columns=["2024-02-04 (10-Q)", "2024-02-04 (10-Q)"],
    )
    merged_dup_frame = app._coalesce_duplicate_columns(dup_frame)
    check("_coalesce_duplicate_columns: unique headers + latest non-null with fallback",
          list(merged_dup_frame.columns) == ["2024-02-04 (10-Q)"]
          and merged_dup_frame["2024-02-04 (10-Q)"].tolist()
          == ["7.00", "20.00", "new", "-"],
          str(merged_dup_frame))
    mem4 = sqlite3.connect(":memory:")
    mem4.row_factory = sqlite3.Row
    mem4.executescript("""
        CREATE TABLE sec_filings (
            filing_id INTEGER, ticker TEXT, accession_number TEXT,
            form_type TEXT, filed_date TEXT
        );
        CREATE TABLE canonical_financials (
            ticker TEXT, filing_id INTEGER, statement_type TEXT,
            line_item TEXT, period_type TEXT, period_start_date TEXT,
            period_end_date TEXT, fiscal_year INTEGER, fiscal_period TEXT,
            value_usd REAL, filed_date TEXT
        );
    """)
    mem4.executemany(
        "INSERT INTO sec_filings VALUES (?,?,?,?,?)",
        [
            (1, "DUPCF", "0000000001-24-000001", "10-Q", "2024-03-14"),
            (2, "DUPCF", "0000000001-25-000002", "10-Q", "2025-03-12"),
        ],
    )
    mem4.executemany(
        "INSERT INTO canonical_financials VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("DUPCF", 1, "CF", "ocf", "Q", "2023-10-30", "2024-02-04", 2024, "Q1", 100.0, "2024-03-14"),
            ("DUPCF", 1, "CF", "capex", "Q", "2023-10-30", "2024-02-04", 2024, "Q1", 20.0, "2024-03-14"),
            ("DUPCF", 1, "CF", "issuance_of_capital_stock", "Q", "2023-10-30", "2024-02-04", 2024, "Q1", 5_000_000.0, "2024-03-14"),
            ("DUPCF", 1, "CF", "beginning_cash", "Q", "2023-10-30", "2024-02-04", 2024, "Q1", 70.0, "2024-03-14"),
            ("DUPCF", 1, "CF", "ending_cash", "Q", "2023-10-30", "2024-02-04", 2024, "Q1", 80.0, "2024-03-14"),
            ("DUPCF", 1, "IS", "interest_expense", "Q", "2023-10-30", "2024-02-04", 2024, "Q1", 10.0, "2024-03-14"),
            ("DUPCF", 1, "IS", "income_tax_expense", "Q", "2023-10-30", "2024-02-04", 2024, "Q1", 0.0, "2024-03-14"),
            ("DUPCF", 1, "IS", "pretax_income", "Q", "2023-10-30", "2024-02-04", 2024, "Q1", 100.0, "2024-03-14"),
            ("DUPCF", 2, "CF", "ocf", "Q", "2023-10-30", "2024-02-04", 2024, "FY", 120.0, "2025-03-12"),
            ("DUPCF", 2, "CF", "capex", "Q", "2023-10-30", "2024-02-04", 2024, "FY", 15.0, "2025-03-12"),
            ("DUPCF", 2, "CF", "beginning_cash", "Q", "2023-10-30", "2024-02-04", 2024, "FY", 75.0, "2025-03-12"),
            ("DUPCF", 2, "CF", "ending_cash", "Q", "2023-10-30", "2024-02-04", 2024, "FY", 90.0, "2025-03-12"),
            ("DUPCF", 2, "IS", "interest_expense", "Q", "2023-10-30", "2024-02-04", 2024, "FY", 10.0, "2025-03-12"),
            ("DUPCF", 2, "IS", "income_tax_expense", "Q", "2023-10-30", "2024-02-04", 2024, "FY", 0.0, "2025-03-12"),
            ("DUPCF", 2, "IS", "pretax_income", "Q", "2023-10-30", "2024-02-04", 2024, "FY", 100.0, "2025-03-12"),
        ],
    )
    orig_get_conn_dup = app.get_connection
    app.get_connection = lambda: mem4
    try:
        app.load_cash_flow_supplemental.clear()
        dup_cf_ui = app.load_cash_flow_supplemental("DUPCF", "quarterly", quarters=4)
    finally:
        app.get_connection = orig_get_conn_dup
        mem4.close()
        app.load_cash_flow_supplemental.clear()
    check("Cash Flow Supplemental: duplicate (period_end, form_type) coalesced in app loader",
          dup_cf_ui["has_data"]
          and list(dup_cf_ui["table"].columns) == ["2024-02-04 (10-Q)"]
          and abs(dup_cf_ui["metrics_by_period"]["2024-02-04"]["fcff"] - 115.0) < 1e-6
          and abs(dup_cf_ui["metrics_by_period"]["2024-02-04"]["issuance_of_capital_stock"] - 5_000_000.0) < 1e-6
          and abs(dup_cf_ui["metrics_by_period"]["2024-02-04"]["beginning_cash"] - 75.0) < 1e-6
          and abs(dup_cf_ui["metrics_by_period"]["2024-02-04"]["ending_cash"] - 90.0) < 1e-6
          and dup_cf_ui["table"].loc["Issuance of Capital Stock"].iloc[0] == "$5.00M",
          str(dup_cf_ui))
    for render_name in (
        "render_cash_flow_supplemental", "render_net_income_bridge",
        "render_balance_sheet_supplemental", "render_supplemental_non_gaap",
        "render_statement_pair",
    ):
        render_src = ui_source[
            ui_source.index(f"def {render_name}("):
            ui_source.index("\n\ndef ", ui_source.index(f"def {render_name}("))
        ]
        check(f"{render_name}: defensive duplicate-column guard before dataframe",
              'df = df.loc[:, ~df.columns.duplicated(keep="last")]' in render_src,
              "guard missing")
    asml_rpo_backlog = app.load_rpo_backlog_data("ASML")
    asml_rpo = asml_rpo_backlog["metrics"]["rpo"]
    expected_asml_usd = 46_500_000_000.0 * 1.1747292280197144
    check("Section 6 FX: ASML EUR RPO converted to USD (no adr_ratio division)",
          asml_rpo.get("value") is not None
          and abs(float(asml_rpo["value"]) - expected_asml_usd) < 1.0
          and float(asml_rpo["value"]) != 46_500_000_000.0
          and abs(float(asml_rpo["value"]) - expected_asml_usd / 1.0) < 1.0
          and asml_rpo.get("history") and len(asml_rpo["history"]) >= 2
          and asml_rpo_backlog["metrics"]["backlog"].get("value") is None,
          str(asml_rpo.get("value")))
    twd_fx_rates = {
        "reporting_currency": "TWD",
        "by_period_end": {"2025-12-31": 0.03125},
        "by_year": {2025: 0.03125},
        "latest": 0.03125,
    }
    twd_pivot = app.format_operational_kpis([
        {"ticker": "TSM", "segment_name": "Company-wide",
         "kpi_name": "OrderBacklog", "unit": "TWD",
         "period_label": "FY2025", "kpi_value": 1_000_000.0,
         "source_note": "AUTO_SEC:us-gaap:OrderBacklog | unit=TWD | period_end=2025-12-31"},
    ], twd_fx_rates)
    twd_row = twd_pivot[twd_pivot["ตัวชี้วัด (KPI)"].str.contains("Order Backlog", na=False)]
    check("Section 6 FX: TWD Order Backlog -> USD pivot (never divide by ADR ratio)",
          not twd_row.empty
          and str(twd_row.iloc[0]["หน่วย"]) == "USD"
          and abs(float(twd_row.iloc[0]["FY 2025"]) - 31_250.0) < 1e-6
          and abs(float(twd_row.iloc[0]["FY 2025"]) - 31_250.0 / 5.0) > 1.0,
          str(twd_row.to_dict("records")))
    mix_dimension = next(
        dim for dim in ("PRODUCT_SERVICE", "SEGMENT")
        if segment_analysis["revenue_mix"].get(dim, {}).get("rows")
    )
    mix_rows = segment_analysis["revenue_mix"][mix_dimension]["rows"]
    donut = app.build_revenue_mix_donut(mix_rows, mix_dimension)
    trace = donut.data[0]
    layout = donut.layout
    check("Revenue Mix donut: hole/text inside/percent",
          trace.hole == 0.45 and trace.textposition == "inside"
          and trace.textinfo == "percent",
          f"hole={trace.hole} position={trace.textposition} textinfo={trace.textinfo}")
    check("Revenue Mix donut: uniform text + legend below + height/margin",
          layout.uniformtext.minsize == 10 and layout.uniformtext.mode == "hide"
          and layout.legend.orientation == "h"
          and layout.legend.y == -0.1 and layout.legend.yanchor == "top"
          and layout.legend.x == 0.5 and layout.legend.xanchor == "center"
          and layout.height == 480 and layout.margin.t == 40
          and layout.margin.b == 140 and layout.margin.l == 20
          and layout.margin.r == 20,
          "layout mismatch")
    for dimension_key, dimension_label in (
        ("PRODUCT_SERVICE", "Product / Service"),
        ("SEGMENT", "Business Segments"),
    ):
        segment_values = app._segment_value_series(segment_analysis, dimension_key)
        captured_figures = []
        with mock.patch.object(app.st, "markdown"), \
                mock.patch.object(app.st, "info"), \
                mock.patch.object(app.st, "caption"), \
                mock.patch.object(
                    app.st, "plotly_chart",
                    side_effect=lambda fig, **kwargs: captured_figures.append(fig),
                ):
            app.render_dimension_structure(
                "AVGO", dimension_key, f"### {dimension_label}", "empty"
            )
        expected_periods = [str(period) for period in segment_values.index]
        expected_segments = [str(column) for column in segment_values.columns]
        revenue_fig = captured_figures[0] if captured_figures else None
        share_fig = captured_figures[1] if len(captured_figures) > 1 else None
        colors = [trace.marker.color for trace in revenue_fig.data] if revenue_fig else []
        check(f"{dimension_label}: grouped bar barmode=group by fiscal period chronological",
              len(captured_figures) == 2
              and revenue_fig.layout.barmode == "group"
              and share_fig.layout.barmode == "group"
              and [trace.name for trace in revenue_fig.data] == expected_segments
              and [trace.name for trace in share_fig.data] == expected_segments
              and list(revenue_fig.data[0].x) == expected_periods
              and expected_periods == sorted(expected_periods)
              and list(share_fig.data[0].x) == expected_periods
              and len(colors) == len(set(colors)) == len(expected_segments)
              and revenue_fig.layout.showlegend
              and share_fig.layout.showlegend
              and revenue_fig.layout.yaxis.title.text == "Revenue (USD Millions)"
              and revenue_fig.layout.xaxis.categoryorder == "array"
              and list(revenue_fig.layout.xaxis.categoryarray) == expected_periods,
              f"figs={len(captured_figures)} colors={colors} x={list(revenue_fig.data[0].x) if revenue_fig else None}")
        check(f"{dimension_label}: hover has USD Millions + % share of period total",
              revenue_fig is not None and share_fig is not None
              and all("USD Millions" in trace.hovertemplate
                      and "Share of Period Total" in trace.hovertemplate
                      and "%{customdata:.2f}%" in trace.hovertemplate
                      for trace in revenue_fig.data)
              and all("USD Millions" in trace.hovertemplate
                      and "Share of Period Total" in trace.hovertemplate
                      and "%{y:.2f}%" in trace.hovertemplate
                      for trace in share_fig.data)
              and revenue_fig.layout.yaxis.title.text == "Revenue (USD Millions)"
              and share_fig.layout.yaxis.title.text == "% Share of Period Total",
              str([trace.hovertemplate for trace in revenue_fig.data]) if revenue_fig else "missing")
    dimension_source = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
    dimension_func_source = dimension_source[
        dimension_source.index("def render_dimension_structure("):
        dimension_source.index("def build_geographic_choropleth(")
    ]
    check("Section 2/3 source: barmode=group (no stack) + grouped by fiscal period",
          dimension_func_source.count('barmode="group"') >= 2
          and 'barmode="stack"' not in dimension_func_source
          and 'categoryorder="array"' in dimension_func_source
          and "Revenue (USD Millions)" in dimension_func_source
          and "Share of Period Total" in dimension_func_source,
          "dimension chart source mismatch")
    geo_latest = segment_analysis.get("latest_fy", {}).get("GEOGRAPHY")
    geo_rows = [row for row in segment_analysis.get("geography", [])
                if row.get("period_end") == geo_latest]
    map_data = app.build_geographic_map_data(geo_rows)
    choropleth = app.build_geographic_choropleth(map_data)
    map_hover = list(choropleth.data[0].hovertext) if (
        choropleth is not None and choropleth.data
        and choropleth.data[0].hovertext is not None
    ) else []
    check("Geographic Mix: ISO-3 map + natural earth + hoverable SEC labels",
          choropleth is not None
          and choropleth.layout.geo.projection.type == "natural earth"
          and bool(choropleth.data) and len(choropleth.data[0].locations) > 0
          and len(map_hover) > 0 and all(label for label in map_hover),
          f"choropleth labels={len(map_hover)}")

    geo_synth_df = pd.DataFrame([
        {"concept": "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
         "numeric_value": 16_506_000_000, "is_dimensioned": True,
         "period_end": "2025-11-02", "fiscal_year": 2025, "fiscal_period": "FY",
         "dim_srt_StatementGeographicalAxis": "country:US"},
        {"concept": "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
         "numeric_value": 11_155_000_000, "is_dimensioned": True,
         "period_end": "2025-11-02", "fiscal_year": 2025, "fiscal_period": "FY",
         "dim_srt_StatementGeographicalAxis": "avgo:ChinaincludingHongKongMember"},
        {"concept": "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
         "numeric_value": 10_796_000_000, "is_dimensioned": True,
         "period_end": "2025-11-02", "fiscal_year": 2025, "fiscal_period": "FY",
         "dim_srt_StatementGeographicalAxis": "country:SG"},
        {"concept": "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
         "numeric_value": 18_979_000_000, "is_dimensioned": True,
         "period_end": "2025-11-02", "fiscal_year": 2025, "fiscal_period": "FY",
         "dim_srt_StatementGeographicalAxis": "avgo:AllOtherGeographiesMemberMember"},
        {"concept": "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
         "numeric_value": 18_939_000_000, "is_dimensioned": True,
         "period_end": "2025-11-02", "fiscal_year": 2025, "fiscal_period": "FY",
         "dim_srt_StatementGeographicalAxis": "srt:AmericasMember"},
        {"concept": "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
         "numeric_value": 35_896_000_000, "is_dimensioned": True,
         "period_end": "2025-11-02", "fiscal_year": 2025, "fiscal_period": "FY",
         "dim_srt_StatementGeographicalAxis": "srt:AsiaPacificMember"},
    ])
    geo_synth_rows = ingestor._segment_rows_from_dataframe(
        geo_synth_df, "AVGO", "10-K", date(2025, 11, 2), date(2025, 12, 18)
    )
    geo_synth_names = [row["segment_name"] for row in geo_synth_rows
                       if row["dimension_type"] == "GEOGRAPHY"]
    check("Geography extraction: StatementGeographicalAxis country-level preferred/clean names",
          geo_synth_rows
          and all(row["dimension_type"] == "GEOGRAPHY" for row in geo_synth_rows)
          and set(geo_synth_names) == {"United States", "China", "Singapore", "Other"}
          and "Americas" not in geo_synth_names
          and "Asia Pacific" not in geo_synth_names
          and {row["revenue"] for row in geo_synth_rows
               if row["segment_name"] == "United States"} == {16_506_000_000},
          str(geo_synth_rows))
    captured_geo_md, captured_geo_figs = [], []
    captured_geo_frames, captured_geo_info = [], []
    captured_geo_events = []
    def _capture_geo_plotly(fig, **kwargs):
        captured_geo_figs.append(fig)
        captured_geo_events.append(("plotly", fig))
    def _capture_geo_dataframe(frame, **kwargs):
        captured_geo_frames.append(frame)
        captured_geo_events.append(("dataframe", frame))
    with (
        mock.patch.object(
            app.st, "markdown",
            side_effect=lambda *a, **k: captured_geo_md.append(a)),
        mock.patch.object(
            app.st, "plotly_chart", side_effect=_capture_geo_plotly),
        mock.patch.object(
            app.st, "dataframe", side_effect=_capture_geo_dataframe),
        mock.patch.object(app.st, "caption"),
        mock.patch.object(
            app.st, "info",
            side_effect=lambda msg, **k: captured_geo_info.append(msg)),
    ):
        app.render_geographical_revenue("AVGO")
    geo_loaded = app.load_geographical_revenue("AVGO", years=5)
    geo_map_fig = captured_geo_figs[0] if len(captured_geo_figs) >= 1 else None
    geo_fig = captured_geo_figs[1] if len(captured_geo_figs) >= 2 else None
    geo_frame = captured_geo_frames[0] if captured_geo_frames else None
    geo_fig_colors = [trace.marker.color for trace in geo_fig.data] if geo_fig else []
    map_trace = geo_map_fig.data[0] if geo_map_fig is not None and geo_map_fig.data else None
    map_locations = set(map_trace.locations) if map_trace is not None else set()
    check("Section 4 order: World Choropleth Map -> Grouped Bar Chart -> Breakdown Table",
          len(captured_geo_figs) == 2
          and len(captured_geo_frames) == 1
          and len(captured_geo_events) >= 3
          and captured_geo_events[0][0] == "plotly"
          and captured_geo_events[1][0] == "plotly"
          and captured_geo_events[2][0] == "dataframe"
          and captured_geo_events[0][1] is geo_map_fig
          and captured_geo_events[1][1] is geo_fig
          and captured_geo_events[2][1] is geo_frame,
          str([(kind, type(obj).__name__) for kind, obj in captured_geo_events]))
    check("Section 4 World Map: choropleth maps USA/CHN/SGP/TWN, skips Other, hover Country/Revenue/Share",
          map_trace is not None
          and getattr(map_trace, "type", None) == "choropleth"
          and {"USA", "CHN", "SGP", "TWN"} <= map_locations
          and geo_map_fig.layout.geo.projection.type == "natural earth"
          and "Country:" in map_trace.hovertemplate
          and "Revenue ($M):" in map_trace.hovertemplate
          and "Share (%):" in map_trace.hovertemplate,
          str((map_locations, getattr(map_trace, "hovertemplate", None))))
    check("Section 4 Geographical Revenue: grouped bar chart barmode=group USD Millions",
          len(captured_geo_figs) == 2
          and any("### 4. โครงสร้างรายได้แยกตามภูมิภาค (Geographical Revenue)" in str(arg)
                  for args in captured_geo_md for arg in args)
          and geo_fig is not None
          and geo_fig.layout.barmode == "group"
          and [trace.name for trace in geo_fig.data] == geo_loaded["regions"]
          and list(geo_fig.data[0].x) == geo_loaded["periods"]
          and geo_loaded["periods"] == sorted(geo_loaded["periods"])
          and geo_fig.layout.yaxis.title.text == "Revenue (USD Millions)"
          and geo_fig.layout.xaxis.categoryorder == "array"
          and geo_fig.layout.showlegend
          and len(geo_fig_colors) == len(set(geo_fig_colors)) == len(geo_loaded["regions"])
          and all("USD Millions" in trace.hovertemplate
                  and "Share of Period Total" in trace.hovertemplate
                  for trace in geo_fig.data),
          str([trace.name for trace in geo_fig.data]) if geo_fig else "missing")
    check("Section 4 Geographical Revenue: breakdown table USD Millions + latest mix + YoY + N/A",
          geo_frame is not None
          and {"ภูมิภาค / ประเทศ", "Revenue (USD Millions)", "Latest % Mix", "YoY (%)"}
          <= set(geo_frame.columns)
          and any(str(col).startswith("FY ") for col in geo_frame.columns)
          and any(row["ภูมิภาค / ประเทศ"] == "Taiwan"
                  and row["Revenue (USD Millions)"] == "25,793.00"
                  and row["Latest % Mix"] == "24.21%"
                  and row["YoY (%)"] == "299.83%"
                  for row in geo_frame.to_dict("records"))
          and any(row["ภูมิภาค / ประเทศ"] == "Singapore" and row["YoY (%)"] == "102.81%"
                  for row in geo_frame.to_dict("records")),
          str(geo_frame.to_dict("records")[:2]) if geo_frame is not None else "missing")
    broad_geo_data = {
        "has_data": True, "periods": ["2024-12-31", "2025-12-31"],
        "latest_period": "2025-12-31", "regions": ["EMEA", "Other"],
        "rows": [
            {"segment_name": "EMEA", "latest_revenue_usd_millions": 500.0,
             "latest_share_pct": 50.0, "yoy_pct": 10.0,
             "values_usd_millions": {"2024-12-31": 450.0, "2025-12-31": 500.0}},
            {"segment_name": "Other", "latest_revenue_usd_millions": 500.0,
             "latest_share_pct": 50.0, "yoy_pct": None,
             "values_usd_millions": {"2024-12-31": None, "2025-12-31": 500.0}},
        ],
        "values_usd_millions": pd.DataFrame(
            {"EMEA": [450.0, 500.0], "Other": [None, 500.0]},
            index=["2024-12-31", "2025-12-31"],
        ),
        "adjustments_eliminations": [],
    }
    broad_figs, broad_captions = [], []
    with (
        mock.patch.object(app, "load_geographical_revenue", return_value=broad_geo_data),
        mock.patch.object(app.st, "markdown"),
        mock.patch.object(
            app.st, "plotly_chart",
            side_effect=lambda fig, **k: broad_figs.append(fig)),
        mock.patch.object(app.st, "dataframe"),
        mock.patch.object(
            app.st, "caption",
            side_effect=lambda *a, **k: broad_captions.append(a)),
        mock.patch.object(app.st, "info"),
    ):
        app.render_geographical_revenue("BROAD")
    check("Section 4 World Map: broad regions/Other -> compact note, bar chart still renders",
          len(broad_figs) == 1
          and broad_figs[0].layout.barmode == "group"
          and any("ไม่พบประเทศที่แมปบนแผนที่ได้" in str(msg)
                  for args in broad_captions for msg in args),
          str(broad_captions))
    fallback_info, fallback_figs, fallback_frames = [], [], []
    with (
        mock.patch.object(app.st, "markdown"),
        mock.patch.object(app.st, "caption"),
        mock.patch.object(
            app.st, "plotly_chart",
            side_effect=lambda fig, **k: fallback_figs.append(fig)),
        mock.patch.object(
            app.st, "dataframe",
            side_effect=lambda frame, **k: fallback_frames.append(frame)),
        mock.patch.object(
            app.st, "info",
            side_effect=lambda msg, **k: fallback_info.append(msg)),
    ):
        app.render_geographical_revenue("MCD")
    check("Section 4 Geographical Revenue: clean fallback when no geo breakdown",
          bool(fallback_info) and not fallback_figs and not fallback_frames
          and any("SEC ไม่ได้เปิดเผยข้อมูล Geographical Revenue" in str(msg)
                  for msg in fallback_info),
          str(fallback_info))
    seg_oi_synth_df = pd.DataFrame([
        {"concept": "us-gaap:OperatingIncomeLoss",
         "numeric_value": 21_232_000_000, "is_dimensioned": True,
         "period_end": "2025-11-02", "fiscal_year": 2025, "fiscal_period": "FY",
         "dim_us-gaap_StatementBusinessSegmentsAxis": "us-gaap:SemiconductorSolutionsMember"},
        {"concept": "us-gaap:OperatingIncomeLoss",
         "numeric_value": 20_765_000_000, "is_dimensioned": True,
         "period_end": "2025-11-02", "fiscal_year": 2025, "fiscal_period": "FY",
         "dim_us-gaap_StatementBusinessSegmentsAxis": "us-gaap:InfrastructureSoftwareMember"},
        {"concept": "us-gaap:OperatingIncomeLoss",
         "numeric_value": -12_345_000_000, "is_dimensioned": True,
         "period_end": "2025-11-02", "fiscal_year": 2025, "fiscal_period": "FY",
         "dim_us-gaap_StatementBusinessSegmentsAxis": "us-gaap:UnallocatedExpensesMember"},
    ])
    seg_oi_synth_rows = ingestor._segment_rows_from_dataframe(
        seg_oi_synth_df, "AVGO", "10-K", date(2025, 11, 2), date(2025, 12, 18)
    )
    seg_oi_by_name = {row["segment_name"]: row for row in seg_oi_synth_rows
                      if row["dimension_type"] == "SEGMENT"}
    check("Segment Operating Income extraction: OperatingIncomeLoss under BusinessSegmentsAxis",
          set(seg_oi_by_name) == {"Semiconductor Solutions", "Infrastructure Software",
                                  "Unallocated Expenses"}
          and seg_oi_by_name["Semiconductor Solutions"]["operating_income"] == 21_232_000_000
          and seg_oi_by_name["Infrastructure Software"]["operating_income"] == 20_765_000_000
          and seg_oi_by_name["Unallocated Expenses"]["operating_income"] == -12_345_000_000
          and all(row["source_tag"] == "OperatingIncomeLoss"
                  for row in seg_oi_by_name.values()),
          str(seg_oi_by_name))
    captured_seg_md, captured_seg_figs = [], []
    captured_seg_frames = []
    with (
        mock.patch.object(
            app.st, "markdown",
            side_effect=lambda *a, **k: captured_seg_md.append(a)),
        mock.patch.object(
            app.st, "plotly_chart",
            side_effect=lambda fig, **k: captured_seg_figs.append(fig)),
        mock.patch.object(
            app.st, "dataframe",
            side_effect=lambda frame, **k: captured_seg_frames.append(frame)),
        mock.patch.object(app.st, "caption"),
        mock.patch.object(app.st, "info"),
    ):
        app.render_segment_operating_margin("AVGO")
    seg_loaded = app.load_segment_operating_margin("AVGO", years=5)
    seg_fig = captured_seg_figs[0] if captured_seg_figs else None
    seg_frame = captured_seg_frames[0] if captured_seg_frames else None
    expected_seg_colors = app._dimension_bar_colors(seg_loaded["segments"])
    check("Segment Operating Income & Margin: grouped bar barmode=group with matching palette/hover",
          len(captured_seg_figs) == 1
          and any("กำไรจากการดำเนินงานและมาร์จิ้นแยกตามสายธุรกิจ (Segment Operating Income & Margin)"
                  in str(arg) for args in captured_seg_md for arg in args)
          and seg_fig is not None
          and seg_fig.layout.barmode == "group"
          and [trace.name for trace in seg_fig.data] == seg_loaded["segments"]
          and list(seg_fig.data[0].x) == seg_loaded["periods"]
          and seg_loaded["periods"] == sorted(seg_loaded["periods"])
          and seg_fig.layout.yaxis.title.text == "Operating Margin (%)"
          and seg_fig.layout.xaxis.categoryorder == "array"
          and seg_fig.layout.showlegend
          and all(trace.marker.color == expected_seg_colors[trace.name]
                  for trace in seg_fig.data)
          and all("Operating Margin (%)" in trace.hovertemplate
                  and "Operating Income ($M)" in trace.hovertemplate
                  for trace in seg_fig.data),
          str([trace.name for trace in seg_fig.data]) if seg_fig else "missing")
    seg_records = seg_frame.to_dict("records") if seg_frame is not None else []
    check("Segment Operating Income & Margin table: historical annual USD Millions + Margin + N/A",
          seg_frame is not None
          and {"กลุ่มธุรกิจ / Segment", "Fiscal Period",
               "Segment Operating Income (USD Millions)", "Operating Margin (%)"}
          <= set(seg_frame.columns)
          and any(row["กลุ่มธุรกิจ / Segment"] == "Semiconductor Solutions"
                  and row["Fiscal Period"] == "FY 2025"
                  and row["Segment Operating Income (USD Millions)"] == "21,232.00"
                  and row["Operating Margin (%)"] == "57.60%"
                  for row in seg_records)
          and any(row["กลุ่มธุรกิจ / Segment"] == "Infrastructure Software"
                  and row["Fiscal Period"] == "FY 2025"
                  and row["Segment Operating Income (USD Millions)"] == "20,765.00"
                  and row["Operating Margin (%)"] == "76.82%"
                  for row in seg_records)
          and not any(row["กลุ่มธุรกิจ / Segment"] == "Unallocated Expenses"
                      for row in seg_records),
          str(seg_records[:2]))
    seg_fallback_info, seg_fallback_figs, seg_fallback_frames = [], [], []
    with (
        mock.patch.object(app.st, "markdown"),
        mock.patch.object(app.st, "caption"),
        mock.patch.object(
            app.st, "plotly_chart",
            side_effect=lambda fig, **k: seg_fallback_figs.append(fig)),
        mock.patch.object(
            app.st, "dataframe",
            side_effect=lambda frame, **k: seg_fallback_frames.append(frame)),
        mock.patch.object(
            app.st, "info",
            side_effect=lambda msg, **k: seg_fallback_info.append(msg)),
    ):
        app.render_segment_operating_margin("ASML")
    check("Segment Operating Income & Margin: clean fallback when OI undisclosed",
          bool(seg_fallback_info) and not seg_fallback_figs
          and not seg_fallback_frames
          and any("Segment Operating Income" in str(msg)
                  for msg in seg_fallback_info),
          str(seg_fallback_info))
    na_seg_data = {
        "has_data": True, "segments": ["Alpha"],
        "periods": ["2024-12-31", "2025-12-31"], "latest_period": "2025-12-31",
        "rows": [{
            "segment_name": "Alpha",
            "values_operating_income_usd_millions": {"2024-12-31": 100.0, "2025-12-31": None},
            "values_operating_margin_pct": {"2024-12-31": 20.0, "2025-12-31": None},
        }],
        "values_operating_income": pd.DataFrame({"Alpha": [100.0, None]},
                                                index=["2024-12-31", "2025-12-31"]),
        "values_operating_margin": pd.DataFrame({"Alpha": [20.0, None]},
                                                index=["2024-12-31", "2025-12-31"]),
        "adjustments_eliminations": [],
    }
    na_frames = []
    with (
        mock.patch.object(app, "load_segment_operating_margin", return_value=na_seg_data),
        mock.patch.object(app.st, "markdown"),
        mock.patch.object(app.st, "caption"),
        mock.patch.object(app.st, "plotly_chart"),
        mock.patch.object(
            app.st, "dataframe",
            side_effect=lambda frame, **k: na_frames.append(frame)),
    ):
        app.render_segment_operating_margin("NA_TICKER")
    na_rows = na_frames[0].to_dict("records") if na_frames else []
    check("Segment Operating Income & Margin: null-safe N/A rows",
          any(row["Fiscal Period"] == "FY 2025"
              and row["Segment Operating Income (USD Millions)"] == "N/A"
              and row["Operating Margin (%)"] == "N/A" for row in na_rows),
          str(na_rows))

    sample_10k_html = """
    <html><body>
      <div>Table of Contents</div>
      <h2>Item 1. Business</h2>
      <p>Broadcom designs semiconductor chips and infrastructure software.
         <ix:nonfraction name="us-gaap:Revenue">999999</ix:nonfraction>
         Our product families include Hyperion AI accelerators, Tomahawk
         Ethernet switches and VMware Cloud Foundation software.</p>
      <table><tr><td>TABLE_ONLY_REVENUE 888888</td></tr></table>
      <p>Forward-Looking Statements: legal boilerplate forward looking text.</p>
      <h2>Item 1A. Risk Factors</h2><p>RISK_SECTION_TEXT sh</p>
      <h2>Item 8. Financial Statements</h2>
      <h2>Note 12. Segment Information</h2>
      <p>Semiconductor Solutions supplies custom accelerators and switches.
         Infrastructure Software supplies VMware Cloud Foundation and
         mainframe software.</p>
      <table><tr><td>SEGMENT_TABLE_ONLY 777777</td></tr></table>
      <h2>Note 13. Subsequent Events</h2><p>SUBSEQUENT_NOTE_TEXT</p>
    </body></html>
    """
    clean_10k = filing_text.extract_clean_narrative(sample_10k_html, "10-K")
    check("Filing text 10-K: Item 1 Business + Segment footnote, tables/ix/boilerplate stripped",
          "Broadcom designs semiconductor chips" in clean_10k
          and "Hyperion AI accelerators" in clean_10k
          and "Note 12. Segment Information" in clean_10k
          and "VMware Cloud Foundation" in clean_10k
          and "TABLE_ONLY_REVENUE" not in clean_10k
          and "SEGMENT_TABLE_ONLY" not in clean_10k
          and "999999" not in clean_10k
          and "Forward-Looking Statements" not in clean_10k
          and "RISK_SECTION_TEXT" not in clean_10k
          and "SUBSEQUENT_NOTE_TEXT" not in clean_10k
          and "Table of Contents" not in clean_10k
          and "\t" not in clean_10k
          and len(clean_10k) <= filing_text.MAX_NARRATIVE_CHARS,
          clean_10k[:500])
    sample_20f_html = """
    <html><body><h2>Item 4. Information on the Company</h2>
      <p>ASML designs lithography systems for semiconductor manufacturing.</p>
      <table><tr><td>TWENTYF_TABLE_ONLY</td></tr></table>
      <p>Available Information: legal boilerplate.</p>
      <h2>Item 4A. Risk Factors</h2><p>TWENTYF_RISK_TEXT</p>
      <h2>Note 4. Segment Information</h2><p>EUV systems and DUV systems.</p>
    </body></html>
    """
    clean_20f = filing_text.extract_clean_narrative(sample_20f_html, "20-F")
    check("Filing text 20-F: Item 4 Information on the Company + footnote, stripped/capped",
          "ASML designs lithography systems" in clean_20f
          and "Note 4. Segment Information" in clean_20f
          and "EUV systems and DUV systems" in clean_20f
          and "TWENTYF_TABLE_ONLY" not in clean_20f
          and "Available Information" not in clean_20f
          and "TWENTYF_RISK_TEXT" not in clean_20f
          and len(clean_20f) <= filing_text.MAX_NARRATIVE_CHARS
          and "  " not in clean_20f,
          clean_20f[:400])
    long_narrative = filing_text.cap_narrative_text(
        ("Sentence about products. " * 1200), filing_text.MAX_NARRATIVE_CHARS
    )
    check("Filing text cap 16,000 chars cleanly",
          filing_text.MAX_NARRATIVE_CHARS == 16_000
          and 0 < len(long_narrative) <= 16_000
          and not long_narrative.endswith("produc")
          and long_narrative.startswith("Sentence about products."),
          f"len={len(long_narrative)}")
    class FakeFiling:
        def __init__(self, accession, filed, html, period=None, form="10-K"):
            self.accession_no = accession
            self.filing_date = filed
            self.period_of_report = period or date(2025, 11, 2)
            self.html_value = html
            self.form = form
        def html(self):
            return self.html_value
    class FakeCompany:
        def __init__(self, ticker):
            self.ticker = ticker
        def get_filings(self, form=None):
            if self.ticker == "ASML":
                return [
                    FakeFiling("000ASML-OLD", date(2024, 3, 1), sample_20f_html,
                               date(2024, 12, 31), "20-F"),
                    FakeFiling("000ASML-NEW", date(2025, 3, 5), sample_20f_html,
                               date(2025, 12, 31), "20-F"),
                ]
            return [
                FakeFiling("000AVGO-NEW", date(2025, 12, 18), sample_10k_html,
                           date(2025, 11, 2), "10-K"),
                FakeFiling("000AVGO-OLD", date(2024, 12, 20), sample_10k_html,
                           date(2024, 11, 3), "10-K"),
            ]
    meta_conn = sqlite3.connect(":memory:")
    meta_conn.row_factory = sqlite3.Row
    meta_conn.executescript("""
        CREATE TABLE companies (ticker TEXT, security_type TEXT);
        CREATE TABLE sec_filings (
            ticker TEXT, form_type TEXT, accession_number TEXT,
            filed_date TEXT, period_end_date TEXT
        );
        INSERT INTO companies VALUES ('AVGO', 'US');
        INSERT INTO companies VALUES ('ASML', 'ADR');
        INSERT INTO sec_filings VALUES
            ('AVGO', '10-K', '000AVGO-NEW', '2025-12-18', '2025-11-02'),
            ('AVGO', '10-K', '000AVGO-OLD', '2024-12-20', '2024-11-03'),
            ('ASML', '20-F', '000ASML-NEW', '2025-03-05', '2025-12-31');
    """)
    avgo_form = filing_text.annual_form_type_for_ticker("AVGO", meta_conn)
    asml_form = filing_text.annual_form_type_for_ticker("ASML", meta_conn)
    avgo_meta = filing_text.get_latest_annual_filing_metadata("AVGO", meta_conn)
    fetched_avgo = filing_text.fetch_latest_annual_filing(
        "AVGO", conn=meta_conn, company_factory=FakeCompany
    )
    fetched_asml = filing_text.fetch_latest_annual_filing(
        "ASML", conn=meta_conn, company_factory=FakeCompany
    )
    meta_conn.close()
    check("Filing fetch: 10-K US / 20-F ADR, latest filing picked, mocked edgartools HTML",
          avgo_form == "10-K" and asml_form == "20-F"
          and avgo_meta["accession_number"] == "000AVGO-NEW"
          and avgo_meta["form_type"] == "10-K"
          and fetched_avgo["form_type"] == "10-K"
          and fetched_avgo["accession_number"] == "000AVGO-NEW"
          and fetched_avgo["filing_date"] == "2025-12-18"
          and "Hyperion AI accelerators" in fetched_avgo["narrative_text"]
          and fetched_asml["form_type"] == "20-F"
          and fetched_asml["accession_number"] == "000ASML-NEW"
          and "ASML designs lithography systems" in fetched_asml["narrative_text"],
          str((avgo_form, asml_form, avgo_meta, fetched_avgo.get("accession_number"),
               fetched_asml.get("form_type"))))
    cat_conn = sqlite3.connect(":memory:")
    cat_conn.row_factory = sqlite3.Row
    cat_conn.executescript("""
        CREATE TABLE revenue_segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT, fiscal_year INTEGER,
            period_end TEXT, period_type TEXT, dimension_type TEXT,
            segment_name TEXT, revenue REAL, source_tag TEXT
        );
        INSERT INTO revenue_segments
            (ticker, fiscal_year, period_end, period_type, dimension_type, segment_name, revenue)
        VALUES
            ('AVGO', 2025, '2025-11-02', 'FY', 'PRODUCT_SERVICE', 'Hyperion', 12000),
            ('AVGO', 2025, '2025-11-02', 'FY', 'PRODUCT_SERVICE', 'Tomahawk', 8000),
            ('AVGO', 2025, '2025-11-02', 'FY', 'SEGMENT', 'Semiconductor Solutions', 36000),
            ('AVGO', 2025, '2025-11-02', 'FY', 'SEGMENT', 'Infrastructure Software', 27000),
            ('AVGO', 2025, '2025-11-02', 'FY', 'SEGMENT', 'Total Segments', 63000);
    """)
    categories = product_summary.get_revenue_segment_categories("AVGO", conn=cat_conn)
    cat_conn.close()
    check("Product summary categories: exact Product/Service & Segment names from revenue_segments",
          categories["PRODUCT_SERVICE"] == ["Hyperion", "Tomahawk"]
          and categories["SEGMENT"] == ["Semiconductor Solutions", "Infrastructure Software"],
          str(categories))
    cat_filter_conn = sqlite3.connect(":memory:")
    cat_filter_conn.row_factory = sqlite3.Row
    cat_filter_conn.executescript("""
        CREATE TABLE revenue_segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT, fiscal_year INTEGER,
            period_end TEXT, period_type TEXT, dimension_type TEXT,
            segment_name TEXT, revenue REAL, source_tag TEXT
        );
        INSERT INTO revenue_segments
            (ticker, fiscal_year, period_end, period_type, dimension_type, segment_name, revenue)
        VALUES
            ('TEST', 2024, '2024-12-31', 'FY', 'PRODUCT_SERVICE', 'Legacy Product', 999),
            ('TEST', 2025, '2025-12-31', 'FY', 'PRODUCT_SERVICE', 'Core Product', 1000),
            ('TEST', 2025, '2025-12-31', 'FY', 'PRODUCT_SERVICE', 'Subscriptions and Services', 500),
            ('TEST', 2025, '2025-12-31', 'FY', 'PRODUCT_SERVICE', 'Intercompany Revenue', 100),
            ('TEST', 2025, '2025-12-31', 'FY', 'PRODUCT_SERVICE', 'Core Product and Subscriptions and Services', 1500),
            ('TEST', 2025, '2025-12-31', 'FY', 'PRODUCT_SERVICE', 'Discontinued Old Product', 0),
            ('TEST', 2024, '2024-12-31', 'FY', 'SEGMENT', 'Old Segment', 200),
            ('TEST', 2025, '2025-12-31', 'FY', 'SEGMENT', 'Alpha', 800),
            ('TEST', 2025, '2025-12-31', 'FY', 'SEGMENT', 'Beta', 400),
            ('TEST', 2025, '2025-12-31', 'FY', 'SEGMENT', 'Alpha and Beta', 1200),
            ('TEST', 2025, '2025-12-31', 'FY', 'SEGMENT', 'Unallocated Expenses', -50),
            ('TEST', 2025, '2025-12-31', 'FY', 'SEGMENT', 'Eliminations', -20);
    """)
    filtered_categories = product_summary.get_revenue_segment_categories(
        "TEST", conn=cat_filter_conn
    )
    cat_filter_conn.close()
    check("Product summary filter: only active latest-FY operating categories (no noise/stale/combined)",
          filtered_categories["PRODUCT_SERVICE"] == ["Core Product", "Subscriptions and Services"]
          and filtered_categories["SEGMENT"] == ["Alpha", "Beta"]
          and "Intercompany Revenue" not in str(filtered_categories)
          and "Unallocated Expenses" not in str(filtered_categories)
          and "Eliminations" not in str(filtered_categories)
          and "Legacy Product" not in str(filtered_categories)
          and "Old Segment" not in str(filtered_categories)
          and "Core Product and Subscriptions and Services" not in str(filtered_categories)
          and "Alpha and Beta" not in str(filtered_categories),
          str(filtered_categories))
    real_cat_conn = app.get_connection()
    try:
        real_categories = product_summary.get_revenue_segment_categories(
            "AVGO", conn=real_cat_conn
        )
    finally:
        real_cat_conn.close()
    check("Product summary filter AVGO: Product/Subscriptions + Semiconductor/Infrastructure active",
          real_categories["PRODUCT_SERVICE"] == ["Product", "Subscriptions and Services"]
          and real_categories["SEGMENT"] == ["Semiconductor Solutions", "Infrastructure Software"],
          str(real_categories))
    software_prompt = product_summary.build_product_summary_prompt(
        "AVGO", "Broadcom narrative", categories, form_type="10-K"
    )
    check("Product summary prompt: software/subscription categories strictly software/services",
          "Subscriptions and Services" in software_prompt
          and "Infrastructure Software" in software_prompt
          and "VMware" in software_prompt
          and "Symantec" in software_prompt
          and "mainframe" in software_prompt
          and "virtualization" in software_prompt
          and "ห้ามปน" in software_prompt,
          software_prompt[-900:])
    think_payload = (
        "<think>internal reasoning should be stripped</think>\n```json\n"
        + pd.Series({
            "Hyperion": ["ชิป AI accelerator สำหรับศูนย์ข้อมูล", "ใช้ในสถาปัตยกรรมเครือข่ายความเร็วสูง"],
            "Tomahawk": ["สวิตช์ Ethernet สำหรับศูนย์ข้อมูล", "รองรับแบนด์วิดธ์สูง"],
            "Semiconductor Solutions": ["กลุ่มชิปกำหนดเองและสวิตช์เครือข่าย", "รวมผลิตภัณฑ์ Hyperion และ Tomahawk"],
            "Infrastructure Software": ["ซอฟต์แวร์ VMware Cloud Foundation", "ซอฟต์แวร์เมนเฟรม"],
        }).to_json(force_ascii=False)
        + "\n```"
    )
    class FakeHttpResponse:
        def __init__(self, payload, status=200):
            self.payload = payload
            self.status_code = status
        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")
        def json(self):
            return self.payload
    captured_posts = []
    def fake_post(url, json=None, timeout=None):
        captured_posts.append((url, json))
        return FakeHttpResponse({
            "choices": [{"message": {"content": think_payload}}]
        })
    with tempfile.TemporaryDirectory() as tmp:
        cache_file = Path(tmp) / "product_descriptions_cache.json"
        with mock.patch.object(product_summary.requests, "post", side_effect=fake_post):
            summary_result = product_summary.summarize_filing_products(
                "AVGO", fetched_avgo["narrative_text"], categories,
                accession_number="000AVGO-NEW", filing_date="2025-12-18",
                form_type="10-K", cache_path=cache_file,
                llm_info={
                    "provider": "lmstudio",
                    "base_url": "http://localhost:1234/v1",
                    "model": "qwen/qwen3.5-9b",
                },
            )
        cached_record = product_summary.load_cached_summary(
            "AVGO", "000AVGO-NEW", path=cache_file
        )
        cached_miss = product_summary.load_cached_summary(
            "AVGO", "MISSING-ACCESSION", path=cache_file
        )
        cache_raw = cache_file.read_text(encoding="utf-8") if cache_file.exists() else ""
        check("Product summary: strict JSON parse, <think> stripped, cache hit/miss persisted",
              summary_result["ok"]
              and cached_record is not None
              and cached_record["model"] == "qwen/qwen3.5-9b"
              and cached_record["model_name"] == "qwen/qwen3.5-9b"
              and cached_record["filing_date"] == "2025-12-18"
              and cached_record["form_type"] == "10-K"
              and cached_record["summaries"]["PRODUCT_SERVICE"]["Hyperion"][0]
              == "ชิป AI accelerator สำหรับศูนย์ข้อมูล"
              and len(cached_record["summaries"]["SEGMENT"]["Infrastructure Software"]) == 2
              and cached_miss is None
              and "internal reasoning" not in cache_raw
              and "internal reasoning" not in str(cached_record)
              and "final JSON" not in str(cached_record)
              and len(captured_posts) == 1
              and "Hyperion" in captured_posts[0][1]["messages"][1]["content"],
              str((summary_result, cached_record, cache_raw[:200])))
    get_calls = []
    def fake_models_get(url, timeout=None):
        get_calls.append(url)
        if url == "http://localhost:1234/v1/models":
            return FakeHttpResponse({"data": [
                {"id": "meta-llama/llama-3.3-70b-instruct", "state": "loaded",
                 "size_gb": 40},
                {"id": "google/gemma-4-12b-qat", "state": "loaded",
                 "size_gb": 12},
                {"id": "qwen/qwen3.5-9b", "state": "loaded", "size_gb": 9},
            ]})
        raise ConnectionError("offline")
    with mock.patch.dict(os.environ, {
        "LMSTUDIO_BASE_URL": "http://localhost:1234/v1",
        "OLLAMA_BASE_URL": "http://localhost:11434",
    }, clear=False), mock.patch.object(
        product_summary.requests, "get", side_effect=fake_models_get
    ):
        detected = product_summary.detect_local_llm(timeout=0.01)
    selected_entry = product_summary.select_preferred_model([
        {"id": "heavy/model-70b", "size_gb": 45},
        {"id": "google/gemma-4-12b-qat", "size_gb": 12},
        {"id": "small/other-7b", "size_gb": 7},
    ])
    check("Local LLM detect/model selection: prefer qwen3.5-9b/gemma-4-12b over >30GB heavy",
          detected is not None
          and detected["provider"] == "lmstudio"
          and detected["model"] == "qwen/qwen3.5-9b"
          and "meta-llama/llama-3.3-70b-instruct" in detected["models"]
          and selected_entry is not None
          and selected_entry["id"] == "google/gemma-4-12b-qat",
          str((detected, selected_entry)))
    def fake_ollama_get(url, timeout=None):
        if "1234" in url:
            raise ConnectionError("lmstudio down")
        if url.endswith("/v1/models"):
            return FakeHttpResponse({}, status=404)
        if url.endswith("/api/tags"):
            return FakeHttpResponse({"models": [
                {"name": "llama3:70b", "size": 40 * 1024 ** 3},
                {"name": "google/gemma-4-12b-qat", "size": 12 * 1024 ** 3},
            ]})
        raise ConnectionError("not found")
    with mock.patch.dict(os.environ, {
        "LMSTUDIO_BASE_URL": "http://localhost:1234/v1",
        "OLLAMA_BASE_URL": "http://localhost:11434",
    }, clear=False), mock.patch.object(
        product_summary.requests, "get", side_effect=fake_ollama_get
    ):
        detected_ollama = product_summary.detect_local_llm(timeout=0.01)
    with mock.patch.dict(os.environ, {
        "LMSTUDIO_BASE_URL": "http://localhost:1234/v1",
        "OLLAMA_BASE_URL": "http://localhost:11434",
    }, clear=False), mock.patch.object(
        product_summary.requests, "get",
        side_effect=ConnectionError("no local server")
    ):
        detected_offline = product_summary.detect_local_llm(timeout=0.01)
    check("Local LLM detect: Ollama fallback /api/tags + graceful offline None",
          detected_ollama is not None
          and detected_ollama["provider"] == "ollama"
          and detected_ollama["model"] == "google/gemma-4-12b-qat"
          and detected_offline is None,
          str((detected_ollama, detected_offline)))
    # Grammar schema + max_tokens 2500 + Qwen /no_think + HTTP 400 fallback.
    schema_posts = []
    valid_schema_content = "<think>reasoning</think>```json\n" + json.dumps({
        "Hyperion": ["ชิป AI accelerator", "ใช้ในศูนย์ข้อมูล", "สำหรับเวิร์กโหลด AI"],
        "Tomahawk": ["สวิตช์ Ethernet", "รองรับศูนย์ข้อมูล", "แบนด์วิดธ์สูง"],
        "Semiconductor Solutions": ["กลุ่มชิปและสวิตช์", "ผลิตภัณฑ์ Hyperion", "ผลิตภัณฑ์ Tomahawk"],
        "Infrastructure Software": ["VMware Cloud Foundation", "ซอฟต์แวร์เมนเฟรม", "โซลูชันโครงสร้างพื้นฐาน"],
    }, ensure_ascii=False) + "\n```"
    def fake_schema_post(url, **kwargs):
        schema_posts.append((url, kwargs.get("json")))
        return FakeHttpResponse({
            "choices": [{"message": {"content": valid_schema_content}}]
        })
    with tempfile.TemporaryDirectory() as tmp:
        schema_cache = Path(tmp) / "schema_cache.json"
        with mock.patch.object(product_summary.requests, "post",
                               side_effect=fake_schema_post):
            schema_result = product_summary.summarize_filing_products(
                "AVGO", fetched_avgo["narrative_text"], categories,
                accession_number="000SCHEMA", filing_date="2025-12-18",
                form_type="10-K", cache_path=schema_cache,
                llm_info={
                    "provider": "lmstudio",
                    "base_url": "http://localhost:1234/v1",
                    "model": "qwen/qwen3.5-9b",
                },
            )
    schema_payload = schema_posts[0][1] if schema_posts else {}
    schema_spec = schema_payload.get("response_format", {}).get("json_schema", {})
    schema_props = schema_spec.get("schema", {}).get("properties", {})
    check("Structured Outputs: dynamic strict JSON schema + max_tokens 2500 + Qwen /no_think",
          schema_result.get("ok")
          and schema_payload.get("max_tokens") == 2500
          and schema_payload.get("temperature") == 0.1
          and schema_payload.get("reasoning_effort") == "none"
          and schema_payload.get("chat_template_kwargs", {}).get("enable_thinking") is False
          and schema_payload.get("response_format", {}).get("type") == "json_schema"
          and schema_spec.get("name") == "product_summary"
          and schema_spec.get("strict") is True
          and schema_spec.get("schema", {}).get("type") == "object"
          and schema_spec.get("schema", {}).get("additionalProperties") is False
          and set(schema_props) == {"Hyperion", "Tomahawk",
                                    "Semiconductor Solutions",
                                    "Infrastructure Software",
                                    "backlog_rpo_note"}
          and schema_props.get("backlog_rpo_note", {}).get("type") == "string"
          and all(props.get("type") == "array"
                  and props.get("items", {}).get("type") == "string"
                  for name, props in schema_props.items()
                  if name != "backlog_rpo_note")
          and set(schema_spec.get("schema", {}).get("required", [])) == set(schema_props)
          and "/no_think" in schema_payload["messages"][1]["content"],
          str((schema_result.get("error"), schema_payload.get("response_format"),
               schema_payload.get("max_tokens"))))
    # HTTP 400 unsupported json_schema -> automatic retry without response_format.
    fallback_posts = []
    def fake_400_then_ok(url, **kwargs):
        fallback_posts.append(kwargs.get("json") or {})
        if len(fallback_posts) == 1:
            return FakeHttpResponse({"error": "json_schema unsupported"}, status=400)
        return FakeHttpResponse({"choices": [{"message": {"content": valid_schema_content}}]})
    with mock.patch.object(product_summary.requests, "post",
                           side_effect=fake_400_then_ok):
        call_local_llm_text = product_summary.call_local_llm(
            "prompt", "http://localhost:1234/v1", "qwen/qwen3.5-9b",
            max_tokens=2500,
            response_format=product_summary.build_product_summary_response_format(categories),
        )
    check("Structured Outputs: HTTP 400 json_schema unsupported falls back without response_format",
          len(fallback_posts) == 2
          and "response_format" in fallback_posts[0]
          and "response_format" not in fallback_posts[1]
          and fallback_posts[1].get("max_tokens") == 2500
          and "Hyperion" in call_local_llm_text,
          str((len(fallback_posts), [list(p) for p in fallback_posts])))
    # Parsing hardening: fences, think (closed/unclosed), nested wrapper, case/space keys.
    parse_categories = {
        "PRODUCT_SERVICE": ["Hyperion", "Tomahawk"],
        "SEGMENT": ["Semiconductor Solutions"],
    }
    wrapped_raw = (
        "<think>closed reasoning</think>\n```json\n"
        + json.dumps({
            "data": {
                "products": {
                    "  hyperion  ": ["ชิป AI accelerator", "ใช้ในศูนย์ข้อมูล"],
                    "TOMAHAWK": "สวิตช์ Ethernet",
                    "semiconductor   solutions": ["กลุ่มชิปและสวิตช์"],
                }
            }
        }, ensure_ascii=False)
        + "\n```"
    )
    parsed_wrapped = product_summary.parse_summary_json(wrapped_raw, parse_categories)
    wrapped_again = (
        '{"segments": {"Hyperion": ["ชิป AI accelerator"], '
        '"Tomahawk": ["สวิตช์ Ethernet"], '
        '"Semiconductor Solutions": ["กลุ่มชิป"]}}'
    )
    segmented_parsed = product_summary._parse_summary_json(
        wrapped_again, parse_categories
    )
    unclosed_think_raw = (
        "<think>unclosed reasoning without closing tag "
        + json.dumps({"Hyperion": ["ชิป"], "Tomahawk": ["สวิตช์"],
                      "Semiconductor Solutions": ["กลุ่มชิป"]},
                     ensure_ascii=False)
    )
    unclosed_parsed = product_summary.parse_summary_json(
        unclosed_think_raw, parse_categories
    )
    check("JSON parsing: fences/<think>/unclosed think, nested wrapper, case-space keys, string coercion",
          parsed_wrapped.get("PRODUCT_SERVICE", {}).get("Hyperion")
          == ["ชิป AI accelerator", "ใช้ในศูนย์ข้อมูล"]
          and parsed_wrapped["PRODUCT_SERVICE"]["Tomahawk"] == ["สวิตช์ Ethernet"]
          and parsed_wrapped["SEGMENT"]["Semiconductor Solutions"] == ["กลุ่มชิปและสวิตช์"]
          and segmented_parsed.get("PRODUCT_SERVICE", {}).get("Hyperion") == ["ชิป AI accelerator"]
          and segmented_parsed.get("PRODUCT_SERVICE", {}).get("Tomahawk") == ["สวิตช์ Ethernet"]
          and segmented_parsed.get("SEGMENT", {}).get("Semiconductor Solutions") == ["กลุ่มชิป"]
          and unclosed_parsed.get("PRODUCT_SERVICE", {}).get("Hyperion") == ["ชิป"]
          and unclosed_parsed.get("SEGMENT", {}).get("Semiconductor Solutions") == ["กลุ่มชิป"],
          str((parsed_wrapped, segmented_parsed, unclosed_parsed)))
    # Malformed primary output -> one gemma fallback retry (explicit llm_info).
    retry_posts = []
    malformed_first = "I cannot produce JSON: {broken"
    def fake_retry_post(url, **kwargs):
        retry_posts.append(kwargs.get("json") or {})
        if len(retry_posts) == 1:
            return FakeHttpResponse({
                "choices": [{"message": {"content": malformed_first}}]
            })
        return FakeHttpResponse({
            "choices": [{"message": {"content": json.dumps({
                "Hyperion": ["ชิป AI accelerator", "ใช้ในศูนย์ข้อมูล", "สำหรับ AI"],
                "Tomahawk": ["สวิตช์ Ethernet", "สำหรับศูนย์ข้อมูล", "แบนด์วิดธ์สูง"],
                "Semiconductor Solutions": ["ชิปและสวิตช์", "Hyperion", "Tomahawk"],
                "Infrastructure Software": ["VMware Cloud Foundation",
                                             "ซอฟต์แวร์เมนเฟรม",
                                             "โซลูชันโครงสร้างพื้นฐาน"],
            }, ensure_ascii=False)}}]
        })
    with tempfile.TemporaryDirectory() as tmp:
        retry_cache = Path(tmp) / "retry_cache.json"
        with mock.patch.object(product_summary.requests, "post",
                               side_effect=fake_retry_post):
            retry_result = product_summary.summarize_filing_products(
                "AVGO", fetched_avgo["narrative_text"], categories,
                accession_number="000RETRY", filing_date="2025-12-18",
                form_type="10-K", cache_path=retry_cache,
                llm_info={
                    "provider": "lmstudio",
                    "base_url": "http://localhost:1234/v1",
                    "model": "qwen/qwen3.5-9b",
                },
            )
    check("Malformed primary JSON -> one gemma fallback retry with schema, cache saved from fallback",
          retry_result.get("ok")
          and len(retry_posts) == 2
          and retry_posts[0].get("model") == "qwen/qwen3.5-9b"
          and retry_posts[1].get("model") == "google/gemma-4-12b-qat"
          and all("response_format" in payload for payload in retry_posts)
          and retry_result["record"]["model"] == "google/gemma-4-12b-qat"
          and retry_result.get("fallback_used") is True
          and retry_result.get("attempts") == 2,
          str((retry_result, [p.get("model") for p in retry_posts])))
    # Malformed twice -> descriptive error, no exception.
    twice_posts = []
    def fake_always_bad(url, **kwargs):
        twice_posts.append(kwargs.get("json") or {})
        return FakeHttpResponse({"choices": [{"message": {"content": "not json"}}]})
    with tempfile.TemporaryDirectory() as tmp:
        with mock.patch.object(product_summary.requests, "post",
                               side_effect=fake_always_bad):
            twice_result = product_summary.summarize_filing_products(
                "AVGO", fetched_avgo["narrative_text"], categories,
                accession_number="000BAD", cache_path=Path(tmp) / "bad.json",
                llm_info={
                    "provider": "lmstudio",
                    "base_url": "http://localhost:1234/v1",
                    "model": "qwen/qwen3.5-9b",
                },
            )
    check("Malformed primary + fallback JSON -> descriptive error after one retry",
          twice_result.get("ok") is False
          and len(twice_posts) == 2
          and "primary" in str(twice_result.get("message"))
          and "retry" in str(twice_result.get("message"))
          and len(twice_result.get("attempts", [])) == 2,
          str(twice_result))

    # Markdown '### Category' + '- bullet' fallback + trailing comma repair.
    tagged_raw = (
        "<think>heading mode</think>\n"
        "### Hyperion\n"
        "- ชิป AI accelerator\n"
        "- ใช้ในศูนย์ข้อมูล\n"
        "### TOMAHAWK\n"
        "- สวิตช์ Ethernet\n"
        "### Semiconductor Solutions\n"
        "- กลุ่มชิปและสวิตช์\n"
    )
    parsed_tagged = product_summary._parse_summary_json(
        tagged_raw, parse_categories
    )
    trailing_comma_raw = (
        '{"Hyperion": ["ชิป",], "TOMAHAWK": ["สวิตช์",], '
        '"Semiconductor Solutions": ["กลุ่มชิป",],}'
    )
    parsed_trailing = product_summary.parse_summary_json(
        trailing_comma_raw, parse_categories
    )
    check("JSON parsing: Markdown ### Category + - bullet fallback and trailing commas",
          parsed_tagged.get("PRODUCT_SERVICE", {}).get("Hyperion")
          == ["ชิป AI accelerator", "ใช้ในศูนย์ข้อมูล"]
          and parsed_tagged.get("PRODUCT_SERVICE", {}).get("Tomahawk")
          == ["สวิตช์ Ethernet"]
          and parsed_tagged.get("SEGMENT", {}).get("Semiconductor Solutions")
          == ["กลุ่มชิปและสวิตช์"]
          and parsed_trailing.get("PRODUCT_SERVICE", {}).get("Hyperion")
          == ["ชิป"]
          and parsed_trailing.get("SEGMENT", {}).get("Semiconductor Solutions")
          == ["กลุ่มชิป"],
          str((parsed_tagged, parsed_trailing)))

    # Forced gemma fallback headless: unload qwen -> load gemma -> retry -> cleanup.
    fb_calls, fb_gc = [], []
    fb_posts = []
    def fake_fb_run(cmd, **kwargs):
        fb_calls.append((list(cmd), dict(kwargs)))
        return types.SimpleNamespace(returncode=0)
    def fake_fb_post(url, **kwargs):
        payload = kwargs.get("json") or {}
        fb_posts.append(payload)
        if len(fb_posts) == 1:
            return FakeHttpResponse({
                "choices": [{"message": {"content": "not valid json"}}]
            })
        return FakeHttpResponse({
            "choices": [{"message": {"content": json.dumps({
                "Hyperion": ["ชิป AI accelerator", "ใช้ในศูนย์ข้อมูล", "สำหรับ AI"],
                "Tomahawk": ["สวิตช์ Ethernet", "ศูนย์ข้อมูล", "แบนด์วิดธ์สูง"],
                "Semiconductor Solutions": ["ชิปและสวิตช์", "Hyperion", "Tomahawk"],
                "Infrastructure Software": ["VMware Cloud Foundation",
                                             "ซอฟต์แวร์เมนเฟรม",
                                             "โซลูชันโครงสร้างพื้นฐาน"],
            }, ensure_ascii=False)}}]
        })
    with tempfile.TemporaryDirectory() as tmp:
        fb_cache = Path(tmp) / "fb_cache.json"
        with (
            mock.patch.object(product_summary, "get_revenue_segment_categories",
                              return_value=categories),
            mock.patch.object(product_summary.subprocess, "run",
                              side_effect=fake_fb_run),
            mock.patch.object(product_summary.requests, "get",
                              side_effect=ConnectionError("not running")),
            mock.patch.object(product_summary.requests, "post",
                              side_effect=fake_fb_post),
            mock.patch.object(product_summary.gc, "collect",
                              side_effect=lambda: fb_gc.append(1)),
        ):
            fb_result = product_summary.generate_product_description(
                "AVGO", cache_path=fb_cache,
                filing={
                    "ticker": "AVGO", "form_type": "10-K",
                    "accession_number": "FB-GEMMA",
                    "filing_date": "2025-12-18",
                    "narrative_text": "Broadcom designs AI accelerators and switches.",
                },
                force=True,
            )
    fb_cmds = [cmd for cmd, _ in fb_calls]
    check("True gemma fallback: unload qwen -> load gemma --gpu max --context 9600 -y, cleanup intact",
          fb_result.get("ok")
          and fb_result.get("fallback_used") is True
          and fb_result["record"]["model"] == "google/gemma-4-12b-qat"
          and [p.get("model") for p in fb_posts]
          == ["qwen/qwen3.5-9b", "google/gemma-4-12b-qat"]
          and ["lms", "unload", "--all"] in fb_cmds
          and ["lms", "load", "google/gemma-4-12b-qat", "--gpu", "max",
               "--context-length", "9600", "-y"] in fb_cmds
          and fb_cmds.index(["lms", "unload", "--all"])
              < fb_cmds.index(["lms", "load", "google/gemma-4-12b-qat",
                               "--gpu", "max", "--context-length", "9600", "-y"])
          and sum(1 for cmd in fb_cmds
                  if cmd == ["lms", "load", "qwen/qwen3.5-9b", "--gpu", "max",
                             "--context-length", "9600", "-y"]) == 1
          and fb_cmds[-2:] == [["lms", "unload", "--all"],
                               ["lms", "server", "stop"]]
          and len(fb_gc) == 1,
          str((fb_result, fb_cmds, [p.get("model") for p in fb_posts])))

    # Progress callback emissions (15 -> 40 -> 70 -> 90 -> 100 and 75 retry).
    def fake_progress_post_ok(url, **kwargs):
        return FakeHttpResponse({
            "choices": [{"message": {"content": json.dumps({
                "Hyperion": ["ชิป", "ศูนย์ข้อมูล", "AI"],
                "Tomahawk": ["สวิตช์", "เครือข่าย", "ศูนย์ข้อมูล"],
                "Semiconductor Solutions": ["ชิป", "สวิตช์", "กลุ่มผลิตภัณฑ์"],
                "Infrastructure Software": ["VMware", "ซอฟต์แวร์", "บริการ"],
            }, ensure_ascii=False)}}]
        })
    progress_events = []
    with tempfile.TemporaryDirectory() as tmp:
        with (
            mock.patch.object(product_summary, "get_revenue_segment_categories",
                              return_value=categories),
            mock.patch.object(product_summary.requests, "post",
                              side_effect=fake_progress_post_ok),
            mock.patch.object(product_summary.subprocess, "run",
                              side_effect=lambda cmd, **kw: types.SimpleNamespace(returncode=0)),
        ):
            progress_result = product_summary.generate_product_description(
                "AVGO", cache_path=Path(tmp) / "prog.json",
                filing={
                    "ticker": "AVGO", "form_type": "10-K",
                    "accession_number": "PROG-OK",
                    "filing_date": "2025-12-18",
                    "narrative_text": "Broadcom products.",
                },
                llm_info={
                    "provider": "lmstudio",
                    "base_url": "http://localhost:1234/v1",
                    "model": "qwen/qwen3.5-9b",
                },
                force=True,
                progress_callback=lambda p, label: progress_events.append((p, label)),
            )
    check("Progress callback: 15 -> 40 -> 70 -> 90 -> 100 with exact step labels",
          progress_result.get("ok")
          and [p for p, _ in progress_events] == [15, 40, 70, 90, 100]
          and [label for _, label in progress_events] == [
              product_summary.PROGRESS_15,
              product_summary.PROGRESS_40,
              product_summary.PROGRESS_70,
              product_summary.PROGRESS_90,
              product_summary.PROGRESS_100,
          ],
          str(progress_events))
    retry_events = []
    retry_progress_posts = []
    def fake_progress_retry_post(url, **kwargs):
        retry_progress_posts.append(kwargs.get("json") or {})
        if len(retry_progress_posts) == 1:
            return FakeHttpResponse({"choices": [{"message": {"content": "bad json"}}]})
        return fake_progress_post_ok(url, **kwargs)
    with tempfile.TemporaryDirectory() as tmp:
        with (
            mock.patch.object(product_summary, "get_revenue_segment_categories",
                              return_value=categories),
            mock.patch.object(product_summary.requests, "post",
                              side_effect=fake_progress_retry_post),
            mock.patch.object(product_summary.subprocess, "run",
                              side_effect=lambda cmd, **kw: types.SimpleNamespace(returncode=0)),
        ):
            retry_progress_result = product_summary.generate_product_description(
                "AVGO", cache_path=Path(tmp) / "prog_retry.json",
                filing={
                    "ticker": "AVGO", "form_type": "10-K",
                    "accession_number": "PROG-RETRY",
                    "filing_date": "2025-12-18",
                    "narrative_text": "Broadcom products.",
                },
                llm_info={
                    "provider": "lmstudio",
                    "base_url": "http://localhost:1234/v1",
                    "model": "qwen/qwen3.5-9b",
                },
                force=True,
                progress_callback=lambda p, label: retry_events.append((p, label)),
            )
    check("Progress callback retry: 70 -> 75 gemma fallback -> 90 -> 100",
          retry_progress_result.get("ok")
          and [p for p, _ in retry_events] == [15, 40, 70, 75, 90, 100]
          and dict(retry_events)[75] == product_summary.PROGRESS_75,
          str(retry_events))
    fail_events = []
    malformed_long = "not json " + ("Z" * 260)
    with tempfile.TemporaryDirectory() as tmp:
        with (
            mock.patch.object(product_summary, "get_revenue_segment_categories",
                              return_value=categories),
            mock.patch.object(
                product_summary.requests, "post",
                side_effect=lambda url, **kw: FakeHttpResponse({
                    "choices": [{"message": {"content": malformed_long}}]
                }),
            ),
            mock.patch.object(product_summary.subprocess, "run",
                              side_effect=lambda cmd, **kw: types.SimpleNamespace(returncode=0)),
        ):
            fail_progress_result = product_summary.generate_product_description(
                "AVGO", cache_path=Path(tmp) / "prog_fail.json",
                filing={
                    "ticker": "AVGO", "form_type": "10-K",
                    "accession_number": "PROG-FAIL",
                    "filing_date": "2025-12-18",
                    "narrative_text": "Broadcom products.",
                },
                llm_info={
                    "provider": "lmstudio",
                    "base_url": "http://localhost:1234/v1",
                    "model": "qwen/qwen3.5-9b",
                },
                force=True,
                progress_callback=lambda p, label: fail_events.append((p, label)),
            )
    check("Progress error path: 90 cleanup still emitted, no 100, raw snippet truncated 200",
          fail_progress_result.get("ok") is False
          and [p for p, _ in fail_events] == [15, 40, 70, 75, 90]
          and dict(fail_events)[90] == product_summary.PROGRESS_90
          and len(fail_progress_result.get("raw_snippet", "")) <= 200
          and fail_progress_result.get("raw_snippet") in fail_progress_result.get("message", "")
          and len(fail_progress_result.get("raw_snippet", "")) > 0,
          str((fail_events, fail_progress_result)))

    sample_cache_record = {
        "ticker": "AVGO",
        "accession_number": "000AVGO-NEW",
        "filing_date": "2025-12-18",
        "form_type": "10-K",
        "model": "qwen/qwen3.5-9b",
        "categories": categories,
        "summaries": {
            "PRODUCT_SERVICE": {
                "Hyperion": ["ชิป AI accelerator", "ใช้ในศูนย์ข้อมูล"],
                "Tomahawk": ["สวิตช์ Ethernet"],
            },
            "SEGMENT": {
                "Semiconductor Solutions": ["ชิปและสวิตช์"],
                "Infrastructure Software": ["VMware Cloud Foundation"],
            },
        },
    }
    captured_desc_md, captured_desc_caption, captured_desc_buttons = [], [], []
    with (
        mock.patch.object(app, "load_latest_annual_filing_metadata",
                           return_value={"accession_number": "000AVGO-NEW",
                                         "form_type": "10-K",
                                         "filed_date": "2025-12-18"}),
        mock.patch.object(product_summary, "load_cached_summary",
                           return_value=sample_cache_record),
        mock.patch.object(product_summary, "detect_local_llm",
                           side_effect=AssertionError("cached path must not detect LLM")),
        mock.patch.object(
            app.st, "markdown",
            side_effect=lambda *a, **k: captured_desc_md.append(a)),
        mock.patch.object(
            app.st, "caption",
            side_effect=lambda *a, **k: captured_desc_caption.append(a)),
        mock.patch.object(
            app.st, "button",
            side_effect=lambda *a, **k: (captured_desc_buttons.append((a, k)) or False)),
        mock.patch.object(app.st, "columns",
                          side_effect=lambda *a, **k: [mock.MagicMock() for _ in range(4)]),
        mock.patch.object(app.st, "container", side_effect=lambda *a, **k: mock.MagicMock()),
        mock.patch.object(app.st, "expander", side_effect=lambda *a, **k: mock.MagicMock()),
        mock.patch.object(app.st, "info"),
    ):
        app.render_product_descriptions("AVGO")
    desc_md_text = " ".join(str(arg) for args in captured_desc_md for arg in args)
    desc_caption_text = " ".join(str(arg) for args in captured_desc_caption for arg in args)
    check("Product descriptions UI cached: grouped bullets + source badge + update button offline",
          app.PRODUCT_DESCRIPTION_HEADING in desc_md_text
          and "Product / Service" in (desc_md_text + " " + desc_caption_text)
          and "Business Segments" in (desc_md_text + " " + desc_caption_text)
          and "**Hyperion**" in desc_md_text
          and "ชิป AI accelerator" in desc_md_text
          and "**Infrastructure Software**" in desc_md_text
          and "อ้างอิงจาก 10-K / 20-F · สรุปด้วย Local AI" in desc_caption_text
          and any(call[0] and call[0][0] == "สรุป/อัปเดตคำอธิบาย (Local AI)"
                  for call in captured_desc_buttons),
          str((desc_md_text[:400], desc_caption_text, captured_desc_buttons)))
    uncached_md, uncached_info, uncached_buttons = [], [], []
    with (
        mock.patch.object(app, "load_latest_annual_filing_metadata",
                           return_value={"accession_number": "000AVGO-NEW",
                                         "form_type": "10-K",
                                         "filed_date": "2025-12-18"}),
        mock.patch.object(product_summary, "load_cached_summary", return_value=None),
        mock.patch.object(product_summary, "detect_local_llm", return_value=None),
        mock.patch.object(
            app.st, "markdown",
            side_effect=lambda *a, **k: uncached_md.append(a)),
        mock.patch.object(app.st, "caption"),
        mock.patch.object(
            app.st, "button",
            side_effect=lambda *a, **k: (uncached_buttons.append((a, k)) or False)),
        mock.patch.object(
            app.st, "info",
            side_effect=lambda *a, **k: uncached_info.append(a)),
    ):
        app.render_product_descriptions("AVGO")
    check("Product descriptions UI uncached: generate button + clear offline message, no error",
          app.PRODUCT_DESCRIPTION_HEADING in " ".join(
              str(arg) for args in uncached_md for arg in args)
          and any(call[0] and call[0][0] == "สรุป/อัปเดตคำอธิบาย (Local AI)"
                  for call in uncached_buttons)
          and any("LM Studio" in str(msg) and "Ollama" in str(msg)
                  for args in uncached_info for msg in args),
          str((uncached_buttons, uncached_info)))

    app_source_layout = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
    showcase_source = app_source_layout[
        app_source_layout.index("def render_product_showcase("):
        app_source_layout.index("SEGMENT_BAR_PALETTE = (")
    ]
    right_start = showcase_source.index("with right:")
    desc_call_pos = showcase_source.index("render_product_descriptions(")
    desc_line_start = showcase_source.rfind("\n", 0, desc_call_pos) + 1
    desc_call_indent = (
        len(showcase_source[desc_line_start:desc_call_pos])
        - len(showcase_source[desc_line_start:desc_call_pos].lstrip())
    )
    check("Product descriptions rendered full-width below 2-column Revenue Mix block",
          showcase_source.count("render_product_descriptions(") == 1
          and desc_call_indent == 4
          and desc_call_pos > right_start
          and desc_call_pos > showcase_source.index(
              "st.dataframe(pd.DataFrame(table_rows), hide_index=True)"
          )
          and "allowed_categories=allowed_mix_categories" in showcase_source
          and "with left:" in showcase_source,
          showcase_source[:800])
    ui_progress_calls, placeholder_empty_calls = [], []
    placeholder_mock = mock.MagicMock()
    placeholder_mock.empty.side_effect = lambda: placeholder_empty_calls.append(1)
    def fake_ui_generate(ticker, progress_callback=None):
        if progress_callback:
            progress_callback(15, product_summary.PROGRESS_15)
            progress_callback(90, product_summary.PROGRESS_90)
        return {"ok": False, "message": "offline test", "error": "offline"}
    with (
        mock.patch.object(app, "load_latest_annual_filing_metadata",
                          return_value={"accession_number": "UI-PROG",
                                        "form_type": "10-K",
                                        "filed_date": "2025-12-18"}),
        mock.patch.object(product_summary, "load_cached_summary", return_value=None),
        mock.patch.object(product_summary, "detect_local_llm", return_value=None),
        mock.patch.object(
            app, "_generate_product_description",
            side_effect=fake_ui_generate),
        mock.patch.object(
            app.st, "button", side_effect=lambda *a, **k: True),
        mock.patch.object(app.st, "empty", return_value=placeholder_mock),
        mock.patch.object(
            app.st, "progress",
            side_effect=lambda pct, text=None: ui_progress_calls.append((pct, text))),
        mock.patch.object(app.st, "markdown"),
        mock.patch.object(app.st, "caption"),
        mock.patch.object(app.st, "info"),
    ):
        app.render_product_descriptions("AVGO")
    check("UI progress: st.progress + status caption beneath button, placeholder cleared in finally",
          placeholder_mock.container.called
          and (15, product_summary.PROGRESS_15) in ui_progress_calls
          and (90, product_summary.PROGRESS_90) in ui_progress_calls
          and placeholder_empty_calls
          and "def _run_product_description_progress" in app_source_layout
          and "progress_placeholder.empty()" in app_source_layout,
          str((ui_progress_calls, placeholder_empty_calls)))

    desc_test_record = {
        "ticker": "AVGO", "accession_number": "TEST-DESC",
        "filing_date": "2025-12-18", "form_type": "10-K", "model": "qwen/qwen3.5-9b",
        "categories": {
            "PRODUCT_SERVICE": ["Product", "Subscriptions and Services", "Intercompany Revenue"],
            "SEGMENT": ["Semiconductor Solutions", "Infrastructure Software",
                        "Unallocated Expenses",
                        "Semiconductor Solutions and Infrastructure Software",
                        "Enterprise Storage"],
        },
        "summaries": {
            "PRODUCT_SERVICE": {
                "Product": ["PRODUCT_BULLET_1", "PRODUCT_BULLET_2"],
                "Subscriptions and Services": ["SOFTWARE_BULLET_1", "SOFTWARE_BULLET_2"],
                "Intercompany Revenue": ["NOISE_INTERCOMPANY_BULLET"],
            },
            "SEGMENT": {
                "Semiconductor Solutions": ["SEMI_BULLET_1"],
                "Infrastructure Software": ["INFRA_BULLET_1", "INFRA_BULLET_2"],
                "Unallocated Expenses": ["NOISE_UNALLOCATED_BULLET"],
                "Semiconductor Solutions and Infrastructure Software": ["NOISE_COMBINED_BULLET"],
                "Enterprise Storage": ["NOISE_STALE_BULLET"],
            },
        },
    }
    desc1_md, desc1_caption, desc1_buttons = [], [], []
    with (
        mock.patch.object(app, "load_latest_annual_filing_metadata",
                          return_value={"accession_number": "TEST-DESC",
                                        "form_type": "10-K",
                                        "filed_date": "2025-12-18"}),
        mock.patch.object(product_summary, "load_cached_summary",
                          return_value=desc_test_record),
        mock.patch.object(
            app.st, "markdown",
            side_effect=lambda *a, **k: desc1_md.append(" ".join(str(x) for x in a))),
        mock.patch.object(
            app.st, "caption",
            side_effect=lambda *a, **k: desc1_caption.append(" ".join(str(x) for x in a))),
        mock.patch.object(
            app.st, "button",
            side_effect=lambda *a, **k: (desc1_buttons.append(a) or False)),
        mock.patch.object(app.st, "columns",
                          side_effect=lambda *a, **k: [mock.MagicMock() for _ in range(4)]),
        mock.patch.object(app.st, "container", side_effect=lambda *a, **k: mock.MagicMock()),
        mock.patch.object(app.st, "expander", side_effect=lambda *a, **k: mock.MagicMock()),
        mock.patch.object(app.st, "info"),
    ):
        app.render_product_descriptions(
            "AVGO",
            allowed_categories={
                "PRODUCT_SERVICE": ["Product", "Subscriptions and Services"]
            },
        )
    desc1_text = " ".join(desc1_md)
    check("Section 1 descriptions: active Revenue Mix bullets only, non-operating/legacy noise hidden",
          "PRODUCT_BULLET_1" in desc1_text
          and "SOFTWARE_BULLET_1" in desc1_text
          and "NOISE_INTERCOMPANY_BULLET" not in desc1_text
          and "NOISE_UNALLOCATED_BULLET" not in desc1_text
          and "NOISE_COMBINED_BULLET" not in desc1_text
          and "NOISE_STALE_BULLET" not in desc1_text
          and "Intercompany Revenue" not in desc1_text
          and "Unallocated Expenses" not in desc1_text
          and "Enterprise Storage" not in desc1_text
          and app.PRODUCT_DESCRIPTION_HEADING in desc1_text
          and any("สรุป/อัปเดตคำอธิบาย (Local AI)" in str(call[0]) for call in desc1_buttons),
          desc1_text[:700])
    sec2_md = []
    with (
        mock.patch.object(app, "load_product_description_record",
                          return_value=desc_test_record),
        mock.patch.object(
            app, "get_active_description_categories",
            return_value={"PRODUCT_SERVICE": ["Product", "Subscriptions and Services"]}),
        mock.patch.object(app.st, "container", side_effect=lambda *a, **k: mock.MagicMock()),
        mock.patch.object(app.st, "columns",
                          side_effect=lambda *a, **k: [mock.MagicMock() for _ in range(4)]),
        mock.patch.object(
            app.st, "markdown",
            side_effect=lambda *a, **k: sec2_md.append(" ".join(str(x) for x in a))),
        mock.patch.object(app.st, "caption"),
    ):
        app.render_dimension_description_block(
            "AVGO", "PRODUCT_SERVICE", app.PRODUCT_SERVICE_DESCRIPTION_HEADING
        )
    sec2_text = " ".join(sec2_md)
    check("Section 2 Product/Service descriptions block beneath Section 2 with active bullets",
          app.PRODUCT_SERVICE_DESCRIPTION_HEADING in sec2_text
          and "PRODUCT_BULLET_1" in sec2_text
          and "SOFTWARE_BULLET_1" in sec2_text
          and "Intercompany Revenue" not in sec2_text
          and "NOISE_INTERCOMPANY_BULLET" not in sec2_text
          and "Semiconductor Solutions" not in sec2_text,
          sec2_text[:600])
    sec3_md = []
    with (
        mock.patch.object(app, "load_product_description_record",
                          return_value=desc_test_record),
        mock.patch.object(
            app, "get_active_description_categories",
            return_value={"SEGMENT": ["Semiconductor Solutions", "Infrastructure Software"]}),
        mock.patch.object(app.st, "container", side_effect=lambda *a, **k: mock.MagicMock()),
        mock.patch.object(app.st, "columns",
                          side_effect=lambda *a, **k: [mock.MagicMock() for _ in range(4)]),
        mock.patch.object(
            app.st, "markdown",
            side_effect=lambda *a, **k: sec3_md.append(" ".join(str(x) for x in a))),
        mock.patch.object(app.st, "caption"),
    ):
        app.render_dimension_description_block(
            "AVGO", "SEGMENT", app.SEGMENT_DESCRIPTION_HEADING
        )
    sec3_text = " ".join(sec3_md)
    check("Section 3 Business Segments descriptions block beneath margin section, noise hidden",
          app.SEGMENT_DESCRIPTION_HEADING in sec3_text
          and "SEMI_BULLET_1" in sec3_text
          and "INFRA_BULLET_1" in sec3_text
          and "Unallocated Expenses" not in sec3_text
          and "NOISE_UNALLOCATED_BULLET" not in sec3_text
          and "NOISE_COMBINED_BULLET" not in sec3_text
          and "Enterprise Storage" not in sec3_text
          and "NOISE_STALE_BULLET" not in sec3_text,
          sec3_text[:600])

    headless_calls, headless_gc = [], []
    def fake_headless_run(cmd, **kwargs):
        headless_calls.append((list(cmd), dict(kwargs)))
        return types.SimpleNamespace(returncode=0)
    def fake_headless_post_ok(url, **kwargs):
        headless_calls.append(("POST " + str(url), kwargs.get("json")))
        return FakeHttpResponse({
            "choices": [{"message": {"content": json.dumps({
                "Hyperion": ["ชิป AI accelerator", "ใช้ในศูนย์ข้อมูล"],
                "Tomahawk": ["สวิตช์ Ethernet"],
            }, ensure_ascii=False)}}]
        })
    def fake_headless_post_timeout(url, **kwargs):
        headless_calls.append(("POST " + str(url), kwargs.get("json")))
        raise TimeoutError("local model timed out")
    with tempfile.TemporaryDirectory() as tmp:
        headless_cache = Path(tmp) / "product_descriptions_cache.json"
        with (
            mock.patch.object(product_summary.subprocess, "run",
                              side_effect=fake_headless_run),
            mock.patch.object(product_summary.requests, "get",
                              side_effect=ConnectionError("not running")),
            mock.patch.object(product_summary.requests, "post",
                              side_effect=fake_headless_post_ok),
            mock.patch.object(product_summary.gc, "collect",
                              side_effect=lambda: headless_gc.append(1)),
        ):
            headless_ok = product_summary.summarize_filing_products(
                "AVGO", fetched_avgo["narrative_text"],
                {"PRODUCT_SERVICE": ["Hyperion", "Tomahawk"], "SEGMENT": []},
                accession_number="000HEADLESS-OK", filing_date="2025-12-18",
                form_type="10-K", cache_path=headless_cache,
            )
        ok_cmds = [cmd for cmd, _ in headless_calls if isinstance(cmd, list)]
        ok_kwargs = [kw for cmd, kw in headless_calls if isinstance(cmd, list)]
        ok_posts = [payload for label, payload in headless_calls
                    if isinstance(label, str) and label.startswith("POST")]
        check("Headless LM Studio: lms server start + lms load --gpu max --context 9600 -y + cleanup",
              headless_ok.get("ok")
              and ["lms", "server", "start"] in ok_cmds
              and ["lms", "load", "qwen/qwen3.5-9b", "--gpu", "max",
                   "--context-length", "9600", "-y"] in ok_cmds
              and ok_cmds.index(["lms", "server", "start"])
                  < ok_cmds.index(["lms", "load", "qwen/qwen3.5-9b", "--gpu", "max",
                                   "--context-length", "9600", "-y"])
              and ok_cmds[-2:] == [["lms", "unload", "--all"],
                                   ["lms", "server", "stop"]]
              and all(kw.get("creationflags") == subprocess.CREATE_NO_WINDOW
                      for kw in ok_kwargs)
              and ok_posts
              and ok_posts[0]["temperature"] == 0.1
              and ok_posts[0]["max_tokens"] == 2500
              and ok_posts[0].get("reasoning_effort") == "none"
              and ok_posts[0].get("response_format", {}).get("type") == "json_schema"
              and "/no_think" in ok_posts[0]["messages"][1]["content"]
              and ok_posts[0].get("think") is False
              and ok_posts[0].get("chat_template_kwargs", {}).get("enable_thinking") is False
              and headless_gc
              and product_summary.load_cached_summary(
                  "AVGO", "000HEADLESS-OK", path=headless_cache) is not None,
              str((headless_ok.get("error"), ok_cmds, ok_posts[:1], len(headless_gc))))
        headless_calls.clear()
        headless_gc.clear()
        failed_cache = Path(tmp) / "failed_cache.json"
        with (
            mock.patch.object(product_summary.subprocess, "run",
                              side_effect=fake_headless_run),
            mock.patch.object(product_summary.requests, "get",
                              side_effect=ConnectionError("not running")),
            mock.patch.object(product_summary.requests, "post",
                              side_effect=fake_headless_post_timeout),
            mock.patch.object(product_summary.gc, "collect",
                              side_effect=lambda: headless_gc.append(1)),
        ):
            headless_failed = product_summary.summarize_filing_products(
                "AVGO", fetched_avgo["narrative_text"],
                {"PRODUCT_SERVICE": ["Hyperion", "Tomahawk"], "SEGMENT": []},
                accession_number="000HEADLESS-FAIL", filing_date="2025-12-18",
                form_type="10-K", cache_path=failed_cache,
            )
        fail_cmds = [cmd for cmd, _ in headless_calls if isinstance(cmd, list)]
        check("Headless LM Studio failure: guaranteed finally lms unload --all + lms server stop + gc",
              headless_failed.get("ok") is False
              and fail_cmds[-2:] == [["lms", "unload", "--all"],
                                     ["lms", "server", "stop"]]
              and headless_gc
              and not failed_cache.exists(),
              str((headless_failed.get("error"), fail_cmds, len(headless_gc))))
        # Primary qwen load fails -> fallback gemma load, same single cleanup.
        headless_calls.clear()
        headless_gc.clear()
        def fake_qwen_fail_run(cmd, **kwargs):
            headless_calls.append((list(cmd), dict(kwargs)))
            if "load" in cmd and "qwen/qwen3.5-9b" in cmd:
                return types.SimpleNamespace(returncode=1)
            return types.SimpleNamespace(returncode=0)
        fallback_cache = Path(tmp) / "fallback_cache.json"
        with (
            mock.patch.object(product_summary.subprocess, "run",
                              side_effect=fake_qwen_fail_run),
            mock.patch.object(product_summary.requests, "get",
                              side_effect=ConnectionError("not running")),
            mock.patch.object(product_summary.requests, "post",
                              side_effect=fake_headless_post_ok),
            mock.patch.object(product_summary.gc, "collect",
                              side_effect=lambda: headless_gc.append(1)),
        ):
            gemma_result = product_summary.summarize_filing_products(
                "AVGO", fetched_avgo["narrative_text"],
                {"PRODUCT_SERVICE": ["Hyperion", "Tomahawk"], "SEGMENT": []},
                accession_number="000HEADLESS-GEMMA", filing_date="2025-12-18",
                form_type="10-K", cache_path=fallback_cache,
            )
        gemma_cmds = [cmd for cmd, _ in headless_calls if isinstance(cmd, list)]
        check("Headless model fallback: qwen3.5-9b primary -> gemma-4-12b-qat fallback",
              gemma_result.get("ok")
              and any("qwen/qwen3.5-9b" in cmd and "load" in cmd for cmd in gemma_cmds)
              and any("google/gemma-4-12b-qat" in cmd and "load" in cmd for cmd in gemma_cmds)
              and gemma_result["record"]["model"] == "google/gemma-4-12b-qat"
              and gemma_cmds[-2:] == [["lms", "unload", "--all"],
                                      ["lms", "server", "stop"]],
              str((gemma_result.get("error"), gemma_cmds)))
        # Graceful offline: no lms / ollama CLI or server -> no exception.
        headless_calls.clear()
        headless_gc.clear()
        with (
            mock.patch.object(product_summary.subprocess, "run",
                              side_effect=FileNotFoundError("lms missing")),
            mock.patch.object(product_summary.subprocess, "Popen",
                              side_effect=FileNotFoundError("ollama missing")),
            mock.patch.object(product_summary.requests, "get",
                              side_effect=ConnectionError("offline")),
            mock.patch.object(product_summary.requests, "post",
                              side_effect=ConnectionError("offline")),
            mock.patch.object(product_summary.gc, "collect",
                              side_effect=lambda: headless_gc.append(1)),
        ):
            offline_headless = product_summary.summarize_filing_products(
                "AVGO", fetched_avgo["narrative_text"],
                {"PRODUCT_SERVICE": ["Hyperion"], "SEGMENT": []},
                accession_number="000OFFLINE", cache_path=Path(tmp) / "off.json",
            )
        check("Headless offline: missing lms/ollama CLI returns graceful error without crash",
              offline_headless.get("ok") is False
              and offline_headless.get("error") == "offline"
              and headless_gc,
              str(offline_headless))
    # Batch: single model load + single cleanup, skip already cached filing.
    batch_conn = sqlite3.connect(":memory:")
    batch_conn.row_factory = sqlite3.Row
    batch_conn.executescript("""
        CREATE TABLE companies (ticker TEXT, security_type TEXT);
        CREATE TABLE sec_filings (
            ticker TEXT, form_type TEXT, accession_number TEXT,
            filed_date TEXT, period_end_date TEXT
        );
        CREATE TABLE revenue_segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT, fiscal_year INTEGER,
            period_end TEXT, period_type TEXT, dimension_type TEXT,
            segment_name TEXT, revenue REAL, source_tag TEXT
        );
        INSERT INTO companies VALUES ('AVGO', 'US');
        INSERT INTO companies VALUES ('MCD', 'US');
        INSERT INTO sec_filings VALUES
            ('AVGO', '10-K', 'BATCH-AVGO', '2025-12-18', '2025-11-02'),
            ('MCD', '10-K', 'BATCH-MCD', '2026-02-20', '2025-12-31');
        INSERT INTO revenue_segments
            (ticker, fiscal_year, period_end, period_type, dimension_type, segment_name, revenue)
        VALUES
            ('AVGO', 2025, '2025-11-02', 'FY', 'PRODUCT_SERVICE', 'Hyperion', 12000),
            ('MCD', 2025, '2025-12-31', 'FY', 'PRODUCT_SERVICE', 'McDelivery', 5000);
    """)
    with tempfile.TemporaryDirectory() as tmp:
        batch_cache = Path(tmp) / "batch_cache.json"
        product_summary.save_cached_summary(
            "AVGO", "BATCH-AVGO", {"PRODUCT_SERVICE": {"Hyperion": ["cached"]}},
            filing_date="2025-12-18", form_type="10-K", model="qwen/qwen3.5-9b",
            categories={"PRODUCT_SERVICE": ["Hyperion"], "SEGMENT": []},
            path=batch_cache,
        )
        batch_calls, batch_gc, batch_fetch = [], [], []
        def fake_batch_run(cmd, **kwargs):
            batch_calls.append((list(cmd), dict(kwargs)))
            return types.SimpleNamespace(returncode=0)
        def fake_batch_post(url, **kwargs):
            batch_calls.append(("POST", kwargs.get("json")))
            return FakeHttpResponse({
                "choices": [{"message": {"content": json.dumps({
                    "McDelivery": ["บริการส่งอาหาร", "แอปพลิเคชันและระบบสั่งซื้อ"],
                }, ensure_ascii=False)}}]
            })
        def fake_batch_fetch(ticker, form_type=None, conn=None, **kwargs):
            batch_fetch.append(ticker)
            return {
                "ticker": ticker, "form_type": "10-K",
                "accession_number": "BATCH-MCD",
                "filing_date": "2026-02-20",
                "narrative_text": "McDonald's products include McDelivery services.",
            }
        with (
            mock.patch.object(product_summary.subprocess, "run",
                              side_effect=fake_batch_run),
            mock.patch.object(product_summary.requests, "get",
                              side_effect=ConnectionError("not running")),
            mock.patch.object(product_summary.requests, "post",
                              side_effect=fake_batch_post),
            mock.patch.object(product_summary.gc, "collect",
                              side_effect=lambda: batch_gc.append(1)),
            mock.patch.object(filing_text, "fetch_latest_annual_filing",
                              side_effect=fake_batch_fetch),
        ):
            batch_result = product_summary.summarize_tickers_batch(
                ["AVGO", "MCD", "AVGO"], conn=batch_conn, cache_path=batch_cache
            )
            batch_mcd_cached = product_summary.load_cached_summary(
                "MCD", "BATCH-MCD", path=batch_cache) is not None
    batch_conn.close()
    batch_cmds = [cmd for cmd, _ in batch_calls if isinstance(cmd, list)]
    check("Batch Refresh All: single model load/cleanup, skip cached accession, process uncached",
          batch_result.get("ok")
          and batch_result["skipped"] == ["AVGO"]
          and batch_result["processed"] == ["MCD"]
          and batch_fetch == ["MCD"]
          and sum(1 for cmd in batch_cmds if cmd[:3] == ["lms", "server", "start"]) == 1
          and sum(1 for cmd in batch_cmds if cmd[:2] == ["lms", "load"]) == 1
          and sum(1 for cmd in batch_cmds if cmd[:2] == ["lms", "unload"]) == 1
          and sum(1 for cmd in batch_cmds if cmd[:3] == ["lms", "server", "stop"]) == 1
          and [["lms", "unload", "--all"], ["lms", "server", "stop"]]
          == [cmd for cmd in batch_cmds if cmd[0] == "lms"][-2:]
          and len(batch_gc) == 1
          and batch_mcd_cached,
          str((batch_result, batch_cmds, batch_fetch, len(batch_gc))))
    auto_calls = []
    with (
        mock.patch.object(
            app, "pipeline_registry_sec",
            side_effect=lambda ticker, force_refresh=False: {
                "gate": "FORCE_REFRESH" if force_refresh else "NEW",
                "filings": 1, "canonical_rows": 1, "metrics": 1, "errors": [],
            }),
        mock.patch.object(
            app, "pipeline_market_daily",
            side_effect=lambda tickers: {"rows": 1, "dividend_rows": 0, "errors": []}),
        mock.patch.object(
            app.product_summary, "generate_product_description",
            side_effect=lambda ticker, **kwargs: (
                auto_calls.append((ticker, kwargs)) or {"ok": True, "record": {}})),
    ):
        app.ingest_ticker("NEW1", force_refresh=False)
        app.ingest_ticker("NEW1", force_refresh=True)
    check("Auto-run product summary on new ticker and single Refresh SEC",
          [(ticker, kwargs.get("force")) for ticker, kwargs in auto_calls]
          == [("NEW1", False), ("NEW1", True)],
          str(auto_calls))
    refresh_all_batch_calls = []
    with (
        mock.patch.object(
            app, "pipeline_registry_sec",
            side_effect=lambda ticker, force_refresh=False: (
                product_summary.ingest_summaries_deferred()
                and {"gate": "FORCE_REFRESH", "errors": []}
            ) or {"gate": "FORCE_REFRESH", "errors": []}),
        mock.patch.object(
            app, "pipeline_market_daily",
            side_effect=lambda tickers: {"rows": 1, "errors": []}),
        mock.patch.object(
            app.product_summary, "summarize_tickers_batch",
            side_effect=lambda tickers, **kwargs: (
                refresh_all_batch_calls.append((list(tickers), kwargs))
                or {"ok": True, "processed": [], "skipped": [], "errors": []})),
        mock.patch.object(
            app.product_summary, "load_cached_summary", return_value=None),
        mock.patch.object(
            app, "refresh_yahoo_portfolio_batch",
            return_value={"rows": 2, "dividend_rows": 0, "errors": [],
                          "per_ticker": {"AVGO": {"rows": 1},
                                         "TSM": {"rows": 1}}}),
        mock.patch.object(
            app, "stamp_portfolio_yahoo_refresh_timestamp", return_value=True),
        mock.patch.object(
            app, "latest_annual_accessions",
            return_value={"AVGO": "ACC-A", "TSM": "ACC-T"}),
    ):
        refresh_all_result = app.refresh_all_tickers(["AVGO", "TSM"])
    check("Refresh All: deferred per-ticker + single summarize_tickers_batch call",
          len(refresh_all_batch_calls) == 1
          and refresh_all_batch_calls[0][0] == ["AVGO", "TSM"]
          and "product_summary" in refresh_all_result,
          str(refresh_all_batch_calls))
    ingestor_source = (ROOT / "src" / "ingestor.py").read_text(encoding="utf-8")
    check("Ingestion pipeline wires auto product summary + defer for batch",
          "product_summary.generate_product_description(" in ingestor_source
          and "product_summary.ingest_summaries_deferred()" in ingestor_source)

    # SEC EDGAR identity must be set before Company(ticker) when env unset.
    identity_events = []
    class IdentityCompany:
        def __init__(self, ticker):
            identity_events.append(("Company", ticker))
            self.ticker = ticker
        def get_filings(self, form=None):
            return [FakeFiling(
                "000IDENTITY", date(2025, 12, 18), sample_10k_html,
                date(2025, 11, 2), "10-K",
            )]
    saved_env_identity = {
        key: os.environ.pop(key, None)
        for key in ("EDGAR_IDENTITY", "SEC_USER_AGENT")
    }
    try:
        with (
            mock.patch.object(
                filing_text.edgar, "set_identity",
                side_effect=lambda identity: identity_events.append(
                    ("set_identity", identity)
                ),
            ),
            mock.patch.object(
                filing_text.edgar, "Company",
                side_effect=lambda ticker: IdentityCompany(ticker),
            ),
        ):
            identity_result = filing_text.fetch_annual_filing_narrative(
                "AVGO", form_type="10-K"
            )
    finally:
        for key, value in saved_env_identity.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    check("SEC EDGAR identity: set_identity called before Company(ticker), fallback when EDGAR_IDENTITY unset",
          len(identity_events) >= 2
          and identity_events[0][0] == "set_identity"
          and "@" in str(identity_events[0][1])
          and identity_events[0][1] == filing_text.DEFAULT_SEC_IDENTITY
          and identity_events[1] == ("Company", "AVGO")
          and identity_result["accession_number"] == "000IDENTITY",
          str(identity_events))
    identity_events.clear()
    try:
        os.environ["EDGAR_IDENTITY"] = "Custom Analyst custom@example.com"
        os.environ.pop("SEC_USER_AGENT", None)
        with (
            mock.patch.object(
                filing_text.edgar, "set_identity",
                side_effect=lambda identity: identity_events.append(
                    ("set_identity", identity)
                ),
            ),
            mock.patch.object(
                filing_text.edgar, "Company",
                side_effect=lambda ticker: IdentityCompany(ticker),
            ),
        ):
            filing_text.fetch_annual_filing_narrative("AVGO", form_type="10-K")
    finally:
        for key, value in saved_env_identity.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    check("SEC EDGAR identity: EDGAR_IDENTITY env override honored",
          identity_events
          and identity_events[0] == ("set_identity", "Custom Analyst custom@example.com"),
          str(identity_events))

    # ----------------------------------------------- saved assumptions CRUD
    with tempfile.TemporaryDirectory() as tmp:
        assump_db = Path(tmp) / "assumptions_ui.db"
        app.init_db(assump_db)
        original_get_connection = app.get_connection

        def _assumption_connection():
            conn = sqlite3.connect(assump_db)
            conn.row_factory = sqlite3.Row
            return conn

        app.get_connection = _assumption_connection
        try:
            saved = app.save_ticker_assumptions("AVGO", {
                "discount_rate": 0.09, "dcf_growth_rate": 0.12,
                "terminal_growth": 0.025, "use_real_fcf": True,
                "graham_growth_g": 8.0, "target_buy_price": 180.0,
                "min_mos_pct": 15.0,
            })
            check("Saved assumptions: save/load",
                  saved["ticker"] == "AVGO"
                  and app.load_ticker_assumptions("AVGO")["use_real_fcf"] == 1
                  and app.load_all_ticker_assumptions().get("AVGO") is not None,
                  str(saved))
            removed = app.reset_ticker_assumptions("AVGO")
            check("Saved assumptions: reset/delete",
                  removed and app.load_ticker_assumptions("AVGO") is None)
        finally:
            app.get_connection = original_get_connection

    # ---------------------------------------------------------------- ranking
    company_count = len(companies)
    adr_count = sum(1 for item in companies if item["security_type"] == "ADR")
    ranking = app.cached_rank("margin_of_safety")
    check(f"ranking: {company_count} แถว เรียง 1..{company_count}",
          len(ranking) == company_count
          and [row["rank"] for row in ranking] == list(range(1, company_count + 1)),
          str(len(ranking)))
    frame = app.ranking_frame(ranking, "margin_of_safety")
    check("ranking_frame: คอลัมน์ Rank/Ticker/Model + formatted model",
          {"Rank", "Ticker", "Model"} <= set(frame.columns)
          and frame[frame["Ticker"] == "JPM"].iloc[0]["Model"] == "Bank")

    full_rows = app.ranking_full_rows("Quality (%)", "ทั้งหมด", "ทั้งหมด")
    required_columns = {
        "Ticker", "Capital Model", "Close Price", "Target Buy", "ห่างจากเป้า (%)",
        "Quality (%)", "Quality Grade", "Valuation (%)", "Valuation Grade",
        "ROIC (%)", "EV/EBITDA", "FCF Yield (%)", "Div Yield (%)", "DCF MoS (%)",
        "DCF Verdict", "Graham Verdict", "สถานะเข้าซื้อ",
    }
    check("Stock Ranking: มีคอลัมน์ครบตามสเปก Phase 2",
          bool(full_rows) and required_columns <= set(full_rows[0]), str(full_rows[:1]))
    check(f"Stock Ranking: filter Security Type = ADR ({adr_count})",
          len(app.ranking_full_rows("Quality (%)", "ทั้งหมด", "ADR")) == adr_count)
    bank_count = sum(1 for item in companies if item["capital_model"] == "bank")
    check(f"Stock Ranking: filter Capital Model = bank ({bank_count})",
          len(app.ranking_full_rows("Quality (%)", "bank", "ทั้งหมด")) == bank_count)
    check("Stock Ranking: ครบทุก ticker ใน DB",
          {row["Ticker"] for row in full_rows} == {item["ticker"] for item in companies},
          str(sorted(row["Ticker"] for row in full_rows)))
    check("Stock Ranking: ทุกช่อง None → '-'",
          all(
              value not in (None, "nan", "None")
              for row in full_rows
              for value in row.values()
          ))

    for criterion in ("roic", "roe", "forward_pe", "trailing_pe", "trailing_peg", "forward_peg"):
        rows = app.cached_rank(criterion)
        check(f"ranking criterion '{criterion}': ครบ {company_count} แถว",
              len(rows) == company_count, str(len(rows)))

    scorecard_rows = app.cached_ranking_scorecard()
    scorecard_cols = [label for _, label in app.RANKING_SCORECARD_COLUMNS]
    check("Stock Ranking scorecard: 33 rows, Rank→Ticker→ประเภทธุรกิจ, no Model column",
          len(scorecard_rows) == company_count
          and scorecard_cols[:3] == ["Rank", "Ticker", "ประเภทธุรกิจ"]
          and "Model" not in scorecard_cols
          and "Composite Score" in scorecard_cols and "Coverage" in scorecard_cols
          and all(key in scorecard_cols for key in (
              "Profitability (30%)", "Business (25%)", "Balance Sheet (25%)",
              "Latest Quarter (20%)", "Valuation / MOS (25%)")),
          str(scorecard_cols[:8]))
    _incomplete = [r["ticker"] for r in scorecard_rows if not r["coverage_complete"]]
    check("Stock Ranking scorecard: coverage <50% pushed to bottom; bank D/E exempt",
          {r["ticker"] for r in scorecard_rows[-3:]} == set(_incomplete)
          and set(_incomplete) == {"SPCX", "ARCC", "MUFG"}
          and all(next(r for r in scorecard_rows if r["ticker"] == t)["metrics"]["de_ratio"]["status"]
                  == "ยกเว้น" for t in ("ARCC", "JPM", "MUFG"))
          and all(r["business_type"] for r in scorecard_rows),
          str((_incomplete, scorecard_rows[-1]["business_type"])))
    _summary = app.ranking_summary_html(scorecard_rows, "composite")
    check("Stock Ranking summary bar: sort + 75/25 weights + complete/incomplete counts",
          "เรียงตาม:" in _summary and "75%" in _summary and "25%" in _summary
          and "30/33" in _summary and "3 ตัว" in _summary,
          _summary[:220])
    check("Valuation Engine status badges: green/amber/red/gray + gray reference labels",
          app.classify_valuation_status(120.0, 100.0)["color"] == "green"
          and app.classify_valuation_status(100.0, 100.0)["color"] == "amber"
          and app.classify_valuation_status(80.0, 100.0)["color"] == "red"
          and app.classify_valuation_status(None, 100.0)["color"] == "gray"
          and "ข้อมูลอ้างอิง" in app.valuation_inline_badge_html(None, None, reference=True)
          and "val-status-card green" in app.valuation_status_card_html("DCF", 120.0, 100.0),
          "badge classification failed")

    # ------------------------------------------------ Yahoo snapshot (mock)
    class FakeYahooTicker:
        info = {
            "sector": "Technology",
            "industry": "Semiconductors",
            "currentPrice": 123.45,
            "previousClose": 120.00,
            "fiftyTwoWeekLow": 80.0,
            "fiftyTwoWeekHigh": 150.0,
            "marketCap": 1_720_000_000_000,
            "beta": 1.5,
            "dividendYield": 0.01,
            "targetMeanPrice": 140.0,
            "targetLowPrice": 110.0,
            "targetHighPrice": 175.0,
            "recommendationKey": "buy",
            "numberOfAnalystOpinions": 32,
            "dividendRate": 2.36,
            "fiveYearAvgDividendYield": 2.5,
            "exDividendDate": pd.Timestamp("2026-12-21"),
            "mostRecentQuarter": pd.Timestamp("2026-09-30"),
        }

        @property
        def fast_info(self):
            return {}

        @property
        def calendar(self):
            return {"Earnings Date": [date(2026, 12, 20)]}

        def get_earnings_dates(self, limit=8):
            index = pd.to_datetime(["2026-09-30", "2026-12-20", "2027-01-28"])
            return pd.DataFrame(
                {"Reported EPS": [3.5, np.nan, np.nan],
                 "EPS Estimate": [3.4, 4.0, 4.2]},
                index=index,
            )

    original_ticker = app.yf.Ticker
    app.yf.Ticker = lambda ticker: FakeYahooTicker()
    app._fetch_yahoo_snapshot.clear()
    try:
        snapshot = app._fetch_yahoo_snapshot("TEST")
    finally:
        app.yf.Ticker = original_ticker
        app._fetch_yahoo_snapshot.clear()
    check("Yahoo snapshot: latest/next earnings",
          snapshot is not None
          and snapshot["latest_earnings_date"] == "2026-09-30"
          and snapshot["next_earnings_date"] == "2026-12-20",
          str(snapshot))
    check("Yahoo snapshot: daily change + target fields",
          snapshot is not None
          and abs(snapshot["change_pct"] - 2.875) < 1e-9
          and snapshot["target_mean"] == 140.0
          and snapshot["recommendation"] == "buy"
          and snapshot["analyst_count"] == 32
          and snapshot["dividend_rate"] == 2.36
          and snapshot["five_year_avg_yield"] == 2.5
          and snapshot["ex_dividend_date"] == "2026-12-21")
    helper_dividend_rows = [
        {"ex_date": "2025-06-15", "fiscal_year": 2025, "amount": 1.0,
         "currency": "USD", "price_on_ex_date": 20.0,
         "price_date_used": "2025-06-13", "yield_on_ex_date_pct": 5.0,
         "pay_date": None},
        {"ex_date": "2025-03-15", "fiscal_year": 2025, "amount": 0.5,
         "currency": "USD", "price_on_ex_date": 25.0,
         "price_date_used": "2025-03-14", "yield_on_ex_date_pct": 2.0,
         "pay_date": None},
        {"ex_date": "2024-12-15", "fiscal_year": 2024, "amount": 1.0,
         "currency": "USD", "price_on_ex_date": 10.0,
         "price_date_used": "2024-12-13", "yield_on_ex_date_pct": 10.0,
         "pay_date": None},
    ]
    annual_helper_frame = app.build_dividend_annual_summary(helper_dividend_rows)
    payout_helper_frame = app.build_dividend_payout_frame(helper_dividend_rows)
    check("Dividend display: annual summary + per-payout frame helpers",
          list(annual_helper_frame.columns) == [
              "Year", "Annual DPS", "Dividends Count",
              "Year-End Price", "Annual Yield %"]
          and list(annual_helper_frame["Year"]) == [2025, 2024]
          and annual_helper_frame.iloc[0]["Annual DPS"] == "1.50"
          and annual_helper_frame.iloc[0]["Dividends Count"] == 2
          and annual_helper_frame.iloc[0]["Year-End Price"] == "20.00"
          and annual_helper_frame.iloc[0]["Annual Yield %"] == "7.50%"
          and list(payout_helper_frame.columns) == [
              "Ex-Date", "Pay Date (N/A)", "Amount", "Currency",
              "Price on Ex-Date", "Yield on Ex-Date (%)"]
          and list(payout_helper_frame["Pay Date (N/A)"]) == ["N/A", "N/A", "N/A"],
          str((annual_helper_frame.to_dict("records"),
               payout_helper_frame.to_dict("records"))))
    fallback_latest, fallback_next = app.extract_earnings_dates(
        pd.DataFrame(), {"Earnings Date": [date(2027, 1, 28)]},
        {"mostRecentQuarter": pd.Timestamp("2026-09-30")},
    )
    check("Yahoo earnings fallback: mostRecentQuarter + calendar",
          fallback_latest == "2026-09-30" and fallback_next == "2027-01-28",
          f"{fallback_latest}/{fallback_next}")
    check("Market cap format: T/B",
          app.format_market_cap(1_720_000_000_000) == "$1.72T"
          and app.format_market_cap(450_200_000_000) == "$450.20B")
    check("Earnings line format ตรงตามสเปก",
          app.format_earnings_line(snapshot).startswith("📅 วันประกาศงบล่าสุด: 2026-09-30")
          and "2026-12-20" in app.format_earnings_line(snapshot)
          and "แหล่งข้อมูล: Yahoo Finance" in app.format_earnings_line(snapshot))

    # ----------------------------------------------- 6-K notes + dual series
    audited = app.latest_audited_period("TSM")
    check("audited period TSM = 2025-12-31 (20-F)",
          audited is not None and audited["period_end"] == "2025-12-31"
          and audited["form"] == "20-F", str(audited))
    sixk_note = app._sixk_note("TSM")
    check("ข้อความ 6-K ระบุรอบสอบบัญชีล่าสุด + 6-K*",
          "2025-12-31 (20-F)" in sixk_note and "6-K*" in sixk_note
          and "ยังไม่ผ่านการสอบบัญชี" in sixk_note, sixk_note)
    no_quarter = app._no_quarter_note("TSM", "งบกระแสเงินสด")
    check("ข้อความ quarterly ว่าง: กล่องเดียว + ระบุประเภทงบ",
          "2025-12-31 (20-F)" in no_quarter
          and "ไม่เปิดเผยงบกระแสเงินสดรายไตรมาส" in no_quarter, no_quarter)

    check("safe ratio: NULL → None", app._safe_ratio(None, 10) is None)
    check("safe ratio: หารด้วย 0 → None", app._safe_ratio(10, 0) is None)
    dual_is = app.load_dual_series("AVGO", "IS", "annual", 10, None)
    check("dual IS: exact 5-series order Revenue→Gross Profit→Operating Income→Pretax Income→Net Income",
          list(dual_is["left"].columns) ==
          ["Revenue", "Gross Profit", "Operating Income", "Pretax Income", "Net Income"],
          str(list(dual_is["left"].columns)))
    check("dual IS: % Margin exact 3-series order + Diluted EPS data preserved",
          list(dual_is["margin"].columns) ==
          ["Gross Margin (%)", "Operating Margin (%)", "Net Margin (%)"]
          and list(dual_is["eps"].columns) == ["Diluted EPS (USD)"],
          f"{list(dual_is['margin'].columns)} | {list(dual_is['eps'].columns)}")
    check("dual IS: margin อยู่ในช่วง -100..100%",
          dual_is["margin"].stack().dropna().between(-100, 100).all())
    dual_bs = app.load_dual_series("AVGO", "BS", "annual", 10, None)
    check("dual BS: exact 5-series order Assets→Liabilities→Equity→Cash→Debt",
          list(dual_bs["left"].columns) ==
          ["Total Assets", "Total Liabilities", "Total Equity",
           "Cash & Equivalents", "Total Debt"],
          str(list(dual_bs["left"].columns)))
    check("dual BS: Cash/Debt และ Debt-to-Equity data เดิมยังอยู่",
          list(dual_bs["cash_debt"].columns) == ["Cash & Equivalents", "Total Debt"]
          and list(dual_bs["debt_equity"].columns) == ["Debt-to-Equity (%)"]
          and dual_bs["cash_debt_heading"] == "USD Millions",
          f"{list(dual_bs['cash_debt'].columns)} | {dual_bs['cash_debt_heading']}")
    check("dual BS TSM: หัวกราฟ Cash/Debt ใช้ TWD Millions",
          app.load_dual_series("TSM", "BS", "annual", 10, None)["cash_debt_heading"]
          == "TWD Millions")
    dual_cf = app.load_dual_series("AVGO", "CF", "annual", 10, None)
    check("dual CF: exact 5-series order OCF→FCF→CapEx→Investing→Financing",
          list(dual_cf["left"].columns) ==
          ["Operating Cash Flow", "Free Cash Flow", "CapEx",
           "Investing Cash Flow", "Financing Cash Flow"]
          and list(dual_cf["shareholder"].columns) ==
          ["Dividends Paid", "Buybacks", "Free Cash Flow (FCF)"]
          and {"FCF Margin (%)", "FCF Conversion (%)"} <= set(dual_cf["right"].columns)
          and "Net Income" in dual_cf["payout"].columns,
          f"{list(dual_cf['left'].columns)} | {list(dual_cf['shareholder'].columns)}")
    # Chart builder: exact trace order, visible legend, matching palette (annual + quarterly)
    is_colors = app.STATEMENT_CHART_COLORS
    for view, kw in (("annual", {"years": 10}), ("quarterly", {"quarters": 4})):
        is_data = app.load_dual_series("AVGO", "IS", view, **kw)
        is_bar = app.build_statement_chart_figure(
            is_data["left"], "กราฟแท่ง", colors=is_colors
        )
        is_margin = app.build_statement_chart_figure(
            is_data["margin"], "กราฟเส้น", colors=is_colors
        )
        bar_colors = {trace.name: trace.marker.color for trace in is_bar.data}
        margin_colors = {trace.name: trace.line.color for trace in is_margin.data}
        check(f"IS {view}: Chart 1/2 exact trace order + visible legend + matching palette",
              [trace.name for trace in is_bar.data]
              == ["Revenue", "Gross Profit", "Operating Income",
                  "Pretax Income", "Net Income"]
              and [trace.name for trace in is_margin.data]
              == ["Gross Margin (%)", "Operating Margin (%)", "Net Margin (%)"]
              and bool(is_bar.layout.showlegend)
              and bool(is_margin.layout.showlegend)
              and is_bar.layout.legend.traceorder == "normal"
              and margin_colors["Gross Margin (%)"] == bar_colors["Gross Profit"]
              and margin_colors["Operating Margin (%)"] == bar_colors["Operating Income"]
              and margin_colors["Net Margin (%)"] == bar_colors["Net Income"],
              f"{[t.name for t in is_bar.data]} | {margin_colors}")
        bs_data = app.load_dual_series("AVGO", "BS", view, **kw)
        bs_figure = app.build_statement_chart_figure(
            bs_data["left"], "กราฟแท่ง", colors=is_colors
        )
        check(f"BS {view}: main chart exact 5-series order",
              [trace.name for trace in bs_figure.data]
              == ["Total Assets", "Total Liabilities", "Total Equity",
                  "Cash & Equivalents", "Total Debt"]
              and bool(bs_figure.layout.showlegend),
              str([trace.name for trace in bs_figure.data]))
        cf_data = app.load_dual_series("AVGO", "CF", view, **kw)
        cf_figure = app.build_statement_chart_figure(
            cf_data["left"], "กราฟแท่ง", colors=is_colors
        )
        check(f"CF {view}: main chart exact 5-series order",
              [trace.name for trace in cf_figure.data]
              == ["Operating Cash Flow", "Free Cash Flow", "CapEx",
                  "Investing Cash Flow", "Financing Cash Flow"],
              str([trace.name for trace in cf_figure.data]))

    # ------------------------------------------- check_sec_updates (mocked)
    class FakeFiling:
        def __init__(self, accession, form):
            self.accession_no = accession
            self.form = form
            self.filing_date = "2026-12-01"

    class FakeCompany:
        def __init__(self, ticker):
            self.ticker = ticker

        def get_filings(self, form=None):
            return [FakeFiling("old-acc", form), FakeFiling(f"new-{form}", form)]

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "updates.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE companies (ticker TEXT, is_active INTEGER)")
        conn.execute("CREATE TABLE sec_filings (accession_number TEXT)")
        conn.execute("INSERT INTO companies VALUES ('FAKE', 1)")
        conn.execute("INSERT INTO sec_filings VALUES ('old-acc')")
        conn.commit()
        conn.close()

        original_company = ingestor.EdgarCompany
        original_sleep = ingestor.time.sleep
        ingestor.EdgarCompany = lambda ticker: FakeCompany(ticker)
        ingestor.time.sleep = lambda _seconds: None
        try:
            result = ingestor.check_sec_updates(db_path=db_path, tickers=["FAKE"], latest_per_form=5)
        finally:
            ingestor.EdgarCompany = original_company
            ingestor.time.sleep = original_sleep
        check("check_sec_updates: ตรวจ metadata 8 รายการ",
              result["checked"] == 8, str(result["checked"]))
        check("check_sec_updates: พบเอกสารใหม่ 4 รายการ (ไม่นับ old)",
              result["has_updates"] and len(result["updates"]) == 4
              and all(item["accession"].startswith("new-") for item in result["updates"]),
              str(result["updates"]))

    # ------------------------------------- filing form_type allow/deny
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "forms.db"
        ingestor.init_db(db_path)
        conn = ingestor.get_connection(db_path)
        conn.execute(
            "INSERT INTO companies(ticker, cik, company_name, security_type, reporting_currency)"
            " VALUES ('TSM', '0001046179', 'Taiwan Semiconductor', 'ADR', 'TWD')"
        )
        conn.commit()
        filing = types.SimpleNamespace(url="https://www.sec.gov/fake")

        def make_filing(form_type, accession):
            return ingestor._FilingFacts(
                filing=filing, accession=accession, form_type=form_type,
                filed_date=date(2026, 1, 1), period_end=None,
                raw_facts=[], status="parsed",
            )

        skipped = ingestor._upsert_filing(conn, "TSM", make_filing("S-1", "acc-s1"))
        conn.commit()
        check("form_type ที่ไม่รองรับ: ข้ามอย่างปลอดภัย",
              skipped is None and conn.execute(
                  "SELECT COUNT(*) FROM sec_filings WHERE accession_number='acc-s1'"
              ).fetchone()[0] == 0)
        allowed_id = ingestor._upsert_filing(conn, "TSM", make_filing("6-k/a", "acc-6ka"))
        conn.commit()
        row = conn.execute(
            "SELECT form_type, is_amendment, period_type FROM sec_filings"
            " WHERE accession_number='acc-6ka'"
        ).fetchone()
        conn.close()
        check("form_type 6-K/A: normalize + บันทึกสำเร็จ",
              allowed_id is not None and row is not None
              and row[0] == "6-K/A" and row[1] == 1 and row[2] == "Q",
              str(row))
        check("ALLOWED_FORM_TYPES ครบ 40-F/A + 6-K/A",
              {"40-F/A", "6-K/A"} <= ingestor.ALLOWED_FORM_TYPES)

    # ------------------------------------------ macro backfill (mocked)
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "macro.db"
        ingestor.init_db(db_path)
        fake_points = [(date(2026, 1, 1), 1.0), (date(2026, 1, 2), 2.0)]
        fake_ohlc = [
            {"observation_date": "2026-01-01", "open": 1.0, "high": 1.2,
             "low": 0.8, "close": 1.0},
            {"observation_date": "2026-01-02", "open": 1.0, "high": 2.2,
             "low": 1.0, "close": 2.0},
        ]
        original_yf = ingestor._yf_ohlc_history
        original_fred = ingestor._fred_history
        original_fear = ingestor._fear_greed_history
        ingestor._yf_ohlc_history = lambda symbol, period="1y": list(fake_ohlc)
        ingestor._fred_history = lambda series, days=365: list(fake_points)
        ingestor._fear_greed_history = lambda days=365: list(fake_points)
        try:
            stats = ingestor.backfill_macro_history(db_path=db_path)
            second = ingestor.backfill_macro_history(db_path=db_path)
        finally:
            ingestor._yf_ohlc_history = original_yf
            ingestor._fred_history = original_fred
            ingestor._fear_greed_history = original_fear
        conn = sqlite3.connect(db_path)
        total = conn.execute("SELECT COUNT(*) FROM macro_rates").fetchone()[0]
        total_ohlc = conn.execute("SELECT COUNT(*) FROM macro_ohlc").fetchone()[0]
        per_series = dict(conn.execute(
            "SELECT series_code, COUNT(*) FROM macro_rates GROUP BY series_code"
        ).fetchall())
        conn.close()
        check("macro backfill: 8 series ใน rates + 6 series OHLC",
              stats["rows"] == 16 and total == 16
              and stats.get("ohlc_rows") == 12 and total_ohlc == 12
              and set(per_series) == {
                  "DGS10", "IXIC", "GSPC", "GOLD", "BTC", "VIX", "AAA", "FEAR_GREED"
              },
              str(per_series))
        check("macro backfill: รันซ้ำไม่เพิ่มข้อมูล (UPSERT)",
              second["rows"] == 16 and total == 16, str(total))

    # ------------------------------------------------ logo fallback (mocked)
    class FakeResponse:
        def __init__(self, status_code, content=b"", content_type="image/png", text=""):
            self.status_code = status_code
            self.content = content
            self.headers = {"Content-Type": content_type}
            self.text = text

    def png_bytes(size):
        buffer = io.BytesIO()
        Image.new("RGBA", (size, size), (20, 40, 80, 255)).save(buffer, format="PNG")
        return buffer.getvalue()

    def fake_get(url, **_kwargs):
        if url == "https://example.com":
            return FakeResponse(200, text='<html><link rel="apple-touch-icon" sizes="16x16" href="/tiny.png"></html>', content_type="text/html")
        if url.endswith("/tiny.png"):
            return FakeResponse(200, png_bytes(16))
        if "google.com/s2/favicons" in url:
            return FakeResponse(200, png_bytes(128))
        return FakeResponse(404, content_type="text/plain")

    with tempfile.TemporaryDirectory() as tmp:
        original_db = ingestor.DEFAULT_DB_PATH
        original_get = ingestor.requests.get
        ingestor.DEFAULT_DB_PATH = str(Path(tmp) / "db.sqlite")
        ingestor.requests.get = fake_get
        try:
            logo_path = ingestor._download_logo("TEST", "https://example.com", force=True)
        finally:
            ingestor.DEFAULT_DB_PATH = original_db
            ingestor.requests.get = original_get
        check("logo fallback: ใช้ Google 128 เมื่อแหล่งแรกเล็ก/404",
              bool(logo_path) and Path(logo_path).exists()
              and min(Image.open(logo_path).size) >= 48, str(logo_path))

    # ------------------------------------------- price indicators + figure
    index = pd.date_range("2024-01-01", periods=80, freq="D")
    price_series = pd.Series(np.linspace(100.0, 180.0, 80), index=index)
    ema20 = app.compute_ema(price_series, 20)
    check("EMA(20): ค่าคงเหลือครบและเป็นบวก",
          len(ema20) == 80 and ema20.notna().sum() > 0 and ema20.iloc[-1] > 0,
          str(ema20.tail(2).to_dict()))
    macd_line, signal_line, histogram = app.compute_macd(price_series)
    check("MACD(12,26,9): ผลต่าง Histogram = MACD - Signal",
          len(macd_line) == 80
          and np.allclose((macd_line - signal_line).dropna(), histogram.dropna()))
    rsi = app.compute_rsi(price_series, 14)
    check("RSI(14): อยู่ในช่วง 0–100",
          rsi.dropna().between(0, 100).all(), str(rsi.dropna().tail(2).to_dict()))

    frame = pd.DataFrame(
        {
            "Open": price_series.shift(1).fillna(price_series.iloc[0]),
            "High": price_series + 1.0,
            "Low": price_series - 1.0,
            "Close": price_series,
            "Volume": np.linspace(1_000_000, 2_000_000, 80),
        },
        index=index,
    )
    figure = app.build_price_figure(frame, "TEST", "1D", [20, 50])
    trace_types = [trace.type for trace in figure.data] if figure is not None else []
    check("Plotly 4 ชั้น: Candlestick + Volume + MACD + RSI",
          figure is not None
          and "candlestick" in trace_types
          and trace_types.count("bar") >= 2
          and trace_types.count("scatter") >= 4,
          str(trace_types))
    check("Plotly: ซ่อน rangeslider และมี rangebreaks วันหยุด (1D)",
          figure is not None
          and bool(getattr(figure.layout.xaxis.rangeslider, "visible", False)) is False
          and len(getattr(figure.layout.xaxis, "rangebreaks", ())) >= 1)
    check("RSI มีเส้น 70/30",
          figure is not None
          and {70.0, 30.0} <= {float(shape.y0) for shape in figure.layout.shapes
                              if shape.type == "line" and shape.y0 is not None})
    check("กราฟราคา: ข้อมูล < 26 แท่งคืน None",
          app.build_price_figure(frame.head(10), "TEST", "1D", [20]) is None)
    check("Timeframe ALL = interval 1d / period max",
          app.PRICE_TIMEFRAMES.get("ALL") == {"interval": "1d", "period": "max"},
          str(app.PRICE_TIMEFRAMES.get("ALL")))
    check("Yahoo attribution = 'Powered by Yahoofinance'",
          app.PRICE_SOURCE_LABEL == "Powered by Yahoofinance",
          app.PRICE_SOURCE_LABEL)
    sqlite_ohlcv = app.load_ohlcv_from_sqlite("AVGO", "1D")
    check("Price OHLCV: hydrate daily bars immediately from SQLite market_daily",
          sqlite_ohlcv is not None and not sqlite_ohlcv.empty
          and list(sqlite_ohlcv.columns) == ["Open", "High", "Low", "Close", "Volume"]
          and sqlite_ohlcv[["Open", "High", "Low", "Close"]].notna().all().all()
          and (sqlite_ohlcv["High"] >= sqlite_ohlcv["Low"]).all(),
          str(None if sqlite_ohlcv is None else sqlite_ohlcv.tail(1).to_dict("records")))
    original_load_ohlcv = app.load_ohlcv
    auto_calls = []
    fetched_price_frame = frame.copy()
    old_skip_yahoo = os.environ.pop("STOCK_APP_SKIP_YAHOO_SNAPSHOT", None)
    old_skip_price = os.environ.pop("STOCK_APP_SKIP_PRICE_HISTORY", None)
    old_skip_chart = os.environ.pop("STOCK_APP_SKIP_PRICE_CHART", None)
    try:
        app.load_ohlcv = lambda ticker, tf: (
            auto_calls.append((ticker, tf)) or fetched_price_frame
        )
        auto_state = {}
        first_auto = app.get_price_history_for_chart("AVGO", "1D", state=auto_state)
        first_auto_calls = list(auto_calls)
        second_auto = app.get_price_history_for_chart("AVGO", "1D", state=auto_state)
        calls_after_same_tf = list(auto_calls)
        app.get_price_history_for_chart("AVGO", "1W", state=auto_state)
        calls_after_tf_switch = list(auto_calls)
        os.environ["STOCK_APP_SKIP_PRICE_HISTORY"] = "1"
        skip_state = {}
        skipped_auto = app.get_price_history_for_chart("AVGO", "1D", state=skip_state)
        calls_after_skip = list(auto_calls)
    finally:
        app.load_ohlcv = original_load_ohlcv
        if old_skip_yahoo is not None:
            os.environ["STOCK_APP_SKIP_YAHOO_SNAPSHOT"] = old_skip_yahoo
        else:
            os.environ.pop("STOCK_APP_SKIP_YAHOO_SNAPSHOT", None)
        if old_skip_price is not None:
            os.environ["STOCK_APP_SKIP_PRICE_HISTORY"] = old_skip_price
        else:
            os.environ.pop("STOCK_APP_SKIP_PRICE_HISTORY", None)
        if old_skip_chart is not None:
            os.environ["STOCK_APP_SKIP_PRICE_CHART"] = old_skip_chart
        else:
            os.environ.pop("STOCK_APP_SKIP_PRICE_CHART", None)
    check("Price chart: auto-fetch once per (ticker, timeframe) + no refetch on rerun",
          first_auto is not None and not first_auto.empty
          and second_auto is first_auto
          and first_auto_calls == [("AVGO", "1D")]
          and calls_after_same_tf == [("AVGO", "1D")]
          and calls_after_tf_switch == [("AVGO", "1D"), ("AVGO", "1W")]
          and bool(auto_state.get("price_chart_auto_synced_AVGO_1D"))
          and bool(auto_state.get("price_chart_auto_synced_AVGO_1W")),
          str((first_auto_calls, calls_after_same_tf, calls_after_tf_switch)))
    check("Price chart: offline skip env uses SQLite hydration without network fetch",
          len(calls_after_skip) == 2
          and skipped_auto is not None and not skipped_auto.empty
          and list(skipped_auto.columns) == ["Open", "High", "Low", "Close", "Volume"]
          and bool(skip_state.get("price_chart_auto_synced_AVGO_1D")),
          str((calls_after_skip, None if skipped_auto is None else len(skipped_auto))))

    # ------------------------------------------------------------ render test
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        AppTest = None

    if AppTest is None:
        check("AppTest พร้อมใช้งาน", False, "streamlit.testing.v1.AppTest ไม่พบ")
    else:

        def metric_text(runner, label: str):
            for element in runner.metric:
                if element.label == label:
                    return element.value
            return None

        def fin_html_value(runner, label: str, cls: str = "fin-snap-val"):
            """R5.6: อ่านค่าจาก HTML card (fin-snap-val / fin-sec-kpi-val)."""
            joined = " ".join(str(item.value) for item in runner.markdown)
            match = re.search(
                re.escape(label)
                + r'.{0,400}?class="[^"]*' + cls
                + r'[^"]*"[^>]*>([^<]+)<',
                joined,
                flags=re.S,
            )
            return match.group(1).strip() if match else None

        # ---- Auto Yahoo market hydration + one-time auto-sync (offline mocked) ----
        hydrated_avgo = app.load_market_snapshot_from_sqlite("AVGO")
        check("Yahoo hydration: market_daily -> snapshot card fields immediately",
              hydrated_avgo.get("price") is not None
              and hydrated_avgo.get("market_cap") is not None
              and hydrated_avgo.get("beta") is not None
              and hydrated_avgo.get("forward_eps") is not None
              and hydrated_avgo.get("growth_estimate") is not None
              and hydrated_avgo.get("dividend_rate") is not None
              and hydrated_avgo.get("dividend_yield") is not None
              and str(hydrated_avgo.get("sector") or "") != "",
              str({k: hydrated_avgo.get(k) for k in (
                  "price", "market_cap", "beta", "forward_eps",
                  "growth_estimate", "dividend_rate", "dividend_yield")}))
        with tempfile.TemporaryDirectory() as tmp_yahoo:
            yahoo_db = Path(tmp_yahoo) / "auto_yahoo.db"
            ingestor.init_db(yahoo_db)
            seed_conn = ingestor.get_connection(yahoo_db)
            try:
                seed_conn.execute(
                    "INSERT INTO companies(ticker, cik, company_name, security_type,"
                    " reporting_currency) VALUES ('AVGO','0001730168','Broadcom','US','USD')"
                )
                seed_conn.execute(
                    "INSERT INTO market_daily(ticker, price_date, close_price_local,"
                    " fx_to_usd, close_price_usd, market_cap_usd, beta, forward_eps_usd,"
                    " growth_estimate, yahoo_dividend_yield_pct, yahoo_dividend_rate,"
                    " source, fetch_status) VALUES"
                    " ('AVGO','2026-12-11',350.8,1.0,350.8,1600000000000,1.5,30.0,"
                    " 0.80,0.80,2.80,'yfinance','OK')"
                )
                seed_conn.commit()
            finally:
                seed_conn.close()
            orig_get_conn = app.get_connection
            orig_pipeline = app.pipeline_market_daily
            orig_fetch = app._fetch_yahoo_snapshot
            orig_clear = app._clear_market_dependent_caches
            old_skip_env = os.environ.pop("STOCK_APP_SKIP_YAHOO_SNAPSHOT", None)
            calls = {"pipeline": 0, "fetch": 0}
            mock_snapshot = {
                "sector": "Technology", "industry": "Semiconductors",
                "price": 355.29, "change_pct": 1.28,
                "low_52w": 278.0, "high_52w": 495.0,
                "market_cap": 1696023052288.0, "beta": 1.503,
                "dividend_yield": 0.82, "dividend_rate": 2.88,
                "five_year_avg_yield": 1.21, "ex_dividend_date": "2026-12-21",
                "target_mean": 503.98, "target_low": 350.0, "target_high": 690.0,
                "recommendation": "strong_buy", "analyst_count": 47,
                "forward_eps": 30.68667, "growth_estimate": 0.846,
                "shares_outstanding": 4773629865.0, "previous_close": 350.8,
                "latest_earnings_date": "2026-12-09",
                "next_earnings_date": "2027-03-03",
            }
            try:
                app.get_connection = lambda: ingestor.get_connection(yahoo_db)
                app.pipeline_market_daily = (
                    lambda tickers: (
                        calls.__setitem__("pipeline", calls["pipeline"] + 1)
                        or {"rows": 1, "dividend_rows": 0, "errors": []}
                    )
                )
                app._fetch_yahoo_snapshot = (
                    lambda ticker: (
                        calls.__setitem__("fetch", calls["fetch"] + 1)
                        or dict(mock_snapshot)
                    )
                )
                app._clear_market_dependent_caches = lambda: None
                state = {}
                synced = app.auto_sync_yahoo_market_data("AVGO", state=state)
                first_calls = dict(calls)
                second = app.auto_sync_yahoo_market_data("AVGO", state=state)
                conn_check = ingestor.get_connection(yahoo_db)
                try:
                    row_check = dict(conn_check.execute(
                        "SELECT close_price_usd, market_cap_usd, beta,"
                        " forward_eps_usd, growth_estimate, yahoo_dividend_rate,"
                        " yahoo_dividend_yield_pct, quality_notes"
                        " FROM market_daily WHERE ticker='AVGO'"
                        " ORDER BY price_date DESC LIMIT 1"
                    ).fetchone())
                finally:
                    conn_check.close()
                hydrated_after = app.load_market_snapshot_from_sqlite("AVGO")
            finally:
                app.get_connection = orig_get_conn
                app.pipeline_market_daily = orig_pipeline
                app._fetch_yahoo_snapshot = orig_fetch
                app._clear_market_dependent_caches = orig_clear
                if old_skip_env is not None:
                    os.environ["STOCK_APP_SKIP_YAHOO_SNAPSHOT"] = old_skip_env
            check("Yahoo auto-sync: runs exactly once per ticker per session (state flag)",
                  first_calls == {"pipeline": 1, "fetch": 1}
                  and second is None
                  and calls == first_calls
                  and state.get("yahoo_auto_synced_AVGO") is True,
                  str((first_calls, calls, state)))
            check("Yahoo auto-sync: persists snapshot into SQLite market_daily + extras",
                  synced is not None
                  and abs(float(row_check["close_price_usd"]) - 355.29) < 1e-6
                  and abs(float(row_check["market_cap_usd"]) - 1696023052288.0) < 1
                  and abs(float(row_check["beta"]) - 1.503) < 1e-9
                  and abs(float(row_check["forward_eps_usd"]) - 30.68667) < 1e-6
                  and abs(float(row_check["growth_estimate"]) - 0.846) < 1e-9
                  and abs(float(row_check["yahoo_dividend_rate"]) - 2.88) < 1e-9
                  and abs(float(row_check["yahoo_dividend_yield_pct"]) - 0.82) < 1e-9
                  and "__YAHOO_SNAPSHOT_JSON__" in str(row_check["quality_notes"] or "")
                  and hydrated_after.get("target_mean") == 503.98
                  and hydrated_after.get("low_52w") == 278.0
                  and hydrated_after.get("high_52w") == 495.0
                  and hydrated_after.get("change_pct") == 1.28,
                  str(row_check))

        os.environ["STOCK_APP_SKIP_MACRO_REFRESH"] = "1"
        os.environ["STOCK_APP_SKIP_MARKET_TICKER_STRIP"] = "1"
        os.environ["STOCK_APP_SKIP_MARKET_HEATMAP"] = "1"
        os.environ["STOCK_APP_SKIP_YAHOO_PORTFOLIO_REFRESH"] = "1"
        at = AppTest.from_file(str(ROOT / "src" / "app.py"), default_timeout=90)
        at.run()
        check("render Market Overview: ไม่มี exception", len(at.exception) == 0, str(list(at.exception)))
        _market_overview_md = " ".join(str(item.value) for item in at.markdown)
        check("Market Overview: 4 stacked ticker groups 29 cards + inline SVG sparklines",
              len(at.metric) == 0
              and "market-ticker-strip" in _market_overview_md
              and _market_overview_md.count('class="market-ticker-card"') == 29
              and _market_overview_md.count("<svg") >= 29
              and _market_overview_md.count("<clipPath") >= 58
              and all(title in _market_overview_md for title in (
                  "US Markets", "Europe Markets (EU)",
                  "Asia Markets (ASIA)", "Commodities"))
              and all(name in _market_overview_md for name in (
                  "S&amp;P Futures", "Dow Futures", "Nasdaq Futures",
                  "Russell 2000 Futures", "10-Yr Bond", "VIX", "Bitcoin",
                  "AAA Corporate Yield", "FTSE 100", "CAC 40", "DAX",
                  "Euronext 100", "EURO STOXX 50", "EUR/USD", "GBP/USD",
                  "Nikkei 225", "Hang Seng", "Shanghai Composite", "KOSPI",
                  "TAIEX", "SET Index", "USD/JPY", "Crude Oil WTI",
                  "Brent Crude Oil", "Gold", "Silver", "Copper",
                  "Natural Gas", "Platinum"))
              and "aaa-yield-card" not in _market_overview_md
              and (all(tok in _market_overview_md for tok in (
                  "--fin-ticker-name", "--fin-ticker-up", "--fin-ticker-down",
                  "--fin-ticker-card", "--fin-bg"))
                  or all(color in _market_overview_md for color in (
                      "#4da6ff", "#00c805", "#ff3b30", "#161a1e", "#0e1117"))),
              str((len(at.metric), _market_overview_md[:160],
                   _market_overview_md.count("<svg"),
                   _market_overview_md.count('class="market-ticker-card"'))))
        check("Market Overview: unified strip + Sentiment Gauges + Heatmap order",
              [s.label for s in at.selectbox] == ["Theme"]
              and at.selectbox[0].value == app.DEFAULT_THEME
              and len(at.multiselect) == 0
              and "AAA Corporate Yield" in _market_overview_md
              and "aaa-yield-card" not in _market_overview_md
              and any("Market Sentiment Gauges" == str(getattr(item, "value", ""))
                      for item in at.subheader)
              and any("Portfolio & Watchlist Heatmap" == str(getattr(item, "value", ""))
                      for item in at.subheader)
              and len(at.get("plotly_chart")) >= 3
              and any(item.label == "Timeframe"
                      and list(item.options) == ["1D", "5D", "1M", "YTD"]
                      and item.value == "1D"
                      for item in at.radio),
              str((len(at.selectbox), len(at.multiselect),
                   [getattr(item, "value", "") for item in at.subheader],
                   len(at.get("plotly_chart")),
                   [(item.label, list(item.options), item.value)
                    for item in at.radio])))
        check("Market Overview: ไม่แสดงตารางสถานะหลักของหุ้น (Core TTM) แล้ว",
              len(at.dataframe) == 0
              and not any("สถานะหลักของหุ้น (Core TTM)" in str(getattr(item, "value", ""))
                          for item in at.subheader),
              str((len(at.dataframe), [getattr(item, "value", "") for item in at.subheader])))
        check("Market Overview: ไม่มีปุ่ม Refresh Macro / Check Updates (auto-refresh แทน)",
              not any("Refresh Macro" in item.label for item in at.button)
              and not any("Check Updates" in item.label or "เช็กงบใหม่จาก SEC" in item.label
                          for item in at.button),
              str([item.label for item in at.button]))
        check("sidebar: เมนู 4 หน้าตามลำดับ (R5.7: สถานะข้อมูลย้ายมาที่นี่)",
              list(at.sidebar.radio[0].options) ==
              ["Market Overview", "Stock Analysis", "Stock Ranking",
               "สถานะข้อมูล"],
              str(list(at.sidebar.radio[0].options)))

        at.sidebar.radio[0].set_value("Stock Analysis").run()
        check("render Stock Analysis: ไม่มี exception", len(at.exception) == 0, str(list(at.exception)))
        check("Stock Analysis เริ่มต้น: selectbox = เลือกหุ้น",
              at.selectbox[0].value == "เลือกหุ้น", str(at.selectbox[0].value))
        app_source = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
        check("แถบควบคุมบนสุด: single row [2.2, 2.5, 1.0] vertical_alignment=bottom",
              'st.columns([2.2, 2.5, 1.0], vertical_alignment="bottom")' in app_source
              and 'top_columns[0].selectbox(' in app_source
              and 'top_columns[1].text_input(' in app_source
              and 'top_columns[2].button("เพิ่ม / โหลด"' in app_source
              and 'top_columns[0].button(' not in app_source)
        check("หัวบริษัท: Logo 60px rounded + ชื่อ 1.9-2.1rem bold + compact metadata strip",
              "width:60px;height:60px" in app_source
              and "border-radius:14px" in app_source
              and "font-size:2rem;font-weight:700" in app_source
              and "Security Type: {security_type}" in app_source
              and "Reporting Currency: {reporting_currency}" in app_source
              and "ADR Ratio: {adr_text}" in app_source
              and "Capital Model: {capital_model}" in app_source
              and "font-size:0.84rem;line-height:1.25" in app_source
              and "font-size:0.86rem;font-weight:600" in app_source,
              "company header styles missing")
        check("Overview: oversized badge st.metric cards removed",
              'badge_columns = st.columns(' not in app_source
              and 'badge_columns[0].metric("Security Type"' not in app_source
              and 'badge_columns[1].metric("Reporting Currency"' not in app_source
              and 'badge_columns[2].metric("ADR Ratio"' not in app_source
              and 'badge_columns[3].metric(' not in app_source,
              "old badge cards still present")
        check("SEC sync timestamp helper: dd mm yy HH:MM + N/A fallback",
              app.format_sec_sync_timestamp("2026-12-15T11:28:00.000Z") == "15 12 26 11:28"
              and app.format_sec_sync_timestamp(None) == "N/A"
              and app.format_sec_sync_timestamp("") == "N/A"
              and app.format_sec_sync_timestamp("not-a-date") == "N/A"
              and app.format_sec_sync_caption({
                  "last_sec_sync_at": "2026-12-15T11:28:00.000Z",
                  "fiscal_year_end": "11-01",
              }) == "อัปเดต SEC ล่าสุด: 15 12 26 11:28 · ปิดงบปี (FYE): 11-01"
              and "อัปเดต SEC ล่าสุด: N/A · ปิดงบปี (FYE): 11-01"
              == app.format_sec_sync_caption({
                  "last_sec_sync_at": None, "fiscal_year_end": "11-01",
              }),
              "sec sync format helper")
        check("Stock Analysis เริ่มต้น: มีตัวเลือกหุ้นทั้งหมดใน DB",
              {"เลือกหุ้น", "AVGO", "TSM", "GFS", "JPM"} <= set(at.selectbox[0].options),
              str(list(at.selectbox[0].options)))
        check("Stock Analysis เริ่มต้น: ยังไม่แสดง tabs/กราฟ/metrics",
              len(at.tabs) == 0 and len(at.metric) == 0
              and not any("กราฟราคาหุ้น" in str(item.value) for item in at.markdown),
              f"tabs={len(at.tabs)} metrics={len(at.metric)}")
        check("Stock Analysis เริ่มต้น: แสดงข้อความแนะนำ",
              any("กรุณาเลือกหุ้นจากรายการด้านบน" in item.value for item in at.info),
              str([item.value for item in at.info]))
        refresh_button = next((item for item in at.button if item.label == "Refresh SEC"), None)
        check("Stock Analysis เริ่มต้น: Refresh SEC อยู่ใต้ empty-state banner + ไม่มี confirm checkbox",
              refresh_button is not None
              and not bool(getattr(refresh_button, "disabled", False))
              and not any("ยืนยัน Refresh ทุก ticker ใน companies" in str(getattr(item, "label", ""))
                          for item in at.checkbox)
              and "top_columns[3].button" not in app_source
              and "top_columns[0].button(" not in app_source,
              str((getattr(refresh_button, "disabled", None),
                   [getattr(item, "label", "") for item in at.checkbox])))
        _empty_markdown_text = " ".join(str(item.value) for item in at.markdown)
        check("Stock Analysis เริ่มต้น: ไม่มี Stock Ranking section ใน Stock Analysis",
              "Stock Rank" not in " ".join(
                  str(getattr(item, "value", "")) for item in at.subheader)
              and "stock-ranking-table" not in _empty_markdown_text
              and "?ticker=" not in _empty_markdown_text
              and [s.label for s in at.selectbox] == ["Ticker ใน DB", "Theme"]
              and any("กรุณาเลือกหุ้นจากรายการด้านบน" in str(item.value)
                      for item in at.info),
              str(([getattr(item, "value", "") for item in at.subheader],
                   [item.value[:80] for item in at.info],
                   [item.label for item in at.selectbox])))
        _empty_src_idx = app_source.index(
            "กรุณาเลือกหุ้นจากรายการด้านบน หรือพิมพ์ Ticker ใหม่แล้วกด"
        )
        _empty_block = app_source[_empty_src_idx:_empty_src_idx + 450]
        check("Stock Analysis source: Refresh SEC call immediately below empty-state st.info",
              "render_refresh_sec_button()" in _empty_block
              and app_source.index("render_refresh_sec_button()", _empty_src_idx)
                  - _empty_src_idx < 400
              and "render_stock_ranking" not in _empty_block,
              _empty_block)
        _refresh_src = app_source[
            app_source.index("def render_refresh_sec_button("):
            app_source.index("def render_market_overview_company_status(")
        ]
        check("Refresh SEC helper: smart all-DB scan (two-phase), no ranking/dataframe",
              "Refresh SEC" in _refresh_src
              and "smart_refresh_all_new_filings(" in _refresh_src
              and "build_stock_ranking_html" not in _refresh_src
              and "st.dataframe(" not in _refresh_src)
        _rank_src = app_source[
            app_source.index("def render_stock_ranking()"):
            app_source.index("# Page 2 — Stock Analysis")
        ]
        check("Stock Ranking separate menu: sort selector + HTML table all tickers, no checkbox/dataframe",
              "เรียงลำดับตาม" in _rank_src
              and "build_stock_ranking_html(" in _rank_src
              and "rows[:10]" not in _rank_src
              and ".head(10)" not in _rank_src
              and "st.dataframe(" not in _rank_src
              and "on_select" not in _rank_src
              and "selection_mode" not in app_source
              and "ranking_selected_ticker" not in app_source,
              _rank_src[:800])
        calls = []
        progress_messages = []
        original_sec_pipeline = app.pipeline_registry_sec
        original_market_pipeline = app.pipeline_market_daily
        original_sec_check = app.ingestor.check_sec_accessions_up_to_date
        original_batch = app.refresh_yahoo_portfolio_batch
        original_stamp = app.stamp_portfolio_yahoo_refresh_timestamp
        try:
            def _fake_sec_pipeline(ticker, force_refresh=False):
                calls.append(("sec", ticker, force_refresh))
                return {"gate": "NEW", "filings": 1, "canonical_rows": 1,
                        "metrics": 1, "product_summary": {"ok": True}, "errors": []}

            def _fake_market_pipeline(tickers):
                calls.append(("market", list(tickers)))
                return {"rows": 1, "dividend_rows": 1, "errors": []}

            def _fake_yahoo_batch(tickers, include_dividends=True, **kwargs):
                calls.append(("yahoo_batch", list(tickers), include_dividends))
                return {"rows": len(tickers), "dividend_rows": 1, "errors": [],
                        "per_ticker": {t: {"rows": 1, "dividend_rows": 1}
                                       for t in tickers}}

            def _fake_sec_check(ticker):
                return {"ticker": ticker, "up_to_date": ticker == "AVGO",
                        "reason": "all_latest_accessions_present" if ticker == "AVGO"
                        else "newer_accession_found"}

            def _progress(*args):
                progress_messages.append(args[-1])

            app.pipeline_registry_sec = _fake_sec_pipeline
            app.pipeline_market_daily = _fake_market_pipeline
            app.ingestor.check_sec_accessions_up_to_date = _fake_sec_check
            app.refresh_yahoo_portfolio_batch = _fake_yahoo_batch
            app.stamp_portfolio_yahoo_refresh_timestamp = lambda *a, **k: True
            app.ingest_ticker("AVGO", force_refresh=True)
            ingest_calls = list(calls)
            calls.clear()
            refresh_result = app.refresh_all_tickers(
                ["AVGO", "TSM"], progress_callback=_progress, process_ai=False
            )
            all_calls = list(calls)
        finally:
            app.pipeline_registry_sec = original_sec_pipeline
            app.pipeline_market_daily = original_market_pipeline
            app.ingestor.check_sec_accessions_up_to_date = original_sec_check
            app.refresh_yahoo_portfolio_batch = original_batch
            app.stamp_portfolio_yahoo_refresh_timestamp = original_stamp
        check("Refresh unified: single ticker SEC(force=True) then Market/Dividends",
              ingest_calls == [("sec", "AVGO", True), ("market", ["AVGO"])],
              str(ingest_calls))
        check("Refresh all 3-stage: Stage 1 Yahoo batch BEFORE SEC skip/update",
              all_calls == [
                  ("yahoo_batch", ["AVGO", "TSM"], True),
                  ("sec", "TSM", True),
              ]
              and any("Stage 1/3" in str(m) and "Yahoo: refreshed" in str(m)
                      for m in progress_messages)
              and any("SEC: up-to-date (skipped)" in str(m) for m in progress_messages)
              and any("Stage 2/3" in str(m) and "SEC: updated" in str(m)
                      for m in progress_messages),
              str((all_calls, progress_messages)))
        app_source_refresh = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
        check("Refresh unified: single stock refresh button + no separate Yahoo/Market buttons",
              "Refresh SEC" in app_source_refresh
              and "Refresh Yahoo" not in app_source_refresh
              and "Refresh Market" not in app_source_refresh
              and "def refresh_all_tickers" in app_source_refresh
              and "if add_clicked" in app_source_refresh
              and "อัปเดตข้อมูลหุ้นนี้ (Refresh SEC)" in app_source_refresh,
              "refresh button wiring")
        render_refresh_source = app_source_refresh[
            app_source_refresh.index("def render_stock_analysis"):
        ]
        check("Refresh: all-DB smart scan uses new-filing filter; single-stock force refresh separate",
              "smart_refresh_all_new_filings(" in app_source_refresh
              and "perform_add_or_load_ticker(target)" in render_refresh_source
              and "ingest_ticker(normalized, force_refresh=False)" in app_source_refresh
              and "ingest_ticker(ticker, force_refresh=True)" in render_refresh_source
              and "check_sec_updates(" not in app_source_refresh,
              "refresh block wiring")

        at.selectbox[0].set_value("AVGO").run()
        check("เลือก AVGO แล้วแสดงผลครบ", len(at.exception) == 0, str(list(at.exception)))
        check("Selected stock view: มีปุ่ม refresh เฉพาะหุ้นนี้",
              any(item.label == "อัปเดตข้อมูลหุ้นนี้ (Refresh SEC)" for item in at.button),
              str([item.label for item in at.button]))
        avgo_markdown_early = " ".join(str(item.value) for item in at.markdown)
        avgo_caption_early = " ".join(str(item.value) for item in at.caption)
        avgo_metric_labels = [item.label for item in at.metric]
        check("Overview: enlarged company header + compact inline metadata strip",
              "font-size:2rem;font-weight:700" in avgo_markdown_early
              and "width:60px;height:60px" in avgo_markdown_early
              and "Security Type: US" in avgo_markdown_early
              and "Reporting Currency: USD" in avgo_markdown_early
              and "ADR Ratio: 1" in avgo_markdown_early
              and "Capital Model:" in avgo_markdown_early
              and "Semiconductors" in avgo_markdown_early
              and not ({"Security Type", "Reporting Currency", "ADR Ratio"}
                       & set(avgo_metric_labels)),
              str(avgo_metric_labels[:12]))
        avgo_badges_now = app.load_ticker_badges("AVGO") or {}
        expected_sync_text = app.format_sec_sync_timestamp(
            avgo_badges_now.get("last_sec_sync_at")
        )
        check("Overview: SEC sync caption uses dd mm yy HH:MM",
              "อัปเดต SEC ล่าสุด:" in avgo_caption_early
              and "SEC sync: complete" not in avgo_caption_early
              and "ปิดงบปี (FYE): 11-01" in avgo_caption_early
              and re.search(r"\b\d{2} \d{2} \d{2} \d{2}:\d{2}\b",
                            avgo_caption_early) is not None
              and f"อัปเดต SEC ล่าสุด: {expected_sync_text} · ปิดงบปี (FYE): 11-01"
              in avgo_caption_early,
              str([item.value for item in at.caption][:8]))
        all_tab_labels = [tab.label for tab in at.tabs]
        financial_submenus = [
            "งบกำไรขาดทุน", "งบดุล", "งบกระแสเงินสด",
            "Dividends + Buybacks vs FCF",
        ]
        top_level_tabs = [
            label for label in all_tab_labels if label not in financial_submenus
        ]
        check("render Stock Analysis: 7 tabs + 4 financial sub-menus + AI sub-tabs + Export PDF (R5.7: ไม่มีสถานะข้อมูล)",
              top_level_tabs[:6] ==
              ["Overview", "งบการเงิน", "เจาะลึกรายได้และมาร์จิ้น",
               "Valuation Engine", "ข่าว", "AI Analysis"]
              and "🖥️ Local AI" in all_tab_labels
              and "☁️ DeepSeek API" in all_tab_labels
              and "สถานะข้อมูล" not in all_tab_labels
              and "📄 Export PDF" in all_tab_labels,
              str(all_tab_labels))
        check("งบการเงิน: 4 sub-menus exact order (IS, BS, CF, Dividends+Buybacks vs FCF)",
              [label for label in all_tab_labels if label in financial_submenus]
              == financial_submenus
              and all_tab_labels.index("งบการเงิน")
              < all_tab_labels.index("งบกำไรขาดทุน")
              < all_tab_labels.index("งบดุล")
              < all_tab_labels.index("งบกระแสเงินสด")
              < all_tab_labels.index("Dividends + Buybacks vs FCF")
              < all_tab_labels.index("เจาะลึกรายได้และมาร์จิ้น"),
              str(all_tab_labels))
        app_source = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
        check("Tabs อยู่เหนือโลโก้หุ้น",
              app_source.index("tab_overview, tab_financials") <
              app_source.index("render_company_identity(ticker, badges[\"company_name\"])"),
              "tab declaration/logo order")
        fin_section = app_source[
            app_source.index("with tab_financials:"):
            app_source.index("with tab_revenue:")
        ]
        pair_source = app_source[
            app_source.index("def render_statement_pair("):
            app_source.index("def format_enterprise_value(")
        ]
        check("งบการเงิน mapping: subtab content order + no duplicate/dropped components",
              fin_section.index("st.tabs([")
              < fin_section.index('with fin_is_tab:')
              < fin_section.index('with fin_bs_tab:')
              < fin_section.index('with fin_cf_tab:')
              < fin_section.index('with fin_div_tab:')
              and 'render_statement_pair(ticker, "IS", "งบกำไรขาดทุน", "กราฟแท่ง")'
              in fin_section
              and 'render_statement_pair(ticker, "BS", "งบดุล", "กราฟแท่ง")'
              in fin_section
              and 'render_statement_pair(ticker, "CF", "งบกระแสเงินสด", "กราฟแท่ง")'
              in fin_section
              and "render_dividends_buybacks_vs_fcf(ticker, chart_type)"
              in fin_section
              and app_source.count('render_statement_pair(ticker, "IS"') == 1
              and app_source.count('render_statement_pair(ticker, "BS"') == 1
              and app_source.count('render_statement_pair(ticker, "CF"') == 1
              and app_source.count("render_payout_section(ticker, years") == 1
              and "render_payout_section" not in pair_source
              and 'render_net_income_bridge(ticker, view="annual"' in pair_source
              and 'render_supplemental_non_gaap(ticker, view="annual"' in pair_source
              and '_fin_render_table(' in pair_source
              and '_fin_stacked_charts(' in pair_source,
              "financial sub-tab mapping")
        check("งบการเงิน: 4 sub-menu bar above stock logo/header + beneath main nav",
              app_source.index('tab_overview, tab_financials') <
              app_source.index("with tab_financials:")
              and fin_section.index("st.tabs([")
              < fin_section.index("def _render_financial_subtab_header(")
              < fin_section.index("render_compact_company_identity(")
              < fin_section.index('with fin_is_tab:')
              and fin_section.index("render_compact_company_identity(")
              < fin_section.index('render_statement_pair(ticker, "IS", "งบกำไรขาดทุน", "กราฟแท่ง")')
              and fin_section.index("render_compact_company_identity(")
              < fin_section.index('render_statement_pair(ticker, "BS", "งบดุล", "กราฟแท่ง")')
              and fin_section.index("render_compact_company_identity(")
              < fin_section.index('render_statement_pair(ticker, "CF", "งบกระแสเงินสด", "กราฟแท่ง")')
              and fin_section.index("render_compact_company_identity(")
              < fin_section.index("render_dividends_buybacks_vs_fcf(ticker, chart_type)")
              and fin_section.count('_render_financial_subtab_header("') == 4
              and fin_section.index('_render_financial_subtab_header("IS", with_chart=False)')
              < fin_section.index('render_statement_pair(ticker, "IS"')
              and fin_section.index('_render_financial_subtab_header("BS", with_chart=False)')
              < fin_section.index('render_statement_pair(ticker, "BS"')
              and fin_section.index('_render_financial_subtab_header("CF", with_chart=False)')
              < fin_section.index('render_statement_pair(ticker, "CF"')
              and fin_section.index('chart_type = _render_financial_subtab_header("DIV")')
              < fin_section.index("render_dividends_buybacks_vs_fcf(ticker, chart_type)"),
              "submenu/header order")
        check("Overview: เนื้อหาถึงกราฟราคาในแท็บแรก",
              "ภาพรวมหุ้น (Overview)" in " ".join(
                  str(item.value) for item in at.markdown)
              and any("กราฟราคาหุ้น" in str(item.value) for item in at.markdown),
              "overview content missing")
        check("Tab 2: งบการเงิน + Revenue & Margin อยู่แท็บเดียวกัน",
              any("งบกำไรขาดทุน" in str(item.value) for item in at.markdown)
              and any("สัดส่วนโครงสร้างรายได้ล่าสุด" in str(item.value)
                      for item in at.markdown),
              "tab2 content missing")
        check("News tab: SEC + external feeds controls",
              any("เหตุการณ์สำคัญจาก SEC (Form 8-K)" in str(item.value)
                  for item in at.markdown)
              and any("ข่าวตลาดและบทวิเคราะห์ภายนอก" in str(item.value)
                      for item in at.markdown),
              "news sections missing")
        news_source_tmp = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
        check("News tab: manual รีเฟรชข่าว button + lazy cached feeds",
              any(getattr(item, "label", "") == "รีเฟรชข่าว"
                  for item in at.button)
              and "if refresh_news_clicked:" in news_source_tmp
              and "bundle is None" in news_source_tmp
              and news_source_tmp.index("if refresh_news_clicked:")
              < news_source_tmp.index(
                  "sec_rows = list(cached_sec_news(ticker) or [])[:10]")
              and "@st.cache_data(ttl=900, show_spinner=False)\ndef cached_sec_news"
              in news_source_tmp
              and "@st.cache_data(ttl=900, show_spinner=False)\ndef cached_external_news"
              in news_source_tmp,
              str([getattr(item, "label", "") for item in at.button]))
        news_source = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
        check("News tab: two-column split (external left, SEC right) + category filter",
              "def render_news_grid" in news_source
              and 'st.columns([1.25, 1.0], gap="large")' in news_source
              and 'render_news_grid(external_rows, "external", columns=2)' in news_source
              and 'news_card_html(row, "sec", compact=True)' in news_source
              and "ประเภทเหตุการณ์สำคัญ" in news_source,
              "news layout/category source missing")
        check("News tab: cached external feeds + 10-item SEC cap",
              "def cached_external_news" in news_source
              and "external_rows = cached_external_news(ticker)" in news_source
              and "cached_external_news.clear()" in news_source
              and "list(cached_sec_news(ticker) or [])[:10]" in news_source
              and "][:10]" in news_source,
              "news latency/cap wiring missing")
        check("News tab: ฟอนต์ ChatGPT + รูป 16:9 + fallback",
              "Noto Sans Thai" in news_source and "Inter" in news_source
              and "aspect-ratio: 16 / 9" in news_source
              and "news-image-fallback" in news_source
              and "image_url" in news_source,
              "news font/image CSS missing")
        sec_card = app.news_card_html({
            "category": "ประกาศผลประกอบการ",
            "date": "2026-01-01", "summary_th": "สรุปภาษาไทย",
            "summary_en": "English summary", "items": "2.02",
            "link": "https://www.sec.gov/example",
        }, "sec")
        external_card = app.news_card_html({
            "title": "Headline", "title_th": "พาดหัว",
            "publisher": "Yahoo Finance", "published": "2026-01-01",
            "link": "https://example.com", "image_url": None,
        }, "external")
        check("News: 8-K card ไม่มีรูป/placeholder + สรุปไทยก่อน",
              "news-image-wrap" not in sec_card
              and "สรุปภาษาไทย" in sec_card
              and sec_card.index("สรุปภาษาไทย") < sec_card.index("English summary")
              and "news-image-fallback" in external_card,
              sec_card[:250])
        external_snippet_card = app.news_card_html({
            "title": "Headline", "title_th": "พาดหัว",
            "publisher": "Yahoo Finance", "published": "2026-12-14T10:00:00Z",
            "summary_en": "<p>Clean <b>snippet</b> from feed</p>",
            "link": "https://example.com/story", "image_url": None,
            "source": "Yahoo Finance",
        }, "external")
        empty_snippet_card = app.news_card_html({
            "title": "Empty snippet story", "publisher": "GN",
            "published": "2026-12-14", "link": "https://example.com/e",
            "image_url": None, "summary_en": "",
        }, "external")
        check("News external: non-AI cleaned snippet + source/time/link",
              "Clean snippet from feed" in external_snippet_card
              and "Yahoo Finance" in external_snippet_card
              and "2026-12-14T10:00:00Z" in external_snippet_card
              and 'href="https://example.com/story"' in external_snippet_card
              and "news-summary" in external_snippet_card,
              external_snippet_card[:300])
        check("News external: empty snippet handled gracefully",
              "Empty snippet story" in empty_snippet_card
              and "GN" in empty_snippet_card
              and 'href="https://example.com/e"' in empty_snippet_card,
              empty_snippet_card[:300])
        check("News external: non-AI caption + snippet helper wired",
              "สรุปย่อจากฟีดข่าวโดยไม่ใช้ AI" in news_source
              and "clean_external_snippet" in news_source,
              "non-AI snippet wiring missing")
        compact_sec = app.news_card_html({
            "category": "ประกาศผลประกอบการ",
            "date": "2026-01-01", "summary_th": "สรุปภาษาไทย" * 40,
            "summary_en": "English summary" * 20, "items": "2.02",
            "link": "https://www.sec.gov/example",
        }, "sec", compact=True)
        check("News: compact 8-K list row class + shortened content",
              "news-card-compact" in compact_sec
              and "news-image-wrap" not in compact_sec
              and "2026-01-01 · Items 2.02" in compact_sec
              and "…" in compact_sec,
              compact_sec[:300])
        expander_labels = [
            str(getattr(item, "label", "")) for item in getattr(at, "expander", [])
        ]
        check("AI tab: compact per-tab connection expanders + controls",
              any("⚙️ ตั้งค่า Local AI — LM Studio / Ollama / Bionic" in label
                  for label in expander_labels)
              and any("⚙️ ตั้งค่า DeepSeek API" in label for label in expander_labels)
              and {"Local Endpoint Preset", "Local Base URL", "Local Model",
                   "DeepSeek API Key", "DeepSeek Model"}
              <= set(item.label for item in at.text_input)
              | set(item.label for item in at.selectbox),
              str((expander_labels,
                   [item.label for item in at.text_input],
                   [item.label for item in at.selectbox])))
        prompt_widget = next(
            (item for item in getattr(at, "text_area", [])
             if item.label == "Prompt / Instruction"),
            None,
        )
        check("AI tab: editable refined Stock Master AI 10-point prompt pre-filled",
              prompt_widget is not None
              and "Stock Master AI" in str(prompt_widget.value)
              and "ไม่มีข้อมูลในระบบ" in str(prompt_widget.value)
              and "Overview & Valuation Multiples + Fair Value models" in str(prompt_widget.value)
              and "2.1 Products/Segments/Customers" in str(prompt_widget.value)
              and "3.2 RPO" in str(prompt_widget.value)
              and "3.3 NDR" in str(prompt_widget.value)
              and "10-Year Dividend History" in str(prompt_widget.value)
              and "Technical Analysis (Candlestick, Volume, EMA 200, RSI 14, MACD" in str(prompt_widget.value)
              and "Latest News & Form 8-K Sentiment" in str(prompt_widget.value)
              and "Portfolio Fit & Entry Strategy" in str(prompt_widget.value)
              and "Core >10%/yr growth" in str(prompt_widget.value)
              and "Defensive counter-cyclical staples" in str(prompt_widget.value)
              and "Dividend >7% quality yield without value trap" in str(prompt_widget.value)
              and "Future Stock innovative double-growth with minimal allocation" in str(prompt_widget.value)
              and "Executive Bullet Points" in str(prompt_widget.value)
              and "compact bullets/tables" in str(prompt_widget.value)
              and "concise" in str(prompt_widget.value),
              str(getattr(prompt_widget, "value", ""))[:500])
        check("AI tab: separated Local/DeepSeek run buttons, no Quick Prompts/Side-by-Side",
              {"วิเคราะห์ด้วย Local AI", "วิเคราะห์ด้วย DeepSeek API",
               "คืน RAM"}
              <= set(item.label for item in at.button)
              and "local_button_columns = st.columns(2" in app_source
              and "unload_local_models(base_url)" in app_source
              and "from src.ai_engine import" in app_source
              and not ({"รันเทียบทั้ง 2 โมเดล (Side-by-Side)",
                        "วิเคราะห์ครบ 10 ข้อ (Stock Master AI)",
                        "เจาะลึกปันผล & ความเสี่ยง Dividend Trap",
                        "ประเมินจุดเข้าซื้อ & จัดพอร์ต 4 กลุ่ม"}
                       & {item.label for item in at.button})
              and "Quick Prompts" not in app_source
              and "รันเทียบทั้ง 2 โมเดล" not in app_source
              and "เจาะลึกปันผล & ความเสี่ยง Dividend Trap" not in app_source
              and "ประเมินจุดเข้าซื้อ & จัดพอร์ต 4 กลุ่ม" not in app_source,
              str([item.label for item in at.button]))
        check("AI tab: dedicated per-tab Follow-up Q&A inputs + no history expander",
              any(item.label == "ถามคำถามเจาะลึกเพิ่มเติมกับ Local AI..."
                  for item in at.text_input)
              and any(item.label == "ถามคำถามเจาะลึกเพิ่มเติมกับ DeepSeek API..."
                      for item in at.text_input)
              and not any("ประวัติผลวิเคราะห์ย้อนหลัง" in str(getattr(item, "label", ""))
                          for item in getattr(at, "expander", []))
              and "ประวัติผลวิเคราะห์ย้อนหลัง" not in app_source,
              str([item.label for item in at.text_input]))
        preset_widget = next(
            (item for item in at.selectbox if item.label == "Local Endpoint Preset"),
            None,
        )
        local_model_widget = next(
            (item for item in at.selectbox if item.label == "Local Model"),
            None,
        )
        deepseek_model_widget = next(
            (item for item in at.selectbox if item.label == "DeepSeek Model"),
            None,
        )
        check("AI tab: local model options exact IDs + default qwen",
              local_model_widget is not None
              and list(local_model_widget.options) == [
                  "qwen/qwen4-35b-a3b", "google/gemma-4-26b-a4b-qat"]
              and local_model_widget.value == "qwen/qwen4-35b-a3b",
              str(getattr(local_model_widget, "options", None)))
        check("AI tab: local endpoint presets include LM Studio + Ollama",
              preset_widget is not None
              and "LM Studio: http://localhost:1234/v1" in list(preset_widget.options)
              and "Ollama: http://localhost:11434/v1" in list(preset_widget.options)
              and "Custom URL" in list(preset_widget.options)
              and any(item.label == "Local Base URL" for item in at.text_input),
              str(getattr(preset_widget, "options", None)))
        check("AI tab: DeepSeek Model options chat/reasoner only",
              deepseek_model_widget is not None
              and list(deepseek_model_widget.options) == [
                  "deepseek-chat", "deepseek-reasoner"]
              and "deepseek-flash" not in list(deepseek_model_widget.options),
              str(getattr(deepseek_model_widget, "options", None)))
        if preset_widget is not None:
            preset_widget.set_value("Ollama: http://localhost:11434/v1").run()
            base_url_after_preset = next(
                item.value for item in at.text_input
                if item.label == "Local Base URL"
            )
            check("AI tab: local preset updates editable Base URL",
                  base_url_after_preset == "http://localhost:11434/v1",
                  str(base_url_after_preset))
            next(
                item for item in at.selectbox
                if item.label == "Local Endpoint Preset"
            ).set_value("LM Studio: http://localhost:1234/v1").run()
        ai_render_source = app_source[
            app_source.index("def render_ai_analysis_tab"):
            app_source.index("def render_stock_analysis")
        ]
        ai_engine_source = (ROOT / "src" / "ai_engine.py").read_text(encoding="utf-8")
        check("AI tab: shared prompt/context top + 2 sub-tabs",
              ai_render_source.index('st.text_area(')
              < ai_render_source.index("with st.expander(\"ดู Context ที่ส่งให้ AI")
              < ai_render_source.index(
                  'ai_tabs = st.tabs(["🖥️ Local AI", "☁️ DeepSeek API"])')
              and ai_render_source.index("if _local_tab is not None:")
              < ai_render_source.index("with _local_tab:")
              < ai_render_source.index("with _deepseek_tab:")
              and "run_both" not in ai_render_source
              and "Quick Prompts" not in ai_render_source
              and "Follow-up Q&A — Local AI" in ai_render_source
              and "Follow-up Q&A — DeepSeek API" in ai_render_source,
              ai_render_source[:3500])
        check("AI tab: Local/DeepSeek buttons + expanders + streaming/fallback wiring",
              "⚙️ ตั้งค่า Local AI — LM Studio / Ollama / Bionic" in ai_render_source
              and "⚙️ ตั้งค่า DeepSeek API" in ai_render_source
              and "วิเคราะห์ด้วย Local AI" in ai_render_source
              and "วิเคราะห์ด้วย DeepSeek API" in ai_render_source
              and "stream_local_ai_analysis" in ai_render_source
              and "stream_deepseek_analysis" in ai_render_source
              and "st.write_stream" in ai_render_source
              and "stream=True" in ai_engine_source
              and "fallback" in ai_engine_source
              and "ค้นหาโมเดลในเครื่อง" in ai_render_source,
              "streaming/expander wiring missing")
        check("AI tab: progress bars + dynamic % stages wiring",
              "st.progress(0, text=\"0%\")" in ai_render_source
              and "_set_ai_progress" in app_source
              and "_stream_with_progress" in ai_render_source
              and "10" in ai_render_source
              and "เตรียม Context ข้อมูลหุ้น" in ai_render_source
              and "ตรวจสอบ/เปิดเซิร์ฟเวอร์ Local AI" in ai_render_source
              and "โหลดโมเดลเข้าหน่วยความจำ" in ai_render_source
              and "กำลังวิเคราะห์และเขียนคำตอบ 10 ข้อ" in app_source
              and "เชื่อมต่อ DeepSeek API" in ai_render_source
              and "วิเคราะห์เสร็จสมบูรณ์" in ai_render_source,
              "progress wiring missing")
        check("AI tab: lms on_status + auto-start only in button/follow-up paths",
              "def ensure_local_lm_ready" in ai_engine_source
              and "on_status" in ai_engine_source
              and "def _prepare_local_lm" in app_source
              and "on_status=_on_status" in app_source
              and "ensure_local_lm_ready(" not in ai_render_source
              and ai_render_source.index("if run_local:")
              < ai_render_source.index("_prepare_local_lm(base_url, local_model")
              and "_prepare_local_lm(local_base_url, follow_model" in ai_render_source
              and "subprocess" in ai_engine_source,
              "lms auto-start/model switch wiring missing")
        check("AI tab: Local AI auto-unload in finally after main analysis & follow-up",
              "unload_local_models(base_url)" in ai_render_source
              and "unload_local_models(local_base_url)" in ai_render_source
              and "finally:" in ai_render_source
              and "คืนหน่วยความจำ RAM เรียบร้อยแล้ว" in ai_render_source
              and ai_render_source.count("คืนหน่วยความจำ RAM เรียบร้อยแล้ว") >= 2
              and ai_render_source.index("if run_local:")
              < ai_render_source.index("unload_local_models(base_url)")
              and "คืน RAM" in ai_render_source
              and "if unload_local_clicked:" in ai_render_source,
              "local AI auto-unload lifecycle wiring missing")
        check("AI preview context cache keyed by ticker + DB fingerprint",
              "@cache_data_with_db_fingerprint(show_spinner=False)\ndef cached_ai_preview_context(ticker: str, db_mtime: int)" in app_source
              and "def _db_cache_fingerprint() -> tuple[int, int]:" in app_source
              and "cached_ai_preview_context(ticker, _db_mtime_ns())" in ai_render_source
              and "include_narrative=False" in app_source
              and "cached_ai_preview_context.clear()" in app_source,
              "context preview cache wiring missing")
        check("Yahoo price chart: SQLite hydration + auto once per (ticker, timeframe) (no button)",
              "def load_ohlcv_from_sqlite" in app_source
              and "def get_price_history_for_chart" in app_source
              and "price_chart_auto_synced_{ticker}_{timeframe}" in app_source
              and "get_price_history_for_chart(ticker, timeframe)" in app_source
              and "โหลดกราฟราคา (Yahoo)" not in app_source
              and "ไม่มีการเรียกเครือข่ายอัตโนมัติบนหน้าโหลด" not in app_source
              and "load_price_chart_" not in app_source
              and not any(item.label == "โหลดกราฟราคา (Yahoo)" for item in at.button)
              and "if refresh_news_clicked:" in app_source
              and app_source.index("if refresh_news_clicked:")
              < app_source.index("sec_rows = list(cached_sec_news(ticker) or [])[:10]"),
              "automatic price chart wiring missing")
        check("Yahoo market: SQLite hydration + auto one-time session fetch (no manual button)",
              "def load_market_snapshot_from_sqlite" in app_source
              and "def auto_sync_yahoo_market_data" in app_source
              and "yahoo_auto_synced_{ticker}" in app_source
              and "get_market_snapshot_for_display(ticker)" in app_source
              and "render_market_snapshot(snapshot)" in app_source
              and "โหลดข้อมูลตลาด Yahoo" not in app_source
              and "load_yahoo_snapshot_" not in app_source
              and not any(item.label == "โหลดข้อมูลตลาด Yahoo" for item in at.button)
              and "auto_sync_yahoo_market_data(ticker, state=st.session_state)" in app_source,
              str([item.label for item in at.button][-8:]))
        ctx_conn = sqlite3.connect(ROOT / "data" / "stock_analysis.db")
        ctx_conn.row_factory = sqlite3.Row
        try:
            ctx_market = dict(ctx_conn.execute(
                "SELECT * FROM market_daily WHERE ticker='AVGO'"
                " ORDER BY price_date DESC LIMIT 1"
            ).fetchone())
        finally:
            ctx_conn.close()
        ctx_tech_date = ctx_market.get("tech_as_of_date") or ctx_market.get("price_date")
        ctx_rsi_text = f"{float(ctx_market['rsi_14']):.2f}"
        ctx_ema_text = f"{float(ctx_market['ema_200']):.2f}"
        ctx_candle = str(ctx_market.get("candle_summary") or "")
        ctx_yield_text = f"{float(ctx_market['yahoo_dividend_yield_pct']):.2f}%"
        check("AI tab: read-only SEC + Yahoo context expander",
              any("ดู Context ที่ส่งให้ AI (SEC + Yahoo Dividend Payload)"
                  in str(getattr(item, "label", ""))
                  for item in getattr(at, "expander", []))
              and any("AI Analysis Context — AVGO" in str(getattr(item, "value", ""))
                      and "Company-level EBITDA (USD)" in str(getattr(item, "value", ""))
                      and "Dividend History & Yield (Yahoo Finance — Display-Only, 10Y)"
                      in str(getattr(item, "value", ""))
                      and f"Yahoo Dividend Yield: {ctx_yield_text}"
                      in str(getattr(item, "value", ""))
                      and "SEC net_income_payout_pct:" in str(getattr(item, "value", ""))
                      and "Pay Date: N/A" in str(getattr(item, "value", ""))
                      and "### Technical Indicators (Yahoo Finance — Display-Only)"
                      in str(getattr(item, "value", ""))
                      and f"Technical As-Of Date: {ctx_tech_date}"
                      in str(getattr(item, "value", ""))
                      and f"RSI 14: {ctx_rsi_text}" in str(getattr(item, "value", ""))
                      and f"EMA 200: {ctx_ema_text}" in str(getattr(item, "value", ""))
                      and "MACD Histogram:" in str(getattr(item, "value", ""))
                      and f"Candlestick Summary: {ctx_candle}"
                      in str(getattr(item, "value", ""))
                      for item in getattr(at, "code", [])),
              str([getattr(item, "label", "") for item in getattr(at, "expander", [])])[:400])
        check("AI tab: no auto LLM/lms calls on page load",
              "if run_local:" in ai_render_source
              and "if run_deepseek:" in ai_render_source
              and "stream_local_ai_analysis_phase(" in ai_render_source.split("if run_local:")[1]
              and "stream_deepseek_analysis_phase(" in ai_render_source.split("if run_deepseek:")[1]
              and "_run_multiphase_result(" in ai_render_source.split("if run_local:")[1]
              and "generate_ai_analysis_phases(" in ai_render_source
              and "if local_followup_clicked:" in ai_render_source
              and "if deepseek_followup_clicked:" in ai_render_source
              and "ensure_local_lm_ready(" not in ai_render_source
              and "list_local_ai_models(base_url)" in ai_render_source,
              "LLM/lms call outside button-gated block")
        class _FakeProgress:
            def __init__(self):
                self.calls = []

            def progress(self, value, text=None):
                self.calls.append((value, text))

        fake_progress = _FakeProgress()
        streamed_chunks = list(app._stream_with_progress(
            iter(["1. overview\n", "2. business\n", "3. operations\n",
                  "4. financials\n", "5. dividends\n", "6. technical\n",
                  "7. news\n", "8. risks\n", "9. portfolio\n",
                  "10. executive\n"]),
            fake_progress, start_pct=60, end_pct=95,
        ))
        progress_values = [call[0] for call in fake_progress.calls]
        check("AI progress: dynamic % increases with numbered sections/length",
              len(streamed_chunks) == 10
              and len(progress_values) == 10
              and all(a <= b for a, b in zip(progress_values, progress_values[1:]))
              and progress_values[-1] > 0.60
              and progress_values[-1] <= 0.95
              and all(text and "%" in str(text) for _, text in fake_progress.calls)
              and app._count_ai_sections(
                  "1. a\n2. b\n3. c\n4. d\n5. e\n6. f\n7. g\n8. h\n9. i\n10. j\n"
              ) == 10,
              str(fake_progress.calls))
        check("elapsed formatter: Thai seconds and minutes",
              app._format_elapsed(14.2) == "14.2 วินาที"
              and app._format_elapsed(84.0) == "1 นาที 24 วินาที"
              and app._format_elapsed(0.0) == "0.0 วินาที",
              str((app._format_elapsed(14.2), app._format_elapsed(84.0))))
        running_bar = _FakeProgress()
        app._set_ai_progress(
            running_bar, 60, "เตรียม Context ข้อมูลหุ้น",
            start_ts=time.perf_counter() - 5.0,
        )
        running_label = str(running_bar.calls[-1][1])
        done_bar = _FakeProgress()
        app._set_ai_progress(
            done_bar, 100, start_ts=time.perf_counter(),
            total_seconds=84.0, ram_note="คืนหน่วยความจำ RAM เรียบร้อยแล้ว",
        )
        done_label = str(done_bar.calls[-1][1])
        check("progress labels: live timer on running stage + 100% total/RAM",
              running_label.startswith("60% | ⏱️ ")
              and running_label.endswith(" — เตรียม Context ข้อมูลหุ้น")
              and "วินาที" in running_label
              and done_label == (
                  "100% | ⏱️ ใช้เวลาทั้งหมด 1 นาที 24 วินาที — "
                  "วิเคราะห์เสร็จสมบูรณ์ · คืนหน่วยความจำ RAM เรียบร้อยแล้ว"
              ),
              str((running_label, done_label)))
        check("elapsed + cached news wiring in AI tab",
              "def _format_elapsed" in app_source
              and "start_ts = time.perf_counter()" in ai_render_source
              and ai_render_source.count("start_ts = time.perf_counter()") >= 3
              and "100% | ⏱️ ใช้เวลาทั้งหมด" in app_source
              and 'f"{safe}% | ⏱️ ' in app_source
              and "⏱️ ใช้เวลาประมวลผล:" in app_source
              and "_store_ai_duration(" in ai_render_source
              and "ai_duration_" in app_source
              and "cached_news=_session_cached_news_key(ticker)"
              in ai_render_source
              and "def _session_cached_news(" in app_source
              and 'news_bundle_{ticker}' in app_source,
              "elapsed/cached news wiring missing")
        pdf_markdown = " ".join(str(item.value) for item in at.markdown)
        pdf_checkbox_labels = [
            str(getattr(item, "label", "")) for item in at.checkbox
        ]
        pdf_render_source = app_source[
            app_source.index("def render_export_pdf_tab"):
            app_source.index("def render_stock_analysis")
        ]
        check("PDF tab: streamlined controls at top, no on-screen Page 1 preview blocks",
              "Page 1 — Stock Cover & Data Update Timestamps" not in pdf_markdown
              and "Data Update Timestamps" not in pdf_markdown
              and "Executive Valuation & Quality Summary (Page 1 Preview)" not in pdf_markdown
              and "SEC Filings / Financials updated" not in pdf_markdown
              and "get_stock_cover_data" not in pdf_render_source
              and "Page 1 — Stock Cover & Data Update Timestamps" not in pdf_render_source
              and "Executive Valuation & Quality Summary (Page 1 Preview)" not in pdf_render_source
              and "Local AI Output:" in pdf_markdown
              and "DeepSeek API Output:" in pdf_markdown
              and {"เลือกทั้งหมด", "ล้างการเลือก", "สร้างไฟล์ PDF"}
              <= {item.label for item in at.button}
              and "Section & Output Readiness" in pdf_markdown
              and "Sections in SQLite:" in pdf_markdown
              and all(any(key in label for label in pdf_checkbox_labels)
                      for key in ("overview", "financials",
                                  "revenue_margins", "valuation",
                                  "news", "ai_local", "ai_deepseek"))
              and all(name in " ".join(pdf_checkbox_labels)
                      for name in ("งบการเงิน", "เจาะลึกรายได้และมาร์จิ้น",
                                   "Valuation Engine", "ข่าว",
                                   "AI Analysis (Local AI)",
                                   "AI Analysis (DeepSeek API)"))
              and pdf_render_source.index("def render_export_pdf_tab")
              < pdf_render_source.index("orientation_label = st.radio")
              < pdf_render_source.index('st.markdown("#### Selectable Sections")')
              < pdf_render_source.index("#### ลำดับการแสดงผลใน PDF (Output Order)")
              < pdf_render_source.index('st.markdown("#### Section & Output Readiness")')
              < pdf_render_source.index("if generate_clicked:")
              < pdf_render_source.index("build_stock_report_html(")
              < pdf_render_source.index("render_pdf_bytes(")
              and "st.download_button(" in pdf_render_source
              and "_Analysis_" in pdf_render_source
              and "render_pdf_bytes(" not in pdf_render_source.split(
                  "if generate_clicked:")[0],
              str((pdf_checkbox_labels[:10],
                   [item.label for item in at.button][-12:])))
        orientation_radios = [
            item for item in at.radio if item.label == "รูปแบบหน้ากระดาษ"
        ]
        check("PDF tab: orientation selector defaults A4 landscape + portrait optional",
              len(orientation_radios) == 1
              and list(orientation_radios[0].options) == [
                  "A4 แนวนอน (แนะนำสำหรับตารางงบและกราฟ)",
                  "A4 แนวตั้ง",
              ]
              and orientation_radios[0].value
              == "A4 แนวนอน (แนะนำสำหรับตารางงบและกราฟ)"
              and "pdf_orientation =" in pdf_render_source
              and "orientation=pdf_orientation" in pdf_render_source
              and "build_stock_report_html(" in pdf_render_source,
              str((orientation_radios[0].options
                   if orientation_radios else None,
                   orientation_radios[0].value
                   if orientation_radios else None)))
        check("PDF tab: custom output order controls preserve exact selected sequence",
              "ลำดับการแสดงผลใน PDF (Output Order)" in pdf_markdown
              and "pdf_section_order_" in pdf_render_source
              and "move_pdf_section_order(" in pdf_render_source
              and "for key in order_state:" in pdf_render_source
              and "selected_sections.append(key)" in pdf_render_source
              and "PAGE_REGISTRY as PDF_PAGE_REGISTRY" in app_source
              and "resolve_pdf_page_order(None)" in pdf_render_source
              and any(item.label == "↑" for item in at.button)
              and any(item.label == "↓" for item in at.button),
              str([item.label for item in at.button if item.label in ("↑", "↓")]))
        check("BDC detection: label + BDC valuation cards replace NIM labels",
              app.format_capital_model("bank", ticker="ARCC")
              == "BDC / Specialty Finance (Justified P/B & Yield)"
              and app.is_bdc_company(ticker="MAIN")
              and app.is_bdc_company(ticker="OBDC")
              and app.is_bdc_company(ticker="X", sic_code="6199")
              and app.is_bdc_company(ticker="X", sic_code="6726")
              and ingestor._sic_to_capital_model("6199", "X") == "bank"
              and ingestor._sic_to_capital_model("6726", "X") == "bank"
              and "ARCC" in ingestor.BDC_TICKERS
              and "MAIN" in ingestor.BDC_TICKERS
              and "OBDC" in ingestor.BDC_TICKERS)
        bdc_card_labels = [
            label for label, _ in app.model_metric_cards({
                "capital_model": "bank", "ticker": "ARCC", "is_bdc": True,
                "pb_ratio": 1.1, "dividend_yield_pct": 9.2,
                "roe_pct": 12.0, "trailing_pe": 12.5,
            })
        ]
        check("BDC valuation card labels (no bank NIM/NII labels)",
              "BDC / Specialty Finance (Justified P/B & Yield)"
              in bdc_card_labels
              and "P/B" in bdc_card_labels
              and "Dividend Yield (%)" in bdc_card_labels
              and "NIM (%)" not in bdc_card_labels
              and "NII" not in bdc_card_labels,
              str(bdc_card_labels))
        with tempfile.TemporaryDirectory() as tmp:
            meta_db = Path(tmp) / "filing_meta.db"
            ingestor.init_db(meta_db)
            meta_conn = ingestor.get_connection(meta_db)
            try:
                meta_conn.execute(
                    "INSERT INTO companies(ticker, cik, company_name, security_type, reporting_currency)"
                    " VALUES ('TSM', '0001046179', 'Taiwan Semiconductor', 'ADR', 'TWD')"
                )
                meta_filing = types.SimpleNamespace(url="https://www.sec.gov/meta")
                meta_facts = [types.SimpleNamespace(
                    period_end_date=date(2025, 12, 31),
                    period_start_date=date(2025, 1, 1),
                    duration_days=None,
                    fiscal_year=2025,
                    fiscal_period="FY",
                )]
                meta_ff = ingestor._FilingFacts(
                    filing=meta_filing, accession="meta-2025",
                    form_type="20-F", filed_date=date(2026, 3, 1),
                    period_end=date(2025, 12, 31), raw_facts=meta_facts,
                    status="parsed",
                )
                ingestor._upsert_filing(meta_conn, "TSM", meta_ff)
                meta_conn.commit()
                meta_row = meta_conn.execute(
                    "SELECT duration_days, fiscal_year, fiscal_period"
                    " FROM sec_filings WHERE accession_number='meta-2025'"
                ).fetchone()
            finally:
                meta_conn.close()
            check("F8: sec_filings metadata duration/fiscal_year/fiscal_period populated",
                  meta_row is not None and meta_row[0] == 365
                  and meta_row[1] == 2025 and meta_row[2] == "FY",
                  str(tuple(meta_row) if meta_row is not None else None))
        revenue_text = " ".join(str(item.value) for item in at.markdown)
        check("Revenue deep dive: sections 1–6 เรียงตามลำดับ",
              all(label in revenue_text for label in
                  ("สัดส่วนโครงสร้างรายได้ล่าสุด",
                   "รายละเอียดสินค้าและบริการในแต่ละกลุ่ม (จากรายงาน 10-K / 20-F)",
                   "โครงสร้างรายได้แยกตามสินค้าและบริการ",
                   "โครงสร้างรายได้แยกตามสายธุรกิจ",
                   "กำไรจากการดำเนินงานและมาร์จิ้นแยกตามสายธุรกิจ (Segment Operating Income & Margin)",
                   "4. โครงสร้างรายได้แยกตามภูมิภาค (Geographical Revenue)",
                   "ตารางเปรียบเทียบยอดขายและมาร์จิ้นรายกลุ่ม",
                   "ตัวชี้วัดเชิงปริมาณรายกลุ่ม")),
              revenue_text[:1000])
        check("Revenue deep dive: Product descriptions อยู่ใต้ Section 1 ก่อน Section 2",
              revenue_text.index("1. สัดส่วนโครงสร้างรายได้ล่าสุด (Revenue Mix)")
              < revenue_text.index("รายละเอียดสินค้าและบริการในแต่ละกลุ่ม (จากรายงาน 10-K / 20-F)")
              < revenue_text.index("2. โครงสร้างรายได้แยกตามสินค้าและบริการ (Product / Service)"),
              revenue_text[:1200])
        check("Revenue deep dive: Segment Operating Income & Margin อยู่หลัง Section 3 ก่อน Section 4",
              revenue_text.index("3. โครงสร้างรายได้แยกตามสายธุรกิจ (Business Segments)")
              < revenue_text.index("กำไรจากการดำเนินงานและมาร์จิ้นแยกตามสายธุรกิจ (Segment Operating Income & Margin)")
              < revenue_text.index("4. โครงสร้างรายได้แยกตามภูมิภาค (Geographical Revenue)"),
              revenue_text[:1600])
        check("Revenue deep dive: ไม่มี dropdown มุมมองโครงสร้างรายได้",
              not any("มุมมองโครงสร้างรายได้" in item.label for item in at.selectbox),
              str([item.label for item in at.selectbox]))
        check("Revenue deep dive: subheadings 5.1/5.2",
              "5.1 แยกตามสินค้าและบริการ" in revenue_text
              and "5.2 แยกตามสายธุรกิจ" in revenue_text,
              revenue_text[:1200])
        ui_metric_items = list(at.metric)
        check("Section 6: RPO vs Order Backlog separate USD lines + pivot + chart",
              "RPO & Backlog (งานในมือรอรับรู้รายได้และคำสั่งซื้อคงค้าง)" not in revenue_text
              and "6. ตัวชี้วัดเชิงปริมาณรายกลุ่ม (Segment Operational KPIs)"
              in revenue_text
              and "RPO & Order Backlog (USD)" in revenue_text
              and "RPO (Remaining Performance Obligation — สัญญาผูกพัน ASC 606)"
              in revenue_text
              and "Order Backlog (คำสั่งซื้อคงค้างรอส่งมอบ)" in revenue_text
              and any(item.label == "Latest ($)" and item.value != "N/A"
                      for item in ui_metric_items)
              and any(item.label == "RPO / Annual Revenue (x)"
                      for item in ui_metric_items)
              and any(item.label == "YoY Growth (%)"
                      for item in ui_metric_items)
              and any("N/A — ไม่ได้เปิดเผยข้อมูลใน XBRL" in str(item.value)
                      for item in at.info)
              and "def load_rpo_backlog_data" in app_source
              and "def render_rpo_backlog_section" not in app_source
              and "render_rpo_backlog_section(ticker)" not in app_source
              and "load_ticker_kpi_fx_map" in app_source
              and "Coverage Ratio:" in app_source
              and "กราฟ RPO / Backlog ย้อนหลัง" in app_source
              and "go.Scatter(" in app_source,
              str([(item.label, item.value) for item in ui_metric_items
                   if "RPO" in item.label or "Backlog" in item.label]))
        check("Revenue deep dive: ไม่มี expander/ฟอร์ม KPI ในหัวข้อ 6",
              not any("เพิ่มตัวชี้วัดเสริม" in getattr(item, "label", "")
                      or "Operational KPIs" in getattr(item, "label", "")
                      for item in at.expander),
              str([getattr(item, "label", "") for item in at.expander]))
        check("Revenue deep dive: number/percent formatting helpers",
              app.format_enterprise_value(4_320_000_000, "USD") == "$4.32B"
              and app.format_enterprise_value(10_310_000_000, "EUR") == "€10.31B"
              and app.format_percent_points(-11.86) == "-11.86%"
              and app.format_percent_points(25.34) == "25.34%",
              "formatting mismatch")
        frames = [item.value for item in at.dataframe]
        rev_table = next(
            (frame for frame in frames
             if "Latest Quarter Revenue" in frame.columns
             and "Segment Adjusted EBITDA" in frame.columns), None
        )
        check("Revenue section 5: formatted revenue/EBITDA + 2-decimal percent",
              rev_table is not None
              and all(
                  (str(value) == "N/A"
                   or re.match(r"^\$[\d,]+\.\d{2}[BMT]$", str(value)))
                  for column in ("Latest Quarter Revenue", "Latest FY Revenue",
                                 "Segment Adjusted EBITDA")
                  for value in rev_table[column]
              )
              and all(
                  (str(value) == "N/A"
                   or re.match(r"^-?\d+\.\d{2}%$", str(value)))
                  for column in ("YoY (%)", "3Y CAGR (%)", "Share (%)",
                                 "Gross Margin (%)", "Operating Margin (%)")
                  for value in rev_table[column]
              )
              and any("หน่วยตัวเลขทางการเงิน: USD" in str(item.value)
                      and "Period-average FX" in str(item.value)
                      for item in at.caption),
              str(rev_table.head(2).to_dict("records")) if rev_table is not None else "no table")
        kpi_pivot = next(
            (frame for frame in frames
             if "ตัวชี้วัด (KPI)" in frame.columns and "หน่วย" in frame.columns), None
        )
        check("Revenue section 6: KPI pivot has no source_note/Revenue column",
              kpi_pivot is not None and "source_note" not in kpi_pivot.columns
              and "Revenue (latest FY)" not in kpi_pivot.columns
              and any(column.startswith("FY ") for column in kpi_pivot.columns),
              str(kpi_pivot.columns.tolist()) if kpi_pivot is not None else "no pivot")

        def money_value(text):
            if text is None or str(text) == "N/A":
                return None
            cleaned = re.sub(r"[^0-9.\-]", "", str(text).replace(",", ""))
            if not cleaned:
                return None
            value = float(cleaned)
            suffix = str(text).strip().upper()[-1]
            if suffix == "B":
                value *= 1_000_000_000
            elif suffix == "M":
                value *= 1_000_000
            elif suffix == "T":
                value *= 1_000_000_000_000
            return value

        def descending_with_na_last(values):
            present = [value for value in values if value is not None]
            return present == sorted(present, reverse=True) and all(
                value is None for value in values[len(present):]
            )

        mix_table = next((frame for frame in frames
                          if "Revenue Model" in frame.columns
                          and "รายได้ปีล่าสุด" in frame.columns), None)
        check("Revenue Mix table: descending by latest revenue",
              mix_table is not None and descending_with_na_last([
                  money_value(value) for value in mix_table["รายได้ปีล่าสุด"]
              ]), str(mix_table.to_dict("records")[:2]) if mix_table is not None else "no mix table")
        geo_frame = next((frame for frame in frames
                          if "ภูมิภาค / ประเทศ" in frame.columns), None)
        geo_names = list(geo_frame["ภูมิภาค / ประเทศ"]) if geo_frame is not None else []
        geo_values = [money_value(value) for value in geo_frame["Revenue (USD Millions)"]] \
            if geo_frame is not None else []
        non_other_values = [
            value for name, value in zip(geo_names, geo_values)
            if not any(token in str(name).lower() for token in
                       ("other", "unallocated", "elimination"))
        ]
        has_geo_other = any(
            token in str(name).lower()
            for name in geo_names
            for token in ("other", "unallocated", "elimination")
        )
        geo_other_last = (not has_geo_other) or (
            bool(geo_names) and any(
                token in str(geo_names[-1]).lower()
                for token in ("other", "unallocated", "elimination")
            )
        )
        check("Geographic table: descending + Other last",
              geo_frame is not None
              and descending_with_na_last(non_other_values)
              and geo_other_last,
              str(geo_names))
        section5_frames = [
            frame for frame in frames
            if "Latest FY Revenue" in frame.columns
            and "Segment Adjusted EBITDA" in frame.columns
        ]
        section5_ok = len(section5_frames) == 2
        for frame in section5_frames:
            annual = [money_value(value) for value in frame["Latest FY Revenue"]]
            quarter = [money_value(value) for value in frame["Latest Quarter Revenue"]]
            chosen = [a if a not in (None, 0) else q for a, q in zip(annual, quarter)]
            if not descending_with_na_last(chosen):
                section5_ok = False
        check("Section 5.1/5.2: descending FY revenue with fallback + N/A last",
              section5_ok, str([list(frame["Latest FY Revenue"]) for frame in section5_frames]))
        check("Revenue deep dive: ไม่มี expander ปรับแต่งในส่วนที่ 1",
              not any("ปรับแต่งหมวดหมู่รายได้" in getattr(item, "label", "")
                      for item in at.expander),
              str([getattr(item, "label", "") for item in at.expander]))
        check("Stock Analysis: annual/quarterly range controls อยู่ในหัวข้อ",
              [item.label for item in at.selectbox[:8]] ==
              ["Ticker ใน DB",
               "ช่วงเวลา", "ประเภทกราฟ",
               "ช่วงเวลา", "ประเภทกราฟ",
               "ช่วงเวลา", "ประเภทกราฟ",
               "ประเภทกราฟ"],
              str([item.label for item in at.selectbox[:8]]))
        metric_labels = [item.label for item in at.metric]
        markdown_after_valuation = [str(item.value) for item in at.markdown]
        overview_md = " ".join(markdown_after_valuation)
        check("Stock Analysis: การ์ดตลาด Yahoo 4 ใบก่อนกราฟ + ไม่มี (Yahoo) ใน metric labels",
              overview_md.count("fin-snap-card") >= 4
              and all(label in overview_md for label in (
                  "ราคาล่าสุด", "กรอบราคา 52 สัปดาห์",
                  "Market Cap / Beta", "เป้าหมายนักวิเคราะห์"))
              and "fin-sec-strip" in overview_md
              and not any("(Yahoo)" in label for label in metric_labels),
              str(metric_labels))
        db_snapshot_avgo = app.load_market_snapshot_from_sqlite("AVGO")
        expected_price_text = (
            f"${float(db_snapshot_avgo['price']):,.2f}"
            if db_snapshot_avgo.get("price") is not None else "N/A"
        )
        expected_eps_text = (
            f"${float(db_snapshot_avgo['forward_eps']):,.2f}"
            if db_snapshot_avgo.get("forward_eps") is not None else "N/A"
        )
        expected_growth_text = app._format_yahoo_growth_pct(
            db_snapshot_avgo.get("growth_estimate")
        )
        expected_rate_text = (
            f"${float(db_snapshot_avgo['dividend_rate']):,.2f}"
            if db_snapshot_avgo.get("dividend_rate") is not None else "N/A"
        )
        expected_yield_text = (
            f"{float(db_snapshot_avgo['dividend_yield']):,.2f}%"
            if db_snapshot_avgo.get("dividend_yield") is not None else "N/A"
        )
        check("Yahoo card auto-displays on ticker load from SQLite (52w/target = N/A จนกว่ากดโหลด Yahoo)",
              fin_html_value(at, "ราคาล่าสุด") == expected_price_text
              and fin_html_value(at, "Market Cap / Beta")
              == app.format_market_cap(db_snapshot_avgo.get("market_cap"))
              and fin_html_value(at, "Forward EPS", "fin-sec-kpi-val") == expected_eps_text
              and fin_html_value(at, "Earnings Growth", "fin-sec-kpi-val") == expected_growth_text
              and fin_html_value(at, "Dividend Rate", "fin-sec-kpi-val") == expected_rate_text
              and fin_html_value(at, "Dividend Yield", "fin-sec-kpi-val") == expected_yield_text
              and fin_html_value(at, "ราคาล่าสุด") not in (None, "N/A")
              and fin_html_value(at, "Market Cap / Beta") not in (None, "N/A")
              and fin_html_value(at, "Forward EPS", "fin-sec-kpi-val") not in (None, "N/A")
              and fin_html_value(at, "Earnings Growth", "fin-sec-kpi-val") not in (None, "N/A")
              and fin_html_value(at, "Dividend Rate", "fin-sec-kpi-val") not in (None, "N/A")
              and fin_html_value(at, "Dividend Yield", "fin-sec-kpi-val") not in (None, "N/A")
              and not any(item.label == "โหลดข้อมูลตลาด Yahoo" for item in at.button)
              and bool(at.session_state["yahoo_auto_synced_AVGO"]),
              str({label: fin_html_value(at, label, "fin-sec-kpi-val") for label in (
                  "ราคาล่าสุด", "กรอบราคา 52 สัปดาห์",
                  "Market Cap / Beta", "เป้าหมายนักวิเคราะห์",
                  "Forward EPS", "Earnings Growth",
                  "Dividend Rate", "Dividend Yield")}))
        check("Valuation: การ์ด Multiples + Quality ครบ (R5.6 HTML)",
              all(label in overview_md for label in (
                  "EV/EBITDA", "P/B", "P/S", "P/FCF", "Enterprise Value",
                  "ROIC (%)", "ROE (%)", "D/E Ratio", "FCF Yield (%)",
                  "Dividend Yield (%)", "ROIIC 3Y (%)", "ROIIC 5Y (%)",
                  "FCF Margin (%)", "Cash Conversion Cycle (วัน)",
                  "SBC % of Revenue", "Trailing P/E"))
              and "fin-mc-val" in overview_md,
              str(metric_labels))
        check("Overview: Yahoo Dividend Yield display-only + 5Y caption (R5.6 strip)",
              "[Yahoo · Display-only]" in overview_md
              and "Dividend Yield" in overview_md
              and "5Y Avg Yield" in overview_md
              and "Ex-Dividend" in overview_md
              and "Dividend Rate" in overview_md,
              str([value for value in markdown_after_valuation
                   if "Yahoo" in value or "Dividend" in value][:3]))
        check("Valuation: ไม่มี slider/ช่องกรอกสมมติฐานหลัก",
              len(at.slider) == 0
              and not ({"Target Buy Price ($)", "Min DCF MoS (%)"}
                       & set(item.label for item in at.number_input))
              and not any("Graham Growth g (%)" in item.label
                          for item in at.number_input),
              f"sliders={len(at.slider)} inputs={[item.label for item in at.number_input]}")
        check("Valuation: โซนราคา 3 ระดับ + banner",
              {"🟢 โซนน่าซื้อ", "🟡 โซนเหมาะสม",
               "🔴 โซนแพง"} <= set(metric_labels)
              and any("สรุป Fair Value & โซนราคาซื้อ" in value
                      for value in markdown_after_valuation),
              str(metric_labels))
        check("Valuation: DCF 3 การ์ด Bear/Base/Bull + radio",
              {"Bear (อนุรักษนิยม)", "Base (กรณีฐาน)", "Bull (กรณีดี)"}
              <= set(metric_labels)
              and any("ฐานกระแสเงินสด" in getattr(item, "label", "")
                      and any("Adjusted FCFF — Normalized 3Y" in str(option)
                              for option in getattr(item, "options", []))
                      and any("Adjusted FCFF — TTM" in str(option)
                              for option in getattr(item, "options", []))
                      for item in at.radio),
              str([(item.label, list(item.options)) for item in at.radio]))
        caption_values = [str(item.value) for item in at.caption]
        check("Valuation: คำอธิบายวิธีประเมินแยกตามโมเดล",
              any("รองรับทั้งโหมด Normalized 3Y และ TTM" in value
                  for value in caption_values)
              and any("หากข้อมูลไม่เพียงพอจะแสดง N/A" in value
                      for value in caption_values)
              and any("เปรียบเทียบ P/E ปัจจุบันกับค่ามัธยฐาน P/E ในอดีต" in value
                      for value in caption_values)
              and any("ใช้เป็นมุมมองเปรียบเทียบเสริม" in value
                      for value in caption_values)
              and not any("คำอธิบายวิธีประเมินมูลค่าหุ้น (Valuation Methodology)" in value
                          for value in list(markdown_after_valuation) + caption_values),
              str(caption_values[:12]))
        check("Valuation: Audit Breakdown + Sector section",
              any("ดูวิธีคำนวณ DCF ทีละขั้นตอน" in getattr(item, "label", "")
                  for item in at.expander)
              and any("Sector / Relative Fair Value" in value
                      for value in markdown_after_valuation)
              and {"1. DCF Fair Value (Base)", "2. Sector/Relative Fair Value",
                   "3. Graham Fair Value"} <= set(metric_labels),
              str(metric_labels))
        check("Valuation: Sector แสดง Historical median หรือ N/A (ไม่มี fallback 12/9.5/18x)",
              any(("Historical median" in str(item.value)
                   or "N/A — 5Y historical median unavailable" in str(item.value))
                  for item in at.caption),
              str([item.value for item in at.caption][:12]))
        check("Valuation: EV/EBITDA reference EBITDA + D&A USD",
              any("Company-level EBITDA (USD): $63.50B" in value
                  for value in caption_values)
              and any("D&A (depreciation_amortization, USD): $8.76B" in value
                      for value in caption_values)
              and not any("Segment Adjusted EBITDA" in value
                          for value in caption_values),
              str([value for value in caption_values
                   if "EBITDA" in value or "D&A" in value]))
        check("Valuation: DCF ไม่มี Custom Settings / Target / Save",
              not any("ปรับสมมติฐาน DCF ด้วยตนเอง" in getattr(item, "label", "")
                      for item in at.expander)
              and not any("บันทึกค่าหุ้นนี้" in item.label or "รีเซ็ตเป็นค่าเริ่มต้น" in item.label
                          for item in at.button),
              str([getattr(item, "label", "") for item in at.expander]))
        _v_joined = "\n".join(str(item.value) for item in at.markdown)
        check("Valuation: Graham table 4 คอลัมน์ + summary (R5.7 HTML)",
              all(header in _v_joined for header in (
                  "ระดับการเติบโตของกำไร", "ราคายุติธรรม ($)",
                  "ส่วนต่างเทียบราคาตลาด", "ความคุ้มค่า"))
              and {"ราคาตลาดอ้างอิง (Close Price)",
                   "กำไรต่อหุ้น 12 เดือน (TTM EPS)",
                   "ดอกเบี้ยพันธบัตร AAA (Y)"} <= set(metric_labels)
              and "hide_index=True" in app_source
              and not any("ไม่มีตัวเลขติดลบ" in str(item.value) for item in at.caption),
              str([list(frame.value.columns) for frame in at.dataframe][:6]))
        _g_md = _v_joined
        _g_rows = re.findall(
            r'<td class="fin-label">([^<]+)</td><td>\$([\d,\.]+)</td>',
            _g_md,
        )
        graham_frame = None
        graham_labels = [label for label, _v in _g_rows]
        graham_values = [
            float(value.replace(",", "")) for _label, value in _g_rows
        ]
        expected_graham_values = [57.54733416491352, 125.25008024128239,
                                  165.8717278871037, 192.95282631765124,
                                  220.03392474819879, 260.65557239402006]
        check("Valuation: Graham EPS CAGR 3Y/5Y informational block",
              metric_text(at, "Historical EPS CAGR (3Y)") == "41.30%"
              and metric_text(at, "Historical EPS CAGR (5Y)") == "44.07%"
              and any("annualized diluted EPS growth over 3 years" in str(item.value)
                      for item in at.caption)
              and any("annualized diluted EPS growth over 5 years" in str(item.value)
                      for item in at.caption),
              str((metric_text(at, "Historical EPS CAGR (3Y)"),
                   metric_text(at, "Historical EPS CAGR (5Y)"))))
        check("Valuation: Market Growth Reference block",
              metric_text(at, "Yahoo Finance Earnings Growth") == "84.5%"
              and any("Market Growth Reference" in str(item.value)
                      for item in at.caption)
              and not any("Market Growth Reference" in value
                          for value in markdown_after_valuation)
              and any("Source: market_daily.growth_estimate" in str(item.value)
                      for item in at.caption)
              and any("not a verified horizon Forward EPS CAGR" in str(item.value)
                      for item in at.caption),
              str((metric_text(at, "Yahoo Finance Earnings Growth"),
                   [str(item.value) for item in at.caption
                    if "growth_estimate" in str(item.value)
                    or "Forward EPS CAGR" in str(item.value)])))
        check("Valuation: Graham 6 growth scenarios unchanged",
              graham_labels == ["0%", "5%", "8%", "10%", "12%", "15%"],
              str(graham_labels))
        check("Valuation: Graham Fair Values numerically unchanged (R5.7 แสดง 2 ตำแหน่ง)",
              len(graham_values) == len(expected_graham_values)
              and all(abs(actual - expected) < 0.0051
                      for actual, expected in zip(graham_values, expected_graham_values)),
              str(graham_values))
        check("Valuation: EPS CAGR + Market Growth Reference 3-column block",
              "reference_columns = st.columns(3, gap=\"small\")" in app_source
              and app_source.index("reference_columns = st.columns(3, gap=\"small\")")
              < app_source.index("graham_frame = pd.DataFrame(display_rows)"),
              "Reference metrics placement")
        check("Valuation: top summary compact balanced layout",
              'with st.container(key="valuation_summary_compact")' in app_source
              and 'fair_columns = st.columns(3, gap="small", vertical_alignment="bottom")' in app_source
              and 'zone_columns = st.columns(3, gap="small", vertical_alignment="bottom")' in app_source
              and 'method_columns = st.columns(len(sector_methods), gap="small", vertical_alignment="top")' in app_source,
              "top summary layout")
        graham_table_source = app_source.split(
            "graham_frame = pd.DataFrame(display_rows)", 1
        )[1][:1600]
        check("Valuation: Graham table R5.7 HTML (sticky label + Upside/Downside สี)",
              "fin-table-card" in graham_table_source
              and "fin-label-head" in graham_table_source
              and "fin-val-pos" in graham_table_source
              and "fin-val-neg" in graham_table_source
              and "ระดับการเติบโตของกำไร" in graham_table_source
              and "ความคุ้มค่า" in graham_table_source
              and 'width="content"' not in graham_table_source
              and "column_config=" not in graham_table_source,
              graham_table_source[:400])
        check("Graham comparison: upside / market expensive wording",
              "มูลค่าสูงกว่าตลาด" in app.format_graham_comparison(120.0, 100.0)
              and "Upside" in app.format_graham_comparison(120.0, 100.0)
              and "มูลค่าต่ำกว่าตลาด" in app.format_graham_comparison(80.0, 100.0)
              and "ตลาดแพงกว่า" in app.format_graham_comparison(80.0, 100.0),
              app.format_graham_comparison(120.0, 100.0))
        check("Valuation: matrix highlight = fin-val-pos class + theme token (R5.8)",
              '"fin-val-pos"' in app_source
              and "td.fin-val-pos { color: var(--fin-pos-text); }" in app_source
              and "#dcfce7" not in app_source)
        zone_markers = {
            "overview": next((index for index, value in enumerate(markdown_after_valuation)
                              if "Valuation Multiples & Quality Ratios" in value), None),
            "zones": next((index for index, value in enumerate(markdown_after_valuation)
                           if "สรุป Fair Value & โซนราคาซื้อ" in value), None),
            "dcf": next((index for index, value in enumerate(markdown_after_valuation)
                          if "1. DCF Fair Value" in value), None),
            "graham": next((index for index, value in enumerate(markdown_after_valuation)
                             if "3. Benjamin Graham" in value), None),
        }
        check("Valuation: Overview → โซนราคา → DCF → Graham",
              None not in zone_markers.values()
              and zone_markers["overview"] < zone_markers["zones"]
              < zone_markers["dcf"] < zone_markers["graham"],
              str(zone_markers))
        success_values = [str(item.value) for item in at.success]
        alert_values = ([str(item.value) for item in at.success]
                         + [str(item.value) for item in at.warning]
                         + [str(item.value) for item in at.error])
        check("Valuation: badges Quality / Valuation / zone alert",
              "fin-banner" in overview_md
              and "Quality Score" in overview_md
              and "Valuation Score" in overview_md
              and any("โซนราคา" in value for value in alert_values),
              str(success_values))
        check("Valuation: SEC EDGAR badge + ไม่มี Yahoo block",
              any("[SEC EDGAR]" in value for value in markdown_after_valuation)
              and not any("[Yahoo Finance" in value for value in markdown_after_valuation),
              str([value for value in markdown_after_valuation if "SEC EDGAR" in value or "Yahoo" in value]))
        check("Valuation: ไม่มี Yahoo forward cards ซ้ำ (มี Forward EPS เพียงใบเดียวใน Overview)",
              not ({"Forward P/E", "Forward PEG", "Growth Estimate"}
                   & set(metric_labels))
              and overview_md.count("Forward EPS") == 1,
              str(metric_labels))
        check("Overview: Formula & SEC Source expander",
              any("ที่มาและสูตรการคำนวณตัวชี้วัด" in getattr(item, "label", "")
                  for item in at.expander),
              str([getattr(item, "label", "") for item in at.expander]))
        _src_text = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
        check("Overview: ratio metric มี help tooltip สูตร (R5.6: เกณฑ์สีใน expander)",
              'def _rule_threshold_text' in _src_text
              and '"เกณฑ์สี (R5.6)"' in _src_text
              and "_overview_metric_level" in _src_text,
              "formula/threshold source missing")
        check("Stock Analysis: ไม่แสดงวันประกาศงบจาก Yahoo ในหน้าวิเคราะห์",
              not any("วันประกาศงบล่าสุด" in item.value for item in at.info),
              str([item.value for item in at.info]))
        markdown_values = [str(item.value) for item in at.markdown]
        app_source = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
        positions = {
            "market": next((index for index, value in enumerate(markdown_values)
                            if "ข้อมูลตลาดล่าสุด" in value), None),
            "overview": next((index for index, value in enumerate(markdown_values)
                              if "ภาพรวมหุ้น (Overview)" in value), None),
            "price": next((index for index, value in enumerate(markdown_values)
                           if "กราฟราคาหุ้น" in value), None),
            "bs": next((index for index, value in enumerate(markdown_values)
                        if "• งบดุล" in value), None),
        }
        check("ลำดับ: ตลาด → กราฟราคา → Overview → งบดุล",
              None not in positions.values()
              and positions["market"] < positions["price"]
              < positions["overview"] < positions["bs"],
              str(positions))
        source_market = app_source.index("render_market_snapshot(snapshot)")
        source_price = app_source.index("render_price_chart(ticker)")
        source_caption = app_source.index(
            'st.caption("Powered by Yahoofinance")'
        )
        source_overview = app_source.index("render_multiples_overview(ticker)")
        check("ลำดับการเรียก: Market → Price → Powered by Yahoofinance → Overview",
              source_market < source_price < source_caption < source_overview,
              f"{source_market}/{source_price}/{source_caption}/{source_overview}")
        market_func_source = app_source[
            app_source.index("def render_market_snapshot"):
            app_source.index("def render_earnings_dates")
        ]
        check("Yahoo attribution text: Powered by Yahoofinance below chart + old texts removed",
              "ข้อมูลตลาดและคาดการณ์จาก Yahoo Finance" not in market_func_source
              and "แหล่งข้อมูลราคา: yahoofinance" not in app_source
              and "ข้อมูลตลาดและคาดการณ์จาก Yahoo Finance (เพื่ออ้างอิงเท่านั้น)" not in app_source
              and any(str(item.value) == "Powered by Yahoofinance"
                      for item in at.caption),
              str([item.value for item in at.caption][:8]))
        check("Overview: compact spacing containers + scoped CSS + normalized headers",
              'with st.container(key="overview_compact")' in app_source
              and 'with st.container(key="overview_multiples_compact")' in app_source
              and '.st-key-overview_compact [data-testid="stVerticalBlock"] { gap:' in app_source
              and '.st-key-overview_compact [data-testid="stHorizontalBlock"] { gap:' in app_source
              and '.st-key-overview_compact [data-testid="stMarkdownContainer"] h3' in app_source
              and '.st-key-overview_multiples_compact [data-testid="stAlert"]' in app_source
              and 'font-size: 1.15rem' in app_source
              and 'margin: 0.4rem 0 0.35rem 0' in app_source
              and 'line-height: 1.4' in app_source
              and 'st.markdown("### ข้อมูลตลาดล่าสุด (Yahoo Finance)")' in app_source,
              "overview compact CSS missing")
        multiples_source = app_source[
            app_source.index("def render_multiples_overview("):
            app_source.index("def _fair_value_compare(")
        ]
        check("Overview ratios: R5.6 grouped health grids (6/6/4) ไม่มี legacy 5-column",
              "def _fill_metric_columns(columns, cards" in multiples_source
              and "column.empty()" in multiples_source
              and "model_row_columns = st.columns(5, gap=\"small\")" in multiples_source
              and '"fin-grid-3"' in app_source
              and '"fin-grid-4"' in app_source
              and "for _group in _OVERVIEW_GROUPS:" in multiples_source
              and "_overview_card_html(" in multiples_source
              and "sec_row_columns = st.columns(5" not in multiples_source
              and "extra_columns = st.columns(5" not in multiples_source
              and "yahoo_dividend_columns = st.columns(5" not in multiples_source,
              "R5.6 grid missing")
        sec_hdr_pos = multiples_source.index('st.markdown("**[SEC EDGAR]**")')
        groups_pos = multiples_source.index("for _group in _OVERVIEW_GROUPS:")
        fy_pos = multiples_source.index("Last Audited FY Reference — {_fy_label}")
        model_pos = multiples_source.index("model_cards = model_metric_cards")
        yahoo_box_pos = multiples_source.index(
            'with st.container(key="overview_yahoo_section")'
        )
        check("Overview ratios: single SEC EDGAR header; groups < FY table < model < Yahoo section",
              multiples_source.count('st.markdown("**[SEC EDGAR]**")') == 1
              and sec_hdr_pos < groups_pos < fy_pos < model_pos < yahoo_box_pos
              and "Cash Conversion Cycle (วัน)" in app_source
              and "SBC % of Revenue" in app_source
              and "[Yahoo · Display-only]" in multiples_source[yahoo_box_pos:]
              and "Dividend Yield" in multiples_source[yahoo_box_pos:]
              and "Dividend Rate" in multiples_source[yahoo_box_pos:]
              and "Ex-Dividend" in multiples_source[yahoo_box_pos:],
              "SEC/Yahoo section grouping order")
        check("Overview ratios: no (Yahoo) metric labels in source",
              '(Yahoo)' not in multiples_source
              and '(Yahoo)' not in app_source[
                  app_source.index("def render_market_snapshot"):
                  app_source.index("def render_earnings_dates")
              ],
              "(Yahoo) label remains")
        multiples_css_source = app_source[
            app_source.index(".st-key-overview_multiples_compact [data-testid=\"stVerticalBlock\"]"):
            app_source.index(".st-key-overview_multiples_compact [data-testid=\"stExpander\"]")
        ]
        check("Overview ratios: header breathing room (no clipping) + uniform card styling",
              "line-height: 1.4" in multiples_css_source
              and "margin: 0.4rem 0 0.35rem 0" in multiples_css_source
              and "margin-top: -" not in multiples_css_source
              and "margin-bottom: -" not in multiples_css_source
              and "min-height: 4.2rem" in multiples_css_source
              and "border-radius: 8px" in multiples_css_source
              and "padding-left: 4px" in multiples_css_source
              and "overflow: visible" in multiples_css_source
              and ".st-key-overview_yahoo_section" in multiples_css_source
              and "border-top: 1px solid" in multiples_css_source,
              "multiples CSS clipping risk")
        app_source = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
        check("กราฟราคาไม่ซ้ำซ้อน: render_price_chart ถูกเรียกครั้งเดียว",
              app_source.count("render_price_chart(ticker)") == 1,
              str(app_source.count("render_price_chart(ticker)")))
        check("กราฟราคาไม่ซ้ำซ้อน: หัวข้อกราฟราคาปรากฏครั้งเดียว",
              sum("กราฟราคาหุ้น" in value for value in markdown_values) == 1,
              str(sum("กราฟราคาหุ้น" in value for value in markdown_values)))
        check("Price chart: auto section on ticker load — no manual Yahoo button/banner",
              any("กราฟราคาหุ้น" in value for value in markdown_values)
              and not any(item.label == "โหลดกราฟราคา (Yahoo)" for item in at.button)
              and not any("ไม่มีการเรียกเครือข่ายอัตโนมัติบนหน้าโหลด" in str(item.value)
                          for item in at.info)
              and not any("โหลด" in str(getattr(item, "label", ""))
                          and "Yahoo" in str(getattr(item, "label", ""))
                          for item in at.button),
              str([item.label for item in at.button][-10:]))
        check("ค่าเริ่มต้นกราฟงบการเงิน = กราฟแท่ง",
              at.selectbox[2].value == "กราฟแท่ง", str(at.selectbox[2].value))
        timeframe_radios = [item for item in at.radio if item.label == "Timeframe (TF)"]
        check("Price timeframe: มี ALL และค่าเริ่มต้น 1D",
              bool(timeframe_radios)
              and "ALL" in list(timeframe_radios[0].options)
              and timeframe_radios[0].value == "1D",
              str(timeframe_radios[0].options) if timeframe_radios else "missing radio")
        check("ค่าเริ่มต้น EMA = 20/50/200",
              list(at.multiselect[0].value) == ["EMA 20", "EMA 50", "EMA 200"],
              str(at.multiselect[0].value))
        markdown_values = [str(item.value) for item in at.markdown]
        check("กราฟงบการเงิน: หัวข้อ USD Millions",
              any("USD Millions" in value for value in markdown_values),
              str(markdown_values[:8]))
        check("กราฟงบการเงิน R5.5: unit note + แถวซ้อน 1-3 (IS) ไม่มี legacy chart header",
              any("หน่วย: USD Millions" in value for value in markdown_values)
              and any("แถว 1 —" in value for value in markdown_values)
              and any("แถว 2 —" in value for value in markdown_values)
              and any("แถว 3 —" in value for value in markdown_values)
              and not any("**% Ratio**" in value for value in markdown_values),
              str([value for value in markdown_values
                   if "แถว" in value or "Margin" in value or "EPS" in value][:6]))
        def _markdown_section(values, start_marker, end_marker):
            start = next(i for i, value in enumerate(values) if start_marker in value)
            end = next(i for i, value in enumerate(values[start + 1:], start + 1)
                       if end_marker in value)
            return values[start:end]
        def _layout_sequence(section, patterns):
            sequence = []
            for value in section:
                text = str(value)
                for tag, pattern in patterns:
                    if pattern in text:
                        sequence.append(tag)
                        break
            return sequence
        is_md = _markdown_section(markdown_values, "#### • งบกำไรขาดทุน", "#### • งบดุล")
        is_seq = _layout_sequence(is_md, [
            ("table", "หน่วย: USD Millions"),
            ("chart", "แถว 1 —"),
            ("chart", "แถว 2 —"),
            ("chart", "แถว 3 —"),
            ("bridge", "GAAP Net Income Bridge"),
            ("ngaap", "Supplemental & Non-GAAP"),
        ])
        check("Layout IS: table -> Chart1 -> Chart2 -> Chart3 -> Bridge -> Supplemental (annual default)",
              is_seq == ["table", "chart", "chart", "chart", "bridge", "ngaap"],
              str(is_seq))
        bs_md = _markdown_section(markdown_values, "#### • งบดุล", "#### • งบกระแสเงินสด")
        bs_seq = _layout_sequence(bs_md, [
            ("table", "หน่วย: USD Millions"),
            ("chart", "แถว 1 —"),
            ("supp", "Balance Sheet Supplemental"),
        ])
        check("Layout BS: table -> main chart -> Supplemental (annual default)",
              bs_seq == ["table", "chart", "supp"],
              str(bs_seq))
        cf_md = _markdown_section(markdown_values, "#### • งบกระแสเงินสด",
                                  "#### Dividends + Buybacks vs FCF")
        cf_seq = _layout_sequence(cf_md, [
            ("table", "หน่วย: USD Millions"),
            ("chart", "แถว 1 —"),
            ("supp", "Cash Flow Supplemental"),
        ])
        check("Layout CF: table -> main chart -> Supplemental (annual default, no extra chart)",
              cf_seq == ["table", "chart", "supp"]
              and not any("Diluted Shares Trend" in value for value in cf_md),
              str(cf_seq))
        pair_layout_src = app_source[
            app_source.index("def render_statement_pair("):
            app_source.index("def format_enterprise_value(")
        ]
        check("render_statement_pair source: annual+quarterly table < charts < supplemental",
              pair_layout_src.index("_fin_render_table(annual,")
              < pair_layout_src.index('_fin_stacked_charts(frames, statement_type, chart_type, row_count, "annual")')
              < pair_layout_src.index('render_net_income_bridge(ticker, view="annual"')
              < pair_layout_src.index('render_supplemental_non_gaap(ticker, view="annual"')
              and pair_layout_src.index('_fin_stacked_charts(frames, statement_type, chart_type, row_count, "annual")')
              < pair_layout_src.index('render_balance_sheet_supplemental(ticker, view="annual"')
              and pair_layout_src.index('_fin_stacked_charts(frames, statement_type, chart_type, row_count, "annual")')
              < pair_layout_src.index('render_cash_flow_supplemental(ticker, view="annual"')
              and pair_layout_src.index("_fin_render_table(quarterly,")
              < pair_layout_src.index('_fin_stacked_charts(frames, statement_type, chart_type, row_count, "quarterly")')
              < pair_layout_src.index('render_net_income_bridge(ticker, view="quarterly"')
              < pair_layout_src.index('render_supplemental_non_gaap(ticker, view="quarterly"')
              and pair_layout_src.index('_fin_stacked_charts(frames, statement_type, chart_type, row_count, "quarterly")')
              < pair_layout_src.index('render_balance_sheet_supplemental(ticker, view="quarterly"')
              and pair_layout_src.index('_fin_stacked_charts(frames, statement_type, chart_type, row_count, "quarterly")')
              < pair_layout_src.index('render_cash_flow_supplemental(ticker, view="quarterly"')
              and "render_share_trend(ticker)" not in pair_layout_src,
              "statement pair layout order")
        annual_header_values = [
            str(value) for value in markdown_values
            if "งบรายปี (Annual)" in str(value)
        ]
        quarterly_header_values = [
            str(value) for value in markdown_values
            if "งบรายไตรมาส (Quarterly)" in str(value)
        ]
        view_radios = [item for item in at.radio
                       if "งบรายปี (Annual)" in list(item.options or [])]
        check("R5.5 view toggle งบรายปี/งบรายไตรมาส across IS/BS/CF",
              len(view_radios) == 3
              and all("งบรายไตรมาส (Quarterly)" in list(item.options)
                      for item in view_radios)
              and all(item.value == "งบรายปี (Annual)" for item in view_radios),
              str([(list(item.options), item.value) for item in view_radios]))
        check("Quarterly block source: view toggle + divider หลังจบ statement",
              'fin_view_' in pair_layout_src
              and 'fin_range_' in pair_layout_src
              and 'fin_rows_' in pair_layout_src
              and 'st.divider()' in pair_layout_src,
              "view/range/rows controls missing")
        check("กราฟ CF: Dividends + Buybacks vs FCF",
              any("Dividends + Buybacks vs FCF" in value for value in markdown_values),
              str([value for value in markdown_values if "Dividends" in value]))
        statement_frames = [item.value for item in at.dataframe]
        annual_div_frames = [
            frame for frame in statement_frames
            if {"Year", "Annual DPS", "Dividends Count",
                "Year-End Price", "Annual Yield %"} <= set(frame.columns)
        ]
        payout_div_frames = [
            frame for frame in statement_frames
            if {"Ex-Date", "Pay Date (N/A)", "Amount", "Currency",
                "Price on Ex-Date", "Yield on Ex-Date (%)"} <= set(frame.columns)
        ]
        check("CF: Yahoo 10Y dividend section + annual/per-payout tables",
              any("Dividend History — Yahoo Finance (Display-only, 10Y)" in value
                  for value in markdown_values)
              and any("Yahoo · Display-only" in str(item.value) for item in at.caption)
              and any("รายการปันผลรายครั้ง (Per-Payout) — Yahoo Finance"
                      in str(getattr(item, "label", ""))
                      for item in at.expander)
              and bool(annual_div_frames) and bool(payout_div_frames)
              and all(str(value) == "N/A"
                      for value in payout_div_frames[0]["Pay Date (N/A)"])
              and any(str(row["Year"]) == "2026" and str(row["Dividends Count"]) == "3"
                      for row in annual_div_frames[0].to_dict("records")),
              str(([list(frame.columns) for frame in annual_div_frames],
                   [list(frame.columns) for frame in payout_div_frames],
                   [getattr(item, "label", "") for item in at.expander])))
        check("CF: Diluted Shares Trend chart",
              any("Diluted Shares Trend (Split-Adjusted)" in value
                  for value in markdown_values),
              str([value for value in markdown_values if "Diluted Shares" in value]))
        check("ป้ายแหล่งข้อมูล SEC EDGAR + ไม่มี Yahoo dividend block",
              any("[SEC EDGAR • งบการเงินจริง]" in value for value in markdown_values)
              and not any("[Yahoo Finance • ข้อมูลตลาดและคาดการณ์" in value
                           for value in markdown_values),
              str([value for value in markdown_values if "SEC EDGAR" in value or "Yahoo Finance" in value]))
        _is_view_radios = [item for item in at.radio
                           if "งบรายปี (Annual)" in list(item.options or [])]
        _is_view_radios[0].set_value("งบรายไตรมาส (Quarterly)").run()
        check("Quarterly: ป้าย Unaudited (10-Q / 6-K)",
              any("Unaudited (10-Q / 6-K)" in item.value for item in at.caption),
              str([item.value for item in at.caption][:8]))
        _q_md = " ".join(str(item.value) for item in at.markdown)
        check("Quarterly view: ตาราง + กราฟแถวซ้อนยัง render (0 exception)",
              len(at.exception) == 0
              and "fin-table" in _q_md
              and "แถว 1 —" in _q_md,
              str([str(e.value)[:80] for e in at.exception]))
        _is_view_radios = [item for item in at.radio
                           if "งบรายปี (Annual)" in list(item.options or [])]
        _is_view_radios[0].set_value("งบรายปี (Annual)").run()
        check("กราฟงบการเงิน: ไม่มีข้อความ ซ้าย —/ขวา —",
              not any("ซ้าย —" in value or "ขวา —" in value for value in markdown_values),
              str([value for value in markdown_values if "ซ้าย" in value or "ขวา" in value]))

        at.selectbox[1].set_value("5 ปี").run()
        check("sync ช่วงเวลารายปีทั้ง 3 งบ",
              [at.selectbox[index].value for index in (1, 3, 5)] == ["5 ปี"] * 3,
              str([at.selectbox[index].value for index in (1, 3, 5)]))

        at.selectbox[0].set_value("JPM").run()
        check("เลือก JPM: ไม่มี exception", len(at.exception) == 0, str(list(at.exception)))
        jpm_markdown = " ".join(str(item.value) for item in at.markdown)
        jpm_caption_text = " ".join(str(item.value) for item in at.caption)
        check("JPM: zone summary ใช้ Bank/Justified P/B",
              "สรุป Fair Value & โซนราคาซื้อ" in jpm_markdown
              and "Justified P/B" in (jpm_markdown + jpm_caption_text)
              and "Capital Model: Bank" in (jpm_markdown + jpm_caption_text),
              (jpm_markdown + jpm_caption_text)[:800])
        check("JPM: DCF section แจ้งว่าไม่มีข้อมูล FCF พอ",
              any("ไม่มีข้อมูล FCF" in item.value or "FCF" in item.value
                  for item in at.info),
              str([item.value for item in at.info]))
        jpm_metrics = [item.label for item in at.metric]
        check("JPM: Bank cards NII/NIM/ROA/Provision",
              {"NII", "NIM (%)", "ROA (%)", "Provision for Credit Losses"}
              <= set(jpm_metrics), str(jpm_metrics))
        check("JPM: Financial statements แสดง Interest Income/NII/Provision",
              {"Interest Income", "Interest Expense", "Net Interest Income (NII)",
               "Provision for Credit Losses"} <= set(
                  app.load_statement("JPM", "IS", "annual")["table"].index),
              str(app.load_statement("JPM", "IS", "annual")["table"].index))

        jpm_revenue_text = " ".join(str(item.value) for item in at.markdown)
        check("JPM: Bank Revenue sections 1–5",
              all(label in jpm_revenue_text for label in
                  ("Income Composition Mix", "Bank Income Trend",
                   "Interest Spread & Provisions", "Geographical Revenue",
                   "Income & Margin")),
              jpm_revenue_text[:1200])
        check("JPM: Income Composition table present",
              any("Interest Income" in str(frame.value.values)
                  for frame in at.dataframe)
              and bool(app.load_financial_income_breakdown("JPM")["components"]),
              str([list(frame.value.columns) for frame in at.dataframe][:4]))
        check("JPM: Bank Revenue renderer ไม่มี Yahoo financial block",
              "render_bank_revenue_margin" in app_source
              and "Yahoo Finance" not in app_source.split("def render_bank_revenue_margin", 1)[1].split("\ndef ", 1)[0])

        at.selectbox[0].set_value("TSM").run()
        check("เลือก TSM: ไม่มี exception (Graham g default ถูก clamp)",
              len(at.exception) == 0, str(list(at.exception)))
        check("Stock Analysis: ไม่มีป้าย 6K_HTML_UNAUDITED ที่หัวหน้า",
              not any("Quality flags: 6K_HTML_UNAUDITED" in item.value for item in at.warning),
              str([item.value for item in at.warning]))
        _tsm_view_radios = [item for item in at.radio
                            if "งบรายปี (Annual)" in list(item.options or [])]
        _tsm_view_radios[0].set_value("งบรายไตรมาส (Quarterly)").run()
        check("Stock Analysis: มีหมายเหตุ 6-K* ใต้ quarterly",
              any("6-K*" in item.value and "สอบบัญชี" in item.value for item in at.info),
              str([item.value for item in at.info]))
        _tsm_view_radios = [item for item in at.radio
                            if "งบรายปี (Annual)" in list(item.options or [])]
        _tsm_view_radios[0].set_value("งบรายปี (Annual)").run()
        check("Stock Analysis: แสดง Remark ของ TTM บนหน้า TSM",
              any("Remark: SEC 6-K + Yahoo OCF" in item.value for item in at.caption),
              str([item.value for item in at.caption][:8]))
        check("Stock Analysis: ไม่มีป้าย Quality flags FY_PROXY_TTM",
              not any("FY_PROXY_TTM" in item.value for item in at.warning),
              str([item.value for item in at.warning]))

        at.selectbox[0].set_value("GFS").run()
        check("Valuation: Graham EPS CAGR + Market Growth missing แสดง N/A",
              metric_text(at, "Historical EPS CAGR (3Y)") == "-15.34%"
              and metric_text(at, "Historical EPS CAGR (5Y)") == "N/A"
              and metric_text(at, "Yahoo Finance Earnings Growth") == "N/A"
              and len(at.exception) == 0,
              str((metric_text(at, "Historical EPS CAGR (3Y)"),
                   metric_text(at, "Historical EPS CAGR (5Y)"),
                   metric_text(at, "Yahoo Finance Earnings Growth"), list(at.exception))))

        at.selectbox[0].set_value("NEE").run()
        nee_info = " ".join(str(item.value) for item in at.info)
        check("Valuation: Utility banner explains FCFF DCF not applicable",
              len(at.exception) == 0
              and "Utilities" in nee_info
              and "MODEL_NOT_MEANINGFUL" in nee_info
              and "CapEx" in nee_info
              and metric_text(at, "1. DCF Fair Value (Base)") == "N/A"
              and any("Gordon Growth Model" in str(item.value) for item in at.caption)
              and not any("Missing Data:" in str(item.value) for item in at.warning),
              str((list(at.exception), nee_info[:500],
                   [str(item.value) for item in at.warning])))
        nee_audit_frames = []
        for frame in at.dataframe:
            frame_df = frame.value
            if "รายการ" in frame_df.columns and "ค่า" in frame_df.columns:
                if "Adjusted FCFF ฐานคำนวณ" in set(frame_df["รายการ"].astype(str)):
                    nee_audit_frames.append(frame_df)
        nee_audit_df = nee_audit_frames[-1] if nee_audit_frames else None
        nee_audit_map = (
            dict(zip(nee_audit_df["รายการ"].astype(str), nee_audit_df["ค่า"].astype(str)))
            if nee_audit_df is not None else {}
        )
        check("Valuation: NEE audit shows negative FCFF + WACC/Ke/Kd",
              str(nee_audit_map.get("Adjusted FCFF ฐานคำนวณ", "")).startswith("$-")
              # WACC ขึ้นกับราคาหุ้นสด (E/V weights จาก market cap — NEE ราคา
              # รีเฟรชทุกวัน) → ตรวจย่าน ไม่ pin ทศนิยม 2 ตำแหน่ง (เคย drift
              # 6.36→6.26→6.29% ตามราคา yfinance); K_e ผันตาม rf/DGS10 สด
              # รายวัน (drift 7.83→7.90%) → ย่าน 7.0–9.0%
              and (lambda w: 5.8 <= float(w.rstrip("%")) <= 6.8)(
                  str(nee_audit_map.get("WACC", "")))
              and (lambda k: 7.0 <= float(k.rstrip("%")) <= 9.0)(
                  str(nee_audit_map.get("K_e (Cost of Equity)", "")))
              and str(nee_audit_map.get("K_d (Cost of Debt)", "")) == "4.14%",
              str(nee_audit_map))

        foreign_section5_expectations = {
            "TSM": ["$105.29B", "$17.26B"],
            "ASML": ["$11.65B"],
            "NOK": ["$1.11B", "$22.51B"],
        }
        for foreign_ticker, expected_cells in foreign_section5_expectations.items():
            at.selectbox[0].set_value(foreign_ticker).run()
            foreign_frames = [item.value for item in at.dataframe]
            foreign_section5 = [
                frame for frame in foreign_frames
                if "Latest FY Revenue" in frame.columns
                and "Segment Adjusted EBITDA" in frame.columns
            ]
            monetary_columns = ["Latest Quarter Revenue", "Latest FY Revenue",
                                "Segment Adjusted EBITDA"]
            monetary_values = []
            pct_ok = True
            for frame in foreign_section5:
                fy_cols = [col for col in frame.columns if col.startswith("FY ")]
                for column in monetary_columns + fy_cols:
                    for value in frame[column]:
                        text = str(value)
                        monetary_values.append(text)
                        if text != "N/A" and not re.match(r"^\$-?[\d,]+\.\d{2}[BMT]?$", text):
                            pct_ok = False
                for column in ("YoY (%)", "3Y CAGR (%)", "Share (%)",
                               "Gross Margin (%)", "Operating Margin (%)"):
                    for value in frame[column]:
                        text = str(value)
                        if text != "N/A" and not re.match(r"^-?[\d,]+\.\d{2}%$", text):
                            pct_ok = False
            foreign_caption = any(
                "หน่วยตัวเลขทางการเงิน: USD" in str(item.value)
                and "Period-average FX" in str(item.value)
                for item in at.caption
            )
            foreign_kpi_ok = any(
                "ตัวชี้วัด (KPI)" in frame.columns and "หน่วย" in frame.columns
                and "source_note" not in frame.columns
                and "Revenue (latest FY)" not in frame.columns
                for frame in foreign_frames
            )
            check(f"Revenue section 5 USD: {foreign_ticker} monetary cells + USD caption",
                  len(at.exception) == 0 and bool(foreign_section5)
                  and pct_ok and foreign_caption and foreign_kpi_ok
                  and all(any(expected in value for value in monetary_values)
                          for expected in expected_cells),
                  str((monetary_values[:18], foreign_caption,
                       foreign_kpi_ok, list(at.exception))))

        at.sidebar.radio[0].set_value("Stock Ranking").run()
        check("render Stock Ranking: ไม่มี exception", len(at.exception) == 0, str(list(at.exception)))
        _stock_rank_md = " ".join(str(item.value) for item in at.markdown)
        check("render Stock Ranking: own menu แสดง HTML table ลิงก์ ?ticker= ไม่มี dataframe/checkbox",
              len(at.dataframe) == 0
              and len(at.checkbox) == 0
              and "stock-ranking-table" in _stock_rank_md
              and 'href="?ticker=' in _stock_rank_md
              and 'target="_self"' in _stock_rank_md
              and "selection_mode" not in _stock_rank_md,
              str((len(at.dataframe), len(at.checkbox), _stock_rank_md[:200])))
        check("render Stock Ranking: มี sort selector เรียงลำดับตาม",
              len(at.selectbox) >= 1
              and at.selectbox[0].label == "เรียงลำดับตาม",
              str([(item.label, item.value) for item in at.selectbox[:2]]))
        check("render Stock Ranking: ไม่มีปุ่ม Refresh SEC (ย้ายไป Stock Analysis empty state)",
              not any(item.label == "Refresh SEC" for item in at.button),
              str([item.label for item in at.button]))

    os.environ.pop("STOCK_APP_SKIP_MACRO_REFRESH", None)
    os.environ.pop("STOCK_APP_SKIP_MARKET_TICKER_STRIP", None)
    os.environ.pop("STOCK_APP_SKIP_MARKET_HEATMAP", None)
    os.environ.pop("STOCK_APP_SKIP_YAHOO_PORTFOLIO_REFRESH", None)

    sec6_md, sec6_caption, sec6_info, sec6_frames = [], [], [], []
    sec6_metrics = []
    fake_cols = mock.MagicMock()
    fake_cols.__getitem__.side_effect = lambda idx: mock.MagicMock(
        metric=lambda *a, **k: sec6_metrics.append((a, k))
    )
    sec6_note = "บริษัทเปิดเผย Backlog 5.2 พันล้านดอลลาร์ และ RPO 9.4 พันล้านดอลลาร์ ณ สิ้นปีบัญชี"
    sec6_rows = [
        {"kpi_name": "Revenue Remaining Performance Obligation", "unit": "USD",
         "period_label": "FY2025", "kpi_value": 179_200_000_000.0,
         "source_note": "AUTO_SEC:us-gaap:RevenueRemainingPerformanceObligation",
         "source": "AUTO_SEC"},
        {"kpi_name": "Restructuring And Related Cost Number Of Positions Eliminated",
         "unit": "Positions", "period_label": "FY2025", "kpi_value": 1200.0,
         "source_note": "AUTO_SEC:us-gaap:RestructuringAndRelatedCostNumberOfPositionsEliminated",
         "source": "AUTO_SEC"},
        {"kpi_name": "Entity Number Of Employees", "unit": "Employees",
         "period_label": "FY2025", "kpi_value": 25000.0,
         "source_note": "AUTO_SEC:us-gaap:EntityNumberOfEmployees", "source": "AUTO_SEC"},
    ]
    with (
        mock.patch.object(
            app, "load_rpo_backlog_data",
            return_value={
                "metrics": {
                    "rpo": {"value": 179_200_000_000.0, "yoy": 10.5, "ratio": 1.0,
                            "history": [{"period_end_date": "2025-11-02",
                                         "value_usd": 179_200_000_000.0}]},
                    "backlog": {"value": None, "yoy": None, "ratio": None, "history": []},
                },
                "rows": [{
                    "line_item": "rpo", "period_end_date": "2025-11-02",
                    "period_type": "FY", "fiscal_year": 2025,
                    "value_usd": 179_200_000_000.0,
                    "source_tag": "us-gaap:RevenueRemainingPerformanceObligation",
                    "unit": "USD",
                }],
            },
        ),
        mock.patch.object(app, "load_segment_kpi_rows", return_value=sec6_rows),
        mock.patch.object(app, "load_ticker_kpi_fx_map", return_value={}),
        mock.patch.object(app, "load_backlog_rpo_note", return_value=sec6_note),
        mock.patch.object(app.st, "markdown",
                          side_effect=lambda *a, **k: sec6_md.append(" ".join(str(x) for x in a))),
        mock.patch.object(app.st, "caption",
                          side_effect=lambda *a, **k: sec6_caption.append(" ".join(str(x) for x in a))),
        mock.patch.object(app.st, "info",
                          side_effect=lambda *a, **k: sec6_info.append(" ".join(str(x) for x in a))),
        mock.patch.object(app.st, "dataframe",
                          side_effect=lambda frame, **k: sec6_frames.append(frame)),
        mock.patch.object(app.st, "plotly_chart"),
        mock.patch.object(app.st, "columns", return_value=fake_cols),
    ):
        app.render_segment_kpis("AVGO", ["Product"], analysis=None)
    sec6_md_text = " ".join(sec6_md)
    sec6_caption_text = " ".join(sec6_caption)
    sec6_frame_text = " ".join(frame.to_string() for frame in sec6_frames)
    check("Section 6 KPI table: restructuring/headcount/employee metrics excluded, RPO retained",
          "Restructuring" not in sec6_frame_text
          and "Positions Eliminated" not in sec6_frame_text
          and "Employees" not in sec6_frame_text
          and "Remaining Performance Obligation" in sec6_frame_text
          and "RPO" in sec6_frame_text,
          sec6_frame_text[:800])
    check("Section 6 Order Backlog N/A: cached 10-K/20-F backlog_rpo_note + ASC 606 RPO caption",
          sec6_note in sec6_md_text
          and any("N/A — ไม่ได้เปิดเผยข้อมูลใน XBRL" in item for item in sec6_info)
          and "บริษัทเปิดเผยข้อมูลในรูป RPO ตามมาตรฐาน ASC 606 แทน Order Backlog แบบเดิม"
              in sec6_caption_text,
          str((sec6_md_text[-400:], sec6_caption_text[-300:], sec6_info)))

    valuation_missing_fcff = {
        "ticker": "TESTV", "price": 100.0, "capital_model": "asset_heavy",
        "capital_model_label": "Asset Heavy", "graham_ttm_eps": 5.0,
        "graham_aaa_yield": 4.5, "eps_cagr_3y": 0.10, "eps_cagr_5y": 0.10,
        "analyst_growth_3y": 0.10,
    }
    dcf_missing_fcff = {
        "fair_value": None, "source": "Adjusted FCFF (Normalized 3Y)",
        "growth_pct": 10.0, "wacc_pct": 8.5, "warnings": [],
        "scenarios": [
            {"name": "Bear", "fair_value": None, "wacc_pct": 10.0},
            {"name": "Base", "fair_value": None, "wacc_pct": 8.5},
            {"name": "Bull", "fair_value": None, "wacc_pct": 7.0},
        ],
        "audit": {
            "base_fcf": None, "net_cash": 500_000_000_000.0,
            "wacc": 0.085, "ke": 0.09, "kd": 0.04,
            "tax_wacc": 0.21, "tax_interest": 0.21, "tax_sbc": 0.0,
            "shares_0": 100.0, "growth": 0.10, "terminal_growth": 0.025,
            "flags": ["fcff_missing"], "tax_wacc_source": "normalized_etr_proxy",
            "tax_interest_source": "normalized_etr_proxy",
        },
    }
    sector_mock = {
        "fair_value": 120.0, "primary_method": "EV/EBITDA", "methods": [],
    }
    graham_mock_rows = [{
        "growth_pct": 8.0, "สเกล Growth (g)": "8%",
        "Graham Intrinsic Value ($)": 100.0, "Margin of Safety (%)": 0.0,
    }]
    val_metrics, val_captions, val_infos, val_frames = [], [], [], []
    val_session = mock.MagicMock()
    val_session.get.side_effect = lambda key, default=None: default

    def _fake_value_columns(spec, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        columns = []
        for _ in range(count):
            column = mock.MagicMock()
            column.metric.side_effect = lambda label, value, *a, **k: val_metrics.append((label, value))
            column.caption.side_effect = lambda text, *a, **k: val_captions.append(str(text))
            columns.append(column)
        return columns

    with (
        mock.patch.object(app, "cached_default_valuation",
                          return_value=valuation_missing_fcff),
        mock.patch.object(app, "cached_dcf_fair_value",
                          return_value=dcf_missing_fcff),
        mock.patch.object(app, "cached_sector_fair_value",
                          return_value=sector_mock),
        mock.patch.object(app, "simulate_graham_scales",
                          return_value=graham_mock_rows),
        mock.patch.object(
            app.st, "radio",
            return_value="Adjusted FCFF — Normalized 3Y (แนะนำสำหรับธุรกิจลงทุนหนัก)"),
        mock.patch.object(app.st, "session_state", val_session),
        mock.patch.object(app.st, "subheader"),
        mock.patch.object(app.st, "markdown"),
        mock.patch.object(app.st, "divider"),
        mock.patch.object(app.st, "warning"),
        mock.patch.object(app.st, "error"),
        mock.patch.object(app.st, "success"),
        mock.patch.object(app.st, "info",
                          side_effect=lambda *a, **k: val_infos.append(" ".join(str(x) for x in a))),
        mock.patch.object(app.st, "caption",
                          side_effect=lambda *a, **k: val_captions.append(" ".join(str(x) for x in a))),
        mock.patch.object(app.st, "columns", side_effect=_fake_value_columns),
        mock.patch.object(app.st, "container", side_effect=lambda *a, **k: mock.MagicMock()),
        mock.patch.object(app.st, "expander", side_effect=lambda *a, **k: mock.MagicMock()),
        mock.patch.object(app.st, "dataframe",
                          side_effect=lambda frame, **k: val_frames.append(frame)),
        mock.patch.object(app.st, "column_config", mock.MagicMock()),
    ):
        app.render_valuation("TESTV")
    val_audit_frame = next(
        (frame for frame in val_frames
         if isinstance(frame, pd.DataFrame)
         and list(frame.columns) == ["รายการ", "ค่า"]),
        None,
    )
    val_audit_map = (
        dict(zip(val_audit_frame["รายการ"].astype(str), val_audit_frame["ค่า"].astype(str)))
        if val_audit_frame is not None else {}
    )
    val_metric_map = dict(val_metrics)
    val_caption_text = " ".join(val_captions)
    check("Audit Breakdown UI: WACC / K_e / K_d / tax / Net Cash shown when FCFF N/A",
          val_audit_map.get("Adjusted FCFF ฐานคำนวณ") == "N/A"
          and val_audit_map.get("WACC") == "8.50%"
          and val_audit_map.get("K_e (Cost of Equity)") == "9.00%"
          and val_audit_map.get("K_d (Cost of Debt)") == "4.00%"
          and val_audit_map.get("T_WACC") == "21.00%"
          and val_audit_map.get("T_i (Interest Tax)") == "21.00%"
          and "500.00B" in str(val_audit_map.get("Net Cash (Cash − Debt รวม Lease)", "")),
          str(val_audit_map))
    check("Buy Zone UI fallback: DCF N/A → average Sector + Graham with badge and zones",
          val_metric_map.get("1. DCF Fair Value (Base)") == "N/A"
          and val_metric_map.get("🟢 โซนน่าซื้อ") == "< $88.00"
          and "อ้างอิง Relative/Graham Fair Value" in val_caption_text
          and "ไม่สามารถประเมินโซนราคาได้" not in " ".join(val_infos),
          str((val_metric_map, val_caption_text[-400:], val_infos)))

    geo_mem = sqlite3.connect(":memory:")
    geo_mem.row_factory = sqlite3.Row
    geo_mem.executescript("""
        CREATE TABLE canonical_financials (
            ticker TEXT, statement_type TEXT, line_item TEXT,
            period_type TEXT, period_end_date TEXT,
            fiscal_year INTEGER, value_usd REAL
        );
        INSERT INTO canonical_financials VALUES
            ('PMGEO','IS','revenue','Y','2025-12-31',2025,40000000000.0);
    """)
    japan_only_geo = {
        "has_data": True, "ticker": "PMGEO",
        "periods": ["2025-12-31"], "latest_period": "2025-12-31",
        "regions": ["Japan"],
        "rows": [{
            "segment_name": "Japan", "region": "Japan",
            "values_usd_millions": {"2025-12-31": 4200.0},
            "latest_revenue_usd_millions": 4200.0,
            "latest_share_pct": 100.0, "yoy_pct": None,
        }],
        "values_usd_millions": pd.DataFrame(
            {"Japan": [4200.0]}, index=["2025-12-31"]
        ),
        "adjustments_eliminations": [],
    }
    reconciled_geo = app.reconcile_geographical_revenue_with_total(
        japan_only_geo, "PMGEO",
        revenue_by_period={"2025-12-31": 40_000_000_000.0},
    )
    recon_rows = {str(row.get("segment_name")): row for row in reconciled_geo["rows"]}
    check("Section 4 residual: Japan-only 4,200M vs 40,000M → Other Countries 35,800M, Japan 10.50%",
          "Other Countries (Unallocated)" in recon_rows
          and abs(float(recon_rows["Other Countries (Unallocated)"]["latest_revenue_usd_millions"]) - 35_800.0) < 1e-6
          and abs(float(recon_rows["Japan"]["latest_share_pct"]) - 10.50) < 1e-6
          and abs(float(recon_rows["Other Countries (Unallocated)"]["latest_share_pct"]) - 89.50) < 1e-6
          and list(reconciled_geo["values_usd_millions"].columns)
              == ["Japan", "Other Countries (Unallocated)"],
          str(recon_rows))
    geo_ui_md, geo_ui_cap, geo_ui_figs, geo_ui_frames = [], [], [], []
    orig_geo_get_conn = app.get_connection
    orig_geo_loader = app.load_geographical_revenue
    app.get_connection = lambda: geo_mem
    app.load_geographical_revenue = lambda ticker, years=5: japan_only_geo
    try:
        with (
            mock.patch.object(
                app.st, "markdown",
                side_effect=lambda *a, **k: geo_ui_md.append(" ".join(str(x) for x in a))),
            mock.patch.object(
                app.st, "caption",
                side_effect=lambda *a, **k: geo_ui_cap.append(" ".join(str(x) for x in a))),
            mock.patch.object(
                app.st, "plotly_chart",
                side_effect=lambda fig, **k: geo_ui_figs.append(fig)),
            mock.patch.object(
                app.st, "dataframe",
                side_effect=lambda frame, **k: geo_ui_frames.append(frame)),
            mock.patch.object(app.st, "info"),
        ):
            app.render_geographical_revenue("PMGEO")
    finally:
        app.get_connection = orig_geo_get_conn
        app.load_geographical_revenue = orig_geo_loader
        geo_mem.close()
    geo_ui_table = geo_ui_frames[0] if geo_ui_frames else None
    geo_ui_table_map = (
        {str(row["ภูมิภาค / ประเทศ"]): row for _, row in geo_ui_table.iterrows()}
        if geo_ui_table is not None else {}
    )
    geo_ui_map_locations = []
    geo_ui_bar_names = []
    if len(geo_ui_figs) >= 2:
        map_trace = geo_ui_figs[0].data[0] if geo_ui_figs[0].data else None
        if map_trace is not None and getattr(map_trace, "locations", None) is not None:
            geo_ui_map_locations = list(map_trace.locations)
        geo_ui_bar_names = [trace.name for trace in geo_ui_figs[1].data]
    check("Section 4 UI: residual row rendered in chart/table, excluded from choropleth, share 10.50%",
          geo_ui_table is not None
          and geo_ui_table_map.get("Japan", {}).get("Latest % Mix") == "10.50%"
          and geo_ui_table_map.get("Other Countries (Unallocated)", {}).get("Revenue (USD Millions)") == "35,800.00"
          and geo_ui_table_map.get("Other Countries (Unallocated)", {}).get("Latest % Mix") == "89.50%"
          and "Other Countries (Unallocated)" in geo_ui_bar_names
          and "JPN" in geo_ui_map_locations
          and "Other Countries (Unallocated)" not in geo_ui_map_locations
          and any("Other Countries (Unallocated)" in text for text in geo_ui_cap),
          str((geo_ui_table_map, geo_ui_bar_names, geo_ui_map_locations, geo_ui_cap)))

    macro_calls = []
    macro_now = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    with tempfile.TemporaryDirectory() as tmp:
        macro_db = Path(tmp) / "macro_ttl.db"
        ingestor.init_db(macro_db)

        def _set_macro_row(fetched_at, value=4.25):
            conn = ingestor.get_connection(macro_db)
            try:
                conn.execute("DELETE FROM macro_rates")
                conn.execute(
                    "INSERT INTO macro_rates(series_code, observation_date, value,"
                    " unit, source, fetched_at) VALUES"
                    " ('DGS10','2026-12-14',?,'percent','FRED',?)",
                    (value, fetched_at),
                )
                conn.commit()
            finally:
                conn.close()

        def _fake_macro_backfill(*args, **kwargs):
            macro_calls.append((args, kwargs))
            conn = ingestor.get_connection(macro_db)
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO macro_rates(series_code, observation_date,"
                    " value, unit, source, fetched_at) VALUES"
                    " ('DGS10','2026-12-15',4.5,'percent','FRED',?)",
                    (macro_now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),),
                )
                conn.commit()
            finally:
                conn.close()
            return {"rows": 5, "missing": [], "errors": []}

        # (a1) Empty macro_rates triggers refresh on load and records session marker.
        _set_macro_row(macro_now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
        conn = ingestor.get_connection(macro_db)
        conn.execute("DELETE FROM macro_rates")
        conn.commit(); conn.close()
        macro_state = {}
        with (
            mock.patch.dict(os.environ, {"STOCK_APP_SKIP_MACRO_REFRESH": "0"}),
            mock.patch.object(app, "backfill_macro_history", side_effect=_fake_macro_backfill),
            mock.patch.object(app.st, "spinner", side_effect=lambda *a, **k: mock.MagicMock()),
            mock.patch.object(app.st, "cache_data", mock.MagicMock()),
        ):
            macro_first = app.auto_refresh_macro_indicators_once(
                macro_state, db_path=macro_db, now=macro_now
            )
            macro_second = app.auto_refresh_macro_indicators_once(
                macro_state, db_path=macro_db, now=macro_now
            )
        conn = ingestor.get_connection(macro_db)
        latest_after_empty = app.get_latest_macro_updated_at(macro_db)
        cached_row = conn.execute(
            "SELECT value, fetched_at FROM macro_rates WHERE series_code='DGS10'"
        ).fetchone()
        conn.close()
        check("Macro TTL: empty macro_rates triggers refresh; session marker set once",
              len(macro_calls) == 1
              and macro_first is not None and macro_first.get("refreshed") is True
              and macro_second is None
              and bool(macro_state.get("macro_auto_refreshed_once"))
              and latest_after_empty == macro_now
              and cached_row is not None and abs(float(cached_row["value"]) - 4.5) < 1e-9
              and "Refresh Macro" not in app_source
              and "อัปเดตข้อมูล Macro (Refresh Macro)" not in app_source,
              str((macro_calls, macro_state, latest_after_empty)))

        # (a2) >= 1-hour-old fetched_at triggers refresh.
        old_stamp = (macro_now - timedelta(seconds=3600)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        _set_macro_row(old_stamp, value=4.2)
        macro_calls.clear()
        old_state = {}
        with (
            mock.patch.dict(os.environ, {"STOCK_APP_SKIP_MACRO_REFRESH": "0"}),
            mock.patch.object(app, "backfill_macro_history", side_effect=_fake_macro_backfill),
            mock.patch.object(app.st, "spinner", side_effect=lambda *a, **k: mock.MagicMock()),
            mock.patch.object(app.st, "cache_data", mock.MagicMock()),
        ):
            old_result = app.auto_refresh_macro_indicators_once(
                old_state, db_path=macro_db, now=macro_now
            )
        latest_after_old = app.get_latest_macro_updated_at(macro_db)
        check("Macro TTL: >=1h-old macro_rates triggers Yahoo/FRED refresh + UTC timestamp",
              len(macro_calls) == 1
              and old_result is not None and old_result.get("refreshed") is True
              and old_result.get("fallback") is False
              and latest_after_old == macro_now
              and bool(old_state.get("macro_auto_refreshed_once")),
              str((macro_calls, old_result, latest_after_old)))

        # (b) < 1-hour-old macro_rates skips network across fresh sessions.
        fresh_stamp = (macro_now - timedelta(seconds=3599)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        _set_macro_row(fresh_stamp, value=4.2)
        macro_calls.clear()
        fresh_results = []
        with (
            mock.patch.dict(os.environ, {"STOCK_APP_SKIP_MACRO_REFRESH": "0"}),
            mock.patch.object(app, "backfill_macro_history",
                              side_effect=AssertionError("network should not be called")),
            mock.patch.object(app.st, "spinner", side_effect=lambda *a, **k: mock.MagicMock()),
            mock.patch.object(app.st, "cache_data", mock.MagicMock()),
        ):
            fresh_results.append(app.auto_refresh_macro_indicators_once(
                {}, db_path=macro_db, now=macro_now
            ))
            fresh_results.append(app.auto_refresh_macro_indicators_once(
                {}, db_path=macro_db, now=macro_now
            ))
        conn = ingestor.get_connection(macro_db)
        fresh_row = conn.execute(
            "SELECT value, fetched_at FROM macro_rates WHERE series_code='DGS10'"
        ).fetchone()
        conn.close()
        check("Macro TTL: <1h-old macro_rates skips Yahoo/FRED across fresh sessions; serves SQLite",
              len(macro_calls) == 0
              and all(item is not None and item.get("skipped") is True
                      and item.get("refreshed") is False
                      and item.get("reason") == "fresh_sqlite_cache"
                      for item in fresh_results)
              and fresh_row is not None
              and abs(float(fresh_row["value"]) - 4.2) < 1e-9
              and fresh_row["fetched_at"] == fresh_stamp,
              str((macro_calls, fresh_results, dict(fresh_row) if fresh_row else None)))

        # (c) API errors/timeouts fall back cleanly to existing SQLite rows.
        _set_macro_row(old_stamp, value=4.2)
        macro_calls.clear()
        error_state = {}
        with (
            mock.patch.dict(os.environ, {"STOCK_APP_SKIP_MACRO_REFRESH": "0"}),
            mock.patch.object(app, "backfill_macro_history",
                              side_effect=TimeoutError("FRED timeout")),
            mock.patch.object(app.st, "spinner", side_effect=lambda *a, **k: mock.MagicMock()),
            mock.patch.object(app.st, "cache_data", mock.MagicMock()),
        ):
            error_result = app.auto_refresh_macro_indicators_once(
                error_state, db_path=macro_db, now=macro_now
            )
        conn = ingestor.get_connection(macro_db)
        fallback_row = conn.execute(
            "SELECT value, fetched_at FROM macro_rates WHERE series_code='DGS10'"
        ).fetchone()
        conn.close()
        check("Macro TTL: API error/timeout falls back to cached SQLite without crashing",
              error_result is not None
              and error_result.get("fallback") is True
              and error_result.get("refreshed") is False
              and any("TimeoutError" in str(err) for err in error_result.get("errors", []))
              and fallback_row is not None
              and abs(float(fallback_row["value"]) - 4.2) < 1e-9
              and fallback_row["fetched_at"] == old_stamp,
              str((error_result, dict(fallback_row) if fallback_row else None)))
    check("Macro auto-refresh: called on app entry + Market Overview; Check Updates removed",
          "auto_refresh_macro_indicators_once()" in app_source[
              app_source.index("def main("):app_source.index("if __name__")
          ]
          and "auto_refresh_macro_indicators_once()" in app_source[
              app_source.index("def render_market_overview("):
              app_source.index("def render_market_overview(") + 500
          ]
          and "เช็กงบใหม่จาก SEC (Check Updates)" not in app_source
          and "check_sec_updates(" not in app_source,
          "auto macro / check update wiring")
    # Smart all-DB Refresh SEC: scan new filing periods and refresh changed only.
    with tempfile.TemporaryDirectory() as tmp:
        scan_db = Path(tmp) / "scan.db"
        ingestor.init_db(scan_db)
        scan_conn = ingestor.get_connection(scan_db)
        try:
            scan_conn.execute(
                "INSERT INTO companies(ticker, cik, company_name, security_type, reporting_currency)"
                " VALUES ('AAA','0000000001','Alpha','US','USD'),"
                " ('BBB','0000000002','Beta','US','USD')"
            )
            scan_conn.execute(
                "INSERT INTO sec_filings(ticker, accession_number, form_type,"
                " filed_date, period_end_date, source_url, parse_status)"
                " VALUES ('AAA','acc-aaa-old','10-Q','2025-10-01','2025-09-30','u','parsed'),"
                " ('BBB','acc-bbb-old','10-Q','2025-10-01','2025-09-30','u','parsed')"
            )
            scan_conn.commit()
        finally:
            scan_conn.close()
        class ScanFiling:
            def __init__(self, accession, form, period_end):
                self.accession_no = accession
                self.form = form
                self.filing_date = "2026-12-01"
                self.period_of_report = period_end
        class ScanCompany:
            def __init__(self, ticker):
                self.ticker = ticker
            def get_filings(self, form=None):
                if self.ticker == "AAA":
                    return [
                        ScanFiling("acc-aaa-old", form, "2025-09-30"),
                        ScanFiling("acc-aaa-new", form, "2025-12-31"),
                    ]
                return [ScanFiling("acc-bbb-old", form, "2025-09-30")]
        orig_scan_company = ingestor.EdgarCompany
        orig_scan_sleep = ingestor.time.sleep
        ingestor.EdgarCompany = lambda ticker: ScanCompany(ticker)
        ingestor.time.sleep = lambda _seconds: None
        try:
            scan_result = ingestor.check_new_filing_periods(
                db_path=scan_db, latest_per_form=5
            )
        finally:
            ingestor.EdgarCompany = orig_scan_company
            ingestor.time.sleep = orig_scan_sleep
        check("Refresh SEC smart scan: all companies, update only tickers with new filing periods",
              scan_result["tickers"] == ["AAA", "BBB"]
              and scan_result["tickers_with_updates"] == ["AAA"]
              and scan_result["tickers_without_updates"] == ["BBB"]
              and all(item["ticker"] == "AAA" for item in scan_result["updates"])
              and any("2025-12-31" in item.get("period_keys", []) or
                      "end:2025-12-31" in item.get("period_keys", [])
                      for item in scan_result["updates"]),
              str(scan_result))
    # Two-phase bulk Refresh SEC: Phase 1 all SEC/Yahoo before Phase 2 Local AI.
    ordered_bulk = ["T1", "T2", "T3", "T4", "T5", "T6"]
    old_bulk_acc = {ticker: f"old-{ticker}" for ticker in ordered_bulk}
    new_bulk_acc = {ticker: f"new-{ticker}" for ticker in ordered_bulk}
    bulk_events = []
    def _bulk_registry(ticker, force_refresh=False):
        bulk_events.append(("sec", ticker, bool(force_refresh)))
        return {"gate": "FORCE_REFRESH", "errors": []}
    def _bulk_yahoo_batch(tickers, include_dividends=True, **kwargs):
        bulk_events.append(("yahoo_batch", tuple(tickers), bool(include_dividends)))
        return {"rows": len(tickers), "dividend_rows": 1, "errors": [],
                "per_ticker": {t: {"rows": 1, "dividend_rows": 1} for t in tickers}}
    def _bulk_ai(tickers, **kwargs):
        bulk_events.append(("ai", tuple(tickers), kwargs.get("batch_size")))
        return {"ok": True, "processed": list(tickers), "skipped": [],
                "errors": [], "batches": [{"batch": 1, "tickers": list(tickers)}]}
    bulk_wake_calls = []
    bulk_wake_session = {"ready": True, "provider": "lmstudio",
                         "model": "qwen/qwen3.5-9b"}
    def _bulk_wake():
        bulk_wake_calls.append("wake")
        bulk_events.append(("wake",))
        return bulk_wake_session
    with (
        mock.patch.object(app, "pipeline_registry_sec", side_effect=_bulk_registry),
        mock.patch.object(app, "pipeline_market_daily",
                          side_effect=AssertionError("per-ticker market must not run")),
        mock.patch.object(app, "refresh_yahoo_portfolio_batch", side_effect=_bulk_yahoo_batch),
        mock.patch.object(app, "stamp_portfolio_yahoo_refresh_timestamp", return_value=True),
        mock.patch.object(app, "latest_annual_accessions",
                          side_effect=[old_bulk_acc, new_bulk_acc]),
        mock.patch.object(app.product_summary, "load_cached_summary",
                          return_value=None),
        mock.patch.object(app.product_summary, "ensure_local_llm_awake",
                          side_effect=_bulk_wake),
        mock.patch.object(app.product_summary, "detect_local_llm",
                          return_value=None),
        mock.patch.object(app.product_summary, "summarize_tickers_batch",
                          side_effect=_bulk_ai),
    ):
        bulk_result = app.bulk_refresh_sec_two_phase(tickers=ordered_bulk)
    first_ai_index = next(
        (idx for idx, event in enumerate(bulk_events) if event[0] == "ai"), None
    )
    first_wake_index = next(
        (idx for idx, event in enumerate(bulk_events) if event[0] == "wake"), None
    )
    pre_ai_events = bulk_events[:first_ai_index] if first_ai_index is not None else []
    ai_call_kwargs = []
    check("Refresh SEC 3-stage: Stage 1 Yahoo Batch -> Stage 2 SEC checks -> Stage 3 AI",
          first_ai_index is not None
          and first_wake_index is not None
          and len([e for e in pre_ai_events if e[0] == "yahoo_batch"]) == 1
          and pre_ai_events[0][0] == "yahoo_batch"
          and pre_ai_events[0][1] == tuple(ordered_bulk)
          and pre_ai_events[0][2] is True
          and sum(1 for e in pre_ai_events if e[0] == "sec") == 6
          and not any(e[0] == "market" for e in pre_ai_events)
          and all(e[2] is True for e in pre_ai_events if e[0] == "sec")
          and max(i for i, e in enumerate(bulk_events) if e[0] in ("yahoo_batch", "sec"))
              < first_wake_index < first_ai_index
          and bulk_wake_calls == ["wake"]
          and bulk_result.get("phase2", {}).get("wake_attempted") is True
          and bulk_events[first_ai_index][1] == tuple(ordered_bulk)
          and bulk_events[first_ai_index][2] == 5
          and bulk_result.get("queue") == ordered_bulk
          and bulk_result.get("phase1", {}).get("completed_before_phase2") is True
          and bulk_result.get("phase2", {}).get("status") == "complete"
          and bulk_result.get("tickers") == 6
          and bulk_result.get("updated") == ordered_bulk,
          str((bulk_events, bulk_result)))
    offline_events = []
    def _offline_registry(ticker, force_refresh=False):
        offline_events.append(("sec", ticker))
        return {"gate": "FORCE_REFRESH", "errors": []}
    def _offline_yahoo_batch(tickers, include_dividends=True, **kwargs):
        offline_events.append(("yahoo_batch", tuple(tickers), bool(include_dividends)))
        return {"rows": len(tickers), "dividend_rows": 1, "errors": [],
                "per_ticker": {t: {"rows": 1, "dividend_rows": 1} for t in tickers}}
    def _offline_ai_should_not_run(*args, **kwargs):
        offline_events.append(("ai", tuple(args), kwargs))
        raise AssertionError("summarize_tickers_batch must not run when offline")
    offline_wake_calls = []
    def _offline_prepare_headless(*args, **kwargs):
        offline_wake_calls.append((args, kwargs))
        offline_events.append(("wake",))
        return {"ready": False}
    with (
        mock.patch.object(app, "pipeline_registry_sec", side_effect=_offline_registry),
        mock.patch.object(app, "pipeline_market_daily",
                          side_effect=AssertionError("per-ticker market must not run")),
        mock.patch.object(app, "refresh_yahoo_portfolio_batch", side_effect=_offline_yahoo_batch),
        mock.patch.object(app, "stamp_portfolio_yahoo_refresh_timestamp", return_value=True),
        mock.patch.object(app, "latest_annual_accessions",
                          side_effect=[{"O1": "a", "O2": "b"},
                                       {"O1": "a2", "O2": "b2"}]),
        mock.patch.object(app.product_summary, "load_cached_summary",
                          return_value=None),
        mock.patch.object(app.product_summary, "_prepare_headless_session",
                          side_effect=_offline_prepare_headless),
        mock.patch.object(app.product_summary, "detect_local_llm",
                          return_value=None),
        mock.patch.object(app.product_summary, "summarize_tickers_batch",
                          side_effect=_offline_ai_should_not_run),
    ):
        offline_bulk = app.bulk_refresh_sec_two_phase(tickers=["O1", "O2"])
    check("Refresh SEC Phase 2 offline: Stage 1-2 finish before wake; Phase 1 kept",
          [e for e in offline_events if e[0] == "sec"] == [("sec", "O1"), ("sec", "O2")]
          and [e for e in offline_events if e[0] == "yahoo_batch"]
              == [("yahoo_batch", ("O1", "O2"), True)]
          and len(offline_wake_calls) == 1
          and any(e[0] == "wake" for e in offline_events)
          and max(i for i, e in enumerate(offline_events) if e[0] in ("sec", "yahoo_batch"))
              < next(i for i, e in enumerate(offline_events) if e[0] == "wake")
          and not any(e[0] == "ai" for e in offline_events)
          and offline_bulk.get("phase2", {}).get("wake_attempted") is True
          and offline_bulk.get("phase2", {}).get("status") == "offline"
          and offline_bulk.get("phase2", {}).get("offline") is True
          and offline_bulk.get("phase2", {}).get("message")
          and offline_bulk.get("queue") == ["O1", "O2"]
          and offline_bulk.get("updated") == ["O1", "O2"]
          and len(offline_bulk.get("results") or []) == 2,
          str((offline_events, offline_wake_calls, offline_bulk)))
    # Deduplicated AI queue: newer 10-K/20-F OR missing/stale accession cache.
    queue_cache = {
        "UP_OK": {"accession_number": "c"},
        "NEWER_CACHED": {"accession_number": "new"},
    }
    with mock.patch.object(
        app.product_summary, "load_cached_summary",
        side_effect=lambda ticker, accession, **kw: queue_cache.get(ticker),
    ):
        queue_tickers, queue_reasons = app.build_phase2_ai_queue(
            ["NEW", "MISS", "UP_OK", "NEWER_CACHED", "NEW"],
            old_accessions={"NEW": "a", "MISS": "b", "UP_OK": "c",
                            "NEWER_CACHED": "old"},
            new_accessions={"NEW": "a2", "MISS": "b", "UP_OK": "c",
                            "NEWER_CACHED": "new"},
        )
    check("Refresh SEC AI queue: strict missing cache for latest annual accession, deduplicated",
          queue_tickers == ["NEW", "MISS"]
          and "newer_10k_20f_and_missing_cache" in queue_reasons.get("NEW", "")
          and "missing_cache" in queue_reasons.get("MISS", "")
          and "UP_OK" not in queue_tickers
          and "NEWER_CACHED" not in queue_tickers
          and "NEWER_CACHED" not in queue_reasons
          and queue_reasons.get("NEW") == "newer_10k_20f_and_missing_cache",
          str((queue_tickers, queue_reasons)))
    _refresh_src_phase = app_source[
        app_source.index("def render_refresh_sec_button("):
        app_source.index("def render_market_overview(")
    ]
    _bulk_src_phase = app_source[
        app_source.index("def bulk_refresh_sec_two_phase("):
        app_source.index("def smart_refresh_all_new_filings(")
    ]
    check("Refresh SEC UI: distinct Phase 1 / Phase 2 progress + offline notice + queue",
          "Phase 1" in _refresh_src_phase and "Phase 2" in _refresh_src_phase
          and "phase2_progress_callback" in _refresh_src_phase
          and "st.info(" in _refresh_src_phase
          and "phase2_result.get(\"message\")" in _refresh_src_phase
          and "smart_refresh_all_new_filings(" in _refresh_src_phase
          and "refresh_all_tickers(" in _bulk_src_phase
          and "process_ai=False" in _bulk_src_phase
          and "detect_local_llm" in _bulk_src_phase
          and "ensure_local_llm_awake" in _bulk_src_phase
          and "_prepare_headless_session" in _bulk_src_phase
          and "wake_attempted" in _bulk_src_phase
          and _bulk_src_phase.index("ensure_local_llm_awake")
              < _bulk_src_phase.index("local_llm_offline")
          and "summarize_tickers_batch(" in _bulk_src_phase
          and "build_phase2_ai_queue(" in _bulk_src_phase,
          _refresh_src_phase[:500])
    check("Single-stock refresh button label defined in selected-stock view",
          "อัปเดตข้อมูลหุ้นนี้ (Refresh SEC)" in app_source
          and app_source.index("if not selected:") < app_source.index(
              "อัปเดตข้อมูลหุ้นนี้ (Refresh SEC)"
          )
          and "ingest_ticker(ticker, force_refresh=True)" in app_source[
              app_source.index("อัปเดตข้อมูลหุ้นนี้ (Refresh SEC)"):
          ],
          "single-stock refresh wiring")

    ranking_rows_many = [
        {
            "rank": idx, "ticker": f"TK{idx:02d}",
            "business_type": "Technology · Semiconductors",
            "composite_score": 80.0 - idx,
            "coverage_pct": 90.0, "coverage_complete": True,
            "category_scores": {
                "profitability": 70.0, "business": 70.0,
                "balance_sheet": 70.0, "latest_quarter": 70.0,
            },
            "valuation_factor_score": 50.0,
            "price": 100.0, "latest_quarter_period": "2026-09-30",
            "metrics": {}, "capital_model": "asset_heavy", "na_reason": None,
        }
        for idx in range(1, 16)
    ]
    ranking_html = app.build_stock_ranking_html(ranking_rows_many, "composite")
    check("Stock Ranking HTML: clickable ?ticker= links target=_self, no checkboxes, all 15 rows",
          'href="?ticker=TK01"' in ranking_html
          and 'href="?ticker=TK15"' in ranking_html
          and 'target="_self"' in ranking_html
          and "ranking-ticker-link" in ranking_html
          and "stock-ranking-table" in ranking_html
          and "stock-ranking-wrap" in ranking_html
          and "position: sticky" in ranking_html
          and 'type="checkbox"' not in ranking_html
          and "<input" not in ranking_html
          and ranking_html.count('href="?ticker=') == 15
          and "<th>Rank</th><th>Ticker</th><th>ประเภทธุรกิจ</th>" in ranking_html
          and "Composite Score" in ranking_html and "Coverage" in ranking_html
          and ">Model<" not in ranking_html and "Capital Model" not in ranking_html,
          ranking_html[:800])
    rank_events = []
    rank_md_bodies = []
    rank_dataframes = []
    rank_buttons = []
    def _rank_md(body, **kwargs):
        rank_md_bodies.append(body)
        rank_events.append(("markdown", body))
    with (
        mock.patch.object(app, "cached_ranking_scorecard", return_value=ranking_rows_many),
        mock.patch.object(app.st, "title",
                          side_effect=lambda text, **k: rank_events.append(("title", text))),
        mock.patch.object(app.st, "selectbox", return_value="composite"),
        mock.patch.object(app.st, "markdown", side_effect=_rank_md),
        mock.patch.object(app.st, "button",
                          side_effect=lambda label, **k: rank_buttons.append(label)),
        mock.patch.object(app.st, "dataframe",
                          side_effect=lambda *a, **k: rank_dataframes.append(a)),
        mock.patch.object(app.st, "caption"),
    ):
        app.render_stock_ranking()
    rank_md_text = " ".join(rank_md_bodies)
    check("Stock Ranking dedicated page: title + sort + HTML links, zero dataframe/checkboxes/Refresh button",
          rank_events
          and rank_events[0] == ("title", "Stock Ranking")
          and any(kind == "markdown" and "?ticker=TK15" in body
                  and 'target="_self"' in body for kind, body in rank_events)
          and len(rank_dataframes) == 0
          and not rank_buttons
          and "selection_mode" not in rank_md_text
          and ranking_html.count('href="?ticker=') == 15,
          str([(kind, str(payload)[:90]) for kind, payload in rank_events]))
    class _FakeQueryParams:
        def __init__(self, value):
            self.value = value
            self.cleared = False
        def get(self, key):
            return self.value if key == "ticker" else None
        def clear(self):
            self.cleared = True
            self.value = None
    qp_fake = _FakeQueryParams("avgo")
    qp_state = {}
    with (
        mock.patch.object(app.st, "query_params", qp_fake),
        mock.patch.object(app.st, "session_state", qp_state),
        mock.patch.object(app, "load_companies",
                          return_value=[{"ticker": "AVGO"}, {"ticker": "TSM"}]),
    ):
        qp_activated = app.consume_ticker_query_param()
    qp_unknown = _FakeQueryParams("NOPE")
    qp_unknown_state = {}
    with (
        mock.patch.object(app.st, "query_params", qp_unknown),
        mock.patch.object(app.st, "session_state", qp_unknown_state),
        mock.patch.object(app, "load_companies",
                          return_value=[{"ticker": "AVGO"}]),
    ):
        qp_unknown_result = app.consume_ticker_query_param()
    check("Query param ?ticker=<SYMBOL>: activates stored ticker, syncs selector, clears params",
          qp_activated == "AVGO"
          and qp_fake.cleared
          and qp_state.get("ticker_select") == "AVGO"
          and qp_state.get("ui_ticker") == "AVGO"
          and qp_state.get("pending_ticker") == "AVGO"
          and qp_unknown_result is None
          and qp_unknown.cleared
          and "ui_ticker" not in qp_unknown_state,
          str((qp_activated, qp_state, qp_fake.cleared, qp_unknown_result)))
    main_qp_state = {}
    main_qp = _FakeQueryParams("AVGO")
    main_called = []
    fake_sidebar = mock.MagicMock()
    fake_sidebar.radio.side_effect = lambda label, options, **k: (
        main_qp_state.get("navigation_page", options[0])
    )
    with (
        mock.patch.object(app.st, "set_page_config"),
        mock.patch.object(app, "init_db"),
        mock.patch.object(app, "auto_refresh_macro_indicators_once"),
        mock.patch.object(app, "auto_refresh_yahoo_portfolio_once"),
        mock.patch.object(app.st, "query_params", main_qp),
        mock.patch.object(app.st, "session_state", main_qp_state),
        mock.patch.object(app, "load_companies",
                          return_value=[{"ticker": "AVGO"}, {"ticker": "TSM"}]),
        mock.patch.object(app.st, "sidebar", fake_sidebar),
        mock.patch.object(app, "render_stock_analysis",
                          side_effect=lambda: main_called.append("stock")),
        mock.patch.object(app, "render_market_overview"),
        mock.patch.object(app, "render_stock_ranking"),
    ):
        app.main()
    check("Query param via main: opens Stock Analysis/Overview, syncs selector, clears params",
          main_qp.cleared
          and main_qp_state.get("ticker_select") == "AVGO"
          and main_qp_state.get("ui_ticker") == "AVGO"
          and main_qp_state.get("navigation_page") == "Stock Analysis"
          and main_called == ["stock"],
          str((main_qp_state, main_qp.cleared, main_called)))
    check("Stock Ranking own top-level menu + Refresh SEC under Stock Analysis empty state",
          "Stock Ranking — Top 10" not in app_source
          and "แสดง 10 อันดับแรก" not in app_source
          and "render_stock_ranking_section" not in app_source
          and 'st.title("Stock Ranking")' in app_source
          and '"Stock Ranking"' in app_source[
              app_source.index("def main("):app_source.index("if __name__")
          ]
          and "consume_ticker_query_param(options)" in app_source
          and app_source.index("consume_ticker_query_param(options)")
              < app_source.index('"Ticker ใน DB"')
          and "consume_ticker_query_param()" in app_source[
              app_source.index("def main("):app_source.index("if __name__")
          ],
          "ranking menu/query/refresh placement")

    market_strip_items = []
    for idx, (m_name, m_symbol, _m_code) in enumerate(app.MARKET_TICKER_SPECS):
        if m_symbol == "AAA" or m_name == "AAA Corporate Yield":
            market_strip_items.append({
                "name": m_name, "symbol": m_symbol,
                "latest": 6.00, "previous_close": 5.95,
                "change": 0.05, "change_pct": 0.05 / 5.95 * 100.0,
                "series": [5.90, 5.95, 5.97, 6.00],
                "source": "sqlite_macro", "is_percent": True,
            })
            continue
        base = 5000.0 + idx * 10
        m_series = [base, base + 12.5, base - 4.0, base + 43.75]
        m_prev = base
        m_latest = m_series[-1]
        market_strip_items.append({
            "name": m_name, "symbol": m_symbol,
            "latest": m_latest, "previous_close": m_prev,
            "change": m_latest - m_prev,
            "change_pct": (m_latest - m_prev) / m_prev * 100.0,
            "series": m_series, "source": "yfinance",
        })
    market_strip_html = app.build_market_ticker_strip_html(market_strip_items)
    import re as _re
    market_deltas = _re.findall(
        r'market-ticker-delta (up|down)">([^<]+)<', market_strip_html
    )
    check("Market ticker strip: 4 stacked groups (8/7/7/7=29) cards + SVG sparklines",
          len(app.MARKET_TICKER_GROUPS) == 4
          and [group["title"] for group in app.MARKET_TICKER_GROUPS] == [
              "US Markets", "Europe Markets (EU)",
              "Asia Markets (ASIA)", "Commodities"]
          and [len(group["specs"]) for group in app.MARKET_TICKER_GROUPS] == [8, 7, 7, 7]
          and len(app.MARKET_TICKER_SPECS) == 29
          and market_strip_html.count('class="market-ticker-card"') == 29
          and market_strip_html.count("<svg") == 29
          and market_strip_html.count("<clipPath") == 58
          and market_strip_html.count("linearGradient id=") >= 58
          and 'stroke-dasharray="2 3"' in market_strip_html
          and market_strip_html.count("<circle") == 29
          and any(form in market_strip_html for form in (
              'stroke="#00c805"', 'stroke="var(--fin-ticker-up)"'))
          and any(form in market_strip_html for form in (
              'stroke="#ff3b30"', 'stroke="var(--fin-ticker-down)"'))
          and "repeat(auto-fit, minmax(185px, 1fr))" in market_strip_html
          and market_strip_html.count("class=\"market-group-section\"") == 4
          and market_strip_html.index("US Markets")
              < market_strip_html.index("Europe Markets (EU)")
              < market_strip_html.index("Asia Markets (ASIA)")
              < market_strip_html.index("Commodities")
          and "AAA Corporate Yield" in market_strip_html
          and "6.00%" in market_strip_html
          and "selectbox" not in market_strip_html
          and all(tok in market_strip_html for tok in (
              "--fin-ticker-name", "--fin-ticker-up", "--fin-ticker-down",
              "--fin-ticker-card", "--fin-bg", "--fin-ticker-text")),
          str((len(app.MARKET_TICKER_SPECS),
               market_strip_html.count('class="market-ticker-card"'),
               market_strip_html.count("<svg"),
               market_strip_html.count("<clipPath"))))
    check("Market ticker strip: signed green/red deltas + AAA %/delta + 4-decimal 10Y/FX",
          len(market_deltas) == 29
          and all(kind == "up" for kind, _text in market_deltas)
          and any(text == "+43.75 +0.88%" for _kind, text in market_deltas)
          and any(text == "+0.05% (+0.84%)" for _kind, text in market_deltas)
          and "5,043.75" in market_strip_html
          and "5,043.7500" not in market_strip_html
          and app._market_ticker_decimals("EURUSD=X", "EUR/USD") == 4
          and app._market_ticker_decimals("GBPUSD=X", "GBP/USD") == 4
          and app._market_ticker_decimals("JPY=X", "USD/JPY") == 4
          and app._market_ticker_decimals("^FTSE", "FTSE 100") == 2
          and app._market_ticker_decimals("CL=F", "Crude Oil WTI") == 2,
          str(market_deltas[:29]))
    ten_year_item = {
        "name": "10-Yr Bond", "symbol": "^TNX",
        "latest": 4.3300, "previous_close": 4.2000,
        "change": 0.1300, "change_pct": 0.1300 / 4.2000 * 100.0,
        "series": [4.20, 4.25, 4.22, 4.33],
    }
    ten_year_html = app.build_market_ticker_strip_html([ten_year_item])
    down_item = {
        "name": "Dow Futures", "symbol": "YM=F",
        "latest": 97.0, "previous_close": 100.0,
        "change": -3.0, "change_pct": -3.0,
        "series": [100.0, 99.0, 98.0, 97.0],
    }
    down_html = app.build_market_ticker_strip_html([down_item])
    check("Market ticker strip: 10-Yr Bond 4 decimals and down delta red signed",
          "4.3300" in ten_year_html
          and "+0.1300 +3.10%" in ten_year_html
          and 'market-ticker-delta down">-3.00 -3.00%' in down_html
          and any(form in down_html for form in (
              'fill="#ff3b30"', 'fill="var(--fin-ticker-down)"')),
          str((ten_year_html[:400], down_html[:400])))
    fx_item = {
        "name": "EUR/USD", "symbol": "EURUSD=X",
        "latest": 1.0850, "previous_close": 1.0800,
        "change": 0.0050, "change_pct": 0.0050 / 1.0800 * 100.0,
        "series": [1.0800, 1.0825, 1.0835, 1.0850],
    }
    fx_html = app.build_market_ticker_strip_html([fx_item])
    check("Market ticker strip: FX pairs 4 decimals (EUR/USD GBP/USD USD/JPY) + 2-decimal indices",
          "1.0850" in fx_html
          and "+0.0050 +0.46%" in fx_html
          and "1.085000" not in fx_html
          and app._market_ticker_decimals("EURUSD=X", "EUR/USD") == 4
          and app._market_ticker_decimals("GBPUSD=X", "GBP/USD") == 4
          and app._market_ticker_decimals("JPY=X", "USD/JPY") == 4
          and app._market_ticker_decimals("^FCHI", "CAC 40") == 2,
          fx_html[:400])
    app._load_market_ticker_strip_cached.clear()
    macro_fallback_values = {
        "GSPC": {"value": 5000.0}, "IXIC": {"value": 18000.0},
        "DGS10": {"value": 4.25}, "VIX": {"value": 15.0},
        "GOLD": {"value": 2000.0}, "BTC": {"value": 90000.0},
        "AAA": {"value": 6.0},
    }
    def _fake_macro_history(code):
        base_value = float(macro_fallback_values.get(code, {"value": 100.0})["value"])
        return pd.DataFrame({
            "observation_date": ["2026-12-14", "2026-12-15"],
            "value": [base_value - 1.0, base_value],
        })
    with (
        mock.patch.object(app, "_fetch_market_ticker_from_yfinance", return_value=None),
        mock.patch.object(app, "load_latest_macro", return_value=macro_fallback_values),
        mock.patch.object(app, "load_macro_history", side_effect=_fake_macro_history),
    ):
        fallback_items = app.load_market_ticker_strip(allow_network=True)
    fallback_html = app.build_market_ticker_strip_html(fallback_items)
    fallback_by_name = {item["name"]: item for item in fallback_items}
    check("Market ticker strip: graceful SQLite macro_rates fallback when yfinance empty/fails",
          len(fallback_items) == 29
          and fallback_by_name["S&P Futures"]["source"] == "sqlite_macro"
          and abs(float(fallback_by_name["S&P Futures"]["latest"]) - 5000.0) < 1e-9
          and abs(float(fallback_by_name["10-Yr Bond"]["latest"]) - 4.25) < 1e-9
          and fallback_by_name["AAA Corporate Yield"]["source"] == "sqlite_macro"
          and abs(float(fallback_by_name["AAA Corporate Yield"]["latest"]) - 6.0) < 1e-9
          and fallback_by_name["Gold"]["source"] == "sqlite_macro"
          and abs(float(fallback_by_name["Gold"]["latest"]) - 2000.0) < 1e-9
          and "6.00%" in fallback_html
          and fallback_by_name["Dow Futures"]["latest"] is None
          and fallback_by_name["FTSE 100"]["latest"] is None
          and fallback_by_name["Dow Futures"]["source"] == "unavailable"
          and fallback_html.count('class="market-ticker-card"') == 29
          and fallback_html.count("<svg") == 29
          and fallback_html.count("class=\"market-group-section\"") == 4
          and 'market-ticker-delta flat">--<' in fallback_html,
          str((len(fallback_items), {k: v.get("source") for k, v in fallback_by_name.items()})))
    _market_strip_src = app_source[
        app_source.index("def render_market_overview("):
        app_source.index("RANKING_SORT_FIELDS = {")
    ]
    check("Market Overview source: unified strip -> sentiment gauges -> heatmap; 1h caches",
          "render_market_ticker_strip()" in _market_strip_src
          and "render_aaa_corporate_yield_card" not in _market_strip_src
          and "render_aaa_corporate_yield_card" not in app_source
          and "build_aaa_yield_card_html" not in app_source
          and "aaa-yield-card" not in app_source
          and "render_sentiment_gauges(latest)" in _market_strip_src
          and "render_market_heatmap()" in _market_strip_src
          and "render_macro_cards(" not in _market_strip_src
          and "render_macro_history(" not in _market_strip_src
          and _market_strip_src.index("render_market_ticker_strip()")
              < _market_strip_src.index("render_sentiment_gauges(latest)")
              < _market_strip_src.index("render_market_heatmap()")
          and "repeat(auto-fit, minmax(185px, 1fr))" in app_source
          and "@st.cache_data(ttl=3600" in app_source
          and "MARKET_TICKER_CACHE_TTL_SECONDS = 3600" in app_source
          and callable(getattr(app.load_market_ticker_strip, "clear", None))
          and callable(getattr(app.load_market_heatmap_data, "clear", None)),
          _market_strip_src[:600])

    aaa_hist = pd.DataFrame({"observation_date": ["2026-12-14", "2026-12-15"],
                             "value": [5.95, 6.00]})
    with mock.patch.object(app, "load_macro_history", return_value=aaa_hist):
        aaa_item = app._build_aaa_market_ticker_item({"AAA": {"value": 6.00}})
    aaa_strip_html = app.build_market_ticker_strip_html([aaa_item])
    with mock.patch.object(app, "load_macro_history", return_value=pd.DataFrame()):
        aaa_missing_item = app._build_aaa_market_ticker_item({})
    check("AAA Corporate Yield: 9th unified ticker item from macro_rates with % + SVG sparkline",
          aaa_item.get("name") == "AAA Corporate Yield"
          and aaa_item.get("is_percent") is True
          and abs(float(aaa_item.get("latest")) - 6.00) < 1e-9
          and abs(float(aaa_item.get("change")) - 0.05) < 1e-9
          and len(aaa_item.get("series") or []) == 2
          and "AAA Corporate Yield" in aaa_strip_html
          and "6.00%" in aaa_strip_html
          and "+0.05% (+0.84%)" in aaa_strip_html
          and "<svg" in aaa_strip_html
          and "market-ticker-card" in aaa_strip_html
          and "aaa-yield-card" not in aaa_strip_html
          and aaa_missing_item.get("latest") is None
          and "--" in app.build_market_ticker_strip_html([aaa_missing_item]),
          str(aaa_item))
    heat_rows = [
        {"ticker": "AVGO", "sector": "Technology", "industry": "Semiconductors",
         "market_cap": 1.5e12, "price": 350.5,
         "returns": {"1D": 6.98, "5D": 2.5, "1M": -3.0, "YTD": 10.0}},
        {"ticker": "TSM", "sector": "Technology", "industry": "Semiconductors",
         "market_cap": 8.0e11, "price": 180.0,
         "returns": {"1D": 1.25, "5D": 0.5, "1M": 2.0, "YTD": 5.0}},
        {"ticker": "PM", "sector": "Consumer Defensive", "industry": "Tobacco",
         "market_cap": 2.0e11, "price": 120.0,
         "returns": {"1D": -19.52, "5D": -4.0, "1M": 1.0, "YTD": -2.0}},
    ]
    heat_fig = app.build_market_heatmap_figure(heat_rows, "1D")
    heat_fig_5d = app.build_market_heatmap_figure(heat_rows, "5D")
    heat_trace = heat_fig.data[0] if heat_fig is not None else None
    heat_5d_trace = heat_fig_5d.data[0] if heat_fig_5d is not None else None
    heat_labels = list(getattr(heat_trace, "labels", ()))
    heat_parents = list(getattr(heat_trace, "parents", ()))
    heat_texts = list(getattr(heat_trace, "text", ()))
    heat_custom = list(getattr(heat_trace, "customdata", ()))
    check("Heatmap treemap: Sector -> Industry -> Ticker hierarchy, market-cap area, signed labels",
          heat_trace is not None and getattr(heat_trace, "type", None) == "treemap"
          and "Technology" in heat_labels and "Semiconductors" in heat_labels
          and "AVGO" in heat_labels and "PM" in heat_labels
          and heat_parents[heat_labels.index("Semiconductors")] == "SECTOR::Technology"
          and heat_parents[heat_labels.index("AVGO")] == "INDUSTRY::Technology::Semiconductors"
          and abs(float(list(heat_trace.values)[heat_labels.index("AVGO")]) - 1.5e12) < 1
          and abs(float(list(heat_trace.values)[heat_labels.index("Technology")]) - 2.3e12) < 1
          and any("<b>AVGO</b><br>+6.98%" == text for text in heat_texts)
          and any("<b>PM</b><br>-19.52%" == text for text in heat_texts)
          and any(custom[0] == "AVGO" and custom[1] == "Technology"
                  and custom[2] == "Semiconductors" and "+6.98%" in custom[4]
                  for custom in heat_custom if isinstance(custom, (list, tuple))),
          str((heat_labels, heat_texts)))
    heat_cs = list(heat_trace.marker.colorscale)
    check("Heatmap treemap: Finviz diverging colorscale clamped -5..+5 + dark layout + timeframe switch",
          any(abs(position - 0.0) < 1e-9 and color.lower() == "#c92a2a"
              for position, color in heat_cs)
          and any(abs(position - 0.5) < 1e-9 and color.lower() == "#262930"
                  for position, color in heat_cs)
          and any(abs(position - 1.0) < 1e-9 and color.lower() == "#00b805"
                  for position, color in heat_cs)
          and float(heat_trace.marker.cmin) == -5.0
          and float(heat_trace.marker.cmax) == 5.0
          and heat_fig.layout.paper_bgcolor == "#0e1117"
          and heat_fig.layout.plot_bgcolor == "#0e1117"
          and "Sector:" in str(heat_trace.hovertemplate)
          and "Industry:" in str(heat_trace.hovertemplate)
          and "Price:" in str(heat_trace.hovertemplate)
          and "% Change:" in str(heat_trace.hovertemplate)
          and "Market Cap:" in str(heat_trace.hovertemplate)
          and heat_5d_trace is not None
          and any("<b>AVGO</b><br>+2.50%" == text for text in list(heat_5d_trace.text))
          and any("<b>PM</b><br>-4.00%" == text for text in list(heat_5d_trace.text))
          and app.build_market_heatmap_figure([], "1D") is None,
          str((heat_cs, getattr(heat_trace, "hovertemplate", ""))))
    app._load_market_heatmap_data_cached.clear()
    with mock.patch.object(app.yf, "Ticker", side_effect=RuntimeError("network down")):
        failed_heat_items = app.load_market_heatmap_data(
            tickers=["AVGO", "PM", "ZZZNOPE"], allow_network=True
        )
    failed_fig = app.build_market_heatmap_figure(failed_heat_items, "1D")
    _fail_trace = failed_fig.data[0] if failed_fig is not None else None
    _fail_labels = list(getattr(_fail_trace, "labels", ()))
    _fail_texts = list(getattr(_fail_trace, "text", ()))
    _fail_custom = list(getattr(_fail_trace, "customdata", ()))
    _avgo_fb = next((it for it in failed_heat_items if it.get("ticker") == "AVGO"), {})
    _pm_fb = next((it for it in failed_heat_items if it.get("ticker") == "PM"), {})
    _none_fb = next((it for it in failed_heat_items if it.get("ticker") == "ZZZNOPE"), {})
    _avgo_custom = next((c for c in _fail_custom
                         if isinstance(c, (list, tuple)) and c and c[0] == "AVGO"), [])
    _none_custom = next((c for c in _fail_custom
                         if isinstance(c, (list, tuple)) and c and c[0] == "ZZZNOPE"), [])
    check("Heatmap data: failed yfinance → read-only SQLite snapshot fallback + missing fields --/N/A (no crash)",
          len(failed_heat_items) == 3
          and _avgo_fb.get("source") == "sqlite_snapshot"
          and _avgo_fb.get("sector") != "Other" and _avgo_fb.get("industry") != "General"
          and _avgo_fb.get("price") is not None
          and _avgo_fb.get("market_cap") is not None
          and float(_avgo_fb["market_cap"]) > 1
          and _avgo_fb.get("returns", {}).get("1D") is not None
          and _avgo_fb.get("returns", {}).get("5D") is None
          and _avgo_fb.get("returns", {}).get("1M") is None
          and _avgo_fb.get("returns", {}).get("YTD") is None
          and "fetched" in str(_avgo_fb.get("as_of"))
          and _pm_fb.get("source") == "sqlite_snapshot"
          and _none_fb.get("source") == "unavailable"
          and _none_fb.get("market_cap") is None and _none_fb.get("price") is None
          and all(v is None for v in _none_fb.get("returns", {}).values())
          and failed_fig is not None and failed_fig.data[0].type == "treemap"
          and "AVGO" in _fail_labels and "ZZZNOPE" in _fail_labels
          and "sqlite_snapshot" in str(_avgo_custom)
          and any("<b>ZZZNOPE</b><br>N/A" == text for text in _fail_texts)
          and _none_custom[3] == "--" and _none_custom[4] == "N/A"
          and _none_custom[5] == "--"
          and "Source:" in str(failed_fig.data[0].hovertemplate)
          and "As Of:" in str(failed_fig.data[0].hovertemplate),
          str((_avgo_fb, _none_fb, _avgo_custom, _none_custom)))
    app._load_market_heatmap_data_cached.clear()
    class _HeatTickerMock:
        def __init__(self, ticker):
            self.ticker = ticker
            self.info = {"sector": "Technology", "industry": "Semiconductors",
                         "marketCap": 1.5e12, "currentPrice": 350.5}
        def history(self, **kwargs):
            dates = pd.to_datetime([
                "2025-12-31", "2026-01-02", "2026-12-01", "2026-12-14", "2026-12-15"
            ])
            return pd.DataFrame({"Close": [300.0, 310.0, 330.0, 340.0, 350.0]}, index=dates)
    with mock.patch.object(app.yf, "Ticker", side_effect=lambda ticker: _HeatTickerMock(ticker)):
        live_heat_items = app.load_market_heatmap_data(
            tickers=["AVGO"], allow_network=True
        )
    live_item = live_heat_items[0] if live_heat_items else {}
    check("Heatmap data: yfinance display-only fields + 1D/5D/1M/YTD period returns + sector fallbacks",
          live_item.get("ticker") == "AVGO"
          and live_item.get("sector") == "Technology"
          and live_item.get("industry") == "Semiconductors"
          and abs(float(live_item.get("market_cap")) - 1.5e12) < 1
          and abs(float(live_item.get("price")) - 350.5) < 1e-9
          and set(live_item.get("returns", {})) == {"1D", "5D", "1M", "YTD"}
          and abs(float(live_item["returns"]["1D"]) - ((350.0 - 340.0) / 340.0 * 100.0)) < 1e-6
          and abs(float(live_item["returns"]["YTD"]) - ((350.0 - 300.0) / 300.0 * 100.0)) < 1e-6
          and "5000000000000" not in str(live_item),
          str(live_item))
    heat_plotly_figs = []
    heat_info_calls = []
    with (
        mock.patch.object(app, "load_market_heatmap_data", return_value=heat_rows),
        mock.patch.object(app.st, "subheader",
                          side_effect=lambda text, **k: heat_info_calls.append(("subheader", text))),
        mock.patch.object(app.st, "radio", return_value="5D",
                          side_effect=lambda label, **k: (
                              heat_info_calls.append(("radio", label, k.get("options"), k.get("horizontal")))
                              or "5D"
                          )),
        mock.patch.object(app.st, "plotly_chart",
                          side_effect=lambda fig, **k: heat_plotly_figs.append(fig)),
        mock.patch.object(app.st, "info",
                          side_effect=lambda text, **k: heat_info_calls.append(("info", text))),
    ):
        app.render_market_heatmap()
    check("Heatmap render: heading + horizontal timeframe selector 1D/5D/1M/YTD, default 1D, 5D plot",
          any(event[0] == "subheader" and event[1] == "Portfolio & Watchlist Heatmap"
              for event in heat_info_calls)
          and any(event[0] == "radio" and event[1] == "Timeframe"
                  and tuple(event[2]) == ("1D", "5D", "1M", "YTD")
                  and event[3] is True for event in heat_info_calls)
          and len(heat_plotly_figs) == 1
          and any("<b>AVGO</b><br>+2.50%" == text for text in list(heat_plotly_figs[0].data[0].text)),
          str([(event[0], str(event[1:])[:80]) for event in heat_info_calls]))
    empty_figs = []
    empty_info = []
    with (
        mock.patch.object(app, "load_market_heatmap_data", return_value=[]),
        mock.patch.object(app.st, "subheader"),
        mock.patch.object(app.st, "radio", return_value="1D"),
        mock.patch.object(app.st, "plotly_chart",
                          side_effect=lambda fig, **k: empty_figs.append(fig)),
        mock.patch.object(app.st, "info",
                          side_effect=lambda text, **k: empty_info.append(text)),
    ):
        app.render_market_heatmap()
    check("Heatmap render: empty DB gracefully shows info without crashing",
          len(empty_figs) == 0 and len(empty_info) == 1,
          str((len(empty_figs), empty_info)))
    order_events = []
    order_latest = {"AAA": {"value": 5.25}, "FEAR_GREED": {"value": 55.0}, "VIX": {"value": 18.0}}
    with (
        mock.patch.object(app, "auto_refresh_macro_indicators_once",
                          side_effect=lambda *a, **k: order_events.append("auto")),
        mock.patch.object(app, "auto_refresh_yahoo_portfolio_once"),
        mock.patch.object(app, "render_market_ticker_strip",
                          side_effect=lambda *a, **k: order_events.append("strip")),
        mock.patch.object(app, "load_latest_macro", return_value=order_latest),
        mock.patch.object(app, "render_sentiment_gauges",
                          side_effect=lambda latest=None: order_events.append(("sentiment", latest))),
        mock.patch.object(app, "render_market_heatmap",
                          side_effect=lambda: order_events.append("heatmap")),
        mock.patch.object(app.st, "title"),
        mock.patch.object(app.st, "caption"),
    ):
        app.render_market_overview()
    check("Market Overview order: auto -> unified ticker strip -> sentiment gauges -> heatmap",
          len(order_events) == 4
          and order_events[0] == "auto"
          and order_events[1] == "strip"
          and order_events[2] == ("sentiment", order_latest)
          and order_events[3] == "heatmap",
          str(order_events))

    base_pdf_order = list(app.PDF_SELECTABLE_SECTIONS)
    moved_pdf_order = app.move_pdf_section_order(
        base_pdf_order, "valuation", -1,
        selected=["overview", "valuation"],
    )
    visible_after_move = [
        key for key in moved_pdf_order if key in {"overview", "valuation"}
    ]
    normalized_pdf_order = app.normalize_pdf_section_order(
        ["valuation", "unknown", "overview"], available=base_pdf_order
    )
    check("PDF ordering helpers: normalize + move selected section up/down in exact sequence",
          list(app.PDF_SELECTABLE_SECTIONS) == [
              "overview", "financials", "revenue_margins", "valuation",
              "news", "ai_local", "ai_deepseek"]
          and visible_after_move == ["valuation", "overview"]
          and normalized_pdf_order[:2] == ["valuation", "overview"]
          and "unknown" not in normalized_pdf_order
          and set(normalized_pdf_order) == set(base_pdf_order),
          str((moved_pdf_order, visible_after_move, normalized_pdf_order)))

    flow_state = {}
    flow_events = []
    fake_load_companies_obj = mock.MagicMock()
    fake_load_companies_obj.clear.side_effect = lambda: flow_events.append("load_companies_clear")
    fake_cache_data = mock.MagicMock()
    fake_cache_data.clear.side_effect = lambda: flow_events.append("cache_data_clear")
    fake_ai_cache = mock.MagicMock()
    fake_ai_cache.clear.side_effect = lambda: flow_events.append("ai_cache_clear")
    def _fake_flow_ingest(target, force_refresh=False):
        flow_events.append(("ingest", target, force_refresh))
        return (
            {"gate": "NEW", "filings": 2, "canonical_rows": 12,
             "metrics": 4, "errors": []},
            {"rows": 1, "dividend_rows": 1, "errors": []},
        )
    def _fake_flow_autosync(target, state=None):
        flow_events.append(("yahoo_display", target, state is flow_state))
        return {"price": 123.45}
    with (
        mock.patch.object(app, "ingest_ticker", side_effect=_fake_flow_ingest),
        mock.patch.object(app, "load_companies", fake_load_companies_obj),
        mock.patch.object(app.st, "cache_data", fake_cache_data),
        mock.patch.object(app, "cached_ai_preview_context", fake_ai_cache),
        mock.patch.object(app, "auto_sync_yahoo_market_data",
                          side_effect=_fake_flow_autosync),
    ):
        flow_stats, flow_market, flow_snapshot = app.perform_add_or_load_ticker(
            " newt ", state=flow_state
        )
    flow_ingest_index = next(
        idx for idx, event in enumerate(flow_events)
        if isinstance(event, tuple) and event[0] == "ingest"
    )
    flow_clear_index = flow_events.index("cache_data_clear")
    flow_yahoo_index = next(
        idx for idx, event in enumerate(flow_events)
        if isinstance(event, tuple) and event[0] == "yahoo_display"
    )
    check("Add/Load ticker: ingest -> cache invalidate -> Yahoo display -> state activate",
          flow_events[flow_ingest_index] == ("ingest", "NEWT", False)
          and flow_clear_index > flow_ingest_index
          and "load_companies_clear" in flow_events
          and flow_yahoo_index > flow_clear_index
          and flow_snapshot == {"price": 123.45}
          and flow_stats.get("gate") == "NEW"
          and flow_market.get("rows") == 1
          and "_pending_ticker_select" in flow_state
          and flow_state.get("_pending_ticker_select") == "NEWT"
          and flow_state.get("_pending_stock_tab") == "Overview"
          and "ticker_select" not in flow_state
          and "ui_ticker" not in flow_state
          and flow_events.count("cache_data_clear") >= 2
          and flow_events.count("load_companies_clear") >= 2,
          str((flow_events, flow_state)))
    activate_state = {}
    activated = app.activate_loaded_ticker("newt", state=activate_state)
    check("Add/Load ticker: activate uses pending handoff without assigning ticker_select",
          activated == "NEWT"
          and activate_state.get("_pending_ticker_select") == "NEWT"
          and activate_state.get("_pending_stock_tab") == "Overview"
          and "ticker_select" not in activate_state
          and "ui_ticker" not in activate_state
          and "pending_ticker" not in activate_state
          and "stock_analysis_active_tab" not in activate_state
          and "stock_view_force_overview" not in activate_state,
          str(activate_state))
    _render_stock_src = app_source[
        app_source.index("def render_stock_analysis"):
    ]
    _pending_sel_index = _render_stock_src.index(
        'st.session_state.pop("_pending_ticker_select", None)'
    )
    _ticker_select_index = _render_stock_src.index('"Ticker ใน DB"')
    _pending_tab_index = _render_stock_src.index(
        'st.session_state.pop("_pending_stock_tab", None)'
    )
    _tabs_index = _render_stock_src.index("st.tabs(")
    check("Add/Load handler: perform helper + rerun + pending handoff before selectbox/tabs",
          "perform_add_or_load_ticker(target)" in _render_stock_src
          and "st.rerun()" in _render_stock_src[
              _render_stock_src.index("perform_add_or_load_ticker(target)"):
          ]
          and _pending_sel_index < _ticker_select_index < _tabs_index
          and _pending_tab_index < _tabs_index
          and 'st.session_state["ticker_select"] = pending_ticker' in _render_stock_src
          and 'st.session_state[STOCK_ACTIVE_TAB_KEY] = str(pending_stock_tab)' in _render_stock_src
          and "STOCK_ANALYSIS_TAB_LABELS" in _render_stock_src
          and 'default="Overview"' in _render_stock_src
          and "key=STOCK_ACTIVE_TAB_KEY" in _render_stock_src
          and 'on_change="rerun"' in _render_stock_src,
          _render_stock_src[:900])
    _activate_src = app_source[
        app_source.index("def activate_loaded_ticker("):
        app_source.index("def perform_add_or_load_ticker(")
    ]
    check("activate_loaded_ticker source stages pending keys only (no ticker_select mutation)",
          '_pending_ticker_select"] = normalized' in _activate_src
          and '_pending_stock_tab"] = "Overview"' in _activate_src
          and 'target_state["ticker_select"]' not in _activate_src
          and 'target_state["ui_ticker"]' not in _activate_src,
          _activate_src)
    app.load_companies.clear()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_db = Path(tmp) / "new_ticker_cache.db"
            ingestor.init_db(tmp_db)
            with mock.patch.object(
                app, "get_connection",
                side_effect=lambda *a, **k: ingestor.get_connection(tmp_db),
            ):
                before_tickers = [row["ticker"] for row in app.load_companies()]
                conn = ingestor.get_connection(tmp_db)
                try:
                    conn.execute(
                        "INSERT INTO companies(ticker, cik, company_name, security_type,"
                        " reporting_currency, is_active) VALUES"
                        " ('FRST','0000000001','First Test','US','USD',1)"
                    )
                    conn.commit()
                finally:
                    conn.close()
                stale_tickers = [row["ticker"] for row in app.load_companies()]
                app.load_companies.clear()
                fresh_tickers = [row["ticker"] for row in app.load_companies()]
        check("Ticker list cache: stale load_companies stays empty until clear(), then exposes new ticker",
              before_tickers == [] and stale_tickers == []
              and fresh_tickers == ["FRST"],
              str((before_tickers, stale_tickers, fresh_tickers)))
    finally:
        app.load_companies.clear()

    # Product summary: batch micro-processing (5), stateless prompts, save-per-ticker,
    # keep_alive=10m, inter-batch sleep 1.5s + gc, final unload keep_alive=0.
    batch6_conn = sqlite3.connect(":memory:")
    batch6_conn.row_factory = sqlite3.Row
    batch6_conn.executescript("""
        CREATE TABLE companies (ticker TEXT, security_type TEXT);
        CREATE TABLE sec_filings (
            ticker TEXT, form_type TEXT, accession_number TEXT,
            filed_date TEXT, period_end_date TEXT
        );
        CREATE TABLE revenue_segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT, fiscal_year INTEGER,
            period_end TEXT, period_type TEXT, dimension_type TEXT,
            segment_name TEXT, revenue REAL, source_tag TEXT
        );
    """)
    six_tickers = [f"T{i}" for i in range(1, 7)]
    for i, ticker in enumerate(six_tickers, start=1):
        batch6_conn.execute(
            "INSERT INTO companies VALUES (?, 'US')", (ticker,)
        )
        batch6_conn.execute(
            "INSERT INTO sec_filings VALUES (?, '10-K', ?, ?, ?)",
            (ticker, f"ACC-{ticker}", "2026-01-15", "2025-12-31"),
        )
        batch6_conn.execute(
            "INSERT INTO revenue_segments"
            " (ticker, fiscal_year, period_end, period_type, dimension_type,"
            "  segment_name, revenue, source_tag)"
            " VALUES (?, 2025, '2025-12-31', 'FY', 'PRODUCT_SERVICE', ?, 1000, 't')",
            (ticker, f"Cat{ticker}"),
        )
    batch6_conn.commit()
    with tempfile.TemporaryDirectory() as tmp:
        batch6_cache = Path(tmp) / "batch6_cache.json"
        batch6_progress, batch6_posts, batch6_sleeps, batch6_gc, batch6_fetch = [], [], [], [], []
        batch6_events = []
        batch6_session = {
            "provider": "ollama",
            "base_url": "http://localhost:11434",
            "ollama_base_url": "http://localhost:11434",
            "model": "qwen/qwen3.5-9b",
            "max_tokens": 2500,
            "ready": True,
            "lms_attempted": False,
            "lms_available": False,
            "lms_started_by_app": False,
            "ollama_started": False,
            "ollama_process": None,
            "started_by_app": False,
            "started_commands": [],
        }
        def _batch6_fetch(ticker, form_type=None, conn=None, **kwargs):
            batch6_fetch.append(ticker)
            batch6_events.append(("fetch", ticker))
            return {
                "ticker": ticker,
                "form_type": "10-K",
                "accession_number": f"ACC-{ticker}",
                "filing_date": "2026-01-15",
                "narrative_text": (
                    f"Item 1. Business.\nCOMPANY_TOKEN_{ticker} designs widgets "
                    f"and services for {ticker}.\n"
                    f"Item 1A. Risk Factors.\nRISK_SECRET_{ticker} must be excluded."
                ),
                "text": "",
            }
        def _batch6_post(url, **kwargs):
            payload = kwargs.get("json") or {}
            if str(url).endswith("/api/generate"):
                batch6_events.append(("unload", payload.get("keep_alive")))
                return FakeHttpResponse({"done": True})
            batch6_posts.append((url, payload))
            content = payload.get("messages", [{}])[1].get("content", "")
            matched = next(
                (ticker for ticker in six_tickers if f"COMPANY_TOKEN_{ticker}" in content),
                None,
            )
            batch6_events.append(("chat", matched))
            if matched is None:
                return FakeHttpResponse({"message": {"content": "invalid"}})
            return FakeHttpResponse({"message": {"content": json.dumps(
                {f"Cat{matched}": [f"สินค้าของ {matched}", "บริการทดสอบ"]},
                ensure_ascii=False,
            )}})
        with (
            mock.patch.object(product_summary, "_prepare_headless_session",
                              return_value=batch6_session),
            mock.patch.object(product_summary.requests, "post",
                              side_effect=_batch6_post),
            mock.patch.object(product_summary.time, "sleep",
                              side_effect=lambda seconds: (
                                  batch6_sleeps.append(seconds)
                                  or batch6_events.append(("sleep", seconds)))),
            mock.patch.object(product_summary.gc, "collect",
                              side_effect=lambda: (
                                  batch6_gc.append(1)
                                  or batch6_events.append(("gc",)))),
            mock.patch.object(filing_text, "fetch_latest_annual_filing",
                              side_effect=_batch6_fetch),
        ):
            batch6_result = product_summary.summarize_tickers_batch(
                six_tickers, conn=batch6_conn, cache_path=batch6_cache,
                progress_callback=lambda label: batch6_progress.append(label),
            )
        batch6_cached = [
            product_summary.load_cached_summary(
                ticker, f"ACC-{ticker}", path=batch6_cache
            ) for ticker in six_tickers
        ]
        # Resumability: all six cached -> second call skips without model start.
        with mock.patch.object(
            product_summary, "_prepare_headless_session",
            side_effect=AssertionError("must resume/skip cached without loading model"),
        ):
            batch6_resume = product_summary.summarize_tickers_batch(
                six_tickers, conn=batch6_conn, cache_path=batch6_cache
            )
    batch6_conn.close()
    batch6_chat_payloads = [payload for _url, payload in batch6_posts]
    batch6_prompts = [
        payload.get("messages", [{}])[1].get("content", "")
        for payload in batch6_chat_payloads
    ]
    first_unload_index = next(
        (i for i, e in enumerate(batch6_events) if e[0] == "unload"), None
    )
    last_chat_index = max(
        (i for i, e in enumerate(batch6_events) if e[0] == "chat"), default=-1
    )
    sleep_between = [
        i for i, e in enumerate(batch6_events)
        if e[0] == "sleep" and 5 <= sum(
            1 for prev in batch6_events[:i] if prev[0] == "chat"
        ) < 6
    ]
    chat5_index = max(
        (i for i, e in enumerate(batch6_events)
         if e[0] == "chat" and batch6_events[:i + 1].count(("chat", e[1])) >= 5),
        default=-1,
    )
    chat_order_indices = [i for i, e in enumerate(batch6_events) if e[0] == "chat"]
    after_batch1_gc = any(
        e[0] == "gc" and chat_order_indices[4] < i < chat_order_indices[5]
        for i, e in enumerate(batch6_events)
    ) if len(chat_order_indices) >= 6 else False
    check("Bulk Local AI: micro-batches of 5, progress labels, save-per-ticker + resume",
          batch6_result.get("ok")
          and batch6_result.get("processed") == six_tickers
          and len(batch6_result.get("batches") or []) == 2
          and batch6_result["batches"][0]["tickers"] == six_tickers[:5]
          and batch6_result["batches"][1]["tickers"] == six_tickers[5:]
          and batch6_progress[0] == "[Batch 1/2 · Ticker 1/5: T1]"
          and batch6_progress[5] == "[Batch 2/2 · Ticker 1/1: T6]"
          and all(record is not None for record in batch6_cached)
          and batch6_resume.get("ok")
          and batch6_resume.get("processed") == []
          and batch6_resume.get("skipped") == six_tickers,
          str((batch6_result.get("batches"), batch6_progress, batch6_resume)))
    check("Bulk Local AI: keep_alive=10m within batch, 1.5s sleep+gc between, unload=0 finally",
          len(batch6_chat_payloads) == 6
          and all(payload.get("keep_alive") == "10m" for payload in batch6_chat_payloads)
          and all(payload.get("options", {}).get("num_ctx") == 12288
                  for payload in batch6_chat_payloads)
          and all(payload.get("options", {}).get("num_predict") == 2500
                  for payload in batch6_chat_payloads)
          and batch6_sleeps == [1.5]
          and sleep_between
          and after_batch1_gc
          and len(batch6_gc) >= 2
          and first_unload_index is not None
          and first_unload_index > last_chat_index
          and batch6_events[first_unload_index] == ("unload", 0),
          str((batch6_chat_payloads[:1], batch6_sleeps, batch6_events,
               first_unload_index, last_chat_index)))
    stateless_ok = True
    for ticker, payload in zip(six_tickers, batch6_chat_payloads):
        messages = payload.get("messages") or []
        content = messages[1].get("content", "") if len(messages) >= 2 else ""
        if (len(messages) != 2
                or f"COMPANY_TOKEN_{ticker}" not in content
                or f"RISK_SECRET_{ticker}" in content
                or any(f"COMPANY_TOKEN_{other}" in content
                       for other in six_tickers if other != ticker)
                or len(content) > 30_000):
            stateless_ok = False
    check("Bulk Local AI: single-turn stateless per ticker + prefiltered Item 1 (<=24k chars)",
          stateless_ok
          and len(batch6_prompts) == 6
          and len(set(batch6_prompts)) == 6
          and batch6_prompts[0] != batch6_prompts[1],
          str([len(p) for p in batch6_prompts]))
    long_item1_text = (
        "Item 1. Business.\n" + ("Business product segment details. " * 900)
        + "\nItem 1A. Risk Factors.\n" + ("Risk secret text. " * 200)
        + "\nNote 4. Segment Information.\n" + ("Segment revenue detail. " * 200)
    )
    filtered_24k = product_summary.prefilter_annual_narrative(
        long_item1_text, "10-K"
    )
    filtered_20f = product_summary.prefilter_annual_narrative(
        "Item 4. Information on the Company.\n" + ("Company product line. " * 1500)
        + "\nItem 4A. Risk Factors.\nRISK20F_SECRET",
        "20-F",
    )
    check("Prefilter: Item 1 (10-K) / Item 4 (20-F) relevant sections capped ~24k chars",
          product_summary.BULK_AI_NARRATIVE_MAX_CHARS == 24_000
          and product_summary.BULK_AI_MAX_TOKENS == 2500
          and product_summary.BULK_AI_CONTEXT_TOKENS == 12288
          and 0 < len(filtered_24k) <= 24_000
          and "Business product segment details." in filtered_24k
          and "Risk secret text." not in filtered_24k
          and "Segment revenue detail." in filtered_24k
          and 0 < len(filtered_20f) <= 24_000
          and "Company product line." in filtered_20f
          and "RISK20F_SECRET" not in filtered_20f,
          str((len(filtered_24k), len(filtered_20f))))
    _ai_tab_src = app_source[
        app_source.index("def render_ai_analysis_tab("):
        app_source.index("def render_export_pdf_tab(")
    ]
    check("AI Analysis tab code remains untouched by bulk Refresh SEC refactor",
          'st.subheader("AI Analysis")' in _ai_tab_src
          and "unload_local_models(base_url)" in _ai_tab_src
          and "bulk_refresh_sec_two_phase" not in _ai_tab_src
          and "prefilter_annual_narrative" not in _ai_tab_src
          and "summarize_tickers_batch" not in _ai_tab_src
          and "BULK_AI_BATCH_SIZE" not in _ai_tab_src,
          _ai_tab_src[:400])
    _single_flow_src = app_source[
        app_source.index("def perform_add_or_load_ticker("):
        app_source.index("def refresh_all_tickers(")
    ]
    _margin_src = app_source[
        app_source.index("def render_product_descriptions("):
        app_source.index("def render_product_showcase(")
    ]
    check("Single-ticker Add/Load + Margin manual Local AI button remain intact",
          "auto_sync_yahoo_market_data(normalized, state=target_state)" in _single_flow_src
          and "activate_loaded_ticker(normalized, state=target_state)" in _single_flow_src
          and '"_pending_ticker_select"' in app_source
          and "สรุป/อัปเดตคำอธิบาย (Local AI)" in _margin_src
          and "_run_product_description_progress(ticker)" in _margin_src
          and "_cleanup_headless_session(session)" in (
              ROOT / "src" / "product_summary.py"
          ).read_text(encoding="utf-8"),
          str((_single_flow_src[:300], _margin_src[:200])))

    # 10-K extraction/parsing edge cases: table headings, cross-refs, amendments,
    # SEC retry, financial/BDC category fallback, truncated JSON salvage.
    pfe_like_html = """
    <html><body>
      <p>See the Item 1. Business—Patents and Other Intellectual Property Rights section for details.</p>
      <div><table><tr><td>ITEM 1. BUSINESS</td></tr></table></div>
      <div><p>Pfizer-like company discovers and manufactures medicines and vaccines.</p>
      <p>Our product portfolio includes Eliquis and Prevnar.</p></div>
      <div><table><tr><td>ITEM 1A. RISK FACTORS</td></tr></table></div>
      <div><p>RISK_SHOULD_BE_EXCLUDED</p></div>
    </body></html>
    """
    pfe_like_clean = filing_text.extract_clean_narrative(pfe_like_html, "10-K")
    check("10-K extraction: layout-table heading preserved; cross-reference not mistaken for Item 1",
          len(pfe_like_clean) > 80
          and "Pfizer-like company discovers" in pfe_like_clean
          and "Eliquis and Prevnar" in pfe_like_clean
          and "RISK_SHOULD_BE_EXCLUDED" not in pfe_like_clean,
          repr(pfe_like_clean[:500]))
    class AmendmentFiling:
        def __init__(self, acc, filed, form, html):
            self.accession_no = acc
            self.filing_date = filed
            self.form = form
            self.period_of_report = date(2025, 12, 31)
            self.html_value = html
        def html(self):
            return self.html_value
    class AmendmentCompany:
        def __init__(self, ticker):
            self.ticker = ticker
            self.calls = 0
        def get_filings(self, form=None):
            self.calls = getattr(self, "calls", 0) + 1
            if self.ticker == "ARCCLIKE":
                if self.calls == 1:
                    raise TimeoutError("SEC rate limit timeout")
                return [
                    AmendmentFiling("000AMEND", date(2026, 3, 23), "10-K/A",
                                    "<html><body><p>Cover page only amendment</p></body></html>"),
                    AmendmentFiling("000ORIG", date(2026, 2, 4), "10-K", pfe_like_html),
                ]
            return [AmendmentFiling("000X", date(2026, 2, 4), "10-K", pfe_like_html)]
    with mock.patch.object(filing_text.time, "sleep", return_value=None):
        amended_fetch = filing_text.fetch_latest_annual_filing(
            "ARCCLIKE", company_factory=AmendmentCompany
        )
    check("SEC fetch: retry throttled call + prefer original 10-K over newer 10-K/A",
          amended_fetch.get("accession_number") == "000ORIG"
          and amended_fetch.get("form_type") == "10-K"
          and "Pfizer-like company" in (amended_fetch.get("narrative_text") or ""),
          str((amended_fetch.get("accession_number"),
               amended_fetch.get("form_type"),
               (amended_fetch.get("narrative_text") or "")[:120])))
    with mock.patch.object(
        product_summary, "get_revenue_segment_categories",
        return_value={"PRODUCT_SERVICE": [], "SEGMENT": []},
    ):
        jpm_fallback = product_summary.resolve_summary_categories(
            "JPM",
            filing_data={"narrative_text": (
                "For management reporting purposes, the Firm has three reportable "
                "business segments – Consumer & Community Banking (“CCB”), "
                "Commercial & Investment Bank (“CIB”) and Asset & Wealth "
                "Management (“AWM”) – with the remaining activities in Corporate."
            )},
        )
        arcc_fallback = product_summary.resolve_summary_categories(
            "ARCC",
            filing_data={"narrative_text": (
                "Ares Capital Corporation was initially funded on June 23, 2004 "
                "and completed our initial public offering (“IPO”) on October 8, 2004. "
                "We are a specialty finance company and a business development company "
                "(“BDC”) investing in middle-market loans."
            )},
        )
    check("Category fallback: financial segments from Item 1 + BDC generic product category",
          jpm_fallback.get("SEGMENT") == [
              "Consumer & Community Banking", "Commercial & Investment Bank",
              "Asset & Wealth Management", "Corporate",
          ]
          and jpm_fallback.get("PRODUCT_SERVICE") == []
          and arcc_fallback.get("PRODUCT_SERVICE") == ["Investment Products and Services"]
          and arcc_fallback.get("SEGMENT") == []
          and not any("IPO" in str(v) for v in arcc_fallback.values()),
          str((jpm_fallback, arcc_fallback)))
    truncated_json = (
        '{"Eliquis": ["ยา anticoagulant", "ป้องกันลิ่มเลือด"], '
        '"Prevnar": ["วัคซีน pneumococcal", "สำหรับทุกช่วงวัย"], '
        '"Ibrance": ["ยารักษามะเร็งเต้านม", "ใช้ร่วมกับ endocrine'
    )
    salvage_cats = {
        "PRODUCT_SERVICE": ["Eliquis", "Prevnar", "Ibrance"],
        "SEGMENT": [],
    }
    salvaged = product_summary.parse_summary_json(truncated_json, salvage_cats)
    check("Local AI parsing: truncated strict JSON salvages completed category entries",
          set((salvaged.get("PRODUCT_SERVICE") or {}).keys())
          == {"Eliquis", "Prevnar"}
          and salvaged["PRODUCT_SERVICE"]["Eliquis"][0] == "ยา anticoagulant"
          and "Ibrance" not in salvaged["PRODUCT_SERVICE"],
          str(salvaged))

    # === Upgrade tests: SEC accession dedup, chunking, error log, queue/VRAM, ALREADY + bank UI ===
    with tempfile.TemporaryDirectory() as upg_tmp:
        upg_dir = Path(upg_tmp)
        upg_env = {"PRODUCT_SUMMARY_ERROR_LOG_PATH": str(upg_dir / "product_summary_errors.log")}
        upg_db_path = upg_dir / "sec_dedup.db"
        upg_conn = sqlite3.connect(upg_db_path)
        upg_conn.execute(
            "CREATE TABLE companies (ticker TEXT, security_type TEXT,"
            " sec_sync_status TEXT, last_sec_sync_at TEXT)"
        )
        upg_conn.execute(
            "CREATE TABLE sec_filings (ticker TEXT, accession_number TEXT,"
            " form_type TEXT, filed_date TEXT)"
        )
        upg_stamp = "2026-01-01T00:00:00+00:00"
        upg_conn.execute(
            "INSERT INTO companies VALUES (?,?,?,?)",
            ("ACME", "US", "complete", upg_stamp),
        )
        upg_conn.execute(
            "INSERT INTO sec_filings VALUES (?,?,?,?)",
            ("ACME", "ACC-K1", "10-K", "2026-01-01"),
        )
        upg_conn.execute(
            "INSERT INTO sec_filings VALUES (?,?,?,?)",
            ("ACME", "ACC-Q1", "10-Q", "2026-04-01"),
        )
        upg_conn.commit()

        class _UpgradeFiling:
            def __init__(self, acc):
                self.accession_no = acc
                self.xbrl_called = False
            def xbrl(self):
                self.xbrl_called = True
                raise AssertionError("XBRL must not download during accession check")

        class _UpgradeEdgarCompany:
            latest = {"10-K": "ACC-K1", "10-Q": "ACC-Q1"}
            xbrl_calls = []
            def __init__(self, ticker):
                self.ticker = ticker
                self.forms_requested = []
            def get_filings(self, form=None):
                self.forms_requested.append(form)
                acc = type(self).latest.get(form)
                return [_UpgradeFiling(acc)] if acc else []

        with mock.patch.object(ingestor, "_ensure_identity", return_value=None), \
                mock.patch.object(ingestor, "_count", return_value=None), \
                mock.patch.object(ingestor, "EdgarCompany", _UpgradeEdgarCompany):
            upg_same = ingestor.check_sec_accessions_up_to_date("ACME", conn=upg_conn)
            upg_stamp_after_same = upg_conn.execute(
                "SELECT last_sec_sync_at FROM companies WHERE ticker='ACME'"
            ).fetchone()[0]
            _UpgradeEdgarCompany.latest = {"10-K": "ACC-K2", "10-Q": "ACC-Q1"}
            upg_newer = ingestor.check_sec_accessions_up_to_date("ACME", conn=upg_conn)
            upg_stamp_after_newer = upg_conn.execute(
                "SELECT last_sec_sync_at FROM companies WHERE ticker='ACME'"
            ).fetchone()[0]
        check("SEC dedup: identical accessions skip XBRL + preserve SEC timestamps",
              upg_same.get("up_to_date") is True
              and upg_stamp_after_same == upg_stamp
              and upg_stamp_after_newer == upg_stamp
              and (upg_newer.get("missing") or {}).get("10-K") == "ACC-K2"
              and upg_newer.get("up_to_date") is False,
              str((upg_same, upg_newer)))
        upg_conn.close()

        # Newer accession triggers SEC pipeline call with force_refresh=True in Phase 1.
        seen_sec_calls = []
        with mock.patch.object(app, "pipeline_registry_sec",
                               side_effect=lambda ticker, force_refresh=False:
                               seen_sec_calls.append((ticker, force_refresh)) or
                               {"gate": "FORCE_REFRESH", "product_summary": None, "errors": []}), \
                mock.patch.object(app, "pipeline_market_daily",
                                  return_value={"errors": []}), \
                mock.patch.object(app.ingestor, "check_sec_accessions_up_to_date",
                                  return_value={"up_to_date": False,
                                                "reason": "newer_accession_found"}), \
                mock.patch.object(app, "refresh_yahoo_portfolio_batch",
                                  return_value={"rows": 1, "errors": [], "per_ticker": {}}), \
                mock.patch.object(app, "stamp_portfolio_yahoo_refresh_timestamp",
                                  return_value=True):
            _upd_result = app.refresh_all_tickers(
                ["NEWCO"], progress_callback=None, process_ai=False
            )
        check("SEC dedup: newer accession triggers SEC fetch-and-write + SEC: updated",
              seen_sec_calls == [("NEWCO", True)]
              and any("SEC: updated" in str(m) for m in (_upd_result.get("logs") or []))
              and any("Yahoo: refreshed" in str(m) for m in (_upd_result.get("logs") or [])),
              str((seen_sec_calls, _upd_result.get("logs"))))

        # High-category chunking + merged groups under one accession.
        upg_cats = {
            "PRODUCT_SERVICE": [f"Category {i}" for i in range(1, 40)],
            "SEGMENT": ["Segment A", "Segment B", "Segment C"],
        }
        upg_captured_chunks = []

        def _upg_fake_try(ticker, narrative, categories, **kwargs):
            upg_captured_chunks.append(
                {dim: list(names) for dim, names in categories.items() if names}
            )
            summaries = {
                dim: {name: ["ข้อความหนึ่ง", "ข้อความสอง"] for name in names}
                for dim, names in categories.items() if names
            }
            return summaries, {"model": "fake", "error": None,
                               "backlog_rpo_note": "", "backlog_rpo_points": []}

        upg_cache = upg_dir / "chunk_cache.json"
        with mock.patch.dict(os.environ, upg_env), \
                mock.patch.object(product_summary, "_try_summarize_with_model",
                                  side_effect=_upg_fake_try):
            upg_chunk_result = product_summary._summarize_with_llm_info(
                "JNJ", "narrative text", upg_cats,
                accession_number="ACC42", filing_date="2026-01-01",
                form_type="10-K", cache_path=upg_cache,
                llm_info={"model": "qwen/qwen3.5-9b", "provider": "ollama",
                          "ready": True, "context_length": 12288},
                timeout=10,
            )
        upg_chunk_record = product_summary.load_cached_summary(
            "JNJ", "ACC42", path=upg_cache
        )
        upg_chunk_counts = [sum(len(v) for v in chunk.values())
                            for chunk in upg_captured_chunks]
        check("High-category chunking: >20 categories split <=20 per request and merged",
              upg_chunk_result.get("ok")
              and len(upg_captured_chunks) >= 2
              and all(0 < count <= 20 for count in upg_chunk_counts)
              and sum(upg_chunk_counts) == 42
              and upg_chunk_record is not None
              and upg_chunk_record.get("accession_number") == "ACC42"
              and len(upg_chunk_record.get("summaries", {}).get("PRODUCT_SERVICE", {})) == 39
              and len(upg_chunk_record.get("summaries", {}).get("SEGMENT", {})) == 3,
              str((upg_chunk_counts, upg_chunk_result.get("error"))))

        # Runtime failure persists ticker/stage/reason to error log.
        with mock.patch.dict(os.environ, upg_env), \
                mock.patch.object(product_summary, "_try_summarize_with_model",
                                  return_value=(None, {"error": "invalid_summary_json",
                                                       "message": "bad json output"})):
            upg_fail_result = product_summary._summarize_with_llm_info(
                "JNJ", "narrative text", {"PRODUCT_SERVICE": ["Cat1"], "SEGMENT": []},
                accession_number="ACCFAIL", filing_date=None, form_type="10-K",
                cache_path=upg_dir / "fail_cache.json",
                llm_info={"model": "qwen/qwen3.5-9b", "provider": "ollama",
                          "ready": True},
                timeout=10,
            )
        upg_log_path = upg_dir / "product_summary_errors.log"
        upg_log_entries = []
        if upg_log_path.exists():
            upg_log_entries = [
                json.loads(line) for line in
                upg_log_path.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
        check("Product-summary failure logs ticker/stage/reason to errors.log",
              upg_fail_result.get("ok") is False
              and bool(upg_log_entries)
              and any(entry.get("ticker") == "JNJ"
                      and entry.get("stage")
                      and "bad json" in str(entry.get("reason"))
                      for entry in upg_log_entries),
              str(upg_log_entries[:2]))

        # SPCX excluded from Phase 2 queue; pending-empty cleanup still runs.
        with mock.patch.object(product_summary, "load_cached_summary", return_value=None):
            upg_queue, upg_reasons = app.build_phase2_ai_queue(
                ["SPCX", "AAPL"], {"SPCX": "", "AAPL": "OLD"},
                {"SPCX": "", "AAPL": "NEW"},
            )
        upg_cleanup_calls = []
        with mock.patch.dict(os.environ, upg_env), \
                mock.patch.object(filing_text, "get_latest_annual_filing_metadata",
                                  return_value=None), \
                mock.patch.object(product_summary, "_cleanup_headless_session",
                                  side_effect=lambda s: upg_cleanup_calls.append(s)):
            upg_empty_batch = product_summary.summarize_tickers_batch(
                ["SPCX"], conn=sqlite3.connect(":memory:"),
                cache_path=upg_dir / "empty_cache.json",
                llm_info={"ready": True, "provider": "ollama", "model": "m"},
            )
        check("Queue excludes empty-acc SPCX; pending-empty summarize cleans VRAM session",
              upg_queue == ["AAPL"] and "SPCX" not in upg_reasons
              and upg_empty_batch.get("no_metadata") == ["SPCX"]
              and len(upg_cleanup_calls) == 1,
              str((upg_queue, upg_reasons, len(upg_cleanup_calls))))

        # Bulk Phase 2 cleanup on exception via finally.
        upg_bulk_cleanup = []
        with mock.patch.object(app, "stored_tickers_for_refresh", return_value=["TST"]), \
                mock.patch.object(app, "latest_annual_accessions",
                                  side_effect=lambda tickers, db_path=None: {"TST": "A1"}), \
                mock.patch.object(app, "refresh_all_tickers",
                                  return_value={"results": [], "errors": [], "logs": []}), \
                mock.patch.object(product_summary, "load_cached_summary", return_value=None), \
                mock.patch.object(product_summary, "ensure_local_llm_awake",
                                  return_value={"ready": True, "provider": "ollama",
                                                "model": "m"}), \
                mock.patch.object(product_summary, "summarize_tickers_batch",
                                  side_effect=RuntimeError("phase2 boom")), \
                mock.patch.object(product_summary, "_cleanup_headless_session",
                                  side_effect=lambda s: upg_bulk_cleanup.append(s)), \
                mock.patch.object(product_summary, "log_product_summary_error"):
            upg_bulk_result = app.bulk_refresh_sec_two_phase(
                tickers=["TST"], batch_size=5
            )
        check("Bulk Phase 2 try/finally cleans woken Local AI session on error",
              upg_bulk_result["phase2"].get("status") == "error"
              and len(upg_bulk_cleanup) >= 1,
              str((upg_bulk_result["phase2"].get("reason"), len(upg_bulk_cleanup))))

        # ALREADY ticker auto-summarizes only when current cache missing.
        upg_gen_calls = []
        with mock.patch.object(app, "pipeline_registry_sec",
                               return_value={"gate": "ALREADY", "product_summary": None,
                                             "errors": []}), \
                mock.patch.object(app, "pipeline_market_daily",
                                  return_value={"errors": []}), \
                mock.patch.object(filing_text, "get_latest_annual_filing_metadata",
                                  return_value={"accession_number": "ACC-JNJ"}), \
                mock.patch.object(product_summary, "load_cached_summary", return_value=None), \
                mock.patch.object(product_summary, "ingest_summaries_deferred",
                                  return_value=False), \
                mock.patch.object(product_summary, "generate_product_description",
                                  side_effect=lambda ticker, force=False:
                                  upg_gen_calls.append((ticker, force)) or {"ok": True}):
            app.ingest_ticker("JNJ")
        upg_gen_calls_cached = list(upg_gen_calls)
        upg_gen_calls.clear()
        with mock.patch.object(app, "pipeline_registry_sec",
                               return_value={"gate": "ALREADY", "product_summary": None,
                                             "errors": []}), \
                mock.patch.object(app, "pipeline_market_daily",
                                  return_value={"errors": []}), \
                mock.patch.object(filing_text, "get_latest_annual_filing_metadata",
                                  return_value={"accession_number": "ACC-JNJ"}), \
                mock.patch.object(product_summary, "load_cached_summary",
                                  return_value={"summaries": {
                                      "PRODUCT_SERVICE": {"Cat": ["สรุป"]}}}), \
                mock.patch.object(product_summary, "ingest_summaries_deferred",
                                  return_value=False), \
                mock.patch.object(product_summary, "generate_product_description",
                                  side_effect=lambda ticker, force=False:
                                  upg_gen_calls.append((ticker, force)) or {"ok": True}):
            app.ingest_ticker("JNJ")
        check("ALREADY ticker auto-summarizes missing cache; skips when cache valid",
              upg_gen_calls_cached == [("JNJ", False)] and upg_gen_calls == [],
              str((upg_gen_calls_cached, upg_gen_calls)))

        upg_bank_src = app_source[
            app_source.index("def render_bank_revenue_margin"):
            app_source.index("_NARRATIVE_CURRENCY_MAP")
        ]
        check("Bank/BDC Margin UI renders unconditional full-width product descriptions",
              "render_product_descriptions(ticker)" in upg_bank_src
              and "render_dimension_description_block(" not in upg_bank_src,
              upg_bank_src[:500])

    # ------------------------------------------------- R5.8 Theme Switcher (src/themes.py)
    import src.themes as themes_mod  # noqa: E402

    _theme_key_sets = {name: set(tokens) for name, tokens in themes_mod.THEMES.items()}
    _base_keys = _theme_key_sets[themes_mod.DEFAULT_THEME]
    check("R5.8: THEMES ทุกธีมมี key ตรงกันครบ 100% + ค่าทุก key เป็นสตริงไม่ว่าง",
          len(_theme_key_sets) == 3
          and themes_mod.DEFAULT_THEME == "Global Dark"
          and all(keys == _base_keys for keys in _theme_key_sets.values())
          and all(isinstance(v, str) and v.strip()
                  for tokens in themes_mod.THEMES.values()
                  for v in tokens.values()),
          str({n: len(k) for n, k in _theme_key_sets.items()}))
    check("R5.8: Global Dark = baseline R5.7 (css_vars + plot_theme)",
          "--fin-bg: #0e1117" in app.css_vars("Global Dark")
          and "--fin-panel: #141923" in app.css_vars("Global Dark")
          and "--fin-accent: #38bdf8" in app.css_vars("Global Dark")
          and app.plot_theme("Global Dark")["macro-up"] == "#26A69A"
          and app.plot_theme("Global Dark")["pos"] == "#22c55e"
          and app.plot_theme("Global Dark")["panel"] == "#141923",
          app.css_vars("Global Dark")[:120])
    check("R5.8: Clean Daylight / Warm Terminal มี token ต่างจาก Global Dark",
          "--fin-bg: #f4f6fa" in app.css_vars("Clean Daylight")
          and "--fin-bg: #14100c" in app.css_vars("Warm Terminal")
          and set(app.plot_theme("Clean Daylight")) == _base_keys
          and set(app.plot_theme("Warm Terminal")) == _base_keys
          and app.plot_theme("Clean Daylight")["bg"] != app.plot_theme("Global Dark")["bg"])
    _r58_app_src = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
    check("R5.8: re-export palettes ชื่อเดิมครบ + SEGMENT_BAR_PALETTE anchor คงอยู่",
          len(app.STATEMENT_CHART_COLORS) == 18
          and len(app.FEAR_GREED_ZONES) == 5
          and len(app.VIX_ZONES) == 5
          and len(app.SEGMENT_BAR_PALETTE) == 12
          and "SEGMENT_BAR_PALETTE = (" in _r58_app_src
          and "from src.themes import" in _r58_app_src,
          str((len(app.STATEMENT_CHART_COLORS), len(app.SEGMENT_BAR_PALETTE))))
    check("R5.8: st.plotly_chart ครบ 18/18 จุดส่ง theme=None",
          _r58_app_src.count("st.plotly_chart(") == 18
          and _r58_app_src.count("theme=None") >= 18,
          str((_r58_app_src.count("st.plotly_chart("), _r58_app_src.count("theme=None"))))
    try:
        from streamlit.testing.v1 import AppTest as _ThemeAppTest
        _theme_at = _ThemeAppTest.from_file(str(ROOT / "src" / "app.py"),
                                            default_timeout=120)
        _theme_at.run()
        _theme_at.sidebar.selectbox[0].set_value("Clean Daylight").run()
        _clean_exc = [str(e.value)[:160] for e in _theme_at.exception]
        _clean_md = " ".join(str(m.value) for m in _theme_at.markdown)
        check("R5.8: สลับธีมเป็น Clean Daylight ใน Sidebar → AppTest รันผ่านไม่ error",
              not _clean_exc
              and _theme_at.sidebar.selectbox[0].value == "Clean Daylight"
              and "--fin-bg: #f4f6fa" in _clean_md,
              str(_clean_exc[:2]))
    except ImportError:
        check("R5.8: AppTest สลับธีม Clean Daylight", False, "AppTest import ไม่ได้")

    # ------------------------------------------------- R6.0 Read-Only mode (STOCK_APP_READ_ONLY=1)
    _ro_skip_vars = (
        "STOCK_APP_SKIP_MACRO_REFRESH", "STOCK_APP_SKIP_YAHOO_PORTFOLIO_REFRESH",
        "STOCK_APP_SKIP_YAHOO_SNAPSHOT", "STOCK_APP_SKIP_ADR_SYNC",
        "STOCK_APP_SKIP_MARKET_TICKER_STRIP", "STOCK_APP_SKIP_MARKET_HEATMAP",
        "STOCK_APP_SKIP_NEWS", "STOCK_APP_SKIP_PRICE_HISTORY",
    )
    _ro_saved_env = {
        k: os.environ.get(k) for k in _ro_skip_vars + ("STOCK_APP_READ_ONLY",)
    }
    try:
        for _k in _ro_skip_vars:
            os.environ.pop(_k, None)
        os.environ["STOCK_APP_READ_ONLY"] = "1"
        check("R6.0: STOCK_APP_READ_ONLY=1 → skip ทั้ง 8 ตัวเป็น True อัตโนมัติ (ไม่ mutate env)",
              app.is_read_only() is True
              and all(app.skip_enabled(k) is True for k in _ro_skip_vars)
              and all(os.environ.get(k) is None for k in _ro_skip_vars),
              str({k: os.environ.get(k) for k in _ro_skip_vars}))
        os.environ.pop("STOCK_APP_READ_ONLY", None)
        os.environ["STOCK_APP_SKIP_NEWS"] = "1"
        check("R6.0: ไม่ตั้ง READ_ONLY → skip รายตัวทำงานเหมือนเดิม",
              app.is_read_only() is False
              and app.skip_enabled("STOCK_APP_SKIP_NEWS") is True
              and app.skip_enabled("STOCK_APP_SKIP_MACRO_REFRESH") is False)
        os.environ.pop("STOCK_APP_SKIP_NEWS", None)
        os.environ["STOCK_APP_READ_ONLY"] = "1"

        # Ticker strip: RO must NOT disable live Yahoo (RAM-only cache); only an
        # explicit STOCK_APP_SKIP_MARKET_TICKER_STRIP=1 disables network.
        _strip_calls = []
        _orig_cached_groups = app._load_market_ticker_groups_cached

        def _capture_groups(allow_network=True):
            _strip_calls.append(bool(allow_network))
            return []

        app._load_market_ticker_groups_cached = _capture_groups
        try:
            app.load_market_ticker_groups()
            os.environ["STOCK_APP_SKIP_MARKET_TICKER_STRIP"] = "1"
            app.load_market_ticker_groups()
        finally:
            app._load_market_ticker_groups_cached = _orig_cached_groups
            os.environ.pop("STOCK_APP_SKIP_MARKET_TICKER_STRIP", None)
        check("R6.0: RO ไม่ปิด network ticker strip (allow_network=True) แต่ STOCK_APP_SKIP_MARKET_TICKER_STRIP=1 ปิดได้",
              app.skip_enabled("STOCK_APP_SKIP_MARKET_TICKER_STRIP") is True
              and _strip_calls == [True, False],
              str(_strip_calls))

        # Heatmap: RO must NOT disable live Yahoo (RAM-only cache); only an
        # explicit STOCK_APP_SKIP_MARKET_HEATMAP=1 disables network.
        _heat_calls = []
        _orig_cached_heat = app._load_market_heatmap_data_cached

        def _capture_heat(tickers, allow_network=True):
            _heat_calls.append(bool(allow_network))
            return []

        app._load_market_heatmap_data_cached = _capture_heat
        try:
            app.load_market_heatmap_data(tickers=["AAPL"])
            os.environ["STOCK_APP_SKIP_MARKET_HEATMAP"] = "1"
            app.load_market_heatmap_data(tickers=["AAPL"])
        finally:
            app._load_market_heatmap_data_cached = _orig_cached_heat
            os.environ.pop("STOCK_APP_SKIP_MARKET_HEATMAP", None)
        check("R6.0: RO ไม่ปิด network heatmap (allow_network=True) แต่ STOCK_APP_SKIP_MARKET_HEATMAP=1 ปิดได้",
              app.skip_enabled("STOCK_APP_SKIP_MARKET_HEATMAP") is True
              and _heat_calls == [True, False],
              str(_heat_calls))

        # Handler guards: direct calls must not write DB / .env in read-only mode
        app._save_env_value("STOCK_APP_RO_TEST_KEY", "x")
        _ro_stats, _ro_market = app.ingest_ticker("AAPL", force_refresh=True)
        check("R6.0: RO กัน handler เขียน — ingest_ticker คืน READ_ONLY, snapshot persist False, ไม่เขียน .env",
              str(_ro_stats.get("gate")) == "READ_ONLY"
              and bool(_ro_stats.get("errors"))
              and app._persist_yahoo_snapshot_to_market_daily("AAPL", {"price": 1.0}) is False
              and not (ROOT / ".env").exists(),
              str(_ro_stats)[:140])

        try:
            from streamlit.testing.v1 import AppTest as _RoAppTest
            # Explicit skips keep this AppTest offline/deterministic; live RO
            # ticker-strip / heatmap / price-history network are covered separately
            # (app.load_market_ticker_groups / load_market_heatmap_data /
            # tests/test_stock_analysis_readonly_fetch.py).
            os.environ["STOCK_APP_SKIP_MARKET_TICKER_STRIP"] = "1"
            os.environ["STOCK_APP_SKIP_MARKET_HEATMAP"] = "1"
            os.environ["STOCK_APP_SKIP_PRICE_HISTORY"] = "1"
            _ro_at = _RoAppTest.from_file(str(ROOT / "src" / "app.py"),
                                          default_timeout=150)
            _ro_at.run()
            _ro_exc_overview = [str(e.value)[:160] for e in _ro_at.exception]
            _ro_caption_texts = [
                str(c.value) for c in list(_ro_at.caption) + list(_ro_at.sidebar.caption)
            ]
            check("R6.0: Read-Only → Market Overview 0 exceptions + sidebar caption + ไม่มีสถานะหลักของหุ้น (Core TTM)",
                  not _ro_exc_overview
                  and any("Read-Only mode" in t for t in _ro_caption_texts)
                  and not any("สถานะหลักของหุ้น (Core TTM)" in str(getattr(item, "value", ""))
                              for item in _ro_at.subheader)
                  and len(_ro_at.dataframe) == 0,
                  str(_ro_exc_overview[:2]) + " | df=" + str(len(_ro_at.dataframe)))
            _ro_at.sidebar.radio[0].set_value("Stock Analysis").run()
            _ro_at.selectbox[0].set_value("AAPL").run()
            _ro_exc_stock = [str(e.value)[:160] for e in _ro_at.exception]
            _ro_tab_labels = [str(t.label) for t in _ro_at.tabs]
            _ro_button_text = "\n".join(str(b.label) for b in _ro_at.button)
            check("R6.0: RO Stock Analysis (AAPL) 0 exceptions — ซ่อน Export PDF + Local AI tabs",
                  not _ro_exc_stock
                  and "Overview" in _ro_tab_labels
                  and "📄 Export PDF" not in _ro_tab_labels
                  and "🖥️ Local AI" not in _ro_tab_labels
                  and any("DeepSeek" in lbl for lbl in _ro_tab_labels),
                  str(_ro_exc_stock[:2]) + " | " + str(_ro_tab_labels))
            check("R6.0: RO ซ่อนปุ่มเขียน DB/ไฟล์ (เพิ่ม/โหลด, Refresh SEC, รีเฟรชข่าว, Local AI, บันทึก key, PDF)",
                  all(word not in _ro_button_text for word in (
                      "เพิ่ม / โหลด", "Refresh SEC", "รีเฟรชข่าว",
                      "Local AI", "บันทึก API Key ลง .env", "PDF",
                  )),
                  _ro_button_text[:200])
        except ImportError:
            check("R6.0: AppTest Read-Only", False, "AppTest import ไม่ได้")
    finally:
        for _k, _v in _ro_saved_env.items():
            if _v is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _v

    print("\n=== RESULT ===")
    if failures:
        print(f"FAILED — {len(failures)}/{checks} checks ล้มเหลว")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"PASS — {checks}/{checks} checks | app import/syntax + cached data prep + valuation + ranking")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
