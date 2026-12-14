#!/usr/bin/env python
"""PDF exporter verification (SQLite-only HTML + Pillow PNG charts + mocked Edge)."""
from __future__ import annotations

import base64
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import pdf_exporter  # noqa: E402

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


def _img_uris(html: str) -> list[str]:
    return re.findall(r'<img[^>]+src="(data:image/png;base64,[^"]+)"', html)


def main() -> int:
    print("=== PDF Exporter Verification (v2: 6 core sections + charts) ===")
    cover = pdf_exporter.get_stock_cover_data("AVGO")
    check("cover: ticker / company / sector / capital model / price / zone",
          cover["ticker"] == "AVGO"
          and cover["company_name"]
          and cover["sector_industry"]
          and cover["capital_model_label"]
          and cover["price"] is not None
          and cover["zone_label"])
    ts = cover["timestamps"]
    required_ts = (
        "SEC Filings / Financials updated",
        "Market & Technical Indicators updated",
        "Dividend History updated",
        "PDF Exported timestamp",
    )
    check("cover: all 4 Data Update Timestamp labels present",
          all(label in ts for label in required_ts), str(ts))
    check("cover: SQLite timestamps concrete + exported timestamp",
          all(ts[label] != "N/A" for label in required_ts[:3])
          and bool(re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",
                             ts["PDF Exported timestamp"])))
    expected_sections = (
        "overview", "financials", "revenue_margins", "valuation",
        "news", "ai_local", "ai_deepseek",
    )
    check("exporter: 7 selectable section keys match upgraded contract",
          tuple(pdf_exporter.SELECTABLE_SECTIONS) == expected_sections
          and all(key in pdf_exporter.SECTION_LABELS
                  for key in expected_sections)
          and all(expected_sections[i] in pdf_exporter.SECTION_LABELS[expected_sections[i]]
                  for i in range(4)))

    ai_outputs = {
        "local_ai": {
            "label": "Local AI",
            "model_name": "qwen/qwen4-35b-a3b",
            "markdown": "## สรุป Local AI\n- ประเด็นสำคัญ",
            "followups": [
                {"question": "ถามต่อ?", "answer": "คำตอบ follow-up"},
            ],
        },
        "deepseek_api": {
            "label": "DeepSeek API",
            "model_name": "deepseek-chat",
            "markdown": "DeepSeek **ผลวิเคราะห์**",
        },
    }
    news = [{"date": "2026-12-01", "title": "AVGO headline",
             "source": "Yahoo Finance", "summary_th": "สรุปข่าวไทย"}]

    html_all = pdf_exporter.build_stock_report_html(
        "AVGO", pdf_exporter.SELECTABLE_SECTIONS, ai_outputs, news
    )
    check("Page 1: cover + timestamps + exec summary always included",
          "AVGO" in html_all
          and "Data Update Timestamps" in html_all
          and all(label in html_all for label in required_ts)
          and "Executive Valuation & Quality Summary" in html_all
          and "Stock Analysis Report" in html_all)
    check("all 7 selectable sections rendered with upgraded ids",
          all(f'data-section="{key}"' in html_all for key in expected_sections)
          and all(f'id="section-{key}"' in html_all for key in expected_sections)
          and "Overview Chart" in html_all
          and "งบการเงิน" in html_all
          and "เจาะลึกรายได้และมาร์จิ้น" in html_all
          and "Valuation Engine" in html_all
          and "ข่าว" in html_all)
    imgs = _img_uris(html_all)
    check("charts: embedded crisp PNG data URIs (multiple charts)",
          len(imgs) >= 8,
          f"imgs={len(imgs)}")
    png_ok = False
    if imgs:
        try:
            png_ok = base64.b64decode(imgs[0].split(",", 1)[1])[:8] == b"\x89PNG\r\n\x1a\n"
        except Exception:
            png_ok = False
    check("charts: embedded image decodes as valid PNG", png_ok)
    html_titles = [
        "Revenue & Net Income (USD)", "Margin Trends (%)",
        "Cash Flow: CFO / Capex / Real FCF (USD)",
        "Balance Sheet: Cash / Total Debt / Equity (USD)",
        "Valuation Engine — Fair Value Comparison (USD / Share)",
        "DCF Scenarios — Fair Value (USD / Share)",
        "Benjamin Graham Scenarios", "Overview — Price vs Fair Value Snapshot",
    ]
    check("charts: financial/revenue/valuation/overview chart cards present",
          all(title in html_all for title in html_titles),
          str([t for t in html_titles if t not in html_all]))
    check("overview: metrics + technical snapshot + dividends/payout + chart",
          "Valuation Summary" in html_all
          and "Technical Snapshot" in html_all
          and "Dividends & Payout" in html_all
          and "Net Income Payout (%)" in html_all
          and "FCF Payout (%)" in html_all
          and "RSI 14" in html_all)
    check("financials: multi-year tables + cash flow/FCF + debt/margins + ROIC/ROE",
          "Revenue &amp; Net Income (USD)" in html_all
          and "Real FCF" in html_all
          and "Total Debt" in html_all
          and "ROIC (%)" in html_all
          and "ROE (%)" in html_all
          and "งบรายไตรมาส" in html_all)
    check("revenue_margins: segment tables + KPI + revenue/margin charts",
          "Revenue Mix —" in html_all
          and "Operational / Segment KPIs" in html_all
          and "Margin Trends" in html_all
          and "Revenue Mix Chart" in html_all)
    check("valuation: multiples, PEG, DCF, Graham, relative/DDM, zones, audit",
          "Trailing PEG" in html_all
          and "Forward PEG" in html_all
          and "DCF Scenarios" in html_all
          and "DCF Audit Breakdown" in html_all
          and "Benjamin Graham Growth Scales" in html_all
          and "Fair Value & Price Zones" in html_all
          and "Buy Zone Max" in html_all
          and "Quality Score (%)" in html_all)
    check("news: cached Thai summary + SEC 8-K table",
          "AVGO headline" in html_all
          and "สรุปข่าวไทย" in html_all
          and "SEC 8-K / Recent Filings (SQLite)" in html_all
          and "Accession Number" in html_all)
    check("AI: Local + DeepSeek reports + follow-up Q&A rendered",
          "AI Analysis (Local AI)" in html_all
          and "ประเด็นสำคัญ" in html_all
          and "คำตอบ follow-up" in html_all
          and "AI Analysis (DeepSeek API)" in html_all
          and "ผลวิเคราะห์" in html_all)

    html_select = pdf_exporter.build_stock_report_html(
        "AVGO", ["overview", "news"], {}, news
    )
    check("selective inclusion excludes unselected sections",
          'data-section="overview"' in html_select
          and 'data-section="news"' in html_select
          and 'data-section="financials"' not in html_select
          and 'data-section="revenue_margins"' not in html_select
          and 'data-section="valuation"' not in html_select
          and 'data-section="ai_local"' not in html_select
          and 'data-section="ai_deepseek"' not in html_select
          and "AI Analysis (Local AI)" not in html_select
          and "AI Analysis (DeepSeek API)" not in html_select)
    html_empty = pdf_exporter.build_stock_report_html("AVGO", [], {}, None)
    check("empty selection keeps Page 1 cover only",
          "Data Update Timestamps" in html_empty
          and 'data-section="overview"' not in html_empty)
    html_ai_missing = pdf_exporter.build_stock_report_html(
        "AVGO", ["ai_local", "ai_deepseek"], {}, None
    )
    check("missing AI outputs show graceful placeholders",
          "ไม่มีผลวิเคราะห์จาก Local AI" in html_ai_missing
          and "ไม่มีผลวิเคราะห์จาก DeepSeek API" in html_ai_missing)
    html_no_news = pdf_exporter.build_stock_report_html(
        "AVGO", ["news"], {}, None
    )
    check("news: no cached news falls back to SQLite SEC filings + note",
          "ไม่มี cached news ใน session" in html_no_news
          and "SEC 8-K / Recent Filings (SQLite)" in html_no_news)

    # Graceful chart fallback for a ticker with missing segment data
    html_jpm = pdf_exporter.build_stock_report_html(
        "JPM", ["overview", "financials", "revenue_margins", "valuation"],
        {}, None
    )
    check("charts: graceful structured table fallback when chart has no data",
          "chart-card fallback" in html_jpm
          and "ตารางข้อมูล (ไม่มีข้อมูลกราฟ)" in html_jpm
          and "<table>" in html_jpm)

    css = pdf_exporter.PDF_CSS
    check("css: A4 portrait 12mm page rule",
          "@page { size: A4 portrait; margin: 12mm; }" in css)
    check("css: Thai fonts + mobile/iPad body font 13.5px + 1.55 line-height",
          '"Leelawadee UI", "Tahoma", sans-serif' in css
          and "font-size: 13.5px" in css
          and "line-height: 1.55" in css)
    check("css: web cards radius 10px + break-inside avoid cards/rows/charts",
          "border-radius: 10px" in css
          and "break-inside: avoid" in css
          and "page-break-inside: avoid" in css
          and ".chart-card img" in css
          and "break-inside: avoid" in css.split(".chart-card {")[1].split("}")[0])
    check("css: KPI values 20px + max 2-column KPI grid + 12px compact tables",
          "font-size: 20px" in css
          and "grid-template-columns: repeat(2, minmax(0, 1fr))" in css
          and "repeat(3" not in css
          and "repeat(4" not in css
          and re.search(r"table\s*\{[^}]*font-size:\s*12px", css, re.S) is not None)

    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        pdf_arg = next((arg for arg in command if arg.startswith("--print-to-pdf=")), "")
        pdf_path = Path(pdf_arg.split("=", 1)[1])
        pdf_path.write_bytes(b"%PDF-1.4 mock pdf bytes")
        return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    with patch.object(pdf_exporter, "_find_edge_executable", return_value=r"C:\Edge\msedge.exe"), \
         patch.object(pdf_exporter.subprocess, "run", side_effect=fake_run):
        pdf_data = pdf_exporter.render_pdf_bytes("<html><body>ทดสอบ</body></html>")
    cmd = captured.get("command") or []
    check("render: msedge --headless --disable-gpu --no-pdf-header-footer --print-to-pdf",
          cmd and cmd[0] == r"C:\Edge\msedge.exe"
          and "--headless" in cmd
          and "--disable-gpu" in cmd
          and "--no-pdf-header-footer" in cmd
          and any(arg.startswith("--print-to-pdf=") for arg in cmd))
    check("render: returns PDF bytes", pdf_data == b"%PDF-1.4 mock pdf bytes")
    with patch.object(pdf_exporter, "_find_edge_executable", return_value=None):
        try:
            pdf_exporter.render_pdf_bytes("<html></html>")
            missing_error = ""
        except RuntimeError as exc:
            missing_error = str(exc)
    check("render: clear error when msedge is missing",
          "Microsoft Edge" in missing_error, missing_error)

    print("\n=== RESULT ===")
    if failures:
        print(f"FAILED — {len(failures)}/{checks} checks ล้มเหลว")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"PASS — {checks}/{checks} checks | 7 sections, PNG charts, fallbacks, CSS, Edge render")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
