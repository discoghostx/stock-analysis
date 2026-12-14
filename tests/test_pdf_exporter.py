#!/usr/bin/env python
"""PDF exporter verification (SQLite-only HTML + mocked headless Edge)."""
from __future__ import annotations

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


def main() -> int:
    print("=== PDF Exporter Verification ===")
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
          all(label in ts for label in required_ts),
          str(ts))
    check("cover: SQLite timestamps are concrete (not N/A for AVGO)",
          all(ts[label] != "N/A" for label in required_ts[:3]))
    check("cover: PDF Exported timestamp has date+time",
          bool(re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}",
                         ts["PDF Exported timestamp"])),
          ts["PDF Exported timestamp"])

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
    news = [{"date": "2026-12-01", "title": "AVGO headline", "source": "Yahoo Finance"}]

    html_all = pdf_exporter.build_stock_report_html(
        "AVGO", pdf_exporter.SELECTABLE_SECTIONS, ai_outputs, news
    )
    check("html: Page 1 cover + timestamps + exec summary always included",
          "AVGO" in html_all
          and "Data Update Timestamps" in html_all
          and all(label in html_all for label in required_ts)
          and "Executive Valuation & Quality Summary" in html_all
          and "Stock Analysis Report" in html_all)
    check("html: all 8 selectable section ids rendered when selected",
          all(f'data-section="{key}"' in html_all
              for key in pdf_exporter.SELECTABLE_SECTIONS))
    check("html: AI local + follow-up Q&A and DeepSeek rendered",
          "Local AI Analysis" in html_all
          and "ประเด็นสำคัญ" in html_all
          and "คำตอบ follow-up" in html_all
          and "DeepSeek API Analysis" in html_all
          and "ผลวิเคราะห์" in html_all)
    check("html: cached news rendered",
          "Latest News & Form 8-K" in html_all
          and "AVGO headline" in html_all
          and "Yahoo Finance" in html_all)

    html_select = pdf_exporter.build_stock_report_html(
        "AVGO", ["overview_valuation", "news"], {}, news
    )
    check("html: selective inclusion excludes unselected sections",
          'data-section="overview_valuation"' in html_select
          and 'data-section="news"' in html_select
          and 'data-section="financials_fcf"' not in html_select
          and 'data-section="dividends"' not in html_select
          and 'data-section="technicals"' not in html_select
          and 'data-section="segments_filings"' not in html_select
          and 'data-section="ai_local"' not in html_select
          and 'data-section="ai_deepseek"' not in html_select
          and "Local AI Analysis" not in html_select
          and "DeepSeek API Analysis" not in html_select)
    html_empty_sections = pdf_exporter.build_stock_report_html(
        "AVGO", [], {}, None
    )
    check("html: empty selection still keeps Page 1 cover only",
          "Data Update Timestamps" in html_empty_sections
          and 'data-section="overview_valuation"' not in html_empty_sections)
    html_ai_missing = pdf_exporter.build_stock_report_html(
        "AVGO", ["ai_local", "ai_deepseek"], {}, None
    )
    check("html: missing AI outputs show graceful placeholders",
          "ไม่มีผลวิเคราะห์จาก Local AI" in html_ai_missing
          and "ไม่มีผลวิเคราะห์จาก DeepSeek API" in html_ai_missing)
    html_no_news = pdf_exporter.build_stock_report_html(
        "AVGO", ["news"], {}, None
    )
    check("html: no cached news placeholder",
          "ไม่มีข้อมูลข่าวที่แคชไว้" in html_no_news)

    css = pdf_exporter.PDF_CSS
    check("css: A4 portrait 12mm page rule",
          "@page { size: A4 portrait; margin: 12mm; }" in css)
    check("css: Thai fonts + mobile/iPad body font 13.5px + 1.55 line-height",
          '"Leelawadee UI", "Tahoma", sans-serif' in css
          and "font-size: 13.5px" in css
          and "line-height: 1.55" in css)
    check("css: web cards radius 10px + break-inside avoid",
          "border-radius: 10px" in css
          and "break-inside: avoid" in css
          and "page-break-inside: avoid" in css)
    check("css: KPI values 18px-22px + max 2-column KPI grid + 12px tables",
          "font-size: 20px" in css
          and "grid-template-columns: repeat(2, minmax(0, 1fr))" in css
          and "repeat(3" not in css
          and "repeat(4" not in css
          and re.search(r"table\s*\{[^}]*font-size:\s*12px", css, re.S) is not None)

    # render_pdf_bytes with mocked headless Edge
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
    check("render: uses msedge --headless --disable-gpu --no-pdf-header-footer",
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
    print(f"PASS — {checks}/{checks} checks | cover timestamps, selective sections, CSS, Edge render")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
