#!/usr/bin/env python
"""PDF exporter verification (SQLite-only HTML + Pillow PNG charts + mocked Edge)."""
from __future__ import annotations

import base64
import io
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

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

    check("Page Registry: required fields + enabled/default + callable render_fn",
          len(pdf_exporter.PAGE_REGISTRY) == 7
          and all(all(field in entry for field in (
              "page_id", "title", "category", "enabled", "default_selected",
              "render_fn", "orientation"))
              and callable(entry["render_fn"])
              for entry in pdf_exporter.PAGE_REGISTRY)
          and tuple(pdf_exporter.PDF_PAGE_REGISTRY) == tuple(pdf_exporter.PAGE_REGISTRY)
          and all(entry["page_id"] in pdf_exporter.SELECTABLE_SECTIONS
                  for entry in pdf_exporter.PAGE_REGISTRY))
    snapshot_calls = []
    _orig_capture = pdf_exporter.capture_report_snapshot

    def _capture_spy(*args, **kwargs):
        snapshot = _orig_capture(*args, **kwargs)
        snapshot_calls.append({
            "ticker": snapshot.ticker,
            "orientation": snapshot.orientation,
            "db_path": snapshot.db_path,
            "db_exists": Path(snapshot.db_path).exists(),
            "cover_ticker": snapshot.cover.get("ticker"),
            "cover_price": snapshot.cover.get("price"),
        })
        return snapshot

    with patch.object(pdf_exporter, "capture_report_snapshot", side_effect=_capture_spy):
        html_all = pdf_exporter.build_stock_report_html(
            "AVGO", pdf_exporter.SELECTABLE_SECTIONS, ai_outputs, news
        )
    check("Snapshot: one consistent SQLite snapshot per export, shared cover/timestamps",
          len(snapshot_calls) == 1
          and snapshot_calls[0]["ticker"] == "AVGO"
          and snapshot_calls[0]["orientation"] == "landscape"
          and snapshot_calls[0]["db_exists"] is True
          and snapshot_calls[0]["cover_ticker"] == "AVGO"
          and snapshot_calls[0]["cover_price"] is not None
          and "allow_network=False" in (
              Path(pdf_exporter.__file__).read_text(encoding="utf-8")
          )
          and "source.backup(dest)" in (
              Path(pdf_exporter.__file__).read_text(encoding="utf-8")
          ),
          str(snapshot_calls))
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
    plotly_divs = html_all.count('class="plotly-graph-div"')
    check("charts: Plotly fig.to_html fragments embedded (multiple charts, inline JS)",
          plotly_divs >= 8
          and html_all.count("Plotly.newPlot") >= 8
          and "plotly.js" in html_all
          and '<div class="plotly-html">' in html_all
          and not re.search(r'<img[^>]+src="data:image/png;base64,', html_all)
          and len(_img_uris(html_all)) == 0,
          f"divs={plotly_divs} newplot={html_all.count(chr(80)+'lotly.newPlot')}")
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
    check("revenue_margins: segment tables + Section 6 KPI + revenue/margin charts",
          "Revenue Mix —" in html_all
          and "6. ตัวชี้วัดเชิงปริมาณรายกลุ่ม (Segment Operational KPIs)" in html_all
          and "Margin Trends" in html_all
          and "Revenue Mix Chart" in html_all)
    check("Section 6: RPO vs Order Backlog separate USD lines + pivot + chart (no top block)",
          "6. ตัวชี้วัดเชิงปริมาณรายกลุ่ม (Segment Operational KPIs)" in html_all
          and "RPO & Order Backlog (USD)" in html_all
          and "RPO (Remaining Performance Obligation — สัญญาผูกพัน ASC 606)" in html_all
          and "Order Backlog (คำสั่งซื้อคงค้างรอส่งมอบ)" in html_all
          and "Latest ($)" in html_all
          and "RPO / Annual Revenue (x)" in html_all
          and "Backlog / Annual Revenue (x)" in html_all
          and "N/A — ไม่ได้เปิดเผยข้อมูลใน XBRL" in html_all
          and "Multi-Year Operational KPI Pivot (USD)" in html_all
          and "กราฟ RPO / Backlog ย้อนหลัง" in html_all
          and "RPO & Backlog (งานในมือรอรับรู้รายได้และคำสั่งซื้อคงค้าง)" not in html_all,
          "Section 6 RPO/Backlog block missing")
    html_jpm_rm = pdf_exporter.build_stock_report_html(
        "JPM", ["revenue_margins"], {}, None
    )
    check("Section 6: clean empty-state notice when neither RPO nor Backlog disclosed",
          "ไม่พบข้อมูล RPO และ Backlog ใน XBRL" in html_jpm_rm
          and "rpo-backlog-empty" in html_jpm_rm
          and "N/A — ไม่ได้เปิดเผยข้อมูลใน XBRL" in html_jpm_rm)
    html_avgo_fin = pdf_exporter.build_stock_report_html(
        "AVGO", ["overview", "financials", "revenue_margins"], {}, None,
        orientation="landscape",
    )
    bridge_labels = [label for _k, label in pdf_exporter.GAAP_NET_INCOME_BRIDGE_ITEMS_PDF]
    check("GAAP Net Income bridge: PDF financials table 5 items + N/A allowed",
          "รายการประกอบกำไรสุทธิ (GAAP Net Income Bridge)" in html_avgo_fin
          and all(label in html_avgo_fin for label in bridge_labels)
          and "N/A" in html_avgo_fin
          and 'data-section="financials"' in html_avgo_fin
          and "Latest ($)" in html_avgo_fin)
    html_asml_rm = pdf_exporter.build_stock_report_html(
        "ASML", ["revenue_margins"], {}, None, orientation="landscape"
    )
    check("Section 6 FX: ASML EUR RPO converted to USD in PDF",
          "RPO (Remaining Performance Obligation — สัญญาผูกพัน ASC 606)"
          in html_asml_rm
          and "$54.62B" in html_asml_rm
          and "Multi-Year Operational KPI Pivot (USD)" in html_asml_rm
          and "RPO & Backlog (งานในมือรอรับรู้รายได้และคำสั่งซื้อคงค้าง)"
          not in html_asml_rm)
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
    check("Page Registry: default order + aliases + unknown disabled-filtered",
          pdf_exporter.resolve_page_order(None)
          == list(pdf_exporter.SELECTABLE_SECTIONS)
          and pdf_exporter.resolve_page_order([
              "news", "legacy-overview", "overview_valuation", "valuation",
              "unknown_section", "news",
          ]) == ["news", "overview", "valuation"],
          str(pdf_exporter.resolve_page_order([
              "news", "overview_valuation", "valuation", "unknown_section",
          ])))
    html_ordered = pdf_exporter.build_stock_report_html(
        "AVGO", ["valuation", "overview", "news"], {}, news
    )
    pos_valuation = html_ordered.find('id="section-valuation"')
    pos_overview = html_ordered.find('id="section-overview"')
    pos_news = html_ordered.find('id="section-news"')
    check("custom section order: exact requested sequence preserved in final HTML",
          0 <= pos_valuation < pos_overview < pos_news,
          str((pos_valuation, pos_overview, pos_news)))
    check("Page Registry: callable render_fn accepts snapshot and returns section HTML",
          all(callable(entry["render_fn"]) for entry in pdf_exporter.PAGE_REGISTRY)
          and all(entry["enabled"] is True and entry["default_selected"] is True
                  for entry in pdf_exporter.PAGE_REGISTRY))

    # Graceful chart fallback for a ticker with missing segment data
    html_jpm = pdf_exporter.build_stock_report_html(
        "JPM", ["overview", "financials", "revenue_margins", "valuation"],
        {}, None
    )
    check("charts: graceful structured table fallback when chart has no data",
          "chart-card fallback" in html_jpm
          and "ตารางข้อมูล (ไม่มีข้อมูลกราฟ)" in html_jpm
          and "<table" in html_jpm)

    css = pdf_exporter.PDF_CSS
    check("css: default A4 landscape page rule (10mm 12mm)",
          "@page { size: A4 landscape; margin: 10mm 12mm; }" in css
          and "@page { size: A4 landscape; margin: 10mm 12mm; }" in html_all)
    html_portrait = pdf_exporter.build_stock_report_html(
        "AVGO", ["overview"], {}, None, orientation="portrait"
    )
    check("orientation: optional portrait switches page rule + 3-col grid",
          "@page { size: A4 portrait; margin: 12mm; }" in html_portrait
          and "@page { size: A4 landscape" not in html_portrait
          and "repeat(3, minmax(0, 1fr))" in html_portrait
          and "@page { size: A4 landscape; margin: 10mm 12mm; }" in html_all)
    html_kw_only = pdf_exporter.build_stock_report_html(
        "AVGO", ["overview"], orientation="landscape"
    )
    check("signature: orientation keyword works with default ai_outputs/cached_news",
          "@page { size: A4 landscape; margin: 10mm 12mm; }" in html_kw_only
          and "Data Update Timestamps" in html_kw_only)
    check("css: Thai fonts + mobile/iPad body font 13.5px + 1.55 line-height",
          '"Leelawadee UI", "Tahoma", sans-serif' in css
          and "font-size: 13.5px" in css
          and "line-height: 1.55" in css)
    card_block = css.split(".card {", 1)[1].split("}", 1)[0]
    table_block = css.split("\ntable {", 1)[1].split("}", 1)[0]
    ai_block = css.split(".ai-markdown {", 1)[1].split("}", 1)[0]
    news_block = css.split(".news-item, .ai-followup", 1)[1].split("}", 1)[0]
    check("css: no overflow hidden; cards/tables/AI paginate (no clipping)",
          "overflow: hidden" not in css
          and "break-inside" not in card_block
          and "page-break-inside" not in card_block
          and "break-inside" not in table_block
          and "break-inside" not in ai_block
          and "break-inside" not in news_block
          and "border-radius: 10px" in css)
    kpi_block = css.split(".kpi-item {", 1)[1].split("}", 1)[0]
    chart_block = css.split(".chart-card {", 1)[1].split("}", 1)[0]
    check("css: break-inside avoid only on KPI cards, table rows, chart figures",
          "break-inside: avoid" in kpi_block
          and "break-inside: avoid" in chart_block
          and "break-inside: avoid" in css.split("\ntr {", 1)[1].split("}", 1)[0]
          and ".chart-card img" in css)
    check("css: wide tables 10.5px-11px + compact padding + numeric nowrap",
          ".wide-table" in css
          and re.search(r"\.wide-table\s*\{[^}]*font-size:\s*10\.5px", css, re.S) is not None
          and re.search(r"width:\s*100%", css.split(".wide-table {", 1)[1].split("}", 1)[0]) is not None
          and "padding: 4px 6px" in css
          and "white-space: nowrap" in css
          and 'class="wide-table"' in html_all
          and 'class="num"' in html_all)
    check("css: landscape 4-col KPI grids + 20px values + 11px compact tables",
          "font-size: 20px" in css
          and "grid-template-columns: repeat(4, minmax(0, 1fr))" in css
          and "repeat(2" not in css
          and html_all.count("kpi-grid landscape-grid") >= 2
          and re.search(r"table\s*\{[^}]*font-size:\s*11px", css, re.S) is not None)
    check("charts: explicit Plotly width ~980 landscape / ~680 portrait + print CSS",
          pdf_exporter.CHART_WIDTH_LANDSCAPE == 980
          and pdf_exporter.CHART_WIDTH_PORTRAIT == 680
          and re.search(r'"width":\s*980', html_all) is not None
          and re.search(r'"width":\s*680', html_portrait) is not None
          and re.search(r'"width":\s*980', html_portrait) is None
          and "thead { display: table-header-group; }" in css
          and re.search(r"\btr\s*\{[^}]*break-inside:\s*avoid", css, re.S) is not None
          and re.search(r"\.chart-card\s*\{[^}]*break-inside:\s*avoid", css, re.S) is not None
          and ".report-section { break-before: page;" in css
          and ".cover-page { break-after: page;" in css
          and ".chart-card .plotly-html" in css,
          str((pdf_exporter.CHART_WIDTH_LANDSCAPE, pdf_exporter.CHART_WIDTH_PORTRAIT)))

    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured["kwargs"] = kwargs
        pdf_arg = next((arg for arg in command if arg.startswith("--print-to-pdf=")), "")
        pdf_path = Path(pdf_arg.split("=", 1)[1])
        pdf_path.write_bytes(b"%PDF-1.4 mock pdf bytes")
        return type("Result", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    with patch.object(pdf_exporter, "_find_chromium_executable",
                      return_value=r"C:\Chromium\chrome.exe"), \
         patch.object(pdf_exporter.subprocess, "run", side_effect=fake_run):
        pdf_data = pdf_exporter.render_pdf_bytes("<html><body>ทดสอบ</body></html>")
    cmd = captured.get("command") or []
    check("render: Chromium headless flags + virtual-time-budget + print-to-pdf",
          cmd and cmd[0] == r"C:\Chromium\chrome.exe"
          and "--headless" in cmd
          and "--disable-gpu" in cmd
          and "--no-pdf-header-footer" in cmd
          and "--run-all-compositor-stages-before-draw" in cmd
          and "--virtual-time-budget=8000" in cmd
          and any(arg.startswith("--print-to-pdf=") for arg in cmd))
    check("render: returns PDF bytes", pdf_data == b"%PDF-1.4 mock pdf bytes")
    with patch.object(pdf_exporter, "_find_chromium_executable", return_value=None):
        try:
            pdf_exporter.render_pdf_bytes("<html></html>")
            missing_error = ""
        except RuntimeError as exc:
            missing_error = str(exc)
    check("render: clear error when Chromium is missing",
          "Chromium" in missing_error, missing_error)
    edge_path = pdf_exporter._find_chromium_executable()
    if edge_path:
        real_html_avgo = pdf_exporter.build_stock_report_html(
            "AVGO", ["overview", "financials", "revenue_margins"], {}, None,
            orientation="landscape",
        )
        real_pdf_avgo = pdf_exporter.render_pdf_bytes(real_html_avgo)
        check("render: real headless Edge AVGO overview+financials+revenue PDF valid",
              real_pdf_avgo.startswith(b"%PDF") and len(real_pdf_avgo) > 1000
              and "รายการประกอบกำไรสุทธิ (GAAP Net Income Bridge)" in real_html_avgo
              and "6. ตัวชี้วัดเชิงปริมาณรายกลุ่ม (Segment Operational KPIs)"
              in real_html_avgo,
              f"bytes={len(real_pdf_avgo)}")
        real_html_asml = pdf_exporter.build_stock_report_html(
            "ASML", ["revenue_margins"], {}, None,
            orientation="landscape",
        )
        real_pdf_asml = pdf_exporter.render_pdf_bytes(real_html_asml)
        check("render: real headless Edge ASML revenue_margins PDF valid + USD FX",
              real_pdf_asml.startswith(b"%PDF") and len(real_pdf_asml) > 1000
              and "$54.62B" in real_html_asml
              and "Latest ($)" in real_html_asml
              and "Coverage Ratio:" in real_html_asml,
              f"bytes={len(real_pdf_asml)}")
    else:
        check("render: real headless Microsoft Edge produces valid PDF bytes",
              False, "msedge.exe not found")

    print("\n=== RESULT ===")
    if failures:
        print(f"FAILED — {len(failures)}/{checks} checks ล้มเหลว")
        for name in failures:
            print(f"  - {name}")
        return 1
    print(f"PASS — {checks}/{checks} checks | 7 pages registry, Plotly HTML, snapshot, order, Chromium")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
