"""Local stock analysis PDF report exporter (SQLite + headless Edge)."""
from __future__ import annotations

import html as html_lib
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

from src.database import get_connection
from src.calc_engine import (
    BDC_CAPITAL_MODEL_LABEL,
    build_price_zones,
    calculate_dcf_fair_value,
    calculate_sector_fair_value,
    format_capital_model,
    is_bdc_company,
    normalize_capital_model,
    simulate_graham_scales,
    value_stock,
)

SELECTABLE_SECTIONS = (
    "overview_valuation",
    "financials_fcf",
    "dividends",
    "technicals",
    "segments_filings",
    "news",
    "ai_local",
    "ai_deepseek",
)

SECTION_LABELS = {
    "overview_valuation": "overview_valuation — Overview & Valuation",
    "financials_fcf": "financials_fcf — Financials & FCF",
    "dividends": "dividends — Dividends",
    "technicals": "technicals — Technical Indicators",
    "segments_filings": "segments_filings — Segments & SEC Filings",
    "news": "news — News & Form 8-K",
    "ai_local": "ai_local — Local AI Analysis",
    "ai_deepseek": "ai_deepseek — DeepSeek API Analysis",
}

PDF_CSS = """
@page { size: A4 portrait; margin: 12mm; }
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 0;
  color: #17202a;
  background: #f5f7fb;
  font-family: "Leelawadee UI", "Tahoma", sans-serif;
  font-size: 13.5px;
  line-height: 1.55;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
.report-page { padding: 0; }
.card {
  background: #ffffff;
  border: 1px solid #dbe3ef;
  border-radius: 10px;
  padding: 14px 16px;
  margin: 0 0 12px 0;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
  break-inside: avoid;
  page-break-inside: avoid;
}
.cover-card { background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%); color: #f8fafc; border: 0; }
.cover-card h1 { margin: 4px 0 4px; font-size: 24px; line-height: 1.25; }
.cover-card .subtitle { opacity: 0.9; margin-bottom: 10px; }
.cover-top { font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.85; }
.badges { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 4px; }
.badge {
  display: inline-block;
  border-radius: 999px;
  padding: 4px 9px;
  font-size: 11.5px;
  font-weight: 700;
  line-height: 1.35;
  white-space: nowrap;
}
.badge-blue { background: #dbeafe; color: #1d4ed8; }
.badge-green { background: #dcfce7; color: #166534; }
.badge-red { background: #fee2e2; color: #b91c1c; }
.badge-amber { background: #fef3c7; color: #92400e; }
.badge-slate { background: #e2e8f0; color: #334155; }
.cover-card .badge { background: rgba(255,255,255,0.96); }
h2 { font-size: 16px; margin: 0 0 8px; color: #0f172a; }
h3 { font-size: 14px; margin: 10px 0 6px; color: #1e293b; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}
.kpi-item {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 8px 10px;
  break-inside: avoid;
}
.kpi-label { font-size: 11.5px; color: #64748b; margin-bottom: 2px; }
.kpi-value { font-size: 20px; font-weight: 700; color: #0f172a; line-height: 1.25; }
.kpi-sub { font-size: 11px; color: #475569; margin-top: 2px; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  margin: 4px 0 2px;
}
th, td {
  border: 1px solid #e2e8f0;
  padding: 5px 6px;
  text-align: left;
  vertical-align: top;
  break-inside: avoid;
}
th { background: #f1f5f9; font-weight: 700; color: #334155; }
tr { break-inside: avoid; page-break-inside: avoid; }
.news-item, .ai-followup { border-left: 3px solid #2563eb; padding: 6px 9px; margin: 6px 0; background: #f8fafc; border-radius: 0 8px 8px 0; break-inside: avoid; }
.muted { color: #64748b; }
.ai-markdown { font-size: 13.5px; line-height: 1.55; }
.ai-markdown p { margin: 0 0 6px; }
.ai-markdown ul { margin: 4px 0 8px 18px; padding: 0; }
.timestamp-table td:first-child { width: 48%; font-weight: 600; color: #475569; }
.section-note { font-size: 11.5px; color: #64748b; margin-top: 4px; }
"""


def _fmt_money(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    sign = "-" if num < 0 else ""
    num_abs = abs(num)
    if num_abs >= 1_000_000_000:
        return f"{sign}${num_abs / 1_000_000_000:,.2f}B"
    if num_abs >= 1_000_000:
        return f"{sign}${num_abs / 1_000_000:,.2f}M"
    return f"{sign}${num_abs:,.2f}"


def _fmt_money_plain(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if abs(num) >= 1_000_000_000:
        return f"{num / 1_000_000_000:,.2f}B"
    if abs(num) >= 1_000_000:
        return f"{num / 1_000_000:,.2f}M"
    return f"{num:,.2f}"


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):,.2f}%"
    except (TypeError, ValueError):
        return "N/A"


def _fmt_ratio(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):,.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _as_dict(row: Any) -> dict:
    if row is None:
        return {}
    if isinstance(row, dict):
        return dict(row)
    try:
        return dict(row)
    except Exception:
        return {}


def _latest_timestamp(value: Any) -> str:
    if value is None or str(value).strip() == "":
        return "N/A"
    return str(value).strip()


def _load_cover_metrics(conn, ticker: str) -> dict:
    ticker = ticker.upper()
    company = _as_dict(conn.execute(
        "SELECT * FROM companies WHERE ticker=?", (ticker,)
    ).fetchone())
    if not company:
        raise ValueError(f"ไม่พบ ticker ใน companies: {ticker}")
    market = _as_dict(conn.execute(
        "SELECT * FROM market_daily WHERE ticker=?"
        " ORDER BY price_date DESC LIMIT 1", (ticker,)
    ).fetchone())
    sec_row = conn.execute(
        "SELECT retrieved_at, filed_date FROM sec_filings WHERE ticker=?"
        " ORDER BY filed_date DESC, filing_id DESC LIMIT 1", (ticker,)
    ).fetchone()
    sec_ts = _as_dict(sec_row).get("retrieved_at") or _as_dict(sec_row).get("filed_date")
    canonical_ts = conn.execute(
        "SELECT MAX(ingested_at) FROM canonical_financials WHERE ticker=?",
        (ticker,),
    ).fetchone()
    if canonical_ts and canonical_ts[0]:
        if not sec_ts or str(canonical_ts[0]) > str(sec_ts):
            sec_ts = canonical_ts[0]
    market_ts = market.get("fetched_at") or market.get("price_date")
    dividend_ts_row = conn.execute(
        "SELECT MAX(fetched_at) FROM dividend_history WHERE ticker=?",
        (ticker,),
    ).fetchone()
    dividend_ts = (
        dividend_ts_row[0] if dividend_ts_row and dividend_ts_row[0]
        else market.get("fetched_at")
    )
    valuation = None
    try:
        valuation = value_stock(ticker)
    except Exception:
        valuation = None
    model = normalize_capital_model(
        valuation.capital_model if valuation is not None
        else company.get("capital_model")
    )
    sic_code = company.get("sic_code")
    sic_description = company.get("sic_description")
    capital_label = format_capital_model(
        model, ticker=ticker, sic_code=sic_code,
        sic_description=sic_description,
    )
    zones = {}
    dcf_fair_value = None
    sector_fair_value = None
    graham_base = None
    if valuation is not None:
        try:
            dcf_data = calculate_dcf_fair_value(ticker)
            dcf_fair_value = dcf_data.get("fair_value")
        except Exception:
            dcf_fair_value = None
        try:
            sector_fair = calculate_sector_fair_value(
                ticker, allow_network=False
            )
            sector_fair_value = sector_fair.get("fair_value")
            relative_method = sector_fair.get("primary_method")
        except Exception:
            sector_fair_value = None
            relative_method = None
        try:
            g_scales = simulate_graham_scales(
                valuation.graham_ttm_eps, valuation.graham_aaa_yield,
                valuation.price,
            )
            graham_base = next(
                (row.get("Graham Intrinsic Value ($)") for row in g_scales
                 if row.get("growth_pct") == 8.0),
                None,
            )
        except Exception:
            graham_base = None
        primary_fair = (
            dcf_fair_value
            if model in {"asset_light", "asset_heavy", "unclassified"}
            else sector_fair_value
        )
        try:
            zones = build_price_zones(
                ticker, valuation, base_fair_value=primary_fair
            )
        except Exception:
            zones = {}
    price = valuation.price if valuation is not None else market.get("close_price_usd")
    price_date = (
        valuation.price_date if valuation is not None
        else market.get("price_date")
    )
    return {
        "ticker": ticker,
        "company": company,
        "company_name": company.get("company_name") or ticker,
        "sic_code": sic_code,
        "sic_description": sic_description,
        "sector_industry": sic_description or "N/A",
        "capital_model": model,
        "capital_model_label": capital_label,
        "is_bdc": bool(
            (valuation.is_bdc if valuation is not None else False)
            or is_bdc_company(ticker, sic_code, sic_description)
        ),
        "market": market,
        "price": price,
        "price_date": price_date,
        "zone_label": zones.get("zone_label") or "ไม่สามารถประเมินโซนราคาได้",
        "zone_status": zones.get("status") or "UNKNOWN",
        "zones": zones,
        "valuation": valuation,
        "dcf_fair_value": dcf_fair_value,
        "sector_fair_value": sector_fair_value,
        "relative_method": relative_method if valuation is not None else None,
        "graham_base": graham_base,
        "timestamps": {
            "SEC Filings / Financials updated": _latest_timestamp(sec_ts),
            "Market & Technical Indicators updated": _latest_timestamp(market_ts),
            "Dividend History updated": _latest_timestamp(dividend_ts),
            "PDF Exported timestamp": datetime.now().astimezone().strftime(
                "%Y-%m-%d %H:%M:%S %Z"
            ),
        },
    }


def get_stock_cover_data(ticker: str) -> dict:
    """Read SQLite-only cover data for the Export PDF tab preview."""
    conn = get_connection()
    try:
        return _load_cover_metrics(conn, ticker)
    finally:
        conn.close()


def _badge_class(status: str) -> str:
    status_text = str(status or "").upper()
    if status_text in {"BUY", "IN_BUY_ZONE"}:
        return "badge-green"
    if status_text in {"EXPENSIVE"}:
        return "badge-red"
    if status_text in {"FAIR", "WATCHING"}:
        return "badge-amber"
    return "badge-slate"


def _markdown_to_html(text: str) -> str:
    escaped = html_lib.escape(str(text or ""))
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    lines = escaped.splitlines()
    out: list[str] = []
    in_list = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("### "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{stripped[4:]}</h3>")
        elif stripped.startswith("## "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{stripped[3:]}</h3>")
        elif stripped.startswith("# "):
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<h3>{stripped[2:]}</h3>")
        elif re.match(r"^[-*]\s+", stripped):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{stripped[2:]}</li>")
        elif stripped == "":
            if in_list:
                out.append("</ul>")
                in_list = False
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            out.append(f"<p>{stripped}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out) or '<p class="muted">N/A</p>'


def _render_timestamps_card(cover: dict) -> str:
    rows = "".join(
        f"<tr><td>{label}</td>"
        f"<td>{html_lib.escape(value)}</td></tr>"
        for label, value in cover["timestamps"].items()
    )
    return f"""
    <div class="card timestamps-card">
      <h2>Data Update Timestamps</h2>
      <table class="timestamp-table"><tbody>{rows}</tbody></table>
    </div>"""


def _render_cover(cover: dict) -> str:
    valuation = cover.get("valuation")
    zones = cover.get("zones") or {}
    price_text = _fmt_money(cover.get("price"))
    price_date = cover.get("price_date") or "N/A"
    kval = valuation
    quality_score = kval.quality_score_pct if kval is not None else None
    valuation_score = kval.valuation_score_pct if kval is not None else None
    quality_verdict = kval.quality_verdict if kval is not None else "N/A"
    valuation_verdict = kval.valuation_verdict if kval is not None else "N/A"
    trailing_pe = kval.trailing_pe if kval is not None else None
    pb_ratio = kval.pb_ratio if kval is not None else None
    roe_pct = kval.roe_pct if kval is not None else None
    dcf_value = cover.get("dcf_fair_value") or (
        kval.dcf_value if kval is not None else None
    )
    relative_value = cover.get("sector_fair_value")
    if relative_value is None and kval is not None:
        relative_value = kval.ddm_value
    graham_value = cover.get("graham_base")
    if graham_value is None and kval is not None:
        graham_value = kval.graham_value
    target_buy = zones.get("base_fair_value")
    kpis = [
        ("Quality Score", f"{quality_score:.0f}%" if quality_score is not None else "N/A",
         str(quality_verdict or "N/A")),
        ("Valuation Score",
         f"{valuation_score:.0f}%" if valuation_score is not None else "N/A",
         str(valuation_verdict or "N/A")),
        ("DCF Fair Value", _fmt_money(dcf_value), "Adjusted FCFF / model"),
        ("Relative / DDM Fair Value", _fmt_money(relative_value),
         str(cover.get("relative_method") or "Relative / DDM")),
        ("Graham Fair Value", _fmt_money(graham_value), "Benjamin Graham (g=8%)"),
        ("Price Zone", html_lib.escape(str(cover.get("zone_label"))),
         f"Base Fair Value: {_fmt_money(zones.get('base_fair_value'))}"),
        ("Trailing P/E", _fmt_ratio(trailing_pe), "SEC / market"),
        ("P/B", _fmt_ratio(pb_ratio), f"ROE: {_fmt_pct(roe_pct)}"),
    ]
    kpi_html = "".join(
        '<div class="kpi-item">'
        f'<div class="kpi-label">{html_lib.escape(label)}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{html_lib.escape(sub)}</div>'
        '</div>'
        for label, value, sub in kpis
    )
    return f"""
    <section class="card cover-card" id="cover" data-section="cover">
      <div class="cover-top">Stock Analysis Report · {html_lib.escape(cover['ticker'])}</div>
      <h1>{html_lib.escape(cover['company_name'])} ({html_lib.escape(cover['ticker'])})</h1>
      <div class="subtitle">Sector / Industry: {html_lib.escape(str(cover.get('sector_industry') or 'N/A'))}
        {('· SIC ' + html_lib.escape(str(cover.get('sic_code')))) if cover.get('sic_code') else ''}</div>
      <div class="badges">
        <span class="badge badge-blue">Capital Model: {html_lib.escape(str(cover.get('capital_model_label') or cover.get('capital_model') or 'N/A'))}</span>
        <span class="badge badge-slate">Current Market Price: {price_text}</span>
        <span class="badge {_badge_class(cover.get('zone_status'))}">Price Zone: {html_lib.escape(str(cover.get('zone_label') or 'N/A'))}</span>
      </div>
      <div class="section-note">Market price date: {html_lib.escape(str(price_date))}</div>
    </section>
    {_render_timestamps_card(cover)}
    <section class="card" id="executive-summary">
      <h2>Executive Valuation & Quality Summary</h2>
      <div class="kpi-grid two-col">{kpi_html}</div>
    </section>"""


def _render_overview_valuation(cover: dict) -> str:
    valuation = cover.get("valuation")
    zones = cover.get("zones") or {}
    rows = []
    if valuation is not None:
        rows = [
            ("Current Price", _fmt_money(cover.get("price"))),
            ("Market Cap", _fmt_money(valuation.market_cap if hasattr(valuation, "market_cap") else None)),
            ("Trailing P/E", _fmt_ratio(valuation.trailing_pe)),
            ("Forward P/E", _fmt_ratio(valuation.forward_pe)),
            ("EV/EBITDA", _fmt_ratio(valuation.ev_to_ebitda)),
            ("P/B", _fmt_ratio(valuation.pb_ratio)),
            ("ROE", _fmt_pct(valuation.roe_pct)),
            ("ROIC", _fmt_pct(valuation.roic_pct)),
            ("DCF Fair Value", _fmt_money(cover.get("dcf_fair_value"))),
            ("Relative / DDM Fair Value", _fmt_money(cover.get("sector_fair_value"))),
            ("Benjamin Graham Fair Value", _fmt_money(cover.get("graham_base"))),
            ("Target Buy / Buy Zone Threshold", _fmt_money(zones.get("buy_zone_max"))),
            ("Buy Zone Status", str(cover.get("zone_label") or "N/A")),
        ]
    table_rows = "".join(
        f"<tr><td>{html_lib.escape(label)}</td><td>{value}</td></tr>"
        for label, value in rows
    )
    return f"""
    <section class="card report-section" id="section-overview_valuation" data-section="overview_valuation">
      <h2>Overview & Valuation</h2>
      <table><tbody>{table_rows}</tbody></table>
    </section>"""


def _annual_rows(conn, ticker: str) -> list[dict]:
    ticker = ticker.upper()
    rows = conn.execute(
        "SELECT fiscal_year, line_item, period_end_date, value_usd"
        " FROM canonical_financials WHERE ticker=? AND value_usd IS NOT NULL"
        " AND ((statement_type IN ('IS','CF') AND period_type='Y')"
        "      OR (statement_type='BS' AND period_type='I'))",
        (ticker,),
    ).fetchall()
    annual: dict[int, dict] = {}
    ends: dict[int, str] = {}
    for raw in rows:
        row = _as_dict(raw)
        try:
            year = int(row["fiscal_year"])
        except (TypeError, ValueError):
            continue
        item = row["line_item"]
        value = float(row["value_usd"])
        period_end = str(row.get("period_end_date") or "")
        if period_end and (year not in ends or period_end > ends[year]):
            ends[year] = period_end
        d = annual.setdefault(year, {})
        if item not in d or period_end >= str(d.get(f"_{item}_end", "")):
            d[item] = value
            d[f"_{item}_end"] = period_end
    result = []
    for year in sorted(annual, reverse=True):
        d = annual[year]
        rev = d.get("revenue")
        gross = d.get("gross_profit")
        op = d.get("operating_income")
        net = d.get("net_income")
        ocf = d.get("ocf")
        capex = d.get("capex")
        fcf = d.get("fcf")
        if fcf is None and ocf is not None and capex is not None:
            fcf = ocf - capex
        debt_parts = [d.get("short_term_debt"), d.get("long_term_debt")]
        total_debt = (
            sum(p for p in debt_parts if p is not None)
            if any(p is not None for p in debt_parts) else None
        )
        def margin(val):
            if val is None:
                return "N/A"
            if rev and rev > 0:
                return f"{_fmt_money_plain(val)} ({_fmt_pct(val / rev * 100.0)})"
            return _fmt_money_plain(val)
        result.append({
            "year": year,
            "period_end": ends.get(year, "N/A"),
            "revenue": _fmt_money_plain(rev),
            "gross": margin(gross),
            "operating": margin(op),
            "net": margin(net),
            "eps": f"{float(d.get('eps_diluted')):,.2f}" if d.get("eps_diluted") is not None else "N/A",
            "ocf": _fmt_money_plain(ocf),
            "capex": _fmt_money_plain(capex),
            "fcf": _fmt_money_plain(fcf),
            "debt": _fmt_money_plain(total_debt),
            "cash": _fmt_money_plain(d.get("cash_and_equivalents")),
            "equity": _fmt_money_plain(d.get("total_equity")),
        })
    return result


def _render_financials(conn, ticker: str) -> str:
    rows = _annual_rows(conn, ticker)
    if not rows:
        body = '<p class="muted">ไม่มีข้อมูลงบการเงินรายปีใน SQLite</p>'
    else:
        headers = ["Fiscal Year", "Period End", "Revenue", "Gross Profit & Margin %",
                   "Operating Income & Margin %", "Net Income & Margin %", "Diluted EPS",
                   "Operating Cash Flow (CFO)", "Capex", "Real FCF", "Total Debt",
                   "Cash & Equivalents", "Total Stockholders' Equity"]
        head = "".join(f"<th>{html_lib.escape(h)}</th>" for h in headers)
        trs = []
        for r in rows:
            trs.append(
                f"<tr><td>FY{int(r['year'])}</td><td>{html_lib.escape(str(r['period_end']))}</td>"
                f"<td>{r['revenue']}</td><td>{r['gross']}</td><td>{r['operating']}</td>"
                f"<td>{r['net']}</td><td>{r['eps']}</td><td>{r['ocf']}</td>"
                f"<td>{r['capex']}</td><td>{r['fcf']}</td><td>{r['debt']}</td>"
                f"<td>{r['cash']}</td><td>{r['equity']}</td></tr>"
            )
        body = f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(trs)}</tbody></table>"
    return f"""
    <section class="card report-section" id="section-financials_fcf" data-section="financials_fcf">
      <h2>Financials & FCF</h2>
      {body}
    </section>"""


def _render_dividends(conn, ticker: str, cover: dict) -> str:
    rows = conn.execute(
        "SELECT ex_date, fiscal_year, amount, currency, price_on_ex_date,"
        " yield_on_ex_date_pct, pay_date FROM dividend_history"
        " WHERE ticker=? ORDER BY ex_date DESC LIMIT 15",
        (ticker.upper(),),
    ).fetchall()
    market = cover.get("market") or {}
    summary = (
        '<div class="kpi-grid two-col">'
        f'<div class="kpi-item"><div class="kpi-label">Yahoo Dividend Yield</div><div class="kpi-value">{_fmt_pct(market.get("yahoo_dividend_yield_pct"))}</div></div>'
        f'<div class="kpi-item"><div class="kpi-label">Yahoo 5Y Avg Yield</div><div class="kpi-value">{_fmt_pct(market.get("yahoo_five_year_avg_yield_pct"))}</div></div>'
        '</div>'
    )
    if not rows:
        body = '<p class="muted">ไม่มีประวัติเงินปันผลใน SQLite</p>'
    else:
        head = ("<tr><th>Ex-Date</th><th>Fiscal Year</th><th>Amount</th>"
                "<th>Currency</th><th>Price on Ex-Date</th><th>Yield %</th>"
                "<th>Pay Date</th></tr>")
        trs = []
        for raw in rows:
            r = _as_dict(raw)
            trs.append(
                f"<tr><td>{html_lib.escape(str(r.get('ex_date') or 'N/A'))}</td>"
                f"<td>{html_lib.escape(str(r.get('fiscal_year') or 'N/A'))}</td>"
                f"<td>{_fmt_ratio(r.get('amount'))}</td>"
                f"<td>{html_lib.escape(str(r.get('currency') or 'N/A'))}</td>"
                f"<td>{_fmt_ratio(r.get('price_on_ex_date'))}</td>"
                f"<td>{_fmt_pct(r.get('yield_on_ex_date_pct'))}</td>"
                f"<td>{html_lib.escape(str(r.get('pay_date') or 'N/A'))}</td></tr>"
            )
        body = f"<table><thead>{head}</thead><tbody>{''.join(trs)}</tbody></table>"
    return f"""
    <section class="card report-section" id="section-dividends" data-section="dividends">
      <h2>Dividends</h2>
      {summary}
      <br>{body}
    </section>"""


def _render_technicals(cover: dict) -> str:
    market = cover.get("market") or {}
    items = [
        ("Technical As-Of Date", market.get("tech_as_of_date") or market.get("price_date") or "N/A"),
        ("Close", _fmt_ratio(market.get("close_price_usd") if market.get("close_price_usd") is not None else market.get("close_price_local"))),
        ("EMA 200", _fmt_ratio(market.get("ema_200"))),
        ("Close vs EMA 200", _fmt_pct(market.get("price_vs_ema200_pct"))),
        ("RSI 14", _fmt_ratio(market.get("rsi_14"))),
        ("MACD Line", _fmt_ratio(market.get("macd_line"))),
        ("MACD Signal", _fmt_ratio(market.get("macd_signal"))),
        ("MACD Histogram", _fmt_ratio(market.get("macd_hist"))),
        ("Volume Latest", _fmt_money_plain(market.get("volume_latest"))),
        ("Volume 20D Avg", _fmt_money_plain(market.get("volume_avg_20d"))),
        ("Volume Ratio", _fmt_ratio(market.get("volume_ratio"))),
        ("Candlestick Summary", market.get("candle_summary") or "N/A"),
    ]
    kpis = "".join(
        '<div class="kpi-item">'
        f'<div class="kpi-label">{html_lib.escape(label)}</div>'
        f'<div class="kpi-value">{html_lib.escape(str(value))}</div>'
        '</div>'
        for label, value in items
    )
    return f"""
    <section class="card report-section" id="section-technicals" data-section="technicals">
      <h2>Technical Indicators (Yahoo Finance — Display-Only)</h2>
      <div class="kpi-grid two-col">{kpis}</div>
    </section>"""


def _render_segments_filings(conn, ticker: str) -> str:
    seg_rows = conn.execute(
        "SELECT fiscal_year, period_end, dimension_type, segment_name, revenue,"
        " operating_income, segment_da FROM revenue_segments"
        " WHERE ticker=? ORDER BY fiscal_year DESC, revenue DESC LIMIT 20",
        (ticker.upper(),),
    ).fetchall()
    filing_rows = conn.execute(
        "SELECT form_type, filed_date, period_end_date, accession_number"
        " FROM sec_filings WHERE ticker=?"
        " ORDER BY filed_date DESC, filing_id DESC LIMIT 12",
        (ticker.upper(),),
    ).fetchall()
    if seg_rows:
        head = ("<tr><th>FY</th><th>Period End</th><th>Dimension</th>"
                "<th>Segment</th><th>Revenue</th><th>Operating Income</th>"
                "<th>Segment D&A</th></tr>")
        trs = "".join(
            f"<tr><td>{html_lib.escape(str(_as_dict(r).get('fiscal_year') or 'N/A'))}</td>"
            f"<td>{html_lib.escape(str(_as_dict(r).get('period_end') or 'N/A'))}</td>"
            f"<td>{html_lib.escape(str(_as_dict(r).get('dimension_type') or 'N/A'))}</td>"
            f"<td>{html_lib.escape(str(_as_dict(r).get('segment_name') or 'N/A'))}</td>"
            f"<td>{_fmt_money_plain(_as_dict(r).get('revenue'))}</td>"
            f"<td>{_fmt_money_plain(_as_dict(r).get('operating_income'))}</td>"
            f"<td>{_fmt_money_plain(_as_dict(r).get('segment_da'))}</td></tr>"
            for r in seg_rows
        )
        seg_html = f"<table><thead>{head}</thead><tbody>{trs}</tbody></table>"
    else:
        seg_html = '<p class="muted">ไม่มีข้อมูล revenue_segments ใน SQLite</p>'
    if filing_rows:
        fhead = ("<tr><th>Form</th><th>Filed Date</th><th>Period End</th>"
                 "<th>Accession</th></tr>")
        ftrs = "".join(
            f"<tr><td>{html_lib.escape(str(_as_dict(r).get('form_type') or 'N/A'))}</td>"
            f"<td>{html_lib.escape(str(_as_dict(r).get('filed_date') or 'N/A'))}</td>"
            f"<td>{html_lib.escape(str(_as_dict(r).get('period_end_date') or 'N/A'))}</td>"
            f"<td>{html_lib.escape(str(_as_dict(r).get('accession_number') or 'N/A'))}</td></tr>"
            for r in filing_rows
        )
        filings_html = f"<table><thead>{fhead}</thead><tbody>{ftrs}</tbody></table>"
    else:
        filings_html = '<p class="muted">ไม่มีข้อมูล SEC filings</p>'
    return f"""
    <section class="card report-section" id="section-segments_filings" data-section="segments_filings">
      <h2>Segments & SEC Filings</h2>
      <h3>Revenue Segments (SQLite)</h3>
      {seg_html}
      <h3>SEC Filings</h3>
      {filings_html}
    </section>"""


def _render_news(cached_news: list | None) -> str:
    if not cached_news:
        body = '<p class="muted">ไม่มีข้อมูลข่าวที่แคชไว้ (cached news unavailable)</p>'
    else:
        items = []
        for item in cached_news:
            if isinstance(item, dict):
                date_text = (
                    item.get("date") or item.get("published")
                    or item.get("published_at") or "N/A"
                )
                title = (
                    item.get("title") or item.get("title_th")
                    or item.get("headline") or item.get("summary_th")
                    or item.get("summary_en") or "N/A"
                )
                source = item.get("source") or item.get("publisher") or ""
                items.append(
                    '<div class="news-item">'
                    f'<div class="muted">{html_lib.escape(str(date_text))}'
                    f'{(" · " + html_lib.escape(str(source))) if source else ""}</div>'
                    f'<div>{html_lib.escape(str(title))}</div>'
                    '</div>'
                )
            else:
                items.append(f'<div class="news-item">{html_lib.escape(str(item))}</div>')
        body = "".join(items)
    return f"""
    <section class="card report-section" id="section-news" data-section="news">
      <h2>Latest News & Form 8-K</h2>
      {body}
    </section>"""


def _render_ai_section(section_key: str, ai_outputs: dict | None) -> str:
    outputs = ai_outputs or {}
    provider_key = "local_ai" if section_key == "ai_local" else "deepseek_api"
    alt_key = section_key
    output = outputs.get(provider_key) or outputs.get(alt_key)
    if isinstance(output, dict):
        label = output.get("label") or ("Local AI" if provider_key == "local_ai" else "DeepSeek API")
        model_name = output.get("model_name") or "N/A"
        markdown = output.get("markdown") or output.get("answer") or ""
        elapsed = output.get("elapsed_seconds")
        parts = [
            f'<div class="muted">Model: {html_lib.escape(str(model_name))}'
            f' · Prompt: {html_lib.escape(str(output.get("prompt_label") or "Stock Master AI"))}'
            + (f' · ⏱️ {html_lib.escape(str(elapsed))} sec' if elapsed is not None else "")
            + '</div>',
            f'<div class="ai-markdown">{_markdown_to_html(str(markdown))}</div>',
        ]
        for exchange in output.get("followups") or []:
            if not isinstance(exchange, dict):
                continue
            parts.append(
                '<div class="ai-followup">'
                f'<strong>Follow-up Q&A:</strong> '
                f'{html_lib.escape(str(exchange.get("question") or ""))}'
                f'<div class="ai-markdown">{_markdown_to_html(str(exchange.get("answer") or ""))}</div>'
                '</div>'
            )
        body = "".join(parts)
    elif output:
        body = f'<div class="ai-markdown">{_markdown_to_html(str(output))}</div>'
    else:
        body = (
            '<p class="muted">ไม่มีผลวิเคราะห์จาก Local AI ใน session นี้</p>'
            if provider_key == "local_ai" else
            '<p class="muted">ไม่มีผลวิเคราะห์จาก DeepSeek API ใน session นี้</p>'
        )
    title = "Local AI Analysis" if provider_key == "local_ai" else "DeepSeek API Analysis"
    return f"""
    <section class="card report-section" id="section-{section_key}" data-section="{section_key}">
      <h2>{title}</h2>
      {body}
    </section>"""


def build_stock_report_html(ticker: str, selected_sections, ai_outputs, cached_news) -> str:
    """Build a printable HTML report; Page 1 cover is always included."""
    ticker_text = str(ticker or "").strip().upper()
    if not ticker_text:
        raise ValueError("ticker is required")
    if selected_sections is None:
        selected = set(SELECTABLE_SECTIONS)
    else:
        selected = {str(item) for item in selected_sections}
    conn = get_connection()
    try:
        cover = _load_cover_metrics(conn, ticker_text)
        sections_html: list[str] = []
        if "overview_valuation" in selected:
            sections_html.append(_render_overview_valuation(cover))
        if "financials_fcf" in selected:
            sections_html.append(_render_financials(conn, ticker_text))
        if "dividends" in selected:
            sections_html.append(_render_dividends(conn, ticker_text, cover))
        if "technicals" in selected:
            sections_html.append(_render_technicals(cover))
        if "segments_filings" in selected:
            sections_html.append(_render_segments_filings(conn, ticker_text))
        if "news" in selected:
            sections_html.append(_render_news(cached_news))
        if "ai_local" in selected:
            sections_html.append(_render_ai_section("ai_local", ai_outputs))
        if "ai_deepseek" in selected:
            sections_html.append(_render_ai_section("ai_deepseek", ai_outputs))
    finally:
        conn.close()
    title = f"{ticker_text} Stock Analysis Report"
    return f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_lib.escape(title)}</title>
<style>{PDF_CSS}</style>
</head>
<body>
<div class="report-page">
{_render_cover(cover)}
{''.join(sections_html)}
</div>
</body>
</html>"""


def _find_edge_executable() -> str | None:
    env_path = (
        os.environ.get("PDF_EDGE_PATH")
        or os.environ.get("MSEDGE_PATH")
        or ""
    ).strip()
    if env_path and Path(env_path).exists():
        return env_path
    which_names = ["msedge.exe", "msedge", "microsoft-edge"]
    for name in which_names:
        found = shutil.which(name)
        if found:
            return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    program_files = os.environ.get("PROGRAMFILES", "")
    program_files_x86 = os.environ.get("PROGRAMFILES(X86)", "")
    candidates = [
        Path(program_files_x86) / "Microsoft/Edge/Application/msedge.exe" if program_files_x86 else None,
        Path(program_files) / "Microsoft/Edge/Application/msedge.exe" if program_files else None,
        Path(local_app) / "Microsoft/Edge/Application/msedge.exe" if local_app else None,
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return str(candidate)
    return None


def render_pdf_bytes(html_content: str) -> bytes:
    """Render HTML to PDF bytes using local headless Microsoft Edge."""
    edge = _find_edge_executable()
    if not edge:
        raise RuntimeError(
            "ไม่พบ Microsoft Edge (msedge.exe) สำหรับ render PDF — "
            "กรุณาติดตั้ง Edge หรือกำหนด PDF_EDGE_PATH"
        )
    with tempfile.TemporaryDirectory(prefix="stock_pdf_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        html_path = tmp_path / "report.html"
        pdf_path = tmp_path / "report.pdf"
        html_path.write_text(str(html_content or ""), encoding="utf-8")
        command = [
            edge,
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=120,
                check=False,
            )
        except Exception as exc:
            raise RuntimeError(f"เรียก Microsoft Edge ไม่สำเร็จ: {exc}") from exc
        if result.returncode != 0:
            raise RuntimeError(
                "Microsoft Edge render PDF ล้มเหลว: "
                f"{(result.stderr or result.stdout or '').strip()[:500]}"
            )
        if not pdf_path.exists() or pdf_path.stat().st_size == 0:
            raise RuntimeError("Microsoft Edge ไม่ได้สร้างไฟล์ PDF")
        return pdf_path.read_bytes()
