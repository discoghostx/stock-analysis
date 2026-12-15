"""Local stock analysis PDF report exporter (SQLite + Pillow charts + headless Edge)."""
from __future__ import annotations

import contextvars
import copy
import html as html_lib
import itertools
import math
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import plotly.offline as plotly_offline

from src.database import get_connection
from src.calc_engine import (
    BDC_CAPITAL_MODEL_LABEL,
    KPI_BACKLOG_LABEL,
    KPI_RPO_LABEL,
    build_price_zones,
    calculate_dcf_fair_value,
    calculate_sector_fair_value,
    classify_rpo_backlog_kpi,
    convert_operational_kpi_value,
    format_capital_model,
    format_operational_kpis,
    is_bdc_company,
    load_kpi_fx_map,
    normalize_capital_model,
    payout_ratios,
    simulate_graham_scales,
    value_stock,
)

SELECTABLE_SECTIONS = (
    "overview",
    "financials",
    "revenue_margins",
    "valuation",
    "news",
    "ai_local",
    "ai_deepseek",
)

SECTION_LABELS = {
    "overview": "overview — Overview",
    "financials": "financials — งบการเงิน",
    "revenue_margins": "revenue_margins — เจาะลึกรายได้และมาร์จิ้น",
    "valuation": "valuation — Valuation Engine",
    "news": "news — ข่าว",
    "ai_local": "ai_local — AI Analysis (Local AI)",
    "ai_deepseek": "ai_deepseek — AI Analysis (DeepSeek API)",
}

LEGACY_SECTION_ALIASES = {
    "overview_valuation": "overview",
    "financials_fcf": "financials",
    "segments_filings": "revenue_margins",
    "dividends": "overview",
    "technicals": "overview",
}

CHART_WIDTH_LANDSCAPE = 980
CHART_WIDTH_PORTRAIT = 680
CHART_WIDTH = CHART_WIDTH_LANDSCAPE
CHART_HEIGHT = 390
CHART_WIDTHS = {
    "landscape": CHART_WIDTH_LANDSCAPE,
    "portrait": CHART_WIDTH_PORTRAIT,
}
_REPORT_CHART_WIDTH = contextvars.ContextVar(
    "report_chart_width", default=CHART_WIDTH_LANDSCAPE
)
_CHART_COUNTER = itertools.count(1)
PDF_ORIENTATIONS = ("landscape", "portrait")
COLORS = {
    "blue": "#2563eb",
    "sky": "#0ea5e9",
    "green": "#22c55e",
    "red": "#ef4444",
    "amber": "#f59e0b",
    "violet": "#8b5cf6",
    "slate": "#64748b",
}


def _current_chart_width() -> int:
    return int(_REPORT_CHART_WIDTH.get())


def _chart_width_for_orientation(orientation: str | None) -> int:
    mode = str(orientation or "landscape").strip().lower()
    return CHART_WIDTHS.get(mode, CHART_WIDTH_LANDSCAPE)

PDF_CSS = """
@page { size: A4 landscape; margin: 10mm 12mm; }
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
.report-page { padding: 0; overflow: visible; }
.cover-page { break-after: page; page-break-after: always; }
.report-section { break-before: page; page-break-before: always; }
.card {
  background: #ffffff;
  border: 1px solid #dbe3ef;
  border-radius: 10px;
  padding: 12px 14px;
  margin: 0 0 10px 0;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
  overflow: visible;
}
.cover-card { background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%); color: #f8fafc; border: 0; padding: 14px 18px; }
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
h4 { font-size: 13px; margin: 8px 0 4px; color: #334155; }
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 8px;
}
.kpi-item {
  background: #f8fafc;
  border: 1px solid #cbd5e1;
  border-left: 4px solid #2563eb;
  border-radius: 10px;
  padding: 8px 10px;
  break-inside: avoid;
  page-break-inside: avoid;
  overflow: visible;
}
.kpi-label { font-size: 11.5px; color: #64748b; margin-bottom: 2px; }
.kpi-value { font-size: 20px; font-weight: 700; color: #0f172a; line-height: 1.25; }
.kpi-sub { font-size: 11px; color: #475569; margin-top: 2px; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 11px;
  margin: 4px 0 8px;
  table-layout: auto;
}
.wide-table {
  width: 100%;
  table-layout: fixed;
  font-size: 10.5px;
}
.wide-table th, .wide-table td {
  padding: 4px 6px;
  overflow-wrap: anywhere;
  word-break: break-word;
}
thead { display: table-header-group; }
tfoot { display: table-footer-group; }
th, td {
  border: 1px solid #e2e8f0;
  padding: 4px 6px;
  text-align: left;
  vertical-align: top;
}
th { background: #f1f5f9; font-weight: 700; color: #334155; }
td.num, th.num, td.numeric, .numeric { white-space: nowrap; }
tr { break-inside: avoid; page-break-inside: avoid; }
.chart-card {
  background: #f8fafc;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  padding: 8px 10px 6px;
  margin: 8px 0 10px;
  break-inside: avoid;
  page-break-inside: avoid;
  overflow: visible;
}
.chart-card h3 { margin: 0 0 4px; font-size: 13px; }
.chart-card img {
  max-width: 100%;
  height: auto;
  width: auto;
  display: block;
  margin: 0 auto;
  border-radius: 8px;
  break-inside: avoid;
}
.chart-card .plotly-html {
  width: 100%;
  max-width: 100%;
  overflow: visible;
  break-inside: avoid;
}
.chart-card .plotly-graph-div {
  max-width: 100%;
  overflow: visible;
  break-inside: avoid;
}
.chart-card.fallback { background: #fff7ed; border-color: #fed7aa; }
.news-item, .ai-followup { border-left: 3px solid #2563eb; padding: 6px 9px; margin: 6px 0; background: #f8fafc; border-radius: 0 8px 8px 0; }
.muted { color: #64748b; }
.ai-markdown { font-size: 13.5px; line-height: 1.55; }
.ai-markdown p { margin: 0 0 6px; }
.ai-markdown ul { margin: 4px 0 8px 18px; padding: 0; }
.timestamp-table td:first-child { width: 48%; font-weight: 600; color: #475569; }
.section-note { font-size: 11.5px; color: #64748b; margin-top: 4px; }
"""

# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _num(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return num
    except (TypeError, ValueError):
        return None


def _fmt_money(value: Any) -> str:
    num = _num(value)
    if num is None:
        return "N/A"
    sign = "-" if num < 0 else ""
    num_abs = abs(num)
    if num_abs >= 1_000_000_000:
        return f"{sign}${num_abs / 1_000_000_000:,.2f}B"
    if num_abs >= 1_000_000:
        return f"{sign}${num_abs / 1_000_000:,.2f}M"
    return f"{sign}${num_abs:,.2f}"


def _fmt_money_plain(value: Any) -> str:
    num = _num(value)
    if num is None:
        return "N/A"
    if abs(num) >= 1_000_000_000:
        return f"{num / 1_000_000_000:,.2f}B"
    if abs(num) >= 1_000_000:
        return f"{num / 1_000_000:,.2f}M"
    if abs(num) >= 1_000:
        return f"{num / 1_000:,.2f}K"
    return f"{num:,.2f}"


def _fmt_pct(value: Any) -> str:
    num = _num(value)
    if num is None:
        return "N/A"
    return f"{num:,.2f}%"


def _fmt_ratio(value: Any) -> str:
    num = _num(value)
    if num is None:
        return "N/A"
    return f"{num:,.2f}"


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


# ---------------------------------------------------------------------------
# Chart rendering (Plotly figure -> fig.to_html fragments)
# ---------------------------------------------------------------------------


def _plotly_base_layout(title: str, width: int, height: int = CHART_HEIGHT) -> dict:
    return dict(
        title=dict(
            text=str(title or ""), x=0.01, xanchor="left",
            font=dict(size=16, color="#0f172a",
                      family='"Leelawadee UI", "Tahoma", sans-serif'),
        ),
        width=int(width),
        height=int(height),
        autosize=False,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family='"Leelawadee UI", "Tahoma", sans-serif',
                  size=12, color="#334155"),
        margin=dict(l=64, r=26, t=66, b=54),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0.0,
                    font=dict(size=11, color="#475569"),
                    bgcolor="rgba(255,255,255,0.85)"),
        hoverlabel=dict(bgcolor="#0f172a", font=dict(color="#f8fafc")),
    )


def _plotly_line_chart(title: str, labels: list[str],
                       series: list[tuple[str, list, str]],
                       percent: bool = False, width: int | None = None,
                       height: int = CHART_HEIGHT) -> go.Figure | None:
    cleaned: list[tuple[str, list[float | None], str]] = []
    all_values: list[float] = []
    for name, values, color in series:
        vals = [_num(v) for v in values]
        if any(v is not None for v in vals):
            cleaned.append((str(name), vals, str(color)))
            all_values.extend(v for v in vals if v is not None)
    if not labels or not cleaned or not all_values:
        return None
    fig = go.Figure()
    yformat = ".2f%" if percent else ",.2f"
    for name, vals, color in cleaned:
        fig.add_trace(go.Scatter(
            x=[str(label) for label in labels],
            y=vals,
            mode="lines+markers",
            name=name,
            line=dict(color=color, width=3),
            marker=dict(size=5, color=color),
            connectgaps=False,
            hovertemplate=(
                "%{x}<br><b>%{fullData.name}</b>: "
                + ("%{y:,.2f}%" if percent else "%{y:,.2f}")
                + "<extra></extra>"
            ),
        ))
    layout = _plotly_base_layout(title, width or _current_chart_width(), height)
    layout["xaxis"] = dict(
        type="category", automargin=True, tickangle=0,
        showgrid=False, tickfont=dict(size=11, color="#64748b"),
        linecolor="#cbd5e1", mirror=False,
    )
    yaxis = dict(
        automargin=True, gridcolor="#e2e8f0",
        zerolinecolor="#cbd5e1", tickfont=dict(size=11, color="#64748b"),
        tickformat=yformat,
    )
    if percent:
        yaxis["ticksuffix"] = "%"
    layout["yaxis"] = yaxis
    layout["hovermode"] = "x unified"
    fig.update_layout(**layout)
    return fig


def _plotly_bar_chart(title: str, labels: list[str],
                      series: list[tuple[str, list, str]],
                      percent: bool = False, width: int | None = None,
                      height: int = CHART_HEIGHT) -> go.Figure | None:
    cleaned: list[tuple[str, list[float | None], str]] = []
    all_values: list[float] = []
    for name, values, color in series:
        vals = [_num(v) for v in values]
        if any(v is not None for v in vals):
            cleaned.append((str(name), vals, str(color)))
            all_values.extend(v for v in vals if v is not None)
    if not labels or not cleaned or not all_values:
        return None
    fig = go.Figure()
    for name, vals, color in cleaned:
        fig.add_trace(go.Bar(
            x=[str(label) for label in labels],
            y=vals,
            name=name,
            marker=dict(color=color, line=dict(width=0)),
            hovertemplate=(
                "%{x}<br><b>%{fullData.name}</b>: "
                + ("%{y:,.2f}%" if percent else "%{y:,.2f}")
                + "<extra></extra>"
            ),
        ))
    layout = _plotly_base_layout(title, width or _current_chart_width(), height)
    layout["barmode"] = "group"
    layout["bargap"] = 0.24
    layout["bargroupgap"] = 0.08
    layout["xaxis"] = dict(
        type="category", automargin=True,
        showgrid=False, tickfont=dict(size=11, color="#64748b"),
        linecolor="#cbd5e1",
    )
    yaxis = dict(
        automargin=True, gridcolor="#e2e8f0",
        zerolinecolor="#cbd5e1", tickfont=dict(size=11, color="#64748b"),
        tickformat=".2f%" if percent else ",.2f",
    )
    if percent:
        yaxis["ticksuffix"] = "%"
    layout["yaxis"] = yaxis
    fig.update_layout(**layout)
    return fig


def _plotly_donut_chart(title: str, labels: list[str], values: list[Any],
                        width: int | None = None,
                        height: int = CHART_HEIGHT) -> go.Figure | None:
    pairs: list[tuple[str, float]] = []
    for label, value in zip(labels, values):
        val = _num(value)
        if val is not None and val > 0:
            pairs.append((str(label), val))
    if not pairs:
        return None
    pairs.sort(key=lambda item: item[1], reverse=True)
    total = sum(v for _, v in pairs)
    if total <= 0:
        return None
    palette = ["#2563eb", "#0ea5e9", "#22c55e", "#f59e0b", "#ef4444",
               "#8b5cf6", "#14b8a6", "#f97316", "#64748b", "#ec4899"]
    top = pairs[:10]
    fig = go.Figure(go.Pie(
        labels=[label for label, _ in top],
        values=[value for _, value in top],
        hole=0.56,
        sort=False,
        marker=dict(colors=palette[:len(top)],
                    line=dict(color="#ffffff", width=2)),
        textinfo="label+percent",
        textfont=dict(size=11, color="#f8fafc"),
        hovertemplate="%{label}<br>%{value:,.0f}<br>%{percent}<extra></extra>",
        showlegend=True,
    ))
    layout = _plotly_base_layout(title, width or _current_chart_width(), height)
    layout["margin"] = dict(l=24, r=24, t=66, b=24)
    layout["legend"] = dict(
        orientation="v", yanchor="middle", y=0.5,
        xanchor="left", x=1.02,
        font=dict(size=11, color="#475569"),
    )
    layout["annotations"] = [dict(
        text="Mix", x=0.5, y=0.5, xref="paper", yref="paper",
        showarrow=False, font=dict(size=16, color="#334155"),
    )]
    fig.update_layout(**layout)
    return fig


# Backward-compatible chart builder names (now return Plotly figures)
_line_chart = _plotly_line_chart
_bar_chart = _plotly_bar_chart
_donut_chart = _plotly_donut_chart


def _figure_to_html_fragment(fig: go.Figure, div_id: str) -> str:
    fig.update_layout(
        width=_current_chart_width(),
        height=CHART_HEIGHT,
        autosize=False,
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        div_id=div_id,
        config={
            "displayModeBar": False,
            "staticPlot": True,
            "responsive": False,
        },
    )


def _chart_card(title: str, chart, fallback_html: str) -> str:
    """Render a chart card from a Plotly figure / HTML fragment / fallback."""
    chart_html = ""
    if chart is not None:
        if isinstance(chart, go.Figure):
            slug = re.sub(r"[^a-zA-Z0-9]+", "-", str(title or "chart")).strip("-")[:40] or "chart"
            div_id = f"pdf-chart-{next(_CHART_COUNTER)}-{slug}"
            chart_html = _figure_to_html_fragment(chart, div_id)
        else:
            chart_html = str(chart)
    if chart_html:
        return (
            '<div class="chart-card">'
            f'<h3>{html_lib.escape(str(title))}</h3>'
            f'<div class="plotly-html">{chart_html}</div>'
            '</div>'
        )
    return (
        '<div class="chart-card fallback">'
        f'<h3>{html_lib.escape(str(title))} — ตารางข้อมูล (ไม่มีข้อมูลกราฟ)</h3>'
        f'{fallback_html or "<p class=\"muted\">ไม่มีข้อมูลสำหรับกราฟ</p>"}'
        '</div>'
    )


def _cell_html(cell: Any) -> str:
    raw = str(cell)
    plain = re.sub(r"<[^>]+>", "", html_lib.unescape(raw)).strip()
    if (
        plain in {"N/A", "-"}
        or re.fullmatch(
            r"[-+]?[$€£¥]?[\d,]+(?:\.\d+)?(?:\s?(?:%|x|B|M|K|T))?",
            plain,
        )
    ):
        return f'<td class="num">{raw}</td>'
    return f"<td>{raw}</td>"


def _table(headers: list[str], rows: list[list[Any]],
           table_class: str = "") -> str:
    head = "".join(f"<th>{html_lib.escape(str(h))}</th>" for h in headers)
    class_text = table_class if table_class else "data-table"
    if not rows:
        return (
            f'<table class="{class_text} fallback-table"><thead><tr>'
            f'{head}</tr></thead><tbody><tr><td colspan="{max(1, len(headers))}">'
            'ไม่มีข้อมูล</td></tr></tbody></table>'
        )
    body = "".join(
        "<tr>" + "".join(_cell_html(cell) for cell in row) + "</tr>"
        for row in rows
    )
    return (
        f'<table class="{class_text}"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table>"
    )


def _kv_table(rows: list[tuple[str, Any]], table_class: str = "") -> str:
    return _table(["รายการ", "ข้อมูล"], [
        [html_lib.escape(str(label)), value] for label, value in rows
    ], table_class=table_class)


# ---------------------------------------------------------------------------
# SQLite data helpers
# ---------------------------------------------------------------------------

def _load_cover_metrics(conn, ticker: str, db_path: str | Path | None = None) -> dict:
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
        if db_path is not None:
            valuation = value_stock(ticker, db_path=db_path)
        else:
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
    dcf_data = {}
    dcf_fair_value = None
    sector_fair = {}
    sector_fair_value = None
    graham_scales = []
    graham_base = None
    if valuation is not None:
        try:
            dcf_data = calculate_dcf_fair_value(ticker, conn=conn)
            dcf_fair_value = dcf_data.get("fair_value")
        except Exception:
            dcf_data = {}
            dcf_fair_value = None
        try:
            sector_fair = calculate_sector_fair_value(
                ticker, conn=conn, allow_network=False
            )
            sector_fair_value = sector_fair.get("fair_value")
        except Exception:
            sector_fair = {}
            sector_fair_value = None
        try:
            graham_scales = simulate_graham_scales(
                valuation.graham_ttm_eps, valuation.graham_aaa_yield,
                valuation.price,
            )
            graham_base = next(
                (row.get("Graham Intrinsic Value ($)") for row in graham_scales
                 if row.get("growth_pct") == 8.0),
                None,
            )
        except Exception:
            graham_scales = []
            graham_base = None
        primary_fair = (
            dcf_fair_value
            if model in {"asset_light", "asset_heavy", "unclassified"}
            else sector_fair_value
        )
        try:
            zones = build_price_zones(
                ticker, valuation, base_fair_value=primary_fair,
                db_path=db_path,
            )
        except Exception:
            zones = {}
    price = valuation.price if valuation is not None else market.get("close_price_usd")
    price_date = (
        valuation.price_date if valuation is not None else market.get("price_date")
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
            (getattr(valuation, "is_bdc", False) if valuation is not None else False)
            or is_bdc_company(ticker, sic_code, sic_description)
        ),
        "market": market,
        "price": price,
        "price_date": price_date,
        "zone_label": zones.get("zone_label") or "ไม่สามารถประเมินโซนราคาได้",
        "zone_status": zones.get("status") or "UNKNOWN",
        "zones": zones,
        "valuation": valuation,
        "dcf_data": dcf_data,
        "dcf_fair_value": dcf_fair_value,
        "sector_fair": sector_fair,
        "sector_fair_value": sector_fair_value,
        "relative_method": sector_fair.get("method") or sector_fair.get("primary_method"),
        "graham_scales": graham_scales,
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


def _annual_records(conn, ticker: str) -> list[dict]:
    rows = conn.execute(
        "SELECT fiscal_year, line_item, period_end_date, statement_type, period_type,"
        " value_usd FROM canonical_financials WHERE ticker=? AND value_usd IS NOT NULL"
        " AND ((statement_type IN ('IS','CF') AND period_type='Y')"
        "      OR (statement_type='BS' AND period_type='I'))",
        (ticker.upper(),),
    ).fetchall()
    annual: dict[int, dict] = {}
    ends: dict[int, str] = {}
    item_ends: dict[tuple[int, str], str] = {}
    for raw in rows:
        row = _as_dict(raw)
        try:
            year = int(row["fiscal_year"])
        except (TypeError, ValueError):
            continue
        item = row["line_item"]
        value = _num(row.get("value_usd"))
        if value is None:
            continue
        period_end = str(row.get("period_end_date") or "")
        if period_end and (year not in ends or period_end > ends[year]):
            ends[year] = period_end
        key = (year, item)
        if item not in annual.setdefault(year, {}) or period_end >= item_ends.get(key, ""):
            annual[year][item] = value
            item_ends[key] = period_end
    records: list[dict] = []
    for year in sorted(annual):
        d = annual[year]
        rev = _num(d.get("revenue"))
        gross = _num(d.get("gross_profit"))
        op = _num(d.get("operating_income"))
        net = _num(d.get("net_income"))
        ocf = _num(d.get("ocf"))
        capex = _num(d.get("capex"))
        fcf = _num(d.get("fcf"))
        if fcf is None and ocf is not None and capex is not None:
            fcf = ocf - capex
        debt = _num(d.get("total_debt"))
        if debt is None:
            parts = [_num(d.get("short_term_debt")), _num(d.get("long_term_debt"))]
            if any(p is not None for p in parts):
                debt = sum(p for p in parts if p is not None)
        cash = _num(d.get("cash_and_equivalents"))
        equity = _num(d.get("total_equity"))
        eps = _num(d.get("eps_diluted"))
        pretax = _num(d.get("pretax_income"))
        tax_exp = _num(d.get("income_tax_expense"))
        tax_rate = None
        if pretax and pretax > 0 and tax_exp is not None:
            tax_rate = max(0.0, min(0.6, tax_exp / pretax))
        if tax_rate is None:
            tax_rate = 0.21
        nopat = op * (1 - tax_rate) if op is not None else None
        invested = None
        if debt is not None and equity is not None:
            invested = debt + equity - (cash or 0.0)
        roic = (nopat / invested * 100.0) if (
            nopat is not None and invested and invested > 0
        ) else None
        roe = (net / equity * 100.0) if (
            net is not None and equity and equity > 0
        ) else None
        dividends = _num(d.get("dividends_paid"))
        buybacks = _num(d.get("buybacks"))
        records.append({
            "year": year,
            "period_end": ends.get(year, "N/A"),
            "revenue": rev,
            "gross_profit": gross,
            "operating_income": op,
            "net_income": net,
            "eps_diluted": eps,
            "shares_diluted": _num(d.get("shares_diluted_wa")),
            "ocf": ocf,
            "capex": capex,
            "fcf": fcf,
            "total_debt": debt,
            "cash": cash,
            "equity": equity,
            "dividends_paid": dividends,
            "buybacks": buybacks,
            "gross_margin": (gross / rev * 100.0) if rev and gross is not None else None,
            "operating_margin": (op / rev * 100.0) if rev and op is not None else None,
            "net_margin": (net / rev * 100.0) if rev and net is not None else None,
            "roe": roe,
            "roic": roic,
            "effective_tax_rate": tax_rate,
        })
    return records


def _quarter_records(conn, ticker: str) -> list[dict]:
    rows = conn.execute(
        "SELECT fiscal_year, fiscal_period, line_item, period_end_date, value_usd"
        " FROM canonical_financials WHERE ticker=? AND value_usd IS NOT NULL"
        " AND period_type='Q' AND statement_type IN ('IS','CF')",
        (ticker.upper(),),
    ).fetchall()
    periods: dict[str, dict] = {}
    for raw in rows:
        row = _as_dict(raw)
        end = str(row.get("period_end_date") or "")
        if not end:
            continue
        item = row["line_item"]
        val = _num(row.get("value_usd"))
        if val is None:
            continue
        d = periods.setdefault(end, {
            "period_end": end,
            "fiscal_year": row.get("fiscal_year"),
            "fiscal_period": row.get("fiscal_period"),
        })
        d[item] = val
    result = []
    for end in sorted(periods, reverse=True)[:8]:
        d = periods[end]
        ocf = _num(d.get("ocf"))
        capex = _num(d.get("capex"))
        fcf = _num(d.get("fcf"))
        if fcf is None and ocf is not None and capex is not None:
            fcf = ocf - capex
        d["fcf"] = fcf
        result.append(d)
    return result


def _latest_segment_data(conn, ticker: str) -> tuple[list[dict], list[tuple[str, list[dict]]]]:
    rows = conn.execute(
        "SELECT fiscal_year, period_end, period_type, dimension_type,"
        " segment_name, revenue, operating_income, segment_da"
        " FROM revenue_segments WHERE ticker=? AND revenue IS NOT NULL"
        " ORDER BY fiscal_year DESC, period_end DESC, revenue DESC",
        (ticker.upper(),),
    ).fetchall()
    all_rows = [_as_dict(r) for r in rows]
    if not all_rows:
        return [], []
    latest_year = all_rows[0].get("fiscal_year")
    latest_period = all_rows[0].get("period_end")
    latest = [
        r for r in all_rows
        if r.get("fiscal_year") == latest_year and r.get("period_end") == latest_period
    ]
    by_dimension: dict[str, list[dict]] = {}
    for row in latest:
        by_dimension.setdefault(str(row.get("dimension_type") or "OTHER"), []).append(row)
    ordered = sorted(
        by_dimension.items(),
        key=lambda item: sum(_num(r.get("revenue")) or 0 for r in item[1]),
        reverse=True,
    )
    return latest, ordered


def _latest_kpis(conn, ticker: str) -> list[dict]:
    rows = conn.execute(
        "SELECT segment_name, kpi_name, unit, period_label, kpi_value, source_note"
        " FROM segment_kpis WHERE ticker=? ORDER BY id DESC LIMIT 24",
        (ticker.upper(),),
    ).fetchall()
    return [_as_dict(r) for r in rows]


def _recent_sec_8k(conn, ticker: str) -> list[dict]:
    rows = conn.execute(
        "SELECT form_type, filed_date, period_end_date, accession_number, source_url"
        " FROM sec_filings WHERE ticker=? AND form_type LIKE '8-K%'"
        " ORDER BY filed_date DESC, filing_id DESC LIMIT 12",
        (ticker.upper(),),
    ).fetchall()
    if not rows:
        rows = conn.execute(
            "SELECT form_type, filed_date, period_end_date, accession_number, source_url"
            " FROM sec_filings WHERE ticker=?"
            " ORDER BY filed_date DESC, filing_id DESC LIMIT 12",
            (ticker.upper(),),
        ).fetchall()
    return [_as_dict(r) for r in rows]


def _payout_rows(conn, ticker: str, cover: dict) -> list[dict]:
    records = _annual_records(conn, ticker)
    model = cover.get("capital_model") or "unclassified"
    rows = []
    for rec in reversed(records):
        try:
            ratios = payout_ratios(
                rec.get("dividends_paid"), rec.get("buybacks"),
                rec.get("net_income"), rec.get("fcf"), model,
            )
        except Exception:
            net = _num(rec.get("net_income"))
            fcf = _num(rec.get("fcf"))
            div = abs(_num(rec.get("dividends_paid")) or 0.0)
            buy = abs(_num(rec.get("buybacks")) or 0.0)
            ratios = {
                "net_income_payout_pct": (div / net * 100) if net and net > 0 else None,
                "fcf_payout_pct": (div / fcf * 100) if fcf and fcf > 0 else None,
                "total_shareholder_payout_fcf_pct": ((div + buy) / fcf * 100) if fcf and fcf > 0 else None,
            }
        rows.append({
            "year": rec["year"],
            "net_income_payout_pct": ratios.get("net_income_payout_pct"),
            "fcf_payout_pct": ratios.get("fcf_payout_pct"),
            "total_shareholder_payout_fcf_pct": ratios.get("total_shareholder_payout_fcf_pct"),
        })
    return rows


def _badge_class(status: str) -> str:
    status_text = str(status or "").upper()
    if status_text in {"BUY", "IN_BUY_ZONE"}:
        return "badge-green"
    if status_text in {"EXPENSIVE"}:
        return "badge-red"
    if status_text in {"FAIR", "WATCHING"}:
        return "badge-amber"
    return "badge-slate"


# ---------------------------------------------------------------------------
# Markdown / HTML helpers
# ---------------------------------------------------------------------------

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
    quality_score = getattr(kval, "quality_score_pct", None) if kval is not None else None
    valuation_score = getattr(kval, "valuation_score_pct", None) if kval is not None else None
    quality_verdict = getattr(kval, "quality_verdict", None) if kval is not None else None
    valuation_verdict = getattr(kval, "valuation_verdict", None) if kval is not None else None
    trailing_pe = kval.trailing_pe if kval is not None else None
    pb_ratio = kval.pb_ratio if kval is not None else None
    roe_pct = kval.roe_pct if kval is not None else None
    dcf_value = cover.get("dcf_fair_value") or getattr(kval, "dcf_value", None)
    relative_value = cover.get("sector_fair_value")
    if relative_value is None and kval is not None:
        relative_value = kval.ddm_value if hasattr(kval, "ddm_value") else None
    graham_value = cover.get("graham_base")
    if graham_value is None and kval is not None:
        graham_value = kval.graham_value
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
      <div class="kpi-grid landscape-grid">{kpi_html}</div>
    </section>"""


# ---------------------------------------------------------------------------
# Section renderers (matching the 6 core web tabs)
# ---------------------------------------------------------------------------

def _fair_value_series(cover: dict) -> tuple[list[str], list[float]]:
    labels = ["Price", "DCF", "Relative/DDM", "Graham", "Target Buy"]
    zones = cover.get("zones") or {}
    values = [
        _num(cover.get("price")),
        _num(cover.get("dcf_fair_value")),
        _num(cover.get("sector_fair_value")),
        _num(cover.get("graham_base")),
        _num(zones.get("buy_zone_max")),
    ]
    out_labels, out_values = [], []
    for label, value in zip(labels, values):
        if value is not None:
            out_labels.append(label)
            out_values.append(value)
    return out_labels, out_values


def _render_overview(conn, ticker: str, cover: dict) -> str:
    valuation = cover.get("valuation")
    market = cover.get("market") or {}
    zones = cover.get("zones") or {}
    company = cover.get("company") or {}
    badges_rows = [
        ("Ticker", html_lib.escape(cover["ticker"])),
        ("Company Name", html_lib.escape(str(cover.get("company_name") or "N/A"))),
        ("Security Type", html_lib.escape(str(company.get("security_type") or "N/A"))),
        ("Reporting Currency", html_lib.escape(str(company.get("reporting_currency") or "N/A"))),
        ("ADR Ratio", html_lib.escape(f"{float(company.get('adr_ratio') or 1):g}")),
        ("Capital Model", html_lib.escape(str(cover.get("capital_model_label") or "N/A"))),
        ("Sector / Industry", html_lib.escape(str(cover.get("sector_industry") or "N/A"))),
        ("Fiscal Year End", html_lib.escape(str(company.get("fiscal_year_end") or "N/A"))),
    ]
    valuation_rows = [
        ("Current Market Price", _fmt_money(cover.get("price"))),
        ("Price Date", html_lib.escape(str(cover.get("price_date") or "N/A"))),
        ("Price Zone", html_lib.escape(str(cover.get("zone_label") or "N/A"))),
        ("Trailing P/E", _fmt_ratio(getattr(valuation, "trailing_pe", None) if valuation else None)),
        ("Forward P/E", _fmt_ratio(getattr(valuation, "forward_pe", None) if valuation else None)),
        ("EV/EBITDA", _fmt_ratio(getattr(valuation, "ev_to_ebitda", None) if valuation else None)),
        ("P/B", _fmt_ratio(getattr(valuation, "pb_ratio", None) if valuation else None)),
        ("P/S", _fmt_ratio(getattr(valuation, "ps_ratio", None) if valuation else None)),
        ("P/FCF", _fmt_ratio(getattr(valuation, "p_fcf", None) if valuation else None)),
        ("ROE (%)", _fmt_pct(getattr(valuation, "roe_pct", None) if valuation else None)),
        ("ROIC (%)", _fmt_pct(getattr(valuation, "roic_pct", None) if valuation else None)),
        ("D/E Ratio", _fmt_ratio(getattr(valuation, "de_ratio", None) if valuation else None)),
        ("ROIIC 3Y (%)", _fmt_pct(getattr(valuation, "roiic_3y_pct", None) if valuation else None)),
        ("ROIIC 5Y (%)", _fmt_pct(getattr(valuation, "roiic_5y_pct", None) if valuation else None)),
        ("FCF Yield (%)", _fmt_pct(getattr(valuation, "fcf_yield_pct", None) if valuation else None)),
        ("FCF Margin (%)", _fmt_pct(getattr(valuation, "fcf_margin_pct", None) if valuation else None)),
        ("Enterprise Value", _fmt_money(getattr(valuation, "enterprise_value", None) if valuation else None)),
        ("Dividend Yield (%)", _fmt_pct(getattr(valuation, "dividend_yield_pct", market.get("yahoo_dividend_yield_pct")) if valuation else market.get("yahoo_dividend_yield_pct"))),
        ("Cash Conversion Cycle (วัน)", _fmt_ratio(getattr(valuation, "ccc_days", None) if valuation else None)),
        ("DSO (วัน)", _fmt_ratio(getattr(valuation, "dso_days", None) if valuation else None)),
        ("DIO (วัน)", _fmt_ratio(getattr(valuation, "dio_days", None) if valuation else None)),
        ("DPO (วัน)", _fmt_ratio(getattr(valuation, "dpo_days", None) if valuation else None)),
        ("SBC % of Revenue", _fmt_pct(getattr(valuation, "sbc_pct_revenue", None) if valuation else None)),
        ("DCF Fair Value", _fmt_money(cover.get("dcf_fair_value") or getattr(valuation, "dcf_value", None) if valuation else cover.get("dcf_fair_value"))),
        ("Relative / DDM Fair Value", _fmt_money(cover.get("sector_fair_value"))),
        ("Benjamin Graham Fair Value", _fmt_money(cover.get("graham_base"))),
        ("Base Fair Value", _fmt_money(zones.get("base_fair_value"))),
        ("Buy Zone Max", _fmt_money(zones.get("buy_zone_max"))),
        ("Fair Zone Max", _fmt_money(zones.get("fair_zone_max"))),
    ]
    technical_rows = [
        ("Technical As-Of Date", html_lib.escape(str(market.get("tech_as_of_date") or market.get("price_date") or "N/A"))),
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
        ("Candlestick Summary", html_lib.escape(str(market.get("candle_summary") or "N/A"))),
    ]
    snapshot_rows = [
        ("Market Cap (Yahoo)", _fmt_money(market.get("market_cap_usd"))),
        ("Beta (Yahoo)", _fmt_ratio(market.get("beta"))),
        ("Forward EPS (USD)", _fmt_money(market.get("forward_eps_usd"))),
        ("Growth Estimate (Yahoo)", _fmt_pct(market.get("growth_estimate"))),
        ("Earnings Date", html_lib.escape(str(market.get("earnings_date") or "N/A"))),
        ("Shares Outstanding", _fmt_money_plain(market.get("shares_outstanding"))),
        ("Dividend Yield (Yahoo)", _fmt_pct(market.get("yahoo_dividend_yield_pct"))),
        ("Dividend Rate (Yahoo)", _fmt_money(market.get("yahoo_dividend_rate"))),
        ("5Y Avg Yield (Yahoo)", _fmt_pct(market.get("yahoo_five_year_avg_yield_pct"))),
        ("Ex-Dividend Date (Yahoo)", html_lib.escape(str(market.get("yahoo_ex_dividend_date") or "N/A"))),
        ("Market Data Source", html_lib.escape(str(market.get("source") or "N/A"))),
        ("Fetch Status", html_lib.escape(str(market.get("fetch_status") or "N/A"))),
        ("Quality Notes", html_lib.escape(str(market.get("quality_notes") or "N/A"))),
    ]
    payout_rows = _payout_rows(conn, ticker, cover)
    dividend_rows_db = conn.execute(
        "SELECT ex_date, fiscal_year, amount, currency, yield_on_ex_date_pct"
        " FROM dividend_history WHERE ticker=? ORDER BY ex_date DESC LIMIT 8",
        (ticker.upper(),),
    ).fetchall()
    payout_table = _table(
        ["Period", "Net Income Payout (%)", "FCF Payout (%)",
         "Total Shareholder Payout / FCF (%)"],
        [
            [f"FY{int(r['year'])}", _fmt_pct(r["net_income_payout_pct"]),
             _fmt_pct(r["fcf_payout_pct"]),
             _fmt_pct(r["total_shareholder_payout_fcf_pct"])]
            for r in reversed(payout_rows)
        ],
        table_class="wide-table",
    )
    dividend_table = _table(
        ["Ex-Date", "Fiscal Year", "Amount", "Currency", "Yield %"],
        [
            [html_lib.escape(str(_as_dict(r).get("ex_date") or "N/A")),
             html_lib.escape(str(_as_dict(r).get("fiscal_year") or "N/A")),
             _fmt_ratio(_as_dict(r).get("amount")),
             html_lib.escape(str(_as_dict(r).get("currency") or "N/A")),
             _fmt_pct(_as_dict(r).get("yield_on_ex_date_pct"))]
            for r in dividend_rows_db
        ],
        table_class="wide-table",
    )
    labels, values = _fair_value_series(cover)
    overview_uri = _bar_chart(
        "Overview — Price vs Fair Value Snapshot", labels,
        [("USD / Share", values, "#2563eb")],
    ) if labels else None
    overview_fallback = _kv_table([
        ("Current Price", _fmt_money(cover.get("price"))),
        ("DCF Fair Value", _fmt_money(cover.get("dcf_fair_value"))),
        ("Relative / DDM Fair Value", _fmt_money(cover.get("sector_fair_value"))),
        ("Benjamin Graham Fair Value", _fmt_money(cover.get("graham_base"))),
        ("Target Buy", _fmt_money(zones.get("buy_zone_max"))),
    ])
    overview_kpis = [
        ("Current Price", _fmt_money(cover.get("price"))),
        ("Market Cap", _fmt_money(market.get("market_cap_usd"))),
        ("Trailing P/E", _fmt_ratio(getattr(valuation, "trailing_pe", None) if valuation else None)),
        ("ROE (%)", _fmt_pct(getattr(valuation, "roe_pct", None) if valuation else None)),
        ("DCF Fair Value", _fmt_money(cover.get("dcf_fair_value"))),
        ("Relative / DDM Fair Value", _fmt_money(cover.get("sector_fair_value"))),
        ("Dividend Yield (%)", _fmt_pct(market.get("yahoo_dividend_yield_pct"))),
        ("Price Zone", html_lib.escape(str(cover.get("zone_label") or "N/A"))),
    ]
    overview_kpi_html = "".join(
        '<div class="kpi-item">'
        f'<div class="kpi-label">{html_lib.escape(label)}</div>'
        f'<div class="kpi-value">{value}</div>'
        '</div>'
        for label, value in overview_kpis
    )
    return f"""
    <section class="card report-section" id="section-overview" data-section="overview">
      <h2>Overview</h2>
      <div class="kpi-grid landscape-grid">{overview_kpi_html}</div>
      <h3>Company & Capital Model</h3>
      {_kv_table(badges_rows)}
      <h3>Valuation Summary</h3>
      {_kv_table(valuation_rows)}
      <h3>Yahoo Market Snapshot (Display-Only)</h3>
      {_kv_table(snapshot_rows)}
      <h3>Technical Snapshot (Yahoo Finance — Display-Only)</h3>
      {_kv_table(technical_rows)}
      <h3>Dividends & Payout</h3>
      {payout_table}
      {dividend_table}
      <h3>Overview Chart</h3>
      {_chart_card("Overview — Price vs Fair Value Snapshot", overview_uri, overview_fallback)}
    </section>"""


GAAP_NET_INCOME_BRIDGE_ITEMS_PDF = (
    ("net_investment_other_non_op", "Net Investment / Other Non-Operating"),
    ("net_income_continuing_ops", "Net Income from Continuing Operations"),
    ("discontinued_operations", "Discontinued Operations"),
    ("non_controlling_interest", "Non-Controlling Interest"),
    ("preferred_stock_distribution", "Preferred Stock Distribution"),
)


def _net_income_bridge_table(conn, ticker: str) -> str:
    item_keys = [key for key, _label in GAAP_NET_INCOME_BRIDGE_ITEMS_PDF]
    query_keys = [*item_keys, "net_income"]
    placeholders = ",".join("?" for _ in query_keys)
    rows = [dict(row) for row in conn.execute(
        "SELECT period_end_date, line_item, value_usd, fiscal_year, period_type"
        " FROM canonical_financials WHERE ticker=? AND statement_type='IS'"
        f" AND line_item IN ({placeholders}) AND value_usd IS NOT NULL"
        " AND period_type='Y' ORDER BY period_end_date ASC",
        (ticker.upper(), *query_keys),
    ).fetchall()]
    periods: dict[str, str] = {}
    lookup: dict[tuple[str, str], float] = {}
    for row in rows:
        period_end = str(row.get("period_end_date") or "")
        if not period_end:
            continue
        fiscal_year = _pdf_int(row.get("fiscal_year"))
        periods.setdefault(
            period_end,
            f"FY{fiscal_year}" if fiscal_year is not None else period_end,
        )
        value = _num(row.get("value_usd"))
        if value is not None and str(row.get("line_item")) in item_keys:
            lookup[(str(row.get("line_item")), period_end)] = value
    if not periods:
        return (
            '<p class="muted">ยังไม่มีข้อมูลรายการประกอบกำไรสุทธิจาก SEC XBRL '
            '(N/A — ไม่ได้เปิดเผยข้อมูลใน XBRL)</p>'
        )
    ordered_periods = sorted(periods)
    headers = ["Line Item"] + [periods[period] for period in ordered_periods]
    table_rows = []
    for item_key, label in GAAP_NET_INCOME_BRIDGE_ITEMS_PDF:
        row_cells = [html_lib.escape(label)]
        for period_end in ordered_periods:
            value = lookup.get((item_key, period_end))
            row_cells.append(
                "N/A" if value is None else _fmt_money_plain(value)
            )
        table_rows.append(row_cells)
    return _table(headers, table_rows, table_class="wide-table")


def _render_financials(conn, ticker: str, cover: dict) -> str:
    records = _annual_records(conn, ticker)
    table_rows = []
    for rec in reversed(records):
        def margin(val, rev=rec["revenue"]):
            if val is None:
                return "N/A"
            base = f"{_fmt_money_plain(val)}"
            if rev and rev > 0:
                base += f" ({_fmt_pct(val / rev * 100.0)})"
            return base
        table_rows.append([
            f"FY{int(rec['year'])}",
            html_lib.escape(str(rec["period_end"])),
            _fmt_money_plain(rec["revenue"]),
            margin(rec.get("gross_profit")),
            margin(rec.get("operating_income")),
            margin(rec.get("net_income")),
            _fmt_ratio(rec.get("eps_diluted")),
            _fmt_money_plain(rec.get("ocf")),
            _fmt_money_plain(rec.get("capex")),
            _fmt_money_plain(rec.get("fcf")),
            _fmt_money_plain(rec.get("total_debt")),
            _fmt_money_plain(rec.get("cash")),
            _fmt_money_plain(rec.get("equity")),
            _fmt_pct(rec.get("roic")),
            _fmt_pct(rec.get("roe")),
            _fmt_money_plain(rec.get("shares_diluted")),
            _fmt_money_plain(rec.get("buybacks")),
        ])
    annual_table = _table(
        ["Fiscal Year", "Period End", "Revenue", "Gross Profit & Margin %",
         "Operating Income & Margin %", "Net Income & Margin %", "Diluted EPS",
         "Operating Cash Flow (CFO)", "Capex", "Real FCF", "Total Debt",
         "Cash & Equivalents", "Total Stockholders' Equity", "ROIC (%)", "ROE (%)",
         "Diluted Shares", "Share Buybacks"],
        table_rows,
        table_class="wide-table",
    )
    quarters = _quarter_records(conn, ticker)
    quarter_table = _table(
        ["Quarter End", "Fiscal Year", "Period", "Revenue", "Net Income",
         "CFO", "Capex", "Real FCF"],
        [
            [html_lib.escape(str(q.get("period_end") or "N/A")),
             html_lib.escape(str(q.get("fiscal_year") or "N/A")),
             html_lib.escape(str(q.get("fiscal_period") or "N/A")),
             _fmt_money_plain(q.get("revenue")),
             _fmt_money_plain(q.get("net_income")),
             _fmt_money_plain(q.get("ocf")),
             _fmt_money_plain(q.get("capex")),
             _fmt_money_plain(q.get("fcf"))]
            for q in quarters
        ],
        table_class="wide-table",
    )
    if not records:
        charts_html = _chart_card("Revenue & Net Income", None,
                                  '<p class="muted">ไม่มีข้อมูลงบการเงินรายปี</p>')
    else:
        years = [f"FY{int(r['year'])}" for r in records]
        rev_net_uri = _bar_chart(
            "Revenue & Net Income (USD)",
            years,
            [("Revenue", [r["revenue"] for r in records], "#2563eb"),
             ("Net Income", [r["net_income"] for r in records], "#22c55e")],
        )
        rev_net_fallback = _table(
            ["Year", "Revenue", "Net Income"],
            [[f"FY{int(r['year'])}", _fmt_money_plain(r["revenue"]),
              _fmt_money_plain(r["net_income"])] for r in records],
        )
        margin_uri = _line_chart(
            "Margin Trends (%)",
            years,
            [("Gross Margin %", [r["gross_margin"] for r in records], "#0ea5e9"),
             ("Operating Margin %", [r["operating_margin"] for r in records], "#f59e0b"),
             ("Net Margin %", [r["net_margin"] for r in records], "#22c55e")],
            percent=True,
        )
        margin_fallback = _table(
            ["Year", "Gross Margin %", "Operating Margin %", "Net Margin %"],
            [[f"FY{int(r['year'])}", _fmt_pct(r["gross_margin"]),
              _fmt_pct(r["operating_margin"]), _fmt_pct(r["net_margin"])]
             for r in records],
        )
        cashflow_uri = _bar_chart(
            "Cash Flow: CFO / Capex / Real FCF (USD)",
            years,
            [("CFO", [r["ocf"] for r in records], "#2563eb"),
             ("Capex", [r["capex"] for r in records], "#ef4444"),
             ("Real FCF", [r["fcf"] for r in records], "#22c55e")],
        )
        cashflow_fallback = _table(
            ["Year", "CFO", "Capex", "Real FCF"],
            [[f"FY{int(r['year'])}", _fmt_money_plain(r["ocf"]),
              _fmt_money_plain(r["capex"]), _fmt_money_plain(r["fcf"])]
             for r in records],
        )
        bs_uri = _bar_chart(
            "Balance Sheet: Cash / Total Debt / Equity (USD)",
            years,
            [("Cash", [r["cash"] for r in records], "#0ea5e9"),
             ("Total Debt", [r["total_debt"] for r in records], "#ef4444"),
             ("Equity", [r["equity"] for r in records], "#8b5cf6")],
        )
        bs_fallback = _table(
            ["Year", "Cash", "Total Debt", "Equity"],
            [[f"FY{int(r['year'])}", _fmt_money_plain(r["cash"]),
              _fmt_money_plain(r["total_debt"]), _fmt_money_plain(r["equity"])]
             for r in records],
        )
        charts_html = "".join([
            _chart_card("Revenue & Net Income (USD)", rev_net_uri, rev_net_fallback),
            _chart_card("Margin Trends (%)", margin_uri, margin_fallback),
            _chart_card("Cash Flow: CFO / Capex / Real FCF (USD)", cashflow_uri, cashflow_fallback),
            _chart_card("Balance Sheet: Cash / Total Debt / Equity (USD)", bs_uri, bs_fallback),
        ])
    return f"""
    <section class="card report-section" id="section-financials" data-section="financials">
      <h2>งบการเงิน</h2>
      <h3>งบการเงินรายปี (Annual, Multi-Year, USD)</h3>
      {annual_table}
      <h3>รายการประกอบกำไรสุทธิ (GAAP Net Income Bridge)</h3>
      {_net_income_bridge_table(conn, ticker)}
      <h3>Cash Flow / FCF / Debt & Margins</h3>
      {charts_html}
      <h3>งบรายไตรมาส (Quarterly, Unaudited)</h3>
      {quarter_table}
    </section>"""


def _pdf_date(value: Any) -> date | None:
    if value is None:
        return None
    try:
        return datetime.fromisoformat(str(value)[:10]).date()
    except Exception:
        return None


def _pdf_int(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _pdf_rpo_period_label(row: dict) -> str:
    fiscal_period = str(row.get("fiscal_period") or "").strip().upper()
    fiscal_year = _pdf_int(row.get("fiscal_year"))
    if fiscal_period.startswith("Q") and fiscal_year:
        return f"{fiscal_period} {fiscal_year}"
    if fiscal_period in ("FY", "Y", "") and fiscal_year:
        return f"FY{fiscal_year}"
    if fiscal_year:
        return f"{fiscal_period} {fiscal_year}".strip()
    return str(row.get("period_end_date") or "N/A")


def _load_rpo_backlog_pdf_data(conn, ticker: str) -> dict:
    ticker = ticker.upper()
    canonical_rows = [dict(row) for row in conn.execute(
        "SELECT line_item, period_end_date, period_type, fiscal_year,"
        " fiscal_period, value_usd, reporting_currency, source_tag"
        " FROM canonical_financials WHERE ticker=?"
        " AND line_item IN ('rpo','backlog') AND value_usd IS NOT NULL"
        " ORDER BY period_end_date ASC",
        (ticker,),
    ).fetchall()]
    revenue_rows = [dict(row) for row in conn.execute(
        "SELECT fiscal_year, period_end_date, value_usd"
        " FROM canonical_financials WHERE ticker=? AND statement_type='IS'"
        " AND line_item='revenue' AND period_type='Y' AND value_usd IS NOT NULL"
        " ORDER BY fiscal_year ASC, period_end_date ASC",
        (ticker,),
    ).fetchall()]
    segment_kpis = [dict(row) for row in conn.execute(
        "SELECT * FROM segment_kpis WHERE ticker=? ORDER BY id", (ticker,)
    ).fetchall()]
    fx_rates = load_kpi_fx_map(conn, ticker)
    revenue_by_year: dict[int, float] = {}
    for row in revenue_rows:
        fy = _pdf_int(row.get("fiscal_year"))
        value = _num(row.get("value_usd"))
        if fy is not None and value is not None:
            revenue_by_year[fy] = value
    latest_revenue = revenue_by_year.get(max(revenue_by_year)) if revenue_by_year else None
    if latest_revenue is None and revenue_rows:
        latest_revenue = _num(revenue_rows[-1].get("value_usd"))
    rows = [dict(row) for row in canonical_rows]
    canonical_keys = {
        (str(row.get("line_item")), str(row.get("period_end_date") or "")[:10])
        for row in rows
    }
    for seg in segment_kpis:
        source_note = str(seg.get("source_note") or "")
        metric_key = classify_rpo_backlog_kpi(str(seg.get("kpi_name") or ""), source_note)
        if metric_key is None:
            continue
        end_match = re.search(r"period_end=(\d{4}-\d{2}-\d{2})", source_note)
        if end_match is None:
            continue
        date_key = end_match.group(1)
        if (metric_key, date_key) in canonical_keys:
            continue
        label = str(seg.get("period_label") or "").strip()
        year_match = re.search(r"(20\d{2})", label)
        fiscal_year = int(year_match.group(1)) if year_match else None
        if label.upper().startswith("Q"):
            fiscal_period = label.upper().split()[0]
        elif label.upper().startswith("FY"):
            fiscal_period = "FY"
        else:
            fiscal_period = ""
        converted, _unit = convert_operational_kpi_value(
            seg.get("kpi_value"), seg.get("unit"),
            row=seg, fx_rates=fx_rates,
            period_end=date_key, fiscal_year=fiscal_year, period_label=label,
        )
        if converted is None:
            continue
        if "AUTO_SEC:" in source_note:
            tag = source_note.split("AUTO_SEC:", 1)[1].split("|", 1)[0].strip()
            source_tag = tag.split(":")[-1]
        else:
            source_tag = str(seg.get("kpi_name") or "KPI").replace(" ", "")
        rows.append({
            "line_item": metric_key, "period_end_date": date_key,
            "period_type": "I", "fiscal_year": fiscal_year,
            "fiscal_period": fiscal_period, "value_usd": converted,
            "reporting_currency": "USD", "source_tag": source_tag,
            "source": "segment_kpis",
        })
        canonical_keys.add((metric_key, date_key))
    rows.sort(key=lambda item: str(item.get("period_end_date") or ""))

    metrics: dict[str, dict] = {}
    clean_rows: list[dict] = []
    for metric_key in ("rpo", "backlog"):
        by_period: dict[str, dict] = {}
        for row in rows:
            if row.get("line_item") != metric_key:
                continue
            date_key = str(row.get("period_end_date") or "")
            if date_key:
                by_period[date_key] = row
        ordered = sorted(by_period.values(), key=lambda item: str(item.get("period_end_date") or ""))
        clean_rows.extend(ordered)
        if not ordered:
            metrics[metric_key] = {
                "value": None, "yoy": None, "ratio": None, "history": [],
            }
            continue
        latest = ordered[-1]
        value = _num(latest.get("value_usd"))
        fiscal_year = _pdf_int(latest.get("fiscal_year"))
        fiscal_period = str(latest.get("fiscal_period") or "").strip().upper()
        period_type = str(latest.get("period_type") or "").strip().upper()
        prior = None
        if fiscal_year is not None:
            prior = next((row for row in ordered
                          if _pdf_int(row.get("fiscal_year")) == fiscal_year - 1
                          and str(row.get("fiscal_period") or "").strip().upper() == fiscal_period
                          and row is not latest), None)
            if prior is None:
                prior = next((row for row in ordered
                              if _pdf_int(row.get("fiscal_year")) == fiscal_year - 1
                              and str(row.get("period_type") or "").strip().upper() == period_type
                              and row is not latest), None)
        if prior is None:
            latest_date = _pdf_date(latest.get("period_end_date"))
            if latest_date is not None:
                candidates = []
                for row in ordered:
                    if row is latest:
                        continue
                    row_date = _pdf_date(row.get("period_end_date"))
                    if row_date is None:
                        continue
                    diff_days = (latest_date - row_date).days
                    if 300 <= diff_days <= 430:
                        candidates.append(row)
                if candidates:
                    prior = candidates[-1]
        prior_value = _num(prior.get("value_usd")) if prior else None
        yoy = (
            (value - prior_value) / abs(prior_value) * 100.0
            if value is not None and prior_value not in (None, 0)
            else None
        )
        annual_revenue = (
            revenue_by_year.get(fiscal_year, latest_revenue)
            if fiscal_year is not None else latest_revenue
        )
        ratio = (
            value / annual_revenue
            if value is not None and annual_revenue not in (None, 0)
            else None
        )
        metrics[metric_key] = {
            "value": value, "yoy": yoy, "ratio": ratio,
            "annual_revenue": annual_revenue, "history": ordered,
        }
    return {"rows": clean_rows, "metrics": metrics}


def _render_rpo_backlog_lines(conn, ticker: str) -> str:
    data = _load_rpo_backlog_pdf_data(conn, ticker)
    metrics = data.get("metrics") or {}
    blocks = []
    for metric_key, label_text, ratio_label in (
        ("rpo", KPI_RPO_LABEL, "RPO / Annual Revenue (x)"),
        ("backlog", KPI_BACKLOG_LABEL, "Backlog / Annual Revenue (x)"),
    ):
        info = metrics.get(metric_key) or {}
        if info.get("value") is None:
            cells = ["N/A — ไม่ได้เปิดเผยข้อมูลใน XBRL", "N/A", "N/A"]
        else:
            cells = [
                _fmt_money(info.get("value")), _fmt_pct(info.get("yoy")),
                _fmt_ratio(info.get("ratio")),
            ]
        blocks.append(_table(
            ["Line", "Latest ($)", "YoY Growth (%)", ratio_label],
            [[label_text, cells[0], cells[1], cells[2]]],
            table_class="wide-table",
        ))
    return (
        '<h4>RPO & Order Backlog (USD)</h4>'
        '<p class="muted">Coverage Ratio: RPO / Annual Revenue (x) · '
        'Backlog / Annual Revenue (x)</p>'
        f'{"".join(blocks)}'
    )


def _render_rpo_backlog_chart(conn, ticker: str) -> str:
    data = _load_rpo_backlog_pdf_data(conn, ticker)
    rows_sorted = sorted(
        data.get("rows") or [],
        key=lambda item: str(item.get("period_end_date") or ""),
    )
    if not rows_sorted:
        return (
            '<div class="card rpo-backlog-empty">'
            '<p class="muted">ไม่พบข้อมูล RPO และ Backlog ใน XBRL '
            '(ไม่ได้เปิดเผยข้อมูล) — ไม่มีกราฟประวัติให้แสดง</p></div>'
        )
    all_dates = sorted({str(row.get("period_end_date") or "") for row in rows_sorted})
    date_to_label = {}
    for row in rows_sorted:
        date_key = str(row.get("period_end_date") or "")
        if date_key:
            date_to_label[date_key] = _pdf_rpo_period_label(row)
    x_labels = [date_to_label.get(date_key, date_key) for date_key in all_dates]
    series = []
    for metric_key, display_name, color in (
        ("rpo", "RPO (ASC 606)", "#2563eb"),
        ("backlog", "Order Backlog", "#f59e0b"),
    ):
        series_by_date = {
            str(row.get("period_end_date") or ""): _num(row.get("value_usd"))
            for row in rows_sorted if row.get("line_item") == metric_key
        }
        if not any(value is not None for value in series_by_date.values()):
            continue
        series.append((
            display_name,
            [series_by_date.get(date_key) for date_key in all_dates],
            color,
        ))
    chart_uri = _line_chart("กราฟ RPO / Backlog ย้อนหลัง", x_labels, series) if series else None
    fallback = _table(
        ["Period", "RPO (USD)", "Backlog (USD)"],
        [
            [
                html_lib.escape(date_to_label.get(date_key, date_key)),
                _fmt_money(next(
                    (_num(row.get("value_usd")) for row in rows_sorted
                     if row.get("line_item") == "rpo"
                     and str(row.get("period_end_date") or "") == date_key), None
                )),
                _fmt_money(next(
                    (_num(row.get("value_usd")) for row in rows_sorted
                     if row.get("line_item") == "backlog"
                     and str(row.get("period_end_date") or "") == date_key), None
                )),
            ]
            for date_key in all_dates
        ],
        table_class="wide-table",
    )
    return _chart_card("กราฟ RPO / Backlog ย้อนหลัง", chart_uri, fallback)


def _render_revenue_margins(conn, ticker: str, cover: dict) -> str:
    latest_segments, by_dimension = _latest_segment_data(conn, ticker)
    segment_tables = []
    for dimension, rows in by_dimension:
        segment_tables.append(f"<h3>Revenue Mix — {html_lib.escape(dimension)}</h3>")
        segment_tables.append(_table(
            ["Fiscal Year", "Period End", "Segment", "Revenue",
             "Operating Income", "Segment D&A"],
            [
                [html_lib.escape(str(r.get("fiscal_year") or "N/A")),
                 html_lib.escape(str(r.get("period_end") or "N/A")),
                 html_lib.escape(str(r.get("segment_name") or "N/A")),
                 _fmt_money_plain(r.get("revenue")),
                 _fmt_money_plain(r.get("operating_income")),
                 _fmt_money_plain(r.get("segment_da"))]
                for r in rows
            ],
        ))
    if not segment_tables:
        segment_tables.append(
            '<p class="muted">ไม่มีข้อมูล revenue segments ใน SQLite '
            '(fallback: revenue/operating income งบการเงินรวม)</p>'
        )
    records = _annual_records(conn, ticker)
    margin_table = _table(
        ["Year", "Revenue", "Gross Margin %", "Operating Margin %", "Net Margin %"],
        [
            [f"FY{int(r['year'])}", _fmt_money_plain(r["revenue"]),
             _fmt_pct(r["gross_margin"]), _fmt_pct(r["operating_margin"]),
             _fmt_pct(r["net_margin"])]
            for r in reversed(records)
        ],
    )
    showcase_rows = conn.execute(
        "SELECT product_name, revenue_model, linked_segment_name,"
        " manual_share_pct, description, source FROM product_showcase"
        " WHERE ticker=? ORDER BY id",
        (ticker.upper(),),
    ).fetchall()
    showcase_table = _table(
        ["Product / Service", "Revenue Model", "Linked Segment",
         "Share (%)", "Description", "Source"],
        [
            [html_lib.escape(str(_as_dict(r).get("product_name") or "N/A")),
             html_lib.escape(str(_as_dict(r).get("revenue_model") or "N/A")),
             html_lib.escape(str(_as_dict(r).get("linked_segment_name") or "N/A")),
             _fmt_pct(_as_dict(r).get("manual_share_pct")),
             html_lib.escape(str(_as_dict(r).get("description") or "N/A")),
             html_lib.escape(str(_as_dict(r).get("source") or "N/A"))]
            for r in showcase_rows
        ],
    )
    kpis = _latest_kpis(conn, ticker)
    kpi_pivot = format_operational_kpis(kpis, load_kpi_fx_map(conn, ticker))
    if kpi_pivot is None or getattr(kpi_pivot, "empty", True):
        pivot_table = '<p class="muted">ยังไม่มี Operational KPI จาก SEC สำหรับหุ้นนี้</p>'
    else:
        pivot_year_cols = [c for c in kpi_pivot.columns if str(c).startswith("FY ")]
        pivot_rows = []
        for _, prow in kpi_pivot.iterrows():
            unit_text = str(prow.get("หน่วย") or "")
            row_cells = [
                html_lib.escape(str(prow.get("ตัวชี้วัด (KPI)") or "N/A")),
                html_lib.escape(str(prow.get("กลุ่มธุรกิจ") or "N/A")),
                html_lib.escape(unit_text or "N/A"),
            ]
            for year_col in pivot_year_cols:
                val = _num(prow.get(year_col))
                if val is None:
                    cell = "N/A"
                elif unit_text.upper() == "USD":
                    cell = _fmt_money(val)
                elif unit_text == "คน":
                    cell = f"{val:,.0f}"
                else:
                    cell = _fmt_money_plain(val)
                row_cells.append(cell)
            row_cells.append(_fmt_pct(prow.get("YoY (%)")))
            pivot_rows.append(row_cells)
        pivot_table = _table(
            ["KPI", "Segment", "Unit"] + [str(c) for c in pivot_year_cols] + ["YoY (%)"],
            pivot_rows,
            table_class="wide-table",
        )
    section6_html = (
        '<h3>6. ตัวชี้วัดเชิงปริมาณรายกลุ่ม (Segment Operational KPIs)</h3>'
        f"{_render_rpo_backlog_lines(conn, ticker)}"
        '<h4>Multi-Year Operational KPI Pivot (USD)</h4>'
        f"{pivot_table}"
        f"{_render_rpo_backlog_chart(conn, ticker)}"
    )
    primary_dimension = ""
    primary_uri = None
    primary_fallback = '<p class="muted">ไม่มีข้อมูล revenue segments สำหรับกราฟ</p>'
    if by_dimension:
        primary_dimension, primary_rows = by_dimension[0]
        labels = [str(r.get("segment_name") or "N/A") for r in primary_rows]
        values = [_num(r.get("revenue")) for r in primary_rows]
        primary_uri = _donut_chart(
            f"Revenue Mix — {primary_dimension} (Latest Period)", labels, values
        )
        primary_fallback = _table(
            ["Segment", "Revenue"],
            [[html_lib.escape(label), _fmt_money_plain(value)]
             for label, value in zip(labels, values)],
        )
    margin_uri = _line_chart(
        "Margin Trends (%)",
        [f"FY{int(r['year'])}" for r in records],
        [("Gross Margin %", [r["gross_margin"] for r in records], "#0ea5e9"),
         ("Operating Margin %", [r["operating_margin"] for r in records], "#f59e0b"),
         ("Net Margin %", [r["net_margin"] for r in records], "#22c55e")],
        percent=True,
    ) if records else None
    margin_fallback = _table(
        ["Year", "Gross Margin %", "Operating Margin %", "Net Margin %"],
        [[f"FY{int(r['year'])}", _fmt_pct(r["gross_margin"]),
          _fmt_pct(r["operating_margin"]), _fmt_pct(r["net_margin"])]
         for r in records],
    )
    segment_bar_uri = None
    segment_bar_fallback = primary_fallback
    if by_dimension:
        primary_dimension, primary_rows = by_dimension[0]
        labels = [str(r.get("segment_name") or "N/A") for r in primary_rows]
        segment_bar_uri = _bar_chart(
            f"Segment Revenue — {primary_dimension} (USD)",
            labels,
            [("Revenue", [_num(r.get("revenue")) for r in primary_rows], "#2563eb")],
        )
        segment_bar_fallback = _table(
            ["Segment", "Revenue"],
            [[html_lib.escape(label), _fmt_money_plain(r.get("revenue"))]
             for label, r in zip(labels, primary_rows)],
        )
    revenue_section = "".join(segment_tables)
    return f"""
    <section class="card report-section" id="section-revenue_margins" data-section="revenue_margins">
      <h2>เจาะลึกรายได้และมาร์จิ้น</h2>
      {revenue_section}
      <h3>Revenue Mix Chart</h3>
      {_chart_card("Revenue Mix — Latest Period", primary_uri, primary_fallback)}
      {_chart_card(f"Segment Revenue — {primary_dimension or 'Segments'} (USD)", segment_bar_uri, segment_bar_fallback)}
      <h3>Margin Trends</h3>
      {margin_table}
      {_chart_card("Margin Trends (%)", margin_uri, margin_fallback)}
      <h3>Product / Service Showcase</h3>
      {showcase_table}
      {section6_html}
    </section>"""


def _render_valuation(conn, ticker: str, cover: dict) -> str:
    valuation = cover.get("valuation")
    dcf_data = cover.get("dcf_data") or {}
    audit = dcf_data.get("audit") or {}
    zones = cover.get("zones") or {}
    v = valuation
    metrics_rows = [
        ("Current Price", _fmt_money(cover.get("price"))),
        ("Trailing P/E", _fmt_ratio(getattr(v, "trailing_pe", None) if v else None)),
        ("Forward P/E", _fmt_ratio(getattr(v, "forward_pe", None) if v else None)),
        ("Trailing PEG", _fmt_ratio(getattr(v, "trailing_peg", None) if v else None)),
        ("Forward PEG", _fmt_ratio(getattr(v, "forward_peg", None) if v else None)),
        ("P/B", _fmt_ratio(getattr(v, "pb_ratio", None) if v else None)),
        ("P/S", _fmt_ratio(getattr(v, "ps_ratio", None) if v else None)),
        ("P/FCF", _fmt_ratio(getattr(v, "p_fcf", None) if v else None)),
        ("EV/EBITDA", _fmt_ratio(getattr(v, "ev_to_ebitda", None) if v else None)),
        ("ROE (%)", _fmt_pct(getattr(v, "roe_pct", None) if v else None)),
        ("ROIC (%)", _fmt_pct(getattr(v, "roic_pct", None) if v else None)),
        ("Quality Score (%)", f"{getattr(v, 'quality_score_pct'):.0f}%" if v and getattr(v, "quality_score_pct", None) is not None else "N/A"),
        ("Quality Verdict", html_lib.escape(str(getattr(v, "quality_verdict", None) or "N/A") if v else "N/A")),
        ("Valuation Score (%)", f"{getattr(v, 'valuation_score_pct'):.0f}%" if v and getattr(v, "valuation_score_pct", None) is not None else "N/A"),
        ("Valuation Verdict", html_lib.escape(str(getattr(v, "valuation_verdict", None) or "N/A") if v else "N/A")),
    ]
    fair_rows = [
        ("DCF Fair Value", _fmt_money(cover.get("dcf_fair_value") or getattr(v, "dcf_value", None) if v else cover.get("dcf_fair_value"))),
        ("Relative / DDM Fair Value", _fmt_money(cover.get("sector_fair_value"))),
        ("Relative Method", html_lib.escape(str(cover.get("relative_method") or "N/A"))),
        ("Benjamin Graham Fair Value", _fmt_money(cover.get("graham_base"))),
        ("Benjamin Graham Margin of Safety (%)", _fmt_pct(getattr(v, "margin_of_safety", None) if v else None)),
        ("Base Fair Value", _fmt_money(zones.get("base_fair_value"))),
        ("Base Fair Value Source", html_lib.escape(str(zones.get("base_source") or "N/A"))),
        ("Buy Zone Max", _fmt_money(zones.get("buy_zone_max"))),
        ("Fair Zone Min", _fmt_money(zones.get("fair_zone_min"))),
        ("Fair Zone Max", _fmt_money(zones.get("fair_zone_max"))),
        ("Expensive Zone Min", _fmt_money(zones.get("expensive_zone_min"))),
        ("Price Zone Status", html_lib.escape(str(cover.get("zone_label") or "N/A"))),
        ("Difference vs Fair Value (%)", _fmt_pct(zones.get("difference_pct"))),
        ("Distance to Buy Zone (%)", _fmt_pct(zones.get("distance_to_buy_pct"))),
    ]
    scenario_rows = []
    for sc in dcf_data.get("scenarios") or []:
        scenario_rows.append([
            html_lib.escape(str(sc.get("name") or "N/A")),
            _fmt_pct(sc.get("growth_pct")),
            _fmt_pct(sc.get("wacc_pct")),
            _fmt_pct(sc.get("terminal_pct")),
            _fmt_money(sc.get("fair_value")),
            _fmt_pct(sc.get("margin_of_safety_pct")),
        ])
    audit_rows = []
    for key in ("base_fcf", "growth", "terminal_growth", "wacc", "cost_of_equity",
                "cost_of_debt", "ke", "kd", "tax_wacc", "tax_interest", "tax_sbc",
                "pv_5yr_fcf", "pv_terminal_value", "enterprise_value", "net_cash",
                "net_debt", "diluted_shares", "fair_value_per_share",
                "normalized_etr", "fx_fcf", "fx_balance", "capex_scope", "fcf_method"):
        if key in audit:
            val = audit.get(key)
            if key in ("growth", "terminal_growth", "wacc", "cost_of_equity",
                       "cost_of_debt", "ke", "kd", "tax_wacc", "tax_interest",
                       "tax_sbc", "normalized_etr"):
                formatted = _fmt_pct(val)
            elif key in ("diluted_shares",):
                formatted = _fmt_money_plain(val)
            elif key in ("base_fcf", "pv_5yr_fcf", "pv_terminal_value",
                         "enterprise_value", "net_cash", "net_debt"):
                formatted = _fmt_money_plain(val)
            elif key == "fair_value_per_share":
                formatted = _fmt_money(val)
            else:
                formatted = html_lib.escape(str(val))
            audit_rows.append([html_lib.escape(key), formatted])
    graham_rows = []
    for row in cover.get("graham_scales") or []:
        graham_rows.append([
            _fmt_pct(row.get("growth_pct")),
            html_lib.escape(str(row.get("คำอธิบายระดับ") or "N/A")),
            _fmt_ratio(row.get("ตัวคูณ P/E (8.5 + 2g)")),
            _fmt_money(row.get("Graham Intrinsic Value ($)")),
            _fmt_pct(row.get("Margin of Safety (%)")),
            html_lib.escape(str(row.get("สถานะเทียบราคาตลาด") or "N/A")),
        ])
    sector_methods = (cover.get("sector_fair") or {}).get("methods") or []
    sector_method_rows = [
        [html_lib.escape(str(m.get("method") or "N/A")),
         _fmt_money(m.get("fair_value")),
         html_lib.escape(str(m.get("basis") or m.get("multiple_source") or "N/A")),
         html_lib.escape(str(m.get("multiple_source") or "N/A"))]
        for m in sector_methods
    ]
    labels, values = _fair_value_series(cover)
    fair_uri = _bar_chart(
        "Valuation Engine — Fair Value Comparison (USD / Share)",
        labels,
        [("Fair Value", values, "#2563eb")],
    ) if labels else None
    fair_fallback = _kv_table(fair_rows[:5])
    graham_uri = None
    graham_fallback = graham_table = _table(
        ["Growth (g)", "Level", "P/E Multiple", "Graham Value ($)",
         "Margin of Safety (%)", "Status"],
        graham_rows,
        table_class="wide-table",
    )
    if graham_rows:
        graham_uri = _line_chart(
            "Benjamin Graham Scenarios",
            [str(row.get("growth_pct")) + "%" for row in cover.get("graham_scales") or []],
            [("Graham Intrinsic Value ($)",
              [row.get("Graham Intrinsic Value ($)") for row in cover.get("graham_scales") or []],
              "#22c55e")],
        )
        graham_fallback = graham_table
    dcf_scenario_uri = None
    dcf_scenario_fallback = _table(
        ["Scenario", "Growth %", "WACC %", "Terminal %", "Fair Value", "MoS %"],
        scenario_rows,
        table_class="wide-table",
    )
    if scenario_rows:
        scenarios = dcf_data.get("scenarios") or []
        dcf_scenario_uri = _bar_chart(
            "DCF Scenarios — Fair Value (USD / Share)",
            [str(sc.get("name") or "N/A") for sc in scenarios],
            [("Fair Value", [sc.get("fair_value") for sc in scenarios], "#f59e0b")],
        )
    return f"""
    <section class="card report-section" id="section-valuation" data-section="valuation">
      <h2>Valuation Engine</h2>
      <h3>Multiples & Scores</h3>
      {_kv_table(metrics_rows, table_class="wide-table")}
      <h3>Fair Value & Price Zones</h3>
      {_kv_table(fair_rows, table_class="wide-table")}
      <h4>Sector / Relative Fair Value Methods</h4>
      {_table(["Method", "Fair Value", "Basis", "Multiple Source"], sector_method_rows, table_class="wide-table")}
      {_chart_card("Valuation Engine — Fair Value Comparison (USD / Share)", fair_uri, fair_fallback)}
      <h3>DCF Scenarios</h3>
      {_table(["Scenario", "Growth %", "WACC %", "Terminal %", "Fair Value", "MoS %"], scenario_rows, table_class="wide-table")}
      {_chart_card("DCF Scenarios — Fair Value (USD / Share)", dcf_scenario_uri, dcf_scenario_fallback)}
      <h3>DCF Audit Breakdown</h3>
      {_table(["Audit Item", "Value"], audit_rows, table_class="wide-table")}
      <h3>Benjamin Graham Growth Scales</h3>
      {graham_table}
      {_chart_card("Benjamin Graham Scenarios", graham_uri, graham_fallback)}
    </section>"""


def _render_news(conn, ticker: str, cached_news: list | None) -> str:
    items_html = []
    if cached_news:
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
                summary = item.get("summary_th") or item.get("summary_en") or item.get("summary")
                source = item.get("source") or item.get("publisher") or ""
                items_html.append(
                    '<div class="news-item">'
                    f'<div class="muted">{html_lib.escape(str(date_text))}'
                    f'{(" · " + html_lib.escape(str(source))) if source else ""}</div>'
                    f'<div><strong>{html_lib.escape(str(title))}</strong></div>'
                    + (f'<div>{html_lib.escape(str(summary))}</div>' if summary and summary != title else "")
                    + '</div>'
                )
            else:
                items_html.append(f'<div class="news-item">{html_lib.escape(str(item))}</div>')
    sec_items = _recent_sec_8k(conn, ticker)
    news_table = _table(
        ["Form", "Filed Date", "Period End", "Accession Number"],
        [
            [html_lib.escape(str(r.get("form_type") or "N/A")),
             html_lib.escape(str(r.get("filed_date") or "N/A")),
             html_lib.escape(str(r.get("period_end_date") or "N/A")),
             html_lib.escape(str(r.get("accession_number") or "N/A"))]
            for r in sec_items
        ],
    )
    if not items_html and not sec_items:
        cached_html = '<p class="muted">ไม่มีข้อมูลข่าวที่แคชไว้ (cached news unavailable)</p>'
    elif not items_html:
        cached_html = '<p class="muted">ไม่มี cached news ใน session — แสดง SEC 8-K filings จาก SQLite</p>'
    else:
        cached_html = "".join(items_html)
    return f"""
    <section class="card report-section" id="section-news" data-section="news">
      <h2>ข่าว</h2>
      <h3>Cached News / Thai Summaries</h3>
      {cached_html}
      <h3>SEC 8-K / Recent Filings (SQLite)</h3>
      {news_table}
    </section>"""


def _render_ai_section(section_key: str, ai_outputs: dict | None) -> str:
    outputs = ai_outputs or {}
    provider_key = "local_ai" if section_key == "ai_local" else "deepseek_api"
    output = outputs.get(provider_key) or outputs.get(section_key)
    if isinstance(output, dict):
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
    title = "AI Analysis (Local AI)" if provider_key == "local_ai" else "AI Analysis (DeepSeek API)"
    return f"""
    <section class="card report-section" id="section-{section_key}" data-section="{section_key}">
      <h2>{title}</h2>
      {body}
    </section>"""


def _css_for_orientation(orientation: str | None = "landscape") -> str:
    mode = str(orientation or "landscape").strip().lower()
    if mode not in PDF_ORIENTATIONS:
        mode = "landscape"
    if mode == "portrait":
        return PDF_CSS.replace(
            "@page { size: A4 landscape; margin: 10mm 12mm; }",
            "@page { size: A4 portrait; margin: 12mm; }",
        ).replace(
            "grid-template-columns: repeat(4, minmax(0, 1fr));",
            "grid-template-columns: repeat(3, minmax(0, 1fr));",
        )
    return PDF_CSS


# ---------------------------------------------------------------------------
# Consistent SQLite snapshot + Page Registry
# ---------------------------------------------------------------------------

@dataclass
class ReportDataSnapshot:
    """One immutable SQLite export snapshot shared by every selected page."""

    ticker: str
    orientation: str
    db_path: str
    conn: sqlite3.Connection
    cover: dict
    ai_outputs: dict | None
    cached_news: list | None
    captured_at: str
    _temp_dir: Any = None

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
        try:
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
        except Exception:
            pass


def capture_report_snapshot(
    ticker: str,
    ai_outputs: dict | None = None,
    cached_news: list | None = None,
    orientation: str = "landscape",
) -> ReportDataSnapshot:
    """Copy the live SQLite DB to a private snapshot and load cover once."""
    ticker_text = str(ticker or "").strip().upper()
    if not ticker_text:
        raise ValueError("ticker is required")
    mode = str(orientation or "landscape").strip().lower()
    if mode not in PDF_ORIENTATIONS:
        mode = "landscape"
    temp_dir = tempfile.TemporaryDirectory(prefix="stock_pdf_snapshot_")
    snapshot_path = Path(temp_dir.name) / "snapshot.db"
    source = get_connection()
    try:
        dest = sqlite3.connect(snapshot_path)
        try:
            source.backup(dest)
        finally:
            dest.close()
    finally:
        source.close()
    snapshot_conn = get_connection(snapshot_path)
    try:
        cover = _load_cover_metrics(
            snapshot_conn, ticker_text, db_path=snapshot_path
        )
    except Exception:
        snapshot_conn.close()
        temp_dir.cleanup()
        raise
    try:
        ai_copy = copy.deepcopy(ai_outputs) if ai_outputs is not None else None
    except Exception:
        ai_copy = ai_outputs
    try:
        news_copy = copy.deepcopy(cached_news) if cached_news is not None else None
    except Exception:
        news_copy = cached_news
    return ReportDataSnapshot(
        ticker=ticker_text,
        orientation=mode,
        db_path=str(snapshot_path),
        conn=snapshot_conn,
        cover=cover,
        ai_outputs=ai_copy,
        cached_news=news_copy,
        captured_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        _temp_dir=temp_dir,
    )


def _render_overview_page(snapshot: ReportDataSnapshot) -> str:
    return _render_overview(snapshot.conn, snapshot.ticker, snapshot.cover)


def _render_financials_page(snapshot: ReportDataSnapshot) -> str:
    return _render_financials(snapshot.conn, snapshot.ticker, snapshot.cover)


def _render_revenue_margins_page(snapshot: ReportDataSnapshot) -> str:
    return _render_revenue_margins(snapshot.conn, snapshot.ticker, snapshot.cover)


def _render_valuation_page(snapshot: ReportDataSnapshot) -> str:
    return _render_valuation(snapshot.conn, snapshot.ticker, snapshot.cover)


def _render_news_page(snapshot: ReportDataSnapshot) -> str:
    return _render_news(snapshot.conn, snapshot.ticker, snapshot.cached_news)


def _render_ai_local_page(snapshot: ReportDataSnapshot) -> str:
    return _render_ai_section("ai_local", snapshot.ai_outputs)


def _render_ai_deepseek_page(snapshot: ReportDataSnapshot) -> str:
    return _render_ai_section("ai_deepseek", snapshot.ai_outputs)


PAGE_REGISTRY = (
    {
        "page_id": "overview",
        "title": SECTION_LABELS["overview"],
        "category": "Overview",
        "enabled": True,
        "default_selected": True,
        "render_fn": _render_overview_page,
        "orientation": "auto",
    },
    {
        "page_id": "financials",
        "title": SECTION_LABELS["financials"],
        "category": "Financials",
        "enabled": True,
        "default_selected": True,
        "render_fn": _render_financials_page,
        "orientation": "auto",
    },
    {
        "page_id": "revenue_margins",
        "title": SECTION_LABELS["revenue_margins"],
        "category": "Financials",
        "enabled": True,
        "default_selected": True,
        "render_fn": _render_revenue_margins_page,
        "orientation": "auto",
    },
    {
        "page_id": "valuation",
        "title": SECTION_LABELS["valuation"],
        "category": "Valuation",
        "enabled": True,
        "default_selected": True,
        "render_fn": _render_valuation_page,
        "orientation": "auto",
    },
    {
        "page_id": "news",
        "title": SECTION_LABELS["news"],
        "category": "News",
        "enabled": True,
        "default_selected": True,
        "render_fn": _render_news_page,
        "orientation": "auto",
    },
    {
        "page_id": "ai_local",
        "title": SECTION_LABELS["ai_local"],
        "category": "AI Analysis",
        "enabled": True,
        "default_selected": True,
        "render_fn": _render_ai_local_page,
        "orientation": "auto",
    },
    {
        "page_id": "ai_deepseek",
        "title": SECTION_LABELS["ai_deepseek"],
        "category": "AI Analysis",
        "enabled": True,
        "default_selected": True,
        "render_fn": _render_ai_deepseek_page,
        "orientation": "auto",
    },
)

PAGE_REGISTRY_BY_ID = {
    entry["page_id"]: entry for entry in PAGE_REGISTRY
}
PDF_PAGE_REGISTRY = PAGE_REGISTRY
SELECTABLE_SECTIONS = tuple(
    entry["page_id"] for entry in PAGE_REGISTRY
    if entry.get("enabled", True) and entry.get("default_selected", True)
)
DEFAULT_PAGE_ORDER = SELECTABLE_SECTIONS


def resolve_page_order(selected_sections=None) -> list[str]:
    """Return enabled page_ids in the exact requested output order."""
    if selected_sections is None:
        return [
            entry["page_id"] for entry in PAGE_REGISTRY
            if entry.get("enabled", True) and entry.get("default_selected", True)
        ]
    if isinstance(selected_sections, str):
        raw_items = [selected_sections]
    else:
        try:
            raw_items = list(selected_sections)
        except TypeError:
            raw_items = [selected_sections]
    ordered: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        key = str(raw or "").strip()
        key = LEGACY_SECTION_ALIASES.get(key, key)
        entry = PAGE_REGISTRY_BY_ID.get(key)
        if entry is None or not entry.get("enabled", True):
            continue
        if key in seen:
            continue
        seen.add(key)
        ordered.append(key)
    return ordered


def build_stock_report_html(
    ticker: str,
    selected_sections=None,
    ai_outputs: dict | None = None,
    cached_news: list | None = None,
    orientation: str = "landscape",
    section_order=None,
    ordered_sections=None,
) -> str:
    """Build standalone printable HTML; Page 1 cover is always included."""
    if section_order is None:
        section_order = ordered_sections
    if section_order is not None:
        selected_sections = section_order
    ticker_text = str(ticker or "").strip().upper()
    if not ticker_text:
        raise ValueError("ticker is required")
    mode = str(orientation or "landscape").strip().lower()
    if mode not in PDF_ORIENTATIONS:
        mode = "landscape"
    css = _css_for_orientation(mode)
    ordered_pages = resolve_page_order(selected_sections)
    snapshot = capture_report_snapshot(
        ticker_text, ai_outputs=ai_outputs, cached_news=cached_news,
        orientation=mode,
    )
    try:
        cover_html = _render_cover(snapshot.cover)
        sections_html: list[str] = []
        for page_id in ordered_pages:
            entry = PAGE_REGISTRY_BY_ID[page_id]
            raw_orientation = entry.get("orientation")
            page_orientation = (
                mode if raw_orientation in (None, "", "auto", "both")
                else str(raw_orientation)
            )
            page_width = _chart_width_for_orientation(page_orientation)
            token = _REPORT_CHART_WIDTH.set(page_width)
            try:
                sections_html.append(entry["render_fn"](snapshot))
            finally:
                _REPORT_CHART_WIDTH.reset(token)
    finally:
        snapshot.close()
    body = "".join(sections_html)
    plotly_script = ""
    if "Plotly.newPlot" in body or "plotly-graph-div" in body:
        plotly_js = plotly_offline.get_plotlyjs()
        plotly_script = f"<script>{plotly_js}</script>"
    title = f"{ticker_text} Stock Analysis Report"
    return f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html_lib.escape(title)}</title>
<style>{css}</style>
{plotly_script}
</head>
<body>
<div class="report-page">
<div class="cover-page">
{cover_html}
</div>
{body}
</div>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Headless Chromium PDF rendering (standalone HTML -> Chromium print)
# ---------------------------------------------------------------------------

def _find_chromium_executable() -> str | None:
    env_path = (
        os.environ.get("PDF_CHROMIUM_PATH")
        or os.environ.get("CHROMIUM_PATH")
        or os.environ.get("CHROME_PATH")
        or os.environ.get("PDF_EDGE_PATH")
        or os.environ.get("MSEDGE_PATH")
        or ""
    ).strip()
    if env_path and Path(env_path).exists():
        return env_path
    which_names = [
        "chromium", "chromium-browser", "google-chrome",
        "google-chrome-stable", "chrome", "msedge.exe", "msedge",
        "microsoft-edge",
    ]
    for name in which_names:
        found = shutil.which(name)
        if found:
            return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    program_files = os.environ.get("PROGRAMFILES", "")
    program_files_x86 = os.environ.get("PROGRAMFILES(X86)", "")
    candidates = [
        Path(program_files) / "Google/Chrome/Application/chrome.exe" if program_files else None,
        Path(program_files_x86) / "Google/Chrome/Application/chrome.exe" if program_files_x86 else None,
        Path(local_app) / "Google/Chrome/Application/chrome.exe" if local_app else None,
        Path(program_files) / "Chromium/Application/chrome.exe" if program_files else None,
        Path(local_app) / "Chromium/Application/chrome.exe" if local_app else None,
        Path(program_files_x86) / "Microsoft/Edge/Application/msedge.exe" if program_files_x86 else None,
        Path(program_files) / "Microsoft/Edge/Application/msedge.exe" if program_files else None,
        Path(local_app) / "Microsoft/Edge/Application/msedge.exe" if local_app else None,
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    ]
    for candidate in candidates:
        if candidate and candidate.exists():
            return str(candidate)
    return None


# Backward-compatible alias (existing code/tests may still reference the name)
_find_edge_executable = _find_chromium_executable


def render_pdf_bytes(html_content: str) -> bytes:
    """Render standalone HTML to PDF bytes using local headless Chromium/Edge."""
    browser = _find_chromium_executable()
    if not browser:
        raise RuntimeError(
            "ไม่พบ Chromium/Chrome หรือ Microsoft Edge สำหรับ render PDF — "
            "กรุณาติดตั้ง Chromium/Chrome/Edge หรือกำหนด PDF_CHROMIUM_PATH"
        )
    with tempfile.TemporaryDirectory(prefix="stock_pdf_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        html_path = tmp_path / "report.html"
        pdf_path = tmp_path / "report.pdf"
        html_path.write_text(str(html_content or ""), encoding="utf-8")
        command = [
            browser,
            "--headless",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--run-all-compositor-stages-before-draw",
            "--virtual-time-budget=8000",
            f"--print-to-pdf={pdf_path}",
            html_path.resolve().as_uri(),
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=120,
                check=False,
            )
        except Exception as exc:
            raise RuntimeError(f"เรียก Chromium ไม่สำเร็จ: {exc}") from exc
        if result.returncode != 0:
            raise RuntimeError(
                "Chromium render PDF ล้มเหลว: "
                f"{(result.stderr or result.stdout or '').strip()[:500]}"
            )
        if not pdf_path.exists() or pdf_path.stat().st_size == 0:
            raise RuntimeError("Chromium ไม่ได้สร้างไฟล์ PDF")
        data = pdf_path.read_bytes()
        if not data.startswith(b"%PDF"):
            raise RuntimeError("ไฟล์ผลลัพธ์จาก Chromium ไม่ใช่ PDF ที่ถูกต้อง")
        return data
