"""Streamlit Web App — Step 6.

2 หน้า: Market Overview / Stock Analysis
อ่าน-เขียนผ่าน data/stock_analysis.db เท่านั้น:
- อ่านด้วยฟังก์ชันที่ครอบ @st.cache_data
- เขียนผ่าน ingestor (ปุ่มเพิ่ม ticker / Refresh SEC) แล้ว .clear() cache
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit Cloud runs src/app.py with only .../src on sys.path; put the repo
# root first so `from src.* import ...` (calc_engine, database, ...) resolves
# before any project import executes.
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import base64
import functools
import html
import io
import json
import math
import os
from decimal import Decimal, ROUND_HALF_UP
import re
import sqlite3
import subprocess
import time
from collections import Counter
from datetime import date, datetime, timedelta, timezone

try:
    from zoneinfo import ZoneInfo
    _BANGKOK_TZ = ZoneInfo("Asia/Bangkok")
except Exception:  # pragma: no cover - tzdata unavailable fallback (Thailand = UTC+7, no DST)
    _BANGKOK_TZ = timezone(timedelta(hours=7))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from PIL import Image
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(_REPO_ROOT)
LOGO_DIR = PROJECT_ROOT / "data" / "logos"
PRODUCT_ASSET_DIR = PROJECT_ROOT / "assets" / "products"

from src.calc_engine import (
    BDC_CAPITAL_MODEL_LABEL,
    CORE_TTM_METRICS,
    FALLBACK_METRIC_LABELS,
    GEO_COUNTRY_ISO3,
    KPI_BACKLOG_LABEL,
    KPI_RPO_LABEL,
    RANKING_CRITERIA,
    SECONDARY_TTM_METRICS,
    TTM_FCFF_INCOMPLETE_WARNING,
    TTM_INCOMPLETE_REASON,
    ValuationParams,
    build_ai_analysis_context,
    build_geographic_map_data,
    classify_core_ttm_status,
    classify_rpo_backlog_kpi,
    convert_operational_kpi_value,
    resolve_buy_zone_anchor,
    load_kpi_fx_map,
    build_price_zones,
    calculate_dcf_fair_value,
    calculate_sector_fair_value,
    classify_mos_verdict,
    compute_balance_sheet_supplementals,
    compute_cash_flow_supplementals,
    compute_effective_tax_rate,
    compute_fcff,
    compute_financial_income_breakdown,
    compute_geographical_revenue,
    compute_segment_analysis,
    compute_segment_operating_margin,
    compute_tangible_book_value,
    compute_working_capital,
    dcf_value_per_share,
    format_capital_model,
    format_graham_comparison,
    format_operational_kpis,
    get_ratio_definitions,
    is_bdc_company,
    sort_geographic_rows,
    simulate_dcf_scales,
    simulate_graham_scales,
    evaluate_buy_zone,
    normalize_capital_model,
    payout_ratios,
    rank_stocks,
    value_all,
    value_stock,
)
from src.canonical import (  # noqa: E402
    detect_split_events,
    geography_member_level,
    split_factor_for_year,
)
from src.ranking_scores import (  # noqa: E402
    COVERAGE_COMPLETE_MIN,
    SCORE_LABELS,
    SORT_OPTIONS as RANKING_SORT_OPTIONS,
    build_scorecard_row,
    load_fcf_continuity,
    load_quarterly_growth,
    score_color,
    score_status,
    sort_ranking_rows,
)
from src.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    SCHEMA_VERSION,
    delete_ai_analysis,
    delete_ticker_assumptions,
    get_connection,
    get_latest_ai_analysis,
    insert_ai_analysis,
    list_ai_analyses,
    get_ticker_assumptions,
    init_db,
    list_all_ticker_assumptions,
    list_product_showcase,
    list_revenue_segments,
    list_segment_kpis,
    upsert_product_showcase,
    upsert_ticker_assumptions,
    delete_product_showcase,
    delete_revenue_segment,
    delete_segment_kpi,
    upsert_segment_kpi,
)
from src.ingestor import (  # noqa: E402
    backfill_macro_history,
    pipeline_market_daily,
    pipeline_registry_sec,
)
from src.pdf_exporter import (  # noqa: E402
    PAGE_REGISTRY as PDF_PAGE_REGISTRY,
    SECTION_LABELS as PDF_SECTION_LABELS,
    SELECTABLE_SECTIONS as PDF_SELECTABLE_SECTIONS,
    build_stock_report_html,
    render_pdf_bytes,
    resolve_page_order as resolve_pdf_page_order,
)
from src import non_gaap_prototype  # noqa: E402
from src import filing_text, product_summary, ingestor  # noqa: E402

from src.ai_engine import (  # noqa: E402
    AIEngineError,
    AI_ANALYSIS_PHASE_SPECS,
    DEEPSEEK_DEFAULT_MODEL,
    DEEPSEEK_MODELS,
    LOCAL_DEFAULT_BASE_URL,
    LOCAL_DEFAULT_MODEL,
    LOCAL_MODEL_OPTIONS,
    STOCK_MASTER_AI_PROMPT,
    ensure_local_lm_ready,
    generate_ai_analysis_phases,
    list_local_ai_models,
    run_deepseek_analysis,
    run_local_ai_analysis,
    stream_deepseek_analysis,
    stream_deepseek_analysis_phase,
    stream_local_ai_analysis,
    stream_local_ai_analysis_phase,
    unload_local_models,
    validate_ai_analysis_report,
)
from src.news_fetcher import (  # noqa: E402
    fetch_google_news,
    clear_image_cache,
    clear_translation_cache,
    fetch_sec_8k_news,
    fetch_yahoo_news,
    merge_external_news,
    clean_external_snippet,
)
from src.themes import (  # noqa: E402
    DEFAULT_THEME,
    FEAR_GREED_ZONES,
    PLOT_TEMPLATES,
    STATEMENT_CHART_COLORS,
    THEMES,
    VIX_ZONES,
    css_vars,
    plot_theme,
)
from src.market_quality import (  # noqa: E402
    SNAPSHOT_NOTE_PREFIX,
    build_mc_share_flag,
    mc_share_divergence,
    merge_quality_notes,
    multiclass_evidence,
    parse_snapshot_note,
)
from src.env_flags import is_read_only, skip_enabled  # noqa: E402


def _theme_name() -> str:
    """R5.8: active sidebar theme (falls back to DEFAULT_THEME outside a run)."""
    try:
        name = st.session_state.get("theme", DEFAULT_THEME)
    except Exception:
        name = DEFAULT_THEME
    return name if name in THEMES else DEFAULT_THEME


def _pt(theme: str | None = None) -> dict[str, str]:
    """R5.8: Plotly/SVG color tokens for the active (or given) theme."""
    return plot_theme(theme or _theme_name())


FINANCIAL_MODELS = {"bank", "insurance", "reit"}


MACRO_CARDS = (
    ("GSPC", "S&P 500", "index"),
    ("IXIC", "Nasdaq", "index"),
    ("GOLD", "Gold (USD/oz)", "usd"),
    ("BTC", "BTC (USD)", "usd"),
    ("VIX", "VIX", "index"),
    ("DGS10", "10Y Treasury Yield", "percent"),
    ("AAA", "AAA Corporate Yield", "percent"),
    ("FEAR_GREED", "Fear & Greed", "index"),
)

MACRO_COLORS = {
    "GSPC": "#38BDF8", "IXIC": "#38BDF8", "GOLD": "#FBBF24",
    "BTC": "#F59E0B", "VIX": "#FB7185", "DGS10": "#A78BFA",
    "AAA": "#A78BFA", "FEAR_GREED": "#A78BFA",
}
MACRO_HISTORY_DAYS = {"1M": 30, "3M": 90, "6M": 180, "1Y": 365}
MACRO_HISTORY_CODES = ("GSPC", "IXIC", "GOLD", "BTC", "DGS10", "AAA")
MACRO_HISTORY_CARDS = tuple(
    card for card in MACRO_CARDS if card[0] in MACRO_HISTORY_CODES
)

# R5.8: FEAR_GREED_ZONES / VIX_ZONES (palettes) now live in src/themes.py and
# are re-exported above to keep the historical names on `src.app`.


def fear_greed_rating(value: float | None) -> str:
    if value is None:
        return "N/A"
    value = float(value)
    if value < 25:
        return "Extreme Fear"
    if value < 45:
        return "Fear"
    if value < 56:
        return "Neutral"
    if value < 75:
        return "Greed"
    return "Extreme Greed"


def vix_rating(value: float | None) -> str:
    if value is None:
        return "N/A"
    value = float(value)
    if value < 15:
        return "Low Vol"
    if value < 20:
        return "Normal"
    if value < 30:
        return "Elevated"
    if value < 40:
        return "High Fear"
    return "Panic"

MACRO_LABELS = {code: label for code, label, _unit in MACRO_CARDS}

RANKING_LABELS = {
    "margin_of_safety": "Margin of Safety (%)",
    "roic": "ROIC",
    "roe": "ROE",
    "forward_pe": "Forward P/E",
    "trailing_pe": "Trailing P/E",
    "trailing_peg": "PEG (Trailing)",
    "forward_peg": "PEG (Forward)",
}

IS_ITEMS = {
    "revenue": "Revenue",
    "cost_of_revenue": "Cost of Revenue",
    "gross_profit": "Gross Profit",
    "operating_income": "Operating Income",
    "interest_income": "Interest Income",
    "interest_expense": "Interest Expense",
    "net_interest_income": "Net Interest Income (NII)",
    "provision_credit_losses": "Provision for Credit Losses",
    "premiums_earned": "Premiums Earned",
    "policy_claims_benefits": "Policyholder Benefits & Claims",
    "pretax_income": "Pretax Income",
    "net_income": "Net Income",
    "eps_diluted": "Diluted EPS",
}
IS_ORDER = list(IS_ITEMS)

GAAP_NET_INCOME_BRIDGE_ITEMS = (
    ("net_investment_other_non_op", "Net Investment / Other Non-Operating"),
    ("net_income_continuing_ops", "Net Income from Continuing Operations"),
    ("discontinued_operations", "Discontinued Operations"),
    ("non_controlling_interest", "Non-Controlling Interest"),
    ("preferred_stock_distribution", "Preferred Stock Distribution"),
)

BS_ITEMS = {
    "cash_and_equivalents": "Cash & Equivalents",
    "short_term_investments": "Short-term Investments",
    "total_assets": "Total Assets",
    "short_term_debt": "Short-term Debt",
    "long_term_debt": "Long-term Debt",
    "total_liabilities": "Total Liabilities",
    "total_equity": "Stockholders' Equity",
}
BS_ORDER = list(BS_ITEMS)

CF_ITEMS = {
    "ocf": "Operating Cash Flow",
    "capex": "CapEx",
    "fcf": "Free Cash Flow",
    "investing_cash_flow": "Investing Cash Flow",
    "financing_cash_flow": "Financing Cash Flow",
    "depreciation_amortization": "Depreciation & Amortization",
    "stock_based_comp": "Stock-Based Compensation (SBC)",
    "dividends_paid": "Dividends Paid",
    "buybacks": "Buybacks",
}
CF_ORDER = list(CF_ITEMS)

STATEMENT_ITEMS = {"IS": IS_ITEMS, "BS": BS_ITEMS, "CF": CF_ITEMS}
STATEMENT_ORDER = {"IS": IS_ORDER, "BS": BS_ORDER, "CF": CF_ORDER}

PERIOD_ORDER = {"Q": 0, "H": 0, "9M": 0, "Y": 1, "I": 0}


# ---------------------------------------------------------------------------
# Cached data preparation
# ---------------------------------------------------------------------------


def _db_cache_fingerprint() -> tuple[int, int]:
    """(mtime_ns, size) of data/stock_analysis.db — part of every DB-backed cache key."""
    try:
        st = Path(DEFAULT_DB_PATH).stat()
        return (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return (0, 0)


def cache_data_with_db_fingerprint(ttl=None, show_spinner: bool = False):
    """@st.cache_data wrapper whose cache key starts with the DB file fingerprint.

    Keeps RAM cache valid only for the exact DB file version (mtime_ns + size),
    so replacing/pushing data/stock_analysis.db never serves stale web data.
    """
    def _decorator(fn):
        fn_key = f"{fn.__module__}.{fn.__qualname__}"

        def _cached(db_fingerprint, cache_fn_key, *args, **kwargs):
            return fn(*args, **kwargs)

        cached = st.cache_data(ttl=ttl, show_spinner=show_spinner)(_cached)

        @functools.wraps(fn)
        def _wrapper(*args, **kwargs):
            return cached(_db_cache_fingerprint(), fn_key, *args, **kwargs)

        _wrapper.clear = cached.clear  # type: ignore[attr-defined]
        return _wrapper

    return _decorator


@cache_data_with_db_fingerprint(show_spinner=False)
def load_companies() -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT ticker, company_name, security_type, reporting_currency, adr_ratio,"
            " capital_model, fiscal_year_end, sec_sync_status"
            " FROM companies WHERE is_active=1 ORDER BY ticker"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def load_ticker_assumptions(ticker: str) -> dict | None:
    conn = get_connection()
    try:
        return get_ticker_assumptions(conn, ticker)
    finally:
        conn.close()


def load_all_ticker_assumptions() -> dict[str, dict]:
    conn = get_connection()
    try:
        return {row["ticker"]: row for row in list_all_ticker_assumptions(conn)}
    finally:
        conn.close()


def save_ticker_assumptions(ticker: str, payload: dict) -> dict:
    conn = get_connection()
    try:
        saved = upsert_ticker_assumptions(conn, ticker, payload)
        conn.commit()
        return saved
    finally:
        conn.close()


def reset_ticker_assumptions(ticker: str) -> bool:
    conn = get_connection()
    try:
        removed = delete_ticker_assumptions(conn, ticker)
        conn.commit()
        return removed
    finally:
        conn.close()


@cache_data_with_db_fingerprint(show_spinner=False)
def load_latest_macro() -> dict[str, dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT series_code, value, observation_date, unit, source FROM macro_rates"
            " WHERE (series_code, observation_date) IN"
            " (SELECT series_code, MAX(observation_date) FROM macro_rates GROUP BY series_code)"
        ).fetchall()
        return {
            row["series_code"]: {
                "value": row["value"],
                "observation_date": row["observation_date"],
                "unit": row["unit"],
                "source": row["source"],
            }
            for row in rows
        }
    finally:
        conn.close()


@cache_data_with_db_fingerprint(show_spinner=False)
def load_macro_history(series_code: str) -> pd.DataFrame:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT observation_date, value FROM macro_rates WHERE series_code=?"
            " ORDER BY observation_date",
            (series_code,),
        ).fetchall()
        frame = pd.DataFrame([dict(row) for row in rows])
        if not frame.empty:
            frame["date"] = pd.to_datetime(frame["observation_date"])
        return frame
    finally:
        conn.close()


def load_metric_status_map(ticker: str) -> dict[str, dict]:
    """Latest per-metric status/method/period map (no stale duplicates)."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT metric_name, metric_value, status, na_reason, period_end_date,"
            " inputs_json FROM fundamental_metrics WHERE ticker=?"
            " AND (status IS NULL OR status != 'SUPERSEDED')"
            " ORDER BY computed_at DESC, rowid DESC",
            (ticker.upper(),),
        ).fetchall()
    finally:
        conn.close()
    out: dict[str, dict] = {}
    for row in rows:
        name = str(row["metric_name"] or "")
        if not name or name in out:
            continue
        payload = {}
        if row["inputs_json"]:
            try:
                payload = json.loads(row["inputs_json"])
            except (TypeError, ValueError):
                payload = {}
        out[name] = {
            "metric_name": name,
            "value": row["metric_value"],
            "status": row["status"],
            "na_reason": row["na_reason"],
            "period_end": row["period_end_date"],
            "ttm_method": payload.get("ttm_method"),
            "ttm_period_end": payload.get("ttm_period_end"),
            "remark": payload.get("remark"),
            "lag_tag": payload.get("lag_tag"),
            "as_reported": payload.get("as_reported"),
            "fy_reference": payload.get("fy_reference"),
            "latest_audited_fy": payload.get("latest_audited_fy"),
            "latest_reported_interim": payload.get("latest_reported_interim"),
            "fallback_code": payload.get("fallback_code"),
            "fallback_reason": payload.get("fallback_reason"),
            "fallback_advice": payload.get("fallback_advice"),
            "fallback_message": payload.get("fallback_message"),
            "fallback_line": payload.get("fallback_line"),
            "fallback_missing_periods": payload.get("fallback_missing_periods"),
            "fallback_available_periods": payload.get("fallback_available_periods"),
            "fallback_required_periods": payload.get("fallback_required_periods"),
        }
    return out


def get_company_core_status(ticker: str) -> dict:
    """Return company primary status derived from Core TTM metrics only."""
    return classify_core_ttm_status(load_metric_status_map(ticker))


def company_primary_status(ticker: str) -> str:
    return str(get_company_core_status(ticker).get("status") or "NA")


def format_company_core_status_badge(ticker: str) -> str:
    return f"สถานะหลัก: {company_primary_status(ticker)}"


def _fallback_reason_display_line(metric_name: str, entry: dict | None) -> str:
    line = format_fallback_status_line(entry)
    if line:
        return line
    return format_metric_status_badge(entry) or ""


def split_fallback_reason_lines(status_map: dict[str, dict]) -> tuple[list[str], list[str]]:
    """Split fallback reasons into Core TTM primary alerts and secondary notes.

    - Primary list: only when one of the Core TTM metrics is DEGRADED.
    - Secondary list: all other degraded/FY_PROXY/fallback lines (collapsed UI).
    """
    status_map = status_map or {}
    primary: list[str] = []
    secondary: list[str] = []
    for metric_name in CORE_TTM_METRICS:
        entry = status_map.get(metric_name) or {}
        if str(entry.get("status") or "").upper() != "DEGRADED":
            continue
        line = _fallback_reason_display_line(metric_name, entry)
        if line and line not in primary:
            primary.append(line)
    for metric_name, entry in status_map.items():
        if metric_name in CORE_TTM_METRICS or not isinstance(entry, dict):
            continue
        status_u = str(entry.get("status") or "").upper()
        method_u = str(entry.get("ttm_method") or "").upper()
        if not (status_u == "DEGRADED" or method_u == "FY_PROXY" or entry.get("fallback_message")):
            continue
        line = _fallback_reason_display_line(metric_name, entry)
        if not line:
            continue
        label = FALLBACK_METRIC_LABELS.get(metric_name, metric_name)
        display = line if label.lower() in line.lower() else f"{label}: {line}"
        if display not in secondary and display not in primary:
            secondary.append(display)
    return primary, secondary


def format_metric_status_badge(entry: dict | None) -> str:
    """Concise badge text for DEGRADED / FY_PROXY metric entries."""
    if not entry:
        return ""
    parts: list[str] = []
    if str(entry.get("status") or "").upper() == "DEGRADED":
        parts.append("DEGRADED")
    if str(entry.get("ttm_method") or "").upper() == "FY_PROXY":
        period = entry.get("ttm_period_end") or entry.get("period_end") or "N/A"
        parts.append(f"FY_PROXY {period}")
    lag = str(entry.get("lag_tag") or "").strip()
    if lag:
        ref = entry.get("fy_reference") or {}
        fy = ref.get("fiscal_year")
        if fy is None:
            fy = (entry.get("latest_audited_fy") or {}).get("fiscal_year")
        tag = f"{lag} (FY{fy})" if fy is not None else lag
        if tag not in parts:
            parts.append(tag)
    fallback_message = str(entry.get("fallback_message") or "").strip()
    if fallback_message and fallback_message not in parts:
        parts.append(fallback_message)
    return " · ".join(parts)


def format_fallback_status_line(entry: dict | None) -> str:
    if not entry:
        return ""
    message = str(entry.get("fallback_message") or "").strip()
    if message:
        return message
    reason = str(entry.get("fallback_reason") or "").strip()
    advice = str(entry.get("fallback_advice") or "").strip()
    if reason or advice:
        return f"{reason} {advice}".strip()
    return ""


def _format_as_reported_metric_value(metric_name: str, value) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if metric_name == "ttm_eps_diluted":
        return f"${number:,.2f}"
    return format_enterprise_value(number, "USD")


def format_as_reported_fallback_lines(metric_name: str, record: dict | None) -> list[str]:
    """Human-readable as-reported FY/interim display lines (no annualization)."""
    if not record:
        return []
    labels = {
        "ttm_eps_diluted": "Diluted EPS",
        "ttm_revenue": "Revenue",
        "ttm_net_income": "Net Income",
        "ttm_operating_income": "Operating Income",
        "ttm_fcf": "Free Cash Flow",
    }
    label = labels.get(metric_name, metric_name)
    out: list[str] = []
    fy = record.get("latest_audited_fy") or {}
    if fy and fy.get("value") is not None:
        fy_label = "EPS (Diluted)" if metric_name == "ttm_eps_diluted" else label
        out.append(
            f"Latest Audited FY {fy_label} "
            f"(FY{fy.get('fiscal_year')}, {fy.get('period_end')}): "
            f"{_format_as_reported_metric_value(metric_name, fy.get('value'))} — "
            f"{fy.get('tag') or 'ตัวเลขยังไม่อัปเดตงวดระหว่างปี'}"
        )
    interim = record.get("latest_reported_interim") or {}
    if interim and interim.get("value") is not None:
        period_label = interim.get("period_label") or "N/A"
        line = (
            f"Latest Reported Interim {label} "
            f"({period_label}, {interim.get('period_end')}): "
            f"{_format_as_reported_metric_value(metric_name, interim.get('value'))}"
        )
        if interim.get("yoy_pct") is not None:
            line += (
                f" · YoY {float(interim['yoy_pct']):+.2f}% "
                f"vs {interim.get('prior_period_end') or 'N/A'}"
            )
        line += " · ไม่ใช้ในสูตร Valuation 12 เดือน"
        out.append(line)
    return out


def _latest_balance_equity(ticker: str) -> tuple[float | None, str | None]:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT value_usd, period_end_date FROM canonical_financials"
            " WHERE ticker=? AND statement_type='BS' AND line_item='total_equity'"
            " AND period_type='I' AND value_usd IS NOT NULL"
            " ORDER BY period_end_date DESC LIMIT 1",
            (ticker.upper(),),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None, None
    return row["value_usd"], row["period_end_date"]


def load_data_quality_badges(ticker: str, status_map: dict | None = None) -> list[str]:
    """Concise UI status/period badges for valuation cards and ratios.

    Company-level DEGRADED is driven by Core TTM only; secondary degraded
    lines are surfaced separately in the Overview expander.
    """
    ticker = ticker.upper()
    status_map = status_map if status_map is not None else load_metric_status_map(ticker)
    core_status = classify_core_ttm_status(status_map)
    badges: list[str] = [f"สถานะหลัก: {core_status.get('status') or 'NA'}"]
    if str(core_status.get("status") or "").upper() == "DEGRADED":
        degraded_core = core_status.get("core_degraded") or []
        period_text = core_status.get("core_period_end") or "N/A"
        badges.append(
            f"DEGRADED ({len(degraded_core)} Core TTM @ {period_text})"
        )
    core_fy_entries = [
        entry for name in CORE_TTM_METRICS
        for entry in [status_map.get(name)]
        if isinstance(entry, dict)
        and str(entry.get("ttm_method") or "").upper() == "FY_PROXY"
    ]
    if core_fy_entries:
        periods = sorted({
            str(e.get("ttm_period_end") or e.get("period_end") or "N/A")
            for e in core_fy_entries
        })
        badges.append("FY_PROXY @ " + ", ".join(periods))
    conn = get_connection()
    try:
        latest_fy_row = conn.execute(
            "SELECT MAX(fiscal_year) FROM canonical_financials WHERE ticker=?",
            (ticker,),
        ).fetchone()
        latest_fy = latest_fy_row[0] if latest_fy_row else None
        fallback_row = conn.execute(
            "SELECT MAX(fiscal_year) FROM canonical_financials"
            " WHERE ticker=? AND quality_flags LIKE '%FALLBACK_DERIVED%'",
            (ticker,),
        ).fetchone()
        fallback_fy = fallback_row[0] if fallback_row else None
    finally:
        conn.close()
    if fallback_fy is not None and (latest_fy is None or fallback_fy >= latest_fy - 1):
        badges.append(f"FALLBACK_DERIVED (FY{fallback_fy})")
    equity, equity_period = _latest_balance_equity(ticker)
    if equity is not None and float(equity) <= 0:
        badges.append(
            f"Negative Equity ({equity_period or 'N/A'}) — ROE/P/B/D/E quarantined (N/A)"
        )
    return badges


def format_data_quality_badge_line(ticker: str) -> str:
    badges = load_data_quality_badges(ticker)
    return " · ".join(badges)


@cache_data_with_db_fingerprint(show_spinner=False)
def load_ticker_badges(ticker: str) -> dict | None:
    conn = get_connection()
    try:
        company = conn.execute("SELECT * FROM companies WHERE ticker=?", (ticker,)).fetchone()
        if company is None:
            return None
        flags: list[str] = []

        sixk = conn.execute(
            "SELECT 1 FROM canonical_financials WHERE ticker=?"
            " AND quality_flags LIKE '%6K_HTML_UNAUDITED%' LIMIT 1",
            (ticker,),
        ).fetchone()
        sixk_filing = conn.execute(
            "SELECT 1 FROM sec_filings WHERE ticker=?"
            " AND quality_flags LIKE '%6K_HTML_UNAUDITED%' LIMIT 1",
            (ticker,),
        ).fetchone()
        if sixk or sixk_filing:
            flags.append("6K_HTML_UNAUDITED")

        metric = conn.execute(
            "SELECT inputs_json FROM fundamental_metrics WHERE ticker=? AND metric_name='ttm_revenue'"
            " AND (status IS NULL OR status != 'SUPERSEDED')"
            " ORDER BY computed_at DESC, rowid DESC LIMIT 1",
            (ticker,),
        ).fetchone()
        if metric and metric["inputs_json"]:
            try:
                payload = json.loads(metric["inputs_json"])
                if payload.get("ttm_method") == "FY_PROXY":
                    flags.append("FY_PROXY_TTM")
            except (TypeError, ValueError):
                pass

        sic_code = company["sic_code"] if "sic_code" in company.keys() else None
        sic_description = (
            company["sic_description"] if "sic_description" in company.keys() else None
        )
        company_name = company["company_name"] if "company_name" in company.keys() else None
        status_map = load_metric_status_map(ticker)
        quality_badges = load_data_quality_badges(ticker, status_map=status_map)
        core_status = classify_core_ttm_status(status_map)
        equity_value, _equity_period = _latest_balance_equity(ticker)
        return {
            "ticker": company["ticker"],
            "company_name": company["company_name"],
            "security_type": company["security_type"],
            "reporting_currency": company["reporting_currency"],
            "adr_ratio": company["adr_ratio"],
            "capital_model": company["capital_model"],
            "capital_model_label": format_capital_model(
                company["capital_model"], ticker=company["ticker"],
                sic_code=sic_code, sic_description=sic_description,
                company_name=company_name,
            ),
            "sic_code": sic_code,
            "sic_description": sic_description,
            "fiscal_year_end": company["fiscal_year_end"],
            "sec_sync_status": company["sec_sync_status"],
            "last_sec_sync_at": (
                company["last_sec_sync_at"]
                if "last_sec_sync_at" in company.keys() else None
            ),
            "quality_flags": flags,
            "data_quality_badges": quality_badges,
            "company_primary_status": core_status.get("status"),
            "core_ttm_status": core_status,
            "negative_equity": bool(equity_value is not None and float(equity_value) <= 0),
            "metric_statuses": status_map,
        }
    finally:
        conn.close()


@cache_data_with_db_fingerprint(show_spinner=False)
def load_split_factors(ticker: str) -> dict[int, float]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT fiscal_year, value_usd, quality_flags FROM canonical_financials"
            " WHERE ticker=? AND statement_type='IS' AND line_item='shares_diluted_wa'"
            " AND period_type='Y' AND value_usd IS NOT NULL ORDER BY fiscal_year",
            (ticker.upper(),),
        ).fetchall()
    finally:
        conn.close()
    years = {int(row["fiscal_year"]) for row in rows}
    # canonicalize() already rebased rows and marked them; do not apply twice.
    if any("SPLIT_ADJUSTED" in (row["quality_flags"] or "") for row in rows):
        return {year: 1.0 for year in years}
    events = detect_split_events(
        [(int(row["fiscal_year"]), float(row["value_usd"])) for row in rows]
    )
    return {year: split_factor_for_year(events, year) for year in years}


@cache_data_with_db_fingerprint(show_spinner=False)
def load_share_trend(ticker: str) -> pd.DataFrame:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT fiscal_year, period_end_date, line_item, value_usd"
            " FROM canonical_financials WHERE ticker=? AND period_type='Y'"
            " AND line_item IN ('shares_diluted_wa','buybacks')"
            " AND value_usd IS NOT NULL ORDER BY fiscal_year, period_end_date",
            (ticker.upper(),),
        ).fetchall()
    finally:
        conn.close()
    factors = load_split_factors(ticker)
    by_year: dict[int, dict] = {}
    for row in rows:
        year = int(row["fiscal_year"])
        by_year.setdefault(year, {"date": row["period_end_date"]})[row["line_item"]] = float(
            row["value_usd"]
        )
    records = []
    for year in sorted(by_year):
        values = by_year[year]
        factor = factors.get(year, 1.0)
        records.append(
            {
                "period": values["date"],
                "Diluted Shares (Split-Adjusted)": (
                    values.get("shares_diluted_wa") * factor / 1_000_000.0
                    if values.get("shares_diluted_wa") is not None else None
                ),
                "Share Buybacks (USD Millions)": (
                    values.get("buybacks") / 1_000_000.0
                    if values.get("buybacks") is not None else None
                ),
            }
        )
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).set_index("period")


@cache_data_with_db_fingerprint(show_spinner=False)
def load_ttm_label(ticker: str) -> str:
    conn = get_connection()
    try:
        metric = conn.execute(
            "SELECT inputs_json FROM fundamental_metrics"
            " WHERE ticker=? AND metric_name IN ('ttm_fcf','ttm_revenue')"
            " AND (status IS NULL OR status != 'SUPERSEDED')"
            " ORDER BY computed_at DESC, rowid DESC LIMIT 1",
            (ticker.upper(),),
        ).fetchone()
        inputs = {}
        if metric and metric["inputs_json"]:
            try:
                inputs = json.loads(metric["inputs_json"])
            except (TypeError, ValueError):
                inputs = {}
        method = inputs.get("ttm_method")
        anchor = inputs.get("ttm_period_end")
        remark = str(inputs.get("remark") or "").strip()
        suffix = f" · Remark: {remark}" if remark else ""
        if method == "FY_PROXY":
            period = conn.execute(
                "SELECT period_end_date FROM canonical_financials"
                " WHERE ticker=? AND statement_type='IS' AND line_item='revenue'"
                " AND period_type='Y' ORDER BY period_end_date DESC LIMIT 1",
                (ticker.upper(),),
            ).fetchone()
            end = anchor or (period["period_end_date"] if period else "N/A")
            return f"อิงงบรายปีล่าสุด (FY Proxy): {end}{suffix}"
        rows = conn.execute(
            "SELECT period_end_date, fiscal_year, fiscal_period"
            " FROM canonical_financials WHERE ticker=? AND statement_type='IS'"
            " AND line_item='revenue' AND period_type='Q'"
            " ORDER BY period_end_date DESC LIMIT 4",
            (ticker.upper(),),
        ).fetchall()
    finally:
        conn.close()
    if len(rows) < 4:
        return f"อิง Rolling 4Q: N/A{suffix}"
    ordered = list(reversed(rows))
    labels = [
        f"{row['fiscal_period'] or 'Q?'}/{row['fiscal_year']}"
        for row in ordered
    ]
    return f"อิง Rolling 4Q: {labels[0]} – {labels[-1]}{suffix}"


def _filing_sort_key(row: dict) -> tuple:
    """Oldest -> newest filing order using filed_date, accession_number, filing_id."""
    filed = str(
        row.get("filing_filed_date") or row.get("filed_date") or ""
    ).strip()
    accession = str(row.get("accession_number") or "").strip()
    filing_id = row.get("filing_id")
    try:
        filing_id_int = int(filing_id) if filing_id not in (None, "") else 0
    except (TypeError, ValueError):
        filing_id_int = 0
    return (filed, accession, filing_id_int)


def _coalesce_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Coalesce duplicate column headers, preferring later non-null values."""
    if df is None or not isinstance(df, pd.DataFrame):
        return df
    if not df.columns.duplicated().any():
        return df
    coalesced: dict = {}
    order: list = []
    for position, column in enumerate(df.columns):
        series = df.iloc[:, position]
        if column not in coalesced:
            coalesced[column] = series.copy()
            order.append(column)
            continue
        previous = coalesced[column]

        def _missing(value) -> bool:
            if value is None:
                return True
            if isinstance(value, float) and math.isnan(value):
                return True
            if isinstance(value, str) and value.strip() in ("", "-", "N/A"):
                return True
            try:
                return bool(pd.isna(value))
            except (TypeError, ValueError):
                return False

        merged_values = [
            prev_value if _missing(new_value) else new_value
            for new_value, prev_value in zip(series.tolist(), previous.tolist())
        ]
        coalesced[column] = pd.Series(merged_values, index=df.index)
    return pd.DataFrame(
        {column: coalesced[column] for column in order},
        index=df.index,
    )


@cache_data_with_db_fingerprint(show_spinner=False)
def load_statement(ticker: str, statement_type: str, view: str = "annual",
                   years: int | None = None, quarters: int | None = None) -> dict:
    """คืน table (formatted), chart (USD millions), warnings — annual/quarterly + ช่วงปี"""
    statement_type = statement_type.upper()
    if view not in ("annual", "quarterly"):
        raise ValueError("view must be 'annual' or 'quarterly'")
    items = STATEMENT_ITEMS[statement_type]
    cutoff = (
        (date.today() - timedelta(days=int(years * 365.25))).isoformat()
        if years else None
    )
    split_factors = load_split_factors(ticker)
    conn = get_connection()
    try:
        company = conn.execute(
            "SELECT capital_model FROM companies WHERE ticker=?", (ticker,)).fetchone()
        try:
            rows = conn.execute(
                "SELECT c.period_end_date, c.period_type, c.line_item, c.value_usd,"
                " c.duration_days, c.quality_flags, c.unit_basis, c.fiscal_period,"
                " c.fiscal_year, f.form_type, c.filing_id, c.filed_date,"
                " COALESCE(f.filed_date, c.filed_date) AS filing_filed_date,"
                " f.accession_number,"
                " COALESCE(c.source, f.quality_flags) AS source,"
                " COALESCE(c.status, 'ACTIVE') AS status"
                " FROM canonical_financials c"
                " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
                " WHERE c.ticker=? AND c.statement_type=? AND c.value_usd IS NOT NULL"
                " AND COALESCE(c.status, 'ACTIVE') != 'SUPERSEDED'",
                (ticker, statement_type),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = conn.execute(
                "SELECT c.period_end_date, c.period_type, c.line_item, c.value_usd,"
                " c.duration_days, c.quality_flags, c.unit_basis, c.fiscal_period,"
                " c.fiscal_year, f.form_type, NULL AS filing_id,"
                " NULL AS filed_date, NULL AS filing_filed_date,"
                " NULL AS accession_number, NULL AS source, 'ACTIVE' AS status"
                " FROM canonical_financials c"
                " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
                " WHERE c.ticker=? AND c.statement_type=? AND c.value_usd IS NOT NULL",
                (ticker, statement_type),
            ).fetchall()
        duration_rows = conn.execute(
            "SELECT period_end_date, duration_days FROM canonical_financials"
            " WHERE ticker=? AND statement_type IN ('IS','CF') AND period_type!='I'"
            " AND duration_days IS NOT NULL",
            (ticker,),
        ).fetchall()
        revenue_rows = conn.execute(
            "SELECT c.period_end_date, c.value_usd FROM canonical_financials c"
            " JOIN sec_filings f ON f.filing_id=c.filing_id"
            " WHERE c.ticker=? AND c.statement_type='IS' AND c.line_item='revenue'"
            " AND c.period_type='Y' AND c.value_usd IS NOT NULL"
            " AND f.form_type IN ('10-K','20-F')",
            (ticker,),
        ).fetchall() if statement_type == "CF" else []
    finally:
        conn.close()

    durations_by_end: dict[str, set[int]] = {}
    for row in duration_rows:
        durations_by_end.setdefault(row["period_end_date"], set()).add(int(row["duration_days"]))

    def _matches(duration: int | None) -> bool:
        if duration is None:
            return False
        return 330 <= duration <= 400 if view == "annual" else 70 <= duration <= 110

    period_forms: dict[str, list[str]] = {}
    period_star: set[str] = set()
    records = []
    for row in rows:
        item = row["line_item"]
        if item not in items:
            continue
        if cutoff and row["period_end_date"] < cutoff:
            continue
        period_type = row["period_type"]
        if statement_type == "BS":
            if period_type != "I":
                continue
            if not any(_matches(duration) for duration in durations_by_end.get(row["period_end_date"], ())):
                continue
        else:
            if period_type == "I":
                continue
            if not _matches(row["duration_days"]):
                continue
        form = row["form_type"] or "?"
        base_form = form.upper().split("/")[0]
        annual_forms = (
            ("10-K", "20-F", "40-F")
            if statement_type == "BS" else ("10-K", "20-F")
        )
        if view == "annual" and base_form not in annual_forms:
            continue
        if view == "quarterly" and base_form not in ("10-Q", "6-K"):
            continue
        if (
            statement_type == "BS"
            and view == "quarterly"
            and str(row["fiscal_period"] or "").strip().upper() == "FY"
        ):
            # Quarterly BS view contains true quarterly periods only; do not
            # mix fiscal year-end comparative snapshots into it.
            continue
        try:
            source_value = str(row["source"] or "").upper()
        except Exception:
            source_value = ""
        if source_value == "YAHOO_Q" or "YAHOO_Q" in source_value:
            form = "YAHOO_Q"
        flags = row["quality_flags"] or ""
        period_forms.setdefault(row["period_end_date"], []).append(form)
        if "6K_HTML_UNAUDITED" in flags:
            period_star.add(row["period_end_date"])
        value_usd = float(row["value_usd"])
        fiscal_year = int(row["fiscal_year"]) if row["fiscal_year"] is not None else None
        if item == "eps_diluted" and fiscal_year is not None:
            value_usd /= split_factors.get(fiscal_year, 1.0)
        records.append(
            {
                "date": row["period_end_date"],
                "period_type": period_type,
                "item": item,
                "label": items[item],
                "value_usd": value_usd,
                "unit_basis": row["unit_basis"] or "currency_amount",
                "fiscal_year": fiscal_year,
                "filing_id": row["filing_id"],
                "filed_date": row["filing_filed_date"] or row["filed_date"],
                "accession_number": row["accession_number"],
            }
        )

    warnings: list[str] = []
    model = normalize_capital_model(company["capital_model"] if company else "standard")
    if statement_type == "IS" and model in {"bank", "insurance"}:
        by_date: dict[str, dict] = {}
        for record in records:
            by_date.setdefault(record["date"], {})[record["item"]] = record
        for period_date, values in by_date.items():
            income = values.get("interest_income")
            expense = values.get("interest_expense")
            if income is None or expense is None:
                continue
            nii = float(income["value_usd"]) - float(expense["value_usd"])
            base = income
            records.append({
                "date": period_date,
                "period_type": base["period_type"],
                "item": "net_interest_income",
                "label": items["net_interest_income"],
                "value_usd": nii,
                "unit_basis": "currency_amount",
                "fiscal_year": base["fiscal_year"],
            })
    if statement_type == "CF" and model in {"bank", "insurance"}:
        warnings.append(
            "FINANCIAL model (bank/insurance): FCF/ROIC/DCF ถูกปิดตามนโยบาย I-7 — "
            "ตัวเลขกระแสเงินสด (ถ้ามี) เป็นข้อมูลอ้างอิงเท่านั้น"
        )

    if not records:
        if statement_type == "CF":
            warnings.append("ไม่พบข้อมูลกระแสเงินสดสำหรับ ticker นี้ (อาจเป็น 6-K HTML ที่ไม่มี XBRL)")
        if view == "quarterly":
            warnings.append("ไม่พบงวดรายไตรมาส (70–110 วัน) — ผู้ออก 20-F/6-K อาจรายงานเฉพาะปี/ครึ่งปี")
        return {"has_data": False, "table": pd.DataFrame(), "chart": pd.DataFrame(),
                "warnings": warnings, "view": view, "years": years, "quarters": quarters}

    if view == "quarterly" and quarters:
        latest_periods = sorted({record["date"] for record in records}, reverse=True)[:quarters]
        keep_periods = set(latest_periods)
        records = [record for record in records if record["date"] in keep_periods]

    # ป้ายคอลัมน์: วันที่ปิดงวด + ประเภทเอกสาร (6-K* = HTML unaudited)
    doc_labels: dict[str, str] = {}
    for period, forms in period_forms.items():
        if view == "quarterly" and "6-K" in forms:
            form = "6-K"
        elif view == "annual" and any(value in ("10-K", "20-F") for value in forms):
            form = next(value for value in forms if value in ("10-K", "20-F"))
        else:
            form = Counter(forms).most_common(1)[0][0]
        if form == "6-K" and period in period_star:
            form += "*"
        doc_labels[period] = form

    def _display(record: dict) -> str:
        value = record["value_usd"]
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return "-"
        if record["unit_basis"] == "per_share":
            return f"{value:,.2f}"
        return f"{value / 1_000_000.0:,.2f}"

    for record in records:
        record["column"] = f"{record['date']} ({doc_labels[record['date']]})"
        record["display"] = _display(record)
        record["chart_value"] = (
            None if record["unit_basis"] == "per_share"
            else record["value_usd"] / 1_000_000.0
        )

    # Coalesce records that map to the same formatted header + line item:
    # newest filing (filed_date/accession_number) wins, older non-null values
    # fill items missing from the newest filing.
    deduped_records: dict[tuple, dict] = {}
    for record in sorted(records, key=_filing_sort_key):
        deduped_records[(record["column"], record["item"])] = record
    records = list(deduped_records.values())

    frame = pd.DataFrame(records)
    table = frame.pivot_table(index="label", columns="column", values="display", aggfunc="first")
    ordered_labels = [label for key, label in
                      ((key, items[key]) for key in STATEMENT_ORDER[statement_type])
                      if label in table.index]
    table = table.reindex(ordered_labels)
    table = table[sorted(table.columns, key=lambda column: column.split(" ")[0])]
    table = table.fillna("-")
    table = _coalesce_duplicate_columns(table)
    table.index.name = "Line Item"

    if view == "annual":
        def cagr_for(label: str, years: int) -> str:
            values = {
                record["fiscal_year"]: record["value_usd"]
                for record in records
                if record["label"] == label and record["fiscal_year"] is not None
            }
            if not values:
                return "-"
            latest = max(values)
            start = latest - years
            if start not in values:
                return "-"
            begin, end = values[start], values[latest]
            if begin is None or end is None or begin <= 0 or end <= 0:
                return "-"
            if begin * end < 0:
                # สลับเครื่องหมายระหว่างงวด → CAGR ไม่มีความหมาย
                return "-"
            pct = (end / begin) ** (1.0 / years) - 1.0
            return f"{pct * 100:,.2f}%"

        table["3Y CAGR"] = [cagr_for(label, 3) for label in table.index]
        table["5Y CAGR"] = [cagr_for(label, 5) for label in table.index]

    if view == "annual" and statement_type == "CF":
        revenue_by_date = {
            row["period_end_date"]: float(row["value_usd"])
            for row in revenue_rows
        }
        cf_values: dict[str, dict[str, float]] = {}
        for record in records:
            if record["item"] in ("fcf", "stock_based_comp"):
                cf_values.setdefault(record["date"], {})[record["item"]] = record["value_usd"]
        date_columns = [column for column in table.columns
                        if column not in ("3Y CAGR", "5Y CAGR")]
        real_fcf_row = []
        sbc_pct_row = []
        for column in date_columns:
            day = column.split(" ")[0]
            values = cf_values.get(day, {})
            fcf_value = values.get("fcf")
            sbc_value = values.get("stock_based_comp")
            revenue_value = revenue_by_date.get(day)
            real_value = (
                fcf_value - sbc_value
                if fcf_value is not None and sbc_value is not None else None
            )
            real_fcf_row.append(
                f"{real_value / 1_000_000.0:,.2f}" if real_value is not None else "-"
            )
            sbc_pct_row.append(
                f"{sbc_value / revenue_value * 100:,.2f}%"
                if sbc_value is not None and revenue_value not in (None, 0) else "-"
            )
        real_map = dict(zip(date_columns, real_fcf_row))
        sbc_map = dict(zip(date_columns, sbc_pct_row))
        table.loc["Real FCF (FCF - SBC)"] = [
            real_map.get(column, "-") for column in table.columns
        ]
        # R5.5: Real FCF 3Y/5Y CAGR (แสดงผลล้วน — เกณฑ์เดียวกับตาราง)
        real_by_fy: dict[int, dict[str, float]] = {}
        for record in records:
            if (record["item"] in ("fcf", "stock_based_comp")
                    and record["fiscal_year"] is not None):
                real_by_fy.setdefault(int(record["fiscal_year"]), {})[
                    record["item"]] = record["value_usd"]
        real_series: dict[int, float] = {}
        for _fy, _vals in real_by_fy.items():
            _fcf_v = _vals.get("fcf")
            _sbc_v = _vals.get("stock_based_comp")
            if _fcf_v is not None and _sbc_v is not None:
                real_series[_fy] = _fcf_v - _sbc_v

        def _real_cagr(years: int) -> str:
            if not real_series:
                return "-"
            latest = max(real_series)
            start = latest - years
            if start not in real_series:
                return "-"
            begin, end = real_series[start], real_series[latest]
            if begin <= 0 or end <= 0 or begin * end < 0:
                return "-"
            pct = (end / begin) ** (1.0 / years) - 1.0
            return f"{pct * 100:,.2f}%"

        table.loc["Real FCF (FCF - SBC)", ["3Y CAGR", "5Y CAGR"]] = [
            _real_cagr(3), _real_cagr(5),
        ]
        table.loc["SBC % of Revenue"] = [
            sbc_map.get(column, "-") for column in table.columns
        ]

    if statement_type == "BS":
        chosen = "I"
    else:
        chosen = "Y" if view == "annual" else "Q"

    numeric = frame[frame["period_type"] == chosen].copy()
    numeric = numeric.dropna(subset=["chart_value"])
    pivot = numeric.pivot_table(index="date", columns="item", values="chart_value",
                                aggfunc="first").sort_index()

    chart = pd.DataFrame(index=pivot.index)
    if statement_type == "IS":
        for key in ("revenue", "operating_income", "net_income"):
            if key in pivot:
                chart[items[key]] = pivot[key]
    elif statement_type == "BS":
        if "cash_and_equivalents" in pivot:
            if "short_term_investments" in pivot:
                chart["Cash & ST Inv"] = pivot[
                    ["cash_and_equivalents", "short_term_investments"]
                ].sum(axis=1, skipna=False)
            else:
                chart["Cash & ST Inv"] = pivot["cash_and_equivalents"]
        if "short_term_debt" in pivot or "long_term_debt" in pivot:
            if "short_term_debt" in pivot and "long_term_debt" in pivot:
                chart["Total Debt"] = pivot[
                    ["short_term_debt", "long_term_debt"]
                ].sum(axis=1, skipna=False)
            else:
                # Partial debt components: keep the column but never coerce a
                # missing component to 0.0.
                chart["Total Debt"] = pd.Series(float("nan"), index=pivot.index)
        if "total_equity" in pivot:
            chart["Stockholders' Equity"] = pivot["total_equity"]
    else:
        for key in ("ocf", "capex", "fcf"):
            if key in pivot:
                chart[items[key]] = pivot[key]

    chart.index.name = "period_end"
    return {
        "has_data": True,
        "table": table,
        "chart": chart.round(1),
        "warnings": warnings,
        "period_type": chosen,
        "view": view,
        "years": years,
        "quarters": quarters,
    }


@cache_data_with_db_fingerprint(show_spinner=False)
def latest_audited_period(ticker: str) -> dict | None:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT period_end_date, form_type FROM sec_filings"
            " WHERE ticker=? AND form_type IN ('10-K','20-F')"
            " ORDER BY period_end_date DESC, filed_date DESC LIMIT 1",
            (ticker.upper(),),
        ).fetchone()
        if row is not None:
            return {"period_end": row["period_end_date"], "form": row["form_type"]}
        row = conn.execute(
            "SELECT period_end_date FROM canonical_financials"
            " WHERE ticker=? AND period_type='Y'"
            " ORDER BY period_end_date DESC LIMIT 1",
            (ticker.upper(),),
        ).fetchone()
        if row is not None:
            return {"period_end": row["period_end_date"], "form": "10-K"}
        return None
    finally:
        conn.close()


def _safe_ratio(numerator, denominator, scale: float = 1.0) -> float | None:
    if numerator is None or denominator is None:
        return None
    try:
        numerator = float(numerator)
        denominator = float(denominator)
        if math.isnan(numerator) or math.isnan(denominator) or denominator == 0:
            return None
        return numerator / denominator * scale
    except (TypeError, ValueError, ZeroDivisionError):
        return None


@cache_data_with_db_fingerprint(show_spinner=False)
def load_dual_series(ticker: str, statement_type: str, view: str,
                     years: int | None = None, quarters: int | None = None) -> dict:
    """สร้างซีรีส์กราฟแยกชุด: money / margin / EPS / cash-debt / ratio / shareholder."""
    statement_type = statement_type.upper()
    cutoff = (
        (date.today() - timedelta(days=int(years * 365.25))).isoformat()
        if years else None
    )
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT c.period_end_date, c.period_type, c.statement_type, c.line_item,"
            " c.value_usd, c.value_local, c.reporting_currency, c.duration_days,"
            " c.fiscal_year, c.unit_basis, f.form_type"
            " FROM canonical_financials c"
            " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
            " WHERE c.ticker=? AND c.value_usd IS NOT NULL",
            (ticker.upper(),),
        ).fetchall()
        company = conn.execute(
            "SELECT reporting_currency, capital_model FROM companies WHERE ticker=?",
            (ticker.upper(),),
        ).fetchone()
    finally:
        conn.close()

    split_factors = load_split_factors(ticker)

    def form_ok(row) -> bool:
        form = (row["form_type"] or "").upper().split("/")[0]
        if view == "annual":
            return form in ("10-K", "20-F")
        return form in ("10-Q", "6-K")

    if view == "annual":
        flow = [
            row for row in rows
            if row["statement_type"] in ("IS", "CF")
            and row["period_type"] == "Y"
            and form_ok(row)
            and (cutoff is None or row["period_end_date"] >= cutoff)
        ]
    else:
        flow = [
            row for row in rows
            if row["statement_type"] in ("IS", "CF")
            and row["period_type"] == "Q"
            and form_ok(row)
            and 70 <= (row["duration_days"] or 0) <= 110
            and (cutoff is None or row["period_end_date"] >= cutoff)
        ]

    dates = sorted({row["period_end_date"] for row in flow})
    if view == "quarterly" and quarters:
        dates = dates[-quarters:]
    date_set = set(dates)
    bs_rows = [
        row for row in rows
        if row["statement_type"] == "BS"
        and row["period_type"] == "I"
        and form_ok(row)
        and row["period_end_date"] in date_set
    ]

    values: dict[tuple[str, str, str], float] = {}
    local_values: dict[tuple[str, str, str], float] = {}
    for row in flow + bs_rows:
        key = (row["statement_type"], row["line_item"], row["period_end_date"])
        values[key] = float(row["value_usd"])
        if row["value_local"] is not None:
            local_values[key] = float(row["value_local"])

    def value(statement: str, item: str, period: str):
        return values.get((statement, item, period))

    def local_value(statement: str, item: str, period: str):
        return local_values.get((statement, item, period))

    left = pd.DataFrame(index=dates)
    right = pd.DataFrame(index=dates)
    margin = pd.DataFrame(index=dates)
    eps = pd.DataFrame(index=dates)
    cash_debt = pd.DataFrame(index=dates)
    debt_equity = pd.DataFrame(index=dates)
    shareholder = pd.DataFrame(index=dates)
    payout = pd.DataFrame(index=dates)
    currency = (
        (company["reporting_currency"] if company else None)
        or next((row["reporting_currency"] for row in rows if row["reporting_currency"]), "USD")
    )
    cash_debt_heading = f"{currency} Millions"
    capital_model = company["capital_model"] if company else "standard"

    if statement_type == "IS":
        for label, item in (
            ("Revenue", "revenue"),
            ("Gross Profit", "gross_profit"),
            ("Operating Income", "operating_income"),
            ("Pretax Income", "pretax_income"),
            ("Net Income", "net_income"),
        ):
            left[label] = [((value("IS", item, period) or 0) / 1_000_000.0)
                           if value("IS", item, period) is not None else None
                           for period in dates]
        margin["Gross Margin (%)"] = [
            _safe_ratio(value("IS", "gross_profit", period), value("IS", "revenue", period), 100)
            for period in dates
        ]
        margin["Operating Margin (%)"] = [
            _safe_ratio(value("IS", "operating_income", period), value("IS", "revenue", period), 100)
            for period in dates
        ]
        margin["Net Margin (%)"] = [
            _safe_ratio(value("IS", "net_income", period), value("IS", "revenue", period), 100)
            for period in dates
        ]
        right = margin.copy()
        if any(value("IS", "eps_diluted", period) is not None for period in dates):
            eps_rows = [
                row for row in flow
                if row["statement_type"] == "IS" and row["line_item"] == "eps_diluted"
            ]
            eps_year = {
                row["period_end_date"]: int(row["fiscal_year"])
                for row in eps_rows if row["fiscal_year"] is not None
            }
            eps["Diluted EPS (USD)"] = [
                value("IS", "eps_diluted", period) / split_factors.get(
                    eps_year.get(period, 0), 1.0
                ) if value("IS", "eps_diluted", period) is not None else None
                for period in dates
            ]
            right["Diluted EPS (USD)"] = eps["Diluted EPS (USD)"]

    elif statement_type == "BS":
        for label, item in (
            ("Total Assets", "total_assets"),
            ("Total Liabilities", "total_liabilities"),
            ("Total Equity", "total_equity"),
        ):
            left[label] = [((value("BS", item, period) or 0) / 1_000_000.0)
                           if value("BS", item, period) is not None else None
                           for period in dates]

        cash_values = []
        debt_values = []
        cash_usd_values = []
        debt_usd_values = []
        de_values = []
        for period in dates:
            cash = local_value("BS", "cash_and_equivalents", period)
            short_debt = local_value("BS", "short_term_debt", period)
            long_debt = local_value("BS", "long_term_debt", period)
            debt = (
                short_debt + long_debt
                if short_debt is not None and long_debt is not None else None
            )
            equity = local_value("BS", "total_equity", period)
            if equity is None:
                equity = value("BS", "total_equity", period)
            cash_values.append(cash / 1_000_000.0 if cash is not None else None)
            debt_values.append(debt / 1_000_000.0 if debt is not None else None)
            cash_usd = value("BS", "cash_and_equivalents", period)
            short_usd = value("BS", "short_term_debt", period)
            long_usd = value("BS", "long_term_debt", period)
            debt_usd = (
                short_usd + long_usd
                if short_usd is not None and long_usd is not None else None
            )
            cash_usd_values.append(
                cash_usd / 1_000_000.0 if cash_usd is not None else None
            )
            debt_usd_values.append(
                debt_usd / 1_000_000.0 if debt_usd is not None else None
            )
            de_values.append(_safe_ratio(debt, equity, 100) if debt is not None else None)
        cash_debt["Cash & Equivalents"] = cash_values
        cash_debt["Total Debt"] = debt_values
        # Canonical main Balance Sheet chart: exact 5-series left-to-right order.
        left["Cash & Equivalents"] = cash_usd_values
        left["Total Debt"] = debt_usd_values
        debt_equity["Debt-to-Equity (%)"] = de_values
        right["Cash & Equivalents"] = cash_values
        right["Total Debt"] = debt_values
        right["D/E Ratio"] = de_values

    else:  # CF
        for label, item in (
            ("Operating Cash Flow", "ocf"),
            ("Free Cash Flow", "fcf"),
            ("CapEx", "capex"),
            ("Investing Cash Flow", "investing_cash_flow"),
            ("Financing Cash Flow", "financing_cash_flow"),
        ):
            left[label] = [((value("CF", item, period) or 0) / 1_000_000.0)
                           if value("CF", item, period) is not None else None
                           for period in dates]
        def local_or_usd(item: str, period: str) -> float | None:
            local = local_value("CF", item, period)
            return local if local is not None else value("CF", item, period)

        shareholder["Dividends Paid"] = [
            local_or_usd("dividends_paid", period) / 1_000_000.0
            if local_or_usd("dividends_paid", period) is not None else None
            for period in dates
        ]
        shareholder["Buybacks"] = [
            local_or_usd("buybacks", period) / 1_000_000.0
            if local_or_usd("buybacks", period) is not None else None
            for period in dates
        ]
        shareholder["Free Cash Flow (FCF)"] = [
            local_or_usd("fcf", period) / 1_000_000.0
            if local_or_usd("fcf", period) is not None else None
            for period in dates
        ]
        payout = shareholder.copy()
        payout["Net Income"] = [
            (local_value("IS", "net_income", period)
             if local_value("IS", "net_income", period) is not None
             else value("IS", "net_income", period)) / 1_000_000.0
            if (local_value("IS", "net_income", period) is not None
                or value("IS", "net_income", period) is not None) else None
            for period in dates
        ]
        right["FCF Margin (%)"] = [
            _safe_ratio(value("CF", "fcf", period),
                        value("IS", "revenue", period), 100)
            for period in dates
        ]
        right["FCF Conversion (%)"] = [
            _safe_ratio(value("CF", "fcf", period),
                        value("IS", "net_income", period), 100)
            for period in dates
        ]

    left = left.dropna(how="all")
    right = right.dropna(how="all")
    margin = margin.dropna(how="all")
    eps = eps.dropna(how="all")
    cash_debt = cash_debt.dropna(how="all")
    debt_equity = debt_equity.dropna(how="all")
    shareholder = shareholder.dropna(how="all")
    payout = payout.dropna(how="all")
    return {
        "left": left,
        "right": right,
        "margin": margin,
        "eps": eps,
        "cash_debt": cash_debt,
        "debt_equity": debt_equity,
        "shareholder": shareholder,
        "payout": payout,
        "capital_model": capital_model,
        "currency": currency,
        "cash_debt_heading": cash_debt_heading,
        "dates": dates,
    }


@cache_data_with_db_fingerprint(show_spinner=False)
def load_yahoo_dividend_snapshot(ticker: str) -> dict | None:
    """Read display-only Yahoo dividend snapshot from market_daily."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT price_date, yahoo_dividend_yield_pct, yahoo_dividend_rate,"
            " yahoo_five_year_avg_yield_pct, yahoo_ex_dividend_date"
            " FROM market_daily WHERE ticker=?"
            " ORDER BY price_date DESC LIMIT 1",
            (ticker.upper(),),
        ).fetchone()
        return dict(row) if row is not None else None
    except Exception:
        return None
    finally:
        conn.close()


@cache_data_with_db_fingerprint(show_spinner=False)
def load_dividend_history(ticker: str) -> list[dict]:
    """Read display-only yfinance dividend history rows from SQLite."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT ex_date, fiscal_year, amount, currency, price_on_ex_date,"
            " price_date_used, yield_on_ex_date_pct, pay_date, source, fetched_at"
            " FROM dividend_history WHERE ticker=? AND source='yfinance'"
            " ORDER BY ex_date DESC",
            (ticker.upper(),),
        ).fetchall()
        return [dict(row) for row in rows]
    except Exception:
        return []
    finally:
        conn.close()


def _dividend_number_text(value, decimals: int = 2) -> str:
    try:
        if value is None or pd.isna(value):
            return "-"
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    return f"{number:,.{decimals}f}"


def build_dividend_annual_summary(rows: list[dict]) -> pd.DataFrame:
    """Build the Yahoo Display-Only annual summary frame (no SEC inputs)."""
    columns = ["Year", "Annual DPS", "Dividends Count",
               "Year-End Price", "Annual Yield %"]
    if not rows:
        return pd.DataFrame(columns=columns)
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        year = row.get("fiscal_year")
        if year is None:
            ex_date = str(row.get("ex_date") or "")
            year = ex_date[:4] if len(ex_date) >= 4 else None
        try:
            year = int(year) if year is not None else None
        except (TypeError, ValueError):
            year = None
        if year is None:
            continue
        grouped.setdefault(year, []).append(row)
    summary_rows = []
    for year in sorted(grouped, reverse=True):
        items = sorted(
            grouped[year],
            key=lambda item: str(item.get("ex_date") or ""),
        )
        amounts = [
            float(item["amount"]) for item in items
            if item.get("amount") is not None
        ]
        annual_dps = sum(amounts) if amounts else None
        last_price = None
        for item in reversed(items):
            if item.get("price_on_ex_date") is not None:
                last_price = float(item["price_on_ex_date"])
                break
        annual_yield = (
            annual_dps / last_price * 100.0
            if annual_dps is not None and last_price and last_price > 0 else None
        )
        summary_rows.append({
            "Year": year,
            "Annual DPS": _dividend_number_text(annual_dps, 2),
            "Dividends Count": len(items),
            "Year-End Price": _dividend_number_text(last_price, 2),
            "Annual Yield %": (
                f"{annual_yield:,.2f}%" if annual_yield is not None else "-"
            ),
        })
    return pd.DataFrame(summary_rows, columns=columns)


def build_dividend_payout_frame(rows: list[dict]) -> pd.DataFrame:
    """Build the Yahoo Display-Only per-payout table; pay_date is never invented."""
    columns = ["Ex-Date", "Pay Date (N/A)", "Amount", "Currency",
               "Price on Ex-Date", "Yield on Ex-Date (%)"]
    display = []
    for row in sorted(rows, key=lambda item: str(item.get("ex_date") or ""),
                      reverse=True):
        display.append({
            "Ex-Date": str(row.get("ex_date") or "N/A"),
            "Pay Date (N/A)": str(row.get("pay_date") or "N/A"),
            "Amount": _dividend_number_text(row.get("amount"), 2),
            "Currency": str(row.get("currency") or "N/A"),
            "Price on Ex-Date": _dividend_number_text(
                row.get("price_on_ex_date"), 2
            ),
            "Yield on Ex-Date (%)": (
                f"{float(row['yield_on_ex_date_pct']):,.2f}%"
                if row.get("yield_on_ex_date_pct") is not None else "-"
            ),
        })
    return pd.DataFrame(display, columns=columns)


@cache_data_with_db_fingerprint(show_spinner=False)
def cached_default_valuation(ticker: str) -> dict | None:
    try:
        return value_stock(ticker).to_dict()
    except Exception:
        return None


@cache_data_with_db_fingerprint(show_spinner=False)
def cached_valuation(
    ticker: str,
    growth_pct: float,
    terminal_pct: float,
    discount_pct: float,
    years: int,
    graham_growth_pct: float,
    use_real_fcf: bool = True,
    cost_of_equity_pct: float | None = None,
    group_growth_pct: float | None = None,
    target_pb: float | None = None,
    target_ev_ebitda: float = 12.0,
    target_p_ffo: float = 15.0,
    roe_override: float | None = None,
) -> dict | None:
    try:
        params = ValuationParams(
            growth_rate=growth_pct / 100.0,
            terminal_growth=terminal_pct / 100.0,
            discount_rate=discount_pct / 100.0,
            years=int(years),
            graham_growth=graham_growth_pct,
            use_real_fcf=bool(use_real_fcf),
            cost_of_equity=((cost_of_equity_pct / 100.0)
                            if cost_of_equity_pct is not None else None),
            group_growth=((group_growth_pct / 100.0)
                          if group_growth_pct is not None else None),
            target_pb=target_pb,
            target_ev_ebitda=float(target_ev_ebitda),
            target_p_ffo=float(target_p_ffo),
            roe_override=roe_override,
        )
        return value_stock(ticker, params).to_dict()
    except Exception:
        return None


@cache_data_with_db_fingerprint(show_spinner=False)
def cached_dcf_fair_value(ticker: str, mode: str | None = None) -> dict | None:
    try:
        return calculate_dcf_fair_value(ticker, mode=mode)
    except Exception:
        return None


@cache_data_with_db_fingerprint(ttl=3600, show_spinner=False)
def cached_sector_fair_value(ticker: str) -> dict | None:
    try:
        return calculate_sector_fair_value(ticker)
    except Exception:
        return None


def cached_saved_valuation(ticker: str) -> dict | None:
    """Valuation using the ticker's saved assumptions when present."""
    saved = load_ticker_assumptions(ticker)
    if not saved:
        return cached_default_valuation(ticker)
    base = cached_default_valuation(ticker)
    if base is None:
        return None
    assumptions = base.get("dcf_assumptions") or {}
    growth = saved.get("dcf_growth_rate")
    discount = saved.get("discount_rate")
    terminal = saved.get("terminal_growth")
    growth = (float(growth) * 100 if growth is not None
              else float((assumptions.get("growth") or 0.10)) * 100)
    discount = (float(discount) * 100 if discount is not None
                else float((assumptions.get("discount_rate") or 0.10)) * 100)
    terminal = (float(terminal) * 100 if terminal is not None
                else float((assumptions.get("terminal_growth") or 0.025)) * 100)
    years = int(assumptions.get("years") or 5)
    graham = saved.get("graham_growth_g")
    if graham is None:
        graham = base.get("graham_growth_pct")
    graham = float(min(max(graham if graham is not None else 8.0, -5.0), 25.0))
    return cached_valuation(
        ticker, growth, terminal, discount, years, graham,
        use_real_fcf=bool(saved.get("use_real_fcf", 1)),
    )


@cache_data_with_db_fingerprint(show_spinner=False)
def cached_rank(criterion: str) -> list[dict]:
    return rank_stocks(criterion)


@cache_data_with_db_fingerprint(show_spinner=False)
def cached_value_all() -> list[dict]:
    return [item.to_dict() for item in value_all()]


def _ranking_business_type(meta: dict, extras: dict) -> str:
    """'Sector · Industry' standard; SIC fallback only when sector/industry missing."""
    sector = str((extras or {}).get("sector") or "").strip()
    industry = str((extras or {}).get("industry") or "").strip()
    if sector and industry:
        return f"{sector} · {industry}"
    sic_code = str(meta.get("sic_code") or "").strip()
    sic_description = " ".join(str(meta.get("sic_description") or "").split())
    if sic_description and sic_code:
        return f"SIC {sic_code} · {sic_description}"
    if sic_description:
        return f"SIC · {sic_description}"
    if sic_code:
        return f"SIC {sic_code}"
    return "N/A"


def _ranking_snapshot_extras() -> dict[str, dict]:
    """Latest __YAHOO_SNAPSHOT_JSON__ extras per ticker (read-only)."""
    extras_by_ticker: dict[str, dict] = {}
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT ticker, quality_notes FROM market_daily"
            " WHERE quality_notes LIKE '%__YAHOO_SNAPSHOT_JSON__%'"
            " ORDER BY ticker, price_date DESC"
        ).fetchall()
    finally:
        conn.close()
    for row in rows:
        ticker = str(row["ticker"] or "").upper()
        if ticker in extras_by_ticker:
            continue
        parsed = _parse_yahoo_snapshot_note(row["quality_notes"])
        if isinstance(parsed, dict):
            extras_by_ticker[ticker] = parsed
    return extras_by_ticker


@cache_data_with_db_fingerprint(show_spinner=False)
def cached_ranking_scorecard() -> list[dict]:
    """New 4-category scorecard rows for Stock Ranking (computed from DB/SEC only)."""
    conn = get_connection()
    try:
        meta_rows = conn.execute(
            "SELECT ticker, company_name, security_type, capital_model,"
            " sic_code, sic_description FROM companies WHERE is_active=1 ORDER BY ticker"
        ).fetchall()
        metas = {str(r["ticker"]).upper(): dict(r) for r in meta_rows}
        quarterly = {t: load_quarterly_growth(conn, t) for t in metas}
        fcf = {t: load_fcf_continuity(conn, t) for t in metas}
    finally:
        conn.close()
    valuations = {
        str(item.ticker or "").upper(): item.to_dict()
        for item in (value_all() or [])
    }
    extras_map = _ranking_snapshot_extras()
    rows: list[dict] = []
    for ticker, meta in metas.items():
        valuation = valuations.get(ticker) or {}
        business_type = _ranking_business_type(meta, extras_map.get(ticker) or {})
        rows.append(build_scorecard_row(
            ticker, meta, valuation, quarterly.get(ticker) or {},
            fcf.get(ticker) or {}, business_type,
        ))
    return sort_ranking_rows(rows, "composite")


@st.cache_data(show_spinner=False)
def logo_bytes(ticker: str) -> bytes | None:
    path = LOGO_DIR / f"{ticker.upper()}.png"
    if not path.exists():
        return None
    data = path.read_bytes()
    try:
        image = Image.open(io.BytesIO(data))
        if min(image.size) < 48:
            return None
    except Exception:
        return None
    return data


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def format_net_debt_state(valuation: dict) -> str | None:
    """R5.4 — ข้อความ Net Debt 3 สถานะ (None = แสดงตัวเลขตามปกติ)

    - หนี้ $0 (ไม่มีหนี้จริง)          : แถว explicit zero + NO_DEBT_CONCEPT_IN_BS
    - N/A (รายการหนี้ไม่รู้จัก/คนละงวด) : net_debt=None
    """
    flags = list(valuation.get("debt_component_flags") or [])
    if "NO_DEBT_CONCEPT_IN_BS" in flags:
        if "CROSS_CHECK_WARNING" in flags:
            return "หนี้ $0 ⚠ (residual หนี้สินเกินเกณฑ์ — ตรวจสอบ)"
        return "หนี้ $0 (ไม่มีหนี้จริง)"
    if valuation.get("net_debt") is None:
        if "DEBT_PERIOD_MISMATCH" in flags:
            return "N/A (ข้อมูลหนี้/เงินสดคนละงวด >365 วัน)"
        return "N/A (พบรายการหนี้ไม่รู้จักหรือข้อมูลคนละงวด)"
    return None


# R5.4-ROIIC: caption บนการ์ด ROIIC เมื่อ guard กัน ΔIC เล็ก/ฐานไม่ปกติ
_ROIIC_FLAG_CAPTIONS = {
    "ROIIC_DELTA_IC_TOO_SMALL": "ΔIC < 5% ของฐานลงทุน — ค่าไม่น่าเชื่อถือ",
    "ROIIC_NONPOSITIVE_IC_START": "Invested Capital ต้นงวด ≤ 0 — คำนวณไม่ได้",
}


def model_metric_cards(valuation: dict) -> list[tuple[str, str]]:
    """Return model-specific SEC metric cards for the Valuation Engine."""
    model = normalize_capital_model(valuation.get("capital_model"))
    is_bdc_valuation = bool(valuation.get("is_bdc")) or is_bdc_company(
        valuation.get("ticker"), valuation.get("sic_code"),
        valuation.get("sic_description"),
    )
    if is_bdc_valuation:
        return [
            (BDC_CAPITAL_MODEL_LABEL, "P/B & Yield"),
            ("P/B", format_metric(valuation.get("pb_ratio"), "ratio")),
            ("Net Investment Income (NII)",
             format_enterprise_value(valuation.get("net_interest_income"))),
            ("NAV / Share",
             format_metric(valuation.get("nav_per_share"), "price")),
            ("Dividend Yield (%)",
             format_metric(valuation.get("dividend_yield_pct"), "percent")),
            ("ROE (%)", format_metric(valuation.get("roe_pct"), "percent")),
            ("P/E", format_metric(valuation.get("trailing_pe"), "ratio")),
            ("Portfolio Gains/Losses",
             format_enterprise_value(valuation.get("portfolio_gains_losses_ttm"))),
            ("Leverage (Debt/Equity)",
             format_metric(valuation.get("bdc_leverage_ratio"), "ratio")),
        ]
    if model in {"bank", "insurance"}:
        cards = [
            ("NII", format_enterprise_value(valuation.get("net_interest_income"))),
            ("NIM (%)", format_metric(valuation.get("nim_pct"), "percent")),
            ("ROA (%)", format_metric(valuation.get("roa_pct"), "percent")),
            ("Provision for Credit Losses",
             format_enterprise_value(valuation.get("provision_credit_losses_ttm"))),
        ]
        if model == "insurance":
            cards += [
                ("Premiums Earned", format_enterprise_value(valuation.get("premiums_earned_ttm"))),
                ("Policyholder Benefits & Claims",
                 format_enterprise_value(valuation.get("policy_claims_benefits_ttm"))),
            ]
        return cards
    if model == "utility":
        return [
            ("OCF Yield (%)", format_metric(valuation.get("ocf_yield_pct"), "percent")),
            ("Interest Coverage (x)", format_metric(valuation.get("interest_coverage"), "ratio")),
            ("OCF / Total Debt", format_metric(valuation.get("ocf_to_debt"), "ratio")),
        ]
    if model == "reit":
        return [
            ("FFO (TTM)", format_enterprise_value(valuation.get("ffo_ttm"))),
            ("AFFO (TTM)", format_enterprise_value(valuation.get("affo_ttm"))),
            ("P/FFO", format_metric(valuation.get("p_ffo"), "ratio")),
            ("P/AFFO", format_metric(valuation.get("p_affo"), "ratio")),
            ("AFFO Payout (%)", format_metric(valuation.get("affo_payout_pct"), "percent")),
            ("Net Debt / EBITDA", format_metric(valuation.get("net_debt_to_ebitda"), "ratio")),
        ]
    return []


def display_number(value) -> str:
    if value is None:
        return "-"
    try:
        if math.isnan(float(value)):
            return "-"
    except (TypeError, ValueError):
        return "-"
    return f"{float(value):,.2f}"


def display_percent(value) -> str:
    if value is None:
        return "-"
    try:
        if math.isnan(float(value)):
            return "-"
    except (TypeError, ValueError):
        return "-"
    return f"{float(value) * 100:,.2f}%"


def format_percent_points(value) -> str:
    """Format an already-percent value (e.g. 25.34) with exactly two decimals."""
    if value is None:
        return "N/A"
    try:
        if math.isnan(float(value)):
            return "N/A"
    except (TypeError, ValueError):
        return "N/A"
    return f"{float(value):,.2f}%"


def format_metric(value, style: str = "number") -> str:
    if value is None:
        return "N/A"
    if style == "price":
        return f"${value:,.2f}"
    if style == "percent":
        return f"{value:.2f}%"
    if style == "percent_signed":
        return f"{value:+.2f}%"
    if style == "ratio":
        return f"{value:,.2f}"
    return f"{value:,.2f}"


def ranking_frame(rows: list[dict], criterion: str) -> pd.DataFrame:
    percent = criterion in ("margin_of_safety", "roic", "roe")
    display = []
    for row in rows:
        value = row["value"]
        if value is None:
            text = "N/A"
        elif percent:
            text = f"{value * 100:,.2f}%"
        else:
            text = f"{value:,.2f}"
        display.append(
            {
                "Rank": row["rank"],
                "Ticker": row["ticker"],
                RANKING_LABELS.get(criterion, criterion): text,
                "Price": format_metric(row["price"], "price"),
                "Model": format_capital_model(row["capital_model"]),
                "N/A reason": row.get("na_reason") or "",
            }
        )
    return pd.DataFrame(display)


def _log_product_summary_failure(
    ticker: str,
    stage: str,
    reason: str | None = None,
    exc: Exception | None = None,
    accession_number: str | None = None,
) -> None:
    logger = getattr(product_summary, "log_product_summary_error", None)
    if not callable(logger):
        return
    try:
        logger(
            ticker=ticker, stage=stage, reason=reason, exc=exc,
            accession_number=accession_number,
        )
    except Exception:
        pass


def _has_current_product_summary(ticker: str) -> bool:
    """True when a valid cache record exists for the latest annual accession."""
    normalized = str(ticker or "").strip().upper()
    try:
        record = getattr(product_summary, "_cached_current_summary", None)
        if callable(record):
            cached = record(normalized)
        else:
            meta = filing_text.get_latest_annual_filing_metadata(normalized) or {}
            accession = str(meta.get("accession_number") or "").strip()
            cached = (
                product_summary.load_cached_summary(normalized, accession)
                if accession else None
            )
        if not isinstance(cached, dict) or not cached:
            return False
        summaries = cached.get("summaries") or {}
        if not isinstance(summaries, dict):
            return False
        return any(
            isinstance(groups, dict) and any(bool(bullets) for bullets in groups.values())
            for groups in summaries.values()
        )
    except Exception:
        return False


def _emit_phase1_progress(
    progress_callback, index: int, total: int, ticker: str, message: str
) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback(index, total, ticker, message)
    except TypeError:
        try:
            progress_callback(index, total, ticker)
        except Exception:
            pass
    except Exception:
        pass


def ingest_ticker(ticker: str, force_refresh: bool = False) -> tuple[dict, dict]:
    """Single-ticker unified refresh: SEC filings then market + dividends."""
    normalized = str(ticker or "").strip().upper()
    if is_read_only():
        return (
            {"ticker": normalized, "gate": "READ_ONLY", "filings": 0,
             "canonical_rows": 0, "metrics": 0,
             "errors": ["read-only mode — ปิดการเขียน DB/ingest"]},
            {"pipeline": "market_daily", "rows": 0, "dividend_rows": 0,
             "errors": ["read-only mode"], "skipped": True,
             "reason": "read_only"},
        )
    stats = pipeline_registry_sec(normalized, force_refresh=force_refresh)
    if isinstance(stats, dict) and not (
        skip_enabled("STOCK_APP_SKIP_ADR_SYNC")
        or skip_enabled("STOCK_APP_SKIP_YAHOO_SNAPSHOT")
    ):
        try:
            adr_result = ingestor.auto_sync_adr(
                normalized, force=bool(force_refresh)
            )
            if adr_result and not adr_result.get("skipped"):
                stats["adr_sync"] = adr_result
        except Exception as exc:
            stats["adr_sync"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}",
            }
    if isinstance(stats, dict):
        gate = str(stats.get("gate") or "").strip().upper()
        deferred = bool(product_summary.ingest_summaries_deferred())
        if (
            gate == "ALREADY"
            and stats.get("product_summary") is None
            and not deferred
            and not _has_current_product_summary(normalized)
        ):
            try:
                stats["product_summary"] = product_summary.generate_product_description(
                    normalized, force=False
                )
            except Exception as exc:
                stats["product_summary"] = {
                    "ok": False, "error": f"{type(exc).__name__}: {exc}",
                }
                _log_product_summary_failure(
                    normalized, "already_auto_summarize",
                    reason=str(exc), exc=exc,
                )
        elif "product_summary" not in stats:
            try:
                stats["product_summary"] = product_summary.generate_product_description(
                    normalized, force=bool(force_refresh)
                )
            except Exception as exc:
                stats["product_summary"] = {
                    "ok": False, "error": f"{type(exc).__name__}: {exc}",
                }
                _log_product_summary_failure(
                    normalized, "ingest_auto_summarize",
                    reason=str(exc), exc=exc,
                )
    gate = str((stats or {}).get("gate") or "").strip().upper()
    if (
        gate == "ALREADY"
        and not force_refresh
        and market_daily_is_fresh(normalized)
    ):
        market = {
            "pipeline": "market_daily",
            "rows": 0,
            "dividend_rows": 0,
            "errors": [],
            "api": {},
            "skipped": True,
            "reason": "fresh_within_1h_ttl",
        }
    else:
        market = pipeline_market_daily([normalized])
    st.cache_data.clear()
    try:
        cached_ai_preview_context.clear()
    except Exception:
        pass
    return stats, market


STOCK_ANALYSIS_TAB_LABELS = [
    "Overview", "งบการเงิน", "เจาะลึกรายได้และมาร์จิ้น",
    "Valuation Engine", "ข่าว", "AI Analysis",
    "📄 Export PDF",
]
STOCK_ACTIVE_TAB_KEY = "stock_analysis_active_tab"


def invalidate_ticker_caches() -> None:
    """Clear cached company/ticker list + dependent data right after writes."""
    try:
        load_companies.clear()
    except Exception:
        pass
    try:
        st.cache_data.clear()
    except Exception:
        pass
    try:
        cached_ai_preview_context.clear()
    except Exception:
        pass


@cache_data_with_db_fingerprint(ttl=300, show_spinner=False)
def cached_data_health_rows() -> list:
    """Snapshot Data Health — read-only เหนือ DB + calc_engine (cache 5 นาที)."""
    from src import data_health
    return data_health.data_health_rows()


# R5.7: flag หลังบ้าน → คำอ่านสั้น (ไม่ตัดท้ายคำ) — ชื่อดิบครบอยู่ในรายละเอียด
_FLAG_SHORT_NAMES = {
    "DEBT_PARTIAL_COMPONENT": "หนี้แยกส่วน (บางส่วน)",
    "DEBT_ADDITIVE": "หนี้รวมหลายบรรทัด",
    "DEBT_TAG_COMPETITION": "หนี้หลาย tag แข่งกัน",
    "CASH_FROM_CF_ENDING_CASH_INCL_RESTRICTED": "เงินสดจาก CF (รวม restricted)",
    "NO_DEBT_CONCEPT_IN_BS": "ไม่มีคอนเซ็ปต์หนี้ใน BS (ศูนย์จริง)",
    "DEBT_FREE_VERIFIED": "ยืนยันปลอดหนี้",
    "CROSS_CHECK_WARNING": "ยอดหนี้แย้งกับ BS",
    "DEBT_PERIOD_MISMATCH": "งวดหนี้ไม่ตรงกัน",
    "STALE_CASH_COMPONENT": "เงินสดค้าง >365 วัน",
    "STALE_DEBT_COMPONENT": "หนี้ค้าง >365 วัน",
    "REPO_EXCLUDED_FROM_SHORT_TERM_DEBT": "ตัด repo ออกจากหนี้สั้น",
    "FY_PROXY_FALLBACK": "TTM ใช้ตัวแทนงบปี",
    "FY_PROXY_TTM": "TTM ใช้ตัวแทนงบปี",
    "6K_HTML_UNAUDITED": "6-K ไม่ได้สอบบัญชี",
    "FCF_MISSING": "FCF ขาด",
    "FCF_OR_MARKET_CAP_MISSING": "FCF/MarketCap ขาด",
    "SBC_MISSING": "SBC ขาด",
    "DA_MISSING": "D&A ขาด",
    "FX_MISSING": "FX ขาด",
    "FX_PARENT_WINDOW": "FX ใช้หน้าต่างแม่",
    "LOW_WACC_G_SPREAD": "WACC ใกล้ g",
    "MODEL_NOT_MEANINGFUL": "โมเดลไม่เหมาะ",
    "tax_wacc_normalized_etr_proxy": "Tax ใช้ ETR เฉลี่ย",
    "tax_interest_normalized_etr_proxy": "Tax ดอกเบี้ยใช้ ETR เฉลี่ย",
    "capex_scope=ppe_only_proxy": "CapEx เฉพาะ PP&E",
    "interest_source=accounting_proxy": "ดอกเบี้ยใช้ proxy งบ",
    "sbc_tax_shield_unverified": "SBC ไม่มี tax shield",
    "Q4_DERIVED": "Q4 คำนวณย้อน",
    "SUPERSEDED": "ถูกแทนที่",
    "EXPLICIT_ZERO": "ศูนย์จริง (explicit)",
}


def _flag_short(code: str) -> str:
    return _FLAG_SHORT_NAMES.get(str(code).strip(), str(code).strip())


def _flag_text_short(raw: str) -> str:
    """'a:x,y' หรือ 'A,B' → คำอ่านสั้นคั่น '; '."""
    if not raw or raw == "-":
        return "-"
    parts: list[str] = []
    for chunk in str(raw).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" in chunk and chunk.split(":")[0].isupper():
            key, vals = chunk.split(":", 1)
            parts.append(_flag_short(key))
        else:
            parts.append(_flag_short(chunk))
    # dedupe รักษาลำดับ
    seen: set[str] = set()
    out = []
    for part in parts:
        if part not in seen:
            seen.add(part)
            out.append(part)
    return "; ".join(out) or "-"


def _dh_pill(category: str) -> str:
    cls = {
        "OK": "green", "ตาม design": "slate",
        "เช็ก tag": "red", "อาจหลุด sync": "red", "เช็ก EDGAR": "red",
    }.get(category, "slate")
    return f'<span class="fin-pill {cls}">{category}</span>'


def render_data_health_page() -> None:
    """R5.7: หน้า 'สถานะข้อมูล' เป็นเมนู Sidebar (read-only — ไม่เขียน DB)."""
    from src import data_health

    st.markdown("### 🩺 สถานะข้อมูล (Data Health)")
    st.caption(
        "อ่านอย่างเดียวจาก `data/stock_analysis.db` + `calc_engine` (ค่า live) — "
        "หน้านี้ไม่มีการเขียน/แก้ไขข้อมูลใด ๆ"
    )
    rows = cached_data_health_rows()
    kpi = data_health.data_health_kpi(rows)

    # การ์ดสรุป 4 ใบ (สีตามสถานะ)
    _total_card = (
        f'<div class="fin-dh-card fin-dh-total"><div class="fin-dh-title">'
        f'ทั้งหมด</div><div class="fin-dh-val tabular">{kpi["total"]}</div>'
        f'<div class="fin-dh-sub">tickers ในระบบ</div></div>'
    )
    _ok_card = (
        f'<div class="fin-dh-card fin-dh-good"><div class="fin-dh-title">OK</div>'
        f'<div class="fin-dh-val tabular">{kpi["ok"]}</div>'
        f'<div class="fin-dh-sub">ข้อมูลสด ครบ ไม่มี flag</div></div>'
    )
    _design_card = (
        f'<div class="fin-dh-card fin-dh-mid"><div class="fin-dh-title">'
        f'ตาม design</div><div class="fin-dh-val tabular">{kpi["design"]}</div>'
        f'<div class="fin-dh-sub">ข้อจำกัดต้นทาง / โมเดล (โดยการออกแบบ)</div></div>'
    )
    _check_cls = "fin-dh-good" if kpi["check"] == 0 else "fin-dh-bad"
    _check_card = (
        f'<div class="fin-dh-card {_check_cls}"><div class="fin-dh-title">'
        f'ต้องตรวจสอบ</div><div class="fin-dh-val tabular">{kpi["check"]}</div>'
        f'<div class="fin-dh-sub">'
        f'{"ไม่มีรายการค้าง" if kpi["check"] == 0 else "มีรายการที่ต้องตรวจ"}</div></div>'
    )
    st.markdown(
        f'<div class="fin-dh-grid">{_total_card}{_ok_card}'
        f'{_design_card}{_check_card}</div>',
        unsafe_allow_html=True,
    )

    col_filter, col_search, col_refresh = st.columns([2, 2, 1])
    with col_filter:
        category_filter = st.selectbox(
            "หมวด",
            ["ทั้งหมด", "ต้องตรวจสอบ", "อาจหลุด Sync", "Tag หาย", "DEGRADED"],
            key="data_health_filter",
        )
    with col_search:
        search = st.text_input("ค้นหา Ticker / บริษัท", key="data_health_search")
    with col_refresh:
        st.write("")
        if st.button("Refresh", key="data_health_refresh",
                     help="คำนวณสถานะใหม่จาก DB (ไม่อัปเดตข้อมูล SEC)"):
            cached_data_health_rows.clear()
            st.rerun()

    frame = data_health.data_health_frame(rows)
    if category_filter == "ต้องตรวจสอบ":
        frame = [r for r in frame if r["หมวด"] in data_health.CHECK_CATEGORIES]
    elif category_filter == "อาจหลุด Sync":
        frame = [r for r in frame if r["หมวด"] == data_health.CATEGORY_SYNC]
    elif category_filter == "Tag หาย":
        frame = [r for r in frame if r["หมวด"] == data_health.CATEGORY_TAG]
    elif category_filter == "DEGRADED":
        frame = [r for r in frame if r["DEGRADED"] != "-"]
    if search.strip():
        token = search.strip().upper()
        frame = [
            r for r in frame
            if token in r["Ticker"] or token in str(r["บริษัท"]).upper()
        ]

    # HTML table: sticky Ticker + pill + flag อ่านสั้น (R5.7)
    head = (
        '<div class="fin-table-card"><div class="fin-table-scroll">'
        '<table class="fin-table fin-dh-table"><thead><tr>'
        '<th class="fin-label-head">Ticker</th>'
        '<th>บริษัท</th><th>หมวด</th>'
        '<th>BS ล่าสุด</th><th>IS ล่าสุด</th><th>CF ล่าสุด</th>'
        '<th>วันยื่นล่าสุด</th><th>แหล่ง</th><th>TTM</th>'
        '<th>Flags (อ่านสั้น)</th><th>DEGRADED</th>'
        '</tr></thead><tbody>'
    )
    body_rows: list[str] = []
    for r in frame:
        flags_short = _flag_text_short(
            f"{r['fallback_flags']};{r['debt flags (live)']}"
            if r["fallback_flags"] != "-" or r["debt flags (live)"] != "-"
            else "-"
        )
        degraded_short = (
            _flag_text_short(r["DEGRADED"]) if r["DEGRADED"] != "-" else "-"
        )
        body_rows.append(
            "<tr>"
            f'<td class="fin-label"><strong>{r["Ticker"]}</strong>'
            f'<span class="fin-pill-block">{_dh_pill(r["หมวด"])}</span></td>'
            f'<td>{r["บริษัท"]}</td><td>{_dh_pill(r["หมวด"])}</td>'
            f'<td>{r["BS ล่าสุด"]}</td><td>{r["IS ล่าสุด"]}</td>'
            f'<td>{r["CF ล่าสุด"]}</td><td>{r["วันยื่นล่าสุด"]}</td>'
            f'<td>{r["แหล่ง"]}</td><td>{r["ttm"]}</td>'
            f'<td class="fin-dh-flags">{flags_short}</td>'
            f'<td class="fin-dh-flags">{degraded_short}</td>'
            "</tr>"
        )
    st.markdown(
        head + "".join(body_rows) + "</tbody></table></div></div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "ชื่อ flag แบบสั้นเพื่อให้อ่านง่าย — ชื่อ flag ดิบครบถ้วนแสดงใน "
        "รายละเอียดแต่ละ ticker ด้านล่าง (st.json)"
    )

    # รายละเอียด + คำสั่งแนะนำ (ไม่มีปุ่ม write/re-ingest)
    detail_options = [
        r["ticker"] for r in rows
        if r["category"] in data_health.CHECK_CATEGORIES
    ]
    selected = st.selectbox(
        "ดูรายละเอียด / คำสั่งแนะนำ",
        ["—"] + detail_options,
        key="data_health_detail",
    )
    if selected and selected != "—":
        row = next((r for r in rows if r["ticker"] == selected), None)
        if row is not None:
            st.markdown(f"**{row['ticker']} — {row['category']}**")
            st.markdown(row["note"])
            if row["recommend"] and row["recommend"] != "—":
                st.code(row["recommend"], language="bash")
            with st.expander("รายละเอียดเต็ม"):
                st.json(
                    {k: v for k, v in row.items() if k != "recommend"},
                    expanded=False,
                )


def activate_loaded_ticker(ticker: str, state=None) -> str:
    """Stage newly loaded ticker + Overview tab for the next pre-widget run."""
    normalized = str(ticker or "").strip().upper()
    target_state = st.session_state if state is None else state
    target_state["_pending_ticker_select"] = normalized
    target_state["_pending_stock_tab"] = "Overview"
    return normalized


def perform_add_or_load_ticker(target: str, state=None) -> tuple[dict, dict, dict | None]:
    """Ingest new/selected ticker, refresh caches/Yahoo display metrics, activate UI."""
    normalized = str(target or "").strip().upper()
    if not normalized:
        raise ValueError("ticker is required")
    target_state = st.session_state if state is None else state
    stats, market = ingest_ticker(normalized, force_refresh=False)
    invalidate_ticker_caches()
    try:
        target_state.pop(f"yahoo_auto_synced_{normalized}", None)
        target_state.pop(f"yahoo_snapshot_{normalized}", None)
    except Exception:
        pass
    yahoo_snapshot = None
    try:
        yahoo_snapshot = auto_sync_yahoo_market_data(normalized, state=target_state)
    except Exception:
        yahoo_snapshot = None
    invalidate_ticker_caches()
    activate_loaded_ticker(normalized, state=target_state)
    return stats, market, yahoo_snapshot


REFRESH_SEC_HISTORY_PATH = PROJECT_ROOT / "data" / "refresh_sec_history.jsonl"
REFRESH_SEC_HISTORY_LIMIT = 20


def get_refresh_sec_history_path() -> Path:
    default_path = PROJECT_ROOT / "data" / "refresh_sec_history.jsonl"
    current_path = Path(REFRESH_SEC_HISTORY_PATH)
    if current_path != default_path:
        return current_path
    env_value = str(os.environ.get("REFRESH_SEC_HISTORY_PATH") or "").strip()
    if env_value:
        return Path(env_value)
    return default_path


def _safe_sec_float(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(number) or number < 0:
        return 0.0
    return round(number, 6)


def record_refresh_sec_run(record: dict, path=None) -> bool:
    """Append one structured Refresh SEC run record as a JSONL line."""
    if not isinstance(record, dict):
        return False
    payload = dict(record)
    payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
    target = Path(path) if path is not None else get_refresh_sec_history_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(payload, ensure_ascii=False, default=str)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
        return True
    except Exception:
        return False


def load_refresh_sec_history(
    limit: int = REFRESH_SEC_HISTORY_LIMIT, path=None, newest_first: bool = True
) -> list[dict]:
    """Load recent persisted Refresh SEC records (malformed lines skipped)."""
    target = Path(path) if path is not None else get_refresh_sec_history_path()
    if not target.exists():
        return []
    rows: list[dict] = []
    try:
        with target.open("r", encoding="utf-8") as handle:
            for line in handle:
                text = str(line or "").strip()
                if not text:
                    continue
                try:
                    parsed = json.loads(text)
                except Exception:
                    continue
                if isinstance(parsed, dict):
                    rows.append(parsed)
    except Exception:
        return []
    try:
        max_rows = int(limit)
    except (TypeError, ValueError):
        max_rows = REFRESH_SEC_HISTORY_LIMIT
    if max_rows > 0:
        rows = rows[-max_rows:]
    if newest_first:
        rows = list(reversed(rows))
    return rows


def build_refresh_sec_record(
    *,
    tickers: list[str],
    stage1_yahoo_sec: float,
    stage2_sec_check_sec: float,
    stage3_ai_summary_sec: float,
    vram_cleanup_sec: float,
    total_duration_sec: float,
    chunk_size: int = 50,
    yahoo_updated_count: int = 0,
    include_dividends: bool = True,
    sec_skipped_count: int = 0,
    sec_updated_count: int = 0,
    sec_error_count: int = 0,
    sec_slowest_tickers: list[dict] | None = None,
    ai_queued_count: int = 0,
    ai_succeeded_count: int = 0,
    ai_failed_count: int = 0,
    ai_skipped_no_annual_count: int = 0,
    ai_per_ticker: list[dict] | None = None,
    errors: list | None = None,
    timestamp: str | None = None,
) -> dict:
    ticker_list = [str(t or "").strip().upper() for t in (tickers or []) if str(t or "").strip()]
    timing = {
        "stage1_yahoo_sec": _safe_sec_float(stage1_yahoo_sec),
        "stage2_sec_check_sec": _safe_sec_float(stage2_sec_check_sec),
        "stage3_ai_summary_sec": _safe_sec_float(stage3_ai_summary_sec),
        "vram_cleanup_sec": _safe_sec_float(vram_cleanup_sec),
        "total_duration_sec": _safe_sec_float(total_duration_sec),
    }
    record = {
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "tickers": ticker_list,
        "total_tickers": len(ticker_list),
        **timing,
        "timing": dict(timing),
        "chunk_size": int(chunk_size or 50),
        "yahoo_updated_count": int(yahoo_updated_count or 0),
        "include_dividends": bool(include_dividends),
        "sec_skipped_count": int(sec_skipped_count or 0),
        "sec_updated_count": int(sec_updated_count or 0),
        "sec_error_count": int(sec_error_count or 0),
        "sec_slowest_tickers": list(sec_slowest_tickers or []),
        "slowest_tickers": list(sec_slowest_tickers or []),
        "slowest_sec_tickers": list(sec_slowest_tickers or []),
        "ai_queued_count": int(ai_queued_count or 0),
        "ai_succeeded_count": int(ai_succeeded_count or 0),
        "ai_failed_count": int(ai_failed_count or 0),
        "ai_skipped_no_annual_count": int(ai_skipped_no_annual_count or 0),
        "ai_per_ticker": list(ai_per_ticker or []),
        "ai_timings": list(ai_per_ticker or []),
        "errors": [str(item) for item in (errors or [])],
    }
    return record


def format_refresh_sec_timing_summary(source: dict | None) -> str:
    data = source if isinstance(source, dict) else {}
    timing = data.get("timing") if isinstance(data.get("timing"), dict) else {}

    def _pick(key: str) -> float:
        value = data.get(key)
        if value is None:
            value = timing.get(key, 0.0)
        return _safe_sec_float(value)

    return (
        f"รวม {_pick('total_duration_sec'):.2f}s — "
        f"Stage 1 Yahoo: {_pick('stage1_yahoo_sec'):.2f}s | "
        f"Stage 2 SEC: {_pick('stage2_sec_check_sec'):.2f}s | "
        f"Stage 3 AI: {_pick('stage3_ai_summary_sec'):.2f}s"
    )


def _pick_sec_slowest(timings: list[dict], limit: int = 5) -> list[dict]:
    cleaned = []
    for item in timings or []:
        if not isinstance(item, dict):
            continue
        ticker = str(item.get("ticker") or "").strip().upper()
        if not ticker:
            continue
        cleaned.append({
            "ticker": ticker,
            "duration_sec": _safe_sec_float(item.get("duration_sec")),
        })
    cleaned.sort(key=lambda item: item["duration_sec"], reverse=True)
    return cleaned[:max(1, int(limit))]


def _extract_progress_ticker(label) -> str:
    text = str(label or "")
    match = re.search(r"Ticker\s+\d+/\d+:\s*([A-Za-z0-9.\-]+)", text)
    if match:
        return match.group(1).strip().upper()
    match = re.search(r":\s*([A-Za-z0-9.\-]+)\]\s*$", text)
    if match:
        return match.group(1).strip().upper()
    return ""


def build_ai_timing_rows(
    queue: list[str],
    batch_summary: dict | None,
    progress_marks: dict[str, float] | None = None,
    stage_end_time: float | None = None,
) -> list[dict]:
    summary = batch_summary if isinstance(batch_summary, dict) else {}
    normalized: list[str] = []
    for raw in queue or []:
        ticker = str(raw or "").strip().upper()
        if ticker and ticker not in normalized:
            normalized.append(ticker)
    if not normalized:
        return []
    processed = {str(t).strip().upper() for t in (summary.get("processed") or [])}
    skipped = {str(t).strip().upper() for t in (summary.get("skipped") or [])}
    results = summary.get("results") if isinstance(summary.get("results"), dict) else {}
    errors_text = " | ".join(str(item) for item in (summary.get("errors") or []))
    offline = bool(summary.get("offline"))
    durations: dict[str, float] = {}
    if isinstance(progress_marks, dict) and progress_marks:
        ordered_marks = sorted(
            (
                (str(ticker).strip().upper(), float(stamp))
                for ticker, stamp in progress_marks.items()
                if str(ticker).strip()
            ),
            key=lambda pair: pair[1],
        )
        for idx, (ticker, start_time) in enumerate(ordered_marks):
            end_time = (
                ordered_marks[idx + 1][1]
                if idx + 1 < len(ordered_marks)
                else stage_end_time
            )
            if end_time is not None and end_time >= start_time:
                durations[ticker] = float(end_time - start_time)
    rows: list[dict] = []
    for ticker in normalized:
        item = results.get(ticker) if isinstance(results, dict) else None
        if ticker in processed or (isinstance(item, dict) and item.get("ok") is True):
            status = "succeeded"
        elif ticker in skipped or offline:
            status = "skipped"
        elif f"{ticker}:" in errors_text or (
            isinstance(item, dict) and item.get("ok") is False
        ):
            status = "failed"
        else:
            status = "succeeded" if summary.get("ok") else "failed"
        duration = durations.get(ticker)
        if duration is None and isinstance(item, dict):
            for key in ("duration_sec", "elapsed_sec", "duration"):
                value = item.get(key)
                if isinstance(value, (int, float)):
                    duration = float(value)
                    break
        chunks = 0
        if isinstance(item, dict):
            try:
                chunks = int(item.get("chunks") or 0)
            except (TypeError, ValueError):
                chunks = 0
        rows.append({
            "ticker": ticker,
            "duration_sec": _safe_sec_float(duration or 0.0),
            "chunks": chunks,
            "status": status,
        })
    return rows


def _format_history_timestamp(value) -> str:
    text = str(value or "").strip()
    if not text:
        return "N/A"
    return text.replace("T", " ")[:19]


def build_refresh_history_dataframe(rows: list[dict]) -> pd.DataFrame:
    table_rows = []
    for record in rows or []:
        if not isinstance(record, dict):
            continue
        tickers = record.get("tickers")
        if isinstance(tickers, list):
            ticker_names = [str(t).upper() for t in tickers if str(t or "").strip()]
        elif tickers:
            ticker_names = [str(tickers)]
        else:
            ticker_names = []
        total_tickers = record.get("total_tickers")
        if total_tickers is None:
            total_tickers = len(ticker_names)
        if len(ticker_names) > 6:
            ticker_display = f"{total_tickers}: {', '.join(ticker_names[:5])}…"
        elif ticker_names:
            ticker_display = f"{total_tickers}: {', '.join(ticker_names)}"
        else:
            ticker_display = str(total_tickers)
        timing = record.get("timing") if isinstance(record.get("timing"), dict) else {}

        def _timing_value(key):
            value = record.get(key)
            if value is None:
                value = timing.get(key, 0.0)
            return _safe_sec_float(value)

        table_rows.append({
            "Timestamp": _format_history_timestamp(record.get("timestamp")),
            "Tickers": ticker_display,
            "SEC Updated/Skipped": (
                f"{int(record.get('sec_updated_count') or 0)}/"
                f"{int(record.get('sec_skipped_count') or 0)}"
            ),
            "AI Summarized": (
                f"{int(record.get('ai_succeeded_count') or 0)}/"
                f"{int(record.get('ai_queued_count') or 0)}"
            ),
            "Stage 1 Yahoo (s)": f"{_timing_value('stage1_yahoo_sec'):.2f}",
            "Stage 2 SEC (s)": f"{_timing_value('stage2_sec_check_sec'):.2f}",
            "Stage 3 AI (s)": f"{_timing_value('stage3_ai_summary_sec'):.2f}",
            "Total (s)": f"{_timing_value('total_duration_sec'):.2f}",
        })
    columns = [
        "Timestamp", "Tickers", "SEC Updated/Skipped", "AI Summarized",
        "Stage 1 Yahoo (s)", "Stage 2 SEC (s)", "Stage 3 AI (s)", "Total (s)",
    ]
    return pd.DataFrame(table_rows, columns=columns)


def render_refresh_sec_history_expander() -> None:
    with st.expander("ประวัติเวลาการทำงาน Refresh SEC (ย้อนหลัง)", expanded=False):
        try:
            rows = load_refresh_sec_history(limit=REFRESH_SEC_HISTORY_LIMIT)
        except Exception:
            rows = []
        if not rows:
            st.caption("ยังไม่มีประวัติการทำงาน Refresh SEC")
            return
        frame = build_refresh_history_dataframe(rows)
        try:
            st.dataframe(frame, hide_index=True, use_container_width=True)
        except TypeError:
            st.dataframe(frame, hide_index=True)


def build_stage3_ai_queue(
    tickers: list[str], db_path=None, cache_path=None
) -> tuple[list[str], dict[str, str]]:
    """Stage 3 queue: annual-filing tickers missing valid cached summary.

    Filing-less tickers (empty latest 10-K/20-F/40-F accession, e.g. SPCX) are
    excluded strictly and never enter the Local AI queue.
    """
    normalized = [str(t or "").strip().upper() for t in tickers]
    normalized = [t for t in normalized if t]
    accessions = latest_annual_accessions(normalized, db_path=db_path)
    queue: list[str] = []
    reasons: dict[str, str] = {}
    for ticker in normalized:
        if ticker in queue:
            continue
        accession = str((accessions or {}).get(ticker) or "").strip()
        if not accession:
            reasons[ticker] = "no_annual_filing"
            continue
        cached = None
        try:
            cached = product_summary.load_cached_summary(
                ticker, accession, path=cache_path
            )
        except TypeError:
            try:
                cached = product_summary.load_cached_summary(ticker, accession)
            except Exception:
                cached = None
        except Exception:
            cached = None
        if cached is not None:
            reasons[ticker] = "valid_cache"
            continue
        queue.append(ticker)
        reasons[ticker] = "missing_cache"
    return queue, reasons


def auto_sync_adr_for_display(ticker: str, session_state=None, force: bool = False) -> dict | None:
    """Background ADR sync on stock page open (once per session per ticker).

    Skipped in offline UI tests (STOCK_APP_SKIP_YAHOO_SNAPSHOT/ADR_SYNC).
    """
    if skip_enabled("STOCK_APP_SKIP_ADR_SYNC") or skip_enabled(
        "STOCK_APP_SKIP_YAHOO_SNAPSHOT"
    ):
        return None
    ticker = str(ticker or "").strip().upper()
    if not ticker:
        return None
    flag = f"_adr_auto_synced_{ticker}"
    if session_state is not None and not force:
        try:
            if session_state.get(flag):
                return None
            session_state[flag] = True
        except Exception:
            pass
    try:
        result = ingestor.auto_sync_adr(ticker, force=bool(force))
    except Exception as exc:
        return {"ok": False, "ticker": ticker, "errors": [f"{type(exc).__name__}: {exc}"]}
    if result.get("updated") or result.get("gate") == "20F_TRIGGER":
        try:
            invalidate_ticker_caches()
        except Exception:
            pass
    return result


def refresh_all_tickers(
    tickers: list[str], progress_callback=None, process_ai: bool = True,
    db_path=None, record_history: bool = True,
) -> dict:
    """Strict 3-stage sequential refresh with perf_counter timing + JSONL history.

    Stage 1/3 — Yahoo Batch: one scalable refresh_yahoo_portfolio_batch call
                with dividends for all stored tickers up front.
    Stage 2/3 — SEC Filing Check & Selective Ingestion: latest EDGAR accessions
                compared with SQLite; up-to-date tickers skipped without
                touching SEC timestamps, newer filings ingested.
    Stage 3/3 — Local AI Product/Segment Summary: annual-filing tickers with
                missing valid cache only, chunked summarization + VRAM cleanup.
    """
    run_start = time.perf_counter()
    normalized_tickers: list[str] = []
    for raw in tickers or []:
        ticker = str(raw or "").strip().upper()
        if ticker and ticker not in normalized_tickers:
            normalized_tickers.append(ticker)
    total = len(normalized_tickers)
    results: list[dict] = []
    errors: list[str] = []
    logs: list[str] = []
    stage1_stats: dict = {}
    stage3_reasons: dict[str, str] = {}
    stage3_queue: list[str] = []
    stage3_logs: list[str] = []
    batch_summary = None
    sec_timings: list[dict] = []
    sec_skipped_count = 0
    sec_updated_count = 0
    sec_error_count = 0
    stage1_yahoo_sec = 0.0
    stage2_sec_check_sec = 0.0
    stage3_ai_summary_sec = 0.0
    vram_cleanup_sec = 0.0

    # ------------------------------------------------------------------
    # Stage 1/3 — Yahoo Batch (scalable, once up front)
    # ------------------------------------------------------------------
    if normalized_tickers:
        stage1_progress = (
            f"Stage 1/3 — Yahoo Batch: starting scalable Yahoo refresh "
            f"for {total} ticker(s)"
        )
        _emit_phase1_progress(
            progress_callback, 0, total, "", stage1_progress
        )
        stage1_start = time.perf_counter()
        try:
            stage1_stats = refresh_yahoo_portfolio_batch(
                normalized_tickers, include_dividends=True
            )
        except Exception as exc:
            stage1_stats = {
                "ok": False,
                "rows": 0,
                "dividend_rows": 0,
                "errors": [f"{type(exc).__name__}: {exc}"],
                "api": {},
            }
            errors.append(f"yahoo_batch: {type(exc).__name__}: {exc}")
        if not isinstance(stage1_stats, dict):
            stage1_stats = {}
        trial_now = datetime.now(timezone.utc)
        try:
            stamp_portfolio_yahoo_refresh_timestamp(
                db_path=db_path, now_utc=trial_now
            )
        except Exception:
            pass
        stage1_yahoo_sec = max(0.0, time.perf_counter() - stage1_start)
        stage1_message = (
            f"Stage 1/3 — Yahoo Batch: Yahoo: refreshed "
            f"{int(stage1_stats.get('rows') or 0)} rows, "
            f"{int(stage1_stats.get('dividend_rows') or 0)} dividend rows "
            f"({int(stage1_stats.get('chunks') or 0)} chunks)"
        )
        logs.append(stage1_message)
        _emit_phase1_progress(
            progress_callback, 0, total, "", stage1_message
        )
        for message in stage1_stats.get("errors") or []:
            errors.append(f"yahoo_batch: {message}")

    # ------------------------------------------------------------------
    # Stage 2/3 — SEC Filing Check & Selective Ingestion
    # ------------------------------------------------------------------
    stage2_start = time.perf_counter()
    with product_summary.defer_ingest_summaries():
        for index, ticker in enumerate(normalized_tickers, start=1):
            ticker_start = time.perf_counter()
            sec_check: dict = {}
            sec_check_error = False
            sec_ticker_error = False
            try:
                if db_path is not None:
                    try:
                        sec_check = ingestor.check_sec_accessions_up_to_date(
                            ticker, db_path=db_path
                        )
                    except TypeError:
                        sec_check = ingestor.check_sec_accessions_up_to_date(ticker)
                else:
                    sec_check = ingestor.check_sec_accessions_up_to_date(ticker)
            except Exception as exc:
                sec_check_error = True
                sec_ticker_error = True
                sec_check = {
                    "ticker": ticker, "up_to_date": False,
                    "reason": "sec_check_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                errors.append(f"{ticker}: SEC check: {type(exc).__name__}: {exc}")
            sec_up_to_date = bool(sec_check.get("up_to_date"))
            stats: dict = {}
            pipeline_error = False
            if sec_up_to_date:
                sec_skipped_count += 1
                stats = {
                    "pipeline": "registry_sec",
                    "ticker": ticker,
                    "gate": "UP_TO_DATE",
                    "sec_skipped": True,
                    "filings": 0,
                    "canonical_rows": 0,
                    "metrics": 0,
                    "product_summary": None,
                    "errors": [],
                    "api": {},
                }
                sec_message = f"{ticker}: SEC: up-to-date (skipped)"
            else:
                try:
                    stats = pipeline_registry_sec(ticker, force_refresh=True)
                except Exception as exc:
                    pipeline_error = True
                    sec_ticker_error = True
                    stats = {
                        "pipeline": "registry_sec",
                        "ticker": ticker,
                        "gate": "ERROR",
                        "sec_skipped": False,
                        "errors": [f"{type(exc).__name__}: {exc}"],
                    }
                    errors.append(
                        f"{ticker}: SEC ingest: {type(exc).__name__}: {exc}"
                    )
                if not pipeline_error:
                    sec_updated_count += 1
                sec_message = f"{ticker}: SEC: updated"
                if not pipeline_error and not isinstance(stats, dict):
                    stats = {}
            ticker_elapsed = max(0.0, time.perf_counter() - ticker_start)
            sec_timings.append({
                "ticker": ticker,
                "duration_sec": round(ticker_elapsed, 6),
            })
            if not sec_up_to_date and not pipeline_error and isinstance(stats, dict):
                if stats.get("errors"):
                    sec_ticker_error = True
            stage2_message = f"Stage 2/3 — SEC: {sec_message}"
            if not (
                skip_enabled("STOCK_APP_SKIP_ADR_SYNC")
                or skip_enabled("STOCK_APP_SKIP_YAHOO_SNAPSHOT")
            ):
                try:
                    adr_result = ingestor.auto_sync_adr(
                        ticker,
                        force=not sec_up_to_date,
                        db_path=db_path,
                    )
                    if isinstance(stats, dict) and adr_result and adr_result.get("gate"):
                        stats["adr_sync"] = adr_result
                    if isinstance(adr_result, dict) and adr_result.get("remark"):
                        stage2_message += f" · ADR {adr_result.get('gate')} · Remark: {adr_result.get('remark')}"
                except Exception as exc:
                    if isinstance(stats, dict):
                        stats["adr_sync"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if sec_ticker_error:
                sec_error_count += 1
            logs.append(stage2_message)
            _emit_phase1_progress(
                progress_callback, index, total, ticker, stage2_message
            )
            per_ticker = {}
            if isinstance(stage1_stats, dict):
                per_ticker = (stage1_stats.get("per_ticker") or {}).get(
                    ticker, {}
                ) or {}
            market = {
                "pipeline": "market_daily_batch",
                "rows": int(per_ticker.get("rows") or 0),
                "dividend_rows": int(per_ticker.get("dividend_rows") or 0),
                "errors": [],
                "api": {},
                "source": "stage1_yahoo_batch",
                "skipped": False,
            }
            results.append({
                "ticker": ticker,
                "stats": stats,
                "market": market,
                "sec_skipped": sec_up_to_date,
                "sec_check": sec_check,
                "sec_duration_sec": round(ticker_elapsed, 6),
                "logs": [sec_message],
            })
            for message in (stats or {}).get("errors", []) or []:
                if not sec_check_error:
                    errors.append(f"{ticker}: {message}")
    stage2_sec_check_sec = max(0.0, time.perf_counter() - stage2_start)
    sec_slowest_tickers = _pick_sec_slowest(sec_timings, limit=5)

    # ------------------------------------------------------------------
    # Stage 3/3 — Local AI Product/Segment Summary
    # ------------------------------------------------------------------
    ai_progress_marks: dict[str, float] = {}
    stage3_end_time: float | None = None
    ai_timing_rows: list[dict] = []
    ai_succeeded_count = 0
    ai_failed_count = 0
    ai_skipped_no_annual_count = 0
    if process_ai:
        stage3_progress = (
            "Stage 3/3 — Local AI Product/Segment Summary: "
            "building missing-cache queue"
        )
        _emit_phase1_progress(
            progress_callback, total, total, "", stage3_progress
        )
        stage3_start = time.perf_counter()

        def _track_stage3_progress(label: str) -> None:
            try:
                marker = _extract_progress_ticker(label)
                if marker:
                    ai_progress_marks[marker] = time.perf_counter()
            except Exception:
                pass

        try:
            stage3_queue, stage3_reasons = build_stage3_ai_queue(
                normalized_tickers, db_path=db_path
            )
            ai_skipped_no_annual_count = sum(
                1 for value in (stage3_reasons or {}).values()
                if value == "no_annual_filing"
            )
            if stage3_queue:
                try:
                    batch_summary = product_summary.summarize_tickers_batch(
                        stage3_queue,
                        progress_callback=_track_stage3_progress,
                    )
                except TypeError:
                    batch_summary = product_summary.summarize_tickers_batch(
                        stage3_queue
                    )
            else:
                batch_summary = {
                    "ok": True, "processed": [], "skipped": list(normalized_tickers),
                    "errors": [],
                }
            stage3_end_time = time.perf_counter()
            if stage3_queue:
                stage3_ai_summary_sec = max(0.0, stage3_end_time - stage3_start)
            else:
                stage3_ai_summary_sec = 0.0
            ai_timing_rows = build_ai_timing_rows(
                stage3_queue, batch_summary, ai_progress_marks, stage3_end_time
            )
            ai_succeeded_count = sum(
                1 for row in ai_timing_rows if row.get("status") == "succeeded"
            )
            ai_failed_count = sum(
                1 for row in ai_timing_rows if row.get("status") == "failed"
            )
            stage3_message = (
                f"Stage 3/3 — Local AI: queue {len(stage3_queue)} ticker "
                f"· processed {ai_succeeded_count}"
            )
            stage3_logs.append(stage3_message)
            logs.append(stage3_message)
            _emit_phase1_progress(
                progress_callback, total, total, "", stage3_message
            )
        except Exception as exc:
            batch_summary = {
                "ok": False, "processed": [], "skipped": [],
                "errors": [f"{type(exc).__name__}: {exc}"],
            }
            errors.append(f"product_summary: {type(exc).__name__}: {exc}")
            _log_product_summary_failure(
                ",".join(normalized_tickers), "refresh_all_batch_stage3",
                reason=str(exc), exc=exc,
            )
            stage3_end_time = time.perf_counter()
            stage3_ai_summary_sec = (
                max(0.0, stage3_end_time - stage3_start)
                if stage3_queue else 0.0
            )
        vram_cleanup_sec = 0.0
    else:
        vram_cleanup_sec = 0.0
    total_duration_sec = max(0.0, time.perf_counter() - run_start)
    stage1_chunk_size = int(stage1_stats.get("chunk_size") or 50)
    stage1_include_dividends = bool(stage1_stats.get("include_dividends", True))
    stage1_updated_count = len(stage1_stats.get("updated") or []) or int(
        stage1_stats.get("rows") or 0
    )
    record = build_refresh_sec_record(
        tickers=normalized_tickers,
        stage1_yahoo_sec=stage1_yahoo_sec,
        stage2_sec_check_sec=stage2_sec_check_sec,
        stage3_ai_summary_sec=stage3_ai_summary_sec,
        vram_cleanup_sec=vram_cleanup_sec,
        total_duration_sec=total_duration_sec,
        chunk_size=stage1_chunk_size,
        yahoo_updated_count=stage1_updated_count,
        include_dividends=stage1_include_dividends,
        sec_skipped_count=sec_skipped_count,
        sec_updated_count=sec_updated_count,
        sec_error_count=sec_error_count,
        sec_slowest_tickers=sec_slowest_tickers,
        ai_queued_count=len(stage3_queue),
        ai_succeeded_count=ai_succeeded_count,
        ai_failed_count=ai_failed_count,
        ai_skipped_no_annual_count=ai_skipped_no_annual_count,
        ai_per_ticker=ai_timing_rows,
        errors=errors,
    )
    if record_history:
        record_refresh_sec_run(record)
    st.cache_data.clear()
    try:
        cached_ai_preview_context.clear()
    except Exception:
        pass
    timing = dict(record.get("timing") or {})
    return {
        "tickers": total,
        "results": results,
        "errors": errors,
        "logs": logs,
        "phase1_logs": logs,
        "stage1_yahoo": stage1_stats,
        "stage3_ai_queue": list(stage3_queue),
        "stage3_ai_reasons": stage3_reasons,
        "stage3_ai_logs": stage3_logs,
        "product_summary": batch_summary,
        "stage1_yahoo_sec": timing.get("stage1_yahoo_sec", 0.0),
        "stage2_sec_check_sec": timing.get("stage2_sec_check_sec", 0.0),
        "stage3_ai_summary_sec": timing.get("stage3_ai_summary_sec", 0.0),
        "vram_cleanup_sec": timing.get("vram_cleanup_sec", 0.0),
        "total_duration_sec": timing.get("total_duration_sec", 0.0),
        "timing": timing,
        "total_tickers": record.get("total_tickers", total),
        "chunk_size": record.get("chunk_size", stage1_chunk_size),
        "yahoo_updated_count": record.get("yahoo_updated_count", stage1_updated_count),
        "include_dividends": record.get("include_dividends", stage1_include_dividends),
        "sec_skipped_count": sec_skipped_count,
        "sec_updated_count": sec_updated_count,
        "sec_error_count": sec_error_count,
        "sec_slowest_tickers": sec_slowest_tickers,
        "ai_queued_count": len(stage3_queue),
        "ai_succeeded_count": ai_succeeded_count,
        "ai_failed_count": ai_failed_count,
        "ai_skipped_no_annual_count": ai_skipped_no_annual_count,
        "ai_per_ticker": ai_timing_rows,
        "record": record,
    }


def _row_ticker_value(row) -> str:
    if isinstance(row, dict):
        return str(row.get("ticker") or "").strip().upper()
    try:
        return str(row["ticker"] or "").strip().upper()
    except Exception:
        return str(getattr(row, "ticker", "") or "").strip().upper()


def stored_tickers_for_refresh(db_path=None) -> list[str]:
    """All stored tickers from SQLite companies, deduplicated and ordered."""
    tickers: list[str] = []
    if db_path is not None:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT ticker FROM companies ORDER BY ticker COLLATE NOCASE"
            ).fetchall()
        finally:
            conn.close()
        for row in rows:
            ticker = _row_ticker_value(row)
            if ticker and ticker not in tickers:
                tickers.append(ticker)
        return tickers
    try:
        rows = load_companies()
        for row in rows or []:
            ticker = _row_ticker_value(row)
            if ticker and ticker not in tickers:
                tickers.append(ticker)
        if tickers:
            return tickers
    except Exception:
        pass
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT ticker FROM companies ORDER BY ticker COLLATE NOCASE"
        ).fetchall()
    finally:
        conn.close()
    for row in rows or []:
        ticker = _row_ticker_value(row)
        if ticker and ticker not in tickers:
            tickers.append(ticker)
    return tickers


def latest_annual_accessions(tickers: list[str], db_path=None) -> dict[str, str]:
    """Map ticker -> latest 10-K/20-F accession (empty string if unavailable)."""
    result: dict[str, str] = {}
    conn = None
    try:
        if db_path is not None:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
        else:
            conn = get_connection()
        for ticker in tickers:
            normalized = str(ticker or "").strip().upper()
            if not normalized:
                continue
            accession = ""
            try:
                meta = filing_text.get_latest_annual_filing_metadata(
                    normalized, conn=conn
                )
                accession = str((meta or {}).get("accession_number") or "").strip()
                if not accession:
                    try:
                        row_40f = conn.execute(
                            "SELECT accession_number FROM sec_filings"
                            " WHERE upper(ticker)=? AND upper(form_type) IN"
                            " ('10-K', '20-F', '40-F')"
                            " ORDER BY coalesce(filed_date, '') DESC,"
                            " accession_number DESC LIMIT 1",
                            (normalized,),
                        ).fetchone()
                    except Exception:
                        row_40f = None
                    if row_40f is not None:
                        try:
                            accession = str(row_40f["accession_number"] or "").strip()
                        except Exception:
                            accession = str(row_40f[0] or "").strip()
            except Exception:
                accession = ""
            result[normalized] = accession
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return result


def build_phase2_ai_queue(
    tickers: list[str],
    old_accessions: dict[str, str],
    new_accessions: dict[str, str],
    cache_path=None,
) -> tuple[list[str], dict[str, str]]:
    """Deduplicated queue: newer 10-K/20-F OR missing current cache entry."""
    queue: list[str] = []
    reasons: dict[str, str] = {}
    for raw in tickers:
        ticker = str(raw or "").strip().upper()
        if not ticker or ticker in queue:
            continue
        old_acc = str((old_accessions or {}).get(ticker) or "").strip()
        new_acc = str((new_accessions or {}).get(ticker) or "").strip()
        if not new_acc:
            # Exclude tickers lacking a 10-K/20-F/40-F annual filing (e.g. SPCX)
            # from the AI queue; they must never trigger a Local AI wake-up.
            continue
        cached = None
        try:
            cached = product_summary.load_cached_summary(
                ticker, new_acc, path=cache_path
            )
        except TypeError:
            cached = product_summary.load_cached_summary(ticker, new_acc)
        except Exception:
            cached = None
        if cached is not None:
            # Valid cached summary for the latest annual accession is final;
            # do not queue even when accession changed.
            continue
        has_newer_filing = bool(new_acc != old_acc)
        queue.append(ticker)
        if has_newer_filing:
            reasons[ticker] = "newer_10k_20f_and_missing_cache"
        else:
            reasons[ticker] = "missing_cache"
    return queue, reasons


def bulk_refresh_sec_two_phase(
    progress_callback=None,
    phase2_progress_callback=None,
    db_path=None,
    tickers=None,
    batch_size: int = product_summary.BULK_AI_BATCH_SIZE,
    cache_path=None,
) -> dict:
    """Two-phase Refresh SEC: Phase 1 all SEC/Yahoo, then Phase 2 Local AI queue."""
    run_start = time.perf_counter()
    all_tickers = (
        [str(t).strip().upper() for t in tickers if str(t or "").strip()]
        if tickers is not None else stored_tickers_for_refresh(db_path=db_path)
    )
    deduped: list[str] = []
    for ticker in all_tickers:
        if ticker not in deduped:
            deduped.append(ticker)
    all_tickers = deduped
    old_accessions = latest_annual_accessions(all_tickers, db_path=db_path)
    phase1_result = refresh_all_tickers(
        all_tickers, progress_callback=progress_callback, process_ai=False,
        record_history=False,
        **({"db_path": db_path} if db_path is not None else {}),
    )
    stage3_start = time.perf_counter()
    new_accessions = latest_annual_accessions(all_tickers, db_path=db_path)
    queue, reasons = build_phase2_ai_queue(
        all_tickers, old_accessions, new_accessions, cache_path=cache_path
    )
    ai_progress_marks: dict[str, float] = {}
    phase1_errors = list(phase1_result.get("errors") or [])
    phase2: dict = {
        "status": "skipped",
        "reason": "no_pending",
        "queue": list(queue),
        "processed": [],
        "skipped": [],
        "errors": [],
        "batches": [],
        "message": "",
        "offline": False,
        "product_summary": None,
    }
    batch_summary: dict | None = None
    stage3_ai_summary_sec = 0.0
    vram_cleanup_sec = 0.0
    stage3_end_time: float | None = None

    def _track_bulk_stage3_progress(label: str) -> None:
        try:
            marker = _extract_progress_ticker(label)
            if marker:
                ai_progress_marks[marker] = time.perf_counter()
        except Exception:
            pass
        if callable(phase2_progress_callback):
            try:
                phase2_progress_callback(label)
            except Exception:
                pass

    if queue:
        if callable(phase2_progress_callback):
            try:
                phase2_progress_callback(
                    f"Stage 3/3 — Local AI Product/Segment Summary: "
                    f"queue {len(queue)} ticker"
                )
            except Exception:
                pass
        reachable = False
        wake_session: dict = {}
        prepared_sessions: list[dict] = []
        wake_attempted = False
        try:
            wake_fn = getattr(product_summary, "ensure_local_llm_awake", None)
            if not callable(wake_fn):
                wake_fn = getattr(product_summary, "_prepare_headless_session", None)
            if callable(wake_fn):
                wake_attempted = True
                try:
                    woke = wake_fn(
                        context_length=int(product_summary.BULK_AI_CONTEXT_TOKENS)
                    )
                except TypeError:
                    woke = wake_fn()
                if isinstance(woke, dict):
                    wake_session = woke
                    prepared_sessions.append(woke)
            reachable = bool(isinstance(wake_session, dict)
                             and wake_session.get("ready"))
        except Exception as exc:
            reachable = False
            _log_product_summary_failure(
                ",".join(queue), "phase2_wake",
                reason=str(exc), exc=exc,
            )
        try:
            if not reachable:
                # Fallback probe after wake attempt (external/headless endpoint).
                try:
                    detector = getattr(product_summary, "detect_local_llm", None)
                    detected = detector() if callable(detector) else None
                    if isinstance(detected, dict) and detected:
                        provider = str(detected.get("provider") or "lmstudio")
                        base_url = str(detected.get("base_url") or "")
                        wake_session = {
                            "provider": provider,
                            "base_url": base_url,
                            "ollama_base_url": base_url,
                            "model": str(detected.get("model") or ""),
                            "max_tokens": int(getattr(
                                product_summary, "BULK_AI_MAX_TOKENS", 2500
                            )),
                            "context_length": int(getattr(
                                product_summary, "BULK_AI_CONTEXT_TOKENS", 12288
                            )),
                            "ready": True,
                            "lms_attempted": provider != "ollama",
                            "lms_available": False,
                            "lms_started_by_app": False,
                            "ollama_started": False,
                            "ollama_process": None,
                            "started_by_app": False,
                            "started_commands": [],
                        }
                        prepared_sessions.append(wake_session)
                        reachable = True
                except Exception:
                    reachable = False
            phase2["wake_attempted"] = wake_attempted
            if not reachable:
                offline_message = str(
                    getattr(product_summary, "OFFLINE_MESSAGE", "")
                    or "Local LLM offline — skipped Phase 2"
                )
                phase2.update({
                    "status": "offline",
                    "reason": "local_llm_offline",
                    "skipped": list(queue),
                    "message": offline_message,
                    "offline": True,
                })
                batch_summary = {
                    "ok": True, "processed": [], "skipped": list(queue),
                    "errors": [], "batches": [], "offline": True,
                    "message": offline_message,
                }
                _log_product_summary_failure(
                    ",".join(queue), "phase2_local_llm_offline",
                    reason=offline_message,
                )
            else:
                try:
                    _batch_kwargs = {
                        "batch_size": batch_size,
                        "progress_callback": _track_bulk_stage3_progress,
                        "llm_info": wake_session if wake_session else None,
                    }
                    if cache_path is not None:
                        _batch_kwargs["cache_path"] = cache_path
                    batch_summary = product_summary.summarize_tickers_batch(
                        queue, **_batch_kwargs
                    )
                    phase2.update({
                        "status": "complete" if batch_summary.get("ok") else "error",
                        "reason": "processed" if batch_summary.get("ok") else "batch_error",
                        "processed": list(batch_summary.get("processed") or []),
                        "skipped": list(batch_summary.get("skipped") or []),
                        "errors": list(batch_summary.get("errors") or []),
                        "batches": list(batch_summary.get("batches") or []),
                        "message": str(batch_summary.get("message") or ""),
                        "product_summary": batch_summary,
                    })
                except Exception as exc:
                    error_text = f"{type(exc).__name__}: {exc}"
                    phase2.update({
                        "status": "error",
                        "reason": "phase2_exception",
                        "errors": [error_text],
                        "message": error_text,
                    })
                    batch_summary = {
                        "ok": False, "processed": [], "skipped": [],
                        "errors": [error_text], "batches": [],
                    }
                    phase2["product_summary"] = batch_summary
                    _log_product_summary_failure(
                        ",".join(queue), "phase2_batch",
                        reason=error_text, exc=exc,
                    )
        finally:
            cleanup_started = time.perf_counter()
            cleanup_ran = False
            cleanup_fn = getattr(
                product_summary, "_cleanup_headless_session", None
            )
            if callable(cleanup_fn):
                seen_session_ids: set[int] = set()
                candidates = list(prepared_sessions)
                if isinstance(wake_session, dict) and wake_session:
                    candidates.append(wake_session)
                for prepared_session in candidates:
                    if not isinstance(prepared_session, dict) or not prepared_session:
                        continue
                    if id(prepared_session) in seen_session_ids:
                        continue
                    seen_session_ids.add(id(prepared_session))
                    if prepared_session.get("_cleanup_done"):
                        continue
                    try:
                        cleanup_fn(prepared_session)
                        cleanup_ran = True
                    except Exception:
                        cleanup_ran = True
                    finally:
                        prepared_session["_cleanup_done"] = True
            if cleanup_ran:
                vram_cleanup_sec = max(
                    0.0, time.perf_counter() - cleanup_started
                )
            else:
                vram_cleanup_sec = 0.0
    if queue:
        stage3_end_time = time.perf_counter()
        stage3_ai_summary_sec = max(0.0, stage3_end_time - stage3_start)
    else:
        stage3_ai_summary_sec = 0.0
    ai_timing_rows = build_ai_timing_rows(
        queue, batch_summary, ai_progress_marks, stage3_end_time
    )
    ai_succeeded_count = sum(
        1 for row in ai_timing_rows if row.get("status") == "succeeded"
    )
    ai_failed_count = sum(
        1 for row in ai_timing_rows if row.get("status") == "failed"
    )
    ai_skipped_no_annual_count = sum(
        1 for ticker in all_tickers
        if not str((new_accessions or {}).get(ticker) or "").strip()
    )
    phase2_errors = list(phase2.get("errors") or [])
    not_queued = [ticker for ticker in all_tickers if ticker not in queue]
    try:
        st.cache_data.clear()
    except Exception:
        pass
    try:
        cached_ai_preview_context.clear()
    except Exception:
        pass
    phase1_logs = list(phase1_result.get("logs") or [])
    stage3_message = (
        f"Stage 3/3 — Local AI Product/Segment Summary: "
        f"queue {len(queue)} ticker · status {phase2.get('status')} · "
        f"processed {len(phase2.get('processed') or [])}"
    )
    phase1_timing = (
        phase1_result.get("timing")
        if isinstance(phase1_result.get("timing"), dict) else {}
    )
    stage1_yahoo_sec = _safe_sec_float(
        phase1_result.get("stage1_yahoo_sec", phase1_timing.get("stage1_yahoo_sec", 0.0))
    )
    stage2_sec_check_sec = _safe_sec_float(
        phase1_result.get("stage2_sec_check_sec", phase1_timing.get("stage2_sec_check_sec", 0.0))
    )
    stage3_ai_summary_sec = _safe_sec_float(stage3_ai_summary_sec)
    vram_cleanup_sec = _safe_sec_float(vram_cleanup_sec)
    total_duration_sec = max(0.0, time.perf_counter() - run_start)
    stage1_stats = dict(phase1_result.get("stage1_yahoo") or {})
    chunk_size = int(
        phase1_result.get("chunk_size")
        or stage1_stats.get("chunk_size")
        or 50
    )
    yahoo_updated_count = int(
        phase1_result.get("yahoo_updated_count")
        or len(stage1_stats.get("updated") or [])
        or int(stage1_stats.get("rows") or 0)
    )
    include_dividends = bool(
        phase1_result.get(
            "include_dividends",
            stage1_stats.get("include_dividends", True),
        )
    )
    sec_skipped_count = int(phase1_result.get("sec_skipped_count") or 0)
    sec_updated_count = int(phase1_result.get("sec_updated_count") or 0)
    sec_error_count = int(phase1_result.get("sec_error_count") or 0)
    sec_slowest_tickers = list(
        phase1_result.get("sec_slowest_tickers") or []
    )
    phase1_payload = {
        "tickers": list(all_tickers),
        "updated": list(all_tickers),
        "updated_count": len(all_tickers),
        "results": list(phase1_result.get("results") or []),
        "errors": phase1_errors,
        "logs": phase1_logs,
        "completed_before_phase2": True,
        "stage1_yahoo": stage1_stats,
        "stage2_sec_logs": [
            item for item in phase1_logs if "Stage 2/3" in str(item)
        ],
        "timing": {
            "stage1_yahoo_sec": stage1_yahoo_sec,
            "stage2_sec_check_sec": stage2_sec_check_sec,
        },
    }
    record = build_refresh_sec_record(
        tickers=all_tickers,
        stage1_yahoo_sec=stage1_yahoo_sec,
        stage2_sec_check_sec=stage2_sec_check_sec,
        stage3_ai_summary_sec=stage3_ai_summary_sec,
        vram_cleanup_sec=vram_cleanup_sec,
        total_duration_sec=total_duration_sec,
        chunk_size=chunk_size,
        yahoo_updated_count=yahoo_updated_count,
        include_dividends=include_dividends,
        sec_skipped_count=sec_skipped_count,
        sec_updated_count=sec_updated_count,
        sec_error_count=sec_error_count,
        sec_slowest_tickers=sec_slowest_tickers,
        ai_queued_count=len(queue),
        ai_succeeded_count=ai_succeeded_count,
        ai_failed_count=ai_failed_count,
        ai_skipped_no_annual_count=ai_skipped_no_annual_count,
        ai_per_ticker=ai_timing_rows,
        errors=phase1_errors + phase2_errors,
    )
    record_refresh_sec_run(record)
    timing = dict(record.get("timing") or {})
    return {
        "tickers": len(all_tickers),
        "updated": list(all_tickers),
        "updated_count": len(all_tickers),
        "skipped": not_queued,
        "results": list(phase1_result.get("results") or []),
        "errors": phase1_errors + phase2_errors,
        "queue": list(queue),
        "ai_queue": list(queue),
        "queue_reasons": reasons,
        "phase1": phase1_payload,
        "phase2": phase2,
        "stage1_yahoo": stage1_stats,
        "stage3_logs": [stage3_message],
        "logs": phase1_logs + [stage3_message],
        "product_summary": batch_summary,
        "stage1_yahoo_sec": timing.get("stage1_yahoo_sec", 0.0),
        "stage2_sec_check_sec": timing.get("stage2_sec_check_sec", 0.0),
        "stage3_ai_summary_sec": timing.get("stage3_ai_summary_sec", 0.0),
        "vram_cleanup_sec": timing.get("vram_cleanup_sec", 0.0),
        "total_duration_sec": timing.get("total_duration_sec", 0.0),
        "timing": timing,
        "total_tickers": record.get("total_tickers", len(all_tickers)),
        "chunk_size": record.get("chunk_size", chunk_size),
        "yahoo_updated_count": record.get("yahoo_updated_count", yahoo_updated_count),
        "include_dividends": record.get("include_dividends", include_dividends),
        "sec_skipped_count": sec_skipped_count,
        "sec_updated_count": sec_updated_count,
        "sec_error_count": sec_error_count,
        "sec_slowest_tickers": sec_slowest_tickers,
        "ai_queued_count": len(queue),
        "ai_succeeded_count": ai_succeeded_count,
        "ai_failed_count": ai_failed_count,
        "ai_skipped_no_annual_count": ai_skipped_no_annual_count,
        "ai_per_ticker": ai_timing_rows,
        "record": record,
    }


def smart_refresh_all_new_filings(
    progress_callback=None, db_path=None, phase2_progress_callback=None,
    tickers=None,
) -> dict:
    """Compatibility entry point -> two-phase bulk Refresh SEC pipeline."""
    return bulk_refresh_sec_two_phase(
        progress_callback=progress_callback,
        phase2_progress_callback=phase2_progress_callback,
        db_path=db_path,
        tickers=tickers,
    )


refresh_sec_two_phase = bulk_refresh_sec_two_phase
smart_refresh_all_tickers = smart_refresh_all_new_filings


# ---------------------------------------------------------------------------
# Page 1 — Market Overview
# ---------------------------------------------------------------------------


def _hex_to_rgba(color: str, alpha: float = 0.14) -> str:
    value = color.lstrip("#")
    red, green, blue = (int(value[index:index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red},{green},{blue},{alpha})"


def macro_delta(history: pd.DataFrame, unit: str) -> tuple[str | None, str | None]:
    if history is None or len(history) < 2:
        return None, None
    tail = history.sort_values("date").tail(2)
    previous = float(tail.iloc[0]["value"])
    latest = float(tail.iloc[1]["value"])
    delta = latest - previous
    text = f"{delta:+.2f}%" if unit == "percent" else f"{delta:+.2f}"
    window = f"{tail.iloc[0]['observation_date']} → {tail.iloc[1]['observation_date']}"
    return text, window


@cache_data_with_db_fingerprint(show_spinner=False)
def load_macro_ohlc(series_code: str) -> pd.DataFrame:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT observation_date, open, high, low, close FROM macro_ohlc"
            " WHERE series_code=? ORDER BY observation_date",
            (series_code,),
        ).fetchall()
        frame = pd.DataFrame([dict(row) for row in rows])
        if not frame.empty:
            frame["date"] = pd.to_datetime(frame["observation_date"])
        return frame
    finally:
        conn.close()


def build_macro_candlestick_figure(history: pd.DataFrame, code: str,
                                   ema_periods: list[int], days: int):
    if history is None or history.empty:
        return None
    _t = _pt()
    full = history.copy()
    full["date"] = pd.to_datetime(full["date"])
    full = full.sort_values("date")
    ema_series = {
        int(period): compute_ema(full["close"], int(period))
        for period in ema_periods
    }
    cutoff = pd.Timestamp.today().normalize() - pd.Timedelta(days=days)
    frame = full[full["date"] >= cutoff]
    if frame.empty:
        return None

    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=frame["date"],
            open=frame["open"],
            high=frame["high"],
            low=frame["low"],
            close=frame["close"],
            increasing_line_color=_t["macro-up"],
            increasing_fillcolor=_t["macro-up"],
            decreasing_line_color=_t["macro-down"],
            decreasing_fillcolor=_t["macro-down"],
            name=code,
            hovertemplate=(
                "<b>%{x|%d %b %Y}</b><br>"
                "O %{open:,.2f}<br>H %{high:,.2f}<br>"
                "L %{low:,.2f}<br>C %{close:,.2f}<extra></extra>"
            ),
        )
    )

    ema_colors = {20: _t["macro-ema20"], 50: _t["macro-ema50"], 200: _t["macro-ema200"]}
    for period in ema_periods:
        ema = ema_series[int(period)].reindex(frame.index)
        fig.add_trace(
            go.Scatter(
                x=frame["date"],
                y=ema,
                mode="lines",
                name=f"EMA {period}",
                line={"color": ema_colors.get(int(period), _t["macro-ema-fallback"]), "width": 1.4},
                hovertemplate="%{x|%d %b %Y}<br><b>%{y:,.2f}</b><extra></extra>",
            )
        )

    low = float(frame["low"].min())
    high = float(frame["high"].max())
    padding = max((high - low) * 0.05, 0.5)
    fig.update_layout(
        height=300,
        margin={"l": 50, "r": 18, "t": 15, "b": 30},
        showlegend=True,
        legend={"orientation": "h", "y": 1.02, "x": 0, "font": {"size": 10}},
        hovermode="x",
        font={"family": '"IBM Plex Sans Thai", "Inter", sans-serif',
              "color": _t["text"]},
        hoverlabel={
            "bgcolor": _t["hover-deep"],
            "bordercolor": _t["hover-deep-border"],
            "font": {"color": _t["text"]},
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis_rangeslider_visible=False,
    )
    fig.update_xaxes(showgrid=False, tickformat="%b %d")
    fig.update_yaxes(
        showgrid=True,
        gridcolor=_t["macro-grid"],
        zeroline=False,
        range=[low - padding, high + padding],
    )
    if code != "BTC":
        fig.update_xaxes(rangebreaks=[{"bounds": ["sat", "mon"]}])
    return fig


def build_sentiment_gauge(value: float, title: str, zones, max_value: float):
    value = float(value)
    clamped = min(max(value, 0.0), max_value)
    _t = _pt()
    steps = [
        {"range": [start, end], "color": color}
        for start, end, _label, color in zones
    ]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"valueformat": ",.2f", "font": {"size": 24, "color": _t["text"]}},
            title={"text": title, "font": {"size": 12, "color": _t["text"]}},
            gauge={
                "axis": {"range": [0, max_value], "tickcolor": _t["muted"],
                         "tickwidth": 1,
                         "tickfont": {"color": _t["muted"], "size": 10}},
                "bar": {"color": "rgba(0,0,0,0)", "thickness": 0.01},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": steps,
            },
            domain={"x": [0, 1], "y": [0, 1]},
        )
    )

    ratio = clamped / max_value if max_value else 0.0
    theta = math.radians(180.0 - 180.0 * ratio)
    center_x, center_y = 0.5, 0.22
    needle_x = center_x + 0.33 * math.cos(theta)
    needle_y = center_y + 0.33 * math.sin(theta)
    fig.add_shape(
        type="line", xref="paper", yref="paper",
        x0=center_x, y0=center_y, x1=needle_x, y1=needle_y,
        line={"color": _t["text"], "width": 4}, layer="above",
    )
    fig.add_shape(
        type="circle", xref="paper", yref="paper",
        x0=center_x - 0.018, y0=center_y - 0.018,
        x1=center_x + 0.018, y1=center_y + 0.018,
        fillcolor=_t["text"], line={"color": _t["text"]}, layer="above",
    )

    for start, end, label, _color in zones:
        midpoint = (start + end) / 2.0 / max_value
        label_theta = math.radians(180.0 - 180.0 * midpoint)
        fig.add_annotation(
            x=center_x + 0.42 * math.cos(label_theta),
            y=center_y + 0.42 * math.sin(label_theta),
            xref="paper", yref="paper",
            text=label, showarrow=False,
            font={"size": 10, "color": _t["text"]},
            align="center",
        )

    fig.update_layout(
        height=200,
        margin=dict(t=32, b=8, l=18, r=18),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def render_sentiment_gauges(latest: dict[str, dict]) -> None:
    st.subheader("Market Sentiment Gauges")
    columns = st.columns(2)
    specs = (
        ("FEAR_GREED", "Fear & Greed Index", FEAR_GREED_ZONES, 100.0, fear_greed_rating),
        ("VIX", "VIX Volatility Index", VIX_ZONES, 50.0, vix_rating),
    )
    for column, (code, title, zones, max_value, rating_fn) in zip(columns, specs):
        with column:
            entry = latest.get(code)
            value = entry["value"] if entry else None
            if value is None:
                st.info(f"{title}: ยังไม่มีข้อมูล")
                continue
            figure = build_sentiment_gauge(value, title, zones, max_value)
            st.plotly_chart(
                figure, use_container_width=True, theme=None,
                config={"displayModeBar": False}
            )
            st.markdown(f"**ระดับปัจจุบัน: {rating_fn(value)}**")


def render_macro_cards(latest: dict[str, dict]) -> None:
    for cards in (MACRO_CARDS[:4], MACRO_CARDS[4:]):
        columns = st.columns(len(cards))
        for column, (code, label, unit) in zip(columns, cards):
            entry = latest.get(code)
            value = entry["value"] if entry else None
            if value is None:
                text = "N/A"
            elif unit == "percent":
                text = f"{value:.2f}%"
            else:
                text = f"{value:,.2f}"
            if code == "FEAR_GREED" and value is not None:
                text = f"{text} ({fear_greed_rating(value)})"

            history = load_macro_history(code)
            delta_text, delta_window = macro_delta(history, unit)
            if entry:
                help_text = f"ข้อมูล ณ {entry['observation_date']} · {entry['source']}"
            else:
                help_text = "ยังไม่มีข้อมูลใน DB"
            if delta_window:
                help_text += f" · delta เทียบวันทำการก่อนหน้า ({delta_window})"
            else:
                help_text += " · ยังมีข้อมูลไม่พอคำนวณ delta"
            column.metric(label, text, delta=delta_text, help=help_text)


def render_macro_history() -> None:
    st.subheader("Macro history")
    controls = st.columns(2)
    range_label = controls[0].selectbox(
        "ช่วงเวลา Macro",
        ["1M", "3M", "6M", "1Y"],
        index=1,
        key="macro_history_range",
    )
    selected_emas = controls[1].multiselect(
        "เส้น EMA",
        ["EMA 20", "EMA 50", "EMA 200"],
        default=["EMA 20", "EMA 50", "EMA 200"],
        key="macro_emas",
    )
    days = MACRO_HISTORY_DAYS[range_label]
    ema_periods = [int(item.split()[-1]) for item in selected_emas]

    history_columns = st.columns(2)
    for index, (code, label, _unit) in enumerate(MACRO_HISTORY_CARDS):
        with history_columns[index % 2]:
            st.markdown(f"**{label}**")
            history = load_macro_ohlc(code)
            if history.empty:
                st.caption("N/A — ยังไม่มีข้อมูล OHLC")
                continue
            figure = build_macro_candlestick_figure(
                history, code, ema_periods, days
            )
            if figure is None:
                st.caption("N/A — ไม่มีข้อมูลในช่วงเวลาที่เลือก")
                continue
            st.plotly_chart(
                figure, use_container_width=True, theme=None,
                config={"displayModeBar": False}
            )


MARKET_TICKER_GROUPS = (
    {
        "key": "US",
        "title": "US Markets",
        "specs": (
            ("S&P Futures", "ES=F", "GSPC"),
            ("Dow Futures", "YM=F", None),
            ("Nasdaq Futures", "NQ=F", "IXIC"),
            ("Russell 2000 Futures", "RTY=F", None),
            ("10-Yr Bond", "^TNX", "DGS10"),
            ("VIX", "^VIX", "VIX"),
            ("Bitcoin", "BTC-USD", "BTC"),
            ("AAA Corporate Yield", "AAA", "AAA"),
        ),
    },
    {
        "key": "EU",
        "title": "Europe Markets (EU)",
        "specs": (
            ("FTSE 100", "^FTSE", None),
            ("CAC 40", "^FCHI", None),
            ("DAX", "^GDAXI", None),
            ("Euronext 100", "^N100", None),
            ("EURO STOXX 50", "^STOXX50E", None),
            ("EUR/USD", "EURUSD=X", None),
            ("GBP/USD", "GBPUSD=X", None),
        ),
    },
    {
        "key": "ASIA",
        "title": "Asia Markets (ASIA)",
        "specs": (
            ("Nikkei 225", "^N225", None),
            ("Hang Seng", "^HSI", None),
            ("Shanghai Composite", "000001.SS", None),
            ("KOSPI", "^KS11", None),
            ("TAIEX", "^TWII", None),
            ("SET Index", "^SET.BK", None),
            ("USD/JPY", "JPY=X", None),
        ),
    },
    {
        "key": "COMMODITIES",
        "title": "Commodities",
        "specs": (
            ("Crude Oil WTI", "CL=F", None),
            ("Brent Crude Oil", "BZ=F", None),
            ("Gold", "GC=F", "GOLD"),
            ("Silver", "SI=F", None),
            ("Copper", "HG=F", None),
            ("Natural Gas", "NG=F", None),
            ("Platinum", "PL=F", None),
        ),
    },
)
MARKET_TICKER_GROUPS_ALIAS = MARKET_TICKER_GROUPS
MARKET_TICKER_SPECS = tuple(
    spec for group in MARKET_TICKER_GROUPS for spec in group["specs"]
)
MARKET_TICKER_CACHE_TTL_SECONDS = 3600
MARKET_TICKER_COLORS = {
    "up": "#00c805",
    "down": "#ff3b30",
    "name": "#4da6ff",
    "card": "#161a1e",
    "bg": "#0e1117",
}


def _coerce_float(value) -> float | None:
    try:
        if value is None:
            return None
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    except (TypeError, ValueError):
        return None


def _history_close_series(history) -> list[float]:
    """Extract ordered close prices from a yfinance history DataFrame."""
    if history is None:
        return []
    try:
        if getattr(history, "empty", True):
            return []
        columns = history.columns
        series = None
        if "Close" in columns:
            series = history["Close"]
        elif isinstance(columns, pd.MultiIndex):
            for column in columns:
                if any(str(part).lower() == "close" for part in column):
                    series = history[column]
                    break
        elif "close" in [str(column).lower() for column in columns]:
            close_col = next(column for column in columns if str(column).lower() == "close")
            series = history[close_col]
        if series is None:
            return []
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
        values: list[float] = []
        for raw in series.dropna().tolist():
            parsed = _coerce_float(raw)
            if parsed is not None:
                values.append(parsed)
        return values
    except Exception:
        return []


def _previous_close_from_ticker(ticker_obj, history) -> float | None:
    if ticker_obj is not None:
        try:
            fast_info = getattr(ticker_obj, "fast_info", None)
            if fast_info is not None:
                for key in ("previous_close", "regular_market_previous_close"):
                    try:
                        if hasattr(fast_info, "get"):
                            value = fast_info.get(key)
                        else:
                            value = getattr(fast_info, key, None)
                    except Exception:
                        value = None
                    parsed = _coerce_float(value)
                    if parsed is not None and parsed > 0:
                        return parsed
        except Exception:
            pass
        try:
            info = getattr(ticker_obj, "info", None)
            if isinstance(info, dict):
                for key in ("previousClose", "regularMarketPreviousClose"):
                    parsed = _coerce_float(info.get(key))
                    if parsed is not None and parsed > 0:
                        return parsed
        except Exception:
            pass
    if history is not None:
        try:
            columns = getattr(history, "columns", [])
            for column in columns:
                if str(column).lower() in ("previous close", "prev_close"):
                    values = history[column].dropna().tolist()
                    if values:
                        parsed = _coerce_float(values[-1])
                        if parsed is not None and parsed > 0:
                            return parsed
        except Exception:
            pass
    return None


def _fetch_market_ticker_from_yfinance(symbol: str) -> dict | None:
    """Fetch latest/previous close + intraday closes (1d/5m, fallback 5d/30m)."""
    ticker_obj = None
    history = None
    for period, interval in (("1d", "5m"), ("5d", "30m")):
        try:
            ticker_obj = yf.Ticker(symbol)
            history = ticker_obj.history(
                period=period, interval=interval, auto_adjust=False
            )
            if history is not None and not getattr(history, "empty", True):
                if _history_close_series(history):
                    break
        except Exception:
            history = None
        try:
            downloaded = yf.download(
                symbol, period=period, interval=interval,
                progress=False, auto_adjust=False, threads=False,
            )
            if downloaded is not None and not getattr(downloaded, "empty", True):
                if _history_close_series(downloaded):
                    history = downloaded
                    break
        except Exception:
            history = None
    closes = _history_close_series(history)
    if not closes:
        return None
    latest = closes[-1]
    previous_close = _previous_close_from_ticker(ticker_obj, history)
    if previous_close is None:
        previous_close = closes[0] if len(closes) > 1 else latest
    change = latest - previous_close if previous_close is not None else None
    change_pct = (
        change / previous_close * 100.0
        if change is not None and previous_close not in (None, 0) else None
    )
    return {
        "latest": latest,
        "previous_close": previous_close,
        "change": change,
        "change_pct": change_pct,
        "series": closes[-60:],
        "source": "yfinance",
    }


def _fallback_market_ticker_item(
    name: str, symbol: str, macro_code: str | None, latest_macro: dict,
) -> dict:
    latest = None
    previous_close = None
    series: list[float] = []
    if macro_code:
        entry = latest_macro.get(macro_code) if latest_macro else None
        latest = _coerce_float(entry.get("value")) if entry else None
        try:
            history = load_macro_history(macro_code)
            if history is not None and not history.empty and "value" in history.columns:
                values = [
                    parsed for parsed in
                    (_coerce_float(item) for item in history["value"].tolist())
                    if parsed is not None
                ]
                if values:
                    if latest is None:
                        latest = values[-1]
                    series = values[-45:]
                    if len(values) > 1:
                        previous_close = values[-2]
        except Exception:
            series = []
    if latest is not None and previous_close is None:
        previous_close = latest
    change = latest - previous_close if latest is not None and previous_close is not None else None
    change_pct = (
        change / previous_close * 100.0
        if change is not None and previous_close not in (None, 0) else None
    )
    return {
        "name": name, "symbol": symbol,
        "latest": latest, "previous_close": previous_close,
        "change": change, "change_pct": change_pct,
        "series": series,
        "source": "sqlite_macro" if latest is not None else "unavailable",
    }


def _build_aaa_market_ticker_item(latest_macro: dict | None = None) -> dict:
    """Build the 9th ticker strip card for AAA Corporate Yield from SQLite."""
    if latest_macro is None:
        try:
            latest_macro = load_latest_macro()
        except Exception:
            latest_macro = {}
    entry = latest_macro.get("AAA") if isinstance(latest_macro, dict) else None
    latest = _coerce_float(entry.get("value")) if entry else None
    previous = None
    series: list[float] = []
    try:
        history = load_macro_history("AAA")
        if history is not None and not history.empty and "value" in history.columns:
            values = [
                parsed for parsed in
                (_coerce_float(item) for item in history["value"].tolist())
                if parsed is not None
            ]
            if values:
                if latest is None:
                    latest = values[-1]
                series = values[-45:]
                if len(values) > 1:
                    previous = values[-2]
    except Exception:
        series = []
    if latest is not None and previous is None:
        previous = latest
    change = latest - previous if latest is not None and previous is not None else None
    change_pct = (
        change / previous * 100.0
        if change is not None and previous not in (None, 0) else None
    )
    return {
        "name": "AAA Corporate Yield",
        "symbol": "AAA",
        "latest": latest,
        "previous_close": previous,
        "change": change,
        "change_pct": change_pct,
        "series": series,
        "source": "sqlite_macro" if latest is not None else "unavailable",
        "is_percent": True,
    }


def _build_market_ticker_groups(allow_network: bool = True) -> list[dict]:
    latest_macro: dict | None = None
    result_groups: list[dict] = []
    for group in MARKET_TICKER_GROUPS:
        items: list[dict] = []
        for name, symbol, macro_code in group["specs"]:
            if symbol == "AAA" or name == "AAA Corporate Yield":
                if latest_macro is None:
                    try:
                        latest_macro = load_latest_macro()
                    except Exception:
                        latest_macro = {}
                item = _build_aaa_market_ticker_item(latest_macro or {})
            else:
                item = None
                if allow_network:
                    try:
                        item = _fetch_market_ticker_from_yfinance(symbol)
                    except Exception:
                        item = None
                if item is None or item.get("latest") is None:
                    if latest_macro is None:
                        try:
                            latest_macro = load_latest_macro()
                        except Exception:
                            latest_macro = {}
                    item = _fallback_market_ticker_item(name, symbol, macro_code, latest_macro or {})
                    if item.get("latest") is None:
                        item["series"] = []
                        item["flat_baseline"] = True
            item["name"] = name
            item["symbol"] = symbol
            items.append(item)
        result_groups.append({
            "key": group["key"],
            "title": group["title"],
            "items": items,
        })
    return result_groups


def _build_market_ticker_strip_items(allow_network: bool = True) -> list[dict]:
    groups = _build_market_ticker_groups(allow_network=allow_network)
    return [item for group in groups for item in group["items"]]


@cache_data_with_db_fingerprint(ttl=3600, show_spinner=False)
def _load_market_ticker_groups_cached(allow_network: bool = True) -> list[dict]:
    return _build_market_ticker_groups(allow_network=allow_network)


_load_market_ticker_strip_cached = _load_market_ticker_groups_cached


def load_market_ticker_groups(allow_network: bool | None = None) -> list[dict]:
    """Load all 4 stacked market groups with 1-hour TTL cache + fallbacks."""
    if allow_network is None:
        # Ticker strip is RAM-only display data (cached @st.cache_data 1h; never
        # writes SQLite/files) so STOCK_APP_READ_ONLY=1 does NOT disable live
        # Yahoo here — only an explicit STOCK_APP_SKIP_MARKET_TICKER_STRIP=1 does.
        allow_network = (
            os.environ.get("STOCK_APP_SKIP_MARKET_TICKER_STRIP", "").strip() != "1"
        )
    cached = _load_market_ticker_groups_cached(bool(allow_network))
    return [
        {
            "key": group["key"],
            "title": group["title"],
            "items": [dict(item) for item in group["items"]],
        }
        for group in cached
    ]


def load_market_ticker_strip(allow_network: bool | None = None) -> list[dict]:
    """Backward-compatible flat list of all market ticker items across groups."""
    groups = load_market_ticker_groups(allow_network=allow_network)
    return [dict(item) for group in groups for item in group["items"]]


setattr(load_market_ticker_groups, "clear", _load_market_ticker_groups_cached.clear)
setattr(load_market_ticker_strip, "clear", _load_market_ticker_groups_cached.clear)


def _market_ticker_decimals(symbol: str, name: str = "") -> int:
    fx_symbols = {"EURUSD=X", "GBPUSD=X", "JPY=X"}
    fx_names = {"EUR/USD", "GBP/USD", "USD/JPY"}
    if (symbol == "^TNX" or name == "10-Yr Bond"
            or symbol in fx_symbols or name in fx_names):
        return 4
    return 2


def _build_market_sparkline_svg(item: dict, index: int,
                                width: int = 132, height: int = 48) -> str:
    _t = _pt()
    item_name = str(item.get("name") or "")
    symbol = str(item.get("symbol") or "")
    series = [
        parsed for parsed in
        (_coerce_float(value) for value in (item.get("series") or []))
        if parsed is not None
    ]
    previous_close = _coerce_float(item.get("previous_close"))
    latest = _coerce_float(item.get("latest"))
    uid = f"mts{index}-{re.sub(r'[^A-Za-z0-9]', '', symbol) or 'x'}"
    clip_above = f"{uid}-clip-above"
    clip_below = f"{uid}-clip-below"
    grad_above = f"{uid}-grad-above"
    grad_below = f"{uid}-grad-below"
    up_color = _t["ticker-up"]
    down_color = _t["ticker-down"]
    baseline_value = previous_close if previous_close is not None else latest
    baseline_y = height / 2.0
    line_paths = ""
    area_paths = ""
    dot = ""
    if series:
        if len(series) == 1:
            series = [series[0], series[0]]
        all_values = list(series)
        if baseline_value is not None:
            all_values.append(baseline_value)
        min_value = min(all_values)
        max_value = max(all_values)
        if abs(max_value - min_value) < 1e-12:
            delta = abs(max_value) * 0.002 or 0.01
            min_value -= delta
            max_value += delta
        span = max_value - min_value
        pad_x, pad_y = 4.0, 5.0
        plot_w = width - 2.0 * pad_x
        plot_h = height - 2.0 * pad_y

        def _x_at(idx: int) -> float:
            if len(series) <= 1:
                return pad_x + plot_w / 2.0
            return pad_x + (idx / (len(series) - 1)) * plot_w

        def _y_at(value: float) -> float:
            return pad_y + (max_value - value) / span * plot_h

        points = [(_x_at(idx), _y_at(value)) for idx, value in enumerate(series)]
        if baseline_value is not None:
            baseline_y = _y_at(baseline_value)
        baseline_y = max(0.0, min(float(height), baseline_y))
        line_d = "M " + " L ".join(f"{x:.2f} {y:.2f}" for x, y in points)
        first_x, last_x = points[0][0], points[-1][0]
        area_d = (
            line_d + f" L {last_x:.2f} {baseline_y:.2f}"
            f" L {first_x:.2f} {baseline_y:.2f} Z"
        )
        line_paths = (
            f'<g clip-path="url(#{clip_above})">'
            f'<path d="{line_d}" fill="none" stroke="{up_color}" '
            'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/></g>'
            f'<g clip-path="url(#{clip_below})">'
            f'<path d="{line_d}" fill="none" stroke="{down_color}" '
            'stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/></g>'
        )
        area_paths = (
            f'<g clip-path="url(#{clip_above})">'
            f'<path d="{area_d}" fill="url(#{grad_above})" stroke="none"/></g>'
            f'<g clip-path="url(#{clip_below})">'
            f'<path d="{area_d}" fill="url(#{grad_below})" stroke="none"/></g>'
        )
        end_x, end_y = points[-1]
        if latest is not None and baseline_value is not None:
            dot_color = up_color if latest >= baseline_value else down_color
        else:
            dot_color = _t["muted"]
        dot = (
            f'<circle cx="{end_x:.2f}" cy="{end_y:.2f}" r="2.7" '
            f'fill="{dot_color}" stroke="{_t["ticker-card"]}" '
            'stroke-width="0.8"/>'
        )
    baseline = (
        f'<line x1="4" y1="{baseline_y:.2f}" x2="{width - 4}" y2="{baseline_y:.2f}" '
        f'stroke="{_t["muted"]}" stroke-width="1" stroke-dasharray="2 3" '
        'stroke-opacity="0.75"/>'
    )
    safe_label = html.escape(f"{item_name} sparkline")
    defs = (
        '<defs>'
        f'<clipPath id="{clip_above}"><rect x="0" y="0" width="{width}" '
        f'height="{baseline_y:.2f}"/></clipPath>'
        f'<clipPath id="{clip_below}"><rect x="0" y="{baseline_y:.2f}" '
        f'width="{width}" height="{max(0.0, height - baseline_y):.2f}"/></clipPath>'
        f'<linearGradient id="{grad_above}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{up_color}" stop-opacity="0.36"/>'
        f'<stop offset="100%" stop-color="{up_color}" stop-opacity="0.02"/>'
        '</linearGradient>'
        f'<linearGradient id="{grad_below}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{down_color}" stop-opacity="0.06"/>'
        f'<stop offset="100%" stop-color="{down_color}" stop-opacity="0.36"/>'
        '</linearGradient>'
        '</defs>'
    )
    return (
        f'<svg class="market-sparkline-svg" xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'role="img" aria-label="{safe_label}">'
        f'{defs}{baseline}{area_paths}{line_paths}{dot}</svg>'
    )


def _normalize_market_ticker_groups(data) -> list[dict]:
    if data is None:
        groups = load_market_ticker_groups()
        return [
            {"key": g["key"], "title": g["title"], "items": list(g["items"])}
            for g in groups
        ]
    if isinstance(data, dict):
        data = [data]
    if not data:
        return []
    first = data[0]
    if isinstance(first, dict) and isinstance(first.get("items"), list):
        return [
            {
                "key": str(group.get("key") or ""),
                "title": str(group.get("title") or group.get("key") or "Market"),
                "items": list(group.get("items") or []),
            }
            for group in data if isinstance(group, dict)
        ]
    flat_items = [item for item in data if isinstance(item, dict)]
    by_symbol = {
        str(item.get("symbol") or "").strip().upper(): item for item in flat_items
    }
    by_name = {
        str(item.get("name") or "").strip(): item for item in flat_items
    }
    normalized_groups: list[dict] = []
    for group in MARKET_TICKER_GROUPS:
        items: list[dict] = []
        for name, symbol, macro_code in group["specs"]:
            item = by_symbol.get(symbol.upper()) or by_name.get(name)
            if item is None:
                item = _fallback_market_ticker_item(name, symbol, macro_code, {})
                item["series"] = []
                item["name"] = name
                item["symbol"] = symbol
            items.append(item)
        normalized_groups.append({
            "key": group["key"], "title": group["title"], "items": items,
        })
    return normalized_groups


def _build_market_ticker_card_html(item: dict, index: int) -> str:
    name = str(item.get("name") or item.get("symbol") or "Market")
    symbol = str(item.get("symbol") or "")
    decimals = _market_ticker_decimals(symbol, name)
    latest = _coerce_float(item.get("latest"))
    change = _coerce_float(item.get("change"))
    change_pct = _coerce_float(item.get("change_pct"))
    is_percent = (
        bool(item.get("is_percent"))
        or symbol == "AAA" or name == "AAA Corporate Yield"
    )
    if latest is None:
        price_text = "--"
    elif is_percent:
        price_text = f"{latest:.2f}%"
    else:
        price_text = f"{latest:,.{decimals}f}"
    if change is None:
        delta_text = "--"
        delta_class = "flat"
    elif is_percent:
        if change_pct is not None:
            delta_text = f"{change:+.2f}% ({change_pct:+.2f}%)"
        else:
            delta_text = f"{change:+.2f}%"
        delta_class = "up" if change >= 0 else "down"
    else:
        signed_change = f"{change:+,.{decimals}f}"
        if change_pct is not None:
            delta_text = f"{signed_change} {change_pct:+.2f}%"
        else:
            delta_text = signed_change
        delta_class = "up" if change >= 0 else "down"
    svg = _build_market_sparkline_svg(item, index)
    return (
        f'<div class="market-ticker-card" data-symbol="{html.escape(symbol)}">'
        '<div class="market-ticker-left">'
        f'<div class="market-ticker-name">{html.escape(name)}</div>'
        f'<div class="market-ticker-price">{html.escape(price_text)}</div>'
        f'<div class="market-ticker-delta {delta_class}">'
        f'{html.escape(delta_text)}</div>'
        '</div>'
        '<div class="market-ticker-sparkline">'
        f'{svg}'
        '</div>'
        '</div>'
    )


def build_market_ticker_strip_html(data=None) -> str:
    groups = _normalize_market_ticker_groups(data)
    section_html: list[str] = []
    global_index = 0
    for group in groups:
        cards: list[str] = []
        for item in group.get("items") or []:
            cards.append(_build_market_ticker_card_html(item, global_index))
            global_index += 1
        title = str(group.get("title") or group.get("key") or "Market")
        key = str(group.get("key") or title)
        section_html.append(
            f'<section class="market-group-section" '
            f'data-market-group="{html.escape(key)}">'
            f'<div class="market-group-header">{html.escape(title)}</div>'
            '<div class="market-ticker-strip">'
            + "".join(cards)
            + '</div></section>'
        )
    styles = """
    <style>
    .market-ticker-strip-wrap {
        width: 100%;
        overflow-x: auto;
        padding: 8px;
        border-radius: 12px;
        background: var(--fin-bg);
        border: 1px solid var(--fin-border-strip);
    }
    .market-group-section + .market-group-section { margin-top: 14px; }
    .market-group-header {
        color: var(--fin-text);
        font-size: 0.95rem;
        font-weight: 800;
        letter-spacing: 0.02em;
        padding: 8px 12px;
        margin-bottom: 8px;
        border-radius: 8px;
        background: var(--fin-ticker-card);
        border: 1px solid var(--fin-border-group-head);
        border-left: 4px solid var(--fin-ticker-name);
    }
    .market-ticker-strip {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
        gap: 10px;
        align-items: stretch;
    }
    .market-ticker-card {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        min-height: 86px;
        padding: 10px 12px;
        background: var(--fin-ticker-card);
        border: 1px solid var(--fin-border-ticker-card);
        border-radius: 10px;
        box-shadow: 0 2px 8px var(--fin-shadow-card);
    }
    .market-ticker-left {
        min-width: 0;
        display: flex;
        flex-direction: column;
        gap: 2px;
    }
    .market-ticker-name {
        color: var(--fin-ticker-name);
        font-size: 0.86rem;
        font-weight: 700;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .market-ticker-price {
        color: var(--fin-ticker-text);
        font-weight: 800;
        font-size: 1.18rem;
        line-height: 1.25;
        white-space: nowrap;
    }
    .market-ticker-delta {
        font-size: 0.82rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .market-ticker-delta.up { color: var(--fin-ticker-up); }
    .market-ticker-delta.down { color: var(--fin-ticker-down); }
    .market-ticker-delta.flat { color: var(--fin-muted); }
    .market-ticker-sparkline {
        flex: 0 0 auto;
        display: flex;
        align-items: center;
        justify-content: flex-end;
    }
    svg.market-sparkline-svg {
        display: block;
        overflow: visible;
    }
    </style>
    """
    return (
        styles + '<div class="market-ticker-strip-wrap">'
        + "".join(section_html) + "</div>"
    )


def render_market_ticker_strip(data=None) -> None:
    if data is None:
        data = load_market_ticker_groups()
    st.markdown(build_market_ticker_strip_html(data), unsafe_allow_html=True)


FINVIZ_HEATMAP_SCALE = [
    [0.0, "#c92a2a"],
    [0.5, "#262930"],
    [1.0, "#00b805"],
]
MARKET_HEATMAP_TIMEFRAMES = ("1D", "5D", "1M", "YTD")


def _fallback_market_heatmap_item(ticker: str) -> dict:
    """Neutral placeholder when neither Yahoo nor SQLite has real data.

    Keeps every numeric field None (never 0.0 / $1) so the UI renders -- / N/A;
    the treemap still draws a 1.0-size box via _heatmap_row_cap for sizing only.
    """
    return {
        "ticker": ticker,
        "sector": "Other",
        "industry": "General",
        "market_cap": None,
        "price": None,
        "returns": {"1D": None, "5D": None, "1M": None, "YTD": None},
        "return_1d": None,
        "return_5d": None,
        "return_1m": None,
        "return_ytd": None,
        "source": "unavailable",
        "as_of": None,
    }


def _sqlite_snapshot_heatmap_item(ticker: str) -> dict | None:
    """Read-only fallback from market_daily / __YAHOO_SNAPSHOT_JSON__ (no writes).

    Prefers the latest row that carries a snapshot JSON (sector, industry,
    market_cap, price, 1D change_pct); otherwise uses the latest market_daily
    price row only. 5D / 1M / YTD are always None here (no real history stored).
    """
    ticker = str(ticker or "").upper()
    conn = None
    row = None
    try:
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT price_date, fetched_at, close_price_usd, close_price_local,"
                " market_cap_usd, quality_notes FROM market_daily"
                " WHERE ticker=?"
                " ORDER BY CASE WHEN quality_notes LIKE '%__YAHOO_SNAPSHOT_JSON__%'"
                " THEN 0 ELSE 1 END, price_date DESC, fetched_at DESC LIMIT 1",
                (ticker,),
            ).fetchone()
        except Exception:
            row = conn.execute(
                "SELECT price_date, close_price_usd, close_price_local,"
                " market_cap_usd, quality_notes FROM market_daily"
                " WHERE ticker=? AND quality_notes LIKE '%__YAHOO_SNAPSHOT_JSON__%'"
                " ORDER BY price_date DESC LIMIT 1",
                (ticker,),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT price_date, close_price_usd, close_price_local,"
                    " market_cap_usd, quality_notes FROM market_daily"
                    " WHERE ticker=? ORDER BY price_date DESC LIMIT 1",
                    (ticker,),
                ).fetchone()
    except Exception:
        row = None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    if row is None:
        return None
    data = dict(row)
    extras = _parse_yahoo_snapshot_note(data.get("quality_notes"))
    sector = str(extras.get("sector") or "").strip() or "Other"
    industry = str(extras.get("industry") or "").strip() or "General"
    market_cap = _coerce_float(data.get("market_cap_usd"))
    if market_cap is None or market_cap <= 0:
        market_cap = _coerce_float(extras.get("market_cap"))
    if market_cap is not None and market_cap <= 0:
        market_cap = None
    price = _coerce_float(data.get("close_price_usd"))
    if price is None:
        price = _coerce_float(data.get("close_price_local"))
    if price is None:
        price = _coerce_float(extras.get("price"))
    change_1d = _coerce_float(extras.get("change_pct"))
    if change_1d is None:
        previous = _coerce_float(extras.get("previous_close"))
        if price is not None and previous not in (None, 0):
            change_1d = (price - previous) / abs(previous) * 100.0
    price_date = data.get("price_date")
    fetched_at = data.get("fetched_at")
    as_of_parts = []
    if price_date:
        as_of_parts.append(str(price_date))
    if fetched_at:
        as_of_parts.append(f"fetched {fetched_at}")
    return {
        "ticker": ticker,
        "sector": sector,
        "industry": industry,
        "market_cap": market_cap,
        "price": price,
        "returns": {"1D": change_1d, "5D": None, "1M": None, "YTD": None},
        "return_1d": change_1d,
        "return_5d": None,
        "return_1m": None,
        "return_ytd": None,
        "source": "sqlite_snapshot",
        "as_of": " · ".join(as_of_parts) or None,
        "price_date": price_date,
        "fetched_at": fetched_at,
    }


def _extract_close_series_with_dates(history) -> tuple[list[float], list]:
    if history is None or getattr(history, "empty", True):
        return [], []
    try:
        columns = history.columns
        series = None
        if "Close" in columns:
            series = history["Close"]
        elif isinstance(columns, pd.MultiIndex):
            for column in columns:
                if any(str(part).lower() == "close" for part in column):
                    series = history[column]
                    break
        elif "close" in [str(column).lower() for column in columns]:
            close_col = next(column for column in columns if str(column).lower() == "close")
            series = history[close_col]
        if series is None:
            return [], []
        if isinstance(series, pd.DataFrame):
            series = series.iloc[:, 0]
        closes: list[float] = []
        dates: list = []
        for idx, raw in series.items():
            parsed = _coerce_float(raw)
            if parsed is None:
                continue
            day = None
            try:
                stamp = pd.Timestamp(idx)
                if not pd.isna(stamp):
                    day = stamp.date()
            except Exception:
                day = None
            closes.append(parsed)
            dates.append(day)
        return closes, dates
    except Exception:
        return [], []


def _pct_return_from_base(latest: float | None, base: float | None) -> float | None:
    if latest is None or base is None or base == 0:
        return None
    try:
        return float((latest - base) / abs(base) * 100.0)
    except Exception:
        return None


def _compute_heatmap_returns(closes: list[float], dates: list, info: dict) -> dict:
    latest = closes[-1] if closes else _coerce_float(
        info.get("currentPrice") or info.get("regularMarketPrice")
    )
    if len(closes) < 2 or latest is None:
        one_day = _coerce_float(info.get("regularMarketChangePercent"))
        return {
            "1D": one_day, "5D": None, "1M": None, "YTD": None,
        }
    r1 = _pct_return_from_base(latest, closes[-2])
    # Missing real history -> None (never invent 0.0% / approximate period returns)
    r5 = _pct_return_from_base(latest, closes[-6]) if len(closes) >= 6 else None
    r1m = _pct_return_from_base(latest, closes[-22]) if len(closes) >= 22 else None
    rytd = None
    valid = [(day, close) for day, close in zip(dates, closes) if day is not None]
    if valid:
        last_day, last_close = valid[-1]
        prior_year = [(day, close) for day, close in valid if day.year < last_day.year]
        if prior_year:
            rytd = _pct_return_from_base(last_close, prior_year[-1][1])
    return {"1D": r1, "5D": r5, "1M": r1m, "YTD": rytd}


def _fetch_market_heatmap_item(ticker: str) -> dict | None:
    """Fetch strictly display-only yfinance data for one ticker.

    Returns None on failure so the caller can try the read-only SQLite snapshot fallback.
    """
    ticker_obj = None
    info: dict = {}
    try:
        ticker_obj = yf.Ticker(ticker)
        try:
            raw_info = ticker_obj.info
            if isinstance(raw_info, dict):
                info = raw_info
        except Exception:
            info = {}
    except Exception:
        return None
    try:
        sector = str(info.get("sector") or "").strip() or "Other"
        industry = str(info.get("industry") or "").strip() or "General"
        market_cap = _coerce_float(info.get("marketCap"))
        if market_cap is not None and market_cap <= 0:
            market_cap = None
        history = None
        for period, interval in (("1y", "1d"), ("6mo", "1d"), ("3mo", "1d")):
            try:
                candidate = ticker_obj.history(
                    period=period, interval=interval, auto_adjust=False
                )
                if candidate is not None and not getattr(candidate, "empty", True):
                    history = candidate
                    break
            except Exception:
                history = None
        if history is None or getattr(history, "empty", True):
            try:
                candidate = yf.download(
                    ticker, period="1y", interval="1d",
                    progress=False, auto_adjust=False, threads=False,
                )
                if candidate is not None and not getattr(candidate, "empty", True):
                    history = candidate
            except Exception:
                history = None
        closes, dates = _extract_close_series_with_dates(history)
        price = _coerce_float(info.get("currentPrice"))
        if price is None:
            price = _coerce_float(info.get("regularMarketPrice"))
        if price is None and closes:
            price = closes[-1]
        has_live_data = bool(
            closes or price is not None or market_cap is not None
            or sector != "Other" or industry != "General"
        )
        if not has_live_data:
            return None
        returns = _compute_heatmap_returns(closes, dates, info)
        valid_days = [day for day in dates if day is not None]
        return {
            "ticker": str(ticker or "").upper(),
            "sector": sector,
            "industry": industry,
            "market_cap": market_cap,
            "price": price,
            "returns": returns,
            "return_1d": returns["1D"],
            "return_5d": returns["5D"],
            "return_1m": returns["1M"],
            "return_ytd": returns["YTD"],
            "source": "yfinance",
            "as_of": str(valid_days[-1]) if valid_days else None,
        }
    except Exception:
        return None


def _load_stored_company_tickers() -> list[str]:
    conn = None
    try:
        conn = get_connection()
        rows = conn.execute(
            "SELECT ticker FROM companies ORDER BY ticker"
        ).fetchall()
        result: list[str] = []
        for row in rows:
            value = row["ticker"] if isinstance(row, sqlite3.Row) else row[0]
            ticker = str(value or "").strip().upper()
            if ticker:
                result.append(ticker)
        return result
    except Exception:
        return []
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _build_market_heatmap_items(
    tickers: tuple[str, ...], allow_network: bool = True
) -> list[dict]:
    items: list[dict] = []
    for ticker in tickers:
        item = None
        if allow_network:
            try:
                item = _fetch_market_heatmap_item(ticker)
            except Exception:
                item = None
        if item is None:
            # Yahoo failed/skipped: read-only fallback from __YAHOO_SNAPSHOT_JSON__
            # / market_daily; per-ticker isolation so one failure can't kill the treemap.
            try:
                item = _sqlite_snapshot_heatmap_item(ticker)
            except Exception:
                item = None
        if item is None:
            item = _fallback_market_heatmap_item(ticker)
        items.append(item)
    return items


@cache_data_with_db_fingerprint(ttl=3600, show_spinner=False)
def _load_market_heatmap_data_cached(
    tickers: tuple[str, ...], allow_network: bool = True
) -> list[dict]:
    return _build_market_heatmap_items(tickers, allow_network=allow_network)


def load_market_heatmap_data(
    tickers=None, allow_network: bool | None = None
) -> list[dict]:
    """Load display-only heatmap data with 1-hour TTL cache + fallbacks."""
    if tickers is None:
        normalized_tickers = tuple(_load_stored_company_tickers())
    else:
        normalized_tickers = tuple(
            str(ticker).strip().upper() for ticker in tickers if str(ticker).strip()
        )
    if allow_network is None:
        # Pattern matches ticker strip: RO enables RAM-only live display data;
        # only an explicit STOCK_APP_SKIP_MARKET_HEATMAP=1 disables network.
        allow_network = (
            os.environ.get("STOCK_APP_SKIP_MARKET_HEATMAP", "").strip() != "1"
        )
    cached = _load_market_heatmap_data_cached(
        normalized_tickers, bool(allow_network)
    )
    return [dict(item) for item in cached]


setattr(load_market_heatmap_data, "clear", _load_market_heatmap_data_cached.clear)


def _heatmap_row_real_cap(row: dict) -> float | None:
    for key in ("market_cap", "marketCap", "market_cap_usd", "cap"):
        value = _coerce_float(row.get(key))
        if value is not None and value > 0:
            return value
    return None


def _heatmap_row_cap(row: dict) -> float:
    """Treemap sizing weight only (placeholder 1.0 when cap is unknown)."""
    value = _heatmap_row_real_cap(row)
    return value if value is not None else 1.0


def _heatmap_row_return(row: dict, timeframe: str) -> float | None:
    returns = row.get("returns")
    if isinstance(returns, dict):
        for key in (timeframe, timeframe.upper(), timeframe.lower()):
            if key in returns:
                parsed = _coerce_float(returns.get(key))
                if parsed is not None:
                    return parsed
    lower = timeframe.lower()
    for key in (f"return_{lower}", f"change_{lower}", f"change_pct_{lower}",
                f"{lower}_return", f"return_{timeframe}"):
        parsed = _coerce_float(row.get(key))
        if parsed is not None:
            return parsed
    return _coerce_float(row.get(timeframe))


def _format_heatmap_market_cap(value: float | None) -> str:
    if value is None:
        return "--"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "--"
    if number >= 1e12:
        return f"${number / 1e12:,.2f}T"
    if number >= 1e9:
        return f"${number / 1e9:,.2f}B"
    if number >= 1e6:
        return f"${number / 1e6:,.2f}M"
    return f"${number:,.0f}"


def build_market_heatmap_figure(rows: list[dict], timeframe: str = "1D"):
    """Build Finviz-style dark Plotly Treemap: Sector -> Industry -> Ticker."""
    _t = _pt()
    if timeframe not in MARKET_HEATMAP_TIMEFRAMES:
        timeframe = "1D"
    if not rows:
        return None
    grouped: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        ticker = str(row.get("ticker") or row.get("Ticker") or "").strip().upper()
        if not ticker:
            continue
        sector = str(row.get("sector") or row.get("Sector") or "").strip() or "Other"
        industry = str(
            row.get("industry") or row.get("Industry") or ""
        ).strip() or "General"
        grouped.setdefault(sector, {}).setdefault(industry, []).append(row)
    if not grouped:
        return None
    labels: list[str] = []
    ids: list[str] = []
    parents: list[str] = []
    values: list[float] = []
    colors: list[float] = []
    texts: list[str] = []
    customdata: list[list[str]] = []
    for sector in sorted(grouped):
        sector_id = f"SECTOR::{sector}"
        industry_map = grouped[sector]
        sector_cap = 0.0
        sector_real_cap = 0.0
        prepared: dict[str, list[tuple[str, float, float | None, str, str, str, str, str]]] = {}
        for industry in sorted(industry_map):
            leaves = []
            for row in sorted(industry_map[industry],
                              key=lambda r: str(r.get("ticker") or r.get("Ticker") or "")):
                ticker = str(row.get("ticker") or row.get("Ticker") or "").strip().upper()
                cap = _heatmap_row_cap(row)
                real_cap = _heatmap_row_real_cap(row)
                pct = _heatmap_row_return(row, timeframe)
                price = _coerce_float(row.get("price") or row.get("Price"))
                price_text = f"${price:,.2f}" if price is not None else "--"
                pct_text = f"{pct:+.2f}%" if pct is not None else "N/A"
                cap_text = _format_heatmap_market_cap(real_cap)
                source_label = str(row.get("source") or "").strip() or "N/A"
                as_of_text = str(row.get("as_of") or "").strip() or "--"
                leaves.append((ticker, cap, pct, price_text, pct_text, cap_text,
                               source_label, as_of_text))
                sector_cap += cap
                if real_cap is not None:
                    sector_real_cap += real_cap
            prepared[industry] = leaves
        labels.append(sector)
        ids.append(sector_id)
        parents.append("")
        values.append(sector_cap)
        colors.append(0.0)
        texts.append(f"<b>{html.escape(sector)}</b>")
        customdata.append([
            sector, sector, "", "", "",
            _format_heatmap_market_cap(sector_real_cap if sector_real_cap > 0 else None),
            "", "",
        ])
        for industry in sorted(prepared):
            industry_id = f"INDUSTRY::{sector}::{industry}"
            leaves = prepared[industry]
            industry_cap = sum(leaf[1] for leaf in leaves)
            industry_real_cap = sum(
                (_heatmap_row_real_cap(row) or 0.0)
                for row in industry_map[industry]
            )
            labels.append(industry)
            ids.append(industry_id)
            parents.append(sector_id)
            values.append(industry_cap)
            colors.append(0.0)
            texts.append(f"<b>{html.escape(industry)}</b>")
            customdata.append([
                industry, sector, industry, "", "",
                _format_heatmap_market_cap(industry_real_cap if industry_real_cap > 0 else None),
                "", "",
            ])
            for (ticker, cap, pct, price_text, pct_text, cap_text,
                 source_label, as_of_text) in leaves:
                labels.append(ticker)
                ids.append(f"TICKER::{sector}::{industry}::{ticker}")
                parents.append(industry_id)
                values.append(cap)
                colors.append(0.0 if pct is None else pct)
                texts.append(f"<b>{html.escape(ticker)}</b><br>{pct_text}")
                customdata.append([
                    ticker, sector, industry, price_text, pct_text, cap_text,
                    source_label, as_of_text,
                ])
    figure = go.Figure(go.Treemap(
        type="treemap",
        labels=labels,
        ids=ids,
        parents=parents,
        values=values,
        text=texts,
        textinfo="text",
        texttemplate="%{text}",
        textposition="middle center",
        textfont=dict(color=_t["heatmap-text"], size=13),
        marker=dict(
            colors=colors,
            colorscale=[
                [0.0, _t["heatmap-down"]],
                [0.5, _t["heatmap-mid"]],
                [1.0, _t["heatmap-up"]],
            ],
            cmin=-5.0,
            cmax=5.0,
            line=dict(color=_t["heatmap-line"], width=1),
            showscale=True,
            colorbar=dict(
                title="% Change",
                tickfont=dict(color=_t["heatmap-label"]),
                title_font=dict(color=_t["heatmap-label"]),
                outlinewidth=0,
            ),
        ),
        customdata=customdata,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Sector: %{customdata[1]}<br>"
            "Industry: %{customdata[2]}<br>"
            "Price: %{customdata[3]}<br>"
            "% Change: %{customdata[4]}<br>"
            "Market Cap: %{customdata[5]}<br>"
            "Source: %{customdata[6]}<br>"
            "As Of: %{customdata[7]}<extra></extra>"
        ),
        tiling=dict(pad=2),
        branchvalues="total",
        root_color=_t["heatmap-root"],
        pathbar=dict(
            visible=True, side="top", thickness=18,
            textfont=dict(color=_t["heatmap-label"], size=12),
        ),
    ))
    figure.update_layout(
        paper_bgcolor=_t["bg"],
        plot_bgcolor=_t["bg"],
        font=dict(color=_t["text"]),
        margin=dict(t=6, l=4, r=4, b=4),
        height=560,
    )
    return figure


def render_market_heatmap() -> None:
    st.subheader("Portfolio & Watchlist Heatmap")
    timeframe = st.radio(
        "Timeframe",
        options=list(MARKET_HEATMAP_TIMEFRAMES),
        index=0,
        horizontal=True,
        key="market_heatmap_timeframe",
    )
    rows = load_market_heatmap_data()
    figure = build_market_heatmap_figure(rows, timeframe)
    if figure is None:
        st.info("ยังไม่มีข้อมูลหุ้นสำหรับ Heatmap")
        return
    st.plotly_chart(
        figure, use_container_width=True, theme=None,
        config={"displayModeBar": False}
    )


MACRO_AUTO_REFRESH_FLAG = "macro_auto_refreshed_once"
MACRO_REFRESH_TTL_SECONDS = 3600  # 1-hour persistent SQLite-backed TTL


def parse_macro_timestamp(value) -> datetime | None:
    """Parse macro_rates.fetched_at into an aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            try:
                parsed = datetime.strptime(text, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def get_latest_macro_updated_at(db_path=None) -> datetime | None:
    """Return MAX(macro_rates.fetched_at) from SQLite (None if empty/error)."""
    conn = None
    try:
        conn = get_connection(db_path) if db_path is not None else get_connection()
        row = conn.execute(
            "SELECT MAX(fetched_at) AS latest FROM macro_rates"
        ).fetchone()
        if row is None:
            return None
        value = row["latest"] if isinstance(row, sqlite3.Row) else row[0]
        return parse_macro_timestamp(value)
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _stamp_macro_rates_updated_at(db_path=None, now_utc: datetime | None = None) -> None:
    """Persist the successful refresh timestamp (UTC) onto macro_rates rows."""
    conn = None
    try:
        conn = get_connection(db_path) if db_path is not None else get_connection()
        stamp = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        conn.execute(
            "UPDATE macro_rates SET fetched_at = ?",
            (stamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),),
        )
        conn.commit()
    except Exception:
        try:
            if conn is not None:
                conn.rollback()
        except Exception:
            pass
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def auto_refresh_macro_indicators_once(
    state=None, db_path=None, now: datetime | None = None
) -> dict | None:
    """TTL-gated auto Macro refresh: refresh if empty or fetched_at >= 1h old.

    Fresh SQLite macro_rates (< 1 hour) are reused immediately without any
    Yahoo/FRED network call, even in a brand-new session/tab/app restart.
    Failed refreshes return cached SQLite rows without raising.
    """
    target_state = st.session_state if state is None else state
    try:
        if target_state.get(MACRO_AUTO_REFRESH_FLAG):
            return None
        target_state[MACRO_AUTO_REFRESH_FLAG] = True
    except Exception:
        return None
    if skip_enabled("STOCK_APP_SKIP_MACRO_REFRESH"):
        return None
    now_utc = now or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    now_utc = now_utc.astimezone(timezone.utc)
    latest = get_latest_macro_updated_at(db_path=db_path)
    age_seconds = (now_utc - latest).total_seconds() if latest is not None else None
    if (
        latest is not None
        and age_seconds is not None
        and age_seconds < MACRO_REFRESH_TTL_SECONDS
    ):
        return {
            "pipeline": "macro_backfill",
            "rows": 0,
            "ohlc_rows": 0,
            "missing": [],
            "errors": [],
            "refreshed": False,
            "skipped": True,
            "reason": "fresh_sqlite_cache",
            "fallback": False,
            "latest_updated_at": latest.isoformat(),
            "age_seconds": age_seconds,
        }
    stats: dict
    try:
        with st.spinner("กำลังอัปเดตข้อมูล Macro อัตโนมัติ..."):
            if db_path is None:
                stats = dict(backfill_macro_history() or {})
            else:
                stats = dict(backfill_macro_history(db_path=db_path) or {})
    except Exception as exc:
        stats = {
            "pipeline": "macro_backfill",
            "rows": 0, "ohlc_rows": 0, "missing": [],
            "errors": [f"{type(exc).__name__}: {exc}"[:300]],
            "refreshed": False,
            "skipped": False,
            "reason": "refresh_failed_fallback_sqlite",
            "fallback": True,
        }
        try:
            st.cache_data.clear()
        except Exception:
            pass
        return stats
    stats.setdefault("pipeline", "macro_backfill")
    stats["skipped"] = False
    if stats.get("errors"):
        stats["refreshed"] = False
        stats["fallback"] = True
        stats["reason"] = "refresh_failed_fallback_sqlite"
    elif int(stats.get("rows") or 0) > 0:
        _stamp_macro_rates_updated_at(db_path=db_path, now_utc=now_utc)
        stats["refreshed"] = True
        stats["fallback"] = False
        stats["latest_updated_at"] = now_utc.isoformat()
    else:
        stats["refreshed"] = False
        stats["fallback"] = bool(stats.get("missing"))
        stats["reason"] = "refresh_no_rows_fallback_sqlite"
    try:
        st.cache_data.clear()
    except Exception:
        pass
    return stats


YAHOO_PORTFOLIO_REFRESH_TTL_SECONDS = 3600
YAHOO_PORTFOLIO_AUTO_CHECK_KEY = "_yahoo_portfolio_auto_checked_at"


def refresh_yahoo_portfolio_batch(*args, **kwargs):
    """Delegate to ingestor scalable batch Yahoo refresh (patchable seam)."""
    return ingestor.refresh_yahoo_portfolio_batch(*args, **kwargs)


def get_latest_portfolio_yahoo_refresh_at(db_path=None):
    return ingestor.get_latest_portfolio_yahoo_refresh_at(db_path=db_path)


def stamp_portfolio_yahoo_refresh_timestamp(db_path=None, now_utc=None):
    return ingestor.stamp_portfolio_yahoo_refresh_timestamp(
        db_path=db_path, now_utc=now_utc
    )


def get_latest_market_daily_fetched_at(ticker: str, db_path=None):
    """Latest market_daily.fetched_at timestamp for one ticker from SQLite."""
    ticker = str(ticker or "").strip().upper()
    if not ticker:
        return None
    conn = None
    try:
        if db_path is not None:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
        else:
            conn = get_connection()
        row = conn.execute(
            "SELECT MAX(fetched_at) AS latest FROM market_daily"
            " WHERE upper(ticker)=?",
            (ticker,),
        ).fetchone()
        if row is None:
            return None
        try:
            value = row["latest"]
        except Exception:
            value = row[0]
        return parse_macro_timestamp(value)
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def market_daily_is_fresh(
    ticker: str,
    ttl_seconds: int = YAHOO_PORTFOLIO_REFRESH_TTL_SECONDS,
    db_path=None,
    now: datetime | None = None,
) -> bool:
    """True when ticker's market_daily fetched_at is younger than TTL (<1h)."""
    latest = get_latest_market_daily_fetched_at(ticker, db_path=db_path)
    if latest is None:
        return False
    now_utc = now or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    now_utc = now_utc.astimezone(timezone.utc)
    age_seconds = (now_utc - latest).total_seconds()
    return age_seconds < int(ttl_seconds)


def auto_refresh_yahoo_portfolio_once(
    state=None, db_path=None, now: datetime | None = None
) -> dict | None:
    """First-visit-of-day full Yahoo batch + hourly price-only TTL refresh.

    Timestamp metadata is persisted in SQLite (portfolio-level MAX from
    market_daily.fetched_at; stamped back to the latest row after refresh).
    First visit of the day runs include_dividends=True; later same-day calls
    run include_dividends=False when the 1-hour TTL expires and skip when fresh.
    """
    target_state = st.session_state if state is None else state
    now_utc = now or datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    now_utc = now_utc.astimezone(timezone.utc)
    stamp_key = now_utc.isoformat()
    try:
        if target_state.get(YAHOO_PORTFOLIO_AUTO_CHECK_KEY) == stamp_key:
            return None
    except Exception:
        return None
    if skip_enabled("STOCK_APP_SKIP_YAHOO_PORTFOLIO_REFRESH"):
        try:
            target_state[YAHOO_PORTFOLIO_AUTO_CHECK_KEY] = stamp_key
        except Exception:
            pass
        return None
    tickers = stored_tickers_for_refresh(db_path=db_path)
    if not tickers:
        try:
            target_state[YAHOO_PORTFOLIO_AUTO_CHECK_KEY] = stamp_key
        except Exception:
            pass
        return {
            "pipeline": "market_daily_batch",
            "refreshed": False,
            "skipped": True,
            "reason": "no_tickers",
            "rows": 0,
            "dividend_rows": 0,
            "errors": [],
        }
    latest = get_latest_portfolio_yahoo_refresh_at(db_path=db_path)
    latest_date = latest.astimezone(timezone.utc).date() if latest else None
    first_of_day = latest is None or latest_date != now_utc.date()
    age_seconds = (
        (now_utc - latest).total_seconds() if latest is not None else None
    )
    if (
        not first_of_day
        and latest is not None
        and age_seconds is not None
        and age_seconds < YAHOO_PORTFOLIO_REFRESH_TTL_SECONDS
    ):
        try:
            target_state[YAHOO_PORTFOLIO_AUTO_CHECK_KEY] = stamp_key
        except Exception:
            pass
        return {
            "pipeline": "market_daily_batch",
            "refreshed": False,
            "skipped": True,
            "reason": "fresh_sqlite_cache",
            "rows": 0,
            "dividend_rows": 0,
            "errors": [],
            "latest_updated_at": latest.isoformat(),
            "age_seconds": age_seconds,
        }
    include_dividends = bool(first_of_day)
    reason = "first_visit_of_day" if first_of_day else "hourly_price_ttl_expired"
    try:
        with st.spinner(
            "กำลังอัปเดตข้อมูล Yahoo ทั่วพอร์ตอัตโนมัติ..."
            if include_dividends
            else "กำลังอัปเดตราค้า Yahoo รายชั่วโมง..."
        ):
            stats = refresh_yahoo_portfolio_batch(
                tickers, include_dividends=include_dividends
            )
    except Exception as exc:
        stats = {
            "pipeline": "market_daily_batch",
            "rows": 0,
            "dividend_rows": 0,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "api": {},
        }
    stats = dict(stats or {})
    stats.setdefault("pipeline", "market_daily_batch")
    stats["skipped"] = False
    stats["include_dividends"] = include_dividends
    stats["reason"] = reason
    has_errors = bool(stats.get("errors"))
    if not has_errors or int(stats.get("rows") or 0) > 0:
        try:
            stamp_portfolio_yahoo_refresh_timestamp(
                db_path=db_path, now_utc=now_utc
            )
        except Exception:
            pass
        stats["refreshed"] = True
        stats["latest_updated_at"] = now_utc.isoformat()
    else:
        stats["refreshed"] = False
        stats.setdefault("fallback", True)
    if include_dividends:
        try:
            _clear_market_dependent_caches()
        except Exception:
            pass
    try:
        target_state[YAHOO_PORTFOLIO_AUTO_CHECK_KEY] = stamp_key
    except Exception:
        pass
    try:
        st.cache_data.clear()
    except Exception:
        pass
    return stats


def consume_ticker_query_param(ticker_options: list[str] | None = None) -> str | None:
    """Activate a stored ticker from ?ticker=<SYMBOL>, then clear query params."""
    try:
        qp_ticker = st.query_params.get("ticker")
    except Exception:
        qp_ticker = None
    if isinstance(qp_ticker, (list, tuple)):
        qp_ticker = qp_ticker[0] if qp_ticker else None
    ticker = str(qp_ticker or "").strip().upper()
    if not ticker:
        return None
    if ticker_options is None:
        try:
            ticker_options = [str(item.get("ticker") or "").upper()
                              for item in load_companies()]
        except Exception:
            ticker_options = []
    valid_options = {str(item).strip().upper() for item in ticker_options if item}
    try:
        st.query_params.clear()
    except Exception:
        pass
    if ticker not in valid_options:
        return None
    try:
        st.session_state["ticker_select"] = ticker
        st.session_state["ui_ticker"] = ticker
        st.session_state["pending_ticker"] = ticker
    except Exception:
        pass
    return ticker


RANKING_SCORECARD_COLUMNS = [
    ("rank", "Rank"), ("ticker", "Ticker"), ("business", "ประเภทธุรกิจ"),
    ("composite", "Composite Score"), ("coverage", "Coverage"),
    ("cat_profitability", "Profitability (30%)"),
    ("cat_business", "Business (25%)"),
    ("cat_balance_sheet", "Balance Sheet (25%)"),
    ("cat_latest_quarter", "Latest Quarter (20%)"),
    ("valuation_factor", "Valuation / MOS (25%)"),
    ("price", "Close Price"),
    ("metric:roic", "ROIC (%)"), ("metric:roe", "ROE (%)"),
    ("metric:fcf_margin", "FCF Margin (%)"),
    ("metric:operating_margin", "Operating Margin (%)"),
    ("metric:revenue_cagr_3y", "Revenue CAGR 3Y (%)"),
    ("metric:eps_cagr_3y", "EPS CAGR 3Y (%)"),
    ("metric:ccc_days", "CCC (days)"),
    ("metric:sbc_pct_revenue", "SBC % Revenue"),
    ("metric:fcf_continuity", "FCF Positive Years"),
    ("metric:de_ratio", "D/E Ratio"),
    ("metric:net_debt_ebitda", "Net Debt / EBITDA"),
    ("metric:interest_coverage", "Interest Coverage"),
    ("latest_q", "Latest Q"),
    ("metric:ni_yoy", "NI YoY (%)"), ("metric:ni_qoq", "NI QoQ (%)"),
    ("metric:eps_yoy", "EPS YoY (%)"), ("metric:eps_qoq", "EPS QoQ (%)"),
    ("metric:revenue_yoy", "Revenue YoY (%)"),
    ("metric:revenue_qoq", "Revenue QoQ (%)"),
    ("metric:margin_of_safety", "Margin of Safety (%)"),
    ("metric:dcf_mos", "DCF MoS (%)"),
    ("metric:forward_pe", "Forward P/E"),
    ("metric:trailing_pe", "Trailing P/E"),
    ("metric:peg_forward", "PEG (Forward)"),
    ("metric:peg_trailing", "PEG (Trailing)"),
    ("metric:ev_ebitda", "EV/EBITDA"),
    ("metric:fcf_yield", "FCF Yield (%)"),
    ("metric:dividend_yield", "Div Yield (%)"),
    ("metric:quality_score", "Quality (%)"),
    ("metric:valuation_score", "Valuation (%)"),
]


def _ranking_status_chip_html(color: str, label: str) -> str:
    color = color if color in ("green", "amber", "red", "gray") else "gray"
    return f'<span class="rank-chip {color}">{html.escape(str(label))}</span>'


def _ranking_score_cell_html(score, *, strong: bool = False) -> str:
    if score is None:
        return '<td class="rank-num">' + _ranking_status_chip_html("gray", "N/A") + "</td>"
    cls = "rank-highlight" if strong else ""
    return (
        f'<td class="rank-num {cls}">'
        f'<span class="rank-score">{float(score):,.1f}</span>'
        f'{_ranking_status_chip_html(score_color(score), score_status(score))}'
        "</td>"
    )


def _ranking_metric_cell_html(cell: dict | None) -> str:
    cell = cell or {}
    display = str(cell.get("display") or "N/A")
    color = str(cell.get("color") or "gray")
    status = str(cell.get("status") or SCORE_LABELS.get(color, "N/A"))
    return (
        '<td class="rank-metric">'
        f'<span class="rank-val">{html.escape(display)}</span>'
        f'{_ranking_status_chip_html(color, status)}'
        "</td>"
    )


def ranking_summary_html(rows: list[dict], criterion: str) -> str:
    """Summary banner above the Stock Ranking table: sort, weights, coverage counts."""
    total = len(rows)
    complete = sum(1 for row in rows if row.get("coverage_complete"))
    incomplete = total - complete
    label = RANKING_SORT_OPTIONS.get(criterion, criterion)
    coverage_cut = int(round(COVERAGE_COMPLETE_MIN * 100))
    return (
        '<div class="ranking-summary">'
        f'<div class="ranking-summary-title">เรียงตาม: {html.escape(str(label))}</div>'
        "<div><b>สูตรน้ำหนัก:</b> Composite Score = พื้นฐาน 75% "
        "(Profitability 30% · Business 25% · Balance Sheet 25% · Latest Quarter 20%) "
        "+ Valuation/MOS 25%; ขาดข้อมูล → renormalize เฉพาะส่วนที่มีจริง</div>"
        f"<div><b>ความครบของข้อมูล:</b> ครบ (coverage ≥ {coverage_cut}%) "
        f"{complete}/{total} ตัว · ข้อมูลขาดเกินครึ่ง (อยู่ท้ายตาราง) {incomplete} ตัว</div>"
        "<div><b>เกณฑ์สีคะแนน:</b> ≥70 ดี (เขียว) · 45–69 ปานกลาง (เหลือง) · "
        "&lt;45 อ่อน (แดง) · ข้อมูลไม่พอ = N/A (เทา)</div>"
        "</div>"
    )


def build_stock_ranking_html(rows: list[dict], criterion: str = "composite") -> str:
    """Build the Stock Ranking HTML scorecard table (or legacy rows fallback)."""
    style = """
    <style>
    .ranking-summary {
        margin: 6px 0 12px 0;
        padding: 10px 14px;
        border: 1px solid var(--fin-border);
        border-left: 4px solid var(--fin-accent);
        border-radius: 10px;
        background: var(--fin-panel);
        font-size: 0.84rem;
        line-height: 1.55;
        color: var(--fin-text-soft);
    }
    .ranking-summary-title {
        font-weight: 700;
        color: var(--fin-text);
        margin-bottom: 4px;
    }
    .stock-ranking-wrap {
        max-height: 640px;
        overflow: auto;
        border: 1px solid var(--fin-border-slate);
        border-radius: 10px;
        background: var(--fin-ranking-bg);
    }
    table.stock-ranking-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        font-size: 0.82rem;
        color: var(--fin-ranking-text);
        background: transparent;
    }
    table.stock-ranking-table thead th {
        position: sticky;
        top: 0;
        z-index: 2;
        background: var(--fin-ranking-head-bg);
        color: var(--fin-ranking-head-text);
        font-weight: 700;
        text-align: left;
        padding: 9px 10px;
        border-bottom: 1px solid var(--fin-border-slate-head);
        white-space: nowrap;
    }
    table.stock-ranking-table tbody td {
        padding: 7px 10px;
        border-bottom: 1px solid var(--fin-border-slate-row);
        white-space: nowrap;
        background: transparent;
        vertical-align: middle;
    }
    table.stock-ranking-table tbody tr:hover td {
        background: var(--fin-accent-tint);
    }
    table.stock-ranking-table tbody tr.rank-row-low-coverage td {
        background: rgba(239, 68, 68, 0.06);
    }
    td.rank-num { font-variant-numeric: tabular-nums; }
    td.rank-highlight .rank-score { font-weight: 800; }
    .rank-score { font-weight: 700; margin-right: 6px; }
    .rank-val { margin-right: 6px; }
    .rank-chip {
        display: inline-flex;
        align-items: center;
        font-size: 10px;
        font-weight: 700;
        padding: 1px 6px;
        border-radius: 999px;
        border: 1px solid var(--fin-border);
        background: var(--fin-neutral-bg);
        color: var(--fin-neutral-chip-text);
        white-space: nowrap;
    }
    .rank-chip.green { background: var(--fin-pos-bg); border-color: var(--fin-pos-border); color: var(--fin-pos-text); }
    .rank-chip.amber { background: var(--fin-warn-bg); border-color: var(--fin-warn-border); color: var(--fin-warn-text); }
    .rank-chip.red { background: var(--fin-neg-bg); border-color: var(--fin-neg-border); color: var(--fin-neg-text); }
    .rank-chip.gray { background: var(--fin-neutral-bg); border-color: var(--fin-neutral-border); color: var(--fin-neutral-chip-text); }
    .ranking-business { max-width: 300px; white-space: normal !important; line-height: 1.3; }
    a.ranking-ticker-link {
        color: var(--fin-accent-link);
        font-weight: 700;
        text-decoration: none;
        border-bottom: 1px dotted var(--fin-accent-link-line);
    }
    a.ranking-ticker-link:hover {
        color: var(--fin-accent-soft);
        text-decoration: underline;
        border-bottom-color: var(--fin-accent-soft);
    }
    </style>
    """
    if not rows:
        return style + '<div class="ranking-summary">ไม่มีข้อมูลหุ้นสำหรับจัดอันดับ</div>'

    # Legacy rows (rank/ticker/value/capital_model/na_reason) compatibility path.
    if "composite_score" not in rows[0] and "category_scores" not in rows[0]:
        col_label = RANKING_LABELS.get(criterion, criterion)
        header = "".join(f"<th>{html.escape(c)}</th>" for c in
                         ["Rank", "Ticker", col_label, "Price", "N/A reason"])
        body = []
        for row in rows:
            ticker = str(row.get("ticker") or "").strip().upper()
            value = row.get("value")
            if value is None:
                text = "N/A"
            elif criterion in ("roiic", "roic", "roe", "margin_of_safety"):
                text = f"{float(value) * 100:,.2f}%" if abs(float(value)) <= 3 else f"{float(value):,.2f}%"
            else:
                text = f"{float(value):,.2f}"
            cells = (
                f"<td>{html.escape(str(row.get('rank','')))}</td>"
                f'<td><a class="ranking-ticker-link" href="?ticker={html.escape(ticker)}" '
                f'target="_self" title="เปิด Stock Overview: {html.escape(ticker)}">'
                f"{html.escape(ticker)}</a></td>"
                f"<td>{html.escape(text)}</td>"
                f"<td>{html.escape(format_metric(row.get('price'), 'price'))}</td>"
                f"<td>{html.escape(str(row.get('na_reason') or ''))}</td>"
            )
            body.append("<tr>" + cells + "</tr>")
        return (style + '<div class="stock-ranking-wrap">'
                '<table class="stock-ranking-table"><thead><tr>' + header
                + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>")

    header_cells = "".join(
        f"<th>{html.escape(label)}</th>" for _, label in RANKING_SCORECARD_COLUMNS
    )
    body_rows: list[str] = []
    for row in rows:
        ticker = str(row.get("ticker") or "").upper()
        safe_ticker = html.escape(ticker)
        scores = row.get("category_scores") or {}
        metrics = row.get("metrics") or {}
        coverage_pct = row.get("coverage_pct")
        complete = bool(row.get("coverage_complete"))
        cov_color = "green" if complete else "red"
        cov_label = "ครบ" if complete else "ไม่ครบ"
        cells: list[str] = []
        for key, _label in RANKING_SCORECARD_COLUMNS:
            if key == "rank":
                cells.append(f'<td class="rank-num"><b>{int(row.get("rank") or 0)}</b></td>')
            elif key == "ticker":
                cells.append(
                    '<td><a class="ranking-ticker-link" '
                    f'href="?ticker={safe_ticker}" target="_self" '
                    f'title="เปิด Stock Overview: {safe_ticker}">{safe_ticker}</a></td>'
                )
            elif key == "business":
                cells.append(f'<td class="ranking-business">{html.escape(str(row.get("business_type") or "N/A"))}</td>')
            elif key == "composite":
                cells.append(_ranking_score_cell_html(row.get("composite_score"), strong=True))
            elif key == "coverage":
                cov_text = f"{float(coverage_pct):,.0f}%" if coverage_pct is not None else "N/A"
                cells.append(
                    '<td class="rank-num">'
                    f'<span class="rank-score">{html.escape(cov_text)}</span>'
                    f'{_ranking_status_chip_html(cov_color, cov_label)}</td>'
                )
            elif key.startswith("cat_"):
                cells.append(_ranking_score_cell_html(scores.get(key[4:])))
            elif key == "valuation_factor":
                cells.append(_ranking_score_cell_html(row.get("valuation_factor_score")))
            elif key == "price":
                cells.append(
                    '<td class="rank-metric">'
                    f'<span class="rank-val">{html.escape(format_metric(row.get("price"), "price"))}</span>'
                    f'{_ranking_status_chip_html("gray", "ข้อมูลอ้างอิง")}</td>'
                )
            elif key == "latest_q":
                period = str(row.get("latest_quarter_period") or "N/A")
                cells.append(
                    '<td class="rank-metric">'
                    f'<span class="rank-val">{html.escape(period)}</span>'
                    f'{_ranking_status_chip_html("gray", "ข้อมูลอ้างอิง")}</td>'
                )
            elif key.startswith("metric:"):
                cells.append(_ranking_metric_cell_html(metrics.get(key.split(":", 1)[1])))
            else:
                cells.append("<td></td>")
        row_class = "" if complete else ' class="rank-row-low-coverage"'
        body_rows.append(f"<tr{row_class}>" + "".join(cells) + "</tr>")
    return (
        style
        + '<div class="stock-ranking-wrap">'
        + '<table class="stock-ranking-table"><thead><tr>'
        + header_cells
        + "</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table></div>"
    )


def render_refresh_sec_button() -> None:
    """Two-phase bulk Refresh SEC: SEC/Yahoo updates first, then batched Local AI."""
    if is_read_only():
        return
    refresh_clicked = st.button(
        "Refresh SEC", key="refresh_sec_all_tickers",
        help="Stage 1 Yahoo Batch → Stage 2 SEC ตรวจ accession → "
             "Stage 3 Local AI สรุป 10-K/20-F เป็นชุด ๆ "
             "(ถ้า Local AI offline จะข้าม Stage 3 โดยไม่กระทบข้อมูล Stage 1–2)",
    )
    last_timing_summary = st.session_state.get("refresh_sec_timing_summary")
    if last_timing_summary:
        st.caption(str(last_timing_summary))
    render_refresh_sec_history_expander()
    if not refresh_clicked:
        return
    with st.status(
        "Phase 1 · Stage 1–2 · กำลังอัปเดต Yahoo Batch + SEC ของทุก ticker ใน companies...",
        expanded=True,
    ) as status:
        def _phase1_progress(
            index: int, total: int, ticker: str, status_message: str | None = None
        ) -> None:
            if status_message:
                st.write(
                    f"[Phase 1 · Stage 1–2 · Yahoo Batch + SEC] [{index}/{total}] {status_message}"
                )
            else:
                st.write(
                    f"[Phase 1 · Stage 2 · SEC] [{index}/{total}] {ticker}: "
                    "กำลังตรวจสอบ SEC accession ล่าสุด"
                )

        def _phase2_progress(label: str) -> None:
            st.write(f"[Phase 2 · Stage 3 · Local AI] {label}")

        smart_result = smart_refresh_all_new_filings(
            progress_callback=_phase1_progress,
            phase2_progress_callback=_phase2_progress,
        )
        phase1_result = smart_result.get("phase1") or {}
        phase2_result = smart_result.get("phase2") or {}
        updated_tickers = list(smart_result.get("updated") or [])
        queue_tickers = list(smart_result.get("queue") or [])
        phase2_status = str(phase2_result.get("status") or "skipped")
        status.update(
            label=(
                f"Phase 1 เสร็จแล้ว — SEC & Yahoo {len(updated_tickers)} ticker · "
                f"Phase 2 (Local AI) {phase2_status} · "
                f"queue {len(queue_tickers)} ticker"
            ),
            state="complete",
            expanded=False,
        )
    if smart_result.get("errors"):
        st.warning(
            "Refresh SEC errors: "
            + "; ".join(str(item) for item in smart_result["errors"][:5])
        )
    if phase2_status == "offline":
        offline_notice = str(
            phase2_result.get("message")
            or getattr(product_summary, "OFFLINE_MESSAGE", "")
        )
        st.info(offline_notice)
        st.session_state["ui_notice"] = offline_notice
    timing_summary = format_refresh_sec_timing_summary(smart_result)
    st.caption(timing_summary)
    st.session_state["refresh_sec_timing_summary"] = timing_summary
    st.session_state["ui_message"] = (
        f"Refresh SEC: Stage 1–2 อัปเดต {len(updated_tickers)}/{smart_result.get('tickers', 0)} ticker · "
        f"Stage 3 {phase2_status} · queue {len(queue_tickers)} ticker"
        + (f" ({', '.join(queue_tickers)})" if queue_tickers else "")
        + f" · processed {len(phase2_result.get('processed') or [])}"
        + f" · {timing_summary}"
    )
    st.rerun()


def render_market_overview_company_status() -> None:
    """Market Overview company status matrix driven by Core TTM only."""
    st.subheader("สถานะหลักของหุ้น (Core TTM)")
    st.caption(
        "สถานะหลักประเมินจาก Core TTM: Revenue / Net Income / Diluted EPS — "
        "บรรทัดรอง (Operating Income / FCF / ratios) ไม่ทำให้บริษัทติด DEGRADED"
    )
    rows: list[dict] = []
    for company in load_companies():
        ticker = str(company.get("ticker") or "").strip().upper()
        if not ticker:
            continue
        status_map = load_metric_status_map(ticker)
        core = classify_core_ttm_status(status_map)
        core_text = " · ".join(
            f"{FALLBACK_METRIC_LABELS.get(name, name)}: {info.get('status')}"
            for name, info in (core.get("core_metrics") or {}).items()
        )
        secondary_count = int(core.get("secondary_count") or 0)
        rows.append({
            "Ticker": ticker,
            "สถานะหลัก": core.get("status") or "NA",
            "Core TTM": core_text,
            "หมายเหตุบรรทัดรอง": f"{secondary_count} รายการ" if secondary_count else "-",
        })
    if not rows:
        st.info("ยังไม่มีข้อมูลหุ้นในระบบ")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def render_market_overview() -> None:
    st.title("Market Overview")
    st.caption("ภาพรวมตลาดล่าสุด · Yahoo Finance ticker strip (cache 1 ชั่วโมง)")
    auto_refresh_macro_indicators_once()
    auto_refresh_yahoo_portfolio_once()
    render_market_ticker_strip()
    latest = load_latest_macro()
    render_sentiment_gauges(latest)
    render_market_heatmap()


RANKING_SORT_FIELDS = {
    "Quality (%)": ("quality_score_pct", True),
    "Valuation (%)": ("valuation_score_pct", True),
    "DCF MoS (%)": ("dcf_margin_of_safety_pct", True),
    "สถานะเข้าซื้อ": ("buy_zone_status", False),
}
BUY_ZONE_ORDER = {"IN_BUY_ZONE": 0, "WATCHING": 1, "NOT_SET": 2}


def ranking_full_rows(criterion: str, model_filter: str,
                      type_filter: str = "ทั้งหมด") -> list[dict]:
    companies = {row["ticker"]: row for row in load_companies()}
    assumptions = load_all_ticker_assumptions()
    internal_rows = []
    for ticker, meta in companies.items():
        if model_filter != "ทั้งหมด" and meta.get("capital_model") != model_filter:
            continue
        if type_filter != "ทั้งหมด" and meta.get("security_type") != type_filter:
            continue
        valuation = cached_saved_valuation(ticker) or {}
        saved = assumptions.get(ticker) or {}
        target = saved.get("target_buy_price")
        min_mos = saved.get("min_mos_pct")
        buy_zone = evaluate_buy_zone(
            valuation.get("price"),
            valuation.get("dcf_margin_of_safety_pct"),
            target,
            min_mos,
        )
        internal_rows.append({
            "Ticker": ticker,
            "Capital Model": format_capital_model(meta.get("capital_model")),
            "Close Price": display_number(valuation.get("price")),
            "Target Buy": display_number(target),
            "ห่างจากเป้า (%)": (
                f"{buy_zone['distance_to_target_pct']:+,.2f}%"
                if buy_zone["distance_to_target_pct"] is not None else "-"
            ),
            "Quality (%)": display_number(valuation.get("quality_score_pct")),
            "Quality Grade": valuation.get("quality_verdict") or "-",
            "Valuation (%)": display_number(valuation.get("valuation_score_pct")),
            "Valuation Grade": valuation.get("valuation_verdict") or "-",
            "ROIC (%)": display_number(valuation.get("roic_pct")),
            "EV/EBITDA": display_number(valuation.get("ev_to_ebitda")),
            "FCF Yield (%)": display_number(valuation.get("fcf_yield_pct")),
            "Div Yield (%)": display_number(valuation.get("dividend_yield_pct")),
            "DCF MoS (%)": display_number(valuation.get("dcf_margin_of_safety_pct")),
            "DCF Verdict": valuation.get("dcf_verdict") or "-",
            "Graham Verdict": valuation.get("graham_verdict") or "-",
            "สถานะเข้าซื้อ": buy_zone["buy_zone_label"],
            "_sort": valuation,
            "_status": buy_zone["buy_zone_status"],
        })

    field, descending = RANKING_SORT_FIELDS.get(
        criterion, ("quality_score_pct", True)
    )
    if field == "buy_zone_status":
        internal_rows.sort(
            key=lambda row: BUY_ZONE_ORDER.get(row["_status"], 9)
        )
    else:
        present = [row for row in internal_rows
                   if row["_sort"].get(field) is not None]
        missing = [row for row in internal_rows
                   if row["_sort"].get(field) is None]
        present.sort(
            key=lambda row: row["_sort"].get(field), reverse=descending
        )
        internal_rows = present + missing
    return [{key: value for key, value in row.items()
             if not key.startswith("_")} for row in internal_rows]


def render_stock_ranking() -> None:
    st.title("Stock Ranking")
    st.caption("เปรียบเทียบหุ้นทั้งหมด · คลิกชื่อ Ticker เพื่อเปิด Stock Overview")
    st.caption(
        "คะแนน 4 ด้าน (0–100) + Composite Score = พื้นฐาน 75% + Valuation/MOS 25% · "
        "ข้อมูลขาดเกินครึ่งถูกจัดไว้ท้ายตารางเสมอ"
    )

    criterion = st.selectbox(
        "เรียงลำดับตาม",
        options=list(RANKING_SORT_OPTIONS),
        format_func=lambda key: RANKING_SORT_OPTIONS[key],
        index=0,
        key="ranking_page_criterion",
    )
    rows = cached_ranking_scorecard()
    if not rows:
        st.info("ยังไม่มีหุ้นในระบบ — เพิ่ม ticker ได้ที่หน้า Stock Analysis")
        return
    ordered = sort_ranking_rows(rows, criterion)
    st.markdown(ranking_summary_html(ordered, criterion), unsafe_allow_html=True)
    st.markdown(build_stock_ranking_html(ordered, criterion), unsafe_allow_html=True)
    st.caption(
        f"แสดงทั้งหมด {len(ordered)} ticker · เรียงตาม "
        f"{RANKING_SORT_OPTIONS.get(criterion, criterion)} — "
        "คลิกชื่อ Ticker เพื่อเปิด Stock Overview"
    )


# ---------------------------------------------------------------------------
# Page 2 — Stock Analysis
# ---------------------------------------------------------------------------


UNIT_NOTE = "หน่วย: USD Millions (ยกเว้น Diluted EPS แสดงเป็น USD ต่อหุ้น/ADR)"


ANNUAL_OPTIONS = ("3 ปี", "5 ปี", "10 ปี", "ทั้งหมด")
QUARTER_OPTIONS = ("4 ไตรมาส", "8 ไตรมาส", "12 ไตรมาส", "ทั้งหมด")
ANNUAL_YEARS = {"3 ปี": 3, "5 ปี": 5, "10 ปี": 10, "ทั้งหมด": None}
QUARTER_COUNTS = {"4 ไตรมาส": 4, "8 ไตรมาส": 8, "12 ไตรมาส": 12, "ทั้งหมด": None}


def _audited_label(ticker: str) -> tuple[str, str]:
    audited = latest_audited_period(ticker)
    if not audited:
        return "N/A", "N/A"
    return str(audited["period_end"]), str(audited["form"])


def _sixk_note(ticker: str) -> str:
    period, form = _audited_label(ticker)
    return (
        f"หมายเหตุ: งบการเงินที่ผ่านการตรวจสอบบัญชีล่าสุดคือรอบปี {period} ({form}) "
        "ส่วนงบรายไตรมาสหลังจากนั้น (6-K*) เป็นงบระหว่างกาลจากตาราง HTML ใน SEC "
        "ซึ่งยังไม่ผ่านการสอบบัญชี"
    )


def _no_quarter_note(ticker: str, statement_label: str) -> str:
    period, form = _audited_label(ticker)
    return (
        f"หมายเหตุ: งบการเงินที่ผ่านการตรวจสอบบัญชีล่าสุดคือรอบปี {period} ({form}) — "
        f"เอกสาร 6-K ของบริษัทนี้ไม่เปิดเผย{statement_label}รายไตรมาส"
    )


def _sync_range(source_key: str, prefix: str, state_key: str) -> None:
    value = st.session_state[source_key]
    st.session_state[state_key] = value
    for key in list(st.session_state.keys()):
        if key.startswith(prefix + "_") and key != source_key:
            st.session_state[key] = value


def _period_section_header_html(label: str) -> str:
    """Prominent primary section header (1.4rem bold on accent card)."""
    margin_top = "1rem" if "Quarterly" in label else "0.35rem"
    return (
        f'<div style="margin-top:{margin_top};margin-bottom:0.55rem;">'
        '<div style="display:flex;align-items:center;justify-content:space-between;' 
        'gap:0.75rem;padding:0.55rem 0.9rem;'
        'border-left:5px solid var(--fin-accent);border-radius:0 10px 10px 0;'
        'background:linear-gradient(90deg, var(--fin-period-from) 0%, '
        'var(--fin-period-to) 100%);box-shadow:0 2px 10px var(--fin-shadow-card);">'
        '<span style="font-size:1.4rem;font-weight:800;line-height:1.25;'
        'color:var(--fin-period-text);letter-spacing:-0.01em;white-space:nowrap;">'
        f'{html.escape(label)}</span>'
        '</div></div>'
    )


def _range_control(label: str, options, default: str, key: str,
                   prefix: str, state_key: str) -> str:
    is_quarterly = "Quarterly" in label
    if is_quarterly:
        st.markdown("---")
    columns = st.columns([3, 1], vertical_alignment="center")
    columns[0].markdown(
        _period_section_header_html(label), unsafe_allow_html=True
    )
    st.session_state.setdefault(state_key, default)
    st.session_state.setdefault(key, st.session_state[state_key])
    return columns[1].selectbox(
        label,
        options=list(options),
        key=key,
        label_visibility="collapsed",
        on_change=_sync_range,
        args=(key, prefix, state_key),
    )


def build_statement_chart_figure(
    frame: pd.DataFrame,
    chart_type: str,
    colors: dict[str, str] | None = None,
    height: int = 280,
) -> go.Figure:
    """Build statement chart with exact series order, colors, and visible legend."""
    palette = colors or STATEMENT_CHART_COLORS
    color_cycle = ["#38BDF8", "#22C55E", "#F59E0B", "#A855F7", "#EF4444"]
    figure = go.Figure()
    series_columns = list(frame.columns)
    for position, column in enumerate(series_columns):
        color = palette.get(column, color_cycle[position % len(color_cycle)])
        values = frame[column].tolist()
        pairs = []
        for index_value, raw_value in zip(frame.index, values):
            if raw_value is None:
                continue
            try:
                if pd.isna(raw_value):
                    continue
            except (TypeError, ValueError):
                pass
            pairs.append((str(index_value), raw_value))
        x_values = [item[0] for item in pairs]
        y_values = [item[1] for item in pairs]
        if chart_type == "กราฟแท่ง":
            figure.add_trace(go.Bar(
                x=x_values,
                y=y_values,
                name=column,
                legendgroup=column,
                marker_color=color,
            ))
        else:
            figure.add_trace(go.Scatter(
                x=x_values,
                y=y_values,
                name=column,
                legendgroup=column,
                mode="lines+markers",
                line={"color": color, "width": 2.5},
                marker={"color": color, "size": 5},
            ))
    figure.update_layout(
        showlegend=True,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "left",
            "x": 0,
            "traceorder": "normal",
            "bgcolor": "rgba(0,0,0,0)",
        },
        barmode="group",
        height=height,
        margin={"l": 8, "r": 8, "t": 36, "b": 8},
        xaxis={
            "type": "category",
            "categoryorder": "array",
            "categoryarray": [str(value) for value in frame.index],
            "automargin": True,
        },
        yaxis={"automargin": True},
        hovermode="x unified",
    )
    return figure


def _style_fin_fig(fig, hover_unified: bool = True):
    """R5.8: theme-token Plotly layout (plot-bg / grid / axis / hover) — ใช้กับ
    ทุกกราฟที่ไม่ใช่ financials (ราคา/segment/revenue/bank/macro)."""
    _t = _pt()
    fig.update_layout(
        template=PLOT_TEMPLATES.get(_theme_name(), "plotly_dark"),
        paper_bgcolor=_t["plot-bg"],
        plot_bgcolor=_t["plot-bg"],
        font={"family": '"IBM Plex Sans Thai", "Inter", sans-serif',
              "color": _t["text"]},
        hoverlabel={"bgcolor": _t["panel"], "bordercolor": _t["border-strong"],
                    "font": {"color": _t["text"]}},
    )
    if hover_unified:
        fig.update_layout(hovermode="x unified")
    fig.update_xaxes(gridcolor=_t["plot-grid"], linecolor=_t["plot-axis"],
                     zerolinecolor=_t["plot-grid"])
    fig.update_yaxes(gridcolor=_t["plot-grid"], linecolor=_t["plot-axis"],
                     zerolinecolor=_t["plot-grid"])
    return fig


def _draw_chart(frame: pd.DataFrame, chart_type: str,
                colors: dict[str, str] | None = None,
                height: int = 260) -> None:
    if frame.empty or frame.dropna(how="all").empty:
        st.info("ยังไม่พอข้อมูลสำหรับกราฟ")
        return
    figure = build_statement_chart_figure(
        frame, chart_type, colors=colors, height=height
    )
    _t = _pt()
    figure.update_layout(
        template=PLOT_TEMPLATES.get(_theme_name(), "plotly_dark"),
        paper_bgcolor=_t["bg"],
        plot_bgcolor=_t["bg"],
        font={"family": '"IBM Plex Sans Thai", "Inter", sans-serif',
              "color": _t["text"]},
        hoverlabel={"bgcolor": _t["panel"], "bordercolor": _t["border-strong"],
                    "font": {"color": _t["text"]}},
    )
    st.plotly_chart(
        figure, use_container_width=True, theme=None,
        config={"displayModeBar": False}
    )


def render_statement_section(data: dict, empty_message: str,
                             show_warnings: bool = True) -> None:
    if show_warnings:
        for warning in data["warnings"]:
            st.warning(warning)
    if not data["has_data"]:
        st.info(empty_message)
        return

    st.caption(UNIT_NOTE)
    df = _coalesce_duplicate_columns(data["table"].reset_index())
    df = df.loc[:, ~df.columns.duplicated(keep="last")]
    st.dataframe(df, hide_index=True)


def render_dual_charts(ticker: str, statement_type: str, view: str,
                       years: int | None, quarters: int | None,
                       chart_type: str) -> None:
    series = load_dual_series(ticker, statement_type, view, years, quarters)
    # Every statement starts with the USD Millions main chart directly under
    # the main table. IS also renders the % Margin chart with matching colors.
    st.markdown("**USD Millions**")
    _draw_chart(
        series["left"], chart_type,
        colors=STATEMENT_CHART_COLORS, height=280,
    )

    if statement_type == "IS":
        st.markdown("**% Margin**")
        _draw_chart(
            series["margin"], chart_type,
            colors=STATEMENT_CHART_COLORS, height=280,
        )


def _metric_value(value) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def render_share_trend(ticker: str) -> None:
    frame = load_share_trend(ticker)
    if frame.empty or "Diluted Shares (Split-Adjusted)" not in frame.columns:
        return
    _t = _pt()
    st.markdown("**Diluted Shares Trend (Split-Adjusted) vs Share Buybacks**")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=frame.index, y=frame["Share Buybacks (USD Millions)"],
            name="Share Buybacks (USD M)", marker_color=_t["share-bar"],
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=frame.index, y=frame["Diluted Shares (Split-Adjusted)"],
            name="Diluted Shares (M, split-adjusted)", mode="lines+markers",
            line={"color": _t["share-line"], "width": 3},
        ),
        secondary_y=False,
    )
    fig.update_layout(
        height=300,
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        template=PLOT_TEMPLATES.get(_theme_name(), "plotly_dark"),
        font={"family": '"IBM Plex Sans Thai", "Inter", sans-serif',
              "color": _t["text"]},
        hoverlabel={"bgcolor": _t["hover-deep"], "bordercolor": _t["hover-deep-border"],
                    "font": {"color": _t["text"]}},
        legend={"orientation": "h", "y": 1.1},
    )
    fig.update_yaxes(title_text="Diluted Shares (M)", secondary_y=False)
    fig.update_yaxes(title_text="Buybacks (USD M)", secondary_y=True)
    st.plotly_chart(fig, use_container_width=True, theme=None,
                    config={"displayModeBar": False})


def render_payout_section(ticker: str, years: int | None, chart_type: str) -> None:
    st.markdown("#### Dividends + Buybacks vs FCF")
    st.markdown("**[SEC EDGAR • งบการเงินจริง]**")
    series = load_dual_series(ticker, "CF", "annual", years, None)
    st.markdown(f"**{series['currency']} Millions**")
    _draw_chart(series["shareholder"], "กราฟแท่ง")

    rows = []
    for period, row in series["payout"].iterrows():
        dividends_value = _metric_value(row.get("Dividends Paid"))
        if dividends_value is None:
            # Cash Flow statement exists, but Dividends Paid is not disclosed.
            # Do not silently treat missing dividends as 0 in total payout.
            ratios = {
                "net_income_payout_pct": None,
                "fcf_payout_pct": None,
                "total_shareholder_payout_fcf_pct": None,
            }
        else:
            ratios = payout_ratios(
                dividends_value,
                _metric_value(row.get("Buybacks")),
                _metric_value(row.get("Net Income")),
                _metric_value(row.get("Free Cash Flow (FCF)")),
                series.get("capital_model") or "standard",
            )
        rows.append(
            {
                "Period": str(period),
                "Net Income Payout (%)": ratios["net_income_payout_pct"],
                "FCF Payout (%)": ratios["fcf_payout_pct"],
                "Total Shareholder Payout / FCF (%)":
                    ratios["total_shareholder_payout_fcf_pct"],
            }
        )
    if rows:
        frame = pd.DataFrame(rows)
        for column in ("Net Income Payout (%)", "FCF Payout (%)",
                       "Total Shareholder Payout / FCF (%)"):
            frame[column] = [
                f"{value:,.2f}%" if value is not None and not pd.isna(value) else "-"
                for value in frame[column]
            ]
        st.dataframe(frame, hide_index=True)
    else:
        st.info("ยังไม่มีข้อมูลเงินปันผล/ซื้อหุ้นคืนรายปีจาก SEC")

    st.markdown("#### Dividend History — Yahoo Finance (Display-only, 10Y)")
    st.caption(
        "Yahoo · Display-only · แยกจาก SEC payout / DDM / valuation · "
        "Ex-Date คือวันขึ้นเครื่องหมาย XD และ Pay Date แสดง N/A เมื่อไม่มีแหล่งข้อมูล "
        "(ไม่มีการสร้างวันจ่ายขึ้นเอง)"
    )
    history_rows = load_dividend_history(ticker)
    if not history_rows:
        st.info(
            "ยังไม่มีข้อมูลประวัติปันผล Yahoo Finance ในฐานข้อมูล "
            "(กด Refresh SEC หรือ เพิ่ม / โหลด เพื่อดึงข้อมูลตลาด)"
        )
    else:
        annual_frame = build_dividend_annual_summary(history_rows)
        st.markdown("**สรุปปันผลรายปี (Annual Summary)**")
        st.dataframe(annual_frame, hide_index=True)
        currencies = sorted({
            str(row.get("currency")) for row in history_rows
            if row.get("currency")
        })
        if currencies:
            st.caption("สกุลเงิน: " + ", ".join(currencies))
        with st.expander("รายการปันผลรายครั้ง (Per-Payout) — Yahoo Finance"):
            st.dataframe(
                build_dividend_payout_frame(history_rows),
                hide_index=True,
            )




@cache_data_with_db_fingerprint(show_spinner=False)
def load_net_income_bridge(ticker: str, view: str = "annual",
                           years: int | None = None,
                           quarters: int | None = None) -> dict:
    """GAAP Net Income Bridge — 5 supporting reconciliation sub-items (USD M)."""
    ticker = str(ticker or "").upper()
    item_keys = [key for key, _label in GAAP_NET_INCOME_BRIDGE_ITEMS]
    query_keys = [*item_keys, "net_income"]
    placeholders = ",".join("?" for _ in query_keys)
    cutoff = (
        (date.today() - timedelta(days=int(years * 365.25))).isoformat()
        if (view == "annual" and years) else None
    )
    conn = get_connection()
    try:
        try:
            rows = conn.execute(
                "SELECT c.period_end_date, c.line_item, c.value_usd, c.duration_days,"
                " c.fiscal_year, c.fiscal_period, f.form_type, c.filing_id,"
                " c.filed_date,"
                " COALESCE(f.filed_date, c.filed_date) AS filing_filed_date,"
                " f.accession_number"
                " FROM canonical_financials c"
                " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
                " WHERE c.ticker=? AND c.statement_type='IS'"
                f" AND c.line_item IN ({placeholders}) AND c.value_usd IS NOT NULL",
                (ticker, *query_keys),
            ).fetchall()
        except sqlite3.OperationalError:
            rows = conn.execute(
                "SELECT c.period_end_date, c.line_item, c.value_usd, c.duration_days,"
                " c.fiscal_year, c.fiscal_period, f.form_type, NULL AS filing_id,"
                " NULL AS filed_date, NULL AS filing_filed_date,"
                " NULL AS accession_number"
                " FROM canonical_financials c"
                " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
                " WHERE c.ticker=? AND c.statement_type='IS'"
                f" AND c.line_item IN ({placeholders}) AND c.value_usd IS NOT NULL",
                (ticker, *query_keys),
            ).fetchall()
    finally:
        conn.close()
    records = []
    period_forms: dict[str, list[str]] = {}
    for raw in sorted((dict(item) for item in rows), key=_filing_sort_key):
        row = dict(raw)
        period_end = str(row.get("period_end_date") or "")
        if not period_end:
            continue
        if cutoff and period_end < cutoff:
            continue
        duration = row.get("duration_days")
        try:
            duration_int = int(duration) if duration is not None else None
        except (TypeError, ValueError):
            duration_int = None
        matches = (
            duration_int is not None and 330 <= duration_int <= 400
            if view == "annual"
            else duration_int is not None and 70 <= duration_int <= 110
        )
        if not matches:
            continue
        form = str(row.get("form_type") or "?")
        base_form = form.upper().split("/")[0]
        if view == "annual" and base_form not in ("10-K", "20-F"):
            continue
        if view == "quarterly" and base_form not in ("10-Q", "6-K"):
            continue
        period_forms.setdefault(period_end, []).append(form)
        item_name = str(row.get("line_item") or "")
        if item_name not in item_keys:
            continue
        records.append({
            "date": period_end,
            "item": item_name,
            "value_usd": float(row["value_usd"]),
            "filing_id": row.get("filing_id"),
            "filed_date": row.get("filing_filed_date") or row.get("filed_date"),
            "accession_number": row.get("accession_number"),
        })
    all_periods = sorted(str(period) for period in period_forms)
    if not all_periods:
        return {"has_data": False, "table": pd.DataFrame(), "view": view}
    if view == "quarterly" and quarters:
        all_periods = all_periods[-int(quarters):]
        keep_periods = set(all_periods)
        records = [record for record in records if record["date"] in keep_periods]
    period_labels: dict[str, str] = {}
    for period in all_periods:
        forms = period_forms.get(period) or ["?"]
        if view == "quarterly" and "6-K" in forms:
            form = "6-K"
        elif view == "annual" and any(value in ("10-K", "20-F") for value in forms):
            form = next(value for value in forms if value in ("10-K", "20-F"))
        else:
            form = str(Counter(forms).most_common(1)[0][0])
        period_labels[period] = f"{period} ({form})"
    dates = sorted(period_labels)
    lookup = {}
    for record in sorted(records, key=_filing_sort_key):
        # Newest filing wins for each item/period; older non-null values are
        # retained for items missing from the newest filing.
        lookup[(record["item"], record["date"])] = record["value_usd"]
    table_rows = {}
    for item_key, label in GAAP_NET_INCOME_BRIDGE_ITEMS:
        row_values = []
        for period_end in dates:
            value = lookup.get((item_key, period_end))
            row_values.append(
                "N/A" if value is None
                else f"{value / 1_000_000.0:,.2f}"
            )
        table_rows[label] = row_values
    table = pd.DataFrame.from_dict(table_rows, orient="index",
                                   columns=[period_labels[d] for d in dates])
    table = _coalesce_duplicate_columns(table)
    table.index.name = "Line Item"
    return {"has_data": True, "table": table, "view": view}


def render_net_income_bridge(ticker: str, view: str = "annual",
                             years: int | None = None,
                             quarters: int | None = None) -> None:
    title = "รายการประกอบกำไรสุทธิ (GAAP Net Income Bridge)"
    if view == "quarterly":
        title += " — รายไตรมาส"
    st.markdown(f"**{title}**")
    st.caption(
        "USD Millions · 5 รายการประกอบกำไรสุทธิจาก SEC XBRL · "
        "รายการที่ไม่เปิดเผยแสดง N/A (ไม่เติม 0)"
    )
    data = load_net_income_bridge(ticker, view=view, years=years, quarters=quarters)
    if not data["has_data"]:
        st.info("ยังไม่มีข้อมูลรายการประกอบกำไรสุทธิจาก SEC XBRL สำหรับช่วงเวลานี้")
        return
    df = _coalesce_duplicate_columns(data["table"].reset_index())
    df = df.loc[:, ~df.columns.duplicated(keep="last")]
    st.dataframe(df, hide_index=True)


def render_dividends_buybacks_vs_fcf(ticker: str, chart_type: str) -> None:
    """Dividends + Buybacks vs FCF sub-menu (moved from CF section)."""
    annual_label = st.session_state.get("annual_range_label", "10 ปี")
    years = ANNUAL_YEARS.get(annual_label, 10)
    st.markdown(
        _period_section_header_html("งบรายปี (Annual)"),
        unsafe_allow_html=True,
    )
    st.caption(
        f"ช่วงเวลารายปี: {annual_label} (ซิงก์กับตัวเลือกช่วงเวลารายปีของงบการเงิน)"
    )
    render_payout_section(ticker, years, chart_type)
    render_share_trend(ticker)


BS_SUPPLEMENTAL_ROWS = (
    ("tangible_book_value", "Tangible Book Value", "money"),
    ("working_capital", "Working Capital", "money"),
    ("operating_lease_liabilities", "Operating Lease Liabilities", "money"),
    ("ordinary_shares_number", "Ordinary Shares Number", "shares"),
)


def _format_bs_supplemental_value(value, kind: str) -> str:
    if value is None:
        return "N/A"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if math.isnan(number):
        return "N/A"
    magnitude = abs(number)
    def _round_2(divisor: int) -> Decimal:
        return (Decimal(str(magnitude)) / Decimal(divisor)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
    if kind == "shares":
        if magnitude >= 1_000_000_000:
            value_text = f"{_round_2(1_000_000_000):,.2f}"
            return f"{value_text}B"
        if magnitude >= 1_000_000:
            value_text = f"{_round_2(1_000_000):,.2f}"
            return f"{value_text}M"
        return f"{number:,.0f}"
    sign = "-" if number < 0 else ""
    if magnitude >= 1_000_000_000:
        value_text = f"{_round_2(1_000_000_000):,.2f}"
        return f"{sign}${value_text}B"
    if magnitude >= 1_000_000:
        value_text = f"{_round_2(1_000_000):,.2f}"
        return f"{sign}${value_text}M"
    return f"{sign}${magnitude:,.2f}"


@cache_data_with_db_fingerprint(show_spinner=False)
def load_balance_sheet_supplemental(ticker: str, view: str = "annual",
                                    years: int | None = None,
                                    quarters: int | None = None) -> dict:
    """Balance Sheet Supplemental table (annual/quarterly, USD-normalized)."""
    ticker = str(ticker or "").upper()
    cutoff = (
        (date.today() - timedelta(days=int(years * 365.25))).isoformat()
        if (view == "annual" and years) else None
    )
    items = (
        "total_equity", "goodwill", "intangible_assets", "intangibles",
        "current_assets", "current_liabilities", "total_assets",
        "operating_lease_liabilities", "operating_lease_liability",
        "operating_lease_liability_current", "operating_lease_liability_noncurrent",
        "ordinary_shares_number",
    )
    placeholders = ",".join("?" for _ in items)
    conn = get_connection()
    try:
        try:
            rows = [dict(row) for row in conn.execute(
                "SELECT c.period_end_date, c.line_item, c.value_usd, c.fiscal_year,"
                " c.fiscal_period, f.form_type, c.filing_id, c.filed_date,"
                " COALESCE(f.filed_date, c.filed_date) AS filing_filed_date,"
                " f.accession_number"
                " FROM canonical_financials c"
                " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
                " WHERE c.ticker=? AND c.statement_type='BS' AND c.period_type='I'"
                f" AND c.line_item IN ({placeholders}) AND c.value_usd IS NOT NULL",
                (ticker, *items),
            ).fetchall()]
        except sqlite3.OperationalError:
            rows = [dict(row) for row in conn.execute(
                "SELECT c.period_end_date, c.line_item, c.value_usd, c.fiscal_year,"
                " c.fiscal_period, f.form_type, NULL AS filing_id,"
                " NULL AS filed_date, NULL AS filing_filed_date,"
                " NULL AS accession_number"
                " FROM canonical_financials c"
                " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
                " WHERE c.ticker=? AND c.statement_type='BS' AND c.period_type='I'"
                f" AND c.line_item IN ({placeholders}) AND c.value_usd IS NOT NULL",
                (ticker, *items),
            ).fetchall()]
        duration_rows = conn.execute(
            "SELECT period_end_date, duration_days FROM canonical_financials"
            " WHERE ticker=? AND statement_type IN ('IS','CF') AND period_type!='I'"
            " AND duration_days IS NOT NULL",
            (ticker,),
        ).fetchall()
    finally:
        conn.close()
    durations_by_end: dict[str, set[int]] = {}
    for duration_row in duration_rows:
        try:
            durations_by_end.setdefault(
                str(duration_row["period_end_date"]), set()
            ).add(int(duration_row["duration_days"]))
        except (TypeError, ValueError):
            continue

    def _matches_duration(period_end: str) -> bool:
        durations = durations_by_end.get(period_end, set())
        if view == "annual":
            return any(330 <= value <= 400 for value in durations)
        return any(70 <= value <= 110 for value in durations)

    values: dict[str, dict[str, float]] = {}
    period_forms: dict[str, list[str]] = {}
    # R5.4-DBA: แถว shares จาก cover page (DEI) มี period_end = วัน cover
    # ไม่ใช่งวดงบ — จับคู่กับงวดด้วยแถวที่ใกล้สุดในหน้าต่างตามชนิดงวด + กรอง
    # ชนิดงบ (กัน 10-Q cover มาลงคอลัมน์ปีงบ เช่น SOLV FY23):
    #   annual   = 10-K/10-K/A/20-F/20-F/A/40-F/40-F/A เท่านั้น, ≤110 วัน
    #   quarterly = 10-Q/10-Q/A/6-K เท่านั้น, ≤50 วัน
    _annual_share_forms = {"10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"}
    _quarter_share_forms = {"10-Q", "10-Q/A", "6-K"}
    share_rows: list[tuple[str, float]] = sorted(
        (str(r.get("period_end_date") or "")[:10], float(r["value_usd"]))
        for r in rows if r.get("line_item") == "ordinary_shares_number"
        and r.get("value_usd") is not None
        and ((str(r.get("form_type") or "").upper() in _annual_share_forms)
             if view == "annual" else
             (str(r.get("form_type") or "").upper() in _quarter_share_forms))
    )
    _share_window_days = 110 if view == "annual" else 50

    def _shares_for_period(period: str) -> float | None:
        best: tuple[str, float] | None = None
        try:
            period_date = date.fromisoformat(period)
        except ValueError:
            return None
        for share_period, value in share_rows:
            try:
                share_date = date.fromisoformat(share_period)
            except ValueError:
                continue
            if (share_date < period_date
                    or (share_date - period_date).days > _share_window_days):
                continue
            if best is None or share_period < best[0]:
                best = (share_period, value)
        return best[1] if best else None

    for row in sorted(rows, key=_filing_sort_key):
        period_end = str(row.get("period_end_date") or "")[:10]
        if not period_end:
            continue
        if cutoff and period_end < cutoff:
            continue
        if not _matches_duration(period_end):
            continue
        if (
            view == "quarterly"
            and str(row.get("fiscal_period") or "").strip().upper() == "FY"
        ):
            continue
        form = str(row.get("form_type") or "?")
        # Period view is classified by filing duration (same as load_statement);
        # keep all BS line items for that period even if individual rows were
        # sourced from a different SEC form (e.g. AVGO FY25 mixed 10-K/10-Q).
        period_forms.setdefault(period_end, []).append(form)
        item_name = str(row.get("line_item") or "")
        values.setdefault(period_end, {})[item_name] = float(row["value_usd"])
    all_periods = sorted(str(period) for period in period_forms)
    if not all_periods:
        return {"has_data": False, "table": pd.DataFrame(), "view": view}
    if view == "quarterly" and quarters:
        all_periods = all_periods[-int(quarters):]
    period_labels: dict[str, str] = {}
    for period in all_periods:
        forms = period_forms.get(period) or ["?"]
        if view == "quarterly" and "6-K" in forms:
            form = "6-K"
        elif view == "annual" and any(value in ("10-K", "20-F") for value in forms):
            form = next(value for value in forms if value in ("10-K", "20-F"))
        else:
            form = str(Counter(forms).most_common(1)[0][0])
        period_labels[period] = f"{period} ({form})"

    metrics_by_period: dict[str, dict] = {}
    computed: dict[str, list[str]] = {
        key: [] for key, _label, _kind in BS_SUPPLEMENTAL_ROWS
    }
    for period in all_periods:
        period_values = values.get(period) or {}
        intangible = period_values.get("intangible_assets")
        if intangible is None:
            intangible = period_values.get("intangibles")
        tangible = compute_tangible_book_value(
            period_values.get("total_equity"),
            period_values.get("goodwill"),
            intangible,
        )
        working_capital = compute_working_capital(
            period_values.get("current_assets"),
            period_values.get("current_liabilities"),
        )
        operating_lease = period_values.get("operating_lease_liabilities")
        if operating_lease is None:
            operating_lease = period_values.get("operating_lease_liability")
        if operating_lease is None:
            lease_current = period_values.get("operating_lease_liability_current")
            lease_noncurrent = period_values.get("operating_lease_liability_noncurrent")
            if lease_current is not None and lease_noncurrent is not None:
                operating_lease = lease_current + lease_noncurrent
        ordinary_shares = period_values.get("ordinary_shares_number")
        if ordinary_shares is None:
            ordinary_shares = _shares_for_period(period)
        metrics = {
            "tangible_book_value": tangible,
            "working_capital": working_capital,
            "operating_lease_liabilities": operating_lease,
            "ordinary_shares_number": ordinary_shares,
        }
        metrics_by_period[period] = metrics
        for key, _label, kind in BS_SUPPLEMENTAL_ROWS:
            computed[key].append(
                _format_bs_supplemental_value(metrics.get(key), kind)
            )
    table = pd.DataFrame.from_dict(
        {label: computed[key] for key, label, _kind in BS_SUPPLEMENTAL_ROWS},
        orient="index",
        columns=[period_labels[period] for period in all_periods],
    )
    table = _coalesce_duplicate_columns(table)
    table.index.name = "Line Item"
    return {
        "has_data": True,
        "table": table,
        "view": view,
        "metrics_by_period": metrics_by_period,
        "periods": all_periods,
    }


def render_balance_sheet_supplemental(ticker: str, view: str = "annual",
                                      years: int | None = None,
                                      quarters: int | None = None) -> None:
    title = "รายการประกอบงบดุล (Balance Sheet Supplemental)"
    if view == "quarterly":
        title += " — รายไตรมาส"
    st.markdown("---")
    st.markdown(f"**{title}**")
    st.caption(
        "USD (B = พันล้านดอลลาร์) · Ordinary Shares Number แสดงจำนวนหุ้น "
        "(split-adjusted) · รายการที่ไม่เปิดเผยแสดง N/A (ไม่เติม 0)"
    )
    data = load_balance_sheet_supplemental(
        ticker, view=view, years=years, quarters=quarters
    )
    if not data["has_data"]:
        st.info("ยังไม่มีข้อมูลรายการประกอบงบดุลสำหรับช่วงเวลานี้")
        return
    df = _coalesce_duplicate_columns(data["table"].reset_index())
    df = df.loc[:, ~df.columns.duplicated(keep="last")]
    st.dataframe(df, hide_index=True)


CF_SUPPLEMENTAL_ROWS = (
    ("beginning_cash", "Beginning Cash", "money"),
    ("change_in_cash", "Change in Cash", "money"),
    ("ending_cash", "Ending Cash", "money"),
    ("income_tax_paid", "Income Tax Paid", "money"),
    ("interest_paid", "Interest Paid", "money"),
    ("issuance_of_capital_stock", "Issuance of Capital Stock", "money"),
    ("fcff", "Free Cash Flow to Firm (FCFF)", "money"),
)


@cache_data_with_db_fingerprint(show_spinner=False)
def load_cash_flow_supplemental(ticker: str, view: str = "annual",
                                years: int | None = None,
                                quarters: int | None = None) -> dict:
    """Cash Flow Supplemental table (annual/quarterly, USD-normalized)."""
    ticker = str(ticker or "").upper()
    cutoff = (
        (date.today() - timedelta(days=int(years * 365.25))).isoformat()
        if (view == "annual" and years) else None
    )
    flow_items = (
        "beginning_cash", "change_in_cash", "net_change_in_cash", "ending_cash",
        "income_tax_paid", "interest_paid", "issuance_of_capital_stock",
        "ocf", "capex", "interest_expense", "income_tax_expense", "pretax_income",
        "cash_and_equivalents",
    )
    placeholders = ",".join("?" for _ in flow_items)
    conn = get_connection()
    try:
        try:
            rows = [dict(row) for row in conn.execute(
                "SELECT c.period_start_date, c.period_end_date, c.statement_type,"
                " c.line_item, c.period_type, c.value_usd, c.fiscal_year,"
                " c.fiscal_period, f.form_type, c.filing_id, c.filed_date,"
                " COALESCE(f.filed_date, c.filed_date) AS filing_filed_date,"
                " f.accession_number"
                " FROM canonical_financials c"
                " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
                " WHERE c.ticker=? AND c.value_usd IS NOT NULL"
                f" AND c.line_item IN ({placeholders})",
                (ticker, *flow_items),
            ).fetchall()]
        except sqlite3.OperationalError:
            rows = [dict(row) for row in conn.execute(
                "SELECT c.period_start_date, c.period_end_date, c.statement_type,"
                " c.line_item, c.period_type, c.value_usd, c.fiscal_year,"
                " c.fiscal_period, f.form_type, NULL AS filing_id,"
                " NULL AS filed_date, NULL AS filing_filed_date,"
                " NULL AS accession_number"
                " FROM canonical_financials c"
                " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
                " WHERE c.ticker=? AND c.value_usd IS NOT NULL"
                f" AND c.line_item IN ({placeholders})",
                (ticker, *flow_items),
            ).fetchall()]
    finally:
        conn.close()

    # Process oldest -> newest filing so latest filing's non-null values win,
    # while values only present in older filings are retained (coalescing).
    rows = sorted(rows, key=_filing_sort_key)
    desired_period_type = "Y" if view == "annual" else "Q"
    values: dict[str, dict[str, float]] = {}
    is_values: dict[str, dict[str, float]] = {}
    bs_cash: dict[str, float] = {}
    period_start_by_end: dict[str, str] = {}
    period_forms: dict[str, list[str]] = {}
    cf_periods: set[str] = set()
    for row in rows:
        period_end = str(row.get("period_end_date") or "")[:10]
        if not period_end:
            continue
        statement = str(row.get("statement_type") or "")
        item_name = str(row.get("line_item") or "")
        value = float(row["value_usd"])
        if statement == "BS" and item_name == "cash_and_equivalents":
            bs_cash[period_end] = value
            continue
        if statement not in ("CF", "IS"):
            continue
        if str(row.get("period_type") or "") != desired_period_type:
            continue
        if cutoff and period_end < cutoff:
            continue
        if statement == "CF":
            cf_periods.add(period_end)
            if row.get("period_start_date"):
                period_start_by_end[period_end] = str(row["period_start_date"])[:10]
            period_forms.setdefault(period_end, []).append(
                str(row.get("form_type") or "?")
            )
            values.setdefault(period_end, {})[item_name] = value
        else:
            is_values.setdefault(period_end, {})[item_name] = value
    all_periods = sorted(cf_periods)
    if not all_periods:
        return {"has_data": False, "table": pd.DataFrame(), "view": view}
    if view == "quarterly" and quarters:
        all_periods = all_periods[-int(quarters):]
    period_labels: dict[str, str] = {}
    for period_end in all_periods:
        forms = period_forms.get(period_end) or ["?"]
        if view == "quarterly" and "6-K" in forms:
            form = "6-K"
        elif view == "annual" and any(value in ("10-K", "20-F") for value in forms):
            form = next(value for value in forms if value in ("10-K", "20-F"))
        else:
            form = str(Counter(forms).most_common(1)[0][0])
        period_labels[period_end] = f"{period_end} ({form})"
    bs_dates = sorted(bs_cash)
    metrics_by_period: dict[str, dict] = {}
    computed: dict[str, list[str]] = {
        key: [] for key, _label, _kind in CF_SUPPLEMENTAL_ROWS
    }
    period_keys_out: list[str] = []
    for period_end in all_periods:
        period_keys_out.append(period_end)
        period_values = values.get(period_end) or {}
        is_period_values = is_values.get(period_end) or {}
        period_start = period_start_by_end.get(period_end)
        ending_cash = period_values.get("ending_cash")
        beginning_cash = period_values.get("beginning_cash")
        if ending_cash is None:
            ending_cash = bs_cash.get(period_end)
        if beginning_cash is None:
            candidate_date = None
            for bs_date in bs_dates:
                if period_start and bs_date < period_start:
                    candidate_date = bs_date
                elif not period_start and bs_date < period_end:
                    candidate_date = bs_date
            if candidate_date:
                beginning_cash = bs_cash.get(candidate_date)
        change_in_cash = period_values.get("change_in_cash")
        if change_in_cash is None:
            change_in_cash = period_values.get("net_change_in_cash")
        if change_in_cash is None and beginning_cash is not None and ending_cash is not None:
            change_in_cash = ending_cash - beginning_cash
        effective_rate = compute_effective_tax_rate(
            is_period_values.get("income_tax_expense"),
            is_period_values.get("pretax_income"),
        )
        fcff = compute_fcff(
            ocf=period_values.get("ocf"),
            interest_expense=is_period_values.get("interest_expense"),
            capex=period_values.get("capex"),
            effective_tax_rate=effective_rate,
        )
        metrics = {
            "beginning_cash": beginning_cash,
            "change_in_cash": change_in_cash,
            "ending_cash": ending_cash,
            "income_tax_paid": period_values.get("income_tax_paid"),
            "interest_paid": period_values.get("interest_paid"),
            "issuance_of_capital_stock": period_values.get("issuance_of_capital_stock"),
            "fcff": fcff,
        }
        metrics_by_period[period_end] = metrics
        for key, _label, kind in CF_SUPPLEMENTAL_ROWS:
            computed[key].append(
                _format_bs_supplemental_value(metrics.get(key), kind)
            )
    table = pd.DataFrame.from_dict(
        {label: computed[key] for key, label, _kind in CF_SUPPLEMENTAL_ROWS},
        orient="index",
        columns=[period_labels[period_end] for period_end in all_periods],
    )
    table = _coalesce_duplicate_columns(table)
    table.index.name = "Line Item"
    return {
        "has_data": True,
        "table": table,
        "view": view,
        "metrics_by_period": metrics_by_period,
        "periods": period_keys_out,
    }


def render_cash_flow_supplemental(ticker: str, view: str = "annual",
                                  years: int | None = None,
                                  quarters: int | None = None) -> None:
    title = "รายการประกอบงบกระแสเงินสด (Cash Flow Supplemental)"
    if view == "quarterly":
        title += " — รายไตรมาส"
    st.markdown("---")
    st.markdown(f"**{title}**")
    st.caption(
        "USD (B = พันล้านดอลลาร์) · FCFF = OCF + Interest Expense × "
        "(1 − Effective Tax Rate) − CapEx · รายการที่ไม่เปิดเผยแสดง N/A (ไม่เติม 0)"
    )
    data = load_cash_flow_supplemental(
        ticker, view=view, years=years, quarters=quarters
    )
    if not data["has_data"]:
        st.info("ยังไม่มีข้อมูลรายการประกอบงบกระแสเงินสดสำหรับช่วงเวลานี้")
        return
    df = _coalesce_duplicate_columns(data["table"].reset_index())
    df = df.loc[:, ~df.columns.duplicated(keep="last")]
    st.dataframe(df, hide_index=True)


SUPPLEMENTAL_NON_GAAP_ROWS = (
    ("operating_expenses_subtotal", "Operating Expenses Subtotal", "money"),
    ("non_operating_total", "Non-Operating Total", "money"),
    ("supplemental_ebit", "Supplemental EBIT", "money"),
    ("unusual_items_total", "Total Unusual Items", "money"),
    ("normalized_ebitda", "Normalized EBITDA", "money"),
    ("normalized_net_income", "Normalized Net Income", "money"),
    ("normalized_diluted_eps", "Normalized Diluted EPS", "eps"),
)


@cache_data_with_db_fingerprint(show_spinner=False)
def load_supplemental_non_gaap(ticker: str, view: str = "annual",
                               years: int | None = None,
                               quarters: int | None = None) -> dict:
    """Display-only Supplemental & Non-GAAP table (never used in valuation)."""
    ticker = str(ticker or "").upper()
    cutoff = (
        (date.today() - timedelta(days=int(years * 365.25))).isoformat()
        if (view == "annual" and years) else None
    )
    is_items = (
        "revenue", "gross_profit", "operating_expenses", "rnd", "sga",
        "operating_income", "pretax_income", "interest_expense",
        "interest_income", "other_nonoperating",
        "net_investment_other_non_op", "net_income", "shares_diluted_wa",
        "restructuring_irregular_items", "unusual_items",
        "restructuring_charges",
    )
    cf_items = ("depreciation_amortization",)
    all_items = [*is_items, *cf_items]
    placeholders = ",".join("?" for _ in all_items)
    conn = get_connection()
    try:
        try:
            rows = [dict(row) for row in conn.execute(
                "SELECT c.period_end_date, c.statement_type, c.line_item,"
                " c.value_usd, c.duration_days, c.fiscal_year, f.form_type,"
                " c.filing_id, c.filed_date,"
                " COALESCE(f.filed_date, c.filed_date) AS filing_filed_date,"
                " f.accession_number"
                " FROM canonical_financials c"
                " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
                " WHERE c.ticker=? AND c.statement_type IN ('IS','CF')"
                f" AND c.line_item IN ({placeholders}) AND c.value_usd IS NOT NULL",
                (ticker, *all_items),
            ).fetchall()]
        except sqlite3.OperationalError:
            rows = [dict(row) for row in conn.execute(
                "SELECT c.period_end_date, c.statement_type, c.line_item,"
                " c.value_usd, c.duration_days, c.fiscal_year, f.form_type,"
                " NULL AS filing_id, NULL AS filed_date,"
                " NULL AS filing_filed_date, NULL AS accession_number"
                " FROM canonical_financials c"
                " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
                " WHERE c.ticker=? AND c.statement_type IN ('IS','CF')"
                f" AND c.line_item IN ({placeholders}) AND c.value_usd IS NOT NULL",
                (ticker, *all_items),
            ).fetchall()]
    finally:
        conn.close()
    values: dict[str, dict[str, float]] = {}
    period_forms: dict[str, list[str]] = {}
    for row in sorted(rows, key=_filing_sort_key):
        period_end = str(row.get("period_end_date") or "")
        if not period_end:
            continue
        if cutoff and period_end < cutoff:
            continue
        duration = row.get("duration_days")
        try:
            duration_int = int(duration) if duration is not None else None
        except (TypeError, ValueError):
            duration_int = None
        matches = (
            duration_int is not None and 330 <= duration_int <= 400
            if view == "annual"
            else duration_int is not None and 70 <= duration_int <= 110
        )
        if not matches:
            continue
        form = str(row.get("form_type") or "?")
        base_form = form.upper().split("/")[0]
        if view == "annual" and base_form not in ("10-K", "20-F"):
            continue
        if view == "quarterly" and base_form not in ("10-Q", "6-K"):
            continue
        period_forms.setdefault(period_end, []).append(form)
        item_name = str(row.get("line_item") or "")
        values.setdefault(period_end, {})[item_name] = float(row["value_usd"])
    all_periods = sorted(str(period) for period in period_forms)
    if not all_periods:
        return {"has_data": False, "table": pd.DataFrame(), "view": view}
    if view == "quarterly" and quarters:
        all_periods = all_periods[-int(quarters):]
    period_labels: dict[str, str] = {}
    for period in all_periods:
        forms = period_forms.get(period) or ["?"]
        if view == "quarterly" and "6-K" in forms:
            form = "6-K"
        elif view == "annual" and any(value in ("10-K", "20-F") for value in forms):
            form = next(value for value in forms if value in ("10-K", "20-F"))
        else:
            form = str(Counter(forms).most_common(1)[0][0])
        period_labels[period] = f"{period} ({form})"

    def _optional_unusual(period_values: dict[str, float]) -> float:
        for key in ("restructuring_irregular_items", "unusual_items",
                    "restructuring_charges"):
            if key in period_values:
                return float(period_values[key])
        return 0.0

    computed: dict[str, list[str]] = {
        key: [] for key, _label, _kind in SUPPLEMENTAL_NON_GAAP_ROWS
    }
    for period in all_periods:
        period_values = values.get(period) or {}
        rnd = period_values.get("rnd")
        sga = period_values.get("sga")
        operating_expenses = period_values.get("operating_expenses")
        other_opex_total = None
        if (operating_expenses is not None and rnd is not None
                and sga is not None):
            other_opex_total = operating_expenses - rnd - sga
        unusual = _optional_unusual(period_values)
        opex_subtotal = non_gaap_prototype.operating_expenses_subtotal(
            rnd=rnd, sga=sga,
            other_operating_expenses=other_opex_total,
            operating_expenses_reported=operating_expenses,
            unusual_items=unusual,
        )
        operating_income = period_values.get("operating_income")
        pretax_income = period_values.get("pretax_income")
        interest_expense = period_values.get("interest_expense")
        interest_income = period_values.get("interest_income")
        net_investment = period_values.get("net_investment_other_non_op")
        if (net_investment is None and pretax_income is not None
                and operating_income is not None):
            net_investment = (
                pretax_income - operating_income
                + (interest_expense or 0.0)
                - (interest_income or 0.0)
            )
        non_operating = non_gaap_prototype.non_operating_total(
            net_investment_other_non_op=net_investment,
            interest_expense=interest_expense,
            interest_income=interest_income,
            other_nonoperating=period_values.get("other_nonoperating"),
            unusual_items=unusual,
        )
        supp_ebit = non_gaap_prototype.supplemental_ebit(
            operating_income=operating_income,
            unusual_items=unusual,
            gross_profit=period_values.get("gross_profit"),
            operating_expenses_subtotal=opex_subtotal,
        )
        norm_ebitda = non_gaap_prototype.normalized_ebitda(
            operating_income=operating_income,
            depreciation_amortization=period_values.get("depreciation_amortization"),
            unusual_items=unusual,
        )
        norm_ni = non_gaap_prototype.normalized_net_income(
            net_income=period_values.get("net_income"),
            unusual_items=unusual,
        )
        norm_eps = non_gaap_prototype.normalized_diluted_eps(
            normalized_net_income=norm_ni,
            diluted_shares=period_values.get("shares_diluted_wa"),
        )
        metric_values = {
            "operating_expenses_subtotal": opex_subtotal,
            "non_operating_total": non_operating,
            "supplemental_ebit": supp_ebit,
            "unusual_items_total": unusual,
            "normalized_ebitda": norm_ebitda,
            "normalized_net_income": norm_ni,
            "normalized_diluted_eps": norm_eps,
        }
        for key, _label, kind in SUPPLEMENTAL_NON_GAAP_ROWS:
            value = metric_values.get(key)
            if value is None:
                computed[key].append("N/A")
            elif kind == "eps":
                computed[key].append(f"{float(value):,.2f}")
            else:
                computed[key].append(f"{float(value) / 1_000_000.0:,.2f}")
    table = pd.DataFrame.from_dict(
        {label: computed[key] for key, label, _kind in SUPPLEMENTAL_NON_GAAP_ROWS},
        orient="index",
        columns=[period_labels[period] for period in all_periods],
    )
    table = _coalesce_duplicate_columns(table)
    table.index.name = "Line Item"
    return {"has_data": True, "table": table, "view": view}


def render_supplemental_non_gaap(ticker: str, view: str = "annual",
                                 years: int | None = None,
                                 quarters: int | None = None) -> None:
    title = "ข้อมูลเสริมและตัวเลขปรับปรุง (Supplemental & Non-GAAP)"
    if view == "quarterly":
        title += " — รายไตรมาส"
    st.markdown("---")
    st.markdown(f"**{title}**")
    st.caption(
        "Isolated supplemental display only — ไม่ถูกใช้ใน DCF / P/E / Graham / "
        "แบบจำลอง Valuation ใด ๆ · USD Millions (ยกเว้น EPS) · "
        "รายการที่ไม่เปิดเผยแสดง N/A (ไม่เติม 0)"
    )
    data = load_supplemental_non_gaap(ticker, view=view, years=years,
                                      quarters=quarters)
    if not data["has_data"]:
        st.info("ยังไม่มีข้อมูลเพียงพอสำหรับตาราง Supplemental & Non-GAAP")
        return
    df = _coalesce_duplicate_columns(data["table"].reset_index())
    df = df.loc[:, ~df.columns.duplicated(keep="last")]
    st.dataframe(df, hide_index=True)


# ---------------------------------------------------------------------------
# R5.5: Financial Statements dark design system (mockup-inspired, scoped)
# ---------------------------------------------------------------------------

_FIN_C = {
    "blue": "#38bdf8", "emerald": "#22c55e", "teal": "#14b8a6",
    "amber": "#f59e0b", "purple": "#a855f7", "red": "#ef4444",
    "pink": "#f472b6", "cyan": "#06b6d4", "slate": "#94a3b8",
}
_FIN_DARK = plot_theme(DEFAULT_THEME)
_FIN_PANEL = _FIN_DARK["panel"]
_FIN_BORDER = _FIN_DARK["border"]
_FIN_TEXT = _FIN_DARK["text"]
_FIN_MUTED = _FIN_DARK["muted"]
_FIN_POS = _FIN_DARK["pos-text"]
_FIN_NEG = _FIN_DARK["neg-text"]
_FIN_FONT = '"IBM Plex Sans Thai", "Inter", system-ui, -apple-system, sans-serif'
_FIN_MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# R5.6: Global Dark Theme — แชร์ทั้งแอป (แม่แบบจาก R5.5 หน้างบการเงิน)
_GLOBAL_DARK_CSS = """
<style>
html, body, .stApp, [class*="css"] {
  font-family: "IBM Plex Sans Thai", "Inter", system-ui, -apple-system,
               BlinkMacSystemFont, "Segoe UI", "Noto Sans Thai", sans-serif;
}
[data-testid="stMetricValue"], [data-testid="stMetric"],
[data-testid="stCaptionContainer"], code, pre, .stDataFrame {
  font-variant-numeric: tabular-nums;
}
[data-testid="stCaptionContainer"] { color: var(--fin-muted); }
.stApp a { color: var(--fin-accent); }
[data-testid="stAlert"] {
  background-color: var(--fin-panel); border: 1px solid var(--fin-border);
  border-radius: 10px;
}
[data-testid="stExpander"] details {
  background-color: var(--fin-panel); border: 1px solid var(--fin-border);
  border-radius: 10px;
}
[data-testid="stMetric"] {
  background-color: var(--fin-panel); border: 1px solid var(--fin-border);
  border-radius: 10px; padding: 0.5rem 0.6rem;
}
[data-testid="stMetricLabel"] { color: var(--fin-muted); }
div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
  gap: 0.4rem;
}
div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {
  background-color: var(--fin-surface); border-color: var(--fin-border-strong); color: var(--fin-text);
}
button[kind="secondary"], .stButton button, .stDownloadButton button {
  background-color: var(--fin-surface); color: var(--fin-text); border: 1px solid var(--fin-border-strong);
}
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] {
  background-color: var(--fin-panel); border: 1px solid var(--fin-border); border-radius: 8px;
  color: var(--fin-muted); padding: 6px 12px;
}
/* R5.7: highlight เฉพาะแท็บที่ active จริง (baseweb tab-highlight — ไม่พึ่ง
   aria-selected ซึ่งติดหลายแท็บพร้อมกันใน DOM และไม่พึ่ง .st-emotion-cache-*) */
.stTabs [data-baseweb="tab-highlight"] {
  background-color: var(--fin-tab-active) !important;
  box-shadow: 0 0 0 1px var(--fin-tab-ring);
  border-radius: 7px;
}
.stTabs [data-baseweb="tab-highlight"]:before { content: none; }
/* Sidebar padding — กันข้อความชิด/ตัดขอบซ้าย */
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
  padding-left: 10px; padding-right: 10px;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
  padding-left: 2px;
}
/* Health badge chips (Overview) */
.fin-badge { display: inline-block; font-size: 10.5px; font-weight: 600;
  padding: 1px 8px; border-radius: 999px; margin-top: 2px; }
.fin-badge-good { background: var(--fin-pos-bg); color: var(--fin-pos-text);
  border: 1px solid var(--fin-pos-border-soft); }
.fin-badge-mid { background: var(--fin-warn-bg); color: var(--fin-warn-text);
  border: 1px solid var(--fin-warn-border-soft); }
.fin-badge-bad { background: var(--fin-neg-bg); color: var(--fin-neg-text);
  border: 1px solid var(--fin-neg-border-soft); }
.fin-badge-info { background: var(--fin-info-bg); color: var(--fin-info-text);
  border: 1px solid var(--fin-info-border); }
.fin-badge-na { background: var(--fin-neutral-soft-bg); color: var(--fin-neutral-text);
  border: 1px solid var(--fin-neutral-soft-border); }
.fin-group-head { font-size: 0.95rem; font-weight: 700; color: var(--fin-text);
  margin: 0.55rem 0 0.3rem 4px; padding-left: 8px;
  border-left: 3px solid var(--fin-accent); }
/* ---- R5.6 Overview: banners / chips / legend ---- */
.fin-banners { display: grid; grid-template-columns: 1fr 1fr;
  gap: 12px; margin: 8px 0 10px; }
.fin-banner { background: var(--fin-panel); border: 1px solid var(--fin-border);
  border-left: 4px solid var(--fin-neutral-text); border-radius: 10px;
  padding: 13px 16px; }
.fin-banner-green { border-left-color: var(--fin-pos);
  background: linear-gradient(90deg, var(--fin-pos-grad), var(--fin-panel) 45%); }
.fin-banner-amber { border-left-color: var(--fin-warn);
  background: linear-gradient(90deg, var(--fin-warn-grad), var(--fin-panel) 45%); }
.fin-banner-red { border-left-color: var(--fin-neg);
  background: linear-gradient(90deg, var(--fin-neg-grad), var(--fin-panel) 45%); }
.fin-banner-top { display: flex; align-items: center;
  justify-content: space-between; gap: 10px; margin-bottom: 8px; }
.fin-banner-label { display: flex; align-items: center; gap: 8px;
  flex-wrap: wrap; }
.fin-banner-name { font-size: 13px; font-weight: 700; color: var(--fin-text); }
.fin-banner-score { font-size: 22px; font-weight: 700; }
.fin-banner-score.green { color: var(--fin-pos-text); }
.fin-banner-score.amber { color: var(--fin-warn-text); }
.fin-banner-score.red { color: var(--fin-neg-text); }
.fin-banner-score.slate { color: var(--fin-neutral-text); }
.fin-banner-track { height: 7px; border-radius: 999px;
  background: var(--fin-track); overflow: hidden; margin-bottom: 7px; }
.fin-banner-fill { height: 100%; border-radius: 999px; }
.fin-banner-fill.green { background: var(--fin-pos); }
.fin-banner-fill.amber { background: var(--fin-warn); }
.fin-banner-fill.red { background: var(--fin-neg); }
.fin-banner-desc { font-size: 11.5px; color: var(--fin-muted); }
.fin-chip { display: inline-flex; align-items: center; gap: 5px;
  font-size: 11px; font-weight: 600; padding: 2px 8px;
  border-radius: 999px; border: 1px solid var(--fin-border);
  background: var(--fin-surface); color: var(--fin-text-soft); white-space: nowrap; }
.fin-chip.green { background: var(--fin-pos-bg);
  border-color: var(--fin-pos-border); color: var(--fin-pos-text); }
.fin-chip.amber { background: var(--fin-warn-bg);
  border-color: var(--fin-warn-border); color: var(--fin-warn-text); }
.fin-chip.red { background: var(--fin-neg-bg);
  border-color: var(--fin-neg-border); color: var(--fin-neg-text); }
.fin-chip.slate { background: var(--fin-neutral-bg);
  border-color: var(--fin-neutral-border); color: var(--fin-neutral-chip-text); }
.fin-chip.blue { background: var(--fin-info-bg);
  border-color: var(--fin-info-border); color: var(--fin-info-text); }
.fin-legend { display: flex; flex-wrap: wrap; align-items: center;
  gap: 10px; padding: 8px 12px; border-radius: 7px;
  background: var(--fin-panel); border: 1px solid var(--fin-border);
  margin: 6px 0 12px; font-size: 11.5px; color: var(--fin-text-soft); }
.fin-legend-item { display: inline-flex; align-items: center; gap: 6px; }
.fin-dot { width: 7px; height: 7px; border-radius: 50%;
  display: inline-block; }
.fin-dot-good { background: var(--fin-pos); }
.fin-dot-mid { background: var(--fin-warn); }
.fin-dot-bad { background: var(--fin-neg); }
.fin-dot-na { background: var(--fin-faint); }
/* ---- R5.6 Overview: metric card grids ---- */
.fin-grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0,1fr));
  gap: 10px; margin-bottom: 12px; }
.fin-grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0,1fr));
  gap: 10px; margin-bottom: 12px; }
.fin-mc { position: relative; background: var(--fin-panel);
  border: 1px solid var(--fin-border); border-left: 3px solid var(--fin-faint);
  border-radius: 10px; padding: 12px 14px; min-height: 112px;
  display: flex; flex-direction: column; justify-content: space-between;
  transition: background 0.15s ease, border-color 0.15s ease; }
.fin-mc:hover { background: var(--fin-hover); border-color: var(--fin-border-strong); }
.fin-mc-green { border-left-color: var(--fin-pos); }
.fin-mc-amber { border-left-color: var(--fin-warn); }
.fin-mc-red { border-left-color: var(--fin-neg); }
.fin-mc-slate { border-left-color: var(--fin-faint); }
.fin-mc-top { display: flex; align-items: flex-start;
  justify-content: space-between; gap: 8px; margin-bottom: 6px; }
.fin-mc-name { font-size: 12px; font-weight: 600; color: var(--fin-text-soft);
  line-height: 1.3; }
.fin-mc-badge { font-size: 10.5px; font-weight: 600; padding: 1.5px 7px;
  border-radius: 999px; white-space: nowrap; flex-shrink: 0; }
.fin-mc-badge.green { background: var(--fin-pos-bg); color: var(--fin-pos-text);
  border: 1px solid var(--fin-pos-border); }
.fin-mc-badge.amber { background: var(--fin-warn-bg); color: var(--fin-warn-text);
  border: 1px solid var(--fin-warn-border); }
.fin-mc-badge.red { background: var(--fin-neg-bg); color: var(--fin-neg-text);
  border: 1px solid var(--fin-neg-border); }
.fin-mc-badge.slate { background: var(--fin-neutral-bg); color: var(--fin-neutral-chip-text);
  border: 1px solid var(--fin-neutral-border); }
.fin-mc-tag { display: inline-flex; align-items: center; gap: 4px;
  font-size: 9.5px; font-weight: 700; padding: 1px 5px; margin-left: 5px;
  border-radius: 4px; background: var(--fin-warn-tag-bg); color: var(--fin-warn-text);
  border: 1px solid var(--fin-warn-tag-border); }
.fin-mc-val { font-size: 24px; font-weight: 700; color: var(--fin-text-strong);
  line-height: 1.15; margin-bottom: 8px; }
.fin-gauge { position: relative; height: 5px; border-radius: 999px;
  background: var(--fin-track); margin-bottom: 7px; overflow: visible; }
.fin-gauge-zones { display: flex; width: 100%; height: 100%;
  border-radius: 999px; overflow: hidden; opacity: 0.78; }
.fin-gauge-zones span { height: 100%; display: block; }
.gz-g { background: var(--fin-pos-zone); }
.gz-a { background: var(--fin-warn-zone); }
.gz-r { background: var(--fin-neg-zone); }
.fin-gauge-marker { position: absolute; top: 50%;
  transform: translate(-50%, -50%); width: 10px; height: 10px;
  border-radius: 50%; background: var(--fin-gauge-marker-bg); border: 2px solid var(--fin-gauge-marker-border);
  box-shadow: 0 0 0 1px var(--fin-gauge-marker-ring); }
.fin-mc-note { font-size: 11px; color: var(--fin-muted); line-height: 1.35; }
/* ---- R5.6 Overview: FY table / Yahoo strip ---- */
.fin-fy-head { display: flex; flex-wrap: wrap; align-items: center;
  justify-content: space-between; gap: 8px; margin: 10px 0 8px; }
.fin-fy-title { font-size: 13px; font-weight: 700; color: var(--fin-text);
  display: flex; align-items: center; gap: 8px; }
table.fin-fy-table { width: 100%; border-collapse: collapse; min-width: 760px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-variant-numeric: tabular-nums; font-size: 14.5px; }
table.fin-fy-table th { text-align: left; font-size: 11px; font-weight: 600;
  color: var(--fin-muted); padding: 8px 10px; border-bottom: 1px solid var(--fin-border);
  white-space: nowrap;
  font-family: "IBM Plex Sans Thai", "Inter", system-ui, sans-serif; }
table.fin-fy-table td { padding: 10px; font-weight: 700; color: var(--fin-text-strong);
  white-space: nowrap; }
.fin-fy-sub { display: block; font-size: 10px; font-weight: 500;
  color: var(--fin-muted); margin-top: 2px; }
/* ---- R5.6 Overview: Yahoo snapshot grid ---- */
.fin-snap-grid { display: grid; grid-template-columns: repeat(4, minmax(0,1fr));
  gap: 12px; margin-bottom: 10px; }
.fin-snap-card { background: var(--fin-surface); border: 1px solid var(--fin-border);
  border-radius: 7px; padding: 11px 13px; }
.fin-snap-title { font-size: 11.5px; color: var(--fin-muted); margin-bottom: 4px; }
.fin-snap-val { font-size: 21px; font-weight: 700; color: var(--fin-text-strong);
  line-height: 1.2; margin-bottom: 6px; }
.fin-snap-val-range { font-size: 16.5px; margin-bottom: 9px; }
.fin-range-track { position: relative; height: 5px; border-radius: 999px;
  background: var(--fin-rail); margin-bottom: 5px; }
.fin-range-fill { position: absolute; left: 0; top: 0; height: 100%;
  border-radius: 999px; background: linear-gradient(90deg, var(--fin-range-start), var(--fin-pos)); }
.fin-range-dot { position: absolute; top: 50%;
  transform: translate(-50%, -50%); width: 11px; height: 11px;
  border-radius: 50%; background: var(--fin-text-strong); border: 2px solid var(--fin-pos);
  box-shadow: 0 0 0 2px var(--fin-range-dot-ring); }
.fin-range-meta { display: flex; justify-content: space-between;
  font-size: 10.5px; color: var(--fin-muted); }
.fin-sec-strip { display: grid; grid-template-columns: repeat(4, minmax(0,1fr));
  gap: 10px; padding-top: 10px; border-top: 1px dashed var(--fin-border); }
.fin-sec-kpi { display: flex; align-items: baseline; justify-content: space-between;
  gap: 8px; padding: 4px 8px; border-radius: 6px;
  background: var(--fin-surface-tint); }
.fin-sec-kpi-label { font-size: 11.5px; color: var(--fin-muted); white-space: nowrap; }
.fin-sec-kpi-right { text-align: right; }
.fin-sec-kpi-val { font-size: 13.5px; font-weight: 600; color: var(--fin-text); }
.fin-sec-kpi-sub { font-size: 10px; color: var(--fin-muted); margin-left: 5px; }
@media (max-width: 1080px) {
  .fin-snap-grid, .fin-grid-4, .fin-sec-strip {
    grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .fin-grid-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .fin-banners { grid-template-columns: 1fr; }
}
/* ---- R5.7 Data Health page ---- */
.fin-dh-grid { display: grid; grid-template-columns: repeat(4, minmax(0,1fr));
  gap: 10px; margin: 8px 0 12px; }
.fin-dh-card { background: var(--fin-panel); border: 1px solid var(--fin-border);
  border-left: 3px solid var(--fin-accent); border-radius: 10px; padding: 12px 14px; }
.fin-dh-card.fin-dh-good { border-left-color: var(--fin-pos); }
.fin-dh-card.fin-dh-mid { border-left-color: var(--fin-warn); }
.fin-dh-card.fin-dh-bad { border-left-color: var(--fin-neg);
  background: linear-gradient(90deg, var(--fin-neg-grad), var(--fin-panel) 45%); }
.fin-dh-title { font-size: 12px; font-weight: 600; color: var(--fin-muted);
  margin-bottom: 2px; }
.fin-dh-val { font-size: 26px; font-weight: 700; color: var(--fin-text-strong);
  line-height: 1.15; }
.fin-dh-sub { font-size: 10.5px; color: var(--fin-muted); margin-top: 3px; }
.fin-pill { display: inline-block; font-size: 10px; font-weight: 600;
  padding: 1px 7px; border-radius: 999px; white-space: nowrap;
  border: 1px solid var(--fin-border); background: var(--fin-surface); color: var(--fin-text-soft); }
.fin-pill.green { background: var(--fin-pos-bg);
  border-color: var(--fin-pos-border); color: var(--fin-pos-text); }
.fin-pill.red { background: var(--fin-neg-bg);
  border-color: var(--fin-neg-border); color: var(--fin-neg-text); }
.fin-pill.slate { background: var(--fin-neutral-bg);
  border-color: var(--fin-neutral-border); color: var(--fin-neutral-chip-text); }
.fin-pill-block { display: block; margin-top: 3px; }
table.fin-dh-table td { font-size: 11.5px; }
table.fin-dh-table td.fin-dh-flags { text-align: left; max-width: 320px;
  white-space: normal; line-height: 1.4; color: var(--fin-text-soft); }
@media (max-width: 1080px) {
  .fin-dh-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
/* ---- R5.8: theme-variable shell + Streamlit/Baseweb overrides ---- */
html, body, .stApp { background-color: var(--fin-bg); color: var(--fin-text); }
[data-testid="stAppViewContainer"] { background-color: var(--fin-bg); color: var(--fin-text); }
[data-testid="stHeader"] { background-color: transparent; }
[data-testid="stSidebar"] { background-color: var(--fin-panel); }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] label { color: var(--fin-text); }
[data-testid="stMarkdownContainer"] { color: var(--fin-text); }
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3, [data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] h5 { color: var(--fin-text-strong); }
label, [data-testid="stWidgetLabel"] { color: var(--fin-text); }
/* selectbox dropdown popover / menu / option */
[data-baseweb="popover"] > div, [data-baseweb="popover"] ul,
[data-baseweb="menu"], [role="listbox"] {
  background-color: var(--fin-panel) !important;
  color: var(--fin-text) !important;
  border-color: var(--fin-border) !important;
}
[role="option"] { background-color: var(--fin-panel) !important; color: var(--fin-text) !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] {
  background-color: var(--fin-hover) !important; color: var(--fin-text-strong) !important;
}
/* text inputs: placeholder + caret */
input::placeholder, textarea::placeholder { color: var(--fin-muted) !important; }
input, textarea { caret-color: var(--fin-text); }
[data-baseweb="base-input"] input { color: var(--fin-text); }
/* R5.8 Streamlit 1.68 (react-aria DOM): selectbox field / text input / alert */
[data-testid="stSelectbox"] [role="group"] {
  background-color: var(--fin-field-bg) !important;
  border-color: var(--fin-field-border) !important;
  color: var(--fin-text) !important;
}
[data-testid="stSelectbox"] input[role="combobox"] { color: var(--fin-text) !important; }
[data-testid="stMultiSelect"] [role="group"] {
  background-color: var(--fin-input-bg) !important;
  border-color: var(--fin-field-border) !important;
  color: var(--fin-text) !important;
}
[data-testid="stMultiSelect"] input { color: var(--fin-text) !important; }
[data-testid="stTextInputRootElement"] {
  background-color: var(--fin-input-bg) !important;
  border-color: var(--fin-field-border) !important;
}
[data-testid="stTextInputField"] { color: var(--fin-text) !important; }
[data-testid="stAlertContainer"] {
  background-color: var(--fin-panel) !important;
  color: var(--fin-text) !important;
}
[data-testid="stAlertContainer"] * { color: var(--fin-text) !important; }
[data-testid="stAlertContainer"] svg { fill: var(--fin-muted) !important; }
/* primary button (ปุ่มเพิ่ม/โหลด, สร้าง PDF) */
button[kind="primary"], .stButton button[kind="primary"],
.stDownloadButton button[kind="primary"] {
  background-color: var(--fin-accent); border-color: var(--fin-accent);
  color: var(--fin-text-inverse);
}
/* radio / checkbox (Baseweb) */
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label,
[data-baseweb="radio"] label, [data-baseweb="checkbox"] label { color: var(--fin-text); }
/* expander summary + code blocks + tooltip popover */
[data-testid="stExpander"] summary p { color: var(--fin-text); }
code, pre { background-color: var(--fin-surface) !important; color: var(--fin-text) !important; }
[data-testid="stTooltipContent"], [data-baseweb="tooltip"] {
  background-color: var(--fin-panel) !important; color: var(--fin-text) !important;
}
[data-testid="stTooltipContent"] *, [data-baseweb="tooltip"] * { color: var(--fin-text) !important; }
/* st.status widget (โหลด/Refresh) */
[data-testid="stStatusWidget"] { background-color: var(--fin-panel); color: var(--fin-text); }
/* st.dataframe (glide-data-grid) — best-effort --gdg-* override */
[data-testid="stDataFrame"] {
  --gdg-bg-cell: var(--fin-panel);
  --gdg-bg-cell-medium: var(--fin-surface);
  --gdg-bg-header: var(--fin-surface-deep);
  --gdg-bg-header-hovered: var(--fin-hover);
  --gdg-bg-header-has-focus: var(--fin-hover);
  --gdg-text-dark: var(--fin-text);
  --gdg-text-medium: var(--fin-text-soft);
  --gdg-text-light: var(--fin-muted);
  --gdg-text-header: var(--fin-muted);
  --gdg-border-color: var(--fin-border-soft);
  --gdg-horizontal-border-color: var(--fin-border-soft);
  --gdg-accent-color: var(--fin-accent);
  --gdg-accent-light: var(--fin-info-bg);
}
</style>
"""

_FIN_CSS = """
<style>
.fin-table-card {
  background: var(--fin-panel); border: 1px solid var(--fin-border); border-radius: 12px;
  overflow: hidden; margin-bottom: 6px;
}
.fin-table-scroll { overflow-x: auto; }
table.fin-table {
  width: 100%; border-collapse: collapse; font-size: 12px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-variant-numeric: tabular-nums; color: var(--fin-text);
}
table.fin-table thead th {
  background: var(--fin-surface-deep); color: var(--fin-muted); font-weight: 600;
  padding: 8px 10px; border-bottom: 1px solid var(--fin-border);
  text-align: right; white-space: nowrap;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
table.fin-table thead th.fin-label-head {
  position: sticky; left: 0; z-index: 3; text-align: left;
  background: var(--fin-surface-deep); border-right: 1px solid var(--fin-border); min-width: 245px;
  font-family: "IBM Plex Sans Thai", "Inter", system-ui, sans-serif;
}
table.fin-table thead th.fin-cagr-head { color: var(--fin-neutral-text); }
table.fin-table tbody td {
  padding: 7px 10px; border-bottom: 1px solid var(--fin-border-soft);
  text-align: right; white-space: nowrap;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-variant-numeric: tabular-nums;
}
table.fin-table tbody td.fin-label {
  position: sticky; left: 0; z-index: 2; text-align: left;
  background: var(--fin-panel); border-right: 1px solid var(--fin-border);
  font-family: "IBM Plex Sans Thai", "Inter", system-ui, sans-serif;
  font-weight: 500; color: var(--fin-text-table);
}
table.fin-table tbody tr:last-child td { border-bottom: none; }
table.fin-table tbody tr:hover td { background: var(--fin-hover); }
table.fin-table tbody tr:hover td.fin-label { background: var(--fin-hover); }
table.fin-table td.fin-cagr { color: var(--fin-neutral-chip-text); background: var(--fin-surface-tint); }
table.fin-table td.fin-cagr-pos { color: var(--fin-pos-text); }
table.fin-table td.fin-cagr-neg { color: var(--fin-neg-text); }
table.fin-table td.fin-val-pos { color: var(--fin-pos-text); }
table.fin-table td.fin-val-neg { color: var(--fin-neg-text); }
.fin-unit-note {
  font-size: 12px; color: var(--fin-muted); padding: 2px 4px 8px;
  font-family: "IBM Plex Sans Thai", "Inter", system-ui, sans-serif;
}
.fin-chart-note {
  font-size: 11.5px; color: var(--fin-muted); padding: 0 4px 6px;
  font-family: "IBM Plex Sans Thai", "Inter", system-ui, sans-serif;
}
</style>
"""


def _fin_inject_css() -> None:
    st.markdown(_FIN_CSS, unsafe_allow_html=True)


def _fin_cagr_class(text: str) -> str:
    if text in ("-", "", None):
        return "fin-cagr"
    try:
        pct = float(str(text).replace("%", "").replace(",", ""))
    except ValueError:
        return "fin-cagr"
    return "fin-cagr-pos" if pct >= 0 else "fin-cagr-neg"


def _fin_cell_sign_class(text: str) -> str:
    stripped = str(text).replace(",", "").strip()
    if stripped.startswith("-") or stripped.startswith("("):
        return "fin-val-neg"
    try:
        return "fin-val-pos" if float(stripped) >= 0 else "fin-val-neg"
    except ValueError:
        return ""


def _fin_table_html(data: dict, statement_type: str) -> str:
    """HTML table แบบ mockup: sticky คอลัมน์แรก, ตัวเลขชิดขวา, hover, CAGR สี."""
    table = data["table"]
    if not isinstance(table, pd.DataFrame) or table.empty:
        return ""
    df = table.reset_index()
    label_col = df.columns[0]
    sign_rows = {"Investing Cash Flow", "Financing Cash Flow"}
    cagr_cols = {"3Y CAGR", "5Y CAGR"}
    parts: list[str] = ['<div class="fin-table-card"><div class="fin-table-scroll">',
                        '<table class="fin-table"><thead><tr>']
    for column in df.columns:
        if column == label_col:
            parts.append('<th class="fin-label-head">Line Item</th>')
        elif column in cagr_cols:
            parts.append(f'<th class="fin-cagr-head">{column}</th>')
        else:
            parts.append(f"<th>{column}</th>")
    parts.append("</tr></thead><tbody>")
    for _, row in df.iterrows():
        parts.append("<tr>")
        for column in df.columns:
            value = row[column]
            text = "-" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)
            if column == label_col:
                parts.append(f'<td class="fin-label">{text}</td>')
            elif column in cagr_cols:
                cls = _fin_cagr_class(text)
                parts.append(f'<td class="fin-cagr {cls}">{text}</td>')
            elif str(row[label_col]) in sign_rows:
                cls = _fin_cell_sign_class(text) if text not in ("-", "") else ""
                parts.append(f'<td class="{cls}">{text}</td>')
            else:
                parts.append(f"<td>{text}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div></div>")
    return "".join(parts)


def _fin_render_table(data: dict, statement_type: str,
                      empty_message: str, show_warnings: bool = True) -> None:
    if show_warnings:
        for warning in data["warnings"]:
            st.warning(warning)
    if not data["has_data"]:
        st.info(empty_message)
        return
    unit_note = (
        "หน่วย: USD Millions (ยกเว้น Diluted EPS แสดงเป็น USD ต่อหุ้น/ADR)"
        if statement_type == "IS" else "หน่วย: USD Millions"
    )
    st.markdown(f'<div class="fin-unit-note">{unit_note}</div>',
                unsafe_allow_html=True)
    html = _fin_table_html(data, statement_type)
    if html:
        st.markdown(html, unsafe_allow_html=True)


@cache_data_with_db_fingerprint(show_spinner=False)
def _fin_series(ticker: str, statement_type: str, view: str,
                years: int | None = None, quarters: int | None = None) -> dict:
    """Display-only series builder สำหรับกราฟซ้อน (อ่าน DB อย่างเดียว)."""
    stmt = statement_type.upper()
    cutoff = (
        (date.today() - timedelta(days=int(years * 365.25))).isoformat()
        if years else None
    )
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT c.period_end_date, c.period_type, c.statement_type,"
            " c.line_item, c.value_usd, c.duration_days, c.fiscal_year,"
            " c.fiscal_period, c.unit_basis, f.form_type"
            " FROM canonical_financials c"
            " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
            " WHERE c.ticker=? AND c.value_usd IS NOT NULL"
            " AND COALESCE(c.status, 'ACTIVE') != 'SUPERSEDED'",
            (ticker.upper(),),
        ).fetchall()
    finally:
        conn.close()
    split_factors = load_split_factors(ticker)

    def form_ok(row) -> bool:
        form = (row["form_type"] or "").upper().split("/")[0]
        if view == "annual":
            return form in ("10-K", "20-F")
        return form in ("10-Q", "6-K")

    if view == "annual":
        flow = [
            row for row in rows
            if row["statement_type"] in ("IS", "CF") and row["period_type"] == "Y"
            and form_ok(row)
            and (cutoff is None or row["period_end_date"] >= cutoff)
        ]
    else:
        flow = [
            row for row in rows
            if row["statement_type"] in ("IS", "CF") and row["period_type"] == "Q"
            and form_ok(row)
            and 70 <= (row["duration_days"] or 0) <= 110
            and (cutoff is None or row["period_end_date"] >= cutoff)
        ]
    dates = sorted({row["period_end_date"] for row in flow})
    if view == "quarterly" and quarters:
        dates = dates[-quarters:]
    date_set = set(dates)
    bs_rows = [
        row for row in rows
        if row["statement_type"] == "BS" and row["period_type"] == "I"
        and form_ok(row) and row["period_end_date"] in date_set
        and not (view == "quarterly"
                 and str(row["fiscal_period"] or "").strip().upper() == "FY")
    ]
    values: dict[tuple[str, str, str], float] = {}
    for row in flow + bs_rows:
        values[(row["statement_type"], row["line_item"], row["period_end_date"])] = (
            float(row["value_usd"])
        )

    def val(statement: str, item: str, period: str) -> float | None:
        return values.get((statement, item, period))

    frames: dict[str, list | dict] = {"dates": dates}
    if stmt == "IS":
        for label, item in (
            ("Revenue", "revenue"), ("Gross Profit", "gross_profit"),
            ("Operating Income", "operating_income"), ("Net Income", "net_income"),
        ):
            frames[label] = [
                val("IS", item, p) / 1_000_000.0 if val("IS", item, p) is not None else None
                for p in dates
            ]
        frames["Gross Margin %"] = [
            _safe_ratio(val("IS", "gross_profit", p), val("IS", "revenue", p), 100)
            for p in dates
        ]
        frames["Operating Margin %"] = [
            _safe_ratio(val("IS", "operating_income", p), val("IS", "revenue", p), 100)
            for p in dates
        ]
        frames["Net Margin %"] = [
            _safe_ratio(val("IS", "net_income", p), val("IS", "revenue", p), 100)
            for p in dates
        ]
        eps_year = {
            row["period_end_date"]: int(row["fiscal_year"])
            for row in flow
            if row["statement_type"] == "IS" and row["line_item"] == "eps_diluted"
            and row["fiscal_year"] is not None
        }
        frames["Diluted EPS ($)"] = [
            (val("IS", "eps_diluted", p) / split_factors.get(eps_year.get(p, 0), 1.0))
            if val("IS", "eps_diluted", p) is not None else None
            for p in dates
        ]
        frames["Diluted Shares (M)"] = [
            val("IS", "shares_diluted_wa", p) / 1_000_000.0
            if val("IS", "shares_diluted_wa", p) is not None else None
            for p in dates
        ]
    elif stmt == "BS":
        for label, item in (
            ("Total Assets", "total_assets"),
            ("Total Liabilities", "total_liabilities"),
            ("Total Equity", "total_equity"),
        ):
            frames[label] = [
                val("BS", item, p) / 1_000_000.0 if val("BS", item, p) is not None else None
                for p in dates
            ]
        cash = [
            val("BS", "cash_and_equivalents", p) / 1_000_000.0
            if val("BS", "cash_and_equivalents", p) is not None else None
            for p in dates
        ]
        debt = []
        for p in dates:
            short = val("BS", "short_term_debt", p)
            long = val("BS", "long_term_debt", p)
            debt.append((short + long) / 1_000_000.0
                        if short is not None and long is not None else None)
        frames["Cash & Equivalents"] = cash
        frames["Total Debt"] = debt
        frames["Net Debt"] = [
            d - c if d is not None and c is not None else None
            for d, c in zip(debt, cash)
        ]
        current_assets = [
            val("BS", "current_assets", p) / 1_000_000.0
            if val("BS", "current_assets", p) is not None else None
            for p in dates
        ]
        current_liabilities = [
            val("BS", "current_liabilities", p) / 1_000_000.0
            if val("BS", "current_liabilities", p) is not None else None
            for p in dates
        ]
        frames["Current Assets"] = current_assets
        frames["Current Liabilities"] = current_liabilities
        frames["Current Ratio (x)"] = [
            ca / cl if ca is not None and cl not in (None, 0) else None
            for ca, cl in zip(current_assets, current_liabilities)
        ]
    else:  # CF
        for label, item in (
            ("Operating Cash Flow", "ocf"), ("Free Cash Flow", "fcf"),
            ("CapEx", "capex"), ("Investing Cash Flow", "investing_cash_flow"),
            ("Financing Cash Flow", "financing_cash_flow"),
        ):
            frames[label] = [
                val("CF", item, p) / 1_000_000.0 if val("CF", item, p) is not None else None
                for p in dates
            ]
        frames["Real FCF"] = []
        for p in dates:
            fcf_v = val("CF", "fcf", p)
            sbc_v = val("CF", "stock_based_comp", p)
            frames["Real FCF"].append(
                (fcf_v - sbc_v) / 1_000_000.0
                if fcf_v is not None and sbc_v is not None else None
            )
        frames["Dividends Paid"] = [
            val("CF", "dividends_paid", p) / 1_000_000.0
            if val("CF", "dividends_paid", p) is not None else None
            for p in dates
        ]
        frames["Buybacks"] = [
            val("CF", "buybacks", p) / 1_000_000.0
            if val("CF", "buybacks", p) is not None else None
            for p in dates
        ]
    return frames


_FIN_ROW_SPECS = {
    "IS": [
        {
            "title": "แถว 1 — รายได้และกำไร (Income Scale · USD Millions)",
            "subtitle": "ขนาดเงินดอลลาร์ล้วน — ไล่ดูการแปลงยอดขายเป็นกำไรแต่ละขั้น",
            "series": [("Revenue", "blue", "bar", "left"),
                       ("Gross Profit", "teal", "bar", "left"),
                       ("Operating Income", "amber", "bar", "left"),
                       ("Net Income", "emerald", "bar", "left")],
            "secondary": False,
        },
        {
            "title": "แถว 2 — อัตรากำไร (Margins · %)",
            "subtitle": "แยกหน่วย % ออกจาก USD เพื่อให้เห็นเทรนด์ Margin ชัดเจน",
            "series": [("Gross Margin %", "teal", "bar", "left"),
                       ("Operating Margin %", "amber", "bar", "left"),
                       ("Net Margin %", "emerald", "bar", "left")],
            "secondary": False,
        },
        {
            "title": "แถว 3 — ผลตอบแทนต่อหุ้น (Per-Share & Dilution)",
            "subtitle": "เทียบกำไรต่อหุ้นกับจำนวนหุ้นปรับลด (ช่วยเห็นผลของการซื้อหุ้นคืน)",
            "series": [("Diluted EPS ($)", "blue", "bar", "left"),
                       ("Diluted Shares (M)", "purple", "line", "right")],
            "secondary": True,
        },
    ],
    "BS": [
        {
            "title": "แถว 1 — โครงสร้างเงินทุน (Capital Structure · USD Millions)",
            "subtitle": "ใช้แท่งแบบกลุ่มเพื่อรองรับหุ้น Equity ติดลบ (เช่น PM, MCD) โดยแกนไม่เพี้ยน",
            "series": [("Total Assets", "blue", "bar", "left"),
                       ("Total Liabilities", "red", "bar", "left"),
                       ("Total Equity", "emerald", "bar", "left")],
            "secondary": False,
        },
        {
            "title": "แถว 2 — เงินสด vs หนี้สิน (Cash & Debt · USD Millions)",
            "subtitle": "+ ใน Net Debt = หนี้สุทธิ / − = มีเงินสดสุทธิมากกว่าหนี้",
            "series": [("Cash & Equivalents", "emerald", "bar", "left"),
                       ("Total Debt", "amber", "bar", "left"),
                       ("Net Debt", "purple", "bar", "left")],
            "secondary": False,
            "zero_line": True,
        },
        {
            "title": "แถว 3 — สภาพคล่องระยะสั้น (Short-Term Liquidity)",
            "subtitle": "เทียบสินทรัพย์หมุนเวียนกับหนี้สั้น — เส้นประ 1.0x คือจุดคุ้มสภาพคล่อง",
            "series": [("Current Assets", "blue", "bar", "left"),
                       ("Current Liabilities", "red", "bar", "left"),
                       ("Current Ratio (x)", "amber", "line", "right")],
            "secondary": True,
            "ref_line": 1.0,
        },
    ],
    "CF": [
        {
            "title": "แถว 1 — สร้างเงินสด (Cash Generation · USD Millions)",
            "subtitle": "ทุกตัวเป็นบวกเมื่อสร้างเงินสดได้จริง — เปรียบเทียบแนวโน้มได้ตรงไปตรงมา",
            "series": [("Operating Cash Flow", "blue", "bar", "left"),
                       ("Free Cash Flow", "emerald", "bar", "left"),
                       ("Real FCF", "teal", "bar", "left")],
            "secondary": False,
        },
        {
            "title": "แถว 2 — ทิศทางเงิน 3 ก้อน (3-Bucket Direction · USD Millions)",
            "subtitle": "+ = เงินเข้า / − = เงินออก (Financing ติดลบ = จ่ายปันผล/ซื้อหุ้นคืน/คืนหนี้)",
            "series": [("Operating Cash Flow", "blue", "bar", "left"),
                       ("Investing Cash Flow", "purple", "bar", "left"),
                       ("Financing Cash Flow", "red", "bar", "left")],
            "secondary": False,
            "zero_line": True,
        },
        {
            "title": "แถว 3 — การใช้เงิน (Capital Allocation · USD Millions)",
            "subtitle": "ยอดจ่ายจริงทุกแท่งเป็นบวก — ดูเส้นเขียว FCF ว่าครอบคลุมหรือไม่",
            "series": [("CapEx", "amber", "bar", "left"),
                       ("Dividends Paid", "cyan", "bar", "left"),
                       ("Buybacks", "pink", "bar", "left"),
                       ("Free Cash Flow", "emerald", "line", "left")],
            "secondary": False,
        },
    ],
}


def _fin_stacked_charts(frames: dict, statement_type: str, chart_type: str,
                        row_count: int, view: str) -> None:
    _t = _pt()
    specs = _FIN_ROW_SPECS[statement_type][:row_count]
    dates = list(frames.get("dates") or [])
    if not dates:
        return
    specs = [
        spec for spec in specs
        if any(any(v is not None for v in (frames.get(name) or []))
               for name, _c, _k, _a in spec["series"])
    ]
    if not specs:
        return
    fig = make_subplots(
        rows=len(specs), cols=1, shared_xaxes=True,
        vertical_spacing=0.07,
        specs=[[{"secondary_y": spec.get("secondary", False)}] for spec in specs],
        row_heights=[225 if spec.get("secondary") else 215 for spec in specs],
    )
    for idx, spec in enumerate(specs, start=1):
        for name, color, kind, axis in spec["series"]:
            y_values = [v if v is not None else None for v in (frames.get(name) or [])]
            if len(y_values) != len(dates):
                continue
            as_line = chart_type == "กราฟเส้น" or kind == "line"
            if as_line:
                fig.add_trace(
                    go.Scatter(
                        x=dates, y=y_values, name=name, mode="lines+markers",
                        line={"color": _FIN_C[color], "width": 2.5},
                        marker={"size": 5}, connectgaps=False,
                    ),
                    row=idx, col=1, secondary_y=(axis == "right"),
                )
            else:
                fig.add_trace(
                    go.Bar(
                        x=dates, y=y_values, name=name,
                        marker_color=_FIN_C[color],
                    ),
                    row=idx, col=1, secondary_y=(axis == "right"),
                )
        if spec.get("zero_line"):
            fig.update_yaxes(
                zeroline=True, zerolinecolor=_t["stack-zero"],
                zerolinewidth=1.2, row=idx, col=1,
            )
        if spec.get("ref_line") is not None:
            fig.add_hline(
                y=spec["ref_line"], line_dash="5 4",
                line_color=_FIN_C["amber"], line_width=1.2, opacity=0.65,
                row=idx, col=1, secondary_y=True,
                annotation_text="1.0x",
                annotation_font={"size": 10, "color": _FIN_C["amber"]},
                annotation_position="top left",
            )
    x_tick = dict(
        tickfont={"size": 10, "color": _t["muted"], "family": _FIN_MONO},
        gridcolor=_t["stack-grid"], gridwidth=1,
        zerolinecolor=_t["stack-zero-soft"],
        linecolor=_t["border"],
    )
    fig.update_xaxes(**x_tick)
    if view == "quarterly":
        fig.update_xaxes(tickformat="%Y-%m-%d", tickangle=30, tickfont={"size": 9,
                        "color": _t["muted"], "family": _FIN_MONO})
    fig.update_yaxes(
        gridcolor=_t["stack-grid"], gridwidth=1,
        zerolinecolor=_t["stack-zero-soft"],
        tickfont={"size": 10, "color": _t["muted"], "family": _FIN_MONO},
        linecolor=_t["border"],
    )
    fig.update_layout(
        paper_bgcolor=_t["panel"], plot_bgcolor=_t["panel"],
        font={"family": _FIN_FONT, "color": _t["text"], "size": 12},
        hovermode="x unified",
        hoverlabel={"bgcolor": _t["bg"], "bordercolor": _t["border-strong"],
                    "font": {"color": _t["text"], "size": 12}},
        barmode="group",
        legend={
            "orientation": "h", "yanchor": "bottom", "y": 1.02,
            "xanchor": "right", "x": 1, "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11, "color": _t["legend-text"]},
        },
        height=215 * len(specs) + 90,
        margin={"l": 52, "r": 52, "t": 46, "b": 40},
    )
    st.plotly_chart(
        fig, use_container_width=True, theme=None,
        config={"displayModeBar": False},
    )
    for spec in specs:
        st.markdown(
            f'<div class="fin-chart-note">{spec["title"]} — '
            f'{spec["subtitle"]}</div>', unsafe_allow_html=True,
        )


def render_statement_pair(ticker: str, statement_type: str, title: str,
                          chart_type: str, earnings: dict | None = None,
                          snapshot: dict | None = None) -> None:
    st.markdown(f"#### • {title}")
    _fin_inject_css()

    # Control bar แถวเดียว (mockup): งบรายปี/ไตรมาส · ช่วงเวลา · ประเภทกราฟ · โครงสร้าง
    col_view, col_range, col_chart, col_rows = st.columns([1.5, 1.0, 1.0, 1.2])
    with col_view:
        view_label = st.radio(
            "งบ", ["งบรายปี (Annual)", "งบรายไตรมาส (Quarterly)"],
            horizontal=True, key=f"fin_view_{statement_type}",
            label_visibility="collapsed",
        )
    view = "annual" if str(view_label).startswith("งบรายปี") else "quarterly"
    with col_range:
        range_label = st.selectbox(
            "ช่วงเวลา",
            ANNUAL_OPTIONS if view == "annual" else QUARTER_OPTIONS,
            index=(ANNUAL_OPTIONS if view == "annual" else QUARTER_OPTIONS).index(
                "10 ปี" if view == "annual" else "ทั้งหมด"
            ),
            key=f"fin_range_{statement_type}",
            on_change=_sync_fin_range,
            args=(f"fin_range_{statement_type}",),
        )
    with col_chart:
        widget_key = f"chart_type_fin_{statement_type}"
        st.session_state.setdefault(widget_key, "กราฟแท่ง")
        chart_type = st.selectbox(
            "ประเภทกราฟ",
            options=["กราฟแท่ง", "กราฟเส้น"],
            index=0,
            key=widget_key,
            on_change=_sync_financial_chart_type,
            args=(widget_key,),
        )
    with col_rows:
        rows_label = st.radio(
            "โครงสร้างกราฟ", ["3 แถว (แนะนำ)", "2 แถว (กระชับ)"],
            horizontal=True, key=f"fin_rows_{statement_type}",
            label_visibility="collapsed",
        )
    row_count = 3 if str(rows_label).startswith("3") else 2

    if view == "annual":
        annual_years = ANNUAL_YEARS[range_label]
        annual = load_statement(ticker, statement_type, "annual", years=annual_years)
        if isinstance(annual.get("table"), pd.DataFrame):
            df = _coalesce_duplicate_columns(annual["table"])
            df = df.loc[:, ~df.columns.duplicated(keep="last")]
            annual["table"] = df
        _fin_render_table(annual, statement_type, "ไม่พบงบรายปีในช่วงเวลาที่เลือก")
        if annual["has_data"]:
            # R5.7: แจ้งเมื่อปีจริงใน XBRL น้อยกว่าช่วงที่เลือก (เช่น ARCC 6 ปี)
            _date_cols = [
                str(column) for column in annual["table"].columns
                if re.match(r"^\d{4}-\d{2}-\d{2}", str(column))
            ]
            _years_covered = sorted({column[:4] for column in _date_cols})
            if _years_covered and annual_years and len(_years_covered) < annual_years:
                st.caption(
                    f"มีข้อมูล XBRL จริง {len(_years_covered)} ปี "
                    f"({_years_covered[0]}–{_years_covered[-1]}) — "
                    f"น้อยกว่าช่วงที่เลือก ({annual_years} ปี)"
                )
            frames = _fin_series(ticker, statement_type, "annual", years=annual_years)
            _fin_stacked_charts(frames, statement_type, chart_type, row_count, "annual")
        # 3-tier layout: main table -> primary chart(s) -> supplemental/bridge tables.
        if statement_type == "IS":
            render_net_income_bridge(ticker, view="annual", years=annual_years)
            render_supplemental_non_gaap(ticker, view="annual", years=annual_years)
        elif statement_type == "BS":
            render_balance_sheet_supplemental(ticker, view="annual", years=annual_years)
        elif statement_type == "CF":
            render_cash_flow_supplemental(ticker, view="annual", years=annual_years)
    else:
        quarter_count = QUARTER_COUNTS[range_label]
        st.caption("Unaudited (10-Q / 6-K)")
        quarterly = load_statement(ticker, statement_type, "quarterly",
                                   quarters=quarter_count)
        if isinstance(quarterly.get("table"), pd.DataFrame):
            df = _coalesce_duplicate_columns(quarterly["table"])
            df = df.loc[:, ~df.columns.duplicated(keep="last")]
            quarterly["table"] = df
        if not quarterly["has_data"]:
            st.info(_no_quarter_note(ticker, title))
        else:
            if any("(6-K*)" in column for column in quarterly["table"].columns):
                st.info(_sixk_note(ticker))
            _fin_render_table(quarterly, statement_type,
                              "ไม่พบงบรายไตรมาสในช่วงเวลาที่เลือก",
                              show_warnings=False)
            frames = _fin_series(ticker, statement_type, "quarterly",
                                 quarters=quarter_count)
            _fin_stacked_charts(frames, statement_type, chart_type, row_count, "quarterly")
            # 3-tier layout (quarterly): main table -> charts -> supplemental/bridge.
            if statement_type == "IS":
                render_net_income_bridge(ticker, view="quarterly",
                                         quarters=quarter_count)
                render_supplemental_non_gaap(ticker, view="quarterly",
                                             quarters=quarter_count)
            elif statement_type == "BS":
                render_balance_sheet_supplemental(ticker, view="quarterly",
                                                  quarters=quarter_count)
            elif statement_type == "CF":
                render_cash_flow_supplemental(ticker, view="quarterly",
                                              quarters=quarter_count)
    st.divider()


def format_enterprise_value(value: float | None, currency: str = "USD") -> str:
    if value is None:
        return "N/A"
    try:
        if math.isnan(float(value)):
            return "N/A"
    except (TypeError, ValueError):
        return "N/A"
    symbols = {
        "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "CNY": "CN¥",
        "TWD": "NT$", "NOK": "kr ", "CAD": "C$", "AUD": "A$",
        "CHF": "CHF ", "SGD": "S$",
    }
    symbol = symbols.get(str(currency or "USD").upper(),
                         f"{str(currency or '').upper()} ")
    if abs(value) >= 1_000_000_000_000:
        return f"{symbol}{value / 1_000_000_000_000:,.2f}T"
    if abs(value) >= 1_000_000_000:
        return f"{symbol}{value / 1_000_000_000:,.2f}B"
    if abs(value) >= 1_000_000:
        return f"{symbol}{value / 1_000_000:,.2f}M"
    return f"{symbol}{value:,.2f}"


SENSITIVITY_DISCOUNT_OFFSETS = (-1.0, -0.5, 0.0, 0.5, 1.0)
SENSITIVITY_GROWTH_OFFSETS = (-4.0, -2.0, 0.0, 2.0, 4.0)


def _sensitivity_label(offset: float) -> str:
    if offset == 0:
        return "Base"
    return f"{offset:+.1f}%"


def build_dcf_sensitivity_matrix(valuation: dict, growth_pct: float,
                                 terminal_pct: float, discount_pct: float,
                                 years: int) -> pd.DataFrame | None:
    assumptions = valuation.get("dcf_assumptions") or {}
    fcf = assumptions.get("fcf_ttm")
    net_debt = assumptions.get("net_debt")
    shares = assumptions.get("shares")
    if (normalize_capital_model(valuation.get("capital_model")) not in {"asset_light", "asset_heavy"}
            or fcf is None or fcf <= 0 or shares is None or shares <= 0):
        return None

    growth_labels = [_sensitivity_label(offset) for offset in SENSITIVITY_GROWTH_OFFSETS]
    discount_labels = [_sensitivity_label(offset) for offset in SENSITIVITY_DISCOUNT_OFFSETS]
    matrix: list[list[float | None]] = []
    for discount_offset in SENSITIVITY_DISCOUNT_OFFSETS:
        discount = min(max(float(discount_pct) + discount_offset, 1.0), 25.0) / 100.0
        row: list[float | None] = []
        for growth_offset in SENSITIVITY_GROWTH_OFFSETS:
            growth = min(max(float(growth_pct) + growth_offset, 0.0), 50.0) / 100.0
            value, _reason = dcf_value_per_share(
                fcf=fcf,
                net_debt=net_debt,
                shares=shares,
                growth=growth,
                terminal_growth=float(terminal_pct) / 100.0,
                discount=discount,
                years=int(years),
            )
            row.append(value)
        matrix.append(row)
    return pd.DataFrame(matrix, index=discount_labels, columns=growth_labels)


def render_dcf_sensitivity(valuation: dict, growth_pct: float,
                           terminal_pct: float, discount_pct: float,
                           years: int) -> None:
    st.markdown("#### DCF Sensitivity Matrix")
    assumptions = valuation.get("dcf_assumptions") or {}
    fcf = assumptions.get("fcf_ttm") or valuation.get("effective_fcf_ttm")
    sim = simulate_dcf_scales(
        fcf, assumptions.get("net_debt", valuation.get("net_debt")),
        assumptions.get("shares", valuation.get("shares")),
        valuation.get("price"),
    )
    rows = sim.get("matrix") or []
    if not rows or all(value is None for row in rows for value in row):
        st.info(
            "ไม่สามารถสร้าง DCF Sensitivity Matrix ได้: FCF <= 0 หรือข้อมูล FCF/หุ้นไม่ครบ"
        )
        return
    price = valuation.get("price")
    frame = pd.DataFrame(
        rows,
        index=[f"Discount Rate {value:.0f}%" for value in sim["discount_axis_pct"]],
        columns=[f"DCF Growth {value:.0f}%" for value in sim["growth_axis_pct"]],
    )
    frame.index.name = "Discount Rate (แนวตั้ง)"
    frame.columns.name = "DCF Growth (แนวนอน)"

    # R5.7: Sensitivity → HTML table (สีเขียว = สูงกว่า Close Price)
    _sens_parts = [
        '<div class="fin-table-card"><div class="fin-table-scroll">',
        '<table class="fin-table fin-dh-table"><thead><tr>',
        '<th class="fin-label-head">Discount Rate \\ DCF Growth</th>',
    ]
    for _column in frame.columns:
        _sens_parts.append(f"<th>{_column}</th>")
    _sens_parts.append("</tr></thead><tbody>")
    for _row_label, _row_vals in frame.iterrows():
        _sens_parts.append(f'<tr><td class="fin-label">{_row_label}</td>')
        for _value in _row_vals:
            if _value is None or (isinstance(_value, float) and math.isnan(_value)):
                _sens_parts.append("<td>N/A</td>")
            else:
                _cls = "fin-val-pos" if price is not None and _value > price else ""
                _sens_parts.append(
                    f'<td class="{_cls}">{_value:,.2f}</td>'
                )
        _sens_parts.append("</tr>")
    _sens_parts.append("</tbody></table></div></div>")
    st.markdown("".join(_sens_parts), unsafe_allow_html=True)
    st.caption(
        "แกนนอน = DCF Growth 5%–15% · แกนตั้ง = Discount Rate 8%–12% · "
        "สีเขียว = มูลค่าสูงกว่า Close Price"
    )


# ---------------------------------------------------------------------------
# R5.6: Overview health-dashboard (mockup design) — display-only rules
# ---------------------------------------------------------------------------
# ทิศทาง: "low_good" = ยิ่งต่ำยิ่งดี, "high_good" = ยิ่งสูงยิ่งดี,
# "inverted" = กลับด้าน (high_good แบบกลับ), "info" = ไม่ให้เกรด
# gauge: (lo, hi, zone_colors, zone_widths) สเกลสำหรับแถบวัด; None = ไม่มีแถบ
_OVERVIEW_HEALTH_RULES: dict[str, dict] = {
    "trailing_pe":   {"kind": "low_good", "good": 18.0, "warn": 25.0,
                      "gauge": (0, 50, ("gz-g", "gz-a", "gz-r"), (35, 25, 40)),
                      "note": "< 18x ถูก · 18–25x กลาง · > 25x แพง",
                      "badge": {"good": "ถูก", "mid": "ปานกลาง", "bad": "แพง"}},
    "ev_to_ebitda":  {"kind": "low_good", "good": 12.0, "warn": 18.0,
                      "gauge": (0, 35, ("gz-g", "gz-a", "gz-r"), (35, 25, 40)),
                      "note": "< 12x ถูก · 12–18x กลาง · > 18x แพง",
                      "badge": {"good": "ถูก", "mid": "ปานกลาง", "bad": "แพง"}},
    "ps_ratio":      {"kind": "low_good", "good": 3.0, "warn": 6.0,
                      "gauge": (0, 12, ("gz-g", "gz-a", "gz-r"), (30, 30, 40)),
                      "note": "< 3x ถูก · 3–6x กลาง · > 6x แพง (ดูคู่ Margin)",
                      "badge": {"good": "ถูก", "mid": "ปานกลาง", "bad": "แพง"}},
    "p_fcf":         {"kind": "low_good", "good": 18.0, "warn": 25.0,
                      "gauge": (0, 50, ("gz-g", "gz-a", "gz-r"), (35, 25, 40)),
                      "note": "< 18x ถูก · 18–25x กลาง · > 25x แพง",
                      "badge": {"good": "ถูก", "mid": "ปานกลาง", "bad": "แพง"}},
    "pb_ratio":      {"kind": "buyback_context",
                      "gauge": (0, 50, ("gz-g", "gz-a", "gz-r"), (25, 45, 30)),
                      "note": "Buyback / Asset-Light กดส่วนทุนให้บาง — ดูบริบท",
                      "badge": {"good": "ดูบริบท", "mid": "ดูบริบท", "bad": "ดูบริบท"}},
    "fcf_yield_pct": {"kind": "inverted", "good": 5.0, "warn": 3.0,
                      "gauge": (0, 10, ("gz-r", "gz-a", "gz-g"), (35, 30, 35)),
                      "note": "> 5% สูง (ถูก) · 3–5% กลาง · < 3% ต่ำ (ตึง)",
                      "badge": {"good": "สูง (ถูก)", "mid": "กลาง", "bad": "ต่ำ (ตึง)"}},
    "roic_pct":      {"kind": "high_good", "good": 15.0, "warn": 8.0,
                      "gauge": (0, 30, ("gz-r", "gz-a", "gz-g"), (20, 25, 55)),
                      "note": "> 15% ดีเยี่ยม · 8–15% พอใช้ · < 8% อ่อน",
                      "badge": {"good": "ดีเยี่ยม", "mid": "พอใช้", "bad": "อ่อน"}},
    "roe_pct":       {"kind": "high_good", "good": 20.0, "warn": 10.0,
                      "gauge": (0, 40, ("gz-r", "gz-a", "gz-g"), (20, 25, 55)),
                      "note": "> 20% ดีเยี่ยม · 10–20% พอใช้ · < 10% อ่อน",
                      "badge": {"good": "ดีเยี่ยม", "mid": "พอใช้", "bad": "อ่อน"}},
    "fcf_margin_pct": {"kind": "high_good", "good": 15.0, "warn": 8.0,
                      "gauge": (0, 30, ("gz-r", "gz-a", "gz-g"), (20, 25, 55)),
                      "note": "> 15% ดีเยี่ยม · 8–15% พอใช้ · < 8% อ่อน",
                      "badge": {"good": "ดีเยี่ยม", "mid": "พอใช้", "bad": "อ่อน"}},
    "de_ratio":      {"kind": "low_good", "good": 1.0, "warn": 2.0,
                      "gauge": (0, 3, ("gz-g", "gz-a", "gz-r"), (40, 30, 30)),
                      "note": "< 1.0x แข็งแกร่ง · 1.0–2.0x กลาง · > 2.0x ภาระสูง",
                      "badge": {"good": "แข็งแกร่ง", "mid": "ปานกลาง", "bad": "ภาระสูง"}},
    "roiic_3y_pct":  {"kind": "high_good", "good": 15.0, "warn": 8.0,
                      "gauge": (0, 40, ("gz-r", "gz-a", "gz-g"), (20, 25, 55)),
                      "note": "> 15% สูง · 8–15% พอใช้ · < 8% อ่อน — เช็กขนาด ΔIC ประกอบ",
                      "badge": {"good": "สูงมาก", "mid": "พอใช้", "bad": "อ่อน"}},
    "roiic_5y_pct":  {"kind": "high_good", "good": 15.0, "warn": 8.0,
                      "gauge": (0, 40, ("gz-r", "gz-a", "gz-g"), (20, 25, 55)),
                      "note": "> 15% สูง · 8–15% พอใช้ · < 8% อ่อน — เช็กขนาด ΔIC ประกอบ",
                      "badge": {"good": "สูงมาก", "mid": "พอใช้", "bad": "อ่อน"}},
    "ccc_days":      {"kind": "low_good", "good": 30.0, "warn": 75.0,
                      "gauge": (-80, 90, ("gz-g", "gz-a", "gz-r"), (45, 30, 25)),
                      "note": "< 30 วันดี (ติดลบ = เยี่ยม) · 30–75 กลาง · > 75 ช้า",
                      "badge": {"good": "ดีเยี่ยม", "mid": "กลาง", "bad": "หมุนช้า"}},
    "sbc_pct_revenue": {"kind": "low_good", "good": 2.0, "warn": 5.0,
                      "gauge": (0, 10, ("gz-g", "gz-a", "gz-r"), (35, 35, 30)),
                      "note": "< 2% เจือจางต่ำ · 2–5% ปานกลาง · > 5% สูง",
                      "badge": {"good": "เจือจางต่ำ", "mid": "ปานกลาง", "bad": "สูง"}},
    "dividend_yield_pct": {"kind": "info", "gauge": None,
                      "note": "ไม่ให้เกรด — ใช้เปรียบเทียบเฉพาะหุ้นสายปันผล",
                      "badge": {"good": "ข้อมูลบริบท", "mid": "ข้อมูลบริบท",
                                "bad": "ข้อมูลบริบท"}},
    "enterprise_value": {"kind": "info", "gauge": None,
                      "note": "ไม่ให้เกรด — ใช้ดูขนาดกิจการและเป็นตัวตั้ง EV/EBITDA",
                      "badge": {"good": "ข้อมูลขนาด", "mid": "ข้อมูลขนาด",
                                "bad": "ข้อมูลขนาด"}},
}

_OVERVIEW_GROUPS: list[dict] = [
    {
        "title": "กลุ่ม 1 — ความถูก–แพง (Valuation Multiples)",
        "grid": "fin-grid-3", "summary_kind": "valuation",
        "items": [
            ("Trailing P/E", "trailing_pe", "ratio"),
            ("EV/EBITDA", "ev_to_ebitda", "ratio"),
            ("P/S", "ps_ratio", "ratio"),
            ("P/FCF", "p_fcf", "ratio"),
            ("P/B", "pb_ratio", "ratio"),
            ("FCF Yield (%)", "fcf_yield_pct", "percent"),
        ],
    },
    {
        "title": "กลุ่ม 2 — คุณภาพและฐานะการเงิน (Quality & Balance Sheet)",
        "grid": "fin-grid-3", "summary_kind": "quality",
        "items": [
            ("ROIC (%)", "roic_pct", "percent"),
            ("ROE (%)", "roe_pct", "percent"),
            ("FCF Margin (%)", "fcf_margin_pct", "percent"),
            ("D/E Ratio", "de_ratio", "ratio"),
            ("ROIIC 3Y (%)", "roiic_3y_pct", "percent"),
            ("ROIIC 5Y (%)", "roiic_5y_pct", "percent"),
        ],
    },
    {
        "title": "กลุ่ม 3 — ประสิทธิภาพเงินทุน & ข้อมูลบริบท (Efficiency & Context)",
        "grid": "fin-grid-4", "summary_kind": "info",
        "items": [
            ("Cash Conversion Cycle (วัน)", "ccc_days", "raw"),
            ("SBC % of Revenue", "sbc_pct_revenue", "percent"),
            ("Dividend Yield (%)", "dividend_yield_pct", "percent"),
            ("Enterprise Value", "enterprise_value", "ev"),
        ],
    },
]

_ROIIC_FLAG_CAPTIONS = {
    "ROIIC_DELTA_IC_TOO_SMALL": "ΔIC < 5% ของฐานลงทุน — งดให้เกรด (ป้องกันตัวเลขหลอกตาจากการหารฐานเล็ก)",
    "ROIIC_NONPOSITIVE_IC_START": "ฐานลงทุนเริ่มต้น ≤ 0 — งดให้เกรด (N/A)",
    "ROIIC_NEGATIVE_DELTA_IC": "ΔIC ≤ 0 — งดคำนวณ",
}


def _overview_metric_level(key: str, value: float | None,
                           negative_equity: bool,
                           flag: str | None) -> tuple[str, str]:
    """คืน (level, note) — level ∈ {good, mid, bad, info, na}."""
    rule = _OVERVIEW_HEALTH_RULES.get(key, {})
    kind = rule.get("kind")
    if key in ("pb_ratio", "roe_pct", "de_ratio") and negative_equity:
        return ("na", "Negative Equity — quarantined (N/A) ไม่ให้เกรด")
    if kind == "info":
        return ("info", "ไม่ให้เกรด (ข้อมูลบริบท / ขนาด)")
    if value is None:
        if flag:
            return ("na", _ROIIC_FLAG_CAPTIONS.get(
                str(flag), f"Guard: {flag}"))
        return ("na", "ไม่มีข้อมูล — ไม่ให้เกรด")
    if flag:
        return ("na", _ROIIC_FLAG_CAPTIONS.get(
            str(flag), f"Guard: {flag}"))
    if kind == "buyback_context":
        return ("mid", "ซื้อหุ้นคืน/Asset-Light กดส่วนทุนให้บาง — ดูบริบท ไม่ฟันธง")
    good, warn = rule.get("good"), rule.get("warn")
    if good is None or warn is None:
        return ("info", "ไม่ให้เกรด")
    if kind in ("high_good",):
        if value >= good:
            return ("good", rule.get("note", ""))
        if value >= warn:
            return ("mid", rule.get("note", ""))
        return ("bad", rule.get("note", ""))
    if kind in ("low_good", "inverted"):
        if kind == "low_good":
            if value <= good:
                return ("good", rule.get("note", ""))
            if value <= warn:
                return ("mid", rule.get("note", ""))
            return ("bad", rule.get("note", ""))
        # inverted (fcf_yield): ยิ่งสูงยิ่งดี — good/warn เป็นขอบเขตแบบ inverted
        if value >= good:
            return ("good", rule.get("note", ""))
        if value >= warn:
            return ("mid", rule.get("note", ""))
        return ("bad", rule.get("note", ""))
    return ("info", "")


def _overview_gauge_html(key: str, value: float | None, level: str) -> str:
    rule = _OVERVIEW_HEALTH_RULES.get(key, {})
    spec = rule.get("gauge")
    if spec is None or value is None or level == "na":
        return ""
    lo, hi, zones, widths = spec
    marker = min(max((float(value) - lo) / (hi - lo) * 100.0, 2.0), 98.0)
    spans = "".join(
        f'<span class="{zone}" style="width:{width}%"></span>'
        for zone, width in zip(zones, widths)
    )
    return (
        f'<div class="fin-gauge"><div class="fin-gauge-zones">{spans}</div>'
        f'<div class="fin-gauge-marker" style="left:{marker:.1f}%"></div></div>'
    )


_LEVEL_BADGE_CLS = {"good": "green", "mid": "amber", "bad": "red",
                    "info": "slate", "na": "slate"}


def _overview_card_html(label: str, key: str, value: float | None,
                        level: str, note: str, badge: str,
                        formatted: str, flag: str | None = None) -> str:
    cls = _LEVEL_BADGE_CLS[level]
    special = ""
    if flag:
        special = '<span class="fin-mc-tag">Guard</span>'
    if level == "na" and flag is None and value is not None:
        special = ""
    gauge = _overview_gauge_html(key, value, level)
    return (
        f'<div class="fin-mc fin-mc-{cls}">'
        f'<div class="fin-mc-top"><div class="fin-mc-name">{label}</div>'
        f'<span class="fin-mc-badge {cls}">{badge}{special}</span></div>'
        f'<div class="fin-mc-val tabular">{formatted}</div>'
        f'<div>{gauge}<div class="fin-mc-note">{note}</div></div>'
        f'</div>'
    )


def _overview_format_value(key: str, value: float | None,
                           valuation: dict) -> str:
    if key == "enterprise_value":
        return format_enterprise_value(valuation.get("enterprise_value"))
    if key == "ccc_days":
        return f"{value:,.2f}" if value is not None else "N/A"
    if key == "dividend_yield_pct":
        return format_metric(value, "percent")
    if key == "sbc_pct_revenue":
        return f"{value:,.2f}%" if value is not None else "N/A"
    kind = "ratio"
    for _label, _key, _kind in (
            item for group in _OVERVIEW_GROUPS for item in group["items"]):
        if _key == key:
            kind = _kind
            break
    return format_metric(value, kind)


def _overview_banner_html(title: str, score: float | None, verdict: str,
                          desc: str) -> str:
    if score is None:
        cls, chip_cls, chip, bar = "slate", "slate", "N/A — ไม่ให้คะแนน", 0
    elif score >= 70:
        cls, chip_cls, chip, bar = "green", "green", "ดี / ถูก", min(100.0, score)
    elif score >= 40:
        cls, chip_cls, chip, bar = "amber", "amber", "ปานกลาง / ดูบริบท", min(100.0, score)
    else:
        cls, chip_cls, chip, bar = "red", "red", "แพง / อ่อน", max(0.0, score)
    score_text = f"{score:.0f}%" if score is not None else "N/A"
    return (
        f'<div class="fin-banner fin-banner-{cls}">'
        f'<div class="fin-banner-top"><div class="fin-banner-label">'
        f'<span class="fin-banner-name">{title}</span>'
        f'<span class="fin-chip {chip_cls}">{chip}</span></div>'
        f'<span class="fin-banner-score {cls} tabular">{score_text}</span></div>'
        f'<div class="fin-banner-track"><div class="fin-banner-fill {cls}" '
        f'style="width:{bar:.1f}%"></div></div>'
        f'<div class="fin-banner-desc">{desc}</div></div>'
    )


def render_multiples_overview(ticker: str, valuation: dict | None = None) -> None:
    """Overview ratios/quality cards moved out of the Valuation Engine tab."""
    if valuation is None:
        valuation = cached_default_valuation(ticker)
    if valuation is None:
        return
    status_map = load_metric_status_map(ticker)
    quality_badges = load_data_quality_badges(ticker)
    negative_equity = any(str(b).startswith("Negative Equity") for b in quality_badges)
    try:
        _remark_conn = get_connection()
        try:
            adr_ttm_remark = ingestor.ttm_source_remark(_remark_conn, ticker)
        finally:
            _remark_conn.close()
    except Exception:
        adr_ttm_remark = None
    if not adr_ttm_remark:
        for _entry in status_map.values():
            if _entry.get("remark"):
                adr_ttm_remark = _entry.get("remark")
                break
    # ------------------------------------------- Zone 2: multiples/quality
    st.markdown("### ภาพรวมหุ้น (Overview) — Valuation Multiples & Quality Ratios")

    def _fill_metric_columns(columns, cards, card_definitions=None):
        """Fill a 5-column grid row uniformly; trailing slots stay empty."""
        card_definitions = card_definitions or {}
        for index, column in enumerate(columns):
            if index >= len(cards):
                column.empty()
                continue
            card = cards[index]
            label = card[0]
            text = card[1]
            custom_help = card[2] if len(card) > 2 else None
            caption_text = card[3] if len(card) > 3 else None
            if custom_help is None:
                custom_help = card_definitions.get(label, {}).get("formula", "")
            column.metric(label, text, help=custom_help)
            if caption_text:
                column.caption(caption_text)

    definitions = get_ratio_definitions(valuation.get("capital_model"))
    quality_score_value = valuation.get("quality_score_pct")
    valuation_score_value = valuation.get("valuation_score_pct")
    # R5.6: Health banners + legend (สีตามคะแนนจริง — แพง/อ่อน = แดง)
    _quality_desc = (
        "ROIC · ROE · FCF Margin · D/E · CCC เทียบเกณฑ์มาตรฐาน"
        if quality_score_value is not None
        else "คะแนนคุณภาพไม่พร้อม — แสดงเฉพาะตัวเลขดิบ"
    )
    _val_desc = (
        "ตัวคูณ TTM เทียบเกณฑ์มาตรฐาน — P/E, EV/EBITDA, P/S, P/FCF"
        if valuation_score_value is not None
        else "คะแนน Valuation ไม่พร้อม — แสดงเฉพาะตัวเลขดิบ"
    )
    _banner_html = (
        _overview_banner_html("Quality Score", quality_score_value,
                              str(valuation.get("quality_verdict") or ""),
                              _quality_desc)
        + _overview_banner_html("Valuation Score", valuation_score_value,
                                str(valuation.get("valuation_verdict") or ""),
                                _val_desc)
    )
    st.markdown(f'<div class="fin-banners">{_banner_html}</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="fin-legend">'
        '<span class="fin-legend-item"><span class="fin-dot fin-dot-good"></span>'
        'ดี / ถูก</span>'
        '<span class="fin-legend-item"><span class="fin-dot fin-dot-mid"></span>'
        'ปานกลาง / ต้องดูบริบท</span>'
        '<span class="fin-legend-item"><span class="fin-dot fin-dot-bad"></span>'
        'แพง / เสี่ยง</span>'
        '<span class="fin-legend-item"><span class="fin-dot fin-dot-na"></span>'
        'ข้อมูลบริบท / N/A (ไม่ให้เกรด)</span>'
        '<span style="margin-left:auto;color:var(--fin-text-dim);">'
        'เกณฑ์มาตรฐานหุ้นใหญ่ — ปรับตาม Sector ได้ภายหลัง</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("**[SEC EDGAR]**")
    st.markdown("**TTM Valuation (12M Rolling)**")
    st.caption(
        "ตัวคูณ TTM ใช้เฉพาะงบ 12 เดือนล่าสุดที่ครบจริง (QUARTERS/HALVES) — "
        "หาก metric เป็น FY_PROXY/DEGRADED จะแสดง N/A; ดู Last Audited FY Reference ด้านล่าง"
    )
    if quality_badges:
        st.caption("Data quality: " + " · ".join(quality_badges))
    if adr_ttm_remark:
        st.caption(f"Remark: {adr_ttm_remark}")
    as_reported_lines: list[str] = []
    for _metric_name, _entry in status_map.items():
        _as_rec = _entry.get("as_reported") or {}
        if not _as_rec and (_entry.get("latest_audited_fy") or _entry.get("latest_reported_interim")):
            _as_rec = {
                "latest_audited_fy": _entry.get("latest_audited_fy"),
                "latest_reported_interim": _entry.get("latest_reported_interim"),
            }
        for _line in format_as_reported_fallback_lines(_metric_name, _as_rec):
            if _line not in as_reported_lines:
                as_reported_lines.append(_line)
    if as_reported_lines:
        st.markdown(
            "**As-Reported Fallback (FY / Interim จาก SQL — ไม่ใช้ในสูตร Valuation 12 เดือน)**"
        )
        for _line in as_reported_lines:
            st.caption(_line)
    primary_fallback_lines, secondary_fallback_lines = split_fallback_reason_lines(status_map)
    if primary_fallback_lines:
        st.warning(
            "**Fallback Reason (Core TTM):** " + " · ".join(primary_fallback_lines)
        )
    if secondary_fallback_lines:
        with st.expander(
            f"หมายเหตุบรรทัดข้อมูลย่อย ({len(secondary_fallback_lines)} รายการ)"
        ):
            for _line in secondary_fallback_lines:
                st.caption(_line)

    def _decorate_card(card, metric_name=None):
        label = card[0]
        existing_caption = card[3] if len(card) > 3 else None
        entry = status_map.get(metric_name)
        status_caption = format_metric_status_badge(entry) if metric_name else ""
        if negative_equity and label in ("P/B", "ROE (%)", "D/E Ratio"):
            status_caption = "Negative Equity — quarantined (N/A)"
        if metric_name in ("roiic_3y_pct", "roiic_5y_pct"):
            _roiic_flag = valuation.get(
                {"roiic_3y_pct": "roiic_3y_flag",
                 "roiic_5y_pct": "roiic_5y_flag"}.get(metric_name))
            if _roiic_flag:
                status_caption = _ROIIC_FLAG_CAPTIONS.get(
                    _roiic_flag, _roiic_flag)
        remark_caption = ""
        if adr_ttm_remark and (
            metric_name in ("ttm_eps_diluted", "ttm_revenue", "ttm_fcf")
            or str(label).upper().startswith("TTM")
        ):
            remark_caption = f"Remark: {adr_ttm_remark}"
        as_reported_caption = ""
        if entry and metric_name in ("ttm_eps_diluted", "ttm_revenue", "ttm_fcf"):
            _rec = entry.get("as_reported") or {
                "latest_audited_fy": entry.get("latest_audited_fy"),
                "latest_reported_interim": entry.get("latest_reported_interim"),
            }
            _lines = format_as_reported_fallback_lines(metric_name, _rec)
            if _lines:
                as_reported_caption = " / ".join(_lines)
        caption_text = " · ".join(
            text for text in (
                existing_caption, status_caption, remark_caption, as_reported_caption
            ) if text
        )
        if not caption_text:
            return card
        custom_help = card[2] if len(card) > 2 else None
        return (label, card[1], custom_help, caption_text)

    # R5.6: grouped health cards (3 กลุ่ม: Valuation / Quality / Efficiency)
    _flag_keys = {"roiic_3y_pct": "roiic_3y_flag",
                  "roiic_5y_pct": "roiic_5y_flag"}

    def _group_summary(kind: str) -> tuple[str, str]:
        if kind == "valuation":
            score = valuation_score_value
            if score is None:
                return ("slate", "N/A")
            cls = "green" if score >= 70 else ("amber" if score >= 40 else "red")
            word = "ถูก" if score >= 70 else ("ตึง" if score >= 40 else "แพง")
            return (cls, f"{score:.0f}% · {word}")
        if kind == "quality":
            score = quality_score_value
            if score is None:
                return ("slate", "N/A")
            cls = "green" if score >= 70 else ("amber" if score >= 40 else "red")
            word = "แข็งแกร่ง" if score >= 70 else ("ปานกลาง" if score >= 40 else "อ่อน")
            return (cls, f"{score:.0f}% · {word}")
        return ("slate", "บริบท / ประสิทธิภาพ")

    _group_sections_html: list[str] = []
    for _group in _OVERVIEW_GROUPS:
        _summary_cls, _summary_text = _group_summary(_group["summary_kind"])
        _cards_html: list[str] = []
        for _label, _key, _kind in _group["items"]:
            _value = valuation.get(_key)
            _flag = valuation.get(_flag_keys[_key]) if _key in _flag_keys else None
            _level, _note = _overview_metric_level(
                _key, _value, negative_equity, _flag)
            _badge = (_OVERVIEW_HEALTH_RULES.get(_key, {}).get("badge", {})
                      .get(_level, "ไม่ให้เกรด"))
            _formatted = _overview_format_value(_key, _value, valuation)
            _cards_html.append(_overview_card_html(
                _label, _key, _value, _level, _note, _badge, _formatted, _flag))
        _group_sections_html.append(
            '<section class="fin-overview-group">'
            f'<div class="fin-group-head fin-overview-group-head">{_group["title"]}'
            f'<span class="fin-chip {_summary_cls}" '
            f'style="margin-left:8px;">{_summary_text}</span></div>'
            f'<div class="{_group["grid"]} fin-overview-group-grid">'
            f'{"".join(_cards_html)}</div>'
            '</section>'
        )
    st.markdown(
        '<div class="fin-overview-groups">' + "".join(_group_sections_html) + '</div>',
        unsafe_allow_html=True,
    )

    _fy_ref = valuation.get("last_audited_fy") or {}
    _fy_label = _fy_ref.get("fiscal_year_label") or _fy_ref.get("label")
    if _fy_ref.get("available") and _fy_label:
        _fy_eps = _fy_ref.get("eps_diluted")
        _fy_form = _latest_annual_form(ticker)
        _fy_values = [
            ("Revenue", format_enterprise_value(_fy_ref.get("revenue"))),
            ("Net Income", format_enterprise_value(_fy_ref.get("net_income"))),
            ("Diluted EPS",
             f"{float(_fy_eps):,.2f}" if _fy_eps is not None else "N/A"),
            ("FCF", format_enterprise_value(_fy_ref.get("fcf"))),
            ("FY P/E", format_metric(_fy_ref.get("fy_pe"), "ratio")),
            ("FY P/S", format_metric(_fy_ref.get("fy_ps"), "ratio")),
            ("FY P/FCF", format_metric(_fy_ref.get("fy_pfcf"), "ratio")),
        ]
        _fy_head = "".join(f"<th>{label}</th>" for label, _v in _fy_values)
        _fy_body = "".join(
            f'<td>{value}<span class="fin-fy-sub">แยกจาก TTM</span></td>'
            for _label, value in _fy_values
        )
        st.markdown(
            f'<div class="fin-fy-head"><span class="fin-fy-title">'
            f'Last Audited FY Reference — {_fy_label}'
            f'<span class="fin-chip blue" style="margin-left:8px;">'
            f'{_fy_form} Audited</span></span>'
            f'<span style="font-size:11.5px;color:var(--fin-muted);" class="tabular">'
            f'Period End {_fy_ref.get("period_end") or "N/A"} · '
            f'แยกจาก TTM 12 เดือน</span></div>'
            f'<div class="fin-table-card"><div class="fin-table-scroll">'
            f'<table class="fin-fy-table tabular"><thead><tr>{_fy_head}</tr>'
            f'</thead><tbody><tr>{_fy_body}</tr></tbody></table>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown("**Last Audited FY Reference — N/A**")
        st.caption("ไม่พบข้อมูลงบรายปีล่าสุดใน SQLite — แยกจาก TTM Valuation")

    model = valuation.get("capital_model")
    if valuation.get("is_bdc") or is_bdc_company(ticker):
        st.markdown(f"**{BDC_CAPITAL_MODEL_LABEL}**")
    model_cards = model_metric_cards(valuation)
    if model_cards:
        model_metric_map = {
            "Trailing P/E": "ttm_eps_diluted", "P/E": "ttm_eps_diluted",
            "ROE (%)": "roe", "ROIC (%)": "roic",
            "D/E Ratio": "debt_to_equity",
            "Interest Coverage (x)": "interest_coverage",
            "Net Investment Income (NII)": "net_investment_income",
            "NAV / Share": "nav_per_share",
            "Portfolio Gains/Losses": "portfolio_gains_losses",
            "Leverage (Debt/Equity)": "bdc_leverage_ratio",
            "FCF Yield (%)": "ttm_fcf",
        }
        decorated_model_cards = [
            _decorate_card(card, model_metric_map.get(card[0]))
            for card in model_cards
        ]
        for row_start in range(0, len(decorated_model_cards), 5):
            model_row_columns = st.columns(5, gap="small")
            _fill_metric_columns(
                model_row_columns,
                decorated_model_cards[row_start:row_start + 5],
                definitions,
            )
    if model == "unclassified":
        st.warning("Unclassified: ระงับการให้คะแนนอัตโนมัติ — แสดงเฉพาะตัวเลขดิบจาก SEC")
    elif valuation.get("dcf_value") is None and valuation.get("notes", {}).get("dcf_value") == TTM_FCFF_INCOMPLETE_WARNING:
        st.info(
            "DCF TTM (legacy FCF) แสดง N/A เพราะ ttm_fcf เป็น FY_PROXY/DEGRADED — "
            "ดู Last Audited FY Reference หรือ DCF Adjusted FCFF (TTM / Normalized 3Y)"
        )
    elif valuation.get("dcf_value") is None and valuation.get("notes", {}).get("dcf_value") == "MODEL_NOT_MEANINGFUL":
        st.info(f"DCF ถูกปิดสำหรับโมเดล {format_capital_model(model)} ตามเกณฑ์ Capital Model")

    with st.container(key="overview_yahoo_section"):
        yahoo_dividend = load_yahoo_dividend_snapshot(ticker) or {}
        five_year_yield = yahoo_dividend.get("yahoo_five_year_avg_yield_pct")
        _yahoo_bits = [
            f"Dividend Rate "
            f"{format_metric(yahoo_dividend.get('yahoo_dividend_rate'), 'price')}",
            f"Dividend Yield "
            f"{format_metric(yahoo_dividend.get('yahoo_dividend_yield_pct'), 'percent')}",
            f"Ex-Dividend "
            f"{str(yahoo_dividend.get('yahoo_ex_dividend_date') or 'N/A')}",
            "5Y Avg Yield "
            + (format_metric(five_year_yield, "percent")
               if five_year_yield is not None else "N/A"),
        ]
        st.markdown(
            '<div class="fin-fy-head" style="border-top:1px solid var(--fin-border);'
            'padding-top:10px;">'
            '<span class="fin-chip blue">[Yahoo · Display-only]</span>'
            f'<span style="font-size:11.5px;color:var(--fin-muted);" class="tabular">'
            f'{" · ".join(_yahoo_bits)}</span></div>',
            unsafe_allow_html=True,
        )


    with st.expander("ที่มาและสูตรการคำนวณตัวชี้วัด (Formula & SEC Source)"):
        def _rule_threshold_text(key: str) -> str:
            rule = _OVERVIEW_HEALTH_RULES.get(key, {})
            kind = rule.get("kind")
            if kind in ("info", "buyback_context"):
                return rule.get("note", "")
            if kind is None:
                return ""
            good, warn = rule.get("good"), rule.get("warn")
            if good is None or warn is None:
                return rule.get("note", "")
            if kind == "high_good":
                return f"เขียว > {good:g} · เหลือง {warn:g}–{good:g} · แดง < {warn:g}"
            if kind == "inverted":
                return f"เขียว > {good:g} · เหลือง {warn:g}–{good:g} · แดง < {warn:g}"
            return f"เขียว < {good:g} · เหลือง {good:g}–{warn:g} · แดง > {warn:g}"
        rows = [
            {"ตัวชี้วัด": key, "สูตร": value.get("formula", ""),
             "แหล่งข้อมูล SEC": value.get("source", ""),
             "เกณฑ์สี (R5.6)": _rule_threshold_text(key)}
            for key, value in definitions.items()
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)

    if valuation.get("notes"):
        st.caption(
            "ข้อมูลเพิ่มเติม: " + ", ".join(
                f"{key} ({reason})" for key, reason in valuation["notes"].items()
            )
        )



def _fair_value_compare(value, price) -> str:
    return format_graham_comparison(value, price)


# Valuation Engine status badges — thresholds match calc_engine.classify_mos_verdict
VALUATION_STATUS_GOOD_MOS_PCT = 15.0   # >= 15% MOS → green (Undervalued or better)
VALUATION_STATUS_FAIR_MOS_PCT = -10.0  # >= -10% → amber (Fairly Valued); below → red


def valuation_fair_value_mos_pct(fair_value, price) -> float | None:
    """((fair_value - price) / fair_value) × 100 — same MoS formula as calc_engine."""
    try:
        fv = float(fair_value) if fair_value is not None else None
        px = float(price) if price is not None else None
    except (TypeError, ValueError):
        return None
    if fv is None or px is None or px <= 0 or fv <= 0:
        return None
    return (fv - px) / fv * 100.0


def classify_valuation_status(fair_value, price) -> dict:
    mos = valuation_fair_value_mos_pct(fair_value, price)
    if mos is None:
        return {"color": "gray", "label": "N/A", "mos_pct": None}
    if mos >= VALUATION_STATUS_GOOD_MOS_PCT:
        return {"color": "green", "label": "ถูก / มี MOS ดี", "mos_pct": mos}
    if mos >= VALUATION_STATUS_FAIR_MOS_PCT:
        return {"color": "amber", "label": "พอใช้ / ปานกลาง", "mos_pct": mos}
    return {"color": "red", "label": "แพง / ด้อยกว่าเกณฑ์", "mos_pct": mos}


def valuation_status_card_html(title: str, fair_value, price,
                              subtitle: str | None = None) -> str:
    status = classify_valuation_status(fair_value, price)
    mos = status["mos_pct"]
    if subtitle is None:
        verdict = classify_mos_verdict(mos)
        subtitle = (f"MOS {mos:+.1f}% · {verdict}" if mos is not None
                    else "ไม่มีข้อมูล Fair Value / ราคาเพียงพอ")
    return (
        f'<div class="val-status-card {status["color"]}">'
        f'<div class="val-status-main">'
        f'<div class="val-status-title">{html.escape(str(title))}</div>'
        f'<div class="val-status-value tabular">'
        f'{html.escape(format_metric(fair_value, "price"))}</div>'
        f'<div class="val-status-sub">{html.escape(str(subtitle))}</div>'
        f'</div>'
        f'<span class="val-status-badge {status["color"]}">'
        f'{html.escape(status["label"])}</span>'
        f'</div>'
    )


def valuation_inline_badge_html(fair_value, price, *, reference: bool = False) -> str:
    if reference:
        return '<span class="val-status-badge gray inline">ข้อมูลอ้างอิง</span>'
    status = classify_valuation_status(fair_value, price)
    return (f'<span class="val-status-badge {status["color"]} inline">'
            f'{html.escape(status["label"])}</span>')


@cache_data_with_db_fingerprint(show_spinner=False)
def _latest_annual_form(ticker: str) -> str:
    """R5.7: form งบปีล่าสุด (10-K/20-F/40-F ตัด /A) — สำหรับป้าย '... Audited'."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT form_type FROM sec_filings WHERE ticker=?"
            " AND form_type IN ('10-K','10-K/A','20-F','20-F/A','40-F','40-F/A')"
            " ORDER BY filed_date DESC LIMIT 1",
            (ticker.upper(),),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return "10-K"
    return str(row[0]).split("/")[0]


def render_valuation(ticker: str) -> None:
    valuation = cached_default_valuation(ticker)
    if valuation is None:
        st.error("ไม่พบข้อมูล valuation ของ ticker นี้")
        return
    price = valuation.get("price")
    model = normalize_capital_model(valuation.get("capital_model"))
    default_mode = "normalized_3y" if model == "asset_heavy" else "ttm"
    selected_mode = st.session_state.get(f"dcf_mode_{ticker}", default_mode)
    dcf_fair = cached_dcf_fair_value(ticker, selected_mode)
    sector_fair = cached_sector_fair_value(ticker)
    if dcf_fair is None:
        dcf_fair = {}
    if sector_fair is None:
        sector_fair = {}
    graham_scales = simulate_graham_scales(
        valuation.get("graham_ttm_eps"), valuation.get("graham_aaa_yield"), price
    )
    graham_base = next(
        (row["Graham Intrinsic Value ($)"] for row in graham_scales
         if row["growth_pct"] == 8.0), None
    )

    st.subheader("Valuation Engine")
    valuation_quality_badges = load_data_quality_badges(ticker)
    if valuation_quality_badges:
        st.caption("Data quality: " + " · ".join(valuation_quality_badges))
    st.markdown(
        """
        <style>
        .st-key-valuation_summary_compact [data-testid="stVerticalBlock"] { gap: 0.45rem; }
        .st-key-valuation_summary_compact [data-testid="stHorizontalBlock"] { gap: 0.75rem; }
        .st-key-valuation_summary_compact [data-testid="stCaptionContainer"] { margin-top: -0.15rem; }
        .val-status-card { position: relative; display: flex; align-items: center;
            justify-content: space-between; gap: 12px; background: var(--fin-panel);
            border: 1px solid var(--fin-border); border-left: 4px solid var(--fin-faint);
            border-radius: 10px; padding: 10px 14px; margin: 8px 0 10px 0; }
        .val-status-card.green { border-left-color: var(--fin-pos); }
        .val-status-card.amber { border-left-color: var(--fin-warn); }
        .val-status-card.red { border-left-color: var(--fin-neg); }
        .val-status-card.gray { border-left-color: var(--fin-faint); }
        .val-status-title { font-size: 12px; font-weight: 700; color: var(--fin-muted); }
        .val-status-value { font-size: 20px; font-weight: 700; color: var(--fin-text); line-height: 1.25; }
        .val-status-sub { font-size: 11.5px; color: var(--fin-muted); }
        .val-status-badge { display: inline-flex; align-items: center; font-size: 11px;
            font-weight: 700; padding: 2px 9px; border-radius: 999px;
            border: 1px solid var(--fin-border); white-space: nowrap;
            background: var(--fin-neutral-bg); color: var(--fin-neutral-chip-text); }
        .val-status-badge.green { background: var(--fin-pos-bg); border-color: var(--fin-pos-border); color: var(--fin-pos-text); }
        .val-status-badge.amber { background: var(--fin-warn-bg); border-color: var(--fin-warn-border); color: var(--fin-warn-text); }
        .val-status-badge.red { background: var(--fin-neg-bg); border-color: var(--fin-neg-border); color: var(--fin-neg-text); }
        .val-status-badge.gray { background: var(--fin-neutral-bg); border-color: var(--fin-neutral-border); color: var(--fin-neutral-chip-text); }
        .val-status-card > .val-status-badge { position: absolute; top: 8px; right: 12px; }
        .val-status-badge.inline { position: static; margin-top: 3px; }
        .val-status-ref-row { margin: 2px 0 6px 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="valuation_summary_compact"):
        st.markdown("### สรุป Fair Value & โซนราคาซื้อ (สรุปโซนราคา)")
        fair_columns = st.columns(3, gap="small", vertical_alignment="bottom")
        fair_columns[0].metric(
            "1. DCF Fair Value (Base)", format_metric(dcf_fair.get("fair_value"), "price")
        )
        fair_columns[0].caption(
            f"{dcf_fair.get('source') or 'Real FCF'} · "
            f"{_fair_value_compare(dcf_fair.get('fair_value'), price)}"
        )
        fair_columns[1].metric(
            "2. Sector/Relative Fair Value",
            format_metric(sector_fair.get("fair_value"), "price"),
        )
        fair_columns[1].caption(
            f"{sector_fair.get('primary_method') or 'N/A'} · "
            f"{_fair_value_compare(sector_fair.get('fair_value'), price)}"
        )
        fair_columns[2].metric(
            "3. Graham Fair Value", format_metric(graham_base, "price")
        )
        fair_columns[2].caption(
            f"g = 8% · {_fair_value_compare(graham_base, price)}"
        )
        # R5.4 — สรุปสถานะ Net Debt (หนี้ $0 / N/A / ตัวเลข)
        net_debt_state = format_net_debt_state(valuation)
        if net_debt_state:
            st.caption(f"Net Debt: {net_debt_state}")
        elif valuation.get("net_debt") is not None:
            st.caption(f"Net Debt: {format_enterprise_value(valuation.get('net_debt'))}")

        anchor = resolve_buy_zone_anchor(
            dcf_fair.get("fair_value"),
            sector_fair.get("fair_value"),
            graham_base,
        )
        primary_fair = anchor.get("value")
        if anchor.get("fallback"):
            st.caption(
                "อ้างอิง Relative/Graham Fair Value — ใช้ Sector/Relative "
                "หรือค่าเฉลี่ย Sector/Relative + Graham แทน DCF Base ที่ N/A"
            )
        zones = build_price_zones(
            ticker, valuation,
            base_fair_value=primary_fair,
            base_source=anchor.get("source"),
        )
        status = zones.get("status")
        if status == "BUY":
            st.success(zones.get("message"))
        elif status == "FAIR":
            st.warning(zones.get("message"))
        elif status == "EXPENSIVE":
            st.error(zones.get("message"))
        else:
            st.info(zones.get("message"))
        if zones.get("base_fair_value") is not None:
            zone_columns = st.columns(3, gap="small", vertical_alignment="bottom")
            zone_columns[0].metric("🟢 โซนน่าซื้อ", f"< ${zones['buy_zone_max']:,.2f}")
            zone_columns[1].metric(
                "🟡 โซนเหมาะสม",
                f"${zones['fair_zone_min']:,.2f} – ${zones['fair_zone_max']:,.2f}",
            )
            zone_columns[2].metric("🔴 โซนแพง", f"> ${zones['expensive_zone_min']:,.2f}")
            st.caption(
                f"Fair Value หลัก: ${zones['base_fair_value']:,.2f} "
                f"({zones.get('base_source')}) · Capital Model: "
                f"{valuation.get('capital_model_label') or format_capital_model(model, ticker=ticker)}"
            )
            if zones.get("distance_to_buy_amount") is not None:
                amount = zones["distance_to_buy_amount"]
                pct = zones.get("distance_to_buy_pct") or 0.0
                st.caption(
                    f"เทียบจุดซื้อคุ้มค่า: {'สูงกว่า' if amount >= 0 else 'ต่ำกว่า'} "
                    f"${abs(amount):,.2f} ({abs(pct):,.2f}%)"
                )
        else:
            st.info("ไม่สามารถสร้างโซนราคาได้ เพราะไม่มีมูลค่ายุติธรรม/ราคาปัจจุบัน")


    st.divider()
    st.markdown("## 1. DCF Fair Value (กระแสเงินสดอิสระ)")
    st.caption(
        "ประเมินมูลค่ากิจการจากกระแสเงินสดอิสระ เป็นวิธีประเมินหลักของระบบ "
        "รองรับทั้งโหมด Normalized 3Y และ TTM โดย TTM จะใช้ข้อมูล 4 ไตรมาสล่าสุดเมื่อมีข้อมูลครบถ้วน"
    )
    mode_labels = {
        "normalized_3y": "Adjusted FCFF — Normalized 3Y (แนะนำสำหรับธุรกิจลงทุนหนัก)",
        "ttm": "Adjusted FCFF — TTM (4 ไตรมาสล่าสุด)",
    }
    choices = list(mode_labels)
    selected_label = mode_labels.get(selected_mode, mode_labels[default_mode])
    selected = st.radio(
        "ฐานกระแสเงินสด", [mode_labels[key] for key in choices],
        index=choices.index(selected_mode) if selected_mode in choices else 0,
        horizontal=True, key=f"dcf_mode_radio_{ticker}",
    )
    selected_mode = next(key for key, label in mode_labels.items() if label == selected)
    st.session_state[f"dcf_mode_{ticker}"] = selected_mode
    dcf_fair = cached_dcf_fair_value(ticker, selected_mode) or {}
    st.markdown(
        valuation_status_card_html(
            f"DCF Fair Value — {mode_labels.get(selected_mode, selected_mode)}",
            dcf_fair.get("fair_value"), price,
        ),
        unsafe_allow_html=True,
    )
    warnings = dcf_fair.get("warnings") or []
    if model == "utility":
        st.info(
            "FCFF DCF ไม่เหมาะสำหรับหุ้นกลุ่ม Utilities (MODEL_NOT_MEANINGFUL) "
            "เนื่องจากโครงสร้าง CapEx สูงมาก (structural high CapEx) — "
            "ระบบใช้ EV/EBITDA หรือ Gordon Growth DDM เป็นโมเดลหลัก; "
            "WACC / K_e / K_d / Adjusted FCFF ด้านล่างเป็นข้อมูลอ้างอิงเพื่อการตรวจสอบเท่านั้น"
        )
    if TTM_FCFF_INCOMPLETE_WARNING in warnings or dcf_fair.get("ttm_fcff_incomplete"):
        st.warning(
            "TTM FCFF ไม่ครบ 12 เดือนล่าสุด (องค์ประกอบ FCFF เป็น FY_PROXY) — "
            "DCF mode TTM แสดง N/A; ดู Last Audited FY Reference หรือเลือก Normalized 3Y"
        )
    elif selected_mode == "ttm" and (
        "FY_PROXY" in warnings or dcf_fair.get("fcf_source") == "FY_PROXY"
    ):
        st.warning(
            "ข้อมูล TTM ยังเป็น FY_PROXY (ไม่มีไตรมาสครบ 4 ไตรมาส) — "
            "ผลลัพธ์ DCF ใช้ข้อมูลรายปีเป็น Proxy"
        )
    if "LOW_WACC_G_SPREAD" in warnings:
        st.warning("Low WACC–g Spread: อัตราส่วนลดใกล้ Terminal Growth มาก")
    if "WACC_LE_TERMINAL" in warnings:
        st.warning("WACC <= Terminal Growth — ไม่สามารถคำนวณ Terminal Value ได้")
    if "MISSING_DATA" in warnings and model != "utility":
        st.warning("Missing Data: ไม่สามารถคำนวณ WACC/ข้อมูลต้นทุนได้ครบ")
    _fy_ref = valuation.get("last_audited_fy") or {}
    _fy_label = _fy_ref.get("fiscal_year_label") or _fy_ref.get("label")
    if _fy_ref.get("available") and _fy_label:
        st.markdown(f"**Last Audited FY Reference — {_fy_label}**")
        st.caption(
            "แยกจาก TTM DCF — ใช้ประกอบเท่านั้น ไม่นำไปคำนวณ TTM (Period End "
            f"{_fy_ref.get('period_end') or 'N/A'})"
        )
        _fy_eps = _fy_ref.get("eps_diluted")
        _fy_metric_cards = [
            (f"Revenue ({_fy_label})", format_enterprise_value(_fy_ref.get("revenue"))),
            (f"Net Income ({_fy_label})", format_enterprise_value(_fy_ref.get("net_income"))),
            (f"Diluted EPS ({_fy_label})",
             f"{float(_fy_eps):,.2f}" if _fy_eps is not None else "N/A"),
            (f"FCF ({_fy_label})", format_enterprise_value(_fy_ref.get("fcf"))),
            (f"FY P/E ({_fy_label})", format_metric(_fy_ref.get("fy_pe"), "ratio")),
            (f"FY P/S ({_fy_label})", format_metric(_fy_ref.get("fy_ps"), "ratio")),
            (f"FY P/FCF ({_fy_label})", format_metric(_fy_ref.get("fy_pfcf"), "ratio")),
        ]
        for _fy_row_start in range(0, len(_fy_metric_cards), 5):
            _fy_columns = st.columns(5, gap="small", vertical_alignment="bottom")
            for _col, (_label, _value) in zip(
                _fy_columns, _fy_metric_cards[_fy_row_start:_fy_row_start + 5]
            ):
                _col.metric(_label, _value)
    scenarios = dcf_fair.get("scenarios") or []
    scenario_labels = {
        "Bear": "Bear (อนุรักษนิยม)", "Base": "Base (กรณีฐาน)",
        "Bull": "Bull (กรณีดี)",
    }
    scenario_columns = st.columns(3, gap="small", vertical_alignment="bottom")
    for column, case in zip(scenario_columns, scenarios):
        column.metric(
            scenario_labels.get(case["name"], case["name"]),
            format_metric(case.get("fair_value"), "price"),
        )
        column.caption(
            f"WACC {case.get('wacc_pct'):,.2f}% · "
            f"{_fair_value_compare(case.get('fair_value'), price)}"
            if case.get("wacc_pct") is not None else "WACC N/A"
        )
    if (not scenarios or all(case.get("fair_value") is None for case in scenarios)) \
            and model != "utility":
        st.info("ไม่มีข้อมูล Adjusted FCFF/หุ้น เพียงพอสำหรับคำนวณ DCF")
    with st.expander("ดูวิธีคำนวณ DCF ทีละขั้นตอน (Audit Breakdown)"):
        audit = dcf_fair.get("audit") or {}
        def _audit_pct(value):
            return f"{value:,.2f}%" if value is not None else "N/A"

        def _audit_num(value, digits=2):
            return f"{value:,.{digits}f}" if value is not None else "N/A"

        audit_rows = [
            ("Adjusted FCFF ฐานคำนวณ", format_enterprise_value(audit.get("base_fcf"))),
            ("PV ของ FCFF 5 ปี", format_enterprise_value(audit.get("pv_5yr_fcf"))),
            ("PV ของ Terminal Value", format_enterprise_value(audit.get("pv_terminal_value"))),
            ("Enterprise Value", format_enterprise_value(audit.get("enterprise_value"))),
            ("Net Cash (Cash − Debt รวม Lease)", format_enterprise_value(audit.get("net_cash"))),
            ("WACC", _audit_pct(audit.get("wacc") * 100 if audit.get("wacc") is not None else None)),
            ("K_e (Cost of Equity)", _audit_pct(audit.get("ke") * 100 if audit.get("ke") is not None else None)),
            ("K_d (Cost of Debt)", _audit_pct(audit.get("kd") * 100 if audit.get("kd") is not None else None)),
            ("T_WACC", _audit_pct(audit.get("tax_wacc") * 100 if audit.get("tax_wacc") is not None else None)),
            ("T_i (Interest Tax)", _audit_pct(audit.get("tax_interest") * 100 if audit.get("tax_interest") is not None else None)),
            ("T_s (SBC Tax)", _audit_pct(audit.get("tax_sbc") * 100 if audit.get("tax_sbc") is not None else None)),
            ("T_WACC Source", str(audit.get("tax_wacc_source") or "N/A")),
            ("T_i Source", str(audit.get("tax_interest_source") or "N/A")),
            ("Growth (g)", _audit_pct(audit.get("growth") * 100 if audit.get("growth") is not None else None)),
            ("Terminal Growth (g_T)", _audit_pct(audit.get("terminal_growth") * 100 if audit.get("terminal_growth") is not None else None)),
            ("Shares_0", _audit_num(audit.get("shares_0"), 0)),
            ("FX (FCF / Balance)", f"{_audit_num(audit.get('fx_fcf'), 6)} / {_audit_num(audit.get('fx_balance'), 6)}"),
            ("Interest Source", str(audit.get("interest_source") or "N/A")),
            ("Capex Scope", str(audit.get("capex_scope") or "N/A")),
            ("Data Flags", ", ".join(audit.get("flags") or []) or "OK"),
            ("Fair Value ต่อหุ้น", format_metric(audit.get("fair_value_per_share"), "price")),
        ]
        st.dataframe(pd.DataFrame(audit_rows, columns=["รายการ", "ค่า"]), hide_index=True)
        wacc_caption = (
            f"{dcf_fair.get('wacc_pct'):,.2f}%"
            if dcf_fair.get("wacc_pct") is not None else "N/A"
        )
        st.caption(
            f"โหมด: {dcf_fair.get('source') or 'N/A'} · "
            f"Growth {dcf_fair.get('growth_pct', 0):,.2f}% · "
            f"WACC {wacc_caption} · "
            f"g_T {(audit.get('terminal_growth') or 0) * 100:,.2f}% · 5 ปี"
        )

    st.divider()
    st.markdown("## 2. Sector / Relative Fair Value (มูลค่าเทียบเคียงตามกลุ่มธุรกิจ)")
    st.markdown(
        valuation_status_card_html(
            "Sector / Relative Fair Value",
            sector_fair.get("fair_value"), price,
            subtitle=(f"วิธีหลัก: {sector_fair.get('primary_method') or 'N/A'} · "
                      f"{classify_mos_verdict(valuation_fair_value_mos_pct(sector_fair.get('fair_value'), price))}"),
        ),
        unsafe_allow_html=True,
    )
    sector_methods = sector_fair.get("methods") or []
    if sector_methods:
        method_columns = st.columns(len(sector_methods), gap="small", vertical_alignment="top")
        for column, method in zip(method_columns, sector_methods):
            column.metric(method.get("method"), format_metric(method.get("fair_value"), "price"))
            column.markdown(
                valuation_inline_badge_html(method.get("fair_value"), price),
                unsafe_allow_html=True,
            )
            column.caption(
                f"{method.get('basis') or 'N/A'} · "
                f"{method.get('multiple_source') or ''} · "
                f"{_fair_value_compare(method.get('fair_value'), price)}"
            )
            method_name = str(method.get("method") or "")
            if method_name.startswith("EV/EBITDA"):
                column.caption(
                    "เปรียบเทียบมูลค่ากิจการกับความสามารถในการสร้างกำไรก่อนดอกเบี้ย ภาษี "
                    "ค่าเสื่อมราคา และค่าตัดจำหน่าย (EBITDA) โดยคำนวณเมื่อมีข้อมูลที่จำเป็นครบถ้วน "
                    "หากข้อมูลไม่เพียงพอจะแสดง N/A"
                )
                column.caption(
                    "Company-level EBITDA (USD): "
                    f"{format_enterprise_value(method.get('ebitda'), 'USD')}"
                )
                column.caption(
                    "D&A (depreciation_amortization, USD): "
                    f"{format_enterprise_value(method.get('depreciation_amortization'), 'USD')}"
                )
            elif "P/E" in method_name:
                column.caption(
                    "เปรียบเทียบ P/E ปัจจุบันกับค่ามัธยฐาน P/E ในอดีต "
                    "เพื่อประเมินระดับราคาหุ้นเมื่อเทียบกับกำไรของบริษัท"
                )
            elif "DDM" in method_name or "Dividend Discount" in method_name:
                column.caption(
                    "ประเมินจากเงินปันผลและอัตราการเติบโตของเงินปันผลตาม Gordon Growth Model"
                )
        st.caption(
            "ตัวชี้วัดเทียบเคียงตามกลุ่ม (Benchmark) • "
            "คำนวณแยกเป็นอิสระไม่ผสมกับ DCF"
        )
    else:
        st.info("ไม่มีข้อมูลเพียงพอสำหรับ Sector / Relative Fair Value")

    st.divider()
    st.markdown("## 3. Benjamin Graham (ประเมินแบบสายหุ้นคุณค่า/ปันผล)")
    st.markdown(
        valuation_status_card_html("Benjamin Graham — Graham Intrinsic Value (g = 8%)",
                                   graham_base, price),
        unsafe_allow_html=True,
    )
    st.caption(
        "ประเมินมูลค่าหุ้นตามกำไรต่อหุ้น อัตราการเติบโต และผลตอบแทนพันธบัตร AAA "
        "ตามกรอบการประเมินของ Benjamin Graham ใช้เป็นมุมมองเปรียบเทียบเสริม"
    )
    st.caption(
        "เหมาะกับ: หุ้น Value / Defensive / ปันผลที่โตปานกลาง (5%–15%) · "
        "ข้อจำกัด: ไม่เหมาะกับหุ้นโตเกิน 15% หรือหุ้นที่ควบรวมกิจการบ่อยจนค่าตัดจำหน่ายกด GAAP EPS"
    )
    summary_columns = st.columns(3, gap="small")
    summary_columns[0].metric(
        "ราคาตลาดอ้างอิง (Close Price)", format_metric(price, "price")
    )
    summary_columns[0].markdown(
        valuation_inline_badge_html(None, None, reference=True), unsafe_allow_html=True
    )
    summary_columns[1].metric(
        "กำไรต่อหุ้น 12 เดือน (TTM EPS)",
        format_metric(valuation.get("graham_ttm_eps"), "price"),
    )
    summary_columns[1].markdown(
        valuation_inline_badge_html(None, None, reference=True), unsafe_allow_html=True
    )
    summary_columns[2].metric(
        "ดอกเบี้ยพันธบัตร AAA (Y)",
        format_metric(valuation.get("graham_aaa_yield"), "percent"),
    )
    summary_columns[2].markdown(
        valuation_inline_badge_html(None, None, reference=True), unsafe_allow_html=True
    )
    eps_cagr_3y = valuation.get("eps_cagr_3y")
    if eps_cagr_3y is None:
        cagr_3y = valuation.get("cagr_3y")
        if isinstance(cagr_3y, dict):
            eps_cagr_3y = cagr_3y.get("eps_diluted")
    eps_cagr_5y = valuation.get("eps_cagr_5y")
    if eps_cagr_5y is None:
        cagr_5y = valuation.get("cagr_5y")
        if isinstance(cagr_5y, dict):
            eps_cagr_5y = cagr_5y.get("eps_diluted")
    market_growth_value = valuation.get("analyst_growth_3y")
    if market_growth_value is None:
        market_growth_value = valuation.get("growth_estimate")

    def _format_eps_cagr(value) -> str:
        if value is None:
            return "N/A"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return "N/A"
        if math.isnan(number):
            return "N/A"
        return f"{number * 100:,.2f}%"

    def _format_market_growth(value) -> str:
        if value is None:
            return "N/A"
        try:
            number = float(value)
        except (TypeError, ValueError):
            return "N/A"
        if math.isnan(number):
            return "N/A"
        return f"{number * 100:,.1f}%"

    reference_columns = st.columns(3, gap="small")
    reference_columns[0].metric(
        "Historical EPS CAGR (3Y)", _format_eps_cagr(eps_cagr_3y)
    )
    reference_columns[0].markdown(
        valuation_inline_badge_html(None, None, reference=True), unsafe_allow_html=True
    )
    reference_columns[0].caption(
        "annualized diluted EPS growth over 3 years (split-adjusted)"
    )
    reference_columns[1].metric(
        "Historical EPS CAGR (5Y)", _format_eps_cagr(eps_cagr_5y)
    )
    reference_columns[1].markdown(
        valuation_inline_badge_html(None, None, reference=True), unsafe_allow_html=True
    )
    reference_columns[1].caption(
        "annualized diluted EPS growth over 5 years (split-adjusted)"
    )
    reference_columns[2].metric(
        "Yahoo Finance Earnings Growth",
        _format_market_growth(market_growth_value),
    )
    reference_columns[2].markdown(
        valuation_inline_badge_html(None, None, reference=True), unsafe_allow_html=True
    )
    reference_columns[2].caption(
        "Market Growth Reference · Source: market_daily.growth_estimate"
    )
    reference_columns[2].caption(
        "Yahoo Finance earnings growth metric — not a verified horizon Forward EPS CAGR."
    )
    display_rows = []
    for row in graham_scales:
        fair = row["Graham Intrinsic Value ($)"]
        mos = row["Margin of Safety (%)"]
        comparison = format_graham_comparison(fair, price)
        if mos is None:
            value_label = "N/A"
        elif mos >= 20.0:
            value_label = "🟢 คุ้มค่า"
        elif mos >= -10.0:
            value_label = "🟡 เหมาะสม"
        else:
            value_label = "🔴 แพง"
        display_rows.append({
            "ระดับการเติบโตของกำไร": row["สเกล Growth (g)"],
            "ราคายุติธรรม ($)": fair,
            "ส่วนต่างเทียบราคาตลาด": comparison,
            "ความคุ้มค่า": value_label,
        })
    graham_frame = pd.DataFrame(display_rows)
    # R5.7: Graham scenario → HTML table พร้อมสีบ่งชี้ Upside/Downside
    _graham_parts = [
        '<div class="fin-table-card"><div class="fin-table-scroll">',
        '<table class="fin-table fin-dh-table"><thead><tr>',
        '<th class="fin-label-head">ระดับการเติบโตของกำไร</th>',
        '<th>ราคายุติธรรม ($)</th><th>ส่วนต่างเทียบราคาตลาด</th>',
        '<th>ความคุ้มค่า</th>',
        '</tr></thead><tbody>',
    ]
    for _grow in display_rows:
        _g_fair = _grow["ราคายุติธรรม ($)"]
        _g_fair_txt = (f"${_g_fair:,.2f}"
                       if isinstance(_g_fair, (int, float)) else "N/A")
        _g_label = str(_grow["ความคุ้มค่า"])
        _g_cls = ""
        if "🟢" in _g_label:
            _g_cls = "fin-val-pos"
        elif "🔴" in _g_label:
            _g_cls = "fin-val-neg"
        _graham_parts.append(
            f'<tr><td class="fin-label">{_grow["ระดับการเติบโตของกำไร"]}</td>'
            f'<td>{_g_fair_txt}</td>'
            f'<td class="fin-dh-flags">{_grow["ส่วนต่างเทียบราคาตลาด"]}</td>'
            f'<td class="{_g_cls}">{_g_label}</td></tr>'
        )
    _graham_parts.append("</tbody></table></div></div>")
    st.markdown("".join(_graham_parts), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Page 3 — Revenue & Margin deep dive
# ---------------------------------------------------------------------------

SEGMENT_DIMENSION_LABELS = {
    "PRODUCT_SERVICE": "Product / Service",
    "SEGMENT": "Business Segments",
    "GEOGRAPHY": "Geographic Mix",
    "TIMING": "Point in Time / Over Time",
}


def load_segment_analysis(ticker: str) -> dict:
    conn = get_connection()
    try:
        return compute_segment_analysis(conn, ticker)
    finally:
        conn.close()


def load_product_showcase_cards(ticker: str) -> list[dict]:
    conn = get_connection()
    try:
        return list_product_showcase(conn, ticker)
    finally:
        conn.close()


def save_product_showcase_card(ticker: str, data: dict) -> dict:
    conn = get_connection()
    try:
        saved = upsert_product_showcase(
            conn, {"ticker": ticker, "source": "MANUAL", **data}
        )
        conn.commit()
        return saved
    finally:
        conn.close()


def remove_product_showcase_card(item_id: int) -> bool:
    conn = get_connection()
    try:
        removed = delete_product_showcase(conn, item_id)
        conn.commit()
        return removed
    finally:
        conn.close()


def load_segment_kpi_rows(ticker: str) -> list[dict]:
    conn = get_connection()
    try:
        return list_segment_kpis(conn, ticker)
    finally:
        conn.close()


def save_segment_kpi_row(ticker: str, data: dict) -> dict:
    conn = get_connection()
    try:
        saved = upsert_segment_kpi(conn, {"ticker": ticker, **data})
        conn.commit()
        return saved
    finally:
        conn.close()


def remove_segment_kpi_row(item_id: int) -> bool:
    conn = get_connection()
    try:
        removed = delete_segment_kpi(conn, item_id)
        conn.commit()
        return removed
    finally:
        conn.close()


def _product_icon(revenue_model: str | None) -> str:
    model = (revenue_model or "").lower()
    if "subscription" in model or "saas" in model:
        return "🔁"
    if "cloud" in model:
        return "☁️"
    if "license" in model or "royalty" in model:
        return "📜"
    if "lease" in model or "ค่าเช่า" in model:
        return "🏢"
    if "ดอกเบี้ย" in model:
        return "🏦"
    return "📦"


def _linked_share_pct(analysis: dict, linked_segment: str | None) -> float | None:
    if not linked_segment:
        return None
    latest = analysis.get("latest_period")
    candidates = [
        row for row in analysis.get("rows", [])
        if row.get("period_end") == latest
        and row.get("segment_name", "").lower() == linked_segment.lower()
    ]
    for row in candidates:
        if row.get("share_pct") is not None:
            return float(row["share_pct"])
    return None


def _save_product_image(ticker: str, uploaded) -> str | None:
    if is_read_only():
        return None
    if uploaded is None:
        return None
    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        return None
    target_dir = PRODUCT_ASSET_DIR / ticker.upper()
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{Path(uploaded.name).stem}{suffix}"
    path.write_bytes(uploaded.getvalue())
    return str(path.relative_to(PROJECT_ROOT))


def build_revenue_mix_donut(rows: list[dict], dimension: str, title: str | None = None):
    """Build the Revenue Mix donut with all labels inside the ring."""
    labels = [row["segment_name"] for row in rows]
    values = [row["revenue"] for row in rows]
    pie = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.45,
        textposition="inside",
        textinfo="percent",
        hovertemplate="%{label}<br>%{value:,.0f}<br>%{percent}<extra></extra>",
    ))
    pie.update_layout(
        height=480,
        margin=dict(t=40, b=140, l=20, r=20),
        uniformtext=dict(minsize=10, mode="hide"),
        legend=dict(
            orientation="h", yanchor="top", y=-0.1,
            xanchor="center", x=0.5,
        ),
        title=title or f"Revenue Mix — {SEGMENT_DIMENSION_LABELS.get(dimension, dimension)}",
    )
    return pie


PRODUCT_DESCRIPTION_HEADING = (
    "รายละเอียดสินค้าและบริการในแต่ละกลุ่ม (จากรายงาน 10-K / 20-F)"
)
PRODUCT_DESCRIPTION_BADGE = "อ้างอิงจาก 10-K / 20-F · สรุปด้วย Local AI"


def load_latest_annual_filing_metadata(ticker: str) -> dict | None:
    conn = get_connection()
    try:
        return filing_text.get_latest_annual_filing_metadata(ticker, conn=conn)
    except Exception:
        return None
    finally:
        conn.close()


def _generate_product_description(ticker: str, progress_callback=None) -> dict:
    conn = get_connection()
    try:
        return product_summary.generate_product_description(
            ticker, conn=conn, force=True,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        return {
            "ok": False, "error": "unexpected_error",
            "message": f"สรุปรายละเอียดสินค้าไม่สำเร็จ: {exc}",
        }
    finally:
        conn.close()


PRODUCT_SERVICE_DESCRIPTION_HEADING = (
    "รายละเอียดสินค้าและบริการ (Product / Service — จาก 10-K / 20-F)"
)
SEGMENT_DESCRIPTION_HEADING = (
    "รายละเอียดแต่ละสายธุรกิจ (Business Segments — จาก 10-K / 20-F)"
)


def _desc_norm_key(value) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _product_description_groups(
    record: dict, allowed_categories: dict | None = None
) -> list[tuple[str, list[tuple[str, list[str]]]]]:
    categories = allowed_categories if allowed_categories is not None else (
        record.get("categories") or {}
    )
    summaries = record.get("summaries") or {}
    if not isinstance(summaries, dict):
        return []
    nested = any(isinstance(value, dict) for value in summaries.values())
    flat_norm: dict[str, object] = {}
    if not nested:
        for key, value in summaries.items():
            flat_norm[_desc_norm_key(key)] = value
    groups: list[tuple[str, list[tuple[str, list[str]]]]] = []
    for dimension, dimension_label in (
        ("PRODUCT_SERVICE", "Product / Service"),
        ("SEGMENT", "Business Segments"),
    ):
        allowed_names = [
            str(name) for name in (categories.get(dimension) or [])
            if str(name or "").strip()
        ]
        if not allowed_names:
            continue
        if nested:
            raw_dimension = summaries.get(dimension) or {}
            if not isinstance(raw_dimension, dict):
                raw_dimension = {}
            dimension_norm = {
                _desc_norm_key(key): value for key, value in raw_dimension.items()
            }
        else:
            raw_dimension = {}
            dimension_norm = {}
        rows: list[tuple[str, list[str]]] = []
        for name in allowed_names:
            if getattr(product_summary, "_is_non_operating_category_name", lambda n: False)(name):
                continue
            value = None
            if nested:
                if name in raw_dimension:
                    value = raw_dimension.get(name)
                else:
                    value = dimension_norm.get(_desc_norm_key(name))
            else:
                if name in summaries:
                    value = summaries.get(name)
                else:
                    value = flat_norm.get(_desc_norm_key(name))
            if isinstance(value, str):
                value = [value]
            if isinstance(value, list):
                clean_bullets = [
                    str(item).strip() for item in value
                    if str(item).strip()
                ]
                if clean_bullets:
                    rows.append((name, clean_bullets))
        if rows:
            groups.append((dimension_label, rows))
    return groups


def _render_description_card_grid(
    cards: list[tuple[str, str, list[str]]]
) -> None:
    """Render description cards in a 4-column grid (1 card = 1 category)."""
    for row_start in range(0, len(cards), 4):
        row_cards = cards[row_start:row_start + 4]
        columns = st.columns(4)
        for column, (dimension_label, name, bullets) in zip(columns, row_cards):
            with column:
                with st.container(border=True):
                    st.markdown(f"**{name}**")
                    if dimension_label:
                        st.caption(dimension_label)
                    st.markdown("\n".join(f"- {bullet}" for bullet in bullets))


def _render_description_groups_cards(
    groups: list[tuple[str, list[tuple[str, list[str]]]]],
    *,
    empty_caption: bool = True,
) -> None:
    cards: list[tuple[str, str, list[str]]] = []
    for dimension_label, rows in groups or []:
        for name, bullets in rows:
            cards.append((dimension_label, name, bullets))
    if not cards:
        if empty_caption:
            st.caption("ยังไม่มีข้อความสรุปที่ใช้งานได้ในแคช")
        return
    visible_cards = cards[:8]
    remaining_cards = cards[8:]
    _render_description_card_grid(visible_cards)
    if remaining_cards:
        with st.expander(
            f"ดูหมวดเพิ่มเติม (อีก {len(remaining_cards)} หมวด)", expanded=False
        ):
            _render_description_card_grid(remaining_cards)


def _render_product_description_groups(
    record: dict, allowed_categories: dict | None = None
) -> None:
    groups = _product_description_groups(record, allowed_categories)
    _render_description_groups_cards(groups, empty_caption=True)


def _extra_product_description_groups(
    record: dict,
) -> list[tuple[str, list[tuple[str, list[str]]]]]:
    """Groups that match neither PRODUCT_SERVICE nor SEGMENT (Section 1 only)."""
    summaries = record.get("summaries") or {}
    if not isinstance(summaries, dict) or not summaries:
        return []
    categories = record.get("categories") or {}
    if not isinstance(categories, dict):
        categories = {}
    nested = any(isinstance(value, dict) for value in summaries.values())
    groups: list[tuple[str, list[tuple[str, list[str]]]]] = []
    if nested:
        for dimension, raw_dimension in summaries.items():
            dim_key = str(dimension or "").strip()
            if dim_key.upper() in ("PRODUCT_SERVICE", "SEGMENT"):
                continue
            if not isinstance(raw_dimension, dict):
                continue
            allowed_names = [
                str(name) for name in (categories.get(dim_key) or raw_dimension.keys())
                if str(name or "").strip()
            ]
            norm = {_desc_norm_key(k): v for k, v in raw_dimension.items()}
            rows: list[tuple[str, list[str]]] = []
            for name in allowed_names:
                value = raw_dimension.get(name)
                if value is None:
                    value = norm.get(_desc_norm_key(name))
                if isinstance(value, str):
                    value = [value]
                if isinstance(value, list):
                    bullets = [str(item).strip() for item in value if str(item).strip()]
                    if bullets:
                        rows.append((name, bullets))
            if rows:
                groups.append((dim_key, rows))
        return groups
    # Legacy flat summaries: show only entries not belonging to standard dims.
    standard_names = set()
    for dim in ("PRODUCT_SERVICE", "SEGMENT"):
        standard_names.update(
            _desc_norm_key(name) for name in (categories.get(dim) or [])
        )
    rows = []
    for name, value in summaries.items():
        if _desc_norm_key(name) in standard_names:
            continue
        if isinstance(value, str):
            value = [value]
        if isinstance(value, list):
            bullets = [str(item).strip() for item in value if str(item).strip()]
            if bullets:
                rows.append((str(name), bullets))
    if rows:
        groups.append(("", rows))
    return groups


def load_product_description_record(ticker: str) -> dict | None:
    meta = load_latest_annual_filing_metadata(ticker) or {}
    accession = str(meta.get("accession_number") or "").strip()
    record = (
        product_summary.load_cached_summary(ticker, accession)
        if accession else None
    )
    if record is None and not accession:
        record = product_summary.get_latest_cached_summary(ticker)
    return record


def get_active_description_categories(
    ticker: str, dimension: str | None = None
) -> dict[str, list[str]]:
    conn = get_connection()
    try:
        categories = product_summary.get_revenue_segment_categories(
            ticker, conn=conn
        )
    finally:
        conn.close()
    if dimension:
        return {dimension: list(categories.get(dimension) or [])}
    return categories


def render_dimension_description_block(
    ticker: str, dimension: str, heading: str
) -> None:
    record = load_product_description_record(ticker)
    if record is None:
        return
    allowed = get_active_description_categories(ticker, dimension)
    if not (allowed.get(dimension) or []):
        record_categories = record.get("categories") or {}
        if isinstance(record_categories, dict) and record_categories.get(dimension):
            allowed = {dimension: list(record_categories.get(dimension) or [])}
    groups = _product_description_groups(record, allowed)
    if not groups:
        return
    st.markdown(f"#### {heading}")
    _render_product_description_groups(record, allowed)


def _run_product_description_progress(ticker: str) -> dict:
    progress_placeholder = st.empty()

    def _progress(percent: int, step_label: str) -> None:
        try:
            with progress_placeholder.container():
                st.progress(int(percent), text=step_label)
                st.caption(step_label)
        except Exception:
            pass

    try:
        return _generate_product_description(
            ticker, progress_callback=_progress
        )
    finally:
        try:
            progress_placeholder.empty()
        except Exception:
            pass


def render_product_descriptions(
    ticker: str, allowed_categories: dict | None = None,
    show_cards: bool = True,
) -> None:
    st.markdown(f"#### {PRODUCT_DESCRIPTION_HEADING}")
    meta = load_latest_annual_filing_metadata(ticker) or {}
    accession = str(meta.get("accession_number") or "").strip()
    cached_record = (
        product_summary.load_cached_summary(ticker, accession)
        if accession else None
    )
    if cached_record is None and not accession:
        cached_record = product_summary.get_latest_cached_summary(ticker)
    if cached_record is not None:
        update_clicked = (not is_read_only()) and st.button(
            "สรุป/อัปเดตคำอธิบาย (Local AI)",
            key=f"product_desc_update_{ticker}",
            help="สร้างคำอธิบายสินค้า/บริการจากรายงาน 10-K / 20-F ใหม่ด้วย Local AI",
        )
        if update_clicked:
            result = _run_product_description_progress(ticker)
            if result.get("ok") and result.get("record"):
                cached_record = result["record"]
            else:
                st.info(result.get("message")
                        or product_summary.OFFLINE_MESSAGE)
        if cached_record is not None:
            st.caption(
                f"{PRODUCT_DESCRIPTION_BADGE} · "
                f"{cached_record.get('form_type') or meta.get('form_type') or '10-K / 20-F'} · "
                f"{cached_record.get('filing_date') or meta.get('filed_date') or 'N/A'} · "
                f"{cached_record.get('model') or 'Local AI'}"
            )
            if show_cards:
                _render_product_description_groups(
                    cached_record, allowed_categories
                )
            else:
                extra_groups = _extra_product_description_groups(cached_record)
                if extra_groups:
                    _render_description_groups_cards(
                        extra_groups, empty_caption=False
                    )
        return
    generate_clicked = (not is_read_only()) and st.button(
        "สรุป/อัปเดตคำอธิบาย (Local AI)",
        key=f"product_desc_generate_{ticker}",
        help="อ่าน Item 1 Business / Item 4 ของรายงานประจำปีและสรุปด้วย Local AI",
    )
    if generate_clicked:
        result = _run_product_description_progress(ticker)
        if result.get("ok") and result.get("record"):
            cached_record = result["record"]
            st.caption(
                f"{PRODUCT_DESCRIPTION_BADGE} · "
                f"{cached_record.get('form_type') or meta.get('form_type') or '10-K / 20-F'} · "
                f"{cached_record.get('filing_date') or meta.get('filed_date') or 'N/A'} · "
                f"{cached_record.get('model') or 'Local AI'}"
            )
            if show_cards:
                _render_product_description_groups(
                    cached_record, allowed_categories
                )
            else:
                extra_groups = _extra_product_description_groups(cached_record)
                if extra_groups:
                    _render_description_groups_cards(
                        extra_groups, empty_caption=False
                    )
            return
        st.info(result.get("message") or product_summary.OFFLINE_MESSAGE)
    llm_info = product_summary.detect_local_llm()
    if llm_info is None:
        st.info(product_summary.OFFLINE_MESSAGE)
    else:
        st.caption(
            f"พบ Local AI: {llm_info.get('provider')} · "
            f"{llm_info.get('model')} (ยังไม่มีคำอธิบายในแคช)"
        )


def render_product_showcase(ticker: str) -> None:
    st.markdown("### 1. สัดส่วนโครงสร้างรายได้ล่าสุด (Revenue Mix)")
    analysis = load_segment_analysis(ticker)
    cards = load_product_showcase_cards(ticker)
    cards_by_segment = {
        (card.get("linked_segment_name") or "").lower(): card for card in cards
    }
    dimension = next(
        (dim for dim in ("PRODUCT_SERVICE", "SEGMENT")
         if analysis.get("revenue_mix", {}).get(dim, {}).get("rows")),
        None,
    )
    allowed_mix_categories: dict[str, list[str]] | None = None
    if dimension is None:
        st.info("SEC ยังไม่เปิดเผย Revenue Mix ที่มีรายได้เป็นบวกในปีล่าสุด")
    else:
        st.caption(f"มุมมอง: {SEGMENT_DIMENSION_LABELS.get(dimension, dimension)} "
                   "— แยกหัวข้อ Product / Service และ Business Segments ด้านล่าง")
        mix = analysis["revenue_mix"][dimension]
        rows = mix["rows"]
        allowed_mix_categories = {
            dimension: [
                str(row.get("segment_name")) for row in rows
                if str(row.get("segment_name") or "").strip()
            ]
        }
        left, right = st.columns([1.1, 1])
        with left:
            pie = build_revenue_mix_donut(rows, dimension)
            st.plotly_chart(_style_fin_fig(pie, hover_unified=False),
                            use_container_width=True, theme=None)
        with right:
            table_rows = []
            for row in rows:
                card = cards_by_segment.get((row["segment_name"] or "").lower(), {})
                table_rows.append({
                    "กลุ่มธุรกิจ / สินค้า": row["segment_name"],
                    "Revenue Model": card.get("revenue_model") or "N/A",
                    "รายได้ปีล่าสุด": format_enterprise_value(row.get("revenue")),
                    "สัดส่วน (%)": f"{row.get('pie_share_pct'):,.2f}%"
                    if row.get("pie_share_pct") is not None else "N/A",
                    "YoY (%)": f"{row.get('yoy_pct'):,.2f}%"
                    if row.get("yoy_pct") is not None else "N/A",
                })
            st.markdown(f"**สรุปสัดส่วนรายได้ปี {str(mix['period_end'])[:4]}**")
            st.dataframe(pd.DataFrame(table_rows), hide_index=True)
            adjustments = mix.get("adjustments_eliminations", [])
            if adjustments:
                notes = "; ".join(
                    f"{item['segment_name']}: {format_enterprise_value(item.get('revenue'))}"
                    f" ({item.get('reason', 'N/A')})"
                    for item in adjustments
                )
                st.caption(f"หมายเหตุ — รายการที่ตัดออกจากพาย: {notes}")
            else:
                st.caption("ไม่มีรายการหักล้าง/ศูนย์ที่ต้องแสดงเพิ่มเติม")
    # Full-width Section 1 control header only (standard PRODUCT_SERVICE /
    # SEGMENT cards render once under Sections 2 / Segment OI; extra unknown
    # cached groups may still show here).
    render_product_descriptions(
        ticker, allowed_categories=allowed_mix_categories, show_cards=False
    )

SEGMENT_BAR_PALETTE = (
    "#38BDF8", "#22C55E", "#F59E0B", "#A855F7", "#EF4444", "#14B8A6",
    "#F97316", "#6366F1", "#EC4899", "#84CC16", "#0EA5E9", "#8B5CF6",
)


def _dimension_bar_colors(segments) -> dict[str, str]:
    return {
        str(segment): SEGMENT_BAR_PALETTE[index % len(SEGMENT_BAR_PALETTE)]
        for index, segment in enumerate(segments)
    }


def _segment_value_series(analysis: dict, dimension_type: str) -> pd.DataFrame:
    rows = [row for row in analysis.get("rows", [])
            if row.get("dimension_type") == dimension_type
            and row.get("period_type") == "FY"
            and (row.get("revenue_usd") is not None
                 or row.get("revenue") is not None)]
    if not rows:
        return pd.DataFrame()
    periods = sorted({str(row["period_end"]) for row in rows})[-5:]

    def _usd_millions(row: dict) -> float | None:
        value = row.get("revenue_usd")
        if value is None:
            value = row.get("revenue")
        if value is None:
            return None
        return float(value) / 1_000_000.0

    data = pd.DataFrame([
        {
            "Period": str(row["period_end"]),
            "Segment": row["segment_name"],
            "Revenue (USD Millions)": _usd_millions(row),
        }
        for row in rows if str(row["period_end"]) in periods
    ]).dropna(subset=["Revenue (USD Millions)"])
    if data.empty:
        return pd.DataFrame()
    pivot = data.pivot_table(
        index="Period", columns="Segment",
        values="Revenue (USD Millions)", aggfunc="sum", sort=False,
    )
    ordered = [name for name in analysis.get("segment_orders", {}).get(dimension_type, [])
               if name in pivot.columns]
    ordered += [name for name in pivot.columns if name not in ordered]
    # Chronological left-to-right fiscal period ordering.
    return pivot.reindex(periods)[ordered]


def render_dimension_structure(ticker: str, dimension: str, heading: str,
                               empty_message: str) -> None:
    st.markdown(heading)
    analysis = load_segment_analysis(ticker)
    values = _segment_value_series(analysis, dimension)
    if values.empty:
        st.info(empty_message)
        return
    dimension_label = SEGMENT_DIMENSION_LABELS.get(dimension, dimension)
    colors = _dimension_bar_colors(values.columns)
    periods = [str(period) for period in values.index]
    totals = values.sum(axis=1).replace(0, np.nan)
    shares = values.div(totals, axis=0) * 100.0
    fig = go.Figure()
    for segment in values.columns:
        segment_name = str(segment)
        segment_shares = shares[segment].tolist()
        fig.add_trace(go.Bar(
            name=segment_name,
            x=periods,
            y=values[segment].tolist(),
            marker_color=colors[segment_name],
            customdata=segment_shares,
            hovertemplate=(
                f"<b>{html.escape(segment_name)}</b><br>"
                "Fiscal Period: %{x}<br>"
                "Revenue: $%{y:,.2f}M (USD Millions)<br>"
                "Share of Period Total: %{customdata:.2f}%<extra></extra>"
            ),
        ))
    fig.update_layout(
        barmode="group",
        bargap=0.22,
        bargroupgap=0.08,
        height=380,
        title=f"{dimension_label} — Revenue (USD Millions)",
        xaxis_title="Fiscal Period",
        yaxis_title="Revenue (USD Millions)",
        xaxis=dict(
            type="category",
            categoryorder="array",
            categoryarray=periods,
            automargin=True,
        ),
        yaxis=dict(automargin=True),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            traceorder="normal", bgcolor="rgba(0,0,0,0)",
        ),
    )
    st.plotly_chart(_style_fin_fig(fig), use_container_width=True, theme=None)
    share_fig = go.Figure()
    for segment in shares.columns:
        segment_name = str(segment)
        segment_revenue = values[segment].tolist()
        share_fig.add_trace(go.Bar(
            name=segment_name,
            x=periods,
            y=shares[segment].tolist(),
            marker_color=colors[segment_name],
            customdata=segment_revenue,
            text=[f"{value:,.1f}%" if pd.notna(value) else ""
                  for value in shares[segment]],
            textposition="outside",
            hovertemplate=(
                f"<b>{html.escape(segment_name)}</b><br>"
                "Fiscal Period: %{x}<br>"
                "Revenue: $%{customdata:,.2f}M (USD Millions)<br>"
                "Share of Period Total: %{y:.2f}%<extra></extra>"
            ),
        ))
    share_fig.update_layout(
        barmode="group",
        bargap=0.22,
        bargroupgap=0.08,
        height=340,
        title=f"{dimension_label} — % Share",
        xaxis_title="Fiscal Period",
        yaxis_title="% Share of Period Total",
        xaxis=dict(
            type="category",
            categoryorder="array",
            categoryarray=periods,
            automargin=True,
        ),
        yaxis=dict(automargin=True),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            traceorder="normal", bgcolor="rgba(0,0,0,0)",
        ),
    )
    st.plotly_chart(_style_fin_fig(share_fig), use_container_width=True, theme=None)
    st.caption(
        "หน่วยรายได้: USD Millions (แปลง FX เป็น USD) · "
        "hover แสดงมูลค่า USD Millions และ % share ของยอดรวมในปีนั้น"
    )


def build_geographic_choropleth(map_data: list[dict]):
    """Build a natural-earth choropleth from SEC geographic rows."""
    mapped = [row for row in map_data if row.get("iso3")]
    if not mapped:
        return None
    map_frame = pd.DataFrame(mapped)
    map_frame["map_value"] = map_frame["share_pct"].where(
        map_frame["share_pct"].notna(), 0.0
    )
    choropleth = px.choropleth(
        map_frame,
        locations="iso3",
        color="map_value",
        hover_name="sec_region_label",
        hover_data={
            "sec_region_label": True,
            "revenue": ":,.0f",
            "share_pct": ":.2f",
            "iso3": False,
            "map_value": False,
        },
        color_continuous_scale="Blues",
        projection="natural earth",
        labels={"map_value": "% Share"},
    )
    choropleth.update_layout(
        height=500,
        margin=dict(t=30, b=20, l=10, r=10),
        coloraxis_colorbar_title="% Share",
    )
    return choropleth


def build_geographical_revenue_map_data(data: dict) -> list[dict]:
    """Map latest-FY country-level geographical revenue to ISO-3 polygons.

    Skips Other/unallocated/elimination and broad-region rows; never raises.
    """
    mapped: list[dict] = []
    seen_iso: set[str] = set()
    for row in (data or {}).get("rows", []) or []:
        name = str(row.get("segment_name") or row.get("region") or "").strip()
        if not name:
            continue
        key = " ".join(name.lower().replace("&", "and").split())
        if any(token in key for token in
               ("other", "unallocated", "elimination", "consolidat")):
            continue
        iso3 = GEO_COUNTRY_ISO3.get(key)
        if not iso3:
            # Allow names like "United States (US)" -> normalize punctuation.
            cleaned = re.sub(r"[^a-z0-9 ]+", " ", key)
            cleaned = " ".join(cleaned.split())
            iso3 = GEO_COUNTRY_ISO3.get(cleaned)
        if not iso3 or iso3 in seen_iso:
            continue
        latest_revenue = row.get("latest_revenue_usd_millions")
        latest_share = row.get("latest_share_pct")
        if latest_revenue is None and latest_share is None:
            continue
        seen_iso.add(iso3)
        mapped.append({
            "iso3": iso3,
            "country": name,
            "country_name": name,
            "sec_region_label": name,
            "revenue": latest_revenue,
            "revenue_usd_millions": latest_revenue,
            "share_pct": latest_share,
            "latest_share_pct": latest_share,
        })
    return mapped


def build_geographical_revenue_choropleth(map_data: list[dict]):
    """Natural-earth world choropleth for latest FY country revenue/share."""
    _t = _pt()
    mapped = [row for row in (map_data or []) if row.get("iso3")]
    if not mapped:
        return None
    locations = [row["iso3"] for row in mapped]
    shares = [
        float(row["share_pct"]) if row.get("share_pct") is not None else 0.0
        for row in mapped
    ]
    customdata = [
        [
            row.get("country") or row.get("sec_region_label") or row["iso3"],
            (float(row["revenue"]) if row.get("revenue") is not None else 0.0),
            (float(row["share_pct"]) if row.get("share_pct") is not None else 0.0),
        ]
        for row in mapped
    ]
    fig = go.Figure(go.Choropleth(
        locations=locations,
        z=shares,
        customdata=customdata,
        colorscale="Blues",
        marker_line_width=0.4,
        marker_line_color=_t["geo-marker-line"],
        colorbar=dict(title="Share (%)"),
        hovertemplate=(
            "Country: %{customdata[0]}<br>"
            "Revenue ($M): %{customdata[1]:,.2f}<br>"
            "Share (%): %{customdata[2]:.2f}%<extra></extra>"
        ),
    ))
    fig.update_layout(
        title="Geographical Revenue — Latest FY (USD Millions & Share)",
        height=500,
        margin=dict(t=40, b=20, l=10, r=10),
        geo=dict(
            projection=dict(type="natural earth"),
            showframe=False,
            bgcolor="rgba(0,0,0,0)",
            landcolor=_t["geo-land"],
            oceancolor="rgba(0,0,0,0)",
            showocean=False,
            countrycolor=_t["border-slate"],
        ),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


OTHER_COUNTRIES_RESIDUAL_LABEL = "Other Countries (Unallocated)"


def _geo_residual_is_other_label(name: str) -> bool:
    lowered = str(name or "").strip().lower()
    return any(token in lowered for token in
               ("other", "unallocated", "elimination", "consolidat"))


def _geo_residual_is_individual_country(name: str) -> bool:
    label = str(name or "").strip()
    if not label or _geo_residual_is_other_label(label):
        return False
    try:
        return geography_member_level(label) == "country"
    except Exception:
        return False


def _consolidated_revenue_map(conn, ticker: str) -> dict:
    """Return annual consolidated SEC revenue in USD keyed by period/year."""
    ticker = str(ticker or "").strip().upper()
    by_end: dict[str, float] = {}
    by_year: dict[int, float] = {}
    if conn is None or not ticker:
        return {"by_end": by_end, "by_year": by_year}
    try:
        rows = conn.execute(
            "SELECT period_end_date, fiscal_year, value_usd"
            " FROM canonical_financials WHERE UPPER(ticker)=?"
            " AND statement_type='IS' AND line_item='revenue'"
            " AND period_type='Y' AND value_usd IS NOT NULL"
            " ORDER BY period_end_date ASC",
            (ticker,),
        ).fetchall()
    except Exception:
        return {"by_end": by_end, "by_year": by_year}
    for row in rows:
        try:
            value = float(row["value_usd"] if hasattr(row, "keys") else row[2])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value) or value <= 0:
            continue
        end = str(row["period_end_date"] if hasattr(row, "keys") else row[0] or "")[:10]
        if end:
            by_end[end] = value
        try:
            fy_raw = row["fiscal_year"] if hasattr(row, "keys") else row[1]
            if fy_raw is not None:
                by_year[int(fy_raw)] = value
        except (TypeError, ValueError):
            pass
    return {"by_end": by_end, "by_year": by_year}


def reconcile_geographical_revenue_with_total(
    data: dict | None,
    ticker: str | None = None,
    conn=None,
    revenue_by_period: dict | None = None,
) -> dict:
    """Append 'Other Countries (Unallocated)' when disclosed countries <95%.

    Compares the sum of disclosed geographical revenue rows for each fiscal
    year with SEC Consolidated Revenue from canonical_financials. Latest %
    Mix is recomputed against total reconciled revenue. The residual row is
    deliberately an Other/Unallocated label so map markers skip it.
    """
    if not isinstance(data, dict) or not data.get("has_data", True):
        return data or {}
    source_rows = data.get("rows") or []
    if not isinstance(source_rows, list) or not source_rows:
        return data

    rows = []
    for raw_row in source_rows:
        if not isinstance(raw_row, dict):
            continue
        row = dict(raw_row)
        row_name = str(row.get("segment_name") or "")
        if row_name.strip() == OTHER_COUNTRIES_RESIDUAL_LABEL:
            continue
        if _geo_residual_is_other_label(row_name):
            pass
        row_values = row.get("values_usd_millions")
        row["values_usd_millions"] = dict(row_values) if isinstance(row_values, dict) else {}
        rows.append(row)
    if not rows:
        return data

    periods: list[str] = []
    raw_periods = data.get("periods")
    if isinstance(raw_periods, (list, tuple)):
        periods = [str(period) for period in raw_periods]
    if not periods:
        values_frame = data.get("values_usd_millions")
        if isinstance(values_frame, pd.DataFrame) and not values_frame.empty:
            periods = [str(period) for period in values_frame.index]
    if not periods:
        period_set = set()
        for row in rows:
            period_set.update(str(period) for period in row["values_usd_millions"].keys())
        periods = sorted(period_set)
    if not periods:
        return data
    latest_period = str(data.get("latest_period") or periods[-1])
    if latest_period not in periods:
        latest_period = periods[-1]

    if revenue_by_period is not None and isinstance(revenue_by_period, dict):
        if isinstance(revenue_by_period.get("by_end"), dict):
            revenue_map = {
                "by_end": {
                    str(key)[:10]: float(value)
                    for key, value in revenue_by_period.get("by_end", {}).items()
                    if value is not None
                },
                "by_year": dict(revenue_by_period.get("by_year") or {}),
            }
        else:
            by_end = {}
            by_year = {}
            for key, value in revenue_by_period.items():
                if value is None:
                    continue
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                end_key = str(key)[:10]
                by_end[end_key] = numeric
                year_match = re.search(r"((?:19|20)\d{2})", end_key)
                if year_match:
                    by_year[int(year_match.group(1))] = numeric
            revenue_map = {"by_end": by_end, "by_year": by_year}
    else:
        revenue_map = _consolidated_revenue_map(conn, str(ticker or data.get("ticker") or ""))

    def _consolidated_millions(period: str) -> float | None:
        end_value = (revenue_map.get("by_end") or {}).get(period[:10])
        if end_value is not None:
            return float(end_value) / 1_000_000.0
        year_match = re.search(r"((?:19|20)\d{2})", period)
        if year_match:
            year_value = (revenue_map.get("by_year") or {}).get(int(year_match.group(1)))
            if year_value is not None:
                try:
                    return float(year_value) / 1_000_000.0
                except (TypeError, ValueError):
                    return None
        return None

    residual_by_period: dict[str, float] = {}
    for period in periods:
        disclosed_sum_m = 0.0
        has_disclosed_country = False
        for row in rows:
            value = row["values_usd_millions"].get(period)
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if numeric <= 0:
                continue
            disclosed_sum_m += numeric
            if _geo_residual_is_individual_country(str(row.get("segment_name") or "")):
                has_disclosed_country = True
        if disclosed_sum_m <= 0 or not has_disclosed_country:
            continue
        consolidated_m = _consolidated_millions(period)
        if consolidated_m is None or consolidated_m <= 0:
            continue
        if disclosed_sum_m < 0.95 * consolidated_m:
            residual_m = consolidated_m - disclosed_sum_m
            if residual_m > 0:
                residual_by_period[period] = residual_m

    for row in rows:
        latest_value = row["values_usd_millions"].get(latest_period)
        if latest_value is None:
            row["latest_share_pct"] = row.get("latest_share_pct")
        else:
            row["latest_share_pct"] = row.get("latest_share_pct")

    if not residual_by_period:
        data["rows"] = rows
        return data

    residual_values = {
        period: residual_by_period.get(period) for period in periods
    }
    residual_row = {
        "segment_name": OTHER_COUNTRIES_RESIDUAL_LABEL,
        "region": OTHER_COUNTRIES_RESIDUAL_LABEL,
        "values_usd_millions": residual_values,
        "latest_revenue_usd_millions": residual_values.get(latest_period),
        "latest_share_pct": None,
        "yoy_pct": None,
        "is_residual": True,
    }
    prior_period = periods[-2] if len(periods) >= 2 else None
    if (prior_period is not None
            and residual_values.get(latest_period) is not None
            and residual_values.get(prior_period) not in (None, 0)):
        residual_row["yoy_pct"] = (
            (float(residual_values[latest_period])
             / float(residual_values[prior_period]) - 1.0) * 100.0
        )
    rows.append(residual_row)

    latest_total = 0.0
    for row in rows:
        latest_value = row["values_usd_millions"].get(latest_period)
        if latest_value is not None:
            try:
                latest_total += float(latest_value)
            except (TypeError, ValueError):
                pass
    for row in rows:
        latest_value = row["values_usd_millions"].get(latest_period)
        if latest_value is not None and latest_total > 0:
            row["latest_share_pct"] = float(latest_value) / latest_total * 100.0
        else:
            row["latest_share_pct"] = None

    region_names = [
        str(row.get("segment_name") or row.get("region") or "").strip()
        for row in rows
    ]
    data["regions"] = [name for name in region_names if name]
    data["rows"] = rows
    data["periods"] = periods
    data["latest_period"] = latest_period
    data["values_usd_millions"] = pd.DataFrame(
        {
            str(row.get("segment_name") or ""): [
                row["values_usd_millions"].get(period) for period in periods
            ]
            for row in rows
        },
        index=periods,
    )
    data["values_usd_millions"].index.name = "period_end"
    return data


def load_geographical_revenue(ticker: str, years: int = 5) -> dict:
    """Load annual geographical revenue breakdown (USD Millions, mix, YoY)."""
    conn = get_connection()
    try:
        data = compute_geographical_revenue(conn, ticker, years=years)
        return reconcile_geographical_revenue_with_total(data, ticker, conn=conn)
    finally:
        conn.close()


def render_geographical_revenue(ticker: str) -> None:
    st.markdown("### 4. โครงสร้างรายได้แยกตามภูมิภาค (Geographical Revenue)")
    data = load_geographical_revenue(ticker, years=5)
    if data and not any(
        str(row.get("segment_name") or "") == OTHER_COUNTRIES_RESIDUAL_LABEL
        for row in (data.get("rows") or [])
    ):
        try:
            conn = get_connection()
            try:
                data = reconcile_geographical_revenue_with_total(
                    data, ticker, conn=conn
                )
            finally:
                conn.close()
        except Exception:
            pass
    if not data.get("has_data") or not data.get("periods"):
        st.info("SEC ไม่ได้เปิดเผยข้อมูล Geographical Revenue สำหรับหุ้นนี้")
        return
    values = data.get("values_usd_millions")
    if values is None or values.empty or values.dropna(how="all").empty:
        st.info("SEC ไม่ได้เปิดเผยข้อมูล Geographical Revenue สำหรับหุ้นนี้")
        return
    regions = [str(column) for column in values.columns]
    periods = [str(period) for period in values.index]

    # 1) World Choropleth Map — latest FY country-level revenue/share.
    map_data = build_geographical_revenue_map_data(data)
    if map_data:
        choropleth = build_geographical_revenue_choropleth(map_data)
        if choropleth is not None:
            st.plotly_chart(_style_fin_fig(choropleth, hover_unified=False),
                            use_container_width=True, theme=None)
    else:
        st.caption(
            "ไม่พบประเทศที่แมปบนแผนที่ได้ (ข้อมูลภูมิภาคเป็น broad regions หรือ Other) "
            "— แสดงกราฟและตารางด้านล่างแทน"
        )

    # 2) Grouped Bar Chart — multi-year countries/regions including Other.
    colors = _dimension_bar_colors(regions)
    totals = values.sum(axis=1).replace(0, np.nan)
    shares = values.div(totals, axis=0) * 100.0
    fig = go.Figure()
    for region in regions:
        region_shares = shares[region].tolist()
        fig.add_trace(go.Bar(
            name=region,
            x=periods,
            y=values[region].tolist(),
            marker_color=colors[region],
            customdata=region_shares,
            hovertemplate=(
                f"<b>{html.escape(region)}</b><br>"
                "Fiscal Period: %{x}<br>"
                "Revenue: $%{y:,.2f}M (USD Millions)<br>"
                "Share of Period Total: %{customdata:.2f}%<extra></extra>"
            ),
        ))
    fig.update_layout(
        barmode="group",
        bargap=0.22,
        bargroupgap=0.08,
        height=380,
        title="Geographical Revenue — Revenue (USD Millions)",
        xaxis_title="Fiscal Period",
        yaxis_title="Revenue (USD Millions)",
        xaxis=dict(
            type="category",
            categoryorder="array",
            categoryarray=periods,
            automargin=True,
        ),
        yaxis=dict(automargin=True),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            traceorder="normal", bgcolor="rgba(0,0,0,0)",
        ),
    )
    st.plotly_chart(_style_fin_fig(fig), use_container_width=True, theme=None)

    has_residual_row = any(
        str(row.get("segment_name") or "") == OTHER_COUNTRIES_RESIDUAL_LABEL
        for row in (data.get("rows") or [])
    )
    if has_residual_row:
        st.caption(
            "Other Countries (Unallocated) = Consolidated Revenue − "
            "Sum(Disclosed Countries); Latest % Mix คำนวณจากรายได้รวมที่ reconcile แล้ว "
            "· ไม่แสดงบนแผนที่ประเทศ"
        )

    # 3) Breakdown Table — historical annual USD Millions/mix/YoY.
    latest_period = str(data.get("latest_period") or periods[-1])
    table_rows = []
    for row in data.get("rows", []):
        latest_value = row.get("latest_revenue_usd_millions")
        latest_share = row.get("latest_share_pct")
        yoy_pct = row.get("yoy_pct")
        record = {
            "ภูมิภาค / ประเทศ": row.get("segment_name"),
            "Revenue (USD Millions)": (
                f"{float(latest_value):,.2f}" if latest_value is not None else "N/A"
            ),
            "Latest % Mix": (
                f"{float(latest_share):,.2f}%" if latest_share is not None else "N/A"
            ),
            "YoY (%)": (
                f"{float(yoy_pct):,.2f}%" if yoy_pct is not None else "N/A"
            ),
        }
        values_by_period = row.get("values_usd_millions") or {}
        for period in periods:
            value = values_by_period.get(period)
            record[f"FY {period[:4]}"] = (
                f"{float(value):,.2f}" if value is not None else "N/A"
            )
        table_rows.append(record)
    if table_rows:
        frame = pd.DataFrame(table_rows)
        frame = frame.loc[:, ~frame.columns.duplicated(keep="last")]
        st.dataframe(frame, hide_index=True)
    st.caption(
        f"งวดล่าสุด: {latest_period} · หน่วยรายได้: USD Millions · "
        "Latest % Mix / YoY (%) คำนวณจากยอดรวมรายได้เชิงภูมิภาคของปีนั้น · "
        "N/A = ไม่เปิดเผย/ไม่มีปีก่อนหน้า (ไม่เติม 0)"
    )
    adjustments = data.get("adjustments_eliminations") or []
    if adjustments:
        notes = "; ".join(
            f"{item.get('segment_name')}: {format_enterprise_value(item.get('revenue'), 'USD')}"
            f" ({item.get('reason', 'N/A')})"
            for item in adjustments
        )
        st.caption(f"หมายเหตุ — รายการที่ตัดออกจากกราฟ/ตาราง: {notes}")


def render_geographic_mix(ticker: str) -> None:
    """Backward-compatible alias for Section 4 Geographical Revenue."""
    render_geographical_revenue(ticker)


def render_segment_table_dimension(ticker: str, dimension: str,
                                   heading: str, empty_message: str,
                                   currency: str) -> None:
    st.markdown(heading)
    analysis = load_segment_analysis(ticker)
    rows = [row for row in analysis.get("rows", [])
            if row.get("dimension_type") == dimension]
    if not rows:
        st.info(empty_message)
        return
    fy_rows = [row for row in rows if row.get("period_type") == "FY"]
    latest_fy = max((row["period_end"] for row in fy_rows), default=None)
    quarter_rows = [row for row in rows
                    if str(row.get("period_type", "")).startswith("Q")]
    latest_quarter = max((row["period_end"] for row in quarter_rows), default=None)
    annual_periods = sorted({row["period_end"] for row in fy_rows})[-5:]

    def segment_sort_key(segment_name: str):
        annual_row = next((row for row in rows if row["segment_name"] == segment_name
                           and row["period_end"] == latest_fy), {})
        quarter_row = next((row for row in rows if row["segment_name"] == segment_name
                            and row["period_end"] == latest_quarter), {})
        annual_revenue = annual_row.get("revenue")
        quarter_revenue = quarter_row.get("revenue")
        chosen = annual_revenue if annual_revenue not in (None, 0) else quarter_revenue
        if chosen is None or chosen <= 0:
            return (True, 0.0, segment_name)
        return (False, -float(chosen), segment_name)

    def has_numeric_values(segment_name: str) -> bool:
        latest_periods = {period for period in (latest_fy, latest_quarter)
                          if period is not None}
        candidate_rows = [
            row for row in rows
            if row["segment_name"] == segment_name
            and row.get("period_end") in latest_periods
        ]
        return any(
            row.get(metric) is not None
            for row in candidate_rows
            for metric in ("revenue", "cost_of_revenue", "operating_income",
                           "segment_da", "segment_ebitda")
        )

    segments = sorted(
        {row["segment_name"] for row in rows if has_numeric_values(row["segment_name"])},
        key=segment_sort_key,
    )
    if not segments:
        st.info(empty_message)
        return
    table_rows = []
    for segment in segments:
        q = next((row for row in rows if row["segment_name"] == segment
                  and row["period_end"] == latest_quarter), {})
        annual = next((row for row in rows if row["segment_name"] == segment
                       and row["period_end"] == latest_fy), {})
        annual_by_period = {
            period: next((row for row in rows if row["segment_name"] == segment
                          and row["period_end"] == period), {})
            for period in annual_periods
        }
        row = {"กลุ่มธุรกิจ / สินค้า": segment}
        row["Latest Quarter Revenue"] = format_enterprise_value(
            q.get("revenue_usd"), "USD"
        )
        row["YoY (%)"] = format_percent_points(q.get("yoy_pct"))
        for period in annual_periods:
            row[f"FY {str(period)[:4]}"] = format_enterprise_value(
                annual_by_period[period].get("revenue_usd"), "USD"
            )
        share = q.get("pie_share_pct") if q else annual.get("pie_share_pct")
        gross = q.get("gross_margin_pct") if q else annual.get("gross_margin_pct")
        operating = (q.get("operating_margin_pct") if q
                     else annual.get("operating_margin_pct"))
        ebitda_usd = (
            q.get("segment_ebitda_usd") if q else annual.get("segment_ebitda_usd")
        )
        row.update({
            "Latest FY Revenue": format_enterprise_value(
                annual.get("revenue_usd"), "USD"
            ),
            "3Y CAGR (%)": format_percent_points(annual.get("cagr_3y_pct")),
            "Share (%)": format_percent_points(share),
            "Gross Margin (%)": format_percent_points(gross),
            "Operating Margin (%)": format_percent_points(operating),
            "Segment Adjusted EBITDA": format_enterprise_value(ebitda_usd, "USD"),
        })
        table_rows.append(row)
    st.dataframe(pd.DataFrame(table_rows), hide_index=True)
    st.caption(
        "หน่วยตัวเลขทางการเงิน: USD (ดอลลาร์สหรัฐ) · แปลงด้วยอัตราแลกเปลี่ยนเฉลี่ยรายงวด "
        "(Period-average FX) จาก canonical_financials flow rows (USD reporting = 1.0) · "
        "คอลัมน์ % คำนวณจากสกุลเงินต้นทาง"
    )


def render_segment_table(ticker: str) -> None:
    st.markdown("### 5. ตารางเปรียบเทียบยอดขายและมาร์จิ้นรายกลุ่ม (Revenue & Margin — USD)")
    render_segment_table_dimension(
        ticker, "PRODUCT_SERVICE",
        "#### 5.1 แยกตามสินค้าและบริการ (Product / Service)",
        "SEC ไม่ได้เปิดเผยข้อมูล PRODUCT_SERVICE สำหรับตารางนี้",
        "USD",
    )
    render_segment_table_dimension(
        ticker, "SEGMENT",
        "#### 5.2 แยกตามสายธุรกิจ (Business Segments)",
        "SEC ไม่ได้เปิดเผยข้อมูล Business Segments สำหรับตารางนี้",
        "USD",
    )

def _format_kpi_number(value, unit: str | None) -> str:
    if value is None:
        return "N/A"
    try:
        if math.isnan(float(value)):
            return "N/A"
    except (TypeError, ValueError):
        return "N/A"
    unit_text = str(unit or "")
    if unit_text.upper() in {"USD", "EUR", "TWD", "NOK", "GBP", "JPY"}:
        return format_enterprise_value(value, unit_text)
    return f"{float(value):,.2f}"


_EXCLUDED_OPERATIONAL_KPI_TOKENS = (
    "restructur",
    "positionseliminated",
    "headcount",
    "employeecount",
    "numberofemployees",
    "numberofemployee",
    "employee",
)


def _is_excluded_operational_kpi(
    kpi_name: str, source_note: str = "", unit: str = ""
) -> bool:
    """Exclude restructuring / headcount / employee metrics from KPI table."""
    haystack = re.sub(
        r"[^a-z0-9]", "",
        f"{kpi_name} {source_note} {unit}".lower(),
    )
    if any(token in haystack for token in _EXCLUDED_OPERATIONAL_KPI_TOKENS):
        return True
    unit_lower = str(unit or "").strip().lower()
    return unit_lower in {
        "person", "persons", "employee", "employees", "people", "headcount",
        "employee count",
    }


def _filter_operational_kpi_pivot(pivot: pd.DataFrame) -> pd.DataFrame:
    if pivot is None or pivot.empty:
        return pivot
    keep_mask = []
    for _, row in pivot.iterrows():
        exclude = _is_excluded_operational_kpi(
            str(row.get("ตัวชี้วัด (KPI)") or ""),
            str(row.get("กลุ่มธุรกิจ") or ""),
            str(row.get("หน่วย") or ""),
        ) or _is_excluded_operational_kpi(str(row.get("ตัวชี้วัด (KPI)") or ""))
        keep_mask.append(not exclude)
    return pivot.loc[keep_mask].reset_index(drop=True)


def load_backlog_rpo_note(ticker: str) -> str | None:
    record = load_product_description_record(ticker)
    if record is None:
        try:
            record = product_summary.get_latest_cached_summary(ticker)
        except Exception:
            record = None
    note = str((record or {}).get("backlog_rpo_note") or "").strip()
    return note or None


@cache_data_with_db_fingerprint(show_spinner=False)
def load_ticker_kpi_fx_map(ticker: str) -> dict:
    conn = get_connection()
    try:
        return load_kpi_fx_map(conn, ticker)
    finally:
        conn.close()


def render_segment_kpis(ticker: str, segments: list[str],
                        analysis: dict | None = None) -> None:
    st.markdown("### 6. ตัวชี้วัดเชิงปริมาณรายกลุ่ม "
                "(Segment Operational KPIs)")

    # --- 1) RPO vs Order Backlog: 2 separate USD lines inside Section 6 ---
    rpo_backlog = load_rpo_backlog_data(ticker)
    rpo_backlog_metrics = rpo_backlog.get("metrics") or {}
    st.markdown("#### RPO & Order Backlog (USD)")
    for metric_key, label_text, ratio_label in (
        ("rpo", KPI_RPO_LABEL, "RPO / Annual Revenue (x)"),
        ("backlog", KPI_BACKLOG_LABEL, "Backlog / Annual Revenue (x)"),
    ):
        metric_info = rpo_backlog_metrics.get(metric_key) or {}
        st.markdown(f"**{label_text}**")
        if metric_info.get("value") is None:
            st.info("N/A — ไม่ได้เปิดเผยข้อมูลใน XBRL")
            if metric_key == "backlog":
                backlog_note = load_backlog_rpo_note(ticker)
                if backlog_note:
                    st.markdown(
                        "**สรุปจากรายงาน 10-K / 20-F (Order Backlog / RPO):** "
                        f"{backlog_note}"
                    )
                rpo_metric = rpo_backlog_metrics.get("rpo") or {}
                if rpo_metric.get("value") is not None:
                    st.caption(
                        "บริษัทเปิดเผยข้อมูลในรูป RPO ตามมาตรฐาน ASC 606 "
                        "แทน Order Backlog แบบเดิม"
                    )
        else:
            row_cols = st.columns(3)
            row_cols[0].metric(
                "Latest ($)",
                format_enterprise_value(metric_info.get("value"), "USD"),
            )
            row_cols[1].metric(
                "YoY Growth (%)",
                format_percent_points(metric_info.get("yoy")),
            )
            row_cols[2].metric(
                ratio_label,
                format_metric(metric_info.get("ratio"), "ratio"),
            )

    st.caption(
        "Coverage Ratio: RPO / Annual Revenue (x) · "
        "Backlog / Annual Revenue (x) — ใช้รายได้รายปีล่าสุด (USD)"
    )

    # --- 2) Multi-year Pivot table (USD) ---
    rows = load_segment_kpi_rows(ticker)
    pivot = format_operational_kpis(rows, load_ticker_kpi_fx_map(ticker))
    pivot = _filter_operational_kpi_pivot(pivot)
    if pivot.empty:
        st.info("ยังไม่มี Operational KPI จาก SEC สำหรับหุ้นนี้")
    else:
        year_columns = [column for column in pivot.columns if column.startswith("FY ")]
        if not year_columns:
            st.info("ยังไม่มีข้อมูลรายปีสำหรับ Operational KPI")
        else:
            latest_year = year_columns[-1]
            st.caption(
                f"ค่าล่าสุดและ YoY จาก SEC — ตาราง Pivot "
                f"{len(year_columns)} ปีล่าสุด (USD)"
            )
            cards = []
            for _, pivot_row in pivot.iterrows():
                if pivot_row.get("ตัวชี้วัด (KPI)") in {KPI_RPO_LABEL, KPI_BACKLOG_LABEL}:
                    continue
                latest_value = pivot_row.get(latest_year)
                if latest_value is None or (
                    isinstance(latest_value, float) and math.isnan(latest_value)
                ):
                    continue
                cards.append((
                    f"{pivot_row['ตัวชี้วัด (KPI)']} — {pivot_row['กลุ่มธุรกิจ']}",
                    _format_kpi_number(latest_value, pivot_row.get("หน่วย")),
                    pivot_row.get("YoY (%)"),
                ))
            if cards:
                for start_index in range(0, len(cards), 4):
                    columns = st.columns(4)
                    for column, (label, value, yoy) in zip(
                        columns, cards[start_index:start_index + 4]
                    ):
                        if yoy is None:
                            column.metric(label, value)
                        else:
                            column.metric(label, value, delta=f"{yoy:,.2f}%")
            display = pivot.copy()
            for year in year_columns:
                display[year] = display.apply(
                    lambda row: _format_kpi_number(row.get(year), row.get("หน่วย")),
                    axis=1,
                )
            display["YoY (%)"] = display["YoY (%)"].apply(format_percent_points)
            st.dataframe(display, hide_index=True)

    # --- 3) Historical RPO & Backlog Trend Chart (USD) ---
    chart_rows = [
        row for row in (rpo_backlog.get("rows") or [])
        if row.get("line_item") in ("rpo", "backlog")
        and not _is_excluded_operational_kpi(
            str(row.get("label") or row.get("kpi_name") or ""),
            str(row.get("source_tag") or row.get("source_note") or ""),
            str(row.get("unit") or ""),
        )
    ]
    if not chart_rows:
        st.info(
            "ไม่พบข้อมูล RPO และ Backlog ใน XBRL (ไม่ได้เปิดเผยข้อมูล) — "
            "ไม่มีกราฟประวัติให้แสดง"
        )
        return
    chart_rows_sorted = sorted(
        chart_rows, key=lambda item: str(item.get("period_end_date") or "")
    )
    all_dates = sorted({str(row.get("period_end_date") or "") for row in chart_rows_sorted})
    date_to_label = {}
    for row in chart_rows_sorted:
        date_key = str(row.get("period_end_date") or "")
        if date_key:
            date_to_label[date_key] = _rpo_period_label(row)
    x_labels = [date_to_label.get(date_key, date_key) for date_key in all_dates]
    _kpi_t = _pt()
    fig = go.Figure()
    for metric_key, display_name, color in (
        ("rpo", "RPO (ASC 606)", _kpi_t["kpi-rpo"]),
        ("backlog", "Order Backlog", _kpi_t["warn"]),
    ):
        series_by_date = {
            str(row.get("period_end_date") or ""): _safe_float(row.get("value_usd"))
            for row in chart_rows_sorted if row.get("line_item") == metric_key
        }
        if not any(value is not None for value in series_by_date.values()):
            continue
        fig.add_trace(go.Scatter(
            x=x_labels,
            y=[series_by_date.get(date_key) for date_key in all_dates],
            mode="lines+markers",
            name=display_name,
            line=dict(color=color, width=3),
            marker=dict(size=8),
            connectgaps=False,
            hovertemplate="%{x}<br>$%{y:,.0f} USD<extra></extra>",
        ))
    fig.update_layout(
        title="กราฟ RPO / Backlog ย้อนหลัง",
        height=380,
        xaxis_title="Period",
        yaxis_title="USD ($)",
        legend=dict(orientation="h", y=-0.25),
        hovermode="x unified",
    )
    st.plotly_chart(_style_fin_fig(fig), use_container_width=True, theme=None)
    st.caption(
        "หน่วย USD ($) — แปลง FX จาก canonical_financials / existing FX pipeline; "
        "ไม่หารด้วย adr_ratio และไม่เติม 0 เมื่อไม่เปิดเผย"
    )
    period_entries: dict[str, dict] = {}
    for row in chart_rows_sorted:
        period_key = str(row.get("period_end_date") or _rpo_period_label(row))
        entry = period_entries.setdefault(period_key, {
            "Period": _rpo_period_label(row),
            "RPO (USD)": None,
            "Order Backlog (USD)": None,
            "_sources": set(),
        })
        value = _safe_float(row.get("value_usd"))
        if value is not None:
            if row.get("line_item") == "rpo":
                entry["RPO (USD)"] = format_enterprise_value(value, "USD")
            elif row.get("line_item") == "backlog":
                entry["Order Backlog (USD)"] = format_enterprise_value(value, "USD")
        source_name = (
            "Filing Narrative (10-K / 20-F)"
            if str(row.get("source") or "") == "filing_narrative"
            else "SEC XBRL"
        )
        entry["_sources"].add(source_name)
    breakdown_rows = []
    for period_key in sorted(period_entries):
        entry = period_entries[period_key]
        breakdown_rows.append({
            "Period": entry["Period"],
            "RPO (USD)": entry["RPO (USD)"] or "N/A",
            "Order Backlog (USD)": entry["Order Backlog (USD)"] or "N/A",
            "Source": ", ".join(sorted(entry["_sources"])),
        })
    st.markdown("#### ตารางสรุป RPO และ Order Backlog รายงวด (USD)")
    st.dataframe(pd.DataFrame(breakdown_rows), hide_index=True)


def load_financial_income_breakdown(ticker: str) -> dict:
    conn = get_connection()
    try:
        return compute_financial_income_breakdown(conn, ticker)
    finally:
        conn.close()


def _bank_currency(ticker: str) -> str:
    company = next((row for row in load_companies()
                    if row["ticker"] == ticker.upper()), {})
    return company.get("reporting_currency") or "USD"


def render_bank_income_mix(breakdown: dict, currency: str) -> None:
    st.markdown("### 1. สัดส่วนแหล่งรายได้หลัก (Income Composition Mix)")
    components = breakdown.get("components", [])
    if not components:
        st.info("SEC ไม่ได้เปิดเผย Income Composition สำหรับธนาคารนี้")
        return
    positive_rows = []
    for component in components:
        value = component.get("latest_annual")
        if value is None:
            value = component.get("latest_quarter")
        if value is not None and value > 0:
            positive_rows.append({
                "segment_name": component["component"],
                "revenue": value,
            })
    left, right = st.columns([1.1, 1])
    with left:
        if positive_rows:
            donut = build_revenue_mix_donut(
                positive_rows, "BANK_INCOME", title="Income Composition Mix"
            )
            st.plotly_chart(_style_fin_fig(donut, hover_unified=False),
                            use_container_width=True, theme=None)
        else:
            st.info("ไม่มีแหล่งรายได้ที่เป็นบวกให้แสดงใน Donut Chart")
    with right:
        rows = []
        for component in components:
            rows.append({
                "แหล่งรายได้": component["component"],
                "รายได้ปีล่าสุด": format_enterprise_value(
                    component.get("latest_annual"), currency
                ),
                "สัดส่วน (%)": format_percent_points(component.get("share_pct")),
                "YoY (%)": format_percent_points(component.get("yoy_pct")),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Income Composition จาก SEC EDGAR เท่านั้น")


def render_bank_income_trend(breakdown: dict) -> None:
    st.markdown("### 2. แนวโน้มแหล่งรายได้ (Bank Income Trend)")
    components = breakdown.get("components", [])
    annual_years = sorted({
        year for component in components
        for year, value in (component.get("annual_values") or {}).items()
        if value is not None
    })
    if not annual_years:
        st.info("SEC ไม่มีข้อมูลรายปีเพียงพอสำหรับกราฟแนวโน้มแหล่งรายได้")
        return
    years = annual_years[-5:]
    rows = []
    for year in years:
        row = {"Year": str(year)}
        for component in components:
            row[component["component"]] = (
                component.get("annual_values") or {}).get(year)
        rows.append(row)
    values = pd.DataFrame(rows).set_index("Year")
    fig = go.Figure()
    for component in components:
        column = component["component"]
        if column in values.columns:
            fig.add_trace(go.Bar(name=column, x=values.index, y=values[column]))
    fig.update_layout(barmode="stack", height=360,
                      title="Income Composition — annual",
                      legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(_style_fin_fig(fig), use_container_width=True, theme=None)
    positive = values.clip(lower=0)
    totals = positive.sum(axis=1)
    shares = positive.div(totals.replace(0, np.nan), axis=0) * 100.0
    share_fig = go.Figure()
    for component in components:
        column = component["component"]
        if column in shares.columns:
            share_fig.add_trace(go.Bar(
                name=column, x=shares.index, y=shares[column],
                text=[f"{value:,.1f}%" if pd.notna(value) else "" for value in shares[column]],
                textposition="inside",
            ))
    share_fig.update_layout(barmode="stack", height=320, title="% Share",
                            legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(_style_fin_fig(share_fig), use_container_width=True, theme=None)


def render_bank_spread(breakdown: dict, currency: str) -> None:
    st.markdown("### 3. ส่วนต่างดอกเบี้ยและการตั้งสำรอง "
                "(Interest Spread & Provisions)")
    rows = [
        ("Interest Income", breakdown.get("interest_income")),
        ("Interest Expense", breakdown.get("interest_expense")),
        ("NII", breakdown.get("nii")),
        ("Provision for Credit Losses", breakdown.get("provision_credit_losses")),
        ("Portfolio Gains/Losses", breakdown.get("portfolio_gains_losses")),
    ]
    if not any(value is not None for _, value in rows):
        st.info("SEC ไม่ได้เปิดเผย Interest Spread สำหรับธนาคารนี้")
        return
    labels = [label for label, _ in rows]
    values = [value if value is not None else 0.0 for _, value in rows]
    fig = go.Figure(go.Bar(x=labels, y=values, text=[
        format_enterprise_value(value, currency) for _, value in rows
    ], textposition="outside"))
    fig.update_layout(height=350, title="Interest Spread / Provisions",
                      margin=dict(t=40, b=80, l=20, r=20))
    st.plotly_chart(_style_fin_fig(fig), use_container_width=True, theme=None)
    table = pd.DataFrame([
        {"รายการ": label, "มูลค่าล่าสุด": format_enterprise_value(value, currency)}
        for label, value in rows
    ])
    st.dataframe(table, hide_index=True)
    st.caption(
        f"NII Margin: {format_percent_points(breakdown.get('nii_margin_pct'))} · "
        f"NIM: {format_percent_points(breakdown.get('nim_pct'))}"
    )


def render_bank_income_table(breakdown: dict, currency: str) -> None:
    st.markdown("### 5. ตารางเปรียบเทียบแหล่งรายได้และ Margin "
                "(Income & Margin)")
    components = breakdown.get("components", [])
    if not components:
        st.info("SEC ไม่ได้เปิดเผยข้อมูลตารางแหล่งรายได้สำหรับธนาคารนี้")
        return
    annual_years = [int(year) for year in breakdown.get("annual_periods", [])]
    rows = []
    for component in components:
        row = {
            "แหล่งรายได้": component["component"],
            "Latest Quarter": format_enterprise_value(
                component.get("latest_quarter"), currency),
            "Latest FY": format_enterprise_value(
                component.get("latest_annual"), currency),
        }
        for year in annual_years:
            row[f"FY {year}"] = format_enterprise_value(
                (component.get("annual_values") or {}).get(year), currency)
        row.update({
            "3Y CAGR (%)": format_percent_points(component.get("cagr_3y_pct")),
            "Share (%)": format_percent_points(component.get("share_pct")),
            "YoY (%)": format_percent_points(component.get("yoy_pct")),
            "NIM (%)": format_percent_points(breakdown.get("nim_pct")),
            "NII Margin (%)": format_percent_points(
                breakdown.get("nii_margin_pct")),
        })
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def render_bank_revenue_margin(ticker: str) -> None:
    st.subheader("เจาะลึกรายได้และมาร์จิ้น")
    if is_bdc_company(ticker):
        st.caption(f"{BDC_CAPITAL_MODEL_LABEL} — ข้อมูลจาก SEC XBRL เท่านั้น")
    else:
        st.caption("Bank / Credit / BDC — ข้อมูลจาก SEC XBRL เท่านั้น")
    breakdown = load_financial_income_breakdown(ticker)
    currency = _bank_currency(ticker)
    render_bank_income_mix(breakdown, currency)
    # Full-width AI description block directly underneath Section 1.
    render_product_descriptions(ticker)
    render_bank_income_trend(breakdown)
    render_bank_spread(breakdown, currency)
    render_geographical_revenue(ticker)
    render_bank_income_table(breakdown, currency)


_NARRATIVE_CURRENCY_MAP = {
    "US$": "USD", "$": "USD", "USD": "USD", "DOLLARS": "USD", "DOLLAR": "USD",
    "€": "EUR", "EUR": "EUR", "EUROS": "EUR", "EURO": "EUR",
    "£": "GBP", "GBP": "GBP", "¥": "JPY", "JPY": "JPY",
    "TWD": "TWD", "NT$": "TWD", "NOK": "NOK", "KR": "NOK",
    "CAD": "CAD", "AUD": "AUD", "CHF": "CHF", "CNY": "CNY",
    "HKD": "HKD", "SGD": "SGD", "KRW": "KRW", "INR": "INR",
    "BRL": "BRL", "MXN": "MXN",
}


def _normalize_narrative_currency(token: str | None, fallback: str = "USD") -> str:
    raw = str(token or "").strip()
    if not raw:
        return str(fallback or "USD").upper()
    upper = raw.upper()
    if upper in _NARRATIVE_CURRENCY_MAP:
        return _NARRATIVE_CURRENCY_MAP[upper]
    if raw in _NARRATIVE_CURRENCY_MAP:
        return _NARRATIVE_CURRENCY_MAP[raw]
    base = upper.replace(" ", "").rstrip("S")
    if base in _NARRATIVE_CURRENCY_MAP:
        return _NARRATIVE_CURRENCY_MAP[base]
    return base or "USD"


def _normalize_narrative_metric_type(point: dict) -> str | None:
    raw = str(
        point.get("metric_type") or point.get("line_item")
        or point.get("metric") or point.get("type") or ""
    ).strip().lower()
    if "rpo" in raw or "remaining performance" in raw or "performance obligation" in raw:
        return "rpo"
    if "backlog" in raw or "unfilled" in raw:
        return "backlog"
    return None


def _parse_narrative_amount(value) -> float | None:
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    raw = str(value or "").strip()
    if not raw:
        return None
    match = re.search(
        r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
        r"\s*(billion|billions|bn|million|millions|mn|thousand|thousands|k|b|m)?",
        raw, re.IGNORECASE,
    )
    if not match:
        return None
    try:
        number = float(match.group(1).replace(",", ""))
    except ValueError:
        return None
    scale = (match.group(2) or "").lower()
    multiplier = {
        "billion": 1e9, "billions": 1e9, "bn": 1e9, "b": 1e9,
        "million": 1e6, "millions": 1e6, "mn": 1e6, "m": 1e6,
        "thousand": 1e3, "thousands": 1e3, "k": 1e3,
    }.get(scale, 1.0)
    return number * multiplier


def _rpo_logical_period_key(row: dict) -> str:
    fiscal_year = _safe_int(row.get("fiscal_year"))
    if fiscal_year is None:
        for source_key in ("period_label", "period_end_date", "period_end"):
            match = re.search(r"((?:19|20)\d{2})", str(row.get(source_key) or ""))
            if match:
                fiscal_year = int(match.group(1))
                break
    fiscal_period = str(row.get("fiscal_period") or "").strip().upper()
    if not fiscal_period:
        label_upper = str(row.get("period_label") or "").strip().upper()
        q_match = re.search(r"Q([1-4])", label_upper)
        fiscal_period = f"Q{q_match.group(1)}" if q_match else "FY"
    elif fiscal_period in {"Y", "YEAR", "ANNUAL"}:
        fiscal_period = "FY"
    if fiscal_year is not None:
        return f"{fiscal_year}:{fiscal_period or 'FY'}"
    label = str(row.get("period_label") or row.get("period_end_date") or "").strip().upper()
    return label


def _narrative_period_date(point: dict) -> str:
    explicit = str(
        point.get("period_end") or point.get("period_end_date")
        or point.get("date") or ""
    ).strip()
    if explicit:
        return explicit[:10]
    period_label = str(point.get("period_label") or "").strip()
    fiscal_year = _safe_int(point.get("fiscal_year"))
    if fiscal_year is None:
        year_match = re.search(r"((?:19|20)\d{2})", period_label)
        if year_match:
            fiscal_year = int(year_match.group(1))
    fiscal_period = str(point.get("fiscal_period") or "").strip().upper()
    if not fiscal_period:
        q_match = re.search(r"Q([1-4])", period_label.upper())
        fiscal_period = f"Q{q_match.group(1)}" if q_match else "FY"
    if fiscal_year is not None:
        quarter_end = {"Q1": "03-31", "Q2": "06-30", "Q3": "09-30", "Q4": "12-31"}
        return f"{fiscal_year}-{quarter_end.get(fiscal_period, '12-31')}"
    return period_label


def _narrative_point_to_usd_row(
    point: dict,
    fx_rates: dict,
    reporting_currency: str = "USD",
) -> dict | None:
    if not isinstance(point, dict):
        return None
    metric_type = _normalize_narrative_metric_type(point)
    if metric_type not in ("rpo", "backlog"):
        return None
    amount = _parse_narrative_amount(
        point.get("amount") if point.get("amount") is not None
        else point.get("value") if point.get("value") is not None
        else point.get("numeric_value")
    )
    if amount is None:
        return None
    currency = _normalize_narrative_currency(
        point.get("currency") or point.get("unit") or reporting_currency,
        fallback=reporting_currency,
    )
    period_label = str(
        point.get("period_label") or point.get("label") or point.get("period") or ""
    ).strip()
    period_end = str(
        point.get("period_end") or point.get("period_end_date")
        or point.get("date") or ""
    ).strip()[:10]
    fiscal_year = _safe_int(point.get("fiscal_year"))
    if fiscal_year is None:
        year_match = re.search(r"((?:19|20)\d{2})", period_label or period_end)
        if year_match:
            fiscal_year = int(year_match.group(1))
    fiscal_period = str(point.get("fiscal_period") or "").strip().upper()
    if not fiscal_period:
        q_match = re.search(r"Q([1-4])", period_label.upper())
        fiscal_period = f"Q{q_match.group(1)}" if q_match else "FY"
    if not period_label and fiscal_year is not None:
        period_label = (
            f"{fiscal_period} {fiscal_year}" if fiscal_period.startswith("Q")
            else f"FY{fiscal_year}"
        )
    converted, _unit = convert_operational_kpi_value(
        amount, currency,
        fx_rates=fx_rates,
        period_end=period_end or None,
        fiscal_year=fiscal_year,
        period_label=period_label or None,
    )
    reporting_upper = str(
        (fx_rates or {}).get("reporting_currency") or reporting_currency or ""
    ).upper()
    if currency != "USD" and (converted is None or reporting_upper == "USD"):
        # FX map for a USD reporter has no foreign currency rate (and a
        # mismatched reporting currency cannot convert it); resolve via the
        # existing ingestor yfinance FX pipeline (period-end, no adr_ratio).
        rate = None
        try:
            rate = ingestor.fx_rate_to_usd(currency, period_end=period_end or None)
        except Exception:
            rate = None
        if rate is not None and rate > 0:
            converted = amount * rate
        elif converted is not None and reporting_upper != "USD":
            pass
        else:
            converted = None
    if converted is None:
        return None
    period_end_date = _narrative_period_date(point)
    return {
        "line_item": metric_type,
        "period_end_date": period_end_date,
        "period_type": "I",
        "fiscal_year": fiscal_year,
        "fiscal_period": fiscal_period,
        "period_label": period_label,
        "value_usd": float(converted),
        "reporting_currency": "USD",
        "source_tag": "FilingNarrative",
        "source": "filing_narrative",
        "narrative_amount": amount,
        "narrative_currency": currency,
    }


@cache_data_with_db_fingerprint(show_spinner=False)
def load_rpo_backlog_data(ticker: str) -> dict:
    """Load separate canonical RPO/Order Backlog history in USD.

    Canonical_financials (line_item rpo/backlog, value_usd) is primary.
    Legacy segment_kpis rows are preserved via backward-compatible mapping and
    converted to USD with canonical FX rates (never adr_ratio, never 0 fill).
    """
    ticker = str(ticker or "").upper()
    conn = get_connection()
    try:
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
        segment_kpi_rows = [dict(row) for row in conn.execute(
            "SELECT * FROM segment_kpis WHERE ticker=? ORDER BY id", (ticker,)
        ).fetchall()]
        fx_rates = load_kpi_fx_map(conn, ticker)
        reporting_currency = "USD"
        try:
            company_row = conn.execute(
                "SELECT reporting_currency FROM companies WHERE ticker=?",
                (ticker,),
            ).fetchone()
            if company_row is not None and company_row["reporting_currency"]:
                reporting_currency = str(company_row["reporting_currency"]).upper()
        except Exception:
            reporting_currency = "USD"
    finally:
        conn.close()

    revenue_by_year: dict[int, dict] = {}
    for row in revenue_rows:
        fy = _safe_int(row.get("fiscal_year"))
        if fy is not None:
            revenue_by_year[fy] = row
    latest_revenue = (
        _safe_float(revenue_by_year[max(revenue_by_year)].get("value_usd"))
        if revenue_by_year else None
    )
    if latest_revenue is None and revenue_rows:
        latest_revenue = _safe_float(revenue_rows[-1].get("value_usd"))

    rows = [dict(row) for row in canonical_rows]
    canonical_keys = {
        (str(row.get("line_item")), str(row.get("period_end_date") or "")[:10])
        for row in rows
    }
    for seg in segment_kpi_rows:
        source_note = str(seg.get("source_note") or "")
        metric_key = classify_rpo_backlog_kpi(
            str(seg.get("kpi_name") or ""), source_note
        )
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
            "line_item": metric_key,
            "period_end_date": date_key,
            "period_type": "I",
            "fiscal_year": fiscal_year,
            "fiscal_period": fiscal_period,
            "value_usd": converted,
            "reporting_currency": "USD",
            "source_tag": source_tag,
            "source": "segment_kpis",
        })
        canonical_keys.add((metric_key, date_key))
    known_logical_periods = {
        (str(row.get("line_item")), _rpo_logical_period_key(row))
        for row in rows
    }
    narrative_record = None
    try:
        narrative_record = load_product_description_record(ticker)
    except Exception:
        narrative_record = None
    if narrative_record is None:
        try:
            narrative_record = product_summary.get_latest_cached_summary(ticker)
        except Exception:
            narrative_record = None
    narrative_points = []
    if isinstance(narrative_record, dict):
        for key_name in (
            "backlog_rpo_points", "narrative_backlog_rpo_points",
            "backlog_rpo_numeric_points",
        ):
            value = narrative_record.get(key_name)
            if isinstance(value, list) and value:
                narrative_points.extend(value)
                break
    for point in narrative_points:
        narrative_row = _narrative_point_to_usd_row(
            point, fx_rates, reporting_currency=reporting_currency
        )
        if narrative_row is None:
            continue
        logical_key = (
            str(narrative_row.get("line_item")),
            _rpo_logical_period_key(narrative_row),
        )
        if logical_key in known_logical_periods:
            continue
        rows.append(narrative_row)
        known_logical_periods.add(logical_key)
    rows.sort(key=lambda item: str(item.get("period_end_date") or ""))

    clean_rows = []
    metrics = {}
    for metric_key in ("rpo", "backlog"):
        by_period: dict[str, dict] = {}
        for row in rows:
            if row.get("line_item") != metric_key:
                continue
            date_key = str(row.get("period_end_date") or "")
            if date_key:
                by_period[date_key] = row
        ordered = sorted(by_period.values(),
                         key=lambda item: str(item.get("period_end_date") or ""))
        clean_rows.extend(ordered)
        if not ordered:
            metrics[metric_key] = {
                "latest": None, "value": None, "yoy": None,
                "ratio": None, "annual_revenue": latest_revenue,
                "history": [],
            }
            continue
        latest = ordered[-1]
        value = _safe_float(latest.get("value_usd"))
        fiscal_year = _safe_int(latest.get("fiscal_year"))
        fiscal_period = str(latest.get("fiscal_period") or "").strip().upper()
        period_type = str(latest.get("period_type") or "").strip().upper()
        prior = None
        if fiscal_year is not None:
            prior = next((row for row in ordered
                          if _safe_int(row.get("fiscal_year")) == fiscal_year - 1
                          and str(row.get("fiscal_period") or "").strip().upper() == fiscal_period
                          and row is not latest), None)
            if prior is None:
                prior = next((row for row in ordered
                              if _safe_int(row.get("fiscal_year")) == fiscal_year - 1
                              and str(row.get("period_type") or "").strip().upper() == period_type
                              and row is not latest), None)
        if prior is None:
            try:
                latest_ts = pd.to_datetime(latest.get("period_end_date"))
                candidates = []
                for row in ordered:
                    if row is latest:
                        continue
                    diff_days = (latest_ts - pd.to_datetime(row.get("period_end_date"))).days
                    if 300 <= diff_days <= 430:
                        candidates.append(row)
                if candidates:
                    prior = candidates[-1]
            except Exception:
                prior = None
        prior_value = _safe_float(prior.get("value_usd")) if prior else None
        yoy = (
            (value - prior_value) / abs(prior_value) * 100.0
            if value is not None and prior_value not in (None, 0)
            else None
        )
        rev_row = revenue_by_year.get(fiscal_year) if fiscal_year is not None else None
        annual_revenue = _safe_float(rev_row.get("value_usd")) if rev_row else latest_revenue
        ratio = (
            value / annual_revenue
            if value is not None and annual_revenue not in (None, 0)
            else None
        )
        metrics[metric_key] = {
            "latest": latest,
            "value": value,
            "yoy": yoy,
            "ratio": ratio,
            "annual_revenue": annual_revenue,
            "history": ordered,
        }
    return {
        "rows": clean_rows,
        "revenue_by_year": revenue_by_year,
        "latest_revenue": latest_revenue,
        "metrics": metrics,
    }


def _rpo_period_label(row: dict) -> str:
    explicit_label = str(row.get("period_label") or "").strip()
    if explicit_label:
        return explicit_label
    fiscal_period = str(row.get("fiscal_period") or "").strip().upper()
    fiscal_year = _safe_int(row.get("fiscal_year"))
    if fiscal_period.startswith("Q") and fiscal_year:
        return f"{fiscal_period} {fiscal_year}"
    if fiscal_period in ("FY", "Y", "") and fiscal_year:
        return f"FY{fiscal_year}"
    if fiscal_year:
        return f"{fiscal_period} {fiscal_year}".strip()
    return str(row.get("period_end_date") or "N/A")


def load_segment_operating_margin(ticker: str, years: int = 5) -> dict:
    """Load annual Segment Operating Income (USD Millions) & margin (%)."""
    conn = get_connection()
    try:
        return compute_segment_operating_margin(conn, ticker, years=years)
    finally:
        conn.close()


def render_segment_operating_margin(ticker: str) -> None:
    st.markdown(
        "#### กำไรจากการดำเนินงานและมาร์จิ้นแยกตามสายธุรกิจ "
        "(Segment Operating Income & Margin)"
    )
    data = load_segment_operating_margin(ticker, years=5)
    if not data.get("has_data") or not data.get("segments"):
        st.info(
            "SEC ไม่ได้เปิดเผยข้อมูลกำไรจากการดำเนินงานแยกตามสายธุรกิจ "
            "(Segment Operating Income) สำหรับหุ้นนี้"
        )
        return
    margin_values = data.get("values_operating_margin")
    income_values = data.get("values_operating_income")
    if (margin_values is None or margin_values.empty
            or margin_values.dropna(how="all").empty):
        st.info(
            "SEC ไม่ได้เปิดเผยข้อมูลกำไรจากการดำเนินงานแยกตามสายธุรกิจ "
            "(Segment Operating Income) สำหรับหุ้นนี้"
        )
        return
    segments = [str(column) for column in margin_values.columns]
    periods = [str(period) for period in margin_values.index]
    colors = _dimension_bar_colors(segments)
    fig = go.Figure()
    for segment in segments:
        margin_series = margin_values[segment].tolist()
        income_series = (
            income_values[segment].tolist() if income_values is not None
            and segment in income_values.columns else [None] * len(periods)
        )
        income_hover = [
            f"{float(value):,.2f}" if value is not None and pd.notna(value)
            else "N/A"
            for value in income_series
        ]
        fig.add_trace(go.Bar(
            name=segment,
            x=periods,
            y=margin_series,
            marker_color=colors[segment],
            customdata=income_hover,
            hovertemplate=(
                f"<b>{html.escape(segment)}</b><br>"
                "Fiscal Period: %{x}<br>"
                "Operating Margin (%): %{y:.2f}%<br>"
                "Operating Income ($M): %{customdata}<extra></extra>"
            ),
        ))
    fig.update_layout(
        barmode="group",
        bargap=0.22,
        bargroupgap=0.08,
        height=380,
        title="Segment Operating Margin (%)",
        xaxis_title="Fiscal Period",
        yaxis_title="Operating Margin (%)",
        xaxis=dict(
            type="category",
            categoryorder="array",
            categoryarray=periods,
            automargin=True,
        ),
        yaxis=dict(automargin=True),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
            traceorder="normal", bgcolor="rgba(0,0,0,0)",
        ),
    )
    st.plotly_chart(_style_fin_fig(fig), use_container_width=True, theme=None)

    table_rows = []
    for row in data.get("rows", []):
        segment = row.get("segment_name")
        for period in reversed(periods):
            oi_value = (row.get("values_operating_income_usd_millions") or {}).get(period)
            margin_value = (row.get("values_operating_margin_pct") or {}).get(period)
            table_rows.append({
                "กลุ่มธุรกิจ / Segment": segment,
                "Fiscal Period": f"FY {period[:4]}",
                "Segment Operating Income (USD Millions)": (
                    f"{float(oi_value):,.2f}" if oi_value is not None else "N/A"
                ),
                "Operating Margin (%)": (
                    f"{float(margin_value):,.2f}%" if margin_value is not None else "N/A"
                ),
            })
    if table_rows:
        frame = pd.DataFrame(table_rows)
        frame = frame.loc[:, ~frame.columns.duplicated(keep="last")]
        st.dataframe(frame, hide_index=True)
    st.caption(
        "Segment Operating Income แสดงใน USD Millions · "
        "Operating Margin (%) = Segment Operating Income / Segment Revenue × 100 · "
        "N/A = ไม่เปิดเผย/รายได้เป็น 0 (ไม่เติม 0) · "
        "ตัดรายการ corporate / unallocated / elimination ออกจากกลุ่มปฏิบัติการ"
    )
    adjustments = data.get("adjustments_eliminations") or []
    if adjustments:
        notes = "; ".join(
            f"{item.get('segment_name')} (FY {str(item.get('period_end'))[:4]})"
            for item in adjustments
            if item.get("operating_income") is not None
            or item.get("revenue") is not None
        )
        if notes:
            st.caption(f"หมายเหตุ — รายการที่ไม่นำมารวมในกราฟ/ตาราง: {notes}")


def render_revenue_margin(ticker: str) -> None:
    st.subheader("เจาะลึกรายได้และมาร์จิ้น")
    st.caption("ข้อมูลจาก SEC XBRL dimensions และ MD&A — ไม่ใช้ข้อมูล Yahoo ในการคำนวณ")
    company = next((row for row in load_companies()
                    if row["ticker"] == ticker.upper()), {})
    if normalize_capital_model(company.get("capital_model")) == "bank":
        render_bank_revenue_margin(ticker)
        return
    analysis = load_segment_analysis(ticker)
    render_product_showcase(ticker)
    render_dimension_structure(
        ticker, "PRODUCT_SERVICE",
        "### 2. โครงสร้างรายได้แยกตามสินค้าและบริการ (Product / Service)",
        "SEC ไม่ได้เปิดเผยมิติ PRODUCT_SERVICE ใน XBRL — ไม่มีกราฟให้แสดง",
    )
    render_dimension_description_block(
        ticker, "PRODUCT_SERVICE", PRODUCT_SERVICE_DESCRIPTION_HEADING
    )
    render_dimension_structure(
        ticker, "SEGMENT",
        "### 3. โครงสร้างรายได้แยกตามสายธุรกิจ (Business Segments)",
        "SEC ไม่ได้เปิดเผยมิติ SEGMENT ใน XBRL — ไม่มีกราฟให้แสดง",
    )
    render_segment_operating_margin(ticker)
    render_dimension_description_block(
        ticker, "SEGMENT", SEGMENT_DESCRIPTION_HEADING
    )
    if any(row.get("dimension_type") == "TIMING"
           and row.get("period_type") == "FY" for row in analysis.get("rows", [])):
        render_dimension_structure(
            ticker, "TIMING",
            "#### Timing of Revenue Recognition (Point in Time / Over Time)",
            "SEC ไม่ได้เปิดเผยมิติ TIMING สำหรับหุ้นนี้",
        )
    render_geographical_revenue(ticker)
    render_segment_table(ticker)
    segments = sorted({row["segment_name"] for row in analysis.get("rows", [])})
    render_segment_kpis(ticker, segments, analysis)


PRICE_SOURCE_LABEL = "Powered by Yahoofinance"

# Display-only price history fetch timeout (same 90s as ingestor HTTP_TIMEOUT_SECONDS).
# Single attempt only — no retry loop on 429/rate limits.
PRICE_HISTORY_FETCH_TIMEOUT_SECONDS = 90

PRICE_TIMEFRAMES = {
    "1H": {"interval": "1h", "period": "6mo"},
    "1D": {"interval": "1d", "period": "2y"},
    "1W": {"interval": "1wk", "period": "5y"},
    "1M": {"interval": "1mo", "period": "max"},
    "ALL": {"interval": "1d", "period": "max"},
}


def compute_ema(close: pd.Series, period: int) -> pd.Series:
    return pd.Series(close, dtype="float64").ewm(span=period, adjust=False).mean()


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26,
                 signal: int = 9) -> tuple[pd.Series, pd.Series, pd.Series]:
    close = pd.Series(close, dtype="float64")
    macd_line = compute_ema(close, fast) - compute_ema(close, slow)
    signal_line = compute_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    close = pd.Series(close, dtype="float64")
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50.0)
    return rsi


@st.cache_data(ttl=3600, show_spinner=False)
def load_ohlcv(ticker: str, timeframe: str) -> pd.DataFrame | None:
    """OHLCV สำหรับกราฟราคาเท่านั้น — RAM-only (@st.cache_data 1h), ไม่เขียน DB/ไฟล์"""
    # Explicit skip only: STOCK_APP_READ_ONLY=1 must NOT block live display-only
    # chart history; STOCK_APP_SKIP_PRICE_HISTORY=1 disables it directly.
    if os.environ.get("STOCK_APP_SKIP_PRICE_HISTORY", "").strip() == "1":
        return None
    config = PRICE_TIMEFRAMES.get(timeframe)
    if config is None:
        return None
    try:
        data = yf.Ticker(ticker).history(
            period=config["period"],
            interval=config["interval"],
            auto_adjust=False,
            timeout=PRICE_HISTORY_FETCH_TIMEOUT_SECONDS,
        )
    except Exception:
        return None
    if data is None or data.empty:
        return None
    required = ["Open", "High", "Low", "Close", "Volume"]
    if not set(required) <= set(data.columns):
        return None
    data = data[required].copy()
    data["Volume"] = data["Volume"].fillna(0.0)
    return data.dropna(subset=["Open", "High", "Low", "Close"])


def _parse_candle_summary_fields(summary: str | None) -> dict:
    fields: dict[str, float] = {}
    text = str(summary or "")
    for name in ("Open", "High", "Low", "Close"):
        match = re.search(rf"\b{name}=([-+]?\d*\.?\d+)", text)
        if match:
            try:
                fields[name] = float(match.group(1))
            except ValueError:
                pass
    return fields


def load_ohlcv_from_sqlite(ticker: str, timeframe: str = "1D") -> pd.DataFrame | None:
    """Hydrate OHLCV from persisted SQLite market_daily rows for the requested timeframe.

    - 1H: returns None (market_daily has daily rows only — never mix daily into 1H)
    - 1D / ALL: daily rows as stored
    - 1W / 1M: resampled from daily rows (returns None when fewer than 2 bars result)
    """
    ticker = str(ticker or "").upper()
    tf = str(timeframe or "1D").strip().upper()
    if tf == "1H":
        return None
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT price_date, close_price_local, close_price_usd,"
            " volume_latest, candle_summary FROM market_daily"
            " WHERE ticker=? ORDER BY price_date ASC",
            (ticker,),
        ).fetchall()
    except Exception:
        return None
    finally:
        conn.close()
    if not rows:
        return None
    points: list[dict] = []
    for raw in rows:
        row = dict(raw)
        date_text = str(row.get("price_date") or "").strip()
        if not date_text:
            continue
        try:
            idx = pd.to_datetime(date_text)
        except Exception:
            continue
        close = _safe_float(
            row.get("close_price_usd")
            if row.get("close_price_usd") is not None
            else row.get("close_price_local")
        )
        parsed = _parse_candle_summary_fields(row.get("candle_summary"))
        if parsed.get("Close") is not None:
            close = parsed["Close"]
        if close is None:
            continue
        open_price = parsed.get("Open", close)
        high_price = parsed.get("High", max(open_price, close))
        low_price = parsed.get("Low", min(open_price, close))
        volume = _safe_float(row.get("volume_latest")) or 0.0
        points.append({
            "Date": idx,
            "Open": float(open_price),
            "High": float(high_price),
            "Low": float(low_price),
            "Close": float(close),
            "Volume": float(volume),
        })
    if not points:
        return None
    frame = pd.DataFrame(points).set_index("Date").sort_index()
    frame = frame[["Open", "High", "Low", "Close", "Volume"]]
    if tf in ("1W", "1M"):
        rule = "W-FRI" if tf == "1W" else "ME"
        try:
            resampled = (
                frame.resample(rule)
                .agg({
                    "Open": "first", "High": "max", "Low": "min",
                    "Close": "last", "Volume": "sum",
                })
                .dropna(subset=["Open", "High", "Low", "Close"])
            )
        except Exception:
            return None
        if len(resampled) < 2:
            return None
        return resampled
    return frame


def get_price_history_for_chart(ticker: str, timeframe: str, state=None) -> pd.DataFrame | None:
    """SQLite OHLCV first, then one automatic Yahoo fetch per (ticker, timeframe)."""
    ticker = str(ticker or "").upper()
    timeframe = str(timeframe or "1D")
    if state is None:
        state = st.session_state
    chart_key = f"price_history_{ticker}_{timeframe}"
    auto_key = f"price_chart_auto_synced_{ticker}_{timeframe}"
    data = state.get(chart_key)
    if data is None:
        hydrated = load_ohlcv_from_sqlite(ticker, timeframe)
        if hydrated is not None and not hydrated.empty:
            data = hydrated
            state[chart_key] = hydrated
    if not state.get(auto_key):
        state[auto_key] = True
        # Explicit skip only (same policy as load_ohlcv): RO allows RAM-only
        # live chart history; STOCK_APP_SKIP_PRICE_HISTORY=1 disables it.
        skip_network = (
            os.environ.get("STOCK_APP_SKIP_PRICE_HISTORY", "").strip() == "1"
        )
        if not skip_network:
            fetched = load_ohlcv(ticker, timeframe)
            if fetched is not None and not fetched.empty:
                data = fetched
                state[chart_key] = fetched
            elif data is None or data.empty:
                data = load_ohlcv_from_sqlite(ticker, timeframe)
    if data is not None and not isinstance(data, pd.DataFrame):
        data = None
    return data


def build_price_figure(data: pd.DataFrame | None, ticker: str, timeframe: str,
                       ema_periods: list[int] | None = None):
    """สร้าง Plotly 4 ชั้น: Candlestick, Volume, MACD, RSI"""
    if data is None or len(data) < 26:
        return None

    _t = _pt()
    frame = data.copy()
    ema_periods = ema_periods or []
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.50, 0.15, 0.175, 0.175],
        subplot_titles=(f"{ticker} Price", "Volume", "MACD (12, 26, 9)", "RSI (14)"),
    )

    fig.add_trace(
        go.Candlestick(
            x=frame.index,
            open=frame["Open"],
            high=frame["High"],
            low=frame["Low"],
            close=frame["Close"],
            increasing_line_color=_t["price-up"],
            increasing_fillcolor=_t["price-up"],
            decreasing_line_color=_t["price-down"],
            decreasing_fillcolor=_t["price-down"],
            name=ticker,
        ),
        row=1,
        col=1,
    )

    ema_colors = {
        20: _t["price-ema20"], 50: _t["price-ema50"], 200: _t["price-ema200"],
    }
    for period in ema_periods:
        ema = compute_ema(frame["Close"], int(period))
        fig.add_trace(
            go.Scatter(
                x=frame.index,
                y=ema,
                mode="lines",
                name=f"EMA {period}",
                line={"width": 1.4, "color": ema_colors.get(int(period), _t["price-ema-fallback"])},
            ),
            row=1,
            col=1,
        )

    volume_colors = np.where(
        frame["Close"] >= frame["Open"], _t["price-up"], _t["price-down"]
    )
    fig.add_trace(
        go.Bar(
            x=frame.index,
            y=frame["Volume"],
            marker_color=volume_colors,
            opacity=0.55,
            name="Volume",
        ),
        row=2,
        col=1,
    )

    macd_line, signal_line, histogram = compute_macd(frame["Close"])
    hist_colors = np.where(histogram >= 0, _t["price-up"], _t["price-down"])
    fig.add_trace(
        go.Bar(x=frame.index, y=histogram, marker_color=hist_colors,
               opacity=0.55, name="Histogram"),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=frame.index, y=macd_line, mode="lines", name="MACD",
                   line={"width": 1.4, "color": _t["price-ema20"]}),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=frame.index, y=signal_line, mode="lines", name="Signal",
                   line={"width": 1.2, "color": _t["price-ema50"]}),
        row=3,
        col=1,
    )

    rsi = compute_rsi(frame["Close"])
    fig.add_trace(
        go.Scatter(x=frame.index, y=rsi, mode="lines", name="RSI (14)",
                   line={"width": 1.4, "color": _t["price-ema200"]}),
        row=4,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color=_t["price-down"], row=4, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color=_t["price-up"], row=4, col=1)

    fig.update_layout(
        height=900,
        margin={"l": 55, "r": 25, "t": 45, "b": 25},
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.02, "x": 0},
        xaxis_rangeslider_visible=False,
        template=PLOT_TEMPLATES.get(_theme_name(), "plotly_dark"),
        paper_bgcolor=_t["plot-bg"],
        plot_bgcolor=_t["plot-bg"],
        font={"family": '"IBM Plex Sans Thai", "Inter", sans-serif',
              "color": _t["text"]},
        hoverlabel={"bgcolor": _t["panel"], "bordercolor": _t["border-strong"],
                    "font": {"color": _t["text"]}},
    )
    fig.update_xaxes(gridcolor=_t["plot-grid"], linecolor=_t["plot-axis"],
                     zerolinecolor=_t["plot-grid"])
    fig.update_yaxes(gridcolor=_t["plot-grid"], linecolor=_t["plot-axis"],
                     zerolinecolor=_t["plot-grid"])
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=4, col=1)
    fig.update_xaxes(showgrid=False)
    if timeframe in ("1H", "1D"):
        fig.update_xaxes(rangebreaks=[{"bounds": ["sat", "mon"]}])
    return fig


def render_price_chart(ticker: str) -> None:
    st.markdown("### กราฟราคาหุ้น (Candlestick + Volume + MACD + RSI)")
    controls = st.columns([3, 5])
    with controls[0]:
        timeframe = st.radio(
            "Timeframe (TF)",
            options=list(PRICE_TIMEFRAMES),
            index=1,
            horizontal=True,
            key=f"price_timeframe_{ticker}",
        )
    with controls[1]:
        selected_emas = st.multiselect(
            "เส้น EMA",
            options=["EMA 20", "EMA 50", "EMA 200"],
            default=["EMA 20", "EMA 50", "EMA 200"],
            key=f"price_emas_{ticker}",
        )

    data = get_price_history_for_chart(ticker, timeframe)
    if data is None or getattr(data, "empty", True):
        st.info(
            "ยังไม่มีข้อมูล OHLCV ใน SQLite สำหรับกราฟราคา — "
            "ระบบจะดึงข้อมูล Yahoo อัตโนมัติเมื่อเปิด ticker "
            "(หรือตรวจสอบโหมดทดสอบออฟไลน์)"
        )
        return
    if len(data) < 26:
        st.info(
            "ข้อมูลราคาใน SQLite ยังไม่พอสำหรับ MACD (ต้องการอย่างน้อย 26 แท่ง) — "
            "ระบบจะดึงข้อมูล Yahoo อัตโนมัติเมื่อเปิด ticker หรือเลือก Timeframe ที่ยาวขึ้น"
        )
        return

    ema_periods = [int(item.split()[-1]) for item in selected_emas]
    figure = build_price_figure(data, ticker, timeframe, ema_periods)
    if figure is None:
        st.info("ยังไม่สามารถสร้างกราฟราคาได้จากข้อมูลที่มี")
        return
    st.plotly_chart(figure, use_container_width=True, theme=None)


def _safe_float(value) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value) -> int | None:
    number = _safe_float(value)
    return int(number) if number is not None else None


def _yahoo_date(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)):
        seconds = float(value) / (1000.0 if float(value) > 100_000_000_000 else 1.0)
        try:
            return datetime.fromtimestamp(seconds, timezone.utc).date()
        except (OverflowError, OSError, ValueError):
            return None
    try:
        return pd.to_datetime(value).date()
    except (TypeError, ValueError):
        return None


def _info_value(info, fast, *keys):
    for source in (info, fast):
        if source is None:
            continue
        for key in keys:
            try:
                value = source.get(key)
            except Exception:
                value = None
            if value is not None:
                return value
    return None


def extract_earnings_dates(earnings, calendar, info, today: date | None = None) -> tuple[str | None, str | None]:
    today = today or date.today()
    latest: date | None = None
    upcoming: date | None = None

    if earnings is not None:
        try:
            for stamp, row in earnings.iterrows():
                day = _yahoo_date(stamp)
                if day is None:
                    continue
                reported = row.get("Reported EPS") if hasattr(row, "get") else None
                has_report = reported is not None and not pd.isna(reported)
                if has_report and day <= today:
                    latest = day if latest is None or day > latest else latest
                elif not has_report and day >= today:
                    upcoming = day if upcoming is None or day < upcoming else upcoming
        except Exception:
            pass

    if latest is None and info:
        candidate = _yahoo_date(info.get("mostRecentQuarter"))
        if candidate is not None and candidate <= today:
            latest = candidate

    calendar_dates: list[date] = []
    if isinstance(calendar, dict):
        raw = calendar.get("Earnings Date")
        if raw is not None:
            values = raw if isinstance(raw, (list, tuple, set)) else [raw]
            for value in values:
                day = _yahoo_date(value)
                if day is not None:
                    calendar_dates.append(day)
    if upcoming is None:
        future = [day for day in calendar_dates if day >= today]
        if future:
            upcoming = min(future)
    if latest is None:
        past = [day for day in calendar_dates if day < today]
        if past:
            latest = max(past)

    return (
        latest.isoformat() if latest else None,
        upcoming.isoformat() if upcoming else None,
    )


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_yahoo_snapshot(ticker: str) -> dict | None:
    """ข้อมูลตลาด/วันประกาศงบจาก Yahoo Finance — แสดงผลเท่านั้น ไม่เขียน DB"""
    try:
        handle = yf.Ticker(ticker)
    except Exception:
        return None

    info: dict = {}
    try:
        info = handle.info or {}
    except Exception:
        info = {}
    fast = None
    try:
        fast = handle.fast_info
    except Exception:
        fast = None
    earnings = None
    try:
        earnings = handle.get_earnings_dates(limit=8)
    except Exception:
        earnings = None
    calendar = {}
    try:
        calendar = handle.calendar or {}
    except Exception:
        calendar = {}

    price = _safe_float(_info_value(info, fast, "currentPrice", "regularMarketPrice", "last_price"))
    previous = _safe_float(_info_value(info, fast, "previousClose", "regularMarketPreviousClose", "previous_close"))
    change_pct = None
    if price is not None and previous not in (None, 0):
        change_pct = (price - previous) / previous * 100.0

    latest_earnings, next_earnings = extract_earnings_dates(earnings, calendar, info)
    return {
        "sector": info.get("sector") or None,
        "industry": info.get("industry") or None,
        "price": price,
        "change_pct": change_pct,
        "low_52w": _safe_float(_info_value(info, fast, "fiftyTwoWeekLow", "year_low")),
        "high_52w": _safe_float(_info_value(info, fast, "fiftyTwoWeekHigh", "year_high")),
        "market_cap": _safe_float(_info_value(info, fast, "marketCap", "market_cap")),
        "beta": _safe_float(info.get("beta") if info else None),
        "dividend_yield": _safe_float(info.get("dividendYield") if info else None),
        "dividend_rate": _safe_float(info.get("dividendRate") if info else None),
        "five_year_avg_yield": _safe_float(info.get("fiveYearAvgDividendYield") if info else None),
        "ex_dividend_date": (
            _yahoo_date(info.get("exDividendDate") if info else None).isoformat()
            if _yahoo_date(info.get("exDividendDate") if info else None) else None
        ),
        "target_mean": _safe_float(info.get("targetMeanPrice") if info else None),
        "target_low": _safe_float(info.get("targetLowPrice") if info else None),
        "target_high": _safe_float(info.get("targetHighPrice") if info else None),
        "recommendation": info.get("recommendationKey") if info else None,
        "analyst_count": _safe_int(info.get("numberOfAnalystOpinions") if info else None),
        "forward_eps": _safe_float(info.get("forwardEps") if info else None),
        "growth_estimate": _safe_float(info.get("earningsGrowth") if info else None),
        "shares_outstanding": _safe_float(info.get("sharesOutstanding") if info else None),
        "previous_close": previous,
        "latest_earnings_date": latest_earnings,
        "next_earnings_date": next_earnings,
    }


YAHOO_SNAPSHOT_NOTE_PREFIX = SNAPSHOT_NOTE_PREFIX


def _parse_yahoo_snapshot_note(note) -> dict:
    """Extract the snapshot JSON from quality_notes (tolerant of trailing flags)."""
    return parse_snapshot_note(note)


def _clean_snapshot_payload(snapshot: dict | None) -> dict:
    payload = {}
    for key, value in (snapshot or {}).items():
        if value is None:
            continue
        if isinstance(value, float) and math.isnan(value):
            continue
        payload[str(key)] = value
    return payload


def load_market_snapshot_from_sqlite(ticker: str) -> dict:
    """Hydrate the Yahoo market display card immediately from SQLite market_daily."""
    ticker = str(ticker or "").upper()
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM market_daily WHERE ticker=?"
            " ORDER BY price_date DESC LIMIT 1",
            (ticker,),
        ).fetchone()
        company = conn.execute(
            "SELECT company_name, sic_description FROM companies WHERE ticker=?",
            (ticker,),
        ).fetchone()
        extras = _parse_yahoo_snapshot_note(
            dict(row).get("quality_notes") if row is not None else None
        )
        if row is None:
            # Still provide non-market identity fallback so the card is not blank.
            if company is None:
                return {}
            sic = dict(company).get("sic_description") or "N/A"
            return {
                "sector": extras.get("sector") or sic,
                "industry": extras.get("industry") or sic,
            }
        data = dict(row)
        sic = (dict(company).get("sic_description") if company is not None else None) or "N/A"
        price = data.get("close_price_usd")
        if price is None:
            price = data.get("close_price_local")
        snapshot = dict(extras)
        snapshot.update({
            "sector": extras.get("sector") or sic,
            "industry": extras.get("industry") or sic,
            "price": price,
            "change_pct": extras.get("change_pct"),
            "low_52w": extras.get("low_52w") if extras.get("low_52w") is not None
                       else data.get("low_52w"),
            "high_52w": extras.get("high_52w") if extras.get("high_52w") is not None
                        else data.get("high_52w"),
            "market_cap": data.get("market_cap_usd"),
            "beta": data.get("beta"),
            "forward_eps": (
                data.get("forward_eps_usd") if data.get("forward_eps_usd") is not None
                else extras.get("forward_eps")
            ),
            "growth_estimate": (
                data.get("growth_estimate") if data.get("growth_estimate") is not None
                else extras.get("growth_estimate")
            ),
            "dividend_rate": (
                data.get("yahoo_dividend_rate") if data.get("yahoo_dividend_rate") is not None
                else extras.get("dividend_rate")
            ),
            "dividend_yield": (
                data.get("yahoo_dividend_yield_pct")
                if data.get("yahoo_dividend_yield_pct") is not None
                else extras.get("dividend_yield")
            ),
            "five_year_avg_yield": (
                data.get("yahoo_five_year_avg_yield_pct")
                if data.get("yahoo_five_year_avg_yield_pct") is not None
                else extras.get("five_year_avg_yield")
            ),
            "ex_dividend_date": (
                data.get("yahoo_ex_dividend_date")
                if data.get("yahoo_ex_dividend_date") is not None
                else extras.get("ex_dividend_date")
            ),
            "shares_outstanding": (
                data.get("shares_outstanding")
                if data.get("shares_outstanding") is not None
                else extras.get("shares_outstanding")
            ),
            "earnings_date": data.get("earnings_date"),
            "price_date": data.get("price_date"),
            "fetched_at": data.get("fetched_at"),
            "source": data.get("source"),
            "fetch_status": data.get("fetch_status"),
            "target_mean": extras.get("target_mean"),
            "target_low": extras.get("target_low"),
            "target_high": extras.get("target_high"),
            "recommendation": extras.get("recommendation"),
            "analyst_count": extras.get("analyst_count"),
            "latest_earnings_date": extras.get("latest_earnings_date"),
            "next_earnings_date": extras.get("next_earnings_date") or data.get("earnings_date"),
            "previous_close": extras.get("previous_close"),
        })
        # If a 52-week range was never persisted, derive from stored daily closes
        # only when enough history exists; never invent a range from a single row.
        if snapshot.get("low_52w") is None or snapshot.get("high_52w") is None:
            hist = conn.execute(
                "SELECT close_price_usd, close_price_local FROM market_daily"
                " WHERE ticker=? ORDER BY price_date DESC LIMIT 252",
                (ticker,),
            ).fetchall()
            closes = []
            for hist_row in hist:
                h = dict(hist_row)
                value = h.get("close_price_usd")
                if value is None:
                    value = h.get("close_price_local")
                if value is not None:
                    closes.append(float(value))
            if len(closes) >= 2:
                if snapshot.get("low_52w") is None:
                    snapshot["low_52w"] = min(closes)
                if snapshot.get("high_52w") is None:
                    snapshot["high_52w"] = max(closes)
        return snapshot
    except Exception:
        return {}
    finally:
        conn.close()


def _persist_yahoo_snapshot_to_market_daily(
    ticker: str,
    snapshot: dict | None,
    *,
    update_core: bool = True,
) -> bool:
    """Persist the automatic Yahoo snapshot into SQLite market_daily."""
    if is_read_only():
        return False
    ticker = str(ticker or "").upper()
    snap = _clean_snapshot_payload(snapshot)
    if not ticker or not snap:
        return False
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT price_date, quality_notes, close_price_usd,"
            " shares_outstanding, market_cap_usd FROM market_daily WHERE ticker=?"
            " ORDER BY price_date DESC LIMIT 1",
            (ticker,),
        ).fetchone()
        note_text = YAHOO_SNAPSHOT_NOTE_PREFIX + json.dumps(
            snap, ensure_ascii=False, default=str
        )
        existing_notes = row["quality_notes"] if row is not None else None
        now_text = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        _evidence = multiclass_evidence(conn, ticker)
        if row is None:
            price = _safe_float(snap.get("price"))
            if price is None:
                return False
            _snap_shares = _safe_float(snap.get("shares_outstanding"))
            _snap_mc = _safe_float(snap.get("market_cap"))
            _div = mc_share_divergence(price, _snap_mc, _snap_shares)
            _flag = build_mc_share_flag(
                price, _snap_mc, _snap_shares, multiclass_evidence=_evidence
            )
            merged_notes = merge_quality_notes(
                existing_notes,
                snapshot_note=note_text,
                flag=_flag,
                clear_flag=(_div is not None),
            )
            cols = [
                "ticker", "price_date", "close_price_local", "fx_to_usd",
                "close_price_usd", "shares_outstanding", "market_cap_usd",
                "beta", "forward_eps_usd", "growth_estimate", "earnings_date",
                "source", "fetch_status", "quality_notes", "fetched_at",
                "yahoo_dividend_yield_pct", "yahoo_dividend_rate",
                "yahoo_five_year_avg_yield_pct", "yahoo_ex_dividend_date",
            ]
            vals = [
                ticker, str(snap.get("price_date") or date.today().isoformat()),
                price, 1.0, price, _snap_shares,
                _snap_mc, _safe_float(snap.get("beta")),
                _safe_float(snap.get("forward_eps")),
                _safe_float(snap.get("growth_estimate")),
                snap.get("next_earnings_date") or snap.get("earnings_date"),
                "yfinance", "OK", merged_notes, now_text,
                _safe_float(snap.get("dividend_yield")),
                _safe_float(snap.get("dividend_rate")),
                _safe_float(snap.get("five_year_avg_yield")),
                snap.get("ex_dividend_date"),
            ]
            conn.execute(
                f"INSERT INTO market_daily ({','.join(cols)})"
                f" VALUES ({','.join('?' for _ in cols)})",
                vals,
            )
        else:
            existing = dict(row)
            # effective post-update values (snapshot wins when update_core)
            _eff_price = _safe_float(snap.get("price")) if update_core else None
            _eff_mc = _safe_float(snap.get("market_cap")) if update_core else None
            _eff_shares = _safe_float(snap.get("shares_outstanding")) if update_core else None
            _eff_price = _eff_price if _eff_price is not None else _safe_float(existing.get("close_price_usd"))
            _eff_mc = _eff_mc if _eff_mc is not None else _safe_float(existing.get("market_cap_usd"))
            _eff_shares = _eff_shares if _eff_shares is not None else _safe_float(existing.get("shares_outstanding"))
            _div = mc_share_divergence(_eff_price, _eff_mc, _eff_shares)
            _flag = build_mc_share_flag(
                _eff_price, _eff_mc, _eff_shares, multiclass_evidence=_evidence
            )
            merged_notes = merge_quality_notes(
                existing_notes,
                snapshot_note=note_text,
                flag=_flag,
                clear_flag=(_div is not None),
            )
            updates = ["quality_notes=?", "fetched_at=?"]
            params: list = [merged_notes, now_text]
            if update_core:
                mapping = [
                    ("price", "close_price_usd"),
                    ("market_cap", "market_cap_usd"),
                    ("beta", "beta"),
                    ("forward_eps", "forward_eps_usd"),
                    ("growth_estimate", "growth_estimate"),
                    ("shares_outstanding", "shares_outstanding"),
                    ("dividend_rate", "yahoo_dividend_rate"),
                    ("dividend_yield", "yahoo_dividend_yield_pct"),
                    ("five_year_avg_yield", "yahoo_five_year_avg_yield_pct"),
                    ("ex_dividend_date", "yahoo_ex_dividend_date"),
                ]
                for snap_key, column in mapping:
                    value = snap.get(snap_key)
                    if snap_key in ("market_cap", "beta", "forward_eps",
                                    "growth_estimate", "shares_outstanding"):
                        value = _safe_float(value)
                    if value is not None:
                        updates.append(f"{column}=?")
                        params.append(value)
                        if snap_key == "price":
                            updates.append("close_price_local=?")
                            params.append(value)
                next_earnings = snap.get("next_earnings_date") or snap.get("earnings_date")
                if next_earnings is not None:
                    updates.append("earnings_date=?")
                    params.append(next_earnings)
            params.extend([ticker, existing.get("price_date")])
            conn.execute(
                f"UPDATE market_daily SET {', '.join(updates)}"
                " WHERE ticker=? AND price_date=?",
                params,
            )
        conn.commit()
        return True
    except Exception:
        return False
    finally:
        conn.close()


def _clear_market_dependent_caches() -> None:
    for cache_func_name in (
        "cached_default_valuation", "cached_valuation", "cached_dcf_fair_value",
        "cached_sector_fair_value", "cached_rank", "cached_value_all",
        "cached_ranking_scorecard", "load_yahoo_dividend_snapshot", "cached_ai_preview_context",
        "cached_ai_context",
    ):
        fn = globals().get(cache_func_name)
        if fn is not None and hasattr(fn, "clear"):
            try:
                fn.clear()
            except Exception:
                pass


def auto_sync_yahoo_market_data(ticker: str, state=None) -> dict | None:
    """One automatic Yahoo market fetch per ticker per session, persisted to SQLite."""
    ticker = str(ticker or "").upper()
    if state is None:
        state = st.session_state
    flag_key = f"yahoo_auto_synced_{ticker}"
    if state.get(flag_key):
        return None
    state[flag_key] = True
    if skip_enabled("STOCK_APP_SKIP_YAHOO_SNAPSHOT"):
        return load_market_snapshot_from_sqlite(ticker)
    try:
        pipeline_market_daily([ticker])
    except Exception:
        pass
    fetched = None
    try:
        fetched = _fetch_yahoo_snapshot(ticker)
    except Exception:
        fetched = None
    if isinstance(fetched, dict):
        _persist_yahoo_snapshot_to_market_daily(ticker, fetched, update_core=True)
        _clear_market_dependent_caches()
        hydrated = load_market_snapshot_from_sqlite(ticker) or {}
        hydrated.update({k: v for k, v in fetched.items() if v is not None})
        return hydrated
    _clear_market_dependent_caches()
    return load_market_snapshot_from_sqlite(ticker)


def get_market_snapshot_for_display(ticker: str) -> dict:
    """Immediate SQLite hydration + one automatic Yahoo fetch per ticker/session."""
    ticker = str(ticker or "").upper()
    snapshot = load_market_snapshot_from_sqlite(ticker) or {}
    session_snapshot = st.session_state.get(f"yahoo_snapshot_{ticker}")
    if isinstance(session_snapshot, dict):
        for key, value in session_snapshot.items():
            if value is not None and snapshot.get(key) is None:
                snapshot[key] = value
    synced = auto_sync_yahoo_market_data(ticker, state=st.session_state)
    if isinstance(synced, dict) and synced:
        snapshot.update({k: v for k, v in synced.items() if v is not None})
        st.session_state[f"yahoo_snapshot_{ticker}"] = snapshot
    return snapshot


def _format_yahoo_growth_pct(value) -> str:
    number = _safe_float(value)
    if number is None:
        return "N/A"
    if abs(number) <= 5.0:
        number *= 100.0
    return f"{number:,.1f}%"


def format_market_cap(value: float | None) -> str:
    if value is None:
        return "N/A"
    if value >= 1_000_000_000_000:
        return f"${value / 1_000_000_000_000:,.2f}T"
    if value >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"
    if value >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    return f"${value:,.2f}"


def format_earnings_line(snapshot: dict | None) -> str:
    snapshot = snapshot or {}
    latest = snapshot.get("latest_earnings_date") or "N/A"
    upcoming = snapshot.get("next_earnings_date") or "N/A"
    return (
        f"📅 วันประกาศงบล่าสุด: {latest}  |  "
        f"วันประกาศงบครั้งต่อไป (คาดการณ์): {upcoming} "
        "(แหล่งข้อมูล: Yahoo Finance)"
    )


def render_market_snapshot(snapshot: dict | None) -> None:
    st.markdown("### ข้อมูลตลาดล่าสุด (Yahoo Finance)")
    snapshot = snapshot or {}
    price = snapshot.get("price")
    change = snapshot.get("change_pct")
    low = snapshot.get("low_52w")
    high = snapshot.get("high_52w")
    cap = snapshot.get("market_cap")
    beta = snapshot.get("beta")
    target = snapshot.get("target_mean")
    recommendation = snapshot.get("recommendation")
    analysts = snapshot.get("analyst_count")
    rec_text = str(recommendation).replace("_", " ").title() if recommendation else ""

    # --- การ์ด 1: ราคาล่าสุด ---
    _change_cls = "green" if (change or 0) >= 0 else "red"
    _change_chip = (
        f'<span class="fin-chip {_change_cls} tabular">'
        f'{"↑" if (change or 0) >= 0 else "↓"} {change:+.2f}%</span>'
        if change is not None
        else '<span class="fin-chip slate tabular">Δ N/A</span>'
    )
    _price_html = (
        f'<div class="fin-snap-card"><div class="fin-snap-title">ราคาล่าสุด</div>'
        f'<div class="fin-snap-val tabular">${price:,.2f}</div>'
        f'{_change_chip}</div>'
        if price is not None
        else '<div class="fin-snap-card"><div class="fin-snap-title">ราคาล่าสุด</div>'
             '<div class="fin-snap-val tabular">N/A</div>'
             '<span class="fin-chip slate">ไม่มีข้อมูล</span></div>'
    )
    # --- การ์ด 2: กรอบ 52 สัปดาห์ + position track ---
    if low is not None and high is not None and price is not None:
        _pos = min(max((price - low) / (high - low) * 100.0, 0.0), 100.0)
        _range_html = (
            f'<div class="fin-snap-card"><div class="fin-snap-title">'
            f'กรอบราคา 52 สัปดาห์</div>'
            f'<div class="fin-snap-val fin-snap-val-range tabular">'
            f'{low:,.2f} – {high:,.2f}</div>'
            f'<div class="fin-range-track"><div class="fin-range-fill" '
            f'style="width:{_pos:.1f}%"></div>'
            f'<div class="fin-range-dot" style="left:{_pos:.1f}%"></div></div>'
            f'<div class="fin-range-meta tabular"><span>จุดต่ำ {low:,.2f}</span>'
            f'<span style="color:var(--fin-pos-text);font-weight:600;">'
            f'{_pos:.1f}% · ตำแหน่งกรอบ</span></div></div>'
        )
    else:
        _range_html = (
            '<div class="fin-snap-card"><div class="fin-snap-title">'
            'กรอบราคา 52 สัปดาห์</div>'
            '<div class="fin-snap-val tabular">N/A</div>'
            '<span class="fin-chip slate">ไม่มีข้อมูล</span></div>'
        )
    # --- การ์ด 3: Market Cap / Beta ---
    _beta_chip = (
        f'<span class="fin-chip slate tabular">β {beta:,.2f}</span>'
        if beta is not None
        else '<span class="fin-chip slate tabular">β N/A</span>'
    )
    _cap_html = (
        f'<div class="fin-snap-card"><div class="fin-snap-title">'
        f'Market Cap / Beta</div>'
        f'<div class="fin-snap-val tabular">{format_market_cap(cap)}</div>'
        f'{_beta_chip}</div>'
        if cap is not None
        else '<div class="fin-snap-card"><div class="fin-snap-title">'
             'Market Cap / Beta</div><div class="fin-snap-val tabular">N/A</div>'
             '<span class="fin-chip slate">ไม่มีข้อมูล</span></div>'
    )
    # --- การ์ด 4: เป้าหมายนักวิเคราะห์ ---
    if target is not None:
        _upside = ((target / price - 1.0) * 100.0) if price else None
        _rec_cls = "green" if (_upside or 0) >= 0 else "red"
        _rec_bits = " · ".join(
            bit for bit in (
                rec_text if rec_text else None,
                f"{analysts} analysts" if analysts is not None else None,
                f"Upside {_upside:+.1f}%" if _upside is not None else None,
            ) if bit
        )
        _target_html = (
            f'<div class="fin-snap-card"><div class="fin-snap-title">'
            f'เป้าหมายนักวิเคราะห์</div>'
            f'<div class="fin-snap-val tabular">${target:,.2f}</div>'
            f'<span class="fin-chip {_rec_cls} tabular">{_rec_bits}</span></div>'
        )
    else:
        _target_html = (
            '<div class="fin-snap-card"><div class="fin-snap-title">'
            'เป้าหมายนักวิเคราะห์</div>'
            '<div class="fin-snap-val tabular">N/A</div>'
            '<span class="fin-chip slate">ไม่มีข้อมูล</span></div>'
        )
    st.markdown(
        f'<div class="fin-snap-grid">{_price_html}{_range_html}'
        f'{_cap_html}{_target_html}</div>',
        unsafe_allow_html=True,
    )
    # --- แถบรอง: Forward EPS / Earnings Growth / Dividend Rate / Yield ---
    forward_eps = _safe_float(
        snapshot.get("forward_eps")
        if snapshot.get("forward_eps") is not None
        else snapshot.get("forward_eps_usd")
    )
    _fwd_pe = (f"{price / forward_eps:,.1f}x" if forward_eps and price else "N/A")
    growth = snapshot.get("growth_estimate")
    if growth is None:
        growth = snapshot.get("earnings_growth")
    growth_text = _format_yahoo_growth_pct(growth)
    dividend_rate = _safe_float(
        snapshot.get("dividend_rate")
        if snapshot.get("dividend_rate") is not None
        else snapshot.get("yahoo_dividend_rate")
    )
    dividend_yield = _safe_float(
        snapshot.get("dividend_yield")
        if snapshot.get("dividend_yield") is not None
        else snapshot.get("yahoo_dividend_yield_pct")
    )

    def _kpi(label: str, value: str, sub: str = "") -> str:
        sub_html = f'<span class="fin-sec-kpi-sub">{sub}</span>' if sub else ""
        return (
            f'<div class="fin-sec-kpi"><span class="fin-sec-kpi-label">{label}</span>'
            f'<div class="fin-sec-kpi-right tabular">'
            f'<span class="fin-sec-kpi-val">{value}</span>{sub_html}</div></div>'
        )
    st.markdown(
        '<div class="fin-sec-strip">'
        + _kpi("Forward EPS",
               f"${forward_eps:,.2f}" if forward_eps is not None else "N/A",
               f"Implied Fwd P/E {_fwd_pe}")
        + _kpi("Earnings Growth", growth_text)
        + _kpi("Dividend Rate",
               f"${dividend_rate:,.2f}" if dividend_rate is not None else "N/A")
        + _kpi("Dividend Yield",
               f"{dividend_yield:,.2f}%" if dividend_yield is not None else "N/A")
        + "</div>",
        unsafe_allow_html=True,
    )


def render_earnings_dates(snapshot: dict | None) -> None:
    st.info(format_earnings_line(snapshot))


def format_sec_sync_timestamp(value) -> str:
    """Format DB SEC sync timestamp strictly as dd mm yy HH:MM (N/A fallback)."""
    if value is None:
        return "N/A"
    text = str(value).strip()
    if not text:
        return "N/A"
    parsed: datetime | None = None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        for fmt in (
            "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M", "%Y-%m-%d",
        ):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
    if parsed is None:
        return "N/A"
    return parsed.strftime("%d %m %y %H:%M")


def format_sec_sync_caption(badges: dict | None) -> str:
    badges = badges or {}
    sync_text = format_sec_sync_timestamp(badges.get("last_sec_sync_at"))
    fye = badges.get("fiscal_year_end") or "N/A"
    return f"อัปเดต SEC ล่าสุด: {sync_text} · ปิดงบปี (FYE): {fye}"


def render_company_identity(ticker: str, company_name: str) -> None:
    badge_info = load_ticker_badges(ticker) or {}
    snapshot = load_market_snapshot_from_sqlite(ticker) or {}
    sector = str(snapshot.get("sector") or badge_info.get("sic_description") or "").strip()
    industry = str(snapshot.get("industry") or "").strip()
    industry_line = (
        f"{sector} · {industry}"
        if sector and industry and sector != industry
        else (sector or industry)
    )
    security_type = badge_info.get("security_type") or "N/A"
    reporting_currency = badge_info.get("reporting_currency") or "N/A"
    adr_ratio = badge_info.get("adr_ratio")
    try:
        adr_text = f"{float(adr_ratio):g}" if adr_ratio is not None else "N/A"
    except (TypeError, ValueError):
        adr_text = "N/A"
    capital_model = (
        badge_info.get("capital_model_label")
        or format_capital_model(badge_info.get("capital_model"), ticker=ticker)
    )
    metadata_parts = []
    if industry_line:
        metadata_parts.append(
            '<span style="font-size:0.86rem;font-weight:600;opacity:0.86;'
            f'white-space:nowrap;">{html.escape(industry_line)}</span>'
        )
    for text in (
        f"Security Type: {security_type}",
        f"Reporting Currency: {reporting_currency}",
        f"ADR Ratio: {adr_text}",
        f"Capital Model: {capital_model}",
    ):
        metadata_parts.append(
            '<span style="display:inline-flex;align-items:center;'
            "padding:2px 8px;border-radius:999px;"
            "border:1px solid var(--fin-meta-border);"
            "background:var(--fin-meta-bg);"
            "font-size:0.84rem;line-height:1.25;opacity:0.9;"
            f'white-space:nowrap;">{html.escape(str(text))}</span>'
        )
    metadata_html = (
        '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px 8px;'
        'margin-top:5px;line-height:1.3;">'
        + "".join(metadata_parts)
        + "</div>"
    )
    logo = logo_bytes(ticker)
    if logo:
        encoded = base64.b64encode(logo).decode("ascii")
        logo_html = (
            '<img src="data:image/png;base64,'
            f'{encoded}" alt="logo" '
            'style="width:100%;height:100%;object-fit:contain;'
            'border-radius:10px;display:block;" />'
        )
    else:
        logo_html = (
            '<span style="font-size:1.05rem;font-weight:700;opacity:0.8;">'
            f'{html.escape(ticker[:2])}</span>'
        )
    st.markdown(
        '<div style="display:flex;align-items:center;gap:14px;margin:0.05rem 0 0.15rem 0;">'
        '<div style="width:60px;height:60px;flex:0 0 60px;box-sizing:border-box;'
        'padding:4px;border-radius:14px;overflow:hidden;display:flex;'
        'align-items:center;justify-content:center;'
        'border:1px solid var(--fin-meta-border);background:var(--fin-logo-bg);">'
        f'{logo_html}</div>'
        '<div style="min-width:0;">'
        '<div style="font-size:2rem;font-weight:700;line-height:1.15;'
        'letter-spacing:-0.02em;">'
        f'{html.escape(company_name)} ({html.escape(ticker)})</div>'
        f'{metadata_html}'
        '</div></div>',
        unsafe_allow_html=True,
    )


def render_compact_company_identity(ticker: str, company_name: str,
                                    capital_model: str | None = None) -> None:
    logo = logo_bytes(ticker)
    logo_html = ""
    if logo:
        encoded = base64.b64encode(logo).decode("ascii")
        logo_html = (
            '<img src="data:image/png;base64,'
            f'{encoded}" alt="logo" '
            'style="width:30px;height:30px;object-fit:contain;border-radius:8px;" />'
        )
    st.markdown(
        '<div style="display:flex;align-items:center;gap:9px;margin-bottom:0.4rem;">'
        f'{logo_html}'
        '<div>'
        '<div style="font-size:1.1rem;font-weight:600;line-height:1.2;">'
        f'{html.escape(company_name)} ({html.escape(ticker)})</div>'
        '<div style="font-size:0.8rem;opacity:0.7;">'
        f'Capital Model: {html.escape(format_capital_model(capital_model, ticker=ticker))}</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )


def _env_value(key: str) -> str:
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(f"{key}="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.getenv(key, "")


def _save_env_value(key: str, value: str) -> None:
    if is_read_only():
        return
    env_path = PROJECT_ROOT / ".env"
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    replaced = False
    output = []
    for line in lines:
        if line.strip().startswith(f"{key}="):
            output.append(f"{key}={value}")
            replaced = True
        else:
            output.append(line)
    if not replaced:
        output.append(f"{key}={value}")
    env_path.write_text("\n".join(output) + "\n", encoding="utf-8")
    os.environ[key] = value


@st.cache_data(ttl=900, show_spinner=False)
def cached_sec_news(ticker: str) -> list[dict]:
    return fetch_sec_8k_news(ticker, limit=10)


@st.cache_data(ttl=900, show_spinner=False)
def cached_yahoo_news(ticker: str) -> list[dict]:
    return fetch_yahoo_news(ticker, limit=10)


@st.cache_data(ttl=900, show_spinner=False)
def cached_google_news(ticker: str) -> list[dict]:
    return fetch_google_news(ticker, limit=10)


@st.cache_data(ttl=900, show_spinner=False)
def cached_external_news(ticker: str) -> list[dict]:
    """Fetch + merge + translate external feeds once per Streamlit cache window."""
    return merge_external_news(
        fetch_yahoo_news(ticker, limit=10),
        fetch_google_news(ticker, limit=10),
    )


NEWS_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Thai:wght@400;500;600;700&display=swap');
.news-card {
  font-family: "IBM Plex Sans Thai", "Inter", "Noto Sans Thai", ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  border: 1px solid var(--fin-border);
  border-radius: 14px;
  overflow: hidden;
  background: var(--fin-panel);
  color: var(--fin-text);
  min-height: 430px;
  display: flex;
  flex-direction: column;
  margin-bottom: 1rem;
}
.news-image-wrap {
  position: relative;
  width: 100%;
  aspect-ratio: 16 / 9;
  background: linear-gradient(135deg, var(--fin-surface), var(--fin-panel));
  overflow: hidden;
}
.news-image-fallback {
  position: absolute;
  inset: 0;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 1rem;
  text-align: center;
  font-size: .82rem;
  font-weight: 600;
  letter-spacing: .02em;
  color: var(--fin-muted);
}
.news-image-wrap img {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  object-fit: cover;
  z-index: 1;
}
.news-card-body { padding: .9rem 1rem 1rem; display: flex; flex-direction: column; gap: .45rem; flex: 1; }
.news-badge {
  display: inline-block;
  width: fit-content;
  padding: .18rem .55rem;
  border-radius: 999px;
  font-size: .72rem;
  font-weight: 600;
  background: var(--fin-news-badge-bg);
  color: var(--fin-news-badge-text);
}
.news-meta { font-size: .78rem; color: var(--fin-faint); opacity: .68; }
.news-title-th { font-size: 1.05rem; font-weight: 600; line-height: 1.65; margin: .15rem 0; }
.news-original { font-size: .88rem; line-height: 1.65; opacity: .66; }
.news-summary { font-size: .88rem; line-height: 1.65; opacity: .82; }
.news-link {
  margin-top: auto;
  padding-top: .55rem;
  color: var(--fin-accent);
  font-size: .85rem;
  font-weight: 600;
  text-decoration: none;
}
.news-link:hover { text-decoration: underline; }
.news-card.news-card-compact {
  min-height: 0;
  margin-bottom: .55rem;
  border-radius: 10px;
}
.news-card-compact .news-card-body { padding: .55rem .7rem .6rem; gap: .22rem; }
.news-card-compact .news-title-th { font-size: .95rem; line-height: 1.45; margin: 0; }
.news-card-compact .news-original,
.news-card-compact .news-summary { font-size: .8rem; line-height: 1.45; }
.news-card-compact .news-link { padding-top: .3rem; font-size: .8rem; }
"""


def _news_image_html(row: dict) -> str:
    image = str(row.get("image_url") or "").strip()
    publisher = html.escape(str(row.get("publisher") or "ภายนอก"))
    fallback = f'<div class="news-image-fallback">{publisher}<br>แหล่งข้อมูลภายนอก</div>'
    if not image.startswith(("http://", "https://")):
        return f'<div class="news-image-wrap">{fallback}</div>'
    return (
        '<div class="news-image-wrap">'
        f'{fallback}'
        f'<img src="{html.escape(image, quote=True)}" alt="news image" loading="lazy" '
        "onerror=\"this.style.display='none'\">"
        '</div>'
    )


def news_card_html(row: dict, kind: str, compact: bool = False) -> str:
    title_en = str(row.get("title") or "")
    title_th = str(row.get("title_th") or "")
    summary_en = str(row.get("summary_en") or "")
    summary_th = str(row.get("summary_th") or "")
    if kind == "sec":
        badge = row.get("category") or "SEC 8-K"
        date = row.get("date") or "N/A"
        heading = ""
        if compact:
            meta = f"{date} · Items {row.get('items') or 'N/A'}"
            body_text = summary_th or "คำแปลภาษาไทยยังไม่พร้อม"
            body = html.escape(body_text[:220] + ("…" if len(body_text) > 220 else ""))
            original_text = summary_en[:120] + ("…" if len(summary_en) > 120 else "")
            original = html.escape(original_text) if summary_en else ""
            extra = ""
        else:
            meta = f"SEC EDGAR · {date}"
            body = html.escape(summary_th or "คำแปลภาษาไทยยังไม่พร้อม")
            original = html.escape(summary_en[:350]) if summary_en else ""
            extra = f"Items: {html.escape(str(row.get('items') or 'N/A'))}"
    else:
        badge = row.get("source") or "ภายนอก"
        heading = html.escape(title_th or title_en or "ไม่มีชื่อข่าว")
        meta = f"{html.escape(str(row.get('publisher') or 'ภายนอก'))} · {html.escape(str(row.get('published') or 'N/A'))}"
        snippet_raw = (
            summary_en or row.get("snippet") or row.get("summary")
            or row.get("description") or ""
        )
        snippet = clean_external_snippet(str(snippet_raw), limit=240)
        if not snippet:
            snippet = clean_external_snippet(title_en, limit=240)
        body = html.escape(summary_th or snippet)
        original = (
            html.escape(title_en)
            if title_th and title_en and title_th != title_en else ""
        )
        extra = ""
    link = str(row.get("link") or "")
    link_html = (
        f'<a class="news-link" href="{html.escape(link, quote=True)}" '
        'target="_blank" rel="noopener noreferrer">อ่านฉบับเต็ม ↗</a>'
        if link.startswith(("http://", "https://")) else ""
    )
    image_html = "" if kind == "sec" else _news_image_html(row)
    primary = heading if heading else body
    secondary = body if heading and body else ""
    return (
        f'<div class="news-card news-card-{kind}{" news-card-compact" if compact else ""}">'
        f'{image_html}' 
        '<div class="news-card-body">'
        f'<span class="news-badge">{html.escape(str(badge))}</span>'
        f'<div class="news-meta">{meta}</div>'
        + (f'<div class="news-title-th">{primary}</div>' if primary else "")
        + (f'<div class="news-original">ต้นฉบับ: {original}</div>' if original else "")
        + (f'<div class="news-summary">{secondary}</div>' if secondary else "")
        + (f'<div class="news-meta">{extra}</div>' if extra else "")
        + f'{link_html}</div></div>'
    )


def render_news_card(column, row: dict, kind: str) -> None:
    with column:
        column.markdown(news_card_html(row, kind), unsafe_allow_html=True)


def render_news_grid(rows: list[dict], kind: str, columns: int = 3) -> None:
    for start in range(0, len(rows), columns):
        grid_columns = st.columns(columns)
        for column, row in zip(grid_columns, rows[start:start + columns]):
            render_news_card(column, row, kind)


def render_news_tab(ticker: str) -> None:
    st.markdown(f"<style>{NEWS_CSS}</style>", unsafe_allow_html=True)
    st.subheader("ข่าว")
    refresh_news_clicked = (
        False
        if is_read_only()
        else st.button("รีเฟรชข่าว", key=f"refresh_news_{ticker}")
    )
    if skip_enabled("STOCK_APP_SKIP_NEWS"):
        news_left, news_right = st.columns([1.25, 1.0], gap="large")
        with news_left:
            st.markdown(
                "#### ข่าวตลาดและบทวิเคราะห์ภายนอก "
                "(Yahoo Finance & Google News RSS)"
            )
            st.info(
                "Read-Only mode: ข้ามการดึงข่าวจากเครือข่าย"
                if is_read_only()
                else "โหมดทดสอบ: ข้ามการดึงข่าวจากเครือข่าย"
            )
        with news_right:
            st.markdown("#### เหตุการณ์สำคัญจาก SEC (Form 8-K)")
        return

    session_key = f"news_bundle_{ticker}"
    if refresh_news_clicked:
        clear_translation_cache()
        clear_image_cache()
        cached_sec_news.clear()
        cached_yahoo_news.clear()
        cached_google_news.clear()
        cached_external_news.clear()
        sec_rows = list(cached_sec_news(ticker) or [])[:10]
        external_rows = cached_external_news(ticker)
        st.session_state[session_key] = {
            "sec": sec_rows,
            "external": external_rows,
        }

    bundle = st.session_state.get(session_key)
    if bundle is None:
        st.info(
            "กดปุ่ม รีเฟรชข่าว เพื่อโหลดข่าวล่าสุด (ไม่ดึงเครือข่ายอัตโนมัติบนหน้าโหลด; "
            "ผลลัพธ์ถูกแคชไว้ 15 นาทีและแยกตาม ticker)"
        )
        news_left, news_right = st.columns([1.25, 1.0], gap="large")
        with news_left:
            st.markdown(
                "#### ข่าวตลาดและบทวิเคราะห์ภายนอก "
                "(Yahoo Finance & Google News RSS)"
            )
            st.caption(
                "สรุปย่อจากฟีดข่าวโดยไม่ใช้ AI · แหล่งข้อมูลภายนอก — "
                "ไม่ได้นำไปคำนวณในสูตร SEC"
            )
        with news_right:
            st.markdown("#### เหตุการณ์สำคัญจาก SEC (Form 8-K)")
        return

    sec_rows = list(bundle.get("sec") or [])[:10]
    external_rows = bundle.get("external") or []
    news_left, news_right = st.columns([1.25, 1.0], gap="large")
    with news_left:
        st.markdown(
            "#### ข่าวตลาดและบทวิเคราะห์ภายนอก "
            "(Yahoo Finance & Google News RSS)"
        )
        st.caption(
            "สรุปย่อจากฟีดข่าวโดยไม่ใช้ AI · แหล่งข้อมูลภายนอก — "
            "ไม่ได้นำไปคำนวณในสูตร SEC"
        )
        if not external_rows:
            st.info("ไม่พบข่าวภายนอกในขณะนี้")
        st.caption("พาดหัวภาษาไทยแปลด้วย deep-translator/Google Translate "
                   "(ไม่ใช้ AI/LLM) · ต้นฉบับภาษาอังกฤษแสดงบรรทัดรอง")
        render_news_grid(external_rows, "external", columns=2)
    with news_right:
        st.markdown("#### เหตุการณ์สำคัญจาก SEC (Form 8-K)")
        categories = ["ทั้งหมด"] + sorted({
            row.get("category") for row in sec_rows if row.get("category")
        })
        selected_category = st.selectbox(
            "ประเภทเหตุการณ์สำคัญ", categories, key=f"news_category_{ticker}"
        )
        visible_sec = [
            row for row in sec_rows
            if selected_category == "ทั้งหมด" or row.get("category") == selected_category
        ][:10]
        if not visible_sec:
            st.info("ไม่พบรายการ 8-K ตามหมวดที่เลือก")
        else:
            for row in visible_sec:
                st.markdown(
                    news_card_html(row, "sec", compact=True),
                    unsafe_allow_html=True,
                )


AI_STORED_WARNING_PREFIX = "⚠️ รายงาน AI ที่บันทึกไว้ไม่สมบูรณ์ (INCOMPLETE LEGACY REPORT)"


def _stored_ai_context_has_mda(context: str | None) -> bool:
    """Check stored context_snapshot actually contains usable MD&A prose."""
    text = str(context or "")
    if not text.strip():
        return False
    marker = None
    start = -1
    for candidate in ("### MD&A\n", "### MD&A\r\n", "## MD&A\n", "## MD&A\r\n"):
        pos = text.find(candidate)
        if pos >= 0:
            marker = candidate
            start = pos + len(candidate)
            break
    if marker is None:
        fallback = text.find("## 4) MD&A")
        if fallback < 0:
            return False
        start = text.find("\n", fallback)
        if start < 0:
            return False
        start += 1
    end = len(text)
    for end_marker in ("\n### Risk Factors", "\n## Risk Factors",
                       "\n### Risk Factors\n"):
        pos = text.find(end_marker, start)
        if pos >= 0:
            end = min(end, pos)
    section = text[start:end].strip()
    if not section:
        return False
    if ("ไม่พบหัวข้อ MD&A" in section or "ไม่พบเนื้อหา MD&A" in section
            or section in ("N/A", "-", "ไม่พบ")):
        return False
    return True


def validate_stored_ai_analysis(record: dict | None) -> dict:
    """Validate a stored legacy ai_analyses record before display.

    Checks all 1)–10) sections, hardened markdown tables, and whether the
    stored context snapshot contains real MD&A prose (not a placeholder).
    """
    record = record if isinstance(record, dict) else {}
    markdown = (record.get("analysis_markdown")
                or record.get("markdown")
                or record.get("report_markdown") or "")
    context = (record.get("context_snapshot") or record.get("context") or "")
    validation = validate_ai_analysis_report(str(markdown))
    has_mda_context = _stored_ai_context_has_mda(context)
    issues: list[str] = []
    missing = validation.get("missing_sections") or []
    if missing:
        issues.append(
            "ขาดหัวข้อ " + ", ".join(f"{num})" for num in missing)
        )
    table_issues = validation.get("table_issues") or []
    if table_issues:
        first = table_issues[0]
        issues.append(
            f"ตาราง Markdown ไม่สมบูรณ์ ({len(table_issues)} จุด "
            f"เช่นบรรทัด {first.get('line')}: {first.get('reason')})"
        )
    if not has_mda_context:
        issues.append("ไม่มี MD&A context ใน snapshot ที่บันทึกไว้")
    is_complete = bool(validation.get("is_complete")) and has_mda_context
    warning = ""
    if not is_complete:
        warning = (
            f"{AI_STORED_WARNING_PREFIX} — " + " | ".join(issues)
            + " — กรุณาสร้างรายงานใหม่ (Regenerate) ก่อนใช้งาน"
        )
    return {
        "sections_found": validation.get("sections_found") or [],
        "missing_sections": missing,
        "table_issues": table_issues,
        "tables_valid": bool(validation.get("tables_valid")),
        "has_mda_context": has_mda_context,
        "issues": issues,
        "is_complete": is_complete,
        "warning": warning,
    }


def _latest_ai_card(conn, ticker: str, provider: str, label: str, context: str) -> None:
    latest = get_latest_ai_analysis(conn, ticker, provider)
    if latest is None:
        st.info(f"ยังไม่มีผลวิเคราะห์ {label}")
        return
    st.caption(
        f"{label} · {latest.get('model_name')} · "
        f"งวด SEC: {latest.get('filing_period_end') or 'N/A'} · "
        f"{latest.get('created_at')}"
    )
    stored_validation = validate_stored_ai_analysis(latest)
    if not stored_validation["is_complete"]:
        st.warning(stored_validation["warning"])
        st.caption(
            "Legacy/incomplete stored report detected — "
            "please Regenerate the analysis for complete sections, tables and MD&A context."
        )
    st.markdown(str(latest.get("analysis_markdown") or ""))
    with st.expander(f"Context Prompt — {label}"):
        st.code(context or str(latest.get("context_snapshot") or ""), language="markdown")


def _delete_ai_analysis_row(analysis_id: int) -> bool:
    conn = get_connection()
    try:
        removed = delete_ai_analysis(conn, analysis_id)
        conn.commit()
        return removed
    finally:
        conn.close()


LOCAL_ENDPOINT_PRESETS = {
    "LM Studio: http://localhost:1234/v1": "http://localhost:1234/v1",
    "Ollama: http://localhost:11434/v1": "http://localhost:11434/v1",
    "Custom URL": None,
}


def _apply_local_endpoint_preset(ticker: str) -> None:
    selected = st.session_state.get(f"local_preset_{ticker}")
    preset_url = LOCAL_ENDPOINT_PRESETS.get(selected)
    if preset_url:
        st.session_state[f"local_base_url_{ticker}"] = preset_url


def _db_mtime_ns() -> int:
    try:
        return int(Path(DEFAULT_DB_PATH).stat().st_mtime_ns)
    except Exception:
        return 0


@cache_data_with_db_fingerprint(show_spinner=False)
def cached_ai_preview_context(ticker: str, db_mtime: int) -> str:
    """SQLite-only context preview cached by (ticker, db_mtime)."""
    conn = get_connection()
    try:
        return build_ai_analysis_context(
            conn, ticker.upper(), include_narrative=False
        )
    finally:
        conn.close()


def _session_cached_news(ticker: str) -> list[dict]:
    """Read already-cached news from session_state only (no network calls)."""
    bundle = st.session_state.get(f"news_bundle_{ticker}")
    if not isinstance(bundle, dict):
        return []
    items: list[dict] = []
    for row in bundle.get("sec") or []:
        if not isinstance(row, dict):
            continue
        category = row.get("category") or ""
        title = (
            row.get("summary_th") or row.get("summary_en")
            or row.get("items") or row.get("form") or "Form 8-K"
        )
        prefix = f"[8-K{': ' + str(category) if category else ''}]"
        items.append({
            "date": row.get("date") or row.get("filing_date") or "N/A",
            "title": f"{prefix} {title}",
            "source": "SEC EDGAR Form 8-K",
        })
    for row in bundle.get("external") or []:
        if not isinstance(row, dict):
            continue
        title = (
            row.get("title_th") or row.get("title")
            or row.get("title_clean") or row.get("headline") or "N/A"
        )
        items.append({
            "date": row.get("published") or row.get("date") or "N/A",
            "title": title,
            "source": row.get("publisher") or row.get("source") or "External News",
        })
    return items[:25]


def _session_cached_news_key(ticker: str) -> tuple:
    return tuple(
        (
            str(item.get("date") or ""),
            str(item.get("title") or ""),
            str(item.get("source") or ""),
        )
        for item in _session_cached_news(ticker)
    )


@cache_data_with_db_fingerprint(ttl=900, show_spinner=False)
def cached_ai_context(ticker: str, include_narrative: bool = False,
                      cached_news: tuple = ()) -> str:
    """Build full prompt context with SEC narrative only on button click."""
    news_items: list[dict] = []
    for entry in cached_news or ():
        if isinstance(entry, dict):
            news_items.append(entry)
        elif isinstance(entry, (tuple, list)) and len(entry) >= 3:
            news_items.append({
                "date": entry[0], "title": entry[1], "source": entry[2],
            })
    conn = get_connection()
    try:
        return build_ai_analysis_context(
            conn, ticker, include_narrative=include_narrative,
            cached_news=news_items or None,
        )
    finally:
        conn.close()


def _format_elapsed(seconds: float) -> str:
    try:
        total = max(0.0, float(seconds))
    except (TypeError, ValueError):
        total = 0.0
    if total < 60.0:
        return f"{total:.1f} วินาที"
    whole = int(round(total))
    minutes, secs = divmod(whole, 60)
    return f"{minutes} นาที {secs} วินาที"


def _store_ai_duration(ticker: str, provider_key: str, kind: str,
                       seconds: float) -> None:
    try:
        st.session_state[
            f"ai_duration_{ticker}_{provider_key}_{kind}"
        ] = float(seconds)
    except Exception:
        pass


def _set_ai_progress(progress_bar, pct, label: str = "",
                     start_ts: float | None = None,
                     total_seconds: float | None = None,
                     ram_note: str = "") -> None:
    safe = max(0, min(100, int(round(pct))))
    if total_seconds is not None:
        suffix = "วิเคราะห์เสร็จสมบูรณ์"
        if ram_note:
            suffix += f" · {ram_note}"
        text = (
            f"100% | ⏱️ ใช้เวลาทั้งหมด {_format_elapsed(total_seconds)} — {suffix}"
        )
    elif start_ts is not None:
        text = (
            f"{safe}% | ⏱️ {_format_elapsed(time.perf_counter() - start_ts)}"
            f" — {label}"
        )
    else:
        text = f"{safe}% · {label}" if label else f"{safe}%"
    try:
        progress_bar.progress(safe / 100.0, text=text)
    except Exception:
        progress_bar.progress(safe / 100.0)


def _count_ai_sections(text: str) -> int:
    found = set()
    for match in re.finditer(
        r"(?m)^(?:#{1,6}[ \t]+)?(?:\*\*)?(10|[1-9])[.)](?:\*\*)?[ \t]+\S",
        text or "",
    ):
        found.add(int(match.group(1)))
    return len(found)


def _stream_with_progress(stream, progress_bar, start_pct: float = 60,
                          end_pct: float = 95, start_ts: float | None = None,
                          expected_sections=None, phase_label: str = ""):
    """Yield chunks while updating progress from numbered sections + length."""
    full_text = ""
    required = tuple(expected_sections or ())
    for chunk in stream:
        piece = str(chunk)
        full_text += piece
        if required:
            found_sections = {
                int(match.group(1))
                for match in re.finditer(
                    r"(?m)^(?:#{1,6}[ \t]+)?(?:\*\*)?(10|[1-9])[.)](?:\*\*)?[ \t]+\S",
                    full_text,
                )
                if int(match.group(1)) in set(required)
            }
            section_ratio = min(len(found_sections) / max(1, len(required)), 1.0)
            length_ratio = min(len(full_text) / 2500.0, 1.0)
            ratio = min(1.0, 0.65 * section_ratio + 0.35 * length_ratio)
            label = (
                f"กำลังวิเคราะห์และเขียนคำตอบ 10 ข้อ — {phase_label or 'Phase'} "
                f"({len(found_sections)}/{len(required)} sections)"
            )
        else:
            sections = _count_ai_sections(full_text)
            section_ratio = min(sections / 10.0, 1.0)
            length_ratio = min(len(full_text) / 4000.0, 1.0)
            ratio = min(1.0, 0.55 * section_ratio + 0.45 * length_ratio)
            label = f"กำลังวิเคราะห์และเขียนคำตอบ 10 ข้อ ({sections}/10 sections)"
        pct = start_pct + (end_pct - start_pct) * ratio
        _set_ai_progress(
            progress_bar, pct, label,
            start_ts=start_ts,
        )
        yield chunk


def _render_ai_result_card(result: dict) -> None:
    with st.container(border=True):
        st.markdown(f"**{result.get('label') or result.get('provider')}**")
        st.caption(
            f"Model: {result.get('model_name') or 'N/A'} · "
            f"Prompt: {result.get('prompt_label') or 'Custom Prompt'} · "
            "Streaming result — fact-only from SEC + Yahoo Dividend Context"
        )
        if result.get("elapsed_seconds") is not None:
            st.caption(
                f"⏱️ ใช้เวลาประมวลผล: "
                f"{_format_elapsed(result.get('elapsed_seconds'))}"
            )
        if result.get("is_complete") is False:
            st.warning(
                "ผลวิเคราะห์นี้ไม่สมบูรณ์ — ระบบแนบคำเตือนไว้ท้ายข้อความแล้ว"
            )
        stored_validation = None
        if ("analysis_markdown" in result or "context_snapshot" in result
                or result.get("is_legacy") or result.get("is_stored")):
            stored_validation = validate_stored_ai_analysis({
                "analysis_markdown": result.get("analysis_markdown")
                or result.get("markdown") or "",
                "context_snapshot": result.get("context_snapshot")
                or result.get("context") or "",
            })
            if not stored_validation["is_complete"]:
                st.warning(stored_validation["warning"])
                st.caption(
                    "Legacy/incomplete stored report detected — "
                    "please Regenerate the analysis for complete sections, tables and MD&A context."
                )
        st.markdown(str(result.get("markdown") or result.get("analysis_markdown") or ""))
        for exchange in result.get("followups", []) or []:
            st.divider()
            st.markdown(f"**Follow-up:** {exchange.get('question')}")
            if exchange.get("elapsed_seconds") is not None:
                st.caption(
                    f"⏱️ ใช้เวลาประมวลผล: "
                    f"{_format_elapsed(exchange.get('elapsed_seconds'))}"
                )
            st.markdown(str(exchange.get("answer") or ""))


def _persist_ai_result(ticker: str, result: dict, context: str) -> None:
    if is_read_only():
        return
    try:
        conn = get_connection()
        try:
            insert_ai_analysis(conn, {
                "ticker": ticker,
                "provider": result.get("provider"),
                "model_name": result.get("model_name"),
                "filing_accession": None,
                "filing_period_end": None,
                "analysis_markdown": result.get("markdown"),
                "context_snapshot": context,
            })
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def _prepare_local_lm(base_url: str, model_id: str, progress_bar=None,
                      start_ts: float | None = None) -> bool:
    """Auto-start lms server / switch model with progress bar updates."""
    if progress_bar is not None:
        _set_ai_progress(
            progress_bar, 25, "ตรวจสอบ/เปิดเซิร์ฟเวอร์ Local AI",
            start_ts=start_ts,
        )

    def _on_status(message: str) -> None:
        if progress_bar is None:
            return
        text = str(message)
        if any(token in text for token in ("unload", "load ", "โหลดโมเดล")):
            _set_ai_progress(progress_bar, 45, text, start_ts=start_ts)
        else:
            _set_ai_progress(progress_bar, 25, text, start_ts=start_ts)

    try:
        ready = ensure_local_lm_ready(
            base_url, model_id, on_status=_on_status
        )
    except AIEngineError as exc:
        if progress_bar is not None:
            _set_ai_progress(
                progress_bar, 25, "เตรียม Local AI ไม่สำเร็จ",
                start_ts=start_ts,
            )
        st.error(f"Local AI: {exc}")
        return False
    except Exception as exc:
        if progress_bar is not None:
            _set_ai_progress(
                progress_bar, 25, "เตรียม Local AI ไม่สำเร็จ",
                start_ts=start_ts,
            )
        st.error(f"Local AI: {type(exc).__name__}: {exc}")
        return False
    details = []
    if ready.get("started_server"):
        details.append("เริ่ม lms server อัตโนมัติ")
    if ready.get("unloaded_all"):
        details.append("unload โมเดลเดิมทั้งหมด")
    if ready.get("loaded_model"):
        details.append(
            f"load {model_id} (context-length {ready.get('context_length')})"
        )
    if not details:
        details.append("โมเดลพร้อมใช้งานอยู่แล้ว")
    if progress_bar is not None:
        _set_ai_progress(
            progress_bar, 45,
            f"โหลดโมเดลเข้าหน่วยความจำแล้ว · {' · '.join(details)}",
            start_ts=start_ts,
        )
    return True


def render_ai_analysis_tab(ticker: str) -> None:
    st.subheader("AI Analysis")
    st.caption(
        "AI Research Workspace — ใช้ Context จาก SEC EDGAR + "
        "Yahoo Finance Dividend/Technical (Display-Only) เท่านั้น"
    )

    prompt_text = st.text_area(
        "Prompt / Instruction",
        value=STOCK_MASTER_AI_PROMPT,
        height=280,
        key=f"ai_prompt_{ticker}",
        help=(
            "แก้ไขโจทย์ได้ตามต้องการ ระบบจะแนบ SEC EDGAR + Yahoo Dividend/Technical "
            "Context ให้อัตโนมัติ และห้ามใช้ข้อมูลนอกระบบ"
        ),
    )
    prompt_label = (
        "Stock Master AI"
        if (prompt_text or "").strip() == STOCK_MASTER_AI_PROMPT.strip()
        else "Custom Prompt"
    )

    with st.expander("ดู Context ที่ส่งให้ AI (SEC + Yahoo Dividend Payload)"):
        st.caption(
            "อ่านอย่างเดียว — Context หลักจาก SEC EDGAR + Yahoo Finance Dividend/Technical "
            "(Display-Only) (MD&A/Risk Factors จะโหลดจาก SEC เมื่อกดวิเคราะห์เท่านั้น; "
            "ไม่เรียก LLM หรือเน็ตเวิร์กอัตโนมัติบนหน้าโหลด)"
        )
        try:
            st.code(
                cached_ai_preview_context(ticker, _db_mtime_ns()),
                language="markdown",
            )
        except Exception as exc:
            st.info(f"ไม่สามารถสร้าง Context ได้: {type(exc).__name__}: {exc}")

    try:
        stored_conn = get_connection()
        try:
            stored_analyses = list_ai_analyses(stored_conn, ticker)
        finally:
            stored_conn.close()
    except Exception:
        stored_analyses = []
    if stored_analyses:
        with st.expander("🗂️ ผลวิเคราะห์ AI ที่บันทึกไว้ (Stored History)", expanded=False):
            for stored_record in stored_analyses[:10]:
                stored_validation = validate_stored_ai_analysis(stored_record)
                st.markdown(
                    f"**{str(stored_record.get('provider') or 'N/A')} · "
                    f"{stored_record.get('model_name') or 'N/A'} · "
                    f"{stored_record.get('created_at') or 'N/A'}**"
                )
                if not stored_validation["is_complete"]:
                    st.warning(stored_validation["warning"])
                else:
                    st.caption(
                        "✅ ผ่านการตรวจสอบครบ 10 ข้อ / ตาราง Markdown / MD&A context"
                    )
                with st.expander("แสดงรายงานที่บันทึกไว้ (Stored Report)", expanded=False):
                    st.markdown(str(stored_record.get("analysis_markdown") or ""))

    workspace_key = f"ai_workspace_{ticker}"
    workspace = st.session_state.get(workspace_key)
    if not isinstance(workspace, dict):
        workspace = {}

    def _run_streaming_result(
        provider_key: str,
        label: str,
        model_name: str,
        stream_factory,
        progress_bar,
        start_pct: int,
        end_pct: int,
        context: str,
        start_ts: float,
    ) -> dict | None:
        with st.container(border=True):
            st.markdown(f"**{label}**")
            st.caption(f"Model: {model_name} · Streaming پاسخ...")
            _set_ai_progress(
                progress_bar, start_pct,
                "กำลังวิเคราะห์และเขียนคำตอบ 10 ข้อ",
                start_ts=start_ts,
            )
            try:
                streamed = st.write_stream(
                    _stream_with_progress(
                        stream_factory(), progress_bar,
                        start_pct=start_pct, end_pct=end_pct,
                        start_ts=start_ts,
                    )
                )
                markdown = (
                    streamed if isinstance(streamed, str)
                    else "".join(str(part) for part in (streamed or []))
                )
            except AIEngineError as exc:
                st.error(f"{label}: {exc}")
                return None
            except Exception as exc:
                st.error(f"{label}: {type(exc).__name__}: {exc}")
                return None
            if not (markdown or "").strip():
                st.warning(f"{label}: ไม่ได้รับข้อความจากโมเดล")
                return None
            total_sec = time.perf_counter() - start_ts
            result = {
                "provider": provider_key,
                "label": label,
                "model_name": model_name,
                "prompt": prompt_text,
                "prompt_label": prompt_label,
                "markdown": markdown,
                "followups": [],
                "elapsed_seconds": total_sec,
                "context_snapshot": context,
            }
            workspace[provider_key] = result
            st.session_state[workspace_key] = workspace
            _store_ai_duration(ticker, provider_key, "main", total_sec)
            _persist_ai_result(ticker, result, context)
            st.caption(f"⏱️ ใช้เวลาประมวลผล: {_format_elapsed(total_sec)}")
            # Completed progress: 100% — วิเคราะห์เสร็จสมบูรณ์
            _set_ai_progress(
                progress_bar, 100,
                start_ts=start_ts, total_seconds=total_sec,
            )
            return result

    def _run_multiphase_result(
        provider_key: str,
        label: str,
        model_name: str,
        phase_stream_factory,
        progress_bar,
        start_pct: int,
        end_pct: int,
        context: str,
        start_ts: float,
    ) -> dict | None:
        """Stream 4 sequential phases via engine orchestrator + validation."""
        with st.container(border=True):
            st.markdown(f"**{label}**")
            st.caption(
                f"Model: {model_name} · Multi-phase streaming "
                f"({len(AI_ANALYSIS_PHASE_SPECS)} phases)…"
            )
            _set_ai_progress(
                progress_bar, start_pct,
                "กำลังวิเคราะห์และเขียนคำตอบ 10 ข้อ (Phase 1/4)",
                start_ts=start_ts,
            )

            def _phase_stream(phase_prompt: str, meta: dict) -> str:
                phase_no = int(meta.get("phase") or 1)
                sections = tuple(meta.get("sections") or ())
                phase_count = max(1, len(AI_ANALYSIS_PHASE_SPECS))
                phase_start = start_pct + (end_pct - start_pct) * (phase_no - 1) / phase_count
                phase_end = start_pct + (end_pct - start_pct) * phase_no / phase_count
                if meta.get("is_retry"):
                    st.markdown(
                        f"**🔁 Retry Phase {phase_no}/{phase_count} — "
                        f"{meta.get('retry_reason') or ''}**"
                    )
                else:
                    st.caption(
                        f"Phase {phase_no}/{phase_count} — "
                        f"{meta.get('label') or sections}"
                    )
                _set_ai_progress(
                    progress_bar, phase_start,
                    f"กำลังวิเคราะห์และเขียนคำตอบ 10 ข้อ — Phase {phase_no}/{phase_count}",
                    start_ts=start_ts,
                )
                stream = phase_stream_factory(phase_prompt, meta)
                streamed = st.write_stream(
                    _stream_with_progress(
                        stream, progress_bar,
                        start_pct=phase_start, end_pct=phase_end,
                        start_ts=start_ts,
                        expected_sections=sections,
                        phase_label=f"Phase {phase_no}/{phase_count}",
                    )
                )
                markdown = (
                    streamed if isinstance(streamed, str)
                    else "".join(str(part) for part in (streamed or []))
                )
                if markdown.strip():
                    st.markdown("")
                return markdown

            try:
                report = generate_ai_analysis_phases(
                    context, _phase_stream, base_prompt=prompt_text,
                    max_retries=1,
                )
            except AIEngineError as exc:
                st.error(f"{label}: {exc}")
                return None
            except Exception as exc:
                st.error(f"{label}: {type(exc).__name__}: {exc}")
                return None
            markdown = str(report.get("markdown") or "")
            if not markdown.strip():
                st.warning(f"{label}: ไม่ได้รับข้อความจากโมเดล")
                return None
            if not report.get("is_complete"):
                st.warning(
                    "AI Analysis ไม่สมบูรณ์ — ระบบแนบคำเตือนไว้ท้ายรายงานแล้ว"
                )
            else:
                st.caption(
                    "✅ ตรวจสอบครบ 10 ข้อ และตาราง Markdown สมบูรณ์"
                )
            total_sec = time.perf_counter() - start_ts
            result = {
                "provider": provider_key,
                "label": label,
                "model_name": model_name,
                "prompt": prompt_text,
                "prompt_label": prompt_label,
                "markdown": markdown,
                "followups": [],
                "elapsed_seconds": total_sec,
                "is_complete": bool(report.get("is_complete")),
                "warnings": list(report.get("warnings") or []),
                "phase_count": int(report.get("phase_count") or 4),
                "context_snapshot": context,
            }
            workspace[provider_key] = result
            st.session_state[workspace_key] = workspace
            _store_ai_duration(ticker, provider_key, "main", total_sec)
            _persist_ai_result(ticker, result, context)
            st.caption(f"⏱️ ใช้เวลาประมวลผล: {_format_elapsed(total_sec)}")
            _set_ai_progress(
                progress_bar, 100,
                start_ts=start_ts, total_seconds=total_sec,
            )
            return result

    def _process_followup(
        provider_key: str,
        label: str,
        question: str,
        progress_bar,
        *,
        is_local: bool,
        local_base_url: str = "",
        local_model_name: str = "",
        deepseek_api_key: str = "",
        deepseek_model_name: str = "",
    ) -> None:
        result = workspace.get(provider_key) or {}
        if not result:
            st.warning(f"กรุณารันวิเคราะห์ด้วย {label} ก่อน แล้วจึงถาม Follow-up")
            return
        if not (question or "").strip():
            st.warning("กรุณาพิมพ์คำถาม Follow-up")
            return
        start_ts = time.perf_counter()
        appended = False
        elapsed_sec: float | None = None
        try:
            try:
                _set_ai_progress(
                    progress_bar, 10 if is_local else 15,
                    "เตรียม Context ข้อมูลหุ้น",
                    start_ts=start_ts,
                )
                follow_context = cached_ai_context(
                    ticker, include_narrative=True,
                    cached_news=_session_cached_news_key(ticker),
                )
            except Exception as exc:
                st.error(f"สร้าง Context ไม่สำเร็จ: {type(exc).__name__}: {exc}")
                return
            prior = str(result.get("markdown") or "")
            for exchange in result.get("followups", []) or []:
                prior += (
                    f"\n\nFollow-up: {exchange.get('question')}\n"
                    f"Answer: {exchange.get('answer')}"
                )
            stream = None
            if is_local:
                follow_model = result.get("model_name") or local_model_name
                _set_ai_progress(
                    progress_bar, 25, "ตรวจสอบ/เปิดเซิร์ฟเวอร์ Local AI",
                    start_ts=start_ts,
                )
                if _prepare_local_lm(local_base_url, follow_model, progress_bar,
                                     start_ts=start_ts):
                    stream = stream_local_ai_analysis(
                        follow_context, base_url=local_base_url,
                        model_name=follow_model,
                        prompt=result.get("prompt") or prompt_text,
                        prior_response=prior, follow_up=question.strip(),
                    )
            else:
                _set_ai_progress(
                    progress_bar, 35, "เชื่อมต่อ DeepSeek API",
                    start_ts=start_ts,
                )
                stream = stream_deepseek_analysis(
                    follow_context, api_key=deepseek_api_key,
                    model_name=result.get("model_name") or deepseek_model_name,
                    prompt=result.get("prompt") or prompt_text,
                    prior_response=prior, follow_up=question.strip(),
                )
            if stream is None:
                return
            _set_ai_progress(
                progress_bar, 50, "กำลังวิเคราะห์และเขียนคำตอบ Follow-up",
                start_ts=start_ts,
            )
            answer = ""
            with st.container(border=True):
                st.markdown(f"**Follow-up — {label}**")
                st.caption(f"Question: {question.strip()}")
                try:
                    streamed = st.write_stream(
                        _stream_with_progress(
                            stream, progress_bar, start_pct=50, end_pct=95,
                            start_ts=start_ts,
                        )
                    )
                    answer = (
                        streamed if isinstance(streamed, str)
                        else "".join(str(part) for part in (streamed or []))
                    )
                except AIEngineError as exc:
                    st.error(f"Follow-up: {exc}")
                except Exception as exc:
                    st.error(f"Follow-up: {type(exc).__name__}: {exc}")
                if answer.strip():
                    elapsed_sec = time.perf_counter() - start_ts
                    st.caption(
                        f"⏱️ ใช้เวลาประมวลผล: {_format_elapsed(elapsed_sec)}"
                    )
            if answer.strip():
                elapsed_sec = elapsed_sec or (time.perf_counter() - start_ts)
                result.setdefault("followups", []).append({
                    "question": question.strip(),
                    "answer": answer,
                    "elapsed_seconds": elapsed_sec,
                })
                workspace[provider_key] = result
                st.session_state[workspace_key] = workspace
                _store_ai_duration(
                    ticker, provider_key, "followup", elapsed_sec,
                )
                appended = True
        finally:
            if is_local:
                total_sec = time.perf_counter() - start_ts
                unload_local_models(local_base_url)
                _store_ai_duration(
                    ticker, provider_key, "followup", total_sec,
                )
                _set_ai_progress(
                    progress_bar, 100,
                    start_ts=start_ts, total_seconds=total_sec,
                    ram_note="คืนหน่วยความจำ RAM เรียบร้อยแล้ว",
                )
        if appended and not is_local:
            total_sec = elapsed_sec or (time.perf_counter() - start_ts)
            _store_ai_duration(ticker, provider_key, "followup", total_sec)
            _set_ai_progress(
                progress_bar, 100,
                start_ts=start_ts, total_seconds=total_sec,
            )

    _ro = is_read_only()
    if _ro:
        ai_tabs = st.tabs(["☁️ DeepSeek API"])
        _local_tab = None
        _deepseek_tab = ai_tabs[0]
    else:
        ai_tabs = st.tabs(["🖥️ Local AI", "☁️ DeepSeek API"])
        _local_tab = ai_tabs[0]
        _deepseek_tab = ai_tabs[1]

    if _local_tab is not None:
        with _local_tab:
            with st.expander("⚙️ ตั้งค่า Local AI — LM Studio / Ollama / Bionic", expanded=False):
                preset_labels = list(LOCAL_ENDPOINT_PRESETS)
                st.selectbox(
                    "Local Endpoint Preset", preset_labels,
                    index=0, key=f"local_preset_{ticker}",
                    on_change=_apply_local_endpoint_preset, args=(ticker,),
                )
                base_url = st.text_input(
                    "Local Base URL", value=LOCAL_DEFAULT_BASE_URL,
                    key=f"local_base_url_{ticker}",
                )
                discovered = st.session_state.get(f"local_models_{ticker}", [])
                local_options = list(dict.fromkeys(
                    ["qwen/qwen4-35b-a3b", "google/gemma-4-26b-a4b-qat"]
                    + list(LOCAL_MODEL_OPTIONS) + list(discovered)
                ))
                default_local_index = (
                    local_options.index(LOCAL_DEFAULT_MODEL)
                    if LOCAL_DEFAULT_MODEL in local_options else 0
                )
                local_model = st.selectbox(
                    "Local Model", local_options,
                    index=default_local_index, key=f"local_model_{ticker}",
                )
                if st.button("ค้นหาโมเดลในเครื่อง", key=f"discover_local_{ticker}",
                             width="stretch"):
                    st.session_state[f"local_models_{ticker}"] = list_local_ai_models(base_url)
                    st.rerun()
                st.caption(
                    f"ค้นหาโมเดลจาก `{base_url.rstrip('/')}/models` แล้วเพิ่มเข้าตัวเลือกอัตโนมัติ "
                    "(ใช้ได้กับ LM Studio / Ollama โดยไม่ต้องผ่าน Bionic)"
                )

            local_button_columns = st.columns(2, gap="small")
            with local_button_columns[0]:
                run_local = st.button(
                    "วิเคราะห์ด้วย Local AI",
                    key=f"run_local_{ticker}",
                    width="stretch",
                )
            with local_button_columns[1]:
                unload_local_clicked = st.button(
                    "คืน RAM",
                    key=f"unload_local_{ticker}",
                    width="stretch",
                    help="Emergency fallback: รัน lms unload --all เพื่อคืน RAM ทันที",
                )
            local_progress = st.progress(0, text="0%")
            if run_local:
                start_ts = time.perf_counter()
                local_context = ""
                try:
                    try:
                        _set_ai_progress(
                            local_progress, 10, "เตรียม Context ข้อมูลหุ้น",
                            start_ts=start_ts,
                        )
                        local_context = cached_ai_context(
                            ticker, include_narrative=True,
                            cached_news=_session_cached_news_key(ticker),
                        )
                    except Exception as exc:
                        st.error(f"สร้าง Context ไม่สำเร็จ: {type(exc).__name__}: {exc}")
                    if local_context:
                        _set_ai_progress(
                            local_progress, 25,
                            "ตรวจสอบ/เปิดเซิร์ฟเวอร์ Local AI",
                            start_ts=start_ts,
                        )
                        if _prepare_local_lm(base_url, local_model, local_progress,
                                             start_ts=start_ts):
                            _set_ai_progress(
                                local_progress, 45,
                                "โหลดโมเดลเข้าหน่วยความจำ",
                                start_ts=start_ts,
                            )
                            _run_multiphase_result(
                                "local_ai", "Local AI", local_model,
                                lambda phase_prompt, meta: stream_local_ai_analysis_phase(
                                    local_context, base_url=base_url,
                                    model_name=local_model, prompt=phase_prompt,
                                    expected_sections=tuple(meta.get("sections") or ()),
                                ),
                                local_progress, 45, 95, local_context,
                                start_ts=start_ts,
                            )
                finally:
                    total_sec = time.perf_counter() - start_ts
                    unload_local_models(base_url)
                    _store_ai_duration(ticker, "local_ai", "main", total_sec)
                    _set_ai_progress(
                        local_progress, 100,
                        start_ts=start_ts, total_seconds=total_sec,
                        ram_note="คืนหน่วยความจำ RAM เรียบร้อยแล้ว",
                    )
            elif workspace.get("local_ai"):
                _render_ai_result_card(workspace["local_ai"])
            else:
                st.info("พร้อมสำหรับ Local AI — กดปุ่มวิเคราะห์ด้วย Local AI")
            if unload_local_clicked:
                unload_result = unload_local_models(base_url)
                if unload_result.get("unloaded_all"):
                    st.success(
                        "คืน RAM แล้ว — lms unload --all ถูกเรียกและ unload โมเดลทั้งหมดแล้ว"
                    )
                else:
                    st.info("คืน RAM แล้ว (ไม่มีโมเดลที่โหลดอยู่ หรือ lms ไม่พร้อมใช้งาน)")

            st.markdown("#### Follow-up Q&A — Local AI")
            local_followup_question = st.text_input(
                "ถามคำถามเจาะลึกเพิ่มเติมกับ Local AI...",
                placeholder="ถามคำถามเจาะลึกเพิ่มเติมกับ Local AI...",
                key=f"ai_followup_local_{ticker}",
            )
            local_followup_clicked = st.button(
                "ส่งคำถาม Follow-up (Local AI)",
                key=f"followup_submit_local_{ticker}",
            )
            if local_followup_clicked:
                _process_followup(
                    "local_ai", "Local AI", local_followup_question,
                    local_progress, is_local=True,
                    local_base_url=base_url, local_model_name=local_model,
                )
    with _deepseek_tab:
        with st.expander("⚙️ ตั้งค่า DeepSeek API", expanded=False):
            if is_read_only():
                deepseek_key = ""
                st.caption(
                    "Read-Only mode: ใช้ DEEPSEEK_API_KEY จาก environment/Secrets "
                    "(ไม่บันทึก key ลง .env)"
                )
            else:
                key_value = _env_value("DEEPSEEK_API_KEY")
                deepseek_key = st.text_input(
                    "DeepSeek API Key", value=key_value, type="password",
                    key=f"deepseek_key_{ticker}",
                )
                if st.button("บันทึก API Key ลง .env", key=f"save_deepseek_key_{ticker}",
                             width="stretch"):
                    if deepseek_key.strip():
                        _save_env_value("DEEPSEEK_API_KEY", deepseek_key.strip())
                        st.success("บันทึก DEEPSEEK_API_KEY ลง .env แล้ว")
            deepseek_model = st.selectbox(
                "DeepSeek Model", list(DEEPSEEK_MODELS),
                index=0, key=f"deepseek_model_{ticker}",
            )
            st.caption("DeepSeek API: deepseek-chat / deepseek-reasoner")

        run_deepseek = st.button(
            "วิเคราะห์ด้วย DeepSeek API", key=f"run_deepseek_{ticker}", width="stretch"
        )
        deepseek_progress = st.progress(0, text="0%")
        if run_deepseek:
            start_ts = time.perf_counter()
            try:
                _set_ai_progress(
                    deepseek_progress, 15, "เตรียม Context ข้อมูลหุ้น",
                    start_ts=start_ts,
                )
                deepseek_context = cached_ai_context(
                    ticker, include_narrative=True,
                    cached_news=_session_cached_news_key(ticker),
                )
            except Exception as exc:
                st.error(f"สร้าง Context ไม่สำเร็จ: {type(exc).__name__}: {exc}")
                deepseek_context = ""
            if deepseek_context:
                _set_ai_progress(
                    deepseek_progress, 35, "เชื่อมต่อ DeepSeek API",
                    start_ts=start_ts,
                )
                _run_multiphase_result(
                    "deepseek_api", "DeepSeek API", deepseek_model,
                    lambda phase_prompt, meta: stream_deepseek_analysis_phase(
                        deepseek_context, api_key=deepseek_key,
                        model_name=deepseek_model, prompt=phase_prompt,
                        expected_sections=tuple(meta.get("sections") or ()),
                    ),
                    deepseek_progress, 40, 95, deepseek_context,
                    start_ts=start_ts,
                )
        elif workspace.get("deepseek_api"):
            _render_ai_result_card(workspace["deepseek_api"])
        else:
            st.info("พร้อมสำหรับ DeepSeek API — กดปุ่มวิเคราะห์ด้วย DeepSeek API")

        st.markdown("#### Follow-up Q&A — DeepSeek API")
        deepseek_followup_question = st.text_input(
            "ถามคำถามเจาะลึกเพิ่มเติมกับ DeepSeek API...",
            placeholder="ถามคำถามเจาะลึกเพิ่มเติมกับ DeepSeek API...",
            key=f"ai_followup_deepseek_{ticker}",
        )
        deepseek_followup_clicked = st.button(
            "ส่งคำถาม Follow-up (DeepSeek API)",
            key=f"followup_submit_deepseek_{ticker}",
        )
        if deepseek_followup_clicked:
            _process_followup(
                "deepseek_api", "DeepSeek API", deepseek_followup_question,
                deepseek_progress, is_local=False,
                deepseek_api_key=deepseek_key,
                deepseek_model_name=deepseek_model,
            )


def normalize_pdf_section_order(order, available=None) -> list[str]:
    """Normalize a PDF section order and append missing available sections."""
    available_list = list(available or PDF_SELECTABLE_SECTIONS)
    normalized: list[str] = []
    if isinstance(order, (list, tuple)):
        for key in order:
            key_text = str(key)
            if key_text in available_list and key_text not in normalized:
                normalized.append(key_text)
    for key in available_list:
        if key not in normalized:
            normalized.append(key)
    return normalized


def move_pdf_section_order(order, page_id: str, direction: int,
                           selected: list[str] | None = None) -> list[str]:
    """Move a selected PDF section up (-1) or down (+1) in output order."""
    normalized = normalize_pdf_section_order(order)
    if selected is None:
        target_list = list(normalized)
        if page_id not in target_list:
            return normalized
        index = target_list.index(page_id)
        new_index = index + int(direction)
        if new_index < 0 or new_index >= len(target_list):
            return normalized
        target_list[index], target_list[new_index] = (
            target_list[new_index], target_list[index]
        )
        return target_list
    selected_set = {str(key) for key in selected if str(key) in normalized}
    visible = [key for key in normalized if key in selected_set]
    if page_id not in visible:
        return normalized
    index = visible.index(page_id)
    new_index = index + int(direction)
    if new_index < 0 or new_index >= len(visible):
        return normalized
    visible[index], visible[new_index] = visible[new_index], visible[index]
    slots = [i for i, key in enumerate(normalized) if key in selected_set]
    result = list(normalized)
    for slot, key in zip(slots, visible):
        result[slot] = key
    return result


def render_export_pdf_tab(ticker: str) -> None:
    if is_read_only():
        return
    st.subheader("📄 Export PDF")
    orientation_label = st.radio(
        "รูปแบบหน้ากระดาษ",
        options=[
            "A4 แนวนอน (แนะนำสำหรับตารางงบและกราฟ)",
            "A4 แนวตั้ง",
        ],
        index=0,
        horizontal=True,
        key=f"pdf_orientation_{ticker}",
    )
    pdf_orientation = (
        "portrait" if orientation_label == "A4 แนวตั้ง" else "landscape"
    )

    st.markdown("#### Selectable Sections")
    order_state_key = f"pdf_section_order_{ticker}"
    order_state = normalize_pdf_section_order(
        st.session_state.get(order_state_key),
        available=list(resolve_pdf_page_order(None)),
    )
    st.session_state[order_state_key] = order_state
    for key in order_state:
        st.session_state.setdefault(f"pdf_section_{ticker}_{key}", True)
    select_cols = st.columns(2, gap="small")
    select_all_clicked = select_cols[0].button(
        "เลือกทั้งหมด", key=f"pdf_select_all_{ticker}", width="stretch"
    )
    clear_all_clicked = select_cols[1].button(
        "ล้างการเลือก", key=f"pdf_clear_all_{ticker}", width="stretch"
    )
    if select_all_clicked:
        for key in order_state:
            st.session_state[f"pdf_section_{ticker}_{key}"] = True
    if clear_all_clicked:
        for key in order_state:
            st.session_state[f"pdf_section_{ticker}_{key}"] = False
    selected_sections: list[str] = []
    for key in order_state:
        if st.checkbox(
            PDF_SECTION_LABELS.get(key, key),
            key=f"pdf_section_{ticker}_{key}",
        ):
            selected_sections.append(key)

    st.markdown("#### ลำดับการแสดงผลใน PDF (Output Order)")
    if not selected_sections:
        st.caption("ยังไม่ได้เลือกส่วน — PDF จะมีเฉพาะ Page 1 Cover")
    else:
        st.caption(
            "ใช้ปุ่ม ↑ / ↓ จัดลำดับส่วนที่เลือกจากบนลงล่าง — "
            "ลำดับนี้จะถูกใช้ในไฟล์ PDF ตามที่แสดง"
        )
        for position, key in enumerate(selected_sections, start=1):
            move_cols = st.columns([9, 1, 1], vertical_alignment="center")
            move_cols[0].markdown(
                f"**{position}. {PDF_SECTION_LABELS.get(key, key)}**"
            )
            if move_cols[1].button(
                "↑", key=f"pdf_move_up_{ticker}_{key}",
                disabled=(position == 1), help="เลื่อนขึ้น",
            ):
                st.session_state[order_state_key] = move_pdf_section_order(
                    order_state, key, -1, selected=selected_sections
                )
                st.rerun()
            if move_cols[2].button(
                "↓", key=f"pdf_move_down_{ticker}_{key}",
                disabled=(position == len(selected_sections)), help="เลื่อนลง",
            ):
                st.session_state[order_state_key] = move_pdf_section_order(
                    order_state, key, 1, selected=selected_sections
                )
                st.rerun()

    workspace = st.session_state.get(f"ai_workspace_{ticker}")
    if not isinstance(workspace, dict):
        workspace = {}
    local_output = workspace.get("local_ai")
    deepseek_output = workspace.get("deepseek_api")
    ai_outputs = {
        "local_ai": local_output,
        "deepseek_api": deepseek_output,
    }
    cached_news = _session_cached_news(ticker)
    st.markdown("#### Section & Output Readiness")
    st.markdown(
        "**Sections in SQLite:** ✅ Overview · ✅ งบการเงิน · "
        "✅ เจาะลึกรายได้และมาร์จิ้น · ✅ Valuation Engine"
    )
    status_cols = st.columns(3, gap="small")
    status_cols[0].markdown(
        "**ข่าว (News):** "
        + ("✅ พร้อมใช้งาน (cached news)" if cached_news
           else "⚪ ใช้ SEC 8-K จาก SQLite fallback")
    )
    status_cols[1].markdown(
        "**Local AI Output:** "
        + ("✅ พร้อมใช้งาน" if local_output else "⬜ ยังไม่มีผลวิเคราะห์")
    )
    status_cols[2].markdown(
        "**DeepSeek API Output:** "
        + ("✅ พร้อมใช้งาน" if deepseek_output else "⬜ ยังไม่มีผลวิเคราะห์")
    )

    generate_clicked = st.button(
        "สร้างไฟล์ PDF",
        key=f"generate_pdf_{ticker}",
        type="primary",
        width="stretch",
    )
    if generate_clicked:
        try:
            html_content = build_stock_report_html(
                ticker, selected_sections, ai_outputs, cached_news,
                orientation=pdf_orientation,
            )
            pdf_bytes = render_pdf_bytes(html_content)
            filename = (
                f"{ticker.upper()}_Analysis_"
                f"{date.today().strftime('%Y%m%d')}.pdf"
            )
            st.session_state[f"pdf_bytes_{ticker}"] = pdf_bytes
            st.session_state[f"pdf_filename_{ticker}"] = filename
            st.success(f"สร้างไฟล์ PDF สำเร็จ: {filename}")
        except Exception as exc:
            st.error(f"สร้าง PDF ไม่สำเร็จ: {type(exc).__name__}: {exc}")

    pdf_bytes = st.session_state.get(f"pdf_bytes_{ticker}")
    if pdf_bytes:
        filename = st.session_state.get(f"pdf_filename_{ticker}") or (
            f"{ticker.upper()}_Analysis_{date.today().strftime('%Y%m%d')}.pdf"
        )
        st.caption(f"PDF พร้อมแล้ว: {filename} ({len(pdf_bytes):,} bytes)")
        st.download_button(
            "ดาวน์โหลด PDF",
            data=pdf_bytes,
            file_name=filename,
            mime="application/pdf",
            key=f"download_pdf_{ticker}",
        )


FINANCIAL_CHART_TYPE_KEYS = (
    "chart_type_fin_IS", "chart_type_fin_BS",
    "chart_type_fin_CF", "chart_type_fin_DIV",
)


def _sync_financial_chart_type(source_key: str) -> None:
    value = st.session_state.get(source_key, "กราฟแท่ง")
    st.session_state["chart_type_global"] = value
    for key in FINANCIAL_CHART_TYPE_KEYS:
        if key != source_key:
            st.session_state[key] = value


def _sync_fin_range(source_key: str) -> None:
    """R5.5: ซิงก์ตัวเลือกช่วงเวลาข้าม 3 งบ — เฉพาะแท็บที่อยู่ใน view เดียวกัน
    (กันค่าของ view annual ไปปน selectbox ของแท็บที่เปิด quarterly อยู่)."""
    value = st.session_state.get(source_key)
    if value is None:
        return
    source_view = str(st.session_state.get(
        f"fin_view_{source_key.rsplit('_', 1)[1]}", "") or "")
    for key in ("fin_range_IS", "fin_range_BS", "fin_range_CF"):
        if key == source_key:
            continue
        target_view = str(st.session_state.get(
            f"fin_view_{key.rsplit('_', 1)[1]}", "") or "")
        if target_view == source_view:
            st.session_state[key] = value


def render_stock_analysis() -> None:
    st.title("Stock Analysis")

    companies = load_companies()
    options = [item["ticker"] for item in companies]

    # ?ticker=<SYMBOL> navigation from clickable Stock Ranking links.
    consume_ticker_query_param(options)

    # Pending handoff ก่อน instantiate selectbox/tabs: หลีกเลี่ยง
    # StreamlitWidgetAlreadyInstantiatedError หลังเพิ่ม ticker ใหม่.
    pending_select = st.session_state.pop("_pending_ticker_select", None)
    legacy_pending = st.session_state.pop("pending_ticker", None)
    pending_ticker = str(pending_select or legacy_pending or "").strip().upper()
    if pending_ticker and pending_ticker in options:
        st.session_state["ticker_select"] = pending_ticker
        st.session_state["ui_ticker"] = pending_ticker
    pending_stock_tab = st.session_state.pop("_pending_stock_tab", None)
    if pending_stock_tab:
        st.session_state[STOCK_ACTIVE_TAB_KEY] = str(pending_stock_tab)

    select_options = ["เลือกหุ้น"] + options
    if "ui_ticker" in st.session_state and st.session_state["ui_ticker"] in options:
        default_index = select_options.index(st.session_state["ui_ticker"])
    else:
        default_index = 0

    top_columns = st.columns([2.2, 2.5, 1.0], vertical_alignment="bottom")
    selected_raw = top_columns[0].selectbox(
        "Ticker ใน DB", select_options, index=default_index, key="ticker_select"
    )
    selected = None if selected_raw == "เลือกหุ้น" else selected_raw
    if selected:
        st.session_state["ui_ticker"] = selected
    else:
        st.session_state.pop("ui_ticker", None)

    if is_read_only():
        new_ticker = ""
        add_clicked = False
    else:
        new_ticker = top_columns[1].text_input("หรือพิมพ์ Ticker ใหม่ (เช่น AAPL)", value="").strip().upper()
        add_clicked = top_columns[2].button("เพิ่ม / โหลด", type="primary", use_container_width=True)

    if st.session_state.get("ui_message"):
        st.success(st.session_state.pop("ui_message"))
    if st.session_state.get("ui_notice"):
        st.info(st.session_state.pop("ui_notice"))

    if add_clicked and not is_read_only():
        target = new_ticker or selected
        if not target:
            st.error("กรุณาเลือกหรือพิมพ์ ticker")
        else:
            with st.status(
                "กำลังดึงงบการเงินย้อนหลัง 10 ปีและข้อมูลตลาด...", expanded=True
            ) as status:
                st.write(f"Ticker: {target} · force_refresh=False")
                stats, market, yahoo_snapshot = perform_add_or_load_ticker(target)
                status.update(
                    label=f"ดึงข้อมูล {target} เสร็จแล้ว",
                    state="complete",
                    expanded=False,
                )
            if stats.get("errors"):
                st.warning(f"{target}: {stats['errors'][:2]}")
            st.session_state["ui_message"] = (
                f"{target}: {stats.get('gate')} · filings={stats.get('filings')} · "
                f"canonical={stats.get('canonical_rows')} · metrics={stats.get('metrics')} · "
                f"market rows={market.get('rows')} · "
                f"dividend rows={market.get('dividend_rows', 0)}"
                + (f" · yahoo display={'OK' if yahoo_snapshot else 'fallback'}")
            )
            st.rerun()

    if not selected:
        st.info(
            "โหมด Read-Only: เลือกหุ้นจากรายการด้านบนเพื่อดูข้อมูล "
            "(ปิดการเพิ่ม/โหลดและเขียน DB)"
            if is_read_only()
            else "กรุณาเลือกหุ้นจากรายการด้านบน หรือพิมพ์ Ticker ใหม่แล้วกด "
            "เพิ่ม / โหลด เพื่อเริ่มการวิเคราะห์"
        )
        if not is_read_only():
            render_refresh_sec_button()
        return

    ticker = selected
    auto_sync_adr_for_display(ticker, st.session_state)
    badges = load_ticker_badges(ticker)
    if badges is None:
        st.error("ไม่พบข้อมูลบริษัทใน DB")
        return

    single_refresh_clicked = False
    if not is_read_only():
        single_refresh_clicked = st.button(
            "อัปเดตข้อมูลหุ้นนี้ (Refresh SEC)",
            key=f"single_refresh_sec_{ticker}",
            help="บังคับดึงและ parse ข้อมูล SEC ใหม่เฉพาะหุ้นที่กำลังดูอยู่",
            use_container_width=False,
        )
    if single_refresh_clicked and not is_read_only():
        with st.status(
            f"กำลัง Refresh SEC เฉพาะ {ticker}...", expanded=True
        ) as status:
            stats, market = ingest_ticker(ticker, force_refresh=True)
            status.update(
                label=f"Refresh SEC {ticker} เสร็จแล้ว",
                state="complete",
                expanded=False,
            )
        if stats.get("errors"):
            st.warning(f"{ticker}: {stats['errors'][:2]}")
        st.session_state["ui_message"] = (
            f"Single refresh {ticker}: {stats.get('gate')} · "
            f"filings={stats.get('filings')} · canonical={stats.get('canonical_rows')} · "
            f"metrics={stats.get('metrics')} · market rows={market.get('rows')} · "
            f"dividend rows={market.get('dividend_rows', 0)}"
        )
        st.session_state["ui_ticker"] = ticker
        st.session_state["pending_ticker"] = ticker
        st.rerun()

    _ro_tabs = is_read_only()
    _tab_labels = (
        STOCK_ANALYSIS_TAB_LABELS[:-1] if _ro_tabs
        else STOCK_ANALYSIS_TAB_LABELS
    )
    _tabs = st.tabs(
        _tab_labels,
        default="Overview",
        key=STOCK_ACTIVE_TAB_KEY,
        on_change="rerun",
    )
    if _ro_tabs:
        (tab_overview, tab_financials, tab_revenue, tab_valuation,
         tab_news, tab_ai) = _tabs
        tab_export_pdf = None
    else:
        (tab_overview, tab_financials, tab_revenue, tab_valuation,
         tab_news, tab_ai, tab_export_pdf) = _tabs

    with tab_overview:
        st.markdown(
            """
            <style>
            .st-key-overview_compact [data-testid="stVerticalBlock"] { gap: 0.35rem; }
            .st-key-overview_compact [data-testid="stHorizontalBlock"] { gap: 0.65rem; }
            .st-key-overview_compact [data-testid="stMarkdownContainer"] p {
                margin-bottom: 0.2rem;
            }
            .st-key-overview_compact [data-testid="stMarkdownContainer"] h3 {
                font-size: 1.12rem;
                line-height: 1.25;
                margin: 0.15rem 0 0.1rem 0;
                padding: 0;
                letter-spacing: -0.01em;
            }
            .st-key-overview_compact [data-testid="stCaptionContainer"] {
                margin-top: 0.05rem;
                margin-bottom: 0.05rem;
            }
            .st-key-overview_compact [data-testid="stMetric"] {
                padding: 0.3rem 0.45rem;
            }
            .st-key-overview_compact [data-testid="stMetricLabel"] {
                margin-bottom: 0.05rem;
            }
            .st-key-overview_compact .stPlotlyChart {
                margin-top: 0.05rem;
                margin-bottom: 0.05rem;
            }
            .st-key-overview_multiples_compact [data-testid="stVerticalBlock"] {
                gap: 0.42rem;
            }
            .st-key-overview_multiples_compact [data-testid="stHorizontalBlock"] {
                gap: 0.65rem;
                align-items: stretch;
                padding: 0.12rem 0 0.18rem 0;
                overflow: visible;
            }
            .st-key-overview_multiples_compact [data-testid="stMarkdownContainer"] {
                padding-left: 4px;
                overflow: visible;
            }
            .st-key-overview_multiples_compact [data-testid="stMarkdownContainer"] h3 {
                font-size: 1.15rem;
                line-height: 1.4;
                margin: 0.4rem 0 0.35rem 0;
                padding: 0.05rem 0 0.1rem 4px;
                letter-spacing: -0.01em;
                overflow: visible;
            }
            .st-key-overview_multiples_compact [data-testid="stAlert"] {
                margin-top: 0.05rem;
                margin-bottom: 0.05rem;
                padding: 0.4rem 0.6rem;
                min-height: 0;
            }
            .st-key-overview_multiples_compact [data-testid="stAlert"] p {
                margin: 0;
                font-size: 0.88rem;
                line-height: 1.35;
            }
            .st-key-overview_multiples_compact [data-testid="stMetric"] {
                padding: 0.35rem 0.45rem;
                min-height: 4.2rem;
                box-sizing: border-box;
                border: 1px solid var(--fin-border);
                border-radius: 8px;
                background: var(--fin-panel);
                overflow: visible;
            }
            .st-key-overview_multiples_compact [data-testid="stMarkdownContainer"] p {
                margin: 0.2rem 0 0.24rem 0;
                padding-left: 2px;
                line-height: 1.35;
                overflow: visible;
            }
            .st-key-overview_multiples_compact [data-testid="stMarkdownContainer"] p strong {
                padding-left: 0;
            }
            .st-key-overview_yahoo_section {
                margin-top: 0.85rem;
                padding-top: 0.6rem;
                padding-left: 2px;
                border-top: 1px solid var(--fin-border);
                overflow: visible;
            }
            .st-key-overview_multiples_compact [data-testid="stExpander"] {
                margin-top: 0.15rem;
            }
            /* Scoped Stock Analysis → Overview: breathing room for the 3 health groups only */
            .st-key-overview_multiples_compact .fin-overview-groups {
                display: flex;
                flex-direction: column;
                gap: 18px;
                margin: 14px 0 12px 0;
            }
            .st-key-overview_multiples_compact .fin-overview-group {
                margin: 0;
                padding: 0;
            }
            .st-key-overview_multiples_compact .fin-overview-group-head {
                margin: 0 0 10px 4px;
                padding: 0 0 0 8px;
                line-height: 1.4;
            }
            .st-key-overview_multiples_compact .fin-overview-group-grid {
                margin-top: 0;
                margin-bottom: 0;
                gap: 10px;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        with st.container(key="overview_compact"):
            render_company_identity(ticker, badges["company_name"])
            _overview_core = badges.get("core_ttm_status") or classify_core_ttm_status(
                load_metric_status_map(ticker)
            )
            _core_detail = " · ".join(
                f"{FALLBACK_METRIC_LABELS.get(_name, _name)}: {_info.get('status')}"
                for _name, _info in (_overview_core.get("core_metrics") or {}).items()
            )
            st.markdown(
                f"**สถานะหลัก (Core TTM): {_overview_core.get('status') or 'NA'}**"
                + (f" — {_core_detail}" if _core_detail else "")
            )

            other_flags = [
                flag for flag in badges["quality_flags"]
                if flag not in ("6K_HTML_UNAUDITED", "FY_PROXY_TTM")
            ]
            if other_flags:
                st.warning("Quality flags: " + " · ".join(other_flags))
            st.caption(format_sec_sync_caption(badges))
            if "FY_PROXY_TTM" in badges["quality_flags"]:
                period, _form = _audited_label(ticker)
                st.caption(
                    f"สถานะข้อมูล: ใช้ฐานงบปีล่าสุด ({period}) คำนวณ TTM/FCF ชั่วคราว "
                    "เนื่องจาก 6-K รายไตรมาสไม่มีข้อมูล EPS/กระแสเงินสด"
                )

            snapshot = get_market_snapshot_for_display(ticker)
            render_market_snapshot(snapshot)
            render_price_chart(ticker)
            st.caption("Powered by Yahoofinance")
            with st.container(key="overview_multiples_compact"):
                render_multiples_overview(ticker)

    with tab_financials:
        # Sub-menu bar sits first: directly beneath the main top navigation
        # and ABOVE the stock logo / company header.
        fin_is_tab, fin_bs_tab, fin_cf_tab, fin_div_tab = st.tabs([
            "งบกำไรขาดทุน",
            "งบดุล",
            "งบกระแสเงินสด",
            "Dividends + Buybacks vs FCF",
        ])

        def _render_financial_subtab_header(tab_key: str,
                                            with_chart: bool = True) -> str | None:
            # Shared header rendered INSIDE the active sub-menu panel, below the
            # sub-menu bar and above its content. R5.5: IS/BS/CF ย้ายตัวเลือก
            # ประเภทกราฟไปอยู่ใน control bar ของ render_statement_pair แล้ว.
            render_compact_company_identity(
                ticker, badges["company_name"], badges["capital_model"]
            )
            if not with_chart:
                return None
            st.session_state.setdefault("chart_type_global", "กราฟแท่ง")
            widget_key = f"chart_type_fin_{tab_key}"
            st.session_state.setdefault(
                widget_key, st.session_state["chart_type_global"]
            )
            return st.selectbox(
                "ประเภทกราฟ",
                options=["กราฟเส้น", "กราฟแท่ง"],
                index=1,
                key=widget_key,
                on_change=_sync_financial_chart_type,
                args=(widget_key,),
            )

        with fin_is_tab:
            _render_financial_subtab_header("IS", with_chart=False)
            render_statement_pair(ticker, "IS", "งบกำไรขาดทุน", "กราฟแท่ง")
        with fin_bs_tab:
            _render_financial_subtab_header("BS", with_chart=False)
            render_statement_pair(ticker, "BS", "งบดุล", "กราฟแท่ง")
        with fin_cf_tab:
            _render_financial_subtab_header("CF", with_chart=False)
            render_statement_pair(ticker, "CF", "งบกระแสเงินสด", "กราฟแท่ง")
        with fin_div_tab:
            chart_type = _render_financial_subtab_header("DIV") or "กราฟแท่ง"
            render_dividends_buybacks_vs_fcf(ticker, chart_type)

    with tab_revenue:
        render_compact_company_identity(ticker, badges["company_name"], badges["capital_model"])
        render_revenue_margin(ticker)

    with tab_valuation:
        render_compact_company_identity(ticker, badges["company_name"], badges["capital_model"])
        render_valuation(ticker)

    with tab_news:
        render_compact_company_identity(ticker, badges["company_name"], badges["capital_model"])
        render_news_tab(ticker)

    with tab_ai:
        render_compact_company_identity(ticker, badges["company_name"], badges["capital_model"])
        render_ai_analysis_tab(ticker)

    if tab_export_pdf is not None:
        with tab_export_pdf:
            render_compact_company_identity(ticker, badges["company_name"], badges["capital_model"])
            render_export_pdf_tab(ticker)


# ---------------------------------------------------------------------------
# Push Online (desktop-only) — data allowlist = data/stock_analysis.db + data/logos/*.png
# ---------------------------------------------------------------------------

PUSH_ONLINE_DB_RELPATH = "data/stock_analysis.db"
PUSH_ONLINE_LOGOS_RELDIR = "data/logos"
PUSH_ONLINE_ALLOWLIST_PATTERNS = ("data/stock_analysis.db", "data/logos/*.png")
PUSH_ONLINE_GIT_TIMEOUT_SECONDS = 120
_PUSH_ONLINE_RESULT_KEY = "push_online_result"
_PUSH_ONLINE_RUNNING_KEY = "push_online_running"


def _push_online_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _push_online_git(args: list[str], repo_root: Path,
                     timeout: int = PUSH_ONLINE_GIT_TIMEOUT_SECONDS):
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def push_online_last_update_text(repo_root=None) -> str:
    """'Update DD/MM/YY (HH:MM)' (Asia/Bangkok) from data git commit; '--' on any error."""
    prefix = "Update "
    root = Path(repo_root) if repo_root is not None else _push_online_repo_root()
    try:
        result = _push_online_git(
            ["log", "-1", "--format=%ct", "--", "data/stock_analysis.db", "data/logos"],
            root,
        )
        if result.returncode != 0:
            return prefix + "--"
        raw = (result.stdout or "").strip()
        if not raw:
            return prefix + "--"
        timestamp = int(raw.splitlines()[0].strip())
        stamp = datetime.fromtimestamp(timestamp, tz=timezone.utc).astimezone(_BANGKOK_TZ)
        return prefix + stamp.strftime("%d/%m/%y (%H:%M)")
    except Exception:
        return prefix + "--"


def push_online_allowlist_files(repo_root=None) -> list[str]:
    """Existing files strictly inside the data allowlist (db + logos/*.png)."""
    root = Path(repo_root) if repo_root is not None else _push_online_repo_root()
    files: list[str] = []
    if (root / PUSH_ONLINE_DB_RELPATH).is_file():
        files.append(PUSH_ONLINE_DB_RELPATH)
    logos_dir = root / PUSH_ONLINE_LOGOS_RELDIR
    if logos_dir.is_dir():
        for path in sorted(logos_dir.glob("*.png")):
            if path.is_file():
                files.append(f"{PUSH_ONLINE_LOGOS_RELDIR}/{path.name}")
    return files


def _push_online_is_allowlisted(path: str) -> bool:
    p = str(path or "").strip().replace("\\", "/")
    if p.startswith("./"):
        p = p[2:]
    return p == PUSH_ONLINE_DB_RELPATH or (
        p.startswith(PUSH_ONLINE_LOGOS_RELDIR + "/") and p.lower().endswith(".png")
    )


def _push_online_parse_porcelain(output: str) -> list[str]:
    changed: list[str] = []
    for entry in str(output or "").split("\0"):
        if len(entry) < 4 or entry[2] != " ":
            continue
        path = entry[3:].strip().replace("\\", "/")
        if not _push_online_is_allowlisted(path):
            continue
        if path not in changed:
            changed.append(path)
    return sorted(changed)


def push_online_changed_files(repo_root=None, timeout=None) -> tuple[list[str] | None, str | None]:
    """Read-only git status limited to allowlist pathspecs -> changed db/logos/*.png."""
    root = Path(repo_root) if repo_root is not None else _push_online_repo_root()
    timeout = int(timeout or PUSH_ONLINE_GIT_TIMEOUT_SECONDS)
    try:
        result = _push_online_git(
            ["status", "--porcelain", "-z", "--",
             PUSH_ONLINE_DB_RELPATH, "data/logos/*.png"],
            root, timeout=timeout,
        )
    except Exception as exc:
        return None, (f"ตรวจสอบรายการไฟล์ข้อมูลไม่สำเร็จ: {type(exc).__name__}: {exc}"
                      " — ยังไม่มีการ stage/commit/push")
    if result.returncode != 0:
        detail = (result.stderr or "").strip().replace("\n", " ")[:200]
        return None, ("ตรวจสอบรายการไฟล์ข้อมูลไม่สำเร็จ (git status ล้มเหลว)"
                      + (f": {detail}" if detail else "")
                      + " — ยังไม่มีการ stage/commit/push")
    return _push_online_parse_porcelain(result.stdout), None


def push_online_check_db(db_path) -> tuple[bool, str]:
    """Run PRAGMA wal_checkpoint(TRUNCATE) + integrity_check; ok only if both pass."""
    path = Path(db_path)
    if not path.is_file():
        return False, f"ตรวจสอบฐานข้อมูลไม่ผ่าน: ไม่พบไฟล์ {path} — หยุด Push Online"
    conn = None
    try:
        conn = sqlite3.connect(str(path), timeout=30)
        conn.execute("PRAGMA busy_timeout = 5000")
        checkpoint_row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        # SQLite: (busy, log, checkpointed); busy != 0 => checkpoint did not finish
        if not checkpoint_row:
            return False, (
                "wal_checkpoint(TRUNCATE) ไม่ผ่าน (ไม่มีผลลัพธ์) — หยุด Push Online ทันที "
                "ยังไม่มีการ stage/commit/push"
            )
        busy = int(checkpoint_row[0] or 0)
        if busy != 0:
            return False, (
                f"wal_checkpoint(TRUNCATE) ไม่ผ่าน (busy={busy}) — มีการอ่าน/เขียน DB ค้างอยู่ "
                "หยุด Push Online ทันที ยังไม่มีการ stage/commit/push"
            )
        row = conn.execute("PRAGMA integrity_check").fetchone()
        value = str(row[0]).strip() if row else ""
        if value.lower() != "ok":
            return False, (
                f"ตรวจสอบความสมบูรณ์ของฐานข้อมูลไม่ผ่าน (integrity_check = {value or 'N/A'})"
                " — หยุด Push Online ทันที ยังไม่มีการ stage/commit/push"
            )
        return True, "wal_checkpoint(TRUNCATE) = ok · integrity_check = ok"
    except Exception as exc:
        return False, (
            f"ตรวจสอบฐานข้อมูลไม่ผ่าน: {type(exc).__name__}: {exc}"
            " — หยุด Push Online ทันที ยังไม่มีการ stage/commit/push"
        )
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _push_online_unstage(repo_root: Path, files: list[str], timeout: int) -> None:
    if not files:
        return
    try:
        _push_online_git(["reset", "-q", "HEAD", "--", *files], repo_root, timeout=timeout)
    except Exception:
        pass


def _push_online_new_steps() -> list[dict]:
    return [
        {"key": "db_check", "label": "wal_checkpoint + ตรวจ DB integrity",
         "status": "–", "detail": ""},
        {"key": "stage", "label": "ตรวจและ stage data/stock_analysis.db และ data/logos/*.png",
         "status": "–", "detail": ""},
        {"key": "commit", "label": "git commit", "status": "–", "detail": ""},
        {"key": "push", "label": "git push", "status": "–", "detail": ""},
    ]


def _push_online_result(ok: bool, status: str, message: str, files: list[str],
                        steps: list[dict]) -> dict:
    return {"ok": bool(ok), "status": status, "message": message,
            "files": list(files), "steps": steps}


def push_online_perform(repo_root=None, db_path=None, timeout=None) -> dict:
    """Validate DB, then commit + push ONLY allowlisted data files (never src/tests).

    Single-call flow with 4-step checklist (✓ / ✗ / –). Never uses `git add -A`
    or `--force`; every git command has a timeout. If `git add`/`git commit`
    fails -> unstage only the files added by this run. If `git push` fails the
    local commit is KEPT (never rolled back); the checklist shows the fix command.
    """
    root = Path(repo_root) if repo_root is not None else _push_online_repo_root()
    db_file = Path(db_path) if db_path is not None else (root / PUSH_ONLINE_DB_RELPATH)
    timeout = int(timeout or PUSH_ONLINE_GIT_TIMEOUT_SECONDS)
    steps = _push_online_new_steps()

    ok, db_msg = push_online_check_db(db_file)
    steps[0]["status"] = "✓" if ok else "✗"
    steps[0]["detail"] = db_msg
    if not ok:
        return _push_online_result(
            False, "db_check_failed", db_msg, [], steps
        )

    changed, status_err = push_online_changed_files(root, timeout=timeout)
    if status_err is not None:
        steps[1]["status"] = "✗"
        steps[1]["detail"] = status_err
        return _push_online_result(False, "git_status_failed", status_err, [], steps)
    changed = [path for path in (changed or []) if _push_online_is_allowlisted(path)]
    if not changed:
        steps[1]["status"] = "–"
        steps[1]["detail"] = "ไม่มีไฟล์ข้อมูลใน allowlist ที่เปลี่ยนแปลง (ข้อมูลเป็นปัจจุบันแล้ว)"
        return _push_online_result(
            True, "up_to_date",
            ("ข้อมูลเป็นปัจจุบันแล้ว — ไม่มีไฟล์ข้อมูลใน allowlist "
             "ที่ต้อง Push Online (ไม่สร้าง empty commit)"),
            [], steps,
        )
    stamp = datetime.now(tz=_BANGKOK_TZ).strftime("%d %m %y %H:%M")
    commit_message = f"data: Push Online {stamp} — stock_analysis.db + logos"
    added: list[str] = []

    def _detail_from_result(prefix: str, result=None, timed_out: bool = False) -> str:
        if timed_out:
            return f"{prefix} ใช้เวลานานเกินกำหนด ({timeout} วินาที)"
        raw = ""
        if result is not None:
            raw = (result.stderr or result.stdout or "").strip().replace("\n", " ")[:200]
        return prefix + (f" ({raw})" if raw else "")

    # 1) git add -- <explicit allowlisted files> (never -A)
    try:
        add_res = _push_online_git(["add", "--", *changed], root, timeout=timeout)
        added = list(changed)
    except subprocess.TimeoutExpired:
        added = list(changed)
        detail = _detail_from_result("git add", timed_out=True)
        steps[1]["status"] = "✗"
        steps[1]["detail"] = detail
        _push_online_unstage(root, added, timeout)
        return _push_online_result(
            False, "git_add_timeout",
            (f"Push Online ไม่สำเร็จ: {detail} — ยกเลิกการ stage เฉพาะไฟล์ข้อมูล "
             "ที่เพิ่มไว้แล้ว (ไฟล์โค้ด/ไฟล์อื่นที่แก้ค้างไม่ถูกแตะ)"),
            added, steps,
        )
    except Exception as exc:
        added = list(changed)
        detail = f"git add ({type(exc).__name__}: {exc})"
        steps[1]["status"] = "✗"
        steps[1]["detail"] = detail
        _push_online_unstage(root, added, timeout)
        return _push_online_result(
            False, "git_add_failed",
            (f"Push Online ไม่สำเร็จ: {detail} — ยกเลิกการ stage เฉพาะไฟล์ข้อมูล "
             "ที่เพิ่มไว้แล้ว (ไฟล์โค้ด/ไฟล์อื่นที่แก้ค้างไม่ถูกแตะ)"),
            added, steps,
        )
    if add_res.returncode != 0:
        detail = _detail_from_result("git add", result=add_res)
        steps[1]["status"] = "✗"
        steps[1]["detail"] = detail
        _push_online_unstage(root, added, timeout)
        return _push_online_result(
            False, "git_add_failed",
            (f"Push Online ไม่สำเร็จ: {detail} — ยกเลิกการ stage เฉพาะไฟล์ข้อมูล "
             "ที่เพิ่มไว้แล้ว (ไฟล์โค้ด/ไฟล์อื่นที่แก้ค้างไม่ถูกแตะ)"),
            added, steps,
        )
    steps[1]["status"] = "✓"
    steps[1]["detail"] = "stage แล้ว " + ", ".join(changed)

    # 2) git commit only the allowlisted paths (pathspec prevents including staged code)
    try:
        commit_res = _push_online_git(
            ["commit", "-m", commit_message, "--", *changed], root, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        detail = _detail_from_result("git commit", timed_out=True)
        steps[2]["status"] = "✗"
        steps[2]["detail"] = detail
        _push_online_unstage(root, added, timeout)
        return _push_online_result(
            False, "git_commit_timeout",
            (f"Push Online ไม่สำเร็จ: {detail} — ยกเลิกการ stage เฉพาะไฟล์ข้อมูล "
             "ที่เพิ่มไว้แล้ว (ไฟล์โค้ด/ไฟล์อื่นที่แก้ค้างไม่ถูกแตะ)"),
            added, steps,
        )
    except Exception as exc:
        detail = f"git commit ({type(exc).__name__}: {exc})"
        steps[2]["status"] = "✗"
        steps[2]["detail"] = detail
        _push_online_unstage(root, added, timeout)
        return _push_online_result(
            False, "git_commit_failed",
            (f"Push Online ไม่สำเร็จ: {detail} — ยกเลิกการ stage เฉพาะไฟล์ข้อมูล "
             "ที่เพิ่มไว้แล้ว (ไฟล์โค้ด/ไฟล์อื่นที่แก้ค้างไม่ถูกแตะ)"),
            added, steps,
        )
    if commit_res.returncode != 0:
        detail = _detail_from_result("git commit", result=commit_res)
        steps[2]["status"] = "✗"
        steps[2]["detail"] = detail
        _push_online_unstage(root, added, timeout)
        return _push_online_result(
            False, "git_commit_failed",
            (f"Push Online ไม่สำเร็จ: {detail} — ยกเลิกการ stage เฉพาะไฟล์ข้อมูล "
             "ที่เพิ่มไว้แล้ว (ไฟล์โค้ด/ไฟล์อื่นที่แก้ค้างไม่ถูกแตะ)"),
            added, steps,
        )
    steps[2]["status"] = "✓"
    steps[2]["detail"] = commit_message

    # 3) git push (plain push, never --force). If push fails, KEEP the local commit.
    try:
        push_res = _push_online_git(["push"], root, timeout=timeout)
    except subprocess.TimeoutExpired:
        detail = _detail_from_result("git push", timed_out=True)
        steps[3]["status"] = "✗"
        steps[3]["detail"] = (detail + " — commit อยู่ในเครื่องแล้ว (ไม่ย้อน commit) "
                              "· รันเอง: git push origin master")
        return _push_online_result(
            False, "git_push_timeout",
            (f"Push Online ไม่สำเร็จ: {detail} — commit ถูกสร้างในเครื่องแล้ว "
             "(ไม่ย้อน commit ทิ้ง); กรุณารัน `git push origin master` ใน terminal "
             "หรือตรวจ credential แล้วลองใหม่"),
            added, steps,
        )
    except Exception as exc:
        detail = f"git push ({type(exc).__name__}: {exc})"
        steps[3]["status"] = "✗"
        steps[3]["detail"] = (detail + " — commit อยู่ในเครื่องแล้ว (ไม่ย้อน commit) "
                              "· รันเอง: git push origin master")
        return _push_online_result(
            False, "git_push_failed",
            (f"Push Online ไม่สำเร็จ: {detail} — commit ถูกสร้างในเครื่องแล้ว "
             "(ไม่ย้อน commit ทิ้ง); กรุณารัน `git push origin master` ใน terminal "
             "หรือตรวจ credential แล้วลองใหม่"),
            added, steps,
        )
    if push_res.returncode != 0:
        detail = _detail_from_result("git push", result=push_res)
        steps[3]["status"] = "✗"
        steps[3]["detail"] = (detail + " — commit อยู่ในเครื่องแล้ว (ไม่ย้อน commit) "
                              "· รันเอง: git push origin master")
        return _push_online_result(
            False, "git_push_failed",
            (f"Push Online ไม่สำเร็จ: {detail} — commit ถูกสร้างในเครื่องแล้ว "
             "(ไม่ย้อน commit ทิ้ง); กรุณารัน `git push origin master` ใน terminal "
             "หรือตรวจ credential แล้วลองใหม่"),
            added, steps,
        )
    steps[3]["status"] = "✓"
    steps[3]["detail"] = "git push สำเร็จ"

    return _push_online_result(
        True, "pushed",
        f"Push Online สำเร็จ — อัปโหลด {len(changed)} ไฟล์ข้อมูลขึ้น GitHub แล้ว",
        added, steps,
    )


def render_push_online_sidebar() -> None:
    """Sidebar Push Online — single-click (desktop only) with ✓/✗/– checklist."""
    if is_read_only():
        return
    sidebar = st.sidebar
    root = _push_online_repo_root()
    running = bool(st.session_state.get(_PUSH_ONLINE_RUNNING_KEY))
    sidebar.caption("Allowlist (เท่านั้น): data/stock_analysis.db และ data/logos/*.png")
    if not running:
        changed, err = push_online_changed_files(root)
        if err:
            sidebar.caption(err)
        elif changed:
            sidebar.caption("ไฟล์ข้อมูลใน allowlist ที่จะอัปโหลด:")
            for path in changed:
                sidebar.caption(f"• {path}")
        else:
            sidebar.caption("ไม่มีไฟล์เปลี่ยนแปลงใน allowlist (ข้อมูลเป็นปัจจุบันแล้ว)")
    if sidebar.button("Push Online", key="push_online_button", disabled=running):
        if not running:
            st.session_state[_PUSH_ONLINE_RUNNING_KEY] = True
            try:
                result = push_online_perform(root)
                st.session_state[_PUSH_ONLINE_RESULT_KEY] = result
            finally:
                st.session_state[_PUSH_ONLINE_RUNNING_KEY] = False
    if running:
        sidebar.caption("กำลังส่งข้อมูล... ปุ่ม Push Online ถูกล็อกชั่วคราว")
    result = st.session_state.get(_PUSH_ONLINE_RESULT_KEY)
    if isinstance(result, dict) and result.get("message"):
        steps = result.get("steps") or []
        if steps:
            sidebar.markdown("**Push Online — Checklist ผลลัพธ์**")
            for step in steps:
                detail = str(step.get("detail") or "").strip()
                line = f"{step.get('status', '–')} {step.get('label', '')}"
                if detail:
                    line += f": {detail}"
                sidebar.markdown(line)
        if result.get("ok"):
            sidebar.success(result["message"])
        else:
            sidebar.warning(result["message"])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _read_only_db_ready() -> bool:
    """True when the DB file exists and PRAGMA user_version == SCHEMA_VERSION."""
    try:
        db_path = Path(DEFAULT_DB_PATH)
        if not db_path.is_file():
            return False
        conn = sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            row = conn.execute("PRAGMA user_version").fetchone()
            return bool(row and int(row[0]) == SCHEMA_VERSION)
        finally:
            conn.close()
    except Exception:
        return False


def main() -> None:
    st.set_page_config(page_title="Stock Analysis Platform", layout="wide")
    # R5.8: inject per-theme CSS variables first, then the global var-driven CSS
    st.markdown(css_vars(_theme_name()) + _GLOBAL_DARK_CSS, unsafe_allow_html=True)
    if not (is_read_only() and _read_only_db_ready()):
        init_db()
    query_ticker = consume_ticker_query_param()
    auto_refresh_macro_indicators_once()
    auto_refresh_yahoo_portfolio_once()
    st.sidebar.title("Stock Analysis")
    st.sidebar.selectbox(
        "Theme", list(THEMES.keys()),
        index=list(THEMES.keys()).index(DEFAULT_THEME),
        key="theme",
    )
    nav_options = ["Market Overview", "Stock Analysis", "Stock Ranking",
                   "สถานะข้อมูล"]
    if query_ticker and query_ticker in {
        str(item.get("ticker") or "").upper() for item in load_companies()
    }:
        st.session_state["navigation_page"] = "Stock Analysis"
    page = st.sidebar.radio(
        "Navigation", nav_options, key="navigation_page"
    )
    st.sidebar.caption("ข้อมูลจาก SEC EDGAR + yfinance + FRED · local SQLite")
    st.sidebar.caption(push_online_last_update_text())
    if is_read_only():
        st.sidebar.caption("🔒 Read-Only mode — ปิดการเขียน DB/ไฟล์ และ auto refresh")
    else:
        render_push_online_sidebar()
    if page == "Market Overview":
        render_market_overview()
    elif page == "Stock Analysis":
        render_stock_analysis()
    elif page == "สถานะข้อมูล":
        render_data_health_page()
    else:
        render_stock_ranking()


if __name__ == "__main__":
    main()
