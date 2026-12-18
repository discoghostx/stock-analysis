"""Stock Ranking scorecard (new, independent scoring layer).

This module does NOT modify any formula in ``src/calc_engine.py``. It only
consumes the valuation dict produced by ``value_stock`` / Stock Analysis and
real DB facts from ``canonical_financials`` to build four 0-100 category
scores, a coverage figure and a 75/25 Composite Score.

Categories & weights (of the fundamental block):
  profitability   30%  — ROIC, ROE, FCF Margin, Operating Margin
  business        25%  — Revenue CAGR 3Y, EPS CAGR 3Y, CCC, SBC % Revenue, FCF continuity
  balance_sheet   25%  — D/E (exempt for banks), Net Debt / EBITDA, Interest Coverage
  latest_quarter  20%  — Net Income / EPS / Revenue YoY & QoQ from latest 10-Q/6-K
Composite = 75% fundamentals + 25% Valuation/MOS.

Missing fields renormalize weights inside each category and across categories;
stocks with overall coverage < 50% are pushed to the bottom of every sort.
"""
from __future__ import annotations

from datetime import date
from typing import Any

# ---- weights / thresholds (single source of truth) -------------------------
CATEGORY_WEIGHTS = {
    "profitability": 0.30,
    "business": 0.25,
    "balance_sheet": 0.25,
    "latest_quarter": 0.20,
}
COMPOSITE_FUNDAMENTAL_WEIGHT = 0.75
COMPOSITE_VALUATION_WEIGHT = 0.25
COVERAGE_COMPLETE_MIN = 0.50

SCORE_GREEN_MIN = 70.0
SCORE_AMBER_MIN = 45.0
SCORE_LABELS = {"green": "ดี", "amber": "ปานกลาง", "red": "อ่อน", "gray": "N/A"}

# Reuse the same MoS thresholds as Valuation Engine status badges.
MOS_GREEN_MIN = 15.0
MOS_AMBER_MIN = -10.0

# (key, label, category, weight, direction, good, bad, format)
#   higher: good > bad; lower: good < bad. Score = clamp(linear 0..100).
SCORED_METRICS = [
    ("roic", "ROIC (%)", "profitability", 0.35, "higher", 20.0, 0.0, "pct1"),
    ("roe", "ROE (%)", "profitability", 0.25, "higher", 20.0, 0.0, "pct1"),
    ("fcf_margin", "FCF Margin (%)", "profitability", 0.20, "higher", 20.0, 0.0, "pct1"),
    ("operating_margin", "Operating Margin (%)", "profitability", 0.20, "higher", 25.0, 0.0, "pct1"),
    ("revenue_cagr_3y", "Revenue CAGR 3Y (%)", "business", 0.30, "higher", 15.0, 0.0, "pct1"),
    ("eps_cagr_3y", "EPS CAGR 3Y (%)", "business", 0.25, "higher", 15.0, 0.0, "pct1"),
    ("ccc_days", "CCC (days)", "business", 0.15, "lower", 30.0, 120.0, "num1"),
    ("sbc_pct_revenue", "SBC % Revenue", "business", 0.15, "lower", 2.0, 10.0, "pct2"),
    ("fcf_continuity", "FCF Positive Years", "business", 0.15, "special", None, None, "text"),
    ("de_ratio", "D/E Ratio", "balance_sheet", 0.40, "lower", 0.5, 2.0, "ratio2"),
    ("net_debt_ebitda", "Net Debt / EBITDA", "balance_sheet", 0.35, "lower", 1.0, 4.0, "ratio2"),
    ("interest_coverage", "Interest Coverage", "balance_sheet", 0.25, "higher", 10.0, 1.5, "ratio1"),
    ("ni_yoy", "NI YoY (%)", "latest_quarter", 0.20, "higher", 20.0, -20.0, "pct1"),
    ("ni_qoq", "NI QoQ (%)", "latest_quarter", 0.15, "higher", 20.0, -20.0, "pct1"),
    ("eps_yoy", "EPS YoY (%)", "latest_quarter", 0.20, "higher", 20.0, -20.0, "pct1"),
    ("eps_qoq", "EPS QoQ (%)", "latest_quarter", 0.15, "higher", 20.0, -20.0, "pct1"),
    ("revenue_yoy", "Revenue YoY (%)", "latest_quarter", 0.15, "higher", 20.0, -20.0, "pct1"),
    ("revenue_qoq", "Revenue QoQ (%)", "latest_quarter", 0.15, "higher", 20.0, -20.0, "pct1"),
]

# Display-only decision metrics (not double-counted in category weights).
DISPLAY_METRICS = [
    ("margin_of_safety", "Margin of Safety (%)", "higher", 15.0, -30.0, "pct1"),
    ("dcf_mos", "DCF MoS (%)", "higher", 15.0, -30.0, "pct1"),
    ("forward_pe", "Forward P/E", "lower", 15.0, 40.0, "ratio1"),
    ("trailing_pe", "Trailing P/E", "lower", 15.0, 40.0, "ratio1"),
    ("peg_forward", "PEG (Forward)", "lower", 1.0, 3.0, "ratio2"),
    ("peg_trailing", "PEG (Trailing)", "lower", 1.0, 3.0, "ratio2"),
    ("ev_ebitda", "EV/EBITDA", "lower", 10.0, 25.0, "ratio1"),
    ("fcf_yield", "FCF Yield (%)", "higher", 6.0, 0.0, "pct1"),
    ("dividend_yield", "Div Yield (%)", "higher", 4.0, 0.0, "pct1"),
    ("quality_score", "Quality (%)", "higher", SCORE_GREEN_MIN, SCORE_AMBER_MIN, "pct0"),
    ("valuation_score", "Valuation (%)", "higher", SCORE_GREEN_MIN, SCORE_AMBER_MIN, "pct0"),
]

SORT_OPTIONS = {
    "composite": "Composite Score (ค่าเริ่มต้น)",
    "profitability": "ความสามารถในการทำกำไร (Profitability 30%)",
    "business": "พื้นฐานธุรกิจโดยรวม (Business 25%)",
    "balance_sheet": "งบการเงิน (Balance Sheet 25%)",
    "latest_quarter": "กำไรล่าสุดรายไตรมาส (Latest Quarter 20%)",
    "valuation": "ความคุ้มค่า (Valuation / MOS 25%)",
}


def _num(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def clamp_score(value: float | None) -> float | None:
    if value is None:
        return None
    return max(0.0, min(100.0, float(value)))


def linear_score(value: float | None, good: float, bad: float,
                 higher_better: bool = True) -> float | None:
    """Linear 0-100 score: at/above good => 100, at/below bad => 0."""
    v = _num(value)
    if v is None or good == bad:
        return None
    if higher_better:
        return clamp_score((v - bad) / (good - bad) * 100.0)
    return clamp_score((bad - v) / (bad - good) * 100.0)


def score_color(score: float | None) -> str:
    if score is None:
        return "gray"
    if score >= SCORE_GREEN_MIN:
        return "green"
    if score >= SCORE_AMBER_MIN:
        return "amber"
    return "red"


def score_status(score: float | None) -> str:
    return SCORE_LABELS[score_color(score)]


def format_value(value: float | None, fmt: str) -> str:
    v = _num(value)
    if fmt == "text" or v is None:
        return "N/A"
    if fmt == "pct1":
        return f"{v:,.1f}%"
    if fmt == "pct2":
        return f"{v:,.2f}%"
    if fmt == "pct0":
        return f"{v:,.0f}%"
    if fmt == "num1":
        return f"{v:,.1f}"
    if fmt == "ratio1":
        return f"{v:,.1f}x"
    if fmt == "ratio2":
        return f"{v:,.2f}x"
    return f"{v:,.2f}"


def mos_color(mos: float | None) -> str:
    if mos is None:
        return "gray"
    if mos >= MOS_GREEN_MIN:
        return "green"
    if mos >= MOS_AMBER_MIN:
        return "amber"
    return "red"


def _cell(raw: float | None, display: str, score: float | None,
          *, included: bool = True, color: str | None = None,
          status: str | None = None) -> dict:
    cell_color = color or score_color(score)
    return {
        "raw": raw,
        "display": display,
        "score": score,
        "color": cell_color,
        "status": status if status is not None else score_status(score),
        "included": bool(included),
    }


# ---- DB fact loaders (read-only SELECTs) -----------------------------------
def _dedupe_period_rows(rows) -> dict[str, dict[str, float]]:
    """Return {line_item: {period_end: value_local}} keeping ACTIVE rows."""
    out: dict[str, dict[str, float]] = {}
    for row in rows:
        item = str(row["line_item"] or "")
        period = str(row["period_end_date"] or "").strip()
        value = _num(row["value_local"])
        if item not in ("revenue", "net_income", "eps_diluted") or not period or value is None:
            continue
        out.setdefault(item, {})[period] = value
    return out


def load_quarterly_growth(conn, ticker: str) -> dict:
    """Compute latest-quarter YoY/QoQ growth from canonical 10-Q/6-K IS rows.

    Only ACTIVE rows are used. Growth against a zero/negative base is treated as
    unavailable (None) rather than fabricating a percentage.
    """
    rows = conn.execute(
        "SELECT line_item, period_end_date, value_local, status"
        " FROM canonical_financials"
        " WHERE ticker=? AND statement_type='IS' AND period_type='Q'"
        " AND line_item IN ('revenue','net_income','eps_diluted')"
        " AND (status IS NULL OR status='ACTIVE')"
        " ORDER BY period_end_date, COALESCE(filed_date,''), COALESCE(ingested_at,'')",
        (str(ticker).upper(),),
    ).fetchall()
    series = _dedupe_period_rows(rows)
    all_periods: set[str] = set()
    for item in series.values():
        all_periods.update(item.keys())
    if not all_periods:
        return {"latest_period": None, "metrics": {}}

    def _d(text: str) -> date | None:
        try:
            return date.fromisoformat(text[:10])
        except Exception:
            return None

    dated_periods = sorted(
        [(p, _d(p)) for p in all_periods if _d(p) is not None],
        key=lambda x: x[1], reverse=True,
    )
    if not dated_periods:
        return {"latest_period": None, "metrics": {}}
    latest_period, latest_date = dated_periods[0]
    if latest_date is None:
        return {"latest_period": None, "metrics": {}}

    def _growth(item: str, kind: str) -> float | None:
        values = series.get(item) or {}
        latest_val = _num(values.get(latest_period))
        if latest_val is None:
            # Use the latest available period for this item only if it equals
            # the ticker's latest quarter; otherwise leave missing.
            return None
        target_days = 365 if kind == "yoy" else 90
        candidates = []
        for period, val in values.items():
            if period == latest_period:
                continue
            pd = _d(period)
            val_num = _num(val)
            if pd is None or val_num is None or val_num <= 0:
                continue
            days = (latest_date - pd).days
            low, high = (320, 410) if kind == "yoy" else (50, 135)
            if low <= days <= high:
                candidates.append((abs(days - target_days), pd, val_num))
        if not candidates or latest_val <= 0:
            return None
        _, _, base = min(candidates, key=lambda x: (x[0], -x[1].toordinal()))
        return (latest_val - base) / base * 100.0

    metrics = {}
    for item, prefix in (("net_income", "ni"), ("eps_diluted", "eps"), ("revenue", "revenue")):
        metrics[f"{prefix}_yoy"] = _growth(item, "yoy")
        metrics[f"{prefix}_qoq"] = _growth(item, "qoq")
    return {"latest_period": latest_period, "metrics": metrics}


def load_fcf_continuity(conn, ticker: str) -> dict:
    """FCF continuity: positive annual FCF count over the latest (up to) 3 FYs."""
    rows = conn.execute(
        "SELECT period_end_date, value_local FROM canonical_financials"
        " WHERE ticker=? AND statement_type='CF' AND period_type='Y'"
        " AND line_item='fcf' AND (status IS NULL OR status='ACTIVE')"
        " ORDER BY period_end_date, COALESCE(filed_date,''), COALESCE(ingested_at,'')",
        (str(ticker).upper(),),
    ).fetchall()
    by_period: dict[str, float] = {}
    for row in rows:
        period = str(row["period_end_date"] or "").strip()
        val = _num(row["value_local"])
        if period and val is not None:
            by_period[period] = val
    periods = sorted(by_period)[-3:]
    if not periods:
        return {"years": 0, "positive": 0, "score": None, "display": "N/A"}
    positives = sum(1 for p in periods if by_period[p] > 0)
    return {
        "years": len(periods),
        "positive": positives,
        "score": positives / len(periods) * 100.0,
        "display": f"{positives}/{len(periods)} ปี",
    }


# ---- scoring ---------------------------------------------------------------
def _metric_defs() -> dict[str, dict]:
    out = {}
    for key, label, category, weight, direction, good, bad, fmt in SCORED_METRICS:
        out[key] = {
            "label": label, "category": category, "weight": weight,
            "direction": direction, "good": good, "bad": bad, "format": fmt,
        }
    return out


def _valuation_inputs(valuation: dict) -> dict[str, float | None]:
    cagr_3y = valuation.get("cagr_3y") or {}
    if not isinstance(cagr_3y, dict):
        cagr_3y = {}
    revenue_growth = _num(cagr_3y.get("revenue"))
    eps_growth = _num(valuation.get("eps_cagr_3y"))
    if eps_growth is None:
        eps_growth = _num(cagr_3y.get("eps_diluted"))
    return {
        "roic": _num(valuation.get("roic_pct")),
        "roe": _num(valuation.get("roe_pct")),
        "fcf_margin": _num(valuation.get("fcf_margin_pct")),
        "operating_margin": _num(valuation.get("operating_margin_pct")),
        "revenue_cagr_3y": revenue_growth * 100.0 if revenue_growth is not None else None,
        "eps_cagr_3y": eps_growth * 100.0 if eps_growth is not None else None,
        "ccc_days": _num(valuation.get("ccc_days")),
        "sbc_pct_revenue": _num(valuation.get("sbc_pct_revenue")),
        "de_ratio": _num(valuation.get("de_ratio")),
        "net_debt_ebitda": _num(valuation.get("net_debt_to_ebitda")),
        "interest_coverage": _num(valuation.get("interest_coverage")),
    }


def _display_metric_cells(valuation: dict) -> dict[str, dict]:
    cells: dict[str, dict] = {}
    raw_map = {
        "margin_of_safety": _num(valuation.get("margin_of_safety")),
        "dcf_mos": _num(valuation.get("dcf_margin_of_safety_pct")),
        "forward_pe": _num(valuation.get("forward_pe")),
        "trailing_pe": _num(valuation.get("trailing_pe")),
        "peg_forward": _num(valuation.get("forward_peg")),
        "peg_trailing": _num(valuation.get("trailing_peg")),
        "ev_ebitda": _num(valuation.get("ev_to_ebitda")),
        "fcf_yield": _num(valuation.get("fcf_yield_pct")),
        "dividend_yield": _num(valuation.get("dividend_yield_pct")),
        "quality_score": _num(valuation.get("quality_score_pct")),
        "valuation_score": _num(valuation.get("valuation_score_pct")),
    }
    for key, label, direction, good, bad, fmt in DISPLAY_METRICS:
        raw = raw_map.get(key)
        if raw is None:
            cells[key] = _cell(None, "N/A", None, included=False, color="gray", status="N/A")
            continue
        if key in ("margin_of_safety", "dcf_mos"):
            color = mos_color(raw)
            status = {"green": "ดี", "amber": "ปานกลาง", "red": "อ่อน", "gray": "N/A"}[color]
        elif key in ("quality_score", "valuation_score"):
            color = score_color(raw)
            status = score_status(raw)
        else:
            score = linear_score(raw, good, bad, higher_better=(direction == "higher"))
            color = score_color(score)
            status = score_status(score)
        cells[key] = _cell(raw, format_value(raw, fmt), None, included=False,
                           color=color, status=status)
    return cells


def build_scorecard_row(ticker: str, company: dict, valuation: dict,
                        quarterly: dict, fcf_continuity: dict,
                        business_type: str) -> dict:
    """Build one scorecard row from already-loaded valuation/DB inputs."""
    valuation = valuation or {}
    company = company or {}
    model = str(company.get("capital_model") or valuation.get("capital_model") or "").strip().lower()
    is_bank = model == "bank"

    values = _valuation_inputs(valuation)
    qmetrics = (quarterly or {}).get("metrics") or {}
    values.update({k: _num(v) for k, v in qmetrics.items()})

    metric_cells: dict[str, dict] = {}
    metric_defs = _metric_defs()
    for key, label, category, weight, direction, good, bad, fmt in SCORED_METRICS:
        if key == "fcf_continuity":
            fcf = fcf_continuity or {}
            score = clamp_score(fcf.get("score"))
            metric_cells[key] = _cell(
                _num(fcf.get("positive")), str(fcf.get("display") or "N/A"), score
            )
            continue
        if key == "de_ratio" and is_bank:
            metric_cells[key] = _cell(None, "ยกเว้น (ธนาคาร)", None,
                                      included=False, color="gray", status="ยกเว้น")
            continue
        raw = values.get(key)
        if raw is None:
            metric_cells[key] = _cell(None, "N/A", None)
            continue
        if good is None or bad is None:
            metric_cells[key] = _cell(raw, "N/A", None)
            continue
        score = linear_score(raw, float(good), float(bad), higher_better=(direction == "higher"))
        metric_cells[key] = _cell(raw, format_value(raw, fmt), score)

    # Category scores + coverage (weights renormalized per category).
    category_scores: dict[str, float | None] = {}
    category_coverage: dict[str, float] = {}
    for category in CATEGORY_WEIGHTS:
        included = [c for k, c in metric_cells.items()
                    if metric_defs.get(k, {}).get("category") == category and c["included"]]
        all_weight = sum(metric_defs[k]["weight"] for k, c in metric_cells.items()
                         if metric_defs.get(k, {}).get("category") == category
                         and c["included"])
        present = [c for c in included if c["score"] is not None]
        present_weight = sum(metric_defs[k]["weight"] for k, c in metric_cells.items()
                             if metric_defs.get(k, {}).get("category") == category
                             and c["included"] and c["score"] is not None)
        category_coverage[category] = (
            present_weight / all_weight if all_weight > 0 else 0.0
        )
        if present and present_weight > 0:
            category_scores[category] = clamp_score(sum(
                float(c["score"]) * metric_defs[k]["weight"]
                for k, c in metric_cells.items()
                if metric_defs.get(k, {}).get("category") == category
                and c["included"] and c["score"] is not None
            ) / present_weight)
        else:
            category_scores[category] = None

    fund_present: list[tuple[float, float]] = []
    for cat in CATEGORY_WEIGHTS:
        cat_score = category_scores[cat]
        if cat_score is not None:
            fund_present.append((float(cat_score), CATEGORY_WEIGHTS[cat]))
    fund_weight = sum(w for _, w in fund_present)
    fundamentals_score = (
        clamp_score(sum(s * w for s, w in fund_present) / fund_weight)
        if fund_weight > 0 else None
    )
    fund_coverage = sum(
        CATEGORY_WEIGHTS[cat] * category_coverage.get(cat, 0.0)
        for cat in CATEGORY_WEIGHTS
    )

    # Valuation/MOS factor: valuation_score_pct when present, else MOS-based fallback.
    valuation_score = _num(valuation.get("valuation_score_pct"))
    valuation_factor_score: float | None
    valuation_source = "valuation_score_pct"
    if valuation_score is not None:
        valuation_factor_score = clamp_score(valuation_score)
    else:
        mos = _num(valuation.get("margin_of_safety"))
        if mos is None:
            mos = _num(valuation.get("dcf_margin_of_safety_pct"))
        if mos is not None:
            valuation_factor_score = clamp_score((mos + 30.0) / 60.0 * 100.0)
            valuation_source = "margin_of_safety"
        else:
            valuation_factor_score = None
            valuation_source = "none"

    valuation_present = valuation_factor_score is not None
    overall_coverage = (
        COMPOSITE_FUNDAMENTAL_WEIGHT * fund_coverage
        + COMPOSITE_VALUATION_WEIGHT * (1.0 if valuation_present else 0.0)
    )
    if fundamentals_score is None and valuation_factor_score is None:
        composite = None
    elif fundamentals_score is None:
        composite = valuation_factor_score
    elif valuation_factor_score is None:
        composite = fundamentals_score
    else:
        composite = (COMPOSITE_FUNDAMENTAL_WEIGHT * fundamentals_score
                     + COMPOSITE_VALUATION_WEIGHT * valuation_factor_score)
        composite = clamp_score(composite)

    display_cells = _display_metric_cells(valuation)

    return {
        "ticker": str(ticker or valuation.get("ticker") or "").upper(),
        "company_name": str(company.get("company_name") or valuation.get("company_name") or ""),
        "capital_model": model,
        "business_type": business_type,
        "composite_score": composite,
        "fundamentals_score": fundamentals_score,
        "category_scores": category_scores,
        "category_coverage": category_coverage,
        "valuation_factor_score": valuation_factor_score,
        "valuation_factor_source": valuation_source,
        "coverage": overall_coverage,
        "coverage_pct": overall_coverage * 100.0,
        "coverage_complete": overall_coverage >= COVERAGE_COMPLETE_MIN,
        "latest_quarter_period": (quarterly or {}).get("latest_period"),
        "metrics": {**metric_cells, **display_cells},
        "price": _num(valuation.get("price")),
        "na_reason": valuation.get("notes", {}).get("margin_of_safety") if isinstance(valuation.get("notes"), dict) else None,
    }


def _sort_value(row: dict, criterion: str) -> float | None:
    if criterion == "composite":
        return row.get("composite_score")
    if criterion == "valuation":
        return row.get("valuation_factor_score")
    scores = row.get("category_scores") or {}
    if criterion in scores:
        return scores.get(criterion)
    return row.get("composite_score")


def sort_ranking_rows(rows: list[dict], criterion: str = "composite") -> list[dict]:
    """Sort descending by criterion; coverage < 50% and missing values last.

    Returns new row dicts with 'rank' 1..N renumbered (original dicts untouched).
    """
    criterion = criterion if criterion in SORT_OPTIONS else "composite"
    normal: list[dict] = []
    bottom: list[dict] = []
    for row in rows:
        val = _sort_value(row, criterion)
        if not row.get("coverage_complete") or val is None:
            bottom.append(row)
        else:
            normal.append(row)
    normal.sort(key=lambda r: (_sort_value(r, criterion) or 0.0, r.get("coverage") or 0.0),
                reverse=True)
    bottom.sort(key=lambda r: (
        1 if r.get("coverage_complete") else 0,
        _sort_value(r, criterion) if _sort_value(r, criterion) is not None else -1e9,
        r.get("coverage") or 0.0,
    ), reverse=True)
    ordered = []
    for index, row in enumerate(normal + bottom, start=1):
        item = dict(row)
        item["rank"] = index
        ordered.append(item)
    return ordered
