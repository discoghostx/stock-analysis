"""Experimental Non-GAAP / derived subtotal prototype.

IMPORTANT: Isolated prototype only — NOT wired into core valuation math,
SEC calculations, or the main production UI. It exists so candidate formulas
can be reviewed against AVGO benchmark figures before any future integration.

Formulas are deliberately small, pure and transparent; missing required
inputs return ``None`` rather than fabricating zero.
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Iterable

__all__ = [
    "operating_expenses_subtotal",
    "non_operating_total",
    "unusual_items",
    "normalized_ebitda",
    "normalized_net_income",
    "normalized_diluted_eps",
    "compute_avgo_benchmark",
]


def _num(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def operating_expenses_subtotal(
    rnd=None,
    sga=None,
    other_operating_expenses=None,
) -> float | None:
    """Derived operating expenses subtotal = R&D + SG&A + other opex.

    Only disclosed/provided components are summed. Returns None when every
    component is missing (never fabricates 0 for an empty disclosure).
    """
    parts = [_num(rnd), _num(sga), _num(other_operating_expenses)]
    known = [part for part in parts if part is not None]
    if not known:
        return None
    return float(sum(known))


def non_operating_total(
    net_investment_other_non_op=None,
    interest_expense=None,
    interest_income=None,
    other_nonoperating=None,
) -> float | None:
    """Non-operating total = net investment/other non-op + interest income
    - interest expense + other non-operating items."""
    net_other = _num(net_investment_other_non_op)
    expense = _num(interest_expense)
    income = _num(interest_income)
    other = _num(other_nonoperating)
    if all(value is None for value in (net_other, expense, income, other)):
        return None
    total = 0.0
    if net_other is not None:
        total += net_other
    if income is not None:
        total += income
    if expense is not None:
        total -= expense
    if other is not None:
        total += other
    return float(total)


def unusual_items(items: Iterable[float] | float | None = None, *more,
                  **components) -> float | None:
    """Sum disclosed unusual/non-recurring items (e.g. restructuring,
    acquisition-related costs, impairment). Returns None if no item values."""
    candidates: list = []
    if items is not None:
        if isinstance(items, (int, float)):
            candidates.append(items)
        else:
            try:
                candidates.extend(list(items))
            except TypeError:
                candidates.append(items)
    candidates.extend(more)
    candidates.extend(components.values())
    values = [_num(item) for item in candidates if _num(item) is not None]
    if not values:
        return None
    return float(sum(values))


def normalized_ebitda(
    operating_income=None,
    depreciation_amortization=None,
    unusual_items=None,
    stock_based_comp=None,
    add_back_sbc: bool = False,
) -> float | None:
    """Normalized EBITDA = Operating Income + D&A + unusual item add-backs.

    SBC is added back only when ``add_back_sbc=True`` and disclosed. Missing
    operating income or D&A returns None.
    """
    op_income = _num(operating_income)
    da = _num(depreciation_amortization)
    if op_income is None or da is None:
        return None
    total = op_income + da
    unusual = _num(unusual_items)
    if unusual is not None:
        total += unusual
    if add_back_sbc:
        sbc = _num(stock_based_comp)
        if sbc is not None:
            total += sbc
    return float(total)


def normalized_net_income(
    net_income=None,
    unusual_items=None,
    tax_rate: float = 0.21,
) -> float | None:
    """Normalized net income = Net Income + unusual adjustments * (1 - tax rate).

    ``unusual_items`` are pre-tax add-backs (positive increases net income).
    ``tax_rate`` must be a valid fraction in [0, 1]; returns None otherwise.
    """
    income = _num(net_income)
    if income is None:
        return None
    rate = _num(tax_rate)
    if rate is None or rate < 0 or rate > 1:
        return None
    adjustment = _num(unusual_items)
    if adjustment is None:
        adjustment = 0.0
    return float(income + adjustment * (1.0 - rate))


def normalized_diluted_eps(
    normalized_net_income=None,
    diluted_shares=None,
    **kwargs,
) -> float | None:
    """Normalized diluted EPS = normalized net income / diluted weighted shares."""
    if normalized_net_income is None:
        normalized_net_income = kwargs.get("net_income")
    if diluted_shares is None:
        diluted_shares = kwargs.get("shares") or kwargs.get("shares_diluted")
    income = _num(normalized_net_income)
    shares = _num(diluted_shares)
    if income is None or shares is None or shares <= 0:
        return None
    return float(income / shares)


def compute_avgo_benchmark(conn=None) -> dict:
    """Load latest AVGO FY canonical inputs and candidate prototype outputs.

    The database connection/path is read-only; this helper is used only by the
    isolated prototype test/review.
    """
    own_conn = conn is None
    if conn is None:
        db_path = Path(__file__).resolve().parents[1] / "data" / "stock_analysis.db"
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    try:
        ticker = "AVGO"
        year_row = conn.execute(
            "SELECT MAX(fiscal_year) AS fy FROM canonical_financials"
            " WHERE ticker=? AND statement_type='IS' AND line_item='revenue'"
            " AND period_type='Y' AND value_usd IS NOT NULL",
            (ticker,),
        ).fetchone()
        fiscal_year = int(year_row["fy"]) if year_row and year_row["fy"] is not None else None
        if fiscal_year is None:
            return {"ticker": ticker, "fiscal_year": None}
        rows = conn.execute(
            "SELECT line_item, value_usd, fiscal_year FROM canonical_financials"
            " WHERE ticker=? AND period_type='Y' AND fiscal_year=?"
            " AND value_usd IS NOT NULL AND statement_type IN ('IS','CF')",
            (ticker, fiscal_year),
        ).fetchall()
    finally:
        if own_conn:
            conn.close()
    values: dict[str, float] = {}
    for row in rows:
        values[str(row["line_item"])] = float(row["value_usd"])
    rnd = values.get("rnd")
    sga = values.get("sga")
    opex_total = values.get("operating_expenses")
    other_opex = None
    if opex_total is not None and rnd is not None and sga is not None:
        other_opex = opex_total - rnd - sga
    operating_income = values.get("operating_income")
    pretax_income = values.get("pretax_income")
    interest_expense = values.get("interest_expense")
    net_investment_other_non_op = None
    if pretax_income is not None and operating_income is not None:
        nonop_benchmark = pretax_income - operating_income
        if interest_expense is not None:
            net_investment_other_non_op = nonop_benchmark + interest_expense
    else:
        nonop_benchmark = None
    unusual = other_opex if other_opex is not None else None
    net_income = values.get("net_income")
    da = values.get("depreciation_amortization")
    diluted_shares = values.get("shares_diluted_wa")
    norm_ni = normalized_net_income(net_income=net_income, unusual_items=unusual)
    return {
        "ticker": ticker,
        "fiscal_year": fiscal_year,
        "inputs": values,
        "operating_expenses_subtotal": operating_expenses_subtotal(
            rnd=rnd, sga=sga, other_operating_expenses=other_opex
        ),
        "non_operating_total": non_operating_total(
            net_investment_other_non_op=net_investment_other_non_op,
            interest_expense=interest_expense,
        ),
        "unusual_items": unusual_items([unusual]) if unusual is not None else None,
        "normalized_ebitda": normalized_ebitda(
            operating_income=operating_income,
            depreciation_amortization=da,
            unusual_items=unusual,
        ),
        "normalized_ebitda_before_unusual": normalized_ebitda(
            operating_income=operating_income,
            depreciation_amortization=da,
        ),
        "normalized_net_income": norm_ni,
        "normalized_diluted_eps": normalized_diluted_eps(
            normalized_net_income=norm_ni, diluted_shares=diluted_shares
        ),
        "benchmarks": {
            "operating_expenses_reported": opex_total,
            "pretax_minus_operating_income": nonop_benchmark,
            "other_operating_expenses_implied": other_opex,
            "net_income_reported": net_income,
            "diluted_shares": diluted_shares,
            "depreciation_amortization": da,
        },
    }
