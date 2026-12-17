"""Experimental Non-GAAP / derived subtotal prototype.

IMPORTANT: Isolated prototype used for Supplemental & Non-GAAP display only.
It is NOT used by DCF, P/E, Graham, or any core SEC valuation model.

Refined definitions
-------------------
- ``operating_expenses_subtotal`` excludes restructuring / irregular operating
  items (e.g. AVGO FY25: 17.810B reported opex - 0.590B irregular = 17.220B).
- ``non_operating_total`` includes those reclassified irregular operating
  items as a non-operating expense (AVGO FY25: 0.455B - 3.210B - 0.590B =
  -3.345B).
- ``supplemental_ebit`` is consistent with that reclassification:
  operating income + irregular operating add-backs (fallback: gross profit -
  adjusted operating expenses subtotal).
- Conservative ``normalized_ebitda``, ``normalized_net_income`` and
  ``normalized_diluted_eps`` do NOT add back routine M&A intangible
  amortization. Only disclosed unusual/irregular items are adjusted.
- Null safety: absent unusual/restructuring items are treated as 0 when core
  GAAP base lines exist; missing required base lines return ``None`` (N/A).
"""
from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Iterable

__all__ = [
    "operating_expenses_subtotal",
    "non_operating_total",
    "unusual_items",
    "supplemental_ebit",
    "normalized_ebitda",
    "normalized_net_income",
    "normalized_diluted_eps",
    "compute_avgo_benchmark",
]

# AVGO FY2025 restructuring / irregular operating items used in the
# prototype benchmark (SEC XBRL ~0.590B).
AVGO_FY2025_IRREGULAR_ITEMS = 590_000_000.0


def _num(value) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _irregular(value) -> float:
    """Absent unusual/restructuring items count as 0 (null-safe)."""
    number = _num(value)
    return 0.0 if number is None else float(number)


def _pick_irregular(unusual_items=None, restructuring_and_irregular=None,
                    **kwargs) -> float:
    for key in ("restructuring", "irregular_operating_items",
                "restructuring_operating_items", "restructuring_charges",
                "irregular_items", "restructuring_items",
                "unusual_operating_items", "non_recurring_items"):
        if key in kwargs and kwargs[key] is not None:
            return _irregular(kwargs[key])
    if unusual_items is not None:
        return _irregular(unusual_items)
    if restructuring_and_irregular is not None:
        return _irregular(restructuring_and_irregular)
    return 0.0


def operating_expenses_subtotal(
    rnd=None,
    sga=None,
    other_operating_expenses=None,
    unusual_items=None,
    restructuring_and_irregular=None,
    operating_expenses_reported=None,
    **kwargs,
) -> float | None:
    """Adjusted operating expenses subtotal = R&D + SG&A + routine other opex.

    Restructuring / irregular operating items are excluded. Callers may pass
    either (a) ``rnd`` + ``sga`` + total ``other_operating_expenses`` plus the
    irregular amount to remove, or (b) ``rnd`` + ``sga`` + already-routine
    ``other_operating_expenses`` (irregular omitted -> 0), or (c) reported
    operating expenses + irregular amount. Missing required base lines return
    ``None``; absent irregular items default to 0.
    """
    irregular = _pick_irregular(
        unusual_items, restructuring_and_irregular, **kwargs
    )
    rnd_v = _num(rnd)
    sga_v = _num(sga)
    other_v = _num(other_operating_expenses)
    reported_v = _num(operating_expenses_reported)
    if other_v is not None:
        if rnd_v is None or sga_v is None:
            return None
        return float(rnd_v + sga_v + other_v - irregular)
    if reported_v is not None:
        return float(reported_v - irregular)
    return None


def non_operating_total(
    net_investment_other_non_op=None,
    interest_expense=None,
    interest_income=None,
    other_nonoperating=None,
    unusual_items=None,
    restructuring_and_irregular=None,
    **kwargs,
) -> float | None:
    """Non-operating total including reclassified irregular operating items.

    Formula: net investment / other non-operating + interest income
    - interest expense + other non-operating - irregular operating items.
    Returns None when no core non-operating/interest base line exists; absent
    unusual/restructuring items default to 0.
    """
    irregular = _pick_irregular(
        unusual_items, restructuring_and_irregular, **kwargs
    )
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
    total -= irregular
    return float(total)


def unusual_items(items: Iterable[float] | float | None = None, *more,
                  **components) -> float:
    """Sum disclosed unusual/restructuring items; absent items are 0."""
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
        return 0.0
    return float(sum(values))


def supplemental_ebit(
    operating_income=None,
    unusual_items=None,
    restructuring_and_irregular=None,
    gross_profit=None,
    operating_expenses_subtotal=None,
    **kwargs,
) -> float | None:
    """Supplemental EBIT consistent with irregular-item reclassification.

    Primary: operating income + irregular operating items (add-back).
    Fallback: gross profit - adjusted operating expenses subtotal.
    Missing required base lines return None; absent irregular items -> 0.
    """
    irregular = _pick_irregular(
        unusual_items, restructuring_and_irregular, **kwargs
    )
    op_income = _num(operating_income)
    if op_income is not None:
        return float(op_income + irregular)
    gross = _num(gross_profit)
    opex = _num(operating_expenses_subtotal)
    if gross is None or opex is None:
        return None
    return float(gross - opex)


def normalized_ebitda(
    operating_income=None,
    depreciation_amortization=None,
    unusual_items=None,
    stock_based_comp=None,
    add_back_sbc: bool = False,
) -> float | None:
    """Conservative normalized EBITDA = operating income + D&A + unusual only.

    Routine M&A intangible amortization is NOT added back separately. Missing
    operating income or D&A returns None; absent unusual items count as 0.
    """
    op_income = _num(operating_income)
    da = _num(depreciation_amortization)
    if op_income is None or da is None:
        return None
    total = op_income + da + _irregular(unusual_items)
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
    """Normalized net income = Net Income + unusual items * (1 - tax rate).

    ``unusual_items`` are pre-tax add-backs; absent -> 0. Missing net income
    or invalid tax rate returns None.
    """
    income = _num(net_income)
    if income is None:
        return None
    rate = _num(tax_rate)
    if rate is None or rate < 0 or rate > 1:
        return None
    adjustment = _irregular(unusual_items)
    return float(income + adjustment * (1.0 - rate))


def normalized_diluted_eps(
    normalized_net_income=None,
    diluted_shares=None,
    **kwargs,
) -> float | None:
    """Normalized diluted EPS = normalized net income / diluted shares."""
    if normalized_net_income is None:
        normalized_net_income = kwargs.get("net_income")
    if diluted_shares is None:
        diluted_shares = kwargs.get("shares") or kwargs.get("shares_diluted")
    income = _num(normalized_net_income)
    shares = _num(diluted_shares)
    if income is None or shares is None or shares <= 0:
        return None
    return float(income / shares)


def compute_avgo_benchmark(conn=None, fiscal_year: int | None = None) -> dict:
    """Load latest AVGO FY canonical inputs and refined prototype outputs.

    ``fiscal_year`` เป็น optional สำหรับ pin งวดตรวจเฉพาะ (prototype test)
    — ค่า default (None) = ปีล่าสุดใน canonical (พฤติกรรมเดิมของ UI)
    """
    own_conn = conn is None
    if conn is None:
        db_path = Path(__file__).resolve().parents[1] / "data" / "stock_analysis.db"
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
    try:
        ticker = "AVGO"
        if fiscal_year is None:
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
    gross_profit = values.get("gross_profit")
    operating_income = values.get("operating_income")
    pretax_income = values.get("pretax_income")
    interest_expense = values.get("interest_expense")
    interest_income = values.get("interest_income") or 0.0
    other_opex_total = None
    if opex_total is not None and rnd is not None and sga is not None:
        other_opex_total = opex_total - rnd - sga
    irregular = AVGO_FY2025_IRREGULAR_ITEMS if fiscal_year == 2025 else 0.0
    net_investment_other_non_op = None
    nonop_benchmark = None
    if pretax_income is not None and operating_income is not None:
        nonop_benchmark = pretax_income - operating_income
        if interest_expense is not None:
            net_investment_other_non_op = (
                nonop_benchmark + interest_expense - interest_income
            )
    opex_subtotal = operating_expenses_subtotal(
        rnd=rnd, sga=sga, other_operating_expenses=other_opex_total,
        unusual_items=irregular,
    )
    nonop_total = non_operating_total(
        net_investment_other_non_op=net_investment_other_non_op,
        interest_expense=interest_expense,
        interest_income=interest_income,
        unusual_items=irregular,
    )
    total_unusual = unusual_items([irregular])
    supp_ebit = supplemental_ebit(
        operating_income=operating_income,
        unusual_items=irregular,
        gross_profit=gross_profit,
        operating_expenses_subtotal=opex_subtotal,
    )
    net_income = values.get("net_income")
    da = values.get("depreciation_amortization")
    diluted_shares = values.get("shares_diluted_wa")
    norm_ni = normalized_net_income(net_income=net_income, unusual_items=irregular)
    return {
        "ticker": ticker,
        "fiscal_year": fiscal_year,
        "inputs": values,
        "operating_expenses_subtotal": opex_subtotal,
        "non_operating_total": nonop_total,
        "unusual_items": total_unusual,
        "supplemental_ebit": supp_ebit,
        "normalized_ebitda": normalized_ebitda(
            operating_income=operating_income,
            depreciation_amortization=da,
            unusual_items=irregular,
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
            "other_operating_expenses_total": other_opex_total,
            "irregular_operating_items": irregular,
            "net_income_reported": net_income,
            "diluted_shares": diluted_shares,
            "depreciation_amortization": da,
            "gross_profit": gross_profit,
        },
    }
