"""Valuation & Ranking Calculation Engine — Step 5.

อ่านข้อมูลจาก ``data/stock_analysis.db`` เท่านั้น (ไม่เรียก network, ไม่เขียน DB)
แล้วคำนวณ:

1) Trailing / Forward P/E
2) Trailing PEG (eps_cagr_3y) / Forward PEG (analyst_growth_3y) — แยกตาม I-6
3) DCF intrinsic value ต่อหุ้น/ADR (bank/insurance/reit → N/A)
4) Benjamin Graham revised: V = EPS × (8.5 + 2g) × 4.4 / Y (Y = AAA yield)
5) Margin of Safety (%)
6) Ranking helper สำหรับ Market Overview

ทุกฟังก์ชันรับ ``ValuationParams`` เพื่อให้ UI ปรับพารามิเตอร์ได้
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.database import DEFAULT_DB_PATH, get_connection
from src.canonical import (
    convert_amount_usd,
    geography_member_level,
    is_non_operating_segment_name,
    normalize_geography_member,
)

ERP_DEFAULT = 0.05
DCF_DEFAULT_YEARS = 5
DCF_DEFAULT_TERMINAL = 0.025
DCF_GROWTH_FALLBACK = 0.12
DCF_GROWTH_CAP = 0.20
DCF_GROWTH_FLOOR = 0.03
DCF_DISCOUNT_FLOOR = 0.085
DCF_DISCOUNT_CAP = 0.135
GRAHAM_GROWTH_FLOOR = 3.0
GRAHAM_GROWTH_CAP = 15.0
GRAHAM_GROWTH_FALLBACK = 8.0
JUSTIFIED_PB_TARGET_DEFAULT = None
TARGET_EV_EBITDA_DEFAULT = 12.0
TARGET_P_FFO_DEFAULT = 15.0
CAPITAL_MODELS = frozenset({
    "asset_light", "asset_heavy", "bank", "insurance", "utility",
    "reit", "unclassified", "standard",
})
FINANCIAL_MODELS = frozenset({"bank", "insurance"})
DCF_MODELS = frozenset({"asset_light", "asset_heavy", "unclassified"})
GRAHAM_MODELS = frozenset({"asset_light", "asset_heavy", "bank", "insurance", "utility",
                           "unclassified"})
ROIC_MODELS = frozenset({"asset_light", "asset_heavy"})
CCC_MODELS = frozenset({"asset_light", "asset_heavy"})
EV_EBITDA_MODELS = frozenset({"asset_light", "asset_heavy", "utility"})


CAPITAL_MODEL_LABELS = {
    "asset_light": "Asset Light",
    "asset_heavy": "Asset Heavy",
    "bank": "Bank",
    "reit": "REIT",
    "utility": "Utility",
    "insurance": "Insurance",
    "unclassified": "Unclassified",
}

BDC_TICKERS = frozenset({"ARCC", "MAIN", "OBDC"})
BDC_SIC_CODES = frozenset({"6199", "6726"})
BDC_CAPITAL_MODEL_LABEL = "BDC / Specialty Finance (Justified P/B & Yield)"


def is_bdc_company(ticker: str | None = None, sic_code: str | None = None,
                   sic_description: str | None = None) -> bool:
    """Detect Business Development Companies (BDC / specialty finance)."""
    ticker_text = str(ticker or "").strip().upper()
    if ticker_text in BDC_TICKERS:
        return True
    if str(sic_code or "").strip() in BDC_SIC_CODES:
        return True
    description = str(sic_description or "").strip().lower()
    return any(token in description for token in
               ("business development", "bdc", "specialty finance"))


def format_capital_model(model_key: str | None, ticker: str | None = None,
                         sic_code: str | None = None,
                         sic_description: str | None = None) -> str:
    """Human-readable Capital Model label for the UI; raw keys stay unchanged."""
    if is_bdc_company(ticker=ticker, sic_code=sic_code,
                      sic_description=sic_description):
        return BDC_CAPITAL_MODEL_LABEL
    if model_key is None or str(model_key).strip() == "":
        return "N/A"
    key = str(model_key).strip()
    if key.lower() in CAPITAL_MODEL_LABELS:
        return CAPITAL_MODEL_LABELS[key.lower()]
    return key.replace("_", " ").title()


def normalize_capital_model(model: str | None) -> str:
    """Legacy ``standard`` maps to Asset-Light; unknown models are Unclassified."""
    value = (model or "unclassified").strip().lower()
    if value == "standard":
        return "asset_light"
    return value if value in CAPITAL_MODELS else "unclassified"

RANKING_CRITERIA: dict[str, tuple[str, bool]] = {
    "margin_of_safety": ("margin_of_safety", True),   # สูงก่อน
    "roic": ("roic", True),
    "roe": ("roe", True),
    "forward_pe": ("forward_pe", False),              # ต่ำก่อน (ถูกกว่า)
    "trailing_pe": ("trailing_pe", False),
    "forward_peg": ("forward_peg", False),
    "trailing_peg": ("trailing_peg", False),
}


@dataclass(frozen=True)
class ValuationParams:
    """พารามิเตอร์ที่ UI ปรับได้ (None = ใช้ค่าที่ engine เลือกให้)"""

    growth_rate: float | None = None
    terminal_growth: float = DCF_DEFAULT_TERMINAL
    discount_rate: float | None = None
    years: int = DCF_DEFAULT_YEARS
    eps_override: float | None = None
    graham_growth: float | None = None
    erp: float = ERP_DEFAULT
    beta_override: float | None = None
    use_real_fcf: bool = True
    cost_of_equity: float | None = None
    group_growth: float | None = None
    roe_override: float | None = None
    target_pb: float | None = None
    target_ev_ebitda: float = TARGET_EV_EBITDA_DEFAULT
    target_p_ffo: float = TARGET_P_FFO_DEFAULT

    def __post_init__(self) -> None:
        if not 1 <= int(self.years) <= 30:
            raise ValueError("years must be between 1 and 30")
        if self.terminal_growth <= -1:
            raise ValueError("terminal_growth must be > -100%")
        if self.erp < 0:
            raise ValueError("erp must be >= 0")


@dataclass
class StockValuation:
    ticker: str
    company_name: str
    capital_model: str
    price: float | None
    price_date: str | None
    ttm_eps: float | None
    forward_eps: float | None
    trailing_pe: float | None
    forward_pe: float | None
    eps_cagr_3y: float | None
    analyst_growth_3y: float | None
    trailing_peg: float | None
    forward_peg: float | None
    fcf_ttm: float | None
    net_debt: float | None
    shares: float | None
    dcf_value: float | None
    dcf_assumptions: dict = field(default_factory=dict)
    graham_value: float | None = None
    graham_eps: float | None = None
    graham_growth_pct: float | None = None
    aaa_yield: float | None = None
    margin_of_safety: float | None = None
    roic: float | None = None
    roe: float | None = None
    enterprise_value: float | None = None
    ebitda: float | None = None
    depreciation_amortization: float | None = None
    ev_to_ebitda: float | None = None
    pb_ratio: float | None = None
    ps_ratio: float | None = None
    p_fcf: float | None = None
    fcf_yield_pct: float | None = None
    fcf_margin_pct: float | None = None
    roic_pct: float | None = None
    roe_pct: float | None = None
    de_ratio: float | None = None
    dividend_yield_pct: float | None = None
    dcf_margin_of_safety_pct: float | None = None
    dcf_verdict: str | None = None
    roiic_3y_pct: float | None = None
    roiic_5y_pct: float | None = None
    real_fcf_ttm: float | None = None
    sbc_ttm: float | None = None
    fcf_ttm_raw: float | None = None
    fcf_source: str | None = None
    effective_fcf_ttm: float | None = None
    ttm_method: str | None = None
    ttm_period_end: str | None = None
    net_interest_income: float | None = None
    interest_income_ttm: float | None = None
    interest_expense_ttm: float | None = None
    provision_credit_losses_ttm: float | None = None
    premiums_earned_ttm: float | None = None
    policy_claims_benefits_ttm: float | None = None
    real_estate_assets: float | None = None
    roa_pct: float | None = None
    nim_pct: float | None = None
    gross_margin_pct: float | None = None
    operating_margin_pct: float | None = None
    capex_to_revenue_pct: float | None = None
    ocf_yield_pct: float | None = None
    ocf_to_debt: float | None = None
    interest_coverage: float | None = None
    ffo_ttm: float | None = None
    affo_ttm: float | None = None
    p_ffo: float | None = None
    p_affo: float | None = None
    affo_payout_pct: float | None = None
    net_debt_to_ebitda: float | None = None
    dividend_years: int | None = None
    bvps_growth_pct: float | None = None
    sbc_pct_revenue: float | None = None
    dso_days: float | None = None
    dio_days: float | None = None
    dpo_days: float | None = None
    ccc_days: float | None = None
    cagr_3y: dict[str, float | None] = field(default_factory=dict)
    cagr_5y: dict[str, float | None] = field(default_factory=dict)
    multiples_quality_score_pct: float | None = None
    multiples_verdict: str | None = None
    quality_score_pct: float | None = None
    quality_verdict: str | None = None
    valuation_score_pct: float | None = None
    valuation_verdict: str | None = None
    graham_ttm_eps: float | None = None
    graham_growth_g: float | None = None
    graham_aaa_yield: float | None = None
    graham_margin_of_safety_pct: float | None = None
    graham_verdict: str | None = None
    graham_high_growth_warning: bool = False
    primary_valuation_model: str | None = None
    primary_intrinsic_value: float | None = None
    primary_margin_of_safety_pct: float | None = None
    primary_verdict: str | None = None
    justified_pb: float | None = None
    justified_pb_value: float | None = None
    ddm_value: float | None = None
    ev_ebitda_value: float | None = None
    p_ffo_value: float | None = None
    group_assumptions: dict = field(default_factory=dict)
    references: dict[str, str] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    is_bdc: bool = False
    capital_model_label: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# สูตรพื้นฐาน (pure functions)
# ---------------------------------------------------------------------------


def compute_pe(price: float | None, eps: float | None) -> float | None:
    """P/E = price / EPS; EPS <= 0 หรือ NULL → None (ห้ามใช้ค่าติดลบ/เดา)"""
    if price is None or eps is None or price <= 0 or eps <= 0:
        return None
    return price / eps


def compute_peg(pe: float | None, growth_decimal: float | None) -> float | None:
    """PEG = P/E ÷ (growth × 100); growth NULL/<=0 → None (ไม่แทนด้วยค่าอื่น)"""
    if pe is None or growth_decimal is None or growth_decimal <= 0:
        return None
    return pe / (growth_decimal * 100.0)


def graham_revised(
    eps: float | None, growth_percent: float | None, aaa_yield_percent: float | None
) -> float | None:
    """V = EPS × (8.5 + 2g) × 4.4 / Y (g, Y เป็นเปอร์เซ็นต์)"""
    if eps is None or eps <= 0:
        return None
    if aaa_yield_percent is None or aaa_yield_percent <= 0:
        return None
    if growth_percent is None or growth_percent <= -4.0:
        return None
    return eps * (8.5 + 2.0 * growth_percent) * 4.4 / aaa_yield_percent


def margin_of_safety(intrinsic_value: float | None, price: float | None) -> float | None:
    """((intrinsic − price) / intrinsic) × 100"""
    if intrinsic_value is None or price is None or intrinsic_value <= 0:
        return None
    return (intrinsic_value - price) / intrinsic_value * 100.0


def classify_mos_verdict(mos_pct: float | None) -> str:
    if mos_pct is None:
        return "ไม่สามารถประเมินได้ (N/A)"
    value = float(mos_pct)
    if value >= 30.0:
        return "ราคาถูกมาก (Deep Value)"
    if value >= 15.0:
        return "ราคาถูก (Undervalued)"
    if value >= -10.0:
        return "ราคาเหมาะสม (Fairly Valued)"
    if value >= -30.0:
        return "ราคาค่อนข้างแพง (Overvalued)"
    return "ราคาแพงมาก (Significantly Overvalued)"


def evaluate_buy_zone(
    close_price: float | None,
    dcf_mos_pct: float | None,
    target_buy_price: float | None,
    min_mos_pct: float | None,
) -> dict:
    """Evaluate whether a ticker is in its saved buy zone."""
    target = _f(target_buy_price)
    close = _f(close_price)
    min_mos = _f(min_mos_pct)
    mos = _f(dcf_mos_pct)
    target_set = target is not None and target > 0
    min_set = min_mos is not None
    distance = None
    if target_set and close is not None and close > 0:
        distance = ((close - target) / target) * 100.0
    if not target_set and not min_set:
        status, label = "NOT_SET", "ยังไม่ตั้งเป้า"
    elif (
        (target_set and close is not None and close > 0 and close <= target)
        or (min_set and mos is not None and mos >= min_mos)
    ):
        status, label = "IN_BUY_ZONE", "เข้าโซนซื้อ"
    else:
        status, label = "WATCHING", "รอจังหวะย่อ"
    return {
        "distance_to_target_pct": distance,
        "buy_zone_status": status,
        "buy_zone_label": label,
    }


def classify_quality_verdict(score_pct: float | None) -> str:
    if score_pct is None:
        return "ไม่สามารถประเมินได้ (N/A)"
    if score_pct >= 75.0:
        return "คุณภาพสูง (High Quality)"
    if score_pct >= 50.0:
        return "คุณภาพปานกลาง (Moderate Quality)"
    return "พื้นฐานอ่อนแอ (Weak Quality)"


def classify_valuation_verdict(score_pct: float | None) -> str:
    if score_pct is None:
        return "ไม่สามารถประเมินได้ (N/A)"
    if score_pct >= 70.0:
        return "ราคาถูก (Attractive Valuation)"
    if score_pct >= 40.0:
        return "ราคาเหมาะสม (Fair Valuation)"
    return "ราคาแพง (Expensive Valuation)"


def _score_components(components) -> float | None:
    present = [item for item in components if item is not None]
    if not present:
        return None
    earned = sum(item[0] for item in present)
    available = sum(item[1] for item in present)
    return earned / available * 100.0 if available > 0 else None


def quality_score(
    roic_pct: float | None,
    roe_pct: float | None,
    fcf_margin_pct: float | None,
    net_debt_to_op_income: float | None,
    net_margin_pct: float | None = None,
    capital_model: str = "standard",
    *,
    gross_margin_pct: float | None = None,
    operating_margin_pct: float | None = None,
    sbc_pct_revenue: float | None = None,
    de_ratio: float | None = None,
    capex_to_revenue_pct: float | None = None,
    ccc_days: float | None = None,
    roa_pct: float | None = None,
    nim_pct: float | None = None,
    dividend_years: int | None = None,
    interest_coverage: float | None = None,
    ocf_to_debt: float | None = None,
    ffo_growth_pct: float | None = None,
    affo_payout_pct: float | None = None,
    net_debt_to_ebitda: float | None = None,
    bvps_growth_pct: float | None = None,
) -> tuple[float | None, str]:
    model = normalize_capital_model(capital_model)
    if model == "unclassified":
        return None, "N/A"
    leverage = de_ratio if de_ratio is not None else net_debt_to_op_income
    if model == "asset_light":
        components = [
            _score_bands(roic_pct, ((10.0, 0), (15.0, 12), (20.0, 22), (None, 30)), 30),
            _score_bands(gross_margin_pct, ((20.0, 0), (40.0, 5), (60.0, 10), (None, 15)), 15),
            _score_bands(operating_margin_pct, ((8.0, 0), (15.0, 5), (25.0, 10), (None, 15)), 15),
            _score_bands(fcf_margin_pct, ((5.0, 0), (12.0, 7), (20.0, 14), (None, 20)), 20),
            _score_bands(sbc_pct_revenue, ((5.0, 10), (10.0, 6), (20.0, 3), (None, 0)), 10),
            _score_bands(leverage, ((0.500001, 10), (1.0, 6), (2.0, 3), (None, 0)), 10),
        ]
    elif model == "asset_heavy":
        components = [
            _score_bands(roic_pct, ((5.0, 0), (8.0, 8), (12.0, 16), (None, 25)), 25),
            _score_bands(operating_margin_pct, ((8.0, 0), (15.0, 7), (25.0, 15), (None, 15)), 15),
            _score_bands(capex_to_revenue_pct, ((5.0, 15), (10.0, 10), (20.0, 5), (None, 0)), 15),
            _score_bands(ccc_days, ((60.0, 15), (90.0, 10), (150.0, 5), (None, 0)), 15),
            _score_bands(fcf_margin_pct, ((5.0, 0), (10.0, 6), (18.0, 12), (None, 20)), 20),
            _score_bands(leverage, ((1.2, 10), (2.0, 6), (3.0, 3), (None, 0)), 10),
        ]
    elif model == "bank":
        components = [
            _score_bands(roe_pct, ((8.0, 5), (12.0, 15), (None, 25)), 25),
            _score_bands(roa_pct, ((0.5, 5), (1.0, 12), (None, 20)), 20),
            _score_bands(nim_pct, ((2.0, 5), (3.0, 10), (None, 15)), 15),
            _score_bands(net_margin_pct if operating_margin_pct is None else operating_margin_pct,
                         ((15.0, 10), (25.0, 18), (None, 25)), 25),
            _score_bands(dividend_years, ((2.0, 0), (5.0, 8), (10.0, 15), (None, 15)), 15),
        ]
    elif model == "insurance":
        components = [
            _score_bands(roe_pct, ((8.0, 5), (12.0, 15), (None, 25)), 25),
            _score_bands(roa_pct, ((0.5, 5), (1.0, 12), (None, 20)), 20),
            _score_bands(operating_margin_pct, ((8.0, 5), (15.0, 12), (25.0, 20), (None, 20)), 20),
            _score_bands(bvps_growth_pct, ((0.0, 0), (5.0, 10), (10.0, 15), (None, 15)), 15),
            _score_bands(dividend_years, ((2.0, 0), (5.0, 8), (10.0, 15), (None, 15)), 15),
        ]
    elif model == "utility":
        components = [
            _score_bands(roe_pct, ((6.0, 5), (8.0, 15), (12.0, 25), (None, 25)), 25),
            _score_bands(interest_coverage, ((1.5, 0), (2.5, 10), (4.0, 18), (None, 25)), 25),
            _score_bands(ocf_to_debt, ((0.15, 0), (0.25, 10), (0.40, 18), (None, 25)), 25),
            _score_bands(leverage, ((1.0, 15), (2.0, 10), (3.0, 5), (None, 0)), 25),
        ]
    elif model == "reit":
        components = [
            _score_bands(ffo_growth_pct, ((0.0, 0), (5.0, 12), (10.0, 20), (None, 20)), 20),
            _score_bands(affo_payout_pct, ((60.0, 20), (70.0, 15), (85.0, 8), (None, 0)), 25),
            _score_bands(net_debt_to_ebitda, ((2.0, 25), (3.0, 18), (5.0, 8), (None, 0)), 25),
            _score_bands(interest_coverage, ((2.0, 0), (3.0, 10), (5.0, 20), (None, 30)), 30),
        ]
    else:
        return None, "N/A"
    score = _score_components(components)
    return score, classify_quality_verdict(score)


def valuation_score(
    trailing_pe: float | None,
    ev_to_ebitda: float | None,
    fcf_yield_pct: float | None,
    pb_ratio: float | None = None,
    dividend_yield_pct: float | None = None,
    capital_model: str = "standard",
    *,
    p_fcf: float | None = None,
    ocf_yield_pct: float | None = None,
    p_ffo: float | None = None,
    p_affo: float | None = None,
) -> tuple[float | None, str]:
    model = normalize_capital_model(capital_model)
    if model == "unclassified":
        return None, "N/A"
    if model == "bank" or model == "insurance":
        components = [
            _score_bands(pb_ratio, ((1.0, 40), (1.5, 25), (2.200001, 12), (None, 0)), 40),
            _score_bands(trailing_pe, ((10.0, 40), (14.0, 25), (18.000001, 12), (None, 0)), 40),
            _score_bands(dividend_yield_pct, ((2.5, 5), (4.000001, 12), (None, 20)), 20),
        ]
    elif model == "asset_light":
        components = [
            _score_bands(ev_to_ebitda, ((11.0, 25), (16.0, 16), (22.000001, 8), (None, 0)), 25),
            _score_bands(trailing_pe, ((16.0, 25), (24.0, 16), (35.000001, 8), (None, 0)), 25),
            _score_bands(p_fcf, ((15.0, 25), (25.0, 16), (40.000001, 8), (None, 0)), 25),
            _score_bands(fcf_yield_pct, ((1.5, 0), (3.0, 8), (5.500001, 18), (None, 25)), 25),
        ]
    elif model == "asset_heavy":
        components = [
            _score_bands(ev_to_ebitda, ((11.0, 25), (16.0, 16), (22.000001, 8), (None, 0)), 25),
            _score_bands(trailing_pe, ((16.0, 25), (24.0, 16), (35.000001, 8), (None, 0)), 25),
            _score_bands(pb_ratio, ((1.5, 20), (2.5, 12), (4.000001, 6), (None, 0)), 20),
            _score_bands(fcf_yield_pct, ((1.5, 0), (3.0, 10), (5.500001, 20), (None, 30)), 30),
        ]
    elif model == "utility":
        components = [
            _score_bands(ev_to_ebitda, ((10.0, 30), (15.0, 20), (20.000001, 10), (None, 0)), 30),
            _score_bands(trailing_pe, ((14.0, 20), (20.0, 12), (28.000001, 6), (None, 0)), 20),
            _score_bands(ocf_yield_pct, ((3.0, 0), (5.0, 12), (8.000001, 20), (None, 30)), 30),
            _score_bands(dividend_yield_pct, ((2.0, 5), (4.000001, 12), (None, 20)), 20),
        ]
    elif model == "reit":
        components = [
            _score_bands(p_ffo, ((12.0, 30), (18.0, 20), (25.000001, 10), (None, 0)), 30),
            _score_bands(p_affo, ((15.0, 40), (22.0, 25), (30.000001, 12), (None, 0)), 40),
            _score_bands(dividend_yield_pct, ((3.0, 5), (5.000001, 15), (None, 30)), 30),
        ]
    else:
        return None, "N/A"
    score = _score_components(components)
    return score, classify_valuation_verdict(score)


def classify_multiples_verdict(score_pct: float | None) -> str:
    if score_pct is None:
        return "ไม่สามารถประเมินได้ (N/A)"
    if score_pct >= 80.0:
        return "ถูกและคุณภาพสูง (Top Value)"
    if score_pct >= 60.0:
        return "น่าสนใจ / สมเหตุสมผล (Attractive)"
    if score_pct >= 40.0:
        return "ราคาตามพื้นฐาน (Fair / Neutral)"
    return "แพง หรือ พื้นฐานอ่อนแอ (Expensive / Weak)"


def _score_bands(value: float | None, bands, max_points: float) -> tuple[float, float] | None:
    if value is None:
        return None
    value = float(value)
    for threshold, points in bands:
        if threshold is None or value < threshold:
            return float(points), float(max_points)
    return 0.0, float(max_points)


def multiples_quality_score(
    trailing_pe: float | None,
    ev_to_ebitda: float | None,
    fcf_yield_pct: float | None,
    roic_pct: float | None,
    roe_pct: float | None,
    de_ratio: float | None,
    pb_ratio: float | None = None,
    dividend_yield_pct: float | None = None,
    capital_model: str = "standard",
) -> tuple[float | None, str]:
    """Weighted 0–100 score; absent metrics are excluded from the denominator."""
    if capital_model in FINANCIAL_MODELS:
        components = [
            _score_bands(pb_ratio, ((1.0, 20), (1.5, 12), (2.500001, 5), (None, 0)), 20),
            _score_bands(roe_pct, ((8.0, 0), (12.000001, 12), (None, 20)), 20),
            _score_bands(dividend_yield_pct, ((2.0, 0), (4.000001, 6), (None, 10)), 10),
        ]
    else:
        components = [
            _score_bands(trailing_pe, ((15.0, 15), (22.0, 10), (30.000001, 5), (None, 0)), 15),
            _score_bands(ev_to_ebitda, ((10.0, 15), (15.0, 10), (20.000001, 5), (None, 0)), 15),
            _score_bands(fcf_yield_pct, ((1.0, 0), (3.0, 5), (6.000001, 12), (None, 20)), 20),
            _score_bands(roic_pct, ((5.0, 0), (10.0, 5), (15.000001, 12), (None, 20)), 20),
            _score_bands(roe_pct, ((5.0, 0), (10.0, 5), (15.000001, 10), (None, 15)), 15),
            _score_bands(de_ratio, ((0.5, 15), (1.0, 10), (2.000001, 5), (None, 0)), 15),
        ]
    present = [item for item in components if item is not None]
    if not present:
        return None, classify_multiples_verdict(None)
    earned = sum(item[0] for item in present)
    available = sum(item[1] for item in present)
    score = earned / available * 100.0 if available > 0 else None
    return score, classify_multiples_verdict(score)


def _payout_ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator * 100.0


def compute_enterprise_value(market_cap: float | None, total_debt: float | None,
                             cash: float | None) -> float | None:
    if market_cap is None or total_debt is None or cash is None:
        return None
    return market_cap + total_debt - cash


def compute_ev_to_ebitda(enterprise_value: float | None,
                         ebitda: float | None) -> float | None:
    if enterprise_value is None or ebitda is None or ebitda <= 0:
        return None
    return enterprise_value / ebitda


def net_income_payout_pct(dividends_paid: float | None,
                          net_income: float | None) -> float | None:
    """Dividends Paid / Net Income × 100; NI <= 0 → None (SEC only)."""
    return _payout_ratio(dividends_paid, net_income)


def fcf_payout_pct(dividends_paid: float | None, free_cash_flow: float | None,
                   capital_model: str = "standard") -> float | None:
    """Dividends Paid / FCF × 100; FCF <= 0 or financial model → None."""
    if capital_model in FINANCIAL_MODELS:
        return None
    return _payout_ratio(dividends_paid, free_cash_flow)


def total_shareholder_payout_fcf_pct(
    dividends_paid: float | None,
    buybacks: float | None,
    free_cash_flow: float | None,
    capital_model: str = "standard",
) -> float | None:
    """(Dividends + Buybacks) / FCF × 100; FCF <= 0 or bank → None."""
    if capital_model in FINANCIAL_MODELS or free_cash_flow is None or free_cash_flow <= 0:
        return None
    if dividends_paid is None and buybacks is None:
        return None
    numerator = (dividends_paid or 0.0) + (buybacks or 0.0)
    return numerator / free_cash_flow * 100.0


def payout_ratios(
    dividends_paid: float | None,
    buybacks: float | None,
    net_income: float | None,
    free_cash_flow: float | None,
    capital_model: str = "standard",
) -> dict[str, float | None]:
    """Return the three SEC-derived payout ratios for one period."""
    return {
        "net_income_payout_pct": net_income_payout_pct(dividends_paid, net_income),
        "fcf_payout_pct": fcf_payout_pct(dividends_paid, free_cash_flow, capital_model),
        "total_shareholder_payout_fcf_pct": total_shareholder_payout_fcf_pct(
            dividends_paid, buybacks, free_cash_flow, capital_model
        ),
    }


def dcf_value_per_share(
    fcf: float | None,
    net_debt: float | None,
    shares: float | None,
    growth: float | None,
    terminal_growth: float,
    discount: float | None,
    years: int,
) -> tuple[float | None, str | None]:
    """Two-stage FCFF → equity value ต่อหุ้น/ADS; คืน (value, reason)"""
    if fcf is None or fcf <= 0:
        return None, "FCF_NOT_POSITIVE"
    if shares is None or shares <= 0:
        return None, "SHARES_MISSING"
    if net_debt is None:
        return None, "NET_DEBT_MISSING"
    if discount is None:
        return None, "DISCOUNT_RATE_MISSING"
    if discount <= terminal_growth:
        return None, "TERMINAL_GE_DISCOUNT"
    if growth is None:
        growth = 0.0

    pv_flows = 0.0
    for year in range(1, years + 1):
        cash_flow = fcf * (1.0 + growth) ** year
        pv_flows += cash_flow / (1.0 + discount) ** year

    final_flow = fcf * (1.0 + growth) ** years
    terminal_value = final_flow * (1.0 + terminal_growth) / (discount - terminal_growth)
    enterprise_value = pv_flows + terminal_value / (1.0 + discount) ** years
    equity_value = enterprise_value - net_debt
    if equity_value <= 0:
        return None, "EQUITY_NONPOSITIVE"
    return equity_value / shares, None


def justified_pb_ratio(roe_pct: float | None, cost_of_equity_pct: float | None,
                       growth_pct: float | None) -> float | None:
    """Target P/B = (ROE − g) / (COE − g), all inputs in percent."""
    if roe_pct is None or cost_of_equity_pct is None or growth_pct is None:
        return None
    if cost_of_equity_pct <= growth_pct:
        return None
    ratio = (roe_pct - growth_pct) / (cost_of_equity_pct - growth_pct)
    return ratio if ratio > 0 else None


def gordon_growth_value(dps_next: float | None, cost_of_equity_pct: float | None,
                        growth_pct: float | None) -> float | None:
    """Gordon Growth DDM: DPS_next / (COE − g), inputs in percent."""
    if dps_next is None or dps_next <= 0 or cost_of_equity_pct is None or growth_pct is None:
        return None
    if cost_of_equity_pct <= growth_pct:
        return None
    value = dps_next / ((cost_of_equity_pct - growth_pct) / 100.0)
    return value if value > 0 else None


def ev_ebitda_equity_value(ebitda: float | None, target_multiple: float | None,
                           net_debt: float | None, shares: float | None) -> float | None:
    """Fair Value/share = (EBITDA × Target EV/EBITDA − Net Debt) / Diluted Shares."""
    if ebitda is None or ebitda <= 0 or target_multiple is None or target_multiple <= 0:
        return None
    if net_debt is None or shares is None or shares <= 0:
        return None
    equity = ebitda * target_multiple - net_debt
    return equity / shares if equity > 0 else None


def p_ffo_equity_value(proxy_ffo: float | None, target_p_ffo: float | None,
                       shares: float | None) -> float | None:
    """Fair Value/share = Proxy FFO/share × Target P/FFO."""
    if proxy_ffo is None or proxy_ffo <= 0 or target_p_ffo is None or target_p_ffo <= 0:
        return None
    if shares is None or shares <= 0:
        return None
    value = (proxy_ffo / shares) * target_p_ffo
    return value if value > 0 else None


def average_roe_pct(annual: dict[int, dict[str, float]], years: int = 3) -> float | None:
    """Average annual ROE from SEC rows (insurance smoothing)."""
    values = []
    for _year, row in sorted(annual.items(), reverse=True)[:years]:
        equity = row.get("total_equity")
        net_income = row.get("net_income")
        if equity is not None and net_income is not None and equity > 0:
            values.append(net_income / equity * 100.0)
    return sum(values) / len(values) if values else None


DCF_STANDARD_SCENARIOS = (
    {"name": "Bear Case", "label": "Bear Case (ระมัดระวัง)",
     "growth_pct": 6.0, "discount_pct": 12.0, "terminal_pct": 2.0, "years": 5},
    {"name": "Base Case", "label": "Base Case (กรณีปกติ)",
     "growth_pct": 10.0, "discount_pct": 10.0, "terminal_pct": 2.5, "years": 5},
    {"name": "Bull Case", "label": "Bull Case (เติบโตดี)",
     "growth_pct": 15.0, "discount_pct": 9.0, "terminal_pct": 3.0, "years": 5},
)
DCF_STANDARD_GROWTH_AXIS = (5.0, 8.0, 10.0, 12.0, 15.0)
DCF_STANDARD_DISCOUNT_AXIS = (8.0, 9.0, 10.0, 11.0, 12.0)
GRAHAM_STANDARD_GROWTH_SCALES = (
    (0.0, "ไม่เติบโต"),
    (5.0, "ปันผล/มั่นคง"),
    (8.0, "ปานกลาง/ค่าเฉลี่ย"),
    (10.0, "เติบโตดี"),
    (12.0, "เติบโตสูงสาย Value"),
    (15.0, "เพดานสูงสุดสูตร Graham"),
)


def _normalized_real_fcf(conn, ticker: str, years: int = 3) -> float | None:
    annual = _annual_data(conn, ticker)
    values = []
    for _year, row in sorted(annual.items(), reverse=True)[:years]:
        fcf = row.get("fcf")
        sbc = row.get("stock_based_comp")
        if fcf is not None and sbc is not None:
            values.append(fcf - sbc)
    return sum(values) / len(values) if values else None


def _flow_meta(conn, ticker: str, statement_type: str, line_item: str,
               year: int | None = None) -> dict | None:
    """Read value + provenance for one annual flow item."""
    sql = (
        "SELECT value_usd, source_tag, source_taxonomy, fx_to_usd,"
        " period_end_date, filed_date FROM canonical_financials"
        " WHERE ticker=? AND statement_type=? AND line_item=? AND period_type='Y'"
        " AND value_usd IS NOT NULL"
    )
    params: list = [ticker.upper(), statement_type, line_item]
    if year is not None:
        sql += " AND fiscal_year=?"
        params.append(int(year))
    sql += " ORDER BY period_end_date DESC LIMIT 1"
    row = conn.execute(sql, params).fetchone()
    if row is None:
        return None
    return {
        "value_usd": _f(row["value_usd"]),
        "source_tag": row["source_tag"],
        "source_taxonomy": row["source_taxonomy"],
        "fx_to_usd": _f(row["fx_to_usd"]),
        "period_end_date": row["period_end_date"],
        "filed_date": row["filed_date"],
    }


def _component_meta(conn, ticker: str, statement_type: str, line_item: str,
                    mode: str, year: int | None = None) -> dict | None:
    """Annual component, or TTM sum when four contiguous quarters exist."""
    if mode == "ttm":
        ttm = _rolling_ttm_value(conn, ticker, statement_type, line_item)
        latest = _flow_meta(conn, ticker, statement_type, line_item)
        if ttm is not None:
            if latest is not None:
                return {**latest, "value_usd": ttm, "method": "QUARTERS"}
            return {"value_usd": ttm, "source_tag": None, "source_taxonomy": None,
                    "fx_to_usd": None, "period_end_date": None, "filed_date": None,
                    "method": "QUARTERS"}
        if latest is not None:
            return {**latest, "method": "FY_PROXY"}
        return None
    return _flow_meta(conn, ticker, statement_type, line_item, year)


def _explicit_tax_rate(conn, ticker: str, names: tuple[str, ...]) -> float | None:
    """Read a filed statutory/marginal rate when the canonical layer has one."""
    placeholders = ",".join("?" for _ in names)
    row = conn.execute(
        f"SELECT value_usd FROM canonical_financials WHERE ticker=?"
        f" AND line_item IN ({placeholders}) AND value_usd IS NOT NULL"
        " ORDER BY period_end_date DESC LIMIT 1",
        (ticker.upper(), *names),
    ).fetchone()
    value = _f(row[0]) if row else None
    if value is None:
        return None
    # Filed tax-rate facts are usually percent (e.g. 25.8); accept both forms.
    return value / 100.0 if abs(value) > 1.0 else value


def _normalized_tax_profile(conn, ticker: str, years: int = 5) -> dict:
    """Separate statutory/marginal rates from the normalized-ETR proxy."""
    annual = _annual_data(conn, ticker)
    usable: list[tuple[int, float, float]] = []
    for year, row in sorted(annual.items(), reverse=True)[:years]:
        pretax = row.get("pretax_income")
        tax = row.get("income_tax_expense")
        if pretax is not None and pretax > 0 and tax is not None:
            usable.append((int(year), float(pretax), float(tax)))
    flags: list[str] = []
    etr = None
    if usable:
        etr = sum(tax for _, _, tax in usable) / sum(pretax for _, pretax, _ in usable)
        if etr < 0.0:
            flags.append("normalized_etr_negative_clamped")
            etr = 0.0
        elif etr > 0.35:
            flags.append("normalized_etr_capped_35pct")
            etr = 0.35
    else:
        flags.append("tax_data_missing")

    # Prefer a clearly labelled statutory/marginal rate.  The current
    # canonical schema has no such field; this path is ready for a future
    # filed-rate line item without changing the canonical schema now.
    explicit_wacc = _explicit_tax_rate(
        conn, ticker, ("statutory_tax_rate", "marginal_tax_rate")
    )
    explicit_interest = _explicit_tax_rate(
        conn, ticker, ("statutory_tax_rate", "marginal_tax_rate")
    )
    wacc_source = "statutory_or_marginal"
    interest_source = "statutory_or_marginal"
    if explicit_wacc is None:
        explicit_wacc = etr
        wacc_source = "normalized_etr_proxy"
        flags.append("tax_wacc_normalized_etr_proxy")
    if explicit_interest is None:
        explicit_interest = etr
        interest_source = "normalized_etr_proxy"
        flags.append("tax_interest_normalized_etr_proxy")

    # No evidence in the canonical layer that SBC is tax-deductible for the
    # issuer; keep Ts at zero instead of inventing a benefit.
    flags.append("sbc_tax_shield_unverified")
    return {
        "normalized_etr": etr,
        "normalized_etr_years": len(usable),
        "tax_wacc": explicit_wacc if explicit_wacc is not None else 0.0,
        "tax_interest": explicit_interest if explicit_interest is not None else 0.0,
        "tax_wacc_source": wacc_source,
        "tax_interest_source": interest_source,
        "tax_sbc": 0.0,
        "tax_flags": list(dict.fromkeys(flags)),
        "tax_year_values": [
            {"fiscal_year": year, "pretax_income": pretax, "income_tax_expense": tax}
            for year, pretax, tax in usable
        ],
    }


def _interest_component(meta: dict | None, label: str,
                        fallback: dict | None = None) -> tuple[float | None, str, str | None]:
    """Return (amount usable in OCF, source flag, fallback source tag)."""
    if meta is None or meta.get("value_usd") is None:
        if fallback is None or fallback.get("value_usd") is None:
            return None, f"{label}_missing", fallback.get("source_tag") if fallback else None
        return (_f(fallback.get("value_usd")) or 0.0,
                f"{label}_accounting_proxy", fallback.get("source_tag"))
    tag = str(meta.get("source_tag") or "")
    lowered = tag.lower()
    if "financing" in lowered or "investing" in lowered:
        return 0.0, f"{label}_non_ocf_excluded", tag
    return _f(meta.get("value_usd")), f"{label}_ocf", tag


def _adjusted_fcff_parts(conn, ticker: str, mode: str, tax: dict,
                         year: int | None = None) -> dict | None:
    """Build Adjusted FCFF components and provenance for one period."""
    ocf = _component_meta(conn, ticker, "CF", "ocf", mode, year)
    capex = _component_meta(conn, ticker, "CF", "capex", mode, year)
    if ocf is None or ocf.get("value_usd") is None or capex is None or capex.get("value_usd") is None:
        return None
    intangible = _component_meta(conn, ticker, "CF", "intangible_capex", mode, year)
    sbc = _component_meta(conn, ticker, "CF", "stock_based_comp", mode, year)
    paid = _component_meta(conn, ticker, "CF", "interest_paid", mode, year)
    received = _component_meta(conn, ticker, "IS", "interest_income", mode, year)
    interest_expense = _component_meta(conn, ticker, "IS", "interest_expense", mode, year)

    flags: list[str] = []
    paid_amount, paid_source, paid_tag = _interest_component(paid, "interest_paid", interest_expense)
    if paid_amount is None:
        return None
    received_amount, received_source, received_tag = _interest_component(
        received, "interest_income", None
    )
    if received_amount is None:
        received_amount = 0.0
        received_source = "interest_income_missing_zero"
    if intangible is None or intangible.get("value_usd") is None:
        intangible_value = 0.0
        capex_scope = "ppe_only_proxy"
        flags.append("capex_scope_ppe_only_proxy")
    else:
        intangible_value = _f(intangible.get("value_usd")) or 0.0
        capex_scope = "ppe_plus_intangible"
    if sbc is None or sbc.get("value_usd") is None:
        sbc_value = 0.0
        flags.append("sbc_missing_zero")
    else:
        sbc_value = _f(sbc.get("value_usd")) or 0.0

    ti = float(tax.get("tax_interest") or 0.0)
    ts = float(tax.get("tax_sbc") or 0.0)
    capex_total = (_f(capex.get("value_usd")) or 0.0) + intangible_value
    fcff = (
        (_f(ocf.get("value_usd")) or 0.0)
        + paid_amount * (1.0 - ti)
        - received_amount * (1.0 - ti)
        - capex_total
        - sbc_value * (1.0 - ts)
    )
    if paid_source != "interest_paid_ocf":
        flags.append(paid_source)
    if received_source not in ("interest_income_ocf", "interest_income_missing_zero"):
        flags.append(received_source)
    return {
        "fcff": fcff,
        "ocf": _f(ocf.get("value_usd")),
        "capex": _f(capex.get("value_usd")),
        "intangible_capex": intangible_value,
        "capex_total": capex_total,
        "capex_scope": capex_scope,
        "sbc": sbc_value,
        "cash_interest_paid_ocf": paid_amount,
        "cash_interest_received_ocf": received_amount,
        "interest_source": paid_source,
        "interest_source_tag": paid_tag,
        "interest_income_source": received_source,
        "interest_income_source_tag": received_tag,
        "fx_fcf": _f(ocf.get("fx_to_usd")),
        "fx_balance": _f(paid.get("fx_to_usd")) if paid else None,
        "fcf_method": ocf.get("method"),
        "flags": list(dict.fromkeys(flags)),
    }


def _plain_fcf_fallback_part(conn, ticker: str, year: int) -> dict | None:
    """Fallback FCF = OCF - CapEx when a secondary FCFF field is missing."""
    ocf = _flow_meta(conn, ticker, "CF", "ocf", year)
    capex = _flow_meta(conn, ticker, "CF", "capex", year)
    if (ocf is None or ocf.get("value_usd") is None
            or capex is None or capex.get("value_usd") is None):
        return None
    ocf_value = _f(ocf.get("value_usd"))
    capex_value = _f(capex.get("value_usd"))
    if ocf_value is None or capex_value is None:
        return None
    fcff = ocf_value - capex_value
    return {
        "fcff": fcff,
        "ocf": ocf_value,
        "capex": capex_value,
        "intangible_capex": 0.0,
        "capex_total": capex_value,
        "capex_scope": "ppe_only_proxy",
        "sbc": 0.0,
        "cash_interest_paid_ocf": 0.0,
        "cash_interest_received_ocf": 0.0,
        "interest_source": "normalized_3y_fcf_fallback",
        "interest_source_tag": None,
        "interest_income_source": "normalized_3y_fcf_fallback",
        "interest_income_source_tag": None,
        "fx_fcf": _f(ocf.get("fx_to_usd")),
        "fx_balance": _f(capex.get("fx_to_usd")),
        "fcf_method": ocf.get("method") or "annual",
        "fallback_year": year,
        "flags": [
            "fcff_ocf_minus_capex_fallback",
            "interest_paid_missing_secondary_adjustment",
            "capex_scope_ppe_only_proxy",
        ],
    }


def _normalized_adjusted_fcff(conn, ticker: str, tax: dict, years: int = 3) -> dict:
    annual = _annual_data(conn, ticker)
    parts = []
    fallback_years: list[int] = []
    for year, _row in sorted(annual.items(), reverse=True)[:years]:
        item = _adjusted_fcff_parts(conn, ticker, "annual", tax, year)
        if item is None or item.get("fcff") is None:
            item = _plain_fcf_fallback_part(conn, ticker, year)
            if item is not None:
                fallback_years.append(int(year))
        if item is not None and item.get("fcff") is not None:
            parts.append(item)
    flags = [flag for item in parts for flag in item.get("flags", [])]
    if len(parts) < 2:
        flags.append("normalized_fcff_min_years_not_met")
        return {
            "value": None,
            "parts": parts,
            "years": len(parts),
            "fallback_years": fallback_years,
            "flags": list(dict.fromkeys(flags or ["fcff_missing"])),
        }
    value = sum(item["fcff"] for item in parts) / len(parts)
    return {
        "value": value,
        "parts": parts,
        "years": len(parts),
        "fallback_years": fallback_years,
        "flags": list(dict.fromkeys(flags)),
    }


def _latest_bs_meta(conn, ticker: str, line_item: str, offset: int = 0) -> dict | None:
    row = conn.execute(
        "SELECT value_usd, source_tag, fx_to_usd, period_end_date"
        " FROM canonical_financials WHERE ticker=? AND statement_type='BS'"
        " AND line_item=? AND period_type='I' AND value_usd IS NOT NULL"
        " ORDER BY period_end_date DESC LIMIT 1 OFFSET ?",
        (ticker.upper(), line_item, int(offset)),
    ).fetchone()
    if row is None:
        return None
    return {
        "value_usd": _f(row["value_usd"]),
        "source_tag": row["source_tag"],
        "fx_to_usd": _f(row["fx_to_usd"]),
        "period_end_date": row["period_end_date"],
    }


def _lease_debt_amount(company, finance_lease: dict | None,
                       long_debt: dict | None) -> tuple[float, str]:
    if finance_lease is None or finance_lease.get("value_usd") is None:
        return 0.0, "no_lease_record"
    standard = str(company["accounting_standard"] or "") if company is not None else ""
    value = _f(finance_lease.get("value_usd")) or 0.0
    if standard == "IFRS":
        return value, "ifrs16_treat_as_debt"
    long_tag = str((long_debt or {}).get("source_tag") or "").lower()
    if "lease" in long_tag:
        return 0.0, "finance_lease_already_in_long_term_debt"
    return value, "us_gaap_finance_lease_treat_as_debt"


def dcf_wacc_warnings(wacc: float | None, terminal_growth: float = 0.025) -> list[str]:
    """Guardrail flags for the terminal-value spread."""
    if wacc is None:
        return ["MISSING_DATA"]
    if wacc <= terminal_growth:
        return ["WACC_LE_TERMINAL"]
    if wacc - terminal_growth < 0.01:
        return ["LOW_WACC_G_SPREAD"]
    return []


def wacc_from_parts(equity: float | None, debt: float | None,
                    cost_of_equity: float | None, cost_of_debt: float | None,
                    tax_wacc: float | None) -> tuple[float | None, str | None]:
    """Pure WACC formula; D=0 returns Ke, never fabricates Kd."""
    if equity is None or equity <= 0 or cost_of_equity is None:
        return None, "MARKET_CAP_OR_KE_MISSING"
    if debt is None or debt < 0:
        return None, "DEBT_MISSING"
    if debt == 0:
        return cost_of_equity, "DEBT_ZERO_WACC_EQUALS_KE"
    if cost_of_debt is None:
        return None, "KD_MISSING"
    total = equity + debt
    wacc = ((equity / total) * cost_of_equity
            + (debt / total) * cost_of_debt * (1.0 - float(tax_wacc or 0.0)))
    return wacc, None


def _wacc_bundle(conn, ticker: str, valuation, tax: dict) -> dict:
    company = _company(conn, ticker)
    market = _latest_market(conn, ticker)
    price = _f(valuation.price)
    assumptions = valuation.dcf_assumptions or {}
    short_current = _latest_bs_meta(conn, ticker, "short_term_debt")
    long_current = _latest_bs_meta(conn, ticker, "long_term_debt")
    cash_current = _latest_bs_meta(conn, ticker, "cash_and_equivalents")
    finance_current = _latest_bs_meta(conn, ticker, "finance_lease_liability")
    short_prior = _latest_bs_meta(conn, ticker, "short_term_debt", 1)
    long_prior = _latest_bs_meta(conn, ticker, "long_term_debt", 1)
    finance_prior = _latest_bs_meta(conn, ticker, "finance_lease_liability", 1)

    flags: list[str] = []
    if short_current is None and long_current is None:
        debt_current = None
        flags.append("debt_missing")
    else:
        debt_current = (short_current.get("value_usd") if short_current else 0.0) or 0.0
        debt_current += (long_current.get("value_usd") if long_current else 0.0) or 0.0
        lease_current, lease_policy = _lease_debt_amount(company, finance_current, long_current)
        debt_current += lease_current
        flags.append(lease_policy)
    cash = cash_current.get("value_usd") if cash_current else None
    net_cash = (cash - debt_current) if cash is not None and debt_current is not None else None
    lease_prior, lease_policy_prior = _lease_debt_amount(company, finance_prior, long_prior)
    prior_values = [
        short_prior.get("value_usd") if short_prior else None,
        long_prior.get("value_usd") if long_prior else None,
        lease_prior if finance_prior else None,
    ]
    debt_prior = (sum(v for v in prior_values if v is not None)
                  if any(v is not None for v in prior_values) else None)
    if debt_prior is None:
        debt_prior = debt_current
        flags.append("debt_prior_missing_used_current")
    else:
        flags.append(lease_policy_prior)

    market_cap = _f(market["market_cap_usd"]) if market is not None else None
    if market_cap is None or market_cap <= 0:
        shares_for_cap = _market_cap_shares(conn, ticker, company, market)
        market_cap = price * shares_for_cap if price is not None and shares_for_cap else None
        if market_cap is not None:
            flags.append("market_cap_from_price_x_shares")
    equity = _f(market_cap)
    rf = _f(assumptions.get("rf"))
    beta = _f(assumptions.get("beta"))
    erp = _f(assumptions.get("erp"))
    ke = (rf + beta * erp) if rf is not None and beta is not None and erp is not None else None
    if ke is None:
        flags.append("cost_of_equity_missing")

    interest_expense = _flow_meta(conn, ticker, "IS", "interest_expense")
    interest_value = interest_expense.get("value_usd") if interest_expense else None
    kd = None
    if debt_current == 0:
        wacc = ke
        flags.append("debt_zero_wacc_equals_ke")
    elif debt_current is None:
        wacc = None
        flags.append("debt_missing_wacc")
    else:
        average_debt = ((debt_prior or 0.0) + debt_current) / 2.0
        if average_debt > 0 and interest_value is not None:
            kd = interest_value / average_debt
        if kd is None:
            wacc = None
            flags.append("kd_missing_wacc")
        elif ke is None or equity is None or equity <= 0:
            wacc = None
            flags.append("market_cap_missing_wacc")
        else:
            wacc, wacc_reason = wacc_from_parts(
                equity, debt_current, ke, kd, tax.get("tax_wacc")
            )
            if wacc_reason:
                flags.append(wacc_reason)
    return {
        "market_cap": equity,
        "debt_current": debt_current,
        "debt_prior": debt_prior,
        "net_cash": net_cash,
        "short_term_debt": short_current.get("value_usd") if short_current else None,
        "long_term_debt": long_current.get("value_usd") if long_current else None,
        "finance_lease_liability": finance_current.get("value_usd") if finance_current else None,
        "cash": cash,
        "interest_expense": interest_value,
        "cost_of_equity": ke,
        "cost_of_debt": kd,
        "wacc": wacc,
        "beta": beta,
        "risk_free": rf,
        "erp": erp,
        "fx_balance": cash_current.get("fx_to_usd") if cash_current else None,
        "flags": list(dict.fromkeys(flags)),
    }


def _shares_zero(conn, ticker: str, company) -> dict:
    ratio = _f(company["adr_ratio"]) if company is not None else 1.0
    ratio = ratio or 1.0
    basic_meta = _latest_bs_meta(conn, ticker, "shares_outstanding")
    diluted_meta = _flow_meta(conn, ticker, "IS", "shares_diluted_wa")
    basic = basic_meta.get("value_usd") if basic_meta else None
    diluted = diluted_meta.get("value_usd") if diluted_meta else None
    basic = basic / ratio if basic is not None else None
    diluted = diluted / ratio if diluted is not None else None
    values = [value for value in (basic, diluted) if value is not None and value > 0]
    if values:
        return {
            "shares_0": max(values),
            "ending_basic": basic,
            "diluted_wa": diluted,
            "source": "max(ending_basic, diluted_wa)",
            "flags": [],
        }
    fallback = _shares_for_valuation(conn, ticker, company, _latest_market(conn, ticker))
    return {
        "shares_0": fallback,
        "ending_basic": basic,
        "diluted_wa": diluted,
        "source": "market_shares_fallback",
        "flags": ["shares_fallback_market"],
    }


def _fcff_equity_value(fcff: float | None, net_cash: float | None,
                       shares: float | None, growth: float,
                       terminal_growth: float, discount: float | None,
                       years: int = 5) -> tuple[float | None, str | None]:
    if fcff is None or fcff <= 0:
        return None, "FCFF_NOT_POSITIVE"
    if net_cash is None:
        return None, "NET_CASH_MISSING"
    if shares is None or shares <= 0:
        return None, "SHARES_MISSING"
    if discount is None:
        return None, "WACC_MISSING"
    if discount <= terminal_growth:
        return None, "WACC_LE_TERMINAL"
    pv_flows = 0.0
    for year in range(1, years + 1):
        pv_flows += fcff * (1.0 + growth) ** year / (1.0 + discount) ** year
    final_flow = fcff * (1.0 + growth) ** years
    terminal_value = final_flow * (1.0 + terminal_growth) / (discount - terminal_growth)
    enterprise = pv_flows + terminal_value / (1.0 + discount) ** years
    equity = enterprise + net_cash
    if equity <= 0:
        return None, "EQUITY_NONPOSITIVE"
    return equity / shares, None


def _dcf_audit_breakdown(fcf, net_debt=None, shares=None, growth=None,
                         terminal_growth=None, discount=None, years=5,
                         *, net_cash: float | None = None,
                         details: dict | None = None,
                         allow_nonpositive: bool = False) -> dict:
    if net_cash is None and net_debt is not None:
        net_cash = -net_debt
    if fcf is None:
        partial = {
            "base_fcf": None,
            "net_cash": net_cash,
            "net_debt": -net_cash if net_cash is not None else None,
            "diluted_shares": shares,
            "shares_0": shares,
            "growth": growth,
            "terminal_growth": terminal_growth,
            "discount_rate": discount,
            "wacc": discount,
            "years": years,
            "fair_value_per_share": None,
            "reason": "FCFF_MISSING",
        }
        if details:
            partial.update(details)
        return partial
    if fcf <= 0 and allow_nonpositive:
        if (shares is None or shares <= 0 or net_cash is None
                or discount is None or terminal_growth is None
                or growth is None or discount <= terminal_growth):
            return {}
        partial = {
            "base_fcf": fcf,
            "net_cash": net_cash,
            "net_debt": -net_cash,
            "diluted_shares": shares,
            "shares_0": shares,
            "growth": growth,
            "terminal_growth": terminal_growth,
            "discount_rate": discount,
            "wacc": discount,
            "years": years,
            "reason": "FCFF_NOT_POSITIVE",
        }
        if details:
            partial.update(details)
        return partial
    if (fcf <= 0 or shares is None or shares <= 0
            or net_cash is None or discount is None or terminal_growth is None
            or growth is None or discount <= terminal_growth):
        return {}
    pv_flows = 0.0
    for year in range(1, years + 1):
        cash_flow = fcf * (1.0 + growth) ** year
        pv_flows += cash_flow / (1.0 + discount) ** year
    final_flow = fcf * (1.0 + growth) ** years
    terminal_value = final_flow * (1.0 + terminal_growth) / (discount - terminal_growth)
    pv_terminal = terminal_value / (1.0 + discount) ** years
    enterprise = pv_flows + pv_terminal
    equity = enterprise + net_cash
    fair = equity / shares
    result = {
        "base_fcf": fcf,
        "pv_5yr_fcf": pv_flows,
        "pv_terminal_value": pv_terminal,
        "enterprise_value": enterprise,
        "net_cash": net_cash,
        "net_debt": -net_cash,
        "diluted_shares": shares,
        "shares_0": shares,
        "fair_value_per_share": fair,
        "growth": growth,
        "terminal_growth": terminal_growth,
        "discount_rate": discount,
        "wacc": discount,
        "years": years,
    }
    if details:
        result.update(details)
    return result


def dcf_relative_growth(base_growth_pct: float) -> dict:
    """Derive Bear/Base/Bull growth paths relative to the base growth."""
    base = min(max(float(base_growth_pct), 5.0), 18.0)
    return {
        "base_growth_pct": base,
        "bear_growth_pct": max(3.0, base - 4.0),
        "bull_growth_pct": min(22.0, base + 4.0),
    }


def calculate_dcf_fair_value(ticker: str, conn=None, mode: str | None = None,
                             db_path: str | Path | None = None) -> dict:
    """Adjusted-FCFF DCF with actual WACC, tax split, lease policy and audit trail."""
    ticker = ticker.upper()
    owns_conn = conn is None
    if conn is None:
        conn = _open(db_path)
    try:
        valuation = _value_stock(conn, ticker, ValuationParams())
        company = _company(conn, ticker)
        model = normalize_capital_model(company["capital_model"] if company else valuation.capital_model)
        selected_mode = mode or ("normalized_3y" if model == "asset_heavy" else "ttm")
        tax = _normalized_tax_profile(conn, ticker, 5)
        normalized = _normalized_adjusted_fcff(conn, ticker, tax, 3)
        ttm = _adjusted_fcff_parts(conn, ticker, "ttm", tax)
        base_parts = normalized if selected_mode == "normalized_3y" else (
            {"value": ttm.get("fcff") if ttm else None,
             "parts": [ttm] if ttm else [], "years": 1,
             "flags": ttm.get("flags", []) if ttm else ["fcff_missing"]}
        )
        base_fcf = _f(base_parts.get("value"))
        if base_fcf is None:
            base_fcf = None

        growth_decimal = valuation.eps_cagr_3y
        if growth_decimal is None:
            growth_decimal = valuation.eps_cagr_5y
        base_growth = min(max((growth_decimal * 100.0) if growth_decimal is not None else 10.0,
                              5.0), 18.0)
        relative_growth = dcf_relative_growth(base_growth)
        base_growth = relative_growth["base_growth_pct"]
        bear_growth = relative_growth["bear_growth_pct"]
        bull_growth = relative_growth["bull_growth_pct"]
        wacc_bundle = _wacc_bundle(conn, ticker, valuation, tax)
        shares_bundle = _shares_zero(conn, ticker, company)
        net_cash = wacc_bundle.get("net_cash")
        shares_0 = shares_bundle.get("shares_0")
        wacc = _f(wacc_bundle.get("wacc"))
        price = valuation.price
        warnings: list[str] = []
        if valuation.ttm_method == "FY_PROXY":
            warnings.append("FY_PROXY")
        if selected_mode == "ttm" and ttm and ttm.get("fcf_method") == "FY_PROXY":
            warnings.append("FCF_FY_PROXY")
        warnings.extend(dcf_wacc_warnings(wacc))

        scenarios = []
        utility_model = model == "utility"
        for name, growth, terminal, offset in (
            ("Bear", bear_growth, 2.0, 1.5),
            ("Base", base_growth, 2.5, 0.0),
            ("Bull", bull_growth, 3.0, -1.5),
        ):
            scenario_wacc = None if wacc is None else wacc + offset / 100.0
            if scenario_wacc is not None and scenario_wacc <= terminal / 100.0:
                scenario_wacc = None
                 
            if utility_model:
                value, reason = None, "MODEL_NOT_MEANINGFUL"
            else:
                value, reason = _fcff_equity_value(
                    base_fcf, net_cash, shares_0, growth / 100.0,
                    terminal / 100.0, scenario_wacc, 5,
                )
            scenarios.append({
                "name": name, "growth_pct": growth,
                "wacc_pct": scenario_wacc * 100.0 if scenario_wacc is not None else None,
                "terminal_pct": terminal, "years": 5,
                "fair_value": value,
                "margin_of_safety_pct": margin_of_safety(value, price),
                "reason": reason,
            })
        base = next(row for row in scenarios if row["name"] == "Base")
        base_wacc = wacc
        warnings.extend(dcf_wacc_warnings(base_wacc))

        details = {
            "wacc": base_wacc,
            "cost_of_equity": wacc_bundle.get("cost_of_equity"),
            "cost_of_debt": wacc_bundle.get("cost_of_debt"),
            "ke": wacc_bundle.get("cost_of_equity"),
            "kd": wacc_bundle.get("cost_of_debt"),
            "tax_wacc": tax.get("tax_wacc"),
            "tax_interest": tax.get("tax_interest"),
            "tax_sbc": tax.get("tax_sbc"),
            "tax_wacc_source": tax.get("tax_wacc_source"),
            "tax_interest_source": tax.get("tax_interest_source"),
            "normalized_etr": tax.get("normalized_etr"),
            "normalized_etr_years": tax.get("normalized_etr_years"),
            "shares_0": shares_0,
            "ending_basic_shares": shares_bundle.get("ending_basic"),
            "diluted_wa_shares": shares_bundle.get("diluted_wa"),
            "shares_source": shares_bundle.get("source"),
            "net_cash": net_cash,
            "market_cap": wacc_bundle.get("market_cap"),
            "debt_current": wacc_bundle.get("debt_current"),
            "debt_prior": wacc_bundle.get("debt_prior"),
            "interest_expense": wacc_bundle.get("interest_expense"),
            "risk_free": wacc_bundle.get("risk_free"),
            "beta": wacc_bundle.get("beta"),
            "erp": wacc_bundle.get("erp"),
            "fx_fcf": (base_parts.get("parts") or [{}])[0].get("fx_fcf") if base_parts.get("parts") else None,
            "fx_balance": wacc_bundle.get("fx_balance"),
            "interest_source": (base_parts.get("parts") or [{}])[0].get("interest_source") if base_parts.get("parts") else None,
            "interest_income_source": (base_parts.get("parts") or [{}])[0].get("interest_income_source") if base_parts.get("parts") else None,
            "capex_scope": (base_parts.get("parts") or [{}])[0].get("capex_scope") if base_parts.get("parts") else None,
            "fcf_method": (base_parts.get("parts") or [{}])[0].get("fcf_method") if base_parts.get("parts") else None,
            "flags": list(dict.fromkeys(
                list(base_parts.get("flags", [])) + list(tax.get("tax_flags", []))
                + list(wacc_bundle.get("flags", [])) + list(shares_bundle.get("flags", []))
                + warnings
            )),
        }
        warnings = list(dict.fromkeys(warnings))
        audit = _dcf_audit_breakdown(
            base_fcf, shares=shares_0,
            growth=base["growth_pct"] / 100.0,
            terminal_growth=base["terminal_pct"] / 100.0,
            discount=base_wacc, years=5, net_cash=net_cash,
            details=details,
            allow_nonpositive=utility_model,
        )
        return {
            "ticker": ticker, "capital_model": model, "mode": selected_mode,
            "ttm_real_fcf": valuation.real_fcf_ttm,
            "normalized_3y_real_fcf": _normalized_real_fcf(conn, ticker, 3),
            "ttm_fcff": ttm.get("fcff") if ttm else None,
            "normalized_3y_fcff": normalized.get("value"),
            "base_fcf": base_fcf,
            "growth_pct": base_growth, "bear_growth_pct": bear_growth,
            "bull_growth_pct": bull_growth,
            "wacc_pct": base_wacc * 100.0 if base_wacc is not None else None,
            "ke_pct": (wacc_bundle.get("cost_of_equity") or 0) * 100.0 if wacc_bundle.get("cost_of_equity") is not None else None,
            "kd_pct": (wacc_bundle.get("cost_of_debt") or 0) * 100.0 if wacc_bundle.get("cost_of_debt") is not None else None,
            "tax_wacc_pct": (tax.get("tax_wacc") or 0) * 100.0,
            "tax_interest_pct": (tax.get("tax_interest") or 0) * 100.0,
            "tax_sbc_pct": (tax.get("tax_sbc") or 0) * 100.0,
            "tax_wacc_source": tax.get("tax_wacc_source"),
            "tax_interest_source": tax.get("tax_interest_source"),
            "shares_0": shares_0, "net_cash": net_cash,
            "scenarios": scenarios, "fair_value": base["fair_value"],
            "audit": audit, "warnings": warnings,
            "ttm_method": valuation.ttm_method,
            "fcf_source": "FY_PROXY" if valuation.ttm_method == "FY_PROXY" else "QUARTERS",
            "source": "Adjusted FCFF (Normalized 3Y)" if selected_mode == "normalized_3y"
                      else "Adjusted FCFF (TTM)",
        }
    finally:
        if owns_conn:
            conn.close()


_PRICE_HISTORY_CACHE: dict[str, dict[str, float]] = {}


def _historical_price_series(conn, ticker: str, allow_network: bool = True) -> dict[str, float]:
    """Load historical closes from price_history if present, else yfinance."""
    ticker = ticker.upper()
    cache_key = ticker
    if cache_key in _PRICE_HISTORY_CACHE:
        return _PRICE_HISTORY_CACHE[cache_key]
    series: dict[str, float] = {}
    tables = {row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    if "price_history" in tables:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(price_history)")]
        date_col = next((col for col in columns
                         if col.lower() in {"price_date", "date", "observation_date"}), None)
        close_col = next((col for col in columns
                          if col.lower() in {"close", "close_price", "close_price_usd",
                                             "adj_close"}), None)
        if date_col and close_col:
            for row in conn.execute(
                f"SELECT {date_col}, {close_col} FROM price_history"
                " WHERE ticker=? ORDER BY 1", (ticker,)
            ):
                if row[1] is not None:
                    series[str(row[0])[:10]] = float(row[1])
    if not series and allow_network and os.environ.get("STOCK_APP_SKIP_PRICE_HISTORY") != "1":
        try:
            import yfinance as yf
            history = yf.Ticker(ticker).history(period="5y", auto_adjust=False)
            for index, row in history.iterrows():
                close = row.get("Close")
                if close is not None and not pd.isna(close):
                    series[str(index.date())[:10]] = float(close)
        except Exception:
            series = {}
    _PRICE_HISTORY_CACHE[cache_key] = series
    return series


def _price_near(series: dict[str, float], period_end: str | None) -> float | None:
    """Last close on/before a date; never fall back to a future quote."""
    if not series or not period_end:
        return None
    target = str(period_end)[:10]
    before = [(date, price) for date, price in series.items() if date <= target]
    if not before:
        return None
    date, price = max(before)
    if abs(int(date[:4]) - int(target[:4])) > 1:
        return None
    return price


def _price_after(series: dict[str, float], target_date: str | None) -> float | None:
    """First close on/after the filing date (next trading day fallback)."""
    if not series or not target_date:
        return None
    target = str(target_date)[:10]
    after = [(date, price) for date, price in series.items() if date >= target]
    if not after:
        return None
    return min(after)[1]


def _fiscal_filed_date(conn, ticker: str, year: int) -> str | None:
    # Prefer the original annual filing for this fiscal period.  A comparative
    # year inside a newer 20-F/10-K carries the newer filing date in canonical
    # rows, which would match the wrong (future) price observation.
    period_end = _fiscal_period_end(conn, ticker, year)
    if period_end:
        row = conn.execute(
            "SELECT MIN(filed_date) FROM sec_filings WHERE ticker=?"
            " AND period_end_date=? AND form_type IN ('10-K','20-F','40-F')"
            " AND filed_date IS NOT NULL",
            (ticker.upper(), period_end),
        ).fetchone()
        if row and row[0]:
            return row[0]
    row = conn.execute(
        "SELECT filed_date FROM canonical_financials WHERE ticker=?"
        " AND statement_type='IS' AND period_type='Y' AND fiscal_year=?"
        " AND filed_date IS NOT NULL ORDER BY period_end_date DESC, filed_date DESC LIMIT 1",
        (ticker.upper(), int(year)),
    ).fetchone()
    return row[0] if row else None


def historical_median_multiples(conn, ticker: str, years: int = 5,
                                allow_network: bool = True) -> dict:
    """Historical median P/E and EV/EBITDA from price + SEC history."""
    ticker = ticker.upper()
    annual = _annual_data(conn, ticker)
    company = _company(conn, ticker)
    ratio = _f(company["adr_ratio"]) if company is not None else 1.0
    ratio = ratio or 1.0
    prices = _historical_price_series(conn, ticker, allow_network=allow_network)
    pe_values = []
    ev_values = []
    for year, row in sorted(annual.items(), reverse=True)[:years]:
        filed_date = _fiscal_filed_date(conn, ticker, year)
        price = _price_after(prices, filed_date)
        eps = row.get("eps_diluted")
        if price and price > 0 and eps is not None and eps > 0:
            # eps_diluted is already per-ADS in canonical data; never divide by adr_ratio again.
            pe = price / eps
            if 10.0 <= pe <= 40.0:
                pe_values.append(pe)
            shares = row.get("shares_diluted_wa")
            if shares is None:
                shares = _latest_fy(conn, ticker, "IS", "shares_diluted_wa")
            if shares and shares > 0:
                market_cap = price * (shares / ratio)
                debt = (row.get("short_term_debt") or 0.0) + (row.get("long_term_debt") or 0.0)
                cash = row.get("cash_and_equivalents")
                op_income = row.get("operating_income")
                da = row.get("depreciation_amortization")
                if cash is not None and op_income is not None and da is not None:
                    ebitda = op_income + da
                    if ebitda > 0:
                        ev = (market_cap + debt - cash) / ebitda
                        if 6.0 <= ev <= 35.0:
                            ev_values.append(ev)
    def median(values):
        if not values:
            return None
        ordered = sorted(values)
        middle = len(ordered) // 2
        return (ordered[middle] if len(ordered) % 2
                else (ordered[middle - 1] + ordered[middle]) / 2.0)
    return {
        "pe_median": median(pe_values),
        "ev_ebitda_median": median(ev_values),
        "pe_count": len(pe_values),
        "ev_ebitda_count": len(ev_values),
        "price_count": len(prices),
    }



def _fiscal_period_end(conn, ticker: str, year: int) -> str | None:
    row = conn.execute(
        "SELECT period_end_date FROM canonical_financials WHERE ticker=?"
        " AND statement_type='IS' AND period_type='Y' AND fiscal_year=?"
        " ORDER BY period_end_date DESC LIMIT 1", (ticker.upper(), year),
    ).fetchone()
    return row[0] if row else None


def calculate_sector_fair_value(ticker: str, conn=None,
                                db_path: str | Path | None = None,
                                allow_network: bool = True) -> dict:
    """Independent sector/relative Fair Value methods; never averages DCF."""
    ticker = ticker.upper()
    owns_conn = conn is None
    if conn is None:
        conn = _open(db_path)
    try:
        valuation = _value_stock(conn, ticker, ValuationParams())
        company = _company(conn, ticker)
        model = normalize_capital_model(company["capital_model"] if company else valuation.capital_model)
        methods = []
        primary = None
        primary_name = None
        if model in {"asset_light", "asset_heavy"}:
            hist = historical_median_multiples(conn, ticker, 5, allow_network=allow_network)
            fallback_ev = 12.0 if model == "asset_light" else 9.5
            ev_multiple = hist["ev_ebitda_median"] or fallback_ev
            pe_multiple = hist["pe_median"] or 18.0
            ev_source = ("Historical median" if hist["ev_ebitda_median"] is not None
                         else "Fallback group multiple")
            pe_source = ("Historical median" if hist["pe_median"] is not None
                         else "Fallback 18x")
            ev_value = ev_ebitda_equity_value(
                valuation.ebitda, ev_multiple, valuation.net_debt, valuation.shares
            )
            pe_value = (valuation.ttm_eps * pe_multiple
                        if valuation.ttm_eps is not None and valuation.ttm_eps > 0 else None)
            methods = [
                {"method": "EV/EBITDA", "fair_value": ev_value,
                 "multiple": ev_multiple, "basis": f"{ev_multiple:.2f}x EBITDA",
                 "multiple_source": ev_source,
                 "history_count": hist["ev_ebitda_count"],
                 "ebitda": valuation.ebitda,
                 "depreciation_amortization": valuation.depreciation_amortization},
                {"method": "Trailing P/E (vs Historical Median)", "fair_value": pe_value,
                 "multiple": pe_multiple, "basis": f"{pe_multiple:.2f}x EPS",
                 "multiple_source": pe_source,
                 "history_count": hist["pe_count"]},
            ]
            primary, primary_name = ev_value or pe_value, "EV/EBITDA"
        elif model in {"bank", "insurance"}:
            coe = float((valuation.group_assumptions or {}).get("cost_of_equity_pct") or 10.0)
            growth = float((valuation.group_assumptions or {}).get("growth_pct") or 2.5)
            pb_ratio = valuation.justified_pb
            pb_value = valuation.justified_pb_value
            if pb_value is None:
                equity = valuation.dcf_assumptions.get("equity")
                bvps = (equity / valuation.shares
                        if equity is not None and valuation.shares else None)
                js = justified_pb_ratio(valuation.roe_pct, coe, growth)
                pb_value = bvps * js if bvps is not None and js is not None else None
                pb_ratio = js
            ddm = valuation.ddm_value
            methods = [
                {"method": "Justified P/B", "fair_value": pb_value,
                 "multiple": pb_ratio, "basis": "BVPS × (ROE−g)/(COE−g)"},
                {"method": "Gordon DDM", "fair_value": ddm,
                 "multiple": None, "basis": "DPS_next / (COE−g)"},
            ]
            primary, primary_name = pb_value or ddm, "Justified P/B"
        elif model == "utility":
            ev_value = ev_ebitda_equity_value(
                valuation.ebitda, 12.0, valuation.net_debt, valuation.shares
            )
            methods = [
                {"method": "Gordon DDM", "fair_value": valuation.ddm_value,
                 "multiple": None, "basis": "DPS_next / (COE−g)"},
                {"method": "EV/EBITDA", "fair_value": ev_value,
                 "multiple": 12.0, "basis": "12x EBITDA",
                 "ebitda": valuation.ebitda,
                 "depreciation_amortization": valuation.depreciation_amortization},
            ]
            primary, primary_name = valuation.ddm_value or ev_value, "Gordon DDM"
        elif model == "reit":
            pffo = p_ffo_equity_value(valuation.ffo_ttm, 15.0, valuation.shares)
            methods = [
                {"method": "P/Proxy-FFO", "fair_value": pffo,
                 "multiple": 15.0, "basis": "15x Proxy FFO"},
                {"method": "Gordon DDM", "fair_value": valuation.ddm_value,
                 "multiple": None, "basis": "DPS_next / (COE−g)"},
            ]
            primary, primary_name = pffo or valuation.ddm_value, "P/Proxy-FFO"
        else:
            ev_value = ev_ebitda_equity_value(
                valuation.ebitda, 12.0, valuation.net_debt, valuation.shares
            )
            pe_value = (valuation.ttm_eps * 18.0
                        if valuation.ttm_eps is not None and valuation.ttm_eps > 0 else None)
            methods = [
                {"method": "EV/EBITDA", "fair_value": ev_value,
                 "multiple": 12.0, "basis": "12x EBITDA",
                 "ebitda": valuation.ebitda,
                 "depreciation_amortization": valuation.depreciation_amortization},
                {"method": "Trailing P/E (vs Historical Median)", "fair_value": pe_value,
                 "multiple": 18.0, "basis": "18x EPS"},
            ]
            primary, primary_name = ev_value or pe_value, "EV/EBITDA"
        return {"ticker": ticker, "capital_model": model,
                "methods": methods, "primary_method": primary_name,
                "fair_value": primary}
    finally:
        if owns_conn:
            conn.close()


def simulate_dcf_scales(fcf: float | None, net_debt: float | None,
                        shares: float | None, price: float | None = None) -> dict:
    """Three standard DCF scenarios plus a 5×5 standard-axis sensitivity matrix."""
    scenarios = []
    for case in DCF_STANDARD_SCENARIOS:
        value, reason = dcf_value_per_share(
            fcf=fcf, net_debt=net_debt, shares=shares,
            growth=case["growth_pct"] / 100.0,
            terminal_growth=case["terminal_pct"] / 100.0,
            discount=case["discount_pct"] / 100.0,
            years=case["years"],
        )
        scenarios.append({
            **case,
            "intrinsic_value": value,
            "margin_of_safety_pct": margin_of_safety(value, price),
            "reason": reason,
        })
    matrix = []
    for discount_pct in DCF_STANDARD_DISCOUNT_AXIS:
        row = []
        for growth_pct in DCF_STANDARD_GROWTH_AXIS:
            value, _reason = dcf_value_per_share(
                fcf=fcf, net_debt=net_debt, shares=shares,
                growth=growth_pct / 100.0,
                terminal_growth=DCF_DEFAULT_TERMINAL,
                discount=discount_pct / 100.0,
                years=DCF_DEFAULT_YEARS,
            )
            row.append(value)
        matrix.append(row)
    return {
        "scenarios": scenarios,
        "growth_axis_pct": list(DCF_STANDARD_GROWTH_AXIS),
        "discount_axis_pct": list(DCF_STANDARD_DISCOUNT_AXIS),
        "matrix": matrix,
    }


def format_graham_comparison(fair_value: float | None,
                             close_price: float | None) -> str:
    """Show upside/downside semantics without ambiguous negative returns."""
    if fair_value is None or close_price is None or close_price <= 0:
        return "N/A"
    pct = (fair_value - close_price) / close_price * 100.0
    if pct >= 0:
        return f"มูลค่าสูงกว่าตลาด +{pct:.1f}% (Upside)"
    return f"มูลค่าต่ำกว่าตลาด -{abs(pct):.1f}% (ตลาดแพงกว่า)"


def simulate_graham_scales(eps: float | None, aaa_yield: float | None,
                           price: float | None = None) -> list[dict]:
    """Six standard Graham growth scales with intrinsic value and MoS."""
    rows = []
    for growth_pct, label in GRAHAM_STANDARD_GROWTH_SCALES:
        value = graham_revised(eps, growth_pct, aaa_yield)
        mos = margin_of_safety(value, price)
        if value is None:
            status = "N/A"
        elif price is None:
            status = "ไม่มีราคาตลาด"
        elif value > price:
            status = "สูงกว่าราคาตลาด"
        else:
            status = "ต่ำกว่าราคาตลาด"
        rows.append({
            "growth_pct": growth_pct,
            "สเกล Growth (g)": f"{growth_pct:.0f}%",
            "คำอธิบายระดับ": label,
            "ตัวคูณ P/E (8.5 + 2g)": 8.5 + 2.0 * growth_pct,
            "Graham Intrinsic Value ($)": value,
            "Margin of Safety (%)": mos,
            "สถานะเทียบราคาตลาด": status,
        })
    return rows


def resolve_buy_zone_anchor(
    dcf_fair_value: float | None,
    sector_fair_value: float | None = None,
    graham_fair_value: float | None = None,
) -> dict:
    """Choose Buy Zone anchor: DCF Base first, then Relative/Graham fallback."""
    dcf = _f(dcf_fair_value)
    if dcf is not None and dcf > 0:
        return {
            "value": dcf,
            "source": "DCF Base Case",
            "fallback": False,
            "badge": None,
        }
    sector = _f(sector_fair_value)
    graham = _f(graham_fair_value)
    candidates = []
    if sector is not None and sector > 0:
        candidates.append(("Sector/Relative", sector))
    if graham is not None and graham > 0:
        candidates.append(("Graham", graham))
    if not candidates:
        return {
            "value": None,
            "source": "N/A",
            "fallback": False,
            "badge": None,
            "components": [],
        }
    value = sum(item[1] for item in candidates) / len(candidates)
    badge = "อ้างอิง Relative/Graham Fair Value"
    return {
        "value": value,
        "source": badge,
        "fallback": True,
        "badge": badge,
        "components": [item[0] for item in candidates],
    }


def build_price_zones(ticker: str | None = None,
                      valuation: StockValuation | dict | None = None,
                      db_path: str | Path | None = None,
                      base_fair_value: float | None = None,
                      base_source: str | None = None) -> dict:
    """Build simple 80%/110% buy-fair-expensive price zones.

    ``valuation`` may be a StockValuation or its dict form. For asset models
    the DCF Base Case is used; financial/utility/REIT models use their primary
    group intrinsic value.
    """
    if valuation is None and isinstance(ticker, (dict, StockValuation)):
        valuation = ticker
        ticker = None
    if valuation is None:
        if ticker is None:
            raise ValueError("ticker or valuation is required")
        valuation = value_stock(ticker, db_path=db_path)
    data = asdict(valuation) if isinstance(valuation, StockValuation) else dict(valuation)
    ticker = ticker or data.get("ticker")
    price = _f(data.get("price"))
    model = normalize_capital_model(data.get("capital_model"))
    assumptions = data.get("dcf_assumptions") or {}
    base_value = None
    if base_fair_value is not None:
        base_value = _f(base_fair_value)
        base_source = base_source or (
            "DCF Base Case" if model in {"asset_light", "asset_heavy", "unclassified"}
            else (data.get("primary_valuation_model") or "Primary Group Model")
        )
    elif model in {"asset_light", "asset_heavy", "unclassified"}:
        try:
            dcf = calculate_dcf_fair_value(ticker, db_path=db_path)
            base_value = _f(dcf.get("fair_value"))
            base_source = "DCF Base Case"
        except Exception:
            fcf = assumptions.get("fcf_ttm") or data.get("effective_fcf_ttm")
            sim = simulate_dcf_scales(
                fcf, assumptions.get("net_debt", data.get("net_debt")),
                assumptions.get("shares", data.get("shares")), price,
            )
            base_value = next(
                (row.get("intrinsic_value") for row in sim["scenarios"]
                 if row.get("name") == "Base Case"), None
            )
            base_source = "DCF Base Case"
    else:
        base_value = _f(data.get("primary_intrinsic_value"))
        base_source = data.get("primary_valuation_model") or "Primary Group Model"

    zones = None
    status = "UNKNOWN"
    label = "ไม่สามารถประเมินโซนราคาได้"
    message = "ไม่สามารถประเมินโซนราคาได้ เพราะไม่มีมูลค่ายุติธรรมหรือราคาปัจจุบัน"
    difference_pct = None
    difference_amount = None
    distance_to_buy_pct = None
    distance_to_buy_amount = None
    if base_value is not None and base_value > 0:
        buy_max = base_value * 0.80
        fair_max = base_value * 1.10
        zones = {
            "buy_zone_max": buy_max,
            "fair_zone_min": buy_max,
            "fair_zone_max": fair_max,
            "expensive_zone_min": fair_max,
            "base_fair_value": base_value,
            "base_source": base_source,
        }
        if price is not None:
            distance_to_buy_amount = price - buy_max
            distance_to_buy_pct = ((price - buy_max) / buy_max * 100.0
                                   if buy_max > 0 else None)
            if price < buy_max:
                status = "BUY"
                difference_amount = base_value - price
                difference_pct = difference_amount / base_value * 100.0
                label = "🟢 อยู่ในโซนราคาถูก"
                message = (f"🟢 อยู่ในโซนราคาถูก (ต่ำกว่ามูลค่าเหมาะสม "
                           f"{difference_pct:,.2f}%)")
            elif price <= fair_max:
                status = "FAIR"
                difference_amount = price - base_value
                difference_pct = difference_amount / base_value * 100.0
                label = "🟡 อยู่ในโซนราคาเหมาะสม"
                message = "🟡 อยู่ในโซนราคาเหมาะสม"
            else:
                status = "EXPENSIVE"
                difference_amount = price - base_value
                difference_pct = difference_amount / base_value * 100.0
                label = "🔴 อยู่ในโซนราคาแพง"
                message = (f"🔴 อยู่ในโซนราคาแพง (สูงกว่ามูลค่าเหมาะสม "
                           f"{difference_pct:,.2f}%)")
    return {
        "ticker": ticker,
        "capital_model": model,
        "close_price": price,
        "base_fair_value": base_value,
        "base_source": base_source,
        "status": status,
        "zone_label": label,
        "message": message,
        "difference_pct": difference_pct,
        "difference_amount": difference_amount,
        "distance_to_buy_pct": distance_to_buy_pct,
        "distance_to_buy_amount": distance_to_buy_amount,
        **(zones or {}),
    }


# ---------------------------------------------------------------------------
# DB access
# ---------------------------------------------------------------------------


def _open(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not path.exists():
        raise FileNotFoundError(f"database not found: {path} (run ingestion first)")
    conn = get_connection(path)
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='companies'"
    ).fetchone()
    if row is None:
        conn.close()
        raise RuntimeError(f"database has no schema: {path}")
    return conn


def _f(value) -> float | None:
    try:
        if value is None:
            return None
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    except (TypeError, ValueError):
        return None


def _company(conn, ticker: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM companies WHERE ticker=?", (ticker.upper(),)).fetchone()


def _latest_market(conn, ticker: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM market_daily WHERE ticker=? ORDER BY price_date DESC LIMIT 1",
        (ticker.upper(),),
    ).fetchone()


def _latest_metric(conn, ticker: str, name: str) -> dict:
    row = conn.execute(
        "SELECT metric_value, status, na_reason, inputs_json FROM fundamental_metrics"
        " WHERE ticker=? AND metric_name=? ORDER BY computed_at DESC, rowid DESC LIMIT 1",
        (ticker.upper(), name),
    ).fetchone()
    if row is None:
        return {"value": None, "status": None, "na_reason": "MISSING", "inputs_json": None}
    return {
        "value": _f(row["metric_value"]),
        "status": row["status"],
        "na_reason": row["na_reason"],
        "inputs_json": row["inputs_json"],
    }


BALANCE_SHEET_SUPPLEMENTAL_ITEMS = (
    "total_equity", "goodwill", "intangible_assets", "intangibles",
    "current_assets", "current_liabilities",
    "operating_lease_liabilities", "operating_lease_liability",
    "operating_lease_liability_current", "operating_lease_liability_noncurrent",
    "ordinary_shares_number",
)


def compute_tangible_book_value(
    total_equity: float | None,
    goodwill: float | None = None,
    intangible_assets: float | None = None,
) -> float | None:
    """Tangible Book Value = Total Equity - Goodwill - Intangible Assets.

    Absent goodwill/intangible assets count as 0 only when total equity is
    present; missing total equity returns None (never fabricates 0).
    """
    equity = _f(total_equity)
    if equity is None:
        return None
    goodwill_value = _f(goodwill) or 0.0
    intangible_value = _f(intangible_assets) or 0.0
    return float(equity - goodwill_value - intangible_value)


def compute_working_capital(
    total_current_assets: float | None,
    total_current_liabilities: float | None,
) -> float | None:
    """Working Capital = Total Current Assets - Total Current Liabilities."""
    assets = _f(total_current_assets)
    liabilities = _f(total_current_liabilities)
    if assets is None or liabilities is None:
        return None
    return float(assets - liabilities)


def compute_balance_sheet_supplementals(conn, ticker: str) -> list[dict]:
    """Compute Balance Sheet supplemental metrics per period from canonical rows.

    Returns rows sorted by period_end_date with:
    tangible_book_value, working_capital, operating_lease_liabilities,
    ordinary_shares_number. Missing base inputs stay None (never fabricated 0).
    """
    ticker = str(ticker or "").upper()
    placeholders = ",".join("?" for _ in BALANCE_SHEET_SUPPLEMENTAL_ITEMS)
    try:
        raw_rows = conn.execute(
            "SELECT period_end_date, fiscal_year, fiscal_period, line_item, value_usd"
            " FROM canonical_financials WHERE ticker=? AND statement_type='BS'"
            " AND period_type='I' AND value_usd IS NOT NULL"
            f" AND line_item IN ({placeholders})"
            " ORDER BY period_end_date",
            (ticker, *BALANCE_SHEET_SUPPLEMENTAL_ITEMS),
        ).fetchall()
    except sqlite3.OperationalError:
        raw_rows = conn.execute(
            "SELECT period_end_date, NULL AS fiscal_year, NULL AS fiscal_period,"
            " line_item, value_usd FROM canonical_financials"
            " WHERE ticker=? AND statement_type='BS' AND period_type='I'"
            " AND value_usd IS NOT NULL"
            f" AND line_item IN ({placeholders})"
            " ORDER BY period_end_date",
            (ticker, *BALANCE_SHEET_SUPPLEMENTAL_ITEMS),
        ).fetchall()
    grouped: dict[str, dict] = {}
    for raw in raw_rows:
        row = dict(raw)
        period_end = str(row.get("period_end_date") or "")[:10]
        if not period_end:
            continue
        bucket = grouped.setdefault(period_end, {
            "period_end_date": period_end,
            "fiscal_year": row.get("fiscal_year"),
            "fiscal_period": row.get("fiscal_period"),
            "values": {},
        })
        if bucket.get("fiscal_year") is None and row.get("fiscal_year") is not None:
            bucket["fiscal_year"] = row.get("fiscal_year")
        if bucket.get("fiscal_period") is None and row.get("fiscal_period") is not None:
            bucket["fiscal_period"] = row.get("fiscal_period")
        bucket["values"][str(row.get("line_item") or "")] = _f(row.get("value_usd"))
    output: list[dict] = []
    for period_end in sorted(grouped):
        bucket = grouped[period_end]
        values = bucket["values"]
        goodwill = values.get("goodwill")
        intangible = values.get("intangible_assets")
        if intangible is None:
            intangible = values.get("intangibles")
        tangible = compute_tangible_book_value(
            values.get("total_equity"), goodwill, intangible
        )
        working_capital = compute_working_capital(
            values.get("current_assets"), values.get("current_liabilities")
        )
        operating_lease = values.get("operating_lease_liabilities")
        if operating_lease is None:
            operating_lease = values.get("operating_lease_liability")
        if operating_lease is None:
            lease_current = values.get("operating_lease_liability_current")
            lease_noncurrent = values.get("operating_lease_liability_noncurrent")
            if lease_current is not None and lease_noncurrent is not None:
                operating_lease = lease_current + lease_noncurrent
        output.append({
            "period_end_date": period_end,
            "fiscal_year": bucket.get("fiscal_year"),
            "fiscal_period": bucket.get("fiscal_period"),
            "tangible_book_value": tangible,
            "working_capital": working_capital,
            "operating_lease_liabilities": operating_lease,
            "ordinary_shares_number": values.get("ordinary_shares_number"),
        })
    return output


compute_balance_sheet_supplemental_metrics = compute_balance_sheet_supplementals

CASH_FLOW_SUPPLEMENTAL_ITEMS = (
    "beginning_cash", "change_in_cash", "net_change_in_cash", "ending_cash",
    "income_tax_paid", "interest_paid", "issuance_of_capital_stock",
    "ocf", "capex", "interest_expense", "income_tax_expense", "pretax_income",
    "cash_and_equivalents",
)


def compute_effective_tax_rate(
    income_tax_expense: float | None,
    pretax_income: float | None,
) -> float | None:
    """Effective tax rate clamped to [0, 1] for negative/unusual tax."""
    tax = _f(income_tax_expense)
    pretax = _f(pretax_income)
    if tax is None or pretax is None or pretax <= 0:
        return None
    rate = tax / pretax
    return float(min(1.0, max(0.0, rate)))


def compute_fcff(
    ocf: float | None,
    interest_expense: float | None = None,
    capex: float | None = None,
    effective_tax_rate: float | None = None,
) -> float | None:
    """Free Cash Flow to Firm = OCF + Interest Expense * (1 - tax rate) - CapEx.

    Effective tax rate is clamped to [0, 1]. Missing interest counts as 0 only
    when OCF and CapEx exist; missing OCF or CapEx returns None.
    """
    ocf_v = _f(ocf)
    capex_v = _f(capex)
    if ocf_v is None or capex_v is None:
        return None
    interest = _f(interest_expense)
    if interest is None:
        interest = 0.0
    rate = _f(effective_tax_rate)
    if rate is None:
        rate = 0.0
    rate = min(1.0, max(0.0, rate))
    return float(ocf_v + interest * (1.0 - rate) - capex_v)


def compute_cash_flow_supplementals(conn, ticker: str) -> list[dict]:
    """Compute Cash Flow supplemental metrics per CF period from canonical rows.

    Duplicate period/filing rows are coalesced: newest filing
    (filed_date/accession_number) wins for each line item, while non-null
    values only present in older filings are retained.
    """
    ticker = str(ticker or "").upper()
    placeholders = ",".join("?" for _ in CASH_FLOW_SUPPLEMENTAL_ITEMS)
    columns = {
        row[1] for row in conn.execute("PRAGMA table_info(canonical_financials)")
    }
    tables = {
        row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    has_filing_id = "filing_id" in columns
    has_filed_date = "filed_date" in columns
    extra_select = [
        "c.filing_id" if has_filing_id else "NULL AS filing_id",
        "c.filed_date" if has_filed_date else "NULL AS filed_date",
        "NULL AS filing_filed_date",
        "NULL AS accession_number",
    ]
    join_sql = ""
    if has_filing_id and "sec_filings" in tables:
        filing_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(sec_filings)")
        }
        if "filing_id" in filing_columns:
            join_sql = " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
            if "filed_date" in filing_columns:
                if has_filed_date:
                    extra_select[2] = (
                        "COALESCE(f.filed_date, c.filed_date)"
                        " AS filing_filed_date"
                    )
                else:
                    extra_select[2] = (
                        "f.filed_date AS filing_filed_date"
                    )
            if "accession_number" in filing_columns:
                extra_select[3] = "f.accession_number"
    query = (
        "SELECT c.period_start_date, c.period_end_date, c.fiscal_year,"
        " c.fiscal_period, c.statement_type, c.line_item, c.period_type,"
        " c.value_usd, " + ", ".join(extra_select) + ""
        " FROM canonical_financials c" + join_sql +
        " WHERE c.ticker=? AND c.value_usd IS NOT NULL"
        " AND ((c.statement_type='CF' AND c.period_type IN ('Q','H','9M','Y'))"
        "   OR (c.statement_type='IS' AND c.period_type IN ('Q','H','9M','Y'))"
        "   OR (c.statement_type='BS' AND c.period_type='I'))"
        f" AND c.line_item IN ({placeholders})"
    )
    try:
        raw_rows = conn.execute(
            query, (ticker, *CASH_FLOW_SUPPLEMENTAL_ITEMS)
        ).fetchall()
    except sqlite3.OperationalError:
        raw_rows = conn.execute(
            "SELECT period_start_date, period_end_date, fiscal_year,"
            " fiscal_period, statement_type, line_item, period_type, value_usd"
            " FROM canonical_financials WHERE ticker=? AND value_usd IS NOT NULL"
            " AND ((statement_type='CF' AND period_type IN ('Q','H','9M','Y'))"
            "   OR (statement_type='IS' AND period_type IN ('Q','H','9M','Y'))"
            "   OR (statement_type='BS' AND period_type='I'))"
            f" AND line_item IN ({placeholders})",
            (ticker, *CASH_FLOW_SUPPLEMENTAL_ITEMS),
        ).fetchall()

    def _sort_key(row: dict) -> tuple:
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

    rows = sorted((dict(raw) for raw in raw_rows), key=_sort_key)
    groups: dict[str, dict[tuple, dict]] = {"CF": {}, "IS": {}}
    bs_cash: dict[str, float] = {}
    for row in rows:
        statement = str(row.get("statement_type") or "")
        item = str(row.get("line_item") or "")
        value = _f(row.get("value_usd"))
        if value is None:
            continue
        period_end = str(row.get("period_end_date") or "")[:10]
        if not period_end:
            continue
        if statement == "BS" and item == "cash_and_equivalents":
            bs_cash[period_end] = value
            continue
        if statement not in ("CF", "IS"):
            continue
        period_type = str(row.get("period_type") or "").upper()
        key = (period_type, period_end)
        bucket = groups[statement].setdefault(key, {
            "period_type": period_type,
            "period_end_date": period_end,
            "period_start_date": None,
            "fiscal_year": None,
            "fiscal_period": None,
            "values": {},
        })
        if row.get("period_start_date"):
            bucket["period_start_date"] = str(row["period_start_date"])[:10]
        if row.get("fiscal_year") is not None:
            try:
                bucket["fiscal_year"] = int(row["fiscal_year"])
            except (TypeError, ValueError):
                pass
        if row.get("fiscal_period"):
            bucket["fiscal_period"] = row["fiscal_period"]
        # Sorted oldest -> newest: latest filing's non-null value wins for
        # the same item, while older-only items remain available (coalesced).
        bucket["values"][item] = value
    bs_dates = sorted(bs_cash)
    output: list[dict] = []
    period_order = {"Y": 1, "Q": 0, "H": 0, "9M": 0}
    for key in sorted(groups["CF"], key=lambda item: (
        item[1], period_order.get(item[0], 0), item[0]
    )):
        group = groups["CF"][key]
        vals = group["values"]
        is_values = (groups["IS"].get(key) or {}).get("values") or {}
        period_end = group["period_end_date"]
        period_start = group.get("period_start_date")
        ending_cash = vals.get("ending_cash")
        beginning_cash = vals.get("beginning_cash")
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
        change = vals.get("change_in_cash")
        if change is None:
            change = vals.get("net_change_in_cash")
        if change is None and beginning_cash is not None and ending_cash is not None:
            change = ending_cash - beginning_cash
        effective_rate = compute_effective_tax_rate(
            is_values.get("income_tax_expense"), is_values.get("pretax_income")
        )
        fcff = compute_fcff(
            ocf=vals.get("ocf"),
            interest_expense=is_values.get("interest_expense"),
            capex=vals.get("capex"),
            effective_tax_rate=effective_rate,
        )
        output.append({
            "period_type": group.get("period_type"),
            "period_end_date": period_end,
            "period_start_date": period_start,
            "fiscal_year": group.get("fiscal_year"),
            "fiscal_period": group.get("fiscal_period"),
            "beginning_cash": beginning_cash,
            "change_in_cash": change,
            "ending_cash": ending_cash,
            "income_tax_paid": vals.get("income_tax_paid"),
            "interest_paid": vals.get("interest_paid"),
            "issuance_of_capital_stock": vals.get("issuance_of_capital_stock"),
            "fcff": fcff,
        })
    return output


compute_cash_flow_supplemental_metrics = compute_cash_flow_supplementals


def _latest_bs(conn, ticker: str, line_item: str) -> float | None:
    row = conn.execute(
        "SELECT value_usd FROM canonical_financials"
        " WHERE ticker=? AND statement_type='BS' AND line_item=? AND period_type='I'"
        " AND value_usd IS NOT NULL ORDER BY period_end_date DESC LIMIT 1",
        (ticker.upper(), line_item),
    ).fetchone()
    return _f(row[0]) if row else None


def _latest_fy(conn, ticker: str, statement_type: str, line_item: str) -> float | None:
    row = conn.execute(
        "SELECT value_usd FROM canonical_financials"
        " WHERE ticker=? AND statement_type=? AND line_item=? AND period_type='Y'"
        " AND value_usd IS NOT NULL ORDER BY period_end_date DESC LIMIT 1",
        (ticker.upper(), statement_type, line_item),
    ).fetchone()
    return _f(row[0]) if row else None


def _latest_macro(conn, series_code: str) -> float | None:
    row = conn.execute(
        "SELECT value FROM macro_rates WHERE series_code=? ORDER BY observation_date DESC LIMIT 1",
        (series_code,),
    ).fetchone()
    return _f(row[0]) if row else None


def _net_debt(conn, ticker: str) -> tuple[float | None, str | None]:
    short_debt = _latest_bs(conn, ticker, "short_term_debt")
    long_debt = _latest_bs(conn, ticker, "long_term_debt")
    cash = _latest_bs(conn, ticker, "cash_and_equivalents")
    if short_debt is None and long_debt is None:
        return None, "DEBT_MISSING"
    if cash is None:
        return None, "CASH_MISSING"
    return (short_debt or 0.0) + (long_debt or 0.0) - cash, None


def _non_adr_share_denominator_override(
    conn, ticker: str, company: sqlite3.Row, market: sqlite3.Row | None,
    market_shares: float,
) -> float | None:
    """Return total-share denominator for non-ADR US multi-class equities.

    Only applies to US 10-K/10-Q filers (not 20-F/40-F/6-K ADR filers such as
    TSM/ASML/NOK, and never to Bank/BDC logic such as JPM/ARCC). When Yahoo's
    market_daily.shares_outstanding reflects one share class and diverges by
    more than 15% from both total diluted shares and market_cap / price, use
    total diluted shares (fallback market_cap / price) for per-share valuation.
    """
    try:
        security_type = str(company["security_type"] or "").strip().upper()
        if security_type != "US":
            return None
        model = normalize_capital_model(str(company["capital_model"] or ""))
        if model in {"bank", "insurance", "reit"}:
            return None
        sic_code = company["sic_code"] if "sic_code" in company.keys() else None
        sic_description = (
            company["sic_description"]
            if "sic_description" in company.keys() else None
        )
        try:
            if is_bdc_company(ticker=ticker, sic_code=sic_code,
                              sic_description=sic_description):
                return None
        except Exception:
            pass
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sec_filings'"
        ).fetchone()
        if table_exists:
            forms = {
                str(row[0] or "").strip().upper()
                for row in conn.execute(
                    "SELECT DISTINCT form_type FROM sec_filings"
                    " WHERE upper(ticker)=?", (ticker.upper(),)
                ).fetchall()
            }
            if any(form.startswith(("20-F", "40-F", "6-K")) for form in forms):
                return None
            if not any(form.startswith(("10-K", "10-Q")) for form in forms):
                return None
        ratio = _f(company["adr_ratio"]) or 1.0
        diluted = _latest_fy(conn, ticker, "IS", "shares_diluted_wa")
        diluted_total = (
            diluted / ratio if diluted is not None and diluted > 0 else None
        )
        price = _f(market["close_price_usd"]) if market is not None else None
        market_cap = _f(market["market_cap_usd"]) if market is not None else None
        market_cap_per_share = (
            market_cap / price
            if market_cap is not None and price is not None
            and market_cap > 0 and price > 0 else None
        )
        references = [
            value for value in (diluted_total, market_cap_per_share)
            if value is not None and value > 0
        ]
        if not references or market_shares <= 0:
            return None
        # Must diverge >15% from every available reference; if either total
        # diluted shares or market_cap/price agrees, this is not a single-class
        # share-count mismatch (e.g. INTC buyback timing, META at -13%).
        for reference in references:
            if abs(market_shares / reference - 1.0) <= 0.15:
                return None
        target = diluted_total or market_cap_per_share
        if target is None or target <= 0:
            return None
        if abs(market_shares - target) / max(market_shares, target) <= 0.15:
            return None
        return target
    except sqlite3.Error:
        return None


def _shares_for_valuation(conn, ticker: str, company: sqlite3.Row, market: sqlite3.Row | None) -> float | None:
    market_shares = _f(market["shares_outstanding"]) if market is not None else None
    if market_shares is not None and market_shares > 0:
        aligned = _non_adr_share_denominator_override(
            conn, ticker, company, market, market_shares
        )
        if aligned is not None:
            return aligned
        return market_shares                       # yfinance = จำนวนหุ้นที่ซื้อขาย (ADS สำหรับ ADR)
    canonical_shares = _latest_bs(conn, ticker, "shares_outstanding")
    ratio = _f(company["adr_ratio"]) or 1.0
    if canonical_shares is not None and canonical_shares > 0:
        return canonical_shares / ratio            # ordinary → ADS
    return None


def _market_cap_shares(conn, ticker: str, company: sqlite3.Row,
                       market: sqlite3.Row | None) -> float | None:
    """Diluted shares (ordinary → ADS via ADR ratio) for market cap only."""
    diluted = _latest_fy(conn, ticker, "IS", "shares_diluted_wa")
    ratio = _f(company["adr_ratio"]) or 1.0
    if diluted is not None and diluted > 0:
        return diluted / ratio
    return _shares_for_valuation(conn, ticker, company, market)


def _annual_data(conn, ticker: str) -> dict[int, dict[str, float]]:
    """Annual line items by fiscal year (IS/CF Y rows, BS period I rows)."""
    rows = conn.execute(
        "SELECT fiscal_year, statement_type, line_item, value_usd, period_end_date,"
        " period_type FROM canonical_financials WHERE ticker=? AND value_usd IS NOT NULL"
        " AND ((statement_type IN ('IS','CF') AND period_type='Y')"
        "      OR (statement_type='BS' AND period_type='I'))",
        (ticker.upper(),),
    ).fetchall()
    best: dict[tuple[int, str], tuple[str, float]] = {}
    for row in rows:
        key = (int(row["fiscal_year"]), row["line_item"])
        if key not in best or row["period_end_date"] > best[key][0]:
            best[key] = (row["period_end_date"], float(row["value_usd"]))
    result: dict[int, dict[str, float]] = {}
    for (year, item), (_, value) in best.items():
        result.setdefault(year, {})[item] = value
    return result


def _split_events_for_ticker(conn, ticker: str):
    from src.canonical import detect_split_events, detect_split_events_from_instants

    instants = conn.execute(
        "SELECT period_end_date, value_usd FROM canonical_financials"
        " WHERE ticker=? AND statement_type='BS' AND line_item='shares_outstanding'"
        " AND period_type='I' AND value_usd IS NOT NULL ORDER BY period_end_date",
        (ticker.upper(),),
    ).fetchall()
    events = detect_split_events_from_instants(
        [(row["period_end_date"], float(row["value_usd"])) for row in instants]
    )
    if events:
        return events
    rows = conn.execute(
        "SELECT fiscal_year, value_usd FROM canonical_financials"
        " WHERE ticker=? AND statement_type='IS' AND line_item='shares_diluted_wa'"
        " AND period_type='Y' AND value_usd IS NOT NULL ORDER BY fiscal_year",
        (ticker.upper(),),
    ).fetchall()
    return detect_split_events([(int(row["fiscal_year"]), float(row["value_usd"]))
                                for row in rows])


def _split_eps_series(conn, ticker: str) -> dict[int, float]:
    from src.canonical import split_factor_for_date, split_factor_for_year

    rows = conn.execute(
        "SELECT fiscal_year, period_end_date, value_usd, quality_flags"
        " FROM canonical_financials WHERE ticker=? AND statement_type='IS'"
        " AND line_item='eps_diluted' AND period_type='Y' AND value_usd IS NOT NULL"
        " ORDER BY fiscal_year",
        (ticker.upper(),),
    ).fetchall()
    # canonicalize() already rebased historical EPS; do not divide twice.
    if any("SPLIT_ADJUSTED" in (row["quality_flags"] or "") for row in rows):
        return {int(row["fiscal_year"]): float(row["value_usd"]) for row in rows}
    events = _split_events_for_ticker(conn, ticker)
    result = {}
    for row in rows:
        year = int(row["fiscal_year"])
        if events and events[0].event_date is not None:
            factor = split_factor_for_date(events, row["period_end_date"])
        else:
            factor = split_factor_for_year(events, year)
        result[year] = float(row["value_usd"]) / factor
    return result


def _rolling_ttm_value(conn, ticker: str, statement_type: str,
                       line_item: str) -> float | None:
    rows = conn.execute(
        "SELECT value_usd, period_start_date, period_end_date FROM canonical_financials"
        " WHERE ticker=? AND statement_type=? AND line_item=? AND period_type='Q'"
        " AND value_usd IS NOT NULL ORDER BY period_end_date DESC LIMIT 4",
        (ticker.upper(), statement_type, line_item),
    ).fetchall()
    if len(rows) != 4:
        return None
    ordered = list(reversed(rows))
    for previous, current in zip(ordered, ordered[1:]):
        if previous["period_end_date"] is None or current["period_start_date"] is None:
            return None
        gap = (date.fromisoformat(current["period_start_date"])
               - date.fromisoformat(previous["period_end_date"])).days
        if not (1 <= gap <= 10):
            return None
    return sum(float(row["value_usd"]) for row in ordered)


def _ttm_line(conn, ticker: str, statement_type: str, line_item: str) -> float | None:
    """TTM if four contiguous quarters exist; otherwise latest FY."""
    value = _rolling_ttm_value(conn, ticker, statement_type, line_item)
    if value is not None:
        return value
    return _latest_fy(conn, ticker, statement_type, line_item)


def _latest_bs_pair(conn, ticker: str, line_item: str) -> tuple[float | None, float | None]:
    rows = conn.execute(
        "SELECT value_usd FROM canonical_financials"
        " WHERE ticker=? AND statement_type='BS' AND line_item=? AND period_type='I'"
        " AND value_usd IS NOT NULL ORDER BY period_end_date DESC LIMIT 2",
        (ticker.upper(), line_item),
    ).fetchall()
    current = float(rows[0]["value_usd"]) if rows else None
    prior = float(rows[1]["value_usd"]) if len(rows) > 1 else None
    return current, prior


def _cagr_from_series(series: dict[int, float], years: int) -> float | None:
    if not series:
        return None
    latest_year = max(series)
    start_year = latest_year - years
    if start_year not in series:
        return None
    start = series[start_year]
    end = series[latest_year]
    if start <= 0 or end <= 0:
        return None
    return (end / start) ** (1.0 / years) - 1.0


def compute_roiic(nopat_end: float | None, nopat_start: float | None,
                  invested_end: float | None, invested_start: float | None) -> float | None:
    if any(value is None for value in (nopat_end, nopat_start, invested_end, invested_start)):
        return None
    delta_ic = invested_end - invested_start
    if delta_ic <= 0:
        return None
    return (nopat_end - nopat_start) / delta_ic * 100.0


def _roiic_values(annual: dict[int, dict[str, float]]) -> tuple[float | None, float | None]:
    def nopat(year):
        values = annual.get(year, {})
        op = values.get("operating_income")
        tax = values.get("income_tax_expense")
        pretax = values.get("pretax_income")
        if op is None or tax is None or pretax is None or pretax <= 0:
            return None
        return op * (1.0 - tax / pretax)

    def invested(year):
        values = annual.get(year, {})
        short = values.get("short_term_debt")
        long = values.get("long_term_debt")
        equity = values.get("total_equity")
        cash = values.get("cash_and_equivalents")
        if equity is None or cash is None or (short is None and long is None):
            return None
        return (short or 0.0) + (long or 0.0) + equity - cash

    if not annual:
        return None, None
    results = []
    for n in (3, 5):
        result = None
        for latest in sorted(annual, reverse=True):
            start = latest - n
            if start not in annual:
                continue
            latest_nopat, start_nopat = nopat(latest), nopat(start)
            latest_ic, start_ic = invested(latest), invested(start)
            if None in (latest_nopat, start_nopat, latest_ic, start_ic):
                continue
            result = compute_roiic(latest_nopat, start_nopat, latest_ic, start_ic)
            break
        results.append(result)
    return results[0], results[1]


def _ccc_values(annual: dict[int, dict[str, float]],
                capital_model: str) -> tuple[float | None, float | None, float | None, float | None]:
    if normalize_capital_model(capital_model) not in CCC_MODELS or not annual:
        return None, None, None, None
    candidates = [
        year for year in sorted(annual, reverse=True)
        if annual[year].get("revenue") and annual[year].get("accounts_receivable") is not None
        and annual[year].get("accounts_payable") is not None
    ]
    if not candidates:
        return None, None, None, None
    latest = candidates[0]
    prior = latest - 1
    values = annual[latest]
    revenue = values.get("revenue")
    cogs = values.get("cost_of_revenue")
    if not revenue or revenue <= 0:
        return None, None, None, None

    def average(item: str) -> float | None:
        current = values.get(item)
        previous = annual.get(prior, {}).get(item)
        if current is None:
            return None
        if previous is None:
            return current
        return (current + previous) / 2.0

    ar = average("accounts_receivable")
    inventory = average("inventory")
    ap = average("accounts_payable")
    dso = ar / revenue * 365.0 if ar is not None else None
    if inventory is None:
        dio = 0.0 if ar is not None and ap is not None else None
    elif cogs is not None and cogs > 0:
        dio = inventory / cogs * 365.0
    else:
        dio = None
    dpo = ap / cogs * 365.0 if ap is not None and cogs is not None and cogs > 0 else None
    ccc = (dio + dso - dpo
           if dso is not None and dio is not None and dpo is not None else None)
    return dso, dio, dpo, ccc


def _period_label(fiscal_year: int | None, fiscal_period: str | None) -> str:
    if fiscal_period == "FY" or not fiscal_period:
        return f"FY{fiscal_year}" if fiscal_year else "FY?"
    if fiscal_period.startswith("Q") or fiscal_period.startswith("H"):
        return f"{fiscal_period}/{fiscal_year}" if fiscal_year else fiscal_period
    return f"{fiscal_period}/{fiscal_year}" if fiscal_year else fiscal_period


def _metric_reference(conn, ticker: str, metric_name: str, line_item: str) -> str | None:
    """สร้างข้อความอ้างอิง เช่น 'อิง FY2025 · 20-F' หรือ 'อิง Q3/2026 · 6-K*'"""
    metric = _latest_metric(conn, ticker, metric_name)
    if not metric.get("inputs_json"):
        return None
    try:
        payload = json.loads(metric["inputs_json"])
    except (TypeError, ValueError):
        return None
    anchor = payload.get("ttm_period_end")
    method = payload.get("ttm_method")
    row = None
    if method == "QUARTERS" and anchor:
        row = conn.execute(
            "SELECT c.fiscal_year, c.fiscal_period, c.quality_flags, f.form_type"
            " FROM canonical_financials c LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
            " WHERE c.ticker=? AND c.line_item=? AND c.period_end_date=? AND c.period_type='Q'"
            " ORDER BY CASE WHEN f.form_type='6-K' THEN 0 ELSE 1 END LIMIT 1",
            (ticker.upper(), line_item, anchor),
        ).fetchone()
    if row is None:
        # metric บางตัว (เช่น EPS/FCF ของ TSM) ไม่มีงวด Q → ใช้ FY row ล่าสุดของ line item นั้น
        row = conn.execute(
            "SELECT c.fiscal_year, c.fiscal_period, c.quality_flags, f.form_type"
            " FROM canonical_financials c LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
            " WHERE c.ticker=? AND c.line_item=? AND c.period_type='Y'"
            " ORDER BY c.period_end_date DESC,"
            " CASE WHEN f.form_type='6-K' THEN 1 ELSE 0 END LIMIT 1",
            (ticker.upper(), line_item),
        ).fetchone()
    if row is None:
        return None
    label = _period_label(row["fiscal_year"], row["fiscal_period"])
    form = row["form_type"] or "?"
    star = "*" if row["quality_flags"] and "6K_HTML_UNAUDITED" in row["quality_flags"] else ""
    return f"อิง {label} · {form}{star}"


_SEGMENT_CANONICAL_PERIOD = {
    "FY": "Y", "Y": "Y",
    "Q1": "Q", "Q2": "Q", "Q3": "Q", "Q4": "Q", "Q": "Q",
    "H1": "H", "H2": "H", "H": "H",
}


def _segment_flow_fx_map(conn, ticker: str) -> tuple[str | None, dict[tuple, float]]:
    """Return reporting currency and period-average FX from canonical flow rows.

    Keys are (period_end_date, canonical_period_type, fiscal_year). For USD
    reporters no map is needed because fx_to_usd is always 1.0. For non-USD
    reporters a missing key stays missing; callers must return None (never 1.0).
    """
    company = conn.execute(
        "SELECT reporting_currency FROM companies WHERE ticker=?", (ticker,)
    ).fetchone()
    reporting_currency = (
        str(company["reporting_currency"]).upper()
        if company is not None and company["reporting_currency"]
        else None
    )
    if reporting_currency == "USD":
        return reporting_currency, {}
    rows = conn.execute(
        "SELECT period_end_date, period_type, fiscal_year, fx_to_usd"
        " FROM canonical_financials"
        " WHERE ticker=? AND statement_type IN ('IS','CF')"
        " AND period_type IN ('Y','Q','H')"
        " AND fx_to_usd IS NOT NULL AND fx_to_usd > 0"
        " AND value_usd IS NOT NULL"
        " ORDER BY CASE WHEN statement_type='IS' AND line_item='revenue' THEN 0"
        "               WHEN statement_type='CF' AND line_item='ocf' THEN 1 ELSE 2 END,"
        " period_end_date DESC",
        (ticker,),
    ).fetchall()
    fx_map: dict[tuple, float] = {}
    for row in rows:
        fiscal_year = row["fiscal_year"]
        try:
            fiscal_year = int(fiscal_year) if fiscal_year is not None else None
        except (TypeError, ValueError):
            fiscal_year = None
        key = (
            str(row["period_end_date"])[:10],
            str(row["period_type"]).upper(),
            fiscal_year,
        )
        fx_map.setdefault(key, float(row["fx_to_usd"]))
    return reporting_currency, fx_map


def compute_segment_analysis(conn, ticker: str) -> dict:
    """Analyze SEC revenue segments, shares, YoY, 3Y CAGR and margins.

    The function only uses ``revenue_segments`` rows plus period-average FX
    metadata from canonical_financials flow rows. Missing local values stay
    ``None``; missing FX stays ``None`` (never fallback to 1.0 for non-USD).
    """
    ticker = ticker.upper()
    reporting_currency, flow_fx = _segment_flow_fx_map(conn, ticker)
    raw_rows = conn.execute(
        "SELECT fiscal_year, period_end, period_type, dimension_type, segment_name,"
        " revenue, cost_of_revenue, operating_income, segment_da, source_tag"
        " FROM revenue_segments WHERE ticker=? ORDER BY period_end, dimension_type, segment_name",
        (ticker,),
    ).fetchall()
    rows = [dict(row) for row in raw_rows]
    if not rows:
        return {
            "ticker": ticker, "rows": [], "periods": [], "annual_periods": [],
            "latest_period": None, "geography": [], "dimensions": [],
            "latest_fy": {}, "revenue_mix": {}, "adjustments_eliminations": [],
            "segment_orders": {}, "geographic_mix": [],
        }
    # Normalize/deduplicate geographical rows in case legacy rows still contain
    # aliases (US, Sg, CN, ...) or mixed broad-region + country-level detail.
    normalized_geo: dict[tuple, dict] = {}
    geo_levels: dict[tuple, str] = {}
    other_rows: list[dict] = []
    for row in rows:
        if row.get("dimension_type") != "GEOGRAPHY":
            other_rows.append(row)
            continue
        normalized_name = normalize_geography_member(row.get("segment_name"))
        if not normalized_name:
            continue
        row["segment_name"] = normalized_name
        key = (
            row.get("period_end"), row.get("period_type"),
            row.get("dimension_type"), normalized_name,
        )
        existing = normalized_geo.get(key)
        if existing is None:
            normalized_geo[key] = row
        else:
            for field in ("revenue", "cost_of_revenue", "operating_income", "segment_da"):
                if row.get(field) is not None:
                    existing[field] = row[field]
            if row.get("source_tag"):
                existing["source_tag"] = row["source_tag"]
        geo_levels[key] = geography_member_level(normalized_name)
    country_geo_periods = {
        (key[0], key[1]) for key, level in geo_levels.items()
        if level == "country" and normalized_geo[key].get("revenue") is not None
    }
    rows = other_rows + [
        row for key, row in normalized_geo.items()
        if not (geo_levels.get(key) == "region"
                and (key[0], key[1]) in country_geo_periods)
    ]
    rows.sort(key=lambda row: (
        str(row.get("period_end") or ""), str(row.get("dimension_type") or ""),
        str(row.get("segment_name") or ""),
    ))
    # share of revenue within each period/dimension
    totals: dict[tuple, float] = {}
    for row in rows:
        key = (row["period_end"], row["period_type"], row["dimension_type"])
        if row["revenue"] is not None:
            totals[key] = totals.get(key, 0.0) + float(row["revenue"])
    lookup: dict[tuple, dict] = {}
    for row in rows:
        key = (row["dimension_type"], row["segment_name"], row["period_type"],
               int(row["fiscal_year"]) if row["fiscal_year"] is not None else None)
        lookup[key] = row

    def compare(row: dict, years_back: int) -> float | None:
        year = row.get("fiscal_year")
        if year is None:
            return None
        prior = lookup.get((row["dimension_type"], row["segment_name"],
                            row["period_type"], int(year) - years_back))
        if prior is None or prior.get("revenue") is None or row.get("revenue") is None:
            return None
        start, end = float(prior["revenue"]), float(row["revenue"])
        if years_back == 1:
            return (end / start - 1.0) * 100.0 if start > 0 else None
        if start <= 0 or end <= 0:
            return None
        return ((end / start) ** (1.0 / years_back) - 1.0) * 100.0

    output = []
    for row in rows:
        revenue = _f(row["revenue"])
        period_key = (row["period_end"], row["period_type"], row["dimension_type"])
        total = totals.get(period_key)
        cost = _f(row["cost_of_revenue"])
        operating = _f(row["operating_income"])
        da = _f(row["segment_da"])
        if reporting_currency == "USD":
            fx_to_usd = 1.0
        elif reporting_currency is None:
            fx_to_usd = None
        else:
            fiscal_year = row.get("fiscal_year")
            try:
                fiscal_year = int(fiscal_year) if fiscal_year is not None else None
            except (TypeError, ValueError):
                fiscal_year = None
            canonical_period = _SEGMENT_CANONICAL_PERIOD.get(
                str(row.get("period_type") or "").upper()
            )
            fx_to_usd = flow_fx.get((
                str(row.get("period_end") or "")[:10],
                canonical_period,
                fiscal_year,
            ))
        ebitda = (operating + da
                  if operating is not None and da is not None else None)

        def _to_usd(value, fx=fx_to_usd):
            if fx is None:
                return None
            return convert_amount_usd(value, fx)

        output.append({
            **row,
            "revenue": revenue,
            "cost_of_revenue": cost,
            "operating_income": operating,
            "segment_da": da,
            "fx_to_usd": fx_to_usd,
            "revenue_usd": _to_usd(revenue),
            "cost_of_revenue_usd": _to_usd(cost),
            "operating_income_usd": _to_usd(operating),
            "segment_da_usd": _to_usd(da),
            "share_pct": (revenue / total * 100.0
                          if revenue is not None and total and total > 0 else None),
            "yoy_pct": compare(row, 1),
            "cagr_3y_pct": compare(row, 3),
            "gross_margin_pct": ((revenue - cost) / revenue * 100.0
                                 if revenue is not None and cost is not None and revenue > 0 else None),
            "operating_margin_pct": (operating / revenue * 100.0
                                     if revenue is not None and operating is not None and revenue > 0 else None),
            "segment_ebitda": ebitda,
            "segment_ebitda_usd": _to_usd(ebitda),
            "pie_share_pct": None,
        })
    periods = sorted({row["period_end"] for row in output})
    annual_periods = sorted({row["period_end"] for row in output if row["period_type"] == "FY"})
    quarter_periods = sorted({row["period_end"] for row in output if row["period_type"].startswith("Q")})
    geography = [row for row in output if row["dimension_type"] == "GEOGRAPHY"]
    latest_fy: dict[str, str] = {}
    revenue_mix: dict[str, dict] = {}
    adjustments: list[dict] = []
    segment_orders: dict[str, list[str]] = {}
    for dimension in sorted({row["dimension_type"] for row in output}):
        fy_rows = [row for row in output
                   if row["dimension_type"] == dimension
                   and row["period_type"] == "FY"]
        if not fy_rows:
            continue
        latest = max(row["period_end"] for row in fy_rows)
        latest_fy[dimension] = latest
        current = [row for row in fy_rows if row["period_end"] == latest]
        # Highest latest-FY revenue first; missing values always at the end.
        ordered_current = sorted(
            current,
            key=lambda row: (
                row.get("revenue") is None,
                -(float(row.get("revenue") or 0)),
                str(row.get("segment_name") or ""),
            ),
        )
        segment_orders[dimension] = [row["segment_name"] for row in ordered_current]
        active = []
        for row in current:
            revenue = row.get("revenue")
            name = (row.get("segment_name") or "").lower()
            is_summary = any(token in name for token in
                             ("total", "reportable", "consolidat", "eliminat"))
            if revenue is not None and revenue > 0 and not is_summary:
                active.append(row)
            else:
                reason = ("SUMMARY_ROW" if is_summary else
                          "NEGATIVE_REVENUE" if revenue is not None and revenue < 0 else
                          "ZERO_OR_MISSING_REVENUE")
                adjustment = {
                    "dimension_type": dimension,
                    "segment_name": row.get("segment_name"),
                    "revenue": revenue,
                    "period_end": latest,
                    "reason": reason,
                }
                adjustments.append(adjustment)
        active = sorted(
            active,
            key=lambda row: (
                row.get("revenue") is None,
                -(float(row.get("revenue") or 0)),
                str(row.get("segment_name") or ""),
            ),
        )
        pie_total = sum(float(row["revenue"]) for row in active
                        if row.get("revenue") is not None and row["revenue"] > 0)
        for row in active:
            row["pie_share_pct"] = (
                float(row["revenue"]) / pie_total * 100.0 if pie_total > 0 else None
            )
        revenue_mix[dimension] = {
            "period_end": latest,
            "rows": active,
            "pie_total": pie_total,
            "adjustments_eliminations": [
                item for item in adjustments
                if item["dimension_type"] == dimension
            ],
        }
    return {
        "ticker": ticker,
        "rows": output,
        "periods": periods,
        "annual_periods": annual_periods,
        "latest_period": quarter_periods[-1] if quarter_periods else (periods[-1] if periods else None),
        "geography": geography,
        "geographic_mix": sort_geographic_rows([
            row for row in geography
            if row.get("period_end") == latest_fy.get("GEOGRAPHY")
        ]),
        "dimensions": sorted({row["dimension_type"] for row in output}),
        "latest_fy": latest_fy,
        "latest_fy_date": max(latest_fy.values()) if latest_fy else None,
        "latest_fy_rows": [row for part in revenue_mix.values() for row in part["rows"]],
        "pie_rows": [row for part in revenue_mix.values() for row in part["rows"]],
        "revenue_mix": revenue_mix,
        "adjustments_eliminations": adjustments,
        "segment_orders": segment_orders,
    }


def compute_geographical_revenue(conn, ticker: str, years: int = 5) -> dict:
    """Annual geographical revenue breakdown (USD Millions, mix, YoY).

    Uses the same positive-active / elimination handling as
    ``compute_segment_analysis`` for Product/Service and Business Segments.
    Missing values stay ``None`` (displayed as N/A), never fabricated as 0.
    """
    ticker = str(ticker or "").upper()
    analysis = compute_segment_analysis(conn, ticker)
    geo_rows = [
        row for row in analysis.get("rows", [])
        if row.get("dimension_type") == "GEOGRAPHY"
        and row.get("period_type") == "FY"
    ]
    if not geo_rows:
        return {
            "has_data": False, "ticker": ticker, "periods": [],
            "latest_period": None, "regions": [], "rows": [],
            "values_usd_millions": pd.DataFrame(),
            "adjustments_eliminations": [],
        }
    periods_all = sorted({str(row["period_end"]) for row in geo_rows})
    selected_periods = periods_all[-int(years):] if years else periods_all
    selected_set = set(selected_periods)
    selected_rows = [
        row for row in geo_rows if str(row.get("period_end")) in selected_set
    ]

    def _is_summary_name(name: str) -> bool:
        lowered = str(name or "").lower()
        return any(token in lowered for token in
                   ("total", "reportable", "consolidat", "eliminat"))

    totals_by_period: dict[str, float] = {}
    by_region: dict[str, dict[str, float | None]] = {}
    by_region_year: dict[tuple[str, int | None], dict] = {}
    adjustments: list[dict] = []
    for row in selected_rows:
        period = str(row.get("period_end"))
        name = str(row.get("segment_name") or "")
        usd = _f(row.get("revenue_usd"))
        if usd is None:
            continue
        try:
            fy = int(row["fiscal_year"]) if row.get("fiscal_year") is not None else None
        except (TypeError, ValueError):
            fy = None
        if _is_summary_name(name) or usd <= 0:
            adjustments.append({
                "segment_name": name,
                "period_end": period,
                "revenue": usd,
                "reason": "SUMMARY_ROW" if _is_summary_name(name) else
                          "NEGATIVE_REVENUE" if usd < 0 else "ZERO_OR_MISSING_REVENUE",
            })
            continue
        totals_by_period[period] = totals_by_period.get(period, 0.0) + usd
        by_region.setdefault(name, {})[period] = usd
        if fy is not None:
            by_region_year[(name, fy)] = row
    if not by_region or not selected_periods:
        return {
            "has_data": False, "ticker": ticker, "periods": selected_periods,
            "latest_period": selected_periods[-1] if selected_periods else None,
            "regions": [], "rows": [],
            "values_usd_millions": pd.DataFrame(),
            "adjustments_eliminations": adjustments,
        }
    latest_period = selected_periods[-1]
    latest_fy_values = [
        int(row["fiscal_year"]) for row in selected_rows
        if str(row.get("period_end")) == latest_period
        and row.get("fiscal_year") is not None
    ]
    latest_fy = max(latest_fy_values) if latest_fy_values else None

    def _region_sort_key(name: str):
        lowered = name.lower()
        is_other = any(token in lowered for token in
                       ("other", "unallocated", "elimination", "consolidat"))
        latest_value = by_region.get(name, {}).get(latest_period)
        return (
            is_other,
            latest_value is None,
            -(float(latest_value) if latest_value is not None else 0.0),
            lowered,
        )

    region_names = [
        name for name, values in by_region.items()
        if any(value is not None and value > 0 for value in values.values())
    ]
    region_names.sort(key=_region_sort_key)
    total_latest = totals_by_period.get(latest_period)
    rows_out: list[dict] = []
    for name in region_names:
        values_by_period: dict[str, float | None] = {}
        for period in selected_periods:
            value = by_region[name].get(period)
            values_by_period[period] = value / 1_000_000.0 if value is not None else None
        latest_usd = by_region[name].get(latest_period)
        latest_millions = latest_usd / 1_000_000.0 if latest_usd is not None else None
        latest_share = (
            latest_usd / total_latest * 100.0
            if latest_usd is not None and total_latest not in (None, 0) else None
        )
        prior_usd = None
        if latest_fy is not None:
            prior_row = by_region_year.get((name, latest_fy - 1))
            if prior_row is not None:
                prior_usd = _f(prior_row.get("revenue_usd"))
        yoy_pct = (
            (latest_usd / prior_usd - 1.0) * 100.0
            if latest_usd is not None and prior_usd not in (None, 0) else None
        )
        rows_out.append({
            "segment_name": name,
            "region": name,
            "values_usd_millions": values_by_period,
            "latest_revenue_usd_millions": latest_millions,
            "latest_share_pct": latest_share,
            "yoy_pct": yoy_pct,
        })
    values_frame = pd.DataFrame.from_dict({
        name: {
            period: (by_region[name].get(period) / 1_000_000.0
                     if by_region[name].get(period) is not None else None)
            for period in selected_periods
        }
        for name in region_names
    }, orient="index", columns=selected_periods).T
    values_frame.index.name = "period_end"
    return {
        "has_data": bool(rows_out),
        "ticker": ticker,
        "periods": selected_periods,
        "latest_period": latest_period,
        "regions": region_names,
        "rows": rows_out,
        "values_usd_millions": values_frame,
        "adjustments_eliminations": adjustments,
    }


compute_geographic_revenue = compute_geographical_revenue


def compute_segment_operating_margin(conn, ticker: str, years: int = 5) -> dict:
    """Historical annual Segment Operating Income & Operating Margin (%).

    Segment Operating Income is reported in USD Millions; Operating Margin is
    ``Operating Income / Segment Revenue * 100``. Either value is ``None``
    (N/A in UI) whenever segment operating income or segment revenue is
    missing/zero. Corporate/unallocated/elimination/summary rows are excluded
    from operating segments and reported separately in adjustments.
    """
    ticker = str(ticker or "").upper()
    analysis = compute_segment_analysis(conn, ticker)
    segment_rows = [
        row for row in analysis.get("rows", [])
        if row.get("dimension_type") == "SEGMENT"
        and row.get("period_type") == "FY"
    ]
    if not segment_rows:
        return {
            "has_data": False, "ticker": ticker, "periods": [],
            "latest_period": None, "segments": [], "rows": [],
            "values_operating_income": pd.DataFrame(),
            "values_operating_margin": pd.DataFrame(),
            "adjustments_eliminations": [],
        }
    periods_all = sorted({str(row["period_end"]) for row in segment_rows})
    selected_periods = periods_all[-int(years):] if years else periods_all
    selected_set = set(selected_periods)
    selected_rows = [
        row for row in segment_rows if str(row.get("period_end")) in selected_set
    ]

    data_by_segment_period: dict[tuple[str, str], dict] = {}
    adjustments: list[dict] = []
    for row in selected_rows:
        period = str(row.get("period_end"))
        name = str(row.get("segment_name") or "").strip()
        if not name:
            continue
        if is_non_operating_segment_name(name):
            adjustments.append({
                "segment_name": name,
                "period_end": period,
                "revenue": _f(row.get("revenue")),
                "operating_income": _f(row.get("operating_income")),
                "reason": "CORPORATE_UNALLOCATED_OR_ELIMINATION",
            })
            continue
        revenue = _f(row.get("revenue"))
        operating_income = _f(row.get("operating_income"))
        if revenue is None and operating_income is None:
            continue
        data_by_segment_period[(name, period)] = {
            "row": row,
            "revenue": revenue,
            "operating_income": operating_income,
            "operating_income_usd": _f(row.get("operating_income_usd")),
            "revenue_usd": _f(row.get("revenue_usd")),
            "margin_pct": (
                operating_income / revenue * 100.0
                if revenue is not None and revenue != 0
                and operating_income is not None and operating_income != 0
                else None
            ),
        }
    # Keep segment order consistent with Section 3 revenue charts so colors
    # and legend order match exactly.
    ordered_candidates = list(
        analysis.get("segment_orders", {}).get("SEGMENT", [])
    )
    seen: list[str] = []
    for name in ordered_candidates:
        if (any(key[0] == name for key in data_by_segment_period)
                and not is_non_operating_segment_name(name)
                and name not in seen):
            seen.append(name)
    extra_names = sorted({
        key[0] for key in data_by_segment_period if key[0] not in seen
    })
    segments = seen + extra_names
    has_operating_income_data = any(
        value.get("operating_income") is not None
        for value in data_by_segment_period.values()
    )
    if not segments or not has_operating_income_data:
        return {
            "has_data": False, "ticker": ticker, "periods": selected_periods,
            "latest_period": selected_periods[-1] if selected_periods else None,
            "segments": segments, "rows": [],
            "values_operating_income": pd.DataFrame(),
            "values_operating_margin": pd.DataFrame(),
            "adjustments_eliminations": adjustments,
        }
    latest_period = selected_periods[-1]
    rows_out: list[dict] = []
    for name in segments:
        oi_by_period: dict[str, float | None] = {}
        margin_by_period: dict[str, float | None] = {}
        for period in selected_periods:
            entry = data_by_segment_period.get((name, period), {})
            oi_usd = entry.get("operating_income_usd")
            oi_by_period[period] = oi_usd / 1_000_000.0 if oi_usd is not None else None
            margin_by_period[period] = entry.get("margin_pct")
        rows_out.append({
            "segment_name": name,
            "values_operating_income_usd_millions": oi_by_period,
            "values_operating_margin_pct": margin_by_period,
            "latest_operating_income_usd_millions": oi_by_period.get(latest_period),
            "latest_operating_margin_pct": margin_by_period.get(latest_period),
        })
    oi_frame = pd.DataFrame.from_dict({
        name: {
            period: (data_by_segment_period.get((name, period), {})
                     .get("operating_income_usd") or 0.0) / 1_000_000.0
            if data_by_segment_period.get((name, period), {}).get(
                "operating_income_usd") is not None else None
            for period in selected_periods
        }
        for name in segments
    }, orient="index", columns=selected_periods).T
    margin_frame = pd.DataFrame.from_dict({
        name: {
            period: data_by_segment_period.get((name, period), {}).get("margin_pct")
            for period in selected_periods
        }
        for name in segments
    }, orient="index", columns=selected_periods).T
    oi_frame.index.name = "period_end"
    margin_frame.index.name = "period_end"
    return {
        "has_data": True,
        "ticker": ticker,
        "periods": selected_periods,
        "latest_period": latest_period,
        "segments": segments,
        "rows": rows_out,
        "values_operating_income": oi_frame,
        "values_operating_margin": margin_frame,
        "adjustments_eliminations": adjustments,
    }


compute_segment_operating_income = compute_segment_operating_margin


GEO_COUNTRY_ISO3 = {
    "united states": "USA", "united states of america": "USA", "us": "USA",
    "usa": "USA", "u.s.": "USA", "u.s.a.": "USA",
    "china": "CHN", "greater china": "CHN", "china including hong kong": "CHN",
    "taiwan": "TWN", "japan": "JPN", "south korea": "KOR", "korea": "KOR",
    "united kingdom": "GBR", "uk": "GBR", "great britain": "GBR",
    "germany": "DEU", "france": "FRA", "netherlands": "NLD",
    "singapore": "SGP", "india": "IND", "canada": "CAN", "ireland": "IRL",
    "brazil": "BRA", "australia": "AUS", "mexico": "MEX",
    "hong kong": "HKG", "israel": "ISR", "switzerland": "CHE",
    "sweden": "SWE", "italy": "ITA", "spain": "ESP", "belgium": "BEL",
    "austria": "AUT", "new zealand": "NZL", "malaysia": "MYS",
    "thailand": "THA", "indonesia": "IDN", "vietnam": "VNM",
    "philippines": "PHL", "south africa": "ZAF", "egypt": "EGY",
    "nigeria": "NGA", "saudi arabia": "SAU", "united arab emirates": "ARE",
    "finland": "FIN", "fi": "FIN", "in": "IND", "sg": "SGP", "tw": "TWN",
    "cn": "CHN", "de": "DEU", "fr": "FRA", "nl": "NLD", "ca": "CAN",
    "br": "BRA", "au": "AUS", "ie": "IRL",
}
GEO_REGION_ISO3 = {
    "north america": ["USA", "CAN", "MEX"],
    "americas": ["USA", "CAN", "MEX", "BRA", "ARG", "CHL", "COL", "PER"],
    "latin america": ["BRA", "MEX", "ARG", "CHL", "COL", "PER"],
    "europe": ["DEU", "FRA", "NLD", "GBR", "IRL", "ITA", "ESP", "CHE",
                "SWE", "POL", "BEL", "AUT"],
    "emea": ["DEU", "FRA", "NLD", "GBR", "IRL", "ITA", "ESP", "CHE",
             "SAU", "ARE", "ISR", "ZAF", "EGY", "NGA"],
    "middle east and africa": ["SAU", "ARE", "ISR", "ZAF", "EGY", "NGA"],
    "asia pacific": ["CHN", "JPN", "TWN", "KOR", "SGP", "IND", "AUS",
                      "NZL", "HKG", "MYS", "THA", "IDN", "VNM", "PHL"],
    "apac": ["CHN", "JPN", "TWN", "KOR", "SGP", "IND", "AUS", "NZL",
             "HKG", "MYS", "THA", "IDN", "VNM", "PHL"],
    "asia-pacific": ["CHN", "JPN", "TWN", "KOR", "SGP", "IND", "AUS",
                     "NZL", "HKG", "MYS", "THA", "IDN", "VNM", "PHL"],
    "rest of apac": ["AUS", "NZL", "MYS", "THA", "IDN", "VNM", "PHL"],
}


GEO_OTHER_TOKENS = ("other", "unallocated", "elimination", "consolidat")


def sort_geographic_rows(geo_rows: list[dict]) -> list[dict]:
    """Sort geographic rows by latest revenue descending, Other last."""
    def key(row: dict):
        label = str(row.get("segment_name") or row.get("sec_region_label") or "").lower()
        is_other = any(token in label for token in GEO_OTHER_TOKENS)
        revenue = row.get("revenue")
        try:
            numeric = float(revenue) if revenue is not None else None
        except (TypeError, ValueError):
            numeric = None
        return (is_other, numeric is None, -(numeric or 0.0), label)
    return sorted(geo_rows, key=key)


def _geo_key(value: str) -> str:
    return " ".join(str(value or "").strip().lower().replace("&", "and").split())


def _canonical_series(conn, ticker: str, line_item: str,
                     statement_type: str = "IS") -> list[dict]:
    rows = conn.execute(
        "SELECT period_type, period_end_date, fiscal_year, value_usd, value_local,"
        " source_tag FROM canonical_financials"
        " WHERE ticker=? AND statement_type=? AND line_item=?"
        " ORDER BY period_end_date", (ticker, statement_type, line_item),
    ).fetchall()
    output = []
    for raw in rows:
        row = dict(raw)
        value = row.get("value_usd")
        if value is None:
            value = row.get("value_local")
        if value is None:
            continue
        row["value"] = float(value)
        output.append(row)
    return output


def _annual_map(rows: list[dict]) -> dict[int, dict]:
    result: dict[int, dict] = {}
    for row in rows:
        if row.get("period_type") not in ("Y", "I"):
            continue
        year = row.get("fiscal_year")
        try:
            year = int(year)
        except (TypeError, ValueError):
            continue
        period_end = str(row.get("period_end_date") or "")
        current = result.get(year)
        if current is None or period_end >= str(current.get("period_end_date") or ""):
            result[year] = row
    return result


def _quarter_map(rows: list[dict]) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for row in rows:
        if row.get("period_type") == "Q":
            result[str(row.get("period_end_date"))] = row
    return result


RATIO_DEFINITIONS: dict[str, dict[str, str]] = {
    "Trailing P/E": {
        "formula": "Close Price / TTM Diluted EPS",
        "source": "SEC 10-K/10-Q 4 ไตรมาสล่าสุด + ราคาตลาด",
    },
    "Forward P/E": {
        "formula": "Close Price / Forward EPS",
        "source": "ราคาตลาด + ประมาณการ (แสดงเป็น reference เท่านั้น)",
    },
    "EV/EBITDA": {
        "formula": "(Market Cap + Total Debt - Cash) / TTM EBITDA",
        "source": "SEC งบดุล/งบกำไรขาดทุน + ราคาตลาด",
    },
    "P/B": {"formula": "Market Cap / Total Equity", "source": "SEC งบดุล"},
    "P/S": {"formula": "Market Cap / TTM Revenue", "source": "SEC งบกำไรขาดทุน"},
    "P/FCF": {"formula": "Market Cap / TTM FCF", "source": "SEC งบกระแสเงินสด"},
    "FCF Yield (%)": {"formula": "TTM FCF / Market Cap × 100", "source": "SEC CF + ราคาตลาด"},
    "FCF Margin (%)": {"formula": "TTM FCF / TTM Revenue × 100", "source": "SEC CF/IS"},
    "ROIC (%)": {"formula": "NOPAT / Invested Capital × 100", "source": "SEC IS/BS"},
    "ROE (%)": {"formula": "Net Income / Total Equity × 100", "source": "SEC IS/BS"},
    "D/E Ratio": {"formula": "Total Debt / Total Equity", "source": "SEC งบดุล"},
    "ROIIC 3Y (%)": {
        "formula": "(NOPAT ล่าสุด - NOPAT 3 ปีก่อน) / (Invested Capital ล่าสุด - Invested Capital 3 ปีก่อน) × 100",
        "source": "SEC 3 ปีล่าสุด",
    },
    "ROIIC 5Y (%)": {
        "formula": "(NOPAT ล่าสุด - NOPAT 5 ปีก่อน) / (Invested Capital ล่าสุด - Invested Capital 5 ปีก่อน) × 100",
        "source": "SEC 5 ปีล่าสุด",
    },
    "SBC % of Revenue": {"formula": "TTM SBC / TTM Revenue × 100", "source": "SEC CF/IS"},
    "Cash Conversion Cycle (วัน)": {"formula": "DIO + DSO - DPO", "source": "SEC งบดุล/IS เฉลี่ยต้น-ปลายงวด"},
    "Dividend Yield (%)": {"formula": "Dividend per Share / Close Price × 100", "source": "SEC + ราคาตลาด"},
    "Enterprise Value": {"formula": "Market Cap + Total Debt - Cash", "source": "SEC งบดุล + ราคาตลาด"},
    "NII": {"formula": "Interest Income - Interest Expense", "source": "SEC IS"},
    "NIM (%)": {"formula": "NII / Average Total Assets × 100", "source": "SEC IS/BS"},
    "NII Margin (%)": {"formula": "NII / Total Income × 100", "source": "SEC IS"},
    "ROA (%)": {"formula": "Net Income / Average Total Assets × 100", "source": "SEC IS/BS"},
    "Provision for Credit Losses": {"formula": "ProvisionForCreditLosses", "source": "SEC IS"},
    "FFO (TTM)": {"formula": "Net Income + D&A", "source": "SEC IS/CF"},
    "AFFO (TTM)": {"formula": "FFO - Capex", "source": "SEC IS/CF"},
    "P/FFO": {"formula": "Market Cap / FFO (TTM)", "source": "SEC + ราคาตลาด"},
    "P/AFFO": {"formula": "Market Cap / AFFO (TTM)", "source": "SEC + ราคาตลาด"},
    "AFFO Payout (%)": {"formula": "Dividends Paid / AFFO × 100", "source": "SEC CF"},
    "Net Debt / EBITDA": {"formula": "(Total Debt - Cash) / TTM EBITDA", "source": "SEC BS/IS"},
    "Interest Coverage (x)": {"formula": "EBIT / Interest Expense", "source": "SEC IS"},
    "OCF Yield (%)": {"formula": "TTM Operating Cash Flow / Market Cap × 100", "source": "SEC CF + ราคาตลาด"},
    "OCF / Total Debt": {"formula": "TTM Operating Cash Flow / Total Debt", "source": "SEC CF/BS"},
    "Premiums Earned": {"formula": "Net premiums earned", "source": "SEC IS"},
    "Policyholder Benefits & Claims": {"formula": "Policyholder benefits and claims incurred", "source": "SEC IS"},
}


def get_ratio_definitions(capital_model: str | None = None) -> dict[str, dict[str, str]]:
    """Return formula/source definitions for ratio cards and tooltips."""
    definitions = {key: dict(value) for key, value in RATIO_DEFINITIONS.items()}
    model = normalize_capital_model(capital_model)
    if model == "bank":
        definitions.update({
            "Net Interest Income (NII)": definitions["NII"],
            "NII Margin (%)": definitions["NII Margin (%)"],
            "NIM (%)": definitions["NIM (%)"],
            "ROA (%)": definitions["ROA (%)"],
        })
    if model == "reit":
        definitions["FFO (TTM)"] = definitions["FFO (TTM)"]
        definitions["AFFO (TTM)"] = definitions["AFFO (TTM)"]
    return definitions


def compute_financial_income_breakdown(conn, ticker: str) -> dict:
    """Build the SEC income-composition and spread breakdown for a bank."""
    ticker = ticker.upper()
    company = _company(conn, ticker)
    if company is None or normalize_capital_model(company["capital_model"]) != "bank":
        return {"ticker": ticker, "capital_model": company["capital_model"] if company else None,
                "components": [], "annual_periods": [], "quarterly_periods": []}

    definitions = (
        ("Interest Income", "interest_income"),
        ("Dividend Income", "dividend_income"),
        ("Fee & Other Income", "fee_other_income"),
        ("PIK Interest", "pik_interest"),
        ("Portfolio Gains/Losses", "portfolio_gains_losses"),
    )
    series_by_item = {item: _canonical_series(conn, ticker, item) for _, item in definitions}
    annual_by_item = {item: _annual_map(rows) for item, rows in series_by_item.items()}
    annual_by_item["interest_expense"] = _annual_map(
        _canonical_series(conn, ticker, "interest_expense")
    )
    annual_by_item["provision_credit_losses"] = _annual_map(
        _canonical_series(conn, ticker, "provision_credit_losses")
    )
    annual_years = sorted({year for values in annual_by_item.values() for year in values})
    latest_year = annual_years[-1] if annual_years else None
    total_by_year: dict[int, float] = {}
    for year in annual_years:
        positive = [
            values.get(year, {}).get("value") for values in annual_by_item.values()
            if values.get(year, {}).get("value") is not None
            and values[year]["value"] > 0
        ]
        total_by_year[year] = sum(positive) if positive else None

    components = []
    for label, item in definitions:
        annual = annual_by_item[item]
        quarters = _quarter_map(series_by_item[item])
        annual_values = {year: data["value"] for year, data in annual.items()}
        latest_annual = annual_values.get(latest_year) if latest_year is not None else None
        latest_q_period = max(quarters) if quarters else None
        latest_quarter = quarters[latest_q_period]["value"] if latest_q_period else None
        if latest_annual is None and latest_quarter is None and not annual_values and not quarters:
            continue
        prior_year = latest_year - 1 if latest_year is not None else None
        prior_annual = annual_values.get(prior_year)
        yoy = ((latest_annual / prior_annual - 1.0) * 100.0
               if latest_annual is not None and prior_annual not in (None, 0) else None)
        prior_three = annual_values.get(latest_year - 3) if latest_year is not None else None
        cagr = (((latest_annual / prior_three) ** (1.0 / 3.0) - 1.0) * 100.0
                if latest_annual is not None and prior_three is not None
                and latest_annual > 0 and prior_three > 0 else None)
        share = (latest_annual / total_by_year[latest_year] * 100.0
                 if latest_annual is not None and total_by_year.get(latest_year) else None)
        components.append({
            "component": label, "line_item": item,
            "latest_annual": latest_annual, "latest_quarter": latest_quarter,
            "latest_annual_period": annual[latest_year]["period_end_date"] if latest_year in annual else None,
            "latest_quarter_period": latest_q_period,
            "share_pct": share, "yoy_pct": yoy, "cagr_3y_pct": cagr,
            "annual_values": annual_values,
        })
    components.sort(key=lambda row: (
        row["latest_annual"] is None,
        -(row["latest_annual"] or row["latest_quarter"] or 0.0),
        row["component"],
    ))

    interest_annual = annual_by_item["interest_income"]
    expense_annual = annual_by_item["interest_expense"] if "interest_expense" in annual_by_item else _annual_map(
        _canonical_series(conn, ticker, "interest_expense")
    )
    latest_interest = interest_annual.get(latest_year, {}).get("value") if latest_year is not None else None
    latest_expense = expense_annual.get(latest_year, {}).get("value") if latest_year is not None else None
    nii = (latest_interest - latest_expense
           if latest_interest is not None and latest_expense is not None else None)
    total_income = total_by_year.get(latest_year) if latest_year is not None else None
    nii_margin = nii / total_income * 100.0 if nii is not None and total_income else None

    asset_rows = _annual_map(_canonical_series(conn, ticker, "total_assets", "BS"))
    asset_years = sorted(asset_rows)
    latest_asset = asset_rows.get(latest_year, {}).get("value") if latest_year in asset_rows else (
        asset_rows[asset_years[-1]]["value"] if asset_years else None)
    prior_asset = asset_rows.get(latest_year - 1, {}).get("value") if latest_year is not None else None
    average_assets = ((latest_asset + prior_asset) / 2.0
                      if latest_asset is not None and prior_asset is not None else latest_asset)
    nim = nii / average_assets * 100.0 if nii is not None and average_assets else None

    provision = annual_by_item.get("provision_credit_losses", {})
    gains = annual_by_item["portfolio_gains_losses"]
    return {
        "ticker": ticker,
        "capital_model": "bank",
        "period_end": annual_years[-1] if annual_years else None,
        "annual_periods": [str(year) for year in annual_years[-5:]],
        "quarterly_periods": sorted({str(row["period_end_date"])
                                     for rows in series_by_item.values()
                                     for row in rows if row.get("period_type") == "Q"})[-5:],
        "components": components,
        "total_income": total_income,
        "nii": nii,
        "interest_income": latest_interest,
        "interest_expense": latest_expense,
        "nim_pct": nim,
        "nii_margin_pct": nii_margin,
        "provision_credit_losses": provision.get(latest_year, {}).get("value") if latest_year else None,
        "portfolio_gains_losses": gains.get(latest_year, {}).get("value") if latest_year else None,
    }


def _context_money(value) -> str:
    if value is None:
        return "N/A"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:,.2f}B"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"
    return f"{value:,.2f}"


def _context_pct(value) -> str:
    if value is None:
        return "N/A"
    try:
        return f"{float(value):,.2f}%"
    except (TypeError, ValueError):
        return "N/A"


def _read_technical_context(conn, ticker: str):
    """Read Yahoo display-only technical indicators from SQLite (no network)."""
    try:
        row = conn.execute(
            "SELECT price_date, close_price_local, close_price_usd, ema_200,"
            " price_vs_ema200_pct, rsi_14, macd_line, macd_signal, macd_hist,"
            " volume_latest, volume_avg_20d, volume_ratio, candle_summary,"
            " tech_as_of_date"
            " FROM market_daily WHERE ticker=?"
            " ORDER BY price_date DESC LIMIT 1",
            (ticker,),
        ).fetchone()
        return dict(row) if row is not None else None
    except Exception:
        return None


def _read_yahoo_dividend_context(conn, ticker: str):
    """Read display-only Yahoo dividend snapshot/history from SQLite (no network)."""
    snapshot = None
    history: list[dict] = []
    try:
        row = conn.execute(
            "SELECT price_date, yahoo_dividend_yield_pct, yahoo_dividend_rate,"
            " yahoo_five_year_avg_yield_pct, yahoo_ex_dividend_date"
            " FROM market_daily WHERE ticker=?"
            " ORDER BY price_date DESC LIMIT 1",
            (ticker,),
        ).fetchone()
        snapshot = dict(row) if row is not None else None
    except Exception:
        snapshot = None
    try:
        history = [
            dict(row) for row in conn.execute(
                "SELECT ex_date, fiscal_year, amount, currency, price_on_ex_date,"
                " price_date_used, yield_on_ex_date_pct, pay_date, source"
                " FROM dividend_history WHERE ticker=? AND source='yfinance'"
                " ORDER BY ex_date DESC",
                (ticker,),
            ).fetchall()
        ]
    except Exception:
        history = []
    return snapshot, history


SEC_NARRATIVE_MAX_CHARS = 12000
SEC_NARRATIVE_TRUNCATION_NOTE = (
    "\n...[ตัดข้อความ SEC เพื่อจำกัด Context ไม่เกิน 12,000 ตัวอักษร]"
)


def _balanced_sec_narrative_block(
    mda_text: str, risk_text: str,
    max_chars: int = SEC_NARRATIVE_MAX_CHARS,
) -> str:
    """Build MD&A + Risk Factors block within budget at sentence boundaries.

    Each section gets a balanced budget (half of available space); unused
    budget from a short section is reallocated to the other section. Both are
    truncated with ``...`` at sentence/word boundaries, never mid-word.
    """
    from src.sec_text import truncate_narrative_text

    mda_source = str(mda_text or "")
    risk_source = str(risk_text or "")
    limit = max(100, int(max_chars))
    full_block = f"### MD&A\n{mda_source}\n### Risk Factors\n{risk_source}"
    if len(full_block) <= limit:
        return full_block

    overhead = len("### MD&A\n") + len("\n### Risk Factors\n")
    reserve = len(SEC_NARRATIVE_TRUNCATION_NOTE)
    available = max(40, limit - overhead - reserve)
    mda_budget = available // 2
    risk_budget = available - mda_budget
    # Reallocate unused budget from a short section to the longer one.
    if len(mda_source) < mda_budget:
        mda_budget = len(mda_source)
        risk_budget = available - mda_budget
    elif len(risk_source) < risk_budget:
        risk_budget = len(risk_source)
        mda_budget = available - risk_budget
    mda_out = truncate_narrative_text(mda_source, max(0, mda_budget))
    risk_out = truncate_narrative_text(risk_source, max(0, risk_budget))
    block = f"### MD&A\n{mda_out}\n### Risk Factors\n{risk_out}"
    if len(block) + reserve <= limit:
        block += SEC_NARRATIVE_TRUNCATION_NOTE
    elif len(block) > limit:
        # Extremely defensive final guard (should not happen with budgets).
        block = truncate_narrative_text(block, limit)
    return block


def _context_multi_year_section(
    conn, ticker: str, ttm_period_end: str | None = None
) -> list[str]:
    """Compact multi-year financial table from canonical SQLite rows (USD)."""
    ticker = ticker.upper()
    items = (
        "revenue", "gross_profit", "operating_income", "net_income",
        "eps_diluted", "ocf", "capex", "fcf", "stock_based_comp",
        "short_term_debt", "long_term_debt", "cash_and_equivalents",
        "total_equity", "income_tax_expense", "pretax_income",
    )
    placeholders = ",".join("?" for _ in items)
    rows = conn.execute(
        "SELECT fiscal_year, statement_type, line_item, period_type,"
        " period_end_date, value_usd FROM canonical_financials"
        " WHERE ticker=? AND value_usd IS NOT NULL"
        f" AND line_item IN ({placeholders})"
        " AND ((statement_type IN ('IS','CF') AND period_type='Y')"
        "      OR (statement_type='BS' AND period_type='I'))",
        (ticker, *items),
    ).fetchall()
    best: dict[tuple[int, str], tuple[str, float]] = {}
    ends: dict[int, str] = {}
    for row in rows:
        try:
            year = int(row["fiscal_year"])
        except (TypeError, ValueError):
            continue
        value = _f(row["value_usd"])
        if value is None:
            continue
        period_end = str(row["period_end_date"] or "")
        key = (year, row["line_item"])
        if key not in best or period_end >= best[key][0]:
            best[key] = (period_end, value)
        if period_end and (year not in ends or period_end > ends[year]):
            ends[year] = period_end
    annual: dict[int, dict[str, float]] = {}
    for (year, item), (_, value) in best.items():
        annual.setdefault(year, {})[item] = value
    if not annual:
        return [
            "### Multi-Year Financial Performance (SQLite, USD)",
            "- Multi-Year Financial Performance: N/A (ไม่มีข้อมูลรายปีใน SQLite)",
        ]

    headers = [
        "Fiscal Year (FY)", "Period End", "Revenue",
        "Gross Profit & Margin %", "Operating Income & Margin %",
        "Net Income & Margin %", "Diluted EPS",
        "Operating Cash Flow (CFO)", "Capex", "FCF",
        "Real FCF (FCF - SBC)",
        "Total Debt", "Cash & Equivalents",
        "Total Stockholders' Equity", "ROIC / ROE",
    ]
    lines = [
        "### Multi-Year Financial Performance (SQLite, USD)",
    ]
    if ttm_period_end:
        lines.append(
            f"- Period labels: annual rows are FY (Period End); "
            f"TTM metrics in Section 2 are as of {ttm_period_end} "
            "(latest 4 quarters)."
        )
    lines += [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]

    def _margin_text(d: dict, key: str) -> str:
        val = d.get(key)
        if val is None:
            return "N/A"
        rev = d.get("revenue")
        if rev is not None and rev > 0:
            return f"{_context_money(val)} ({_context_pct(val / rev * 100.0)})"
        return _context_money(val)

    for year in sorted(annual, reverse=True):
        d = annual[year]
        revenue = d.get("revenue")
        gross_profit = d.get("gross_profit")
        operating_income = d.get("operating_income")
        net_income = d.get("net_income")
        eps = d.get("eps_diluted")
        ocf = d.get("ocf")
        capex = d.get("capex")
        fcf = d.get("fcf")
        if fcf is None and ocf is not None and capex is not None:
            fcf = ocf - capex
        sbc = d.get("stock_based_comp")
        real_fcf = (
            fcf - sbc if fcf is not None and sbc is not None else None
        )
        debt_parts = [
            d.get("short_term_debt"), d.get("long_term_debt")
        ]
        total_debt = (
            sum(part for part in debt_parts if part is not None)
            if any(part is not None for part in debt_parts) else None
        )
        cash = d.get("cash_and_equivalents")
        equity = d.get("total_equity")
        roe = (
            net_income / equity * 100.0
            if net_income is not None and equity is not None and equity > 0
            else None
        )
        tax_expense = d.get("income_tax_expense")
        pretax_income = d.get("pretax_income")
        tax_rate = (
            tax_expense / pretax_income
            if (tax_expense is not None and pretax_income is not None
                and pretax_income > 0)
            else None
        )
        invested_capital = (
            total_debt + equity - cash
            if (total_debt is not None and equity is not None
                and cash is not None)
            else None
        )
        roic = (
            operating_income * (1.0 - tax_rate) / invested_capital * 100.0
            if (operating_income is not None and tax_rate is not None
                and invested_capital is not None and invested_capital > 0)
            else None
        )
        row = [
            f"FY{year}",
            ends.get(year) or "N/A",
            _context_money(revenue),
            _margin_text(d, "gross_profit"),
            _margin_text(d, "operating_income"),
            _margin_text(d, "net_income"),
            f"{float(eps):,.2f}" if eps is not None else "N/A",
            _context_money(ocf),
            _context_money(capex),
            _context_money(fcf),
            _context_money(real_fcf),
            _context_money(total_debt),
            _context_money(cash),
            _context_money(equity),
            f"{_context_pct(roic)} / {_context_pct(roe)}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return lines


def build_ai_analysis_context(conn, ticker: str, include_narrative: bool = True,
                              cached_news: list | None = None) -> str:
    """Assemble the four-part SEC-grounded Markdown context for AI analysis."""
    ticker = ticker.upper()
    company = _company(conn, ticker)
    if company is None:
        raise KeyError(f"ticker not in companies table: {ticker}")
    valuation = _value_stock(conn, ticker, ValuationParams())
    model = normalize_capital_model(company["capital_model"])
    target_row = conn.execute(
        "SELECT target_buy_price, min_mos_pct FROM ticker_assumptions WHERE ticker=?",
        (ticker,),
    ).fetchone()
    target_buy = float(target_row["target_buy_price"]) if target_row and target_row["target_buy_price"] else None
    min_mos = float(target_row["min_mos_pct"]) if target_row and target_row["min_mos_pct"] is not None else None
    buy_zone = evaluate_buy_zone(
        valuation.price, valuation.dcf_margin_of_safety_pct, target_buy, min_mos
    )
    sec_payout = payout_ratios(
        _latest_fy(conn, ticker, "CF", "dividends_paid"),
        _latest_fy(conn, ticker, "CF", "buybacks"),
        _latest_fy(conn, ticker, "IS", "net_income"),
        _latest_fy(conn, ticker, "CF", "fcf"),
        model,
    )
    try:
        dcf_fair = calculate_dcf_fair_value(ticker, conn=conn)
    except Exception:
        dcf_fair = {}
    try:
        sector_fair = calculate_sector_fair_value(
            ticker, conn=conn, allow_network=False
        )
    except Exception:
        sector_fair = {}
    graham_base = None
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
        graham_base = None
    primary_fair = None
    if model in {"asset_light", "asset_heavy", "unclassified"}:
        primary_fair = dcf_fair.get("fair_value")
        if primary_fair is None:
            primary_fair = valuation.dcf_value
    else:
        primary_fair = sector_fair.get("fair_value")
    try:
        zones = build_price_zones(
            ticker, valuation, base_fair_value=primary_fair
        )
    except Exception:
        zones = {}
    lines = [
        f"# AI Analysis Context — {ticker}",
        "",
        "## 1) บริษัทและ Capital Model",
        f"- ชื่อบริษัท: {company['company_name']}",
        f"- Ticker: {ticker}",
        f"- ประเภทหลักทรัพย์: {company['security_type']}",
        f"- สกุลเงินรายงาน: {company['reporting_currency']}",
        f"- Capital Model: {model}",
        f"- ราคาล่าสุด: {_context_money(valuation.price)} ({valuation.price_date or 'N/A'})",
        "",
        "## 2) คุณภาพและความถูกแพงตามโมเดล",
        f"- Quality Score: {_context_pct(valuation.quality_score_pct)} ({valuation.quality_verdict or 'N/A'})",
        f"- Valuation Score: {_context_pct(valuation.valuation_score_pct)} ({valuation.valuation_verdict or 'N/A'})",
        f"- TTM period end (latest 4 quarters): {valuation.ttm_period_end or 'N/A'}",
        f"- Trailing P/E (TTM EPS as of {valuation.ttm_period_end or 'N/A'}): "
        f"{valuation.trailing_pe if valuation.trailing_pe is not None else 'N/A'}",
        f"- EV/EBITDA: {valuation.ev_to_ebitda if valuation.ev_to_ebitda is not None else 'N/A'}",
        f"- Company-level EBITDA (USD): {_context_money(valuation.ebitda)}",
        f"- Depreciation & Amortization (D&A, USD): {_context_money(valuation.depreciation_amortization)}",
        f"- P/B: {valuation.pb_ratio if valuation.pb_ratio is not None else 'N/A'}",
        f"- ROIC: {_context_pct(valuation.roic_pct)}",
        f"- ROE: {_context_pct(valuation.roe_pct)}",
        f"- ROIIC 3Y: {_context_pct(valuation.roiic_3y_pct)}",
        f"- ROIIC 5Y: {_context_pct(valuation.roiic_5y_pct)}",
        f"- FCF TTM ({valuation.ttm_period_end or 'N/A'}): {_context_money(valuation.fcf_ttm)}",
        f"- Real FCF (FCF - SBC) TTM ({valuation.ttm_period_end or 'N/A'}): {_context_money(valuation.real_fcf_ttm)}",
        f"- SBC TTM ({valuation.ttm_period_end or 'N/A'}): {_context_money(valuation.sbc_ttm)}",
        f"- SBC % Revenue: {_context_pct(valuation.sbc_pct_revenue)}",
        f"- Cash Conversion Cycle: "
        f"{valuation.ccc_days:,.2f} days" if valuation.ccc_days is not None
        else "- Cash Conversion Cycle: N/A",
        f"- Dividend Yield: {_context_pct(valuation.dividend_yield_pct)}",
        f"- SEC dividend_years: {valuation.dividend_years if valuation.dividend_years is not None else 'N/A'}",
        f"- SEC net_income_payout_pct: {_context_pct(sec_payout.get('net_income_payout_pct'))}",
        f"- SEC fcf_payout_pct: {_context_pct(sec_payout.get('fcf_payout_pct'))}",
        f"- Target Buy Price: {_context_money(target_buy)}",
        f"- Buy Zone: {buy_zone.get('buy_zone_label')} / DCF MoS {_context_pct(valuation.dcf_margin_of_safety_pct)}",
    ]
    if model == "bank":
        breakdown = compute_financial_income_breakdown(conn, ticker)
        lines += [
            f"- NII: {_context_money(breakdown.get('nii'))}",
            f"- NIM: {_context_pct(breakdown.get('nim_pct'))}",
            f"- NII Margin: {_context_pct(breakdown.get('nii_margin_pct'))}",
            f"- Provision for Credit Losses: {_context_money(breakdown.get('provision_credit_losses'))}",
            f"- PIK Interest: {_context_money(next((c.get('latest_annual') for c in breakdown.get('components', []) if c.get('component') == 'PIK Interest'), None))}",
        ]
    if model == "reit":
        lines += [
            f"- FFO TTM: {_context_money(valuation.ffo_ttm)}",
            f"- AFFO TTM: {_context_money(valuation.affo_ttm)}",
            f"- P/FFO: {valuation.p_ffo if valuation.p_ffo is not None else 'N/A'}",
            f"- P/AFFO: {valuation.p_affo if valuation.p_affo is not None else 'N/A'}",
        ]
    if model == "utility":
        utility_dcf = calculate_dcf_fair_value(ticker, conn=conn, mode="normalized_3y")
        utility_audit = utility_dcf.get("audit") or {}
        latest_capex = _latest_fy(conn, ticker, "CF", "capex")
        lines += [
            f"- OCF Yield: {_context_pct(valuation.ocf_yield_pct)}",
            f"- Interest Coverage: {valuation.interest_coverage if valuation.interest_coverage is not None else 'N/A'}",
            f"- WACC (read-only audit): {_context_pct(utility_dcf.get('wacc_pct'))}",
            f"- K_e (Cost of Equity): {_context_pct(utility_dcf.get('ke_pct'))}",
            f"- K_d (Cost of Debt): {_context_pct(utility_dcf.get('kd_pct'))}",
            f"- Adjusted FCFF Normalized 3Y (USD, read-only): {_context_money(utility_dcf.get('normalized_3y_fcff'))}",
            f"- CapEx FY latest (USD): {_context_money(latest_capex)}",
            f"- CapEx Scope: {utility_audit.get('capex_scope') or 'N/A'}",
            "- DCF Fair Value: N/A (MODEL_NOT_MEANINGFUL — utility FCFF DCF not applicable)",
        ]
    if model == "insurance":
        lines += [
            f"- Premiums Earned: {_context_money(valuation.premiums_earned_ttm)}",
            f"- Policyholder Benefits & Claims: {_context_money(valuation.policy_claims_benefits_ttm)}",
        ]
    # Explicit computed Fair Value figures (never reverse-calculated from MoS)
    if model != "utility":
        dcf_value = dcf_fair.get("fair_value")
        if dcf_value is None:
            dcf_reason = (
                ", ".join(dcf_fair.get("warnings") or [])
                or "N/A"
            )
            dcf_line = f"- DCF Fair Value: N/A ({dcf_reason})"
        else:
            dcf_line = (
                f"- DCF Fair Value: {_context_money(dcf_value)} "
                f"({dcf_fair.get('source') or 'Adjusted FCFF'})"
            )
        if (valuation.dcf_value is not None
                and dcf_value is not None
                and abs(valuation.dcf_value - dcf_value) >= 0.01):
            dcf_line += f"; Model DCF: {_context_money(valuation.dcf_value)}"
        lines.append(dcf_line)
    relative_value = sector_fair.get("fair_value")
    if relative_value is None:
        relative_value = valuation.ddm_value
    relative_method = sector_fair.get("primary_method") or (
        "Gordon DDM" if valuation.ddm_value is not None else "N/A"
    )
    if relative_value is None:
        lines.append("- Relative / DDM Fair Value: N/A")
    else:
        lines.append(
            f"- Relative / DDM Fair Value: {_context_money(relative_value)} "
            f"({relative_method})"
        )
    lines.append(f"- DDM Fair Value: {_context_money(valuation.ddm_value)}")
    for method in sector_fair.get("methods", []) or []:
        if method.get("fair_value") is not None:
            lines.append(
                f"  - Relative Method — {method.get('method')}: "
                f"{_context_money(method.get('fair_value'))} "
                f"({method.get('basis') or 'N/A'})"
            )
    graham_fair = graham_base if graham_base is not None else valuation.graham_value
    if graham_fair is None:
        lines.append("- Benjamin Graham Fair Value: N/A")
    else:
        graham_line = f"- Benjamin Graham Fair Value: {_context_money(graham_fair)}"
        if graham_base is not None:
            graham_line += " (g=8.0% base)"
        if (valuation.graham_value is not None
                and abs(float(valuation.graham_value) - float(graham_fair)) >= 0.01):
            graham_line += (
                f"; Graham Revised: {_context_money(valuation.graham_value)} "
                f"(g={_context_pct(valuation.graham_growth_pct)})"
            )
        lines.append(graham_line)
    if zones:
        lines.append(
            "- Target Buy Price / Buy Zone thresholds: "
            f"Target Buy Price {_context_money(target_buy)}; "
            f"Buy <= {_context_money(zones.get('buy_zone_max'))}; "
            f"Fair {_context_money(zones.get('fair_zone_min'))} to "
            f"{_context_money(zones.get('fair_zone_max'))}; "
            f"Expensive >= {_context_money(zones.get('expensive_zone_min'))}; "
            f"Base Fair Value {_context_money(zones.get('base_fair_value'))} "
            f"({zones.get('base_source') or 'N/A'}); "
            f"Min MoS {_context_pct(min_mos)}; "
            f"Buy Zone {buy_zone.get('buy_zone_label')}"
        )
    else:
        lines.append(
            "- Target Buy Price / Buy Zone thresholds: "
            f"Target Buy Price {_context_money(target_buy)}; "
            f"Min MoS {_context_pct(min_mos)}; "
            f"Buy Zone {buy_zone.get('buy_zone_label')}"
        )
    lines += [""] + _context_multi_year_section(
        conn, ticker, ttm_period_end=valuation.ttm_period_end
    )
    lines += ["", "## 3) โครงสร้างรายได้และมาร์จิ้น"]
    segment = compute_segment_analysis(conn, ticker)
    for dimension, mix in segment.get("revenue_mix", {}).items():
        if not mix.get("rows"):
            continue
        lines.append(f"### Revenue Mix — {dimension} ({mix.get('period_end')})")
        for row in mix["rows"]:
            lines.append(
                f"- {row['segment_name']}: {_context_money(row.get('revenue_usd'))} USD "
                f"({_context_pct(row.get('pie_share_pct'))})"
            )
        if mix.get("adjustments_eliminations"):
            lines.append("- Adjustments/Eliminations: " + "; ".join(
                f"{item['segment_name']}={_context_money(item.get('revenue_usd'))} USD"
                for item in mix["adjustments_eliminations"]
            ))
    if model == "bank":
        bank_breakdown = compute_financial_income_breakdown(conn, ticker)
        if bank_breakdown.get("components"):
            lines.append(f"### Income Composition — bank ({bank_breakdown.get('latest_period') or 'N/A'})")
            for component in bank_breakdown["components"]:
                lines.append(
                    f"- {component.get('component')}: "
                    f"{_context_money(component.get('latest_annual'))} "
                    f"({_context_pct(component.get('share_pct'))})"
                )
    kpi_rows = [dict(row) for row in conn.execute(
        "SELECT * FROM segment_kpis WHERE ticker=?", (ticker,)
    ).fetchall()]
    kpi_pivot = format_operational_kpis(kpi_rows)
    if not kpi_pivot.empty:
        lines.append("### Operational KPIs")
        for _, row in kpi_pivot.iterrows():
            year_columns = [col for col in kpi_pivot.columns if col.startswith("FY ")]
            if year_columns:
                latest = row.get(year_columns[-1])
                lines.append(f"- {row['ตัวชี้วัด (KPI)']}: {latest} {row.get('หน่วย', '')}")
    elif kpi_rows:
        lines.append("### Operational KPIs (raw SEC rows)")
        for row in kpi_rows[:20]:
            lines.append(
                f"- {row.get('kpi_name')} [{row.get('segment_name')}]: "
                f"{row.get('kpi_value')} {row.get('unit') or ''} ({row.get('period_label')})"
            )
    snapshot, dividend_history = _read_yahoo_dividend_context(conn, ticker)
    lines += ["", "### Dividend History & Yield (Yahoo Finance — Display-Only, 10Y)"]
    if snapshot:
        lines += [
            f"- Yahoo Dividend Yield: {_context_pct(snapshot.get('yahoo_dividend_yield_pct'))}",
            f"- Yahoo Dividend Rate: {_context_money(snapshot.get('yahoo_dividend_rate'))}",
            f"- Yahoo 5Y Avg Yield: {_context_pct(snapshot.get('yahoo_five_year_avg_yield_pct'))}",
            f"- Yahoo Ex-Dividend Date: {snapshot.get('yahoo_ex_dividend_date') or 'N/A'}",
            f"- Yahoo Snapshot Price Date: {snapshot.get('price_date') or 'N/A'}",
        ]
    else:
        lines.append("- Yahoo Dividend Snapshot: N/A")
    if dividend_history:
        currency = str(dividend_history[0].get("currency") or "USD")
        amounts = [
            float(row["amount"]) for row in dividend_history
            if row.get("amount") is not None
        ]
        total_dps = sum(amounts) if amounts else None
        lines.append(f"- Yahoo 10Y Dividend Records: {len(dividend_history)}")
        lines.append(
            f"- Yahoo 10Y Cumulative DPS (sum of events): "
            f"{_context_money(total_dps)} {currency}"
        )
        annual_groups: dict[int, list[dict]] = {}
        for row in dividend_history:
            year = row.get("fiscal_year")
            if year is None and row.get("ex_date"):
                try:
                    year = int(str(row["ex_date"])[:4])
                except ValueError:
                    year = None
            if year is not None:
                annual_groups.setdefault(int(year), []).append(row)
        for year in sorted(annual_groups, reverse=True):
            rows_for_year = sorted(
                annual_groups[year], key=lambda item: str(item.get("ex_date") or "")
            )
            annual_amounts = [
                float(item["amount"]) for item in rows_for_year
                if item.get("amount") is not None
            ]
            annual_dps = sum(annual_amounts) if annual_amounts else None
            last_price = next(
                (float(item["price_on_ex_date"]) for item in reversed(rows_for_year)
                 if item.get("price_on_ex_date") is not None),
                None,
            )
            annual_yield = (
                annual_dps / last_price * 100.0
                if annual_dps is not None and last_price and last_price > 0 else None
            )
            lines.append(
                f"- FY{year} Yahoo Dividend Summary: Annual DPS="
                f"{_context_money(annual_dps)} {currency}; "
                f"Count={len(rows_for_year)}; Year-End Price="
                f"{_context_money(last_price)}; Annual Yield="
                f"{_context_pct(annual_yield)}"
            )
        lines.append("#### Recent Per-Payout (Yahoo Finance, display-only)")
        for row in dividend_history[:10]:
            row_currency = str(row.get("currency") or currency)
            price_text = _context_money(row.get("price_on_ex_date"))
            yield_text = _context_pct(row.get("yield_on_ex_date_pct"))
            lines.append(
                f"- Ex-Date {row.get('ex_date') or 'N/A'}: Amount="
                f"{_context_money(row.get('amount'))} {row_currency}; "
                f"Price on Ex-Date={price_text} "
                f"({row.get('price_date_used') or 'N/A'}); "
                f"Yield on Ex-Date={yield_text}; Pay Date: N/A"
            )
        lines.append(
            "- Yahoo Dividend Rules: ex-date prices only; pay_date is not provided "
            "by yfinance (N/A, never fabricated); display-only — not used in DDM, "
            "SEC dividend_yield_pct, SEC payout ratios or valuation formulas."
        )
    else:
        lines.append("- Yahoo Dividend History: N/A (no stored rows)")
    technical = _read_technical_context(conn, ticker)
    lines += ["", "### Technical Indicators (Yahoo Finance — Display-Only)"]
    if technical:
        close_value = (
            technical.get("close_price_usd")
            if technical.get("close_price_usd") is not None
            else technical.get("close_price_local")
        )
        volume_ratio = technical.get("volume_ratio")
        volume_ratio_text = (
            f"{float(volume_ratio):,.2f}x"
            if volume_ratio is not None else "N/A"
        )
        lines += [
            f"- Technical As-Of Date: "
            f"{technical.get('tech_as_of_date') or technical.get('price_date') or 'N/A'}",
            f"- Close: {_context_money(close_value)}",
            f"- EMA 200: {_context_money(technical.get('ema_200'))}",
            f"- Close vs EMA 200 (%): {_context_pct(technical.get('price_vs_ema200_pct'))}",
            f"- RSI 14: {_context_money(technical.get('rsi_14'))}",
            f"- MACD Line: {_context_money(technical.get('macd_line'))}",
            f"- MACD Signal: {_context_money(technical.get('macd_signal'))}",
            f"- MACD Histogram: {_context_money(technical.get('macd_hist'))}",
            f"- Volume Latest: {_context_money(technical.get('volume_latest'))}",
            f"- Volume 20D Avg: {_context_money(technical.get('volume_avg_20d'))}",
            f"- Volume Ratio: {volume_ratio_text}",
            f"- Candlestick Summary: {technical.get('candle_summary') or 'N/A'}",
        ]
    else:
        lines.append("- Technical Indicators: N/A")
    lines += ["", "### Latest News & Form 8-K"]
    if cached_news:
        for item in list(cached_news)[:20]:
            if isinstance(item, dict):
                date_text = (
                    item.get("date") or item.get("published")
                    or item.get("published_at") or item.get("filing_date")
                    or "N/A"
                )
                title_text = (
                    item.get("title") or item.get("title_th")
                    or item.get("headline") or item.get("summary_th")
                    or item.get("summary_en") or item.get("summary")
                    or item.get("items") or "N/A"
                )
                source_text = (
                    item.get("source") or item.get("publisher")
                    or item.get("form") or item.get("category") or ""
                )
                line = f"- {date_text} | {title_text}"
                if source_text:
                    line += f" ({source_text})"
                lines.append(line)
            else:
                lines.append(f"- {item}")
    else:
        lines.append("- Cached News: N/A (ไม่มีข้อมูลข่าวที่แคชไว้)")
    lines += ["", "## 4) MD&A และ Risk Factors จาก SEC"]
    if include_narrative:
        try:
            from src.sec_text import extract_filing_narrative
            narrative = extract_filing_narrative(ticker)
            lines.append(f"- แบบฟอร์ม: {narrative.get('form_type') or 'N/A'} "
                         f"| accession: {narrative.get('accession_number') or 'N/A'} "
                         f"| period_end: {narrative.get('period_end') or 'N/A'}")
            mda_text = str(narrative.get("mda") or "ไม่พบ")
            risk_text = str(narrative.get("risk_factors") or "ไม่พบ")
            narrative_block = _balanced_sec_narrative_block(
                mda_text, risk_text, max_chars=SEC_NARRATIVE_MAX_CHARS
            )
            lines.append(narrative_block)
        except Exception as exc:
            lines.append(f"- ไม่สามารถดึงข้อความ SEC ได้: {type(exc).__name__}: {exc}")
    else:
        lines.append("- การดึงข้อความ SEC ถูกปิดในบริบทนี้")
    return "\n".join(lines)


KPI_RPO_LABEL = "RPO (Remaining Performance Obligation — สัญญาผูกพัน ASC 606)"
KPI_BACKLOG_LABEL = "Order Backlog (คำสั่งซื้อคงค้างรอส่งมอบ)"
KPI_CURRENCY_UNITS = frozenset({
    "USD", "EUR", "TWD", "NOK", "GBP", "JPY", "CAD", "AUD", "CHF", "CNY",
    "HKD", "SGD", "KRW", "INR", "BRL", "MXN",
})


def _normalize_kpi_name(name: str, source_note: str) -> tuple[str, str]:
    """Return (display KPI name, normalized unit) for an operational KPI."""
    raw_name = str(name or "").strip()
    haystack = f"{raw_name} {source_note}".lower()
    compact = re.sub(r"[^a-z0-9]", "", haystack)
    if any(token in compact for token in
           ("numberofoperatingsegments", "numberofreportablesegments",
            "numberofreportingunits", "employeeservicesharebasedcompensation")):
        return "", ""
    if any(token in compact for token in
           ("remainingperformanceobligationpercentage", "backlogpercentage",
            "backlogpercent", "remainingperformanceobligationspercentage")):
        return "", ""
    if any(token in compact for token in
           ("entitynumberofemployees", "numberofemployees", "numberofemployee",
            "headcount", "employeecount")):
        return "จำนวนพนักงาน (Employees)", "คน"
    # Backward-compatible mapping for legacy merged rows.
    if "งานในมือ" in raw_name or "backlog (rpo)" in raw_name.lower():
        return KPI_RPO_LABEL, ""
    if any(token in compact for token in
           ("orderbacklog", "unfilledorders", "unfilledorderbacklog", "backlog")):
        return KPI_BACKLOG_LABEL, ""
    if any(token in compact for token in
           ("revenueremainingperformanceobligation",
            "remainingperformanceobligation",
            "transactionpriceallocatedtoremainperformanceobligations",
            "remainingperformanceobligations",
            "contractwithcustomerliability")):
        return KPI_RPO_LABEL, ""
    display = raw_name
    display = re.sub(r"\s+", " ", display)
    display = display.replace("Number Of", "Number of")
    return display, ""


def classify_rpo_backlog_kpi(name: str, source_note: str = "") -> str | None:
    """Return 'rpo' or 'backlog' for a normalized operational KPI row."""
    label, _ = _normalize_kpi_name(name, source_note)
    if label == KPI_RPO_LABEL:
        return "rpo"
    if label == KPI_BACKLOG_LABEL:
        return "backlog"
    return None


def convert_operational_kpi_value(
    value,
    unit: str | None,
    *,
    row: dict | None = None,
    fx_rates=None,
    period_end: str | None = None,
    fiscal_year: int | None = None,
    period_label: str | None = None,
) -> tuple[float | None, str]:
    """Convert an operational KPI value to USD using canonical FX logic.

    USD stays as-is; non-USD currency values are multiplied by fx_to_usd
    (never by/through adr_ratio). Missing FX returns (None, 'USD') so callers
    show N/A instead of fabricating values or 0.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, _normalize_kpi_unit(unit)
    unit_norm = _normalize_kpi_unit(unit)
    if unit_norm == "USD":
        return number, "USD"
    if unit_norm not in KPI_CURRENCY_UNITS:
        return number, unit_norm
    rate = _f((row or {}).get("fx_to_usd"))
    if rate is None or rate <= 0:
        rate = _kpi_lookup_fx_rate(fx_rates, unit_norm, period_end, fiscal_year, period_label)
    if rate is not None and rate > 0:
        return number * rate, "USD"
    return None, "USD"


def _normalize_kpi_unit(unit: str | None) -> str:
    value = str(unit or "").strip()
    lowered = value.lower()
    if lowered in ("person", "persons", "employee", "employees", "people",
                   "headcount", "employee count"):
        return "คน"
    if lowered in ("usd", "$", "us dollar", "usdollar"):
        return "USD"
    if lowered in ("eur", "€"):
        return "EUR"
    if lowered in ("twd", "nt$"):
        return "TWD"
    if lowered in ("nok", "kr"):
        return "NOK"
    if lowered in ("jpy", "¥"):
        return "JPY"
    if lowered in ("cad", "c$"):
        return "CAD"
    if lowered in ("aud", "a$"):
        return "AUD"
    if lowered in ("chf",):
        return "CHF"
    if lowered in ("cny", "cn¥"):
        return "CNY"
    if lowered in ("hkd",):
        return "HKD"
    if lowered in ("sgd", "s$"):
        return "SGD"
    if lowered in ("krw",):
        return "KRW"
    if lowered in ("inr",):
        return "INR"
    if lowered in ("brl",):
        return "BRL"
    if lowered in ("mxn",):
        return "MXN"
    aliases = {
        "security": "หลักทรัพย์", "securities": "หลักทรัพย์",
        "contract": "สัญญา", "contracts": "สัญญา",
        "segment": "ส่วนงาน", "segments": "ส่วนงาน",
        "business": "ธุรกิจ", "businesses": "ธุรกิจ",
        "unit": "หน่วย", "units": "หน่วย",
        "customer": "ราย", "customers": "ราย",
    }
    return aliases.get(lowered, value or "N/A")


def _kpi_lookup_fx_rate(
    fx_rates,
    unit: str,
    period_end: str | None = None,
    fiscal_year: int | None = None,
    period_label: str | None = None,
) -> float | None:
    """Resolve an FX rate to USD from scalar/dict lookup maps."""
    if fx_rates is None:
        return None
    if isinstance(fx_rates, (int, float)):
        rate = _f(fx_rates)
        return rate if rate and rate > 0 else None
    if not isinstance(fx_rates, dict):
        return None
    if str(fx_rates.get("reporting_currency") or "").upper() == "USD":
        return 1.0
    by_end = fx_rates.get("by_period_end") if isinstance(fx_rates.get("by_period_end"), dict) else {}
    by_year = fx_rates.get("by_year") if isinstance(fx_rates.get("by_year"), dict) else {}
    if period_end and str(period_end)[:10] in by_end:
        rate = _f(by_end[str(period_end)[:10]])
        if rate and rate > 0:
            return rate
    if fiscal_year is not None:
        for key in (fiscal_year, str(fiscal_year)):
            if key in by_year:
                rate = _f(by_year[key])
                if rate and rate > 0:
                    return rate
    candidates = [
        (unit, period_end), (period_end, unit), f"{unit}:{period_end}",
        (unit, fiscal_year), (fiscal_year, unit), f"{unit}:{fiscal_year}",
        (unit, period_label), f"{unit}:{period_label}",
        period_end, fiscal_year, period_label, unit, "latest",
    ]
    for key in candidates:
        if key in fx_rates:
            rate = _f(fx_rates[key])
            if rate and rate > 0:
                return rate
    return None


def load_kpi_fx_map(conn, ticker: str) -> dict:
    """Return canonical FX-to-USD rates for a ticker's operational KPIs.

    RPO/Backlog facts are point-in-time (BS) and use period-end FX; other
    canonical facts provide fallback period/year rates. Non-USD reporters
    never fall back to 1.0 and company-wide totals are never divided by
    ``adr_ratio``.
    """
    company = conn.execute(
        "SELECT reporting_currency FROM companies WHERE ticker=?", (ticker,)
    ).fetchone()
    reporting = (
        str(company["reporting_currency"]).upper()
        if company is not None and company["reporting_currency"] else None
    )
    if reporting == "USD":
        return {
            "reporting_currency": "USD", "by_period_end": {},
            "by_year": {}, "latest": 1.0, "USD": 1.0,
        }
    rows = conn.execute(
        "SELECT period_end_date, period_type, fiscal_year, statement_type,"
        " line_item, fx_to_usd FROM canonical_financials"
        " WHERE ticker=? AND fx_to_usd IS NOT NULL AND fx_to_usd > 0"
        " AND value_usd IS NOT NULL"
        " ORDER BY CASE WHEN line_item IN ('rpo','backlog') THEN 0"
        "               WHEN statement_type='BS' THEN 1"
        "               WHEN statement_type IN ('IS','CF') AND period_type='Y' THEN 2"
        "               ELSE 3 END, period_end_date DESC",
        (ticker,),
    ).fetchall()
    by_end: dict[str, float] = {}
    by_year: dict[int, float] = {}
    latest = None
    for raw in rows:
        row = dict(raw)
        rate = _f(row.get("fx_to_usd"))
        if rate is None or rate <= 0:
            continue
        if latest is None:
            latest = rate
        end_key = str(row.get("period_end_date") or "")[:10]
        if end_key:
            by_end.setdefault(end_key, rate)
        fy = row.get("fiscal_year")
        try:
            fy_int = int(fy) if fy is not None else None
        except (TypeError, ValueError):
            fy_int = None
        if fy_int is not None:
            by_year.setdefault(fy_int, rate)
    return {
        "reporting_currency": reporting,
        "by_period_end": by_end,
        "by_year": by_year,
        "latest": latest,
    }


def format_operational_kpis(kpi_rows: list[dict], fx_rates=None) -> pd.DataFrame:
    """Normalize operational KPI rows into a 5-year USD pivot table.

    Structural XBRL tags are removed. RPO and Order Backlog are separate
    canonical labels (never merged). Currency KPIs are converted to USD via
    period/year FX rates; missing FX stays unconverted (never fabricated and
    never divided by ADR ratio). Columns: KPI, segment, unit, last five fiscal
    years (``FY YYYY``) and latest ``YoY (%)``.
    """
    columns = ["ตัวชี้วัด (KPI)", "กลุ่มธุรกิจ", "หน่วย", "YoY (%)"]
    if kpi_rows is None:
        return pd.DataFrame(columns=columns)
    if hasattr(kpi_rows, "to_dict"):
        kpi_rows = kpi_rows.to_dict("records")
    if not kpi_rows:
        return pd.DataFrame(columns=columns)
    normalized: dict[tuple, dict[int, dict]] = {}
    years: set[int] = set()
    fx_cache: dict[str, dict] = {}
    for row in kpi_rows:
        raw_name = str(row.get("kpi_name") or "")
        source_note = str(row.get("source_note") or "")
        name, employee_unit = _normalize_kpi_name(raw_name, source_note)
        if not name:
            continue
        try:
            value = float(row.get("kpi_value"))
        except (TypeError, ValueError):
            continue
        period = str(row.get("period_label") or "")
        match = re.search(r"(20\d{2})", period)
        if match is None:
            continue
        year = int(match.group(1))
        # Keep annual rows where possible; quarterly-only KPIs still use year.
        is_annual = bool(re.search(r"FY\s*20\d{2}", period, flags=re.I))
        unit = employee_unit or _normalize_kpi_unit(row.get("unit"))
        segment = str(row.get("segment_name") or "Company-wide").strip()
        period_end_raw = row.get("period_end")
        if not period_end_raw:
            end_match = re.search(r"period_end=(\d{4}-\d{2}-\d{2})", source_note)
            period_end_raw = end_match.group(1) if end_match else ""
        period_end = str(period_end_raw or "")[:10]
        # Convert currency KPIs (RPO/Backlog and others) to USD.
        if unit in KPI_CURRENCY_UNITS and unit != "USD":
            rate = _f(row.get("fx_to_usd"))
            if rate is None or rate <= 0:
                rate = _kpi_lookup_fx_rate(
                    fx_rates, unit, period_end, year, period
                )
            if rate is None or rate <= 0:
                row_ticker = str(row.get("ticker") or "").strip().upper()
                if row_ticker:
                    if row_ticker not in fx_cache:
                        try:
                            conn_fx = get_connection()
                            try:
                                fx_cache[row_ticker] = load_kpi_fx_map(conn_fx, row_ticker)
                            finally:
                                conn_fx.close()
                        except Exception:
                            fx_cache[row_ticker] = {}
                    ticker_fx = fx_cache[row_ticker]
                    if str(ticker_fx.get("reporting_currency") or "").upper() == "USD":
                        rate = 1.0
                    elif str(ticker_fx.get("reporting_currency") or "").upper() == unit:
                        rate = _kpi_lookup_fx_rate(
                            ticker_fx, unit, period_end, year, period
                        )
            if rate is not None and rate > 0:
                value = value * rate
                unit = "USD"
            # Missing FX: keep original currency/value, never fabricate 0 and
            # never divide company-wide totals by ADR ratio.
        key = (name, segment, unit)
        bucket = normalized.setdefault(key, {})
        current = bucket.get(year)
        if current is None or period_end >= str(current.get("period_end") or ""):
            bucket[year] = {"value": value, "is_annual": is_annual,
                            "period_end": period_end}
        years.add(year)
    if not years:
        return pd.DataFrame(columns=columns)
    latest_years = sorted(years)[-5:]
    records = []
    for (name, segment, unit), by_year in normalized.items():
        row = {"ตัวชี้วัด (KPI)": name, "กลุ่มธุรกิจ": segment, "หน่วย": unit}
        for year in latest_years:
            item = by_year.get(year)
            row[f"FY {year}"] = item.get("value") if item else None
        latest_items = [(year, by_year[year]) for year in latest_years
                        if year in by_year]
        if latest_items:
            latest_year, latest_item = latest_items[-1]
            prior_item = by_year.get(latest_year - 1)
            if prior_item and prior_item.get("value") not in (None, 0):
                row["YoY (%)"] = (latest_item["value"] / prior_item["value"] - 1.0) * 100.0
            else:
                row["YoY (%)"] = None
        if all(row.get(f"FY {year}") is None for year in latest_years):
            continue
        records.append(row)
    result = pd.DataFrame(records)
    ordered = ["ตัวชี้วัด (KPI)", "กลุ่มธุรกิจ", "หน่วย"] + [
        f"FY {year}" for year in latest_years
    ] + ["YoY (%)"]
    return result[ordered].sort_values(
        ["กลุ่มธุรกิจ", "ตัวชี้วัด (KPI)"], ignore_index=True
    )


def build_geographic_map_data(geo_rows: list[dict]) -> list[dict]:
    """Map SEC geographic labels to ISO-3 for Plotly choropleth.

    Country labels produce one row. Regional aggregates (Americas, EMEA,
    APAC, Europe, etc.) are expanded into their member ISO-3 rows while
    retaining the original SEC label and revenue/share for the tooltip.
    Unmapped labels remain in the result with ``iso3=None`` so the UI table
    can show them instead of dropping Other/Eliminations.
    """
    out: list[dict] = []
    for row in geo_rows or []:
        label = str(row.get("segment_name") or row.get("sec_region_label") or "").strip()
        key = _geo_key(label)
        share = row.get("pie_share_pct")
        if share is None:
            share = row.get("share_pct")
        base = {
            "sec_region_label": label,
            "revenue": row.get("revenue"),
            "share_pct": share,
            "yoy_pct": row.get("yoy_pct"),
            "period_end": row.get("period_end"),
        }
        if key == "greater china":
            members = ["CHN", "TWN", "HKG"]
        else:
            members = GEO_REGION_ISO3.get(key)
        if key in GEO_COUNTRY_ISO3 and not members:
            out.append({**base, "iso3": GEO_COUNTRY_ISO3[key],
                        "country_iso3": GEO_COUNTRY_ISO3[key],
                        "mapped": True, "region_expanded": False})
            continue
        if members:
            for code in members:
                out.append({**base, "iso3": code, "country_iso3": code,
                            "mapped": True, "region_expanded": True})
            continue
        out.append({**base, "iso3": None, "country_iso3": None,
                    "mapped": False, "region_expanded": False})
    return out


def _default_growth(analyst_growth: float | None, eps_cagr: float | None) -> tuple[float, str]:
    """Historical SEC CAGR first, then analyst growth; universal 3–20% cap."""
    if eps_cagr is not None and eps_cagr > 0:
        return min(max(eps_cagr, DCF_GROWTH_FLOOR), DCF_GROWTH_CAP), "EPS_CAGR_3Y"
    if analyst_growth is not None and analyst_growth > 0:
        return min(max(analyst_growth, DCF_GROWTH_FLOOR), DCF_GROWTH_CAP), "ANALYST_GROWTH"
    return DCF_GROWTH_FALLBACK, "DEFAULT_12PCT"


# ---------------------------------------------------------------------------
# Valuation
# ---------------------------------------------------------------------------


def _value_stock(conn, ticker: str, params: ValuationParams) -> StockValuation:
    ticker = ticker.upper()
    company = _company(conn, ticker)
    if company is None:
        raise KeyError(f"ticker not in companies table: {ticker}")
    company_sic_code = company["sic_code"] if "sic_code" in company.keys() else None
    company_sic_description = (
        company["sic_description"] if "sic_description" in company.keys() else None
    )
    bdc_company = is_bdc_company(
        ticker=ticker, sic_code=company_sic_code,
        sic_description=company_sic_description,
    )

    market = _latest_market(conn, ticker)
    price = _f(market["close_price_usd"]) if market is not None else None
    price_date = market["price_date"] if market is not None else None
    forward_eps = _f(market["forward_eps_usd"]) if market is not None else None
    analyst_growth = _f(market["growth_estimate"]) if market is not None else None
    beta = _f(market["beta"]) if market is not None else None

    metrics = {
        name: _latest_metric(conn, ticker, name)
        for name in (
            "ttm_eps_diluted", "ttm_fcf", "eps_cagr_3y", "eps_cagr_5y",
            "roic", "roe", "ttm_revenue", "ttm_operating_income", "ttm_net_income",
        )
    }
    ttm_eps = metrics["ttm_eps_diluted"]["value"]
    fcf_metric = metrics["ttm_fcf"]
    fcf_ttm_raw = fcf_metric["value"]
    try:
        fcf_inputs = json.loads(fcf_metric["inputs_json"]) if fcf_metric.get("inputs_json") else {}
    except (TypeError, ValueError):
        fcf_inputs = {}
    ttm_method = fcf_inputs.get("ttm_method")
    ttm_period_end = fcf_inputs.get("ttm_period_end")
    fcf_source = "TTM" if fcf_ttm_raw is not None else None
    fcf_ttm = fcf_ttm_raw
    if ttm_method == "FY_PROXY":
        fcf_source = "FY_PROXY"
    if fcf_ttm is None and ttm_method == "QUARTERS":
        fcf_ttm = _latest_fy(conn, ticker, "CF", "fcf")
        if fcf_ttm is not None:
            fcf_source = "FY_FALLBACK"
    sbc_annual = _latest_fy(conn, ticker, "CF", "stock_based_comp")
    sbc_ttm = (
        sbc_annual
        if fcf_source == "FY_FALLBACK"
        else (
            _rolling_ttm_value(conn, ticker, "CF", "stock_based_comp")
            or sbc_annual
        )
    )
    real_fcf_ttm = (
        fcf_ttm - sbc_ttm if fcf_ttm is not None and sbc_ttm is not None else None
    )
    effective_fcf_ttm = real_fcf_ttm if params.use_real_fcf else fcf_ttm
    revenue_ttm = metrics["ttm_revenue"]["value"]
    sbc_pct_revenue = (
        sbc_ttm / revenue_ttm * 100.0
        if sbc_ttm is not None and revenue_ttm is not None and revenue_ttm > 0
        else None
    )
    eps_cagr = metrics["eps_cagr_3y"]["value"]
    eps_cagr_5y = metrics["eps_cagr_5y"]["value"]
    eps_series = _split_eps_series(conn, ticker)
    adjusted_eps_cagr = _cagr_from_series(eps_series, 3)
    adjusted_eps_cagr_5y = _cagr_from_series(eps_series, 5)
    if adjusted_eps_cagr is not None:
        eps_cagr = adjusted_eps_cagr
    if adjusted_eps_cagr_5y is not None:
        eps_cagr_5y = adjusted_eps_cagr_5y

    notes: dict[str, str] = {}
    if fcf_source == "FY_FALLBACK":
        notes["fcf_ttm"] = "FY_FALLBACK"

    trailing_pe = compute_pe(price, ttm_eps)
    if trailing_pe is None:
        notes["trailing_pe"] = "EPS_MISSING_OR_NONPOSITIVE" if (ttm_eps is None or ttm_eps <= 0) else "PRICE_MISSING"

    forward_pe = compute_pe(price, forward_eps)
    if forward_pe is None:
        notes["forward_pe"] = "EPS_MISSING_OR_NONPOSITIVE" if (forward_eps is None or forward_eps <= 0) else "PRICE_MISSING"

    trailing_peg = compute_peg(trailing_pe, eps_cagr)
    if trailing_peg is None:
        notes["trailing_peg"] = "GROWTH_MISSING_OR_NONPOSITIVE"

    forward_peg = compute_peg(forward_pe, analyst_growth)
    if forward_peg is None:
        notes["forward_peg"] = "ANALYST_GROWTH_MISSING" if analyst_growth is None else "GROWTH_MISSING_OR_NONPOSITIVE"

    model = normalize_capital_model(str(company["capital_model"]))
    dcf_value = None
    assumptions: dict = {}
    net_debt_value, debt_reason = _net_debt(conn, ticker)
    shares_value = _shares_for_valuation(conn, ticker, company, market)
    if model not in DCF_MODELS:
        notes["dcf_value"] = "MODEL_NOT_MEANINGFUL"
        if model == "utility":
            # Keep legacy DCF Fair Value disabled, but expose the real CAPM
            # inputs so the read-only DCF audit can show WACC / K_e / K_d.
            rf_percent = _latest_macro(conn, "DGS10")
            rf = rf_percent / 100.0 if rf_percent is not None else None
            assumptions = {
                "rf": rf,
                "beta": params.beta_override if params.beta_override is not None else beta,
                "erp": params.erp,
                "discount_source": "rf + beta × ERP",
            }
    else:
        net_debt_value, debt_reason = _net_debt(conn, ticker)
        rf_percent = _latest_macro(conn, "DGS10")
        rf = rf_percent / 100.0 if rf_percent is not None else None
        discount = params.discount_rate
        if discount is None and rf is not None:
            effective_beta = params.beta_override if params.beta_override is not None else (beta if beta is not None else 1.0)
            discount = rf + effective_beta * params.erp
            assumptions["discount_source"] = "rf + beta × ERP"
        elif discount is None:
            notes["dcf_value"] = "RISK_FREE_MISSING"
        else:
            assumptions["discount_source"] = "UI_OVERRIDE"
        if discount is not None:
            discount = min(max(discount, DCF_DISCOUNT_FLOOR), DCF_DISCOUNT_CAP)

        if params.growth_rate is not None:
            growth = min(max(float(params.growth_rate), DCF_GROWTH_FLOOR), DCF_GROWTH_CAP)
            growth_source = "UI_OVERRIDE"
        else:
            growth, growth_source = _default_growth(analyst_growth, eps_cagr)

        dcf_fcf = effective_fcf_ttm
        if params.use_real_fcf and real_fcf_ttm is None:
            notes["real_fcf_ttm"] = "SBC_MISSING"
        if "dcf_value" not in notes:
            dcf_value, dcf_reason = dcf_value_per_share(
                fcf=dcf_fcf,
                net_debt=net_debt_value,
                shares=shares_value,
                growth=growth,
                terminal_growth=params.terminal_growth,
                discount=discount,
                years=int(params.years),
            )
            if dcf_reason is not None:
                notes["dcf_value"] = dcf_reason
            assumptions.update(
                {
                    "fcf_ttm": dcf_fcf,
                    "fcf_source": ("REAL_FCF_SBC" if params.use_real_fcf and real_fcf_ttm is not None
                                     else ("FY_FALLBACK" if fcf_source == "FY_FALLBACK" else "FCF")),
                    "sbc_ttm": sbc_ttm,
                    "real_fcf_ttm": real_fcf_ttm,
                    "net_debt": net_debt_value,
                    "shares": shares_value,
                    "growth": growth,
                    "growth_source": growth_source,
                    "terminal_growth": params.terminal_growth,
                    "discount_rate": discount,
                    "years": int(params.years),
                    "beta": params.beta_override if params.beta_override is not None else beta,
                    "rf": rf,
                    "erp": params.erp,
                }
            )
            if debt_reason is not None and dcf_value is None and "dcf_value" not in notes:
                notes["dcf_value"] = debt_reason

    aaa_yield = _latest_macro(conn, "AAA")
    eps_for_graham = params.eps_override if params.eps_override is not None else ttm_eps
    historical_growth = eps_cagr_5y if eps_cagr_5y is not None else eps_cagr
    raw_graham_growth = None
    if params.graham_growth is not None:
        raw_graham_growth = float(params.graham_growth)
        graham_growth_pct = min(max(raw_graham_growth, GRAHAM_GROWTH_FLOOR),
                                GRAHAM_GROWTH_CAP)
    elif historical_growth is not None:
        raw_graham_growth = historical_growth * 100.0
        graham_growth_pct = (GRAHAM_GROWTH_FALLBACK if raw_graham_growth <= 0
                             else min(max(raw_graham_growth, GRAHAM_GROWTH_FLOOR),
                                      GRAHAM_GROWTH_CAP))
    else:
        graham_growth_pct = GRAHAM_GROWTH_FALLBACK
    graham_high_growth_warning = (
        raw_graham_growth is not None and raw_graham_growth > GRAHAM_GROWTH_CAP
    )

    graham_value = graham_revised(eps_for_graham, graham_growth_pct, aaa_yield)
    if graham_value is None:
        if eps_for_graham is None or eps_for_graham <= 0:
            notes["graham_value"] = "EPS_MISSING_OR_NONPOSITIVE"
        elif aaa_yield is None:
            notes["graham_value"] = "AAA_YIELD_MISSING"
        elif graham_growth_pct is None or graham_growth_pct <= -4.0:
            notes["graham_value"] = "GRAHAM_GROWTH_MISSING"

    if model not in GRAHAM_MODELS:
        graham_value = None
        graham_growth_pct = None
        notes["graham_value"] = "MODEL_NOT_APPLICABLE"
    mos = margin_of_safety(dcf_value, price)
    if mos is None and "dcf_value" not in notes:
        notes["margin_of_safety"] = "INTRINSIC_MISSING"

    # --- Valuation multiples / quality ratios (SEC data only) -------------
    market_cap_shares = _market_cap_shares(conn, ticker, company, market)
    market_cap = (
        price * market_cap_shares
        if price is not None and market_cap_shares is not None and market_cap_shares > 0
        else None
    )
    revenue = metrics["ttm_revenue"]["value"] or _latest_fy(conn, ticker, "IS", "revenue")
    net_income = metrics["ttm_net_income"]["value"] or _latest_fy(conn, ticker, "IS", "net_income")
    operating_income = (
        metrics["ttm_operating_income"]["value"]
        or _rolling_ttm_value(conn, ticker, "IS", "operating_income")
        or _latest_fy(conn, ticker, "IS", "operating_income")
    )
    dividends_paid = _latest_fy(conn, ticker, "CF", "dividends_paid")
    buybacks = _latest_fy(conn, ticker, "CF", "buybacks")
    short_debt = _latest_bs(conn, ticker, "short_term_debt")
    long_debt = _latest_bs(conn, ticker, "long_term_debt")
    total_debt = (
        (short_debt or 0.0) + (long_debt or 0.0)
        if short_debt is not None or long_debt is not None else None
    )
    cash = _latest_bs(conn, ticker, "cash_and_equivalents")
    equity = _latest_bs(conn, ticker, "total_equity")
    income_tax = _latest_fy(conn, ticker, "IS", "income_tax_expense")
    pretax_income = _latest_fy(conn, ticker, "IS", "pretax_income")
    da = None
    for da_item in ("depreciation_amortization", "depreciation_and_amortization", "da"):
        da = (_latest_fy(conn, ticker, "CF", da_item)
              or _latest_fy(conn, ticker, "IS", da_item))
        if da is not None:
            break

    gross_profit = _latest_fy(conn, ticker, "IS", "gross_profit")
    if gross_profit is None and revenue is not None:
        cost = _latest_fy(conn, ticker, "IS", "cost_of_revenue")
        gross_profit = revenue - cost if cost is not None else None
    interest_income = _ttm_line(conn, ticker, "IS", "interest_income")
    interest_expense = _ttm_line(conn, ticker, "IS", "interest_expense")
    provision_credit_losses = _ttm_line(conn, ticker, "IS", "provision_credit_losses")
    premiums_earned = _ttm_line(conn, ticker, "IS", "premiums_earned")
    policy_claims_benefits = _ttm_line(conn, ticker, "IS", "policy_claims_benefits")
    net_interest_income = (
        interest_income - interest_expense
        if interest_income is not None and interest_expense is not None else None
    )
    assets_current, assets_prior = _latest_bs_pair(conn, ticker, "total_assets")
    avg_assets = (
        (assets_current + assets_prior) / 2.0
        if assets_current is not None and assets_prior is not None else assets_current
    )
    ocf_ttm = _ttm_line(conn, ticker, "CF", "ocf")
    capex_ttm = _ttm_line(conn, ticker, "CF", "capex")
    dividends_ttm = _ttm_line(conn, ticker, "CF", "dividends_paid")
    buybacks_ttm = _ttm_line(conn, ticker, "CF", "buybacks")
    da_ttm = _ttm_line(conn, ticker, "CF", "depreciation_amortization")
    real_estate_assets = _latest_bs(conn, ticker, "real_estate_assets")
    ffo_ttm = (
        net_income + da_ttm
        if net_income is not None and da_ttm is not None else None
    )
    affo_ttm = (
        ffo_ttm - capex_ttm
        if ffo_ttm is not None and capex_ttm is not None else ffo_ttm
    )
    dividend_years = conn.execute(
        "SELECT COUNT(DISTINCT fiscal_year) FROM canonical_financials"
        " WHERE ticker=? AND statement_type='CF' AND line_item='dividends_paid'"
        " AND period_type='Y' AND value_usd > 0",
        (ticker,),
    ).fetchone()[0]
    prior_equity = _latest_bs_pair(conn, ticker, "total_equity")[1]
    shares_local = _latest_fy(conn, ticker, "IS", "shares_diluted_wa")
    prior_shares = None
    try:
        prior_shares_row = conn.execute(
            "SELECT value_usd FROM canonical_financials WHERE ticker=? AND statement_type='IS'"
            " AND line_item='shares_diluted_wa' AND period_type='Y' AND value_usd IS NOT NULL"
            " ORDER BY period_end_date DESC LIMIT 1 OFFSET 1",
            (ticker,),
        ).fetchone()
        prior_shares = float(prior_shares_row[0]) if prior_shares_row else None
    except (TypeError, ValueError):
        prior_shares = None
    bvps_growth_pct = None
    if (equity is not None and prior_equity is not None
            and shares_local and prior_shares and equity > 0 and prior_equity > 0):
        bvps_growth_pct = ((equity / shares_local) / (prior_equity / prior_shares) - 1.0) * 100.0

    enterprise_value = None
    ebitda = None
    ev_to_ebitda = None
    pb_ratio = None
    ps_ratio = None
    p_fcf = None
    fcf_yield_pct = None
    roic_pct = None
    roe_pct = None
    de_ratio = None
    dividend_yield_pct = None
    roa_pct = None
    nim_pct = None
    gross_margin_pct = None
    operating_margin_pct = None
    capex_to_revenue_pct = None
    ocf_yield_pct = None
    ocf_to_debt = None
    interest_coverage = None
    p_ffo = None
    p_affo = None
    affo_payout_pct = None
    net_debt_to_ebitda = None

    # --- Common SEC-derived margins and ratios ---------------------------
    if revenue is not None and revenue > 0:
        if gross_profit is not None:
            gross_margin_pct = gross_profit / revenue * 100.0
        if operating_income is not None:
            operating_margin_pct = operating_income / revenue * 100.0
        if capex_ttm is not None:
            capex_to_revenue_pct = capex_ttm / revenue * 100.0
    if avg_assets is not None and avg_assets > 0:
        if net_income is not None:
            roa_pct = net_income / avg_assets * 100.0
        if net_interest_income is not None:
            nim_pct = net_interest_income / avg_assets * 100.0
    if market_cap is not None and equity is not None and equity > 0:
        pb_ratio = market_cap / equity
    if market_cap is not None and revenue is not None and revenue > 0:
        ps_ratio = market_cap / revenue
    if net_income is not None and equity is not None and equity > 0:
        roe_pct = net_income / equity * 100.0
    if total_debt is not None and equity is not None and equity > 0:
        de_ratio = total_debt / equity
    if operating_income is not None and interest_expense is not None and interest_expense > 0:
        interest_coverage = operating_income / interest_expense
    if ocf_ttm is not None and market_cap is not None and market_cap > 0:
        ocf_yield_pct = ocf_ttm / market_cap * 100.0
    if ocf_ttm is not None and total_debt is not None and total_debt > 0:
        ocf_to_debt = ocf_ttm / total_debt
    dividends_for_yield = dividends_ttm if dividends_ttm is not None else dividends_paid
    if dividends_for_yield is not None and market_cap is not None:
        dividend_yield_pct = dividends_for_yield / market_cap * 100.0
    if model in DCF_MODELS:
        if market_cap is None:
            notes["enterprise_value"] = "MARKET_CAP_MISSING"
        elif total_debt is None:
            notes["enterprise_value"] = "DEBT_MISSING"
        elif cash is None:
            notes["enterprise_value"] = "CASH_MISSING"
        else:
            enterprise_value = compute_enterprise_value(market_cap, total_debt, cash)
        if operating_income is None:
            notes["ebitda"] = "OPERATING_INCOME_MISSING"
        elif da is None:
            notes["ebitda"] = "DA_MISSING"
        else:
            ebitda = operating_income + da
        if enterprise_value is None or ebitda is None:
            notes["ev_to_ebitda"] = (notes.get("enterprise_value") or notes.get("ebitda")
                                     or "INPUT_MISSING")
        elif ebitda <= 0:
            notes["ev_to_ebitda"] = "EBITDA_NOT_POSITIVE"
        else:
            ev_to_ebitda = compute_ev_to_ebitda(enterprise_value, ebitda)
    elif model == "utility":
        if market_cap is not None and total_debt is not None and cash is not None:
            enterprise_value = compute_enterprise_value(market_cap, total_debt, cash)
        if operating_income is not None and da is not None:
            ebitda = operating_income + da
        if enterprise_value is not None and ebitda is not None and ebitda > 0:
            ev_to_ebitda = enterprise_value / ebitda
    else:
        for key in ("enterprise_value", "ebitda", "ev_to_ebitda", "ps_ratio",
                    "p_fcf", "fcf_yield_pct", "roic_pct", "de_ratio"):
            notes[key] = "BANK_MODEL_NOT_APPLICABLE" if model in FINANCIAL_MODELS else "MODEL_NOT_APPLICABLE"
        if model in FINANCIAL_MODELS:
            ps_ratio = None
            de_ratio = None

    if model in {"asset_light", "asset_heavy"}:
        if market_cap is None:
            notes["p_fcf"] = "MARKET_CAP_MISSING"
        elif effective_fcf_ttm is None:
            notes["p_fcf"] = "FCF_MISSING"
        elif effective_fcf_ttm <= 0:
            notes["p_fcf"] = "FCF_NOT_POSITIVE"
        else:
            p_fcf = market_cap / effective_fcf_ttm
        if effective_fcf_ttm is None or market_cap is None:
            notes["fcf_yield_pct"] = "FCF_OR_MARKET_CAP_MISSING"
        else:
            fcf_yield_pct = effective_fcf_ttm / market_cap * 100.0
        tax_rate = None
        if income_tax is not None and pretax_income is not None and pretax_income > 0:
            tax_rate = income_tax / pretax_income
        invested_capital = None
        if total_debt is not None and equity is not None and cash is not None:
            invested_capital = total_debt + equity - cash
        if operating_income is None:
            notes["roic_pct"] = "OPERATING_INCOME_MISSING"
        elif tax_rate is None:
            notes["roic_pct"] = "TAX_RATE_MISSING"
        elif invested_capital is None:
            notes["roic_pct"] = "INVESTED_CAPITAL_MISSING"
        elif invested_capital <= 0:
            notes["roic_pct"] = "INVESTED_CAPITAL_NOT_POSITIVE"
        else:
            roic_pct = operating_income * (1.0 - tax_rate) / invested_capital * 100.0
    elif model == "reit":
        trailing_pe = None
        notes["trailing_pe"] = "MODEL_NOT_APPLICABLE"
        if operating_income is not None and da is not None:
            ebitda = operating_income + da
        if market_cap is not None and ffo_ttm is not None and ffo_ttm > 0:
            p_ffo = market_cap / ffo_ttm
        if market_cap is not None and affo_ttm is not None and affo_ttm > 0:
            p_affo = market_cap / affo_ttm
        if dividends_for_yield is not None and affo_ttm is not None and affo_ttm > 0:
            affo_payout_pct = dividends_for_yield / affo_ttm * 100.0
        if net_debt_value is not None and ebitda is not None and ebitda > 0:
            net_debt_to_ebitda = net_debt_value / ebitda

    if model != "unclassified":
        if net_debt_value is not None and ebitda is not None and ebitda > 0:
            net_debt_to_ebitda = net_debt_value / ebitda

    dcf_margin_of_safety_pct = mos
    dcf_verdict = classify_mos_verdict(dcf_margin_of_safety_pct)
    graham_mos = margin_of_safety(graham_value, price)
    graham_verdict = classify_mos_verdict(graham_mos)
    multiples_score, multiples_verdict = multiples_quality_score(
        trailing_pe=trailing_pe,
        ev_to_ebitda=ev_to_ebitda,
        fcf_yield_pct=fcf_yield_pct,
        roic_pct=roic_pct,
        roe_pct=roe_pct,
        de_ratio=de_ratio,
        pb_ratio=pb_ratio,
        dividend_yield_pct=dividend_yield_pct,
        capital_model=model,
    )
    fcf_margin_pct = (
        effective_fcf_ttm / revenue * 100.0
        if effective_fcf_ttm is not None and revenue is not None and revenue > 0 else None
    )
    net_margin_pct = (
        net_income / revenue * 100.0
        if net_income is not None and revenue is not None and revenue > 0 else None
    )
    net_debt_to_op_income = (
        (total_debt - cash) / operating_income
        if total_debt is not None and cash is not None
        and operating_income is not None and operating_income > 0 else None
    )
    annual = _annual_data(conn, ticker)

    # --- Capital-model specific intrinsic models -------------------------
    primary_model = "DCF (Real FCF)"
    primary_intrinsic = dcf_value
    primary_mos = margin_of_safety(primary_intrinsic, price)
    justified_pb = None
    justified_pb_value = None
    ddm_value = None
    ev_ebitda_value = None
    p_ffo_value = None
    group_assumptions: dict = {}
    rf_group_pct = _latest_macro(conn, "DGS10")
    rf_group = rf_group_pct / 100.0 if rf_group_pct is not None else None
    coe = params.cost_of_equity if params.cost_of_equity is not None else params.discount_rate
    if coe is None and rf_group is not None:
        effective_beta = params.beta_override if params.beta_override is not None else (beta if beta is not None else 1.0)
        coe = rf_group + effective_beta * params.erp
    coe_pct = min(max((coe if coe is not None else 0.10) * 100.0,
                      DCF_DISCOUNT_FLOOR * 100.0),
                  DCF_DISCOUNT_CAP * 100.0)
    group_growth_pct = ((params.group_growth if params.group_growth is not None
                         else params.terminal_growth) * 100.0)
    roe_for_group = (params.roe_override if params.roe_override is not None
                     else (average_roe_pct(annual, 3) if model == "insurance"
                           else roe_pct))
    bvps = equity / shares_value if equity is not None and shares_value and shares_value > 0 else None
    dps = (dividends_ttm / shares_value
           if dividends_ttm is not None and shares_value and shares_value > 0 else None)
    dps_next = dps * (1.0 + group_growth_pct / 100.0) if dps is not None else None

    if model in {"bank", "insurance"}:
        pb_target = params.target_pb
        if pb_target is None:
            pb_target = justified_pb_ratio(roe_for_group, coe_pct, group_growth_pct)
        justified_pb = pb_target
        justified_pb_value = (bvps * pb_target
                              if bvps is not None and pb_target is not None else None)
        ddm_value = gordon_growth_value(dps_next, coe_pct, group_growth_pct)
        primary_model = "Justified P/B"
        primary_intrinsic = justified_pb_value if justified_pb_value is not None else (
            graham_value if model == "insurance" else ddm_value
        )
        group_assumptions = {
            "cost_of_equity_pct": coe_pct, "growth_pct": group_growth_pct,
            "roe_pct": roe_for_group, "bvps": bvps, "dps_next": dps_next,
            "target_pb": pb_target,
        }
    elif model == "utility":
        ev_ebitda_value = ev_ebitda_equity_value(
            ebitda, params.target_ev_ebitda, net_debt_value, shares_value
        )
        ddm_value = gordon_growth_value(dps_next, coe_pct, group_growth_pct)
        primary_model = "Gordon Growth DDM"
        primary_intrinsic = ddm_value if ddm_value is not None else ev_ebitda_value
        group_assumptions = {
            "cost_of_equity_pct": coe_pct, "growth_pct": group_growth_pct,
            "dps_next": dps_next, "target_ev_ebitda": params.target_ev_ebitda,
        }
    elif model == "reit":
        p_ffo_value = p_ffo_equity_value(
            ffo_ttm, params.target_p_ffo, shares_value
        )
        ddm_value = gordon_growth_value(dps_next, coe_pct, group_growth_pct)
        primary_model = "P/Proxy-FFO"
        primary_intrinsic = p_ffo_value if p_ffo_value is not None else ddm_value
        group_assumptions = {
            "cost_of_equity_pct": coe_pct, "growth_pct": group_growth_pct,
            "dps_next": dps_next, "target_p_ffo": params.target_p_ffo,
            "proxy_ffo": ffo_ttm,
        }
    else:
        primary_model = "DCF (Real FCF)"
        primary_intrinsic = dcf_value
        group_assumptions = {"fcf_source": "REAL_FCF" if params.use_real_fcf else "FCF"}

    primary_mos = margin_of_safety(primary_intrinsic, price)
    primary_verdict = classify_mos_verdict(primary_mos)

    roiic_3y_pct, roiic_5y_pct = _roiic_values(annual)
    dso_days, dio_days, dpo_days, ccc_days = _ccc_values(annual, model)
    ffo_series: dict[int, float] = {}
    for year, values in annual.items():
        if values.get("net_income") is not None and values.get("depreciation_amortization") is not None:
            ffo_series[year] = (
                values["net_income"] + values["depreciation_amortization"]
            )
    ffo_growth_value = _cagr_from_series(ffo_series, 3)
    ffo_growth_pct = ffo_growth_value * 100.0 if ffo_growth_value is not None else None
    cagr_3y = {
        "revenue": _cagr_from_series(
            {year: values["revenue"] for year, values in annual.items() if "revenue" in values}, 3),
        "operating_income": _cagr_from_series(
            {year: values["operating_income"] for year, values in annual.items()
             if "operating_income" in values}, 3),
        "eps_diluted": adjusted_eps_cagr,
        "fcf": _cagr_from_series(
            {year: values["fcf"] for year, values in annual.items() if "fcf" in values}, 3),
    }
    cagr_5y = {
        "revenue": _cagr_from_series(
            {year: values["revenue"] for year, values in annual.items() if "revenue" in values}, 5),
        "operating_income": _cagr_from_series(
            {year: values["operating_income"] for year, values in annual.items()
             if "operating_income" in values}, 5),
        "eps_diluted": adjusted_eps_cagr_5y,
        "fcf": _cagr_from_series(
            {year: values["fcf"] for year, values in annual.items() if "fcf" in values}, 5),
    }
    quality_score_pct, quality_verdict = quality_score(
        roic_pct=roic_pct,
        roe_pct=roe_pct,
        fcf_margin_pct=fcf_margin_pct,
        net_debt_to_op_income=net_debt_to_op_income,
        net_margin_pct=net_margin_pct,
        capital_model=model,
        gross_margin_pct=gross_margin_pct,
        operating_margin_pct=operating_margin_pct,
        sbc_pct_revenue=sbc_pct_revenue,
        de_ratio=de_ratio,
        capex_to_revenue_pct=capex_to_revenue_pct,
        ccc_days=ccc_days,
        roa_pct=roa_pct,
        nim_pct=nim_pct,
        dividend_years=dividend_years,
        interest_coverage=interest_coverage,
        ocf_to_debt=ocf_to_debt,
        ffo_growth_pct=ffo_growth_pct,
        affo_payout_pct=affo_payout_pct,
        net_debt_to_ebitda=net_debt_to_ebitda,
        bvps_growth_pct=bvps_growth_pct,
    )
    valuation_score_pct, valuation_verdict = valuation_score(
        trailing_pe=trailing_pe,
        ev_to_ebitda=ev_to_ebitda,
        fcf_yield_pct=fcf_yield_pct,
        pb_ratio=pb_ratio,
        dividend_yield_pct=dividend_yield_pct,
        capital_model=model,
        p_fcf=p_fcf,
        ocf_yield_pct=ocf_yield_pct,
        p_ffo=p_ffo,
        p_affo=p_affo,
    )
    if graham_mos is None and graham_value is None and "graham_value" not in notes:
        notes["graham_margin_of_safety_pct"] = "INTRINSIC_MISSING"

    references: dict[str, str] = {}
    ttm_reference = _metric_reference(conn, ticker, "ttm_eps_diluted", "eps_diluted")
    if ttm_reference:
        references["ttm_eps"] = ttm_reference
        references["trailing_pe"] = ttm_reference
    fcf_reference = _metric_reference(conn, ticker, "ttm_fcf", "fcf")
    if fcf_reference:
        references["dcf"] = fcf_reference
        references["fcf"] = fcf_reference

    return StockValuation(
        ticker=ticker,
        company_name=str(company["company_name"]),
        capital_model=model,
        price=price,
        price_date=price_date,
        ttm_eps=ttm_eps,
        forward_eps=forward_eps,
        trailing_pe=trailing_pe,
        forward_pe=forward_pe,
        eps_cagr_3y=eps_cagr,
        analyst_growth_3y=analyst_growth,
        trailing_peg=trailing_peg,
        forward_peg=forward_peg,
        fcf_ttm=fcf_ttm,
        fcf_ttm_raw=fcf_ttm_raw,
        fcf_source=fcf_source,
        effective_fcf_ttm=effective_fcf_ttm,
        ttm_method=ttm_method,
        ttm_period_end=ttm_period_end,
        net_interest_income=net_interest_income,
        interest_income_ttm=interest_income,
        interest_expense_ttm=interest_expense,
        provision_credit_losses_ttm=provision_credit_losses,
        premiums_earned_ttm=premiums_earned,
        policy_claims_benefits_ttm=policy_claims_benefits,
        real_estate_assets=real_estate_assets,
        roa_pct=roa_pct,
        nim_pct=nim_pct,
        gross_margin_pct=gross_margin_pct,
        operating_margin_pct=operating_margin_pct,
        capex_to_revenue_pct=capex_to_revenue_pct,
        ocf_yield_pct=ocf_yield_pct,
        ocf_to_debt=ocf_to_debt,
        interest_coverage=interest_coverage,
        ffo_ttm=ffo_ttm,
        affo_ttm=affo_ttm,
        p_ffo=p_ffo,
        p_affo=p_affo,
        affo_payout_pct=affo_payout_pct,
        net_debt_to_ebitda=net_debt_to_ebitda,
        dividend_years=dividend_years,
        bvps_growth_pct=bvps_growth_pct,
        net_debt=net_debt_value,
        shares=shares_value,
        dcf_value=dcf_value,
        dcf_assumptions=assumptions,
        graham_value=graham_value,
        graham_eps=eps_for_graham,
        graham_growth_pct=graham_growth_pct,
        aaa_yield=aaa_yield,
        margin_of_safety=primary_mos,
        roic=metrics["roic"]["value"],
        roe=metrics["roe"]["value"],
        enterprise_value=enterprise_value,
        ebitda=ebitda,
        depreciation_amortization=da,
        ev_to_ebitda=ev_to_ebitda,
        pb_ratio=pb_ratio,
        ps_ratio=ps_ratio,
        p_fcf=p_fcf,
        fcf_yield_pct=fcf_yield_pct,
        fcf_margin_pct=fcf_margin_pct,
        roic_pct=roic_pct,
        roe_pct=roe_pct,
        de_ratio=de_ratio,
        dividend_yield_pct=dividend_yield_pct,
        dcf_margin_of_safety_pct=dcf_margin_of_safety_pct,
        dcf_verdict=dcf_verdict,
        roiic_3y_pct=roiic_3y_pct,
        roiic_5y_pct=roiic_5y_pct,
        real_fcf_ttm=real_fcf_ttm,
        sbc_ttm=sbc_ttm,
        sbc_pct_revenue=sbc_pct_revenue,
        dso_days=dso_days,
        dio_days=dio_days,
        dpo_days=dpo_days,
        ccc_days=ccc_days,
        cagr_3y=cagr_3y,
        cagr_5y=cagr_5y,
        multiples_quality_score_pct=multiples_score,
        multiples_verdict=multiples_verdict,
        quality_score_pct=quality_score_pct,
        quality_verdict=quality_verdict,
        valuation_score_pct=valuation_score_pct,
        valuation_verdict=valuation_verdict,
        graham_ttm_eps=eps_for_graham,
        graham_growth_g=graham_growth_pct,
        graham_aaa_yield=aaa_yield,
        graham_margin_of_safety_pct=graham_mos,
        graham_verdict=graham_verdict,
        graham_high_growth_warning=graham_high_growth_warning,
        primary_valuation_model=primary_model,
        primary_intrinsic_value=primary_intrinsic,
        primary_margin_of_safety_pct=primary_mos,
        primary_verdict=primary_verdict,
        justified_pb=justified_pb,
        justified_pb_value=justified_pb_value,
        ddm_value=ddm_value,
        ev_ebitda_value=ev_ebitda_value,
        p_ffo_value=p_ffo_value,
        group_assumptions=group_assumptions,
        references=references,
        notes=notes,
        is_bdc=bdc_company,
        capital_model_label=format_capital_model(
            model, ticker=ticker, sic_code=company_sic_code,
            sic_description=company_sic_description,
        ),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def value_stock(
    ticker: str, params: ValuationParams | None = None, db_path: str | Path | None = None
) -> StockValuation:
    params = params or ValuationParams()
    conn = _open(db_path)
    try:
        return _value_stock(conn, ticker, params)
    finally:
        conn.close()


def value_all(
    params: ValuationParams | None = None, db_path: str | Path | None = None
) -> list[StockValuation]:
    params = params or ValuationParams()
    conn = _open(db_path)
    try:
        tickers = [row[0] for row in conn.execute(
            "SELECT ticker FROM companies WHERE is_active=1 ORDER BY ticker")]
        return [_value_stock(conn, ticker, params) for ticker in tickers]
    finally:
        conn.close()


def rank_stocks(
    criterion: str = "margin_of_safety",
    params: ValuationParams | None = None,
    db_path: str | Path | None = None,
) -> list[dict]:
    """จัดอันดับหุ้นทุกตัวใน DB ตาม criterion (None อยู่ท้ายเสมอ)"""
    if criterion not in RANKING_CRITERIA:
        raise ValueError(f"unknown ranking criterion: {criterion!r}")
    field_name, descending = RANKING_CRITERIA[criterion]
    valuations = value_all(params, db_path)

    present = [item for item in valuations if getattr(item, field_name) is not None]
    missing = [item for item in valuations if getattr(item, field_name) is None]
    present.sort(key=lambda item: getattr(item, field_name), reverse=descending)

    return [
        {
            "rank": index,
            "ticker": item.ticker,
            "criterion": criterion,
            "value": getattr(item, field_name),
            "price": item.price,
            "capital_model": item.capital_model,
            "na_reason": item.notes.get(field_name),
        }
        for index, item in enumerate(present + missing, start=1)
    ]


__all__ = [
    "ValuationParams",
    "StockValuation",
    "compute_pe",
    "compute_enterprise_value",
    "compute_ev_to_ebitda",
    "classify_mos_verdict",
    "evaluate_buy_zone",
    "format_capital_model",
    "normalize_capital_model",
    "compute_segment_analysis",
    "compute_geographical_revenue",
    "compute_geographic_revenue",
    "compute_segment_operating_margin",
    "compute_segment_operating_income",
    "compute_financial_income_breakdown",
    "get_ratio_definitions",
    "build_ai_analysis_context",
    "build_geographic_map_data",
    "sort_geographic_rows",
    "format_operational_kpis",
    "classify_quality_verdict",
    "classify_valuation_verdict",
    "classify_multiples_verdict",
    "quality_score",
    "valuation_score",
    "multiples_quality_score",
    "compute_peg",
    "graham_revised",
    "margin_of_safety",
    "compute_roiic",
    "justified_pb_ratio",
    "build_price_zones",
    "dcf_relative_growth",
    "calculate_dcf_fair_value",
    "calculate_sector_fair_value",
    "historical_median_multiples",
    "simulate_dcf_scales",
    "format_graham_comparison",
    "simulate_graham_scales",
    "DCF_STANDARD_SCENARIOS",
    "DCF_STANDARD_GROWTH_AXIS",
    "DCF_STANDARD_DISCOUNT_AXIS",
    "GRAHAM_STANDARD_GROWTH_SCALES",
    "gordon_growth_value",
    "ev_ebitda_equity_value",
    "p_ffo_equity_value",
    "average_roe_pct",
    "dcf_value_per_share",
    "value_stock",
    "value_all",
    "rank_stocks",
    "RANKING_CRITERIA",
]
