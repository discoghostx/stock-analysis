"""Canonical & Normalization Layer — Step 3.

แปลงข้อมูลดิบจาก SEC (รูปแบบ XBRL facts) ให้เป็น CanonicalFact ที่สะอาด
พร้อม INSERT ลงตาราง ``canonical_financials`` (ยังไม่เขียน DB ในขั้นนี้)

กฎที่ implement (AGENT_ENTRYPOINT.md + specs/01_Technical_Spec.md):
- G1  YTD-to-Standalone   : 3M/6M/9M/12M → งวดเดี่ยว (Q1–Q4, H1/H2, FY)  §7.1
- G2  Sign normalization  : abs() เฉพาะ capex / dividends_paid / buybacks / interest_expense
- G3  ADR currency + ratio: IS/CF ใช้ period-average FX, BS ใช้ period-end FX
                            reporting_currency == 'USD' → fx = 1.0 (FX_FORCED_USD)
                            adr_ratio คูณเฉพาะ per-share (EPS, BVPS) — I-1
- G4  6-K HTML            : ocf/fcf เป็น NULL ได้ + flag '6K_HTML_UNAUDITED' — I-8
- G5  Non-calendar FY     : อ้าง period_end_date + duration_days; ใช้ dei focus ถ้ามี
- G6  Capital models      : gross_profit = revenue − cogs,
                            operating_income = pretax_income + interest_expense
                            เฉพาะ model standard; bank/insurance/reit ห้าม derive — I-7
- I-3 H/9M                : รองรับ ADR ที่รายงานครึ่งปี/9 เดือน
- I-4 FY proxy TTM        : ``compute_ttm`` ใช้ FY + flag 'FY_PROXY_TTM' เมื่องบปีเดียว
- I-5 FX basis            : average (IS/CF) / period-end (BS)
- I-6 PEG                 : แยก trailing/forward ที่ metrics layer (module นี้ไม่คำนวณ PEG)

ข้อจำกัดที่ตั้งใจ:
- pure functions, stdlib only, no network, no DB writes
- ไม่เดาค่า: ข้อมูลขาด → value = None + quality flag
- ``de_cumulation`` ใช้ค่า enum ที่มีใน DB เท่านั้น (NONE/DIRECT_QUARTER/YTD_DIFF/
  Q4_DERIVED/FY_DIRECT); ครึ่งปีที่รายงานมาตรง ๆ ใช้ 'NONE' (ไม่มี DIRECT_HALF
  ใน schema — จะเพิ่มได้ต่อเมื่อ Owner อนุมัติแก้ schema)
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# Geographical dimension normalization (StatementGeographicalAxis)
# ---------------------------------------------------------------------------

GEOGRAPHY_MEMBER_ALIASES = {
    "unitedstates": "United States",
    "unitedstatesofamerica": "United States",
    "us": "United States",
    "usa": "United States",
    "china": "China",
    "chinaincludinghongkong": "China",
    "chinaincludinghongkongandmacau": "China",
    "greaterchina": "China",
    "cn": "China",
    "singapore": "Singapore",
    "sg": "Singapore",
    "taiwan": "Taiwan",
    "tw": "Taiwan",
    "other": "Other",
    "othercountries": "Other",
    "otherforeigncountries": "Other",
    "allother": "Other",
    "allothercountries": "Other",
    "allothergeographies": "Other",
    "americas": "Americas",
    "northamerica": "North America",
    "latinamerica": "Latin America",
    "asia": "Asia",
    "asiapacific": "Asia Pacific",
    "apac": "Asia Pacific",
    "emea": "EMEA",
    "europe": "Europe",
    "middleeast": "Middle East",
    "middleeastandafrica": "Middle East and Africa",
    "japan": "Japan",
    "jp": "Japan",
    "southkorea": "South Korea",
    "korea": "South Korea",
    "kr": "South Korea",
    "germany": "Germany",
    "unitedkingdom": "United Kingdom",
    "uk": "United Kingdom",
    "france": "France",
    "netherlands": "Netherlands",
    "row": "Rest of World",
    "restofworld": "Rest of World",
    "international": "International",
    "domestic": "United States",
}

GEOGRAPHY_REGION_LEVEL_NAMES = frozenset({
    "Americas", "North America", "Latin America", "Asia", "Asia Pacific",
    "APAC", "EMEA", "Europe", "Middle East", "Middle East and Africa",
    "Rest of World", "International",
})

GEOGRAPHY_COUNTRY_LEVEL_NAMES = frozenset({
    "United States", "China", "Singapore", "Taiwan", "Other", "Japan",
    "South Korea", "Germany", "United Kingdom", "France", "Netherlands",
})


def normalize_geography_member(member) -> str:
    """Normalize SEC StatementGeographicalAxis member to a clean label."""
    raw = str(member or "").strip()
    if not raw:
        return ""
    local = raw.split(":")[-1].strip()
    while local.lower().endswith("member"):
        local = local[:-6].strip()
    local = local.replace("_", " ")
    compact = re.sub(r"[^a-z0-9]", "", local.lower())
    if compact in GEOGRAPHY_MEMBER_ALIASES:
        return GEOGRAPHY_MEMBER_ALIASES[compact]
    # Clean generic custom member names (e.g. "Chinaincluding Hong Kong").
    text = re.sub(r"(?<=[a-z])including", " including ", local, flags=re.I)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    return text.title().replace(" And ", " and ")


def geography_member_level(member) -> str:
    """Return 'country' or 'region' for a geographical axis member."""
    raw = str(member or "").strip()
    name = normalize_geography_member(raw)
    if raw.lower().startswith("country:"):
        return "country"
    if raw.lower().startswith("srt:country"):
        return "country"
    if name in GEOGRAPHY_REGION_LEVEL_NAMES:
        return "region"
    if name in GEOGRAPHY_COUNTRY_LEVEL_NAMES:
        return "country"
    # Unknown custom members are treated as country-level breakdown unless
    # the label is a known broad region above.
    return "country"


def is_country_level_geography_name(name) -> bool:
    return geography_member_level(str(name or "")) == "country"


# ---------------------------------------------------------------------------
# Segment operating income helpers (StatementBusinessSegmentsAxis)
# ---------------------------------------------------------------------------

SEGMENT_NON_OPERATING_TOKENS = (
    "unallocated",
    "corporate",
    "eliminat",
    "intersegment",
    "reconcil",
    "consolidat",
    "reportable",
    "total",
    "adjustment",
)


def is_non_operating_segment_name(name: str) -> bool:
    """True for corporate/unallocated/elimination/summary segment rows.

    These rows are disclosed alongside operating segments but are not
    operating segments themselves; excluding them keeps segment margins and
    charts undistorted.
    """
    lowered = str(name or "").strip().lower()
    if not lowered:
        return True
    return any(token in lowered for token in SEGMENT_NON_OPERATING_TOKENS)


# ---------------------------------------------------------------------------
# Segment / geography hierarchy guards (parent subtotal + broad-region overlap)
# ---------------------------------------------------------------------------

SEGMENT_PARENT_AGGREGATE_TOKENS = (
    "total", "subtotal", "aggregate", "parent", "combined", "consolidat",
    "product", "products", "service", "services", "segment", "segments",
    "business", "group", "excluding", "reportable", "portfolio", "revenue",
)
SEGMENT_PARENT_STRONG_TOKENS = (
    "total", "subtotal", "aggregate", "parent", "combined", "consolidat",
)
SEGMENT_PARENT_GENERIC_NAMES = frozenset({
    "product", "products", "product revenue", "product revenues",
    "service", "services", "service revenue", "service revenues",
    "service other", "services other", "product other", "other service",
    "total product", "total products", "total service", "total services",
    "subtotal", "aggregate", "combined", "consolidated",
})
SEGMENT_SUMMARY_NAME_TOKENS = ("total", "reportable", "consolidat", "eliminat")
_BROAD_NON_US_LABELS = frozenset({
    "nonus", "nonunitedstates", "outsideunitedstates", "outsideus",
    "international", "internationalmarkets",
})
_BROAD_US_CANADA_LABELS = frozenset({
    "uscanada", "usandcanada", "unitedstatesandcanada", "unitedstatescanada",
    "unitedstatesofamericaandcanada",
})
_BROAD_AMERICAS_EX_US_LABELS = frozenset({
    "americasexcludingunitedstates", "americasexcludingus",
    "americasexus", "americasexcludingusa", "americasexceptus",
    "americasexcludingunitedstatesofamerica",
})
_AMERICAS_CHILD_LABELS = frozenset({
    "canada", "can", "ca", "mexico", "mex", "brazil", "bra", "argentina",
    "chile", "colombia", "peru", "latinamerica", "southamerica",
    "centralamerica", "caribbean", "othercountriesinamericas",
})
_US_LABELS = frozenset({"us", "usa", "unitedstates", "unitedstatesofamerica"})


def _compact_label(name) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").strip().lower())


def _segment_label_tokens(name) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", str(name or "").lower())
            if len(tok) >= 3}


def _segment_summary_like(name) -> bool:
    lowered = str(name or "").strip().lower()
    return any(token in lowered for token in SEGMENT_SUMMARY_NAME_TOKENS)


def _segment_generic_parent_name(name) -> bool:
    cleaned = re.sub(r"\s+", " ", str(name or "").strip().lower())
    cleaned = cleaned.replace("&", "and")
    if cleaned in SEGMENT_PARENT_GENERIC_NAMES:
        return True
    # exact generic forms with common punctuation trimmed
    return cleaned.strip(" -_") in SEGMENT_PARENT_GENERIC_NAMES


def _broad_region_overlaps(name: str, other_names: list[str]) -> bool:
    compact = _compact_label(name)
    if not compact:
        return False
    others = [_compact_label(other) for other in other_names
              if other and _compact_label(other) != compact]
    if not others:
        return False
    if compact in _BROAD_NON_US_LABELS:
        return any(other not in _US_LABELS and other not in _BROAD_NON_US_LABELS
                   and other not in {"other", "others", "restofworld"}
                   for other in others)
    if compact in _BROAD_US_CANADA_LABELS:
        return any(other in _US_LABELS or other in {"canada", "can"}
                   for other in others)
    if compact in _BROAD_AMERICAS_EX_US_LABELS:
        return any(other in _AMERICAS_CHILD_LABELS or
                   ("america" in other and other not in _BROAD_AMERICAS_EX_US_LABELS
                    and other not in _US_LABELS)
                   for other in others)
    return False


def _subset_match_children(
    children: list[tuple[int, float]], target: float, tolerance: float = 0.05,
) -> tuple[list[int] | None, float]:
    """Return (indices, abs_error) for a child subset summing to target.

    Uses a bounded descending DFS; only rows smaller than the candidate
    parent are considered. A tolerance of ≤5% is used per the hierarchy
    guard specification (2–5%).
    """
    if len(children) < 2 or target <= 0:
        return None, float("inf")
    ordered = sorted(children, key=lambda item: item[1], reverse=True)
    upper = target * (1.0 + max(0.0, tolerance)) + 1e-6
    best: list[int] = []
    best_error = float("inf")
    nodes = 0
    node_cap = 80000
    chosen: list[int] = []

    def dfs(start: int, current: float) -> None:
        nonlocal best, best_error, nodes
        nodes += 1
        if nodes > node_cap:
            return
        error = abs(current - target)
        if len(chosen) >= 2 and error < best_error:
            best_error = error
            best = list(chosen)
            if error <= 1e-6:
                return
        if start >= len(ordered) or current > upper:
            return
        for pos in range(start, len(ordered)):
            value = ordered[pos][1]
            if value <= 0 or current + value > upper:
                continue
            chosen.append(pos)
            dfs(pos + 1, current + value)
            chosen.pop()
            if best_error <= 1e-6 or nodes > node_cap:
                return

    dfs(0, 0.0)
    if not best:
        return None, float("inf")
    matched = [ordered[pos][0] for pos in best]
    return matched, best_error


def filter_segment_aggregate_rows(rows):
    """Suppress parent subtotals and overlapping broad geography aggregates.

    Rule-based guards shared by ingestion (``_segment_rows_from_dataframe``)
    and calculation (``compute_segment_analysis``):

    * A parent/subtotal row is suppressed when ≥2 smaller child rows in the
      same period/dimension sum to it within 5% tolerance (top-revenue row
      requires aggregate-name evidence or a tight 2–3-child exact match).
    * Broad geography aggregates (``Non Us``, ``Uscanada``, ``Americas
      Excluding United States``) are suppressed when finer disclosed rows
      overlap them in the same period.
    """
    row_list = [dict(row) for row in (rows or [])]
    if not row_list:
        return [], []

    groups: dict[tuple, list[int]] = {}
    for index, row in enumerate(row_list):
        key = (
            str(row.get("period_end") or "")[:10],
            str(row.get("period_type") or "").upper(),
            str(row.get("dimension_type") or "").upper(),
        )
        groups.setdefault(key, []).append(index)

    suppressed: dict[int, str] = {}
    for _key, indices in groups.items():
        dimension = str(row_list[indices[0]].get("dimension_type") or "").upper()
        # 1) Broad geography aggregate overlaps (Non US / Uscanada / Americas ex US)
        if dimension == "GEOGRAPHY":
            names = [str(row_list[i].get("segment_name") or "") for i in indices]
            for pos, index in enumerate(indices):
                name = names[pos]
                if _broad_region_overlaps(name, [n for k, n in enumerate(names) if k != pos]):
                    suppressed[index] = "BROAD_REGION_OVERLAP"
        # 2) Parent/subtotal whose children sum to it within tolerance
        positive = [
            (index, float(row_list[index].get("revenue")))
            for index in indices
            if index not in suppressed
            and row_list[index].get("revenue") is not None
            and float(row_list[index].get("revenue")) > 0
            and not _segment_summary_like(row_list[index].get("segment_name"))
        ]
        if len(positive) < 3:
            continue
        positive.sort(key=lambda item: item[1], reverse=True)
        top_revenue = positive[0][1]
        for position, (index, revenue) in enumerate(positive):
            if index in suppressed:
                continue
            row = row_list[index]
            name = str(row.get("segment_name") or "")
            lowered = name.strip().lower()
            if lowered.startswith("other"):
                continue
            top_row = position == 0 or abs(revenue - top_revenue) <= 1e-6
            aggregate_token = any(
                token in lowered for token in ("excluding",)
            ) or sum(
                1 for token in (*SEGMENT_PARENT_AGGREGATE_TOKENS,
                                "systems", "royalties")
                if token in lowered
            ) >= 2
            strong_token = any(
                token in lowered for token in SEGMENT_PARENT_STRONG_TOKENS
            )
            generic_parent = _segment_generic_parent_name(name)
            if not (top_row or generic_parent or strong_token):
                continue
            children_pool = [
                (child_index, child_value)
                for child_index, child_value in positive
                if child_index != index and child_value < revenue
                and child_index not in suppressed
            ]
            if len(children_pool) < 2:
                continue
            matched, error = _subset_match_children(
                children_pool, revenue, tolerance=0.05
            )
            if not matched:
                continue
            relative = error / revenue if revenue else float("inf")
            if relative > 0.05:
                continue
            child_values = [
                value for child_index, value in children_pool
                if child_index in set(matched)
            ]
            structural_tight = (
                top_row
                and dimension != "GEOGRAPHY"
                and len(children_pool) <= 8
                and relative <= 1e-9
                and 2 <= len(matched) <= 3
                and all(value >= 0.10 * revenue for value in child_values)
            )
            accepted = False
            if top_row and (aggregate_token or structural_tight):
                accepted = True
            elif generic_parent:
                accepted = True
            elif strong_token and relative <= 0.05:
                accepted = True
            if accepted:
                suppressed[index] = "PARENT_SUBTOTAL"

    kept = [row for i, row in enumerate(row_list) if i not in suppressed]
    removed = []
    for index, reason in suppressed.items():
        item = dict(row_list[index])
        item["suppressed_reason"] = reason
        removed.append(item)
    return kept, removed


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STATEMENT_TYPES = ("IS", "BS", "CF")
CAPITAL_MODELS = (
    "asset_light", "asset_heavy", "bank", "bdc", "insurance", "utility",
    "reit", "unclassified", "standard",
)
FINANCIAL_MODELS = frozenset({"bank", "bdc", "insurance"})
# กลุ่มที่ห้าม derive gross profit/operating income (I-7 / G6)
NO_DERIVED_MODELS = frozenset({"bank", "bdc", "insurance", "reit", "utility", "unclassified"})

# ช่วง duration (วัน) → period_type ตาม G5
PERIOD_DURATION_RANGES = (
    ("Q", 70, 110),
    ("H", 150, 220),
    ("9M", 240, 300),
    ("Y", 330, 400),
)
# FY_PROXY may only use an annual period no older than this vs the latest
# available flow anchor (prevents stale 2020 FCF mixing into a 2026 view).
FY_PROXY_MAX_AGE_MONTHS = 24
# TTM QUARTERS/HALVES aggregate sanity band versus latest SEC 20-F FY revenue.
TTM_FY_SCALE_MIN = 0.5
TTM_FY_SCALE_MAX = 2.0

# Dimensioned EPS is only accepted as a narrow share-class fallback:
# exactly one of these axes, with a primary traded/common share-class member.
# Other dimensions (segments, geography, equity components, etc.) are never
# allowed to leak into consolidated per-share facts.
SHARE_CLASS_EPS_AXES: dict[str, tuple[str, ...]] = {
    "StatementClassOfStockAxis": (
        "CommonClassAMember", "ClassAMember", "OrdinarySharesMember",
    ),
    "ClassesOfShareCapitalAxis": (
        "OrdinarySharesMember", "CommonClassAMember", "ClassAMember",
    ),
}


def share_class_eps_member_priority(
    axis: str | None, member: str | None
) -> int | None:
    """Return preference rank for a dimensioned share-class EPS fallback.

    The axis and member are QName/local-name tolerant (e.g.
    ``us-gaap:StatementClassOfStockAxis`` / ``CommonClassAMember``).
    Returns ``None`` when the dimension is not a recognized share-class axis
    or the member is not the primary/common traded class.
    """
    axis_local = str(axis or "").split(":")[-1].strip()
    member_local = str(member or "").split(":")[-1].strip()
    allowed = SHARE_CLASS_EPS_AXES.get(axis_local)
    if not allowed or member_local not in allowed:
        return None
    return allowed.index(member_local)


SIGN_MAGNITUDE_ITEMS = frozenset({"capex", "dividends_paid", "buybacks", "interest_expense",
                                   "interest_paid", "intangible_capex"})
PER_SHARE_ITEMS = frozenset({"eps_basic", "eps_diluted", "dividends_per_share", "bvps"})
SHARES_ITEMS = frozenset({
    "shares_basic_wa", "shares_diluted_wa", "shares_outstanding",
    "ordinary_shares_number",
})

# metric gating สำหรับ FINANCIAL (I-7): ห้าม ROIC/FCF/FCF yield/EV-EBITDA/DCF/MOS
FINANCIAL_SKIPPED_METRICS = frozenset(
    {"roic", "fcf", "fcf_yield", "ev_ebitda", "dcf_value", "margin_of_safety"}
)
# Industrial ratios invalidated by deposit / investment-portfolio structures.
INDUSTRIAL_RATIO_METRICS = frozenset(
    {"operating_margin", "net_margin", "debt_to_equity", "interest_coverage"}
)
BANK_BDC_SKIPPED_METRICS = FINANCIAL_SKIPPED_METRICS | INDUSTRIAL_RATIO_METRICS
BDC_CORE_METRICS = frozenset({
    "net_investment_income", "nii", "nav_per_share",
    "portfolio_gains_losses", "distribution_yield_pct", "bdc_leverage_ratio",
})
BDC_SIC_CODES = frozenset({"6199", "6726"})
BDC_NAME_TOKENS = (
    "business development", "bdc", "specialty finance",
    "capital corp", "investment corp",
)
METRIC_NAMES = (
    "pe_ttm",
    "forward_pe",
    "peg",
    "pb",
    "roe",
    "roic",
    "fcf_yield",
    "ev_ebitda",
    "dcf_value",
    "graham_number",
    "margin_of_safety",
    "operating_margin",
    "net_margin",
    "debt_to_equity",
    "interest_coverage",
    "net_investment_income",
    "nii",
    "nav_per_share",
    "portfolio_gains_losses",
    "distribution_yield_pct",
    "bdc_leverage_ratio",
)

Q4_DERIVED = "Q4_DERIVED"
YTD_DIFF = "YTD_DIFF"
DIRECT_QUARTER = "DIRECT_QUARTER"
FY_DIRECT = "FY_DIRECT"
NO_TRANSFORM = "NONE"

_UNSET = object()


# ---------------------------------------------------------------------------
# Input / output models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Company:
    """ข้อมูล registry ที่ canonical layer ต้องใช้ (subset ของตาราง companies)"""

    ticker: str
    reporting_currency: str
    security_type: str = "US"          # 'US' | 'ADR'
    adr_ratio: float = 1.0             # 1 ADR = กี่ ordinary shares
    capital_model: str = "standard"
    fiscal_year_end: str | None = None  # 'MM-DD'
    accounting_standard: str = "US_GAAP"

    def __post_init__(self) -> None:
        if self.adr_ratio <= 0:
            raise ValueError(f"{self.ticker}: adr_ratio must be > 0")
        if self.capital_model not in CAPITAL_MODELS:
            raise ValueError(f"{self.ticker}: unknown capital_model {self.capital_model!r}")
        if self.security_type not in ("US", "ADR"):
            raise ValueError(f"{self.ticker}: security_type must be US/ADR")
        if self.accounting_standard not in ("US_GAAP", "IFRS"):
            raise ValueError(f"{self.ticker}: accounting_standard must be US_GAAP/IFRS")


@dataclass(frozen=True)
class RawFact:
    """1 ตัวเลขดิบจาก SEC/XBRL (input ของ canonical layer)"""

    statement_type: str                # 'IS' | 'BS' | 'CF'
    line_item: str                     # canonical key (§6)
    period_end_date: date
    value: float | None
    source_tag: str = ""
    source_taxonomy: str = ""          # 'us-gaap' | 'ifrs-full' | 'dei' | 'custom'
    period_start_date: date | None = None
    duration_days: int | None = None
    currency: str | None = None        # None = company.reporting_currency
    form_type: str = "10-Q"            # '10-K','10-Q','20-F','6-K', ...
    filing_id: int = 0
    accession_number: str = ""
    filed_date: date | None = None
    fiscal_year: int | None = None     # dei:DocumentFiscalYearFocus
    fiscal_period: str | None = None   # dei:DocumentFiscalPeriodFocus
    unit_basis: str | None = None      # None = derive from line_item
    # Lower is better: 0 = primary statement fact, 1 = fallback-statement fact
    # (e.g. StatementOfEquity SBC) used only when no primary fact exists.
    source_preference: int = 0
    # R5.4-fix: single-winner debt competition — แถวผู้ชนะบันทึก tag หนี้รองที่แพ้
    # mapping (DEBT_TAG_COMPETITION:tag:value) + ข้อความอธิบาย (ไม่บวกซ้ำ)
    quality_flags: tuple = ()
    notes: str = ""


@dataclass(frozen=True)
class FxRate:
    """FX ของงวด — average สำหรับ IS/CF, period-end สำหรับ BS (I-5)

    C1 (Round 5.0): แยกเป็นสองชนิด —
      - flow entry: period_start_date มีค่า → average_to_usd เฉลี่ยเฉพาะ [start..end]
      - closing entry: period_start_date=None → period_end_to_usd ณ period_end_date (สำหรับ BS)
    """

    currency: str
    period_end_date: date
    period_start_date: date | None = None
    average_to_usd: float | None = None
    period_end_to_usd: float | None = None


@dataclass(frozen=True)
class CanonicalFact:
    """แถวพร้อม INSERT ลง canonical_financials (ยกเว้น financial_id/ingested_at)"""

    ticker: str
    filing_id: int
    statement_type: str
    line_item: str
    period_type: str                   # 'I' | 'Q' | 'H' | '9M' | 'Y'
    period_end_date: date
    period_start_date: date | None
    duration_days: int | None
    fiscal_year: int
    fiscal_period: str
    unit_basis: str                    # currency_amount | per_share | shares
    raw_value_local: float | None
    value_local: float | None
    de_cumulation: str
    fx_to_usd: float
    value_usd: float | None
    reporting_currency: str
    source_taxonomy: str | None
    source_tag: str | None
    quality_flags: tuple[str, ...] = ()
    notes: str | None = None
    accounting_standard: str = "US_GAAP"
    filed_date: date | None = None
    source: str | None = None
    status: str = "ACTIVE"
    remark: str | None = None

    @property
    def quality_flag(self) -> str:
        return self.quality_flags[0] if self.quality_flags else "OK"

    def as_row(self) -> dict:
        """dict พร้อม insert (ชื่อคอลัมน์ตรงกับ schema §5.3)"""
        return {
            "ticker": self.ticker,
            "filing_id": self.filing_id,
            "statement_type": self.statement_type,
            "line_item": self.line_item,
            "period_type": self.period_type,
            "period_end_date": self.period_end_date.isoformat(),
            "period_start_date": self.period_start_date.isoformat() if self.period_start_date else None,
            "duration_days": self.duration_days,
            "fiscal_year": self.fiscal_year,
            "fiscal_period": self.fiscal_period,
            "unit_basis": self.unit_basis,
            "raw_value_local": self.raw_value_local,
            "value_local": self.value_local,
            "de_cumulation": self.de_cumulation,
            "fx_to_usd": self.fx_to_usd,
            "value_usd": self.value_usd,
            "reporting_currency": self.reporting_currency,
            "source_taxonomy": self.source_taxonomy,
            "source_tag": self.source_tag,
            "quality_flag": self.quality_flag,
            "quality_flags": json.dumps(list(self.quality_flags)),
            "notes": self.notes,
            "accounting_standard": self.accounting_standard,
            "filed_date": self.filed_date.isoformat() if self.filed_date else None,
            "source": self.source,
            "status": self.status,
            "remark": self.remark,
        }


@dataclass(frozen=True)
class Rejection:
    """แถวที่ถูกปฏิเสธ — ห้าม insert (spec G3/G5)"""

    raw: RawFact | None
    reason: str
    detail: str = ""


@dataclass
class CanonicalizationResult:
    facts: list[CanonicalFact]
    rejected: list[Rejection]

    def rejected_reasons(self) -> list[str]:
        return [r.reason for r in self.rejected]


STANDARD_SPLIT_RATIOS = (2.0, 3.0, 4.0, 5.0, 10.0, 20.0)


@dataclass(frozen=True)
class SplitEvent:
    fiscal_year: int | None
    ratio: float
    event_date: date | None = None
    post_value: float | None = None


def detect_split_events(
    annual_shares: Mapping[int, float] | Sequence[tuple[int, float]],
    tolerance: float = 0.02,
) -> list[SplitEvent]:
    """Detect standard stock splits from year-over-year diluted shares."""
    if isinstance(annual_shares, Mapping):
        pairs = sorted(annual_shares.items())
    else:
        pairs = sorted(annual_shares)
    events: list[SplitEvent] = []
    for (_, previous), (year, current) in zip(pairs, pairs[1:]):
        if previous is None or current is None or previous <= 0 or current <= 0:
            continue
        ratio = current / previous
        for standard in STANDARD_SPLIT_RATIOS:
            if abs(ratio - standard) / standard <= tolerance:
                events.append(SplitEvent(int(year), float(standard)))
                break
    return events


def detect_split_events_from_instants(
    instant_shares: Sequence[tuple[date, float]],
    tolerance: float = 0.02,
) -> list[SplitEvent]:
    """Detect integer stock splits at the actual period-end transition.

    ``instant_shares`` must be (period_end_date, shares_outstanding) snapshots,
    not YTD/fiscal-year diluted-share averages.
    """
    pairs = sorted(
        (end, value) for end, value in instant_shares
        if end is not None and value is not None and value > 0
    )
    events: list[SplitEvent] = []
    for (_, previous), (end, current) in zip(pairs, pairs[1:]):
        ratio = current / previous
        for standard in STANDARD_SPLIT_RATIOS:
            if abs(ratio - standard) / standard <= tolerance:
                events.append(
                    SplitEvent(None, float(standard), event_date=end, post_value=current)
                )
                break
    return events


def split_factor_for_date(events: Sequence[SplitEvent], period_end: date) -> float:
    factor = 1.0
    for event in events:
        if event.event_date is not None and period_end < event.event_date:
            factor *= event.ratio
    return factor


def split_factor_for_year(events: Sequence[SplitEvent], fiscal_year: int) -> float:
    factor = 1.0
    for event in events:
        if event.fiscal_year is not None and int(fiscal_year) < event.fiscal_year:
            factor *= event.ratio
    return factor


def adjust_split_value(value: float | None, fiscal_year: int,
                       events: Sequence[SplitEvent], kind: str) -> float | None:
    if value is None:
        return None
    factor = split_factor_for_year(events, fiscal_year)
    if factor == 1.0:
        return value
    return value / factor if kind == "per_share" else value * factor


@dataclass(frozen=True)
class TtmValue:
    line_item: str
    value: float | None
    method: str                        # 'QUARTERS' | 'HALVES' | 'YTD' | 'FY_PROXY' | 'NA'
    period_end_date: date | None
    flags: tuple[str, ...] = ()
    na_reason: str | None = None
    remark: str | None = None

    @property
    def period_basis(self) -> str:
        if self.method in ("QUARTERS", "HALVES", "YTD"):
            return "TTM"
        if self.method == "FY_PROXY":
            return "FY_PROXY"
        return "NA"

    @property
    def is_proxy(self) -> bool:
        return self.method == "FY_PROXY"


# ---------------------------------------------------------------------------
# Period helpers (G5)
# ---------------------------------------------------------------------------


def unit_basis_for(line_item: str) -> str:
    if line_item in PER_SHARE_ITEMS:
        return "per_share"
    if line_item in SHARES_ITEMS:
        return "shares"
    return "currency_amount"


def classify_duration(duration_days: int) -> str | None:
    """~90d → Q, ~180d → H, ~270d → 9M, ~365d → Y (G5)"""
    for period_type, low, high in PERIOD_DURATION_RANGES:
        if low <= duration_days <= high:
            return period_type
    return None


def _date_safe(year: int, month: int, day: int) -> date:
    try:
        return date(year, month, day)
    except ValueError:                 # เช่น FYE 02-29 ในปีที่ไม่ใช่ leap year
        return date(year, month, 28)


def _subtract_months(base: date, months: int) -> date:
    total = base.year * 12 + (base.month - 1) - months
    year, month_index = divmod(total, 12)
    month = month_index + 1
    return _date_safe(year, month, base.day)


def fy_proxy_within_horizon(
    annual_end: date | None,
    latest_anchor: date | None,
    max_months: int = FY_PROXY_MAX_AGE_MONTHS,
) -> bool:
    """True when an annual FY_PROXY is recent enough for the latest flow."""
    if annual_end is None:
        return False
    if latest_anchor is None or annual_end >= latest_anchor:
        return True
    return annual_end >= _subtract_months(latest_anchor, max_months)


def _fy_start(company: Company, fiscal_year: int) -> date:
    if company.fiscal_year_end:
        month, day = (int(x) for x in company.fiscal_year_end.split("-"))
        return _date_safe(fiscal_year - 1, month, day) + timedelta(days=1)
    return date(fiscal_year, 1, 1)     # fallback — ต้องมี flag FISCAL_YEAR_END_MISSING


def _quarter_number(company: Company, fiscal_year: int, period_end: date) -> int:
    days = (period_end - _fy_start(company, fiscal_year)).days
    quarter = round((days + 1) / 91.25)
    return max(1, min(4, quarter))


def _fiscal_for(
    company: Company,
    period_end: date,
    *,
    period_type: str,
    raw_fiscal_year: int | None = None,
    raw_fiscal_period: str | None = None,
) -> tuple[int, str, tuple[str, ...]]:
    """คืน (fiscal_year, fiscal_period, flags) — dei focus มาก่อนการคำนวณ (G5)"""
    if raw_fiscal_year is not None and raw_fiscal_period:
        return raw_fiscal_year, raw_fiscal_period, ()

    extra: list[str] = []
    if company.fiscal_year_end is None:
        fiscal_year = period_end.year
        extra.append("FISCAL_YEAR_END_MISSING")
        if period_type in ("Y", "I"):
            fiscal_period = "FY"
        else:
            fiscal_period = period_type      # ไม่เดาเลข Q1..Q4
        return fiscal_year, fiscal_period, tuple(extra)

    month, day = (int(x) for x in company.fiscal_year_end.split("-"))
    fy_end_this_year = _date_safe(period_end.year, month, day)
    fiscal_year = period_end.year if period_end <= fy_end_this_year else period_end.year + 1
    days = (period_end - _fy_start(company, fiscal_year)).days

    if period_type == "Y":
        fiscal_period = "FY"
    elif period_type == "9M":
        fiscal_period = "9M"
    elif period_type == "H":
        fiscal_period = "H1" if days < 190 else "H2"
    elif period_type == "Q":
        fiscal_period = f"Q{_quarter_number(company, fiscal_year, period_end)}"
    else:  # 'I' — BS ณ วันใดวันหนึ่ง
        if (period_end.month, period_end.day) == (month, day):
            fiscal_period = "FY"
        else:
            fiscal_period = f"Q{_quarter_number(company, fiscal_year, period_end)}"
    return fiscal_year, fiscal_period, tuple(extra)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


class _Reject(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class _Prepared:
    raw: RawFact
    period_type: str
    fiscal_year: int
    fiscal_period: str
    duration_days: int | None
    unit_basis: str
    flags: tuple[str, ...]


def _prepare(company: Company, raw: RawFact) -> _Prepared:
    if raw.statement_type not in STATEMENT_TYPES:
        raise _Reject("PARSE_ANOMALY", f"unknown statement_type={raw.statement_type!r}")
    if raw.line_item not in {
        # canonical dictionary §6 (ยอมรับเฉพาะ key ที่รู้จัก)
        # IS
        "revenue", "cost_of_revenue", "gross_profit", "rnd", "sga", "operating_expenses",
        "operating_income", "interest_expense", "interest_income", "interest_paid", "other_nonoperating",
        "net_investment_other_non_op", "net_income_continuing_ops", "discontinued_operations",
        "non_controlling_interest", "preferred_stock_distribution",
        "provision_credit_losses", "dividend_income", "fee_other_income",
        "pik_interest", "portfolio_gains_losses",
        "premiums_earned", "policy_claims_benefits",
        "pretax_income", "income_tax_expense", "net_income", "net_income_common",
        "eps_basic", "eps_diluted", "shares_basic_wa", "shares_diluted_wa",
        "dividends_per_share", "ebitda",
        # BS
        "cash_and_equivalents", "short_term_investments", "accounts_receivable", "inventory",
        "other_current_assets", "current_assets", "ppe_net", "goodwill", "intangibles",
        "long_term_investments", "total_assets", "accounts_payable", "short_term_debt",
        "current_liabilities", "long_term_debt", "total_liabilities", "total_equity",
        "minority_interest", "retained_earnings", "shares_outstanding", "real_estate_assets",
        "operating_lease_liability", "operating_lease_liability_current",
        "operating_lease_liability_noncurrent", "finance_lease_liability",
        "finance_lease_liability_current", "finance_lease_liability_noncurrent",
        "rpo", "backlog",
        "ordinary_shares_number", "operating_lease_liabilities", "intangible_assets",
        # CF
        "net_income_cf", "depreciation_amortization", "stock_based_comp", "deferred_tax",
        "working_capital_change", "ocf", "capex", "intangible_capex", "acquisitions", "investing_cash_flow",
        "debt_issued", "debt_repaid", "dividends_paid", "buybacks", "financing_cash_flow",
        "fx_effect", "net_change_in_cash", "fcf",
        "beginning_cash", "change_in_cash", "ending_cash",
        "income_tax_paid", "interest_paid", "issuance_of_capital_stock",
    }:
        raise _Reject("PARSE_ANOMALY", f"unknown line_item={raw.line_item!r}")

    currency = raw.currency or company.reporting_currency
    if currency != company.reporting_currency:
        raise _Reject(
            "CURRENCY_MISMATCH",
            f"{currency!r} != reporting_currency {company.reporting_currency!r}",
        )

    unit_basis = raw.unit_basis or unit_basis_for(raw.line_item)
    if unit_basis not in ("currency_amount", "per_share", "shares"):
        raise _Reject("PARSE_ANOMALY", f"unknown unit_basis={unit_basis!r}")

    flags: list[str] = []
    if raw.form_type == "6-K":
        flags.append("6K_HTML_UNAUDITED")          # I-8 (ชื่อ flag คงเดิม)

    if raw.statement_type == "BS":
        if raw.period_start_date is not None or raw.duration_days is not None:
            raise _Reject("PARSE_ANOMALY", "BS fact must be instant (period_type='I')")
        fiscal_year, fiscal_period, extra = _fiscal_for(
            company,
            raw.period_end_date,
            period_type="I",
            raw_fiscal_year=raw.fiscal_year,
            raw_fiscal_period=raw.fiscal_period,
        )
        return _Prepared(
            raw, "I", fiscal_year, fiscal_period, None, unit_basis,
            tuple(dict.fromkeys(flags + list(extra) + list(getattr(raw, "quality_flags", ())))),
        )

    start = raw.period_start_date
    duration = raw.duration_days
    if duration is None and start is not None:
        duration = (raw.period_end_date - start).days + 1
    if start is None or duration is None:
        raise _Reject("PARSE_ANOMALY", "flow fact missing period_start_date/duration_days")

    period_type = classify_duration(duration)
    if period_type is None:
        raise _Reject("PARSE_ANOMALY", f"duration_days={duration} outside Q/H/9M/Y ranges")

    fiscal_year, fiscal_period, extra = _fiscal_for(
        company,
        raw.period_end_date,
        period_type=period_type,
        raw_fiscal_year=raw.fiscal_year,
        raw_fiscal_period=raw.fiscal_period,
    )
    return _Prepared(
        raw, period_type, fiscal_year, fiscal_period, duration, unit_basis,
        tuple(dict.fromkeys(flags + list(extra) + list(getattr(raw, "quality_flags", ())))),
    )


ANNUAL_FILING_FORMS = frozenset({"10-K", "20-F", "40-F"})
QUARTERLY_FILING_FORMS = frozenset({"10-Q", "6-K"})


def _base_form_type(form_type: str | None) -> str:
    return str(form_type or "").strip().upper().split("/")[0]


def _precedence(prepared: _Prepared) -> tuple[date, str]:
    return (prepared.raw.filed_date or date.min, prepared.raw.accession_number or "")


def _is_annual_bs_year_end(prepared: _Prepared) -> bool:
    if str(prepared.raw.statement_type or "").upper() != "BS":
        return False
    ptype = str(prepared.period_type or "").upper()
    if ptype == "Y":
        return True
    if ptype != "I":
        return False
    return str(prepared.fiscal_period or "").strip().upper() == "FY"


def _select_winners(prepared: Sequence[_Prepared]) -> list[_Prepared]:
    """Restatement policy: งวดเดียวกัน → filing ที่ใหม่ที่สุดชนะ (spec §5.3)

    Exception: annual Balance Sheet fiscal-year-end instants (10-K/20-F/40-F)
    always beat comparative prior-year figures embedded in later 10-Q/6-K
    filings, regardless of filed_date. Quarterly provenance must never mask
    the annual filing that owns the fiscal year-end balance sheet.
    """
    best: dict[tuple, _Prepared] = {}
    for item in prepared:
        key = (
            item.raw.statement_type,
            item.raw.line_item,
            item.period_type,
            item.raw.period_end_date,
        )
        current = best.get(key)
        if current is None:
            best[key] = item
            continue
        # Primary-statement facts always beat fallback-statement facts for the
        # same period, even when the fallback appears in a newer filing.
        incoming_pref = int(getattr(item.raw, "source_preference", 0) or 0)
        current_pref = int(getattr(current.raw, "source_preference", 0) or 0)
        if incoming_pref != current_pref:
            if incoming_pref < current_pref:
                best[key] = item
            continue
        if _is_annual_bs_year_end(item):
            incoming_form = _base_form_type(item.raw.form_type)
            current_form = _base_form_type(current.raw.form_type)
            incoming_annual = incoming_form in ANNUAL_FILING_FORMS
            current_annual = current_form in ANNUAL_FILING_FORMS
            if incoming_annual and not current_annual:
                best[key] = item
                continue
            if current_annual and not incoming_annual:
                continue
        if _precedence(item) > _precedence(current):
            best[key] = item
    return list(best.values())


def _starts_fiscal_year(company: Company, prepared: _Prepared) -> bool:
    if prepared.raw.period_start_date is None:
        return False
    return abs((prepared.raw.period_start_date - _fy_start(company, prepared.fiscal_year)).days) <= 10


def _resolve_base(
    group: Sequence[_Prepared], target: _Prepared
) -> tuple[float | None, _Prepared | None]:
    """หาค่าสะสมก่อนหน้าใน FY เดียวกัน: (base_value, base_fact)

    ลำดับ: cumulative period ก่อนหน้าใน FY เดียวกัน (duration สั้นกว่า ~1 ไตรมาส)
    → ถ้าไม่มี ใช้ผลรวม Q facts ที่อยู่ภายในช่วง (Q1+Q2 สำหรับ 9M)
    """
    target_end = target.raw.period_end_date
    candidates = [
        fact
        for fact in group
        if fact is not target
        and fact.period_type != "I"
        and target.duration_days is not None
        and fact.duration_days is not None
        and fact.duration_days < target.duration_days
        and 60 <= (target_end - fact.raw.period_end_date).days <= 110
    ]
    if candidates:
        base = max(candidates, key=lambda f: f.duration_days or 0)
        return base.raw.value, base

    quarters = [
        fact
        for fact in group
        if fact.period_type == "Q"
        and fact.raw.period_start_date is not None
        and fact.raw.period_start_date >= target.raw.period_start_date
        and fact.raw.period_end_date < target_end
    ]
    if len(quarters) >= 2 and all(q.raw.value is not None for q in quarters):
        return sum(q.raw.value for q in quarters), None
    return None, None


def _sub(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def _row(
    company: Company,
    prepared: _Prepared,
    period_type: str,
    period_start: date | None,
    period_end: date,
    value: float | None,
    mode: str,
    *,
    flags: Iterable[str] = (),
    fiscal_period: str | None = None,
    raw_value: float | None | object = _UNSET,
) -> CanonicalFact:
    if period_type == "I":
        duration = None
        period_start = None
    elif period_start is not None:
        duration = (period_end - period_start).days + 1
    else:
        duration = prepared.duration_days

    raw_value_local = prepared.raw.value if raw_value is _UNSET else raw_value  # type: ignore[assignment]
    all_flags = tuple(dict.fromkeys((*prepared.flags, *flags)))
    return CanonicalFact(
        ticker=company.ticker,
        filing_id=prepared.raw.filing_id,
        statement_type=prepared.raw.statement_type,
        line_item=prepared.raw.line_item,
        period_type=period_type,
        period_end_date=period_end,
        period_start_date=period_start,
        duration_days=duration,
        fiscal_year=prepared.fiscal_year,
        fiscal_period=fiscal_period or prepared.fiscal_period,
        unit_basis=prepared.unit_basis,
        raw_value_local=raw_value_local,
        value_local=value,
        de_cumulation=mode,
        fx_to_usd=1.0,
        value_usd=None,
        reporting_currency=company.reporting_currency,
        source_taxonomy=prepared.raw.source_taxonomy or None,
        source_tag=prepared.raw.source_tag or None,
        quality_flags=all_flags,
        notes=prepared.raw.notes or None,
        accounting_standard=company.accounting_standard,
        filed_date=prepared.raw.filed_date,
        source=_provenance_source_for_form(prepared.raw.form_type),
        status="ACTIVE",
        remark=None,
    )


def _provenance_source_for_form(form_type: str | None) -> str | None:
    """Map SEC form types to Round-4 ADR provenance labels."""
    base = str(form_type or "").strip().upper().split("/")[0]
    if base in ("20-F", "40-F"):
        return "SEC_20F"
    if base == "10-Q":
        return "SEC_10Q"
    if base == "6-K":
        return "SEC_6K"
    return None


def _active_ttm_fact(fact: CanonicalFact) -> bool:
    return str(getattr(fact, "status", "ACTIVE") or "ACTIVE").upper() != "SUPERSEDED"


def _build_rows(
    company: Company,
    prepared: Sequence[_Prepared],
    quarterly_fiscal_years: set[int],
) -> list[CanonicalFact]:
    grouped: dict[tuple[str, str], list[_Prepared]] = defaultdict(list)
    for item in prepared:
        grouped[(item.raw.statement_type, item.raw.line_item)].append(item)

    rows: list[CanonicalFact] = []

    for (statement_type, _line_item), facts in grouped.items():
        if statement_type == "BS":
            for fact in facts:
                rows.append(
                    _row(company, fact, "I", None, fact.raw.period_end_date, fact.raw.value, NO_TRANSFORM)
                )
            continue

        # Cash balances are point-in-time amounts even when presented inside the
        # cash-flow statement. Never YTD-difference or Q4-subtract them.
        if statement_type == "CF" and _line_item in {
            "beginning_cash", "ending_cash",
        }:
            for fact in facts:
                if fact.period_type == "Y":
                    rows.append(
                        _row(company, fact, "Y",
                             fact.raw.period_start_date, fact.raw.period_end_date,
                             fact.raw.value, FY_DIRECT)
                    )
                elif fact.period_type == "Q":
                    rows.append(
                        _row(company, fact, "Q",
                             fact.raw.period_start_date, fact.raw.period_end_date,
                             fact.raw.value, DIRECT_QUARTER)
                    )
            continue

        by_fiscal_year: dict[int, list[_Prepared]] = defaultdict(list)
        for fact in facts:
            by_fiscal_year[fact.fiscal_year].append(fact)

        for fiscal_year, group in by_fiscal_year.items():
            quarterly = fiscal_year in quarterly_fiscal_years
            q_facts = [f for f in group if f.period_type == "Q"]
            h_facts = sorted(
                (f for f in group if f.period_type == "H"),
                key=lambda f: f.raw.period_end_date,
            )
            m9_facts = [f for f in group if f.period_type == "9M"]
            y_facts = [f for f in group if f.period_type == "Y"]

            q_ends: set[date] = set()
            for fact in q_facts:
                rows.append(
                    _row(
                        company, fact, "Q",
                        fact.raw.period_start_date, fact.raw.period_end_date,
                        fact.raw.value, DIRECT_QUARTER,
                    )
                )
                q_ends.add(fact.raw.period_end_date)

            if quarterly:
                # 6M/9M ของนักรายงานรายไตรมาส = ยอดสะสม YTD → แปลงเป็น Q2/Q3
                for fact in h_facts + m9_facts:
                    if fact.raw.period_end_date in q_ends:
                        continue
                    if not _starts_fiscal_year(company, fact):
                        # งวดเดี่ยวที่รายงานมาตรง ๆ (ไม่ใช่ YTD)
                        rows.append(
                            _row(
                                company, fact, fact.period_type,
                                fact.raw.period_start_date, fact.raw.period_end_date,
                                fact.raw.value, NO_TRANSFORM,
                            )
                        )
                        continue

                    base_value, base_fact = _resolve_base(group, fact)
                    flags: list[str] = []
                    if base_value is None:
                        value = None
                        flags.append("YTD_BASE_MISSING")
                    else:
                        value = _sub(fact.raw.value, base_value)
                        flags.append("YTD_DIFF_APPLIED")

                    start = (
                        base_fact.raw.period_end_date + timedelta(days=1)
                        if base_fact is not None
                        else fact.raw.period_start_date
                    )
                    rows.append(
                        _row(
                            company, fact, "Q", start, fact.raw.period_end_date, value, YTD_DIFF,
                            flags=flags,
                            fiscal_period=f"Q{_quarter_number(company, fiscal_year, fact.raw.period_end_date)}",
                        )
                    )

                # FY + 9M → Q4 (10-K ไม่รายงาน Q4 แยก)
                for fact in y_facts:
                    rows.append(
                        _row(
                            company, fact, "Y",
                            fact.raw.period_start_date, fact.raw.period_end_date,
                            fact.raw.value, FY_DIRECT,
                        )
                    )
                    nine = m9_facts[0] if m9_facts else None
                    if (
                        nine is not None
                        and nine.raw.period_end_date < fact.raw.period_end_date
                        and fact.raw.period_end_date not in q_ends
                    ):
                        value = _sub(fact.raw.value, nine.raw.value)
                        flags = ["Q4_DERIVED"] if value is not None else ["Q4_DERIVED", "YTD_BASE_MISSING"]
                        rows.append(
                            _row(
                                company, fact, "Q",
                                nine.raw.period_end_date + timedelta(days=1),
                                fact.raw.period_end_date, value, Q4_DERIVED,
                                flags=flags,
                                fiscal_period=f"Q{_quarter_number(company, fiscal_year, fact.raw.period_end_date)}",
                            )
                        )

            else:
                # ผู้รายงานครึ่งปี (I-3): H1 = งวดเดี่ยว, H2 = FY − H1
                first_half = h_facts[0] if h_facts else None
                for fact in h_facts:
                    rows.append(
                        _row(
                            company, fact, "H",
                            fact.raw.period_start_date, fact.raw.period_end_date,
                            fact.raw.value, NO_TRANSFORM,
                        )
                    )
                for fact in y_facts:
                    rows.append(
                        _row(
                            company, fact, "Y",
                            fact.raw.period_start_date, fact.raw.period_end_date,
                            fact.raw.value, FY_DIRECT,
                        )
                    )
                    if first_half is None or fact.raw.period_end_date <= first_half.raw.period_end_date:
                        continue
                    if any(h.raw.period_end_date == fact.raw.period_end_date for h in h_facts):
                        continue                       # มี H2 รายงานตรง ๆ อยู่แล้ว
                    value = _sub(fact.raw.value, first_half.raw.value)
                    rows.append(
                        _row(
                            company, fact, "H",
                            first_half.raw.period_end_date + timedelta(days=1),
                            fact.raw.period_end_date, value, YTD_DIFF,
                            flags=["YTD_DIFF_APPLIED"],
                            fiscal_period="H2",
                        )
                    )

    return rows


SHARE_UNIT_SCALE_FACTORS = (1e3, 1e6, 1e-3, 1e-6)
SHARE_UNIT_RATIO_MIN = 0.2
SHARE_UNIT_RATIO_MAX = 5.0
SHARE_ANCHOR_ITEMS = frozenset({"shares_outstanding", "ordinary_shares_number"})
SHARE_WA_ITEMS = frozenset({"shares_diluted_wa", "shares_basic_wa"})


def _share_unit_scale_factor(value: float | None, reference: float | None) -> float | None:
    """Return a 10^3/10^6 (or inverse) factor when a share count is mis-scaled.

    A value already in the same order of magnitude as its reference (within
    0.2x–5x) is left untouched. Only exact thousand/million unit-scale shifts
    are considered, which keeps genuine share-count changes (buybacks, issuance,
    multi-class structures) intact.
    """
    if value is None or reference is None:
        return None
    try:
        value_f = float(value)
        reference_f = float(reference)
    except (TypeError, ValueError):
        return None
    if value_f <= 0 or reference_f <= 0:
        return None
    ratio = value_f / reference_f
    if SHARE_UNIT_RATIO_MIN <= ratio <= SHARE_UNIT_RATIO_MAX:
        return None
    candidates: list[tuple[float, float]] = []
    for factor in SHARE_UNIT_SCALE_FACTORS:
        candidate_ratio = value_f * factor / reference_f
        if SHARE_UNIT_RATIO_MIN <= candidate_ratio <= SHARE_UNIT_RATIO_MAX:
            candidates.append((abs(math.log(candidate_ratio)), factor))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _share_reference_value(
    row: CanonicalFact,
    anchors: Sequence[CanonicalFact],
    max_days: int = 500,
) -> float | None:
    """Nearest point-in-time share count (prefer same date, then nearest date)."""
    if not anchors:
        return None
    reference_rows = [
        anchor for anchor in anchors
        if anchor is not row
        and anchor.value_local is not None
        and anchor.value_local > 0
        and anchor.period_end_date is not None
        and row.period_end_date is not None
    ]
    if not reference_rows:
        return None
    same_date = [
        float(anchor.value_local) for anchor in reference_rows
        if anchor.period_end_date == row.period_end_date
        and anchor.value_local is not None
    ]
    if same_date:
        return float(sorted(same_date)[len(same_date) // 2])
    nearest = min(
        reference_rows,
        key=lambda anchor: abs((anchor.period_end_date - row.period_end_date).days),
    )
    if abs((nearest.period_end_date - row.period_end_date).days) > max_days:
        return None
    return float(nearest.value_local) if nearest.value_local is not None else None


def _normalize_share_units(rows: Sequence[CanonicalFact]) -> list[CanonicalFact]:
    """Normalize share counts stored in thousands/millions to actual shares.

    Detection is rule-based and ticker-agnostic:
      1. Point-in-time ``shares_outstanding`` / ``ordinary_shares_number`` rows
         are the primary scale anchors for weighted-average share rows.
      2. Anchor rows themselves are checked against adjacent anchor rows.
      3. If no point-in-time anchor exists, weighted-average rows are checked
         against the nearest row of the same line item.
    Only ~1e3 / ~1e6 scale differences are corrected; normal growth, buybacks,
    multi-class differences and stock splits are left untouched.
    """
    share_rows = [
        row for row in rows
        if row.line_item in SHARES_ITEMS
        and row.unit_basis == "shares"
        and row.value_local is not None
        and not (row.de_cumulation == Q4_DERIVED and row.line_item in SHARE_WA_ITEMS)
    ]
    if not share_rows:
        return list(rows)

    anchors = sorted(
        (row for row in share_rows if row.line_item in SHARE_ANCHOR_ITEMS),
        key=lambda row: (row.period_end_date or date.min, row.line_item),
    )
    normalized_anchors: list[CanonicalFact] = []
    for row in anchors:
        factor = None
        # Compare against the nearest anchor from the other anchor line first,
        # then against neighboring anchors from any line.
        others = [
            anchor for anchor in anchors
            if anchor is not row
            and anchor.value_local is not None
            and anchor.value_local > 0
        ]
        if others:
            reference = _share_reference_value(row, others)
            factor = _share_unit_scale_factor(row.value_local, reference)
        if factor is None:
            nearby = [
                anchor for anchor in anchors
                if anchor is not row and anchor.period_end_date != row.period_end_date
            ]
            if nearby:
                nearest = min(
                    nearby,
                    key=lambda anchor: abs(
                        (anchor.period_end_date - row.period_end_date).days
                    ),
                )
                factor = _share_unit_scale_factor(row.value_local, nearest.value_local)
        if factor is None or row.value_local is None:
            normalized_anchors.append(row)
            continue
        new_value = float(row.value_local) * factor
        flags = tuple(dict.fromkeys((*row.quality_flags, "SHARE_UNIT_NORMALIZED")))
        note = f"normalized share units x{factor:g}"
        normalized_anchors.append(replace(
            row,
            value_local=new_value,
            value_usd=None if row.value_usd is None else float(row.value_usd) * factor,
            quality_flags=flags,
            notes=note if not row.notes else f"{row.notes}; {note}",
        ))

    anchor_values = [
        anchor for anchor in normalized_anchors if anchor.value_local is not None
    ]
    adjusted_by_id: dict[int, CanonicalFact] = {
        id(row): row for row in rows
    }
    # Positional mapping preserves the exact original row ordering.
    for original, replaced_row in zip(anchors, normalized_anchors):
        adjusted_by_id[id(original)] = replaced_row

    wa_rows = sorted(
        (row for row in share_rows if row.line_item in SHARE_WA_ITEMS),
        key=lambda row: (row.period_end_date or date.min, row.line_item),
    )
    normalized_wa: list[CanonicalFact] = []
    for row in wa_rows:
        reference = _share_reference_value(row, anchor_values)
        if reference is None:
            same_item = [
                candidate for candidate in wa_rows
                if candidate is not row
                and candidate.line_item == row.line_item
                and candidate.period_end_date is not None
            ]
            if same_item:
                nearest = min(
                    same_item,
                    key=lambda candidate: abs(
                        (candidate.period_end_date - row.period_end_date).days
                    ),
                )
                reference = nearest.value_local
        factor = _share_unit_scale_factor(row.value_local, reference)
        if factor is None or row.value_local is None:
            normalized_wa.append(row)
            continue
        new_value = float(row.value_local) * factor
        flags = tuple(dict.fromkeys((*row.quality_flags, "SHARE_UNIT_NORMALIZED")))
        note = f"normalized share units x{factor:g}"
        normalized_wa.append(replace(
            row,
            value_local=new_value,
            value_usd=None if row.value_usd is None else float(row.value_usd) * factor,
            quality_flags=flags,
            notes=note if not row.notes else f"{row.notes}; {note}",
        ))
    for original, replaced_row in zip(wa_rows, normalized_wa):
        adjusted_by_id[id(original)] = replaced_row

    return [adjusted_by_id.get(id(row), row) for row in rows]


def normalize_share_units(rows: Sequence[CanonicalFact]) -> list[CanonicalFact]:
    """Public wrapper used by canonicalization and one-off DB repairs."""
    return _normalize_share_units(rows)


def _fix_q4_shares_eps(
    rows: Sequence[CanonicalFact], adr_ratio: float = 1.0
) -> list[CanonicalFact]:
    """Q4 cannot be derived by subtracting YTD shares/EPS.

    Q4 diluted/basic weighted-average shares use the FY average for the same
    line item (or the latest available quarter if FY shares are missing). Q4
    EPS is then recomputed as Q4 net income / Q4 diluted shares. This prevents
    negative or near-zero share counts in Q4.
    """
    share_line_items = ("shares_diluted_wa", "shares_basic_wa")
    annual_shares: dict[tuple[str, int], float] = {}
    quarter_shares: dict[tuple[str, int], list[CanonicalFact]] = defaultdict(list)
    q4_net_income: dict[int, float] = {}
    for row in rows:
        if row.period_type == "Y" and row.line_item in share_line_items and row.value_local is not None:
            annual_shares[(row.line_item, row.fiscal_year)] = row.value_local
        if row.period_type == "Q" and row.line_item in share_line_items:
            quarter_shares[(row.line_item, row.fiscal_year)].append(row)
        if (
            row.period_type == "Q"
            and row.de_cumulation == Q4_DERIVED
            and row.line_item == "net_income"
            and row.value_local is not None
        ):
            q4_net_income[row.fiscal_year] = row.value_local

    q4_diluted_shares: dict[int, float] = {}
    q4_share_values: dict[tuple[str, int, date], float | None] = {}
    for row in rows:
        if (
            row.period_type == "Q"
            and row.de_cumulation == Q4_DERIVED
            and row.line_item in share_line_items
        ):
            value = annual_shares.get((row.line_item, row.fiscal_year))
            if value is None:
                candidates = [
                    item for item in quarter_shares.get((row.line_item, row.fiscal_year), [])
                    if item.period_end_date < row.period_end_date
                    and item.value_local is not None
                ]
                value = candidates[-1].value_local if candidates else None
            q4_share_values[(row.line_item, row.fiscal_year, row.period_end_date)] = value
            if row.line_item == "shares_diluted_wa" and value is not None:
                q4_diluted_shares[row.fiscal_year] = value

    adjusted: list[CanonicalFact] = []
    for row in rows:
        if (
            row.period_type == "Q"
            and row.de_cumulation == Q4_DERIVED
            and row.line_item in share_line_items
        ):
            value = q4_share_values.get(
                (row.line_item, row.fiscal_year, row.period_end_date)
            )
            flags = [
                flag for flag in row.quality_flags
                if flag not in ("Q4_SHARES_FY", "Q4_SHARES_UNAVAILABLE")
            ]
            flags.append("Q4_SHARES_FY" if value is not None else "Q4_SHARES_UNAVAILABLE")
            adjusted.append(replace(
                row,
                value_local=value,
                value_usd=value,
                quality_flags=tuple(dict.fromkeys(flags)),
            ))
        elif (
            row.period_type == "Q"
            and row.de_cumulation == Q4_DERIVED
            and row.line_item == "eps_diluted"
        ):
            net_income = q4_net_income.get(row.fiscal_year)
            shares = q4_diluted_shares.get(row.fiscal_year)
            flags = [
                flag for flag in row.quality_flags
                if flag not in ("Q4_EPS_FROM_NI", "Q4_EPS_UNAVAILABLE")
            ]
            if net_income is not None and shares is not None and shares > 0:
                value = net_income / shares
                flags.append("Q4_EPS_FROM_NI")
            else:
                value = None
                flags.append("Q4_EPS_UNAVAILABLE")
            value_usd = (
                value * row.fx_to_usd * adr_ratio
                if value is not None else None
            )
            adjusted.append(replace(
                row,
                value_local=value,
                value_usd=value_usd,
                quality_flags=tuple(dict.fromkeys(flags)),
            ))
        else:
            adjusted.append(row)
    return adjusted


def _already_post_split(value: float | None, event: SplitEvent) -> bool:
    """Restated XBRL values are sometimes already on the post-split basis."""
    if value is None or event.post_value is None or event.post_value <= 0:
        return False
    return value >= event.post_value * 0.65


def _flag_balance_sheet_components(rows: Sequence[CanonicalFact]) -> list[CanonicalFact]:
    """Flag partial debt / missing cash components without fabricating zeros.

    Explicit ``0.0`` rows with a source tag are real reported values and count
    as present; only absent/None components produce the partial flags.
    """
    grouped: dict[tuple, list[CanonicalFact]] = defaultdict(list)
    for row in rows:
        if row.statement_type == "BS" and row.period_type == "I":
            grouped[(row.period_end_date, row.fiscal_year, row.fiscal_period)].append(row)
    adjusted: list[CanonicalFact] = []
    for row in rows:
        if row.statement_type != "BS" or row.period_type != "I":
            adjusted.append(row)
            continue
        group = grouped.get((row.period_end_date, row.fiscal_year, row.fiscal_period), [])
        by_item = {item.line_item: item for item in group}
        flags = list(row.quality_flags)
        short = by_item.get("short_term_debt")
        long = by_item.get("long_term_debt")
        if row.line_item in ("short_term_debt", "long_term_debt"):
            other = long if row.line_item == "short_term_debt" else short
            if other is None or other.value_local is None:
                flags.extend([
                    "DEBT_PARTIAL_COMPONENTS",
                    f"{row.line_item.upper()}_ONLY",
                ])
        if row.line_item in ("total_assets", "total_equity", "total_liabilities"):
            if (short is None or short.value_local is None) and (
                long is None or long.value_local is None
            ):
                flags.append("DEBT_COMPONENTS_MISSING")
            cash = by_item.get("cash_and_equivalents")
            if cash is None or cash.value_local is None:
                flags.append("CASH_MISSING")
        new_flags = tuple(dict.fromkeys(flags))
        if new_flags != row.quality_flags:
            adjusted.append(replace(row, quality_flags=new_flags))
        else:
            adjusted.append(row)
    return adjusted


def _apply_split_adjustments(rows: Sequence[CanonicalFact]) -> list[CanonicalFact]:
    """Rebase shares/EPS using the actual period-end split boundary.

    Detection prefers point-in-time ``shares_outstanding`` snapshots, because
    they expose the real split transition (e.g. AVGO Q3/2024 and NVDA Q2/2024).
    A restated value that is already on the post-split basis is not multiplied
    again.
    """
    instant_shares = [
        (row.period_end_date, row.value_local)
        for row in rows
        if row.line_item == "shares_outstanding"
        and row.period_type == "I"
        and row.value_local is not None
    ]
    events = detect_split_events_from_instants(instant_shares)
    if not events:
        ordinary_shares = [
            (row.period_end_date, row.value_local)
            for row in rows
            if row.line_item == "ordinary_shares_number"
            and row.period_type == "I"
            and row.value_local is not None
        ]
        events = detect_split_events_from_instants(ordinary_shares)
    use_dates = bool(events)
    if not events:
        annual_shares = {
            row.fiscal_year: row.value_local
            for row in rows
            if row.line_item == "shares_diluted_wa"
            and row.period_type == "Y"
            and row.value_local is not None
        }
        events = detect_split_events(annual_shares)
        use_dates = False
    if not events:
        return list(rows)

    share_lookup = {
        (row.fiscal_year, row.period_type, row.period_end_date): row.value_local
        for row in rows
        if row.line_item == "shares_diluted_wa" and row.value_local is not None
    }
    adjusted: list[CanonicalFact] = []
    for row in rows:
        if row.line_item not in ("shares_diluted_wa", "eps_diluted",
                                 "ordinary_shares_number"):
            adjusted.append(row)
            continue
        if row.value_local is None:
            adjusted.append(row)
            continue
        factor = 1.0
        for event in events:
            if use_dates:
                if event.event_date is None or row.period_end_date >= event.event_date:
                    continue
            else:
                if event.fiscal_year is None or row.fiscal_year >= event.fiscal_year:
                    continue
            if row.line_item in ("shares_diluted_wa", "ordinary_shares_number"):
                already_post = _already_post_split(row.value_local, event)
            else:
                reference = share_lookup.get(
                    (row.fiscal_year, row.period_type, row.period_end_date)
                )
                already_post = _already_post_split(reference, event)
            if not already_post:
                factor *= event.ratio
        if factor == 1.0:
            adjusted.append(row)
            continue
        value = (row.value_local * factor
                 if row.line_item in ("shares_diluted_wa", "ordinary_shares_number")
                 else row.value_local / factor)
        adjusted.append(
            replace(
                row,
                value_local=value,
                quality_flags=tuple(dict.fromkeys((*row.quality_flags, "SPLIT_ADJUSTED"))),
            )
        )
    return adjusted


def _normalize_signs(rows: Sequence[CanonicalFact]) -> list[CanonicalFact]:
    """G2: capex / dividends_paid / buybacks / interest_expense เก็บเป็นค่าบวก"""
    normalized: list[CanonicalFact] = []
    for row in rows:
        if (
            row.line_item in SIGN_MAGNITUDE_ITEMS
            and row.value_local is not None
            and row.value_local < 0
        ):
            row = replace(row, value_local=abs(row.value_local), notes="abs_applied")
        normalized.append(row)
    return normalized


def _period_key(row: CanonicalFact) -> tuple:
    return (row.statement_type, row.period_type, row.period_end_date, row.fiscal_year, row.fiscal_period)


def _derive_free_cash_flow(rows: Sequence[CanonicalFact]) -> list[CanonicalFact]:
    """fcf = ocf − capex (derived; 6-K ที่ ocf NULL → fcf NULL + flag เดิม)"""
    groups: dict[tuple, dict[str, CanonicalFact]] = defaultdict(dict)
    for row in rows:
        if row.statement_type != "CF" or row.period_type == "I":
            continue
        groups[(row.period_type, row.period_end_date, row.fiscal_year, row.fiscal_period)][row.line_item] = row

    derived: list[CanonicalFact] = []
    for items in groups.values():
        if "fcf" in items:
            continue
        ocf = items.get("ocf")
        if ocf is None:
            continue
        is_6k = "6K_HTML_UNAUDITED" in ocf.quality_flags
        capex = items.get("capex")
        if ocf.value_local is None:
            if not is_6k:
                continue
            value = None
            note = "derived: 6-K ocf unavailable -> NULL"
        elif capex is None or capex.value_local is None:
            continue
        else:
            value = ocf.value_local - capex.value_local
            note = "derived: ocf - capex"
        derived.append(
            replace(
                ocf,
                line_item="fcf",
                raw_value_local=None,
                value_local=value,
                source_tag=None,
                source_taxonomy=None,
                notes=note,
            )
        )
    return list(rows) + derived


def _apply_fallbacks(rows: Sequence[CanonicalFact], capital_model: str) -> list[CanonicalFact]:
    """G6: fallback เฉพาะ standard; bank/insurance/reit ห้าม derive (I-7)"""
    if capital_model in NO_DERIVED_MODELS:
        return list(rows)

    groups: dict[tuple, dict[str, CanonicalFact]] = defaultdict(dict)
    for row in rows:
        if row.statement_type != "IS" or row.period_type == "I":
            continue
        groups[(row.period_type, row.period_end_date, row.fiscal_year, row.fiscal_period)][row.line_item] = row

    derived: list[CanonicalFact] = []
    replaced: set[tuple] = set()

    for key, items in groups.items():
        revenue = items.get("revenue")
        cost = items.get("cost_of_revenue")
        gross = items.get("gross_profit")
        if (
            (gross is None or gross.value_local is None)
            and revenue is not None and cost is not None
            and revenue.value_local is not None and cost.value_local is not None
        ):
            value = revenue.value_local - cost.value_local
            base = gross or revenue
            derived.append(
                replace(
                    base,
                    line_item="gross_profit",
                    raw_value_local=None,
                    value_local=value,
                    source_tag=None,
                    source_taxonomy=None,
                    quality_flags=tuple(dict.fromkeys((*base.quality_flags, "FALLBACK_DERIVED"))),
                    notes="derived: revenue - cost_of_revenue",
                )
            )
            replaced.add((key, "gross_profit"))

        operating = items.get("operating_income")
        pretax = items.get("pretax_income")
        interest = items.get("interest_expense")
        if (
            (operating is None or operating.value_local is None)
            and pretax is not None and interest is not None
            and pretax.value_local is not None and interest.value_local is not None
        ):
            value = pretax.value_local + interest.value_local
            base = operating or pretax
            derived.append(
                replace(
                    base,
                    line_item="operating_income",
                    raw_value_local=None,
                    value_local=value,
                    source_tag=None,
                    source_taxonomy=None,
                    quality_flags=tuple(dict.fromkeys((*base.quality_flags, "FALLBACK_DERIVED"))),
                    notes="derived: pretax_income + interest_expense",
                )
            )
            replaced.add((key, "operating_income"))

    def _group_key(row: CanonicalFact) -> tuple:
        return (row.period_type, row.period_end_date, row.fiscal_year, row.fiscal_period)

    kept = [
        row for row in rows if (_group_key(row), row.line_item) not in replaced
    ]
    return kept + derived


LEASE_COMPONENT_ITEMS = {
    "operating_lease_liability": (
        "operating_lease_liability_current",
        "operating_lease_liability_noncurrent",
    ),
    "operating_lease_liabilities": (
        "operating_lease_liability_current",
        "operating_lease_liability_noncurrent",
    ),
    "finance_lease_liability": (
        "finance_lease_liability_current",
        "finance_lease_liability_noncurrent",
    ),
}


def _derive_lease_liabilities(rows: Sequence[CanonicalFact]) -> list[CanonicalFact]:
    """Derive Current + Noncurrent lease totals when a direct total is absent."""
    groups: dict[tuple, dict[str, CanonicalFact]] = defaultdict(dict)
    for row in rows:
        if row.statement_type != "BS" or row.period_type != "I":
            continue
        groups[(row.ticker, row.period_end_date, row.fiscal_year, row.fiscal_period)][row.line_item] = row
    derived: list[CanonicalFact] = []
    for items in groups.values():
        for total_item, (current_item, noncurrent_item) in LEASE_COMPONENT_ITEMS.items():
            if total_item in items:
                continue
            current = items.get(current_item)
            noncurrent = items.get(noncurrent_item)
            if current is None or noncurrent is None:
                continue
            if current.value_local is None or noncurrent.value_local is None:
                continue
            base = current
            derived.append(
                replace(
                    base,
                    line_item=total_item,
                    raw_value_local=None,
                    value_local=current.value_local + noncurrent.value_local,
                    source_tag=None,
                    source_taxonomy=None,
                    quality_flags=tuple(dict.fromkeys(
                        (*base.quality_flags, "LEASE_TOTAL_DERIVED")
                    )),
                    notes=f"derived: {current_item} + {noncurrent_item}",
                )
            )
    return list(rows) + derived


def _convert_currency(
    company: Company,
    rows: Sequence[CanonicalFact],
    fx_rates: Sequence[FxRate],
) -> tuple[list[CanonicalFact], list[Rejection]]:
    # C1 (Round 5.0): แยกสองแผนที่ — flow คีย์ (currency, start, end), closing คีย์ (currency, end)
    flow_map: dict[tuple[str, date, date], FxRate] = {}
    close_map: dict[tuple[str, date], FxRate] = {}
    for rate in fx_rates:
        if rate.period_start_date is not None:
            flow_map[(rate.currency, rate.period_start_date, rate.period_end_date)] = rate
        else:
            close_map[(rate.currency, rate.period_end_date)] = rate

    def _parent_window_rate(row: CanonicalFact) -> tuple[FxRate | None, bool]:
        """Fallback สำหรับแถว derived (Q4_DERIVED / H2 / YTD_DIFF Q2-Q3) ที่ไม่มี raw fact
        ตรง window เป๊ะ: เลือก window แม่ที่ครอบ [row.start..row.end] (จบที่ end เดียวกัน)
        ที่ span แคบสุด — เป็น proxy ที่ยอมรับได้ของงบสะสมตัวแม่ (เช่น YTD_DIFF Q3 ใช้ค่าเฉลี่ย
        ของงบ 9M) และจะถูกกำกับด้วย flag FX_PARENT_WINDOW; ห้าม default 1.0 เด็ดขาด."""
        if row.period_start_date is None:
            return None, False
        candidates = [
            (r, start) for (cur, start, end), r in flow_map.items()
            if cur == company.reporting_currency
            and end == row.period_end_date
            and start is not None
            and start <= row.period_start_date
        ]
        if not candidates:
            return None, False
        candidates.sort(key=lambda item: (item[0].period_end_date - item[1]).days)
        return candidates[0][0], True

    facts: list[CanonicalFact] = []
    rejected: list[Rejection] = []

    for row in rows:
        flags = list(row.quality_flags)
        if row.unit_basis == "shares":
            fx_to_usd = 1.0
            value_usd = row.value_local
        elif company.reporting_currency == "USD":
            fx_to_usd = 1.0
            if row.unit_basis == "per_share" and row.value_local is not None:
                # I-1: USD-reporting ADRs still convert per-ordinary-share
                # values to per-ADS (e.g. BP 1 ADS = 6 ordinary shares).
                value_usd = row.value_local * company.adr_ratio
            else:
                value_usd = row.value_local
            if "FX_FORCED_USD" not in flags:
                flags.append("FX_FORCED_USD")
        elif row.statement_type in ("IS", "CF"):
            rate: FxRate | None = None
            proxy = False
            if row.period_start_date is not None:
                rate = flow_map.get(
                    (company.reporting_currency, row.period_start_date, row.period_end_date)
                )
            if rate is None:
                rate, proxy = _parent_window_rate(row)
            if rate is None or rate.average_to_usd is None:
                rejected.append(
                    Rejection(
                        None,
                        "FX_MISSING",
                        f"{row.ticker} {row.line_item} {row.period_end_date.isoformat()}",
                    )
                )
                continue
            fx_to_usd = rate.average_to_usd
            if proxy:
                flags.append("FX_PARENT_WINDOW")
            factor = fx_to_usd * (company.adr_ratio if row.unit_basis == "per_share" else 1.0)
            value_usd = row.value_local * factor if row.value_local is not None else None
        else:
            rate = close_map.get((company.reporting_currency, row.period_end_date))
            if rate is None or rate.period_end_to_usd is None:
                rejected.append(
                    Rejection(
                        None,
                        "FX_MISSING",
                        f"{row.ticker} {row.line_item} {row.period_end_date.isoformat()}",
                    )
                )
                continue
            fx_to_usd = rate.period_end_to_usd
            factor = fx_to_usd * (company.adr_ratio if row.unit_basis == "per_share" else 1.0)
            value_usd = row.value_local * factor if row.value_local is not None else None

        facts.append(
            replace(
                row,
                fx_to_usd=fx_to_usd,
                value_usd=value_usd,
                quality_flags=tuple(dict.fromkeys(flags)),
            )
        )
    return facts, rejected


# ---------------------------------------------------------------------------
# Public helpers (I-1)
# ---------------------------------------------------------------------------


def convert_amount_usd(value_local: float | None, fx_to_usd: float) -> float | None:
    """ยอดรวมบริษัท: แปลงสกุลเงินเท่านั้น — ห้ามคูณ adr_ratio (I-1)"""
    return None if value_local is None else value_local * fx_to_usd


def convert_per_share_usd(
    value_local: float | None, fx_to_usd: float, adr_ratio: float
) -> float | None:
    """ค่าต่อหุ้น (EPS/BVPS): แปลงสกุลเงิน × adr_ratio (I-1)"""
    if value_local is None:
        return None
    return value_local * fx_to_usd * adr_ratio


def metric_applicability(capital_model: str) -> dict[str, bool]:
    """Metric gating for the capital-model archetypes.

    BDC / specialty finance is separated from commercial banks: both suppress
    industrial ratios and FCF/DCF-style metrics, while BDC keeps NAV/NII-style
    metrics applicable. Utility keeps operating/net margin and debt/coverage
    ratios (only FCF/DCF-style metrics are suppressed).
    """
    model = str(capital_model or "").strip().lower()
    if model not in set(CAPITAL_MODELS) | {"bdc"}:
        raise ValueError(f"unknown capital_model={capital_model!r}")
    skipped: set[str] = set()
    if model == "bdc":
        skipped |= BANK_BDC_SKIPPED_METRICS
    elif model == "bank":
        skipped |= BANK_BDC_SKIPPED_METRICS | BDC_CORE_METRICS
    elif model == "insurance":
        skipped |= FINANCIAL_SKIPPED_METRICS | BDC_CORE_METRICS
    elif model == "utility":
        skipped |= {"fcf", "fcf_yield", "dcf_value", "margin_of_safety"} | BDC_CORE_METRICS
    elif model == "reit":
        skipped |= FINANCIAL_SKIPPED_METRICS | {"peg", "graham_number", "pe_ttm"} | BDC_CORE_METRICS
    elif model == "unclassified":
        skipped |= set(METRIC_NAMES)
    return {name: name not in skipped for name in METRIC_NAMES}


def is_bdc_profile(facts: Sequence[CanonicalFact] | None) -> bool:
    """Rule-based balance/income profile for BDC / specialty finance.

    A bank-like issuer with investment income lines but no industrial revenue,
    gross profit or operating income is a portfolio-investment company (BDC).
    """
    rows = list(facts or [])
    if not rows:
        return False
    values_present = {
        row.line_item for row in rows
        if getattr(row, "value_local", None) is not None
        or getattr(row, "value_usd", None) is not None
    }
    has_investment_income = bool(values_present & {
        "interest_income", "dividend_income", "pik_interest",
        "portfolio_gains_losses",
    })
    has_industrial_statement = bool(values_present & {
        "revenue", "gross_profit", "operating_income", "cost_of_revenue",
    })
    return has_investment_income and not has_industrial_statement


def resolve_archetype(
    capital_model: str | None,
    *,
    facts: Sequence[CanonicalFact] | None = None,
    is_bdc: bool | None = None,
    ticker: str | None = None,
    sic_code: str | None = None,
    sic_description: str | None = None,
    company_name: str | None = None,
) -> str:
    """Resolve effective metric archetype (bank / bdc / utility / ...).

    Internal DB capital_model may remain ``bank`` for BDCs; callers use this
    rule-based resolver to separate BDC from commercial Bank without per-ticker
    code paths.
    """
    model = str(capital_model or "unclassified").strip().lower()
    if model == "bdc" or is_bdc is True:
        return "bdc"
    if model != "bank":
        return model
    if str(sic_code or "").strip() in BDC_SIC_CODES:
        return "bdc"
    text = f"{sic_description or ''} {company_name or ''}".lower()
    if any(token in text for token in BDC_NAME_TOKENS):
        return "bdc"
    if facts is not None and is_bdc_profile(facts):
        return "bdc"
    return "bank"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def canonicalize(
    company: Company,
    raw_facts: Sequence[RawFact],
    fx_rates: Sequence[FxRate] = (),
) -> CanonicalizationResult:
    """แปลง raw facts → CanonicalFact ตาม G1–G6

    - แถวที่ผิดกฎ (PARSE_ANOMALY / CURRENCY_MISMATCH / FX_MISSING) → ``rejected``
    - ไม่เขียน DB, ไม่เรียก network
    """
    prepared: list[_Prepared] = []
    rejected: list[Rejection] = []
    for raw in raw_facts:
        try:
            prepared.append(_prepare(company, raw))
        except _Reject as exc:
            rejected.append(Rejection(raw, exc.reason, exc.detail))

    winners = _select_winners(prepared)
    quarterly_fiscal_years = {item.fiscal_year for item in winners if item.period_type == "Q"}

    rows = _build_rows(company, winners, quarterly_fiscal_years)
    rows = _normalize_share_units(rows)
    rows = _fix_q4_shares_eps(rows, adr_ratio=company.adr_ratio)
    rows = _normalize_signs(rows)
    rows = _derive_free_cash_flow(rows)
    rows = _apply_fallbacks(rows, company.capital_model)
    rows = _derive_lease_liabilities(rows)
    rows = _flag_balance_sheet_components(rows)
    rows = _apply_split_adjustments(rows)

    facts, fx_rejections = _convert_currency(company, rows, fx_rates)
    rejected.extend(fx_rejections)

    facts.sort(
        key=lambda f: (
            f.ticker,
            f.statement_type,
            f.period_end_date,
            f.period_type,
            f.line_item,
        )
    )
    return CanonicalizationResult(facts=facts, rejected=rejected)


# ---------------------------------------------------------------------------
# TTM (I-4)
# ---------------------------------------------------------------------------


def _contiguous(window: Sequence[CanonicalFact]) -> bool:
    for previous, current in zip(window, window[1:]):
        if previous.period_end_date is None or current.period_start_date is None:
            return False
        gap = (current.period_start_date - previous.period_end_date).days
        if not (1 <= gap <= 10):
            return False
    return True


def _period_offset(base: date, years: int) -> date:
    try:
        return base.replace(year=base.year + years)
    except ValueError:
        return base.replace(year=base.year + years, day=28)


def _ttm_latest_active_remark(rows: Sequence[CanonicalFact]) -> str | None:
    """Remark from the latest-period ACTIVE fact carrying one.

    SUPERSEDED rows remain usable in TTM windows, but their remark must not
    mask the active source label (e.g. Q3'26 hybrid remark on TSM).
    """
    active = [
        r for r in rows
        if _active_ttm_fact(r)
        and getattr(r, "period_end_date", None) is not None
        and str(getattr(r, "remark", "") or "").strip()
    ]
    if not active:
        return None
    latest = max(active, key=lambda r: r.period_end_date)
    return str(latest.remark).strip()


def _matching_prior_period(candidates, current: CanonicalFact):
    """Find the same fiscal period one year earlier (tolerance 20 days)."""
    target = _period_offset(current.period_end_date, -1)
    matched = []
    for fact in candidates:
        if fact.period_end_date is None:
            continue
        if abs((fact.period_end_date - target).days) <= 20:
            matched.append(fact)
    if not matched:
        return None
    return max(matched, key=lambda f: f.period_end_date)


def _ttm_ytd_formula(line_item: str, rows: list[CanonicalFact],
                      current_type: str) -> TtmValue | None:
    """Cadence-aware FY + YTD_curr - YTD_prev (or Q-derived equivalent).

    Superseded rows are allowed only as the prior-year subtraction base, which
    is exactly why adr_sync_state keeps them instead of deleting them.
    """
    current_rows = sorted(
        (r for r in rows if r.period_type == current_type
         and _active_ttm_fact(r) and r.value_local is not None),
        key=lambda r: r.period_end_date,
    )
    if not current_rows:
        return None
    if current_type == "Y":
        return None
    current = current_rows[-1]
    annuals = sorted(
        (r for r in rows if r.period_type == "Y"
         and _active_ttm_fact(r) and r.value_local is not None
         and r.period_end_date < current.period_end_date),
        key=lambda r: r.period_end_date,
    )
    if not annuals:
        return None
    annual = annuals[-1]
    if (current.period_end_date - annual.period_end_date).days > 400:
        return None
    prior = _matching_prior_period(
        [r for r in rows if r.period_type == current_type
         and r.value_local is not None and r is not current],
        current,
    )
    if prior is None:
        return None
    value = annual.value_local + current.value_local - prior.value_local
    return TtmValue(
        line_item, value, "YTD", current.period_end_date,
        ("YTD_FY_BASE",), None,
        remark=_ttm_latest_active_remark(rows),
    )


def _ttm_q_ytd_formula(line_item: str, rows: list[CanonicalFact]) -> TtmValue | None:
    """TTM = FY + sum(active quarters after FY) - prior-year same quarters."""
    active_q = sorted(
        (r for r in rows if r.period_type == "Q" and _active_ttm_fact(r)
         and r.value_local is not None),
        key=lambda r: r.period_end_date,
    )
    annuals = sorted(
        (r for r in rows if r.period_type == "Y" and _active_ttm_fact(r)
         and r.value_local is not None),
        key=lambda r: r.period_end_date,
    )
    if not active_q or not annuals:
        return None
    current_q = active_q[-1]
    annual = None
    for candidate in reversed(annuals):
        if candidate.period_end_date < current_q.period_end_date:
            annual = candidate
            break
    if annual is None:
        return None
    post_fy_q = [q for q in active_q if q.period_end_date > annual.period_end_date]
    if not post_fy_q or len(post_fy_q) > 3:
        return None
    # Post-FY quarters must start at the first quarter after FY end and be
    # contiguous (e.g. Q1 or Q1..Q3). A lone Q2/qtr gap is not a 12M bridge.
    first = post_fy_q[0]
    if first.period_start_date is None:
        return None
    if not (1 <= (first.period_start_date - annual.period_end_date).days <= 10):
        return None
    for prev, cur in zip(post_fy_q, post_fy_q[1:]):
        if not _contiguous([prev, cur]):
            return None
    for q in post_fy_q:
        if q.value_local is None:
            return None
    all_q = [r for r in rows if r.period_type == "Q" and r.value_local is not None]
    prior_sum = 0.0
    for q in post_fy_q:
        prior = _matching_prior_period(
            [candidate for candidate in all_q if candidate is not q], q
        )
        if prior is None:
            return None
        prior_sum += prior.value_local
    value = annual.value_local + sum(q.value_local for q in post_fy_q) - prior_sum
    return TtmValue(
        line_item, value, "YTD", post_fy_q[-1].period_end_date,
        ("YTD_Q_DERIVED",), None,
        remark=_ttm_latest_active_remark(rows),
    )


def compute_ttm(facts: Sequence[CanonicalFact]) -> dict[str, TtmValue]:
    """TTM per line item with cadence-aware rules (3M / 6M / 9M).

    Priority:
      * 4 contiguous standalone quarters (ACTIVE + SUPERSEDED boundary
        rows from SEC_10Q/SEC_6K/SEC_20F-derived Q/YAHOO_Q) -> QUARTERS
      * 2 contiguous standalone half-year periods (6M, ACTIVE + SUPERSEDED
        boundary rows) -> HALVES
      * explicit FY + 9M_curr - 9M_prev (or H_curr - H_prev) -> YTD
      * FY + active post-FY quarters - prior-year matching quarters -> YTD
      * latest annual within 24 months -> FY_PROXY; otherwise NA
    SUPERSEDED rows stay SUPERSEDED in SQL and never enter FY sums, but a
    contiguous 12-month standalone window may include them as the bridge
    period (e.g. Q4'25 SUPERSEDED + Q1'26..Q3'26 ACTIVE).
    """
    flow = [
        fact
        for fact in facts
        if fact.statement_type in ("IS", "CF") and fact.period_type in ("Q", "H", "9M", "Y")
    ]
    latest_flow_anchor = max(
        (fact.period_end_date for fact in flow if fact.period_end_date is not None),
        default=None,
    )
    grouped: dict[str, list[CanonicalFact]] = defaultdict(list)
    for fact in flow:
        grouped[fact.line_item].append(fact)

    def _apply_ttm_revenue_scale_guard(
        candidate: TtmValue, rows: Sequence[CanonicalFact]
    ) -> TtmValue:
        """Reject 12M TTM revenue outside 0.5x–2.0x of latest SEC 20-F FY."""
        if candidate.line_item != "revenue" or candidate.method not in ("QUARTERS", "HALVES"):
            return candidate
        if candidate.value is None:
            return candidate
        fy_rows = [
            r for r in rows
            if r.period_type == "Y"
            and r.value_local is not None
            and str(getattr(r, "source", "") or "").upper() == "SEC_20F"
        ]
        if not fy_rows:
            return candidate
        fy = max(fy_rows, key=lambda r: r.period_end_date)
        if fy.value_local is None or fy.value_local <= 0:
            return candidate
        ratio = float(candidate.value) / float(fy.value_local)
        if ratio < TTM_FY_SCALE_MIN or ratio > TTM_FY_SCALE_MAX:
            return TtmValue(
                "revenue", float(fy.value_local), "FY_PROXY", fy.period_end_date,
                ("FY_PROXY_TTM", "TTM_FY_SCALE_REJECTED"),
                remark=_ttm_latest_active_remark(rows),
            )
        return candidate

    result: dict[str, TtmValue] = {}
    for line_item, rows in grouped.items():
        active_rows = [r for r in rows if _active_ttm_fact(r)]
        # 1) Four contiguous standalone 3M quarters. All four periods must
        # be non-null for THIS metric and the window must end at the latest
        # flow anchor; otherwise fall back to YTD/FY_PROXY (never partial sum).
        quarters = sorted(
            (r for r in rows
             if r.period_type == "Q" and r.period_end_date is not None),
            key=lambda r: r.period_end_date,
        )
        if len(quarters) >= 4:
            window = quarters[-4:]
            anchor_ok = (
                latest_flow_anchor is None
                or window[-1].period_end_date == latest_flow_anchor
            )
            if _contiguous(window) and anchor_ok:
                if all(r.value_local is not None for r in window):
                    result[line_item] = _apply_ttm_revenue_scale_guard(
                        TtmValue(
                            line_item,
                            sum(float(r.value_local) for r in window if r.value_local is not None),
                            "QUARTERS",
                            window[-1].period_end_date,
                            remark=_ttm_latest_active_remark(rows),
                        ),
                        rows,
                    )
                    continue

        # 2) Two direct standalone half-year periods (semiannual cadence,
        # including SUPERSEDED boundary halves). Both must be non-null for
        # this metric and end at the latest flow anchor.
        halves = sorted(
            (r for r in rows
             if r.period_type == "H" and r.period_end_date is not None),
            key=lambda r: r.period_end_date,
        )
        if len(halves) >= 2:
            window = halves[-2:]
            anchor_ok = (
                latest_flow_anchor is None
                or window[-1].period_end_date == latest_flow_anchor
            )
            if _contiguous(window) and anchor_ok:
                if all(r.value_local is not None for r in window):
                    result[line_item] = _apply_ttm_revenue_scale_guard(
                        TtmValue(
                            line_item,
                            sum(float(r.value_local) for r in window if r.value_local is not None),
                            "HALVES",
                            window[-1].period_end_date,
                            remark=_ttm_latest_active_remark(rows),
                        ),
                        rows,
                    )
                    continue

        # 3) Explicit 9M / H YTD formula: FY_latest + YTD_curr - YTD_prev.
        ytd = _ttm_ytd_formula(line_item, rows, "9M")
        if ytd is None:
            ytd = _ttm_ytd_formula(line_item, rows, "H")
        if ytd is not None:
            result[line_item] = ytd
            continue

        # 4) Quarterly cadence with fewer than 4 active post-FY quarters:
        # FY_latest + sum(post-FY active Q) - sum(prior-year matching Q).
        q_ytd = _ttm_q_ytd_formula(line_item, rows)
        if q_ytd is not None:
            result[line_item] = q_ytd
            continue

        # 5) Annual proxy.
        annual = sorted(
            (r for r in active_rows if r.period_type == "Y"),
            key=lambda r: r.period_end_date,
        )
        if not annual:
            annual = sorted(
                (r for r in rows if r.period_type == "Y"),
                key=lambda r: r.period_end_date,
            )
        if annual:
            latest = annual[-1]
            if latest.value_local is None:
                result[line_item] = TtmValue(
                    line_item, None, "NA", latest.period_end_date,
                    ("FY_PROXY_TTM",), "MISSING_VALUE",
                    remark=_ttm_latest_active_remark(rows),
                )
            elif not fy_proxy_within_horizon(
                latest.period_end_date, latest_flow_anchor
            ):
                result[line_item] = TtmValue(
                    line_item, None, "NA",
                    latest_flow_anchor or latest.period_end_date,
                    ("FY_PROXY_TTM", "FY_PROXY_STALE"), "STALE_FY_PROXY",
                    remark=_ttm_latest_active_remark(rows),
                )
            else:
                result[line_item] = TtmValue(
                    line_item, latest.value_local, "FY_PROXY",
                    latest.period_end_date, ("FY_PROXY_TTM",),
                    remark=_ttm_latest_active_remark(rows),
                )
            continue

        anchor = max((r.period_end_date for r in active_rows), default=None)
        reason = "MISSING_QUARTER" if quarters else "NO_DATA"
        result[line_item] = TtmValue(line_item, None, "NA", anchor, (), reason)

    return result


__all__ = [
    "Company",
    "RawFact",
    "FxRate",
    "CanonicalFact",
    "CanonicalizationResult",
    "Rejection",
    "TtmValue",
    "classify_duration",
    "fy_proxy_within_horizon",
    "share_class_eps_member_priority",
    "SHARE_CLASS_EPS_AXES",
    "TTM_FY_SCALE_MIN",
    "TTM_FY_SCALE_MAX",
    "SplitEvent",
    "STANDARD_SPLIT_RATIOS",
    "detect_split_events",
    "split_factor_for_year",
    "adjust_split_value",
    "canonicalize",
    "compute_ttm",
    "classify_duration",
    "unit_basis_for",
    "normalize_share_units",
    "convert_amount_usd",
    "convert_per_share_usd",
    "metric_applicability",
    "filter_segment_aggregate_rows",
    "is_bdc_profile",
    "resolve_archetype",
    "INDUSTRIAL_RATIO_METRICS",
    "BANK_BDC_SKIPPED_METRICS",
    "BDC_CORE_METRICS",
    "FINANCIAL_MODELS",
    "SIGN_MAGNITUDE_ITEMS",
]
