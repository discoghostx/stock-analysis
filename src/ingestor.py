"""Data Ingestion & DB Persistence Layer — Step 4.

3 ท่ออิสระ แยก DB transaction ตาม AGENT_ENTRYPOINT.md:

1) ``pipeline_registry_sec(ticker, force_refresh=False)``
   companies (New/Already gate) → SEC EDGAR (edgartools) → canonical.canonicalize()
   → fundamental_metrics — เขียนใน TX-1 (companies/sec_filings/canonical_financials/fundamental_metrics)
2) ``pipeline_macro()`` — macro_rates (TTL 7 วัน, 0 API calls ถ้า cache ยังสด) — TX-2
3) ``pipeline_market_daily(tickers)`` — market_daily (yfinance ทุกครั้งที่เรียก) — TX-3

หลักการ:
- ไม่เดาข้อมูล: ค่าไหนไม่มี → NULL/NA + เหตุผล
- ไม่แตะ UI
- ทุก write เป็น UPSERT ด้วย natural key ของ schema
- ชื่อคอลัมน์ตรวจกับ PRAGMA ก่อนเขียนทุกครั้ง (schema contract)
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse
from typing import Iterable, Sequence

import pandas as pd
import requests
import yfinance as yf
from bs4 import BeautifulSoup
from PIL import Image
from edgar import Company as EdgarCompany
from edgar import configure_http, set_identity

from src.canonical import (
    FINANCIAL_MODELS,
    INDUSTRIAL_RATIO_METRICS,
    BDC_CORE_METRICS,
    CanonicalFact,
    Company as CanonicalCompany,
    FxRate,
    RawFact,
    canonicalize,
    classify_duration,
    compute_ttm,
    filter_segment_aggregate_rows,
    fy_proxy_within_horizon,
    geography_member_level,
    is_bdc_profile,
    metric_applicability,
    normalize_geography_member,
    resolve_archetype,
    share_class_eps_member_priority,
    unit_basis_for,
)
from src.database import (
    DEFAULT_DB_PATH, accounting_standard_for,
    infer_accounting_standard_from_taxonomies,
    delete_revenue_segments_for_ticker,
    get_connection, init_db, list_product_showcase, list_segment_kpis,
    upsert_product_showcase, upsert_revenue_segment, upsert_segment_kpi,
)
from src import product_summary
from src.market_quality import (
    build_mc_share_flag,
    mc_share_divergence,
    merge_quality_notes,
    multiclass_evidence,
)

ENGINE_VERSION = "step4-0.4.0"
DEFAULT_SEC_IDENTITY = "StockAnalysisLocal research@stockanalysis.local"

ANNUAL_FORMS = {"US": "10-K", "ADR": "20-F"}
QUARTER_FORMS = {"US": "10-Q", "ADR": "6-K"}
# โควต้า 10 ปี: 10 annual + 12 quarterly
ALLOWED_FORM_TYPES = {
    "10-K", "10-Q", "20-F", "40-F", "6-K",
    "10-K/A", "10-Q/A", "20-F/A", "40-F/A", "6-K/A",
}

MAX_ANNUAL_FILINGS = 10
MAX_QUARTERLY_FILINGS = 12
# 6-K ของ ADR มี monthly report ปนจำนวนมาก → สแกนลึกขึ้นเพื่อให้ได้งบรายไตรมาสครบ 4 ไตรมาส
MAX_SIXK_FILINGS = 48
SEC_DOC_DELAY_SECONDS = 0.15          # เคารพ SEC 10 req/sec
HTTP_TIMEOUT_SECONDS = 90.0
RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY = 1.0                # exponential backoff 1s → 2s → 4s
FX_MIN_YEARS = 12

# adr_ratio ต้องมาจาก depositary (manual) — ค่าเหล่านี้เป็น registry ที่ Owner ระบุ
BDC_TICKERS = frozenset({"ARCC", "MAIN", "OBDC"})
BDC_SIC_CODES = frozenset({"6199", "6726"})
BDC_CAPITAL_MODEL_LABEL = "BDC / Specialty Finance (Justified P/B & Yield)"


def is_bdc_company(ticker: str | None = None, sic_code: str | None = None,
                   sic_description: str | None = None,
                   company_name: str | None = None) -> bool:
    """Detect Business Development Companies (BDC / specialty finance)."""
    code_text = str(ticker or "").strip().upper()
    if code_text in BDC_TICKERS:
        return True
    sic = str(sic_code or "").strip()
    if sic in BDC_SIC_CODES:
        return True
    description = f"{sic_description or ''} {company_name or ''}".strip().lower()
    return any(token in description for token in
               ("business development", "bdc", "specialty finance",
                "capital corp", "investment corp"))


ADR_RATIO_REGISTRY = {
    "TSM": 5.0,
    "GFS": 1.0,
    "ASML": 1.0,
    "NOK": 1.0,
    "NVO": 1.0,
    "ARM": 1.0,
    "SAP": 1.0,
    "SONY": 1.0,
    "BABA": 8.0,
    "JD": 2.0,
    "PDD": 4.0,
}
# Generic ADR ratio rounding tolerance (no ticker/ratio whitelist):
# nearest positive integer (or inverse 0.5) within ±5%.
ADR_RATIO_TOLERANCE = 0.05

MACRO_CORE_SERIES = ("DGS10", "AAA", "IXIC", "GSPC", "GOLD", "VIX", "BTC")
MACRO_TTL_DAYS = 7

# ---------------------------------------------------------------------------
# API call counters (ใช้พิสูจน์ gatekeeper/cache ในเทสต์)
# ---------------------------------------------------------------------------

API_CALLS: dict[str, int] = {"edgar": 0, "yfinance": 0, "fred": 0, "fear_greed": 0}


def reset_api_calls() -> None:
    for key in API_CALLS:
        API_CALLS[key] = 0


def api_calls() -> dict[str, int]:
    return dict(API_CALLS)


def _count(category: str) -> None:
    API_CALLS[category] = API_CALLS.get(category, 0) + 1


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
        return True
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        return exc.response.status_code == 429
    message = str(exc).lower()
    return any(token in message for token in
               ("429", "too many requests", "timed out", "timeout", "connection reset", "connection aborted"))


def _with_retry(label: str, func, *args, **kwargs):
    """Retry เฉพาะ timeout / HTTP 429 ด้วย exponential backoff (สูงสุด 3 ครั้ง)"""
    last_exc: Exception | None = None
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            return func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 — ตรวจชนิดเองด้านล่าง
            last_exc = exc
            if attempt >= RETRY_ATTEMPTS or not _is_retryable(exc):
                raise
            time.sleep(RETRY_BASE_DELAY * (2 ** (attempt - 1)))
    if last_exc is not None:
        raise last_exc


# ---------------------------------------------------------------------------
# SEC identity
# ---------------------------------------------------------------------------

_IDENTITY_SET = False


def resolve_sec_identity() -> str:
    """Read SEC identity from EDGAR_IDENTITY / SEC_USER_AGENT or fallback."""
    for variable in ("EDGAR_IDENTITY", "SEC_USER_AGENT"):
        value = os.environ.get(variable, "").strip()
        if value:
            return value
    return DEFAULT_SEC_IDENTITY


def _ensure_identity() -> str:
    global _IDENTITY_SET
    identity = resolve_sec_identity()
    if not _IDENTITY_SET:
        os.environ.setdefault("EDGAR_HTTP_TIMEOUT", str(HTTP_TIMEOUT_SECONDS))
        configure_http(timeout=HTTP_TIMEOUT_SECONDS)
        set_identity(identity)
        _IDENTITY_SET = True
    return identity


# ---------------------------------------------------------------------------
# Column contract (schema §5) — ตรวจก่อนเขียนทุกท่อ
# ---------------------------------------------------------------------------

CANONICAL_COLUMNS = (
    "ticker", "filing_id", "statement_type", "line_item", "period_type",
    "period_end_date", "period_start_date", "duration_days", "fiscal_year",
    "fiscal_period", "unit_basis", "raw_value_local", "value_local",
    "de_cumulation", "fx_to_usd", "value_usd", "reporting_currency",
    "source_taxonomy", "source_tag", "quality_flag", "quality_flags", "notes",
    "accounting_standard", "filed_date", "source", "status", "remark",
)

COMPANY_COLUMNS = (
    "ticker", "cik", "company_name", "security_type", "security_type_source",
    "exchange", "reporting_currency", "reporting_currency_source",
    "trading_currency", "adr_ratio", "adr_ratio_source", "capital_model",
    "fiscal_year_end", "fiscal_year_end_source", "sic_code", "sic_description",
    "is_active", "sec_sync_status", "last_sec_sync_at", "accounting_standard",
)

FILING_COLUMNS = (
    "ticker", "accession_number", "form_type", "is_amendment", "filed_date",
    "period_end_date", "duration_days", "period_type", "fiscal_year",
    "fiscal_period", "source_url", "raw_path", "parse_status", "parse_error",
    "quality_flags",
)

METRIC_COLUMNS = (
    "ticker", "metric_name", "as_of_date", "period_end_date", "capital_model",
    "metric_value", "status", "na_reason", "inputs_json", "engine_version",
)

MARKET_COLUMNS = (
    "ticker", "price_date", "close_price_local", "fx_to_usd", "close_price_usd",
    "shares_outstanding", "market_cap_usd", "beta", "forward_eps_usd",
    "growth_estimate", "earnings_date",
    "yahoo_dividend_yield_pct", "yahoo_dividend_rate",
    "yahoo_five_year_avg_yield_pct", "yahoo_ex_dividend_date",
    "ema_200", "price_vs_ema200_pct", "rsi_14", "macd_line", "macd_signal",
    "macd_hist", "volume_latest", "volume_avg_20d", "volume_ratio",
    "candle_summary", "tech_as_of_date",
    "source", "fetch_status", "quality_notes",
)

DIVIDEND_HISTORY_COLUMNS = (
    "ticker", "ex_date", "fiscal_year", "amount", "currency",
    "price_on_ex_date", "price_date_used", "yield_on_ex_date_pct",
    "pay_date", "source", "fetched_at",
)

MACRO_COLUMNS = ("series_code", "observation_date", "value", "unit", "source")
MACRO_OHLC_COLUMNS = (
    "series_code", "observation_date", "open", "high", "low", "close", "source"
)


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}


def verify_schema_contract(conn: sqlite3.Connection) -> None:
    """ยืนยันว่าคอลัมน์ที่ ingestor จะเขียนมีอยู่ใน schema จริงครบ 100%"""
    checks = {
        "companies": COMPANY_COLUMNS,
        "canonical_financials": CANONICAL_COLUMNS,
        "sec_filings": FILING_COLUMNS,
        "fundamental_metrics": METRIC_COLUMNS,
        "market_daily": MARKET_COLUMNS,
        "dividend_history": DIVIDEND_HISTORY_COLUMNS,
        "macro_rates": MACRO_COLUMNS,
        "macro_ohlc": MACRO_OHLC_COLUMNS,
    }
    problems = []
    for table, columns in checks.items():
        existing = _table_columns(conn, table)
        missing = [c for c in columns if c not in existing]
        if missing:
            problems.append(f"{table}: missing {missing}")
    if problems:
        raise RuntimeError("schema contract mismatch: " + "; ".join(problems))


# ---------------------------------------------------------------------------
# Concept → canonical line_item mapping (spec §6 tag priorities)
# ---------------------------------------------------------------------------

RPO_CONCEPT_TAGS = (
    "RevenueRemainingPerformanceObligation",
    "RevenueRemainingPerformanceObligationExpectedTimingOfSatisfactionPeriod1",
    "RevenueRemainingPerformanceObligationAmount",
    "RemainingPerformanceObligation",
    "TransactionPriceAllocatedToRemainingPerformanceObligations",
    "ContractWithCustomerLiability",
)
BACKLOG_CONCEPT_TAGS = (
    "OrderBacklog",
    "UnfilledOrders",
    "UnfilledCustomerOrders",
    "Backlog",
    "BacklogAmount",
    "OrderBacklogAmount",
    "OrdersBacklog",
    "TotalBacklog",
    "ContractBacklog",
    "RemainingBacklog",
    "UnfilledOrderBacklog",
    "BacklogOrders",
)
_RPO_TAG_RANK = {tag: rank for rank, tag in enumerate(RPO_CONCEPT_TAGS)}
_BACKLOG_TAG_RANK = {tag: rank for rank, tag in enumerate(BACKLOG_CONCEPT_TAGS)}
RPO_BACKLOG_LINE_ITEMS = frozenset({"rpo", "backlog"})

# R5.4-fix: single-winner debt competition — ตรวจเฉพาะสองรายการนี้
_DEBT_COMPETITION_ITEMS = frozenset({"short_term_debt", "long_term_debt"})

# R5.4-DBA: Disjoint-Bucket Additive — เฉพาะ tag ที่ไม่มี marker ฝั่งชัดเจน
_DEBT_SIDE_MARKER_RE = re.compile(r"noncurrent$|current$|^current|^noncurrent|^longterm")
_DBA_PARENT_SHORT = {"LiabilitiesCurrent"}
_DBA_PARENT_LONG = {"Liabilities", "LiabilitiesNoncurrent",
                    "LiabilitiesAndStockholdersEquity"}


def _debt_side_marked(local: str) -> bool:
    """tag ที่มี prefix/suffix บอกฝั่งชัดเจน (ห้าม override ด้วย calc parent)."""
    compact = re.sub(r"[^a-z0-9]", "", str(local).lower())
    return bool(_DEBT_SIDE_MARKER_RE.search(compact))


def _single_calc_parent(calc_trees, taxonomy: str, local: str) -> str | None:
    """parent element เดียว (ไม่รวม namespace) ของ concept ใน calc linkbase
    (เฉพาะ roles ที่เป็น balance sheet/financial position). คืน None ถ้าไม่มี/
    มีหลาย parent/ไม่มี linkbase."""
    if not calc_trees:
        return None
    element = f"{taxonomy}_{local}"
    parents: set[str] = set()
    for role, tree in calc_trees.items():
        if not re.search(r"balance|financialposition", role, re.I):
            continue
        nodes = getattr(tree, "all_nodes", None) or {}
        if element not in nodes:
            continue
        for pid, pnode in nodes.items():
            if element in (getattr(pnode, "children", None) or []):
                parents.add(str(pid).split("_", 1)[1])
    return parents.pop() if len(parents) == 1 else None


def _debt_additive_excluded(loser: str, winner: str) -> bool:
    """exclusion set ของ DBA — view ที่รวมฝั่งอื่น/ซ้ำกัน ห้ามบวกเด็ดขาด."""
    if loser == "LongTermDebt" and winner != "LongTermDebt":
        return True
    if loser.endswith("IncludingCurrentMaturities"):
        return True
    if (loser == "DebtCurrent"
            and winner.startswith(("LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"))):
        return True
    if (winner == "DebtCurrent"
            and loser.startswith(("LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"))):
        return True
    return False

TAG_PRIORITY: dict[tuple[str, str], tuple[str, ...]] = {
    ("IS", "revenue"): (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues", "RevenuesNetOfInterestExpense",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "RegulatedAndUnregulatedOperatingRevenue",
        "OperatingRevenues", "RegulatedOperatingRevenue",
        "ElectricUtilityRevenue", "GasUtilityRevenue", "WaterUtilityRevenue",
        "UtilityRevenue", "Revenue", "RevenueFromContractsWithCustomers",
        "SalesRevenueNet",
    ),
    ("IS", "cost_of_revenue"): ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfSales"),
    ("IS", "gross_profit"): ("GrossProfit",),
    ("IS", "rnd"): ("ResearchAndDevelopmentExpense",),
    ("IS", "sga"): ("SellingGeneralAndAdministrativeExpense", "AdministrativeExpense"),
    ("IS", "operating_expenses"): ("OperatingExpenses", "OperatingExpense"),
    ("IS", "operating_income"): ("OperatingIncomeLoss", "ProfitLossFromOperatingActivities"),
    ("IS", "interest_expense"): (
        "InterestExpense", "InterestExpenseNonoperating", "FinanceCosts",
        "InterestExpenseDeposits", "InterestExpenseBorrowings",
        "InterestExpenseAggregateExpenses",
    ),
    ("IS", "interest_income"): (
        "InvestmentIncomeInterest",
        "InterestIncomeCalculatedUsingEffectiveInterestMethod", "OtherInterestIncome",
        "RevenueFromInterest", "FinanceIncome",
        "InterestAndDividendIncomeOperating", "InterestAndFeeIncomeLoansAndLeases",
        "InterestIncomeOperating", "GrossInvestmentIncomeOperating",
    ),
    ("IS", "provision_credit_losses"): (
        "ProvisionForLoanLeaseAndOtherLosses", "ProvisionForLoanAndLeaseLosses",
        "ProvisionForCreditLosses",
    ),
    ("IS", "dividend_income"): (
        "DividendIncomeOperating", "InvestmentIncomeDividend", "DividendIncome",
    ),
    ("IS", "fee_other_income"): (
        "NoninterestIncome", "FeesAndCommissions", "FeeAndCommissionIncome",
        "OtherOperatingIncome",
    ),
    ("IS", "pik_interest"): ("PaidInKindInterest", "InterestIncomePaidInKind"),
    ("IS", "portfolio_gains_losses"): (
        "GainLossOnInvestments", "RealizedInvestmentGainsLosses",
        "UnrealizedGainLossOnInvestments",
    ),
    ("IS", "premiums_earned"): ("PremiumsEarnedNet", "InsurancePremiumsRevenueNet"),
    ("IS", "policy_claims_benefits"): (
        "PolicyholderBenefitsAndClaimsIncurredNet", "BenefitsLossesAndExpenses",
    ),
    ("IS", "other_nonoperating"): ("NonoperatingIncomeExpense", "OtherGainsLosses"),
    # GAAP Net Income supporting template (5 reconciliation sub-items)
    ("IS", "net_investment_other_non_op"): (
        "NonoperatingIncomeExpense", "OtherNonoperatingIncomeExpense",
        "InvestmentIncomeNonoperating",
    ),
    ("IS", "net_income_continuing_ops"): (
        "IncomeLossFromContinuingOperations",
        "IncomeLossFromContinuingOperationsIncludingPortionAttributableToNoncontrollingInterest",
    ),
    ("IS", "discontinued_operations"): (
        "IncomeLossFromDiscontinuedOperationsNetOfTaxAttributableToReportingEntity",
        "IncomeLossFromDiscontinuedOperationsNetOfTax",
    ),
    ("IS", "non_controlling_interest"): (
        "NetIncomeLossAttributableToNoncontrollingInterest",
    ),
    ("IS", "preferred_stock_distribution"): (
        "PreferredStockDividendsIncomeStatementImpact", "DividendsPreferredStock",
    ),
    ("IS", "pretax_income"): (
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        "ProfitLossBeforeTax",
    ),
    ("IS", "income_tax_expense"): ("IncomeTaxExpenseBenefit", "IncomeTaxExpenseContinuingOperations"),
    ("IS", "net_income"): ("NetIncomeLoss", "ProfitLoss"),
    ("IS", "net_income_common"): (
        "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLossAttributableToOwnersOfParent",
    ),
    ("IS", "eps_basic"): ("EarningsPerShareBasic", "BasicEarningsLossPerShare"),
    ("IS", "eps_diluted"): ("EarningsPerShareDiluted", "DilutedEarningsLossPerShare"),
    ("IS", "shares_basic_wa"): (
        "WeightedAverageNumberOfSharesOutstandingBasic",
        "WeightedAverageNumberOfOrdinarySharesOutstandingBasic",
        "WeightedAverageShares",
    ),
    ("IS", "shares_diluted_wa"): (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "AdjustedWeightedAverageShares",
    ),
    ("IS", "dividends_per_share"): ("CommonStockDividendsPerShareDeclared", "DividendsPerShare"),
    ("BS", "cash_and_equivalents"): ("CashAndCashEquivalentsAtCarryingValue", "CashAndCashEquivalents", "Cash"),
    ("BS", "short_term_investments"): ("ShortTermInvestments", "MarketableSecuritiesCurrent", "CurrentInvestments"),
    ("BS", "accounts_receivable"): (
        "AccountsReceivableNetCurrent", "ReceivablesNetCurrent",
        "AccountsNotesAndLoansReceivableNetCurrent", "CurrentTradeReceivables",
        "TradeAndOtherCurrentReceivables",
    ),
    ("BS", "inventory"): (
        "InventoryNet", "InventoryFinishedGoodsNetOfReserves", "Inventories",
    ),
    ("BS", "other_current_assets"): ("OtherAssetsCurrent",),
    ("BS", "current_assets"): ("AssetsCurrent", "CurrentAssets"),
    ("BS", "ppe_net"): ("PropertyPlantAndEquipmentNet", "PropertyPlantAndEquipment"),
    ("BS", "goodwill"): ("Goodwill",),
    ("BS", "intangibles"): ("IntangibleAssetsNetExcludingGoodwill", "IntangibleAssetsOtherThanGoodwill"),
    ("BS", "intangible_assets"): (
        "IntangibleAssetsNetExcludingGoodwill",
        "FiniteLivedIntangibleAssetsNet",
        "IndefiniteLivedIntangibleAssetsExcludingGoodwill",
    ),
    ("BS", "long_term_investments"): ("LongTermInvestments",),
    ("BS", "total_assets"): ("Assets",),
    ("BS", "accounts_payable"): (
        "AccountsPayableCurrent", "AccountsPayableAndAccruedLiabilitiesCurrent",
        "TradeAndOtherCurrentPayablesToTradeSuppliers", "TradeAndOtherCurrentPayables",
        "TradeAndOtherPayablesCurrent",
    ),
    ("BS", "short_term_debt"): (
        "ShortTermBorrowings", "LongTermDebtCurrent", "DebtCurrent", "CurrentBorrowings",
        "CurrentPortionOfLongtermBorrowings",
        # MUFG (bank) ติดป้ายบรรทัด "Due to trust accounts and other short-term
        # borrowings" เป็น OtherShortTermBorrowings หลัง FY2019 — ไว้ท้ายสุด
        # (priority ต่ำสุด) เพื่อไม่ให้ไปแย่ง tag หลักของหุ้นตัวอื่น
        "OtherShortTermBorrowings",
        # Tag Batch R5.3 (2026-12-17, อนุมัติแล้ว): KO เปลี่ยนจาก LongTermDebtCurrent
        # เป็น LongTermDebtAndCapitalLeaseObligationsCurrent หลัง FY2024 (long tag
        # plain เป็น noncurrent — ไม่ซ้อน); NOK ใช้ IFRS
        # CurrentBorrowingsAndCurrentPortionOfNoncurrentBorrowings
        "LongTermDebtAndCapitalLeaseObligationsCurrent",
        "CurrentBorrowingsAndCurrentPortionOfNoncurrentBorrowings",
        # R5.4-finish (BHP 20-F): borrowings ถูกเก็บใต้ Disclosures —
        # LoansReceived/OtherBorrowings (IFRS) แยกส่วน current/noncurrent
        "CurrentLoansReceivedAndCurrentPortionOfNoncurrentLoansReceived",
        "OtherCurrentBorrowingsAndCurrentPortionOfOtherNoncurrentBorrowings",
        # R5.4-fix: KO 10-Q มี NotesAndLoansPayableCurrent (ส่วน current เล็ก)
        # แยกจาก LongTermDebtAndCapitalLeaseObligationsCurrent — ไว้ท้ายสุด
        # เพื่อให้ tag หลักชนะ และติด DEBT_TAG_COMPETITION แทนการบวกซ้ำ
        "NotesAndLoansPayableCurrent",
    ),
    ("BS", "current_liabilities"): ("LiabilitiesCurrent", "CurrentLiabilities"),
    ("BS", "long_term_debt"): (
        "LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
        "NoncurrentBorrowings", "LongtermBorrowings",
        # Tag Batch R5.3 (2026-12-17): TMDX ใช้ ConvertibleDebtNoncurrent
        # (convertible notes 2028) — ไว้ท้ายสุด กันไม่ให้ไปแย่ง tag หลัก
        "ConvertibleDebtNoncurrent",
        # R5.4-finish (BHP 20-F): noncurrent portion ของ LoansReceived/
        # OtherBorrowings ใต้ Disclosures
        "NoncurrentPortionOfNoncurrentLoansReceived",
        "NoncurrentPortionOfOtherNoncurrentBorrowings",
        # R5.4-fix: NotesAndLoansPayable = tag หนี้ระยะยาวตาม us-gaap (KO 10-Q
        # วางบรรทัด current $73M ไว้ใต้ tag นี้ — ไว้ท้ายสุด: tag หลักชนะ +
        # DEBT_TAG_COMPETITION จับมูลค่าไว้เป็นหลักฐาน ไม่บวกซ้ำ)
        "NotesAndLoansPayable",
    ),
    ("BS", "operating_lease_liability"): ("OperatingLeaseLiability",),
    ("BS", "operating_lease_liabilities"): ("OperatingLeaseLiability",),
    ("BS", "operating_lease_liability_current"): ("OperatingLeaseLiabilityCurrent",),
    ("BS", "operating_lease_liability_noncurrent"): ("OperatingLeaseLiabilityNoncurrent",),
    ("BS", "finance_lease_liability"): ("FinanceLeaseLiability", "LeaseLiabilities"),
    ("BS", "finance_lease_liability_current"): (
        "FinanceLeaseLiabilityCurrent", "CurrentLeaseLiabilities",
    ),
    ("BS", "finance_lease_liability_noncurrent"): (
        "FinanceLeaseLiabilityNoncurrent", "NoncurrentLeaseLiabilities",
    ),
    ("BS", "total_liabilities"): ("Liabilities",),
    ("BS", "total_equity"): (
        "StockholdersEquity", "Equity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    ("BS", "minority_interest"): ("MinorityInterest", "NoncontrollingInterests"),
    ("BS", "retained_earnings"): ("RetainedEarningsAccumulatedDeficit", "RetainedEarnings"),
    ("BS", "shares_outstanding"): ("CommonStockSharesOutstanding", "NumberOfSharesOutstanding"),
    ("BS", "ordinary_shares_number"): (
        "CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding",
    ),
    ("BS", "real_estate_assets"): ("RealEstateInvestmentPropertyNet",),
    ("CF", "net_income_cf"): ("NetIncomeLoss", "ProfitLoss"),
    ("CF", "depreciation_amortization"): (
        "DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
        "DepreciationAmortisationExpense", "DepreciationAndAmortization",
        "AdjustmentsForDepreciationAndAmortisationExpense",
        "DepreciationAndAmortisationExpense",
        "AdjustmentsForDepreciationExpense", "AdjustmentsForAmortisationExpense",
        "Depreciation", "Amortizationofintangibleandrightofuseassets",
    ),
    ("CF", "stock_based_comp"): (
        "ShareBasedCompensation", "AllocatedShareBasedCompensationExpense",
        "ExpenseFromShareBasedPaymentTransactionsWithEmployees",
        "ShareBasedPaymentExpense",
        "AdjustmentsForSharebasedPayments",
        "ShareBasedPaymentTransactions",
        "ExpenseFromSharebasedPaymentTransactionsWithEmployees",
        "StockIssuedDuringPeriodValueShareBasedCompensation",
    ),
    ("CF", "deferred_tax"): (
        "DeferredIncomeTaxExpenseBenefit", "DeferredTaxExpenseIncomeRecognisedInProfitOrLoss",
    ),
    ("CF", "working_capital_change"): ("IncreaseDecreaseInOperatingCapital", "IncreaseDecreaseInWorkingCapital"),
    ("CF", "ocf"): ("NetCashProvidedByUsedInOperatingActivities", "CashFlowsFromUsedInOperatingActivities"),
    ("CF", "capex"): (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireOtherPropertyPlantAndEquipment",
        "PaymentsToAcquirePropertyPlantAndEquipmentAndIntangibleAssets",
        "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities",
        "AdditionsToPropertyPlantAndEquipment",
        "PurchaseOfPropertyPlantAndEquipmentIntangibleAssetsOtherThanGoodwillInvestmentPropertyAndOtherNoncurrentAssets",
        "PaymentsToAcquireProductiveAssets",
        "CapitalExpendituresOfFPL",
        "IndependentPowerInvestments",
        "PaymentsForProceedsFromNuclearFuel",
        "OtherCapitalExpenditures",
    ),
    ("CF", "intangible_capex"): (
        "PaymentsToAcquireIntangibleAssets",
        "PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities",
    ),
    ("CF", "interest_paid"): (
        "InterestPaidNet", "InterestPaid",
        "InterestPaidClassifiedAsOperatingActivities",
        "InterestPaidClassifiedAsFinancingActivities",
    ),
    ("CF", "beginning_cash"): (
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "CashAndCashEquivalentsAtCarryingValue",
    ),
    ("CF", "ending_cash"): (
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "CashAndCashEquivalentsAtCarryingValue",
    ),
    ("CF", "change_in_cash"): (
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect",
        "CashAndCashEquivalentsPeriodIncreaseDecrease",
    ),
    ("CF", "income_tax_paid"): ("IncomeTaxesPaidNet", "IncomeTaxesPaid"),
    ("CF", "issuance_of_capital_stock"): (
        "ProceedsFromIssuanceOfCommonStock", "ProceedsFromStockOptionsExercised",
    ),
    ("CF", "acquisitions"): ("PaymentsToAcquireBusinessesNetOfCashAcquired",),
    ("CF", "investing_cash_flow"): (
        "NetCashProvidedByUsedInInvestingActivities", "CashFlowsFromUsedInInvestingActivities",
    ),
    ("CF", "debt_issued"): (
        "ProceedsFromIssuanceOfLongTermDebt", "ProceedsFromIssuanceOfDebt",
        "ProceedsFromBorrowingsClassifiedAsFinancingActivities",
    ),
    ("CF", "debt_repaid"): ("RepaymentsOfLongTermDebt", "RepaymentsOfBorrowingsClassifiedAsFinancingActivities"),
    ("CF", "dividends_paid"): (
        "PaymentsOfDividendsCommonStock", "PaymentsOfDividends",
        "DividendsPaid", "DividendsPaidClassifiedAsFinancingActivities",
        "DividendsPaidClassifiedAsOperatingActivities",
        "DividendsPaidToEquityHoldersOfParentClassifiedAsFinancingActivities",
        "PaymentsOfOrdinaryDividends", "DividendsCommonStockCash",
        "DividendsPaidOrdinaryShares",
    ),
    ("CF", "buybacks"): (
        "PaymentsForRepurchaseOfCommonStock", "PaymentsForRepurchaseOfEquity",
        "PaymentsToAcquireOrRedeemEntitysShares", "PurchaseOfTreasuryShares",
    ),
    ("CF", "financing_cash_flow"): (
        "NetCashProvidedByUsedInFinancingActivities", "CashFlowsFromUsedInFinancingActivities",
    ),
    ("CF", "fx_effect"): (
        "EffectOfExchangeRateOnCashAndCashEquivalents",
        "EffectOfExchangeRateChangesOnCashAndCashEquivalents",
    ),
    ("CF", "net_change_in_cash"): (
        "CashAndCashEquivalentsPeriodIncreaseDecrease", "IncreaseDecreaseInCashAndCashEquivalents",
    ),
    ("BS", "rpo"): RPO_CONCEPT_TAGS,
    ("BS", "backlog"): BACKLOG_CONCEPT_TAGS,
}

STATEMENT_CODE = {
    "IncomeStatement": "IS",
    "BalanceSheet": "BS",
    "CashFlowStatement": "CF",
}
# some filings classify statement facts under these (TSM 20-F FY2024):
# ใช้เป็น fallback แต่ต้องแพ้ fact จาก primary statement เสมอ
FALLBACK_STATEMENTS = {"ComprehensiveIncome", "Disclosures", "StatementOfEquity"}
FILING_PERIOD_GRACE_DAYS = 7
STATEMENT_ORDER = {"IS": 0, "BS": 1, "CF": 2}

# D&A components that must be summed for a single issuer/period.
# These pairs are complementary (PP&E depreciation + intangible/ROU amortization);
# a single total tag is never summed with its component breakdowns.
DA_ADDITIVE_COMPONENTS: dict[str, tuple[str, ...]] = {
    "AVGO": ("Amortizationofintangibleandrightofuseassets", "Depreciation"),
    "TSM": ("AdjustmentsForDepreciationExpense", "AdjustmentsForAmortisationExpense"),
}
DA_PARENTHETICAL_TAGS = {
    "AdjustmentsForDepreciationAndAmortisationExpense",
    "DepreciationAndAmortisationExpense",
    "AdjustmentsForDepreciationExpense",
    "AdjustmentsForAmortisationExpense",
}

# NEE reports CapEx as four complementary Cash Flow lines. Sum only these
# components; never add the disclosure total
# CapitalExpendituresIndependentPowerInvestmentsAndNuclearFuelPurchases.
CAPEX_ADDITIVE_COMPONENTS: dict[str, tuple[str, ...]] = {
    "NEE": (
        "CapitalExpendituresOfFPL",
        "IndependentPowerInvestments",
        "PaymentsForProceedsFromNuclearFuel",
        "OtherCapitalExpenditures",
    ),
}
CAPEX_EXCLUDED_TAGS: dict[str, frozenset[str]] = {
    "NEE": frozenset({
        "CapitalExpendituresIndependentPowerInvestmentsAndNuclearFuelPurchases",
    }),
}

# reverse index: (statement_type, local_concept) -> (line_item, priority)
CONCEPT_INDEX: dict[tuple[str, str], tuple[str, int]] = {}
for (_stmt, _item), _tags in TAG_PRIORITY.items():
    for _rank, _tag in enumerate(_tags):
        CONCEPT_INDEX.setdefault((_stmt, _tag), (_item, _rank))

# global fallback index: local_concept -> [(priority, statement, line_item), ...]
GLOBAL_CONCEPT_INDEX: dict[str, list[tuple[int, str, str]]] = {}
for (_stmt, _item), _tags in TAG_PRIORITY.items():
    for _rank, _tag in enumerate(_tags):
        GLOBAL_CONCEPT_INDEX.setdefault(_tag, []).append((_rank, _stmt, _item))
for _entries in GLOBAL_CONCEPT_INDEX.values():
    _entries.sort(key=lambda entry: (entry[0], STATEMENT_ORDER[entry[1]]))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _today_utc() -> datetime:
    return datetime.now(timezone.utc)


def _iso_now() -> str:
    return _today_utc().strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _as_date(value) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        if value != value:  # NaN
            return None
    except Exception:
        pass
    text = str(value)[:10]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _safe_filing_attr(filing, *names):
    """Read the first present filing attribute without letting a property raise.

    edgartools 6.6 FilingHomepage.period_of_report does ``_, _, period =
    self.get_filing_dates()``; old filings whose cover page lacks
    ``formGrouping`` make get_filing_dates() return None and the property raises
    TypeError. Callers must fall back to report_date/period_end_date.
    """
    for name in names:
        try:
            value = getattr(filing, name)
        except Exception:
            continue
        if callable(value):
            try:
                value = value()
            except Exception:
                continue
        if value is not None and str(value).strip() != "":
            return value
    return None


def _filing_period_end_date(filing) -> date | None:
    """Safe period-of-report date: period_of_report → report_date → period_end_date."""
    return _as_date(_safe_filing_attr(
        filing, "period_of_report", "report_date", "period_end_date", "period_end"
    ))


def _filing_filed_date(filing) -> date | None:
    return _as_date(_safe_filing_attr(filing, "filing_date", "filed_date"))


def _normalize_taxonomy(value: str | None) -> str:
    key = (value or "").strip().lower()
    if key in ("us-gaap", "ifrs-full", "dei"):
        return key
    if key == "ifrs":                 # taxonomy เก่าก่อน ifrs-full
        return "ifrs-full"
    return "custom"


def _num(value) -> float | None:
    try:
        if value is None or value != value:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


CAPITAL_MODEL_OVERRIDES = {
    "ARCC": "bank",       # BDC / specialty finance model
    "MAIN": "bank",       # BDC / specialty finance model
    "OBDC": "bank",       # BDC / specialty finance model
    "ASML": "asset_heavy",  # capital-intensive equipment manufacturing
    "AVGO": "asset_light",  # fabless semiconductor
    "GFS": "asset_heavy",   # foundry
    "JPM": "bank",
    "MUFG": "bank",
    "NOK": "asset_heavy",   # network equipment manufacturing
    "NVDA": "asset_light",  # fabless semiconductor
    "PFE": "asset_light",   # pharmaceutical
    "TSM": "asset_heavy",   # foundry
}


def _sic_to_capital_model(sic: str | None, ticker: str | None = None) -> str:
    if ticker and ticker.upper() in CAPITAL_MODEL_OVERRIDES:
        return CAPITAL_MODEL_OVERRIDES[ticker.upper()]
    if is_bdc_company(ticker=ticker, sic_code=sic):
        return "bank"
    try:
        code = int(str(sic).strip())
    except (TypeError, ValueError):
        return "unclassified"
    if code in {6199, 6726}:
        return "bank"
    if 4900 <= code <= 4999 or 4911 <= code <= 4941:
        return "utility"
    if 6020 <= code <= 6036:
        return "bank"
    if 6311 <= code <= 6411:
        return "insurance"
    if code == 6798:
        return "reit"
    # Manufacturing / semiconductor / machinery are capital intensive.
    if 3500 <= code <= 3699 or 3711 <= code <= 3799:
        return "asset_heavy"
    return "asset_light"


def _fiscal_year_end(edgar_company) -> str | None:
    try:
        raw = str(edgar_company.fiscal_year_end or "").strip()
        if len(raw) == 4 and raw.isdigit():
            month, day = int(raw[:2]), int(raw[2:])
            if 1 <= month <= 12 and 1 <= day <= 31:
                return f"{month:02d}-{day:02d}"
    except Exception:
        pass
    return None


def _security_type(edgar_company) -> str:
    try:
        if getattr(edgar_company, "is_foreign", False):
            return "ADR"
    except Exception:
        pass
    return "US"


def _company_form_types(edgar_company) -> set[str]:
    """Return SEC submission form history (e.g. {'20-F','6-K',...})."""
    raw = None
    forms_attr = getattr(edgar_company, "forms", None)
    if forms_attr:
        raw = forms_attr
    if raw is None:
        for attr in ("_get_form_types", "get_form_types"):
            method = getattr(edgar_company, attr, None)
            if callable(method):
                try:
                    raw = method()
                    _count("edgar")
                    break
                except Exception:
                    raw = None
    if raw is None:
        cik_raw = str(getattr(edgar_company, "cik", "") or "").strip()
        if cik_raw.isdigit() and 1 <= len(cik_raw) <= 10:
            try:
                _count("edgar")
                url = f"https://data.sec.gov/submissions/CIK{cik_raw.zfill(10)}.json"
                response = _with_retry(
                    f"submissions {cik_raw}",
                    lambda: requests.get(
                        url,
                        headers={
                            "User-Agent": resolve_sec_identity(),
                            "Accept-Encoding": "gzip, deflate",
                        },
                        timeout=HTTP_TIMEOUT_SECONDS,
                    ),
                )
                if response is not None and response.status_code == 200:
                    recent = (response.json().get("filings") or {}).get("recent") or {}
                    raw = recent.get("form") or []
            except Exception:
                raw = None
    if isinstance(raw, dict):
        raw = list(raw.keys())
    forms: set[str] = set()
    if raw is not None:
        try:
            for item in raw:
                form = str(item or "").strip().upper()
                if form:
                    forms.add(form)
        except Exception:
            pass
    return forms


def _classify_security_type(
    edgar_company,
    yf_info: dict | None = None,
    forms: set[str] | None = None,
) -> tuple[str, str]:
    """Classify US vs ADR/FPI using SEC form history + yfinance quoteType.

    Routing order:
      1) yfinance quoteType == 'ADR' -> ADR
      2) SEC forms contain 20-F/40-F without 10-K -> ADR
      3) SEC forms contain 10-K -> US (genuine domestic/10-K filer)
      4) legacy edgar is_foreign fallback
    """
    info = yf_info or {}
    quote_type = str(info.get("quoteType") or "").strip().upper()
    if quote_type == "ADR":
        return "ADR", "yf_quote_type"
    form_set = forms if forms is not None else _company_form_types(edgar_company)
    bases = {form.split("/")[0] for form in form_set}
    has_20f = bool(bases & {"20-F", "40-F"})
    has_10k = "10-K" in bases
    if has_20f and not has_10k:
        return "ADR", "sec_submissions_20f"
    if has_10k:
        return "US", "sec_submissions_10k"
    legacy = _security_type(edgar_company)
    return legacy, ("edgar_is_foreign" if legacy == "ADR" else "default_us")


def _ordinary_share_candidates_from_raw_facts(
    raw_facts: Sequence[RawFact],
) -> list[tuple[int, float]]:
    """Return latest-period ordinary-share count candidates for ratio inference.

    Multiple share measures may exist in a 20-F/40-F (cover-page shares,
    weighted-average basic/diluted). Each is a legitimate candidate; the
    caller chooses the one that best fits a generic integer ADR ratio.
    """
    priorities = {
        "ordinary_shares_number": 0,
        "shares_outstanding": 1,
        "shares_diluted_wa": 2,
        "shares_basic_wa": 3,
    }
    candidates: list[tuple[int, date, float]] = []
    for fact in raw_facts or ():
        item = str(getattr(fact, "line_item", "") or "")
        if item not in priorities:
            continue
        form = str(getattr(fact, "form_type", "") or "").upper().split("/")[0]
        if form not in ("20-F", "40-F"):
            continue
        value = getattr(fact, "value", None)
        end = _as_date(getattr(fact, "period_end_date", None))
        if value is None or end is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if numeric <= 0:
            continue
        # Ignore per-share-derivative rows accidentally mapped as shares.
        if (
            item in ("ordinary_shares_number", "shares_outstanding")
            and getattr(fact, "period_start_date", None) is not None
        ):
            continue
        candidates.append((priorities[item], end, numeric))
    if not candidates:
        return []
    latest_end = max(item[1] for item in candidates)
    same_period = [item for item in candidates if item[1] == latest_end]
    same_period.sort(key=lambda item: item[0])
    seen: set[float] = set()
    out: list[tuple[int, float]] = []
    for priority, _end, numeric in same_period:
        if numeric in seen:
            continue
        seen.add(numeric)
        out.append((priority, float(numeric)))
    return out


def _ordinary_shares_from_raw_facts(raw_facts: Sequence[RawFact]) -> float | None:
    """Extract latest ordinary-share count from 20-F/40-F XBRL facts."""
    candidates = _ordinary_share_candidates_from_raw_facts(raw_facts)
    return candidates[0][1] if candidates else None


def round_adr_ratio(raw_ratio: float | None) -> float | None:
    """Round ordinary-shares-per-ADS ratio using a generic proximity rule.

    - ±5% around inverse ratio 0.5 (2 ADS = 1 ordinary) -> 0.5
    - ±5% around any positive integer N >= 1 -> N
    - otherwise None (caller falls back to 1.0 assumed_1_1)
    """
    try:
        value = float(raw_ratio) if raw_ratio is not None else None
    except (TypeError, ValueError):
        return None
    if value is None or not math.isfinite(value) or value <= 0:
        return None
    if abs(value - 0.5) / 0.5 <= ADR_RATIO_TOLERANCE:
        return 0.5
    nearest_int = int(math.floor(value + 0.5))
    if nearest_int >= 1 and abs(value - nearest_int) / nearest_int <= ADR_RATIO_TOLERANCE:
        return float(nearest_int)
    return None


def infer_adr_ratio_from_fundamentals(
    raw_facts: Sequence[RawFact],
    yf_info: dict | None = None,
) -> tuple[float | None, str | None]:
    """Infer ADR ratio from ordinary shares vs Yahoo ADS shares.

    Uses Market Cap / ADR Price when available (implied ADS count aligned to
    quoted price), otherwise Yahoo sharesOutstanding. Multiple ordinary-share
    measures (cover-page / weighted-average) are candidates; the closest
    fit to a generic integer ratio within ±5% wins; outside tolerance returns
    (None, None) so caller retains the assumed_1_1 fallback.
    """
    info = yf_info or {}
    candidates = _ordinary_share_candidates_from_raw_facts(raw_facts)
    if not candidates:
        return None, None
    ads_shares = None
    source = None
    market_cap = _num(info.get("marketCap"))
    price = _num(info.get("currentPrice") or info.get("regularMarketPrice"))
    if market_cap and price and market_cap > 0 and price > 0:
        ads_shares = market_cap / price
        source = "inferred_market_cap_price"
    if not ads_shares or ads_shares <= 0:
        ads_shares = _num(info.get("sharesOutstanding"))
        source = "inferred_yahoo_shares"
    if not ads_shares or ads_shares <= 0:
        return None, None
    best: tuple[tuple[float, int], float] | None = None
    for priority, ordinary in candidates:
        if ordinary <= 0:
            continue
        raw_ratio = ordinary / ads_shares
        ratio = round_adr_ratio(raw_ratio)
        if ratio is None:
            continue
        deviation = abs(raw_ratio - ratio) / ratio
        key = (deviation, priority)
        if best is None or key < best[0]:
            best = (key, ratio)
    if best is None:
        return None, None
    return best[1], source


# ---------------------------------------------------------------------------
# EDGAR extraction
# ---------------------------------------------------------------------------


def _fact_attr(fact, key: str, default=None):
    if isinstance(fact, dict):
        return fact.get(key, default)
    return getattr(fact, key, default)


def _filing_metadata_from_facts(
    facts,
    form_type: str | None,
    period_end: date | None,
) -> tuple[int | None, int | None, str | None]:
    """Derive (duration_days, fiscal_year, fiscal_period) from parsed facts."""
    candidates: list[tuple[object, int, str | None, int | None, str | None]] = []
    for fact in facts or []:
        raw_end = _fact_attr(fact, "period_end_date")
        if isinstance(raw_end, datetime):
            end_date = raw_end.date()
        elif isinstance(raw_end, date):
            end_date = raw_end
        elif isinstance(raw_end, str):
            try:
                end_date = date.fromisoformat(raw_end[:10])
            except ValueError:
                continue
        else:
            continue
        raw_start = _fact_attr(fact, "period_start_date")
        if isinstance(raw_start, datetime):
            start_date = raw_start.date()
        elif isinstance(raw_start, date):
            start_date = raw_start
        elif isinstance(raw_start, str):
            try:
                start_date = date.fromisoformat(raw_start[:10])
            except ValueError:
                start_date = None
        else:
            start_date = None
        duration = _fact_attr(fact, "duration_days")
        try:
            duration = int(duration) if duration is not None else None
        except (TypeError, ValueError):
            duration = None
        if duration is None and start_date is not None:
            duration = (end_date - start_date).days + 1
        if duration is None:
            continue
        period_type = _fact_attr(fact, "period_type")
        if period_type is None:
            if 70 <= duration <= 110:
                period_type = "Q"
            elif 150 <= duration <= 220:
                period_type = "H"
            elif 240 <= duration <= 300:
                period_type = "9M"
            elif 330 <= duration <= 400:
                period_type = "Y"
        fy = _fact_attr(fact, "fiscal_year")
        try:
            fy = int(fy) if fy is not None else None
        except (TypeError, ValueError):
            fy = None
        fp = _fact_attr(fact, "fiscal_period")
        fp = str(fp) if isinstance(fp, str) and fp.strip() else None
        candidates.append((fact, duration, period_type, fy, fp))

    if not candidates:
        return None, None, None

    matched = [
        item for item in candidates
        if period_end is not None and _fact_attr(item[0], "period_end_date") == period_end
    ] or candidates

    base_form = str(form_type or "").upper().split("/")[0]
    is_annual = base_form in ("10-K", "20-F", "40-F")
    if is_annual:
        annual = [c for c in matched if c[2] == "Y" or c[1] >= 300] or matched
        chosen = max(annual, key=lambda c: c[1])
    else:
        quarters = [c for c in matched if c[2] == "Q"] or matched
        chosen = min(quarters, key=lambda c: c[1])
    _, duration, _ptype, fiscal_year, fiscal_period = chosen
    return duration, fiscal_year, fiscal_period


def validate_filing_period_end(
    period_end,
    filed_date,
    facts=None,
    grace_days: int = FILING_PERIOD_GRACE_DAYS,
) -> tuple[date | None, str | None]:
    """Correct misparsed/future filing period-end from actual fact periods.

    A filing period end later than ``filed_date + grace_days`` is impossible.
    Prefer the latest actual fact period at/before the grace boundary; fall
    back to the filing date when the filing is non-financial (e.g. 6-K notice).
    """
    raw_end = _as_date(period_end)
    filed = _as_date(filed_date)
    limit = filed + timedelta(days=grace_days) if filed is not None else None
    invalid = (
        raw_end is None
        or (limit is not None and raw_end > limit)
    )
    if not invalid:
        return raw_end, None
    candidates: list[date] = []
    for fact in facts or []:
        end = _as_date(_fact_attr(fact, "period_end_date"))
        if end is None:
            continue
        if limit is None or end <= limit:
            candidates.append(end)
    if candidates:
        return max(candidates), "PERIOD_END_CORRECTED_FROM_FACTS"
    if filed is not None:
        return filed, "PERIOD_END_CORRECTED_FROM_FILED_DATE"
    return raw_end, None


def _apply_filing_metadata(ff: "_FilingFacts") -> None:
    corrected_period, correction_flag = validate_filing_period_end(
        ff.period_end, ff.filed_date, ff.raw_facts
    )
    if correction_flag:
        ff.period_end = corrected_period
        ff.flags = tuple(dict.fromkeys((*ff.flags, correction_flag)))
    if (ff.duration_days is not None and ff.fiscal_year is not None
            and ff.fiscal_period is not None):
        return
    duration, fiscal_year, fiscal_period = _filing_metadata_from_facts(
        ff.raw_facts, ff.form_type, ff.period_end
    )
    if ff.duration_days is None and duration is not None:
        ff.duration_days = duration
    if ff.fiscal_year is None and fiscal_year is not None:
        ff.fiscal_year = fiscal_year
    if ff.fiscal_period is None and fiscal_period is not None:
        ff.fiscal_period = fiscal_period


@dataclass
class _FilingFacts:
    filing: object
    accession: str
    form_type: str
    filed_date: date | None
    period_end: date | None
    raw_facts: list[RawFact]
    status: str
    error: str | None = None
    flags: tuple[str, ...] = ()
    segment_rows: list[dict] = field(default_factory=list)
    duration_days: int | None = None
    fiscal_year: int | None = None
    fiscal_period: str | None = None
    detected_currency: str | None = None
    debt_scan: dict | None = None  # R5.4 explicit-zero: summary ของ BS debt concepts


def _recent_filings(edgar_company, form: str, limit: int) -> list:
    try:
        filings = _with_retry(f"get_filings {form}", edgar_company.get_filings, form=form)
        _count("edgar")
    except Exception:
        return []
    items = []
    for index, filing in enumerate(filings):
        if index >= limit:
            break
        items.append(filing)
    return items


SEGMENT_REVENUE_TAGS = {
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "Revenues", "SalesRevenueNet", "OperatingLeaseLeaseIncome",
    "RevenueFromContractsWithCustomers", "Revenue", "RevenueFromSaleOfGoods",
}
SEGMENT_COST_TAGS = {"CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfSales"}
SEGMENT_OPERATING_INCOME_TAGS = {"OperatingIncomeLoss", "ProfitLossFromOperatingActivities"}
SEGMENT_DA_TAGS = {
    "DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
    "DepreciationAmortizationAndAccretionNet", "DepreciationExpense",
    "DepreciationAndAmortisationExpense",
}
SEGMENT_AXIS_COLUMNS = (
    ("dim_srt_ProductOrServiceAxis", "PRODUCT_SERVICE"),
    ("dim_ifrs-full_ProductsAndServicesAxis", "PRODUCT_SERVICE"),
    ("dim_us-gaap_StatementBusinessSegmentsAxis", "SEGMENT"),
    ("dim_ifrs-full_SegmentsAxis", "SEGMENT"),
    ("dim_srt_StatementGeographicalAxis", "GEOGRAPHY"),
    ("dim_us-gaap_GeographicalAxis", "GEOGRAPHY"),
    ("dim_ifrs-full_GeographicalAreasAxis", "GEOGRAPHY"),
    ("dim_srt_TimingOfTransferOfGoodOrServiceAxis", "TIMING"),
    ("dim_us-gaap_TimingOfTransferOfGoodOrServiceAxis", "TIMING"),
)


def _clean_segment_name(member) -> str:
    text = str(member or "").strip()
    text = text.split(":")[-1].replace("Member", "")
    text = text.replace("_", " ")
    text = re.sub(r"[\x00-\x1f]", "", text)
    text = re.sub(r"(?<=[a-z])and(?=[A-Z])", " and ", text)
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = re.sub(r"\s+", " ", text).strip()
    cleaned = text.title().replace(" And ", " and ")
    acronyms = {"Emea": "EMEA", "Apac": "APAC", "Us": "US", "Cn": "CN",
                "Uk": "UK", "Jp": "JP", "Row": "ROW"}
    return acronyms.get(cleaned, cleaned)


def _segment_rows_from_dataframe(df, ticker: str, form_type: str,
                                period_end: date | None,
                                filed_date: date | None) -> list[dict]:
    """Extract dimensioned SEC XBRL facts without inventing missing values."""
    if df is None or len(df) == 0 or not ticker:
        return []
    rows: dict[tuple, dict] = {}
    geography_levels: dict[tuple, str] = {}
    country_geography_periods: set[tuple[str, str]] = set()
    base_form = str(form_type or "").upper().split("/")[0]
    for raw in df.to_dict("records"):
        if not bool(raw.get("is_dimensioned")):
            continue
        concept = str(raw.get("concept") or "")
        local = concept.split(":")[-1]
        metric = None
        if local in SEGMENT_REVENUE_TAGS:
            metric = "revenue"
        elif local in SEGMENT_COST_TAGS:
            metric = "cost_of_revenue"
        elif local in SEGMENT_OPERATING_INCOME_TAGS:
            metric = "operating_income"
        elif local in SEGMENT_DA_TAGS:
            metric = "segment_da"
        if metric is None:
            continue
        value = _num(raw.get("numeric_value"))
        if value is None:
            continue
        end = _as_date(raw.get("period_end")) or _as_date(raw.get("period_instant")) or period_end
        if end is None:
            continue
        fiscal_period = str(raw.get("fiscal_period") or "").strip().upper()
        if fiscal_period not in ("FY", "Q1", "Q2", "Q3", "Q4"):
            fiscal_period = "FY" if base_form in ("10-K", "20-F", "40-F") else ""
        if not fiscal_period:
            continue
        fiscal_year = raw.get("fiscal_year")
        try:
            fiscal_year = int(fiscal_year) if fiscal_year is not None else end.year
        except (TypeError, ValueError):
            fiscal_year = end.year
        for axis, dimension_type in SEGMENT_AXIS_COLUMNS:
            member = raw.get(axis)
            if member is None or (isinstance(member, float) and math.isnan(member)):
                continue
            if dimension_type == "GEOGRAPHY":
                name = normalize_geography_member(member)
                level = geography_member_level(member)
            else:
                name = _clean_segment_name(member)
                level = None
            lowered = name.lower()
            if not name or any(token in lowered for token in
                               ("total", "consolidat", "eliminat")):
                continue
            key = (end, fiscal_period, dimension_type, name)
            item = rows.setdefault(key, {
                "ticker": ticker.upper(),
                "fiscal_year": fiscal_year,
                "period_end": end.isoformat(),
                "period_type": fiscal_period,
                "dimension_type": dimension_type,
                "segment_name": name,
                "revenue": None,
                "cost_of_revenue": None,
                "operating_income": None,
                "segment_da": None,
                "source_tag": local,
                "_source_rank": -1,
            })
            item[metric] = value
            # Revenue provenance must never be overwritten by cost-of-sales or
            # D&A/operating-income facts merged onto the same dimensional row.
            metric_rank = {
                "revenue": 4, "operating_income": 3,
                "cost_of_revenue": 2, "segment_da": 1,
            }.get(metric, 0)
            if metric_rank >= int(item.get("_source_rank", -1)):
                item["source_tag"] = local
                item["_source_rank"] = metric_rank
            if dimension_type == "GEOGRAPHY":
                geography_levels[key] = level or "country"
                if metric == "revenue" and level == "country":
                    country_geography_periods.add((end.isoformat(), fiscal_period))
    # If a period discloses both a country-level breakdown and broad
    # continental aggregates, keep the country-level breakdown only to avoid
    # double counting the same revenue in charts/mix tables.
    result = []
    for key, row in rows.items():
        if (row.get("dimension_type") == "GEOGRAPHY"
                and geography_levels.get(key) == "region"
                and (row.get("period_end"), row.get("period_type"))
                in country_geography_periods):
            continue
        row.pop("_source_rank", None)
        result.append(row)
    kept, _suppressed = filter_segment_aggregate_rows(result)
    return kept


AUTO_PRODUCT_LIMIT = 20
AUTO_KPI_LIMIT = 60
AUTO_SEC = "AUTO_SEC"
MANUAL = "MANUAL"


def _plain_sec_text(text: str) -> str:
    if not text:
        return ""
    if "<" in text and ">" in text:
        text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _business_section(text: str) -> str:
    """Pick Item 1 (10-K) or Item 4 (20-F), ignoring TOC matches."""
    patterns = (
        r"(?is)item\s+1[\s\.:]*business\b(.*?)(?=item\s+1a[\s\.:]*risk\s+factors|item\s+1b[\s\.:]*|item\s+2[\s\.:]*properties|$)",
        r"(?is)item\s+4[\s\.:]*information\s+on\s+the\s+company\b(.*?)(?=item\s+4a[\s\.:]*|item\s+5[\s\.:]*|$)",
    )
    candidates = []
    for pattern in patterns:
        candidates.extend(re.findall(pattern, text))
    if candidates:
        return max(candidates, key=len)
    return text


def _sentences(text: str) -> list[str]:
    text = _plain_sec_text(text)
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for part in parts:
        sentence = re.sub(r"\s+", " ", part).strip()
        if 40 <= len(sentence) <= 700 and not re.search(r"\.{5,}", sentence):
            out.append(sentence)
    return out


def _describe_segment(name: str, section: str) -> str | None:
    target = re.sub(r"\s+", " ", name).strip().lower()
    if not target:
        return None
    sentences = _sentences(section)
    matches = [s for s in sentences if target in s.lower()]
    if not matches:
        tokens = [token for token in re.split(r"[^a-z0-9]+", target) if len(token) >= 5]
        matches = [s for s in sentences
                   if any(token in s.lower() for token in tokens[:2])]
    if not matches:
        return None
    text = matches[0]
    if len(matches) > 1 and len(text) < 360:
        text = f"{text} {matches[1]}"
    return text[:600].strip()


def _infer_revenue_model(text: str) -> str:
    lowered = (text or "").lower()
    if any(token in lowered for token in ("subscription", "saas", "recurring", "renewal")):
        return "Subscription / SaaS"
    if any(token in lowered for token in ("cloud", "hosting", "data center", "as-a-service")):
        return "บริการ / Cloud"
    if any(token in lowered for token in ("license", "royalty", "intellectual property")):
        return "License / Royalty"
    if any(token in lowered for token in ("lease", "rental", "rent")):
        return "ค่าเช่า (Lease)"
    if any(token in lowered for token in ("interest income", "interest and", "fee income", "fees")):
        return "ดอกเบี้ยและค่าธรรมเนียม"
    return "ขายสินค้า (Product)"


def _latest_segment_products(conn: sqlite3.Connection, ticker: str) -> list[dict]:
    rows = [dict(row) for row in conn.execute(
        "SELECT period_end, period_type, dimension_type, segment_name, revenue"
        " FROM revenue_segments WHERE ticker=? ORDER BY period_end DESC",
        (ticker.upper(),),
    ).fetchall()]
    if not rows:
        return []
    for dimension in ("PRODUCT_SERVICE", "SEGMENT"):
        candidates = [row for row in rows if row["dimension_type"] == dimension]
        if candidates:
            latest = max(row["period_end"] for row in candidates)
            selected = [row for row in candidates if row["period_end"] == latest]
            if selected:
                return selected
    return []


def _fetch_business_text(ticker: str) -> str:
    _ensure_identity()
    company = EdgarCompany(ticker)
    filings = []
    for form in ("10-K", "20-F", "40-F"):
        filings.extend(list(company.get_filings(form=form)[:1]))
    if not filings:
        return ""
    filing = max(filings, key=lambda item: str(getattr(item, "filing_date", "")))
    try:
        return _plain_sec_text(filing.text())
    except Exception:
        return ""


def auto_populate_product_showcase(
    ticker: str,
    conn: sqlite3.Connection | None = None,
    filing_text: str | None = None,
    segment_rows: list[dict] | None = None,
) -> dict:
    """Create AUTO_SEC product cards from the latest SEC segment disclosure."""
    ticker = ticker.strip().upper()
    owns_connection = conn is None
    conn = conn or get_connection()
    stats = {"ticker": ticker, "created": 0, "updated": 0,
             "skipped_manual": 0, "products": 0}
    try:
        products = segment_rows or _latest_segment_products(conn, ticker)
        if not products:
            return stats
        # Deduplicate by segment name and keep the largest revenue first.
        by_name: dict[str, dict] = {}
        for row in sorted(products, key=lambda item: item.get("revenue") or 0, reverse=True):
            by_name.setdefault(row["segment_name"], row)
        names = list(by_name)[:AUTO_PRODUCT_LIMIT]
        stats["products"] = len(names)
        # v0.28.2: do not copy Item 1/4 boilerplate into descriptions.
        # Filing text may still inform revenue_model, but description stays empty.
        if filing_text is None:
            try:
                filing_text = _fetch_business_text(ticker)
            except Exception:
                filing_text = ""
        section = _business_section(_plain_sec_text(filing_text or ""))
        conn.execute(
            "UPDATE product_showcase SET description=NULL"
            " WHERE ticker=? AND source='AUTO_SEC'", (ticker,)
        )
        existing = list_product_showcase(conn, ticker)
        for name in names:
            matching = next(
                (card for card in existing
                 if (card.get("linked_segment_name") or "").lower() == name.lower()
                 or (card.get("product_name") or "").lower() == name.lower()),
                None,
            )
            if matching and (matching.get("source") or MANUAL) != AUTO_SEC:
                stats["skipped_manual"] += 1
                continue
            classification_text = _describe_segment(name, section) if section else ""
            model = _infer_revenue_model(f"{name} {classification_text}")
            payload = {
                "ticker": ticker,
                "product_name": name,
                "revenue_model": model,
                "linked_segment_name": name,
                "manual_share_pct": None,
                "image_path": matching.get("image_path") if matching else None,
                "description": None,
                "source": AUTO_SEC,
            }
            if matching:
                payload["id"] = matching["id"]
                upsert_product_showcase(conn, payload)
                stats["updated"] += 1
            else:
                upsert_product_showcase(conn, payload)
                stats["created"] += 1
        if owns_connection:
            conn.commit()
        return stats
    finally:
        if owns_connection:
            conn.close()


def _humanize_concept(concept: str) -> str:
    local = concept.split(":")[-1]
    local = re.sub(r"([a-z])([A-Z])", r"\1 \2", local)
    local = re.sub(r"[_\s]+", " ", local).strip()
    return local[:120]


def _kpi_period(row: dict) -> str:
    period = str(row.get("fiscal_period") or "").strip().upper()
    year = row.get("fiscal_year")
    try:
        year = int(year) if year is not None else None
    except (TypeError, ValueError):
        year = None
    if period in ("Q1", "Q2", "Q3", "Q4") and year:
        return f"{period} {year}"
    if period == "FY" and year:
        return f"FY{year}"
    end = row.get("period_end")
    return str(end)[:10] if end is not None else "N/A"


def auto_populate_segment_kpis(
    ticker: str,
    conn: sqlite3.Connection | None = None,
    facts_df=None,
) -> dict:
    """Populate RPO/backlog and non-financial operational KPIs from SEC facts."""
    ticker = ticker.strip().upper()
    owns_connection = conn is None
    conn = conn or get_connection()
    stats = {"ticker": ticker, "created": 0, "updated": 0,
             "skipped_manual": 0, "kpis": 0}
    try:
        if facts_df is None:
            _ensure_identity()
            facts_df = EdgarCompany(ticker).get_facts().to_dataframe()
        if facts_df is None or len(facts_df) == 0:
            return stats
        # AUTO_SEC rows are regenerated; MANUAL supplemental rows are preserved.
        conn.execute(
            "DELETE FROM segment_kpis WHERE ticker=? AND source='AUTO_SEC'", (ticker,)
        )
        cur = conn.execute(
            "SELECT * FROM segment_kpis WHERE ticker=?", (ticker,)
        ).fetchall()
        existing = [dict(row) for row in cur]
        currency_units = {"USD", "EUR", "TWD", "NOK", "GBP", "JPY", "CAD", "AUD",
                          "CHF", "CNY", "HKD", "SGD", "KRW", "INR", "BRL", "MXN"}
        excluded_units = {"SHARES", "SHARE", "PURE", "%", "PERCENT", "NUMBER",
                          "USD/SHARES", "USD/SHARE", "USD/PURE"}
        count_tokens = ("number", "count", "customer", "member", "subscriber",
                        "user", "capacity", "deliver", "backlog", "contract",
                        "unit", "store", "employee", "device", "vehicle",
                        "shipment")
        candidates: dict[tuple, dict] = {}
        for raw in facts_df.to_dict("records"):
            concept = str(raw.get("concept") or "")
            local = concept.split(":")[-1]
            lower = local.lower()
            compact_lower = re.sub(r"[^a-z0-9]", "", lower)
            # Restructuring/headcount position counts and employee counts are
            # not order/RPO metrics; never ingest them into operational KPIs.
            if any(token in compact_lower for token in
                   ("restructuring", "positionseliminated", "headcount",
                    "numberofemployees", "numberofemployee", "employeecount")):
                continue
            is_percentage = "percentage" in lower or "percent" in lower
            is_rpo = (not is_percentage and (
                local in RPO_CONCEPT_TAGS
                or "RevenueRemainingPerformanceObligation" in local
                or "RemainingPerformanceObligation" in local
                or "TransactionPriceAllocatedToRemainingPerformanceObligations" in local
            ))
            is_backlog = (not is_percentage and (
                local in BACKLOG_CONCEPT_TAGS
                or "backlog" in lower
                or "unfilledorders" in lower
            ))
            word_source = re.sub(r"([a-z])([A-Z])", r"\1 \2", local)
            words = {word.rstrip("s") for word in re.findall(r"[a-z]+", word_source.lower())}
            is_count = any(token in words for token in count_tokens)
            unit = str(raw.get("unit") or "").strip()
            unit_upper = unit.upper()
            if is_backlog:
                # Order Backlog is a distinct monetary KPI; never merge with RPO.
                if unit_upper not in currency_units:
                    continue
            elif is_rpo:
                if unit_upper not in currency_units:
                    continue
            else:
                if not is_count:
                    continue
                if unit_upper in excluded_units or unit_upper in currency_units:
                    continue
                if unit_upper in {"PERSON", "PERSONS", "EMPLOYEE", "EMPLOYEES",
                                  "PEOPLE", "HEADCOUNT", "EMPLOYEE COUNT"}:
                    continue
            value = _num(raw.get("numeric_value"))
            if value is None:
                continue
            period_label = _kpi_period(raw)
            if not period_label or period_label == "N/A":
                continue
            name = _humanize_concept(concept)
            key = (name, period_label)
            end = _as_date(raw.get("period_end"))
            candidate = {
                "ticker": ticker,
                "segment_name": "Company-wide",
                "kpi_name": name,
                "unit": unit or None,
                "period_label": period_label,
                "kpi_value": value,
                "source_note": f"{AUTO_SEC}:{concept} | unit={unit or 'N/A'} | period_end={end or 'N/A'}",
                "source": AUTO_SEC,
                "_end": end,
            }
            old = candidates.get(key)
            if old is None or (candidate["_end"] or date.min) > (old["_end"] or date.min):
                candidates[key] = candidate
        for candidate in sorted(candidates.values(),
                                key=lambda item: (str(item["_end"] or ""), item["kpi_name"]),
                                reverse=True)[:AUTO_KPI_LIMIT]:
            matching = next(
                (row for row in existing
                 if row["kpi_name"] == candidate["kpi_name"]
                 and row["period_label"] == candidate["period_label"]
                 and row["segment_name"] == candidate["segment_name"]),
                None,
            )
            if matching and (matching.get("source") or MANUAL) != AUTO_SEC:
                stats["skipped_manual"] += 1
                continue
            payload = {k: v for k, v in candidate.items() if k != "_end"}
            if matching:
                payload["id"] = matching["id"]
                upsert_segment_kpi(conn, payload)
                stats["updated"] += 1
            else:
                upsert_segment_kpi(conn, payload)
                stats["created"] += 1
            stats["kpis"] += 1
        if owns_connection:
            conn.commit()
        return stats
    finally:
        if owns_connection:
            conn.close()


def _detect_reporting_currency_from_df(df, default_currency: str) -> str:
    """Detect the filing's actual XBRL currency vs yfinance metadata.

    Some ADRs have a wrong yfinance financialCurrency (e.g. a BRL label while
    the 20-F XBRL facts are all USD). If the declared currency is effectively
    absent from non-dimensional numeric facts while one other currency is
    overwhelmingly dominant, use the XBRL currency so SEC facts are not lost
    and the TTM-to-FY gate has a real FY baseline.
    """
    default = str(default_currency or "USD").strip().upper() or "USD"
    try:
        records = df.to_dict("records") if hasattr(df, "to_dict") else list(df or ())
    except Exception:
        return default
    counts: dict[str, int] = {}
    total = 0
    for row in records:
        if bool(row.get("is_dimensioned")):
            continue
        if _num(row.get("numeric_value")) is None:
            continue
        currency = str(row.get("currency") or "").strip().upper()
        if len(currency) != 3 or not currency.isalpha():
            continue
        counts[currency] = counts.get(currency, 0) + 1
        total += 1
    if total < 20:
        return default
    default_count = counts.get(default, 0)
    if default_count > 5 and default_count / total >= 0.02:
        return default
    dominant = ""
    dominant_count = 0
    for currency, count in counts.items():
        if count > dominant_count:
            dominant = currency
            dominant_count = count
    if dominant != default and dominant_count / total >= 0.80 and default_count <= 5:
        return dominant
    return default


# ---------------------------------------------------------------------------
# R5.4 — Explicit Zero: เขียน short/long = 0 เมื่อ BS ไม่มี concept หนี้เลย
# ---------------------------------------------------------------------------

_DEBT_CONCEPT_RE = re.compile(
    r"debt|borrow|loan|convertible|commercialpaper|creditfacilit|lineofcredit|"
    r"debenture|bond|repurchase|repo|promissory|mortgage",
    re.IGNORECASE,
)
# 'note' เดี่ยวถูกตัดออก — ใช้แบบระบุฝั่งหนี้สินเท่านั้น
_NOTE_DEBT_RE = re.compile(r"notes?payable|promissory", re.IGNORECASE)
# Lease (finance/capital) — เก็บแยกใน canonical (finance_lease_liability)
# จึงไม่บล็อกการเขียน borrowings = 0 — แต่เฉพาะ tag ที่เป็น lease ล้วน
# (compound เช่น LongTermDebtAndCapitalLeaseObligations มี 'debt' → เป็นหนี้)
_LEASE_DEBT_RE = re.compile(r"financelease|capitallease|leaseobligation|leaseliabilit", re.IGNORECASE)
# ฝั่งสินทรัพย์/contra-asset/รายการไม่ใช่หนี้ ที่คำเหล่านี้ปนอยู่ — ห้ามนับเป็นหนี้
_DEBT_SAFE_RE = re.compile(
    r"receivable|allowance|heldforsale|servicing|reverse|deferredtax|"
    r"taxcredit|creditloss|collateral|letterofcredit|debtsecurit|"
    r"heldtomaturit|stockrepurchase|debtandequit|purchaseagreement",
    re.IGNORECASE,
)
# note/attribute ของตราสารหนี้ (ไม่ใช่บรรทัดหนี้ในงบดุล) — ไม่บล็อก borrowings zeros
_DEBT_ATTRIBUTE_RE = re.compile(
    r"faceamount|fairvalue|interestrate|conversionprice|conversionratio|numberofshares|"
    r"repurchasepercent|unamortized|discountpremium|weightedaverage|"
    r"maturitiesrepayment|maturitydate|maturityyear|"
    r"maximum|capacity|carryingamount|authorized",
    re.IGNORECASE,
)


def _classify_debt_hits(facts_df, apply_attr_filter: bool = True) -> dict:
    """จัดหมวด debt concepts จาก facts ชุดหนึ่ง (BS หรือ non-BS)

    Attribute/note concepts ถูกกรองออกจากทุกหมวด (ไม่ใช่บรรทัดหนี้ในงบดุล).
    R5.4-fix: attribute filter ใช้กับ non-BS (note/Disclosures) เท่านั้น —
    แถวหนี้บน BalanceSheet ต้อง BLOCKS เสมอ (เช่น DebtInstrumentCarryingAmount,
    CurrentMaturitiesOfLongTermDebt เป็นบรรทัดหนี้จริง ไม่ใช่ note attribute).
    """
    current_hits: list[str] = []
    noncurrent_hits: list[str] = []
    ambiguous_hits: list[str] = []
    dim_hits: list[str] = []
    non_dim_hits: set[str] = set()
    lease_hits: list[str] = []
    for _, row in facts_df.iterrows():
        concept = str(row.get("concept") or "")
        local = concept.partition(":")[2] or concept
        compact = re.sub(r"[^a-z0-9]", "", str(local).lower())
        core_match = bool(_DEBT_CONCEPT_RE.search(compact)
                          or _NOTE_DEBT_RE.search(compact))
        if not core_match and not _LEASE_DEBT_RE.search(compact):
            continue
        if _DEBT_SAFE_RE.search(compact):
            continue
        # lease ล้วน (ไม่มี keyword หนี้หลัก) → ไม่บล็อก borrowings zeros
        if not core_match and _LEASE_DEBT_RE.search(compact):
            lease_hits.append(local)
            continue
        if apply_attr_filter and _DEBT_ATTRIBUTE_RE.search(compact):
            continue  # attribute/note (non-BS เท่านั้น) — ไม่ใช่บรรทัดหนี้
        if bool(row.get("is_dimensioned")):
            dim_hits.append(local)
        else:
            non_dim_hits.add(local)
        # จำแนกฝั่ง Current/Noncurrent จาก suffix/prefix — เช็ก endswith
        # 'noncurrent' ก่อนเสมอ เพราะคำว่า 'noncurrent' ลงท้ายด้วย 'current'
        if compact.endswith("noncurrent"):
            noncurrent_hits.append(local)
        elif compact.endswith("current") or compact.startswith("current"):
            current_hits.append(local)
        elif compact.startswith("noncurrent"):
            noncurrent_hits.append(local)
        elif compact.startswith("longterm"):
            # us-gaap: LongTermDebt / LongTermDebtAndCapitalLeaseObligations =
            # หนี้ noncurrent (ส่วน current ต้อง tag แยก — พิสูจน์ R5.3 pairing)
            noncurrent_hits.append(local)
        else:
            ambiguous_hits.append(local)
    # dimensioned บล็อกเฉพาะ concept ที่ไม่มีแถวไม่-dim เลย (breakdown ใน note
    # ที่มีแถวหลักอยู่แล้ว เช่น CRSP LongTermDebt — ไม่บล็อก)
    blocking_dim = [c for c in dict.fromkeys(dim_hits) if c not in non_dim_hits]
    return {
        "current_hits": list(dict.fromkeys(current_hits)),
        "noncurrent_hits": list(dict.fromkeys(noncurrent_hits)),
        "ambiguous_hits": list(dict.fromkeys(ambiguous_hits)),
        "dimensioned_hits": blocking_dim,
        "lease_hits": list(dict.fromkeys(lease_hits)),
        "debt_hits": list(dict.fromkeys(
            current_hits + noncurrent_hits + ambiguous_hits
            + [c for c in dict.fromkeys(dim_hits)])),
    }


def _debt_concept_scan(df, xbrl, form_type: str, period_end: date | None,
                       filed: date | None, local_index: int) -> dict | None:
    """กวาด debt concepts ของ filing (รวม unmapped/custom/dimensioned)

    เกณฑ์ R5.4:
      - BS-statement concepts = สัญญาณหลัก; หากไม่มี debt บน BS เลย → ใช้
        concepts จาก statement อื่น (BHP 20-F เก็บ borrowings ใต้ Disclosures)
      - note/attribute ของตราสารหนี้ (FaceAmount/FairValue/InterestRate/
        Maturities ฯลฯ) ไม่บล็อก — ไม่ใช่บรรทัดหนี้ในงบดุล
      - lease (finance/capital) → lease_hits (ไม่บล็อก — เก็บแยก canonical)
      - แถวหนี้ใน presentation ที่ไม่มีค่าใน instance → unknown_debt_rows (block)
    Return None เมื่อไม่มีข้อเท็จจริง BS งวดใดเลย (ไม่สามารถเขียน 0 ได้).
    """
    if df is None or len(df) == 0 or "statement_type" not in df.columns:
        return None
    if "period_instant" not in df.columns or "concept" not in df.columns:
        return None
    swept = df[
        df["numeric_value"].notna()
        & df["period_instant"].notna()
        & ~df["concept"].astype(str).str.partition(":")[2].str.lower().str.startswith("entity")
    ]
    if len(swept) == 0:
        return None
    instants = pd.to_datetime(swept["period_instant"], errors="coerce").dropna()
    if instants.empty:
        return None
    latest_instant = instants.max().date()

    is_bs = swept["statement_type"].astype(str) == "BalanceSheet"
    bs_df = swept[is_bs]
    other_df = swept[~is_bs]
    bs_cls = _classify_debt_hits(bs_df, apply_attr_filter=False)
    other_cls = _classify_debt_hits(other_df)
    has_bs_debt = bool(bs_cls["debt_hits"])
    use = bs_cls if has_bs_debt else other_cls
    # lease_hits รวมทั้งสองแหล่ง (แสดงผล/วินิจฉัยเท่านั้น)
    lease_hits = list(dict.fromkeys(bs_cls["lease_hits"] + other_cls["lease_hits"]))

    fiscal_year: int | None = None
    fiscal_period: str | None = None
    if "fiscal_year" in swept.columns:
        fy_series = swept["fiscal_year"].dropna()
        if len(fy_series):
            try:
                fiscal_year = int(fy_series.iloc[0])
            except (TypeError, ValueError):
                fiscal_year = None
    if "fiscal_period" in swept.columns:
        fp_series = swept["fiscal_period"].dropna()
        if len(fp_series):
            fiscal_period = str(fp_series.iloc[0]) or None
    # Presentation guard: แถว debt-keyword ในงบดุลที่ไม่มีค่าใน instance
    # (เช่น MCD 'Short-term borrowings and current maturities' ว่างใน XBRL)
    # → ค่าไม่ทราบ ห้ามเขียน 0
    unknown_debt_rows: list[str] = []
    try:
        if xbrl is not None:
            stmt = xbrl.statements.balance_sheet()
            bs_pres = stmt.to_dataframe()
            label_col = bs_pres.columns[0]
            for _, srow in bs_pres.iterrows():
                label = str(srow[label_col] or "")
                compact_lab = re.sub(r"[^a-z0-9]", "", label.lower())
                if compact_lab.endswith("abstract") or "textblock" in compact_lab:
                    continue  # หัว section / narrative — ไม่ใช่แถวหนี้
                core_lab = bool(_DEBT_CONCEPT_RE.search(compact_lab)
                                or _NOTE_DEBT_RE.search(compact_lab))
                if not core_lab:
                    continue  # lease-only/อื่น ๆ ไม่บล็อก
                if _DEBT_SAFE_RE.search(compact_lab):
                    continue
                # มีค่าจริงใน instance ไหม (ทุก statement_type, รวม dimensioned)
                local_lab = label.partition("_")[2] if "_" in label else label
                has_value = any(
                    (str(c).lower().endswith(local_lab.lower())
                     or str(c).lower() == local_lab.lower())
                    and row_val is not None
                    for c, row_val in zip(df["concept"].astype(str),
                                          df["numeric_value"])
                )
                if not has_value:
                    unknown_debt_rows.append(label)
    except Exception:
        unknown_debt_rows = []
    return {
        "period_end": latest_instant,
        "fiscal_year": fiscal_year,
        "fiscal_period": fiscal_period,
        "filed_date": filed,
        "local_index": local_index,
        "form_type": form_type,
        "bs_fact_count": int(len(swept)),
        "debt_hits": use["debt_hits"],
        "dimensioned_hits": use["dimensioned_hits"],
        "current_hits": use["current_hits"],
        "noncurrent_hits": use["noncurrent_hits"],
        "ambiguous_hits": use["ambiguous_hits"],
        "lease_hits": lease_hits,
        "unknown_debt_rows": list(dict.fromkeys(unknown_debt_rows)),
    }


def _is_bdc_reg(sic_code, sic_description) -> bool:
    """BDC ตาม registry (SIC 6722/6726/6729 หรือคำอธิบาย closed-end/Business Development)."""
    desc = str(sic_description or "").lower()
    code = str(sic_code or "").strip()
    if code in ("6722", "6726", "6729"):
        return True
    return "business development" in desc or "closed-end" in desc


def _explicit_zero_debt_facts(
    capital_model: str, company, raw_facts, canonical_facts, scans,
    sic_code=None, sic_description=None,
) -> list[CanonicalFact]:
    """R5.4 — เขียน short/long = 0 (flag NO_DEBT_CONCEPT_IN_BS) per-component

    Guards: bank/BDC ข้าม; dimensioned/ambiguous debt → ห้ามเขียนทั้งสองฝั่ง;
    ไม่เขียนทับแถวจริงของงวดนั้น; cross-check residual หนี้สิน (>5% และ >$50M)
    → ยังเขียน 0 แต่ติด CROSS_CHECK_WARNING.
    """
    model = str(capital_model or "").strip().lower()
    if model == "bank" or _is_bdc_reg(sic_code, sic_description):
        return []
    scans = [s for s in scans if s]
    if not scans:
        return []
    latest = max(scans, key=lambda s: s["period_end"])
    hits = latest.get("debt_hits") or []
    if (latest.get("dimensioned_hits") or latest.get("ambiguous_hits")
            or latest.get("unknown_debt_rows")):
        # กฎกันพลาด: เจอหนี้ที่ไม่ชัดว่า Current/Noncurrent, เจอในแถว
        # dimensioned, หรือแถวหนี้ใน presentation ที่ไม่มีค่าใน instance
        # → ห้ามเขียน 0 ทั้งสองฝั่ง
        return []
    if not hits:
        sides = ["short_term_debt", "long_term_debt"]
    elif not latest.get("noncurrent_hits"):
        sides = ["long_term_debt"]       # มีแต่ concept หนี้ระยะสั้น
    elif not latest.get("current_hits"):
        sides = ["short_term_debt"]      # มีแต่ concept หนี้ระยะยาว
    else:
        return []
    period = latest["period_end"]
    existing_items = {
        (f.line_item, f.period_end_date)
        for f in canonical_facts
        if f.statement_type == "BS" and f.period_type == "I"
        and f.value_usd is not None
    }
    # Cross-check residual: total_liabilities − Σ mapped liabilities ของงวดนี้
    liab_items = {
        "current_liabilities", "accounts_payable", "deferred_revenue",
        "operating_lease_liability", "operating_lease_liability_current",
        "operating_lease_liability_noncurrent", "finance_lease_liability",
        "finance_lease_liability_current", "finance_lease_liability_noncurrent",
        "long_term_debt", "short_term_debt",
    }
    total_liabilities = None
    liab_sum = 0.0
    for f in canonical_facts:
        if (f.statement_type != "BS" or f.period_type != "I"
                or f.period_end_date != period or f.value_usd is None):
            continue
        if f.line_item == "total_liabilities":
            total_liabilities = f.value_usd
        elif f.line_item in liab_items:
            liab_sum += f.value_usd
    cross_warning = False
    if total_liabilities is not None and total_liabilities > 0:
        residual = total_liabilities - liab_sum
        if residual > 0.05 * total_liabilities and residual > 50_000_000:
            cross_warning = True
    flags = ["NO_DEBT_CONCEPT_IN_BS"]
    if cross_warning:
        flags.append("CROSS_CHECK_WARNING")
    zero_facts: list[CanonicalFact] = []
    for side in sides:
        if (side, period) in existing_items:
            continue
        zero_facts.append(CanonicalFact(
            ticker=company.ticker,
            filing_id=int(latest.get("local_index") or 0),
            statement_type="BS",
            line_item=side,
            period_type="I",
            period_end_date=period,
            period_start_date=None,
            duration_days=None,
            fiscal_year=int(latest.get("fiscal_year") or 0),
            fiscal_period=str(latest.get("fiscal_period") or "FY"),
            unit_basis="currency_amount",
            raw_value_local=0.0,
            value_local=0.0,
            de_cumulation="NONE",
            fx_to_usd=1.0,
            value_usd=0.0,
            reporting_currency=company.reporting_currency,
            source_taxonomy="custom",
            source_tag="EXPLICIT_ZERO",
            quality_flags=tuple(flags),
            notes=(
                "R5.4 explicit zero: ไม่มี concept หนี้ใน BS งวดนี้ "
                + ("(residual หนี้สินเกินเกณฑ์ — ตรวจสอบ)" if cross_warning
                   else "(ยืนยันจาก XBRL)")
            ),
            accounting_standard=company.accounting_standard,
            filed_date=latest.get("filed_date"),
            source=None,
            status="ACTIVE",
        ))
    return zero_facts


def _extract_filing_facts(
    filing, reporting_currency: str, local_index: int, parse: bool = True,
    ticker: str = "",
    debt_additive_allowed: bool = True,
) -> _FilingFacts:
    accession = getattr(filing, "accession_no", "") or ""
    form_type = getattr(filing, "form", "") or ""
    filed = _filing_filed_date(filing)
    period_end = _filing_period_end_date(filing)
    base = _FilingFacts(filing, accession, form_type, filed, period_end, [], "queued")

    if not parse:
        base.status = "skipped"
        base.error = "6-K HTML: no XBRL instance (allowed by G4/I-8)"
        base.flags = ("6K_HTML_UNAUDITED",)
        _apply_filing_metadata(base)
        return base

    try:
        _count("edgar")

        xbrl_instance: list = []

        def _load_xbrl():
            xbrl = filing.xbrl()
            if xbrl is None:
                return None
            xbrl_instance.append(xbrl)
            return xbrl.facts.to_dataframe()

        df = _with_retry(f"xbrl {accession}", _load_xbrl)
        xbrl = xbrl_instance[0] if xbrl_instance else None
        if df is None:
            if form_type == "6-K":
                html_facts, note = _facts_from_6k_html(filing, reporting_currency, local_index)
                base.flags = ("6K_HTML_UNAUDITED",)
                if html_facts:
                    base.raw_facts = html_facts
                    base.status = "parsed"
                    base.error = note
                else:
                    base.status = "skipped"
                    base.error = note
                _apply_filing_metadata(base)
                return base
            base.status = "skipped"
            base.error = "XBRL instance not available"
            return base
    except Exception as exc:  # network/parse failure ต้องไม่ทำให้ทั้งท่อล้ม
        base.status = "failed"
        base.error = f"{type(exc).__name__}: {exc}"[:400]
        return base

    try:
        effective_currency = _detect_reporting_currency_from_df(df, reporting_currency)
        base.detected_currency = effective_currency
        facts = _facts_from_dataframe(
            df, effective_currency, form_type, accession, filed, local_index,
            ticker=ticker,
            calc_trees=getattr(xbrl, "calculation_trees", None) or None,
            debt_additive_allowed=debt_additive_allowed,
        )
        base.segment_rows = _segment_rows_from_dataframe(
            df, ticker, form_type, period_end, filed
        )
    except Exception as exc:
        base.status = "failed"
        base.error = f"fact mapping: {type(exc).__name__}: {exc}"[:400]
        return base

    if form_type == "6-K" and not facts:
        html_facts, note = _facts_from_6k_html(filing, effective_currency, local_index)
        base.flags = ("6K_HTML_UNAUDITED",)
        if html_facts:
            base.raw_facts = html_facts
            base.status = "parsed"
            base.error = note
            _apply_filing_metadata(base)
            return base
        base.status = "skipped"
        base.error = note
        _apply_filing_metadata(base)
        return base

    base.raw_facts = facts
    base.status = "parsed" if facts else "partial"
    # R5.4 — explicit zero: สแกน BS concepts ของ filing นี้ (รวม unmapped/custom
    # และ is_dimensioned) เพื่อตัดสินใจเขียน short/long = 0 ในภายหลัง
    try:
        base.debt_scan = _debt_concept_scan(
            df, xbrl, form_type, base.period_end, filed, local_index,
        )
    except Exception:
        base.debt_scan = None
    if form_type == "6-K":
        base.flags = ("6K_HTML_UNAUDITED",)
    if not facts:
        base.error = "no mapped canonical facts"
    _apply_filing_metadata(base)
    if base.period_end is None and base.filed_date is not None:
        base.period_end = base.filed_date
    return base


def _facts_from_dataframe(
    df,
    reporting_currency: str,
    form_type: str,
    accession: str,
    filed: date | None,
    local_index: int,
    ticker: str = "",
    calc_trees: dict | None = None,
    debt_additive_allowed: bool = True,
) -> list[RawFact]:
    if df is None or len(df) == 0:
        return []

    records = df.to_dict("records")
    chosen: dict[tuple, tuple[tuple, RawFact]] = {}
    # R5.4-fix: single-winner debt competition (per key: {local_tag: (score, value)})
    _debt_competitors: dict[tuple, dict[str, tuple]] = {}
    # Dimensioned EPS fallback (e.g. multi-class issuers): accepted only when
    # every period lacks an undimensioned EPS fact, the sole dimension is a
    # recognized share-class axis, and the member is the primary traded class.
    class_eps_fallback: dict[tuple, tuple[tuple, RawFact]] = {}
    da_additive_parts: dict[tuple, dict[str, tuple[tuple[int, int], RawFact]]] = {}
    # Cash-flow statement flow periods (Y/Q only) used to align instant cash
    # balances into beginning_cash / ending_cash flow rows.
    cash_flow_periods: dict[tuple, dict] = {}
    for rec in records:
        if str(rec.get("statement_type") or "") != "CashFlowStatement":
            continue
        if _num(rec.get("numeric_value")) is None or bool(rec.get("is_dimensioned")):
            continue
        rec_start = _as_date(rec.get("period_start"))
        rec_end = _as_date(rec.get("period_end"))
        if rec_start is None or rec_end is None:
            continue
        rec_duration = (rec_end - rec_start).days + 1
        if classify_duration(rec_duration) is None:
            continue
        rec_fy = rec.get("fiscal_year")
        try:
            rec_fy = int(rec_fy) if rec_fy is not None and rec_fy == rec_fy else None
        except (TypeError, ValueError):
            rec_fy = None
        rec_fp = rec.get("fiscal_period")
        rec_fp = str(rec_fp) if isinstance(rec_fp, str) and rec_fp else None
        cash_flow_periods[(rec_start, rec_end, rec_fy, rec_fp)] = {
            "period_start": rec_start, "period_end": rec_end,
            "fiscal_year": rec_fy, "fiscal_period": rec_fp,
        }
    cash_flow_instant_tags = {
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "CashAndCashEquivalentsAtCarryingValue",
    }
    capex_additive_parts: dict[tuple, dict[str, tuple[tuple[int, int], RawFact]]] = {}
    ticker_upper = str(ticker or "").upper()
    da_component_tags = set(DA_ADDITIVE_COMPONENTS.get(ticker_upper, ()))
    capex_component_tags = set(CAPEX_ADDITIVE_COMPONENTS.get(ticker_upper, ()))
    capex_excluded_tags = set(CAPEX_EXCLUDED_TAGS.get(ticker_upper, ()))

    for row in records:
        value = _num(row.get("numeric_value"))
        if value is None:
            continue
        concept = str(row.get("concept") or "")
        taxonomy, _, local = concept.partition(":")
        normalized_taxonomy = _normalize_taxonomy(taxonomy)
        if bool(row.get("is_dimensioned")):
            eps_tags = {
                "EarningsPerShareBasic", "EarningsPerShareDiluted",
                "BasicEarningsLossPerShare", "DilutedEarningsLossPerShare",
            }
            share_count_tags = {
                "WeightedAverageNumberOfDilutedSharesOutstanding": "shares_diluted_wa",
                "WeightedAverageNumberOfSharesOutstandingBasic": "shares_basic_wa",
                "WeightedAverageNumberOfOrdinarySharesOutstandingBasic": "shares_basic_wa",
                "WeightedAverageShares": "shares_basic_wa",
                "AdjustedWeightedAverageShares": "shares_diluted_wa",
            }
            is_eps_tag = local in eps_tags
            is_share_count_tag = local in share_count_tags
            if is_eps_tag or is_share_count_tag:
                dim_cols = [
                    col for col, dim_value in row.items()
                    if col.startswith("dim_")
                    and dim_value is not None
                    and not (isinstance(dim_value, float) and dim_value != dim_value)
                    and str(dim_value).strip() not in ("", "nan", "None")
                ]
                if len(dim_cols) != 1:
                    continue
                axis = str(row.get("dimension") or "")
                member = str(row.get("member") or "")
                member_rank = share_class_eps_member_priority(axis, member)
                if member_rank is None:
                    continue
                raw_statement_check = str(row.get("statement_type") or "")
                if is_share_count_tag:
                    statement_type = "IS"
                    line_item = share_count_tags[local]
                    priority = 0
                    preference = 0
                    match = (line_item, priority)
                else:
                    statement_type = STATEMENT_CODE.get(raw_statement_check)
                    preference = 0
                    match = None
                    if statement_type is not None:
                        match = CONCEPT_INDEX.get((statement_type, local))
                    elif raw_statement_check in FALLBACK_STATEMENTS:
                        matches = GLOBAL_CONCEPT_INDEX.get(local)
                        if matches:
                            _priority, statement_type, _line_item = matches[0]
                            match = (_line_item, _priority)
                            preference = 1
                if match is None:
                    continue
                line_item, priority = match
                if line_item not in ("eps_basic", "eps_diluted", "shares_basic_wa", "shares_diluted_wa"):
                    continue
                unit = unit_basis_for(line_item)
                currency = str(row.get("currency") or "").strip().upper()
                if unit != "shares" and currency != reporting_currency.upper():
                    continue
                period_end = _as_date(row.get("period_end")) or _as_date(row.get("period_instant"))
                if period_end is None:
                    continue
                period_start = _as_date(row.get("period_start"))
                fiscal_year = row.get("fiscal_year")
                try:
                    fiscal_year = int(fiscal_year) if fiscal_year is not None and fiscal_year == fiscal_year else None
                except (TypeError, ValueError):
                    fiscal_year = None
                fiscal_period = row.get("fiscal_period")
                fiscal_period = str(fiscal_period) if isinstance(fiscal_period, str) and fiscal_period else None
                key = (statement_type, line_item, period_start, period_end)
                score = (member_rank, preference, priority)
                fact = RawFact(
                    statement_type=statement_type,
                    line_item=line_item,
                    period_end_date=period_end,
                    value=value,
                    source_tag=local,
                    source_taxonomy=normalized_taxonomy,
                    period_start_date=period_start,
                    duration_days=None,
                    currency=(currency or None) if unit != "shares" else None,
                    form_type=form_type,
                    filing_id=local_index,
                    accession_number=accession,
                    filed_date=filed,
                    fiscal_year=fiscal_year,
                    fiscal_period=fiscal_period,
                    unit_basis=unit,
                    source_preference=preference,
                )
                existing = class_eps_fallback.get(key)
                if existing is None or score < existing[0]:
                    class_eps_fallback[key] = (score, fact)
            continue
        # IFRS lease-liability concepts must not be applied to US GAAP custom tags
        # (e.g. ASML uses a custom tag with the same local name).
        if local in {"LeaseLiabilities", "CurrentLeaseLiabilities", "NoncurrentLeaseLiabilities"} \
                and normalized_taxonomy != "ifrs-full":
            continue
        # AVGO's old 2018 total tag must not compete with current component tags.
        if ticker_upper == "AVGO" and local == "DepreciationDepletionAndAmortization":
            continue
        # NEE disclosure total must not be combined with its CF component tags.
        if local in capex_excluded_tags:
            continue
        raw_statement_check = str(row.get("statement_type") or "")
        if (raw_statement_check == "CashFlowStatement"
                and local in cash_flow_instant_tags
                and _as_date(row.get("period_start")) is None):
            instant_date = (
                _as_date(row.get("period_end"))
                or _as_date(row.get("period_instant"))
            )
            if instant_date is None:
                continue
            instant_currency = str(row.get("currency") or "").strip().upper()
            if instant_currency and instant_currency != reporting_currency.upper():
                continue
            cash_rank = (0 if local ==
                         "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
                         else 1)
            row_fy = row.get("fiscal_year")
            try:
                row_fy = int(row_fy) if row_fy is not None and row_fy == row_fy else None
            except (TypeError, ValueError):
                row_fy = None
            row_fp = row.get("fiscal_period")
            row_fp = str(row_fp) if isinstance(row_fp, str) and row_fp else None
            for (flow_start, flow_end, flow_fy, flow_fp), flow in cash_flow_periods.items():
                targets = []
                if flow_end == instant_date:
                    targets.append("ending_cash")
                if (flow_start - instant_date).days == 1:
                    targets.append("beginning_cash")
                for target_item in targets:
                    key = ("CF", target_item, flow_start, flow_end)
                    score = (0, cash_rank)
                    if key in chosen and chosen[key][0] <= score:
                        continue
                    chosen[key] = (score, RawFact(
                        statement_type="CF",
                        line_item=target_item,
                        period_end_date=flow_end,
                        value=value,
                        source_tag=local,
                        source_taxonomy=normalized_taxonomy,
                        period_start_date=flow_start,
                        duration_days=None,
                        currency=(instant_currency or None),
                        form_type=form_type,
                        filing_id=local_index,
                        accession_number=accession,
                        filed_date=filed,
                        fiscal_year=flow_fy if flow_fy is not None else row_fy,
                        fiscal_period=flow_fp if flow_fp is not None else row_fp,
                        unit_basis="currency_amount",
                    ))
            continue
        rpo_rank = _RPO_TAG_RANK.get(local)
        backlog_rank = _BACKLOG_TAG_RANK.get(local)
        if rpo_rank is not None or backlog_rank is not None:
            # RPO and Order Backlog are distinct point-in-time canonical metrics.
            statement_type = "BS"
            if rpo_rank is not None and (backlog_rank is None or rpo_rank <= backlog_rank):
                line_item = "rpo"
                priority = int(rpo_rank)
            else:
                line_item = "backlog"
                priority = int(backlog_rank) if backlog_rank is not None else 0
            preference = 0
        else:
            raw_statement = str(row.get("statement_type") or "")
            statement_type = None
            parenthetical_match = None
            if raw_statement == "CashFlowStatementParenthetical":
                # Bracketed cash-flow facts (e.g. NOK IFRS SBC) still belong
                # to the cash-flow statement; resolve against the CF index.
                parenthetical_match = CONCEPT_INDEX.get(("CF", local))
                if parenthetical_match is not None:
                    statement_type = "CF"
            preference = 0
            if statement_type is None:
                statement_type = STATEMENT_CODE.get(raw_statement)
            if statement_type is not None:
                match = (
                    parenthetical_match
                    if parenthetical_match is not None
                    else CONCEPT_INDEX.get((statement_type, local))
                )
                if match is None:
                    continue
                line_item, priority = match
            elif raw_statement in FALLBACK_STATEMENTS:
                matches = GLOBAL_CONCEPT_INDEX.get(local)
                if not matches:
                    continue
                priority, statement_type, line_item = matches[0]
                # Disclosures/ComprehensiveIncome fallback outranks equity
                # statement fallback (StockIssued... is shares issued value,
                # not recognized compensation expense, when both exist).
                preference = 2 if raw_statement == "StatementOfEquity" else 1
            else:
                continue
        unit = unit_basis_for(line_item)

        currency = str(row.get("currency") or "").strip().upper()
        if unit != "shares":
            if currency != reporting_currency.upper():
                continue
        else:
            unit_ref = str(row.get("unit_ref") or "").lower()
            if "share" not in unit_ref or "/" in unit_ref:
                continue

        # R5.4-DBA: tag หนี้ที่ไม่มี marker ฝั่งชัดเจน (เช่น NotesAndLoansPayable)
        # ยึด calc parent เป็นตัวตัดสินฝั่ง — ป้องกัน tag วางผิดฝั่ง (KO case)
        if (line_item in _DEBT_COMPETITION_ITEMS and calc_trees
                and not _debt_side_marked(local)):
            _side_parent = _single_calc_parent(calc_trees, normalized_taxonomy, local)
            if _side_parent in _DBA_PARENT_SHORT:
                line_item = "short_term_debt"
            elif _side_parent in _DBA_PARENT_LONG:
                line_item = "long_term_debt"

        period_end = _as_date(row.get("period_end")) or _as_date(row.get("period_instant"))
        if period_end is None:
            continue
        period_start = _as_date(row.get("period_start"))
        if line_item in RPO_BACKLOG_LINE_ITEMS:
            period_start = None
        key = (statement_type, line_item, period_start, period_end)
        score = (preference, priority)
        is_da_component = (
            line_item == "depreciation_amortization"
            and statement_type == "CF"
            and local in da_component_tags
        )
        is_capex_component = (
            line_item == "capex"
            and statement_type == "CF"
            and local in capex_component_tags
        )
        if (not is_da_component and not is_capex_component
                and line_item in _DEBT_COMPETITION_ITEMS
                and statement_type == "BS" and value is not None):
            # R5.4-DBA: บันทึก candidate ทุก tag ที่ map เข้า short/long_term_debt
            # (ก่อนตัดผู้ชนะ) พร้อม metadata สำหรับ DBA/flag
            _w = row.get("weight")
            try:
                _w = float(_w) if _w is not None and _w == _w else None
            except (TypeError, ValueError):
                _w = None
            _debt_competitors.setdefault(key, {})[local] = (
                score, value, bool(row.get("is_dimensioned")),
                str(row.get("statement_type") or ""), _w, normalized_taxonomy,
            )
        if (not is_da_component and not is_capex_component
                and key in chosen and chosen[key][0] <= score):
            continue

        fiscal_year = row.get("fiscal_year")
        try:
            fiscal_year = int(fiscal_year) if fiscal_year is not None and fiscal_year == fiscal_year else None
        except (TypeError, ValueError):
            fiscal_year = None
        fiscal_period = row.get("fiscal_period")
        fiscal_period = str(fiscal_period) if isinstance(fiscal_period, str) and fiscal_period else None

        raw_fact = RawFact(
            statement_type=statement_type,
            line_item=line_item,
            period_end_date=period_end,
            value=value,
            source_tag=local,
            source_taxonomy=normalized_taxonomy,
            period_start_date=period_start,
            duration_days=None,
            currency=(currency or None) if unit != "shares" else None,
            form_type=form_type,
            filing_id=local_index,
            accession_number=accession,
            filed_date=filed,
            fiscal_year=fiscal_year,
            fiscal_period=fiscal_period,
            unit_basis=unit,
            source_preference=preference,
        )
        if is_da_component:
            bucket = da_additive_parts.setdefault(key, {})
            if local not in bucket or bucket[local][0] <= score:
                bucket[local] = (score, raw_fact)
        elif is_capex_component:
            bucket = capex_additive_parts.setdefault(key, {})
            if local not in bucket or bucket[local][0] <= score:
                bucket[local] = (score, raw_fact)
        else:
            chosen[key] = (score, raw_fact)
        # GAAP Net Income bridge uses NonoperatingIncomeExpense as
        # net_investment_other_non_op while preserving legacy other_nonoperating.
        if (line_item == "other_nonoperating"
                and statement_type == "IS"
                and local in {
                    "NonoperatingIncomeExpense", "OtherNonoperatingIncomeExpense",
                    "InvestmentIncomeNonoperating",
                }):
            alias_fact = replace(raw_fact, line_item="net_investment_other_non_op")
            alias_key = (statement_type, "net_investment_other_non_op",
                         period_start, period_end)
            if alias_key not in chosen or chosen[alias_key][0] > score:
                chosen[alias_key] = (score, alias_fact)
        # Balance Sheet supplemental canonical aliases (preserve legacy rows).
        bs_alias = None
        if statement_type == "BS":
            if line_item == "shares_outstanding" and local == "CommonStockSharesOutstanding":
                bs_alias = "ordinary_shares_number"
            elif line_item == "operating_lease_liability" and local == "OperatingLeaseLiability":
                bs_alias = "operating_lease_liabilities"
            elif line_item == "intangibles" and local == "IntangibleAssetsNetExcludingGoodwill":
                bs_alias = "intangible_assets"
        if bs_alias:
            bs_alias_fact = replace(raw_fact, line_item=bs_alias)
            bs_alias_key = (statement_type, bs_alias, period_start, period_end)
            if bs_alias_key not in chosen or chosen[bs_alias_key][0] > score:
                chosen[bs_alias_key] = (score, bs_alias_fact)
        if (statement_type == "CF" and line_item == "net_change_in_cash"
                and local in {
                    "CashAndCashEquivalentsPeriodIncreaseDecrease",
                    "IncreaseDecreaseInCashAndCashEquivalents",
                }):
            cf_alias_fact = replace(raw_fact, line_item="change_in_cash")
            cf_alias_key = (statement_type, "change_in_cash",
                            period_start, period_end)
            if cf_alias_key not in chosen or chosen[cf_alias_key][0] > score:
                chosen[cf_alias_key] = (score, cf_alias_fact)

    # Apply dimensioned share-class EPS only when no undimensioned EPS fact
    # exists for that exact statement/line/period (strict fallback).
    for key, (score, fact) in class_eps_fallback.items():
        if key not in chosen:
            chosen[key] = (score, fact)
    for key, bucket in da_additive_parts.items():
        parts = [
            bucket[tag][1]
            for tag in DA_ADDITIVE_COMPONENTS.get(ticker_upper, ())
            if tag in bucket
        ]
        if not parts:
            continue
        total = sum(float(part.value) for part in parts if part.value is not None)
        tags = [part.source_tag for part in parts]
        taxonomies = {part.source_taxonomy for part in parts if part.source_taxonomy}
        combined = replace(
            parts[0],
            value=total,
            source_tag="+".join(tags),
            source_taxonomy=(next(iter(taxonomies)) if len(taxonomies) == 1 else "custom"),
        )
        chosen[key] = ((-1, -1), combined)

    # Sum NEE CapEx components once per filing/period; disclosure total excluded.
    for key, bucket in capex_additive_parts.items():
        parts = [
            bucket[tag][1]
            for tag in CAPEX_ADDITIVE_COMPONENTS.get(ticker_upper, ())
            if tag in bucket
        ]
        if not parts:
            continue
        total = sum(float(part.value) for part in parts if part.value is not None)
        tags = [part.source_tag for part in parts]
        taxonomies = {part.source_taxonomy for part in parts if part.source_taxonomy}
        combined = replace(
            parts[0],
            value=total,
            source_tag="+".join(tags),
            source_taxonomy=(next(iter(taxonomies)) if len(taxonomies) == 1 else "custom"),
        )
        chosen[key] = ((-1, -1), combined)

    # R5.4-DBA: Disjoint-Bucket Additive + single-winner competition flag
    # ลง quality_flags/notes ของแถวผู้ชนะ (ไม่เขียนแถวเพิ่ม)
    # - DBA บวกได้เฉพาะคู่ที่: BalanceSheet เป๊ะทั้งคู่, non-dim, weight=+1,
    #   calc parent เดียวกัน (direct child), ผ่าน exclusion set, ผลรวม ≤ parent
    # - ไม่ผ่าน DBA → flag DEBT_TAG_COMPETITION (กัน noise: dup ≤1%, complement,
    #   mixed-statement = view ซ้ำจาก note/parenthetical)
    def _winner_value(side: str, period_end) -> float | None:
        entry = chosen.get(("BS", side, None, period_end))
        if entry is None:
            return None
        return entry[1].value

    def _parent_total(taxonomy: str, parent: str, period_end) -> float | None:
        if parent is None:
            return None
        sub = df[
            (df["concept"] == f"{taxonomy}:{parent}")
            & (df["is_dimensioned"] == False)
            & (df["statement_type"].astype(str) == "BalanceSheet")
            & (df["period_instant"].astype(str).str.startswith(str(period_end)))
            & (df["numeric_value"].notna())
        ]
        if len(sub) == 0:
            return None
        return float(sub["numeric_value"].abs().max())

    for key, contenders in _debt_competitors.items():
        winner_entry = chosen.get(key)
        if winner_entry is None:
            continue
        winner: RawFact = winner_entry[1]
        if (winner.line_item not in _DEBT_COMPETITION_ITEMS
                or winner.value is None or winner.source_tag is None):
            continue
        wmeta = contenders.get(winner.source_tag)
        winner_stmt = wmeta[3] if wmeta else ""
        winner_tax = wmeta[5] if wmeta else "us-gaap"
        # --- DBA: Disjoint-Bucket Additive ---
        parts: list[tuple[str, float]] = []
        add_parent = None
        if debt_additive_allowed and calc_trees:
            add_parent = _single_calc_parent(calc_trees, winner_tax, winner.source_tag)
            if (winner_stmt == "BalanceSheet" and add_parent is not None
                    and (wmeta[4] if wmeta else None) == 1.0
                    and not (wmeta[2] if wmeta else True)):
                for tag, meta in sorted(contenders.items()):
                    if tag == winner.source_tag:
                        continue
                    _score, val, is_dim, stmt, weight, _tax = meta
                    if (val is None or stmt != "BalanceSheet" or is_dim
                            or weight != 1.0 or _debt_additive_excluded(tag, winner.source_tag)):
                        continue
                    material = abs(val) > 50_000_000.0
                    if not material and abs(winner.value) > 0:
                        material = abs(val) > 0.01 * abs(winner.value)
                    if not material:
                        continue
                    if abs(abs(val) - abs(winner.value)) <= 0.01 * abs(winner.value):
                        continue
                    if (_single_calc_parent(calc_trees, _tax, tag) or None) != add_parent:
                        continue
                    parts.append((tag, float(val)))
        if parts and add_parent is not None:
            total = winner.value + sum(v for _, v in parts)
            parent_total = _parent_total(winner_tax, add_parent, winner.period_end_date)
            if parent_total is None or abs(total) <= abs(parent_total) + 1.0:
                joined = "+".join([winner.source_tag] + [t for t, _ in parts])
                new_flags = tuple(dict.fromkeys((*winner.quality_flags, "DEBT_ADDITIVE")))
                breakdown = "; ".join(f"DBA: +{t} {v:,.0f}" for t, v in parts)
                new_notes = (f"{winner.notes}; {breakdown}" if winner.notes else breakdown)
                chosen[key] = (winner_entry[0], replace(
                    winner, value=total, source_tag=joined,
                    quality_flags=new_flags, notes=new_notes,
                ))
                continue
        # --- flag path (single-winner เดิม + กัน noise) ---
        short_value = _winner_value("short_term_debt", winner.period_end_date)
        losers: list[tuple[str, float]] = []
        for tag, meta in sorted(contenders.items()):
            if tag == winner.source_tag:
                continue
            _score, val, is_dim, stmt, weight, _tax = meta
            if val is None:
                continue
            # mixed-statement (BS vs note/parenthetical) = view ซ้ำของบรรทัดเดียว
            # → ไม่ flag (BHP ทั้งคู่ Disclosures → ยัง flag ได้)
            if winner_stmt != stmt:
                continue
            material = abs(val) > 50_000_000.0
            if not material and abs(winner.value) > 0:
                material = abs(val) > 0.01 * abs(winner.value)
            if not material:
                continue
            # (a) ค่าเท่ากัน/ใกล้กัน ≤1% = duplicate tag ของหนี้ก้อนเดียวกัน → ไม่ใช่ของหาย
            if abs(abs(val) - abs(winner.value)) <= 0.01 * abs(winner.value):
                continue
            # (b) complement view: ส่วนเกิน = current portion ที่อยู่ฝั่ง short แล้ว
            # (ใช้กับฝั่ง long เท่านั้น — short side ไม่มี complement pattern นี้)
            if (winner.line_item == "long_term_debt"
                    and abs(val) > abs(winner.value) and short_value is not None
                    and abs(abs(val) - abs(winner.value) - short_value)
                    <= 0.005 * abs(val)):
                continue
            losers.append((tag, float(val)))
        if losers:
            new_flags = tuple(dict.fromkeys(
                (*winner.quality_flags,
                 *(f"DEBT_TAG_COMPETITION:{tag}:{val:,.0f}"
                   for tag, val in losers)),
            ))
            new_notes = "; ".join(
                f"single-winner debt: {tag} {val:,.0f} แพ้ mapping ไม่ถูกบวก (tag หลักชนะ)"
                for tag, val in losers)
            chosen[key] = (winner_entry[0], replace(
                winner, quality_flags=new_flags, notes=new_notes,
            ))

    # cover-page shares outstanding (dei) — ไม่มี statement_type
    for row in records:
        concept = str(row.get("concept") or "")
        local = concept.split(":")[-1]
        if local != "EntityCommonStockSharesOutstanding":
            continue
        value = _num(row.get("numeric_value"))
        period_end = _as_date(row.get("period_end")) or _as_date(row.get("period_instant"))
        if value is None or period_end is None:
            continue
        for target_item in ("shares_outstanding", "ordinary_shares_number"):
            key = ("BS", target_item, None, period_end)
            if key in chosen:
                continue
            chosen[key] = (
                (0, 0),
                RawFact(
                    statement_type="BS",
                    line_item=target_item,
                    period_end_date=period_end,
                    value=value,
                    source_tag=local,
                    source_taxonomy="dei",
                    currency=None,
                    form_type=form_type,
                    filing_id=local_index,
                    accession_number=accession,
                    filed_date=filed,
                    fiscal_year=None,
                    fiscal_period=None,
                    unit_basis="shares",
                ),
            )

    return [fact for _score, fact in chosen.values()]


# ---------------------------------------------------------------------------
# 6-K HTML financial statements (SEC EDGAR only)
# ---------------------------------------------------------------------------

_SIXK_KEYWORDS = ("COST OF REVENUE", "GROSS PROFIT", "TOTAL LIABILITIES", "TOTAL EQUITY", "TOTAL ASSETS")


def _clean_label(value) -> str:
    text = str(value or "").upper()
    text = re.sub(r"\(NOTES?[^)]*\)", " ", text)
    text = re.sub(r"\(\d+[^)]*\)", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" :")


def _cell_number(value) -> float | None:
    if value is None:
        return None
    try:
        if value != value:  # NaN
            return None
    except Exception:
        pass
    text = str(value).strip()
    if text in ("", "-", "—", "–", "N/A"):
        return None
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()").replace(",", "").replace("$", "").replace("NT$", "").replace("US$", "").strip()
    try:
        number = float(text)
    except ValueError:
        return None
    return -number if negative else number


def _row_amount(row, *, prefer_large: bool = True) -> float | None:
    numbers = [number for number in (_cell_number(v) for v in row.iloc[1:]) if number is not None]
    if not numbers:
        return None
    if prefer_large:
        large = [number for number in numbers if abs(number) >= 1000]
        if large:
            return large[0]
    return numbers[0]


def _find_row(df, aliases: tuple[str, ...], *, prefer_large: bool = True) -> float | None:
    for _idx, row in df.iterrows():
        label = _clean_label(row.iloc[0])
        for alias in aliases:
            if label == alias or label.startswith(alias + " ") or label.startswith(alias):
                value = _row_amount(row, prefer_large=prefer_large)
                if value is not None:
                    return value
    return None


def _table_head_text(table, rows: int = 7) -> str:
    parts = [tr.get_text(" ") for tr in table.find_all("tr")[:rows]]
    return re.sub(r"\s+", " ", " ".join(parts)).upper()


def _is_three_month_table(table) -> bool:
    """ต้องเป็นตารางที่หัวตารางระบุ 3 เดือน (ไม่ใช่ยอดสะสมปี/9 เดือน)"""
    head = _table_head_text(table)
    return "THREE MONTHS" in head or "3 MONTHS" in head


def _is_six_month_table(table) -> bool:
    """Semiannual IFRS table (6M / half-year / six months ended)."""
    head = _table_head_text(table)
    return any(token in head for token in (
        "SIX MONTHS", "SIX-MONTH", "6 MONTHS", "6-MONTH",
        "HALF YEAR", "HALF-YEAR", "SEMI-ANNUAL", "SEMIANNUAL",
    ))


def _detect_scale(html_text: str) -> float:
    text = html_text.upper()
    if "IN THOUSANDS" in text or "THOUSANDS OF" in text:
        return 1_000.0
    if "IN MILLIONS" in text or "MILLIONS OF" in text:
        return 1_000_000.0
    return 1.0


def _quarter_start(period_end: date) -> date:
    first_month = ((period_end.month - 1) // 3) * 3 + 1
    return date(period_end.year, first_month, 1)


def _six_month_start(period_end: date) -> date:
    """First day of the 6-month period ending in period_end's month."""
    total = period_end.year * 12 + (period_end.month - 1) - 5
    year, month_index = divmod(total, 12)
    return date(year, month_index + 1, 1)


def _valid_sum(left: float | None, right: float | None, total: float | None,
               tolerance: float = 0.005) -> bool:
    """ตรวจ total ≈ left − right (gross = revenue − cogs, net = pretax − tax)"""
    if left is None or right is None or total is None:
        return False
    return abs((left - right) - total) <= max(1.0, tolerance * max(abs(total), 1.0))


def _valid_add(left: float | None, right: float | None, total: float | None,
               tolerance: float = 0.005) -> bool:
    """ตรวจ total ≈ left + right (assets = liabilities + equity)"""
    if left is None or right is None or total is None:
        return False
    return abs((left + right) - total) <= max(1.0, tolerance * max(abs(total), 1.0))


def _find_total_assets(df) -> float | None:
    boundary = None
    for index, row in df.iterrows():
        if "LIABILITIES AND EQUITY" in _clean_label(row.iloc[0]):
            boundary = index
            break
    for index, row in df.iterrows():
        if boundary is not None and index >= boundary:
            break
        if _clean_label(row.iloc[0]) == "TOTAL":
            value = _row_amount(row)
            if value is not None:
                return value
    return _find_row(df, ("TOTAL ASSETS",))


def _parse_6k_statement_html(
    html: str,
    period_end: date,
    currency: str,
    form_type: str,
    accession: str,
    filed: date | None,
    local_index: int,
) -> list[RawFact]:
    """อ่านตาราง IS/BS จาก HTML 6-K (SEC) + validate ก่อนคืน facts"""
    soup = BeautifulSoup(html, "html.parser")
    scale = _detect_scale(html)
    is_table = None
    is_table_period = None
    bs_table = None

    for table in soup.find_all("table"):
        text = re.sub(r"\s+", " ", table.get_text(" ")).upper()
        has_is_shape = (
            "GROSS PROFIT" in text
            and any(token in text for token in (
                "COST OF REVENUE", "COST OF SALES", "COST OF GOODS SOLD",
            ))
        )
        if has_is_shape:
            if _is_three_month_table(table):
                is_table = table
                is_table_period = "Q"
            elif is_table is None and _is_six_month_table(table):
                is_table = table
                is_table_period = "H"
        if bs_table is None and "TOTAL LIABILITIES" in text and "TOTAL EQUITY" in text:
            bs_table = table
        if (
            is_table is not None
            and is_table_period == "Q"
            and bs_table is not None
        ):
            break

    facts: list[RawFact] = []
    start = (
        _six_month_start(period_end)
        if is_table_period == "H"
        else _quarter_start(period_end)
    )
    duration = (period_end - start).days + 1

    def make_fact(line_item: str, value: float | None, *, per_share: bool = False,
                  instant: bool = False) -> None:
        if value is None:
            return
        scaled = value if per_share else value * scale
        facts.append(
            RawFact(
                statement_type="BS" if instant else "IS",
                line_item=line_item,
                period_end_date=period_end,
                value=scaled,
                source_tag="HTML_6K_TABLE",
                source_taxonomy="custom",
                period_start_date=None if instant else start,
                duration_days=None if instant else duration,
                currency=currency,
                form_type=form_type,
                filing_id=local_index,
                accession_number=accession,
                filed_date=filed,
                unit_basis="per_share" if per_share else ("currency_amount" if not instant else "currency_amount"),
            )
        )

    if is_table is not None:
        try:
            is_df = pd.read_html(io.StringIO(str(is_table)))[0]
        except Exception:
            is_df = None
        if is_df is not None and len(is_df):
            revenue = _find_row(is_df, ("NET REVENUE", "REVENUE", "NET SALES", "TOTAL NET SALES"))
            cogs = _find_row(is_df, ("COST OF REVENUE", "COST OF SALES", "COST OF GOODS SOLD"))
            gross = _find_row(is_df, ("GROSS PROFIT",))
            pretax = _find_row(is_df, ("INCOME BEFORE INCOME TAX", "INCOME BEFORE TAXES", "PROFIT BEFORE TAX"))
            tax = _find_row(is_df, ("INCOME TAX EXPENSE", "INCOME TAX EXPENSES", "TAX EXPENSE"))
            net = _find_row(is_df, ("NET INCOME", "NET PROFIT", "PROFIT FOR THE PERIOD"))
            valid = _valid_sum(revenue, cogs, gross) or _valid_sum(pretax, tax, net)
            if valid:
                make_fact("revenue", revenue)
                make_fact("cost_of_revenue", cogs)
                make_fact("gross_profit", gross)
                make_fact("pretax_income", pretax)
                make_fact("income_tax_expense", tax)
                make_fact("net_income", net)
                make_fact("operating_income", _find_row(is_df, ("INCOME FROM OPERATIONS", "OPERATING INCOME")))
                make_fact("eps_basic", _find_row(is_df, ("BASIC EARNINGS PER SHARE", "BASIC EPS")), per_share=True)
                make_fact("eps_diluted", _find_row(is_df, ("DILUTED EARNINGS PER SHARE", "DILUTED EPS")), per_share=True)

    if bs_table is not None and is_table is not None:
        try:
            bs_df = pd.read_html(io.StringIO(str(bs_table)))[0]
        except Exception:
            bs_df = None
        if bs_df is not None and len(bs_df):
            total_liabilities = _find_row(bs_df, ("TOTAL LIABILITIES",))
            total_equity = _find_row(bs_df, ("TOTAL EQUITY",))
            total_assets = _find_total_assets(bs_df)
            if total_assets is None and total_liabilities is not None and total_equity is not None:
                total_assets = total_liabilities + total_equity
            balanced = (
                total_assets is not None and total_liabilities is not None and total_equity is not None
                and _valid_add(total_liabilities, total_equity, total_assets, tolerance=0.01)
            )
            if balanced:
                make_fact("total_assets", total_assets, instant=True)
                make_fact("total_liabilities", total_liabilities, instant=True)
                make_fact("total_equity", total_equity, instant=True)
                make_fact("cash_and_equivalents", _find_row(bs_df, ("CASH AND CASH EQUIVALENTS",)), instant=True)
                make_fact("current_assets", _find_row(bs_df, ("TOTAL CURRENT ASSETS",)), instant=True)
                make_fact("current_liabilities", _find_row(bs_df, ("TOTAL CURRENT LIABILITIES",)), instant=True)

    return facts


def _facts_from_6k_html(filing, reporting_currency: str, local_index: int) -> tuple[list[RawFact], str]:
    """สแกนเอกสารแนบ 6-K เพื่อหางบการเงิน HTML; ข้ามประกาศปันผล/ยอดขายรายเดือน"""
    period_end = _filing_period_end_date(filing)
    if period_end is None:
        return [], "6-K not a quarterly financial statement"

    best_html = None
    best_score = 0
    for attachment in list(getattr(filing, "attachments", [])):
        extension = str(getattr(attachment, "extension", "") or "").lower()
        if extension not in (".htm", ".html"):
            continue
        description = str(getattr(attachment, "description", "") or "")
        if description and not description.startswith("EX-99"):
            continue
        try:
            content = _with_retry(
                f"6-K html {filing.accession_no}",
                lambda a=attachment: a.content,
            )
        except Exception:
            continue
        html = content if isinstance(content, str) else content.decode("utf-8", "ignore")
        text = re.sub(r"\s+", " ", BeautifulSoup(html, "html.parser").get_text(" ")).upper()
        score = sum(keyword in text for keyword in _SIXK_KEYWORDS)
        if score >= 3 and score > best_score:
            best_score = score
            best_html = html

    if best_html is None:
        return [], "6-K not a financial statement"

    facts = _parse_6k_statement_html(
        best_html,
        period_end=period_end,
        currency=reporting_currency,
        form_type="6-K",
        accession=filing.accession_no,
        filed=_as_date(getattr(filing, "filing_date", None)),
        local_index=local_index,
    )
    if not facts:
        return [], "6-K HTML tables failed validation"
    return facts, "HTML_6K_TABLE"


# ---------------------------------------------------------------------------
# FX (I-5)
# ---------------------------------------------------------------------------

_FX_SERIES_CACHE: dict[str, tuple[list[date], list[float], str]] = {}


def _fx_series(currency: str, earliest: date | None = None) -> tuple[list[date], list[float], str] | None:
    currency = currency.upper()
    today = _today_utc().date()
    start = today - timedelta(days=int(FX_MIN_YEARS * 365.25))
    if earliest is not None and earliest - timedelta(days=30) < start:
        start = earliest - timedelta(days=30)
    cache_key = f"{currency}:{start.isoformat()}"
    if cache_key in _FX_SERIES_CACHE:
        return _FX_SERIES_CACHE[cache_key]
    if currency == "USD":
        return None

    for pair, invert in ((f"{currency}USD=X", False), (f"{currency}=X", None)):
        try:
            _count("yfinance")
            hist = _with_retry(
                f"fx {pair}",
                lambda p=pair: yf.Ticker(p).history(
                    start=start.isoformat(),
                    end=(today + timedelta(days=1)).isoformat(),
                    timeout=HTTP_TIMEOUT_SECONDS,
                    auto_adjust=False,
                ),
            )
        except Exception:
            continue
        if hist is None or len(hist) < 30 or "Close" not in hist:
            continue
        closes = [float(v) for v in hist["Close"].dropna().tolist()]
        if not closes:
            continue
        direction_invert = invert
        if direction_invert is None:
            direction_invert = sorted(closes)[len(closes) // 2] > 5.0
        values = [1.0 / c if direction_invert and c else c for c in closes]
        dates = [_as_date(idx) for idx in hist.index]
        payload = (
            [d for d in dates if d is not None],
            [v for d, v in zip(dates, values) if d is not None],
            pair,
        )
        _FX_SERIES_CACHE[cache_key] = payload
        return payload
    return None


def fx_rate_to_usd(
    currency: str,
    period_end: str | date | None = None,
    earliest: date | None = None,
) -> float | None:
    """Resolve a currency-to-USD FX rate from the existing yfinance FX pipeline.

    Uses period-end historical rate (never divides by adr_ratio). Returns None
    when the currency is unsupported/unavailable so callers display N/A rather
    than fabricating a value.
    """
    currency = str(currency or "").strip().upper()
    if not currency:
        return None
    if currency == "USD":
        return 1.0
    end_date = _as_date(period_end) if period_end is not None else None
    series = _fx_series(currency, earliest or end_date)
    if series is None:
        return None
    dates, values, _pair = series
    if not dates:
        return None
    if end_date is None:
        last_series_value = values[-1] if values else None
        return float(last_series_value) if last_series_value is not None else None
    candidates = [
        (idx_date, value) for idx_date, value in zip(dates, values)
        if idx_date is not None and idx_date <= end_date and value is not None
    ]
    if candidates:
        return float(candidates[-1][1])
    return None


def convert_narrative_amount_to_usd(
    amount: float | int | str | None,
    currency: str,
    period_end: str | date | None = None,
) -> float | None:
    """Convert a narrative amount using the existing FX rate pipeline."""
    try:
        number = float(amount)
    except (TypeError, ValueError):
        return None
    rate = fx_rate_to_usd(currency, period_end=period_end)
    if rate is None or rate <= 0:
        return None
    return number * rate


def _build_fx_rates(raw_facts: Sequence[RawFact]) -> tuple[list[FxRate], list[str]]:
    """สร้าง FxRate แยกสองชนิด (C1, Round 5.0):
    - flow entry: คีย์ (currency, start, end) → average_to_usd เฉลี่ยเฉพาะ [start..end]
    - closing entry: ทุก (currency, end) ที่มี fact → period_end_to_usd ณ end (สำหรับ BS)
    ห้ามใช้ start=None เป็น "ทั้ง series" — เดิมทำให้ค่าเฉลี่ยกลายเป็น mean ตั้งแต่ปี 2014
    (MUFG +25~29%, TSM +2~5.6% บนงบ USD ทั้งปี)"""
    flow_windows: dict[tuple[str, date, date], tuple[date, date]] = {}
    closing_ends: set[tuple[str, date]] = set()
    for fact in raw_facts:
        currency = (fact.currency or "").upper()
        if not currency or currency == "USD" or fact.unit_basis == "shares":
            continue
        end = fact.period_end_date
        closing_ends.add((currency, end))
        if fact.period_start_date is not None:
            flow_windows.setdefault(
                (currency, fact.period_start_date, end),
                (fact.period_start_date, end),
            )

    earliest = min(
        (fact.period_start_date or fact.period_end_date for fact in raw_facts), default=None
    )
    rates: list[FxRate] = []
    missing: list[str] = []

    for (currency, start, end) in sorted(flow_windows):
        series = _fx_series(currency, earliest)
        if series is None:
            missing.append(f"{currency}@{end}")
            continue
        dates, values, _pair = series
        points = [(d, v) for d, v in zip(dates, values) if d is not None]
        window = [v for d, v in points if start <= d <= end]
        if window:
            average = sum(window) / len(window)
        else:
            # window ว่าง (series บางช่วง) → ใช้เรตปิดงวดเป็นตัวแทน (พฤติกรรมเดิม ไม่ใช่ 1.0)
            end_candidates = [v for d, v in points if d <= end]
            if not end_candidates:
                missing.append(f"{currency}@{end}")
                continue
            average = end_candidates[-1]
        rates.append(
            FxRate(
                currency=currency,
                period_end_date=end,
                period_start_date=start,
                average_to_usd=average,
                period_end_to_usd=None,
            )
        )

    for (currency, end) in sorted(closing_ends):
        series = _fx_series(currency, earliest)
        if series is None:
            missing.append(f"{currency}@{end}")
            continue
        dates, values, _pair = series
        points = [(d, v) for d, v in zip(dates, values) if d is not None]
        end_candidates = [v for d, v in points if d <= end]
        if not end_candidates:
            missing.append(f"{currency}@{end}")
            continue
        rates.append(
            FxRate(
                currency=currency,
                period_end_date=end,
                period_start_date=None,
                average_to_usd=None,
                period_end_to_usd=end_candidates[-1],
            )
        )

    return rates, missing


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------


def _yf_info(ticker: str) -> dict:
    try:
        _count("yfinance")
        return _with_retry(f"info {ticker}", lambda: yf.Ticker(ticker).info) or {}
    except Exception:
        return {}


def _logo_icon_candidates(website: str | None) -> list[str]:
    if not website:
        return []
    try:
        page = requests.get(
            website,
            timeout=30,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
            },
        )
        if page.status_code != 200:
            return []
        soup = BeautifulSoup(page.text, "html.parser")
        icons: list[tuple[int, str]] = []
        for link in soup.find_all("link"):
            rel = " ".join(link.get("rel") or []).lower()
            if "icon" not in rel:
                continue
            href = link.get("href")
            if not href:
                continue
            sizes = (link.get("sizes") or "").lower()
            rank = 256 if "apple-touch" in rel else 0
            for token in sizes.replace("x", " ").split():
                if token.isdigit():
                    rank = max(rank, int(token))
            icons.append((rank, urljoin(website, href)))
        icons.sort(key=lambda item: item[0], reverse=True)
        return [url for _rank, url in icons[:4]]
    except Exception:
        return []


def _download_logo(ticker: str, website: str | None, force: bool = False) -> str | None:
    """โลโก้: icon ในเว็บ → Parqet → FMP → Clearbit → Google Favicon (>=48px)"""
    directory = Path(DEFAULT_DB_PATH).parent / "logos"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{ticker.upper()}.png"
    if target.exists() and not force:
        try:
            if min(Image.open(target).size) >= 48:
                return str(target)
        except Exception:
            pass

    domain = urlparse(website).netloc if website else None
    candidates = list(_logo_icon_candidates(website))
    candidates += [
        f"https://assets.parqet.com/logos/symbol/{ticker.upper()}?format=png",
        f"https://financialmodelingprep.com/image-stock/{ticker.upper()}.png",
    ]
    if domain:
        candidates += [
            f"https://logo.clearbit.com/{domain}",
            f"https://www.google.com/s2/favicons?domain={domain}&sz=128",
        ]

    for url in candidates:
        try:
            _count("logo")
            response = _with_retry(
                f"logo {ticker}",
                lambda candidate=url: requests.get(candidate, timeout=30),
            )
            content_type = response.headers.get("Content-Type", "")
            if (
                response.status_code != 200
                or not content_type.startswith("image")
                or len(response.content) < 200
            ):
                continue
            image = Image.open(io.BytesIO(response.content))
            if min(image.size) < 48:
                continue
            if image.mode not in ("RGB", "RGBA"):
                image = image.convert("RGBA")
            image.save(target, format="PNG")
            return str(target)
        except Exception:
            continue
    return None


def _register_ticker(ticker: str) -> dict:
    _ensure_identity()
    _count("edgar")
    edgar_company = EdgarCompany(ticker)
    cik = str(getattr(edgar_company, "cik", "")).zfill(10)
    sic = str(getattr(edgar_company, "sic", "") or "")
    info = _yf_info(ticker)
    reporting_currency = str(info.get("financialCurrency") or "USD").upper()
    sec_forms = _company_form_types(edgar_company)
    security_type, security_type_source = _classify_security_type(
        edgar_company, info, forms=sec_forms
    )
    adr_ratio = ADR_RATIO_REGISTRY.get(ticker, 1.0)
    adr_source = "manual" if ticker in ADR_RATIO_REGISTRY else "assumed_1_1"
    if security_type == "US":
        adr_ratio = 1.0
        adr_source = "manual"

    return {
        "ticker": ticker.upper(),
        "edgar_company": edgar_company,
        "cik": cik,
        "company_name": getattr(edgar_company, "name", ticker) or ticker,
        "sic_code": sic or None,
        "sic_description": getattr(edgar_company, "industry", None),
        "security_type": security_type,
        "security_type_source": security_type_source,
        "reporting_currency": reporting_currency,
        "currency_source": "manual" if info.get("financialCurrency") else "xbrl",
        "adr_ratio": adr_ratio,
        "adr_ratio_source": adr_source,
        "capital_model": _sic_to_capital_model(sic, ticker),
        "fiscal_year_end": _fiscal_year_end(edgar_company),
        "accounting_standard": accounting_standard_for(ticker, security_type),
        "exchange": info.get("exchange"),
        "_yf_info": info,
        "_sec_forms": sec_forms,
    }


# ---------------------------------------------------------------------------
# DB upserts — TX-1
# ---------------------------------------------------------------------------


def _upsert_company(conn: sqlite3.Connection, reg: dict, sync_status: str) -> None:
    conn.execute(
        """
        INSERT INTO companies (
            ticker, cik, company_name, security_type, security_type_source, exchange,
            reporting_currency, reporting_currency_source, trading_currency, adr_ratio,
            adr_ratio_source, capital_model, fiscal_year_end, fiscal_year_end_source,
            sic_code, sic_description, is_active, sec_sync_status, last_sec_sync_at,
            accounting_standard
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1,?,?,?)
        ON CONFLICT(ticker) DO UPDATE SET
            cik=excluded.cik,
            company_name=excluded.company_name,
            security_type=excluded.security_type,
            security_type_source=excluded.security_type_source,
            exchange=excluded.exchange,
            reporting_currency=excluded.reporting_currency,
            reporting_currency_source=excluded.reporting_currency_source,
            adr_ratio=excluded.adr_ratio,
            adr_ratio_source=excluded.adr_ratio_source,
            capital_model=excluded.capital_model,
            fiscal_year_end=excluded.fiscal_year_end,
            fiscal_year_end_source=excluded.fiscal_year_end_source,
            sic_code=excluded.sic_code,
            sic_description=excluded.sic_description,
            accounting_standard=excluded.accounting_standard,
            sec_sync_status=excluded.sec_sync_status,
            last_sec_sync_at=excluded.last_sec_sync_at,
            updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
        """,
        (
            reg["ticker"], reg["cik"], reg["company_name"], reg["security_type"], "sec_form",
            reg.get("exchange"), reg["reporting_currency"], reg.get("currency_source", "xbrl"), "USD", reg["adr_ratio"],
            reg["adr_ratio_source"], reg["capital_model"], reg["fiscal_year_end"],
            "dei" if reg["fiscal_year_end"] else None, reg["sic_code"], reg["sic_description"],
            sync_status, _iso_now(), reg.get("accounting_standard") or accounting_standard_for(reg["ticker"], reg["security_type"]),
        ),
    )


def _upsert_filing(conn: sqlite3.Connection, ticker: str, ff: _FilingFacts) -> int | None:
    form_type = str(ff.form_type).strip().upper()
    if form_type not in ALLOWED_FORM_TYPES:
        print(
            f"WARNING: skip unsupported SEC form_type={form_type!r} "
            f"ticker={ticker} accession={ff.accession}"
        )
        return None
    base_form = form_type[:-2] if form_type.endswith("/A") else form_type
    period_type = "Y" if base_form in ("10-K", "20-F", "40-F") else "Q"
    _apply_filing_metadata(ff)
    conn.execute(
        """
        INSERT INTO sec_filings (
            ticker, accession_number, form_type, is_amendment, filed_date,
            period_end_date, duration_days, period_type, fiscal_year, fiscal_period,
            source_url, raw_path, parse_status, parse_error, quality_flags
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(ticker, accession_number) DO UPDATE SET
            form_type=excluded.form_type,
            filed_date=excluded.filed_date,
            period_end_date=excluded.period_end_date,
            duration_days=excluded.duration_days,
            period_type=excluded.period_type,
            fiscal_year=excluded.fiscal_year,
            fiscal_period=excluded.fiscal_period,
            source_url=excluded.source_url,
            parse_status=excluded.parse_status,
            parse_error=excluded.parse_error,
            quality_flags=excluded.quality_flags,
            retrieved_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
        """,
        (
            ticker,
            ff.accession,
            form_type,
            1 if form_type.endswith("/A") else 0,
            ff.filed_date.isoformat() if ff.filed_date else None,
            ff.period_end.isoformat() if ff.period_end else None,
            ff.duration_days,
            period_type,
            ff.fiscal_year,
            ff.fiscal_period,
            getattr(ff.filing, "url", None) or getattr(ff.filing, "homepage", "") or "",
            None,
            ff.status,
            ff.error,
            json.dumps(list(ff.flags)),
        ),
    )
    row = conn.execute(
        "SELECT filing_id FROM sec_filings WHERE ticker=? AND accession_number=?",
        (ticker, ff.accession),
    ).fetchone()
    return int(row[0])


def _filing_base_form_for_id(
    conn: sqlite3.Connection, filing_id: int | None
) -> str:
    if filing_id is None:
        return ""
    try:
        found = conn.execute(
            "SELECT form_type FROM sec_filings WHERE filing_id=?",
            (filing_id,),
        ).fetchone()
    except Exception:
        return ""
    if not found:
        return ""
    try:
        form_value = found["form_type"]
    except Exception:
        try:
            form_value = found[0]
        except Exception:
            return ""
    return str(form_value or "").strip().upper().split("/")[0]


def _row_value(row, key: str, index: int = 0):
    try:
        return row[key]
    except Exception:
        try:
            return row[index]
        except Exception:
            return None


def _upsert_canonical(conn: sqlite3.Connection, row: dict) -> bool:
    columns = list(CANONICAL_COLUMNS)
    incoming_source = str(row.get("source") or "").upper() or None
    # Round 4 core guard: Yahoo quarterly rows may never overwrite a permanent
    # SEC 20-F/40-F FY fact (SEC > Yahoo), and must not replace annual BS provenance.
    if incoming_source == "YAHOO_Q":
        existing = conn.execute(
            "SELECT source, status, value_usd FROM canonical_financials"
            " WHERE ticker=? AND statement_type=? AND line_item=?"
            " AND period_type=? AND period_end_date=?",
            (
                row.get("ticker"), row.get("statement_type"), row.get("line_item"),
                row.get("period_type"), row.get("period_end_date"),
            ),
        ).fetchone()
        if existing is not None:
            existing_source = str(_row_value(existing, "source", 0) or "").upper()
            existing_status = str(_row_value(existing, "status", 1) or "ACTIVE").upper()
            existing_value = _row_value(existing, "value_usd", 2)
            if existing_source == "SEC_20F":
                return False
            if (existing_source not in ("", "YAHOO_Q")
                    and existing_status != "SUPERSEDED"
                    and existing_value is not None):
                return False
    # Never let an incoming empty value downgrade an existing populated fact.
    if row.get("value_usd") is None:
        existing_value = conn.execute(
            "SELECT value_usd FROM canonical_financials"
            " WHERE ticker=? AND statement_type=? AND line_item=?"
            " AND period_type=? AND period_end_date=?",
            (
                row.get("ticker"), row.get("statement_type"), row.get("line_item"),
                row.get("period_type"), row.get("period_end_date"),
            ),
        ).fetchone()
        if existing_value is not None and existing_value[0] is not None:
            return False
    # Annual Balance Sheet provenance priority: never let a 10-Q/6-K/Yahoo
    # comparative instant overwrite an existing annual filing's BS row.
    if str(row.get("statement_type") or "").upper() == "BS":
        incoming_form = _filing_base_form_for_id(conn, row.get("filing_id"))
        if incoming_source == "YAHOO_Q" or incoming_form in ("10-Q", "6-K"):
            existing = conn.execute(
                "SELECT filing_id FROM canonical_financials"
                " WHERE ticker=? AND statement_type=? AND line_item=?"
                " AND period_type=? AND period_end_date=?",
                (
                    row.get("ticker"),
                    row.get("statement_type"),
                    row.get("line_item"),
                    row.get("period_type"),
                    row.get("period_end_date"),
                ),
            ).fetchone()
            if existing is not None:
                existing_filing_id = _row_value(existing, "filing_id", 0)
                existing_form = _filing_base_form_for_id(conn, existing_filing_id)
                if existing_form in ("10-K", "20-F", "40-F"):
                    return False
    placeholders = ", ".join("?" for _ in columns)
    updates = ", ".join(f"{c}=excluded.{c}" for c in columns if c not in
                       ("ticker", "statement_type", "line_item", "period_type", "period_end_date"))
    values = []
    for column in columns:
        value = row.get(column)
        if column == "status" and not value:
            value = "ACTIVE"
        values.append(value)
    conn.execute(
        f"""
        INSERT INTO canonical_financials ({",".join(columns)})
        VALUES ({placeholders})
        ON CONFLICT(ticker, statement_type, line_item, period_type, period_end_date)
        DO UPDATE SET {updates}, ingested_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
        """,
        values,
    )
    return True


def recanonicalize_annual_balance_sheet_provenance(
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict:
    """Non-destructive repair: restore annual 10-K/20-F/40-F provenance.

    Existing canonical BS values are preserved; where a fiscal year-end BS
    row is currently attributed to a comparative 10-Q/6-K filing and an
    annual filing exists for the same period_end_date, reassign filing_id and
    filed_date back to the annual filing. No SEC network downloads occur and
    no schema/table is changed.
    """
    local_conn = conn
    owns = False
    try:
        if local_conn is None:
            if db_path is not None:
                local_conn = sqlite3.connect(str(db_path))
            else:
                local_conn = get_connection()
            local_conn.row_factory = sqlite3.Row
            owns = True
        annual_filings: dict[tuple[str, str], tuple[int, str]] = {}
        for filing in local_conn.execute(
            "SELECT filing_id, ticker, form_type, period_end_date, filed_date"
            " FROM sec_filings ORDER BY coalesce(filed_date,'') ASC, filing_id ASC"
        ):
            form = str(_row_value(filing, "form_type", 2) or "").strip().upper()
            base_form = form.split("/")[0]
            if base_form not in ("10-K", "20-F", "40-F"):
                continue
            ticker = str(_row_value(filing, "ticker", 1) or "").strip().upper()
            period_end = str(_row_value(filing, "period_end_date", 3) or "").strip()[:10]
            if not ticker or not period_end:
                continue
            annual_filings[(ticker, period_end)] = (
                int(_row_value(filing, "filing_id", 0)),
                str(_row_value(filing, "filed_date", 4) or "").strip(),
            )
        rows = local_conn.execute(
            "SELECT c.financial_id, c.ticker, c.statement_type, c.line_item,"
            " c.period_type, c.period_end_date, c.filing_id,"
            " f.form_type AS source_form"
            " FROM canonical_financials c"
            " LEFT JOIN sec_filings f ON f.filing_id=c.filing_id"
            " WHERE c.statement_type='BS' AND c.period_type IN ('I','Y')"
        ).fetchall()
        repairs: list[dict] = []
        for row in rows:
            ticker = str(_row_value(row, "ticker", 1) or "").strip().upper()
            period_end = str(_row_value(row, "period_end_date", 5) or "").strip()[:10]
            source_form = str(_row_value(row, "source_form", 7) or "").strip().upper()
            source_base = source_form.split("/")[0]
            if source_base not in ("10-Q", "6-K", ""):
                continue
            target = annual_filings.get((ticker, period_end))
            if target is None:
                continue
            target_filing_id, target_filed_date = target
            current_filing_id = _row_value(row, "filing_id", 6)
            if current_filing_id == target_filing_id:
                continue
            repairs.append({
                "financial_id": _row_value(row, "financial_id", 0),
                "ticker": ticker,
                "line_item": _row_value(row, "line_item", 3),
                "period_end_date": period_end,
                "from_filing_id": current_filing_id,
                "from_form": source_form,
                "to_filing_id": target_filing_id,
                "to_filed_date": target_filed_date,
            })
            if not dry_run:
                local_conn.execute(
                    "UPDATE canonical_financials SET filing_id=?, filed_date=?"
                    " WHERE financial_id=?",
                    (
                        target_filing_id,
                        target_filed_date or None,
                        _row_value(row, "financial_id", 0),
                    ),
                )
        if not dry_run:
            local_conn.commit()
        return {
            "ok": True,
            "dry_run": bool(dry_run),
            "repaired_rows": len(repairs),
            "repairs": repairs,
        }
    except Exception as exc:
        if local_conn is not None and not dry_run:
            try:
                local_conn.rollback()
            except Exception:
                pass
        return {"ok": False, "dry_run": bool(dry_run), "repaired_rows": 0,
                "repairs": [], "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if owns and local_conn is not None:
            try:
                local_conn.close()
            except Exception:
                pass


repair_balance_sheet_provenance = recanonicalize_annual_balance_sheet_provenance


def _upsert_metric(conn: sqlite3.Connection, row: dict) -> None:
    columns = list(METRIC_COLUMNS)
    placeholders = ",".join("?" for _ in columns)
    updates = ",".join(f"{c}=excluded.{c}" for c in columns if c not in
                       ("ticker", "metric_name", "as_of_date", "period_end_date", "engine_version"))
    conn.execute(
        f"""
        INSERT INTO fundamental_metrics ({",".join(columns)})
        VALUES ({placeholders})
        ON CONFLICT(ticker, metric_name, as_of_date, period_end_date, engine_version)
        DO UPDATE SET {updates}, computed_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
        """,
        [row[c] for c in columns],
    )
    # H4 (Round 5.0): กัน TTM ซ้อนสองงวด — แถวใหม่กว่า period_end_date ทำให้แถวงวดเก่า
    # ของ (ticker, metric_name) เดียวกันเป็น SUPERSEDED (งวดเดียวกันจัดการโดย ON CONFLICT)
    conn.execute(
        "UPDATE fundamental_metrics SET status='SUPERSEDED'"
        " WHERE ticker=? AND metric_name=? AND period_end_date < ?"
        " AND (status IS NULL OR status != 'SUPERSEDED')",
        (row.get("ticker"), row.get("metric_name"), row.get("period_end_date")),
    )


# ---------------------------------------------------------------------------
# Fundamental metrics (TTM, FCF, ROIC, ROE, margins, D/E, coverage, CAGR)
# ---------------------------------------------------------------------------


METRIC_NAMES = (
    "ttm_revenue", "ttm_operating_income", "ttm_net_income", "ttm_eps_diluted", "ttm_fcf", "roe", "roic",
    "gross_margin", "operating_margin", "net_margin", "debt_to_equity",
    "interest_coverage", "eps_cagr_3y", "revenue_cagr_3y",
)
# Emitted only for the BDC / specialty-finance archetype so commercial-bank
# and industrial snapshots keep their existing shape.
BDC_METRIC_NAMES = (
    "net_investment_income", "nii", "nav_per_share",
    "portfolio_gains_losses", "bdc_leverage_ratio",
)


def _ttm_dict(facts) -> dict:
    return compute_ttm(facts)


def _bs_value(facts, line_item: str, *, before: date | None = None, nearest_year: bool = False):
    rows = [
        f for f in facts
        if f.statement_type == "BS" and f.line_item == line_item and f.period_type == "I"
        and f.value_usd is not None
    ]
    if before is not None:
        rows = [r for r in rows if r.period_end_date <= before - timedelta(days=60)]
    if not rows:
        return None, None
    latest = max(rows, key=lambda r: r.period_end_date)
    return latest.value_usd, latest.period_end_date


def _annual_series(facts, line_item: str) -> list:
    rows = [
        f for f in facts
        if f.period_type == "Y" and f.line_item == line_item and f.value_local is not None
    ]
    best: dict[int, object] = {}
    for row in rows:
        current = best.get(row.fiscal_year)
        if current is None or row.period_end_date > current.period_end_date:
            best[row.fiscal_year] = row
    return [best[y] for y in sorted(best)]


def _cagr_3y(facts, line_item: str) -> float | None:
    series = _annual_series(facts, line_item)
    if len(series) < 2:
        return None
    latest = series[-1]
    target_year = latest.fiscal_year - 3
    older = next((row for row in series if row.fiscal_year == target_year), None)
    if older is None:
        older = next((row for row in series if row.fiscal_year <= target_year), None)
        if older is None or latest.fiscal_year - older.fiscal_year != 3:
            return None
    if latest.value_local is None or older.value_local is None:
        return None
    if latest.value_local <= 0 or older.value_local <= 0:
        return None
    return (latest.value_local / older.value_local) ** (1 / 3) - 1


def _ttm_status(metric: str, value, ttm_method: str | None, model: str,
                archetype: str | None = None) -> tuple[str, str | None]:
    effective = str(archetype or model or "").strip().lower()
    if effective == "standard":
        effective = "standard"
    applicable = metric_applicability(effective)
    if metric == "ttm_fcf" and effective in FINANCIAL_MODELS:
        return "NA", "MODEL_NOT_MEANINGFUL"
    if effective in ("bank", "bdc") and metric in INDUSTRIAL_RATIO_METRICS:
        return "NA", "MODEL_NOT_MEANINGFUL"
    if not applicable.get(metric, True):
        return "NA", "MODEL_NOT_MEANINGFUL"
    if value is None:
        return "NA", "MISSING_INPUT"
    if ttm_method == "FY_PROXY" and (
        metric.startswith("ttm_")
        or metric in ("roe", "roic", "gross_margin", "operating_margin",
                      "net_margin", "interest_coverage",
                      "net_investment_income", "nii",
                      "nav_per_share", "portfolio_gains_losses",
                      "bdc_leverage_ratio")
    ):
        return "DEGRADED", None
    return "OK", None


def compute_fundamental_metrics(ticker: str, capital_model: str, facts) -> tuple[list[dict], dict]:
    """TTM metrics ในหน่วย USD: ยอดรวม × fx, per-share × fx × adr_ratio (I-1)

    Each metric carries its own TTM method/status/period-end. A metric that
    falls back to FY is labelled FY_PROXY/DEGRADED and uses the actual FY
    period-end date rather than the latest flow anchor. Flow ratios are paired
    on a common period basis (TTM+TMM or annual+annual); never TTM numerator
    with FY denominator.
    """
    usd_facts = [replace(fact, value_local=fact.value_usd) for fact in facts if fact.value_usd is not None]
    # Clear missing revenue periods from the TTM completeness check: keep
    # null flow facts so a missing quarter inside the window blocks QUARTERS.
    ttm_facts = [
        replace(fact, value_local=fact.value_usd)
        for fact in facts
        if fact.statement_type in ("IS", "CF")
        and fact.period_type in ("Q", "H", "9M", "Y")
    ]
    ttm = _ttm_dict(ttm_facts)
    ttm_method = ttm["revenue"].method if "revenue" in ttm else None
    anchor = max((f.period_end_date for f in facts if f.statement_type in ("IS", "CF")), default=None)
    if anchor is None:
        return [], {"reason": "no flow facts"}
    effective_model = resolve_archetype(
        capital_model,
        facts=facts,
        is_bdc=is_bdc_company(ticker=ticker),
        ticker=ticker,
    )

    def single_meta(item: str) -> tuple[float | None, str, str | None]:
        entry = ttm.get(item)
        if entry is None:
            return None, "NA", None
        period_end = entry.period_end_date.isoformat() if entry.period_end_date else None
        if entry.method == "NA" or entry.value is None:
            return None, entry.method or "NA", period_end
        return float(entry.value), entry.method, period_end

    annual_cache: dict[tuple[str, str], dict[str, float]] = {}

    def annual_map(statement_type: str, item: str) -> dict[str, float]:
        key = (statement_type, item)
        if key not in annual_cache:
            values: dict[str, float] = {}
            for fact in usd_facts:
                if (fact.statement_type == statement_type
                        and fact.line_item == item
                        and fact.period_type == "Y"
                        and fact.value_usd is not None):
                    values[fact.period_end_date.isoformat()] = float(fact.value_usd)
            annual_cache[key] = values
        return annual_cache[key]

    def paired(specs: tuple[tuple[str, str], ...]) -> tuple[dict[str, float | None], str, str | None]:
        entries = [ttm.get(item) for _, item in specs]
        keys = [item for _, item in specs]
        if all(
            entry is not None and entry.value is not None
            and entry.method in ("QUARTERS", "HALVES", "YTD", "FY_PROXY")
            and entry.period_end_date is not None
            for entry in entries
        ):
            methods = {entry.method for entry in entries if entry is not None}
            periods = {
                entry.period_end_date.isoformat()
                for entry in entries if entry is not None and entry.period_end_date
            }
            if len(methods) == 1 and len(periods) == 1:
                return (
                    {
                        key: float(entry.value)
                        for key, entry in zip(keys, entries)
                        if entry is not None and entry.value is not None
                    },
                    next(iter(methods)),
                    next(iter(periods)),
                )
        histories = [annual_map(stmt, item) for stmt, item in specs]
        common = set(histories[0]) if histories else set()
        for history in histories[1:]:
            common &= set(history)
        common = {
            period for period in common
            if fy_proxy_within_horizon(_as_date(period), anchor)
        }
        if common:
            period_end = max(common)
            return (
                {key: float(history[period_end]) for key, history in zip(keys, histories)},
                "FY_PROXY",
                period_end,
            )
        return {key: None for key in keys}, "NA", None

    revenue, revenue_method, revenue_pd = single_meta("revenue")
    net_income, net_income_method, net_income_pd = single_meta("net_income")
    eps, eps_method, eps_pd = single_meta("eps_diluted")
    operating_income, operating_method, operating_pd = single_meta("operating_income")
    ocf, ocf_method, ocf_pd = single_meta("ocf")
    capex, capex_method, capex_pd = single_meta("capex")

    fcf_entry = ttm.get("fcf")
    yahoo_backed = any(
        str(getattr(fact, "source", "") or "").upper() == "YAHOO_Q"
        for fact in facts
    )
    if (
        fcf_entry is not None
        and fcf_entry.method in ("QUARTERS", "HALVES", "YTD")
        and fcf_entry.value is not None
    ):
        fcf = float(fcf_entry.value)
        fcf_method = fcf_entry.method
        fcf_pd = fcf_entry.period_end_date.isoformat() if fcf_entry.period_end_date else None
    else:
        fcf_pair_values, pair_method, pair_pd = paired(
            (("CF", "ocf"), ("CF", "capex"))
        )
        fcf_ocf_value = fcf_pair_values.get("ocf")
        fcf_capex_value = fcf_pair_values.get("capex")
        pair_ready = fcf_ocf_value is not None and fcf_capex_value is not None
        # Pair-derived TTM FCF is used for Yahoo-backed ADR chains (where no
        # standalone quarterly FCF fact is stored); US 10-K/10-Q behavior is
        # unchanged unless they already lacked any filed FCF fact.
        prefer_pair = (
            yahoo_backed
            or fcf_entry is None
            or fcf_entry.method == "NA"
            or fcf_entry.value is None
        )
        if pair_ready and pair_method in ("QUARTERS", "HALVES", "YTD") and prefer_pair:
            fcf = float(fcf_ocf_value) - float(fcf_capex_value)
            fcf_method = pair_method
            fcf_pd = pair_pd
        elif fcf_entry is not None and fcf_entry.value is not None:
            # Only proxy with the filed annual FCF when no TTM OCF/capex pair
            # is complete for the same period.
            fcf = float(fcf_entry.value)
            fcf_method = fcf_entry.method
            fcf_pd = fcf_entry.period_end_date.isoformat() if fcf_entry.period_end_date else None
        elif pair_ready:
            fcf = float(fcf_ocf_value) - float(fcf_capex_value)
            fcf_method = pair_method
            fcf_pd = pair_pd
        else:
            fcf = None
            fcf_method = "NA"
            fcf_pd = None

    def bs_fact(line_item: str, *, before: date | None = None):
        rows = [
            f for f in facts
            if f.statement_type == "BS" and f.line_item == line_item
            and f.period_type == "I" and f.value_usd is not None
        ]
        if before is not None:
            rows = [r for r in rows if r.period_end_date <= before - timedelta(days=60)]
        if not rows:
            return None
        return max(rows, key=lambda r: r.period_end_date)

    equity_fact = bs_fact("total_equity")
    equity_latest = float(equity_fact.value_usd) if equity_fact is not None else None
    equity_latest_date = equity_fact.period_end_date if equity_fact is not None else None
    equity_prior_fact = bs_fact("total_equity", before=anchor)
    equity_prior = float(equity_prior_fact.value_usd) if equity_prior_fact is not None else None
    equity_prior_date = equity_prior_fact.period_end_date if equity_prior_fact is not None else None
    if equity_latest is not None and equity_prior is not None:
        avg_equity = (equity_latest + equity_prior) / 2
    else:
        avg_equity = equity_latest
        equity_prior = None

    short_fact = bs_fact("short_term_debt")
    long_fact = bs_fact("long_term_debt")
    debt_component_flags: list[str] = []
    if short_fact is None and long_fact is None:
        total_debt = None
        debt_component_flags.append("DEBT_COMPONENTS_MISSING")
    elif short_fact is None:
        # Never treat a missing component as 0.0; explicit 0.0 with a source
        # tag is a real fact and would be present here as short_fact.
        total_debt = None
        debt_component_flags.extend([
            "DEBT_PARTIAL_COMPONENTS", "SHORT_TERM_DEBT_MISSING",
        ])
    elif long_fact is None:
        total_debt = None
        debt_component_flags.extend([
            "DEBT_PARTIAL_COMPONENTS", "LONG_TERM_DEBT_MISSING",
        ])
    else:
        total_debt = float(short_fact.value_usd) + float(long_fact.value_usd)
    # Round 5.1 (Step 5): lease ตามนโยบายเดียวกับ WACC — IFRS 16 และ US GAAP
    # finance lease นับเป็นหนี้ (US GAAP operating lease ไม่มีแถวนี้อยู่แล้ว)
    lease_fact = bs_fact("finance_lease_liability")
    lease_value = float(lease_fact.value_usd) if lease_fact is not None else None
    lease_in_debt = 0.0
    lease_policy = "no_lease_record"
    if lease_fact is not None and lease_value:
        taxonomy = str(lease_fact.source_taxonomy or "").strip().lower()
        if taxonomy in ("ifrs", "ifrs-full"):
            lease_in_debt = lease_value
            lease_policy = "ifrs16_treat_as_debt"
        else:
            long_tag = (str(long_fact.source_tag or "").lower()
                        if long_fact is not None else "")
            if "lease" in long_tag:
                lease_policy = "finance_lease_already_in_long_term_debt"
            else:
                lease_in_debt = lease_value
                lease_policy = "us_gaap_finance_lease_treat_as_debt"
    if total_debt is not None and lease_in_debt:
        total_debt = total_debt + lease_in_debt
    cash_fact = bs_fact("cash_and_equivalents")
    # Round 5.2 (อนุมัติ 2026-12-17): bank cash fallback — BS cash ของธนาคาร
    # มักเป็น custom tag/หาย (MUFG, JPM) → ใช้ CF ending_cash (ASU 2016-18
    # combined cash รวม restricted) และติด flag ให้ consumer เห็นที่มา
    cash_fallback_flag = None
    if effective_model == "bank":
        latest_bs_dates = [
            f.period_end_date for f in facts
            if f.statement_type == "BS" and f.period_type == "I"
            and f.value_usd is not None
        ]
        latest_bs_d = max(latest_bs_dates, default=None)
        cash_stale = (
            cash_fact is None or cash_fact.period_end_date is None
            or (latest_bs_d is not None
                and (latest_bs_d - cash_fact.period_end_date).days > 365)
        )
        if cash_stale:
            cf_ending = [
                f for f in facts
                if f.statement_type == "CF" and f.line_item == "ending_cash"
                and f.value_usd is not None
            ]
            if cf_ending:
                cf_ending.sort(
                    key=lambda f: ((f.period_end_date or date.min),
                                   1 if f.period_type == "Y" else 0),
                    reverse=True,
                )
                cash_fact = cf_ending[0]
                cash_fallback_flag = "CASH_FROM_CF_ENDING_CASH_INCL_RESTRICTED"
    cash = float(cash_fact.value_usd) if cash_fact is not None else None
    cash_component_flags = [] if cash_fact is not None else ["CASH_MISSING"]
    if cash_fallback_flag:
        cash_component_flags.append(cash_fallback_flag)
    if cash_fallback_flag:
        debt_component_flags.append(cash_fallback_flag)
    debt_components_payload = {
        "short_term_debt": {
            "value": float(short_fact.value_usd) if short_fact is not None else None,
            "source_tag": short_fact.source_tag if short_fact is not None else None,
            "period_end": short_fact.period_end_date.isoformat() if short_fact is not None else None,
            "note": (
                "REPO_EXCLUDED_FROM_SHORT_TERM_DEBT"
                if short_fact is not None
                and str(short_fact.source_tag or "") == "OtherShortTermBorrowings"
                else None
            ),
        },
        "long_term_debt": {
            "value": float(long_fact.value_usd) if long_fact is not None else None,
            "source_tag": long_fact.source_tag if long_fact is not None else None,
            "period_end": long_fact.period_end_date.isoformat() if long_fact is not None else None,
        },
        "cash_and_equivalents": {
            "value": cash,
            "source_tag": cash_fact.source_tag if cash_fact is not None else None,
            "period_end": cash_fact.period_end_date.isoformat() if cash_fact is not None else None,
            "note": cash_fallback_flag,
        },
    }
    if lease_fact is not None:
        debt_components_payload["finance_lease_liability"] = {
            "value": lease_value,
            "source_tag": lease_fact.source_tag,
            "period_end": lease_fact.period_end_date.isoformat(),
        }
        debt_components_payload["lease_policy"] = lease_policy

    # Paired ratio bases
    gross_values, gross_method, gross_pd = paired(
        (("IS", "revenue"), ("IS", "gross_profit"))
    )
    if gross_values.get("gross_profit") is None:
        cost_values, cost_method, cost_pd = paired(
            (("IS", "revenue"), ("IS", "cost_of_revenue"))
        )
        if cost_values.get("revenue") is not None and cost_values.get("cost_of_revenue") is not None:
            gross_values = {
                "revenue": cost_values["revenue"],
                "gross_profit": float(cost_values["revenue"]) - float(cost_values["cost_of_revenue"]),
            }
            gross_method, gross_pd = cost_method, cost_pd
    op_margin_values, op_margin_method, op_margin_pd = paired(
        (("IS", "revenue"), ("IS", "operating_income"))
    )
    net_margin_values, net_margin_method, net_margin_pd = paired(
        (("IS", "revenue"), ("IS", "net_income"))
    )
    coverage_values, coverage_method, coverage_pd = paired(
        (("IS", "operating_income"), ("IS", "interest_expense"))
    )
    roic_values, roic_method, roic_pd = paired(
        (("IS", "operating_income"), ("IS", "income_tax_expense"), ("IS", "pretax_income"))
    )
    roic_op = roic_values.get("operating_income")
    roic_tax = roic_values.get("income_tax_expense")
    roic_pretax = roic_values.get("pretax_income")
    tax_rate = None
    if roic_tax is not None and roic_pretax is not None and roic_pretax > 0:
        tax_rate = min(max(roic_tax / roic_pretax, 0.0), 0.5)
    if tax_rate is None:
        tax_rate = 0.21

    net_margin = None
    if (net_margin_values.get("revenue") not in (None, 0)
            and net_margin_values.get("net_income") is not None):
        net_margin = float(net_margin_values["net_income"]) / float(net_margin_values["revenue"])
    gross_margin = None
    if (gross_values.get("revenue") not in (None, 0)
            and gross_values.get("gross_profit") is not None):
        gross_margin = float(gross_values["gross_profit"]) / float(gross_values["revenue"])
    operating_margin = None
    if (op_margin_values.get("revenue") not in (None, 0)
            and op_margin_values.get("operating_income") is not None):
        operating_margin = float(op_margin_values["operating_income"]) / float(op_margin_values["revenue"])
    roe = None if avg_equity in (None, 0) or net_income is None else net_income / avg_equity
    debt_to_equity = None if total_debt is None or equity_latest in (None, 0) else total_debt / equity_latest
    interest_coverage = None
    if (coverage_values.get("operating_income") is not None
            and coverage_values.get("interest_expense") not in (None, 0)):
        interest_coverage = float(coverage_values["operating_income"]) / float(coverage_values["interest_expense"])

    invested_capital = None
    if total_debt is not None and equity_latest is not None and cash is not None:
        invested_capital = total_debt + equity_latest - cash
    roic = None
    if roic_op is not None and invested_capital not in (None, 0) and invested_capital > 0:
        roic = roic_op * (1 - tax_rate) / invested_capital

    # BDC / specialty-finance support metrics (emitted for BDC archetype only).
    nii_values, nii_method, nii_pd = paired(
        (("IS", "interest_income"), ("IS", "interest_expense"))
    )
    net_investment_income = None
    if (nii_values.get("interest_income") is not None
            and nii_values.get("interest_expense") is not None):
        net_investment_income = (
            float(nii_values["interest_income"]) - float(nii_values["interest_expense"])
        )
    shares_fact = (
        bs_fact("shares_outstanding") or bs_fact("ordinary_shares_number")
    )
    if shares_fact is None:
        annual_shares = [
            f for f in facts
            if f.statement_type == "IS" and f.line_item == "shares_diluted_wa"
            and f.period_type in ("Y", "Q") and f.value_usd is not None
        ]
        if annual_shares:
            shares_fact = max(annual_shares, key=lambda r: r.period_end_date)
    nav_per_share = None
    if (equity_latest is not None and equity_latest > 0
            and shares_fact is not None and float(shares_fact.value_usd or 0) > 0):
        nav_per_share = equity_latest / float(shares_fact.value_usd)
    portfolio_gains_losses, pgl_method, pgl_pd = single_meta("portfolio_gains_losses")
    bdc_leverage_ratio = (
        total_debt / equity_latest
        if total_debt is not None and equity_latest not in (None, 0) and equity_latest > 0
        else None
    )

    equity_period = equity_latest_date.isoformat() if equity_latest_date else (anchor.isoformat() if anchor else None)
    eps_cagr = _cagr_3y(facts, "eps_diluted")
    revenue_cagr = _cagr_3y(facts, "revenue")
    eps_annual_periods = annual_map("IS", "eps_diluted")
    revenue_annual_periods = annual_map("IS", "revenue")

    values = {
        "ttm_revenue": revenue,
        "ttm_operating_income": operating_income,
        "ttm_net_income": net_income,
        "ttm_eps_diluted": eps,
        "ttm_fcf": fcf,
        "roe": roe,
        "roic": roic,
        "gross_margin": gross_margin,
        "operating_margin": operating_margin,
        "net_margin": net_margin,
        "debt_to_equity": debt_to_equity,
        "interest_coverage": interest_coverage,
        "eps_cagr_3y": eps_cagr,
        "revenue_cagr_3y": revenue_cagr,
        "net_investment_income": net_investment_income,
        "nii": net_investment_income,
        "nav_per_share": nav_per_share,
        "portfolio_gains_losses": portfolio_gains_losses,
        "bdc_leverage_ratio": bdc_leverage_ratio,
    }
    metric_meta: dict[str, tuple[str | None, str | None]] = {
        "ttm_revenue": (revenue_method, revenue_pd),
        "ttm_operating_income": (operating_method, operating_pd),
        "ttm_net_income": (net_income_method, net_income_pd),
        "ttm_eps_diluted": (eps_method, eps_pd),
        "ttm_fcf": (fcf_method, fcf_pd),
        "roe": (net_income_method, net_income_pd),
        "roic": (roic_method, roic_pd),
        "gross_margin": (gross_method, gross_pd),
        "operating_margin": (op_margin_method, op_margin_pd),
        "net_margin": (net_margin_method, net_margin_pd),
        "debt_to_equity": ("POINT_IN_TIME", equity_period),
        "interest_coverage": (coverage_method, coverage_pd),
        "eps_cagr_3y": ("ANNUAL", max(eps_annual_periods) if eps_annual_periods else None),
        "revenue_cagr_3y": ("ANNUAL", max(revenue_annual_periods) if revenue_annual_periods else None),
        "net_investment_income": (nii_method, nii_pd),
        "nii": (nii_method, nii_pd),
        "nav_per_share": (
            "POINT_IN_TIME",
            shares_fact.period_end_date.isoformat()
            if shares_fact is not None and shares_fact.statement_type == "BS"
            else equity_period,
        ),
        "portfolio_gains_losses": (pgl_method, pgl_pd),
        "bdc_leverage_ratio": ("POINT_IN_TIME", equity_period),
    }

    inputs_common = {
        "engine": ENGINE_VERSION,
        "currency_basis": "USD for aggregates/per-share (I-1); CAGR in local currency",
        "archetype": effective_model,
        "is_bdc": effective_model == "bdc",
        "equity_latest": equity_latest,
        "equity_latest_date": equity_latest_date.isoformat() if equity_latest_date else None,
        "equity_prior": equity_prior,
        "equity_prior_date": equity_prior_date.isoformat() if equity_prior_date else None,
        "total_debt": total_debt,
        "cash": cash,
        "tax_rate": tax_rate,
        "debt_components": debt_components_payload,
        "debt_component_flags": debt_component_flags,
        "cash_component_flags": cash_component_flags,
    }
    active_remarks = {
        str(getattr(f, "remark", "") or "").strip()
        for f in facts
        if str(getattr(f, "status", "ACTIVE") or "ACTIVE").upper() != "SUPERSEDED"
        and str(getattr(f, "source", "") or "").upper() == "YAHOO_Q"
        and str(getattr(f, "remark", "") or "").strip()
    }
    ttm_remark = None
    if ADR_REMARK_HYBRID in active_remarks:
        ttm_remark = ADR_REMARK_HYBRID
    elif ADR_REMARK_YAHOO in active_remarks:
        ttm_remark = ADR_REMARK_YAHOO
    elif active_remarks:
        ttm_remark = sorted(active_remarks)[0]
    if ttm_remark:
        inputs_common["remark"] = ttm_remark

    emitted_names = list(METRIC_NAMES)
    if effective_model == "bdc":
        emitted_names.extend(BDC_METRIC_NAMES)
    rows = []
    for name in emitted_names:
        value = values.get(name)
        method, period_end = metric_meta.get(name, (ttm_method, anchor.isoformat()))
        period_end = period_end or (anchor.isoformat() if anchor else None)
        status, reason = _ttm_status(name, value, method, capital_model, effective_model)
        if status == "NA" or reason == "MODEL_NOT_MEANINGFUL":
            value = None
            values[name] = None
        payload = dict(inputs_common)
        payload["metric"] = name
        payload["value"] = value
        payload["ttm_method"] = method
        payload["ttm_period_end"] = period_end
        # Round 5.1 (Step 3): กำกับ fallback flags สำหรับอัตราส่วน (ไม่ใช่ ttm_*)
        # ที่ถอยไปใช้ FY_PROXY/non-strict TTM — ให้ UI/AI context แสดงคำเตือน
        # โดยไม่เปลี่ยน status/badge โดยตรง (JPM roe=OK ยังคงเดิม)
        if (not name.startswith("ttm_")) and method in ("FY_PROXY", "YTD"):
            payload["fallback_flags"] = ["FY_PROXY_FALLBACK"]
        if reason != "MODEL_NOT_MEANINGFUL" and (
            method == "FY_PROXY" or status in ("NA", "DEGRADED")
        ):
            try:
                from src.calc_engine import (
                    build_as_reported_fallback,
                    build_fallback_reason,
                )
                as_reported = build_as_reported_fallback(
                    facts, name, status=status,
                    ttm_method=method, ttm_period_end=period_end,
                )
                fallback_reason = build_fallback_reason(
                    name, status, reason, method, facts,
                    ttm_period_end=period_end,
                )
            except Exception:
                as_reported = None
                fallback_reason = None
            if as_reported:
                payload["as_reported"] = as_reported
                if as_reported.get("lag_tag"):
                    payload["lag_tag"] = as_reported["lag_tag"]
                if as_reported.get("fy_reference"):
                    payload["fy_reference"] = as_reported["fy_reference"]
                if as_reported.get("latest_audited_fy"):
                    payload["latest_audited_fy"] = as_reported["latest_audited_fy"]
                    if name == "ttm_eps_diluted":
                        payload["latest_audited_fy_eps"] = as_reported["latest_audited_fy"].get("value")
                        payload["latest_audited_fy_eps_tag"] = as_reported["latest_audited_fy"].get("tag")
                if as_reported.get("latest_reported_interim"):
                    payload["latest_reported_interim"] = as_reported["latest_reported_interim"]
            if fallback_reason:
                payload["fallback_code"] = fallback_reason.get("code")
                payload["fallback_reason"] = fallback_reason.get("reason")
                payload["fallback_advice"] = fallback_reason.get("advice")
                payload["fallback_message"] = fallback_reason.get("message")
                payload["fallback_line"] = fallback_reason.get("fallback_line")
                payload["fallback_missing_periods"] = fallback_reason.get("fallback_missing_periods") or []
                payload["fallback_available_periods"] = fallback_reason.get("fallback_available_periods")
                payload["fallback_required_periods"] = fallback_reason.get("fallback_required_periods")
                if isinstance(payload.get("as_reported"), dict):
                    as_rep_payload = payload.get("as_reported")
                    if isinstance(as_rep_payload, dict):
                        for _k in (
                            "fallback_code", "fallback_reason", "fallback_advice",
                            "fallback_message", "fallback_line", "fallback_missing_periods",
                            "fallback_available_periods", "fallback_required_periods",
                        ):
                            as_rep_payload[_k] = payload.get(_k)
        metric_date = period_end or anchor.isoformat()
        rows.append(
            {
                "ticker": ticker,
                "metric_name": name,
                "as_of_date": metric_date,
                "period_end_date": metric_date,
                "capital_model": capital_model,
                "metric_value": value,
                "status": status,
                "na_reason": reason,
                "inputs_json": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                "engine_version": ENGINE_VERSION,
            }
        )
    return rows, {
        "ttm_method": ttm_method,
        "ttm_period_end": anchor.isoformat() if anchor else None,
        "values": values,
        "metric_meta": metric_meta,
        "archetype": effective_model,
        "is_bdc": effective_model == "bdc",
    }


# ---------------------------------------------------------------------------
# Pipeline 1 — Registry & SEC EDGAR
# ---------------------------------------------------------------------------


SEC_ANNUAL_ACCESSION_FORMS = ("10-K", "20-F", "40-F")
SEC_QUARTERLY_ACCESSION_FORMS = ("10-Q", "6-K")


def _filing_accession_number(filing) -> str:
    value = (
        getattr(filing, "accession_no", None)
        or getattr(filing, "accession_number", None)
        or ""
    )
    return str(value or "").strip()


def fetch_latest_sec_filing_accessions(
    ticker: str,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> dict:
    """Fetch only EDGAR filing metadata (latest annual + quarterly accessions).

    Deliberately does NOT call filing.xbrl()/html()/text() so no heavy XBRL or
    HTML downloads occur during the Phase 1 up-to-date check.
    """
    ticker = str(ticker or "").strip().upper()
    if not ticker:
        return {"ok": False, "ticker": ticker, "error": "ticker is required",
                "latest_accessions": {}}
    local_conn = conn
    owns = False
    try:
        if local_conn is None:
            if db_path is not None:
                local_conn = sqlite3.connect(str(db_path))
                local_conn.row_factory = sqlite3.Row
            else:
                local_conn = get_connection()
            owns = True
        try:
            local_conn.row_factory = sqlite3.Row
        except Exception:
            pass
        row = local_conn.execute(
            "SELECT security_type FROM companies WHERE upper(ticker)=?",
            (ticker,),
        ).fetchone()
        security_type = str(
            (row["security_type"] if row is not None else "") or "US"
        ).strip().upper()
    except Exception:
        security_type = "US"
    finally:
        if owns and local_conn is not None:
            try:
                local_conn.close()
            except Exception:
                pass
    annual_form = ANNUAL_FORMS.get(security_type, "10-K")
    quarter_form = QUARTER_FORMS.get(security_type, "10-Q")
    latest: dict[str, str] = {}
    try:
        _ensure_identity()
        _count("edgar")
        edgar_company = EdgarCompany(ticker)
    except Exception as exc:
        return {
            "ok": False,
            "ticker": ticker,
            "security_type": security_type,
            "error": f"{type(exc).__name__}: {exc}",
            "latest_accessions": {},
        }
    annual_used = annual_form
    try:
        filings = _recent_filings(edgar_company, annual_form, 1)
        accession = _filing_accession_number(filings[0]) if filings else ""
        if accession:
            latest[annual_form] = accession
        else:
            for candidate in SEC_ANNUAL_ACCESSION_FORMS:
                if candidate == annual_form:
                    continue
                alt = _recent_filings(edgar_company, candidate, 1)
                alt_accession = _filing_accession_number(alt[0]) if alt else ""
                if alt_accession:
                    latest[candidate] = alt_accession
                    annual_used = candidate
                    break
        quarter_filings = _recent_filings(edgar_company, quarter_form, 1)
        quarter_accession = (
            _filing_accession_number(quarter_filings[0]) if quarter_filings else ""
        )
        if quarter_accession:
            latest[quarter_form] = quarter_accession
        else:
            for candidate in SEC_QUARTERLY_ACCESSION_FORMS:
                if candidate == quarter_form:
                    continue
                alt = _recent_filings(edgar_company, candidate, 1)
                alt_accession = _filing_accession_number(alt[0]) if alt else ""
                if alt_accession:
                    latest[candidate] = alt_accession
                    break
    except Exception as exc:
        return {
            "ok": False,
            "ticker": ticker,
            "security_type": security_type,
            "error": f"{type(exc).__name__}: {exc}",
            "latest_accessions": latest,
        }
    return {
        "ok": True,
        "ticker": ticker,
        "security_type": security_type,
        "annual_form": annual_used,
        "quarterly_form": quarter_form,
        "latest_accessions": latest,
    }


def check_sec_accessions_up_to_date(
    ticker: str,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> dict:
    """Compare latest EDGAR metadata accessions with complete SQLite filings.

    Returns ``up_to_date=True`` only when company ``sec_sync_status`` is
    ``complete`` and every latest EDGAR accession_number already exists in
    ``sec_filings``. Performs no SQLite writes.
    """
    ticker = str(ticker or "").strip().upper()
    local_conn = conn
    owns = False
    try:
        if local_conn is None:
            if db_path is not None:
                local_conn = sqlite3.connect(str(db_path))
            else:
                local_conn = get_connection()
            local_conn.row_factory = sqlite3.Row
            owns = True
        try:
            local_conn.row_factory = sqlite3.Row
        except Exception:
            pass
        row = local_conn.execute(
            "SELECT ticker, sec_sync_status FROM companies WHERE upper(ticker)=?",
            (ticker,),
        ).fetchone()
        if row is None:
            return {
                "ticker": ticker, "up_to_date": False,
                "reason": "company_not_found", "sec_sync_status": None,
                "latest_accessions": {}, "missing": {},
                "existing_accessions": [],
            }
        sync_status = str(row["sec_sync_status"] or "").strip()
        existing_rows = local_conn.execute(
            "SELECT accession_number FROM sec_filings"
            " WHERE upper(ticker)=? AND accession_number IS NOT NULL",
            (ticker,),
        ).fetchall()
        existing = {
            str(r["accession_number"] or "").strip()
            for r in existing_rows
            if str(r["accession_number"] or "").strip()
        }
        if sync_status != "complete":
            return {
                "ticker": ticker, "up_to_date": False,
                "reason": "sec_sync_status_not_complete",
                "sec_sync_status": sync_status,
                "latest_accessions": {}, "missing": {},
                "existing_accessions": sorted(existing),
            }
        meta = fetch_latest_sec_filing_accessions(
            ticker, conn=local_conn, db_path=db_path
        )
        if not meta.get("ok"):
            return {
                "ticker": ticker, "up_to_date": False,
                "reason": "sec_metadata_fetch_failed",
                "sec_sync_status": sync_status,
                "error": meta.get("error"),
                "latest_accessions": meta.get("latest_accessions") or {},
                "missing": {}, "existing_accessions": sorted(existing),
            }
        latest = {
            str(form): str(acc)
            for form, acc in (meta.get("latest_accessions") or {}).items()
            if str(acc or "").strip()
        }
        missing = {
            form: acc for form, acc in latest.items()
            if acc not in existing
        }
        up_to_date = bool(latest) and not missing
        return {
            "ticker": ticker,
            "up_to_date": up_to_date,
            "reason": (
                "all_latest_accessions_present" if up_to_date
                else ("newer_accession_found" if missing else "no_edgar_filings")
            ),
            "sec_sync_status": sync_status,
            "annual_form": meta.get("annual_form"),
            "quarterly_form": meta.get("quarterly_form"),
            "latest_accessions": latest,
            "missing": missing,
            "existing_accessions": sorted(existing),
        }
    except Exception as exc:
        return {
            "ticker": ticker, "up_to_date": False,
            "reason": "sec_check_error",
            "error": f"{type(exc).__name__}: {exc}",
            "latest_accessions": {}, "missing": {},
            "existing_accessions": [],
        }
    finally:
        if owns and local_conn is not None:
            try:
                local_conn.close()
            except Exception:
                pass


check_sec_filing_accessions_up_to_date = check_sec_accessions_up_to_date


def pipeline_registry_sec(ticker: str, force_refresh: bool = False) -> dict:
    ticker = ticker.upper()
    init_db()
    started = api_calls()
    stats = {
        "pipeline": "registry_sec",
        "ticker": ticker,
        "gate": None,
        "filings": 0,
        "facts": 0,
        "canonical_rows": 0,
        "metrics": 0,
        "segments": 0,
        "auto_products": None,
        "auto_kpis": None,
        "product_summary": None,
        "explicit_zeros": 0,
        "errors": [],
        "api": {},
    }

    conn = get_connection()
    try:
        verify_schema_contract(conn)
        existing = conn.execute("SELECT * FROM companies WHERE ticker=?", (ticker,)).fetchone()
    finally:
        conn.close()

    already = bool(existing and existing["sec_sync_status"] == "complete")
    if already and not force_refresh:
        stats["gate"] = "ALREADY"
        stats["api"] = api_calls()
        return stats
    stats["gate"] = "FORCE_REFRESH" if already else "NEW"

    try:
        reg = _register_ticker(ticker)
    except Exception as exc:
        stats["errors"].append(f"registry: {type(exc).__name__}: {exc}"[:300])
        stats["api"] = api_calls()
        return stats

    try:
        company_info = reg.get("_yf_info") or _yf_info(ticker)
        stats["logo"] = _download_logo(
            ticker, company_info.get("website"), force=force_refresh
        )
    except Exception:
        stats["logo"] = None

    canonical_company = CanonicalCompany(
        ticker=ticker,
        reporting_currency=reg["reporting_currency"],
        security_type=reg["security_type"],
        adr_ratio=reg["adr_ratio"],
        capital_model=reg["capital_model"],
        fiscal_year_end=reg["fiscal_year_end"],
        accounting_standard=reg["accounting_standard"],
    )

    annual_form = ANNUAL_FORMS[reg["security_type"]]
    quarter_form = QUARTER_FORMS[reg["security_type"]]
    if reg["security_type"] == "ADR":
        available_forms = {
            str(form).upper().split("/")[0]
            for form in (reg.get("_sec_forms") or set())
        }
        adr_annual_forms = tuple(
            form for form in ("20-F", "40-F") if form in available_forms
        ) or ("20-F", "40-F")
    else:
        adr_annual_forms = (annual_form,)

    filing_results: list[_FilingFacts] = []
    local_index = 1
    active_reporting_currency = reg["reporting_currency"]
    currency_changed = False
    quarter_limit = MAX_SIXK_FILINGS if quarter_form == "6-K" else MAX_QUARTERLY_FILINGS
    filing_specs = [(form, MAX_ANNUAL_FILINGS, True) for form in adr_annual_forms]
    filing_specs.append((quarter_form, quarter_limit, True))
    for form, limit, parse in filing_specs:
        for filing in _recent_filings(reg["edgar_company"], form, limit):
            result = _extract_filing_facts(
                filing, active_reporting_currency, local_index, parse=parse, ticker=ticker,
                debt_additive_allowed=(
                    str(reg.get("capital_model") or "") != "bank"
                    and not _is_bdc_reg(reg.get("sic_code"), reg.get("sic_description"))
                ),
            )
            if (
                result.detected_currency
                and result.detected_currency != active_reporting_currency
            ):
                active_reporting_currency = result.detected_currency
                reg["reporting_currency"] = active_reporting_currency
                reg["currency_source"] = "xbrl"
                currency_changed = True
            filing_results.append(result)
            local_index += 1
            time.sleep(SEC_DOC_DELAY_SECONDS)

    if reg["security_type"] == "ADR" and quarter_form == "6-K":
        pass  # 6-K ถูกบันทึกในลูปหลักแล้ว (parse=False → skipped ตาม G4)

    raw_facts: list[RawFact] = []
    segment_rows: list[dict] = []
    segment_candidates: list[tuple[tuple[str, str], dict]] = []
    for result in filing_results:
        raw_facts.extend(result.raw_facts)
        for segment_row in result.segment_rows:
            segment_candidates.append((
                (str(result.filed_date or ""), str(result.accession or "")),
                segment_row,
            ))
        if result.status == "failed":
            stats["errors"].append(f"{result.accession}: {result.error}")
    # Period deduplication for dimensional rows: latest filing wins, with
    # non-null older values retained when the newest filing omits a metric.
    deduped_segments: dict[tuple, dict] = {}
    for _filing_key, segment_row in sorted(
        segment_candidates, key=lambda item: item[0]
    ):
        row_key = (
            str(segment_row.get("ticker") or "").upper(),
            segment_row.get("fiscal_year"),
            str(segment_row.get("period_end") or ""),
            str(segment_row.get("period_type") or ""),
            str(segment_row.get("dimension_type") or ""),
            str(segment_row.get("segment_name") or ""),
        )
        existing = deduped_segments.get(row_key)
        if existing is None:
            deduped_segments[row_key] = dict(segment_row)
            continue
        for field in ("revenue", "cost_of_revenue", "operating_income", "segment_da"):
            if segment_row.get(field) is not None:
                existing[field] = segment_row[field]
        # Do not let a later filing that only supplied D&A / cost facts
        # overwrite the provenance tag of a revenue value kept from an
        # earlier filing; revenue provenance always wins.
        incoming_has_revenue = segment_row.get("revenue") is not None
        if incoming_has_revenue or existing.get("revenue") is None:
            if segment_row.get("source_tag"):
                existing["source_tag"] = segment_row["source_tag"]
        if segment_row.get("fiscal_year") is not None:
            existing["fiscal_year"] = segment_row["fiscal_year"]
    segment_rows = list(deduped_segments.values())

    # ------------------------------------------------------------------
    # Autonomous ADR ratio inference from real fundamentals + Yahoo ADS
    # shares (manual registry always wins; assumed_1_1 only as last resort).
    # ------------------------------------------------------------------
    ratio_changed = False
    if reg["security_type"] == "ADR" and reg.get("adr_ratio_source") != "manual":
        inferred_ratio, inferred_source = infer_adr_ratio_from_fundamentals(
            raw_facts, company_info
        )
        if inferred_ratio is not None:
            if abs(float(reg.get("adr_ratio") or 1.0) - inferred_ratio) > 1e-9:
                ratio_changed = True
            reg["adr_ratio"] = inferred_ratio
            # companies.adr_ratio_source CHECK allows manual|assumed_1_1;
            # persist inferred values through the schema-compatible non-default
            # label while retaining the detailed source privately for stats.
            reg["_adr_ratio_inferred_source"] = inferred_source or "inferred"
            reg["adr_ratio_source"] = "manual"
    else:
        inferred_ratio = None

    # Taxonomy-driven accounting standard: actual XBRL namespaces win; the
    # static registry is fallback only. Rebuild the canonical company when the
    # inferred framework differs from the registry default (needed for IFRS 16
    # lease rules and canonical accounting_standard provenance).
    inferred_standard = accounting_standard_for(
        ticker, reg["security_type"],
        [fact.source_taxonomy for fact in raw_facts
         if fact.source_taxonomy in ("us-gaap", "ifrs-full")],
    )
    standard_changed = inferred_standard != reg.get("accounting_standard")
    if standard_changed:
        reg["accounting_standard"] = inferred_standard
    if currency_changed or standard_changed or ratio_changed:
        canonical_company = CanonicalCompany(
            ticker=ticker,
            reporting_currency=reg["reporting_currency"],
            security_type=reg["security_type"],
            adr_ratio=reg["adr_ratio"],
            capital_model=reg["capital_model"],
            fiscal_year_end=reg["fiscal_year_end"],
            accounting_standard=reg.get("accounting_standard") or "US_GAAP",
        )

    fx_rates, fx_missing = _build_fx_rates(raw_facts)
    if fx_missing:
        stats["errors"].append(f"FX missing for {len(fx_missing)} periods (facts rejected)")

    canonical_result = canonicalize(canonical_company, raw_facts, fx_rates)
    # R5.4 — explicit zero: เขียน short/long = 0 เมื่อ BS งวดล่าสุดไม่มี
    # concept หนี้เลย (guards ภายใน; bank/BDC ข้ามอัตโนมัติ)
    zero_facts = _explicit_zero_debt_facts(
        reg["capital_model"], canonical_company, raw_facts, canonical_result.facts,
        [result.debt_scan for result in filing_results],
        sic_code=reg.get("sic_code"), sic_description=reg.get("sic_description"),
    )
    metrics, debug = compute_fundamental_metrics(ticker, reg["capital_model"], canonical_result.facts)

    canonical_by_filing: dict[int, list] = {}
    for fact in canonical_result.facts:
        canonical_by_filing.setdefault(fact.filing_id, []).append(fact)
    for result_index, result in enumerate(filing_results, start=1):
        duration, fiscal_year, fiscal_period = _filing_metadata_from_facts(
            canonical_by_filing.get(result_index, []),
            result.form_type, result.period_end,
        )
        if duration is not None:
            result.duration_days = duration
        if fiscal_year is not None:
            result.fiscal_year = fiscal_year
        if fiscal_period is not None:
            result.fiscal_period = fiscal_period

    if canonical_result.rejected:
        stats["errors"].append(f"canonical rejected {len(canonical_result.rejected)} rows")

    accession_to_local: dict[str, int] = {}
    for index, result in enumerate(filing_results, start=1):
        accession_to_local[result.accession] = index

    conn = get_connection()
    try:
        verify_schema_contract(conn)
        conn.execute("BEGIN IMMEDIATE")
        _upsert_company(conn, reg, "complete" if canonical_result.facts else "partial")

        local_to_filing_id: dict[int, int] = {}
        for result in filing_results:
            filing_id = _upsert_filing(conn, ticker, result)
            if filing_id is None:
                stats.setdefault("warnings", []).append(
                    f"skipped unsupported form_type={result.form_type!r} "
                    f"accession={result.accession}"
                )
                continue
            local_to_filing_id[accession_to_local[result.accession]] = filing_id

        # ล้าง facts เดิมที่มาจาก 6-K ก่อนเขียนใหม่ เพื่อไม่ให้ค่ายอดสะสม Q4 ค้าง
        # (exclude synthetic Yahoo quarterly fallback rows; they are managed by
        # auto_sync_adr and must survive a SEC force-refresh.)
        conn.execute(
            "DELETE FROM canonical_financials WHERE ticker=? AND filing_id IN"
            " (SELECT filing_id FROM sec_filings WHERE ticker=? AND form_type='6-K'"
            "  AND accession_number NOT LIKE 'YAHOO_Q:%')",
            (ticker, ticker),
        )

        delete_revenue_segments_for_ticker(conn, ticker)
        for segment in segment_rows:
            upsert_revenue_segment(conn, segment)

        for fact in canonical_result.facts:
            if fact.filing_id not in local_to_filing_id:
                continue
            row = fact.as_row()
            row["filing_id"] = local_to_filing_id[fact.filing_id]
            _upsert_canonical(conn, row)

        # R5.4 — เขียนแถว explicit zero (เฉพาะงวดที่ยังไม่มีแถวจริงใน DB)
        zero_inserted = 0
        for zf in zero_facts:
            exists = conn.execute(
                "SELECT 1 FROM canonical_financials WHERE ticker=? AND"
                " statement_type='BS' AND line_item=? AND period_type='I'"
                " AND period_end_date=?",
                (ticker, zf.line_item, zf.period_end_date.isoformat()),
            ).fetchone()
            if exists:
                continue
            zrow = zf.as_row()
            zrow["filing_id"] = local_to_filing_id.get(zf.filing_id)
            if zrow["filing_id"] is None:
                continue
            if _upsert_canonical(conn, zrow):
                zero_inserted += 1
        stats["explicit_zeros"] = zero_inserted

        # Keep historical rows' provenance framework in sync with the
        # taxonomy-inferred accounting standard for the whole ticker.
        conn.execute(
            "UPDATE canonical_financials SET accounting_standard=? WHERE ticker=?",
            (reg["accounting_standard"], ticker),
        )

        for metric in metrics:
            _upsert_metric(conn, metric)

        if reg.get("security_type") == "ADR":
            try:
                adr_recomputed = recompute_adr_metrics(conn, ticker)
                if adr_recomputed.get("ok"):
                    metrics_count = adr_recomputed.get("metrics", len(metrics))
                    debug = adr_recomputed.get("debug") or debug
                else:
                    metrics_count = len(metrics)
            except Exception:
                metrics_count = len(metrics)
        else:
            metrics_count = len(metrics)

        conn.commit()
        stats["filings"] = len(filing_results)
        stats["facts"] = len(raw_facts)
        stats["canonical_rows"] = len(canonical_result.facts)
        stats["metrics"] = metrics_count
        stats["segments"] = len(segment_rows)
        stats["ttm_method"] = debug.get("ttm_method")
        stats["accounting_standard"] = reg.get("accounting_standard")
    except Exception as exc:
        conn.rollback()
        stats["errors"].append(f"write: {type(exc).__name__}: {exc}"[:300])
        try:
            conn.execute("BEGIN IMMEDIATE")
            _upsert_company(conn, reg, "failed")
            conn.commit()
        except Exception:
            pass
        raise
    finally:
        conn.close()
        stats["api"] = api_calls()

    try:
        stats["auto_products"] = auto_populate_product_showcase(ticker)
    except Exception as exc:
        stats["errors"].append(f"auto_products: {type(exc).__name__}: {exc}"[:300])
    try:
        stats["auto_kpis"] = auto_populate_segment_kpis(ticker)
    except Exception as exc:
        stats["errors"].append(f"auto_kpis: {type(exc).__name__}: {exc}"[:300])
    if not product_summary.ingest_summaries_deferred():
        try:
            stats["product_summary"] = product_summary.generate_product_description(
                ticker,
                force=(stats.get("gate") == "FORCE_REFRESH"),
            )
        except Exception as exc:
            stats["product_summary"] = {
                "ok": False, "error": f"{type(exc).__name__}: {exc}",
            }
            stats["errors"].append(
                f"product_summary: {type(exc).__name__}: {exc}"[:300]
            )
    return stats


# ---------------------------------------------------------------------------
# Pipeline 2 — Macro
# ---------------------------------------------------------------------------


def _yf_last_close(symbol: str) -> tuple[date | None, float | None]:
    try:
        _count("yfinance")
        hist = _with_retry(
            f"history {symbol}",
            lambda: yf.Ticker(symbol).history(
                period="7d", timeout=HTTP_TIMEOUT_SECONDS, auto_adjust=False
            ),
        )
    except Exception:
        return None, None
    if hist is None or len(hist) == 0 or "Close" not in hist:
        return None, None
    closes = hist["Close"].dropna()
    if len(closes) == 0:
        return None, None
    return _as_date(closes.index[-1]), float(closes.iloc[-1])


def _fred_latest(series: str) -> tuple[date | None, float | None]:
    try:
        _count("fred")

        def _fetch():
            response = requests.get(
                f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}",
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return response

        response = _with_retry(f"fred {series}", _fetch)
    except Exception:
        return None, None
    rows = [line.strip().split(",") for line in response.text.splitlines()[1:] if line.strip()]
    for row in reversed(rows):
        if len(row) >= 2 and row[1] not in ("", "."):
            try:
                return date.fromisoformat(row[0]), float(row[1])
            except ValueError:
                continue
    return None, None


def _cnn_fear_greed_observation_date(payload) -> date | None:
    """Parse the actual CNN observation date from the live payload."""
    if not isinstance(payload, dict):
        return None
    fear = payload.get("fear_and_greed") or {}
    candidates = [
        fear.get("timestamp") if isinstance(fear, dict) else None,
        fear.get("last_updated") if isinstance(fear, dict) else None,
        fear.get("date") if isinstance(fear, dict) else None,
        payload.get("timestamp"),
        payload.get("last_updated"),
    ]
    for raw in candidates:
        if raw is None:
            continue
        if isinstance(raw, (int, float)) or (
            isinstance(raw, str) and raw.strip().replace(".", "", 1).isdigit()
        ):
            try:
                stamp = float(raw)
                if abs(stamp) > 1e11:
                    stamp /= 1000.0
                return datetime.fromtimestamp(stamp, timezone.utc).date()
            except (TypeError, ValueError, OSError):
                pass
            continue
        if isinstance(raw, str):
            text = raw.strip()
            if not text:
                continue
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
                if parsed.tzinfo is not None:
                    parsed = parsed.astimezone(timezone.utc)
                return parsed.date()
            except ValueError:
                pass
            try:
                return date.fromisoformat(text[:10])
            except ValueError:
                pass
    history = payload.get("fear_and_greed_historical") or {}
    data = history.get("data") if isinstance(history, dict) else None
    if isinstance(data, list):
        for item in reversed(data):
            if not isinstance(item, dict):
                continue
            raw = item.get("x")
            try:
                stamp = float(raw)
                if abs(stamp) > 1e11:
                    stamp /= 1000.0
                return datetime.fromtimestamp(stamp, timezone.utc).date()
            except (TypeError, ValueError, OSError):
                continue
    return None


def _fear_greed() -> tuple[date | None, float | None]:
    try:
        _count("fear_greed")
        response = _with_retry(
            "fear_greed",
            lambda: requests.get(
                "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
                timeout=HTTP_TIMEOUT_SECONDS,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/124.0 Safari/537.36"
                    ),
                    "Referer": "https://edition.cnn.com/markets/fear-and-greed",
                    "Accept": "application/json",
                },
            ),
        )
        if response.status_code != 200:
            return None, None
        payload = response.json()
        score = (payload.get("fear_and_greed") or {}).get("score")
        observation_date = _cnn_fear_greed_observation_date(payload)
        return (
            observation_date,
            float(score) if score is not None else None,
        )
    except Exception:
        return None, None


def _yf_history(symbol: str, period: str = "1y") -> list[tuple[date, float]]:
    try:
        _count("yfinance")
        hist = _with_retry(
            f"history {symbol}",
            lambda: yf.Ticker(symbol).history(
                period=period, interval="1d", timeout=HTTP_TIMEOUT_SECONDS, auto_adjust=False
            ),
        )
    except Exception:
        return []
    if hist is None or len(hist) == 0 or "Close" not in hist:
        return []
    points: dict[date, float] = {}
    for stamp, value in hist["Close"].dropna().items():
        day = _as_date(stamp)
        if day is not None:
            points[day] = float(value)
    return sorted(points.items())


def _yf_ohlc_history(symbol: str, period: str = "1y") -> list[dict]:
    try:
        _count("yfinance")
        hist = _with_retry(
            f"ohlc {symbol}",
            lambda: yf.Ticker(symbol).history(
                period=period, interval="1d", timeout=HTTP_TIMEOUT_SECONDS, auto_adjust=False
            ),
        )
    except Exception:
        return []
    if hist is None or len(hist) == 0:
        return []
    required = {"Open", "High", "Low", "Close"}
    if not required <= set(hist.columns):
        return []
    rows: list[dict] = []
    for stamp, values in hist.iterrows():
        day = _as_date(stamp)
        try:
            open_ = float(values["Open"])
            high = float(values["High"])
            low = float(values["Low"])
            close = float(values["Close"])
        except (TypeError, ValueError):
            continue
        if day is None or any(math.isnan(item) for item in (open_, high, low, close)):
            continue
        rows.append(
            {"observation_date": day.isoformat(), "open": open_, "high": high,
             "low": low, "close": close}
        )
    return rows


def _ohlc_from_closes(points: list[tuple[date, float]], source: str) -> list[dict]:
    rows: list[dict] = []
    previous: float | None = None
    for day, close in points:
        open_ = previous if previous is not None else close
        rows.append(
            {
                "observation_date": day.isoformat(),
                "open": open_,
                "high": max(open_, close),
                "low": min(open_, close),
                "close": close,
                "source": source,
            }
        )
        previous = close
    return rows


def _fred_history(series: str, days: int = 365) -> list[tuple[date, float]]:
    try:
        _count("fred")

        def _fetch():
            response = requests.get(
                f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}",
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return response

        response = _with_retry(f"fred {series}", _fetch)
    except Exception:
        return []
    cutoff = date.today() - timedelta(days=days)
    points: dict[date, float] = {}
    for line in response.text.splitlines()[1:]:
        row = [part.strip() for part in line.split(",")]
        if len(row) < 2 or row[1] in ("", "."):
            continue
        try:
            day = date.fromisoformat(row[0])
            value = float(row[1])
        except ValueError:
            continue
        if day >= cutoff:
            points[day] = value
    return sorted(points.items())


def _fear_greed_history(days: int = 365) -> list[tuple[date, float]]:
    try:
        _count("fear_greed")
        response = _with_retry(
            "fear_greed_history",
            lambda: requests.get(
                "https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
                timeout=HTTP_TIMEOUT_SECONDS,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
                    ),
                    "Referer": "https://edition.cnn.com/",
                    "Accept": "application/json",
                },
            ),
        )
        if response.status_code != 200:
            return []
        payload = response.json()
    except Exception:
        return []

    cutoff = date.today() - timedelta(days=days)
    points: dict[date, float] = {}
    history = payload.get("fear_and_greed_historical") or {}
    for item in history.get("data") or []:
        try:
            stamp = float(item.get("x"))
            value = float(item.get("y"))
            day = datetime.fromtimestamp(stamp / 1000.0, timezone.utc).date()
        except (TypeError, ValueError, OSError):
            continue
        if day >= cutoff:
            points[day] = value

    latest = payload.get("fear_and_greed") or {}
    try:
        latest_value = float(latest.get("score"))
        latest_stamp = float(latest.get("timestamp"))
        latest_day = datetime.fromtimestamp(latest_stamp / 1000.0, timezone.utc).date()
        if latest_day >= cutoff:
            points[latest_day] = latest_value
    except (TypeError, ValueError, OSError):
        pass
    return sorted(points.items())


def backfill_macro_history(period: str = "1y", db_path: str | Path | None = None) -> dict:
    """Backfill macro_rates รายวัน 1 ปีแบบ UPSERT (ไม่ลบข้อมูลเดิม)"""
    init_db(db_path)
    stats = {
        "pipeline": "macro_backfill",
        "period": period,
        "rows": 0,
        "ohlc_rows": 0,
        "series": {},
        "missing": [],
        "api": {},
        "errors": [],
    }
    observations: list[dict] = []
    ohlc_observations: list[dict] = []

    def add(series: str, day: date | None, value: float | None,
            unit: str, source: str) -> None:
        if day is None or value is None:
            return
        observations.append(
            {
                "series_code": series,
                "observation_date": day.isoformat(),
                "value": float(value),
                "unit": unit,
                "source": source,
            }
        )

    def add_ohlc(series: str, rows: list[dict], source: str) -> None:
        for row in rows:
            ohlc_observations.append(
                {
                    "series_code": series,
                    "observation_date": row["observation_date"],
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "source": source,
                }
            )

    for symbol, series, unit in (
        ("^TNX", "DGS10", "percent"),
        ("^IXIC", "IXIC", "index"),
        ("^GSPC", "GSPC", "index"),
        ("GC=F", "GOLD", "usd_per_oz"),
        ("BTC-USD", "BTC", "usd"),
    ):
        rows = _yf_ohlc_history(symbol, period)
        if not rows:
            stats["missing"].append(series)
        source = f"yfinance:{symbol}"
        for row in rows:
            add(series, date.fromisoformat(row["observation_date"]),
                row["close"], unit, source)
        add_ohlc(series, rows, source)

    vix_rows = _yf_ohlc_history("^VIX", period)
    vix_source = "yfinance:^VIX"
    if not vix_rows:
        vix_points = _fred_history("VIXCLS")
        vix_rows = _ohlc_from_closes(vix_points, "FRED:VIXCLS")
        vix_source = "FRED:VIXCLS"
    if not vix_rows:
        stats["missing"].append("VIX")
    for row in vix_rows:
        add("VIX", date.fromisoformat(row["observation_date"]),
            row["close"], "index", vix_source)

    fred_points = _fred_history("DAAA")
    fred_source = "FRED:DAAA"
    if not fred_points:
        fred_points = _fred_history("BAMLC0A0CMEY")
        fred_source = "FRED:BAMLC0A0CMEY"
    if not fred_points:
        stats["missing"].append("AAA")
    for day, value in fred_points:
        add("AAA", day, value, "percent", fred_source)
    add_ohlc("AAA", _ohlc_from_closes(fred_points, fred_source), fred_source)

    fear_points = _fear_greed_history()
    fear_source = "cnn:fear_greed"
    if not fear_points:
        stats["missing"].append("FEAR_GREED")
    for day, value in fear_points:
        add("FEAR_GREED", day, value, "index", fear_source)

    unique: dict[tuple[str, str], dict] = {}
    for row in observations:
        unique[(row["series_code"], row["observation_date"])] = row
    ohlc_unique: dict[tuple[str, str], dict] = {}
    for row in ohlc_observations:
        ohlc_unique[(row["series_code"], row["observation_date"])] = row

    conn = get_connection(db_path)
    try:
        verify_schema_contract(conn)
        conn.execute("BEGIN IMMEDIATE")
        # OHLC ใช้เฉพาะ 6 สินทรัพย์หลัก; VIX/F&G ใช้ macro_rates สำหรับ gauge
        conn.execute("DELETE FROM macro_ohlc WHERE series_code IN ('VIX','FEAR_GREED')")
        for row in unique.values():
            columns = list(MACRO_COLUMNS)
            placeholders = ",".join("?" for _ in columns)
            conn.execute(
                f"""
                INSERT INTO macro_rates ({",".join(columns)})
                VALUES ({placeholders})
                ON CONFLICT(series_code, observation_date) DO UPDATE SET
                    value=excluded.value, unit=excluded.unit, source=excluded.source,
                    fetched_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
                """,
                [row[c] for c in columns],
            )
        for row in ohlc_unique.values():
            columns = list(MACRO_OHLC_COLUMNS)
            placeholders = ",".join("?" for _ in columns)
            conn.execute(
                f"""
                INSERT INTO macro_ohlc ({",".join(columns)})
                VALUES ({placeholders})
                ON CONFLICT(series_code, observation_date) DO UPDATE SET
                    open=excluded.open, high=excluded.high, low=excluded.low,
                    close=excluded.close, source=excluded.source,
                    fetched_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
                """,
                [row[c] for c in columns],
            )
        conn.commit()
        stats["rows"] = len(unique)
        stats["ohlc_rows"] = len(ohlc_unique)
    except Exception as exc:
        conn.rollback()
        stats["errors"].append(f"write: {type(exc).__name__}: {exc}"[:300])
    finally:
        conn.close()

    for row in unique.values():
        bucket = stats["series"].setdefault(
            row["series_code"], {"rows": 0, "min": row["observation_date"], "max": row["observation_date"]}
        )
        bucket["rows"] += 1
        bucket["min"] = min(bucket["min"], row["observation_date"])
        bucket["max"] = max(bucket["max"], row["observation_date"])
    stats["api"] = api_calls()
    return stats


def macro_cache_fresh(conn: sqlite3.Connection, ttl_days: int = MACRO_TTL_DAYS) -> bool:
    rows = conn.execute(
        "SELECT series_code, MAX(fetched_at) AS latest FROM macro_rates GROUP BY series_code"
    ).fetchall()
    latest = {row["series_code"]: row["latest"] for row in rows}
    now = _today_utc()
    for series in MACRO_CORE_SERIES:
        stamp = latest.get(series)
        if not stamp:
            return False
        try:
            fetched = datetime.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
        except ValueError:
            return False
        if now - fetched > timedelta(days=ttl_days):
            return False
    return True


def pipeline_macro() -> dict:
    init_db()
    stats = {"pipeline": "macro", "cache": None, "rows": 0, "missing": [], "api": {}}
    conn = get_connection()
    try:
        verify_schema_contract(conn)
        if macro_cache_fresh(conn):
            stats["cache"] = "HIT (0 API calls)"
            stats["api"] = api_calls()
            return stats
        stats["cache"] = "MISS"
    finally:
        conn.close()

    observations: list[dict] = []

    as_of, value = _yf_last_close("^TNX")
    if value is not None:
        observations.append({"series_code": "DGS10", "observation_date": (as_of or date.today()).isoformat(),
                             "value": value, "unit": "percent", "source": "yfinance:^TNX"})

    as_of, value = _fred_latest("DAAA")
    if value is None:
        as_of, value = _fred_latest("AAA")
    if value is not None:
        observations.append({"series_code": "AAA", "observation_date": (as_of or date.today()).isoformat(),
                             "value": value, "unit": "percent", "source": "FRED:DAAA"})
    else:
        stats["missing"].append("AAA")

    for series, symbol_name, unit in (("IXIC", "^IXIC", "index"), ("GSPC", "^GSPC", "index"),
                                     ("GOLD", "GC=F", "usd_per_oz"), ("BTC", "BTC-USD", "usd")):
        as_of, value = _yf_last_close(symbol_name)
        if value is not None:
            observations.append({"series_code": series,
                                 "observation_date": (as_of or date.today()).isoformat(),
                                 "value": value, "unit": unit, "source": f"yfinance:{symbol_name}"})
        else:
            stats["missing"].append(series)

    as_of, value = _yf_last_close("^VIX")
    vix_source = "yfinance:^VIX"
    if value is None:
        as_of, value = _fred_latest("VIXCLS")
        vix_source = "FRED:VIXCLS"
    if value is not None:
        observations.append({"series_code": "VIX",
                             "observation_date": (as_of or date.today()).isoformat(),
                             "value": value, "unit": "index", "source": vix_source})
    else:
        stats["missing"].append("VIX")

    as_of, value = _fear_greed()
    if value is not None:
        observations.append({"series_code": "FEAR_GREED", "observation_date": (as_of or date.today()).isoformat(),
                             "value": value, "unit": "index", "source": "cnn:fear_greed"})
    else:
        stats["missing"].append("FEAR_GREED")

    conn = get_connection()
    try:
        verify_schema_contract(conn)
        conn.execute("BEGIN IMMEDIATE")
        for row in observations:
            columns = list(MACRO_COLUMNS)
            placeholders = ",".join("?" for _ in columns)
            conn.execute(
                f"""
                INSERT INTO macro_rates ({",".join(columns)})
                VALUES ({placeholders})
                ON CONFLICT(series_code, observation_date) DO UPDATE SET
                    value=excluded.value, unit=excluded.unit, source=excluded.source,
                    fetched_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
                """,
                [row[c] for c in columns],
            )
        conn.commit()
        stats["rows"] = len(observations)
    except Exception as exc:
        conn.rollback()
        stats["missing"].append(f"write: {type(exc).__name__}")
    finally:
        conn.close()
        stats["api"] = api_calls()
    return stats


# ---------------------------------------------------------------------------
# Pipeline 3 — Market & FX daily
# ---------------------------------------------------------------------------


def _next_earnings_date(info: dict, calendar_payload) -> str | None:
    if isinstance(calendar_payload, dict):
        dates = calendar_payload.get("Earnings Date")
        if isinstance(dates, (list, tuple)):
            candidates = [d for d in dates if isinstance(d, date)]
            if candidates:
                return min(candidates).isoformat()
        if isinstance(dates, date):
            return dates.isoformat()
    stamp = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
    if stamp:
        try:
            return datetime.fromtimestamp(int(stamp), tz=timezone.utc).date().isoformat()
        except (TypeError, ValueError, OSError):
            pass
    return None


def _yahoo_timestamp_date(value) -> date | None:
    """Parse Yahoo date values: ISO/date/Timestamp or unix seconds/ms."""
    parsed = _as_date(value)
    if parsed is not None:
        return parsed
    if value is None:
        return None
    try:
        stamp = float(value)
        if stamp > 10_000_000_000:
            stamp /= 1000.0
        if stamp <= 0:
            return None
        return datetime.fromtimestamp(stamp, tz=timezone.utc).date()
    except (TypeError, ValueError, OSError, OverflowError):
        return None


def _history_close_points(hist: pd.DataFrame | None) -> list[tuple[date, float]]:
    """Extract sorted (date, Close) points from yfinance history."""
    if hist is None or len(hist) == 0:
        return []
    try:
        if isinstance(hist.columns, pd.MultiIndex):
            close_series = hist.xs("Close", axis=1, level=0).iloc[:, 0]
        elif "Close" in hist.columns:
            close_series = hist["Close"]
        else:
            return []
    except Exception:
        return []
    points: list[tuple[date, float]] = []
    for index, value in close_series.items():
        day = _as_date(index)
        close = _num(value)
        if day is not None and close is not None and close > 0:
            points.append((day, float(close)))
    points.sort(key=lambda item: item[0])
    return points


def _nearest_close(
    points: list[tuple[date, float]], target: date
) -> tuple[date | None, float | None]:
    """Match a non-trading ex-date to the nearest trading-day Close."""
    if not points or target is None:
        return None, None
    price_date, close = min(
        points,
        key=lambda item: (abs((item[0] - target).days), item[0]),
    )
    return price_date, close


def _technical_float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _compute_technical_indicators(hist: pd.DataFrame | None) -> dict:
    """Compute Yahoo display-only technical indicators using pandas only.

    EMA 200 requires >= 200 closes; otherwise None. RSI uses Wilder's
    ewm(alpha=1/14, adjust=False). MACD uses EMA 12/26 and signal EMA 9.
    Volume uses latest and 20-day rolling average. Candle summary is factual.
    """
    result = {
        "ema_200": None,
        "price_vs_ema200_pct": None,
        "rsi_14": None,
        "macd_line": None,
        "macd_signal": None,
        "macd_hist": None,
        "volume_latest": None,
        "volume_avg_20d": None,
        "volume_ratio": None,
        "candle_summary": None,
        "tech_as_of_date": None,
    }
    if hist is None or len(hist) == 0:
        return result
    frame = hist
    try:
        if isinstance(frame.columns, pd.MultiIndex):
            close_series = frame.xs("Close", axis=1, level=0).iloc[:, 0]
            volume_series = (
                frame.xs("Volume", axis=1, level=0).iloc[:, 0]
                if "Volume" in frame.columns.get_level_values(0) else None
            )
            frame = pd.DataFrame({"Close": close_series})
            if volume_series is not None:
                frame["Volume"] = volume_series
        elif "Close" not in frame.columns:
            return result
    except Exception:
        return result

    closes = pd.to_numeric(frame["Close"], errors="coerce").dropna()
    if len(closes) == 0:
        return result
    latest_date = _as_date(closes.index[-1])
    result["tech_as_of_date"] = latest_date.isoformat() if latest_date else None
    latest_close = _technical_float(closes.iloc[-1])
    if latest_close is None:
        return result

    if len(closes) >= 200:
        ema_series = closes.ewm(span=200, adjust=False).mean()
        ema_200 = _technical_float(ema_series.iloc[-1])
        if ema_200 is not None and ema_200 > 0:
            result["ema_200"] = ema_200
            result["price_vs_ema200_pct"] = (
                (latest_close - ema_200) / ema_200 * 100.0
            )

    delta = closes.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    latest_gain = _technical_float(avg_gain.iloc[-1])
    latest_loss = _technical_float(avg_loss.iloc[-1])
    if latest_gain is not None and latest_loss is not None:
        if latest_loss == 0:
            result["rsi_14"] = 100.0 if latest_gain > 0 else 50.0
        else:
            rs = latest_gain / latest_loss
            result["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    ema_12 = closes.ewm(span=12, adjust=False).mean()
    ema_26 = closes.ewm(span=26, adjust=False).mean()
    macd_series = ema_12 - ema_26
    signal_series = macd_series.ewm(span=9, adjust=False).mean()
    hist_series = macd_series - signal_series
    result["macd_line"] = _technical_float(macd_series.iloc[-1])
    result["macd_signal"] = _technical_float(signal_series.iloc[-1])
    result["macd_hist"] = _technical_float(hist_series.iloc[-1])

    if "Volume" in frame.columns:
        volumes = pd.to_numeric(frame["Volume"], errors="coerce").dropna()
        if len(volumes) > 0:
            volume_latest = _technical_float(volumes.iloc[-1])
            result["volume_latest"] = volume_latest
            if len(volumes) >= 20:
                volume_avg = _technical_float(
                    volumes.rolling(window=20, min_periods=20).mean().iloc[-1]
                )
                result["volume_avg_20d"] = volume_avg
                if (volume_latest is not None and volume_avg is not None
                        and volume_avg > 0):
                    result["volume_ratio"] = volume_latest / volume_avg

    try:
        row = frame.loc[closes.index[-1]]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        open_price = _technical_float(row.get("Open"))
        high_price = _technical_float(row.get("High"))
        low_price = _technical_float(row.get("Low"))
        close_price = _technical_float(row.get("Close"))
        prev_close = (
            _technical_float(closes.iloc[-2]) if len(closes) >= 2 else None
        )
        close_5d_ago = (
            _technical_float(closes.iloc[-6]) if len(closes) >= 6 else None
        )
        change_1d = (
            (close_price - prev_close) / prev_close * 100.0
            if close_price is not None and prev_close not in (None, 0) else None
        )
        change_5d = (
            (close_price - close_5d_ago) / close_5d_ago * 100.0
            if close_price is not None and close_5d_ago not in (None, 0) else None
        )
        if close_price is None or open_price is None:
            direction = "N/A"
            body = None
            upper_wick = None
            lower_wick = None
        else:
            if close_price > open_price:
                direction = "Bullish"
            elif close_price < open_price:
                direction = "Bearish"
            else:
                direction = "Doji"
            body = abs(close_price - open_price)
            upper_wick = (
                high_price - max(open_price, close_price)
                if high_price is not None else None
            )
            lower_wick = (
                min(open_price, close_price) - low_price
                if low_price is not None else None
            )

        def _fmt(value, suffix=""):
            if value is None:
                return "N/A"
            return f"{value:,.2f}{suffix}"

        date_text = latest_date.isoformat() if latest_date else "N/A"
        result["candle_summary"] = (
            f"Date={date_text} | Open={_fmt(open_price)} | "
            f"High={_fmt(high_price)} | Low={_fmt(low_price)} | "
            f"Close={_fmt(close_price)} | 1D={_fmt(change_1d, '%')} | "
            f"5D={_fmt(change_5d, '%')} | Direction={direction} | "
            f"Body={_fmt(body)} | UpperWick={_fmt(upper_wick)} | "
            f"LowerWick={_fmt(lower_wick)}"
        )
    except Exception:
        result["candle_summary"] = None
    return result


def _prepare_dividend_history_from_dividends(
    ticker: str,
    dividends,
    info: dict,
    close_points: list[tuple[date, float]],
    cutoff: date,
) -> list[dict]:
    """Build display-only dividend_history rows from a Yahoo dividends series."""
    if dividends is None:
        return []
    info = info or {}
    currency = str(
        info.get("currency") or info.get("financialCurrency") or "USD"
    ).upper()
    try:
        items = list(dividends.items())
    except Exception:
        return []
    rows: list[dict] = []
    fetched_at = _iso_now()
    for ex_value, amount_value in items:
        ex_date = _yahoo_timestamp_date(ex_value)
        amount = _num(amount_value)
        if ex_date is None or amount is None or amount <= 0:
            continue
        if cutoff is not None and ex_date < cutoff:
            continue
        price_date, close = _nearest_close(close_points, ex_date)
        yield_pct = (
            amount / close * 100.0
            if close is not None and close > 0 else None
        )
        rows.append({
            "ticker": ticker,
            "ex_date": ex_date.isoformat(),
            "fiscal_year": ex_date.year,
            "amount": amount,
            "currency": currency,
            "price_on_ex_date": close,
            "price_date_used": price_date.isoformat() if price_date else None,
            "yield_on_ex_date_pct": yield_pct,
            "pay_date": None,
            "source": "yfinance",
            "fetched_at": fetched_at,
        })
    return rows


def _prepare_dividend_history(
    ticker: str,
    handle,
    info: dict,
    close_points: list[tuple[date, float]],
    cutoff: date,
) -> list[dict]:
    """Build display-only dividend_history rows from Ticker.dividends.

    yfinance's dividends index is the ex-dividend date, not the payment date.
    pay_date is therefore always None (never fabricated).
    """
    try:
        dividends = handle.dividends
    except Exception:
        dividends = None
    return _prepare_dividend_history_from_dividends(
        ticker, dividends, info, close_points, cutoff
    )


def _extract_batch_history(
    batch_data, ticker: str, single_ticker: bool = False
) -> pd.DataFrame | None:
    """Extract one ticker's OHLCV frame from yf.download(group_by='ticker')."""
    if batch_data is None or not isinstance(batch_data, pd.DataFrame) or batch_data.empty:
        return None
    ticker_upper = str(ticker or "").strip().upper()
    try:
        if isinstance(batch_data.columns, pd.MultiIndex):
            level0 = {str(v).strip().upper() for v in batch_data.columns.get_level_values(0)}
            level1 = (
                {str(v).strip().upper() for v in batch_data.columns.get_level_values(1)}
                if batch_data.columns.nlevels > 1 else set()
            )
            matched_value = None
            matched_level = None
            for level in (0, 1):
                if level >= batch_data.columns.nlevels:
                    continue
                for value in batch_data.columns.get_level_values(level):
                    if str(value).strip().upper() == ticker_upper:
                        matched_value = value
                        matched_level = level
                        break
                if matched_value is not None:
                    break
            if matched_value is None:
                return None
            frame = batch_data.xs(
                matched_value, axis=1, level=matched_level, drop_level=True
            )
            if isinstance(frame, pd.Series):
                frame = frame.to_frame().T
        else:
            if not single_ticker:
                return None
            frame = batch_data.copy()
    except Exception:
        return None
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return None
    # Normalize column labels to standard Yahoo OHLCV names.
    rename = {}
    for column in frame.columns:
        text_col = str(column).strip()
        lowered = text_col.lower()
        for standard in ("Open", "High", "Low", "Close", "Volume"):
            if lowered == standard.lower():
                rename[column] = standard
                break
    if rename:
        frame = frame.rename(columns=rename)
    if "Close" not in frame.columns:
        return None
    try:
        frame = frame.copy()
        frame.index = pd.to_datetime(frame.index, errors="coerce")
        frame = frame[~frame.index.isna()].sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
        frame = frame.dropna(how="all")
    except Exception:
        return None
    return frame if not frame.empty else None


def _fetch_portfolio_ticker_details(ticker: str, include_dividends: bool):
    """Worker: fetch per-ticker Yahoo info and optional display-only dividends."""
    info: dict = {}
    dividends = None
    try:
        _count("yfinance")
        handle = yf.Ticker(ticker)
    except Exception:
        return ticker, info, dividends
    try:
        info = _with_retry(f"info {ticker}", lambda: handle.info) or {}
    except Exception:
        info = {}
    if include_dividends:
        try:
            dividends = _with_retry(
                f"dividends {ticker}", lambda: handle.dividends
            )
        except Exception:
            dividends = None
    return ticker, info, dividends


def _parse_sqlite_utc_timestamp(value) -> datetime | None:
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


def get_latest_portfolio_yahoo_refresh_at(db_path=None) -> datetime | None:
    """Portfolio-level Yahoo freshness timestamp from SQLite market_daily."""
    conn = None
    try:
        conn = get_connection(db_path) if db_path is not None else get_connection()
        row = conn.execute(
            "SELECT MAX(fetched_at) AS latest FROM market_daily"
        ).fetchone()
        if row is None:
            return None
        try:
            value = row["latest"]
        except Exception:
            value = row[0]
        return _parse_sqlite_utc_timestamp(value)
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def stamp_portfolio_yahoo_refresh_timestamp(db_path=None, now_utc=None) -> bool:
    """Persist portfolio Yahoo refresh time in SQLite market_daily metadata.

    Uses the most recently priced market_daily row as the portfolio-level
    freshness anchor without changing the 13-table schema. Real batch writes
    already stamp each refreshed row; this guarantees a marker even when a
    batch returns a mocked/empty update set.
    """
    conn = None
    try:
        conn = get_connection(db_path) if db_path is not None else get_connection()
        stamp = now_utc or datetime.now(timezone.utc)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        stamp = stamp.astimezone(timezone.utc)
        stamp_text = stamp.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        row = conn.execute(
            "SELECT ticker, price_date FROM market_daily"
            " ORDER BY price_date DESC, ticker ASC LIMIT 1"
        ).fetchone()
        if row is None:
            return False
        try:
            ticker_value = row["ticker"]
            price_date_value = row["price_date"]
        except Exception:
            ticker_value, price_date_value = row[0], row[1]
        conn.execute(
            "UPDATE market_daily SET fetched_at=?"
            " WHERE ticker=? AND price_date=?",
            (stamp_text, ticker_value, price_date_value),
        )
        conn.commit()
        return True
    except Exception:
        try:
            if conn is not None:
                conn.rollback()
        except Exception:
            pass
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _apply_mc_share_flag_to_row(conn, row: dict) -> None:
    """Tier 1: merge MC_SHARES_INCONSISTENT into a prepared market_daily row.

    Evaluated on the effective post-COALESCE values: hourly portfolio refreshes
    only carry close_price_usd (market_cap_usd / shares_outstanding are None in
    the prepared row) while the ON CONFLICT clause keeps the existing DB values,
    so missing row fields fall back to the existing market_daily row before
    calling mc_share_divergence() / build_mc_share_flag(). Preserves any
    existing snapshot JSON / plain notes in quality_notes. Never raises — a
    missing row (new price_date) or canonical table (new ticker / temp test DB)
    just yields no flag / evidence=None.
    """
    ticker = row.get("ticker")
    price_date = row.get("price_date")
    existing_notes = None
    existing_price = None
    existing_mc = None
    existing_shares = None
    try:
        existing = conn.execute(
            "SELECT quality_notes, close_price_usd, market_cap_usd, shares_outstanding"
            " FROM market_daily WHERE ticker=? AND price_date=?",
            (ticker, price_date),
        ).fetchone()
        if existing is not None:
            existing_notes = existing[0]
            existing_price = existing[1]
            existing_mc = existing[2]
            existing_shares = existing[3]
    except sqlite3.Error:
        existing_notes = None
        existing_price = None
        existing_mc = None
        existing_shares = None
        # Backward-compatible fallback for minimal test schemas that only
        # define the quality_notes column.
        try:
            existing = conn.execute(
                "SELECT quality_notes FROM market_daily WHERE ticker=? AND price_date=?",
                (ticker, price_date),
            ).fetchone()
            existing_notes = existing[0] if existing is not None else None
        except sqlite3.Error:
            existing_notes = None
    eff_price = row.get("close_price_usd")
    if eff_price is None:
        eff_price = existing_price
    eff_mc = row.get("market_cap_usd")
    if eff_mc is None:
        eff_mc = existing_mc
    eff_shares = row.get("shares_outstanding")
    if eff_shares is None:
        eff_shares = existing_shares
    divergence = mc_share_divergence(eff_price, eff_mc, eff_shares)
    flag = build_mc_share_flag(
        eff_price, eff_mc, eff_shares,
        multiclass_evidence=multiclass_evidence(conn, str(ticker or "")),
    )
    seed = existing_notes
    plain_note = row.get("quality_notes")
    if plain_note and plain_note not in (seed or ""):
        seed = f"{seed} | {plain_note}" if seed else plain_note
    row["quality_notes"] = merge_quality_notes(
        seed,
        flag=flag,
        clear_flag=(divergence is not None),
    )


def refresh_yahoo_portfolio_batch(
    tickers: Iterable[str],
    include_dividends: bool = True,
    chunk_size: int = 50,
    max_workers: int = 6,
) -> dict:
    """Scalable 3-stage Yahoo refresh: batch prices via yf.download + bounded details.

    - Prices/technicals are fetched in scalable chunks (default 50 symbols per
      yf.download call) so 30 or 200+ tickers never create URL/request bloat.
    - When include_dividends=True, per-ticker .info/.dividends are fetched with
      a bounded ThreadPoolExecutor(max_workers=6) and safe retry/backoff.
      Yahoo dividend_history remains strictly display-only and never touches
      SEC/canonical/valuation tables.
    """
    init_db()
    chunk_size = max(1, int(chunk_size or 50))
    max_workers = max(1, int(max_workers or 6))
    stats = {
        "pipeline": "market_daily_batch",
        "rows": 0,
        "dividend_rows": 0,
        "errors": [],
        "api": {},
        "chunks": 0,
        "tickers": [],
        "updated": [],
        "per_ticker": {},
        "include_dividends": bool(include_dividends),
        "chunk_size": chunk_size,
        "max_workers": max_workers,
        "refreshed_at": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        ),
    }
    ordered: list[str] = []
    for raw in tickers or []:
        normalized = str(raw or "").strip().upper()
        if normalized and normalized not in ordered:
            ordered.append(normalized)
    stats["tickers"] = list(ordered)
    if not ordered:
        stats["api"] = api_calls()
        return stats
    conn = get_connection()
    try:
        verify_schema_contract(conn)
    finally:
        conn.close()
    today = _today_utc().date()
    cutoff = today - timedelta(days=3653)
    prepared_histories: dict[str, pd.DataFrame] = {}
    for chunk_index in range(0, len(ordered), chunk_size):
        chunk = ordered[chunk_index:chunk_index + chunk_size]
        stats["chunks"] += 1
        try:
            _count("yfinance")
            batch_data = _with_retry(
                f"download {len(chunk)} tickers",
                lambda selected=chunk: yf.download(
                    tickers=selected,
                    period="1y",
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=False,
                    threads=False,
                    progress=False,
                    timeout=HTTP_TIMEOUT_SECONDS,
                ),
            )
        except Exception as exc:
            stats["errors"].append(
                f"batch {chunk_index // chunk_size + 1}: yfinance "
                f"{type(exc).__name__}: {exc}"[:200]
            )
            continue
        for ticker in chunk:
            hist = _extract_batch_history(
                batch_data, ticker, single_ticker=len(chunk) == 1
            )
            if hist is None:
                stats["errors"].append(f"{ticker}: no price history")
                continue
            prepared_histories[ticker] = hist
    # When include_dividends=False (hourly price-only), per-ticker .info details
    # are fetched only for tickers whose target price_date row is missing or has
    # NULL market_cap_usd (never write NULL fundamentals into a new/partial row).
    details: dict[str, tuple[dict, object]] = {}
    target_has_fundamentals: dict[str, bool] = {}
    if prepared_histories:
        check_conn = get_connection()
        try:
            for ticker, hist in prepared_histories.items():
                closes = (
                    hist["Close"].dropna()
                    if "Close" in hist.columns else pd.Series(dtype=float)
                )
                if len(closes) == 0:
                    target_has_fundamentals[ticker] = False
                    continue
                target_date = _as_date(closes.index[-1]) or date.today()
                row = check_conn.execute(
                    "SELECT market_cap_usd FROM market_daily"
                    " WHERE ticker=? AND price_date=?",
                    (ticker, target_date.isoformat()),
                ).fetchone()
                target_has_fundamentals[ticker] = bool(
                    row is not None and row[0] is not None
                )
        finally:
            check_conn.close()
    if include_dividends and prepared_histories:
        worker_tickers = list(prepared_histories.keys())
    else:
        worker_tickers = [
            ticker for ticker in prepared_histories
            if not target_has_fundamentals.get(ticker, False)
        ]
    stats["details_tickers"] = list(worker_tickers)
    if worker_tickers:
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(
                        _fetch_portfolio_ticker_details, ticker,
                        bool(include_dividends)
                    )
                    for ticker in worker_tickers
                ]
                for future in as_completed(futures):
                    try:
                        ticker_value, info, dividends = future.result()
                        details[ticker_value] = (info or {}, dividends)
                    except Exception as exc:
                        stats["errors"].append(
                            f"details: {type(exc).__name__}: {exc}"[:160]
                        )
        except Exception as exc:
            stats["errors"].append(
                f"details executor: {type(exc).__name__}: {exc}"[:160]
            )
    prepared: list[dict] = []
    prepared_dividends: list[dict] = []
    for ticker, hist in prepared_histories.items():
        closes = hist["Close"].dropna() if "Close" in hist.columns else pd.Series(dtype=float)
        if len(closes) == 0:
            stats["errors"].append(f"{ticker}: empty close series")
            continue
        price_date = _as_date(closes.index[-1]) or date.today()
        price = float(closes.iloc[-1])
        info = {}
        dividends = None
        if ticker in details:
            info, dividends = details.get(ticker, ({}, None))
        has_target_fundamentals = bool(
            target_has_fundamentals.get(ticker, False) or info
        )
        ex_date = _yahoo_timestamp_date(info.get("exDividendDate"))
        if ex_date is not None and not (1990 <= ex_date.year <= today.year + 2):
            ex_date = None
        prepared.append({
            "ticker": ticker,
            "price_date": price_date.isoformat(),
            "close_price_local": price,
            "fx_to_usd": 1.0,
            "close_price_usd": price,
            "shares_outstanding": _num(info.get("sharesOutstanding")),
            "market_cap_usd": _num(info.get("marketCap")),
            "beta": _num(info.get("beta")),
            "forward_eps_usd": _num(info.get("forwardEps")),
            "growth_estimate": _num(info.get("earningsGrowth")),
            "earnings_date": _next_earnings_date(info, None),
            "yahoo_dividend_yield_pct": _num(info.get("dividendYield")),
            "yahoo_dividend_rate": _num(info.get("dividendRate")),
            "yahoo_five_year_avg_yield_pct": _num(
                info.get("fiveYearAvgDividendYield")
            ),
            "yahoo_ex_dividend_date": ex_date.isoformat() if ex_date else None,
            **_compute_technical_indicators(hist),
            "source": "yfinance",
            "fetch_status": "OK" if has_target_fundamentals else "PARTIAL",
            "quality_notes": None if has_target_fundamentals else "info empty",
        })
        if include_dividends:
            close_points = _history_close_points(hist)
            prepared_dividends.extend(
                _prepare_dividend_history_from_dividends(
                    ticker, dividends, info, close_points, cutoff
                )
            )
    conn = get_connection()
    try:
        verify_schema_contract(conn)
        conn.execute("BEGIN IMMEDIATE")
        for row in prepared:
            _apply_mc_share_flag_to_row(conn, row)
            columns = list(MARKET_COLUMNS)
            placeholders = ",".join("?" for _ in columns)
            conn.execute(
                f"""
                INSERT INTO market_daily ({",".join(columns)})
                VALUES ({placeholders})
                ON CONFLICT(ticker, price_date) DO UPDATE SET
                    close_price_local=excluded.close_price_local,
                    fx_to_usd=excluded.fx_to_usd,
                    close_price_usd=excluded.close_price_usd,
                    shares_outstanding=COALESCE(excluded.shares_outstanding, market_daily.shares_outstanding),
                    market_cap_usd=COALESCE(excluded.market_cap_usd, market_daily.market_cap_usd),
                    beta=COALESCE(excluded.beta, market_daily.beta),
                    forward_eps_usd=COALESCE(excluded.forward_eps_usd, market_daily.forward_eps_usd),
                    growth_estimate=COALESCE(excluded.growth_estimate, market_daily.growth_estimate),
                    earnings_date=COALESCE(excluded.earnings_date, market_daily.earnings_date),
                    yahoo_dividend_yield_pct=COALESCE(excluded.yahoo_dividend_yield_pct, market_daily.yahoo_dividend_yield_pct),
                    yahoo_dividend_rate=COALESCE(excluded.yahoo_dividend_rate, market_daily.yahoo_dividend_rate),
                    yahoo_five_year_avg_yield_pct=COALESCE(excluded.yahoo_five_year_avg_yield_pct, market_daily.yahoo_five_year_avg_yield_pct),
                    yahoo_ex_dividend_date=COALESCE(excluded.yahoo_ex_dividend_date, market_daily.yahoo_ex_dividend_date),
                    ema_200=excluded.ema_200,
                    price_vs_ema200_pct=excluded.price_vs_ema200_pct,
                    rsi_14=excluded.rsi_14,
                    macd_line=excluded.macd_line,
                    macd_signal=excluded.macd_signal,
                    macd_hist=excluded.macd_hist,
                    volume_latest=excluded.volume_latest,
                    volume_avg_20d=excluded.volume_avg_20d,
                    volume_ratio=excluded.volume_ratio,
                    candle_summary=excluded.candle_summary,
                    tech_as_of_date=excluded.tech_as_of_date,
                    source=excluded.source,
                    fetch_status=excluded.fetch_status,
                    quality_notes=COALESCE(excluded.quality_notes, market_daily.quality_notes),
                    fetched_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
                """,
                [row[c] for c in columns],
            )
        div_columns = list(DIVIDEND_HISTORY_COLUMNS)
        div_placeholders = ",".join("?" for _ in div_columns)
        for row in prepared_dividends:
            conn.execute(
                f"""
                INSERT INTO dividend_history ({",".join(div_columns)})
                VALUES ({div_placeholders})
                ON CONFLICT(ticker, ex_date, source) DO UPDATE SET
                    fiscal_year=excluded.fiscal_year,
                    amount=excluded.amount,
                    currency=excluded.currency,
                    price_on_ex_date=excluded.price_on_ex_date,
                    price_date_used=excluded.price_date_used,
                    yield_on_ex_date_pct=excluded.yield_on_ex_date_pct,
                    pay_date=excluded.pay_date,
                    fetched_at=excluded.fetched_at
                """,
                [row[c] for c in div_columns],
            )
        conn.commit()
        stats["rows"] = len(prepared)
        stats["dividend_rows"] = len(prepared_dividends)
        for row in prepared:
            ticker_value = row["ticker"]
            stats["updated"].append(ticker_value)
            stats["per_ticker"][ticker_value] = {
                "rows": 1,
                "price_date": row["price_date"],
                "dividend_rows": sum(
                    1 for item in prepared_dividends
                    if item.get("ticker") == ticker_value
                ),
            }
    except Exception as exc:
        conn.rollback()
        stats["errors"].append(
            f"write: {type(exc).__name__}: {exc}"[:200]
        )
    finally:
        conn.close()
        stats["api"] = api_calls()
    return stats


def pipeline_market_daily(tickers: Iterable[str]) -> dict:
    init_db()
    stats = {
        "pipeline": "market_daily", "rows": 0, "dividend_rows": 0,
        "errors": [], "api": {},
    }
    conn = get_connection()
    try:
        verify_schema_contract(conn)
    finally:
        conn.close()

    today = _today_utc().date()
    cutoff = today - timedelta(days=3653)  # ~10 years
    prepared: list[dict] = []
    prepared_dividends: list[dict] = []
    for ticker in tickers:
        ticker = ticker.upper()
        try:
            _count("yfinance")
            handle = yf.Ticker(ticker)
            hist = _with_retry(
                f"history {ticker}",
                lambda: handle.history(period="1y", timeout=HTTP_TIMEOUT_SECONDS, auto_adjust=False),
            )
            info = _with_retry(f"info {ticker}", lambda: handle.info) or {}
        except Exception as exc:
            stats["errors"].append(f"{ticker}: yfinance {type(exc).__name__}")
            continue
        if hist is None or len(hist) == 0:
            stats["errors"].append(f"{ticker}: no price history")
            continue

        closes = hist["Close"].dropna()
        if len(closes) == 0:
            stats["errors"].append(f"{ticker}: empty close series")
            continue
        price_date = _as_date(closes.index[-1]) or date.today()
        price = float(closes.iloc[-1])

        # Yahoo dividend display data is fetched separately; failure here does
        # not discard the market_daily row and never touches SEC pipelines.
        try:
            dividend_hist = _with_retry(
                f"dividend history {ticker}",
                lambda: handle.history(
                    start=cutoff.isoformat(),
                    end=(today + timedelta(days=1)).isoformat(),
                    auto_adjust=False,
                    timeout=HTTP_TIMEOUT_SECONDS,
                ),
            )
        except Exception:
            dividend_hist = None

        try:
            calendar_payload = handle.calendar
        except Exception:
            calendar_payload = None

        ex_date = _yahoo_timestamp_date(info.get("exDividendDate") if info else None)
        if ex_date is not None and not (1990 <= ex_date.year <= today.year + 2):
            ex_date = None
        prepared.append(
            {
                "ticker": ticker,
                "price_date": price_date.isoformat(),
                "close_price_local": price,
                "fx_to_usd": 1.0,
                "close_price_usd": price,
                "shares_outstanding": _num(info.get("sharesOutstanding")),
                "market_cap_usd": _num(info.get("marketCap")),
                "beta": _num(info.get("beta")),
                "forward_eps_usd": _num(info.get("forwardEps")),
                "growth_estimate": _num(info.get("earningsGrowth")),
                "earnings_date": _next_earnings_date(info, calendar_payload),
                "yahoo_dividend_yield_pct": _num(info.get("dividendYield") if info else None),
                "yahoo_dividend_rate": _num(info.get("dividendRate") if info else None),
                "yahoo_five_year_avg_yield_pct": _num(
                    info.get("fiveYearAvgDividendYield") if info else None
                ),
                "yahoo_ex_dividend_date": ex_date.isoformat() if ex_date else None,
                **_compute_technical_indicators(hist),
                "source": "yfinance",
                "fetch_status": "OK" if info else "PARTIAL",
                "quality_notes": None if info else "info empty",
            }
        )
        close_points = _history_close_points(dividend_hist)
        prepared_dividends.extend(
            _prepare_dividend_history(ticker, handle, info, close_points, cutoff)
        )

    conn = get_connection()
    try:
        verify_schema_contract(conn)
        conn.execute("BEGIN IMMEDIATE")
        for row in prepared:
            _apply_mc_share_flag_to_row(conn, row)
            columns = list(MARKET_COLUMNS)
            placeholders = ",".join("?" for _ in columns)
            conn.execute(
                f"""
                INSERT INTO market_daily ({",".join(columns)})
                VALUES ({placeholders})
                ON CONFLICT(ticker, price_date) DO UPDATE SET
                    close_price_local=excluded.close_price_local,
                    fx_to_usd=excluded.fx_to_usd,
                    close_price_usd=excluded.close_price_usd,
                    shares_outstanding=excluded.shares_outstanding,
                    market_cap_usd=excluded.market_cap_usd,
                    beta=excluded.beta,
                    forward_eps_usd=excluded.forward_eps_usd,
                    growth_estimate=excluded.growth_estimate,
                    earnings_date=excluded.earnings_date,
                    yahoo_dividend_yield_pct=excluded.yahoo_dividend_yield_pct,
                    yahoo_dividend_rate=excluded.yahoo_dividend_rate,
                    yahoo_five_year_avg_yield_pct=excluded.yahoo_five_year_avg_yield_pct,
                    yahoo_ex_dividend_date=excluded.yahoo_ex_dividend_date,
                    ema_200=excluded.ema_200,
                    price_vs_ema200_pct=excluded.price_vs_ema200_pct,
                    rsi_14=excluded.rsi_14,
                    macd_line=excluded.macd_line,
                    macd_signal=excluded.macd_signal,
                    macd_hist=excluded.macd_hist,
                    volume_latest=excluded.volume_latest,
                    volume_avg_20d=excluded.volume_avg_20d,
                    volume_ratio=excluded.volume_ratio,
                    candle_summary=excluded.candle_summary,
                    tech_as_of_date=excluded.tech_as_of_date,
                    source=excluded.source,
                    fetch_status=excluded.fetch_status,
                    quality_notes=excluded.quality_notes,
                    fetched_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
                """,
                [row[c] for c in columns],
            )
        div_columns = list(DIVIDEND_HISTORY_COLUMNS)
        div_placeholders = ",".join("?" for _ in div_columns)
        for row in prepared_dividends:
            conn.execute(
                f"""
                INSERT INTO dividend_history ({",".join(div_columns)})
                VALUES ({div_placeholders})
                ON CONFLICT(ticker, ex_date, source) DO UPDATE SET
                    fiscal_year=excluded.fiscal_year,
                    amount=excluded.amount,
                    currency=excluded.currency,
                    price_on_ex_date=excluded.price_on_ex_date,
                    price_date_used=excluded.price_date_used,
                    yield_on_ex_date_pct=excluded.yield_on_ex_date_pct,
                    pay_date=excluded.pay_date,
                    fetched_at=excluded.fetched_at
                """,
                [row[c] for c in div_columns],
            )
        conn.commit()
        stats["rows"] = len(prepared)
        stats["dividend_rows"] = len(prepared_dividends)
    except Exception as exc:
        conn.rollback()
        stats["errors"].append(f"write: {type(exc).__name__}: {exc}"[:200])
    finally:
        conn.close()
        stats["api"] = api_calls()
    return stats


def backfill_market_dividends(tickers: Iterable[str] | None = None) -> dict:
    """Refresh market_daily + 10Y dividend_history for DB tickers only.

    Does not call any SEC filing pipeline; existing canonical/valuation data
    stays untouched.
    """
    init_db()
    conn = get_connection()
    try:
        if tickers is None:
            labels = [
                row["ticker"] for row in conn.execute(
                    "SELECT ticker FROM companies WHERE is_active=1 ORDER BY ticker"
                )
            ]
        else:
            labels = [str(t).upper() for t in tickers]
    finally:
        conn.close()
    return pipeline_market_daily(labels)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _filing_period_keys(filing) -> list[str]:
    """Extract comparable filing period keys from an edgartools filing."""
    keys: list[str] = []
    period_end = _filing_period_end_date(filing)
    if period_end is not None:
        keys.append("end:" + period_end.isoformat())
    fy = _safe_filing_attr(filing, "fiscal_year")
    fp = _safe_filing_attr(filing, "fiscal_period")
    if fy is not None and fp:
        keys.append(f"fp:{fy}:{str(fp).upper()}")
    return keys


def check_new_filing_periods(
    db_path: str | Path | None = None,
    tickers: Sequence[str] | None = None,
    latest_per_form: int = 5,
) -> dict:
    """Scan companies for SEC filing periods not yet stored in sec_filings.

    Returns tickers_with_updates (only tickers having a new period/accession)
    and tickers_without_updates so callers can refresh only changed tickers.
    """
    _ensure_identity()
    path = Path(db_path) if db_path is not None else Path(DEFAULT_DB_PATH)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        if tickers is None:
            try:
                rows = conn.execute(
                    "SELECT ticker FROM companies ORDER BY ticker"
                ).fetchall()
            except Exception:
                rows = []
            tickers = [str(row[0]) for row in rows if row[0]]
        else:
            tickers = [str(ticker).upper() for ticker in tickers if str(ticker).strip()]
        existing_accessions: dict[str, set[str]] = {}
        existing_periods: dict[str, set[str]] = {}
        try:
            filing_columns = {
                str(row[1]) for row in conn.execute("PRAGMA table_info(sec_filings)")
            }
            selected = ["ticker", "accession_number"]
            for optional in ("period_end_date", "fiscal_year", "fiscal_period"):
                if optional in filing_columns:
                    selected.append(optional)
            for raw in conn.execute(
                f"SELECT {', '.join(selected)} FROM sec_filings"
            ).fetchall():
                ticker_key = str(raw["ticker"] or "").upper()
                accession = str(raw["accession_number"] or "").strip()
                if accession:
                    existing_accessions.setdefault(ticker_key, set()).add(accession)
                if "period_end_date" in filing_columns:
                    end_value = raw["period_end_date"]
                    end_date = _as_date(end_value) if end_value is not None else None
                    if end_date is not None:
                        existing_periods.setdefault(ticker_key, set()).add(
                            "end:" + end_date.isoformat()
                        )
                if ("fiscal_year" in filing_columns
                        and "fiscal_period" in filing_columns):
                    fy = raw["fiscal_year"]
                    fp = raw["fiscal_period"]
                    if fy is not None and fp:
                        existing_periods.setdefault(ticker_key, set()).add(
                            f"fp:{fy}:{str(fp).upper()}"
                        )
        except Exception:
            existing_accessions = {}
            existing_periods = {}
    finally:
        conn.close()

    updates: list[dict] = []
    tickers_with_updates: list[str] = []
    tickers_without_updates: list[str] = []
    errors: list[str] = []
    checked = 0
    seen_accessions: set[str] = set()
    for ticker in tickers:
        ticker_has_update = False
        try:
            company = EdgarCompany(ticker)
        except Exception as exc:
            errors.append(f"{ticker}: {type(exc).__name__}")
            tickers_without_updates.append(ticker)
            continue
        known_accessions = existing_accessions.get(ticker, set())
        known_periods = existing_periods.get(ticker, set())
        for form in ("10-K", "10-Q", "20-F", "6-K"):
            try:
                filings = list(company.get_filings(form=form))[:latest_per_form]
            except Exception as exc:
                errors.append(f"{ticker} {form}: {type(exc).__name__}")
                continue
            for filing in filings:
                accession = str(
                    getattr(filing, "accession_no", None)
                    or getattr(filing, "accession_number", None)
                    or ""
                ).strip()
                period_keys = _filing_period_keys(filing)
                checked += 1
                is_new = False
                if period_keys:
                    if any(key not in known_periods for key in period_keys):
                        is_new = True
                elif accession and accession not in known_accessions:
                    is_new = True
                if not is_new and not period_keys and not accession:
                    continue
                if is_new:
                    ticker_has_update = True
                    unique_key = f"{ticker}:{accession}:{form}:{'|'.join(period_keys)}"
                    if unique_key not in seen_accessions:
                        seen_accessions.add(unique_key)
                        updates.append({
                            "ticker": ticker,
                            "form": str(getattr(filing, "form", None) or form),
                            "filing_date": str(
                                getattr(filing, "filing_date", None) or ""
                            ),
                            "accession": accession,
                            "period_keys": period_keys,
                        })
            try:
                time.sleep(SEC_DOC_DELAY_SECONDS)
            except Exception:
                pass
        if ticker_has_update:
            tickers_with_updates.append(ticker)
        else:
            tickers_without_updates.append(ticker)
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "tickers": list(tickers),
        "checked": checked,
        "updates": updates,
        "tickers_with_updates": tickers_with_updates,
        "tickers_without_updates": tickers_without_updates,
        "has_updates": bool(updates),
        "errors": errors,
    }


def check_sec_updates(
    db_path: str | Path | None = None,
    tickers: Sequence[str] | None = None,
    latest_per_form: int = 5,
) -> dict:
    """ตรวจ metadata เอกสารล่าสุดจาก SEC เทียบ sec_filings โดยไม่ดาวน์โหลดงบ"""
    _ensure_identity()
    path = Path(db_path) if db_path is not None else Path(DEFAULT_DB_PATH)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        if tickers is None:
            tickers = [
                row["ticker"]
                for row in conn.execute(
                    "SELECT ticker FROM companies WHERE is_active=1 ORDER BY ticker"
                )
            ]
        existing = {
            row["accession_number"]
            for row in conn.execute("SELECT accession_number FROM sec_filings")
        }
    finally:
        conn.close()

    updates: list[dict] = []
    errors: list[str] = []
    checked = 0
    seen: set[str] = set()
    for ticker in tickers:
        try:
            company = EdgarCompany(ticker)
        except Exception as exc:
            errors.append(f"{ticker}: {type(exc).__name__}")
            continue
        for form in ("10-K", "10-Q", "20-F", "6-K"):
            try:
                filings = list(company.get_filings(form=form))[:latest_per_form]
            except Exception as exc:
                errors.append(f"{ticker} {form}: {type(exc).__name__}")
                continue
            for filing in filings:
                accession = getattr(filing, "accession_no", None)
                if not accession:
                    continue
                checked += 1
                if accession not in existing and accession not in seen:
                    seen.add(accession)
                    updates.append(
                        {
                            "ticker": ticker,
                            "form": form,
                            "filing_date": str(getattr(filing, "filing_date", "")),
                            "accession": accession,
                        }
                    )
                time.sleep(SEC_DOC_DELAY_SECONDS)
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "tickers": list(tickers),
        "checked": checked,
        "updates": updates,
        "has_updates": bool(updates),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Round 4 — ADR / Foreign Private Issuer pipeline (state + 4-gate + Yahoo Q)
# ---------------------------------------------------------------------------

ADR_SOURCE_VALUES = ("SEC_20F", "SEC_10Q", "SEC_6K", "YAHOO_Q")
ADR_REMARK_YAHOO = "Yahoo Quarterly"
ADR_REMARK_HYBRID = "SEC 6-K + Yahoo OCF"
ADR_YAHOO_ACCESSION_PREFIX = "YAHOO_Q:"


def _parse_mmdd(value) -> tuple[int, int] | None:
    text = str(value or "").strip()
    match = re.match(r"^(\d{1,2})[-/](\d{1,2})$", text)
    if not match:
        return None
    month, day = int(match.group(1)), int(match.group(2))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return month, day


def fye_mmdd_from_date(value) -> str | None:
    d = _as_date(value)
    return f"{d.month:02d}-{d.day:02d}" if d is not None else None


def compute_days_since_fye(fye_mmdd: str | None, today: date | None = None) -> int | None:
    """Days since the most recent fiscal-year-end anniversary (0..366)."""
    parsed = _parse_mmdd(fye_mmdd)
    if parsed is None:
        return None
    current = today or _today_utc().date()
    month, day = parsed
    candidate = None
    for year in (current.year, current.year - 1):
        try:
            test = date(year, month, day)
        except ValueError:
            test = date(year, month, 28)
        if test <= current:
            candidate = test
            break
    if candidate is None:
        return None
    return (current - candidate).days


def adr_poll_interval_hours(fye_mmdd: str | None, today: date | None = None) -> int:
    """24h during filing season (day 1..135), otherwise 7 days."""
    days = compute_days_since_fye(fye_mmdd, today)
    if days is not None and 1 <= days <= 135:
        return 24
    return 24 * 7


def _parse_utc_datetime(value) -> datetime | None:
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


def _adr_sync_table_exists(conn: sqlite3.Connection) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='adr_sync_state'"
    ).fetchone() is not None


def _get_adr_sync_state(conn: sqlite3.Connection, ticker: str) -> dict:
    ticker = str(ticker or "").strip().upper()
    if not _adr_sync_table_exists(conn):
        return {"ticker": ticker}
    row = conn.execute(
        "SELECT ticker, fye_mmdd, sec_format_type, last_20f_accession,"
        " last_20f_period_end, last_sec_check_at, last_yahoo_sync_at"
        " FROM adr_sync_state WHERE ticker=?",
        (ticker,),
    ).fetchone()
    return dict(row) if row is not None else {"ticker": ticker}


def _upsert_adr_sync_state(conn: sqlite3.Connection, ticker: str, **fields) -> dict:
    ticker = str(ticker or "").strip().upper()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS adr_sync_state (
            ticker               TEXT NOT NULL PRIMARY KEY,
            fye_mmdd             TEXT,
            sec_format_type      TEXT CHECK (sec_format_type IN ('10Q_XBRL','6K_HTML','6K_IMAGE') OR sec_format_type IS NULL),
            last_20f_accession   TEXT,
            last_20f_period_end  TEXT,
            last_sec_check_at    DATETIME,
            last_yahoo_sync_at   DATETIME
        )
        """
    )
    current = _get_adr_sync_state(conn, ticker)
    payload = {
        "ticker": ticker,
        "fye_mmdd": fields.get("fye_mmdd", current.get("fye_mmdd")),
        "sec_format_type": fields.get("sec_format_type", current.get("sec_format_type")),
        "last_20f_accession": fields.get("last_20f_accession", current.get("last_20f_accession")),
        "last_20f_period_end": fields.get("last_20f_period_end", current.get("last_20f_period_end")),
        "last_sec_check_at": fields.get("last_sec_check_at", current.get("last_sec_check_at")),
        "last_yahoo_sync_at": fields.get("last_yahoo_sync_at", current.get("last_yahoo_sync_at")),
    }
    conn.execute(
        """
        INSERT INTO adr_sync_state (
            ticker, fye_mmdd, sec_format_type, last_20f_accession,
            last_20f_period_end, last_sec_check_at, last_yahoo_sync_at
        ) VALUES (?,?,?,?,?,?,?)
        ON CONFLICT(ticker) DO UPDATE SET
            fye_mmdd=excluded.fye_mmdd,
            sec_format_type=excluded.sec_format_type,
            last_20f_accession=excluded.last_20f_accession,
            last_20f_period_end=excluded.last_20f_period_end,
            last_sec_check_at=excluded.last_sec_check_at,
            last_yahoo_sync_at=excluded.last_yahoo_sync_at
        """,
        (
            payload["ticker"], payload["fye_mmdd"], payload["sec_format_type"],
            payload["last_20f_accession"], payload["last_20f_period_end"],
            payload["last_sec_check_at"], payload["last_yahoo_sync_at"],
        ),
    )
    return payload


def _adr_poll_due(state: dict, fye_mmdd: str | None, now: datetime | None = None) -> bool:
    last = _parse_utc_datetime((state or {}).get("last_sec_check_at"))
    if last is None:
        return True
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    age_hours = (current - last).total_seconds() / 3600.0
    return age_hours >= adr_poll_interval_hours(fye_mmdd, current.date())


def _filing_attr(filing, *names, default=None):
    value = _safe_filing_attr(filing, *names)
    return value if value is not None else default


def fetch_latest_adr_annual_metadata(ticker: str) -> dict | None:
    """SEC metadata only (no XBRL/HTML download) for the latest 20-F / 40-F."""
    ticker = str(ticker or "").strip().upper()
    if not ticker:
        return None
    _ensure_identity()
    _count("edgar")
    company = EdgarCompany(ticker)
    for form in ("20-F", "40-F"):
        try:
            filings = _recent_filings(company, form, 1)
        except Exception:
            filings = []
        if not filings:
            continue
        filing = filings[0]
        period_end = _filing_period_end_date(filing)
        filed_date = _filing_filed_date(filing)
        accession = str(_filing_accession_number(filing) or "").strip()
        if not accession:
            continue
        return {
            "accession_number": accession,
            "form_type": form,
            "period_end_date": period_end.isoformat() if period_end else None,
            "filed_date": filed_date.isoformat() if filed_date else None,
            "filing": filing,
        }
    return None


def fetch_latest_adr_quarter_metadata(ticker: str) -> dict | None:
    """SEC metadata only for the latest quarter-end 6-K or 10-Q filing."""
    ticker = str(ticker or "").strip().upper()
    if not ticker:
        return None
    _ensure_identity()
    _count("edgar")
    company = EdgarCompany(ticker)
    candidates: list[dict] = []
    for form, limit in (("6-K", MAX_SIXK_FILINGS), ("10-Q", MAX_QUARTERLY_FILINGS)):
        try:
            filings = _recent_filings(company, form, limit)
        except Exception:
            filings = []
        today = _today_utc().date()
        for filing in filings:
            period_end = _filing_period_end_date(filing)
            if period_end is None or period_end.month not in (3, 6, 9, 12):
                continue
            if period_end.day < 20:
                continue
            if period_end > today:
                continue
            accession = str(_filing_accession_number(filing) or "").strip()
            if not accession:
                continue
            filed_date = _filing_filed_date(filing) or date.min
            if filed_date != date.min and period_end > filed_date:
                continue
            candidates.append({
                "accession_number": accession,
                "form_type": form,
                "period_end_date": period_end.isoformat(),
                "filed_date": filed_date.isoformat() if filed_date != date.min else None,
                "filing": filing,
                "_period": period_end,
                "_filed": filed_date,
            })
    if not candidates:
        return None
    latest = max(candidates, key=lambda item: (item["_period"], item["_filed"], item["accession_number"]))
    latest.pop("_period", None)
    latest.pop("_filed", None)
    return latest


def classify_adr_sec_format(conn: sqlite3.Connection, ticker: str,
                            period_end_date: str | None = None) -> str | None:
    """Classify interim SEC format from stored filings for one ticker/period."""
    ticker = str(ticker or "").strip().upper()
    if not period_end_date:
        candidates = conn.execute(
            "SELECT DISTINCT period_end_date FROM sec_filings"
            " WHERE ticker=? AND form_type IN ('6-K','10-Q')"
            " AND period_end_date IS NOT NULL ORDER BY period_end_date DESC",
            (ticker,),
        ).fetchall()
        for candidate in candidates:
            d = _as_date(candidate[0])
            if d is not None and d.month in (3, 6, 9, 12) and d.day >= 20:
                period_end_date = d.isoformat()
                break
    if not period_end_date:
        return None
    rows = conn.execute(
        "SELECT form_type, parse_status, parse_error FROM sec_filings"
        " WHERE ticker=? AND period_end_date=? AND form_type IN ('6-K','10-Q')"
        " ORDER BY filed_date DESC, accession_number DESC",
        (ticker, str(period_end_date)[:10]),
    ).fetchall()
    if not rows:
        return None
    for row in rows:
        form = str(row["form_type"] or "").upper()
        status = str(row["parse_status"] or "").lower()
        error = str(row["parse_error"] or "")
        if status == "parsed":
            if form == "10-Q" or not error or error in ("HTML_6K_TABLE",):
                if error == "HTML_6K_TABLE":
                    return "6K_HTML"
                return "10Q_XBRL"
            if "HTML_6K_TABLE" in error:
                return "6K_HTML"
    if any(
        str(row["parse_status"] or "").lower() in ("skipped", "failed")
        and ("HTML tables failed validation" in str(row["parse_error"] or "")
             or "HTML: no XBRL" in str(row["parse_error"] or ""))
        for row in rows
    ):
        return "6K_IMAGE"
    return None


# ---- Yahoo quarterly fallback (native currency -> Period FX -> USD) --------


def _period_fx_to_usd(currency: str, period_start: date, period_end: date) -> float | None:
    """Average FX over the actual period; USD=1; None when unavailable."""
    currency = str(currency or "").strip().upper()
    if not currency:
        return None
    if currency == "USD":
        return 1.0
    try:
        series = _fx_series(currency, earliest=period_start)
    except Exception:
        series = None
    if series is not None:
        dates, values, _pair = series
        points = [(d, v) for d, v in zip(dates, values) if d is not None and v is not None]
        window = [v for d, v in points if period_start <= d <= period_end]
        if window:
            return float(sum(window) / len(window))
        prior = [v for d, v in points if d <= period_end]
        if prior:
            return float(prior[-1])
    try:
        return fx_rate_to_usd(currency, period_end=period_end)
    except Exception:
        return None


def _yahoo_label_key(value) -> str:
    text = str(value or "").lower()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _pick_yahoo_dataframe_row(df, aliases: tuple[str, ...]):
    if df is None or not hasattr(df, "index") or not len(df):
        return None
    wanted = [_yahoo_label_key(alias) for alias in aliases]
    for item in df.index:
        key = _yahoo_label_key(item)
        if key in wanted:
            return df.loc[item]
    for item in df.index:
        key = _yahoo_label_key(item)
        for alias in wanted:
            if key.startswith(alias + " ") or key.startswith(alias):
                return df.loc[item]
    return None


def _yahoo_series_by_date(series) -> dict[date, float]:
    out: dict[date, float] = {}
    if series is None:
        return out
    try:
        items = list(series.items())
    except Exception:
        return out
    for raw_date, raw_value in items:
        d = _as_date(raw_date)
        value = _num(raw_value)
        if d is None or value is None:
            continue
        out[d] = float(value)
    return out


def _infer_quarter_start(period_end: date, all_periods: list[date]) -> date:
    previous = [p for p in all_periods if p < period_end]
    if previous:
        prior = max(previous)
        gap = (period_end - prior).days
        if 45 <= gap <= 120:
            return prior + timedelta(days=1)
        if 150 <= gap <= 220:
            return prior + timedelta(days=1)
    return period_end - timedelta(days=90)


def fetch_yahoo_quarterly_records(
    ticker: str,
    reporting_currency: str,
    adr_ratio: float = 1.0,
    adr_shares: float | None = None,
    *,
    handle=None,
    conn: sqlite3.Connection | None = None,
    company: dict | None = None,
) -> list[dict]:
    """Fetch yfinance quarterly IS/CF in local currency and convert by Period-FX.

    Raw Yahoo EPS is never used. EPS is derived as Net Income (USD) / ADR shares.
    Share-base resolution is source-tagged (Yahoo ADS never divided by adr_ratio;
    SEC ordinary shares converted once) and guarded by the market-cap sanity band.
    """
    ticker = str(ticker or "").strip().upper()
    handle = handle or yf.Ticker(ticker)
    info: dict = {}
    try:
        _count("yfinance")
        info = _with_retry(f"info {ticker}", lambda: handle.info) or {}
    except Exception:
        info = {}
    income = None
    cashflow = None
    try:
        income = handle.quarterly_income_stmt
    except Exception:
        income = None
    try:
        cashflow = handle.quarterly_cashflow
    except Exception:
        cashflow = None
    currency = str(
        (company or {}).get("reporting_currency")
        or info.get("financialCurrency")
        or reporting_currency
        or "USD"
    ).strip().upper()
    if conn is not None and company is not None:
        share_meta = resolve_adr_eps_share_base(conn, ticker, company, info)
    else:
        share_meta = resolve_adr_eps_share_base(
            None, ticker, company or {}, info,
            primary_shares=adr_shares, primary_source="provided_share_base",
        )
    resolved_shares = share_meta.get("shares")
    if resolved_shares is not None and resolved_shares > 0:
        adr_shares = resolved_shares
    elif adr_shares is None:
        adr_shares = _num(info.get("sharesOutstanding")) or _num(info.get("impliedSharesOutstanding"))
        share_meta = {
            **share_meta,
            "shares": adr_shares,
            "source": share_meta.get("source") or (
                "yahoo_ads" if _num(info.get("sharesOutstanding")) else "yahoo_ads_implied"
            ),
        }

    mappings = (
        ("IS", "revenue", income, ("Total Revenue", "Operating Revenue", "Revenue")),
        ("IS", "net_income", income, ("Net Income", "Net Income Common Stockholders",
                                      "Net Income Applicable To Common Shares",
                                      "Net Income Including Noncontrolling Interests")),
        ("IS", "operating_income", income, ("Operating Income", "EBIT",
                                            "Operating Income Or Loss")),
        ("IS", "gross_profit", income, ("Gross Profit",)),
        ("IS", "cost_of_revenue", income, ("Cost Of Revenue", "Cost Of Sales")),
        ("IS", "pretax_income", income, ("Pretax Income", "Income Before Tax")),
        ("IS", "income_tax_expense", income, ("Tax Provision", "Income Tax Expense")),
        ("CF", "ocf", cashflow, ("Operating Cash Flow",
                                 "Total Cash From Operating Activities",
                                 "Cash Flow From Continuing Operating Activities")),
        ("CF", "capex", cashflow, ("Capital Expenditure", "Capital Expenditures",
                                   "Purchases Of Property Plant And Equipment")),
        ("CF", "stock_based_comp", cashflow, ("Stock Based Compensation",)),
        ("CF", "depreciation_amortization", cashflow, ("Depreciation And Amortization",
                                                       "Depreciation Amortization Depletion")),
    )
    extracted: dict[str, dict[date, float]] = {}
    all_dates: set[date] = set()
    for _stmt, item, frame, aliases in mappings:
        series = _pick_yahoo_dataframe_row(frame, aliases)
        by_date = _yahoo_series_by_date(series)
        extracted[item] = by_date
        all_dates.update(by_date)
    # Net Income is also needed to derive EPS even if not emitted later.
    periods = sorted(all_dates)
    records: list[dict] = []
    for period_end in periods:
        period_start = _infer_quarter_start(period_end, periods)
        duration = (period_end - period_start).days + 1
        period_type = classify_duration(duration)
        if period_type not in ("Q", "H"):
            period_start = period_end - timedelta(days=90)
            duration = (period_end - period_start).days + 1
            period_type = "Q"
        fx = _period_fx_to_usd(currency, period_start, period_end)
        if fx is None or fx <= 0:
            continue
        local_values: dict[str, float] = {}
        usd_values: dict[str, float] = {}
        for _stmt, item, _frame, _aliases in mappings:
            value = extracted.get(item, {}).get(period_end)
            if value is None:
                continue
            if item == "capex":
                value = abs(value)
            local_values[item] = float(value)
            usd_values[item] = float(value) * fx
        net_income_usd = usd_values.get("net_income")
        eps_usd = None
        eps_local = None
        if net_income_usd is not None and adr_shares and adr_shares > 0:
            eps_usd = net_income_usd / float(adr_shares)
            denom = fx * max(float(adr_ratio or 1.0), 1e-12)
            eps_local = eps_usd / denom if denom else None
        if not local_values and eps_usd is None:
            continue
        records.append({
            "period_end": period_end,
            "period_start": period_start,
            "duration_days": duration,
            "period_type": period_type,
            "fx_to_usd": fx,
            "currency": currency,
            "local": local_values,
            "usd": usd_values,
            "eps_local": eps_local,
            "eps_usd": eps_usd,
            "share_base_source": share_meta.get("source"),
            "share_base_switched": bool(share_meta.get("switched")),
            "share_base_sanity_ratio": share_meta.get("sanity_ratio"),
        })
    return records


# ---- Persistence helpers ---------------------------------------------------


def _canonical_has_adr_columns(conn: sqlite3.Connection) -> bool:
    cols = _table_columns(conn, "canonical_financials")
    return {"source", "status", "remark"} <= cols


def _fiscal_year_period(end: date, fye_mmdd: str | None) -> tuple[int, str]:
    parsed = _parse_mmdd(fye_mmdd)
    if parsed is None:
        month, day = 12, 31
        fiscal_year = end.year
        q = (end.month - 1) // 3 + 1
        return fiscal_year, f"Q{q}"
    fye_month, fye_day = parsed
    try:
        fye_this = date(end.year, fye_month, fye_day)
    except ValueError:
        fye_this = date(end.year, fye_month, 28)
    fiscal_year = end.year if end <= fye_this else end.year + 1
    # Quarter number based on months since FYE month.
    months_after = (end.month - fye_month - 1) % 12 + 1
    quarter = (months_after - 1) // 3 + 1
    return fiscal_year, f"Q{quarter}"


def _ensure_yahoo_filing_row(conn: sqlite3.Connection, ticker: str,
                             latest_period: str | None = None,
                             filed_date: date | None = None) -> int:
    accession = f"{ADR_YAHOO_ACCESSION_PREFIX}{ticker}"
    row = conn.execute(
        "SELECT filing_id FROM sec_filings WHERE ticker=? AND accession_number=?",
        (ticker, accession),
    ).fetchone()
    filed = (filed_date or _today_utc().date()).isoformat()
    source_url = f"https://finance.yahoo.com/quote/{ticker}/financials"
    if row is not None:
        conn.execute(
            "UPDATE sec_filings SET filed_date=?, period_end_date=COALESCE(?, period_end_date),"
            " source_url=?, parse_status='parsed', parse_error='Yahoo quarterly fallback',"
            " quality_flags='[\"YAHOO_Q\"]' WHERE filing_id=?",
            (filed, latest_period, source_url, int(row[0])),
        )
        return int(row[0])
    cur = conn.execute(
        "INSERT INTO sec_filings (ticker, accession_number, form_type, is_amendment,"
        " filed_date, period_end_date, duration_days, period_type, fiscal_year,"
        " fiscal_period, source_url, raw_path, parse_status, parse_error, quality_flags)"
        " VALUES (?,?, '6-K', 0, ?, ?, NULL, 'Q', NULL, NULL, ?, NULL, 'parsed',"
        " 'Yahoo quarterly fallback', '[\"YAHOO_Q\"]')",
        (ticker, accession, filed, latest_period, source_url),
    )
    return int(cur.lastrowid)


def _yahoo_item_statement_type(item: str) -> str:
    return "CF" if item in {
        "ocf", "capex", "stock_based_comp", "depreciation_amortization",
    } else "IS"


def _yahoo_row_dict(
    *, ticker: str, filing_id: int, company: dict, record: dict,
    item: str, value_local: float, value_usd: float, fx_to_usd: float,
    source: str, status: str, remark: str | None, filed_date: date,
) -> dict:
    period_end = record["period_end"]
    period_start = record["period_start"]
    fiscal_year, fiscal_period = _fiscal_year_period(
        period_end, company.get("fiscal_year_end")
    )
    unit_basis = "per_share" if item == "eps_diluted" else "currency_amount"
    record_period_type = str(record.get("period_type") or "Q").upper()
    if record_period_type not in ("Q", "H"):
        record_period_type = "Q"
    flags = ["YAHOO_Q"]
    if record_period_type == "H":
        flags.append("YAHOO_H")
    if item == "eps_diluted":
        flags.append("EPS_FROM_NI_ADR_SHARES")
        share_source = str(record.get("share_base_source") or "")
        if "sec_ordinary" in share_source:
            flags.append("EPS_SHARE_BASE_SEC_ORDINARY_TO_ADS")
        elif "yahoo_ads" in share_source:
            flags.append("EPS_SHARE_BASE_YAHOO_ADS")
        if record.get("share_base_switched"):
            flags.append("EPS_SHARE_BASE_SANITY_SWITCH")
    return {
        "ticker": ticker,
        "filing_id": filing_id,
        "statement_type": _yahoo_item_statement_type(item),
        "line_item": item,
        "period_type": record_period_type,
        "period_end_date": period_end.isoformat(),
        "period_start_date": period_start.isoformat(),
        "duration_days": record["duration_days"],
        "fiscal_year": fiscal_year,
        "fiscal_period": fiscal_period,
        "unit_basis": unit_basis,
        "raw_value_local": value_local,
        "value_local": value_local,
        "de_cumulation": "DIRECT_QUARTER",
        "fx_to_usd": fx_to_usd,
        "value_usd": value_usd,
        "reporting_currency": record.get("currency") or company.get("reporting_currency") or "USD",
        "source_taxonomy": "custom",
        "source_tag": "YAHOO_Q",
        "quality_flag": "OK",
        "quality_flags": json.dumps(flags),
        "notes": remark,
        "accounting_standard": company.get("accounting_standard"),
        "filed_date": filed_date.isoformat(),
        "source": source,
        "status": status,
        "remark": remark,
    }


def _latest_sec_20f_period_end(conn: sqlite3.Connection, ticker: str) -> str | None:
    row = conn.execute(
        "SELECT MAX(f.period_end_date) FROM sec_filings f"
        " JOIN canonical_financials c ON c.filing_id=f.filing_id"
        " WHERE c.ticker=? AND f.form_type IN ('20-F','40-F','20-F/A','40-F/A')"
        " AND c.period_type='Y'",
        (ticker,),
    ).fetchone()
    if row and row[0]:
        return str(row[0])[:10]
    row = conn.execute(
        "SELECT MAX(period_end_date) FROM sec_filings"
        " WHERE ticker=? AND form_type IN ('20-F','40-F','20-F/A','40-F/A')",
        (ticker,),
    ).fetchone()
    return str(row[0])[:10] if row and row[0] else None


def _store_yahoo_records(
    conn: sqlite3.Connection, ticker: str, company: dict, records: list[dict],
    *, items: tuple[str, ...] | None = None,
    remark: str = ADR_REMARK_YAHOO,
    supersede_sec_interim: bool = False,
    source: str = "YAHOO_Q",
) -> dict:
    """UPSERT Yahoo quarterly records into canonical_financials.

    Periods at or before the latest SEC annual period are stored as SUPERSEDED;
    rows newer than FY stay ACTIVE. SEC_20F FY rows are never overwritten.
    """
    if not records:
        return {"rows": 0, "periods": 0}
    ticker = str(ticker or "").strip().upper()
    fye = _latest_sec_20f_period_end(conn, ticker)
    latest_period = max(record["period_end"] for record in records).isoformat()
    filed = _today_utc().date()
    filing_id = _ensure_yahoo_filing_row(conn, ticker, latest_period, filed)
    rows = 0
    periods = 0
    for record in records:
        period_end = record["period_end"]
        period_text = period_end.isoformat()
        status = "SUPERSEDED" if fye and period_text <= fye else "ACTIVE"
        if supersede_sec_interim:
            conn.execute(
                "UPDATE canonical_financials SET status='SUPERSEDED'"
                " WHERE ticker=? AND period_end_date=? AND period_type IN ('Q','H')"
                " AND COALESCE(source,'') NOT IN ('YAHOO_Q','SEC_20F')",
                (ticker, period_text),
            )
        written_any = False
        local = record.get("local") or {}
        usd = record.get("usd") or {}
        for item in (items or (*local.keys(), "eps_diluted")):
            if item == "eps_diluted":
                if record.get("eps_usd") is None or record.get("eps_local") is None:
                    continue
                value_local = float(record["eps_local"])
                value_usd = float(record["eps_usd"])
            else:
                if item not in local:
                    continue
                value_local = float(local[item])
                value_usd = float(usd.get(item, value_local * record["fx_to_usd"]))
            row = _yahoo_row_dict(
                ticker=ticker, filing_id=filing_id, company=company, record=record,
                item=item, value_local=value_local, value_usd=value_usd,
                fx_to_usd=float(record["fx_to_usd"]), source=source, status=status,
                remark=remark, filed_date=filed,
            )
            if _upsert_canonical(conn, row):
                rows += 1
                written_any = True
        if written_any:
            periods += 1
    return {"rows": rows, "periods": periods, "filing_id": filing_id}


def _mark_hybrid_remark(conn: sqlite3.Connection, ticker: str,
                        period_end: str, remark: str) -> None:
    if not _canonical_has_adr_columns(conn):
        return
    conn.execute(
        "UPDATE canonical_financials SET remark=?"
        " WHERE ticker=? AND period_end_date=? AND status='ACTIVE'"
        " AND COALESCE(source,'') <> 'YAHOO_Q'",
        (remark, ticker, period_end),
    )


def _mark_sec_rows_source(conn: sqlite3.Connection, ticker: str,
                          period_end: str) -> None:
    if not _canonical_has_adr_columns(conn):
        return
    conn.execute(
        "UPDATE canonical_financials SET source='SEC_20F', status='ACTIVE'"
        " WHERE ticker=? AND period_end_date=? AND period_type IN ('Y','Q','H','9M')"
        " AND filing_id IN (SELECT filing_id FROM sec_filings WHERE ticker=?"
        "   AND form_type IN ('20-F','40-F','20-F/A','40-F/A'))",
        (ticker, period_end, ticker),
    )
    conn.execute(
        "UPDATE canonical_financials SET source='SEC_20F', status='ACTIVE'"
        " WHERE ticker=? AND statement_type='BS' AND period_end_date=?"
        " AND filing_id IN (SELECT filing_id FROM sec_filings WHERE ticker=?"
        "   AND form_type IN ('20-F','40-F','20-F/A','40-F/A'))",
        (ticker, period_end, ticker),
    )


def _load_canonical_facts_from_db(conn: sqlite3.Connection, ticker: str) -> list[CanonicalFact]:
    ticker = str(ticker or "").strip().upper()
    has_adr = _canonical_has_adr_columns(conn)
    cols = (
        "financial_id, ticker, filing_id, statement_type, line_item, period_type,"
        " period_end_date, period_start_date, duration_days, fiscal_year,"
        " fiscal_period, unit_basis, raw_value_local, value_local, de_cumulation,"
        " fx_to_usd, value_usd, reporting_currency, source_taxonomy, source_tag,"
        " quality_flags, notes, accounting_standard, filed_date"
        + (", source, status, remark" if has_adr else "")
    )
    rows = conn.execute(
        f"SELECT {cols} FROM canonical_financials WHERE ticker=?",
        (ticker,),
    ).fetchall()
    facts: list[CanonicalFact] = []
    for row in rows:
        data = dict(row)
        flags = data.get("quality_flags") or "[]"
        try:
            flag_tuple = tuple(json.loads(flags))
        except Exception:
            flag_tuple = ()
        facts.append(CanonicalFact(
            ticker=data["ticker"],
            filing_id=int(data["filing_id"] or 0),
            statement_type=data["statement_type"],
            line_item=data["line_item"],
            period_type=data["period_type"],
            period_end_date=_as_date(data["period_end_date"]),
            period_start_date=_as_date(data["period_start_date"]),
            duration_days=data["duration_days"],
            fiscal_year=int(data["fiscal_year"] or 0),
            fiscal_period=data["fiscal_period"],
            unit_basis=data["unit_basis"],
            raw_value_local=data["raw_value_local"],
            value_local=data["value_local"],
            de_cumulation=data["de_cumulation"] or "NONE",
            fx_to_usd=float(data["fx_to_usd"] or 1.0),
            value_usd=data["value_usd"],
            reporting_currency=data["reporting_currency"],
            source_taxonomy=data["source_taxonomy"],
            source_tag=data["source_tag"],
            quality_flags=flag_tuple,
            notes=data["notes"],
            accounting_standard=data["accounting_standard"] or "US_GAAP",
            filed_date=_as_date(data["filed_date"]),
            source=data.get("source") if has_adr else None,
            status=(data.get("status") if has_adr else "ACTIVE") or "ACTIVE",
            remark=data.get("remark") if has_adr else None,
        ))
    return facts


def ttm_source_remark(conn: sqlite3.Connection, ticker: str) -> str | None:
    """Remark for TTM cards/AI context when YAHOO_Q participates, else None."""
    if not _canonical_has_adr_columns(conn):
        return None
    ticker = str(ticker or "").strip().upper()
    rows = conn.execute(
        "SELECT DISTINCT remark, source FROM canonical_financials"
        " WHERE ticker=? AND status='ACTIVE' AND source='YAHOO_Q'"
        " AND remark IS NOT NULL AND TRIM(remark) <> ''",
        (ticker,),
    ).fetchall()
    remarks = {str(row["remark"]).strip() for row in rows if row["remark"]}
    if not remarks:
        return None
    if ADR_REMARK_HYBRID in remarks:
        return ADR_REMARK_HYBRID
    if ADR_REMARK_YAHOO in remarks:
        return ADR_REMARK_YAHOO
    return sorted(remarks)[0]


def recompute_adr_metrics(conn: sqlite3.Connection, ticker: str) -> dict:
    ticker = str(ticker or "").strip().upper()
    company = conn.execute(
        "SELECT ticker, capital_model, fiscal_year_end FROM companies WHERE ticker=?",
        (ticker,),
    ).fetchone()
    if company is None:
        return {"ok": False, "reason": "company_not_found"}
    facts = _load_canonical_facts_from_db(conn, ticker)
    if not facts:
        return {"ok": False, "reason": "no_facts"}
    rows, debug = compute_fundamental_metrics(ticker, company["capital_model"], facts)
    remark = ttm_source_remark(conn, ticker)
    for row in rows:
        payload = json.loads(row["inputs_json"])
        if remark:
            payload["remark"] = remark
            row["inputs_json"] = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        _upsert_metric(conn, row)
    return {"ok": True, "metrics": len(rows), "remark": remark, "debug": debug}


def _safe_recompute_adr_metrics(conn: sqlite3.Connection, ticker: str) -> dict:
    try:
        return recompute_adr_metrics(conn, ticker)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}


def _db_latest_annual_accession(conn: sqlite3.Connection, ticker: str) -> tuple[str | None, str | None]:
    row = conn.execute(
        "SELECT accession_number, period_end_date FROM sec_filings"
        " WHERE ticker=? AND form_type IN ('20-F','40-F','20-F/A','40-F/A')"
        " ORDER BY filed_date DESC, accession_number DESC LIMIT 1",
        (ticker,),
    ).fetchone()
    if row is None:
        return None, None
    return str(row[0]), (str(row[1])[:10] if row[1] else None)


def gate4_scale_ok(value_usd: float | None, latest_fy_usd: float | None) -> bool:
    """Reject scale errors >5.0x or <0.2x versus latest FY / 4.

    Used by Gate 4 for revenue only; see ``_gate4_candidate_scale_ok``.
    """
    if value_usd is None:
        return False
    if latest_fy_usd is None or latest_fy_usd <= 0:
        return True
    baseline = latest_fy_usd / 4.0
    if baseline <= 0:
        return True
    ratio = abs(float(value_usd)) / baseline
    return 0.2 <= ratio <= 5.0


def gate4_twelve_month_complete(periods: list[tuple[date, date, str]]) -> bool:
    if not periods:
        return False
    types = {str(p[2]).upper() for p in periods}
    if "Y" in types and any(t in ("Q", "9M", "H") for t in types):
        return True
    quarters = sorted(
        (p for p in periods if str(p[2]).upper() == "Q"), key=lambda p: p[1]
    )
    if len(quarters) >= 4:
        window = quarters[-4:]
        contiguous = True
        for prev, cur in zip(window, window[1:]):
            if not (1 <= (cur[0] - prev[1]).days <= 10):
                contiguous = False
                break
        if contiguous:
            return True
    halves = sorted(
        (p for p in periods if str(p[2]).upper() == "H"), key=lambda p: p[1]
    )
    if len(halves) >= 2:
        window = halves[-2:]
        gap_ok = 1 <= (window[-1][0] - window[0][1]).days <= 10
        span_days = (window[-1][1] - window[0][0]).days + 1
        durations_ok = all(
            150 <= (p[1] - p[0]).days + 1 <= 220 for p in window
        )
        return bool(gap_ok and durations_ok and 330 <= span_days <= 400)
    return False


def _record_period_type(record: dict) -> str:
    explicit = str(record.get("period_type") or "").upper()
    if explicit in ("Q", "H", "9M", "Y"):
        return explicit
    start = _as_date(record.get("period_start"))
    end = _as_date(record.get("period_end"))
    if start and end:
        classified = classify_duration((end - start).days + 1)
        if classified in ("Q", "H", "9M", "Y"):
            return classified
    return "Q"


def _records_periods(records: list[dict]) -> list[tuple[date, date, str]]:
    out: list[tuple[date, date, str]] = []
    for record in records or []:
        start = _as_date(record.get("period_start"))
        end = _as_date(record.get("period_end"))
        if not start or not end:
            continue
        out.append((start, end, _record_period_type(record)))
    return out


def _gate4_candidate_scale_ok(conn: sqlite3.Connection, ticker: str,
                              record: dict) -> tuple[bool, str | None]:
    """Gate 4 currency/unit-scale guard applies to revenue only.

    Net income (and OCF) can swing naturally or approach zero, so they are
    not scale-rejected; revenue scale still catches currency/unit mistakes.
    """
    usd = record.get("usd") or {}
    for item in ("revenue",):
        value = usd.get(item)
        if value is None:
            continue
        baseline = _adr_latest_fy_value(conn, ticker, item)
        if baseline is not None and not gate4_scale_ok(value, baseline):
            return False, item
    return True, None


def _yahoo_vs_sec_interim_mismatch(conn: sqlite3.Connection, ticker: str,
                                   records: list[dict]) -> str | None:
    """H4 (Round 5.0): เทียบยอดขายสะสมของ Yahoo quarters กับ SEC interim (H/9M)
    งวดเดียวกัน ±5% — เฉพาะเมื่อ quarters ครอบคลุมเต็ม window ของ SEC เท่านั้น
    (ครอบไม่ครบ → skip, คืน None ไม่ reject เพื่อไม่ให้ reject เกินเหตุ)."""
    yahoo_q: list[tuple[dict, date, date]] = []
    for r in records or []:
        if _record_period_type(r).upper() != "Q":
            continue
        s = _as_date(r.get("period_start"))
        e = _as_date(r.get("period_end"))
        if s is not None and e is not None:
            yahoo_q.append((r, s, e))
    if not yahoo_q:
        return None
    sec_rows = conn.execute(
        "SELECT period_start_date, period_end_date, value_usd FROM canonical_financials"
        " WHERE ticker=? AND statement_type='IS' AND line_item='revenue'"
        " AND period_type IN ('H','9M') AND value_usd IS NOT NULL"
        " AND (source IS NULL OR source IN ('SEC_6K','SEC_20F','SEC_10Q'))",
        (ticker,),
    ).fetchall()
    for row in sec_rows:
        sec_s = _as_date(row["period_start_date"])
        sec_e = _as_date(row["period_end_date"])
        sec_value = float(row["value_usd"])
        if sec_s is None or sec_e is None or sec_value <= 0:
            continue
        cover = [(r, s, e) for (r, s, e) in yahoo_q if s >= sec_s and e <= sec_e]
        cover.sort(key=lambda item: item[1])
        if not cover:
            continue
        if cover[0][1] != sec_s or cover[-1][2] != sec_e:
            continue  # ครอบไม่เต็ม window → skip
        contiguous = all(
            prev_e + timedelta(days=1) == next_s
            for (_pr, _ps, prev_e), (_nr, next_s, _ne) in zip(cover, cover[1:])
        )
        if not contiguous:
            continue  # มีงวดขาด → skip
        yahoo_sum = sum(float((r.get("usd") or {}).get("revenue") or 0.0) for r, _s, _e in cover)
        if yahoo_sum > 0 and abs(yahoo_sum / sec_value - 1.0) > 0.05:
            return "revenue"
    return None


def _gate4_records_check(conn: sqlite3.Connection, ticker: str,
                         records: list[dict]) -> tuple[bool, bool, str | None]:
    complete = gate4_twelve_month_complete(_records_periods(records))
    for record in records or []:
        ok, item = _gate4_candidate_scale_ok(conn, ticker, record)
        if not ok:
            return complete, False, item
    # H4: เทียบยอดสะสม Yahoo vs SEC interim ±5% (เฉพาะที่ครอบเต็ม window)
    mismatch = _yahoo_vs_sec_interim_mismatch(conn, ticker, records)
    if mismatch:
        return complete, False, f"SEC_INTERIM_MISMATCH:{mismatch}"
    return complete, True, None


def _adr_latest_fy_value(conn: sqlite3.Connection, ticker: str, item: str) -> float | None:
    row = conn.execute(
        "SELECT value_usd FROM canonical_financials WHERE ticker=? AND statement_type='IS'"
        " AND line_item=? AND period_type='Y' AND value_usd IS NOT NULL"
        " ORDER BY period_end_date DESC LIMIT 1",
        (ticker, item),
    ).fetchone()
    return float(row[0]) if row and row[0] is not None else None


def _adr_facts_cover_twelve_months(facts: list[CanonicalFact]) -> bool:
    periods = [
        (f.period_start_date, f.period_end_date, f.period_type)
        for f in facts
        if f.statement_type in ("IS", "CF") and f.period_start_date and f.period_type in ("Q", "H", "9M", "Y")
        and str(getattr(f, "status", "ACTIVE") or "ACTIVE").upper() != "SUPERSEDED"
    ]
    return gate4_twelve_month_complete(periods)


def _adr_core_lines(facts: list[CanonicalFact] | None = None) -> set[str]:
    return {"revenue", "net_income", "ocf"}


def _fact_items_for_period(conn: sqlite3.Connection, ticker: str,
                           period_end: str) -> dict[str, dict]:
    has_adr = _canonical_has_adr_columns(conn)
    source_col = ", source, status, remark" if has_adr else ""
    rows = conn.execute(
        f"SELECT line_item, value_usd, filing_id{source_col} FROM canonical_financials"
        " WHERE ticker=? AND period_end_date=? AND period_type IN ('Q','H')"
        " AND statement_type IN ('IS','CF') AND value_usd IS NOT NULL",
        (ticker, period_end),
    ).fetchall()
    out: dict[str, dict] = {}
    for row in rows:
        item = str(row["line_item"])
        source = row["source"] if has_adr else None
        status = row["status"] if has_adr else "ACTIVE"
        if item not in out or source == "SEC_6K":
            out[item] = dict(row)
    return out


def _adr_latest_quarter_from_db(conn: sqlite3.Connection, ticker: str) -> str | None:
    prefix = "COALESCE(source,'') IN ('SEC_6K','SEC_10Q')" if _canonical_has_adr_columns(conn) else "1=1"
    row = conn.execute(
        f"SELECT MAX(period_end_date) FROM canonical_financials"
        f" WHERE ticker=? AND period_type IN ('Q','H') AND {prefix}"
        f" AND statement_type IN ('IS','CF') AND value_usd IS NOT NULL",
        (ticker,),
    ).fetchone()
    return str(row[0])[:10] if row and row[0] else None


def _adr_ingest_20f_if_needed(conn: sqlite3.Connection, ticker: str,
                              company: dict, latest_20f: dict) -> dict:
    """Ensure latest 20-F FY facts exist in SQL, mark them ACTIVE/SEC_20F."""
    period_end = str(latest_20f.get("period_end_date") or "")[:10]
    accession = str(latest_20f.get("accession_number") or "")
    if not period_end:
        return {"updated": False, "reason": "no_period_end"}
    existing = conn.execute(
        "SELECT COUNT(*) FROM canonical_financials c JOIN sec_filings f"
        " ON f.filing_id=c.filing_id WHERE c.ticker=? AND f.form_type IN ('20-F','40-F')"
        " AND c.period_end_date=? AND c.period_type='Y' AND c.line_item='revenue'",
        (ticker, period_end),
    ).fetchone()[0]
    refreshed = False
    if not existing:
        # Real new annual filing: reuse the existing full SEC pipeline (only
        # runs on the rare new-20-F transition), then re-label provenance.
        try:
            conn.commit()
        except Exception:
            pass
        try:
            pipeline_registry_sec(ticker, force_refresh=True)
            refreshed = True
        except Exception as exc:
            return {"updated": False, "error": f"{type(exc).__name__}: {exc}"[:200]}
        try:
            conn.execute("BEGIN IMMEDIATE")
        except Exception:
            pass
    _mark_sec_rows_source(conn, ticker, period_end)
    # Supersede Yahoo quarters at or before the annual period; keep newer active
    # and retain superseded rows for FY + YTD - YTD-prev formulas.
    conn.execute(
        "UPDATE canonical_financials SET status='SUPERSEDED'"
        " WHERE ticker=? AND source='YAHOO_Q' AND period_end_date <= ?",
        (ticker, period_end),
    )
    updated = conn.execute(
        "UPDATE canonical_financials SET source='SEC_20F', status='ACTIVE'"
        " WHERE ticker=? AND period_end_date=? AND period_type='Y'"
        " AND filing_id IN (SELECT filing_id FROM sec_filings WHERE ticker=?"
        "  AND form_type IN ('20-F','40-F','20-F/A','40-F/A'))",
        (ticker, period_end, ticker),
    ).rowcount
    return {"updated": True, "refreshed": refreshed, "period_end": period_end,
            "accession": accession, "annual_rows": updated}


# ---- Public auto sync ------------------------------------------------------


def _sync_company_fye_from_adr_state(
    conn: sqlite3.Connection,
    ticker: str,
    company: dict,
    fye_mmdd: str | None,
) -> bool:
    """Backfill companies.fiscal_year_end from adr_sync_state when NULL."""
    if not fye_mmdd or company.get("fiscal_year_end"):
        return False
    try:
        cur = conn.execute(
            "UPDATE companies SET fiscal_year_end=?,"
            " fiscal_year_end_source='adr_sync_state',"
            " updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')"
            " WHERE ticker=? AND (fiscal_year_end IS NULL OR TRIM(fiscal_year_end)='')",
            (fye_mmdd, ticker.upper()),
        )
    except Exception:
        return False
    if cur.rowcount:
        company["fiscal_year_end"] = fye_mmdd
        company["fiscal_year_end_source"] = "adr_sync_state"
        return True
    return False


def apply_adr_fallback_reasons(
    conn: sqlite3.Connection | None,
    ticker: str,
    gate_errors: Sequence[str] | None = None,
    *,
    db_path=None,
) -> int:
    """Persist concise fallback reason fields onto latest metric payloads."""
    ticker = str(ticker or "").strip().upper()
    if not ticker:
        return 0
    owns = conn is None
    if owns:
        conn = get_connection(db_path) if db_path is not None else get_connection()
    try:
        company = conn.execute(
            "SELECT ticker FROM companies WHERE ticker=?", (ticker,)
        ).fetchone()
        if company is None:
            return 0
        facts = _load_canonical_facts_from_db(conn, ticker)
        if not facts:
            return 0
        from src.calc_engine import build_fallback_reason
        gate_tokens = ("GATE4_SCALE_REJECTED", "MKT_CAP", "GATE4_INCOMPLETE_12M")
        gate_list = [
            str(err) for err in (gate_errors or [])
            if any(tok in str(err).upper() for tok in gate_tokens)
        ]
        rows = conn.execute(
            "SELECT rowid AS metric_rowid, metric_name, status, na_reason,"
            " period_end_date, inputs_json"
            " FROM fundamental_metrics WHERE ticker=?"
            " AND (status IS NULL OR status != 'SUPERSEDED')"
            " ORDER BY computed_at DESC, rowid DESC",
            (ticker,),
        ).fetchall()
        seen: set[str] = set()
        updated = 0
        for row in rows:
            metric_name = str(row["metric_name"] or "")
            if not metric_name or metric_name in seen:
                continue
            seen.add(metric_name)
            try:
                payload = json.loads(row["inputs_json"] or "{}")
            except (TypeError, ValueError):
                payload = {}
            existing_code = str(payload.get("fallback_code") or "").upper()
            effective_gate = list(gate_list)
            if not effective_gate and existing_code in gate_tokens:
                effective_gate = [existing_code]
            fallback = build_fallback_reason(
                metric_name, row["status"], row["na_reason"],
                payload.get("ttm_method"), facts,
                ttm_period_end=payload.get("ttm_period_end") or row["period_end_date"],
                gate_errors=effective_gate,
            )
            if not fallback:
                continue
            new_fields = {
                "fallback_code": fallback.get("code"),
                "fallback_reason": fallback.get("reason"),
                "fallback_advice": fallback.get("advice"),
                "fallback_message": fallback.get("message"),
                "fallback_line": fallback.get("fallback_line"),
                "fallback_missing_periods": fallback.get("fallback_missing_periods") or [],
                "fallback_available_periods": fallback.get("fallback_available_periods"),
                "fallback_required_periods": fallback.get("fallback_required_periods"),
            }
            changed = False
            for key, value in new_fields.items():
                if payload.get(key) != value:
                    payload[key] = value
                    changed = True
            as_reported = payload.get("as_reported")
            if isinstance(as_reported, dict):
                for key, value in new_fields.items():
                    if as_reported.get(key) != value:
                        as_reported[key] = value
                        changed = True
            if changed:
                conn.execute(
                    "UPDATE fundamental_metrics SET inputs_json=? WHERE rowid=?",
                    (json.dumps(payload, ensure_ascii=False, sort_keys=True), row["metric_rowid"]),
                )
                updated += 1
        if owns:
            conn.commit()
        return updated
    finally:
        if owns and conn is not None:
            conn.close()


def _begin_immediate(conn: sqlite3.Connection) -> None:
    """H3 (Round 5.0): เปิด write transaction แบบ IMMEDIATE ถ้ายังไม่เปิดอยู่ —
    เพื่อกันไม่ให้ network I/O วิ่งค้างอยู่ใต้ write lock (database is locked)."""
    if not conn.in_transaction:
        conn.execute("BEGIN IMMEDIATE")


def _commit_if_open(conn: sqlite3.Connection) -> None:
    """H3: ปิด transaction ที่ค้าง (DML ใน autocommit-mode) ก่อนเข้าโซน network."""
    if conn.in_transaction:
        conn.commit()


def _purge_yahoo_rows_for_ticker(conn: sqlite3.Connection, ticker: str) -> int:
    """H4 (Round 5.0): ลบแถว YAHOO_Q ค้างเก่าทั้งหมดของ ticker — ใช้เมื่อ GATE4 พบว่า
    Yahoo quarters ขัดแย้ง SEC interim (≥±5%) เพื่อให้ TTM ถอยกลับไปใช้ SEC ล้วน
    (HALVES/QUARTERS จาก 6-K/20-F) แทนการผสมงวดจากสองแหล่ง."""
    cur = conn.execute(
        "DELETE FROM canonical_financials WHERE ticker=? AND COALESCE(source,'')='YAHOO_Q'",
        (ticker,),
    )
    return cur.rowcount


def _supersede_stale_ttm_rows(conn: sqlite3.Connection, ticker: str) -> int:
    """H4: หลัง purge + recompute ให้เหลือ ACTIVE แถวเดียวต่อ (ticker, ttm metric)
    — แถว ttm ที่ถูก recompute ล่าสุด (computed_at ใหม่สุด) ชนะ แถวเก่าถูก SUPERSEDED."""
    superseded = 0
    for (metric_name,) in conn.execute(
        "SELECT DISTINCT metric_name FROM fundamental_metrics"
        " WHERE ticker=? AND metric_name LIKE 'ttm%'",
        (ticker,),
    ):
        newest = conn.execute(
            "SELECT rowid FROM fundamental_metrics WHERE ticker=? AND metric_name=?"
            " AND (status IS NULL OR status != 'SUPERSEDED')"
            " ORDER BY computed_at DESC, rowid DESC LIMIT 1",
            (ticker, metric_name),
        ).fetchone()
        if newest is None:
            continue
        cur = conn.execute(
            "UPDATE fundamental_metrics SET status='SUPERSEDED'"
            " WHERE ticker=? AND metric_name=? AND rowid != ?"
            " AND (status IS NULL OR status != 'SUPERSEDED')",
            (ticker, metric_name, newest[0]),
        )
        superseded += cur.rowcount
    return superseded


def _adr_backfill_spec() -> dict[str, tuple[str, str]]:
    """Round 5.1 (Step 1): line items ที่ backfill ได้จาก Yahoo — คีย์ตรงกับ local
    keys ของ Yahoo records + 'eps_diluted' (per-ADR, fx×ratio โดย _yahoo_row_dict)."""
    return {
        "revenue": ("IS", "revenue"),
        "net_income": ("IS", "net_income"),
        "eps_diluted": ("IS", "eps_diluted"),
        "ocf": ("CF", "ocf"),
        "capex": ("CF", "capex"),
    }


def _missing_adr_quarter_items(conn: sqlite3.Connection, ticker: str,
                                yahoo_records: list[dict] | None) -> dict[tuple[date, date], list[str]]:
    """Round 5.1 (Step 1): หา (งวด Q, รายการที่ขาด) ในหน้าต่าง 4 ไตรมาสล่าสุด —
    anchor = period_end ล่าสุดของ Q ที่มาจาก SEC; ไม่มี SEC Q → {} (guard ข้าม
    semiannual filer เช่น MUFG). รายการที่ SEC มีแถวแล้วจะไม่ถูกแตะ (ไม่เขียนทับ)."""
    q_rows = conn.execute(
        "SELECT period_start_date, period_end_date, statement_type, line_item,"
        " COALESCE(source,'') AS source"
        " FROM canonical_financials WHERE ticker=? AND period_type='Q'"
        " AND COALESCE(status,'ACTIVE') != 'SUPERSEDED'",
        (ticker,),
    ).fetchall()
    sec_ends = sorted({
        _as_date(r["period_end_date"])
        for r in q_rows
        if r["line_item"] == "revenue"
        and str(r["source"] or "").startswith("SEC")
        and _as_date(r["period_end_date"]) is not None
    })
    if not sec_ends:
        return {}
    anchor = sec_ends[-1]
    window_start = anchor - timedelta(days=364)
    existing = {
        (_as_date(r["period_start_date"]), _as_date(r["period_end_date"]),
         r["statement_type"], r["line_item"])
        for r in q_rows
    }
    missing: dict[tuple[date, date], list[str]] = {}
    for rec in yahoo_records or []:
        s = _as_date(rec.get("period_start"))
        e = _as_date(rec.get("period_end"))
        if s is None or e is None or e > anchor or s < window_start:
            continue
        items = [
            item for item, (stmt, line) in _adr_backfill_spec().items()
            if (s, e, stmt, line) not in existing
        ]
        if items:
            missing[(s, e)] = items
    return missing


def _adr_quarter_coverage_short(conn: sqlite3.Connection, ticker: str) -> bool:
    """Round 5.1 (Step 1): True เมื่อ SEC Q (revenue sentinel) ครอบ <4 งวดใน 12 เดือน
    ล่าสุด — ใช้ตัดสินว่าต้อง fetch Yahoo มาหา quarters ที่ขาดหรือไม่ (กัน fetch
    เกินจำเป็น; semiannual filer / ไม่มี SEC Q → False)."""
    q_rows = conn.execute(
        "SELECT period_end_date, COALESCE(source,'') AS source"
        " FROM canonical_financials WHERE ticker=? AND statement_type='IS'"
        " AND period_type='Q' AND line_item='revenue'"
        " AND COALESCE(status,'ACTIVE') != 'SUPERSEDED'",
        (ticker,),
    ).fetchall()
    sec_ends = sorted({
        _as_date(r["period_end_date"])
        for r in q_rows
        if str(r["source"] or "").startswith("SEC")
        and _as_date(r["period_end_date"]) is not None
    })
    if not sec_ends:
        return False  # semiannual filer / ไม่มี SEC Q → ไม่ต้อง backfill
    anchor = sec_ends[-1]
    window_start = anchor - timedelta(days=364)
    return len([e for e in sec_ends if e >= window_start]) < 4


def _adr_quarter_backfill(conn: sqlite3.Connection, ticker: str, company,
                          records: list[dict], result: dict) -> tuple[int, list[dict]]:
    """Round 5.1 (Step 1): Hybrid Quarter Backfill — ในหน้าต่าง 4 ไตรมาสล่าสุด
    เติมรายการที่ขาด (revenue/net_income/eps/ocf/capex) จาก Yahoo ภายใต้ GATE4
    แบบต่อรายการต่อไตรมาส (ไม่เขียนทับแถว SEC; semiannual filer ไม่มี SEC Q →
    ข้าม เช่น MUFG ยังคง HALVES).
    คืน (rows_written, records) — records อาจถูก fetch เพิ่ม (network นอก TX)."""
    missing_items = _missing_adr_quarter_items(conn, ticker, records)
    if missing_items or (not records and _adr_quarter_coverage_short(conn, ticker)):
        if not records:
            records = _fetch_yahoo_records_for_adr(conn, ticker, company)  # network นอก TX
        missing_items = _missing_adr_quarter_items(conn, ticker, records)
        if missing_items:
            candidate_records = [
                r for r in records
                if (_as_date(r.get("period_start")), _as_date(r.get("period_end")))
                in missing_items
            ]
            scale_ok, bad_item = True, None
            for _rec in candidate_records:
                scale_ok, bad_item = _gate4_candidate_scale_ok(conn, ticker, _rec)
                if not scale_ok:
                    break
            if scale_ok:
                # GATE4 ±5% เทียบ SEC interim (full-window rule — ไม่ครอบครบ → skip)
                interim_bad = _yahoo_vs_sec_interim_mismatch(conn, ticker, candidate_records)
                if interim_bad:
                    scale_ok, bad_item = False, f"SEC_INTERIM_MISMATCH:{interim_bad}"
            if not scale_ok:
                result["errors"].append(f"GATE4_SCALE_REJECTED:{bad_item}")
            else:
                _begin_immediate(conn)
                total = 0
                for _rec in candidate_records:
                    _items = missing_items[
                        (_as_date(_rec.get("period_start")), _as_date(_rec.get("period_end")))
                    ]
                    stored = _store_yahoo_records(
                        conn, ticker, company, [_rec],
                        items=tuple(_items),
                        remark=ADR_REMARK_HYBRID, source="YAHOO_Q",
                    )
                    total += stored["rows"]
                result["quarter_backfill"] = total
                conn.commit()
                return total, records
    return 0, records


def _auto_sync_adr_impl(
    ticker: str,
    *,
    force: bool = False,
    now: datetime | None = None,
    db_path=None,
) -> dict:
    """Automated ADR sync: 20-F trigger + adaptive polling + Lean 4-Gate.

    Read-only for US tickers. For ADR/FPI companies updates adr_sync_state and
    canonical_financials metadata/fallback rows; SEC 20-F FY facts always win.
    """
    ticker = str(ticker or "").strip().upper()
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    stamp = current.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    result: dict = {
        "ticker": ticker, "ok": True, "skipped": False, "reason": None,
        "gate": None, "remark": None, "updated": False, "errors": [],
    }
    if not ticker:
        return {**result, "ok": False, "reason": "ticker_required"}
    conn = None
    try:
        conn = get_connection(db_path) if db_path is not None else get_connection()
        try:
            company_row = conn.execute(
                "SELECT * FROM companies WHERE upper(ticker)=?", (ticker,)
            ).fetchone()
        except Exception:
            company_row = None
        if company_row is None:
            return {**result, "ok": False, "reason": "company_not_found"}
        company = dict(company_row)
        if str(company.get("security_type") or "").upper() != "ADR":
            return {**result, "skipped": True, "reason": "not_adr"}

        state = _get_adr_sync_state(conn, ticker)
        fye_mmdd = (
            state.get("fye_mmdd")
            or company.get("fiscal_year_end")
            or fye_mmdd_from_date(state.get("last_20f_period_end"))
        )
        if _sync_company_fye_from_adr_state(conn, ticker, company, fye_mmdd):
            conn.commit()
        if not force and not _adr_poll_due(state, fye_mmdd, current):
            return {**result, "skipped": True, "reason": "poll_not_due",
                    "state": state}
        # H3: ไม่เปิด BEGIN IMMEDIATE ที่นี่อีกต่อไป — ทุกสาขาเปิด TX เฉพาะตอนเขียน
        # 1) Automated 20-F trigger (metadata only until accession changes).
        latest_20f = latest_20f_meta = None
        try:
            latest_20f_meta = fetch_latest_adr_annual_metadata(ticker)
        except Exception as exc:
            result["errors"].append(f"20F metadata: {type(exc).__name__}: {exc}"[:200])
        if latest_20f_meta:
            if latest_20f_meta.get("period_end_date"):
                fye_mmdd = fye_mmdd_from_date(latest_20f_meta["period_end_date"]) or fye_mmdd
            if not state.get("last_20f_accession") and latest_20f_meta.get("accession_number"):
                # Bootstrap existing DBs: if the latest 20-F is already stored,
                # treat it as baseline instead of firing a false new-20-F event.
                db_acc, db_period = _db_latest_annual_accession(conn, ticker)
                if db_acc == latest_20f_meta.get("accession_number"):
                    _begin_immediate(conn)
                    _upsert_adr_sync_state(
                        conn, ticker,
                        last_20f_accession=db_acc,
                        last_20f_period_end=latest_20f_meta.get("period_end_date") or db_period,
                        fye_mmdd=fye_mmdd,
                    )
                    _commit_if_open(conn)
                    state = _get_adr_sync_state(conn, ticker)
            if latest_20f_meta.get("accession_number") != state.get("last_20f_accession"):
                outcome = _adr_ingest_20f_if_needed(conn, ticker, company, latest_20f_meta)
                result["gate"] = "20F_TRIGGER"
                result["updated"] = bool(outcome.get("updated"))
                if outcome.get("error"):
                    result["errors"].append(outcome["error"])
                # H3: เขียน follow-up ทั้งหมดใน TX เดียว (ingest อาจเปิด TX ไว้เองแล้ว)
                _begin_immediate(conn)
                _upsert_adr_sync_state(
                    conn, ticker,
                    fye_mmdd=fye_mmdd,
                    sec_format_type=None,  # re-check format only when new 20-F appears
                    last_20f_accession=latest_20f_meta.get("accession_number"),
                    last_20f_period_end=latest_20f_meta.get("period_end_date"),
                    last_sec_check_at=stamp,
                )
                _sync_company_fye_from_adr_state(conn, ticker, company, fye_mmdd)
                _safe_recompute_adr_metrics(conn, ticker)
                # Per spec, Lean 4-Gate interim pipeline runs only when there is
                # no new 20-F; annual refresh is terminal for this cycle.
                conn.commit()
                return {
                    **result, "remark": ttm_source_remark(conn, ticker),
                    "state": _get_adr_sync_state(conn, ticker),
                }
            else:
                if fye_mmdd and fye_mmdd != state.get("fye_mmdd"):
                    _begin_immediate(conn)
                    _upsert_adr_sync_state(conn, ticker, fye_mmdd=fye_mmdd)
                    _commit_if_open(conn)
        _begin_immediate(conn)
        if _sync_company_fye_from_adr_state(conn, ticker, company, fye_mmdd):
            state = _get_adr_sync_state(conn, ticker)
        state = _get_adr_sync_state(conn, ticker)
        _commit_if_open(conn)
        # 2) Gate 1 — Format routing.
        fmt = state.get("sec_format_type")
        if not fmt:
            try:
                fmt = classify_adr_sec_format(conn, ticker)
            except Exception:
                fmt = None
        if fmt == "6K_IMAGE":
            # H3: เขียน routing state ใน TX เล็กก่อน แล้วค่อย fetch Yahoo นอก TX
            _begin_immediate(conn)
            _upsert_adr_sync_state(conn, ticker, sec_format_type=fmt, last_sec_check_at=stamp)
            conn.commit()
            records = _fetch_yahoo_records_for_adr(conn, ticker, company)
            complete, scale_ok, bad_item = _gate4_records_check(conn, ticker, records)
            if not scale_ok:
                result["errors"].append(f"GATE4_SCALE_REJECTED:{bad_item}")
                _begin_immediate(conn)
                if str(bad_item or "").startswith("SEC_INTERIM_MISMATCH"):
                    # H4: Yahoo ขัดแย้ง SEC interim → purge แถว Yahoo ค้าง + recompute SEC ล้วน
                    result["purged_yahoo_rows"] = _purge_yahoo_rows_for_ticker(conn, ticker)
                    _safe_recompute_adr_metrics(conn, ticker)
                    _supersede_stale_ttm_rows(conn, ticker)
                _upsert_adr_sync_state(conn, ticker, last_sec_check_at=stamp)
                conn.commit()
                return {**result, "gate": "GATE1_6K_IMAGE_YAHOO", "updated": False,
                        "remark": ttm_source_remark(conn, ticker),
                        "state": _get_adr_sync_state(conn, ticker)}
            if not complete:
                result["errors"].append("GATE4_INCOMPLETE_12M")
                _begin_immediate(conn)
                _upsert_adr_sync_state(conn, ticker, last_sec_check_at=stamp)
                conn.commit()
                return {**result, "gate": "GATE1_6K_IMAGE_YAHOO", "updated": False,
                        "remark": ttm_source_remark(conn, ticker),
                        "state": _get_adr_sync_state(conn, ticker)}
            _begin_immediate(conn)
            stored = _store_yahoo_records(
                conn, ticker, company, records, remark=ADR_REMARK_YAHOO,
                source="YAHOO_Q",
            )
            remark = ttm_source_remark(conn, ticker)
            _upsert_adr_sync_state(conn, ticker, last_yahoo_sync_at=stamp,
                                   sec_format_type="6K_IMAGE", last_sec_check_at=stamp)
            _safe_recompute_adr_metrics(conn, ticker)
            conn.commit()
            return {
                **result, "gate": "GATE1_6K_IMAGE_YAHOO", "updated": stored["rows"] > 0,
                "remark": remark, "rows": stored["rows"], "periods": stored["periods"],
                "state": _get_adr_sync_state(conn, ticker),
            }

        # 3) Gate 2 — Metadata recency.
        quarter_meta = None
        try:
            quarter_meta = fetch_latest_adr_quarter_metadata(ticker)
        except Exception as exc:
            result["errors"].append(f"quarter metadata: {type(exc).__name__}: {exc}"[:200])
        today = current.date()
        use_yahoo_only = False
        if quarter_meta is None:
            use_yahoo_only = True
        else:
            q_period = _as_date(quarter_meta.get("period_end_date"))
            if q_period is None or (today - q_period).days > 135:
                use_yahoo_only = True
        if use_yahoo_only:
            # H3: state เล็กก่อน → fetch Yahoo นอก TX → เขียนผลใน TX เดียว
            _begin_immediate(conn)
            _upsert_adr_sync_state(conn, ticker, last_sec_check_at=stamp)
            conn.commit()
            records = _fetch_yahoo_records_for_adr(conn, ticker, company)
            complete, scale_ok, bad_item = _gate4_records_check(conn, ticker, records)
            if not scale_ok:
                result["errors"].append(f"GATE4_SCALE_REJECTED:{bad_item}")
                _begin_immediate(conn)
                if str(bad_item or "").startswith("SEC_INTERIM_MISMATCH"):
                    # H4: Yahoo ขัดแย้ง SEC interim → purge แถว Yahoo ค้าง + recompute SEC ล้วน
                    result["purged_yahoo_rows"] = _purge_yahoo_rows_for_ticker(conn, ticker)
                    _safe_recompute_adr_metrics(conn, ticker)
                    _supersede_stale_ttm_rows(conn, ticker)
                _upsert_adr_sync_state(conn, ticker, last_sec_check_at=stamp)
                conn.commit()
                return {**result, "gate": "GATE2_STALE_YAHOO", "updated": False,
                        "remark": ttm_source_remark(conn, ticker),
                        "state": _get_adr_sync_state(conn, ticker)}
            if not complete:
                result["errors"].append("GATE4_INCOMPLETE_12M")
                _begin_immediate(conn)
                _upsert_adr_sync_state(conn, ticker, last_sec_check_at=stamp)
                conn.commit()
                return {**result, "gate": "GATE2_STALE_YAHOO", "updated": False,
                        "remark": ttm_source_remark(conn, ticker),
                        "state": _get_adr_sync_state(conn, ticker)}
            _begin_immediate(conn)
            stored = _store_yahoo_records(
                conn, ticker, company, records, remark=ADR_REMARK_YAHOO,
                source="YAHOO_Q",
            )
            remark = ttm_source_remark(conn, ticker)
            _upsert_adr_sync_state(conn, ticker, last_yahoo_sync_at=stamp,
                                   last_sec_check_at=stamp)
            _safe_recompute_adr_metrics(conn, ticker)
            conn.commit()
            return {
                **result, "gate": "GATE2_STALE_YAHOO", "updated": stored["rows"] > 0,
                "remark": remark, "rows": stored["rows"], "periods": stored["periods"],
                "state": _get_adr_sync_state(conn, ticker),
            }
        target_period = str(quarter_meta.get("period_end_date") or "")[:10]
        remark = None
        rows_written = 0
        records: list[dict] = []
        # Round 5.1 (Step 1): Hybrid Quarter Backfill — ก่อน JIT เพื่อครอบทุก path
        # ของ Gate 3 (JIT / hybrid / fallback / complete) โดยไม่ยิง network ซ้ำ
        _bf_rows, records = _adr_quarter_backfill(
            conn, ticker, company, records, result
        )
        rows_written += _bf_rows

        # JIT shortcut: if this exact interim accession already has complete
        # core lines (Revenue, Net Income, OCF) stored from SEC, skip parsing.
        core = _adr_core_lines()
        existing_filing = conn.execute(
            "SELECT filing_id FROM sec_filings WHERE ticker=? AND accession_number=?",
            (ticker, str(quarter_meta.get("accession_number") or "")),
        ).fetchone()
        existing_core = _fact_items_for_period(conn, ticker, target_period)
        if existing_filing is not None and all(
            item in existing_core
            and existing_core[item].get("value_usd") is not None
            and str(existing_core[item].get("source") or "").upper() in ("SEC_6K", "SEC_10Q")
            and int(existing_core[item].get("filing_id") or 0) == int(existing_filing[0])
            for item in core
        ):
            fmt_existing = state.get("sec_format_type")
            if not fmt_existing:
                try:
                    fmt_existing = classify_adr_sec_format(conn, ticker, target_period)
                except Exception:
                    fmt_existing = None
            _begin_immediate(conn)
            _upsert_adr_sync_state(
                conn, ticker,
                sec_format_type=fmt_existing or state.get("sec_format_type"),
                last_sec_check_at=stamp,
            )
            if rows_written:
                # Round 5.1 (Step 1): backfill เขียน quarters ที่ขาด → recompute TTM
                _safe_recompute_adr_metrics(conn, ticker)
                _supersede_stale_ttm_rows(conn, ticker)
            result["gate"] = "GATE3_SEC_COMPLETE"
            result["remark"] = ttm_source_remark(conn, ticker)
            result["updated"] = bool(rows_written) or bool(result.get("updated"))
            result["rows"] = rows_written
            result["state"] = _get_adr_sync_state(conn, ticker)
            conn.commit()
            return result

        # 4) Gate 3 — Core completeness (Pull/JIT).
        quarter_filing = quarter_meta.get("filing")
        extracted = None
        try:
            extracted = _extract_filing_facts(
                quarter_filing, company.get("reporting_currency") or "USD",
                local_index=1, parse=True, ticker=ticker,
                debt_additive_allowed=(
                    str(company.get("capital_model") or "") != "bank"
                    and not _is_bdc_reg(company.get("sic_code"), company.get("sic_description"))
                ),
            )
        except Exception as exc:
            result["errors"].append(f"interim extract: {type(exc).__name__}: {exc}"[:200])
        interim_source = (
            "SEC_10Q" if str(quarter_meta.get("form_type") or "").upper() == "10-Q"
            else "SEC_6K"
        )
        raw_facts = list(getattr(extracted, "raw_facts", []) or [])
        filing_error = str(getattr(extracted, "error", "") or "")
        sec_rows_written = 0
        if raw_facts:
            try:
                canonical_company = CanonicalCompany(
                    ticker=ticker,
                    reporting_currency=company.get("reporting_currency") or "USD",
                    security_type="ADR",
                    adr_ratio=float(company.get("adr_ratio") or 1.0),
                    capital_model=company.get("capital_model") or "standard",
                    fiscal_year_end=company.get("fiscal_year_end"),
                    accounting_standard=company.get("accounting_standard") or "IFRS",
                )
                fx_rates, _missing = _build_fx_rates(raw_facts)
                canon_result = canonicalize(canonical_company, raw_facts, fx_rates)
                # Only ingest facts at the target interim period; future/old
                # comparatives are already covered by existing history.
                target_facts = [
                    f for f in canon_result.facts
                    if f.period_end_date.isoformat() == target_period
                ]
                if target_facts:
                    ff = _FilingFacts(
                        filing=quarter_filing,
                        accession=str(quarter_meta.get("accession_number") or ""),
                        form_type=str(quarter_meta.get("form_type") or "6-K"),
                        filed_date=_as_date(quarter_meta.get("filed_date")),
                        period_end=_as_date(target_period),
                        raw_facts=raw_facts,
                        status="parsed",
                    )
                    # H3: เขียน filing + canonical + fmt state ใน TX เดียว (ไม่มี network ในนี้)
                    _begin_immediate(conn)
                    # upsert filing metadata first (provider-safe on temp DBs)
                    try:
                        filing_id = _upsert_filing(conn, ticker, ff)
                    except Exception:
                        filing_id = None
                    if filing_id is not None:
                        for fact in target_facts:
                            row = fact.as_row()
                            row["filing_id"] = filing_id
                            row["source"] = interim_source
                            row["status"] = "ACTIVE"
                            row["remark"] = None
                            if _upsert_canonical(conn, row):
                                sec_rows_written += 1
                    conn.commit()
                fmt_detected = (
                    "6K_HTML" if filing_error == "HTML_6K_TABLE"
                    else ("10Q_XBRL" if not filing_error else None)
                )
                if fmt_detected:
                    _begin_immediate(conn)
                    _upsert_adr_sync_state(conn, ticker, sec_format_type=fmt_detected)
                    conn.commit()
            except Exception as exc:
                result["errors"].append(f"interim canonical: {type(exc).__name__}: {exc}"[:200])
                # H3: อย่าทิ้ง TX ที่เขียนค้างครึ่งทาง
                try:
                    conn.rollback()
                except Exception:
                    pass
        elif "HTML tables failed validation" in filing_error or (
            getattr(extracted, "status", "") in ("skipped", "failed")
            and "HTML" in filing_error
        ):
            _begin_immediate(conn)
            _upsert_adr_sync_state(conn, ticker, sec_format_type="6K_IMAGE")
            conn.commit()

        present = _fact_items_for_period(conn, ticker, target_period)
        core = _adr_core_lines()
        present_core = {item for item in core if item in present and present[item].get("value_usd") is not None}
        missing_core = core - present_core
        remark = None
        rows_written = 0
        if not missing_core:
            result["gate"] = "GATE3_SEC_COMPLETE"
            remark = ttm_source_remark(conn, ticker)
        elif len(missing_core) == 1 and missing_core == {"ocf"}:
            # Partial patching: Revenue/NI from SEC 6-K, OCF only from Yahoo.
            records = records or _fetch_yahoo_records_for_adr(conn, ticker, company)
            target_records = [r for r in records if r["period_end"].isoformat() == target_period]
            if target_records:
                scale_ok, bad_item = _gate4_candidate_scale_ok(conn, ticker, target_records[0])
                result["gate4_12m"] = gate4_twelve_month_complete(_records_periods(records))
                if not scale_ok:
                    result["errors"].append(f"GATE4_SCALE_REJECTED:{bad_item}")
                else:
                    # H3: network (fetch) อยู่นอก TX แล้ว — เปิด TX เฉพาะตอนเขียน
                    _begin_immediate(conn)
                    stored = _store_yahoo_records(
                        conn, ticker, company, target_records, items=("ocf",),
                        remark=ADR_REMARK_HYBRID, source="YAHOO_Q",
                    )
                    rows_written = stored["rows"]
                    if rows_written:
                        _mark_hybrid_remark(conn, ticker, target_period, ADR_REMARK_HYBRID)
                    conn.commit()
            remark = ADR_REMARK_HYBRID if rows_written else None
            result["gate"] = "GATE3_SEC_6K_PLUS_YAHOO_OCF"
        else:
            # Missing >1 core line: store Yahoo quarterly/semiannual series
            # through the same _store_yahoo_records path as Gate 1/2.
            records = records or _fetch_yahoo_records_for_adr(conn, ticker, company)
            if records:
                complete, scale_ok, bad_item = _gate4_records_check(conn, ticker, records)
                result["gate4_12m"] = complete
                if not scale_ok:
                    result["errors"].append(f"GATE4_SCALE_REJECTED:{bad_item}")
                elif not complete:
                    result["errors"].append("GATE4_INCOMPLETE_12M")
                else:
                    # H3: network (fetch) อยู่นอก TX แล้ว — เปิด TX เฉพาะตอนเขียน
                    _begin_immediate(conn)
                    stored = _store_yahoo_records(
                        conn, ticker, company, records, remark=ADR_REMARK_YAHOO,
                        source="YAHOO_Q",
                    )
                    rows_written = stored["rows"]
                    result["periods"] = stored["periods"]
                    remark = ADR_REMARK_YAHOO if rows_written else None
                    conn.commit()
            result["gate"] = "GATE3_YAHOO_FALLBACK"
        # H3: เขียน state สุดท้าย + recompute metrics ใน TX เดียว
        _begin_immediate(conn)
        _upsert_adr_sync_state(conn, ticker, last_sec_check_at=stamp,
                               last_yahoo_sync_at=stamp if rows_written else state.get("last_yahoo_sync_at"))
        if rows_written or sec_rows_written:
            _safe_recompute_adr_metrics(conn, ticker)
            # Round 5.1: TTM เหลือ ACTIVE แถวเดียวต่อ metric (วิธีล่าสุดชนะ)
            _supersede_stale_ttm_rows(conn, ticker)
        remark = ttm_source_remark(conn, ticker) or remark
        result["remark"] = remark
        result["rows"] = rows_written
        result["sec_rows"] = sec_rows_written
        result["updated"] = bool(rows_written or sec_rows_written) or bool(result.get("updated"))
        result["state"] = _get_adr_sync_state(conn, ticker)
        conn.commit()
        return result
    except Exception as exc:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        return {**result, "ok": False, "errors": [*result["errors"], f"{type(exc).__name__}: {exc}"[:300]]}
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def auto_sync_adr(
    ticker: str,
    *,
    force: bool = False,
    now: datetime | None = None,
    db_path=None,
) -> dict:
    """Run the 4-Gate ADR sync, then persist concise fallback reasons."""
    result = _auto_sync_adr_impl(
        ticker, force=force, now=now, db_path=db_path
    )
    try:
        if (
            isinstance(result, dict)
            and result.get("ok")
            and (not result.get("skipped") or result.get("errors"))
        ):
            apply_adr_fallback_reasons(
                None, ticker,
                gate_errors=result.get("errors") or [],
                db_path=db_path,
            )
    except Exception:
        pass
    return result


def _fetch_yahoo_records_for_adr(
    conn: sqlite3.Connection, ticker: str, company: dict
) -> list[dict]:
    args = (
        ticker,
        company.get("reporting_currency") or "USD",
        float(company.get("adr_ratio") or 1.0),
        _adr_shares_for_yahoo(conn, ticker, company),
    )
    try:
        return fetch_yahoo_quarterly_records(
            *args, conn=conn, company=company
        )
    except TypeError as exc:
        message = str(exc)
        if "conn" in message or "company" in message:
            return fetch_yahoo_quarterly_records(*args)
        raise


def _adr_share_base_candidate(
    conn: sqlite3.Connection, ticker: str, company: dict
) -> tuple[float | None, str | None]:
    """Return the primary EPS share base plus its source tag.

    Yahoo market_daily sharesOutstanding is an ADS/ADR count already — never
    divide by adr_ratio again. SEC 20-F/40-F ordinary share counts are
    converted once via ADR_Shares = Ordinary_Shares / adr_ratio.
    """
    row = conn.execute(
        "SELECT shares_outstanding FROM market_daily WHERE ticker=?"
        " AND shares_outstanding IS NOT NULL ORDER BY price_date DESC LIMIT 1",
        (ticker,),
    ).fetchone()
    if row is not None and row[0]:
        return float(row[0]), "yahoo_ads"
    row = conn.execute(
        "SELECT value_usd FROM canonical_financials WHERE ticker=?"
        " AND statement_type='BS' AND line_item IN ('shares_outstanding','ordinary_shares_number')"
        " AND period_type='I' AND value_usd IS NOT NULL ORDER BY period_end_date DESC LIMIT 1",
        (ticker,),
    ).fetchone()
    if row is not None and row[0]:
        ratio = float(company.get("adr_ratio") or 1.0)
        ordinary = float(row[0])
        shares = ordinary / ratio if ratio > 0 else ordinary
        return shares, "sec_ordinary_shares_div_adr_ratio"
    # Fallback to SEC weighted-average ordinary shares (20-F/40-F IS).
    row = conn.execute(
        "SELECT value_usd FROM canonical_financials WHERE ticker=?"
        " AND statement_type='IS' AND line_item IN ('shares_diluted_wa','shares_basic_wa')"
        " AND period_type='Y' AND value_usd IS NOT NULL"
        " ORDER BY period_end_date DESC, CASE line_item WHEN 'shares_diluted_wa' THEN 0 ELSE 1 END"
        " LIMIT 1",
        (ticker,),
    ).fetchone()
    if row is not None and row[0]:
        ratio = float(company.get("adr_ratio") or 1.0)
        ordinary = float(row[0])
        shares = ordinary / ratio if ratio > 0 else ordinary
        return shares, "sec_ordinary_shares_div_adr_ratio"
    return None, None


def resolve_adr_eps_share_base(
    conn: sqlite3.Connection | None,
    ticker: str,
    company: dict,
    info: dict | None = None,
    *,
    primary_shares: float | None = None,
    primary_source: str | None = None,
) -> dict:
    """Resolve EPS share base with source tags + market-cap sanity gate.

    Sanity band 0.5x–2.0x: Implied Market Cap = ADR_Shares × Latest_ADR_Price
    compared with Yahoo marketCap. Within band -> keep the primary number
    unchanged. Outside band -> switch to Yahoo sharesOutstanding (ADS count,
    never ratio-adjusted). Missing primary -> Yahoo ADS base.
    """
    info = info or {}
    primary = primary_shares
    source = primary_source
    if conn is not None and (primary is None or source is None):
        candidate, candidate_source = _adr_share_base_candidate(conn, ticker, company)
        if candidate is not None and candidate > 0:
            primary, source = candidate, candidate_source
    if primary is None or primary <= 0:
        yahoo_ads = _num(info.get("sharesOutstanding"))
        if yahoo_ads and yahoo_ads > 0:
            return {
                "shares": float(yahoo_ads), "source": "yahoo_ads",
                "switched": False, "sanity_ratio": None,
                "primary_shares": None, "primary_source": None,
            }
        implied = _num(info.get("impliedSharesOutstanding"))
        if implied and implied > 0:
            return {
                "shares": float(implied), "source": "yahoo_ads_implied",
                "switched": False, "sanity_ratio": None,
                "primary_shares": None, "primary_source": None,
            }
        return {"shares": None, "source": None, "switched": False,
                "sanity_ratio": None, "primary_shares": None, "primary_source": None}

    price = _num(
        info.get("currentPrice")
        or info.get("regularMarketPrice")
        or info.get("previousClose")
    )
    market_cap = _num(info.get("marketCap"))
    if conn is not None and (price is None or market_cap is None):
        try:
            row = conn.execute(
                "SELECT close_price_usd, market_cap_usd, shares_outstanding"
                " FROM market_daily WHERE ticker=? ORDER BY price_date DESC LIMIT 1",
                (ticker.upper(),),
            ).fetchone()
        except Exception:
            row = None
        if row is not None:
            if price is None:
                price = _num(row[0])
            if market_cap is None:
                market_cap = _num(row[1])
    if price is None or price <= 0 or market_cap is None or market_cap <= 0:
        return {
            "shares": float(primary), "source": source or "primary_share_base",
            "switched": False, "sanity_ratio": None,
            "primary_shares": float(primary), "primary_source": source,
        }
    sanity_ratio = (float(primary) * price) / market_cap
    if 0.5 <= sanity_ratio <= 2.0:
        return {
            "shares": float(primary), "source": source or "primary_share_base",
            "switched": False, "sanity_ratio": sanity_ratio,
            "primary_shares": float(primary), "primary_source": source,
        }
    yahoo_ads = _num(info.get("sharesOutstanding"))
    if yahoo_ads and yahoo_ads > 0:
        return {
            "shares": float(yahoo_ads), "source": "yahoo_ads", "switched": True,
            "sanity_ratio": sanity_ratio, "primary_shares": float(primary),
            "primary_source": source,
        }
    implied = _num(info.get("impliedSharesOutstanding"))
    if implied and implied > 0:
        return {
            "shares": float(implied), "source": "yahoo_ads_implied", "switched": True,
            "sanity_ratio": sanity_ratio, "primary_shares": float(primary),
            "primary_source": source,
        }
    return {
        "shares": float(primary), "source": source or "primary_share_base",
        "switched": False, "sanity_ratio": sanity_ratio,
        "primary_shares": float(primary), "primary_source": source,
    }


def _adr_shares_for_yahoo(conn: sqlite3.Connection, ticker: str, company: dict) -> float | None:
    shares, _source = _adr_share_base_candidate(conn, ticker, company)
    return shares


def run_pipeline_1(tickers: Sequence[str], force_refresh: bool = False) -> list[dict]:
    return [pipeline_registry_sec(ticker, force_refresh=force_refresh) for ticker in tickers]


def run_all(tickers: Sequence[str], force_refresh: bool = False) -> dict:
    return {
        "registry_sec": run_pipeline_1(tickers, force_refresh=force_refresh),
        "macro": pipeline_macro(),
        "market_daily": pipeline_market_daily(tickers),
    }


if __name__ == "__main__":
    import sys

    args = [a.upper() for a in sys.argv[1:] if not a.startswith("-")]
    force = "--force" in sys.argv
    print(run_all(args or ["AVGO", "TSM", "GFS", "JPM"], force_refresh=force))
