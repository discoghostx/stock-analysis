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
    Company as CanonicalCompany,
    FxRate,
    RawFact,
    canonicalize,
    compute_ttm,
    geography_member_level,
    metric_applicability,
    normalize_geography_member,
    unit_basis_for,
)
from src.database import (
    DEFAULT_DB_PATH, accounting_standard_for, delete_revenue_segments_for_ticker,
    get_connection, init_db, list_product_showcase, list_segment_kpis,
    upsert_product_showcase, upsert_revenue_segment, upsert_segment_kpi,
)
from src import product_summary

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
                   sic_description: str | None = None) -> bool:
    """Detect Business Development Companies (BDC / specialty finance)."""
    code_text = str(ticker or "").strip().upper()
    if code_text in BDC_TICKERS:
        return True
    sic = str(sic_code or "").strip()
    if sic in BDC_SIC_CODES:
        return True
    description = str(sic_description or "").strip().lower()
    return any(token in description for token in
               ("business development", "bdc", "specialty finance"))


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
    "accounting_standard", "filed_date",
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

TAG_PRIORITY: dict[tuple[str, str], tuple[str, ...]] = {
    ("IS", "revenue"): (
        "RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
        "RevenuesNetOfInterestExpense", "Revenue",
        "RevenueFromContractsWithCustomers", "SalesRevenueNet",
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
        "WeightedAverageNumberOfSharesOutstandingBasic", "WeightedAverageNumberOfOrdinarySharesOutstandingBasic",
    ),
    ("IS", "shares_diluted_wa"): (
        "WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding",
    ),
    ("IS", "dividends_per_share"): ("CommonStockDividendsPerShareDeclared", "DividendsPerShare"),
    ("BS", "cash_and_equivalents"): ("CashAndCashEquivalentsAtCarryingValue", "CashAndCashEquivalents"),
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
    ),
    ("BS", "current_liabilities"): ("LiabilitiesCurrent", "CurrentLiabilities"),
    ("BS", "long_term_debt"): (
        "LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
        "NoncurrentBorrowings", "LongtermBorrowings",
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
        "ExpenseFromShareBasedPaymentTransactionsWithEmployees", "ShareBasedPaymentExpense",
        "AdjustmentsForSharebasedPayments", "ShareBasedPaymentTransactions",
    ),
    ("CF", "deferred_tax"): (
        "DeferredIncomeTaxExpenseBenefit", "DeferredTaxExpenseIncomeRecognisedInProfitOrLoss",
    ),
    ("CF", "working_capital_change"): ("IncreaseDecreaseInOperatingCapital", "IncreaseDecreaseInWorkingCapital"),
    ("CF", "ocf"): ("NetCashProvidedByUsedInOperatingActivities", "CashFlowsFromUsedInOperatingActivities"),
    ("CF", "capex"): (
        "PaymentsToAcquirePropertyPlantAndEquipment",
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
FALLBACK_STATEMENTS = {"ComprehensiveIncome", "Disclosures"}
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
            elif 150 <= duration <= 210:
                period_type = "H"
            elif 250 <= duration <= 300:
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


def _apply_filing_metadata(ff: "_FilingFacts") -> None:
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
            })
            item[metric] = value
            item["source_tag"] = local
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
        result.append(row)
    return result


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


def _extract_filing_facts(
    filing, reporting_currency: str, local_index: int, parse: bool = True,
    ticker: str = "",
) -> _FilingFacts:
    accession = getattr(filing, "accession_no", "") or ""
    form_type = getattr(filing, "form", "") or ""
    filed = _as_date(getattr(filing, "filing_date", None))
    period_end = _as_date(getattr(filing, "period_of_report", None))
    base = _FilingFacts(filing, accession, form_type, filed, period_end, [], "queued")

    if not parse:
        base.status = "skipped"
        base.error = "6-K HTML: no XBRL instance (allowed by G4/I-8)"
        base.flags = ("6K_HTML_UNAUDITED",)
        _apply_filing_metadata(base)
        return base

    try:
        _count("edgar")

        def _load_xbrl():
            xbrl = filing.xbrl()
            if xbrl is None:
                return None
            return xbrl.facts.to_dataframe()

        df = _with_retry(f"xbrl {accession}", _load_xbrl)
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
        facts = _facts_from_dataframe(
            df, reporting_currency, form_type, accession, filed, local_index,
            ticker=ticker,
        )
        base.segment_rows = _segment_rows_from_dataframe(
            df, ticker, form_type, period_end, filed
        )
    except Exception as exc:
        base.status = "failed"
        base.error = f"fact mapping: {type(exc).__name__}: {exc}"[:400]
        return base

    if form_type == "6-K" and not facts:
        html_facts, note = _facts_from_6k_html(filing, reporting_currency, local_index)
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
    if form_type == "6-K":
        base.flags = ("6K_HTML_UNAUDITED",)
    if not facts:
        base.error = "no mapped canonical facts"
    _apply_filing_metadata(base)
    return base


def _facts_from_dataframe(
    df,
    reporting_currency: str,
    form_type: str,
    accession: str,
    filed: date | None,
    local_index: int,
    ticker: str = "",
) -> list[RawFact]:
    if df is None or len(df) == 0:
        return []

    records = df.to_dict("records")
    chosen: dict[tuple, tuple[int, RawFact]] = {}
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
        if not ((75 <= rec_duration <= 105) or (350 <= rec_duration <= 380)):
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
        if bool(row.get("is_dimensioned")):
            continue

        concept = str(row.get("concept") or "")
        taxonomy, _, local = concept.partition(":")
        normalized_taxonomy = _normalize_taxonomy(taxonomy)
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
            if raw_statement == "CashFlowStatementParenthetical" and local in DA_PARENTHETICAL_TAGS:
                statement_type = "CF"
            else:
                statement_type = STATEMENT_CODE.get(raw_statement)
            preference = 0
            if statement_type is not None:
                match = CONCEPT_INDEX.get((statement_type, local))
                if match is None:
                    continue
                line_item, priority = match
            elif raw_statement in FALLBACK_STATEMENTS:
                matches = GLOBAL_CONCEPT_INDEX.get(local)
                if not matches:
                    continue
                priority, statement_type, line_item = matches[0]
                preference = 1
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

    # Sum complementary D&A components once per filing/period (AVGO, TSM).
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
    bs_table = None

    for table in soup.find_all("table"):
        text = re.sub(r"\s+", " ", table.get_text(" ")).upper()
        if (
            is_table is None
            and "COST OF REVENUE" in text
            and "GROSS PROFIT" in text
            and _is_three_month_table(table)
        ):
            is_table = table
        if bs_table is None and "TOTAL LIABILITIES" in text and "TOTAL EQUITY" in text:
            bs_table = table
        if is_table is not None and bs_table is not None:
            break

    facts: list[RawFact] = []
    start = _quarter_start(period_end)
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
    period_end = _as_date(getattr(filing, "period_of_report", None))
    if period_end is None or period_end.month not in (3, 6, 9, 12):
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
    """สร้าง FxRate ต่อ (currency, period_end) — average สำหรับ IS/CF, end สำหรับ BS"""
    wanted: dict[tuple[str, date], tuple[date | None, date]] = {}
    for fact in raw_facts:
        currency = (fact.currency or "").upper()
        if not currency or currency == "USD" or fact.unit_basis == "shares":
            continue
        wanted.setdefault((currency, fact.period_end_date), (fact.period_start_date, fact.period_end_date))

    earliest = min((fact.period_start_date or fact.period_end_date for fact in raw_facts), default=None)
    rates: list[FxRate] = []
    missing: list[str] = []
    for (currency, end), (start, _end) in wanted.items():
        series = _fx_series(currency, earliest)
        if series is None:
            missing.append(f"{currency}@{end}")
            continue
        dates, values, _pair = series
        points = [(d, v) for d, v in zip(dates, values) if d is not None]
        end_candidates = [(d, v) for d, v in points if d <= end]
        if not end_candidates:
            missing.append(f"{currency}@{end}")
            continue
        end_rate = end_candidates[-1][1]
        window = [v for d, v in points if (start is None or d >= start) and d <= end]
        average = sum(window) / len(window) if window else end_rate
        rates.append(
            FxRate(
                currency=currency,
                period_end_date=end,
                average_to_usd=average,
                period_end_to_usd=end_rate,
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
    security_type = _security_type(edgar_company)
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
        "reporting_currency": reporting_currency,
        "currency_source": "manual" if info.get("financialCurrency") else "xbrl",
        "adr_ratio": adr_ratio,
        "adr_ratio_source": adr_source,
        "capital_model": _sic_to_capital_model(sic, ticker),
        "fiscal_year_end": _fiscal_year_end(edgar_company),
        "accounting_standard": accounting_standard_for(ticker, security_type),
        "exchange": info.get("exchange"),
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


def _upsert_canonical(conn: sqlite3.Connection, row: dict) -> None:
    columns = list(CANONICAL_COLUMNS)
    # Annual Balance Sheet provenance priority: never let a 10-Q/6-K
    # comparative instant overwrite an existing annual filing's BS row.
    if str(row.get("statement_type") or "").upper() == "BS":
        incoming_form = _filing_base_form_for_id(conn, row.get("filing_id"))
        if incoming_form in ("10-Q", "6-K"):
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
                    return
    placeholders = ",".join("?" for _ in columns)
    updates = ",".join(f"{c}=excluded.{c}" for c in columns if c not in
                       ("ticker", "statement_type", "line_item", "period_type", "period_end_date"))
    conn.execute(
        f"""
        INSERT INTO canonical_financials ({",".join(columns)})
        VALUES ({placeholders})
        ON CONFLICT(ticker, statement_type, line_item, period_type, period_end_date)
        DO UPDATE SET {updates}, ingested_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
        """,
        [row[c] for c in columns],
    )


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


# ---------------------------------------------------------------------------
# Fundamental metrics (TTM, FCF, ROIC, ROE, margins, D/E, coverage, CAGR)
# ---------------------------------------------------------------------------


METRIC_NAMES = (
    "ttm_revenue", "ttm_operating_income", "ttm_net_income", "ttm_eps_diluted", "ttm_fcf", "roe", "roic",
    "gross_margin", "operating_margin", "net_margin", "debt_to_equity",
    "interest_coverage", "eps_cagr_3y", "revenue_cagr_3y",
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


def _ttm_status(metric: str, value, ttm_method: str | None, model: str) -> tuple[str, str | None]:
    applicable = metric_applicability(model)
    if metric == "ttm_fcf" and model in FINANCIAL_MODELS:
        return "NA", "MODEL_NOT_MEANINGFUL"
    if not applicable.get(metric, True):
        return "NA", "MODEL_NOT_MEANINGFUL"
    if value is None:
        return "NA", "MISSING_INPUT"
    if ttm_method == "FY_PROXY" and (
        metric.startswith("ttm_")
        or metric in ("roe", "roic", "gross_margin", "operating_margin", "net_margin")
    ):
        return "DEGRADED", None
    return "OK", None


def compute_fundamental_metrics(ticker: str, capital_model: str, facts) -> tuple[list[dict], dict]:
    """TTM metrics ในหน่วย USD: ยอดรวม × fx, per-share × fx × adr_ratio (I-1)"""
    usd_facts = [replace(fact, value_local=fact.value_usd) for fact in facts if fact.value_usd is not None]
    ttm = _ttm_dict(usd_facts)
    ttm_method = ttm["revenue"].method if "revenue" in ttm else None
    anchor = max((f.period_end_date for f in facts if f.statement_type in ("IS", "CF")), default=None)
    if anchor is None:
        return [], {"reason": "no flow facts"}

    def value_of(item):
        entry = ttm.get(item)
        return entry.value if entry else None

    revenue = value_of("revenue")
    gross = value_of("gross_profit")
    operating = value_of("operating_income")
    net_income = value_of("net_income")
    eps = value_of("eps_diluted")
    ocf = value_of("ocf")
    capex = value_of("capex")
    pretend = value_of("pretax_income")
    tax = value_of("income_tax_expense")
    interest = value_of("interest_expense")
    fcf = value_of("fcf")
    if fcf is None and ocf is not None and capex is not None:
        fcf = ocf - capex

    equity_latest, equity_latest_date = _bs_value(facts, "total_equity")
    equity_prior, equity_prior_date = _bs_value(facts, "total_equity", before=anchor)
    if equity_latest is not None and equity_prior is not None:
        avg_equity = (equity_latest + equity_prior) / 2
    else:
        avg_equity = equity_latest
        equity_prior = None

    short_debt, _ = _bs_value(facts, "short_term_debt")
    long_debt, _ = _bs_value(facts, "long_term_debt")
    total_debt = None
    if short_debt is not None or long_debt is not None:
        total_debt = (short_debt or 0.0) + (long_debt or 0.0)
    cash, _ = _bs_value(facts, "cash_and_equivalents")

    tax_rate = None
    if pretend is not None and tax is not None and pretend > 0:
        tax_rate = min(max(tax / pretend, 0.0), 0.5)
    if tax_rate is None:
        tax_rate = 0.21

    net_margin = None if revenue in (None, 0) or net_income is None else net_income / revenue
    gross_margin = None if revenue in (None, 0) or gross is None else gross / revenue
    operating_margin = None if revenue in (None, 0) or operating is None else operating / revenue
    roe = None if avg_equity in (None, 0) or net_income is None else net_income / avg_equity
    debt_to_equity = None if total_debt is None or equity_latest in (None, 0) else total_debt / equity_latest
    interest_coverage = None if operating is None or interest in (None, 0) else operating / interest

    invested_capital = None
    if total_debt is not None and equity_latest is not None:
        invested_capital = total_debt + equity_latest - (cash or 0.0)
    roic = None
    if operating is not None and invested_capital not in (None, 0) and invested_capital > 0:
        roic = operating * (1 - tax_rate) / invested_capital

    values = {
        "ttm_revenue": revenue,
        "ttm_operating_income": operating,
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
        "eps_cagr_3y": _cagr_3y(facts, "eps_diluted"),
        "revenue_cagr_3y": _cagr_3y(facts, "revenue"),
    }

    inputs_common = {
        "engine": ENGINE_VERSION,
        "currency_basis": "USD for aggregates/per-share (I-1); CAGR in local currency",
        "ttm_method": ttm_method,
        "ttm_period_end": anchor.isoformat() if anchor else None,
        "equity_latest": equity_latest,
        "equity_latest_date": equity_latest_date.isoformat() if equity_latest_date else None,
        "equity_prior": equity_prior,
        "equity_prior_date": equity_prior_date.isoformat() if equity_prior_date else None,
        "total_debt": total_debt,
        "cash": cash,
        "tax_rate": tax_rate,
    }

    rows = []
    for name in METRIC_NAMES:
        value = values.get(name)
        status, reason = _ttm_status(name, value, ttm_method, capital_model)
        payload = dict(inputs_common)
        payload["metric"] = name
        payload["value"] = value
        rows.append(
            {
                "ticker": ticker,
                "metric_name": name,
                "as_of_date": anchor.isoformat(),
                "period_end_date": anchor.isoformat(),
                "capital_model": capital_model,
                "metric_value": value,
                "status": status,
                "na_reason": reason,
                "inputs_json": json.dumps(payload, ensure_ascii=False, sort_keys=True),
                "engine_version": ENGINE_VERSION,
            }
        )
    return rows, {"ttm_method": ttm_method, "values": values}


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
        company_info = _yf_info(ticker)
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

    filing_results: list[_FilingFacts] = []
    local_index = 1
    quarter_limit = MAX_SIXK_FILINGS if quarter_form == "6-K" else MAX_QUARTERLY_FILINGS
    for form, limit, parse in (
        (annual_form, MAX_ANNUAL_FILINGS, True),
        (quarter_form, quarter_limit, True),
    ):
        for filing in _recent_filings(reg["edgar_company"], form, limit):
            result = _extract_filing_facts(
                filing, reg["reporting_currency"], local_index, parse=parse, ticker=ticker
            )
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
        if segment_row.get("source_tag"):
            existing["source_tag"] = segment_row["source_tag"]
        if segment_row.get("fiscal_year") is not None:
            existing["fiscal_year"] = segment_row["fiscal_year"]
    segment_rows = list(deduped_segments.values())

    fx_rates, fx_missing = _build_fx_rates(raw_facts)
    if fx_missing:
        stats["errors"].append(f"FX missing for {len(fx_missing)} periods (facts rejected)")

    canonical_result = canonicalize(canonical_company, raw_facts, fx_rates)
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
        conn.execute(
            "DELETE FROM canonical_financials WHERE ticker=? AND filing_id IN"
            " (SELECT filing_id FROM sec_filings WHERE ticker=? AND form_type='6-K')",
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

        for metric in metrics:
            _upsert_metric(conn, metric)

        conn.commit()
        stats["filings"] = len(filing_results)
        stats["facts"] = len(raw_facts)
        stats["canonical_rows"] = len(canonical_result.facts)
        stats["metrics"] = len(metrics)
        stats["segments"] = len(segment_rows)
        stats["ttm_method"] = debug.get("ttm_method")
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
    details: dict[str, tuple[dict, object]] = {}
    if include_dividends and prepared_histories:
        worker_tickers = list(prepared_histories.keys())
        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(
                        _fetch_portfolio_ticker_details, ticker, True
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
        if include_dividends:
            info, dividends = details.get(ticker, ({}, None))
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
            "fetch_status": "OK" if (info or not include_dividends) else "PARTIAL",
            "quality_notes": None if (info or not include_dividends) else "info empty",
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
    for attribute in ("period_of_report", "period_end_date", "period_end",
                      "report_date"):
        value = getattr(filing, attribute, None)
        if callable(value):
            try:
                value = value()
            except Exception:
                value = None
        if value is None:
            continue
        parsed = _as_date(value)
        if parsed is not None:
            keys.append("end:" + parsed.isoformat())
            break
    for fiscal_year_attr, fiscal_period_attr in (
        ("fiscal_year", "fiscal_period"),
    ):
        fy = getattr(filing, fiscal_year_attr, None)
        fp = getattr(filing, fiscal_period_attr, None)
        if callable(fy):
            try:
                fy = fy()
            except Exception:
                fy = None
        if callable(fp):
            try:
                fp = fp()
            except Exception:
                fp = None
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
