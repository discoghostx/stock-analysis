#!/usr/bin/env python
"""Frozen Spec v1.0 ingestion/canonical tests (pytest-compatible)."""

from __future__ import annotations

import sqlite3
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.canonical import Company, FxRate, RawFact, canonicalize  # noqa: E402
from src.database import (  # noqa: E402
    ACCOUNTING_STANDARD_BY_TICKER,
    _migrate_frozen_spec_columns,
    accounting_standard_for,
    get_connection,
    init_db,
)
from src.ingestor import CONCEPT_INDEX, TAG_PRIORITY  # noqa: E402


FX = [
    FxRate("EUR", date(2025, 12, 31), period_start_date=date(2025, 1, 1), average_to_usd=1.10),
    FxRate("EUR", date(2025, 12, 31), period_end_to_usd=1.20),
    FxRate("USD", date(2025, 12, 31), period_start_date=date(2025, 1, 1), average_to_usd=1.0),
    FxRate("USD", date(2025, 12, 31), period_end_to_usd=1.0),
]


def raw_flow(line_item: str, value: float, *, statement: str = "CF",
             tag: str = "", taxonomy: str = "us-gaap",
             filing_date: date | None = date(2026, 2, 20)) -> RawFact:
    return RawFact(
        statement_type=statement,
        line_item=line_item,
        period_end_date=date(2025, 12, 31),
        period_start_date=date(2025, 1, 1),
        value=value,
        source_tag=tag,
        source_taxonomy=taxonomy,
        form_type="20-F",
        filing_id=1,
        filed_date=filing_date,
    )


def raw_instant(line_item: str, value: float, *, tag: str = "",
                taxonomy: str = "us-gaap") -> RawFact:
    return RawFact(
        statement_type="BS",
        line_item=line_item,
        period_end_date=date(2025, 12, 31),
        value=value,
        source_tag=tag,
        source_taxonomy=taxonomy,
        form_type="20-F",
        filing_id=1,
        filed_date=date(2026, 2, 20),
    )


def _row(result, line_item: str, period_type: str = "Y"):
    found = [
        fact for fact in result.facts
        if fact.line_item == line_item and fact.period_type == period_type
    ]
    assert len(found) == 1, f"{line_item}: found {len(found)}"
    return found[0]


def test_tag_mapping_interest_paid():
    assert TAG_PRIORITY[("CF", "interest_paid")] == (
        "InterestPaidNet",
        "InterestPaid",
        "InterestPaidClassifiedAsOperatingActivities",
        "InterestPaidClassifiedAsFinancingActivities",
    )
    assert CONCEPT_INDEX[("CF", "InterestPaidNet")][0] == "interest_paid"
    assert CONCEPT_INDEX[("CF", "InterestPaid")][0] == "interest_paid"
    assert CONCEPT_INDEX[("CF", "InterestPaidClassifiedAsOperatingActivities")][0] == "interest_paid"
    assert CONCEPT_INDEX[("CF", "InterestPaidClassifiedAsFinancingActivities")][0] == "interest_paid"


def test_tag_mapping_intangible_capex_not_duplicated_with_capex():
    tags = TAG_PRIORITY[("CF", "intangible_capex")]
    assert tags == (
        "PaymentsToAcquireIntangibleAssets",
        "PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities",
    )
    assert "PaymentsToAcquireProductiveAssets" not in tags
    assert "PaymentsToAcquireProductiveAssets" in TAG_PRIORITY[("CF", "capex")]
    assert "PaymentsToAcquireIntangibleAssets" not in TAG_PRIORITY[("CF", "capex")]
    assert "PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities" not in TAG_PRIORITY[("CF", "capex")]


def test_tag_mapping_lease_liabilities_separate_from_debt():
    assert TAG_PRIORITY[("BS", "operating_lease_liability")] == ("OperatingLeaseLiability",)
    assert TAG_PRIORITY[("BS", "operating_lease_liability_current")] == (
        "OperatingLeaseLiabilityCurrent",
    )
    assert TAG_PRIORITY[("BS", "operating_lease_liability_noncurrent")] == (
        "OperatingLeaseLiabilityNoncurrent",
    )
    assert TAG_PRIORITY[("BS", "finance_lease_liability")] == (
        "FinanceLeaseLiability",
        "LeaseLiabilities",
    )
    assert TAG_PRIORITY[("BS", "finance_lease_liability_current")] == (
        "FinanceLeaseLiabilityCurrent",
        "CurrentLeaseLiabilities",
    )
    assert TAG_PRIORITY[("BS", "finance_lease_liability_noncurrent")] == (
        "FinanceLeaseLiabilityNoncurrent",
        "NoncurrentLeaseLiabilities",
    )
    debt_tags = set(TAG_PRIORITY[("BS", "short_term_debt")]) | set(
        TAG_PRIORITY[("BS", "long_term_debt")]
    )
    lease_tags = set(TAG_PRIORITY[("BS", "finance_lease_liability")]) | set(
        TAG_PRIORITY[("BS", "finance_lease_liability_current")]
    ) | set(TAG_PRIORITY[("BS", "finance_lease_liability_noncurrent")])
    assert not (debt_tags & lease_tags)


def test_tag_mapping_ifrs_interest_income():
    tags = TAG_PRIORITY[("IS", "interest_income")]
    assert "InterestIncomeCalculatedUsingEffectiveInterestMethod" in tags
    assert "OtherInterestIncome" in tags
    assert "RevenueFromInterest" in tags
    assert CONCEPT_INDEX[("IS", "InterestIncomeCalculatedUsingEffectiveInterestMethod")][0] == "interest_income"
    assert CONCEPT_INDEX[("IS", "OtherInterestIncome")][0] == "interest_income"


def test_canonical_interest_paid_and_intangible_capex_use_average_fx():
    company = Company("TEST", "EUR", "ADR", 1.0, "standard", "12-31", "IFRS")
    result = canonicalize(
        company,
        [
            raw_flow("interest_paid", -10.0, tag="InterestPaidNet"),
            raw_flow("intangible_capex", 20.0, tag="PaymentsToAcquireIntangibleAssets"),
        ],
        FX,
    )
    interest = _row(result, "interest_paid")
    intangible = _row(result, "intangible_capex")
    assert interest.value_local == 10.0          # sign magnitude
    assert interest.value_usd == 11.0            # average FX 1.10
    assert interest.fx_to_usd == 1.10
    assert intangible.value_local == 20.0
    assert intangible.value_usd == 22.0
    assert interest.filed_date == date(2026, 2, 20)
    assert interest.accounting_standard == "IFRS"


def test_canonical_lease_liabilities_direct_and_sum_with_period_end_fx():
    company = Company("TEST", "EUR", "ADR", 1.0, "standard", "12-31", "IFRS")
    result = canonicalize(
        company,
        [
            raw_instant("operating_lease_liability_current", 5.0,
                        tag="OperatingLeaseLiabilityCurrent"),
            raw_instant("operating_lease_liability_noncurrent", 15.0,
                        tag="OperatingLeaseLiabilityNoncurrent"),
            raw_instant("finance_lease_liability", 30.0, tag="LeaseLiabilities",
                        taxonomy="ifrs-full"),
        ],
        FX,
    )
    operating = _row(result, "operating_lease_liability", "I")
    finance = _row(result, "finance_lease_liability", "I")
    assert operating.value_local == 20.0
    assert operating.value_usd == 24.0
    assert "LEASE_TOTAL_DERIVED" in operating.quality_flags
    assert finance.value_local == 30.0
    assert finance.value_usd == 36.0
    assert finance.fx_to_usd == 1.20
    assert len([f for f in result.facts if f.line_item == "finance_lease_liability"]) == 1


def test_canonical_ifrs_lease_components_when_total_missing():
    company = Company("TEST", "TWD", "ADR", 5.0, "standard", "12-31", "IFRS")
    fx = [FxRate("TWD", date(2025, 12, 31), average_to_usd=0.031, period_end_to_usd=0.032)]
    result = canonicalize(
        company,
        [
            raw_instant("finance_lease_liability_current", 10.0,
                        tag="CurrentLeaseLiabilities", taxonomy="ifrs-full"),
            raw_instant("finance_lease_liability_noncurrent", 90.0,
                        tag="NoncurrentLeaseLiabilities", taxonomy="ifrs-full"),
        ],
        fx,
    )
    finance = _row(result, "finance_lease_liability", "I")
    assert finance.value_local == 100.0
    assert finance.value_usd == 3.2
    assert "LEASE_TOTAL_DERIVED" in finance.quality_flags


def test_schema_frozen_spec_columns_and_accounting_standard(tmp_path):
    db_path = tmp_path / "frozen.db"
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        company_cols = {row[1] for row in conn.execute("PRAGMA table_info(companies)")}
        canonical_cols = {row[1] for row in conn.execute("PRAGMA table_info(canonical_financials)")}
        assert "accounting_standard" in company_cols
        assert {"accounting_standard", "filed_date"} <= canonical_cols
        assert accounting_standard_for("ASML", "ADR") == "US_GAAP"
        assert accounting_standard_for("TSM", "ADR") == "IFRS"
        assert accounting_standard_for("NVDA", "US") == "US_GAAP"
        assert ACCOUNTING_STANDARD_BY_TICKER["GFS"] == "IFRS"
    finally:
        conn.close()


def test_canonical_filed_date_is_stored_from_raw_fact():
    company = Company("TEST", "USD", "US", 1.0, "standard", "12-31", "US_GAAP")
    result = canonicalize(
        company,
        [raw_flow("interest_paid", 12.5, tag="InterestPaid", taxonomy="us-gaap",
                  filing_date=date(2026, 3, 1))],
        FX,
    )
    fact = _row(result, "interest_paid")
    assert fact.filed_date == date(2026, 3, 1)
    assert fact.accounting_standard == "US_GAAP"
    assert fact.as_row()["filed_date"] == "2026-03-01"
    assert fact.as_row()["accounting_standard"] == "US_GAAP"


def test_legacy_db_migration_adds_and_backfills_columns(tmp_path):
    db_path = tmp_path / "legacy.db"
    legacy = sqlite3.connect(db_path)
    legacy.executescript(
        """
        CREATE TABLE companies (
            ticker TEXT NOT NULL PRIMARY KEY,
            cik TEXT NOT NULL UNIQUE,
            company_name TEXT NOT NULL,
            security_type TEXT NOT NULL,
            reporting_currency TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT 'x',
            updated_at TEXT NOT NULL DEFAULT 'x'
        );
        CREATE TABLE sec_filings (
            filing_id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            accession_number TEXT NOT NULL,
            form_type TEXT NOT NULL,
            filed_date TEXT NOT NULL,
            period_end_date TEXT,
            source_url TEXT NOT NULL
        );
        CREATE TABLE canonical_financials (
            financial_id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticker TEXT NOT NULL,
            filing_id INTEGER NOT NULL,
            statement_type TEXT NOT NULL,
            line_item TEXT NOT NULL,
            period_type TEXT NOT NULL,
            period_end_date TEXT NOT NULL,
            period_start_date TEXT,
            duration_days INTEGER,
            fiscal_year INTEGER NOT NULL,
            fiscal_period TEXT NOT NULL,
            unit_basis TEXT NOT NULL,
            raw_value_local REAL,
            value_local REAL,
            de_cumulation TEXT NOT NULL DEFAULT 'NONE',
            fx_to_usd REAL NOT NULL DEFAULT 1.0,
            value_usd REAL,
            reporting_currency TEXT NOT NULL,
            source_taxonomy TEXT,
            source_tag TEXT,
            quality_flag TEXT NOT NULL DEFAULT 'OK',
            quality_flags TEXT NOT NULL DEFAULT '[]',
            notes TEXT,
            ingested_at TEXT NOT NULL DEFAULT 'x'
        );
        INSERT INTO companies(ticker, cik, company_name, security_type, reporting_currency)
        VALUES ('TSM','0001046179','TSM','ADR','TWD');
        INSERT INTO sec_filings(ticker, accession_number, form_type, filed_date,
            period_end_date, source_url)
        VALUES ('TSM','a1','20-F','2026-04-16','2025-12-31','https://example.test');
        INSERT INTO canonical_financials(ticker, filing_id, statement_type, line_item,
            period_type, period_end_date, fiscal_year, fiscal_period, unit_basis,
            reporting_currency)
        VALUES ('TSM',1,'BS','total_assets','I','2025-12-31',2025,'FY',
                'currency_amount','TWD');
        """
    )
    legacy.commit()
    legacy.close()

    conn = get_connection(db_path)
    try:
        _migrate_frozen_spec_columns(conn)
        conn.commit()
        assert conn.execute(
            "SELECT accounting_standard FROM companies WHERE ticker='TSM'"
        ).fetchone()[0] == "IFRS"
        row = conn.execute(
            "SELECT accounting_standard, filed_date FROM canonical_financials WHERE ticker='TSM'"
        ).fetchone()
        assert tuple(row) == ("IFRS", "2026-04-16")
    finally:
        conn.close()
