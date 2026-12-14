#!/usr/bin/env python
"""Unit tests for D&A XBRL ingestion mapping (read-only fixture based)."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingestor import _facts_from_dataframe  # noqa: E402


def _frame(rows: list[dict]) -> pd.DataFrame:
    base = {
        "numeric_value": None,
        "is_dimensioned": False,
        "statement_type": "CashFlowStatement",
        "currency": "USD",
        "period_start": "2024-01-01",
        "period_end": "2024-12-31",
        "period_instant": None,
        "fiscal_year": 2024,
        "fiscal_period": "FY",
        "unit_ref": "usd",
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def _map(ticker: str, rows: list[dict], currency: str = "USD"):
    rows = [{"currency": currency, **row} for row in rows]
    return _facts_from_dataframe(
        _frame(rows), currency, "10-K", "test-acc", date(2025, 2, 1), 1,
        ticker=ticker,
    )


def _da_rows(facts):
    return [fact for fact in facts if fact.line_item == "depreciation_amortization"]


def test_avgo_sums_custom_amortization_and_depreciation_only():
    facts = _map("AVGO", [
        {"concept": "avgo:Amortizationofintangibleandrightofuseassets",
         "numeric_value": 8_201_000_000},
        {"concept": "us-gaap:Depreciation", "numeric_value": 574_000_000},
        {"concept": "us-gaap:AmortizationOfIntangibleAssets",
         "numeric_value": 8_062_000_000, "statement_type": "Disclosures"},
        {"concept": "us-gaap:DepreciationDepletionAndAmortization",
         "numeric_value": 9_999_000_000},
    ])
    rows = _da_rows(facts)
    assert len(rows) == 1
    assert rows[0].value == 8_775_000_000
    assert rows[0].source_tag == "Amortizationofintangibleandrightofuseassets+Depreciation"


def test_gfs_uses_cf_total_without_disclosure_components():
    facts = _map("GFS", [
        {"concept": "ifrs-full:AdjustmentsForDepreciationAndAmortisationExpense",
         "numeric_value": 1_314_000_000},
        {"concept": "ifrs-full:DepreciationAndAmortisationExpense",
         "numeric_value": 1_168_000_000, "statement_type": "Disclosures"},
        {"concept": "ifrs-full:DepreciationExpense", "numeric_value": 1_135_000_000,
         "statement_type": "Disclosures"},
        {"concept": "ifrs-full:AmortisationIntangibleAssetsOtherThanGoodwill",
         "numeric_value": 129_000_000, "statement_type": "Disclosures"},
        {"concept": "ifrs-full:DepreciationRightofuseAssets",
         "numeric_value": 50_000_000, "statement_type": "Disclosures"},
    ])
    rows = _da_rows(facts)
    assert len(rows) == 1
    assert rows[0].value == 1_314_000_000
    assert rows[0].statement_type == "CF"


def test_nok_parenthetical_and_disclosure_are_not_double_counted():
    facts = _map("NOK", [
        {"concept": "ifrs-full:AdjustmentsForDepreciationAndAmortisationExpense",
         "numeric_value": 1_119_000_000,
         "statement_type": "CashFlowStatementParenthetical"},
        {"concept": "ifrs-full:DepreciationAndAmortisationExpense",
         "numeric_value": 1_119_000_000, "statement_type": "Disclosures"},
    ], currency="EUR")
    rows = _da_rows(facts)
    assert len(rows) == 1
    assert rows[0].value == 1_119_000_000
    assert rows[0].source_tag == "AdjustmentsForDepreciationAndAmortisationExpense"
    assert rows[0].statement_type == "CF"


def test_tsm_sums_depreciation_and_amortisation_in_twd_only():
    facts = _map("TSM", [
        {"concept": "ifrs-full:AdjustmentsForDepreciationExpense",
         "numeric_value": 679_684_000_000, "currency": "TWD"},
        {"concept": "ifrs-full:AdjustmentsForAmortisationExpense",
         "numeric_value": 8_412_400_000, "currency": "TWD"},
        {"concept": "ifrs-full:AdjustmentsForDepreciationExpense",
         "numeric_value": 21_666_700_000, "currency": "USD"},
        {"concept": "ifrs-full:DepreciationExpense",
         "numeric_value": 679_684_000_000, "currency": "TWD",
         "statement_type": "Disclosures"},
        {"concept": "ifrs-full:DepreciationRightofuseAssets",
         "numeric_value": 4_258_500_000, "currency": "TWD",
         "statement_type": "Disclosures"},
    ], currency="TWD")
    rows = _da_rows(facts)
    assert len(rows) == 1
    assert rows[0].value == 688_096_400_000
    assert rows[0].currency == "TWD"
    assert rows[0].source_tag == "AdjustmentsForDepreciationExpense+AdjustmentsForAmortisationExpense"


def test_arcc_does_not_map_investment_or_financing_amortization():
    facts = _map("ARCC", [
        {"concept": "us-gaap:AccretionAmortizationOfDiscountsAndPremiumsInvestments",
         "numeric_value": 17_000_000},
        {"concept": "us-gaap:AmortizationOfFinancingCosts",
         "numeric_value": 34_000_000},
    ])
    assert _da_rows(facts) == []


def test_existing_total_tag_beats_component_depreciation():
    facts = _map("ASML", [
        {"concept": "us-gaap:DepreciationDepletionAndAmortization",
         "numeric_value": 1_025_900_000},
        {"concept": "us-gaap:Depreciation", "numeric_value": 916_000_000},
        {"concept": "us-gaap:AmortizationOfIntangibleAssets",
         "numeric_value": 123_500_000, "statement_type": "Disclosures"},
    ], currency="EUR")
    rows = _da_rows(facts)
    assert len(rows) == 1
    assert rows[0].value == 1_025_900_000
    assert rows[0].source_tag == "DepreciationDepletionAndAmortization"


def test_nee_capex_sums_four_cf_components_without_disclosure_total():
    facts = _map("NEE", [
        {"concept": "nee:CapitalExpendituresOfFPL",
         "numeric_value": 8_719_000_000},
        {"concept": "nee:IndependentPowerInvestments",
         "numeric_value": 15_332_000_000},
        {"concept": "us-gaap:PaymentsForProceedsFromNuclearFuel",
         "numeric_value": 553_000_000},
        {"concept": "nee:OtherCapitalExpenditures",
         "numeric_value": 2_000_000},
        {"concept": "nee:CapitalExpendituresIndependentPowerInvestmentsAndNuclearFuelPurchases",
         "numeric_value": 24_606_000_000, "statement_type": "CashFlowStatement"},
    ])
    rows = [fact for fact in facts if fact.line_item == "capex"]
    assert len(rows) == 1
    assert rows[0].statement_type == "CF"
    assert rows[0].value == 24_606_000_000
    assert rows[0].source_tag == (
        "CapitalExpendituresOfFPL+IndependentPowerInvestments+"
        "PaymentsForProceedsFromNuclearFuel+OtherCapitalExpenditures"
    )
    assert rows[0].source_taxonomy == "custom"


def test_nee_interest_expense_custom_nondimensional_only():
    facts = _map("NEE", [
        {"concept": "nee:InterestExpenseAggregateExpenses",
         "numeric_value": 4_572_000_000, "statement_type": "IncomeStatement"},
        {"concept": "nee:InterestExpenseAggregateExpenses",
         "numeric_value": 1_284_000_000, "statement_type": "IncomeStatement",
         "is_dimensioned": True},
        {"concept": "us-gaap:InterestExpense",
         "numeric_value": 1_000_000, "statement_type": "Disclosures",
         "is_dimensioned": True},
    ])
    rows = [fact for fact in facts if fact.line_item == "interest_expense"]
    assert len(rows) == 1
    assert rows[0].statement_type == "IS"
    assert rows[0].value == 4_572_000_000
    assert rows[0].source_tag == "InterestExpenseAggregateExpenses"
    assert rows[0].source_taxonomy == "custom"
