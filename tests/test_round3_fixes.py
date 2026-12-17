"""Round 3 verification: segment hierarchy, SEC narrative, report guards."""

from __future__ import annotations

import sqlite3
from datetime import date

import pandas as pd
import pytest

from src import ai_engine, app, calc_engine, canonical, ingestor, sec_text


def _segment_mem(ticker: str = "SEGT", currency: str = "USD"):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE companies (ticker TEXT, reporting_currency TEXT);
        CREATE TABLE canonical_financials (
            ticker TEXT, statement_type TEXT, line_item TEXT,
            period_type TEXT, period_end_date TEXT, fiscal_year INTEGER,
            fx_to_usd REAL, value_usd REAL
        );
        CREATE TABLE revenue_segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT, fiscal_year INTEGER,
            period_end TEXT, period_type TEXT, dimension_type TEXT,
            segment_name TEXT, revenue REAL, cost_of_revenue REAL,
            operating_income REAL, segment_da REAL, source_tag TEXT
        );
        """
    )
    conn.execute("INSERT INTO companies VALUES (?, ?)", (ticker, currency))
    return conn


def _insert_segment(conn, ticker, year, end, dim, name, revenue=None,
                    source_tag="Revenue", period_type="FY", cost=None, oi=None, da=None):
    conn.execute(
        "INSERT INTO revenue_segments (ticker, fiscal_year, period_end, period_type,"
        " dimension_type, segment_name, revenue, cost_of_revenue, operating_income,"
        " segment_da, source_tag) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (ticker, year, end, period_type, dim, name, revenue, cost, oi, da, source_tag),
    )


def test_segment_parent_subtotal_and_broad_region_suppressed():
    conn = _segment_mem("PARENT")
    # Product parent = iPhone + Mac; Services is an independent child.
    _insert_segment(conn, "PARENT", 2025, "2025-12-31", "PRODUCT_SERVICE", "Product", 300.0)
    _insert_segment(conn, "PARENT", 2025, "2025-12-31", "PRODUCT_SERVICE", "iPhone", 200.0)
    _insert_segment(conn, "PARENT", 2025, "2025-12-31", "PRODUCT_SERVICE", "Mac", 100.0)
    _insert_segment(conn, "PARENT", 2025, "2025-12-31", "PRODUCT_SERVICE", "Services", 50.0)
    # Non US overlaps China + Japan and must be suppressed.
    _insert_segment(conn, "PARENT", 2025, "2025-12-31", "GEOGRAPHY", "United States", 800.0)
    _insert_segment(conn, "PARENT", 2025, "2025-12-31", "GEOGRAPHY", "Non US", 500.0)
    _insert_segment(conn, "PARENT", 2025, "2025-12-31", "GEOGRAPHY", "China", 400.0)
    _insert_segment(conn, "PARENT", 2025, "2025-12-31", "GEOGRAPHY", "Japan", 100.0)
    conn.execute(
        "INSERT INTO canonical_financials VALUES (?,?,?,?,?,?,?,?)",
        ("PARENT", "IS", "revenue", "Y", "2025-12-31", 2025, 1.0, 1300.0),
    )
    analysis = calc_engine.compute_segment_analysis(conn, "PARENT")
    conn.close()
    product_rows = analysis["revenue_mix"]["PRODUCT_SERVICE"]["rows"]
    names = {row["segment_name"] for row in product_rows}
    assert names == {"iPhone", "Mac", "Services"}
    assert "Product" not in names
    reasons = {(item["segment_name"], item["reason"])
               for item in analysis["adjustments_eliminations"]}
    assert ("Product", "PARENT_SUBTOTAL") in reasons
    assert ("Non Us", "BROAD_REGION_OVERLAP") in reasons
    geo_names = {row["segment_name"] for row in analysis["revenue_mix"]["GEOGRAPHY"]["rows"]}
    assert "Non US" not in geo_names


def test_segment_rows_from_dataframe_provenance_and_parent_filter():
    cols = {
        "is_dimensioned": [True] * 6,
        "concept": [
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
            "us-gaap:CostOfGoodsAndServicesSold",
            "us-gaap:DepreciationDepletionAndAmortization",
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
            "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
        ],
        "numeric_value": [200.0, 80.0, 10.0, 100.0, 100.0, 50.0],
        "period_end": ["2025-12-31"] * 6,
        "period_instant": [None] * 6,
        "fiscal_period": ["FY"] * 6,
        "fiscal_year": [2025] * 6,
        "dim_srt_ProductOrServiceAxis": [
            "ProductMember", "ProductMember", "ProductMember",
            "iPhoneMember", "MacMember", "ServicesMember",
        ],
    }
    for axis, _ in ingestor.SEGMENT_AXIS_COLUMNS:
        cols.setdefault(axis, [None] * 6)
    # Parent row (Product=200) equals iPhone+Mac (100+100) -> suppressed.
    df = pd.DataFrame(cols)
    rows = ingestor._segment_rows_from_dataframe(
        df, "PROV", "10-K", date(2026, 2, 1), date(2026, 2, 15)
    )
    by_name = {row["segment_name"]: row for row in rows}
    assert "Product" not in by_name
    assert by_name["I Phone"]["revenue"] == 100.0
    # Revenue provenance survives later cost/D&A facts on the same row.
    cols["numeric_value"] = [200.0, 80.0, 10.0, 100.0, 25.0, 50.0]
    df2 = pd.DataFrame(cols)
    rows2 = {row["segment_name"]: row for row in ingestor._segment_rows_from_dataframe(
        df2, "PROV", "10-K", date(2026, 2, 1), date(2026, 2, 15)
    )}
    assert rows2["Product"]["source_tag"] == \
        "RevenueFromContractWithCustomerExcludingAssessedTax"
    assert rows2["Product"]["revenue"] == 200.0
    assert rows2["Product"]["cost_of_revenue"] == 80.0
    assert rows2["Product"]["segment_da"] == 10.0


def test_segment_currency_usd_and_undisclosed_residual():
    # Non-USD: pie_total and pie shares aligned to USD when FX is available.
    conn = _segment_mem("FXCO", "JPY")
    _insert_segment(conn, "FXCO", 2025, "2025-12-31", "GEOGRAPHY", "Japan", 100_000.0)
    _insert_segment(conn, "FXCO", 2025, "2025-12-31", "GEOGRAPHY", "Other Areas", 50_000.0)
    conn.execute(
        "INSERT INTO canonical_financials VALUES (?,?,?,?,?,?,?,?)",
        ("FXCO", "IS", "revenue", "Y", "2025-12-31", 2025, 0.0068, 1020.0),
    )
    analysis = calc_engine.compute_segment_analysis(conn, "FXCO")
    conn.close()
    geo_mix = analysis["revenue_mix"]["GEOGRAPHY"]
    assert geo_mix["pie_total_currency"] == "USD"
    assert geo_mix["pie_total_local"] == 150_000.0
    assert abs(geo_mix["pie_total"] - 1020.0) < 1e-6

    # Disclosed regions < consolidated revenue -> explicit residual row.
    conn = _segment_mem("RESID", "USD")
    _insert_segment(conn, "RESID", 2025, "2025-12-31", "GEOGRAPHY", "United States", 700.0)
    _insert_segment(conn, "RESID", 2025, "2025-12-31", "GEOGRAPHY", "Japan", 300.0)
    conn.execute(
        "INSERT INTO canonical_financials VALUES (?,?,?,?,?,?,?,?)",
        ("RESID", "IS", "revenue", "Y", "2025-12-31", 2025, 1.0, 2000.0),
    )
    analysis = calc_engine.compute_segment_analysis(conn, "RESID")
    conn.close()
    mix = analysis["revenue_mix"]["GEOGRAPHY"]
    residual = mix["residual_row"]
    assert residual is not None and residual["is_residual"] is True
    assert abs(residual["revenue_usd"] - 1000.0) < 1e-6
    assert "unallocated" in residual["segment_name"].lower()
    assert abs(sum(row["pie_share_pct"] for row in mix["rows"]) - 100.0) < 1e-6
    assert abs(mix["pie_total"] - 2000.0) < 1e-6


def test_sec_text_20f_toc_skip_and_40f_10ka_support():
    doc = (
        "TABLE OF CONTENTS\n"
        "Item 5. Operating and Financial Review and Prospects .......... 54\n"
        "Item 6. Directors, Senior Management and Employees ........... 77\n\n"
        "Item 5. Operating and Financial Review and Prospects\n"
        "Our revenue increased 15% year over year due to strong demand. Margins improved.\n"
        "Liquidity and capital resources remain strong with cash of 1 billion.\n"
        "Item 6. Directors, Senior Management and Employees\nBios here."
    )
    parsed = sec_text.extract_narrative_from_text(doc, "20-F")
    assert "revenue increased 15%" in parsed["mda"]
    assert "liquidity and capital resources" in parsed["mda"].lower()
    assert "54" not in parsed["mda"]

    doc10k = (
        "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations .... 22\n"
        "Item 7A. Quantitative and Qualitative Disclosures .... 40\n\n"
        "Item 1A. Risk Factors\nCompetition and regulation could harm results.\n"
        "Item 2. Properties\nWe lease offices.\n"
        "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations\n"
        "Revenue grew 12% on pricing. Cash flow remains strong. Outlook is stable.\n"
        "Item 7A. Quantitative and Qualitative Disclosures\nInterest rate risk."
    )
    for form in ("10-K/A", "40-F"):
        parsed = sec_text.extract_narrative_from_text(doc10k, form)
        assert "Revenue grew 12%" in parsed["mda"]
        assert "Competition and regulation" in parsed["risk_factors"]

    calls = []

    class _FakeFiling:
        form = "40-F"
        filing_date = "2026-02-01"
        accession_number = "0000000000-26-000001"
        period_of_report = "2025-12-31"
        homepage_url = "https://www.sec.gov/Archives/test"

        def text(self):
            return doc10k

    class _FakeCompany:
        def __init__(self, ticker):
            self.ticker = ticker

        def get_filings(self, form=None):
            calls.append(form)
            if form == "40-F":
                return [_FakeFiling()]
            return []

    old_company = sec_text.Company
    old_ensure = sec_text._ensure_identity
    try:
        sec_text.Company = _FakeCompany
        sec_text._ensure_identity = lambda: None
        result = sec_text.extract_filing_narrative("TEST40F")
    finally:
        sec_text.Company = old_company
        sec_text._ensure_identity = old_ensure
    assert "40-F" in calls and "10-K/A" in calls
    assert result["form_type"] == "40-F"
    assert "Revenue grew 12%" in result["mda"]


def test_single_stage_sentence_aware_budget():
    sentence = "Revenue grew strongly this year with expanding margins and disciplined costs. "
    long_prose = (sentence * 300).strip()
    doc = "Item 7. Management's Discussion and Analysis\n" + long_prose + \
          "\nItem 8. Financial Statements\nStatements"
    parsed = sec_text.extract_narrative_from_text(doc, "10-K")
    assert len(parsed["mda"]) > 12_000  # no pre-truncation at extraction stage
    block = calc_engine._balanced_sec_narrative_block(
        parsed["mda"], "Risk factors text.", max_chars=12000
    )
    assert len(block) <= 12000
    assert block.count("ตัดข้อความ SEC") == 1
    body = block.split(calc_engine.SEC_NARRATIVE_TRUNCATION_NOTE)[0]
    assert body.rstrip().endswith("...") or body.rstrip().endswith(".")


def test_markdown_table_and_section_validation_stricter():
    text = (
        "1) Overview\n   - nested\n   2) nested numbered list\n"
        "2) Business\n3) Financial\n4) MD&A\n5) News\n6) Risk\n7) Valuation\n"
        "8) Peer\n9) Summary\n10) Disclaimer\n"
        "| A | B |\n|---|---|\n| 1 | 2 |\n"
        "| C | D |\n|---|---|\n| 1 | 2\n"
        "| E | F |\n|---|---|\n| 1 |\n"
        "| G | H |\n|---|---|\n| 1 | 2 | |\n"
    )
    sections = ai_engine.section_numbers_in_text(text)
    assert sections.count(2) == 1  # nested 2) is not a top-level section
    issues = ai_engine.validate_markdown_tables(text)
    reasons = {issue["reason"] for issue in issues}
    assert "row_not_closed" in reasons
    assert "truncated_row" in reasons
    assert "cut_off_cell" in reasons


def test_stored_ai_history_validation_flags_incomplete_legacy():
    good_body = "\n".join(
        f"{index}) Section {index}\nContent line for section {index}."
        for index in range(1, 11)
    )
    good_context = "### MD&A\nRevenue increased 12% with strong cash flow.\n### Risk Factors\nRisk prose."
    good = app.validate_stored_ai_analysis({
        "analysis_markdown": good_body,
        "context_snapshot": good_context,
    })
    assert good["is_complete"] is True and good["warning"] == ""

    incomplete = app.validate_stored_ai_analysis({
        "analysis_markdown": "1) Only intro\n| A | B |\n|---|---|\n| 1 | 2",
        "context_snapshot": "### MD&A\nไม่พบหัวข้อ MD&A ในเอกสาร SEC ล่าสุด\n### Risk Factors\nX",
    })
    assert incomplete["is_complete"] is False
    assert 2 in incomplete["missing_sections"]
    assert incomplete["table_issues"]
    assert incomplete["has_mda_context"] is False
    assert "INCOMPLETE LEGACY REPORT" in incomplete["warning"]
    assert "Regenerate" in incomplete["warning"]
