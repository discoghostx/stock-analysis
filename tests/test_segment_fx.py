#!/usr/bin/env python
"""Focused tests for Revenue Deep Dive Section 5 USD FX lookup rules."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calc_engine import compute_segment_analysis  # noqa: E402


def _segment_conn(reporting_currency: str):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE companies (
            ticker TEXT PRIMARY KEY,
            reporting_currency TEXT,
            adr_ratio REAL DEFAULT 1.0
        );
        CREATE TABLE canonical_financials (
            ticker TEXT,
            statement_type TEXT,
            line_item TEXT,
            period_type TEXT,
            fiscal_year INTEGER,
            period_end_date TEXT,
            fx_to_usd REAL,
            value_usd REAL
        );
        CREATE TABLE revenue_segments (
            ticker TEXT,
            fiscal_year INTEGER,
            period_end TEXT,
            period_type TEXT,
            dimension_type TEXT,
            segment_name TEXT,
            revenue REAL,
            cost_of_revenue REAL,
            operating_income REAL,
            segment_da REAL,
            source_tag TEXT
        );
        """
    )
    conn.execute(
        "INSERT INTO companies(ticker, reporting_currency, adr_ratio) VALUES (?, ?, ?)",
        ("TEST", reporting_currency, 5.0),
    )
    return conn


def test_non_usd_segment_uses_flow_fx_and_missing_fx_stays_none():
    conn = _segment_conn("EUR")
    # Matching period-average flow FX from an IS/CF row.
    conn.execute(
        "INSERT INTO canonical_financials VALUES (?,?,?,?,?,?,?,?)",
        ("TEST", "IS", "revenue", "Y", 2025, "2025-12-31", 1.25, 1250.0),
    )
    conn.executemany(
        "INSERT INTO revenue_segments VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("TEST", 2025, "2025-12-31", "FY", "SEGMENT", "Matched", 100.0,
             None, 20.0, 5.0, "Revenue"),
            ("TEST", 2024, "2024-12-31", "FY", "SEGMENT", "MissingFX", 100.0,
             None, 20.0, 5.0, "Revenue"),
        ],
    )
    analysis = compute_segment_analysis(conn, "TEST")
    matched = next(row for row in analysis["rows"]
                   if row["segment_name"] == "Matched")
    missing = next(row for row in analysis["rows"]
                   if row["segment_name"] == "MissingFX")
    assert matched["fx_to_usd"] == 1.25
    # Aggregate conversion only: adr_ratio 5.0 must NOT be multiplied.
    assert matched["revenue_usd"] == 125.0
    assert matched["operating_income_usd"] == 25.0
    assert matched["segment_da_usd"] == 6.25
    assert matched["segment_ebitda_usd"] == 31.25
    assert missing["fx_to_usd"] is None
    assert missing["revenue_usd"] is None
    assert missing["segment_ebitda_usd"] is None
    conn.close()


def test_usd_reporter_uses_fx_one_without_canonical_flow_rows():
    conn = _segment_conn("USD")
    conn.execute(
        "INSERT INTO revenue_segments VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("TEST", 2025, "2025-12-31", "FY", "SEGMENT", "US", 100.0,
         None, 20.0, 5.0, "Revenue"),
    )
    analysis = compute_segment_analysis(conn, "TEST")
    row = analysis["rows"][0]
    assert row["fx_to_usd"] == 1.0
    assert row["revenue_usd"] == 100.0
    assert row["segment_ebitda_usd"] == 25.0
    conn.close()
