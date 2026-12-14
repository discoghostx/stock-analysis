#!/usr/bin/env python
"""Unit tests for SQL-backed Yahoo dividend display storage."""

from __future__ import annotations

import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.database as database  # noqa: E402
import src.ingestor as ingestor  # noqa: E402


def test_market_daily_dividend_migration_is_safe_and_idempotent(tmp_path):
    path = tmp_path / "legacy.db"
    database.init_db(path)
    conn = sqlite3.connect(path)
    try:
        conn.execute("DROP TABLE dividend_history")
        for column in (
            "yahoo_dividend_yield_pct", "yahoo_dividend_rate",
            "yahoo_five_year_avg_yield_pct", "yahoo_ex_dividend_date",
        ):
            conn.execute(f"ALTER TABLE market_daily DROP COLUMN {column}")
        conn.execute(
            "INSERT INTO companies(ticker, cik, company_name, security_type,"
            " reporting_currency) VALUES ('TEST','0000000001','Test Co','US','USD')"
        )
        conn.execute(
            "INSERT INTO market_daily(ticker, price_date, close_price_local,"
            " fx_to_usd, close_price_usd) VALUES ('TEST','2024-01-05',10.0,1.0,10.0)"
        )
        conn.commit()
    finally:
        conn.close()

    database.init_db(path)
    migrated = database.get_connection(path)
    try:
        market_cols = {
            row["name"] for row in migrated.execute("PRAGMA table_info(market_daily)")
        }
        div_cols = [
            row["name"] for row in migrated.execute("PRAGMA table_info(dividend_history)")
        ]
        row = migrated.execute(
            "SELECT close_price_local, yahoo_dividend_yield_pct"
            " FROM market_daily WHERE ticker='TEST'"
        ).fetchone()
        tables = {
            row[0] for row in migrated.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        assert {
            "yahoo_dividend_yield_pct", "yahoo_dividend_rate",
            "yahoo_five_year_avg_yield_pct", "yahoo_ex_dividend_date",
        } <= market_cols
        assert div_cols == [
            "ticker", "ex_date", "fiscal_year", "amount", "currency",
            "price_on_ex_date", "price_date_used", "yield_on_ex_date_pct",
            "pay_date", "source", "fetched_at",
        ]
        assert "dividend_history" in tables
        assert row["close_price_local"] == 10.0
        assert row["yahoo_dividend_yield_pct"] is None
        version = migrated.execute("PRAGMA user_version").fetchone()[0]
        assert version == database.SCHEMA_VERSION
    finally:
        migrated.close()
    # Idempotent second init preserves schema and row.
    database.init_db(path)
    again = database.get_connection(path)
    try:
        assert again.execute(
            "SELECT count(*) FROM market_daily WHERE ticker='TEST'"
        ).fetchone()[0] == 1
    finally:
        again.close()


class _FakeHistoryFrame(pd.DataFrame):
    pass


class _FakeTicker:
    def __init__(self, ticker):
        self.ticker = ticker
        self.history_calls = []

    @property
    def info(self):
        return {
            "sharesOutstanding": 1000,
            "marketCap": 200000.0,
            "beta": 1.0,
            "forwardEps": 2.0,
            "earningsGrowth": 0.05,
            "dividendYield": 1.5,
            "dividendRate": 2.0,
            "fiveYearAvgDividendYield": 1.2,
            "exDividendDate": 1797811200,  # 2026-12-21 UTC
            "currency": "USD",
        }

    @property
    def dividends(self):
        return pd.Series(
            [0.50, 0.25],
            index=pd.to_datetime(["2024-01-06", "2010-01-06"]),
            dtype=float,
        )

    @property
    def calendar(self):
        return {}

    def history(self, **kwargs):
        self.history_calls.append(kwargs)
        if kwargs.get("period") == "7d":
            frame = pd.DataFrame(
                {"Close": [199.0, 200.0]},
                index=pd.to_datetime(["2026-12-10", "2026-12-11"]),
            )
            return _FakeHistoryFrame(frame)
        # Non-trading ex-date 2024-01-06 (Saturday): nearest is 2024-01-05.
        frame = pd.DataFrame(
            {"Close": [10.0, 11.0, 12.0, 200.0]},
            index=pd.to_datetime(
                ["2024-01-04", "2024-01-05", "2024-01-08", "2026-12-11"]
            ),
        )
        return _FakeHistoryFrame(frame)


def test_pipeline_market_daily_fetches_yahoo_snapshot_and_dividend_history(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "dividends.db"
    monkeypatch.setattr(database, "DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr(database, "DATA_DIR", tmp_path)
    database.init_db(db_path)
    conn = database.get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO companies(ticker, cik, company_name, security_type,"
            " reporting_currency) VALUES ('TEST','0000000001','Test Co','US','USD')"
        )
        conn.commit()
    finally:
        conn.close()

    fake = _FakeTicker("TEST")
    monkeypatch.setattr(ingestor.yf, "Ticker", lambda ticker: fake)
    stats = ingestor.pipeline_market_daily(["TEST"])
    assert stats["rows"] == 1
    assert stats["dividend_rows"] == 1
    assert stats["errors"] == []
    assert any(call.get("auto_adjust") is False for call in fake.history_calls if "start" in call)

    conn = database.get_connection(db_path)
    try:
        market = dict(conn.execute(
            "SELECT * FROM market_daily WHERE ticker='TEST'"
        ).fetchone())
        assert market["yahoo_dividend_yield_pct"] == 1.5
        assert market["yahoo_dividend_rate"] == 2.0
        assert market["yahoo_five_year_avg_yield_pct"] == 1.2
        assert market["yahoo_ex_dividend_date"] == "2026-12-21"
        history = [dict(row) for row in conn.execute(
            "SELECT * FROM dividend_history WHERE ticker='TEST'"
        ).fetchall()]
        assert len(history) == 1
        row = history[0]
        assert row["ex_date"] == "2024-01-06"
        assert row["fiscal_year"] == 2024
        assert row["amount"] == 0.50
        assert row["currency"] == "USD"
        assert row["price_on_ex_date"] == 11.0
        assert row["price_date_used"] == "2024-01-05"
        assert row["yield_on_ex_date_pct"] == pytest.approx(0.50 / 11.0 * 100.0)
        assert row["pay_date"] is None
        assert row["source"] == "yfinance"
    finally:
        conn.close()

    # Refresh/upsert is idempotent.
    stats2 = ingestor.pipeline_market_daily(["TEST"])
    assert stats2["dividend_rows"] == 1
    conn = database.get_connection(db_path)
    try:
        assert conn.execute(
            "SELECT count(*) FROM dividend_history WHERE ticker='TEST'"
        ).fetchone()[0] == 1
    finally:
        conn.close()
