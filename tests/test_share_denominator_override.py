"""Regression tests for the multi-class share-denominator override (Option A+).

Covers:
  1. IONQ keeps market shares (override is None) after the Yahoo market_cap /
     price mismatch — the FY diluted figure is single-class and stale.
  2. Single-class names (TMDX / SOLV / TJX / INTC / QUBT) must not be bumped
     up even when a +10% market_cap glitch poisons the mc/price reference.
  3. GOOGL / META / PLTR keep their FY-diluted override and SPCX keeps the
     market_cap/price fallback (10-Q only filer, no FY diluted row).

All connections are read-only; the simulated glitch mutates an in-memory
dict copy of the market row, never the database.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "stock_analysis.db"


def _ro_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _company_market(conn, ticker: str):
    company = conn.execute(
        "SELECT * FROM companies WHERE ticker=?", (ticker,)
    ).fetchone()
    market = conn.execute(
        "SELECT * FROM market_daily WHERE ticker=? ORDER BY price_date DESC LIMIT 1",
        (ticker,),
    ).fetchone()
    return company, market


def _market_with_mc_mult(market, mc_mult: float):
    if mc_mult == 1.0:
        return market
    fake = dict(market)
    fake["market_cap_usd"] = float(market["market_cap_usd"]) * mc_mult
    return fake


def _ov(conn, ticker: str, mc_mult: float = 1.0):
    from src.calc_engine import _non_adr_share_denominator_override

    company, market = _company_market(conn, ticker)
    market = _market_with_mc_mult(market, mc_mult)
    market_shares = float(market["shares_outstanding"])
    return _non_adr_share_denominator_override(conn, ticker, company, market, market_shares)


def _sfv(conn, ticker: str, mc_mult: float = 1.0):
    from src.calc_engine import _shares_for_valuation

    company, market = _company_market(conn, ticker)
    market = _market_with_mc_mult(market, mc_mult)
    return _shares_for_valuation(conn, ticker, company, market)


def test_ionq_override_is_none_and_uses_market_shares():
    from src.calc_engine import ValuationParams, _value_stock

    conn = _ro_conn()
    try:
        _, market = _company_market(conn, "IONQ")
        market_shares = float(market["shares_outstanding"])
        # Evidence gate fails closed: basic_wa < BS shares => no override.
        assert _ov(conn, "IONQ") is None
        assert _sfv(conn, "IONQ") == pytest.approx(market_shares)
        valuation = _value_stock(conn, "IONQ", ValuationParams())
        assert valuation.shares == pytest.approx(market_shares)
    finally:
        conn.close()


def test_single_class_names_not_bumped_by_market_cap_glitch():
    conn = _ro_conn()
    try:
        for ticker in ("TMDX", "SOLV", "TJX", "INTC", "QUBT"):
            _, market = _company_market(conn, ticker)
            market_shares = float(market["shares_outstanding"])
            for mult in (1.0, 1.10, 0.90):
                assert _ov(conn, ticker, mult) is None, (ticker, mult)
                assert _sfv(conn, ticker, mult) == pytest.approx(market_shares), (
                    ticker,
                    mult,
                )
    finally:
        conn.close()


def test_multiclass_overrides_unchanged():
    conn = _ro_conn()
    try:
        for ticker, expected in (
            ("GOOGL", 12_230_000_000.0),
            ("META", 2_574_000_000.0),
            ("PLTR", 2_565_197_000.0),
        ):
            assert _ov(conn, ticker) == pytest.approx(expected), ticker
            assert _sfv(conn, ticker) == pytest.approx(expected), ticker

        # SPCX: 10-Q-only filer with no FY diluted_wa row -> market_cap/price
        # fallback (upward only; market shares are one share class).
        _, market = _company_market(conn, "SPCX")
        market_shares = float(market["shares_outstanding"])
        mc_per_share = float(market["market_cap_usd"]) / float(market["close_price_usd"])
        spcx = _ov(conn, "SPCX")
        assert spcx is not None
        assert spcx > market_shares
        assert spcx == pytest.approx(mc_per_share)
        assert _sfv(conn, "SPCX") == pytest.approx(mc_per_share)
    finally:
        conn.close()
