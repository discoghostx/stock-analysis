"""Regression tests for the multi-class share-denominator override
(Option A+ / Tier 1) and the market_quality helpers.

Covers:
  1. IONQ keeps market shares (override None) after the Yahoo market_cap /
     price mismatch.
  2. Single-class names (TMDX / SOLV / TJX / INTC / QUBT) are not bumped up,
     even with a simulated ±10% market_cap glitch.
  3. GOOGL / META / PLTR keep their FY-diluted override; SPCX (10-Q only, no
     FY diluted row) now uses the latest quarterly diluted_wa (Tier 1).
  4. src.market_quality pure helpers (flag, merge, parse, evidence gate) and
     the ingestor row helper, including a temp DB with no canonical table.
  5. app._parse_yahoo_snapshot_note tolerates a trailing MC flag.

All database connections are read-only or in-memory; simulated glitches mutate
a dict copy of the market row, never the real database.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "stock_analysis.db"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.market_quality import (  # noqa: E402
    MC_SHARES_INCONSISTENT_PREFIX,
    SNAPSHOT_NOTE_PREFIX,
    build_mc_share_flag,
    mc_share_divergence,
    merge_quality_notes,
    multiclass_evidence,
    parse_snapshot_note,
)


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


def test_multiclass_overrides_unchanged_and_spcx_q_fallback():
    from src.calc_engine import _latest_diluted_q

    conn = _ro_conn()
    try:
        for ticker, expected in (
            ("GOOGL", 12_230_000_000.0),
            ("META", 2_574_000_000.0),
            ("PLTR", 2_565_197_000.0),
        ):
            assert _ov(conn, ticker) == pytest.approx(expected), ticker
            assert _sfv(conn, ticker) == pytest.approx(expected), ticker

        # SPCX: 10-Q-only filer with no FY diluted_wa row -> Tier 1 uses the
        # latest quarterly diluted_wa (12.475B) instead of Yahoo mc/price.
        _, market = _company_market(conn, "SPCX")
        market_shares = float(market["shares_outstanding"])
        q_diluted = _latest_diluted_q(conn, "SPCX")
        assert q_diluted is not None
        assert _ov(conn, "SPCX") == pytest.approx(q_diluted)
        assert _sfv(conn, "SPCX") == pytest.approx(q_diluted)
        assert q_diluted > market_shares
    finally:
        conn.close()


def test_mc_share_divergence_and_flag():
    price, mc, shares = 29.97, 15_298_245_632.0, 462_881_896.0
    div = mc_share_divergence(price, mc, shares)
    assert div is not None and 0.09 < div < 0.11

    # invalid / missing inputs -> None
    assert mc_share_divergence(None, mc, shares) is None
    assert mc_share_divergence(price, mc, None) is None
    assert mc_share_divergence(0, mc, shares) is None
    assert mc_share_divergence(price, -1.0, shares) is None
    assert mc_share_divergence(float("nan"), mc, shares) is None

    flag = build_mc_share_flag(price, mc, shares)
    assert flag is not None
    assert flag.startswith(MC_SHARES_INCONSISTENT_PREFIX)
    assert "+10.3%" in flag

    # multi-class evidence suppresses the flag; False/None still flag.
    assert build_mc_share_flag(
        279.92, 3_441_336_516_608.0, 5_888_000_000.0, multiclass_evidence=True
    ) is None
    assert build_mc_share_flag(price, mc, shares, multiclass_evidence=False) is not None
    assert build_mc_share_flag(price, mc, shares, multiclass_evidence=None) is not None

    # consistent pair and missing data -> None
    assert build_mc_share_flag(100.0, 100.0 * 1_000_000.0, 1_000_000.0) is None
    assert build_mc_share_flag(None, mc, shares) is None


def test_merge_quality_notes_preserves_snapshot_and_is_idempotent():
    snap = SNAPSHOT_NOTE_PREFIX + json.dumps({"sector": "Technology", "price": 10.5})
    flag = MC_SHARES_INCONSISTENT_PREFIX + ": mc/px=510.45M vs shares=462.88M (+10.3%)"

    merged = merge_quality_notes(snap, flag=flag)
    assert merged.startswith(SNAPSHOT_NOTE_PREFIX)
    assert parse_snapshot_note(merged) == {"sector": "Technology", "price": 10.5}
    assert merged.count(MC_SHARES_INCONSISTENT_PREFIX) == 1
    assert merged.endswith(flag)

    again = merge_quality_notes(merged, flag=flag)
    assert again == merged  # idempotent

    flagged_plain = merge_quality_notes("info empty", flag=flag)
    assert flagged_plain.startswith("info empty")
    assert flagged_plain.count(MC_SHARES_INCONSISTENT_PREFIX) == 1


def test_merge_quality_notes_clear_flag_and_missing_info_behaviour():
    snap = SNAPSHOT_NOTE_PREFIX + json.dumps({"a": 1})
    old_flag = MC_SHARES_INCONSISTENT_PREFIX + ": old"
    flagged = merge_quality_notes(f"{snap} | info empty", flag=old_flag)

    cleared = merge_quality_notes(flagged, clear_flag=True)
    assert MC_SHARES_INCONSISTENT_PREFIX not in cleared
    assert parse_snapshot_note(cleared) == {"a": 1}
    assert "info empty" in cleared

    # flag None + clear_flag False (missing/incomplete data) keeps old flag
    kept = merge_quality_notes(flagged, flag=None, clear_flag=False)
    assert old_flag in kept

    # new flag replaces old flag (no duplicates)
    replaced = merge_quality_notes(flagged, flag=MC_SHARES_INCONSISTENT_PREFIX + ": new")
    assert replaced.count(MC_SHARES_INCONSISTENT_PREFIX) == 1
    assert ": new" in replaced and ": old" not in replaced

    # snapshot replacement keeps existing flag when flag=None / clear=False
    snap2 = SNAPSHOT_NOTE_PREFIX + json.dumps({"b": 2})
    new_snap = merge_quality_notes(flagged, snapshot_note=snap2)
    assert parse_snapshot_note(new_snap) == {"b": 2}
    assert old_flag in new_snap

    # malformed snapshot text never raises
    bad = merge_quality_notes(SNAPSHOT_NOTE_PREFIX + "{bad json", flag=old_flag)
    assert old_flag in bad


def test_multiclass_evidence_missing_tables_and_rows():
    conn = sqlite3.connect(":memory:")
    try:
        # no canonical_financials table yet -> None (never raises)
        assert multiclass_evidence(conn, "ANT") is None
        conn.execute(
            "CREATE TABLE canonical_financials (ticker TEXT, statement_type TEXT,"
            " line_item TEXT, period_type TEXT, period_end_date TEXT, value_usd REAL)"
        )
        assert multiclass_evidence(conn, "ANT") is None  # table exists, no rows
        conn.executemany(
            "INSERT INTO canonical_financials VALUES (?,?,?,?,?,?)",
            [
                ("GOOGL", "IS", "shares_basic_wa", "Q", "2026-09-30", 12_256_000_000.0),
                ("GOOGL", "BS", "shares_outstanding", "I", "2026-10-21", 5_888_000_000.0),
                ("IONQ", "IS", "shares_basic_wa", "Q", "2026-09-30", 388_585_082.0),
                ("IONQ", "BS", "shares_outstanding", "I", "2026-10-28", 432_462_651.0),
            ],
        )
        assert multiclass_evidence(conn, "GOOGL") is True
        assert multiclass_evidence(conn, "IONQ") is False
        assert multiclass_evidence(conn, "") is None
    finally:
        conn.close()


def test_ingestor_apply_mc_share_flag_merges_existing_notes():
    from src import ingestor

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            "CREATE TABLE market_daily (ticker TEXT, price_date TEXT, quality_notes TEXT)"
        )
        snap = SNAPSHOT_NOTE_PREFIX + json.dumps({"sector": "Technology"})
        conn.execute(
            "INSERT INTO market_daily VALUES (?,?,?)", ("IONQ", "2026-12-16", snap)
        )
        # Divergent Yahoo pair (mc/price 510.45M vs shares 462.88M): flag is
        # added while the existing snapshot note survives at the start.
        row = {
            "ticker": "IONQ", "price_date": "2026-12-16",
            "close_price_usd": 29.97, "market_cap_usd": 15_298_245_632.0,
            "shares_outstanding": 462_881_896.0, "quality_notes": None,
        }
        ingestor._apply_mc_share_flag_to_row(conn, row)
        notes = row["quality_notes"]
        assert notes.startswith(SNAPSHOT_NOTE_PREFIX)
        assert parse_snapshot_note(notes) == {"sector": "Technology"}
        assert notes.count(MC_SHARES_INCONSISTENT_PREFIX) == 1

        # Save it and re-run with a consistent pair -> flag cleared, snapshot kept.
        conn.execute(
            "UPDATE market_daily SET quality_notes=? WHERE ticker='IONQ'", (notes,)
        )
        row2 = dict(row, market_cap_usd=29.97 * 462_881_896.0)
        ingestor._apply_mc_share_flag_to_row(conn, row2)
        assert MC_SHARES_INCONSISTENT_PREFIX not in row2["quality_notes"]
        assert parse_snapshot_note(row2["quality_notes"]) == {"sector": "Technology"}

        # Missing data (no market_cap) -> existing flag is kept untouched.
        conn.execute(
            "UPDATE market_daily SET quality_notes=? WHERE ticker='IONQ'", (notes,)
        )
        row3 = dict(row, market_cap_usd=None)
        ingestor._apply_mc_share_flag_to_row(conn, row3)
        assert row3["quality_notes"].count(MC_SHARES_INCONSISTENT_PREFIX) == 1
        assert parse_snapshot_note(row3["quality_notes"]) == {"sector": "Technology"}
    finally:
        conn.close()


def test_ingestor_apply_mc_share_flag_uses_existing_values_for_hourly_row():
    """Hourly portfolio batches carry only close_price_usd (info={} → mc/shares
    are None in the prepared row) while ON CONFLICT COALESCE keeps the existing
    DB values; the flag must be evaluated against those post-COALESCE values."""
    from src import ingestor

    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            "CREATE TABLE market_daily ("
            "ticker TEXT NOT NULL, price_date TEXT NOT NULL, quality_notes TEXT,"
            "close_price_usd REAL, market_cap_usd REAL, shares_outstanding REAL,"
            "PRIMARY KEY (ticker, price_date))"
        )
        conn.execute(
            "INSERT INTO market_daily(ticker, price_date, close_price_usd,"
            "market_cap_usd, shares_outstanding, quality_notes)"
            " VALUES ('IONQ', '2026-12-16', 29.97, 15298245632.0, 462881896.0, NULL)"
        )
        # hourly prepared row: only price present, mc/shares are None
        row = {
            "ticker": "IONQ", "price_date": "2026-12-16",
            "close_price_usd": 29.97, "market_cap_usd": None,
            "shares_outstanding": None, "quality_notes": None,
        }
        ingestor._apply_mc_share_flag_to_row(conn, row)
        notes = row["quality_notes"]
        assert notes is not None
        assert notes.startswith(MC_SHARES_INCONSISTENT_PREFIX)
        assert "510.45M" in notes and "462.88M" in notes
        assert "+10.3%" in notes
        # simulate the ON CONFLICT upsert: COALESCE keeps old mc/shares and the
        # merged quality_notes string is persisted
        conn.execute(
            "INSERT INTO market_daily(ticker, price_date, close_price_usd,"
            "market_cap_usd, shares_outstanding, quality_notes)"
            " VALUES (?,?,?,?,?,?)"
            " ON CONFLICT(ticker, price_date) DO UPDATE SET"
            " close_price_usd=excluded.close_price_usd,"
            " market_cap_usd=COALESCE(excluded.market_cap_usd, market_daily.market_cap_usd),"
            " shares_outstanding=COALESCE(excluded.shares_outstanding, market_daily.shares_outstanding),"
            " quality_notes=COALESCE(excluded.quality_notes, market_daily.quality_notes)",
            ("IONQ", "2026-12-16", 29.97, None, None, notes),
        )
        stored = conn.execute(
            "SELECT quality_notes, market_cap_usd, shares_outstanding FROM market_daily"
            " WHERE ticker='IONQ' AND price_date='2026-12-16'"
        ).fetchone()
        assert stored[0] == notes
        assert stored[1] == 15298245632.0 and stored[2] == 462881896.0

        # no existing row for the new price_date + missing info -> no crash
        row_new = {
            "ticker": "IONQ", "price_date": "2026-12-17",
            "close_price_usd": 30.5, "market_cap_usd": None,
            "shares_outstanding": None, "quality_notes": None,
        }
        ingestor._apply_mc_share_flag_to_row(conn, row_new)
        assert row_new["quality_notes"] is None

        # brand-new ticker, full divergent values, no existing row -> flag set
        row_fresh = {
            "ticker": "NEWCO", "price_date": "2026-12-17",
            "close_price_usd": 10.0, "market_cap_usd": 5100.0,
            "shares_outstanding": 100.0, "quality_notes": None,
        }
        ingestor._apply_mc_share_flag_to_row(conn, row_fresh)
        assert row_fresh["quality_notes"].startswith(MC_SHARES_INCONSISTENT_PREFIX)
    finally:
        conn.close()


def test_parse_yahoo_snapshot_note_tolerates_trailing_flag():
    os.environ.setdefault("STOCK_APP_SKIP_YAHOO_SNAPSHOT", "1")
    from src import app

    note = (
        app.YAHOO_SNAPSHOT_NOTE_PREFIX
        + json.dumps({"sector": "Technology", "target_mean": 503.98})
        + " | "
        + MC_SHARES_INCONSISTENT_PREFIX
        + ": mc/px=510.45M vs shares=462.88M (+10.3%)"
    )
    parsed = app._parse_yahoo_snapshot_note(note)
    assert parsed.get("sector") == "Technology"
    assert parsed.get("target_mean") == 503.98
    assert app._parse_yahoo_snapshot_note("info empty") == {}
    assert app._parse_yahoo_snapshot_note(None) == {}
