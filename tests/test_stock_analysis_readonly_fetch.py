"""Loader-level checks for Stock Analysis RO live-fetch & sector fair value (no DB writes)."""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "stock_analysis.db"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.app as app  # noqa: E402
import src.calc_engine as calc_engine  # noqa: E402


def _fake_history_frame(rows: int = 30) -> pd.DataFrame:
    idx = pd.date_range("2026-01-01", periods=rows, freq="D")
    base = pd.Series(range(100, 100 + rows), dtype="float64").to_numpy()
    return pd.DataFrame({
        "Open": base - 1.0, "High": base + 1.0, "Low": base - 2.0,
        "Close": base, "Volume": 1000.0,
    }, index=idx)


def test_read_only_does_not_block_load_ohlcv_and_skip_returns_none(monkeypatch):
    app.load_ohlcv.clear()
    monkeypatch.setenv("STOCK_APP_READ_ONLY", "1")
    monkeypatch.delenv("STOCK_APP_SKIP_PRICE_HISTORY", raising=False)
    monkeypatch.delenv("STOCK_APP_SKIP_YAHOO_SNAPSHOT", raising=False)

    calls = []

    class _FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def history(self, **kwargs):
            calls.append(kwargs)
            return _fake_history_frame()

    import yfinance as yf
    monkeypatch.setattr(yf, "Ticker", _FakeTicker)

    data = app.load_ohlcv("ZZRO", "1D")
    assert data is not None and len(data) == 30
    assert len(calls) == 1  # single attempt, no retry loop
    assert calls[0].get("timeout") == app.PRICE_HISTORY_FETCH_TIMEOUT_SECONDS == 90
    assert calls[0].get("auto_adjust") is False

    # Explicit STOCK_APP_SKIP_PRICE_HISTORY=1 blocks even under RO
    app.load_ohlcv.clear()
    monkeypatch.setenv("STOCK_APP_SKIP_PRICE_HISTORY", "1")
    calls.clear()
    assert app.load_ohlcv("ZZRO_SKIP", "1D") is None
    assert calls == []

    src = (ROOT / "src" / "app.py").read_text(encoding="utf-8")
    assert "@st.cache_data(ttl=3600, show_spinner=False)\ndef load_ohlcv(" in src
    assert "@cache_data_with_db_fingerprint(ttl=3600, show_spinner=False)\ndef cached_sector_fair_value(" in src
    assert "def _db_cache_fingerprint() -> tuple[int, int]:" in src
    assert callable(getattr(app.load_ohlcv, "clear", None))
    assert callable(getattr(app.cached_sector_fair_value, "clear", None))


def test_get_price_history_for_chart_ro_network_allowed_and_skip_blocks(monkeypatch):
    monkeypatch.setenv("STOCK_APP_READ_ONLY", "1")
    monkeypatch.delenv("STOCK_APP_SKIP_PRICE_HISTORY", raising=False)
    monkeypatch.setattr(app, "load_ohlcv_from_sqlite", lambda *a, **k: None)
    fake = _fake_history_frame(40)
    calls = []
    monkeypatch.setattr(app, "load_ohlcv", lambda t, tf: calls.append((t, tf)) or fake)
    data = app.get_price_history_for_chart("ZZRO2", "1D", state={})
    assert data is not None and len(data) == 40
    assert calls == [("ZZRO2", "1D")]

    monkeypatch.setenv("STOCK_APP_SKIP_PRICE_HISTORY", "1")
    calls.clear()
    data2 = app.get_price_history_for_chart("ZZRO3", "1D", state={})
    assert data2 is None
    assert calls == []


def test_load_ohlcv_from_sqlite_timeframes(monkeypatch, tmp_path):
    db = tmp_path / "ohlcv_tf.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE market_daily (ticker TEXT, price_date TEXT, close_price_local REAL,"
        " close_price_usd REAL, volume_latest REAL, candle_summary TEXT)"
    )
    start = pd.Timestamp("2025-01-01")
    rows = []
    for i in range(70):
        day = (start + pd.Timedelta(days=i)).date().isoformat()
        close = 100.0 + i
        rows.append(("TFT", day, close, close, 1000.0 + i, None))
    for i in range(3):
        day = (start + pd.Timedelta(days=i)).date().isoformat()
        rows.append(("TINY", day, 50.0 + i, 50.0 + i, 500.0, None))
    conn.executemany("INSERT INTO market_daily VALUES (?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()

    def _conn_factory():
        c = sqlite3.connect(db)
        c.row_factory = sqlite3.Row
        return c

    monkeypatch.setattr(app, "get_connection", _conn_factory)

    # 1H must never return daily rows (no intraday data in SQLite)
    assert app.load_ohlcv_from_sqlite("TFT", "1H") is None
    daily = app.load_ohlcv_from_sqlite("TFT", "1D")
    assert daily is not None and len(daily) == 70
    assert list(daily.columns) == ["Open", "High", "Low", "Close", "Volume"]
    all_rows = app.load_ohlcv_from_sqlite("TFT", "ALL")
    assert all_rows is not None and len(all_rows) == 70
    weekly = app.load_ohlcv_from_sqlite("TFT", "1W")
    assert weekly is not None and len(weekly) >= 2
    assert list(weekly.columns) == ["Open", "High", "Low", "Close", "Volume"]
    monthly = app.load_ohlcv_from_sqlite("TFT", "1M")
    assert monthly is not None and len(monthly) == 3
    # Too few daily rows -> cannot make >=2 weekly/monthly bars
    tiny = app.load_ohlcv_from_sqlite("TINY", "1D")
    assert tiny is not None and len(tiny) == 3
    assert app.load_ohlcv_from_sqlite("TINY", "1W") is None
    assert app.load_ohlcv_from_sqlite("TINY", "1M") is None


def test_historical_price_series_ro_allows_network_skip_empty(monkeypatch):
    calc_engine._PRICE_HISTORY_CACHE.clear()
    monkeypatch.setenv("STOCK_APP_READ_ONLY", "1")
    monkeypatch.delenv("STOCK_APP_SKIP_PRICE_HISTORY", raising=False)
    calls = []

    class _FakeTicker:
        def __init__(self, ticker):
            self.ticker = ticker

        def history(self, **kwargs):
            calls.append(kwargs)
            return _fake_history_frame(30)

    import yfinance as yf
    monkeypatch.setattr(yf, "Ticker", _FakeTicker)
    conn = sqlite3.connect(":memory:")
    try:
        series = calc_engine._historical_price_series(conn, "ZZH", allow_network=True)
        assert len(series) == 30
        assert len(calls) == 1
        assert calls[0].get("timeout") == calc_engine.PRICE_HISTORY_TIMEOUT_SECONDS == 90
        assert calls[0].get("period") == "5y"

        calc_engine._PRICE_HISTORY_CACHE.clear()
        monkeypatch.setenv("STOCK_APP_SKIP_PRICE_HISTORY", "1")
        calls.clear()
        assert calc_engine._historical_price_series(conn, "ZZH2", allow_network=True) == {}
        assert calls == []
        calc_engine._PRICE_HISTORY_CACHE.clear()
        assert calc_engine._historical_price_series(conn, "ZZH3", allow_network=False) == {}
        assert calls == []
    finally:
        conn.close()
        calc_engine._PRICE_HISTORY_CACHE.clear()


def test_sector_fair_value_no_fallback_and_reason(monkeypatch):
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    orig_hist = calc_engine.historical_median_multiples
    try:
        monkeypatch.setattr(
            calc_engine, "historical_median_multiples",
            lambda *a, **k: {"pe_median": None, "ev_ebitda_median": None,
                             "pe_count": 0, "ev_ebitda_count": 0},
        )
        res = calc_engine.calculate_sector_fair_value("AVGO", conn=conn, allow_network=True)
        assert res["fair_value"] is None
        assert res["reason"] == "NO_5Y_PRICE_HISTORY_OR_MEDIAN"
        ev = next(m for m in res["methods"] if m["method"] == "EV/EBITDA")
        pe = next(m for m in res["methods"]
                  if m["method"] == "Trailing P/E (vs Historical Median)")
        for m in (ev, pe):
            assert m["multiple"] is None
            assert m["fair_value"] is None
            assert m["multiple_source"] == "NO_5Y_PRICE_HISTORY_OR_MEDIAN"
            assert m["reason"] == "NO_5Y_PRICE_HISTORY_OR_MEDIAN"
            assert "Fallback" not in str(m.get("basis"))
            assert "12" not in str(m.get("basis")) and "18" not in str(m.get("basis"))
            assert m["history_count"] == 0

        # Median available -> real value (no hardcoded multiple needed)
        monkeypatch.setattr(
            calc_engine, "historical_median_multiples",
            lambda *a, **k: {"pe_median": 18.0, "ev_ebitda_median": 12.0,
                             "pe_count": 5, "ev_ebitda_count": 5},
        )
        res2 = calc_engine.calculate_sector_fair_value("AVGO", conn=conn, allow_network=True)
        assert res2["fair_value"] is not None
        ev2 = next(m for m in res2["methods"] if m["method"] == "EV/EBITDA")
        assert ev2["multiple"] == 12.0
        assert ev2["multiple_source"] == "Historical median"
        assert ev2["reason"] is None
        assert res2["reason"] is None

        # SKIP_PRICE_HISTORY=1 (+ no price_history table in DB) -> None + reason, no network
        calc_engine._PRICE_HISTORY_CACHE.clear()
        monkeypatch.setenv("STOCK_APP_SKIP_PRICE_HISTORY", "1")
        monkeypatch.setenv("STOCK_APP_READ_ONLY", "1")
        monkeypatch.setattr(calc_engine, "historical_median_multiples", orig_hist)
        import yfinance as yf
        net_calls = []

        def _no_network(*a, **k):
            net_calls.append((a, k))
            raise AssertionError("yfinance must not be called when SKIP_PRICE_HISTORY=1")

        monkeypatch.setattr(yf, "Ticker", _no_network)
        res3 = calc_engine.calculate_sector_fair_value("AVGO", conn=conn, allow_network=True)
        assert net_calls == []
        assert res3["fair_value"] is None
        assert res3["reason"] == "NO_5Y_PRICE_HISTORY_OR_MEDIAN"
        for m in res3["methods"]:
            assert m["multiple"] is None and m["fair_value"] is None
    finally:
        conn.close()
        calc_engine._PRICE_HISTORY_CACHE.clear()
