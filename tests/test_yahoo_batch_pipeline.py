"""Pytest coverage for scalable 3-stage Yahoo/SEC/AI pipeline."""

from __future__ import annotations

import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

os.environ.setdefault(
    "REFRESH_SEC_HISTORY_PATH",
    str(Path(__import__("tempfile").gettempdir()) / "stock_analysis_test_refresh_sec_history.jsonl"),
)

import src.app as app
import src.database as database
import src.ingestor as ingestor
import src.product_summary as product_summary


def _make_batch_frame(tickers, start="2026-12-10"):
    dates = pd.date_range(start, periods=3, freq="D")
    columns = pd.MultiIndex.from_product(
        [list(tickers), ["Open", "High", "Low", "Close", "Volume"]]
    )
    data = {}
    for idx, ticker in enumerate(tickers):
        base = 100.0 + idx
        data[(ticker, "Open")] = [base, base + 1.0, base + 2.0]
        data[(ticker, "High")] = [base + 2, base + 3, base + 4]
        data[(ticker, "Low")] = [base - 1, base, base + 1]
        data[(ticker, "Close")] = [base + 0.5, base + 1.5, base + 2.5]
        data[(ticker, "Volume")] = [1000, 1100, 1200]
    frame = pd.DataFrame(
        {k: v for k, v in data.items()}, index=dates
    )
    frame.columns = columns
    return frame


def test_batch_yahoo_chunks_default_50_and_scales(tmp_path, monkeypatch):
    db_path = tmp_path / "batch.db"
    monkeypatch.setattr(database, "DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr(database, "DATA_DIR", tmp_path)
    database.init_db(db_path)
    conn = database.get_connection(db_path)
    try:
        conn.executemany(
            "INSERT INTO companies(ticker,cik,company_name,security_type,reporting_currency)"
            " VALUES (?,?,?,?,?)",
            [(f"T{i:03d}", f"{i:010d}", f"Test {i}", "US", "USD")
             for i in range(120)],
        )
        conn.commit()
    finally:
        conn.close()
    tickers = [f"T{i:03d}" for i in range(120)]
    download_calls = []

    def _fake_download(*args, **kwargs):
        selected = list(kwargs.get("tickers") or (args[0] if args else []))
        download_calls.append(selected)
        return _make_batch_frame(selected)

    def _fake_ticker_factory(*args, **kwargs):
        raise AssertionError("include_dividends=False must not call Ticker")

    monkeypatch.setattr(ingestor.yf, "download", _fake_download)
    monkeypatch.setattr(ingestor.yf, "Ticker", _fake_ticker_factory)
    stats = ingestor.refresh_yahoo_portfolio_batch(
        tickers, include_dividends=False
    )
    assert [len(c) for c in download_calls] == [50, 50, 20]
    assert stats["chunks"] == 3
    assert stats["rows"] == 120
    assert stats["dividend_rows"] == 0
    assert stats["errors"] == [] or not any("no price history" in e for e in stats["errors"])
    conn = database.get_connection(db_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM market_daily WHERE ticker LIKE 'T%'"
        ).fetchone()[0] == 120
    finally:
        conn.close()


def test_batch_yahoo_dividends_bounded_concurrency_and_display_only(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "batch_div.db"
    monkeypatch.setattr(database, "DEFAULT_DB_PATH", db_path)
    monkeypatch.setattr(database, "DATA_DIR", tmp_path)
    database.init_db(db_path)
    tickers = [f"D{i:02d}" for i in range(8)]
    conn = database.get_connection(db_path)
    try:
        conn.executemany(
            "INSERT INTO companies(ticker,cik,company_name,security_type,reporting_currency)"
            " VALUES (?,?,?,?,?)",
            [(t, f"{i:010d}", f"Div {i}", "US", "USD")
             for i, t in enumerate(tickers)],
        )
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setattr(
        ingestor.yf, "download",
        lambda *a, **k: _make_batch_frame(
            list(k.get("tickers") or (a[0] if a else []))
        ),
    )
    active = {"now": 0, "max": 0}
    calls = []
    lock = __import__("threading").Lock()

    def _fake_details(ticker, include_dividends):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        calls.append((ticker, include_dividends))
        time.sleep(0.04)
        with lock:
            active["now"] -= 1
        dividends = pd.Series(
            [1.5],
            index=pd.DatetimeIndex(["2026-12-01"]),
        )
        return ticker, {"currency": "USD"}, dividends

    recorded_workers = []
    real_executor = ingestor.ThreadPoolExecutor

    def _recording_executor(max_workers=6, *args, **kwargs):
        recorded_workers.append(max_workers)
        return real_executor(max_workers=max_workers)

    monkeypatch.setattr(ingestor, "ThreadPoolExecutor", _recording_executor)
    monkeypatch.setattr(ingestor, "_fetch_portfolio_ticker_details", _fake_details)
    stats = ingestor.refresh_yahoo_portfolio_batch(
        tickers, include_dividends=True, chunk_size=50, max_workers=6
    )
    assert recorded_workers == [6]
    assert active["max"] <= 6
    assert sorted(c[0] for c in calls) == sorted(tickers)
    assert all(c[1] is True for c in calls)
    assert stats["rows"] == 8
    assert stats["dividend_rows"] == 8
    conn = database.get_connection(db_path)
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM dividend_history WHERE ticker LIKE 'D%'"
        ).fetchone()[0] == 8
        # SEC/canonical tables remain untouched by Yahoo display-only writes.
        assert conn.execute(
            "SELECT COUNT(*) FROM canonical_financials"
        ).fetchone()[0] == 0
    finally:
        conn.close()


def test_auto_refresh_first_of_day_and_hourly_ttl(tmp_path):
    db_path = tmp_path / "auto_ttl.db"
    database.init_db(db_path)
    conn = database.get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO companies(ticker,cik,company_name,security_type,reporting_currency)"
            " VALUES ('TTL1','0000000001','TTL Co','US','USD')"
        )
        conn.execute(
            "INSERT INTO market_daily(ticker,price_date,close_price_local,"
            "fx_to_usd,close_price_usd,fetched_at) VALUES"
            " ('TTL1','2026-12-14',10.0,1.0,10.0,'2026-12-14T23:00:00.000Z')"
        )
        conn.commit()
    finally:
        conn.close()
    now = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
    batch_calls = []

    def _fake_batch(tickers, include_dividends=True):
        batch_calls.append((tuple(tickers), include_dividends))
        return {"rows": len(tickers), "dividend_rows": 1 if include_dividends else 0,
                "errors": [], "api": {}}

    with mock.patch.object(app, "refresh_yahoo_portfolio_batch", side_effect=_fake_batch), \
            mock.patch.object(app.st, "spinner", side_effect=lambda *a, **k: mock.MagicMock()), \
            mock.patch.object(app.st, "cache_data", mock.MagicMock()), \
            mock.patch.object(app, "_clear_market_dependent_caches"):
        first = app.auto_refresh_yahoo_portfolio_once(
            state={}, db_path=db_path, now=now
        )
        second_same_state = app.auto_refresh_yahoo_portfolio_once(
            state={}, db_path=db_path, now=now
        )
        after_hour = app.auto_refresh_yahoo_portfolio_once(
            state={}, db_path=db_path,
            now=now + timedelta(seconds=3601),
        )
        next_day = app.auto_refresh_yahoo_portfolio_once(
            state={}, db_path=db_path,
            now=now + timedelta(days=1),
        )
    assert first is not None and first.get("refreshed") is True
    assert batch_calls[0] == (("TTL1",), True)
    assert second_same_state is not None and second_same_state.get("skipped") is True
    assert second_same_state.get("reason") == "fresh_sqlite_cache"
    assert batch_calls[1] == (("TTL1",), False)
    assert batch_calls[2] == (("TTL1",), True)
    assert len(batch_calls) == 3


def test_ingest_ticker_skips_fresh_already_market_and_refreshes_stale_or_new():
    calls = []
    with mock.patch.object(app, "pipeline_registry_sec",
                           return_value={"gate": "ALREADY", "product_summary": {"ok": True},
                                         "errors": []}), \
            mock.patch.object(app.product_summary, "ingest_summaries_deferred",
                              return_value=True), \
            mock.patch.object(app, "market_daily_is_fresh", return_value=True), \
            mock.patch.object(app, "pipeline_market_daily",
                              side_effect=lambda tickers: calls.append(("market", tickers))
                              or {"errors": []}), \
            mock.patch.object(app.st, "cache_data", mock.MagicMock()), \
            mock.patch.object(app, "cached_ai_preview_context", mock.MagicMock()):
        _stats, market = app.ingest_ticker("FAST")
    assert calls == []
    assert market.get("skipped") is True

    calls.clear()
    with mock.patch.object(app, "pipeline_registry_sec",
                           return_value={"gate": "ALREADY", "product_summary": {"ok": True},
                                         "errors": []}), \
            mock.patch.object(app.product_summary, "ingest_summaries_deferred",
                              return_value=True), \
            mock.patch.object(app, "market_daily_is_fresh", return_value=False), \
            mock.patch.object(app, "pipeline_market_daily",
                              side_effect=lambda tickers: calls.append(("market", tickers))
                              or {"errors": []}), \
            mock.patch.object(app.st, "cache_data", mock.MagicMock()), \
            mock.patch.object(app, "cached_ai_preview_context", mock.MagicMock()):
        app.ingest_ticker("STALE")
    assert calls == [("market", ["STALE"])]

    calls.clear()
    with mock.patch.object(app, "pipeline_registry_sec",
                           return_value={"gate": "NEW", "product_summary": {"ok": True},
                                         "errors": []}), \
            mock.patch.object(app.product_summary, "ingest_summaries_deferred",
                              return_value=True), \
            mock.patch.object(app, "market_daily_is_fresh", return_value=True), \
            mock.patch.object(app, "pipeline_market_daily",
                              side_effect=lambda tickers: calls.append(("market", tickers))
                              or {"errors": []}), \
            mock.patch.object(app.st, "cache_data", mock.MagicMock()), \
            mock.patch.object(app, "cached_ai_preview_context", mock.MagicMock()):
        app.ingest_ticker("NEWCO")
    assert calls == [("market", ["NEWCO"])]


def test_refresh_all_strict_stage_order_yahoo_then_sec_then_ai():
    events = []
    with mock.patch.object(app, "refresh_yahoo_portfolio_batch",
                           side_effect=lambda tickers, include_dividends=True:
                           events.append(("stage1_yahoo", tuple(tickers), include_dividends))
                           or {"rows": len(tickers), "dividend_rows": 0, "errors": [],
                               "per_ticker": {t: {"rows": 1} for t in tickers}}), \
            mock.patch.object(app, "stamp_portfolio_yahoo_refresh_timestamp",
                              return_value=True), \
            mock.patch.object(app.ingestor, "check_sec_accessions_up_to_date",
                              side_effect=lambda ticker: (
                                  events.append(("stage2_check", ticker))
                                  or {"up_to_date": False, "reason": "newer"})), \
            mock.patch.object(app, "pipeline_registry_sec",
                              side_effect=lambda ticker, force_refresh=False: (
                                  events.append(("stage2_sec", ticker, bool(force_refresh)))
                                  or {"gate": "FORCE_REFRESH", "errors": []})), \
            mock.patch.object(app, "latest_annual_accessions",
                              return_value={"S1": "ACC-S1", "S2": "ACC-S2"}), \
            mock.patch.object(app.product_summary, "load_cached_summary",
                              return_value=None), \
            mock.patch.object(app.product_summary, "summarize_tickers_batch",
                              side_effect=lambda tickers, **kwargs: (
                                  events.append(("stage3_ai", tuple(tickers)))
                                  or {"ok": True, "processed": list(tickers),
                                      "skipped": [], "errors": []})), \
            mock.patch.object(app.st, "cache_data", mock.MagicMock()), \
            mock.patch.object(app, "cached_ai_preview_context", mock.MagicMock()):
        result = app.refresh_all_tickers(
            ["S1", "S2"], progress_callback=None, process_ai=True
        )
    kinds = [e[0] for e in events]
    assert kinds[0] == "stage1_yahoo"
    assert events[0][1:] == (("S1", "S2"), True)
    first_ai = kinds.index("stage3_ai")
    assert all(k == "stage2_check" for k in kinds[1:first_ai:2])
    assert all(k == "stage2_sec" for k in kinds[2:first_ai:2])
    assert kinds[first_ai] == "stage3_ai"
    assert events[first_ai][1] == ("S1", "S2")
    assert all("Stage 1/3" in log for log in result["logs"][:1])
    assert any("Stage 2/3" in log for log in result["logs"])
    assert any("Stage 3/3" in log for log in result["logs"])
