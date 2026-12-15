"""Pytest coverage for Refresh SEC stage timing and JSONL history records."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

import src.app as app
import src.product_summary as product_summary


class _Clock:
    def __init__(self, start: float = 100.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


def test_refresh_all_stage_timing_and_append_only_history(tmp_path, monkeypatch):
    history_path = tmp_path / "refresh_sec_history.jsonl"
    monkeypatch.setenv("REFRESH_SEC_HISTORY_PATH", str(history_path))
    clock = _Clock()

    def _fake_batch(tickers, include_dividends=True):
        clock.now += 2.25
        return {
            "rows": len(tickers), "dividend_rows": 2,
            "updated": list(tickers), "chunk_size": 50,
            "include_dividends": bool(include_dividends),
            "per_ticker": {t: {"rows": 1, "dividend_rows": 1} for t in tickers},
            "errors": [], "api": {},
        }

    def _fake_sec_check(ticker):
        if ticker == "A":
            clock.now += 0.4
            return {"up_to_date": True, "reason": "all_latest_accessions_present"}
        clock.now += 0.6
        return {"up_to_date": False, "reason": "newer_accession_found"}

    def _fake_sec_pipeline(ticker, force_refresh=False):
        clock.now += 1.5
        return {"gate": "FORCE_REFRESH", "errors": []}

    def _fake_summarize(queue, **kwargs):
        callback = kwargs.get("progress_callback")
        for index, ticker in enumerate(queue, start=1):
            if callable(callback):
                callback(f"[Batch 1/1 · Ticker {index}/{len(queue)}: {ticker}]")
            clock.now += 0.6 if index == 1 else 0.9
        return {
            "ok": True, "processed": list(queue), "skipped": [], "errors": [],
            "results": {
                "A": {"ok": True, "chunks": 2},
                "B": {"ok": True, "chunks": 1},
            },
        }

    with mock.patch.object(app.time, "perf_counter", side_effect=clock), \
            mock.patch.object(app, "refresh_yahoo_portfolio_batch", side_effect=_fake_batch), \
            mock.patch.object(app, "stamp_portfolio_yahoo_refresh_timestamp", return_value=True), \
            mock.patch.object(app.ingestor, "check_sec_accessions_up_to_date",
                              side_effect=_fake_sec_check), \
            mock.patch.object(app, "pipeline_registry_sec", side_effect=_fake_sec_pipeline), \
            mock.patch.object(app, "latest_annual_accessions",
                              return_value={"A": "ACC-A", "B": "ACC-B"}), \
            mock.patch.object(product_summary, "load_cached_summary", return_value=None), \
            mock.patch.object(product_summary, "summarize_tickers_batch", side_effect=_fake_summarize), \
            mock.patch.object(app.st, "cache_data", mock.MagicMock()), \
            mock.patch.object(app, "cached_ai_preview_context", mock.MagicMock()):
        first = app.refresh_all_tickers(
            ["A", "B"], progress_callback=None, process_ai=True,
            record_history=True,
        )
    timing = first["timing"]
    assert timing["stage1_yahoo_sec"] == pytest.approx(2.25, abs=1e-6)
    assert timing["stage2_sec_check_sec"] == pytest.approx(2.5, abs=1e-6)
    assert timing["stage3_ai_summary_sec"] == pytest.approx(1.5, abs=1e-6)
    assert timing["total_duration_sec"] == pytest.approx(6.25, abs=1e-6)
    assert timing["vram_cleanup_sec"] == 0.0
    assert first["sec_skipped_count"] == 1
    assert first["sec_updated_count"] == 1
    assert first["sec_error_count"] == 0
    assert first["sec_slowest_tickers"][0]["ticker"] == "B"
    assert first["sec_slowest_tickers"][0]["duration_sec"] == pytest.approx(2.1, abs=1e-6)
    assert first["ai_queued_count"] == 2
    assert first["ai_succeeded_count"] == 2
    assert first["ai_failed_count"] == 0
    assert first["ai_skipped_no_annual_count"] == 0
    ai_rows = first["ai_per_ticker"]
    assert [row["ticker"] for row in ai_rows] == ["A", "B"]
    assert [row["chunks"] for row in ai_rows] == [2, 1]
    assert [row["status"] for row in ai_rows] == ["succeeded", "succeeded"]
    assert ai_rows[0]["duration_sec"] == pytest.approx(0.6, abs=1e-6)
    assert ai_rows[1]["duration_sec"] == pytest.approx(0.9, abs=1e-6)
    assert first["chunk_size"] == 50
    assert first["yahoo_updated_count"] == 2
    assert first["include_dividends"] is True

    lines_after_first = history_path.read_text(encoding="utf-8").splitlines()
    assert len(lines_after_first) == 1
    first_record = json.loads(lines_after_first[0])
    assert first_record["stage1_yahoo_sec"] == pytest.approx(2.25, abs=1e-6)
    assert first_record["total_duration_sec"] == pytest.approx(6.25, abs=1e-6)
    assert first_record["ai_per_ticker"][0]["chunks"] == 2

    # Second run: partial SEC error + empty AI queue => persisted, stage3 0.0.
    calls = {"summarize": 0}

    def _fake_summarize_should_not_run(*args, **kwargs):
        calls["summarize"] += 1
        return {"ok": True, "processed": [], "skipped": [], "errors": []}

    with mock.patch.object(app.time, "perf_counter", side_effect=clock), \
            mock.patch.object(app, "refresh_yahoo_portfolio_batch", side_effect=_fake_batch), \
            mock.patch.object(app, "stamp_portfolio_yahoo_refresh_timestamp", return_value=True), \
            mock.patch.object(app.ingestor, "check_sec_accessions_up_to_date",
                              side_effect=RuntimeError("EDGAR timeout")), \
            mock.patch.object(app, "pipeline_registry_sec",
                              side_effect=RuntimeError("ingest failed")), \
            mock.patch.object(app, "latest_annual_accessions", return_value={"X": ""}), \
            mock.patch.object(product_summary, "load_cached_summary", return_value=None), \
            mock.patch.object(product_summary, "summarize_tickers_batch",
                              side_effect=_fake_summarize_should_not_run), \
            mock.patch.object(app.st, "cache_data", mock.MagicMock()), \
            mock.patch.object(app, "cached_ai_preview_context", mock.MagicMock()):
        second = app.refresh_all_tickers(
            ["X"], progress_callback=None, process_ai=True,
            record_history=True,
        )
    assert calls["summarize"] == 0
    assert second["stage3_ai_summary_sec"] == 0.0
    assert second["sec_error_count"] >= 1
    assert second["ai_skipped_no_annual_count"] == 1
    lines_after_second = history_path.read_text(encoding="utf-8").splitlines()
    assert len(lines_after_second) == 2
    assert lines_after_second[0] == lines_after_first[0]
    second_record = json.loads(lines_after_second[1])
    assert second_record["stage3_ai_summary_sec"] == 0.0
    assert second_record["sec_error_count"] >= 1
    assert second_record["ai_queued_count"] == 0


def test_bulk_refresh_timing_vram_cleanup_and_single_history_record(
    tmp_path, monkeypatch
):
    history_path = tmp_path / "bulk_history.jsonl"
    monkeypatch.setenv("REFRESH_SEC_HISTORY_PATH", str(history_path))
    clock = _Clock()

    def _fake_batch(tickers, include_dividends=True):
        clock.now += 1.0
        return {
            "rows": len(tickers), "dividend_rows": 1,
            "updated": list(tickers), "chunk_size": 50,
            "include_dividends": bool(include_dividends),
            "per_ticker": {t: {"rows": 1, "dividend_rows": 1} for t in tickers},
            "errors": [], "api": {},
        }

    def _fake_sec_check(ticker):
        clock.now += 0.25
        return {"up_to_date": True, "reason": "all_latest_accessions_present"}

    wake_session = {"ready": True, "provider": "ollama", "model": "m"}

    def _fake_wake(*args, **kwargs):
        clock.now += 0.1
        return wake_session

    def _fake_cleanup(session):
        clock.now += 0.3

    def _fake_summarize(queue, **kwargs):
        clock.now += 1.2
        return {
            "ok": True, "processed": list(queue), "skipped": [], "errors": [],
            "results": {"T": {"ok": True, "chunks": 2}},
        }

    with mock.patch.object(app.time, "perf_counter", side_effect=clock), \
            mock.patch.object(app, "refresh_yahoo_portfolio_batch", side_effect=_fake_batch), \
            mock.patch.object(app, "stamp_portfolio_yahoo_refresh_timestamp", return_value=True), \
            mock.patch.object(app.ingestor, "check_sec_accessions_up_to_date",
                              side_effect=_fake_sec_check), \
            mock.patch.object(app, "latest_annual_accessions",
                              side_effect=[{"T": "OLD"}, {"T": "NEW"}]), \
            mock.patch.object(product_summary, "load_cached_summary", return_value=None), \
            mock.patch.object(product_summary, "ensure_local_llm_awake",
                              side_effect=_fake_wake), \
            mock.patch.object(product_summary, "detect_local_llm", return_value=None), \
            mock.patch.object(product_summary, "summarize_tickers_batch",
                              side_effect=_fake_summarize), \
            mock.patch.object(product_summary, "_cleanup_headless_session",
                              side_effect=_fake_cleanup), \
            mock.patch.object(app.st, "cache_data", mock.MagicMock()), \
            mock.patch.object(app, "cached_ai_preview_context", mock.MagicMock()):
        result = app.bulk_refresh_sec_two_phase(tickers=["T"], batch_size=5)
    assert result["timing"]["stage1_yahoo_sec"] == pytest.approx(1.0, abs=1e-6)
    assert result["timing"]["stage2_sec_check_sec"] == pytest.approx(0.25, abs=1e-6)
    assert result["vram_cleanup_sec"] == pytest.approx(0.3, abs=1e-6)
    assert result["stage3_ai_summary_sec"] >= 1.5
    assert result["total_duration_sec"] >= result["stage3_ai_summary_sec"]
    assert result["sec_skipped_count"] == 1
    assert result["sec_updated_count"] == 0
    assert result["ai_queued_count"] == 1
    assert result["ai_succeeded_count"] == 1
    lines = history_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1  # bulk persists exactly one combined record
    record = json.loads(lines[0])
    assert record["vram_cleanup_sec"] == pytest.approx(0.3, abs=1e-6)
    assert record["ai_per_ticker"][0]["ticker"] == "T"
    assert record["ai_per_ticker"][0]["status"] == "succeeded"


def test_history_loader_dataframe_and_ui_expander(tmp_path, monkeypatch):
    history_path = tmp_path / "ui_history.jsonl"
    monkeypatch.setenv("REFRESH_SEC_HISTORY_PATH", str(history_path))
    base = {
        "tickers": ["AAPL", "MSFT"], "total_tickers": 2,
        "chunk_size": 50, "yahoo_updated_count": 2, "include_dividends": True,
        "sec_skipped_count": 1, "sec_updated_count": 1, "sec_error_count": 0,
        "sec_slowest_tickers": [], "ai_queued_count": 1,
        "ai_succeeded_count": 1, "ai_failed_count": 0,
        "ai_skipped_no_annual_count": 0, "ai_per_ticker": [],
        "errors": [], "vram_cleanup_sec": 0.1,
    }
    assert app.record_refresh_sec_run({
        **base, "timestamp": "2026-12-15T10:00:00+00:00",
        "stage1_yahoo_sec": 2.0, "stage2_sec_check_sec": 3.0,
        "stage3_ai_summary_sec": 4.0, "total_duration_sec": 9.1,
    })
    assert app.record_refresh_sec_run({
        **base, "timestamp": "2026-12-15T11:00:00+00:00",
        "stage1_yahoo_sec": 2.5, "stage2_sec_check_sec": 3.5,
        "stage3_ai_summary_sec": 0.0, "total_duration_sec": 6.1,
    })
    # Malformed line is skipped safely by loader.
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write("not-json\n")
    assert len(history_path.read_text(encoding="utf-8").splitlines()) == 3
    loaded = app.load_refresh_sec_history(limit=2)
    assert len(loaded) == 2
    assert loaded[0]["timestamp"] == "2026-12-15T11:00:00+00:00"
    assert loaded[1]["timestamp"] == "2026-12-15T10:00:00+00:00"
    frame = app.build_refresh_history_dataframe(loaded)
    assert list(frame.columns) == [
        "Timestamp", "Tickers", "SEC Updated/Skipped", "AI Summarized",
        "Stage 1 Yahoo (s)", "Stage 2 SEC (s)", "Stage 3 AI (s)", "Total (s)",
    ]
    assert frame.iloc[0]["Stage 1 Yahoo (s)"] == "2.50"
    assert frame.iloc[0]["Stage 2 SEC (s)"] == "3.50"
    assert frame.iloc[0]["Stage 3 AI (s)"] == "0.00"
    assert frame.iloc[0]["Total (s)"] == "6.10"
    assert frame.iloc[0]["SEC Updated/Skipped"] == "1/1"
    assert frame.iloc[0]["AI Summarized"] == "1/1"
    assert "AAPL" in frame.iloc[0]["Tickers"]
    summary = app.format_refresh_sec_timing_summary(loaded[0])
    assert summary == (
        "รวม 6.10s — Stage 1 Yahoo: 2.50s | Stage 2 SEC: 3.50s | Stage 3 AI: 0.00s"
    )
    captured = {"expander": None, "frame": None, "caption": []}

    class _Ctx:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False

    def _fake_expander(label, expanded=False, **kwargs):
        captured["expander"] = (label, expanded)
        return _Ctx()

    with mock.patch.object(app.st, "expander", side_effect=_fake_expander), \
            mock.patch.object(app.st, "dataframe",
                              side_effect=lambda frame, **kwargs:
                              captured.__setitem__("frame", frame)), \
            mock.patch.object(app.st, "caption",
                              side_effect=lambda text, **kwargs:
                              captured["caption"].append(str(text))):
        app.render_refresh_sec_history_expander()
    assert captured["expander"] == (
        "ประวัติเวลาการทำงาน Refresh SEC (ย้อนหลัง)", False
    )
    assert captured["frame"] is not None
    assert len(captured["frame"]) == 2
    assert list(captured["frame"].columns)[:4] == [
        "Timestamp", "Tickers", "SEC Updated/Skipped", "AI Summarized"
    ]

def test_render_refresh_sec_button_timing_banner_and_history_expander(
    tmp_path, monkeypatch
):
    history_path = tmp_path / "banner_history.jsonl"
    monkeypatch.setenv("REFRESH_SEC_HISTORY_PATH", str(history_path))
    smart_result = {
        "tickers": 1, "updated": ["AAPL"], "queue": [], "errors": [],
        "phase1": {}, "phase2": {"status": "skipped", "processed": []},
        "stage1_yahoo_sec": 2.0, "stage2_sec_check_sec": 3.0,
        "stage3_ai_summary_sec": 0.0, "vram_cleanup_sec": 0.0,
        "total_duration_sec": 5.0,
        "timing": {"stage1_yahoo_sec": 2.0, "stage2_sec_check_sec": 3.0,
                   "stage3_ai_summary_sec": 0.0, "vram_cleanup_sec": 0.0,
                   "total_duration_sec": 5.0},
    }
    state = {}
    captions = []
    history_calls = []
    rerun_calls = []

    class _StatusCtx:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def update(self, **kwargs):
            return None

    with mock.patch.object(app.st, "session_state", state), \
            mock.patch.object(app.st, "button", return_value=True), \
            mock.patch.object(app.st, "caption",
                              side_effect=lambda text, **kw: captions.append(str(text))), \
            mock.patch.object(app.st, "status", side_effect=lambda *a, **k: _StatusCtx()), \
            mock.patch.object(app.st, "write"), \
            mock.patch.object(app.st, "warning"), \
            mock.patch.object(app.st, "info"), \
            mock.patch.object(app.st, "rerun",
                              side_effect=lambda: rerun_calls.append(True)), \
            mock.patch.object(app, "smart_refresh_all_new_filings",
                              return_value=smart_result), \
            mock.patch.object(app, "render_refresh_sec_history_expander",
                              side_effect=lambda: history_calls.append(True)):
        app.render_refresh_sec_button()
    expected = "รวม 5.00s — Stage 1 Yahoo: 2.00s | Stage 2 SEC: 3.00s | Stage 3 AI: 0.00s"
    assert state.get("refresh_sec_timing_summary") == expected
    assert expected in captions
    assert history_calls == [True]
    assert rerun_calls == [True]
    assert expected in str(state.get("ui_message"))

    # Next page render shows the persisted time banner even without clicking.
    captions.clear()
    state2 = {"refresh_sec_timing_summary": expected}
    with mock.patch.object(app.st, "session_state", state2), \
            mock.patch.object(app.st, "button", return_value=False), \
            mock.patch.object(app.st, "caption",
                              side_effect=lambda text, **kw: captions.append(str(text))), \
            mock.patch.object(app, "render_refresh_sec_history_expander",
                              side_effect=lambda: history_calls.append(True)):
        app.render_refresh_sec_button()
    assert expected in captions
    assert len(history_calls) == 2

