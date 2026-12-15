"""Pytest coverage for Refresh SEC upgrade behaviors.

Covers strict SEC accession dedup, high-category chunking + error log,
SPCX queue exclusion + VRAM cleanup, ALREADY auto-summary, and Bank/BDC
Margin AI blocks. Uses temporary DB/cache/log paths only.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest import mock

import src.app as app
import src.ingestor as ingestor
import src.product_summary as product_summary
from src import filing_text


def _make_sec_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE companies (ticker TEXT, security_type TEXT,"
        " sec_sync_status TEXT, last_sec_sync_at TEXT)"
    )
    conn.execute(
        "CREATE TABLE sec_filings (ticker TEXT, accession_number TEXT,"
        " form_type TEXT, filed_date TEXT)"
    )
    conn.execute(
        "INSERT INTO companies VALUES (?,?,?,?)",
        ("ACME", "US", "complete", "2026-01-01T00:00:00+00:00"),
    )
    conn.execute(
        "INSERT INTO sec_filings VALUES (?,?,?,?)",
        ("ACME", "ACC-K1", "10-K", "2026-01-01"),
    )
    conn.execute(
        "INSERT INTO sec_filings VALUES (?,?,?,?)",
        ("ACME", "ACC-Q1", "10-Q", "2026-04-01"),
    )
    conn.commit()
    return conn


def test_sec_accession_dedup_skips_xbrl_and_preserves_sec_timestamp():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        conn = _make_sec_db(Path(tmp) / "sec.db")

        class Filing:
            def __init__(self, acc):
                self.accession_no = acc
            def xbrl(self):
                raise AssertionError("XBRL must not download during check")

        class Company:
            latest = {"10-K": "ACC-K1", "10-Q": "ACC-Q1"}
            def __init__(self, ticker):
                self.ticker = ticker
            def get_filings(self, form=None):
                acc = type(self).latest.get(form)
                return [Filing(acc)] if acc else []

        stamp = "2026-01-01T00:00:00+00:00"
        with mock.patch.object(ingestor, "_ensure_identity", return_value=None), \
                mock.patch.object(ingestor, "_count", return_value=None), \
                mock.patch.object(ingestor, "EdgarCompany", Company):
            same = ingestor.check_sec_accessions_up_to_date("ACME", conn=conn)
            after = conn.execute(
                "SELECT last_sec_sync_at FROM companies WHERE ticker='ACME'"
            ).fetchone()[0]
            Company.latest = {"10-K": "ACC-K2", "10-Q": "ACC-Q1"}
            newer = ingestor.check_sec_accessions_up_to_date("ACME", conn=conn)
        conn.close()
    assert same["up_to_date"] is True
    assert after == stamp
    assert newer["up_to_date"] is False
    assert newer["missing"] == {"10-K": "ACC-K2"}


def test_phase1_skips_sec_but_refreshes_yahoo_and_logs():
    calls, messages = [], []
    with mock.patch.object(app.ingestor, "check_sec_accessions_up_to_date",
                           return_value={"up_to_date": True}), \
            mock.patch.object(app, "pipeline_registry_sec",
                              side_effect=lambda *a, **k: calls.append(("sec", a))), \
            mock.patch.object(app, "pipeline_market_daily",
                              side_effect=lambda tickers: calls.append(("market", tickers)) or {"errors": []}):
        result = app.refresh_all_tickers(
            ["ACME"], progress_callback=lambda *args: messages.append(args[-1]),
            process_ai=False,
        )
    assert not any(c[0] == "sec" for c in calls)
    assert ("market", ["ACME"]) in calls
    assert any("SEC: up-to-date (skipped)" in str(m) for m in messages)
    assert any("Yahoo: refreshed" in str(m) for m in messages)
    assert result["results"][0]["sec_skipped"] is True


def test_phase1_newer_accession_calls_sec_pipeline_force_refresh():
    calls, messages = [], []
    with mock.patch.object(app.ingestor, "check_sec_accessions_up_to_date",
                           return_value={"up_to_date": False,
                                         "missing": {"10-K": "ACC-K2"}}), \
            mock.patch.object(app, "pipeline_registry_sec",
                              side_effect=lambda ticker, force_refresh=False:
                              calls.append(("sec", ticker, force_refresh)) or
                              {"gate": "FORCE_REFRESH", "product_summary": None,
                               "errors": []}), \
            mock.patch.object(app, "pipeline_market_daily",
                              return_value={"errors": []}):
        app.refresh_all_tickers(
            ["ACME"], progress_callback=lambda *args: messages.append(args[-1]),
            process_ai=False,
        )
    assert calls == [("sec", "ACME", True)]
    assert any("SEC: updated" in str(m) for m in messages)


def test_high_category_chunking_merges_under_same_accession(tmp_path):
    cats = {
        "PRODUCT_SERVICE": [f"Cat {i}" for i in range(1, 40)],
        "SEGMENT": ["Seg A", "Seg B", "Seg C"],
    }
    captured = []

    def fake_try(ticker, narrative, categories, **kwargs):
        captured.append({d: list(v) for d, v in categories.items() if v})
        return ({
            d: {name: ["bullet 1", "bullet 2"] for name in names}
            for d, names in categories.items() if names
        }, {"model": "fake", "error": None, "backlog_rpo_note": "",
            "backlog_rpo_points": []})

    cache = tmp_path / "cache.json"
    with mock.patch.object(product_summary, "_try_summarize_with_model",
                           side_effect=fake_try):
        result = product_summary._summarize_with_llm_info(
            "JNJ", "narrative", cats, accession_number="ACC42",
            filing_date="2026-01-01", form_type="10-K", cache_path=cache,
            llm_info={"model": "qwen/qwen3.5-9b", "provider": "ollama",
                      "ready": True, "context_length": 12288},
            timeout=10,
        )
    assert result["ok"] is True
    sizes = [sum(len(v) for v in chunk.values()) for chunk in captured]
    assert len(captured) >= 2 and all(0 < n <= 20 for n in sizes)
    assert sum(sizes) == 42
    record = product_summary.load_cached_summary("JNJ", "ACC42", path=cache)
    assert record is not None
    assert record["accession_number"] == "ACC42"
    assert len(record["summaries"]["PRODUCT_SERVICE"]) == 39
    assert len(record["summaries"]["SEGMENT"]) == 3


def test_product_summary_failure_logs_details(tmp_path, monkeypatch):
    log_path = tmp_path / "errors.log"
    monkeypatch.setenv("PRODUCT_SUMMARY_ERROR_LOG_PATH", str(log_path))
    with mock.patch.object(product_summary, "_try_summarize_with_model",
                           return_value=(None, {"error": "invalid_summary_json",
                                                "message": "bad json output"})):
        result = product_summary._summarize_with_llm_info(
            "JNJ", "narrative", {"PRODUCT_SERVICE": ["Cat1"], "SEGMENT": []},
            accession_number="ACCFAIL", filing_date=None, form_type="10-K",
            cache_path=tmp_path / "cache.json",
            llm_info={"model": "qwen/qwen3.5-9b", "provider": "ollama",
                      "ready": True},
            timeout=10,
        )
    entries = [
        json.loads(line) for line in
        log_path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert result["ok"] is False
    assert entries and entries[-1]["ticker"] == "JNJ"
    assert entries[-1]["stage"]
    assert "bad json" in entries[-1]["reason"]


def test_queue_excludes_empty_accession_and_pending_empty_cleans_session(tmp_path):
    with mock.patch.object(product_summary, "load_cached_summary", return_value=None):
        queue, reasons = app.build_phase2_ai_queue(
            ["SPCX", "AAPL"], {"SPCX": "", "AAPL": "OLD"},
            {"SPCX": "", "AAPL": "NEW"},
        )
    assert queue == ["AAPL"] and "SPCX" not in reasons
    cleanup_calls = []
    with mock.patch.object(filing_text, "get_latest_annual_filing_metadata",
                           return_value=None), \
            mock.patch.object(product_summary, "_cleanup_headless_session",
                              side_effect=lambda session: cleanup_calls.append(session)):
        result = product_summary.summarize_tickers_batch(
            ["SPCX"], conn=sqlite3.connect(":memory:"),
            cache_path=tmp_path / "cache.json",
            llm_info={"ready": True, "provider": "ollama", "model": "m"},
        )
    assert result["no_metadata"] == ["SPCX"]
    assert len(cleanup_calls) == 1


def test_bulk_phase2_cleans_woken_session_on_error():
    cleanup_calls = []
    with mock.patch.object(app, "stored_tickers_for_refresh", return_value=["TST"]), \
            mock.patch.object(app, "latest_annual_accessions",
                              side_effect=lambda tickers, db_path=None: {"TST": "A1"}), \
            mock.patch.object(app, "refresh_all_tickers",
                              return_value={"results": [], "errors": [], "logs": []}), \
            mock.patch.object(product_summary, "load_cached_summary", return_value=None), \
            mock.patch.object(product_summary, "ensure_local_llm_awake",
                              return_value={"ready": True, "provider": "ollama",
                                            "model": "m"}), \
            mock.patch.object(product_summary, "summarize_tickers_batch",
                              side_effect=RuntimeError("phase2 boom")), \
            mock.patch.object(product_summary, "_cleanup_headless_session",
                              side_effect=lambda session: cleanup_calls.append(session)), \
            mock.patch.object(product_summary, "log_product_summary_error"):
        result = app.bulk_refresh_sec_two_phase(tickers=["TST"], batch_size=5)
    assert result["phase2"]["status"] == "error"
    assert len(cleanup_calls) >= 1


def test_bank_margin_invokes_product_descriptions_without_commercial_tables():
    for ticker in ("JPM", "ARCC"):
        calls = []
        with mock.patch.object(app, "load_financial_income_breakdown",
                               return_value={"components": []}), \
                mock.patch.object(app, "is_bdc_company", return_value=ticker == "ARCC"), \
                mock.patch.object(app, "_bank_currency", return_value="USD"), \
                mock.patch.object(app, "render_bank_income_mix"), \
                mock.patch.object(app, "render_bank_income_trend"), \
                mock.patch.object(app, "render_bank_spread"), \
                mock.patch.object(app, "render_geographical_revenue"), \
                mock.patch.object(app, "render_bank_income_table"), \
                mock.patch.object(app.st, "subheader"), \
                mock.patch.object(app.st, "caption"), \
                mock.patch.object(app, "render_product_descriptions",
                                  side_effect=lambda t: calls.append(("desc", t))):
            app.render_bank_revenue_margin(ticker)
        assert calls == [("desc", ticker)]


class _Ctx:
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False


def test_bank_margin_description_heading_and_button_for_jpm_arcc():
    records = {
        "JPM": {
            "ticker": "JPM", "accession_number": "ACC-JPM",
            "form_type": "10-K", "filing_date": "2026-02-13", "model": "local",
            "categories": {"PRODUCT_SERVICE": [], "SEGMENT": [
                "Consumer & Community Banking", "Commercial & Investment Bank",
                "Asset & Wealth Management", "Corporate",
            ]},
            "summaries": {"SEGMENT": {
                "Consumer & Community Banking": ["บริการทางการเงินสำหรับผู้บริโภค"],
                "Commercial & Investment Bank": ["บริการการธนาคารเพื่อการลงทุน"],
                "Asset & Wealth Management": ["บริการจัดการสินทรัพย์"],
                "Corporate": ["กิจกรรมสนับสนุนอื่นๆ ของบริษัท"],
            }},
        },
        "ARCC": {
            "ticker": "ARCC", "accession_number": "ACC-ARCC",
            "form_type": "10-K", "filing_date": "2026-02-04", "model": "local",
            "categories": {"PRODUCT_SERVICE": ["Investment Products and Services"],
                           "SEGMENT": []},
            "summaries": {"PRODUCT_SERVICE": {
                "Investment Products and Services": ["บริการสินเชื่อและการลงทุน"],
            }},
        },
    }
    for ticker, record in records.items():
        markdowns, captions, button_labels = [], [], []
        columns_calls, container_calls, expander_calls = [], [], []
        with mock.patch.object(
                    app, "load_latest_annual_filing_metadata",
                    return_value={"accession_number": record["accession_number"],
                                  "form_type": "10-K", "filed_date": record["filing_date"]}), \
                mock.patch.object(product_summary, "load_cached_summary",
                                  return_value=record), \
                mock.patch.object(app.st, "markdown",
                                  side_effect=lambda value, *a, **k:
                                  markdowns.append(str(value))), \
                mock.patch.object(app.st, "caption",
                                  side_effect=lambda value, *a, **k:
                                  captions.append(str(value))), \
                mock.patch.object(app.st, "button",
                                  side_effect=lambda label, **kwargs:
                                  button_labels.append(str(label)) or False), \
                mock.patch.object(app.st, "columns",
                                  side_effect=lambda spec, *a, **k:
                                  columns_calls.append(spec) or [_Ctx() for _ in range(4)]), \
                mock.patch.object(app.st, "container",
                                  side_effect=lambda *a, **k:
                                  container_calls.append(k) or _Ctx()), \
                mock.patch.object(app.st, "expander",
                                  side_effect=lambda *a, **k:
                                  expander_calls.append((a, k)) or _Ctx()):
            app.render_product_descriptions(ticker)
        joined = " ".join(markdowns)
        assert app.PRODUCT_DESCRIPTION_HEADING in joined
        assert app.PRODUCT_SERVICE_DESCRIPTION_HEADING not in joined
        assert "สรุป/อัปเดตคำอธิบาย (Local AI)" in button_labels
        assert columns_calls and all(spec == 4 for spec in columns_calls)
        assert all(call.get("border") is True for call in container_calls)
        assert all(
            name in joined for name in record["summaries"].get("SEGMENT", {})
        ) or all(
            name in joined for name in record["summaries"].get("PRODUCT_SERVICE", {})
        )


def test_product_description_4col_card_grid_with_overflow_expander():
    names = [f"Category {index}" for index in range(1, 11)]
    record = {
        "ticker": "PFE", "accession_number": "ACC-PFE",
        "form_type": "10-K", "filing_date": "2026-02-01", "model": "local",
        "categories": {"PRODUCT_SERVICE": names, "SEGMENT": []},
        "summaries": {"PRODUCT_SERVICE": {
            name: [f"{name} bullet 1", f"{name} bullet 2"] for name in names
        }},
    }
    markdowns, captions, button_labels = [], [], []
    columns_calls, container_calls, expander_calls = [], [], []
    with mock.patch.object(
                app, "load_latest_annual_filing_metadata",
                return_value={"accession_number": "ACC-PFE",
                              "form_type": "10-K", "filed_date": "2026-02-01"}), \
            mock.patch.object(product_summary, "load_cached_summary",
                              return_value=record), \
            mock.patch.object(app.st, "markdown",
                              side_effect=lambda value, *a, **k:
                              markdowns.append(str(value))), \
            mock.patch.object(app.st, "caption",
                              side_effect=lambda value, *a, **k:
                              captions.append(str(value))), \
            mock.patch.object(app.st, "button",
                              side_effect=lambda label, **kwargs:
                              button_labels.append(str(label)) or False), \
            mock.patch.object(app.st, "columns",
                              side_effect=lambda spec, *a, **k:
                              columns_calls.append(spec) or [_Ctx() for _ in range(4)]), \
            mock.patch.object(app.st, "container",
                              side_effect=lambda *a, **k:
                              container_calls.append(k) or _Ctx()), \
            mock.patch.object(app.st, "expander",
                              side_effect=lambda *a, **k:
                              expander_calls.append((a, k)) or _Ctx()):
        app.render_product_descriptions("PFE")
    joined = " ".join(markdowns)
    assert columns_calls == [4, 4, 4]
    assert len(container_calls) == 10
    assert all(call.get("border") is True for call in container_calls)
    assert expander_calls == [(("ดูหมวดเพิ่มเติม (อีก 2 หมวด)",), {"expanded": False})]
    assert app.PRODUCT_DESCRIPTION_HEADING in joined
    assert "สรุป/อัปเดตคำอธิบาย (Local AI)" in button_labels
    for name in names:
        assert f"**{name}**" in joined
        assert f"{name} bullet 1" in joined
        assert f"{name} bullet 2" in joined


def test_already_ticker_auto_summarizes_missing_cache_and_bank_margin_ui():
    generated = []
    with mock.patch.object(app, "pipeline_registry_sec",
                           return_value={"gate": "ALREADY", "product_summary": None,
                                         "errors": []}), \
            mock.patch.object(app, "pipeline_market_daily",
                              return_value={"errors": []}), \
            mock.patch.object(product_summary, "ingest_summaries_deferred",
                              return_value=False), \
            mock.patch.object(product_summary, "_cached_current_summary",
                              return_value=None), \
            mock.patch.object(product_summary, "generate_product_description",
                              side_effect=lambda ticker, force=False:
                              generated.append((ticker, force)) or {"ok": True}):
        app.ingest_ticker("JNJ")
    assert generated == [("JNJ", False)]

    source = Path(app.__file__).read_text(encoding="utf-8")
    bank_src = source[source.index("def render_bank_revenue_margin"):
                      source.index("_NARRATIVE_CURRENCY_MAP")]
    assert "render_product_descriptions(ticker)" in bank_src
    showcase_src = source[source.index("def render_product_showcase("):
                           source.index("SEGMENT_BAR_PALETTE = (")]
    assert "\n    render_product_descriptions(" in showcase_src
    assert "\n        render_product_descriptions(" not in showcase_src
