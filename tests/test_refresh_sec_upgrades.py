"""Pytest coverage for Refresh SEC upgrade behaviors.

Covers strict SEC accession dedup, high-category chunking + error log,
SPCX queue exclusion + VRAM cleanup, ALREADY auto-summary, and Bank/BDC
Margin AI blocks. Uses temporary DB/cache/log paths only.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

os.environ.setdefault(
    "REFRESH_SEC_HISTORY_PATH",
    str(Path(tempfile.gettempdir()) / "stock_analysis_test_refresh_sec_history.jsonl"),
)

import src.app as app
import src.ingestor as ingestor
import src.product_summary as product_summary
from src import canonical, filing_text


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
                              side_effect=lambda *a, **k: (_ for _ in ()).throw(
                                  AssertionError("per-ticker market must not run"))), \
            mock.patch.object(app, "refresh_yahoo_portfolio_batch",
                              side_effect=lambda tickers, include_dividends=True:
                              calls.append(("yahoo_batch", tuple(tickers), include_dividends))
                              or {"rows": 1, "dividend_rows": 0, "errors": [],
                                  "per_ticker": {"ACME": {"rows": 1, "dividend_rows": 0}}}), \
            mock.patch.object(app, "stamp_portfolio_yahoo_refresh_timestamp",
                              return_value=True):
        result = app.refresh_all_tickers(
            ["ACME"], progress_callback=lambda *args: messages.append(args[-1]),
            process_ai=False,
        )
    assert calls == [("yahoo_batch", ("ACME",), True)]
    assert any("Stage 1/3" in str(m) and "Yahoo: refreshed" in str(m) for m in messages)
    assert any("Stage 2/3" in str(m) and "SEC: up-to-date (skipped)" in str(m) for m in messages)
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
                              side_effect=AssertionError("per-ticker market must not run")), \
            mock.patch.object(app, "refresh_yahoo_portfolio_batch",
                              side_effect=lambda tickers, include_dividends=True:
                              calls.append(("yahoo_batch", tuple(tickers), include_dividends))
                              or {"rows": 1, "errors": [], "per_ticker": {}}), \
            mock.patch.object(app, "stamp_portfolio_yahoo_refresh_timestamp",
                              return_value=True):
        app.refresh_all_tickers(
            ["ACME"], progress_callback=lambda *args: messages.append(args[-1]),
            process_ai=False,
        )
    assert calls == [("yahoo_batch", ("ACME",), True), ("sec", "ACME", True)]
    assert any("Stage 2/3" in str(m) and "SEC: updated" in str(m) for m in messages)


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

def test_canonical_bs_annual_10k_precedence_over_later_10q():
    company = canonical.Company(
        "GOOGLT", "USD", "US", 1.0, "asset_light", "12-31"
    )
    raw_facts = [
        canonical.RawFact(
            statement_type="BS", line_item="total_assets",
            period_end_date=date(2025, 12, 31), value=595_281_000_000.0,
            form_type="10-K", filing_id=10, accession_number="ACC-10K",
            filed_date=date(2026, 2, 5), fiscal_year=2025,
            fiscal_period="FY",
        ),
        canonical.RawFact(
            statement_type="BS", line_item="total_assets",
            period_end_date=date(2025, 12, 31), value=999_000_000.0,
            form_type="10-Q", filing_id=20, accession_number="ACC-10Q",
            filed_date=date(2026, 10, 29),
        ),
    ]
    result = canonical.canonicalize(company, raw_facts, fx_rates=())
    facts = [
        fact for fact in result.facts
        if fact.statement_type == "BS"
        and fact.line_item == "total_assets"
        and fact.period_end_date == date(2025, 12, 31)
    ]
    assert len(facts) == 1
    fact = facts[0]
    assert fact.filing_id == 10
    assert fact.value_usd == 595_281_000_000.0
    assert fact.filed_date == date(2026, 2, 5)


def test_upsert_canonical_blocks_10q_overwrite_of_annual_bs_and_repair(tmp_path):
    db_path = tmp_path / "bs_guard.db"
    ingestor.init_db(db_path)
    conn = ingestor.get_connection(db_path)
    try:
        conn.execute(
            "INSERT INTO companies(ticker,cik,company_name,security_type,reporting_currency)"
            " VALUES ('TST1','0000000001','Test Co','US','USD')"
        )
        conn.execute(
            "INSERT INTO sec_filings(ticker,accession_number,form_type,is_amendment,"
            "filed_date,period_end_date,source_url,parse_status)"
            " VALUES ('TST1','ACC-10K','10-K',0,'2026-02-05','2025-12-31',"
            " 'https://sec.test/10k','parsed')"
        )
        conn.execute(
            "INSERT INTO sec_filings(ticker,accession_number,form_type,is_amendment,"
            "filed_date,period_end_date,source_url,parse_status)"
            " VALUES ('TST1','ACC-10Q','10-Q',0,'2026-10-29','2026-09-30',"
            " 'https://sec.test/10q','parsed')"
        )
        conn.commit()
        annual_id = conn.execute(
            "SELECT filing_id FROM sec_filings WHERE accession_number='ACC-10K'"
        ).fetchone()[0]
        q_id = conn.execute(
            "SELECT filing_id FROM sec_filings WHERE accession_number='ACC-10Q'"
        ).fetchone()[0]

        def _canon_row(filing_id, value, filed_date):
            row = {column: None for column in ingestor.CANONICAL_COLUMNS}
            row.update({
                "ticker": "TST1", "filing_id": filing_id,
                "statement_type": "BS", "line_item": "total_assets",
                "period_type": "I", "period_end_date": "2025-12-31",
                "duration_days": None, "fiscal_year": 2025,
                "fiscal_period": "FY", "unit_basis": "currency_amount",
                "raw_value_local": value, "value_local": value,
                "de_cumulation": "NONE", "fx_to_usd": 1.0, "value_usd": value,
                "reporting_currency": "USD", "source_taxonomy": "us-gaap",
                "source_tag": "Assets", "quality_flag": "OK",
                "quality_flags": "[]", "accounting_standard": "US_GAAP",
                "filed_date": filed_date,
            })
            return row

        ingestor._upsert_canonical(
            conn, _canon_row(annual_id, 1000.0, "2026-02-05")
        )
        ingestor._upsert_canonical(
            conn, _canon_row(q_id, 999.0, "2026-10-29")
        )
        conn.commit()
        kept = conn.execute(
            "SELECT filing_id, value_usd, filed_date FROM canonical_financials"
            " WHERE ticker='TST1' AND statement_type='BS'"
            " AND line_item='total_assets' AND period_end_date='2025-12-31'"
        ).fetchone()
        assert kept is not None
        assert kept["filing_id"] == annual_id
        assert abs(float(kept["value_usd"]) - 1000.0) < 1e-9
        assert kept["filed_date"] == "2026-02-05"

        # Repair pass restores quarterly-attributed annual BS provenance.
        conn.execute(
            "UPDATE canonical_financials SET filing_id=?, filed_date=?"
            " WHERE ticker='TST1' AND statement_type='BS'",
            (q_id, "2026-10-29"),
        )
        conn.commit()
        repair = ingestor.recanonicalize_annual_balance_sheet_provenance(conn=conn)
        assert repair["ok"] and repair["repaired_rows"] == 1
        fixed = conn.execute(
            "SELECT filing_id, value_usd, filed_date FROM canonical_financials"
            " WHERE ticker='TST1' AND statement_type='BS'"
        ).fetchone()
        assert fixed["filing_id"] == annual_id
        assert abs(float(fixed["value_usd"]) - 1000.0) < 1e-9
    finally:
        conn.close()


def test_googl_annual_bs_restored_and_quarterly_has_no_fy_snapshots():
    db_path = Path(app.__file__).resolve().parents[1] / "data" / "stock_analysis.db"
    if not db_path.exists():
        return
    import pytest
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        rows_2025 = conn.execute(
            "SELECT f.form_type FROM canonical_financials c"
            " JOIN sec_filings f ON f.filing_id=c.filing_id"
            " WHERE upper(c.ticker)='GOOGL' AND c.statement_type='BS'"
            " AND c.period_end_date='2025-12-31'"
        ).fetchall()
        assert len(rows_2025) == 25
        assert all(r["form_type"] == "10-K" for r in rows_2025)
        eq_2024 = conn.execute(
            "SELECT c.value_local, f.form_type FROM canonical_financials c"
            " JOIN sec_filings f ON f.filing_id=c.filing_id"
            " WHERE upper(c.ticker)='GOOGL' AND c.statement_type='BS'"
            " AND c.line_item='total_equity' AND c.period_end_date='2024-12-31'"
        ).fetchone()
        assert eq_2024 is not None
        assert eq_2024["form_type"] == "10-K"
        assert abs(float(eq_2024["value_local"]) - 325_084_000_000.0) < 1e-3
    finally:
        conn.close()
    annual_bs = app.load_statement("GOOGL", "BS", "annual", years=10)
    assert "2025-12-31 (10-K)" in annual_bs["table"].columns
    assert annual_bs["table"].loc["Stockholders' Equity", "2024-12-31 (10-K)"] == "325,084.00"
    quarterly_bs = app.load_statement("GOOGL", "BS", "quarterly", quarters=12)
    assert not any(
        str(col).startswith(("2024-12-31", "2025-12-31"))
        for col in quarterly_bs["table"].columns
    )


def test_option_a_section1_controls_only_and_dimension_cards_once():
    product_names = [f"Product {idx}" for idx in range(1, 11)]
    segment_names = ["Segment A", "Segment B"]
    record = {
        "ticker": "OPTST", "accession_number": "ACC-OPT",
        "form_type": "10-K", "filing_date": "2026-02-01", "model": "local",
        "categories": {
            "PRODUCT_SERVICE": product_names,
            "SEGMENT": segment_names,
        },
        "summaries": {
            "PRODUCT_SERVICE": {
                name: [f"{name} bullet"] for name in product_names
            },
            "SEGMENT": {
                name: [f"{name} bullet"] for name in segment_names
            },
        },
    }
    meta = {"accession_number": "ACC-OPT", "form_type": "10-K",
            "filed_date": "2026-02-01"}

    def _call_section1():
        md, caps, btns = [], [], []
        cols_calls, container_calls, expander_calls = [], [], []
        with mock.patch.object(app, "load_latest_annual_filing_metadata",
                               return_value=meta), \
                mock.patch.object(product_summary, "load_cached_summary",
                                  return_value=record), \
                mock.patch.object(app.st, "markdown",
                                  side_effect=lambda v, *a, **k: md.append(str(v))), \
                mock.patch.object(app.st, "caption",
                                  side_effect=lambda v, *a, **k: caps.append(str(v))), \
                mock.patch.object(app.st, "button",
                                  side_effect=lambda label, **k:
                                  btns.append(str(label)) or False), \
                mock.patch.object(app.st, "columns",
                                  side_effect=lambda spec, *a, **k:
                                  cols_calls.append(spec) or [_Ctx() for _ in range(4)]), \
                mock.patch.object(app.st, "container",
                                  side_effect=lambda *a, **k:
                                  container_calls.append(k) or _Ctx()), \
                mock.patch.object(app.st, "expander",
                                  side_effect=lambda *a, **k:
                                  expander_calls.append((a, k)) or _Ctx()):
            app.render_product_descriptions("OPTST", show_cards=False)
        return md, caps, btns, cols_calls, container_calls, expander_calls

    md, caps, btns, cols_calls, container_calls, expander_calls = _call_section1()
    joined = " ".join(md)
    assert app.PRODUCT_DESCRIPTION_HEADING in joined
    assert "สรุป/อัปเดตคำอธิบาย (Local AI)" in btns
    assert any("อ้างอิงจาก 10-K / 20-F" in c for c in caps)
    assert "**Product 1**" not in joined and "**Segment A**" not in joined
    assert cols_calls == [] and container_calls == [] and expander_calls == []

    for dimension, heading, expected, forbidden in (
        ("PRODUCT_SERVICE", app.PRODUCT_SERVICE_DESCRIPTION_HEADING,
         product_names, segment_names),
        ("SEGMENT", app.SEGMENT_DESCRIPTION_HEADING,
         segment_names, product_names),
    ):
        md, cols_calls, container_calls, expander_calls = [], [], [], []
        with mock.patch.object(app, "load_product_description_record",
                               return_value=record), \
                mock.patch.object(app, "get_active_description_categories",
                                  return_value={dimension: expected}), \
                mock.patch.object(app.st, "markdown",
                                  side_effect=lambda v, *a, **k: md.append(str(v))), \
                mock.patch.object(app.st, "caption"), \
                mock.patch.object(app.st, "columns",
                                  side_effect=lambda spec, *a, **k:
                                  cols_calls.append(spec) or [_Ctx() for _ in range(4)]), \
                mock.patch.object(app.st, "container",
                                  side_effect=lambda *a, **k:
                                  container_calls.append(k) or _Ctx()), \
                mock.patch.object(app.st, "expander",
                                  side_effect=lambda *a, **k:
                                  expander_calls.append((a, k)) or _Ctx()):
            app.render_dimension_description_block("OPTST", dimension, heading)
        joined = " ".join(md)
        assert heading in joined
        assert all(f"**{name}**" in joined for name in expected)
        assert all(f"**{name}**" not in joined for name in forbidden)
        assert all(spec == 4 for spec in cols_calls)
        assert all(call.get("border") is True for call in container_calls)
        if len(expected) > 8:
            remaining = len(expected) - 8
            assert expander_calls == [
                ((f"ดูหมวดเพิ่มเติม (อีก {remaining} หมวด)",), {"expanded": False})
            ]
        else:
            assert expander_calls == []

    # Unknown dimension groups still render in Section 1 controls-only mode.
    extra_record = {
        "categories": {"OTHER": ["Extra Group"]},
        "summaries": {"OTHER": {"Extra Group": ["extra bullet"]}},
    }
    md = []
    with mock.patch.object(app, "load_latest_annual_filing_metadata",
                           return_value=meta), \
            mock.patch.object(product_summary, "load_cached_summary",
                              return_value=extra_record), \
            mock.patch.object(app.st, "markdown",
                              side_effect=lambda v, *a, **k: md.append(str(v))), \
            mock.patch.object(app.st, "caption"), \
            mock.patch.object(app.st, "button", return_value=False), \
            mock.patch.object(app.st, "columns",
                              side_effect=lambda spec, *a, **k: [_Ctx() for _ in range(4)]), \
            mock.patch.object(app.st, "container", side_effect=lambda *a, **k: _Ctx()):
        app.render_product_descriptions("OPTST", show_cards=False)
    assert "**Extra Group**" in " ".join(md)


def test_bank_margin_description_placement_directly_below_section1():
    calls = []
    with mock.patch.object(app, "load_financial_income_breakdown",
                           return_value={}), \
            mock.patch.object(app, "is_bdc_company", return_value=False), \
            mock.patch.object(app, "_bank_currency", return_value="USD"), \
            mock.patch.object(app, "render_bank_income_mix",
                              side_effect=lambda *a, **k: calls.append("income_mix")), \
            mock.patch.object(app, "render_bank_income_trend",
                              side_effect=lambda *a, **k: calls.append("income_trend")), \
            mock.patch.object(app, "render_bank_spread",
                              side_effect=lambda *a, **k: calls.append("spread")), \
            mock.patch.object(app, "render_geographical_revenue",
                              side_effect=lambda *a, **k: calls.append("geography")), \
            mock.patch.object(app, "render_bank_income_table",
                              side_effect=lambda *a, **k: calls.append("income_table")), \
            mock.patch.object(app, "render_product_descriptions",
                              side_effect=lambda ticker: calls.append("desc")), \
            mock.patch.object(app.st, "subheader"), \
            mock.patch.object(app.st, "caption"):
        app.render_bank_revenue_margin("JPM")
    assert calls.index("desc") == calls.index("income_mix") + 1
    assert calls == ["income_mix", "desc", "income_trend", "spread",
                     "geography", "income_table"]


def test_payout_missing_dividends_and_chart_clean_segments():
    annual_series = {
        "currency": "USD",
        "capital_model": "asset_light",
        "payout": pd.DataFrame(
            [
                {"Period": "2020-12-31", "Dividends Paid": None,
                 "Buybacks": 31149.0, "Net Income": 40269.0,
                 "Free Cash Flow (FCF)": 42843.0},
                {"Period": "2024-12-31", "Dividends Paid": 7363.0,
                 "Buybacks": 62222.0, "Net Income": 100118.0,
                 "Free Cash Flow (FCF)": 72764.0},
            ]
        ).set_index("Period"),
        "shareholder": pd.DataFrame(
            {"Dividends Paid": [None, 7363.0], "Buybacks": [31149.0, 62222.0],
             "Free Cash Flow (FCF)": [42843.0, 72764.0]},
            index=["2020-12-31", "2024-12-31"],
        ),
    }
    frames = []
    with mock.patch.object(app, "load_dual_series", return_value=annual_series), \
            mock.patch.object(app, "load_dividend_history", return_value=[]), \
            mock.patch.object(app, "_draw_chart"), \
            mock.patch.object(app.st, "markdown"), \
            mock.patch.object(app.st, "caption"), \
            mock.patch.object(app.st, "info"), \
            mock.patch.object(app.st, "dataframe",
                              side_effect=lambda frame, **k: frames.append(frame)):
        app.render_payout_section("GOOGL", 10, "กราฟแท่ง")
    payout_frame = frames[0]
    missing_row = payout_frame[payout_frame["Period"] == "2020-12-31"].iloc[0]
    assert missing_row["Net Income Payout (%)"] == "-"
    assert missing_row["FCF Payout (%)"] == "-"
    assert missing_row["Total Shareholder Payout / FCF (%)"] == "-"
    valid_row = payout_frame[payout_frame["Period"] == "2024-12-31"].iloc[0]
    assert valid_row["Net Income Payout (%)"] == "7.35%"
    assert valid_row["FCF Payout (%)"] == "10.12%"

    chart = app.build_statement_chart_figure(
        annual_series["shareholder"], "กราฟแท่ง"
    )
    dividends_trace = next(t for t in chart.data if t.name == "Dividends Paid")
    assert list(dividends_trace.x) == ["2024-12-31"]
    assert list(dividends_trace.y) == [7363.0]
    fcf_trace = next(t for t in chart.data if t.name == "Free Cash Flow (FCF)")
    assert list(fcf_trace.x) == ["2020-12-31", "2024-12-31"]
    assert list(fcf_trace.y) == [42843.0, 72764.0]

