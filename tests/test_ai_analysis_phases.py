"""Pytest coverage for 4-phase AI Analysis, context labels, and share fixes."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest import mock

import pytest

import src.ai_engine as ai_engine
import src.calc_engine as calc_engine
from src import sec_text

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "stock_analysis.db"


class _SSEResponse:
    def __init__(self, content: str):
        self.content = content
        self.encoding = "ISO-8859-1"

    def raise_for_status(self):
        return None

    def iter_lines(self, decode_unicode=True):
        payload = {"choices": [{"delta": {"content": self.content},
                                 "finish_reason": "stop"}]}
        yield "data: " + json.dumps(payload, ensure_ascii=False)
        yield "data: [DONE]"


class _ModelsResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"data": [{"id": "qwen/qwen4-35b-a3b"},
                         {"id": "google/gemma-4-26b-a4b-qat"}]}


PHASE_TEXTS = {
    1: "1) Overview\n- overview fact\n2) Business & Segment Mix\n- mix fact\n"
       "3) Operational Deep Dive\n- operations fact",
    2: "4) Multi-year Financial Performance\n"
       "| Fiscal Year (FY) | Revenue |\n|---|---|\n| FY2025 | 402.84B |\n"
       "- analysis of FY2025",
    3: "5) 10-Year Dividend History\n- dividend fact\n6) Technical Analysis\n"
       "- technical fact\n7) Latest News & Form 8-K Sentiment\n- news fact",
    4: "8) Key Risks & Red Flags\n- risk fact\n9) Portfolio Fit & Entry Strategy\n"
       "- portfolio fact\n10) Executive Bullet Points\n- executive fact",
}


def _fake_phase_stream(calls, overrides=None):
    overrides = overrides or {}

    def _stream(prompt, meta):
        calls.append({
            "phase": meta["phase"],
            "is_retry": bool(meta.get("is_retry")),
            "sections": tuple(meta.get("sections") or ()),
            "prompt": prompt,
        })
        key = (meta["phase"], bool(meta.get("is_retry")))
        if key in overrides:
            return overrides[key](prompt, meta)
        return PHASE_TEXTS[meta["phase"]]

    return _stream


def test_models_unchanged_and_four_phase_sequential_generation():
    assert ai_engine.LOCAL_MODEL_OPTIONS == (
        "qwen/qwen4-35b-a3b", "google/gemma-4-26b-a4b-qat")
    assert ai_engine.LOCAL_DEFAULT_MODEL == "qwen/qwen4-35b-a3b"
    assert [(p["phase"], p["sections"]) for p in ai_engine.AI_ANALYSIS_PHASE_SPECS] == [
        (1, (1, 2, 3)), (2, (4,)), (3, (5, 6, 7)), (4, (8, 9, 10)),
    ]

    calls = []
    result = ai_engine.generate_ai_analysis_phases(
        "GOOGL context", _fake_phase_stream(calls),
        base_prompt=ai_engine.STOCK_MASTER_AI_PROMPT,
    )
    assert [call["phase"] for call in calls] == [1, 2, 3, 4]
    assert all(call["is_retry"] is False for call in calls)
    assert all(call["sections"] == spec["sections"]
               for call, spec in zip(calls, ai_engine.AI_ANALYSIS_PHASE_SPECS))
    assert "PHASE 1/4" in calls[0]["prompt"]
    assert "PHASE 2/4" in calls[1]["prompt"]
    assert "Section 4" in calls[1]["prompt"]
    assert "ห้ามเขียนข้อ 5)" in calls[1]["prompt"]
    assert "PHASE 3/4" in calls[2]["prompt"]
    assert "PHASE 4/4" in calls[3]["prompt"]
    assert result["is_complete"] is True
    assert result["warnings"] == []
    assert ai_engine._has_all_ten_sections(result["markdown"])
    assert result["phase_count"] == 4


def test_local_multiphase_uses_qwen4_default_and_max_tokens():
    posts = []

    def fake_post(url, **kwargs):
        posts.append(kwargs)
        index = len(posts)
        return _SSEResponse(PHASE_TEXTS[index])

    with mock.patch.object(ai_engine.requests, "get",
                           return_value=_ModelsResponse()), \
         mock.patch.object(ai_engine.requests, "post", side_effect=fake_post):
        result = ai_engine.generate_local_ai_analysis_phases("GOOGL context")

    assert len(posts) == 4
    for post in posts:
        payload = post.get("json", {})
        assert payload.get("model") == "qwen/qwen4-35b-a3b"
        assert payload.get("max_tokens") == ai_engine.LOCAL_MAX_TOKENS == 24576
        assert payload.get("stream") is True
    assert result["is_complete"] is True
    assert all(meta["phase"] == idx + 1
               for idx, meta in enumerate(result["phases"]))
    assert ai_engine._has_all_ten_sections(result["markdown"])


def test_targeted_retry_for_incomplete_table_phase_only():
    calls = []
    override = {
        (2, False): lambda prompt, meta: (
            "4) Multi-year Financial Performance\n"
            "| Fiscal Year (FY) | Revenue |\n|---|---|\n| FY2019 | 161"
        ),
        (2, True): lambda prompt, meta: PHASE_TEXTS[2],
    }
    result = ai_engine.generate_ai_analysis_phases(
        "context", _fake_phase_stream(calls, overrides=override),
        base_prompt=ai_engine.STOCK_MASTER_AI_PROMPT,
    )
    assert [call["phase"] for call in calls] == [1, 2, 3, 4, 2]
    assert calls[-1]["is_retry"] is True
    assert "RETRY (Phase 2/4)" in calls[-1]["prompt"]
    assert "ตาราง Markdown" in calls[-1]["prompt"]
    assert result["retries"] and result["retries"][0]["phase"] == 2
    assert result["is_complete"] is True
    assert result["warnings"] == []
    assert ai_engine.validate_markdown_tables(result["markdown"]) == []


def test_missing_section_triggers_targeted_retry_and_warning_if_still_missing():
    calls = []
    override = {
        (4, False): lambda prompt, meta: (
            "8) Key Risks & Red Flags\n- risk\n9) Portfolio Fit & Entry Strategy\n- fit"
        ),
        (4, True): lambda prompt, meta: (
            "8) Key Risks & Red Flags\n- risk\n9) Portfolio Fit & Entry Strategy\n- fit"
        ),
    }
    result = ai_engine.generate_ai_analysis_phases(
        "context", _fake_phase_stream(calls, overrides=override),
        base_prompt=ai_engine.STOCK_MASTER_AI_PROMPT,
    )
    assert [call["phase"] for call in calls] == [1, 2, 3, 4, 4]
    assert "ขาดหัวข้อ 10)" in calls[-1]["prompt"]
    assert result["is_complete"] is False
    assert result["validation"]["missing_sections"] == [10]
    assert result["warnings"]
    assert ai_engine.AI_ANALYSIS_INCOMPLETE_PREFIX in result["markdown"]
    assert "ขาดหัวข้อ 10)" in result["markdown"]

    # A targeted retry that returns only the missing section is merged in.
    calls2 = []
    retry_override = {
        (4, False): lambda prompt, meta: (
            "8) Risks\n- a\n9) Portfolio\n- b"
        ),
        (4, True): lambda prompt, meta: (
            "10) Executive Bullet Points\n- recovered executive summary"
        ),
    }
    result2 = ai_engine.generate_ai_analysis_phases(
        "context", _fake_phase_stream(calls2, overrides=retry_override),
    )
    assert result2["is_complete"] is True
    assert "8) Risks" in result2["markdown"]
    assert "9) Portfolio" in result2["markdown"]
    assert "10) Executive Bullet Points" in result2["markdown"]


def _read_only_conn():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def test_googl_multiclass_share_fix_keeps_adr_and_bank_intact():
    conn = _read_only_conn()
    try:
        cases = {
            "GOOGL": 12_230_000_000.0,
            "TSM": 5_186_472_994.0,
            "ASML": 385_417_742.0,
            "NOK": 5_658_935_619.0,
            "JPM": 2_655_609_509.0,
            "ARCC": 722_194_973.0,
            "AVGO": 4_783_976_303.0,
        }
        market_shares = {}
        for ticker, expected_shares in cases.items():
            company = conn.execute(
                "SELECT * FROM companies WHERE upper(ticker)=?", (ticker,)
            ).fetchone()
            market = conn.execute(
                "SELECT * FROM market_daily WHERE upper(ticker)=?"
                " ORDER BY price_date DESC LIMIT 1", (ticker,)
            ).fetchone()
            shares = calc_engine._shares_for_valuation(conn, ticker, company, market)
            market_shares[ticker] = float(market["shares_outstanding"])
            assert shares == pytest.approx(expected_shares), ticker
        # ADR and Bank/BDC denominators stay the untouched yfinance value.
        for ticker in ("TSM", "ASML", "NOK", "JPM", "ARCC", "AVGO"):
            company = conn.execute(
                "SELECT * FROM companies WHERE upper(ticker)=?", (ticker,)
            ).fetchone()
            market = conn.execute(
                "SELECT * FROM market_daily WHERE upper(ticker)=?"
                " ORDER BY price_date DESC LIMIT 1", (ticker,)
            ).fetchone()
            assert calc_engine._shares_for_valuation(
                conn, ticker, company, market
            ) == pytest.approx(market_shares[ticker]), ticker

        valuation = calc_engine._value_stock(
            conn, "GOOGL", calc_engine.ValuationParams()
        )
        assert valuation.shares == pytest.approx(12_230_000_000.0)
        assert valuation.shares != pytest.approx(
            float(conn.execute(
                "SELECT shares_outstanding FROM market_daily"
                " WHERE upper(ticker)='GOOGL' ORDER BY price_date DESC LIMIT 1"
            ).fetchone()[0])
        )
        with mock.patch.object(
            calc_engine, "historical_median_multiples",
            return_value={"pe_median": 18.0, "ev_ebitda_median": 12.0,
                          "pe_count": 5, "ev_ebitda_count": 5},
        ):
            sector = calc_engine.calculate_sector_fair_value(
                "GOOGL", conn=conn, allow_network=False
            )
        ev_method = next(
            method for method in sector["methods"]
            if method["method"] == "EV/EBITDA"
        )
        expected_ev = calc_engine.ev_ebitda_equity_value(
            valuation.ebitda, ev_method["multiple"],
            valuation.net_debt, valuation.shares,
        )
        assert ev_method["fair_value"] == pytest.approx(expected_ev)
        # With corrected total shares the fair value is near current price,
        # not the ~$547 double-count from the 5.888B class-only denominator.
        assert ev_method["fair_value"] < 350.0

        # Bank/BDC use their existing share basis and justified P/B + DDM.
        jpm_sector = calc_engine.calculate_sector_fair_value(
            "JPM", conn=conn, allow_network=False
        )
        assert jpm_sector["primary_method"] in {"Justified P/B", "Gordon DDM"}
        arcc_sector = calc_engine.calculate_sector_fair_value(
            "ARCC", conn=conn, allow_network=False
        )
        assert arcc_sector["primary_method"] in {"Justified P/B", "Gordon DDM"}
        # ADR sector fair values continue to work (no exception/regression).
        for ticker in ("TSM", "ASML", "NOK"):
            adr_sector = calc_engine.calculate_sector_fair_value(
                ticker, conn=conn, allow_network=False
            )
            assert adr_sector.get("methods")
    finally:
        conn.close()


def test_fcf_vs_real_fcf_and_ttm_fy_labels_in_googl_context():
    conn = _read_only_conn()
    try:
        context = calc_engine.build_ai_analysis_context(
            conn, "GOOGL", include_narrative=False
        )
    finally:
        conn.close()
    assert "- TTM period end (latest 4 quarters): 2026-09-30" in context
    assert "- FCF TTM (2026-09-30): 19.75B" in context
    assert "- Real FCF (FCF - SBC) TTM (2026-09-30): -10.78B" in context
    assert "- SBC TTM (2026-09-30): 30.52B" in context
    assert "Real FCF (FCF - SBC)" in context
    assert "Period labels: annual rows are FY (Period End); TTM metrics" in context
    assert "TTM metrics in Section 2 are as of 2026-09-30" in context
    assert "| FY2025 | 2025-12-31 | 402.84B |" in context
    assert "| 73.27B | 48.31B |" in context


def test_sentence_aware_truncation_and_balanced_narrative_budgets():
    sentence_text = "Revenue growth remained strong in the quarter. " * 500
    truncated = sec_text.truncate_narrative_text(sentence_text, 220)
    assert len(truncated) <= 220
    assert truncated.endswith("...")
    assert truncated.removesuffix("...").rstrip().endswith("quarter.")

    word_text = "alpha beta gamma delta epsilon zeta eta theta " * 80
    word_cut = sec_text.truncate_narrative_text(word_text, 100)
    assert len(word_cut) <= 100
    assert word_cut.endswith("...")
    last_word = word_cut.removesuffix("...").rstrip().split()[-1]
    assert last_word in set(word_text.split())

    mda = "MD&A sentence about revenue and margins. " * 2000
    risk = "Risk factor sentence about competition and regulation. " * 2000
    block = calc_engine._balanced_sec_narrative_block(mda, risk)
    assert len(block) <= calc_engine.SEC_NARRATIVE_MAX_CHARS == 12000
    assert "ตัดข้อความ SEC" in block
    mda_content = block.split("### MD&A\n", 1)[1].split("\n### Risk Factors\n", 1)[0]
    risk_tail = block.split("\n### Risk Factors\n", 1)[1]
    risk_content = risk_tail.split("\n...", 1)[0]
    assert mda_content.endswith("...")
    assert risk_content.endswith("...")
    # Both sections get balanced budgets (~half of available space).
    assert abs(len(mda_content) - len(risk_content)) <= 150
    # No mid-word cut: last visible word exists in the source sentence.
    assert mda_content.removesuffix("...").rstrip().split()[-1] in mda.split()
    assert risk_content.removesuffix("...").rstrip().split()[-1] in risk.split()
