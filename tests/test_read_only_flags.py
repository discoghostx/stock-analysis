"""Unit tests for src.env_flags — unified STOCK_APP_READ_ONLY=1 switch."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env_flags import is_read_only, skip_enabled  # noqa: E402

SKIP_VARS = (
    "STOCK_APP_SKIP_MACRO_REFRESH",
    "STOCK_APP_SKIP_YAHOO_PORTFOLIO_REFRESH",
    "STOCK_APP_SKIP_YAHOO_SNAPSHOT",
    "STOCK_APP_SKIP_ADR_SYNC",
    "STOCK_APP_SKIP_MARKET_TICKER_STRIP",
    "STOCK_APP_SKIP_MARKET_HEATMAP",
    "STOCK_APP_SKIP_NEWS",
    "STOCK_APP_SKIP_PRICE_HISTORY",
)


def test_read_only_enables_all_skip_flags_without_mutating_env(monkeypatch):
    for key in SKIP_VARS + ("STOCK_APP_READ_ONLY",):
        monkeypatch.delenv(key, raising=False)
    assert is_read_only() is False
    assert all(skip_enabled(k) is False for k in SKIP_VARS)

    monkeypatch.setenv("STOCK_APP_READ_ONLY", "1")
    assert is_read_only() is True
    assert all(skip_enabled(k) is True for k in SKIP_VARS)
    # the helper must not mutate os.environ as a side effect
    assert all(os.environ.get(k) is None for k in SKIP_VARS)

    monkeypatch.setenv("STOCK_APP_READ_ONLY", " 1 ")
    assert is_read_only() is True
    monkeypatch.setenv("STOCK_APP_READ_ONLY", "0")
    assert is_read_only() is False


def test_individual_skip_flags_still_work_without_read_only(monkeypatch):
    for key in SKIP_VARS + ("STOCK_APP_READ_ONLY",):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("STOCK_APP_SKIP_NEWS", "1")
    assert skip_enabled("STOCK_APP_SKIP_NEWS") is True
    assert skip_enabled("STOCK_APP_SKIP_MACRO_REFRESH") is False
    assert is_read_only() is False
