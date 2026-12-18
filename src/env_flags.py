"""Runtime switches: unified read-only mode + per-feature skip flags.

Values are read dynamically from ``os.environ`` at call time (never mutated at
import time) so tests that toggle env vars stay isolated.

``STOCK_APP_READ_ONLY=1`` makes every ``skip_enabled(<flag>)`` check return
True, which disables the eight STOCK_APP_SKIP_* network/write paths without
setting each variable individually.
"""
from __future__ import annotations

import os

READ_ONLY_ENV = "STOCK_APP_READ_ONLY"


def is_read_only() -> bool:
    """True when the unified read-only switch is enabled (STOCK_APP_READ_ONLY=1)."""
    return os.environ.get(READ_ONLY_ENV, "").strip() == "1"


def skip_enabled(var_name: str) -> bool:
    """True when read-only mode is on OR the given skip variable == "1"."""
    if is_read_only():
        return True
    return os.environ.get(var_name, "").strip() == "1"
