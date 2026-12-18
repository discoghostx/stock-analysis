"""Market-data quality helpers for ``market_daily.quality_notes`` (Tier 1).

Pure helpers with zero heavy imports — shared by ``src/ingestor.py`` writers
(``refresh_yahoo_portfolio_batch``, ``pipeline_market_daily``) and
``src/app.py`` (``_persist_yahoo_snapshot_to_market_daily`` /
``_parse_yahoo_snapshot_note``) so the same ``quality_notes`` TEXT column can
hold:

* the Yahoo snapshot payload ``__YAHOO_SNAPSHOT_JSON__:{...}`` (kept first),
* plain legacy notes such as ``info empty``,
* the ``MC_SHARES_INCONSISTENT: ...`` flag raised when Yahoo's
  ``market_cap / price`` disagrees with ``shares_outstanding`` by more than 3%
  and the ticker has no multi-class evidence in the financial statements.

Segments are joined by ``" | "``; the module is stdlib-only (json, sqlite3).
"""
from __future__ import annotations

import json
import sqlite3

MC_SHARES_INCONSISTENT_PREFIX = "MC_SHARES_INCONSISTENT"
MC_SHARES_TOLERANCE = 0.03
SNAPSHOT_NOTE_PREFIX = "__YAHOO_SNAPSHOT_JSON__:"

_NOTE_SEP = " | "


def _pos_float(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if v != v or v <= 0.0:  # NaN or non-positive
        return None
    return v


def mc_share_divergence(price, market_cap, shares) -> float | None:
    """Return ``|market_cap / price / shares - 1|`` or None if inputs are bad."""
    p = _pos_float(price)
    mc = _pos_float(market_cap)
    sh = _pos_float(shares)
    if p is None or mc is None or sh is None:
        return None
    return abs((mc / p) / sh - 1.0)


def build_mc_share_flag(
    price,
    market_cap,
    shares,
    *,
    multiclass_evidence: bool | None = None,
) -> str | None:
    """Build the ``MC_SHARES_INCONSISTENT`` note when the Yahoo pair disagrees.

    Fires when ``mc/price`` differs from ``shares_outstanding`` by more than 3%
    and ``multiclass_evidence is not True`` (``None`` = no financial evidence
    available, e.g. a brand-new ticker — still flagged). Missing/invalid inputs
    return None (caller decides whether to keep any existing flag).
    """
    divergence = mc_share_divergence(price, market_cap, shares)
    if divergence is None or divergence <= MC_SHARES_TOLERANCE:
        return None
    if multiclass_evidence is True:
        return None
    p = _pos_float(price)
    mc = _pos_float(market_cap)
    sh = _pos_float(shares)
    if p is None or mc is None or sh is None:
        return None
    implied = mc / p
    pct = (implied / sh - 1.0) * 100.0
    return (
        f"{MC_SHARES_INCONSISTENT_PREFIX}: mc/px={implied / 1e6:,.2f}M vs "
        f"shares={sh / 1e6:,.2f}M ({pct:+.1f}%)"
    )


def multiclass_evidence(conn, ticker: str) -> bool | None:
    """True when latest basic_wa > latest BS shares × 1.03 (multi-class filer).

    Mirrors the evidence gate in ``calc_engine._non_adr_share_denominator_override``.
    Returns None when the table/rows are missing or unreadable (never raises),
    which is expected for new tickers and minimal test databases.
    """
    tk = str(ticker or "").strip().upper()
    if not tk:
        return None
    try:
        row = conn.execute(
            "SELECT value_usd FROM canonical_financials"
            " WHERE ticker=? AND statement_type='IS' AND line_item='shares_basic_wa'"
            " AND period_type IN ('Y','Q') AND value_usd IS NOT NULL"
            " ORDER BY period_end_date DESC, value_usd DESC LIMIT 1",
            (tk,),
        ).fetchone()
        basic = _pos_float(row[0]) if row is not None else None
        row2 = conn.execute(
            "SELECT value_usd FROM canonical_financials"
            " WHERE ticker=? AND statement_type='BS' AND line_item='shares_outstanding'"
            " AND period_type='I' AND value_usd IS NOT NULL"
            " ORDER BY period_end_date DESC LIMIT 1",
            (tk,),
        ).fetchone()
        bs = _pos_float(row2[0]) if row2 is not None else None
    except (sqlite3.Error, TypeError, ValueError, IndexError, AttributeError):
        return None
    if basic is None or bs is None:
        return None
    return bool(basic > bs * 1.03)


def _split_notes(existing) -> tuple[str | None, list[str], list[str]]:
    """Split quality_notes into (snapshot_segment, plain_segments, flag_segments)."""
    text = str(existing or "").strip()
    if not text:
        return None, [], []
    snap = None
    before = ""
    idx = text.find(SNAPSHOT_NOTE_PREFIX)
    if idx >= 0:
        before = text[:idx].strip().strip("|").strip()
        raw = text[idx + len(SNAPSHOT_NOTE_PREFIX):]
        try:
            _obj, end = json.JSONDecoder().raw_decode(raw.lstrip())
            lead = raw[: len(raw) - len(raw.lstrip())]
            payload = raw[len(lead):len(lead) + end].strip()
            snap = SNAPSHOT_NOTE_PREFIX + payload
            rest_after = raw[len(lead) + end:]
            rest = (before + _NOTE_SEP + rest_after.strip()) if before else rest_after
        except (ValueError, TypeError):
            rest = text
    else:
        rest = text
    plain: list[str] = []
    flags: list[str] = []
    for seg in (s.strip() for s in rest.split(" | ")):
        if not seg:
            continue
        if seg.startswith(MC_SHARES_INCONSISTENT_PREFIX):
            flags.append(seg)
        else:
            plain.append(seg)
    return snap, plain, flags


def parse_snapshot_note(note) -> dict:
    """Extract the leading Yahoo snapshot JSON from ``quality_notes``.

    Tolerant to trailing segments (`` | MC_SHARES_INCONSISTENT...``).
    """
    if not note:
        return {}
    text = str(note)
    idx = text.find(SNAPSHOT_NOTE_PREFIX)
    raw = text[idx + len(SNAPSHOT_NOTE_PREFIX):].lstrip() if idx >= 0 else text.lstrip()
    try:
        parsed, _end = json.JSONDecoder().raw_decode(raw)
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def merge_quality_notes(
    existing,
    *,
    snapshot_note: str | None = None,
    flag: str | None = None,
    clear_flag: bool = False,
) -> str | None:
    """Merge snapshot payload / plain legacy notes / MC flag into one string.

    * The ``__YAHOO_SNAPSHOT_JSON__:{...}`` segment always stays first.
    * Plain text (e.g. ``info empty``) is preserved.
    * A new ``flag`` replaces any old MC flag (idempotent — never duplicated).
    * ``clear_flag=True`` removes the old flag (data present and verified OK).
    * With ``flag is None`` and ``clear_flag=False`` (missing/incomplete data)
      any existing flag is kept untouched.
    * ``snapshot_note`` replaces the stored snapshot segment when provided.
    """
    snap, plain, flags = _split_notes(existing)

    if snapshot_note is not None:
        snap_text = str(snapshot_note).strip()
        if snap_text:
            raw = snap_text
            if raw.startswith(SNAPSHOT_NOTE_PREFIX):
                raw = raw[len(SNAPSHOT_NOTE_PREFIX):]
            raw = raw.lstrip()
            try:
                _obj, end = json.JSONDecoder().raw_decode(raw)
                snap = SNAPSHOT_NOTE_PREFIX + raw[:end].strip()
            except (ValueError, TypeError):
                snap = snap_text

    if flag is not None:
        flag_text = str(flag).strip()
        flags = [flag_text] if flag_text else []
    elif clear_flag:
        flags = []

    parts: list[str] = []
    if snap:
        parts.append(snap)
    parts.extend(plain)
    parts.extend(dict.fromkeys(flags))
    out = _NOTE_SEP.join(p for p in parts if p).strip()
    return out or None
