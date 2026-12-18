"""SEC filing narrative extraction for AI context (MD&A / Risk Factors)."""

from __future__ import annotations

import os
import re

from bs4 import BeautifulSoup
from edgar import Company, configure_http, set_identity

DEFAULT_SEC_IDENTITY = "StockAnalysisPlatform research@stockanalysis.local"
MAX_NARRATIVE_CHARS = 10_000
_SENTENCE_BOUNDARY_RE = re.compile(r"(?:[.!?]+[\"')\]]?|\n)\s+")
_IDENTITY_SET = False


def _ensure_identity() -> None:
    global _IDENTITY_SET
    if _IDENTITY_SET:
        return
    identity = os.environ.get("SEC_USER_AGENT", DEFAULT_SEC_IDENTITY).strip()
    os.environ.setdefault("EDGAR_HTTP_TIMEOUT", "30")
    configure_http(timeout=30)
    set_identity(identity)
    _IDENTITY_SET = True


def _plain_text(text: str) -> str:
    if not text:
        return ""
    if "<" in text and ">" in text:
        text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = re.sub(r"\r\n?", "\n", text)
    text = text.replace("\u2009", " ").replace("\u200b", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _is_toc_heading(text: str, start: int, end: int) -> bool:
    """True when a heading match is a Table-of-Contents / cross-ref entry."""
    visible_start = start
    while visible_start < end and text[visible_start] in " \t\r\n":
        visible_start += 1
    line_start = text.rfind("\n", 0, visible_start) + 1
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)
    line = text[line_start:line_end].strip()
    if not line:
        return False
    if re.search(r"\.{2,}\s*\d+\s*$", line) or re.search(r"\s+\d{1,3}\s*$", line):
        return True
    before = text[max(0, line_start - 900):line_start]
    # Only the current TOC paragraph counts; a blank line separates a body
    # heading from a preceding Table of Contents (small fixtures).
    if "\n\n" in before:
        before = before.rsplit("\n\n", 1)[-1]
    before_lower = before.lower()
    after = text[end:min(len(text), end + 600)].lower()
    if ("table of contents" in before_lower or "location in this document" in after
            or "item form 20-f caption" in after
            or "form 20-f caption" in after or "item caption" in after):
        return True
    next_lines = [ln.strip() for ln in text[end:end + 280].splitlines()[:3]]
    numbered_next = sum(
        1 for ln in next_lines
        if ln and len(ln) < 220 and re.search(r"\d{1,3}\s*$", ln)
    )
    if re.match(r"^\s*\d+(?:\.\d+)?\s+\S", line) and numbered_next >= 1:
        return True
    return False


def _section(text: str, start_patterns: tuple[str, ...],
             end_patterns: tuple[str, ...]) -> str | None:
    """Find the longest non-TOC section between a start and end heading."""
    candidates: list[str] = []
    for start_pat in start_patterns:
        for start_match in re.finditer(r"(?im)^\s*" + start_pat, text):
            if _is_toc_heading(text, start_match.start(), start_match.end()):
                continue
            tail = text[start_match.end():]
            end_at = len(tail)
            for end_pat in end_patterns:
                found = re.search(r"(?im)^\s*" + end_pat, tail)
                if found:
                    end_at = min(end_at, found.start())
            candidate = tail[:end_at]
            if candidate.strip():
                candidates.append(candidate)
    if not candidates:
        # Fallback for plain-text fixtures where headings are not on their own line.
        for start_pat in start_patterns:
            for start_match in re.finditer(start_pat, text, flags=re.I):
                if _is_toc_heading(text, start_match.start(), start_match.end()):
                    continue
                tail = text[start_match.end():]
                end_at = len(tail)
                for end_pat in end_patterns:
                    found = re.search(end_pat, tail, flags=re.I)
                    if found:
                        end_at = min(end_at, found.start())
                candidate = tail[:end_at]
                if candidate.strip():
                    candidates.append(candidate)
    if not candidates:
        return None
    return max(candidates, key=len)


def truncate_narrative_text(text: str, max_chars: int,
                            ellipsis: str = "...") -> str:
    """Truncate at a sentence (or word) boundary and append ellipsis.

    Never slices mid-word when a boundary is available; result length is
    always <= max_chars (including the ellipsis).
    """
    if text is None:
        return ""
    source = str(text)
    limit_max = max(0, int(max_chars))
    if limit_max == 0:
        return ""
    if len(source) <= limit_max:
        return source
    suffix = ellipsis if len(ellipsis) <= limit_max else ellipsis[:limit_max]
    limit = limit_max - len(suffix)
    if limit <= 0:
        return suffix
    window = source[:limit + 1]
    min_cut = max(1, int(limit * 0.5))
    cut = -1
    for match in _SENTENCE_BOUNDARY_RE.finditer(window):
        if match.end() <= limit:
            cut = match.end()
    if cut < min_cut:
        # Fall back to the last whitespace within the budget.
        space_at = window.rfind(" ")
        if space_at >= min_cut:
            cut = space_at + 1
    if cut < min_cut:
        cut = limit
    cleaned = source[:cut].rstrip(" \t\n,;:-")
    if not cleaned:
        cleaned = source[:limit].rstrip()
    if len(cleaned) + len(suffix) > limit_max:
        cleaned = cleaned[:limit_max - len(suffix)].rstrip()
    return cleaned + suffix


def _clean_section(section: str | None, label: str) -> str:
    if section is None:
        return f"ไม่พบหัวข้อ {label} ในเอกสาร SEC ล่าสุด"
    cleaned = _plain_text(section)
    cleaned = re.sub(r"^\s*(?:of\s+financial\s+condition\s+and\s+results\s+of\s+operations|and\s+prospects?\s*-?)\s*", "", cleaned, flags=re.I)
    if not cleaned:
        return f"ไม่พบเนื้อหา {label} ในเอกสาร SEC ล่าสุด"
    # Single-stage budgeting: raw cleaned prose is returned in full so the
    # context builder (_balanced_sec_narrative_block) applies one sentence-
    # aware budget with a single truncation note.
    return cleaned


def extract_narrative_from_text(text: str, form_type: str) -> dict[str, str]:
    """Parse MD&A and Risk Factors from already-downloaded filing text."""
    plain = _plain_text(text)
    normalized_form = str(form_type or "").upper().split("/")[0]
    if normalized_form == "20-F":
        risk = _section(plain, (
            r"item\s+3[^\n]{0,100}risk\s+factors\b",
            r"risk\s+factors\b",
        ), (r"item\s+4[\s\.:]*information\s+on\s+the\s+company\b",
            r"item\s+4a\b", r"item\s+4\b",
            r"directors,\s+senior\s+management"))
        mda = _section(plain, (
            r"item\s+5[\s\.:]*operating\s+and\s+financial\s+reviews?\s+and\s+prospects?\b",
            r"item\s+5[\s\.:]*operating\s+and\s+financial\s+reviews?\b",
            r"item\s+5[\s\.:]*operating\s+results\b",
            r"item\s+5\b[^\n]{0,140}",
            r"(?:our\s+)?operating\s+and\s+financial\s+reviews?\s+and\s+prospects?\b",
            r"operating\s+results(?:\s+of\s+\d{4}\s+compared\s+to\s+\d{4})?\b",
            r"liquidity\s+and\s+capital\s+resources\b",
        ), (
            r"item\s+6[\.\s:]*directors\b", r"item\s+6\b",
            r"risk\s+and\s+security\b", r"risk\s+factors\b",
            r"directors,\s+senior\s+management\s+and\s+employees\b",
            r"corporate\s+governance\b", r"sustainability\b",
            r"long-term\s+growth\s+opportunities\b",
            r"financial\s+statements\b",
            r"consolidated\s+statements\s+of\s+operations\b",
        ))
    else:
        risk = _section(plain, (
            r"item\s+1a[\s\.:]*risk\s+factors\b",
            r"item\s+1a\b[^\n]{0,80}",
            r"risk\s+factors\b",
        ), (r"item\s+1b[\s\.:]*", r"item\s+2[\s\.:]*properties\b",
            r"item\s+2\b", r"item\s+1c[\s\.:]*", r"item\s+1b\b"))
        mda = _section(plain, (
            r"item\s+7[\s\.:]*management(?:'|’)s\s+discussion\s+and\s+analysis\s+of\s+financial\s+condition\s+and\s+results\s+of\s+operations\b",
            r"item\s+7[\s\.:]*management(?:'|’)s\s+discussion\s+and\s+analysis\b",
            r"item\s+7[\s\.:]*management\s+discussion\s+and\s+analysis\b",
            r"management(?:'|’)s\s+discussion\s+and\s+analysis\s+of\s+financial\s+condition\s+and\s+results\s+of\s+operations\b",
            r"management(?:'|’)?s?\s+discussion\s+and\s+analysis\b",
            r"item\s+7\b[^\n]{0,120}",
        ), (r"item\s+7a[\s\.:]*", r"item\s+8[\s\.:]*financial\s+statements\b",
            r"item\s+8\b", r"quantitative\s+and\s+qualitative\s+disclosures"))
    return {
        "risk_factors": _clean_section(risk, "Risk Factors"),
        "mda": _clean_section(mda, "MD&A"),
    }


def extract_filing_narrative(ticker: str, filing_text: str | None = None) -> dict:
    """Extract latest annual 10-K/10-K/A/20-F/40-F MD&A and Risk Factors.

    Original annual reports are preferred over amendments when both exist
    (amendments often contain only Part III / Item 9B and no MD&A); a
    10-K/A / 40-F/A is used when it is the only available annual report.
    """
    ticker = ticker.upper()
    try:
        _ensure_identity()
        company = Company(ticker)
        filings = []
        seen_accessions: set[str] = set()
        for form in ("10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"):
            try:
                found = company.get_filings(form=form)
            except Exception:
                found = None
            if not found:
                continue
            for filing in list(found)[:3]:
                accession = str(getattr(filing, "accession_no", "") or
                                getattr(filing, "accession_number", "") or "")
                key = accession or f"{form}:{getattr(filing, 'filing_date', '')}"
                if key in seen_accessions:
                    continue
                seen_accessions.add(key)
                filings.append(filing)
        if not filings:
            return {"ticker": ticker, "error": "ไม่พบ 10-K/10-K/A/20-F/40-F ล่าสุด",
                    "mda": "ไม่พบเอกสาร", "risk_factors": "ไม่พบเอกสาร",
                    "accession_number": None, "period_end": None,
                    "form_type": None, "filing_url": None}

        def _is_amendment(filing) -> bool:
            return "/A" in str(getattr(filing, "form", "") or "").upper()

        originals = [item for item in filings if not _is_amendment(item)]
        pool = originals or filings
        filing = max(pool, key=lambda item: str(getattr(item, "filing_date", "")))
        text = filing_text
        if text is None:
            text = filing.text()
        parsed = extract_narrative_from_text(text, filing.form)
        period_value = None
        for period_attr in ("period_of_report", "report_date",
                            "period_end_date", "period_end"):
            try:
                candidate = getattr(filing, period_attr, None)
            except Exception:
                candidate = None
            if candidate is not None and str(candidate).strip():
                period_value = candidate
                break
        return {
            "ticker": ticker,
            "form_type": filing.form,
            "accession_number": filing.accession_number,
            "period_end": str(period_value or "")[:10] or None,
            "filing_url": getattr(filing, "homepage_url", None),
            **parsed,
        }
    except Exception as exc:  # noqa: BLE001 — caller shows a clear error
        return {
            "ticker": ticker,
            "error": f"{type(exc).__name__}: {exc}",
            "form_type": None, "accession_number": None, "period_end": None,
            "filing_url": None,
            "mda": "ไม่สามารถดึง MD&A จาก SEC ได้",
            "risk_factors": "ไม่สามารถดึง Risk Factors จาก SEC ได้",
        }
