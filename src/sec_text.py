"""SEC filing narrative extraction for AI context (MD&A / Risk Factors)."""

from __future__ import annotations

import os
import re

from bs4 import BeautifulSoup
from edgar import Company, configure_http, set_identity

DEFAULT_SEC_IDENTITY = "StockAnalysisPlatform rig.ghostx@gmail.com"
MAX_NARRATIVE_CHARS = 10_000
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


def _section(text: str, start_patterns: tuple[str, ...],
             end_patterns: tuple[str, ...]) -> str | None:
    """Find the longest section between a start and a following end heading."""
    candidates: list[str] = []
    for start_pat in start_patterns:
        for start_match in re.finditer(r"(?im)^\s*" + start_pat, text):
            tail = text[start_match.end():]
            end_at = len(tail)
            for end_pat in end_patterns:
                found = re.search(r"(?im)^\s*" + end_pat, tail)
                if found:
                    end_at = min(end_at, found.start())
            candidates.append(tail[:end_at])
    if not candidates:
        # Fallback for plain-text fixtures where headings are not on their own line.
        for start_pat in start_patterns:
            for start_match in re.finditer(start_pat, text, flags=re.I):
                tail = text[start_match.end():]
                end_at = len(tail)
                for end_pat in end_patterns:
                    found = re.search(end_pat, tail, flags=re.I)
                    if found:
                        end_at = min(end_at, found.start())
                candidates.append(tail[:end_at])
    if not candidates:
        return None
    return max(candidates, key=len)


def _clean_section(section: str | None, label: str) -> str:
    if section is None:
        return f"ไม่พบหัวข้อ {label} ในเอกสาร SEC ล่าสุด"
    cleaned = _plain_text(section)
    cleaned = re.sub(r"^\s*(?:of\s+financial\s+condition\s+and\s+results\s+of\s+operations|and\s+prospects?\s*-?)\s*", "", cleaned, flags=re.I)
    if not cleaned:
        return f"ไม่พบเนื้อหา {label} ในเอกสาร SEC ล่าสุด"
    return cleaned[:MAX_NARRATIVE_CHARS]


def extract_narrative_from_text(text: str, form_type: str) -> dict[str, str]:
    """Parse MD&A and Risk Factors from already-downloaded filing text."""
    plain = _plain_text(text)
    normalized_form = str(form_type or "").upper().split("/")[0]
    if normalized_form == "20-F":
        risk = _section(plain, (
            r"item\s+3[^\n]{0,100}risk\s+factors\b",
            r"risk\s+factors\b",
        ), (r"item\s+4[\s\.:]*information\s+on\s+the\s+company\b",
            r"item\s+4a\b"))
        mda = _section(plain, (
            r"item\s+5[\s\.:]*operating\s+and\s+financial\s+reviews?\s+and\s+prospects?\b",
            r"item\s+5[\s\.:]*operating\s+and\s+financial\s+reviews?\b",
        ), (r"item\s+6[\s\.:]*directors\b", r"item\s+6\b"))
    else:
        risk = _section(plain, (
            r"item\s+1a[\s\.:]*risk\s+factors\b",
        ), (r"item\s+1b[\s\.:]*", r"item\s+2[\s\.:]*properties\b",
            r"item\s+2\b"))
        mda = _section(plain, (
            r"item\s+7[\s\.:]*management(?:'|’)s\s+discussion\s+and\s+analysis\s+of\s+financial\s+condition\s+and\s+results\s+of\s+operations\b",
            r"item\s+7[\s\.:]*management(?:'|’)s\s+discussion\s+and\s+analysis\b",
            r"item\s+7[\s\.:]*management\s+discussion\s+and\s+analysis\b",
        ), (r"item\s+7a[\s\.:]*", r"item\s+8[\s\.:]*financial\s+statements\b",
            r"item\s+8\b"))
    return {
        "risk_factors": _clean_section(risk, "Risk Factors"),
        "mda": _clean_section(mda, "MD&A"),
    }


def extract_filing_narrative(ticker: str, filing_text: str | None = None) -> dict:
    """Extract latest annual 10-K/20-F MD&A and Risk Factors."""
    ticker = ticker.upper()
    try:
        _ensure_identity()
        company = Company(ticker)
        filings = []
        for form in ("10-K", "20-F"):
            filing = company.get_filings(form=form)
            if filing:
                filings.append(filing[0])
        if not filings:
            return {"ticker": ticker, "error": "ไม่พบ 10-K/20-F ล่าสุด",
                    "mda": "ไม่พบเอกสาร", "risk_factors": "ไม่พบเอกสาร",
                    "accession_number": None, "period_end": None,
                    "form_type": None, "filing_url": None}
        filing = max(filings, key=lambda item: str(getattr(item, "filing_date", "")))
        text = filing_text
        if text is None:
            text = filing.text()
        parsed = extract_narrative_from_text(text, filing.form)
        return {
            "ticker": ticker,
            "form_type": filing.form,
            "accession_number": filing.accession_number,
            "period_end": str(filing.period_of_report or "")[:10] or None,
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
