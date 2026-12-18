"""Offline SEC annual filing narrative extractor for product/segment summaries.

Uses edgartools to locate the latest annual filing (10-K for US companies,
20-F for ADR companies) and BeautifulSoup to reduce the filing HTML to clean,
LLM-friendly narrative text (Item 1 Business / Item 4 Information on the
Company + Segment footnote).
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import edgar
from bs4 import BeautifulSoup

MAX_NARRATIVE_CHARS = 16_000
ANNUAL_FORM_TYPES = ("10-K", "20-F")
DEFAULT_SEC_IDENTITY = "StockAnalysisLocal research@stockanalysis.local"
_ORIGINAL_SET_IDENTITY = edgar.set_identity
_ORIGINAL_COMPANY = edgar.Company
# Backward/patched-friendly module aliases (resolved dynamically below).
set_identity = edgar.set_identity
Company = edgar.Company
DEFAULT_DB_PATH = (
    Path(__file__).resolve().parents[1] / "data" / "stock_analysis.db"
)

_BOILERPLATE_START_RE = re.compile(
    r"^\s*(?:"
    r"(?:special\s+note\s+regarding\s+)?(?:cautionary\s+(?:note|statement)\s+"
    r"(?:regarding|concerning)\s+)?forward[\s\-]+looking\s+statements?"
    r"|available\s+information"
    r"|where\s+you\s+can\s+find\s+more\s+information"
    r"|incorporation\s+by\s+reference"
    r")\b",
    re.IGNORECASE,
)

_NAV_LINE_RE = re.compile(
    r"^\s*(?:table\s+of\s+contents|index|page\s+\d+|\d+\s*)\s*$",
    re.IGNORECASE,
)


class FilingTextError(RuntimeError):
    """Raised when an annual filing or its narrative cannot be retrieved."""


def _filing_field(filing: Any, *names: str) -> Any:
    if isinstance(filing, dict):
        for name in names:
            if filing.get(name) is not None:
                return filing.get(name)
        return None
    for name in names:
        try:
            value = getattr(filing, name, None)
        except Exception:
            continue
        if value is not None:
            return value
    return None


def _iso_date(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if not text:
        return None
    match = re.match(r"(\d{4}-\d{2}-\d{2})", text)
    if match:
        return match.group(1)
    return text[:10]


def _get_connection(conn: sqlite3.Connection | None = None) -> sqlite3.Connection:
    if conn is not None:
        return conn
    db_path = Path(os.environ.get("STOCK_APP_DB_PATH", str(DEFAULT_DB_PATH)))
    if not db_path.exists():
        raise FileNotFoundError(str(db_path))
    created = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    created.row_factory = sqlite3.Row
    return created


def resolve_sec_identity() -> str:
    """Resolve SEC EDGAR identity from env / ingestor config with valid fallback."""
    for variable in ("EDGAR_IDENTITY", "SEC_USER_AGENT"):
        value = os.environ.get(variable, "").strip()
        if value:
            return value
    try:
        from src import ingestor as _ingestor
        resolve_helper = getattr(_ingestor, "resolve_sec_identity", None)
        if callable(resolve_helper):
            value = str(resolve_helper() or "").strip()
            if value:
                return value
        ingestor_default = str(getattr(_ingestor, "DEFAULT_SEC_IDENTITY", "") or "").strip()
        if ingestor_default:
            return ingestor_default
    except Exception:
        pass
    return DEFAULT_SEC_IDENTITY


def ensure_sec_identity() -> str:
    """Call edgar.set_identity with the resolved identity immediately."""
    identity = resolve_sec_identity()
    setter = set_identity
    if setter is _ORIGINAL_SET_IDENTITY:
        setter = getattr(edgar, "set_identity", setter)
    setter(identity)
    return identity


def annual_form_type_for_ticker(
    ticker: str, conn: sqlite3.Connection | None = None
) -> str:
    """Return 20-F for ADR tickers, otherwise 10-K."""
    ticker = str(ticker or "").strip().upper()
    owns = conn is None
    local_conn = None
    try:
        local_conn = _get_connection(conn)
        row = local_conn.execute(
            "SELECT security_type FROM companies WHERE UPPER(ticker)=?",
            (ticker,),
        ).fetchone()
        security_type = ""
        if row is not None:
            try:
                security_type = str(row["security_type"] or "").strip().upper()
            except (TypeError, IndexError):
                security_type = str(row[0] or "").strip().upper()
        if any(token in security_type for token in ("ADR", "ADS", "GDR")):
            return "20-F"
        return "10-K"
    except Exception:
        return "10-K"
    finally:
        if owns and local_conn is not None:
            local_conn.close()


def get_latest_annual_filing_metadata(
    ticker: str, conn: sqlite3.Connection | None = None
) -> dict | None:
    """Latest 10-K/20-F metadata from the local sec_filings table (no network)."""
    ticker = str(ticker or "").strip().upper()
    owns = conn is None
    local_conn = None
    try:
        local_conn = _get_connection(conn)
        preferred = annual_form_type_for_ticker(ticker, local_conn)
        rows = local_conn.execute(
            "SELECT ticker, form_type, accession_number, filed_date, period_end_date"
            " FROM sec_filings WHERE UPPER(ticker)=?"
            " AND form_type IN ('10-K','20-F')"
            " ORDER BY filed_date DESC, accession_number DESC",
            (ticker,),
        ).fetchall()
        dict_rows = [dict(row) for row in rows]
        if not dict_rows:
            return None
        preferred_rows = [
            row for row in dict_rows
            if str(row.get("form_type") or "").upper() == preferred
        ]
        chosen = preferred_rows[0] if preferred_rows else dict_rows[0]
        chosen["form_type"] = str(chosen.get("form_type") or preferred).upper()
        return chosen
    except Exception:
        return None
    finally:
        if owns and local_conn is not None:
            local_conn.close()


def _remove_html_noise(soup: BeautifulSoup) -> None:
    for tag_name in ("script", "style", "noscript", "template", "svg", "canvas"):
        for tag in list(soup.find_all(tag_name)):
            tag.decompose()
    # Strip HTML tables (financial tables are noisy and not narrative), but
    # preserve short table-based section headings (common in 10-K layouts such
    # as PFE's "ITEM 1. BUSINESS" injected via layout tables).
    heading_table_re = re.compile(
        r"^(?:item\s+\d+[a-z]?[\s\.\:\-]|part\s+[ivx]+\b)", re.IGNORECASE
    )
    for table in list(soup.find_all("table")):
        table_text = re.sub(r"\s+", " ", table.get_text(" ", strip=True)).strip()
        if (
            table_text
            and len(table_text) <= 300
            and heading_table_re.match(table_text)
            and not re.search(r"\b\d{1,3}\s*$", table_text)
        ):
            replacement = soup.new_tag("p")
            replacement.string = table_text
            table.replace_with(replacement)
        else:
            table.decompose()
    # Remove inline XBRL / namespaced tags (ix:*, xbrli:*, etc.).
    for tag in list(soup.find_all(True)):
        name = str(getattr(tag, "name", "") or "").lower()
        if name.startswith("ix") or ":" in name:
            tag.decompose()
    for tag in list(soup.find_all(True)):
        attrs = getattr(tag, "attrs", {}) or {}
        style = str(attrs.get("style") or "").lower().replace(" ", "")
        if "display:none" in style or "visibility:hidden" in style:
            tag.decompose()
        aria_hidden = str(attrs.get("aria-hidden") or "").lower()
        if aria_hidden == "true" and not tag.get_text(" ", strip=True):
            tag.decompose()
    # Remove obvious navigation landmarks.
    for selector in ("nav", "header", "footer"):
        for tag in list(soup.find_all(selector)):
            tag.decompose()
    for tag in list(soup.find_all(attrs={"role": re.compile(r"navigation|banner|contentinfo", re.I)})):
        tag.decompose()
    # Remove legal boilerplate blocks at element level when they are not huge.
    for tag in list(soup.find_all(["p", "div", "section", "li"])):
        text = tag.get_text(" ", strip=True)
        if not text or len(text) > 6000:
            continue
        if _BOILERPLATE_START_RE.match(text):
            tag.decompose()


def _normalize_text_lines(text: str) -> str:
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs: list[str] = []
    current: list[str] = []
    for raw_line in text.split("\n"):
        line = re.sub(r"[ \t\f\v]+", " ", raw_line).strip()
        if not line:
            if current:
                paragraphs.append(" ".join(current).strip())
                current = []
            continue
        if _NAV_LINE_RE.match(line):
            continue
        if _BOILERPLATE_START_RE.match(line):
            # Skip this legal/boilerplate paragraph line.
            if current:
                paragraphs.append(" ".join(current).strip())
                current = []
            continue
        current.append(line)
    if current:
        paragraphs.append(" ".join(current).strip())
    cleaned = "\n\n".join(
        re.sub(r"\s+", " ", paragraph).strip()
        for paragraph in paragraphs
        if paragraph.strip()
    )
    return cleaned


def strip_html_to_text(html: str | bytes | None) -> str:
    """Convert filing HTML to clean narrative text, stripping tables/XBRL."""
    if html is None:
        return ""
    if isinstance(html, bytes):
        html = html.decode("utf-8", errors="replace")
    text = str(html)
    if not text.strip():
        return ""
    soup = BeautifulSoup(text, "html.parser")
    _remove_html_noise(soup)
    for br in list(soup.find_all("br")):
        br.replace_with("\n")
    # Preserve block boundaries as newlines before extracting text.
    for tag in list(soup.find_all(["p", "div", "li", "h1", "h2", "h3", "h4",
                                   "h5", "h6", "tr", "section", "article"])):
        tag.append("\n\n")
    raw_text = soup.get_text("")
    return _normalize_text_lines(raw_text)


def cap_narrative_text(text: str, max_chars: int = MAX_NARRATIVE_CHARS) -> str:
    """Cap narrative at a clean sentence/word boundary."""
    text = _normalize_text_lines(text or "")
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    clipped = text[:max_chars]
    boundary = max(
        clipped.rfind("\n\n"),
        clipped.rfind(". "),
        clipped.rfind("! "),
        clipped.rfind("? "),
    )
    if boundary >= int(max_chars * 0.65):
        return clipped[:boundary + 1].rstrip()
    space = clipped.rfind(" ")
    if space >= int(max_chars * 0.8):
        return clipped[:space].rstrip()
    return clipped.rstrip()


def extract_business_section(cleaned_text: str, form_type: str = "10-K") -> str:
    """Extract Item 1 Business (10-K) or Item 4 Information on the Company (20-F)."""
    text = str(cleaned_text or "")
    if not text:
        return ""
    form = str(form_type or "10-K").upper()
    if form.startswith("20-F"):
        heading_patterns = (
            r"(?im)^\s*item\s*4\s*[\.\:\-]?\s*information\s+on\s+the\s+company\b",
            r"(?im)^\s*item\s*4\s*[\.\:\-]?\s*the\s+company\b",
        )
        inline_patterns = (
            r"(?is)\bitem\s*4\s*[\.\:\-]?\s*information\s+on\s+the\s+company\b",
            r"(?is)\bitem\s*4\s*[\.\:\-]?\s*the\s+company\b",
        )
        end_pattern = (
            r"(?is)\bitem\s*(?:4\s*[aA]|4\s*[bB]\.?\s*unresolved|5)\b"
            r"|\bpart\s+ii\b"
        )
    else:
        heading_patterns = (
            r"(?im)^\s*item\s*1\s*[\.\:\-]?\s*business\b",
            r"(?im)^\s*item\s*1\s*[\.\:\-]?\s*description\s+of\s+business\b",
        )
        inline_patterns = (
            r"(?is)\bitem\s*1\s*[\.\:\-]?\s*business\b",
            r"(?is)\bitem\s*1\s*[\.\:\-]?\s*description\s+of\s+business\b",
        )
        end_pattern = (
            r"(?is)\bitem\s*(?:1\s*[aA]|1\s*[bB]|2|3)\b"
            r"|\bpart\s+ii\b"
        )
    # Prefer true headings at line start; inline cross-references such as
    # "see the Item 1. Business—Patents section" are only a last-resort fallback.
    candidates = []
    for pattern in heading_patterns:
        candidates.extend(re.finditer(pattern, text))
    if not candidates:
        for pattern in inline_patterns:
            candidates.extend(re.finditer(pattern, text))
    # Skip heading matches immediately followed by an em/en dash continuation
    # (usually cross-reference/caption fragments), unless no clean option.
    clean_candidates = []
    for match in candidates:
        tail = text[match.end():match.end() + 2]
        if not tail.startswith(("—", "–", " - ", "––")):
            clean_candidates.append(match)
    ordered = sorted(
        clean_candidates or candidates, key=lambda match: match.start()
    )
    for match in ordered:
        after = text[match.end():]
        end_match = re.search(end_pattern, after)
        section = after[:end_match.start()] if end_match else after
        section = section.lstrip(" \t\n.:-")
        if section.strip():
            return section.strip()
    return ""


def extract_segment_footnote(cleaned_text: str) -> str:
    """Extract Segment footnote text from cleaned filing narrative."""
    text = str(cleaned_text or "")
    if not text:
        return ""
    patterns = (
        r"(?is)(?:^|\n)\s*(?:note\s+\d+\s*[\.\:\-]?\s*)?segments?\s+(?:reporting|information)\b",
        r"(?is)(?:^|\n)\s*note\s+\d+\s*[\.\:\-]?\s*business\s+segments?\b",
        r"(?is)(?:^|\n)\s*note\s+\d+\s*[\.\:\-]?\s*segment\s+information\b",
        r"(?is)(?:^|\n)\s*segment\s+reporting\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        rest = text[match.end():]
        end_match = re.search(
            r"(?im)^\s*(?:note\s+\d+\b|item\s+\d+[a-z]?\b|part\s+[ivx]+\b)",
            rest,
        )
        if end_match:
            segment = text[match.start():match.end() + end_match.start()]
        else:
            segment = text[match.start():match.end() + 5000]
        segment = segment.strip()
        if segment:
            return segment
    return ""


_BACKLOG_RPO_PARAGRAPH_RE = re.compile(
    r"\b(?:backlog|remaining\s+performance\s+obligations?|rpo)\b",
    re.IGNORECASE,
)


def extract_backlog_rpo_paragraphs(
    cleaned_text: str, max_chars: int = 3_500
) -> str:
    """Capture paragraphs mentioning backlog / remaining performance obligation."""
    text = str(cleaned_text or "")
    if not text:
        return ""
    matched: list[str] = []
    seen: set[str] = set()
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        if not _BACKLOG_RPO_PARAGRAPH_RE.search(paragraph):
            continue
        if len(paragraph) > 1_500:
            paragraph = paragraph[:1_500].rsplit(" ", 1)[0].rstrip() + "..."
        if paragraph not in seen:
            seen.add(paragraph)
            matched.append(paragraph)
    if not matched:
        return ""
    return cap_narrative_text("\n\n".join(matched), max_chars)


_BACKLOG_RPO_POINT_AMOUNT_RE = re.compile(
    r"(?P<prefix>US\$|USD|EUR|GBP|JPY|TWD|NT\$|NOK|CAD|AUD|CHF|CNY|HKD|SGD|KRW|INR|BRL|MXN|\$|€|£|¥|kr)?"
    r"\s*(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<scale>billion|billions|bn|million|millions|mn|thousand|thousands|b|m|k)?"
    r"\s*(?P<suffix>euros?|dollars?|USD|EUR|GBP|JPY|TWD|NOK|CAD|AUD|CHF|CNY|HKD|SGD|KRW|INR|BRL|MXN|US\$)?"
    r"(?![A-Za-z%])",
    re.IGNORECASE,
)
_SCALE_MULTIPLIERS = {
    "billion": 1_000_000_000.0, "billions": 1_000_000_000.0,
    "bn": 1_000_000_000.0, "b": 1_000_000_000.0,
    "million": 1_000_000.0, "millions": 1_000_000.0,
    "mn": 1_000_000.0, "m": 1_000_000.0,
    "thousand": 1_000.0, "thousands": 1_000.0, "k": 1_000.0,
}
_CURRENCY_TOKEN_MAP = {
    "US$": "USD", "$": "USD", "USD": "USD", "DOLLAR": "USD", "DOLLARS": "USD",
    "€": "EUR", "EUR": "EUR", "EURO": "EUR", "EUROS": "EUR",
    "£": "GBP", "GBP": "GBP", "POUND": "GBP", "POUNDS": "GBP",
    "¥": "JPY", "JPY": "JPY", "YEN": "JPY",
    "TWD": "TWD", "NT$": "TWD", "NOK": "NOK", "KR": "NOK",
    "CAD": "CAD", "AUD": "AUD", "CHF": "CHF", "CNY": "CNY",
    "HKD": "HKD", "SGD": "SGD", "KRW": "KRW", "INR": "INR",
    "BRL": "BRL", "MXN": "MXN",
}
_MONTH_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December|Jan\.?|Feb\.?|Mar\.?|Apr\.?|Jun\.?|Jul\.?|"
    r"Aug\.?|Sep\.?|Sept\.?|Oct\.?|Nov\.?|Dec\.?)"
    r"\s+\d{1,2},\s*(?:19|20)\d{2}\b",
    re.IGNORECASE,
)
_QUARTER_RE = re.compile(r"\bQ([1-4])\s*[-/]?\s*((?:19|20)\d{2})\b", re.IGNORECASE)
_FY_RE = re.compile(r"\b(?:FY\s*'?|fiscal\s+(?:year\s+)?)((?:19|20)\d{2})\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")


def _point_currency(value: str | None, fallback: str = "USD") -> str:
    token = str(value or "").strip()
    if not token:
        return (fallback or "USD").upper()
    upper = token.upper().replace(" ", "")
    if upper in _CURRENCY_TOKEN_MAP:
        return _CURRENCY_TOKEN_MAP[upper]
    if token in _CURRENCY_TOKEN_MAP:
        return _CURRENCY_TOKEN_MAP[token]
    cleaned = token.rstrip("s").upper()
    return _CURRENCY_TOKEN_MAP.get(cleaned, token.upper())


def _parse_point_date(raw: str) -> date | None:
    text = re.sub(r"\s+", " ", str(raw or "").strip())
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%b. %d, %Y"):
        try:
            return datetime.strptime(text.replace(".", ""), fmt.replace(".", "")).date()
        except Exception:
            continue
    return None


def extract_backlog_rpo_points(
    text: str | None,
    reporting_currency: str = "USD",
) -> list[dict]:
    """Extract explicit Backlog / RPO numeric points from filing narrative.

    Returns dicts with period_label, amount, currency, metric_type plus
    fiscal_year / period_end when available. No currency conversion here.
    """
    raw = str(text or "")
    if not raw.strip():
        return []
    if "<" in raw and ">" in raw:
        raw = strip_html_to_text(raw)
    raw = re.sub(r"[ \t]+", " ", raw)
    sentences = re.split(r"(?<=[.!?])\s+|\n+", raw)
    points: list[dict] = []
    seen: set[tuple[str, str]] = set()
    last_metric: str | None = None
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        rpo_matches = list(re.finditer(
            r"\b(?:remaining\s+performance\s+obligations?|RPOs?)\b",
            sentence, re.IGNORECASE,
        ))
        backlog_matches = list(re.finditer(
            r"\b(?:order\s+backlog|total\s+backlog|backlog)\b",
            sentence, re.IGNORECASE,
        ))
        metric_positions: list[tuple[int, str]] = []
        for match in rpo_matches:
            metric_positions.append((match.start(), "rpo"))
        for match in backlog_matches:
            # Do not let "order backlog" double-count as generic backlog.
            if any(abs(match.start() - other[0]) < 12 for other in metric_positions):
                continue
            metric_positions.append((match.start(), "backlog"))
        metric_positions.sort()
        amount_matches = list(_BACKLOG_RPO_POINT_AMOUNT_RE.finditer(sentence))
        if not amount_matches:
            continue
        sentence_metric = metric_positions[0][1] if metric_positions else None
        if sentence_metric is not None:
            last_metric = sentence_metric
        period_candidates: list[tuple[int, int, str, str | None, str]] = []
        # (position, end, period_label, period_end_iso, fiscal_period)
        for match in _MONTH_DATE_RE.finditer(sentence):
            parsed_date = _parse_point_date(match.group(0))
            if parsed_date is None:
                continue
            fiscal_year = parsed_date.year
            quarter_match = None
            for qmatch in _QUARTER_RE.finditer(sentence):
                if abs(qmatch.start() - match.start()) < 90:
                    quarter_match = qmatch
                    break
            if quarter_match and int(quarter_match.group(2)) == fiscal_year:
                fp_label = f"Q{int(quarter_match.group(1))} {fiscal_year}"
                period_candidates.append((
                    match.start(), match.end(), fp_label,
                    parsed_date.isoformat(), f"Q{int(quarter_match.group(1))}",
                ))
            else:
                period_candidates.append((
                    match.start(), match.end(), f"FY{fiscal_year}",
                    parsed_date.isoformat(), "FY",
                ))
        for match in _QUARTER_RE.finditer(sentence):
            if any(abs(match.start() - c[0]) < 30 for c in period_candidates):
                continue
            fy = int(match.group(2))
            period_candidates.append((
                match.start(), match.end(), f"Q{int(match.group(1))} {fy}",
                None, f"Q{int(match.group(1))}",
            ))
        for match in _FY_RE.finditer(sentence):
            fy = int(match.group(1))
            if any(abs(match.start() - c[0]) < 20 for c in period_candidates):
                continue
            period_candidates.append((
                match.start(), match.end(), f"FY{fy}", None, "FY",
            ))
        if not period_candidates:
            for match in _YEAR_RE.finditer(sentence):
                fy = int(match.group(1))
                period_candidates.append((
                    match.start(), match.end(), f"FY{fy}", None, "FY",
                ))
        for amount_match in amount_matches:
            prefix = amount_match.group("prefix") or ""
            suffix = amount_match.group("suffix") or ""
            scale = (amount_match.group("scale") or "").lower()
            if not prefix and not suffix and not scale:
                continue
            number_text = amount_match.group("num").replace(",", "")
            try:
                amount = float(number_text)
            except ValueError:
                continue
            if scale:
                amount *= _SCALE_MULTIPLIERS.get(scale, 1.0)
            elif amount < 1_000:
                # Currency symbol with small bare number is too ambiguous.
                if not (prefix or suffix):
                    continue
            currency = _point_currency(prefix or suffix, reporting_currency)
            if metric_positions:
                nearest_metric = min(
                    metric_positions,
                    key=lambda item: abs(item[0] - amount_match.start()),
                )
                metric_type = nearest_metric[1]
            else:
                has_continuation = bool(re.search(
                    r"\b(?:compared\s+with|versus|vs\.?|down\s+from|up\s+from)\b",
                    sentence, re.IGNORECASE,
                ))
                if last_metric and has_continuation:
                    metric_type = last_metric
                else:
                    metric_type = sentence_metric or last_metric or ""
            if metric_type not in ("backlog", "rpo"):
                continue
            if not period_candidates:
                continue
            nearest_period = min(
                period_candidates,
                key=lambda item: abs(item[0] - amount_match.start()),
            )
            _, _, period_label, period_end_iso, fiscal_period = nearest_period
            year_match = re.search(r"((?:19|20)\d{2})", period_label)
            fiscal_year = int(year_match.group(1)) if year_match else None
            dedupe_key = (metric_type, period_label)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            points.append({
                "period_label": period_label,
                "amount": amount,
                "currency": currency,
                "metric_type": metric_type,
                "fiscal_year": fiscal_year,
                "fiscal_period": fiscal_period,
                "period_end": period_end_iso,
            })
    return points


def extract_clean_narrative(
    html: str | bytes | None,
    form_type: str = "10-K",
    max_chars: int = MAX_NARRATIVE_CHARS,
) -> str:
    """Return clean Business/Company + Segment footnote narrative, capped."""
    cleaned = strip_html_to_text(html)
    if not cleaned:
        return ""
    form = str(form_type or "10-K").upper()
    business = extract_business_section(cleaned, form)
    segment = extract_segment_footnote(cleaned)
    backlog_rpo = extract_backlog_rpo_paragraphs(cleaned)
    parts: list[str] = []
    if business:
        parts.append(cap_narrative_text(business, 8_000))
    if segment:
        parts.append(cap_narrative_text(segment, 3_500))
    if backlog_rpo:
        # Avoid duplicating a backlog paragraph already inside business text.
        if backlog_rpo not in business and backlog_rpo not in segment:
            parts.append("Backlog / RPO disclosures\n" + backlog_rpo)
    if not parts:
        parts = [cleaned]
    combined = "\n\n".join(parts)
    return cap_narrative_text(combined, max_chars)


def _filing_html(filing: Any) -> str:
    html_attr = _filing_field(filing, "html")
    if callable(html_attr):
        html = html_attr()
    else:
        html = html_attr
    if html is None and hasattr(filing, "text"):
        text_attr = getattr(filing, "text")
        try:
            html = text_attr() if callable(text_attr) else text_attr
        except Exception:
            html = None
    if isinstance(html, bytes):
        html = html.decode("utf-8", errors="replace")
    return str(html or "")


def get_reporting_currency(
    ticker: str, conn: sqlite3.Connection | None = None
) -> str:
    ticker = str(ticker or "").strip().upper()
    owns = conn is None
    local_conn = None
    try:
        local_conn = _get_connection(conn)
        row = local_conn.execute(
            "SELECT reporting_currency FROM companies WHERE UPPER(ticker)=?",
            (ticker,),
        ).fetchone()
        if row is not None:
            return str(row[0] or "USD").upper() or "USD"
    except Exception:
        pass
    finally:
        if owns and local_conn is not None:
            local_conn.close()
    return "USD"


def _call_with_sec_retry(func, *, attempts: int = 3, base_delay: float = 0.8):
    """Retry transient SEC/edgartools errors (throttling/timeouts) with backoff."""
    last_error = None
    for attempt in range(max(1, int(attempts))):
        try:
            return func()
        except FilingTextError:
            raise
        except Exception as exc:
            last_error = exc
            status = getattr(getattr(exc, "response", None), "status_code", None)
            message = str(exc).lower()
            retriable = status in (403, 429, 500, 502, 503, 504) or any(
                token in message
                for token in (
                    "rate limit", "too many requests", "429", "throttl",
                    "timeout", "timed out", "connection", "temporarily",
                    "503", "502", "504", "reset by peer",
                )
            )
            if not retriable or attempt >= attempts - 1:
                raise
            try:
                time.sleep(base_delay * (attempt + 1))
            except Exception:
                pass
    if last_error is not None:
        raise last_error


def fetch_latest_annual_filing(
    ticker: str,
    form_type: str | None = None,
    conn: sqlite3.Connection | None = None,
    company_factory: Any = None,
) -> dict:
    """Fetch latest 10-K/20-F via edgartools and return cleaned narrative."""
    ticker = str(ticker or "").strip().upper()
    if not ticker:
        raise FilingTextError("ticker is required")
    if not form_type:
        form_type = annual_form_type_for_ticker(ticker, conn)
    form_type = str(form_type).upper()
    # SEC EDGAR requires a User-Agent identity before Company(ticker) / filings.
    ensure_sec_identity()
    if company_factory is None:
        company_factory = Company
        if company_factory is _ORIGINAL_COMPANY:
            company_factory = getattr(edgar, "Company", company_factory)
    def _get_company():
        return company_factory(ticker)

    def _list_filings(form_name: str):
        filings_obj = None
        try:
            filings_obj = company.get_filings(form=form_name)
        except TypeError:
            filings_obj = company.get_filings(form_name)
        try:
            return list(filings_obj) if filings_obj is not None else []
        except TypeError:
            return []

    company = _call_with_sec_retry(_get_company)
    filing_list = _call_with_sec_retry(lambda: _list_filings(form_type))
    if not filing_list:
        # Friendly fallback if the preferred annual form has no filing.
        alt_form = "20-F" if form_type == "10-K" else "10-K"
        try:
            filing_list = _call_with_sec_retry(lambda: _list_filings(alt_form))
            if filing_list:
                form_type = alt_form
        except Exception:
            filing_list = []
    if not filing_list:
        raise FilingTextError(
            f"ไม่พบรายงานประจำปี (10-K / 20-F) สำหรับ {ticker}"
        )

    def _is_amendment_item(item: Any) -> bool:
        form_value = str(
            _filing_field(item, "form", "form_type") or ""
        ).strip().upper()
        amend_flag = _filing_field(item, "is_amendment", "is_amendment_flag")
        return "/A" in form_value or bool(amend_flag)

    # Prefer original annual reports over 10-K/A / 20-F/A amendments (an
    # amendment often contains only cover-page/Part II items and no Item 1).
    non_amended = [item for item in filing_list if not _is_amendment_item(item)]
    if non_amended:
        filing_list = non_amended

    def _sort_key(item: Any):
        filed = _iso_date(_filing_field(item, "filing_date", "filed_date")) or ""
        accession = str(_filing_field(item, "accession_no", "accession_number") or "")
        return (filed, accession)
    filing = sorted(filing_list, key=_sort_key)[-1]
    html = _call_with_sec_retry(lambda: _filing_html(filing))
    if not html.strip():
        raise FilingTextError(
            f"ไม่สามารถดาวน์โหลด HTML ของรายงาน {form_type} สำหรับ {ticker} ได้"
        )
    narrative = extract_clean_narrative(html, form_type)
    cleaned_full = strip_html_to_text(html)
    backlog_rpo_text = extract_backlog_rpo_paragraphs(cleaned_full)
    reporting_currency = get_reporting_currency(ticker, conn=conn)
    backlog_rpo_points = extract_backlog_rpo_points(
        cleaned_full, reporting_currency=reporting_currency
    )
    accession = str(
        _filing_field(filing, "accession_no", "accession_number") or ""
    )
    filed_date = _iso_date(_filing_field(filing, "filing_date", "filed_date"))
    period_of_report = _iso_date(
        _filing_field(filing, "period_of_report", "report_date",
                      "period_end_date", "period_end")
    )
    return {
        "ticker": ticker,
        "form_type": form_type,
        "accession_number": accession,
        "filing_date": filed_date,
        "period_of_report": period_of_report,
        "html": html,
        "narrative_text": narrative,
        "text": narrative,
        "backlog_rpo_text": backlog_rpo_text,
        "backlog_rpo_points": backlog_rpo_points,
    }


# Convenient aliases for callers/tests.
extract_filing_text = extract_clean_narrative
strip_html = strip_html_to_text
get_latest_annual_filing = fetch_latest_annual_filing
fetch_annual_filing_narrative = fetch_latest_annual_filing
