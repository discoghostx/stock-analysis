"""News feeds for the Stock Analysis news tab.

SEC 8-K filings are kept separate from external news. Nothing here is written
to the SEC financial tables in SQLite.
"""

from __future__ import annotations

import html
import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
import time
from urllib.parse import quote

import requests
import yfinance as yf
from edgar import Company, configure_http, set_identity

DEFAULT_SEC_IDENTITY = "StockAnalysisPlatform research@stockanalysis.local"
_IDENTITY_SET = False
EXTERNAL_NEWS_MAX_AGE_DAYS = 15
GOOGLE_NEWS_TIMEOUT = 8
YAHOO_NEWS_TIMEOUT = 8
GOOGLE_TRANSLATE_TIMEOUT = 8


def _ensure_identity() -> None:
    global _IDENTITY_SET
    if _IDENTITY_SET:
        return
    identity = os.environ.get("SEC_USER_AGENT", DEFAULT_SEC_IDENTITY).strip()
    os.environ.setdefault("EDGAR_HTTP_TIMEOUT", "30")
    configure_http(timeout=30)
    set_identity(identity)
    _IDENTITY_SET = True


FINANCIAL_GLOSSARY = {
    "earnings beat": "กำไรสูงกว่าคาด",
    "earnings miss": "กำไรต่ำกว่าคาด",
    "beat estimates": "ผลประกอบการดีกว่าคาด",
    "misses estimates": "ผลประกอบการต่ำกว่าคาด",
    "guidance": "แนวโน้ม/คาดการณ์",
    "raises guidance": "ปรับเพิ่มแนวโน้ม",
    "cuts guidance": "ปรับลดแนวโน้ม",
    "buyback": "ซื้อหุ้นคืน",
    "share repurchase": "ซื้อหุ้นคืน",
    "upgrade": "ปรับเพิ่มคำแนะนำ",
    "downgrade": "ปรับลดคำแนะนำ",
    "price target": "ราคาเป้าหมาย",
    "dividend": "เงินปันผล",
    "revenue": "รายได้",
    "profit": "กำไร",
    "loss": "ขาดทุน",
    "growth": "การเติบโต",
    "acquisition": "การเข้าซื้อกิจการ",
    "merger": "การควบรวมกิจการ",
    "layoffs": "การเลิกจ้าง",
    "raised its outlook": "ปรับเพิ่มแนวโน้ม",
    "raises its outlook": "ปรับเพิ่มแนวโน้ม",
    "raised outlook": "ปรับเพิ่มแนวโน้ม",
    "cuts its outlook": "ปรับลดแนวโน้ม",
    "cut its outlook": "ปรับลดแนวโน้ม",
    "artificial intelligence": "ปัญญาประดิษฐ์",
}


def normalize_headline(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _parse_published(value) -> datetime:
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value), tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return datetime.min.replace(tzinfo=timezone.utc)
    raw = str(value or "").strip()
    if not raw or raw == "N/A":
        return datetime.min.replace(tzinfo=timezone.utc)
    try:
        parsed = parsedate_to_datetime(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except (TypeError, ValueError, OverflowError):
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(raw, fmt)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed
        except ValueError:
            continue
    return datetime.min.replace(tzinfo=timezone.utc)


def _utc_now(now: datetime | None = None) -> datetime:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def filter_recent_external_news(
    rows: list[dict],
    now: datetime | None = None,
    max_age_days: int = EXTERNAL_NEWS_MAX_AGE_DAYS,
) -> list[dict]:
    """Keep only external items inside the 15-day retention window.

    Items with a missing/unparseable timestamp are discarded because their age
    cannot be verified. The boundary is inclusive: exactly 15 days old stays;
    day 16 onward is purged.
    """
    cutoff = _utc_now(now) - timedelta(days=max_age_days)
    kept: list[dict] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        published_at = row.get("_published_at")
        if not isinstance(published_at, datetime):
            published_at = _parse_published(row.get("published"))
        if published_at.tzinfo is None:
            published_at = published_at.replace(tzinfo=timezone.utc)
        if published_at >= cutoff:
            kept.append(row)
    return kept


def clean_external_snippet(text: str, limit: int = 240) -> str:
    """Clean feed description/summary HTML into a concise non-AI snippet."""
    value = html.unescape(str(text or "")).strip()
    if not value:
        return ""
    if "<" in value and ">" in value:
        try:
            from bs4 import BeautifulSoup
            value = BeautifulSoup(value, "html.parser").get_text(" ")
        except Exception:
            value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    if limit and len(value) > limit:
        value = value[:limit].rstrip() + "…"
    return value


SEC_8K_CATEGORIES = {
    "2.02": "ประกาศผลประกอบการ",
    "1.01": "สัญญาสำคัญทางธุรกิจ",
    "1.02": "สัญญาสำคัญทางธุรกิจ",
    "2.01": "ซื้อขาย / ควบรวมกิจการ",
    "5.02": "เปลี่ยนแปลงผู้บริหาร / กรรมการ",
    "7.01": "อัปเดตธุรกิจ / ปันผล / ซื้อหุ้นคืน",
    "8.01": "อัปเดตธุรกิจ / ปันผล / ซื้อหุ้นคืน",
    "4.01": "ผู้สอบบัญชี / แก้ไขงบการเงิน",
    "4.02": "ผู้สอบบัญชี / แก้ไขงบการเงิน",
    "5.07": "มติที่ประชุมผู้ถือหุ้น",
}
SEC_8K_DEFAULT_CATEGORY = "รายงานเหตุการณ์สำคัญ (8-K)"
_SEC_ITEM_RE = re.compile(r"\b(\d{1,2}\.\d{2})\b")
_SEC_BOILERPLATE = (
    r"UNITED\s+STATES\s+SECURITIES\s+AND\s+EXCHANGE\s+COMMISSION",
    r"WASHINGTON,?\s*D\.?C\.?\s*20549",
    r"FORM\s+8-K",
    r"CURRENT\s+REPORT",
    r"Pursuant\s+to\s+Section\s+13\s+or\s+15\(d\)",
    r"Date\s+of\s+Report",
    r"Commission\s+File\s+Number",
    r"IRS\s+Employer\s+Identification",
    r"Check\s+the\s+appropriate\s+box",
    r"Securities\s+registered\s+pursuant\s+to\s+Section\s+12",
)


def map_8k_items_to_category(items: str | None) -> str:
    """Map an SEC 8-K item string to one Thai event category."""
    codes = _SEC_ITEM_RE.findall(str(items or ""))
    priority = ["2.02", "1.01", "1.02", "2.01", "5.02", "7.01",
                "8.01", "4.01", "4.02", "5.07"]
    for code in priority:
        if code in codes:
            return SEC_8K_CATEGORIES.get(code, SEC_8K_DEFAULT_CATEGORY)
    return SEC_8K_DEFAULT_CATEGORY


def _clean_8k_text(text: str) -> str:
    if not text:
        return ""
    plain = text
    if "<" in plain and ">" in plain:
        try:
            from bs4 import BeautifulSoup
            plain = BeautifulSoup(plain, "html.parser").get_text(" ")
        except Exception:
            plain = re.sub(r"<[^>]+>", " ", plain)
    plain = re.sub(r"\s+", " ", plain)
    for pattern in _SEC_BOILERPLATE:
        plain = re.sub(pattern, " ", plain, flags=re.I)
    # Drop cover-page rows that survive the broad patterns.
    plain = re.sub(r"(?i)\b(?:item\s+)?9\.01\s+financial\s+statements.*", " ", plain)
    plain = re.sub(r"^[\s:;,.-]+", "", plain)
    return re.sub(r"\s+", " ", plain).strip()


def extract_8k_summary(text: str, limit: int = 350) -> str:
    """Extract a short substantive excerpt from an 8-K, stripping SEC cover boilerplate."""
    clean = _clean_8k_text(text)
    if not clean:
        return ""
    # Prefer the first event section after the cover page.
    item_match = re.search(r"(?i)\bitem\s+\d{1,2}\.\d{2}\b", clean)
    if item_match:
        clean = clean[item_match.end():].lstrip(" .:-")
    return clean[:limit].strip()


_TRANSLATION_CACHE: dict[str, str] = {}
_THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
GOOGLE_TRANSLATE_ENDPOINT = (
    "https://translate.googleapis.com/translate_a/single"
    "?client=gtx&sl=en&tl=th&dt=t"
)


def clear_translation_cache() -> None:
    """Clear successful translations; failed fallbacks were never cached."""
    _TRANSLATION_CACHE.clear()


def _apply_glossary(text: str) -> str:
    """Replace whole financial phrases; never replace substrings inside words."""
    output = text or ""
    for english, thai in sorted(FINANCIAL_GLOSSARY.items(),
                                key=lambda item: -len(item[0])):
        words = [re.escape(part) for part in english.split()]
        pattern = r"(?<![A-Za-z0-9])" + r"\s+".join(words) + r"(?![A-Za-z0-9])"
        output = re.sub(pattern, f" {thai} ", output, flags=re.I)
    return re.sub(r"\s+", " ", output).strip()


def _has_thai(value: str) -> bool:
    return bool(_THAI_RE.search(value or ""))


def _direct_google_translate(text: str, attempts: int = 2) -> tuple[str, bool]:
    """HTTP fallback for environments where the deep-translator package fails."""
    last = text
    for attempt in range(attempts):
        try:
            response = requests.get(
                GOOGLE_TRANSLATE_ENDPOINT,
                params={"q": text},
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=GOOGLE_TRANSLATE_TIMEOUT,
            )
            response.raise_for_status()
            payload = response.json()
            segments = payload[0] if isinstance(payload, list) and payload else []
            translated = "".join(
                str(segment[0]) for segment in segments
                if isinstance(segment, list) and segment and segment[0]
            ).strip()
            if translated:
                last = translated
                if _has_thai(translated):
                    return translated, True
        except Exception:
            pass
        if attempt + 1 < attempts:
            time.sleep(0.5)
    return last, False


def _deep_translate_batch(texts: list[str]) -> list[tuple[str, bool]]:
    from deep_translator import GoogleTranslator
    translator = GoogleTranslator(source="en", target="th")
    if hasattr(translator, "translate_batch"):
        results = translator.translate_batch(texts)
    else:
        results = [translator.translate(text) for text in texts]
    output = []
    for source, result in zip(texts, results):
        value = str(result or "").strip()
        output.append((value, _has_thai(value) and value.lower() != source.lower()))
    return output


def translate_texts(texts: list[str]) -> list[str]:
    """Batch translate without an LLM; reuse cache and keep failures uncached."""
    if not texts:
        return []
    prepared = [_apply_glossary(text) for text in texts]
    translated: list[str | None] = [None] * len(prepared)
    unresolved: list[int] = []
    for index, original in enumerate(texts):
        cached = _TRANSLATION_CACHE.get(original)
        if cached:
            translated[index] = cached
        else:
            unresolved.append(index)

    # First try one batched deep-translator call for uncached headlines only.
    if unresolved:
        try:
            batch_results = _deep_translate_batch(
                [prepared[index] for index in unresolved]
            )
            for index, (value, success) in zip(unresolved, batch_results):
                if success:
                    translated[index] = value
        except Exception:
            pass

    # Fallback to the public Google endpoint one item at a time.
    for index in range(len(prepared)):
        if translated[index] is None:
            value, success = _direct_google_translate(prepared[index])
            if success:
                translated[index] = value
    for index, value in enumerate(translated):
        if value is None:
            translated[index] = prepared[index]
        elif _has_thai(value):
            _TRANSLATION_CACHE[texts[index]] = value
    return [str(value) for value in translated]


def translate_headline(headline: str) -> str:
    """Single-headline compatibility wrapper around the batch translator."""
    if not headline:
        return ""
    if headline in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[headline]
    return translate_texts([headline])[0]


def _clean_external_title(title: str, publisher: str | None = None) -> str:
    value = html.unescape(str(title or "")).strip()
    if publisher:
        value = re.sub(
            r"\s*[-–—|]\s*" + re.escape(str(publisher).strip()) + r"\s*$",
            "", value, flags=re.I,
        ).strip()
    # Google News often appends " - Publisher" even when source is not set.
    value = re.sub(r"\s+[-–—|]\s+[^\n]{2,80}$", "", value).strip()
    return value


def external_dedupe_key(title: str, publisher: str | None = None) -> str:
    return normalize_headline(_clean_external_title(title, publisher))




def translate_and_sort_news(rows: list[dict], now: datetime | None = None) -> list[dict]:
    """Filter 15-day window, dedupe, batch translate Thai, then sort newest first."""
    unique: list[dict] = []
    seen: set[str] = set()
    for row in filter_recent_external_news(rows, now=now):
        title = str(row.get("title") or "")
        key = external_dedupe_key(title, row.get("publisher"))
        if not key or key in seen:
            continue
        seen.add(key)
        item = dict(row)
        item["title_clean"] = _clean_external_title(title, row.get("publisher"))
        item["_published_at"] = _parse_published(row.get("published"))
        unique.append(item)
    translated = translate_texts([str(row.get("title_clean") or "") for row in unique])
    for item, thai in zip(unique, translated):
        item["title_th"] = thai
        if not _has_thai(thai):
            item["title_th"] = ""
    unique.sort(key=lambda item: item.get("_published_at"), reverse=True)
    for item in unique:
        item.pop("_published_at", None)
    return unique


def merge_external_news(
    yahoo: list[dict], google: list[dict], now: datetime | None = None
) -> list[dict]:
    """Merge both external feeds while retaining source labels."""
    merged = [{**item, "source": "Yahoo Finance"} for item in yahoo]
    merged += [{**item, "source": "Google News RSS"} for item in google]
    return translate_and_sort_news(merged, now=now)


def fetch_sec_8k_news(ticker: str, limit: int = 10,
                      translate: bool = True) -> list[dict]:
    """Latest 8-K filings with category, excerpt and Thai translation."""
    ticker = ticker.upper()
    try:
        _ensure_identity()
        filings = Company(ticker).get_filings(form="8-K")[:limit]
        rows = []
        summaries = []
        for filing in filings:
            items = getattr(filing, "items", None) or "N/A"
            category = map_8k_items_to_category(items)
            try:
                filing_text = filing.text()
            except Exception:
                filing_text = ""
            summary_en = extract_8k_summary(filing_text)
            summaries.append(summary_en)
            rows.append({
                "date": str(filing.filing_date or "")[:10],
                "accession": filing.accession_number,
                "items": items,
                "category": category,
                "summary_en": summary_en,
                "summary_th": "",
                "link": getattr(filing, "homepage_url", None)
                        or getattr(filing, "url", None),
                "form": "8-K",
            })
        if translate and rows:
            translated = translate_texts(summaries)
            for row, thai in zip(rows, translated):
                row["summary_th"] = thai if _has_thai(thai) else ""
        return rows
    except Exception:
        return []


def upgrade_yahoo_image_url(url: str) -> str:
    """Prefer the original/800px Yahoo image instead of a small proxy resize."""
    value = str(url or "").strip()
    if "/https://" in value:
        # Yahoo's proxy embeds the original URL after /https://.
        return "https://" + value.split("/https://", 1)[1]
    if "s.yimg.com" in value or "fit-in/" in value:
        value = re.sub(r"fit-in/\d+x\d+", "fit-in/800x800", value)
        value = re.sub(r"(?:resize|w|width)=\d+", lambda m: m.group(0).split("=")[0] + "=800", value)
    return value


def upgrade_google_image_url(url: str) -> str:
    """Turn googleusercontent/ggpht resize suffixes into =w800."""
    value = str(url or "").strip()
    if not any(host in value for host in ("googleusercontent.com", "ggpht.com")):
        return value
    if re.search(r"=(?:s\d+)?(?:-?w\d+)?(?:-h\d+)?(?:-[^/?#]+)?$", value):
        value = re.sub(r"=[^/?#]*$", "=w800", value)
    return value


def _google_image_width(url: str) -> int | None:
    match = re.search(r"[=_-]w(\d+)", str(url or ""))
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    return None


def _pick_image_url(resolutions) -> str | None:
    if not isinstance(resolutions, list):
        return None
    candidates = []
    for item in resolutions:
        if not isinstance(item, dict):
            continue
        url = item.get("url") or item.get("src")
        if not url:
            continue
        width = item.get("width") or 0
        try:
            width = int(width)
        except (TypeError, ValueError):
            width = 0
        tag = str(item.get("tag") or "").lower()
        candidates.append((width, tag, str(url)))
    if not candidates:
        return None
    originals = [item for item in candidates
                 if item[1] == "original" and (not item[0] or item[0] >= 250)]
    chosen = (originals or sorted(candidates, key=lambda item: item[0], reverse=True))[0]
    width, _tag, url = chosen
    if width and width < 250:
        return None
    return upgrade_yahoo_image_url(url)


@lru_cache(maxsize=512)
def fetch_og_image(url: str, timeout: float = 1.5) -> str | None:
    """Fetch og:image with a strict timeout; results are cached."""
    if not url:
        return None
    try:
        response = requests.get(
            url, timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()
        match = re.search(
            r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)',
            response.text, flags=re.I,
        )
        if not match:
            match = re.search(
                r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+property=["\']og:image',
                response.text, flags=re.I,
            )
        if not match:
            return None
        image = html.unescape(match.group(1))
        width_match = re.search(
            r'<meta[^>]+(?:property=["\']og:image:width["\'][^>]+content=["\'](\d+)|'
            r'content=["\'](\d+)["\'][^>]+property=["\']og:image:width)',
            response.text, flags=re.I,
        )
        if width_match:
            width = next((int(group) for group in width_match.groups() if group), 0)
            if width < 250:
                return None
        return image
    except Exception:
        return None


def clear_image_cache() -> None:
    fetch_og_image.cache_clear()


def _google_rss_image(item) -> str | None:
    raw = None
    for tag in ("content", "enclosure", "thumbnail"):
        node = item.find(f"{{http://search.yahoo.com/mrss/}}{tag}")
        if node is not None and node.get("url"):
            raw = node.get("url")
            break
    if raw is None:
        description = item.findtext("description") or ""
        match = re.search(r'<img[^>]+src=["\']([^"\']+)', description, flags=re.I)
        if match:
            raw = html.unescape(match.group(1))
    if raw is None:
        link = item.findtext("link") or ""
        raw = fetch_og_image(link) if link else None
    if not raw:
        return None
    width = _google_image_width(raw)
    if width is not None and width < 250:
        return None
    return upgrade_google_image_url(raw)


def _fetch_yahoo_news_raw(ticker: str, timeout: float = YAHOO_NEWS_TIMEOUT):
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(lambda: yf.Ticker(ticker).news or [])
    try:
        return future.result(timeout=timeout)
    except Exception:
        future.cancel()
        return []
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def fetch_yahoo_news(ticker: str, limit: int = 10,
                     now: datetime | None = None) -> list[dict]:
    """Normalize yfinance news (structure varies by yfinance release)."""
    ticker = ticker.upper()
    try:
        raw = _fetch_yahoo_news_raw(ticker)
    except Exception:
        return []
    rows = []
    for item in raw:
        content = item.get("content") if isinstance(item, dict) else {}
        content = content if isinstance(content, dict) else {}
        title = content.get("title") or (item.get("title") if isinstance(item, dict) else None)
        publisher = (
            (content.get("provider") or {}).get("displayName")
            if isinstance(content.get("provider"), dict)
            else item.get("publisher") if isinstance(item, dict) else None
        )
        published = content.get("pubDate") or (item.get("providerPublishTime")
                                               if isinstance(item, dict) else None)
        link = None
        for key in ("canonicalUrl", "clickThroughUrl"):
            candidate = content.get(key)
            if isinstance(candidate, dict):
                link = candidate.get("url")
            if link:
                break
        if not link and isinstance(item, dict):
            link = item.get("link")
        if not title:
            continue
        thumbnail = content.get("thumbnail") or item.get("thumbnail")
        image_url = _pick_image_url(
            (thumbnail or {}).get("resolutions") if isinstance(thumbnail, dict)
            else None
        )
        summary_raw = (
            content.get("summary") or content.get("description")
            or (item.get("summary") if isinstance(item, dict) else None)
            or (item.get("description") if isinstance(item, dict) else None)
            or ""
        )
        snippet = clean_external_snippet(str(summary_raw or ""), limit=260)
        rows.append({
            "title": html.unescape(str(title)),
            "publisher": publisher or "Yahoo Finance",
            "published": str(published or "N/A"),
            "link": link,
            "image_url": image_url,
            "source": "Yahoo Finance",
            "summary_en": snippet,
            "snippet": snippet,
        })
    return filter_recent_external_news(rows, now=now)[:limit]


def fetch_google_news(ticker: str, limit: int = 10,
                      now: datetime | None = None) -> list[dict]:
    """Fetch Google News RSS results and parse titles/sources/timestamps."""
    ticker = ticker.upper()
    url = (
        "https://news.google.com/rss/search?q="
        f"{quote(ticker + ' stock')}&hl=en-US&gl=US&ceid=US:en"
    )
    try:
        response = requests.get(
            url, timeout=GOOGLE_NEWS_TIMEOUT,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except Exception:
        return []
    rows = []
    for item in root.findall(".//item"):
        title = item.findtext("title") or ""
        link = item.findtext("link") or ""
        published = item.findtext("pubDate") or "N/A"
        source = item.findtext("source") or "Google News"
        if title:
            description = item.findtext("description") or ""
            snippet = clean_external_snippet(description, limit=260)
            rows.append({
                "title": html.unescape(title),
                "publisher": source,
                "published": published,
                "link": link,
                "image_url": _google_rss_image(item),
                "source": "Google News RSS",
                "summary_en": snippet,
                "snippet": snippet,
            })
    return filter_recent_external_news(rows, now=now)[:limit]


def fetch_external_news(ticker: str, limit: int = 10,
                        now: datetime | None = None) -> dict[str, list[dict]]:
    return {
        "yahoo": fetch_yahoo_news(ticker, limit, now=now),
        "google": fetch_google_news(ticker, limit, now=now),
    }
