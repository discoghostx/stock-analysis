#!/usr/bin/env python
"""News normalization/Thai headline tests; external calls are mocked."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import news_fetcher  # noqa: E402

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  {'PASS' if condition else 'FAIL'}  {label}")
    if not condition:
        failures.append(label)
        if detail:
            print(f"        {detail}")


def main() -> int:
    print("\n=== News fetcher tests ===")
    now = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)
    yahoo = [
        {"title": "Company announces buyback", "publisher": "Yahoo",
         "published": "2026-12-13T10:00:00Z", "link": "https://y/1"},
        {"title": "Company announces buyback", "publisher": "duplicate",
         "published": "2026-12-13T10:00:00Z", "link": "https://y/2"},
    ]
    google = [
        {"title": "Analyst upgrade after earnings beat", "publisher": "GN",
         "published": "Mon, 14 Dec 2026 09:00:00 GMT", "link": "https://g/1"},
    ]
    with patch.object(news_fetcher, "translate_texts",
                      side_effect=lambda texts: ["แปล: " + text for text in texts]):
        rows = news_fetcher.merge_external_news(yahoo, google, now=now)
    check("external news: dedupe + newest first",
      len(rows) == 2 and "upgrade" in rows[0]["title"].lower()
      and rows[0]["source"] == "Google News RSS",
      str([row["title"] for row in rows]))
    boundary = news_fetcher.filter_recent_external_news([
        {"title": "day15", "published": "2026-11-29T12:00:00Z"},
        {"title": "day16", "published": "2026-11-28T11:59:59Z"},
        {"title": "undated", "published": "N/A"},
    ], now=now)
    check("external news: 15-day window inclusive, day 16 purged",
          [row["title"] for row in boundary] == ["day15"],
          str([row["title"] for row in boundary]))
    key_a = news_fetcher.external_dedupe_key(
        "Company announces buyback - Yahoo Finance", "Yahoo Finance")
    key_b = news_fetcher.external_dedupe_key(
        "Company announces buyback", "Other Publisher")
    check("external news: dedupe ตัดชื่อสำนักข่าวท้ายประโยค",
          key_a == key_b, f"{key_a} != {key_b}")
    check("external news: Thai headline + original retained",
          all(row.get("title_th", "").startswith("แปล:") and row.get("title")
              for row in rows),
          str(rows))
    check("glossary: Earnings Beat / Buyback / Upgrade",
          "กำไรสูงกว่าคาด" in news_fetcher.FINANCIAL_GLOSSARY["earnings beat"]
          and "ซื้อหุ้นคืน" in news_fetcher.FINANCIAL_GLOSSARY["buyback"]
          and "ปรับเพิ่มคำแนะนำ" in news_fetcher.FINANCIAL_GLOSSARY["upgrade"])
    check("8-K: map Items → หมวดหมู่เหตุการณ์",
          news_fetcher.map_8k_items_to_category("2.02, 9.01") == "ประกาศผลประกอบการ"
          and news_fetcher.map_8k_items_to_category("1.01") == "สัญญาสำคัญทางธุรกิจ"
          and news_fetcher.map_8k_items_to_category("2.01") == "ซื้อขาย / ควบรวมกิจการ"
          and news_fetcher.map_8k_items_to_category("5.02") == "เปลี่ยนแปลงผู้บริหาร / กรรมการ"
          and news_fetcher.map_8k_items_to_category("5.07") == "มติที่ประชุมผู้ถือหุ้น"
          and news_fetcher.map_8k_items_to_category("9.99") == "รายงานเหตุการณ์สำคัญ (8-K)")
    summary = news_fetcher.extract_8k_summary(
        "UNITED STATES SECURITIES AND EXCHANGE COMMISSION "
        "Washington, D.C. 20549 FORM 8-K CURRENT REPORT "
        "Commission File Number 001-00001 Check the appropriate box "
        "Item 2.02 Results of Operations and Financial Condition "
        + "The company reported revenue growth. " * 30
    )
    check("8-K: strip boilerplate + cap ~350 chars",
          summary and "UNITED STATES" not in summary
          and "Commission File Number" not in summary
          and len(summary) <= 350, summary[:180])

    class FakeTicker:
        def __init__(self, ticker):
            self.news = [{
                "content": {
                    "title": "Company announces results",
                    "provider": {"displayName": "Yahoo Finance"},
                    "pubDate": "2026-12-13T10:00:00Z",
                    "summary": "<p>Yahoo <b>clean</b> summary</p>",
                    "canonicalUrl": {"url": "https://example.com/a"},
                    "thumbnail": {"resolutions": [
                        {"url": "https://example.com/small.jpg", "width": 200},
                        {"url": "https://example.com/mid.jpg", "width": 600},
                    ]},
                }
            }]

    with patch.object(news_fetcher.yf, "Ticker", FakeTicker):
        yahoo_rows = news_fetcher.fetch_yahoo_news("AVGO", limit=1, now=now)
    check("Yahoo image: เลือก thumbnail ขนาดกลาง",
          yahoo_rows and yahoo_rows[0].get("image_url")
          == "https://example.com/mid.jpg", str(yahoo_rows))
    check("Yahoo snippet: cleaned non-AI feed summary",
          yahoo_rows and yahoo_rows[0].get("summary_en")
          == "Yahoo clean summary", str(yahoo_rows))

    class NoImageTicker:
        def __init__(self, ticker):
            self.news = [
                {"content": {
                    "title": "Old Yahoo story", "provider": {"displayName": "Yahoo"},
                    "pubDate": "2026-01-01T10:00:00Z",
                    "canonicalUrl": {"url": "https://example.com/old"},
                }},
                {"content": {
                    "title": "No image", "provider": {"displayName": "Yahoo"},
                    "pubDate": "2026-12-13T10:00:00Z",
                    "canonicalUrl": {"url": "https://example.com/b"},
                }},
            ]

    with patch.object(news_fetcher.yf, "Ticker", NoImageTicker):
        no_image_rows = news_fetcher.fetch_yahoo_news("AVGO", limit=1, now=now)
    check("Yahoo image: ไม่มีรูป → None + purge item เกิน 15 วัน",
          no_image_rows and len(no_image_rows) == 1
          and no_image_rows[0].get("image_url") is None
          and no_image_rows[0].get("title") == "No image",
          str(no_image_rows))

    class FakeGoogleResponse:
        content = (
            b"<rss><channel>"
            b"<item><title>Old Google story</title><link>https://example.com/old</link>"
            b"<pubDate>Mon, 01 Jan 2026 10:00:00 GMT</pubDate>"
            b"<description>Old desc</description><source>GN</source></item>"
            b"<item><title>Recent Google story</title><link>https://example.com/new</link>"
            b"<pubDate>Sun, 13 Dec 2026 10:00:00 GMT</pubDate>"
            b"<description>&lt;p&gt;Google &lt;b&gt;summary&lt;/b&gt; text&lt;/p&gt;</description>"
            b"<source>GN</source></item>"
            b"</channel></rss>"
        )

        def raise_for_status(self):
            pass

    with patch.object(news_fetcher.requests, "get", return_value=FakeGoogleResponse()) as fake_get, \
         patch.object(news_fetcher, "_google_rss_image", return_value=None):
        google_rows = news_fetcher.fetch_google_news("AVGO", limit=10, now=now)
    check("Google snippet: cleaned description + purge item เกิน 15 วัน",
          len(google_rows) == 1
          and google_rows[0].get("title") == "Recent Google story"
          and google_rows[0].get("summary_en") == "Google summary text",
          str(google_rows))
    check("Google feed timeout: ใช้ per-feed timeout ที่กำหนด",
          fake_get.call_args is not None
          and fake_get.call_args.kwargs.get("timeout") == news_fetcher.GOOGLE_NEWS_TIMEOUT,
          str(fake_get.call_args))
    google_item = ET.fromstring(
        '<item xmlns:media="http://search.yahoo.com/mrss/">'
        '<media:content url="https://example.com/g.jpg" />'
        '<description></description></item>'
    )
    check("Google image: media:content",
          news_fetcher._google_rss_image(google_item)
          == "https://example.com/g.jpg")
    plain_item = ET.fromstring(
        '<item><description>&lt;img src="https://example.com/d.jpg"&gt;</description>'
        '</item>'
    )
    check("Google image: <img> ใน description",
          news_fetcher._google_rss_image(plain_item)
          == "https://example.com/d.jpg")
    check("Google image: upgrade =w800",
          news_fetcher.upgrade_google_image_url(
              "https://lh3.googleusercontent.com/abc=w100")
          == "https://lh3.googleusercontent.com/abc=w800")
    small_item = ET.fromstring(
        '<item xmlns:media="http://search.yahoo.com/mrss/">'
        '<media:content url="https://lh3.googleusercontent.com/abc=w100" />'
        '</item>'
    )
    check("Google image: width < 250 → None",
          news_fetcher._google_rss_image(small_item) is None)
    check("Yahoo image: proxy fit-in → 800",
          news_fetcher.upgrade_yahoo_image_url(
              "https://s.yimg.com/a/fit-in/300x200/photo.jpg")
          == "https://s.yimg.com/a/fit-in/800x800/photo.jpg")
    check("Yahoo image: เลือกกว้างสุด / original",
          news_fetcher._pick_image_url([
              {"url": "https://x/200.jpg", "width": 200},
              {"url": "https://x/1200.jpg", "width": 1200},
          ]) == "https://x/1200.jpg"
          and news_fetcher._pick_image_url([
              {"url": "https://x/200.jpg", "width": 200},
          ]) is None)

    unchanged = news_fetcher._apply_glossary(
        "Retail Raised Chipmaker AI remains a theme"
    )
    check("glossary: word boundary ไม่ทำ Retail/Raised/Chipmaker พัง",
          "ปัญญาประดิษฐ์" not in unchanged
          and "Retail" in unchanged and "Raised" in unchanged
          and "Chipmaker" in unchanged
          and "AI" in unchanged, unchanged)

    class FakeTranslator:
        def __init__(self, source="en", target="th"):
            pass

        def translate(self, text):
            return "แปลโดย GoogleTranslator: " + text

    with patch("deep_translator.GoogleTranslator", FakeTranslator):
        thai = news_fetcher.translate_headline("Earnings beat and buyback")
    check("translate: glossary + Translator fallback",
          "กำไรสูงกว่าคาด" in thai and "ซื้อหุ้นคืน" in thai
          and "GoogleTranslator" in thai, thai)

    news_fetcher.clear_translation_cache()
    with patch.object(news_fetcher, "_deep_translate_batch",
                      side_effect=RuntimeError("unavailable")), \
         patch.object(news_fetcher, "_direct_google_translate",
                      return_value=("English only", False)) as direct:
        first = news_fetcher.translate_headline("Retail shares traded")
        second = news_fetcher.translate_headline("Retail shares traded")
    check("translate: failure ไม่ถูกแคชและ retry ได้",
          direct.call_count == 2
          and not news_fetcher._TRANSLATION_CACHE
          and first == second, str(direct.call_count))
    news_fetcher.clear_translation_cache()
    with patch.object(news_fetcher, "_deep_translate_batch",
                      side_effect=lambda texts: [("แปลแคช: " + text, True) for text in texts]) as batch:
        first = news_fetcher.translate_texts(["Cached headline"])
        second = news_fetcher.translate_texts(["Cached headline"])
    check("translate: rerun ใช้ cache ไม่เรียก network ซ้ำ",
          batch.call_count == 1 and first == second and first[0].startswith("แปลแคช"),
          f"calls={batch.call_count} first={first} second={second}")
    news_fetcher.clear_translation_cache()

    print("\n=== RESULT ===")
    if failures:
        print(f"FAILED — {len(failures)} ปัญหา")
        return 1
    print("PASS — news fetcher tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
