"""Local-LLM product/segment descriptions from SEC annual filing narrative.

Queries the existing `revenue_segments` member names, detects a local
LM Studio / Ollama OpenAI-compatible server without blocking, asks the model
for strict JSON descriptions mapped to those exact categories, strips any
``<think>...</think>`` reasoning, and caches results in a local JSON file
(data/product_descriptions_cache.json) keyed by (ticker, accession_number).
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src import filing_text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "product_descriptions_cache.json"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "stock_analysis.db"

LMSTUDIO_DEFAULT_BASE_URL = "http://localhost:1234/v1"
OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434"
PREFERRED_LOCAL_MODELS = (
    "qwen/qwen3.5-9b",
    "google/gemma-4-12b-qat",
)
DETECT_TIMEOUT = 0.4
GENERATE_TIMEOUT = 120.0
DEFAULT_MAX_TOKENS = 2400
OFFLINE_MESSAGE = (
    "ไม่พบ LM Studio หรือ Ollama ที่กำลังทำงานในเครื่อง — "
    "กรุณาเปิด LM Studio (http://localhost:1234/v1) หรือ "
    "Ollama (http://localhost:11434) ก่อนกดสรุป"
)


def get_cache_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    env_path = os.environ.get("PRODUCT_DESCRIPTIONS_CACHE_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_CACHE_PATH


def cache_key(ticker: str, accession_number: str) -> str:
    return f"{str(ticker or '').strip().upper()}::{str(accession_number or '').strip()}"


def _db_path() -> Path:
    return Path(os.environ.get("STOCK_APP_DB_PATH", str(DEFAULT_DB_PATH)))


def _connect(conn: sqlite3.Connection | None = None) -> tuple[sqlite3.Connection, bool]:
    if conn is not None:
        return conn, False
    created = sqlite3.connect(_db_path())
    created.row_factory = sqlite3.Row
    return created, True


def get_revenue_segment_categories(
    ticker: str, conn: sqlite3.Connection | None = None
) -> dict[str, list[str]]:
    """Distinct Product/Service & Business Segment names from revenue_segments."""
    ticker = str(ticker or "").strip().upper()
    result: dict[str, list[str]] = {"PRODUCT_SERVICE": [], "SEGMENT": []}
    local_conn = None
    owns = False
    try:
        local_conn, owns = _connect(conn)
        rows = local_conn.execute(
            "SELECT dimension_type, segment_name, period_end, period_type, revenue"
            " FROM revenue_segments WHERE UPPER(ticker)=?"
            " AND dimension_type IN ('PRODUCT_SERVICE','SEGMENT')",
            (ticker,),
        ).fetchall()
        for dimension in ("PRODUCT_SERVICE", "SEGMENT"):
            dim_rows = [dict(row) for row in rows
                        if str(row["dimension_type"]).upper() == dimension]
            fy_rows = [row for row in dim_rows
                       if str(row.get("period_type") or "").upper() == "FY"]
            latest_period = max(
                (str(row.get("period_end") or "") for row in fy_rows),
                default="",
            )
            latest_values: dict[str, float | None] = {}
            all_names: list[str] = []
            for row in dim_rows:
                name = str(row.get("segment_name") or "").strip()
                if not name:
                    continue
                lowered = name.lower()
                if any(token in lowered for token in
                       ("total", "consolidat", "eliminat")):
                    continue
                if name not in all_names:
                    all_names.append(name)
                if latest_period and str(row.get("period_end") or "") == latest_period:
                    existing = latest_values.get(name)
                    value = row.get("revenue")
                    if value is not None and (existing is None or float(value) > existing):
                        latest_values[name] = float(value)
                    else:
                        latest_values.setdefault(name, None)
            ordered = sorted(
                all_names,
                key=lambda name: (
                    latest_values.get(name) is None,
                    -(latest_values.get(name) or 0.0),
                    name.lower(),
                ),
            )
            result[dimension] = ordered
    except Exception:
        pass
    finally:
        if owns and local_conn is not None:
            local_conn.close()
    return result


# ---------------------------------------------------------------------------
# Local LLM detection / model selection
# ---------------------------------------------------------------------------

def _normalize_base(base_url: str) -> str:
    return str(base_url or "").strip().rstrip("/")


def _models_urls(provider: str, base_url: str) -> list[str]:
    base = _normalize_base(base_url)
    if not base:
        return []
    if base.endswith("/v1"):
        return [f"{base}/models"]
    if provider == "ollama":
        return [f"{base}/v1/models", f"{base}/api/tags", f"{base}/models"]
    return [f"{base}/v1/models", f"{base}/models"]


def _extract_model_entries(payload: Any) -> list[dict]:
    entries: list[dict] = []
    if isinstance(payload, dict):
        raw_items = payload.get("data")
        if raw_items is None:
            raw_items = payload.get("models")
        if isinstance(raw_items, dict):
            raw_items = list(raw_items.values())
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raw_items = []
    for item in raw_items or []:
        if isinstance(item, str):
            entries.append({"id": item})
        elif isinstance(item, dict):
            model_id = (
                item.get("id") or item.get("name") or item.get("model")
            )
            if model_id:
                entry = dict(item)
                entry["id"] = str(model_id)
                entries.append(entry)
    return entries


def _model_size_gb(entry: dict) -> float | None:
    for key in ("size_gb", "sizeGB", "size_gigabytes", "vram_gb"):
        value = entry.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass
    for key in ("size", "size_bytes", "sizeBytes", "vram_bytes"):
        value = entry.get(key)
        if value is not None:
            try:
                return float(value) / (1024 ** 3)
            except (TypeError, ValueError):
                pass
    return None


def _is_heavy_model(entry: dict) -> bool:
    model_id = str(entry.get("id") or entry.get("name") or "")
    size_gb = _model_size_gb(entry)
    if size_gb is not None and size_gb > 30.0:
        return True
    # Parameter-count heuristic from model name (e.g. 70b, 32b, 235b).
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*b(?:[-_/]|$)", model_id.lower()):
        try:
            if float(match.group(1)) > 30.0:
                return True
        except ValueError:
            continue
    return False


def _entry_is_loaded(entry: dict) -> bool:
    if entry.get("loaded") is True or entry.get("is_loaded") is True:
        return True
    state = str(entry.get("state") or entry.get("status") or "").lower()
    if "loaded" in state or "ready" in state:
        return True
    # Ollama `/api/tags` lists installed models; running state may appear in
    # `details` or not at all. Do not penalize missing state.
    return False


def select_preferred_model(entries: list[dict]) -> dict | None:
    """Prefer qwen3.5-9b/gemma-4-12b-qat & non-heavy loaded models."""
    if not entries:
        return None

    def score(entry: dict):
        model_id = str(entry.get("id") or entry.get("name") or "").lower()
        preferred_rank = len(PREFERRED_LOCAL_MODELS) + 1
        for index, preferred in enumerate(PREFERRED_LOCAL_MODELS):
            if preferred.lower() in model_id or model_id == preferred.lower():
                preferred_rank = index
                break
        loaded_rank = 0 if _entry_is_loaded(entry) else 1
        heavy_rank = 1 if _is_heavy_model(entry) else 0
        size = _model_size_gb(entry)
        size_rank = size if size is not None else 0.0
        return (heavy_rank, preferred_rank, loaded_rank, size_rank, model_id)

    return sorted(entries, key=score)[0]


def _fetch_models(
    provider: str, base_url: str, timeout: float
) -> list[dict]:
    for url in _models_urls(provider, base_url):
        try:
            response = requests.get(url, timeout=timeout)
            if hasattr(response, "raise_for_status"):
                response.raise_for_status()
            payload = response.json()
            entries = _extract_model_entries(payload)
            if entries:
                return entries
        except Exception:
            continue
    return []


def detect_local_llm(timeout: float = DETECT_TIMEOUT) -> dict | None:
    """Return active local LLM server + preferred model, or None offline."""
    candidates = [
        ("lmstudio", os.environ.get("LMSTUDIO_BASE_URL") or LMSTUDIO_DEFAULT_BASE_URL),
        ("ollama", os.environ.get("OLLAMA_BASE_URL") or OLLAMA_DEFAULT_BASE_URL),
    ]
    # Preserve order but avoid duplicate base URLs.
    seen: set[str] = set()
    for provider, base_url in candidates:
        normalized = _normalize_base(base_url)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        entries = _fetch_models(provider, normalized, timeout)
        selected = select_preferred_model(entries)
        if selected is not None:
            return {
                "provider": provider,
                "base_url": normalized,
                "model": selected["id"],
                "models": [entry["id"] for entry in entries],
                "model_entries": entries,
            }
    return None


# ---------------------------------------------------------------------------
# Prompt / response parsing
# ---------------------------------------------------------------------------

def strip_think_tags(text: str | None) -> str:
    text = str(text or "")
    text = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", text,
                  flags=re.IGNORECASE | re.DOTALL)
    # Tolerate an unclosed leading think block.
    text = re.sub(r"<think\b[^>]*>.*", "", text,
                  flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"</?think\b[^>]*>", "", text, flags=re.IGNORECASE)
    return text.strip()


strip_think_blocks = strip_think_tags


def _clean_json_text(text: str) -> str:
    cleaned = strip_think_tags(text)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned.strip(),
                     flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start:end + 1]
    return cleaned.strip()


def build_product_summary_prompt(
    ticker: str,
    narrative_text: str,
    categories: dict[str, list[str]],
    form_type: str = "10-K / 20-F",
) -> str:
    category_json = json.dumps(categories, ensure_ascii=False, indent=2)
    return (
        "คุณเป็นนักวิเคราะห์หลักทรัพย์ที่สรุปคำอธิบายผลิตภัณฑ์จากข้อความรายงาน "
        f"{form_type} ของบริษัท {ticker} เท่านั้น\n"
        "กติกาเข้มงวด:\n"
        "1) ใช้ข้อเท็จจริงจากข้อความรายงานที่ให้มาเท่านั้น ห้ามแต่งชื่อผลิตภัณฑ์ "
        "หรือแต่งตัวเลขทางการเงินใด ๆ\n"
        "2) ต้องตอบเป็น JSON object ที่ key คือชื่อกลุ่ม/สายธุรกิจ/สินค้าตรงตาม "
        "รายการด้านล่างแบบตัวอักษรต่อตัวอักษรเท่านั้น\n"
        "3) แต่ละ key มีค่าเป็น list ของข้อความภาษาไทย 3–5 ข้อสั้น ๆ "
        "ระบุตระกูลผลิตภัณฑ์ ฮาร์ดแวร์/ชิป ซอฟต์แวร์ หรือบริการที่ระบุในรายงาน "
        "(qualitative เท่านั้น ไม่ต้องใส่ตัวเลขรายได้/กำไร)\n"
        "4) ห้ามมีข้อความอื่นนอก JSON และห้ามใช้ markdown code fence\n\n"
        f"รายการกลุ่มที่ต้องสรุป:\n{category_json}\n\n"
        f"ข้อความรายงาน (ตัดความยาวแล้ว):\n{narrative_text}\n"
    )


def parse_summary_json(
    raw_text: str, categories: dict[str, list[str]]
) -> dict[str, dict[str, list[str]]]:
    """Parse strict JSON output into {dimension: {exact_name: [bullets]}}."""
    cleaned = _clean_json_text(raw_text)
    try:
        parsed = json.loads(cleaned)
    except Exception:
        parsed = None
    if not isinstance(parsed, dict):
        return {}
    # Accept a nested {"PRODUCT_SERVICE": {...}, "SEGMENT": {...}} shape too.
    flat: dict[str, Any] = {}
    for value in parsed.values():
        if isinstance(value, dict):
            flat.update(value)
    flat.update({
        key: value for key, value in parsed.items()
        if isinstance(value, (list, str))
    })
    result: dict[str, dict[str, list[str]]] = {}
    for dimension, names in categories.items():
        dim_result: dict[str, list[str]] = {}
        for name in names or []:
            value = flat.get(name)
            if value is None and isinstance(parsed.get(dimension), dict):
                value = parsed[dimension].get(name)
            bullets: list[str] = []
            if isinstance(value, str):
                bullets = [value]
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, str):
                        bullet = item.strip().lstrip("-•* ").strip()
                        if bullet:
                            bullets.append(bullet)
                    elif isinstance(item, dict):
                        for key in ("bullet", "text", "description", "summary"):
                            if isinstance(item.get(key), str) and item[key].strip():
                                bullets.append(item[key].strip())
                                break
            if bullets:
                # 3–5 concise bullets; never fabricate missing content.
                dim_result[name] = bullets[:5]
        if dim_result:
            result[dimension] = dim_result
    return result


parse_llm_json = parse_summary_json
parse_product_summary_json = parse_summary_json


def _chat_completions_url(base_url: str) -> str:
    base = _normalize_base(base_url)
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    if base.rstrip("/").endswith(":11434"):
        return f"{base}/v1/chat/completions"
    return f"{base}/v1/chat/completions"


def call_local_llm(
    prompt: str,
    base_url: str,
    model: str,
    timeout: float = GENERATE_TIMEOUT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Call local OpenAI-compatible chat completions endpoint."""
    url = _chat_completions_url(base_url)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "ตอบเป็น JSON object ภาษาไทยเท่านั้น ตามรายการ key ที่ผู้ใช้ระบุ "
                    "และห้ามแต่งตัวเลขทางการเงิน"
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "stream": False,
    }
    response = requests.post(url, json=payload, timeout=timeout)
    if hasattr(response, "raise_for_status"):
        response.raise_for_status()
    data = response.json()
    if isinstance(data, dict):
        choices = data.get("choices") or []
        if choices:
            first = choices[0] or {}
            message = first.get("message") or {}
            content = message.get("content")
            if content is None:
                content = first.get("text")
            return str(content or "")
    return ""


# ---------------------------------------------------------------------------
# Persistent JSON cache
# ---------------------------------------------------------------------------

def load_cache(path: str | Path | None = None) -> dict:
    cache_file = get_cache_path(path)
    try:
        if not cache_file.exists():
            return {}
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def save_cache(payload: dict, path: str | Path | None = None) -> None:
    cache_file = get_cache_path(path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temp_file = cache_file.with_suffix(cache_file.suffix + ".tmp")
    temp_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(temp_file, cache_file)


def load_cached_summary(
    ticker: str, accession_number: str, path: str | Path | None = None
) -> dict | None:
    if not ticker or not accession_number:
        return None
    cache = load_cache(path)
    record = cache.get(cache_key(ticker, accession_number))
    if not isinstance(record, dict):
        record = next((
            value for value in cache.values()
            if isinstance(value, dict)
            and str(value.get("ticker") or "").upper() == str(ticker).strip().upper()
            and str(value.get("accession_number") or "") == str(accession_number).strip()
        ), None)
    return dict(record) if isinstance(record, dict) else None


def get_latest_cached_summary(
    ticker: str, path: str | Path | None = None
) -> dict | None:
    ticker = str(ticker or "").strip().upper()
    cache = load_cache(path)
    records = [
        record for record in cache.values()
        if isinstance(record, dict)
        and str(record.get("ticker") or "").upper() == ticker
    ]
    if not records:
        return None
    records.sort(key=lambda rec: (
        str(rec.get("filing_date") or ""),
        str(rec.get("accession_number") or ""),
    ))
    return dict(records[-1])


def save_cached_summary(
    ticker: str,
    accession_number: str,
    summaries: dict,
    *,
    filing_date: str | None = None,
    form_type: str | None = None,
    model: str | None = None,
    categories: dict | None = None,
    path: str | Path | None = None,
) -> dict:
    record = {
        "ticker": str(ticker or "").strip().upper(),
        "accession_number": str(accession_number or "").strip(),
        "filing_date": filing_date,
        "form_type": form_type or "10-K / 20-F",
        "model": model,
        "model_name": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "categories": categories or {},
        "summaries": summaries or {},
    }
    cache = load_cache(path)
    cache[cache_key(ticker, accession_number)] = record
    save_cache(cache, path)
    return record


get_cached_summary = load_cached_summary
save_summary = save_cached_summary


def summarize_filing_products(
    ticker: str,
    narrative_text: str,
    categories: dict[str, list[str]],
    *,
    accession_number: str,
    filing_date: str | None = None,
    form_type: str = "10-K",
    cache_path: str | Path | None = None,
    llm_info: dict | None = None,
    timeout: float = GENERATE_TIMEOUT,
) -> dict:
    """Summarize narrative with local LLM and persist JSON cache (no raise)."""
    ticker = str(ticker or "").strip().upper()
    if not narrative_text or not str(narrative_text).strip():
        return {"ok": False, "error": "empty_filing_text",
                "message": "ไม่สามารถดึงข้อความรายงานประจำปีได้"}
    info = llm_info if llm_info is not None else detect_local_llm()
    if not info:
        return {"ok": False, "error": "offline", "message": OFFLINE_MESSAGE}
    prompt = build_product_summary_prompt(
        ticker, str(narrative_text), categories, form_type=form_type
    )
    try:
        raw_response = call_local_llm(
            prompt, info.get("base_url", ""), info.get("model", ""),
            timeout=timeout,
        )
    except Exception as exc:
        return {
            "ok": False, "error": "llm_request_failed",
            "message": f"เรียก Local LLM ไม่สำเร็จ: {exc}",
        }
    cleaned_response = strip_think_tags(raw_response)
    summaries = parse_summary_json(cleaned_response, categories)
    if not summaries:
        return {
            "ok": False, "error": "invalid_summary_json",
            "message": "Local LLM ไม่ได้ตอบเป็น JSON ตามรูปแบบที่กำหนด",
            "raw_response": cleaned_response[:2000],
        }
    record = save_cached_summary(
        ticker, accession_number, summaries,
        filing_date=filing_date,
        form_type=form_type,
        model=info.get("model"),
        categories=categories,
        path=cache_path,
    )
    return {"ok": True, "record": record, "model": info.get("model")}


def generate_product_description(
    ticker: str,
    conn: sqlite3.Connection | None = None,
    cache_path: str | Path | None = None,
    filing: dict | None = None,
    llm_info: dict | None = None,
    timeout: float = GENERATE_TIMEOUT,
) -> dict:
    """Fetch latest annual filing, summarize and cache product descriptions."""
    ticker = str(ticker or "").strip().upper()
    categories = get_revenue_segment_categories(ticker, conn=conn)
    if not any(categories.values()):
        return {
            "ok": False, "error": "no_categories",
            "message": "ไม่พบรายชื่อ Product / Service หรือ Business Segments ในฐานข้อมูล",
        }
    try:
        filing_data = filing if filing is not None else filing_text.fetch_latest_annual_filing(
            ticker, conn=conn
        )
    except Exception as exc:
        return {
            "ok": False, "error": "filing_fetch_failed",
            "message": f"ไม่สามารถดึงรายงานประจำปีได้: {exc}",
        }
    return summarize_filing_products(
        ticker,
        filing_data.get("narrative_text") or filing_data.get("text") or "",
        categories,
        accession_number=str(filing_data.get("accession_number") or ""),
        filing_date=filing_data.get("filing_date"),
        form_type=filing_data.get("form_type") or "10-K",
        cache_path=cache_path,
        llm_info=llm_info,
        timeout=timeout,
    )


generate_and_cache_product_summary = generate_product_description
summarize_products = generate_product_description
