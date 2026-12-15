"""Headless local-LLM product/segment summaries from SEC annual filing text.

Queries the existing `revenue_segments` member names, starts LM Studio /
Ollama headless when needed (no GUI required), loads the preferred model at
9600 context / max GPU, asks for strict JSON mapped to exact category names,
strips ``<think>...</think>`` blocks, caches to
data/product_descriptions_cache.json keyed by (ticker, accession_number), and
always cleans up VRAM/RAM/process resources in ``finally``.
"""

from __future__ import annotations

import contextlib
import contextvars
import gc
import json
import os
import re
import sqlite3
import subprocess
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
LOCAL_MODEL_PRIMARY = "qwen/qwen3.5-9b"
LOCAL_MODEL_FALLBACK = "google/gemma-4-12b-qat"
PREFERRED_LOCAL_MODELS = (LOCAL_MODEL_PRIMARY, LOCAL_MODEL_FALLBACK)
LOCAL_CONTEXT_LENGTH = 9600
LOCAL_MAX_TOKENS = 2500
LOCAL_TEMPERATURE = 0.1
OLLAMA_NUM_GPU = 999
DEFAULT_MAX_TOKENS = LOCAL_MAX_TOKENS
DETECT_TIMEOUT = 0.4
GENERATE_TIMEOUT = 120.0
OFFLINE_MESSAGE = (
    "ไม่พบ LM Studio หรือ Ollama ที่กำลังทำงาน/ติดตั้งในเครื่อง — "
    "กรุณาติดตั้ง LM Studio CLI (lms) หรือ Ollama เพื่อสรุปด้วย Local AI "
    "(ข้อมูล SEC และหน้านี้ยังทำงานได้ตามปกติ)"
)

# Two-phase bulk refresh / micro-batched Local AI queue settings.
BULK_AI_BATCH_SIZE = 5
BATCH_SIZE = BULK_AI_BATCH_SIZE
BULK_AI_MAX_TOKENS = 2500
BULK_AI_CONTEXT_TOKENS = 12288
BULK_AI_NARRATIVE_MAX_CHARS = 24_000
BULK_AI_KEEP_ALIVE = "10m"
BULK_AI_UNLOAD_KEEP_ALIVE = 0
BULK_AI_INTER_BATCH_DELAY_SECONDS = 1.5
BATCH_PROGRESS_TEMPLATE = "[Batch {batch}/{total_batches} · Ticker {index}/{batch_count}: {ticker}]"
CATEGORY_CHUNK_SIZE = 20
ERROR_LOG_PATH = PROJECT_ROOT / "data" / "product_summary_errors.log"


def prefilter_annual_narrative(
    narrative_text: str,
    form_type: str = "10-K",
    max_chars: int = BULK_AI_NARRATIVE_MAX_CHARS,
) -> str:
    """Focus 10-K Item 1 / 20-F Item 4 business + segment sections, capped.

    Keeps only relevant business/segment material and enforces the ~6,500
    token (~24,000 chars) context budget for the Local AI queue.
    """
    raw = str(narrative_text or "").strip()
    if not raw:
        return ""
    form = str(form_type or "10-K").upper()
    limit = max(1000, int(max_chars or BULK_AI_NARRATIVE_MAX_CHARS))
    business = ""
    segment = ""
    try:
        business = filing_text.extract_business_section(raw, form)
    except Exception:
        business = ""
    try:
        segment = filing_text.extract_segment_footnote(raw)
    except Exception:
        segment = ""
    parts: list[str] = []
    if business and segment and segment.strip() and segment.strip() not in business:
        business_budget = max(1000, int(limit * 0.75))
        business_capped = filing_text.cap_narrative_text(
            business.strip(), business_budget
        )
        remaining = max(1000, limit - len(business_capped) - 2)
        segment_capped = filing_text.cap_narrative_text(
            segment.strip(), remaining
        )
        parts.extend([business_capped, segment_capped])
    elif business:
        parts.append(business.strip())
    elif segment and segment.strip():
        parts.append(segment.strip())
    if not parts:
        # Already-clean narrative without headings: strip risk/other sections.
        cleaned = raw
        if form.startswith("20-F"):
            cut_patterns = (
                r"(?is)\bitem\s*4\s*[aA]\b",
                r"(?is)\bitem\s*4\s*[bB]\b",
                r"(?is)\bitem\s*5\b",
            )
        else:
            cut_patterns = (
                r"(?is)\bitem\s*1\s*[aA]\b",
                r"(?is)\bitem\s*1\s*[bB]\b",
                r"(?is)\bitem\s*2\b",
            )
        cut_at = None
        for pattern in cut_patterns:
            mat = re.search(pattern, cleaned)
            if mat and (cut_at is None or mat.start() < cut_at):
                cut_at = mat.start()
        if cut_at is not None:
            cleaned = cleaned[:cut_at]
        parts = [cleaned.strip()]
    combined = "\n\n".join(part for part in parts if part)
    return filing_text.cap_narrative_text(combined, limit)


def format_batch_progress_label(
    batch: int, total_batches: int, index: int, batch_count: int, ticker: str
) -> str:
    return BATCH_PROGRESS_TEMPLATE.format(
        batch=int(batch), total_batches=int(total_batches),
        index=int(index), batch_count=int(batch_count),
        ticker=str(ticker or "").strip().upper(),
    )

PROGRESS_15 = "15% · กำลังดึงเนื้อหาจากรายงานประจำปี SEC (10-K / 20-F)..."
PROGRESS_40 = "40% · กำลังปลุก Local AI และโหลดโมเดลเข้า GPU..."
PROGRESS_70 = "70% · กำลังวิเคราะห์และสรุปรายละเอียดสินค้า..."
PROGRESS_75 = "75% · สลับใช้โมเดลสำรอง google/gemma-4-12b-qat..."
PROGRESS_90 = "90% · กำลังบันทึกแคชและเคลียร์หน่วยความจำ GPU/RAM..."
PROGRESS_100 = "100% · สรุปข้อมูลและเคลียร์ทรัพยากรเสร็จสมบูรณ์"


def get_error_log_path() -> Path:
    env_path = os.environ.get("PRODUCT_SUMMARY_ERROR_LOG_PATH")
    return Path(env_path) if env_path else Path(ERROR_LOG_PATH)


def log_product_summary_error(
    ticker: str,
    stage: str,
    reason: str | None = None,
    exc: Exception | None = None,
    accession_number: str | None = None,
) -> None:
    """Append a runtime product-summary failure as one JSON line (best-effort)."""
    try:
        path = get_error_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ticker": str(ticker or "").strip().upper(),
            "stage": str(stage or ""),
            "reason": str(reason or "").strip()
            or (f"{type(exc).__name__}: {exc}" if exc is not None else ""),
            "exception": (
                f"{type(exc).__name__}: {exc}" if exc is not None else ""
            ),
            "accession_number": str(accession_number or "").strip(),
        }
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _split_categories_for_chunks(
    categories: dict[str, list[str]],
    max_items: int = CATEGORY_CHUNK_SIZE,
) -> list[dict[str, list[str]]]:
    """Split categories into chunks of at most ``max_items`` entries."""
    limit = max(1, int(max_items or CATEGORY_CHUNK_SIZE))
    entries: list[tuple[str, str]] = []
    for dimension, names in (categories or {}).items():
        for name in names or []:
            text_name = str(name or "").strip()
            if text_name:
                entries.append((str(dimension), text_name))
    if not entries:
        return [{}]
    chunks: list[dict[str, list[str]]] = []
    current: dict[str, list[str]] = {}
    count = 0
    for dimension, name in entries:
        if count >= limit:
            chunks.append(current)
            current = {}
            count = 0
        current.setdefault(dimension, []).append(name)
        count += 1
    if current:
        chunks.append(current)
    return chunks


split_categories_for_chunks = _split_categories_for_chunks


def _emit_progress(progress_callback, percent: int, label: str) -> None:
    if progress_callback is None:
        return
    try:
        progress_callback(int(percent), label)
    except Exception:
        pass

_INGEST_SUMMARY_DEFERRED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ingest_summary_deferred", default=False
)


@contextlib.contextmanager
def defer_ingest_summaries():
    """Defer per-ticker auto summaries (used by Refresh All batch)."""
    token = _INGEST_SUMMARY_DEFERRED.set(True)
    try:
        yield
    finally:
        _INGEST_SUMMARY_DEFERRED.reset(token)


def ingest_summaries_deferred() -> bool:
    return bool(_INGEST_SUMMARY_DEFERRED.get())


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


_NON_OPERATING_CATEGORY_TOKENS = (
    "intercompany",
    "unallocated",
    "corporate",
    "eliminat",
    "intersegment",
    "reconcil",
    "consolidat",
    "reportable",
    "total",
    "adjustment",
    "discontinued",
    "duplicate",
)


def _is_non_operating_category_name(name: str) -> bool:
    lowered = re.sub(r"\s+", " ", str(name or "").strip()).lower()
    if not lowered:
        return True
    return any(token in lowered for token in _NON_OPERATING_CATEGORY_TOKENS)


def _filter_active_categories(names_with_revenue: list[tuple[str, float]]) -> list[str]:
    """Drop non-operating rows and combined totals of active segments."""
    active_names: list[str] = []
    active_lower: dict[str, str] = {}
    for name, _revenue in names_with_revenue:
        name = str(name or "").strip()
        if not name or _is_non_operating_category_name(name):
            continue
        lowered = re.sub(r"\s+", " ", name).lower()
        if name not in active_names:
            active_names.append(name)
        active_lower[name] = lowered
    combined_exclusions: set[str] = set()
    for name in active_names:
        lowered = active_lower[name]
        if " and " not in f" {lowered} ":
            continue
        components = [
            other for other in active_names
            if other != name and active_lower[other] and active_lower[other] in lowered
        ]
        if len(components) >= 2:
            combined_exclusions.add(name)
    return [name for name in active_names if name not in combined_exclusions]


def get_revenue_segment_categories(
    ticker: str, conn: sqlite3.Connection | None = None
) -> dict[str, list[str]]:
    """Active latest-FY Product/Service & Business Segment categories only.

    Excludes non-operating/elimination/intercompany/unallocated rows, combined
    total rows (e.g. "A and B"), and stale historical sub-segments that have
    zero/no revenue in the latest fiscal year.
    """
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
        dict_rows = [dict(row) for row in rows]
        for dimension in ("PRODUCT_SERVICE", "SEGMENT"):
            dim_rows = [
                row for row in dict_rows
                if str(row.get("dimension_type") or "").upper() == dimension
                and str(row.get("period_type") or "").upper() == "FY"
            ]
            if not dim_rows:
                continue
            latest_period = max(
                str(row.get("period_end") or "") for row in dim_rows
            )
            latest_rows = [
                row for row in dim_rows
                if str(row.get("period_end") or "") == latest_period
            ]
            positive_by_name: dict[str, float] = {}
            for row in latest_rows:
                name = str(row.get("segment_name") or "").strip()
                if not name or _is_non_operating_category_name(name):
                    continue
                try:
                    revenue = float(row.get("revenue")) if row.get("revenue") is not None else None
                except (TypeError, ValueError):
                    revenue = None
                if revenue is None or revenue <= 0:
                    continue
                existing = positive_by_name.get(name)
                if existing is None or revenue > existing:
                    positive_by_name[name] = revenue
            candidates = list(positive_by_name.items())
            active_names = _filter_active_categories(candidates)
            active_names.sort(key=lambda name: (
                -positive_by_name.get(name, 0.0), name.lower()
            ))
            result[dimension] = active_names
    except Exception:
        pass
    finally:
        if owns and local_conn is not None:
            local_conn.close()
    return result


def _extract_segment_names_from_business_text(text: str) -> list[str]:
    """Heuristic segment names from Item 1 narrative for financial/BDC 10-Ks."""
    value = str(text or "")
    if not value:
        return []
    scope = ""
    match = re.search(
        r"(?is)(?:reportable\s+business\s+segments?|business\s+segments?|"
        r"operating\s+segments?|reportable\s+segments?)(.{0,1200})",
        value,
    )
    if match:
        scope = match.group(1)
    else:
        # Only look for acronym-style segments when narrative actually mentions
        # business/operating segments (avoid "initial public offering (“IPO”)").
        return []
    names: list[str] = []
    ignored_acronyms = {
        "IPO", "BDC", "SEC", "LLC", "LP", "LTD", "INC", "NA", "N.A.",
        "RPO", "GAAP", "ASU", "FASB", "ETF", "SPV", "GP", "LP", "REIT",
        "CEO", "CFO", "COO", "CODM",
    }
    # Match patterns like: Consumer & Community Banking (“CCB”)
    acronym_pattern = re.compile(
        r"([A-Z][A-Za-z0-9&/.,'’\-]*(?:\s+[A-Za-z0-9&/.,'’\-]+){0,8})"
        r"\s*\(\s*[\"“”']([A-Z][A-Z0-9]{1,8})[\"“”']\s*\)",
        re.UNICODE,
    )
    for item in acronym_pattern.finditer(scope):
        acronym = str(item.group(2) or "").strip().upper()
        if acronym in ignored_acronyms:
            continue
        raw_name = str(item.group(1) or "").strip()
        for separator in (",", ";", "–", "—", ":", " - "):
            if separator in raw_name:
                raw_name = raw_name.split(separator)[-1].strip()
        raw_name = re.sub(r"\s+", " ", raw_name).strip(" ,;:-–—")
        if (
            raw_name
            and not re.match(r"^\d", raw_name)
            and raw_name.lower() not in {name.lower() for name in names}
            and len(raw_name.split()) <= 8
        ):
            names.append(raw_name)
    if re.search(r"(?i)\bCorporate\b", scope):
        if "corporate" not in {name.lower() for name in names}:
            names.append("Corporate")
    if names:
        return names[:8]
    # Plain list pattern: "... segments: Consumer, Commercial and Wealth."
    list_match = re.search(
        r"(?is)(?:segments?|lines\s+of\s+business)\s*[:\-–—]\s*"
        r"([A-Z][^.]{2,300})\.",
        scope,
    )
    if list_match:
        raw_list = list_match.group(1)
        parts = re.split(r"\s*(?:,|;|\band\b)\s*", raw_list)
        for part in parts:
            name = part.strip(" .;:–—-")
            if name and len(name.split()) <= 8 and not _is_non_operating_category_name(name):
                if name.lower() not in {existing.lower() for existing in names}:
                    names.append(name)
    return names[:8]


def resolve_summary_categories(
    ticker: str,
    conn: sqlite3.Connection | None = None,
    filing_data: dict | None = None,
) -> dict[str, list[str]]:
    """Return DB categories, with 10-K Item 1 fallback for banks/BDCs."""
    categories = get_revenue_segment_categories(ticker, conn=conn)
    if any(categories.values()):
        return categories
    narrative = ""
    if isinstance(filing_data, dict):
        narrative = str(
            filing_data.get("narrative_text")
            or filing_data.get("text")
            or ""
        )
    segments = _extract_segment_names_from_business_text(narrative)
    fallback: dict[str, list[str]] = {"PRODUCT_SERVICE": [], "SEGMENT": []}
    if segments:
        fallback["SEGMENT"] = segments
    else:
        lower = narrative.lower()
        if "business development company" in lower or " bdc" in lower:
            fallback["PRODUCT_SERVICE"] = ["Investment Products and Services"]
        else:
            fallback["PRODUCT_SERVICE"] = ["Products and Services"]
    return fallback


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


def _http_json(url: str, timeout: float) -> Any:
    try:
        response = requests.get(url, timeout=timeout)
        if hasattr(response, "raise_for_status"):
            response.raise_for_status()
        return response.json()
    except Exception:
        return None


def _probe_models(provider: str, base_url: str, timeout: float) -> tuple[bool, list[dict]]:
    """Return (server_http_reachable, model_entries)."""
    for url in _models_urls(provider, base_url):
        payload = _http_json(url, timeout)
        if payload is not None:
            entries = _extract_model_entries(payload)
            return True, entries
    return False, []


def detect_local_llm(timeout: float = DETECT_TIMEOUT) -> dict | None:
    """Return active local LLM server + preferred model, or None offline."""
    candidates = [
        ("lmstudio", os.environ.get("LMSTUDIO_BASE_URL") or LMSTUDIO_DEFAULT_BASE_URL),
        ("ollama", os.environ.get("OLLAMA_BASE_URL") or OLLAMA_DEFAULT_BASE_URL),
    ]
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
# Headless lifecycle & guaranteed cleanup
# ---------------------------------------------------------------------------

def _no_window_flags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0) or 0)


def _run_process(args: list[str], timeout: float = 30.0):
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": timeout,
        "creationflags": _no_window_flags(),
    }
    try:
        return subprocess.run(args, **kwargs)
    except TypeError:
        kwargs.pop("creationflags", None)
        return subprocess.run(args, **kwargs)


def _run_lms(command_args: list[str], timeout: float = 30.0) -> bool:
    """Run `lms ...` silently; False on missing CLI/error/timeout."""
    args = ["lms", *command_args]
    try:
        result = _run_process(args, timeout=timeout)
        return getattr(result, "returncode", 0) == 0
    except Exception:
        return False


def _popen_headless(args: list[str], timeout: float = 20.0):
    kwargs: dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "creationflags": _no_window_flags(),
    }
    try:
        return subprocess.Popen(args, **kwargs)
    except TypeError:
        kwargs.pop("creationflags", None)
        return subprocess.Popen(args, **kwargs)


def _candidate_models(available_ids: list[str], preferred_model: str | None = None) -> list[str]:
    available = [str(model) for model in available_ids if model]
    available_lower = {model.lower(): model for model in available}
    candidates: list[str] = []

    def _add(model: str | None) -> None:
        if model and model not in candidates:
            candidates.append(model)

    if preferred_model:
        _add(preferred_model)
    for preferred in PREFERRED_LOCAL_MODELS:
        if not available:
            _add(preferred)
        elif preferred.lower() in available_lower:
            _add(available_lower[preferred.lower()])
    for model in available:
        _add(model)
    if not candidates:
        for preferred in PREFERRED_LOCAL_MODELS:
            _add(preferred)
    return candidates


def _prepare_headless_session(
    preferred_model: str | None = None,
    timeout: float = DETECT_TIMEOUT,
    context_length: int | None = None,
) -> dict:
    """Start headless LM Studio (or Ollama) and load preferred model.

    Returns a session dict; never raises. Callers MUST pass it to
    ``_cleanup_headless_session`` in a finally block.
    """
    effective_context = int(context_length or LOCAL_CONTEXT_LENGTH)
    lm_base = _normalize_base(
        os.environ.get("LMSTUDIO_BASE_URL") or LMSTUDIO_DEFAULT_BASE_URL
    )
    ollama_base = _normalize_base(
        os.environ.get("OLLAMA_BASE_URL") or OLLAMA_DEFAULT_BASE_URL
    )
    session: dict[str, Any] = {
        "provider": "lmstudio",
        "base_url": lm_base,
        "ollama_base_url": ollama_base,
        "model": None,
        "max_tokens": LOCAL_MAX_TOKENS,
        "temperature": LOCAL_TEMPERATURE,
        "context_length": effective_context,
        "started_by_app": False,
        "lms_started_by_app": False,
        "lms_attempted": True,
        "lms_available": True,
        "ollama_started": False,
        "ollama_process": None,
        "ready": False,
        "started_commands": [],
    }
    try:
        reachable, entries = _probe_models("lmstudio", lm_base, timeout)
        available = [entry["id"] for entry in entries]
        candidates = _candidate_models(available, preferred_model)
        if reachable and available:
            # Server already running with loaded models: use preferred model
            # directly (do not start/load); cleanup still unloads in finally.
            session.update({
                "provider": "lmstudio",
                "base_url": lm_base,
                "model": candidates[0] if candidates else available[0],
                "lms_available": False,
                "ready": True,
            })
            return session
        if not reachable:
            if _run_lms(["server", "start"], timeout=30.0):
                session["lms_started_by_app"] = True
                session["started_by_app"] = True
                session["started_commands"].append(["lms", "server", "start"])
            else:
                session["lms_available"] = False
        loaded_model = None
        if session["lms_available"]:
            for model in candidates:
                if _run_lms([
                    "load", model, "--gpu", "max",
                    "--context-length", str(effective_context), "-y",
                ], timeout=120.0):
                    loaded_model = model
                    session["started_commands"].append([
                        "lms", "load", model, "--gpu", "max",
                        "--context-length", str(effective_context), "-y",
                    ])
                    break
        if loaded_model:
            session.update({
                "provider": "lmstudio",
                "base_url": lm_base,
                "model": loaded_model,
                "ready": True,
            })
            return session

        # Fallback: headless Ollama server.
        ollama_reachable, ollama_entries = _probe_models(
            "ollama", ollama_base, timeout
        )
        if not ollama_reachable:
            try:
                process = _popen_headless(["ollama", "serve"])
                session["ollama_process"] = process
                session["ollama_started"] = True
                session["started_by_app"] = True
                session["started_commands"].append(["ollama", "serve"])
                # Brief wait for the local endpoint (non-blocking on failure).
                for _ in range(4):
                    time.sleep(0.15)
                    ollama_reachable, ollama_entries = _probe_models(
                        "ollama", ollama_base, timeout
                    )
                    if ollama_reachable:
                        break
            except Exception:
                ollama_reachable = False
                ollama_entries = []
        if not ollama_entries and ollama_reachable:
            ollama_entries = _fetch_models("ollama", ollama_base, timeout)
        if ollama_reachable:
            ollama_available = [entry["id"] for entry in ollama_entries]
            ollama_candidates = _candidate_models(ollama_available, preferred_model)
            session.update({
                "provider": "ollama",
                "base_url": ollama_base,
                "model": ollama_candidates[0],
                "ready": True,
            })
        return session
    except Exception:
        return session


def ensure_local_llm_awake(
    preferred_model: str | None = None,
    timeout: float = DETECT_TIMEOUT,
    context_length: int | None = None,
) -> dict:
    """Auto-wake/launch Local LLM using the single-ticker headless helper.

    Reuses ``_prepare_headless_session`` so LM Studio / Bionic or Ollama is
    started/loaded exactly like the single-ticker product-summary flow.
    Never raises; returns a session dict (``ready=False`` when offline).
    """
    try:
        return _prepare_headless_session(
            preferred_model=preferred_model, timeout=timeout,
            context_length=context_length,
        )
    except Exception as exc:
        return {"ready": False, "error": str(exc)}


wake_local_llm = ensure_local_llm_awake


def _unload_ollama_model(base_url: str, model: str | None) -> None:
    base = _normalize_base(base_url)
    if not base:
        return
    endpoints = [f"{base}/api/generate"]
    if base.endswith("/v1"):
        root = base[:-3]
        endpoints = [f"{root}/api/generate", f"{base}/generate"]
    for url in endpoints:
        try:
            requests.post(url, json={"model": model or "", "keep_alive": 0},
                          timeout=2.0)
            return
        except Exception:
            continue


def _cleanup_headless_session(session: dict | None) -> None:
    """Always unload models/stop app-started server and collect GC."""
    session = session or {}
    if isinstance(session, dict) and session.get("_cleanup_done"):
        return
    if isinstance(session, dict):
        session["_cleanup_done"] = True
    try:
        if session.get("lms_attempted"):
            try:
                _run_lms(["unload", "--all"], timeout=30.0)
            except Exception:
                pass
            if session.get("lms_started_by_app"):
                try:
                    _run_lms(["server", "stop"], timeout=30.0)
                except Exception:
                    pass
        if session.get("provider") == "ollama" or session.get("ollama_started"):
            try:
                _unload_ollama_model(
                    session.get("base_url") or session.get("ollama_base_url") or "",
                    session.get("model"),
                )
            except Exception:
                pass
            process = session.get("ollama_process")
            if session.get("ollama_started") and process is not None:
                try:
                    process.terminate()
                    if hasattr(process, "wait"):
                        process.wait(timeout=3.0)
                except Exception:
                    try:
                        process.kill()
                    except Exception:
                        pass
    finally:
        try:
            gc.collect()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Prompt / response schema / parsing
# ---------------------------------------------------------------------------

def build_product_summary_response_format(
    categories: dict[str, list[str]],
) -> dict:
    """Strict grammar-level JSON schema for exact category -> string bullets."""
    properties: dict[str, dict] = {}
    for names in (categories or {}).values():
        for name in names or []:
            exact_name = str(name)
            if exact_name and exact_name not in properties:
                properties[exact_name] = {
                    "type": "array",
                    "items": {"type": "string"},
                }
    properties["backlog_rpo_note"] = {"type": "string"}
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties.keys()),
        "additionalProperties": False,
    }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "product_summary",
            "strict": True,
            "schema": schema,
        },
    }


def _append_no_think(prompt: str, model: str | None) -> str:
    """Disable Qwen reasoning overhead with /no_think for Qwen models."""
    text = str(prompt or "")
    if "qwen" in str(model or "").lower() and "/no_think" not in text:
        return text.rstrip() + "\n/no_think"
    return text




def strip_think_tags(text: str | None) -> str:
    """Strip closed AND unclosed <think> blocks while preserving JSON."""
    value = str(text or "")
    value = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", value,
                   flags=re.IGNORECASE | re.DOTALL)
    # Handle an unclosed <think> prefix: drop reasoning before JSON if present.
    unclosed = re.search(r"<think\b[^>]*>", value, flags=re.IGNORECASE)
    if unclosed:
        tail = value[unclosed.end():]
        brace = tail.find("{")
        if brace != -1:
            value = value[:unclosed.start()] + tail[brace:]
        else:
            value = value[:unclosed.start()]
    value = re.sub(r"</?think\b[^>]*>", "", value, flags=re.IGNORECASE)
    return value.strip()


def _extract_outermost_json_object(text: str) -> str:
    """Balanced-brace scan for the outermost JSON object."""
    value = str(text or "")
    start = value.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(value)):
            char = value[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return value[start:index + 1]
        start = value.find("{", start + 1)
    return ""


strip_think_blocks = strip_think_tags


def _clean_json_text(text: str) -> str:
    cleaned = strip_think_tags(text)
    # Strip Markdown code fences wherever they wrap the JSON.
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.strip()
    extracted = _extract_outermost_json_object(cleaned)
    return extracted.strip() if extracted else cleaned


_WRAPPER_KEYS = frozenset({
    "segments", "segment", "products", "product", "data", "result",
    "results", "output", "summaries", "summary", "descriptions",
    "response", "categories", "groups",
})


def _norm_summary_key(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _unwrap_single_wrapper(parsed: Any, expected_names: list[str]) -> Any:
    """Unwrap nested wrapper dicts like {"segments": {...}} / {"data": {...}}."""
    expected_norm = {_norm_summary_key(name) for name in expected_names}
    current = parsed
    for _ in range(5):
        if not isinstance(current, dict) or not current:
            return current
        normalized_keys = {_norm_summary_key(key): key for key in current}
        if expected_norm & set(normalized_keys):
            return current
        wrapper_dicts = [
            value for key, value in current.items()
            if _norm_summary_key(key) in _WRAPPER_KEYS and isinstance(value, dict)
        ]
        if wrapper_dicts:
            if len(wrapper_dicts) == 1 and len(current) == 1:
                current = wrapper_dicts[0]
            else:
                merged: dict = {}
                for wrapper in wrapper_dicts:
                    merged.update(wrapper)
                current = merged
            continue
        if len(current) == 1:
            only_value = next(iter(current.values()))
            if isinstance(only_value, dict):
                current = only_value
                continue
        return current
    return current


def _collect_summary_flat_map(parsed: dict) -> dict[str, Any]:
    """Flatten category leaves from flat or dimension-nested parsed JSON."""
    flat: dict[str, Any] = {}

    def visit(node: Any) -> None:
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            normalized = _norm_summary_key(key)
            if isinstance(value, dict):
                visit(value)
            elif isinstance(value, (list, str)):
                if normalized and normalized not in flat:
                    flat[normalized] = value

    visit(parsed)
    return flat


def _parse_tagged_sections(
    raw_text: str, categories: dict[str, list[str]]
) -> dict[str, dict[str, list[str]]]:
    """Fallback parser for Markdown headings + '- bullet' lines."""
    cleaned = strip_think_tags(raw_text)
    cleaned = re.sub(r"```(?:json|markdown|md)?", "", cleaned,
                     flags=re.IGNORECASE)
    expected_map: dict[str, str] = {}
    for names in (categories or {}).values():
        for name in names or []:
            exact = str(name)
            if exact.strip():
                expected_map[_norm_summary_key(exact)] = exact
    collected: dict[str, list[str]] = {}
    current: str | None = None
    heading_re = re.compile(r"^\s{0,3}#{1,6}\s*(.+?)\s*$")
    bold_heading_re = re.compile(r"^\s*\*\*(.+?)\*\*\s*:?\s*$")
    bullet_re = re.compile(r"^\s*(?:[-*•–—]|\d+[.)])\s+(.+?)\s*$")
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading = None
        match = heading_re.match(line)
        if match:
            heading = match.group(1).strip().strip("*:").strip()
        else:
            match = bold_heading_re.match(line)
            if match:
                heading = match.group(1).strip().strip(":").strip()
        if heading is None:
            # Accept an unadorned exact category heading line as well.
            normalized_line = _norm_summary_key(line.rstrip(":"))
            if normalized_line in expected_map:
                heading = line.rstrip(":").strip()
        if heading is not None:
            normalized_heading = _norm_summary_key(heading)
            current = expected_map.get(normalized_heading)
            if current is not None:
                collected.setdefault(current, [])
            continue
        if current is None:
            continue
        bullet_match = bullet_re.match(line)
        if bullet_match:
            bullet = bullet_match.group(1).strip().strip("*").strip()
            if bullet:
                collected.setdefault(current, []).append(bullet)
    result: dict[str, dict[str, list[str]]] = {}
    if not collected:
        return result
    for dimension, names in (categories or {}).items():
        dim_result: dict[str, list[str]] = {}
        for name in names or []:
            exact = str(name)
            bullets = collected.get(exact) or []
            if bullets:
                dim_result[exact] = [
                    item.strip().lstrip("-•* ").strip()
                    for item in bullets if item and item.strip()
                ][:5]
        if dim_result:
            result[dimension] = dim_result
    return result


def _parse_partial_summary_json(
    raw_text: str, categories: dict[str, list[str]],
) -> dict[str, dict[str, list[str]]]:
    """Salvage complete category entries from truncated/near-valid JSON."""
    text_value = strip_think_tags(raw_text or "")
    text_value = re.sub(r"```(?:json|markdown|md)?", "", text_value,
                        flags=re.IGNORECASE)
    decoder = json.JSONDecoder()
    flat: dict[str, Any] = {}

    def _scan_value_end(start: int) -> int | None:
        if start >= len(text_value):
            return None
        opener = text_value[start]
        if opener == '"':
            index = start + 1
            escaped = False
            while index < len(text_value):
                ch = text_value[index]
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    return index + 1
                index += 1
            return None
        if opener in "[{":
            closer = "]" if opener == "[" else "}"
            depth = 0
            in_string = False
            escaped = False
            index = start
            while index < len(text_value):
                ch = text_value[index]
                if in_string:
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == '"':
                        in_string = False
                    index += 1
                    continue
                if ch == '"':
                    in_string = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        return index + 1
                index += 1
            return None
        return None

    for match in re.finditer(r'"((?:\\.|[^"\\])+)"\s*:', text_value):
        try:
            key = json.loads('"' + match.group(1) + '"')
        except Exception:
            key = match.group(1)
        index = match.end()
        while index < len(text_value) and text_value[index].isspace():
            index += 1
        end = _scan_value_end(index)
        if end is None:
            continue
        raw_val = text_value[index:end]
        if not raw_val.startswith(("[", '"')):
            continue
        try:
            value = json.loads(raw_val)
        except Exception:
            continue
        normalized = _norm_summary_key(key)
        if normalized and normalized not in flat:
            flat[normalized] = value
    if not flat:
        return {}
    result: dict[str, dict[str, list[str]]] = {}
    for dimension, names in (categories or {}).items():
        dim_result: dict[str, list[str]] = {}
        for name in names or []:
            exact = str(name)
            value = flat.get(_norm_summary_key(exact))
            bullets: list[str] = []
            if isinstance(value, str):
                bullet = value.strip().lstrip("-•* ").strip()
                if bullet:
                    bullets = [bullet]
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, str) and item.strip():
                        bullets.append(item.strip().lstrip("-•* ").strip())
            if bullets:
                dim_result[exact] = bullets[:5]
        if dim_result:
            result[dimension] = dim_result
    return result


def parse_summary_json(
    raw_text: str, categories: dict[str, list[str]]
) -> dict[str, dict[str, list[str]]]:
    """Parse strict/lenient JSON or Markdown tagged headings into categories."""
    expected_names = [
        str(name) for names in (categories or {}).values()
        for name in (names or []) if str(name).strip()
    ]
    cleaned = _clean_json_text(raw_text)
    parsed = None
    if cleaned:
        candidates = [cleaned]
        # Repair common trailing commas before closing braces/brackets.
        repaired = re.sub(r",(\s*[}\]])", r"\1", cleaned)
        if repaired != cleaned:
            candidates.append(repaired)
        for candidate in candidates:
            try:
                value = json.loads(candidate)
            except Exception:
                continue
            if isinstance(value, dict):
                parsed = value
                break
    if isinstance(parsed, dict):
        parsed = _unwrap_single_wrapper(parsed, expected_names)
    if isinstance(parsed, dict):
        flat = _collect_summary_flat_map(parsed)
        # Also support explicit dimension-nested output directly.
        for dimension, names in (categories or {}).items():
            dim_value = parsed.get(dimension)
            if isinstance(dim_value, dict):
                for key, value in dim_value.items():
                    normalized = _norm_summary_key(key)
                    if normalized not in flat and isinstance(value, (list, str)):
                        flat[normalized] = value
        result: dict[str, dict[str, list[str]]] = {}
        for dimension, names in (categories or {}).items():
            dim_result: dict[str, list[str]] = {}
            for name in names or []:
                exact_name = str(name)
                value = flat.get(_norm_summary_key(exact_name))
                if value is None:
                    value = parsed.get(exact_name)
                bullets: list[str] = []
                if isinstance(value, str):
                    bullet = value.strip().lstrip("-•* ").strip()
                    if bullet:
                        bullets = [bullet]
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, str):
                            bullet = item.strip().lstrip("-•* ").strip()
                            if bullet:
                                bullets.append(bullet)
                        elif isinstance(item, dict):
                            for key in ("bullet", "text", "description", "summary"):
                                if isinstance(item.get(key), str) and item[key].strip():
                                    bullets.append(
                                        item[key].strip().lstrip("-•* ").strip()
                                    )
                                    break
                if bullets:
                    dim_result[exact_name] = bullets[:5]
            if dim_result:
                result[dimension] = dim_result
        if result:
            return result
    # Dual-format fallback: Markdown '### Category' + '- bullet' sections.
    tagged = _parse_tagged_sections(raw_text, categories)
    if tagged:
        return tagged
    # Last-resort salvage for truncated/malformed JSON from Local AI.
    return _parse_partial_summary_json(raw_text, categories)


_parse_summary_json = parse_summary_json
def _note_key_norm(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key or "").lower())


_NOTE_KEY_ALIASES = {
    "backlogrponote", "backlogrposummary", "backlognote", "rponote",
    "backlogrpo", "backlogrponote_th", "backlogrpofallback",
}


def extract_backlog_rpo_note(raw_text: str | None) -> str:
    """Extract backlog_rpo_note string from JSON or tagged response."""
    cleaned = _clean_json_text(raw_text or "")
    parsed = None
    if cleaned:
        candidates = [cleaned, re.sub(r",(\s*[}\]])", r"\1", cleaned)]
        for candidate in candidates:
            try:
                value = json.loads(candidate)
            except Exception:
                continue
            if isinstance(value, dict):
                parsed = value
                break
    if isinstance(parsed, dict):
        def find_note(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    if _note_key_norm(key) in _NOTE_KEY_ALIASES and value is not None:
                        return value
                for value in node.values():
                    found = find_note(value)
                    if found is not None:
                        return found
            elif isinstance(node, list):
                for value in node:
                    found = find_note(value)
                    if found is not None:
                        return found
            return None

        value = find_note(parsed)
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, list):
            return " ".join(str(item).strip() for item in value if str(item).strip()).strip()
        if isinstance(value, dict):
            for key in ("note", "summary", "text", "th"):
                if isinstance(value.get(key), str) and value[key].strip():
                    return value[key].strip()
    # Plain-text fallback (e.g. tagged heading responses).
    text = strip_think_tags(raw_text or "")
    match = re.search(
        r"(?im)^\s*(?:\*\*)?[\"']?backlog[\s_\-]*rpo[\s_\-]*note[\"']?"
        r"(?:\*\*)?\s*[:：]\s*(.+)$",
        text,
    )
    if match:
        return match.group(1).strip().strip('"').strip()
    return ""


_POINT_KEY_ALIASES = {
    "backlogrpopoints", "backlogrponumericpoints", "narrativebacklogrpopoints",
    "backlogpoints", "rpobacklogpoints", "narrativepoints",
}


def extract_backlog_rpo_points_from_response(raw_text: str | None) -> list[dict]:
    """Parse optional structured backlog_rpo_points from LLM JSON response."""
    cleaned = _clean_json_text(raw_text or "")
    parsed = None
    if cleaned:
        for candidate in (cleaned, re.sub(r",(\s*[}\]])", r"\1", cleaned)):
            try:
                value = json.loads(candidate)
            except Exception:
                continue
            if isinstance(value, dict):
                parsed = value
                break
    if not isinstance(parsed, dict):
        return []

    def find_points(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if _note_key_norm(key) in _POINT_KEY_ALIASES and isinstance(value, list):
                    return value
            for value in node.values():
                found = find_points(value)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for value in node:
                found = find_points(value)
                if found is not None:
                    return found
        return None

    raw_points = find_points(parsed)
    if not isinstance(raw_points, list):
        return []
    points: list[dict] = []
    for item in raw_points:
        if not isinstance(item, dict):
            continue
        metric_raw = str(
            item.get("metric_type") or item.get("type") or item.get("metric") or ""
        ).strip().lower()
        if "rpo" in metric_raw or "remaining performance" in metric_raw:
            metric_type = "rpo"
        elif "backlog" in metric_raw:
            metric_type = "backlog"
        else:
            continue
        amount = item.get("amount")
        if amount is None:
            amount = item.get("value")
        try:
            amount = float(amount)
        except (TypeError, ValueError):
            continue
        point = dict(item)
        point["metric_type"] = metric_type
        point["amount"] = amount
        point["currency"] = str(item.get("currency") or "USD").upper()
        point["period_label"] = str(item.get("period_label") or item.get("period") or "").strip()
        points.append(point)
    return points


parse_llm_json = parse_summary_json
parse_product_summary_json = parse_summary_json


def build_product_summary_prompt(
    ticker: str,
    narrative_text: str,
    categories: dict[str, list[str]],
    form_type: str = "10-K / 20-F",
    backlog_rpo_text: str = "",
) -> str:
    category_json = json.dumps(categories, ensure_ascii=False, indent=2)
    backlog_section = (
        f"\nข้อความ Backlog / RPO ที่พบในรายงาน:\n{backlog_rpo_text}\n"
        if str(backlog_rpo_text or "").strip()
        else "\nข้อความ Backlog / RPO ที่พบในรายงาน: ไม่พบข้อความที่ระบุชัดเจน\n"
    )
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
        "4) ห้ามมีข้อความอื่นนอก JSON และห้ามใช้ markdown code fence "
        "หลีกเลี่ยงเครื่องหมายอัญประกาศคู่ (\") ภายในข้อความภาษาไทย "
        "ให้ใช้คำพูดธรรมดาหรือเครื่องหมายอื่นแทน\n"
        "5) หากไม่สามารถตอบเป็น JSON ได้ ให้ตอบเป็นหัวข้อ Markdown รูปแบบ "
        "'### <ชื่อกลุ่ม>' แล้วตามด้วยบรรทัด '- <bullet>' ภาษาไทย 3–5 ข้อ "
        "โดยใช้ชื่อกลุ่มตรงตามรายการด้านล่าง\n"
        "6) สำหรับกลุ่มซอฟต์แวร์/บริการสมัครสมาชิก เช่น 'Subscriptions and Services' "
        "หรือ 'Infrastructure Software' ให้บรรยายเฉพาะซอฟต์แวร์ แพลตฟอร์ม virtualization "
        "ความปลอดภัยไซเบอร์ และบริการ maintenance/support (เช่น VMware, Symantec, "
        "mainframe/enterprise software) เท่านั้น ห้ามปนคำอธิบายฮาร์ดแวร์เซมิคอนดักเตอร์หรือชิป\n"
        "7) ต้องมี key \"backlog_rpo_note\" เป็นข้อความภาษาไทยสั้น ๆ สรุปข้อมูล "
        "Order Backlog / Remaining Performance Obligation (RPO) ที่เปิดเผยในรายงาน "
        "โดยอ้างอิงตัวเลขที่เปิดเผยตรงตามรายงานถ้ามี หรือระบุชัดเจนหากบริษัทแจ้งว่า "
        "backlog ไม่ใช่ตัวชี้วัดที่มีความหมายต่อรายได้ในอนาคต หรือหากไม่พบข้อมูลให้เป็นสตริงว่าง "
        "(ห้ามแต่งตัวเลข)\n\n"
        f"รายการกลุ่มที่ต้องสรุป:\n{category_json}\n"
        f"{backlog_section}\n"
        f"ข้อความรายงาน (ตัดความยาวแล้ว):\n{narrative_text}\n"
    )




def _chat_completions_url(base_url: str) -> str:
    base = _normalize_base(base_url)
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _ollama_chat_url(base_url: str) -> str:
    base = _normalize_base(base_url)
    if base.endswith("/v1"):
        base = base[:-3]
    if base.endswith("/api/chat"):
        return base
    return f"{base}/api/chat"


def _post_chat_with_schema_fallback(
    url: str,
    payload: dict,
    timeout: float,
    allow_schema_fallback: bool = False,
):
    """POST chat payload; on HTTP 400 for unsupported json_schema retry plain."""
    def _post(body: dict):
        return requests.post(url, json=body, timeout=timeout)

    try:
        response = _post(payload)
    except Exception as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if (allow_schema_fallback and "response_format" in payload
                and (status == 400 or "400" in str(exc))):
            fallback_payload = {
                key: value for key, value in payload.items()
                if key != "response_format"
            }
            return _post(fallback_payload)
        raise
    status = getattr(response, "status_code", None)
    if allow_schema_fallback and status == 400 and "response_format" in payload:
        fallback_payload = {
            key: value for key, value in payload.items()
            if key != "response_format"
        }
        return _post(fallback_payload)
    return response


def call_local_llm(
    prompt: str,
    base_url: str,
    model: str,
    timeout: float = GENERATE_TIMEOUT,
    max_tokens: int = LOCAL_MAX_TOKENS,
    provider: str = "lmstudio",
    response_format: dict | None = None,
    keep_alive: Any = None,
    context_length: int = LOCAL_CONTEXT_LENGTH,
) -> str:
    """Call local OpenAI-compatible or Ollama chat endpoint."""
    prompt = _append_no_think(prompt, model)
    messages = [
        {
            "role": "system",
            "content": (
                "ตอบเป็น JSON object ภาษาไทยเท่านั้น ตามรายการ key ที่ผู้ใช้ระบุ "
                "และห้ามแต่งตัวเลขทางการเงิน"
            ),
        },
        {"role": "user", "content": prompt},
    ]
    provider = str(provider or "lmstudio").lower()
    if provider == "ollama":
        url = _ollama_chat_url(base_url)
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": keep_alive if keep_alive is not None else 0,
            "options": {
                "temperature": LOCAL_TEMPERATURE,
                "num_ctx": int(context_length or LOCAL_CONTEXT_LENGTH),
                "num_gpu": OLLAMA_NUM_GPU,
                "num_predict": max_tokens,
            },
        }
        if response_format:
            schema = (response_format.get("json_schema") or {}).get("schema")
            if schema:
                payload["format"] = schema
        response = _post_chat_with_schema_fallback(
            url, payload, timeout, allow_schema_fallback=False
        )
    else:
        url = _chat_completions_url(base_url)
        payload = {
            "model": model,
            "messages": messages,
            "temperature": LOCAL_TEMPERATURE,
            "max_tokens": max_tokens,
            "stream": False,
            "think": False,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if response_format:
            payload["response_format"] = response_format
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        response = _post_chat_with_schema_fallback(
            url, payload, timeout, allow_schema_fallback=True
        )
    if hasattr(response, "raise_for_status"):
        response.raise_for_status()
    data = response.json()
    if isinstance(data, dict):
        message = data.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if content is None:
                content = data.get("response")
            return str(content or "")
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
    backlog_rpo_note: str | None = None,
    backlog_rpo_points: list | None = None,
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
        "backlog_rpo_note": str(backlog_rpo_note or "").strip(),
        "backlog_rpo_points": list(backlog_rpo_points or []),
    }
    cache = load_cache(path)
    cache[cache_key(ticker, accession_number)] = record
    save_cache(cache, path)
    return record


get_cached_summary = load_cached_summary
save_summary = save_cached_summary


def _try_summarize_with_model(
    ticker: str,
    narrative_text: str,
    categories: dict[str, list[str]],
    *,
    form_type: str,
    llm_info: dict,
    model_name: str,
    timeout: float,
    backlog_rpo_text: str = "",
    keep_alive: Any = None,
) -> tuple[dict | None, dict]:
    prompt = _append_no_think(
        build_product_summary_prompt(
            ticker, str(narrative_text), categories, form_type=form_type,
            backlog_rpo_text=backlog_rpo_text,
        ),
        model_name,
    )
    response_format = build_product_summary_response_format(categories)
    try:
        raw_response = call_local_llm(
            prompt,
            llm_info.get("base_url", ""),
            model_name,
            timeout=timeout,
            max_tokens=int(llm_info.get("max_tokens") or LOCAL_MAX_TOKENS),
            provider=llm_info.get("provider", "lmstudio"),
            response_format=response_format,
            keep_alive=keep_alive,
            context_length=int(
                llm_info.get("context_length") or LOCAL_CONTEXT_LENGTH
            ),
        )
    except Exception as exc:
        return None, {
            "error": "llm_request_failed",
            "message": f"เรียก Local LLM ไม่สำเร็จ: {exc}",
            "model": model_name,
            "raw_response": str(exc)[:200],
        }
    cleaned_response = strip_think_tags(raw_response)
    summaries = parse_summary_json(cleaned_response, categories)
    if not summaries:
        return None, {
            "error": "invalid_summary_json",
            "message": "Local LLM ไม่ได้ตอบเป็น JSON ตามรูปแบบที่กำหนด",
            "raw_response": str(cleaned_response or raw_response)[:2000],
            "model": model_name,
        }
    note = extract_backlog_rpo_note(cleaned_response)
    response_points = extract_backlog_rpo_points_from_response(cleaned_response)
    return summaries, {
        "model": model_name,
        "backlog_rpo_note": note,
        "backlog_rpo_points": response_points,
    }


def _summarize_categories_once(
    ticker: str,
    narrative_text: str,
    categories: dict[str, list[str]],
    *,
    form_type: str,
    llm_info: dict,
    timeout: float,
    backlog_rpo_text: str = "",
    keep_alive: Any = None,
    progress_callback=None,
) -> dict:
    primary_model = str(llm_info.get("model") or LOCAL_MODEL_PRIMARY)
    summaries, attempt_info = _try_summarize_with_model(
        ticker, narrative_text, categories,
        form_type=form_type, llm_info=llm_info,
        model_name=primary_model, timeout=timeout,
        backlog_rpo_text=backlog_rpo_text,
        keep_alive=keep_alive,
    )
    attempts = [attempt_info]
    used_model = primary_model
    fallback_used = False
    if summaries is None:
        primary_norm = _norm_summary_key(primary_model)
        fallback_norm = _norm_summary_key(LOCAL_MODEL_FALLBACK)
        retry_model = None
        if primary_norm != fallback_norm:
            retry_model = LOCAL_MODEL_FALLBACK
            provider = str(llm_info.get("provider") or "lmstudio").lower()
            lms_available = llm_info.get("lms_available")
            if provider == "lmstudio" and lms_available is True:
                _emit_progress(progress_callback, 75, PROGRESS_75)
                _run_lms(["unload", "--all"], timeout=30.0)
                loaded = _run_lms([
                    "load", retry_model, "--gpu", "max",
                    "--context-length", str(int(
                        llm_info.get("context_length") or LOCAL_CONTEXT_LENGTH
                    )), "-y",
                ], timeout=120.0)
                if not loaded:
                    raw_snippet = str(
                        attempts[0].get("raw_response")
                        or attempts[0].get("message") or ""
                    )[:200]
                    return {
                        "ok": False,
                        "error": "fallback_model_load_failed",
                        "message": (
                            f"Local LLM ล้มเหลวทั้ง primary {primary_model} และ "
                            f"โหลด fallback {retry_model} ไม่สำเร็จ | "
                            f"raw: {raw_snippet}"
                        ),
                        "attempts": attempts,
                        "raw_snippet": raw_snippet,
                    }
                llm_info["model"] = retry_model
            elif provider == "lmstudio":
                _emit_progress(progress_callback, 75, PROGRESS_75)
                _run_lms(["unload", "--all"], timeout=30.0)
                loaded = _run_lms([
                    "load", retry_model, "--gpu", "max",
                    "--context-length", str(int(
                        llm_info.get("context_length") or LOCAL_CONTEXT_LENGTH
                    )), "-y",
                ], timeout=120.0)
                if loaded:
                    llm_info["model"] = retry_model
            else:
                _emit_progress(progress_callback, 75, PROGRESS_75)
            summaries, retry_info = _try_summarize_with_model(
                ticker, narrative_text, categories,
                form_type=form_type, llm_info=llm_info,
                model_name=retry_model, timeout=timeout,
                backlog_rpo_text=backlog_rpo_text,
                keep_alive=keep_alive,
            )
            attempts.append(retry_info)
            if summaries is not None:
                used_model = retry_model
                fallback_used = True
        if summaries is None:
            primary_error = attempts[0].get("message") or attempts[0].get("error")
            retry_error = (
                attempts[1].get("message") or attempts[1].get("error")
                if len(attempts) > 1 else "no different fallback model available"
            )
            final_attempt = attempts[-1]
            raw_snippet = str(
                final_attempt.get("raw_response")
                or attempts[0].get("raw_response")
                or primary_error or ""
            )[:200]
            return {
                "ok": False,
                "error": final_attempt.get("error") or "invalid_summary_json",
                "message": (
                    f"Local LLM ไม่สามารถตอบเป็น JSON ที่ถูกต้องได้ "
                    f"(primary {primary_model}: {primary_error}; "
                    f"retry: {retry_error}) | raw: {raw_snippet}"
                ),
                "attempts": attempts,
                "raw_snippet": raw_snippet,
            }
    return {
        "ok": True,
        "summaries": summaries,
        "used_model": used_model,
        "fallback_used": fallback_used,
        "attempts": attempts,
        "attempt_info": attempt_info,
    }


def _summarize_with_llm_info(
    ticker: str,
    narrative_text: str,
    categories: dict[str, list[str]],
    *,
    accession_number: str,
    filing_date: str | None,
    form_type: str,
    cache_path: str | Path | None,
    llm_info: dict,
    timeout: float,
    progress_callback=None,
    backlog_rpo_text: str = "",
    backlog_rpo_points: list | None = None,
    keep_alive: Any = None,
) -> dict:
    ticker = str(ticker or "").strip().upper()
    if not narrative_text or not str(narrative_text).strip():
        log_product_summary_error(
            ticker, "filing_text", "empty_filing_text",
            accession_number=accession_number,
        )
        return {"ok": False, "error": "empty_filing_text",
                "message": "ไม่สามารถดึงข้อความรายงานประจำปีได้"}
    _emit_progress(progress_callback, 70, PROGRESS_70)
    chunks = _split_categories_for_chunks(categories, CATEGORY_CHUNK_SIZE)
    merged_summaries: dict[str, dict[str, list[str]]] = {}
    total_attempts = 0
    used_model = str(llm_info.get("model") or LOCAL_MODEL_PRIMARY)
    fallback_used = False
    notes: list[str] = []
    response_points: list[dict] = []
    try:
        for chunk_index, chunk_categories in enumerate(chunks, start=1):
            chunk_result = _summarize_categories_once(
                ticker, narrative_text, chunk_categories,
                form_type=form_type, llm_info=llm_info,
                timeout=timeout,
                backlog_rpo_text=backlog_rpo_text,
                keep_alive=keep_alive,
                progress_callback=progress_callback,
            )
            attempts = chunk_result.get("attempts") or []
            total_attempts += len(attempts)
            if not chunk_result.get("ok"):
                error_code = str(chunk_result.get("error") or "invalid_summary_json")
                message = str(chunk_result.get("message") or error_code)
                log_product_summary_error(
                    ticker,
                    f"llm_chunk_{chunk_index}" if len(chunks) > 1 else "llm_summarize",
                    reason=message,
                    accession_number=accession_number,
                )
                if len(chunks) == 1:
                    return chunk_result
                return {
                    "ok": False,
                    "error": error_code,
                    "message": (
                        f"chunk {chunk_index}/{len(chunks)}: {message}"
                    ),
                    "attempts": attempts,
                    "raw_snippet": chunk_result.get("raw_snippet", ""),
                    "chunk_index": chunk_index,
                    "chunks": len(chunks),
                }
            used_model = str(chunk_result.get("used_model") or used_model)
            fallback_used = fallback_used or bool(chunk_result.get("fallback_used"))
            for dimension, dim_values in (chunk_result.get("summaries") or {}).items():
                if not isinstance(dim_values, dict):
                    continue
                target = merged_summaries.setdefault(dimension, {})
                for name, bullets in dim_values.items():
                    if bullets:
                        target[name] = list(bullets)[:5]
            attempt_info = chunk_result.get("attempt_info") or {}
            attempts = chunk_result.get("attempts") or []
            chunk_note = str(
                attempt_info.get("backlog_rpo_note")
                or (attempts[-1].get("backlog_rpo_note") if attempts else "")
                or ""
            ).strip()
            if chunk_note and chunk_note not in notes:
                notes.append(chunk_note)
            chunk_points = (
                (attempt_info.get("backlog_rpo_points") if attempt_info else None)
                or (attempts[-1].get("backlog_rpo_points") if attempts else None)
                or []
            )
            if isinstance(chunk_points, list):
                response_points.extend(chunk_points)
    except Exception as exc:
        log_product_summary_error(
            ticker, "llm_summarize_exception", reason=str(exc), exc=exc,
            accession_number=accession_number,
        )
        return {
            "ok": False, "error": "unexpected_llm_exception",
            "message": f"สรุปรายละเอียดสินค้าไม่สำเร็จ: {exc}",
        }
    if not merged_summaries:
        log_product_summary_error(
            ticker, "llm_summarize", reason="empty_summary_after_chunks",
            accession_number=accession_number,
        )
        return {
            "ok": False, "error": "invalid_summary_json",
            "message": "Local LLM ไม่ได้ตอบเป็น JSON ตามรูปแบบที่กำหนด",
            "attempts": total_attempts,
        }
    summary_note = " ".join(notes).strip()
    merged_points: list[dict] = []
    seen_point_keys: set[tuple[str, str]] = set()
    for point in list(backlog_rpo_points or []) + response_points:
        if not isinstance(point, dict):
            continue
        point_key = (
            str(point.get("metric_type") or point.get("line_item") or "").lower(),
            str(point.get("period_label") or point.get("period_end") or "").upper(),
        )
        if point_key in seen_point_keys:
            continue
        seen_point_keys.add(point_key)
        merged_points.append(point)
    record = save_cached_summary(
        ticker, accession_number, merged_summaries,
        filing_date=filing_date,
        form_type=form_type,
        model=used_model,
        categories=categories,
        backlog_rpo_note=summary_note,
        backlog_rpo_points=merged_points,
        path=cache_path,
    )
    return {
        "ok": True,
        "record": record,
        "model": used_model,
        "provider": llm_info.get("provider"),
        "fallback_used": fallback_used,
        "attempts": total_attempts,
        "chunks": len(chunks),
        "backlog_rpo_note": summary_note,
    }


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
    preferred_model: str | None = None,
    progress_callback=None,
    backlog_rpo_text: str = "",
    backlog_rpo_points: list | None = None,
) -> dict:
    """Summarize narrative with local LLM and persist JSON cache (no raise).

    If ``llm_info`` is omitted, starts a headless local server/model and always
    performs explicit unload/stop + gc.collect cleanup in ``finally``.
    """
    if llm_info is not None:
        provider = str(llm_info.get("provider") or "lmstudio").lower()
        session = {
            "provider": provider,
            "base_url": llm_info.get("base_url"),
            "ollama_base_url": llm_info.get("base_url"),
            "model": llm_info.get("model"),
            "lms_attempted": provider != "ollama",
            "lms_started_by_app": False,
            "ollama_started": False,
            "ollama_process": None,
        }
        try:
            return _summarize_with_llm_info(
                ticker, narrative_text, categories,
                accession_number=accession_number,
                filing_date=filing_date,
                form_type=form_type,
                cache_path=cache_path,
                llm_info=llm_info,
                timeout=timeout,
                progress_callback=progress_callback,
                backlog_rpo_text=backlog_rpo_text,
                backlog_rpo_points=backlog_rpo_points,
            )
        finally:
            _cleanup_headless_session(session)
    session: dict[str, Any] = {}
    try:
        session = _prepare_headless_session(preferred_model=preferred_model)
        if not session.get("ready"):
            return {"ok": False, "error": "offline", "message": OFFLINE_MESSAGE}
        return _summarize_with_llm_info(
            ticker, narrative_text, categories,
            accession_number=accession_number,
            filing_date=filing_date,
            form_type=form_type,
            cache_path=cache_path,
            llm_info=session,
            timeout=timeout,
            progress_callback=progress_callback,
            backlog_rpo_text=backlog_rpo_text,
            backlog_rpo_points=backlog_rpo_points,
            )
    except Exception as exc:
        return {"ok": False, "error": "headless_failed",
                "message": f"สรุปรายละเอียดสินค้าไม่สำเร็จ: {exc}"}
    finally:
        _cleanup_headless_session(session)


def _points_from_filing_data(
    filing_data: dict, ticker: str, conn: sqlite3.Connection | None = None
) -> list[dict]:
    points = filing_data.get("backlog_rpo_points")
    if isinstance(points, list) and points:
        return points
    text = "\n".join(
        str(filing_data.get(key) or "")
        for key in ("backlog_rpo_text", "narrative_text", "text")
    )
    if not text.strip():
        return []
    try:
        reporting_currency = filing_text.get_reporting_currency(ticker, conn=conn)
    except Exception:
        reporting_currency = "USD"
    try:
        return filing_text.extract_backlog_rpo_points(
            text, reporting_currency=reporting_currency
        )
    except Exception:
        return []


def generate_product_description(
    ticker: str,
    conn: sqlite3.Connection | None = None,
    cache_path: str | Path | None = None,
    filing: dict | None = None,
    llm_info: dict | None = None,
    timeout: float = GENERATE_TIMEOUT,
    force: bool = True,
    preferred_model: str | None = None,
    progress_callback=None,
) -> dict:
    """Fetch latest annual filing, summarize headless and cache descriptions.

    ``progress_callback(percent, step_label)`` emits 15 → 40 → 70 → (75) →
    90 → 100; 90 is emitted in finally even on failure.
    """
    ticker = str(ticker or "").strip().upper()
    emitted_progress: set[int] = set()

    def emit(percent: int, label: str) -> None:
        if percent in emitted_progress:
            return
        emitted_progress.add(percent)
        _emit_progress(progress_callback, percent, label)

    result: dict
    session: dict[str, Any] = {}
    try:
        emit(15, PROGRESS_15)
        categories = get_revenue_segment_categories(ticker, conn=conn)
        cached_before = (
            _cached_current_summary(ticker, conn=conn, cache_path=cache_path)
            if not force and filing is None
            else None
        )
        if cached_before is not None:
            result = {"ok": True, "record": cached_before, "cached": True,
                      "model": cached_before.get("model")}
        else:
            try:
                filing_data = filing if filing is not None else filing_text.fetch_latest_annual_filing(
                    ticker, conn=conn
                )
            except Exception as exc:
                filing_data = None
                result = {
                    "ok": False, "error": "filing_fetch_failed",
                    "message": f"ไม่สามารถดึงรายงานประจำปีได้: {exc}",
                }
                log_product_summary_error(
                    ticker, "filing_fetch", reason=str(exc), exc=exc
                )
            if filing_data is not None:
                if not any(categories.values()):
                    categories = resolve_summary_categories(
                        ticker, conn=conn, filing_data=filing_data
                    )
                if not any(categories.values()):
                    result = {
                        "ok": False, "error": "no_categories",
                        "message": "ไม่พบรายชื่อ Product / Service หรือ Business Segments ในฐานข้อมูล",
                    }
                    log_product_summary_error(
                        ticker, "categories", reason="no_categories",
                        accession_number=str(filing_data.get("accession_number") or ""),
                    )
                else:
                    emit(40, PROGRESS_40)
                    filing_points = _points_from_filing_data(
                        filing_data, ticker, conn=conn
                    )
                    if llm_info is not None:
                        result = summarize_filing_products(
                            ticker,
                            filing_data.get("narrative_text")
                            or filing_data.get("text") or "",
                            categories,
                            accession_number=str(filing_data.get("accession_number") or ""),
                            filing_date=filing_data.get("filing_date"),
                            form_type=filing_data.get("form_type") or "10-K",
                            cache_path=cache_path,
                            llm_info=llm_info,
                            timeout=timeout,
                            progress_callback=emit,
                            backlog_rpo_text=str(filing_data.get("backlog_rpo_text") or ""),
                            backlog_rpo_points=filing_points,
                        )
                    else:
                        try:
                            session = _prepare_headless_session(
                                preferred_model=preferred_model
                            )
                            if not session.get("ready"):
                                result = {"ok": False, "error": "offline",
                                          "message": OFFLINE_MESSAGE}
                                log_product_summary_error(
                                    ticker, "local_llm_offline",
                                    reason=OFFLINE_MESSAGE,
                                    accession_number=str(filing_data.get("accession_number") or ""),
                                )
                            else:
                                result = _summarize_with_llm_info(
                                    ticker,
                                    filing_data.get("narrative_text")
                                    or filing_data.get("text") or "",
                                    categories,
                                    accession_number=str(
                                        filing_data.get("accession_number") or ""
                                    ),
                                    filing_date=filing_data.get("filing_date"),
                                    form_type=filing_data.get("form_type") or "10-K",
                                    cache_path=cache_path,
                                    llm_info=session,
                                    timeout=timeout,
                                    progress_callback=emit,
                                    backlog_rpo_text=str(filing_data.get("backlog_rpo_text") or ""),
                                    backlog_rpo_points=filing_points,
                                    )
                        except Exception as exc:
                            result = {
                                "ok": False, "error": "headless_failed",
                                "message": f"สรุปรายละเอียดสินค้าไม่สำเร็จ: {exc}",
                            }
                            log_product_summary_error(
                                ticker, "headless", reason=str(exc), exc=exc,
                                accession_number=str(filing_data.get("accession_number") or ""),
                            )
    except Exception as exc:
        result = {"ok": False, "error": "unexpected_error",
                  "message": f"สรุปรายละเอียดสินค้าไม่สำเร็จ: {exc}"}
        log_product_summary_error(
            ticker, "unexpected", reason=str(exc), exc=exc
        )
    finally:
        # 90% always runs even on error, before GPU/RAM cleanup.
        emit(90, PROGRESS_90)
        if llm_info is None:
            _cleanup_headless_session(session)
    if result.get("ok"):
        emit(100, PROGRESS_100)
    return result


def _cached_current_summary(
    ticker: str,
    conn: sqlite3.Connection | None = None,
    cache_path: str | Path | None = None,
) -> dict | None:
    meta = filing_text.get_latest_annual_filing_metadata(ticker, conn=conn)
    accession = str((meta or {}).get("accession_number") or "")
    if not accession:
        return None
    return load_cached_summary(ticker, accession, path=cache_path)


generate_and_cache_product_summary = generate_product_description
summarize_products = generate_product_description


def summarize_tickers_batch(
    tickers: list[str] | tuple[str, ...],
    conn: sqlite3.Connection | None = None,
    cache_path: str | Path | None = None,
    timeout: float = GENERATE_TIMEOUT,
    force: bool = False,
    preferred_model: str | None = None,
    batch_size: int = BULK_AI_BATCH_SIZE,
    progress_callback=None,
    keep_alive: str | int = BULK_AI_KEEP_ALIVE,
    inter_batch_delay: float = BULK_AI_INTER_BATCH_DELAY_SECONDS,
    llm_info: dict | None = None,
) -> dict:
    """Micro-batched (default 5) Local AI summarization with save-per-ticker.

    - Pending tickers are processed in batches of ``batch_size``.
    - Categories > 20 are split into chunks (<=20 per request) and merged.
    - Stateless single-turn prompts; Item 1 / Item 4 pre-filtered/capped;
      max_tokens=2500, context_length=12288.
    - Model stays warm via ``keep_alive="10m"`` within batches; between
      batches pause 1.5s + gc.collect(); cleanup always unloads in finally.
    - Each summary is persisted immediately so interrupted runs resume.
    """
    batch_size = max(1, int(batch_size or BULK_AI_BATCH_SIZE))
    result: dict[str, Any] = {
        "ok": True,
        "processed": [],
        "skipped": [],
        "no_metadata": [],
        "results": {},
        "errors": [],
        "batches": [],
        "batch_size": batch_size,
        "max_tokens": BULK_AI_MAX_TOKENS,
        "context_length": BULK_AI_CONTEXT_TOKENS,
        "category_chunk_size": CATEGORY_CHUNK_SIZE,
    }
    normalized_tickers: list[str] = []
    for raw in tickers or []:
        ticker = str(raw or "").strip().upper()
        if ticker and ticker not in normalized_tickers:
            normalized_tickers.append(ticker)
    if not normalized_tickers:
        return result
    owns = False
    local_conn = conn
    try:
        if local_conn is None:
            local_conn, owns = _connect(None)
        pending: list[tuple[str, dict]] = []
        for ticker in normalized_tickers:
            meta = filing_text.get_latest_annual_filing_metadata(
                ticker, conn=local_conn
            )
            if not meta or not meta.get("accession_number"):
                result["no_metadata"].append(ticker)
                log_product_summary_error(
                    ticker, "metadata", reason="no 10-K/20-F annual filing"
                )
                continue
            accession = str(meta.get("accession_number"))
            cached = load_cached_summary(ticker, accession, path=cache_path)
            if cached is not None and not force:
                result["skipped"].append(ticker)
                continue
            pending.append((ticker, meta))
        total_batches = (
            (len(pending) + batch_size - 1) // batch_size if pending else 0
        )
        session: dict[str, Any] = (
            llm_info if isinstance(llm_info, dict) else {}
        )
        try:
            if not pending:
                return result
            if llm_info is None or not session:
                session = _prepare_headless_session(
                    preferred_model=preferred_model,
                    context_length=BULK_AI_CONTEXT_TOKENS,
                )
            if not session.get("ready"):
                result["ok"] = False
                result["error"] = "offline"
                result["message"] = OFFLINE_MESSAGE
                log_product_summary_error(
                    ticker=",".join(t for t, _m in pending),
                    stage="local_llm_offline",
                    reason=OFFLINE_MESSAGE,
                )
                return result
            batch_llm_info = dict(session)
            batch_llm_info["max_tokens"] = BULK_AI_MAX_TOKENS
            batch_llm_info["context_length"] = BULK_AI_CONTEXT_TOKENS
            for batch_index, batch_start in enumerate(
                range(0, len(pending), batch_size), start=1
            ):
                batch = pending[batch_start:batch_start + batch_size]
                result["batches"].append({
                    "batch": batch_index,
                    "total_batches": total_batches,
                    "tickers": [ticker for ticker, _meta in batch],
                })
                for within_index, (ticker, meta) in enumerate(batch, start=1):
                    label = format_batch_progress_label(
                        batch_index, total_batches, within_index,
                        len(batch), ticker,
                    )
                    if progress_callback is not None:
                        try:
                            progress_callback(label)
                        except Exception:
                            pass
                    try:
                        filing_data = filing_text.fetch_latest_annual_filing(
                            ticker, conn=local_conn
                        )
                        categories = get_revenue_segment_categories(
                            ticker, conn=local_conn
                        )
                        if not any(categories.values()):
                            categories = resolve_summary_categories(
                                ticker, conn=local_conn,
                                filing_data=filing_data,
                            )
                        if not any(categories.values()):
                            result["results"][ticker] = {
                                "ok": False, "error": "no_categories",
                            }
                            result["errors"].append(f"{ticker}: no categories")
                            log_product_summary_error(
                                ticker, "categories", reason="no_categories",
                                accession_number=str(
                                    filing_data.get("accession_number")
                                    or meta.get("accession_number") or ""
                                ),
                            )
                            continue
                        accession = str(
                            filing_data.get("accession_number")
                            or meta.get("accession_number") or ""
                        )
                        form_type = (
                            filing_data.get("form_type")
                            or meta.get("form_type") or "10-K"
                        )
                        raw_narrative = (
                            filing_data.get("narrative_text")
                            or filing_data.get("text") or ""
                        )
                        narrative = prefilter_annual_narrative(
                            raw_narrative, form_type=form_type,
                            max_chars=BULK_AI_NARRATIVE_MAX_CHARS,
                        )
                        filing_points = _points_from_filing_data(
                            filing_data, ticker, conn=local_conn
                        )
                        item_result = _summarize_with_llm_info(
                            ticker,
                            narrative,
                            categories,
                            accession_number=accession,
                            filing_date=(
                                filing_data.get("filing_date")
                                or meta.get("filed_date")
                            ),
                            form_type=form_type,
                            cache_path=cache_path,
                            llm_info=batch_llm_info,
                            timeout=timeout,
                            backlog_rpo_text=str(
                                filing_data.get("backlog_rpo_text") or ""
                            ),
                            backlog_rpo_points=filing_points,
                            keep_alive=keep_alive,
                        )
                        result["results"][ticker] = item_result
                        if item_result.get("ok"):
                            result["processed"].append(ticker)
                        else:
                            error_message = str(
                                item_result.get("message")
                                or item_result.get("error") or ""
                            )
                            result["errors"].append(f"{ticker}: {error_message}")
                            log_product_summary_error(
                                ticker, "llm_summarize",
                                reason=error_message, accession_number=accession,
                            )
                    except Exception as exc:
                        result["results"][ticker] = {
                            "ok": False, "error": "batch_item_failed",
                            "message": str(exc),
                        }
                        result["errors"].append(f"{ticker}: {exc}")
                        log_product_summary_error(
                            ticker, "batch_item", reason=str(exc), exc=exc
                        )
                if batch_index < total_batches:
                    try:
                        time.sleep(float(inter_batch_delay))
                    except Exception:
                        pass
                    try:
                        gc.collect()
                    except Exception:
                        pass
            return result
        finally:
            if session:
                try:
                    _cleanup_headless_session(session)
                finally:
                    if isinstance(session, dict):
                        session["_cleanup_done"] = True
    except Exception as exc:
        result["ok"] = False
        result["errors"].append(str(exc))
        log_product_summary_error(
            ticker=",".join(normalized_tickers) if normalized_tickers else "",
            stage="batch_outer", reason=str(exc), exc=exc,
        )
        return result
    finally:
        if owns and local_conn is not None:
            local_conn.close()
