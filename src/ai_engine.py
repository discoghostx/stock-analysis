"""AI analysis connectors: local OpenAI-compatible server and DeepSeek API."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from typing import Any
from urllib.parse import urlparse

import requests

LOCAL_DEFAULT_BASE_URL = "http://localhost:1234/v1"
LOCAL_MODEL_OPTIONS = ("qwen/qwen4-35b-a3b", "google/gemma-4-26b-a4b-qat")
LOCAL_DEFAULT_MODEL = "qwen/qwen4-35b-a3b"
LOCAL_MODEL_CONTEXT_LENGTHS = {
    "qwen/qwen4-35b-a3b": 49152,
    "google/gemma-4-26b-a4b-qat": 65536,
}
LOCAL_DEFAULT_CONTEXT_LENGTH = 49152
LMS_SERVER_START_TIMEOUT = 30.0
LMS_SERVER_POLL_INTERVAL = 1.0
LMS_COMMAND_TIMEOUT = 120.0
DEEPSEEK_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODELS = ("deepseek-chat", "deepseek-reasoner")
DEEPSEEK_DEFAULT_MODEL = "deepseek-chat"
REQUEST_TIMEOUT = 180
LOCAL_MAX_TOKENS = 24576
CONTINUATION_INSTRUCTION = (
    "ข้อความก่อนหน้าถูกตัดกลางคัน กรุณาเขียนต่อจากคำสุดท้ายทันที"
    "โดยไม่ต้องทวนข้อความเดิม ให้ครบจนถึงข้อ 10"
)
CONTINUATION_TAIL_CHARS = 3500
MAX_CONTINUATIONS = 2
DEEPSEEK_MAX_TOKENS = {
    "deepseek-chat": 8192,
    "deepseek-reasoner": 16384,
}
TRUNCATION_WARNING = (
    "⚠️ คำตอบถูกตัดเนื่องจากถึงขีดจำกัดความยาว — "
    "พิมพ์ \"เขียนต่อจากหัวข้อล่าสุด\" ในช่อง Follow-up Q&A ด้านล่าง"
    "เพื่อต่อจนครบ 10 ข้อได้ทันที"
)

SYSTEM_PROMPT = """คุณเป็น Stock Master AI นักวิเคราะห์หลักทรัพย์ที่ทำงานจากข้อเท็จจริงใน Context เท่านั้น
(Context มาจาก SEC EDGAR + Yahoo Finance Dividend Display-Only)
ข้อบังคับ:
1. ใช้เฉพาะข้อเท็จจริงที่ปรากฏใน Context ห้ามเดา ห้ามแต่งตัวเลข และห้ามนำความรู้ภายนอกมาเติม
2. ถ้าไม่มีข้อมูลใน Context ให้เขียนว่า "ไม่มีข้อมูลในระบบ" อย่างชัดเจน
3. แยกแหล่งที่มาของตัวเลข SEC กับ Yahoo Finance Display-Only ให้ชัดเจน
4. Technical indicators ให้ใช้จาก Context หากไม่มีข้อมูลให้ระบุ "ไม่มีข้อมูลในระบบ"; Pay Date ของเงินปันผลให้ระบุ "ไม่มีข้อมูลในระบบ"
5. วิเคราะห์เป็นภาษาไทยอย่างเป็นกลาง ไม่ฟันธงซื้อหรือขาย
6. ใช้ภาษาไทยและศัพท์การเงินภาษาอังกฤษมาตรฐานเท่านั้น ห้ามแทรกตัวอักษรจีน ญี่ปุ่น หรือเกาหลีโดยเด็ดขาด
"""

STOCK_MASTER_AI_PROMPT = """คุณคือ "Stock Master AI" นักวิเคราะห์หุ้นระดับสถาบันที่ยึดข้อเท็จจริงเท่านั้น

กติกาเข้มงวด:
- ใช้ข้อมูลจาก Context (SEC EDGAR + Yahoo Finance Dividend/Technical Display-Only) เท่านั้น ห้ามเดา ห้ามแต่งตัวเลข ห้ามดึงข้อมูลจากความจำหรือข่าวภายนอก
- หากรายการใดไม่มีข้อมูลใน Context ให้เขียนว่า "ไม่มีข้อมูลในระบบ" ทันที
- ระบุแหล่งที่มาและหน่วยของตัวเลขทุกครั้ง (SEC EDGAR / Yahoo Finance Display-Only / USD / สกุลเงินรายงาน)
- ห้ามใช้ Yahoo dividend หรือ technical indicators ไปแทนที่ SEC payout ratio, SEC dividend_yield_pct, DDM หรือ valuation formulas
- Technical Analysis ให้ใช้จากหัวข้อ "Technical Indicators (Yahoo Finance — Display-Only)" ใน Context (Candlestick, Volume, EMA 200, RSI 14, MACD); หากไม่มีข้อมูลในระบบให้ระบุ "ไม่มีข้อมูลในระบบ"
- Pay Date ของเงินปันผลไม่มีข้อมูลในระบบ (yfinance ไม่มี pay date ย้อนหลัง) ให้ระบุ "ไม่มีข้อมูลในระบบ" และห้ามสร้างวันจ่ายขึ้นเอง
- สรุปอย่างเป็นกลาง ไม่ฟันธงซื้อหรือขาย และระบุเงื่อนไข/ข้อจำกัดของข้อมูล
- รูปแบบการตอบ: concise — ข้อ 1) ถึง 3) ใช้ 3–5 bullet points ต่อหัวข้อย่อย (2.1–2.6, 3.1–3.5) เป็น compact bullets/tables ห้ามเขียนย่อหน้ายาว; ส่วนข้อ 4) ถึง 10) คงรายละเอียดเต็ม และต้องเขียนให้ครบทั้ง 10 ข้อ
- ภาษา: ใช้ภาษาไทยและศัพท์การเงินภาษาอังกฤษมาตรฐานเท่านั้น ห้ามแทรกตัวอักษรจีน ญี่ปุ่น หรือเกาหลีโดยเด็ดขาด

ให้วิเคราะห์ครบ 10 ข้อตามลำดับ:
1) Overview & Valuation Multiples + Fair Value models (DCF, Relative/DDM, Benjamin Graham) & current price zone
2) Business & Segment Mix (2.1 Products/Segments/Customers in USD, 2.2 Suppliers, 2.3 Industry Rank, 2.4 Competitors, 2.5 SWOT, 2.6 Innovation/Moat)
3) Operational Deep Dive (3.1 10-K/10-Q/20-F summary, 3.2 RPO, 3.3 NDR, 3.4 Operating Leverage, 3.5 Revenue/Headcount or sector KPIs — explicitly output "ไม่มีข้อมูลในระบบ" if absent in Context)
4) Multi-year Financial Performance, Cash Flow, Debt, Margins, ROIC/ROE table + analysis (across available years in Context)
5) 10-Year Dividend History table (by Ex-Date, Pay Date = N/A, DPS, Price on Ex-Date, Yield %) + SEC Payout sustainability & Dividend Trap check
6) Technical Analysis (Candlestick, Volume, EMA 200, RSI 14, MACD from the Technical Indicators section in Context)
7) Latest News & Form 8-K Sentiment
8) Key Risks & Red Flags
9) Portfolio Fit & Entry Strategy across the 4 buckets (1. Core >10%/yr growth, 2. Defensive counter-cyclical staples, 3. Dividend >7% quality yield without value trap, 4. Future Stock innovative double-growth with minimal allocation)
10) Executive Bullet Points (strict fact-only check on numbers, currencies, and dates).
"""



AI_ANALYSIS_PHASE_SPECS = (
    {
        "phase": 1,
        "sections": (1, 2, 3),
        "label": "Sections 1) – 3)",
        "focus": "Overview, Business & Segment Mix, Operational Deep Dive",
    },
    {
        "phase": 2,
        "sections": (4,),
        "label": "Section 4) — Multi-year financial table",
        "focus": "Multi-year financial performance table + analysis (full table)",
    },
    {
        "phase": 3,
        "sections": (5, 6, 7),
        "label": "Sections 5) – 7)",
        "focus": "Dividend History, Technical Analysis, Latest News & Form 8-K",
    },
    {
        "phase": 4,
        "sections": (8, 9, 10),
        "label": "Sections 8) – 10)",
        "focus": "Key Risks, Portfolio Fit & Entry Strategy, Executive Bullet Points",
    },
)
AI_ANALYSIS_SECTION_HEADING_RE = re.compile(
    r"(?m)^(?:#{1,6}[ \t]+)?(?:\*\*)?(10|[1-9])[.)](?:\*\*)?[ \t]+\S"
)
AI_ANALYSIS_INCOMPLETE_PREFIX = "⚠️ คำตอบไม่สมบูรณ์ (INCOMPLETE)"


class AIEngineError(RuntimeError):
    """Raised when an AI provider cannot complete an analysis."""


def _models_url(base_url: str) -> str:
    return base_url.rstrip("/") + "/models"


def _chat_url(base_url: str) -> str:
    return base_url.rstrip("/") + "/chat/completions"


def list_local_ai_models(base_url: str = LOCAL_DEFAULT_BASE_URL) -> list[str]:
    """Return real model IDs from GET /models; empty list on connection failure."""
    try:
        response = requests.get(_models_url(base_url), timeout=10)
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return []
    models = payload.get("data", []) if isinstance(payload, dict) else []
    result = []
    for item in models:
        model_id = item.get("id") if isinstance(item, dict) else None
        if model_id:
            result.append(str(model_id))
    return result


def _is_localhost_base_url(base_url: str) -> bool:
    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    hostname = (parsed.hostname or "").lower()
    return hostname in {"localhost", "127.0.0.1", "::1"}


def _base_url_port(base_url: str) -> int:
    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    if parsed.port:
        return int(parsed.port)
    if parsed.scheme == "https":
        return 443
    return 1234


def _fetch_loaded_models(base_url: str) -> list[str] | None:
    """Return IDs from GET /models, or None when the server is unreachable."""
    try:
        response = requests.get(_models_url(base_url), timeout=10)
        raise_for_status = getattr(response, "raise_for_status", None)
        if callable(raise_for_status):
            raise_for_status()
        payload = response.json()
    except Exception:
        return None
    items = payload.get("data", []) if isinstance(payload, dict) else []
    result: list[str] = []
    for item in items:
        model_id = item.get("id") if isinstance(item, dict) else item
        if model_id:
            result.append(str(model_id))
    return result


def _run_lms_command(args: list[str], timeout: float = LMS_COMMAND_TIMEOUT) -> None:
    command = ["lms", *args]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise AIEngineError(
            "ไม่พบคำสั่ง lms (LM Studio CLI) ในเครื่อง — "
            "กรุณาติดตั้ง LM Studio / lms CLI หรือเพิ่ม lms ใน PATH ก่อนใช้ Local AI"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise AIEngineError(
            f"คำสั่ง lms ใช้เวลานานเกินไป ({timeout:.0f}s): {' '.join(command)}"
        ) from exc
    except Exception as exc:
        raise AIEngineError(
            f"เรียกคำสั่ง lms ไม่สำเร็จ: {type(exc).__name__}: {exc}"
        ) from exc
    returncode = getattr(result, "returncode", 0)
    if isinstance(returncode, int) and returncode != 0:
        stderr = getattr(result, "stderr", "") or ""
        stdout = getattr(result, "stdout", "") or ""
        detail = str(stderr or stdout).strip()[:300]
        raise AIEngineError(
            f"คำสั่ง lms ล้มเหลว (exit {returncode}): {' '.join(command)}"
            + (f" — {detail}" if detail else "")
        )


def _wait_for_local_server(base_url: str) -> list[str]:
    deadline = time.monotonic() + LMS_SERVER_START_TIMEOUT
    while True:
        loaded = _fetch_loaded_models(base_url)
        if loaded is not None:
            return loaded
        if time.monotonic() >= deadline:
            raise AIEngineError(
                f"lms server ไม่พร้อมใช้งานภายใน {LMS_SERVER_START_TIMEOUT:.0f} วินาที "
                f"ที่ {base_url}"
            )
        time.sleep(LMS_SERVER_POLL_INTERVAL)


def context_length_for_model(model_id: str) -> int:
    return LOCAL_MODEL_CONTEXT_LENGTHS.get(model_id, LOCAL_DEFAULT_CONTEXT_LENGTH)


def _emit_local_status(on_status, message: str) -> None:
    if callable(on_status):
        try:
            on_status(message)
        except Exception:
            pass


def ensure_local_lm_ready(
    base_url: str,
    model_id: str,
    on_status=None,
) -> dict:
    """Ensure lms server is up and the requested model is loaded.

    Called only from user-triggered analysis/follow-up actions — never on page
    load. For localhost endpoints this may start `lms server` and switch models
    via `lms unload --all` + `lms load ... --context-length ... --yes`.
    Optional on_status(message) receives progress messages at each step.
    """
    base_url = (base_url or LOCAL_DEFAULT_BASE_URL).strip()
    model_id = (model_id or LOCAL_DEFAULT_MODEL).strip()
    is_local = _is_localhost_base_url(base_url)
    _emit_local_status(on_status, "ตรวจสอบเซิร์ฟเวอร์ Local AI (GET /models)")
    loaded = _fetch_loaded_models(base_url)
    started_server = False
    if loaded is None:
        if not is_local:
            raise AIEngineError(
                f"ไม่สามารถเชื่อมต่อ Local AI ที่ {base_url} "
                "(ไม่ใช่ localhost จึงไม่สามารถเริ่ม lms server อัตโนมัติได้)"
            )
        port = _base_url_port(base_url)
        _emit_local_status(on_status, f"เริ่ม lms server --port {port}")
        _run_lms_command(["server", "start", "--port", str(port)])
        started_server = True
        loaded = _wait_for_local_server(base_url)
        _emit_local_status(on_status, "lms server พร้อมใช้งาน")
    loaded = list(loaded or [])
    if model_id in loaded:
        _emit_local_status(on_status, f"โมเดล {model_id} โหลดอยู่แล้ว")
        return {
            "base_url": base_url,
            "model_id": model_id,
            "started_server": started_server,
            "unloaded_all": False,
            "loaded_model": False,
            "context_length": None,
            "loaded_models": loaded,
        }
    if not is_local:
        raise AIEngineError(
            f"โมเดล {model_id} ยังไม่ถูกโหลดบน Local AI ที่ {base_url} "
            "และไม่ใช่ localhost จึงไม่สามารถสั่ง lms load อัตโนมัติได้"
        )
    _emit_local_status(on_status, "unload โมเดลเดิมทั้งหมด (lms unload --all)")
    _run_lms_command(["unload", "--all"])
    context_length = context_length_for_model(model_id)
    _emit_local_status(
        on_status,
        f"load {model_id} --context-length {context_length} --gpu max --yes",
    )
    _run_lms_command([
        "load", model_id,
        "--context-length", str(context_length),
        "--gpu", "max",
        "--yes",
    ])
    _emit_local_status(on_status, f"โหลดโมเดล {model_id} สำเร็จ")
    return {
        "base_url": base_url,
        "model_id": model_id,
        "started_server": started_server,
        "unloaded_all": True,
        "loaded_model": True,
        "context_length": context_length,
        "loaded_models": [model_id],
    }


def unload_local_models(base_url: str = LOCAL_DEFAULT_BASE_URL) -> dict:
    """Unload all loaded Local AI models via `lms unload --all`.

    Best-effort: if the lms CLI/server is unavailable or no model is loaded,
    errors are ignored so callers can always free memory in a finally block.
    """
    base_url = (base_url or LOCAL_DEFAULT_BASE_URL).strip()
    try:
        _run_lms_command(["unload", "--all"])
        return {"unloaded_all": True, "base_url": base_url}
    except Exception as exc:
        return {
            "unloaded_all": False,
            "base_url": base_url,
            "error": f"{type(exc).__name__}: {exc}",
        }


def resolve_local_model(requested: str | None, available: list[str]) -> str:
    """Resolve a friendly local model label against IDs from the server."""
    requested = (requested or LOCAL_DEFAULT_MODEL).strip()
    if not available:
        return requested
    exact = next((model for model in available if model == requested), None)
    if exact:
        return exact
    normalized = re.sub(r"[^a-z0-9]", "", requested.lower())
    for model in available:
        if normalized and normalized in re.sub(r"[^a-z0-9]", "", model.lower()):
            return model
    # Friendly label fallbacks for common LM Studio names.
    hints = {
        "qwen/qwen4-35b-a3b": ("qwen", "35b"),
        "google/gemma-4-26b-a4b-qat": ("gemma", "26b"),
        "Qwen4 35B A3B": ("qwen", "35b"),
        "Gemma 4 26B A4B QAT": ("gemma", "26b"),
    }
    for token in hints.get(requested, ()):
        for model in available:
            if token in model.lower():
                return model
    return requested


def _completion_payload(
    model: str,
    context: str,
    prompt: str | None = None,
    prior_response: str | None = None,
    follow_up: str | None = None,
    stream: bool = False,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    if not prompt and not prior_response and not follow_up:
        user_content = (
            "นี่คือ Context จาก SEC EDGAR:\n\n" + context +
            "\n\nให้ตอบครบ 5 หัวข้อตาม System Prompt"
        )
    else:
        instruction = (prompt or STOCK_MASTER_AI_PROMPT).strip()
        user_content = (
            "นี่คือ Context จาก SEC EDGAR + Yahoo Finance Dividend/Technical "
            "(Display-Only):\n\n" + context + "\n\n" + instruction
        )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    if prior_response:
        messages.append({"role": "assistant", "content": str(prior_response)})
    if follow_up:
        messages.append({"role": "user", "content": str(follow_up)})
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "messages": messages,
    }
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    if stream:
        payload["stream"] = True
    return payload


def _response_json(response) -> Any:
    """Parse response JSON from raw UTF-8 bytes to avoid charset mojibake."""
    content = getattr(response, "content", None)
    if isinstance(content, (bytes, bytearray)) and content:
        text = bytes(content).decode("utf-8", errors="replace")
        return json.loads(text)
    if isinstance(content, str) and content.strip():
        return json.loads(content)
    return response.json()


def _extract_choice_with_finish(response) -> tuple[str, str | None]:
    payload = _response_json(response)
    try:
        choice = payload["choices"][0]
        content = choice["message"]["content"]
        finish_reason = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError) as exc:
        raise AIEngineError(f"รูปแบบผลลัพธ์ AI ไม่ถูกต้อง: {exc}") from exc
    if not content:
        raise AIEngineError("AI ไม่ได้ส่งข้อความวิเคราะห์กลับมา")
    return str(content), (str(finish_reason) if finish_reason else None)


def _extract_choice(response: requests.Response) -> str:
    return _extract_choice_with_finish(response)[0]


def _append_truncation_warning(content: str, finish_reason: str | None) -> str:
    if finish_reason != "length":
        return content
    if TRUNCATION_WARNING in content:
        return content
    return f"{content}\n\n{TRUNCATION_WARNING}" if content else TRUNCATION_WARNING


def _iter_stream_content(response) -> Any:
    """Yield text deltas from an OpenAI-compatible SSE response as raw UTF-8."""
    finish_reason: str | None = None
    try:
        iter_lines = getattr(response, "iter_lines", None)
        if not callable(iter_lines):
            return
        try:
            raw_lines = iter_lines(decode_unicode=False)
        except TypeError:
            raw_lines = iter_lines()
        for raw_line in raw_lines:
            if raw_line is None:
                continue
            if isinstance(raw_line, (bytes, bytearray)):
                line = bytes(raw_line).decode("utf-8", errors="replace").strip()
            else:
                line = str(raw_line).strip()
            if not line:
                continue
            if line.startswith("data:"):
                data = line[5:].strip()
            else:
                data = line
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except (json.JSONDecodeError, TypeError):
                continue
            choices = chunk.get("choices") if isinstance(chunk, dict) else None
            if not choices:
                continue
            choice = choices[0] if isinstance(choices[0], dict) else {}
            raw_finish = choice.get("finish_reason")
            if raw_finish is not None:
                finish_reason = str(raw_finish)
            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
            content = delta.get("content")
            if content is None:
                message = choice.get("message")
                if isinstance(message, dict):
                    content = message.get("content")
            if content:
                yield str(content)
    finally:
        try:
            response._ai_finish_reason = finish_reason
        except Exception:
            pass


def _has_all_ten_sections(text: str) -> bool:
    """Return True when numbered sections 1 through 10 are all present."""
    found: set[int] = set()
    for match in re.finditer(
        r"(?m)^\s*(?:#{1,6}\s*)?(?:\*\*)?(10|[1-9])\s*[.)](?:\*\*)?\s+",
        text or "",
    ):
        found.add(int(match.group(1)))
    return set(range(1, 11)) <= found


def _stream_chat_completion(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None,
    fallback,
    continuation_payload_builder=None,
    max_continuations: int = MAX_CONTINUATIONS,
    completion_checker=None,
    emit_truncation_warning: bool = True,
):
    """Stream an OpenAI-compatible response with fallback and auto-continuation.

    If a pass finishes with finish_reason="length" before numbered sections
    1-10 are all present, up to max_continuations continuation passes are run
    seamlessly inside the same stream. Per-phase generation can provide a
    custom completion_checker and disable the monolithic warning so the phase
    orchestrator can validate/retry explicitly.
    """
    checker = completion_checker or _has_all_ten_sections
    accumulated = ""
    continuations_used = 0
    active_payload = dict(payload)
    first_pass = True
    while True:
        emitted_pass = False
        stream_error: Exception | None = None
        finish_reason: str | None = None
        response = None
        try:
            stream_payload = dict(active_payload)
            stream_payload["stream"] = True
            kwargs: dict[str, Any] = {
                "json": stream_payload,
                "timeout": REQUEST_TIMEOUT,
                "stream": True,
            }
            if headers:
                kwargs["headers"] = headers
            response = requests.post(url, **kwargs)
            try:
                response.encoding = "utf-8"
            except Exception:
                pass
            response.raise_for_status()
            for piece in _iter_stream_content(response):
                emitted_pass = True
                accumulated += piece
                yield piece
            finish_reason = getattr(response, "_ai_finish_reason", None)
            if not emitted_pass:
                # Some servers ignore stream=True and return a normal JSON body.
                try:
                    content, finish_reason = _extract_choice_with_finish(response)
                except Exception:
                    content, finish_reason = "", None
                if content:
                    emitted_pass = True
                    accumulated += content
                    yield content
        except Exception as exc:
            stream_error = exc

        if emitted_pass:
            if stream_error is not None:
                raise AIEngineError(
                    f"Stream ขาดกลางทาง: {type(stream_error).__name__}: {stream_error}"
                ) from stream_error
        else:
            if not first_pass:
                break
            # Clean fallback to non-streaming when the server/proxy rejects streaming.
            try:
                fallback_result = fallback()
            except AIEngineError:
                raise
            except Exception as exc:
                raise AIEngineError(
                    f"AI ไม่พร้อมใช้งาน: {type(exc).__name__}: {exc}"
                ) from exc
            if isinstance(fallback_result, dict):
                content = str(fallback_result.get("markdown") or "")
                finish_reason = fallback_result.get("finish_reason")
            else:
                content = str(fallback_result or "")
                finish_reason = None
            if finish_reason == "length" and TRUNCATION_WARNING in content:
                content = content.replace(TRUNCATION_WARNING, "").rstrip()
            if not content:
                raise AIEngineError("AI ไม่ได้ส่งข้อความวิเคราะห์กลับมา")
            emitted_pass = True
            accumulated += content
            yield content
            first_pass = False

        if (
            finish_reason == "length"
            and continuation_payload_builder is not None
            and continuations_used < max_continuations
            and not checker(accumulated)
        ):
            continuations_used += 1
            active_payload = continuation_payload_builder(accumulated)
            first_pass = False
            continue

        if finish_reason == "length" and not checker(accumulated):
            if emit_truncation_warning:
                yield "\n\n" + TRUNCATION_WARNING
        return

    # A continuation pass failed or returned nothing; keep already-streamed text.
    if finish_reason == "length" and not checker(accumulated):
        if emit_truncation_warning:
            yield "\n\n" + TRUNCATION_WARNING


def run_local_ai_analysis(
    context: str,
    base_url: str = LOCAL_DEFAULT_BASE_URL,
    model_name: str = LOCAL_DEFAULT_MODEL,
    prompt: str | None = None,
    prior_response: str | None = None,
    follow_up: str | None = None,
) -> dict:
    available = list_local_ai_models(base_url)
    actual_model = resolve_local_model(model_name, available)
    payload = _completion_payload(
        actual_model, context, prompt=prompt,
        prior_response=prior_response, follow_up=follow_up,
        max_tokens=LOCAL_MAX_TOKENS,
    )
    try:
        response = requests.post(_chat_url(base_url), json=payload,
                                 timeout=REQUEST_TIMEOUT)
        try:
            response.encoding = "utf-8"
        except Exception:
            pass
        response.raise_for_status()
    except Exception as exc:
        raise AIEngineError(f"Local AI ไม่พร้อมใช้งาน: {type(exc).__name__}: {exc}") from exc
    content, finish_reason = _extract_choice_with_finish(response)
    return {
        "provider": "local_ai",
        "model_name": actual_model,
        "markdown": _append_truncation_warning(content, finish_reason),
        "finish_reason": finish_reason,
    }


def run_deepseek_analysis(
    context: str,
    api_key: str | None = None,
    model_name: str = DEEPSEEK_DEFAULT_MODEL,
    prompt: str | None = None,
    prior_response: str | None = None,
    follow_up: str | None = None,
) -> dict:
    key = (api_key or os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        raise AIEngineError("ไม่พบ DEEPSEEK_API_KEY")
    if model_name not in DEEPSEEK_MODELS:
        raise AIEngineError(f"ไม่รองรับ DeepSeek model: {model_name}")
    max_tokens = DEEPSEEK_MAX_TOKENS.get(model_name, 8192)
    try:
        response = requests.post(
            DEEPSEEK_ENDPOINT,
            headers={"Authorization": f"Bearer {key}",
                     "Content-Type": "application/json"},
            json=_completion_payload(
                model_name, context, prompt=prompt,
                prior_response=prior_response, follow_up=follow_up,
                max_tokens=max_tokens,
            ),
            timeout=REQUEST_TIMEOUT,
        )
        try:
            response.encoding = "utf-8"
        except Exception:
            pass
        response.raise_for_status()
    except Exception as exc:
        raise AIEngineError(f"DeepSeek API ผิดพลาด: {type(exc).__name__}: {exc}") from exc
    content, finish_reason = _extract_choice_with_finish(response)
    return {
        "provider": "deepseek_api",
        "model_name": model_name,
        "markdown": _append_truncation_warning(content, finish_reason),
        "finish_reason": finish_reason,
    }


def stream_local_ai_analysis(
    context: str,
    base_url: str = LOCAL_DEFAULT_BASE_URL,
    model_name: str = LOCAL_DEFAULT_MODEL,
    prompt: str | None = None,
    prior_response: str | None = None,
    follow_up: str | None = None,
):
    """Yield Local AI markdown chunks; falls back and auto-continues if truncated."""
    available = list_local_ai_models(base_url)
    actual_model = resolve_local_model(model_name, available)
    payload = _completion_payload(
        actual_model, context, prompt=prompt,
        prior_response=prior_response, follow_up=follow_up, stream=True,
        max_tokens=LOCAL_MAX_TOKENS,
    )

    def _local_continuation_payload(generated_text: str) -> dict[str, Any]:
        tail = (generated_text or "")[-CONTINUATION_TAIL_CHARS:]
        return _completion_payload(
            actual_model, context, prompt=prompt,
            prior_response=tail, follow_up=CONTINUATION_INSTRUCTION,
            stream=True, max_tokens=LOCAL_MAX_TOKENS,
        )

    yield from _stream_chat_completion(
        _chat_url(base_url),
        payload,
        None,
        lambda: run_local_ai_analysis(
            context, base_url=base_url, model_name=model_name,
            prompt=prompt, prior_response=prior_response, follow_up=follow_up,
        ),
        continuation_payload_builder=_local_continuation_payload,
        max_continuations=MAX_CONTINUATIONS,
    )


def stream_deepseek_analysis(
    context: str,
    api_key: str | None = None,
    model_name: str = DEEPSEEK_DEFAULT_MODEL,
    prompt: str | None = None,
    prior_response: str | None = None,
    follow_up: str | None = None,
):
    """Yield DeepSeek markdown chunks; falls back and auto-continues if truncated."""
    key = (api_key or os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        raise AIEngineError("ไม่พบ DEEPSEEK_API_KEY")
    if model_name not in DEEPSEEK_MODELS:
        raise AIEngineError(f"ไม่รองรับ DeepSeek model: {model_name}")
    max_tokens = DEEPSEEK_MAX_TOKENS.get(model_name, 8192)
    payload = _completion_payload(
        model_name, context, prompt=prompt,
        prior_response=prior_response, follow_up=follow_up, stream=True,
        max_tokens=max_tokens,
    )

    def _deepseek_continuation_payload(generated_text: str) -> dict[str, Any]:
        tail = (generated_text or "")[-CONTINUATION_TAIL_CHARS:]
        return _completion_payload(
            model_name, context, prompt=prompt,
            prior_response=tail, follow_up=CONTINUATION_INSTRUCTION,
            stream=True, max_tokens=max_tokens,
        )

    yield from _stream_chat_completion(
        DEEPSEEK_ENDPOINT,
        payload,
        {"Authorization": f"Bearer {key}",
         "Content-Type": "application/json"},
        lambda: run_deepseek_analysis(
            context, api_key=key, model_name=model_name,
            prompt=prompt, prior_response=prior_response, follow_up=follow_up,
        ),
        continuation_payload_builder=_deepseek_continuation_payload,
        max_continuations=MAX_CONTINUATIONS,
    )


def section_numbers_in_text(text: str) -> list[int]:
    """Return sorted numbered section numbers (1–10) found in markdown."""
    return sorted({
        int(match.group(1))
        for match in AI_ANALYSIS_SECTION_HEADING_RE.finditer(str(text or ""))
    })


def _has_required_sections(text: str, sections) -> bool:
    found = set(section_numbers_in_text(text))
    required = {int(item) for item in (sections or ())}
    return required <= found


def validate_markdown_tables(text: str) -> list[dict[str, Any]]:
    """Return issues for markdown tables that are broken or truncated.

    Detects missing closing pipes, truncated rows (fewer cells than the
    header), extra/column mismatches, missing or malformed separator rows,
    and cut-off trailing/empty cells.
    """
    lines = str(text or "").splitlines()
    blocks: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    for line_no, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if stripped.startswith("|"):
            current.append((line_no, stripped))
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)

    # (separator validation below handles alignment colons)

    def _is_separator_row(row: str) -> bool:
        if not row.startswith("|"):
            return False
        inner = row.strip("|").strip()
        if not inner or "-" not in inner:
            return False
        cells = [cell.strip() for cell in inner.split("|")]
        return bool(cells) and all(
            cell and re.fullmatch(r":?-{1,}:?", cell) for cell in cells
        )

    issues: list[dict[str, Any]] = []
    for block in blocks:
        if not block:
            continue
        header_line_no, header_row = block[0]
        header_cells = (
            header_row[1:-1].split("|")
            if header_row.startswith("|") and header_row.endswith("|")
            else None
        )
        if len(block) == 1:
            issues.append({
                "line": header_line_no,
                "reason": "truncated_table",
                "text": header_row[:220],
            })
            continue
        second_line_no, second_row = block[1]
        if not _is_separator_row(second_row):
            issues.append({
                "line": second_line_no,
                "reason": "missing_separator",
                "text": second_row[:220],
            })
        elif header_cells is not None:
            separator_cells = second_row[1:-1].split("|")
            if len(separator_cells) != len(header_cells):
                issues.append({
                    "line": second_line_no,
                    "reason": "separator_column_mismatch",
                    "expected_columns": len(header_cells),
                    "actual_columns": len(separator_cells),
                    "text": second_row[:220],
                })
        for index, (line_no, row) in enumerate(block):
            if index == 1 and _is_separator_row(row):
                continue
            if not row.startswith("|") or not row.endswith("|"):
                issues.append({
                    "line": line_no,
                    "reason": "row_not_closed",
                    "text": row[:220],
                })
                if not row.startswith("|"):
                    continue
                row_for_cells = row + "|"
            else:
                row_for_cells = row
            cells = row_for_cells[1:-1].split("|")
            stripped_cells = [cell.strip() for cell in cells]
            if not stripped_cells or all(not cell for cell in stripped_cells):
                issues.append({
                    "line": line_no,
                    "reason": "empty_row",
                    "text": row[:220],
                })
                continue
            if header_cells is not None and len(cells) != len(header_cells):
                reason = ("truncated_row" if len(cells) < len(header_cells)
                          else "column_count_mismatch")
                issues.append({
                    "line": line_no,
                    "reason": reason,
                    "expected_columns": len(header_cells),
                    "actual_columns": len(cells),
                    "text": row[:220],
                })
            # Cut-off cell detection: trailing empty cell / unclosed emphasis.
            if index >= 2:
                if stripped_cells and stripped_cells[-1] == "":
                    issues.append({
                        "line": line_no,
                        "reason": "cut_off_cell",
                        "cell": len(stripped_cells),
                        "text": row[:220],
                    })
                for cell_index, cell in enumerate(stripped_cells, start=1):
                    if cell.count("**") % 2 == 1 or cell.count("`") % 2 == 1:
                        issues.append({
                            "line": line_no,
                            "reason": "cut_off_cell",
                            "cell": cell_index,
                            "text": row[:220],
                        })
                        break
    return issues


def validate_ai_analysis_report(markdown: str) -> dict[str, Any]:
    """Validate all 10 numbered sections and that markdown tables end cleanly."""
    text = str(markdown or "")
    found = section_numbers_in_text(text)
    missing = [num for num in range(1, 11) if num not in set(found)]
    table_issues = validate_markdown_tables(text)
    is_complete = not missing and not table_issues
    return {
        "sections_found": found,
        "missing_sections": missing,
        "has_all_sections": not missing,
        "table_issues": table_issues,
        "tables_valid": not table_issues,
        "is_complete": is_complete,
    }


def _phase_spec(phase) -> dict[str, Any]:
    if isinstance(phase, dict):
        phase_number = int(phase.get("phase") or 0)
    else:
        phase_number = int(phase)
    for spec in AI_ANALYSIS_PHASE_SPECS:
        if spec["phase"] == phase_number:
            return spec
    raise ValueError(f"unknown AI analysis phase: {phase!r}")


def build_ai_analysis_phase_prompt(
    base_prompt: str | None,
    phase,
    retry_sections=None,
    retry_reason: str | None = None,
) -> str:
    """Build a phase-scoped prompt from the single master prompt source."""
    spec = _phase_spec(phase)
    base = (base_prompt or STOCK_MASTER_AI_PROMPT).strip()
    sections = tuple(spec["sections"])
    section_labels = ", ".join(f"{num})" for num in sections)
    if spec["phase"] == 2:
        focus = (
            "เขียนเฉพาะข้อ 4) เท่านั้น (Multi-year Financial Performance, Cash Flow, "
            "Debt, Margins, ROIC/ROE) — ให้สร้างตาราง Markdown ของ Section 4 "
            "โดยคัดลอก/เรียบเรียงข้อมูลจาก Context ให้ครบทุกปีที่มีใน Context "
            "(เรียงปีล่าสุดก่อน) ต้องมีหัวตาราง แถวคั่น |---| และทุกแถวปิดท้ายด้วย | "
            "ห้ามตัดกลางตาราง ห้ามตัดกลางตัวเลข และห้ามเขียนข้อ 5) หรือข้ออื่น "
            "จากนั้นเพิ่มบทวิเคราะห์สั้น ๆ ใต้ตาราง"
        )
    else:
        focus = (
            f"เขียนเฉพาะข้อ {sections[0]}) ถึงข้อ {sections[-1]}) เท่านั้น "
            f"(รวมหัวข้อย่อยของข้อเหล่านี้) โดยเริ่มต้นที่หัวข้อ {sections[0]}) "
            f"และจบที่หัวข้อ {sections[-1]}) — ห้ามเขียนข้ออื่นนอกช่วง {section_labels} "
            "และใช้รูปแบบหัวข้อ \"1) ...\" / \"2) ...\" ตามหมายเลขเดิม"
        )
    retry_block = ""
    if retry_sections is not None or retry_reason:
        target = tuple(int(num) for num in (retry_sections or sections))
        target_labels = ", ".join(f"{num})" for num in target)
        reason_text = (retry_reason or "ผลลัพธ์ก่อนหน้าไม่ครบถ้วน").strip()
        retry_block = (
            f"\n\nคำสั่ง RETRY (Phase {spec['phase']}/4): {reason_text} — "
            f"กรุณาเขียนเฉพาะข้อ {target_labels} ใหม่ทั้งหมดให้ครบถ้วน "
            "ตามรูปแบบที่กำหนด และปิดทุกแถวของตาราง Markdown ด้วย |"
        )
    return (
        f"{base}\n\n---\n"
        f"[PHASE {spec['phase']}/4 — {spec['label']}]\n"
        f"{focus}"
        f"{retry_block}"
    )


def _collect_stream_text(result) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    return "".join(str(part) for part in result)


def _extract_section_blocks(text: str) -> dict[int, str]:
    """Split markdown into numbered section blocks keyed by section number."""
    source = str(text or "")
    matches = list(AI_ANALYSIS_SECTION_HEADING_RE.finditer(source))
    blocks: dict[int, str] = {}
    for index, match in enumerate(matches):
        number = int(match.group(1))
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        blocks[number] = source[match.start():end].strip()
    return blocks


def _phase_issue_count(text: str, spec: dict[str, Any]) -> int:
    missing = len([num for num in spec["sections"]
                   if num not in set(section_numbers_in_text(text))])
    return missing + len(validate_markdown_tables(text))


def _assemble_phase_outputs(phase_results: dict[int, dict[str, Any]]) -> str:
    parts = [
        str(phase_results[spec["phase"]].get("text") or "").strip()
        for spec in AI_ANALYSIS_PHASE_SPECS
        if str(phase_results.get(spec["phase"], {}).get("text") or "").strip()
    ]
    return "\n\n".join(parts).strip()


def generate_ai_analysis_phases(
    context: str,
    stream_callable,
    *,
    base_prompt: str | None = None,
    max_retries: int = 1,
) -> dict[str, Any]:
    """Generate the 10-section report in 4 sequential phases with validation.

    ``stream_callable(phase_prompt, meta)`` must return either the complete
    markdown string for the phase or an iterable of streamed chunks. It is
    called sequentially for phases 1–4; targeted retries re-call only the
    affected phase. The returned markdown gets an explicit incomplete warning
    appended when sections are still missing or a table is malformed/mid-row.
    """
    if not callable(stream_callable):
        raise TypeError("stream_callable must be callable")
    base = base_prompt or STOCK_MASTER_AI_PROMPT
    phase_results: dict[int, dict[str, Any]] = {}
    phase_calls: list[dict[str, Any]] = []

    for spec in AI_ANALYSIS_PHASE_SPECS:
        phase_prompt = build_ai_analysis_phase_prompt(base, spec)
        meta = {
            "phase": spec["phase"],
            "sections": tuple(spec["sections"]),
            "label": spec["label"],
            "is_retry": False,
            "attempt": 1,
            "retry_sections": [],
            "retry_reason": None,
        }
        phase_calls.append({"phase": spec["phase"], "is_retry": False,
                            "prompt": phase_prompt})
        raw = stream_callable(phase_prompt, meta)
        text = _collect_stream_text(raw).strip()
        phase_results[spec["phase"]] = {
            "phase": spec["phase"],
            "sections": list(spec["sections"]),
            "label": spec["label"],
            "text": text,
            "attempts": 1,
            "prompt": phase_prompt,
        }

    retries: list[dict[str, Any]] = []
    attempts_allowed = max(0, int(max_retries or 0))
    validation = validate_ai_analysis_report(
        _assemble_phase_outputs(phase_results)
    )
    for attempt in range(1, attempts_allowed + 1):
        if validation["is_complete"]:
            break
        missing = set(validation["missing_sections"])
        targets: list[tuple[dict[str, Any], list[int], bool]] = []
        for spec in AI_ANALYSIS_PHASE_SPECS:
            phase_number = spec["phase"]
            phase_missing = [num for num in spec["sections"] if num in missing]
            phase_table_issue = bool(validate_markdown_tables(
                phase_results[phase_number].get("text") or ""
            ))
            if phase_missing or phase_table_issue:
                targets.append((spec, phase_missing, phase_table_issue))
        if not targets and not validation["tables_valid"]:
            # Global table issue without a localized block: retry Section 4.
            targets.append((_phase_spec(2), [], True))

        for spec, phase_missing, phase_table_issue in targets:
            phase_number = spec["phase"]
            reasons: list[str] = []
            if phase_missing:
                reasons.append(
                    "ขาดหัวข้อ " + ", ".join(f"{num})" for num in phase_missing)
                )
            if phase_table_issue:
                reasons.append(
                    "ตาราง Markdown ไม่สมบูรณ์หรือถูกตัดกลางแถว (ทุกแถวต้องปิดด้วย |)"
                )
            reason = "; ".join(reasons) or "ผลลัพธ์ก่อนหน้าไม่ครบถ้วน"
            retry_prompt = build_ai_analysis_phase_prompt(
                base, spec, retry_sections=spec["sections"],
                retry_reason=reason,
            )
            retry_meta = {
                "phase": phase_number,
                "sections": tuple(spec["sections"]),
                "label": spec["label"],
                "is_retry": True,
                "attempt": attempt + 1,
                "retry_sections": list(spec["sections"]),
                "retry_reason": reason,
            }
            phase_calls.append({"phase": phase_number, "is_retry": True,
                                "prompt": retry_prompt})
            raw = stream_callable(retry_prompt, retry_meta)
            retry_text = _collect_stream_text(raw).strip()
            old_text = str(phase_results[phase_number].get("text") or "")
            new_text = old_text
            if retry_text:
                old_issues = _phase_issue_count(old_text, spec)
                retry_missing = [
                    num for num in spec["sections"]
                    if num not in set(section_numbers_in_text(retry_text))
                ]
                if not retry_missing and not validate_markdown_tables(retry_text):
                    new_text = retry_text
                else:
                    # Merge blocks from targeted retry without losing old sections.
                    merged_blocks = _extract_section_blocks(old_text)
                    retry_blocks = _extract_section_blocks(retry_text)
                    merged_blocks.update(retry_blocks)
                    if all(num in merged_blocks for num in spec["sections"]):
                        prefix = ""
                        old_matches = list(AI_ANALYSIS_SECTION_HEADING_RE.finditer(old_text))
                        if old_matches and old_matches[0].start() > 0:
                            prefix = old_text[:old_matches[0].start()].strip()
                        ordered = "\n\n".join(
                            merged_blocks[num].strip() for num in spec["sections"]
                        )
                        new_text = (prefix + "\n\n" + ordered).strip() if prefix else ordered
                    elif _phase_issue_count(retry_text, spec) <= old_issues:
                        new_text = retry_text
            if new_text != old_text:
                phase_results[phase_number]["text"] = new_text
                phase_results[phase_number]["attempts"] += 1
                phase_results[phase_number]["prompt"] = retry_prompt
            retries.append({
                "phase": phase_number,
                "attempt": attempt + 1,
                "reason": reason,
                "changed": new_text != old_text,
            })
        validation = validate_ai_analysis_report(
            _assemble_phase_outputs(phase_results)
        )

    markdown = _assemble_phase_outputs(phase_results)
    warnings: list[str] = []
    if not validation["is_complete"]:
        details: list[str] = []
        if validation["missing_sections"]:
            details.append(
                "ขาดหัวข้อ " + ", ".join(
                    f"{num})" for num in validation["missing_sections"]
                )
            )
        if validation["table_issues"]:
            first = validation["table_issues"][0]
            details.append(
                f"ตาราง Markdown ไม่สมบูรณ์ ({len(validation['table_issues'])} "
                f"แถว/จุด เช่นบรรทัด {first.get('line')}: {first.get('reason')})"
            )
        warning = AI_ANALYSIS_INCOMPLETE_PREFIX + " — " + " | ".join(details)
        warnings.append(warning)
        markdown = (markdown + "\n\n" + warning).strip()

    return {
        "markdown": markdown,
        "phases": [phase_results[spec["phase"]] for spec in AI_ANALYSIS_PHASE_SPECS],
        "validation": validation,
        "is_complete": bool(validation["is_complete"]),
        "complete": bool(validation["is_complete"]),
        "warnings": warnings,
        "retries": retries,
        "phase_calls": phase_calls,
        "phase_count": len(AI_ANALYSIS_PHASE_SPECS),
    }


def stream_local_ai_analysis_phase(
    context: str,
    base_url: str = LOCAL_DEFAULT_BASE_URL,
    model_name: str = LOCAL_DEFAULT_MODEL,
    prompt: str | None = None,
    expected_sections: tuple[int, ...] | None = None,
):
    """Stream one phase (no cross-phase auto-continue; retries are orchestrated)."""
    available = list_local_ai_models(base_url)
    actual_model = resolve_local_model(model_name, available)
    payload = _completion_payload(
        actual_model, context, prompt=prompt, stream=True,
        max_tokens=LOCAL_MAX_TOKENS,
    )
    checker = (
        (lambda text: _has_required_sections(text, expected_sections))
        if expected_sections else _has_all_ten_sections
    )
    yield from _stream_chat_completion(
        _chat_url(base_url),
        payload,
        None,
        lambda: run_local_ai_analysis(
            context, base_url=base_url, model_name=model_name, prompt=prompt,
        ),
        continuation_payload_builder=None,
        max_continuations=0,
        completion_checker=checker,
        emit_truncation_warning=False,
    )


def stream_deepseek_analysis_phase(
    context: str,
    api_key: str | None = None,
    model_name: str = DEEPSEEK_DEFAULT_MODEL,
    prompt: str | None = None,
    expected_sections: tuple[int, ...] | None = None,
):
    """Stream one DeepSeek phase (orchestrator handles validation/retries)."""
    key = (api_key or os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if not key:
        raise AIEngineError("ไม่พบ DEEPSEEK_API_KEY")
    if model_name not in DEEPSEEK_MODELS:
        raise AIEngineError(f"ไม่รองรับ DeepSeek model: {model_name}")
    max_tokens = DEEPSEEK_MAX_TOKENS.get(model_name, 8192)
    payload = _completion_payload(
        model_name, context, prompt=prompt, stream=True,
        max_tokens=max_tokens,
    )
    checker = (
        (lambda text: _has_required_sections(text, expected_sections))
        if expected_sections else _has_all_ten_sections
    )
    yield from _stream_chat_completion(
        DEEPSEEK_ENDPOINT,
        payload,
        {"Authorization": f"Bearer {key}",
         "Content-Type": "application/json"},
        lambda: run_deepseek_analysis(
            context, api_key=key, model_name=model_name, prompt=prompt,
        ),
        continuation_payload_builder=None,
        max_continuations=0,
        completion_checker=checker,
        emit_truncation_warning=False,
    )


def generate_local_ai_analysis_phases(
    context: str,
    *,
    base_url: str = LOCAL_DEFAULT_BASE_URL,
    model_name: str = LOCAL_DEFAULT_MODEL,
    prompt: str | None = None,
    on_phase=None,
    max_retries: int = 1,
) -> dict[str, Any]:
    """Convenience 4-phase Local AI runner (default model remains qwen4-35b-a3b)."""
    def _stream(phase_prompt: str, meta: dict[str, Any]):
        if callable(on_phase):
            on_phase(phase_prompt, meta)
        return "".join(stream_local_ai_analysis_phase(
            context, base_url=base_url, model_name=model_name,
            prompt=phase_prompt, expected_sections=tuple(meta["sections"]),
        ))
    return generate_ai_analysis_phases(
        context, _stream, base_prompt=prompt, max_retries=max_retries,
    )
