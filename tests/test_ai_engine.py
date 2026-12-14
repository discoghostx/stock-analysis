#!/usr/bin/env python
"""Mocked tests for Local AI and DeepSeek connectors (no network)."""

from __future__ import annotations

try:
    from unittest.mock import patch
except ImportError:  # pragma: no cover
    patch = None

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import ai_engine  # noqa: E402

failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  {'PASS' if condition else 'FAIL'}  {label}")
    if not condition:
        failures.append(label)
        if detail:
            print(f"        {detail}")


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def main() -> int:
    print("\n=== AI engine mocked tests ===")
    models = {"data": [
        {"id": "qwen/qwen4-35b-a3b"},
        {"id": "google/gemma-4-26b-a4b-qat"},
    ]}
    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse(models)):
        available = ai_engine.list_local_ai_models()
    check("local: GET /models returns exact model IDs",
          available == ["qwen/qwen4-35b-a3b", "google/gemma-4-26b-a4b-qat"],
          str(available))
    check("local: Qwen4 exact ID resolves to server ID",
          ai_engine.resolve_local_model("qwen/qwen4-35b-a3b", available)
          == "qwen/qwen4-35b-a3b")
    check("local: Gemma exact ID resolves to server ID",
          ai_engine.resolve_local_model("google/gemma-4-26b-a4b-qat", available)
          == "google/gemma-4-26b-a4b-qat")

    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs.get("json", {})
        return FakeResponse({"choices": [{"message": {"content": "ผลวิเคราะห์ Local"}}]})

    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse(models)), \
         patch.object(ai_engine.requests, "post", side_effect=fake_post):
        result = ai_engine.run_local_ai_analysis(
            "context", base_url="http://localhost:1234/v1",
            model_name="qwen/qwen4-35b-a3b",
        )
    check("local: POST chat/completions + model actual + markdown",
          captured["url"].endswith("/chat/completions")
          and captured["json"]["model"] == "qwen/qwen4-35b-a3b"
          and result["provider"] == "local_ai"
          and result["markdown"] == "ผลวิเคราะห์ Local",
          str(captured.get("json")))

    deep_captured = {}

    def fake_deep_post(url, **kwargs):
        deep_captured["url"] = url
        deep_captured["headers"] = kwargs.get("headers", {})
        deep_captured["json"] = kwargs.get("json", {})
        return FakeResponse({"choices": [{"message": {"content": "ผลวิเคราะห์ DeepSeek"}}]})

    with patch.object(ai_engine.requests, "post", side_effect=fake_deep_post):
        deep = ai_engine.run_deepseek_analysis(
            "context", api_key="test-key", model_name="deepseek-chat"
        )
    check("deepseek: endpoint/model/key + markdown",
          deep_captured["url"] == "https://api.deepseek.com/chat/completions"
          and deep_captured["headers"]["Authorization"] == "Bearer test-key"
          and deep_captured["json"]["model"] == "deepseek-chat"
          and deep["provider"] == "deepseek_api"
          and deep["markdown"] == "ผลวิเคราะห์ DeepSeek",
          str(deep_captured))
    check("deepseek: valid API model IDs only (chat/reasoner)",
          set(ai_engine.DEEPSEEK_MODELS) == {"deepseek-chat", "deepseek-reasoner"},
          str(ai_engine.DEEPSEEK_MODELS))
    check("local: exact model options + default qwen ID",
          list(ai_engine.LOCAL_MODEL_OPTIONS) == [
              "qwen/qwen4-35b-a3b", "google/gemma-4-26b-a4b-qat"]
          and ai_engine.LOCAL_DEFAULT_MODEL == "qwen/qwen4-35b-a3b",
          str(ai_engine.LOCAL_MODEL_OPTIONS))
    master_prompt = ai_engine.STOCK_MASTER_AI_PROMPT
    check("prompts: refined Stock Master AI 10-point framework + quick prompts",
          "Stock Master AI" in master_prompt
          and "ไม่มีข้อมูลในระบบ" in master_prompt
          and "Overview & Valuation Multiples + Fair Value models" in master_prompt
          and "2.1 Products/Segments/Customers" in master_prompt
          and "3.2 RPO" in master_prompt
          and "3.3 NDR" in master_prompt
          and "10-Year Dividend History" in master_prompt
          and "Pay Date = N/A" in master_prompt
          and "Technical Analysis" in master_prompt
          and "Candlestick, Volume, EMA 200, RSI 14, MACD" in master_prompt
          and "Latest News & Form 8-K Sentiment" in master_prompt
          and "Key Risks & Red Flags" in master_prompt
          and "Portfolio Fit & Entry Strategy" in master_prompt
          and "Core >10%/yr growth" in master_prompt
          and "Defensive counter-cyclical staples" in master_prompt
          and "Dividend >7% quality yield without value trap" in master_prompt
          and "Future Stock innovative double-growth with minimal allocation" in master_prompt
          and "Executive Bullet Points" in master_prompt
          and not hasattr(ai_engine, "QUICK_PROMPTS"),
          "refined prompt / quick prompts removal")

    prompt_captured = {}

    def fake_prompt_post(url, **kwargs):
        prompt_captured["json"] = kwargs.get("json", {})
        return FakeResponse({"choices": [{"message": {"content": "คำตอบ"}}]})

    with patch.object(ai_engine.requests, "post", side_effect=fake_prompt_post):
        ai_engine.run_local_ai_analysis(
            "context-data", prompt=ai_engine.STOCK_MASTER_AI_PROMPT,
            prior_response="คำตอบก่อนหน้า", follow_up="ถามต่อ",
        )
    prompt_messages = prompt_captured.get("json", {}).get("messages", [])
    check("prompt/follow-up: context + prompt + prior response + question",
          len(prompt_messages) == 4
          and prompt_messages[0]["role"] == "system"
          and "context-data" in prompt_messages[1]["content"]
          and "Stock Master AI" in prompt_messages[1]["content"]
          and prompt_messages[2] == {"role": "assistant", "content": "คำตอบก่อนหน้า"}
          and prompt_messages[3] == {"role": "user", "content": "ถามต่อ"},
          str(prompt_messages)[:800])

    auto_calls = []

    def fake_lms_run(command, **kwargs):
        auto_calls.append(command)
        return type("LMSResult", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    get_responses = [
        ConnectionError("server down"),
        FakeResponse({"data": [{"id": "qwen/qwen4-35b-a3b"}]}),
    ]

    def fake_auto_get(url, **kwargs):
        item = get_responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    auto_status: list[str] = []
    with patch.object(ai_engine.requests, "get", side_effect=fake_auto_get), \
         patch.object(ai_engine.subprocess, "run", side_effect=fake_lms_run):
        auto_ready = ai_engine.ensure_local_lm_ready(
            "http://localhost:1234/v1", "qwen/qwen4-35b-a3b",
            on_status=auto_status.append,
        )
    check("lms auto-start: runs lms server start --port 1234 then sees ready model",
          auto_ready.get("started_server") is True
          and auto_ready.get("loaded_model") is False
          and auto_calls == [["lms", "server", "start", "--port", "1234"]]
          and any("server" in msg for msg in auto_status)
          and any("ตรวจสอบ" in msg for msg in auto_status),
          str((auto_ready, auto_calls, auto_status)))

    active_calls = []

    def fake_active_run(command, **kwargs):
        active_calls.append(command)
        return type("LMSResult", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse({"data": [
                          {"id": "qwen/qwen4-35b-a3b"}]})), \
         patch.object(ai_engine.subprocess, "run", side_effect=fake_active_run):
        active_ready = ai_engine.ensure_local_lm_ready(
            "http://127.0.0.1:1234/v1", "qwen/qwen4-35b-a3b"
        )
    check("lms skip reload: target model already active -> no unload/load",
          active_ready.get("loaded_model") is False
          and active_ready.get("unloaded_all") is False
          and active_calls == [],
          str((active_ready, active_calls)))

    for target_model, expected_ctx in (
        ("qwen/qwen4-35b-a3b", "49152"),
        ("google/gemma-4-26b-a4b-qat", "65536"),
        ("other/local-model", "49152"),
    ):
        switch_calls = []

        def fake_switch_run(command, **kwargs):
            switch_calls.append(command)
            return type("LMSResult", (), {
                "returncode": 0, "stdout": "", "stderr": ""})()

        switch_status: list[str] = []
        with patch.object(ai_engine.requests, "get",
                          return_value=FakeResponse({"data": [
                              {"id": "old/model"}]})), \
             patch.object(ai_engine.subprocess, "run", side_effect=fake_switch_run):
            switched = ai_engine.ensure_local_lm_ready(
                "http://localhost:1234/v1", target_model,
                on_status=switch_status.append,
            )
        check(f"lms switch: {target_model} -> context {expected_ctx}",
              switched.get("loaded_model") is True
              and switched.get("context_length") == int(expected_ctx)
              and switch_calls == [
                  ["lms", "unload", "--all"],
                  ["lms", "load", target_model,
                   "--context-length", expected_ctx,
                   "--gpu", "max", "--yes"],
              ]
              and any("unload" in msg for msg in switch_status)
              and any("load" in msg and expected_ctx in msg
                      and "--gpu max" in msg for msg in switch_status),
              str((switched, switch_calls, switch_status)))

    def missing_lms_run(command, **kwargs):
        raise FileNotFoundError("lms not found")

    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse({"data": [{"id": "old/model"}]})), \
         patch.object(ai_engine.subprocess, "run", side_effect=missing_lms_run):
        try:
            ai_engine.ensure_local_lm_ready(
                "http://localhost:1234/v1", "qwen/qwen4-35b-a3b"
            )
            missing_error = ""
        except ai_engine.AIEngineError as exc:
            missing_error = str(exc)
    check("lms CLI missing: clear error message",
          "lms" in missing_error and "PATH" in missing_error,
          missing_error)

    unload_calls = []

    def fake_unload_run(command, **kwargs):
        unload_calls.append(command)
        return type("LMSResult", (), {
            "returncode": 0, "stdout": "unloaded", "stderr": ""})()

    with patch.object(ai_engine.subprocess, "run", side_effect=fake_unload_run):
        unloaded = ai_engine.unload_local_models("http://localhost:1234/v1")
    check("unload_local_models: runs lms unload --all",
          unloaded.get("unloaded_all") is True
          and unload_calls == [["lms", "unload", "--all"]],
          str((unloaded, unload_calls)))
    with patch.object(ai_engine.subprocess, "run",
                      side_effect=FileNotFoundError("lms not found")):
        unloaded_failed = ai_engine.unload_local_models("http://localhost:1234/v1")
    check("unload_local_models: ignores lms/unloaded errors safely",
          unloaded_failed.get("unloaded_all") is False
          and "error" in unloaded_failed,
          str(unloaded_failed))

    class FakeStreamResponse:
        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=True):
            yield 'data: {"choices":[{"delta":{"content":"สวัสดี "}}]}'
            yield 'data: {"choices":[{"delta":{"content":"ครับ"}}]}'
            yield "data: [DONE]"

    stream_captured = {}

    def fake_stream_post(url, **kwargs):
        stream_captured.update(kwargs)
        return FakeStreamResponse()

    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse(models)), \
         patch.object(ai_engine.requests, "post", side_effect=fake_stream_post):
        streamed_text = "".join(ai_engine.stream_local_ai_analysis(
            "context", prompt=ai_engine.STOCK_MASTER_AI_PROMPT,
        ))
    check("stream: local SSE chunks + stream=True payload",
          streamed_text == "สวัสดี ครับ"
          and stream_captured.get("stream") is True
          and stream_captured.get("json", {}).get("stream") is True,
          str((streamed_text, stream_captured.get("json", {}).get("stream"))))

    def fake_fallback_post(url, **kwargs):
        if kwargs.get("stream"):
            raise RuntimeError("stream unsupported")
        return FakeResponse({"choices": [{"message": {"content": "fallback answer"}}]})

    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse(models)), \
         patch.object(ai_engine.requests, "post", side_effect=fake_fallback_post):
        fallback_text = "".join(ai_engine.stream_local_ai_analysis("context"))
    check("stream: falls back cleanly to non-streaming", fallback_text == "fallback answer",
          str(fallback_text))

    class RawSSEResponse:
        def __init__(self, lines):
            self.encoding = "ISO-8859-1"
            self._lines = lines
            self.iter_calls = []

        def raise_for_status(self):
            return None

        def iter_lines(self, decode_unicode=True):
            self.iter_calls.append(decode_unicode)
            for line in self._lines:
                yield line.encode("utf-8")

    thai_text = "ผลวิเคราะห์ภาษาไทย: กำไรเติบโต 15.25%"
    raw_sse = RawSSEResponse([
        'data: ' + json.dumps(
            {"choices": [{"delta": {"content": thai_text}}]},
            ensure_ascii=False,
        ),
        "data: [DONE]",
    ])
    utf8_captured = {}

    def fake_utf8_post(url, **kwargs):
        utf8_captured["json"] = kwargs.get("json", {})
        return raw_sse

    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse(models)), \
         patch.object(ai_engine.requests, "post", side_effect=fake_utf8_post):
        utf8_text = "".join(ai_engine.stream_local_ai_analysis("context"))
    check("utf8: raw SSE bytes decode Thai cleanly + encoding set + max_tokens=24576",
          utf8_text == thai_text
          and raw_sse.encoding == "utf-8"
          and raw_sse.iter_calls == [False]
          and utf8_captured["json"].get("max_tokens") == 24576
          and utf8_captured["json"].get("stream") is True,
          str((utf8_text, raw_sse.encoding, raw_sse.iter_calls,
               utf8_captured.get("json", {}).get("max_tokens"))))

    for ds_model, expected_max_tokens in (
        ("deepseek-chat", 8192),
        ("deepseek-reasoner", 16384),
    ):
        ds_captured = {}
        ds_sse = RawSSEResponse([
            'data: ' + json.dumps(
                {"choices": [{"delta": {"content": "คำตอบดีพซีค"}}]},
                ensure_ascii=False,
            ),
            "data: [DONE]",
        ])

        def fake_ds_post(url, **kwargs):
            ds_captured.update(kwargs)
            return ds_sse

        with patch.object(ai_engine.requests, "post", side_effect=fake_ds_post):
            ds_text = "".join(ai_engine.stream_deepseek_analysis(
                "context", api_key="test-key", model_name=ds_model,
            ))
        check(f"deepseek: {ds_model} max_tokens={expected_max_tokens} + Thai UTF-8",
              ds_text == "คำตอบดีพซีค"
              and ds_captured.get("json", {}).get("max_tokens") == expected_max_tokens
              and ds_captured.get("stream") is True,
              str((ds_text, ds_captured.get("json", {}).get("max_tokens"))))

    length_sse = RawSSEResponse([
        'data: ' + json.dumps(
            {"choices": [{"delta": {"content": "เนื้อหาที่ถูกตัด"},
                          "finish_reason": "length"}]},
            ensure_ascii=False,
        ),
        "data: [DONE]",
    ])

    def fake_length_post(url, **kwargs):
        return length_sse

    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse(models)), \
         patch.object(ai_engine.requests, "post", side_effect=fake_length_post):
        length_text = "".join(ai_engine.stream_local_ai_analysis("context"))
    check("truncation: finish_reason=length yields Thai warning after SSE",
          "เนื้อหาที่ถูกตัด" in length_text
          and "⚠️ คำตอบถูกตัดเนื่องจากถึงขีดจำกัดความยาว" in length_text
          and "เขียนต่อจากหัวข้อล่าสุด" in length_text
          and "เพื่อต่อจนครบ 10 ข้อได้ทันที" in length_text,
          length_text)

    class RawJsonResponse:
        def __init__(self):
            self.encoding = "ISO-8859-1"
            self.content = json.dumps({
                "choices": [{
                    "message": {"content": "คำตอบภาษาไทยจาก JSON"},
                    "finish_reason": "length",
                }]
            }, ensure_ascii=False).encode("utf-8")

        def raise_for_status(self):
            return None

        def json(self):
            raise AssertionError("must parse UTF-8 content bytes, not response.json()")

    raw_json = RawJsonResponse()
    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse(models)), \
         patch.object(ai_engine.requests, "post", return_value=raw_json):
        raw_result = ai_engine.run_local_ai_analysis("context")
    check("non-stream JSON: content bytes decode Thai + finish_reason length warning",
          raw_json.encoding == "utf-8"
          and raw_result["markdown"].startswith("คำตอบภาษาไทยจาก JSON")
          and "⚠️ คำตอบถูกตัดเนื่องจากถึงขีดจำกัดความยาว" in raw_result["markdown"]
          and raw_result.get("finish_reason") == "length",
          str(raw_result))

    sections_1_to_9 = "".join(
        f"{idx}. Section {idx} content\n" for idx in range(1, 10)
    )
    continuation_text = "10. Executive Bullet Points\n- final answer"

    def _sse_packet(content, finish_reason):
        return RawSSEResponse([
            'data: ' + json.dumps({
                "choices": [{
                    "delta": {"content": content},
                    "finish_reason": finish_reason,
                }]
            }, ensure_ascii=False),
            "data: [DONE]",
        ])

    auto_posts = []
    auto_responses = [
        _sse_packet(sections_1_to_9, "length"),
        _sse_packet(continuation_text, "stop"),
    ]

    def fake_auto_continuation_post(url, **kwargs):
        auto_posts.append(kwargs)
        return auto_responses.pop(0)

    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse(models)), \
         patch.object(ai_engine.requests, "post",
                      side_effect=fake_auto_continuation_post):
        auto_text = "".join(ai_engine.stream_local_ai_analysis(
            "STOCK CONTEXT DATA", prompt="STOCK MASTER PROMPT",
        ))
    auto_second_messages = (
        auto_posts[1].get("json", {}).get("messages", [])
        if len(auto_posts) > 1 else []
    )
    auto_tail = sections_1_to_9[-ai_engine.CONTINUATION_TAIL_CHARS:]
    check("continuation: local auto-continues on finish_reason=length to section 10",
          len(auto_posts) == 2
          and auto_text == sections_1_to_9 + continuation_text
          and auto_posts[0]["json"].get("max_tokens") == 24576
          and auto_posts[1]["json"].get("max_tokens") == 24576
          and auto_posts[1]["json"].get("stream") is True
          and auto_second_messages[0] == {
              "role": "system", "content": ai_engine.SYSTEM_PROMPT}
          and "STOCK CONTEXT DATA" in auto_second_messages[1]["content"]
          and auto_second_messages[2]["content"] == auto_tail
          and len(auto_second_messages[2]["content"]) <= 3500
          and auto_second_messages[-1]["content"]
          == ai_engine.CONTINUATION_INSTRUCTION
          and ai_engine.TRUNCATION_WARNING not in auto_text,
          str((len(auto_posts), auto_second_messages, auto_text[-120:])))

    ds_auto_posts = []
    ds_auto_responses = [
        _sse_packet(sections_1_to_9, "length"),
        _sse_packet(continuation_text, "stop"),
    ]

    def fake_ds_auto_post(url, **kwargs):
        ds_auto_posts.append(kwargs)
        return ds_auto_responses.pop(0)

    with patch.object(ai_engine.requests, "post",
                      side_effect=fake_ds_auto_post):
        ds_auto_text = "".join(ai_engine.stream_deepseek_analysis(
            "STOCK CONTEXT DATA", api_key="test-key",
            model_name="deepseek-chat", prompt="STOCK MASTER PROMPT",
        ))
    check("continuation: DeepSeek auto-continues with chat max_tokens=8192",
          len(ds_auto_posts) == 2
          and ds_auto_text == sections_1_to_9 + continuation_text
          and ds_auto_posts[0]["json"].get("max_tokens") == 8192
          and ds_auto_posts[1]["json"].get("max_tokens") == 8192
          and ds_auto_posts[1]["json"]["messages"][-1]["content"]
          == ai_engine.CONTINUATION_INSTRUCTION,
          str((len(ds_auto_posts), ds_auto_posts[0]["json"].get("max_tokens"),
               ds_auto_text[-120:])))

    capped_posts = []
    capped_responses = [
        _sse_packet("1. Only first section\n", "length"),
        _sse_packet("2. Still truncated\n", "length"),
        _sse_packet("3. Still truncated again\n", "length"),
    ]

    def fake_capped_post(url, **kwargs):
        capped_posts.append(kwargs)
        return capped_responses.pop(0)

    with patch.object(ai_engine.requests, "get",
                      return_value=FakeResponse(models)), \
         patch.object(ai_engine.requests, "post", side_effect=fake_capped_post):
        capped_text = "".join(ai_engine.stream_local_ai_analysis("context"))
    check("continuation: at most 2 continuation turns then Thai warning",
          len(capped_posts) == 3
          and "1. Only first section" in capped_text
          and "3. Still truncated again" in capped_text
          and capped_text.endswith(ai_engine.TRUNCATION_WARNING),
          str((len(capped_posts), capped_text[-160:])))

    # Verify GPU max flag on actual lms load command via existing loop above.
    check("prompt: concise sections 1–3 (3–5 bullets) full detail 4–10",
          "compact bullets/tables" in ai_engine.STOCK_MASTER_AI_PROMPT
          and "concise" in ai_engine.STOCK_MASTER_AI_PROMPT
          and "ข้อ 1) ถึง 3)" in ai_engine.STOCK_MASTER_AI_PROMPT
          and "3–5 bullet points" in ai_engine.STOCK_MASTER_AI_PROMPT
          and "คงรายละเอียดเต็ม" in ai_engine.STOCK_MASTER_AI_PROMPT,
          ai_engine.STOCK_MASTER_AI_PROMPT[:900])
    lang_rule = (
        "ใช้ภาษาไทยและศัพท์การเงินภาษาอังกฤษมาตรฐานเท่านั้น "
        "ห้ามแทรกตัวอักษรจีน ญี่ปุ่น หรือเกาหลีโดยเด็ดขาด"
    )
    check("prompt: Thai-only language rule blocks Chinese/Japanese/Korean",
          lang_rule in ai_engine.SYSTEM_PROMPT
          and lang_rule in ai_engine.STOCK_MASTER_AI_PROMPT,
          ai_engine.SYSTEM_PROMPT)

    print("\n=== RESULT ===")
    if failures:
        print(f"FAILED — {len(failures)} ปัญหา")
        return 1
    print("PASS — AI engine mocked tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
