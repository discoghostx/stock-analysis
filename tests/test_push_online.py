"""Tests for sidebar Push Online (mocked subprocess — never runs real git add/commit/push)."""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.app as app  # noqa: E402


def _cp(cmd, rc=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(cmd, rc, stdout=stdout, stderr=stderr)


def _no_network_env(monkeypatch):
    for key in (
        "STOCK_APP_SKIP_MACRO_REFRESH", "STOCK_APP_SKIP_YAHOO_PORTFOLIO_REFRESH",
        "STOCK_APP_SKIP_YAHOO_SNAPSHOT", "STOCK_APP_SKIP_ADR_SYNC",
        "STOCK_APP_SKIP_MARKET_TICKER_STRIP", "STOCK_APP_SKIP_MARKET_HEATMAP",
        "STOCK_APP_SKIP_NEWS", "STOCK_APP_SKIP_PRICE_HISTORY",
    ):
        monkeypatch.setenv(key, "1")


def test_last_update_text_bangkok_timezone_and_errors(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return _cp(cmd, 0, "1700000000\n", "")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    text = app.push_online_last_update_text(repo_root=ROOT)
    # 1700000000 UTC = 2023-11-14 22:13:20 UTC = 2023-11-15 05:13:20 Asia/Bangkok
    assert text == "Push Online ครั้งสุดท้าย 15 11 23"
    cmd, kwargs = calls[0]
    assert cmd == ["git", "log", "-1", "--format=%ct", "--",
                   "data/stock_analysis.db", "data/logos"]
    assert kwargs.get("timeout") == app.PUSH_ONLINE_GIT_TIMEOUT_SECONDS == 120
    assert kwargs.get("cwd") == str(ROOT)

    for outcome in ("rc1", "empty", "timeout", "notfound"):
        def fake(cmd, _o=outcome, **kwargs):
            if _o == "rc1":
                return _cp(cmd, 128, "", "fatal: not a git repository")
            if _o == "empty":
                return _cp(cmd, 0, "\n", "")
            if _o == "timeout":
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=120)
            raise FileNotFoundError("git")

        monkeypatch.setattr(app.subprocess, "run", fake)
        assert app.push_online_last_update_text(repo_root=ROOT) == "Push Online ครั้งสุดท้าย --"


def test_allowlist_helpers_and_porcelain_parsing(tmp_path):
    (tmp_path / "data" / "logos").mkdir(parents=True)
    (tmp_path / "data" / "stock_analysis.db").write_bytes(b"x")
    (tmp_path / "data" / "logos" / "AAPL.png").write_bytes(b"x")
    (tmp_path / "data" / "logos" / "note.txt").write_bytes(b"x")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_bytes(b"x")
    files = app.push_online_allowlist_files(repo_root=tmp_path)
    assert files == ["data/stock_analysis.db", "data/logos/AAPL.png"]
    assert app.PUSH_ONLINE_ALLOWLIST_PATTERNS == ("data/stock_analysis.db", "data/logos/*.png")
    assert app._push_online_is_allowlisted("data/stock_analysis.db")
    assert app._push_online_is_allowlisted("data/logos/NEW.png")
    assert not app._push_online_is_allowlisted("data/logos/NEW.jpg")
    assert not app._push_online_is_allowlisted("src/app.py")
    assert not app._push_online_is_allowlisted("tests/test_app_ui.py")
    parsed = app._push_online_parse_porcelain(
        " M data/stock_analysis.db\0?? data/logos/NEW.png\0 M src/app.py\0"
        "?? data/logos/readme.txt\0?? tests/test_push_online.py\0"
    )
    assert parsed == ["data/logos/NEW.png", "data/stock_analysis.db"]


def test_check_db_ok_and_integrity_failure_blocks_before_git(monkeypatch, tmp_path):
    # Real temp SQLite DB -> checkpoint + integrity_check ok
    good = tmp_path / "good.db"
    conn = sqlite3.connect(good)
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()
    ok, msg = app.push_online_check_db(good)
    assert ok is True and "integrity_check = ok" in msg

    # Corrupt / non-ok integrity_check -> stop immediately, no git add at all
    corrupt = tmp_path / "stock_analysis.db"
    corrupt.write_bytes(b"not a sqlite db")

    class _Cur:
        def __init__(self, rows):
            self._rows = rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _Conn:
        def execute(self, sql, *a, **k):
            if "wal_checkpoint" in sql:
                return _Cur([(0, 0, 0)])
            if "integrity_check" in sql:
                return _Cur([("corrupt: bad page",)])
            return _Cur([])

        def close(self):
            pass

    real_connect = app.sqlite3.connect
    monkeypatch.setattr(app.sqlite3, "connect", lambda *a, **k: _Conn())
    try:
        ok2, msg2 = app.push_online_check_db(corrupt)
    finally:
        monkeypatch.setattr(app.sqlite3, "connect", real_connect)
    assert ok2 is False
    assert "ตรวจสอบความสมบูรณ์ของฐานข้อมูลไม่ผ่าน" in msg2
    assert "integrity_check = corrupt: bad page" in msg2
    assert "หยุด Push Online" in msg2

    git_calls = []
    monkeypatch.setattr(app.subprocess, "run",
                        lambda cmd, **kw: git_calls.append((cmd, kw)))
    monkeypatch.setattr(app.sqlite3, "connect", lambda *a, **k: _Conn())
    try:
        res = app.push_online_perform(repo_root=tmp_path, db_path=corrupt)
    finally:
        monkeypatch.setattr(app.sqlite3, "connect", real_connect)
    assert res["ok"] is False and res["status"] == "db_check_failed"
    assert "หยุด Push Online" in res["message"]
    assert git_calls == []  # never reaches git add/commit/push


def test_push_success_allowlist_only_with_timeouts(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "push_online_check_db", lambda db: (True, "integrity_check = ok"))
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), dict(kwargs)))
        assert kwargs.get("timeout") == 45
        if cmd[1] == "status":
            assert cmd[:5] == ["git", "status", "--porcelain", "-z", "--"]
            assert "data/stock_analysis.db" in cmd and "data/logos/*.png" in cmd
            assert not any("src" in p or "tests" in p for p in cmd)
            return _cp(cmd, 0,
                       " M data/stock_analysis.db\0?? data/logos/SNDK.png\0 M src/app.py\0", "")
        if cmd[1] == "add":
            return _cp(cmd, 0)
        if cmd[1] == "commit":
            return _cp(cmd, 0)
        if cmd[1] == "push":
            return _cp(cmd, 0)
        raise AssertionError(f"unexpected git command: {cmd}")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    res = app.push_online_perform(repo_root=tmp_path, timeout=45)
    assert res["ok"] is True and res["status"] == "pushed"
    assert "Push Online สำเร็จ" in res["message"]
    assert res["files"] == ["data/logos/SNDK.png", "data/stock_analysis.db"]
    steps = [c[0][1] for c in calls]
    assert steps == ["status", "add", "commit", "push"]
    add_cmd = calls[1][0]
    commit_cmd = calls[2][0]
    push_cmd = calls[3][0]
    assert add_cmd == ["git", "add", "--", "data/logos/SNDK.png", "data/stock_analysis.db"]
    assert commit_cmd[:3] == ["git", "commit", "-m"]
    assert commit_cmd[-3:] == ["--", "data/logos/SNDK.png", "data/stock_analysis.db"]
    assert push_cmd == ["git", "push"]
    for cmd, _ in calls:
        assert "-A" not in cmd and "--force" not in cmd and "-f" not in cmd
        assert "src/app.py" not in cmd and "tests/test_app_ui.py" not in cmd


def test_push_no_changes_reports_up_to_date_no_empty_commit(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "push_online_check_db", lambda db: (True, "integrity_check = ok"))
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return _cp(cmd, 0, "", "")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    res = app.push_online_perform(repo_root=tmp_path)
    assert res["ok"] is True and res["status"] == "up_to_date"
    assert "ข้อมูลเป็นปัจจุบันแล้ว" in res["message"]
    assert [c[1] for c in calls] == ["status"]  # no add / commit / push


@pytest.mark.parametrize("fail_step,mode", [
    ("commit", "rc"), ("commit", "timeout"),
    ("push", "rc"), ("push", "timeout"),
])
def test_push_failure_or_timeout_unstages_only_added_data_files(monkeypatch, tmp_path, fail_step, mode):
    monkeypatch.setattr(app, "push_online_check_db", lambda db: (True, "integrity_check = ok"))
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), dict(kwargs)))
        step = cmd[1]
        if step == "status":
            return _cp(cmd, 0, " M data/stock_analysis.db\0?? data/logos/NEW.png\0", "")
        if step == "reset":
            return _cp(cmd, 0)
        if step == fail_step:
            if mode == "timeout":
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))
            return _cp(cmd, 1, "", "fatal: simulated failure")
        return _cp(cmd, 0, "", "")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    res = app.push_online_perform(repo_root=tmp_path, timeout=30)
    assert res["ok"] is False
    assert res["status"] == f"git_{fail_step}_{'timeout' if mode == 'timeout' else 'failed'}"
    assert "Push Online ไม่สำเร็จ" in res["message"]
    assert "ยกเลิกการ stage เฉพาะไฟล์ข้อมูล" in res["message"]
    if mode == "timeout":
        assert "ใช้เวลานานเกินกำหนด" in res["message"]
    assert res["files"] == ["data/logos/NEW.png", "data/stock_analysis.db"]
    reset_calls = [c for c in calls if c[0][1] == "reset"]
    assert len(reset_calls) == 1
    reset_cmd = reset_calls[0][0]
    assert reset_cmd == ["git", "reset", "-q", "HEAD", "--",
                         "data/logos/NEW.png", "data/stock_analysis.db"]
    assert reset_calls[0][1].get("timeout") == 30
    assert "src/" not in " ".join(reset_cmd) and "-A" not in reset_cmd and "--force" not in reset_cmd


def test_read_only_sidebar_hides_button_but_shows_last_update(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("STOCK_APP_READ_ONLY", "1")
    _no_network_env(monkeypatch)
    monkeypatch.setattr(app.subprocess, "run",
                        lambda cmd, **kw: _cp(cmd, 0, "1700000000\n", ""))
    at = AppTest.from_file(str(ROOT / "src" / "app.py"), default_timeout=120)
    at.run()
    assert len(at.exception) == 0, [str(e.value)[:200] for e in at.exception][:3]
    sidebar_buttons = [str(b.label) for b in at.sidebar.button]
    assert "Push Online" not in sidebar_buttons
    sidebar_caps = [str(c.value) for c in at.sidebar.caption]
    assert any(t == "Push Online ครั้งสุดท้าย 15 11 23" for t in sidebar_caps), sidebar_caps

    # git error/empty -> 'Push Online ครั้งสุดท้าย --' (no crash)
    monkeypatch.setattr(app.subprocess, "run",
                        lambda cmd, **kw: _cp(cmd, 128, "", "fatal: no git"))
    at_err = AppTest.from_file(str(ROOT / "src" / "app.py"), default_timeout=120)
    at_err.run()
    assert len(at_err.exception) == 0
    err_caps = [str(c.value) for c in at_err.sidebar.caption]
    assert any(t == "Push Online ครั้งสุดท้าย --" for t in err_caps), err_caps
    assert "Push Online" not in [str(b.label) for b in at_err.sidebar.button]


def test_desktop_sidebar_button_exists_and_requires_two_step_confirm(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("STOCK_APP_READ_ONLY", raising=False)
    _no_network_env(monkeypatch)
    git_calls = []

    def fake_run(cmd, **kwargs):
        git_calls.append(list(cmd))
        assert kwargs.get("timeout")
        if cmd[1] == "log":
            return _cp(cmd, 0, "1700000000\n", "")
        if cmd[1] == "status":
            return _cp(cmd, 0,
                       " M data/stock_analysis.db\0?? data/logos/NEWLOGO.png\0", "")
        raise AssertionError(f"must NOT run mutating git before 2-step confirm: {cmd}")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    at = AppTest.from_file(str(ROOT / "src" / "app.py"), default_timeout=120)
    at.run()
    assert len(at.exception) == 0, [str(e.value)[:200] for e in at.exception][:3]
    btn_push = next((b for b in at.sidebar.button if str(b.label) == "Push Online"), None)
    assert btn_push is not None
    btn_push.click()
    at.run()
    assert len(at.exception) == 0
    labels_step1 = [str(b.label) for b in at.sidebar.button]
    assert "ยืนยันขั้นที่ 1/2 — ตรวจสอบรายการไฟล์" in labels_step1
    assert "ยืนยันขั้นที่ 2/2 — Push Online จริง" not in labels_step1  # first click alone must not reach execute
    caps_step1 = [str(c.value) for c in at.sidebar.caption]
    assert any("Allowlist (เท่านั้น): data/stock_analysis.db และ data/logos/*.png" in t
               for t in caps_step1), caps_step1
    assert any("data/stock_analysis.db" in t and t.startswith("• ") for t in caps_step1)
    assert any("data/logos/NEWLOGO.png" in t and t.startswith("• ") for t in caps_step1)

    btn_step1 = next(b for b in at.sidebar.button
                     if str(b.label) == "ยืนยันขั้นที่ 1/2 — ตรวจสอบรายการไฟล์")
    btn_step1.click()
    at.run()
    assert len(at.exception) == 0
    labels_step2 = [str(b.label) for b in at.sidebar.button]
    assert "ยืนยันขั้นที่ 2/2 — Push Online จริง" in labels_step2
    warns = [str(w.value) for w in at.sidebar.warning]
    assert any("PRAGMA wal_checkpoint(TRUNCATE)" in w and "PRAGMA integrity_check" in w
               and "ไม่รวม src/ หรือ tests/" in w for w in warns), warns
    # Browsing confirm steps must never run add/commit/push/reset
    mutating = [c for c in git_calls if len(c) > 1 and c[1] in {"add", "commit", "push", "reset"}]
    assert mutating == []
