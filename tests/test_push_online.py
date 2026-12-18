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


def test_last_update_text_ddmmyy_hhmm_bangkok_and_errors(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return _cp(cmd, 0, "1700000000\n", "")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    text = app.push_online_last_update_text(repo_root=ROOT)
    # 1700000000 UTC = 2023-11-15 05:13:20 Asia/Bangkok
    assert text == "Update 15/11/23 (05:13)"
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
        assert app.push_online_last_update_text(repo_root=ROOT) == "Update --"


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


def test_check_db_ok_checkpoint_and_integrity_failures_block_before_git(monkeypatch, tmp_path):
    # Real temp SQLite DB -> wal_checkpoint(TRUNCATE) + integrity_check ok
    good = tmp_path / "good.db"
    conn = sqlite3.connect(good)
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.execute("INSERT INTO t VALUES (1)")
    conn.commit()
    conn.close()
    ok, msg = app.push_online_check_db(good)
    assert ok is True
    assert "wal_checkpoint(TRUNCATE) = ok" in msg and "integrity_check = ok" in msg

    class _Cur:
        def __init__(self, rows):
            self._rows = rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _Conn:
        def __init__(self, checkpoint=(0, 0, 0), integrity="ok"):
            self.checkpoint = checkpoint
            self.integrity = integrity

        def execute(self, sql, *a, **k):
            if "wal_checkpoint" in sql:
                return _Cur([self.checkpoint])
            if "integrity_check" in sql:
                return _Cur([(self.integrity,)])
            return _Cur([])

        def close(self):
            pass

    real_connect = app.sqlite3.connect

    # corrupt integrity -> stop immediately, no git add at all
    corrupt = tmp_path / "stock_analysis.db"
    corrupt.write_bytes(b"not a sqlite db")
    git_calls = []
    monkeypatch.setattr(app.subprocess, "run",
                        lambda cmd, **kw: git_calls.append((cmd, kw)))
    monkeypatch.setattr(app.sqlite3, "connect",
                        lambda *a, **k: _Conn(integrity="corrupt: bad page"))
    try:
        ok2, msg2 = app.push_online_check_db(corrupt)
        res = app.push_online_perform(repo_root=tmp_path, db_path=corrupt)
    finally:
        monkeypatch.setattr(app.sqlite3, "connect", real_connect)
    assert ok2 is False
    assert "ตรวจสอบความสมบูรณ์ของฐานข้อมูลไม่ผ่าน" in msg2
    assert "integrity_check = corrupt: bad page" in msg2
    assert "หยุด Push Online" in msg2
    assert res["ok"] is False and res["status"] == "db_check_failed"
    assert res["steps"][0]["status"] == "✗"
    assert [s["status"] for s in res["steps"][1:]] == ["–", "–", "–"]
    assert git_calls == []

    # wal_checkpoint busy != 0 -> stop before integrity / git too
    monkeypatch.setattr(app.sqlite3, "connect",
                        lambda *a, **k: _Conn(checkpoint=(1, 5, 2)))
    try:
        ok3, msg3 = app.push_online_check_db(corrupt)
    finally:
        monkeypatch.setattr(app.sqlite3, "connect", real_connect)
    assert ok3 is False
    assert "wal_checkpoint(TRUNCATE) ไม่ผ่าน" in msg3 and "busy=1" in msg3
    assert "หยุด Push Online" in msg3


def test_push_success_allowlist_only_with_checklist_and_timeouts(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "push_online_check_db",
                        lambda db: (True, "wal_checkpoint(TRUNCATE) = ok · integrity_check = ok"))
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
        if cmd[1] in ("add", "commit", "push"):
            return _cp(cmd, 0)
        raise AssertionError(f"unexpected git command: {cmd}")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    res = app.push_online_perform(repo_root=tmp_path, timeout=45)
    assert res["ok"] is True and res["status"] == "pushed"
    assert "Push Online สำเร็จ" in res["message"]
    assert res["files"] == ["data/logos/SNDK.png", "data/stock_analysis.db"]
    assert [s["status"] for s in res["steps"]] == ["✓", "✓", "✓", "✓"]
    assert [s["key"] for s in res["steps"]] == ["db_check", "stage", "commit", "push"]
    steps = [c[0][1] for c in calls]
    assert steps == ["status", "add", "commit", "push"]
    add_cmd, commit_cmd, push_cmd = calls[1][0], calls[2][0], calls[3][0]
    assert add_cmd == ["git", "add", "--", "data/logos/SNDK.png", "data/stock_analysis.db"]
    assert commit_cmd[:3] == ["git", "commit", "-m"]
    assert commit_cmd[-3:] == ["--", "data/logos/SNDK.png", "data/stock_analysis.db"]
    assert push_cmd == ["git", "push"]
    for cmd, _ in calls:
        assert "-A" not in cmd and "--force" not in cmd and "-f" not in cmd
        assert "src/app.py" not in cmd and "tests/test_app_ui.py" not in cmd


def test_push_no_changes_reports_up_to_date_with_dash_steps(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "push_online_check_db",
                        lambda db: (True, "wal_checkpoint(TRUNCATE) = ok · integrity_check = ok"))
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(list(cmd))
        return _cp(cmd, 0, "", "")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    res = app.push_online_perform(repo_root=tmp_path)
    assert res["ok"] is True and res["status"] == "up_to_date"
    assert "ข้อมูลเป็นปัจจุบันแล้ว" in res["message"]
    assert [c[1] for c in calls] == ["status"]
    assert [s["status"] for s in res["steps"]] == ["✓", "–", "–", "–"]


@pytest.mark.parametrize("fail_step,mode", [
    ("commit", "rc"), ("commit", "timeout"),
])
def test_commit_failure_or_timeout_unstages_only_added_data_files(monkeypatch, tmp_path, fail_step, mode):
    monkeypatch.setattr(app, "push_online_check_db",
                        lambda db: (True, "wal_checkpoint(TRUNCATE) = ok · integrity_check = ok"))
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
    assert [s["status"] for s in res["steps"]] == ["✓", "✓", "✗", "–"]
    reset_calls = [c for c in calls if c[0][1] == "reset"]
    assert len(reset_calls) == 1
    reset_cmd = reset_calls[0][0]
    assert reset_cmd == ["git", "reset", "-q", "HEAD", "--",
                         "data/logos/NEW.png", "data/stock_analysis.db"]
    assert reset_calls[0][1].get("timeout") == 30
    assert "src/" not in " ".join(reset_cmd) and "-A" not in reset_cmd and "--force" not in reset_cmd


@pytest.mark.parametrize("mode", ["rc", "timeout"])
def test_push_failure_keeps_local_commit_and_shows_fix_command(monkeypatch, tmp_path, mode):
    monkeypatch.setattr(app, "push_online_check_db",
                        lambda db: (True, "wal_checkpoint(TRUNCATE) = ok · integrity_check = ok"))
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), dict(kwargs)))
        step = cmd[1]
        if step == "status":
            return _cp(cmd, 0, " M data/stock_analysis.db\0", "")
        if step == "push":
            if mode == "timeout":
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout"))
            return _cp(cmd, 1, "", "fatal: authentication failed")
        return _cp(cmd, 0, "", "")

    monkeypatch.setattr(app.subprocess, "run", fake_run)
    res = app.push_online_perform(repo_root=tmp_path, timeout=30)
    assert res["ok"] is False
    assert res["status"] == f"git_push_{'timeout' if mode == 'timeout' else 'failed'}"
    assert "ไม่ย้อน commit" in res["message"]
    assert "git push origin master" in res["message"]
    assert [s["status"] for s in res["steps"]] == ["✓", "✓", "✓", "✗"]
    assert "git push origin master" in res["steps"][3]["detail"]
    # push failure MUST NOT reset / undo the local commit or unstage
    assert not any(c[0][1] == "reset" for c in calls)
    assert "src/" not in " ".join(c[0][1] for c in calls)


def test_read_only_sidebar_hides_button_but_shows_update_label(monkeypatch):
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
    assert any(t == "Update 15/11/23 (05:13)" for t in sidebar_caps), sidebar_caps

    monkeypatch.setattr(app.subprocess, "run",
                        lambda cmd, **kw: _cp(cmd, 128, "", "fatal: no git"))
    at_err = AppTest.from_file(str(ROOT / "src" / "app.py"), default_timeout=120)
    at_err.run()
    assert len(at_err.exception) == 0
    err_caps = [str(c.value) for c in at_err.sidebar.caption]
    assert any(t == "Update --" for t in err_caps), err_caps
    assert "Push Online" not in [str(b.label) for b in at_err.sidebar.button]


def test_desktop_sidebar_single_click_hides_confirm_and_renders_checklist(monkeypatch):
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
        if cmd[1] in ("add", "commit", "push"):
            return _cp(cmd, 0, "", "")
        raise AssertionError(f"unexpected git command: {cmd}")

    monkeypatch.setattr(app.subprocess, "run", fake_run)

    # Intercept ONLY push_online_check_db's sqlite3.connect(..., timeout=30)
    # so no real PRAGMA wal_checkpoint ever runs on data/stock_analysis.db.
    class _Cur:
        def __init__(self, rows):
            self._rows = rows

        def fetchone(self):
            return self._rows[0] if self._rows else None

    class _CheckConn:
        def execute(self, sql, *a, **k):
            if "wal_checkpoint" in sql:
                return _Cur([(0, 0, 0)])
            if "integrity_check" in sql:
                return _Cur([("ok",)])
            return _Cur([])

        def close(self):
            pass

    real_connect = app.sqlite3.connect

    def guarded_connect(path, *args, **kwargs):
        if kwargs.get("timeout") == 30 and str(path).replace("\\", "/").endswith(
            "/data/stock_analysis.db"
        ):
            return _CheckConn()
        return real_connect(path, *args, **kwargs)

    monkeypatch.setattr(app.sqlite3, "connect", guarded_connect)
    at = AppTest.from_file(str(ROOT / "src" / "app.py"), default_timeout=120)
    at.run()
    assert len(at.exception) == 0, [str(e.value)[:200] for e in at.exception][:3]
    assert any(str(c.value) == "Update 15/11/23 (05:13)" for c in at.sidebar.caption)
    btn_push = next((b for b in at.sidebar.button if str(b.label) == "Push Online"), None)
    assert btn_push is not None and not btn_push.disabled
    sidebar_caps = [str(c.value) for c in at.sidebar.caption]
    assert any("Allowlist (เท่านั้น): data/stock_analysis.db และ data/logos/*.png" in t
               for t in sidebar_caps), sidebar_caps
    assert any("data/stock_analysis.db" in t and t.startswith("• ") for t in sidebar_caps)
    assert any("data/logos/NEWLOGO.png" in t and t.startswith("• ") for t in sidebar_caps)
    assert not any(c[1] in {"add", "commit", "push"} for c in git_calls if len(c) > 1)

    btn_push.click()
    at.run()
    assert len(at.exception) == 0, [str(e.value)[:200] for e in at.exception][:3]
    mutating = [c for c in git_calls if len(c) > 1 and c[1] in {"add", "commit", "push"}]
    assert [c[1] for c in mutating] == ["add", "commit", "push"]  # single click, no step 2
    labels = [str(b.label) for b in at.sidebar.button]
    assert "Push Online" in labels
    assert not any("ยืนยันขั้น" in label or "ยกเลิก" in label for label in labels)
    md = " ".join(str(item.value) for item in at.sidebar.markdown)
    assert "Push Online — Checklist ผลลัพธ์" in md
    assert "✓ wal_checkpoint + ตรวจ DB integrity" in md
    assert "✓ git commit" in md
    assert "✓ git push" in md
    success = " ".join(str(item.value) for item in at.sidebar.success)
    assert "Push Online สำเร็จ" in success
    for cmd in mutating:
        assert "-A" not in cmd and "--force" not in cmd and "-f" not in cmd
        assert "src/app.py" not in cmd and "tests/" not in " ".join(cmd)

    # Failure checklist rendering (✗ push + fix command) and no commit rollback claim.
    at.session_state[app._PUSH_ONLINE_RESULT_KEY] = {
        "ok": False, "status": "git_push_failed",
        "message": "Push Online ไม่สำเร็จ: git push ล้มเหลว — commit ถูกสร้างในเครื่องแล้ว "
                   "(ไม่ย้อน commit ทิ้ง); กรุณารัน `git push origin master`",
        "files": ["data/stock_analysis.db"],
        "steps": [
            {"key": "db_check", "label": "wal_checkpoint + ตรวจ DB integrity",
             "status": "✓", "detail": "ok"},
            {"key": "stage", "label": "ตรวจและ stage data/stock_analysis.db และ data/logos/*.png",
             "status": "✓", "detail": "stage แล้ว data/stock_analysis.db"},
            {"key": "commit", "label": "git commit", "status": "✓", "detail": "commit ok"},
            {"key": "push", "label": "git push", "status": "✗",
             "detail": "git push ล้มเหลว — รันเอง: git push origin master"},
        ],
    }
    at.run()
    md_fail = " ".join(str(item.value) for item in at.sidebar.markdown)
    assert "✗ git push" in md_fail and "git push origin master" in md_fail
    warns = " ".join(str(item.value) for item in at.sidebar.warning)
    assert "Push Online ไม่สำเร็จ" in warns and "git push origin master" in warns

    # While running flag is set, button is locked/disabled for double-click protection.
    before_locked = len([c for c in git_calls if len(c) > 1 and c[1] in {"add", "commit", "push"}])
    at.session_state[app._PUSH_ONLINE_RUNNING_KEY] = True
    at.run()
    btn_locked = next((b for b in at.sidebar.button if str(b.label) == "Push Online"), None)
    assert btn_locked is not None and btn_locked.disabled is True
    locked_caps = [str(c.value) for c in at.sidebar.caption]
    assert any("ปุ่ม Push Online ถูกล็อกชั่วคราว" in t for t in locked_caps)
    after_locked = len([c for c in git_calls if len(c) > 1 and c[1] in {"add", "commit", "push"}])
    assert after_locked == before_locked


def test_cache_key_uses_db_fingerprint(tmp_path, monkeypatch):
    db = tmp_path / "stock_analysis.db"
    db.write_bytes(b"x" * 10)
    monkeypatch.setattr(app, "DEFAULT_DB_PATH", db)
    fp1 = app._db_cache_fingerprint()
    st1 = db.stat()
    assert fp1 == (st1.st_mtime_ns, st1.st_size)

    calls = []

    @app.cache_data_with_db_fingerprint(show_spinner=False)
    def sample(value: str) -> str:
        calls.append(value)
        return f"{value}-{len(calls)}"

    assert sample("a") == "a-1"
    assert sample("a") == "a-1"  # same DB fingerprint -> cache hit
    assert calls == ["a"]
    assert callable(getattr(sample, "clear", None))

    db.write_bytes(b"x" * 20)  # same mtime possible, size differs -> new key
    fp2 = app._db_cache_fingerprint()
    assert fp2 != fp1
    assert sample("a") == "a-2"
    assert calls == ["a", "a"]
