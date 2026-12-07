"""Cloud subscription logins stay off the workstation path unless marked."""

import json
import os
from pathlib import Path
import stat
import subprocess
import threading

import pytest


SECRET = "refresh-sentinel-do-not-print"


def _auth(refresh=SECRET, mode="chatgpt"):
    return json.dumps({
        "auth_mode": mode,
        "tokens": {"access_token": "access-sentinel", "refresh_token": refresh},
        "last_refresh": "2026-12-01T00:00:00Z",
    })


def test_workstation_claude_keeps_its_login_and_api_key(monkeypatch):
    from llmjury.subscription_auth import claude_auth_error, claude_child_env

    monkeypatch.delenv("LLMJURY_CURSOR_CLOUD", raising=False)
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "workstation-key")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "optional-token")
    env = claude_child_env()
    assert "CLAUDECODE" not in env
    assert env["ANTHROPIC_API_KEY"] == "workstation-key"
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "optional-token"
    assert claude_auth_error() is None


def test_cloud_claude_requires_the_subscription_token_and_drops_api_keys(monkeypatch):
    from llmjury.backends import ClaudeBackend
    from llmjury.subscription_auth import claude_auth_error, claude_child_env

    monkeypatch.setenv("LLMJURY_CURSOR_CLOUD", "1")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "bearer-should-not-leak")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)

    calls = []

    def runner(cmd, **kw):
        calls.append(kw)
        return subprocess.CompletedProcess(cmd, 0, "should-not-run", "")

    import contextlib
    import io
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert ClaudeBackend(runner=runner).complete("opus", "write add", n=1) == [""]
    assert calls == []
    text = err.getvalue()
    assert "CLAUDE_CODE_OAUTH_TOKEN" in text
    assert "sk-should-not-leak" not in text
    assert claude_auth_error()
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "oauth-token-value")
    assert claude_auth_error() is None
    env = claude_child_env()
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-token-value"
    assert "ANTHROPIC_API_KEY" not in env
    assert "ANTHROPIC_AUTH_TOKEN" not in env
    assert "CLAUDECODE" not in env


def test_cloud_claude_delegator_does_not_start_the_cli(monkeypatch):
    from llmjury.delegation import ClaudeDelegator

    monkeypatch.setenv("LLMJURY_CURSOR_CLOUD", "1")
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "{}", "")

    with __import__("tempfile").TemporaryDirectory() as workspace:
        result = ClaudeDelegator(runner=runner).delegate("Fix it", workspace)
    assert calls == []
    assert result.status == "blocked"
    assert "CLAUDE_CODE_OAUTH_TOKEN" in result.blockers[0]
    assert "ANTHROPIC_API_KEY" in result.blockers[0]


def test_cloud_codex_strips_the_api_key_and_names_a_stale_login(monkeypatch):
    from contextlib import nullcontext
    from llmjury.backends import CodexBackend
    import llmjury.subscription_auth as auth

    monkeypatch.setenv("LLMJURY_CURSOR_CLOUD", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-codex-should-not-leak")
    monkeypatch.setattr(auth, "codex_account_lock", lambda *args, **kwargs: nullcontext())
    seen = {}

    def runner(cmd, **kw):
        seen["env"] = kw["env"]
        return subprocess.CompletedProcess(cmd, 1, "", "authentication failed\n")

    import contextlib
    import io
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert CodexBackend(runner=runner).complete("gpt-test", "write add", n=1) == [""]
    assert "OPENAI_API_KEY" not in seen["env"]
    text = err.getvalue()
    assert "CODEX_AUTH_JSON" in text
    assert "sk-codex-should-not-leak" not in text
    assert "one cloud agent" in text.lower() or "Only one cloud agent" in text


def test_workstation_codex_does_not_append_the_reseed_line(monkeypatch):
    from llmjury.delegation import CodexDelegator

    monkeypatch.delenv("LLMJURY_CURSOR_CLOUD", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "kept-on-a-workstation")

    def runner(cmd, **kw):
        assert kw["env"]["OPENAI_API_KEY"] == "kept-on-a-workstation"
        output = Path(cmd[cmd.index("--output-last-message") + 1])
        output.write_text("not json", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 2, "", "authentication failed")

    with __import__("tempfile").TemporaryDirectory() as workspace:
        result = CodexDelegator(runner=runner).delegate("Do the thing", workspace)
    assert result.status == "blocked"
    assert result.blockers == ["authentication failed"]


def test_codex_lock_is_per_cloud_vm(tmp_path, monkeypatch):
    from llmjury.subscription_auth import CODEX_BUSY, codex_account_lock

    monkeypatch.setenv("LLMJURY_CURSOR_CLOUD", "1")
    lock = tmp_path / "codex.lock"
    started = threading.Event()
    release = threading.Event()
    errors = []

    def hold():
        with codex_account_lock(lock, timeout=2):
            started.set()
            release.wait(2)

    thread = threading.Thread(target=hold)
    thread.start()
    assert started.wait(2)
    with pytest.raises(TimeoutError, match="one cloud agent"):
        with codex_account_lock(lock, timeout=0.1):
            errors.append("acquired")
    release.set()
    thread.join(2)
    assert errors == []
    assert CODEX_BUSY


def test_seed_writes_mode_600_and_never_prints_the_secret(tmp_path, capsys):
    from llmjury.subscription_auth import seed_codex_auth

    raw = _auth()
    assert seed_codex_auth(tmp_path, raw) == 0
    dest = tmp_path / ".codex" / "auth.json"
    assert stat.S_IMODE(dest.stat().st_mode) == 0o600
    assert json.loads(dest.read_text())["tokens"]["refresh_token"] == SECRET
    captured = capsys.readouterr()
    assert SECRET not in captured.out and SECRET not in captured.err
    assert "mode 600" in captured.err


def test_seed_keeps_a_rotated_refresh_token(tmp_path, capsys):
    from llmjury.subscription_auth import seed_codex_auth

    dest = tmp_path / ".codex" / "auth.json"
    dest.parent.mkdir()
    dest.write_text(_auth(refresh="newer-refresh-token"))
    os.chmod(dest, 0o600)
    assert seed_codex_auth(tmp_path, _auth(refresh="older-secret")) == 0
    assert json.loads(dest.read_text())["tokens"]["refresh_token"] == "newer-refresh-token"
    err = capsys.readouterr().err
    assert "Keeping" in err
    assert "older-secret" not in err


def test_seed_rejects_an_api_key_file_and_a_missing_secret(tmp_path, capsys):
    from llmjury.subscription_auth import seed_codex_auth

    assert seed_codex_auth(tmp_path, "") == 0
    assert "not set" in capsys.readouterr().err
    assert seed_codex_auth(tmp_path, _auth(mode="apikey")) == 0
    assert not (tmp_path / ".codex" / "auth.json").exists()
    err = capsys.readouterr().err
    assert "chatgpt" in err
    assert SECRET not in err
    assert seed_codex_auth(tmp_path, "{") == 0
    assert "not valid JSON" in capsys.readouterr().err
