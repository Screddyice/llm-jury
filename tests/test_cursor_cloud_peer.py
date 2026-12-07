"""Repo hooks and cloud scripts. They must not touch the real home directory."""

import json
import os
from pathlib import Path
import stat
import subprocess

ROOT = Path(__file__).resolve().parents[1]
HOOKS = ROOT / ".cursor" / "hooks"
CLOUD = ROOT / "deploy" / "cursor-cloud"
SECRET = "refresh-sentinel-do-not-print"


def _run(script, home, env=None, stdin="{}\n"):
    full = os.environ.copy()
    full["HOME"] = str(home)
    full["PATH"] = "/usr/bin:/bin"
    full.pop("LLMJURY_CURSOR_CLOUD", None)
    full.pop("CODEX_AUTH_JSON", None)
    full.pop("CLAUDE_CODE_OAUTH_TOKEN", None)
    if env:
        full.update(env)
    return subprocess.run(
        ["bash", str(script)], input=stdin, cwd=ROOT, env=full,
        capture_output=True, text=True, timeout=30)


def test_project_hooks_match_the_cursor_cloud_events():
    data = json.loads((ROOT / ".cursor" / "hooks.json").read_text())
    assert data["version"] == 1
    edit = data["hooks"]["postToolUse"]
    stop = data["hooks"]["stop"]
    assert edit[0]["command"] == ".cursor/hooks/peer-after-edit"
    assert edit[0]["matcher"] == "Write|Edit|StrReplace|ApplyPatch"
    assert edit[0]["timeout"] >= 300
    assert stop[0]["command"] == ".cursor/hooks/peer-stop"
    assert stop[0]["timeout"] >= 600
    assert stop[0]["loop_limit"] == 3
    environment = json.loads((ROOT / ".cursor" / "environment.json").read_text())
    assert "deploy/cursor-cloud/install.sh" in environment["install"]
    assert "deploy/cursor-cloud/start.sh" in environment["start"]
    assert environment["user"] == "ubuntu"
    assert "API_KEY" not in json.dumps(environment)
    assert not (ROOT / ".cursor" / "mcp.json").exists()


def test_project_hook_skips_when_the_mac_installer_already_registered(tmp_path):
    home = tmp_path / "home"
    cursor = home / ".cursor"
    cursor.mkdir(parents=True)
    (cursor / "hooks.json").write_text(json.dumps({
        "version": 1,
        "hooks": {
            "postToolUse": [{"command": "python /lib/peer_consult_mcp.py after-edit-cursor"}],
            "stop": [{"command": "python /lib/provider_review_hook.py cursor"}],
        },
    }))
    result = _run(HOOKS / "peer-after-edit", home, stdin='{"cwd":"/tmp"}\n')
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert result.stderr == ""
    stop = _run(HOOKS / "peer-stop", home, stdin='{"status":"completed"}\n')
    assert stop.returncode == 0 and stop.stdout == "" and stop.stderr == ""


def test_project_hook_warns_and_exits_when_the_scripts_are_missing(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    result = _run(HOOKS / "peer-after-edit", home)
    assert result.returncode == 0
    assert "not installed" in result.stderr
    assert result.stdout == ""
    stop = _run(HOOKS / "peer-stop", home)
    assert stop.returncode == 0 and "not installed" in stop.stderr


def test_install_copies_scripts_without_downloading(tmp_path):
    home = tmp_path / "home"
    env = os.environ.copy()
    env["HOME"] = str(home)
    result = subprocess.run(
        ["bash", str(CLOUD / "install.sh"), "--copy-scripts-only"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    lib = home / ".local" / "lib" / "llmjury"
    assert (lib / "peer_consult_mcp.py").is_file()
    assert (lib / "provider_review_hook.py").is_file()
    helper = home / ".local" / "bin" / "llmjury-consult-peer"
    assert stat.S_IMODE(helper.stat().st_mode) & 0o111
    assert "serve cursor" in helper.read_text()


def test_start_seeds_codex_without_printing_the_secret_or_requiring_claude(tmp_path):
    home = tmp_path / "home"
    raw = json.dumps({
        "auth_mode": "chatgpt",
        "tokens": {"access_token": "access-sentinel", "refresh_token": SECRET},
    })
    result = _run(CLOUD / "start.sh", home, env={"CODEX_AUTH_JSON": raw, "PATH": os.environ["PATH"]})
    assert result.returncode == 0, result.stderr
    assert SECRET not in result.stdout and SECRET not in result.stderr
    assert "CLAUDE_CODE_OAUTH_TOKEN is not set" in result.stderr
    assert "mode 600" in result.stderr
    auth = home / ".codex" / "auth.json"
    assert stat.S_IMODE(auth.stat().st_mode) == 0o600
    assert json.loads(auth.read_text())["tokens"]["refresh_token"] == SECRET
    assert (home / ".llmjury" / "cursor-cloud").is_file()
    assert (home / ".local" / "lib" / "llmjury" / "peer_consult_mcp.py").is_file()


def test_a_peer_answer_is_recorded_as_subscription_spend(tmp_path, monkeypatch):
    import sys
    sys.path.insert(0, str(ROOT / "deploy" / "peer-hooks"))
    import provider_review_hook as peer

    ledger = tmp_path / "spend.jsonl"
    monkeypatch.setenv("LLMJURY_SPEND_LEDGER", str(ledger))
    peer._record_peer_subscription(
        "claude", "claude-test", "prompt", {"summary": "pong", "verdict": "approve", "findings": []})
    row = json.loads(ledger.read_text().splitlines()[-1])
    assert row["billing"] == "subscription"
    assert row["backend"] == "claude"
    assert row["cost_usd"] == 0.0
