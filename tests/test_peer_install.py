"""The peer-hooks installer in deploy/peer-hooks/install.py, run against a fake home."""

import json
from pathlib import Path
import sys

HOOKS = Path(__file__).resolve().parents[1] / "deploy" / "peer-hooks"
sys.path.insert(0, str(HOOKS))

import install  # noqa: E402


def seed(home):
    (home / ".claude").mkdir(parents=True)
    (home / ".claude" / "settings.json").write_text(json.dumps({"hooks": {"Stop": [
        {"hooks": [{"type": "command", "command": "other-stop-hook"}]},
        {"hooks": [{"type": "command", "command": "python /old/provider_review_hook.py claude"}]}]}}))
    (home / ".claude.json").write_text(json.dumps({"mcpServers": {"other": {"command": "x"}}}))
    (home / ".cursor").mkdir()
    (home / ".cursor" / "hooks.json").write_text(json.dumps({"version": 1, "hooks": {"stop": [
        {"command": "python /old/provider_review_hook.py cursor", "timeout": 90}]}}))
    (home / ".cursor" / "mcp.json").write_text(json.dumps({"mcpServers": {}}))
    (home / ".codex").mkdir()
    (home / ".codex" / "hooks.json").write_text(json.dumps({"hooks": {"Stop": [
        {"hooks": [{"type": "command", "command": '"$HOME/.local/bin/llmjury" review-hook --host codex'}]},
        {"hooks": [{"type": "command", "command": "claude-mem hook codex summarize"}]}]}}))
    (home / ".codex" / "config.toml").write_text('model = "x"\n\n[mcp_servers.peer-consult]\ncommand = "old"\n\n[mcp_servers.other]\ncommand = "keep"\n')


def commands(entries, nested=True):
    found = []
    for entry in entries:
        for hook in (entry.get("hooks", []) if nested else [entry]):
            found.append(hook["command"])
    return found


AUTOMATIC = ("provider_review_hook.py", "after-edit-", "review-hook --host")


def test_install_registers_the_consult_server_and_no_automatic_review(tmp_path):
    home = tmp_path / "home"
    seed(home)
    install.install(home, python="/py")

    claude = json.loads((home / ".claude" / "settings.json").read_text())["hooks"]
    assert commands(claude["Stop"]) == ["other-stop-hook"] and "PostToolUse" not in claude
    mcp = json.loads((home / ".claude.json").read_text())["mcpServers"]
    assert mcp["peer-consult"]["args"][-2:] == ["serve", "claude"] and "other" in mcp

    assert "stop" not in json.loads((home / ".cursor" / "hooks.json").read_text())["hooks"]
    assert json.loads((home / ".cursor" / "mcp.json").read_text())["mcpServers"]["peer-consult"]["args"][-1] == "cursor"

    codex = json.loads((home / ".codex" / "hooks.json").read_text())["hooks"]
    assert commands(codex["Stop"]) == ["claude-mem hook codex summarize"]
    toml = (home / ".codex" / "config.toml").read_text()
    assert toml.count("[mcp_servers.peer-consult]") == 1 and '"serve", "codex"' in toml
    assert 'command = "keep"' in toml and 'command = "old"' not in toml

    assert (home / ".local" / "lib" / "llmjury" / "peer_consult_mcp.py").exists()


def test_install_removes_the_hooks_earlier_versions_registered(tmp_path):
    home = tmp_path / "home"
    seed(home)
    profile = home / "profile"
    profile.mkdir()
    (home / ".config" / "llmjury").mkdir(parents=True)
    (home / ".config" / "llmjury" / "peer-review.json").write_text(json.dumps({"claudeConfigDir": str(profile)}))
    ours = {"type": "command", "command": "/py /lib/provider_review_hook.py claude"}
    edit = {"type": "command", "command": "/py /lib/peer_consult_mcp.py after-edit-claude"}
    for path in (home / ".claude" / "settings.json", profile / "settings.json"):
        path.write_text(json.dumps({"model": "x", "hooks": {
            "Stop": [{"hooks": [{"type": "command", "command": "other-stop-hook"}, ours]}],
            "PostToolUse": [{"matcher": "Edit", "hooks": [edit]}]}}))
    (profile / "settings.local.json").write_text(json.dumps({"hooks": {"Stop": [{"hooks": [
        {"type": "command", "command": '"$HOME/.local/bin/llmjury" review-hook --host claude'}]}]}}))
    grok = home / ".grok" / "hooks" / "peer-review.json"
    grok.parent.mkdir(parents=True)
    grok.write_text(json.dumps({"hooks": {"Stop": [{"hooks": [
        {"type": "command", "command": "/py", "args": ["/lib/provider_review_hook.py", "grok"]}]}]}}))

    install.install(home, python="/py")

    for path in (home / ".claude" / "settings.json", profile / "settings.json"):
        data = json.loads(path.read_text())
        assert data["model"] == "x"
        assert commands(data["hooks"]["Stop"]) == ["other-stop-hook"] and "PostToolUse" not in data["hooks"]
    for path in [*home.rglob("settings*.json"), *home.rglob("hooks.json"), grok]:
        assert not any(marker in path.read_text() for marker in AUTOMATIC), path


def test_codex_hooks_after_ours_keep_their_position(tmp_path):
    """Codex trusts a hook by its position, so removing ours must not move the ones after it."""
    home = tmp_path / "home"
    seed(home)
    install.install(home, python="/py")
    stop = json.loads((home / ".codex" / "hooks.json").read_text())["hooks"]["Stop"]
    assert stop[0] == {"hooks": []}
    assert commands([stop[1]]) == ["claude-mem hook codex summarize"]


def test_install_is_idempotent_and_backs_up_only_on_change(tmp_path):
    home = tmp_path / "home"
    seed(home)
    first = install.install(home, python="/py")
    snapshot = {p: p.read_text() for p in home.rglob("*") if p.is_file() and ".bak-" not in p.name}
    second = install.install(home, python="/py")
    assert first and not second
    assert all(p.read_text() == text for p, text in snapshot.items())
    assert list(home.rglob("settings.json.bak-*"))


def test_dry_run_changes_nothing(tmp_path):
    home = tmp_path / "home"
    seed(home)
    before = {p: p.read_text() for p in home.rglob("*") if p.is_file()}
    changed = install.install(home, python="/py", dry_run=True)
    assert changed
    assert {p: p.read_text() for p in home.rglob("*") if p.is_file()} == before


def test_rerun_leaves_installed_files_alone_when_only_layout_differs(tmp_path):
    home = tmp_path / "home"
    seed(home)
    install.install(home, python="/py")
    # Another tool added its own hook, a setting holds non-ASCII text,
    # and a file lost its final newline. None of that changes what the hooks do.
    hooks_file = home / ".cursor" / "hooks.json"
    hooks = json.loads(hooks_file.read_text())
    hooks["hooks"].setdefault("stop", []).append({"command": "claude-mem hook cursor summarize"})
    hooks_file.write_text(json.dumps(hooks, indent=2))
    settings_file = home / ".claude" / "settings.json"
    settings = json.loads(settings_file.read_text())
    settings["note"] = "keep this — as typed"
    settings_file.write_text(json.dumps(settings, indent=2, ensure_ascii=False) + "\n")
    mcp_file = home / ".cursor" / "mcp.json"
    mcp_file.write_text(mcp_file.read_text().rstrip("\n"))
    before = {p: p.read_text() for p in (hooks_file, settings_file, mcp_file)}

    assert install.install(home, python="/py") == []
    assert {p: p.read_text() for p in before} == before


def test_changed_file_keeps_non_ascii_text_readable(tmp_path):
    home = tmp_path / "home"
    seed(home)
    settings_file = home / ".claude" / "settings.json"
    settings = json.loads(settings_file.read_text())
    settings["note"] = "keep this — as typed"
    settings_file.write_text(json.dumps(settings))
    install.install(home, python="/py")
    assert "keep this — as typed" in settings_file.read_text()
