"""The Claude Code <-> Cursor peer hooks in deploy/peer-hooks."""

import calendar
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

HOOKS = Path(__file__).resolve().parents[1] / "deploy" / "peer-hooks"
sys.path.insert(0, str(HOOKS))

import peer_consult_mcp as consult  # noqa: E402
import provider_review_hook as peer  # noqa: E402


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


OWNER_CONFIG = {"owners": ["example-org", "example-user"]}


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    """Keep the outcome log, session snapshots and notice marks out of the real home."""
    monkeypatch.setenv("LLMJURY_REVIEW_LOG", str(tmp_path / "outcomes.jsonl"))
    monkeypatch.setattr(peer.review_hook, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(peer, "state_dir", lambda: tmp_path / "state")
    for shared in (peer.RUN, peer.LAST, peer.FAILURE):
        shared.clear()


def logged(tmp_path):
    path = tmp_path / "outcomes.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def write_config(home, data):
    path = home / ".config" / "llmjury" / "peer-review.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(peer, "CONFIG", home / ".config" / "llmjury" / "peer-review.json")
    write_config(home, OWNER_CONFIG)
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "remote", "add", "origin", "https://github.com/example-org/some-app.git")
    (root / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 0 }\n")
    git(root, "add", ".")
    git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init")
    return root


def test_repo_allowed_is_limited_to_configured_owners(repo):
    assert peer.repo_allowed(repo)
    for origin, allowed in [
        ("git@github.com:Example-User/tool.git", True),
        ("https://github.com/rs21io/app.git", False),
        ("https://github.com/some-client/app.git", False),
    ]:
        git(repo, "remote", "set-url", "origin", origin)
        assert peer.repo_allowed(repo) is allowed, origin


def test_no_config_means_no_repo_is_reviewed(repo, tmp_path):
    peer.CONFIG.unlink()
    assert not peer.repo_allowed(repo)


def test_claude_profile_comes_from_config(repo, tmp_path):
    assert peer.claude_config_dir() is None
    profile = tmp_path / "profile"
    profile.mkdir()
    write_config(tmp_path / "home", {**OWNER_CONFIG, "claudeConfigDir": str(profile)})
    assert peer.claude_config_dir() == str(profile)


def test_shipped_files_hold_no_machine_specific_values():
    root = HOOKS.parents[1]
    shipped = list(HOOKS.glob("*.py")) + list((root / "deploy").glob("*.plist*"))
    for path in shipped:
        text = path.read_text()
        assert "/Users/" not in text and "/home/" not in text, f"{path.name} hard-codes a home path"
        assert "OWNERS =" not in text, f"{path.name} hard-codes the allowed owners"
    template = (root / "deploy" / "llmjury-monthly-refresh.plist.template").read_text()
    assert "__HOME__" in template and "__REPO__" in template


def test_edited_context_covers_go_files(repo):
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 1 }\n")
    context = consult.edited_context(str(repo), "main.go")
    assert "return 1" in context


def test_edited_context_skips_credential_files(repo):
    (repo / "secrets.yml").write_text("token: x\n")
    assert consult.edited_context(str(repo), "secrets.yml") == ""


def test_first_edit_review_runs_once_per_session_through_the_chain(repo, monkeypatch):
    calls = fake_peers(monkeypatch, {"codex": APPROVE})
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 2 }\n")
    event = {"session_id": "s1", "tool_input": {"file_path": str(repo / "main.go")}}

    first = consult.review_first_edit("claude", event, str(repo))
    second = consult.review_first_edit("claude", event, str(repo))

    assert "In-session peer review from Codex" in first
    assert second == ""
    assert [c[0] for c in calls] == ["codex"]


def test_claude_hook_skips_edits_cursor_already_reviews(repo, monkeypatch, capsys):
    # Cursor imports Claude Code hooks; its own after-edit-cursor hook reviews the edit.
    calls = fake_peers(monkeypatch, {"codex": APPROVE})
    monkeypatch.delenv(peer.review_hook.NESTED_ENV, raising=False)
    monkeypatch.delenv("LLMJURY_CROSS_REVIEW", raising=False)
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 4 }\n")
    event = {"session_id": "cur1", "cwd": str(repo), "cursor_version": "1.7.0",
             "tool_input": {"file_path": str(repo / "main.go")}}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(event)))

    consult.after_edit("claude")

    assert calls == []
    assert capsys.readouterr().out == ""


def test_codex_first_edit_finds_the_change_through_git(repo, monkeypatch):
    calls = fake_peers(monkeypatch, {"claude": REJECT})
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 3 }\n")
    event = {"session_id": "cx1", "tool_name": "Bash", "tool_input": {"command": "python3 edit.py"}}

    review = consult.review_first_edit("codex", event, str(repo))

    assert "In-session peer review from Claude" in review and "wrong sign" in review
    assert calls[0][0] == "claude"


def test_consult_retries_a_peer_once_then_falls_through(repo, monkeypatch):
    answers = {"codex": [None, None], "grok": [None, APPROVE]}
    seen = []

    def ask(name, instructions, content, use, author):
        seen.append(name)
        queue = answers.get(name, [])
        return queue.pop(0) if queue else None

    monkeypatch.setattr(peer, "ask_peer", ask)
    result = consult.tool_call("claude", {"repo_path": str(repo), "question": "Sort first?"})

    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"])["peer"] == "Grok"
    assert seen == ["codex", "codex", "grok", "grok"]


def test_consult_reports_every_peer_unavailable(repo, monkeypatch):
    fake_peers(monkeypatch, {})
    result = consult.tool_call("cursor", {"repo_path": str(repo), "question": "Sort first?"})
    assert result["isError"] is True


def test_mcp_serves_consult_peer_and_keeps_the_old_names():
    for action, author, tool in [("serve", "codex", "consult_peer"), ("cursor", "claude", "consult_cursor"),
                                 ("claude", "cursor", "consult_claude")]:
        resolved_author, name = consult.server_identity(action, author if action == "serve" else None)
        listed = consult.reply({"id": 1, "method": "tools/list"}, resolved_author, name)
        assert resolved_author == author
        assert [t["name"] for t in listed["result"]["tools"]] == [tool]


def test_cursor_secondary_accepts_a_tilde_project_path(repo, tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "proj").mkdir(parents=True)
    caches = home / ".t3" / "caches"
    caches.mkdir(parents=True)
    (caches / "alt.json").write_text(json.dumps({
        "auth": {"status": "authenticated", "email": "alt@example.com"},
        "models": [{"slug": "composer-2.5"}],
    }))
    (caches / "cursor.json").write_text(json.dumps({"auth": {"email": "main@example.com"}}))
    write_config(home, {**OWNER_CONFIG, "cursorSecondary": {"instance": "alt", "project": "~/proj"}})
    monkeypatch.setattr(peer, "ROOT", home)
    commands = []
    monkeypatch.setattr(peer, "run", lambda cmd, **kwargs: commands.append(cmd))

    peer.cursor_secondary("review this")

    assert len(commands) == 1
    assert str(home / "proj") in [str(part) for part in commands[0]]


def fake_peers(monkeypatch, answers):
    """answers: peer -> review dict or None (unavailable). Records (peer, use, model)."""
    calls = []

    def ask(name, instructions, content, use, author):
        calls.append((name, use, peer.model_for(name, use, author)))
        return answers.get(name)

    monkeypatch.setattr(peer, "ask_peer", ask)
    return calls


APPROVE = {"verdict": "approve", "summary": "fine", "findings": []}
REJECT = {"verdict": "changes_requested", "summary": "bug", "findings": ["a.py: wrong sign"]}


def test_claude_reviews_go_to_codex_first(repo, monkeypatch):
    calls = fake_peers(monkeypatch, {"codex": REJECT, "cursor": APPROVE})
    result = peer.PeerChain("claude").review("task", "diff", str(repo))
    assert [c[0] for c in calls] == ["codex"]
    assert result.verdict == "changes_requested"
    assert result.findings == ["a.py: wrong sign"]


def test_unavailable_peer_falls_through_to_the_next(repo, monkeypatch):
    calls = fake_peers(monkeypatch, {"codex": None, "cursor": None, "grok": APPROVE})
    chain = peer.PeerChain("claude")
    result = chain.review("task", "diff", str(repo))
    assert [c[0] for c in calls] == ["codex", "cursor", "devin", "grok"]
    assert result.verdict == "approve" and chain.name == "Grok"


def test_no_peer_available_is_an_error_not_an_approval(repo, monkeypatch):
    fake_peers(monkeypatch, {})
    assert peer.PeerChain("cursor").review("task", "diff", str(repo)).verdict == "error"


def test_each_author_has_its_own_default_order():
    assert peer.chain("claude", "review") == ["codex", "cursor", "devin", "grok"]
    assert peer.chain("claude", "consult") == ["codex", "grok", "cursor", "devin"]
    assert peer.chain("cursor", "review") == ["claude", "codex", "devin"]
    assert peer.chain("codex", "review") == ["claude", "cursor", "devin"]
    assert peer.chain("grok", "review") == ["claude", "codex", "devin"]


def test_no_author_is_ever_its_own_reviewer(repo, tmp_path):
    write_config(tmp_path / "home", {**OWNER_CONFIG, "chains": {
        "claude": {"review": ["claude", "devin"]}}})
    for author in peer.PEER_NAMES:
        for use in ("review", "consult"):
            assert author not in peer.chain(author, use)
    assert peer.chain("claude", "review") == ["devin"]


def test_claude_falls_through_to_devin_before_grok(repo, monkeypatch):
    calls = fake_peers(monkeypatch, {"codex": None, "cursor": None, "devin": REJECT, "grok": APPROVE})
    chain = peer.PeerChain("claude")
    result = chain.review("task", "diff", str(repo))
    assert [c[0] for c in calls] == ["codex", "cursor", "devin"]
    assert result.verdict == "changes_requested" and chain.name == "Devin"


def test_devin_uses_its_own_model_family_by_default():
    assert peer.model_for("devin", "review", "claude") == "swe-2-flash-medium"
    assert peer.model_for("devin", "consult", "codex") == "swe-2-flash-medium"


def install_devin(home, version):
    binary = home / ".screddys-ide" / "tools" / "devin" / version / "darwin-aarch64" / "bin" / "devin"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    return binary


def test_devin_runs_read_only_from_screddys_ide_newest_install(repo, tmp_path, monkeypatch):
    home = tmp_path / "home"
    install_devin(home, "3000.9.1")
    newest = install_devin(home, "3000.14.2")
    monkeypatch.setattr(peer, "ROOT", home)
    monkeypatch.setattr(peer.shutil, "which", lambda _name: None)
    seen = {}

    def fake_run(command, *, cwd, env=None, text=None, timeout=70):
        if "-p" not in command:  # the session clean-up that follows a review
            return subprocess.CompletedProcess(command, 0, "[]", "")
        seen.update(command=[str(c) for c in command], cwd=cwd, text=text, timeout=timeout)
        return subprocess.CompletedProcess(command, 0, json.dumps(REJECT) + "\n", "")

    monkeypatch.setattr(peer, "run", fake_run)
    scratch = str(tmp_path / "scratch")
    answer = peer.ask_devin("PROMPT", scratch, "swe-2-flash-medium")
    assert answer == REJECT
    command = seen["command"]
    assert command[0] == str(newest)
    assert command[command.index("--permission-mode") + 1] == "auto"
    assert "--sandbox" in command and "-p" in command
    assert command[command.index("--model") + 1] == "swe-2-flash-medium"
    assert seen["cwd"] == scratch and seen["text"] == "PROMPT"


def test_devin_missing_or_failing_is_unavailable(repo, tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(peer, "ROOT", home)
    monkeypatch.setattr(peer.shutil, "which", lambda _name: None)
    assert peer.ask_devin("PROMPT", str(tmp_path), None) is None
    install_devin(home, "1.0.0")
    monkeypatch.setattr(peer, "run", lambda command, **kw: subprocess.CompletedProcess(command, 1, "", "no"))
    assert peer.ask_devin("PROMPT", str(tmp_path), None) is None


def test_cursor_defaults_to_a_plan_included_model():
    assert peer.model_for("cursor", "review", "claude") == "composer-2.5"
    assert peer.model_for("cursor", "consult", "codex") == "composer-2.5"


def test_a_model_can_depend_on_the_author(repo, tmp_path):
    write_config(tmp_path / "home", {**OWNER_CONFIG, "models": {
        "cursor": {"review": {"codex": "claude-x", "default": "gpt-x"}}}})
    assert peer.model_for("cursor", "review", "codex") == "claude-x"
    assert peer.model_for("cursor", "review", "claude") == "gpt-x"


def test_config_can_override_order_and_models(repo, tmp_path):
    write_config(tmp_path / "home", {
        **OWNER_CONFIG,
        "chains": {"claude": {"review": ["cursor"]}},
        "models": {"cursor": {"review": "my-model"}},
    })
    assert peer.chain("claude", "review") == ["cursor"]
    assert peer.chain("claude", "consult") == ["codex", "grok", "cursor", "devin"]
    assert peer.model_for("cursor", "review", "codex") == "my-model"


def test_codex_stop_hook_blocks_with_the_review(repo, monkeypatch, capsys):
    fake_peers(monkeypatch, {"claude": REJECT})
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base", "--allow-empty")
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return -1 }\n")
    event = {"cwd": str(repo), "session_id": "codex-1", "hook_event_name": "Stop"}
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps(event)))
    monkeypatch.delenv("LLMJURY_NESTED", raising=False)
    peer.main("codex")
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "block" and "Claude" in out["reason"]


def test_codex_is_found_outside_a_short_path(tmp_path, monkeypatch):
    stale = tmp_path / "stale-codex"
    stale.write_text("not a program\n")
    codex = tmp_path / "codex"
    codex.write_text("#!/bin/sh\n")
    codex.chmod(0o755)
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))  # a short PATH with no codex on it, on any machine
    monkeypatch.setattr(peer, "CODEX_PLACES", (tmp_path / "missing", stale, codex))
    assert peer.codex_path() == str(codex)
    monkeypatch.setattr(peer, "CODEX_PLACES", (tmp_path / "missing", stale))
    assert peer.codex_path() is None


LONG_ANSWER = "The average is computed with integer division, so avg([1, 2]) returns 1. " * 5


def claude_transcript(path, prompt, answer):
    lines = [
        {"type": "user", "isMeta": True, "message": {"role": "user", "content": "<system-reminder>x</system-reminder>"}},
        {"type": "user", "message": {"role": "user", "content": prompt}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "name": "Bash"}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": answer}]}},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    return path


def run_stop(monkeypatch, capsys, host, event):
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps(event)))
    monkeypatch.delenv("LLMJURY_NESTED", raising=False)
    peer.main(host)
    out = capsys.readouterr().out.strip()
    return json.loads(out) if out else None


def test_chat_turn_is_reviewed_outside_any_repo(repo, tmp_path, monkeypatch, capsys):
    calls = fake_peers(monkeypatch, {"codex": REJECT})
    folder = tmp_path / "notes"
    folder.mkdir()
    transcript = claude_transcript(tmp_path / "t.jsonl", "What does avg return?", LONG_ANSWER)
    out = run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(folder), "session_id": "chat-1", "transcript_path": str(transcript)})
    assert out["decision"] == "block" and "wrong sign" in out["reason"] and "Codex" in out["reason"]
    assert [c[:2] for c in calls] == [("codex", "review")]


def test_chat_review_sends_the_request_and_the_answer(repo, tmp_path, monkeypatch, capsys):
    sent = []
    monkeypatch.setattr(peer, "ask_peer", lambda name, instructions, content, use, author: sent.append(content) or APPROVE)
    transcript = claude_transcript(tmp_path / "t.jsonl", "What does avg return?", "old answer")
    assert run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(tmp_path), "session_id": "chat-2", "transcript_path": str(transcript),
        "last_assistant_message": LONG_ANSWER}) is None
    # The answer under review is the one the hook was handed. What the transcript ends on is
    # then something the agent said earlier in the turn.
    assert "What does avg return?" in sent[0] and sent[0].rstrip().endswith(LONG_ANSWER.strip())
    assert sent[0].count("old answer") == 1 and peer.NOTE + "old answer" in sent[0]


def test_chat_review_skips_client_and_rs21_checkouts(repo, tmp_path, monkeypatch, capsys):
    calls = fake_peers(monkeypatch, {"codex": REJECT})
    transcript = claude_transcript(tmp_path / "t.jsonl", "Explain this", LONG_ANSWER)
    for origin in ("https://github.com/some-client/app.git", "https://github.com/rs21io/app.git",
                   "https://gitlab.com/example-org/app.git"):
        git(repo, "remote", "set-url", "origin", origin)
        assert run_stop(monkeypatch, capsys, "claude", {
            "cwd": str(repo), "session_id": "c", "transcript_path": str(transcript)}) is None
    git(repo, "remote", "set-url", "origin", "https://github.com/example-org/some-app.git")
    git(repo, "remote", "add", "upstream", "https://github.com/some-client/app.git")
    assert run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(repo), "session_id": "c", "transcript_path": str(transcript)}) is None
    assert calls == []


def test_location_check_fails_closed_when_git_cannot_answer(repo, monkeypatch):
    monkeypatch.setattr(peer, "run", lambda *a, **k: None)
    assert peer.location_allowed(str(repo)) is False
    assert peer.location_allowed(None) is True


def test_short_answers_are_not_reviewed(repo, tmp_path, monkeypatch, capsys):
    calls = fake_peers(monkeypatch, {"codex": REJECT})
    transcript = claude_transcript(tmp_path / "t.jsonl", "Thanks", "You're welcome.")
    assert run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(tmp_path), "session_id": "s", "transcript_path": str(transcript)}) is None
    assert calls == []


def test_repo_turn_without_code_changes_still_gets_a_chat_review(repo, tmp_path, monkeypatch, capsys):
    calls = fake_peers(monkeypatch, {"codex": APPROVE})
    transcript = claude_transcript(tmp_path / "t.jsonl", "How is avg computed?", LONG_ANSWER)
    assert run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(repo), "session_id": "r", "transcript_path": str(transcript)}) is None
    assert [c[0] for c in calls] == ["codex"]


def test_cursor_chat_without_a_workspace_is_reviewed(repo, tmp_path, monkeypatch, capsys):
    calls = fake_peers(monkeypatch, {"claude": REJECT})
    transcript = tmp_path / "cursor.jsonl"
    transcript.write_text("\n".join(json.dumps(line) for line in [
        {"role": "user", "message": {"content": [{"type": "text", "text":
            "<timestamp>now</timestamp>\n<user_query>\nWhat does avg return?\n</user_query>"}]}},
        {"role": "assistant", "message": {"content": [{"type": "text", "text": LONG_ANSWER}]}},
    ]))
    out = run_stop(monkeypatch, capsys, "cursor", {
        "status": "completed", "loop_count": 0, "workspace_roots": [],
        "conversation_id": "cur-1", "transcript_path": str(transcript)})
    assert "wrong sign" in out["followup_message"] and calls[0][0] == "claude"


def test_codex_transcript_turn_is_read(tmp_path):
    transcript = tmp_path / "rollout.jsonl"
    def message(role, kind, text):
        return {"type": "response_item", "payload": {"type": "message", "role": role,
                "content": [{"type": kind, "text": text}]}}
    transcript.write_text("\n".join(json.dumps(line) for line in [
        message("user", "input_text", "<environment_context>cwd</environment_context>"),
        message("user", "input_text", "Is avg right?"),
        message("assistant", "output_text", "No, it truncates."),
    ]))
    assert peer.last_turn(str(transcript)) == ("Is avg right?", "No, it truncates.")


def test_chat_review_can_be_turned_off(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**OWNER_CONFIG, "chatReview": False})
    calls = fake_peers(monkeypatch, {"codex": REJECT})
    transcript = claude_transcript(tmp_path / "t.jsonl", "Explain", LONG_ANSWER)
    assert run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(tmp_path), "session_id": "o", "transcript_path": str(transcript)}) is None
    assert calls == []


def test_consult_works_in_any_folder_but_not_client_checkouts(repo, tmp_path, monkeypatch):
    fake_peers(monkeypatch, {"codex": APPROVE})
    folder = tmp_path / "scratch"
    folder.mkdir()
    assert consult.tool_call("claude", {"repo_path": str(folder), "question": "Sort first?"})["isError"] is False
    git(repo, "remote", "set-url", "origin", "https://github.com/some-client/app.git")
    assert consult.tool_call("claude", {"repo_path": str(repo), "question": "Sort first?"})["isError"] is True


def test_location_check_denies_a_checkout_git_refuses_to_read(repo, monkeypatch):
    # e.g. git's "dubious ownership" refusal: git fails, but the folder is still a checkout.
    monkeypatch.setattr(peer, "run", lambda *a, **k: subprocess.CompletedProcess(a, 128, "", "fatal"))
    assert peer.location_allowed(str(repo / "sub")) is False
    assert peer.location_allowed(str(repo)) is False


def test_location_check_looks_at_every_enclosing_checkout(repo, tmp_path):
    git(repo, "remote", "set-url", "origin", "https://github.com/some-client/app.git")
    inner = repo / "vendor" / "tool"
    inner.mkdir(parents=True)
    git(inner, "init", "-q")
    git(inner, "remote", "add", "origin", "https://github.com/example-org/tool.git")
    assert peer.location_allowed(str(inner)) is False
    plain = tmp_path / "plain" / "deep"
    plain.mkdir(parents=True)
    assert peer.location_allowed(str(plain)) is True
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    git(fresh, "init", "-q")
    assert peer.location_allowed(str(fresh)) is True


def test_chat_review_sends_earlier_turns_and_this_turns_tool_output(repo, tmp_path, monkeypatch, capsys):
    sent = []
    monkeypatch.setattr(peer, "ask_peer", lambda name, instructions, content, use, author:
                        sent.append(content) or APPROVE)
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("\n".join(json.dumps(line) for line in [
        {"type": "user", "message": {"role": "user", "content": "Should I run the install on this Mac?"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "Run claude plugin install smart-agents@smart-agents on this Mac?"}]}},
        {"type": "user", "message": {"role": "user", "content": "Yes, install here"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": "claude plugin list"}}]}},
        {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "content": "smart-agents@smart-agents Status: enabled"}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": LONG_ANSWER}]}},
    ]))
    run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(tmp_path), "session_id": "c", "transcript_path": str(transcript)})
    assert len(sent) == 1
    content = sent[0]
    assert "Should I run the install on this Mac?" in content        # earlier turn
    assert "claude plugin list" in content                           # tool call this turn
    assert "Status: enabled" in content                              # tool output this turn
    assert content.index("EARLIER CONVERSATION") < content.index("Yes, install here")
    assert content.rstrip().endswith(LONG_ANSWER.strip())


def test_codex_tool_calls_count_as_turn_evidence(tmp_path):
    transcript = tmp_path / "rollout.jsonl"
    transcript.write_text("\n".join(json.dumps(line) for line in [
        {"type": "response_item", "payload": {"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "Is CI green?"}]}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "shell",
            "arguments": "{\"command\": [\"gh\", \"pr\", \"checks\"]}"}},
        {"type": "response_item", "payload": {"type": "function_call_output", "output": "test pass"}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": "Yes, CI passed."}]}},
    ]))
    context = peer.chat_context(str(transcript))
    assert "gh" in context["evidence"] and "test pass" in context["evidence"]
    assert context["prompt"] == "Is CI green?" and context["answer"] == "Yes, CI passed."


def test_pasted_text_counts_as_the_persons_request(tmp_path):
    pasted = "<pasted_content id=\"a1\">\nMerge PR 4, then install the plugin.\n</pasted_content id=\"a1\">"
    transcript = claude_transcript(tmp_path / "t.jsonl", pasted, LONG_ANSWER)
    assert peer.last_turn(str(transcript))[0] == pasted


def test_request_after_a_leading_reminder_is_kept(tmp_path):
    message = "<system-reminder>\nproject rules\n</system-reminder>\n<pasted_content id=\"b\">\nMerge PR 4.\n</pasted_content id=\"b\">"
    transcript = claude_transcript(tmp_path / "t.jsonl", message, LONG_ANSWER)
    prompt = peer.last_turn(str(transcript))[0]
    assert "Merge PR 4." in prompt and "project rules" not in prompt
    assert peer.prompt_text("<system-reminder>only a reminder</system-reminder>") is None


def turn(*steps):
    """Transcript lines for one Claude Code turn: ("user"|"say"|"call"|"result", text) in order."""
    shapes = {
        "user": lambda text: {"type": "user", "message": {"role": "user", "content": text}},
        "say": lambda text: {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": text}]}},
        "call": lambda text: {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "name": "Bash", "input": {"command": text}}]}},
        "result": lambda text: {"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "content": text}]}},
    }
    return "\n".join(json.dumps(shapes[kind](text)) for kind, text in steps) + "\n"


def test_chat_review_shows_what_the_agent_said_before_its_answer(tmp_path):
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(turn(
        ("user", "Write six lines."), ("say", "Lines one to five are done."),
        ("call", "sleep 4"), ("result", "ok"), ("say", LONG_ANSWER)))
    # Claude Code hands the hook the final message; the transcript already holds it too.
    context = peer.chat_context(str(transcript), LONG_ANSWER)
    assert context["answer"] == LONG_ANSWER.strip()
    assert peer.NOTE + "Lines one to five are done." in context["evidence"]
    assert LONG_ANSWER.strip() not in context["evidence"]
    order = [context["evidence"].index(part) for part in ("Lines one to five", "sleep 4", "RESULT: ok")]
    assert order == sorted(order) and context["items"] == 3 and context["dropped"] == 0


def test_clip_keeps_the_start_and_the_end():
    clipped = peer._clip("START " + "x" * 5000 + " exit code 1", 300)
    assert clipped.startswith("START ") and clipped.endswith(" exit code 1")
    assert len(clipped) <= 300 and "characters not shown" in clipped
    assert peer._clip("short", 300) == "short"


def test_a_long_turn_is_cut_shorter_before_any_call_is_dropped():
    calls = [f"RESULT: run {n} " + "x" * 3000 + f" exit {n}" for n in range(40)]  # 120,000 characters
    shown, dropped = peer._fit(calls, peer.CHAT_EVIDENCE_CHARS)
    assert dropped == 0 and len(shown) == 40
    assert sum(len(part) + 1 for part in shown) <= peer.CHAT_EVIDENCE_CHARS
    assert min(len(part) for part in shown) > 600  # the largest cut that fits, not the smallest
    assert all(part.startswith(f"RESULT: run {n} ") and part.endswith(f" exit {n}")
               for n, part in enumerate(shown))
    shown, dropped = peer._fit(calls * 20, peer.CHAT_EVIDENCE_CHARS)  # 800 calls cannot all fit
    assert dropped > 0 and shown[-1].endswith(" exit 39")


def test_the_reviewer_is_told_when_part_of_the_turn_is_missing(tmp_path):
    steps = [("user", "first question"), ("say", "A" * 15000), ("user", "second question"),
             ("say", "B" * 15000), ("user", "Run everything.")]
    for n in range(700):
        steps += [("call", f"step {n}"), ("result", "y" * 200)]
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(turn(*steps, ("say", LONG_ANSWER)))
    context = peer.chat_context(str(transcript))
    assert context["items"] == 1400 and context["dropped"] > 0
    assert context["evidence"].startswith(f"[{context['dropped']} earlier tool calls")
    assert "step 699" in context["evidence"]
    assert context["history_cut"] and context["history"].startswith(f"[{context['history_cut']} earlier messages")
    assert "not shown" in peer.CHAT_INSTRUCTIONS


def test_every_review_and_every_skipped_turn_is_logged(repo, tmp_path, monkeypatch, capsys):
    def ask(name, instructions, content, use, author):
        if name == "codex":
            peer.failed("usage limit, resets Jan 5th")
            return None
        return REJECT

    monkeypatch.setattr(peer, "ask_peer", ask)
    folder = tmp_path / "notes"
    folder.mkdir()
    transcript = claude_transcript(tmp_path / "t.jsonl", "What does avg return?", LONG_ANSWER)
    event = {"cwd": str(folder), "session_id": "log-1", "transcript_path": str(transcript)}
    assert run_stop(monkeypatch, capsys, "claude", dict(event))["decision"] == "block"
    short = claude_transcript(tmp_path / "s.jsonl", "Thanks", "You're welcome.")
    run_stop(monkeypatch, capsys, "claude", {**event, "transcript_path": str(short)})

    review, skipped = logged(tmp_path)
    assert (review["host"], review["mode"], review["session"], review["cwd"]) == ("claude", "chat", "log-1", str(folder))
    assert (review["peer"], review["verdict"], review["findings"], review["blocked"]) == ("cursor", "changes_requested", 1, True)
    assert [(t["peer"], t["result"]) for t in review["tried"]] == [("codex", "unavailable"), ("cursor", "changes_requested")]
    assert review["tried"][0]["reason"] == "usage limit, resets Jan 5th"
    assert review["items"] == 2 and review["dropped"] == 0
    assert skipped["skip"] == "answer too short to review" and "peer" not in skipped
    assert LONG_ANSWER.strip() not in (tmp_path / "outcomes.jsonl").read_text()  # no conversation text


def test_the_log_can_be_turned_off(repo, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LLMJURY_REVIEW_LOG", "off")
    fake_peers(monkeypatch, {"codex": APPROVE})
    transcript = claude_transcript(tmp_path / "t.jsonl", "What does avg return?", LONG_ANSWER)
    run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(tmp_path), "session_id": "off", "transcript_path": str(transcript)})
    assert logged(tmp_path) == []


def test_a_cli_error_becomes_a_short_reason():
    limit = ("hook: SessionStart\nERROR: You've hit your usage limit. Visit https://example.com/usage to "
             "purchase more credits or try again at Jan 5th, 2027 9:00 AM.")
    assert peer.why(limit) == "usage limit, resets Jan 5th, 2027 9:00 AM"
    assert peer.why("Error: Not signed in. To authenticate, run:\n  tool login") == "not signed in"
    assert peer.why("first line\nconnection refused") == "connection refused"
    assert peer.why("") == "no usable reply"
    reply = subprocess.CompletedProcess(["grok"], 1, "", "Error: Not signed in.\n")
    assert peer.result_from_process(reply, "text") is None and peer.FAILURE["reason"] == "not signed in"


def test_the_person_hears_once_when_a_reviewer_is_out(repo, tmp_path, monkeypatch, capsys):
    answers = {"cursor": APPROVE}

    def ask(name, instructions, content, use, author):
        if name == "codex":
            peer.failed("usage limit, resets Jan 5th")
        return answers.get(name)

    monkeypatch.setattr(peer, "ask_peer", ask)
    transcript = claude_transcript(tmp_path / "t.jsonl", "What does avg return?", LONG_ANSWER)
    event = {"cwd": str(tmp_path), "session_id": "n", "transcript_path": str(transcript)}
    first = run_stop(monkeypatch, capsys, "claude", dict(event))
    assert first == {"systemMessage": "Peer review: Codex is out (usage limit, resets Jan 5th). "
                                      "Cursor reviewed this turn instead."}
    assert run_stop(monkeypatch, capsys, "claude", dict(event)) is None  # said once, not every turn
    answers["cursor"] = REJECT
    blocked = run_stop(monkeypatch, capsys, "claude", dict(event))
    assert blocked["decision"] == "block" and "systemMessage" not in blocked


def test_the_person_hears_when_no_reviewer_answered(repo, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(peer, "ask_peer", lambda *a: peer.failed("timed out after 70s"))
    transcript = claude_transcript(tmp_path / "t.jsonl", "What does avg return?", LONG_ANSWER)
    out = run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(tmp_path), "session_id": "none", "transcript_path": str(transcript)})
    assert "No reviewer answered, so this turn was not reviewed." in out["systemMessage"]
    assert "Codex is out (timed out after 70s)" in out["systemMessage"]
    assert logged(tmp_path)[-1]["peer"] is None


def test_report_sums_up_the_log(repo, tmp_path, monkeypatch, capsys):
    def ask(name, instructions, content, use, author):
        if name == "codex":
            peer.failed("usage limit, resets Jan 5th")
            return None
        return REJECT

    monkeypatch.setattr(peer, "ask_peer", ask)
    transcript = claude_transcript(tmp_path / "t.jsonl", "What does avg return?", LONG_ANSWER)
    short = claude_transcript(tmp_path / "s.jsonl", "Thanks", "You're welcome.")
    for path in (transcript, transcript, short):
        run_stop(monkeypatch, capsys, "claude", {
            "cwd": str(tmp_path), "session_id": "r", "transcript_path": str(path)})
    text = peer.report(7)
    assert "3 turns ended, 2 sent to a reviewer, 1 not." in text
    assert "Not sent: answer too short to review 1." in text
    assert "Answers: 2 sent, 2 came back with findings (100%), 0 approved, 0 got no reviewer" in text
    assert "Answered by: Cursor 2." in text
    assert "Codex could not answer 2 times: usage limit, resets Jan 5th 1, still out from an earlier try 1." in text
    assert peer.report(7, now=time.time() + 30 * 86400).startswith("Peer review, last 7 days: 0 turns ended")


def capture_diffs(monkeypatch):
    sent = []
    monkeypatch.setattr(peer, "ask_peer", lambda name, instructions, content, use, author:
                        sent.append(content) or APPROVE)
    return sent


COMMIT = ("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm")


def test_first_review_leaves_out_files_changed_before_the_session(repo, tmp_path, monkeypatch, capsys):
    sent = capture_diffs(monkeypatch)
    (repo / "notes.go").write_text("package main\n// someone's unfinished edit\n")
    earlier = time.time() - 3600
    os.utime(repo / "notes.go", (earlier, earlier))
    monkeypatch.setattr(peer, "session_started", lambda _transcript: time.time() - 60)
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return -1 }\n")
    run_stop(monkeypatch, capsys, "codex", {"cwd": str(repo), "session_id": "first", "transcript_path": "t"})
    assert len(sent) == 1 and "return -1" in sent[0] and "unfinished edit" not in sent[0]
    row = logged(tmp_path)[-1]
    assert (row["mode"], row["paths"], row["not_own"]) == ("diff", 2, 1)


def test_session_start_comes_from_the_transcript(tmp_path, monkeypatch):
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(json.dumps({"type": "summary"}) + "\n"
                          + json.dumps({"type": "user", "timestamp": "2026-11-30T08:00:00.000Z"}) + "\n")
    written = calendar.timegm((2026, 11, 30, 8, 0, 0))
    assert peer.first_timestamp(str(transcript)) == written
    # The file is newer than its first message, as a resumed or copied transcript is.
    assert peer.session_started(str(transcript)) == written
    assert peer.session_started(str(tmp_path / "missing.jsonl")) is None
    assert peer.session_started(None) is None and peer.first_timestamp(None) is None
    # Where the system keeps no creation time (Linux), the transcript's first time is used.
    monkeypatch.setattr(peer.os, "stat", lambda _path: os.stat_result((0,) * 10))
    assert peer.session_started(str(transcript)) == written
    undated = tmp_path / "undated.jsonl"
    undated.write_text("{}\n")
    assert peer.session_started(str(undated)) is None


def test_changes_that_arrive_with_a_merge_are_not_blamed_on_the_author(repo, tmp_path, monkeypatch, capsys):
    sent = capture_diffs(monkeypatch)
    event = {"cwd": str(repo), "session_id": "merge"}
    run_stop(monkeypatch, capsys, "codex", dict(event))  # nothing changed yet: the snapshot is kept
    assert sent == []
    # A teammate's older commit lands on the branch through a merge while the author edits a file.
    git(repo, "checkout", "-q", "-b", "theirs")
    (repo / "theirs.go").write_text("package main\n\nfunc theirs() int { return 7 }\n")
    git(repo, "add", ".")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2020-01-01T00:00:00")
    git(repo, *COMMIT, "their work")
    monkeypatch.delenv("GIT_COMMITTER_DATE")
    git(repo, "checkout", "-q", "-")
    git(repo, "merge", "-q", "theirs")
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return -1 }\n")
    run_stop(monkeypatch, capsys, "codex", dict(event))
    assert len(sent) == 1 and "return -1" in sent[0] and "theirs()" not in sent[0]
    assert logged(tmp_path)[-1]["not_own"] == 1


def test_a_turn_that_only_merged_others_work_gets_no_code_review(repo, tmp_path, monkeypatch, capsys):
    sent = capture_diffs(monkeypatch)
    event = {"cwd": str(repo), "session_id": "pull"}
    run_stop(monkeypatch, capsys, "codex", dict(event))
    git(repo, "checkout", "-q", "-b", "theirs")
    (repo / "theirs.go").write_text("package main\n")
    git(repo, "add", ".")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2020-01-01T00:00:00")
    git(repo, *COMMIT, "their work")
    monkeypatch.delenv("GIT_COMMITTER_DATE")
    git(repo, "checkout", "-q", "-")
    git(repo, "merge", "-q", "theirs")
    assert run_stop(monkeypatch, capsys, "codex", dict(event)) is None and sent == []


def test_the_authors_own_commit_is_still_reviewed(repo, tmp_path, monkeypatch, capsys):
    sent = capture_diffs(monkeypatch)
    event = {"cwd": str(repo), "session_id": "own"}
    run_stop(monkeypatch, capsys, "codex", dict(event))
    (repo / "mine.go").write_text("package main\n\nfunc mine() int { return 3 }\n")
    git(repo, "add", ".")
    git(repo, *COMMIT, "my work")
    run_stop(monkeypatch, capsys, "codex", dict(event))
    assert len(sent) == 1 and "mine()" in sent[0]
    assert logged(tmp_path)[-1]["not_own"] == 0


def test_a_conflict_the_author_resolved_in_a_merge_is_reviewed(repo, tmp_path, monkeypatch, capsys):
    sent = capture_diffs(monkeypatch)
    event = {"cwd": str(repo), "session_id": "conflict"}
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 1 }\n")
    git(repo, "add", ".")
    git(repo, *COMMIT, "mine")
    run_stop(monkeypatch, capsys, "codex", dict(event))
    git(repo, "checkout", "-q", "-b", "theirs", "HEAD~1")
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 2 }\n")
    (repo / "theirs.go").write_text("package main\n")
    git(repo, "add", ".")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2020-01-01T00:00:00")
    git(repo, *COMMIT, "theirs")
    monkeypatch.delenv("GIT_COMMITTER_DATE")
    git(repo, "checkout", "-q", "-")
    merge = subprocess.run(["git", "merge", "-q", "theirs"], cwd=repo, capture_output=True)
    assert merge.returncode != 0  # both sides changed main.go
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 12 }\n")
    git(repo, "add", ".")
    git(repo, *COMMIT, "merge theirs")
    run_stop(monkeypatch, capsys, "codex", dict(event))
    assert len(sent) == 1 and "return 12" in sent[0] and "theirs.go" not in sent[0]


def test_a_remote_on_the_persons_own_server_or_disk_keeps_reviews_on(repo, tmp_path):
    git(repo, "remote", "add", "vm", "deploy-box:/opt/git/some-app.git")
    assert peer.location_allowed(str(repo)) is False  # an unknown server could be a client's
    write_config(tmp_path / "home", {**OWNER_CONFIG, "hosts": ["deploy-box"]})
    assert peer.location_allowed(str(repo)) is True
    git(repo, "remote", "add", "long-form", "ssh://git@deploy-box:2222/opt/git/some-app.git")
    assert peer.location_allowed(str(repo)) is True
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    git(mirror, "init", "-q")
    git(mirror, "remote", "add", "origin", "git@github.com:example-org/some-app.git")
    git(repo, "remote", "add", "local", str(mirror))
    assert peer.location_allowed(str(repo)) is True   # a local copy of an allowed repository
    git(mirror, "remote", "add", "client", "https://github.com/some-client/app.git")
    assert peer.location_allowed(str(repo)) is False  # unless that copy has a client's remote
    git(repo, "remote", "remove", "local")
    git(repo, "remote", "add", "elsewhere", "git@gitlab.com:example-org/app.git")
    assert peer.location_allowed(str(repo)) is False  # other hosting sites are not the person's servers


def test_reviewers_run_without_the_persons_hooks(repo, tmp_path, monkeypatch):
    commands = []

    def fake_run(command, **kwargs):
        commands.append([str(part) for part in command])
        return subprocess.CompletedProcess(command, 1, "", "ERROR: You've hit your usage limit.")

    monkeypatch.setattr(peer.subprocess, "run", fake_run)
    monkeypatch.setattr(peer, "codex_path", lambda: "codex")
    assert peer.ask_codex("instructions", "content", str(tmp_path), None) is None
    codex = commands[-1]
    assert codex[codex.index("exec") + 1:codex.index("exec") + 4] == ["--skip-git-repo-check", "--disable", "hooks"]
    assert peer.FAILURE["reason"] == "usage limit"

    assert peer.ask_claude("instructions", "content", str(tmp_path), None) is None
    claude = commands[-1]
    assert json.loads(claude[claude.index("--settings") + 1]) == {"disableAllHooks": True}
    assert claude[claude.index("--tools") + 1] == ""


def test_devin_reviews_without_the_persons_hooks(repo, tmp_path, monkeypatch):
    home = tmp_path / "home"
    install_devin(home, "1.0.0")
    settings = home / ".config" / "devin" / "config.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"hooks": {"SessionStart": [{"command": "remember"}]},
                                    "permissions": {"allow": ["Read"]}}))
    monkeypatch.setattr(peer, "ROOT", home)
    monkeypatch.setattr(peer.shutil, "which", lambda _name: None)
    seen = {}

    def fake_run(command, *, cwd, env=None, text=None, timeout=70):
        if "--config" not in command:
            return subprocess.CompletedProcess(command, 0, "[]", "")
        used = Path(str(command[command.index("--config") + 1]))
        seen.update(settings=json.loads(used.read_text()), inside_workspace=str(used).startswith(str(cwd)))
        return subprocess.CompletedProcess(command, 0, json.dumps(APPROVE), "")

    monkeypatch.setattr(peer, "run", fake_run)
    assert peer.ask_devin("PROMPT", str(tmp_path / "scratch"), None) == APPROVE
    assert seen == {"settings": {"permissions": {"allow": ["Read"]}}, "inside_workspace": False}
    assert "hooks" in json.loads(settings.read_text())  # the person's own file is untouched


SECOND = {"verdict": "changes_requested", "summary": "more",
          "findings": ["b.py: the retry loop never sleeps between attempts and hammers the server"]}


def scripted_peer(monkeypatch, answers):
    """The first peer in the chain answers with the next item of answers; records what it was sent."""
    sent = []

    def ask(name, instructions, content, use, author):
        if name != peer.chain(author, "review")[0]:
            return None
        sent.append(content)
        return answers.pop(0) if answers else APPROVE

    monkeypatch.setattr(peer, "ask_peer", ask)
    return sent


def chat_stop(monkeypatch, capsys, tmp_path, continuing, prompt="What does avg return?", **extra):
    transcript = claude_transcript(tmp_path / "t.jsonl", prompt, LONG_ANSWER)
    event = {"cwd": str(tmp_path), "session_id": "rounds", "transcript_path": str(transcript),
             "stop_hook_active": continuing, **extra}
    return run_stop(monkeypatch, capsys, "claude", event)


def test_a_fix_pass_is_reviewed_again_until_the_reviewer_is_satisfied(repo, tmp_path, monkeypatch, capsys):
    sent = scripted_peer(monkeypatch, [REJECT, SECOND, APPROVE])
    first = chat_stop(monkeypatch, capsys, tmp_path, False)
    assert first["decision"] == "block" and "round 1 of at most 3" in first["reason"]
    second = chat_stop(monkeypatch, capsys, tmp_path, True)  # the fix pass stops: reviewed again
    assert second["decision"] == "block" and "hammers the server" in second["reason"]
    assert "EARLIER REVIEW ROUNDS" in sent[1] and "wrong sign" in sent[1]
    assert chat_stop(monkeypatch, capsys, tmp_path, True) is None  # approved: the turn ends
    assert [row["round"] for row in logged(tmp_path) if "round" in row] == [1, 2, 3]


def test_fix_instructions_ask_for_a_finished_result_not_a_question(repo, tmp_path, monkeypatch, capsys):
    scripted_peer(monkeypatch, [REJECT])
    reason = " ".join(chat_stop(monkeypatch, capsys, tmp_path, False)["reason"].split())
    assert "without stopping to ask the person" in reason and "final answer again in full" in reason
    assert "short follow-up" not in reason
    assert "a reviewer checks the result again" in reason


def test_a_finding_raised_again_does_not_start_another_round(repo, tmp_path, monkeypatch, capsys):
    reworded = {"verdict": "changes_requested", "summary": "same",
                "findings": ["a.py: wrong sign"]}
    scripted_peer(monkeypatch, [REJECT, reworded])
    assert chat_stop(monkeypatch, capsys, tmp_path, False)["decision"] == "block"
    assert chat_stop(monkeypatch, capsys, tmp_path, True) is None  # the author already answered it


def test_review_rounds_stop_at_the_limit(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**OWNER_CONFIG, "reviewRounds": 2})
    texts = ["auth.py: the token check compares strings with == and leaks timing",
             "cache.py: entries never expire, so memory grows without bound",
             "report.md: the totals table double counts refunds"]
    findings = [{"verdict": "changes_requested", "summary": "x", "findings": [text]} for text in texts]
    scripted_peer(monkeypatch, findings)
    assert "round 1 of at most 2" in chat_stop(monkeypatch, capsys, tmp_path, False)["reason"]
    assert "last review round (2 of 2)" in chat_stop(monkeypatch, capsys, tmp_path, True)["reason"]
    out = chat_stop(monkeypatch, capsys, tmp_path, True)
    assert out == {"systemMessage": "Peer review: stopped after 2 rounds of fixes this turn. "
                                    "Check the last findings yourself."}
    assert logged(tmp_path)[-1]["skip"] == "review round limit reached"


def test_a_new_request_starts_a_fresh_count(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**OWNER_CONFIG, "reviewRounds": 1})
    scripted_peer(monkeypatch, [REJECT, SECOND])
    assert chat_stop(monkeypatch, capsys, tmp_path, False)["decision"] == "block"
    assert chat_stop(monkeypatch, capsys, tmp_path, False, prompt="Now fix b.py")["decision"] == "block"


def test_a_host_without_a_continuation_flag_is_still_bounded(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**OWNER_CONFIG, "reviewRounds": 1})
    scripted_peer(monkeypatch, [REJECT, SECOND, SECOND])
    transcript = claude_transcript(tmp_path / "t.jsonl", "What does avg return?", LONG_ANSWER)
    event = {"cwd": str(tmp_path), "session_id": "noflag", "transcript_path": str(transcript)}
    assert run_stop(monkeypatch, capsys, "codex", dict(event))["decision"] == "block"
    # Same request, no flag: the fix pass of the same turn, so the one-round limit holds.
    assert run_stop(monkeypatch, capsys, "codex", dict(event)) is None
    assert logged(tmp_path)[-1]["skip"] == "review round limit reached"


def test_a_code_fix_pass_is_reviewed_again(repo, tmp_path, monkeypatch, capsys):
    sent = scripted_peer(monkeypatch, [REJECT, APPROVE])
    event = {"cwd": str(repo), "session_id": "code-rounds"}
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return -1 }\n")
    first = run_stop(monkeypatch, capsys, "claude", {**event, "stop_hook_active": False})
    assert first["decision"] == "block" and "rerun the checks" in first["reason"]
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 1 }\n")
    assert run_stop(monkeypatch, capsys, "claude", {**event, "stop_hook_active": True}) is None
    assert len(sent) == 2 and "return 1" in sent[1] and "EARLIER REVIEW ROUNDS" in sent[1]


def test_cursor_reviews_its_follow_ups_up_to_the_limit(repo, tmp_path, monkeypatch, capsys):
    calls = fake_peers(monkeypatch, {"claude": REJECT})
    transcript = tmp_path / "cursor.jsonl"
    transcript.write_text(json.dumps({"role": "user", "message": {"content": [{"type": "text", "text":
        "<user_query>\nWhat does avg return?\n</user_query>"}]}}) + "\n" + json.dumps(
        {"role": "assistant", "message": {"content": [{"type": "text", "text": LONG_ANSWER}]}}))
    event = {"status": "completed", "workspace_roots": [], "conversation_id": "cur-r",
             "transcript_path": str(transcript)}
    assert run_stop(monkeypatch, capsys, "cursor", {**event, "loop_count": 1}) is not None or calls
    assert run_stop(monkeypatch, capsys, "cursor", {**event, "loop_count": 4}) is None


def test_a_slow_chain_stops_at_the_time_budget(repo, tmp_path, monkeypatch, capsys):
    clock = [1000.0]
    monkeypatch.setattr(peer.time, "time", lambda: clock[0])

    def slow(name, instructions, content, use, author):
        clock[0] += 300  # longer than the whole budget
        return None

    monkeypatch.setattr(peer, "ask_peer", slow)
    peer.RUN.update(budget=peer.REVIEW_BUDGET_SECS)
    assert peer.ask_chain("claude", "review", "x", "y") == (None, None)
    tried = peer.LAST["tried"]
    assert tried[0]["peer"] == "codex" and all(t["reason"] == "review time budget spent" for t in tried[1:])


def test_a_teammates_recent_pr_that_arrives_by_merge_is_not_the_authors(repo, tmp_path, monkeypatch, capsys):
    """The case from the screenshot: a PR merged on GitHub after the last review, brought in by
    the author's own `git merge origin/main`, was reviewed as the author's change."""
    sent = capture_diffs(monkeypatch)
    event = {"cwd": str(repo), "session_id": "pr151"}
    run_stop(monkeypatch, capsys, "codex", dict(event))
    teammate_commit(repo, tmp_path, "usage.go", "package main\n\n// 0/min before a minute of reads\n",
                    "fix: keep Usage throughput from sticking (#151)")  # dated now, not old
    git(repo, "merge", "-q", "--no-edit", "FETCH_HEAD")
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return -1 }\n")
    run_stop(monkeypatch, capsys, "codex", dict(event))
    assert len(sent) == 1 and "return -1" in sent[0] and "usage.go" not in sent[0]


def test_a_snapshot_saved_before_the_head_record_still_filters(repo, tmp_path, monkeypatch, capsys):
    sent = capture_diffs(monkeypatch)
    event = {"cwd": str(repo), "session_id": "legacy"}
    run_stop(monkeypatch, capsys, "codex", dict(event))
    for record_file in (tmp_path / "state").glob("*.head"):
        record_file.unlink()  # as left by the hook version before this one
    monkeypatch.setenv("GIT_COMMITTER_DATE", f"{int(time.time()) + 120} +0000")  # minutes later
    teammate_commit(repo, tmp_path, "theirs.go", "package main\n", "their work")
    git(repo, "merge", "-q", "--no-edit", "FETCH_HEAD")
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return -1 }\n")
    run_stop(monkeypatch, capsys, "codex", dict(event))
    assert len(sent) == 1 and "theirs.go" not in sent[0] and "return -1" in sent[0]


def teammate_commit(repo, tmp_path, name, text, message):
    """A commit made in someone else's clone and fetched here, as a merged PR arrives."""
    other = tmp_path / f"teammate-{name}"
    subprocess.run(["git", "clone", "-q", str(repo), str(other)], check=True, capture_output=True)
    (other / name).write_text(text)
    git(other, "add", ".")
    git(other, *COMMIT, message)
    git(repo, "fetch", "-q", str(other), "HEAD")


def test_devin_review_sessions_are_deleted_after_reading(repo, tmp_path, monkeypatch):
    home = tmp_path / "home"
    install_devin(home, "1.0.0")
    monkeypatch.setattr(peer, "ROOT", home)
    monkeypatch.setattr(peer.shutil, "which", lambda _name: None)
    scratch = str(tmp_path / "scratch")
    commands = []

    def fake_run(command, *, cwd, env=None, text=None, timeout=70):
        command = [str(part) for part in command]
        commands.append(command[1:3])
        if command[1] == "list":
            return subprocess.CompletedProcess(command, 0, json.dumps([
                {"id": "review-one", "working_directory": scratch},
                {"id": "persons-work", "working_directory": "/somewhere/else"}]), "")
        return subprocess.CompletedProcess(command, 0, json.dumps(APPROVE), "")

    monkeypatch.setattr(peer, "run", fake_run)
    assert peer.ask_devin("PROMPT", scratch, None) == APPROVE
    assert ["rm", "--force"] in commands and ["list", "--format"] in commands
    removed = [c for c in commands if c[0] == "rm"]
    assert len(removed) == 1  # only the review's own session, never the person's


def test_jev_routes_the_turn_or_lets_it_end(repo, tmp_path, monkeypatch, capsys):
    calls = fake_peers(monkeypatch, {"codex": REJECT, "cursor": APPROVE, "devin": APPROVE})
    sure = lambda choice, others: {"choice": choice, "confidence": 0.95,
                                   "probabilities": {choice: 0.97, **{o: 0.01 for o in others}}}
    answers = {}
    monkeypatch.setattr(peer, "jev_decide", lambda text, questions, timeout=20: {
        "answers": {key: answers[key] for key in questions if key in answers}, "usage": {"cost": 0.00002}})
    transcript = claude_transcript(tmp_path / "t.jsonl", "What does avg return?", LONG_ANSWER)
    event = {"cwd": str(tmp_path), "session_id": "route", "transcript_path": str(transcript)}

    answers.update(review_needed=sure("skip", ["review"]))
    assert run_stop(monkeypatch, capsys, "claude", dict(event)) is None and calls == []
    assert logged(tmp_path)[-1]["skip"] == "JEV judged no review needed"

    answers.update(review_needed=sure("review", ["skip"]), reviewer=sure("cursor", ["codex", "devin"]))
    assert run_stop(monkeypatch, capsys, "claude", dict(event)) is None  # Cursor approved
    assert [c[0] for c in calls] == ["cursor"]
    assert logged(tmp_path)[-1]["route"]["first"] == "cursor"

    unsure = {"choice": "skip", "confidence": 0.6, "probabilities": {"skip": 0.55, "review": 0.45}}
    answers.update(review_needed=unsure, reviewer=unsure)
    calls.clear()
    out = run_stop(monkeypatch, capsys, "claude", dict(event))
    assert out["decision"] == "block" and [c[0] for c in calls] == ["codex"]  # unsure: default chain


def test_routing_falls_back_when_jev_is_missing_or_off(repo, tmp_path, monkeypatch, capsys):
    calls = fake_peers(monkeypatch, {"codex": APPROVE})
    monkeypatch.setattr(peer, "jev_decide", lambda *a, **k: None)
    transcript = claude_transcript(tmp_path / "t.jsonl", "What does avg return?", LONG_ANSWER)
    run_stop(monkeypatch, capsys, "claude", {"cwd": str(tmp_path), "session_id": "nojev",
                                             "transcript_path": str(transcript)})
    assert [c[0] for c in calls] == ["codex"] and logged(tmp_path)[-1]["route"]["error"] == "no JEV answer"
    write_config(tmp_path / "home", {**OWNER_CONFIG, "jevRouting": False})
    assert peer.route("claude", ["codex", "cursor"], "text", True) == (False, ["codex", "cursor"])


def test_a_peer_that_is_out_is_left_alone_for_a_while(repo, tmp_path, monkeypatch):
    calls = []

    def ask(name, instructions, content, use, author):
        calls.append(name)
        if name == "codex":
            peer.failed("usage limit, resets Jan 5th")
            return None
        return APPROVE

    monkeypatch.setattr(peer, "ask_peer", ask)
    peer.ask_chain("claude", "consult", "x", "y")
    peer.ask_chain("claude", "consult", "x", "y")
    assert calls == ["codex", "grok"] + ["grok"]  # the second ask does not wait on Codex again
    assert peer.LAST["tried"][0] == {"peer": "codex", "secs": 0, "result": "unavailable",
                                     "reason": "still out from an earlier try"}


def test_the_jev_confidence_threshold_comes_from_the_config(repo, tmp_path):
    answer = {"choice": "skip", "confidence": 0.72, "probabilities": {"skip": 0.8, "review": 0.2}}
    assert peer.jev_confidence() == 0.80 and peer.settled(answer) is None
    write_config(tmp_path / "home", {**OWNER_CONFIG, "jevConfidence": 0.7})
    assert peer.jev_confidence() == 0.7 and peer.settled(answer) == "skip"
    for bad in (0.3, 1.5, "0.7", True):  # out of range or not a number: the default holds
        write_config(tmp_path / "home", {**OWNER_CONFIG, "jevConfidence": bad})
        assert peer.jev_confidence() == 0.80
    close = {"choice": "skip", "confidence": 0.9, "probabilities": {"skip": 0.55, "review": 0.45}}
    assert peer.settled(close, 0.5) is None  # the 0.20 lead still applies


def test_a_grok_transcript_turn_is_read(tmp_path):
    transcript = tmp_path / "chat_history.jsonl"
    transcript.write_text("\n".join(json.dumps(line) for line in [
        {"type": "system", "content": "You are Grok."},
        {"type": "user", "content": [{"type": "text", "text": "<user_info>os</user_info>"}]},
        {"type": "user", "prompt_index": 0, "content": [{"type": "text", "text":
            "<user_query>\nIs CI green on #12?\n</user_query>"}]},
        {"type": "user", "synthetic_reason": "reminder", "content": [{"type": "text", "text": "Use the tools."}]},
        {"type": "reasoning", "summary": []},
        {"type": "assistant", "content": "Checking.", "tool_calls": [
            {"id": "c1", "name": "run_command", "arguments": "{\"command\": \"gh pr checks 12\"}"}]},
        {"type": "tool_result", "tool_call_id": "c1", "content": "test pass"},
        {"type": "assistant", "content": "Yes, every check on #12 passed."},
    ]))
    context = peer.chat_context(str(transcript))
    assert context["prompt"] == "Is CI green on #12?"
    assert context["answer"] == "Yes, every check on #12 passed."
    assert "gh pr checks 12" in context["evidence"] and "test pass" in context["evidence"]
    assert "Use the tools." not in context["evidence"] + context["history"]


def test_a_review_wrapped_in_prose_or_a_fence_is_read():
    review = json.dumps(REJECT)
    assert peer.result_from_text(f"Here is my review:\n{review}\nThanks.") == REJECT
    assert peer.result_from_text(f"Summary below.\n```json\n{review}\n```") == REJECT
    assert peer.result_from_text('{"note": 1} then ' + review) == REJECT
    assert peer.result_from_text("no json here") is None
    bad = json.dumps({"verdict": "approve", "summary": "x", "findings": ["a.py: still wrong"]})
    assert peer.result_from_text(bad) is None  # an approval that lists findings stays invalid


def test_t3_instructions_are_not_part_of_the_request():
    text = ("<user_query>\n<t3_code_instructions>\nPrefer assumptions.\n</t3_code_instructions>\n"
            "Merge PR 4.\n</user_query>")
    assert peer.prompt_text(text) == "Merge PR 4."
    assert peer.prompt_text("<t3_code_instructions>x</t3_code_instructions>\nShip it") == "Ship it"


def test_a_grok_stop_reads_chat_history_whatever_file_it_names(repo, tmp_path, monkeypatch, capsys):
    calls = fake_peers(monkeypatch, {"claude": REJECT})
    for name, pointed in (("s-1", True), ("s-2", False)):  # events.jsonl named, or no path at all
        session = tmp_path / "home" / ".grok" / "sessions" / "%2Fwork" / name
        session.mkdir(parents=True)
        (session / "events.jsonl").write_text(json.dumps({"type": "turn_started"}) + "\n")
        (session / "chat_history.jsonl").write_text("\n".join(json.dumps(line) for line in [
            {"type": "user", "prompt_index": 0, "content": [{"type": "text", "text":
                "<user_query>\nWhat does avg return?\n</user_query>"}]},
            {"type": "assistant", "content": LONG_ANSWER},
        ]))
        event = {"hookEventName": "stop", "reason": "end_turn", "sessionId": name, "cwd": str(tmp_path)}
        if pointed:
            event["transcript_path"] = str(session / "events.jsonl")
        calls.clear()
        out = run_stop(monkeypatch, capsys, "grok", event)
        assert out["decision"] == "block" and [c[0] for c in calls] == ["claude"]
    assert peer.grok_transcript(None, "../escape") is None


def test_a_refused_first_edit_is_logged_once_and_keeps_its_marker(repo, tmp_path, monkeypatch):
    calls = fake_peers(monkeypatch, {"codex": APPROVE})
    git(repo, "remote", "add", "upstream", "https://github.com/someone-else/some-app.git")
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 9 }\n")
    event = {"session_id": "refused", "tool_input": {"file_path": str(repo / "main.go")}}

    first = consult.review_first_edit("claude", event, str(repo))
    assert "outside the configured owners" in first and calls == []
    row = logged(tmp_path)[-1]
    assert (row["mode"], row["host"], row["session"], row["cwd"]) == ("first-edit", "claude", "refused", str(repo))
    assert row["skip"].startswith("refused: This folder is a checkout outside the configured owners")

    assert consult.review_first_edit("claude", event, str(repo)) == ""  # the marker still holds
    assert len(logged(tmp_path)) == 1
    assert "First edits: 0 sent" in peer.report(1) and "1 refused before review." in peer.report(1)
    assert "0 turns ended" in peer.report(1)  # a first edit is not a turn


def test_a_first_edit_no_peer_answered_is_logged_once(repo, tmp_path, monkeypatch):
    fake_peers(monkeypatch, {})  # every peer unavailable: the chain logs it, the refusal path must not
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 8 }\n")
    consult.review_first_edit("claude", {"session_id": "nopeer", "tool_input": {"file_path": str(repo / "main.go")}},
                              str(repo))
    rows = logged(tmp_path)
    assert len(rows) == 1 and rows[0]["mode"] == "first-edit" and "skip" not in rows[0] and rows[0]["peer"] is None


def test_only_first_edit_refusals_are_reported_as_refused(repo, tmp_path, monkeypatch, capsys):
    fake_peers(monkeypatch, {"codex": APPROVE})
    transcript = claude_transcript(tmp_path / "t.jsonl", "Thanks", "You're welcome.")
    run_stop(monkeypatch, capsys, "claude", {"cwd": str(tmp_path), "session_id": "s",
                                             "transcript_path": str(transcript)})
    assert logged(tmp_path)[-1]["skip"] == "answer too short to review"
    text = peer.report(1)
    assert "refused before review" not in text and "Not sent: answer too short to review 1." in text


# Review after a push ("reviewWhen": "push"): nothing is reviewed until the session pushes.

PUSH_CONFIG = {**OWNER_CONFIG, "reviewWhen": "push"}
PUSH_COMMIT = ("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam")


def old_transcript(path, prompt="Fix avg", answer=LONG_ANSWER):
    """A transcript whose session began long before any push in the test."""
    claude_transcript(path, prompt, answer)
    path.write_text(json.dumps({"type": "summary", "timestamp": "2020-01-01T00:00:00.000Z"}) + "\n" + path.read_text())
    return path


def pushed_branch(repo, text, how="update by push"):
    """Commit on a feature branch and move its remote-tracking ref the way a push (or fetch) does."""
    head = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    if head != "feat":
        git(repo, "update-ref", "-m", "fetch", "refs/remotes/origin/main", "HEAD")
        git(repo, "checkout", "-qb", "feat")
        git(repo, "config", "branch.feat.remote", "origin")
        git(repo, "config", "branch.feat.merge", "refs/heads/feat")
    (repo / "main.go").write_text(text)
    git(repo, *PUSH_COMMIT, "change avg")
    git(repo, "update-ref", "-m", how, "refs/remotes/origin/feat", "HEAD")


def push_stop(repo, tmp_path, monkeypatch, capsys, session="p1"):
    return run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(repo), "session_id": session, "transcript_path": str(old_transcript(tmp_path / "t.jsonl"))})


def test_push_mode_leaves_unpushed_work_alone(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    calls = fake_peers(monkeypatch, {"codex": REJECT})
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return -1 }\n")
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    git(repo, *PUSH_COMMIT, "local only")
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert calls == []


def test_push_mode_reviews_each_pushed_head_once(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    seen = capture_diffs(monkeypatch)
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -1 }\n")
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert len(seen) == 1 and "return -1" in seen[0] and "return 0" in seen[0]

    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -2 }\n")
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert len(seen) == 2 and "return -2" in seen[1] and "return 0" not in seen[1]
    assert [row["mode"] for row in logged(tmp_path) if row.get("peer")] == ["push", "push"]


def test_push_mode_sends_findings_back_after_the_push(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    fake_peers(monkeypatch, {"codex": REJECT})
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -1 }\n")
    out = push_stop(repo, tmp_path, monkeypatch, capsys)
    assert out["decision"] == "block" and "wrong sign" in out["reason"] and "pushed" in out["reason"]


def test_push_mode_ignores_commits_that_arrived_by_fetch(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    calls = fake_peers(monkeypatch, {"codex": REJECT})
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -1 }\n", how="fetch: fast-forward")
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert calls == []


def test_push_mode_ignores_a_push_from_before_the_session(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    calls = fake_peers(monkeypatch, {"codex": REJECT})
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -1 }\n")
    monkeypatch.setattr(peer, "session_started", lambda transcript: time.time() + 3600)
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert calls == []


def test_push_mode_turns_an_answer_review_into_a_note(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", PUSH_CONFIG)
    fake_peers(monkeypatch, {"codex": REJECT})
    out = push_stop(repo, tmp_path, monkeypatch, capsys)
    assert "decision" not in out and "wrong sign" in out["systemMessage"] and "Codex" in out["systemMessage"]


def test_push_mode_has_no_first_edit_review(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", PUSH_CONFIG)
    calls = fake_peers(monkeypatch, {"codex": REJECT})
    (repo / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 2 }\n")
    event = {"cwd": str(repo), "session_id": "s1", "tool_input": {"file_path": str(repo / "main.go")}}
    monkeypatch.setattr("sys.stdin", __import__("io").StringIO(json.dumps(event)))
    monkeypatch.delenv("LLMJURY_NESTED", raising=False)
    consult.after_edit("claude")
    assert capsys.readouterr().out == "" and calls == []


def cloned_default_branch(tmp_path, keep_head=True):
    """A clone whose upstream is the default branch, as a normal git clone leaves it."""
    seed = tmp_path / "seed"
    seed.mkdir()
    git(seed, "init", "-q", "-b", "main")
    (seed / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 0 }\n")
    git(seed, "add", ".")
    git(seed, *COMMIT, "init")
    (seed / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return 1 }\n")
    git(seed, *PUSH_COMMIT, "earlier")
    remote = tmp_path / "remote.git"
    git(tmp_path, "init", "-q", "--bare", str(remote))
    git(seed, "remote", "add", "origin", str(remote))
    git(seed, "push", "-q", "origin", "main")
    git(remote, "symbolic-ref", "HEAD", "refs/heads/main")
    work = tmp_path / "work"
    git(tmp_path, "clone", "-q", str(remote), str(work))
    git(work, "remote", "set-url", "origin", "https://github.com/example-org/some-app.git")
    git(work, "remote", "set-url", "--push", "origin", str(remote))
    if not keep_head:
        git(work, "symbolic-ref", "--delete", "refs/remotes/origin/HEAD")
    return work


def push_default(work, value):
    (work / "main.go").write_text(f"package main\n\nfunc avg(xs []int) int {{ return {value} }}\n")
    git(work, *PUSH_COMMIT, "change avg")
    git(work, "push", "-q", "origin", "main")


def test_push_mode_reviews_a_push_to_the_default_branch(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    seen = capture_diffs(monkeypatch)
    work = cloned_default_branch(tmp_path)
    head = subprocess.run(["git", "symbolic-ref", "refs/remotes/origin/HEAD"], cwd=work, capture_output=True, text=True)
    assert head.stdout.strip() == "refs/remotes/origin/main"
    push_default(work, -1)
    assert push_stop(work, tmp_path, monkeypatch, capsys) is None
    assert len(seen) == 1 and "return -1" in seen[0] and "return 1" in seen[0] and "return 0" not in seen[0]

    push_default(work, -2)
    assert push_stop(work, tmp_path, monkeypatch, capsys) is None
    assert len(seen) == 2 and "return -2" in seen[1] and "return -1" in seen[1] and "return 1" not in seen[1]


def test_push_mode_reviews_the_default_branch_when_origin_head_is_absent(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    seen = capture_diffs(monkeypatch)
    work = cloned_default_branch(tmp_path, keep_head=False)
    push_default(work, -1)
    assert push_stop(work, tmp_path, monkeypatch, capsys) is None
    assert len(seen) == 1 and "return -1" in seen[0] and "return 1" in seen[0] and "return 0" not in seen[0]


def rev_parse(cwd, ref="HEAD"):
    return subprocess.run(["git", "rev-parse", ref], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def test_push_mode_diff_starts_at_the_session_push_not_an_older_review(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    seen = capture_diffs(monkeypatch)
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -1 }\n")
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    (repo / "notes.go").write_text("package main\n// landed by fetch\n")
    git(repo, "add", "notes.go")
    git(repo, *COMMIT, "teammate")
    git(repo, "update-ref", "-m", "fetch: fast-forward", "refs/remotes/origin/feat", "HEAD")
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -2 }\n")
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert len(seen) == 2 and "return -2" in seen[1] and "landed by fetch" not in seen[1]


def test_push_mode_reviews_a_push_after_a_later_fetch(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    seen = capture_diffs(monkeypatch)
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -1 }\n")
    pushed = rev_parse(repo)
    (repo / "notes.go").write_text("package main\n// arrived after the push\n")
    git(repo, "add", "notes.go")
    git(repo, *COMMIT, "later fetch")
    git(repo, "update-ref", "-m", "fetch: fast-forward", "refs/remotes/origin/feat", "HEAD")
    git(repo, "reset", "-q", "--hard", pushed)
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert len(seen) == 1 and "return -1" in seen[0] and "arrived after the push" not in seen[0]


def cursor_transcript(path, prompt, answer):
    path.write_text("\n".join(json.dumps(line) for line in [
        {"role": "user", "message": {"content": [{"type": "text", "text":
            f"<timestamp>now</timestamp>\n<user_query>\n{prompt}\n</user_query>"}]}},
        {"role": "assistant", "message": {"content": [{"type": "text", "text": answer}]}},
    ]) + "\n")
    return path


def test_push_mode_cursor_answer_note_does_not_start_another_turn(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", PUSH_CONFIG)
    fake_peers(monkeypatch, {"claude": REJECT})
    transcript = cursor_transcript(tmp_path / "cursor.jsonl", "What does avg return?", LONG_ANSWER)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({
        "status": "completed", "loop_count": 0, "workspace_roots": [str(repo)],
        "conversation_id": "cur-push", "transcript_path": str(transcript)})))
    monkeypatch.delenv("LLMJURY_NESTED", raising=False)
    peer.main("cursor")
    captured = capsys.readouterr()
    assert "followup_message" not in captured.out
    assert "wrong sign" in captured.err and "Claude" in captured.err


def test_push_mode_first_edit_hook_drains_stdin(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", PUSH_CONFIG)
    calls = fake_peers(monkeypatch, {"codex": REJECT})
    event = {"cwd": str(repo), "session_id": "s1", "tool_input": {"file_path": str(repo / "main.go")}}
    stdin = io.StringIO(json.dumps(event))
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.delenv("LLMJURY_NESTED", raising=False)
    consult.after_edit("claude")
    assert stdin.read() == ""
    assert capsys.readouterr().out == "" and calls == []


def test_push_mode_retries_when_the_push_diff_cannot_be_read(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    seen = capture_diffs(monkeypatch)
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -1 }\n")
    real = peer.safe_diff
    monkeypatch.setattr(peer, "safe_diff", lambda *args, **kwargs: None)
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert seen == []
    monkeypatch.setattr(peer, "safe_diff", real)
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert len(seen) == 1 and "return -1" in seen[0]


def test_push_fix_pass_returns_to_the_same_reviewer(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    calls = fake_peers(monkeypatch, {"codex": REJECT, "cursor": APPROVE, "devin": APPROVE, "grok": APPROVE})
    jev_calls = []

    def jev(text, questions, timeout=20):
        jev_calls.append(questions)
        if len(jev_calls) == 1:
            return None  # first push keeps the default chain, so Codex reviews
        return {"answers": {"reviewer": {"choice": "cursor", "confidence": 0.99,
                                         "probabilities": {"cursor": 0.99, "codex": 0.01}}},
                "usage": {"cost": 0.00002}}

    monkeypatch.setattr(peer, "jev_decide", jev)
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -1 }\n")
    first = run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(repo), "session_id": "p-fix",
        "transcript_path": str(old_transcript(tmp_path / "t.jsonl")), "stop_hook_active": False})
    assert first["decision"] == "block" and calls[0][0] == "codex"
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return 1 }\n")
    run_stop(monkeypatch, capsys, "claude", {
        "cwd": str(repo), "session_id": "p-fix",
        "transcript_path": str(old_transcript(tmp_path / "t.jsonl")), "stop_hook_active": True})
    assert [c[0] for c in calls] == ["codex", "codex"]


def test_jev_skip_of_a_push_review_marks_the_head_reviewed(repo, tmp_path, monkeypatch, capsys):
    write_config(tmp_path / "home", {**PUSH_CONFIG, "chatReview": False})
    calls = fake_peers(monkeypatch, {"codex": REJECT})
    sure = {"choice": "skip", "confidence": 0.95, "probabilities": {"skip": 0.97, "review": 0.01}}
    monkeypatch.setattr(peer, "jev_decide", lambda text, questions, timeout=20: {
        "answers": {"review_needed": sure}, "usage": {"cost": 0.00002}})
    pushed_branch(repo, "package main\n\nfunc avg(xs []int) int { return -1 }\n")
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert calls == []
    assert logged(tmp_path)[-1]["skip"] == "JEV judged no review needed"
    assert push_stop(repo, tmp_path, monkeypatch, capsys) is None
    assert calls == []
    assert [row.get("skip") for row in logged(tmp_path) if row.get("skip") == "JEV judged no review needed"] == [
        "JEV judged no review needed"]


def test_sha256_root_push_is_reviewed_against_the_empty_tree(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(peer, "CONFIG", home / ".config" / "llmjury" / "peer-review.json")
    write_config(home, {**PUSH_CONFIG, "chatReview": False})
    seen = capture_diffs(monkeypatch)
    root = tmp_path / "sha256"
    root.mkdir()
    git(root, "init", "-q", "--object-format=sha256", "-b", "main")
    git(root, "remote", "add", "origin", "https://github.com/example-org/some-app.git")
    (root / "main.go").write_text("package main\n\nfunc avg(xs []int) int { return -1 }\n")
    git(root, "add", ".")
    git(root, *COMMIT, "init")
    git(root, "update-ref", "-m", "update by push", "refs/remotes/origin/main", "HEAD")
    git(root, "config", "branch.main.remote", "origin")
    git(root, "config", "branch.main.merge", "refs/heads/main")
    empty = subprocess.run(["git", "hash-object", "-t", "tree", "/dev/null"], cwd=root,
                           capture_output=True, text=True, check=True).stdout.strip()
    assert len(empty) == 64
    assert push_stop(root, tmp_path, monkeypatch, capsys) is None
    assert len(seen) == 1 and "return -1" in seen[0]
