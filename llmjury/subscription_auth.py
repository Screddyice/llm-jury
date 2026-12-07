"""Subscription logins for Claude Code and Codex.

Cursor cloud agents authenticate with dashboard secrets, never API keys.
``CLAUDE_CODE_OAUTH_TOKEN`` is a one-year token from ``claude setup-token``.
``CODEX_AUTH_JSON`` is the contents of ``~/.codex/auth.json`` from ``codex login``.

On a normal workstation those variables are absent and the CLIs keep using
their own logins. API keys are removed only while the cloud marker is set,
because they outrank the subscription token.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from .cliproc import CliRunOutcome, run_cli


CLAUDE_TOKEN = "CLAUDE_CODE_OAUTH_TOKEN"
CODEX_SECRET = "CODEX_AUTH_JSON"
CLOUD_FLAG = "LLMJURY_CURSOR_CLOUD"
CLOUD_MARKER = Path(".llmjury") / "cursor-cloud"

# These outrank CLAUDE_CODE_OAUTH_TOKEN in Claude Code's own precedence.
CLAUDE_API_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
CODEX_API_KEYS = ("OPENAI_API_KEY",)

CLAUDE_MISSING = (
    "not signed in: set the Cursor cloud secret CLAUDE_CODE_OAUTH_TOKEN "
    "to the one-year token from `claude setup-token`. Do not set ANTHROPIC_API_KEY."
)

CODEX_RESEED = (
    "not signed in: Codex login is missing or stale. "
    "Reseed the Cursor cloud secret CODEX_AUTH_JSON from a fresh ~/.codex/auth.json "
    "(mode 600) produced by `codex login` while no other cloud agent is using that login, "
    "or run `codex login --device-auth` in this VM. "
    "Only one cloud agent may use this ChatGPT login at a time, because a refresh rotates the token. "
    "Do not set OPENAI_API_KEY."
)

CODEX_BUSY = (
    "Codex subscription login is in use by another process in this VM. "
    "Run one cloud agent at a time; concurrent refreshes invalidate CODEX_AUTH_JSON."
)

_STALE_MARKERS = (
    "not logged in",
    "not signed in",
    "please log in",
    "please login",
    "could not be refreshed",
    "refresh token",
    "invalid_grant",
    "authentication failed",
    "authentication session",
    "unauthorized",
    "token revoked",
    "session has expired",
    "session expired",
)


def cursor_cloud(env=None):
    """True on a Cursor cloud agent that ran ``deploy/cursor-cloud/start.sh``.

    ``LLMJURY_CURSOR_CLOUD=0`` forces the workstation path even if the marker
    file is present. ``=1`` forces the cloud path without the file.
    """
    source = os.environ if env is None else env
    flag = source.get(CLOUD_FLAG)
    if flag == "0":
        return False
    if flag == "1":
        return True
    return (Path.home() / CLOUD_MARKER).is_file()


def claude_child_env(base=None):
    """Environment for a ``claude`` subprocess. Keeps the subscription token."""
    env = dict(os.environ if base is None else base)
    env.pop("CLAUDECODE", None)
    if cursor_cloud():
        for name in CLAUDE_API_KEYS:
            env.pop(name, None)
    return env


def claude_auth_error(env=None):
    """A stderr line when a cloud run has no subscription token, else None.

    Workstation runs are unchanged: a missing token still means "use ~/.claude".
    """
    source = os.environ if env is None else env
    if not cursor_cloud(source):
        return None
    token = source.get(CLAUDE_TOKEN, "")
    if isinstance(token, str) and token.strip():
        return None
    return CLAUDE_MISSING


def claude_blocked(cmd):
    """A finished process that explains a missing cloud login, or None to proceed."""
    message = claude_auth_error()
    if message is None:
        return None
    return subprocess.CompletedProcess(cmd, 1, "", message)


def codex_child_env(base=None):
    """Environment for a ``codex`` subprocess. Drops API keys on cloud agents."""
    env = dict(os.environ if base is None else base)
    if cursor_cloud():
        for name in CODEX_API_KEYS:
            env.pop(name, None)
    return env


def codex_login_stale(text):
    lowered = (text or "").lower()
    return any(marker in lowered for marker in _STALE_MARKERS)


def with_codex_auth_hint(completed):
    """Append the reseed instruction when a cloud Codex run looks logged out."""
    if completed is None or completed.returncode == 0 or not cursor_cloud():
        return completed
    stderr = completed.stderr or ""
    if "CODEX_AUTH_JSON" in stderr:
        return completed
    if not codex_login_stale(f"{stderr}\n{completed.stdout or ''}"):
        return completed
    if stderr and not stderr.endswith("\n"):
        stderr += "\n"
    stderr += CODEX_RESEED + "\n"
    return subprocess.CompletedProcess(
        completed.args, completed.returncode, completed.stdout, stderr)


def invoke_codex(runner, cmd, timeout, cwd=None):
    """Run Codex with subscription auth, one process at a time on a cloud VM."""
    env = codex_child_env()
    try:
        with codex_account_lock():
            outcome = run_cli(
                lambda command, **kwargs: runner(command, env=env, **kwargs),
                cmd, timeout, cwd=cwd)
    except TimeoutError as exc:
        return CliRunOutcome(
            completed=subprocess.CompletedProcess(cmd, 1, "", str(exc)))
    if outcome.completed is not None:
        outcome.completed = with_codex_auth_hint(outcome.completed)
    return outcome


@contextlib.contextmanager
def codex_account_lock(lock_path=None, timeout=30):
    """Serialize Codex inside one cloud VM.

    The lock cannot cross VMs. Two cloud agents that both refresh the same
    ``auth.json`` still invalidate each other; ``deploy/cursor-cloud/README.md``
    says to run one agent at a time. Workstation calls take no lock.
    """
    if not cursor_cloud():
        yield
        return
    path = Path(lock_path) if lock_path else Path.home() / ".codex" / "llmjury-codex.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(CODEX_BUSY)
                time.sleep(0.05)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _refresh_token(data):
    tokens = data.get("tokens") if isinstance(data, dict) else None
    if isinstance(tokens, dict) and isinstance(tokens.get("refresh_token"), str):
        return tokens["refresh_token"]
    if isinstance(data, dict) and isinstance(data.get("refresh_token"), str):
        return data["refresh_token"]
    return ""


def seed_codex_auth(home=None, raw=None):
    """Write ``CODEX_AUTH_JSON`` to ``~/.codex/auth.json`` (mode 600).

    Prints instructions on stderr, never the secret. Returns 0 even when the
    secret is missing, so a cloud ``start`` script still lets the agent boot.
    A file whose refresh token already differs is left in place: Codex rotates
    that token, and overwriting it with the older secret logs the agent out.
    """
    import sys

    def _warn(message):
        print("llmjury-cloud: " + message, file=sys.stderr, flush=True)

    home = Path(home) if home is not None else Path.home()
    if raw is None:
        raw = os.environ.get(CODEX_SECRET, "")
    dest = home / ".codex" / "auth.json"
    if not str(raw).strip():
        _warn(
            "CODEX_AUTH_JSON is not set. Seed it with the contents of ~/.codex/auth.json "
            "from `codex login`, or run `codex login --device-auth` in this VM. "
            "Only one cloud agent may use that ChatGPT login at a time. Do not set OPENAI_API_KEY."
        )
        return 0
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        _warn(
            "CODEX_AUTH_JSON is not valid JSON. Reseed it from ~/.codex/auth.json. "
            "The secret value was not printed."
        )
        return 0
    if not isinstance(data, dict):
        _warn("CODEX_AUTH_JSON must be a JSON object, the contents of ~/.codex/auth.json.")
        return 0
    mode = data.get("auth_mode")
    if mode not in (None, "chatgpt"):
        _warn(
            'CODEX_AUTH_JSON is not ChatGPT subscription auth. auth_mode must be "chatgpt". '
            "Do not store an API key."
        )
        return 0
    refresh = _refresh_token(data)
    if not refresh:
        _warn(
            "CODEX_AUTH_JSON has no refresh token. Reseed it from a `codex login` ChatGPT session."
        )
        return 0
    if dest.is_file():
        try:
            current = json.loads(dest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeError):
            current = None
        existing = _refresh_token(current) if isinstance(current, dict) else ""
        if existing and existing != refresh:
            os.chmod(dest, 0o600)
            _warn(
                "Keeping ~/.codex/auth.json because its refresh token differs from CODEX_AUTH_JSON. "
                "Copy that file back into the secret before the next boot. "
                "Do not run a second cloud agent against the old secret."
            )
            return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = raw if str(raw).endswith("\n") else str(raw) + "\n"
    temporary = dest.with_name("auth.json.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, text.encode("utf-8"))
    finally:
        os.close(fd)
    os.chmod(temporary, 0o600)
    os.replace(temporary, dest)
    os.chmod(dest, 0o600)
    _warn("Wrote ~/.codex/auth.json from CODEX_AUTH_JSON (mode 600). One cloud agent at a time.")
    return 0
