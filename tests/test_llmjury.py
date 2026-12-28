"""Offline tests — no backend, no network. Covers the two confirmed extract_code bugs
and the per-line output comparison. Run: `python tests/test_llmjury.py` (or pytest)."""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shutil  # noqa: E402
import subprocess  # noqa: E402
import json  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
from pathlib import Path  # noqa: E402

from llmjury import verifiers  # noqa: E402
from llmjury.verifiers import (  # noqa: E402
    extract_code, _same_output, FunctionalCodeVerifier, StdioCodeVerifier,
)


def test_extract_prefers_program_over_trailing_example():
    # chatty model: real solution first, then a usage-example block
    text = ("Here you go:\n```python\ndef add(a, b):\n    return a + b\n```\n"
            "Example:\n```python\nadd(2, 3)\n```")
    assert extract_code(text) == "def add(a, b):\n    return a + b"


def test_extract_handles_truncated_fence():
    text = "```python\ndef add(a, b):\n    return a + b"  # no closing fence
    code = extract_code(text)
    assert "```" not in code
    assert "def add" in code


def test_extract_none_when_no_code():
    assert extract_code("I can't solve this.") is None
    assert extract_code("") is None
    assert extract_code(None) is None


def test_same_output_ignores_trailing_whitespace_per_line():
    assert _same_output("3\n1 2 3 \nDONE\n", "3\n1 2 3\nDONE\n")
    assert _same_output("hi\n", "hi")
    assert not _same_output("3\n1 2 4\n", "3\n1 2 3\n")


def test_functional_verifier_pass_and_fail():
    tests = "def check(c):\n    assert c(2, 3) == 5\n    assert c(-1, 1) == 0\n"
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    assert FunctionalCodeVerifier(tests, "add").verify(good)
    assert not FunctionalCodeVerifier(tests, "add").verify(bad)


def test_functional_verifier_rejects_non_python_oracle_before_generation():
    """A malformed oracle must fail before any paid or long-running model call."""
    invalid = 'const cursor: Cursor = { id: "first" };\n'
    try:
        FunctionalCodeVerifier(invalid, "solve")
        assert False, "TypeScript passed as --tests must be rejected"
    except ValueError as error:
        assert "valid Python" in str(error)


def test_cli_rejects_invalid_tests_before_constructing_backend():
    from types import SimpleNamespace
    from unittest.mock import patch
    from llmjury.cli import cmd_solve

    with tempfile.TemporaryDirectory() as tmp:
        task = Path(tmp) / "task.txt"
        tests = Path(tmp) / "tests.ts"
        task.write_text("implement solve", encoding="utf-8")
        tests.write_text("type Cursor = { id: string }\n", encoding="utf-8")
        args = SimpleNamespace(
            task=str(task), tests=str(tests), cases=None, entry_point=None,
        )
        with patch(
            "llmjury.memguard.exclusive_compute", return_value=(False, "")
        ), patch(
            "llmjury.cli._backend",
            side_effect=AssertionError("backend constructed before verifier validation"),
        ) as backend:
            try:
                cmd_solve(args)
                assert False, "invalid tests must stop the CLI"
            except SystemExit as error:
                assert "invalid --tests verifier" in str(error)
            backend.assert_not_called()


def test_stdio_verifier_pass_and_fail():
    cases = [{"input": "2 3\n", "output": "5\n"}]
    good = "```python\na, b = map(int, input().split())\nprint(a + b)\n```"
    bad = "```python\na, b = map(int, input().split())\nprint(a - b)\n```"
    assert StdioCodeVerifier(cases).verify(good)
    assert not StdioCodeVerifier(cases).verify(bad)


def test_sandbox_blocks_secret_read():
    # The scrubbed env should keep a secret out of the child process.
    os.environ["LLMJURY_TEST_SECRET"] = "topsecret"
    try:
        cases = [{"input": "", "output": "none"}]
        # prints the secret if it leaks, else "none"
        prog = ("```python\nimport os\nprint(os.environ.get('LLMJURY_TEST_SECRET', 'none'))\n```")
        assert StdioCodeVerifier(cases).verify(prog)  # passes only because secret is absent
    finally:
        del os.environ["LLMJURY_TEST_SECRET"]


def _docker_reachable():
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=20).returncode == 0
    except Exception:
        return False


def test_container_cuts_network_when_docker_available():
    # With a daemon reachable, code runs in a --network none container: a benign solution
    # still verifies, but one that tries to phone out during verification must fail.
    # Skipped (returns) where Docker is unavailable, e.g. CI without a daemon — so this
    # never turns CI red, it only adds coverage where a sandbox can actually be built.
    if not _docker_reachable():
        return
    os.environ["LLMJURY_SANDBOX"] = "docker"
    verifiers._provisioned = None                 # force a fresh resolve under the env
    try:
        good = "```python\ndef add(a, b):\n    return a + b\n```"
        net_test = ("import socket\nsocket.setdefaulttimeout(5)\n"
                    "socket.create_connection(('1.1.1.1', 53))\nassert candidate(2, 3) == 5\n")
        assert FunctionalCodeVerifier.from_cases("add", [((2, 3), 5)]).verify(good)
        assert not FunctionalCodeVerifier(net_test, "add").verify(good)
    finally:
        os.environ.pop("LLMJURY_SANDBOX", None)
        verifiers._provisioned = None


class _FakeBackend:
    """Deterministic backend for offline engine tests — no network, no models."""
    name = "ollama"

    def __init__(self, responses):
        self.responses = responses  # {model: [text, ...]}
        self.calls = []

    def complete(self, model, prompt, n=1, temperature=0.7, max_tokens=4000):
        self.calls.append((model, prompt, n, temperature, max_tokens))
        r = self.responses.get(model, [""])
        return [r[i % len(r)] for i in range(n)]


_TESTS = "def check(c):\n    assert c(2, 3) == 5\n"
_GOOD = "```python\ndef add(a, b):\n    return a + b\n```"
_BAD = "```python\ndef add(a, b):\n    return a - b\n```"


def test_sample_budgets_validate_counts_and_keep_default_frontier_behavior():
    from llmjury.engine import sample_counts
    assert sample_counts(4) == (4, 4)
    assert sample_counts(4, 1) == (4, 1)
    for bad in (0, -1, True, False, 1.0, "4", None):
        try:
            sample_counts(bad)
            assert False, "invalid local count must be rejected"
        except ValueError:
            pass
    for bad in (0, -1, True, False, 1.0, "1"):
        try:
            sample_counts(4, bad)
            assert False, "invalid frontier count must be rejected"
        except ValueError:
            pass


def test_frontier_sample_count_validates_selected_defaults_and_explicit_overrides():
    from llmjury.engine import frontier_sample_count

    assert frontier_sample_count(4, backend_name="codex", defaults={"codex": 1}) == 1
    assert frontier_sample_count(4, backend_name="openrouter", defaults={"codex": 1}) == 4
    assert frontier_sample_count(4, 3, "codex", {"codex": 0}) == 3
    assert frontier_sample_count(4, backend_name="openrouter", defaults={"codex": 0}) == 4
    for bad in (0, -1, True, False, 1.0, "4", None):
        for args in ((bad, 1, "codex", {"codex": 1}), (4, None, "codex", {"codex": bad})):
            try:
                frontier_sample_count(*args)
            except ValueError:
                pass
            else:
                assert False, "invalid selected count must be rejected"


def test_frontier_budget_reduces_generation_without_reducing_local_samples():
    from llmjury.engine import Engine

    class Verifier:
        def verify(self, text):
            return text == _GOOD

    local = _FakeBackend({"best": [_BAD], "other": [_BAD]})
    frontier = _FakeBackend({"top": [_GOOD]})
    r = Engine(local, panel=["best", "other"], best="best", k=4, frontier_k=1,
               frontier="top", frontier_backend=frontier).solve("add", Verifier())
    assert r.verified and r.stage == "frontier"
    assert [call[2] for call in local.calls] == [4, 4]
    assert [call[2] for call in frontier.calls] == [1]


def test_frontier_budget_reaches_individual_backend_submissions():
    from llmjury.backends import Backend
    from llmjury.engine import Engine

    class RecordingBackend(Backend):
        name = "codex"

        def __init__(self):
            super().__init__()
            self.calls = []

        def _one(self, model, prompt, temperature, max_tokens):
            self.calls.append(model)
            return _GOOD

    class Verifier:
        def verify(self, text):
            return text == _GOOD

    backend = RecordingBackend()
    r = Engine(backend, k=4, frontier_k=1, frontier="top", use_panel=False).solve("t", Verifier())
    assert r.verified and backend.calls == ["top"]


def test_smaller_frontier_budget_still_rejects_wrong_candidates():
    from llmjury.engine import Engine
    from llmjury.verifiers import FunctionalCodeVerifier

    frontier = _FakeBackend({"top": [_BAD]})
    r = Engine(frontier, k=4, frontier_k=1, frontier="top", use_panel=False).solve(
        "add", FunctionalCodeVerifier(_TESTS, "add"))
    assert not r.verified and r.stage == "unverified"
    assert frontier.calls[0][2] == 1


def test_cli_rejects_invalid_sample_budget_before_provider_creation():
    from unittest.mock import patch
    from llmjury import cli

    for option in ("--k", "--frontier-k"):
        with patch.object(sys, "argv", ["llmjury", "solve", "--task", "unused", option, "0"]), patch(
            "llmjury.cli._backend",
        ) as backend:
            try:
                cli.main()
                assert False, "invalid sample count must stop argument parsing"
            except SystemExit as error:
                assert error.code == 2
            backend.assert_not_called()


def test_cli_keeps_explicit_frontier_budget_separate_from_provider_defaults():
    from unittest.mock import patch
    from llmjury import cli

    for provider, extra, expected in (
        ("codex", [], None), ("openrouter", [], None), ("codex", ["--frontier-k", "3"], 3),
    ):
        argv = ["llmjury", "solve", "--task", "unused", "--frontier-backend", provider] + extra
        with patch.object(sys, "argv", argv), patch.object(cli, "cmd_solve") as solve:
            cli.main()
            assert solve.call_args.args[0].frontier_k == expected
            assert solve.call_args.args[0].k == 4


def test_frontier_defaults_follow_the_actual_provider_and_preserve_python_defaults():
    from llmjury.engine import Engine

    class Verifier:
        def verify(self, text):
            return text == _GOOD

    for explicit, defaults, counts in (
        (None, {"codex": 1}, [4, 1]),
        (3, {"codex": 1}, [3, 3]),
        (None, None, [4, 4]),
    ):
        codex = _FakeBackend({"gpt": [_GOOD]})
        codex.name = "codex"
        openrouter = _FakeBackend({"flash": [_BAD]})
        openrouter.name = "openrouter"
        result = Engine(
            codex, k=4, frontier_k=explicit, frontier_defaults=defaults,
            frontier=["flash", "gpt"], frontier_backend=codex,
            frontier_route={"flash": openrouter}, use_panel=False,
        ).solve("add", Verifier())
        assert result.verified and result.model == "gpt"
        assert [openrouter.calls[0][2], codex.calls[0][2]] == counts


def test_cli_codex_frontier_and_mixed_ladder_rescue_use_one_candidate():
    from unittest.mock import patch
    from llmjury import cli

    for provider, mixed, explicit, expected in (
        ("codex", False, [], [1]),
        ("openrouter", False, [], [4]),
        ("openrouter", True, [], [1, 1]),
        ("openrouter", True, ["--frontier-k", "3"], [3, 3]),
    ):
        local = _FakeBackend({"local": [_BAD]})
        local.name = "openrouter"
        remote = _FakeBackend({"flash": [_GOOD]})
        remote.name = "openrouter"
        codex = _FakeBackend({"gpt": [_BAD if mixed else _GOOD]})
        codex.name = "codex"
        claude = _FakeBackend({"op": [_GOOD]})
        claude.name = "claude"
        backends = {"openrouter": remote, "codex": codex, "claude": claude}
        calls = []

        def backend(name, **kwargs):
            calls.append(name)
            return local if len(calls) == 1 else backends[name]

        frontier = "auto" if mixed else "gpt" if provider == "codex" else "flash"
        ladder = [("gpt", "codex"), ("op", "claude")] if mixed else None
        argv = ["llmjury", "solve", "--task", "task", "--cases", "cases",
                "--entry-point", "add", "--backend", "openrouter", "--models", "local",
                "--frontier", frontier, "--frontier-backend", provider, "--json"] + explicit
        with patch.object(sys, "argv", argv), patch.object(
            cli, "_require_compute_available",
        ), patch.object(cli, "_backend", side_effect=backend), patch.object(
            cli, "_read", side_effect=lambda path: '[{"args": [2, 3], "expected": 5}]'
            if path == "cases" else "implement add",
        ), patch.object(cli, "_cli_frontier_ladder", return_value=ladder), patch.object(
            cli.os, "_exit",
        ) as exit_process:
            cli.main()
            exit_process.assert_called_once_with(0)
        observed = [b.calls[0][2] for b in (remote, codex, claude) if b.calls]
        assert observed == expected
        assert local.calls[0][2] == 4
        if mixed:
            assert "openrouter" not in calls[1:], "a named ladder must not use OpenRouter"
            assert not remote.calls


def test_engine_single_when_best_solves():
    from llmjury.engine import Engine
    from llmjury.verifiers import FunctionalCodeVerifier
    eng = Engine(_FakeBackend({"best": [_GOOD]}), panel=["best", "other"], best="best", k=2)
    r = eng.solve("add", FunctionalCodeVerifier(_TESTS, "add"))
    assert r.verified and r.stage == "single" and r.model == "best"


def test_engine_escalates_to_council():
    from llmjury.engine import Engine
    from llmjury.verifiers import FunctionalCodeVerifier
    # best always wrong; the other council member is correct -> must escalate and pick it
    eng = Engine(_FakeBackend({"best": [_BAD], "other": [_GOOD]}),
                 panel=["best", "other"], best="best", k=2)
    r = eng.solve("add", FunctionalCodeVerifier(_TESTS, "add"))
    assert r.verified and r.stage == "council" and r.model == "other"


def test_engine_unverified_when_nobody_solves():
    from llmjury.engine import Engine
    from llmjury.verifiers import FunctionalCodeVerifier
    eng = Engine(_FakeBackend({"best": [_BAD], "other": [_BAD]}),
                 panel=["best", "other"], best="best", k=2)
    r = eng.solve("add", FunctionalCodeVerifier(_TESTS, "add"))
    assert not r.verified and r.stage == "unverified"


def test_functional_verifier_accepts_body_only():
    # the documented form: just the body of check(), no `def check(candidate):`
    body = "assert candidate(2, 3) == 5\nassert candidate(-1, 1) == 0\n"
    assert FunctionalCodeVerifier(body, "add").verify(_GOOD)
    assert not FunctionalCodeVerifier(body, "add").verify(_BAD)


def test_functional_verifier_from_cases():
    v = FunctionalCodeVerifier.from_cases("add", [((2, 3), 5), ((-1, 1), 0), ((0, 0), 0)])
    assert v.verify(_GOOD)
    assert not v.verify(_BAD)
    # single non-tuple arg convenience (for 1-arg functions)
    sq = "```python\ndef square(x):\n    return x * x\n```"
    assert FunctionalCodeVerifier.from_cases("square", [(5, 25), (3, 9)]).verify(sq)


def test_cli_func_cases_conversion():
    # --cases + --entry-point: JSON cases become (args_tuple, expected) pairs for a call.
    from llmjury.cli import _func_cases
    assert _func_cases([{"args": [2, 3], "expected": 5}]) == [((2, 3), 5)]
    # input/output are accepted as aliases for args/expected
    assert _func_cases([{"input": [2, 3], "output": 5}]) == [((2, 3), 5)]
    # a scalar (non-list) arg is wrapped into a 1-tuple (1-arg functions)
    assert _func_cases([{"args": 5, "expected": 25}]) == [((5,), 25)]
    # JSON types are preserved verbatim (strings stay strings)
    assert _func_cases([{"args": ["a", "b"], "expected": "ab"}]) == [(("a", "b"), "ab")]


def test_cli_func_cases_roundtrip_verifies():
    # The CLI conversion feeds from_cases, which must verify a correct add and reject a wrong one.
    from llmjury.cli import _func_cases
    cases = _func_cases([{"args": [2, 3], "expected": 5}, {"args": [-1, 1], "expected": 0}])
    v = FunctionalCodeVerifier.from_cases("add", cases)
    assert v.verify(_GOOD)
    assert not v.verify(_BAD)


def test_demo_backend_escalates_and_verifies():
    from llmjury.engine import Engine
    from llmjury.backends import DemoBackend
    r = Engine(DemoBackend(), k=2).solve(
        "add", FunctionalCodeVerifier.from_cases("add", [((2, 3), 5)]))
    assert r.verified and r.stage == "council" and r.model == "demo-council"


def test_ollama_backend_disables_thinking_by_default():
    from unittest.mock import patch
    from llmjury.backends import OllamaBackend

    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return b'{"message":{"content":"answer"}}'

    def urlopen(request, timeout):
        requests.append((request, timeout))
        return Response()

    with patch("llmjury.backends.urllib.request.urlopen", side_effect=urlopen):
        assert OllamaBackend().complete("qwen3:8b", "solve", n=1) == ["answer"]

    body = json.loads(requests[0][0].data)
    assert body["think"] is False
    assert body["keep_alive"] == "30s"


def test_openrouter_timeout_is_reported_once_without_hidden_retries():
    import contextlib
    import io
    import urllib.error
    from unittest.mock import patch
    from llmjury.backends import OpenRouterBackend

    backend = OpenRouterBackend(api_key="test", request_timeout=7)
    timeout_errors = [
        TimeoutError("provider stopped responding"),
        urllib.error.URLError(TimeoutError("provider stopped responding")),
    ]

    for timeout_error in timeout_errors:
        calls = 0

        def timeout(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            raise timeout_error

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), \
                patch("llmjury.backends.urllib.request.urlopen", side_effect=timeout):
            assert backend.complete("test/model", "solve", n=1) == [""]

        assert calls == 1
        assert "timed out after 7s" in stderr.getvalue()


def test_openrouter_rejects_non_positive_timeout():
    from llmjury.backends import OpenRouterBackend

    try:
        OpenRouterBackend(api_key="test", request_timeout=0)
        assert False, "zero timeout must be rejected"
    except ValueError as error:
        assert "greater than zero" in str(error)


def test_ollama_cache_separates_thinking_modes():
    from unittest.mock import patch
    from llmjury.backends import OllamaBackend

    calls = []

    class Response:
        def __init__(self, content):
            self.content = content

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps({"message": {"content": self.content}}).encode()

    def urlopen(request, timeout):
        body = json.loads(request.data)
        calls.append(body)
        return Response("reasoned" if body["think"] else "direct")

    with tempfile.TemporaryDirectory() as tmp, \
            patch("llmjury.backends.urllib.request.urlopen", side_effect=urlopen):
        cache = str(Path(tmp) / "responses.jsonl")
        direct = OllamaBackend(cache_path=cache, think=False)
        assert direct.complete("qwen3:8b", "solve", n=1) == ["direct"]
        reasoned = OllamaBackend(cache_path=cache, think=True)
        assert reasoned.complete("qwen3:8b", "solve", n=1) == ["reasoned"]

    assert len(calls) == 2


def test_codex_backend_runs_ephemeral_read_only_generation():
    from llmjury.backends import CodexBackend

    calls = []

    def runner(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, stdout=_GOOD + "\n", stderr="")

    backend = CodexBackend(runner=runner)
    assert backend.complete("gpt-test", "write add", n=1) == [_GOOD]
    cmd, kw = calls[0]
    assert cmd[:2] == ["codex", "exec"]
    assert "--ephemeral" in cmd and "read-only" in cmd
    assert "--ignore-user-config" in cmd and "--ignore-rules" in cmd
    assert cmd.count("--disable") == 2
    assert "shell_tool" in cmd and "unified_exec" in cmd
    assert cmd[cmd.index("--model") + 1] == "gpt-test"
    assert 'model_reasoning_effort="low"' in cmd
    assert cmd[-1] == "write add"
    assert kw["timeout"] == 600 and not kw["check"]


def test_claude_backend_runs_ephemeral_tool_free_generation():
    from llmjury.backends import ClaudeBackend

    calls = []

    def runner(cmd, **kw):
        calls.append((cmd, kw, os.path.isdir(kw["cwd"])))
        return subprocess.CompletedProcess(cmd, 0, stdout=_GOOD + "\n", stderr="")

    old = os.environ.get("CLAUDECODE")
    os.environ["CLAUDECODE"] = "1"
    try:
        backend = ClaudeBackend(runner=runner)
        assert backend.complete("opus", "write add", n=1) == [_GOOD]
    finally:
        if old is None:
            os.environ.pop("CLAUDECODE", None)
        else:
            os.environ["CLAUDECODE"] = old

    cmd, kw, cwd_existed = calls[0]
    assert cmd[:2] == ["claude", "--print"]
    assert "--safe-mode" in cmd and "--no-session-persistence" in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert cmd[cmd.index("--permission-prompts") + 1] == "none"
    assert cmd[cmd.index("--model") + 1] == "opus"
    assert cmd[-1] == "write add"
    assert kw["env"].get("CLAUDECODE") is None
    assert cwd_existed and kw["timeout"] == 600 and not kw["check"]


def _with_env(overrides, fn):
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return fn()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_claude_backend_falls_back_to_default_login_when_config_dir_has_none():
    # The Claude desktop app runs sessions with CLAUDE_CONFIG_DIR pointing at a
    # directory that holds no login of its own (the app authenticates its own
    # process). A nested `claude` there prints "Not logged in" on stdout and
    # exits 1, which silently killed the final rescue tier.
    import contextlib
    import io
    from llmjury.backends import ClaudeBackend

    envs = []

    def runner(cmd, **kw):
        envs.append(kw["env"].get("CLAUDE_CONFIG_DIR"))
        if kw["env"].get("CLAUDE_CONFIG_DIR"):
            return subprocess.CompletedProcess(
                cmd, 1, stdout="Not logged in · Please run /login\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout=_GOOD + "\n", stderr="")

    err = io.StringIO()

    def run():
        backend = ClaudeBackend(runner=runner)
        with contextlib.redirect_stderr(err):
            first = backend.complete("opus", "write add", n=1)
            second = backend.complete("opus", "write add again", n=1)
        return first, second

    first, second = _with_env(
        {"CLAUDECODE": "1", "CLAUDE_CONFIG_DIR": "/tmp/no-login-here"}, run)
    assert first == [_GOOD] and second == [_GOOD]
    # One failed attempt under the configured dir, then the default login for
    # this call and every later one.
    assert envs == ["/tmp/no-login-here", None, None]
    assert "not logged in" in err.getvalue().lower()
    assert "/tmp/no-login-here" in err.getvalue()


def test_claude_backend_reports_stdout_reason_when_stderr_is_empty():
    import contextlib
    import io
    from llmjury.backends import ClaudeBackend

    def runner(cmd, **kw):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="Not logged in · Please run /login\n", stderr="")

    err = io.StringIO()

    def run():
        with contextlib.redirect_stderr(err):
            return ClaudeBackend(runner=runner).complete("opus", "write add", n=1)

    assert _with_env({"CLAUDECODE": "1", "CLAUDE_CONFIG_DIR": None}, run) == [""]
    assert "exited 1: Not logged in" in err.getvalue()


def test_cli_backend_builds_codex_provider():
    from unittest.mock import patch
    from llmjury.cli import _backend

    with patch("llmjury.backends.shutil.which", return_value="/usr/local/bin/codex"):
        assert _backend("codex").name == "codex"


def test_cli_backend_builds_claude_provider():
    from unittest.mock import patch
    from llmjury.cli import _backend

    with patch("llmjury.backends.shutil.which", return_value="/usr/local/bin/claude"):
        assert _backend("claude").name == "claude"


def test_cli_backend_can_enable_ollama_thinking():
    from llmjury.cli import _backend

    backend = _backend("ollama", think=True)
    assert backend.think is True


def test_frontier_label_keeps_explicit_codex_model_intact():
    from llmjury.cli import _frontier_label
    assert _frontier_label("gpt-5.6-sol") == "gpt-5.6-sol"
    assert _frontier_label(["model-a", "model-b"]) == "model-a -> model-b"


def test_cli_open_frontier_stays_an_explicit_openrouter_ladder():
    from llmjury.cli import _frontier_models
    from llmjury.panels import OPEN_SOURCE_FRONTIER
    assert _frontier_models("open", "openrouter") == OPEN_SOURCE_FRONTIER
    assert _frontier_models("custom/model", "openrouter") == "custom/model"
    try:
        _frontier_models("open", "codex")
        assert False, "open must reject non-OpenRouter frontier backends"
    except ValueError:
        pass


def test_cli_auto_frontier_runs_on_the_lab_clis_host_first():
    """Foundation models go through their own lab's CLI, never OpenRouter."""
    from unittest.mock import patch
    from llmjury.cli import _cli_frontier_ladder
    from llmjury.panels import CLAUDE_BEST, CODEX_BEST

    both = lambda name: f"/usr/local/bin/{name}"
    clean = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}
    with patch.dict(os.environ, clean, clear=True), \
            patch("llmjury.cli.shutil.which", side_effect=both):
        assert _cli_frontier_ladder("auto") == [(CODEX_BEST, "codex"), (CLAUDE_BEST, "claude")]
    with patch.dict(os.environ, {"CLAUDECODE": "1"}, clear=False), \
            patch("llmjury.cli.shutil.which", side_effect=both):
        assert _cli_frontier_ladder("auto") == [(CLAUDE_BEST, "claude"), (CODEX_BEST, "codex")]
    with patch.dict(os.environ, clean, clear=True), patch(
            "llmjury.cli.shutil.which",
            side_effect=lambda name: both(name) if name == "claude" else None):
        assert _cli_frontier_ladder("auto") == [(CLAUDE_BEST, "claude")]
    with patch("llmjury.cli.shutil.which", return_value=None):
        assert _cli_frontier_ladder("auto") == []
    assert _cli_frontier_ladder("open") is None
    assert _cli_frontier_ladder("gpt-5.6-sol") is None
    assert _cli_frontier_ladder(None) is None


def test_cli_named_frontier_aliases_resolve_to_the_claude_cli():
    from unittest.mock import patch
    from llmjury.cli import _cli_frontier_ladder
    from llmjury.panels import FRONTIER_ALIASES

    with patch("llmjury.cli.shutil.which", return_value="/usr/local/bin/claude"):
        assert _cli_frontier_ladder("opus") == [("opus", "claude")]
        assert _cli_frontier_ladder("fable") == [("fable", "claude")]
    for slugs in FRONTIER_ALIASES.values():
        assert not any(s.startswith(("anthropic/", "openai/")) for s in slugs)


def test_openrouter_never_returns_thinking_as_an_answer():
    """A truncated reasoning model leaves content empty and reasoning full of prose.

    Passing that through as a candidate burns a verifier pass on text that was
    never an answer; only reasoning that actually carries code is recoverable.
    """
    from llmjury.backends import _answer_from_reasoning
    assert _answer_from_reasoning("The user is asking for a function.") == ""
    assert _answer_from_reasoning("") == ""
    assert _answer_from_reasoning(None) == ""
    stranded = "```python\ndef add(a, b):\n    return a + b\n```"
    assert _answer_from_reasoning(stranded) == stranded


def test_backend_retries_cached_empty_provider_failures():
    """A provider outage must not become a permanent cached response."""
    from llmjury.backends import Backend

    class FlakyBackend(Backend):
        name = "flaky"

        def __init__(self, cache_path):
            super().__init__(cache_path=cache_path)
            self.calls = 0

        def _one(self, model, prompt, temperature, max_tokens):
            self.calls += 1
            return "" if self.calls == 1 else _GOOD

    with tempfile.TemporaryDirectory() as td:
        cache_path = os.path.join(td, "cache.jsonl")
        backend = FlakyBackend(cache_path)
        assert backend.complete("model", "prompt", n=1) == [""]
        assert backend.complete("model", "prompt", n=1) == [_GOOD]
        assert backend.calls == 2

        with open(cache_path, encoding="utf-8") as fh:
            cached = [json.loads(line)["v"] for line in fh]
        assert cached == [_GOOD]


def test_backend_ignores_empty_failures_from_an_existing_cache():
    """Old cached outages must heal on the next successful provider call."""
    from llmjury.backends import Backend
    from llmjury.cache import Cache

    class HealthyBackend(Backend):
        name = "healthy"

        def __init__(self, cache_path):
            super().__init__(cache_path=cache_path)
            self.calls = 0

        def _one(self, model, prompt, temperature, max_tokens):
            self.calls += 1
            return _GOOD

    with tempfile.TemporaryDirectory() as td:
        cache_path = os.path.join(td, "cache.jsonl")
        key = Cache.key("healthy", "model", 0.7, 4000, 0, "prompt")
        Cache(cache_path).put(key, "")

        backend = HealthyBackend(cache_path)
        assert backend.complete("model", "prompt", n=1) == [_GOOD]
        assert backend.calls == 1


def test_frontier_tier_gets_token_headroom_for_reasoning():
    """Reasoning tokens count against max_tokens, so the last tier needs more."""
    from llmjury.engine import Engine
    from llmjury.verifiers import FunctionalCodeVerifier
    council = _FakeBackend({"local": [_BAD]})
    frontier = _FakeBackend({"top": [_GOOD]})
    eng = Engine(council, panel=["local"], best="local", k=1, max_tokens=4000,
                 frontier="top", frontier_backend=frontier)
    assert eng.frontier_max_tokens == 8000
    eng.solve("add", FunctionalCodeVerifier.from_cases("add", [((2, 3), 5)]))
    # the council keeps its own budget; only the frontier call is widened
    assert council.calls[0][-1] == 4000
    assert frontier.calls[0][-1] == 8000

    explicit = Engine(council, panel=["local"], best="local", k=1,
                      max_tokens=4000, frontier="top", frontier_backend=frontier,
                      frontier_max_tokens=32000)
    assert explicit.frontier_max_tokens == 32000


def test_engine_frontier_escalation():
    from llmjury.engine import Engine
    # local council fails everything; a separate frontier backend solves it on the last tier
    council = _FakeBackend({"best": [_BAD], "other": [_BAD]})
    frontier_bk = _FakeBackend({"front": [_GOOD]})
    eng = Engine(council, panel=["best", "other"], best="best", k=2,
                 frontier="front", frontier_backend=frontier_bk)
    r = eng.solve("add", FunctionalCodeVerifier.from_cases("add", [((2, 3), 5)]))
    assert r.verified and r.stage == "frontier" and r.model == "front"


def test_engine_frontier_ladder_is_verifier_gated():
    from llmjury.engine import Engine
    from llmjury.verifiers import FunctionalCodeVerifier
    # The local council and cheap cloud tier fail; the strong final tier passes.
    # Ordering matters: later models must not run after a verified result.
    local = _FakeBackend({"local": [_BAD]})
    frontier = _FakeBackend({"flash": [_BAD], "pro": [_GOOD], "unused": [_GOOD]})
    r = Engine(local, panel=["local"], best="local", k=1,
               frontier=["flash", "pro", "unused"], frontier_backend=frontier) \
        .solve("implement add", FunctionalCodeVerifier.from_cases("add", [((2, 3), 5)]))
    assert r.verified and r.stage == "frontier" and r.model == "pro"
    assert [call[0] for call in frontier.calls] == ["flash", "pro"]


def test_engine_routes_a_frontier_rescue_to_its_own_backend():
    from llmjury.engine import Engine
    from llmjury.verifiers import FunctionalCodeVerifier

    local = _FakeBackend({"local": [_BAD]})
    openrouter = _FakeBackend({"flash": [_BAD]})
    codex = _FakeBackend({"gpt": [_GOOD]})
    result = Engine(
        local,
        panel=["local"],
        best="local",
        k=1,
        frontier=["flash", "gpt"],
        frontier_backend=openrouter,
        frontier_route={"gpt": codex},
    ).solve("implement add", FunctionalCodeVerifier.from_cases("add", [((2, 3), 5)]))

    assert result.verified and result.model == "gpt"
    assert [call[0] for call in openrouter.calls] == ["flash"]
    assert [call[0] for call in codex.calls] == ["gpt"]


def test_timeout_is_bounded():
    import time
    slow = "```python\ndef f():\n    import time\n    time.sleep(30)\n```"
    t = time.time()
    ok = FunctionalCodeVerifier("def check(c):\n    c()\n", "f", timeout=2).verify(slow)
    assert not ok and (time.time() - t) < 10  # reaped near the timeout, not after 30s


def test_engine_routes_brain_panelist_to_its_own_backend():
    # A2: an extra panelist ("jarvis-brain") generates through its OWN backend via
    # `route`, not the shared council backend. Council members are all wrong; only
    # the routed brain solves -> proves routing works and the brain joins the council.
    from llmjury.engine import Engine
    from llmjury.verifiers import FunctionalCodeVerifier
    council = _FakeBackend({"best": [_BAD], "other": [_BAD]})       # no "jarvis-brain" key
    brain = _FakeBackend({"jarvis-brain": [_GOOD]})
    eng = Engine(council, panel=["best", "other", "jarvis-brain"], best="best", k=2,
                 route={"jarvis-brain": brain})
    r = eng.solve("add", FunctionalCodeVerifier(_TESTS, "add"))
    assert r.verified and r.stage == "council" and r.model == "jarvis-brain"


def test_engine_route_empty_uses_shared_backend():
    # Regression: with no route, every panelist uses the shared backend (unchanged path).
    from llmjury.engine import Engine
    from llmjury.verifiers import FunctionalCodeVerifier
    eng = Engine(_FakeBackend({"best": [_GOOD]}), panel=["best"], best="best", k=1)
    r = eng.solve("add", FunctionalCodeVerifier(_TESTS, "add"))
    assert r.verified and r.model == "best"


class _NeverVerifies:
    """Sandbox-free verifier so timing tests measure decode, not docker startup."""
    def verify(self, text):
        return False


class _VerifiesGood:
    def verify(self, text):
        return bool(text) and "a + b" in text


def test_engine_stage_decodes_concurrently():
    # Every sample takes ~0.25s to "decode". Serially, 3 models x k=2 = 1.5s of
    # decode; with per-sample futures the stages overlap internally:
    # ~0.25s (stage 1) + ~0.25s (stage 2, both panelists at once) + overhead.
    import time
    from llmjury.backends import Backend
    from llmjury.engine import Engine

    class _SlowBad(Backend):
        name = "slow"

        def _one(self, model, prompt, temperature, max_tokens):
            time.sleep(0.25)
            return _BAD

    eng = Engine(_SlowBad(), panel=["best", "p1", "p2"], best="best", k=2)
    t = time.time()
    r = eng.solve("add", _NeverVerifies())
    wall = time.time() - t
    assert not r.verified and r.attempts == 6
    assert wall < 1.2, f"council decode looks serialized: {wall:.2f}s for 6x0.25s samples"


def test_engine_early_exit_does_not_wait_for_slow_samples():
    # First sample verifies instantly; its k-1 siblings hang. solve() must return
    # on the verified sample without joining the stragglers.
    import time
    import threading
    from llmjury.backends import Backend
    from llmjury.engine import Engine

    class _FirstFastRestSlow(Backend):
        name = "mixed"

        def __init__(self, **kw):
            super().__init__(**kw)
            self._lock = threading.Lock()
            self._calls = 0

        def _one(self, model, prompt, temperature, max_tokens):
            with self._lock:
                self._calls += 1
                first = self._calls == 1
            if not first:
                time.sleep(1.5)
            return _GOOD

    eng = Engine(_FirstFastRestSlow(), panel=["best"], best="best", k=3)
    t = time.time()
    r = eng.solve("add", _VerifiesGood())
    wall = time.time() - t
    assert r.verified and r.stage == "single"
    assert wall < 1.0, f"early exit waited for abandoned samples: {wall:.2f}s"


def test_delegate_prompt_reports_only_task_blockers():
    """User-level rules (e.g. a to-do MCP tool) can be unreachable in a headless,
    never-approve run. That must not surface as a blocker on a finished task."""
    from llmjury.delegation import DELEGATE_PROMPT

    prompt = DELEGATE_PROMPT.format(planner="Claude Code", task="Fix add().")
    assert "approval" in prompt
    assert "Skip optional bookkeeping" in prompt
    assert "Leave `blockers` empty when the task is complete" in prompt
    assert "`notes`" in prompt


def test_handoff_notes_keep_side_remarks_out_of_blockers():
    """A finished run with a side remark reports it as a note, not a blocker."""
    from llmjury.delegation import HANDOFF_SCHEMA, CodexDelegator, validate_handoff

    assert "notes" in HANDOFF_SCHEMA["required"]
    base = {"status": "completed", "summary": "Done.", "changed_files": ["calc.py"],
            "tests": ["pytest (pass)"], "blockers": []}
    assert validate_handoff({**base, "notes": ["work-state tool unavailable"]})
    assert validate_handoff(base)  # older runners without notes stay valid
    assert not validate_handoff({**base, "notes": [1]})

    def runner(cmd, **kw):
        output = Path(cmd[cmd.index("--output-last-message") + 1])
        output.write_text(json.dumps(
            {**base, "notes": ["work-state tool unavailable"]}), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with tempfile.TemporaryDirectory() as workspace:
        result = CodexDelegator(runner=runner).delegate("Fix add().", workspace)
    assert result.status == "completed" and result.blockers == []
    assert result.notes == ["work-state tool unavailable"]
    assert result.to_dict()["notes"] == ["work-state tool unavailable"]


def test_codex_delegator_uses_workspace_write_and_repo_rules():
    from llmjury.delegation import CodexDelegator

    calls = []

    def runner(cmd, **kw):
        calls.append((cmd, kw))
        output = Path(cmd[cmd.index("--output-last-message") + 1])
        output.write_text(json.dumps({
            "status": "completed",
            "summary": "Implemented the bounded change.",
            "changed_files": ["llmjury/example.py"],
            "tests": ["python tests/test_llmjury.py (pass)"],
            "blockers": [],
        }), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with tempfile.TemporaryDirectory() as workspace:
        result = CodexDelegator(runner=runner).delegate(
            "Implement the parser and run its tests.", workspace, model="gpt-test")

    cmd, kwargs = calls[0]
    assert result.status == "completed" and result.returncode == 0
    assert result.changed_files == ["llmjury/example.py"]
    assert cmd[:3] == ["codex", "exec", "--ephemeral"]
    assert cmd[cmd.index("--sandbox") + 1] == "workspace-write"
    assert "--ignore-user-config" not in cmd and "--ignore-rules" not in cmd
    assert "--output-schema" in cmd and "--output-last-message" in cmd
    assert "shell_environment_policy.inherit=core" in cmd
    assert "gpt-test" in cmd
    assert kwargs["timeout"] == 1800
    prompt = cmd[-1]
    assert "Implement the parser" in prompt
    assert "AGENTS.md" in prompt and "--backend ollama" in prompt


def test_codex_delegator_reports_invalid_handoff_as_blocked():
    from llmjury.delegation import CodexDelegator

    def runner(cmd, **kw):
        output = Path(cmd[cmd.index("--output-last-message") + 1])
        output.write_text(json.dumps({
            "status": "surprise", "summary": "invalid", "changed_files": [],
            "tests": [], "blockers": [],
        }), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 2, "", "authentication failed")

    with tempfile.TemporaryDirectory() as workspace:
        result = CodexDelegator(runner=runner).delegate("Do the thing", workspace)
    assert result.status == "blocked" and result.returncode == 2
    assert "authentication failed" in result.blockers[0]


def test_codex_delegator_nonzero_exit_overrides_completed_handoff():
    from llmjury.delegation import CodexDelegator

    def runner(cmd, **kw):
        output = Path(cmd[cmd.index("--output-last-message") + 1])
        output.write_text(json.dumps({
            "status": "completed", "summary": "claimed success", "changed_files": [],
            "tests": [], "blockers": [],
        }), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 3, "", "")

    with tempfile.TemporaryDirectory() as workspace:
        result = CodexDelegator(runner=runner).delegate("Do the thing", workspace)
    assert result.status == "blocked" and result.returncode == 3
    assert result.blockers == ["Codex exited with status 3."]


def _claude_envelope(payload):
    return json.dumps({"type": "result", "is_error": False, "structured_output": payload})


def test_claude_delegator_confines_tools_and_drops_nested_marker():
    from unittest.mock import patch
    from llmjury.delegation import ClaudeDelegator

    calls = []

    def runner(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, _claude_envelope({
            "status": "completed", "summary": "done", "changed_files": ["a.py"],
            "tests": ["pytest (pass)"], "blockers": [],
        }), "")

    with tempfile.TemporaryDirectory() as workspace:
        with patch.dict(os.environ, {"CLAUDECODE": "1"}):
            result = ClaudeDelegator(runner=runner).delegate("Fix the parser.", workspace)
        cmd, kw = calls[0]
        assert kw["cwd"] == str(Path(workspace).resolve())
    assert result.status == "completed" and result.changed_files == ["a.py"]
    assert cmd[:2] == ["claude", "--print"]
    assert cmd[cmd.index("--permission-mode") + 1] == "acceptEdits"
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd
    settings = json.loads(cmd[cmd.index("--settings") + 1])
    assert settings["sandbox"]["enabled"] and not settings["sandbox"]["allowUnsandboxedCommands"]
    assert "CLAUDECODE" not in kw["env"]
    assert "planned by Codex" in cmd[-1] and "Fix the parser." in cmd[-1]


def test_claude_review_is_read_only_and_rejects_bad_verdict():
    from llmjury.delegation import ClaudeDelegator

    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, _claude_envelope({
            "verdict": "maybe", "summary": "?", "findings": [],
        }), "")

    with tempfile.TemporaryDirectory() as workspace:
        review = ClaudeDelegator(runner=runner).review("task", "diff --git a b", workspace)
    cmd = calls[0]
    assert cmd[cmd.index("--tools") + 1] == "Read,Glob,Grep"
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert "--settings" not in cmd
    assert review.verdict == "error" and review.reviewer == "Claude"


class _FakeAgent:
    def __init__(self, name, handoffs=(), verdicts=()):
        from llmjury.delegation import DelegationResult, ReviewResult
        self.name = name
        self.tasks, self.diffs = [], []
        self._handoffs = [DelegationResult(s, "x", [], [], []) for s in handoffs]
        self._verdicts = [ReviewResult(v, "y", ["a.py: off by one"], name) for v in verdicts]

    def delegate(self, task, workspace, **kw):
        self.tasks.append(task)
        return self._handoffs.pop(0)

    def review(self, task, diff, workspace, **kw):
        self.diffs.append(diff)
        return self._verdicts.pop(0)


def _snapshots(*trees):
    trees = list(trees)
    return lambda workspace: trees.pop(0)


def test_cross_delegate_sends_findings_back_to_executor_then_rereviews():
    from llmjury.delegation import cross_delegate

    executor = _FakeAgent("Claude", handoffs=["completed", "completed"])
    reviewer = _FakeAgent("Codex", verdicts=["changes_requested", "approve"])
    result, reviews = cross_delegate(
        executor, reviewer, "Add the parser.", ".", rounds=1,
        snapshot=_snapshots("t0", "t1", "t2"), diff=lambda w, a, b: f"{a}..{b}")
    assert [r.verdict for r in reviews] == ["changes_requested", "approve"]
    assert reviewer.diffs == ["t0..t1", "t0..t2"]
    assert "a.py: off by one" in executor.tasks[1] and "Add the parser." in executor.tasks[1]
    assert result.status == "completed"


def test_cross_delegate_stops_after_rounds_and_skips_blocked_or_empty_work():
    from llmjury.delegation import cross_delegate

    executor = _FakeAgent("Codex", handoffs=["completed"])
    reviewer = _FakeAgent("Claude", verdicts=["changes_requested"])
    _, reviews = cross_delegate(executor, reviewer, "t", ".", rounds=0,
                                snapshot=_snapshots("t0", "t1"), diff=lambda *a: "d")
    assert len(reviews) == 1 and len(executor.tasks) == 1

    blocked = _FakeAgent("Codex", handoffs=["blocked"])
    _, reviews = cross_delegate(blocked, reviewer, "t", ".",
                                snapshot=_snapshots("t0"), diff=lambda *a: "d")
    assert reviews == []

    unchanged = _FakeAgent("Codex", handoffs=["completed"])
    _, reviews = cross_delegate(unchanged, reviewer, "t", ".",
                                snapshot=_snapshots("t0", "t0"), diff=lambda *a: "")
    assert reviews == []


def test_snapshot_tree_diffs_untracked_files_without_touching_the_index():
    from llmjury.delegation import snapshot_tree, tree_diff

    with tempfile.TemporaryDirectory() as workspace:
        subprocess.run(["git", "init", "-q", workspace], check=True)
        Path(workspace, "a.py").write_text("x = 1\n")
        before = snapshot_tree(workspace)
        Path(workspace, "b.py").write_text("y = 2\n")
        after = snapshot_tree(workspace)
        change = tree_diff(workspace, before, after)
        status = subprocess.run(["git", "-C", workspace, "status", "--porcelain"],
                                capture_output=True, text=True).stdout
    assert "b/b.py" in change and "+y = 2" in change and "a.py" not in change
    assert status.startswith("??")  # nothing was staged in the real index
    with tempfile.TemporaryDirectory() as plain:
        assert snapshot_tree(plain) is None


def test_snapshot_tree_keeps_tracked_files_that_gitignore_matches():
    """A tracked file under an ignored path is not a deletion (hyperscale's .claude/git-hooks)."""
    from llmjury.delegation import snapshot_tree, tree_diff

    with tempfile.TemporaryDirectory() as workspace:
        git = ["git", "-C", workspace, "-c", "user.email=t@t", "-c", "user.name=t",
               "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", workspace], check=True)
        Path(workspace, "hooks").mkdir()
        Path(workspace, "hooks", "pre-push").write_text("exit 1\n")
        Path(workspace, "a.py").write_text("x = 1\n")
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-q", "-m", "init"], check=True)
        Path(workspace, ".gitignore").write_text("hooks/\n")
        head = subprocess.run([*git, "rev-parse", "HEAD^{tree}"], capture_output=True,
                              text=True).stdout.strip()
        unchanged = tree_diff(workspace, head, snapshot_tree(workspace))
        Path(workspace, "hooks", "pre-push").unlink()
        removed = tree_diff(workspace, head, snapshot_tree(workspace))
    assert "hooks/pre-push" not in unchanged and "b/.gitignore" in unchanged
    assert "deleted file" in removed and "hooks/pre-push" in removed


def test_validate_handoff_requires_exact_typed_schema():
    from llmjury.delegation import validate_handoff

    valid = {
        "status": "completed", "summary": "done", "changed_files": ["a.py"],
        "tests": ["pytest (pass)"], "blockers": [],
    }
    assert validate_handoff(valid)
    assert not validate_handoff({**valid, "status": "done"})
    assert not validate_handoff({**valid, "changed_files": [1]})
    assert not validate_handoff({**valid, "extra": True})
    assert not validate_handoff(None)


def test_baked_system_warnings_flag_contaminated_tags():
    from llmjury.backends import baked_system_warnings

    sizes = {"phi4": 0, "gemma3:12b-fable": 186191, "tiny-persona": 1500}
    msgs = baked_system_warnings(list(sizes), sizes.get)
    # only the tag over the threshold is flagged, and the message is actionable
    assert len(msgs) == 1
    assert "gemma3:12b-fable" in msgs[0]
    assert "182 KB" in msgs[0]
    assert "pristine" in msgs[0]
    # a probe failure (None) must not produce a false warning
    assert baked_system_warnings(["phi4"], lambda m: None) == []
    # duplicates are reported once
    assert len(baked_system_warnings(
        ["fat", "fat"], lambda m: 50_000)) == 1


def test_install_claude_skill_is_idempotent_and_refuses_overwrite():
    from llmjury.claude_integration import SKILL, install_claude_skill

    with tempfile.TemporaryDirectory() as project:
        path, changed = install_claude_skill("project", project)
        assert changed and path.read_text(encoding="utf-8") == SKILL
        same_path, changed = install_claude_skill("project", project)
        assert same_path == path and not changed
        path.write_text("custom skill", encoding="utf-8")
        try:
            install_claude_skill("project", project)
            assert False, "a custom skill must not be overwritten without --force"
        except FileExistsError:
            pass
        _, changed = install_claude_skill("project", project, force=True)
        assert changed and path.read_text(encoding="utf-8") == SKILL


def test_install_claude_fusion_agent_is_router_independent():
    from llmjury.claude_integration import AGENT, install_claude_agent

    with tempfile.TemporaryDirectory() as project:
        path, changed = install_claude_agent("project", project)
        assert changed and path.read_text(encoding="utf-8") == AGENT
        assert path.name == "llm-jury-fusion.md"
        assert path.parent.name == "agents"
        frontmatter = AGENT.split("---")[1]
        assert "name: llm-jury-fusion" in frontmatter
        assert "model:" not in frontmatter, \
            "a model pin would break sessions without a local router (Claude desktop app)"
        assert "llmjury solve" in AGENT
        assert "--backend ollama" in AGENT
        same_path, changed = install_claude_agent("project", project)
        assert same_path == path and not changed
        path.write_text("custom agent", encoding="utf-8")
        try:
            install_claude_agent("project", project)
            assert False, "a custom agent must not be overwritten without --force"
        except FileExistsError:
            pass
        _, changed = install_claude_agent("project", project, force=True)
        assert changed and path.read_text(encoding="utf-8") == AGENT


def test_fusion_agent_preflight_checks_the_default_local_panel():
    # The agent's preflight once required `phi4`, a tag the default panel dropped
    # after that panel over-committed a 36 GB host. An agent that insists on a
    # model nobody pulls stops every run before it starts.
    from llmjury.claude_integration import AGENT, SKILL
    from llmjury.panels import LOCAL_BEST, LOCAL_PANEL

    for tag in [LOCAL_BEST, *LOCAL_PANEL]:
        assert f"`{tag}`" in AGENT, tag
    assert "`phi4`" not in AGENT
    assert "Phi-4" not in SKILL


def test_claude_planner_is_read_only_and_parses_structured_envelope():
    from llmjury.planning import ClaudePlanner

    calls = []
    plan = {
        "status": "planned", "summary": "Two bounded steps.",
        "steps": [{
            "id": "step-1", "objective": "Implement parser",
            "acceptance": "focused tests pass", "files": ["parser.py"],
        }],
        "risks": ["Preserve compatibility"], "questions": [],
    }

    def runner(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(
            cmd, 0, json.dumps({"type": "result", "structured_output": plan}), "")

    with tempfile.TemporaryDirectory() as workspace:
        result = ClaudePlanner(runner=runner).plan(
            "Plan the parser change", workspace, model="claude-test")
        expected_workspace = str(Path(workspace).resolve())

    cmd, kwargs = calls[0]
    assert result.status == "planned" and result.steps[0]["id"] == "step-1"
    assert kwargs["cwd"] == expected_workspace and kwargs["timeout"] == 900
    assert cmd[cmd.index("--permission-mode") + 1] == "plan"
    assert cmd[cmd.index("--tools") + 1] == "Read,Glob,Grep"
    assert "--json-schema" in cmd and "--no-session-persistence" in cmd
    assert "claude-test" in cmd and "dynamically replan" in cmd[-1]


def test_validate_plan_rejects_malformed_steps():
    from llmjury.planning import validate_plan

    valid = {
        "status": "planned", "summary": "ok",
        "steps": [{"id": "1", "objective": "do", "acceptance": "pass", "files": []}],
        "risks": [], "questions": [],
    }
    assert validate_plan(valid)
    assert not validate_plan({**valid, "status": "done"})
    assert not validate_plan({**valid, "steps": [{"id": "1"}]})
    assert not validate_plan({**valid, "risks": [1]})


def test_install_codex_skill_is_idempotent_and_refuses_overwrite():
    from llmjury.codex_integration import SKILL, MANAGED_MARKER, install_codex_skill

    old_home = os.environ.get("CODEX_HOME")
    with tempfile.TemporaryDirectory() as codex_home:
        os.environ["CODEX_HOME"] = codex_home
        try:
            path, changed = install_codex_skill()
            assert changed and path.read_text(encoding="utf-8") == SKILL
            same_path, changed = install_codex_skill()
            assert same_path == path and not changed
            path.write_text(SKILL.replace(MANAGED_MARKER, "<!-- managed by llmjury install-codex; version: 1 -->"), encoding="utf-8")
            _, changed = install_codex_skill()
            assert changed and path.read_text(encoding="utf-8") == SKILL
            path.write_text("custom skill", encoding="utf-8")
            try:
                install_codex_skill()
                assert False, "a custom skill must not be overwritten without --force"
            except FileExistsError:
                pass
            _, changed = install_codex_skill(force=True)
            assert changed and path.read_text(encoding="utf-8") == SKILL
        finally:
            if old_home is None:
                os.environ.pop("CODEX_HOME", None)
            else:
                os.environ["CODEX_HOME"] = old_home


def test_codex_skill_drives_verified_native_app_workflow():
    from llmjury.codex_integration import SKILL

    assert "Codex app" in SKILL
    assert "llmjury solve --task" in SKILL
    assert "--backend ollama" in SKILL
    assert '--frontier "${LLMJURY_CODEX_MODEL:-gpt-5.6-sol}" --frontier-backend codex' in SKILL
    assert "--frontier auto" not in SKILL
    assert '"verified": true' in SKILL
    assert "Do not integrate" in SKILL
    assert "llmjury plan" in SKILL


def test_agent_frontmatter_description_is_quoted_for_strict_yaml():
    """Claude Code parses agent frontmatter leniently. Other hosts do not.

    Under a strict YAML parser an unquoted `description:` containing a
    colon-space is not a string — it reads as a mapping and the agent is
    silently dropped, with no error anywhere. A retired host burned a day on
    exactly that. Quoting costs nothing and keeps the shipped agent loadable
    wherever it lands.
    """
    from llmjury.claude_integration import AGENT

    line = [l for l in AGENT.split("\n") if l.startswith("description:")][0]
    value = line[len("description:"):].strip()
    if ": " in value:
        assert value.startswith('"') and value.endswith('"'), (
            "a description containing ': ' must be a quoted YAML scalar or a "
            "strict-YAML host will silently drop the agent")


# --- memory preflight -------------------------------------------------------------
#
# Resident size measured with `ollama ps` on a 36 GB M-series Mac at num_ctx 8192 x
# OLLAMA_NUM_PARALLEL 4 (32768 KV cells). (tag, disk GB, resident GB).
MEASURED = [
    ("granite4.1:3b", 2.1, 4.6),
    ("phi4-mini:3.8b", 2.5, 5.7),
    ("qwen3.5:4b", 3.4, 5.9),
    ("llama3.1:8b", 4.9, 9.0),
    ("qwen3:8b", 5.2, 7.9),
    ("gemma3:12b", 8.1, 11.0),
    ("phi4", 9.1, 14.0),
]
HOST_36GB = 38654705664          # hw.memsize on the machine that panicked


def _fake_ollama(monkeypatched, sizes_gb, loaded=None, simulator=(False, 0)):
    """Point memguard at a synthetic host. Returns a restore callable.

    Also stubs the simulator probe so tests never inherit the real machine state.
    """
    from llmjury import memguard
    saved = (memguard.disk_sizes, memguard.loaded_bytes, memguard.total_ram_bytes,
             memguard.simulator_stack, memguard.host_memory,
             memguard.prompt_cache_bytes, memguard.exclusive_compute, memguard.mem_fraction)
    loaded = loaded or {}
    memguard.disk_sizes = lambda host: {t: int(g * 1e9) for t, g in sizes_gb.items()}
    memguard.loaded_bytes = lambda host: (sum(loaded.values()), dict(loaded))
    memguard.total_ram_bytes = lambda: monkeypatched
    memguard.simulator_stack = lambda: simulator
    memguard.host_memory = lambda: (monkeypatched, 1)
    memguard.prompt_cache_bytes = lambda: 0
    memguard.exclusive_compute = lambda host=None: (False, "")
    memguard.mem_fraction = lambda: memguard.DEFAULT_MEM_FRACTION

    def restore():
        (memguard.disk_sizes, memguard.loaded_bytes, memguard.total_ram_bytes,
         memguard.simulator_stack, memguard.host_memory,
         memguard.prompt_cache_bytes, memguard.exclusive_compute, memguard.mem_fraction) = saved
    return restore


def test_memguard_never_underestimates_measured_resident():
    """Over-estimating wastes a run; under-estimating panics the host."""
    from llmjury import memguard
    cells = 8192 * 4
    for tag, disk_gb, resident_gb in MEASURED:
        estimate = memguard.estimate_resident(int(disk_gb * 1e9), cells)
        assert estimate >= resident_gb * 1e9, (
            f"{tag}: estimated {estimate / 1e9:.1f} GB < measured {resident_gb} GB")


def test_memguard_refuses_the_panel_that_panicked_the_host():
    """Regression for 2026-07-31: phi4 + gemma3:12b + llama3.1:8b on a 36 GB Mac."""
    from llmjury import memguard
    restore = _fake_ollama(HOST_36GB, {t: g for t, g, _ in MEASURED})
    try:
        report = memguard.check(["phi4", "gemma3:12b", "llama3.1:8b"],
                                num_ctx=8192, parallel=4)
        assert not report.ok, "the panel that took the machine down must be refused"
        assert report.projected > report.budget
        assert "smaller panel" in report.hint()
    finally:
        restore()


def test_memguard_allows_the_shipped_panel_at_its_documented_parallelism():
    """The default panel is specified at OLLAMA_NUM_PARALLEL=2, not Ollama's stock 4.

    KV is charged num_ctx x slots, so parallelism is part of a panel's spec. Pinning
    the supported configuration here keeps the default honest about what it needs.
    """
    from llmjury import memguard, panels
    restore = _fake_ollama(HOST_36GB, {t: g for t, g, _ in MEASURED})
    try:
        memguard.prompt_cache_bytes = lambda: memguard.GB
        report = memguard.check(panels.LOCAL_PANEL, num_ctx=8192, parallel=2)
        assert report.ok, f"default panel must fit a 36 GB host at 2 slots: {report.message()}"
        former = memguard.check(panels.LOCAL_PANEL + ["phi4-mini:3.8b"],
                                num_ctx=8192, parallel=2)
        assert not former.ok, "the former three-model default must account for prompt caches"
    finally:
        restore()


def test_reproduce_pins_num_ctx_on_the_ollama_backend():
    """Leaving num_ctx unset means the SERVER's default, not a small one.

    Ollama sizes KV as num_ctx x OLLAMA_NUM_PARALLEL at load. This path once passed
    nothing, so a host tuned to 32k for coding-agent use loaded llama3.1:8b at 13.0 GB
    and phi4-mini:3.8b at 8.9 GB against memguard estimates of 8.0 and 4.8 — 1.6-1.9x —
    and the third panelist would have taken it past physical RAM. Benchmark prompts are
    tiny, so the large context bought nothing.
    """
    from llmjury.benchmarks import reproduce
    be = reproduce._backend("ollama")
    assert be.num_ctx == reproduce.DEFAULT_NUM_CTX, (
        "reproduce must pin num_ctx explicitly; None inherits the server default")
    assert reproduce._backend("ollama", num_ctx=2048).num_ctx == 2048


def test_local_panel_retains_two_benchmark_lineages():
    """The safe local pair keeps two labs; the third needs more host memory."""
    from llmjury import panels
    lineage = {
        "microsoft/phi-4": "microsoft", "phi4-mini:3.8b": "microsoft",
        "google/gemma-3-12b-it": "google", "gemma3:12b": "google",
        "meta-llama/llama-3.1-8b-instruct": "meta", "llama3.1:8b": "meta",
    }
    assert all(model in lineage for model in panels.CLOUD_PANEL + panels.LOCAL_PANEL)
    assert len({lineage[model] for model in panels.LOCAL_PANEL}) == 2
    assert {lineage[model] for model in panels.LOCAL_PANEL} <= {
        lineage[model] for model in panels.CLOUD_PANEL
    }


def test_memguard_refuses_the_shipped_panel_at_stock_parallelism():
    """The other half of the contract: an untuned host is REFUSED, never panicked.

    Requiring OLLAMA_NUM_PARALLEL=2 is only safe because the preflight runs before any
    model loads, so a stock 4-slot host gets an actionable error naming a smaller
    panel. If this ever starts passing, the default silently became a crash risk for
    anyone who never tuned Ollama.
    """
    from llmjury import memguard, panels
    restore = _fake_ollama(HOST_36GB, {t: g for t, g, _ in MEASURED})
    try:
        memguard.prompt_cache_bytes = lambda: memguard.GB
        report = memguard.check(panels.LOCAL_PANEL, num_ctx=8192, parallel=4)
        assert not report.ok, "default panel at 4 slots must refuse, not silently fit"
        assert "smaller panel" in report.hint()
    finally:
        restore()


def test_memguard_counts_kv_per_parallel_slot():
    """KV is charged num_ctx x slots, which is what made a '3 GB' model cost 7.5 GB."""
    from llmjury import memguard
    restore = _fake_ollama(HOST_36GB, {t: g for t, g, _ in MEASURED})
    try:
        one = memguard.check(["llama3.1:8b"], num_ctx=8192, parallel=1)
        four = memguard.check(["llama3.1:8b"], num_ctx=8192, parallel=4)
        assert four.projected > one.projected
    finally:
        restore()


def test_memguard_charges_models_already_resident():
    """A model another session is holding is still occupying the same RAM."""
    from llmjury import memguard
    sizes = {t: g for t, g, _ in MEASURED}
    restore = _fake_ollama(HOST_36GB, sizes, loaded={"qwen3.5:4b-64k": int(7.5e9)})
    try:
        report = memguard.check(["llama3.1:8b"], num_ctx=8192, parallel=4)
        assert report.resident == int(7.5e9)
        assert report.projected > memguard.estimate_resident(int(4.9e9), 8192 * 4)
        assert "unload" in report.hint()
    finally:
        restore()


def test_memguard_counts_a_repeated_tag_once():
    """cli builds the probe as [best] + panel, and best is usually in the panel."""
    from llmjury import memguard
    restore = _fake_ollama(HOST_36GB, {t: g for t, g, _ in MEASURED})
    try:
        once = memguard.check(["phi4", "gemma3:12b"], num_ctx=8192, parallel=4)
        twice = memguard.check(["phi4", "phi4", "gemma3:12b"], num_ctx=8192, parallel=4)
        assert once.projected == twice.projected, "Ollama loads a repeated tag once"
        assert len(twice.per_model) == 2
    finally:
        restore()


def test_cli_selects_a_safe_local_subset_after_panel_overcommit():
    from types import SimpleNamespace
    from llmjury.cli import _safe_local_panel

    reports = {
        ("best", "other"): SimpleNamespace(ok=False, terminal=False,
                                             simulator=False, pressure_reason=""),
        ("best",): SimpleNamespace(ok=True, terminal=False,
                                    simulator=False, pressure_reason=""),
    }

    def memory_check(models, **kwargs):
        return reports[tuple(models)]

    selected, report = _safe_local_panel(
        ["best", "other"], "best", memory_check, "http://localhost:11434", 8192)
    assert selected == ["best"]
    assert report.ok


def test_cli_selects_a_smaller_panel_member_when_preferred_model_does_not_fit():
    from types import SimpleNamespace
    from llmjury.cli import _safe_local_panel

    reports = {
        ("best", "other"): SimpleNamespace(ok=False, terminal=False,
                                             simulator=False, pressure_reason=""),
        ("best",): SimpleNamespace(ok=False, terminal=False,
                                    simulator=False, pressure_reason=""),
        ("other",): SimpleNamespace(ok=True, terminal=False,
                                     simulator=False, pressure_reason=""),
    }

    def memory_check(models, **kwargs):
        return reports[tuple(models)]

    selected, report = _safe_local_panel(
        ["best", "other"], "best", memory_check, "http://localhost:11434", 8192)
    assert selected == ["other"]
    assert report.ok


def test_cli_keeps_ram_pressure_refusal_fail_closed():
    from types import SimpleNamespace
    from llmjury.cli import _safe_local_panel

    refusal = SimpleNamespace(ok=False, terminal=False, simulator=False,
                              pressure_reason="host memory pressure is elevated")

    selected, report = _safe_local_panel(
        ["best", "other"], "best", lambda *args, **kwargs: refusal,
        "http://localhost:11434", 8192)
    assert selected is None
    assert report is refusal


def test_memguard_refuses_when_it_cannot_determine_memory_cost():
    """Unknown host/model costs must not admit new local allocations."""
    from llmjury import memguard
    restore = _fake_ollama(HOST_36GB, {"phi4": 9.1})
    try:
        memguard.total_ram_bytes = lambda: 0
        assert not memguard.check(["phi4"]).ok
        memguard.total_ram_bytes = lambda: HOST_36GB
        memguard.disk_sizes = lambda host: None          # ollama unreachable
        report = memguard.check(["phi4"])
        assert not report.ok
    finally:
        restore()


def test_memguard_refuses_a_local_panel_while_a_simulator_is_booted():
    """Regression for 2026-08-01: council + CoreSimulator stack is the co-residency
    that takes a 36 GB host down. The stack measured 17.6 GB across 282 processes,
    none of which appear in Ollama's numbers, so the refusal must come before any
    RAM arithmetic -- even a panel that would otherwise fit is refused."""
    from llmjury import memguard
    restore = _fake_ollama(HOST_36GB, {"phi4-mini:3.8b": 2.5},
                           simulator=(True, int(17.6 * memguard.GB)))
    try:
        report = memguard.check(["phi4-mini:3.8b"], num_ctx=8192, parallel=2)
        assert not report.ok
        assert report.simulator
        assert "Simulator" in report.message()
        assert "17.6 GB" in report.message()
        assert "simctl shutdown" in report.hint()
        assert memguard.SIMULATOR_OVERRIDE_ENV in report.hint()
    finally:
        restore()


def test_memguard_simulator_override_env_allows_coresidency():
    """The escape hatch is explicit: with the env var set, the check falls through
    to the normal RAM arithmetic instead of the simulator refusal. (Plain
    os.environ handling, not pytest's monkeypatch -- CI runs these functions
    through the zero-dependency runner, where fixtures do not exist.)"""
    from llmjury import memguard
    restore = _fake_ollama(HOST_36GB, {"phi4-mini:3.8b": 2.5},
                           simulator=(True, int(17.6 * 1e9)))
    env = memguard.SIMULATOR_OVERRIDE_ENV
    saved = os.environ.get(env)
    try:
        os.environ[env] = "1"
        report = memguard.check(["phi4-mini:3.8b"], num_ctx=8192, parallel=2)
        assert report.ok and not report.simulator
        os.environ[env] = "0"
        assert not memguard.check(["phi4-mini:3.8b"], num_ctx=8192, parallel=2).ok
    finally:
        if saved is None:
            os.environ.pop(env, None)
        else:
            os.environ[env] = saved
        restore()


def test_memguard_simulator_probe_fails_open():
    """A host where pgrep is missing or errors must not start refusing panels."""
    import subprocess as sp
    from llmjury import memguard
    saved = sp.run
    try:
        def boom(*a, **k):
            raise OSError("no pgrep on this host")
        sp.run = boom
        assert memguard.simulator_stack() == (False, 0)
    finally:
        sp.run = saved


def test_ram_and_simulator_refusals_are_not_terminal():
    """Only exclusive router ownership blocks every frontier."""
    from llmjury import memguard
    restore = _fake_ollama(HOST_36GB, {t: g for t, g, _ in MEASURED},
                           simulator=(True, int(17.6 * 1e9)))
    try:
        assert memguard.check(["phi4-mini:3.8b"], num_ctx=8192, parallel=2).terminal is False
    finally:
        restore()
    restore = _fake_ollama(HOST_36GB, {t: g for t, g, _ in MEASURED})
    try:
        over = memguard.check(["phi4", "gemma3:12b", "llama3.1:8b"],
                              num_ctx=8192, parallel=4)
        assert not over.ok and over.terminal is False
    finally:
        restore()


def test_exclusive_compute_detects_live_27b_lease_and_residency():
    from llmjury import memguard

    saved = (
        memguard.COMPUTE_LEASE_DIR, memguard.loaded_bytes,
        memguard.time.time,
    )
    try:
        with tempfile.TemporaryDirectory() as td:
            memguard.COMPUTE_LEASE_DIR = td
            memguard.time.time = lambda: 1_000.0
            Path(td, "lease.json").write_text(json.dumps({
                "active": True,
                "model": "qwen3.8:27b-obliterated",
                "source": "claude-explicit",
                "expires_at": 1_600.0,
                "pid": os.getpid(),
            }), encoding="utf-8")
            memguard.loaded_bytes = lambda host: (0, {})
            assert memguard.exclusive_compute() == (
                True, "claude-explicit owns qwen3.8:27b-obliterated"
            )

            Path(td, "lease.json").unlink()
            memguard.loaded_bytes = lambda host: (
                17_000_000_000,
                {"qwen3.8:27b-obliterated": 17_000_000_000},
            )
            assert memguard.exclusive_compute() == (
                True, "qwen3.8:27b-obliterated is resident in Ollama"
            )
    finally:
        (
            memguard.COMPUTE_LEASE_DIR, memguard.loaded_bytes,
            memguard.time.time,
        ) = saved


def test_exclusive_compute_ignores_expired_or_dead_leases():
    from llmjury import memguard

    saved = (
        memguard.COMPUTE_LEASE_DIR, memguard.loaded_bytes,
        memguard.time.time,
    )
    try:
        with tempfile.TemporaryDirectory() as td:
            memguard.COMPUTE_LEASE_DIR = td
            memguard.time.time = lambda: 2_000.0
            memguard.loaded_bytes = lambda host: (0, {})
            for name, payload in {
                "expired.json": {
                    "active": True, "model": "qwen3.8:27b-obliterated",
                    "source": "claude-explicit", "expires_at": 1_999.0,
                    "pid": os.getpid(),
                },
                "dead.json": {
                    "active": True, "model": "qwen3.8:27b-obliterated",
                    "source": "codex-failover", "expires_at": 2_600.0,
                    "pid": 4_194_304,
                },
            }.items():
                Path(td, name).write_text(json.dumps(payload), encoding="utf-8")
            assert memguard.exclusive_compute() == (False, "")
    finally:
        (
            memguard.COMPUTE_LEASE_DIR, memguard.loaded_bytes,
            memguard.time.time,
        ) = saved


def test_cli_blocks_openrouter_before_backend_creation_during_exclusive_compute():
    from types import SimpleNamespace
    from unittest.mock import patch
    from llmjury.cli import cmd_solve

    args = SimpleNamespace(task="unused")
    with patch("llmjury.cli._refuse_root"), patch(
        "llmjury.memguard.exclusive_compute",
        return_value=(True, "codex-failover owns qwen3.8:27b-obliterated"),
    ), patch(
        "llmjury.cli._backend",
        side_effect=AssertionError("OpenRouter backend must not be constructed"),
    ) as backend:
        try:
            cmd_solve(args)
            assert False, "exclusive 27B ownership must stop the entire run"
        except SystemExit as error:
            assert "standing down" in str(error)
            assert "codex-failover" in str(error)
        backend.assert_not_called()


def test_cli_blocks_explicit_frontiers_when_qwen_owns_compute():
    from types import SimpleNamespace
    from unittest.mock import patch
    from llmjury.cli import cmd_solve

    for backend_name in ("ollama", "codex", "openrouter"):
        for frontier, provider in (("auto", "openrouter"), ("gpt-5.6-sol", "codex")):
            args = SimpleNamespace(backend=backend_name, frontier=frontier,
                                   frontier_backend=provider)
            with patch("llmjury.cli._refuse_root"), patch(
                "llmjury.memguard.exclusive_compute",
                return_value=(True, "qwen owns qwen3.8:27b-obliterated"),
            ), patch("llmjury.cli._backend") as backend, patch(
                "llmjury.memguard.local_compute_lock",
            ) as local_lock, patch("llmjury.cli._read") as read:
                try:
                    cmd_solve(args)
                    assert False, "an explicit frontier must not bypass 27B ownership"
                except SystemExit as error:
                    assert "standing down" in str(error)
                    assert "qwen owns" in str(error)
                backend.assert_not_called()
                local_lock.assert_not_called()
                read.assert_not_called()


def test_cli_rechecks_ownership_after_acquiring_the_local_lock():
    from types import SimpleNamespace
    from unittest.mock import patch
    from llmjury.cli import cmd_solve

    args = SimpleNamespace(backend="ollama", frontier="gpt-5.6-sol",
                           frontier_backend="codex")
    with patch("llmjury.cli._refuse_root"), patch(
        "llmjury.memguard.exclusive_compute",
        side_effect=[(False, ""), (True, "new Qwen lease")],
    ), patch("llmjury.memguard.local_compute_lock") as lock, patch(
        "llmjury.cli._backend",
    ) as backend:
        try:
            cmd_solve(args)
            assert False, "ownership acquired between probes must stop generation"
        except SystemExit as error:
            assert "new Qwen lease" in str(error)
        lock.assert_called_once()
        backend.assert_not_called()


# ── Frontier fallback when the panel cannot load ─────────────────────────────


def test_engine_skips_the_panel_but_still_runs_the_frontier():
    """use_panel=False must reach the ladder without touching a local model."""
    from llmjury.engine import Engine

    calls = []

    class Backend:
        name = "ollama"

        def complete(self, model, prompt, n, temperature, max_tokens):
            calls.append(model)
            return ["def solve():\n    return 1"] * n

    class Verifier:
        def verify(self, text):
            return "return 1" in text

    r = Engine(Backend(), panel=["gemma3:12b"], best="gemma3:12b", k=1,
               frontier=["deepseek/deepseek-v4-flash"], frontier_backend=Backend(),
               use_panel=False).solve("t", Verifier())
    assert r.verified and r.stage == "frontier"
    assert calls == ["deepseek/deepseek-v4-flash"], (
        f"no local panelist may be called when use_panel=False, got {calls}")


def test_engine_runs_the_panel_by_default():
    """The fallback must not change the normal path: panel first, frontier last."""
    from llmjury.engine import Engine

    calls = []

    class Backend:
        name = "ollama"

        def complete(self, model, prompt, n, temperature, max_tokens):
            calls.append(model)
            return ["def solve():\n    return 1"] * n

    class Verifier:
        def verify(self, text):
            return "return 1" in text

    r = Engine(Backend(), panel=["gemma3:12b"], best="gemma3:12b", k=1,
               frontier=["deepseek/deepseek-v4-flash"], frontier_backend=Backend()
               ).solve("t", Verifier())
    assert r.verified and r.stage == "single"
    assert calls == ["gemma3:12b"]


if __name__ == "__main__":
    # Pytest's conftest isolates the ledger. The standalone runner must do the
    # same or fake Codex/Claude calls appear as real usage in cost reports.
    ledger_directory = tempfile.TemporaryDirectory(prefix="llmjury-test-ledger-")
    os.environ["LLMJURY_SPEND_LEDGER"] = str(Path(ledger_directory.name) / "spend.jsonl")
    tests = sorted((k, v) for k, v in globals().items()
                   if k.startswith("test_") and callable(v))
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except AssertionError as e:
            failed += 1
            print("FAIL", name, e)
        except Exception as e:
            failed += 1
            print("ERROR", name, repr(e))
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


class _Reviewer:
    name = "Codex"

    def __init__(self, verdict="changes_requested", findings=("a.py: off by one",)):
        from llmjury.delegation import ReviewResult
        self.result = ReviewResult(verdict, "s", list(findings), "Codex")
        self.calls = []

    def review(self, task, diff, workspace, **kw):
        self.calls.append((task, diff))
        return self.result


def _hook_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "a.py").write_text("x = 1\n")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "init"], check=True)
    return repo


@pytest.fixture
def hook_env(tmp_path, monkeypatch):
    import llmjury.review_hook as rh
    monkeypatch.setattr(rh, "STATE_DIR", tmp_path / "state")
    monkeypatch.delenv(rh.NESTED_ENV, raising=False)
    monkeypatch.delenv(rh.OPT_OUT_ENV, raising=False)
    return rh


def test_review_hook_blocks_with_findings_then_skips_unchanged_tree(tmp_path, hook_env):
    repo = _hook_repo(tmp_path)
    (repo / "a.py").write_text("x = 2\n")
    reviewer = _Reviewer()
    event = {"session_id": "s1", "cwd": str(repo), "last_assistant_message": "bumped x"}
    payload = hook_env.decide(event, "Claude", reviewer)
    assert payload["decision"] == "block" and "a.py: off by one" in payload["reason"]
    assert "+x = 2" in reviewer.calls[0][1] and "bumped x" in reviewer.calls[0][0]
    hook_env.os.environ.pop(hook_env.NESTED_ENV, None)
    # Same tree on the next stop: nothing new to review.
    assert hook_env.decide(event, "Claude", reviewer) is None and len(reviewer.calls) == 1


def test_review_hook_stays_quiet_when_it_should(tmp_path, hook_env, monkeypatch):
    repo = _hook_repo(tmp_path)
    (repo / "a.py").write_text("x = 3\n")
    reviewer = _Reviewer()
    base = {"session_id": "s2", "cwd": str(repo)}
    assert hook_env.decide({**base, "stop_hook_active": True}, "Claude", reviewer) is None
    monkeypatch.setenv(hook_env.NESTED_ENV, "1")
    assert hook_env.decide(base, "Claude", reviewer) is None
    monkeypatch.delenv(hook_env.NESTED_ENV)
    monkeypatch.setenv(hook_env.OPT_OUT_ENV, "off")
    assert hook_env.decide(base, "Claude", reviewer) is None
    monkeypatch.delenv(hook_env.OPT_OUT_ENV)
    assert hook_env.decide({"session_id": "s3", "cwd": str(tmp_path)}, "Claude", reviewer) is None
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin",
                    "git@github.com:example-org/rs21-app.git"], check=True)
    assert hook_env.decide(base, "Claude", reviewer) is None
    assert reviewer.calls == []


def test_review_hook_approval_lets_agent_stop(tmp_path, hook_env):
    repo = _hook_repo(tmp_path)
    (repo / "b.py").write_text("y = 1\n")
    reviewer = _Reviewer(verdict="approve", findings=())
    assert hook_env.decide({"session_id": "s4", "cwd": str(repo)}, "Codex", reviewer) is None
    assert len(reviewer.calls) == 1


def test_review_hook_scopes_nested_workspace_and_preserves_the_real_index(tmp_path, hook_env):
    repo = _hook_repo(tmp_path)
    workspace = repo / "active-chat"
    workspace.mkdir()
    (workspace / "change.py").write_text("value = 1\n")
    subprocess.run(["git", "-C", str(repo), "add", "active-chat"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t",
                    "-c", "commit.gpgsign=false", "commit", "-qm", "add workspace"], check=True)
    # This sibling is the real desktop failure: it has no commit to index.
    neighbor = repo / "another-chat"
    subprocess.run(["git", "init", "-q", str(neighbor)], check=True)
    (repo / "a.py").write_text("outside = 'staged user work'\n")
    subprocess.run(["git", "-C", str(repo), "add", "a.py"], check=True)
    index_before = (repo / ".git" / "index").read_bytes()
    (workspace / "change.py").write_text("value = 2\n")
    (workspace / "new.py").write_text("new_value = 3\n")
    reviewer = _Reviewer()

    payload = hook_env.decide({"session_id": "nested", "cwd": str(workspace)},
                              "Claude", reviewer)

    assert payload["decision"] == "block"
    change = reviewer.calls[0][1]
    assert "diff --git a/change.py b/change.py" in change
    assert "+value = 2" in change and "+new_value = 3" in change
    assert "outside" not in change and "another-chat" not in change
    assert "active-chat/" not in change  # paths are relative to the reviewer's cwd
    assert (repo / ".git" / "index").read_bytes() == index_before
    hook_env.os.environ.pop(hook_env.NESTED_ENV, None)
    (repo / "a.py").write_text("outside = 'changed after the review'\n")
    assert hook_env.decide({"session_id": "nested", "cwd": str(workspace)},
                           "Claude", reviewer) is None
    assert len(reviewer.calls) == 1


def test_snapshot_failure_reports_error_without_launching_reviewer(tmp_path, hook_env, capsys):
    repo = _hook_repo(tmp_path)
    subprocess.run(["git", "init", "-q", str(repo / "unfinished")], check=True)
    reviewer = _Reviewer()

    assert hook_env.decide({"session_id": "failed", "cwd": str(repo)},
                           "Claude", reviewer) is None

    assert reviewer.calls == []
    assert "git add" in capsys.readouterr().err


def test_run_cli_children_never_wait_on_the_parents_stdin():
    """An agent CLI that reads stdin (codex exec does) must not hang when llmjury's
    own stdin is an open pipe, as it is under an agent, a hook, or cron."""
    from llmjury.cliproc import run_cli

    seen = {}

    def runner(cmd, **kw):
        seen.update(kw)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    run_cli(runner, ["x"], 5)
    assert seen["stdin"] is subprocess.DEVNULL

    read_end, write_end = os.pipe()  # write_end stays open: stdin never reaches EOF
    saved = os.dup(0)
    os.dup2(read_end, 0)
    try:
        outcome = run_cli(subprocess.run,
                          [sys.executable, "-c", "import sys; print(len(sys.stdin.read()))"], 5)
    finally:
        os.dup2(saved, 0)
        for fd in (saved, read_end, write_end):
            os.close(fd)
    assert not outcome.timed_out
    assert outcome.completed.stdout.strip() == "0"
