"""Model backends: Codex, local Ollama, and cloud OpenRouter, one interface.

A backend turns (model, prompt) into text samples. Diversity across samples comes
from temperature > 0; we make one request per sample and run them concurrently.
Stdlib only — no `requests`, no SDKs.
"""
import os
import sys
import json
import socket
import time
import urllib.request
import urllib.error
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from . import spend

from .cache import Cache
from .cliproc import run_cli
from .subscription_auth import claude_blocked, claude_child_env, invoke_codex

_RETRYABLE = (408, 429, 500, 502, 503, 520, 524)
_HTTP_MSG = {401: "invalid API key", 402: "insufficient credits", 403: "forbidden"}


def _answer_from_reasoning(reasoning):
    """Rescue an answer stranded in `reasoning`, but never pass off thinking as one.

    Some providers return content=null and put the whole answer in the reasoning
    field — worth recovering. But a reasoning model whose response was truncated
    (finish_reason=length) leaves content empty and reasoning full of private
    deliberation. Returning that as a candidate spends a verifier pass on prose
    that was never meant to be code, and reads like a model failure rather than a
    truncation. Only accept reasoning that actually carries code.
    """
    if not reasoning:
        return ""
    return reasoning if ("```" in reasoning or "def " in reasoning) else ""


class Backend:
    name = "backend"

    def __init__(self, cache_path=None, max_workers=8):
        self.cache = Cache(cache_path) if cache_path else None
        self.max_workers = max_workers

    def _one(self, model, prompt, temperature, max_tokens):
        raise NotImplementedError

    def _cache_model(self, model):
        return model

    def _sample(self, model, prompt, temperature, max_tokens, i):
        """One cached sample — the unit of work `complete` and `submit` share."""
        cache_model = self._cache_model(model)
        ck = self.cache.key(
            self.name, cache_model, temperature, max_tokens, i, prompt) if self.cache else None
        if ck is not None:
            hit = self.cache.get(ck)
            # Empty text means the provider failed before producing a candidate.
            # Older releases cached that outage forever, so ignore existing empty
            # entries as well as refusing to write new ones below.
            if hit:
                return hit
        txt = self._one(model, prompt, temperature, max_tokens)
        if ck is not None and txt:
            self.cache.put(ck, txt)
        return txt

    def complete(self, model, prompt, n=1, temperature=0.7, max_tokens=4000):
        """Return a list of n text samples for (model, prompt), generated concurrently."""
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            return list(ex.map(
                lambda i: self._sample(model, prompt, temperature, max_tokens, i), range(n)))

    def submit(self, ex, model, prompt, n=1, temperature=0.7, max_tokens=4000):
        """Queue n samples on a caller-owned executor; returns one Future per sample.

        This is what lets the engine interleave decoding across models and verify
        samples in completion order instead of blocking on a whole batch — the
        backend (e.g. Ollama with OLLAMA_NUM_PARALLEL > 1) sees every request at
        once and can batch them into a single decode pass.
        """
        return [self.submit_sample(ex, model, prompt, i, temperature, max_tokens)
                for i in range(n)]

    def submit_sample(self, ex, model, prompt, index, temperature=0.7, max_tokens=4000):
        """Queue one indexed sample so a council can interleave model requests."""
        return ex.submit(self._sample, model, prompt, temperature, max_tokens, index)


class OpenRouterBackend(Backend):
    name = "openrouter"
    API = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(self, api_key=None, request_timeout=None, **kw):
        super().__init__(**kw)
        configured_timeout = (
            request_timeout
            if request_timeout is not None
            else os.environ.get("LLMJURY_OPENROUTER_TIMEOUT", "180")
        )
        try:
            self.request_timeout = int(configured_timeout)
        except (TypeError, ValueError) as error:
            raise ValueError("OpenRouter timeout must be an integer number of seconds") from error
        if self.request_timeout <= 0:
            raise ValueError("OpenRouter timeout must be greater than zero")
        self.key = api_key or os.environ.get("OPENROUTER_API_KEY") or self._from_env_file()
        if not self.key:
            raise RuntimeError(
                "No OpenRouter API key. Set OPENROUTER_API_KEY, pass api_key=, "
                "or put it in ~/.llmjury/.env — or use the local Ollama backend.")

    @staticmethod
    def _from_env_file():
        p = os.path.expanduser("~/.llmjury/.env")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if s.startswith("export "):
                        s = s[7:]
                    if s.startswith("OPENROUTER_API_KEY="):
                        return s.split("=", 1)[1].strip().strip('"').strip("'")
        return None

    def _one(self, model, prompt, temperature, max_tokens):
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            # Ask OpenRouter to return the actual charge for this call, so the
            # spend ledger records money rather than a local price estimate
            # that drifts every time a model is repriced.
            "usage": {"include": True},
        }).encode()
        h = {
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/ajsai47/llm-jury",
            "X-Title": "llmjury",
        }
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.API, data=body, headers=h, method="POST")
                with urllib.request.urlopen(req, timeout=self.request_timeout) as r:
                    d = json.load(r)
                # OpenRouter can return HTTP 200 with an error body (rate-limit, moderation, ...).
                if isinstance(d, dict) and d.get("error"):
                    sys.stderr.write(f"[llmjury] openrouter {model}: {d['error']}\n")
                    return ""
                choices = d.get("choices") or []
                if not choices:
                    sys.stderr.write(f"[llmjury] openrouter {model}: empty response\n")
                    return ""
                m = choices[0].get("message", {}) or {}
                # Record before returning, and only for a call that produced a
                # response: a retried attempt that never answered was never
                # billed, and counting it would overstate spend.
                spend.record(self.name, model, d.get("usage"))
                return m.get("content") or _answer_from_reasoning(m.get("reasoning"))
            except urllib.error.HTTPError as e:
                if e.code in _RETRYABLE:
                    time.sleep(3 * (attempt + 1))
                    continue
                sys.stderr.write(f"[llmjury] openrouter {model}: {_HTTP_MSG.get(e.code, f'HTTP {e.code}')}\n")
                return ""
            except urllib.error.URLError as e:
                if isinstance(e.reason, (TimeoutError, socket.timeout)):
                    sys.stderr.write(
                        f"[llmjury] openrouter {model}: timed out after "
                        f"{self.request_timeout}s\n")
                    return ""
                sys.stderr.write(f"[llmjury] cannot reach OpenRouter ({e.reason}) — check your connection\n")
                return ""
            except (TimeoutError, socket.timeout):
                sys.stderr.write(
                    f"[llmjury] openrouter {model}: timed out after "
                    f"{self.request_timeout}s\n")
                return ""
            except Exception:
                time.sleep(3 * (attempt + 1))
        return ""


class CodexBackend(Backend):
    """Generate candidates through the authenticated Codex CLI.

    Codex is run as an ephemeral, read-only generator with shell tools disabled in an
    empty working directory. This deliberately avoids repo tools and repo instructions:
    LLM-Jury supplies the task and independently verifies the returned code itself.
    """
    name = "codex"

    def __init__(self, executable="codex", timeout=600, reasoning_effort="low",
                 runner=None, **kw):
        super().__init__(**kw)
        self.executable = executable
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.runner = runner or subprocess.run
        if runner is None and not shutil.which(executable):
            raise RuntimeError(
                "Codex CLI not found. Install and authenticate Codex, or use "
                "--backend ollama/openrouter.")

    def _one(self, model, prompt, temperature, max_tokens):
        # Codex owns its sampling and output budget. Keeping the Backend signature
        # lets it participate in the same verified escalation ladder.
        with tempfile.TemporaryDirectory(prefix="llmjury-codex-") as workdir:
            cmd = [
                self.executable, "exec", "--ephemeral", "--sandbox", "read-only",
                "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules",
                "--disable", "shell_tool", "--disable", "unified_exec",
                "--color", "never", "--cd", workdir,
            ]
            if model:
                cmd.extend(["--model", model])
            if self.reasoning_effort:
                cmd.extend(["-c", f'model_reasoning_effort="{self.reasoning_effort}"'])
            cmd.append(prompt)
            outcome = invoke_codex(self.runner, cmd, self.timeout)
            if outcome.timed_out:
                sys.stderr.write(
                    f"[llmjury] codex {model or '(configured default)'} timed out "
                    f"after {self.timeout}s\n")
                return ""
            if outcome.os_error is not None:
                sys.stderr.write(f"[llmjury] cannot run Codex CLI: {outcome.os_error}\n")
                return ""
            completed = outcome.completed
            if completed.returncode != 0:
                detail = (completed.stderr or "").strip().splitlines()
                suffix = f": {detail[-1]}" if detail else ""
                sys.stderr.write(
                    f"[llmjury] codex {model or '(configured default)'} exited "
                    f"{completed.returncode}{suffix}\n")
                return ""
            answer = (completed.stdout or "").strip()
            # A subscription served this, so nothing was metered -- which is
            # exactly why it was invisible. Record what it avoided paying.
            spend.record_subscription(self.name, model or "(configured default)",
                                      prompt=prompt, completion=answer)
            return answer


def _not_logged_in(completed):
    """True when a finished Claude Code run failed only because it has no login."""
    if completed is None or completed.returncode == 0:
        return False
    text = f"{completed.stdout or ''}\n{completed.stderr or ''}".lower()
    return "not logged in" in text


class ClaudeBackend(Backend):
    """Generate candidates through the authenticated Claude Code CLI.

    Claude Code forbids a nested invocation while ``CLAUDECODE`` is present. The
    child removes only that marker, keeps the caller's authentication, disables
    customizations and tools, and runs outside the repository in a temporary cwd.
    """
    name = "claude"

    def __init__(self, executable="claude", timeout=600, effort="low",
                 runner=None, **kw):
        super().__init__(**kw)
        self.executable = executable
        self.timeout = timeout
        self.effort = effort
        self.runner = runner or subprocess.run
        # Set once a configured CLAUDE_CONFIG_DIR proves to have no login.
        self._default_login = False
        if runner is None and not shutil.which(executable):
            raise RuntimeError(
                "Claude Code not found. Install and authenticate Claude Code, or use "
                "--backend ollama/openrouter.")

    def _one(self, model, prompt, temperature, max_tokens):
        # Claude Code owns sampling and output length. The verifier still owns
        # acceptance, matching the Codex CLI backend's contract.
        with tempfile.TemporaryDirectory(prefix="llmjury-claude-") as workdir:
            cmd = [
                self.executable, "--print", "--safe-mode",
                "--output-format", "text", "--no-session-persistence",
                "--permission-mode", "dontAsk",
                "--permission-prompts", "none",
                "--tools", "",
            ]
            if self.effort:
                cmd.extend(["--effort", self.effort])
            if model:
                cmd.extend(["--model", model])
            cmd.append(prompt)

            blocked = claude_blocked(cmd)
            if blocked is not None:
                sys.stderr.write(f"[llmjury] claude: {blocked.stderr}\n")
                return ""
            child_env = claude_child_env()
            if self._default_login:
                child_env.pop("CLAUDE_CONFIG_DIR", None)

            def invoke(command, **kwargs):
                return self.runner(command, env=child_env, **kwargs)

            outcome = run_cli(invoke, cmd, self.timeout, cwd=workdir)
            config_dir = child_env.get("CLAUDE_CONFIG_DIR")
            if config_dir and _not_logged_in(outcome.completed):
                # The Claude desktop app points CLAUDE_CONFIG_DIR at a directory
                # with no login of its own; the app authenticates only its own
                # process. The tool-free, safe-mode child needs nothing from that
                # directory except auth, so use the default login instead.
                sys.stderr.write(
                    f"[llmjury] claude: not logged in under CLAUDE_CONFIG_DIR="
                    f"{config_dir}; retrying with the default ~/.claude login\n")
                self._default_login = True
                child_env.pop("CLAUDE_CONFIG_DIR")
                outcome = run_cli(invoke, cmd, self.timeout, cwd=workdir)
            if outcome.timed_out:
                sys.stderr.write(
                    f"[llmjury] claude {model or '(configured default)'} timed out "
                    f"after {self.timeout}s\n")
                return ""
            if outcome.os_error is not None:
                sys.stderr.write(f"[llmjury] cannot run Claude Code: {outcome.os_error}\n")
                return ""
            completed = outcome.completed
            if completed.returncode != 0:
                # Claude Code prints some failures, such as a missing login, on
                # stdout, so fall back to it when stderr is empty.
                detail = ((completed.stderr or "").strip()
                          or (completed.stdout or "").strip()).splitlines()
                suffix = f": {detail[-1]}" if detail else ""
                sys.stderr.write(
                    f"[llmjury] claude {model or '(configured default)'} exited "
                    f"{completed.returncode}{suffix}\n")
                return ""
            answer = (completed.stdout or "").strip()
            # Same as the Codex path: the Claude Code subscription covers this,
            # so nothing is metered and nothing would otherwise be recorded.
            spend.record_subscription(self.name, model or "(configured default)",
                                      prompt=prompt, completion=answer)
            return answer


class DemoBackend(Backend):
    """Offline, canned backend so `llmjury demo` runs with no API key and no Ollama —
    while still exercising the REAL generate->verify->select->escalate pipeline and the
    REAL code-executing verifier. `demo-weak` returns a wrong answer and `demo-council` a
    right one, so the demo actually shows the council recovering what one model missed.
    """
    name = "demo"
    _RESP = {
        "demo-weak": "```python\ndef add(a, b):\n    return a - b  # subtly wrong\n```",
        "demo-council": "```python\ndef add(a, b):\n    return a + b\n```",
    }

    def _one(self, model, prompt, temperature, max_tokens):
        return self._RESP.get(model, "")


class OllamaBackend(Backend):
    name = "ollama"

    def __init__(self, host="http://localhost:11434", num_ctx=None, think=False,
                 keep_alive="30s", **kw):
        super().__init__(**kw)
        self.host = host.rstrip("/")
        self.think = think
        self.keep_alive = keep_alive
        # Per-request context cap. Ollama sizes a model's KV cache as
        # num_ctx x OLLAMA_NUM_PARALLEL at load, so a server tuned with a big
        # default context (e.g. 32k for coding-agent use) burns GPU memory on
        # jury runs whose prompts are tiny. A lean num_ctx keeps parallel
        # decode slots cheap enough that the whole council fits in memory.
        self.num_ctx = num_ctx

    def _cache_model(self, model):
        return f"{model}|host={self.host}|num_ctx={self.num_ctx}|think={self.think}"

    def _one(self, model, prompt, temperature, max_tokens):
        options = {"temperature": temperature, "num_predict": max_tokens}
        if self.num_ctx:
            options["num_ctx"] = self.num_ctx
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": options,
        }).encode()
        for attempt in range(3):
            try:
                req = urllib.request.Request(
                    self.host + "/api/chat", data=body,
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=600) as r:
                    d = json.load(r)
                if isinstance(d, dict) and d.get("error"):
                    sys.stderr.write(f"[llmjury] ollama {model}: {d['error']}\n")
                    return ""
                spend.record_local(model, d)
                return d.get("message", {}).get("content", "") or ""
            except urllib.error.HTTPError as e:
                sys.stderr.write(
                    f"[llmjury] ollama {model} HTTP {e.code} (pulled it? try: ollama pull {model})\n")
                return ""
            except urllib.error.URLError as e:
                # Connection refused = Ollama isn't running. Don't burn retries silently.
                sys.stderr.write(
                    f"[llmjury] cannot reach Ollama at {self.host} — is `ollama serve` running? ({e.reason})\n")
                return ""
            except Exception:
                time.sleep(2 * (attempt + 1))
        return ""


BAKED_SYSTEM_WARN_CHARS = 2000


def show_system_chars(host, model, timeout=5):
    """Length of the SYSTEM prompt baked into an Ollama tag's Modelfile.

    Returns None when the tag or the server can't be probed; callers treat
    that as unknown (no warning) — a real failure surfaces on the solve call.
    """
    body = json.dumps({"model": model}).encode()
    try:
        req = urllib.request.Request(
            host.rstrip("/") + "/api/show", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.load(r)
        return len(d.get("system") or "")
    except Exception:
        return None


def baked_system_warnings(models, chars_of):
    """One warning per distinct tag whose Modelfile bakes a big SYSTEM prompt.

    Jury prompts are bare user messages at a lean num_ctx. A large baked
    system prompt is prefilled on every call and then truncated away, which
    silently degrades answers or hangs the stage on prefill (measured live:
    186 KB harness prompts baked into local qwen3.5 tags — a "Reply OK" probe
    timed out at 120 s on one such 12B tag). The council must be pristine tags.
    """
    msgs = []
    for m in dict.fromkeys(models):
        n = chars_of(m)
        if n and n > BAKED_SYSTEM_WARN_CHARS:
            msgs.append(
                f"[llmjury] warning: {m} has a {round(n / 1024)} KB SYSTEM prompt baked "
                "into its Modelfile — jury prompts are bare user messages at a lean "
                "num_ctx, so the baked system slows every prefill and gets truncated "
                "(degrading or hanging the run); prefer a pristine tag with no baked "
                "SYSTEM.")
    return msgs


class OpenAICompatBackend(Backend):
    """A generic OpenAI-compatible /chat/completions endpoint.

    Covers any server that speaks the OpenAI chat shape: an `mlx_lm.server`, vLLM,
    LM Studio, llama.cpp's server, etc. The motivating case is bringing Shawn's
    fine-tuned MLX brain (Qwen3.5-4B + LoRA, served by mlx_lm.server on
    127.0.0.1:8801) into the council as an opt-in panelist — without a GGUF
    conversion (the qwen3.5 GGUF path is broken). Pair with the engine's per-model
    `route` so only this one panelist hits the custom endpoint.
    """
    name = "openai-compat"

    def __init__(self, base_url, api_key=None, **kw):
        super().__init__(**kw)
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key = api_key or os.environ.get("OPENAI_COMPAT_API_KEY")

    def _one(self, model, prompt, temperature, max_tokens):
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }).encode()
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = f"Bearer {self.key}"
        for attempt in range(3):
            try:
                req = urllib.request.Request(self.url, data=body, headers=h, method="POST")
                with urllib.request.urlopen(req, timeout=600) as r:
                    d = json.load(r)
                if isinstance(d, dict) and d.get("error"):
                    sys.stderr.write(f"[llmjury] openai-compat {model}: {d['error']}\n")
                    return ""
                choices = d.get("choices") or []
                if not choices:
                    sys.stderr.write(f"[llmjury] openai-compat {model}: empty response\n")
                    return ""
                m = choices[0].get("message", {}) or {}
                return m.get("content") or ""
            except urllib.error.HTTPError as e:
                sys.stderr.write(
                    f"[llmjury] openai-compat {model} HTTP {e.code} at {self.url} "
                    "(is the server up and the model loaded?)\n")
                return ""
            except urllib.error.URLError as e:
                sys.stderr.write(
                    f"[llmjury] cannot reach {self.url} ({e.reason}) — is the endpoint serving?\n")
                return ""
            except Exception:
                time.sleep(2 * (attempt + 1))
        return ""
