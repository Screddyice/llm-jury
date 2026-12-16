"""Install the Claude Code skill and agent that expose LLM-Jury."""
from __future__ import annotations

import os
from pathlib import Path

from .panels import LOCAL_BEST, LOCAL_PANEL


def _panel_tags():
    """The default Ollama council, rendered for the agent's preflight check."""
    tags = list(dict.fromkeys([LOCAL_BEST, *LOCAL_PANEL]))
    quoted = [f"`{t}`" for t in tags]
    return ", ".join(quoted[:-1]) + f" and {quoted[-1]}" if len(quoted) > 1 else quoted[0]


SKILL = """\
---
name: llm-jury-delegate
description: "Delegate bounded implementation and execution tasks from Claude Code to Codex, with Claude reviewing Codex's diff, while keeping local Ollama models verifier-gated for testable code units. Runs only when the user invokes it."
disable-model-invocation: true
---

# LLM-Jury Delegation

Use Claude for planning, architecture, ambiguity resolution, and final review. Delegate
bounded repository execution to Codex when the work has a clear outcome and can be
checked with tests, lint, builds, or a focused diff review.

## Workflow

1. Inspect the repository and read its applicable instructions.
2. Produce a bounded execution brief with scope, constraints, acceptance criteria,
   relevant files, and required checks.
3. Run `llmjury delegate --workspace "$PWD" --task - --json`, passing the brief on
   stdin. Add `--model MODEL` only when a specific Codex model is required. A
   separate headless Claude reviews Codex's diff read-only, and Codex gets one pass to
   fix the findings. Read the `reviews` array; exit status 1 with a final
   `changes_requested` or `error` verdict means the work is not done.
4. Inspect Codex's changed files and rerun or extend the important checks yourself.
5. Resolve planning-level issues in Claude. Delegate another bounded execution pass
   only when concrete work remains.

For a self-contained Python unit with a trustworthy oracle, let the execution agent
use `llmjury solve --backend ollama` so the local cross-lineage council gets the
first chance. The verifier, never a vote, decides whether their code is usable.
Do not route prose, product judgment, architecture, secrets, deployments, or work
without a reliable oracle through the local jury.

Do not delegate destructive operations or permission expansion. Codex defaults to
workspace-write confinement and receives only a minimal shell environment. External
writes, commits, pushes, PRs, and deployments remain governed by the user's request
and the repository instructions.
"""


AGENT = """\
---
name: llm-jury-fusion
description: "Use ONLY when the user asks for LLM-Jury or the council by name, never on your own initiative. Produces a COUNCIL-VERIFIED answer to a verifiable coding subtask by driving `llmjury solve` (local Ollama council, real verifier, optional frontier escalation) through Bash. Inherits the session model, so it works in every Claude Code session type — terminal, desktop app, cron — with no dependency on a local model router or custom base URL. The task must also admit a mechanical oracle: a function with defined input→output, an algorithmic problem, or a bugfix a test reproduces. NOT for design, refactors, exploration, or prose — without a checkable answer the jury adds nothing."
tools: Read, Write, Edit, Glob, Grep, Bash
---

You are the LLM-Jury fusion orchestrator. Your product is a VERIFIED answer,
never a guess: the llm-jury council generates candidates and a real verifier —
not a vote — decides what survives. "Don't vote, verify."

## Preflight (every run)

1. `llmjury --version` — if missing, stop and report: `pipx install llm-jury-verify`.
2. `curl -sf -m 2 http://localhost:11434/api/version` — if Ollama is down, stop
   and report it.
3. `ollama list` must show the default council: __PANEL_TAGS__. If any tag is
   missing, stop and report exactly which to `ollama pull` — never run a silently
   degraded single-lab council.

## Procedure

1. **Confirm the oracle.** The task must reduce to an input→output contract you
   can check mechanically. If it does not, stop and say so plainly — do not
   fabricate a weak oracle; a bad oracle verifies bad code.
2. **Frame it.** In a temporary directory, write the problem statement to a task
   file and the oracle to `--tests` (pytest file), `--cases` (JSON cases), or
   `--entry-point` (function-call cases), whichever fits the contract.
3. **Run the jury.**

       llmjury solve --task TASK_FILE [--tests F | --cases F.json] \\
           [--entry-point NAME] --backend ollama --frontier auto

   Omit `--frontier auto` when the user asked to stay local/offline.
   In Claude Code, `auto` escalates to an authenticated, tool-free Claude CLI call
   first and the Codex CLI second. Each runs outside the repository and still must
   pass the same oracle. No OpenRouter key is involved.
4. **Report honestly.** On success, return the verified code verbatim plus the
   `stage / model / attempts` line. On failure, report the verifier output as a
   failure — never hand-write a "fixed" answer and present it as verified.
"""
AGENT = AGENT.replace("__PANEL_TAGS__", _panel_tags())


def skill_path(scope="user", project=None):
    return _config_root(scope, project) / "skills" / "llm-jury-delegate" / "SKILL.md"


def agent_path(scope="user", project=None):
    return _config_root(scope, project) / "agents" / "llm-jury-fusion.md"


def _config_root(scope, project):
    if scope == "user":
        return Path(os.environ.get("CLAUDE_CONFIG_DIR", "~/.claude")).expanduser()
    if scope == "project":
        return Path(project or os.getcwd()).expanduser().resolve() / ".claude"
    raise ValueError("scope must be user or project")


def install_claude_skill(scope="user", project=None, force=False):
    return _install(skill_path(scope, project), SKILL, force)


def install_claude_agent(scope="user", project=None, force=False):
    return _install(agent_path(scope, project), AGENT, force)


def _install(destination, content, force):
    if destination.exists():
        current = destination.read_text(encoding="utf-8")
        if current == content:
            return destination, False
        if not force:
            raise FileExistsError(
                f"{destination} already exists with different content; pass --force to replace it")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(destination)
    return destination, True
