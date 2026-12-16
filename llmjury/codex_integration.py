"""Install the Codex skill for verified jury runs and optional Claude planning."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


MANAGED_MARKER = "<!-- managed by llmjury install-codex; version: 7 -->"
MANAGED_PREFIX = "<!-- managed by llmjury install-codex; version:"
LEGACY_MANAGED_DIGESTS = {
    "a2e067b1e03119e0ac9ea267b86db3f11e2a13c0a14a9cfc2f463011b3109a50",
}


SKILL = """\
---
name: llm-jury-orchestrate
description: Only when the user asks for LLM-Jury or fusion by name. Use LLM-Jury inside the Codex app for verifier-shaped code tasks, local-first fusion, and optional Claude planning.
---
<!-- managed by llmjury install-codex; version: 7 -->

# LLM-Jury in the Codex app

Use this skill only when the user asks for LLM-Jury or fusion by name, never on your own
initiative. The code unit also needs a trustworthy functional or stdin/stdout oracle. Codex remains the implementation agent.
LLM-Jury proposes code, and its verifier decides whether Codex may use that candidate.

## Choose a jury-shaped unit

Run the jury for a function, method, parser, algorithm, or bug reproduced by focused
tests. Extract the smallest unit that has deterministic inputs and outputs. Use an
existing test when it matches LLM-Jury's verifier format, or write a focused `check`
function or JSON cases file in a temporary directory.

Skip the jury for prose, architecture, UI judgment, configuration, or code without a
trustworthy oracle. Honor requests to skip fusion or write the change without it.

## Use JEV for bounded judgments

Use the registered JEV tool for semantic classification, evidence checks, relevance,
record matching, and choices from explicit permitted options. Supply the relevant
input and rubric; omit conversation history and unrelated files. Batch up to ten
independent questions about the same state. Start with a short evidence excerpt and
expand only when it cannot support the decision. Keep the provider's request limits.
Use lower_snake_case question keys and send state and questions as JSON objects,
with description strings under each choice criterion.

For advisory choices, confidence below 0.80 or a top-two probability gap below 0.20
requires review. JEV cannot approve access, sends, merges, deployments, or spending.
Use code for arithmetic, parsing, permissions, memory admission, and test verdicts.
Keep writing, code implementation, architecture, and final review with Codex. A clear
route does not need an extra JEV call. Preserve opt-outs and data restrictions.

If JEV is unavailable, disclose the fallback and use Codex for that judgment. Never
retry an uncertain billed request. Retain the compact result receipt when validating
the route; avoid copying full tool payloads into later generation prompts.

## Run from the Codex app

1. Read the repository instructions and inspect the target code and tests.
2. Tell the user which unit and oracle you will send to the jury.
3. Create a task file plus a verifier file or cases file outside tracked source.
4. Use the Codex app's terminal execution tool to run the local council first,
   then the authenticated Codex CLI only if the verifier rejects local candidates:

```bash
llmjury solve --task "$task_file" --tests "$tests_file" \\
  --entry-point function_name --backend ollama \\
  --frontier "${LLMJURY_CODEX_MODEL:-gpt-5.6-sol}" --frontier-backend codex \\
  --frontier-k 1 --jobs 2 --num-ctx 8192 --json
```

Use `--cases "$cases_file"` instead of `--tests` for JSON cases. Omit
`--entry-point` for stdin/stdout programs. If the user requests a private local run,
omit both frontier flags. This Codex workflow uses OpenRouter only when the user
explicitly requests an OpenRouter model or comparison. Report when the authenticated
Codex CLI produced the accepted candidate.

Keep the local best-of-k budget while starting the frontier with one candidate. If
that candidate fails the oracle, inspect the failure before requesting a larger
frontier budget. This avoids four concurrent subscription generations on routine
fallbacks. Send only the function's contract and required context, then run repository
tests after integration. Reuse identical tasks through the cache; use a unique task
when live provider validation is required.

On Macs, memory admission caps model residency at 65% of physical RAM and preserves
4 GiB beyond current desktop needs. Warning pressure, unreadable probes, and exclusive
27B ownership still refuse local inference. Never bypass a refusal or raise context
to make a local run appear successful. Ordinary memory pressure may use the configured
Codex frontier; exclusive ownership stops the entire jury run.
Jury Ollama requests retain models for 30 seconds after generation, then let the
server unload them; this does not change retention for other Ollama clients.

## Independent concurrent tasks

When two independent code units have separate trustworthy oracles, launch their
`llmjury solve --backend ollama` commands concurrently. Keep each task file,
verifier, JSON result, and integration step separate. Use the terminal tool's
parallel execution capability; do not invent subagents or ask models to vote.

The local scheduler admits at most two tasks to idle model lanes. The host
launcher selects Qwen 3.5 4B and Phi-4 Mini 3.8B; omit `--best` to let an idle
member start the second task. An explicit `--best` preserves that preference.
Each task samples locally, tries another panel member on verification failure,
and uses its configured ordered frontier only after local work fails or cannot
be admitted. The scheduler checks aggregate reservations and current memory
before generation, even when the earlier full-panel diagnostic is off.

Local and OpenRouter-backed jury solves share the generate, verify, select, and
escalate contract. After the first model fails, up to two admitted local members
can generate for the same task in one council stage. The first verified candidate
wins. A panel that fits one member at a time uses separate stages; keep all its
configured members available. Explicit members routed to another backend still
participate after local refusal. Samples interleave across built-in backends,
so two generation workers can start two council members together.

After a council produces multiple candidates, the local Qwen analyst compares
their verifier results and ranks them. The verifier still accepts or rejects
the code; the analyst only orders candidates and reports consensus, conflicts,
and gaps. Use `--no-analyst` to disable it.

Use the existing verifier council for code units. The separate OpenRouter Fusion
Router's analyst workflow does not replace LLM-Jury's independent oracle. Keep
normal local-first generation and authenticated Codex escalation on this device.

Do not split a dependent sequence into concurrent tasks or give separate tasks
the same output file. Busy lanes wait up to 30 seconds before configured
fallback. Memory refusal allows remote fallback; exclusive 27B ownership stops
all providers. Report which model and stage passed each task's own oracle.

5. Accept output only when the command exits with status 0 and the JSON contains
   `"verified": true`. Do not integrate an unverified answer. Inspect verified code
   before applying it. If you alter its behavior, run the jury verifier again.
6. Run the repository's focused tests after integration, inspect the diff, and remove
   temporary files.

Keep the default generated-code sandbox enabled. The Codex CLI fallback uses the
existing Codex login and subscription, without an OpenRouter API key. Use it only
after local verification fails; avoid `--backend codex` as the first tier unless the
user requests a Codex-provider comparison.

## Optional planning

For implementation work that needs a separate plan, Codex may ask Claude Code for a
read-only structured plan:

```bash
llmjury plan --workspace "$PWD" --task - --json
```

Planning is independent of the jury run. Do not call Claude when the user asks only
for local fusion, when the task already has a concrete plan, or when a delegated brief
contains a Claude plan. Replan only when execution evidence invalidates the current
plan. Include the failed command, output, completed work, and the decision that needs
a new plan.

## Delegating to Claude with cross-review

Codex may hand a bounded execution brief to Claude Code. Codex then reviews Claude's
diff read-only, and Claude gets one pass to fix what the review found. Each model
reviews the other's work because a model tends to catch the other's mistakes more
readily than its own:

```bash
llmjury delegate --agent claude --workspace "$PWD" --task - --json
```

Use it when a second model's implementation or review adds value: a tricky change, a
change Codex has already failed once, or work the user asked Claude to do. Read the
`reviews` array in the JSON. A final verdict of `changes_requested` or `error` makes
the command exit 1; inspect the findings rather than assuming success. Delegated
Claude runs with its Bash sandbox confined to the workspace.

Codex owns edits, tests, and the final handoff. Repository instructions and user
authorization govern commits, external actions, and deployments.
"""


def skill_path():
    root = Path(os.environ.get("CODEX_HOME", "~/.codex")).expanduser()
    return root / "skills" / "llm-jury-orchestrate" / "SKILL.md"


def _is_managed_skill(content):
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return MANAGED_PREFIX in content or digest in LEGACY_MANAGED_DIGESTS


def install_codex_skill(force=False):
    destination = skill_path()
    if destination.exists():
        current = destination.read_text(encoding="utf-8")
        if current == SKILL:
            return destination, False
        if not force and not _is_managed_skill(current):
            raise FileExistsError(
                f"{destination} already exists with different content; pass --force to replace it")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(SKILL, encoding="utf-8")
    temporary.replace(destination)
    return destination, True
