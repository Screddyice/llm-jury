# LLM-Jury

[![PyPI](https://img.shields.io/pypi/v/llm-jury-verify)](https://pypi.org/project/llm-jury-verify/)
[![Python](https://img.shields.io/pypi/pyversions/llm-jury-verify)](https://pypi.org/project/llm-jury-verify/)
[![CI](https://img.shields.io/github/actions/workflow/status/ajsai47/llm-jury/ci.yml?label=ci)](https://github.com/ajsai47/llm-jury/actions)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

[Quickstart](#quickstart) · [Claude ↔ Codex](#bidirectional-claude--codex-orchestration) · [Codex Fusion](#codex-fusion) · [How it works](#how-it-works) · [Benchmarks](#benchmarks) · [Write-up →](https://app.notion.com/p/3844834c4d7881d1adaeed9c3a81dcbb) · [Paper →](https://app.notion.com/p/3874834c4d78817f99a0fc26088ed7e4)

**Local verified answers. Don't vote, verify.**

A frontier API gives you one answer and asks you to trust it. LLM-Jury gives you an answer it can
**prove** — by running the tests — and does most of the work on your own laptop, for free.

It runs model-generated code through a real verifier and returns only what **provably passes** —
not the answer that got the most votes. The result: a council of small open models on your machine,
plus opt-in, verifier-gated cloud escalation for the hard minority. The benchmarked hybrid
**matches a commercial frontier-model fusion on hard code at ~38× lower cost.**

> **Measured head-to-head — 45 hard LiveCodeBench problems, same oracle** ([full numbers + methodology →](BENCHMARKS.md)):

| | Accuracy (n=45) | Cost | Solved locally |
|---|---|---|---|
| **LLM-Jury hybrid** — local council + 1 opt-in frontier escalation | **44/45 (97.8%)** | **$0.49** | 75% |
| OpenRouter Fusion — commercial frontier fusion | 41/45 (91.1%) | $18.31 | 0% |

![Cost vs. accuracy on 45 hard LiveCodeBench problems — LLM-Jury hybrid 44/45 at $0.49, up-and-left of OpenRouter Fusion 41/45 at $18.31 (~38× cheaper); LLM-Jury council 75.6% at ~$0.03, local and free.](assets/cost_vs_accuracy.svg)

**Same accuracy, ~38× cheaper.** LLM-Jury *matches* the commercial frontier fusion — a strict
superset, solving every problem it does plus 3 — for **$0.49 vs $18.31**, running 75% of problems
fully on your laptop and escalating only the hard minority to a single cloud call. *(The +3-problem
edge is a clean sweep but not statistically significant at n=45 — McNemar p = 0.25 — so read
accuracy as parity-or-better; the **cost gap is the decisive, measured win.**)*

And the local council **alone**, no cloud at all, already beats a frontier model's one-shot on hard
code — **75.6% vs 62.2%** on LiveCodeBench — and matches it on HumanEval+ (**97.6% vs 97.6%**).
Local inference uses your own hardware without per-call API charges. The Python package
includes pytest for verification.

```bash
pip install llm-jury-verify
llmjury demo                 # 5-second offline demo — no API key, nothing to download
```

`llmjury demo` runs the real generate → verify → escalate pipeline on a canned task with a built-in
offline backend: a "weak" model returns a wrong answer, the verifier catches it, and the council's
answer passes. That's the whole product, offline.

> **⚠️ Security.** LLM-Jury *executes model-generated code* to verify it. The default
> `LLMJURY_SANDBOX=auto` provisions a throwaway Docker/Colima container with no network,
> dropped capabilities, a non-root user, and resource limits. If a container cannot start,
> it falls back to the hardened host runner and prints that fact. Use
> `LLMJURY_SANDBOX=docker` to require container isolation; never run as root.

---

## Quickstart

**CLI** (examples ship in the repo):

```bash
# functional tests (the body of a check(candidate) function)
llmjury solve --task examples/add_task.txt --tests examples/add_test.py --entry-point add

# or competitive-programming style (stdin/stdout cases as JSON)
llmjury solve --task examples/sum_stdin_task.txt --cases examples/cases.example.json

# hybrid: local council first, then the authenticated Codex and Claude CLIs
llmjury solve --task examples/sum_stdin_task.txt --cases examples/cases.example.json \
    --backend ollama --frontier auto

# open-weight escalation through OpenRouter instead (needs OPENROUTER_API_KEY)
llmjury solve --task examples/sum_stdin_task.txt --cases examples/cases.example.json \
    --backend ollama --frontier open

# Codex-native hybrid: local council first, then the authenticated Codex CLI.
# No OpenAI API key is required; this reuses `codex login` / ChatGPT-managed auth.
llmjury solve --task examples/add_task.txt --tests examples/add_test.py --entry-point add \
    --backend ollama --frontier gpt-5.6-sol --frontier-backend codex

# Codex as the generation provider for every tier (single model, best-of-k).
llmjury solve --task examples/add_task.txt --tests examples/add_test.py --entry-point add \
    --backend codex --models gpt-5.6-sol
```

`--tests` accepts Python only: either a complete `check(candidate)` function or its
body. LLM-Jury compiles that oracle before it loads a backend, starts Ollama, or sends
an OpenRouter request. A TypeScript, malformed, or otherwise invalid test file exits
with a line-specific error instead of making every generated candidate fail.

**Python:**

```python
from llmjury import solve, FunctionalCodeVerifier, OllamaBackend

task = "Write a function `add(a, b)` that returns the sum of two numbers."
tests = "def check(c):\n    assert c(2, 3) == 5\n    assert c(-1, 1) == 0\n"

# Local + free (needs Ollama running). Omit backend= to use the OpenRouter cloud
# backend instead — that one needs OPENROUTER_API_KEY set.
result = solve(task, FunctionalCodeVerifier(tests, entry_point="add"), backend=OllamaBackend())
print(result.verified)   # True
print(result.answer)     # def add(a, b): return a + b
print(result.stage)      # "single"  (escalates to "council" on hard problems)
```

**Bring your own tests** — skip the `check()` string entirely with `(args, expected)` pairs:

```python
from llmjury import FunctionalCodeVerifier
verifier = FunctionalCodeVerifier.from_cases("add", [((2, 3), 5), ((-1, 1), 0)])
```

(`--tests` also accepts either a full `def check(candidate): ...` or just its body. And
`llmjury solve --json` emits a machine-readable result for piping into CI/agents.)

## Bidirectional Claude ↔ Codex orchestration

LLM-Jury installs skills into both agent harnesses so the workflow works from either
side: Claude plans and reviews; authenticated Codex executes; the local Ollama council
assists only on code units with a trustworthy oracle.

```bash
llmjury install-claude
llmjury install-codex
```

Restart Claude Code and Codex after the first install so each discovers its skill.

### Agent frontmatter rules

These two rules exist because a host that parses agent frontmatter differently from
Claude Code fails **silently**, not loudly. Both are cheap to honour and expensive to
rediscover.

> **Quote the description — agents only.** Claude Code parses agent frontmatter
> leniently. Under a strict YAML parser an unquoted `description:` containing a
> colon-space (`": "`) is not a string — it reads as a mapping, and the agent is dropped
> with no error anywhere. Keep agent descriptions as quoted YAML scalars; the shipped
> agent does, and a test enforces it. Skill frontmatter is parsed leniently and needs no
> quoting.

> **Ship no `model:` pin.** Hosts disagree about a pin they cannot resolve. Some reject
> it outright (sessions on the official Anthropic API — the Claude desktop app, cron);
> others ignore it and run the agent on the session model instead, so an agent pinned to
> a local model quietly executes on a cloud one. `llm-jury-fusion` therefore ships with
> no pin at all. If you keep locally-pinned agents in `~/.claude/agents/`, confirm each
> host actually resolves the pin rather than assuming it does.

```text
Start in Claude:  Claude plan → Codex execute ─┐
                                               ├→ tests/diff → done
Start in Codex:   Claude plan ← Codex request ─┘       │
                         ↑                              │ evidence changed
                         └──────── dynamic replan ──────┘

Within Codex execution: testable Python unit → local Ollama jury → verifier → integrate
```

### Starting in Claude Code

`install-claude` installs two entry points:

- **`llm-jury-fusion` agent** — a subagent that frames a verifiable task, derives the
  oracle, and drives `llmjury solve --backend ollama` itself. It deliberately carries
  no `model:` pin, so it inherits the session model and works in every Claude Code
  session type — terminal, the Claude desktop app's hosted sessions, and cron — with
  no dependency on a local model router or a custom `ANTHROPIC_BASE_URL`. (Sessions
  pinned to the official API, like the desktop app's, cannot resolve local-router
  model names; an unpinned agent sidesteps that entirely.)
- **`llm-jury-delegate` skill** — has Claude pass a bounded execution brief to Codex,
  then has a separate Claude review Codex's diff (see [Cross-delegation](#cross-delegation-and-review)):

```bash
llmjury delegate --workspace "$PWD" --task - --json <<'TASK'
Implement the parser described in the current plan.

Scope: src/parser.py and tests/test_parser.py.
Acceptance: preserve the public API and make the focused parser tests pass.
Checks: python -m pytest tests/test_parser.py.
TASK
```

### Starting in Codex

The `llm-jury-orchestrate` skill gives the Codex app a native jury workflow. Codex
extracts a code unit and its oracle, runs the local Ollama council through the app's
terminal tool, and accepts a candidate only when the JSON result contains
`"verified": true`.

```bash
llmjury solve --task task.txt --tests tests.py --entry-point solve \
    --backend ollama --frontier "${LLMJURY_CODEX_MODEL:-gpt-5.6-sol}" \
    --frontier-backend codex --frontier-k 1 --jobs 2 --num-ctx 8192 --json
```

The skill omits the frontier when the user requests a private local run. It uses the
authenticated Codex CLI after local candidates fail verification, without OpenRouter
API charges. Codex runs the repository's tests after it applies a verified candidate.
It does not send prose, architecture, UI judgment, or code without a trustworthy
oracle to the jury.

Claude planning remains available for work that needs a separate plan:

```bash
llmjury plan --workspace "$PWD" --task - --json <<'TASK'
Implement resumable uploads without changing the public client API.
Include repository constraints, acceptance criteria, and checks.
TASK
```

Claude receives read and search tools in plan permission mode and returns structured
steps, risks, and blocking questions. Planning does not run before each jury call.
Codex invokes it when the user requests a plan or execution evidence invalidates the
current one.

`delegate` is a different security mode from the Codex generation backend:

- It runs an ephemeral Codex agent with `workspace-write` confinement in the one
  workspace Claude names.
- It keeps Codex user configuration and repository instructions enabled, so the
  executor reads the applicable `AGENTS.md` and `CLAUDE.md`.
- Shell commands receive Codex's minimal `core` environment by default instead of
  inheriting the caller's credential-rich environment.
- Codex returns a schema-validated handoff: status, summary, changed files, checks,
  and blockers. Claude remains responsible for inspecting the diff and final result.
- `blockers` lists only problems that stopped or limited the task. Side remarks go in
  `notes`. The delegated run is headless and never asks for approval, so a user-level
  instruction it cannot follow there (for example a to-do or memory MCP tool in
  `~/.codex/AGENTS.md`) lands in `notes`, not as a blocker on a finished task. A prompt
  instruction alone did not hold: with no other field, the agent kept filing these
  remarks under `blockers`. Handoffs without `notes` from older runners still validate.
- A pipx install is a copy, not a link to your checkout. After pulling a change, refresh
  it with `pipx runpip llm-jury-verify install --no-deps --force-reinstall <checkout>`.
  That leaves the `llmjury` launcher symlink alone, which `pipx install --force` would
  replace.
- Destructive operations and permission bypasses are not exposed. Extra writable
  directories require an explicit repeatable `--add-dir` argument.

The delegation prompt allows Codex to call the existing local jury for an extractable
Python unit with functional tests or stdin/stdout cases. It does not ask local models
to vote on architecture or other uncheckable work. This preserves the project's core
rule: local model output becomes implementation input only after an independent
verifier accepts it.

### Cross-delegation and review

A model tends to catch another model's mistakes more readily than its own. `delegate`
works in both directions, and by default the agent that did not write the code reviews it:

```bash
llmjury delegate --agent codex  --workspace "$PWD" --task brief.md --json  # Codex writes, Claude reviews
llmjury delegate --agent claude --workspace "$PWD" --task brief.md --json  # Claude writes, Codex reviews
```

1. The executor runs the task in the workspace and returns the handoff.
2. llm-jury snapshots the workspace before and after the run, using a throwaway git
   index so your staging area is untouched, and diffs only what the executor changed.
3. The other agent reviews that diff read-only and returns `approve` or
   `changes_requested` with concrete findings.
4. On `changes_requested`, the findings go back to the executor for a fix pass, and
   the reviewer checks the new diff. `--review-rounds N` sets the number of fix passes
   (default 1). `--no-review` skips review entirely.

The JSON adds `agent` and a `reviews` array, oldest first. The command exits 1 unless
the handoff is `completed` and the last review approved. Review is skipped outside a
git repository and for `--sandbox read-only` runs.

Delegated Claude runs headless with `acceptEdits`, with its Bash sandbox confining writes
to the workspace, unsandboxed commands refused, and only Read, Glob, Grep, Edit, Write
and Bash available. It loads no MCP servers (`--strict-mcp-config`), because a large MCP
catalog alone can push the request past the context limit; `llmjury plan` now does the
same. Reviews give Claude only Read, Glob and Grep, and run Codex with `--sandbox read-only`.

### Automatic cross-review (Stop hook)

`llmjury review-hook --host claude|codex` makes the cross-review automatic. Register it
as a Stop hook in both agents. When a turn ends with changed files, the other agent
reviews the diff. If it requests changes, the hook blocks the stop and the findings
become the agent's next prompt:

```json
// ~/.claude/settings.json
{"hooks": {"Stop": [{"hooks": [{"type": "command", "timeout": 600,
  "command": "$HOME/.local/bin/llmjury review-hook --host claude"}]}]}}
```

```json
// ~/.codex/hooks.json  (trust it once with /hooks)
{"hooks": {"Stop": [{"hooks": [{"type": "command", "timeout": 600,
  "command": "$HOME/.local/bin/llmjury review-hook --host codex"}]}]}}
```

- The first review in a session covers everything since `HEAD`. Each later one covers
  only what changed since the previous review, tracked per session in
  `~/.llmjury/review-hook/`.
- Snapshots and diffs cover only the active workspace directory, including its
  untracked files. A chat below a larger Git root does not index or review sibling
  task folders. Diff paths are relative to the workspace, and the real Git index
  stays untouched. Snapshot failures are reported on stderr; they are not approval.
- The throwaway index starts from `HEAD`, so a tracked file under a `.gitignore`d
  path (HyperScale's `.claude/git-hooks/`, `.husky/_/`, `drizzle/meta/`) stays in the
  snapshot. Before this, `git add -A` into an empty index skipped those files and
  every review reported them as deleted.
- There is one review per turn. The fix pass that follows a review (`stop_hook_active`)
  is not reviewed again until the next turn.
- The hook stays silent outside git, when nothing changed, in RS21 repositories (any
  `origin` containing `rs21`), and inside agents started by `delegate` or by the hook
  itself (`LLMJURY_NESTED`). Set `LLMJURY_CROSS_REVIEW=off` to pause it.
- An approval, a missing CLI, a timeout, or any other error lets the agent stop
  normally. The hook never breaks a session.

### Claude Code and Cursor peer hooks

`deploy/peer-hooks/` holds the scripts that make Claude Code and Cursor consult and
review each other on a workstation. They import `llmjury`, so they run with the Python
that has `llm-jury-verify` installed. To set everything up, run the installer with that
Python:

```bash
python deploy/peer-hooks/install.py --dry-run   # list the files it would change
python deploy/peer-hooks/install.py
```

It copies both scripts to `~/.local/lib/llmjury/`, then registers the `peer-consult` MCP
server and the first-edit and end-of-turn hooks for Claude Code (`~/.claude/settings.json`,
`~/.claude.json`, plus the profile named by `claudeConfigDir`), Cursor (`~/.cursor/`) and
Codex (`~/.codex/`). It replaces only its own entries and the legacy
`llmjury review-hook --host codex` Stop hook, keeps every other hook and server, backs a
file up as `<file>.bak-<time>-peer` before changing it, and changes nothing on a second
run. A file counts as unchanged when its settings already match, even if another tool has
since added its own hook after ours, the file has no final newline, or it holds non-ASCII
text such as an em dash; when a file does change, non-ASCII text is written as typed rather
than as `\u` escapes. Re-run it after pulling a change to the hook scripts. Afterwards, restart the agents
and trust the new hooks in Codex's `/hooks` screen.

Machine-specific settings stay out of the repository, in `~/.config/llmjury/peer-review.json`:

```json
{
  "owners": ["your-github-user", "your-org"],
  "hosts": ["your-deploy-server"],
  "claudeConfigDir": "~/path/to/claude/profile",
  "cursorSecondary": {"instance": "t3-instance-id", "project": "~/path/to/project"},
  "chatReview": {"minAnswerChars": 200},
  "reviewRounds": 3,
  "jevRouting": true,
  "jevConfidence": 0.8
}
```

- `owners` lists the GitHub owners whose checkouts may be sent to the other agent. With
  no file, or an empty list, the hooks review nothing.
- `hosts` is optional. It lists your own SSH servers by the name git uses for them, so a
  deploy remote such as `your-deploy-server:/opt/git/app.git` stops counting as someone
  else's.
- `chatReview` is optional. `false` turns off end-of-turn review of chats; `minAnswerChars`
  sets the shortest answer worth reviewing (200 when unset).
- `reviewRounds` is optional: how many fix passes a review may ask for in one turn (1 to 10,
  3 when unset).
- `jevRouting` is optional: `false` stops JEV from choosing which turns get reviewed and by
  whom, and which peer answers a `consult_peer` question.
- `jevConfidence` is optional: the least JEV confidence the hook acts on, from 0.5 to 0.99
  (0.80 when unset). Lower skips more turns; higher reviews more.
- `claudeConfigDir` is optional. It picks the Claude profile the reviewer runs under;
  without it the reviewer uses the caller's own profile.
- `cursorSecondary` is optional: an alternate Cursor login used through T3 when the
  primary is unavailable.

For a chat review the peer gets the person's last request, the agent's final answer, and:

- the earlier conversation, newest kept, up to about 20,000 characters, with injected
  reminders and context left out;
- everything the agent did between that request and the answer, in order: each tool call
  and result (Claude Code `tool_use`/`tool_result`, Codex
  `function_call`/`function_call_output`) and each note the agent wrote to the person
  along the way, about 40,000 characters in all;
- the person's own text when it shares a message with `<system-reminder>` blocks or arrives as
  Claude Code desktop's `<pasted_content>`.

The hook cuts a long turn down before it drops anything. Each call or result keeps its
start and its end, first at 6,000 characters, then at 3,000, 1,500, 700, 300 and 150, until
the turn fits. The oldest items go only when the shortest cut is still too long, and a line
in square brackets tells the reviewer how many are missing. The instructions tell the
reviewer not to call a claim unsupported where something was shortened or left out. The
hook skips the review when anything it would send matches a secret pattern.

Those limits come from an audit of 315 chat reviews in November 2026. Under the earlier
limits of 10,000 characters and 1,500 per item, whole tool calls were missing from 122 of
the 271 turns that used tools, and the notes an agent wrote mid-turn never reached the
reviewer in 212 turns. Reviewers flagged 90% of the turns that had lost tool calls and 55%
of the turns with no tools. Authors rejected about half of all chat findings, most often
because the reviewer could not see the evidence.

| What | Claude Code side | Cursor side |
|---|---|---|
| Ask a peer mid-task | MCP server `peer_consult_mcp.py serve claude` exposes `consult_peer` | MCP server `peer_consult_mcp.py serve cursor` exposes `consult_peer` |
| Review the first edit of a session | PostToolUse hook `peer_consult_mcp.py after-edit-claude` (matcher `Edit\|Write\|MultiEdit`) | `postToolUse` hook `peer_consult_mcp.py after-edit-cursor` |
| Review the turn at the end (its code changes, or else its answer) | Stop hook `provider_review_hook.py claude` | `stop` hook `provider_review_hook.py cursor` |

Codex uses the same three pieces: `peer_consult_mcp.py serve codex` as an MCP server in
`~/.codex/config.toml`, and `peer_consult_mcp.py after-edit-codex` (PostToolUse) plus
`provider_review_hook.py codex` (Stop) in `~/.codex/hooks.json`. Codex edits through shell
commands and patches, so its first-edit review finds the change with `git status`.
Codex runs a hook only after you trust it in Codex's `/hooks` screen, and again after it
changes.

`consult_peer` answers with the first available peer in the author's question chain,
retrying each peer once, and its JSON says which peer answered. When JEV routing is on, JEV
may move the peer whose strengths best fit the question to the front of that chain; the
strengths come from the same outcome audit as review routing. The older server
arguments still work for existing registrations: `peer_consult_mcp.py cursor` serves
`consult_cursor` for Claude and `peer_consult_mcp.py claude` serves `consult_claude` for
Cursor, both through the same chains.

Each author's end-of-turn review goes to the first available peer in its chain. A peer
counts as unavailable when its CLI is missing, it is signed out, it times out, or its
reply is unusable; the next one is asked instead, and the review names who answered. Editors can start
hooks with a short `PATH`, so the hook also looks for `codex` in `~/.local/bin`,
`/opt/homebrew/bin` and `/usr/local/bin` before calling Codex missing, and skips
any file there that is not executable.

| Author | Review chain | Question chain |
|---|---|---|
| Claude | Codex → Cursor → Devin → Grok | Codex → Grok → Cursor → Devin |
| Cursor | Claude → Codex → Devin | Claude → Codex → Devin |
| Codex | Claude → Cursor → Devin | Claude → Cursor → Devin |
| Grok | Claude → Codex → Devin | Claude → Codex → Devin |

No author ever reviews its own work: an author is dropped from its own chain, even when the
config file lists it.

Devin answers through the Devin CLI that Screddy's IDE installs when you add Devin as a
provider there (the newest `~/.screddys-ide/tools/devin/<version>/<platform>/bin/devin`).
Without that, the hook uses a `devin` on `PATH` or in `~/.local/bin`. It runs Devin in print
mode in an empty scratch folder with `--permission-mode auto` (only read-only tools are
approved) and `--sandbox`, and defaults to Devin's own `swe-2-flash-medium` model, so a
Claude author is never checked by a Claude model through Devin. Sign in once in the IDE or
with `devin auth login`. Devin's very first run on a machine may add a PATH block to
`~/.zshrc`; later runs leave it alone. In live testing a review took about 8 seconds.

Cursor defaults to `composer-2.5`, Grok to `grok-4.7` and Devin to `swe-2-flash-medium`, because Cursor plans without
extra credits include only Composer and Grok models. Codex and Claude use their CLI's
default model. Override either table in the config file below with `chains` (author →
use → peer list) and `models` (peer → use → model, or a per-author dict with a
`default` entry), for example `"models": {"cursor": {"review": {"codex": "claude-opus-5-thinking-high", "default": "gpt-5.6-sol-high"}}}`.

- End-of-turn reviews and `consult_peer` work in any folder: a repository, a scratch chat,
  a plain folder, a new repo with no remote yet, or a Cursor chat with no workspace. They
  stay off inside any checkout with a remote that is not yours (client and RS21
  repositories). A remote is yours when it is a GitHub repository of an owner in `owners`,
  a path on an SSH server in `hosts`, or a local folder whose own remotes pass the same
  test. A fork that keeps someone else's `upstream` stays off until you add that owner.
  Every checkout that encloses the folder counts, so a repo nested in a client repo, or a
  submodule of one, stays off too, as does a checkout git refuses to read.
- When a turn changed code in a checkout whose remotes are all yours, the peer reviews the
  diff. Otherwise it reviews the chat: your last request and the agent's final answer,
  read from the agent's transcript (Claude Code, Codex, Cursor and Grok formats; Grok's
  injected `synthetic_reason` messages and T3's `<t3_code_instructions>` block are left out).
  For Grok the hook reads the session's `chat_history.jsonl`, whatever file the event names:
  `events.jsonl` beside it holds only runtime events. Answers shorter
  than `minAnswerChars`, and turns containing a secret, are skipped. Problems the peer
  finds come back to the agent as one follow-up, like code findings.
- A code review covers what the author changed, which is less than what changed in the
  folder. The hook compares two snapshots of the checkout, so it leaves out two kinds of
  change. On a session's first review it leaves out files last written before the session
  began. Later it leaves out files that changed only because `HEAD` moved: a merge, pull,
  rebase or branch switch that brought in commits older than the last review. A file the
  author also edited, committed or resolved a conflict in stays in, and submodule pointer
  changes stay out. The author's commits are the ones its own checkout's reflog records
  (`commit`, `merge`, `rebase (pick)` and the like) since the last review. A teammate's PR
  that arrives through a fetch and merge counts as someone else's, however recent its
  commit date. When a session's snapshot has no saved commit, the reflog supplies it. In the November 2026 audit, the author's main objection in 43 of 150
  code reviews with findings was that the flagged change was not its own. When nothing of
  the author's is left, the hook reviews the answer instead.
- A reviewer runs without your own hooks: Codex with `--disable hooks`, Claude with
  `disableAllHooks`, and Devin with a copy of its settings that has no `hooks` entry. With
  hooks on, a memory plugin had saved 1,058 review and consultation prompts as though the
  person had typed them.
- The first-edit review still needs a checkout whose `origin` owner is in `owners`.
- The first-edit review runs once per session, for common source files (Python, JS/TS,
  Go, Rust, Swift, Kotlin, Java, Ruby, SQL, CSS/HTML, YAML, Terraform and similar). It
  skips files under dot-folders, credential-looking paths, and edits containing secrets.
  Session markers live in `~/.llmjury/peer-consult/`. A first edit refused before any peer is asked (a folder
  outside the owners, a credential in the edit) adds one `first-edit` row to the outcome log,
  and the report counts it as refused. Ordinary skipped turns
  (a short answer, no request found) appear under "Not sent", never as refused. Its marker stays, so the session does not retry.
- Cursor also runs Claude Code's hooks, so `after-edit-claude` skips any event that carries
  `cursor_version`. Cursor's own `after-edit-cursor` hook reviews that edit once.
- Every peer answer is advisory. A missing CLI, a timeout or an error lets the turn
  continue. `LLMJURY_CROSS_REVIEW=off` pauses all of it.
- A peer's review is read even when it wraps the JSON in a sentence or a code fence.
- Consultations and first-edit reviews ask the peer a second time when its first reply
  can't be used. In live testing, about one Cursor reply in five came back in a shape
  that failed validation; a single retry clears most of these.
- Cursor's command-line agent (`cursor-agent -p`) runs `postToolUse` hooks but not
  `stop` hooks, so the end-of-turn Claude review needs Cursor's editor agent.

#### Review rounds: from findings to a finished result

A review that finds problems blocks the stop, and the agent gets the findings as its next
prompt. The prompt tells it to work through them without stopping to ask the person: fix
what is right, recheck with tools, finish what the request still needs, and end with a
complete final answer. It may ask only for a decision outside the request, such as spending,
deleting data, deploying, merging or a product choice, and only after doing everything else.

When that fix pass stops, the reviewer checks it again, up to `reviewRounds` fix passes per
turn (3 when unset). Each later round shows the reviewer the findings already raised, and
the hook drops any finding that repeats an earlier one, so the author and the reviewer
cannot argue in circles. A new request from the person starts the count again. After the
last round, Claude Code shows `Peer review: stopped after N rounds of fixes this turn.`

The count uses the host's own signal (`stop_hook_active`, Cursor's `loop_count`). For a host
that sends none, a stop with the same request as the last blocked round counts as the same
turn. The installer sets Cursor's `loop_limit` to 3 to match. A review stops asking further
peers after 240 seconds, so a slow chain does not hold the turn.

Before this, the hook reviewed once per turn and never checked the fix. In the November 2026
audit, 59 of 384 fix passes ended by asking the person a question instead of finishing, and
the old prompt asked for "a short follow-up", which drew text-only concessions.

#### Which turns get reviewed, and by whom (JEV routing)

Before a review, the hook asks JEV (`~/.local/bin/jev-mcp`) two questions about the turn:
does it need a review at all, and which available reviewer suits it best. The hook sends JEV
a short summary: the request and answer, or the changed files and the start of the patch.
A turn is skipped only when JEV is confident (confidence of at least 0.80 and a lead of at
least 0.20) that nothing in it can be wrong in a way that matters, such as small talk, a
question back to the person, or a change only to comments. JEV's pick goes first in the
chain and the rest stay as the fallback. When JEV is missing, slow or unsure, the hook
reviews in the default order. A fix pass is never skipped and goes back to the reviewer
that asked for it. In testing, a decision took about 1 second and cost about $0.00003.

`consult_peer` uses JEV too, with one question only: which available peer gives the most
useful second opinion on this question. Its criteria are written for advice rather than for
finding problems (Codex for concrete code questions, Claude for plans and claims against
evidence, Cursor for short self-contained questions, and so on). A consult is never skipped,
and when JEV is missing or unsure the question goes down the default chain.

Set `"jevRouting": false` to turn routing off, for reviews and consults alike. `jevConfidence` (0.5 to 0.99, 0.80 when unset) sets the
confidence JEV needs before the hook acts on its answer, for skips and reviewer picks alike.
The 0.20 lead still applies.

#### Set up JEV (optional)

JEV is optional. Without it, every turn is reviewed in the default order. To turn it on:

1. **Make an OpenRouter account and key.** Sign in at [openrouter.ai](https://openrouter.ai),
   add credit, and create an API key under Settings → Keys. Use an ordinary inference key,
   not a management key, and give it a monthly credit limit. Routing decisions cost a
   fraction of a cent each, so a few dollars a month is plenty.
2. **Keep the key out of the repo.** On a workstation, put it in a file only you can read:
   `~/.config/jev/runtime.env` (folder mode 700, file mode 600) with the line
   `JEV_OPENROUTER_API_KEY=...`. On a Cursor cloud agent it is an environment secret
   (see [deploy/cursor-cloud/README.md](deploy/cursor-cloud/README.md), step 7).
3. **Note who owns the key.** Cloud agents check this before they use a key, so a key
   pasted into the wrong environment is refused:

   ```bash
   curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $KEY" \
     | python3 -c 'import json,sys; d=json.load(sys.stdin)["data"]; print(d["creator_user_id"], d["workspace_id"])'
   ```

4. **Install a JEV server.** The hook starts `~/.local/bin/jev-mcp` and talks to it as a
   stdio MCP server. The JEV server Team Nebula uses is not public yet. Any server works if it
   has one tool, `jev_decide`, that matches this contract:

   - Request: `{"state": {"text": "..."}, "questions": {"<id>": {"type": "choice",
     "instructions": "...", "criteria": {"<label>": "<what it means>", ...}}}}`
   - Answer (structured content, or the same JSON as text):
     `{"answers": {"<id>": {"choice": "<label>", "confidence": 0.0-1.0,
     "probabilities": {"<label>": 0.0-1.0, ...}}}, "usage": {"cost": 0.00003}}`

   `needs_review` is a valid label: it means "not sure" and the hook ignores it. On a Cursor
   cloud agent, `install.sh` builds the server from `LLMJURY_JEV_REPO` (any Node package
   that builds `dist/jev.js` with `npm ci && npm run build` and reads
   `JEV_OPENROUTER_API_KEY`). Pin a commit with `LLMJURY_JEV_REF`, or set
   `LLMJURY_JEV_REPO=off` to skip JEV.
5. **Check it.** End a turn and look at the `route` entry in
   `~/.llmjury/review-hook/outcomes.jsonl`. It records how long JEV took and what it cost,
   or `"error": "no JEV answer"` when JEV did not start.

A reviewer that answers with a lasting failure is left alone for a while instead of being
asked every turn: an hour after a usage limit, six hours after a missing login.

Reviews show up only in the thread being reviewed. Claude, Codex and Cursor reviewers run
without saving a session. Devin's CLI saves every run, so the hook deletes each Devin review
session as soon as it has read the reply. Those sessions had been showing up beside real
work as separate threads.

#### Checking whether the reviews help

Every review, consultation, first-edit review and skipped turn adds one line to
`~/.llmjury/review-hook/outcomes.jsonl`: the time, the agent, the session, the folder, what
was reviewed (`diff`, `chat`, `first-edit` or `consult`), each peer tried with its result
and the reason it could not answer, who answered, the verdict, the number of findings,
whether the turn was blocked, and how long it took. A skipped turn records why. The log
holds no conversation text and no findings. It rolls over to `outcomes.jsonl.1` at 5 MB.
`LLMJURY_REVIEW_LOG` names another file, or `off` for none.

```bash
python ~/.local/lib/llmjury/provider_review_hook.py report      # last 7 days
python ~/.local/lib/llmjury/provider_review_hook.py report 30
```

The report counts the turns sent and not sent, the findings and approvals for each kind of
review, who answered, and how often each peer was out and why.

In Claude Code the hook also tells you when a reviewer is out for a reason that lasts (a
spent usage limit or a missing login), or when no reviewer answered at all. The line reads
like `Stop says: Peer review: Codex is out (usage limit, resets Jan 5th, 2027 9:00 AM).
Cursor reviewed this turn instead.` It appears at most once per cause in 12 hours, and only
on a turn the review did not block.

### Codex cloud tasks asking Cursor

`deploy/codex-cloud/` lets a Codex cloud task ask Cursor for a read-only second
opinion, the same way the Mac hooks do.

What a live test on 2026-11-26 showed about the current Codex cloud: files the
environment's install script creates are not present in tasks, the "Start skill" is not
applied to tasks, and a task's home folder is read-only. So each task installs the helper
itself, under a private folder in `/tmp` (mode 700, owned by the task's user; a fresh
`mktemp` folder if the usual one looks shared) when its home is read-only. The helper finds
that folder from its own installed location, following links to it or to its folder.

1. **Codex custom instructions** (ChatGPT settings, applied to every Codex task):
   "If `CURSOR_API_KEY` is set, first run
   `curl -fsSL https://raw.githubusercontent.com/Screddyice/llm-jury/main/deploy/codex-cloud/setup.sh | bash`,
   then use the `cursor-consult` path it prints for a second opinion before material
   decisions, when stuck, and before finishing." Environments without the key skip it.
2. **HTTP secret** `CURSOR_API_KEY` in each environment that may use Cursor, allowed only
   for `api2.cursor.sh`, `api3.cursor.sh` and `api.cursor.com`. The proxy swaps in the
   real key for those hosts, so the key itself never sits in the container.
3. **Additional allowed domains:** `cursor.com`, `*.cursor.com`, `*.cursor.sh` and
   `raw.githubusercontent.com`, with all HTTP methods (the Cursor CLI sends POST requests).

`setup.sh` installs the Cursor CLI and `cursor-consult` into `~/.local/bin` (or the
fallback home), links the helper into `/usr/local/bin` when that folder is writable and
holds no other `cursor-consult` (a link made by a second setup run at the same moment
counts as its own; any other failure is reported), and prints the helper's path.

Inside a task, Codex runs `cursor-consult "question" file ...` (or `-` to read context
from stdin). It sends at most 16,000 characters of context in total
(`CURSOR_CONSULT_CONTEXT_LIMIT`). It uses `composer-2.5` in Cursor's read-only ask mode with a 180-second
limit; `CURSOR_CONSULT_MODEL` and `CURSOR_CONSULT_TIMEOUT` override those. It exits with
a clear message when the key or the CLI is missing, and Codex is told to carry on and
report that. The key and any code Codex sends go to Cursor, so set this up only in
environments for repositories whose code may go to Cursor.

Use `--scope project` to install the Claude skill in only the current repository, or
`--force` to replace a locally modified installed copy. Both installers are idempotent.

### Cursor cloud agents asking Claude and Codex

`deploy/cursor-cloud/` is the same peer consultation for a Cursor cloud agent:
Claude via `CLAUDE_CODE_OAUTH_TOKEN` (`claude setup-token`) and Codex via
`CODEX_AUTH_JSON` (a copy of `~/.codex/auth.json`). No API keys. The steps,
dashboard MCP command, and smoke test are in
[deploy/cursor-cloud/README.md](deploy/cursor-cloud/README.md). The Mac
installer is separate and still writes `~/.cursor`, `~/.claude`, and
`~/.codex`.

JEV, which picks the reviewer for each turn, can run there too. Each Cursor
account's environment carries its own OpenRouter key (`JEV_OPENROUTER_API_KEY`)
and names the OpenRouter user that must own it (`JEV_OPENROUTER_OWNER`). A key
pasted into the wrong account's environment is refused at boot, and the review
hook falls back to its fixed reviewer order. See step 7 of that README.

## Codex Fusion

### Choosing a pathway and prioritizing scarce local capacity

`solve` plans from the task contract and oracle before local generation. In
`--pathway auto`, an explicit complexity constraint starts the council;
other tasks start with one model and add council members after verification
fails. `--pathway single`, `council`, or `analyst` selects a policy explicitly.
The scheduler still checks current memory and active reservations under its
lock. One admitted model generates candidates first; analysis runs after
generation releases its reservation and cannot displace a generator.

`--task-kind` accepts `general`, `parsing`, `algorithms`, or `transformation`.
Its default `auto` uses visible keyword hints from the task contract. An
orchestrator can supply a reviewed label for ambiguous tasks. Local model
ranking uses measured verifier pass rate per elapsed stage time from the last
30 comparable runs, matching task kind, oracle type, context, and sample budget.
Until each competing model has three observations, the configured order stays
in place. An explicit `--best` preserves the chosen first model.

The local `analyst` pathway uses the configured Qwen analyst after at least two
candidates finish. It takes its own reservation after generation releases its
lanes; when only one model fits, the verifier chooses that candidate directly.

The result's `routing` receipt records task kind, ranking basis, admitted paths,
and analyst status. Metrics in `~/.llmjury/routing.jsonl` contain model names,
resource settings, verdicts, and elapsed time only. Cached candidates do not
train rankings. These rankings estimate value from this device's observations;
they do not claim a universal best model or authorize remote generation.

### Concurrent independent local tasks

`llmjury solve --backend ollama` now shares the host compute lock with other
scheduled solves. Up to two tasks can generate local candidates concurrently.
When the preferred model is busy, a new task starts with an idle member of its
configured panel. For the Mac launcher, those members are Qwen 3.5 4B and
Phi-4 Mini 3.8B. An explicit `--best` keeps the requested first model.

Each task keeps its own oracle, local best-of-k samples, and ordered frontier
fallback. A failed local candidate lets that task try another panel member;
only failed or refused local work reaches the configured frontier. This uses
model diversity across independent tasks without spending frontier calls on
answers that already pass verification.

Local and OpenRouter-backed solves use the same generate, verify, select, and
escalate contract. After the first model fails, the local scheduler admits up
to two complementary panel members for one council stage. They receive the
same task and oracle, and the first verified candidate wins. If only one fits,
the remaining members run in later admitted stages. Explicit members routed
to another backend remain in the council after a local memory refusal.
Built-in backends interleave sample requests across models so `--jobs 2`
can start both council members before exhausting one member's best-of-k budget.
The full-panel diagnostic keeps members that can fit in separate stages.
CI runs the full offline pytest suite, including scheduler and council tests,
on each supported Python version.

When a council stage has more than one candidate, the local Qwen analyst compares
their verifier results and ranks the candidates. It reports consensus, conflicts,
and gaps, then the verifier checks candidates in that order. The analyst cannot
approve code, and a malformed analyst response falls back to generation order.
Use `--no-analyst` to disable it or `--analyst-model` to select another local
model. The default is `qwen3.5:4b` for local solves.

This preserves LLM-Jury's existing OpenRouter backend behavior. The separate
[OpenRouter Fusion Router](https://openrouter.ai/docs/guides/routing/routers/fusion-router)
offers panel deliberation followed by analyst input to a final answer;
LLM-Jury accepts code through its deterministic verifier.
Following the council contract does not enable paid OpenRouter generation in
the Mac's local-first Codex workflow.

The scheduler atomically reserves model lanes across processes and checks the
combined reserved models, largest context, current residency, and host memory
before generation. This admission is mandatory even with `--mem-check off`,
which controls only the earlier full-panel diagnostic. Busy lanes wait up to
30 seconds, then allow configured fallback. Memory refusal allows fallback;
exclusive 27B ownership stops all providers. Legacy reviews, benchmarks, and
exclusive sessions still take the original exclusive compute lock.

Reservations contain model names and resource settings, not task text. Kernel
file locks release them after a crash. A task retains its reservation until its
running samples finish, including after it finds a verified answer.

The Codex app's default jury workflow uses local models while they can satisfy the
verifier, then uses the authenticated Codex CLI:

```text
The host agent frames the task and oracle
  → Gemma 3 12B on local Ollama
  → Llama 3.1 8B only if Gemma fails
  → the host's authenticated Codex CLI if local candidates fail
  → return the first candidate that passes the oracle
```

Run that policy with:

```bash
llmjury solve --task task.txt --tests tests.py --entry-point solve \
    --backend ollama --frontier "${LLMJURY_CODEX_MODEL:-gpt-5.6-sol}" \
    --frontier-backend codex --frontier-k 1 --jobs 2 --num-ctx 8192 --json
```

Every agent CLI llmjury starts (Codex, Claude, the delegators and the planner) gets an
empty stdin. `codex exec` reads a piped stdin to EOF before it starts, so a Codex call
used to hang until its 600 s timeout whenever llmjury itself ran with an open pipe on
stdin, which is the normal case under an agent, a hook, or cron. That made the Codex
rescue at the end of the `auto` ladder time out instead of rescuing.

The council runs through local Ollama. The fallback reuses `codex login` and the Codex
subscription, so this workflow does not call OpenRouter. The CLI reports the accepted
stage and model. The fallback launches an ephemeral read-only generation session, ignores
repository rules and user configuration, and disables shell tools. Pin any explicit
OpenRouter slug with `--frontier <provider/model>` when reproducing a benchmark or comparing
a particular model.

When the full local panel does not fit the current memory budget, LLM-Jury tries the
largest admitted subset of the requested local models before using the frontier. Elevated
host pressure, router ownership, and simulator co-residency remain hard refusals; the
selector never overrides those guards. This keeps a local model in the path when the host
can safely load one, while preserving the verifier gate for every candidate.

The LaunchAgent template `deploy/llmjury-monthly-refresh.plist.template` runs this same-family refresh on
the first day of each month at 09:00 local time. It runs `ollama pull` for the configured
tags, admits the largest safe panel, and runs a local-only verifier smoke test. It writes
only local status to `~/.llmjury/monthly-refresh.json`; it has no OpenRouter or email path.
The LaunchAgent pins two Ollama decode slots and a 1 GiB prompt-cache reserve, while each
report records RAM availability, memory pressure, model residency inputs, and simulator
co-residency so hardware refusals remain explainable. To install it, replace `__HOME__`
with your home folder and `__REPO__` with this checkout's path, save it as
`~/Library/LaunchAgents/com.llmjury.monthly-refresh.plist`, and load it with
`launchctl bootstrap gui/$(id -u)` and that path.
If the preferred configured model does not fit but another configured panel member does,
the guarded fallback selects that admitted member. Warning-level memory pressure still
refuses every local allocation.

`--frontier-k 1` sends one generation to each frontier tier while retaining local
best-of-4 sampling. Codex CLI frontiers default to one candidate even without this
option, including Codex rescues in mixed-provider ladders. The budget follows the
provider selected for each model; other CLI frontiers and Python callers retain
their existing sampling defaults. An explicit `--frontier-k` applies to all tiers.
If the first frontier candidate fails, inspect the verifier failure
before increasing that budget. `--jobs 2` limits in-flight generation requests; it
does not change the running Ollama server's decode-slot setting.
Jury requests set `keep_alive` to 30 seconds so an idle completed solve does not
retain its model for the server's default five minutes. Other clients keep their
own retention settings. Python callers can supply `OllamaBackend(keep_alive="90s")`
when repeated admitted runs justify a longer warm interval.

The Codex skill also routes bounded semantic judgments to an available JEV tool.
Send a compact evidence excerpt and rubric, batch independent questions about the
same state, and review uncertain probabilities. JEV supplies advisory decisions;
code decides memory admission, permissions, and test verdicts. LLM-Jury generates
only code units with a reliable oracle. Keep repository writing and final review
with Codex, and avoid sending the full conversation to either tool.

## How it works

Three small models you can run for free on a laptop, plus a verifier, match or beat a frontier
model on verifiable work. The engine is a tiered pipeline that *gates fusion on the verifier*:

```
task + verifier
  → GENERATE   sample candidates across a cross-lineage small-model council
  → VERIFY     run the verifier on each (code = run the tests)
  → SELECT     return the one that provably passes
  → ESCALATE   one model first → add the council only when nothing passes
               → (optional) ordered frontier models only when earlier tiers fail
```

That tiered escalation is what keeps it laptop-friendly *and* lets it reach frontier-class
accuracy: the common case runs **one** model fast, hard problems load the full local council, and —
if you opt in with `--frontier` — the small hard minority the council can't verify escalates to a
cloud model or ordered ladder. You pay for cloud inference only on the problems that need it, and
each later model runs only when the earlier one still cannot produce a verified answer.

**The rule LLM-Jury is built on:** combining models helps *exactly when you can check the answer
cheaply and independently.* Code has a real oracle (run the tests), so the council wins. Tasks
with no oracle (open-ended reasoning) collapse to voting, where a council *hurts* — so there,
LLM-Jury uses the single best model. The verifier, not the model count, is what decides.

## Benchmarks

Full numbers behind the headline — the measured head-to-head on all 45 hard LiveCodeBench
problems, judged by the same oracle ([methodology + caveats](BENCHMARKS.md)):

| | Accuracy (n=45) | 95% CI | Cost | Local | Verified |
|---|---|---|---|---|---|
| **LLM-Jury hybrid** (council + 1 frontier escalation) | **44/45 (97.8%)** | [88%, 99.6%] | **$0.49** | ◐ | ✓ |
| OpenRouter Fusion (cloud) | 41/45 (91.1%) | [79%, 97%] | $18.31 | ✗ | ✗ |
| **LLM-Jury council** (small open council, local) | 34/45 (75.6%) | [61%, 86%] | **$0.031** · free local | ✓ | ✓ |

Stated honestly: the **cost** gap is measured and decisive; the **accuracy** edge (+3 problems, 0
losses) is a clean sweep on the sample but **not statistically significant** (McNemar p = 0.25 at
n=45) — so read it as parity-or-better, not a proven win. And we *gave Fusion a token-budget
advantage* on 5 problems it first truncated, which only helped it. "Correct" here means "passes the
public sample tests," and the escalated ~25% do leave the device. Full caveats — confidence
intervals, the public-test oracle, the fairness disclosure — are in [BENCHMARKS.md](BENCHMARKS.md).

The table reports the historical benchmark configuration: local council followed by a pinned
DeepSeek V4 Pro best-of-4 escalation. The `--frontier open` Flash → Pro ladder is designed
to reduce the cost of the unresolved tail without weakening acceptance, but it should not be
read as a separately measured benchmark result until that exact policy is reproduced.

## Backends

- **Ollama (local, free, private)** — `--backend ollama`. Pull the council first:
  ```bash
  ollama pull gemma3:12b && ollama pull llama3.1:8b
  ```
  The default local council uses Gemma 3 12B and Llama 3.1 8B. On this 36 GiB
  host, the former three-model panel also loaded Phi-4 Mini and projected 26.5 GiB
  once each runner's prompt cache was counted. The 23.4 GiB residency budget
  refused that panel before it could run. The two-model panel projects 21.0 GiB
  at 8,192 context tokens and two Ollama slots. Use `--models` to add Phi-4 Mini
  on a host with enough headroom. The published three-lineage cloud benchmark
  remains available through the explicit OpenRouter backend.

  The default **requires `OLLAMA_NUM_PARALLEL=2`**. KV cache is charged
  `num_ctx x slots`, so parallelism multiplies memory for every model on the server:

  | slots | two-model projection | 36 GiB host budget |
  |-------|----------------------|--------------------|
  | 2     | 21.0 GiB             | 23.4 GiB; admitted |
  | 4     | 23.6 GiB             | 23.4 GiB; refused  |

  Set it on the server and tell the client, then restart Ollama:
  ```bash
  # server: launchd plist / systemd unit
  OLLAMA_NUM_PARALLEL=2
  # client: or the preflight assumes 4 and over-refuses panels that would fit
  export LLMJURY_OLLAMA_PARALLEL=2
  ```
  At four slots, the preflight refuses the two-model panel before loading it.
  Select a smaller model, such as `--models phi4-mini:3.8b`, when tuning the server
  is not practical. The same preflight checks every explicit panel.

  Pass any Ollama completion tag through `--models`, including Qwen, custom
  Modelfiles, and fine-tunes. LLM-Jury disables model thinking by default so the
  generation budget produces verifier-ready code. Add `--think` when you want an
  Ollama model to spend part of that budget on reasoning. The cache keeps thinking
  and non-thinking runs separate.
- **OpenRouter (cloud)** — `--backend openrouter` (default). Set `OPENROUTER_API_KEY`.
- **Codex CLI (authenticated OpenAI provider)** — `--backend codex`, or use
  `--frontier-backend codex` after a local council. It runs ephemeral, read-only
  `codex exec` sessions and reuses the existing Codex login. The default model for
  this checkout is `gpt-5.6-sol`; set `LLMJURY_CODEX_MODEL` to change that default,
  or override it per invocation with `--models` or `--frontier`.
  Candidate-generation sessions disable Codex's shell tools as an additional guard
  against reading unrelated host files.
  Jury calls default to low reasoning effort because the independent verifier supplies
  the acceptance gate; Python callers can override `CodexBackend(reasoning_effort=...)`.
- **Claude Code CLI (authenticated Anthropic provider)** — serves the Claude rungs of
  `--frontier auto`, `opus` and `fable`. It removes the parent-session nesting marker,
  starts in a temporary directory with safe mode, disables tools and permission prompts,
  and keeps session persistence off. Set `LLMJURY_CLAUDE_MODEL` to change the default
  from `opus`.
  The Claude desktop app sets `CLAUDE_CONFIG_DIR` for its sessions, and that directory
  can hold no login of its own. When the child `claude` answers "Not logged in", the
  backend prints one line naming the directory and retries with the default
  `~/.claude` login for that call and the rest of the run. A call that still fails
  prints the CLI's own reason, taken from stdout when stderr is empty.

The frontier provider is explicit. `--frontier-backend openrouter` accepts OpenRouter
slugs and requires `OPENROUTER_API_KEY`; `--frontier-backend codex` accepts a model
available to the installed Codex CLI and uses Codex authentication. OpenRouter is not
coupled to Anthropic: any compatible OpenRouter model slug can be used.

Foundation models run on their own lab's authenticated CLI, never through OpenRouter.
`--frontier auto`, `opus` and `fable` resolve to CLI rungs and ignore
`--frontier-backend`: `auto` tries the calling host's CLI first (Claude inside Claude
Code, Codex everywhere else), then the other lab's, skipping any CLI that isn't
installed. Every candidate still has to pass the same verifier. `--frontier open` is
the one named OpenRouter ladder; it stays invalid with `--frontier-backend codex`
because Codex cannot serve OpenRouter slugs.

The completion cache stores generated candidates, not transport failures. Empty results
from timeouts, account errors, and unavailable routes are retried on the next run. This
also repairs empty cache entries written by older releases without deleting valid cached
generations.

### Fitting the council in RAM

A local council loads every panelist at once, and Ollama caps residency by model
**count** (`OLLAMA_MAX_LOADED_MODELS`, default 3 on a single-GPU host), never by bytes.
Three models is exactly a default panel, so nothing in the stack knows the aggregate.

That matters because an over-large panel does not fail cleanly. Metal allocations are
wired and cannot be paged out, so the host compresses and swaps everything else until
the kernel watchdog is starved and panics. On 2026-07-31 that took a 36 GB Mac down
twice before the cause was found: the previous default panel measured **34 GB**
resident.

Two rules of thumb, both measured with `ollama ps`:

- Resident size is roughly **double** the on-disk size.
- The KV cache is charged per **total** cells, meaning `num_ctx × OLLAMA_NUM_PARALLEL`.
  A 3.4 GB model pinned to a 64k-context tag costs 7.5 GB resident, not 3.4 GB. This is
  the trap: raising `OLLAMA_NUM_PARALLEL` for throughput multiplies KV for every model
  on the server.

`llmjury solve --backend ollama` therefore preflights the panel against physical RAM and
**refuses** to start a run that would over-commit the host:

```
$ llmjury solve --backend ollama --models phi4,gemma3:12b,llama3.1:8b ...
[llmjury] panel needs ~35.6 GB resident, budget is 25.2 GB
  phi4                     ~ 14.0 GB
  gemma3:12b               ~ 12.8 GB
  llama3.1:8b              ~  8.8 GB
error: this panel would over-commit the host, which can hang or panic it.
hint: use a smaller panel, e.g. --models llama3.1:8b,gemma3:12b; lower --num-ctx;
      set OLLAMA_NUM_PARALLEL=1 (KV is charged num_ctx x slots)
```

The same preflight also refuses a local panel while an **iOS Simulator is booted**.
The CoreSimulator stack is hundreds of XPC services whose resident cost (17.6 GB
measured across 282 processes on the 36 GB reference host) appears in none of the
numbers this module can model, and a council loaded on top of it is precisely the
co-residency that panics a machine. The refusal names the stack's measured size and
the ways out: `xcrun simctl shutdown all` (a simulator reboots in seconds), a cloud
backend, or the explicit `LLMJURY_ALLOW_SIMULATOR=1` escape hatch for hosts with the
RAM to hold both. Detection fails open — a host without `pgrep` never starts
refusing panels — and non-macOS hosts skip the probe entirely.

A refusal is not the end of the run. It says the *panel* cannot load here, which says
nothing about the frontier ladder — that runs on a remote provider and costs this host
no memory. So when `--frontier` is set, a refusal **skips the local council and
escalates straight to the ladder** instead of killing a run that still has a safe path
to a verified answer:

```
[llmjury] an iOS Simulator is booted (holding ~18.7 GB); a local panel cannot co-reside …
[llmjury] skipping the local council; escalating straight to deepseek/deepseek-v4-flash
          -> deepseek/deepseek-v4-pro -> anthropic/claude-opus-5 on openrouter
          (remote, needs no memory on this host)
# llmjury: VERIFIED  [stage=frontier, model=deepseek/deepseek-v4-flash, attempts=1]
```

Without a `--frontier` ladder there is nothing to escalate to, so the run still stops —
and the error now points at `--frontier auto` as the way through.

#### Qwen 27B takes local compute priority

The Qwen launcher gives `qwen3.8:27b-obliterated` exclusive compute when a local Qwen,
Claude, or Codex session selects it directly. The launcher preempts a cooperating local council or diff
reviewer that holds the shared compute lock, then runs its normal pressure and RAM guards.
It refuses to force-stop another Qwen or Ollama process. the retired relay
publishes circuit-breaker state to
the retired failover state file and writes short ownership leases under
`~/.cache/llmjury/compute-leases/` before local inference begins. LLM-Jury also checks
Ollama's `/api/ps` output as a residency backstop.

```
error: llm-jury is standing down; exclusive 27B compute is active.
owner: qwen owns qwen3.8:27b-obliterated
The local council and every frontier provider, including OpenRouter, remain disabled until the 27B route releases the host.
```

This gate stops local and remote jury generation before backend construction or local-lock
acquisition, including runs with an explicit Codex or OpenRouter frontier. LLM-Jury rechecks
ownership after acquiring the local lock. Wait until the 27B session releases its lease and
Ollama no longer reports the model resident before rerunning the jury. Ordinary memory
pressure can still skip local inference and use an explicitly configured remote frontier.
The lease closes the gap before Ollama reports the model as resident. An
expired lease or one from a dead router process is ignored. Missing or unreadable state
fails open. Point the probes elsewhere with `(removed legacy state setting)` and
`LLMJURY_COMPUTE_LEASE_DIR` when testing an isolated router.

One wrinkle worth setting up: a launchd or systemd unit exports `OLLAMA_NUM_PARALLEL`
into the *server* process, not into the client, so the preflight cannot read it and
assumes Ollama's default of 4. Export `LLMJURY_OLLAMA_PARALLEL` to match your server and
the estimate stops being pessimistic:

```bash
export LLMJURY_OLLAMA_PARALLEL=2      # match OLLAMA_NUM_PARALLEL on the server
```

On macOS, the earlier full-panel diagnostic remains optional; `--mem-check refuse`
enables it and `--mem-check off` skips it. Scheduled solves check each selected
model against aggregate reservations before generation on every host. This
separate mandatory check prevents two jobs from each assuming the same free RAM.
It retains the physical ceiling, desktop reserve, pressure checks, and exclusive
ownership holds described above. macOS and Ollama still manage model residency.

The shipped panel is sized to fit a 36 GB host at ~19 GB and stays cross-lineage
(Meta / Microsoft / IBM). Panel strength matters less here than it would in a voting
council, because LLM-Jury verifies rather than votes: weaker panelists escalate to the
frontier ladder more often instead of returning worse answers. On a larger host, pass a
stronger panel through `--models`.

### Spend ledger

Completed local Ollama council calls also append native `prompt_eval_count` and
`eval_count` token counts to this ledger with `backend: "ollama"` and
`cost_usd: 0.0`. The ledger contains no prompt or candidate text. Missing or
unfinished usage is not recorded as a zero-cost call. Cache hits do not issue a
provider request and do not append a second receipt. This enables the weekly
Codex-only token-volume comparison; older local calls have no recoverable token
receipt and remain excluded. Hardware and electricity costs are separate.
Metered receipts retain native cached-token counts when supplied and mark
missing provider cost as unavailable, so a consumer cannot confuse it with free
inference.

Every metered OpenRouter call appends one line to `~/.llmjury/spend.jsonl`
(override with `LLMJURY_SPEND_LEDGER`):

```json
{"ts": "2026-09-11T12:40:00+00:00", "backend": "openrouter",
 "model": "deepseek/deepseek-v4-flash", "prompt_tokens": 100,
 "completion_tokens": 20, "cost_usd": 0.0025}
```

`cost_usd` is the charge OpenRouter reports for that call — requests are sent with
`usage: {include: true}` — not a local price table that goes stale the next time a
model is repriced.

**Subscription-served escalations are recorded too, as spend that did not happen.**
`--frontier-backend codex` (and the Claude CLI backend) authenticate from their own CLI
session, so the call is covered by a subscription already paid for and no metered request
is made. Nothing reached this ledger, and a report reading it saw OpenRouter usage of
zero — true, but indistinguishable from "the frontier ladder never ran" when what
actually happened is "it ran for free". Those rows carry `billing: "subscription"`,
`cost_usd: 0.0`, and an `avoided_usd` estimate of the OpenRouter charge that did not
occur:

```json
{"ts": "...", "backend": "codex", "model": "gpt-5.6-sol", "billing": "subscription",
 "prompt_tokens": 1000, "completion_tokens": 200, "cost_usd": 0.0,
 "avoided_usd": 0.00072, "estimated": true}
```

`estimated: true` is not decoration. The CLI returns text, not token counts, so tokens
are inferred from characters at four per token, and the rate is deepseek-v4-pro's —
the ladder's middle rung. The cheaper first rung and the far dearer Anthropic rung
bracket it, so the figure deliberately under-claims rather than flatters. Override with
`LLMJURY_AVOIDED_INPUT_PER_MTOK` / `LLMJURY_AVOIDED_OUTPUT_PER_MTOK`. Filter on
`billing` to keep measured spend and avoided spend apart; never add them together.

This exists because llm-jury's frontier ladder spends real money in its own process,
so none of it shows up in a Claude or Codex transcript and a usage report reading
those transcripts cannot see it. The consumer (weekly model-economics
report) reads this file rather than `OPENROUTER_API_KEY`: one system should not hold
another's credential, and an account-wide total could not be attributed to a client
anyway.

Recording is best-effort and never raises. A billing side-effect that can fail the
solve it was measuring is worse than no ledger, so a ledger that cannot be written is
silently skipped. A call that never returned a response is never recorded — it was
never billed, and counting it would overstate spend. The file is append-only and
nothing rotates it; delete it when it gets large.

### Caching

Generations are cached in `~/.llmjury/cache.jsonl`, keyed on backend, model,
temperature, `max_tokens`, sample index, and the prompt. Re-running the same solve is
therefore free and near-instant: it replays stored samples and never calls the provider.
The verifier still executes every time, so a cached run reports exactly like a fresh
one — convenient for iterating on a verifier, and easy to mistake for a live test.

To confirm a run actually reached the provider, compare `wc -l` on the cache before and
after; zero new lines means nothing was generated. To force a cold run, move the cache
aside and restore it afterwards.

`--frontier auto` is the recommended local-first policy. It keeps the cross-lineage
Ollama council first, then escalates to the foundation models through their labs'
authenticated CLIs, which bill against the existing subscriptions and need no API key.
Each later rung runs only when every earlier candidate failed the same oracle.

| `--frontier` | Escalation order after the local council |
|---|---|
| `auto` in Claude Code | Claude CLI (`opus`) → Codex CLI (`gpt-5.6-sol`) |
| `auto` elsewhere | Codex CLI (`gpt-5.6-sol`) → Claude CLI (`opus`) |
| `opus` | Claude CLI, `opus` |
| `fable` | Claude CLI, `fable` |
| `open` | OpenRouter DeepSeek V4 Flash → V4 Pro (open-weight, needs `OPENROUTER_API_KEY`) |
| any other value | passed to `--frontier-backend` verbatim as a model slug |

`LLMJURY_CODEX_MODEL` and `LLMJURY_CLAUDE_MODEL` choose the `auto` models. Until
2026-10-26 `auto` was an OpenRouter ladder (Flash → Pro → `anthropic/claude-opus-5`)
with a host CLI as the last rescue. On this host OpenRouter is reserved for JEV, so
foundation models moved to their own CLIs and `LLMJURY_TOP_FRONTIER` was removed.

Reasoning models spend part of their token budget on private thinking before emitting
any code, and providers count those tokens against `max_tokens`. Since the frontier
tier runs only on the hard tail — where thinking is longest — it gets its own wider
budget (`frontier_max_tokens`, default `max(max_tokens, 8000)`) so a long deliberation
cannot truncate the answer.

OpenRouter requests have a 180-second socket timeout. A timeout ends that sample
without the prior silent retry loop, so one stalled provider request cannot hold a
frontier tier for up to 20 minutes. Set `LLMJURY_OPENROUTER_TIMEOUT` to a positive
number of seconds when a slower provider needs more room.

A diverse, cross-lineage panel (different labs → different mistakes) is the point. The defaults
are Phi-4 (Microsoft) + Gemma-3-12B (Google) + Llama-3.1-8B (Meta); swap your own in
`llmjury.panels` or by passing `panel=[...]` to `Engine`.

```bash
llmjury solve --task task.txt --tests tests.py --entry-point solve \
  --backend ollama --models qwen3:8b,qwen3.5:4b,gemma3:12b --best qwen3.5:4b
```

## Reproduce the benchmarks

```bash
llmjury reproduce humaneval            # bundled 25-problem slice
llmjury reproduce lcb --n 5            # quick check
llmjury reproduce lcb --backend ollama  # run it locally
llmjury reproduce lcb --backend ollama --num-ctx 4096   # tighter KV on a small host
```

It runs the council on a bundled benchmark slice and reports how many problems the single best
model solves versus what the diverse council adds on escalation — the "council adds coverage"
story, in one command. (The bundled slices are 25 problems each; the headline 97.6% / 75.6%
figures are the larger full runs from the write-up.)

The Ollama path pins `--num-ctx` (default 8192) and runs the same RAM preflight as `solve`.
Both matter: Ollama sizes KV as `num_ctx x OLLAMA_NUM_PARALLEL` **at load**, so inheriting a
server default of 32k inflates every panelist by 1.6-1.9x, and a benchmark sweep is the most
likely way to hold the whole council resident at once.

Historical measurement on a 36 GiB Mac with the former three-model panel at
`OLLAMA_NUM_PARALLEL=2`:

```
llmjury reproduce lcb --backend ollama       # former Gemma/Llama/Phi-mini panel
  single best model + verified best-of-4:   19/25 = 76.0%
  + diverse council (escalation):            +0  ->  19/25 = 76.0%
```

Two honest caveats. This is the 25-problem slice, not the 45-problem run behind the headline,
so 76.0% here and the published 75.6% are not the same measurement. And on this slice the
council added **nothing** over the best model alone: every pass came from `gemma3:12b` at the
`single` stage. Council escalation earns its keep on harder distributions than the bundled
slice — treat `+0` as a property of this sample, not a refutation of the method.

The current local panel contains Gemma and Llama. The historical result above does not
measure that pair. Check current memory admission before attempting a new benchmark.

## Status

`v0.1` — working engine, functional and stdin/stdout verifiers, auto-provisioned container
sandbox, Codex + Ollama + OpenRouter backends, verifier-gated frontier ladders,
bidirectional Claude/Codex orchestration, and `llmjury reproduce`. Next: more verifier
types and benchmark runs for adaptive routing policies.

### Contributing from an agent harness

If you drive this repo with a coding agent, keep its scaffolding out of your commits.
`.claude-harness/` and a generated `CLAUDE.md` are per-machine session state, not project
configuration — both are gitignored. `AGENTS.md` is the tracked, shared agent guidance;
put anything a contributor needs there instead. Prefer staging explicit paths over
`git add -A`, which sweeps this kind of local state into a PR.

### Internals

CLI subprocess execution is centralized in `llmjury/cliproc.py`: one `run_cli` helper
owns the run-with-timeout mechanics (injected runner, captured text output,
`TimeoutExpired`/`OSError` classification) for `CodexBackend`, `CodexDelegator`, and
`ClaudePlanner`, while each call site keeps its own command construction and error
messages.

## License

MIT © The AI Collective

### Memory preflight budget (2026-09-05)

`DEFAULT_MEM_FRACTION` is 0.65, down from 0.70, to match the budget Ollama now enforces on the
host. Metal reports a static 28.1 GiB to Ollama whatever the desktop is using; the launchd plist
sets `OLLAMA_GPU_OVERHEAD` to 4 GiB, so Ollama budgets 23.6 GiB. The preflight refuses the same runs
the server would evict, instead of approving a council Ollama then silently serialises. Override
per run with `LLMJURY_MEM_FRACTION`.

### Desktop pressure and host prompt caches

Ollama's `/api/ps` reports model/GPU allocations, not the full process footprint.
The llama-server runner also defaults to an 8 GiB host prompt cache. On a 36 GiB
Mac, the 27B runner reached a 26.4 GiB footprint while `/api/ps` reported 16.4 GiB;
the logs showed 7.3 GiB of saved prompts. One cache update took 51 seconds.

The preflight now reserves that cache bound per loaded/requested runner, refuses
unreadable memory probes, and checks current desktop headroom as well as the
static model budget. macOS warning/critical pressure blocks local work. On Linux
the guard uses `MemAvailable`. It preserves 4 GiB beyond current desktop needs.
On Macs, both environment and explicit fraction overrides cap at 0.65; lower limits
still apply. This prevents an older session's 0.91 override from raising the model
budget past 23.4 GiB on a 36 GiB host. Headroom, pressure, prompt-cache reserves, and
exclusive ownership still constrain admission below that ceiling.
An unknown or unlimited cache bound also refuses local admission.

On macOS, headroom comes from `vm_stat` free and inactive pages, using the
reported page size and capped by physical RAM minus wired/compressor pages.
The separate kernel warning/critical-pressure check still applies. Do not
convert `memory_pressure -Q`'s percentage into available bytes: during rollout
it reported 59% while wired and compressor allocations left less than 8 GiB
of the 36 GiB machine outside those allocations. Tests cover 4 KiB and 16 KiB
page sizes, missing counters, and the wired/compressor ceiling.

To reduce cache overhead, set `LLAMA_ARG_CACHE_RAM=1024` in the **Ollama server's**
environment. It limits saved prompt states to 1 GiB without shrinking the model
or its context window. An operator must restart Ollama at an idle point before
the new environment applies. Preserve a rollback copy of the service config;
do not restart retired services. Verify the runner log says `limits: 1024.000 MiB` before
setting `LLMJURY_PROMPT_CACHE_MIB=1024` in clients. Until then, clients reserve the
full default 8 GiB. A saved plist alone is not proof of the active limit.

Other local clients can share the read-only admission check:

```bash
llmjury preflight --models qwen3.5:4b --num-ctx 24576
```

It returns JSON and exits 0 only on admission, without inference or cloud calls. This is
an opt-in diagnostic; normal macOS solves do not run this byte-budget gate.
The check includes live-process leases and 27B residency. Exclusive
ownership blocks all jury providers; memory refusals can still use an explicitly
configured remote frontier. `solve --backend ollama` and `reproduce --backend ollama` hold a nonblocking process
lock at `~/.cache/llmjury/local-compute.lock`; cooperating background reviewers
hold the same lock through their check and inference. `LLMJURY_LOCAL_LOCK` can
override that path, but consumers must use the same value. Kernel locks disappear
on process exit. This coordinates participating clients, not arbitrary direct
Ollama calls, and does not preempt an inference if Qwen starts afterward.

Verification: `python tests/test_llmjury.py` and
`python tests/test_memory_pressure.py` run without model inference. Use the
preflight command when you want an explicit estimate; macOS and Ollama remain the
normal runtime authorities.

Run the full offline suite with `python -m pytest -q`. Synthetic panel tests use the
package's default memory fraction, so a desktop's `LLMJURY_MEM_FRACTION` override cannot
change their expected admission results. Both pytest and the standalone test runner keep
mock provider calls out of the real `~/.llmjury/spend.jsonl` ledger.

The spend ledger records successful metered calls and subscription generations. It does
not record local Ollama generations, cache hits, verifier verdicts, or skipped reviews.
Use a fresh task plus its result JSON to prove a live accepted candidate; provider-call
counts alone cannot establish local success rates or usage savings.

## Working in this repo

Python `>=3.9`, managed with **uv** (`uv.lock` committed). The package installs the
`llmjury` and `jury` console scripts. No Node toolchain.

The lock covers local development only. CI installs nothing and runs
`python tests/test_llmjury.py` and `python tests/test_memory_pressure.py` straight
against the stdlib on 3.9, 3.11 and 3.12, so a test that reaches for a dependency
passes here and fails there.

```bash
uv sync --locked
uv run pytest
uv run llmjury solve --task <f> --tests <f> --backend ollama --frontier auto
```

The development lock includes the package's pytest dependency across supported
Python versions. Run `uv lock --check` after changing dependencies to catch a
stale lock before syncing. `uv sync --locked` preserves the reviewed resolution.

`solve` requires a verifier (`--tests`, `--cases`, or `--entry-point`) and refuses to
answer without one — that constraint is the product, not a limitation to work around.

**Before changing the council, read `BENCHMARKS.md`.** Resident memory runs about 2x
on-disk and KV is charged `num_ctx x OLLAMA_NUM_PARALLEL`. The original panel measured
34 GB resident on a 36 GB Mac and panicked the kernel twice; the package now refuses a
panel that will not fit. Substitute within a lab, never swap labs — a test enforces the
cross-lineage shape. Agent instructions live in `CLAUDE.md`.

## CI

Pull requests and pushes to `main` run on Crow CI, a Woodpecker-based server on the src box (https://ci.os.shawn-reddy.com). `.woodpecker.yaml` runs the offline test suite on Python 3.9, 3.11 and 3.12 (as a non-root user, since llmjury refuses to run as root), then builds the wheel outside the workspace, installs it in a fresh virtualenv and checks `llmjury --version`. A green `ci/crow/...` status on the pull request's head commit is the merge check.

GitHub Actions no longer runs on pushes or pull requests, so each commit is built once. `.github/workflows/test.yml` holds the same tests and build and starts only by hand (`gh workflow run tests`), for when Crow is down.

## CI on Crow: one build per commit (2026-12-02)

Crow CI on the src box (https://ci.os.shawn-reddy.com) builds pull requests, manual
runs and pushes to the default branch. A push to any other branch no longer builds
on its own, because the pull request build already covers that commit. This halves
the builds per pull request and the GitHub API calls Crow makes for them.
