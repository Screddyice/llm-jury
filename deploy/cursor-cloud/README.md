# Cursor cloud agents: Claude and Codex on subscription logins

Cursor cloud agents can ask Claude and Codex the same way a Mac session does:
`consult_peer`, the first-edit hook, and the end-of-turn hook. Both CLIs use the
owner's existing plan. This setup does not use `ANTHROPIC_API_KEY` or
`OPENAI_API_KEY`. If either variable is present, cloud runs strip it before
starting the CLI, because Claude Code prefers an API key over
`CLAUDE_CODE_OAUTH_TOKEN`.

The Mac installer (`deploy/peer-hooks/install.py`) is unchanged. It still
registers hooks under `~/.cursor`, `~/.claude`, and `~/.codex`. Shawn updates
that workstation install separately. Do not run `start.sh` on a Mac. It creates
`~/.llmjury/cursor-cloud`, and while that file exists llm-jury requires
`CLAUDE_CODE_OAUTH_TOKEN`. Delete the file to restore workstation behavior, or
set `LLMJURY_CURSOR_CLOUD=0`.

This environment, as of the change, is dashboard-managed: its saved
configuration does not point at a file in the repo (`environmentJsonPath` is
empty). Committing `.cursor/environment.json` does not by itself change that
saved configuration. Hosted cloud agents also do not load `~/.cursor/mcp.json`.
[Cloud agent MCP](https://cursor.com/docs/cloud-agent/capabilities) is added at
[cursor.com/agents](https://cursor.com/agents). [MCP configuration](https://cursor.com/docs/mcp)
says hosted cloud agents use those dashboard servers.

## What the repo configures

| Piece | Where | When it runs |
| --- | --- | --- |
| Tool install | `.cursor/environment.json` `install` → `deploy/cursor-cloud/install.sh` | Once per environment build |
| Logins | `start` → `deploy/cursor-cloud/start.sh` | Every agent boot. Secrets are not written during install, so they are not baked into the snapshot |
| First edit | `.cursor/hooks.json` `postToolUse` → `.cursor/hooks/peer-after-edit` | Cloud agents load project hooks. If `~/.cursor/hooks.json` already contains the peer scripts, the project hook exits 0 |
| End of turn | `.cursor/hooks.json` `stop` → `.cursor/hooks/peer-stop` | Same skip rule |
| `consult_peer` | Dashboard stdio server, command `/usr/local/bin/llmjury-consult-peer` | The install script links this at `/usr/local/bin` and `~/.local/bin` |

`install.sh` installs the Claude Code CLI from `https://claude.ai/install.sh`,
the Codex CLI from npm `@openai/codex`, the `llm-jury-verify` package for the
VM user, and copies the peer scripts to `~/.local/lib/llmjury/`. Binaries are
linked into `/usr/local/bin` because cloud `install` and `start` are login
shells that do not source `~/.bashrc`.

If the scripts or the package are missing, the project hooks print a warning
and exit 0. A missing login does the same: the CLI is not started, and stderr
names the secret to set.

Codex refreshes `~/.codex/auth.json` and rotates the refresh token. Two cloud
agents that share one secret invalidate each other. A lock in the VM serializes
Codex processes on that VM only. Run one cloud agent at a time. `start.sh`
will not overwrite an `auth.json` whose refresh token already differs from
`CODEX_AUTH_JSON`; it tells you to copy the file back into the secret.
`codex login status` can report "Logged in" after the refresh token is dead, so
a failed `codex exec` is what prints the reseed line. Do not run `codex login`
over a working file to "check" it: current Codex builds clear `auth.json`
before the new login succeeds.

## 1. Point the environment at this file

Open the environment
[abebcd5a-e568-11f1-8a40-564e3474c41f](https://cursor.com/dashboard/cloud-agents/environments/e/abebcd5a-e568-11f1-8a40-564e3474c41f)
and set its environment.json location to `.cursor/environment.json` in
`Screddyice/llm-jury`. Cursor reads that file only when the location points at
it. A new single-repo environment created after this file is on the default
branch can pick it up automatically; this existing environment will not.

Then run a build from the default branch after this change is merged. Agents
boot from the last successful build. Until that build exists, `install.sh` has
not run on the snapshot.

The environment user in the file is `ubuntu`, which the default image already
has.

## 2. Claude subscription token

On a machine where Claude Code is already logged in with the Claude plan (Pro,
Max, Team, or Enterprise):

```bash
claude setup-token
```

The command prints a one-year token and does not save it. In the environment's
Secrets page, add:

| Name | Value |
| --- | --- |
| `CLAUDE_CODE_OAUTH_TOKEN` | the token from `claude setup-token` |

Do not also set `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN`. Claude Code would
use those instead of the subscription token.

Cloud code passes `CLAUDE_CODE_OAUTH_TOKEN` through to every `claude`
subprocess (`ClaudeBackend`, `ClaudeDelegator`, `ClaudePlanner`, and the peer
hooks). If the cloud marker is set and the token is missing, those calls stop
before starting `claude` and print the secret name.

## 3. Codex subscription login

On a machine where `codex login` already succeeded with the ChatGPT plan, and
while no cloud agent is using that same login:

```bash
python3 -c 'import pathlib; print(pathlib.Path.home().joinpath(".codex/auth.json").read_text())'
```

Confirm the JSON has `"auth_mode": "chatgpt"` and a non-empty
`tokens.refresh_token`. Add that entire file as one secret:

| Name | Value |
| --- | --- |
| `CODEX_AUTH_JSON` | the full contents of `~/.codex/auth.json` |

`start.sh` writes it to `~/.codex/auth.json` with mode 600. It does not print
the secret. Treat the value like a password. Do not commit it, and do not set
`OPENAI_API_KEY`.

When the login is missing, stale, or rejected, stderr includes:

```text
Reseed the Cursor cloud secret CODEX_AUTH_JSON from a fresh ~/.codex/auth.json
```

After any agent refreshes the token, copy that VM's `~/.codex/auth.json` back
into the secret before the next boot. The next VM starts from the secret, not
from the previous VM's disk.

### Device-code fallback

If you cannot copy `auth.json`, open a terminal on the cloud VM and run:

```bash
codex login --device-auth
```

Finish the code at the URL it prints, using the ChatGPT account that owns the
plan. That writes `~/.codex/auth.json` on this VM only. The next new VM does
not have it until you save the file as `CODEX_AUTH_JSON`. A failed `codex login`
can delete the current `auth.json` before the new login finishes, so prefer
reseeding the secret from a machine that is already logged in.

## 4. Allow the peer to see this repository

Hooks and `consult_peer` send nothing until
`~/.config/llmjury/peer-review.json` lists the GitHub owner. On the VM, or in
a snippet you are willing to recreate after each fresh disk:

```bash
mkdir -p ~/.config/llmjury
cat > ~/.config/llmjury/peer-review.json <<'EOF'
{
  "owners": ["Screddyice"]
}
EOF
```

`start.sh` does not write this file. An empty or missing `owners` list makes
every review a no-op, which is the same rule as on the Mac.

## 5. Add the `consult_peer` MCP server

Hosted cloud agents do not read `.cursor/mcp.json` or `~/.cursor/mcp.json`.
Add a personal stdio server from the MCP dropdown at
[cursor.com/agents](https://cursor.com/agents):

| Field | Value |
| --- | --- |
| Name | `peer-consult` |
| Type | command / stdio |
| Command | `/usr/local/bin/llmjury-consult-peer` |
| Args | *(none)* |
| Env | *(none; the process inherits `CLAUDE_CODE_OAUTH_TOKEN`)* |

The command is installed by `install.sh`. It runs
`python3 ~/.local/lib/llmjury/peer_consult_mcp.py serve cursor`.

If the environment's MCP allowlist is non-empty, add this command (or
`python3`) to it. An empty allowlist inherits the team policy. Do not turn on
"disable all MCP servers" for this environment.

There is no project `.cursor/mcp.json` in this repo. The Mac installer already
writes `~/.cursor/mcp.json`, and a second project file would register
`consult_peer` twice in the desktop app.

## 6. Smoke test

Use a new agent booted after the build, with both secrets saved and
`peer-review.json` in place. This calls the live CLIs and spends subscription
quota. It does not use an API key.

```bash
python3 -c 'import os; assert os.environ.get("CLAUDE_CODE_OAUTH_TOKEN","").strip(); print("CLAUDE_CODE_OAUTH_TOKEN: set")'
python3 -c 'import json,pathlib; p=pathlib.Path.home()/".codex"/"auth.json"; d=json.loads(p.read_text()); assert d.get("auth_mode")=="chatgpt" and d.get("tokens",{}).get("refresh_token"); print("codex auth_mode: chatgpt", "mode", oct(p.stat().st_mode & 0o777))'

# Peer answer. repo_path must be an absolute path inside an allowed owner.
python3 - <<'PY'
import json, os, subprocess, sys
root = os.getcwd()
messages = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2024-11-05", "capabilities": {},
        "clientInfo": {"name": "smoke", "version": "0"}}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": "consult_peer",
        "arguments": {"repo_path": root, "question": "Reply with the single word pong.", "context": ""}}},
]
proc = subprocess.run(
    [sys.executable, os.path.expanduser("~/.local/lib/llmjury/peer_consult_mcp.py"), "serve", "cursor"],
    input="".join(json.dumps(m) + "\n" for m in messages),
    text=True, capture_output=True, timeout=180)
print(proc.stderr)
print(proc.stdout)
assert proc.returncode == 0
reply = [json.loads(line) for line in proc.stdout.splitlines() if '"id": 2' in line or '"id":2' in line]
assert reply and reply[-1]["result"]["isError"] is False, reply
body = json.loads(reply[-1]["result"]["content"][0]["text"])
assert body.get("peer") in ("Claude", "Codex", "Devin")
print("peer:", body["peer"])
PY

python3 -c 'import json,os; rows=[json.loads(l) for l in open(os.path.expanduser("~/.llmjury/spend.jsonl")) if l.strip()]; assert any(r.get("billing")=="subscription" and r.get("backend") in ("claude","codex") for r in rows); print("spend ledger: subscription")'
```

A peer answer from `consult_peer` appends that ledger row. `cost_usd` is 0
because the subscription already paid for the call.

## 7. JEV for this Cursor account (optional)

JEV decides which peer reviews a turn. Without it the hook uses its fixed
order, so this step is optional. Each Cursor account gets its own JEV key, so
JEV spend lands on that account's OpenRouter bill:

| Cursor account | `JEV_OPENROUTER_API_KEY` comes from | `JEV_ACCOUNT` |
| --- | --- | --- |
| Personal | the personal key in `~/.config/jev/runtime.env` on the owner's Mac | `personal` |
| Team Nebula admin | the Team Nebula JEV secret in Secret Manager (the one `jev-mcp-admin` reads) | `teamnebula` |

In that account's environment, add:

| Name | Kind | Value |
| --- | --- | --- |
| `JEV_OPENROUTER_API_KEY` | secret | the inference key for this account |
| `JEV_OPENROUTER_OWNER` | variable | the `creator_user_id` OpenRouter reports for that key |
| `JEV_OPENROUTER_WORKSPACE` | variable, optional | its `workspace_id` |
| `JEV_ACCOUNT` | variable | `personal` or `teamnebula`, used in messages |

Read the owner and workspace without printing the key:

```bash
curl -s https://openrouter.ai/api/v1/key -H "Authorization: Bearer $KEY" \
  | python3 -c 'import json,sys; d=json.load(sys.stdin)["data"]; print(d["creator_user_id"], d["workspace_id"])'
```

New to JEV? Do "Set up JEV" in the main README first: the OpenRouter account,
the key and the server contract.

`install.sh` builds the JEV server from `LLMJURY_JEV_REPO` at `LLMJURY_JEV_REF`.
Left unset, it builds Team Nebula's private `teamnebula-ai/mcp-tools` at the
commit the Mac runs, so the environment's GitHub access has to include that
repo. If the build fails, it prints a warning and JEV stays off.
`LLMJURY_JEV_REPO=off` skips it. On every boot `start.sh` runs `python3 -m llmjury.cloud_jev check`.
It asks OpenRouter who owns the key and installs `~/.local/bin/jev-mcp` only
when the owner (and workspace, when set) match. A missing owner, a management
key, the other account's key, or an OpenRouter error leaves JEV off and says
why in the boot log. The key is never printed.

## What is not automatic

- Saving the two secrets, and reseeding `CODEX_AUTH_JSON` after a refresh.
- Setting the environment.json location and running a build.
- Adding the MCP server in the dashboard.
- Writing `peer-review.json`.
- Updating the Mac `~/.cursor`, `~/.claude`, and `~/.codex` registrations.
