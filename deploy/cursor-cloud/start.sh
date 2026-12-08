#!/usr/bin/env bash
# Runs on every Cursor cloud agent boot. Install does not see dashboard secrets,
# and a build snapshot must not contain auth.json, so the ChatGPT login is
# written here. Do not run this on a Mac: it creates ~/.llmjury/cursor-cloud,
# which tells llm-jury to require CLAUDE_CODE_OAUTH_TOKEN.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "${HOME}/.llmjury" "${HOME}/.codex" "${HOME}/.local/lib/llmjury" "${HOME}/.local/bin"
touch "${HOME}/.llmjury/cursor-cloud"

# The booted checkout can be ahead of the snapshot's copy of the hook scripts.
install -m 644 "$root/deploy/peer-hooks/provider_review_hook.py" \
  "${HOME}/.local/lib/llmjury/provider_review_hook.py"
install -m 644 "$root/deploy/peer-hooks/peer_consult_mcp.py" \
  "${HOME}/.local/lib/llmjury/peer_consult_mcp.py"
install -m 755 "$root/deploy/cursor-cloud/consult-peer" \
  "${HOME}/.local/bin/llmjury-consult-peer"

export PYTHONPATH="${root}${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'from llmjury.subscription_auth import seed_codex_auth; raise SystemExit(seed_codex_auth())'

if [ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ]; then
  echo "llmjury-cloud: CLAUDE_CODE_OAUTH_TOKEN is not set. Generate it with \`claude setup-token\` and save it as a Cursor cloud secret. Do not set ANTHROPIC_API_KEY." >&2
else
  echo "llmjury-cloud: CLAUDE_CODE_OAUTH_TOKEN is set (value not printed)." >&2
fi

# JEV: each Cursor account's environment carries its own OpenRouter key. Install
# the launcher only for a key whose owner matches JEV_OPENROUTER_OWNER.
jev_state=0
python3 -m llmjury.cloud_jev check || jev_state=$?
if [ "$jev_state" -eq 0 ]; then
  install -m 755 "$root/deploy/cursor-cloud/jev-mcp" "${HOME}/.local/bin/jev-mcp"
else
  rm -f "${HOME}/.local/bin/jev-mcp"
fi

for name in ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN OPENAI_API_KEY; do
  if [ -n "${!name:-}" ]; then
    echo "llmjury-cloud: ${name} is set. llm-jury will not pass it to Claude or Codex on this cloud agent." >&2
  fi
done
