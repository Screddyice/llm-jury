#!/usr/bin/env bash
# Install the tools a Cursor cloud agent needs to consult Claude and Codex
# with the owner's subscription logins. Idempotent. No API keys.
#   bash deploy/cursor-cloud/install.sh
#   bash deploy/cursor-cloud/install.sh --copy-scripts-only
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
NODE_VERSION="${LLMJURY_NODE_VERSION:-22.23.4}"
# JEV runtime (optional). Any Node package that builds dist/jev.js with
# `npm ci && npm run build` and reads JEV_OPENROUTER_API_KEY works; see
# "Set up JEV" in the README. The default is Team Nebula's private build, so
# the environment's GitHub access must include it, or set your own repo.
JEV_REPO="${LLMJURY_JEV_REPO:-https://github.com/teamnebula-ai/mcp-tools.git}"
if [ -n "${LLMJURY_JEV_REPO:-}" ]; then
  JEV_REF="${LLMJURY_JEV_REF:-HEAD}"
else
  JEV_REF="${LLMJURY_JEV_REF:-199067985edd963aa9064be88ce104bce90657e7}"
fi

copy_peer_scripts() {
  local dest="${HOME}/.local/lib/llmjury"
  mkdir -p "$dest" "${HOME}/.local/bin"
  install -m 644 "$root/deploy/peer-hooks/provider_review_hook.py" "$dest/provider_review_hook.py"
  install -m 644 "$root/deploy/peer-hooks/peer_consult_mcp.py" "$dest/peer_consult_mcp.py"
  install -m 755 "$root/deploy/cursor-cloud/consult-peer" "${HOME}/.local/bin/llmjury-consult-peer"
}

link_tool() {
  local src="$1" name="$2"
  local user_bin="${HOME}/.local/bin/$name"
  mkdir -p "${HOME}/.local/bin"
  # The Claude installer already writes ~/.local/bin/claude. Replacing that
  # file with a symlink to itself deletes the binary.
  if [ "$src" != "$user_bin" ]; then
    ln -sfn "$src" "$user_bin"
  fi
  if [ -e "/usr/local/bin/$name" ] && [ "$(readlink -f "/usr/local/bin/$name" 2>/dev/null || true)" = "$(readlink -f "$src" 2>/dev/null || true)" ]; then
    return 0
  fi
  if [ -w /usr/local/bin ]; then
    ln -sfn "$src" "/usr/local/bin/$name"
  elif command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
    sudo ln -sfn "$src" "/usr/local/bin/$name"
  else
    echo "llmjury-cloud: could not link /usr/local/bin/$name. Use $user_bin." >&2
  fi
}

ensure_node() {
  export PATH="/usr/local/bin:${HOME}/.local/bin:${PATH}"
  if command -v npm >/dev/null 2>&1; then
    return 0
  fi
  echo "llmjury-cloud: installing Node.js ${NODE_VERSION} into /usr/local" >&2
  if ! command -v sudo >/dev/null 2>&1 || ! sudo -n true >/dev/null 2>&1; then
    echo "llmjury-cloud: npm is missing and passwordless sudo is unavailable." >&2
    exit 1
  fi
  curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.xz" \
    | sudo tar -xJ -C /usr/local --strip-components=1
  hash -r
  command -v npm >/dev/null 2>&1
}

ensure_claude() {
  export PATH="${HOME}/.local/bin:/usr/local/bin:${PATH}"
  if ! command -v claude >/dev/null 2>&1; then
    echo "llmjury-cloud: installing Claude Code from https://claude.ai/install.sh" >&2
    curl -fsSL https://claude.ai/install.sh | bash
    export PATH="${HOME}/.local/bin:${PATH}"
    hash -r
  fi
  local bin=""
  bin="$(command -v claude || true)"
  if [ -z "$bin" ] && [ -x "${HOME}/.local/bin/claude" ]; then
    bin="${HOME}/.local/bin/claude"
  fi
  if [ -z "$bin" ]; then
    echo "llmjury-cloud: the Claude Code installer did not produce a claude binary." >&2
    exit 1
  fi
  link_tool "$bin" claude
}

ensure_codex() {
  # Install under the user prefix. `sudo npm` drops nvm and other user PATHs,
  # and a login shell on the cloud image may not have a root-owned npm either.
  export PATH="${HOME}/.local/bin:/usr/local/bin:${PATH}"
  if ! command -v codex >/dev/null 2>&1; then
    if ! command -v npm >/dev/null 2>&1; then
      echo "llmjury-cloud: npm is not on PATH, so @openai/codex was not installed." >&2
      exit 1
    fi
    echo "llmjury-cloud: installing @openai/codex into ${HOME}/.local" >&2
    mkdir -p "${HOME}/.local/bin"
    npm install -g --prefix "${HOME}/.local" @openai/codex
    hash -r
  fi
  local bin=""
  bin="$(command -v codex || true)"
  if [ -z "$bin" ] && [ -x "${HOME}/.local/bin/codex" ]; then
    bin="${HOME}/.local/bin/codex"
  fi
  if [ -z "$bin" ]; then
    echo "llmjury-cloud: npm @openai/codex did not produce a codex binary." >&2
    exit 1
  fi
  link_tool "$bin" codex
}

ensure_jev() {
  # JEV is optional: without it the review hook keeps its fixed reviewer order.
  local releases="${HOME}/.local/share/jev/releases" dest
  if [ "${LLMJURY_JEV_REPO:-}" = "off" ]; then
    return 0
  fi
  dest="$releases/$(printf '%s@%s' "$JEV_REPO" "$JEV_REF" | cksum | cut -d' ' -f1)"
  if [ -f "$dest/dist/jev.js" ] && [ -f "$dest/node-path" ]; then
    ln -sfn "$dest" "${HOME}/.local/share/jev/current"
    return 0
  fi
  echo "llmjury-cloud: building JEV from ${JEV_REPO}@${JEV_REF}" >&2
  local tmp
  tmp="$(mktemp -d)"
  if ! git clone -q "$JEV_REPO" "$tmp/mcp-tools" \
      || ! git -C "$tmp/mcp-tools" checkout -q "$JEV_REF" \
      || ! (cd "$tmp/mcp-tools" && npm ci --no-audit --no-fund && npm run build); then
    echo "llmjury-cloud: could not build JEV from ${JEV_REPO} (check this environment's access to it, or set LLMJURY_JEV_REPO=off). JEV stays off." >&2
    rm -rf "$tmp"
    return 0
  fi
  mkdir -p "$releases"
  rm -rf "$dest"
  mv "$tmp/mcp-tools" "$dest"
  rm -rf "$tmp"
  command -v node >"$dest/node-path"
  ln -sfn "$dest" "${HOME}/.local/share/jev/current"
}

install_package() {
  echo "llmjury-cloud: installing llm-jury-verify for ${USER:-the current user}" >&2
  if ! python3 -m pip install --user "$root"; then
    python3 -m pip install --user --break-system-packages "$root"
  fi
}

main() {
  if [ "${1:-}" = "--copy-scripts-only" ]; then
    copy_peer_scripts
    return 0
  fi
  ensure_node
  ensure_claude
  ensure_codex
  install_package
  ensure_jev
  copy_peer_scripts
  if [ -w /usr/local/bin ]; then
    ln -sfn "${HOME}/.local/bin/llmjury-consult-peer" /usr/local/bin/llmjury-consult-peer
  elif command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
    sudo ln -sfn "${HOME}/.local/bin/llmjury-consult-peer" /usr/local/bin/llmjury-consult-peer
  fi
  echo "llmjury-cloud: install complete" >&2
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
