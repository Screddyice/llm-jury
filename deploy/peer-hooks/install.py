"""Register the on-request peer consultation server on this machine.

Run with the Python that has llm-jury-verify installed:

    python deploy/peer-hooks/install.py [--dry-run]

It copies the two peer scripts to ~/.local/lib/llmjury/ and adds or refreshes the
peer-consult MCP server for Claude Code, Cursor and Codex. Peers are asked only when the
person asks (the /consult skill), so it registers no hooks, and it removes the first-edit
and end-of-turn review hooks that earlier versions registered. Other hooks and servers are
left alone, a file is backed up before it changes, and a second run changes nothing.
"""

import argparse
import copy
import json
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
SCRIPTS = ("provider_review_hook.py", "peer_consult_mcp.py")
OURS = ("provider_review_hook.py", "peer_consult_mcp.py", "review-hook --host")


def claude_dirs(home):
    """~/.claude plus the Claude profile named in peer-review.json, if any."""
    dirs = [home / ".claude"]
    try:
        config = json.loads((home / ".config" / "llmjury" / "peer-review.json").read_text())
        extra = Path(config.get("claudeConfigDir", "")).expanduser()
        if str(extra) not in ("", ".") and extra.is_dir() and extra not in dirs:
            dirs.append(extra)
    except (OSError, ValueError, AttributeError):
        pass
    return dirs


class Writer:
    def __init__(self, dry_run):
        self.dry_run, self.changed = dry_run, []
        self.stamp = time.strftime("%Y%m%d-%H%M%S")

    def write(self, path, text):
        old = path.read_text() if path.exists() else None
        if old == text:
            return
        self.changed.append(path)
        if self.dry_run:
            return
        if old is not None:
            path.with_name(f"{path.name}.bak-{self.stamp}-peer").write_text(old)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def json(self, path, update):
        """Apply update; leave the file untouched when its parsed content would not change."""
        data = json.loads(path.read_text()) if path.exists() else {}
        before = copy.deepcopy(data)
        update(data)
        if path.exists() and data == before:
            return
        self.write(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def is_ours(hook):
    """Grok keeps the script in args; the other agents put it in command."""
    words = [hook.get("command", ""), *hook.get("args", [])]
    return any(marker in str(word) for word in words for marker in OURS)


def remove_hooks(data, keep_positions=False):
    """Drop our automatic review hooks, in the nested (Claude, Codex, Grok) or flat (Cursor) layout.

    keep_positions leaves an empty group where one of ours sat before other hooks: Codex
    trusts each hook by its position, so closing the gap would untrust the ones after it.
    """
    hooks = data.get("hooks", {})
    for event, current in list(hooks.items()):
        entries = []
        for item in current:
            if "hooks" not in item:
                if not is_ours(item):
                    entries.append(item)
                continue
            kept = [hook for hook in item["hooks"] if not is_ours(hook)]
            if kept == item["hooks"]:
                entries.append(item)
            elif kept:
                entries.append({**item, "hooks": kept})
            elif keep_positions:
                entries.append({"hooks": []})
        if entries == current:
            continue
        while entries and entries[-1] == {"hooks": []}:
            entries.pop()
        if entries:
            hooks[event] = entries
        else:
            del hooks[event]


def mcp_server(python, lib, author):
    return {"type": "stdio", "command": python,
            "args": [str(lib / "peer_consult_mcp.py"), "serve", author], "env": {}}


def codex_toml(text, python, lib):
    """Replace any [mcp_servers.peer-consult] tables with one current block."""
    text = re.sub(r"(?ms)^\[mcp_servers\.peer-consult(?:\.[^\]]+)?\]\n.*?(?=^\[|\Z)", "", text)
    block = (f'[mcp_servers.peer-consult]\ncommand = {json.dumps(python)}\n'
             f'args = [{json.dumps(str(lib / "peer_consult_mcp.py"))}, "serve", "codex"]\n')
    return text.rstrip("\n") + "\n\n" + block


def install(home, python, dry_run=False):
    """Install or refresh everything; returns the list of files that changed."""
    home = Path(home)
    lib = home / ".local" / "lib" / "llmjury"
    out = Writer(dry_run)
    for name in SCRIPTS:
        out.write(lib / name, (HERE / name).read_text())

    def clean(path, keep_positions=False):
        if path.exists():
            out.json(path, lambda data: remove_hooks(data, keep_positions))

    for directory in claude_dirs(home):
        clean(directory / "settings.json")
        clean(directory / "settings.local.json")
        mcp_file = home / ".claude.json" if directory == home / ".claude" else directory / ".claude.json"
        out.json(mcp_file, lambda d: d.setdefault("mcpServers", {}).__setitem__(
            "peer-consult", mcp_server(python, lib, "claude")))

    cursor = home / ".cursor"
    if cursor.is_dir():
        clean(cursor / "hooks.json")
        out.json(cursor / "mcp.json", lambda d: d.setdefault("mcpServers", {}).__setitem__(
            "peer-consult", mcp_server(python, lib, "cursor")))

    codex = home / ".codex"
    if codex.is_dir():
        clean(codex / "hooks.json", keep_positions=True)
        config = codex / "config.toml"
        out.write(config, codex_toml(config.read_text() if config.exists() else "", python, lib))

    clean(home / ".grok" / "hooks" / "peer-review.json")
    return out.changed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list the files that would change")
    parser.add_argument("--python", default=sys.executable, help="Python with llm-jury-verify installed")
    args = parser.parse_args(argv)
    changed = install(Path.home(), args.python, args.dry_run)
    verb = "Would change" if args.dry_run else "Changed"
    print(f"{verb} {len(changed)} file(s):" if changed else "Already up to date.")
    for path in changed:
        print(f"  {path}")
    if changed and not args.dry_run:
        print("Restart running agents so they pick this up.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
