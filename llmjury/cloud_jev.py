"""JEV on Cursor cloud agents, with the right OpenRouter key for each Cursor account.

Each Cursor account's cloud environment holds its own JEV key as the secret
``JEV_OPENROUTER_API_KEY``. The environment also names who must own that key,
``JEV_OPENROUTER_OWNER`` (and optionally ``JEV_OPENROUTER_WORKSPACE``), so a key
pasted into the wrong account's environment is refused instead of billed.

``start.sh`` runs ``python3 -m llmjury.cloud_jev check`` on every boot:

* exit 0: the key is verified, so the JEV launcher is installed
* exit 3: no key, so JEV stays off and reviewers keep their fixed order
* exit 1: the key is wrong or OpenRouter would not confirm it; JEV stays off and
  stderr says why

The key value is never printed.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

KEY = "JEV_OPENROUTER_API_KEY"
OWNER = "JEV_OPENROUTER_OWNER"
WORKSPACE = "JEV_OPENROUTER_WORKSPACE"
ACCOUNT = "JEV_ACCOUNT"
KEY_URL = "https://openrouter.ai/api/v1/key"

VERIFIED = "verified"
OFF = "off"
REJECTED = "rejected"
EXIT_CODES = {VERIFIED: 0, REJECTED: 1, OFF: 3}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_key_metadata(key):
    """OpenRouter's description of a key: who made it and in which workspace."""
    request = urllib.request.Request(KEY_URL, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.build_opener(_NoRedirect).open(request, timeout=10) as response:
        return json.load(response)["data"]


def check_key(env, fetch=None):
    """(state, message) for the JEV key in env. The message never contains the key."""
    fetch = fetch or fetch_key_metadata
    key = (env.get(KEY) or "").strip()
    account = (env.get(ACCOUNT) or "this Cursor account").strip()
    if not key:
        return OFF, (f"JEV is off: {KEY} is not set for {account}. "
                     "Reviewers keep their fixed order.")
    owner = (env.get(OWNER) or "").strip()
    if not owner:
        return REJECTED, (f"JEV is off: {KEY} is set for {account} but {OWNER} is not. "
                          "Set it to the OpenRouter user that owns this account's key.")
    try:
        data = fetch(key)
    except urllib.error.HTTPError as error:
        return REJECTED, f"JEV is off: OpenRouter refused the {account} key (HTTP {error.code})."
    except (OSError, ValueError, KeyError) as error:
        return REJECTED, (f"JEV is off: could not confirm the {account} key with OpenRouter "
                          f"({type(error).__name__}).")
    if not isinstance(data, dict):
        return REJECTED, "JEV is off: OpenRouter returned no key details."
    if data.get("is_management_key") is True:
        return REJECTED, f"JEV is off: the {account} key is a management key. Use an inference key."
    if data.get("creator_user_id") != owner:
        return REJECTED, (f"JEV is off: the key in {KEY} does not belong to the {account} "
                          f"OpenRouter user named in {OWNER}. It may be the other account's key.")
    workspace = (env.get(WORKSPACE) or "").strip()
    if workspace and data.get("workspace_id") != workspace:
        return REJECTED, (f"JEV is off: the {account} key is not in the workspace named in "
                          f"{WORKSPACE}.")
    return VERIFIED, f"JEV is on with the {account} OpenRouter key (owner verified)."


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv != ["check"]:
        print("Usage: python3 -m llmjury.cloud_jev check", file=sys.stderr)
        return 2
    state, message = check_key(os.environ)
    print(f"llmjury-cloud: {message}", file=sys.stderr)
    return EXIT_CODES[state]


if __name__ == "__main__":
    sys.exit(main())
