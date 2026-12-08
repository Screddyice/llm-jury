"""Cloud JEV only starts with a key that belongs to the expected OpenRouter owner."""

import io
import json
import urllib.error

import pytest

from llmjury import cloud_jev


KEY = "openrouter-key-sentinel-do-not-print"
OWNER = "user_expected"
WORKSPACE = "workspace-expected"


def _fetch(data):
    calls = []

    def fetch(key):
        calls.append(key)
        return data

    fetch.calls = calls
    return fetch


def _env(**extra):
    env = {cloud_jev.KEY: KEY, cloud_jev.OWNER: OWNER, cloud_jev.WORKSPACE: WORKSPACE,
           cloud_jev.ACCOUNT: "teamnebula"}
    env.update(extra)
    return {k: v for k, v in env.items() if v is not None}


def test_no_key_leaves_jev_off_without_a_network_call():
    fetch = _fetch({})
    state, message = cloud_jev.check_key({}, fetch)
    assert state is cloud_jev.OFF
    assert fetch.calls == []
    assert "JEV_OPENROUTER_API_KEY" in message


def test_matching_owner_and_workspace_is_verified():
    fetch = _fetch({"creator_user_id": OWNER, "workspace_id": WORKSPACE, "is_management_key": False})
    state, message = cloud_jev.check_key(_env(), fetch)
    assert state is cloud_jev.VERIFIED
    assert fetch.calls == [KEY]
    assert "teamnebula" in message
    assert KEY not in message


def test_key_from_the_other_account_is_rejected():
    # The personal key pasted into the Team Nebula environment, or the reverse.
    fetch = _fetch({"creator_user_id": "user_someone_else", "workspace_id": WORKSPACE})
    state, message = cloud_jev.check_key(_env(), fetch)
    assert state is cloud_jev.REJECTED
    assert "teamnebula" in message and KEY not in message


def test_wrong_workspace_is_rejected():
    fetch = _fetch({"creator_user_id": OWNER, "workspace_id": "another-workspace"})
    state, _ = cloud_jev.check_key(_env(), fetch)
    assert state is cloud_jev.REJECTED


def test_workspace_check_is_optional():
    fetch = _fetch({"creator_user_id": OWNER, "workspace_id": "any"})
    state, _ = cloud_jev.check_key(_env(**{cloud_jev.WORKSPACE: None}), fetch)
    assert state is cloud_jev.VERIFIED


def test_management_key_is_rejected():
    fetch = _fetch({"creator_user_id": OWNER, "workspace_id": WORKSPACE, "is_management_key": True})
    state, message = cloud_jev.check_key(_env(), fetch)
    assert state is cloud_jev.REJECTED
    assert "management" in message


def test_key_without_an_expected_owner_is_refused():
    fetch = _fetch({"creator_user_id": OWNER})
    state, message = cloud_jev.check_key(_env(**{cloud_jev.OWNER: None}), fetch)
    assert state is cloud_jev.REJECTED
    assert fetch.calls == []
    assert "JEV_OPENROUTER_OWNER" in message


def test_openrouter_failure_is_reported_not_treated_as_off():
    def fetch(key):
        raise urllib.error.HTTPError("https://openrouter.ai/api/v1/key", 401, "Unauthorized", {}, io.BytesIO())

    state, message = cloud_jev.check_key(_env(), fetch)
    assert state is cloud_jev.REJECTED
    assert "401" in message and KEY not in message


def test_main_exit_codes(monkeypatch, capsys):
    monkeypatch.setattr(cloud_jev, "fetch_key_metadata",
                        lambda key: {"creator_user_id": OWNER, "workspace_id": WORKSPACE})
    for name, value in _env().items():
        monkeypatch.setenv(name, value)
    assert cloud_jev.main(["check"]) == 0
    monkeypatch.setenv(cloud_jev.OWNER, "user_other")
    assert cloud_jev.main(["check"]) == 1
    monkeypatch.delenv(cloud_jev.KEY)
    assert cloud_jev.main(["check"]) == 3
    assert KEY not in capsys.readouterr().err


def test_fetch_key_metadata_reads_the_data_field(monkeypatch):
    seen = {}

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class Opener:
        def open(self, request, timeout):
            seen["auth"] = request.get_header("Authorization")
            seen["url"] = request.full_url
            return Response(json.dumps({"data": {"creator_user_id": OWNER}}).encode())

    monkeypatch.setattr(cloud_jev.urllib.request, "build_opener", lambda *handlers: Opener())
    assert cloud_jev.fetch_key_metadata(KEY) == {"creator_user_id": OWNER}
    assert seen == {"auth": "Bearer " + KEY, "url": "https://openrouter.ai/api/v1/key"}
