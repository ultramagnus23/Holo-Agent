"""Users, API tokens, the operator CLI, and the API's authentication."""

import sqlite3

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("torch")

from fastapi.testclient import TestClient

from holoagent.api.app import create_app
from holoagent.auth.__main__ import main as cli
from holoagent.auth.users import TOKEN_PREFIX, UserStore
from holoagent.provenance.store import ProvenanceStore


class PoisonBackend:
    def step(self, *a, **k):
        raise AssertionError("an unauthenticated request must never reach the model")


def _client(db):
    return TestClient(
        create_app(lambda uid: ProvenanceStore(db, user_id=uid), lambda: UserStore(db), lambda: PoisonBackend())
    )


def test_token_is_shown_once_and_only_its_hash_is_stored(tmp_path):
    db = tmp_path / "u.sqlite3"
    users = UserStore(db)
    user, token = users.create_user("alice@example.org")
    users.close()

    assert token.startswith(TOKEN_PREFIX)
    stored = sqlite3.connect(db).execute("SELECT token_hash FROM users").fetchone()[0]
    assert stored != token and len(stored) == 64
    assert token.encode() not in db.read_bytes()  # the secret itself is nowhere in the file


def test_authenticate_accepts_the_real_token_and_nothing_else(tmp_path):
    users = UserStore(tmp_path / "u.sqlite3")
    user, token = users.create_user("alice@example.org")

    assert users.authenticate(token).user_id == user.user_id
    for bad in ["", "hat_", token + "x", token[:-1], "Bearer " + token, "x" * 5000, TOKEN_PREFIX + "A" * 43]:
        assert users.authenticate(bad) is None
    users.close()


def test_deactivated_and_rotated_tokens_stop_working_immediately(tmp_path):
    users = UserStore(tmp_path / "u.sqlite3")
    _, old = users.create_user("alice@example.org")
    _, other = users.create_user("bob@example.org")

    new = users.rotate_token("alice@example.org")
    assert users.authenticate(old) is None and users.authenticate(new) is not None

    assert users.deactivate("bob@example.org") is True
    assert users.authenticate(other) is None
    assert users.deactivate("nobody@example.org") is False
    assert users.rotate_token("nobody@example.org") is None
    assert [u.active for u in users.list_users()] == [True, False]  # the row is kept
    users.close()


def test_emails_are_normalized_and_validated_and_unique(tmp_path):
    users = UserStore(tmp_path / "u.sqlite3")
    user, _ = users.create_user("  Alice@Example.ORG ")
    assert user.email == "alice@example.org"
    with pytest.raises(ValueError, match="already exists"):
        users.create_user("ALICE@example.org")
    for bad in ["", "no-at-sign", "a@b", "a b@c.org"]:
        with pytest.raises(ValueError):
            users.create_user(bad)
    users.close()


def test_cli_creates_a_user_whose_printed_token_authenticates(tmp_path, capsys):
    db = str(tmp_path / "cli.sqlite3")
    assert cli(["--db", db, "create-user", "carol@example.org"]) == 0
    out = capsys.readouterr()
    token = out.out.strip()
    assert token.startswith(TOKEN_PREFIX)

    assert cli(["--db", db, "list-users"]) == 0
    listing = capsys.readouterr().out
    assert "carol@example.org" in listing and token not in listing  # tokens are never listed

    assert cli(["--db", db, "create-user", "carol@example.org"]) == 1  # duplicate
    capsys.readouterr()
    assert cli(["--db", db, "deactivate", "carol@example.org"]) == 0
    users = UserStore(db)
    assert users.authenticate(token) is None
    users.close()


def test_api_rejects_missing_malformed_and_unknown_credentials(tmp_path):
    db = tmp_path / "a.sqlite3"
    UserStore(db).close()
    client = _client(db)

    cases = [
        {},
        {"Authorization": ""},
        {"Authorization": "Bearer"},
        {"Authorization": "Basic abc"},
        {"Authorization": "Bearer hat_notarealtoken"},
    ]
    for headers in cases:
        for method, path in [("post", "/query"), ("get", "/runs/x"), ("get", "/whoami")]:
            kwargs = {"json": {"query": "hello"}} if method == "post" else {}
            resp = getattr(client, method)(path, headers=headers, **kwargs)
            assert resp.status_code == 401, (headers, path)
            assert resp.headers["www-authenticate"] == "Bearer"


def test_api_accepts_a_valid_token_and_rejects_it_once_revoked(tmp_path):
    db = tmp_path / "a.sqlite3"
    users = UserStore(db)
    user, token = users.create_user("alice@example.org")
    users.close()
    client = _client(db)
    headers = {"Authorization": f"Bearer {token}"}

    assert client.get("/whoami", headers=headers).json() == {"user_id": user.user_id, "email": "alice@example.org"}

    users = UserStore(db)
    users.deactivate("alice@example.org")
    users.close()
    assert client.get("/whoami", headers=headers).status_code == 401


def test_unauthenticated_query_never_reaches_the_model(tmp_path):
    db = tmp_path / "a.sqlite3"
    UserStore(db).close()
    resp = _client(db).post("/query", json={"query": "Is D0=0.1 inside the twin's validated region?"})
    assert resp.status_code == 401  # PoisonBackend would have raised otherwise


def test_user_store_outage_is_a_503_not_a_bypass(tmp_path):
    def down():
        raise ConnectionError("db down")

    client = TestClient(create_app(lambda uid: None, down, lambda: PoisonBackend()))
    resp = client.get("/whoami", headers={"Authorization": "Bearer hat_x"})
    assert resp.status_code == 503  # fail closed
