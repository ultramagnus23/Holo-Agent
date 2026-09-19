"""HTTP API tests (holoagent/api/app.py). No real model or HoloForge compute:
ScriptedBackend stands in for the LLM, exactly as in the orchestrator tests.
Each test gets its own SQLite file with two real users; the API opens fresh
scoped stores per request, so the per-request lifecycle is exercised too.
"""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("torch")

from fastapi.testclient import TestClient

from holoagent.api.app import MAX_QUERY_CHARS, create_app
from holoagent.api.limits import RequestLimiter
from holoagent.auth.users import UserStore
from holoagent.orchestrator.backend import ModelStep, ScriptedBackend, ToolCall
from holoagent.provenance.store import ProvenanceStore

Q_OK = "Is D0=0.1 inside the twin's validated region?"


class PoisonBackend:
    def step(self, *args, **kwargs):
        raise AssertionError("the model must not be called for this request")


class World:
    """A temp database, two users, and a client factory."""

    def __init__(self, tmp_path, backend_factory, **app_kwargs):
        self.db = tmp_path / "api.sqlite3"
        users = UserStore(self.db)
        self.alice, self.alice_token = users.create_user("alice@example.org")
        self.bob, self.bob_token = users.create_user("bob@example.org")
        users.close()
        self.client = TestClient(
            create_app(
                lambda uid: ProvenanceStore(self.db, user_id=uid),
                lambda: UserStore(self.db),
                backend_factory,
                **app_kwargs,
            )
        )

    @staticmethod
    def auth(token):
        return {"Authorization": f"Bearer {token}"}

    def query(self, token, text=Q_OK):
        return self.client.post("/query", json={"query": text}, headers=self.auth(token))


def _validity_script():
    return ScriptedBackend(
        [
            ModelStep(
                tool_calls=[ToolCall(id="c1", name="check_validity_region", arguments={"medium_params": {"D0": 0.1}})],
                final_text=None,
            ),
            ModelStep(tool_calls=[], final_text="D0=0.1 is inside the validated region."),
        ]
    )


def test_health_needs_no_auth_and_touches_nothing():
    def boom(*a):
        raise AssertionError("health must not build a store or a backend")

    assert TestClient(create_app(boom, boom, boom)).get("/health").json() == {"status": "ok"}


def test_ready_reports_store_availability(tmp_path):
    w = World(tmp_path, lambda: PoisonBackend())
    assert w.client.get("/ready").status_code == 200

    def broken(*a):
        raise ConnectionError("db down")

    resp = TestClient(create_app(broken, lambda: UserStore(w.db), lambda: PoisonBackend())).get("/ready")
    assert resp.status_code == 503
    assert "ConnectionError" in resp.json()["detail"]


def test_query_runs_the_real_orchestrator_and_records_provenance(tmp_path):
    w = World(tmp_path, _validity_script)
    resp = w.query(w.alice_token)

    assert resp.status_code == 200
    body = resp.json()
    assert body["text"] == "D0=0.1 is inside the validated region."
    assert len(body["run_ids"]) == 1

    rec = w.client.get(f"/runs/{body['run_ids'][0]}", headers=w.auth(w.alice_token)).json()
    assert rec["tool"] == "check_validity_region"
    assert rec["inputs"] == {"medium_params": {"D0": 0.1}}
    assert rec["user_id"] == w.alice.user_id  # the run is stamped with its owner


def test_out_of_scope_query_never_needs_the_model(tmp_path):
    """A Tier C query is answered by the router; the model server being down
    must not turn it into an error."""
    def no_model():
        raise RuntimeError("Ollama is not running")

    w = World(tmp_path, no_model)
    resp = w.query(w.alice_token, "What's the Brewster angle for light entering glass (n=1.5) from air?")
    assert resp.status_code == 200
    assert resp.json()["router_blocked"] is True


def test_model_backend_down_is_a_503_not_a_crash(tmp_path):
    def no_model():
        raise RuntimeError("Ollama is not running")

    w = World(tmp_path, no_model)
    resp = w.query(w.alice_token)
    assert resp.status_code == 503
    assert "Ollama is not running" in resp.json()["detail"]


def test_model_timeout_is_a_504(tmp_path):
    class Slow:
        def step(self, *a, **k):
            raise TimeoutError("timed out")

    w = World(tmp_path, lambda: Slow())
    assert w.query(w.alice_token).status_code == 504


def test_orchestrator_giving_up_is_a_502(tmp_path):
    forever = lambda: ScriptedBackend(
        [ModelStep(tool_calls=[ToolCall(id=f"c{i}", name="check_validity_region", arguments={"medium_params": {}})], final_text=None) for i in range(50)]
    )
    w = World(tmp_path, forever, max_steps=2)
    resp = w.query(w.alice_token)
    assert resp.status_code == 502
    assert "max_steps" in resp.json()["detail"]


@pytest.mark.parametrize("payload", [{}, {"query": ""}, {"query": "x" * (MAX_QUERY_CHARS + 1)}, {"q": "typo"}])
def test_bad_query_bodies_are_rejected_before_any_work(tmp_path, payload):
    w = World(tmp_path, lambda: PoisonBackend())
    resp = w.client.post("/query", json=payload, headers=w.auth(w.alice_token))
    assert resp.status_code == 422


def test_unknown_run_id_is_404(tmp_path):
    w = World(tmp_path, lambda: PoisonBackend())
    assert w.client.get("/runs/does-not-exist", headers=w.auth(w.alice_token)).status_code == 404
