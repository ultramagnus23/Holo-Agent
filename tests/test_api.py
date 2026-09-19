"""HTTP API tests (holoagent/api/app.py). No real model or HoloForge compute:
ScriptedBackend stands in for the LLM, exactly as in the orchestrator tests.
Each test gets its own SQLite file; the API opens a fresh store per request,
so this also exercises the per-request store lifecycle.
"""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("torch")

from fastapi.testclient import TestClient

from holoagent.api.app import MAX_QUERY_CHARS, create_app
from holoagent.orchestrator.backend import ModelStep, ScriptedBackend, ToolCall
from holoagent.provenance.store import ProvenanceStore


class PoisonBackend:
    def step(self, *args, **kwargs):
        raise AssertionError("the model must not be called for this request")


def _client(tmp_path, backend_factory):
    db = tmp_path / "api.sqlite3"
    return TestClient(create_app(lambda: ProvenanceStore(db), backend_factory)), db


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


def test_health_touches_nothing(tmp_path):
    def boom():
        raise AssertionError("health must not build a store or a backend")

    client = TestClient(create_app(boom, boom))
    assert client.get("/health").json() == {"status": "ok"}


def test_ready_reports_store_availability(tmp_path):
    client, _ = _client(tmp_path, lambda: PoisonBackend())
    assert client.get("/ready").status_code == 200

    def broken_store():
        raise ConnectionError("db down")

    down = TestClient(create_app(broken_store, lambda: PoisonBackend()))
    resp = down.get("/ready")
    assert resp.status_code == 503
    assert "ConnectionError" in resp.json()["detail"]


def test_query_runs_the_real_orchestrator_and_records_provenance(tmp_path):
    client, db = _client(tmp_path, _validity_script)
    resp = client.post("/query", json={"query": "Is D0=0.1 inside the twin's validated region?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["text"] == "D0=0.1 is inside the validated region."
    assert len(body["run_ids"]) == 1
    assert body["router_blocked"] is False

    # The run really landed in the store, and is retrievable over HTTP.
    rec = client.get(f"/runs/{body['run_ids'][0]}").json()
    assert rec["tool"] == "check_validity_region"
    assert rec["inputs"] == {"medium_params": {"D0": 0.1}}
    assert rec["outputs"]["value"] is not None
    assert ProvenanceStore(db).get(body["run_ids"][0]) is not None


def test_out_of_scope_query_never_needs_the_model(tmp_path):
    """A Tier C query is answered by the router; the model server being down
    (or absent) must not turn it into an error."""
    def no_model():
        raise RuntimeError("Ollama is not running")

    client, _ = _client(tmp_path, no_model)
    resp = client.post("/query", json={"query": "What's the Brewster angle for light entering glass (n=1.5) from air?"})

    assert resp.status_code == 200
    assert resp.json()["router_blocked"] is True
    assert resp.json()["run_ids"] == []


def test_model_backend_down_is_a_503_not_a_crash(tmp_path):
    def no_model():
        raise RuntimeError("Ollama is not running")

    client, _ = _client(tmp_path, no_model)
    resp = client.post("/query", json={"query": "Is D0=0.1 inside the twin's validated region?"})

    assert resp.status_code == 503
    assert "Ollama is not running" in resp.json()["detail"]


def test_model_timeout_is_a_504(tmp_path):
    class Slow:
        def step(self, *a, **k):
            raise TimeoutError("timed out")

    client, _ = _client(tmp_path, lambda: Slow())
    resp = client.post("/query", json={"query": "Is D0=0.1 inside the twin's validated region?"})
    assert resp.status_code == 504


def test_orchestrator_giving_up_is_a_502(tmp_path):
    forever = lambda: ScriptedBackend(
        [ModelStep(tool_calls=[ToolCall(id=f"c{i}", name="check_validity_region", arguments={"medium_params": {}})], final_text=None) for i in range(50)]
    )
    db = tmp_path / "api.sqlite3"
    client = TestClient(create_app(lambda: ProvenanceStore(db), forever, max_steps=2))
    resp = client.post("/query", json={"query": "Is D0=0.1 inside the twin's validated region?"})
    assert resp.status_code == 502
    assert "max_steps" in resp.json()["detail"]


@pytest.mark.parametrize("payload", [{}, {"query": ""}, {"query": "x" * (MAX_QUERY_CHARS + 1)}, {"q": "typo"}])
def test_bad_query_bodies_are_rejected_before_any_work(tmp_path, payload):
    client, _ = _client(tmp_path, lambda: PoisonBackend())
    assert client.post("/query", json=payload).status_code == 422


def test_unknown_run_id_is_404(tmp_path):
    client, _ = _client(tmp_path, lambda: PoisonBackend())
    assert client.get("/runs/does-not-exist").status_code == 404
