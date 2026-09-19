"""Limits enforced end to end: the orchestrator refusing an oversized tool
call, and the API returning 429 to a second concurrent query from one user
without disturbing anyone else."""

import threading

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("torch")

from fastapi.testclient import TestClient

import holoagent.tools  # noqa: F401
from holoagent.api.app import create_app
from holoagent.api.limits import RequestLimiter
from holoagent.auth.users import UserStore
from holoagent.orchestrator.backend import ModelStep, ScriptedBackend, ToolCall
from holoagent.orchestrator.limits import ResourceLimits
from holoagent.orchestrator.orchestrator import Orchestrator
from holoagent.provenance.store import ProvenanceStore

Q_OK = "Is D0=0.1 inside the twin's validated region?"
TIER_C = "What's the Brewster angle for light entering glass (n=1.5) from air?"


def test_orchestrator_refuses_an_oversized_call_and_records_why(tmp_path):
    """The tool would allocate a huge grid; it must never be invoked."""
    store = ProvenanceStore(tmp_path / "s.sqlite3", user_id="u")
    huge = {"medium_params": {}, "n_x": 10_000_000, "dx": 0.1, "target_pattern": "square_wave",
            "method_id": "MIL", "seed": 0, "n_iters": 5000}
    script = [
        ModelStep(tool_calls=[ToolCall(id="c1", name="get_convergence_trace", arguments=huge)], final_text=None),
        ModelStep(tool_calls=[], final_text="That size is not available here."),
    ]
    answer = Orchestrator(store, ScriptedBackend(script), resource_limits=ResourceLimits()).answer(Q_OK)

    assert answer.run_ids == []  # nothing executed
    assert answer.escalated is True
    row = store.get(answer.error_run_ids[0])
    assert row["tool"] == "get_convergence_trace"
    assert "NOT run" in row["diagnostic"] and "n_x=" in row["diagnostic"]
    store.close()


def test_calls_within_the_limits_still_run(tmp_path):
    store = ProvenanceStore(tmp_path / "s.sqlite3", user_id="u")
    script = [
        ModelStep(tool_calls=[ToolCall(id="c1", name="check_validity_region", arguments={"medium_params": {"D0": 0.1}})], final_text=None),
        ModelStep(tool_calls=[], final_text="D0=0.1 is inside the validated region."),
    ]
    answer = Orchestrator(store, ScriptedBackend(script), resource_limits=ResourceLimits()).answer(Q_OK)
    assert len(answer.run_ids) == 1 and answer.error_run_ids == []
    store.close()


def _world(tmp_path, backend_factory, limiter):
    db = tmp_path / "api.sqlite3"
    users = UserStore(db)
    _, ta = users.create_user("alice@example.org")
    _, tb = users.create_user("bob@example.org")
    users.close()
    app = create_app(lambda uid: ProvenanceStore(db, user_id=uid), lambda: UserStore(db), backend_factory, limiter=limiter)
    h = lambda t: {"Authorization": f"Bearer {t}"}
    return app, h(ta), h(tb)


def _fast():
    return ScriptedBackend([ModelStep(tool_calls=[], final_text="ok")])


def test_a_second_concurrent_query_from_one_user_gets_429_and_others_are_unaffected(tmp_path):
    entered, release = threading.Event(), threading.Event()
    made = []

    class Blocking:
        def step(self, *a, **k):
            entered.set()
            assert release.wait(20), "test never released the blocked query"
            return ModelStep(tool_calls=[], final_text="finally done")

    def factory():
        made.append(1)
        return Blocking() if len(made) == 1 else _fast()

    app, alice, bob = _world(tmp_path, factory, RequestLimiter(max_concurrent_per_user=1, max_concurrent_total=5, max_per_minute=100))
    first = {}
    t = threading.Thread(target=lambda: first.update(r=TestClient(app).post("/query", json={"query": Q_OK}, headers=alice)))
    t.start()
    try:
        assert entered.wait(20), "first query never reached the model"

        second = TestClient(app).post("/query", json={"query": Q_OK}, headers=alice)
        assert second.status_code == 429
        assert int(second.headers["retry-after"]) > 0
        assert "already have a query running" in second.json()["detail"]

        assert TestClient(app).post("/query", json={"query": Q_OK}, headers=bob).status_code == 200  # Bob is fine
    finally:
        release.set()
        t.join(30)

    assert first["r"].status_code == 200 and first["r"].json()["text"] == "finally done"
    assert TestClient(app).post("/query", json={"query": Q_OK}, headers=alice).status_code == 200  # slot freed


def test_the_per_minute_rate_limit_is_per_user(tmp_path):
    app, alice, bob = _world(tmp_path, lambda: _fast(), RequestLimiter(max_concurrent_per_user=5, max_concurrent_total=50, max_per_minute=2))
    client = TestClient(app)
    codes = [client.post("/query", json={"query": TIER_C}, headers=alice).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert client.post("/query", json={"query": TIER_C}, headers=bob).status_code == 200
