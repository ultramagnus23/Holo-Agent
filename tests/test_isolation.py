"""Per-user isolation: a scoped ProvenanceStore, the tools that read it
(query_run_store T10, compare_runs T11), and the API's /runs endpoint.

The point of these tests is the negative: user B must not be able to read,
list, diff, or cache-hit anything user A wrote, by any route.
"""

import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("torch")

from fastapi.testclient import TestClient

import holoagent.tools  # noqa: F401
from holoagent.api.app import create_app
from holoagent.auth.users import UserStore
from holoagent.orchestrator.backend import ModelStep, ScriptedBackend, ToolCall
from holoagent.orchestrator.orchestrator import Orchestrator
from holoagent.provenance.store import ProvenanceStore
from holoagent.tools.contract import ToolResult

Q = "Is D0=0.1 inside the twin's validated region?"


def _result(run_id, input_hash="h"):
    return ToolResult(value={"x": 1}, units="u", in_validated_region=True, distance_from_bounds=None,
                      run_id=run_id, input_hash=input_hash)


def _answer_as(db, user_id, calls, final="done."):
    """Run a scripted orchestrator session as `user_id`; returns (answer, store)."""
    store = ProvenanceStore(db, user_id=user_id)
    script = [ModelStep(tool_calls=[ToolCall(id=f"c{i}", name=n, arguments=a)], final_text=None) for i, (n, a) in enumerate(calls)]
    script.append(ModelStep(tool_calls=[], final_text=final))
    return Orchestrator(store, ScriptedBackend(script)).answer(Q), store


def test_a_scoped_store_only_ever_sees_its_own_rows(tmp_path):
    db = tmp_path / "s.sqlite3"
    a, b = ProvenanceStore(db, user_id="A"), ProvenanceStore(db, user_id="B")
    a.record(tool="t", inputs={}, result=_result("a1", "shared-hash"))
    a_err = a.record_error(tool="t", inputs={}, error_text="boom")

    assert a.get("a1") is not None
    assert b.get("a1") is None and b.get(a_err) is None
    assert b.query() == [] and b.query(tool="t") == []
    assert [r["run_id"] for r in a.query(tool="t")] == ["a1", a_err]
    assert b.find_cached("shared-hash") is None  # a cached result is not served across users
    assert a.find_cached("shared-hash") is not None
    a.close(); b.close()


def test_a_caller_cannot_widen_a_scope_with_a_user_id_filter(tmp_path):
    db = tmp_path / "s.sqlite3"
    a, b = ProvenanceStore(db, user_id="A"), ProvenanceStore(db, user_id="B")
    a.record(tool="t", inputs={}, result=_result("a1"))
    assert b.query(user_id="A") == []  # the scope is ANDed, never replaced
    a.close(); b.close()


def test_an_unscoped_store_is_the_local_admin_view_and_sees_everyone(tmp_path):
    db = tmp_path / "s.sqlite3"
    ProvenanceStore(db, user_id="A").record(tool="t", inputs={}, result=_result("a1"))
    ProvenanceStore(db, user_id="B").record(tool="t", inputs={}, result=_result("b1"))
    assert {r["run_id"] for r in ProvenanceStore(db).query()} == {"a1", "b1"}


def test_query_run_store_tool_cannot_list_or_fetch_another_users_runs(tmp_path):
    db = tmp_path / "s.sqlite3"
    a_answer, a_store = _answer_as(db, "A", [("check_validity_region", {"medium_params": {"D0": 0.1}})])
    a_run = a_answer.run_ids[0]

    b_answer, b_store = _answer_as(
        db, "B",
        [("query_run_store", {"run_id": a_run}), ("query_run_store", {"filter": {"tool": "check_validity_region"}})],
    )
    for rid in b_answer.run_ids:
        value = json.loads(b_store.get(rid)["outputs_json"])["value"]
        assert value == {"results": [], "count": 0}, "user B saw user A's run through query_run_store"
    a_store.close(); b_store.close()


def test_compare_runs_tool_cannot_diff_another_users_run(tmp_path):
    db = tmp_path / "s.sqlite3"
    a_answer, _ = _answer_as(db, "A", [("check_validity_region", {"medium_params": {"D0": 0.1}})])
    b_answer, b_store = _answer_as(db, "B", [("check_validity_region", {"medium_params": {"D0": 0.2}})])

    c_answer, c_store = _answer_as(db, "B", [("compare_runs", {"run_id_a": a_answer.run_ids[0], "run_id_b": b_answer.run_ids[0]})])
    assert c_answer.run_ids == []  # the call failed: A's run is unknown to B
    assert c_answer.escalated is True
    assert "compare_runs" in c_store.get(c_answer.error_run_ids[0])["tool"]
    b_store.close(); c_store.close()


def _api(tmp_path):
    db = tmp_path / "api.sqlite3"
    users = UserStore(db)
    _, ta = users.create_user("alice@example.org")
    _, tb = users.create_user("bob@example.org")
    users.close()

    def backend():
        return ScriptedBackend(
            [
                ModelStep(tool_calls=[ToolCall(id="c1", name="check_validity_region", arguments={"medium_params": {"D0": 0.1}})], final_text=None),
                ModelStep(tool_calls=[], final_text="D0=0.1 is inside the validated region."),
            ]
        )

    client = TestClient(create_app(lambda uid: ProvenanceStore(db, user_id=uid), lambda: UserStore(db), backend))
    return client, {"Authorization": f"Bearer {ta}"}, {"Authorization": f"Bearer {tb}"}


def test_api_run_ids_are_private_to_their_owner(tmp_path):
    client, alice, bob = _api(tmp_path)
    run_id = client.post("/query", json={"query": Q}, headers=alice).json()["run_ids"][0]

    assert client.get(f"/runs/{run_id}", headers=alice).status_code == 200
    denied = client.get(f"/runs/{run_id}", headers=bob)
    missing = client.get("/runs/never-existed", headers=bob)
    # 404, not 403, and indistinguishable from a run that doesn't exist: no existence leak.
    assert denied.status_code == 404
    assert denied.json() == missing.json()


def test_api_each_users_runs_are_stamped_with_their_own_id(tmp_path):
    client, alice, bob = _api(tmp_path)
    a_id = client.get("/whoami", headers=alice).json()["user_id"]
    b_id = client.get("/whoami", headers=bob).json()["user_id"]
    ra = client.post("/query", json={"query": Q}, headers=alice).json()["run_ids"][0]
    rb = client.post("/query", json={"query": Q}, headers=bob).json()["run_ids"][0]

    assert client.get(f"/runs/{ra}", headers=alice).json()["user_id"] == a_id
    assert client.get(f"/runs/{rb}", headers=bob).json()["user_id"] == b_id
    assert a_id != b_id
