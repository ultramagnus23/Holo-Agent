"""ProvenanceStore backends (SQLite default, Postgres for shared/deployed
use) and the user_id column.

Everything except the last test runs on SQLite with no extra dependency.
The Postgres contract test runs only when HOLOAGENT_TEST_POSTGRES_URL points
at a DEDICATED, disposable database (it empties the `runs` table first):

    HOLOAGENT_TEST_POSTGRES_URL=postgresql://user:pw@host:5432/testdb pytest tests/test_provenance_backends.py
"""

import os
import sqlite3
import sys

import pytest

from holoagent.provenance.store import ProvenanceStore
from holoagent.tools.contract import ToolResult


def _result(run_id="r1", distance=None):
    return ToolResult(
        value={"x": 1.5}, units="u", in_validated_region=True, distance_from_bounds=distance,
        run_id=run_id, input_hash="h1", diagnostic=None,
    )


def test_user_id_is_stamped_on_every_kind_of_write(tmp_path):
    store = ProvenanceStore(tmp_path / "s.sqlite3", user_id="alice")
    store.record(tool="t", inputs={}, result=_result("ok1"))
    err = store.record_error(tool="t", inputs={}, error_text="boom")
    block = store.record_router_block(query="q", topic_hint="h")
    assert store.get("ok1")["user_id"] == "alice"
    assert store.get(err)["user_id"] == "alice"
    assert store.get(block)["user_id"] == "alice"
    store.close()


def test_user_id_defaults_to_null_for_single_user_use(tmp_path):
    store = ProvenanceStore(tmp_path / "s.sqlite3")
    store.record(tool="t", inputs={}, result=_result())
    assert store.get("r1")["user_id"] is None
    store.close()


def test_a_database_created_before_user_id_existed_is_migrated_in_place(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE runs (
            run_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, tool TEXT NOT NULL,
            input_hash TEXT NOT NULL, inputs_json TEXT NOT NULL, outputs_json TEXT NOT NULL,
            in_validated_region INTEGER NOT NULL, distance_from_bounds REAL, diagnostic TEXT,
            parent_run_id TEXT, FOREIGN KEY (parent_run_id) REFERENCES runs (run_id)
        );
        INSERT INTO runs VALUES ('old1', '2026-09-17 12:00:00', 'legacy_tool', 'h', '{}', '{}', 1, NULL, NULL, NULL);
        """
    )
    conn.commit()
    conn.close()

    store = ProvenanceStore(path, user_id="bob")
    assert store.get("old1") is None  # unowned legacy row: a scoped user must not see it
    store.record(tool="t", inputs={}, result=_result("new1"))
    assert store.get("new1")["user_id"] == "bob"
    store.close()

    unscoped = ProvenanceStore(path)  # local/admin view still sees the old row, unowned
    assert unscoped.get("old1")["user_id"] is None
    unscoped.close()


def test_query_returns_rows_in_insertion_order(tmp_path):
    store = ProvenanceStore(tmp_path / "s.sqlite3")
    ids = [store.record_error(tool="t", inputs={"i": i}, error_text=str(i)) for i in range(8)]
    assert [row["run_id"] for row in store.query(tool="t")] == ids
    store.close()


def test_distance_from_bounds_round_trips_exactly(tmp_path):
    """Set C matches this value exactly; a 4-byte REAL (Postgres) would break it."""
    store = ProvenanceStore(tmp_path / "s.sqlite3")
    store.record(tool="t", inputs={}, result=_result(distance=0.1 + 0.2))
    assert store.get("r1")["distance_from_bounds"] == 0.1 + 0.2
    store.close()


def test_postgres_url_without_psycopg_fails_with_a_clear_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "psycopg", None)  # makes `import psycopg` raise ImportError
    with pytest.raises(RuntimeError, match="holoagent\\[postgres\\]"):
        ProvenanceStore("postgresql://u:p@localhost:5432/db")


@pytest.mark.skipif(
    not os.environ.get("HOLOAGENT_TEST_POSTGRES_URL"),
    reason="set HOLOAGENT_TEST_POSTGRES_URL to a disposable Postgres database to run this",
)
def test_postgres_backend_honors_the_same_contract():
    pytest.importorskip("psycopg")
    store = ProvenanceStore(os.environ["HOLOAGENT_TEST_POSTGRES_URL"], user_id="pg-user")
    store._execute("DELETE FROM runs")
    store._conn.commit()

    parent = store.record(tool="t", inputs={"a": 1}, result=_result("p1", distance=0.1 + 0.2))
    err = store.record_error(tool="t", inputs={"a": 2}, error_text="boom", parent_run_id=parent)

    row = store.get("p1")
    assert row["user_id"] == "pg-user"
    assert row["distance_from_bounds"] == 0.1 + 0.2  # DOUBLE PRECISION, not truncated
    assert store.get(err)["parent_run_id"] == parent
    assert [r["run_id"] for r in store.query(tool="t")] == [parent, err]  # insertion order
    assert store.find_cached("h1") is not None
    assert store.get("nope") is None

    # A failed insert (FK violation) must not poison the connection for the next write.
    with pytest.raises(Exception):
        store.record_error(tool="t", inputs={}, error_text="x", parent_run_id="does-not-exist")
    assert store.record_error(tool="t", inputs={}, error_text="still works") is not None
    store.close()
