"""Addressable, replayable run store (TRD §4). Not a log.

Identical input_hash returns the cached result without re-running the twin
(TRD §5.2) — the dominant efficiency win in a research loop with repeated
near-identical queries.

Two backends behind one class and one set of method signatures (every
caller — Orchestrator, the eval harness, T10/T11 — depends on this
contract, so it is unchanged):

  - SQLite (a file path): local dev, tests, single-process use. Default.
  - Postgres (a postgresql:// URL): the shared/deployed path. SQLite is not
    safe for several API processes writing concurrently. Needs the optional
    `psycopg` dependency (`pip install "holoagent[postgres]"`).

A store instance holds ONE connection and is not thread-safe: create one
per request/session (cheap), never share one across threads.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from holoagent.tools.contract import ToolResult

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"

_COLUMNS = (
    "run_id, timestamp, tool, input_hash, inputs_json, outputs_json, "
    "in_validated_region, distance_from_bounds, diagnostic, parent_run_id, user_id"
)
_INSERT = f"INSERT INTO runs ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"


def _is_postgres_url(target: str) -> bool:
    return target.startswith(("postgresql://", "postgres://"))


def _schema_statements() -> list[str]:
    # Strip comments (whole-line AND inline) BEFORE splitting on ';' -- a ';' inside a
    # comment must not be read as a statement boundary. The schema has no '--' in a string literal.
    lines = [ln.split("--", 1)[0] for ln in _SCHEMA_PATH.read_text(encoding="utf-8").splitlines()]
    return [stmt.strip() for stmt in "\n".join(lines).split(";") if stmt.strip()]


class ProvenanceStore:
    def __init__(self, db_path: str | Path, *, user_id: str | None = None):
        """`db_path`: a SQLite file path, or a postgresql:// URL.

        `user_id` stamps every record this instance writes (multi-user
        deployments). Read-side scoping by user is NOT enforced here yet —
        that is the auth/isolation phase; until then, treat a shared store
        as visible to every caller.
        """
        target = str(db_path)
        self._postgres = _is_postgres_url(target)
        self._user_id = user_id

        if self._postgres:
            try:
                import psycopg
            except ImportError as exc:
                raise RuntimeError(
                    'A postgresql:// provenance store needs psycopg: pip install "holoagent[postgres]"'
                ) from exc
            self._conn = psycopg.connect(target)
        else:
            self._db_path = Path(target)
            self._conn = sqlite3.connect(self._db_path)
            self._conn.execute("PRAGMA foreign_keys = ON")

        self._init_schema()

    # -- plumbing ---------------------------------------------------------

    def _execute(self, sql: str, params: tuple = ()):
        if self._postgres:
            sql = sql.replace("?", "%s")  # SQL text here never contains a literal '?'
        cur = self._conn.cursor()
        cur.execute(sql, params)
        return cur

    def _init_schema(self) -> None:
        for stmt in _schema_statements():
            self._execute(stmt)
        # Databases created before user_id existed: add the column in place.
        if self._postgres:
            self._execute("ALTER TABLE runs ADD COLUMN IF NOT EXISTS user_id TEXT")
        else:
            cols = {row[1] for row in self._execute("PRAGMA table_info(runs)").fetchall()}
            if "user_id" not in cols:
                self._execute("ALTER TABLE runs ADD COLUMN user_id TEXT")
        self._execute("CREATE INDEX IF NOT EXISTS idx_runs_user ON runs (user_id)")
        self._conn.commit()

    @staticmethod
    def _now() -> str:
        # Microseconds so ORDER BY timestamp is a usable insertion order on Postgres
        # (unlike SQLite's implicit rowid order, Postgres guarantees none).
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")

    def _insert(self, params: tuple) -> None:
        try:
            self._execute(_INSERT, params)
            self._conn.commit()
        except Exception:
            self._conn.rollback()  # a failed statement must not poison the Postgres transaction
            raise

    @staticmethod
    def _rows_to_dicts(cur) -> list[dict]:
        columns = [d[0] for d in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]

    # -- writes -----------------------------------------------------------

    def record(
        self,
        *,
        tool: str,
        inputs: dict,
        result: ToolResult,
        parent_run_id: str | None = None,
    ) -> str:
        """Persist a tool invocation. Returns the run_id (== result.run_id)."""
        self._insert(
            (
                result.run_id,
                self._now(),
                tool,
                result.input_hash,
                json.dumps(inputs),
                json.dumps(asdict(result), default=str),
                int(result.in_validated_region),
                result.distance_from_bounds,
                result.diagnostic,
                parent_run_id,
                self._user_id,
            )
        )
        return result.run_id

    def record_error(
        self,
        *,
        tool: str,
        inputs: dict,
        error_text: str,
        parent_run_id: str | None = None,
    ) -> str:
        """Persist a FAILED tool invocation. TRD §4: "every tool invocation
        writes a record" -- that includes failures, not just successes.
        Before this existed, a failed call left no trace at all, which
        (a) violated that principle and (b) meant a model quoting a real
        tool's own error message verbatim had no provenance to ground it
        against under Set C, producing false-positive violations on
        legitimate "tool errored" responses (see docs/set_c_matching_rule.md).

        No ToolResult exists for a failure (the tool never got that far),
        so this takes error_text directly rather than a ToolResult. Uses
        sentinel values for the success-shaped columns
        (in_validated_region=False, distance_from_bounds=NULL) since
        neither concept applies to a call that never produced a value --
        outputs_json holds {"error": error_text} instead of an asdict(ToolResult).
        """
        run_id = uuid.uuid4().hex
        self._insert(
            (
                run_id,
                self._now(),
                tool,
                "",  # no input_hash: a failed call has no reproducible-by-hash result to cache
                json.dumps(inputs),
                json.dumps({"error": error_text}),
                0,
                None,
                error_text,
                parent_run_id,
                self._user_id,
            )
        )
        return run_id

    def record_validator_block(
        self,
        *,
        draft_text: str,
        unsupported_tokens: list[str],
        parent_run_id: str | None = None,
    ) -> str:
        """Persist a runtime evidence-validator block: the orchestrator drafted
        an answer, found it contained numeric claims not grounded in this
        session's provenance, and refused to return it (master-prompt §3:
        "the system must... block the answer... record the violation").
        Reuses the same `runs` table as record_error (tool="_evidence_validator")
        rather than a new table, since this is structurally the same thing --
        a provenance-worthy event with no successful ToolResult -- and every
        existing query/get path already works on it for free.
        """
        return self.record_error(
            tool="_evidence_validator",
            inputs={"draft_text": draft_text},
            error_text=f"blocked {len(unsupported_tokens)} unsupported numeric claim(s): {unsupported_tokens}",
            parent_run_id=parent_run_id,
        )

    def record_router_block(self, *, query: str, topic_hint: str) -> str:
        """Persist a router-level Tier C (out-of-scope) short-circuit
        (TRD §1 layer 1, PRD §6 trigger 4): the query was classified as
        general optics / hardware / novel-physics BEFORE the orchestrator
        ever called the model, so there is no draft answer or tool call to
        record -- just the classification decision itself. Reuses the same
        `runs` table as record_error/record_validator_block
        (tool="_router") for the same reason record_validator_block does:
        this is a provenance-worthy event with no ToolResult, and every
        existing query/get path already works on it for free.
        """
        return self.record_error(
            tool="_router",
            inputs={"query": query},
            error_text=f"classified out_of_scope (topic hint: {topic_hint!r}); routed out before any model call",
        )

    # -- reads ------------------------------------------------------------

    def find_cached(self, input_hash: str) -> dict | None:
        """R5 / TRD §5.2: identical input_hash short-circuits re-computation."""
        row = self._execute(
            "SELECT outputs_json FROM runs WHERE input_hash = ? ORDER BY timestamp DESC LIMIT 1",
            (input_hash,),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def get(self, run_id: str) -> dict | None:
        rows = self._rows_to_dicts(self._execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)))
        return rows[0] if rows else None

    def query(self, **filters: object) -> list[dict]:
        """e.g. store.query(tool='get_fit_quality') — simple equality filters only."""
        if not filters:
            where, params = "1=1", ()
        else:
            where = " AND ".join(f"{k} = ?" for k in filters)
            params = tuple(filters.values())
        return self._rows_to_dicts(self._execute(f"SELECT * FROM runs WHERE {where} ORDER BY timestamp", params))

    def close(self) -> None:
        self._conn.close()
