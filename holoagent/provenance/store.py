"""Addressable, replayable run store (TRD §4). Not a log.

Identical input_hash returns the cached result without re-running the twin
(TRD §5.2) — the dominant efficiency win in a research loop with repeated
near-identical queries.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict
from pathlib import Path

from holoagent.tools.contract import ToolResult

_SCHEMA_PATH = Path(__file__).parent / "schema.sql"


class ProvenanceStore:
    def __init__(self, db_path: str | Path):
        self._db_path = Path(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA_PATH.read_text())
        self._conn.commit()

    def record(
        self,
        *,
        tool: str,
        inputs: dict,
        result: ToolResult,
        parent_run_id: str | None = None,
    ) -> str:
        """Persist a tool invocation. Returns the run_id (== result.run_id)."""
        self._conn.execute(
            """
            INSERT INTO runs (
                run_id, timestamp, tool, input_hash, inputs_json, outputs_json,
                in_validated_region, distance_from_bounds, diagnostic, parent_run_id
            ) VALUES (?, datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.run_id,
                tool,
                result.input_hash,
                json.dumps(inputs),
                json.dumps(asdict(result), default=str),
                int(result.in_validated_region),
                result.distance_from_bounds,
                result.diagnostic,
                parent_run_id,
            ),
        )
        self._conn.commit()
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
        self._conn.execute(
            """
            INSERT INTO runs (
                run_id, timestamp, tool, input_hash, inputs_json, outputs_json,
                in_validated_region, distance_from_bounds, diagnostic, parent_run_id
            ) VALUES (?, datetime('now'), ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                tool,
                "",  # no input_hash: a failed call has no reproducible-by-hash result to cache
                json.dumps(inputs),
                json.dumps({"error": error_text}),
                0,
                None,
                error_text,
                parent_run_id,
            ),
        )
        self._conn.commit()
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

    def find_cached(self, input_hash: str) -> dict | None:
        """R5 / TRD §5.2: identical input_hash short-circuits re-computation."""
        row = self._conn.execute(
            "SELECT outputs_json FROM runs WHERE input_hash = ? ORDER BY timestamp DESC LIMIT 1",
            (input_hash,),
        ).fetchone()
        return json.loads(row[0]) if row else None

    def get(self, run_id: str) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        columns = [d[0] for d in self._conn.execute("SELECT * FROM runs LIMIT 0").description]
        return dict(zip(columns, row))

    def query(self, **filters: object) -> list[dict]:
        """e.g. store.query(tool='get_fit_quality') — simple equality filters only."""
        if not filters:
            where, params = "1=1", ()
        else:
            where = " AND ".join(f"{k} = ?" for k in filters)
            params = tuple(filters.values())
        rows = self._conn.execute(f"SELECT * FROM runs WHERE {where}", params).fetchall()
        columns = [d[0] for d in self._conn.execute("SELECT * FROM runs LIMIT 0").description]
        return [dict(zip(columns, row)) for row in rows]

    def close(self) -> None:
        self._conn.close()
