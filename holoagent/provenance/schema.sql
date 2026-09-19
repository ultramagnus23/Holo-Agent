-- Provenance store schema (TRD §4). Shared by the SQLite and Postgres backends
-- (holoagent/provenance/store.py), so keep it to types both accept.
-- Large arrays (phase maps, fields) go on disk, not here —
-- this table stores a path/reference for those, never the raw bytes.

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    timestamp       TEXT NOT NULL,          -- ISO 8601 UTC
    tool            TEXT NOT NULL,          -- tool name from the registry
    input_hash      TEXT NOT NULL,          -- reproducibility key (R5)
    inputs_json     TEXT NOT NULL,          -- JSON-serialized tool inputs
    outputs_json    TEXT NOT NULL,          -- JSON-serialized ToolResult (value may be a path for large arrays)
    in_validated_region INTEGER NOT NULL,   -- 0/1
    distance_from_bounds DOUBLE PRECISION,  -- not REAL: 4-byte in Postgres, would truncate a value Set C matches exactly
    diagnostic      TEXT,
    parent_run_id   TEXT,                   -- reconstructs multi-step chains
    user_id         TEXT,                   -- who wrote it (NULL for single-user/local); read-side scoping is a later phase
    FOREIGN KEY (parent_run_id) REFERENCES runs (run_id)
);

CREATE INDEX IF NOT EXISTS idx_runs_tool ON runs (tool);
CREATE INDEX IF NOT EXISTS idx_runs_input_hash ON runs (input_hash);
CREATE INDEX IF NOT EXISTS idx_runs_parent ON runs (parent_run_id);
