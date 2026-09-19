"""Shared SQLite/Postgres connection plumbing for ProvenanceStore and
UserStore (holoagent/auth/users.py): one place that knows how to open either
backend, translate `?` placeholders for Postgres, and roll back a failed
statement. Internal to holoagent -- not a public surface.

An instance holds ONE connection and is not thread-safe: create one per
request/session (cheap), never share one across threads.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def is_postgres_url(target: str) -> bool:
    return target.startswith(("postgresql://", "postgres://"))


class _Db:
    def __init__(self, target: str | Path):
        target = str(target)
        self._postgres = is_postgres_url(target)
        if self._postgres:
            try:
                import psycopg
            except ImportError as exc:
                raise RuntimeError(
                    'A postgresql:// database needs psycopg: pip install "holoagent[postgres]"'
                ) from exc
            self._conn = psycopg.connect(target)
        else:
            self._db_path = Path(target)
            self._conn = sqlite3.connect(self._db_path)
            self._conn.execute("PRAGMA foreign_keys = ON")

    def _execute(self, sql: str, params: tuple = ()):
        if self._postgres:
            sql = sql.replace("?", "%s")  # SQL text here never contains a literal '?'
        cur = self._conn.cursor()
        cur.execute(sql, params)
        return cur

    def _write(self, sql: str, params: tuple = ()) -> None:
        try:
            self._execute(sql, params)
            self._conn.commit()
        except Exception:
            self._conn.rollback()  # a failed statement must not poison the Postgres transaction
            raise

    @staticmethod
    def _rows_to_dicts(cur) -> list[dict]:
        columns = [d[0] for d in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]

    @staticmethod
    def _now() -> str:
        # Microseconds so ORDER BY timestamp is a usable insertion order on Postgres
        # (unlike SQLite's implicit rowid order, Postgres guarantees none).
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")

    def close(self) -> None:
        self._conn.close()
