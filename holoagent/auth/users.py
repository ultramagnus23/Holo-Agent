"""Users and API tokens.

Design, for a small known group (see docs/DEPLOYMENT.md):

  - Opaque bearer tokens, not passwords/JWTs/cookies. No signing secret to
    manage or leak, no CSRF surface, and revocation is immediate (a JWT
    cannot be revoked before it expires).
  - A token is 256 bits of randomness, so a plain SHA-256 is the right storage
    hash (a slow password hash exists to protect low-entropy secrets, which
    this is not). Only the hash is stored; the token itself is shown once,
    at creation, and cannot be recovered -- only rotated.
  - Lookup is by hash equality in the database. The compared value is the hash
    of a 256-bit secret, so lookup timing reveals nothing usable.
  - Users are created by an operator with database access. Deactivating a user
    keeps the row (their runs still reference user_id) and stops their token
    from authenticating.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import uuid
from dataclasses import dataclass
from pathlib import Path

from holoagent.provenance._db import _Db

TOKEN_PREFIX = "hat_"
_MAX_TOKEN_CHARS = 200  # reject absurd Authorization headers before hashing them
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id     TEXT PRIMARY KEY,
    email       TEXT NOT NULL UNIQUE,
    token_hash  TEXT NOT NULL UNIQUE,
    created_at  TEXT NOT NULL,
    active      INTEGER NOT NULL
)
"""


def generate_token() -> str:
    return TOKEN_PREFIX + secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def normalize_email(email: str) -> str:
    cleaned = email.strip().lower()
    if not _EMAIL_RE.match(cleaned):
        raise ValueError(f"not a valid email address: {email!r}")
    return cleaned


@dataclass(frozen=True)
class User:
    user_id: str
    email: str
    created_at: str
    active: bool


def _to_user(row: dict) -> User:
    return User(row["user_id"], row["email"], row["created_at"], bool(row["active"]))


class UserStore(_Db):
    def __init__(self, db_path: str | Path):
        super().__init__(db_path)
        self._write(_SCHEMA)

    def create_user(self, email: str) -> tuple[User, str]:
        """Returns (user, token). The token is not stored anywhere in the clear:
        this return value is the only time it exists."""
        email = normalize_email(email)
        if self._execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
            raise ValueError(f"a user with email {email!r} already exists")
        token = generate_token()
        user_id = uuid.uuid4().hex
        self._write(
            "INSERT INTO users (user_id, email, token_hash, created_at, active) VALUES (?, ?, ?, ?, 1)",
            (user_id, email, hash_token(token), self._now()),
        )
        return self._get_by_email(email), token

    def _get_by_email(self, email: str) -> User | None:
        rows = self._rows_to_dicts(self._execute("SELECT * FROM users WHERE email = ?", (email,)))
        return _to_user(rows[0]) if rows else None

    def authenticate(self, token: str) -> User | None:
        """The active user this token belongs to, else None."""
        if not isinstance(token, str) or not token.startswith(TOKEN_PREFIX) or len(token) > _MAX_TOKEN_CHARS:
            return None
        rows = self._rows_to_dicts(
            self._execute("SELECT * FROM users WHERE token_hash = ? AND active = 1", (hash_token(token),))
        )
        return _to_user(rows[0]) if rows else None

    def list_users(self) -> list[User]:
        return [_to_user(r) for r in self._rows_to_dicts(self._execute("SELECT * FROM users ORDER BY created_at"))]

    def deactivate(self, email: str) -> bool:
        email = normalize_email(email)
        found = self._get_by_email(email) is not None
        if found:
            self._write("UPDATE users SET active = 0 WHERE email = ?", (email,))
        return found

    def rotate_token(self, email: str) -> str | None:
        """Issue a new token (the old one stops working at once). None if no such user."""
        email = normalize_email(email)
        if self._get_by_email(email) is None:
            return None
        token = generate_token()
        self._write("UPDATE users SET token_hash = ? WHERE email = ?", (hash_token(token), email))
        return token
