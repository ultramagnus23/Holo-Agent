"""Env-configured entry point:  uvicorn holoagent.api.main:app

  HOLOAGENT_DB   SQLite path or postgresql:// URL   (default ./holoagent_runs.sqlite3)
  OLLAMA_HOST    Ollama base URL                     (default http://localhost:11434)
  OLLAMA_MODEL   model tag                           (default qwen2.5:7b-instruct)
  HOLOAGENT_MAX_CONCURRENT_PER_USER  (default 1)    HOLOAGENT_MAX_CONCURRENT_TOTAL  (default 4)
  HOLOAGENT_QUERIES_PER_MINUTE       (default 10)   HOLOAGENT_RESOURCE_LIMITS       (JSON; see orchestrator/limits.py)

Users are created with:  python -m holoagent.auth create-user EMAIL
"""

import os

from holoagent.api.app import create_app
from holoagent.api.limits import RequestLimiter
from holoagent.auth.users import UserStore
from holoagent.orchestrator.limits import ResourceLimits
from holoagent.orchestrator.ollama_backend import DEFAULT_OLLAMA_HOST, DEFAULT_OLLAMA_MODEL, OllamaBackend
from holoagent.provenance.store import ProvenanceStore


def _db() -> str:
    return os.environ.get("HOLOAGENT_DB", "holoagent_runs.sqlite3")


def _store(user_id: str) -> ProvenanceStore:
    return ProvenanceStore(_db(), user_id=user_id)  # always scoped: never an unscoped store per request


def _users() -> UserStore:
    return UserStore(_db())


def _backend() -> OllamaBackend:
    return OllamaBackend(
        model=os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        host=os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
    )


app = create_app(
    _store,
    _users,
    _backend,
    limiter=RequestLimiter(
        max_concurrent_per_user=int(os.environ.get("HOLOAGENT_MAX_CONCURRENT_PER_USER", "1")),
        max_concurrent_total=int(os.environ.get("HOLOAGENT_MAX_CONCURRENT_TOTAL", "4")),
        max_per_minute=int(os.environ.get("HOLOAGENT_QUERIES_PER_MINUTE", "10")),
    ),
    resource_limits=ResourceLimits.from_env(),
)
