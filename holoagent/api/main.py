"""Env-configured entry point:  uvicorn holoagent.api.main:app

  HOLOAGENT_DB   SQLite path or postgresql:// URL   (default ./holoagent_runs.sqlite3)
  OLLAMA_HOST    Ollama base URL                     (default http://localhost:11434)
  OLLAMA_MODEL   model tag                           (default qwen2.5:7b-instruct)
"""

import os

from holoagent.api.app import create_app
from holoagent.orchestrator.ollama_backend import DEFAULT_OLLAMA_HOST, DEFAULT_OLLAMA_MODEL, OllamaBackend
from holoagent.provenance.store import ProvenanceStore


def _store() -> ProvenanceStore:
    return ProvenanceStore(os.environ.get("HOLOAGENT_DB", "holoagent_runs.sqlite3"))


def _backend() -> OllamaBackend:
    return OllamaBackend(
        model=os.environ.get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        host=os.environ.get("OLLAMA_HOST", DEFAULT_OLLAMA_HOST),
    )


app = create_app(_store, _backend)
