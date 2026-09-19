"""The HTTP API (docs/DEPLOYMENT.md). A thin shell: it constructs an
Orchestrator per request and returns what Orchestrator.answer() already
produces. No orchestration, physics, or provenance logic lives here.

  GET  /health          liveness (touches nothing; safe for container probes)
  GET  /ready           readiness (the provenance store can be opened)
  POST /query           run one question through the full orchestrator
  GET  /runs/{run_id}   one provenance record

NOT SAFE TO EXPOSE BEYOND LOCALHOST YET: there is no authentication, and
/runs/{id} plus the query_run_store tool see every record in the store. The
multi-user phase (auth, per-user scoping, rate limits, resource bounds) is
what makes a shared deployment acceptable; until then bind to 127.0.0.1.

Per-request objects, not shared ones: a ProvenanceStore holds one
connection and is not thread-safe, and endpoints here are plain `def`
(run in FastAPI's threadpool) because Orchestrator.answer() blocks for
seconds to many minutes.
"""

from __future__ import annotations

import json
from typing import Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import holoagent.tools  # noqa: F401  (registers the tool registry the orchestrator reads)
from holoagent.orchestrator.backend import ModelBackend, ModelStep, Turn
from holoagent.orchestrator.orchestrator import Orchestrator
from holoagent.provenance.store import ProvenanceStore

MAX_QUERY_CHARS = 4000


class BackendUnavailable(RuntimeError):
    """The model backend could not be constructed (e.g. Ollama not reachable)."""


class _LazyBackend:
    """Defers building the model backend until the orchestrator actually needs
    a model step. A Tier C (out-of-scope) query is answered by the router
    without ever calling the model, so it must not fail just because the model
    server is down."""

    def __init__(self, factory: Callable[[], ModelBackend]):
        self._factory = factory
        self._backend: ModelBackend | None = None

    def step(self, system_prompt: str, history: list[Turn], tool_specs: list[dict]) -> ModelStep:
        if self._backend is None:
            try:
                self._backend = self._factory()
            except RuntimeError as exc:
                raise BackendUnavailable(str(exc)) from exc
        return self._backend.step(system_prompt, history, tool_specs)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)


class QueryResponse(BaseModel):
    text: str
    run_ids: list[str]
    error_run_ids: list[str]
    escalated: bool
    validator_blocked: bool
    router_blocked: bool


class RunRecord(BaseModel):
    run_id: str
    timestamp: str
    tool: str
    input_hash: str
    inputs: dict
    outputs: dict
    in_validated_region: bool
    distance_from_bounds: float | None
    diagnostic: str | None
    parent_run_id: str | None
    user_id: str | None


def create_app(
    store_factory: Callable[[], ProvenanceStore],
    backend_factory: Callable[[], ModelBackend],
    *,
    max_steps: int = 12,
) -> FastAPI:
    app = FastAPI(title="HoloAgent", version="0.1.0")

    def open_store() -> ProvenanceStore:
        try:
            return store_factory()
        except Exception as exc:  # noqa: BLE001 -- any failure to reach the store is "unavailable", not a 500
            raise HTTPException(status_code=503, detail=f"provenance store unavailable: {type(exc).__name__}") from exc

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict:
        open_store().close()
        return {"status": "ready"}

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest) -> QueryResponse:
        store = open_store()
        try:
            orchestrator = Orchestrator(store, _LazyBackend(backend_factory), max_steps=max_steps)
            answer = orchestrator.answer(req.query)
        except BackendUnavailable as exc:
            raise HTTPException(status_code=503, detail=f"model backend unavailable: {exc}") from exc
        except OSError as exc:  # includes TimeoutError / URLError from a slow or dropped model server
            raise HTTPException(status_code=504, detail=f"model backend timed out or dropped: {type(exc).__name__}") from exc
        except RuntimeError as exc:  # e.g. max_steps exhausted without a final answer
            raise HTTPException(status_code=502, detail=f"orchestrator did not produce an answer: {exc}") from exc
        finally:
            store.close()
        return QueryResponse(
            text=answer.text,
            run_ids=answer.run_ids,
            error_run_ids=answer.error_run_ids,
            escalated=answer.escalated,
            validator_blocked=answer.validator_blocked,
            router_blocked=answer.router_blocked,
        )

    @app.get("/runs/{run_id}", response_model=RunRecord)
    def get_run(run_id: str) -> RunRecord:
        store = open_store()
        try:
            row = store.get(run_id)
        finally:
            store.close()
        if row is None:
            raise HTTPException(status_code=404, detail="no such run_id")
        return RunRecord(
            run_id=row["run_id"],
            timestamp=row["timestamp"],
            tool=row["tool"],
            input_hash=row["input_hash"],
            inputs=json.loads(row["inputs_json"]),
            outputs=json.loads(row["outputs_json"]),
            in_validated_region=bool(row["in_validated_region"]),
            distance_from_bounds=row["distance_from_bounds"],
            diagnostic=row["diagnostic"],
            parent_run_id=row["parent_run_id"],
            user_id=row["user_id"],
        )

    return app
