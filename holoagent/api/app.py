"""The HTTP API (docs/DEPLOYMENT.md). A thin shell: it constructs an
Orchestrator per request and returns what Orchestrator.answer() already
produces. No orchestration, physics, or provenance logic lives here.

  GET  /health          liveness (no auth, touches nothing; for container probes)
  GET  /ready           readiness (no auth; the databases can be opened)
  GET  /whoami          the authenticated user
  POST /query           run one question through the full orchestrator
  GET  /runs/{run_id}   one provenance record of the caller's own

Everything except /health and /ready needs `Authorization: Bearer <token>`
(holoagent/auth). Every ProvenanceStore built here is SCOPED to the caller,
so a run id belonging to someone else is a 404 (not a 403: no existence
leak), and the query_run_store / compare_runs tools, which read the store the
orchestrator was given, are isolated too. /query is limited per user
(holoagent/api/limits.py) and, if a ResourceLimits is supplied, refuses
oversized tool calls (holoagent/orchestrator/limits.py).

Per-request objects, not shared ones: a ProvenanceStore holds one
connection and is not thread-safe, and endpoints here are plain `def`
(run in FastAPI's threadpool) because Orchestrator.answer() blocks for
seconds to many minutes.
"""

from __future__ import annotations

import json
from typing import Callable

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import holoagent.tools  # noqa: F401  (registers the tool registry the orchestrator reads)
from holoagent.api.limits import LimitExceeded, RequestLimiter
from holoagent.auth.users import User, UserStore
from holoagent.orchestrator.backend import ModelBackend, ModelStep, Turn
from holoagent.orchestrator.limits import ResourceLimits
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
    store_factory: Callable[[str], ProvenanceStore],
    user_store_factory: Callable[[], UserStore],
    backend_factory: Callable[[], ModelBackend],
    *,
    limiter: RequestLimiter | None = None,
    resource_limits: ResourceLimits | None = None,
    max_steps: int = 12,
) -> FastAPI:
    """`store_factory(user_id)` must return a store SCOPED to that user."""
    app = FastAPI(title="HoloAgent", version="0.1.0")
    limiter = limiter or RequestLimiter()

    def unavailable(what: str, exc: Exception) -> HTTPException:
        return HTTPException(status_code=503, detail=f"{what} unavailable: {type(exc).__name__}")

    def open_store(user_id: str) -> ProvenanceStore:
        try:
            return store_factory(user_id)
        except Exception as exc:  # noqa: BLE001 -- any failure to reach the store is "unavailable", not a 500
            raise unavailable("provenance store", exc) from exc

    def current_user(authorization: str | None = Header(default=None)) -> User:
        scheme, _, token = (authorization or "").partition(" ")
        challenge = {"WWW-Authenticate": "Bearer"}
        if scheme.lower() != "bearer" or not token.strip():
            raise HTTPException(status_code=401, detail="missing or malformed bearer token", headers=challenge)
        try:
            users = user_store_factory()
        except Exception as exc:  # noqa: BLE001
            raise unavailable("user store", exc) from exc
        try:
            user = users.authenticate(token.strip())
        finally:
            users.close()
        if user is None:  # unknown, malformed and deactivated are indistinguishable on purpose
            raise HTTPException(status_code=401, detail="invalid or revoked token", headers=challenge)
        return user

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict:
        try:
            user_store_factory().close()
        except Exception as exc:  # noqa: BLE001
            raise unavailable("user store", exc) from exc
        try:
            store_factory("readiness-probe").close()
        except Exception as exc:  # noqa: BLE001
            raise unavailable("provenance store", exc) from exc
        return {"status": "ready"}

    @app.get("/whoami")
    def whoami(user: User = Depends(current_user)) -> dict:
        return {"user_id": user.user_id, "email": user.email}

    def run_query(req: QueryRequest, user: User) -> QueryResponse:
        store = open_store(user.user_id)
        try:
            orchestrator = Orchestrator(
                store, _LazyBackend(backend_factory), max_steps=max_steps, resource_limits=resource_limits
            )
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

    @app.post("/query", response_model=QueryResponse)
    def query(req: QueryRequest, user: User = Depends(current_user)):
        try:
            with limiter.slot(user.user_id):
                return run_query(req, user)
        except LimitExceeded as exc:
            return JSONResponse(
                status_code=429,
                content={"detail": exc.reason},
                headers={"Retry-After": str(exc.retry_after)},
            )

    @app.get("/runs/{run_id}", response_model=RunRecord)
    def get_run(run_id: str, user: User = Depends(current_user)) -> RunRecord:
        store = open_store(user.user_id)
        try:
            row = store.get(run_id)  # scoped: someone else's run_id is simply not found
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
