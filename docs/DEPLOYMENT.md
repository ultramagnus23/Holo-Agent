# Deployment (Phase 2: containers + API, local)

Status as of 2026-09-19. **Read "What is and isn't verified" before trusting
any of this.**

## Run it

Without Docker (what has actually been exercised):

```bash
pip install -e ".[api,postgres,dev]"
HOLOAGENT_DB=./runs.sqlite3 python -m uvicorn holoagent.api.main:app --host 127.0.0.1 --port 8000
```

With Docker Compose (API + Postgres; model server on your host):

```bash
OLLAMA_HOST=http://host.docker.internal:11434 docker compose up --build
```

or with an Ollama container (then pull the model once, ~4.7 GB):

```bash
docker compose --profile ollama up --build
docker compose exec ollama ollama pull qwen2.5:7b-instruct
```

HoloForge is a separate repo, supplied as a named build context. Default
`../HoloForge/HoloForge/part2/code`; override with `HOLOFORGE_SRC=<path>`.
The image copies whatever that directory contains — for a reproducible
image, check out a pinned HoloForge commit first.

## Endpoints

| | |
|---|---|
| `GET /health` | liveness, touches nothing |
| `GET /ready` | the provenance store can be opened (503 if not) |
| `POST /query` `{"query": "..."}` | one question through the full orchestrator |
| `GET /runs/{run_id}` | one provenance record |

`/query` errors: 422 bad body (empty, or over 4000 chars), 503 store or model
backend unavailable, 504 model timeout, 502 orchestrator gave up (`max_steps`).
An out-of-scope (Tier C) question is answered by the router and does **not**
need the model server.

## Configuration

`HOLOAGENT_DB` (SQLite path or `postgresql://` URL), `OLLAMA_HOST`,
`OLLAMA_MODEL`, `HOLOFORGE_CODE_PATH` (set inside the image).

## Do not expose this beyond localhost

- **No authentication.** Compose publishes on `127.0.0.1` only, on purpose.
- **No per-user isolation.** `user_id` is stamped on writes but never used to
  filter reads. `GET /runs/{id}` and the `query_run_store` tool see every
  record in the store; with a shared store, `query_run_store` is no longer
  "this session's runs" (it was per-session when each run had its own store).
- No rate limiting and no bound on compute-scaling arguments (`n_x`,
  `n_iters`, sweep sizes). One request can occupy the machine for a long time:
  a default `get_fit_quality` (`n_starts=10`) takes roughly 1,000-1,500 s.
- One provenance connection per request; no pooling yet.

These are the multi-user phase, not oversights.

## What is and isn't verified

| Claim | Status |
|---|---|
| Store: SQLite behaviour, `user_id`, in-place migration of old files, ordering | tested (fast suite) |
| API behaviour incl. error mapping | tested (12 tests, scripted model) |
| API over real HTTP with real Ollama + HoloForge, SQLite store | **exercised**: `/health`, `/ready`, a router-blocked query, a real `check_validity_region` question (52 s), fetching that run back, 404/422 |
| Postgres backend (`tests/test_provenance_backends.py`, needs `HOLOAGENT_TEST_POSTGRES_URL`) | **passed 7/7** against a throwaway native PostgreSQL 18.3 (FK-violation rollback, exact `DOUBLE PRECISION` round trip, insertion order, `user_id`). Compose pins Postgres 16, which has not been run. |
| The API on Postgres | **exercised**: 6 concurrent router-blocked requests + a real model question at once, all rows persisted (6 `_router`, 1 `check_validity_region`), no errors |
| HoloForge trimmed to what the image copies (`holomedia`, `experiments`, `configs`, `data/literature`, `docs`, `README.md`, `CHANGELOG.md`; 1.1 MB) | **works**: fast suite 185 passed / 1 skipped, and the 7 slow physics tests pass, with imports confirmed to resolve to the trimmed copy |
| `docker compose config` | validates |
| `docker build` / `docker compose up` / fast suite inside the image | **not run yet** — Docker Desktop 4.86.0 fails at startup: `initializing Inference manager: … remove …\Docker\run\dockerInference: The file cannot be accessed by the system` (a stale Unix-socket placeholder dated 2026-08-17; Windows error 1920 on read, rename and query). Tried and failed to remove it (`del`, `\\?\` path, .NET `File.Delete`, `Remove-Item`; WSL has no distribution installed; not elevated). Needs an elevated shell or a Docker Desktop reinstall; "Reset to factory defaults" is the destructive option and not needed. |
| Ollama container + model pull | **not run** (never tested; the host-Ollama path is the one exercised) |
