# Deployment (Phases 2-3: containers, API, multi-user auth)

Status as of 2026-09-19 (Phase 3 added authentication, per-user isolation and limits). **Read "What is and isn't verified" before trusting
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

## Users and authentication

There is no signup. An operator with database access creates users and hands
each one an API token:

```bash
python -m holoagent.auth create-user alice@example.org   # prints the token ONCE
python -m holoagent.auth list-users                      # never shows tokens
python -m holoagent.auth rotate-token alice@example.org  # old token stops working
python -m holoagent.auth deactivate alice@example.org    # revoke; their runs are kept
```

Clients send `Authorization: Bearer <token>`. Tokens are opaque, 256-bit and
stored only as a SHA-256 hash, so a lost token cannot be recovered, only
rotated. Revocation is immediate (checked against the database on every
request). This is a deliberate simplification of the "JWT or session cookie"
in the original phase plan: no signing secret to leak, no CSRF surface, and
JWTs cannot be revoked before they expire. Unknown, malformed and deactivated
tokens all return the same `401`; if the user database is unreachable the API
fails closed (`503`), never open.

## Endpoints

| | |
|---|---|
| `GET /health` | liveness, no auth, touches nothing |
| `GET /ready` | no auth; both databases can be opened (503 if not) |
| `GET /whoami` | the authenticated user |
| `POST /query` `{"query": "..."}` | one question through the full orchestrator |
| `GET /runs/{run_id}` | one of the caller's own provenance records |

`/query` errors: 401 no/invalid token, 422 bad body (empty, or over 4000
chars), 429 over a limit (with `Retry-After`), 503 store or model backend
unavailable, 504 model timeout, 502 orchestrator gave up (`max_steps`). An
out-of-scope (Tier C) question is answered by the router and does **not** need
the model server.

## Isolation

Every provenance store the API builds is scoped to the caller. Reads
(`get`, `query`, `find_cached`) only see that user's rows, so:

- another user's `run_id` returns `404`, byte-identical to a run that does not
  exist (no existence leak);
- the `query_run_store` and `compare_runs` tools, which read whatever store the
  orchestrator was given, cannot list, fetch or diff anyone else's runs, and a
  cached result is never served across users;
- a store built with no `user_id` is the unscoped local/admin view. The API
  never builds one for a request. Rows written before `user_id` existed have no
  owner and are invisible to every scoped user.

## Limits

Per user, on `POST /query` (in-process; see the replica caveat below):

| setting | default | meaning |
|---|---|---|
| `HOLOAGENT_MAX_CONCURRENT_PER_USER` | 1 | queries one user may run at once |
| `HOLOAGENT_MAX_CONCURRENT_TOTAL` | 4 | queries in flight across all users |
| `HOLOAGENT_QUERIES_PER_MINUTE` | 10 | sliding window per user |

A rejected request costs no rate budget. Separately, `HOLOAGENT_RESOURCE_LIMITS`
(JSON, see `holoagent/orchestrator/limits.py`) makes the orchestrator **refuse
to execute** a tool call that is too big: `n_x` up to 1024, `n_iters` up to
1000, `n_starts` up to 10, sweeps up to 16 values, and an estimated work
product `n_x * n_iters * runs` up to 2,000,000 (one paper-scale 1024 x 800 run
is about 0.8M). The refusal is recorded and the model is told why so it can
retry smaller. It is on in the API and off by default for local research use,
where paper-scale grids are legitimate. Values come from the model, steered by
the user's text, which is why the check sits where tool calls execute rather
than at the HTTP layer.

## Configuration

`HOLOAGENT_DB` (SQLite path or `postgresql://` URL), `OLLAMA_HOST`,
`OLLAMA_MODEL`, `HOLOFORGE_CODE_PATH` (set inside the image).

## Known limits (read before exposing this)

- **Limits do not bound wall-clock time.** An allowed call can still be slow: a
  default `get_fit_quality` (`n_starts=10`) takes roughly 1,000-1,500 s on a
  laptop CPU and passes every argument bound. Real protection is a job queue or
  subprocess with a timeout, which does not exist yet. The concurrency caps
  limit how many such calls run at once, not how long one runs.
- **Request limits are per process.** With N API replicas the ceilings are N
  times higher. Run one replica, or add a shared counter first.
- **No brute-force throttling on tokens.** Tokens are 256-bit random, so
  guessing is not feasible, but repeated failed attempts are not rate limited.
- **Terminate TLS in front of this.** The API speaks plain HTTP and a bearer
  token in the clear is a password. Compose publishes on `127.0.0.1` only.
- Rows written before `user_id` existed are ownerless and unreadable by any
  user; an operator can read them with an unscoped store.
- One provenance connection per request; no pooling yet.

## What is and isn't verified

| Claim | Status |
|---|---|
| Store: SQLite behaviour, `user_id`, in-place migration of old files, ordering | tested (fast suite) |
| API behaviour incl. error mapping | tested (12 tests, scripted model) |
| API over real HTTP with real Ollama + HoloForge, SQLite store | **exercised**: `/health`, `/ready`, a router-blocked query, a real `check_validity_region` question (52 s), fetching that run back, 404/422 |
| Postgres backend (`tests/test_provenance_backends.py`, needs `HOLOAGENT_TEST_POSTGRES_URL`) | **passed 7/7** against a throwaway native PostgreSQL 18.3 (FK-violation rollback, exact `DOUBLE PRECISION` round trip, insertion order, `user_id`). Compose pins Postgres 16, which has not been run. |
| The API on Postgres | **exercised**: 6 concurrent router-blocked requests + a real model question at once, all rows persisted (6 `_router`, 1 `check_validity_region`), no errors |
| HoloForge trimmed to what the image copies (`holomedia`, `experiments`, `configs`, `data/literature`, `docs`, `README.md`, `CHANGELOG.md`; 1.1 MB) | **works**: fast suite 185 passed / 1 skipped, and the 7 slow physics tests pass, with imports confirmed to resolve to the trimmed copy |
| Auth, isolation, limits: 32 new tests (plus the 12 API tests reworked for auth), and **each control mutation-checked** (disabling the scope filter, the auth check, the active flag, the request limiter, or the resource check each makes the suite fail) | tested |
| Real uvicorn + real Ollama, real users made with the CLI | **exercised**: 401 without/with a bad token; a real model query; Alice's second concurrent query got `429` + `Retry-After: 10` while Bob's was served; Alice read her own run (`200`) and Bob got a `404` identical to a nonexistent run; deactivating Bob returned `401` on the already-running server |
| Auth / limits on **Postgres** | **not run** (the Postgres run above was Phase 2, before auth) |
| `docker compose config` | validates |
| `docker build` / `docker compose up` / fast suite inside the image | **not run yet** — Docker Desktop 4.86.0 fails at startup: `initializing Inference manager: … remove …\Docker\run\dockerInference: The file cannot be accessed by the system` (a stale Unix-socket placeholder dated 2026-08-17; Windows error 1920 on read, rename and query). Tried and failed to remove it (`del`, `\\?\` path, .NET `File.Delete`, `Remove-Item`; WSL has no distribution installed; not elevated). Needs an elevated shell or a Docker Desktop reinstall; "Reset to factory defaults" is the destructive option and not needed. |
| Ollama container + model pull | **not run** (never tested; the host-Ollama path is the one exercised) |
