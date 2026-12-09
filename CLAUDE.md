# TTLLM - LLM Gateway

## Important Rules
- **Keep README.md in sync**: When changing configuration options, CLI commands, Docker setup, release process, deployment, or any other topic covered in README.md, update the README to reflect those changes.
- **Keep docs/content-mapping.md in sync**: When changing how a content type is represented internally, added/removed, or handled differently by a provider or input adapter (support/emulate/error/drop), update that file's mapping tables.
- **Check `.localconfig`**: a git-ignored, local-only file at the repo root holding operational knowledge about live sandbox deployments used for testing/analysis against this repo (URLs, admin/login notes, AWS/Bedrock config conventions actually used there, current model catalog, pricing lookup gotchas). Read it before investigating a live sandbox from scratch, and append newly-learned operational details to it as they're discovered so future sessions don't have to re-derive them.

## Project Overview
LLM gateway exposing an Anthropic-compatible API (`POST /v1/messages`), routing requests through a provider-agnostic internal representation to any supported provider (Bedrock via direct boto3 — InvokeModel for Claude, Converse otherwise — OpenAI-compatible via LangChain). Tracks tokens, costs, and maintains audit trails. Supports user management with per-user model access control.

## Tech Stack
- **Language**: Python 3.12+
- **API**: FastAPI + Pydantic v2
- **Database**: PostgreSQL 16 via SQLAlchemy 2.0 (async) + asyncpg
- **Migrations**: Alembic
- **LLM**: LangChain (langchain-core, langchain-aws, langchain-openai)
- **Deployment**: Docker (ECS via Uvicorn, Lambda via Mangum)
- **CLI**: Typer + Rich

## Architecture Principles
- `core/` has **zero framework dependencies** (no FastAPI, no SQLAlchemy) — pure business logic, testable in isolation
- `services/` handles database operations, depends on core + SQLAlchemy
- `api/` is a thin layer composing services via FastAPI dependency injection
- `handlers/` contains deployment adapters (Lambda/ECS) — imports only the app factory
- Anthropic API compatibility is the external contract, but nothing below the API layer is Anthropic-shaped: requests/responses cross a provider-agnostic, API-agnostic internal representation (`core/model.py`). `core/adapters/anthropic.py` converts Anthropic wire JSON ⇄ `InternalRequest`/`InternalResult`; `core/gateway.py` and every `core/providers/*.py` file only ever see internal types, and carry zero dependency on `schemas/anthropic.py`. See `docs/content-mapping.md` for the full mapping between wire formats, the internal model, and each provider's support/emulate/error/drop policy per content type.
- Each provider is a stateless singleton; cost, the provider metadata blob, and the assembled result are owned by a per-request `ProviderState` (`core/providers/`). The gateway treats the state as opaque (`get_cost`/`get_metadata`/`get_response`) — `get_response()` returns the internal-model result (`InternalResult`), not an external wire response; that conversion happens only at the API boundary via the relevant input adapter. There is no shared cost helper — each state computes its own cost from its own fields, so new cost dimensions (cache, server tools, …) live entirely inside a provider.

## Key Commands
```bash
# Development
docker-compose up                    # Start PostgreSQL + API
alembic upgrade head                 # Run migrations
pytest                               # Run tests
uvicorn ttllm.handlers.ecs_entrypoint:app --reload  # Dev server

# CLI (admin operations)
ttllm login [--idp <slug> | --device]   # password / SSO / device code (RFC 8628)
ttllm users list|show|create|update|delete|activate|deactivate
ttllm models list|show|create|update|delete|assign|unassign
ttllm groups list|show|create|update|delete
ttllm tokens list|show|create|delete
ttllm rules list|show|create|update|delete
ttllm quotas list|show|create|update|delete|buckets|reset
ttllm quotas overrides issue|list|revoke   # single-use codes that bypass all quotas for the redeemer
ttllm secrets list|show|create|update|delete
ttllm usage summary|costs [--user] [--email] [--model] [--since] [--until]
ttllm usage by-user [--limit] [--since] [--until]
ttllm audit-logs [--user] [--email] [--model] [--request-id] [--limit] [--preview]
ttllm audit-logs show <request-id> [--all] [--last N] [--full] [--raw]   # prompt + response transcript
ttllm harness run claude|freehand [args...]   # agent harness via the gateway, temp token revoked on exit
ttllm harness configure|unconfigure|status <name>  # persistent setup in the harness's own config (reversible)
ttllm harness list
```

## Configuration
Settings are loaded from YAML config file → environment variables → defaults.

- `TTLLM_CONFIG_FILE` — Path to YAML config file (e.g. `config.yaml`)
- `TTLLM_CONFIG_ENV` — Environment section to load (default: `dev`)

Nested env vars use `__` delimiter (e.g. `TTLLM_DATABASE__URL`, `TTLLM_ENGINE__LOG_REQUEST_BODIES`).

### Config structure (config.yaml)
```yaml
dev:
  database:
    url: "postgresql+asyncpg://..."
    pool_size: 5
  engine:
    cors_origins: ["*"]
    log_request_bodies: false
  auth:
    allowed_redirect_origins:
      - "https://myapp.example.com"
    jwt:
      secret_key: "..."
      algorithm: "HS256"
      access_token_ttl_minutes: 15
    identity_providers:
      entra:
        name: "Entra ID"
        type: "oidc"
        client_id: "..."
  provider:
    default_region: "us-east-1"
```

YAML values support `env://VAR,default` and `secret://arn` resolution patterns.
Local overrides via `local.config.yaml` (git-ignored).

## Project Structure
```
src/ttllm/
├── config.py          # Settings (pydantic-settings)
├── db.py              # Async engine + session factory
├── models/            # SQLAlchemy ORM (users, auth, llm_models, model_assignments, audit_logs, audit_log_bodies, quota)
├── schemas/           # Pydantic v2 (anthropic.py = wire format, auth.py, admin.py, common.py)
├── core/              # Pure logic (permissions, jwt, oidc, device_flow, password, gateway, model, errors, rules, quota, quota_override)
│   ├── model.py        # Internal representation: InternalRequest/InternalResult/InternalChunk, the Part union
│   ├── errors.py        # UnsupportedContentError, ServerToolError
│   ├── adapters/        # Input-API wire format <-> internal representation (anthropic.py, anthropic_stream.py)
│   └── providers/       # base.py (ProviderState/BaseProvider ABCs) + one subpackage per provider:
│       ├── bedrock/      # provider.py (BedrockProvider/BedrockState, per-model API choice via config_json.api), invoke.py (InvokeModel: native Anthropic body, Claude models), converse.py (Converse wire translation), client.py (shared boto3 client cache/executor)
│       └── langchain/    # provider.py (LangChainProvider/LangChainState), translation.py (LangChain message translation), registry.py (ChatOpenAI factory cache)
├── services/          # DB operations (user, auth, device_auth, group, model, audit, usage, rules, quota, quota_override)
├── api/               # FastAPI (app.py, deps.py, auth.py, messages.py, admin.py)
├── handlers/          # Lambda (mangum) + ECS (uvicorn) entrypoints
└── cli/               # Typer CLI (main.py; harness/ = `ttllm harness`, one module per agent harness)
```

## Database
Main tables: `users`, `llm_models`, `model_assignments`, `group_model_assignments`, `audit_logs`, `audit_log_bodies`, `groups`, `group_permissions`, `user_permissions`, `user_groups`, `gateway_tokens`, `refresh_tokens`, `secrets`, `rules`, `quotas`, `quota_buckets`, `quota_reservations`, `quota_overrides`, `oidc_states`, `device_authorizations`
- JWT-based auth with OIDC identity provider support (e.g. Entra ID)
- RBAC via groups and direct user permission assignments
- Gateway tokens are registered in DB for revocation; refresh tokens stored as SHA-256 hashes
- Device code login (RFC 8628): `device_authorizations` holds hashed device/user codes; approval is an authenticated `/auth/device/approve` call from the `/ui` (login-session JWT only), and a successful `/auth/device/token` poll deletes the row (single-use)
- Audit log bodies are in a separate table to keep the main audit table lean (streaming requests persist their assembled response body too, when `log_request_bodies` is on)
- `audit_logs` has two JSONB columns: `metadata_json` (HTTP/client context — client_ip, user_agent) and `provider_metadata` (the provider's blob — raw usage payload, cost breakdown, latency, stop reason). `total_cost` is the authoritative provider-computed total; usage aggregation sums it rather than recomputing.
- Quotas (`docs/quotas.md`) are enforced from `quota_buckets`, not aggregated from the audit log. `reserve` locks buckets in one short transaction committed before the provider call, and `settle` replaces the reservation with actual usage in the audit row's transaction. In-flight usage is always the sum of unexpired `quota_reservations`, never a stored counter
- Quota overrides (`quota_overrides`): single-use codes (hash stored only) issued with `quota.override` and a required reason. Redemption is one conditional UPDATE. While a user has an active override, `_route_request` skips reserve/settle entirely (`NO_LEASE`) and tags the audit row's `metadata_json.quota_override`
- All PKs are UUIDs, all timestamps are timezone-aware
