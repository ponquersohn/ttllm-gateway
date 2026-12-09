# TTLLM Gateway

LLM gateway exposing an Anthropic-compatible API (`POST /v1/messages`), routing requests to any supported provider (Bedrock via direct boto3 — InvokeModel for Claude models, Converse for the rest — and OpenAI-compatible via LangChain). Tracks tokens, costs, and maintains audit trails. Supports user management with per-user model access control.

## Supported Features

| Feature | Bedrock | OpenAI-compatible |
|---------|---------|-------------------|
| Text messages | Yes | Yes |
| Multi-turn conversations | Yes | Yes |
| System prompts | Yes | Yes |
| Mid-conversation system messages | Yes³ | Joined into the leading system prompt |
| Streaming (SSE) | Yes | Yes |
| Tool use (client-defined) | Yes | Yes |
| Image inputs (base64) | Yes | Yes (including inside tool results) |
| Document inputs (PDF) | Yes | No — 400 `invalid_request_error`¹ |
| Extended thinking | Yes | Emulated (returned as plain text)¹ |
| Effort (`output_config.effort`, incl. per-message changes) | Yes⁴ | Dropped |
| Token tracking & cost | Yes | Yes |
| Cache token reporting | Yes | No |
| Server-side tools | 501 (not proxied) | 501 (not proxied) |
| `safeguards` (Claude Code auto-mode server-side classifier) | Yes² | Dropped (client-side classifier used) |

¹ Requests are translated through a provider-agnostic internal representation (see
Architecture Note below); when the OpenAI-compatible provider can't faithfully represent a
piece of content it either emulates it with a non-misleading substitute (extended thinking
becomes plain text; an image inside a tool result is passed through as multimodal content —
this used to crash) or returns an explicit 400 rather than silently dropping it (document
inputs, since the model would otherwise answer as if it had read an attachment it never
saw). See `docs/content-mapping.md` for the full per-content-type policy.

² Forwarded natively through InvokeModel (Claude models, by default). On Converse, results
are rekeyed to Converse's tool-use ids by position, because Converse rewrites the ids. See
"Safeguards" in `docs/content-mapping.md`.

³ Kept in place through InvokeModel, so adding one doesn't invalidate the prompt cache. On
Converse (non-Claude models, or `api: converse`) they're appended to the top-level system
prompt, which changes the cached prefix. See "Bedrock Model Config" below.

⁴ InvokeModel forwards it natively, including Claude Code's per-message effort changes (kept
in place, so they don't invalidate the cache). Converse sends the effort that applies to the
current reply at request level.

### Architecture Note

Requests cross a provider-agnostic internal representation (`core/model.py`) rather than
being translated directly between wire formats: the Anthropic input adapter
(`core/adapters/anthropic.py`) converts wire JSON to/from the internal representation once,
and each provider translates the internal representation to/from its own wire format.
Bedrock requests are handled via direct boto3 calls against that internal representation —
no LangChain involved, which keeps latency low and enables native support for extended
thinking, document inputs, and cache token reporting. Claude models use `invoke_model()` /
`invoke_model_with_response_stream()` with the native Anthropic body, so nothing a Claude
client sends has to be rewritten; other models use `converse()` / `converse_stream()`.
OpenAI-compatible providers (Ollama, vLLM, etc.) translate the same internal representation
to/from LangChain messages. Both providers stream through one shared Anthropic SSE encoder
(`core/adapters/anthropic_stream.py`), so the wire protocol is implemented exactly once
regardless of backend. See `docs/content-mapping.md` for the full mapping reference.

## Quick Start

### Prerequisites

- Python 3.12+
- PostgreSQL 16
- Docker (optional)

### Run with Docker Compose

```bash
docker-compose up
```

This starts PostgreSQL and the API on port 8000. Migrations run automatically on container start.

A default admin account is created by the migrations:

- **Email:** `admin@localhost`
- **Password:** value of `TTLLM_ADMIN_PASSWORD` (defaults to `admin`)

Set `TTLLM_ADMIN_PASSWORD` before running migrations to use a custom password. Log in via `ttllm login` and change the password or create a new admin user immediately.

### Run from Docker Image

```bash
# From GitHub Container Registry
docker run -p 8000:8000 \
  -e TTLLM_DATABASE__URL="postgresql+asyncpg://user:pass@host:5432/ttllm" \
  ghcr.io/ponquersohn/ttllm-gateway:latest
```

#### Passing configuration

**Option A** - Mount a config file:

```bash
docker run -p 8000:8000 \
  -v /path/to/config.yaml:/app/config.yaml \
  -e TTLLM_CONFIG_FILE=/app/config.yaml \
  -e TTLLM_CONFIG_ENV=prod \
  ghcr.io/ponquersohn/ttllm-gateway:latest
```

**Option B** - Environment variables only:

```bash
docker run -p 8000:8000 \
  -e TTLLM_DATABASE__URL="postgresql+asyncpg://user:pass@host:5432/ttllm" \
  -e TTLLM_AUTH__JWT__SECRET_KEY="your-secret" \
  -e TTLLM_ENGINE__LISTEN_PORT=8000 \
  -e TTLLM_PROVIDER__DEFAULT_REGION="us-east-1" \
  ghcr.io/ponquersohn/ttllm-gateway:latest
```

The container listens on port 8000 by default (configurable via `engine.listen_port`). Map it to any host port with `-p <host>:<container>`.

#### Debugging failed containers

By default the container exits on error. Set `TTLLM_EXIT_ON_ERROR=false` to keep the container alive after a failure, so you can exec into it for debugging:

```bash
docker run -p 8000:8000 \
  -e TTLLM_EXIT_ON_ERROR=false \
  -e TTLLM_DATABASE__URL="postgresql+asyncpg://user:pass@host:5432/ttllm" \
  ghcr.io/ponquersohn/ttllm-gateway:latest
```

### Install from PyPI

```bash
pip install ttllm-gateway
```

### Run Locally

```bash
pip install -e .
alembic upgrade head
uvicorn ttllm.handlers.ecs_entrypoint:app --reload
```

## Configuration

Settings are resolved in order: YAML config file -> environment variables -> defaults.

| Environment Variable | Description | Default |
|---|---|---|
| `TTLLM_CONFIG_FILE` | Path to YAML config file | _(none)_ |
| `TTLLM_CONFIG_ENV` | Environment section to load | `dev` |
| `TTLLM_DATABASE__URL` | PostgreSQL connection string | `postgresql+asyncpg://ttllm:dev@localhost:5432/ttllm` |
| `TTLLM_ENGINE__LISTEN_PORT` | Server listen port | `8000` |
| `TTLLM_ENGINE__BASE_URL` | External-facing URL (for OAuth callbacks) | `http://localhost:4000` |
| `TTLLM_ENGINE__CORS_ORIGINS` | Allowed CORS origins | `["*"]` |
| `TTLLM_AUTH__JWT__SECRET_KEY` | JWT signing secret | `CHANGE-ME-IN-PRODUCTION` |
| `TTLLM_PROVIDER__DEFAULT_REGION` | AWS region for Bedrock | `us-east-1` |
| `TTLLM_SECRETS__ENCRYPTION_KEY` | Fernet key for encrypting secrets | _(none)_ |

Nested env vars use `__` as delimiter. YAML values support `env://VAR,default` and `secret://arn` resolution patterns. Local overrides via `local.config.yaml` (git-ignored).

### Config file example

```yaml
dev:
  database:
    url: "postgresql+asyncpg://ttllm:dev@localhost:5432/ttllm"
    pool_size: 5
  engine:
    base_url: "http://localhost:8000"
    listen_port: 8000
    cors_origins: ["*"]
    log_request_bodies: false            # store prompts/responses (view with `ttllm audit-logs show`)
    rules_cache_ttl_seconds: 30          # how long each worker caches active rules before reloading
    quota_lock_timeout_ms: 5000          # wait for a quota bucket lock before answering 529
    quota_reservation_ttl_seconds: 900   # when an unfinished request stops counting against a quota
    quota_reservation_retention_seconds: 86400  # when an expired reservation is deleted
  auth:
    allowed_redirect_origins:
      - "https://myapp.example.com"
    jwt:
      secret_key: "dev-secret"
      algorithm: "HS256"
      access_token_ttl_minutes: 15
    identity_providers:
      entra:
        name: "Entra ID"
        type: "oidc"
        client_id: "..."
  provider:
    default_region: "us-east-1"
    allowed_base_urls:                          # regex patterns for custom base_url targets
      - "http://ollama\\..*:11434/v1"
    allow_private_targets: false                # set true to allow private/internal IPs
  secrets:
    encryption_key: "env://TTLLM_SECRETS_ENCRYPTION_KEY"
```

## Rules Engine

The gateway includes a rules engine that evaluates incoming requests before model resolution. Rules are evaluated by weight (highest first); the first matching rule's action is applied.

Rules are managed via the admin API (`/admin/rules`) and CLI (`ttllm rules`). Each worker caches active rules in memory. The worker that serves a create/update/delete reloads immediately; other workers pick up the change within `engine.rules_cache_ttl_seconds` (default 30s), so a write may take up to that long to take effect across all workers.

> 📖 For the full reference — conditions, actions, message templating, and operational notes — see [docs/rules-engine.md](docs/rules-engine.md). For limits on requests, tokens, and spend, see [Quotas](#quotas).

### Permissions

Rules management requires dedicated permissions:

- `rule.view` — List and show rules
- `rule.create` — Create new rules
- `rule.modify` — Update existing rules
- `rule.delete` — Delete rules

### API

```bash
# List rules
GET /admin/rules

# Create a rule
POST /admin/rules

# Get/update/delete a specific rule
GET    /admin/rules/{rule_id}
PATCH  /admin/rules/{rule_id}
DELETE /admin/rules/{rule_id}
```

### CLI

```bash
ttllm rules list
ttllm rules show <name>
ttllm rules create --name <name> --conditions '<json>' --action '<json>' --weight 50
ttllm rules create --name <name> --conditions '<json>' --apply-quota <quota>
ttllm rules update <name> --weight 100 --enabled true
ttllm rules delete <name>
```

### Example: Create a rule via API

```json
POST /admin/rules
{
  "name": "reroute-large-to-haiku",
  "weight": 50,
  "description": "Route large requests to a cheaper model",
  "conditions": {
    "logic": "and",
    "conditions": [
      {"type": "parameter", "field": "model", "operator": "exact", "value": "dynamic_model"},
      {"type": "function", "field": "count_tokens", "operator": "gt", "value": 50000}
    ]
  },
  "action": {"type": "reroute", "target": "claude-haiku"}
}
```

**More examples:**

```json
// Block jailbreak attempts (weight: 100 = high priority)
{
  "name": "block-jailbreak",
  "weight": 100,
  "conditions": {
    "logic": "or",
    "conditions": [
      {"type": "content", "field": "messages", "operator": "regex", "value": "(?i)(ignore previous instructions|DAN mode)"}
    ]
  },
  "action": {"type": "block", "message": "Request rejected: content policy violation"}
}

// Mask SSN patterns in content
{
  "name": "mask-ssn",
  "weight": 80,
  "conditions": {
    "logic": "and",
    "conditions": [
      {"type": "content", "field": "messages", "operator": "regex", "value": "\\d{3}-\\d{2}-\\d{4}"}
    ]
  },
  "action": {"type": "rewrite", "pattern": "\\d{3}-\\d{2}-\\d{4}", "replacement": "[SSN-REDACTED]"}
}

// Attach a quota to everyone in a group
{
  "name": "apply-eng-budget",
  "conditions": {
    "logic": "and",
    "conditions": [
      {"type": "subject", "field": "group", "value": "engineering"}
    ]
  },
  "action": {"type": "apply_quota", "quota_ids": ["<quota id>"]}
}
```

### Condition Types

| Type | Field | Description |
|------|-------|-------------|
| `parameter` | `model`, `max_tokens`, `temperature`, `top_p`, `top_k`, `stream`, `resolved_model` | Match on request parameters. `model` is the name the client sent; `resolved_model` is the model that will serve it — use `resolved_model` for block/reroute/quota rules, since any name a model's `match_pattern` accepts reaches the same model |
| `header` | any header name | Match on HTTP headers (case-insensitive) |
| `content` | `messages` or `system` | Match on message/system text, including text inside tool results, documents, search results and tool-call arguments |
| `function` | `count_tokens`, `message_length`, `keyword_count` | Match on computed values |
| `subject` | `user_id`, `user_email`, `token_id`, `group` | Match on the authenticated caller, which clients can't influence |

### Operators

`exact`, `regex`, `contains`, `in`, `gt`, `lt`, `gte`, `lte`

All conditions support `negate: true` to invert the match.

### Actions

| Action | Fields | Description |
|--------|--------|-------------|
| `reroute` | `target` | Change target model name before resolution |
| `block` | `message`, `status_code` | Reject the request. `status_code` defaults to 403 |
| `allow` | — | Explicitly pass through (skip remaining rules) |
| `rewrite` | `pattern`, `replacement` | Regex replace in message and system content (every place a `content` condition matches, except signed thinking blocks) |
| `apply_quota` | `quota_ids` | Attach [quotas](#quotas). Not terminal: every matching rule applies, and no other rule can skip it |

### Condition Groups

Conditions can be composed with `logic: and` or `logic: or`, and groups can be nested for complex rules.

## Quotas

Quotas limit requests, tokens, or spend per interval. They're defined separately and attached by rules with the `apply_quota` action. For example, to limit every user to $50 a day:

```bash
ttllm quotas create --name daily-spend --measure cost --limit 50 --window day
ttllm rules create --name apply-daily-spend \
  --conditions '{"logic":"and","conditions":[]}' \
  --apply-quota daily-spend
```

- **Windows:** calendar (`hour`, `day`, `week`, `month`, in a timezone), or a session of any length that starts at the first request.
- **Dimensions:** per `user`, `model`, `token`, or any combination; none means one shared budget.
- **Enforcement:** usage is reserved before the provider call, so parallel requests can't get around a limit. `soft` (the default) can overshoot by about one request; `strict` never exceeds the limit.
- **When exceeded:** block (a `429` with an exact `Retry-After`) or reroute to another model.

```bash
ttllm quotas list|show|create|update|delete
ttllm quotas buckets <name>     # current usage per bucket
ttllm quotas reset <name>       # discard all usage
ttllm me quotas                 # your own standing
ttllm quotas overrides issue --duration 4h --code-ttl 1d --reason "..."   # single-use quota override code
ttllm quotas overrides list|revoke
```

A user with the `quota.override` permission can issue a **quota override code**. Whoever enters it in the web UI's Quota tab (the issuer included) is exempt from every quota until the override expires. Each code works once, has a redeem deadline and an override duration, and needs a reason, which is audited. See [Quota overrides](docs/quotas.md#quota-overrides).

Upgrading from the old rolling-window `quota` condition: those rules are disabled by migration 020 and **their limits aren't enforced until recreated**. See the [upgrade notes](docs/quotas.md#upgrading-from-rolling-window-quota-rules).

> 📖 For the full reference, see [docs/quotas.md](docs/quotas.md).

## Secrets Management

Provider credentials (AWS keys, API keys, etc.) can be stored encrypted in the database and
referenced from model configs using `secret://name`. This avoids storing plaintext credentials
in `config_json`.

### Setup

1. Generate an encryption key and add it to your config:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

Add to `config.yaml`:

```yaml
dev:
  secrets:
    encryption_key: "your-generated-key"
```

Or via environment variable: `TTLLM_SECRETS__ENCRYPTION_KEY`.

2. Create secrets:

```bash
ttllm secrets create --name aws-bedrock-key        # prompts for value (hidden)
ttllm secrets create --name aws-bedrock-secret      # prompts for value (hidden)
```

3. Reference secrets in model config:

```bash
ttllm models create \
  --name claude-sonnet \
  --provider bedrock \
  --provider-model-id anthropic.claude-3-sonnet-20240229-v1:0 \
  --config '{"aws_access_key_id":"secret://aws-bedrock-key","aws_secret_access_key":"secret://aws-bedrock-secret","region":"us-west-2"}'
```

At runtime, `secret://` references are resolved transparently before the provider client is created. Secret values are never exposed through the API or CLI.

## OpenAI-Compatible Providers (Ollama, vLLM, etc.)

Any service exposing an OpenAI-compatible `/v1` endpoint (Ollama, vLLM, LiteLLM, etc.) works with the built-in `openai` provider — no dedicated provider needed.

### Setup

1. Whitelist the target URL and enable private-network access in `config.yaml`:

```yaml
dev:
  provider:
    allowed_base_urls:
      - "http://ollama\\.mynetwork\\.internal:11434/v1"
    allow_private_targets: true   # required when the target is on a private network
```

`allowed_base_urls` entries are regex patterns matched with `re.fullmatch`. Metadata endpoints (169.254.169.254, etc.) are always blocked regardless of `allow_private_targets`.

2. Register the model:

```bash
ttllm models create \
  --name llama3-local \
  --provider openai \
  --provider-model-id llama3 \
  --config '{"base_url":"http://ollama.mynetwork.internal:11434/v1","api_key":"unused"}'
```

3. Assign the model to users/groups as usual:

```bash
ttllm models assign llama3-local --user alice
```

Requests to this model are routed through Ollama's OpenAI-compatible API and tracked the same as any other provider.

## Model Name Matching

By default, a request's `model` field must exactly match the `name` of a registered model. For more flexible matching, you can attach a regex pattern to a model via `--match-pattern`:

```bash
ttllm models create \
  --name claude-haiku \
  --provider bedrock \
  --provider-model-id anthropic.claude-haiku-4-5-20241022-v1:0 \
  --match-pattern 'claude-haiku-4\.5.*'
```

Now any request with a model string starting with `claude-haiku-4.5` (e.g. `claude-haiku-4.5-20241022`, `claude-haiku-4.5-latest`) will resolve to this model.

**Rules:**
- Exact name match always takes priority over regex.
- Patterns use Python `re.fullmatch` semantics — the entire model string must match.
- Invalid regex patterns are rejected at creation time.
- To clear a pattern: `ttllm models update <name> --match-pattern ""`

## Display Name

`--name` is the routing key: it must be unique, and it's what clients put in a request's `model` field (and what's echoed back in the response). It is **not** meant to be a friendly label.

For a human-readable label shown in model listings, set `--display-name` separately:

```bash
ttllm models create \
  --name claude-sonnet \
  --display-name "TTLLM - Claude Sonnet" \
  --provider bedrock \
  --provider-model-id anthropic.claude-sonnet-4-20250514-v1:0
```

`display_name` is purely cosmetic — it's rendered by `GET /anthropic/v1/models` (model discovery), `GET /me/models`, and the `ttllm models`/`ttllm me models` CLI tables, and falls back to `--name` when unset. It has no effect on request routing, the rules engine, or quota scoping, all of which continue to match on `name`. Update it any time with `ttllm models update <name> --display-name "..."` (empty string clears it, falling back to `--name` again).

## Model Pricing

Each model carries per-1K-token prices used to compute the cost recorded in audit logs:

```bash
ttllm models create \
  --name claude-sonnet \
  --provider bedrock \
  --provider-model-id anthropic.claude-sonnet-4-20250514-v1:0 \
  --input-cost 0.003 \
  --output-cost 0.015 \
  --cache-read-cost 0.0003 \
  --cache-write-cost 0.00375
```

- `--input-cost` / `--output-cost` — price per 1K fresh input and output tokens.
- `--cache-read-cost` / `--cache-write-cost` — price per 1K prompt-cache read and write tokens (Bedrock). Cache-read tokens are billed at this rate **instead of** the input rate, not in addition to it. When unset (null), cache tokens are billed at the model's **input** rate, so cached prompts can't slip past cost quotas for free. An explicit `0` is respected. Migration `022` converted existing `0` cache prices (the old default) to unset.

All four are also accepted by `ttllm models update` with the same flags. `ttllm models update --reset-cache-costs` unsets both cache prices again (API: send `null` for `cache_read_cost_per_1k` / `cache_write_cost_per_1k`).

To update individual keys within `config_json` without replacing the entire object, pass `--merge-config`:

```bash
ttllm models update claude-sonnet --config '{"region":"eu-west-1"}' --merge-config
```

This shallow-merges the provided keys into the existing config. Without `--merge-config`, `--config` replaces the entire config object.

The total cost of each request is computed by its provider (the cost shape is provider-specific — Bedrock bills input + output + cache read/write) and stored authoritatively on the audit row, alongside a `provider_metadata` JSONB blob holding the raw usage payload and the per-component cost breakdown. Usage aggregation (`ttllm usage summary` / `costs`) sums the stored totals rather than recomputing, so reported costs always match what was recorded — including cache and any future cost dimensions. `ttllm usage summary` reports an overall `total_cost`. Requests denied by a quota are left out of every usage figure and reported separately as `quota_blocked_requests`.

## Bedrock Model Config

Bedrock models accept these keys in `config_json` (all optional):

- `region` — AWS region; falls back to `provider.default_region`.
- `aws_profile` — named profile, or `aws_access_key_id` / `aws_secret_access_key` / `aws_session_token` for explicit credentials (use `secret://` references for the secret values).
- `endpoint_url` — override the Bedrock runtime endpoint. Useful for VPC interface endpoints, LocalStack, or pointing tests at a fake Bedrock server. Omit to use the AWS default endpoint for the region.
- `api` — which Bedrock runtime API to call: `auto` (default), `invoke` or `converse`. `auto` uses **InvokeModel** (the native Anthropic Messages body) when `provider_model_id` contains `anthropic.` — Claude model ids, `us.`/`eu.`/`global.` inference profiles and their ARNs — and **Converse** for everything else. InvokeModel keeps mid-conversation system messages in place (so they don't invalidate the prompt cache), replays redacted thinking, and returns `safeguard_results` keyed by native tool-use ids. Set `invoke` explicitly for an application inference profile ARN, which doesn't name its model. **Upgrade note:** existing Claude models switch from Converse to InvokeModel under `auto`; set `"api": "converse"` to keep the old path. The audit row's `provider_metadata.api` records which API served each request.

```bash
ttllm models create \
  --name claude-sonnet \
  --provider bedrock \
  --provider-model-id anthropic.claude-sonnet-4-20250514-v1:0 \
  --config '{"region":"us-east-1","endpoint_url":"https://bedrock-runtime.us-east-1.amazonaws.com"}'
```

## CLI

Admin operations via the `ttllm` CLI:

```bash
ttllm login [--url URL]              # Email + password login
ttllm login --idp <slug>             # SSO login (opens a local browser)
ttllm login --device                 # Device code login: approve from any browser (SSH/headless)
ttllm status                         # Show server version, status, and config checks
ttllm whoami                         # Show current user, groups, and permissions
ttllm me models                      # List models available to you
ttllm me tokens                      # List your active tokens
ttllm me tokens create               # Create a token for yourself
ttllm me tokens delete <id>          # Revoke one of your tokens
ttllm harness run claude|freehand [args...]   # Run an agent harness via the gateway with a temporary token
ttllm harness configure claude|freehand       # Point the harness's own config at the gateway
ttllm harness unconfigure|status <name>       # Undo configure / show what it set up
ttllm harness list                            # Supported harnesses: installed, configured, token expiry
ttllm users list|show|create|update|delete
ttllm users deactivate|activate <user> # Block/unblock a user (all tokens rejected, login refused)
ttllm models list|show|create|update|delete|assign|unassign
ttllm groups list|show|create|update|delete
ttllm tokens list|show|create|delete
ttllm secrets list|show|create|update|delete
ttllm usage summary|costs [--user] [--email] [--model] [--since] [--until]
ttllm usage by-user [--limit] [--since] [--until]   # usage per user, highest cost first
ttllm reports generate [--user] [--since] [--until] [--format pdf|html] [-o file]  # preview
ttllm audit-logs [--user] [--email] [--model] [--request-id] [--limit] [--preview]
ttllm audit-logs show <request-id> [--all] [--last N] [--full] [--raw]
```

`ttllm audit-logs show` displays one request: its metadata (user, model, reroutes, quota override, tokens, cost, latency, client), then the prompt and the model's response as a transcript. The transcript has the system prompt, tool names, messages with text, thinking, tool calls and tool results, and media as placeholders. It takes the full request ID (the `X-Request-Id` a client got back) or the 8-character prefix the list shows (matched against the latest 200 entries). By default it shows the last 4 messages and truncates long blocks: `--all` / `--last N` show more, `--full` turns off truncation, and `--raw` prints the stored JSON. `--preview` on the list adds the start of each prompt. Prompts and responses are only stored when `engine.log_request_bodies` is `true`. Viewing them requires `audit.view`.

Every command accepts `--json` for machine-readable output instead of formatted tables/text — including mutations (`create`/`update`/`delete`/`assign`/...). Commands that create or update a resource emit the resource object; delete/revoke commands (which return HTTP 204) emit a small status object such as `{"status": "deleted", "id": "..."}`.

`ttllm usage --since/--until` accepts ISO datetimes and relative UTC offsets such as `-24h`, `-7d`, `-30m`, or `-1w`.

`ttllm usage summary` and `costs` can scope to a single user by `--user <id>` or `--email <email>` (the email is resolved server-side; an unknown email returns 404). `ttllm usage by-user` lists usage and cost grouped per user, ordered by total cost descending; pass `--limit N` for the top N spenders.

### Running agent harnesses through the gateway

`ttllm harness` points local agent harnesses at the gateway using your `ttllm login` session. Supported harnesses: `claude` ([Claude Code](https://docs.anthropic.com/en/docs/claude-code)) and `freehand` ([Freehand](https://github.com/microsoft/FreeHand), `pip install freehand-ai`). Every harness has two modes:

- `ttllm harness run <name>`: one launch with a temporary token. Your own config is untouched.
- `ttllm harness configure <name>`: edits the harness's own config, so launching it directly uses the gateway. `ttllm harness unconfigure <name>` undoes it.

Model names must match gateway model names (see [Model Name Matching](#model-name-matching)).

#### `run`

```bash
ttllm harness run claude                          # interactive Claude Code session via the gateway
ttllm harness run claude -p "explain this repo"   # any claude arguments are passed through
ttllm harness run claude --ttl-days 2 --small-model <gateway-model> --keep-env CLAUDE_CONFIG_DIR -- --help
ttllm harness run freehand --model claude-opus-5-5 -p "list the TODOs"
```

`run` mints a temporary `llm.invoke` token (`POST /me/tokens`, label `ttllm harness <name>@<host>`, default lifetime 1 day). It launches the harness as a child process and revokes the token (`DELETE /me/tokens/{id}`) when the child exits. If the revoke fails, it prints the token id so you can run `ttllm me tokens delete <id>`. If the CLI is killed outright, the TTL is the fallback.

Shared options:
- `--ttl-days`: lifetime of the temporary token.
- `--keep-env VAR` (repeatable): keep a variable that would otherwise be stripped.
- `--bin PATH`: the harness executable.

These options must come before the first positional harness argument. Put `--` before harness flags that would otherwise be read by ttllm, such as `--help`.

**Claude Code** gets a scrubbed environment:
- Every `ANTHROPIC_*` and `CLAUDE*` variable, plus `AWS_BEARER_TOKEN_BEDROCK`, is removed so a stray API key or `CLAUDE_CODE_USE_BEDROCK` can't bypass the gateway.
- `ANTHROPIC_BASE_URL` is set to `<gateway>/anthropic`.
- `ANTHROPIC_AUTH_TOKEN` is set to the token. It is sent as `Authorization: Bearer`, which the gateway accepts alongside `x-api-key` and which doesn't trigger Claude Code's "use this API key?" prompt.

Use claude's own `--model <name>` to pick the main model. `--small-model <name>` sets `ANTHROPIC_DEFAULT_HAIKU_MODEL` for background calls.

**Freehand** runs in a throwaway `FREEHAND_HOME`, deleted on exit, so sessions from `run` don't persist. Use `configure` to keep them.
- Your `~/.freehand/config.json` (MCP servers, hooks, ...) is copied in, then overlaid with these settings:
  - `gateway`: `<gateway>/anthropic`, key from `TTLLM_GATEWAY_KEY`.
  - `model` (`--model`, default `claude-opus-5-5`).
  - `session_titles: off`.
  - `model_catalog_url: null`.
  - `shell_environment_policy.ignore_default_excludes: false`. This keeps `*KEY*`/`*TOKEN*`/`*SECRET*` variables, including the gateway token, out of the bash tool's environment. Freehand's own default passes them through.
- `ANTHROPIC_*`, `OPENAI_*` and `AWS_BEARER_TOKEN_BEDROCK` are stripped.
- Freehand picks the wire API from the model name. Only names containing `claude-` use the Anthropic Messages API; other names would go to OpenAI APIs the gateway doesn't serve, so they're rejected.

Freehand has no sandbox: anything it runs can read the token. That's one reason the token is short-lived and revoked on exit.

#### `configure`, `unconfigure`, `status`, `list`

```bash
ttllm harness configure claude [--scope user|project] [--model M] [--small-model M] [--yes]
ttllm harness configure freehand [--model M] [--ttl-days 30] [--yes]
ttllm harness status claude          # what's set, token expiry, anything overriding it (--json)
ttllm harness list                   # all harnesses (--json)
ttllm harness unconfigure claude
```

`configure` shows a diff of the config changes, asks for confirmation (`--yes` skips it), backs up each file it changes (`<file>.ttllm-bak-<timestamp>`), and only sets its own keys. It records each key's previous value in `~/.config/ttllm/harnesses.json`. `unconfigure` puts those keys back and leaves the rest of the file as it is now, so later edits survive, then revokes the token. Re-running `configure` rotates: it undoes the previous configuration first.

- **Claude Code**:
  - **Where it writes:** `~/.claude/settings.json` (`$CLAUDE_CONFIG_DIR` honoured), or `./.claude/settings.local.json` with `--scope project`.
  - **What it sets:** `env.ANTHROPIC_BASE_URL`, optional `env.ANTHROPIC_MODEL` / `env.ANTHROPIC_DEFAULT_HAIKU_MODEL`, and `apiKeyHelper`.
  - **Tokens:** no token is stored in Claude's settings. `apiKeyHelper` runs `ttllm harness token claude`, which prints a 1-day token minted from your login session. That token is cached in `~/.config/ttllm/harness-tokens.json` (0600). Before reusing it, the helper checks that the gateway still accepts it (`GET /anthropic/v1/models`). It is replaced when the gateway rejects it (revoked, user deactivated, `llm.invoke` removed) or when less than 10% of its lifetime is left. If the gateway can't be reached, the cached token is returned as is. Claude Code re-runs the helper every 5 minutes and after any 401/403. If your ttllm session expires, Claude Code's requests fail until you `ttllm login` again.
- **Freehand**:
  - **What it sets:** `gateway`, `model` and `model_catalog_url` in `$FREEHAND_HOME/config.json` (default `~/.freehand`).
  - **Tokens:** Freehand can't fetch keys on demand, so a long-lived token is stored. `configure` mints it (default 30 days) and saves it via `freehand login --key-env TTLLM_GATEWAY_KEY` in Freehand's `auth.json` (0600). `status` warns when less than 3 days are left. Re-run `configure` to rotate it.

`status` also warns when a variable in your shell (`ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL`, `TTLLM_GATEWAY_KEY`, ...) overrides the configuration, or when you're logged in to a different gateway than the one configured.

### Self-Service Endpoints

Any authenticated user (including gateway-only users) can access the `/me` endpoints to discover their available models and manage their own tokens. The `/me/tokens` endpoints require a login-session JWT (password, SSO or device login): a gateway API token is rejected, so a leaked key can't mint new or broader credentials. Likewise, when `POST /admin/tokens` is called with an API token rather than a login session, the new token's permissions must be a subset of the caller's token:

| Endpoint | Description |
|---|---|
| `GET /me` | Current user info, groups, and permissions |
| `GET /me/models` | Models assigned to you (direct + group) |
| `GET /me/tokens` | Your active tokens |
| `POST /me/tokens` | Create a token scoped to your permissions |
| `DELETE /me/tokens/{id}` | Revoke one of your tokens |
| `GET /me/quotas` | Your standing against the quotas that apply to you |
| `GET /me/quota-overrides` | Your active quota overrides |
| `POST /me/quota-overrides/lookup` | Preview a quota override code (login session) |
| `POST /me/quota-overrides/redeem` | Redeem a quota override code (login session) |

### Status Checks

`ttllm status` (and `GET /admin/status`) runs health checks against the current configuration and reports their results:

| Check | Condition | Status |
|---|---|---|
| `encryption_key` | Valid Fernet key configured | `ok` |
| `encryption_key` | Empty or invalid | `error` |
| `jwt_secret` | Custom value | `ok` |
| `jwt_secret` | Still using `CHANGE-ME-IN-PRODUCTION` | `warning` |
| `database` | `SELECT 1` succeeds | `ok` |
| `database` | Connection fails | `error` |

The overall status is `ok` when all checks pass, or `degraded` when any check returns `warning` or `error`.

## Releasing

Releases must be cut from reviewed code: the released commit has to be on `main` or a `release/*` branch. Both are protected (a reviewed PR is required to land code), and the release workflow verifies this before publishing — a release whose commit is not contained in one of those branches fails the publish job. The version is derived automatically from git tags (via `hatch-vcs`), so no source file needs editing.

```bash
make release         # Patch bump (v0.0.1 -> v0.0.2)
make release-minor   # Minor bump (v0.1.0 -> v0.2.0)
make release-major   # Major bump (v1.0.0 -> v2.0.0)
```

After running `make release*`, follow the printed instructions to push the tag and create the GitHub release. Publishing a GitHub release triggers the CI workflow to:

1. **Publish** the Python package to [PyPI](https://pypi.org/project/ttllm-gateway/) (only if the release commit is on `main` or a `release/*` branch)
2. **Build and push** the Docker image to `ghcr.io/ponquersohn/ttllm-gateway`

## Self-Service Web UI

A browser-based UI is available at `/ui` for self-service tasks without needing the CLI or raw API calls.

### Features

- **Login** with email/password or SSO (configured identity providers are detected automatically)
- **View models** assigned to your account
- **Manage tokens** — create new API tokens and revoke existing ones
- **Usage** — your requests, tokens, and costs (costs rounded to cents)
- **Quota** — your current quota buckets (used / in flight / limit, reset time), an override banner while one is active, and a form to apply a quota override code. Users with `quota.override` also get a form to issue codes

### Access

Navigate to `http://localhost:8000/ui` (or your deployed base URL + `/ui`). The UI uses only `/me/` endpoints, except the quota override issue form, which calls `POST /admin/quota-overrides` and is shown only to users holding `quota.override`.

Authentication state is stored in `sessionStorage`, so it is scoped to the browser tab and cleared when the tab is closed.

### Device login approval

`ttllm login --device` (RFC 8628 device code flow) prints a code and a link to
`<base_url>/ui/?device=1&user_code=XXXX-XXXX`. The user signs in to the UI as usual
(password or SSO), checks the requesting client, IP, and user agent, and approves or denies.
The CLI polls and receives the same management tokens a normal login issues.

Endpoints:

- `POST /auth/device/code` (public): `{client_name?}` returns `device_code`, `user_code`, `verification_uri`, `verification_uri_complete`, `expires_in` (600), and `interval` (5)
- `POST /auth/device/token` (public): `{device_code}` returns tokens, or a 400 with error type `authorization_pending`, `slow_down`, `access_denied`, or `expired_token`
- `GET /auth/device/lookup?user_code=` and `POST /auth/device/approve` `{user_code, approve}`: require a login-session JWT; gateway API tokens are rejected

Device and user codes are stored only as SHA-256 hashes in `device_authorizations`, expire after
10 minutes, and can be used once. Verification links are built from `engine.base_url`, so set it
to the public gateway URL.

### Public API

The endpoint `GET /auth/identity-providers` returns the list of configured identity providers (slug, name, type) without requiring authentication. This is used by the UI to render SSO buttons.

## User Guide

For end-user documentation covering login, token creation, API usage, SDK integration, and Claude Code setup, see [docs/user-guide.md](docs/user-guide.md).

## Development

```bash
pip install -e ".[dev]"
pytest                       # unit tests (integration and migration tests are excluded by default)
```

### Migration tests

`tests/migrations/` tests Alembic migrations themselves against a real, disposable Postgres
(spun up per test run via `testcontainers`, not docker-compose) — things unit tests can't
reach because they mock the database entirely: does a migration's data backfill actually
produce the right shape (JSONB round-tripping through the real asyncpg driver, not a sync
one that might hide a serialization bug), do `ON DELETE CASCADE`s actually fire, is
`upgrade → downgrade → upgrade` reversible, and — the single highest-value generic check —
does the live schema after `upgrade head` actually match the SQLAlchemy models
(`Base.metadata`), catching drift between a hand-edited ORM model and its migration.

```bash
pytest -m migrations
```

Needs a local Docker daemon (no docker-compose stack — testcontainers talks to Docker
directly). Runs in its own CI job (`.github/workflows/integration.yml`), never alongside the
rest of the suite: Alembic's `Config` calls `logging.config.fileConfig()` internally, which
reconfigures Python's global logging and would otherwise corrupt other tests' `caplog`
expectations later in the same process.

### Integration tests

End-to-end tests run the real gateway + PostgreSQL + a fake Bedrock server (which speaks the
actual boto3 `converse` / `converse_stream` / `invoke_model` / `invoke_model_with_response_stream`
wire protocol, including AWS event-stream framing)
via docker-compose, then exercise the full flow: create user → create model → assign → mint
token → `POST /v1/messages` (streaming and non-streaming).

```bash
docker compose -f docker-compose.integration.yml up -d --build
pytest tests/integration -m integration     # hits http://localhost:8000
docker compose -f docker-compose.integration.yml down -v
```

The fake Bedrock is reached by the gateway at its compose-internal URL
(`http://fake-bedrock:9099`), configured per-model via `config_json.endpoint_url` (see below).
The fake echoes the last user message back, but validates every request the way real Bedrock
does (`tests/integration/fake_bedrock/validation.py`): against botocore's `bedrock-runtime`
service model, plus semantic rules observed on real Bedrock (document names, text document
sources needing citations, `toolUse`/`toolResult` pairing, ...). A request real Bedrock would
reject gets the same 400 `ValidationException`. Those rules are also unit-tested offline in
`tests/test_fake_bedrock_validation.py`, which checks that requests the gateway builds pass them.
If host port 8000 is busy, set `TTLLM_HOST_PORT` and point the tests at it with
`TTLLM_TEST_BASE_URL`. These tests also run automatically in CI (`.github/workflows/integration.yml`).
