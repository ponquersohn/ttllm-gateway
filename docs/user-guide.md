# TTLLM User Guide

This guide walks you through setting up and using the TTLLM gateway -- from first login to making API calls with Claude and other LLMs.

## Prerequisites

- The `ttllm` CLI installed (`pip install ttllm-gateway`)
- A TTLLM gateway URL provided by your administrator
- An account (email/password or SSO credentials)

## 1. Log In

### Password login

```bash
ttllm login --url https://gateway.example.com
```

You will be prompted for your email and password:

```
Email: alice@example.com
Password: ****
Login successful.
```

### SSO login (Entra ID / OIDC)

```bash
ttllm login --idp entra --url https://gateway.example.com
```

This opens your browser to complete authentication with your identity provider. Once complete, the CLI receives your session automatically.

### Device login (SSH / headless machines)

If the machine running the CLI has no browser, for example over SSH or in a container:

```bash
ttllm login --device --url https://gateway.example.com
```

The CLI prints a short code and a link. Open the link in a browser on any device, sign in
(password or SSO), check that the request comes from your machine, and click **Approve**.
The CLI finishes logging in by itself. The code expires after 10 minutes. Deny anything you
didn't start yourself.

### Environment variable

You can set the gateway URL once to avoid passing `--url` every time:

```bash
export TTLLM_URL="https://gateway.example.com"
ttllm login
```

### Session storage

Your session is stored locally at `~/.config/ttllm/session.json`. It contains a short-lived access token that refreshes automatically and a long-lived refresh token.

## 2. Check Your Account

```bash
ttllm whoami
```

Output:

```
User: Alice Smith (alice@example.com)
ID: 550e8400-e29b-41d4-a716-446655440000
Groups: users, engineering

Effective permissions (this token):
  - llm.invoke
  - model.view
  - audit.view
```

## 3. See Available Models

Check which models you have access to:

```bash
ttllm me models
```

Output:

```
My Models
+------------------+----------+
| Name             | Provider |
+------------------+----------+
| claude-opus-4-6  | bedrock  |
| claude-haiku-4-5 | bedrock  |
+------------------+----------+
```

The **Name** column is what you use as the `model` parameter in API requests.

## 4. Create a Gateway Token

Gateway tokens are API keys used to authenticate requests to the `/v1/messages` endpoint. They are separate from your CLI session.

```bash
ttllm me tokens create --label "my-app" --ttl-days 90
```

Output:

```
Token created:
  Token: eyJhbGciOiJIUzI1NiIs...
  ID: 550e8400-e29b-41d4-a716-446655440000
  Permissions: llm.invoke
  Label: my-app
  Expires: 2026-07-09T12:34:56Z
Save this token now -- it will not be shown again.
```

**Copy this token immediately.** It is only displayed once and cannot be retrieved later.

### Token options

| Option | Description | Default |
|---|---|---|
| `--label` | Human-readable name for the token | _(none)_ |
| `--ttl-days` | Lifetime in days (max 365) | 30 |
| `--permissions` | Comma-separated permissions | `llm.invoke` |

### Manage tokens

```bash
ttllm me tokens                 # List your active tokens
ttllm me tokens delete <ID>     # Revoke one of your tokens
```

> **Note:** Admins can also manage tokens for any user via `ttllm tokens list|show|create|delete`.

## 5. Test with the CLI

The quickest way to verify everything works:

```bash
ttllm chat "Hello, what model are you?" \
  --model claude-haiku-4-5 \
  --token "eyJhbGciOiJIUzI1NiIs..."
```

Or set the token as an environment variable:

```bash
export TTLLM_TOKEN="eyJhbGciOiJIUzI1NiIs..."
ttllm chat "Hello!" --model claude-opus-4-6 --usage
```

### Chat options

| Option | Description | Default |
|---|---|---|
| `-m, --model` | Model name (required) | -- |
| `-t, --token` | Gateway token (or `TTLLM_TOKEN` env var) | -- |
| `--url` | Gateway URL (or `TTLLM_URL` env var) | `http://localhost:4000` |
| `--max-tokens` | Maximum tokens in response | 1024 |
| `--no-stream` | Disable streaming | false |
| `--usage` | Show token counts after response | false |

## 6. Use the REST API

The gateway exposes an Anthropic-compatible endpoint at `POST /anthropic/v1/messages`.

### Non-streaming request

```bash
curl -X POST https://gateway.example.com/anthropic/v1/messages \
  -H "x-api-key: eyJhbGciOiJIUzI1NiIs..." \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-haiku-4-5",
    "messages": [{"role": "user", "content": "What is 2+2?"}],
    "max_tokens": 1024
  }'
```

Response:

```json
{
  "id": "msg_abc123",
  "type": "message",
  "role": "assistant",
  "content": [
    {"type": "text", "text": "2 + 2 = 4."}
  ],
  "model": "claude-haiku-4-5",
  "stop_reason": "end_turn",
  "usage": {
    "input_tokens": 12,
    "output_tokens": 8
  }
}
```

### Streaming request

Set `"stream": true` in the request body. The response is a Server-Sent Events stream:

```bash
curl -X POST https://gateway.example.com/anthropic/v1/messages \
  -H "x-api-key: eyJhbGciOiJIUzI1NiIs..." \
  -H "Content-Type: application/json" \
  -d '{
    "model": "claude-haiku-4-5",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 1024,
    "stream": true
  }'
```

### Supported parameters

| Parameter | Type | Required | Description |
|---|---|---|---|
| `model` | string | yes | Model name as shown in `ttllm me models` |
| `messages` | array | yes | List of `{role, content}` message objects |
| `max_tokens` | integer | yes | Maximum tokens in the response |
| `system` | string | no | System prompt |
| `temperature` | float | no | Sampling temperature (0.0 - 1.0) |
| `top_p` | float | no | Nucleus sampling threshold |
| `top_k` | integer | no | Top-k sampling |
| `stop_sequences` | array | no | Sequences that stop generation |
| `stream` | boolean | no | Enable streaming (default: false) |
| `tools` | array | no | Tool definitions for tool use |
| `tool_choice` | object | no | Tool selection strategy |

## 7. Use with the Anthropic SDKs

The gateway is a drop-in replacement for the Anthropic API. Point any Anthropic SDK at it by overriding the base URL and API key.

### Python

```python
from anthropic import Anthropic

client = Anthropic(
    api_key="<your-gateway-token>",
    base_url="https://gateway.example.com/anthropic",
)

message = client.messages.create(
    model="claude-opus-4-6",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello!"}],
)
print(message.content[0].text)
```

### TypeScript / JavaScript

```typescript
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({
  apiKey: "<your-gateway-token>",
  baseURL: "https://gateway.example.com/anthropic",
});

const message = await client.messages.create({
  model: "claude-opus-4-6",
  max_tokens: 1024,
  messages: [{ role: "user", content: "Hello!" }],
});

console.log(message.content[0].text);
```

### Environment variables (works with any SDK)

```bash
export ANTHROPIC_API_KEY="<your-gateway-token>"
export ANTHROPIC_BASE_URL="https://gateway.example.com/anthropic"
```

## 8. Use with Claude Code and other agent harnesses

The quickest way is `ttllm harness`, which uses your `ttllm login` session, so you never handle a token yourself:

```bash
ttllm harness run claude                     # one session, temporary token revoked on exit
ttllm harness configure claude               # make plain `claude` use the gateway (undo: ttllm harness unconfigure claude)
ttllm harness run freehand --model <claude-model>   # Microsoft's Freehand harness, same idea
```

See the README's "Running agent harnesses through the gateway" for every option.

To set Claude Code up by hand instead:

```bash
export ANTHROPIC_API_KEY="<your-gateway-token>"
export ANTHROPIC_BASE_URL="https://gateway.example.com/anthropic"
export CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1
export ANTHROPIC_DEFAULT_OPUS_MODEL="<model-for-opus>"
export ANTHROPIC_DEFAULT_SONNET_MODEL="<model-for-sonnet>"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="<model-for-haiku>"

claude
```

Claude Code will route all requests through the gateway using the models available to your account.

> **Auto mode:** on Bedrock-backed models, the gateway forwards Claude Code's auto-mode `safeguards`, so its safety classifier runs on the server and isn't billed as separate classifier requests. On OpenAI-compatible models, Claude Code shows a notice that the session "isn't eligible" and keeps running its own, billed classifier requests. Auto mode works either way. To turn the notice off on such models, set `CLAUDE_CODE_AUTO_MODE_SERVER=0`.

> **Model discovery:** set `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1` to make Claude Code's `/model` picker query the gateway's `GET /anthropic/v1/models` endpoint and list the models assigned to your account. Without it, Claude Code shows only its built-in model menu (gateway model discovery is gated off for non-first-party hosts), though you can still target any assigned model with `claude --model <name>`.

### Model override variables

| Variable | Description |
|---|---|
| `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY` | Set to `1` to let the `/model` picker discover models from the gateway's `/anthropic/v1/models` endpoint |
| `ANTHROPIC_DEFAULT_OPUS_MODEL` | Model to use for opus (and for Plan Mode) |
| `ANTHROPIC_DEFAULT_SONNET_MODEL` | Model to use for sonnet (and for Plan Mode when not active) |
| `ANTHROPIC_DEFAULT_HAIKU_MODEL` | Model to use for haiku and background functionality |
| `CLAUDE_CODE_SUBAGENT_MODEL` | Model to use for all subagents (overrides per-invocation settings) |

> **Note:** `ANTHROPIC_SMALL_FAST_MODEL` is deprecated in favor of `ANTHROPIC_DEFAULT_HAIKU_MODEL`.

### Persist in settings

Once verified, add the configuration to `.claude/settings.json` (or `.claude/settings.local.json` for personal overrides) using the `"env"` block:

```json
{
  "env": {
    "ANTHROPIC_API_KEY": "<your-gateway-token>",
    "ANTHROPIC_BASE_URL": "https://gateway.example.com/anthropic",
    "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "1",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "<model-for-opus>",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "<model-for-sonnet>",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "<model-for-haiku>"
  }
}
```

## 9. View Usage and Costs

### Web UI

Navigate to `/ui` in your browser and sign in. The **Usage** tab shows:

- **Summary cards** — total requests, input tokens, output tokens, and average latency
- **Cost breakdown table** — per-model request counts, token counts, and cost
- **Date range filter** — pick custom dates or use the quick presets (Last 7 days, Last 30 days, All time)

### Self-service API

You can query your own usage programmatically without admin permissions:

```bash
# Usage summary
curl -H "Authorization: Bearer $TOKEN" \
  https://gateway.example.com/me/usage?since=2026-04-01T00:00:00Z

# Per-model cost breakdown
curl -H "Authorization: Bearer $TOKEN" \
  https://gateway.example.com/me/usage/costs?since=2026-04-01T00:00:00Z
```

Both endpoints accept optional `since` and `until` query parameters (ISO 8601 datetime).

### CLI (self-service)

```bash
ttllm me usage                        # Your usage summary
ttllm me usage --since 2026-04-01     # With date filter
ttllm me usage costs                  # Your cost breakdown by model
ttllm me usage costs --json           # Machine-readable output
```

### Quotas

Your administrator may limit your requests, tokens, or spend. To see the limits that apply to you and how much is left:

```bash
ttllm me quotas
ttllm me quotas --json
```

Or use `GET /me/quotas`. Rules that depend on what a request contains can't be evaluated without a request, so this list is best-effort for those.

When you reach a limit, requests fail with a `429` and a `rate_limit_error`. The `Retry-After` header says how many seconds remain until the limit resets. Responses also carry `x-ttllm-quota-name`, `-limit`, `-remaining`, and `-reset` headers for whichever limit you're closest to.

### CLI (admin — requires usage.view permission)

```bash
ttllm usage summary --since 2026-01-01        # All users
ttllm usage summary --user <ID>                # Specific user
```

### Cost breakdown by model (admin)

```bash
ttllm usage costs --since 2026-04-01
```

### Audit log (recent requests)

```bash
ttllm audit-logs --limit 20
ttllm audit-logs --request-id <id>     # The X-Request-Id header a client got back
ttllm audit-logs --preview             # add the start of each prompt
ttllm audit-logs --email someone@example.com   # one user's requests (case-insensitive)
ttllm audit-logs show <id>             # one request's prompt and response, as a transcript
ttllm audit-logs show <id> --all --full   # every message, nothing truncated
ttllm audit-logs show <id> --raw       # the stored request/response JSON
```

`show` accepts the full request ID or the 8-character prefix from the list. Prompts and
responses are only available when the gateway stores request bodies
(`engine.log_request_bodies`).

Rerouted requests show the model the client asked for, and the rule or quota that moved them,
under the model name.

## 10. Log Out

```bash
ttllm logout
```

This revokes your refresh token on the server and removes the local session file.

## Environment Variables Reference

| Variable | Used by | Default | Description |
|---|---|---|---|
| `TTLLM_URL` | CLI | `http://localhost:4000` | Gateway base URL |
| `TTLLM_TOKEN` | `ttllm chat` | -- | Gateway token for API calls |
| `ANTHROPIC_API_KEY` | SDKs | -- | Gateway token (SDK usage) |
| `ANTHROPIC_BASE_URL` | SDKs | -- | Gateway URL with `/anthropic` suffix |
| `CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY` | Claude Code | -- | Set to `1` so the `/model` picker lists models from the gateway |

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `Not logged in` | No session or expired | Run `ttllm login` |
| `Missing x-api-key or Authorization: Bearer header` | No token in API request | Add an `x-api-key` (or `Authorization: Bearer`) header, or set `TTLLM_TOKEN` |
| `Model 'X' is not available` | No access to that model | Ask your admin to assign the model to your user or group |
| `Could not connect` | Wrong URL or gateway down | Check `TTLLM_URL` and verify the gateway is running |
| `Request timed out` | Slow response from LLM provider | Try again or use a faster model |
