"""A minimal fake AWS bedrock-runtime server for integration testing.

Implements the routes boto3 calls for the Converse and InvokeModel APIs:
  POST /model/{modelId}/converse                     -> JSON response
  POST /model/{modelId}/converse-stream              -> application/vnd.amazon.eventstream
  POST /model/{modelId}/invoke                       -> Anthropic Messages JSON response
  POST /model/{modelId}/invoke-with-response-stream  -> eventstream of Anthropic events

Responses are deliberately dumb: it echoes the last user message back so tests can assert
on deterministic output, and derives token counts from text length. Requests, however,
are validated the way real Bedrock validates them (``validation.py``): a request real
Bedrock would reject gets the same 400 ``ValidationException`` here. boto3 does not validate
response signatures, so no AWS credentials or signing are needed on this side.

Run standalone:  uvicorn tests.integration.fake_bedrock.app:app --host 0.0.0.0 --port 9099
"""

from __future__ import annotations

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from .eventstream_encoder import encode_converse_stream, encode_invoke_stream
from .validation import BedrockValidationError, validate_request

app = FastAPI(title="fake-bedrock")


def _last_user_text(body: dict) -> str:
    """Extract a representative text from the Converse request for echoing back."""
    messages = body.get("messages", [])
    for msg in reversed(messages):
        if msg.get("role") == "user":
            for block in msg.get("content", []):
                if isinstance(block, dict) and "text" in block:
                    return block["text"]
    return ""


def _reply_text(body: dict) -> str:
    user_text = _last_user_text(body)
    return f"fake-bedrock echo: {user_text}" if user_text else "fake-bedrock reply"


def _token_counts(body: dict, reply: str) -> tuple[int, int]:
    # Cheap deterministic counts: ~1 token / 4 chars, min 1.
    in_chars = sum(
        len(b.get("text", ""))
        for m in body.get("messages", [])
        for b in m.get("content", [])
        if isinstance(b, dict)
    )
    return max(1, in_chars // 4), max(1, len(reply) // 4)


def _has_cache_point(body: dict) -> bool:
    """True if the request carries any Bedrock cachePoint marker.

    TTLLM inserts ``{"cachePoint": {"type": ...}}`` into the system / tools /
    message-content arrays when the client sends Anthropic ``cache_control``.
    Detecting it here lets the fake report cache-read tokens, so the integration
    suite can prove the marker survived the full translate path end-to-end.
    """
    def _scan(items: list) -> bool:
        return any(isinstance(i, dict) and "cachePoint" in i for i in items or [])

    if _scan(body.get("system", [])):
        return True
    tool_cfg = body.get("toolConfig") or {}
    if _scan(tool_cfg.get("tools", [])):
        return True
    for msg in body.get("messages", []):
        if _scan(msg.get("content", [])):
            return True
    return False


def _cache_counts(body: dict, in_tokens: int) -> tuple[int, int]:
    """Return (cache_read, cache_write) the fake should report.

    Deterministic stand-in for Bedrock's behavior: when a cachePoint is present,
    attribute the input tokens to a cache read so tests can assert reads > 0.
    """
    if _has_cache_point(body):
        return in_tokens, 0
    return 0, 0


def _validation_error(exc: BedrockValidationError) -> JSONResponse:
    # Same wire shape as real Bedrock: boto3's rest-json parser reads the code from
    # this header and the message from the body, raising ClientError(ValidationException).
    return JSONResponse(
        status_code=400,
        content={"message": str(exc)},
        headers={"x-amzn-ErrorType": "ValidationException"},
    )


@app.get("/")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/model/{model_id:path}/converse", response_model=None)
async def converse(model_id: str, request: Request) -> dict | JSONResponse:
    body = await request.json()
    try:
        validate_request("Converse", model_id, body)
    except BedrockValidationError as exc:
        return _validation_error(exc)
    reply = _reply_text(body)
    in_tokens, out_tokens = _token_counts(body, reply)
    cache_read, cache_write = _cache_counts(body, in_tokens)
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": reply}]}},
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": in_tokens,
            "outputTokens": out_tokens,
            "cacheReadInputTokens": cache_read,
            "cacheWriteInputTokens": cache_write,
        },
    }


@app.post("/model/{model_id:path}/converse-stream")
async def converse_stream(model_id: str, request: Request) -> Response:
    body = await request.json()
    try:
        validate_request("ConverseStream", model_id, body)
    except BedrockValidationError as exc:
        return _validation_error(exc)
    reply = _reply_text(body)
    in_tokens, out_tokens = _token_counts(body, reply)
    payload = encode_converse_stream(
        reply, input_tokens=in_tokens, output_tokens=out_tokens
    )
    return Response(
        content=payload,
        media_type="application/vnd.amazon.eventstream",
    )


# --- InvokeModel (Anthropic Messages body) ---


def _invoke_text(content) -> list[str]:
    if isinstance(content, str):
        return [content]
    return [b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text"]


def _invoke_reply(body: dict) -> str:
    for msg in reversed(body.get("messages", [])):
        if msg.get("role") == "user":
            texts = [t for t in _invoke_text(msg.get("content")) if t]
            if texts:
                return f"fake-bedrock echo: {texts[0]}"
    return "fake-bedrock reply"


def _invoke_validate(body: dict) -> str | None:
    """The checks real Bedrock makes that the gateway could plausibly get wrong."""
    if body.get("anthropic_version") != "bedrock-2023-05-31":
        return "anthropic_version: must be bedrock-2023-05-31"
    if "model" in body or "stream" in body:
        return "model/stream: Extra inputs are not permitted"
    betas = body.get("anthropic_beta") or []
    for i, m in enumerate(body.get("messages", [])):
        if "output_config" in m and "mid-conversation-output-config-2026-07-01" not in betas:
            return f"messages.{i}.output_config: Extra inputs are not permitted"
    return None


def _invoke_usage(body: dict, reply: str) -> dict:
    texts = [t for b in body.get("system") or [] for t in _invoke_text([b])]
    texts += [t for m in body.get("messages", []) for t in _invoke_text(m.get("content"))]
    in_tokens = max(1, sum(len(t) for t in texts) // 4)
    blocks = list(body.get("system") or []) + list(body.get("tools") or [])
    blocks += [b for m in body.get("messages", []) if isinstance(m.get("content"), list) for b in m["content"]]
    cached = any(isinstance(b, dict) and "cache_control" in b for b in blocks)
    return {
        "input_tokens": 0 if cached else in_tokens,
        "output_tokens": max(1, len(reply) // 4),
        # Same stand-in as Converse: a cache marker turns the input into a cache read.
        "cache_read_input_tokens": in_tokens if cached else 0,
        "cache_creation_input_tokens": 0,
    }


def _invoke_error(message: str) -> JSONResponse:
    return JSONResponse(status_code=400, content={"message": message},
                        headers={"x-amzn-ErrorType": "ValidationException"})


@app.post("/model/{model_id:path}/invoke", response_model=None)
async def invoke(model_id: str, request: Request) -> dict | JSONResponse:
    body = await request.json()
    if error := _invoke_validate(body):
        return _invoke_error(error)
    reply = _invoke_reply(body)
    return {
        "id": "msg_bdrk_fake", "type": "message", "role": "assistant", "model": model_id,
        "content": [{"type": "text", "text": reply}],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": _invoke_usage(body, reply),
    }


@app.post("/model/{model_id:path}/invoke-with-response-stream")
async def invoke_stream(model_id: str, request: Request) -> Response:
    body = await request.json()
    if error := _invoke_validate(body):
        return _invoke_error(error)
    reply = _invoke_reply(body)
    return Response(
        content=encode_invoke_stream(reply, usage=_invoke_usage(body, reply)),
        media_type="application/vnd.amazon.eventstream",
    )
