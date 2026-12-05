"""Bedrock InvokeModel integration for Anthropic models -- the native Messages body.

Translates between the internal representation (``ttllm.core.model``) and the Anthropic
Messages body that Bedrock's InvokeModel / InvokeModelWithResponseStream accept for Claude
models (``anthropic_version: bedrock-2023-05-31``). Builds and reads plain dicts: it carries
no dependency on the gateway's own Anthropic wire schema (``ttllm.schemas.anthropic``),
which is the *input* contract, not this provider's upstream one.

Unlike Converse, this body can express everything a Claude client sends, so content passes
through unchanged: mid-conversation system messages (and their per-message effort changes)
stay in place, so the cached prefix doesn't change when one is added; ``cache_control`` sits
on the block itself; redacted thinking is
replayed, tool-use ids are native (``safeguard_results`` need no remapping), and document
names aren't mangled.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, AsyncIterator

from ttllm.core.anthropic_citations import citation_from_wire, citation_to_wire
from ttllm.core.errors import ServerToolError, UnsupportedContentError
from ttllm.core.model import (
    ChunkKind,
    DocumentPart,
    ImagePart,
    InternalChunk,
    InternalMessage,
    InternalRequest,
    InternalResult,
    InternalUsage,
    Part,
    RedactedThinkingPart,
    SearchResultPart,
    ServerToolCallPart,
    ServerToolResultPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolResultPart,
    ToolSpec,
)
from ttllm.core.providers.bedrock.client import (
    _BEDROCK_EXECUTOR,
    SAFEGUARDS_BETA,
    _aiter_event_stream,
    get_boto3_client,
)

logger = logging.getLogger(__name__)

ANTHROPIC_VERSION = "bedrock-2023-05-31"
# Beta that gates ``output_config`` on a ``role: "system"`` message (per-message effort).
# Implied by the content, like ``SAFEGUARDS_BETA``, since the gateway doesn't forward the
# caller's ``anthropic-beta`` header. Mid-conversation system messages themselves need no
# beta.
MID_CONVERSATION_OUTPUT_CONFIG_BETA = "mid-conversation-output-config-2026-07-01"

_SERVER_TOOL_MESSAGE = (
    "Server-side tools cannot be proxied through the Bedrock provider. "
    "Remove server tool content and handle it client-side."
)

# --- Request: internal -> Anthropic body ---


def _with_cache(block: dict[str, Any], part: Any) -> dict[str, Any]:
    if part.cache_control:
        # The internal model doesn't carry a TTL yet, so this is the 5-minute default.
        block["cache_control"] = {"type": "ephemeral"}
    return block


def _text_block(part: TextPart) -> dict[str, Any]:
    block: dict[str, Any] = {"type": "text", "text": part.text}
    # Citations on a replayed assistant text block. Web-search citations carry an
    # ``encrypted_index`` the gateway never had, so they can't be replayed faithfully.
    citations = [citation_to_wire(c) for c in part.citations or [] if c.kind != "web"]
    if citations:
        block["citations"] = citations
    return _with_cache(block, part)


def _image_block(part: ImagePart) -> dict[str, Any]:
    return _with_cache(
        {"type": "image", "source": {"type": "base64", "media_type": part.media_type, "data": part.data}},
        part,
    )


def _document_block(part: DocumentPart) -> dict[str, Any]:
    if part.source_kind == "text":
        source: dict[str, Any] = {"type": "text", "media_type": part.media_type or "text/plain",
                                  "data": part.text or ""}
    elif part.source_kind == "content":
        inner = [
            _text_block(p) if isinstance(p, TextPart) else _image_block(p) for p in part.content or []
        ]
        source = {"type": "content", "content": inner}
    else:
        source = {"type": "base64", "media_type": part.media_type, "data": part.data}
    block: dict[str, Any] = {"type": "document", "source": source}
    if part.title:
        block["title"] = part.title
    if part.context:
        block["context"] = part.context
    if part.citations:
        block["citations"] = {"enabled": True}
    return _with_cache(block, part)


def _search_result_block(part: SearchResultPart) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "search_result",
        "source": part.source,
        "title": part.title,
        "content": [{"type": "text", "text": t.text} for t in part.content],
    }
    if part.citations:
        block["citations"] = {"enabled": True}
    return _with_cache(block, part)


def _tool_result_inner_block(part: TextPart | ImagePart | DocumentPart | SearchResultPart) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return _text_block(part)
    if isinstance(part, ImagePart):
        return _image_block(part)
    if isinstance(part, DocumentPart):
        return _document_block(part)
    return _search_result_block(part)


def _part_to_block(part: Part) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return _text_block(part)
    if isinstance(part, ImagePart):
        return _image_block(part)
    if isinstance(part, DocumentPart):
        return _document_block(part)
    if isinstance(part, SearchResultPart):
        return _search_result_block(part)
    if isinstance(part, ToolCallPart):
        return _with_cache({"type": "tool_use", "id": part.id, "name": part.name, "input": part.input}, part)
    if isinstance(part, ToolResultPart):
        block: dict[str, Any] = {
            "type": "tool_result",
            "tool_use_id": part.tool_call_id,
            "content": [_tool_result_inner_block(p) for p in part.content],
        }
        if part.is_error:
            block["is_error"] = True
        return _with_cache(block, part)
    # Thinking blocks can't carry cache_control on the Anthropic API.
    if isinstance(part, ThinkingPart):
        return {"type": "thinking", "thinking": part.text, "signature": part.signature}
    if isinstance(part, RedactedThinkingPart):
        return {"type": "redacted_thinking", "data": part.data}
    if isinstance(part, (ServerToolCallPart, ServerToolResultPart)):
        raise ServerToolError(_SERVER_TOOL_MESSAGE)
    raise UnsupportedContentError(f"Content of type {part.type!r} is not supported by the Bedrock provider.")


def _message_to_wire(msg: InternalMessage) -> dict[str, Any]:
    out: dict[str, Any] = {"role": msg.role, "content": [_part_to_block(p) for p in msg.content]}
    if msg.role == "system" and msg.effort is not None:
        out["output_config"] = {"effort": msg.effort}
    return out


def _tool_to_wire(tool: ToolSpec) -> dict[str, Any]:
    block: dict[str, Any] = {"name": tool.name, "input_schema": {"type": "object", **tool.input_schema}}
    if tool.description:
        block["description"] = tool.description
    return _with_cache(block, tool)


def build_invoke_body(request: InternalRequest) -> dict[str, Any]:
    """Build the InvokeModel request body (the same for streaming and non-streaming)."""
    if request.server_tools:
        raise ServerToolError(
            "Server-side tools cannot be proxied through the Bedrock provider. "
            "Remove server tool definitions and handle them client-side."
        )

    body: dict[str, Any] = {
        "anthropic_version": ANTHROPIC_VERSION,
        "max_tokens": request.max_tokens,
        "messages": [_message_to_wire(m) for m in request.messages],
    }
    betas: list[str] = []
    if any(m.role == "system" and m.effort is not None for m in request.messages):
        betas.append(MID_CONVERSATION_OUTPUT_CONFIG_BETA)

    if request.system:
        body["system"] = [_text_block(p) for p in request.system]
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.top_p is not None:
        body["top_p"] = request.top_p
    if request.top_k is not None:
        body["top_k"] = request.top_k
    if request.stop_sequences:
        body["stop_sequences"] = request.stop_sequences
    if request.tools:
        body["tools"] = [_tool_to_wire(t) for t in request.tools]
    if request.tool_choice:
        choice: dict[str, Any] = {"type": request.tool_choice.mode}
        if request.tool_choice.mode == "tool":
            choice["name"] = request.tool_choice.tool_name
        body["tool_choice"] = choice
    if request.thinking and request.thinking.enabled:
        if request.thinking.type == "adaptive":
            body["thinking"] = {"type": "adaptive"}
        else:
            body["thinking"] = {"type": "enabled", "budget_tokens": request.thinking.budget_tokens}
    if request.effort is not None:
        body["output_config"] = {"effort": request.effort}
    if request.safeguards:
        body["safeguards"] = request.safeguards
        betas.append(SAFEGUARDS_BETA)
    if betas:
        body["anthropic_beta"] = betas
    return body


# --- Response: Anthropic body -> internal ---

_STOP_REASON_MAP = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "stop_sequence": "stop_sequence",
    "refusal": "refusal",
    # A server-tool loop hit its iteration limit; the turn is over as far as a client
    # without server tools is concerned.
    "pause_turn": "end_turn",
    "model_context_window_exceeded": "max_tokens",
}


def _map_stop_reason(reason: str | None) -> str:
    return _STOP_REASON_MAP.get(reason or "end_turn", "end_turn")


def _citations(raw: list[dict[str, Any]] | None) -> list | None:
    if not raw:
        return None
    return [c for c in (citation_from_wire(d) for d in raw) if c is not None] or None


def _block_to_part(block: dict[str, Any]) -> Part:
    kind = block.get("type")
    if kind == "text":
        return TextPart(text=block.get("text", ""), citations=_citations(block.get("citations")))
    if kind == "tool_use":
        return ToolCallPart(id=block["id"], name=block["name"], input=block.get("input") or {})
    if kind == "thinking":
        return ThinkingPart(text=block.get("thinking", ""), signature=block.get("signature", ""))
    if kind == "redacted_thinking":
        return RedactedThinkingPart(data=block.get("data", ""))
    # Server tools are rejected on the way in, so nothing else should come back; keep the
    # payload visible rather than dropping it.
    return TextPart(text=json.dumps(block))


def _usage(raw: dict[str, Any]) -> InternalUsage:
    return InternalUsage(
        input_tokens=raw.get("input_tokens") or 0,
        output_tokens=raw.get("output_tokens") or 0,
        cache_read_tokens=raw.get("cache_read_input_tokens") or 0,
        cache_write_tokens=raw.get("cache_creation_input_tokens") or 0,
    )


def parse_invoke_response(body: dict[str, Any]) -> InternalResult:
    """Convert an InvokeModel response body (an Anthropic ``Message``) into an ``InternalResult``."""
    parts = [_block_to_part(b) for b in body.get("content") or []] or [TextPart(text="")]
    return InternalResult(
        content=parts,
        stop_reason=_map_stop_reason(body.get("stop_reason")),
        usage=_usage(body.get("usage") or {}),
        safeguard_results=body.get("safeguard_results"),
    )


async def invoke_raw(request: InternalRequest, llm_model: Any) -> dict[str, Any]:
    """Run the blocking InvokeModel call on the executor; return the decoded response body."""
    client = get_boto3_client(llm_model)
    body = json.dumps(build_invoke_body(request))

    def _call() -> dict[str, Any]:
        response = client.invoke_model(
            modelId=llm_model.provider_model_id,
            body=body,
            contentType="application/json",
            accept="application/json",
        )
        return json.loads(response["body"].read())

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_BEDROCK_EXECUTOR, _call)


# --- Streaming ---


def _start_part(block: dict[str, Any]) -> Part:
    """The empty part that opens a streamed content block."""
    kind = block.get("type")
    if kind == "tool_use":
        return ToolCallPart(id=block.get("id", ""), name=block.get("name", ""), input={})
    if kind == "thinking":
        return ThinkingPart(text="", signature="")
    if kind == "redacted_thinking":
        return RedactedThinkingPart(data=block.get("data", ""))
    return TextPart(text=block.get("text", ""))


def _assembled_to_parts(assembled: dict[int, dict[str, Any]]) -> list[Part]:
    """Rebuild internal parts from the per-index builders accumulated while streaming."""
    parts: list[Part] = []
    for idx in sorted(assembled):
        b = assembled[idx]
        kind = b["type"]
        if kind == "tool_use":
            raw = b.get("input_json", "")
            try:
                parsed = json.loads(raw) if raw else {}
            except (ValueError, TypeError):
                parsed = {}
            parts.append(ToolCallPart(id=b.get("id", ""), name=b.get("name", ""), input=parsed))
        elif kind == "thinking":
            parts.append(ThinkingPart(text=b.get("thinking", ""), signature=b.get("signature", "")))
        elif kind == "redacted_thinking":
            parts.append(RedactedThinkingPart(data=b.get("data", "")))
        else:
            parts.append(TextPart(text=b.get("text", ""), citations=b.get("citations") or None))
    return parts


class InvokeStreamError(RuntimeError):
    """An ``error`` event inside the InvokeModel response stream."""


async def stream_invoke_chunks(
    request: InternalRequest,
    llm_model: Any,
    request_id: uuid.UUID,
    state: Any = None,
) -> AsyncIterator[InternalChunk]:
    """Stream an InvokeModelWithResponseStream response as internal chunks.

    Each stream event's ``chunk.bytes`` is one Anthropic streaming event as JSON, so block
    indices, ids and deltas map one to one. ``state`` (e.g. ``BedrockState``) is an optional
    sink for the final token counts, raw usage, assembled parts and stop reason.
    """
    client = get_boto3_client(llm_model)
    body = json.dumps(build_invoke_body(request))
    loop = asyncio.get_running_loop()

    try:
        response = await loop.run_in_executor(
            _BEDROCK_EXECUTOR,
            lambda: client.invoke_model_with_response_stream(
                modelId=llm_model.provider_model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            ),
        )
    except Exception as exc:
        logger.exception("Bedrock InvokeModel stream failed for request %s", request_id)
        if state is not None:
            state.error = exc
        yield InternalChunk(kind=ChunkKind.ERROR, error_message=str(exc))
        return

    stream = response.get("body")
    if not stream:
        exc = RuntimeError("No stream in response")
        logger.error("Bedrock InvokeModel stream failed for request %s: no stream in response", request_id)
        if state is not None:
            state.error = exc
        yield InternalChunk(kind=ChunkKind.ERROR, error_message=str(exc))
        return

    usage_raw: dict[str, Any] = {}
    stop_reason = "end_turn"
    safeguard_results: list[dict[str, Any]] | None = None
    assembled: dict[int, dict[str, Any]] = {}
    open_blocks: set[int] = set()

    try:
        async for event in _aiter_event_stream(stream, loop):
            chunk = event.get("chunk")
            if not chunk:
                continue
            data = json.loads(chunk["bytes"])
            kind = data.get("type")

            if kind == "message_start":
                usage_raw.update((data.get("message") or {}).get("usage") or {})

            elif kind == "content_block_start":
                idx = data.get("index", 0)
                block = data.get("content_block") or {}
                part = _start_part(block)
                builder: dict[str, Any] = {"type": block.get("type", "text")}
                if isinstance(part, ToolCallPart):
                    builder.update(id=part.id, name=part.name, input_json="")
                elif isinstance(part, RedactedThinkingPart):
                    builder["data"] = part.data
                elif isinstance(part, TextPart):
                    builder["text"] = part.text
                assembled[idx] = builder
                open_blocks.add(idx)
                yield InternalChunk(kind=ChunkKind.BLOCK_START, index=idx, part=part)

            elif kind == "content_block_delta":
                idx = data.get("index", 0)
                delta = data.get("delta") or {}
                dtype = delta.get("type")
                b = assembled.setdefault(idx, {"type": "text"})
                if dtype == "text_delta":
                    b["text"] = b.get("text", "") + delta.get("text", "")
                    yield InternalChunk(kind=ChunkKind.TEXT_DELTA, index=idx, text=delta.get("text", ""))
                elif dtype == "input_json_delta":
                    b["input_json"] = b.get("input_json", "") + delta.get("partial_json", "")
                    yield InternalChunk(kind=ChunkKind.TOOL_ARGS_DELTA, index=idx,
                                        partial_json=delta.get("partial_json", ""))
                elif dtype == "thinking_delta":
                    b["thinking"] = b.get("thinking", "") + delta.get("thinking", "")
                    yield InternalChunk(kind=ChunkKind.THINKING_DELTA, index=idx, text=delta.get("thinking", ""))
                elif dtype == "signature_delta":
                    b["signature"] = delta.get("signature", "")
                    yield InternalChunk(kind=ChunkKind.SIGNATURE_DELTA, index=idx, signature=delta.get("signature", ""))
                elif dtype == "citations_delta":
                    citation = citation_from_wire(delta.get("citation") or {})
                    if citation is not None:
                        b.setdefault("citations", []).append(citation)
                        yield InternalChunk(kind=ChunkKind.CITATION_DELTA, index=idx, citation=citation)

            elif kind == "content_block_stop":
                idx = data.get("index", 0)
                open_blocks.discard(idx)
                yield InternalChunk(kind=ChunkKind.BLOCK_STOP, index=idx)

            elif kind == "message_delta":
                delta = data.get("delta") or {}
                if delta.get("stop_reason"):
                    stop_reason = _map_stop_reason(delta["stop_reason"])
                if delta.get("safeguard_results") is not None:
                    safeguard_results = delta["safeguard_results"]
                # Cumulative counts; output_tokens is final here.
                usage_raw.update(data.get("usage") or {})

            elif kind == "error":
                err = data.get("error") or {}
                raise InvokeStreamError(err.get("message") or json.dumps(err))
    except Exception as exc:
        logger.exception("Bedrock InvokeModel stream failed for request %s", request_id)
        if state is not None:
            state.error = exc
        yield InternalChunk(kind=ChunkKind.ERROR, error_message=str(exc))
        return
    finally:
        usage = _usage(usage_raw)
        if state is not None:
            state.input_tokens = usage.input_tokens
            state.output_tokens = usage.output_tokens
            state.cache_read_tokens = usage.cache_read_tokens
            state.cache_write_tokens = usage.cache_write_tokens
            state.raw_usage = usage_raw
            state.stop_reason = stop_reason
            state.content_parts = _assembled_to_parts(assembled)
            state.safeguard_results = safeguard_results

    for idx in sorted(open_blocks):
        yield InternalChunk(kind=ChunkKind.BLOCK_STOP, index=idx)

    yield InternalChunk(
        kind=ChunkKind.MESSAGE_STOP,
        stop_reason=stop_reason,
        safeguard_results=safeguard_results,
        usage=usage,
    )
