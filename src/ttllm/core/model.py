"""Provider-agnostic, API-agnostic internal representation.

This is the pivot type between wire formats: an input adapter (``core/adapters/``)
converts an external wire request into an ``InternalRequest``, a provider
(``core/providers/bedrock/``, ``core/providers/langchain/``) converts that into its own wire
format and converts the response back into an ``InternalResult``/``InternalChunk`` stream,
and the input adapter converts that back into the external wire response.

Whether a given provider can actually send a given piece of content is a *provider*
decision, not something this module or an input adapter should presume -- so every content
type an input API can express gets a ``Part``/spec here, even ones no provider currently
supports (e.g. server-side tools). Each provider's translation code decides, per part, to
represent it, emulate it with something non-misleading, or reject it (``UnsupportedContentError``
for content it can't interpret at all, ``ServerToolError`` specifically for server-side
tools it can't proxy). See ``docs/content-mapping.md`` for the full policy.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Discriminator, Tag


# --- Effort ---


Effort = Literal["low", "medium", "high", "xhigh", "max"]


# --- Content parts ---


class Citation(BaseModel):
    """One citation attached to generated text, pointing back into a document or
    search result the caller supplied (or a web page, for server-side search).

    ``kind`` selects which location fields are meaningful: ``char``/``page``/``chunk``
    use ``document_index`` + ``start``/``end`` (end exclusive, as on the Anthropic wire);
    ``search_result`` uses ``search_result_index`` + ``start``/``end`` (block indices);
    ``web`` uses ``url``.
    """

    kind: Literal["char", "page", "chunk", "search_result", "web"]
    cited_text: str = ""
    document_index: int | None = None
    document_title: str | None = None
    search_result_index: int | None = None
    start: int | None = None
    end: int | None = None
    source: str | None = None
    title: str | None = None
    url: str | None = None


class TextPart(BaseModel):
    type: Literal["text"] = "text"
    text: str
    citations: list[Citation] | None = None
    cache_control: bool = False


class ImagePart(BaseModel):
    type: Literal["image"] = "image"
    media_type: str
    data: str
    cache_control: bool = False


class DocumentPart(BaseModel):
    """A document. ``source_kind`` says where its content lives: ``base64`` -> ``data``
    (binary, typed by ``media_type``), ``text`` -> ``text`` (plain text), ``content``
    -> ``content`` (pre-chunked text blocks, each a citable unit)."""

    type: Literal["document"] = "document"
    source_kind: Literal["base64", "text", "content"] = "base64"
    media_type: str = "application/pdf"
    data: str = ""
    text: str | None = None
    content: list[TextPart | ImagePart] | None = None
    title: str | None = None
    context: str | None = None
    citations: bool = False
    cache_control: bool = False


class SearchResultPart(BaseModel):
    type: Literal["search_result"] = "search_result"
    source: str
    title: str
    content: list[TextPart]
    citations: bool = False
    cache_control: bool = False


class ToolCallPart(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    id: str
    name: str
    input: dict[str, Any]
    cache_control: bool = False


class ToolResultPart(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    content: list[TextPart | ImagePart | DocumentPart | SearchResultPart]
    is_error: bool = False
    cache_control: bool = False


class ThinkingPart(BaseModel):
    type: Literal["thinking"] = "thinking"
    text: str
    signature: str
    cache_control: bool = False


class RedactedThinkingPart(BaseModel):
    type: Literal["redacted_thinking"] = "redacted_thinking"
    data: str
    cache_control: bool = False


class ServerToolCallPart(BaseModel):
    """A server-side tool invocation (e.g. Anthropic's built-in web_search). No
    provider in this gateway can proxy these today -- see ``docs/content-mapping.md`` --
    but that's a provider-layer decision, so it still gets a first-class representation
    here rather than being excluded from the model entirely."""

    type: Literal["server_tool_call"] = "server_tool_call"
    # Wire block type it came from (``server_tool_use``, ``mcp_tool_use``, ...) plus any
    # extra fields (e.g. ``server_name``), so it can round-trip faithfully.
    call_type: str = "server_tool_use"
    extra: dict[str, Any] = {}
    id: str
    name: str
    input: dict[str, Any]
    cache_control: bool = False


class ServerToolResultPart(BaseModel):
    type: Literal["server_tool_result"] = "server_tool_result"
    # Wire block type (``web_search_tool_result``, ``web_fetch_tool_result``, ...); each
    # server tool's result payload is its own contract, so ``content`` stays opaque.
    result_type: str = "web_search_tool_result"
    extra: dict[str, Any] = {}
    tool_call_id: str
    content: Any = []
    cache_control: bool = False


def _get_part_type(v: Any) -> str:
    if isinstance(v, dict):
        return v.get("type", "text")
    return getattr(v, "type", "text")


Part = Annotated[
    Annotated[TextPart, Tag("text")]
    | Annotated[ImagePart, Tag("image")]
    | Annotated[DocumentPart, Tag("document")]
    | Annotated[SearchResultPart, Tag("search_result")]
    | Annotated[ToolCallPart, Tag("tool_call")]
    | Annotated[ToolResultPart, Tag("tool_result")]
    | Annotated[ThinkingPart, Tag("thinking")]
    | Annotated[RedactedThinkingPart, Tag("redacted_thinking")]
    | Annotated[ServerToolCallPart, Tag("server_tool_call")]
    | Annotated[ServerToolResultPart, Tag("server_tool_result")],
    Discriminator(_get_part_type),
]


# --- Request ---


class InternalMessage(BaseModel):
    # ``system`` is a mid-conversation system message (Anthropic's inline ``role="system"``),
    # kept at its position in the conversation; its content is ``TextPart``s only. Moving
    # it anywhere else is a provider decision -- a provider whose backend has no inline
    # system role calls ``lift_system_messages`` (see ``docs/content-mapping.md``).
    role: Literal["user", "assistant", "system"]
    content: list[Part]
    # System messages only: a per-message effort change, applying from this point in the
    # conversation (Anthropic's ``output_config.effort`` on a ``role="system"`` message).
    # Such a message may have empty ``content``.
    effort: Effort | None = None


class ToolSpec(BaseModel):
    name: str
    description: str = ""
    input_schema: dict[str, Any]
    cache_control: bool = False


class ServerToolSpec(BaseModel):
    """A server-side tool declaration (e.g. Anthropic's ``web_search_20250305``). Shape
    is a passthrough -- ``type``/``name`` plus whatever extra config the wire format
    attaches -- since each input API's server tools are its own arbitrary contract, not
    something to normalize into a shared schema."""

    type: str
    name: str
    config: dict[str, Any] = {}


class ToolChoice(BaseModel):
    mode: Literal["auto", "any", "none", "tool"]
    tool_name: str | None = None


class ThinkingConfig(BaseModel):
    enabled: bool = False
    # "adaptive" thinking (no fixed budget) vs "enabled" (requires budget_tokens).
    type: Literal["enabled", "adaptive"] = "enabled"
    budget_tokens: int | None = None


class InternalRequest(BaseModel):
    provider_model_id: str
    messages: list[InternalMessage]
    system: list[TextPart] | None = None
    max_tokens: int
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop_sequences: list[str] = []
    tools: list[ToolSpec] = []
    server_tools: list[ServerToolSpec] = []
    tool_choice: ToolChoice | None = None
    thinking: ThinkingConfig | None = None
    # How much effort (thinking depth, overall token spend) the model should spend --
    # Anthropic's ``output_config.effort``. ``None`` = the model's default.
    effort: Effort | None = None
    # Server-side safety checks the caller asks the model backend to run alongside this
    # request (Anthropic's ``safeguards``, e.g. Claude Code auto mode's
    # ``dangerous_tool_use`` classifier). Opaque passthrough -- each entry's shape is the
    # backend's own contract, like ``ServerToolSpec.config``. Whether a provider can
    # forward them is a provider decision; see ``docs/content-mapping.md``.
    safeguards: list[dict[str, Any]] = []


def lift_system_messages(request: InternalRequest) -> tuple[list[TextPart] | None, list[InternalMessage]]:
    """Emulation for backends without an inline system role.

    Returns ``request.system`` followed by every mid-conversation system message's parts
    (in conversation order, each keeping its own ``cache_control``), and the messages with
    the system messages removed.

    The cost of emulating: the system prompt is part of the cached prefix, so on such a
    backend every new system message invalidates the cached conversation history.
    """
    system: list[TextPart] = list(request.system or [])
    messages: list[InternalMessage] = []
    for msg in request.messages:
        if msg.role == "system":
            system.extend(p for p in msg.content if isinstance(p, TextPart))
        else:
            messages.append(msg)
    return system or None, messages


def effective_effort(request: InternalRequest) -> Effort | None:
    """The effort level that applies to the reply to ``request``: the last per-message
    change in the conversation, else the request-level value. Emulation for backends
    that only take a request-level effort."""
    for msg in reversed(request.messages):
        if msg.role == "system" and msg.effort is not None:
            return msg.effort
    return request.effort


# --- Result (non-streaming) ---


class InternalUsage(BaseModel):
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class InternalResult(BaseModel):
    """A completed exchange, in internal form.

    No ``id``/``model`` fields -- those are wire-envelope concerns, synthesized only by
    an input adapter (e.g. ``core/adapters/anthropic.py::result_to_response``).
    """

    content: list[Part]
    stop_reason: Literal["end_turn", "max_tokens", "stop_sequence", "tool_use", "refusal"]
    usage: InternalUsage
    # Outcome of ``InternalRequest.safeguards``, opaque like the request side. ``None``
    # means the provider didn't run (or couldn't report) them -- distinct from an empty
    # list. Any tool-call ids inside must match this result's ``ToolCallPart.id``s.
    safeguard_results: list[dict[str, Any]] | None = None


# --- Streaming ---


class ChunkKind(str, Enum):
    BLOCK_START = "block_start"
    TEXT_DELTA = "text_delta"
    TOOL_ARGS_DELTA = "tool_args_delta"
    THINKING_DELTA = "thinking_delta"
    SIGNATURE_DELTA = "signature_delta"
    CITATION_DELTA = "citation_delta"
    BLOCK_STOP = "block_stop"
    MESSAGE_STOP = "message_stop"
    ERROR = "error"


class InternalChunk(BaseModel):
    kind: ChunkKind
    index: int = 0
    part: Part | None = None
    text: str | None = None
    partial_json: str | None = None
    signature: str | None = None
    citation: Citation | None = None
    stop_reason: str | None = None
    usage: InternalUsage | None = None
    # MESSAGE_STOP only; see ``InternalResult.safeguard_results``.
    safeguard_results: list[dict[str, Any]] | None = None
    error_message: str | None = None
