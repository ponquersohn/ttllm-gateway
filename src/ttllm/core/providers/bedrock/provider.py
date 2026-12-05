"""Bedrock provider + per-request state.

``BedrockProvider`` is a stateless singleton that drives one of two Bedrock runtime APIs per
model (``config_json.api``, see ``resolve_api``):

- **InvokeModel** (``invoke.py``): the native Anthropic Messages body, for Claude models.
  Everything a Claude client sends passes through as-is, including mid-conversation system
  messages, so the cached prefix survives them.
- **Converse** (``converse.py``): Bedrock's model-agnostic API, for every other model.

``BedrockState`` accumulates one request's tokens, cache counts, raw usage payload and
assembled content, and owns the Bedrock cost formula (input + output + cache read + cache
write) and metadata blob. Both APIs bill the same dimensions and report input tokens
excluding cache tokens, so one state serves both.
"""

from __future__ import annotations

import time
import uuid
from decimal import Decimal
from typing import Any, AsyncIterator

from ttllm.core.errors import UnsupportedContentError
from ttllm.core.model import InternalChunk, InternalRequest, InternalResult, InternalUsage, Part, TextPart
from ttllm.core.providers.base import BaseProvider, ProviderState
from ttllm.core.providers.bedrock import converse as bedrock
from ttllm.core.providers.bedrock import invoke as bedrock_invoke

API_AUTO = "auto"
API_INVOKE = "invoke"
API_CONVERSE = "converse"
_APIS = (API_AUTO, API_INVOKE, API_CONVERSE)


def resolve_api(llm_model: Any) -> str:
    """``invoke`` or ``converse`` for this model, from ``config_json.api`` (default ``auto``).

    ``auto`` picks InvokeModel for Anthropic models: their ids (``anthropic.claude-*``,
    ``us.anthropic.claude-*`` inference profiles, foundation-model and inference-profile
    ARNs) all contain ``anthropic.``. An application inference profile ARN doesn't name the
    model, so it falls back to Converse unless ``api`` is set explicitly.
    """
    api = (llm_model.config_json or {}).get("api", API_AUTO)
    if api not in _APIS:
        raise UnsupportedContentError(
            f"Model config 'api' must be one of {', '.join(_APIS)}; got {api!r}."
        )
    if api == API_AUTO:
        return API_INVOKE if "anthropic." in (llm_model.provider_model_id or "") else API_CONVERSE
    return api


def _cost(tokens: int, rate: Any) -> Decimal:
    return (Decimal(tokens) / 1000) * Decimal(str(rate or 0))


def _cache_rate(model: Any, attr: str) -> Any:
    """A cache price, or the input price when it isn't set. Billing unpriced cache
    tokens at 0 would let a client push a whole prompt past cost quotas by caching it."""
    rate = getattr(model, attr, None)
    return model.input_cost_per_1k if rate is None else rate


class BedrockState(ProviderState):
    """Per-request accumulator for a Bedrock exchange (either API)."""

    def __init__(self, llm_model: Any, request_id: uuid.UUID, api: str = API_CONVERSE):
        self.llm_model = llm_model
        self.request_id = request_id
        self.api = api
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read_tokens = 0
        self.cache_write_tokens = 0
        self.raw_usage: dict[str, Any] = {}
        self.stop_reason = "end_turn"
        self.content_parts: list[Part] = []
        self.safeguard_results: list[dict[str, Any]] | None = None
        self._start = time.monotonic()
        self.latency_ms = 0
        self.error: BaseException | None = None

    def mark_finished(self) -> None:
        """Stamp elapsed time. Called by the provider once the exchange completes."""
        self.latency_ms = int((time.monotonic() - self._start) * 1000)

    def _cost_components(self) -> dict[str, Decimal]:
        m = self.llm_model
        return {
            "input": _cost(self.input_tokens, m.input_cost_per_1k),
            "output": _cost(self.output_tokens, m.output_cost_per_1k),
            "cache_read": _cost(self.cache_read_tokens, _cache_rate(m, "cache_read_cost_per_1k")),
            "cache_write": _cost(self.cache_write_tokens, _cache_rate(m, "cache_write_cost_per_1k")),
        }

    def get_cost(self) -> Decimal:
        return sum(self._cost_components().values(), Decimal("0"))

    def get_total_tokens(self) -> int:
        # Both APIs report input tokens separately from cache read/write tokens.
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens

    def get_metadata(self) -> dict[str, Any]:
        components = self._cost_components()
        return {
            "provider": "bedrock",
            "api": self.api,
            "raw": self.raw_usage,
            "stop_reason": self.stop_reason,
            "latency_ms": self.latency_ms,
            # Kept for the audit trail: a "flagged" verdict here is why a client blocked
            # a tool call.
            "safeguard_results": self.safeguard_results,
            "cost": {
                "total": str(self.get_cost()),
                "components": {k: str(v) for k, v in components.items()},
                "tokens": {
                    "input": self.input_tokens,
                    "output": self.output_tokens,
                    "cache_read": self.cache_read_tokens,
                    "cache_write": self.cache_write_tokens,
                },
            },
        }

    def get_response(self) -> InternalResult:
        parts = self.content_parts or [TextPart(text="")]
        return InternalResult(
            content=parts,
            stop_reason=self.stop_reason,
            usage=InternalUsage(
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
                cache_read_tokens=self.cache_read_tokens,
                cache_write_tokens=self.cache_write_tokens,
            ),
            safeguard_results=self.safeguard_results,
        )


class BedrockProvider(BaseProvider):
    """Stateless singleton driving Bedrock InvokeModel or Converse, per model."""

    async def invoke(
        self, request: InternalRequest, llm_model: Any, request_id: uuid.UUID
    ) -> BedrockState:
        api = resolve_api(llm_model)
        state = BedrockState(llm_model, request_id, api)
        if api == API_INVOKE:
            raw = await bedrock_invoke.invoke_raw(request, llm_model)
            result = bedrock_invoke.parse_invoke_response(raw)
            state.raw_usage = raw.get("usage", {})
        else:
            raw = await bedrock._converse_raw(request, llm_model)
            result = bedrock.parse_converse_response(raw)
            state.raw_usage = raw.get("usage", {})
        state.input_tokens = result.usage.input_tokens
        state.output_tokens = result.usage.output_tokens
        state.cache_read_tokens = result.usage.cache_read_tokens
        state.cache_write_tokens = result.usage.cache_write_tokens
        state.stop_reason = result.stop_reason
        state.content_parts = list(result.content)
        state.safeguard_results = result.safeguard_results
        state.mark_finished()
        return state

    def stream(
        self, request: InternalRequest, llm_model: Any, request_id: uuid.UUID
    ) -> tuple[BedrockState, AsyncIterator[InternalChunk]]:
        api = resolve_api(llm_model)
        state = BedrockState(llm_model, request_id, api)
        stream_chunks = bedrock_invoke.stream_invoke_chunks if api == API_INVOKE else bedrock.stream_converse_chunks

        async def _gen() -> AsyncIterator[InternalChunk]:
            try:
                async for chunk in stream_chunks(request, llm_model, request_id, state=state):
                    yield chunk
            finally:
                state.mark_finished()

        return state, _gen()
