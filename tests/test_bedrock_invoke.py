"""Tests for the Bedrock InvokeModel path (native Anthropic Messages body)."""

from __future__ import annotations

import io
import json
import uuid
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest

from ttllm.core.adapters.anthropic import request_to_internal
from ttllm.core.errors import ServerToolError, UnsupportedContentError
from ttllm.core.model import (
    Citation,
    ChunkKind,
    DocumentPart,
    ImagePart,
    InternalMessage,
    InternalRequest,
    RedactedThinkingPart,
    ServerToolCallPart,
    ServerToolSpec,
    TextPart,
    ThinkingConfig,
    ThinkingPart,
    ToolCallPart,
    ToolChoice,
    ToolResultPart,
    ToolSpec,
)
from ttllm.core.providers.bedrock.client import SAFEGUARDS_BETA
from ttllm.core.providers.bedrock.invoke import (
    ANTHROPIC_VERSION,
    MID_CONVERSATION_OUTPUT_CONFIG_BETA,
    build_invoke_body,
    parse_invoke_response,
    stream_invoke_chunks,
)
from ttllm.core.providers.bedrock.provider import BedrockProvider, BedrockState, resolve_api
from ttllm.schemas.anthropic import MessagesRequest

CLAUDE_ID = "anthropic.claude-sonnet-4-20250514-v1:0"
EPHEMERAL = {"type": "ephemeral"}


def _make_model(provider_model_id: str = CLAUDE_ID, **config):
    model = MagicMock()
    model.provider = "bedrock"
    model.provider_model_id = provider_model_id
    model.name = "claude-sonnet"
    model.config_json = {"region": "us-east-1", **config}
    model.input_cost_per_1k = Decimal("0.003")
    model.output_cost_per_1k = Decimal("0.015")
    model.cache_read_cost_per_1k = Decimal("0.0003")
    model.cache_write_cost_per_1k = Decimal("0.00375")
    return model


def _request(messages=None, **kwargs) -> InternalRequest:
    return InternalRequest(
        provider_model_id=CLAUDE_ID,
        max_tokens=64,
        messages=messages or [InternalMessage(role="user", content=[TextPart(text="Hi")])],
        **kwargs,
    )


def _user(*parts) -> InternalMessage:
    return InternalMessage(role="user", content=list(parts))


class TestResolveApi:
    @pytest.mark.parametrize(
        "model_id, config, expected",
        [
            (CLAUDE_ID, {}, "invoke"),
            ("us.anthropic.claude-opus-4-1-20250805-v1:0", {}, "invoke"),
            ("arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-haiku-20240307-v1:0", {}, "invoke"),
            ("arn:aws:bedrock:us-east-1:123:application-inference-profile/abc123", {}, "converse"),
            ("amazon.nova-pro-v1:0", {}, "converse"),
            ("meta.llama3-70b-instruct-v1:0", {"api": "auto"}, "converse"),
            (CLAUDE_ID, {"api": "converse"}, "converse"),
            ("arn:aws:bedrock:us-east-1:123:application-inference-profile/abc123", {"api": "invoke"}, "invoke"),
        ],
    )
    def test_resolution(self, model_id, config, expected):
        assert resolve_api(_make_model(model_id, **config)) == expected

    def test_invalid_value_rejected(self):
        with pytest.raises(UnsupportedContentError, match="api"):
            resolve_api(_make_model(api="messages"))

    def test_missing_config_is_auto(self):
        model = _make_model()
        model.config_json = None
        assert resolve_api(model) == "invoke"


class TestBuildInvokeBody:
    def test_minimal(self):
        body = build_invoke_body(_request())
        assert body == {
            "anthropic_version": ANTHROPIC_VERSION,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}],
        }

    def test_system_message_stays_in_place_without_beta(self):
        """Mid-conversation system messages need no beta header."""
        body = build_invoke_body(_request(
            system=[TextPart(text="Base.", cache_control=True)],
            messages=[
                _user(TextPart(text="Hi")),
                InternalMessage(role="system", content=[TextPart(text="Be terse.", cache_control=True)]),
            ],
        ))
        assert body["system"] == [{"type": "text", "text": "Base.", "cache_control": EPHEMERAL}]
        assert body["messages"][1] == {
            "role": "system",
            "content": [{"type": "text", "text": "Be terse.", "cache_control": EPHEMERAL}],
        }
        assert "anthropic_beta" not in body

    def test_request_effort_is_output_config(self):
        body = build_invoke_body(_request(effort="xhigh"))
        assert body["output_config"] == {"effort": "xhigh"}
        assert "anthropic_beta" not in body

    def test_per_message_effort_kept_in_place_with_beta(self):
        body = build_invoke_body(_request(
            effort="high",
            messages=[
                _user(TextPart(text="Hi")),
                InternalMessage(role="assistant", content=[TextPart(text="Hello")]),
                InternalMessage(role="system", content=[], effort="low"),
                _user(TextPart(text="Rename the file.")),
            ],
        ))
        assert body["output_config"] == {"effort": "high"}
        assert body["messages"][2] == {"role": "system", "content": [], "output_config": {"effort": "low"}}
        assert body["anthropic_beta"] == [MID_CONVERSATION_OUTPUT_CONFIG_BETA]

    def test_no_beta_without_effort_message_or_safeguards(self):
        assert "anthropic_beta" not in build_invoke_body(_request())

    def test_safeguards_forwarded_with_beta(self):
        body = build_invoke_body(_request(safeguards=[{"type": "dangerous_tool_use"}]))
        assert body["safeguards"] == [{"type": "dangerous_tool_use"}]
        assert body["anthropic_beta"] == [SAFEGUARDS_BETA]

    def test_parameters(self):
        body = build_invoke_body(_request(
            temperature=0.2, top_p=0.9, top_k=5, stop_sequences=["END"],
            thinking=ThinkingConfig(enabled=True, type="enabled", budget_tokens=2048),
        ))
        assert (body["temperature"], body["top_p"], body["top_k"]) == (0.2, 0.9, 5)
        assert body["stop_sequences"] == ["END"]
        assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}

    def test_adaptive_thinking(self):
        body = build_invoke_body(_request(thinking=ThinkingConfig(enabled=True, type="adaptive")))
        assert body["thinking"] == {"type": "adaptive"}

    def test_tools_and_tool_choice_none_native(self):
        body = build_invoke_body(_request(
            tools=[ToolSpec(name="Read", description="Read a file.", input_schema={"properties": {}},
                            cache_control=True)],
            tool_choice=ToolChoice(mode="none"),
        ))
        assert body["tools"] == [{
            "name": "Read", "description": "Read a file.",
            "input_schema": {"type": "object", "properties": {}}, "cache_control": EPHEMERAL,
        }]
        assert body["tool_choice"] == {"type": "none"}

    def test_tool_choice_named(self):
        body = build_invoke_body(_request(tool_choice=ToolChoice(mode="tool", tool_name="Read")))
        assert body["tool_choice"] == {"type": "tool", "name": "Read"}

    def test_content_parts(self):
        body = build_invoke_body(_request(messages=[
            _user(
                ImagePart(media_type="image/png", data="aW1n"),
                DocumentPart(source_kind="base64", media_type="application/pdf", data="cGRm",
                             title="Report", citations=True),
                DocumentPart(source_kind="text", media_type="text/plain", text="plain"),
            ),
            InternalMessage(role="assistant", content=[
                ThinkingPart(text="hmm", signature="sig"),
                RedactedThinkingPart(data="opaque"),
                TextPart(text="calling", citations=[Citation(kind="char", cited_text="x", document_index=0,
                                                             start=0, end=1)]),
                ToolCallPart(id="toolu_1", name="Read", input={"path": "a"}),
            ]),
            _user(ToolResultPart(tool_call_id="toolu_1", content=[TextPart(text="out")], is_error=True,
                                 cache_control=True)),
        ]))
        user, assistant, result = body["messages"]
        assert user["content"][0] == {"type": "image",
                                      "source": {"type": "base64", "media_type": "image/png", "data": "aW1n"}}
        assert user["content"][1] == {
            "type": "document", "title": "Report", "citations": {"enabled": True},
            "source": {"type": "base64", "media_type": "application/pdf", "data": "cGRm"},
        }
        assert user["content"][2]["source"] == {"type": "text", "media_type": "text/plain", "data": "plain"}
        assert assistant["content"][0] == {"type": "thinking", "thinking": "hmm", "signature": "sig"}
        # Replayed, unlike Converse, which has to drop it.
        assert assistant["content"][1] == {"type": "redacted_thinking", "data": "opaque"}
        assert assistant["content"][2]["citations"][0]["type"] == "char_location"
        assert assistant["content"][3] == {"type": "tool_use", "id": "toolu_1", "name": "Read",
                                           "input": {"path": "a"}}
        assert result["content"] == [{
            "type": "tool_result", "tool_use_id": "toolu_1",
            "content": [{"type": "text", "text": "out"}], "is_error": True, "cache_control": EPHEMERAL,
        }]

    def test_server_tools_rejected(self):
        with pytest.raises(ServerToolError):
            build_invoke_body(_request(server_tools=[ServerToolSpec(type="web_search_20250305", name="web_search")]))
        with pytest.raises(ServerToolError):
            build_invoke_body(_request(messages=[InternalMessage(role="assistant", content=[
                ServerToolCallPart(id="s1", name="web_search", input={})])]))


class TestCachedPrefixSurvivesSystemMessages:
    """The property PR #45 was after: each request of a conversation must extend the one
    before, with nothing already sent changing, even when a system message arrives."""

    NOTICE = {"role": "system", "content": [{"type": "text", "text": "Background task finished.",
                                              "cache_control": {"type": "ephemeral"}}]}

    @staticmethod
    def _tool_turn(tool_id):
        return [
            {"role": "assistant", "content": [{"type": "tool_use", "id": tool_id, "name": "Read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "output"}]},
        ]

    @staticmethod
    def _body(messages):
        wire = {
            "model": "claude-sonnet",
            "max_tokens": 16,
            "system": [{"type": "text", "text": "Base prompt.", "cache_control": {"type": "ephemeral"}}],
            "tools": [{"name": "Read", "description": "Read a file.", "input_schema": {"type": "object"}}],
            "messages": messages,
        }
        return build_invoke_body(request_to_internal(MessagesRequest.model_validate(wire), _make_model()))

    @staticmethod
    def _cached_content(body):
        """What Bedrock caches, in cache order, without the cache markers (which move)."""
        def strip(b):
            return {k: v for k, v in b.items() if k != "cache_control"}
        blocks = [("tools", strip(t)) for t in body.get("tools", [])]
        blocks += [("system", strip(b)) for b in body.get("system", [])]
        blocks += [(m["role"], strip(b)) for m in body["messages"] for b in m["content"]]
        return blocks

    def test_each_request_extends_the_previous(self):
        first = [{"role": "user", "content": "q"}, *self._tool_turn("t1")]
        second = [*first, *self._tool_turn("t2"), self.NOTICE]
        third = [*second, *self._tool_turn("t3")]
        sent = [self._cached_content(self._body(m)) for m in (first, second, third)]
        assert sent[1][: len(sent[0])] == sent[0]
        assert sent[2][: len(sent[1])] == sent[1]

    def test_system_prompt_untouched_by_notice(self):
        body = self._body([{"role": "user", "content": "q"}, self.NOTICE])
        assert body["system"] == [{"type": "text", "text": "Base prompt.", "cache_control": EPHEMERAL}]
        assert body["messages"][-1]["role"] == "system"


class TestParseInvokeResponse:
    def test_full_response(self):
        result = parse_invoke_response({
            "id": "msg_1", "type": "message", "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "t", "signature": "s"},
                {"type": "redacted_thinking", "data": "r"},
                {"type": "text", "text": "Hi", "citations": [
                    {"type": "page_location", "cited_text": "c", "document_index": 0,
                     "start_page_number": 1, "end_page_number": 2}]},
                {"type": "tool_use", "id": "toolu_bdrk_1", "name": "Read", "input": {"p": 1}},
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5,
                      "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20},
            "safeguard_results": [{"type": "dangerous_tool_use",
                                   "status": {"tool_uses": {"toolu_bdrk_1": {"verdict": "ok"}}}}],
        })
        assert [p.type for p in result.content] == ["thinking", "redacted_thinking", "text", "tool_call"]
        assert result.content[2].citations[0].kind == "page"
        assert result.content[3].id == "toolu_bdrk_1"
        assert result.stop_reason == "tool_use"
        assert (result.usage.input_tokens, result.usage.output_tokens,
                result.usage.cache_read_tokens, result.usage.cache_write_tokens) == (10, 5, 100, 20)
        # Native ids: no remapping needed.
        assert result.safeguard_results[0]["status"]["tool_uses"] == {"toolu_bdrk_1": {"verdict": "ok"}}

    @pytest.mark.parametrize("raw, expected", [
        ("pause_turn", "end_turn"), ("model_context_window_exceeded", "max_tokens"),
        ("refusal", "refusal"), ("something_new", "end_turn"), (None, "end_turn"),
    ])
    def test_stop_reason_mapping(self, raw, expected):
        result = parse_invoke_response({"content": [], "stop_reason": raw, "usage": {}})
        assert result.stop_reason == expected
        assert result.content == [TextPart(text="")]


def _stream_response(events):
    return {"body": [{"chunk": {"bytes": json.dumps(e).encode()}} for e in events]}


_STREAM_EVENTS = [
    {"type": "message_start", "message": {"usage": {
        "input_tokens": 10, "output_tokens": 1, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}},
    {"type": "content_block_stop", "index": 0},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hel"}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "lo"}},
    {"type": "content_block_stop", "index": 1},
    {"type": "content_block_start", "index": 2,
     "content_block": {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"p\":"}},
    {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "1}"}},
    {"type": "content_block_stop", "index": 2},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use", "safeguard_results": []},
     "usage": {"output_tokens": 42}},
    {"type": "message_stop", "amazon-bedrock-invocationMetrics": {"inputTokenCount": 10}},
]


class TestStreamInvokeChunks:
    async def _collect(self, events, state=None):
        with patch("ttllm.core.providers.bedrock.invoke.get_boto3_client") as get_client:
            client = MagicMock()
            client.invoke_model_with_response_stream.return_value = _stream_response(events)
            get_client.return_value = client
            chunks = [c async for c in stream_invoke_chunks(_request(), _make_model(), uuid.uuid4(), state=state)]
        return chunks, client

    async def test_chunk_sequence_and_state(self):
        state = BedrockState(_make_model(), uuid.uuid4(), "invoke")
        chunks, client = await self._collect(_STREAM_EVENTS, state)
        kinds = [c.kind for c in chunks]
        assert kinds == [
            ChunkKind.BLOCK_START, ChunkKind.THINKING_DELTA, ChunkKind.SIGNATURE_DELTA, ChunkKind.BLOCK_STOP,
            ChunkKind.BLOCK_START, ChunkKind.TEXT_DELTA, ChunkKind.TEXT_DELTA, ChunkKind.BLOCK_STOP,
            ChunkKind.BLOCK_START, ChunkKind.TOOL_ARGS_DELTA, ChunkKind.TOOL_ARGS_DELTA, ChunkKind.BLOCK_STOP,
            ChunkKind.MESSAGE_STOP,
        ]
        stop = chunks[-1]
        assert stop.stop_reason == "tool_use"
        assert stop.usage.output_tokens == 42 and stop.usage.cache_read_tokens == 100
        assert stop.safeguard_results == []

        assert state.content_parts == [
            ThinkingPart(text="hm", signature="sig"),
            TextPart(text="Hello"),
            ToolCallPart(id="toolu_1", name="Read", input={"p": 1}),
        ]
        assert (state.input_tokens, state.output_tokens, state.cache_read_tokens, state.cache_write_tokens) \
            == (10, 42, 100, 20)
        assert state.get_metadata()["api"] == "invoke"

        sent = json.loads(client.invoke_model_with_response_stream.call_args.kwargs["body"])
        assert sent["anthropic_version"] == ANTHROPIC_VERSION

    async def test_error_event_yields_error_chunk(self):
        state = BedrockState(_make_model(), uuid.uuid4(), "invoke")
        events = [_STREAM_EVENTS[0], {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}]
        chunks, _ = await self._collect(events, state)
        assert chunks[-1].kind == ChunkKind.ERROR
        assert "busy" in chunks[-1].error_message
        assert state.error is not None

    async def test_unclosed_block_is_closed(self):
        chunks, _ = await self._collect(_STREAM_EVENTS[:7])
        assert [c.kind for c in chunks[-2:]] == [ChunkKind.BLOCK_STOP, ChunkKind.MESSAGE_STOP]


class TestBedrockProviderDispatch:
    async def test_invoke_uses_invoke_model_for_claude(self):
        payload = {"content": [{"type": "text", "text": "Hi"}], "stop_reason": "end_turn",
                   "usage": {"input_tokens": 1000, "output_tokens": 1000}}
        with patch("ttllm.core.providers.bedrock.invoke.get_boto3_client") as get_client:
            client = MagicMock()
            client.invoke_model.return_value = {"body": io.BytesIO(json.dumps(payload).encode())}
            get_client.return_value = client
            state = await BedrockProvider().invoke(_request(), _make_model(), uuid.uuid4())

        client.converse.assert_not_called()
        assert client.invoke_model.call_args.kwargs["modelId"] == CLAUDE_ID
        assert state.get_response().content == [TextPart(text="Hi")]
        assert state.get_cost() == Decimal("0.018")
        assert state.get_metadata()["api"] == "invoke"
        assert state.raw_usage == payload["usage"]

    async def test_converse_when_pinned(self):
        with patch("ttllm.core.providers.bedrock.converse.get_boto3_client") as get_client:
            client = MagicMock()
            client.converse.return_value = {
                "output": {"message": {"content": [{"text": "Hi"}]}}, "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1},
            }
            get_client.return_value = client
            state = await BedrockProvider().invoke(_request(), _make_model(api="converse"), uuid.uuid4())
        client.invoke_model.assert_not_called()
        assert state.get_metadata()["api"] == "converse"
