"""/v1/messages through Bedrock InvokeModel (``config_json.api`` = auto on a Claude model).

Exercises boto3 invoke_model / invoke_model_with_response_stream against the fake Bedrock,
which validates the Anthropic body (``anthropic_version``, the beta a per-message effort
change needs) the way real Bedrock does.
"""

from __future__ import annotations

import json

import httpx

NOTICE = {"role": "system", "content": [
    {"type": "text", "text": "Background task finished.", "cache_control": {"type": "ephemeral"}}]}


def _post(client: httpx.Client, token: str, body: dict) -> httpx.Response:
    return client.post("/anthropic/v1/messages", headers={"x-api-key": token}, json=body)


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events = []
    for block in raw.strip().split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln]
        if len(lines) < 2:
            continue
        events.append((lines[0].replace("event: ", ""), json.loads(lines[1].replace("data: ", ""))))
    return events


def test_non_streaming(client: httpx.Client, gateway_user_token: str, bedrock_invoke_model: dict):
    resp = _post(client, gateway_user_token, {
        "model": bedrock_invoke_model["name"],
        "messages": [{"role": "user", "content": "hello invoke"}],
        "max_tokens": 64,
    })
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["content"][0]["text"] == "fake-bedrock echo: hello invoke"
    assert data["usage"]["output_tokens"] >= 1


def test_mid_conversation_system_message_accepted(
    client: httpx.Client, gateway_user_token: str, bedrock_invoke_model: dict
):
    """The message stays in place; the fake would 400 a per-message effort change sent
    without its beta, so a 200 also proves the gateway implied it."""
    resp = _post(client, gateway_user_token, {
        "model": bedrock_invoke_model["name"],
        "system": [{"type": "text", "text": "Base prompt.", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {"role": "user", "content": "hi"},
            NOTICE,
            {"role": "system", "content": [], "output_config": {"effort": "low"}},
        ],
        "output_config": {"effort": "high"},
        "max_tokens": 64,
    })
    assert resp.status_code == 200, resp.text
    assert resp.json()["usage"]["cache_read_input_tokens"] > 0


def test_streaming(client: httpx.Client, gateway_user_token: str, bedrock_invoke_model: dict):
    with client.stream(
        "POST",
        "/anthropic/v1/messages",
        headers={"x-api-key": gateway_user_token},
        json={
            "model": bedrock_invoke_model["name"],
            "messages": [{"role": "user", "content": "stream invoke"}, NOTICE],
            "max_tokens": 128,
            "stream": True,
        },
    ) as resp:
        assert resp.status_code == 200, resp.read().decode()
        raw = "".join(resp.iter_text())

    events = _parse_sse(raw)
    types = [t for t, _ in events]
    assert types[0] == "message_start"
    assert types[-1] == "message_stop"
    text = "".join(
        d["delta"].get("text", "") for t, d in events
        if t == "content_block_delta" and d["delta"].get("type") == "text_delta"
    )
    assert text == "fake-bedrock echo: stream invoke"
    delta = next(d for t, d in events if t == "message_delta")
    assert delta["delta"]["stop_reason"] == "end_turn"
    assert delta["usage"]["output_tokens"] >= 1
    assert delta["usage"]["cache_read_input_tokens"] > 0
