"""`ttllm audit-logs show` and `--preview`: lookup, transcript rendering, and options."""

from __future__ import annotations

import json

import httpx
import pytest
from typer.testing import CliRunner

from ttllm.cli import audit
from ttllm.cli._audit_render import RenderOptions, prompt_preview, render_block

runner = CliRunner()

REQUEST_ID = "40f1d1fa-e8d7-4193-a2ee-dbcf685135aa"
LOG_ID = "aaaaaaaa-0000-0000-0000-000000000001"
LOG = {
    "id": LOG_ID,
    "user_id": "u",
    "user_email": "dev@example.com",
    "user_snapshot": {},
    "model_id": "m",
    "model_name": "claude-test",
    "model_snapshot": {},
    "request_id": REQUEST_ID,
    "input_tokens": 96,
    "output_tokens": 98,
    "total_cost": "0.046674000",
    "latency_ms": 2190,
    "status_code": 200,
    "error_message": None,
    "metadata_json": {
        "client_ip": "10.0.0.1",
        "user_agent": "claude-cli/2.1",
        "quota_override": {"id": "o", "expires_at": "2026-11-21T00:00:00Z", "reason": "release crunch"},
    },
    "provider_metadata": {"stop_reason": "end_turn"},
    "created_at": "2026-11-20T22:21:39Z",
}
BODY = {
    "request_body": {
        "model": "claude-test",
        "max_tokens": 1024,
        "stream": True,
        "system": [{"type": "text", "text": "You are a helpful assistant."}],
        "tools": [{"name": "Bash"}, {"name": "Read"}],
        "messages": [
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": [{"type": "text", "text": "first answer"}]},
            {"role": "user", "content": "[red]not markup[/red] second question " + "x" * 3000},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "let me check"},
                    {"type": "tool_use", "id": "tu_1", "name": "Bash", "input": {"command": "ls"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "tu_1", "content": "file.txt", "is_error": False},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="}},
                ],
            },
        ],
    },
    "response_body": {
        "model": "claude-test",
        "content": [{"type": "text", "text": "final answer"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 96, "output_tokens": 98, "cache_read_input_tokens": 500},
    },
}


class _Api:
    def __init__(self, monkeypatch, body=BODY, body_status=200):
        self.requests: list[httpx.Request] = []
        self.body, self.body_status = body, body_status
        transport = httpx.MockTransport(self._handle)
        monkeypatch.setattr(audit, "get_client", lambda: httpx.Client(base_url="http://test", transport=transport))

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/body"):
            if self.body_status != 200:
                return httpx.Response(self.body_status, json={"error": {"message": "nope"}})
            return httpx.Response(200, json=self.body)
        rid = request.url.params.get("request_id")
        items = [LOG] if rid in (None, REQUEST_ID) else []
        return httpx.Response(200, json={"items": items, "total": len(items), "offset": 0, "limit": 50})


def _show(*args):
    return runner.invoke(audit.app, ["show", *args], env={"COLUMNS": "200"})


def test_show_by_full_request_id_renders_metadata_and_transcript(monkeypatch):
    api = _Api(monkeypatch)
    result = _show(REQUEST_ID)
    assert result.exit_code == 0, result.output
    assert api.requests[0].url.params["request_id"] == REQUEST_ID
    out = result.output
    for expected in ("dev@example.com", "$0.0467", "release crunch", "end_turn", "Tools (2): Bash, Read",
                     "You are a helpful assistant.", "final answer", "cache_read=500"):
        assert expected in out, expected
    # Default shows only the last 4 messages.
    assert "1 earlier message(s) not shown" in out
    assert "first question" not in out
    assert "first answer" in out


def test_show_by_prefix(monkeypatch):
    _Api(monkeypatch)
    result = _show(REQUEST_ID[:8] + "...")
    assert result.exit_code == 0, result.output
    assert "final answer" in result.output


def test_unknown_ref_fails(monkeypatch):
    _Api(monkeypatch)
    result = _show("ffffffff")
    assert result.exit_code == 1
    assert "No audit log found" in result.output


def test_all_and_full(monkeypatch):
    _Api(monkeypatch)
    truncated = _show(REQUEST_ID).output
    assert "more chars, use --full" in truncated
    result = _show(REQUEST_ID, "--all", "--full")
    assert result.exit_code == 0
    assert "first question" in result.output
    assert "more chars" not in result.output
    assert "not shown" not in result.output


def test_prompt_content_is_not_interpreted_as_markup(monkeypatch):
    _Api(monkeypatch)
    result = _show(REQUEST_ID)
    assert "[red]not markup[/red]" in result.output


def test_raw_and_json(monkeypatch):
    _Api(monkeypatch)
    raw = json.loads(_show(REQUEST_ID, "--raw").output)
    assert raw == BODY
    both = json.loads(_show(REQUEST_ID, "--json").output)
    assert both["audit_log"]["id"] == LOG_ID and both["body"] == BODY


def test_missing_body_explains_logging_setting(monkeypatch):
    _Api(monkeypatch, body_status=404)
    result = _show(REQUEST_ID)
    assert result.exit_code == 0, result.output
    assert "log_request_bodies" in result.output


def test_list_preview_column(monkeypatch):
    _Api(monkeypatch)
    result = runner.invoke(audit.app, ["--preview"], env={"COLUMNS": "250"})
    assert result.exit_code == 0, result.output
    assert "(tool result)" in result.output


def test_list_without_preview_fetches_no_bodies(monkeypatch):
    api = _Api(monkeypatch)
    assert runner.invoke(audit.app, []).exit_code == 0
    assert not [r for r in api.requests if r.url.path.endswith("/body")]


@pytest.mark.parametrize(
    "request_body,expected",
    [
        ({"messages": [{"role": "user", "content": "  hello\n  world  "}]}, "hello world"),
        ({"messages": [{"role": "user", "content": [{"type": "text", "text": "a" * 100}]}]}, "a" * 59 + "…"),
        ({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}, "q"),
        ({"messages": []}, ""),
        (None, ""),
    ],
)
def test_prompt_preview(request_body, expected):
    assert prompt_preview(request_body) == expected


def test_media_and_error_tool_results():
    opts = RenderOptions()
    image = render_block({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="}}, opts)
    assert image.plain == "[image image/png, 5 B]"
    err = render_block({"type": "tool_result", "tool_use_id": "t", "is_error": True, "content": [{"type": "text", "text": "boom"}]}, opts)
    assert "(error)" in err.plain and "boom" in err.plain


def test_list_email_filter_is_sent(monkeypatch):
    api = _Api(monkeypatch)
    assert runner.invoke(audit.app, ["--email", "Dev@Example.com"]).exit_code == 0
    assert api.requests[0].url.params["email"] == "Dev@Example.com"


def test_email_filter_refuses_when_server_ignores_it(monkeypatch):
    # An older server returns other users' rows; the CLI must not present them as filtered.
    _Api(monkeypatch)
    result = runner.invoke(audit.app, ["--email", "someone-else@example.com"])
    assert result.exit_code == 1
    assert "doesn't support filtering by email" in result.output
