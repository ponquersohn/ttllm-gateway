"""Render a stored audit body (Anthropic Messages wire format) as a readable transcript.

Everything that came from a prompt or a model is wrapped in ``rich.text.Text``, never
interpolated into markup, so prompt content can't inject terminal formatting.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.text import Text

DEFAULT_TRUNCATE = 1500
DEFAULT_LAST_MESSAGES = 4

_ROLE_STYLE = {"user": "cyan", "assistant": "green", "system": "magenta"}


@dataclass
class RenderOptions:
    all_messages: bool = False
    last: int = DEFAULT_LAST_MESSAGES
    full: bool = False
    truncate: int = DEFAULT_TRUNCATE


def truncate(text: str, opts: RenderOptions) -> str:
    if opts.full or len(text) <= opts.truncate:
        return text
    return f"{text[: opts.truncate]}\n… [{len(text) - opts.truncate:,} more chars, use --full]"


def _size_of_base64(data: str) -> str:
    try:
        size = len(base64.b64decode(data, validate=False))
    except Exception:  # noqa: BLE001
        size = len(data) * 3 // 4
    return f"{size / 1024:.0f} KB" if size >= 1024 else f"{size} B"


def _media_label(block: dict) -> str:
    source = block.get("source") or {}
    kind = block.get("type", "media")
    if source.get("type") == "base64":
        return f"[{kind} {source.get('media_type', '?')}, {_size_of_base64(source.get('data') or '')}]"
    if source.get("type") == "url":
        return f"[{kind} {source.get('url')}]"
    if source.get("type") == "text":
        return f"[{kind} text, {len(source.get('data') or ''):,} chars]"
    return f"[{kind} {source.get('type', '')}]".replace(" ]", "]")


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


def _tool_result_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            parts.append(item.get("text", ""))
        elif isinstance(item, dict):
            parts.append(_media_label(item))
    return "\n".join(parts)


def render_block(block: Any, opts: RenderOptions) -> Text:
    """One content block as styled text."""
    if isinstance(block, str):
        return Text(truncate(block, opts))
    kind = block.get("type")
    if kind == "text":
        return Text(truncate(block.get("text", ""), opts))
    if kind in ("thinking", "redacted_thinking"):
        body = block.get("thinking") if kind == "thinking" else "[redacted]"
        out = Text("💭 thinking\n", style="dim bold")
        out.append(truncate(body or "", opts), style="dim italic")
        return out
    if kind in ("tool_use", "server_tool_use"):
        out = Text(f"🔧 {block.get('name', '?')}", style="yellow bold")
        out.append(f"  {block.get('id', '')}\n", style="dim")
        out.append(truncate(_json(block.get("input", {})), opts), style="yellow")
        return out
    if kind == "tool_result" or kind.endswith("_tool_result"):
        error = block.get("is_error")
        out = Text("↩ tool result" + (" (error)" if error else ""), style="red bold" if error else "blue bold")
        out.append(f"  {block.get('tool_use_id', '')}\n", style="dim")
        out.append(truncate(_tool_result_text(block.get("content")), opts), style="red" if error else "")
        return out
    if kind in ("image", "document"):
        return Text(_media_label(block), style="dim")
    return Text(truncate(f"[{kind}] {_json(block)}", opts), style="dim")


def render_content(content: Any, opts: RenderOptions) -> RenderableType:
    if isinstance(content, str):
        return Text(truncate(content, opts))
    blocks = [render_block(b, opts) for b in content or []]
    if not blocks:
        return Text("(empty)", style="dim")
    return Group(*_interleave(blocks))


def _interleave(blocks: list[Text]) -> list[Text]:
    out: list[Text] = []
    for i, block in enumerate(blocks):
        if i:
            out.append(Text(""))
        out.append(block)
    return out


def _message_panel(title: str, role: str, content: Any, opts: RenderOptions) -> Panel:
    return Panel(
        render_content(content, opts),
        title=Text(title, style=f"bold {_ROLE_STYLE.get(role, '')}"),
        title_align="left",
        border_style=_ROLE_STYLE.get(role, "white"),
    )


def system_text(system: Any) -> str:
    if not system:
        return ""
    if isinstance(system, str):
        return system
    return "\n\n".join(b.get("text", "") for b in system if isinstance(b, dict))


def render_request(request: dict, opts: RenderOptions) -> list[RenderableType]:
    out: list[RenderableType] = []
    params = [
        f"{k}={request[k]}"
        for k in ("max_tokens", "temperature", "top_p", "top_k", "stream")
        if request.get(k) is not None
    ]
    if isinstance(request.get("thinking"), dict) and request["thinking"].get("type") == "enabled":
        params.append(f"thinking={request['thinking'].get('budget_tokens')}")
    if params:
        out.append(Text("Parameters: " + "  ".join(params), style="dim"))

    tools = request.get("tools") or []
    if tools:
        names = ", ".join(t.get("name", "?") for t in tools)
        out.append(Text(f"Tools ({len(tools)}): ", style="dim bold").append(names, style="dim"))

    system = system_text(request.get("system"))
    if system:
        out.append(_message_panel(f"system ({len(system):,} chars)", "system", system, opts))

    messages = request.get("messages") or []
    shown = messages if opts.all_messages else messages[-opts.last :] if opts.last > 0 else []
    hidden = len(messages) - len(shown)
    if hidden:
        out.append(Text(f"… {hidden} earlier message(s) not shown (use --all or --last N)", style="dim"))
    for index, message in enumerate(shown, start=hidden + 1):
        role = message.get("role", "?")
        out.append(_message_panel(f"#{index} {role}", role, message.get("content"), opts))
    return out


def render_response(response: dict, opts: RenderOptions) -> list[RenderableType]:
    if "content" not in response and response.get("type") == "error":
        error = response.get("error") or {}
        return [Panel(Text(f"{error.get('type')}: {error.get('message')}"), title="error", border_style="red")]
    usage = response.get("usage") or {}
    footer = [f"stop_reason={response.get('stop_reason')}"]
    if usage:
        footer.append(f"in={usage.get('input_tokens')} out={usage.get('output_tokens')}")
        for key, label in (("cache_read_input_tokens", "cache_read"), ("cache_creation_input_tokens", "cache_write")):
            if usage.get(key):
                footer.append(f"{label}={usage[key]}")
    title = f"response · {response.get('model', '')}".rstrip(" ·")
    panel = _message_panel(title, "assistant", response.get("content"), opts)
    panel.subtitle = Text("  ".join(footer), style="dim")
    panel.subtitle_align = "right"
    return [panel]


def prompt_preview(request: dict | None, width: int = 60) -> str:
    """The last user-written text in a request, on one line, for list views."""
    for message in reversed((request or {}).get("messages") or []):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        texts = [content] if isinstance(content, str) else [
            b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text"
        ]
        text = " ".join(t for t in texts if t.strip())
        if text:
            text = " ".join(text.split())
            return text if len(text) <= width else text[: width - 1] + "…"
        if not isinstance(content, str) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content or []):
            return "(tool result)"
    return ""
