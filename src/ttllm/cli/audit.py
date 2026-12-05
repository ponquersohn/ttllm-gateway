"""CLI commands for audit log viewing."""

from __future__ import annotations

from typing import Optional

import typer
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from ttllm.cli._audit_render import (
    DEFAULT_LAST_MESSAGES,
    DEFAULT_TRUNCATE,
    RenderOptions,
    prompt_preview,
    render_request,
    render_response,
)

from ttllm.cli._common import (
    TtllmTyper,
    console,
    get_client,
    handle_response,
    json_mode,
    print_json,
)

app = TtllmTyper(help="View audit logs")


def _model_cell(log: dict) -> str:
    """The serving model, plus the route that led to it when the request was rerouted."""
    routing = (log.get("metadata_json") or {}).get("routing")
    if not routing:
        return log["model_name"]
    hops = ", ".join(f"{h['by']} '{h['name']}'" for h in routing.get("hops", []))
    return f"{log['model_name']}\n[dim]from {routing.get('requested_model')} via {hops}[/dim]"


@app.callback(invoke_without_command=True)
def audit_logs_list(
    ctx: typer.Context,
    user_id: Optional[str] = typer.Option(None, "--user", help="Filter by user ID"),
    email: Optional[str] = typer.Option(None, "--email", help="Filter by user email (case-insensitive)"),
    model_id: Optional[str] = typer.Option(None, "--model", help="Filter by model ID"),
    request_id: Optional[str] = typer.Option(
        None, "--request-id", help="Find the entry for a request (the X-Request-Id the client got)"
    ),
    limit: int = typer.Option(20, help="Number of entries"),
    preview: bool = typer.Option(False, "--preview", help="Add a column with the start of each prompt"),
):
    """View recent audit logs. A rerouted request shows the model it was sent to and why.

    Use `ttllm audit-logs show <request-id>` to see one request's prompt and response.
    """
    if ctx.invoked_subcommand:
        return
    params = {"limit": limit}
    if request_id:
        params["request_id"] = request_id
    if user_id:
        params["user_id"] = user_id
    if email:
        params["email"] = email
    if model_id:
        params["model_id"] = model_id

    with get_client() as client:
        data = handle_response(client.get("/admin/audit-logs", params=params))
        if email and any(log["user_email"].lower() != email.strip().lower() for log in data["items"]):
            # An older gateway ignores the unknown `email` parameter and returns everyone's logs.
            console.print("[red]This gateway doesn't support filtering by email yet; upgrade the server.[/red]")
            raise typer.Exit(1)
        previews = (
            {log["id"]: _preview(client, log["id"]) for log in data["items"]} if preview and not json_mode() else {}
        )

    if json_mode():
        print_json(data)
        return

    table = Table(title="Audit Logs")
    table.add_column("Time")
    table.add_column("Request ID", style="dim", no_wrap=True, min_width=36 if request_id else None)
    table.add_column("User")
    table.add_column("Model")
    table.add_column("Status")
    table.add_column("Input", justify="right")
    table.add_column("Output", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Latency", justify="right")
    if preview:
        table.add_column("Prompt", no_wrap=True, overflow="ellipsis", min_width=20, max_width=60)

    for log in data["items"]:
        status_style = "green" if log["status_code"] == 200 else "red"
        extra = [Text(previews.get(log["id"]) or "", style="dim")] if preview else []
        table.add_row(
            log["created_at"][:19],
            log["request_id"] if request_id else log["request_id"][:8] + "...",
            log["user_email"],
            _model_cell(log),
            f"[{status_style}]{log['status_code']}[/{status_style}]",
            str(log["input_tokens"]),
            str(log["output_tokens"]),
            log.get("total_cost") or "N/A",
            f"{log['latency_ms']}ms",
            *extra,
        )
    console.print(table)
    console.print(f"Total: {data['total']}")


def _preview(client, audit_log_id: str) -> str:
    resp = client.get(f"/admin/audit-logs/{audit_log_id}/body")
    if resp.status_code != 200:
        return ""
    return prompt_preview(resp.json().get("request_body"))


def _find_log(client, ref: str) -> dict:
    """Resolve a full request ID, a full audit log ID, or a request ID prefix (recent entries)."""
    ref = ref.strip().rstrip(".").lower()
    if len(ref) == 36:
        data = handle_response(client.get("/admin/audit-logs", params={"request_id": ref, "limit": 1}))
        if data["items"]:
            return data["items"][0]
    recent = handle_response(client.get("/admin/audit-logs", params={"limit": 200}))["items"]
    matches = [log for log in recent if log["request_id"].startswith(ref) or log["id"] == ref]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        console.print(f"[red]'{ref}' matches {len(matches)} recent requests; give more of the ID.[/red]")
    else:
        console.print(f"[red]No audit log found for '{ref}'[/red] (prefixes only match the latest 200 entries).")
    raise typer.Exit(1)


def _metadata_panel(log: dict) -> Panel:
    meta = log.get("metadata_json") or {}
    provider = log.get("provider_metadata") or {}
    rows = [
        ("Time", log["created_at"]),
        ("Request ID", log["request_id"]),
        ("User", log["user_email"]),
        ("Model", log["model_name"]),
    ]
    routing = meta.get("routing")
    if routing:
        hops = ", ".join(f"{h['by']} '{h['name']}'" for h in routing.get("hops", []))
        rows.append(("Rerouted", f"from {routing.get('requested_model')} via {hops}"))
    rows += [
        ("Status", str(log["status_code"])),
        ("Tokens", f"{log['input_tokens']} in / {log['output_tokens']} out"),
        ("Cost", f"${float(log['total_cost']):.4f}" if log.get("total_cost") else "N/A"),
        ("Latency", f"{log['latency_ms']} ms"),
    ]
    if provider.get("stop_reason"):
        rows.append(("Stop reason", str(provider["stop_reason"])))
    if log.get("error_message"):
        rows.append(("Error", log["error_message"]))
    override = meta.get("quota_override")
    if override:
        rows.append(("Quota override", f"{override.get('reason')} (until {override.get('expires_at')})"))
    if meta.get("client_ip") or meta.get("user_agent"):
        rows.append(("Client", f"{meta.get('client_ip') or '?'} · {meta.get('user_agent') or '?'}"))

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    for label, value in rows:
        grid.add_row(label, Text(str(value), style="red" if label == "Error" else ""))
    return Panel(grid, title="Audit log", title_align="left")


@app.command("show")
def audit_logs_show(
    ref: str = typer.Argument(help="Request ID (the X-Request-Id), its first characters, or the audit log ID"),
    all_messages: bool = typer.Option(False, "--all", help="Show every message, not just the last few"),
    last: int = typer.Option(DEFAULT_LAST_MESSAGES, "--last", help="How many of the latest messages to show"),
    full: bool = typer.Option(False, "--full", help="Don't truncate long text, tool inputs or results"),
    raw: bool = typer.Option(False, "--raw", help="Print the stored request/response JSON as-is"),
):
    """Show one request: its metadata, the prompt that was sent, and the model's response.

    Prompts and responses are only stored when the gateway runs with
    `engine.log_request_bodies: true`.
    """
    with get_client() as client:
        log = _find_log(client, ref)
        resp = client.get(f"/admin/audit-logs/{log['id']}/body")
        body = handle_response(resp) if resp.status_code != 404 else None

    if json_mode() or raw:
        print_json({"audit_log": log, "body": body} if json_mode() else body)
        return

    console.print(_metadata_panel(log))
    if body is None:
        console.print(
            "[yellow]No prompt/response stored for this request.[/yellow] "
            "Bodies are only logged with engine.log_request_bodies enabled."
        )
        return

    opts = RenderOptions(all_messages=all_messages, last=last, full=full, truncate=DEFAULT_TRUNCATE)
    if body.get("request_body"):
        console.print(Rule("Request", style="dim"))
        for part in render_request(body["request_body"], opts):
            console.print(part)
    if body.get("response_body"):
        console.print(Rule("Response", style="dim"))
        for part in render_response(body["response_body"], opts):
            console.print(part)
    elif log["status_code"] >= 400:
        console.print("[dim]No response body (the request failed).[/dim]")
