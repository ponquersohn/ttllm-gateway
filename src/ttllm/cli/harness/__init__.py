"""`ttllm harness`: run or configure local agent harnesses (Claude Code, Freehand) against the gateway.

- ``run <name>``: one launch with a throwaway token, revoked on exit; the user's config is untouched.
- ``configure <name>``: edit the harness's own config so launching it directly uses the gateway;
  every key set is recorded so ``unconfigure`` can put back what was there.
- ``status`` / ``list``: what's configured, token expiry, and anything that overrides it.
- ``token <name>`` (hidden): print a cached short-lived token; Claude Code's ``apiKeyHelper``.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta, timezone
from typing import Optional

import typer
from rich.table import Table

from ttllm.cli import _common
from ttllm.cli._common import TtllmTyper, console, json_mode, print_json
from ttllm.cli.client import TTLLMClient
from ttllm.cli.harness import base, claude, freehand, state
from ttllm.cli.harness.base import PASSTHROUGH

HARNESSES = {claude.NAME: claude, freehand.NAME: freehand}

# Harnesses whose `configure` stores a long-lived token (no key-helper hook).
STORES_TOKEN = {freehand.NAME}

EXPIRY_WARNING = timedelta(days=3)
HELPER_TTL_DAYS = 1

app = TtllmTyper(help="Run or configure agent harnesses (Claude Code, Freehand) through the gateway")
# Plain Typer: an injected --json flag would swallow the passthrough argument of the same name.
run_app = typer.Typer(help="Run a harness through the gateway with a temporary token, revoked on exit")
configure_app = typer.Typer(help="Point a harness's own config at the gateway (undo with `unconfigure`)")
app.add_typer(run_app, name="run")
app.add_typer(configure_app, name="configure")


def _base_url() -> str:
    return TTLLMClient.base_url_from_session()


def _harness_name(name: str) -> str:
    if name not in HARNESSES:
        raise typer.BadParameter(f"unknown harness {name!r}; one of: {', '.join(HARNESSES)}", param_hint="NAME")
    return name


# --- run ---

_TTL = typer.Option(1, "--ttl-days", min=1, help="Lifetime of the temporary token (revoked on exit anyway)")
_KEEP = typer.Option([], "--keep-env", help="Variable to keep that would otherwise be stripped (repeatable)")
_BIN = typer.Option(None, "--bin", help="Path to the harness executable")


@run_app.command("claude", context_settings=PASSTHROUGH)
def run_claude(
    ctx: typer.Context,
    ttl_days: int = _TTL,
    small_model: Optional[str] = typer.Option(
        None, "--small-model", help="Gateway model for Claude Code's background/haiku calls (ANTHROPIC_DEFAULT_HAIKU_MODEL)"
    ),
    keep_env: list[str] = _KEEP,
    bin_: Optional[str] = _BIN,
):
    """Run Claude Code through the gateway. Extra arguments are passed to claude
    (use `--` before claude flags that clash with these, e.g. `-- --help`)."""
    binary = base.find_binary(claude.BINARY, bin_)
    base_url = _base_url()
    rc = base.launch(
        claude.NAME,
        binary,
        ctx.args,
        ttl_days=ttl_days,
        build_env=lambda token: (
            claude.build_env(dict(os.environ), base_url=base_url, token=token, keep=keep_env, small_model=small_model),
            None,
        ),
    )
    raise typer.Exit(rc)


@run_app.command("freehand", context_settings=PASSTHROUGH)
def run_freehand(
    ctx: typer.Context,
    model: str = typer.Option(freehand.DEFAULT_MODEL, "--model", help="Gateway model (name must contain 'claude-')"),
    ttl_days: int = _TTL,
    keep_env: list[str] = _KEEP,
    bin_: Optional[str] = _BIN,
):
    """Run Freehand through the gateway in a throwaway FREEHAND_HOME (your ~/.freehand
    config is copied in, then deleted with the session). Extra arguments are passed to
    freehand (use `--` before flags that clash with these)."""
    freehand.check_model(model)
    binary = base.find_binary(freehand.BINARY, bin_)
    base_url = _base_url()
    rc = base.launch(
        freehand.NAME,
        binary,
        ctx.args,
        ttl_days=ttl_days,
        build_env=lambda token: freehand.build_env(
            dict(os.environ), base_url=base_url, token=token, keep=keep_env, model=model
        ),
    )
    raise typer.Exit(rc)


# --- configure / unconfigure ---


def _patches(build, **kwargs) -> list[base.JsonPatch]:
    try:
        return build(**kwargs)
    except ValueError as e:  # unreadable existing config (JSONDecodeError is a ValueError)
        console.print(f"[red]Can't update the existing config: {e}[/red]")
        raise typer.Exit(1)


def _confirm(patches: list[base.JsonPatch], yes: bool, note: str | None = None) -> None:
    base.show_diff(patches)
    if note:
        console.print(note)
    if not yes and not typer.confirm("Apply?", default=True):
        raise typer.Exit(1)


def _undo(name: str, record: dict, binary: str | None = None) -> None:
    """Revert one `configure`: revoke its token(s), remove stored keys, restore config keys."""
    if record.get("token_id"):
        base.revoke_token(record["token_id"])
    if name in STORES_TOKEN:
        freehand.remove_key(binary or base.shutil.which(freehand.BINARY))
    cached = state.get_cached_token(name)
    if cached:
        base.revoke_token(cached["id"])
        state.set_cached_token(name, None)
    base.undo_patches(record.get("files", []))
    state.set_configured(name, None)


@configure_app.command("claude")
def configure_claude(
    scope: str = typer.Option("user", "--scope", help="user: ~/.claude/settings.json; project: ./.claude/settings.local.json"),
    model: Optional[str] = typer.Option(None, "--model", help="Default gateway model (ANTHROPIC_MODEL)"),
    small_model: Optional[str] = typer.Option(None, "--small-model", help="Background model (ANTHROPIC_DEFAULT_HAIKU_MODEL)"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
):
    """Point Claude Code at the gateway via settings.json. No token is stored there:
    `apiKeyHelper` runs `ttllm harness token claude`, which hands out short-lived tokens
    from your login session."""
    if scope not in ("user", "project"):
        raise typer.BadParameter("must be 'user' or 'project'", param_hint="--scope")
    base_url = _base_url()
    _common.get_client().close()  # fail now, not on Claude's first request, if not logged in
    kwargs = dict(base_url=base_url, scope=scope, model=model, small_model=small_model)
    _confirm(_patches(claude.configure_patches, **kwargs), yes)

    previous = state.get_configured(claude.NAME)
    if previous:
        _undo(claude.NAME, previous)
    records = base.apply_patches(_patches(claude.configure_patches, **kwargs))
    state.set_configured(claude.NAME, {
        "base_url": base_url, "scope": scope, "model": model,
        "configured_at": datetime.now(timezone.utc).isoformat(), "files": records,
    })
    overriding = [v for v in claude.OVERRIDING_ENV if os.environ.get(v)]
    console.print(f"[green]Claude Code now uses {claude.gateway_url(base_url)}.[/green]")
    if overriding:
        console.print(f"[yellow]Set in your shell and overriding this config: {', '.join(overriding)}[/yellow]")


@configure_app.command("freehand")
def configure_freehand(
    model: str = typer.Option(freehand.DEFAULT_MODEL, "--model", help="Gateway model (name must contain 'claude-')"),
    ttl_days: int = typer.Option(30, "--ttl-days", min=1, help="Lifetime of the stored token"),
    bin_: Optional[str] = _BIN,
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask for confirmation"),
):
    """Point Freehand's config.json at the gateway and save a gateway token in its
    auth.json (mode 0600). Freehand can't fetch keys on demand, so the token is long-lived:
    re-run to rotate it, `unconfigure` to revoke it."""
    freehand.check_model(model)
    binary = base.find_binary(freehand.BINARY, bin_)
    base_url = _base_url()
    note = (
        f"A {ttl_days}-day gateway token will be saved in {freehand.home() / 'auth.json'} as {freehand.KEY_ENV}. "
        "Freehand has no sandbox: anything it runs can read that file."
    )
    _confirm(_patches(freehand.configure_patches, base_url=base_url, model=model), yes, note)

    previous = state.get_configured(freehand.NAME)
    if previous:
        _undo(freehand.NAME, previous, binary)
    created = base.mint_token(freehand.NAME, ttl_days)
    try:
        freehand.save_key(binary, created["access_token"])
        records = base.apply_patches(_patches(freehand.configure_patches, base_url=base_url, model=model))
    except BaseException:
        base.revoke_token(created["id"])
        raise
    state.set_configured(freehand.NAME, {
        "base_url": base_url, "model": model, "home": str(freehand.home()),
        "configured_at": datetime.now(timezone.utc).isoformat(), "files": records,
        "token_id": created["id"], "token_expires_at": created["expires_at"],
    })
    console.print(f"[green]Freehand now uses {base_url.rstrip('/')}/anthropic with {model}.[/green]")
    if os.environ.get(freehand.KEY_ENV):
        console.print(f"[yellow]{freehand.KEY_ENV} is set in your shell and overrides the saved key.[/yellow]")


@app.command("unconfigure")
def unconfigure(name: str = typer.Argument(..., help="Harness name", callback=_harness_name)):
    """Undo `configure`: revoke its token and restore the config keys it set."""
    record = state.get_configured(name)
    if not record:
        console.print(f"{name} is not configured by ttllm.")
        return
    _undo(name, record)
    console.print(f"[green]{name} no longer configured for the gateway.[/green]")


# --- token (apiKeyHelper) ---


@app.command("token", hidden=True)
def token(name: str = typer.Argument(..., help="Harness name", callback=_harness_name)):
    """Print a short-lived gateway token for NAME, reusing a cached one while it's valid and
    not close to expiry."""
    base_url = _base_url()
    now = datetime.now(timezone.utc)
    cached = state.get_cached_token(name)
    if cached and cached.get("base_url") == base_url:
        issued, expires = base.parse_ts(cached["issued_at"]), base.parse_ts(cached["expires_at"])
        # Fresh enough, and still accepted: Claude Code re-runs the helper on a 401/403, so
        # a token revoked behind our back (admin UI, user deactivated) must not be handed out again.
        if expires and issued and expires - now > (expires - issued) / 10 and base.token_is_valid(base_url, cached["token"]):
            sys.stdout.write(cached["token"] + "\n")
            return
    created = base.mint_token(name, HELPER_TTL_DAYS)
    state.set_cached_token(name, {
        "id": created["id"], "token": created["access_token"], "base_url": base_url,
        "issued_at": now.isoformat(), "expires_at": created["expires_at"],
    })
    if cached:
        # Quietly: stdout is the key, and a stale token expires on its own anyway.
        try:
            with _common.get_client() as client:
                client.delete(f"/me/tokens/{cached['id']}")
        except (Exception, typer.Exit):
            pass
    sys.stdout.write(created["access_token"] + "\n")


# --- status / list ---


def _status(name: str) -> dict:
    module = HARNESSES[name]
    record = state.get_configured(name)
    info: dict = {
        "name": name,
        "installed": bool(base.shutil.which(module.BINARY)),
        "configured": bool(record),
        "warnings": [],
    }
    if not record:
        return info
    info.update(
        base_url=record["base_url"],
        model=record.get("model"),
        files=[f["path"] for f in record.get("files", [])],
        configured_at=record.get("configured_at"),
    )
    expires = record.get("token_expires_at")
    if name in STORES_TOKEN:
        info["token_id"] = record.get("token_id")
    else:
        cached = state.get_cached_token(name)
        expires = cached["expires_at"] if cached else None
        info["token_source"] = "apiKeyHelper (short-lived, from your login session)"
    info["token_expires_at"] = expires
    exp = base.parse_ts(expires)
    if exp and name in STORES_TOKEN:
        left = exp - datetime.now(timezone.utc)
        if left <= timedelta(0):
            info["warnings"].append(f"stored token expired; run `ttllm harness configure {name}` to rotate it")
        elif left < EXPIRY_WARNING:
            info["warnings"].append(f"stored token expires in {left.days}d {left.seconds // 3600}h")
    if record["base_url"] != _base_url():
        info["warnings"].append(f"configured for {record['base_url']}, but you're logged in to {_base_url()}")
    overriding = [v for v in module.OVERRIDING_ENV if os.environ.get(v)]
    if overriding:
        info["warnings"].append(f"set in your shell and overriding the config: {', '.join(overriding)}")
    return info


@app.command("status")
def status(name: str = typer.Argument(..., help="Harness name", callback=_harness_name)):
    """Show what `configure` set up for a harness and anything that overrides it."""
    info = _status(name)
    if json_mode():
        print_json(info)
        return
    console.print(f"[bold]{name}[/bold]: {'installed' if info['installed'] else '[yellow]not installed[/yellow]'}, "
                  f"{'configured' if info['configured'] else 'not configured'}")
    for key in ("base_url", "model", "token_source", "token_id", "token_expires_at", "configured_at"):
        if info.get(key):
            console.print(f"  {key}: {info[key]}")
    for path in info.get("files", []):
        console.print(f"  file: {path}")
    for w in info["warnings"]:
        console.print(f"  [yellow]warning:[/yellow] {w}")


@app.command("list")
def list_harnesses():
    """List supported harnesses: installed, configured, token expiry."""
    rows = [_status(name) for name in HARNESSES]
    if json_mode():
        print_json(rows)
        return
    table = Table("Harness", "Installed", "Configured", "Model", "Token expires", "Warnings")
    for r in rows:
        table.add_row(
            r["name"],
            "yes" if r["installed"] else "no",
            "yes" if r["configured"] else "no",
            r.get("model") or "",
            r.get("token_expires_at") or "",
            "; ".join(r["warnings"]),
        )
    console.print(table)
