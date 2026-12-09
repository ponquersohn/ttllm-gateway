"""Shared plumbing for `ttllm harness`: tokens, child processes, environment scrubbing,
and reversible JSON config edits.

A harness is a local agent tool (Claude Code, Freehand, ...) that we point at the gateway,
either for one launch (`run`: throwaway token, revoked on exit) or persistently
(`configure`: its own config files edited, every change recorded so `unconfigure` can undo it).
"""

from __future__ import annotations

import copy
import difflib
import json
import os
import shutil
import signal
import socket
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import typer

from ttllm.cli import _common
from ttllm.cli.client import ssl_context
from ttllm.cli._common import console, handle_response

PASSTHROUGH = {
    "allow_extra_args": True,
    "ignore_unknown_options": True,
    "allow_interspersed_args": False,
}

# Credentials that would let any harness bypass the gateway.
COMMON_STRIP_EXTRA = frozenset({"AWS_BEARER_TOKEN_BEDROCK"})


# --- Tokens ---


def token_label(harness: str) -> str:
    return f"ttllm harness {harness}@{socket.gethostname()}"


def mint_token(harness: str, ttl_days: int) -> dict:
    """Mint an ``llm.invoke`` token from the login session (``POST /me/tokens``)."""
    with _common.get_client() as client:
        created = handle_response(
            client.post(
                "/me/tokens",
                json={"label": token_label(harness), "ttl_days": ttl_days, "permissions": ["llm.invoke"]},
            )
        )
    if not created.get("expires_at"):
        created["expires_at"] = (datetime.now(timezone.utc) + timedelta(days=ttl_days)).isoformat()
    return created


def revoke_token(token_id: str) -> bool:
    """Revoke one of our tokens; warn (never raise) if that fails. Returns success."""
    try:
        with _common.get_client() as client:
            resp = client.delete(f"/me/tokens/{token_id}")
        if resp.status_code in (204, 404):
            return True
        problem = f"HTTP {resp.status_code}"
    except (Exception, typer.Exit) as e:  # network down, session gone, ...
        problem = str(e) or type(e).__name__
    console.print(
        f"[yellow]Could not revoke token {token_id} ({problem}). "
        f"Revoke it with: ttllm me tokens delete {token_id}[/yellow]"
    )
    return False


def gateway_client(base_url: str) -> httpx.Client:
    """A client for the gateway that carries no login session (calls authenticate per request)."""
    return httpx.Client(base_url=base_url, timeout=10, verify=ssl_context())


def token_is_valid(base_url: str, token: str) -> bool:
    """Whether the gateway still accepts ``token`` for LLM calls (not revoked, user active,
    ``llm.invoke`` still granted). Only a 401/403 counts as invalid: if the gateway can't be
    reached, a freshly minted token wouldn't help either, so keep the one we have."""
    try:
        with gateway_client(base_url) as client:
            resp = client.get("/anthropic/v1/models", headers={"x-api-key": token})
    except httpx.HTTPError:
        return True
    return resp.status_code not in (401, 403)


def parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    ts = datetime.fromisoformat(value)
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


# --- Child process ---


def find_binary(name: str, override: str | None) -> str:
    binary = override or shutil.which(name)
    if not binary:
        console.print(f"[red]{name} not found on PATH. Install it or pass --bin.[/red]")
        raise typer.Exit(1)
    return binary


def scrub_env(
    base_env: dict[str, str],
    *,
    prefixes: tuple[str, ...],
    extra: frozenset[str] | set[str] = frozenset(),
    keep: list[str] | tuple[str, ...] = (),
) -> dict[str, str]:
    """Copy of ``base_env`` without variables that could route the harness around the gateway."""
    keep_set = set(keep)
    strip_extra = set(extra) | COMMON_STRIP_EXTRA
    return {
        k: v
        for k, v in base_env.items()
        if k in keep_set or not (k.startswith(prefixes) or k in strip_extra)
    }


def run_child(argv: list[str], env: dict[str, str]) -> int:
    """Run the child in the foreground, letting it own Ctrl-C; forward TERM/HUP."""
    proc = subprocess.Popen(argv, env=env)

    def _forward(signum, _frame):
        try:
            proc.send_signal(signum)
        except ProcessLookupError:
            pass

    previous = {
        signal.SIGINT: signal.signal(signal.SIGINT, signal.SIG_IGN),
        signal.SIGTERM: signal.signal(signal.SIGTERM, _forward),
        signal.SIGHUP: signal.signal(signal.SIGHUP, _forward),
    }
    try:
        return proc.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def launch(
    harness: str,
    binary: str,
    args: list[str],
    *,
    ttl_days: int,
    build_env: Callable[[str], tuple[dict[str, str], Callable[[], None] | None]],
) -> int:
    """Mint a throwaway token, run the harness with ``build_env(token)``, revoke on exit."""
    created = mint_token(harness, ttl_days)
    cleanup = None
    try:
        env, cleanup = build_env(created["access_token"])
        return run_child([binary, *args], env)
    finally:
        if cleanup:
            cleanup()
        revoke_token(created["id"])


# --- Reversible JSON edits ---

KeyPath = tuple[str, ...]
_MISSING = object()


def _get(data: dict, path: KeyPath) -> Any:
    for k in path:
        if not isinstance(data, dict) or k not in data:
            return _MISSING
        data = data[k]
    return data


def _set(data: dict, path: KeyPath, value: Any) -> None:
    for k in path[:-1]:
        if not isinstance(data.get(k), dict):
            data[k] = {}
        data = data[k]
    data[path[-1]] = value


def _delete(data: dict, path: KeyPath) -> None:
    """Delete ``path``, then any parent dicts left empty by that."""
    parents = []
    for k in path[:-1]:
        if not isinstance(data.get(k), dict):
            return
        parents.append((data, k))
        data = data[k]
    data.pop(path[-1], None)
    for parent, k in reversed(parents):
        if parent[k]:
            break
        del parent[k]


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    text = path.read_text()
    if not text.strip():
        return {}
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return data


def dump_json(data: dict) -> str:
    return json.dumps(data, indent=2) + "\n"


@dataclass
class JsonPatch:
    """Keys to set in one JSON file, remembering what was there before."""

    path: Path
    values: dict[KeyPath, Any]
    mode: int = 0o600
    before_text: str | None = field(default=None, init=False)
    after_text: str = field(default="", init=False)
    originals: list[dict] = field(default_factory=list, init=False)

    def compute(self) -> "JsonPatch":
        self.before_text = self.path.read_text() if self.path.exists() else None
        current = read_json(self.path)
        updated = copy.deepcopy(current)
        self.originals = []
        for key, value in self.values.items():
            old = _get(current, key)
            self.originals.append(
                {"key": list(key), "had": old is not _MISSING, "value": None if old is _MISSING else old}
            )
            _set(updated, key, value)
        self.after_text = dump_json(updated)
        return self

    @property
    def changed(self) -> bool:
        return self.before_text != self.after_text


def show_diff(patches: list[JsonPatch]) -> None:
    for p in patches:
        if not p.changed:
            console.print(f"[dim]{p.path}: unchanged[/dim]")
            continue
        diff = difflib.unified_diff(
            (p.before_text or "").splitlines(keepends=True),
            p.after_text.splitlines(keepends=True),
            fromfile=f"{p.path} (current)" if p.before_text is not None else "/dev/null",
            tofile=str(p.path),
        )
        console.print("".join(diff).rstrip("\n"), markup=False, highlight=False)


def apply_patches(patches: list[JsonPatch]) -> list[dict]:
    """Write the patched files, backing up existing ones. Returns state records for undo."""
    records = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for p in patches:
        backup = None
        if p.before_text is not None and p.changed:
            backup = p.path.with_name(f"{p.path.name}.ttllm-bak-{stamp}")
            shutil.copy2(p.path, backup)
        if p.changed:
            p.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            mode = (p.path.stat().st_mode & 0o777) if p.path.exists() else p.mode
            p.path.write_text(p.after_text)
            os.chmod(p.path, mode)
        records.append(
            {
                "path": str(p.path),
                "created": p.before_text is None,
                "backup": str(backup) if backup else None,
                "keys": p.originals,
            }
        )
    return records


def undo_patches(records: list[dict]) -> None:
    """Put back each key we set to its prior value (or remove it), leaving everything
    else in the file as it is now, so edits made since `configure` survive."""
    for rec in records:
        path = Path(rec["path"])
        if not path.exists():
            continue
        try:
            data = read_json(path)
        except (ValueError, json.JSONDecodeError) as e:
            console.print(f"[yellow]Skipping {path}: {e}. Restore it by hand (backup: {rec.get('backup')}).[/yellow]")
            continue
        for orig in rec["keys"]:
            key = tuple(orig["key"])
            if orig["had"]:
                _set(data, key, orig["value"])
            else:
                _delete(data, key)
        if rec.get("created") and not data:
            path.unlink()
            console.print(f"Removed {path}")
        else:
            path.write_text(dump_json(data))
            console.print(f"Restored {path}")
