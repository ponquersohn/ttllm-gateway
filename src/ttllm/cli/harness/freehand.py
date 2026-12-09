"""Freehand harness (Microsoft Research's minimal agent harness, `pip install freehand-ai`).

Freehand reads settings only from ``$FREEHAND_HOME/config.json`` (default ``~/.freehand``).
Its ``gateway`` setting picks the wire API from the model name: names containing ``claude-``
use the Anthropic Messages API (key sent as ``x-api-key``); anything else goes to the OpenAI
Responses / Chat Completions APIs, which ttllm doesn't serve, so only ``claude-*`` gateway
models work.

The key is looked up in the environment variable named by ``gateway.api_key_env`` first,
then in ``auth.json``'s saved keys (written by ``freehand login --key-env NAME``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import typer

from ttllm.cli._common import console
from ttllm.cli.harness.base import JsonPatch, dump_json, read_json, scrub_env

NAME = "freehand"
BINARY = "freehand"
KEY_ENV = "TTLLM_GATEWAY_KEY"
DEFAULT_MODEL = "claude-opus-5-5"

# Keys for other providers, plus FREEHAND_HOME (we choose the home).
STRIP_PREFIXES = ("ANTHROPIC_", "OPENAI_")
STRIP_EXTRA = frozenset({"FREEHAND_HOME", KEY_ENV})

# Set in the shell, this overrides the key `configure` saved.
OVERRIDING_ENV = (KEY_ENV,)


def check_model(model: str) -> str:
    if "claude-" not in model:
        raise typer.BadParameter(
            f"{model!r}: Freehand only uses the Anthropic Messages API for model names containing "
            "'claude-'; other names go to OpenAI APIs the gateway doesn't serve.",
            param_hint="--model",
        )
    return model


def gateway_settings(base_url: str) -> dict:
    base = base_url.rstrip("/")
    return {
        "api_base": f"{base}/anthropic/v1",
        "anthropic_api_base": f"{base}/anthropic",
        "api_key_env": KEY_ENV,
    }


def home(base_env: dict[str, str] | None = None) -> Path:
    env = os.environ if base_env is None else base_env
    configured = env.get("FREEHAND_HOME")
    return Path(configured) if configured else Path.home() / ".freehand"


def build_run_home(base_env: dict[str, str], *, base_url: str, model: str) -> Path:
    """A throwaway FREEHAND_HOME whose config.json is the user's own (MCP servers, hooks, ...)
    pointed at the gateway."""
    tmp = Path(tempfile.mkdtemp(prefix="ttllm-freehand-"))
    os.chmod(tmp, 0o700)
    try:
        config = read_json(home(base_env) / "config.json")
    except ValueError:
        config = {}
    config.update(
        gateway=gateway_settings(base_url),
        model=model,
        # No models.dev catalog fetch: pricing comes from the gateway, not a public catalog.
        model_catalog_url=None,
        # The home is deleted on exit, so a title call per session buys nothing.
        session_titles="off",
    )
    # The token is in the environment: keep it out of the bash tool's environment
    # (drops *KEY*, *SECRET*, *TOKEN*). Freehand's default is to pass everything through.
    policy = config.get("shell_environment_policy")
    config["shell_environment_policy"] = {**(policy if isinstance(policy, dict) else {}), "ignore_default_excludes": False}
    path = tmp / "config.json"
    path.write_text(dump_json(config))
    os.chmod(path, 0o600)
    return tmp


def build_env(
    base_env: dict[str, str], *, base_url: str, token: str, keep: list[str], model: str
) -> tuple[dict[str, str], Callable[[], None]]:
    env = scrub_env(base_env, prefixes=STRIP_PREFIXES, extra=STRIP_EXTRA, keep=keep)
    tmp = build_run_home(base_env, base_url=base_url, model=model)
    env["FREEHAND_HOME"] = str(tmp)
    env[KEY_ENV] = token
    return env, lambda: shutil.rmtree(tmp, ignore_errors=True)


def configure_patches(*, base_url: str, model: str) -> list[JsonPatch]:
    values = {
        ("gateway",): gateway_settings(base_url),
        ("model",): model,
        ("model_catalog_url",): None,
    }
    return [JsonPatch(home() / "config.json", values, mode=0o600).compute()]


def _freehand(binary: str, args: list[str], stdin: str | None = None) -> bool:
    result = subprocess.run([binary, *args], input=stdin, capture_output=True, text=True)
    if result.returncode != 0:
        console.print(f"[red]freehand {' '.join(args)} failed:[/red] {result.stderr.strip() or result.stdout.strip()}")
        return False
    return True


def save_key(binary: str, token: str) -> None:
    """Save the token in Freehand's auth.json (mode 0600) under KEY_ENV."""
    if not _freehand(binary, ["login", "--key-env", KEY_ENV], stdin=token + "\n"):
        raise typer.Exit(1)


def remove_key(binary: str | None) -> None:
    """Remove the saved key; only warn on failure (the token is revoked regardless)."""
    if binary and _freehand(binary, ["logout", "--key-env", KEY_ENV]):
        return
    console.print(f"[yellow]Could not remove {KEY_ENV} from {home() / 'auth.json'}; "
                  f"run `freehand logout --key-env {KEY_ENV}`.[/yellow]")
