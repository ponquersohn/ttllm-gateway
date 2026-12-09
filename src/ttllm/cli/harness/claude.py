"""Claude Code harness."""

from __future__ import annotations

import os
import shlex
import shutil
import sys
from pathlib import Path

from ttllm.cli.harness.base import JsonPatch, scrub_env

NAME = "claude"
BINARY = "claude"

# Every ANTHROPIC_* / CLAUDE* variable could point Claude Code somewhere else
# (an API key, CLAUDE_CODE_USE_BEDROCK, ...).
STRIP_PREFIXES = ("ANTHROPIC_", "CLAUDE")

# Variables that, set in the shell, override what `configure` wrote to settings.json.
OVERRIDING_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX")


def gateway_url(base_url: str) -> str:
    return f"{base_url.rstrip('/')}/anthropic"


def build_env(
    base_env: dict[str, str],
    *,
    base_url: str,
    token: str,
    keep: list[str],
    small_model: str | None,
) -> dict[str, str]:
    """Environment for Claude Code: scrubbed of conflicting vars, pointed at the gateway."""
    env = scrub_env(base_env, prefixes=STRIP_PREFIXES, keep=keep)
    env["ANTHROPIC_BASE_URL"] = gateway_url(base_url)
    # Sent as `Authorization: Bearer`. Unlike ANTHROPIC_API_KEY (x-api-key), it doesn't make
    # interactive Claude Code ask whether to trust a custom API key.
    env["ANTHROPIC_AUTH_TOKEN"] = token
    if small_model:
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = small_model
    return env


def settings_path(scope: str, base_env: dict[str, str] | None = None) -> Path:
    env = os.environ if base_env is None else base_env
    if scope == "project":
        return Path.cwd() / ".claude" / "settings.local.json"
    config_dir = env.get("CLAUDE_CONFIG_DIR")
    return (Path(config_dir) if config_dir else Path.home() / ".claude") / "settings.json"


def helper_command() -> str:
    """Absolute command for Claude Code's apiKeyHelper. Claude runs it from its own shell,
    which may not have ttllm's virtualenv on PATH."""
    exe = shutil.which("ttllm")
    if exe:
        return f"{shlex.quote(str(Path(exe).resolve()))} harness token {NAME}"
    argv0 = Path(sys.argv[0])
    if argv0.name == "ttllm" and argv0.exists():
        return f"{shlex.quote(str(argv0.resolve()))} harness token {NAME}"
    return f"{shlex.quote(sys.executable)} -m ttllm.cli.main harness token {NAME}"


def configure_patches(
    *, base_url: str, scope: str, model: str | None, small_model: str | None
) -> list[JsonPatch]:
    values: dict[tuple[str, ...], object] = {
        ("env", "ANTHROPIC_BASE_URL"): gateway_url(base_url),
        ("apiKeyHelper",): helper_command(),
    }
    if model:
        values[("env", "ANTHROPIC_MODEL")] = model
    if small_model:
        values[("env", "ANTHROPIC_DEFAULT_HAIKU_MODEL")] = small_model
    return [JsonPatch(settings_path(scope), values, mode=0o600).compute()]
