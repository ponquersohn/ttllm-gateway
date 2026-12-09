"""Local bookkeeping for `ttllm harness` (both files 0600, next to the login session).

- ``harnesses.json``: what `configure` did per harness — gateway URL, the token it stored
  (if any), and the JSON keys it set with their prior values — so `unconfigure` can undo it.
- ``harness-tokens.json``: short-lived tokens handed out by `ttllm harness token` (Claude
  Code's ``apiKeyHelper``), reused until close to expiry.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ttllm.cli import client as _client


def _dir() -> Path:
    return _client.SESSION_DIR


def _load(name: str) -> dict:
    path = _dir() / name
    if not path.exists():
        return {}
    return json.loads(path.read_text() or "{}")


def _save(name: str, data: dict) -> None:
    d = _dir()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = d / name
    # Create with 0600 before writing: these files hold live gateway tokens.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
    os.chmod(path, 0o600)


CONFIGURED = "harnesses.json"
TOKENS = "harness-tokens.json"


def get_configured(harness: str) -> dict | None:
    return _load(CONFIGURED).get(harness)


def set_configured(harness: str, record: dict | None) -> None:
    data = _load(CONFIGURED)
    if record is None:
        data.pop(harness, None)
    else:
        data[harness] = record
    _save(CONFIGURED, data)


def get_cached_token(harness: str) -> dict | None:
    return _load(TOKENS).get(harness)


def set_cached_token(harness: str, record: dict | None) -> None:
    data = _load(TOKENS)
    if record is None:
        data.pop(harness, None)
    else:
        data[harness] = record
    _save(TOKENS, data)
