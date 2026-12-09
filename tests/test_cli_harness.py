"""`ttllm harness`: run (token lifecycle, env scrubbing, passthrough), configure/unconfigure, token helper."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from ttllm.cli import _common, client as cli_client, main
from ttllm.cli.harness import base, freehand, state

runner = CliRunner()

TOKEN_ID = "22222222-2222-2222-2222-222222222222"


class _Api:
    """Fake gateway recording the token calls."""

    def __init__(self, monkeypatch, delete_status: int = 204):
        self.requests: list[httpx.Request] = []
        self.delete_status = delete_status
        self.minted = 0
        transport = httpx.MockTransport(self._handle)
        # A fresh client per get_client() call: each is closed by its `with` block.
        monkeypatch.setattr(
            _common, "get_client", lambda: httpx.Client(base_url="http://test", transport=transport)
        )
        monkeypatch.setattr(cli_client.TTLLMClient, "base_url_from_session", staticmethod(lambda: "https://gw.example/"))
        monkeypatch.setattr(base, "gateway_client", lambda url: httpx.Client(base_url=url, transport=transport))
        self.rejected_keys: set[str] = set()

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "POST" and request.url.path == "/me/tokens":
            self.minted += 1
            return httpx.Response(201, json={
                "access_token": f"tok-{self.minted}" if self.minted > 1 else "tok-123",
                "token_type": "bearer", "permissions": ["llm.invoke"],
                "id": TOKEN_ID if self.minted == 1 else f"{TOKEN_ID[:-3]}{self.minted:03d}",
                "label": "x", "expires_at": None,
            })
        if request.method == "GET" and request.url.path == "/anthropic/v1/models":
            if request.headers.get("x-api-key") in self.rejected_keys:
                return httpx.Response(401, json={"error": {"type": "authentication_error"}})
            return httpx.Response(200, json={"data": []})
        if request.method == "DELETE":
            return httpx.Response(self.delete_status)
        return httpx.Response(500)

    def calls(self, method: str) -> list[httpx.Request]:
        return [r for r in self.requests if r.method == method]


class _Child:
    """Stand-in for subprocess.Popen capturing what was launched."""

    launched: list[dict] = []
    rc = 0
    raise_on_start: Exception | None = None

    def __init__(self, argv, env):
        if _Child.raise_on_start:
            raise _Child.raise_on_start
        _Child.launched.append({"argv": argv, "env": env})

    def wait(self):
        return _Child.rc

    def send_signal(self, signum):
        pass


@pytest.fixture
def api(monkeypatch):
    return _Api(monkeypatch)


@pytest.fixture(autouse=True)
def child(monkeypatch):
    _Child.launched = []
    _Child.rc = 0
    _Child.raise_on_start = None
    monkeypatch.setattr(base.subprocess, "Popen", _Child)
    monkeypatch.setattr(base.shutil, "which", lambda name: f"/usr/bin/{name}")
    return _Child


def _invoke(*args, env=None):
    return runner.invoke(main.app, ["harness", "run", "claude", *args], env=env)


def test_mints_runs_and_revokes(api, child):
    result = _invoke()
    assert result.exit_code == 0, result.output

    (post,) = api.calls("POST")
    body = json.loads(post.content)
    assert body["ttl_days"] == 1
    assert body["permissions"] == ["llm.invoke"]
    assert body["label"].startswith("ttllm harness claude@")

    (delete,) = api.calls("DELETE")
    assert delete.url.path == f"/me/tokens/{TOKEN_ID}"

    env = child.launched[0]["env"]
    assert env["ANTHROPIC_BASE_URL"] == "https://gw.example/anthropic"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "tok-123"


@pytest.mark.parametrize(
    "args",
    [
        ["--resume"],
        ["-p", "hello", "--model", "x"],
        ["--model", "opus", "--verbose"],
        ["--", "--help"],
    ],
)
def test_args_pass_through(api, child, args):
    result = _invoke(*args)
    assert result.exit_code == 0, result.output
    expected = [a for a in args if a != "--"]
    assert child.launched[0]["argv"] == ["/usr/bin/claude", *expected]


def test_own_options_are_consumed(api, child):
    result = _invoke("--ttl-days", "3", "--small-model", "haiku-gw", "--continue")
    assert result.exit_code == 0, result.output
    assert json.loads(api.calls("POST")[0].content)["ttl_days"] == 3
    assert child.launched[0]["argv"] == ["/usr/bin/claude", "--continue"]
    assert child.launched[0]["env"]["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "haiku-gw"


def test_env_scrubbed(api, child):
    env = {
        "ANTHROPIC_API_KEY": "real-key",
        "ANTHROPIC_MODEL": "m",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "CLAUDE_CONFIG_DIR": "/cfg",
        "AWS_BEARER_TOKEN_BEDROCK": "b",
        "HOME_SOMETHING": "kept",
    }
    result = _invoke("--keep-env", "CLAUDE_CONFIG_DIR", env=env)
    assert result.exit_code == 0, result.output
    child_env = child.launched[0]["env"]
    for gone in ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "CLAUDE_CODE_USE_BEDROCK", "AWS_BEARER_TOKEN_BEDROCK"):
        assert gone not in child_env
    assert child_env["CLAUDE_CONFIG_DIR"] == "/cfg"
    assert child_env["HOME_SOMETHING"] == "kept"


def test_exit_code_propagated_and_token_revoked(api, child):
    child.rc = 7
    result = _invoke()
    assert result.exit_code == 7
    assert len(api.calls("DELETE")) == 1


def test_revoked_when_launch_fails(api, child):
    child.raise_on_start = OSError("exec format error")
    result = _invoke()
    assert result.exit_code != 0
    assert len(api.calls("DELETE")) == 1


def test_revoke_failure_warns(monkeypatch, child):
    api = _Api(monkeypatch, delete_status=500)
    result = _invoke()
    assert result.exit_code == 0
    assert "ttllm me tokens delete" in result.output
    assert len(api.calls("DELETE")) == 1


def test_missing_binary_mints_nothing(api, monkeypatch):
    monkeypatch.setattr(base.shutil, "which", lambda name: None)
    result = _invoke()
    assert result.exit_code == 1
    assert "claude not found" in result.output
    assert api.requests == []


def test_old_run_command_is_gone(api):
    result = runner.invoke(main.app, ["run", "claude"])
    assert result.exit_code != 0
    assert api.requests == []


# --- run freehand ---


def _run_freehand(*args, env=None):
    return runner.invoke(main.app, ["harness", "run", "freehand", *args], env=env)


@pytest.fixture
def snapshot_child(monkeypatch, child):
    """Like `child`, but also captures FREEHAND_HOME/config.json at launch (the home is deleted on exit)."""
    configs: list[dict] = []

    class _Snap(_Child):
        def __init__(self, argv, env):
            super().__init__(argv, env)
            home = env.get("FREEHAND_HOME")
            if home:
                configs.append(json.loads((Path(home) / "config.json").read_text()))

    monkeypatch.setattr(base.subprocess, "Popen", _Snap)
    return configs


def test_freehand_run_uses_throwaway_home(api, child, snapshot_child, tmp_path, monkeypatch):
    user_home = tmp_path / "fh"
    user_home.mkdir()
    (user_home / "config.json").write_text(json.dumps({"mcp_servers": {"x": {"command": "y"}}, "model": "gpt-6"}))
    env = {"FREEHAND_HOME": str(user_home), "OPENAI_API_KEY": "sk", "ANTHROPIC_API_KEY": "ak", "KEEP_ME": "1"}

    result = _run_freehand("--model", "claude-sonnet-5", "-p", "hi", env=env)
    assert result.exit_code == 0, result.output

    launched = child.launched[0]
    assert launched["argv"] == ["/usr/bin/freehand", "-p", "hi"]
    child_env = launched["env"]
    assert child_env["TTLLM_GATEWAY_KEY"] == "tok-123"
    assert child_env["FREEHAND_HOME"] != str(user_home)
    assert not Path(child_env["FREEHAND_HOME"]).exists()  # cleaned up
    for gone in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        assert gone not in child_env
    assert child_env["KEEP_ME"] == "1"

    (config,) = snapshot_child
    assert config["gateway"] == {
        "api_base": "https://gw.example/anthropic/v1",
        "anthropic_api_base": "https://gw.example/anthropic",
        "api_key_env": "TTLLM_GATEWAY_KEY",
    }
    assert config["model"] == "claude-sonnet-5"
    assert config["mcp_servers"] == {"x": {"command": "y"}}  # user's config carried over
    assert config["shell_environment_policy"]["ignore_default_excludes"] is False
    assert config["session_titles"] == "off"
    assert config["model_catalog_url"] is None
    assert json.loads((user_home / "config.json").read_text())["model"] == "gpt-6"  # untouched

    assert json.loads(api.calls("POST")[0].content)["label"].startswith("ttllm harness freehand@")
    assert len(api.calls("DELETE")) == 1


def test_freehand_run_rejects_non_claude_model(api, child):
    result = _run_freehand("--model", "gpt-6")
    assert result.exit_code != 0
    assert api.requests == []
    assert child.launched == []


# --- configure / unconfigure ---


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Isolated HOME, ttllm config dir and cwd."""
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in ("CLAUDE_CONFIG_DIR", "FREEHAND_HOME", "TTLLM_GATEWAY_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(cli_client, "SESSION_DIR", tmp_path / ".config" / "ttllm")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _harness(*args):
    return runner.invoke(main.app, ["harness", *args])


def test_configure_claude_merges_and_unconfigure_restores(api, home):
    settings = home / ".claude" / "settings.json"
    settings.parent.mkdir()
    original = {"theme": "dark", "env": {"FOO": "1"}, "apiKeyHelper": "old-helper"}
    settings.write_text(json.dumps(original))

    result = _harness("configure", "claude", "--model", "claude-opus-5-5", "--yes")
    assert result.exit_code == 0, result.output

    data = json.loads(settings.read_text())
    assert data["theme"] == "dark"
    assert data["env"] == {
        "FOO": "1",
        "ANTHROPIC_BASE_URL": "https://gw.example/anthropic",
        "ANTHROPIC_MODEL": "claude-opus-5-5",
    }
    assert data["apiKeyHelper"].endswith("harness token claude")
    assert list(settings.parent.glob("settings.json.ttllm-bak-*"))
    assert api.calls("POST") == []  # no token stored for Claude

    # An edit made after configure survives unconfigure.
    data["permissions"] = {"allow": ["Bash(ls)"]}
    settings.write_text(json.dumps(data))

    result = _harness("unconfigure", "claude")
    assert result.exit_code == 0, result.output
    assert json.loads(settings.read_text()) == {**original, "permissions": {"allow": ["Bash(ls)"]}}
    assert state.get_configured("claude") is None


def test_configure_claude_project_scope_creates_and_removes_file(api, home):
    result = _harness("configure", "claude", "--scope", "project", "--yes")
    assert result.exit_code == 0, result.output
    path = home / ".claude" / "settings.local.json"
    assert json.loads(path.read_text())["env"]["ANTHROPIC_BASE_URL"] == "https://gw.example/anthropic"
    assert _harness("unconfigure", "claude").exit_code == 0
    assert not path.exists()


def test_configure_declined_changes_nothing(api, home):
    result = runner.invoke(main.app, ["harness", "configure", "claude"], input="n\n")
    assert result.exit_code != 0
    assert not (home / ".claude" / "settings.json").exists()
    assert state.get_configured("claude") is None


class _FreehandCli:
    def __init__(self, monkeypatch):
        self.calls: list[tuple[list[str], str | None]] = []
        monkeypatch.setattr(freehand.subprocess, "run", self._run)

    def _run(self, argv, input=None, **_kw):
        self.calls.append((argv[1:], input))
        return freehand.subprocess.CompletedProcess(argv, 0, "", "")


def test_configure_freehand_stores_token_rotates_and_unconfigures(api, home, monkeypatch):
    fh_home = home / ".freehand"
    fh_home.mkdir()
    (fh_home / "config.json").write_text(json.dumps({"model": "gpt-6", "hooks": {"pre_bash": "x"}}))
    cli = _FreehandCli(monkeypatch)

    result = _harness("configure", "freehand", "--model", "claude-opus-5-5", "--yes")
    assert result.exit_code == 0, result.output
    assert cli.calls == [(["login", "--key-env", "TTLLM_GATEWAY_KEY"], "tok-123\n")]
    assert json.loads(api.calls("POST")[0].content)["ttl_days"] == 30
    config = json.loads((fh_home / "config.json").read_text())
    assert config["model"] == "claude-opus-5-5"
    assert config["gateway"]["anthropic_api_base"] == "https://gw.example/anthropic"
    assert config["hooks"] == {"pre_bash": "x"}
    assert state.get_configured("freehand")["token_id"] == TOKEN_ID

    # Re-running rotates: the old token is revoked and its key removed before the new one is saved.
    result = _harness("configure", "freehand", "--yes")
    assert result.exit_code == 0, result.output
    assert [r.url.path for r in api.calls("DELETE")] == [f"/me/tokens/{TOKEN_ID}"]
    assert cli.calls[1:] == [
        (["logout", "--key-env", "TTLLM_GATEWAY_KEY"], None),
        (["login", "--key-env", "TTLLM_GATEWAY_KEY"], "tok-2\n"),
    ]

    status = json.loads(_harness("status", "freehand", "--json").output)
    assert status["configured"] and status["token_id"] != TOKEN_ID and status["warnings"] == []

    result = _harness("unconfigure", "freehand")
    assert result.exit_code == 0, result.output
    assert len(api.calls("DELETE")) == 2
    assert cli.calls[-1] == (["logout", "--key-env", "TTLLM_GATEWAY_KEY"], None)
    assert json.loads((fh_home / "config.json").read_text()) == {"model": "gpt-6", "hooks": {"pre_bash": "x"}}


def test_configure_freehand_rejects_non_claude_model(api, home, monkeypatch):
    cli = _FreehandCli(monkeypatch)
    result = _harness("configure", "freehand", "--model", "gpt-6", "--yes")
    assert result.exit_code != 0
    assert api.requests == [] and cli.calls == []


# --- token helper ---


def test_token_helper_caches_and_rotates(api, home):
    first = _harness("token", "claude")
    assert first.exit_code == 0, first.output
    assert first.output == "tok-123\n"
    assert _harness("token", "claude").output == "tok-123\n"
    assert len(api.calls("POST")) == 1
    assert json.loads(api.calls("POST")[0].content)["ttl_days"] == 1
    cache = cli_client.SESSION_DIR / "harness-tokens.json"
    assert oct(cache.stat().st_mode & 0o777) == "0o600"

    # Close to expiry: mint a new one and revoke the old one.
    cached = state.get_cached_token("claude")
    now = datetime.now(timezone.utc)
    cached.update(issued_at=(now - timedelta(hours=23)).isoformat(), expires_at=(now + timedelta(hours=1)).isoformat())
    state.set_cached_token("claude", cached)
    assert _harness("token", "claude").output == "tok-2\n"
    assert [r.url.path for r in api.calls("DELETE")] == [f"/me/tokens/{TOKEN_ID}"]


def test_unconfigure_claude_revokes_helper_token(api, home):
    assert _harness("configure", "claude", "--yes").exit_code == 0
    assert _harness("token", "claude").exit_code == 0
    assert _harness("unconfigure", "claude").exit_code == 0
    assert [r.url.path for r in api.calls("DELETE")] == [f"/me/tokens/{TOKEN_ID}"]
    assert state.get_cached_token("claude") is None


def test_list_json(api, home):
    rows = json.loads(_harness("list", "--json").output)
    assert [r["name"] for r in rows] == ["claude", "freehand"]
    assert all(r["installed"] and not r["configured"] for r in rows)


def test_token_helper_replaces_rejected_token(api, home):
    assert _harness("token", "claude").output == "tok-123\n"
    api.rejected_keys.add("tok-123")  # e.g. revoked from the admin UI
    assert _harness("token", "claude").output == "tok-2\n"
    assert state.get_cached_token("claude")["token"] == "tok-2"
    (check,) = [r for r in api.calls("GET") if r.headers.get("x-api-key") == "tok-123"]
    assert check.url.path == "/anthropic/v1/models"


def test_token_helper_keeps_cached_token_when_gateway_unreachable(api, home, monkeypatch):
    assert _harness("token", "claude").output == "tok-123\n"

    def _down(request):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(base, "gateway_client", lambda url: httpx.Client(base_url=url, transport=httpx.MockTransport(_down)))
    assert _harness("token", "claude").output == "tok-123\n"
    assert len(api.calls("POST")) == 1
