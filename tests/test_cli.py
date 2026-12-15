import subprocess
import sys

import pytest
import uvicorn

from mia_router.cli import main
from mia_router.config import load_policy


def cli(directory, *args):
    return subprocess.run(
        [sys.executable, "-m", "mia_router.cli", *args],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_init_config_creates_valid_policy_and_preserves_edits(tmp_path):
    result = cli(tmp_path, "init-config")
    policy_file = tmp_path / "router.toml"
    assert result.returncode == 0, result.stderr
    assert load_policy(policy_file) == load_policy()
    policy_file.write_text("# user-edited policy\n")

    result = cli(tmp_path, "init-config")
    assert result.returncode == 1
    assert "already exists" in result.stderr
    assert policy_file.read_text() == "# user-edited policy\n"


def test_check_config_uses_custom_models_and_honors_explicit_override(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-test-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test-secret")
    result = cli(tmp_path, "init-config")
    assert result.returncode == 0, result.stderr
    result = cli(tmp_path, "init-config", "--output", "another.toml")
    assert result.returncode == 0, result.stderr

    policy_file = tmp_path / "router.toml"
    original = policy_file.read_text()
    policy_file.write_text(
        original.replace(
            'provider = "openai"\nname = "gpt-4.1-mini"',
            'provider = "gemini"\nname = "my-fast-model"',
        ).replace(
            'provider = "openai"\nname = "gpt-5.4-mini"',
            'provider = "anthropic"\nname = "my-strong-model"',
        )
    )
    result = cli(tmp_path, "check-config")
    assert result.returncode == 0, result.stderr
    assert "gemini/my-fast-model" in result.stdout
    assert "anthropic/my-strong-model" in result.stdout
    assert "test-secret" not in result.stdout + result.stderr

    result = cli(tmp_path, "--config", "another.toml", "check-config")
    assert result.returncode == 0, result.stderr
    assert "openai/gpt-4.1-mini" in result.stdout


def test_dotenv_model_overrides_work_without_toml(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "MIA_FAST_PROVIDER=gemini\nMIA_FAST_MODEL=dotenv-fast\n"
        "MIA_STRONG_PROVIDER=deepseek\nMIA_STRONG_MODEL=dotenv-strong\n"
        "GEMINI_API_KEY=local-gemini-credential\nDEEPSEEK_API_KEY=local-deepseek-credential\n"
    )
    monkeypatch.setenv("MIA_FAST_MODEL", "exported-fast")
    result = cli(tmp_path, "check-config")
    assert result.returncode == 0, result.stderr
    assert "gemini/exported-fast" in result.stdout
    assert "deepseek/dotenv-strong" in result.stdout
    assert "local-gemini-credential" not in result.stdout + result.stderr


def test_provider_override_uses_new_endpoint_and_key(tmp_path, monkeypatch):
    assert cli(tmp_path, "init-config").returncode == 0
    path = tmp_path / "router.toml"
    path.write_text(
        path.read_text().replace(
            '[fast]\nprovider = "openai"',
            '[fast]\nprovider = "compatible"\nbase_url = "https://example.invalid/v1"\n'
            'api_key_env = "OLD_ENDPOINT_KEY"',
        )
    )
    monkeypatch.delenv("OLD_ENDPOINT_KEY", raising=False)
    monkeypatch.setenv("MIA_FAST_PROVIDER", "gemini")
    monkeypatch.setenv("MIA_FAST_MODEL", "my-env-fast")
    monkeypatch.setenv("GEMINI_API_KEY", "local-gemini-credential")
    monkeypatch.setenv("OPENAI_API_KEY", "local-openai-credential")

    result = cli(tmp_path, "check-config")
    assert result.returncode == 0, result.stderr
    assert "gemini/my-env-fast" in result.stdout


def test_serve_suppresses_websocket_handshake_paths(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "fixture")
    monkeypatch.setenv("ADAPTER_API_KEY", "a" * 32)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mia-router-brain", "serve", "--public-url", "https://fixture.invalid"],
    )

    async def check_server(server):
        assert server.config.access_log is False
        assert server.config.log_level == "warning"

    monkeypatch.setattr(uvicorn.Server, "serve", check_server)
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
