from typer.testing import CliRunner

from app.cli import app

runner = CliRunner()


def test_cli_help_lists_operator_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "scan" in result.output
    assert "eval" in result.output
    assert "models" in result.output


def test_cli_config_redacts_secrets(monkeypatch):
    from app.settings import settings

    monkeypatch.setattr(settings, "postgres_password", "super-secret-pg-pw")
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "password_hash" in result.output
    assert "postgres_password" in result.output
    assert "session_secret" in result.output
    assert "hf_token" in result.output
    assert "super-secret-pg-pw" not in result.output
    assert "change-me" not in result.output
