"""load_env_files(): .env loading for label-image-agent (needs the agent extra)."""

import pytest

agent = pytest.importorskip("label_image_mcp.agent")


def test_env_file_fills_missing_but_never_overrides(tmp_path, monkeypatch):
    env = tmp_path / "custom.env"
    env.write_text("LABEL_TEST_A=from-file\nLABEL_TEST_B=from-file\n")
    monkeypatch.setenv("LABEL_ENV_FILE", str(env))
    monkeypatch.setenv("LABEL_TEST_B", "exported")
    monkeypatch.delenv("LABEL_TEST_A", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent, "SOURCE_ENV_FILE", tmp_path / "missing.env")

    assert agent.load_env_files() == [env.resolve()]
    import os

    assert os.environ["LABEL_TEST_A"] == "from-file"
    assert os.environ["LABEL_TEST_B"] == "exported"  # exported values win


def test_current_directory_env_is_read(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("LABEL_TEST_C=cwd\n")
    monkeypatch.delenv("LABEL_ENV_FILE", raising=False)
    monkeypatch.delenv("LABEL_TEST_C", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(agent, "SOURCE_ENV_FILE", tmp_path / "missing.env")

    assert agent.load_env_files() == [(tmp_path / ".env").resolve()]
    import os

    assert os.environ["LABEL_TEST_C"] == "cwd"
