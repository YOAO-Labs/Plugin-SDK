import pytest


@pytest.fixture(autouse=True)
def plugin_token_file(tmp_path, monkeypatch):
    token_file = tmp_path / "provider.token"
    token_file.write_text("a" * 32, encoding="ascii")
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(token_file))
