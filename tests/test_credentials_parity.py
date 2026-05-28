from src.dashboard import bot_manager
import main
from src.kalshi import credentials as creds_mod


def test_cli_build_client_uses_resolver(monkeypatch):
    class StubClient:
        def __init__(self, api_key_id, private_key_path, env):
            self.api_key_id = api_key_id
            self.private_key_path = private_key_path
            self.env = env

    monkeypatch.setattr(main, "KalshiClient", StubClient)
    monkeypatch.setattr(creds_mod, "resolve_credentials", lambda env=None: ("prod", "KEY123", "/tmp/key.pem"))
    cfg = {"kalshi": {"env": "demo"}}
    client = main.build_client(cfg)
    assert client.env == "prod"
    assert client.api_key_id == "KEY123"


def test_dashboard_connection_status_exposes_source():
    payload = bot_manager.connection_status({"kalshi": {"env": "demo"}})
    assert "credential_source" in payload
    assert "env_mismatch" in payload
