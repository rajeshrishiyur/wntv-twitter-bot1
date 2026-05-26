"""Tests for the UI-managed credentials manager."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest


def _patch_creds_dir(monkeypatch, tmp_path: Path):
    """Redirect the credentials module to a temp directory."""
    from src.kalshi import credentials as creds_mod

    new_dir = tmp_path / ".kalshi"
    new_file = new_dir / "credentials.json"
    monkeypatch.setattr(creds_mod, "CREDENTIALS_DIR", new_dir)
    monkeypatch.setattr(creds_mod, "CREDENTIALS_FILE", new_file)
    return creds_mod


# Dummy valid-looking PEM (not a real key — only used for input validation)
DUMMY_PEM = """-----BEGIN PRIVATE KEY-----
MIIBVAIBADANBgkqhkiG9w0BAQEFAASCAT4wggE6AgEAAkEAxxxFAKEFAKEFAKEF
-----END PRIVATE KEY-----"""


def test_save_creates_file_and_pem(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    creds = creds_mod.save("demo", "test-key-id-123", DUMMY_PEM)
    assert creds.env == "demo"
    assert creds.api_key_id == "test-key-id-123"
    assert Path(creds.private_key_path).exists()
    assert Path(creds.private_key_path).read_text().strip().startswith("-----BEGIN")


def test_save_rejects_invalid_env(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    with pytest.raises(ValueError):
        creds_mod.save("staging", "k", DUMMY_PEM)


def test_save_rejects_empty_key(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    with pytest.raises(ValueError):
        creds_mod.save("demo", "", DUMMY_PEM)


def test_save_rejects_invalid_pem(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    with pytest.raises(ValueError):
        creds_mod.save("demo", "k", "not a pem")


def test_get_returns_saved_creds(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    creds_mod.save("demo", "demo-key", DUMMY_PEM)
    stored = creds_mod.get("demo")
    assert stored is not None
    assert stored.api_key_id == "demo-key"
    assert stored.configured


def test_get_returns_none_when_not_set(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    assert creds_mod.get("prod") is None


def test_delete_removes_file_and_entry(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    creds = creds_mod.save("demo", "k", DUMMY_PEM)
    pem_path = Path(creds.private_key_path)
    assert pem_path.exists()
    assert creds_mod.delete("demo")
    assert not pem_path.exists()
    assert creds_mod.get("demo") is None


def test_active_env_defaults_to_first_saved(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    creds_mod.save("prod", "prod-key", DUMMY_PEM)
    assert creds_mod.get_active_env() == "prod"


def test_active_env_switches(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    creds_mod.save("demo", "demo-k", DUMMY_PEM)
    creds_mod.save("prod", "prod-k", DUMMY_PEM)
    creds_mod.set_active_env("prod")
    assert creds_mod.get_active_env() == "prod"
    creds_mod.set_active_env("demo")
    assert creds_mod.get_active_env() == "demo"


def test_delete_active_env_falls_back(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    creds_mod.save("demo", "demo-k", DUMMY_PEM)
    creds_mod.save("prod", "prod-k", DUMMY_PEM)
    creds_mod.set_active_env("prod")
    creds_mod.delete("prod")
    # Should fall back to remaining env (demo)
    assert creds_mod.get_active_env() == "demo"


def test_resolve_credentials_prefers_ui_over_env(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    creds_mod.save("demo", "ui-key", DUMMY_PEM)
    monkeypatch.setenv("KALSHI_API_KEY", "env-key")
    monkeypatch.setenv("KALSHI_PRIVATE_KEY_PATH", "/tmp/nonexistent")
    env, api_key, key_path = creds_mod.resolve_credentials("demo")
    assert env == "demo"
    assert api_key == "ui-key", "UI-managed credentials must take precedence"


def test_resolve_credentials_falls_back_to_env(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    monkeypatch.setenv("KALSHI_API_KEY", "env-key")
    monkeypatch.setenv("KALSHI_PRIVATE_KEY_PATH", "/tmp/somekey.pem")
    monkeypatch.setenv("KALSHI_ENV", "demo")
    env, api_key, key_path = creds_mod.resolve_credentials("demo")
    assert api_key == "env-key", "should fall back to .env when no UI creds"


def test_status_payload_includes_both_envs(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    creds_mod.save("demo", "demo-key-12345", DUMMY_PEM)
    payload = creds_mod.status_payload()
    assert "demo" in payload["envs"]
    assert "prod" in payload["envs"]
    assert payload["envs"]["demo"]["configured"] is True
    assert payload["envs"]["prod"]["configured"] is False
    # No secrets in response
    serialized = json.dumps(payload)
    assert "demo-key-12345" not in serialized, "full key must never appear in status payload"


def test_pem_file_is_chmod_0600(monkeypatch, tmp_path):
    creds_mod = _patch_creds_dir(monkeypatch, tmp_path)
    creds = creds_mod.save("demo", "k", DUMMY_PEM)
    pem_path = Path(creds.private_key_path)
    mode = pem_path.stat().st_mode & 0o777
    assert mode == 0o600, f"PEM file must be 0600, got {oct(mode)}"
