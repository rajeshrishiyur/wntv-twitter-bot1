"""Per-environment Kalshi credential management.

Stores credentials in ~/.kalshi/credentials.json with per-env API key IDs and
references to PEM files at ~/.kalshi/{env}_key.pem (mode 0600). The active
environment can be switched from the UI without touching .env.

Falls back transparently to .env variables when no UI-managed credentials are
present, so existing setups keep working.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

CREDENTIALS_DIR = Path.home() / ".kalshi"
CREDENTIALS_FILE = CREDENTIALS_DIR / "credentials.json"
VALID_ENVS = ("demo", "prod")


@dataclass
class EnvCredentials:
    """One environment's credentials."""

    env: str
    api_key_id: str
    private_key_path: str
    updated_at: float = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.api_key_id) and Path(self.private_key_path).expanduser().exists()

    @property
    def api_key_hint(self) -> str:
        if len(self.api_key_id) > 8:
            return f"{self.api_key_id[:4]}…{self.api_key_id[-4:]}"
        return "set" if self.api_key_id else ""


def _ensure_dir() -> None:
    CREDENTIALS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(CREDENTIALS_DIR, 0o700)
    except OSError:
        pass


def _load_raw() -> dict:
    if not CREDENTIALS_FILE.exists():
        return {"active_env": "", "credentials": {}}
    try:
        return json.loads(CREDENTIALS_FILE.read_text())
    except Exception as exc:
        logger.warning("Could not read %s: %s — starting fresh", CREDENTIALS_FILE, exc)
        return {"active_env": "", "credentials": {}}


def _save_raw(data: dict) -> None:
    _ensure_dir()
    CREDENTIALS_FILE.write_text(json.dumps(data, indent=2))
    try:
        os.chmod(CREDENTIALS_FILE, stat.S_IRUSR | stat.S_IWUSR)  # 0600
    except OSError:
        pass


def get(env: str) -> Optional[EnvCredentials]:
    """Return stored credentials for an env, or None if not set."""
    if env not in VALID_ENVS:
        return None
    raw = _load_raw()
    creds_dict = raw.get("credentials", {}).get(env)
    if not creds_dict:
        return None
    return EnvCredentials(
        env=env,
        api_key_id=creds_dict.get("api_key_id", ""),
        private_key_path=creds_dict.get("private_key_path", ""),
        updated_at=float(creds_dict.get("updated_at", 0)),
    )


def save(env: str, api_key_id: str, private_key_pem: str) -> EnvCredentials:
    """Save credentials for an env. Writes the PEM to a 0600 file in ~/.kalshi/.

    Raises ValueError on invalid input.
    """
    if env not in VALID_ENVS:
        raise ValueError(f"Invalid env '{env}'. Use {VALID_ENVS}")
    if not api_key_id or not api_key_id.strip():
        raise ValueError("api_key_id is required")
    if not private_key_pem or "BEGIN" not in private_key_pem:
        raise ValueError("private_key_pem must be a valid PEM-encoded private key")

    _ensure_dir()
    key_path = CREDENTIALS_DIR / f"{env}_key.pem"
    key_path.write_text(private_key_pem.strip() + "\n")
    try:
        os.chmod(key_path, stat.S_IRUSR | stat.S_IWUSR)  # 0600
    except OSError:
        pass

    raw = _load_raw()
    raw.setdefault("credentials", {})[env] = {
        "api_key_id": api_key_id.strip(),
        "private_key_path": str(key_path),
        "updated_at": time.time(),
    }
    if not raw.get("active_env"):
        raw["active_env"] = env  # first save becomes active
    _save_raw(raw)
    return EnvCredentials(
        env=env,
        api_key_id=api_key_id.strip(),
        private_key_path=str(key_path),
        updated_at=raw["credentials"][env]["updated_at"],
    )


def delete(env: str) -> bool:
    """Remove stored credentials for an env. Returns True if anything was removed."""
    if env not in VALID_ENVS:
        return False
    raw = _load_raw()
    creds = raw.get("credentials", {})
    if env not in creds:
        return False
    key_path = Path(creds[env].get("private_key_path", ""))
    if key_path.exists():
        try:
            key_path.unlink()
        except OSError as exc:
            logger.warning("Could not remove key file %s: %s", key_path, exc)
    creds.pop(env, None)
    # If we deleted the active env, fall back to whichever other env has credentials
    if raw.get("active_env") == env:
        remaining = [e for e in VALID_ENVS if e in creds]
        raw["active_env"] = remaining[0] if remaining else ""
    _save_raw(raw)
    return True


def get_active_env() -> str:
    """Return the currently-active env (from credentials.json or .env fallback)."""
    raw = _load_raw()
    active = raw.get("active_env", "")
    if active in VALID_ENVS:
        return active
    return os.getenv("KALSHI_ENV", "demo")


def set_active_env(env: str) -> str:
    """Set which env the bot should use for live connections."""
    if env not in VALID_ENVS:
        raise ValueError(f"Invalid env '{env}'. Use {VALID_ENVS}")
    raw = _load_raw()
    raw["active_env"] = env
    _save_raw(raw)
    return env


def resolve_credentials(env: Optional[str] = None) -> tuple[str, str, str]:
    """Resolve (env, api_key_id, private_key_path) for client construction.

    Resolution order:
    1. UI-managed credentials in ~/.kalshi/credentials.json for the requested env
    2. .env variables (legacy / fallback) — KALSHI_API_KEY, KALSHI_PRIVATE_KEY_PATH, KALSHI_ENV
    """
    target_env = env or get_active_env()
    stored = get(target_env)
    if stored and stored.configured:
        return (target_env, stored.api_key_id, stored.private_key_path)
    # Fallback to .env
    return (
        os.getenv("KALSHI_ENV") or target_env,
        os.getenv("KALSHI_API_KEY", ""),
        os.getenv("KALSHI_PRIVATE_KEY_PATH", ""),
    )


def status_payload() -> dict:
    """Snapshot of credentials status for the UI (no secrets exposed)."""
    raw = _load_raw()
    active = get_active_env()
    out: dict = {
        "active_env": active,
        "envs": {},
    }
    for env in VALID_ENVS:
        stored = get(env)
        # Fall back to .env if this env matches KALSHI_ENV and no stored creds
        if stored is None:
            env_key = os.getenv("KALSHI_API_KEY", "") if env == os.getenv("KALSHI_ENV", "") else ""
            env_key_path = (
                os.getenv("KALSHI_PRIVATE_KEY_PATH", "")
                if env == os.getenv("KALSHI_ENV", "") else ""
            )
            out["envs"][env] = {
                "configured": bool(env_key) and bool(env_key_path)
                                and Path(env_key_path).expanduser().exists(),
                "api_key_hint": (
                    f"{env_key[:4]}…{env_key[-4:]}" if len(env_key) > 8
                    else ("set" if env_key else "")
                ),
                "private_key_present": bool(env_key_path)
                                       and Path(env_key_path).expanduser().exists()
                                       if env_key_path else False,
                "source": ".env" if env_key else None,
                "updated_at": None,
            }
        else:
            out["envs"][env] = {
                "configured": stored.configured,
                "api_key_hint": stored.api_key_hint,
                "private_key_present": Path(stored.private_key_path).expanduser().exists(),
                "source": "ui",
                "updated_at": stored.updated_at,
            }
    return out
