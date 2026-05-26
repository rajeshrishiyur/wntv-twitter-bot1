"""RSA-PSS signing for Kalshi API authentication."""

from __future__ import annotations

import base64
import time
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding


def load_private_key(path: str | Path):
    key_path = Path(path).expanduser()
    pem = key_path.read_bytes()
    return serialization.load_pem_private_key(pem, password=None)


def sign_request(private_key, timestamp_ms: str, method: str, path: str) -> str:
    """Sign timestamp + method + path (no query string)."""
    sign_path = path.split("?")[0]
    message = f"{timestamp_ms}{method.upper()}{sign_path}".encode("utf-8")
    signature = private_key.sign(
        message,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )
    return base64.b64encode(signature).decode("utf-8")


def auth_headers(api_key_id: str, private_key, method: str, path: str) -> dict[str, str]:
    timestamp_ms = str(int(time.time() * 1000))
    signature = sign_request(private_key, timestamp_ms, method, path)
    return {
        "Content-Type": "application/json",
        "KALSHI-ACCESS-KEY": api_key_id,
        "KALSHI-ACCESS-TIMESTAMP": timestamp_ms,
        "KALSHI-ACCESS-SIGNATURE": signature,
    }
