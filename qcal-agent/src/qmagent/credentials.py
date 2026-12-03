"""Read credentials at the local config boundary; never serialize them in Settings."""

from __future__ import annotations

import os
from pathlib import Path

from .storage import read_json


def read_local_config(home: Path) -> tuple[dict, str | None]:
    path = home / "config.json"
    if not path.exists():
        return {}, None
    values = read_json(path)
    if not isinstance(values, dict):
        raise ValueError("Local config must be a JSON object")
    secret = values.pop("api_key", None)
    if secret is not None:
        if not isinstance(secret, str) or not secret.strip() or any(ord(char) < 32 for char in secret):
            raise ValueError("api_key must be a non-empty string without control characters")
        if os.name == 'nt':
            raise ValueError('On Windows, provide the API key through the configured environment variable; POSIX chmod does not validate Windows ACLs')
        if path.stat().st_mode & 0o077:
            raise ValueError(f"Config containing api_key must be private; run chmod 600 '{path}'")
    return values, secret


def resolve_api_key(settings, config_home: Path | None = None) -> str | None:
    """Environment overrides the key stored for the same endpoint in local config."""
    if settings.api_key_env:
        secret = os.environ.get(settings.api_key_env)
        if secret:
            return secret
    from .settings import app_home
    values, secret = read_local_config(app_home(config_home))
    same_endpoint = str(values.get("base_url", "")).rstrip("/") == str(settings.base_url).rstrip("/")
    same_provider = values.get("api_provider", "openai") == settings.api_provider
    if secret and same_endpoint and same_provider:
        return secret
    if os.name == 'nt' and settings.base_url:
        from .windows_credentials import load_api_key
        return load_api_key(settings, app_home(config_home))
    return None
