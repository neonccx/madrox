"""Serializable Agent configuration.

Secrets are never stored here.  ``api_key_env`` contains only the name of the
environment variable that the API client should read at runtime.
"""

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
import math
import os
import re
from urllib.parse import urlsplit


REASONING_EFFORTS = ("default", "low", "medium", "high")


@dataclass(frozen=True)
class Settings:
    policy: str = "reference"
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = "QCAL_MODEL_API_KEY"
    api_provider: str = "openai"
    token_limit_parameter: str = "max_completion_tokens"
    decision_format: str = "tool_calls"
    reasoning_effort: str = "default"
    max_new_tokens: int = 1024
    chat_max_new_tokens: int = 2048
    request_timeout: float = 180.0
    http_transport: str = "httpx"
    seed: int = 20260903
    noise_scale: float = 1.0
    backend: str = "auto"
    simulation_profile: str = "nominal"
    max_steps: int = 30
    max_tool_calls: int = 8

    @classmethod
    def from_dict(cls, value: dict):
        if not isinstance(value, dict) or set(value) - {item.name for item in fields(cls)}:
            raise ValueError("Unknown settings keys; api_key is allowed only in the local config file")
        values = dict(value)
        if isinstance(values.get('api_provider'),str):
            values['api_provider']=values['api_provider'].lower()
        # Existing sessions used the name ``rule``.  Preserve those audit files
        # while using the clearer name for every newly saved configuration.
        if values.get("policy") == "rule":
            values["policy"] = "reference"
        result = cls(**values)
        if result.backend not in ("auto", "hardware", "physical") or result.simulation_profile not in ("nominal", "drift", "quasistatic", "ambiguous", "flux_edge", "low_xeb"):
            raise ValueError("Invalid backend/profile")
        if result.policy not in ("reference", "api"):
            raise ValueError("Invalid policy")
        if result.http_transport not in {"httpx", "curl"}:
            raise ValueError("http_transport must be httpx or curl")
        for key, low, high in (("max_new_tokens", 1, 8192),
                               ("chat_max_new_tokens", 1, 4096),
                               ("max_steps", 1, 1000), ("max_tool_calls", 1, 100), ("seed", 0, 2**63 - 1)):
            value = getattr(result, key)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{key} must be an integer in [{low}, {high}]")
        for key, low, high in (("noise_scale", 0, 100), ("request_timeout", 1, 3600)):
            value = getattr(result, key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"Invalid {key}")
        if result.reasoning_effort not in REASONING_EFFORTS:
            raise ValueError("reasoning_effort must be default, low, medium, or high")
        if result.reasoning_effort != "default" and not result.can_set_reasoning_effort:
            raise ValueError("当前模型接口仅支持默认思考强度")
        if result.policy == "api":
            cls._validate_api(result)
        if result.policy == "reference" and (result.model or result.base_url):
            raise ValueError("Reference mode cannot silently ignore model options")
        return result

    @staticmethod
    def _validate_api(result):
        if result.decision_format not in {"tool_calls", "json"}:
            raise ValueError("decision_format must be tool_calls or json")
        if result.api_provider == "anthropic" and result.decision_format == "json":
            raise ValueError("Native Anthropic uses tool_calls; json mode is for OpenAI-style endpoints")
        if result.api_provider not in {"openai", "anthropic", "sub2api"}:
            raise ValueError("api_provider must be openai, anthropic or sub2api")
        if result.token_limit_parameter not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("Invalid token_limit_parameter")
        if not isinstance(result.model, str) or not result.model.strip() or any(ord(char) < 32 for char in result.model):
            raise ValueError("API policy requires a non-empty model identifier")
        if not isinstance(result.base_url, str):
            raise ValueError("API policy requires --base-url, for example http://127.0.0.1:8000/v1")
        parsed = urlsplit(result.base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("base_url must be an HTTP(S) URL without credentials, query, or fragment")
        if result.api_key_env is not None and (
            not isinstance(result.api_key_env, str)
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}", result.api_key_env)
        ):
            raise ValueError("api_key_env must be a valid environment-variable name or null")

    @property
    def can_set_reasoning_effort(self):
        return self.policy == "api" and self.api_provider in {"openai", "sub2api"}

    def to_dict(self):
        return asdict(self)


def app_home(value=None) -> Path:
    return Path(value or os.environ.get("QM_AGENT_HOME") or Path.home() / ".local/share/qm-agent").expanduser().resolve()


def load_settings(home: Path) -> Settings:
    from .credentials import read_local_config
    values, _secret = read_local_config(home)
    return Settings.from_dict(values)


def save_settings(home: Path, settings: Settings):
    from .storage import atomic_json
    from .credentials import read_local_config
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    previous, secret = read_local_config(home)
    values = settings.to_dict()
    if secret and previous.get("base_url", "").rstrip("/") == str(settings.base_url).rstrip("/") and previous.get("api_provider", "openai") == settings.api_provider:
        values["api_key"] = secret
    atomic_json(home / "config.json", values, replace=True)


def set_reasoning_effort(home: Path, value: str) -> Settings:
    settings = replace(load_settings(home), reasoning_effort=value)
    settings = Settings.from_dict(settings.to_dict())
    save_settings(home, settings)
    return settings
