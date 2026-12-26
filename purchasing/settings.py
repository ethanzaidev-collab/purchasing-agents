"""Ports, files and secrets. Everything has a default, so a fresh clone runs without a .env file."""

from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from purchasing.identity import COORDINATOR, INVESTIGATOR, TOOLS

ROOT = Path(__file__).resolve().parent.parent
# "chatgpt" is a person's own ChatGPT plan; its model is chosen from what the account lists, see chatgpt_plan.py.
DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-6-luna", "chatgpt": "", "offline": "offline-rules"}


def read_env_file(path: Path) -> dict[str, str]:
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.strip().partition("=")
            if separator and not key.startswith("#"):
                values[key.strip()] = value.strip().strip("\"'")
    return values


@dataclass(frozen=True)
class Settings:
    data: Path
    host: str = "127.0.0.1"
    signin_port: int = 8330
    erp_port: int = 8331
    tools_port: int = 8332
    investigator_port: int = 8333
    coordinator_port: int = 8334
    today: date = field(default_factory=date.today)
    provider: str = "offline"
    model: str = "offline-rules"
    api_key: str = field(default="", repr=False)

    def url(self, port: int) -> str:
        return f"http://{self.host}:{port}"

    @classmethod
    def load(cls, env_file: Path = ROOT / ".env") -> Settings:
        env = {**read_env_file(env_file), **os.environ}
        keys = {"anthropic": env.get("ANTHROPIC_API_KEY", ""), "openai": env.get("OPENAI_API_KEY", "")}
        provider = env.get("LLM_PROVIDER") or next((p for p, key in keys.items() if key), "offline")
        if provider not in DEFAULT_MODELS:
            raise SystemExit(f"LLM_PROVIDER must be one of {', '.join(DEFAULT_MODELS)}, not {provider!r}")
        if provider not in ("offline", "chatgpt") and not keys[provider]:
            raise SystemExit(f"LLM_PROVIDER is {provider}, but {provider.upper()}_API_KEY is not set")
        base = int(env.get("PURCHASING_PORT", "8330"))
        return cls(
            data=Path(env.get("PURCHASING_DATA", str(ROOT / "var"))),
            signin_port=base,
            erp_port=base + 1,
            tools_port=base + 2,
            investigator_port=base + 3,
            coordinator_port=base + 4,
            today=date.fromisoformat(env["PURCHASING_TODAY"]) if env.get("PURCHASING_TODAY") else date.today(),
            provider=provider,
            model=env.get("LLM_MODEL") or DEFAULT_MODELS[provider],
            api_key=keys.get(provider, ""),
        )


@dataclass(frozen=True)
class Secrets:
    """Made up on the first start and kept in the data folder, readable by the owner only."""

    signing_key: Ed25519PrivateKey = field(repr=False)
    clients: dict[str, str] = field(repr=False)

    @classmethod
    def load(cls, folder: Path) -> Secrets:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "secrets.json"
        if not path.exists():
            key = Ed25519PrivateKey.generate()
            pem = key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
            )
            clients = {name: secrets.token_urlsafe(32) for name in (COORDINATOR, INVESTIGATOR, TOOLS)}
            handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump({"signing_key": pem.decode(), "clients": clients}, file)
        stored = json.loads(path.read_text(encoding="utf-8"))
        loaded = serialization.load_pem_private_key(stored["signing_key"].encode(), password=None)
        assert isinstance(loaded, Ed25519PrivateKey)
        return cls(loaded, stored["clients"])
