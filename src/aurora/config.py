"""Application settings, loaded from environment variables and an optional .env file."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    """All runtime configuration. Every field maps to an ``AURORA_*`` env var
    (except the Anthropic key, which uses the SDK's standard ``ANTHROPIC_API_KEY``)."""

    model_config = SettingsConfigDict(
        env_prefix="AURORA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # ---- LLM -------------------------------------------------------------
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("ANTHROPIC_API_KEY", "AURORA_ANTHROPIC_API_KEY")
    )
    # openai = any OpenAI-compatible chat-completions endpoint (OpenAI, Groq, Gemini, OpenRouter, ...)
    llm_backend: Literal["openai", "anthropic", "demo"] = "openai"
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("AURORA_OPENAI_API_KEY", "OPENAI_API_KEY", "openai_api_key")
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("AURORA_OPENAI_BASE_URL", "OPENAI_BASE_URL", "openai_base_url"),
    )
    openai_model: str = Field(
        default="gpt-4o-mini",
        validation_alias=AliasChoices("AURORA_OPENAI_MODEL", "OPENAI_MODEL", "openai_model"),
    )
    openai_max_tokens: int = Field(default=4096, ge=64, le=128000)
    openai_history_token_budget: int = Field(default=24_000, ge=1_000)
    model: str = "claude-fable-5-1"
    effort: Effort = "medium"
    title_effort: Effort = "low"
    max_tokens: int = Field(default=32000, ge=1024, le=128000)
    title_max_tokens: int = Field(default=2048, ge=256, le=16000)
    summary_max_tokens: int = Field(default=8000, ge=1024, le=16000)
    request_timeout_s: float = Field(default=600.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)
    enable_fallbacks: bool = True
    fallback_beta: str = "server-side-fallback-2026-07-01"
    enable_prompt_caching: bool = True
    enable_tools: bool = True
    max_tool_rounds: int = Field(default=6, ge=1, le=20)
    tool_timeout_s: float = Field(default=10.0, gt=0)

    # ---- Context window management (client-side "simple compaction") -----
    compact_threshold_tokens: int = Field(default=150_000, ge=1_000)
    compact_tail_chars: int = Field(default=12_000, ge=1_000)

    # ---- Content ---------------------------------------------------------
    persona_path: Path = PROJECT_ROOT / "config" / "persona.yaml"
    knowledge_base_path: Path = PROJECT_ROOT / "config" / "knowledge_base.json"

    # ---- Storage ---------------------------------------------------------
    database_path: Path = PROJECT_ROOT / "data" / "aurora.db"

    # ---- HTTP / safety ---------------------------------------------------
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    max_input_chars: int = Field(default=8000, ge=1, le=100_000)
    max_body_bytes: int = Field(default=64 * 1024, ge=1024)
    rate_limit_enabled: bool = True
    rate_limit_ip_per_minute: int = Field(default=30, ge=1)
    rate_limit_session_per_minute: int = Field(default=10, ge=1)
    rate_limit_api_per_minute: int = Field(default=240, ge=1)
    api_keys: str = ""  # comma-separated; empty = auth disabled
    cors_origins: str = ""  # comma-separated; empty = same-origin only
    trust_proxy_headers: bool = False
    metrics_public: bool = False  # if False and api_keys set, /metrics needs a key

    # ---- Logging ---------------------------------------------------------
    log_level: str = "INFO"
    log_json: bool = True

    @field_validator("log_level")
    @classmethod
    def _upper(cls, v: str) -> str:
        v = v.upper()
        if v not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("invalid log level")
        return v

    @model_validator(mode="after")
    def _effective_model(self) -> "Settings":
        # On the OpenAI-compatible backend ``model`` reports the model actually used.
        if self.llm_backend == "openai":
            self.model = self.openai_model
        return self

    @property
    def api_key_list(self) -> list[str]:
        return [k.strip() for k in self.api_keys.split(",") if k.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def llm_configured(self) -> bool:
        if self.llm_backend == "demo":
            return True
        if self.llm_backend == "openai":
            return bool(self.openai_api_key and self.openai_api_key.get_secret_value().strip())
        if self.anthropic_api_key and self.anthropic_api_key.get_secret_value():
            return True
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


    @property
    def missing_key_name(self) -> str:
        return "OPENAI_API_KEY or AURORA_OPENAI_API_KEY" if self.llm_backend == "openai" else "ANTHROPIC_API_KEY"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
