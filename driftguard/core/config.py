"""Centralized configuration for DriftGuard using pydantic-settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings sourced from environment or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="DRIFTGUARD_",
        case_sensitive=False,
        extra="ignore",
    )

    nvidia_api_key: str = Field(default="", description="NVIDIA NIM API key")
    nvidia_base_url: str = Field(
        default="https://integrate.api.nvidia.com/v1",
        description="NVIDIA NIM base URL",
    )

    default_model: str = Field(
        default="meta/llama-3.1-70b-instruct",
        description="Primary reasoning model on NVIDIA NIM",
    )
    fast_model: str = Field(
        default="meta/llama-3.1-8b-instruct",
        description="Fast model for low-latency monitoring probes",
    )
    monitor_model: str = Field(
        default="meta/llama-3.1-8b-instruct",
        description="Model used for self-monitoring probes",
    )
    critic_model: str = Field(
        default="meta/llama-3.1-70b-instruct",
        description="Strong model used for drift critique",
    )

    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    max_tokens: int = Field(default=2048, ge=64, le=8192)

    max_correction_loops: int = Field(default=3, ge=1, le=10)
    drift_threshold: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Drift score above which correction is triggered",
    )
    enable_activation_probes: bool = Field(default=True)
    enable_steering: bool = Field(default=True)

    log_level: Literal["TRACE", "DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    cache_dir: Path = Field(default=Path("./.cache"))

    dashboard_host: str = Field(default="127.0.0.1")
    dashboard_port: int = Field(default=8765, ge=1, le=65535)

    request_timeout: float = Field(default=60.0, gt=0.0)
    max_retries: int = Field(default=3, ge=0, le=10)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings singleton."""
    settings = Settings()
    settings.cache_dir.mkdir(parents=True, exist_ok=True)
    return settings
