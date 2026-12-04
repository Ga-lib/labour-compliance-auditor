"""Central configuration, read from environment variables or a local .env file.

Agents fail in expensive ways (runaway loops, token blow-ups), so every limit that
bounds a run lives here and is validated: steps, tokens, wall-clock time, parallelism.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLMs (Groq free tier). Planner/writer and sub-agents use different models, so
    # each draws on its own per-model token quota.
    groq_api_key: SecretStr | None = None
    planner_model: str = "openai/gpt-oss-120b"
    worker_model: str = "openai/gpt-oss-20b"
    reasoning_effort: Literal["low", "medium", "high"] = "low"
    groq_tpm_limit: int = Field(default=7500, ge=1000)  # free tier: 8K tokens/min/model

    # Run budgets: hard stops that make a long-horizon run safe to leave unattended
    max_parallel_workers: int = Field(default=3, ge=1, le=16)
    max_steps_per_worker: int = Field(default=6, ge=1, le=30)
    max_total_tokens: int = Field(default=150_000, ge=1_000)
    max_run_seconds: int = Field(default=1800, ge=10)

    # Minimum research: decisive verdicts need a full get_section read of a cited section.
    # Measured cost: ~2.4x tokens per clause (5.9K vs 2.5K) with no accuracy change on the
    # current evaluation set; kept on because a truncated snippet can hide an exception.
    require_full_read: bool = True

    # State and observability
    runs_dir: Path = Path("runs")  # SQLite checkpoints + trace files per run
    # Optional OTLP endpoint, e.g. http://localhost:6006/v1/traces for Arize Phoenix
    otlp_endpoint: str | None = None

    def require_groq_key(self) -> str:
        """Return the API key or fail clearly (only called when an LLM is used)."""
        if self.groq_api_key is None or not self.groq_api_key.get_secret_value():
            raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add it.")
        return self.groq_api_key.get_secret_value()


@lru_cache
def get_settings() -> Settings:
    return Settings()
