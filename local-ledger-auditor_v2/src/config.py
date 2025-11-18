"""Centralized configuration for the Personal Finance Analysis Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root and load local .env if present without overriding explicit env vars.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

DEFAULT_GROQ_MODEL: str = "openai/gpt-oss-20b"

# Ordered cumulative token budget tiers and their numeric token equivalents.
TOKEN_BUDGET_TIERS: dict[str, int] = {
    "1K": 1_000,
    "5K": 5_000,
    "10K": 10_000,
    "50K": 50_000,
    "100K": 100_000,
}
TOKEN_BUDGET_OPTIONS: tuple[str, ...] = tuple(TOKEN_BUDGET_TIERS.keys())
DEFAULT_BUDGET_TIER: str = "10K"

SUPPORTED_UPLOAD_EXTENSIONS: tuple[str, ...] = (".csv", ".sqlite", ".sqlite3", ".db")
CANONICAL_LEDGER_TABLE: str = "transactions"


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime settings loaded from environment variables."""

    groq_api_key: str | None
    groq_model: str = DEFAULT_GROQ_MODEL
    default_budget_tier: str = DEFAULT_BUDGET_TIER
    log_level: str = "INFO"
    max_upload_bytes: int = 25 * 1024 * 1024
    project_root: Path = PROJECT_ROOT

    @property
    def has_groq_api_key(self) -> bool:
        """Return True when a non-empty Groq API key is configured."""
        return bool(self.groq_api_key and self.groq_api_key.strip())

    def budget_tokens(self, tier: str | None = None) -> int:
        """Return the numeric token cap for a valid budget tier."""
        selected = (tier or self.default_budget_tier).upper()
        if selected not in TOKEN_BUDGET_TIERS:
            raise ValueError(
                f"Unsupported token budget tier '{tier}'. "
                f"Expected one of: {', '.join(TOKEN_BUDGET_OPTIONS)}."
            )
        return TOKEN_BUDGET_TIERS[selected]


def load_config() -> AppConfig:
    """Read and validate environment settings into an AppConfig instance."""
    raw_tier = os.getenv("DEFAULT_TOKEN_BUDGET", DEFAULT_BUDGET_TIER).strip().upper()
    resolved_tier = raw_tier if raw_tier in TOKEN_BUDGET_TIERS else DEFAULT_BUDGET_TIER

    raw_max_mb = os.getenv("MAX_UPLOAD_MB", "25").strip()
    try:
        max_mb = max(1, int(raw_max_mb))
    except ValueError:
        max_mb = 25

    raw_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    resolved_level = raw_level if raw_level in valid_levels else "INFO"

    api_key = os.getenv("GROQ_API_KEY")
    if api_key is not None:
        api_key = api_key.strip() or None

    model_name = os.getenv("GROQ_MODEL_NAME", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL

    return AppConfig(
        groq_api_key=api_key,
        groq_model=model_name,
        default_budget_tier=resolved_tier,
        log_level=resolved_level,
        max_upload_bytes=max_mb * 1024 * 1024,
        project_root=PROJECT_ROOT,
    )