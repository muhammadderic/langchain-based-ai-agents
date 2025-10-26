"""Central configuration for model selection, token budget tiers, paths, and limits."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve project root (<repo_root>/src/config.py -> <repo_root>) and load .env if present.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# Model & persistence defaults
DEFAULT_MODEL_ID: str = "openai/gpt-oss-20b"
DATA_DIR: Path = PROJECT_ROOT / "data"
DB_PATH: Path = DATA_DIR / "arxiv_explorer.db"

# arXiv search bounds (read-only tool defaults & safety caps)
DEFAULT_ARXIV_MAX_RESULTS: int = 5
MAX_ARXIV_MAX_RESULTS: int = 10
MIN_ARXIV_MAX_RESULTS: int = 1
ARXIV_REQUEST_TIMEOUT_SECONDS: float = 15.0

# Token budget reservation & stop thresholds
BUDGET_SAFETY_MARGIN_TOKENS: int = 128
MIN_COMPLETION_TOKENS: int = 128


@dataclass(frozen=True)
class BudgetTierConfig:
    """Budget and loop guardrails associated with a selectable token tier."""

    label: str
    budget_tokens: int
    max_tokens: int
    max_abstract_chars: int
    max_iterations: int
    max_history_messages: int


TOKEN_BUDGET_TIERS: dict[str, BudgetTierConfig] = {
    "1K": BudgetTierConfig(
        label="1K",
        budget_tokens=1_000,
        max_tokens=300,
        max_abstract_chars=350,
        max_iterations=2,
        max_history_messages=4,
    ),
    "5K": BudgetTierConfig(
        label="5K",
        budget_tokens=5_000,
        max_tokens=800,
        max_abstract_chars=700,
        max_iterations=4,
        max_history_messages=8,
    ),
    "10K": BudgetTierConfig(
        label="10K",
        budget_tokens=10_000,
        max_tokens=1_200,
        max_abstract_chars=1_000,
        max_iterations=6,
        max_history_messages=12,
    ),
    "50K": BudgetTierConfig(
        label="50K",
        budget_tokens=50_000,
        max_tokens=2_048,
        max_abstract_chars=1_600,
        max_iterations=10,
        max_history_messages=20,
    ),
    "100K": BudgetTierConfig(
        label="100K",
        budget_tokens=100_000,
        max_tokens=4_096,
        max_abstract_chars=2_400,
        max_iterations=14,
        max_history_messages=30,
    ),
}

DEFAULT_BUDGET_TIER: str = "10K"


def get_tier_config(tier: str | None) -> BudgetTierConfig:
    """Return the configuration for a budget tier, falling back to DEFAULT_BUDGET_TIER."""
    if not tier:
        return TOKEN_BUDGET_TIERS[DEFAULT_BUDGET_TIER]
    normalized = tier.strip().upper()
    return TOKEN_BUDGET_TIERS.get(normalized, TOKEN_BUDGET_TIERS[DEFAULT_BUDGET_TIER])


def get_groq_api_key(*, strict: bool = False) -> str | None:
    """Read GROQ_API_KEY from the environment without hardcoding secrets."""
    raw_value = os.getenv("GROQ_API_KEY", "").strip()
    is_placeholder = not raw_value or raw_value == "your_groq_api_key_here"
    if is_placeholder:
        if strict:
            raise ValueError(
                "GROQ_API_KEY is not set. Add your Groq API key to .env before running the agent."
            )
        return None
    return raw_value