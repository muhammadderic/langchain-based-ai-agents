"""Central configuration and deterministic token-budget scaling rules."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from urllib.parse import quote

# Project root and default directory for local .db / .sqlite files
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_DATA_DIR: Path = PROJECT_ROOT / "data"

# Free-tier Groq model identifier specified for the investigator agent
DEFAULT_GROQ_MODEL: str = "openai/gpt-oss-20b"

# Default fallback when a caller does not specify a tier
DEFAULT_BUDGET_TIER_LABEL: str = "10K"


class BudgetTier(StrEnum):
    """Supported user-selectable token budget tiers."""

    TIER_1K = "1K"
    TIER_5K = "5K"
    TIER_10K = "10K"
    TIER_50K = "50K"
    TIER_100K = "100K"


@dataclass(frozen=True)
class BudgetPolicy:
    """Deterministic scaling constraints for a given token budget tier."""

    tier: BudgetTier
    token_budget: int
    max_output_tokens: int
    max_tool_output_chars: int
    max_steps: int


# Deterministic scaling rules across 1K-100K budgets:
# - token_budget: hard cumulative prompt + completion token ceiling
# - max_output_tokens: per-LLM-call completion cap so small budgets aren't burned at once
# - max_tool_output_chars: character cap for SQL results before feeding back to the model
# - max_steps: upper bound on agent loop iterations to prevent runaway loops
BUDGET_POLICIES: dict[BudgetTier, BudgetPolicy] = {
    BudgetTier.TIER_1K: BudgetPolicy(
        tier=BudgetTier.TIER_1K,
        token_budget=1_000,
        max_output_tokens=200,
        max_tool_output_chars=600,
        max_steps=3,
    ),
    BudgetTier.TIER_5K: BudgetPolicy(
        tier=BudgetTier.TIER_5K,
        token_budget=5_000,
        max_output_tokens=400,
        max_tool_output_chars=1_500,
        max_steps=6,
    ),
    BudgetTier.TIER_10K: BudgetPolicy(
        tier=BudgetTier.TIER_10K,
        token_budget=10_000,
        max_output_tokens=600,
        max_tool_output_chars=3_000,
        max_steps=10,
    ),
    BudgetTier.TIER_50K: BudgetPolicy(
        tier=BudgetTier.TIER_50K,
        token_budget=50_000,
        max_output_tokens=1_200,
        max_tool_output_chars=8_000,
        max_steps=18,
    ),
    BudgetTier.TIER_100K: BudgetPolicy(
        tier=BudgetTier.TIER_100K,
        token_budget=100_000,
        max_output_tokens=2_000,
        max_tool_output_chars=16_000,
        max_steps=30,
    ),
}


def get_budget_labels() -> list[str]:
    """Return ordered tier labels suitable for UI selection controls."""
    return [policy.tier.value for policy in BUDGET_POLICIES.values()]


def parse_budget_tier(tier_or_label: BudgetTier | str) -> BudgetTier:
    """Normalize a BudgetTier or string label (e.g., '10k' or '10K') into BudgetTier."""
    if isinstance(tier_or_label, BudgetTier):
        return tier_or_label

    normalized = tier_or_label.strip().upper()
    try:
        return BudgetTier(normalized)
    except ValueError as exc:
        valid = ", ".join(get_budget_labels())
        raise ValueError(
            f"Unsupported budget tier '{tier_or_label}'. Expected one of: {valid}"
        ) from exc


def get_budget_policy(tier_or_label: BudgetTier | str) -> BudgetPolicy:
    """Look up the deterministic BudgetPolicy for a tier label or BudgetTier enum."""
    tier = parse_budget_tier(tier_or_label)
    return BUDGET_POLICIES[tier]


def build_readonly_sqlite_uri(db_path: str | Path) -> str:
    """Build a read-only SQLite URI ('file:...?mode=ro') for safe inspection/queries.

    Intended to be used with `sqlite3.connect(uri, uri=True)`.
    """
    resolved_path = Path(db_path).expanduser().resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"SQLite database file not found: {resolved_path}")
    if not resolved_path.is_file():
        raise ValueError(f"SQLite path is not a file: {resolved_path}")

    # Convert to POSIX path format for URI compliance on Windows and POSIX,
    # and percent-encode special characters such as spaces, '#', or '?'.
    encoded_path = quote(resolved_path.as_posix(), safe="/:")
    if encoded_path.startswith("/"):
        return f"file://{encoded_path}?mode=ro"
    return f"file:///{encoded_path}?mode=ro"