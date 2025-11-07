"""
Centralized application configuration for the Personal Finance Analysis Agent.

Responsibilities (and only these):
- Load environment variables from .env (local, never committed).
- Expose the Groq model name and API key.
- Define the supported cumulative token-budget tiers and their enforcement values.
- Hold small, stable application constants.

This module intentionally contains NO business logic (no DuckDB, no LangChain
agent setup, no Streamlit). Those belong to their own modules in later steps.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Load variables from a local .env file into the process environment.
# override=False means real OS-level env vars (e.g. set in CI or the shell)
# always win over .env — useful for deployment environments later.
load_dotenv(override=False)


# --------------------------------------------------------------------------
# Groq / model configuration
# --------------------------------------------------------------------------

GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    # Fail fast and clearly, at import time, rather than letting a confusing
    # auth error surface later from inside langchain-groq during Step 8.
    raise RuntimeError(
        "GROQ_API_KEY is not set. Copy .env.example to .env and add your "
        "Groq API key before running the application."
    )

# The single model this project is built around. Not user-configurable via
# the UI (per project scope) — but overridable via env var for local testing
# (e.g. swapping to a different Groq-hosted model during development).
MODEL_NAME: str = os.getenv("PERSONAL_FINANCE_AGENT_MODEL", "openai/gpt-oss-20b")

# Sampling temperature for the agent's reasoning/tool-selection calls.
# Low value favors deterministic, repeatable financial analysis over
# creative variation — appropriate for a tool-calling financial agent.
MODEL_TEMPERATURE: float = 0.1


# --------------------------------------------------------------------------
# Token budget tiers
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class TokenBudgetTier:
    """
    One selectable token-budget option shown in the Streamlit sidebar.

    Two numbers are tracked deliberately, because they are enforced at two
    different points in the system (Step 7 / Step 9):

    - total_token_budget: the CUMULATIVE cap across the whole agent run
      (prompt + completion tokens, summed across every loop iteration).
      This is the number the budgeting.tracker module checks before
      allowing another iteration to proceed.
    - max_output_tokens: the PER-CALL ceiling passed to the model as
      `max_tokens` on each individual request. Scaling this down for
      smaller tiers reduces the chance that a single call blows through
      most of a small cumulative budget in one shot.
    """
    label: str
    total_token_budget: int
    max_output_tokens: int


# Ordered smallest to largest; UI iterates this dict in insertion order.
TOKEN_BUDGET_TIERS: dict[str, TokenBudgetTier] = {
    "1K": TokenBudgetTier(label="1K", total_token_budget=1_000, max_output_tokens=256),
    "5K": TokenBudgetTier(label="5K", total_token_budget=5_000, max_output_tokens=512),
    "10K": TokenBudgetTier(label="10K", total_token_budget=10_000, max_output_tokens=768),
    "50K": TokenBudgetTier(label="50K", total_token_budget=50_000, max_output_tokens=1_024),
    "100K": TokenBudgetTier(label="100K", total_token_budget=100_000, max_output_tokens=1_536),
}

DEFAULT_TOKEN_BUDGET_LABEL: str = "10K"


def get_token_budget_tier(label: str) -> TokenBudgetTier:
    """
    Look up a token-budget tier by its UI label (e.g. "10K").

    Raises a clear ValueError on an unknown label instead of letting a
    KeyError surface from inside the budgeting or agent modules later.
    """
    try:
        return TOKEN_BUDGET_TIERS[label]
    except KeyError as exc:
        valid = ", ".join(TOKEN_BUDGET_TIERS.keys())
        raise ValueError(
            f"Unknown token budget tier '{label}'. Valid options: {valid}."
        ) from exc


# --------------------------------------------------------------------------
# Application constants
# --------------------------------------------------------------------------

# Ingestion limits (enforced in Step 3 — data/ingestion.py).
MAX_UPLOAD_FILE_SIZE_MB: int = 25
SUPPORTED_UPLOAD_EXTENSIONS: tuple[str, ...] = (".csv", ".sqlite", ".db")

# DuckDB / tool execution limits (enforced in Step 5 and Step 6).
MAX_QUERY_RESULT_ROWS: int = 500
QUERY_TIMEOUT_SECONDS: int = 10

# Logging (used in Step 11 — utils/logging.py).
LOG_LEVEL: str = os.getenv("PERSONAL_FINANCE_AGENT_LOG_LEVEL", "INFO")


def has_valid_groq_key() -> bool:
    """
    Safe-to-log boolean check for diagnostics/UI — never expose the key
    itself, only whether one is configured.
    """
    return bool(GROQ_API_KEY)