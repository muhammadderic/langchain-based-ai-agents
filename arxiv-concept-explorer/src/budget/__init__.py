"""
Token budget package for arxiv-concept-explorer.

Public API re-exported so callers import from `src.budget` and stay
decoupled from the internal module split.
"""

from src.budget.callback import BudgetCallbackHandler
from src.budget.estimator import (
    estimate_tokens_from_message,
    estimate_tokens_from_text,
)
from src.budget.tracker import BudgetTracker, StopDecision
from src.budget.trimming import (
    abstract_char_limit,
    trim_abstract,
    trim_history,
)

__all__ = [
    "BudgetTracker",
    "BudgetCallbackHandler",
    "StopDecision",
    "estimate_tokens_from_message",
    "estimate_tokens_from_text",
    "abstract_char_limit",
    "trim_abstract",
    "trim_history",
]