"""
Budget-aware payload trimming. Pure functions of the tracker's remaining
budget — the caller (Step 5 tool, Step 7 orchestrator) applies the results.
Keeping trimming separate from state means it's trivial to unit-test in
isolation and doesn't mutate LangChain message objects.
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage

from src.budget.estimator import estimate_tokens_from_message
from src.budget.tracker import BudgetTracker


def abstract_char_limit(tracker: BudgetTracker) -> int:
    """
    Character limit for abstracts in tool output, scaled by remaining budget.

    Halves below 35% remaining, quarters below 15% — so a 10K tier can still
    run a multi-step search without one fat abstract eating the whole tier.
    """
    base = tracker.config.abstract_chars
    ratio = tracker.remaining_ratio()
    if ratio < 0.15:
        return max(120, base // 4)
    if ratio < 0.35:
        return max(200, base // 2)
    return base


def trim_abstract(text: str, tracker: BudgetTracker) -> str:
    """Trim an abstract to the current budget-aware limit, with ellipsis."""
    if not text:
        return ""
    limit = abstract_char_limit(tracker)
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def trim_history(
    tracker: BudgetTracker,
    messages: list[BaseMessage],
    *,
    keep_system: bool = True,
    keep_last_n: int = 4,
) -> list[BaseMessage]:
    """
    Trim conversation history to fit remaining budget.

    - Keep system message(s) if keep_system.
    - Keep most recent keep_last_n messages verbatim.
    - Drop oldest middle messages until the estimated prompt fits in 50% of
      remaining budget (leaving room for completion + next tool payload).
    - Never mutates the input list.
    """
    if not messages:
        return []

    system_msgs = [m for m in messages if m.type == "system"] if keep_system else []
    non_system = [m for m in messages if m.type != "system"]

    if len(non_system) <= keep_last_n:
        return system_msgs + non_system

    tail = non_system[-keep_last_n:]
    head = non_system[:-keep_last_n]

    prompt_budget = max(
        tracker.config.abstract_chars // 4,
        tracker.remaining_tokens() // 2,
    )

    kept_head: list[BaseMessage] = []
    running = sum(estimate_tokens_from_message(m) for m in system_msgs + tail)
    for msg in reversed(head):
        cost = estimate_tokens_from_message(msg)
        if running + cost <= prompt_budget:
            kept_head.append(msg)
            running += cost
        else:
            break
    kept_head.reverse()

    return system_msgs + kept_head + tail