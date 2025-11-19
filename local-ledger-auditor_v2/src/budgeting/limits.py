"""Budget tier policies scaling model output limits, history caps, and tool result sizes."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import TOKEN_BUDGET_TIERS


@dataclass(frozen=True)
class BudgetPolicy:
    """Enforcement parameters associated with a cumulative token budget tier."""

    tier: str
    max_cumulative_tokens: int
    max_tokens_per_call: int
    max_history_messages: int
    max_history_chars: int
    max_tool_rows: int
    max_tool_result_chars: int
    reserve_tokens_for_next_call: int


_TIER_POLICIES: dict[str, BudgetPolicy] = {
    "1K": BudgetPolicy(
        tier="1K",
        max_cumulative_tokens=TOKEN_BUDGET_TIERS["1K"],
        max_tokens_per_call=256,
        max_history_messages=4,
        max_history_chars=2_000,
        max_tool_rows=10,
        max_tool_result_chars=1_200,
        reserve_tokens_for_next_call=220,
    ),
    "5K": BudgetPolicy(
        tier="5K",
        max_cumulative_tokens=TOKEN_BUDGET_TIERS["5K"],
        max_tokens_per_call=512,
        max_history_messages=8,
        max_history_chars=6_000,
        max_tool_rows=25,
        max_tool_result_chars=3_000,
        reserve_tokens_for_next_call=450,
    ),
    "10K": BudgetPolicy(
        tier="10K",
        max_cumulative_tokens=TOKEN_BUDGET_TIERS["10K"],
        max_tokens_per_call=768,
        max_history_messages=12,
        max_history_chars=12_000,
        max_tool_rows=50,
        max_tool_result_chars=6_000,
        reserve_tokens_for_next_call=700,
    ),
    "50K": BudgetPolicy(
        tier="50K",
        max_cumulative_tokens=TOKEN_BUDGET_TIERS["50K"],
        max_tokens_per_call=1_536,
        max_history_messages=24,
        max_history_chars=36_000,
        max_tool_rows=100,
        max_tool_result_chars=18_000,
        reserve_tokens_for_next_call=1_500,
    ),
    "100K": BudgetPolicy(
        tier="100K",
        max_cumulative_tokens=TOKEN_BUDGET_TIERS["100K"],
        max_tokens_per_call=2_048,
        max_history_messages=40,
        max_history_chars=75_000,
        max_tool_rows=200,
        max_tool_result_chars=36_000,
        reserve_tokens_for_next_call=2_500,
    ),
}


def get_budget_policy(tier: str) -> BudgetPolicy:
    """Return the BudgetPolicy for a supported tier ('1K' through '100K')."""
    normalized = tier.strip().upper()
    if normalized not in _TIER_POLICIES:
        supported = ", ".join(_TIER_POLICIES.keys())
        raise ValueError(f"Unsupported budget tier '{tier}'. Expected one of: {supported}.")
    return _TIER_POLICIES[normalized]


def truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate text to max_chars and return (result, was_truncated)."""
    if max_chars <= 0:
        return ("", bool(text))
    if len(text) <= max_chars:
        return (text, False)
    suffix = "\n...[truncated due to token budget policy]"
    keep = max(0, max_chars - len(suffix))
    return (text[:keep] + suffix, True)


def truncate_message_history(
    messages: list[dict[str, object]],
    policy: BudgetPolicy,) -> tuple[list[dict[str, object]], bool]:
    """Keep recent messages within message-count and character caps for the active budget."""
    if not messages:
        return ([], False)

    was_truncated = False
    recent = messages[-policy.max_history_messages :]
    if len(recent) < len(messages):
        was_truncated = True

    selected_reversed: list[dict[str, object]] = []
    used_chars = 0

    for msg in reversed(recent):
        content_str = str(msg.get("content", ""))
        msg_len = len(content_str)
        if used_chars + msg_len > policy.max_history_chars and selected_reversed:
            was_truncated = True
            break
        if msg_len > policy.max_history_chars:
            clipped, did_clip = truncate_text(content_str, policy.max_history_chars)
            copied = dict(msg)
            copied["content"] = clipped
            selected_reversed.append(copied)
            used_chars += len(clipped)
            was_truncated = was_truncated or did_clip
        else:
            selected_reversed.append(msg)
            used_chars += msg_len

    selected_reversed.reverse()
    return (selected_reversed, was_truncated)