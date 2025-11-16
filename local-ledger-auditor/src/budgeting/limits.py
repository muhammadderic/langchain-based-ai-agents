"""
Stateless budget policy helpers for the Personal Finance Analysis Agent.

Responsibilities (and only these):
- Estimate (approximate, pre-call) token counts for truncation decisions.
- Scale the per-call `max_tokens` request based on remaining budget.
- Truncate oversized inputs: free text, tool-result JSON, and message
  history, without ever producing invalid JSON or dropping the system
  message.

This module holds NO cumulative state and makes NO LLM calls. Actual,
authoritative token accounting lives in budgeting/tracker.py.
"""

from __future__ import annotations

import json
import math

from langchain_core.messages import BaseMessage, SystemMessage

from src.config import TokenBudgetTier

# --------------------------------------------------------------------------
# Estimation constants
# --------------------------------------------------------------------------

# Rough, provider-agnostic heuristic used ONLY to decide how aggressively to
# truncate before sending — never used as the authoritative token count.
# Authoritative counts always come from the provider's usage metadata
# (see tracker.py).
_CHARS_PER_TOKEN_ESTIMATE = 4

# Minimum output tokens we'll ever request, even on a near-exhausted budget,
# so the model can still produce a short, coherent closing message instead
# of being cut off mid-sentence.
MIN_OUTPUT_TOKENS = 64

# Extra tokens reserved on top of the estimated prompt + expected output,
# to absorb estimation error before a call is allowed to proceed.
SAFETY_MARGIN_TOKENS = 100


def estimate_tokens(text: str) -> int:
    """Cheap pre-call token estimate for truncation decisions only."""
    if not text:
        return 0
    return math.ceil(len(text) / _CHARS_PER_TOKEN_ESTIMATE)


# --------------------------------------------------------------------------
# max_tokens scaling
# --------------------------------------------------------------------------

def scaled_max_output_tokens(tier: TokenBudgetTier, remaining_tokens: int) -> int:
    """
    Choose the `max_tokens` value for the NEXT model call: never more than
    the tier's configured ceiling, and never more than what's left in the
    cumulative budget allows (minus a small safety margin) — but never below
    MIN_OUTPUT_TOKENS, so a near-exhausted budget still gets a short answer
    rather than silently requesting 0 tokens.
    """
    budget_ceiling = max(remaining_tokens - SAFETY_MARGIN_TOKENS, MIN_OUTPUT_TOKENS)
    return max(min(tier.max_output_tokens, budget_ceiling), MIN_OUTPUT_TOKENS)


# --------------------------------------------------------------------------
# Free-text truncation
# --------------------------------------------------------------------------

def truncate_text(text: str, max_tokens: int) -> tuple[str, bool]:
    """Truncate free text to roughly max_tokens. Returns (text, was_truncated)."""
    max_chars = max_tokens * _CHARS_PER_TOKEN_ESTIMATE
    if len(text) <= max_chars:
        return text, False
    return text[:max_chars].rstrip() + " …[truncated for token budget]", True


# --------------------------------------------------------------------------
# Tool-result truncation (operates on the JSON string from Step 6's tool)
# --------------------------------------------------------------------------

def truncate_tool_result_json(result_json: str, max_tokens: int) -> str:
    """
    Shrink an oversized query_expense_ledger result to fit max_tokens by
    dropping whole rows from the end — never truncating raw JSON text
    directly, which could produce an invalid/unparsable payload for the
    model to choke on.

    If the payload isn't the expected {"success": ..., "rows": [...]} shape
    (e.g. it's already an error payload), it's returned unchanged — error
    payloads are small and informative, not worth truncating.
    """
    if estimate_tokens(result_json) <= max_tokens:
        return result_json

    try:
        payload = json.loads(result_json)
    except json.JSONDecodeError:
        # Shouldn't happen (Step 6 always emits valid JSON), but fail safe
        # rather than crash the agent loop on a malformed string.
        truncated_text, _ = truncate_text(result_json, max_tokens)
        return truncated_text

    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        return result_json  # error payload or no rows to trim — leave as-is

    # Binary-search-style shrink: halve the row count until it fits, which
    # converges in a handful of steps even for large result sets.
    kept = rows
    while kept and estimate_tokens(json.dumps({**payload, "rows": kept})) > max_tokens:
        kept = kept[: len(kept) // 2] if len(kept) > 1 else []

    payload["rows"] = kept
    payload["row_count"] = len(kept)
    payload["truncated"] = True
    payload["truncated_for_budget"] = True
    payload.setdefault("warnings", []).append(
        f"Tool result further truncated to {len(kept)} row(s) to fit the remaining token budget."
    )
    return json.dumps(payload, default=str, separators=(",", ":"))


# --------------------------------------------------------------------------
# Message-history truncation
# --------------------------------------------------------------------------

def truncate_message_history(
    messages: list[BaseMessage], max_tokens: int
) -> list[BaseMessage]:
    """
    Trim conversation history to fit max_tokens, always keeping the system
    message (the agent's core instructions, Step 8) and preferring the most
    RECENT messages, since those are most relevant to the investigation
    currently in progress. Oldest non-system messages are dropped first.
    """
    if not messages:
        return messages

    system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
    other_msgs = [m for m in messages if not isinstance(m, SystemMessage)]

    system_tokens = sum(estimate_tokens(str(m.content)) for m in system_msgs)
    remaining_budget = max(max_tokens - system_tokens, 0)

    kept_reversed: list[BaseMessage] = []
    used = 0
    for msg in reversed(other_msgs):  # walk from most recent backwards
        cost = estimate_tokens(str(msg.content))
        if used + cost > remaining_budget:
            break
        kept_reversed.append(msg)
        used += cost

    kept_reversed.reverse()
    return system_msgs + kept_reversed


def build_budget_status_note(tracker) -> str:
    """
    A short, model-facing note describing the current budget state, injected
    into the conversation on every iteration so the agent can PROACTIVELY
    choose a leaner investigation strategy — e.g. one broad query instead of
    a multi-step drill-down — rather than being silently cut off by the
    runner after the fact.
    """
    status = tracker.status_summary()
    if status["remaining"] <= MIN_OUTPUT_TOKENS:
        return (
            "[System note] Token budget is nearly exhausted. Do not request "
            "further tool calls — answer now using only the data already "
            "gathered above."
        )
    return (
        f"[System note] Budget remaining: {status['remaining']} of "
        f"{status['budget']} tokens for this question. If this is tight, "
        f"prefer ONE broad, well-aggregated query over several narrow ones, "
        f"and answer as soon as you have enough to give a grounded answer."
    )