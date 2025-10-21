"""Cumulative token-budget tracker, dynamic max_tokens clamping, and output truncation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from config import BudgetPolicy, BudgetTier, DEFAULT_BUDGET_TIER_LABEL, get_budget_policy

TRUNCATION_MARKER_TEMPLATE = (
    "\n\n... [TRUNCATED {omitted_chars} chars to fit {max_chars}-char tool budget; "
    "original length: {original_chars} chars] ...\n\n"
)


@dataclass(frozen=True)
class TokenUsageDelta:
    """Normalized token counts extracted from a single LLM response or message."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    @property
    def effective_total(self) -> int:
        """Return explicit total_tokens if positive, otherwise input + output."""
        if self.total_tokens > 0:
            return self.total_tokens
        return max(0, self.input_tokens) + max(0, self.output_tokens)


@dataclass(frozen=True)
class BudgetStatus:
    """Structured budget snapshot for loop guardrails and Streamlit UI display."""

    tier: BudgetTier
    token_budget: int
    prompt_tokens: int
    completion_tokens: int
    tokens_used: int
    remaining_tokens: int
    llm_calls: int
    steps_taken: int
    max_steps: int
    exhausted: bool
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize status into a plain dictionary for UI/state inspection."""
        return {
            "tier": self.tier.value,
            "token_budget": self.token_budget,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens_used": self.tokens_used,
            "remaining_tokens": self.remaining_tokens,
            "llm_calls": self.llm_calls,
            "steps_taken": self.steps_taken,
            "max_steps": self.max_steps,
            "exhausted": self.exhausted,
            "reason": self.reason,
        }


def _safe_int(value: Any) -> int:
    """Convert numeric values safely to non-negative ints."""
    if isinstance(value, bool) or value is None:
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def extract_usage_from_dict(raw_usage: dict[str, Any] | None) -> TokenUsageDelta:
    """Normalize provider/LangChain usage dicts into TokenUsageDelta."""
    if not isinstance(raw_usage, dict):
        return TokenUsageDelta()

    input_tokens = _safe_int(
        raw_usage.get("input_tokens")
        if "input_tokens" in raw_usage
        else raw_usage.get("prompt_tokens")
    )
    output_tokens = _safe_int(
        raw_usage.get("output_tokens")
        if "output_tokens" in raw_usage
        else raw_usage.get("completion_tokens")
    )
    total_tokens = _safe_int(raw_usage.get("total_tokens"))
    if total_tokens == 0 and (input_tokens > 0 or output_tokens > 0):
        total_tokens = input_tokens + output_tokens

    return TokenUsageDelta(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )


def extract_usage_from_message(message: Any) -> TokenUsageDelta:
    """Extract token usage from an AIMessage / AIMessageChunk (or similar object)."""
    if message is None:
        return TokenUsageDelta()

    usage_meta = getattr(message, "usage_metadata", None)
    if isinstance(usage_meta, dict) and usage_meta:
        return extract_usage_from_dict(usage_meta)

    response_meta = getattr(message, "response_metadata", None)
    if isinstance(response_meta, dict):
        for key in ("token_usage", "usage"):
            if isinstance(response_meta.get(key), dict):
                parsed = extract_usage_from_dict(response_meta[key])
                if parsed.effective_total > 0:
                    return parsed

    return TokenUsageDelta()


def extract_usage_from_llm_result(response: LLMResult) -> TokenUsageDelta:
    """Extract aggregated token usage from a LangChain LLMResult."""
    if response is None:
        return TokenUsageDelta()

    total_in = 0
    total_out = 0
    total_all = 0

    # Prefer per-generation message usage_metadata first (standard across chat models)
    for gen_list in response.generations or []:
        for gen in gen_list:
            msg = getattr(gen, "message", None)
            delta = extract_usage_from_message(msg)
            total_in += delta.input_tokens
            total_out += delta.output_tokens
            total_all += delta.effective_total

    if total_all > 0:
        return TokenUsageDelta(
            input_tokens=total_in,
            output_tokens=total_out,
            total_tokens=total_all,
        )

    # Fallback to LLMResult.llm_output if generation messages lacked usage_metadata
    if isinstance(response.llm_output, dict):
        for key in ("token_usage", "usage"):
            if isinstance(response.llm_output.get(key), dict):
                return extract_usage_from_dict(response.llm_output[key])

    return TokenUsageDelta()


def truncate_tool_output(output: Any, max_chars: int) -> str:
    """Truncate tool output string to fit within max_chars deterministically.

    Preserves both leading and trailing snippets when truncation occurs so
    schema headers/rows and trailing diagnostics remain visible.
    """
    text = output if isinstance(output, str) else str(output)
    if max_chars <= 0:
        return f"[Tool output suppressed: budget limit is {max_chars} chars]"

    original_len = len(text)
    if original_len <= max_chars:
        return text

    # Reserve room for an explanatory marker; fall back to a compact marker on tiny caps
    probe_marker = TRUNCATION_MARKER_TEMPLATE.format(
        omitted_chars=original_len,
        max_chars=max_chars,
        original_chars=original_len,
    )
    if max_chars <= len(probe_marker) + 16:
        suffix = f"…[{original_len}→{max_chars}c]"
        keep = max(0, max_chars - len(suffix))
        return text[:keep] + suffix

    available_for_content = max_chars - len(probe_marker)
    head_len = (available_for_content * 2) // 3
    tail_len = available_for_content - head_len
    omitted_chars = max(0, original_len - head_len - tail_len)

    marker = TRUNCATION_MARKER_TEMPLATE.format(
        omitted_chars=omitted_chars,
        max_chars=max_chars,
        original_chars=original_len,
    )
    head = text[:head_len]
    tail = text[-tail_len:] if tail_len > 0 else ""
    return f"{head}{marker}{tail}"


class TokenBudgetTracker(BaseCallbackHandler):
    """Stateful callback + budget helper tracking cumulative tokens and loop limits."""

    def __init__(self, policy: BudgetPolicy | BudgetTier | str = DEFAULT_BUDGET_TIER_LABEL) -> None:
        super().__init__()
        self.policy: BudgetPolicy = (
            policy if isinstance(policy, BudgetPolicy) else get_budget_policy(policy)
        )
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.tokens_used: int = 0
        self.llm_calls: int = 0
        self.steps_taken: int = 0
        self._seen_run_ids: set[UUID] = set()

    def reset(self) -> None:
        """Reset all counters for a fresh investigation run."""
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.tokens_used = 0
        self.llm_calls = 0
        self.steps_taken = 0
        self._seen_run_ids.clear()

    def record_step(self, increment: int = 1) -> int:
        """Increment completed agent/tool loop steps and return updated count."""
        self.steps_taken += max(0, increment)
        return self.steps_taken

    def record_usage(self, delta: TokenUsageDelta, count_call: bool = True) -> BudgetStatus:
        """Apply a TokenUsageDelta to cumulative counters and return updated status."""
        self.prompt_tokens += max(0, delta.input_tokens)
        self.completion_tokens += max(0, delta.output_tokens)
        self.tokens_used += max(0, delta.effective_total)
        if count_call:
            self.llm_calls += 1
        return self.status()

    def record_message(self, message: BaseMessage | Any, count_call: bool = False) -> BudgetStatus:
        """Extract and record usage directly from a LangChain message object."""
        delta = extract_usage_from_message(message)
        return self.record_usage(delta, count_call=count_call)

    def remaining_tokens(self) -> int:
        """Return remaining tokens before hitting the tier's cumulative token_budget."""
        return max(0, self.policy.token_budget - self.tokens_used)

    def compute_next_max_tokens(self, reserve_buffer: int = 0) -> int:
        """Compute clamped max_tokens for the upcoming LLM call.

        Caps at policy.max_output_tokens and never exceeds remaining budget minus
        any optional reserve_buffer. Returns 0 when no output headroom remains.
        """
        usable_remaining = max(0, self.remaining_tokens() - max(0, reserve_buffer))
        if usable_remaining <= 0:
            return 0
        return min(self.policy.max_output_tokens, usable_remaining)

    def truncate_output(self, output: Any) -> str:
        """Truncate SQL tool output according to the active tier's max_tool_output_chars."""
        return truncate_tool_output(output, self.policy.max_tool_output_chars)

    def exhaustion_reason(self) -> str | None:
        """Return a human-readable halt reason if budget or step limits are reached."""
        if self.tokens_used >= self.policy.token_budget:
            return (
                f"Token budget ({self.policy.tier.value}: {self.policy.token_budget:,} tokens) "
                f"exhausted ({self.tokens_used:,} used)."
            )
        if self.steps_taken >= self.policy.max_steps:
            return (
                f"Step limit reached ({self.steps_taken}/{self.policy.max_steps} steps) "
                f"for {self.policy.tier.value} budget."
            )
        return None

    def is_exhausted(self) -> bool:
        """Return True when cumulative tokens or agent steps have reached tier limits."""
        return self.exhaustion_reason() is not None

    def status(self) -> BudgetStatus:
        """Build a structured BudgetStatus snapshot for UI rendering and loop control."""
        reason = self.exhaustion_reason()
        return BudgetStatus(
            tier=self.policy.tier,
            token_budget=self.policy.token_budget,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            tokens_used=self.tokens_used,
            remaining_tokens=self.remaining_tokens(),
            llm_calls=self.llm_calls,
            steps_taken=self.steps_taken,
            max_steps=self.policy.max_steps,
            exhausted=reason is not None,
            reason=reason,
        )

    # --- LangChain BaseCallbackHandler hooks ---

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        """Record token usage once when an LLM call completes."""
        if run_id in self._seen_run_ids:
            return
        self._seen_run_ids.add(run_id)

        delta = extract_usage_from_llm_result(response)
        self.record_usage(delta, count_call=True)