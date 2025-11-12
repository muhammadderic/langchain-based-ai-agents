"""
Cumulative token-budget tracking and enforcement for the Personal Finance
Analysis Agent.

Responsibilities (and only these):
- Record ACTUAL prompt + completion token usage reported by the Groq
  provider after every LLM call (via a LangChain callback handler).
- Expose cumulative usage, remaining budget, and exhaustion state.
- Provide a clean, explicit "can another iteration safely proceed?" check
  that the agent runner (Step 9) calls before each loop iteration.

This module makes NO LLM calls itself and contains no truncation logic —
see budgeting/limits.py for the stateless policy helpers this module's
enforcement decisions rely on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from src.budgeting.limits import SAFETY_MARGIN_TOKENS, estimate_tokens
from src.config import TokenBudgetTier


class BudgetExhaustedError(Exception):
    """
    Raised when the cumulative token budget cannot safely accommodate
    another agent/model iteration. The agent runner (Step 9) catches this
    to stop the loop cleanly and report the limitation to the user, per the
    project's "fail safely rather than allowing unbounded iterations" rule.
    """


@dataclass
class TokenUsage:
    """One LLM call's reported usage."""
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class TokenBudgetTracker:
    """
    Stateful, per-session cumulative token accountant bound to one selected
    TokenBudgetTier (Step 2). One instance is created per Streamlit session
    (Step 10) and shared across the full agent run (Step 9).
    """

    tier: TokenBudgetTier
    _cumulative_prompt_tokens: int = field(default=0, init=False)
    _cumulative_completion_tokens: int = field(default=0, init=False)
    _iterations: int = field(default=0, init=False)
    _usage_missing_count: int = field(default=0, init=False)

    # -- read-only state -------------------------------------------------

    @property
    def cumulative_total_tokens(self) -> int:
        return self._cumulative_prompt_tokens + self._cumulative_completion_tokens

    @property
    def remaining_tokens(self) -> int:
        return max(self.tier.total_token_budget - self.cumulative_total_tokens, 0)

    @property
    def is_exhausted(self) -> bool:
        return self.remaining_tokens <= 0

    @property
    def iterations(self) -> int:
        return self._iterations

    def status_summary(self) -> dict:
        """Compact dict for live display in Streamlit's st.status (Step 10)."""
        return {
            "tier_label": self.tier.label,
            "budget": self.tier.total_token_budget,
            "used": self.cumulative_total_tokens,
            "remaining": self.remaining_tokens,
            "iterations": self._iterations,
            "exhausted": self.is_exhausted,
            "usage_metadata_missing_count": self._usage_missing_count,
        }

    # -- recording usage ---------------------------------------------------

    def record_usage(self, usage: TokenUsage) -> None:
        """Add one LLM call's actual reported usage to the cumulative total."""
        self._cumulative_prompt_tokens += usage.prompt_tokens
        self._cumulative_completion_tokens += usage.completion_tokens
        self._iterations += 1

    def record_missing_usage(self, estimated_prompt_text: str = "") -> None:
        """
        Called when a provider response has no usage metadata at all. Per
        the project's error-handling rule — "if token usage cannot be
        reliably determined, fail safely rather than allowing unbounded
        iterations" — this does NOT silently skip accounting. Instead it
        charges a conservative estimate (prompt-text estimate + the tier's
        max output ceiling) against the budget, erring toward stopping
        early rather than letting usage go untracked.
        """
        conservative_completion = self.tier.max_output_tokens
        conservative_prompt = estimate_tokens(estimated_prompt_text)
        self._usage_missing_count += 1
        self.record_usage(
            TokenUsage(
                prompt_tokens=conservative_prompt,
                completion_tokens=conservative_completion,
            )
        )

    # -- enforcement ---------------------------------------------------------

    def ensure_can_proceed(self, estimated_next_prompt_tokens: int = 0) -> None:
        """
        Raise BudgetExhaustedError unless the remaining budget can SAFELY
        cover another iteration: the estimated next prompt, the tier's max
        completion tokens, and a fixed safety margin. Called by the agent
        runner (Step 9) before every loop iteration — this is the single
        enforcement point that stops execution before the cap is exceeded.
        """
        required = (
            estimated_next_prompt_tokens
            + self.tier.max_output_tokens
            + SAFETY_MARGIN_TOKENS
        )
        if self.remaining_tokens < required:
            raise BudgetExhaustedError(
                f"Token budget exhausted: {self.cumulative_total_tokens}/"
                f"{self.tier.total_token_budget} tokens used across "
                f"{self._iterations} iteration(s). Remaining "
                f"({self.remaining_tokens}) cannot safely cover another "
                f"model call (requires ~{required})."
            )

    def get_callback_handler(self) -> "TokenTrackingCallbackHandler":
        """Build a LangChain callback bound to this tracker, for Step 8/9 to attach to the model."""
        return TokenTrackingCallbackHandler(self)


class TokenTrackingCallbackHandler(BaseCallbackHandler):
    """
    LangChain callback that extracts ACTUAL token usage after every LLM call
    and feeds it into a TokenBudgetTracker. Attach one per agent invocation
    (Step 8/9) via the model's `callbacks=[...]` or the run config.
    """

    def __init__(self, tracker: TokenBudgetTracker):
        self._tracker = tracker

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        usage = self._extract_usage(response)
        if usage is not None:
            self._tracker.record_usage(usage)
        else:
            # No usage metadata on this response at all — fail safe per
            # the project's error-handling rule rather than under-counting.
            prompt_text = ""
            if response.generations and response.generations[0]:
                prompt_text = str(response.generations[0][0].text or "")
            self._tracker.record_missing_usage(estimated_prompt_text=prompt_text)

    @staticmethod
    def _extract_usage(response: LLMResult) -> TokenUsage | None:
        """
        Try, in order:
        1. `usage_metadata` on the generated AIMessage (modern langchain-core
           / langchain-groq attach this directly to the message).
        2. `llm_output["token_usage"]` (older-style provider response dict).
        """
        try:
            message = response.generations[0][0].message  # type: ignore[attr-defined]
            usage_metadata = getattr(message, "usage_metadata", None)
            if usage_metadata:
                return TokenUsage(
                    prompt_tokens=int(usage_metadata.get("input_tokens", 0)),
                    completion_tokens=int(usage_metadata.get("output_tokens", 0)),
                )
        except (AttributeError, IndexError, KeyError, TypeError):
            pass

        llm_output = response.llm_output or {}
        token_usage = llm_output.get("token_usage") or llm_output.get("usage")
        if token_usage:
            return TokenUsage(
                prompt_tokens=int(
                    token_usage.get("prompt_tokens", token_usage.get("input_tokens", 0))
                ),
                completion_tokens=int(
                    token_usage.get("completion_tokens", token_usage.get("output_tokens", 0))
                ),
            )

        return None