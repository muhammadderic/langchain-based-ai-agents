"""
BudgetTracker: per-run state, cumulative usage, threshold checks, and
budget-aware cap computation. Trimming lives in trimming.py; callback wiring
lives in callback.py. This file is pure state + decisions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from langchain_core.messages import BaseMessage

from src.config import (
    DEFAULT_BUDGET_TIER,
    BudgetTierConfig,
    get_tier_config,
)
from src.budget.estimator import (
    estimate_tokens_from_message,
    estimate_tokens_from_text,
)


@dataclass(frozen=True)
class StopDecision:
    """Why the loop should (or should not) stop. Rendered by Step 8 UI."""
    stop: bool
    reason: str = ""
    kind: str = "ok"  # "ok" | "tokens" | "iterations"

    @property
    def should_stop(self) -> bool:
        """Alias for ``stop`` — matches the orchestrator's ``decision.should_stop`` read."""
        return self.stop


@dataclass
class BudgetTracker:
    """
    Single-run token budget controller.

    Orchestrator usage (Step 7):
        tracker = BudgetTracker(tier="10K")
        while not tracker.should_stop().stop:
            # ask LLM with max_tokens=tracker.next_max_tokens()
            # capture usage via callback or tracker.record_llm_usage(...)
            # trim tool payload via trimming.trim_abstract(...)
            tracker.record_iteration()
    """

    tier: str = DEFAULT_BUDGET_TIER

    prompt_tokens: int = field(default=0, init=False)
    completion_tokens: int = field(default=0, init=False)
    iterations: int = field(default=0, init=False)

    _cfg: BudgetTierConfig = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # get_tier_config normalizes case/whitespace/None and falls back to
        # DEFAULT_BUDGET_TIER, so a bad tier value never raises here.
        cfg = get_tier_config(self.tier)
        # Store the canonical label ("10K", not "10k") so snapshot() and the
        # prompts.py tier-directive lookup stay consistent downstream.
        self.tier = cfg.label
        self._cfg = cfg

    # --- TIER / CAP ACCESSORS ---

    @property
    def config(self) -> BudgetTierConfig:
        return self._cfg

    @property
    def total_cap(self) -> int:
        """The tier's total token budget (e.g. 10_000 for the '10K' tier)."""
        return self._cfg.budget_tokens

    @property
    def max_iterations(self) -> int:
        return self._cfg.max_iterations

    # --- CUMULATIVE USAGE ---

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def remaining_tokens(self) -> int:
        return max(0, self.total_cap - self.total_tokens)

    def remaining_ratio(self) -> float:
        if self.total_cap <= 0:
            return 0.0
        return self.remaining_tokens() / self.total_cap

    # --- USAGE RECORDING ---

    def record_llm_usage(
        self,
        *,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        messages: Optional[Iterable[BaseMessage]] = None,
        output_text: Optional[str] = None,
    ) -> None:
        """Prefer authoritative Groq usage_metadata; else fall back to estimator."""
        if prompt_tokens is not None or completion_tokens is not None:
            self.prompt_tokens += int(prompt_tokens or 0)
            self.completion_tokens += int(completion_tokens or 0)
            return

        est_prompt = (
            sum(estimate_tokens_from_message(m) for m in messages)
            if messages is not None
            else 0
        )
        est_completion = estimate_tokens_from_text(output_text or "")
        self.prompt_tokens += est_prompt
        self.completion_tokens += est_completion

    def record_iteration(self) -> None:
        """Increment the agent-loop turn counter. Call once per loop turn."""
        self.iterations += 1

    # --- THRESHOLD CHECK ---

    def should_stop(self) -> StopDecision:
        """Pre-call / post-call stop check with a small safety reserve."""
        if self.iterations >= self.max_iterations:
            return StopDecision(
                stop=True,
                reason=f"iteration cap reached ({self.iterations}/{self.max_iterations})",
                kind="iterations",
            )

        reserve = max(100, int(self.total_cap * 0.02))
        if self.total_tokens >= self.total_cap - reserve:
            return StopDecision(
                stop=True,
                reason=f"token budget reached ({self.total_tokens:,}/{self.total_cap:,})",
                kind="tokens",
            )
        return StopDecision(stop=False)

    def next_max_tokens(self) -> int:
        """
        max_tokens to pass to the next ChatGroq call.

        Reserves half of remaining budget for the *prompt of the next call*
        (tool outputs + history re-enter as prompt tokens), so completion
        never starves the prompt side. Capped by the tier's per-call ceiling
        (``BudgetTierConfig.max_tokens``).
        """
        remaining = self.remaining_tokens()
        if remaining <= 0:
            return 1
        budget_for_completion = max(1, remaining // 2)
        return min(self._cfg.max_tokens, budget_for_completion)

    # --- SNAPSHOT ---

    def snapshot(self) -> dict[str, Any]:
        """Plain-dict view for DB persistence and the Streamlit live meter."""
        return {
            "tier": self.tier,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cap": self.total_cap,
            "budget_tokens": self.total_cap,  # alias for Step 8's token meter
            "remaining_tokens": self.remaining_tokens(),
            "iterations": self.iterations,
            "max_iterations": self.max_iterations,
        }