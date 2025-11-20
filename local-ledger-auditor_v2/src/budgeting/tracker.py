"""Cumulative prompt + completion token accounting and safe budget-stop enforcement."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import LLMResult

from src.budgeting.limits import BudgetPolicy, get_budget_policy


@dataclass(frozen=True)
class BudgetCheckResult:
    """Outcome of checking whether another model or tool iteration may proceed."""

    allowed: bool
    reason: str
    stop_code: str | None = None  # e.g., "BUDGET_EXHAUSTED", "MISSING_TOKEN_METADATA"


@dataclass
class TokenBudgetTracker(BaseCallbackHandler):
    """Tracks cumulative prompt + completion tokens across agent iterations and enforces caps."""

    policy: BudgetPolicy
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    missing_metadata_calls: int = 0
    estimated_overhead_tokens: int = 0
    stop_reason: str | None = None
    _seen_call_ids: set[str] = field(default_factory=set, repr=False)

    @classmethod
    def from_tier(cls, tier: str) -> TokenBudgetTracker:
        """Create a tracker initialized with the policy for the given tier."""
        return cls(policy=get_budget_policy(tier))

    @property
    def remaining_tokens(self) -> int:
        """Tokens remaining before hitting the tier's cumulative budget cap."""
        return max(0, self.policy.max_cumulative_tokens - self.effective_tokens)

    @property
    def effective_tokens(self) -> int:
        """Total accounted tokens including any fallback overhead estimates."""
        return self.total_tokens + self.estimated_overhead_tokens

    def record_usage(
        self,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        *,
        call_id: str | None = None,
        allow_missing_metadata_grace: bool = False,) -> BudgetCheckResult:
        """Record prompt and completion tokens for an LLM step and check budget safety."""
        if call_id and call_id in self._seen_call_ids:
            return self.can_continue()

        has_prompt = isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) and prompt_tokens >= 0
        has_completion = (
            isinstance(completion_tokens, int)
            and not isinstance(completion_tokens, bool)
            and completion_tokens >= 0
        )

        if not (has_prompt or has_completion):
            self.missing_metadata_calls += 1
            # Estimate a conservative fallback chunk so a missing-metadata call cannot run free.
            fallback_step = min(self.policy.max_tokens_per_call, self.policy.reserve_tokens_for_next_call)
            self.estimated_overhead_tokens += max(1, fallback_step)
            if call_id:
                self._seen_call_ids.add(call_id)

            if not allow_missing_metadata_grace or self.missing_metadata_calls > 1:
                self.stop_reason = (
                    "Stopped safely because token usage metadata was missing or delayed and could not be verified."
                )
                return BudgetCheckResult(
                    allowed=False,
                    reason=self.stop_reason,
                    stop_code="MISSING_TOKEN_METADATA",
                )
            return self.can_continue()

        p_tok = int(prompt_tokens) if has_prompt else 0
        c_tok = int(completion_tokens) if has_completion else 0
        step_total = p_tok + c_tok

        self.prompt_tokens += p_tok
        self.completion_tokens += c_tok
        self.total_tokens += step_total
        self.llm_calls += 1
        if call_id:
            self._seen_call_ids.add(call_id)

        return self.can_continue()

    def record_from_message(self, message: Any, *, call_id: str | None = None) -> BudgetCheckResult:
        """Extract token usage from an AIMessage or dict-like message payload."""
        usage: Mapping[str, Any] | None = None

        if isinstance(message, AIMessage):
            if isinstance(message.usage_metadata, Mapping):
                usage = message.usage_metadata
            elif isinstance(message.response_metadata, Mapping):
                token_usage = message.response_metadata.get("token_usage")
                if isinstance(token_usage, Mapping):
                    usage = token_usage
        elif isinstance(message, Mapping):
            raw_usage = message.get("usage_metadata")
            if isinstance(raw_usage, Mapping):
                usage = raw_usage
            else:
                resp_meta = message.get("response_metadata")
                if isinstance(resp_meta, Mapping) and isinstance(resp_meta.get("token_usage"), Mapping):
                    usage = resp_meta["token_usage"]

        if not usage:
            return self.record_usage(None, None, call_id=call_id)

        prompt = usage.get("input_tokens")
        if prompt is None:
            prompt = usage.get("prompt_tokens")

        completion = usage.get("output_tokens")
        if completion is None:
            completion = usage.get("completion_tokens")

        return self.record_usage(prompt, completion, call_id=call_id)

    def can_continue(self) -> BudgetCheckResult:
        """Check whether enough budget remains for another agent/model/tool iteration."""
        cap = self.policy.max_cumulative_tokens
        if self.effective_tokens >= cap:
            self.stop_reason = (
                f"Cumulative token budget ({self.policy.tier} / {cap:,} tokens) reached "
                f"({self.effective_tokens:,} tokens used). Stopping before exceeding cap."
            )
            return BudgetCheckResult(allowed=False, reason=self.stop_reason, stop_code="BUDGET_EXHAUSTED")

        # Ensure enough headroom exists for a bounded next call rather than risking an overshoot.
        min_headroom = min(self.policy.reserve_tokens_for_next_call, max(1, cap // 10))
        if self.remaining_tokens < min_headroom and self.llm_calls > 0:
            self.stop_reason = (
                f"Remaining token headroom ({self.remaining_tokens:,}) is below the safe reserve "
                f"({min_headroom:,}) for another iteration under the {self.policy.tier} budget."
            )
            return BudgetCheckResult(allowed=False, reason=self.stop_reason, stop_code="BUDGET_EXHAUSTED")

        return BudgetCheckResult(allowed=True, reason="Within token budget.")

    def summary(self) -> dict[str, Any]:
        """Return a serializable snapshot of token usage and budget status."""
        return {
            "tier": self.policy.tier,
            "budget_limit": self.policy.max_cumulative_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_overhead_tokens": self.estimated_overhead_tokens,
            "effective_tokens": self.effective_tokens,
            "remaining_tokens": self.remaining_tokens,
            "llm_calls": self.llm_calls,
            "missing_metadata_calls": self.missing_metadata_calls,
            "stopped": self.stop_reason is not None,
            "stop_reason": self.stop_reason,
        }

    # --- LangChain BaseCallbackHandler hooks ---

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Capture token usage from LangChain LLMResult metadata at the end of an LLM call."""
        run_id = str(kwargs.get("run_id")) if kwargs.get("run_id") is not None else None

        prompt_sum = 0
        completion_sum = 0
        found_any = False

        # Prefer per-generation AIMessage usage_metadata when present.
        for gen_list in response.generations:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                if isinstance(msg, AIMessage) and isinstance(msg.usage_metadata, Mapping):
                    p = msg.usage_metadata.get("input_tokens")
                    c = msg.usage_metadata.get("output_tokens")
                    if isinstance(p, int) or isinstance(c, int):
                        prompt_sum += int(p or 0)
                        completion_sum += int(c or 0)
                        found_any = True

        if not found_any and isinstance(response.llm_output, Mapping):
            token_usage = response.llm_output.get("token_usage")
            if isinstance(token_usage, Mapping):
                p = token_usage.get("prompt_tokens")
                c = token_usage.get("completion_tokens")
                if isinstance(p, int) or isinstance(c, int):
                    prompt_sum += int(p or 0)
                    completion_sum += int(c or 0)
                    found_any = True

        if found_any:
            self.record_usage(prompt_sum, completion_sum, call_id=run_id)
        else:
            self.record_usage(None, None, call_id=run_id)