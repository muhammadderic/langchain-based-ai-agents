"""Token budget enforcement, dynamic scaling, payload trimming, and usage tracking."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage, get_buffer_string
from langchain_core.outputs import LLMResult

from src.config import (
    BUDGET_SAFETY_MARGIN_TOKENS,
    BudgetTierConfig,
    MIN_COMPLETION_TOKENS,
    get_tier_config,
)


def estimate_tokens(value: Any) -> int:
    """Estimate token count conservatively (~4 chars/token) for fallback or pre-call checks."""
    if value is None:
        return 0
    if isinstance(value, str):
        text = value
    elif isinstance(value, list) and all(isinstance(m, BaseMessage) for m in value):
        text = get_buffer_string(value)
    else:
        try:
            text = json.dumps(value, default=str)
        except (TypeError, ValueError):
            text = str(value)

    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def trim_text(text: str, max_chars: int) -> str:
    """Trim text cleanly to max_chars with an ellipsis marker when truncated."""
    cleaned = " ".join((text or "").split())
    limit = max(40, int(max_chars))
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


class BudgetTracker(BaseCallbackHandler):
    """Tracks cumulative token usage and enforces budget limits across agent iterations."""

    def __init__(self, tier: str | BudgetTierConfig) -> None:
        super().__init__()
        self.tier_config: BudgetTierConfig = (
            tier if isinstance(tier, BudgetTierConfig) else get_tier_config(tier)
        )
        self.budget_tokens: int = self.tier_config.budget_tokens
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.iterations: int = 0
        self.stop_reason: str | None = None
        self._counted_message_ids: set[str] = set()

    @property
    def tier_label(self) -> str:
        """Return the active budget tier label (e.g. '10K')."""
        return self.tier_config.label

    def remaining_tokens(self) -> int:
        """Return remaining tokens before hitting the selected budget cap (clamped at >= 0)."""
        return max(0, self.budget_tokens - self.total_tokens)

    def usable_remaining_tokens(self) -> int:
        """Return remaining tokens after accounting for safety margin."""
        return max(0, self.remaining_tokens() - BUDGET_SAFETY_MARGIN_TOKENS)

    def effective_max_tokens(self) -> int:
        """Scale LLM max_tokens dynamically based on tier cap and remaining budget."""
        usable = self.usable_remaining_tokens()
        if usable <= 0:
            return 0
        return max(1, min(self.tier_config.max_tokens, usable))

    def effective_abstract_chars(self) -> int:
        """Scale paper abstract character budget as remaining budget tightens."""
        base_chars = self.tier_config.max_abstract_chars
        ratio = self.remaining_tokens() / max(1, self.budget_tokens)
        if ratio < 0.2:
            return max(120, int(base_chars * 0.4))
        if ratio < 0.5:
            return max(200, int(base_chars * 0.7))
        return base_chars

    def trim_paper_payload(self, paper: dict[str, Any]) -> dict[str, Any]:
        """Trim a paper dictionary's abstract to fit the current budget state."""
        trimmed = dict(paper)
        if "abstract" in trimmed and isinstance(trimmed["abstract"], str):
            trimmed["abstract"] = trim_text(trimmed["abstract"], self.effective_abstract_chars())
        return trimmed

    def trim_tool_output(self, payload: Any) -> Any:
        """Trim paper abstracts inside tool outputs and bound oversized serialized strings."""
        max_chars = self.effective_abstract_chars()
        if isinstance(payload, dict):
            updated = dict(payload)
            if isinstance(updated.get("abstract"), str):
                updated["abstract"] = trim_text(updated["abstract"], max_chars)
            if isinstance(updated.get("papers"), list):
                updated["papers"] = [
                    self.trim_paper_payload(item) if isinstance(item, dict) else item
                    for item in updated["papers"]
                ]
            return updated
        if isinstance(payload, list):
            return [
                self.trim_paper_payload(item) if isinstance(item, dict) else item
                for item in payload
            ]
        if isinstance(payload, str):
            # Keep raw strings proportional to remaining budget to avoid context blowups.
            hard_cap = max(300, max_chars * 4)
            if len(payload) > hard_cap:
                return payload[: hard_cap - 3].rstrip() + "..."
        return payload

    def trim_messages(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Keep recent messages within tier bounds, scaling down when budget is low."""
        if not messages:
            return []
        max_msgs = self.tier_config.max_history_messages
        if self.remaining_tokens() < max(400, int(self.budget_tokens * 0.25)):
            max_msgs = max(2, max_msgs // 2)
        if len(messages) <= max_msgs:
            return messages
        # Preserve the opening user request when possible alongside the most recent turns.
        return [messages[0], *messages[-(max_msgs - 1) :]]

    def add_usage(
        self,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int | None = None,
        count_iteration: bool = True,
    ) -> None:
        """Record token usage and update stop status if limits are reached."""
        p_tok = max(0, int(prompt_tokens))
        c_tok = max(0, int(completion_tokens))
        t_tok = max(0, int(total_tokens)) if total_tokens is not None else (p_tok + c_tok)
        if t_tok == 0 and (p_tok > 0 or c_tok > 0):
            t_tok = p_tok + c_tok

        self.prompt_tokens += p_tok
        self.completion_tokens += c_tok
        self.total_tokens += t_tok
        if count_iteration:
            self.iterations += 1

        self.should_stop()

    def record_message_usage(
        self,
        message: Any,
        *,
        fallback_input: Any = None,
        count_iteration: bool = True,
    ) -> int:
        """Extract usage_metadata from a message if present, or fall back to estimation."""
        msg_id = getattr(message, "id", None)
        if isinstance(msg_id, str) and msg_id:
            if msg_id in self._counted_message_ids:
                return 0
            self._counted_message_ids.add(msg_id)

        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, dict) and (
            usage.get("input_tokens") is not None
            or usage.get("output_tokens") is not None
            or usage.get("total_tokens") is not None
        ):
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
            self.add_usage(
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                total_tokens=tot_tok,
                count_iteration=count_iteration,
            )
            return tot_tok

        # Fallback estimate when provider metadata is omitted.
        content = getattr(message, "content", message)
        est_out = estimate_tokens(content)
        est_in = estimate_tokens(fallback_input) if fallback_input is not None else 0
        self.add_usage(
            prompt_tokens=est_in,
            completion_tokens=est_out,
            total_tokens=est_in + est_out,
            count_iteration=count_iteration,
        )
        return est_in + est_out

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """LangChain callback hook capturing token counts from LLMResult or nested AIMessages."""
        extracted_any = False

        # Check generations for AIMessage.usage_metadata first.
        for gen_list in response.generations or []:
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) if msg is not None else None
                msg_id = getattr(msg, "id", None) if msg is not None else None
                if isinstance(msg_id, str) and msg_id and msg_id in self._counted_message_ids:
                    extracted_any = True
                    continue
                if isinstance(usage, dict) and (
                    usage.get("input_tokens") is not None
                    or usage.get("output_tokens") is not None
                    or usage.get("total_tokens") is not None
                ):
                    if isinstance(msg_id, str) and msg_id:
                        self._counted_message_ids.add(msg_id)
                    in_tok = int(usage.get("input_tokens") or 0)
                    out_tok = int(usage.get("output_tokens") or 0)
                    tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
                    self.add_usage(
                        prompt_tokens=in_tok,
                        completion_tokens=out_tok,
                        total_tokens=tot_tok,
                        count_iteration=True,
                    )
                    extracted_any = True

        if extracted_any:
            return

        # Fallback to LLMResult.llm_output token_usage / usage dicts if present.
        llm_output = response.llm_output or {}
        usage_dict = (
            llm_output.get("token_usage")
            or llm_output.get("usage")
            or {}
        )
        if isinstance(usage_dict, dict) and usage_dict:
            in_tok = int(usage_dict.get("prompt_tokens") or usage_dict.get("input_tokens") or 0)
            out_tok = int(
                usage_dict.get("completion_tokens") or usage_dict.get("output_tokens") or 0
            )
            tot_tok = int(usage_dict.get("total_tokens") or (in_tok + out_tok))
            self.add_usage(
                prompt_tokens=in_tok,
                completion_tokens=out_tok,
                total_tokens=tot_tok,
                count_iteration=True,
            )

    def should_stop(self, *, upcoming_input_tokens: int = 0) -> bool:
        """Return True if token budget or iteration cap prevents another full step."""
        if self.iterations >= self.tier_config.max_iterations:
            self.stop_reason = (
                f"Reached max iterations ({self.tier_config.max_iterations}) "
                f"for {self.tier_label} budget tier."
            )
            return True

        projected_total = self.total_tokens + max(0, int(upcoming_input_tokens))
        if projected_total >= self.budget_tokens:
            self.stop_reason = (
                f"Token budget exhausted ({self.total_tokens}/{self.budget_tokens} tokens "
                f"used in {self.tier_label} tier)."
            )
            return True

        if (self.budget_tokens - projected_total) < (
            BUDGET_SAFETY_MARGIN_TOKENS + MIN_COMPLETION_TOKENS
        ):
            self.stop_reason = (
                f"Remaining token headroom below safety reserve "
                f"({self.remaining_tokens()} tokens left in {self.tier_label} tier)."
            )
            return True

        return False

    def summary(self) -> dict[str, Any]:
        """Return a serializable snapshot of budget usage and termination status."""
        return {
            "tier": self.tier_label,
            "budget_tokens": self.budget_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "remaining_tokens": self.remaining_tokens(),
            "effective_max_tokens": self.effective_max_tokens(),
            "iterations": self.iterations,
            "max_iterations": self.tier_config.max_iterations,
            "should_stop": self.should_stop(),
            "stop_reason": self.stop_reason,
        }