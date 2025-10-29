"""
LangChain callback bridge: forwards Groq usage_metadata from on_llm_end
into a BudgetTracker. This is the *authoritative* capture path; the
orchestrator still calls tracker.record_iteration() once per loop turn and
checks tracker.should_stop() at loop boundaries.
"""

from __future__ import annotations

from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from src.budget.estimator import estimate_tokens_from_text
from src.budget.tracker import BudgetTracker


class BudgetCallbackHandler(BaseCallbackHandler):
    """
    Attach via:
        agent.stream(..., config={"callbacks": [BudgetCallbackHandler(tracker)]})
    """

    def __init__(self, tracker: BudgetTracker) -> None:
        super().__init__()
        self.tracker = tracker

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        gen_list = response.generations or []
        if not gen_list or not gen_list[0]:
            return

        gen = gen_list[0][0]
        msg = getattr(gen, "message", None)
        usage = getattr(msg, "usage_metadata", None) if msg else None

        if usage:
            self.tracker.record_llm_usage(
                prompt_tokens=usage.get("input_tokens"),
                completion_tokens=usage.get("output_tokens"),
            )
            return

        # Fallback: estimate completion only; orchestrator accounts for prompt
        # via its own message snapshot if usage metadata is missing.
        text = getattr(gen, "text", "") or ""
        self.tracker.record_llm_usage(
            prompt_tokens=0,
            completion_tokens=estimate_tokens_from_text(text),
        )