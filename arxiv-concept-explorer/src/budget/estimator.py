"""
Fallback token estimation for cases where Groq usage_metadata is absent
(streaming chunks, partial responses, etc.).

Intentionally pessimistic: ~3.5 chars/token rather than the ~4 typical for
English prose, because arXiv metadata (IDs, URLs, dates) tokenizes denser.
Under-counting risks blowing the budget; over-counting only trims slightly
early, which is the safer failure mode.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage

_CHARS_PER_TOKEN = 3.5


def estimate_tokens_from_text(text: str) -> int:
    """Fallback token estimate for a plain string. Non-empty text costs ≥ 1."""
    if not text:
        return 0
    return max(1, int(len(text) / _CHARS_PER_TOKEN) + 1)


def estimate_tokens_from_message(message: BaseMessage) -> int:
    """Fallback estimate for one LangChain message, including tool_calls."""
    content = message.content if isinstance(message.content, str) else str(message.content)
    extra = ""
    if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
        extra = str(message.tool_calls)
    return estimate_tokens_from_text(content + extra)